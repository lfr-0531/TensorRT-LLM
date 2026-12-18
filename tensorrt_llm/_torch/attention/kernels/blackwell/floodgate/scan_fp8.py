# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Floodgate sampled FP8 indexer scan on Blackwell.

Rows that fit entirely in top-k map directly to MLA pages. For longer
rows, each two-CTA cluster scans a contiguous slice of the batch, one 128-key
tile per CTA per step. Warp 9 stages keys and scales. The scoring warps
rescale raw Q and W, or warp 9 stages pre-scaled operands via TMA.
Warp 8 of the leader issues the pair's UMMAs. Groups of four warps score
successive steps in rotation. Small slices keep FP16 scores in a private
shared array and publish only the samples needed for cross-CTA gates.

Gate selection refines the selected high byte using the samples' low bytes.
The scoring warps then use private scratch or the retired K ring for lists. Slots
are reserved per row and CTA, so only the order within a reservation is fixed.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..sparse_mla.cp_async import (
    bulk_prefetch_l2,
    cp_async_4,
    cp_async_16_zfill,
    map_shared_rank,
    st_async_v1_f32,
    st_shared_v4_b32,
)
from ..sparse_mla.umma_issue import umma_2cta_f8
from .fp8_shift import FP16_SAFE_DOT
from .ptx_math import _asm, add_f16x2, fma_f16x2, max_f16x2, pack_f16x2, unpack_f16x2
from .scan_plan import PLAN_BLOCK_IDS, PLAN_BLOCKS, PLAN_LIVE_KEYS, PLAN_WORDS, scan_plan
from .tma_scan_step import tma_scan_step

__all__ = ["FloodgateScanRunner", "default_list_gates"]
L2_EVICT_FIRST = 1364590687093260288
L2_EVICT_NORMAL = 1152921504606846976
STATE_WORDS = 32 + 256
LOW_HIST_SCORES = 512
ROPE_DONE_WORD = 31
(_LATENT, _ROPE) = (512, 64)
LIST_GATES_MAX_LEN = 16384
DIST_GATES_FROM_LEN = 65536
SMEM_SAMPLE_HIST_FROM_SAMPLES = 16384
LIST_WINDOW_FROM_TILES = 96
SCAN_EVICT_FIRST_MIN_KEYS = 600 * 1024
SAMPLE_LANE_ADDS_FROM = 64
MAX_LOCAL_SCORE_BYTES = 64 * 1024
MAX_SMEM_BYTES = 227 * 1024
STATIC_SMEM_BYTES = 1024
LIST_COALESCE_MAX_LEN = 8192


def _ptx(op: str, args: list, constraints: str, loc, ip, result=None):
    values = [x.ir_value(loc=loc, ip=ip) for x in args]
    return _asm(result, values, op, constraints, loc, ip)


def _i32(op: str, args: list, constraints: str, loc, ip) -> Int32:
    return Int32(_ptx(op, args, "=r," + constraints, loc, ip, Int32.mlir_type))


def _v4(op: str, args: list, constraints: str, loc, ip) -> list[Int32]:
    ty = llvm.StructType.get_literal([Int32.mlir_type] * 4)
    words = _ptx(op, args, "=r,=r,=r,=r," + constraints, loc, ip, ty)
    return [Int32(llvm.extractvalue(Int32.mlir_type, words, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _bound_ratio(mag, limit, *, loc=None, ip=None) -> Float32:
    # Match Triton's div.full.f32 for the FP32 scalar bound.
    return Float32(
        _ptx(
            "div.full.f32 $0, $1, $2;", [mag, Float32(limit)], "=f,f,f", loc, ip, Float32.mlir_type
        )
    )


@dsl_user_op
def _head_shift(ratio, *, loc=None, ip=None) -> Float32:
    """ceil(log2(ratio)), rounded to FP32 before the ceil, for 0 < ratio < 512."""
    # A positive mantissa rounds back to the integer in log2 for at most
    # one mantissa step at exponents 4..7 and two at exponent 8.
    return Float32(
        _ptx(
            "{ .reg .s32 e,m,c; .reg .pred up; "
            "shr.u32 e, $1, 23; sub.s32 e,e,127; "
            "and.b32 m,$1,0x7fffff; shr.s32 c,e,2; setp.gt.s32 up,m,c; "
            "selp.s32 c,1,0,up; add.s32 e,e,c; max.s32 e,e,0; cvt.rn.f32.s32 $0,e; }",
            [ratio],
            "=f,f",
            loc,
            ip,
            Float32.mlir_type,
        )
    )


@dsl_user_op
def _clear_state_vector(addr, *, loc=None, ip=None) -> None:
    _ptx("st.global.v4.b32 [$0], {0, 0, 0, 0};", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def _unpack_query(word, *, loc=None, ip=None) -> list[Int32]:
    """Convert four E4M3 values to two packed half pairs."""
    ty = llvm.StructType.get_literal([Int32.mlir_type] * 2)
    result = _ptx(
        "{ .reg .b16 a,b; mov.b32 {a,b}, $2; "
        "cvt.rn.f16x2.e4m3x2 $0, a; cvt.rn.f16x2.e4m3x2 $1, b; }",
        [word],
        "=r,=r,r",
        loc,
        ip,
        ty,
    )
    return [
        Int32(llvm.extractvalue(Int32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(2)
    ]


@dsl_user_op
def _pack_query(a, b, scale, *, loc=None, ip=None) -> Int32:
    """Scale exactly in half precision, rounding subnormals once on conversion to E4M3."""
    return _i32(
        "{ .reg .b16 a,b; .reg .b32 x,y; "
        "mul.rn.f16x2 x, $1, $3; mul.rn.f16x2 y, $2, $3; "
        "cvt.rn.satfinite.e4m3x2.f16x2 a, x; cvt.rn.satfinite.e4m3x2.f16x2 b, y; "
        "mov.b32 $0, {a,b}; }",
        [a, b, scale],
        "r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def red_add_global(addr, val, *, loc=None, ip=None) -> None:
    _ptx("red.relaxed.gpu.global.add.s32 [$0], $1;", [Int64(addr), Int32(val)], "l,r", loc, ip)


@dsl_user_op
def red_add_release_global(addr, val, *, loc=None, ip=None) -> None:
    _ptx("red.release.gpu.global.add.s32 [$0], $1;", [Int64(addr), Int32(val)], "l,r", loc, ip)


@dsl_user_op
def red_add_shared(addr, val, *, loc=None, ip=None) -> None:
    _ptx("red.shared.add.u32 [$0], $1;", [Int32(addr), Int32(val)], "r,r", loc, ip)


@dsl_user_op
def red_inc_global_if(addr, pred, *, loc=None, ip=None) -> None:
    op = "{ .reg .pred p; setp.ne.b32 p, $1, 0; @p red.global.add.u32 [$0], 1; }"
    _ptx(op, [Int64(addr), Int32(pred)], "l,r", loc, ip)


@dsl_user_op
def st_shared_u16(addr, val, *, loc=None, ip=None) -> None:
    _ptx("st.shared.u16 [$0], $1;", [Int32(addr), Int32(val)], "r,r", loc, ip)


@dsl_user_op
def ld_shared_u16(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.shared.u16 $0, [$1];", [Int32(addr)], "r", loc, ip)


@dsl_user_op
def st_shared_i32(addr, val, *, loc=None, ip=None) -> None:
    _ptx("st.shared.b32 [$0], $1;", [Int32(addr), Int32(val)], "r,r", loc, ip)


@dsl_user_op
def ld_shared_i32(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.shared.b32 $0, [$1];", [Int32(addr)], "r", loc, ip)


@dsl_user_op
def match_any_sync(val, *, loc=None, ip=None) -> Int32:
    return _i32("match.any.sync.b32 $0, $1, 0xffffffff;", [Int32(val)], "r", loc, ip)


@dsl_user_op
def l2_evict_last_policy(*, loc=None, ip=None) -> Int64:
    op = "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;"
    return Int64(_asm(Int64.mlir_type, [], op, "=l", loc, ip))


@dsl_user_op
def st_global_u16_policy(addr, val, policy, *, loc=None, ip=None) -> None:
    op = "st.global.L2::cache_hint.u16 [$0], $1, $2;"
    _ptx(op, [Int64(addr), Int32(val), Int64(policy)], "l,r,l", loc, ip)


@dsl_user_op
def ldg_cg_v4(addr, *, loc=None, ip=None) -> list[Int32]:
    return _v4("ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_relaxed_v4(addr, *, loc=None, ip=None) -> list[Int32]:
    return _v4("ld.relaxed.gpu.global.v4.b32 {$0, $1, $2, $3}, [$4];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None) -> list[Int32]:
    """Load four words from a 16-byte aligned score or histogram address."""
    return _v4("ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", [Int32(addr)], "r", loc, ip)


@dsl_user_op
def hset2_ge(a, b, *, loc=None, ip=None) -> Int32:
    """Each half is 1.0 when the corresponding FP16 score meets its gate, zero otherwise."""
    return _i32("set.ge.f16x2.f16x2 $0, $1, $2;", [Int32(a), Int32(b)], "r,r", loc, ip)


@dsl_user_op
def bfind_u32(x, *, loc=None, ip=None) -> Int32:
    return _i32("bfind.u32 $0, $1;", [Int32(x)], "r", loc, ip)


@dsl_user_op
def atom_add_global(addr, val, *, loc=None, ip=None) -> Int32:
    op = "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;"
    return _i32(op, [Int64(addr), Int32(val)], "l,r", loc, ip)


@dsl_user_op
def ld_acquire_gpu(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.acquire.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_relaxed_gpu(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.relaxed.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def st_relaxed_gpu(addr, val, *, loc=None, ip=None) -> None:
    _ptx("st.relaxed.gpu.global.b32 [$0], $1;", [Int64(addr), Int32(val)], "l,r", loc, ip)


@dsl_user_op
def st_global_i32(addr, val, *, loc=None, ip=None) -> None:
    _ptx("st.global.b32 [$0], $1;", [Int64(addr), Int32(val)], "l,r", loc, ip)


_PRED_V4 = (
    "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
    "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; @p "
)


@dsl_user_op
def ld_v4_if(addr, pred, *, loc=None, ip=None) -> list[Int32]:
    op = _PRED_V4 + "ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }"
    return _v4(op, [Int64(addr), Int32(pred)], "l,r", loc, ip)


@dsl_user_op
def ldg_cg_v4_if(addr, pred, *, loc=None, ip=None) -> list[Int32]:
    op = _PRED_V4 + "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4]; }"
    return _v4(op, [Int64(addr), Int32(pred)], "l,r", loc, ip)


@dsl_user_op
def ld_s32_if(addr, pred, *, loc=None, ip=None) -> Int32:
    op = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.nc.s32 $0, [$1]; }"
    return _i32(op, [Int64(addr), Int32(pred)], "l,r", loc, ip)


@dsl_user_op
def ld_f32x2_if(addr, pred, *, loc=None, ip=None) -> list[Float32]:
    op = (
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; mov.b32 $0, 0; mov.b32 $1, 0; "
        "@p ld.global.nc.v2.f32 {$0, $1}, [$2]; }"
    )
    ty = llvm.StructType.get_literal([Float32.mlir_type] * 2)
    res = _ptx(op, [Int64(addr), Int32(pred)], "=f,=f,l,r", loc, ip, ty)
    return [
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(2)
    ]


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """``fence.proxy.async.global``: orders this thread's generic-proxy view of global memory
    before its later async-proxy (TMA) accesses."""
    _asm(None, [], "fence.proxy.async.global;", "", loc, ip)


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    """``fence.acq_rel.gpu``: orders this thread's memory operations for the GPU's threads."""
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def fence_acq_rel_cluster(*, loc=None, ip=None) -> None:
    """``fence.acq_rel.cluster``: after an mbarrier wait (CTA-scope acquire) on arrivals that
    were released at cluster scope, before reading what the arriving CTAs wrote."""
    _asm(None, [], "fence.acq_rel.cluster;", "", loc, ip)


@dsl_user_op
def nanosleep(ns: Int32, *, loc=None, ip=None) -> None:
    """Suspend the thread for about ``ns`` nanoseconds (polling backoff)."""
    _asm(None, [Int32(ns).ir_value(loc=loc, ip=ip)], "nanosleep.u32 $0;", "r", loc, ip)


def snap_gate_z(z: float, name: str = "z") -> float:
    """Snap near-representable margins to the grid where 4 z² is integral."""
    z = float(z)
    q = 4 * z * z
    if z >= 0 and abs(q - round(q)) <= 0.001:
        return math.sqrt(round(q)) / 2
    lo = max(math.floor(q), 0)
    near = " or ".join((f"{math.sqrt(k) / 2:.6g}" for k in (lo, lo + 1)))
    raise ValueError(
        f"{name} must be non-negative with 4 z^2 an integer (nearest: {near}), got {z}"
    )


def samples_offset(scores_stride: int, sample_stride: int) -> int:
    """Return the start of the compact sample array in each FP16 score row."""
    return (scores_stride - LOW_HIST_SCORES) * sample_stride // (sample_stride + 1)


@dataclass(frozen=True)
class _ScanConfig:
    """All compile-time choices. Lengths, table strides and pointers stay dynamic."""

    max_active_clusters: int
    k_cap: int
    page_size: int
    index_heads: int
    num_heads: int
    rows_per_request: int
    scan_qn: int
    pair_rows: bool
    inline_rescale: bool
    has_clear_states: bool
    weight_dtype: torch.dtype
    vector_q: bool
    q_lead: int | None
    w_lead: int | None
    sample_stride: int
    sample_block: int
    sample_z: float
    topk: int
    direct_limit: int
    single_scan: bool
    wide_tail: bool
    scan_ring_stages: int
    scan_acc_stages: int
    chunk_steps: int
    scan_groups: int
    scan_loader_ptx: bool
    local_scores: bool
    warp_gate: bool
    aggregate_scored: bool
    batch_q4: bool
    pipeline_q4: bool
    logical_q4: bool
    stagger_q4: bool
    locality_gates: bool
    packed_q4: bool
    striped_q4: bool
    list_coalesce: bool
    umma_ptx: bool
    scan_evict_first: bool
    scan_evict_min_keys: int
    prepare_step: bool
    cache_plan: bool
    scan_plan_given: bool
    scan_plan_regs: bool
    sample_lane_adds: bool
    smem_sample_hist: bool
    smem_hist_samples: int
    short_list_steps: int
    owner_gate: bool
    list_ns: int
    retire: str
    list_gates: bool
    dist_gates: bool
    list_window: bool
    wide_list: bool
    pdl: bool
    fuse_rope: bool
    rope_latent: bool
    rope_qkv: bool


class _V2Scan:
    DESC_SW128_K = 0x4000404000010000
    ROPE_WARPS = 14
    ROPE_PREP = 2
    ROPE_BATCH = 8
    SCAN_RANGE_REGS = 8
    SCAN_PLAN_REGS_FROM = 96
    SCAN_PLAN_PREFETCH_PAGES = 4
    ITEM_MAIN = 0
    ITEM_LIST = 1
    ITEM_GATE = 2
    ITEM_CLOSE = 3
    ITEM_LOW = 4
    (LT_START, LT_LEN, LT_GATE, LT_BASE) = (0, 32, 64, 192)
    LT_LOW = 224
    LOW_ITEM_ROWS = 32
    PAIR_BIT_0 = 29
    LIST_GATE_SLOTS = 16
    SHORT_LIST_MAX_STEPS = 8
    SHORT_LIST_CAPACITY = 64
    SHORT_PAGES = 512
    SHORT_MASKS = SHORT_PAGES + 4 * SHORT_LIST_CAPACITY
    (SG_HI, SG_NEED, SG_GATE) = (0, 16, 32)
    cluster_shape_mnk = (2, 1, 1)
    scan_mma_warp_id = 8
    scan_load_warp_id = 9
    descriptor_warp_id = 10
    tmem_warp_id = 11
    scan_group_warps = (1, 0, 3)
    threads_per_warp = 32
    threads_per_cta = 512
    gate_barrier_id = 8
    rope_barrier_id = 9
    first_q_barrier_id = 10
    tail_q_barrier_id = 11
    second_q_barrier_id = 12
    scan_tile = 128
    index_dim = 128
    latent_dim = _LATENT
    rope_dim = _ROPE
    scan_item_slots = 3
    item_words = 5

    def __init__(self, config: _ScanConfig) -> None:
        self.cfg = config
        self.vector_q4_list = (
            config.batch_q4 and config.list_gates and config.vector_q and config.scan_plan_given
        )
        self.q_max = FP16_SAFE_DOT / (self.index_dim**0.5 * 448.0)
        self.streaming_q1 = (
            config.scan_plan_given
            and config.scan_qn == 1
            and config.scan_evict_min_keys > 0
            and not (config.list_gates or config.dist_gates)
        )
        # Keep two mask rounds in flight on deep Q1 pipelines. The other
        # windowed scans spend the registers on gate and prefix lookahead.
        self.wide_masks = config.wide_list and not (
            config.scan_qn == 1 and config.scan_ring_stages > 6
        )
        self.idx_pages_per_tile = self.scan_tile // config.page_size
        self.item_blk_regs = (config.chunk_steps * self.idx_pages_per_tile + 31) // 32
        self.scan_n = config.scan_qn * config.index_heads
        # A 4 x 64 query leaves room for only two physical TMEM slots.
        # A separate ready barrier for each group removes turn polling. Step
        # s+2 waits for every reader of s in both CTAs before it can reuse the
        # same slot, so s+3 cannot signal the same group prematurely.
        self.scan_ready_stages = config.scan_groups if config.logical_q4 else config.scan_acc_stages
        self.poll_turn = config.scan_groups > self.scan_ready_stages
        self.early_q4 = config.pipeline_q4 and config.stagger_q4
        self.scan_sc_stages = config.scan_ring_stages + max(
            config.scan_acc_stages, config.scan_groups
        )
        self.list_cap = config.k_cap * (2 if config.pair_rows else 1)
        self.sample_z4 = round(4 * config.sample_z * config.sample_z)
        self.sample_offset = config.sample_stride // 2 * config.sample_block
        self.sample_period = config.sample_stride * config.sample_block
        self.sample_compact = config.sample_block == 1
        self.smem_hist_from = config.smem_hist_samples * config.sample_stride
        self.scan_mma_tiler = (2 * self.scan_tile, self.scan_n, self.index_dim)
        self.tmem_ptr_sync_bar = pipeline.NamedBarrier(
            barrier_id=1, num_threads=(2 + 4 * config.scan_groups) * self.threads_per_warp
        )
        self.hist_words = 256 * 4 * config.scan_groups + 8
        self.scan_w_slot = (self.scan_n + 63) // 64 * 64
        self.scan_tile_bytes = self.scan_tile * self.index_dim
        self.scan_scale_bytes = self.scan_tile * 4
        self.scan_q_bytes = self.scan_n // 2 * self.index_dim
        self.scan_w_bytes = self.scan_n * 2
        self._setup_list_storage()

    def _setup_list_storage(self) -> None:
        """Partition the retired K ring into masks, counts, block IDs, scores and gate scratch."""
        kc_bytes = self.scan_tile_bytes * self.cfg.scan_ring_stages
        self.list_gate_off = kc_bytes - (
            self.LIST_GATE_SLOTS * (1024 + 12) if self.cfg.list_gates else 0
        )
        nw = self._list_pass_rows()
        self.list_raw_rounds = 0
        bytes_per_tile = 36 * nw + 4 * self.idx_pages_per_tile
        available = self.list_gate_off - 4 * nw - 15  # sentinel counts and raw-score alignment
        if self.cfg.list_window:
            per_round = 2 * self.cfg.scan_groups * 4 * 256 * nw
            self.list_raw_rounds = min(8, max(2, kc_bytes // 2 // per_round))
            available -= self.list_raw_rounds * per_round
        else:
            bytes_per_tile += 256 * nw
        self.list_stash_tiles = available // bytes_per_tile
        if self.list_stash_tiles <= 0:
            raise ValueError("K ring is too small for list staging")
        self.short_list = (
            self.cfg.short_list_steps > 0
            and self.cfg.local_scores
            and self.cfg.scan_qn == self.cfg.rows_per_request == 1
            and not self.cfg.pair_rows
            and not self.cfg.dist_gates
        )
        central_short = self.short_list and self.cfg.warp_gate and not self.cfg.list_gates
        self.private_short = (
            central_short
            and self.cfg.short_list_steps <= self.SHORT_LIST_CAPACITY
            and not self.cfg.list_coalesce
            and not self.cfg.smem_sample_hist
            and self.cfg.aggregate_scored
            and self.cfg.retire != "stock"
        )
        self.early_list = (
            self.private_short
            and self.cfg.retire == "early_publish"
            and self.cfg.sample_stride == 8
            and self.cfg.sample_block == 16
            and (self.cfg.short_list_steps <= self.SHORT_LIST_MAX_STEPS or self.streaming_q1)
        )
        self.owner_gate = central_short and self.cfg.owner_gate
        self.owner_slot = 256 * 4 * self.cfg.scan_groups + 2  # After the high byte and rank.

    @cute.jit
    def _n_steps(self, length: Int32) -> Int32:
        """Pair steps (two 128-key index tiles each) of a row of ``length`` keys."""
        steps = (length + 2 * self.scan_tile - 1) // (2 * self.scan_tile)
        if length <= self.cfg.direct_limit:
            steps = Int32(0)
        return steps

    @cute.jit
    def _n_samples(self, length: Int32) -> Int32:
        """Count sample keys below the causal length, including a partial last block."""
        if cutlass.const_expr(self.cfg.sample_block == 1):
            tiles = length // self.scan_tile
            rest = cutlass.max(
                length - tiles * self.scan_tile - tiles % self.cfg.sample_stride, Int32(0)
            )
            n = (
                tiles * (self.scan_tile // self.cfg.sample_stride)
                + (rest + self.cfg.sample_stride - 1) // self.cfg.sample_stride
            )
        else:
            x = cutlass.max(length - self.sample_offset, Int32(0))
            full = x // self.sample_period
            n = full * self.cfg.sample_block + cutlass.min(
                x - full * self.sample_period, Int32(self.cfg.sample_block)
            )
        return n

    @cute.jit
    def _single_sample(self, pos):
        """Rotate the sampling phase by one position per tile for single-key samples."""
        return pos % self.cfg.sample_stride == pos // self.scan_tile % self.cfg.sample_stride

    @cute.jit
    def _gate_rank(self, length: Int32) -> Int32:
        """Select rank ceil(e + z sqrt(e)) for e = topk * n / length, or zero to keep all.
        Correct the FP32 estimate with the integer inequality 4 (r L - T)² >= 4 z² T L
        for r L >= T, where T = topk * n."""
        n = self._n_samples(length)
        if cutlass.const_expr(
            self.cfg.topk == 2048 and self.cfg.sample_stride == 8 and self.sample_z4 == 1
        ):
            if cutlass.const_expr(self.wide_masks):
                # Let x = (8n - L) / L. The target differs from 264 by
                # x * (256 + 8 / (sqrt(1 + x) + 1)). For |264x| <= 1
                # the sign alone determines the ceiling, even on causal tails.
                delta = n * self.cfg.sample_stride - length
                rank = Int32(264) + Int32(delta > 0)
                if 264 * cutlass.max(delta, -delta) > length:
                    rank = self._estimate_rank(length, n)
            else:
                rank = Int32(264)
                if n * self.cfg.sample_stride != length:
                    rank = self._estimate_rank(length, n)
        else:
            rank = self._estimate_rank(length, n)
        if length <= self.cfg.topk or rank > n:
            rank = Int32(0)
        return rank

    @cute.jit
    def _estimate_rank(self, length: Int32, n: Int32) -> Int32:
        big_l = cutlass.max(length, Int32(1))
        rank = cutlass.max((self.cfg.topk * n + big_l - 1) // big_l, Int32(1))
        if cutlass.const_expr(self.sample_z4 > 0):
            t = Int64(self.cfg.topk) * Int64(n)
            ll = Int64(big_l)
            e = Float32(self.cfg.topk * n) / Float32(big_l)
            est = e + Float32(self.cfg.sample_z) * cute.math.sqrt(e, fastmath=True)
            rank = cutlass.max(Int32(est), Int32(1))
            for _ in cutlass.range_constexpr(3):
                d = Int64(rank - 1) * ll - t
                down = Int32(0)
                if rank > 1:
                    if d >= 0:
                        if 4 * d * d >= self.sample_z4 * t * ll:
                            down = Int32(1)
                rank = rank - down
            for _ in cutlass.range_constexpr(3):
                d = Int64(rank) * ll - t
                up = Int32(1)
                if d >= 0:
                    if 4 * d * d >= self.sample_z4 * t * ll:
                        up = Int32(0)
                rank = rank + up
        return rank

    @cute.jit
    def _has_sample_gate(self, length: Int32) -> cutlass.Boolean:
        # For z=1/2 the rank fits iff 4*n*(L-K)^2 >= K*L and L>K.
        # The first satisfying length is the first sample in tile 16.
        if cutlass.const_expr(
            self.cfg.topk == 2048
            and self.cfg.sample_stride == 8
            and self.cfg.sample_block == 16
            and self.sample_z4 == 1
        ):
            return length >= 2113
        return self._gate_rank(length) > 0

    @cute.jit
    def _scan_range(self, mCtxLens: cute.Tensor, cluster, clusters):
        """Compute the same equal-step slice as scan_plan when no plan is supplied."""
        if cutlass.const_expr(self.cfg.scan_plan_regs):
            return self._scan_range_regs(mCtxLens, cluster, clusters)
        row0, off0, p0, p1 = self._scan_range_walk_loads(mCtxLens, cluster, clusters)
        batch = self._rows(mCtxLens) // self.cfg.scan_qn
        r = cutlass.min(row0 + cute.arch.lane_idx(), batch - 1)
        return row0, off0, p0, p1, self._scan_len(mCtxLens, r)

    @cute.jit
    def _scan_range_walk_loads(self, mCtxLens: cute.Tensor, cluster, clusters):
        """Locate a small batch slice with one length per lane."""
        lane = cute.arch.lane_idx()
        batch = self._rows(mCtxLens) // self.cfg.scan_qn
        total = Int32(0)
        for r in cutlass.range(lane, batch, 32, unroll=1):
            n = self._n_steps(self._scan_len(mCtxLens, r))
            total = total + n
        for s in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        p0 = cluster * total // clusters
        p1 = (cluster + 1) * total // clusters
        return self._find_slice(mCtxLens, batch, p0, p1, 0, batch, Int32(0), Int32(0))

    @cute.jit
    def _warp_prefix(self, value):
        lane = cute.arch.lane_idx()
        incl = value
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= 1 << d:
                incl += up
        return incl

    @cute.jit
    def _find_slice(self, mCtxLens, batch, p0, p1, first, row0, off0, carry):
        lane = cute.arch.lane_idx()
        for base in cutlass.range(first, batch, 32, unroll=1):
            r = base + lane
            n = Int32(0)
            if r < batch:
                n = self._n_steps(self._scan_len(mCtxLens, r))
            incl = self._warp_prefix(n)
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= p0 and (p0 < start + n))
            if hit != 0 and row0 == batch:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row0 = base + first
                off0 = p0 - cute.arch.shuffle_sync(start, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        return (row0, off0, p0, p1)

    @cute.jit
    def _scan_range_regs(self, mCtxLens: cute.Tensor, cluster, clusters):
        """Cache the first 256 row lengths across the warp, then walk any remaining rows."""
        lane = cute.arch.lane_idx()
        batch = self._rows(mCtxLens) // self.cfg.scan_qn
        nreg = self.SCAN_RANGE_REGS
        span = 32 * nreg
        lens = [
            self._scan_len(mCtxLens, cutlass.min(nreg * lane + i, batch - 1)) for i in range(nreg)
        ]
        steps = []
        for i in cutlass.range_constexpr(nreg):
            n_i = self._n_steps(lens[i])
            if nreg * lane + i >= batch:
                n_i = Int32(0)
            steps.append(n_i)
        mine = Int32(0)
        for i in cutlass.range_constexpr(nreg):
            mine = mine + steps[i]
        total = mine
        for r in cutlass.range(span + lane, batch, 32, unroll=1):
            total = total + self._n_steps(self._scan_len(mCtxLens, r))
        for s in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        p0 = cluster * total // clusters
        p1 = (cluster + 1) * total // clusters
        row0 = batch
        off0 = Int32(0)
        incl = self._warp_prefix(mine)
        start = incl - mine
        hit = cute.arch.vote_ballot_sync(mine > 0 and start <= p0 and (p0 < start + mine))
        r_in = Int32(0)
        o_in = Int32(0)
        run = start
        found = Int32(0)
        for i in cutlass.range_constexpr(nreg):
            if found == 0 and steps[i] > 0 and (p0 < run + steps[i]):
                r_in = Int32(i)
                o_in = p0 - run
                found = Int32(1)
            run = run + steps[i]
        if hit != 0:
            src = Int32(cute.arch.popc((hit & -hit) - 1))
            row0 = nreg * src + cute.arch.shuffle_sync(r_in, src)
            off0 = cute.arch.shuffle_sync(o_in, src)
        carry = cute.arch.shuffle_sync(incl, 31)
        row0, off0, p0, p1 = self._find_slice(mCtxLens, batch, p0, p1, span, row0, off0, carry)
        x = cutlass.min(row0 + lane, batch - 1)
        lens0 = Int32(0)
        for i in cutlass.range_constexpr(nreg):
            v = cute.arch.shuffle_sync(lens[i], x // nreg % 32)
            if x % nreg == i:
                lens0 = v
        if x >= span:
            lens0 = self._scan_len(mCtxLens, x)
        return (row0, off0, p0, p1, lens0)

    @cute.jit
    def _scan_next(self, mCtxLens: cute.Tensor, lens_reg, row0, row, off, pos, p1):
        length = self._scan_len_value(lens_reg, mCtxLens, row0, row)
        n_steps = self._n_steps(length)
        count = cutlass.max(
            cutlass.min(cutlass.min(Int32(self.cfg.chunk_steps), n_steps - off), p1 - pos),
            Int32(0),
        )
        nxt_row = row
        nxt_off = off + count
        if nxt_off >= n_steps:
            nxt_row = row + 1
            nxt_off = Int32(0)
        return (row, off, count, length, nxt_row, nxt_off, pos + count)

    @cute.jit
    def _item_blocks(self, scan: SimpleNamespace, row, begin, length):
        """Hold up to 64 page IDs per warp. Clamp padded pages to the last valid page."""
        lane = cute.arch.lane_idx()
        n_pages = (length + self.cfg.page_size - 1) // self.cfg.page_size
        ppt = self.idx_pages_per_tile
        regs = []
        for r in cutlass.range_constexpr(self.item_blk_regs):
            i = 32 * r + lane
            step = begin + i // ppt
            page = (2 * step + scan.cta) * ppt + i % ppt
            page = cutlass.max(cutlass.min(page, n_pages - 1), 0)
            regs.append(scan.mIdxBT[self._scan_request(row), page])
        if cutlass.const_expr(self.item_blk_regs == 1):
            regs.append(regs[0])
        return (regs[0], regs[1])

    @cute.jit
    def _acc_turn_wait(self, scan: SimpleNamespace, s: Int32, acc_i: Int32):
        """Prevent a faster group from observing the previous use of the same TMEM slot."""
        if cutlass.const_expr(self.poll_turn):
            use = s // self.cfg.scan_acc_stages
            if use > 0:
                if cute.arch.lane_idx() == 0:
                    while ld_shared_i32(scan.acc_cnt + acc_i * 4) < 4 * use:
                        nanosleep(Int32(20))
                cute.arch.sync_warp()

    @cute.jit
    def _acc_turn_done(self, scan: SimpleNamespace, acc_i: Int32):
        """This warp's step on stage ``acc_i`` is consumed (from one elected lane)."""
        if cutlass.const_expr(self.poll_turn):
            red_add_shared(scan.acc_cnt + acc_i * 4, Int32(1))

    @cute.jit
    def _state_addr(self, states_base: Int64, row) -> Int64:
        """Words 0, 2, 3 and 4 hold list count, scored steps, ready gate and FP16 bits.
        Words 32..287 hold the ordered high-byte sample histogram.
        """
        return states_base + Int64(row) * (STATE_WORDS * 4)

    @cute.jit
    def _low_hist_addr(self, scan: SimpleNamespace, row) -> Int64:
        """Distributed gates: row ``row``'s low-byte histogram (256 int32), past its key scores
        in the scores buffer (zeroed by the kernel, :meth:`_zero_low_hists`)."""
        return (
            scan.scores_base
            + (Int64(row) * scan.scores_stride + scan.scores_stride - LOW_HIST_SCORES) * 2
        )

    @cute.jit
    def _zero_low_hists(self, scan: SimpleNamespace, group: Int32):
        """CTA 0 clears each row starting in this slice. Fence before publishing any samples."""
        lane = cute.arch.lane_idx()
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nthr = self.cfg.scan_groups * 128
        t = wid * 32 + lane
        if scan.cta == 0:
            r = scan.row0
            off = scan.off0
            pos = scan.p0
            while pos < scan.p1:
                length = self._scan_len_value(scan.lens0, scan.mCtxLens, scan.row0, r)
                if off == 0 and length > self.cfg.direct_limit and t < 256:
                    st_global_i32(self._low_hist_addr(scan, r) + t * 4, Int32(0))
                pos = pos + self._n_steps(length) - off
                off = Int32(0)
                r = r + 1
            fence_gpu()
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _request(self, row):
        """The request of query row ``row`` (its block-table row)."""
        return row // self.cfg.rows_per_request

    @cute.jit
    def _scan_request(self, srow):
        """The request of scan row ``srow``."""
        return srow // (self.cfg.rows_per_request // self.cfg.scan_qn)

    @cute.jit
    def _rows(self, lens: cute.Tensor) -> Int32:
        return lens.shape[0] * (self.cfg.rows_per_request if self.cfg.prepare_step else 1)

    @cute.jit
    def _row_len(self, lens: cute.Tensor, row: Int32) -> Int32:
        if cutlass.const_expr(self.cfg.prepare_step):
            n = self.cfg.rows_per_request
            return cutlass.max(lens[row // n] - (n - 1) + row % n, 0)
        return lens[row]

    @cute.jit
    def _publish_step(
        self, scan: SimpleNamespace, plan: Optional[cute.Tensor], rows: cute.Tensor
    ) -> None:
        """The first selector publishes causal lengths and the reusable plan for this step."""
        lane = cute.arch.lane_idx()
        cluster = scan.cluster
        if cutlass.const_expr(self.cfg.rows_per_request > 1):
            first = 32 * (2 * cluster + scan.cta) + lane
            for row in cutlass.range(first, scan.batch, 64 * scan.clusters, unroll=1):
                rows[row] = self._row_len(scan.mCtxLens, row)
        if cutlass.const_expr(self.cfg.cache_plan):
            if scan.cta == 0:
                if lane == 0:
                    plan[cluster, 0] = scan.row0
                    plan[cluster, 1] = scan.off0
                    plan[cluster, 2] = scan.p0
                    plan[cluster, 3] = scan.p1
                plan[cluster, 4 + lane] = scan.lens0
                live = Int32(0)
                for r in cutlass.range(lane, scan.srows, 32, unroll=1):
                    live += self._scan_len(scan.mCtxLens, r)
                for i in cutlass.range_constexpr(5):
                    live += cute.arch.shuffle_sync_bfly(live, offset=1 << i)
                if lane == 0:
                    plan[cluster, PLAN_LIVE_KEYS] = live
            # Match the precomputed plan, including padding beyond a short first item.
            r = cutlass.min(scan.row0, scan.srows - 1)
            length = cute.arch.shuffle_sync(scan.lens0, 0)
            last = cutlass.max((length - 1) // self.cfg.page_size, 0)
            ppt = self.idx_pages_per_tile
            for j in cutlass.range_constexpr(0, PLAN_BLOCKS, 32):
                i = j + lane
                page = (2 * (scan.off0 + i // ppt) + scan.cta) * ppt + i % ppt
                block = Int32(0)
                if scan.row0 < scan.srows:
                    block = scan.mIdxBT[self._scan_request(r), cutlass.min(page, last)]
                plan[cluster, PLAN_BLOCK_IDS + scan.cta * PLAN_BLOCKS + i] = block

    @cute.jit
    def _scan_len(self, mCtxLens: cute.Tensor, srow) -> Int32:
        """Keys scan row ``srow`` scans: those of its last (longest) query row."""
        return self._row_len(mCtxLens, (srow + 1) * self.cfg.scan_qn - 1)

    @cute.jit
    def _scan_len_value(self, reg, mCtxLens: cute.Tensor, row0, srow):
        """The warp caches the first 32 scan lengths of the slice in registers."""
        k = srow - row0
        value = cute.arch.shuffle_sync(reg, k % 32)
        if k >= 32:
            value = self._scan_len(mCtxLens, srow)
        return value

    @cute.jit
    def _list_addr(self, lists_base: Int64, row) -> Int64:
        return lists_base + Int64(row) * (self.cfg.k_cap * 4)

    @cute.jit
    def _emit_direct_rows(
        self, scan: SimpleNamespace, bidx: Int32, t: Int32, threads: cutlass.Constexpr
    ) -> None:
        """Distribute complete lists over CTAs independently of the scoring slices."""
        stride = 2 if self.cfg.pair_rows else 1
        page = self.cfg.page_size
        for row in cutlass.range(bidx * stride, scan.batch, 2 * scan.clusters * stride, unroll=1):
            if cutlass.const_expr(threads == self.threads_per_cta and self.vector_q4_list):
                # The entire CTA participates only when the plan has no scored items.
                direct = cutlass.Boolean(True)
            else:
                extent = self._scan_len(scan.mCtxLens, row // self.cfg.scan_qn)
                direct = extent <= self.cfg.direct_limit
            if direct:
                # The later query owns the longer causal prefix in a pair.
                length = cutlass.max(self._row_len(scan.mCtxLens, row + stride - 1), 0)
                if t == 0:
                    st_global_i32(self._state_addr(scan.states_base, row), length)
                dst = self._list_addr(scan.lists_base, row)
                for slot in cutlass.range(t, cutlass.min(length, self.list_cap), threads, unroll=1):
                    # Match the descending eight-key groups, including a partial last group.
                    key = cutlass.min(slot | 7, length - 1) - (slot & 7)
                    block = scan.mMlaBT[self._request(row), key // page]
                    block = block * scan.mla_block_scale + scan.mla_block_offset
                    entry = block * page + key % page
                    if cutlass.const_expr(self.cfg.pair_rows):
                        flags = Int32(2) | Int32(key < length - 1)
                        entry = entry | flags << self.PAIR_BIT_0
                    st_global_i32(dst + Int64(slot) * 4, entry)

    @cute.jit
    def scan_load(self, scan: SimpleNamespace):
        """Stage the next item's page IDs while issuing this item's TMA loads."""
        ring = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.cfg.scan_ring_stages
        )
        sc_ring = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.scan_sc_stages
        )
        islot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.scan_item_slots
        )
        gIK = cute.local_tile(
            scan.mIdxK, (self.cfg.page_size, self.index_dim), coord=(None, None, None)
        )
        sIK_tma = cute.make_tensor(scan.sIK.iterator, scan.a_tma_view.outer)
        (tIKs, tIKg) = cpasync.tma_partition(
            scan.tma_atom_ik, 0, cute.make_layout(1), sIK_tma, cute.group_modes(gIK, 0, 2)
        )
        s_view = cute.make_layout(
            (self.cfg.page_size, self.idx_pages_per_tile, self.scan_sc_stages),
            stride=(1, self.cfg.page_size, self.scan_tile),
        )
        sIS_tma = cute.make_tensor(scan.sIS.iterator, s_view)
        gIS = cute.local_tile(scan.mIdxS, (self.cfg.page_size,), coord=(None, None))
        (tISs, tISg) = cpasync.tma_partition(scan.tma_atom_is, 0, cute.make_layout(1), sIS_tma, gIS)
        if cutlass.const_expr(not self.cfg.inline_rescale):
            gIQ = cute.local_tile(
                scan.mIdxQ, cute.slice_(self.scan_mma_tiler, (0, None, None)), (None, None, None)
            )
            tCgB = scan.tiled_mma.get_slice(scan.cta).partition_B(gIQ)
            (tIQs, tIQg) = cpasync.tma_partition(
                scan.tma_atom_iq,
                0,
                cute.make_layout(1),
                cute.group_modes(scan.sIQ, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            tIQg = tIQg[None, 0, None, None]
        if cutlass.const_expr(self.cfg.scan_evict_first):
            scan = SimpleNamespace(**vars(scan), l2_policy=self._scan_l2_policy(scan))
        if cutlass.const_expr(not self.cfg.inline_rescale):
            gIW = cute.local_tile(scan.mIdxW, (self.scan_n,), coord=(None, None))
            (tIWs, tIWg) = cpasync.tma_partition(
                scan.tma_atom_iw,
                0,
                cute.make_layout(1),
                cute.group_modes(scan.sIW, 0, 1),
                cute.group_modes(gIW, 0, 1),
            )
        lane = cute.arch.lane_idx()
        sItem = scan.sItem
        lens_reg = scan.lens0
        row0 = scan.row0
        p1 = scan.p1
        cur_row = row0
        cur_off = scan.off0
        cur_pos = scan.p0
        have = cur_pos < p1
        row = cur_row
        begin = Int32(0)
        count = Int32(0)
        length = Int32(0)
        blk_reg = Int32(0)
        blk_reg2 = Int32(0)
        if have:
            (row, begin, count, length, cur_row, cur_off, cur_pos) = self._scan_next(
                scan.mCtxLens, lens_reg, row0, cur_row, cur_off, cur_pos, p1
            )
            if cutlass.const_expr(self.cfg.scan_plan_given):
                blk_reg, blk_reg2 = scan.first_blocks
            else:
                (blk_reg, blk_reg2) = self._item_blocks(scan, row, begin, length)
        if cutlass.const_expr(self.cfg.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.cfg.smem_sample_hist):
            for i in cutlass.range_constexpr(2 * self.cfg.scan_qn * 256 // 32):
                st_shared_i32(scan.hist_base + (i * 32 + cute.arch.lane_idx()) * 4, Int32(0))
        while have:
            n_row = row
            n_begin = begin
            n_count = Int32(0)
            n_length = length
            n_blk = blk_reg
            n_blk2 = blk_reg2
            have_next = cur_pos < p1
            publish = count > 0
            item_count = count
            if cutlass.const_expr(self.cfg.inline_rescale or self.cfg.logical_q4):
                # One Q/W transfer per distinct row. Index page IDs are still
                # fetched in bounded chunks within the same item.
                publish = publish and (begin == 0 or (row == row0 and begin == scan.off0))
                item_count = cutlass.min(self._n_steps(length) - begin, p1 - (cur_pos - count))
            if publish:
                cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
                cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
                if lane == 0:
                    sItem[0, islot.index] = row
                    sItem[1, islot.index] = begin
                    sItem[2, islot.index] = item_count
                    sItem[3, islot.index] = length
                    sItem[4, islot.index] = Int32(self.ITEM_MAIN)
                cute.arch.sync_warp()
                q_bar = scan.q_full + islot.index
                w_bar = scan.w_full + islot.index
                if cutlass.const_expr(self.cfg.inline_rescale):
                    # Publish only the item descriptor. The scoring warps publish Q.
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(w_bar)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            q_bar, self.scan_q_bytes, scan.leader
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(w_bar, self.scan_w_bytes)
                    cute.copy(
                        scan.tma_atom_iq,
                        tIQg[None, 0, row],
                        tIQs[None, islot.index],
                        tma_bar_ptr=q_bar,
                    )
                    cute.copy(
                        scan.tma_atom_iw,
                        tIWg[None, 0, row],
                        tIWs[None, islot.index],
                        tma_bar_ptr=w_bar,
                    )
                islot.advance()
            if have_next:
                (n_row, n_begin, n_count, n_length, cur_row, cur_off, cur_pos) = self._scan_next(
                    scan.mCtxLens, lens_reg, row0, cur_row, cur_off, cur_pos, p1
                )
                if n_count > 0:
                    (n_blk, n_blk2) = self._item_blocks(scan, n_row, n_begin, n_length)
            for j in cutlass.range(count, unroll=1):
                ring, sc_ring = self._issue_scan_step(
                    scan, ring, sc_ring, j, blk_reg, blk_reg2, tIKg, tIKs, tISg, tISs
                )
            row = n_row
            begin = n_begin
            count = n_count
            length = n_length
            blk_reg = n_blk
            blk_reg2 = n_blk2
            have = have_next
        if cutlass.const_expr(self.cfg.dist_gates):
            islot = self._load_slice_items(scan, islot, self.ITEM_LOW)
        elif cutlass.const_expr(self.cfg.locality_gates):
            islot = self._load_local_gate_item(scan, islot)
        elif cutlass.const_expr(not self.cfg.list_gates):
            islot = self._load_gate_items_all(scan, islot)
        islot = self._load_slice_items(scan, islot, self.ITEM_LIST)
        cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
        cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
        if lane == 0:
            sItem[4, islot.index] = Int32(self.ITEM_CLOSE)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.w_full + islot.index)

    @cute.jit
    def _scan_l2_policy(self, scan: SimpleNamespace) -> Int64:
        """Count each request's K pages once, using the live device lengths."""
        policy = Int64(L2_EVICT_FIRST)
        if cutlass.const_expr(self.cfg.scan_evict_min_keys > 0):
            if cutlass.const_expr(
                self.cfg.scan_plan_given and self.cfg.scan_qn == self.cfg.rows_per_request
            ):
                total = scan.live_keys
            else:
                lane = cute.arch.lane_idx()
                requests = scan.batch // self.cfg.rows_per_request
                total = Int32(0)
                for r in cutlass.range(lane, requests, 32, unroll=1):
                    total += self._row_len(scan.mCtxLens, (r + 1) * self.cfg.rows_per_request - 1)
                for d in cutlass.range_constexpr(5):
                    total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << d)
            if total < Int32(self.cfg.scan_evict_min_keys):
                policy = Int64(L2_EVICT_NORMAL)
        return policy

    @cute.jit
    def _issue_scan_step(self, scan, ring, sc_ring, j, blk_reg, blk_reg2, tIKg, tIKs, tISg, tISs):
        ppt = self.idx_pages_per_tile
        sc = sc_ring.index
        cute.arch.mbarrier_wait(scan.ring_empty + ring.index, ring.phase)
        cute.arch.mbarrier_wait(scan.sc_empty + sc, sc_ring.phase)
        bar = scan.ring_full + ring.index
        sc_bar = scan.sc_full + sc
        tile_tx = Int32(self.scan_tile_bytes)
        scale_tx = Int32(self.scan_scale_bytes)
        blks = []
        for pg in cutlass.range_constexpr(ppt):
            blk = cute.arch.shuffle_sync(blk_reg, (ppt * j + pg) % 32)
            if cutlass.const_expr(self.item_blk_regs > 1):
                blk_hi = cute.arch.shuffle_sync(blk_reg2, (ppt * j + pg) % 32)
                if ppt * j + pg >= 32:
                    blk = blk_hi
            blks.append(blk)
        if cutlass.const_expr(self.cfg.scan_loader_ptx):
            ik_stage = self._ring_stage_addr(scan, ring.index)
            ik_dsts = [ik_stage + pg * (self.cfg.page_size * self.index_dim) for pg in range(ppt)]
            is_dsts = [Int32(tISs[None, pg, sc].iterator.toint()) for pg in range(ppt)]
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tile_tx, scan.leader)
                cute.arch.mbarrier_arrive_and_expect_tx(sc_bar, scale_tx)
                tma_scan_step(
                    scan.tma_atom_ik,
                    scan.tma_atom_is,
                    ik_dsts,
                    Int32(bar.toint()),
                    is_dsts,
                    Int32(sc_bar.toint()),
                    blks,
                    cache_policy=scan.l2_policy if self.cfg.scan_evict_first else None,
                )
        else:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tile_tx, scan.leader)
                cute.arch.mbarrier_arrive_and_expect_tx(sc_bar, scale_tx)
            for pg in cutlass.range_constexpr(ppt):
                blk = blks[pg]
                if cutlass.const_expr(self.cfg.scan_evict_first):
                    cute.copy(
                        scan.tma_atom_ik,
                        tIKg[None, 0, 0, blk],
                        tIKs[None, pg, ring.index],
                        tma_bar_ptr=bar,
                        cache_policy=scan.l2_policy,
                    )
                    cute.copy(
                        scan.tma_atom_is,
                        tISg[None, 0, blk],
                        tISs[None, pg, sc],
                        tma_bar_ptr=sc_bar,
                        cache_policy=scan.l2_policy,
                    )
                else:
                    cute.copy(
                        scan.tma_atom_ik,
                        tIKg[None, 0, 0, blk],
                        tIKs[None, pg, ring.index],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        scan.tma_atom_is, tISg[None, 0, blk], tISs[None, pg, sc], tma_bar_ptr=sc_bar
                    )
        ring.advance()
        sc_ring.advance()
        return (ring, sc_ring)

    @cute.jit
    def _load_local_gate_item(
        self, scan: SimpleNamespace, islot: pipeline.PipelineState
    ) -> pipeline.PipelineState:
        """Assign row q to CTA floor((2q+1)*clusters/batch) for batch <= 2*clusters."""
        clusters = self.cfg.max_active_clusters
        slot = 2 * scan.cluster + scan.cta
        # Invert the assignment with a nonnegative numerator. Test the upper bound
        # before loading since a slot can be empty, including after the last row.
        row = (slot * scan.batch + clusters - 1) // (2 * clusters)
        mine, rank, steps, length = Int32(-1), Int32(0), Int32(0), Int32(0)
        if (2 * row + 1) * clusters < (slot + 1) * scan.batch:
            length = self._row_len(scan.mCtxLens, row)
            rank = self._gate_rank(length)
            if rank > 0:
                mine = row
                steps = self._n_steps(self._scan_len(scan.mCtxLens, row // self.cfg.scan_qn))
        # Both CTAs must advance the same Q slot even when one has no gate.
        return self._load_side_item(scan, islot, self.ITEM_GATE, mine, rank, steps, length)

    @cute.jit
    def _load_gate_items_all(self, scan: SimpleNamespace, islot: pipeline.PipelineState):
        """Distribute rows cyclically across clusters, alternating gate ownership within each pair."""
        k = Int32(0)
        r = scan.cluster
        while r < scan.batch:
            length = self._row_len(scan.mCtxLens, r)
            # Prepare the ranks and release thresholds while scoring is still in flight.
            rank = self._gate_rank(length)
            if rank > 0:
                mine = Int32(-1)
                if k % 2 == scan.cta:
                    mine = r
                extent = length
                if cutlass.const_expr(self.cfg.scan_qn > 1):
                    extent = self._scan_len(scan.mCtxLens, r // self.cfg.scan_qn)
                islot = self._load_side_item(
                    scan, islot, self.ITEM_GATE, mine, rank, self._n_steps(extent), length
                )
                k = k + 1
            r = r + scan.clusters
        return islot

    @cute.jit
    def _load_slice_items(
        self, scan: SimpleNamespace, islot: pipeline.PipelineState, kind: cutlass.Constexpr
    ):
        """Replay this slice, splitting at the list staging or per-item row limit."""
        row0 = scan.row0
        lens_reg = scan.lens0
        p1 = scan.p1
        limit = self.LOW_ITEM_ROWS if kind == self.ITEM_LOW else self._list_item_rows()
        cur_row = row0
        cur_off = scan.off0
        cur_pos = scan.p0
        while cur_pos < p1:
            first_row = cur_row
            first_off = cur_off
            first_pos = cur_pos
            nrows = Int32(0)
            full = Int32(0)
            while full == 0:
                length = self._scan_len_value(lens_reg, scan.mCtxLens, row0, cur_row)
                avail = self._n_steps(length) - cur_off
                take = cutlass.min(avail, p1 - cur_pos)
                if cutlass.const_expr(kind == self.ITEM_LIST):
                    take = cutlass.min(take, self.list_stash_tiles - (cur_pos - first_pos))
                cur_pos = cur_pos + take
                nrows = nrows + 1
                if take < avail:
                    cur_off = cur_off + take
                    full = Int32(1)
                else:
                    cur_row = cur_row + 1
                    cur_off = Int32(0)
                    if nrows == limit:
                        full = Int32(1)
                if cur_pos >= p1:
                    full = Int32(1)
            # A run of direct rows can fill the row table without contributing a tile.
            if cur_pos > first_pos:
                islot = self._load_side_item(
                    scan,
                    islot,
                    kind,
                    first_row,
                    first_off,
                    cur_pos - first_pos,
                    first_pos - scan.p0,
                )
        return islot

    def _list_item_rows(self) -> int:
        """Scan rows per list item at most (with list gates: their gates fit
        ``LIST_GATE_SLOTS``)."""
        if not self.cfg.list_gates:
            return 32
        return self.LIST_GATE_SLOTS // self._list_pass_rows()

    @cute.jit
    def _load_side_item(
        self,
        scan: SimpleNamespace,
        islot: pipeline.PipelineState,
        kind: int,
        row,
        begin,
        count,
        length,
    ):
        """Publish a gate or list item with plain arrivals on its Q and weight barriers."""
        lane = cute.arch.lane_idx()
        sItem = scan.sItem
        cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
        cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
        if lane == 0:
            sItem[0, islot.index] = row
            sItem[1, islot.index] = begin
            sItem[2, islot.index] = count
            sItem[3, islot.index] = length
            sItem[4, islot.index] = Int32(kind)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.q_full + islot.index, scan.leader)
            cute.arch.mbarrier_arrive(scan.w_full + islot.index)
        islot.advance()
        return islot

    @cute.jit
    def scan_mma(self, scan: SimpleNamespace, tmem_ptr16):
        """The leader issues both CTAs' tiles and multicasts their completion."""
        if scan.cta == 0:
            tiled_mma = scan.tiled_mma
            tCrA = tiled_mma.make_fragment_A(scan.sIK)
            tCrB = tiled_mma.make_fragment_B(scan.sIQ)
            acc_shape = tiled_mma.partition_shape_C(self.scan_mma_tiler[:2])
            acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.cfg.scan_acc_stages))
            tCtAcc = cute.make_tensor(tmem_ptr16, acc_fake.layout)
            ring = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.cfg.scan_ring_stages
            )
            acc = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.cfg.scan_acc_stages
            )
            ready = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.scan_ready_stages
            )
            islot = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.scan_item_slots
            )
            done = Int32(0)
            while done == 0:
                cute.arch.mbarrier_wait(scan.w_full + islot.index, islot.phase)
                if scan.sItem[4, islot.index] == self.ITEM_CLOSE:
                    done = Int32(1)
                else:
                    count = Int32(0)
                    if scan.sItem[4, islot.index] == self.ITEM_MAIN:
                        count = scan.sItem[2, islot.index]
                    cute.arch.mbarrier_wait(scan.q_full + islot.index, islot.phase)
                    for _ in cutlass.range(count, unroll=1):
                        cute.arch.mbarrier_wait(scan.ring_full + ring.index, ring.phase)
                        cute.arch.mbarrier_wait(scan.acc_empty + acc.index, acc.phase)
                        if cutlass.const_expr(self.cfg.umma_ptx):
                            self._scan_mma_ptx(
                                scan, tCtAcc[None, None, None, acc.index], ring.index, islot.index
                            )
                        else:
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for kb in cutlass.range_constexpr(cute.size(tCrA.shape[2])):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc[None, None, None, acc.index],
                                    tCrA[None, None, kb, ring.index],
                                    tCrB[None, None, kb, islot.index],
                                    tCtAcc[None, None, None, acc.index],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(
                                scan.ring_empty + ring.index, scan.pair_mask, tcgen05.CtaGroup.TWO
                            )
                            full_i = ready.index if self.cfg.logical_q4 else acc.index
                            tcgen05.commit(
                                scan.acc_full + full_i, scan.pair_mask, tcgen05.CtaGroup.TWO
                            )
                        ring.advance()
                        acc.advance()
                        if cutlass.const_expr(self.cfg.logical_q4):
                            ready.advance()
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            scan.q_empty + islot.index, scan.pair_mask, tcgen05.CtaGroup.TWO
                        )
                    islot.advance()

    @cute.jit
    def _ring_stage_addr(self, scan: SimpleNamespace, stage) -> Int32:
        return Int32(scan.sIK.iterator.toint()) + stage * self.scan_tile_bytes

    def _scan_mma_ptx(self, scan: SimpleNamespace, acc: cute.Tensor, ring_stage, q_slot):
        """Issue four K=32 MMAs using the 128-byte swizzled K-major descriptors."""
        u = cute.arch.make_warp_uniform
        d_tmem = u(acc.iterator.toint())
        addrs = [
            u(self._ring_stage_addr(scan, ring_stage)),
            u(scan.sIQ.iterator.toint()) + u(q_slot) * (self.scan_n // 2 * self.index_dim),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW128_K, self.DESC_SW128_K],
                [(0, kb * 2, 1, kb * 2) for kb in range(self.index_dim // 32)],
                self.scan_n >> 3 << 17 | 2 * self.scan_tile >> 4 << 24,
                0,
            )

    @cute.jit
    def _load_head(self, scan: SimpleNamespace, row: Int32, t: Int32) -> list[Int32]:
        """Load 16 consecutive channels per lane from a strided FP8 query."""
        heads = self.cfg.index_heads
        h = t // 8
        col = scan.cta * (self.scan_n // 2) + h
        token = row * self.cfg.scan_qn + col // heads
        lane = t % 8
        iq = scan.mIdxQ
        if cutlass.const_expr(self.cfg.vector_q):
            offset = token * iq.stride[0] + (col % heads) * iq.stride[1] + lane * 16
            return ldg_cg_v4((iq.iterator + offset).toint())
        words = []
        for i in cutlass.range_constexpr(4):
            word = Int32(0)
            for j in cutlass.range_constexpr(4):
                byte = iq[token, col % heads, lane * 16 + i * 4 + j]
                word = word | (Int32(byte) << (8 * j))
            words.append(word)
        return words

    @cute.jit
    def _rescale_head(self, scan: SimpleNamespace, t: Int32, slot: Int32, raw: list[Int32]) -> None:
        """Eight lanes own a head. Preserve the FP32 reduction tree of rescale_fp8_tokens."""
        h = t // 8
        col = scan.cta * (self.scan_n // 2) + h
        lane = t % 8
        pairs = []
        norm = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            half = _unpack_query(raw[i])
            for j in cutlass.range_constexpr(2):
                pairs.append(half[j])
                a, b = unpack_f16x2(half[j])
                norm = norm + Float32(a) * Float32(a)
                norm = norm + Float32(b) * Float32(b)
        for i in cutlass.range_constexpr(3):
            norm = norm + cute.arch.shuffle_sync_bfly(norm, offset=4 >> i)
        mag = cute.arch.fmax(cute.math.sqrt(norm, fastmath=True), Float32(1e-30))
        shift = _head_shift(_bound_ratio(mag, self.q_max))
        scale = Float16(cute.math.exp2(-shift, fastmath=True))
        scale2 = pack_f16x2(scale, scale)
        if lane == 0:
            # Both CTAs need all shifts, including the heads owned by their peer.
            inverse = cute.math.exp2(shift, fastmath=True)
            head_scales = scan.head_scales
            head_scales[col, slot] = inverse
            peer = 1 - scan.cta
            st_async_v1_f32(
                map_shared_rank(
                    (scan.head_scales.iterator + slot * self.scan_n + col).toint(), peer
                ),
                inverse,
                map_shared_rank((scan.scales_ready + slot).toint(), peer),
            )
        words = [_pack_query(pairs[2 * i], pairs[2 * i + 1], scale2) for i in range(4)]
        # SW128 permutes 16-byte sectors by the low three bits of the local head.
        dst = (
            Int32(scan.sIQ.iterator.toint())
            + slot * self.scan_q_bytes
            + h * 128
            + (lane ^ (h & 7)) * 16
        )
        st_shared_v4_b32(dst, words[0], words[1], words[2], words[3])

    @cute.jit
    def _normalize_weights(
        self, scan: SimpleNamespace, t: Int32, slot: Int32, raw: list[Float32]
    ) -> None:
        """Fold heads 16 apart first, then the four heads per warp and four warps."""
        heads = self.cfg.index_heads
        width = min(heads, 16)
        base = (t // width % self.cfg.scan_qn) * heads + t % width
        weights = [raw[i] * scan.head_scales[base + i * width, slot] for i in range(heads // width)]
        if cutlass.const_expr(len(weights) == 4):
            total = (cute.math.abs(weights[0]) + cute.math.abs(weights[2])) + (
                cute.math.abs(weights[1]) + cute.math.abs(weights[3])
            )
        else:
            total = cute.math.abs(weights[0])
            for i in cutlass.range_constexpr(1, len(weights)):
                total += cute.math.abs(weights[i])
        for delta in cutlass.range_constexpr(4):
            if cutlass.const_expr((2, 1, 8, 4)[delta] < width):
                total += cute.arch.shuffle_sync_bfly(total, offset=(2, 1, 8, 4)[delta])
        unit = cute.math.exp2(
            -cute.math.ceil(cute.math.log2(cute.arch.fmax(total, Float32(1e-30)))), fastmath=True
        )
        if t < self.cfg.scan_qn * width:
            for i in cutlass.range_constexpr(len(weights)):
                sIW = scan.sIW
                sIW[base + i * width, slot] = Float16(weights[i] * unit)

    @cute.jit
    def _rescale_vectors(
        self, scan, row, t, slot, batch: cutlass.Constexpr, nthr: cutlass.Constexpr
    ) -> None:
        vectors = [self._load_head(scan, row, t + j * nthr) for j in range(batch)]
        for j in cutlass.range_constexpr(batch):
            self._rescale_head(scan, t + j * nthr, slot, vectors[j])

    @cute.jit
    def _rescale_row(
        self,
        scan: SimpleNamespace,
        row: Int32,
        slot: Int32,
        phase: Int32,
        nthr: cutlass.Constexpr,
        bar: cutlass.Constexpr,
    ) -> None:
        """Publish both SW128 halves to the leader while the loader fetches K."""
        base_warp = 0 if bar == self.first_q_barrier_id else self.descriptor_warp_id
        t = cute.arch.thread_idx()[0] - base_warp * self.threads_per_warp
        if t == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(scan.scales_ready + slot, self.scan_n * 2)
        heads = self.cfg.index_heads
        width = min(16, heads)
        writers = self.cfg.scan_qn * width
        # Only the lanes normalizing the row issue global weight loads.
        weights = cute.make_rmem_tensor((writers + nthr - 1) // nthr * (heads // width), Float32)
        for j in cutlass.range_constexpr(0, writers, nthr):
            if t + j < writers:
                token = row * self.cfg.scan_qn + (t + j) // width
                for k in cutlass.range_constexpr(heads // width):
                    weights[j // nthr * (heads // width) + k] = Float32(
                        scan.mIdxW[token, t % width + k * width]
                    )
        nvec = self.scan_n * 4
        # Keep several independent vector reads in flight, particularly on the two tail warps.
        batch = min(8 if self.cfg.vector_q else 1, nvec // nthr)
        if cutlass.const_expr(batch > 0 and nvec % (batch * nthr) == 0):
            if cutlass.const_expr(self.vector_q4_list):
                for start in cutlass.range_constexpr(0, nvec, batch * nthr):
                    self._rescale_vectors(scan, row, t + start, slot, batch, nthr)
            else:
                for start in cutlass.range(0, nvec, batch * nthr, unroll=1):
                    self._rescale_vectors(scan, row, t + start, slot, batch, nthr)
        else:
            for i in cutlass.range(t, nvec, nthr, unroll=1):
                raw = self._load_head(scan, row, i)
                cute.arch.sync_warp()
                self._rescale_head(scan, i, slot, raw)
        # Each writer must cross the generic-to-async proxy boundary before the
        # CTA delegates its q_full arrival. The leader waits for both arrivals.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=bar, number_of_threads=nthr)
        if t == 0:
            cute.arch.mbarrier_arrive(scan.q_full + slot, scan.leader)
        if t < (writers + 31) // 32 * 32:
            cute.arch.mbarrier_wait(scan.scales_ready + slot, phase)
            for i in cutlass.range_constexpr(0, writers, nthr):
                base = i // nthr * (heads // width)
                raw_w = [weights[base + j] for j in range(heads // width)]
                self._normalize_weights(scan, t + i, slot, raw_w)
        cute.arch.barrier(barrier_id=bar, number_of_threads=nthr)
        if t == 0:
            cute.arch.mbarrier_arrive(scan.weights_ready + slot)

    @cute.jit
    def _rescale_tail(self, scan: SimpleNamespace) -> None:
        """Descriptor and allocator warps prepare subsequent rows ahead of scoring."""
        item = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.scan_item_slots
        )
        item.advance()
        row = scan.row0
        pos = scan.p0
        if pos < scan.p1:
            pos += self._n_steps(cute.arch.shuffle_sync(scan.lens0, 0)) - scan.off0
        if cutlass.const_expr(self.cfg.wide_tail):
            # Warps 12 and 13 have two steps before their first score. They can
            # help prepare slot 1, which has no prior consumer on this first use.
            if pos < scan.p1:
                row += 1
                length = self._scan_len_value(scan.lens0, scan.mCtxLens, scan.row0, row)
                while length <= self.cfg.direct_limit:
                    row += 1
                    length = self._scan_len_value(scan.lens0, scan.mCtxLens, scan.row0, row)
                self._rescale_row(scan, row, Int32(1), Int32(0), 128, self.second_q_barrier_id)
                item.advance()
                pos += self._n_steps(length)
            # The extra warps must rejoin the third scoring group before any
            # waits for a slot to be released by the score consumers.
            if cute.arch.warp_idx() >= 12:
                pos = scan.p1
        while pos < scan.p1:
            row += 1
            length = self._scan_len_value(scan.lens0, scan.mCtxLens, scan.row0, row)
            if length > self.cfg.direct_limit:
                # The first row uses different warps. Finish reading its head scales
                # before sending slot 2, which lets the peer wrap back to slot 0.
                if item.index == self.scan_item_slots - 1:
                    cute.arch.mbarrier_wait(scan.weights_ready, item.phase ^ 1)
                cute.arch.mbarrier_wait(scan.w_empty + item.index, item.phase)
                cute.arch.mbarrier_wait(scan.q_empty + item.index, item.phase)
                self._rescale_row(scan, row, item.index, item.phase ^ 1, 64, self.tail_q_barrier_id)
                item.advance()
                pos += self._n_steps(length)

    @cute.jit
    def scan_score(self, scan: SimpleNamespace, group: Int32):
        """All scoring warps consume every slot, even when their group owns no steps."""
        sItem = scan.sItem
        sIW2 = cute.recast_tensor(scan.sIW, Int32)
        rW = cute.make_rmem_tensor(self.cfg.index_heads // 2, Int32)
        islot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.scan_item_slots
        )
        if cutlass.const_expr(self.cfg.dist_gates):
            self._zero_low_hists(scan, group)
        steps = Int32(0)
        done = Int32(0)
        prow = Int32(-1)
        pend = Int32(0)
        pstart = Int32(0)
        psm = Int32(0)
        batch_count = Int32(0)
        batch_row = Int32(0)
        batch_steps = Int32(0)
        if cutlass.const_expr(self.short_list):
            scan = SimpleNamespace(**vars(scan), short=self._short_slice(scan))
        if cutlass.const_expr(self.owner_gate):
            if group == 0 and cute.arch.warp_idx() % 4 == 0 and cute.arch.lane_idx() == 0:
                scan.sHist[self.owner_slot] = Int32(0)
        if cutlass.const_expr(self.early_list):
            # A short slice has one list item. Its starts and lengths are already
            # known, and the page array is disjoint from the live K ring and gate.
            short, short_length, n_steps, _ = scan.short
            if short:
                wid = 4 * group + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
                self._short_pages(
                    scan,
                    scan.row0,
                    scan.off0,
                    scan.p1 - scan.p0,
                    wid,
                    short_length,
                    n_steps,
                    scan.hist_base + 4 * self.SHORT_PAGES,
                )
        while done == 0:
            cute.arch.mbarrier_wait(scan.w_full + islot.index, islot.phase)
            kind = sItem[4, islot.index]
            if kind != self.ITEM_MAIN and prow >= 0:
                if cutlass.const_expr(self.private_short and self.cfg.retire == "private_late"):
                    if not scan.short[0]:
                        fence_acq_rel_cluster()
                else:
                    fence_acq_rel_cluster()
            if kind != self.ITEM_MAIN or sItem[0, islot.index] != prow:
                if cutlass.const_expr(self.cfg.smem_sample_hist):
                    nsm = Int32(0)
                    if kind == self.ITEM_MAIN:
                        if sItem[3, islot.index] >= self.smem_hist_from:
                            nsm = Int32(1)
                    if prow >= 0:
                        self._flush_smem_sample_hists(
                            scan,
                            prow,
                            group,
                            pstart,
                            steps - pstart,
                            psm,
                            nsm == 0 or (sItem[0, islot.index] ^ prow) & 1 == 0,
                        )
                    psm = nsm
                if prow >= 0:
                    if cutlass.const_expr(self.cfg.batch_q4):
                        # Four lanes remember each completed scan row. No gate
                        # consumes the counts until we reach the first side item.
                        lane = cute.arch.lane_idx()
                        if lane // 4 == batch_count:
                            batch_row = prow * 4 + lane % 4
                            batch_steps = steps - pstart
                        batch_count += 1
                        if batch_count == 8 or kind != self.ITEM_MAIN:
                            self._publish_q4(scan, group, batch_row, batch_steps, batch_count)
                            batch_count = Int32(0)
                    else:
                        self._count_scored(scan, group, prow, steps - pstart, pend)
                pstart = steps
                prow = Int32(-1)
                if kind == self.ITEM_MAIN:
                    prow = sItem[0, islot.index]
                pend = Int32(0)
            if kind == self.ITEM_CLOSE:
                done = Int32(1)
            else:
                if kind == self.ITEM_GATE:
                    if cutlass.const_expr(not self.cfg.list_gates and not self.cfg.dist_gates):
                        if sItem[0, islot.index] >= 0:
                            self._scan_gate(
                                scan,
                                sItem[0, islot.index],
                                group,
                                sItem[1, islot.index],
                                sItem[2, islot.index],
                                sItem[3, islot.index],
                            )
                elif kind == self.ITEM_LOW:
                    if cutlass.const_expr(self.cfg.dist_gates):
                        self._scan_low_pass(
                            scan,
                            sItem[0, islot.index],
                            sItem[1, islot.index],
                            sItem[2, islot.index],
                            group,
                        )
                elif kind == self.ITEM_LIST:
                    self._scan_list_slice(
                        scan,
                        sItem[0, islot.index],
                        sItem[1, islot.index],
                        sItem[2, islot.index],
                        sItem[3, islot.index],
                        group,
                    )
                else:
                    row = sItem[0, islot.index]
                    begin = sItem[1, islot.index]
                    count = sItem[2, islot.index]
                    length = sItem[3, islot.index]
                    if cutlass.const_expr(self.cfg.inline_rescale):
                        cute.arch.mbarrier_wait(scan.weights_ready + islot.index, islot.phase)
                    if cutlass.const_expr(self.cfg.scan_qn == 1):
                        for i in cutlass.range_constexpr(self.cfg.index_heads // 2):
                            rW[i] = sIW2[i, islot.index]
                    j0 = (
                        group - steps % self.cfg.scan_groups + self.cfg.scan_groups
                    ) % self.cfg.scan_groups
                    for j in cutlass.range(j0, count, self.cfg.scan_groups, unroll=1):
                        if cutlass.const_expr(self.cfg.scan_qn == 1):
                            self._scan_tile_one(scan, begin + j, steps + j, row, length, rW)
                        else:
                            self._scan_tile_rows(
                                scan, begin + j, steps + j, row, length, islot.index
                            )
                    if cutlass.const_expr(not self.cfg.aggregate_scored):
                        pend += (count - j0 + self.cfg.scan_groups - 1) // self.cfg.scan_groups
                    steps = steps + count
                    if cutlass.const_expr(
                        self.private_short and self.cfg.retire == "early_publish"
                    ):
                        # All groups finish the same item, including groups without a tile.
                        # Publish the last row before waiting on the first side item.
                        if scan.short[0] and steps == scan.p1 - scan.p0:
                            self._count_scored(scan, group, prow, steps - pstart, pend)
                            prow = Int32(-1)  # Already published, even for a multi-chunk row.
                            fence_acq_rel_cluster()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(scan.w_empty + islot.index)
                islot.advance()
        if cutlass.const_expr(self.private_short and self.cfg.retire == "private_late"):
            # w_full publishes local descriptors. The gate reads only globally released
            # samples, and private list scratch never reuses the pair's UMMA operands.
            # Retain the cluster fence before the final cluster rendezvous and TMEM free.
            if scan.short[0]:
                fence_acq_rel_cluster()

    @cute.jit
    def _publish_q4(
        self, scan: SimpleNamespace, group: Int32, row: Int32, steps: Int32, count: Int32
    ) -> None:
        """Release up to eight requests with one barrier after the last sample stores."""
        cute.arch.barrier(
            barrier_id=self.gate_barrier_id, number_of_threads=128 * self.cfg.scan_groups
        )
        if group == 0 and cute.arch.warp_idx() % 4 == 0 and cute.arch.lane_idx() < count * 4:
            red_add_release_global(self._state_addr(scan.states_base, row) + 8, steps * 4)

    @cute.jit
    def _count_scored(
        self, scan: SimpleNamespace, group: Int32, row: Int32, steps: Int32, pending: Int32
    ) -> None:
        """Publish four warp contributions per CTA step after all sample stores and adds."""
        lane = cute.arch.lane_idx()
        n = pending
        if cutlass.const_expr(self.cfg.aggregate_scored):
            cute.arch.barrier(
                barrier_id=self.gate_barrier_id, number_of_threads=128 * self.cfg.scan_groups
            )
            n = Int32(0)
            if group == 0 and cute.arch.warp_idx() % 4 == 0:
                n = steps * 4
        else:
            cute.arch.sync_warp()
        if lane < self.cfg.scan_qn and n > 0:
            red_add_release_global(
                self._state_addr(scan.states_base, row * self.cfg.scan_qn + lane) + 8, n
            )

    @cute.jit
    def _flush_smem_sample_hists(
        self, scan: SimpleNamespace, row, group: Int32, start, n, use, fence
    ):
        """Flush alternating per-row histograms before publishing the scored-step counts.
        Only groups with a step may contribute. Their release counts order the global adds.
        """
        nthr = self.cfg.scan_groups * 128
        if use != 0:
            wl = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 * 32
            wl = wl + cute.arch.lane_idx()
            rel = (
                group - start % self.cfg.scan_groups + self.cfg.scan_groups
            ) % self.cfg.scan_groups
            nf = cutlass.min(n, Int32(self.cfg.scan_groups))
            hist = scan.hist_base + (row & 1) * (self.cfg.scan_qn * 1024)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            if rel < nf:
                for i in cutlass.range(rel * 128 + wl, self.cfg.scan_qn * 256, nf * 128, unroll=1):
                    v = ld_shared_i32(hist + i * 4)
                    if v != 0:
                        red_add_global(
                            self._state_addr(scan.states_base, row * self.cfg.scan_qn + i // 256)
                            + 128
                            + Int64(i % 256) * 4,
                            v,
                        )
                        st_shared_i32(hist + i * 4, Int32(0))
            if fence:
                cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _tile_acc(self, scan, s):
        """Wait for completion of this step and partition its physical TMEM slot."""
        acc_i = s % self.cfg.scan_acc_stages
        self._acc_turn_wait(scan, s, acc_i)
        ready = s % self.scan_ready_stages
        cute.arch.mbarrier_wait(scan.acc_full + ready, s // self.scan_ready_stages % 2)
        tiled_mma = scan.tiled_mma
        acc_shape = tiled_mma.partition_shape_C(self.scan_mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.cfg.scan_acc_stages))
        tCtAcc = cute.make_tensor(scan.tmem16, acc_fake.layout)
        epi_sub_mn = (self.scan_tile, self.cfg.index_heads)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.scan_tile, self.cfg.index_heads, self.index_dim),
            utils.LayoutEnum.ROW_MAJOR,
            Float16,
            Float16,
            epi_sub_mn,
            True,
        )
        tAcc = tCtAcc[None, None, None, acc_i][(None, None), 0, 0]
        tAcc_epi = cute.flat_divide(tAcc, epi_sub_mn)
        tc = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[None, None, 0, 0])
        tr = tc.get_slice(scan.local_tidx)
        tTR = tr.partition_S(tAcc_epi)
        tTR_cC = tr.partition_D(cute.make_identity_tensor(epi_sub_mn))
        return acc_i, tc, tTR, tTR_cC

    @cute.jit
    def _release_acc(self, scan, acc_i):
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.acc_empty + acc_i, scan.leader)
            self._acc_turn_done(scan, acc_i)

    @cute.jit
    def _load_scale(self, scan, s, key):
        sc = s % self.scan_sc_stages
        cute.arch.mbarrier_wait(scan.sc_full + sc, s // self.scan_sc_stages % 2)
        scale = Float16(scan.sIS[key, sc])
        # The producer may overwrite the stage once all four warps have read it.
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.sc_empty + sc)
        return scale

    @cute.jit
    def _scan_tile_one(self, scan, step, s, row, length, rW):
        acc_i, tc, tTR, tTR_cC = self._tile_acc(scan, s)
        tTR_rAcc = cute.make_fragment_like(tTR_cC, Float16)
        cute.copy(tc, tTR[None, None, None, 0, 0], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        self._release_acc(scan, acc_i)
        key = tTR_cC[0][0]
        scale = self._load_scale(scan, s, key)
        acc_vec = tTR_rAcc.load()
        zero = pack_f16x2(Float16(0.0), Float16(0.0))
        ps0 = zero
        ps1 = zero
        for h in cutlass.range_constexpr(0, self.cfg.index_heads, 4):
            pa01 = max_f16x2(pack_f16x2(acc_vec[h], acc_vec[h + 1]), zero)
            pa23 = max_f16x2(pack_f16x2(acc_vec[h + 2], acc_vec[h + 3]), zero)
            ps0 = fma_f16x2(pa01, rW[h // 2], ps0)
            ps1 = fma_f16x2(pa23, rW[h // 2 + 1], ps1)
        (lo, hi) = unpack_f16x2(add_f16x2(ps0, ps1))
        pos = (2 * step + scan.cta) * self.scan_tile + key
        bits = pack_f16x2((lo + hi) * scale, Float16(0.0))
        addr = scan.scores_base + (Int64(row) * scan.scores_stride + pos) * 2
        self._store_score(scan, row, 0, s, addr, key, pos, length, bits, l2_evict_last_policy())

    @cute.jit
    def _scan_tile_rows(self, scan, step, s, row, length, wslot):
        """Share one scale across causal rows and overlap Q4 loads with reduction."""
        acc_i, tc, tTR, tTR_cC = self._tile_acc(scan, s)
        key = tTR_cC[0][0]
        pos = (2 * step + scan.cta) * self.scan_tile + key
        sIW2 = cute.recast_tensor(scan.sIW, Int32)
        zero = pack_f16x2(Float16(0.0), Float16(0.0))
        qrow0 = row * self.cfg.scan_qn
        policy = l2_evict_last_policy()
        score_addr = scan.scores_base + (Int64(qrow0) * scan.scores_stride + pos) * 2
        nload = max(1, min(self.cfg.scan_qn, 128 // self.cfg.index_heads))
        scale = Float16(0.0)
        score_bits = [None] * self.cfg.scan_qn
        rAcc = [cute.make_fragment_like(tTR_cC, Float16) for _ in range(self.cfg.scan_qn)]
        for q0 in cutlass.range_constexpr(0, self.cfg.scan_qn, nload):
            q1 = min(q0 + nload, self.cfg.scan_qn)
            if cutlass.const_expr(not self.cfg.pipeline_q4 or q0 == 0):
                for q in cutlass.range_constexpr(q0, q1):
                    cute.copy(tc, tTR[None, None, None, 0, q], rAcc[q])
            if cutlass.const_expr(q0 == 0):
                scale = self._load_scale(scan, s, key)
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(q1 == self.cfg.scan_qn):
                self._release_acc(scan, acc_i)
            for q in cutlass.range_constexpr(q0, q1):
                if cutlass.const_expr(self.cfg.pipeline_q4 and not self.early_q4 and q == 1):
                    for next_q in cutlass.range_constexpr(2, 4):
                        cute.copy(tc, tTR[None, None, None, 0, next_q], rAcc[next_q])
                acc_vec = rAcc[q].load()
                ps0 = zero
                ps1 = zero
                for h in cutlass.range_constexpr(0, self.cfg.index_heads, 4):
                    pa01 = max_f16x2(pack_f16x2(acc_vec[h], acc_vec[h + 1]), zero)
                    pa23 = max_f16x2(pack_f16x2(acc_vec[h + 2], acc_vec[h + 3]), zero)
                    w = q * (self.cfg.index_heads // 2) + h // 2
                    ps0 = fma_f16x2(pa01, sIW2[w, wslot], ps0)
                    ps1 = fma_f16x2(pa23, sIW2[w + 1, wslot], ps1)
                    # Stagger the last two reads as the first row frees registers.
                    # The intermediate wait keeps the Q2 load separate from Q3.
                    if cutlass.const_expr(self.early_q4 and q == 0 and h == 32):
                        cute.copy(tc, tTR[None, None, None, 0, 2], rAcc[2])
                        cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(self.early_q4 and q == 0):
                    cute.copy(tc, tTR[None, None, None, 0, 3], rAcc[3])
                (lo, hi) = unpack_f16x2(add_f16x2(ps0, ps1))
                score_bits[q] = pack_f16x2((lo + hi) * scale, Float16(0.0))
                if cutlass.const_expr(nload >= self.cfg.scan_qn):
                    self._store_score(
                        scan, row, q, s, score_addr, key, pos, length, score_bits[q], policy
                    )
        if cutlass.const_expr(self.cfg.batch_q4):
            self._store_q4(scan, row, s, score_addr, key, pos, length, score_bits, policy)
        elif cutlass.const_expr(nload < self.cfg.scan_qn):
            for q in cutlass.range_constexpr(self.cfg.scan_qn):
                self._store_score(
                    scan, row, q, s, score_addr, key, pos, length, score_bits[q], policy
                )

    @cute.jit
    def _store_q4(self, scan, row, s, addr, key, pos, length, bits: list[Int32], policy) -> None:
        """Store four causal rows together. Warp two owns all 16 samples of the tile."""
        if scan.use_local:
            for q in cutlass.range_constexpr(4):
                index = (s * 4 + q) * self.scan_tile + key
                st_shared_u16(scan.local_base + index * 2, bits[q])
        if cute.arch.make_warp_uniform(key // 32) == 2 or not scan.use_local:
            for q in cutlass.range_constexpr(4):
                keep = pos < length - (3 - q)
                sample = keep and key >= 64 and key < 80
                if keep and (sample or not scan.use_local):
                    st_global_u16_policy(addr + scan.scores_stride * (2 * q), bits[q], policy)
            if cute.arch.make_warp_uniform(key // 32) == 2:
                for q in cutlass.range_constexpr(4):
                    sample = pos < length - (3 - q) and key < 80
                    self._add_sample(scan, row, q, row * 4 + q, length, bits[q], sample)

    @cute.jit
    def _store_score(
        self, scan, row, q: cutlass.Constexpr, s, addr, key, pos, length, bits, policy
    ):
        keep = pos < length - (self.cfg.scan_qn - 1 - q)
        qrow = row * self.cfg.scan_qn + q
        if cutlass.const_expr(self.cfg.sample_stride == 8 and self.cfg.sample_block == 16):
            sample = keep and key >= 64 and key < 80
        elif cutlass.const_expr(self.sample_compact):
            sample = keep and self._single_sample(pos)
            if sample:
                slot = (
                    Int64(qrow) * scan.scores_stride + scan.samples_off + pos // self.sample_period
                )
                st_global_u16_policy(scan.scores_base + slot * 2, bits, policy)
        else:
            off = pos - self.sample_offset
            sample = keep and off >= 0 and off % self.sample_period < self.cfg.sample_block

        publish = keep
        if cutlass.const_expr(self.cfg.local_scores):
            if scan.use_local:
                # Pad complete tiles. The list pass masks causal tails after the vector load.
                index = (s * self.cfg.scan_qn + q) * self.scan_tile + key
                st_shared_u16(scan.local_base + index * 2, bits)
                publish = sample if not self.sample_compact else cutlass.Boolean(False)
        if publish:
            st_global_u16_policy(addr + scan.scores_stride * (2 * q), bits, policy)
        if cutlass.const_expr(self.cfg.sample_stride == 8 and self.cfg.sample_block == 16):
            # Each warp owns 32 consecutive TMEM rows. Only keys 64..79 contribute.
            if cute.arch.make_warp_uniform(key // 32) == 2:
                self._add_sample(scan, row, q, qrow, length, bits, sample)
        else:
            if cute.arch.vote_ballot_sync(sample) != 0:
                self._add_sample(scan, row, q, qrow, length, bits, sample)

    @cute.jit
    def _add_sample(self, scan, row, q: cutlass.Constexpr, qrow, length, bits, sample):
        # Match across the full warp, including a sentinel for lanes outside the sample.
        bucket = Int32(-1)
        if sample:
            bucket = self._okey(bits & Int32(65535)) >> 8
        count = Int32(1)
        emit = bucket >= 0
        if cutlass.const_expr(not self.cfg.sample_lane_adds):
            peers = match_any_sync(bucket)
            emit = emit and (peers & -peers) == (Int32(1) << cute.arch.lane_idx())
            count = Int32(cute.arch.popc(peers))
        if emit:
            addr = self._state_addr(scan.states_base, qrow) + 128 + Int64(bucket) * 4
            if cutlass.const_expr(self.cfg.smem_sample_hist):
                if length >= self.smem_hist_from:
                    hist = scan.hist_base + ((row & 1) * self.cfg.scan_qn + q) * 1024
                    red_add_shared(hist + bucket * 4, count)
                else:
                    red_add_global(addr, count)
            else:
                red_add_global(addr, count)

    @cute.jit
    def _okey(self, h: Int32) -> Int32:
        """Order-preserving 16-bit key of the fp16 bits ``h`` (as an Int32)."""
        k = h | Int32(32768)
        if h & Int32(32768) != 0:
            k = h ^ Int32(65535)
        return k

    @cute.jit
    def _byte_bins(
        self,
        hist: Int32 | Int64,
        shared: cutlass.Constexpr = False,
        pred: Optional[Int32] = None,
    ) -> list[Int32]:
        lane = cute.arch.lane_idx()
        addr = hist + 4 * (248 - 8 * lane)
        if cutlass.const_expr(shared):
            lo4 = ld_shared_v4(addr)
            hi4 = ld_shared_v4(addr + 16)
        elif cutlass.const_expr(pred is not None):
            lo4 = ldg_cg_v4_if(addr, pred)
            hi4 = ldg_cg_v4_if(addr + 16, pred)
        else:
            lo4 = ldg_cg_v4(addr)
            hi4 = ldg_cg_v4(addr + 16)
        return [hi4[3], hi4[2], hi4[1], hi4[0], lo4[3], lo4[2], lo4[1], lo4[0]]

    @cute.jit
    def _select_byte(
        self, hist: Int32 | Int64, rank: Int32, shared: cutlass.Constexpr = False
    ) -> tuple[Int32, Int32]:
        return self._warp_select(self._byte_bins(hist, shared), rank)

    @cute.jit
    def _gate_bits(self, hi, lo):
        key = hi * 256 + lo
        h = key ^ Int32(65535)
        if key & Int32(32768) != 0:
            h = key ^ Int32(32768)
        return h

    @cute.jit
    def _select_high_bin(
        self, hist: cute.Tensor, result: cutlass.Constexpr, bins: list[Int32], rank: Int32
    ) -> None:
        high, residual = self._warp_select(bins, rank)
        if cute.arch.lane_idx() == 0:
            hist[result] = high
            hist[result + 1] = residual

    @cute.jit
    def _scan_gate(
        self,
        scan: SimpleNamespace,
        row: Int32,
        group: Int32,
        rank: Int32,
        n_steps: Int32,
        length: Int32,
    ) -> None:
        """Select one central gate. Warp zero selects the high byte while peers prefetch."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        wid = group * 4 + warp
        nwarps = self.cfg.scan_groups * 4
        nthr = nwarps * 32
        t = wid * 32 + lane
        sHist = scan.sHist
        hist_base = scan.hist_base
        state = self._state_addr(scan.states_base, row)
        result = nwarps * 256
        wait_for_scores = lane == 0
        if cutlass.const_expr(self.early_list):
            # Warp zero reads only the increasing high bins. The other warps
            # acquire the scored count before reading any sample payload.
            if wid == 0:
                high_bins = self._hist_when_full(state + 128, self._n_samples(length))
                self._select_high_bin(sHist, result, high_bins, rank)
            wait_for_scores = wid != 0 and lane == 0
        if wait_for_scores:
            while ld_acquire_gpu(state + 8) < 8 * n_steps:
                nanosleep(Int32(64))
        cute.arch.sync_warp()
        if cutlass.const_expr(not self.early_list):
            # Overlap the high histogram read with sample prefetch and the shared bin clear.
            if cutlass.const_expr(self.streaming_q1):
                high_bins = self._byte_bins(state + 128, pred=Int32(wid == 0))
            else:
                high_bins = [Int32(0) for _ in range(8)]
                if wid == 0:
                    high_bins = self._byte_bins(state + 128)
        sbase = scan.scores_base + Int64(row) * scan.scores_stride * 2
        if cutlass.const_expr(self.sample_compact):
            sbase = sbase + scan.samples_off * 2
        n = self._n_samples(length)
        n_groups = (n + 255) // 256
        member, readers = wid, nwarps
        if cutlass.const_expr(self.early_list):
            member = wid - 1
            if wid == 0:
                member = n_groups
            readers = nwarps - 1
        s0, addr = self._sample_group(sbase, n, member)
        w0, w1, w2, w3 = ldg_cg_v4_if(addr, Int32(member < n_groups))
        s1, addr = self._sample_group(sbase, n, member + readers)
        v0, v1, v2, v3 = ldg_cg_v4_if(addr, Int32(member + readers < n_groups))

        hist_id = wid
        if cutlass.const_expr(self.cfg.warp_gate):
            # Only warp zero clears the shared bins. It also finishes reading
            # them for the previous gate before it can start the next clear.
            hist_id = Int32(0)
            if wid == 0:
                for q in cutlass.range_constexpr(8):
                    sHist[32 * q + lane] = Int32(0)
        else:
            for q in cutlass.range_constexpr(8):
                sHist[wid * 256 + 32 * q + lane] = Int32(0)
        if cutlass.const_expr(not self.early_list):
            if wid == 0:
                self._select_high_bin(sHist, result, high_bins, rank)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        hi = sHist[result]
        for g0 in cutlass.range(member, n_groups, readers, unroll=1):
            g2 = g0 + 2 * readers
            s2, addr = self._sample_group(sbase, n, g2)
            x0, x1, x2, x3 = ldg_cg_v4_if(addr, Int32(g2 < n_groups))
            self._count_low_bytes(hist_base, hist_id, [w0, w1, w2, w3], s0, n, hi)
            w0, w1, w2, w3 = v0, v1, v2, v3
            v0, v1, v2, v3 = x0, x1, x2, x3
            s0, s1 = s1, s2

        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if cutlass.const_expr(not self.cfg.warp_gate):
            if t < 256:
                total = Int32(0)
                for w in cutlass.range_constexpr(nwarps):
                    total += sHist[w * 256 + t]
                sHist[t] = total
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if wid == 0:
            if cutlass.const_expr(self.cfg.warp_gate):
                lo, _ = self._select_byte(hist_base, sHist[result + 1], shared=True)
            else:
                bins = [sHist[255 - 8 * lane - q] for q in range(8)]
                lo, _ = self._warp_select(bins, sHist[result + 1])
            h = self._gate_bits(hi, lo)
            if lane == 0:
                st_global_i32(state + 16, h)
                st_relaxed_gpu(state + 12, Int32(65536) | h)
                if cutlass.const_expr(self.owner_gate):
                    # Single-row specialization. A zero tag denotes a peer CTA.
                    sHist[self.owner_slot] = Int32(65536) | h
        if cutlass.const_expr(not self.cfg.warp_gate):
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _warp_select(self, c: list, need: Int32, with_count: bool = False):
        """One warp: the bin holding the ``need``-th highest key of a 256-bin histogram whose
        bins ``255 - 8 l - q`` are lane ``l``'s ``c[q]`` (``q < 8``), and the rank left in it:
        ``(bin, rank)`` (``with_count``: and the bin's count), the same in every lane (``need`` at
        most the histogram's total)."""
        lane = cute.arch.lane_idx()
        # The first lane reaching the rank owns it. Equal prefixes skip empty bins.
        c8 = (c[0] + c[1]) + (c[2] + c[3]) + (c[4] + c[5]) + (c[6] + c[7])
        incl = self._warp_prefix(c8)
        src = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(incl < need)))
        local_rank = need - (incl - c8)
        b = 255 - 8 * lane
        r = local_rank
        nb = c[0]
        prefix = Int32(0)
        for q in cutlass.range_constexpr(1, 8):
            prefix += c[q - 1]
            if prefix < local_rank:
                b = 255 - 8 * lane - q
                r = local_rank - prefix
                nb = c[q]
        if cutlass.const_expr(with_count):
            return (
                cute.arch.shuffle_sync(b, src),
                cute.arch.shuffle_sync(r, src),
                cute.arch.shuffle_sync(nb, src),
            )
        return (cute.arch.shuffle_sync(b, src), cute.arch.shuffle_sync(r, src))

    @cute.jit
    def _gate_item(self, scan, k, total, gs, gn, qg, ng):
        """Map a group to its gate slot and sample address. The caller predicates the load."""
        kk = cutlass.min(k, total - 1)
        hit = cute.arch.vote_ballot_sync(gn > 0 and gs <= kk and (kk < gs + gn))
        g = Int32(cute.arch.popc((hit & -hit) - 1))
        grp = kk - cute.arch.shuffle_sync(gs, g)
        q = cute.arch.shuffle_sync(qg, g)
        n = cute.arch.shuffle_sync(ng, g)
        sbase = scan.scores_base + Int64(q) * scan.scores_stride * 2
        if cutlass.const_expr(self.sample_compact):
            sbase = sbase + scan.samples_off * 2
        (s0, addr) = self._sample_group(sbase, n, grp)
        return (g, s0, n, addr)

    @cute.jit
    def _list_gates(self, scan: SimpleNamespace, wid, m, r, length, scan_length, nw: int):
        """Select gates locally for up to 16 query rows. Each warp handles groups of 256 samples."""
        lane = cute.arch.lane_idx()
        nwarps = self.cfg.scan_groups * 4
        nthr = nwarps * 32
        loh = scan.stash_base + self.list_gate_off
        sg = loh + self.LIST_GATE_SLOTS * 1024
        n_slots = m * nw
        qg = cute.arch.shuffle_sync(r, lane // nw) + lane % nw
        ln_g = cute.arch.shuffle_sync(length, lane // nw) - (nw - 1 - lane % nw)
        st_g = self._n_steps(cute.arch.shuffle_sync(scan_length, lane // nw))
        rank_g = Int32(0)
        ns_g = Int32(0)
        if lane < n_slots:
            rank_g = self._gate_rank(ln_g)
            ns_g = self._n_samples(ln_g)
        gn = Int32(0)
        if rank_g > 0:
            gn = (ns_g + 255) // 256
        incl = self._warp_prefix(gn)
        gs = incl - gn
        g_total = cute.arch.shuffle_sync(incl, 31)
        for i in cutlass.range(wid * 32 + lane, n_slots * 256, nthr, unroll=1):
            st_shared_i32(loh + i * 4, Int32(0))
        poll = rank_g > 0
        if cutlass.const_expr(self.vector_q4_list):
            poll = poll and wid == 0
        if poll:
            state = self._state_addr(scan.states_base, qg)
            while ld_acquire_gpu(state + 8) < 8 * st_g:
                nanosleep(Int32(64))
        if cutlass.const_expr(self.vector_q4_list):
            # Warp zero acquires every gate's samples on behalf of the CTA.
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        else:
            cute.arch.sync_warp()
        if g_total > 0:
            if cutlass.const_expr(self.wide_masks):
                # Overlap the first histogram with both sample loads. A zero
                # group count means the corresponding row was never acquired.
                q_first = cute.arch.shuffle_sync(qg, wid)
                prefetch_hist = self._state_addr(scan.states_base, q_first) + 128
                bins = self._byte_bins(prefetch_hist, pred=cute.arch.shuffle_sync(gn, wid))
            (ga, sa, na, addr) = self._gate_item(scan, wid, g_total, gs, gn, qg, ns_g)
            wa0, wa1, wa2, wa3 = ldg_cg_v4_if(addr, Int32(wid < g_total))
            (gb, sb, nb, addr) = self._gate_item(scan, wid + nwarps, g_total, gs, gn, qg, ns_g)
            wb0, wb1, wb2, wb3 = ldg_cg_v4_if(addr, Int32(wid + nwarps < g_total))
            for g in cutlass.range(wid, n_slots, nwarps, unroll=1):
                rk = cute.arch.shuffle_sync(rank_g, g)
                if rk > 0:
                    if cutlass.const_expr(self.wide_masks):
                        hb, need = Int32(0), Int32(0)
                        if g == wid:
                            hb, need = self._warp_select(bins, rk)
                        else:
                            q = cute.arch.shuffle_sync(qg, g)
                            other = self._state_addr(scan.states_base, q) + 128
                            hb, need = self._select_byte(other, rk)
                    else:
                        hist = self._state_addr(scan.states_base, cute.arch.shuffle_sync(qg, g)) + 128
                        hb, need = self._select_byte(hist, rk)
                    if lane == 0:
                        st_shared_i32(sg + (self.SG_HI + g) * 4, hb)
                        st_shared_i32(sg + (self.SG_NEED + g) * 4, need)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            for it in cutlass.range(wid, g_total, nwarps, unroll=1):
                (gc, sc, nc, addr) = self._gate_item(
                    scan, it + 2 * nwarps, g_total, gs, gn, qg, ns_g
                )
                wc0, wc1, wc2, wc3 = ldg_cg_v4_if(addr, Int32(it + 2 * nwarps < g_total))
                hb = ld_shared_i32(sg + (self.SG_HI + ga) * 4)
                self._count_low_bytes(loh, ga, [wa0, wa1, wa2, wa3], sa, na, hb)
                (ga, sa, na) = (gb, sb, nb)
                (wa0, wa1, wa2, wa3) = (wb0, wb1, wb2, wb3)
                (gb, sb, nb) = (gc, sc, nc)
                (wb0, wb1, wb2, wb3) = (wc0, wc1, wc2, wc3)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            for g in cutlass.range(wid, n_slots, nwarps, unroll=1):
                if cute.arch.shuffle_sync(rank_g, g) > 0:
                    need = ld_shared_i32(sg + (self.SG_NEED + g) * 4)
                    lb, _ = self._select_byte(loh + g * 1024, need, shared=True)
                    h = self._gate_bits(ld_shared_i32(sg + (self.SG_HI + g) * 4), lb)
                    q = cute.arch.shuffle_sync(qg, g)
                    if lane == 0:
                        st_shared_i32(sg + (self.SG_GATE + g) * 4, h)
                        state = self._state_addr(scan.states_base, q)
                        st_global_i32(state + 16, h)
                        st_global_i32(state + 12, Int32(65536) | h & Int32(65535))
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        gates = []
        for j in cutlass.range_constexpr(nw):
            g = lane * nw + j
            h = Int32(64512)
            if cute.arch.shuffle_sync(rank_g, g % 32) > 0 and g < n_slots:
                h = ld_shared_i32(sg + (self.SG_GATE + g) * 4) & Int32(65535)
            gates.append(h)
        return gates

    @cute.jit
    def _sample_group(self, sbase: Int64, n: Int32, g: Int32):
        """Each lane reads eight FP16 values from a group of 256 samples.
        In the final group, clamp addresses to the last block and mask invalid samples."""
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.sample_compact):
            s0 = 256 * g + 8 * lane
            first = cutlass.min(s0, (n - 1) // 8 * 8)
            addr = sbase + Int64(first) * 2
        else:
            blk = 16 * g + lane // 2
            s0 = blk * self.cfg.sample_block + 8 * (lane % 2)
            blk_c = cutlass.min(blk, (n - 1) // self.cfg.sample_block)
            addr = (
                sbase + Int64(self.sample_offset + self.sample_period * blk_c) * 2 + 16 * (lane % 2)
            )
        return (s0, addr)

    @cute.jit
    def _low_byte_match(self, hi):
        """Return the packed raw high-byte pattern and low-byte XOR mask for signed FP16."""
        flip = (hi >> 7 & Int32(1) ^ Int32(1)) * Int32(255)
        raw_hi = (hi ^ flip) & (Int32(127) | flip)
        return (raw_hi << 8 | raw_hi << 24, flip)

    @cute.jit
    def _count_low_bytes(self, hist_base, wid, w: list, s0, n, hi):
        """Match both packed high bytes and refine only matching, valid samples."""
        pat, flip = self._low_byte_match(hi)
        base = hist_base + wid * 1024
        for i in cutlass.range_constexpr(4):
            x = w[i] ^ pat
            # Predicate the addends to avoid a divergent branch for each half.
            hit0 = (x & Int32(65280) == 0) & (s0 + 2 * i < n)
            hit1 = (x & Int32(-16777216) == 0) & (s0 + 2 * i + 1 < n)
            red_add_shared(base + ((w[i] ^ flip) & Int32(255)) * 4, Int32(hit0))
            red_add_shared(base + ((w[i] >> 16 ^ flip) & Int32(255)) * 4, Int32(hit1))

    @cute.jit
    def _hist_when_full(self, hist: Int64, total):
        """The bins only increase. Their sum reaches the target once all additions are visible."""
        lane = cute.arch.lane_idx()
        c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = Int32(0)
        tot = Int32(-1)
        while tot < total:
            if cutlass.const_expr(self.early_list):
                (c4, c5, c6, c7) = ld_relaxed_v4(hist + 4 * (248 - 8 * lane))
                (c0, c1, c2, c3) = ld_relaxed_v4(hist + 4 * (252 - 8 * lane))
            else:
                (c4, c5, c6, c7) = ldg_cg_v4(hist + 4 * (248 - 8 * lane))
                (c0, c1, c2, c3) = ldg_cg_v4(hist + 4 * (252 - 8 * lane))
            tot = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
            for d in cutlass.range_constexpr(5):
                tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1 << d)
            if tot < total:
                nanosleep(Int32(64))
        return [c3, c2, c1, c0, c7, c6, c5, c4]

    @cute.jit
    def _low_tile(self, scan: SimpleNamespace, start, m, off_first, i):
        """Local tile ``i`` of an item whose row portions start at local tiles ``start`` (lane p:
        portion p, ``m`` portions): ``(portion, the tile's first key position)``."""
        rp = Int32(0)
        for b in cutlass.range_constexpr(5):
            cand = rp + (16 >> b)
            s0 = cute.arch.shuffle_sync(start, cand)
            if cand < m and s0 <= i:
                rp = cand
        off = Int32(0)
        if rp == 0:
            off = off_first
        step = off + i - cute.arch.shuffle_sync(start, rp)
        return (rp, (2 * step + scan.cta) * self.scan_tile)

    @cute.jit
    def _count_low_global(self, low: Int64, w: list, pos, length, hi):
        """Add the low key bytes of the 8 scores ``w`` (keys at positions ``pos + [0, 8)``, or with
        single keys compact samples ``pos + [0, 8)``; those below ``length``) whose high byte is
        ``hi`` to the global histogram at ``low`` (raw-bit compares as in
        :meth:`_count_low_bytes`)."""
        (pat, flip) = self._low_byte_match(hi)
        nv = length - pos
        for i in cutlass.range_constexpr(4):
            x = w[i] ^ pat
            red_inc_global_if(
                low + Int64((w[i] ^ flip) & Int32(255)) * 4,
                Int32(x & Int32(65280) == 0) & Int32(2 * i < nv),
            )
            red_inc_global_if(
                low + Int64((w[i] >> 16 ^ flip) & Int32(255)) * 4,
                Int32(x & Int32(-16777216) == 0) & Int32(2 * i + 1 < nv),
            )

    @cute.jit
    def _low_tile_count(self, scan: SimpleNamespace, words: list, row, pos0, length, hi):
        """Count samples from the selected high bin into the row's low-byte histogram."""
        low = self._low_hist_addr(scan, row)
        if cutlass.const_expr(self.sample_compact):
            n = self._n_samples(length)
            for v in cutlass.range_constexpr(self.scan_tile // self.sample_period // 8):
                self._count_low_global(low, words[v], pos0 // self.sample_period + 8 * v, n, hi)
        else:
            for b in cutlass.range_constexpr(self.scan_tile // self.sample_period):
                p = pos0 + self.sample_offset + b * self.sample_period
                for h in cutlass.range_constexpr(2):
                    self._count_low_global(low, words[2 * b + h], p + 8 * h, length, hi)

    @cute.jit
    def _low_tile_loads(self, scan: SimpleNamespace, row, pos0, length, ok):
        """Load valid halves of each 16-sample block or groups of eight compact samples."""
        sbase = scan.scores_base + Int64(row) * scan.scores_stride * 2
        words = []
        if cutlass.const_expr(self.sample_compact):
            n = self._n_samples(length)
            for v in cutlass.range_constexpr(self.scan_tile // self.sample_period // 8):
                c = pos0 // self.sample_period + 8 * v
                words.append(
                    ldg_cg_v4_if(sbase + (scan.samples_off + Int64(c)) * 2, ok & Int32(c < n))
                )
        else:
            for b in cutlass.range_constexpr(self.scan_tile // self.sample_period):
                p = pos0 + self.sample_offset + b * self.sample_period
                for h in cutlass.range_constexpr(2):
                    words.append(ldg_cg_v4_if(sbase + Int64(p + 8 * h) * 2, ok & Int32(p < length)))
        return words

    @cute.jit
    def _scan_low_pass(
        self,
        scan: SimpleNamespace,
        row_first: Int32,
        off_first: Int32,
        count: Int32,
        group: Int32,
    ):
        """Count this CTA's samples in the selected high-byte bin of each distributed gate."""
        lane = cute.arch.lane_idx()
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nwarps = self.cfg.scan_groups * 4
        nthr = nwarps * 32
        t = wid * 32 + lane
        sHist = scan.sHist
        if wid == 0:
            sHist[256 + self.LT_LOW + lane] = Int32(-1)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        srow = row_first + lane
        length = Int32(0)
        if srow < scan.srows:
            length = self._row_len(scan.mCtxLens, srow)
        off = Int32(0)
        if lane == 0:
            off = off_first
        n = cutlass.max(self._n_steps(length) - off, Int32(0))
        incl = self._warp_prefix(n)
        start = incl - n
        m = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(start < count)))
        rank = Int32(0)
        if start < count and n > 0:
            rank = self._gate_rank(length)
        (rp, pos0) = self._low_tile(scan, start, m, off_first, t)
        len_t = cute.arch.shuffle_sync(length, rp)
        ok = Int32(t < count) & Int32(cute.arch.shuffle_sync(rank, rp) > 0)
        words = self._low_tile_loads(scan, row_first + rp, pos0, len_t, ok)
        for p in cutlass.range(wid, m, nwarps, unroll=1):
            rk = cute.arch.shuffle_sync(rank, p)
            if rk > 0:
                r = row_first + p
                state = self._state_addr(scan.states_base, r)
                c = self._hist_when_full(
                    state + 128, self._n_samples(cute.arch.shuffle_sync(length, p))
                )
                (hb, need, nb) = self._warp_select(c, rk, with_count=True)
                if lane == 0:
                    sHist[self.LT_LOW + p] = hb
                    sHist[256 + self.LT_LOW + p] = r
                    sHist[512 + self.LT_LOW + p] = need
                    sHist[768 + self.LT_LOW + p] = nb
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if ok != 0:
            self._low_tile_count(scan, words, row_first + rp, pos0, len_t, sHist[self.LT_LOW + rp])
        for i0 in cutlass.range(wid * 32 + nthr, count, nthr, unroll=1):
            i = i0 + lane
            (rpi, posi) = self._low_tile(scan, start, m, off_first, i)
            leni = cute.arch.shuffle_sync(length, rpi)
            oki = Int32(i < count) & Int32(cute.arch.shuffle_sync(rank, rpi) > 0)
            wi = self._low_tile_loads(scan, row_first + rpi, posi, leni, oki)
            if oki != 0:
                self._low_tile_count(
                    scan, wi, row_first + rpi, posi, leni, sHist[self.LT_LOW + rpi]
                )

    @cute.jit
    def _dist_gates(self, scan: SimpleNamespace, wid, m, r, rank, off_first):
        """Read the low histogram once all CTAs have contributed the expected sample count."""
        lane = cute.arch.lane_idx()
        nwarps = self.cfg.scan_groups * 4
        nthr = nwarps * 32
        sHist = scan.sHist
        if rank == 0:
            sHist[wid * 256 + self.LT_GATE + lane] = Int32(64512) | Int32(64512) << 16
        for p in cutlass.range(wid, m, nwarps, unroll=1):
            rk = cute.arch.shuffle_sync(rank, p)
            if rk > 0:
                rr = cute.arch.shuffle_sync(r, p)
                state = self._state_addr(scan.states_base, rr)
                hit = cute.arch.vote_ballot_sync(sHist[256 + self.LT_LOW + lane] == rr)
                hb = Int32(0)
                need = Int32(0)
                nb = Int32(0)
                if hit != 0:
                    e = Int32(cute.arch.popc((hit & -hit) - 1))
                    hb = sHist[self.LT_LOW + e]
                    need = sHist[512 + self.LT_LOW + e]
                    nb = sHist[768 + self.LT_LOW + e]
                else:
                    hb_lo = ldg_cg_v4(state + 128 + 4 * (248 - 8 * lane))
                    hb_hi = ldg_cg_v4(state + 128 + 4 * (252 - 8 * lane))
                    c = [
                        hb_hi[3],
                        hb_hi[2],
                        hb_hi[1],
                        hb_hi[0],
                        hb_lo[3],
                        hb_lo[2],
                        hb_lo[1],
                        hb_lo[0],
                    ]
                    (hb, need, nb) = self._warp_select(c, rk, with_count=True)
                cl = self._hist_when_full(self._low_hist_addr(scan, rr), nb)
                (lb, _) = self._warp_select(cl, need)
                h = self._gate_bits(hb, lb)
                if lane < nwarps:
                    sHist[lane * 256 + self.LT_GATE + p] = h | h << 16
                if lane == 0 and scan.cta == 0 and (p > 0 or off_first == 0):
                    st_global_i32(state + 16, h)
                    st_relaxed_gpu(state + 12, Int32(65536) | h)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _wait_list_gate(self, state: Int64) -> Int32:
        gate = ld_relaxed_gpu(state + 12)
        while gate == 0:
            nanosleep(Int32(64))
            gate = ld_relaxed_gpu(state + 12)
        return gate & Int32(65535)

    @cute.jit
    def _short_gate(self, scan: SimpleNamespace, row: Int32, uniform: cutlass.Constexpr) -> Int32:
        gate = Int32(0)
        if cutlass.const_expr(self.owner_gate):
            gate = scan.sHist[self.owner_slot]
        if gate == 0:
            state = self._state_addr(scan.states_base, row)
            if cutlass.const_expr(uniform):
                # The tagged word is written once. Retry together until every lane has it.
                gate = ld_relaxed_gpu(state + 12)
                while cute.arch.vote_any_sync(gate == 0):
                    if cutlass.const_expr(self.cfg.list_ns):
                        nanosleep(Int32(self.cfg.list_ns))
                    gate = ld_relaxed_gpu(state + 12)
            else:
                gate = self._wait_list_gate(state)
        return gate & Int32(65535)

    @cute.jit
    def _list_bits(self, words: list, gate: Int32) -> Int32:
        """Compare eight signed FP16 scores."""
        bits = Int32(0)
        for q in cutlass.range_constexpr(4):
            h2 = hset2_ge(words[q], gate)
            bits = bits | (h2 >> 13 & Int32(1)) << 2 * q
            bits = bits | (h2 >> 29 & Int32(1)) << 2 * q + 1
        return bits

    @cute.jit
    def _list_valid(self, remaining: Int32) -> Int32:
        nval = cutlass.max(cutlass.min(remaining, Int32(8)), 0)
        return (Int32(1) << nval) - Int32(1)

    @cute.jit
    def _list_mask(self, words: list, gate: Int32, remaining: Int32) -> Int32:
        return self._list_bits(words, gate) & self._list_valid(remaining)

    @cute.jit
    def _list_first_id(self, scan: SimpleNamespace, pages: Int32, t: Int32, sub: Int32) -> Int32:
        """Map a tile's eight-key group to the first row in the MLA pool."""
        page = t * self.idx_pages_per_tile + sub * 8 // self.cfg.page_size
        block = ld_shared_i32(pages + page * 4)
        block = block * scan.mla_block_scale + scan.mla_block_offset
        return block * self.cfg.page_size + sub * 8 % self.cfg.page_size

    @cute.jit
    def _emit_bits(
        self, list_addr: Int64, slot: Int32, first_id: Int32, bits: Int32, ab: Int32
    ) -> None:
        """Scatter in descending order within each eight-key group."""
        if cutlass.const_expr(self.cfg.wide_list):
            for i in cutlass.range_constexpr(8):
                bit = 7 - i
                dst = slot + Int32(cute.arch.popc(bits >> (bit + 1)))
                if bits & (1 << bit) != 0 and dst < self.list_cap:
                    st_global_i32(list_addr + Int64(dst) * 4, first_id + bit)
        else:
            while bits != 0:
                e = bfind_u32(bits)
                bits = bits ^ Int32(1) << e
                if slot < self.list_cap:
                    entry = first_id + e
                    if cutlass.const_expr(self.cfg.pair_rows):
                        flags = ab >> e & 1 | (ab >> (8 + e) & 1) << 1
                        entry = entry | flags << self.PAIR_BIT_0
                    st_global_i32(list_addr + Int64(slot) * 4, entry)
                slot += 1

    @cute.jit
    def _short_reserve(self, scan: SimpleNamespace, row: Int32, lo: Int32, hi: Int32) -> None:
        """One warp per segment. Each lane scans two consecutive tile counts."""
        sHist = scan.sHist
        lane = cute.arch.lane_idx()
        t = lo + 2 * lane
        c0, c1 = Int32(0), Int32(0)
        if t < hi:
            c0 = sHist[t]
        if t + 1 < hi:
            c1 = sHist[t + 1]
        incl = self._warp_prefix(c0 + c1)
        base = Int32(0)
        if lane == 31 and incl > 0:
            base = atom_add_global(self._state_addr(scan.states_base, row), incl)
        slot = cute.arch.shuffle_sync(base, 31) + incl - c1
        if t < hi:
            sHist[256 + t] = slot - c0
        if t + 1 < hi:
            sHist[256 + t + 1] = slot

    @cute.jit
    def _short_slice(self, scan: SimpleNamespace) -> tuple[cutlass.Boolean, Int32, Int32, Int32]:
        """A whole local slice of at most three equal-length rows fits one list item."""
        length = cute.arch.shuffle_sync(scan.lens0, 0)
        steps = self._n_steps(length)
        count = scan.p1 - scan.p0
        end = scan.off0 + count
        m = 1 + Int32(end > steps) + Int32(end > 2 * steps)
        ragged = cute.arch.vote_ballot_sync(cute.arch.lane_idx() < m and scan.lens0 != length)
        short = (
            scan.use_local
            and count > 0
            and count <= self.cfg.short_list_steps
            and count <= self.list_stash_tiles
            and end <= 3 * steps
            and ragged == 0
        )
        return short, length, steps, m

    @cute.jit
    def _short_pages(
        self,
        scan: SimpleNamespace,
        row: Int32,
        off: Int32,
        count: Int32,
        wid: Int32,
        length: Int32,
        steps: Int32,
        pages: Int32,
    ) -> None:
        lane = cute.arch.lane_idx()
        end0 = steps - off
        end1 = end0 + steps
        ppt = self.idx_pages_per_tile
        page_size = self.cfg.page_size
        # Fetch at most 256 pages while gates are pending.
        i = wid * 32 + lane
        if i < count * ppt:
            t = i // ppt
            rp = Int32(t >= end0) + Int32(t >= end1)
            step = off + t - rp * steps
            page = cutlass.min((2 * step + scan.cta) * ppt + i % ppt, (length - 1) // page_size)
            src = scan.mla_bt_base + (Int64(row + rp) * scan.mla_bt_stride + page) * 4
            cp_async_4(pages + i * 4, src)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _scan_list_short(
        self,
        scan: SimpleNamespace,
        row: Int32,
        off: Int32,
        count: Int32,
        group: Int32,
        length: Int32,
        steps: Int32,
        m: Int32,
    ) -> None:
        """Emit up to 64 local Q1 tiles spanning at most three equal-length rows."""
        sHist = scan.sHist
        lane = cute.arch.lane_idx()
        wid = 4 * group + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nwarps = 4 * self.cfg.scan_groups
        nthr = 32 * nwarps
        end0 = steps - off
        end1 = end0 + steps
        ppt = self.idx_pages_per_tile
        if cutlass.const_expr(self.private_short):
            # Words 0..255 hold the central gate histogram, and 256..319 the bases.
            # Up to 64 tiles need 256 page IDs and 512 words of packed masks.
            pages = scan.hist_base + 4 * self.SHORT_PAGES
            masks = scan.hist_base + 4 * self.SHORT_MASKS
        else:
            pages = scan.stash_base
            masks = pages + self.cfg.short_list_steps * ppt * 4
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

        if cutlass.const_expr(not self.early_list):
            self._short_pages(scan, row, off, count, wid, length, steps, pages)

        tiny = count <= 2 and m == 1
        gate = Int32(64512)
        if cutlass.const_expr(self.cfg.list_gates):
            gate = self._list_gates(scan, wid, m, row + lane, length, length, 1)[0]
        sub = lane % 16
        if tiny:
            # Both tiles, their prefix and the reservation fit in one warp.
            if wid == 0:
                t = cutlass.min(lane // 16, count - 1)
                pos = (2 * (off + t) + scan.cta) * self.scan_tile + sub * 8
                words = ld_shared_v4(scan.local_base + t * 256 + sub * 16)
                valid = self._list_valid(length - pos)
                if lane >= count * 16:
                    valid = Int32(0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
                first_id = self._list_first_id(scan, pages, t, sub)
                if cutlass.const_expr(self.cfg.list_gates):
                    gate = cute.arch.shuffle_sync(gate, 0)
                else:
                    if cute.arch.vote_any_sync(valid != 0) and self._has_sample_gate(length):
                        gate = self._short_gate(scan, row, True)
                bits = self._list_bits(words, gate | gate << 16) & valid
                kept = Int32(cute.arch.popc(bits))
                incl = self._warp_prefix(kept)
                base = Int32(0)
                if lane == 31 and incl > 0:
                    base = atom_add_global(self._state_addr(scan.states_base, row), incl)
                cute.arch.sync_warp()
                slot = cute.arch.shuffle_sync(base, 31) + incl - kept
                self._emit_bits(
                    self._list_addr(scan.lists_base, row), slot, first_id, bits, Int32(0)
                )
        else:
            if cutlass.const_expr(not self.cfg.list_gates):
                if cutlass.const_expr(self.early_list and self.streaming_q1):
                    # A single portion lets the whole warp poll the same tagged gate.
                    if self._has_sample_gate(length):
                        if m == 1:
                            gate = self._short_gate(scan, row, True)
                        elif lane < m:
                            gate = self._short_gate(scan, row + lane, False)
                else:
                    if lane < m and self._has_sample_gate(length):
                        gate = self._short_gate(scan, row + lane, False)
            gate = gate | gate << 16
            # Half a warp compares one tile. The first 64 words in each retired
            # histogram are disjoint from the coalesced emitter's scratch.
            for pair in cutlass.range(wid, (count + 1) // 2, nwarps, unroll=1):
                t = 2 * pair + lane // 16
                tile = cutlass.min(t, count - 1)
                rp = Int32(tile >= end0) + Int32(tile >= end1)
                step = off + tile - rp * steps
                pos = (2 * step + scan.cta) * self.scan_tile + sub * 8
                words = ld_shared_v4(scan.local_base + tile * 256 + sub * 16)
                bits = self._list_mask(words, cute.arch.shuffle_sync(gate, rp), length - pos)
                kept = Int32(cute.arch.popc(bits))
                incl = kept
                for d in cutlass.range_constexpr(4):
                    up = cute.arch.shuffle_sync_up(incl, 1 << d)
                    if sub >= 1 << d:
                        incl += up
                if t < count:
                    st_shared_u16(masks + (t * 16 + sub) * 2, bits | (incl - kept) << 8)
                    if sub == 15:
                        sHist[t] = incl
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            if wid < m:
                lo = cutlass.max(wid * steps - off, 0)
                hi = cutlass.min((wid + 1) * steps - off, count)
                self._short_reserve(scan, row + wid, lo, hi)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            worker = wid if self.cfg.list_coalesce else 2 * wid + lane // 16
            workers = nwarps if self.cfg.list_coalesce else 2 * nwarps
            sub = lane // 2 if self.cfg.list_coalesce else lane % 16
            for t in cutlass.range(worker, count, workers, unroll=1):
                rp = Int32(t >= end0) + Int32(t >= end1)
                addr = self._list_addr(scan.lists_base, row + rp)
                first_id = self._list_first_id(scan, pages, t, sub)
                slot = sHist[256 + t]
                v = ld_shared_u16(masks + (t * 16 + sub) * 2)
                if cutlass.const_expr(self.cfg.list_coalesce):
                    self._emit_coalesced(
                        sHist, wid * 256, addr, slot, sHist[t], first_id, v, Int32(0)
                    )
                else:
                    self._emit_bits(addr, slot + (v >> 8), first_id, v & Int32(255), Int32(0))

    @cute.jit
    def _scan_list_slice(
        self,
        scan: SimpleNamespace,
        row: Int32,
        off: Int32,
        count: Int32,
        first_step: Int32,
        group: Int32,
    ) -> None:
        # ITEM_LIST word 3 is the slice-relative step, including earlier list items.
        local = scan.local_base + first_step * (self.cfg.scan_qn * self.scan_tile * 2)
        if cutlass.const_expr(self.short_list):
            short, length, steps, m = scan.short
            if short and count == scan.p1 - scan.p0:
                self._scan_list_short(scan, row, off, count, group, length, steps, m)
            else:
                self._scan_list_pass(scan, row, off, count, group, Int32(0), local)
        elif cutlass.const_expr(self.cfg.scan_qn in (1, 2, 4)):
            self._scan_list_pass(scan, row, off, count, group, Int32(0), local)
        else:
            for qi in cutlass.range(self.cfg.scan_qn, unroll=1):
                self._scan_list_pass(scan, row, off, count, group, qi, local)

    def _list_pass_rows(self) -> int:
        """Number of query rows handled by one list pass, including both rows of each pair."""
        return self.cfg.scan_qn if self.cfg.scan_qn in (2, 4) else 1

    @cute.jit
    def _list_round_loads(self, scan, item, half, k0, rp, nxt):
        """Stage MLA page IDs and, for a global slice, one half-warp's tile of scores."""
        raw, stash_blk, tbl, m, count, row_first, off_first, qi = item
        nw = self._list_pass_rows()

        lane = cute.arch.lane_idx()
        nhalf = 2 * self.cfg.scan_groups * 4
        sub = lane % 16
        ppt = self.idx_pages_per_tile
        lpp = self.cfg.page_size // 8
        sHist = scan.sHist
        t = half + nhalf * k0
        if t < count:
            (rp, nxt) = self._list_cursor(sHist, tbl, m, count, t, rp, nxt)
            ln = sHist[tbl + self.LT_LEN + rp]
            off = Int32(0)
            if rp == 0:
                off = off_first
            step = off + t - sHist[tbl + self.LT_START + rp]
            pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
            qrow0 = (row_first + rp) * self.cfg.scan_qn + qi
            pos0c = cutlass.min(pos0, (ln - 1) // 8 * 8)
            rslot = t
            if cutlass.const_expr(self.cfg.list_window):
                rslot = k0 % self.list_raw_rounds * nhalf + half
            for j in cutlass.range_constexpr(nw):
                cp_async_16_zfill(
                    raw + ((rslot * nw + j) * 16 + sub) * 16,
                    scan.scores_base + (Int64(qrow0 + j) * scan.scores_stride + pos0c) * 2,
                    Int32(16),
                )
            if sub % lpp == 0:
                last_page = (ln + self.cfg.page_size - 1) // self.cfg.page_size - 1
                page = cutlass.min(pos0 // self.cfg.page_size, last_page)
                cp_async_4(
                    stash_blk + (t * ppt + sub // lpp) * 4,
                    scan.mla_bt_base
                    + (Int64(self._request(qrow0)) * scan.mla_bt_stride + page) * 4,
                )
        if cutlass.const_expr(self.cfg.list_window):
            cute.arch.cp_async_commit_group()
        return (rp, nxt)

    @cute.jit
    def _list_cursor(self, sHist: cute.Tensor, tbl, m, count, t, rp, nxt):
        """Advance to the row portion containing tile t and return its exclusive end."""
        while t >= nxt:
            rp = rp + 1
            nxt = count
            if rp + 1 < m:
                nxt = sHist[tbl + self.LT_START + rp + 1]
        return (rp, nxt)

    @cute.jit
    def _list_prefix(self, masks: list[Int32], sub: Int32) -> tuple[list[Int32], list[Int32]]:
        """Half-warp exclusive list offsets and inclusive counts for each query."""
        counts = [Int32(cute.arch.popc(mask)) for mask in masks]
        if cutlass.const_expr(self.cfg.packed_q4):
            # A half-warp contributes at most 16 * 8 = 128 keys per query, so
            # neither the prefix add nor the exclusive subtraction crosses bytes.
            packed = Uint32(0)
            for j in cutlass.range_constexpr(4):
                packed = packed | Uint32(counts[j]) << (8 * j)
            counts = [packed]
        offsets, totals = [], []
        for j in cutlass.range_constexpr(len(counts)):
            incl = counts[j]
            for d in cutlass.range_constexpr(4):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if sub >= 1 << d:
                    incl += up
            offsets.append(incl - counts[j])
            totals.append(incl)
        if cutlass.const_expr(self.cfg.packed_q4):
            offsets = [Int32((offsets[0] >> (8 * j)) & Uint32(255)) for j in range(4)]
            totals = [Int32((totals[0] >> (8 * j)) & Uint32(255)) for j in range(4)]
        return offsets, totals

    @cute.jit
    def _list_offsets_reserve(self, scan: SimpleNamespace, cnt, count, start, m, r):
        """Replace tile counts by exclusive offsets, then reserve one contiguous span per row.
        The sentinel at count holds the total for the final row."""
        lane = cute.arch.lane_idx()
        incl = Int32(0)
        # Cache one contiguous run per lane. Windowed Q1 slices often exceed
        # 64 steps, but up to 256 still fit in eight registers per lane.
        width = 8 if self.wide_masks and self.cfg.scan_qn == 1 else 2
        if count <= 32 * width:
            t = width * lane
            run = Int32(0)
            sums = []
            for j in cutlass.range_constexpr(width):
                c = Int32(0)
                if t + j < count:
                    c = ld_shared_i32(cnt + (t + j) * 4)
                run += c
                sums.append(run)
            incl = self._warp_prefix(run)
            for j in cutlass.range_constexpr(width):
                if t + j < count:
                    prefix = Int32(0) if j == 0 else sums[j - 1]
                    st_shared_i32(cnt + (t + j) * 4, incl - run + prefix)
        else:
            k = (count + 31) // 32
            lo = cutlass.min(lane * k, count)
            hi = cutlass.min(lo + k, count)
            mine = Int32(0)
            for t in cutlass.range(lo, hi, unroll=1):
                mine = mine + ld_shared_i32(cnt + t * 4)
            incl = self._warp_prefix(mine)
            run = incl - mine
            for t in cutlass.range(lo, hi, unroll=1):
                c = ld_shared_i32(cnt + t * 4)
                st_shared_i32(cnt + t * 4, run)
                run = run + c
        if lane == 31:
            st_shared_i32(cnt + count * 4, incl)
        cute.arch.sync_warp()
        next_start = cute.arch.shuffle_sync_down(start, 1)
        end = count
        if lane + 1 < m:
            end = next_start
        if lane >= m:
            end = start
        p0 = ld_shared_i32(cnt + cutlass.min(start, count) * 4)
        kept = ld_shared_i32(cnt + cutlass.min(end, count) * 4) - p0
        base = Int32(0)
        if lane < m and kept > 0:
            base = atom_add_global(self._state_addr(scan.states_base, r), kept)
        return base - p0

    @cute.jit
    def _emit_coalesced(
        self,
        sHist: cute.Tensor,
        tbl: Int32,
        list_addr: Int64,
        slot: Int32,
        count: Int32,
        first_id: Int32,
        v: Int32,
        ab: Int32,
    ) -> None:
        """Compact a tile in the warp's 128 retired gate words, then drain in lane order."""
        lane = cute.arch.lane_idx()
        # Adjacent lanes share one mask. The even lane emits keys 7..4 first.
        shift = 4 - (lane % 2) * 4
        dst = v >> 8
        if lane % 2 != 0:
            dst += Int32(cute.arch.popc(v & Int32(240)))
        scratch = tbl + self.LT_GATE
        for j in cutlass.range_constexpr(4):
            e = shift + 3 - j
            if v & (Int32(1) << e) != 0:
                entry = first_id + e
                if cutlass.const_expr(self.cfg.pair_rows):
                    flags = ab >> e & 1 | (ab >> (8 + e) & 1) << 1
                    entry = entry | flags << self.PAIR_BIT_0
                sHist[scratch + dst] = entry
                dst += 1
        cute.arch.sync_warp()
        for i in cutlass.range(lane, cutlass.min(count, self.list_cap - slot), 32, unroll=1):
            st_global_i32(list_addr + Int64(slot + i) * 4, sHist[scratch + i])
        cute.arch.sync_warp()

    @cute.jit
    def _scan_list_pass(
        self,
        scan: SimpleNamespace,
        row_first: Int32,
        off_first: Int32,
        count: Int32,
        group: Int32,
        qi: Int32,
        local: Int32,
    ):
        """Compare eight scores per lane, then reserve and emit using the retired K ring.
        A pair shares one reservation and records both membership masks for the scatter.
        """
        lane = cute.arch.lane_idx()
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nwarps = self.cfg.scan_groups * 4
        nthr = nwarps * 32
        nhalf = 2 * nwarps
        half = 2 * wid + lane // 16
        sub = lane % 16
        sHist = scan.sHist
        nw = self._list_pass_rows()
        union = self.cfg.pair_rows
        lstep = 2 if union else 1
        nq = nw // lstep

        tbl = wid * 256
        cap = self.list_stash_tiles
        ppt = self.idx_pages_per_tile
        stash = scan.stash_base
        # Striped emission needs the same mask/count stride for all four queries.
        stash_blk = stash if self.cfg.striped_q4 else stash + cap * 32
        first_bits = stash + cap * 4 * ppt if self.cfg.striped_q4 else stash
        stash_cnt = stash + cap * (32 + 4 * ppt)
        row_bytes = cap * 32 + (cap + 1) * 4
        stash_bits = [first_bits] + [
            stash_cnt + (cap + 1) * 4 + j * row_bytes for j in range(nw - 1)
        ]
        stash_cnts = [stash_cnt] + [b + cap * 32 for b in stash_bits[1:]]
        raw = (stash_cnt + (cap + 1) * 4 + (nw - 1) * row_bytes + 15) // 16 * 16
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        srow = row_first + lane
        r = srow * self.cfg.scan_qn + qi
        length = Int32(0)
        scan_length = Int32(0)
        if srow < scan.srows:
            if cutlass.const_expr(nw == self.cfg.scan_qn):
                length = scan.lens0
                if row_first != scan.row0:
                    length = self._scan_len(scan.mCtxLens, srow)
                scan_length = length
            else:
                length = self._row_len(scan.mCtxLens, r + nw - 1)
                scan_length = self._scan_len(scan.mCtxLens, srow)
        off = Int32(0)
        if lane == 0:
            off = off_first
        n = cutlass.max(self._n_steps(scan_length) - off, Int32(0))
        incl = self._warp_prefix(n)
        start = incl - n
        m = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(start < count)))
        sHist[tbl + self.LT_START + lane] = start
        sHist[tbl + self.LT_LEN + lane] = length
        cute.arch.sync_warp()
        rounds = (count + nhalf - 1) // nhalf
        wr = self.list_raw_rounds
        prefetch = rounds
        if cutlass.const_expr(self.cfg.list_window):
            prefetch = cutlass.min(rounds, wr)
        item = (raw, stash_blk, tbl, m, count, row_first, off_first, qi)
        rpl = Int32(0)
        nxtl = count
        if m > 1:
            nxtl = sHist[tbl + self.LT_START + 1]
        if scan.use_local:
            # Only page IDs come from global memory. Pack consecutive pages into
            # one warp load and let it overlap gate selection and mask generation.
            for i in cutlass.range(wid * 32 + lane, count * ppt, nthr, unroll=1):
                t = i // ppt
                rpl, nxtl = self._list_cursor(sHist, tbl, m, count, t, rpl, nxtl)
                ln = sHist[tbl + self.LT_LEN + rpl]
                step = t - sHist[tbl + self.LT_START + rpl]
                if rpl == 0:
                    step += off_first
                page = cutlass.min(
                    (2 * step + scan.cta) * ppt + i % ppt, (ln - 1) // self.cfg.page_size
                )
                request = self._scan_request(row_first + rpl)
                src = scan.mla_bt_base + (Int64(request) * scan.mla_bt_stride + page) * 4
                cp_async_4(stash_blk + i * 4, src)
            cute.arch.cp_async_commit_group()
        else:
            for k0 in cutlass.range(0, prefetch, unroll=1):
                rpl, nxtl = self._list_round_loads(scan, item, half, k0, rpl, nxtl)
            if cutlass.const_expr(not self.cfg.list_window):
                cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.cfg.list_gates):
            gates = self._list_gates(scan, wid, m, r, length, scan_length, nw)
            for j in cutlass.range_constexpr(nw):
                sHist[tbl + self.LT_GATE + 32 * j + lane] = gates[j] & Int32(65535) | gates[j] << 16
        elif cutlass.const_expr(self.cfg.dist_gates):
            rank = Int32(0)
            if start < count and n > 0:
                rank = self._gate_rank(length)
            self._dist_gates(scan, wid, m, r, rank, off_first)
        elif cutlass.const_expr(nw > 1):
            # Poll all queries of a scan row together, then transpose into the
            # per-warp table used by the mask pass.
            for base in cutlass.range(0, m * nw, 32, unroll=1):
                portion = (base + lane) // nw
                j = lane % nw
                keys = cute.arch.shuffle_sync(length, portion) - (nw - 1 - j)
                steps = cute.arch.shuffle_sync(n, portion)
                if portion < m:
                    gate_h = Int32(64512)
                    if steps > 0 and self._has_sample_gate(keys):
                        state = self._state_addr(scan.states_base, (row_first + portion) * nw + j)
                        gate_h = self._wait_list_gate(state)
                    sHist[tbl + self.LT_GATE + 32 * j + portion] = gate_h | gate_h << 16
        else:
            gate_h = Int32(64512)
            if start < count and n > 0 and self._has_sample_gate(length):
                gate_h = self._wait_list_gate(self._state_addr(scan.states_base, r))
            sHist[tbl + self.LT_GATE + lane] = gate_h | gate_h << 16
        cute.arch.sync_warp()
        unroll = 2 if self.cfg.list_window and not self.wide_masks else 1
        if not scan.use_local:
            if cutlass.const_expr(self.cfg.list_window):
                if rounds <= wr:
                    cute.arch.cp_async_wait_group(0)
            else:
                cute.arch.cp_async_wait_group(0)
        rp = Int32(0)
        nxt = count
        if m > 1:
            nxt = sHist[tbl + self.LT_START + 1]
        for k1 in cutlass.range(0, (rounds + unroll - 1) // unroll, unroll=1):
            if cutlass.const_expr(self.cfg.list_window):
                if not scan.use_local and rounds > wr:
                    cute.arch.cp_async_wait_group(wr - unroll)
            tiles = []
            for u in cutlass.range_constexpr(unroll):
                kr = unroll * k1 + u
                t = half + nhalf * kr
                tq = cutlass.min(t, count - 1)
                (rp, nxt) = self._list_cursor(sHist, tbl, m, count, tq, rp, nxt)
                rslot = tq
                if cutlass.const_expr(self.cfg.list_window):
                    rslot = kr % wr * nhalf + half
                ln = sHist[tbl + self.LT_LEN + rp]
                off = Int32(0)
                if rp == 0:
                    off = off_first
                step = off + tq - sHist[tbl + self.LT_START + rp]
                pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
                if t >= count:
                    pos0 = ln
                src = raw + rslot * nw * 256
                if cutlass.const_expr(self.cfg.local_scores):
                    if scan.use_local:
                        src = local + (tq * self.cfg.scan_qn + qi) * 256
                ws = []
                for j in cutlass.range_constexpr(nw):
                    ws.append(ld_shared_v4(src + j * 256 + sub * 16))
                g2 = [sHist[tbl + self.LT_GATE + 32 * j + rp] for j in range(nw)]
                tiles.append((t, ln, pos0, ws, g2))
            outs = []
            for u in cutlass.range_constexpr(unroll):
                (t, ln, pos0, ws, g2) = tiles[u]
                row_bits = []
                for j in cutlass.range_constexpr(nw):
                    remaining = ln - (nw - 1 - j) - pos0
                    row_bits.append(self._list_mask(ws[j], g2[j], remaining))
                list_bits = row_bits
                if cutlass.const_expr(union):
                    list_bits = [row_bits[2 * qq] | row_bits[2 * qq + 1] for qq in range(nq)]
                offsets, incls = self._list_prefix(list_bits, sub)
                outs.append((row_bits, list_bits, offsets, incls))
            for u in cutlass.range_constexpr(unroll):
                t = tiles[u][0]
                (row_bits, list_bits, offsets, incls) = outs[u]
                for qq in cutlass.range_constexpr(nq):
                    if t < count:
                        st_shared_u16(
                            stash_bits[qq] + (t * 16 + sub) * 2,
                            list_bits[qq] | offsets[qq] << 8,
                        )
                        if sub == 15:
                            st_shared_i32(stash_cnts[qq] + t * 4, incls[qq])
                if cutlass.const_expr(union):
                    if t < count:
                        for qq in cutlass.range_constexpr(nq):
                            st_shared_u16(
                                stash_bits[nq + qq] + (t * 16 + sub) * 2,
                                row_bits[2 * qq] | row_bits[2 * qq + 1] << 8,
                            )
            if cutlass.const_expr(self.cfg.list_window):
                if not scan.use_local and rounds > wr:
                    for u in cutlass.range_constexpr(unroll):
                        (rpl, nxtl) = self._list_round_loads(
                            scan, item, half, unroll * k1 + u + wr, rpl, nxtl
                        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        for qq in cutlass.range_constexpr(nq):
            if wid == qq:
                base = self._list_offsets_reserve(
                    scan, stash_cnts[qq], count, start, m, r + lstep * qq
                )
                sHist[qq * 256 + self.LT_BASE + lane] = base
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        rp = Int32(0)
        nxt = count
        if m > 1:
            nxt = sHist[tbl + self.LT_START + 1]
        # Every round advances by a multiple of four half-warps. A striped
        # worker keeps the same query and advances by nhalf // 4 tiles.
        if cutlass.const_expr(self.cfg.striped_q4):
            query = half % 4
            worker, workers = half // 4, nhalf // 4
            emit_bits = [stash_bits[0] + query * row_bytes]
            emit_counts = [stash_cnts[0] + query * row_bytes]
        else:
            query = Int32(0)
            worker = wid if self.cfg.list_coalesce else half
            workers = nwarps if self.cfg.list_coalesce else nhalf
            sub = lane // 2 if self.cfg.list_coalesce else lane % 16
            emit_bits, emit_counts = stash_bits, stash_cnts
        for t in cutlass.range(worker, count, workers, unroll=1):
            (rp, nxt) = self._list_cursor(sHist, tbl, m, count, t, rp, nxt)
            first_id = self._list_first_id(scan, stash_blk, t, sub)
            for j in cutlass.range_constexpr(1 if self.cfg.striped_q4 else nq):
                qq = query + j
                bits_base = emit_bits[j]
                cnt_base = emit_counts[j]
                ab = Int32(0)
                if cutlass.const_expr(union):
                    ab = ld_shared_u16(stash_bits[nq + j] + (t * 16 + sub) * 2)
                v = ld_shared_u16(bits_base + (t * 16 + sub) * 2)
                offset = ld_shared_i32(cnt_base + t * 4)
                slot = sHist[qq * 256 + self.LT_BASE + rp] + offset
                list_addr = self._list_addr(
                    scan.lists_base, (row_first + rp) * self.cfg.scan_qn + qi + lstep * qq
                )
                if cutlass.const_expr(self.cfg.list_coalesce):
                    kept = ld_shared_i32(cnt_base + (t + 1) * 4) - offset
                    self._emit_coalesced(sHist, tbl, list_addr, slot, kept, first_id, v, ab)
                else:
                    slot += v >> 8
                    bits = v & Int32(255)
                    self._emit_bits(list_addr, slot, first_id, bits, ab)

    @cute.jit
    def _rope_thread(self, warp_idx, tidx) -> Int32:
        """This thread's index among the CTA's rope warps' threads."""
        return tidx - 64 * Int32(warp_idx >= 10)

    @cute.jit
    def _rope_vec(self, scan: SimpleNamespace, rope: SimpleNamespace, j, nr):
        """Map an eight-element vector to its token, RoPE coordinates and KV block.
        Query RoPE vectors precede the 72 vectors of each KV row."""
        heads = self.cfg.num_heads
        n = self.cfg.rows_per_request
        vecs = (self.latent_dim + self.rope_dim) // 8
        lat_vecs = self.latent_dim // 8
        nqr = rope.tokens * heads * (vecs - lat_vecs)
        g = j // (vecs - lat_vecs)
        v = lat_vecs + j - g * (vecs - lat_vecs)
        tok = g // heads
        if j >= nqr:
            tok = (j - nqr) // vecs
            g = tok * heads
            v = j - nqr - tok * vecs
        g = g + rope.tok0 * heads
        tok = tok + rope.tok0
        if j >= nqr:
            g = tok
        ok = Int32(j < nr)
        pos = ld_s32_if(rope.kvl + Int64(tok // n) * 4, ok) - n + tok % n
        d0 = v % 8 * 8
        cs_row = rope.cs + Int64(pos) * (2 * self.rope_dim * 4)
        bt = scan.mMlaBT
        entry = ld_s32_if(
            bt.iterator.toint()
            + (Int64(self._request(tok)) * bt.stride[0] + pos // self.cfg.page_size) * 4,
            ok * Int32(j >= nqr),
        )
        return SimpleNamespace(
            j=j,
            kv=j >= nqr,
            g=g,
            v=v,
            tok=tok,
            pos=pos,
            d0=d0,
            cs=[ld_f32x2_if(cs_row + (d0 // 2 + e) * 8, ok) for e in range(4)],
            blk=entry * scan.mla_block_scale + scan.mla_block_offset,
        )

    @cute.jit
    def _rope_prep(self, scan: SimpleNamespace, rope: SimpleNamespace, k: Int32):
        """Prefetch RoPE coordinates and trigonometric pairs before the PDL wait."""
        heads = self.cfg.num_heads
        nr = rope.tokens * (heads * self.rope_dim + self.latent_dim + self.rope_dim) // 8
        return [
            self._rope_vec(scan, rope, rope.base + k + b * rope.stride, nr)
            for b in range(self.ROPE_PREP if self.cfg.rope_qkv else 0)
        ]

    @cute.jit
    def _rope_work(self, scan: SimpleNamespace, rope: SimpleNamespace, k: Int32, prep):
        """After the dependency wait, rotate and quantize Q/K and append the latent KV rows."""
        heads = self.cfg.num_heads
        row_bytes = self.latent_dim + self.rope_dim
        lat_vecs = self.latent_dim // 8
        nr = rope.tokens * (heads * self.rope_dim + row_bytes) // 8
        nl = rope.tokens * heads * lat_vecs
        t = rope.base + k
        stride = rope.stride
        ws = [ld_v4_if(self._rope_src(rope, it), Int32(it.j < nr)) for it in prep]
        if cutlass.const_expr(False):
            lw = self._rope_latent_loads(rope, t, stride, nl)
        if cutlass.const_expr(False):
            for b in cutlass.range_constexpr(self.ROPE_PREP):
                self._rope_store(scan, rope, prep[b], ws[b], nr)
            jr = t + self.ROPE_PREP * stride
            while jr < nr:
                it = self._rope_vec(scan, rope, jr, nr)
                self._rope_store(scan, rope, it, ld_global_v4(self._rope_src(rope, it)), nr)
                jr = jr + stride
        if cutlass.const_expr(False):
            self._rope_latent_stores(rope, t, stride, nl, lw)
            i = t + self.ROPE_BATCH * stride
            while i < nl:
                self._rope_latent_stores(
                    rope, i, stride, nl, self._rope_latent_loads(rope, i, stride, nl)
                )
                i = i + self.ROPE_BATCH * stride
        self._rope_done(scan, k)

    @cute.jit
    def _rope_done(self, scan: SimpleNamespace, k: Int32):
        """Publish the CTA's RoPE writes to subsequent async-proxy readers."""
        fence_proxy_async_global()
        cute.arch.barrier(
            barrier_id=self.rope_barrier_id,
            number_of_threads=self.ROPE_WARPS * self.threads_per_warp,
        )
        if k == 0:
            red_add_release_global(
                self._state_addr(scan.states_base, 0) + ROPE_DONE_WORD * 4, Int32(1)
            )

    @cute.jit
    def __call__(
        self,
        idx_kv: cute.Tensor,
        idx_q: cute.Tensor,
        idx_w: cute.Tensor,
        idx_bt: cute.Tensor,
        mla_bt: cute.Tensor,
        ctx_lens: cute.Tensor,
        request_lens: Optional[cute.Tensor],
        plan: Optional[cute.Tensor],
        lists: cute.Tensor,
        states: cute.Tensor,
        clear_states: Optional[cute.Tensor],
        scores: cute.Tensor,
        mla_block_scale: Int32,
        mla_block_offset: Int32,
        q_base: Int64,
        kv_base: Int64,
        rope_fq: Int64,
        rope_qpe: Int64,
        rope_qpe_st: Int32,
        rope_qpe_sh: Int32,
        rope_lat: Int64,
        rope_lat_st: Int32,
        rope_cs: Int64,
        rope_kvl: Int64,
        stream: cuda.CUstream,
    ) -> None:
        grid = (2 * self.cfg.max_active_clusters, 1, 1)
        fp8 = cutlass.Float8E4M3FN
        scan_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float16,
            tcgen05.CtaGroup.TWO,
            (2 * self.scan_tile, self.scan_n),
        )
        scan_acc_fake = scan_tiled_mma.make_fragment_C(
            cute.append(
                scan_tiled_mma.partition_shape_C(self.scan_mma_tiler[:2]), self.cfg.scan_acc_stages
            )
        )
        scan_acc_cols = utils.compute_tmem_cols_from_layout(scan_acc_fake.layout, Float16)
        assert scan_acc_cols <= 512, scan_acc_cols
        scan_cluster_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (scan_tiled_mma.thr_id.shape,)
        )
        scan_a_layout = sm100_utils.make_smem_layout_a(
            scan_tiled_mma, self.scan_mma_tiler, fp8, self.cfg.scan_ring_stages
        )
        scan_b_layout = sm100_utils.make_smem_layout_b(
            scan_tiled_mma, self.scan_mma_tiler, fp8, self.scan_item_slots
        )
        idx_fp8 = cute.recast_tensor(idx_kv, fp8)
        idx_block_stride = idx_kv.layout.stride[0]
        num_idx_blocks = idx_kv.shape[0]
        idx_keys = cute.make_tensor(
            idx_fp8.iterator,
            cute.make_layout(
                (self.cfg.page_size, self.index_dim, num_idx_blocks),
                stride=(self.index_dim, 1, idx_block_stride),
            ),
        )
        idx_scales = cute.recast_tensor(
            cute.make_tensor(
                idx_fp8.iterator + self.cfg.page_size * self.index_dim,
                cute.make_layout(
                    (self.cfg.page_size * 4, num_idx_blocks), stride=(1, idx_block_stride)
                ),
            ),
            Float32,
        )
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        g2s_pair = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        scan_a_tma_view = sm100_utils.make_smem_layout(
            OperandMajorMode.K, (self.scan_tile, self.index_dim), fp8, self.cfg.scan_ring_stages
        )
        scan_a_tma_view = cute.tiled_divide(scan_a_tma_view, (self.cfg.page_size, self.index_dim))
        scan_a_tma_view = cute.select(scan_a_tma_view, mode=[0, 1, 3])
        (tma_atom_ik, tma_tensor_ik) = cpasync.make_tiled_tma_atom(
            g2s_pair, idx_keys, scan_a_tma_view[0], (self.cfg.page_size, self.index_dim)
        )
        (tma_atom_is, tma_tensor_is) = cpasync.make_tiled_tma_atom(
            g2s, idx_scales, cute.make_layout((self.cfg.page_size,)), (self.cfg.page_size,)
        )
        scan_w_layout = cute.make_layout(
            (self.scan_n, self.scan_item_slots), stride=(1, self.scan_w_slot)
        )
        if cutlass.const_expr(self.cfg.inline_rescale):
            tma_atom_iq, tma_tensor_iq = None, idx_q
            tma_atom_iw, tma_tensor_iw = None, idx_w
        else:
            idx_q8 = cute.recast_tensor(idx_q, fp8)
            scan_b_op = sm100_utils.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mnk, scan_tiled_mma.thr_id
            )
            (tma_atom_iq, tma_tensor_iq) = cute.nvgpu.make_tiled_tma_atom_B(
                scan_b_op,
                idx_q8,
                cute.slice_(scan_b_layout, (None, None, None, 0)),
                self.scan_mma_tiler,
                scan_tiled_mma,
                scan_cluster_vmnk.shape,
            )
            (tma_atom_iw, tma_tensor_iw) = cpasync.make_tiled_tma_atom(
                g2s, idx_w, cute.select(scan_w_layout, mode=[0]), (self.scan_n,)
            )
        assert cute.cosize(scan_a_layout) == self.cfg.scan_ring_stages * self.scan_tile_bytes
        assert cute.cosize(scan_b_layout) == self.scan_item_slots * self.scan_q_bytes

        @cute.struct
        class ScanScratch:
            keys: cute.struct.Align[cute.struct.MemRange[fp8, cute.cosize(scan_a_layout)], 1024]
            queries: cute.struct.Align[cute.struct.MemRange[fp8, cute.cosize(scan_b_layout)], 1024]
            scales: cute.struct.Align[
                cute.struct.MemRange[Float32, self.scan_tile * self.scan_sc_stages], 128
            ]
            weights: cute.struct.Align[
                cute.struct.MemRange[Float16, self.scan_w_slot * self.scan_item_slots], 128
            ]
            head_scales: cute.struct.MemRange[
                Float32, self.scan_item_slots * self.scan_n if self.cfg.inline_rescale else 0
            ]
            weights_ready: cute.struct.MemRange[
                Int64, self.scan_item_slots if self.cfg.inline_rescale else 0
            ]
            scales_ready: cute.struct.MemRange[
                Int64, self.scan_item_slots if self.cfg.inline_rescale else 0
            ]
            ring_full: cute.struct.MemRange[Int64, self.cfg.scan_ring_stages]
            ring_empty: cute.struct.MemRange[Int64, self.cfg.scan_ring_stages]
            q_full: cute.struct.MemRange[Int64, self.scan_item_slots]
            q_empty: cute.struct.MemRange[Int64, self.scan_item_slots]
            w_full: cute.struct.MemRange[Int64, self.scan_item_slots]
            w_empty: cute.struct.MemRange[Int64, self.scan_item_slots]
            acc_full: cute.struct.MemRange[Int64, self.scan_ready_stages]
            acc_empty: cute.struct.MemRange[Int64, self.cfg.scan_acc_stages]
            sc_full: cute.struct.MemRange[Int64, self.scan_sc_stages]
            sc_empty: cute.struct.MemRange[Int64, self.scan_sc_stages]
            items: cute.struct.MemRange[Int32, self.item_words * self.scan_item_slots]
            hist: cute.struct.Align[cute.struct.MemRange[Int32, self.hist_words], 16]
            acc_cnt: cute.struct.MemRange[
                Int32, 0 if self.cfg.logical_q4 else self.cfg.scan_acc_stages
            ]
            tmem_dealloc_mbar_ptr: Int64
            tmem_holding_buf: Int32

        # The K ring stays live throughout scoring. Size a separate, whole-step
        # FP16 array after all aligned scratch, leaving 1 KiB for static shared memory.
        available = max(0, MAX_SMEM_BYTES - STATIC_SMEM_BYTES - ScanScratch.size_in_bytes())
        score_bytes = min(available, MAX_LOCAL_SCORE_BYTES) if self.cfg.local_scores else 0
        step_values = self.cfg.scan_qn * self.scan_tile
        local_score_cap = score_bytes // (2 * step_values)

        @cute.struct
        class ScanOnlySharedStorage:
            scratch: ScanScratch
            smem_scores: cute.struct.Align[
                cute.struct.MemRange[Float16, local_score_cap * step_values], 16
            ]

        smem_bytes = ScanOnlySharedStorage.size_in_bytes()
        total_bytes = smem_bytes + STATIC_SMEM_BYTES
        if cutlass.const_expr(total_bytes > MAX_SMEM_BYTES):
            raise ValueError(f"Scan requires {total_bytes} bytes of shared memory, exceeds 227 KiB")
        self.scan_only_kernel(
            scan_tiled_mma,
            tma_atom_ik,
            tma_tensor_ik,
            tma_atom_is,
            tma_tensor_is,
            tma_atom_iq,
            tma_tensor_iq,
            tma_atom_iw,
            tma_tensor_iw,
            scan_a_layout,
            scan_b_layout,
            scan_a_tma_view,
            scan_w_layout,
            idx_bt,
            mla_bt,
            mla_block_scale,
            mla_block_offset,
            request_lens if self.cfg.prepare_step else ctx_lens,
            ctx_lens if self.cfg.prepare_step else None,
            plan,
            lists,
            states,
            clear_states,
            scores,
            idx_kv.iterator.toint(),
            Int64(idx_block_stride),
            q_base,
            kv_base,
            rope_fq,
            rope_qpe,
            rope_qpe_st,
            rope_qpe_sh,
            rope_lat,
            rope_lat_st,
            rope_cs,
            rope_kvl,
            ScanOnlySharedStorage,
            local_score_cap,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.cfg.pdl,
        )

    @cute.kernel
    def scan_only_kernel(
        self,
        scan_tiled_mma: cute.TiledMma,
        tma_atom_ik: cute.CopyAtom,
        mIdxK: cute.Tensor,
        tma_atom_is: cute.CopyAtom,
        mIdxS: cute.Tensor,
        tma_atom_iq: Optional[cute.CopyAtom],
        mIdxQ: cute.Tensor,
        tma_atom_iw: Optional[cute.CopyAtom],
        mIdxW: cute.Tensor,
        scan_a_layout: cute.ComposedLayout,
        scan_b_layout: cute.ComposedLayout,
        scan_a_tma_view: cute.ComposedLayout,
        scan_w_layout: cute.Layout,
        mIdxBT: cute.Tensor,
        mMlaBT: cute.Tensor,
        mla_block_scale: Int32,
        mla_block_offset: Int32,
        mCtxLens: cute.Tensor,
        mRowLens: Optional[cute.Tensor],
        mScanPlan: Optional[cute.Tensor],
        mLists: cute.Tensor,
        mStates: cute.Tensor,
        mClearStates: Optional[cute.Tensor],
        mScores: cute.Tensor,
        idx_base: Int64,
        idx_block_bytes: Int64,
        q_base: Int64,
        kv_base: Int64,
        rope_fq: Int64,
        rope_qpe: Int64,
        rope_qpe_st: Int32,
        rope_qpe_sh: Int32,
        rope_lat: Int64,
        rope_lat_st: Int32,
        rope_cs: Int64,
        rope_kvl: Int64,
        SharedStorage: cutlass.Constexpr,
        local_score_cap: cutlass.Constexpr,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cluster = bidx // 2
        cta = bidx % 2
        clusters = cute.arch.grid_dim()[0] // 2
        smem = utils.SmemAllocator()
        shared = smem.allocate(SharedStorage)
        storage = shared.scratch
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.tmem_warp_id,
            is_two_cta=True,
            num_allocated_columns=cute.arch.get_max_tmem_alloc_cols("sm_100"),
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )
        if warp_idx == self.descriptor_warp_id:
            if cutlass.const_expr(not self.cfg.inline_rescale):
                cpasync.prefetch_descriptor(tma_atom_iq)
                cpasync.prefetch_descriptor(tma_atom_iw)
            cpasync.prefetch_descriptor(tma_atom_ik)
            cpasync.prefetch_descriptor(tma_atom_is)
        if warp_idx == self.scan_mma_warp_id:
            with cute.arch.elect_one():
                if cutlass.const_expr(self.cfg.inline_rescale):
                    for i in cutlass.range_constexpr(self.scan_item_slots):
                        cute.arch.mbarrier_init(storage.scales_ready.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(storage.weights_ready.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.cfg.scan_ring_stages):
                    cute.arch.mbarrier_init(storage.ring_full.data_ptr() + i, 2)
                    cute.arch.mbarrier_init(storage.ring_empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.scan_item_slots):
                    cute.arch.mbarrier_init(storage.q_full.data_ptr() + i, 2)
                    cute.arch.mbarrier_init(storage.q_empty.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.w_full.data_ptr() + i, 1)
                    # One arrival per scoring warp. The MMA releases Q separately.
                    cute.arch.mbarrier_init(
                        storage.w_empty.data_ptr() + i, 4 * self.cfg.scan_groups
                    )
                if cutlass.const_expr(self.cfg.logical_q4):
                    for i in cutlass.range_constexpr(self.scan_ready_stages):
                        cute.arch.mbarrier_init(storage.acc_full.data_ptr() + i, 1)
                    for i in cutlass.range_constexpr(self.cfg.scan_acc_stages):
                        cute.arch.mbarrier_init(storage.acc_empty.data_ptr() + i, 8)
                else:
                    for i in cutlass.range_constexpr(self.cfg.scan_acc_stages):
                        cute.arch.mbarrier_init(storage.acc_full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(storage.acc_empty.data_ptr() + i, 8)
                        if cutlass.const_expr(self.poll_turn):
                            st_shared_i32(
                                Int32((storage.acc_cnt.data_ptr() + i).toint()),
                                Int32(0),
                            )
                for i in cutlass.range_constexpr(self.scan_sc_stages):
                    cute.arch.mbarrier_init(storage.sc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.sc_empty.data_ptr() + i, 4)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mnk, is_relaxed=True)
        # Overlap plan and first-page reads with cluster barrier initialization.
        blk_reg, blk_reg2 = Int32(0), Int32(0)
        live_keys = Int32(0)
        if cutlass.const_expr(self.cfg.scan_plan_given):
            lane = cute.arch.lane_idx()
            # Issue the loader's independent reads before any lane consumes the header.
            loader = Int32(warp_idx == self.scan_load_warp_id)
            plan = mScanPlan.iterator + cluster * mScanPlan.layout.stride[0]
            ids = plan + PLAN_BLOCK_IDS + cta * PLAN_BLOCKS + lane
            blk_reg = ld_s32_if(ids.toint(), loader)
            blk_reg2 = blk_reg
            if cutlass.const_expr(self.item_blk_regs > 1):
                blk_reg2 = ld_s32_if((ids + 32).toint(), loader)
            if cutlass.const_expr(
                self.cfg.scan_evict_min_keys > 0 and self.cfg.scan_qn == self.cfg.rows_per_request
            ):
                live_keys = ld_s32_if((plan + PLAN_LIVE_KEYS).toint(), loader)
            row0, off0, p0, p1 = [mScanPlan[cluster, i] for i in range(4)]
            lens0 = mScanPlan[cluster, 4 + lane]
            if warp_idx == self.scan_load_warp_id:
                length = cute.arch.shuffle_sync(lens0, 0)
                steps = cutlass.min(
                    cutlass.min(p1 - p0, self.cfg.chunk_steps), self._n_steps(length) - off0
                )
                ppt = self.idx_pages_per_tile
                # Lane i refers to page i within this CTA's interleaved tiles.
                page = (2 * (off0 + lane // ppt) + cta) * ppt + lane % ppt
                if (
                    lane < self.SCAN_PLAN_PREFETCH_PAGES
                    and lane < steps * ppt
                    and page * self.cfg.page_size < length
                ):
                    bulk_prefetch_l2(
                        idx_base + Int64(blk_reg) * idx_block_bytes,
                        self.cfg.page_size * (self.index_dim + 4),
                    )
        else:
            row0, off0, p0, p1, lens0 = self._scan_range(mCtxLens, cluster, clusters)
        hist_base = Int32(storage.hist.data_ptr().toint())
        scan = SimpleNamespace(
            tiled_mma=scan_tiled_mma,
            tma_atom_ik=tma_atom_ik,
            mIdxK=mIdxK,
            tma_atom_is=tma_atom_is,
            mIdxS=mIdxS,
            tma_atom_iq=tma_atom_iq,
            mIdxQ=mIdxQ,
            tma_atom_iw=tma_atom_iw,
            mIdxW=mIdxW,
            a_tma_view=scan_a_tma_view,
            sIK=storage.keys.get_tensor(scan_a_layout.outer, swizzle=scan_a_layout.inner),
            sIQ=storage.queries.get_tensor(scan_b_layout.outer, swizzle=scan_b_layout.inner),
            sIS=storage.scales.get_tensor(cute.make_layout((self.scan_tile, self.scan_sc_stages))),
            sIW=storage.weights.get_tensor(scan_w_layout),
            head_scales=storage.head_scales.get_tensor(
                cute.make_layout((self.scan_n, self.scan_item_slots), stride=(1, self.scan_n))
            )
            if self.cfg.inline_rescale
            else None,
            scales_ready=storage.scales_ready.data_ptr(),
            weights_ready=storage.weights_ready.data_ptr(),
            sItem=storage.items.get_tensor(
                cute.make_layout((self.item_words, self.scan_item_slots))
            ),
            cluster=cluster,
            clusters=clusters,
            row0=row0,
            lens0=lens0,
            live_keys=live_keys,
            first_blocks=(blk_reg, blk_reg2),
            off0=off0,
            p0=p0,
            p1=p1,
            ring_full=storage.ring_full.data_ptr(),
            ring_empty=storage.ring_empty.data_ptr(),
            q_full=storage.q_full.data_ptr(),
            q_empty=storage.q_empty.data_ptr(),
            w_full=storage.w_full.data_ptr(),
            w_empty=storage.w_empty.data_ptr(),
            acc_full=storage.acc_full.data_ptr(),
            acc_empty=storage.acc_empty.data_ptr(),
            sc_full=storage.sc_full.data_ptr(),
            sc_empty=storage.sc_empty.data_ptr(),
            mIdxBT=mIdxBT,
            mMlaBT=mMlaBT,
            mla_bt_base=mMlaBT.iterator.toint(),
            mla_bt_stride=Int64(mMlaBT.layout.stride[0]),
            mla_block_scale=mla_block_scale,
            mla_block_offset=mla_block_offset,
            mCtxLens=mCtxLens,
            lists_base=mLists.iterator.toint(),
            states_base=mStates.iterator.toint(),
            batch=self._rows(mCtxLens),
            srows=self._rows(mCtxLens) // self.cfg.scan_qn,
            cta=cta,
            leader=Int32(0),
            pair_mask=cutlass.Int16(3),
            # The plan can change on graph replay, even at fixed tensor shapes.
            use_local=p1 - p0 <= local_score_cap if local_score_cap else cutlass.Boolean(False),
            local_base=Int32(shared.smem_scores.data_ptr().toint()),
            scores_base=mScores.iterator.toint(),
            scores_stride=Int64(mScores.shape[1]),
            samples_off=(Int64(mScores.shape[1]) - LOW_HIST_SCORES)
            * self.cfg.sample_stride
            // (self.cfg.sample_stride + 1)
            if self.sample_compact
            else None,
            sHist=storage.hist.get_tensor(cute.make_layout(self.hist_words)),
            hist_base=hist_base,
            acc_cnt=Int32(storage.acc_cnt.data_ptr().toint()),
            stash_base=Int32(storage.keys.data_ptr().toint()),
        )
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mnk)
        # row0 is past the last scan row only when the entire grid has zero steps.
        # An empty slice in a nonempty grid can still own another cluster's gate.
        scoring = row0 < scan.srows
        if scoring and warp_idx == self.tmem_warp_id:
            cute.arch.alloc_tmem(
                cute.arch.get_max_tmem_alloc_cols("sm_100"),
                storage.tmem_holding_buf,
                is_two_cta=True,
            )
        group = Int32(self.cfg.scan_groups)
        for g in cutlass.range_constexpr(self.cfg.scan_groups):
            if warp_idx // 4 == self.scan_group_warps[g]:
                group = Int32(g)
        # Only the allocator, MMA and scoring warps use TMEM. The loader can
        # start filling the initialized rings while the allocation completes.
        if scoring and (
            group < self.cfg.scan_groups
            or warp_idx == self.scan_mma_warp_id
            or warp_idx == self.tmem_warp_id
        ):
            tmem.wait_for_alloc()
        if cutlass.const_expr(self.cfg.fuse_rope):
            if warp_idx != self.scan_mma_warp_id and warp_idx != self.scan_load_warp_id:
                threads = self.ROPE_WARPS * self.threads_per_warp
                rope = SimpleNamespace(
                    fq=rope_fq,
                    qpe=rope_qpe,
                    qpe_st=rope_qpe_st,
                    qpe_sh=rope_qpe_sh,
                    lat=rope_lat,
                    lat_st=rope_lat_st,
                    cs=rope_cs,
                    kvl=rope_kvl,
                    q=q_base,
                    kv=kv_base,
                    tokens=self._rows(mCtxLens),
                    tok0=Int32(0),
                    base=bidx * threads,
                    stride=cute.arch.grid_dim()[0] * threads,
                )
                k = self._rope_thread(warp_idx, tidx)
                prep = self._rope_prep(scan, rope, k)
                if cutlass.const_expr(self.cfg.pdl):
                    cute.arch.griddepcontrol_wait()
                self._rope_work(scan, rope, k, prep)
            elif cutlass.const_expr(self.cfg.pdl):
                if warp_idx == self.scan_mma_warp_id:
                    cute.arch.griddepcontrol_wait()
        elif cutlass.const_expr(self.cfg.pdl):
            if warp_idx != self.scan_load_warp_id:
                cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.cfg.prepare_step):
            if warp_idx == self.descriptor_warp_id:
                self._publish_step(scan, mScanPlan, mRowLens)
        if cutlass.const_expr(self.cfg.has_clear_states):
            # Only these warps have already waited for the previous grid under PDL.
            if group < self.cfg.scan_groups:
                threads = 128 * self.cfg.scan_groups
                first = bidx * threads + group * 128 + tidx % 128
                for vec in cutlass.range(
                    first, scan.batch * (STATE_WORDS // 4), 2 * clusters * threads, unroll=1
                ):
                    _clear_state_vector((mClearStates.iterator + vec * 4).toint())
        if not scoring:
            if cutlass.const_expr(self.cfg.pdl):
                if warp_idx == self.scan_load_warp_id:
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
            self._emit_direct_rows(scan, bidx, tidx, self.threads_per_cta)
        else:
            if cutlass.const_expr(self.cfg.inline_rescale):
                if warp_idx < min(8, self.scan_n // 8) and scan.p0 < scan.p1:
                    self._rescale_row(
                        scan,
                        scan.row0,
                        Int32(0),
                        Int32(0),
                        min(256, self.scan_n * 4),
                        self.first_q_barrier_id,
                    )
            if cutlass.const_expr(not self.cfg.single_scan):
                if cutlass.const_expr(self.cfg.inline_rescale):
                    tail_warps = 4 if self.cfg.wide_tail else 2
                    if (
                        warp_idx >= self.descriptor_warp_id
                        and warp_idx < self.descriptor_warp_id + tail_warps
                    ):
                        self._rescale_tail(scan)
                if warp_idx == self.descriptor_warp_id or warp_idx == self.tmem_warp_id:
                    self._emit_direct_rows(scan, bidx, tidx % 64, 64)
            if warp_idx == self.scan_load_warp_id:
                self.scan_load(scan)
            if warp_idx == self.scan_mma_warp_id:
                self.scan_mma(scan, tmem.retrieve_ptr(Float16))
            if group < self.cfg.scan_groups:
                view = SimpleNamespace(
                    **vars(scan), tmem16=tmem.retrieve_ptr(Float16), local_tidx=tidx % 128
                )
                self.scan_score(view, group)
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if warp_idx == self.tmem_warp_id:
                ptr = tmem.retrieve_ptr(Float32)
                tmem.relinquish_alloc_permit()
                tmem.free(ptr)


def default_list_gates(longest: int, rows: int, rows_per_request: int, index_heads: int) -> bool:
    """Choose local gate selection for short rows or large batches except a single wide query."""
    return (longest <= LIST_GATES_MAX_LEN or rows >= 256) and not (
        rows == rows_per_request == 1 and index_heads >= 64
    )


def _option(key: str, default: int, allowed: tuple[int, ...] | None = None) -> int:
    mode = os.environ.get(key, "auto")
    value = default if mode == "auto" else int(mode)
    if allowed is not None and value not in allowed:
        raise ValueError(f"{key} must be auto or one of {allowed}, got {mode}")
    return value


def _choice(key: str, default: str, allowed: tuple[str, ...]) -> str:
    mode = os.environ.get(key, "auto")
    value = default if mode == "auto" else mode
    if value not in allowed:
        raise ValueError(f"{key} must be auto or one of {allowed}, got {mode}")
    return value


class FloodgateScanRunner:
    """Compile and cache sampled V2 scan kernels and graph-stable score buffers."""

    default_list_gates = staticmethod(default_list_gates)
    kernel_cache: dict[_ScanConfig, Callable[..., None]] = {}
    _max_clusters: int | None = None
    _consts: dict[tuple, torch.Tensor] = {}

    @classmethod
    def cta_pairs(cls) -> int:
        """Maximum number of resident two-CTA clusters."""
        if cls._max_clusters is None:
            cls._max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        return cls._max_clusters

    @staticmethod
    def scratch(t: int, k_cap: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Reusable ``(lists, states)`` for :meth:`run`: ``[T, k_cap]`` and ``[T, STATE_WORDS]``
        int32."""
        return (
            torch.empty(t, k_cap, dtype=torch.int32, device=device),
            torch.empty(t, STATE_WORDS, dtype=torch.int32, device=device),
        )

    @classmethod
    def _planned(
        cls,
        cache: dict,
        ctx_lens: torch.Tensor,
        t: int,
        scan_qn: int,
        clusters: int,
        idx_block_table: torch.Tensor,
        rows_per_request: int,
        page: int,
        prepare_step: bool = False,
        direct_limit: int = 2048,
    ) -> torch.Tensor:
        """Reuse the first selecting layer's device plan for this step."""
        key = (
            PLAN_WORDS,
            direct_limit,
            ctx_lens.data_ptr(),
            t,
            scan_qn,
            clusters,
            idx_block_table.data_ptr(),
            rows_per_request,
            page,
        )
        if key not in cache:
            if prepare_step:
                cache[key] = ctx_lens.new_empty((clusters, PLAN_WORDS))
            else:
                cache[key] = scan_plan(
                    ctx_lens[:t],
                    scan_qn,
                    clusters,
                    idx_block_table,
                    rows_per_request,
                    page,
                    direct_limit,
                )
        return cache[key]

    @classmethod
    def plan_scan(
        cls,
        cache: dict,
        ctx_lens: torch.Tensor,
        t: int,
        idx_block_table: torch.Tensor,
        page: int,
        rows_per_request: int = 1,
        scan_rows: int = 0,
        sample_stride: int = 8,
        max_clusters: int | None = None,
        topk: int = 2048,
        score_short_rows: bool = False,
    ) -> None:
        """Precompute the same scan slice and first-item pages used by run."""
        if sample_stride == 0:
            return
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        cls._planned(
            cache,
            ctx_lens,
            t,
            scan_qn,
            max_clusters or cls.cta_pairs(),
            idx_block_table,
            rows_per_request,
            page,
            direct_limit=0 if score_short_rows else topk,
        )

    @staticmethod
    def scan_query_rows(rows_per_request: int, scan_rows: int, sample_stride: int) -> int:
        """Return the number of consecutive causal queries sharing one scan."""
        if sample_stride == 0:
            return max(scan_rows, 1)
        if scan_rows == 0:
            scan_rows = 2 if rows_per_request % 2 == 0 else rows_per_request
        return scan_rows

    @staticmethod
    def default_dist_gates(longest: int) -> bool:
        """Enable distributed refinement for long rows when requested."""
        return (
            os.environ.get("TRTLLM_FLOODGATE_DIST_GATES", "0") == "1"
            and longest >= DIST_GATES_FROM_LEN
        )

    @classmethod
    def default_pair_rows(
        cls, h: int, rows_per_request: int, scan_rows: int, sample_stride: int, rows: int
    ) -> bool:
        """Prefer private lists below 16 rows to avoid reading both queries' KV union."""
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        mode = _choice("TRTLLM_FLOODGATE_PAIR_ROWS", "auto", ("auto", "0", "1"))
        return scan_qn in (2, 4) and h == 64 and (mode == "1" or (mode == "auto" and rows >= 16))

    @classmethod
    def scores_buffer(
        cls, t: int, max_len: int, device, sample_stride: int = 0, sample_block: int = 16
    ) -> torch.Tensor:
        """Return graph-stable FP16 scratch including compact samples and low-byte bins.

        Only sample positions are populated globally when a slice fits in shared memory.
        Set TRTLLM_FLOODGATE_LOCAL_SCORES=0 to inspect all scored positions.
        """
        if sample_block == 1 and sample_stride > 0:
            m = -(-max_len // (8 * sample_stride)) * 8 * sample_stride
            tail = m + m // sample_stride + LOW_HIST_SCORES
            assert samples_offset(tail, sample_stride) == m
            return cls._row_buffer("scores", t, (tail,), torch.float16, device)
        return cls._row_buffer("scores", t, (max_len + LOW_HIST_SCORES,), torch.float16, device)

    @classmethod
    def _row_buffer(cls, name: str, t: int, tail: tuple, dtype, device) -> torch.Tensor:
        """Cache power-of-two row capacities so warmed graphs reuse the same addresses."""
        rows = 1 << (t - 1).bit_length()
        key = (name, rows, tail, dtype, device)
        if key not in cls._consts:
            cls._consts[key] = torch.zeros((rows,) + tail, dtype=dtype, device=device)
        return cls._consts[key][:t]

    @classmethod
    def run(
        cls,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        mla_block_table: torch.Tensor,
        idx_q: torch.Tensor,
        idx_w: torch.Tensor,
        gates: torch.Tensor | None,
        idx_kv: torch.Tensor,
        idx_block_table: torch.Tensor,
        ctx_lens: torch.Tensor,
        out: torch.Tensor,
        softmax_scale: float,
        k_cap: int,
        output_scale: float = 1.0,
        lists: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
        *,
        scan_stages: int = 6,
        chunk_steps: int | None = None,
        scan_groups: int | None = None,
        sample_stride: int = 8,
        topk: int = 2048,
        max_clusters: int | None = None,
        mla_block_scale: int = 1,
        mla_block_offset: int = 0,
        rows_per_request: int = 1,
        scan_rows: int = 0,
        scan_plan_cache: dict | None = None,
        states_cleared: bool = False,
        inline_rescale: bool = False,
        score_short_rows: bool = False,
        clear_states: torch.Tensor | None = None,
        request_lens: torch.Tensor | None = None,
        sample_z: float = 0.0,
        pair_rows: bool | None = None,
        umma_ptx: bool | None = None,
        pdl: bool = False,
        rope: tuple | None = None,
        max_row_len: int | None = None,
        list_gates: bool | None = None,
        list_window: bool | None = None,
        scan_loader_ptx: bool | None = None,
        dist_gates: bool | None = None,
        smem_sample_hist: bool | None = None,
        scan_ring_extra: int | None = None,
        rope_latent: bool = True,
        rope_qkv: bool = True,
        sample_block: int = 16,
        scan_acc_stages: int | None = None,
        **_legacy,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Emit global pool row IDs in lists [T, k_cap] and counts in states[:, 0].

        The indexer uses FP8 queries [T, H, 128], weights [T, H], packed pages
        [blocks, page, 1, 132] and INT32 causal lengths [T]. Both INT32 block
        tables are indexed by request. With pair_rows the even row owns a
        double-capacity union with membership in bits 29 and 30.

        Groups whose longest causal length is at most topk bypass scoring.
        Their score scratch stays untouched and their histogram and gate stay zero.
        Set score_short_rows to inspect those rows' scores and histograms too.

        With inline_rescale, pass raw E4M3 queries and FP32, FP16 or BF16 weights.
        clear_states is a different contiguous INT32 [T, 288] buffer retired by
        the previous selection. The active states must still start at zero.
        On the first layer, request_lens [requests] supplies the last causal
        length per request. K1 fills ctx_lens [T] and the optional plan in place.

        Optional RoPE writes FP8 q [T, heads, 576] and kv_pool [pool_rows, 576].
        Attention-only arguments are accepted for caller compatibility.
        """
        sample_z = snap_gate_z(sample_z)
        t, h, d = q.shape
        rope_args = [0, 0, 0, 0, 0, 0, 0, 0]
        if rope is not None:
            assert q.is_contiguous()
            (fused_q, q_pe, latent, cos_sin, rope_kv_lens) = rope
            assert fused_q.shape == (t, h, d) and fused_q.is_contiguous()
            assert fused_q.dtype == q_pe.dtype == latent.dtype == torch.bfloat16
            assert q_pe.shape == (t, h, _ROPE) and q_pe.stride(2) == 1
            assert latent.shape[0] == t and latent.shape[1] == d and (latent.stride(1) == 1)
            assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous()
            assert rope_kv_lens.dtype == torch.int32 and rope_kv_lens.is_contiguous()
            assert rope_kv_lens.shape[0] * rows_per_request >= t
            rope_args = [
                fused_q.data_ptr(),
                q_pe.data_ptr(),
                q_pe.stride(0),
                q_pe.stride(1),
                latent.data_ptr(),
                latent.stride(0),
                cos_sin.data_ptr(),
                rope_kv_lens.data_ptr(),
            ]
            assert rope_latent or rope_qkv
        clusters = max_clusters or cls.cta_pairs()
        assert d == _LATENT + _ROPE and kv_pool.shape[1] == _LATENT + _ROPE
        assert h <= 128 and h % 16 == 0, "up to 128 heads (an MMA tile's rows), a multiple of 16"
        assert t % rows_per_request == 0
        assert mla_block_table.shape[0] * rows_per_request >= t
        assert idx_block_table.shape[0] * rows_per_request >= t
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        if pair_rows is None:
            pair_rows = cls.default_pair_rows(h, rows_per_request, scan_rows, sample_stride, t)
        if pair_rows:
            assert scan_qn in (2, 4) and h == 64, (
                "row pairs need two or four rows scanned together, of 64 heads"
            )
        longest = max_row_len
        if longest is None:
            longest = idx_block_table.shape[1] * idx_kv.shape[1]
        page = idx_kv.shape[1]
        idx_heads = idx_q.shape[1]
        scan_cols = scan_qn * idx_heads
        prepare_step = request_lens is not None
        if page not in (32, 64, 128) or sample_stride not in (4, 8) or sample_block not in (1, 16):
            raise ValueError("Expected 32/64/128-key pages and V2 sample stride 4/8, block 1/16")
        if (
            scan_qn <= 0
            or idx_heads <= 0
            or rows_per_request % scan_qn
            or idx_q.shape[2] != 128
            or idx_heads % 4
            or idx_heads & (idx_heads - 1)
            or scan_cols > 256
            or scan_cols % 16
        ):
            raise ValueError("Invalid indexer query grouping or MMA shape")
        slice_tiles = (t // scan_qn * ((longest + 255) // 256) + clusters - 1) // clusters
        # Only a single pass over K can stream without evicting later query groups' inputs.
        streaming = (
            scan_qn == rows_per_request
            and t // rows_per_request * longest >= SCAN_EVICT_FIRST_MIN_KEYS
        )
        streaming_q1 = (
            streaming
            and inline_rescale
            and rows_per_request == 1
            and idx_heads in (32, 64)
            and longest > topk
            and (longest <= LIST_GATES_MAX_LEN and slice_tiles <= 128 or t > 2 * clusters)
        )
        if list_gates is None:
            default = cls.default_list_gates(longest, t, rows_per_request, idx_heads)
            # With at most one gate per CTA, cyclic owners avoid recomputing
            # the same histogram refinement on every slice of a split row.
            if streaming_q1 and clusters < t <= 2 * clusters:
                default = False
            list_gates = bool(_option("TRTLLM_FLOODGATE_LIST_GATES", int(default), (0, 1)))
        if chunk_steps is None:
            chunk_steps = _option("TRTLLM_FLOODGATE_CHUNK_STEPS", 16)
        if not 1 <= chunk_steps <= PLAN_BLOCKS // (128 // page):
            raise ValueError(
                f"chunk_steps={chunk_steps} exceeds the 64-page item limit for page size {page}"
            )
        if scan_acc_stages is None:
            scan_acc_stages = _option("TRTLLM_FLOODGATE_SCAN_ACC_STAGES", 0)
        acc_stages = min(scan_acc_stages or 8, 8, 512 // scan_cols)
        if scan_groups is None:
            scan_groups = 2 if t == 1 and scan_qn == 1 else 3
        scan_groups = _option("TRTLLM_FLOODGATE_SCAN_GROUPS", scan_groups, (2, 3))
        if scan_loader_ptx is None:
            scan_loader_ptx = bool(_option("TRTLLM_FLOODGATE_SCAN_LOADER_PTX", 1, (0, 1)))
        if umma_ptx is None:
            umma_ptx = True
        mode = os.environ.get("TRTLLM_FLOODGATE_SCAN_EVICT_FIRST", "auto")
        if mode not in ("auto", "0", "1"):
            raise ValueError("TRTLLM_FLOODGATE_SCAN_EVICT_FIRST must be auto, 0 or 1")
        scan_evict_first = streaming if mode == "auto" else mode == "1"
        if dist_gates is None:
            dist_gates = cls.default_dist_gates(longest)
        if smem_sample_hist is None:
            smem_sample_hist = os.environ.get("TRTLLM_FLOODGATE_SMEM_SAMPLE_HIST", "0") == "1"
        smem_hist_samples = _option(
            "TRTLLM_FLOODGATE_SMEM_HIST_SAMPLES", SMEM_SAMPLE_HIST_FROM_SAMPLES
        )
        if smem_hist_samples < 0:
            raise ValueError("TRTLLM_FLOODGATE_SMEM_HIST_SAMPLES must be nonnegative")
        lane_adds = scan_qn >= 4 or t // scan_qn * sample_stride >= SAMPLE_LANE_ADDS_FROM
        if smem_sample_hist and 2 * scan_qn > 4 * scan_groups:
            raise ValueError("Shared histograms require two histogram arrays per query row")
        if list_window is None:
            list_window = slice_tiles > LIST_WINDOW_FROM_TILES

        unpaired_q4 = scan_qn == 4 and not pair_rows
        # Use group barriers on sparse scans that can reuse a physical slot.
        logical_q4 = (
            unpaired_q4
            and idx_heads == 64
            and scan_groups == 3
            and acc_stages == 2
            and longest > topk
            and slice_tiles > acc_stages
        )
        cached_q4 = logical_q4 and scan_plan_cache is not None and not prepare_step
        long_q4 = (
            cached_q4
            and not list_gates
            and streaming
            and longest > LIST_GATES_MAX_LEN
            and t <= 128
        )
        aggregate_scored = bool(_option("TRTLLM_FLOODGATE_AGGREGATE_SCORED", 1, (0, 1)))
        batch_q4 = (
            logical_q4
            and ((list_gates and t >= 256) or (long_q4 and inline_rescale))
            and sample_stride == 8
            and sample_block == 16
            and aggregate_scored
            and not smem_sample_hist
        )
        # A five-stage K ring gives three scoring groups eight scale slots.
        # Keep the deeper ring on 256/512-row batches that stream more steps per CTA.
        short_inline_q4 = (
            cached_q4
            and batch_q4
            and inline_rescale
            and t == 256
            and longest <= LIST_GATES_MAX_LEN
        )
        if (
            (short_inline_q4 or long_q4)
            and scan_stages == 6
            and scan_ring_extra is None
            and os.environ.get("TRTLLM_FLOODGATE_SCAN_RING_EXTRA", "auto") == "auto"
        ):
            scan_stages = 5
        scan_stages = _option("TRTLLM_FLOODGATE_SCAN_STAGES", scan_stages)
        if scan_stages <= 0 or scan_acc_stages < 0:
            raise ValueError("Expected positive K stages and nonnegative accumulator stage cap")
        ring_cap = 3 if scan_cols <= 64 else 2 if scan_cols <= 128 else 1
        if scan_ring_extra is None:
            # Deepen the K pipeline only when the local score slice still fits.
            extra = 0
            if streaming_q1 and t > 2 * clusters and scan_stages == 6:
                if t >= 256:
                    extra = 3
                elif not prepare_step:
                    extra = 2
            scan_ring_extra = _option("TRTLLM_FLOODGATE_SCAN_RING_EXTRA", extra)
        scan_ring_extra = max(0, min(scan_ring_extra, ring_cap))

        # Paired Q4 can stage score vectors and MLA pages together with cp.async
        # while the list warps wait for the sample histograms.
        stage_pairs = (
            pair_rows
            and scan_qn == 4
            and idx_heads == 32
            and t >= 256
            and topk < longest <= LIST_GATES_MAX_LEN
            and list_gates
        )
        gate_owner = _choice("TRTLLM_FLOODGATE_W3_GATE_OWNER", "locality", ("locality", "cyclic"))
        q4_prefix = _choice("TRTLLM_FLOODGATE_W3_Q4_PREFIX", "packed", ("packed", "serial"))
        # Coalescing needs a whole warp per tile. An explicit emitter takes priority.
        force_coalesce = os.environ.get("TRTLLM_FLOODGATE_LIST_COALESCE") == "1"
        q4_emit = _choice(
            "TRTLLM_FLOODGATE_W3_Q4_EMIT",
            "serial" if force_coalesce else "striped",
            ("striped", "serial"),
        )
        striped_q4 = unpaired_q4 and q4_emit == "striped"

        # Choose the reservation layout from static bounds. The CTA still checks
        # actual lengths, segment count and local storage capacity on every replay.
        short_limit = _V2Scan.SHORT_LIST_MAX_STEPS if t <= 4 else _V2Scan.SHORT_LIST_CAPACITY
        small_scan = (
            rows_per_request == 1
            and idx_heads in (32, 64)
            and sample_stride == 8
            and sample_block == 16
            and not list_gates
            and not dist_gates
            and t <= 32
            and slice_tiles <= short_limit
        )
        short_list_steps = short_limit if small_scan or t <= 4 else 0
        if os.environ.get("TRTLLM_FLOODGATE_SHORT_LIST", "auto") != "auto":
            short_list_steps = _V2Scan.SHORT_LIST_CAPACITY * _option(
                "TRTLLM_FLOODGATE_SHORT_LIST", 0, (0, 1)
            )

        # Explicit "default" retains the original fence on private slices.
        retire_default = "stock"
        if small_scan:
            retire_default = "early_publish"
        elif t == 1:
            retire_default = "early_publish" if idx_heads == 32 else "default"

        if inline_rescale:
            assert idx_q.dtype == torch.float8_e4m3fn and idx_q.shape == (t, idx_heads, 128)
            assert idx_q.device == idx_w.device == q.device
            assert idx_w.dtype in (torch.float16, torch.float32, torch.bfloat16)
            assert idx_w.shape == (t, idx_heads)
        if clear_states is not None:
            assert clear_states.dtype == torch.int32 and clear_states.device == q.device
            assert clear_states.shape == (t, STATE_WORDS) and clear_states.is_contiguous()
            assert clear_states.data_ptr() % 16 == 0
            if states is not None:
                assert abs(clear_states.data_ptr() - states.data_ptr()) >= clear_states.nbytes
        if request_lens is not None:
            assert request_lens.shape == (t // rows_per_request,)
            assert request_lens.dtype == ctx_lens.dtype == torch.int32
            assert request_lens.is_contiguous() and ctx_lens.is_contiguous()
            assert ctx_lens.shape == (t,)
            assert rows_per_request > 1 or ctx_lens.data_ptr() == request_lens.data_ptr()

        def leading_dim(tensor: torch.Tensor) -> int | None:
            return next((i for i in reversed(range(tensor.ndim)) if tensor.stride(i) == 1), None)

        config = _ScanConfig(
            max_active_clusters=clusters,
            k_cap=k_cap,
            page_size=page,
            index_heads=idx_heads,
            num_heads=h,
            rows_per_request=rows_per_request,
            scan_qn=scan_qn,
            pair_rows=pair_rows,
            inline_rescale=inline_rescale,
            has_clear_states=clear_states is not None,
            weight_dtype=idx_w.dtype if inline_rescale else torch.float16,
            vector_q=inline_rescale
            and idx_q.stride(2) == 1
            and (idx_q.data_ptr() | idx_q.stride(0) | idx_q.stride(1)) % 16 == 0,
            q_lead=leading_dim(idx_q) if inline_rescale else 1,
            w_lead=leading_dim(idx_w) if inline_rescale else 0,
            sample_stride=sample_stride,
            sample_block=sample_block,
            sample_z=sample_z,
            topk=topk,
            direct_limit=0 if score_short_rows else topk,
            single_scan=t == scan_qn,
            wide_tail=inline_rescale and logical_q4 and t >= 256,
            scan_ring_stages=scan_stages + scan_ring_extra,
            scan_acc_stages=acc_stages,
            chunk_steps=chunk_steps,
            scan_groups=scan_groups,
            scan_loader_ptx=scan_loader_ptx,
            local_scores=bool(
                _option("TRTLLM_FLOODGATE_LOCAL_SCORES", int(not stage_pairs), (0, 1))
            ),
            warp_gate=bool(_option("TRTLLM_FLOODGATE_WARP_GATE", 1, (0, 1))),
            aggregate_scored=aggregate_scored,
            batch_q4=batch_q4,
            pipeline_q4=bool(_option("TRTLLM_FLOODGATE_PIPELINE_Q4", 1, (0, 1)))
            and scan_qn == 4
            and scan_cols == 256,
            logical_q4=logical_q4,
            stagger_q4=cached_q4 and (list_gates if batch_q4 else streaming),
            locality_gates=unpaired_q4
            and not list_gates
            and 0 < t <= 2 * clusters
            and gate_owner == "locality",
            packed_q4=unpaired_q4 and q4_prefix == "packed",
            striped_q4=striped_q4,
            list_coalesce=bool(
                _option(
                    "TRTLLM_FLOODGATE_LIST_COALESCE",
                    int(
                        longest <= LIST_COALESCE_MAX_LEN
                        or (t >= 256 and rows_per_request == 4 and not pair_rows)
                    ),
                    (0, 1),
                )
            )
            and not striped_q4,
            umma_ptx=umma_ptx,
            scan_evict_first=scan_evict_first,
            scan_evict_min_keys=SCAN_EVICT_FIRST_MIN_KEYS if mode == "auto" and streaming else 0,
            prepare_step=prepare_step,
            cache_plan=scan_plan_cache is not None,
            scan_plan_given=scan_plan_cache is not None and not prepare_step,
            scan_plan_regs=not prepare_step
            and scan_plan_cache is None
            and t // scan_qn >= _V2Scan.SCAN_PLAN_REGS_FROM,
            sample_lane_adds=bool(
                _option("TRTLLM_FLOODGATE_SAMPLE_LANE_ADDS", int(lane_adds), (0, 1))
            ),
            smem_hist_samples=smem_hist_samples,
            short_list_steps=short_list_steps,
            owner_gate=bool(_option("TRTLLM_FLOODGATE_W3_OWNER_GATE", 1, (0, 1))) and t == 1,
            list_ns=_option("TRTLLM_FLOODGATE_W3_LIST_NS", 64, (0, 32, 64)),
            retire=_choice(
                "TRTLLM_FLOODGATE_W3_RETIRE",
                retire_default,
                ("default", "private_late", "early_publish", "stock"),
            ),
            smem_sample_hist=smem_sample_hist,
            list_gates=list_gates,
            dist_gates=dist_gates and not list_gates and scan_qn == 1,
            list_window=list_window,
            wide_list=t >= 128 and list_window and not pair_rows,
            pdl=pdl,
            fuse_rope=rope is not None,
            rope_latent=rope is not None and rope_latent,
            rope_qkv=rope is not None and rope_qkv,
        )
        plan = None
        if scan_plan_cache is not None:
            plan = cls._planned(
                scan_plan_cache,
                ctx_lens,
                t,
                scan_qn,
                clusters,
                idx_block_table,
                rows_per_request,
                page,
                prepare_step,
                config.direct_limit,
            )
        if (
            lists is None
            or states is None
            or lists.shape != (t, k_cap)
            or states.shape != (t, STATE_WORDS)
        ):
            lists, states = cls.scratch(t, k_cap, q.device)
            states_cleared = False
        if not states_cleared:
            states.zero_()
        scores = cls.scores_buffer(
            t, idx_block_table.shape[1] * page, q.device, sample_stride, sample_block
        )
        if inline_rescale:
            idx_q3, idx_w2 = idx_q.view(torch.uint8), idx_w
        else:
            idx_q3 = (
                idx_q.view(torch.uint8)
                .reshape(t // scan_qn, scan_qn * idx_heads, idx_q.shape[2])
                .permute(1, 2, 0)
            )
            idx_w2 = idx_w.reshape(t, idx_heads)
            if idx_w2.dtype != torch.float16:
                idx_w2 = idx_w2.to(torch.float16)
            idx_w2 = idx_w2.reshape(t // scan_qn, scan_qn * idx_heads).t()
        idx_kv2 = idx_kv.reshape(idx_kv.shape[0], -1)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if config not in cls.kernel_cache:

            def dyn(x: torch.Tensor, lead: int | None, align: int = 16) -> cute.Tensor:
                return cute.runtime.from_dlpack(x, assumed_align=align).mark_layout_dynamic(
                    leading_dim=lead
                )

            args = [
                dyn(idx_kv2, 1),
                dyn(idx_q3, config.q_lead, 16 if config.vector_q or not inline_rescale else 1),
                dyn(idx_w2, config.w_lead, idx_w.element_size() if inline_rescale else 16),
                dyn(idx_block_table, 1, 4),
                dyn(mla_block_table, 1, 4),
                dyn(ctx_lens, 0, 4),
                dyn(request_lens, 0, 4) if prepare_step else None,
                dyn(plan, 1, 4) if plan is not None else None,
                dyn(lists, 1),
                dyn(states, 1),
                dyn(clear_states, 1) if clear_states is not None else None,
                dyn(scores, 1),
                Int32(mla_block_scale),
                Int32(mla_block_offset),
                Int64(q.data_ptr()),
                Int64(kv_pool.data_ptr()),
                *((Int32 if i in (2, 3, 5) else Int64)(x) for i, x in enumerate(rope_args)),
                stream,
            ]
            cls.kernel_cache[config] = cute.compile(_V2Scan(config), *args, options="--opt-level 2")
        cls.kernel_cache[config](
            idx_kv2,
            idx_q3,
            idx_w2,
            idx_block_table,
            mla_block_table,
            ctx_lens,
            request_lens,
            plan,
            lists,
            states,
            clear_states,
            scores,
            mla_block_scale,
            mla_block_offset,
            q.data_ptr(),
            kv_pool.data_ptr(),
            *rope_args,
            stream,
        )
        return lists, states
