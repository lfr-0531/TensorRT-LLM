# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Variable-length FP8 sparse MLA decode for Blackwell.

Each CTA pair gathers a row's selected KV pool indices in 128-key tiles.
The last tile is masked by the device count. Paired rows share a list and
carry one membership bit per query in each entry. Small batches split rows
across CTA pairs, while stream-K distributes tile ranges across the grid.
"""

import functools
import math
import os
from collections.abc import Callable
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
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import dsl_user_op, if_generate
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..mla.mla_helpers import (
    LOG2_E,
    MLAStaticTileSchedulerParams,
    WorkTileInfo,
    create_mla_static_tile_scheduler,
)
from .cp_async import bulk_prefetch_l2, cp_async_16_zfill, st_global_v8_b32
from .umma_issue import umma_2cta_f8
from .varlen_base_fp8 import FloodgateSparseMlaDecodeFP8

__all__ = ["VarlenSparseMlaDecodeRunner"]

_LATENT, _ROPE = 512, 64
STATE_WORDS = 288
SC_HELPERS_MIN_IDLE = 16
SC_HELPERS_MAX_TASKS_PER_CTA = 12
SC_HELPER_GROUP = 8
PAIR_MAX_SPLITS = 8


def _asm(result, operands, text, constraints, loc, ip):
    return llvm.inline_asm(
        result,
        [x.ir_value(loc=loc, ip=ip) for x in operands],
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(op, args, constraints, loc, ip) -> Int32:
    return Int32(_asm(Int32.mlir_type, args, op, "=r," + constraints, loc, ip))


def _vector_load(dtype, size, args, op, constraints, loc, ip) -> list:
    ty = llvm.StructType.get_literal([dtype.mlir_type] * size)
    result = _asm(ty, args, op, constraints, loc, ip)
    return [
        dtype(llvm.extractvalue(dtype.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(size)
    ]


@dsl_user_op
def ldg_cg(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.global.cg.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_acquire_gpu(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.acquire.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_relaxed_gpu(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.relaxed.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def st_relaxed_gpu(addr, val, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr), Int32(val)], "st.relaxed.gpu.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_global_i32(addr, val, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr), Int32(val)], "st.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def red_add_release_global(addr, val, *, loc=None, ip=None) -> None:
    _asm(
        None, [Int64(addr), Int32(val)], "red.release.gpu.global.add.s32 [$0], $1;", "l,r", loc, ip
    )


@dsl_user_op
def _increment(addr, order: str, *, loc=None, ip=None) -> Int32:
    op = f"atom.{order}.gpu.global.add.s32 $0, [$1], $2;"
    return _i32(op, [Int64(addr), Int32(1)], "l,r", loc, ip)


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def nanosleep(ns, *, loc=None, ip=None) -> None:
    _asm(None, [Int32(ns)], "nanosleep.u32 $0;", "r", loc, ip)


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    return _i32("cvt.rn.bf16x2.f32 $0, $1, $2;", [Float32(hi), Float32(lo)], "f,f", loc, ip)


@dsl_user_op
def pack_f16x2_rn(lo, hi, *, loc=None, ip=None) -> Int32:
    return _i32("cvt.rn.f16x2.f32 $0, $1, $2;", [Float32(hi), Float32(lo)], "f,f", loc, ip)


@dsl_user_op
def bf16_lo(word, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(Float32.mlir_type, [Int32(word)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip))


@dsl_user_op
def bf16_hi(word, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(Float32.mlir_type, [Int32(word)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip)
    )


@dsl_user_op
def st_global_f32(addr, val, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr), Float32(val)], "st.global.f32 [$0], $1;", "l,f", loc, ip)


@dsl_user_op
def ldg_cg_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(Float32.mlir_type, [Int64(addr)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc, ip)
    )


@dsl_user_op
def ldg_cg_f32_if(addr, pred, *, loc=None, ip=None) -> Float32:
    op = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.f32 $0, [$1]; }"
    return Float32(_asm(Float32.mlir_type, [Int64(addr), Int32(pred)], op, "=f,l,r", loc, ip))


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None) -> list[Int32]:
    op = "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];"
    return _vector_load(Int32, 4, [Int32(addr)], op, "=r," * 4 + "r", loc, ip)


@dsl_user_op
def ldg_v8_no_alloc(addr, *, loc=None, ip=None) -> list[Int32]:
    op = "ld.global.L1::no_allocate.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];"
    return _vector_load(Int32, 8, [Int64(addr)], op, "=r," * 8 + "l", loc, ip)


@dsl_user_op
def ldg_cg_v4_if(addr, pred, *, loc=None, ip=None) -> list[Int32]:
    op = (
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4]; }"
    )
    return _vector_load(Int32, 4, [Int64(addr), Int32(pred)], op, "=r," * 4 + "l,r", loc, ip)


@dsl_user_op
def st_global_v8_b32_if(addr, words, pred, *, loc=None, ip=None) -> None:
    op = (
        "{ .reg .pred p; setp.ne.b32 p, $9, 0; "
        "@p st.global.L1::no_allocate.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8}; }"
    )
    _asm(None, [Int64(addr), *[Int32(w) for w in words], Int32(pred)], op, "l" + ",r" * 9, loc, ip)


@dsl_user_op
def tmem_ld_x16(addr, *, loc=None, ip=None) -> list[Float32]:
    regs = ", ".join(f"${i}" for i in range(16))
    op = "tcgen05.ld.sync.aligned.32x32b.x16.b32 {" + regs + "}, [$16];"
    return _vector_load(Float32, 16, [Int32(addr)], op, "=f," * 16 + "r", loc, ip)


@dsl_user_op
def tmem_wait_ld(*, loc=None, ip=None) -> None:
    _asm(None, [], "tcgen05.wait::ld.sync.aligned;", "", loc, ip)


class StreamKScheduler:
    """Walk one cluster's contiguous share of planned tiles, one row at a time."""

    def __init__(self, kernel, lens, row, off, p, rem, states=None):
        self.kernel, self.lens, self.states = kernel, lens, states
        self.row, self.off, self.p, self.rem = row, off, p, rem

    def __extract_mlir_values__(self):
        return [x.ir_value() for x in (self.row, self.off, self.p, self.rem)]

    def __new_from_mlir_values__(self, values):
        return StreamKScheduler(self.kernel, self.lens, *map(Int32, values), states=self.states)

    def take(self):
        """Planned tiles of the current unit."""
        return cutlass.min(self.p - self.off, self.rem)

    def get_current_work(self) -> WorkTileInfo:
        cta = cute.arch.block_idx()[0] % 2
        return WorkTileInfo((cta, Int32(0), self.row, Int32(0)), self.rem > 0)

    def advance_to_next_work(self):
        u = cute.arch.make_warp_uniform
        take = self.take()
        end = self.off + take
        step = end // self.p
        self.rem = u(self.rem - take)
        self.row = u(self.row + step)
        self.off = u(end - step * self.p)
        nxt_row = cutlass.min(self.row, self.lens.shape[0] - 1)
        if cutlass.const_expr(self.states is None):
            nxt = self.kernel._plan_tiles(self.lens[nxt_row])
        else:
            nxt = self.kernel._kept_tiles(self.states, nxt_row)
        self.p = u(self.p + step * (u(nxt) - self.p))


class KvRingState(pipeline.PipelineState):
    """Advance the RoPE ring index and parity with the K pipeline, avoiding division."""

    def __init__(self, stages, count, index, phase, rope_stages, rope_index, rope_turn):
        super().__init__(stages, count, index, phase)
        self._rope_stages = rope_stages
        self.rope_index, self.rope_turn = rope_index, rope_turn

    def advance(self, *, loc=None, ip=None):
        super().advance(loc=loc, ip=ip)
        nxt = self.rope_index + 1
        (self.rope_index, self.rope_turn) = if_generate(
            nxt == self._rope_stages,
            lambda i, t: (Int32(0), t ^ 1),
            lambda i, t: (i, t),
            [nxt, self.rope_turn],
            [Int32, Int32],
        )

    def __get_mlir_types__(self):
        return super().__get_mlir_types__() + [self.rope_index.type, self.rope_turn.type]

    def __extract_mlir_values__(self):
        return super().__extract_mlir_values__() + [
            self.rope_index.ir_value(),
            self.rope_turn.ir_value(),
        ]

    def __new_from_mlir_values__(self, values):
        count, index, phase, rope_index, rope_turn = map(Int32, values)
        return KvRingState(
            self.stages, count, index, phase, self._rope_stages, rope_index, rope_turn
        )


class FloodgateFusedDecodeFP8(FloodgateSparseMlaDecodeFP8):
    """Two-CTA sparse attention over precomputed lists of global KV pool rows."""

    PAIR_BIT_0 = 29
    PAIR_ROW_MASK = (1 << 29) - 1
    SC_ARRIVED_WORD = 9
    SC_GEN_WORD = 11
    SC_HELPER_WORD = 18
    SC_HELPER_ALT_WORD = 13
    SC_MAX_SPLITS = 12
    SK_SNAP = 4
    Q_PREFETCH_TILES = 6
    SK_SHARE_WORDS = 16
    SK_TABLE_LANE_ROWS = 16

    def __init__(
        self, max_active_clusters: int, k_cap: int, num_heads: int, topk: int,
        reg_nums: tuple, rescale_threshold: float, p_exp_offset: float,
        pair_rows: bool, pair_mask_fold: bool,
        stream_k: bool, sk_kept: bool, sk_share_regs: bool,
        kv_inplace: bool, kv_stages: int, umma_ptx: bool, rope_carry: bool, k_v_first: bool,
        one_softmax: bool, q_by_k_loader: bool, q_first: bool, pdl: bool, attend_q_early: bool,
        split_combine: bool, split_combine_tmem: bool, sc_lean: bool, sc_defer: bool,
        sc_helpers: bool, sc_helper_group: int, sc_compact: bool,
    ) -> None:  # fmt: skip
        assert kv_stages in (4, 5)
        super().__init__(
            Float32, Float32, (128, 128), (128, 256), max_active_clusters,
            page_size=64, skip_correction_threshold=rescale_threshold,
            is_persistent=True, is_var_seq=True, is_var_split_kv=False,
            num_heads=num_heads, seq_len_q=1, reducer_max_splits=32,
            load_k_stage=kv_stages if kv_inplace else 3,
            load_v_stage=kv_stages if kv_inplace else 2,
            reg_nums=reg_nums, umma_ptx=umma_ptx, p_exp_offset=p_exp_offset,
        )  # fmt: skip
        assert k_cap % self.mma_qk_tiler[1] == 0, "k_cap must be a multiple of 128"
        self.one_softmax = one_softmax
        self.pdl = pdl
        assert (self.mma_qk_warp_id, self.load_tma_k_warp_id) == (8, 9)
        assert self.threads_per_cta == 16 * 32
        self.group_threads = self.num_compute_warps * self.threads_per_warp
        self.cta_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        self.thread_cols = self.mma_pv_tiler[1] // self.warps_in_n
        self.list_mask = True
        self.k_cap, self.half_tile = k_cap, self.mma_qk_tiler[1] // 2
        self.pair_rows = self.pair_mask = pair_rows
        self.attn_mult = 2 if pair_rows else 1
        self.list_cap = k_cap * self.attn_mult
        self.pair_mask_fold = pair_mask_fold
        self.kv_inplace = kv_inplace
        self.k_ring_stages, self.v_ring_stages = 3, 2
        self.kv_rope_ring = kv_inplace and kv_stages == 5
        self.k_v_first, self.rope_carry = k_v_first, rope_carry
        self.topk = topk
        self.stream_k, self.sk_kept, self.sk_share_regs = stream_k, sk_kept, sk_share_regs
        self.reducer_after_primary = True
        tile = self.mma_qk_tiler[1]
        self.sk_min_share = self.sk_plan_max(topk, pair_rows, self.list_cap // tile)
        self.q_by_k_loader, self.q_first = q_by_k_loader, q_first
        self.attend_q_early = attend_q_early

        self.launch_reg_num = 65536 // self.threads_per_cta // 8 * 8
        self.qk_warp_reg_num = self.other_reg_num if self.q_by_k_loader else 64
        compute_regs = 8 * self.softmax_reg_num + 4 * self.correction_reg_num
        assert compute_regs + 3 * self.other_reg_num + self.qk_warp_reg_num <= 2048

        self.split_combine, self.split_combine_tmem = split_combine, split_combine_tmem
        self.sc_lean, self.sc_defer, self.sc_compact = sc_lean, sc_defer, sc_compact
        self.sc_slot_heads = 64 if sc_defer and pair_rows else 128
        self.sc_helpers, self.sc_helper_group = sc_helpers, sc_helper_group

    @cute.jit
    def _state_addr(self, states_base: Int64, row) -> Int64:
        return states_base + Int64(row) * (STATE_WORDS * 4)

    @cute.jit
    def _list_addr(self, lists_base: Int64, row) -> Int64:
        return lists_base + Int64(row) * (self.k_cap * 4)

    def _kv_pipeline(
        self, ptr, layout, stages: int, *, is_v: bool = False
    ) -> pipeline.PipelineAsyncUmma:
        """The in-place path reuses a K stage for V after QK consumes its keys.

        With separate rings both V loaders also release the K stage after
        copying its data. One V stage receives four 8 KiB blocks.
        """
        bulk = is_v and not self.kv_inplace
        producer = (
            pipeline.PipelineOp.TmaLoad if bulk else pipeline.PipelineOp.AsyncLoad,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 if bulk else self.threads_per_warp),
        )
        consumer = (
            pipeline.PipelineOp.TCGen05Mma,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 if self.kv_inplace or is_v else 3),
        )
        full = (
            pipeline.MbarrierArray(ptr, stages, producer, tx_count=self.half_tile * self.latent_dim)
            if bulk
            else pipeline.MbarrierArray(ptr, stages, producer)
        )
        return pipeline.PipelineAsyncUmma(
            full,
            pipeline.MbarrierArray(ptr + stages, stages, consumer),
            stages,
            None,
            pipeline.PipelineAsyncUmma._compute_peer_cta_mask(layout),
            tcgen05.CtaGroup.TWO,
        )

    @cute.jit
    def copy_peer_v(self, kv_base: Int64, stage_lat: Int32, rows: tuple, cta: Int32):
        """Fill the K blocks freed by QK with this CTA's V columns for the peer's keys."""
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        unit = lane % 8
        sub = lane // 8
        for half in cutlass.range_constexpr(keys // 32):
            for g in cutlass.range_constexpr(8):
                (r, nbytes) = self._row_or_zero_fill(
                    cute.arch.shuffle_sync(rows[half], 4 * g + sub)
                )
                kk = 32 * half + 4 * g + sub
                src = kv_base + Int64(r) * row_bytes + (cta * lat_cols + unit * 16)
                dst = stage_lat + (1 - cta) * blk_bytes + kk * lat_cols + (unit ^ kk % 8) * 16
                for j in cutlass.range_constexpr(2):
                    cp_async_16_zfill(dst + 2 * j * blk_bytes, src + 2 * j * lat_cols, nbytes)

    @cute.jit
    def gather_peer_v(self, p, rows, split_kv, cache_seqs, tile_sched, work_tile, v_state):
        """Read list entries two tiles ahead and wait for QK before overwriting K."""
        load_v_pipeline = p.load_v_pipeline
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = Int32(cute.arch.block_idx_in_cluster() % 2)
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        seq = Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count = self._tile_range(
                rows, blk_coord, tile_sched, split_kv, cache_seqs
            )
            row = blk_coord[2] * self.attn_mult
            total = self._row_total(rows, blk_coord[2])
            list_addr = self._list_addr(p.lists_base, row)
            pos = k_index * tile_n + (1 - cta) * self.half_tile + lane
            r0 = self._list_entry(list_addr, pos, total)
            r1 = self._list_entry(list_addr, pos + 32, total)
            pos = pos + tile_n
            n0 = self._list_entry(list_addr, pos, total)
            n1 = self._list_entry(list_addr, pos + 32, total)
            t = Int32(0)
            while t < k_tile_count:
                pos = pos + tile_n
                m0, m1 = Int32(-1), Int32(-1)
                if t + 2 < k_tile_count:
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                stage = v_state.index
                cute.arch.mbarrier_wait(qk_done0 + stage, seq // self.load_k_stage % 2)
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(
                    p.kv_base, stage_lat, (self._pool_row(r0), self._pool_row(r1)), cta
                )
                load_v_pipeline.producer_commit(v_state)
                v_state.advance()
                seq = seq + 1
                t = t + 1
                r0, r1, n0, n1 = n0, n1, m0, m1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    @cute.jit
    def _prefetch_q(self, kv: SimpleNamespace, next_row: Int32):
        """Prefetch the next query for this CTA into L2."""
        cta_rows = self.mma_qk_tiler[0] // 2
        head0 = kv.cta * cta_rows
        heads = cutlass.min(self.num_heads - head0, cta_rows)
        if next_row >= 0 and heads > 0 and (cute.arch.lane_idx() == 0):
            row_bytes = self.latent_dim + self.rope_dim
            bulk_prefetch_l2(
                kv.q_base + (Int64(next_row) * self.num_heads + head0) * row_bytes,
                heads * row_bytes,
            )

    @cute.jit
    def _pool_row(self, e: Int32) -> Int32:
        """Strip pair membership bits at the point of use, preserving the -1 padding value."""
        if cutlass.const_expr(self.pair_rows):
            neg = Int32(0) - (e >> 31 & Int32(1))
            e = e & (Int32(self.PAIR_ROW_MASK) | neg)
        return e

    @cute.jit
    def _list_entry(self, list_addr: Int64, p: Int32, total: Int32) -> Int32:
        """Return -1 for padding so the loader zero fills the destination."""
        e = Int32(-1)
        if p < total:
            e = ldg_cg(list_addr + Int64(p) * 4)
        return e

    @cute.jit
    def _list_entry_any(self, list_addr: Int64, p: Int32) -> Int32:
        """Clamp speculative reads to the allocated list, then mask them before use."""
        return ldg_cg(list_addr + Int64(cutlass.min(p, self.list_cap - 1)) * 4)

    @cute.jit
    def _mask_entry(self, e: Int32, p: Int32, total: Int32):
        """Entry ``e`` of key ``p``, or -1 (a zero-filled padding row) past the ``total`` keys."""
        if p >= total:
            e = Int32(-1)
        return e

    @cute.jit
    def _issue_unit_q(self, coord: cute.Coord, q: SimpleNamespace, state: pipeline.PipelineState):
        """Issue both halves of Q once QK has released the previous stage."""
        thread = q.tiled_mma_qk.get_slice(coord[0] % cute.size(q.tiled_mma_qk.thr_id))

        def partition(atom, tensor, smem, tiler):
            tile = cute.flat_divide(tensor, cute.select(tiler, mode=[0, 2]))
            src = cute.group_modes(thread.partition_A(tile), 0, 3)
            dst = cute.group_modes(smem, 0, 3)
            target, source = cpasync.tma_partition(atom, 0, cute.make_layout(1), dst, src)
            return atom, source[None, coord[1], None, coord[2]], target

        latent = partition(q.tma_atom_q_latent, q.mQL, q.sQ, self.mma_qk_tiler)
        rope = partition(q.tma_atom_q_rope, q.mQR, q.sQ_rope, self.mma_qk_rope_tiler)
        barrier = q.load_q_pipeline.producer_get_barrier(state)
        q.load_q_pipeline.producer_acquire(state)
        self.issue_q_tma_load(*latent, *rope, barrier)

    def _k_stage_latent(self, sKC_addr, sVC_addr, stage):
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        if cutlass.const_expr(self.k_v_first):
            stage = stage - 1 + self.load_k_stage * Int32(stage == 0)
        lat = sKC_addr + stage * lat_bytes
        if cutlass.const_expr(self.kv_inplace):
            past = Int32(stage >= self.k_ring_stages)
            lat = lat + past * (sVC_addr - sKC_addr - self.k_ring_stages * lat_bytes)
        return lat

    def _k_stage_rope(self, sKR_addr, sVC_addr, stage, count):
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        rope_bytes = self.mma_qk_tiler[1] // 2 * self.rope_dim
        rope = sKR_addr + stage * rope_bytes
        if cutlass.const_expr(self.rope_carry):
            rope = sKR_addr + count * rope_bytes
        elif cutlass.const_expr(self.kv_rope_ring):
            rope = sKR_addr + count % self.k_ring_stages * rope_bytes
        elif cutlass.const_expr(self.kv_inplace):
            last = Int32(stage == self.k_ring_stages)
            rope = rope + last * (sVC_addr + lat_bytes - sKR_addr - self.k_ring_stages * rope_bytes)
        return rope

    def _k_ring_state(self, user: pipeline.PipelineUserType):
        """Track the independent RoPE ring when its position is carried in registers."""
        state = pipeline.make_pipeline_state(user, self.load_k_stage)
        if self.rope_carry:
            args = state.stages, state.count, state.index, state.phase
            return KvRingState(*args, self.k_ring_stages, Int32(0), Int32(0))
        return state

    def _mma_qk_ptx(self, qk_params: SimpleNamespace, tStS: cute.Tensor, kc_stage, k_count=None):
        """Address the K operands in the shared K, V and RoPE rings."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_qk_ptx(qk_params, tStS, kc_stage)
        u = cute.arch.make_warp_uniform
        kc_stage = u(kc_stage)
        latent = [
            (0, qs * 0x200 + kb * 2, 2, qs * (8 * self.half_tile) + kb * 2)
            for qs in range(self.iterations_qk_latent)
            for kb in range(4)
        ]
        rope = [(1, kb * 2, 3, kb * 2) for kb in range(self.rope_dim // 32)]
        d_tmem = u(tStS.iterator.toint())
        sVC_addr = u(qk_params.sVC_addr)
        k_lat = self._k_stage_latent(u(qk_params.sKC.iterator.toint()), sVC_addr, kc_stage)
        k_rope = self._k_stage_rope(
            u(qk_params.sKC_rope.iterator.toint()), sVC_addr, kc_stage, u(k_count)
        )
        addrs = [
            u(qk_params.sQ.iterator.toint()),
            u(qk_params.sQ_rope.iterator.toint()),
            u(k_lat),
            u(k_rope),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW128_K, self.DESC_SW64_K, self.DESC_SW128_K, self.DESC_SW64_K],
                latent + rope,
                (1 << 4) | ((self.mma_qk_tiler[1] >> 3) << 17) | ((128 >> 4) << 24),
                0,
            )

    def _qk_release(self, common_params: SimpleNamespace, load_k_consumer_state):
        super()._qk_release(common_params, load_k_consumer_state)
        if cutlass.const_expr(self.kv_rope_ring):
            n = self.k_ring_stages
            count = load_k_consumer_state.count
            if cutlass.const_expr(self.rope_carry):
                stage, turn = load_k_consumer_state.rope_index, load_k_consumer_state.rope_turn
            else:
                stage, turn = count % n, (count // n) % 2
            common_params.kv_rope_pipeline.consumer_release(
                pipeline.PipelineState(n, count, stage, turn)
            )

    def _rope_key(self, load_k_consumer_state):
        """Use the carried RoPE stage when available."""
        if self.rope_carry:
            return load_k_consumer_state.rope_index
        return load_k_consumer_state.count

    def _mma_pv_ptx(
        self, pv_params: SimpleNamespace, acc_stage: int, p_stage, vc_stage, accumulate
    ):
        """Address the V operand in the K stage after the peer gather."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_pv_ptx(pv_params, acc_stage, p_stage, vc_stage, accumulate)
        u = cute.arch.make_warp_uniform
        # Each P block has 64 heads and 64 keys. Each MMA consumes 32 keys.
        keys = self.half_tile
        mmas = [
            (0, ps * (4 * keys) + kb * 2, 1, acc_stage * (16 * keys) + ps * (8 * keys) + kb * 256)
            for ps in range(self.iterations_pv_k)
            for kb in range(keys // 32)
        ]
        d_tmem = u(pv_params.tOtO_staged[None, None, None, acc_stage].iterator.toint())
        k_lat = self._k_stage_latent(u(pv_params.sKC_addr), u(pv_params.sVC_addr), u(vc_stage))
        addrs = [
            u(pv_params.sP.iterator.toint()) + u(p_stage) * (self.iterations_pv_k * 64 * keys),
            u(k_lat),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW64_K, self.DESC_SW128_MN],
                mmas,
                (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((128 >> 4) << 24),
                accumulate,
            )

    @cute.jit
    def _load_k_tile(self, kv, state, rows) -> pipeline.PipelineState:
        """Load the 64 keys owned by this CTA, zero filling lanes past the row count."""
        load_k_pipeline = kv.load_k_pipeline
        load_k_pipeline.producer_acquire(state)
        sKC_addr = kv.sKC_addr
        sKR_addr = kv.sKR_addr
        stage = state.index
        if cutlass.const_expr(self.kv_inplace):
            count = state.count
            if cutlass.const_expr(self.rope_carry):
                count = state.rope_index
                cute.arch.mbarrier_wait(kv.rope_empty + count, state.rope_turn ^ 1)
            elif cutlass.const_expr(self.kv_rope_ring):
                cute.arch.mbarrier_wait(
                    kv.rope_empty + count % self.k_ring_stages,
                    count // self.k_ring_stages % 2 ^ 1,
                )
            sKR_addr = self._k_stage_rope(sKR_addr, kv.sVC_addr, stage, count)
            sKC_addr = self._k_stage_latent(sKC_addr, kv.sVC_addr, stage)
            stage = 0
        for half in cutlass.range_constexpr(2):
            self.copy_k_rows(kv.kv_base, sKC_addr, sKR_addr, stage, rows[half], half)
        load_k_pipeline.producer_commit(state)
        state.advance()
        return state

    @cute.jit
    def _load_keys(self, kv, row, k_index, k_tile_count, state, next_row) -> pipeline.PipelineState:
        """Pipeline KV pool index loads two iterations ahead of the copies."""
        lane = cute.arch.lane_idx()
        total = self._row_total(kv, row)
        list_addr = self._list_addr(kv.lists_base, row * self.attn_mult)
        p = k_index * self.mma_qk_tiler[1] + kv.cta * self.half_tile + lane
        r0 = self._list_entry_any(list_addr, p)
        r1 = self._list_entry_any(list_addr, p + 32)
        p = p + self.mma_qk_tiler[1]
        n0 = self._list_entry_any(list_addr, p)
        n1 = self._list_entry_any(list_addr, p + 32)
        r0 = self._mask_entry(r0, p - self.mma_qk_tiler[1], total)
        r1 = self._mask_entry(r1, p - self.mma_qk_tiler[1] + 32, total)
        n0 = self._mask_entry(n0, p, total)
        n1 = self._mask_entry(n1, p + 32, total)
        initial_count = k_tile_count
        while k_tile_count > 0:
            p = p + self.mma_qk_tiler[1]
            m0, m1 = Int32(-1), Int32(-1)
            if k_tile_count > 2:
                m0 = self._list_entry(list_addr, p, total)
                m1 = self._list_entry(list_addr, p + 32, total)
            state = self._load_k_tile(kv, state, (self._pool_row(r0), self._pool_row(r1)))
            if k_tile_count == cutlass.min(initial_count, self.Q_PREFETCH_TILES):
                self._prefetch_q(kv, next_row)
            k_tile_count -= 1
            r0, r1, n0, n1 = n0, n1, m0, m1
        return state

    @cute.jit
    def _list_bound(self, common_params, k_index: Int32, col: Int32, desc=None) -> Int32:
        bound = common_params.total - k_index * self.mma_qk_tiler[1]
        if col >= self.half_tile:
            bound = bound - self.half_tile
        return bound

    @cute.jit
    def _pair_keep_words(self, common_params: SimpleNamespace, k_index: Int32):
        base = common_params.list_base + Int64(k_index * self.mma_qk_tiler[1]) * 4
        lane = cute.arch.lane_idx()
        return [ldg_cg(base + Int64(lane + 32 * q) * 4) for q in range(4)]

    @cute.jit
    def _pair_keep_ballot(self, common_params: SimpleNamespace, k_index, entries: list):
        bit = self.PAIR_BIT_0 + cute.arch.block_idx_in_cluster() % 2
        return [Int32(cute.arch.vote_ballot_sync(((e >> bit) & Int32(1)) != 0)) for e in entries]

    @cute.jit
    def _list_first_masked_tile(self, common_params: SimpleNamespace) -> Int32:
        """Only the row's last tile can hold columns past its ``total`` keys."""
        return common_params.total // self.mma_qk_tiler[1]

    @cute.jit
    def _row_total(self, rows: SimpleNamespace, row: Int32) -> Int32:
        state = self._state_addr(rows.states_base, row * self.attn_mult)
        return cutlass.min(ldg_cg(state), Int32(self.list_cap))

    @cute.jit
    def _tile_range(self, rows, coord, sched, split_kv, cache_seqs) -> tuple[Int32, Int32]:
        """Let the final stream-K piece absorb any tiles beyond the planned count."""
        row = coord[2]
        n = Int32(0)
        if cute.arch.lane_idx() == 0:
            n = self._tile_count(self._row_total(rows, row))
        cute.arch.sync_warp()
        n = cute.arch.make_warp_uniform(cute.arch.shuffle_sync(n, 0))
        if cutlass.const_expr(self.stream_k):
            end = sched.off + sched.take()
            last = Int32(end == sched.p)
            end = cutlass.min(end, n) * (1 - last) + n * last
            return sched.off, cute.arch.make_warp_uniform(cutlass.max(end - sched.off, 0))
        if cute.arch.lane_idx() == 0 and coord[3] == 0:
            cache_seqs[row] = n * self.mma_qk_tiler[1]
        per = (n + split_kv - 1) // split_kv
        start = coord[3] * per
        return start, cutlass.max(cutlass.min(n, start + per) - start, 0)

    def _take_regs(self, n):
        """Pick the legal register instruction relative to the launch allocation."""
        if n >= self.launch_reg_num:
            cute.arch.setmaxregister_increase(n)
        else:
            cute.arch.setmaxregister_decrease(n)

    def _softmax_unit(self, work_tile, warp_idx):
        """The second group skips all tiles in single-group mode."""
        if self.one_softmax:
            return work_tile.is_valid_tile & (warp_idx < self.second_compute_warp_ids[0])
        return work_tile.is_valid_tile

    @cute.jit
    def _tile_count(self, total: Int32) -> Int32:
        """Every row consumes at least one tile, even when all its keys are masked."""
        tile = self.mma_qk_tiler[1]
        return cutlass.max((total + tile - 1) // tile, 1)

    @cute.jit
    def _plan_tiles(self, length: Int32) -> Int32:
        """Estimate work from the causal length and top-k, bounded by the list capacity."""
        kept = cutlass.min(length, Int32(self.topk * (3 if self.pair_rows else 2) // 2))
        return cutlass.min(self._tile_count(kept), Int32(self.list_cap // self.mma_qk_tiler[1]))

    @cute.jit
    def _row_at(self, mCtxLens: cute.Tensor, x: Int32):
        """Locate a planned tile by walking 32 rows at a time."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        row, start0, p0 = batch, Int32(0), Int32(1)
        carry = Int32(0)
        for base in cutlass.range(0, batch, 32, unroll=4):
            r = base + lane
            n = Int32(0)
            if r < batch:
                n = self._plan_tiles(mCtxLens[r])
            incl = n
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if lane >= 1 << d:
                    incl += up
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= x and (x < start + n))
            if hit != 0 and row == batch:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row = base + first
                start0 = cute.arch.shuffle_sync(start, first)
                p0 = cute.arch.shuffle_sync(n, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        return (row, start0, p0)

    @staticmethod
    def sk_plan_max(topk: int, pair_rows: bool, list_tiles: int) -> int:
        """Plan up to 1.5 times top-k keys for a paired union."""
        plan_keys = topk * 3 // 2 if pair_rows else topk
        return min(max((plan_keys + 127) // 128, 1), list_tiles)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def sk_max_units(rows: int, clusters: int, plan: int) -> int:
        """Bound the rows touched by one cluster after rounding share boundaries."""
        total = rows * plan
        sharing = min(clusters, max(total // plan, 1))
        snap = FloodgateFusedDecodeFP8.SK_SNAP

        def edge(x):
            start = x // plan * plan
            if x < total:
                if x - start < snap:
                    return start
                if start + plan - x < snap:
                    return start + plan
            return x

        most = 0
        for c in range(sharing):
            g0 = edge(min(c * total // sharing, total))
            g1 = edge(min((c + 1) * total // sharing, total))
            if g1 > g0:
                most = max(most, (g1 - 1) // plan - g0 // plan + 1)
        return most

    @cute.jit
    def _kept_tiles(self, mStates: cute.Tensor, row) -> Int32:
        state = self._state_addr(mStates.iterator.toint(), row * self.attn_mult)
        return self._tile_count(cutlass.min(ldg_cg(state), Int32(self.list_cap)))

    @cute.jit
    def _row_table(self, mCtxLens: cute.Tensor) -> SimpleNamespace:
        """Load all lengths before computing tile counts to hide global memory latency."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        r = self.SK_TABLE_LANE_ROWS
        lens = [mCtxLens[cutlass.min(r * lane + j, batch - 1)] for j in range(r)]
        return self._tile_table([self._plan_tiles(x) for x in lens], batch)

    @cute.jit
    def _kept_table(self, rows: SimpleNamespace) -> SimpleNamespace:
        """Count actual tiles and find the longest row to bound the size of each share."""
        lane = cute.arch.lane_idx()
        batch = rows.lens.shape[0]
        r = self.SK_TABLE_LANE_ROWS
        # Issue all reads before consuming them to overlap the L2 accesses.
        counts = [self._row_total(rows, (r * lane + j) % batch) for j in range(r)]
        tiles = [self._tile_count(count) for count in counts]
        table = self._tile_table(tiles, batch)
        most = Int32(1)
        for j in cutlass.range_constexpr(r):
            most = cutlass.max(most, table.ns[j])
        for d in cutlass.range_constexpr(5):
            most = cutlass.max(most, cute.arch.shuffle_sync_bfly(most, offset=1 << d))
        table.most = most
        return table

    @cute.jit
    def _tile_table(self, tiles, batch) -> SimpleNamespace:
        """Prefix-sum the tile counts across lanes, with a contiguous run of rows per lane."""
        lane = cute.arch.lane_idx()
        r = self.SK_TABLE_LANE_ROWS
        ns = [tiles[j] * Int32(r * lane + j < batch) for j in range(r)]
        own = Int32(0)
        for j in cutlass.range_constexpr(r):
            own = own + ns[j]
        incl = own
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= 1 << d:
                incl += up
        base = incl - own
        starts = []
        acc = base
        for j in cutlass.range_constexpr(r):
            starts.append(acc)
            acc = acc + ns[j]
        return SimpleNamespace(
            ns=ns, starts=starts, base=base, sum=own, total=cute.arch.shuffle_sync(incl, 31)
        )

    @cute.jit
    def _row_find(self, mCtxLens: cute.Tensor, x: Int32, table=None):
        """Return the row, its starting tile and size, using the register table if available."""
        row = Int32(mCtxLens.shape[0])
        start0 = Int32(0)
        p0 = Int32(1)
        if cutlass.const_expr(table is None):
            (row, start0, p0) = self._row_at(mCtxLens, x)
        else:
            lane = cute.arch.lane_idx()
            r = self.SK_TABLE_LANE_ROWS
            hit = cute.arch.vote_ballot_sync(
                table.sum > 0 and table.base <= x and (x < table.base + table.sum)
            )
            mine_row = Int32(0)
            mine_start = Int32(0)
            mine_p = Int32(1)
            for j in cutlass.range_constexpr(r):
                n = table.ns[j]
                start = table.starts[j]
                if n > 0 and start <= x and (x < start + n):
                    mine_row = r * lane + j
                    mine_start = start
                    mine_p = n
            if hit != 0:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row = cute.arch.shuffle_sync(mine_row, first)
                start0 = cute.arch.shuffle_sync(mine_start, first)
                p0 = cute.arch.shuffle_sync(mine_p, first)
        return (row, start0, p0)

    @cute.jit
    def _snap(self, mCtxLens: cute.Tensor, x: Int32, table=None) -> Int32:
        """Move a boundary to a nearby row edge to avoid very small pieces."""
        (row, start, p) = self._row_find(mCtxLens, x, table)
        y = x
        if row < mCtxLens.shape[0]:
            if x - start < self.SK_SNAP:
                y = start
            elif start + p - x < self.SK_SNAP:
                y = start + p
        return y

    @cute.jit
    def _attn_range(self, mCtxLens: cute.Tensor, cluster, clusters, table=None):
        """Divide the planned tiles among clusters, snapping both ends to nearby row edges.

        The minimum share ensures at most two clusters touch any row."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        total = Int32(0)
        if cutlass.const_expr(table is not None):
            total = table.total
        else:
            for r in cutlass.range(lane, batch, 32, unroll=4):
                total = total + self._plan_tiles(mCtxLens[r])
            for s in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        mins = Int32(self.sk_min_share)
        if cutlass.const_expr(self.sk_kept and table is not None):
            mins = table.most
        sharing = cutlass.min(clusters, cutlass.max(total // mins, 1))
        g0 = self._snap(mCtxLens, cutlass.min(cluster * total // sharing, total), table)
        g1 = self._snap(mCtxLens, cutlass.min((cluster + 1) * total // sharing, total), table)
        (row0, start0, p0) = self._row_find(mCtxLens, g0, table)
        u = cute.arch.make_warp_uniform
        return (u(row0), u(g0 - start0), u(p0), u(g0), u(g1))

    @cute.jit
    def _attn_scheduler(self, tile_sched_params, rows: SimpleNamespace):
        """Read the share published by the K loader, or use the persistent static scheduler."""
        if cutlass.const_expr(self.stream_k):
            u = cute.arch.make_warp_uniform
            row0, off0, p0, g0, g1 = [u(rows.sk_pre[8 + i]) for i in range(5)]
            states = rows.states if cutlass.const_expr(self.sk_kept) else None
            return StreamKScheduler(self, rows.lens, row0, off0, p0, g1 - g0, states=states)
        return create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )

    @cute.jit
    def _sk_arrive(self, states_base: Int64, tile_sched, share, tidx: Int32):
        """Record arrival order for a cut row before the first tile hides the atomic latency."""
        cut = (tile_sched.off != 0) | (tile_sched.rem < tile_sched.p)
        if cut & (tidx % (self.group_threads) == 0):
            row = tile_sched.row * self.attn_mult
            cta = cute.arch.block_idx()[0] % 2
            share[4] = _increment(self._state_addr(states_base, row) + (7 + cta) * 4, "relaxed")

    def _split_combine_ring_bytes(self) -> int:
        """Reserve one 32-byte chunk per thread per staged piece."""
        nthr = self.group_threads
        chunks = self.iterations_pv_n * (self.thread_cols // 16)
        most = max((n * ((chunks + n - 1) // n) for n in range(1, self.SC_MAX_SPLITS + 1)))
        return most * nthr * 32

    @cute.jit
    def epilogue(self, common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max):
        """Dispatch to the whole-row, stream-K, split-KV or standalone reduction path."""
        p, epi, state = common_params, epilogue_params, mma_o_consumer_state
        if cutlass.const_expr(self.split_combine):
            return self._split_combine_epilogue(p, epi, state, row_sum, row_max)
        if cutlass.const_expr(not self.stream_k and p.mAccO is not None):
            return FloodgateSparseMlaDecodeFP8.epilogue(self, p, epi, state, row_sum, row_max)
        row_sum = self._sum_halves(p, row_sum)
        if cutlass.const_expr(self.stream_k):
            if p.sched.off == 0 and p.sched.rem >= p.sched.p:
                whole = SimpleNamespace(**{**vars(p), "mAccO": None})
                state = self._whole_epilogue(whole, epi, state, row_sum)
            else:
                state = self._sk_cut_epilogue(p, epi, state, row_sum, row_max)
            return state
        return self._whole_epilogue(p, epi, state, row_sum)

    @cute.jit
    def _sum_halves(self, p: SimpleNamespace, row_sum: Float32) -> Float32:
        # Each half of the correction group owns half the columns for the same heads.
        tidx = p.tidx % self.group_threads
        p.smem_exchange[tidx] = row_sum
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        return row_sum + p.smem_exchange[(tidx + self.group_threads // 2) % self.group_threads]

    @cute.jit
    def _whole_epilogue(self, p, epi, state, row_sum) -> pipeline.PipelineState:
        scale = epi.output_scale * cute.arch.rcp_approx(row_sum)
        for i in cutlass.range(self.iterations_pv_n, unroll=1):
            self._whole_store_d_tile(p, state, i, scale)
            state.advance()
        return state

    @cute.jit
    def _whole_store_d_tile(self, p, o_state, iter_n: Int32, scale: Float32) -> None:
        """Release the output stage as soon as the tile is in registers."""
        p.mma_o_pipeline.consumer_wait(o_state)
        copy, _, src, dst, coords, frag_o = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
        cute.copy(copy, src, frag_o)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(o_state)
        for i in cutlass.range(cute.size(frag_o), vectorize=True, unroll_full=True):
            frag_o[i] = frag_o[i] * scale
        result = cute.make_fragment_like(dst, self.o_dtype)
        result.store(frag_o.load().to(self.o_dtype))
        if cute.elem_less(coords[0][0], p.H):
            self._store_row_segment(result, dst)

    @cute.jit
    def _sk_cut_epilogue(self, p, epi, state, row_sum, row_max) -> pipeline.PipelineState:
        """The last piece to start combines the other piece with its own TMEM output."""
        # Cluster c owns its first row's tail in slot 2c and its last row's head in 2c+1.
        cluster = cute.arch.block_idx()[0] // 2
        tail = Int32(p.sched.off > 0)
        sk = SimpleNamespace(
            row=p.sched.row,
            cta=cute.arch.block_idx()[0] % 2,
            slot=2 * cluster + 1 - tail,
            other_slot=2 * cluster + 2 - 3 * tail,
            states_base=p.states_base,
            ws_o=p.mAccO.iterator.toint(),
            ws_lse=epi.mAccLSE.iterator.toint(),
            out=p.mO.iterator.toint(),
        )
        piece = SimpleNamespace(**{**vars(p), "mAccO": None}, sk=sk)
        # The row-sum barrier orders thread zero's arrival before these reads.
        arrived = cute.arch.make_warp_uniform(p.sk_share[4])
        live = Int32(2)
        if tail == 0 and p.sched.off + p.sched.take() >= p.K // self.mma_qk_tiler[1]:
            live = Int32(1)
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epi.softmax_scale_log2 * row_max
        )
        if arrived == live - 1:
            if live == 1:
                state = self._sk_combine(piece, epi, state, row_sum, lse, 1)
            else:
                state = self._sk_combine(piece, epi, state, row_sum, lse, 2)
        else:
            tidx = p.tidx % self.group_threads
            if tidx < self.cta_heads:
                st_global_f32(
                    sk.ws_lse + Int64(sk.slot * 128 + sk.cta * self.cta_heads + tidx) * 4, lse
                )
            scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
            for i in cutlass.range_constexpr(self.iterations_pv_n):
                self._write_partial(piece, state, i, sk.ws_o, sk.slot, scale, True)
                state.advance()
            written = self._state_addr(sk.states_base, sk.row * self.attn_mult) + (5 + sk.cta) * 4
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            if tidx == 0:
                red_add_release_global(written, Int32(1))
        return state

    def _sk_part(self, ws_o, slot, cta, tidx, iter_n: int, c):
        """Interleave 16 BF16 values per thread so each warp accesses a contiguous KiB."""
        nthr, cols = self.group_threads, self.thread_cols
        chunks = self.cta_heads * self.latent_dim // 16
        k = iter_n * (cols // 16) + c
        return ws_o + ((Int64(slot) * 2 + cta) * chunks + k * nthr + tidx) * 32

    @cute.jit
    def _piece_weights(self, lse, other, scale) -> tuple[Float32, Float32]:
        lmax = cute.arch.fmax(lse, other)
        a = cute.math.exp2(lse - lmax, fastmath=True)
        b = cute.math.exp2(other - lmax, fastmath=True)
        inv = cute.arch.rcp_approx(a + b)
        return scale * a * inv, b * inv

    @cute.jit
    def _sk_combine(
        self, p, epi, o_state, row_sum, lse_own, n: cutlass.Constexpr
    ) -> pipeline.PipelineState:
        """Keep four chunks of the neighboring piece in flight while reading TMEM."""
        sk = p.sk
        nthr = self.group_threads
        tidx = p.tidx % nthr
        half_heads = self.cta_heads
        state = self._state_addr(sk.states_base, sk.row * self.attn_mult)
        if cutlass.const_expr(n > 1):
            if tidx == 0:
                while ld_acquire_gpu(state + (5 + sk.cta) * 4) < n - 1:
                    nanosleep(Int32(100))
        if tidx == 0:
            st_relaxed_gpu(state + (5 + sk.cta) * 4, Int32(0))
            st_relaxed_gpu(state + (7 + sk.cta) * 4, Int32(0))
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        head = sk.cta * half_heads + tidx % half_heads
        w_own = epi.output_scale * cute.arch.rcp_approx(row_sum)
        w_other = Float32(0.0)
        slot = Int32(0)
        cols = self.thread_cols
        reps = cols // 32
        order = [(i, j) for i in range(self.iterations_pv_n) for j in range(reps)]
        depth = 4

        def chunk(k):
            i, j = order[k]
            return [
                w
                for c in range(2)
                for w in ldg_v8_no_alloc(self._sk_part(sk.ws_o, slot, sk.cta, tidx, i, 2 * j + c))
            ]

        pend = []
        if cutlass.const_expr(n > 1):
            slot = sk.other_slot
            pend = [chunk(k) for k in range(depth)]
            lse = ldg_cg_f32(sk.ws_lse + Int64(slot * 128 + head) * 4)
            w_own, w_other = self._piece_weights(lse_own, lse, w_own)
        out = sk.out + (Int64(sk.row) * self.num_heads + head) * self.latent_dim * 2
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            p.mma_o_pipeline.consumer_wait(o_state)
            copy, _, src, _, _, frag_o = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
            assert cute.size(frag_o, mode=[2]) == reps
            frag = cute.make_fragment_like(frag_o[None, None, 0])
            vals = cute.size(frag)
            d0 = iter_n * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
            for j in cutlass.range_constexpr(reps):
                k = iter_n * reps + j
                cur = []
                if cutlass.const_expr(n > 1):
                    cur = pend[0]
                    pend = pend[1:]
                    if cutlass.const_expr(k + depth < len(order)):
                        pend = pend + [chunk(k + depth)]
                cute.copy(copy, src[None, None, j], frag)
                cute.arch.fence_view_async_tmem_load()
                for q in cutlass.range_constexpr(vals // 16):
                    o = [w_own * frag[16 * q + e] for e in range(16)]
                    if cutlass.const_expr(n > 1):
                        for e in cutlass.range_constexpr(8):
                            o[2 * e] = o[2 * e] + w_other * bf16_lo(cur[8 * q + e])
                            o[2 * e + 1] = o[2 * e + 1] + w_other * bf16_hi(cur[8 * q + e])
                    if head < self.num_heads:
                        st_global_v8_b32(
                            out + (d0 + vals * j + 16 * q) * 2,
                            [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)],
                        )
            cute.arch.fence_view_async_tmem_load()
            p.mma_o_pipeline.consumer_release(o_state)
            o_state.advance()
        return o_state

    @cute.jit
    def _sc_arrive_wait(self, arrived_addr, gen_addr, gen0, live):
        """The last split resets the arrival count and advances the generation."""
        prior = _increment(arrived_addr, "acq_rel")
        if prior == live - 1:
            st_relaxed_gpu(arrived_addr, Int32(0))
            red_add_release_global(gen_addr, Int32(1))
        else:
            # Either the full count or the new generation ends the wait.
            # The fence gives the preceding relaxed polls acquire semantics.
            done = Int32(0)
            while done == 0:
                n_arrived = ld_relaxed_gpu(arrived_addr)
                gen = ld_relaxed_gpu(gen_addr)
                if n_arrived == live or gen != gen0:
                    done = Int32(1)
                else:
                    nanosleep(Int32(32))
            fence_gpu()

    @cute.jit
    def _combine_two(
        self, p, o_state, ws_o, ws_lse, slot0, head, scale, lse, arrived_addr, gen_addr, gen0
    ):
        """Split s keeps D tile s in TMEM and sends tile 1-s to its peer via the workspace."""
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        cpd = cols // 16
        tidx = p.tidx % nthr
        cta = cute.arch.block_idx()[0] % 2
        row, split = p.blk_coord[2:4]
        other = 1 - split
        st = [o_state.clone(), o_state.clone()]
        st[1].advance()
        o_state.advance()
        o_state.advance()
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            p.mma_o_pipeline.consumer_wait(st[iter_n])
        whole = SimpleNamespace(**{**vars(p), "mAccO": None})
        piece = SimpleNamespace(**vars(p))
        ring = p.ring
        out = p.mO.iterator.toint()
        # This thread's lane (its warp's quarter) and D tile 0's first column.
        taddr = Int32(p.tmem_ptr.toint()) + ((tidx // 32 * 32) << 16) + self.tmem_o_offset
        if cutlass.const_expr(not self.sc_compact):
            _, _, _, _, _, own = self._tmem_load_partition(p, p.tiled_mma_pv, 0)
        if p.K <= self.mma_qk_tiler[1]:
            self._whole_store_d_tile(whole, st[0], 0, scale)
            self._whole_store_d_tile(whole, st[1], 1, scale)
        else:
            if cutlass.const_expr(self.sc_compact):
                # The other split's D tile, normalized, to this split's slot.
                for v in cutlass.range(cpd, unroll=1):
                    x = tmem_ld_x16(taddr + other * cols + v * 16)
                    tmem_wait_ld()
                    st_global_v8_b32(
                        self._sk_part(ws_o, slot0 + split, cta, tidx, other, v),
                        [pack_bf16x2(x[2 * i] * scale, x[2 * i + 1] * scale) for i in range(8)],
                    )
            else:
                if split != 0:
                    self._write_partial(piece, st[0], 0, ws_o, slot0 + split, scale, True)
                    self._sc_tmem_load(piece, st[1], 1, own)
                else:
                    self._write_partial(piece, st[1], 1, ws_o, slot0 + split, scale, True)
                    self._sc_tmem_load(piece, st[0], 0, own)
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            if tidx == 0:
                self._sc_arrive_wait(arrived_addr, gen_addr, gen0, Int32(2))
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            for v in cutlass.range_constexpr(cpd):
                src = self._sk_part(ws_o, slot0 + other, cta, tidx, 0, split * cpd + v)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32, src, 16)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32 + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lse_o = ldg_cg_f32(ws_lse + Int64((slot0 + other) * 128 + head) * 4)
            w_own, w_other = self._piece_weights(lse, lse_o, scale)
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(self.sc_compact):
                d0 = split * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
                base = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
                for v in cutlass.range(cpd, unroll=1):
                    x = tmem_ld_x16(taddr + split * cols + v * 16)
                    a8 = ring + (v * nthr + tidx) * 32
                    w8 = ld_shared_v4(a8) + ld_shared_v4(a8 + 16)
                    tmem_wait_ld()
                    if head < self.num_heads:
                        self._store_weighted(base + 32 * v, x, w8, w_own, w_other)
                self._release_pair(piece, st[0], st[1])
            else:
                self._sc_tmem_combine(piece, own, split, w_own, w_other, row, head)
        return o_state

    @cute.jit
    def _release_pair(self, p, first, second) -> None:
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(first)
        p.mma_o_pipeline.consumer_release(second)

    @cute.jit
    def _write_partial(self, p, state, i, ws, slot, scale, active) -> None:
        """Release each PV stage once its normalized partial can be stored from registers."""
        if cutlass.const_expr(not self.split_combine_tmem):
            p.mma_o_pipeline.consumer_wait(state)
        copy, _, src, _, _, frag = self._tmem_load_partition(p, p.tiled_mma_pv, i)
        cute.copy(copy, src, frag)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(state)
        if active:
            self._sc_store_partial(
                frag, ws, slot, cute.arch.block_idx()[0] % 2, p.tidx % self.group_threads, i, scale
            )

    @cute.jit
    def _sc_store_partial(self, frag: cute.Tensor, ws_o, slot, cta, tidx, iter_n, scale):
        """Store BF16 partials in the combine layout or the caller's V-absorb layout."""
        for i in cutlass.range(cute.size(frag), vectorize=True, unroll_full=True):
            frag[i] = frag[i] * scale
        half_heads, cols = self.cta_heads, self.thread_cols
        for v in cutlass.range_constexpr(cute.size(frag) // 16):
            addr = self._sk_part(ws_o, slot, cta, tidx, iter_n, v)
            if cutlass.const_expr(self.sc_defer):
                # V absorb reads contiguous head-major partials, with one slot per query.
                head = tidx % half_heads
                if cutlass.const_expr(not self.pair_rows):
                    head = head + cta * half_heads
                row = Int64(slot) * self.sc_slot_heads + head
                col = iter_n * self.mma_pv_tiler[1] + (tidx // half_heads) * cols + v * 16
                addr = ws_o + (row * self.latent_dim + col) * 2
            words = [pack_bf16x2(frag[16 * v + 2 * i], frag[16 * v + 2 * i + 1]) for i in range(8)]
            st_global_v8_b32(addr, words)

    @cute.jit
    def _sc_tmem_load(
        self, p: SimpleNamespace, o_state, iter_n: cutlass.Constexpr, frag: cute.Tensor
    ):
        """Read and release the retained D tile."""
        copy, _, src, _, _, _ = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
        cute.copy(copy, src, frag)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(o_state)

    @cute.jit
    def _sc_tmem_combine(self, p, own, d_tile, w_own, w_other, row, head) -> None:
        """Combine a register tile with the peer partial staged in the K ring."""
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        tidx = p.tidx % nthr
        ring = p.ring
        out = p.mO.iterator.toint()
        d0 = d_tile * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
        base = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
        for v in cutlass.range_constexpr(cute.size(own) // 16):
            a = ring + (v * nthr + tidx) * 32
            w8 = ld_shared_v4(a) + ld_shared_v4(a + 16)
            if head < self.num_heads:
                x = [own[16 * v + i] for i in range(16)]
                self._store_weighted(base + 32 * v, x, w8, w_own, w_other)

    @cute.jit
    def _store_weighted(self, dst, x, words, a, b) -> None:
        pairs = [
            self._pack_out2(
                a * x[2 * i] + b * bf16_lo(words[i]), a * x[2 * i + 1] + b * bf16_hi(words[i])
            )
            for i in range(8)
        ]
        st_global_v8_b32(dst, pairs)

    @cute.jit
    def _split_combine_epilogue(self, p, epi, o_state, row_sum, row_max) -> pipeline.PipelineState:
        """Store each split and combine only the live splits of a row.

        All splits are resident together. Each split stages its share of the
        output columns in the freed K ring and weights them by their LSEs.
        """
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        tidx = p.tidx % nthr
        cpd = cols // 16
        chunks = self.iterations_pv_n * cpd
        cta = cute.arch.block_idx()[0] % 2
        row, split = p.blk_coord[2:4]
        n_split = p.split_kv
        state = self._state_addr(p.states_base, row * self.attn_mult)
        arrived_addr = state + (self.SC_ARRIVED_WORD + cta) * 4
        gen_addr = state + (self.SC_GEN_WORD + cta) * 4
        gen0 = Int32(0)
        if tidx == 0:
            gen0 = ld_relaxed_gpu(gen_addr)
        row_sum = self._sum_halves(p, row_sum)
        ws_o = p.mAccO.iterator.toint()
        ws_lse = epi.mAccLSE.iterator.toint()
        slot0 = row * n_split
        head = cta * half_heads + tidx % half_heads
        # A CTA whose heads are all padding (64 heads, odd CTAs) only drains its pipeline.
        active = cta * half_heads < self.num_heads
        slot = slot0 + split
        lse_head = head
        if cutlass.const_expr(self.sc_defer and self.pair_rows):
            slot = (row * 2 + cta) * n_split + split
            lse_head = tidx % half_heads
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epi.softmax_scale_log2 * row_max
        )
        if tidx < half_heads and (active or self.split_combine_tmem):
            st_global_f32(ws_lse + Int64(slot * self.sc_slot_heads + lse_head) * 4, lse)
        scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
        if cutlass.const_expr(self.split_combine_tmem):
            return self._combine_two(
                p, o_state, ws_o, ws_lse, slot0, head, scale, lse, arrived_addr, gen_addr, gen0
            )
        if cutlass.const_expr(self.sc_lean):
            for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
                self._write_partial(p, o_state, iter_n, ws_o, slot, scale, active)
                o_state.advance()
        else:
            for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
                self._write_partial(p, o_state, iter_n, ws_o, slot, scale, active)
                o_state.advance()
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        n_tiles = p.K // self.mma_qk_tiler[1]
        per = (n_tiles + n_split - 1) // n_split
        live = (n_tiles + per - 1) // per
        if cutlass.const_expr(self.sc_defer):
            # The V projection consumes all slots. Mark the unused splits with zero weight.
            if split == 0 and tidx < half_heads and active:
                for q in cutlass.range(live, n_split, unroll=1):
                    addr = ws_lse + Int64((slot + q) * self.sc_slot_heads + lse_head) * 4
                    st_global_f32(addr, Float32(-self.acc_dtype.inf))
            return o_state
        if cutlass.const_expr(self.sc_helpers):
            if tidx == 0 and active:
                red_add_release_global(state + (p.sc_word + cta) * 4, Int32(1) + (live << 16))
            return o_state
        if tidx == 0 and active:
            self._sc_arrive_wait(arrived_addr, gen_addr, gen0, live)
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        ring = p.ring
        # The splits' weights in the (now free) V ring, read back per split.
        sW = cute.make_tensor(
            cute.recast_ptr(p.vring, dtype=Float32),
            cute.make_layout(self.SC_MAX_SPLITS * nthr),
        )
        out = p.mO.iterator.toint()
        if active:
            c0 = split * chunks // live
            nc = (split + 1) * chunks // live - c0
            # Interleave each chunk across all live splits in the freed K ring.
            for j in cutlass.range(nc, unroll=1):
                for q in cutlass.range(live, unroll=1):
                    src = self._sk_part(ws_o, slot0 + q, cta, tidx, 0, c0 + j)
                    dst = ring + ((j * live + q) * nthr + tidx) * 32
                    cp_async_16_zfill(dst, src, 16)
                    cp_async_16_zfill(dst + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lses = []
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                v = Float32(-self.acc_dtype.inf)
                if q < live:
                    v = ldg_cg_f32(ws_lse + Int64((slot0 + q) * 128 + head) * 4)
                lses.append(v)
            lmax = Float32(-self.acc_dtype.inf)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                lmax = cute.arch.fmax(lmax, lses[q])
            if lmax == -self.acc_dtype.inf:
                lmax = Float32(0.0)
            wts = [cute.math.exp2(lses[q] - lmax, fastmath=True) for q in range(self.SC_MAX_SPLITS)]
            total = Float32(0.0)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                total = total + wts[q]
            inv = Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                sW[q * nthr + tidx] = wts[q] * inv
            cute.arch.cp_async_wait_group(0)
            acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            for j in cutlass.range(nc, unroll=1):
                acc.fill(0.0)
                for q in cutlass.range(live, unroll=1):
                    a = ring + ((j * live + q) * nthr + tidx) * 32
                    w8 = ld_shared_v4(a) + ld_shared_v4(a + 16)
                    w = sW[q * nthr + tidx]
                    for e in cutlass.range_constexpr(8):
                        acc[2 * e] = acc[2 * e] + w * bf16_lo(w8[e])
                        acc[2 * e + 1] = acc[2 * e + 1] + w * bf16_hi(w8[e])
                o = [acc[e] for e in range(16)]
                k = c0 + j
                d = (k // cpd) * self.mma_pv_tiler[1] + (tidx // half_heads) * cols + (k % cpd) * 16
                if head < self.num_heads:
                    o_addr = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d) * 2
                    o_words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)]
                    st_global_v8_b32(o_addr, o_words)
        return o_state

    @cute.jit
    def _sc_helpers_role(self, tile_sched_params, rows, mAccO, mAccLSE, mO, split_kv, local_warp):
        """Distribute merge tasks among the compute and correction warps of idle CTAs."""
        per_cta = self.num_total_compute_warps + len(self.correction_warp_ids)
        batch = tile_sched_params.problem_shape_b * tile_sched_params.problem_shape_s
        first_idle = 2 * batch * split_kv
        idle = cute.arch.grid_dim()[0] - first_idle
        bidx = cute.arch.block_idx()[0]
        if bidx >= first_idle:
            warp = local_warp * idle + bidx - first_idle
            self._sc_helper_combine(batch, rows, mAccO, mAccLSE, mO, split_kv, warp, idle * per_cta)

    @cute.jit
    def _sc_helper_combine(self, batch, rows, mAccO, mAccLSE, mO, split_kv, warp, n_warps):
        """Merge a 16-column chunk for 32 heads per task, one head per lane.

        Each arriving split adds one to the low half of its counter and the live
        split count to the high half. The high half equals the square of the low
        half when all splits have arrived. The first iteration has masked I/O.
        """
        ws_o, ws_lse, out = mAccO.iterator.toint(), mAccLSE.iterator.toint(), mO.iterator.toint()
        half_heads, cols = self.cta_heads, self.thread_cols
        chunks = half_heads * self.latent_dim // 16
        nthr = self.group_threads
        parities = 2 if self.num_heads > half_heads else 1
        groups = half_heads // 32
        dchunks = self.latent_dim // 16
        per_row = parities * dchunks * groups
        lane = cute.arch.lane_idx()

        for task in cutlass.range(warp - n_warps, batch * per_row, n_warps, unroll=1):
            valid_task = Int32(task >= 0)
            t = cutlass.max(task, 0)
            row = t // per_row
            cta = t // (dchunks * groups) % parities
            kd = t // groups % dchunks
            head = t % groups * 32 + lane
            d = kd * 16
            col = d % self.mma_pv_tiler[1]
            k = d // self.mma_pv_tiler[1] * (cols // 16) + col % cols // 16
            tid = col // cols * half_heads + head
            state = self._state_addr(rows.states_base, row * self.attn_mult)
            count_addr = state + (rows.sc_word + cta) * 4
            live = Int32(0)
            if valid_task != 0:
                done = Int32(0)
                while done == 0:
                    v = ld_acquire_gpu(count_addr)
                    n = v & Int32(65535)
                    if n != 0 and v >> 16 == n * n:
                        done = Int32(1)
                        live = n
                    else:
                        nanosleep(Int32(32))

            slot0 = row * split_kv
            lse_base = ws_lse + Int64(slot0 * 128 + cta * half_heads + head) * 4
            o_base = ws_o + ((Int64(slot0) * 2 + cta) * chunks + k * nthr + tid) * 32
            lse_step = 128 * 4
            o_step = 2 * chunks * 32
            group = self.sc_helper_group
            neg_inf = Float32(-self.acc_dtype.inf)
            acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            acc.fill(0.0)
            lmax = neg_inf
            total = Float32(0.0)
            for g in cutlass.range(0, cutlass.max(live, 1 - valid_task), group, unroll=1):
                gl = lse_base + Int64(g) * lse_step
                go = o_base + Int64(g) * o_step
                lses = []
                pieces = []
                for q in cutlass.range_constexpr(group):
                    ok = Int32(g + q < live)
                    lse = ldg_cg_f32_if(gl + q * lse_step, ok)
                    if g + q >= live:
                        lse = neg_inf
                    lses.append(lse)
                    pieces.append(
                        ldg_cg_v4_if(go + q * o_step, ok) + ldg_cg_v4_if(go + q * o_step + 16, ok)
                    )
                gmax = lmax
                for q in cutlass.range_constexpr(group):
                    gmax = cute.arch.fmax(gmax, lses[q])
                ref = gmax
                if ref == neg_inf:
                    ref = Float32(0.0)
                alpha = cute.math.exp2(lmax - ref, fastmath=True)
                total = total * alpha
                for e in cutlass.range_constexpr(16):
                    acc[e] = acc[e] * alpha
                for q in cutlass.range_constexpr(group):
                    w = cute.math.exp2(lses[q] - ref, fastmath=True)
                    total = total + w
                    for e in cutlass.range_constexpr(8):
                        acc[2 * e] = acc[2 * e] + w * bf16_lo(pieces[q][e])
                        acc[2 * e + 1] = acc[2 * e + 1] + w * bf16_hi(pieces[q][e])
                lmax = gmax
            inv = Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            o = [acc[e] * inv for e in range(16)]

            index = (Int64(row) * self.num_heads + cta * half_heads + head) * self.latent_dim + d
            words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)]
            st_global_v8_b32_if(out + index * 2, words, valid_task)

    @cute.jit
    def _pack_out2(self, lo: Float32, hi: Float32) -> Int32:
        """Two output values packed in the output dtype (bf16 or fp16, ``lo`` in the low half)."""
        if cutlass.const_expr(self.o_dtype == cutlass.Float16):
            return pack_f16x2_rn(lo, hi)
        return pack_bf16x2(lo, hi)

    @cute.jit
    def __call__(
        self, q_latent: cute.Tensor, q_rope: cute.Tensor, kv_pool: cute.Tensor,
        o: cute.Tensor, lse: cute.Tensor, workspace: Optional[cute.Tensor],
        split_kv: Int32, cache_seqs: cute.Tensor, attn_lens: cute.Tensor,
        lists: cute.Tensor, states: cute.Tensor, softmax_scale: Float32, output_scale: Float32,
        helper_word: Int32, stream: cuda.CUstream,
    ) -> None:  # fmt: skip
        """Prepare the two-CTA MMA layouts and launch attention and any final reduction."""
        self.q_dtype = q_latent.element_type
        self.k_dtype = self.v_dtype = kv_pool.element_type
        self.o_dtype = o.element_type
        if cutlass.const_expr(self.umma_ptx):
            self._check_umma_ptx()
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Q and KV types differ ({self.q_dtype}, {self.k_dtype})")
        if cutlass.const_expr(q_latent.stride[1] != 1 or q_rope.stride[1] != 1):
            raise ValueError("q_latent and q_rope must have leading dimension 1")
        if cutlass.const_expr(kv_pool.stride[1] != 1 or o.stride[1] != 1 or lse.stride[0] != 1):
            raise ValueError("Expected contiguous KV and O columns and contiguous LSE heads")

        def flatten_q(t):
            shape = (self.total_q_rows, t.shape[1], t.shape[3])
            stride = (t.stride[0], t.stride[1], t.stride[3])
            return cute.make_tensor(t.iterator, cute.make_layout(shape, stride=stride))

        q_latent, q_rope = flatten_q(q_latent), flatten_q(q_rope)
        o_unpacked, lse_unpacked = o, lse
        m, batch = self.mma_qk_tiler[0], o.shape[3]
        q_tiles = cute.ceil_div(o.shape[0] * o.shape[2], m)
        o_stride = (o.stride[0], o.stride[1], o.stride[0] * m, o.stride[3])
        lse_stride = (lse.stride[0], lse.stride[0] * m, lse.stride[2])
        o = cute.make_tensor(
            o.iterator, cute.make_layout((m, o.shape[1], q_tiles, batch), stride=o_stride)
        )
        lse = cute.make_tensor(
            lse.iterator, cute.make_layout((m, q_tiles, batch), stride=lse_stride)
        )
        slots = 2 * self.max_active_clusters if self.stream_k else batch
        acc_o, acc_lse = self.initialize_workspace(
            m, o.shape[1], q_tiles, slots, split_kv, Float32, workspace
        )
        self._setup_attributes()
        cta_group = tcgen05.CtaGroup.TWO
        dtype = self.q_dtype
        k_major, mn_major = OperandMajorMode.K, OperandMajorMode.MN
        tiled_mma_qk = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, k_major, k_major, Float32, cta_group, self.mma_qk_tiler[:2]
        )
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, k_major, mn_major, Float32, cta_group, self.mma_pv_tiler[:2]
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_qk.thr_id.shape,)
        )

        def staged(make_layout, mma, tiler, iterations, stages):
            layout = make_layout(mma, tiler, dtype, iterations * stages)
            return cute.logical_divide(layout, (None, None, None, iterations))

        layout_a = sm100_utils.make_smem_layout_a
        layout_b = sm100_utils.make_smem_layout_b
        qk, rope, pv = self.mma_qk_tiler, self.mma_qk_rope_tiler, self.mma_pv_tiler
        iters = self.iterations_qk_latent
        q_layout = staged(layout_a, tiled_mma_qk, qk, iters, self.load_q_stage)
        k_layout = staged(layout_b, tiled_mma_qk, qk, iters, self.k_ring_stages)
        qr_layout = layout_a(tiled_mma_qk, rope, dtype, self.load_q_stage)
        kr_layout = layout_b(tiled_mma_qk, rope, dtype, self.k_ring_stages)
        p_layout = staged(layout_a, tiled_mma_pv, pv, self.iterations_pv_k, self.p_mma_stage)
        v_iters = self.iterations_pv_k * self.iterations_pv_n
        v_layout = staged(layout_b, tiled_mma_pv, pv, v_iters, self.v_ring_stages)
        v_layout = cute.logical_divide(v_layout, (None, None, None, (self.iterations_pv_n, None)))

        def query_tma(tensor, layout, tiler):
            smem = cute.select(layout, mode=[0, 1, 2])
            op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            return cute.nvgpu.make_tiled_tma_atom_A(
                op, tensor, smem, tiler, tiled_mma_qk, cta_layout_vmnk.shape
            )

        tma_atom_q_latent, tma_q = query_tma(q_latent, q_layout, qk)
        tma_atom_q_rope, tma_qr = query_tma(q_rope, qr_layout, rope)
        self.tma_copy_q_bytes = (
            cute.size_in_bytes(dtype, q_layout) + cute.size_in_bytes(dtype, qr_layout)
        ) * cute.size(tiled_mma_qk.thr_id.shape)
        params, grid = self._compute_grid(
            batch, q_tiles, split_kv, self.cluster_shape_mnk, self.max_active_clusters, True
        )
        if cutlass.const_expr(self.sc_helpers or self.stream_k):
            grid = (2 * self.max_active_clusters, 1, 1)
        kc_bytes = cute.cosize(k_layout)
        assert not self.split_combine or kc_bytes >= self._split_combine_ring_bytes()

        def aligned(layout):
            return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], 1024]

        @cute.struct
        class SplitKVKernelSharedStorage:
            load_q_bar: cute.struct.MemRange[Int64, self.load_q_stage * 2]
            load_k_bar: cute.struct.MemRange[Int64, self.load_k_stage * 2]
            load_v_bar: cute.struct.MemRange[Int64, self.load_v_stage * 2]
            load_k_peer_bar: cute.struct.MemRange[Int64, self.load_k_stage]
            load_v_peer_bar: cute.struct.MemRange[Int64, self.load_v_stage]
            kv_rope_bar: cute.struct.MemRange[Int64, self.k_ring_stages * 2]
            mma_s_bar: cute.struct.MemRange[Int64, self.mma_s_stage * 2]
            p_mma_bar: cute.struct.MemRange[Int64, self.p_mma_stage * 2]
            p_cor_bar: cute.struct.MemRange[Int64, self.p_cor_stage * 2]
            mma_o_bar: cute.struct.MemRange[Int64, self.mma_o_stage * 2]
            smem_p: aligned(p_layout)
            smem_kc_latent: aligned(k_layout)
            smem_kc_rope: aligned(kr_layout)
            smem_q_latent: aligned(q_layout)
            smem_q_rope: aligned(qr_layout)
            smem_vc: aligned(v_layout)
            softmax_exchange: cute.struct.MemRange[self.acc_dtype, 2 * self.group_threads]
            epilogue_exchange: cute.struct.MemRange[self.acc_dtype, self.group_threads]
            sk_share: cute.struct.MemRange[Int32, self.SK_SHARE_WORDS]
            tmem_dealloc_bar: Int64
            tmem_holding_buf: Int32

        layouts = (q_layout, qr_layout, k_layout, kr_layout, p_layout, v_layout)
        split_kv_kernel = self.attend_only_kernel(
            (tiled_mma_qk, tiled_mma_pv), (tma_atom_q_latent, tma_q, tma_atom_q_rope, tma_qr),
            kv_pool, (o, lse, acc_o, acc_lse), split_kv, cache_seqs,
            softmax_scale * LOG2_E, output_scale, layouts, cta_layout_vmnk, params,
            (attn_lens, lists, states), q_latent.iterator.toint(), helper_word,
            SplitKVKernelSharedStorage,
        )  # fmt: skip
        split_kv_kernel.launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.launch_cluster_mnk,
            smem=SplitKVKernelSharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.pdl,
        )
        if cutlass.const_expr(acc_o is not None and not self.stream_k and not self.split_combine):
            reduction_kernel = self.reduction_kernel(
                o_unpacked, lse_unpacked, acc_o, acc_lse, split_kv, cache_seqs, None, None, None
            )
            reduction_kernel.launch(
                grid=(o_unpacked.shape[0] * self.reducer_d_tiles, self.seq_len_q, batch),
                block=[self.group_threads, 1, 1],
                smem=self.reducer_max_splits * self.acc_dtype.width // 8,
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )

    @cute.kernel
    def attend_only_kernel(
        self, mmas: tuple, query_tma: tuple, mKV: cute.Tensor, outputs: tuple,
        split_kv: Int32, cache_seqs: cute.Tensor,
        softmax_scale_log2: Float32, output_scale: Float32,
        layouts: tuple, cta_layout_vmnk: cute.Layout, params: MLAStaticTileSchedulerParams,
        selection: tuple, q_base: Int64, helper_word: Int32, SharedStorage: cutlass.Constexpr,
    ) -> None:  # fmt: skip
        """Warp-specialized QK, PV, softmax and correction over a common tile schedule."""
        tiled_mma_qk, tiled_mma_pv = mmas
        tma_atom_q_latent, mQL, tma_atom_q_rope, mQR = query_tma
        mO, mLSE, mAccO, mAccLSE = outputs
        mAttnLens, mLists, mStates = selection
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        (tidx, _, _) = cute.arch.thread_idx()
        (bidx, _, _) = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        if warp_idx == self.mma_qk_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q_latent)
            cpasync.prefetch_descriptor(tma_atom_q_rope)
        storage = utils.SmemAllocator().allocate(SharedStorage)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.mma_pv_warp_id,
            is_two_cta=self.use_2cta_instrs,
            num_allocated_columns=cute.arch.get_max_tmem_alloc_cols("sm_100"),
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_bar,
        )
        kv_base = mKV.iterator.toint()

        # Both CTAs participate in each MMA. One warpgroup per CTA consumes
        # each score tile and produces its probabilities and correction factors.
        issuer = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.group_threads)
        pair = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.group_threads)

        def make_pipe(kind, bar, stages, producer, consumer, **kwargs):
            return kind.create(
                barrier_storage=bar.data_ptr(),
                num_stages=stages,
                producer_group=producer,
                consumer_group=consumer,
                defer_sync=True,
                cta_layout_vmnk=cta_layout_vmnk,
                **kwargs,
            )

        layout = cta_layout_vmnk
        load_q_pipeline = make_pipe(
            pipeline.PipelineTmaUmma,
            storage.load_q_bar,
            self.load_q_stage,
            issuer,
            issuer,
            tx_count=self.tma_copy_q_bytes,
        )
        load_k_pipeline = self._kv_pipeline(
            storage.load_k_bar.data_ptr(), layout, self.load_k_stage
        )
        load_v_pipeline = self._kv_pipeline(
            storage.load_v_bar.data_ptr(), layout, self.load_v_stage, is_v=True
        )
        kv_rope_pipeline = None
        if cutlass.const_expr(self.kv_rope_ring):
            kv_rope_pipeline = self._kv_pipeline(
                storage.kv_rope_bar.data_ptr(), layout, self.k_ring_stages
            )
        peer = (pipeline.PipelineOp.AsyncThread, issuer)
        barriers = pipeline.MbarrierArray
        load_k_peer = barriers(storage.load_k_peer_bar.data_ptr(), self.load_k_stage, peer)
        load_v_peer = barriers(storage.load_v_peer_bar.data_ptr(), self.load_v_stage, peer)
        mma_out, mma_in = pipeline.PipelineUmmaAsync, pipeline.PipelineAsyncUmma
        mma_s_pipeline = make_pipe(mma_out, storage.mma_s_bar, self.mma_s_stage, issuer, pair)
        mma_o_pipeline = make_pipe(mma_out, storage.mma_o_bar, self.mma_o_stage, issuer, pair)
        p_mma_pipeline = make_pipe(mma_in, storage.p_mma_bar, self.p_mma_stage, pair, issuer)
        p_cor_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.p_cor_bar.data_ptr(),
            num_stages=self.p_cor_stage,
            producer_group=group,
            consumer_group=group,
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=self.launch_cluster_mnk, is_relaxed=True)
        q_layout, qr_layout, k_layout, kr_layout, p_layout, v_layout = layouts
        sQ = storage.smem_q_latent.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sQ_rope = storage.smem_q_rope.get_tensor(qr_layout.outer, swizzle=qr_layout.inner)
        sKC = storage.smem_kc_latent.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sKC_rope = storage.smem_kc_rope.get_tensor(kr_layout.outer, swizzle=kr_layout.inner)
        sVC = storage.smem_vc.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sP = storage.smem_p.get_tensor(p_layout.outer, swizzle=p_layout.inner)
        softmax_exchange = storage.softmax_exchange.get_tensor(
            cute.make_layout(2 * self.group_threads)
        )
        epilogue_exchange = storage.epilogue_exchange.get_tensor(
            cute.make_layout(self.group_threads)
        )

        rows = SimpleNamespace(
            states_base=mStates.iterator.toint(), states=mStates,
            lists_base=mLists.iterator.toint(), lens=mAttnLens, sc_word=helper_word,
            sk_pre=storage.sk_share.get_tensor(cute.make_layout(self.SK_SHARE_WORDS)),
        )  # fmt: skip
        sKC_addr = Int32(storage.smem_kc_latent.data_ptr().toint())
        sKR_addr = Int32(storage.smem_kc_rope.data_ptr().toint())
        sVC_addr = Int32(storage.smem_vc.data_ptr().toint())
        query = SimpleNamespace(
            tiled_mma_qk=tiled_mma_qk, load_q_pipeline=load_q_pipeline,
            tma_atom_q_latent=tma_atom_q_latent, tma_atom_q_rope=tma_atom_q_rope,
            mQL=mQL, mQR=mQR, sQ=sQ, sQ_rope=sQ_rope,
        )  # fmt: skip
        rope_empty = None
        if cutlass.const_expr(self.kv_rope_ring):
            rope_empty = kv_rope_pipeline.sync_object_empty.get_barrier(0)
        kv = SimpleNamespace(
            kv_base=kv_base, q_base=q_base, cta=bidx % 2, rope_empty=rope_empty,
            sKC_addr=sKC_addr, sKR_addr=sKR_addr, sVC_addr=sVC_addr,
            lists_base=rows.lists_base, states_base=rows.states_base,
            load_k_pipeline=load_k_pipeline, load_v_pipeline=load_v_pipeline,
        )  # fmt: skip
        Producer = pipeline.PipelineUserType.Producer
        Consumer = pipeline.PipelineUserType.Consumer
        make_state = pipeline.make_pipeline_state
        pipeline_init_wait(cluster_shape_mn=self.launch_cluster_mnk)
        if warp_idx == self.mma_pv_warp_id:
            cute.arch.alloc_tmem(
                cute.arch.get_max_tmem_alloc_cols("sm_100"),
                storage.tmem_holding_buf,
                is_two_cta=self.use_2cta_instrs,
            )
        # Lengths are available at launch. Counts and lists depend on the producer.
        if cutlass.const_expr(self.stream_k and not self.sk_kept):
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                if cutlass.const_expr(self.sk_share_regs):
                    zero = Int32(0)
                    (pre0, pre1, pre2, pre3, pre4) = (zero, zero, zero, zero, zero)
                    if rows.lens.shape[0] <= 32 * self.SK_TABLE_LANE_ROWS:
                        (pre0, pre1, pre2, pre3, pre4) = self._attn_range(
                            rows.lens, bidx // 2, clusters_k, self._row_table(rows.lens)
                        )
                    else:
                        (pre0, pre1, pre2, pre3, pre4) = self._attn_range(
                            rows.lens, bidx // 2, clusters_k
                        )
                    pre = (pre0, pre1, pre2, pre3, pre4)
                else:
                    pre = self._attn_range(rows.lens, bidx // 2, clusters_k)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
        cute.arch.barrier()

        if cutlass.const_expr(self.pdl):
            if cutlass.const_expr(self.attend_q_early):
                if warp_idx == self.mma_qk_warp_id:
                    first_tile = self._attn_scheduler(params, rows).get_current_work()
                    if first_tile.is_valid_tile:
                        state = make_state(Producer, self.load_q_stage)
                        self._issue_unit_q(first_tile.tile_idx, query, state)
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.sc_helpers):
                # Clear the other epoch's pair of counters for the next shared layer.
                if bidx == cute.arch.grid_dim()[0] - 1 and warp_idx == 0:
                    other = self.SC_HELPER_WORD + self.SC_HELPER_ALT_WORD - rows.sc_word
                    for r in cutlass.range(cute.arch.lane_idx(), mStates.shape[0], 32):
                        zero = Int32(0)
                        st_global_i32(self._state_addr(rows.states_base, r) + other * 4, zero)
                        st_global_i32(self._state_addr(rows.states_base, r) + (other + 1) * 4, zero)
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.stream_k and self.sk_kept):
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                table = self._kept_table(rows)
                pre = self._attn_range(rows.lens, bidx // 2, clusters_k, table)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
            cute.arch.barrier()

        # All roles walk the same tiles, each advancing its own pipeline state.
        if warp_idx == self.load_tma_k_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            k_write = self._k_ring_state(Producer)
            if cutlass.const_expr(self.q_by_k_loader):
                q_write = make_state(Producer, self.load_q_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            # Look one unit ahead so the K loader can prefetch the next Q.
            ahead = self._attn_scheduler(params, rows)
            ahead.advance_to_next_work()
            while tile.is_valid_tile:
                nxt = ahead.get_current_work()
                next_row = Int32(-1)
                if nxt.is_valid_tile:
                    next_row = nxt.tile_idx[2]
                start, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                if count > 0:
                    if cutlass.const_expr(self.q_by_k_loader):
                        self._issue_unit_q(tile.tile_idx, query, q_write)
                        q_write.advance()
                    k_write = self._load_keys(kv, tile.tile_idx[2], start, count, k_write, next_row)
                sched.advance_to_next_work()
                ahead.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.q_by_k_loader):
                load_q_pipeline.producer_tail(q_write)
            load_k_pipeline.producer_tail(k_write)

        if warp_idx == self.load_tma_v_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            v_write = make_state(Producer, self.load_v_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            if cutlass.const_expr(self.kv_inplace):
                v_write = self.gather_peer_v(kv, rows, split_kv, cache_seqs, sched, tile, v_write)
            else:
                k_full = make_state(Consumer, self.load_k_stage)
                v_full = make_state(Consumer, self.load_v_stage)
                while tile.is_valid_tile:
                    _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                    if count > 0:
                        common = SimpleNamespace(
                            blk_coord=tile.tile_idx,
                            load_k_pipeline=load_k_pipeline,
                            load_v_pipeline=load_v_pipeline,
                        )
                        v_write, k_full, v_full = self.load_tma_v(
                            common, kv, count, v_write, k_full, v_full
                        )
                    sched.advance_to_next_work()
                    tile = sched.get_current_work()
            load_v_pipeline.producer_tail(v_write)

        # The leader issues both MMAs. Its peer forwards stage completion.
        if warp_idx == self.mma_qk_warp_id:
            cute.arch.setmaxregister_decrease(self.qk_warp_reg_num)
            tmem.wait_for_alloc()
            common = SimpleNamespace(
                load_q_pipeline=load_q_pipeline, load_k_pipeline=load_k_pipeline,
                load_v_pipeline=load_v_pipeline, kv_rope_pipeline=kv_rope_pipeline,
                load_k_peer=load_k_peer, tmem_ptr=tmem.retrieve_ptr(self.acc_dtype),
                is_leader_cta=is_leader_cta,
            )  # fmt: skip
            q_write = make_state(Producer, self.load_q_stage)
            q_read = make_state(Consumer, self.load_q_stage)
            k_read = self._k_ring_state(Consumer)
            s_write = make_state(Producer, self.mma_s_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            q_done = Int32(0)
            if cutlass.const_expr(self.attend_q_early):
                if tile.is_valid_tile:
                    q_done = Int32(1)
                    q_write.advance()
            while tile.is_valid_tile:
                if cutlass.const_expr(self.q_first):
                    if q_done == 0:
                        self._issue_unit_q(tile.tile_idx, query, q_write)
                        q_write.advance()
                _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                if count > 0:
                    qk = SimpleNamespace(
                        mma_s_pipeline=mma_s_pipeline, sVC_addr=sVC_addr,
                        sQ=sQ, sQ_rope=sQ_rope, sKC=sKC, sKC_rope=sKC_rope,
                    )  # fmt: skip
                    if cutlass.const_expr(not self.q_by_k_loader and not self.q_first):
                        if q_done == 0:
                            self._issue_unit_q(tile.tile_idx, query, q_write)
                            q_write.advance()
                    tiled_mma_qk, q_read, k_read, s_write = self.mma(
                        common, qk, count, tiled_mma_qk, q_read, k_read, s_write
                    )
                elif cutlass.const_expr(self.q_first or self.attend_q_early):
                    # Even an empty split must retire an already issued Q load.
                    if is_leader_cta and (q_done != 0 or self.q_first):
                        load_q_pipeline.consumer_wait(q_read)
                        load_q_pipeline.consumer_release(q_read)
                        q_read.advance()
                q_done = Int32(0)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            mma_s_pipeline.producer_tail(s_write)
            if cutlass.const_expr(not self.q_by_k_loader):
                load_q_pipeline.producer_tail(q_write)

        if warp_idx == self.mma_pv_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            common = SimpleNamespace(
                load_v_pipeline=load_v_pipeline, load_k_pipeline=load_k_pipeline,
                load_v_peer=load_v_peer, tmem_ptr=tmem_ptr,
                is_leader_cta=is_leader_cta, L=self.latent_dim,
            )  # fmt: skip
            v_read = make_state(Consumer, self.load_v_stage)
            p_read = make_state(Consumer, self.p_mma_stage)
            o_write = make_state(Producer, self.mma_o_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            while tile.is_valid_tile:
                _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                if count > 0:
                    pv = SimpleNamespace(
                        p_mma_pipeline=p_mma_pipeline, mma_o_pipeline=mma_o_pipeline,
                        sP=sP, sVC=sVC, sKC_addr=sKC_addr, sVC_addr=sVC_addr,
                    )  # fmt: skip
                    tiled_mma_pv, v_read, p_read, o_write = self.mma_pv_warp_body(
                        common, pv, count, tiled_mma_pv, v_read, p_read, o_write
                    )
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            mma_o_pipeline.producer_tail(o_write)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # The softmax groups alternate tiles. The second starts one stage later.
        second = warp_idx >= self.second_compute_warp_ids[0]
        if warp_idx <= self.compute_warp_ids[-1] or second:
            self._take_regs(self.softmax_reg_num)
            s_read = make_state(Consumer, self.mma_s_stage)
            p_write = make_state(Producer, self.p_mma_stage)
            cor_write = make_state(Producer, self.p_cor_stage)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            if second:
                s_read.advance()
                p_write.advance()
                cor_write.advance()
            softmax = SimpleNamespace(
                tiled_mma_qk=tiled_mma_qk,
                sP=sP,
                mma_s_pipeline=mma_s_pipeline,
                p_mma_pipeline=p_mma_pipeline,
                softmax_scale_log2=softmax_scale_log2,
            )
            while self._softmax_unit(tile, warp_idx):
                coord = tile.tile_idx
                start, count = self._tile_range(rows, coord, sched, split_kv, cache_seqs)
                if count > 0:
                    total = self._row_total(rows, coord[2])
                    keys = self._tile_count(total) * self.mma_qk_tiler[1]
                    if cutlass.const_expr(self.stream_k):
                        keys = (start + count) * self.mma_qk_tiler[1]
                    common = SimpleNamespace(
                        blk_coord=coord, smem_exchange=softmax_exchange,
                        mAccO=None if cutlass.const_expr(self.stream_k) else mAccO,
                        K=keys, kv_bounds=None, q_len=Int32(1), total=total,
                        tmem_ptr=tmem_ptr, tidx=tidx, p_cor_pipeline=p_cor_pipeline,
                        list_base=self._list_addr(rows.lists_base, coord[2] * self.attn_mult),
                    )  # fmt: skip
                    args = (common, softmax, start, count, s_read, p_write, cor_write)
                    if cutlass.const_expr(self.one_softmax):
                        s_read, p_write, cor_write = self._compute_one(*args)
                    else:
                        s_read, p_write, cor_write = self.compute(*args, second)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                local = warp_idx + len(self.correction_warp_ids)
                if second:
                    local = warp_idx - self.second_compute_warp_ids[0] + 2 * self.num_compute_warps
                self._sc_helpers_role(params, rows, mAccO, mAccLSE, mO, split_kv, local)

        # Correction warps rescale O and write complete rows or split partials.
        if warp_idx >= self.correction_warp_ids[0] and warp_idx <= self.correction_warp_ids[-1]:
            self._take_regs(self.correction_reg_num)
            cor_read = make_state(Consumer, self.p_cor_stage)
            o_read = make_state(Consumer, self.mma_o_stage)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            share = rows.sk_pre if cutlass.const_expr(self.stream_k) else None
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            epilogue = SimpleNamespace(
                output_scale=output_scale,
                softmax_scale_log2=softmax_scale_log2,
                mAccLSE=mAccLSE,
                mLSE=mLSE,
            )
            while tile.is_valid_tile:
                coord = tile.tile_idx
                _, count = self._tile_range(rows, coord, sched, split_kv, cache_seqs)
                if count > 0:
                    if cutlass.const_expr(self.stream_k):
                        self._sk_arrive(rows.states_base, sched, share, tidx)
                    common = SimpleNamespace(
                        blk_coord=coord, split_kv=split_kv, sched=sched, sk_share=share,
                        states_base=rows.states_base, sc_word=rows.sc_word,
                        smem_exchange=epilogue_exchange, mAccO=mAccO, mO=mO,
                        K=self._tile_count(self._row_total(rows, coord[2])) * self.mma_qk_tiler[1],
                        kv_bounds=None, q_begin=Int32(0), L=self.latent_dim,
                        H=self.get_valid_q_rows(coord[1]), tmem_ptr=tmem_ptr, tidx=tidx,
                        tiled_mma_pv=tiled_mma_pv, p_cor_pipeline=p_cor_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        ring=sKC_addr, vring=storage.smem_vc.data_ptr(),
                    )  # fmt: skip
                    cor_read, o_read = self.correction(common, epilogue, count, cor_read, o_read)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                local = warp_idx - self.correction_warp_ids[0]
                self._sc_helpers_role(params, rows, mAccO, mAccLSE, mO, split_kv, local)


def _split_count(
    ta: int, ha: int, n_tiles: int, max_clusters: int, pair_rows: bool, combine_heads: bool
) -> int:
    """Fill a wave while keeping tiny batches eligible for deferred combine."""
    if combine_heads and ta * FloodgateFusedDecodeFP8.SC_MAX_SPLITS <= max_clusters:
        splits = min(max_clusters // ta, FloodgateFusedDecodeFP8.SC_MAX_SPLITS, n_tiles // 2)
    else:
        min_tiles = 3 if not pair_rows and 128 < ta * ha <= 256 else 4
        splits = min(max_clusters // ta, 32, n_tiles // min_tiles)
    if pair_rows:
        default = PAIR_MAX_SPLITS if ta >= 2 else 0
        pair_max = int(os.environ.get("TRTLLM_FLOODGATE_PAIR_MAX_SPLITS", default))
        if pair_max > 0:
            splits = min(splits, pair_max)
    per_split = math.ceil(n_tiles / max(1, splits))
    return math.ceil(n_tiles / per_split)


def _enabled(value: bool | None, name: str, default: bool = True) -> bool:
    if value is not None:
        return value
    return os.environ.get("TRTLLM_FLOODGATE_" + name, "1" if default else "0") == "1"


class VarlenSparseMlaDecodeRunner:
    """Cache and launch the attention kernel for each static decode configuration."""

    kernel_cache: dict[tuple, Callable] = {}
    switches: dict[str, object] = {}
    _max_clusters: int | None = None
    _consts: dict[object, torch.Tensor] = {}
    deferred_split: SimpleNamespace | None = None

    @classmethod
    def cta_pairs(cls) -> int:
        """Return the maximum number of resident two-CTA clusters."""
        if cls._max_clusters is None:
            cls._max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        return cls._max_clusters

    @staticmethod
    def scratch(t: int, k_cap: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate INT32 indices [T, k_cap] and row states [T, STATE_WORDS]."""
        return (
            torch.empty(t, k_cap, dtype=torch.int32, device=device),
            torch.empty(t, STATE_WORDS, dtype=torch.int32, device=device),
        )

    @classmethod
    def _row_buffer(cls, name: str, t: int, tail: tuple, dtype, device) -> torch.Tensor:
        """Bucket scratch by power of two so warmed graph captures allocate nothing."""
        rows = 1 << (t - 1).bit_length()
        key = (name, rows, tail, dtype, device)
        if key not in cls._consts:
            cls._consts[key] = torch.zeros((rows,) + tail, dtype=dtype, device=device)
        return cls._consts[key][:t]

    @classmethod
    def run(
        cls, q: torch.Tensor, kv_pool: torch.Tensor, mla_block_table: torch.Tensor,
        idx_q: torch.Tensor, idx_w: torch.Tensor, gates: torch.Tensor | None,
        idx_kv: torch.Tensor, idx_block_table: torch.Tensor, ctx_lens: torch.Tensor,
        out: torch.Tensor, softmax_scale: float, k_cap: int, output_scale: float = 1.0,
        lists: torch.Tensor | None = None, states: torch.Tensor | None = None, *,
        sample_stride: int = 0, topk: int = 2048, split_kv: int | None = None,
        workspace: torch.Tensor | None = None, max_clusters: int | None = None,
        reg_nums: tuple = (144, 152, 48), stream_k: bool | None = None,
        rows_per_request: int = 1, scan_rows: int = 0, attend_only: bool = False,
        rescale_threshold: float = 4.0, p_exp_offset: float = 4.0,
        pair_rows: bool | None = None, kv_inplace: bool | None = None,
        kv_stages: int | None = None, umma_ptx: bool | None = None, pdl: bool = False,
        split_combine: bool | None = None, split_combine_tmem: bool | None = None,
        sk_share_regs: bool | None = None, sk_kept: bool | None = None,
        pair_mask_fold: bool | None = None, split_combine_lean: bool | None = None,
        q_first: bool | None = None, split_combine_helpers: bool | None = None,
        split_combine_defer: bool = False, split_combine_compact: bool | None = None,
        sc_helper_group: int | None = None, split_combine_64: bool | None = None,
        attend_epoch: int = 0, attend_helpers: bool | None = None, attend_q_early: bool = False,
        plan_keys: int | None = None, one_softmax: bool | None = None,
        rope_carry: bool | None = None, k_v_first: bool | None = None, **_legacy,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Attend to the selected KV pool rows and return the input lists and states.

        FP8 q [T, H, 576] and kv_pool [pool_rows, 576] produce BF16 or FP16
        out [T, H, 512]. INT32 lists [T, k_cap] hold global pool indices and
        states [T, 288] hold their counts in column zero. ctx_lens [T] gives
        the causal lengths for planning. The indexer arguments are accepted
        for compatibility and stay on the host side of the launch.

        When deferred_split is set, the caller combines its BF16 partials
        and FP32 log-sum-exp values in the V projection instead of reading out.
        """
        assert attend_only, "Expected precomputed lists for attend_only"
        t, h, d = q.shape
        max_clusters = max_clusters or cls.cta_pairs()
        assert d == kv_pool.shape[1] == _LATENT + _ROPE
        assert h <= 128 and h % 16 == 0, "up to 128 heads (an MMA tile's rows), a multiple of 16"
        assert t % rows_per_request == 0
        assert mla_block_table.shape[0] * rows_per_request >= t
        assert idx_block_table.shape[0] * rows_per_request >= t
        assert lists is not None and lists.shape == (t, k_cap)
        assert states is not None and states.shape == (t, STATE_WORDS)
        group_rows = max(scan_rows, 1)
        if sample_stride and not scan_rows:
            group_rows = 2 if rows_per_request % 2 == 0 else rows_per_request
        assert rows_per_request % group_rows == 0
        can_pair = group_rows in (2, 4) and 2 * h <= 128
        pair_rows = can_pair if pair_rows is None else pair_rows
        assert not pair_rows or can_pair
        ta, ha = (t // 2, 2 * h) if pair_rows else (t, h)
        real_topk, topk = topk, plan_keys or topk
        n_tiles = (plan_keys or k_cap) // 128 * (2 if pair_rows else 1)

        # Stream-K balances incomplete waves when the cuts add no extra work units.
        kernel_cls = FloodgateFusedDecodeFP8
        fits = ta <= 32 * kernel_cls.SK_TABLE_LANE_ROWS
        mode = os.environ.get("TRTLLM_FLOODGATE_SK_KEPT", "auto")
        if sk_kept is None and mode not in ("0", "1", "auto"):
            raise ValueError(f"TRTLLM_FLOODGATE_SK_KEPT must be auto, 0 or 1, got {mode}")
        auto = sk_kept is None and mode == "auto" and split_kv is None
        auto_pair = auto and pair_rows and not sample_stride and fits
        sk_kept = mode == "1" if sk_kept is None else sk_kept
        if auto_pair and k_cap > topk and ta >= 2 * max_clusters:
            sk_kept = True
            if stream_k is None:
                stream_k = True
        if stream_k is None:
            ask = os.environ.get("TRTLLM_FLOODGATE_ATTEND_SK", "auto")
            stream_k = ask != "0" and split_kv is None and ta > max_clusters
            if stream_k and ask not in ("1", "kept"):
                waves = ta / max_clusters
                stream_k = math.ceil(waves) - waves >= 0.5
                if stream_k and not pair_rows:
                    plan = kernel_cls.sk_plan_max(real_topk if fits else topk, False, n_tiles)
                    units = kernel_cls.sk_max_units(ta, max_clusters, plan)
                    stream_k = (rows_per_request == 1 or waves <= 8) and units <= math.ceil(waves)
                sk_kept = sk_kept or mode == "auto"
            sk_kept = sk_kept or ask == "kept"
        if auto_pair and k_cap <= topk and ta >= 3 * max_clusters:
            sk_kept = True
        sk_kept = sk_kept and stream_k and fits

        split_combine_64 = _enabled(split_combine_64, "SC_64")
        combine_heads = ha > 64 or (bool(split_combine_64) and ha == 64)
        if stream_k:
            split_kv = 1
        elif split_kv is None:
            split_kv = _split_count(ta, ha, n_tiles, max_clusters, pair_rows, combine_heads)
        assert p_exp_offset >= 0 and p_exp_offset + rescale_threshold <= math.log2(448), (
            "P up to 2 ** (p_exp_offset + rescale_threshold) must fit FP8"
        )
        kv_inplace = _enabled(kv_inplace, "KV_INPLACE", n_tiles > 2 * split_kv)
        if umma_ptx is None:
            umma_ptx = kv_inplace or not (
                h == 128 and (rows_per_request == 1 and 2 <= split_kv <= 3 or ta >= 512)
            )
        kv_inplace = kv_inplace and bool(umma_ptx)
        if kv_stages is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_KV_STAGES", "auto")
            kv_stages = (5 if split_kv == 1 else 4) if mode == "auto" else int(mode)
        fits_wave = ta * split_kv <= max_clusters
        can_combine = combine_heads and fits_wave and 1 < split_kv <= kernel_cls.SC_MAX_SPLITS
        split_combine = can_combine and (split_combine is None or bool(split_combine))
        tmem = split_combine and split_kv == 2 and _enabled(split_combine_tmem, "SC_TMEM")
        lean = split_combine and _enabled(split_combine_lean, "SC_LEAN")
        defer = split_combine_defer and lean and not tmem
        compact = tmem and _enabled(split_combine_compact, "SC_COMPACT")

        idle_ctas = 2 * max_clusters - 2 * ta * split_kv
        helper_tasks = ta * (2 if ha > 64 else 1) * (_LATENT // 16) * 2
        enough_idle = helper_tasks <= SC_HELPERS_MAX_TASKS_PER_CTA * idle_ctas
        helpers = (
            attend_epoch > 0
            and lean
            and not (defer or tmem)
            and idle_ctas >= SC_HELPERS_MIN_IDLE
            and _enabled(attend_helpers, "ATTEND_HELPERS")
            and _enabled(split_combine_helpers, "SC_HELPERS", enough_idle)
        )
        # Epoch parity is dynamic so subsequent shared layers reuse the compiled kernel.
        words = (kernel_cls.SC_HELPER_WORD, kernel_cls.SC_HELPER_ALT_WORD)
        helper_word = words[attend_epoch % 2]
        if sc_helper_group is None:
            default = SC_HELPER_GROUP if split_kv <= SC_HELPER_GROUP else kernel_cls.SC_MAX_SPLITS
            sc_helper_group = int(os.environ.get("TRTLLM_FLOODGATE_SC_HELPER_GROUP") or default)
        sc_helper_group = min(max(sc_helper_group, 1), kernel_cls.SC_MAX_SPLITS)

        q_by_k_loader = group_rows == 4 and not (pair_rows or stream_k) and ta <= 2 * max_clusters
        q_first = split_kv == 1 and not (stream_k or q_by_k_loader) and _enabled(q_first, "Q_FIRST")
        attend_q_early = bool(attend_q_early) and pdl and not sk_kept and not q_by_k_loader
        rope_ring = kv_inplace and kv_stages == 5
        pair_mask_fold = pair_rows and _enabled(pair_mask_fold, "PAIR_MASK_FOLD")
        config = dict(
            max_active_clusters=max_clusters, k_cap=k_cap, num_heads=ha, topk=topk,
            reg_nums=reg_nums, rescale_threshold=rescale_threshold, p_exp_offset=p_exp_offset,
            pair_rows=pair_rows, pair_mask_fold=pair_mask_fold,
            stream_k=stream_k, sk_kept=sk_kept,
            sk_share_regs=stream_k and _enabled(sk_share_regs, "SK_SHARE_REGS"),
            kv_inplace=kv_inplace, kv_stages=kv_stages, umma_ptx=umma_ptx,
            rope_carry=rope_ring and _enabled(rope_carry, "ROPE_CARRY", False),
            k_v_first=rope_ring and _enabled(k_v_first, "K_V_FIRST", False),
            one_softmax=_enabled(one_softmax, "ONE_SOFTMAX", False),
            q_by_k_loader=q_by_k_loader, q_first=q_first, pdl=pdl, attend_q_early=attend_q_early,
            split_combine=split_combine, split_combine_tmem=tmem,
            sc_lean=lean, sc_defer=defer, sc_compact=compact,
            sc_helpers=helpers, sc_helper_group=sc_helper_group,
        )  # fmt: skip
        cls.switches = config

        ws = None
        if stream_k:
            ws_key = ("stream_k", q.device, max_clusters)
            if ws_key not in cls._consts:
                cls._consts[ws_key] = torch.zeros(
                    2 * max_clusters * 128 * (_LATENT + 1) * 4, dtype=torch.uint8, device=q.device
                )
            ws = cls._consts[ws_key]
        elif split_kv > 1:
            need = kernel_cls.get_workspace_size(ha, 1, _LATENT, ta, split_kv, Float32)
            if workspace is None or workspace.numel() < need:
                size = kernel_cls.get_workspace_size(
                    ha, 1, _LATENT, 1, max(max_clusters, 2), Float32
                )
                ws_key = ("split_kv", max(need, size), q.device)
                if ws_key not in cls._consts:
                    cls._consts[ws_key] = torch.empty(
                        max(need, size), dtype=torch.uint8, device=q.device
                    )
                workspace = cls._consts[ws_key]
            assert workspace.numel() >= need
            ws = workspace[:need]
        cls.deferred_split = None
        if defer:
            cls.deferred_split = SimpleNamespace(
                workspace=ws,
                split_kv=split_kv,
                rows=t,
                heads=h,
                slot_heads=64 if pair_rows else 128,
                lse_off=ta * max(ha, 128) * split_kv * _LATENT * 4,
            )
        q4 = q.view(ta, 1, ha, d)
        q_latent = q4[..., :_LATENT].permute(2, 3, 1, 0)
        q_rope = q4[..., _LATENT:].permute(2, 3, 1, 0)
        o4 = out.view(ta, 1, ha, _LATENT).permute(2, 3, 1, 0)
        lse = cls._row_buffer("lse", ta, (1, ha), torch.float32, q.device).permute(2, 1, 0)
        cache_seqs = cls._row_buffer("cache_seqs", ta, (), torch.int32, q.device)
        attn_lens = ctx_lens[1::2] if pair_rows else ctx_lens
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        key = (tuple(config.items()), split_kv > 1, out.dtype)
        if key not in cls.kernel_cache:
            kernel = kernel_cls(**config)

            def dyn(x: torch.Tensor, lead: int | None = None, *, align: int = 16) -> cute.Tensor:
                tensor = cute.runtime.from_dlpack(x, assumed_align=align)
                return tensor.mark_layout_dynamic(leading_dim=lead)

            output = dyn(o4, 1).mark_compact_shape_dynamic(
                mode=1, stride_order=(3, 2, 0, 1), divisibility=8
            )
            args = (
                dyn(q_latent, 1), dyn(q_rope, 1), dyn(kv_pool, 1), output, dyn(lse, 0),
                dyn(ws, align=32) if ws is not None else None, split_kv, dyn(cache_seqs, 0),
                dyn(attn_lens, align=4), dyn(lists, 1), dyn(states, 1),
                Float32(softmax_scale), Float32(output_scale), Int32(helper_word), stream,
            )  # fmt: skip
            cls.kernel_cache[key] = cute.compile(kernel, *args, options="--opt-level 2")
        cls.kernel_cache[key](
            q_latent, q_rope, kv_pool, o4, lse, ws, split_kv, cache_seqs,
            attn_lens, lists, states, softmax_scale, output_scale, helper_word, stream,
        )  # fmt: skip
        return lists, states
