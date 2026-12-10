# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Floodgate DSA decode: indexer scan + sampled gate + FP8 sparse MLA in one kernel (K3).

:class:`FloodgateFusedDecodeFP8` runs the variable-length sparse MLA decode kernel (K2,
:class:`FloodgateSparseMlaDecodeFP8`) after an index-K scan that selects each row's keys, in one
launch. Each query row (one per request, ``seq_len_q == 1``) keeps every key whose indexer score
is at or above its gate (``gates[row]``, from the sampled-threshold sample pass; ``-inf`` keeps
all).

Every CTA pair (cluster) first scans, then attends:

* Scan. All rows' pair steps, in row order, are cut into equal contiguous slices, one per
  cluster (see :meth:`FloodgateFusedDecodeFP8._scan_range`), and a slice into items of at most
  ``chunk_steps`` steps of one row. Pair step ``j`` of a row scores its 128-key index tiles
  ``2 j`` (CTA 0) and ``2 j + 1`` (CTA 1) of the paged indexer K cache. The scan runs on K2's
  own warps before their attention roles, in buffers that alias K2's K / V / P buffers:
  K2's K loader warp walks the slice, publishes each item in a shared-memory slot (row, first
  step, steps, length, gate) and loads the item's query half and head weights, the index-K
  tiles and the key scales (TMA; the next item's block ids are loaded while this item's tiles
  go out); K2's QK MMA warp in the leader CTA issues one 2-CTA
  scoring MMA per pair step (both CTAs' tiles x all heads, fp16 accumulation, as in K1P), so
  each CTA's accumulator holds its own keys; three groups of four warps (the correction warps
  and both softmax warpgroups) take the steps in turn and compute the scores (ReLU, weighted
  head sum, key scale), compare them with the gate and pass each step's 128-bit keep mask to
  K2's V loader warp, which appends the kept keys' KV-pool rows to the row's list,
  ``lists[row]``. The list warps of both CTAs of every cluster that scans the row reserve list
  slots by adding to the row's count ``states[row, 0]``, write the KV-pool rows and count their
  items' steps in ``states[row, 1]`` with release order; a list is read only after its row's
  steps are all counted (acquire), so the lists need no clearing.
* In-kernel gates (``sample_stride`` 4 / 8, ``samp_select.SampleSpec``): the scoring warps store
  every key's fp16 score instead of a keep mask, and add each sample key's high key byte to the
  row's histogram (``states[row, 32:288]``). Once all of a row's steps are scored, its gate is
  selected, the ``ceil(topk n / L)``-th highest of its ``n`` sample keys' scores: the high byte
  from the histogram, the low byte from one pass over the samples. With short rows
  (``list_gates``) every list item selects the gates of its rows itself; with long ones
  (``dist_gates``) every CTA that scanned part of a row counts its own samples' low bytes into
  a per-row histogram and each list item selects its rows' gates from the two histograms;
  otherwise one CTA (the rows of cluster ``c`` are rows ``c + k clusters``, alternating between
  its two CTAs) selects it and publishes it. Each CTA builds the lists of its own tiles of its
  slice (all scoring warps together, up to 32 rows per list item, 16 with list gates): keep
  bits against the rows' gates into shared memory, one reservation per row, the KV-pool rows
  written from there, and the rows' steps counted (release).
* Attention. After a cluster barrier (both CTAs' scans drained, so their buffers are free), K2
  runs with its full K / V rings. Each work tile (row, or split of a row) first waits until
  all of the row's steps are counted, then attends to ``ceil(count / 128)`` 128-key tiles of
  the row's list (CTA ``c`` gathers keys ``[128 k + 64 c, +64)`` of tile ``k``); the softmax
  masks the last tile's columns past the count. Rows keep at most ``k_cap`` keys (the ones
  reserved first).
"""

import functools
import math
import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float16, Int32
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import dsl_user_op, if_generate
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

DENSE = 2304
from ..mla.mla_helpers import (
    LOG2_E,
    MLAStaticTileSchedulerParams,
    WorkTileInfo,
    create_mla_static_tile_scheduler,
)
from .cp_async import (
    bulk_copy_s2s,
    bulk_prefetch_l2,
    cp_async_4,
    cp_async_16_zfill,
    map_shared_rank,
    st_async_v1_b32,
    st_async_v1_f32,
    st_global_v8_b32,
    st_shared_v4_b32,
)
from .ptx_math import (
    _asm,
    add_f16x2,
    bits_f32,
    f32_bits,
    fma_f16x2,
    ldg_cg,
    max_f16x2,
    pack_f16x2,
    unpack_f16x2,
)
from .rope_quant_append import (
    bf16_hi,
    bf16_lo,
    cvt_e4m3x4,
    ld_global_v4,
    rope_pair_bf16,
    st_global_v2,
)
from .scan_plan import PLAN_BLOCK_IDS, PLAN_BLOCKS, PLAN_WORDS, scan_plan
from .sparse_mla_decode_fp8 import FloodgateSparseMlaDecodeFP8, _SplitFastestTileScheduler
from .tma_scan_step import tma_scan_step
from .umma_issue import umma_2cta_f8


@dsl_user_op
def red_add_global(addr, val: Int32, *, loc=None, ip=None) -> None:
    """``global[addr] += val`` (relaxed, GPU scope), no return value."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.s32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def red_max_u32_global(addr, val: Int32, *, loc=None, ip=None) -> None:
    """``global[addr] = max(global[addr], val)`` as unsigned (relaxed, GPU scope)."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.max.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def red_add_release_global(addr, val: Int32, *, loc=None, ip=None) -> None:
    """``global[addr] += val`` with release order (GPU scope), no return value."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "red.release.gpu.global.add.s32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def red_add_shared(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    """``shared[addr] += val`` (32-bit shared-window address), no return value."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "red.shared.add.u32 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def red_inc_global_if(addr, pred, *, loc=None, ip=None) -> None:
    """``global[addr] += 1`` if ``pred`` != 0 (a predicated add, no branch)."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.b32 p, $1, 0; @p red.global.add.u32 [$0], 1; }",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_shared_u16(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    """``shared[addr] = val & 0xFFFF`` (two bytes, 32-bit shared-window address)."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u16 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_u16(addr: Int32, *, loc=None, ip=None) -> Int32:
    """The two bytes ``shared[addr]`` (32-bit shared-window address), zero-extended."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u16 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_shared_u8(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    """``shared[addr] = val & 0xFF`` (one byte, 32-bit shared-window address)."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u8 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_u8(addr: Int32, *, loc=None, ip=None) -> Int32:
    """The byte ``shared[addr]`` (32-bit shared-window address), zero-extended."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u8 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_shared_i64(addr: Int32, val, *, loc=None, ip=None) -> None:
    """``shared[addr] = val`` on 64 bits (8-byte aligned 32-bit shared-window address)."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int64(val).ir_value(loc=loc, ip=ip)],
        "st.shared.b64 [$0], $1;",
        "r,l",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_i64(addr: Int32, *, loc=None, ip=None) -> cutlass.Int64:
    """The int64 ``shared[addr]`` (8-byte aligned 32-bit shared-window address)."""
    return cutlass.Int64(
        _asm(
            cutlass.Int64.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.b64 $0, [$1];",
            "=l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_shared_i32(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    """``shared[addr] = val`` (32-bit shared-window address)."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_i32(addr: Int32, *, loc=None, ip=None) -> Int32:
    """The int32 ``shared[addr]`` (32-bit shared-window address)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def match_any_sync(val: Int32, *, loc=None, ip=None) -> Int32:
    """Mask of the warp's lanes holding the same ``val`` as this lane (full warp)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_global_u16_keep(addr, val: Int32, *, loc=None, ip=None) -> None:
    """16-bit global store of the low half of ``val``, kept in L2 (evict-last policy)."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
        "st.global.L2::cache_hint.u16 [$0], $1, pol;\n}",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def l2_evict_last_policy(*, loc=None, ip=None) -> cutlass.Int64:
    """An L2 cache policy that keeps the lines it is used with (evict-last)."""
    return cutlass.Int64(
        _asm(
            cutlass.Int64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
            "=l",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_global_u16_policy(addr, val: Int32, policy, *, loc=None, ip=None) -> None:
    """16-bit global store of the low half of ``val`` with L2 cache policy ``policy``."""
    _asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "st.global.L2::cache_hint.u16 [$0], $1, $2;",
        "l,r,l",
        loc,
        ip,
    )


@dsl_user_op
def ldg_cg_v4(addr, *, loc=None, ip=None) -> list:
    """16-byte global load (``addr`` 16-byte aligned) cached in L2 only, as four Int32."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ldg_v8_no_alloc(addr, *, loc=None, ip=None) -> list:
    """32-byte global load (``addr`` 32-byte aligned) not allocating in L1, as eight Int32."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 8),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, out, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def hset2_ge(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """Per fp16 half of ``a`` and ``b``: 1.0 where ``a >= b``, else 0.0 (packed)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
            "set.ge.f16x2.f16x2 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def bfind_u32(x: Int32, *, loc=None, ip=None) -> Int32:
    """Index of the most significant set bit of ``x`` (-1 for 0)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(x).ir_value(loc=loc, ip=ip)],
            "bfind.u32 $0, $1;",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_global(addr, val: Int32, *, loc=None, ip=None) -> Int32:
    """``global[addr] += val`` (relaxed, GPU scope); returns the old value."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_u64_global(addr, val, *, loc=None, ip=None) -> cutlass.Int64:
    """``global[addr] += val`` on 64 bits (relaxed, GPU scope; ``addr`` 8-byte aligned); returns
    the old value."""
    return cutlass.Int64(
        _asm(
            cutlass.Int64.mlir_type,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int64(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.relaxed.gpu.global.add.u64 $0, [$1], $2;",
            "=l,l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def red_add_u64_global(addr, val, *, loc=None, ip=None) -> None:
    """``global[addr] += val`` on 64 bits (relaxed, GPU scope; ``addr`` 8-byte aligned), no
    return value."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int64(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.u64 [$0], $1;",
        "l,l",
        loc,
        ip,
    )


@dsl_user_op
def atom_add_acq_rel_global(addr, val: Int32, *, loc=None, ip=None) -> Int32:
    """``global[addr] += val`` with acquire-release order (GPU scope); returns the old value."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_shared_v4(addr: Int32, *, loc=None, ip=None) -> list:
    """16-byte shared-memory load (32-bit shared-window address, 16-byte aligned), as four Int32."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 4),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def tmem_ld_x16(taddr: Int32, *, loc=None, ip=None) -> list:
    """``tcgen05.ld.32x32b.x16``: 16 consecutive 32-bit tensor-memory columns from ``taddr``
    (lane field: the warp's lane quarter) of the thread's lane, as 16 Float32; valid after
    :func:`tmem_wait_ld`."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 16),
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {"
        + ", ".join(f"${i}" for i in range(16))
        + "}, [$16];",
        ",".join(["=f"] * 16) + ",r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, out, [i], loc=loc, ip=ip))
        for i in range(16)
    ]


@dsl_user_op
def tmem_wait_ld(*, loc=None, ip=None) -> None:
    """``tcgen05.wait::ld``: this thread's tensor-memory loads have landed in its registers."""
    _asm(None, [], "tcgen05.wait::ld.sync.aligned;", "", loc, ip)


@dsl_user_op
def ldg_cg_f32(addr, *, loc=None, ip=None) -> cutlass.Float32:
    """32-bit float global load cached in L2 only."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def pack_bf16x2(lo: cutlass.Float32, hi: cutlass.Float32, *, loc=None, ip=None) -> Int32:
    """Two floats as a bf16 pair (``lo`` in the low half), rounded to nearest."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def pack_f16x2_rn(lo: cutlass.Float32, hi: cutlass.Float32, *, loc=None, ip=None) -> Int32:
    """Two floats as an fp16 pair (``lo`` in the low half), rounded to nearest."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.f16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_global_v4(addr, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    """16-byte global store of four int32 (``addr`` 16-byte aligned)."""
    _asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(a).ir_value(loc=loc, ip=ip),
            Int32(b).ir_value(loc=loc, ip=ip),
            Int32(c).ir_value(loc=loc, ip=ip),
            Int32(d).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_f32(addr, val: cutlass.Float32, *, loc=None, ip=None) -> None:
    """32-bit float global store."""
    _asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
    )


@dsl_user_op
def ld_acquire_gpu(addr, *, loc=None, ip=None) -> Int32:
    """32-bit global load with acquire order (GPU scope)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ldg_cg_or(addr, pred, other, *, loc=None, ip=None) -> Int32:
    """``ldg_cg`` if ``pred`` != 0, else ``other``: one predicated load, no branch."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Int32(other).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, $3; @p ld.global.cg.b32 $0, [$1]; }",
            "=r,l,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_acquire_gpu_b64(addr, *, loc=None, ip=None) -> cutlass.Int64:
    """64-bit global load with acquire order (GPU scope; ``addr`` 8-byte aligned)."""
    return cutlass.Int64(
        _asm(
            cutlass.Int64.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b64 $0, [$1];",
            "=l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu(addr, *, loc=None, ip=None) -> Int32:
    """32-bit global load, relaxed at GPU scope (sees another SM's relaxed store)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_b64(addr, *, loc=None, ip=None) -> cutlass.Int64:
    """64-bit global load, relaxed at GPU scope (``addr`` 8-byte aligned)."""
    return cutlass.Int64(
        _asm(
            cutlass.Int64.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b64 $0, [$1];",
            "=l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_relaxed_gpu_b64(addr, lo: Int32, hi: Int32, *, loc=None, ip=None) -> None:
    """64-bit global store of two words (``lo`` the first), relaxed at GPU scope (single-copy
    atomic: a reader sees both words or neither)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(lo).ir_value(loc=loc, ip=ip),
            Int32(hi).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b64 v; mov.b64 v, {$1, $2}; st.relaxed.gpu.global.b64 [$0], v; }",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_b64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    """8-byte shared-memory store of two words (``a`` the first; 32-bit shared-window address,
    8-byte aligned) as one scalar access, volatile (single-copy atomic: a reader sees both words or
    neither)."""
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Int32(a).ir_value(loc=loc, ip=ip),
            Int32(b).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b64 v; mov.b64 v, {$1, $2}; st.volatile.shared.b64 [$0], v; }",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_b64(addr: Int32, *, loc=None, ip=None) -> list:
    """8-byte shared-memory load as one scalar volatile access (32-bit shared-window address,
    8-byte aligned), as two Int32 (the first word first)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 2),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 v; ld.volatile.shared.b64 v, [$2]; mov.b64 {$0, $1}, v; }",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, out, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def st_relaxed_gpu(addr, val: Int32, *, loc=None, ip=None) -> None:
    """32-bit global store, relaxed at GPU scope."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_inval(addr: Int32, *, loc=None, ip=None) -> None:
    """``mbarrier.inval`` (before the barrier's shared memory is reused)."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "mbarrier.inval.shared::cta.b64 [$0];",
        "r",
        loc,
        ip,
    )


@dsl_user_op
def red_or_global(addr, val: Int32, *, loc=None, ip=None) -> None:
    """``global[addr] |= val`` (relaxed, GPU scope), no return value."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.or.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_i32(addr, val: Int32, *, loc=None, ip=None) -> None:
    """Plain 32-bit global store."""
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def ldg_cg_f32_if(addr, pred, *, loc=None, ip=None) -> cutlass.Float32:
    """``ldg_cg_f32`` if ``pred`` != 0, else 0."""
    return cutlass.Float32(
        _asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.f32 $0, [$1]; }",
            "=f,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_global_v8_b32_if(gmem_addr, words, pred, *, loc=None, ip=None) -> None:
    """``st_global_v8_b32`` if ``pred`` != 0."""
    _asm(
        None,
        [cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in words]
        + [Int32(pred).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.b32 p, $9, 0; "
        "@p st.global.L1::no_allocate.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8}; }",
        "l,r,r,r,r,r,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_f32_if(addr, val: cutlass.Float32, pred, *, loc=None, ip=None) -> None:
    """32-bit float global store if ``pred`` != 0."""
    _asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.f32 [$0], $1; }",
        "l,f,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_v4_if(addr, pred, *, loc=None, ip=None) -> list:
    """Four 32-bit words at global ``addr`` (16-byte aligned) if ``pred`` != 0, else zeros."""
    res = _asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
        "mov.b32 $3, 0; @p ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ldg_cg_v4_if(addr, pred, *, loc=None, ip=None) -> list:
    """``ldg_cg_v4`` (cached in L2 only) if ``pred`` != 0, else zeros."""
    res = _asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
        "mov.b32 $3, 0; @p ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_s32_if(addr, pred, *, loc=None, ip=None) -> Int32:
    """Read-only 32-bit global load if ``pred`` != 0, else 0."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.nc.s32 $0, [$1]; }",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_f32x2_if(addr, pred, *, loc=None, ip=None) -> list:
    """Two read-only fp32 values at global ``addr`` if ``pred`` != 0, else zeros."""
    res = _asm(
        llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 2),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; mov.b32 $0, 0; mov.b32 $1, 0; "
        "@p ld.global.nc.v2.f32 {$0, $1}, [$2]; }",
        "=f,=f,l,r",
        loc,
        ip,
    )
    return [
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(2)
    ]


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """``fence.proxy.async.global``: orders this thread's generic-proxy view of global memory
    before its later async-proxy (TMA) accesses."""
    _asm(None, [], "fence.proxy.async.global;", "", loc, ip)


@dsl_user_op
def fence_cta(*, loc=None, ip=None) -> None:
    """``fence.acq_rel.cta``: orders this thread's memory operations for the CTA's threads."""
    _asm(None, [], "fence.acq_rel.cta;", "", loc, ip)


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    """``fence.acq_rel.gpu``: orders this thread's memory operations for the GPU's threads."""
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def ld_shared_cluster_i32(addr: Int32, *, loc=None, ip=None) -> Int32:
    """The int32 at ``addr`` (a ``shared::cluster`` address, e.g. in a peer CTA)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_shared_cluster_v4(addr: Int32, *, loc=None, ip=None) -> list:
    """Four int32 at ``addr`` (16-byte aligned ``shared::cluster`` address)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 4),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cluster.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(Int32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def fence_acq_rel_cluster(*, loc=None, ip=None) -> None:
    """``fence.acq_rel.cluster``: after an mbarrier wait (CTA-scope acquire) on arrivals that
    were released at cluster scope, before reading what the arriving CTAs wrote."""
    _asm(None, [], "fence.acq_rel.cluster;", "", loc, ip)


@dsl_user_op
def mbarrier_try_wait_cluster(addr: Int32, phase: Int32, *, loc=None, ip=None) -> Int32:
    """1 once phase ``phase`` of the mbarrier at shared address ``addr`` has completed, else 0;
    the wait acquires at cluster scope (no fence needed to read what the arrivals released at
    cluster scope)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(phase).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2; "
            "selp.u32 $0, 1, 0, p; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def mbarrier_test_wait(addr: Int32, phase: Int32, *, loc=None, ip=None) -> Int32:
    """1 once phase ``phase`` of the mbarrier at shared address ``addr`` has completed, else 0
    (non-blocking: the thread is never suspended)."""
    return Int32(
        _asm(
            Int32.mlir_type,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(phase).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [$1], $2; "
            "selp.u32 $0, 1, 0, p; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def globaltimer_lo(*, loc=None, ip=None) -> Int32:
    """Low 32 bits of the global nanosecond timer (comparable across SMs)."""
    return Int32(_asm(Int32.mlir_type, [], "mov.u32 $0, %globaltimer_lo;", "=r", loc, ip))


@dsl_user_op
def nanosleep(ns: Int32, *, loc=None, ip=None) -> None:
    """Suspend the thread for about ``ns`` nanoseconds (polling backoff)."""
    _asm(None, [Int32(ns).ir_value(loc=loc, ip=ip)], "nanosleep.u32 $0;", "r", loc, ip)


# L2 cache-policy descriptors of an evict-first / evict-normal load
# (createpolicy.fractional.L2::evict_first / evict_normal, fraction 1.0; CUTLASS
# include/cute/arch/copy_sm90_desc.hpp).
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_NORMAL = 0x1000000000000000

# int32 words per row of the states (``FusedDecodeRunner.scratch``).
STATE_WORDS = 32 + 256
# fp16 slots at the end of each row of the scores buffer (``FusedDecodeRunner.scores_buffer``): with
# distributed gates, the row's low-byte histogram (256 int32).
LOW_HIST_SCORES = 512


def snap_gate_z(z: float, name: str = "z") -> float:
    """The sampled gate's margin ``z`` as the kernel takes it: ``4 z^2`` an integer (the gate rank
    is then exact in integers, ``SampleSpec.rank``). A value whose ``4 z^2`` is within 1e-3 of
    an integer (e.g. 0.7071 for sqrt(2) / 2) is snapped to it; any other raises a ValueError
    naming the nearest valid values."""
    z = float(z)
    q = 4 * z * z
    if z >= 0 and abs(q - round(q)) <= 1e-3:
        return math.sqrt(round(q)) / 2
    lo = max(math.floor(q), 0)
    near = " or ".join(f"{math.sqrt(k) / 2:.6g}" for k in (lo, lo + 1))
    raise ValueError(
        f"{name} must be non-negative with 4 z^2 an integer (nearest: {near}), got {z}"
    )


def samples_offset(scores_stride: int, sample_stride: int) -> int:
    """Single-key samples: the fp16 slot of each scores row where its compact sample array starts
    (``FusedDecodeRunner.scores_buffer``; the kernel computes the same from the buffer's row
    stride)."""
    return (scores_stride - LOW_HIST_SCORES) * sample_stride // (sample_stride + 1)


# With ``fuse_rope``: row 0's word counting the CTAs that finished their share of the RoPE.
ROPE_DONE_WORD = 31


class StreamKScheduler:
    """A cluster's stream-K attention work (``FloodgateFusedDecodeFP8.stream_k``): the rest of
    its share of all rows' planned 128-key tiles (rows in order, ``_plan_tiles`` per row), one
    work unit per row it touches. Same interface as ``MLAStaticTileScheduler``; the current unit
    is row ``row``'s planned tiles ``[off, off + take())`` (``p`` planned in all), and ``rem``
    planned tiles of the share are left. Four values, so the 48-register warps keep them in
    registers; the share's position is in shared memory (``_sk_piece``). With ``states`` (the
    rows' states tensor, ``sk_kept``) a row's planned tiles are its kept ones (``_kept_tiles``)."""

    def __init__(self, k3, lens, row, off, p, rem, states=None):
        self.k3 = k3
        self.lens = lens
        self.states = states
        self.row = row
        self.off = off
        self.p = p
        self.rem = rem

    def _fields(self):
        return (self.row, self.off, self.p, self.rem)

    def __extract_mlir_values__(self):
        values = []
        for v in self._fields():
            values += cutlass.extract_mlir_values(v)
        return values

    def __new_from_mlir_values__(self, values):
        fields = [cutlass.new_from_mlir_values(f, [v]) for f, v in zip(self._fields(), values)]
        return StreamKScheduler(self.k3, self.lens, *fields, states=self.states)

    def planned(self):
        """Planned tiles of the current unit's row."""
        return self.p

    def take(self):
        """Planned tiles of the current unit."""
        return cutlass.min(self.p - self.off, self.rem)

    def get_current_work(self) -> WorkTileInfo:
        cta = cute.arch.block_idx()[0] % 2
        return WorkTileInfo((cta, cutlass.Int32(0), self.row, cutlass.Int32(0)), self.rem > 0)

    def initial_work_tile_info(self) -> WorkTileInfo:
        return self.get_current_work()

    def advance_to_next_work(self):
        # Every field is marked warp-uniform: otherwise the unit loops count as divergent, and
        # the pipeline states they carry leave the uniform datapath (a divergence check and
        # register moves at every MMA).
        u = cute.arch.make_warp_uniform
        take = self.take()
        end = self.off + take
        # 1 once the unit reaches the end of its row's planned tiles.
        step = end // self.p
        self.rem = u(self.rem - take)
        self.row = u(self.row + step)
        self.off = u(end - step * self.p)
        nxt_row = cutlass.min(self.row, self.lens.shape[0] - 1)
        if cutlass.const_expr(self.states is None):
            nxt = self.k3._plan_tiles(self.lens[nxt_row])
        else:
            nxt = self.k3._kept_tiles(self.states, nxt_row)
        self.p = u(self.p + step * (u(nxt) - self.p))


class RowRunScheduler:
    """A CTA pair's attention units with ``FloodgateFusedDecodeFP8.concurrent``: the ``left``
    consecutive rows from ``row`` on, the rows its scan slice holds. Same interface as
    ``MLAStaticTileScheduler``."""

    def __init__(self, row, left):
        self.row = row
        self.left = left

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self.row) + cutlass.extract_mlir_values(self.left)

    def __new_from_mlir_values__(self, values):
        return RowRunScheduler(
            cutlass.new_from_mlir_values(self.row, [values[0]]),
            cutlass.new_from_mlir_values(self.left, [values[1]]),
        )

    def get_current_work(self) -> WorkTileInfo:
        cta = cute.arch.block_idx()[0] % 2
        return WorkTileInfo((cta, cutlass.Int32(0), self.row, cutlass.Int32(0)), self.left > 0)

    def initial_work_tile_info(self) -> WorkTileInfo:
        return self.get_current_work()

    def advance_to_next_work(self):
        # (Marked warp-uniform, as the stream-K scheduler's fields.)
        self.row = cute.arch.make_warp_uniform(self.row + 1)
        self.left = cute.arch.make_warp_uniform(self.left - 1)


class KvRingState(pipeline.PipelineState):
    """A K ring pipeline state that also carries its tile's place in the rope ring
    (``FloodgateFusedDecodeFP8.kv_rope_ring``: the ring's ``count``-th tile takes rope stage
    ``count % rope_stages``): the stage ``rope_index`` and the ring's turn parity ``rope_turn``
    (``(count // rope_stages) % 2``) advance with the state, so no warp divides the tile count by
    the ring's size."""

    def __init__(self, stages, count, index, phase, rope_stages, rope_index, rope_turn):
        super().__init__(stages, count, index, phase)
        self._rope_stages = rope_stages
        self._rope_index = rope_index
        self._rope_turn = rope_turn

    @property
    def rope_index(self):
        return self._rope_index

    @property
    def rope_turn(self):
        return self._rope_turn

    def clone(self, *, loc=None, ip=None):
        return KvRingState(
            self._stages, self._count, self._index, self._phase,
            self._rope_stages, self._rope_index, self._rope_turn,
        )  # fmt: skip

    def advance(self, *, loc=None, ip=None):
        super().advance(loc=loc, ip=ip)
        nxt = self._rope_index + 1
        self._rope_index, self._rope_turn = if_generate(
            nxt == self._rope_stages,
            lambda i, t: (cutlass.Int32(0), t ^ 1),
            lambda i, t: (i, t),
            [nxt, self._rope_turn],
            [cutlass.Int32, cutlass.Int32],
        )

    def __get_mlir_types__(self):
        return super().__get_mlir_types__() + [self._rope_index.type, self._rope_turn.type]

    def __extract_mlir_values__(self):
        return super().__extract_mlir_values__() + [
            self._rope_index.ir_value(),
            self._rope_turn.ir_value(),
        ]

    def __new_from_mlir_values__(self, values):
        return KvRingState(
            self.stages, cutlass.Int32(values[0]), cutlass.Int32(values[1]),
            cutlass.Int32(values[2]), self._rope_stages, cutlass.Int32(values[3]),
            cutlass.Int32(values[4]),
        )  # fmt: skip


class FloodgateFusedDecodeFP8(FloodgateSparseMlaDecodeFP8):
    """K2 preceded, in the same launch, by an index-K scan that fills each row's selected-key
    lists."""

    # Role split runtime parameters in the scan plan tensor's row 0 (``v3_split``).
    V3_PAIRS_WORD = 0
    V3_SHARE_WORD = 1
    # Pair steps per role-split item (0: chunk_steps; -1: per phase, the phase's steps over the
    # scanning pairs, so that few rows spread over all of them; -2: per phase, every scanning
    # pair gets the same number of items of about the same size, see :meth:`_rr_window`; -3: -2
    # when the phase takes more than one wave of chunk_steps-step items, else -1).
    V3_CHUNK_WORD = 2
    # Scan item kinds (item slot word 5).
    ITEM_MAIN = 0
    ITEM_LIST = 1
    ITEM_GATE = 2
    ITEM_CLOSE = 3
    # Sample-first gates (``sample_first``): a row's sample pages, scored before its gate.
    ITEM_SAMPLE = 4
    # Distributed gates (``dist_gates``): this CTA's part of its slice's rows' low-byte histograms.
    ITEM_LOW = 5
    # A list item's tables in the gate histograms (int32 words): per row portion its first local
    # tile, length and gates (fp16 pairs) in each warp's histogram; warp q's list slot bases of
    # query row q per row portion after its table.
    # (LT_GATE + 32 j: query row j's gates, j < 4.)
    LT_START, LT_LEN, LT_GATE, LT_BASE = 0, 32, 64, 192
    # A low item's table, kept for the list items after it (words LT_LOW + p of warps 0-3's
    # histograms, past their list tables): per row portion p the gate's high byte, the row (-1:
    # none), the rank left in the byte and the byte's sample count.
    LT_LOW = 224
    # Distributed gates: rows per low item at most (one per lane).
    LOW_ITEM_ROWS = 32
    # Row clusters: byte offsets in the Q latent buffer (high / low byte sample histograms, the
    # kept-key count, the scores).
    RC_HI, RC_LO, RC_CNT, RC_SCORES = 0, 1024, 2048, 4096
    # Up to this many sample keys every CTA reads them all (one 16-byte load per thread of the
    # 384 scoring threads) and selects the gate alone; more take two cluster histograms.
    RC_GATHER_SAMPLES = 2048
    # Row-pair lists: bit 29 + j of an entry is set when query row j of the pair selected the
    # key; the KV-pool row is the rest.
    PAIR_BIT_0 = 29
    PAIR_ROW_MASK = (1 << 29) - 1
    # split_combine: a row's arrived splits and its combine generation, per CTA parity
    # (``states[row, 9 + CTA]``, ``states[row, 11 + CTA]``), and the most splits it combines
    # (their 32-byte partial pieces fill at most the K latent ring).
    SC_ARRIVED_WORD = 9
    SC_GEN_WORD = 11
    # split_combine_helpers: per CTA parity the row's arrivals, each split adding 1 + (live << 16)
    # (``states[row, 18 + CTA]``; zero at a selecting launch's start, never reset).
    SC_HELPER_WORD = 18
    # Attend-only launches with helpers (``attend_helpers``) alternate between two pairs of count
    # words by their epoch's parity (word ATTEND_PARITY_WORD of the scan plan tensor's row 0):
    # parity 0 counts in SC_HELPER_WORD + CTA, parity 1 in SC_HELPER_ALT_WORD + CTA.
    SC_HELPER_ALT_WORD = 13
    ATTEND_PARITY_WORD = 3
    SC_MAX_SPLITS = 12
    # Warps that need a row's count only after its first K tile (V loader, PV MMA, softmax,
    # correction) poll its state this rarely: the line also carries the row's list counts.
    ATTN_SLOW_POLL_NS = 512
    # Online refresh (``refresh``): the histogram's bins, in the states words from
    # REFRESH_HIST_WORD (the in-kernel gates' sample histogram, unused with given gates).
    REFRESH_BINS = 256
    REFRESH_HIST_WORD = 32
    # The states words counting a query row's keys at or above its gate that a floor cut, and
    # holding its floor bin.
    REFRESH_CUT_WORD = 20
    REFRESH_FLOOR_WORD = 21
    # Sink keys (``sink_keys``): the states word holding a row's sink entries, set by the list warp
    # that lists them.
    SINK_WORD = 24
    # ``unit_shared``: the unit word, ``(row + 1) << UNIT_ROW_SHIFT | keys`` of the K loader's
    # current unit.
    UNIT_ROW_SHIFT = 15
    # With ``tile_desc`` and stream-K the unit word also says whether the unit is a cut piece
    # (``DESC_CUT_BIT`` of its tiles): the row is then UNIT_ROW_BITS wide.
    UNIT_ROW_BITS = 13
    UNIT_CUT_BIT = UNIT_ROW_SHIFT + UNIT_ROW_BITS
    # ``seam``: every list batch of a row's first ``PRIME_STEPS`` pair steps stores ``base <<
    # PRIME_SHIFT | entries`` (its reservation) in the row's states word ``PRIME_SLOT0 + 2 step
    # + CTA`` (its first step; the words the gate histograms use with in-kernel gates), released
    # after its entries. The batches chained from base 0 are a written prefix of the list (past
    # the sink keys' slots) before the row is complete. The K loader of a CTA whose first unit
    # is that row issues the tiles the prefix fills but the last two (:meth:`_seam_ready`)
    # under a unit word flagged ``UNIT_PRIME_BIT``, then polls the row and issues the unit's
    # other tiles as any unit's. The two tiles held back are those whose entries the K loader
    # and the V warp read ahead of the issued ones: every entry read before the row is
    # complete is a written one. At most ``SEAM_TILES`` tiles are primed: one, because the
    # tiles behind them wait for the row's poll, its count and their entries, and that wait
    # is free only where the K loader would wait for the row anyway. ``PRIME_USED_WORD +
    # CTA``: the tiles that CTA primed (tests and activation checks): a plain store past the
    # batches' words, off the row's first line (an atomic on that line, which every reader of
    # the row polls, costs the launch 1-3 us).
    PRIME_SLOT0 = 32
    PRIME_STEPS = 127
    PRIME_SHIFT = 12
    PRIME_CHAIN = 24
    PRIME_USED_WORD = PRIME_SLOT0 + 2 * PRIME_STEPS
    SEAM_TILES = 1
    UNIT_PRIME_BIT = 29
    # ``tile_desc``: the K loader's tile descriptors, a ring of TILE_DESC_RING shared-memory
    # words of ``sk_share``, indexed by the tile's number in the launch (the K loader is at
    # most the K ring's stages plus two tiles ahead of the last reader). Its unit words (as
    # ``unit_shared``'s) are a ring too, the TILE_DESC_WORD words before the descriptors',
    # indexed by the number of the unit's first tile. The two rings start at ``sk_share``'s
    # first word, with stream-K past its share's words (:meth:`_desc_word0`).
    TILE_DESC_RING = 8
    TILE_DESC_WORD = 8
    SK_SHARE_WORDS = 16
    # Gate counts (``gate_counts``): the states words counting a query row's keys at or above its
    # second gate and at or above its gate.
    GE_GATE2_WORD = 22
    GE_GATE_WORD = 23
    # Stream-K: a share boundary within this many tiles of a row's edge moves to the edge
    # (``_snap``).
    SK_SNAP = 4

    def __init__(
        self,
        max_active_clusters: int,
        k_cap: int,
        page_size: int = 64,
        index_heads: int = 64,
        index_dim: int = 128,
        scan_stages: int = 6,
        chunk_steps: int = 16,
        scan_groups: int = 3,
        sample_stride: int = 0,
        topk: int = 2048,
        is_persistent: bool = True,
        reg_nums: tuple = (144, 152, 48),
        trace_progress: bool = False,
        trace_timing: bool = False,
        trace_tiles: bool = False,
        trace_cta: int = 0,
        trace_units: bool = False,
        trace_tiles_ext: bool = False,
        stream_k: bool = False,
        rows_per_request: int = 1,
        scan_rows: int = 0,
        num_heads: int = 128,
        sample_z: float = 0.0,
        attend_only: bool = False,
        scan_only: bool = False,
        rescale_threshold: float = 0.0,
        row_cluster_pairs: int = 0,
        pair_rows: bool = False,
        cluster_combine: bool = False,
        pdl: bool = False,
        fuse_rope: bool = False,
        rc_global_scores: bool = False,
        split_k_loader: bool = False,
        v_gather: bool = False,
        kv_inplace: bool = False,
        kv_stages: int = 4,
        umma_ptx: bool = True,
        scan_mma_delay: int = 0,
        p_exp_offset: float = 0.0,
        list_gates: bool = False,
        list_window: bool = True,
        split_combine: bool = False,
        scan_plan_regs: bool = False,
        scan_plan_given: bool = False,
        q_by_k_loader: bool = False,
        sample_lane_adds: bool = False,
        v3_split: bool = False,
        sample_first: int = 0,
        sample_first_z: float = 0.0,
        scan_loader_ptx: bool = False,
        scan_dual_loader: bool = False,
        scan_dual_mma: bool = False,
        sample_first_rescan: bool = False,
        dist_gates: bool = False,
        smem_sample_hist: bool = False,
        scan_ring_extra: int = 0,
        split_combine_tmem: bool = False,
        list_spin: int = -1,
        sk_share_regs: bool = False,
        sk_kept: bool = False,
        scan_unit_steps: int = 0,
        scan_newest_first: bool = False,
        pair_mask_fold: bool = False,
        split_combine_lean: bool = False,
        q_early: bool = False,
        q_first: bool = False,
        split_combine_helpers: bool = False,
        split_combine_defer: bool = False,
        sc_compact: bool = False,
        split_combine_helpers_v3: bool = False,
        list_v2: bool = False,
        list_v2_late_ns: int = 0,
        scan_evict_first: bool = False,
        scan_evict_min_keys: int = 0,
        sc_helper_group: int = 8,
        scan_head: bool = False,
        code_warmup: bool = False,
        list_tile_checks: bool = False,
        attend_helpers: bool = False,
        attend_early: bool = False,
        attend_q_early: bool = False,
        rope_latent: bool = True,
        rope_qkv: bool = True,
        refresh: bool = False,
        sink_keys: int = 0,
        gate_counts: bool = False,
        analytic_gate: bool = False,
        analytic_gate_all: bool = False,
        analytic_gate_use: bool = False,
        analytic_gate_early: bool = False,
        analytic_gate_verify: bool = False,
        analytic_gate_out2: bool = False,
        analytic_gate_topk: int = 0,
        analytic_gate_warps: int = 4,
        analytic_gate_row_pairs: bool = False,
        analytic_gate_rms: bool = False,
        sketch_gate: bool = False,
        sketch_keys: int = 256,
        sample_block: int = 16,
        one_softmax: bool = False,
        tile_keys: int = 64,
        unit_shared: bool = False,
        rope_carry: bool = False,
        scan_acc_cap: int = 0,
        resident: bool = False,
        tile_desc: bool = False,
        role_layout: bool = False,
        scan_queue: bool = False,
        scan_queue_test: bool = False,
        concurrent: bool = False,
        concurrent_stub: bool = False,
        queue_ids: int = 512,
        k_v_first: bool = False,
        scan_q_v: bool = False,
        seam: bool = False,
        seam_early: bool = False,
        seam_qk: bool = False,
        seam_tiles: int = 1,
    ):
        # The PV MMA reads V from the K stages (see the kv_inplace comment below): four or five K
        # stages, the ones past the third in the V ring's memory, and one V-gather barrier per K
        # stage.
        kv_inplace = kv_inplace and umma_ptx and not (v_gather or split_k_loader)
        assert kv_stages in (4, 5)
        kv_stages = kv_stages if kv_inplace else 0
        kv_rope_ring = kv_stages == 5
        # Keys per CTA in a K tile (``tile_keys``; 64, or 32 with the rope ring's ``kv_inplace``
        # form): the K latent buffer, the V ring and the rope ring keep their bytes and hold
        # ``64 / tile_keys`` times the stages.
        assert tile_keys in (32, 64), tile_keys
        ring_k, ring_v = 3, 2
        if tile_keys != 64:
            assert kv_rope_ring, "tile_keys: in-place V with the rope ring"
            assert not pair_rows and row_cluster_pairs == 0 and not cluster_combine
            ring_k, ring_v = 3 * 64 // tile_keys, 2 * 64 // tile_keys
            kv_stages = ring_k + ring_v
        # Resident maps (``resident``, given gates): the scan's and the attention's buffers do
        # not overlap, so both pipes could hold theirs at once. Tensor memory: the scan's
        # accumulators follow the attention's columns (S, O, correction). Shared memory (32-key
        # tiles): the index-K ring keeps the first ``scan_stages`` 16 KB slots of the K latent
        # buffer, the query halves the K rope buffer, the key scales and head weights the start
        # of the V ring's first slot and the scan's control words the first half of the P
        # buffer; the attention's K stages take the K buffer's other slots and the V ring's
        # slots past the first, each stage's rope the end of the V ring's first slot (no rope
        # ring), and its P ring the second half of the P buffer.
        res_smem = resident and tile_keys == 32
        if resident:
            assert kv_rope_ring and sample_stride == 0 and sample_first == 0
            assert not analytic_gate and not sketch_gate and not attend_only and not v3_split and not stream_k
        if res_smem:
            assert scan_stages in (4, 6) and scan_ring_extra == 0, (scan_stages, scan_ring_extra)
            kv_stages = (ring_k - scan_stages) + (ring_v - 1)
            kv_rope_ring = False
        super().__init__(
            cutlass.Float32,
            cutlass.Float32,
            (128, 2 * tile_keys),
            (128, 256),
            max_active_clusters,
            page_size,
            rescale_threshold,
            is_persistent,
            True,
            False,
            num_heads=num_heads,
            seq_len_q=1,
            reducer_max_splits=32,
            load_k_stage=kv_stages or 3,
            load_v_stage=kv_stages or 2,
            reg_nums=reg_nums,
            cluster_pairs=max(row_cluster_pairs, 1),
            cluster_combine=cluster_combine,
        )
        assert k_cap % self.mma_qk_tiler[1] == 0, "k_cap must be a multiple of 128"
        # One softmax warpgroup in the attention (``one_softmax``): warps 0-3 take every K tile
        # of a unit in order (K2's ``_compute_one``); warps 12-15 take none (they still score in
        # the scan and help with the split combine).
        self.one_softmax = one_softmax
        # Row clusters (``row_cluster_pairs`` = P > 0): one row per launched cluster of P CTA
        # pairs, which scan its steps (pair p: the p-th of P equal parts), select its gate
        # (every CTA, once all of them counted their scored steps on its "scored" barrier),
        # build its lists and attend to it (pair p: split p of P). The row's lists are complete
        # at the cluster barrier between scan and attention, so nothing polls global memory.
        # Programmatic dependent launch: the prologue (barriers, cluster sync, tensor memory, the
        # scan's ranges) overlaps the preceding kernel; everything after it waits for that
        # kernel (griddepcontrol.wait). The prologue reads only the step's lengths and block
        # tables (copied before the step's kernels).
        self.pdl = pdl
        # The MLA generation RoPE, FP8 query quantization and latent-KV append
        # (``rope_quant_append``, the same bytes) run in this kernel: before the scan, the
        # warps other than the scan's loader and MMA (idle until its first accumulators) write
        # their share of the step's FP8 queries and KV rows (positions, cos / sin and blocks
        # read before the dependency wait), then each CTA counts itself in ``states[0,
        # ROPE_DONE_WORD]`` (release). The scan's loader acquires all of them once it issued
        # its loads, before the CTA's attention reads any query or key (a row's own key is in
        # its selection). Row clusters write only their own row's, which the cluster barrier
        # before the attention orders.
        self.fuse_rope = fuse_rope
        assert not (fuse_rope and attend_only), "the RoPE runs with the selecting layer"
        # With ``fuse_rope``: whether the RoPE also converts the query latent (the q-absorb BMM's
        # bf16 output) to FP8; without it the BMM wrote the FP8 latent into the query buffer and
        # the RoPE does the query rope dimensions and the KV row only.
        self.rope_latent = rope_latent or not fuse_rope
        # With ``fuse_rope``: whether the RoPE also does the query rope dimensions and this step's
        # KV rows; without it the indexer projections' prep wrote them before the launch and the
        # RoPE only converts the query latent (nothing waits for the KV rows).
        self.rope_qkv = rope_qkv or not fuse_rope
        assert self.rope_latent or self.rope_qkv, "a fused RoPE with nothing to do"
        # Whether the attention waits for the RoPE's KV rows (a row's own key).
        self.rope_kv_wait = fuse_rope and self.rope_qkv and not scan_only
        # Its warps (``_rope_thread``): of warps 0-15 all but the K loader's and the QK warp (8,
        # 9: the scan's loader and MMA warps unless ``role_layout``, whose fifth warp group has
        # no share either).
        assert (self.mma_qk_warp_id, self.load_tma_k_warp_id) == (8, 9)
        assert self.threads_per_cta == 16 * 32
        self.row_clusters = row_cluster_pairs > 0
        # Row clusters keep their keys' scores in shared memory; with this they also store them
        # in the global scores buffer, as the other launches do (for a later pass over a row's
        # selection by score).
        self.rc_global_scores = rc_global_scores
        self.rc_pairs = max(row_cluster_pairs, 1)
        if self.row_clusters:
            assert sample_stride > 0 and rows_per_request == 1, (
                "row clusters: in-kernel gates, n = 1"
            )
            assert not stream_k
        # In-cluster combine of a row's splits (row clusters; K2's ``cluster_combine``): no
        # split-KV workspace and no reduction kernel.
        assert not cluster_combine or self.row_clusters
        assert index_heads % 4 == 0 and index_dim == 128
        self.list_mask = True
        self.trace_progress = trace_progress
        # Debug: per-step timestamps of the first CTA pair's scan in ``progress[step, :]``.
        self.trace_timing = trace_timing
        # Per-tile event stamps of CTA ``trace_cta``'s attention (``_tile_stamp``) in progress
        # rows 3000 + (32 words per tile) / 8.
        self.trace_tiles = trace_tiles
        self.trace_cta = trace_cta
        # With ``trace_tiles``: every CTA's attention units, all of them (``_stamp_unit``, rows
        # from ``UNIT_TRACE_BASE``) and each scan role's end (``_stamp_scan_end``); the list
        # batches (``_stamp_lbatch``) then go past the unit rows.
        self.trace_units = trace_units and trace_tiles
        self.trace_tiles_ext = trace_tiles_ext and trace_tiles
        self.lbatch_base = self.LBATCH_UNITS_BASE if self.trace_units else self.LBATCH_BASE
        self.k_cap = k_cap
        self.half_tile = self.mma_qk_tiler[1] // 2
        self.index_heads = index_heads
        self.index_dim = index_dim
        self.scan_stages = scan_stages
        # Index K cache: page_size tokens per physical block, 128-key scan tiles.
        self.scan_tile = 128
        self.idx_page = page_size
        self.idx_pages_per_tile = self.scan_tile // page_size
        # Pair steps per scan item: the loader keeps the block ids of an item's pages (this
        # CTA's tile of each step) in one or two registers per lane.
        self.chunk_steps = chunk_steps
        self.item_blk_regs = (chunk_steps * self.idx_pages_per_tile + 31) // 32
        assert self.item_blk_regs <= 2, "chunk_steps too large"
        # Query rows per request (1 + draft tokens): row r is token r % n of request r // n,
        # whose block-table rows it reads; its length is given per row. The scan scores
        # scan_rows consecutive rows of a request together (one scan row: the pair MMA's B
        # operand holds their queries, N = scan_rows x heads, and each scoring thread scores its
        # key for each of them). With in-kernel gates 0 means all n; with given gates (one gate
        # per query row) 0 means every row is a scan row of its own.
        self.rows_per_request = rows_per_request
        self.scan_qn = (scan_rows or rows_per_request) if sample_stride > 0 else max(scan_rows, 1)
        # Given gates for several query rows per scan row: the scoring warps make one keep mask
        # per query row, and the list warps append each query row's (or row pair's) keys.
        self.given_rows = sample_stride == 0 and self.scan_qn > 1
        # Online refresh (given gates): the scoring warps also bin each key's score in
        # REFRESH_BINS bins over [gate, gate + R] (``refresh_scale[row]`` = REFRESH_BINS / R, a
        # per-row tensor: the scores' units follow the row; scores past the range in the last
        # bin) and keep it only in or above its row's floor bin; each kept key is counted in its
        # query row's histogram (states words from REFRESH_HIST_WORD, zeroed with the states).
        # After each batch of an item a list warp raises the floor of its rows (states word
        # REFRESH_FLOOR_WORD, read by the scoring warps for every tile) to the highest bin with
        # ``refresh_budget`` (a launch argument) of the row's listed keys in or above it (counts
        # read at the batch's start). The listed keys stay listed; with a budget of at least the
        # top-k, no key of the row's top-k among the keys at or above its gate falls below a
        # floor.
        self.refresh = refresh
        # Item slot words (int32): row, first step, steps, length, gate, kind, then with
        # given_rows query row q's gate in word 8 + q. With ``refresh`` the bin scale in word 7
        # (with given_rows query row q's in word 12 + q). Mask slot words: four per query row.
        self.item_words = 16 if self.given_rows else 8
        self.mask_words = 4 * (self.scan_qn if self.given_rows else 1)
        # Gate counts (given gates): every query row also counts its keys at or above its gate in
        # states word GE_GATE_WORD and those at or above a second gate (``gates2[row]``, +inf
        # for none) in word GE_GATE2_WORD, over all of its keys (sinks too, by score), uncapped.
        # Query row q's second gate is in item slot word ``gate2_word + q``, the refresh's bin
        # scale words (the two are exclusive).
        self.gate_counts = gate_counts
        self.gate2_word = 12 if self.given_rows else 7
        if gate_counts:
            assert sample_stride == 0 and sample_first == 0, "gate counts: given gates"
            assert not attend_only and row_cluster_pairs == 0
            assert not refresh, "gate counts: the refresh's item words"
            # (A scoring warp's counts of an item fit 16 bits: an item has at most chunk_steps
            # pair steps.)
            assert self.scan_qn <= 4 and chunk_steps <= 1024
        # Sink keys (given gates): every query row lists its first ``sink_keys`` keys whatever
        # their scores, in its list's first ``sink_keys`` slots (the other keys take slots from
        # there on), so the list's cap never drops them; their count (fewer for a shorter row) is
        # in the row's states word SINK_WORD and the row's keys are its count plus it (also for
        # the attend-only launches that reuse the lists). They lie in pair step 0's first tile.
        self.sink_keys = sink_keys
        if sink_keys:
            assert attend_only or (sample_stride == 0 and sample_first == 0), "given gates"
            assert sink_keys % 32 == 0 and sink_keys <= 128
        if refresh:
            assert sample_stride == 0 and sample_first == 0, "refresh: given gates"
            assert not attend_only and row_cluster_pairs == 0
            assert self.scan_qn <= 4
        # Analytic gate (given-gate scans): every row's gate from its request's key statistics,
        # computed in the prologue by the gate warps (``_gate_run``) into ``gate_out`` and the
        # row buffer; with ``analytic_gate_all`` every scanning pair computes every row's gate,
        # else rank r of the n scanning pairs rows r + k n.
        self.analytic_gate = analytic_gate
        self.sketch_gate = bool(sketch_gate)
        self.sketch_keys = int(sketch_keys)
        assert not (self.analytic_gate and self.sketch_gate), "analytic_gate and sketch_gate are mutually exclusive"
        self.any_gate = self.analytic_gate or self.sketch_gate
        self.analytic_gate_all = self.any_gate and analytic_gate_all
        # ``analytic_gate_row_pairs`` (rows of a request in pairs, MTP): a pair's two CTAs take
        # two rows of one request, CTA c row 2 r + c, which share the record and so Sigma, the
        # pair MMA's B; each CTA's A holds its own row's queries and D its own row's products.
        # Without them both CTAs compute the pair's one row.
        self.gate_row_pairs = (
            analytic_gate
            and analytic_gate_row_pairs
            and not analytic_gate_all
            and rows_per_request % 2 == 0
        )
        # ``analytic_gate_use``: the scan keeps the keys at or above these gates instead of the
        # given ones: each row's gate and second gate words (fp32 bits, the gate's -0.0 for 0.0,
        # so 0 means not yet), one 8-byte store, with ``analytic_gate_all`` in the CTA's shared
        # memory (up to GATE_SLOTS rows), else published by the computing pair in
        # ``states[row, GATE_WORD:GATE_WORD + 2]``; the scoring warps wait for a row's words at
        # each of its items (``_ag_gate``), and with ``gate_counts`` count against both.
        self.analytic_gate_use = self.any_gate and analytic_gate_use
        # ``analytic_gate_early``: the gate warps compute the gates before the dependency wait.
        # Their inputs from the step's prep (queries, weights, units) must then be complete when
        # the launch starts (the prep never lets a later kernel start early).
        self.analytic_gate_early = self.any_gate and analytic_gate_early
        # ``analytic_gate_verify`` (with ``analytic_gate_early``, a debug check): after the
        # dependency wait the gate warps read the prep's outputs they took before it again and
        # count the threads whose reads differ in ``gate_verify[0]``, the launch in
        # ``gate_verify[1]`` (_gate_verify).
        self.analytic_gate_verify = self.analytic_gate and self.analytic_gate_early and analytic_gate_verify
        # ``analytic_gate_out2``: each row's second gate into ``gate_out2`` (g + d sd on the
        # records' first steps, +inf otherwise; see _gate_fit).
        self.analytic_gate_out2 = self.any_gate and analytic_gate_out2
        # The selection's top-k in the gate's z_L (``topk`` is the plan's budget where the runner
        # plans for more keys, ``plan_keys``); 0: ``topk``.
        self.analytic_gate_topk = analytic_gate_topk or topk
        # The gate warps: the first softmax warpgroup (4) or both (8, then each thread takes half
        # a TMEM lane's columns): the arrays sized by them move with the count.
        assert analytic_gate_warps in (4, 8)
        if analytic_gate and analytic_gate_warps != self.GATE_WARPS:
            self.GATE_WARPS = analytic_gate_warps
            self.GATE_ALPHA_OFF = self.GATE_PART_OFF + 2 * 4 * 32 * analytic_gate_warps
            self.GATE_RED_OFF = self.GATE_ALPHA_OFF + 256
            self.GATE_FIT_OFF = self.GATE_RED_OFF + 16 * analytic_gate_warps
            self.GATE_PARAM_OFF = self.GATE_FIT_OFF + 32
            self.GATE_SMALL_BYTES = self.GATE_PARAM_OFF + 128
        # ``analytic_gate_rms``: the z form's margin is the rms margin (floodgate_v3o_analytic's
        # C_RMS columns: k sd max(sigma, floor), sigma^2 from the record's hist word H_V), so the
        # gate warps also stage those coefficients and that word.
        self.analytic_gate_rms = analytic_gate and analytic_gate_rms
        if self.analytic_gate_rms:
            self.GATE_COEFS = self.GATE_RMS_COEFS
            self.GATE_HIST_WORDS = 5
            self.GATE_PARAM_WORDS = self.GATE_COEFS + self.GATE_HIST_WORDS + 1
            self.GATE_SMALL_BYTES = self.GATE_PARAM_OFF + 16 * (
                (4 * self.GATE_PARAM_WORDS + 15) // 16
            )
        if self.sketch_gate:
            assert self.sketch_keys >= 256 and self.sketch_keys % 256 == 0
            assert sample_stride == 0 and sample_first == 0, "sketch gate: given gates"
            assert not attend_only and row_cluster_pairs == 0
            assert scan_groups >= 2, "sketch gate: the gate warps are one of the scoring groups"
            assert index_dim == 128
            self.GATE_BARS = 6
        if analytic_gate:
            assert sample_stride == 0 and sample_first == 0, "analytic gate: given gates"
            assert not attend_only and row_cluster_pairs == 0
            # The K loader's query loads (``q_early`` / ``q_by_k_loader``) do not wait for the gate
            # buffers to be free: they rely on the gate warps being the first of two or more
            # scoring groups, done with the gate before any query is issued.
            assert scan_groups >= 2, "analytic gate: the gate warps are one of the scoring groups"
            assert index_heads <= self.GATE_ROWS and index_dim == 128
        assert rows_per_request % self.scan_qn == 0
        self.scan_n = self.scan_qn * index_heads
        assert self.scan_n <= 256, "a scan row holds at most 256 query heads"
        # The scan has all of tensor memory: accumulator stages of scan_n columns (an fp16
        # accumulator takes a TMEM column per head).
        self.scan_acc_stages = min(8, 512 // self.scan_n)
        if scan_acc_cap > 0:
            self.scan_acc_stages = min(self.scan_acc_stages, scan_acc_cap)
        # ``resident``: the attention's tensor-memory columns (S stages, O, the correction's
        # words) and the accumulator stages that fit after them.
        self.attn_tmem_cols = 2 * tile_keys + self.latent_dim // 2 + 8
        if resident:
            self.scan_acc_stages = min(
                self.scan_acc_stages, (512 - self.attn_tmem_cols) // self.scan_n
            )
            assert self.scan_acc_stages >= 1, "resident: no accumulator stage fits"
        if seam_qk:
            # (The accumulators leave the attention's S stages' columns free.)
            self.scan_acc_stages = min(self.scan_acc_stages, (512 - 2 * tile_keys) // self.scan_n)
            assert self.scan_acc_stages >= 1
        assert 1 <= scan_groups <= 3
        # Scoring groups of four warps (one TMEM lane quarter each) that take pair steps in turn.
        # With fewer accumulator stages than groups, a group first waits until the stage's
        # previous step is consumed (a count per stage in shared memory, ``_acc_turn_wait``), so
        # the stage's phase parity cannot alias.
        self.scan_groups = scan_groups
        # Index-K ring stages: ``scan_stages`` in the K latent ring, then ``scan_ring_extra`` in
        # the V ring past the scan's scales, weights and query halves (idle during the scan;
        # placed in ``_setup_attributes``). With all CTA pairs scanning, a stage is held about
        # two steps from landing to its MMA's commit, so more stages keep more pages in flight.
        self.scan_ring_extra = scan_ring_extra
        self.scan_ring_stages = scan_stages + scan_ring_extra
        # Key scales of the steps between the loader and the scoring warps.
        self.scan_sc_stages = self.scan_ring_stages + max(self.scan_acc_stages, self.scan_groups)
        # Items between the loader and the warps that use their info (MMA, scoring, lists): the
        # loader sets up an item while up to two earlier ones drain.
        self.scan_item_slots = 3
        # Scan roles on K2's warps (the scan runs before their attention roles).
        self.scan_load_warp_id = self.load_tma_k_warp_id
        self.scan_mma_warp_id = self.mma_qk_warp_id
        # Two list warps take the items in turn; warp 11 is idle once it allocated TMEM.
        self.scan_list_warp_ids = (self.load_tma_v_warp_id, self.mma_pv_warp_id)
        # Scoring groups: the correction warps, then the two softmax warpgroups (all idle until
        # attention).
        self.scan_group_warps = (
            self.correction_warp_ids,
            self.compute_warp_ids,
            self.second_compute_warp_ids,
        )[: self.scan_groups]
        # The warps' roles as two pipes running at once need them (``role_layout``; the phases
        # still run one after the other): every role has a warp of its own. A fifth warp group
        # (640 threads per CTA) takes the scan's single-warp roles: the loader on warp 16, the MMA
        # issue on 17, the list work on 18 (19 is idle); the scoring is the second softmax
        # warpgroup's (free with ``one_softmax``); warps 0-11 keep today's attention roles and
        # have no scan role.
        # Registers: a launch gives every thread floor(65536 / threads / 8) * 8 of them (96 with
        # 20 warps, 128 with 16), and setmaxnreg moves registers only inside that pool, per
        # four-warp group at the group's largest count. Per lane of a group: softmax 104 +
        # correction 152 (or 96 + 160, ``ROLE_SOFTMAX_REGS``) + warps 8-11 64 + scoring 96 (the
        # launch's count) + fifth group 64 = 480 = 5 x 96. (The softmax of 32-key tiles and the
        # scan's single-warp roles compile without spills at these counts.)
        self.role_layout = role_layout
        if role_layout:
            assert res_smem and one_softmax and scan_groups == 1
            assert not scan_dual_loader and not scan_dual_mma
            self.threads_per_cta = self.ROLE_WARPS * self.threads_per_warp
            self.scan_load_warp_id = 16
            self.scan_mma_warp_id = 17
            self.scan_list_warp_ids = (18,)
            self.role_idle_warp_id = 19
            self.scan_group_warps = (self.second_compute_warp_ids,)
            self.softmax_reg_num = self.ROLE_SOFTMAX_REGS[self.correction_reg_num]
        # The launch's register count per thread (:meth:`_take_regs`).
        self.launch_reg_num = 65536 // self.threads_per_cta // 8 * 8
        # ``scan_queue`` (role layout, given gates, one query row per scan row): the fifth
        # group's fourth warp enqueues each step's kept ids in the CTA's shared-memory queue
        # (:meth:`_queue_writer`, ``Q_*``), which a concurrent attention takes its tiles from,
        # and waits while the queue is full; the scoring stops ``Q_AHEAD`` steps ahead of it:
        # the scan's throttle. The list warp writes the global lists as without it (the
        # writer is a second consumer of the keep masks). A pair's unit is a whole row of its
        # slice, named by the row. The queue needs a reader that
        # advances ``head`` and ``step_head``: the concurrent attention, or with
        # ``scan_queue_test`` the V warp (serial form), which also dumps what it pops into the progress
        # buffer when there is one (``Q_DUMP*``).
        self.scan_queue = scan_queue
        self.scan_queue_test = scan_queue_test
        # The queue's ring (ids).
        assert queue_ids in (512, 1024, 1536)
        self.Q_IDS = queue_ids
        if scan_queue:
            assert role_layout and sample_stride == 0 and scan_groups == 1
            assert self.scan_qn == 1 and not self.gate_counts
            # (The writer keeps an item's block ids in one register per lane.)
            assert self.chunk_steps * self.idx_pages_per_tile <= 32
        assert scan_queue or not scan_queue_test
        # Keep masks between the scoring warps and the list warp (one stage per pair step).
        self.scan_mask_stages = 16
        # In-kernel gates (0: the gates are given). The sample is one block of ``sample_block``
        # keys in every ``sample_stride`` blocks (``samp_select.SampleSpec``): 16-key blocks, or
        # single keys (1) ``sample_stride`` apart whose phase rotates per 128-key tile (tile t:
        # keys 128 t + (t mod s) + j s, ``SampleSpec.rotate``); a row's gate is the
        # ``ceil(topk n / L)``-th highest of its ``n`` sample scores. The scan then stores every
        # key's fp16 score, and each row's gate, then its list, are made from them once it is
        # scanned.
        assert sample_stride in (0, 4, 8)
        self.sample_stride = sample_stride
        self.topk = topk
        # Gate margin z (4 z^2 an integer): rank ceil(e + z sqrt(e)), exact via 4 z^2.
        self.sample_z = sample_z
        # Attention only, over the lists and states another launch made (a layer that reuses
        # another layer's selection): no scan.
        assert scan_only ^ attend_only, "Unfused V2 requires exactly one of scan_only or attend_only"
        self.attend_only = attend_only
        self.scan_only = scan_only
        # The V warp also copies keys [32, 64) of this CTA's half of every K tile (the K loader
        # keys [0, 32)): one warp's cp.async stream keeps too few bytes in flight for the
        # gathers' latency. Its V copies then lag its gathers by two tiles, and it frees each
        # K stage three tiles after gathering into it (see load_k_upper_and_v).
        self.split_k_loader = split_k_loader and not self.row_clusters
        self.k_loader_warps = 2 if self.split_k_loader else 1
        # The V warp gathers each V tile (all 128 keys, this CTA's 256 dims) from global memory
        # with cp.async instead of copying it out of both CTAs' K stages: the rows were just
        # fetched by the pair's K gathers, so they come from L2. A K stage is then free once the
        # QK MMA has read it, and no V bytes cross the cluster.
        self.v_gather = v_gather and not self.split_k_loader
        # In-place V (``kv_inplace``): no V ring and no V copies. QK reads K stage blocks
        # (latent dims 128 b onwards, b < 4) at the same address in both CTAs, each CTA its own
        # 64 keys; the PV MMA of O half j over the keys of CTA h reads block 2 j + h of the K
        # stage, which CTA c needs to hold V of CTA h's keys for its dims 256 j + 128 c onwards,
        # i.e. latent block 2 j + c of CTA h's keys. Blocks c and 2 + c of CTA c are its own
        # (read in place); its blocks 1 - c and 3 - c are dead once the tile's QK MMA is done,
        # and the V warp gathers into them the peer's keys' blocks c and 2 + c from global memory
        # (L2: the peer just gathered those rows), which completes the stage for the PV MMA,
        # whose commit frees it. A K stage then lives until its PV, so the ring has four or five
        # (``kv_stages``) latent stages: three in the K buffers, the others in the (unused) V
        # ring. With four, the fourth stage's rope follows its latent blocks in the V ring; with
        # five the V ring is full and the ropes have their own ring of three stages in the K
        # rope buffer, freed by the QK MMA's commit (a rope is dead once QK has read it).
        self.kv_inplace = kv_inplace
        self.kv_rope_ring = kv_rope_ring
        # ``k_v_first`` (five ``kv_inplace`` stages of 64 keys): the K ring's first stage is the
        # V ring's second half, its next three the K buffer's and its last the V ring's first
        # half (:meth:`_k_stage_latent`). The V ring's second half is the one K stage the scan
        # never uses (its scales, weights and, with ``scan_q_v``, its query halves are in the
        # first half; no extra index-K ring stages), so the attention's first tile can be
        # copied into it while the scan still runs.
        self.k_v_first = k_v_first and kv_inplace and kv_rope_ring and not res_smem
        # ``scan_q_v``: the scan's query halves follow its head weights in the V ring instead
        # of filling the K rope buffer, which is the attention's rope ring.
        self.scan_q_v = scan_q_v and not res_smem and not attend_only and scan_ring_extra == 0
        # The K loader's and the QK warp's K ring states carry each tile's rope stage and the
        # rope ring's turn (:class:`KvRingState`) instead of dividing the tile count by the ring's
        # size at every tile.
        self.rope_carry = rope_carry and kv_rope_ring
        self.resident = resident
        self.res_smem = res_smem
        # ``res_smem``: the attention's K stages in the K latent buffer (after the scan's slots)
        # and the V ring slot its others start at; the P pipeline's first stage in the P buffer.
        self.res_k_first = scan_stages if res_smem else 0
        self.res_k_buf = ring_k - scan_stages if res_smem else ring_k
        self.res_v_first = 1 if res_smem else 0
        self.p_stage_base = 2 if res_smem else 0
        # Stages of the K / V ring buffers in shared memory.
        self.k_ring_stages = ring_k
        self.v_ring_stages = ring_v
        # A tile's QK / PV MMAs and a scan step's MMAs issue as single PTX blocks (see the
        # base class).
        self.umma_ptx = umma_ptx
        # Test hook: the leader's scan MMA warp sleeps this many ns before each item, so the
        # loader and the scoring / list warps run ahead of it (0: off).
        self.scan_mma_delay = scan_mma_delay
        self.p_exp_offset = p_exp_offset

        # The K loader prefetches the next work unit's queries into L2 this many tiles before
        # the current unit's last one is loaded.
        self.q_prefetch_tiles = 6 * 64 // tile_keys
        # Tiles ahead of the one being copied whose list entries the K loader and the V warp
        # have loaded (the same keys ahead at any tile size).
        self.entry_ahead = 2 * 64 // tile_keys
        # Row pairs (FusedDecodeRunner.run's pair_rows): attention row p is query rows 2p, 2p + 1
        # (num_heads counts both rows' heads); its list is row 2p's, the union of the rows'
        # selections, each entry flagged with PAIR_BIT_0 << (which rows selected it). A scan row
        # holds one pair, or two (four rows scanned together).
        self.pair_rows = pair_rows
        self.attn_mult = 2 if pair_rows else 1
        # A pair's union list runs on into its second row's list slot: twice the capacity.
        self.list_cap = k_cap * self.attn_mult
        if pair_rows:
            assert self.scan_qn in (2, 4), "row pairs are scanned together"
            # The softmax masks every tile by its keys' row bits.
            self.pair_mask = True
            self.pair_mask_fold = pair_mask_fold
        self.sample_z4 = round(4 * sample_z * sample_z)
        assert abs(self.sample_z4 - 4 * sample_z * sample_z) < 1e-9, "4 z^2 must be an integer"
        assert sample_block == 16 or (sample_block == 1 and sample_stride > 0)
        self.sample_block = sample_block
        # Single keys: each sample lane also stores its score at the sample's index in its row's
        # compact sample array (``FusedDecodeRunner.scores_buffer``), so the gate passes load 8
        # samples per 16 bytes as from 16-key blocks. Row clusters read their samples from shared
        # memory.
        self.sample_compact = sample_stride > 0 and sample_block == 1 and not self.row_clusters
        self.sample_first = (sample_stride // 2) * self.sample_block
        self.sample_period = sample_stride * self.sample_block
        # Named barrier of the scoring warps (gate selection); K2 uses ids 0-7.
        self.gate_barrier_id = 8
        # Named barrier of the rope warps (``_rope_work``).
        self.rope_barrier_id = 9
        # The scoring warps tell the K loader their scan is done; every other warp then starts
        # the attention without it (``early_k_loader``).
        self.scan_done_barrier_id = 10
        self.attn_start_barrier_id = 11
        # Stream-K attention: every cluster attends to an equal share of all rows' planned
        # tiles; a row cut between clusters is split into pieces whose partial outputs (two
        # slots per cluster: its first and its last unit) are combined by the piece that
        # started last.
        self.stream_k = stream_k
        self.sk_slots = 2 * max_active_clusters
        # The split-KV reduction kernel is launched as a programmatic dependent of this kernel.
        self.reducer_after_primary = True
        # A share holds at least the most tiles a row plans, so a row is cut into at most two
        # pieces (``_sk_combine``); with more rows than clusters no share is smaller anyway.
        tile = self.mma_qk_tiler[1]
        self.sk_min_share = self.sk_plan_max(topk, pair_rows, self.list_cap // tile)
        self.sk_snap = self.SK_SNAP * 64 // tile_keys
        # The K loader starts its attention past the CTA's own scan, without the cluster barrier
        # (row clusters build the lists in the cluster's shared memory up to that barrier).
        self.early_k_loader = not self.row_clusters and not self.attend_only and not self.scan_only
        # Who issues each unit's Q loads (see _issue_unit_q): the K loader for row clusters (one
        # unit per CTA) and where the runner asks for it (``q_by_k_loader``).
        self.q_by_k_loader = self.row_clusters or q_by_k_loader
        # With ``q_by_k_loader`` the K loader issues its first unit's Q before polling that unit's
        # row (``q_early``); the QK warp consumes it unused if the unit has no tiles.
        self.q_early = q_early and q_by_k_loader and not self.row_clusters
        # Each sample lane adds its key to its row's histogram itself (``_count_sample``) where
        # the runner asks for it (many scan rows): aggregating a warp's adds first (a bin match
        # per query row) makes the warp holding the sample block lag on its next pair step,
        # but with few rows every pair adds into the same rows' bins and unaggregated adds
        # contend there.
        self.sample_lane_adds = sample_lane_adds
        # The scan loader issues each pair step's page and scale loads from one elected thread in
        # one PTX block (``tma_scan_step``) and carries the scale ring's index and phase, instead
        # of an elected ``cute.copy`` per load and a division per step.
        self.scan_loader_ptx = scan_loader_ptx
        # A second loader warp (the first warp of the third scoring group, idle with two groups)
        # walks the same items and issues the odd pair steps' loads, the loader the even ones:
        # one thread's loop issues a step every ~300 ns, which bounds a CTA pair's scan.
        self.scan_dual_loader = scan_dual_loader
        if scan_dual_loader:
            assert scan_loader_ptx and scan_groups == 2 and not self.row_clusters
            self.scan_helper_warp_id = self.second_compute_warp_ids[0]
        # A second scan MMA warp in the leader (the third scoring group's second warp) issues the
        # odd pair steps' MMAs, the MMA warp the even ones.
        self.scan_dual_mma = scan_dual_mma
        if scan_dual_mma:
            assert scan_groups == 2 and not self.row_clusters
            self.scan_helper_mma_warp_id = self.second_compute_warp_ids[1]
        # The QK warp's registers: with its Q loads at 48, ptxas spills kernel-scope values there
        # and reloads them in the other roles' loops. Per lane of the register file: 8 softmax
        # warps x 144 + 4 correction warps x 152 + 3 x other_reg_num + this <= 2048.
        self.qk_warp_reg_num = self.other_reg_num if self.q_by_k_loader else 64
        # A unit's Q needs only its row (``q_first``, static plans): the QK warp issues it before
        # it polls the row's count; in a selecting launch the first unit's Q goes out as soon as
        # the warp is past its scan MMAs, not after the scan's drain and the cluster barrier
        # (the Q buffers hold nothing of the scan's).
        self.q_first = q_first and not self.q_by_k_loader and not stream_k
        self.early_q = (
            self.q_first
            and not attend_only
            and not scan_only
            and not v3_split
            and not self.row_clusters
        )
        if role_layout:
            # Per lane of a warp group (see ``role_layout``).
            assert (
                self.softmax_reg_num
                + self.correction_reg_num
                + max(self.qk_warp_reg_num, self.other_reg_num)
                + self.launch_reg_num
                + self.ROLE_SCAN_REGS
                <= self.ROLE_WARPS // 4 * self.launch_reg_num
            )
        else:
            assert (
                8 * self.softmax_reg_num
                + 4 * self.correction_reg_num
                + 3 * self.other_reg_num
                + self.qk_warp_reg_num
                <= 2048
            )
        # In-kernel gates without row clusters: each list item selects its rows' gates itself
        # (``_list_gates``), or one gate item per row selects and publishes it (``_scan_gate``).
        # One of the two is compiled in.
        self.list_gates = (
            list_gates and sample_stride > 0 and not self.row_clusters and not attend_only
        )
        # Distributed gates (``dist_gates``, gate items' launches with one query row per scan row):
        # no gate items. Once a row's sample histogram is complete, each CTA that scanned part of
        # it adds the low key bytes of its own tiles' samples in the gate's high byte to the row's
        # low-byte histogram (a low item before its list items, :meth:`_scan_low_pass`); each list
        # pass selects its rows' gates from the two histograms once the second holds every sample
        # of that byte (:meth:`_dist_gates`). No CTA reads a whole row's samples, and every CTA's
        # list pass starts as soon as its own scan is done.
        self.dist_gates = (
            dist_gates
            and sample_stride > 0
            and not self.row_clusters
            and not self.list_gates
            and not attend_only
            and self.scan_qn == 1
        )
        # Sample histograms in shared memory (``smem_sample_hist``, in-kernel gates without row
        # clusters or a sample-first phase): the scoring warps count their samples' high key bytes
        # into this CTA's histograms, one per query row of the scan row, and add each nonzero bin
        # to the row's states histogram once the CTA is past its part of the row, before counting
        # its steps scored (:meth:`_flush_smem_sample_hists`): one global add per bin and CTA
        # instead of one per bin and warp step, all of them on the few bins a row's samples
        # share; only for rows from ``SMEM_SAMPLE_HIST_FROM_SAMPLES`` samples. Two sets by scan
        # row parity (a CTA's next row adds while its last one is flushed), in the gate
        # selection's per-warp histograms (``sHist``), which only the side items use, all of them
        # after a CTA's main items (the Q buffers are not free: with ``early_q`` the first unit's
        # Q lands during the scan).
        self.smem_sample_hist = (
            smem_sample_hist
            and sample_stride > 0
            and not self.row_clusters
            and sample_first == 0
            and not attend_only
        )
        assert not self.smem_sample_hist or 2 * self.scan_qn <= 4 * self.scan_groups
        # Rows of at least this many keys use them (``SMEM_SAMPLE_HIST_FROM_SAMPLES``).
        self.smem_hist_from = SMEM_SAMPLE_HIST_FROM_SAMPLES * sample_stride
        # The gate items' and row clusters' radix selects give each of the 256 histogram bins a
        # scoring thread of its own: at least two scoring groups.
        assert scan_groups >= 2 or sample_stride == 0 or attend_only or self.list_gates, (
            "gate items and row clusters need at least two scoring groups"
        )
        # List items stream their raw scores through a window of rounds (launches with many
        # tiles per CTA, ``LIST_WINDOW_FROM_TILES``), or keep every tile's in the stash.
        self.list_window = list_window
        # Split-KV attention whose splits all run at once (one unit per CTA pair): the splits of
        # a row combine their partials in this kernel instead of K2's reduction kernel
        # (``_split_combine_epilogue``).
        self.split_combine = split_combine and not stream_k and not cluster_combine
        # Two splits per row (``split_kv`` = 2): each split combines its own D tile of the output
        # with its O straight from tensor memory (``_split_combine_tmem_epilogue``).
        self.split_combine_tmem = split_combine_tmem and self.split_combine
        # The split combine writes its partial outputs from one rolled loop over the D tiles with
        # packed scaling (``_sc_partial_d_tile``): the code that runs once per launch and SM is a
        # quarter of the unrolled one's, which counts when it comes from HBM (the model's block).
        self.sc_lean = split_combine_lean and self.split_combine
        # The lean split combine done by the CTAs without an attention unit (a selecting launch
        # whose units leave CTAs idle after the scan): a split only writes its partial and LSE and
        # counts itself in ``states[row, SC_HELPER_WORD + CTA]`` (release); the idle CTAs'
        # correction and compute warps combine one 16-dim chunk of 32 heads at a time
        # (``_sc_helper_combine``), reading 1 KB of each split's partial instead of a split CTA
        # reading 64 KB.
        # The deferred split combine: a split writes its partial and LSE and the kernel after
        # this one (the MLA V absorb, ``v_absorb.FloodgateVAbsorb``) merges them while it loads
        # them. No count, no helpers: the CTAs without an attention unit leave after the scan.
        # The first split of a row marks the row's splits without tiles empty (LSE -inf). Each
        # head's 512 dims of a slot are contiguous, ``[slot][128 heads][512]`` with slot
        # ``row x split_kv + split``; with row pairs every query row has slots of its own,
        # ``[slot][64 heads][512]`` with slot ``(2 x pair + CTA) x split_kv + split``. The LSEs
        # (base 2) at ``slot x heads + head`` (``sc_defer_heads`` heads per slot).
        self.sc_defer = (
            split_combine_defer and self.sc_lean and not self.split_combine_tmem
            and row_cluster_pairs == 0
        )  # fmt: skip
        self.sc_defer_heads = 64 if pair_rows else 128
        self.sc_helpers = (
            split_combine_helpers and self.sc_lean and not self.split_combine_tmem
            and (not attend_only or attend_helpers) and (not v3_split or split_combine_helpers_v3)
            and row_cluster_pairs == 0 and not self.sc_defer
        )  # fmt: skip
        # (``role_layout``: the scoring warps have no attention role; no split combine there.)
        assert not (role_layout and self.sc_helpers)
        # Attend-only launches with ``attend_early`` (K3's all-pairs plan, programmatic dependent
        # launch): no scan barriers and no barrier after the (empty) scan; the K loader polls its
        # first unit's row and loads its first list entries before the dependency wait (the RoPE
        # kernel: this step's queries and KV rows), which it takes right before its first KV copy;
        # the QK warp takes it right before its first Q load (after its row poll unless
        # ``q_first``); the other warps wait at the start.
        self.attend_early = (
            attend_early and attend_only and not self.row_clusters and pdl
            and not self.q_by_k_loader
        )  # fmt: skip
        self.attend_q_early = (
            attend_q_early
            and attend_only
            and pdl
            and not self.attend_early
            and not self.row_clusters
            and not (stream_k and sk_kept)
            and not self.q_by_k_loader
        )
        # Attend-only launches with helpers (``attend_helpers``): the count words a launch adds to
        # alternate with its epoch (the launch's index among its group's attend-only launches;
        # parity in the scan plan tensor): the words of the other parity belong to the previous
        # launch (or its group's selecting launch), complete once the dependency wait returns,
        # and the launch zeroes them for the next one. The group's states are cleared before its
        # selecting launch, so its first attend-only launch (epoch 1) finds its words zero.
        # The helpers merge a row's splits this many at a time, every load of a group issued
        # before its math (a single pass over all ``SC_MAX_SPLITS`` holds too many piece
        # registers: ptxas then issues part of the loads after the first weights).
        assert 1 <= sc_helper_group <= self.SC_MAX_SPLITS
        self.sc_helper_group = sc_helper_group
        # The two-split (TMEM) combine walks a D tile's 16-dim chunks in run-time loops, each
        # chunk loaded from tensor memory as it is used: its code runs once per launch, at the
        # very end, and an unrolled body is fetched cold chunk by chunk.
        self.sc_compact = sc_compact and self.split_combine_tmem
        # The scan's index-K pages and key scales (read once) load with an L2 evict-first hint,
        # so the stream does not push the kernel's code and the attention's data out of L2; with
        # ``scan_evict_min_keys`` only when the rows' keys add up to at least that many (worked
        # out by the loader at run time, else an evict-normal hint).
        self.scan_evict_first = scan_evict_first
        self.scan_evict_min_keys = scan_evict_min_keys
        # An all-pairs plan whose rows x splits leave the last CTA pair without an attention
        # unit: that pair takes no RoPE share, scans nothing (with sampled gates it takes no gate
        # items, and the step's scan plan covers the other pairs) and, from the dependency
        # wait's return, rehearses one unit (row 0, split 0, WARMUP_TILES full tiles of
        # zero-filled keys: no KV row read, with ``kv_inplace`` no peer V gathered either; every
        # tile rescales O) with every global store, atomic and wait of the split combine
        # predicated off, so the attention and epilogue code is in L2 when the real units first
        # run it (``code_warmup``; it comes from HBM otherwise: the model's o_proj-sized GEMM
        # before the block evicts it). The rehearsal writes no global memory and makes no atomic
        # or release; it reads row 0's queries (which the other CTAs' RoPE may still be writing),
        # list words and workspace, all discarded. It holds only its own CTAs' tensor memory,
        # shared memory and barriers, and takes no helper tasks.
        self.code_warmup = (
            code_warmup
            and not self.q_first
            and self.sc_lean
            and not self.split_combine_tmem
            and not v3_split
            and not stream_k
            and not v_gather
            and not split_k_loader
            and row_cluster_pairs == 0
            and not attend_only
        )
        # A selecting launch with given gates works out its stream-K share from a register table
        # of all rows' plans (``_row_table``: every length loaded at once) instead of four walks
        # over the lengths in global memory (``_row_at``), up to ``SK_TABLE_LANE_ROWS`` x 32
        # attention rows: the scan loader does it after its scan, and every attention role but
        # the K loader waits for it at the cluster barrier. With in-kernel gates the walks are
        # hidden behind the gate selects and list passes.
        self.sk_share_regs = sk_share_regs and stream_k and (attend_only or sample_stride == 0)
        # Given gates: the list warps poll their keep masks' barriers without suspending, sleeping
        # this many ns between polls (-1: the suspending wait). A warp woken from the suspending
        # wait runs its next instructions slowly: an item's first batch of keep masks took 2.7-3.5
        # us to list instead of ~1.
        self.list_spin = list_spin if sample_stride == 0 else -1
        # Pairs with an attention unit fewer scan up to this many pair steps more
        # (``_slice_bounds``; given gates, whole-row units round-robin over the pairs).
        self.scan_unit_steps = scan_unit_steps if sample_stride == 0 and not stream_k else 0
        # Attention rows per scan row (the units the weighted slices count): its query rows, or
        # with row pairs its pairs.
        self.scan_attn_rows = self.scan_qn // self.attn_mult if self.given_rows else 1
        # Given gates: each row's segment of a slice is scanned from its newest pair step down
        # (``_scan_next_newest``, ``_item_step``), so the keys a row's lists reserve first, the
        # ones a list cap keeps, are its newest.
        self.scan_newest_first = scan_newest_first and sample_stride == 0 and not v3_split
        # The scan plan from all rows' lengths loaded at once (many rows) or walked (few rows).
        self.scan_plan_regs = scan_plan_regs and not self.row_clusters
        # The scan plan comes from a launch for the step (``scan_plan.scan_plan``).
        self.scan_plan_given = scan_plan_given and not self.row_clusters
        # Role split (``v3_split``): only the last S CTA pairs scan, taking the rows' items
        # (``chunk_steps`` pair steps of one row; rows in order) round-robin, so the rows' lists
        # complete in row order while the scan runs; the other pairs start their attention at
        # once and wait for each row as it completes. Stream-K shares are weighted: the
        # scanning pairs take ``share`` per mille of all rows' planned tiles between them (the
        # last rows, attended after their scan), the others the rest. S and ``share`` are
        # runtime values, words ``V3_PAIRS_WORD`` / ``V3_SHARE_WORD`` of row 0 of the scan plan
        # tensor (unused otherwise). Needs given gates and stream-K.
        self.v3_split = v3_split
        # List protocol v2 (given gates): the caller filled the lists with -1 when it cleared the
        # states. A list warp reserves a batch's slots and counts its steps with one 64-bit add
        # to the row's (count, steps) words, so a row's count is final once every step is
        # reserved, and its entry stores are the publication: a unit's first two tiles reload an
        # entry still -1 below the count (_entries_ready). The item's written steps are still
        # released, in word 2, for the tiles past them (_written_wait).
        self.list_v2 = (
            list_v2
            and sample_stride == 0
            and not self.row_clusters
            and not (v3_split and sample_first > 0)
            and not self.attend_only
            and not self.scan_only
            and not self.v_gather
            and not self.split_k_loader
        )
        # With the role split (or ``list_tile_checks``), instead of waiting for the row's written
        # steps before a unit's first copy (_written_wait), every tile past the first two checks
        # its own entries (_tile_entries_ready), which were loaded two tiles ahead.
        self.list_v2_tile_checks = self.list_v2 and (v3_split or list_tile_checks)
        # Test hook: every list warp stores a batch's entries this long after reserving their
        # slots (the readers then find -1 below a final count and reload).
        self.list_v2_late_ns = list_v2_late_ns if self.list_v2 else 0
        # The scan's head: the scan loader initializes its barriers from all lanes at once, and
        # every warp loads the first 32 scan rows' lengths at the kernel's start (before the
        # barriers), so up to 32 rows' slices take no further loads.
        self.scan_head = scan_head and not self.attend_only
        # A selecting launch's stream-K shares split the rows' kept tiles instead of their
        # planned ones (``_kept_table``): the scan loader waits until every row's list is
        # counted, so each pair's share is its part of the attention that actually runs however
        # unevenly the gates keep keys. Up to ``SK_TABLE_LANE_ROWS`` x 32 attention rows; not with
        # the role split, whose attending pairs start before the scan ends.
        self.sk_kept = (
            sk_kept and stream_k and not scan_only and not v3_split and not self.row_clusters
        )
        # Sample-first gates (``sample_first`` = s pages, with the role split): every row's
        # index-K pages q = s k + s / 2 are scanned first (sample items, all rows); the
        # samples' fp16 scores are stored at their positions and their high bytes counted, as
        # with in-kernel gates; once a row's samples are scored one CTA selects its gate (the
        # ceil(e + z sqrt(e))-th highest sample, e = topk n / L: ``SampleSpec(s, 64)``) and
        # lists the sample keys at or above it; the main items then scan the other pages
        # against the published gate (the sample pages are skipped). Rows that keep every key
        # have no sample phase. With several query rows per scan row (``given_rows``) the
        # scan row's sample phase is shared: each query row's sample scores and high bytes
        # are kept (query row q sees ``length - (scan_qn - 1 - q)`` keys), every attention
        # row of a scan row with a sample phase has a gate item (both rows' gates and the
        # union of their sample keys for a row pair; a query row that keeps every key gets
        # gate -inf), and the main items carry every query row's published gate.
        self.sample_first_pages = sample_first
        # Sample-first rescan (``sample_first_rescan``): the gate item only selects and publishes
        # the gate, and the main items load and score the sample pages again (their scores are
        # bit-identical to the stored ones), so the sample keys at or above the gate are listed
        # with the main keys: 1 / s more scan bytes instead of a list pass on the gate's CTA.
        self.sf_rescan = sample_first_rescan and sample_first > 0
        if sample_first > 0:
            assert v3_split and sample_stride == 0
            assert sample_first in (4, 8) and page_size == 64
            self.sample_block = 64
            self.sample_first = (sample_first // 2) * 64
            self.sample_period = sample_first * 64
            self.sample_z = sample_first_z
            self.sample_z4 = round(4 * sample_first_z * sample_first_z)
            assert abs(self.sample_z4 - 4 * sample_first_z * sample_first_z) < 1e-9
            assert scan_groups >= 2, "the gate's radix select needs two scoring groups"
        if v3_split:
            assert sample_stride == 0, "role split: given gates"
            assert not self.row_clusters and not attend_only
            assert not self.scan_plan_given
        # ``unit_shared`` (static plans of whole rows; the runner asks for it where CTA pairs
        # attend to several rows): the K loader, the first role to know a unit's row complete
        # and its count, publishes both in one shared-memory word once it has them
        # (``UNIT_ROW_SHIFT``). The other roles reach the unit later; their poll's lane 0 takes
        # the count from that word if it names their row (else it polls), and the softmax,
        # correction and V warps take the count from it too (:meth:`_row_total`): no global
        # load at their unit starts, which fall into the previous row's epilogue stores. The
        # word is the first piece of a unit descriptor: what a unit's other roles need comes
        # from the K loader, the only role that reads the list state.
        self.unit_shared = (
            unit_shared
            and not stream_k
            and not self.row_clusters
            and not self.attend_early
            and not self.list_v2
            and not self.code_warmup
        )
        if self.unit_shared:
            assert self.list_cap < (1 << self.UNIT_ROW_SHIFT)
        # ``tile_desc`` (static plans of whole rows or stream-K, one softmax warpgroup, in-place
        # V; 64-key tiles, or the resident form's 32-key ones): the attention roles' tile loops
        # end on the K loader's tile descriptors
        # instead of a tile count known at the unit's start. The K loader, the only role that
        # reads the list state, writes a descriptor per tile before it commits the tile's K
        # stage: the valid keys of each CTA's half of the tile, whether it is its row's last and
        # first, and its index in the row (``DESC_*``). Every other role reads a tile's descriptor after its first
        # wait of the tile, which the stage's commit precedes (QK: the stage full; V warp: the
        # tile's QK done; softmax: S landed; PV: P stored; correction: the tile's factor), so
        # none of them polls a row, loads its count or reads the list state at a unit's start.
        # The V warp, which reads the row's list itself (the peer's keys), waits at a unit's
        # start for the K loader's unit word in shared memory: the list may not be read before
        # the K loader has found the row complete.
        # Units are still taken in the scheduler's order; the descriptors are what a K loader
        # that runs on into the next row's tiles would hand the roles.
        # With stream-K (not the role split) a unit is a whole row or one of the two pieces of
        # a cut row. The K loader, which knows the row's tiles, says in the descriptors what
        # becomes of the unit's output (``DESC_CUT_BIT``, ``DESC_TAIL_BIT``, ``DESC_VOID_BIT``):
        # a piece is cut only if the row's other piece has tiles too, so a cut row always
        # combines two partials; a head whose tail has none is a whole row; and a tail without
        # tiles is a void unit of one masked tile, which every role runs like any other, so
        # no role needs the row's tile count to tell an empty unit. The correction warps
        # count a cut piece's arrival at the unit's start from the K loader's unit word
        # (``UNIT_CUT_BIT``; the runner keeps the rows within ``UNIT_ROW_BITS``) and pick the
        # epilogue from the last tile's descriptor, not from the scheduler's state.
        self.tile_desc = (
            tile_desc
            and self.one_softmax
            and (tile_keys == 64 or res_smem)
            and self.kv_inplace
            and not self.v_gather
            and not self.split_k_loader
            and not (stream_k and self.v3_split)
            and not self.row_clusters
            and not self.attend_early
            and not self.list_v2
            and not self.code_warmup
        )
        if self.tile_desc:
            assert self.half_tile < (1 << self.DESC_HALF_BITS)
            assert self.list_cap < (1 << self.UNIT_ROW_SHIFT)
        # ``concurrent`` (the 20-warp role layout on the resident 32-key form, given gates,
        # descriptors, whole-row units a pair both scans and attends): the attention's warps
        # do not wait for the scan. Each CTA's scoring group enqueues the KV-pool rows it keeps
        # in the CTA's queue (``Q_*``); the K loader forms a tile as soon as both CTAs of the
        # pair have 32 more ids of the unit, or with what is left once both have closed it
        # (:meth:`_queue_tile`), takes its own CTA's ids from its queue, and the peer re-read
        # warp reads the peer's ids from the peer's queue. No attention role reads the row
        # lists, which the list warp still writes for the launch's readers.
        # ``concurrent_stub`` (tests of the attention's side): the idle warp fills the queues
        # from the finished lists instead of the scoring group (:meth:`_queue_stub`).
        self.concurrent = (
            concurrent
            and self.role_layout
            and self.res_smem
            and self.tile_desc
            and self.one_softmax
            and sample_stride == 0
            and not stream_k
            and not attend_only
        )
        self.concurrent_stub = concurrent_stub and self.concurrent
        # ``seam`` (64-key tiles with descriptors, static plans of whole rows, given gates): a
        # CTA's first attention unit starts on its row's first written list entries instead of
        # the complete list (``PRIME_SLOT0``).
        self.seam = seam
        # (The most tiles a first unit is primed with: ``SEAM_TILES`` unless the launch asks.)
        self.seam_tiles = seam_tiles
        if seam:
            assert self.tile_desc and not self.stream_k and sample_stride == 0
            assert not attend_only and not self.list_v2 and not self.pair_rows
            assert kv_inplace and kv_rope_ring and not res_smem and not self.row_clusters
            assert not self.unit_shared and not self.code_warmup and not self.concurrent
        # ``seam_early``: the K loader starts its attention when its scan role ends, without
        # waiting for the CTA's scoring warps: its first tile goes into the K ring's first
        # stage, which the scan never uses (``k_v_first``; its rope into the rope ring, free
        # with ``scan_q_v``), and it waits for the scoring warps before its second tile
        # (:meth:`load_tma_qk`), whose stage the scan's ring holds until then.
        self.seam_early = seam_early
        if seam_early:
            assert seam and self.k_v_first and self.scan_q_v and self.early_k_loader
            assert scan_ring_extra == 0
        self.scan_done_threads = (scan_groups * 4 + 1) * self.threads_per_warp
        # ``seam_qk``: the QK warp (the scan's MMA warp) leaves the scan phase with the K loader,
        # at the scan-done barrier of the CTA's scoring warps, instead of at the cluster's
        # barrier and the attention's start: its start (its Q, its unit's poll) is done by the
        # time the K loader's copies land, and the first tile's QK is issued once its K and Q
        # are in. The scan's accumulators then start past the S stages' columns
        # (``scan_acc_offset``), another warp invalidates the scan's barriers, and the QK warp
        # is not among the warps that wait for the tensor memory pointer (it has it from its
        # scan role) or for the attention's start. With ``seam_early`` neither role waits at
        # that barrier: the QK warp goes on when its scan role ends and issues the primed
        # tile's QK while the scan's other roles finish.
        self.seam_qk = seam_qk
        if seam_qk:
            assert not self.role_layout and self.early_k_loader and not res_smem
            # (A stream-K share is the scan loader's, published by the cluster barrier this
            # warp no longer waits for.)
            assert sample_stride == 0 and not stream_k
            self.tmem_ptr_sync_bar = pipeline.NamedBarrier(
                barrier_id=1,
                num_threads=self.threads_per_warp
                * (1 + self.num_total_compute_warps + self.num_compute_warps),
            )
        assert not self.concurrent or self.concurrent_stub != self.scan_queue, (
            "concurrent: the queues are filled by the scoring group or by the stub"
        )
        if self.concurrent:
            # The tensor memory pointer's barrier: the attention's ten warps only (QK, PV,
            # softmax, correction). The scoring warps, which pass it after their scan
            # otherwise, are still scanning when the attention starts.
            self.tmem_ptr_sync_bar = pipeline.NamedBarrier(
                barrier_id=1,
                num_threads=self.threads_per_warp * (2 + 2 * self.num_compute_warps),
            )

    def _setup_attributes(self):
        super()._setup_attributes()
        # The P buffer keeps its bytes at any tile size (the scan's control words live in it);
        # with ``res_smem`` the P pipeline has the buffer's last two stages.
        self.p_buf_stages = self.p_mma_stage * 128 // self.mma_qk_tiler[1]
        if not self.res_smem:
            self.p_mma_stage = self.p_buf_stages
        # Scan accumulators (fp16, index_heads columns per stage) at the start of tensor memory:
        # K2 is idle while the scan runs. ``resident``: after the attention's columns.
        self.scan_acc_offset = 0
        if self.resident:
            attn_cols = self.correction_factor_offset + self.tmem_corr_stage_cols * self.p_cor_stage
            assert attn_cols == self.attn_tmem_cols, (attn_cols, self.attn_tmem_cols)
            self.scan_acc_offset = attn_cols
            assert attn_cols + self.scan_acc_stages * self.scan_n <= 512
        elif self.seam_qk:
            # Past the S stages: the first tiles' QK may be issued while the scan's last
            # steps are scored.
            self.scan_acc_offset = self.tmem_o_offset
            assert self.scan_acc_offset + self.scan_acc_stages * self.scan_n <= 512

    @cute.jit
    def __call__(
        self,
        q_latent: cute.Tensor,
        q_rope: cute.Tensor,
        kv_pool: cute.Tensor,
        sel_idx: cute.Tensor,
        o: cute.Tensor,
        lse: cute.Tensor,
        workspace: Optional[cute.Tensor],
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        idx_kv: cute.Tensor,
        idx_q: cute.Tensor,
        idx_w: cute.Tensor,
        idx_bt: cute.Tensor,
        mla_bt: cute.Tensor,
        mla_block_scale: cutlass.Int32,
        mla_block_offset: cutlass.Int32,
        ctx_lens: cute.Tensor,
        attn_lens: cute.Tensor,
        scan_plan: cute.Tensor,
        gates: cute.Tensor,
        lists: cute.Tensor,
        states: cute.Tensor,
        progress: cute.Tensor,
        scores: cute.Tensor,
        softmax_scale: cutlass.Float32,
        output_scale: cutlass.Float32,
        refresh_scale: Optional[cute.Tensor],
        refresh_budget: Optional[cutlass.Int32],
        gates2: Optional[cute.Tensor],
        gate_sig: Optional[cute.Tensor],
        gate_q: Optional[cute.Tensor],
        gate_w: Optional[cute.Tensor],
        gate_mu: Optional[cute.Tensor],
        gate_hist: Optional[cute.Tensor],
        gate_nf: Optional[cute.Tensor],
        gate_slots: Optional[cute.Tensor],
        gate_coef: Optional[cute.Tensor],
        gate_unit: Optional[cute.Tensor],
        gate_rows: Optional[cute.Tensor],
        gate_out: Optional[cute.Tensor],
        gate_out2: Optional[cute.Tensor],
        gate_verify: Optional[cute.Tensor],
        gate_rec_base: Optional[cutlass.Int32],
        rope_fq: cutlass.Int64,
        rope_qpe: cutlass.Int64,
        rope_qpe_st: cutlass.Int32,
        rope_qpe_sh: cutlass.Int32,
        rope_lat: cutlass.Int64,
        rope_lat_st: cutlass.Int32,
        rope_cs: cutlass.Int64,
        rope_kvl: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        """Run the fused decode.

        ``sel_idx`` only provides the row count (``sel_idx.shape[1]``); ``cache_seqs`` holds
        ``k_cap`` for every row; with ``split_kv > 1`` every row's attention is split into
        ``split_kv`` ranges of its list tiles (partial outputs in ``workspace``, combined by
        K2's reduction kernel); with ``trace_progress``, ``progress`` ([CTAs, 8] int32)
        receives per-CTA progress counters (see :meth:`_progress`). See
        :class:`FusedDecodeRunner` for the other tensors. With ``fuse_rope``, the ``rope_*``
        addresses (bf16 ``fused_q`` [T * H, 576], ``q_pe`` [T, H, 64] with token / head strides,
        ``latent`` [T, 576] with its token stride, fp32 ``cos_sin`` [positions, 128] and int32
        ``kv_lens`` [requests]) are the inputs of ``rope_quant_append`` (unused otherwise). With
        ``analytic_gate``, the ``gate_*`` tensors are the analytic gate's (see
        :class:`FusedDecodeRunner`; None otherwise).
        """
        self._run_fused(
            q_latent,
            q_rope,
            kv_pool,
            sel_idx,
            o,
            lse,
            None,
            workspace,
            split_kv,
            cache_seqs,
            None,
            None,
            None,
            softmax_scale,
            output_scale,
            refresh_scale,
            refresh_budget,
            gates2,
            (
                gate_sig,
                gate_q,
                gate_w,
                gate_mu,
                gate_hist,
                gate_nf,
                gate_slots,
                gate_coef,
                gate_unit,
                gate_rows,
                gate_out,
                gate_out2,
                gate_verify,
                gate_rec_base,
            ),
            idx_kv,
            idx_q,
            idx_w,
            idx_bt,
            mla_bt,
            mla_block_scale,
            mla_block_offset,
            ctx_lens,
            attn_lens,
            scan_plan,
            gates,
            lists,
            states,
            progress,
            scores,
            (rope_fq, rope_qpe, rope_qpe_st, rope_qpe_sh, rope_lat, rope_lat_st, rope_cs, rope_kvl),
            stream,
        )

    # ----------------------------------------------------------------------------------------
    # Scan bookkeeping shared by the scan warps and the correction warps.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def _n_steps(self, length: cutlass.Int32) -> cutlass.Int32:
        """Pair steps (two 128-key index tiles each) of a row of ``length`` keys."""
        return ((length + self.scan_tile - 1) // self.scan_tile + 1) // 2

    @cute.jit
    def _n_samples(self, length: cutlass.Int32) -> cutlass.Int32:
        """Sample keys at positions below ``length`` (``SampleSpec.count``)."""
        if cutlass.const_expr(self.sample_block == 1):
            # 128 / s in each full tile, those of the last tile from its phase on.
            tiles = length // self.scan_tile
            rest = cutlass.max(
                length - tiles * self.scan_tile - tiles % self.sample_stride, cutlass.Int32(0)
            )
            n = (
                tiles * (self.scan_tile // self.sample_stride)
                + (rest + self.sample_stride - 1) // self.sample_stride
            )
        else:
            x = cutlass.max(length - self.sample_first, cutlass.Int32(0))
            full = x // self.sample_period
            n = full * self.sample_block + cutlass.min(
                x - full * self.sample_period, cutlass.Int32(self.sample_block)
            )
        return n

    @cute.jit
    def _single_sample(self, pos):
        """Single keys: whether key ``pos`` is a sample (tile t samples keys 128 t + (t mod s)
        + j s, ``SampleSpec.rotate``)."""
        return pos % self.sample_stride == (pos // self.scan_tile) % self.sample_stride

    @cute.jit
    def _gate_rank(self, length: cutlass.Int32) -> cutlass.Int32:
        """Rank of the row's gate among its samples, ``ceil(e + z sqrt(e))`` with
        ``e = topk n / L``, or 0 when the row keeps every key (``SampleSpec.rank``: with
        ``z > 0`` the smallest ``r`` with ``r L - T >= 0`` and ``4 (r L - T)^2 >= 4 z^2 T L``,
        ``T = topk n``, from an fp32 estimate)."""
        n = self._n_samples(length)
        big_l = cutlass.max(length, cutlass.Int32(1))
        rank = cutlass.max((self.topk * n + big_l - 1) // big_l, cutlass.Int32(1))
        if cutlass.const_expr(self.sample_z4 > 0):
            t = cutlass.Int64(self.topk) * cutlass.Int64(n)
            ll = cutlass.Int64(big_l)
            e = cutlass.Float32(self.topk * n) / cutlass.Float32(big_l)
            est = e + cutlass.Float32(self.sample_z) * cute.math.sqrt(e, fastmath=True)
            rank = cutlass.max(cutlass.Int32(est), cutlass.Int32(1))
            # The estimate is within one of the exact rank: step down while r - 1 qualifies,
            # then up while r does not.
            for _ in cutlass.range_constexpr(3):
                d = cutlass.Int64(rank - 1) * ll - t
                down = cutlass.Int32(0)
                if rank > 1:
                    if d >= 0:
                        if 4 * d * d >= self.sample_z4 * t * ll:
                            down = cutlass.Int32(1)
                rank = rank - down
            for _ in cutlass.range_constexpr(3):
                d = cutlass.Int64(rank) * ll - t
                up = cutlass.Int32(1)
                if d >= 0:
                    if 4 * d * d >= self.sample_z4 * t * ll:
                        up = cutlass.Int32(0)
                rank = rank + up
        if length <= self.topk or rank > n:
            rank = cutlass.Int32(0)
        return rank

    # Index-K pages of a CTA's first scan steps prefetched into L2 at the kernel's start.
    SCAN_PLAN_PREFETCH_PAGES = 4

    @cute.jit
    def _load_plan(self, mScanPlan: cute.Tensor, cluster):
        """The step's plan of CTA pair ``cluster``: ``(row0, off0, p0, p1, lens0)`` (lane ``l``:
        the scan length of row ``row0 + l``)."""
        return (
            mScanPlan[(cluster, 0)],
            mScanPlan[(cluster, 1)],
            mScanPlan[(cluster, 2)],
            mScanPlan[(cluster, 3)],
            mScanPlan[(cluster, 4 + cute.arch.lane_idx())],
        )

    @cute.jit
    def _scan_range(
        self,
        mCtxLens: cute.Tensor,
        cluster,
        clusters,
        mScanPlan: cute.Tensor,
        plan_pre=None,
        pre_len=None,
        warm=None,
    ):
        """This cluster's slice of the scan (see :meth:`_scan_range_all`; with row clusters,
        :meth:`_scan_range_row`) and, without row clusters, in lane ``l`` the scan length of the
        slice's row ``row0 + l`` (the last row's past the rows; see :meth:`_scan_len_value`).
        With ``warm`` 1 (``code_warmup``) the last cluster's slice is empty and the others
        split the steps."""
        if cutlass.const_expr(self.row_clusters):
            row0, off0, p0, p1 = self._scan_range_row(mCtxLens, cluster)
            lens0 = None
        elif cutlass.const_expr(self.concurrent):
            row0, off0, p0, p1, lens0 = self._scan_range_conc(mCtxLens, cluster, clusters)
        elif cutlass.const_expr(self.scan_plan_given):
            # Planned for the step (scan_plan.scan_plan), loaded at the kernel's start; with
            # ``warm`` 1 for the other clusters.
            row0, off0, p0, p1, lens0 = plan_pre
            if cutlass.const_expr(warm is not None):
                if cluster >= clusters - warm:
                    p0 = p1
        elif cutlass.const_expr(self.v3_split):
            # Role split: the scan loader walks its round-robin items itself (_rr_find); the
            # slice fields are unused.
            zero = cutlass.Int32(0)
            row0, off0, p0, p1, lens0 = zero, zero, zero, zero, zero
        elif cutlass.const_expr(warm is not None):
            n = clusters - warm
            row0, off0, p0, p1, lens0 = self._scan_range_all(
                mCtxLens, cutlass.min(cluster, n - 1), n, pre_len
            )
            if cluster >= n:
                p0 = p1
        else:
            row0, off0, p0, p1, lens0 = self._scan_range_all(mCtxLens, cluster, clusters, pre_len)
        return row0, off0, p0, p1, lens0

    @cute.jit
    def _sf_pages(self, length: cutlass.Int32) -> cutlass.Int32:
        """Sample-first: the row's sample pages (pages q = s k + s / 2 below ``length``)."""
        s = self.sample_first_pages
        n_pages = (length + self.idx_page - 1) // self.idx_page
        cnt = cutlass.Int32(0)
        if n_pages > s // 2:
            cnt = (n_pages - s // 2 + s - 1) // s
        return cnt

    @cute.jit
    def _sf_steps(self, length: cutlass.Int32) -> cutlass.Int32:
        """Sample-first: pair steps of the row's sample phase (four sample pages each, CTA c
        taking the step's sample pages 2 c, 2 c + 1), none for a row that keeps every key."""
        steps = cutlass.Int32(0)
        if self._gate_rank(length) > 0:
            per = 2 * self.idx_pages_per_tile
            steps = (self._sf_pages(length) + per - 1) // per
        return steps

    @cute.jit
    def _sf_gate(self, states_base: cutlass.Int64, row, sf_row) -> cutlass.Float32:
        """Sample-first: row ``row``'s published gate (waits for it), -inf without a sample
        phase."""
        gate = cutlass.Float32(-math.inf)
        if sf_row != 0:
            state = self._state_addr(states_base, row)
            v = ld_acquire_gpu(state + 12)
            while v == 0:
                nanosleep(cutlass.Int32(128))
                v = ld_acquire_gpu(state + 12)
            lo, _ = unpack_f16x2(v & cutlass.Int32(0xFFFF))
            gate = cutlass.Float32(lo)
        return gate

    @cute.jit
    def _sf_row_gates(self, scan: SimpleNamespace, srow, sf_row) -> cutlass.Float32:
        """Sample-first ``given_rows``: in lane ``l``, the published gate of query row
        ``l % scan_qn`` of scan row ``srow`` (waited for), -inf without a sample phase."""
        q = cute.arch.lane_idx() % self.scan_qn
        qrow = cutlass.min(srow * self.scan_qn + q, scan.batch - 1)
        return self._sf_gate(scan.states_base, qrow, sf_row)

    @cute.jit
    def _scan_load_rr(
        self, scan, ring, sc_ring, islot, tIKg, tIKs, tISg, tISs, tIQg, tIQs, tIWg, tIWs,
        helper: cutlass.Constexpr = False,
    ):  # fmt: skip
        """Role split loader: this pair's round-robin items (rank ``r`` of the ``S`` scanning
        pairs takes items ``r, r + S, ...`` of all rows' items, rows in order); with
        sample-first gates first the sample items, then the gate items of rows ``r + k S``,
        then the main items. Returns the rings' and item slots' states. The ``helper`` loader
        walks the same items, publishing none (see :meth:`scan_load`)."""
        # The plan's words and the first 32 rows' lengths (and given gates) load together: the
        # first item's lookup then waits only for its block ids.
        rr_s = scan.mScanPlan[(0, self.V3_PAIRS_WORD)]
        rr_chunk = scan.mScanPlan[(0, self.V3_CHUNK_WORD)]
        r0 = cutlass.min(cute.arch.lane_idx(), scan.srows - 1)
        len0 = self._scan_len(scan.mCtxLens, r0)
        gate0 = cutlass.Float32(0.0)
        if cutlass.const_expr(self.scan_qn == 1):
            gate0 = scan.mGates[r0]
        pre = (len0, gate0)
        if cutlass.const_expr(self.gate_counts and self.scan_qn == 1):
            # (Lane l: row l's second gate.)
            pre = (len0, gate0, scan.mGates2[r0])
        rr_s = cute.arch.make_warp_uniform(rr_s)
        rank = scan.cluster - (scan.clusters - rr_s)
        # Pair steps per item (V3_CHUNK_WORD; 0 or out of range: chunk_steps).
        rr_chunk = cute.arch.make_warp_uniform(rr_chunk)
        if rr_chunk == 0 or rr_chunk > self.chunk_steps:
            rr_chunk = cutlass.Int32(self.chunk_steps)
        steps = cutlass.Int32(0)
        item_i = cutlass.Int32(0)
        if cutlass.const_expr(self.sample_first_pages > 0):
            ring, sc_ring, islot, steps, item_i = self._rr_phase(
                scan, True, rank, rr_s, rr_chunk, pre, ring, sc_ring, islot, steps, item_i,
                tIKg, tIKs, tISg, tISs, tIQg, tIQs, tIWg, tIWs, helper,
            )  # fmt: skip
            if cutlass.const_expr(not helper):
                # Gate items go to the last ranks: items are dealt from rank 0, so these have
                # the fewest sample and main items to delay the gate or be delayed by it.
                g_rank = rank
                if rank >= 0:
                    g_rank = rr_s - 1 - rank
                islot = self._load_gate_items_sf(scan, islot, g_rank, rr_s)
        ring, sc_ring, islot, steps, item_i = self._rr_phase(
            scan, False, rank, rr_s, rr_chunk, pre, ring, sc_ring, islot, steps, item_i,
            tIKg, tIKs, tISg, tISs, tIQg, tIQs, tIWg, tIWs, helper,
        )  # fmt: skip
        if cutlass.const_expr(not helper):
            if cute.arch.lane_idx() == 0:
                self._stamp_v3(scan, 3)
        return ring, sc_ring, islot


    @cute.jit
    def _rr_phase(
        self, scan, sample: cutlass.Constexpr, rank, rr_s, rr_chunk, pre, ring, sc_ring, islot,
        steps, item_i,
        tIKg, tIKs, tISg, tISs, tIQg, tIQs, tIWg, tIWs, helper: cutlass.Constexpr = False,
    ):  # fmt: skip
        """One phase of the role split loader (sample items with ``sample``, else main items;
        ``pre``: row ``l``'s length and given gate in lane ``l``, for rows 0-31): publishes each
        item (row, first step, steps, length, gate, kind, has a sample phase) and issues its
        steps. Main items carry the row's given gate; with sample-first gates the scoring warps
        wait for the row's published gate, or with several query rows per scan row the item
        carries theirs (waited for here). The ``helper`` loader walks the same items and only
        issues its steps."""
        lane = cute.arch.lane_idx()
        sItem = scan.sItem
        sItemF = cute.recast_tensor(sItem, cutlass.Float32)
        kind = self.ITEM_SAMPLE if sample else self.ITEM_MAIN
        # Even items (V3_CHUNK_WORD -2): the phase's items (0: off), and its pair steps.
        even_n = cutlass.Int32(0)
        even_t = cutlass.Int32(1)
        if rr_chunk < 0:
            # The phase's pair steps of all rows over the scanning pairs (every pair computes
            # the same).
            total = cutlass.Int32(0)
            for r in cutlass.range(lane, scan.srows, 32, unroll=1):
                length_r = pre[0]
                if r >= 32:
                    length_r = self._scan_len(scan.mCtxLens, r)
                if cutlass.const_expr(sample):
                    total = total + self._sf_steps(length_r)
                else:
                    total = total + self._n_steps(length_r)
            for d in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << d)
            # Past one wave of chunk_steps-step items (every scanning pair taking one item per
            # wave), with -2 or -3 every pair takes one item per wave.
            wave = rr_s * self.chunk_steps
            if total > 0 and (rr_chunk == -2 or (rr_chunk == -3 and total > wave)):
                even_n = (total + wave - 1) // wave * rr_s
                even_t = total
            rr_chunk = cutlass.min(
                cutlass.max((total + rr_s - 1) // rr_s, 1), cutlass.Int32(self.chunk_steps)
            )
            rr_chunk = cute.arch.make_warp_uniform(rr_chunk)
        even = (cute.arch.make_warp_uniform(even_n), cute.arch.make_warp_uniform(even_t))
        item_0 = item_i
        rr_g = rank
        # The 32-row window (none yet: the first lookup moves it to rows 0-31, from ``pre``).
        rr_base = cutlass.Int32(-32)
        rr_n = cutlass.Int32(0)
        rr_incl = cutlass.Int32(0)
        rr_len = cutlass.Int32(0)
        rr_gl = cutlass.Float32(0.0)
        rr_sl = cutlass.Int32(0)
        # The current item (none yet).
        row = cutlass.Int32(0)
        begin = cutlass.Int32(0)
        count = cutlass.Int32(0)
        length = cutlass.Int32(0)
        gate = cutlass.Float32(0.0)
        blk_reg = cutlass.Int32(0)
        blk_reg2 = cutlass.Int32(0)
        gq = cutlass.Float32(0.0)
        g2 = cutlass.Float32(0.0)
        sf_row = cutlass.Int32(0)
        item_i = item_i - 1
        # One lookup per item, in one place (this code runs cold at the launch's start): the
        # next item is looked up after the current one's first step went out (its dependent
        # loads overlap the loads in flight), then the current one's other steps go out.
        have = rank >= 0
        while have:
            (n_found, n_row, n_begin, n_count, n_length, n_gate, rr_base, rr_n, rr_incl, rr_len,
             rr_gl, rr_sl) = self._rr_find(
                scan.mCtxLens, scan.mGates, rr_g, rr_base, rr_n, rr_incl, rr_len, rr_gl, rr_sl,
                rr_chunk, sample, even, pre,
            )  # fmt: skip
            n_blk = blk_reg
            n_blk2 = blk_reg2
            n_gq = gq
            n_g2 = g2
            if n_found != 0:
                n_blk, n_blk2 = self._item_blocks(scan, n_row, n_begin, n_length, sample)
                if cutlass.const_expr(
                    self.given_rows and self.sample_first_pages == 0 and not helper
                ):
                    n_gq = self._row_gates(scan, n_row)
                if cutlass.const_expr(self.gate_counts and not helper):
                    if cutlass.const_expr(self.scan_qn == 1):
                        n_g2 = self._row_value(pre[2], scan.mGates2, cutlass.Int32(0), n_row)
                    else:
                        n_g2 = self._row_gates2(scan, n_row)
            n_rscale = cutlass.Float32(0.0)
            if cutlass.const_expr(self.refresh and not helper):
                n_rscale = self._row_refresh_scale(scan, n_row)
            for j in cutlass.range(1, count, unroll=1):
                ring, sc_ring = self._rr_issue(
                    scan, sample, helper, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2,
                    tIKg, tIKs, tISg, tISs, sf_row, begin,
                )  # fmt: skip
                steps = steps + 1
            have = n_found != 0
            if have:
                row = n_row
                begin = n_begin
                count = n_count
                length = n_length
                gate = n_gate
                blk_reg = n_blk
                blk_reg2 = n_blk2
                gq = n_gq
                g2 = n_g2
                item_i = item_i + 1
                rr_g = rr_g + rr_s
                if cutlass.const_expr(self.sample_first_pages > 0):
                    # With one query row per scan row a main item's gate is read by the scoring
                    # warps (its loads go on meanwhile); with several the item carries every
                    # query row's gate.
                    sf_row = cutlass.Int32(self._gate_rank(length) > 0)
                    if cutlass.const_expr(not sample and self.given_rows and not helper):
                        gq = self._sf_row_gates(scan, row, sf_row)
                if cutlass.const_expr(not helper):
                    self._stamp_item(scan, item_i, 0)
                    cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
                    cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
                    self._stamp_item(scan, item_i, 1)
                    if lane == 0:
                        sItem[(0, islot.index)] = row
                        sItem[(1, islot.index)] = begin
                        sItem[(2, islot.index)] = count
                        sItem[(3, islot.index)] = length
                        sItemF[(4, islot.index)] = gate
                        sItem[(5, islot.index)] = cutlass.Int32(kind)
                        sItem[(6, islot.index)] = sf_row
                        if cutlass.const_expr(self.refresh and not self.given_rows):
                            sItemF[(7, islot.index)] = n_rscale
                    if cutlass.const_expr(self.given_rows):
                        if lane < self.scan_qn:
                            sItemF[(8 + lane, islot.index)] = gq
                            if cutlass.const_expr(self.refresh):
                                sItemF[(12 + lane, islot.index)] = n_rscale
                    if cutlass.const_expr(self.gate_counts):
                        if lane < self.scan_qn:
                            sItemF[(self.gate2_word + lane, islot.index)] = g2
                    cute.arch.sync_warp()
                    q_bar = scan.q_full + islot.index
                    w_bar = scan.w_full + islot.index
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            q_bar, self.scan_q_bytes, scan.leader
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(w_bar, self.scan_w_bytes)
                    cute.copy(
                        scan.tma_atom_iq, tIQg[(None, 0, row)], tIQs[(None, islot.index)],
                        tma_bar_ptr=q_bar,
                    )  # fmt: skip
                    cute.copy(
                        scan.tma_atom_iw, tIWg[(None, 0, row)], tIWs[(None, islot.index)],
                        tma_bar_ptr=w_bar,
                    )  # fmt: skip
                    self._stamp_item(scan, item_i, 3)
                    if lane == 0:
                        if item_i == 0:
                            self._stamp_v3(scan, 0)
                        if cutlass.const_expr(not sample):
                            if item_i == item_0:
                                self._stamp_v3(scan, 2)
                    islot.advance()
                    if lane == 0:
                        self._progress(scan.progress, scan.bidx, 10, islot.count)
                # The item's first step (an item has at least one).
                ring, sc_ring = self._rr_issue(
                    scan, sample, helper, ring, sc_ring, steps, cutlass.Int32(0), item_i, blk_reg,
                    blk_reg2, tIKg, tIKs, tISg, tISs, sf_row, begin,
                )  # fmt: skip
                steps = steps + 1
                if cutlass.const_expr(not helper):
                    if lane == 0 and item_i == 0:
                        self._stamp_v3(scan, 1)
        return ring, sc_ring, islot, steps, item_i + 1

    @cute.jit
    def _rr_issue(
        self, scan, sample: cutlass.Constexpr, helper: cutlass.Constexpr, ring, sc_ring, steps, j,
        item_i, blk_reg, blk_reg2, tIKg, tIKs, tISg, tISs, sf_row, begin,
    ):  # fmt: skip
        """Step ``j`` of a role split item (:meth:`_loader_step`): a main item of a sample-first
        row skips its sample pages (their keys were scored in its sample phase and are masked
        here) unless they are rescanned."""
        # The sample phase's pages are read again by the main phase (rescan): no evict-first.
        evict = self.scan_evict_first and not sample
        if cutlass.const_expr(self.sample_first_pages > 0 and not sample and not self.sf_rescan):
            ring, sc_ring = self._loader_step(
                scan, helper, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2,
                tIKg, tIKs, tISg, tISs, sf_row, begin, evict,
            )  # fmt: skip
        else:
            ring, sc_ring = self._loader_step(
                scan, helper, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2,
                tIKg, tIKs, tISg, tISs, None, None, evict,
            )  # fmt: skip
        return ring, sc_ring

    @cute.jit
    def _rr_window(
        self, mCtxLens: cute.Tensor, mGates: cute.Tensor, base, carry, chunk, sample=False,
        pre=None, even=None, steps_carry=None,
    ):  # fmt: skip
        """Role split: scan rows ``base + l`` in lane ``l``: ``(items, inclusive item count from
        row 0, length, given gate, pair steps)`` (0 items past the rows; with ``even`` the
        inclusive pair steps from row 0).
        An item is ``chunk`` (at most ``chunk_steps``) pair steps of one row (its last item the
        rest); with ``sample`` the steps of its sample phase (:meth:`_sf_steps`, none for a row
        without one). With ``even = (N, T)`` (N > 0; T the phase's pair steps) the rows' item
        counts are their steps' share of N items, rounded on the running sum of steps so that
        they add up to N (at least ``ceil(steps / chunk_steps)`` each), and a row's items split
        its steps evenly (:meth:`_rr_find`). ``pre``: the lane's row's length and given gate,
        already loaded (``base`` 0); ``carry`` / ``steps_carry``: the items and pair steps of
        the rows before ``base``."""
        lane = cute.arch.lane_idx()
        srows = mCtxLens.shape[0] // self.scan_qn
        r = base + lane
        length = cutlass.Int32(0)
        gate = cutlass.Float32(0.0)
        n = cutlass.Int32(0)
        steps_l = cutlass.Int32(0)
        if r < srows:
            if cutlass.const_expr(pre is not None):
                if base == 0:
                    length = pre[0]
                    gate = pre[1]
                else:
                    length = self._scan_len(mCtxLens, r)
                    if cutlass.const_expr(self.scan_qn == 1):
                        gate = mGates[r]
            else:
                length = self._scan_len(mCtxLens, r)
                if cutlass.const_expr(self.scan_qn == 1):
                    gate = mGates[r]
            if cutlass.const_expr(sample):
                steps_l = self._sf_steps(length)
            else:
                steps_l = self._n_steps(length)
            n = (steps_l + chunk - 1) // chunk
        s_incl = steps_l
        if cutlass.const_expr(even is not None):
            if even[0] > 0:
                for d in cutlass.range_constexpr(5):
                    up = cute.arch.shuffle_sync_up(s_incl, 1 << d)
                    if lane >= (1 << d):
                        s_incl += up
                if cutlass.const_expr(steps_carry is not None):
                    s_incl = s_incl + steps_carry
            if even[0] > 0 and steps_l > 0:
                half = even[1] // 2
                hi = (s_incl * even[0] + half) // even[1]
                lo = ((s_incl - steps_l) * even[0] + half) // even[1]
                n = cutlass.max(hi - lo, (steps_l + self.chunk_steps - 1) // self.chunk_steps)
        incl = n
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        return n, incl + carry, length, gate, s_incl

    @cute.jit
    def _rr_find(
        self,
        mCtxLens: cute.Tensor,
        mGates: cute.Tensor,
        g,
        base,
        n_l,
        incl_l,
        len_l,
        gate_l,
        steps_l,
        chunk,
        sample=False,
        even=None,
        pre=None,
    ):
        """Role split: item ``g`` of all rows' items (rows in order), moving the 32-row window
        of rows ``base + l`` (``n_l, incl_l, len_l, gate_l, steps_l``, see :meth:`_rr_window`;
        ``base`` -32: none yet, ``pre`` holds rows 0-31) forward until it holds it. Returns
        ``(found, row, first step, steps, length, gate)`` and the window; warp-uniform."""
        srows = mCtxLens.shape[0] // self.scan_qn
        last = cute.arch.shuffle_sync(incl_l, 31)
        more = cutlass.Int32(g >= last) * cutlass.Int32(base + 32 < srows)
        while more != 0:
            base = base + 32
            n_l, incl_l, len_l, gate_l, steps_l = self._rr_window(
                mCtxLens, mGates, base, last, chunk, sample, pre, even,
                cute.arch.shuffle_sync(steps_l, 31),
            )  # fmt: skip
            last = cute.arch.shuffle_sync(incl_l, 31)
            more = cutlass.Int32(g >= last) * cutlass.Int32(base + 32 < srows)
        hit = cute.arch.vote_ballot_sync(n_l > 0 and g < incl_l and g >= incl_l - n_l)
        found = cutlass.Int32(0)
        row = cutlass.Int32(srows)
        begin = cutlass.Int32(0)
        count = cutlass.Int32(0)
        length = cutlass.Int32(0)
        gate = cutlass.Float32(0.0)
        if hit != 0:
            first = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
            found = cutlass.Int32(1)
            row = base + first
            j = g - (cute.arch.shuffle_sync(incl_l, first) - cute.arch.shuffle_sync(n_l, first))
            length = cute.arch.shuffle_sync(len_l, first)
            gate = cute.arch.shuffle_sync(gate_l, first)
            n_steps = self._n_steps(length)
            if cutlass.const_expr(sample):
                n_steps = self._sf_steps(length)
            begin = j * chunk
            count = cutlass.min(chunk, n_steps - begin)
            if cutlass.const_expr(even is not None):
                if even[0] > 0:
                    # Item j of the row's n: steps [j S / n, (j + 1) S / n).
                    n_row = cute.arch.shuffle_sync(n_l, first)
                    begin = (j * n_steps) // n_row
                    count = ((j + 1) * n_steps) // n_row - begin
        u = cute.arch.make_warp_uniform
        return (
            u(found),
            u(row),
            u(begin),
            u(count),
            u(length),
            gate,
            u(base),
            n_l,
            incl_l,
            len_l,
            gate_l,
            steps_l,
        )

    @cute.jit
    def _scan_range_row(self, mCtxLens: cute.Tensor, cluster):
        """Row clusters: CTA pair ``cluster`` scans the ``cluster % P``-th of P equal parts of
        row ``cluster // P``'s pair steps (positions count from 0; ``row0 = batch`` past the
        rows): ``(row0, off0, 0, steps)``."""
        batch = mCtxLens.shape[0] // self.scan_qn
        row = cluster // self.rc_pairs
        part = cluster % self.rc_pairs
        n = cutlass.Int32(0)
        if row < batch:
            n = self._n_steps(self._scan_len(mCtxLens, row))
        a = (part * n) // self.rc_pairs
        b = ((part + 1) * n) // self.rc_pairs
        return cutlass.min(row, batch), a, cutlass.Int32(0), b - a

    @cute.jit
    def _scan_range_conc(self, mCtxLens: cute.Tensor, cluster, clusters):
        """``concurrent``: CTA pair ``cluster`` scans the rows it attends
        (:class:`RowRunScheduler`'s run of ``rows / clusters`` consecutive rows, at most 32),
        whatever their lengths: ``(row0, 0, 0, steps, lens0)``, positions counted from the
        run's start, ``lens0`` as :meth:`_scan_range_all` returns it."""
        lane = cute.arch.lane_idx()
        batch = mCtxLens.shape[0] // self.scan_qn
        per = batch // clusters
        row0 = cluster * per
        lens0 = self._scan_len(mCtxLens, cutlass.min(row0 + lane, batch - 1))
        steps = cutlass.Int32(0)
        if lane < per:
            steps = self._n_steps(lens0)
        for s in cutlass.range_constexpr(5):
            steps = steps + cute.arch.shuffle_sync_bfly(steps, offset=1 << s)
        zero = cutlass.Int32(0)
        return row0, zero, zero, steps, lens0

    # Scan rows per lane whose lengths ``_scan_range_regs`` loads in one round trip, and the
    # scan rows from which launches use it (``scan_plan_regs``).
    SCAN_RANGE_REGS = 8
    SCAN_PLAN_REGS_FROM = 96

    @cute.jit
    def _scan_range_all(self, mCtxLens: cute.Tensor, cluster, clusters, pre_len=None):
        """This cluster's slice ``[p0, p1)`` of all rows' pair steps (rows in order, so every
        cluster gets the same amount of scan work whatever the rows' lengths), the row and step
        where it starts and, in lane ``l``, the scan length of row ``row0 + l`` (the last row's
        past the rows): ``(row0, off0, p0, p1, lens0)``. Computed by every warp at the kernel's
        start, on its critical path: with many rows (``scan_plan_regs``) their lengths are
        loaded at once (:meth:`_scan_range_regs`), else by a walk with a load per 32 rows and
        pass (:meth:`_scan_range_walk`: less code to fetch at the kernel's start)."""
        if cutlass.const_expr(self.scan_plan_regs):
            row0, off0, p0, p1, lens0 = self._scan_range_regs(mCtxLens, cluster, clusters)
        else:
            row0, off0, p0, p1 = self._scan_range_walk(mCtxLens, cluster, clusters, pre_len)
            batch = mCtxLens.shape[0] // self.scan_qn
            r = cutlass.min(row0 + cute.arch.lane_idx(), batch - 1)
            if cutlass.const_expr(pre_len is not None):
                # Up to 32 scan rows: lane l of pre_len holds row l's length.
                lens0 = cute.arch.shuffle_sync(pre_len, r % 32)
                if batch > 32:
                    lens0 = self._scan_len(mCtxLens, r)
            else:
                lens0 = self._scan_len(mCtxLens, r)
        return row0, off0, p0, p1, lens0

    @cute.jit
    def _slice_bounds(self, total, lead, cluster, clusters, batch):
        """Cluster ``cluster``'s slice ``[p0, p1)`` of the ``total`` pair steps: equal slices,
        or with ``scan_unit_steps`` and attention rows round-robin over the pairs as whole units
        (pairs below ``r``, the attention rows of the ``batch`` scan rows modulo ``clusters``,
        attend one row more), the others take up to ``scan_unit_steps`` steps more each, so
        every pair's scan and attention end together. The extra is capped so that the first
        ``r`` slices still hold the scan rows of the first ``r`` attention rows (``lead`` pair
        steps): those pairs' first rows are complete when their scan ends."""
        p0 = (cluster * total) // clusters
        p1 = ((cluster + 1) * total) // clusters
        if cutlass.const_expr(self.scan_unit_steps > 0):
            r = (batch * self.scan_attn_rows) % clusters
            if r > 0:
                rest = clusters - r
                extra = cutlass.min(
                    self.scan_unit_steps * rest, total - (clusters * lead + r - 1) // r
                )
                if extra > 0:
                    p0 = (cluster * (total - extra)) // clusters + (
                        extra * cutlass.max(cluster - r, 0)
                    ) // rest
                    p1 = ((cluster + 1) * (total - extra)) // clusters + (
                        extra * cutlass.max(cluster + 1 - r, 0)
                    ) // rest
        return p0, p1

    @cute.jit
    def _scan_range_walk(self, mCtxLens: cute.Tensor, cluster, clusters, pre_len=None):
        """``_scan_range_all``'s slice ``(row0, off0, p0, p1)``: two passes over the rows'
        lengths, 32 rows at a time (:meth:`_scan_range_walk_loads`); with ``pre_len`` (lane
        ``l``: row ``l``'s length) and up to 32 scan rows, none loaded."""
        if cutlass.const_expr(pre_len is None):
            return self._scan_range_walk_loads(mCtxLens, cluster, clusters)
        batch = mCtxLens.shape[0] // self.scan_qn
        row0 = cutlass.Int32(0)
        off0 = cutlass.Int32(0)
        p0 = cutlass.Int32(0)
        p1 = cutlass.Int32(0)
        if batch <= 32:
            row0, off0, p0, p1 = self._scan_range_lanes(pre_len, cluster, clusters, batch)
        else:
            row0, off0, p0, p1 = self._scan_range_walk_loads(mCtxLens, cluster, clusters)
        return row0, off0, p0, p1

    @cute.jit
    def _scan_range_walk_loads(self, mCtxLens: cute.Tensor, cluster, clusters):
        """:meth:`_scan_range_walk` from the lengths in global memory."""
        lane = cute.arch.lane_idx()
        batch = mCtxLens.shape[0] // self.scan_qn
        total = cutlass.Int32(0)
        lead = cutlass.Int32(0)
        aps = self.scan_attn_rows
        for r in cutlass.range(lane, batch, 32, unroll=1):
            n = self._n_steps(self._scan_len(mCtxLens, r))
            total = total + n
            if r * aps < (batch * aps) % clusters:
                lead = lead + n
        for s in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
            lead = lead + cute.arch.shuffle_sync_bfly(lead, offset=1 << s)
        p0, p1 = self._slice_bounds(total, lead, cluster, clusters, batch)
        # The row holding step p0: running sums of the rows' steps, 32 rows at a time.
        row0 = batch
        off0 = cutlass.Int32(0)
        carry = cutlass.Int32(0)
        for base in cutlass.range(0, batch, 32, unroll=1):
            r = base + lane
            n = cutlass.Int32(0)
            if r < batch:
                n = self._n_steps(self._scan_len(mCtxLens, r))
            incl = n
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if lane >= (1 << d):
                    incl += up
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= p0 and p0 < start + n)
            if hit != 0 and row0 == batch:
                first = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
                row0 = base + first
                off0 = p0 - cute.arch.shuffle_sync(start, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        return row0, off0, p0, p1

    @cute.jit
    def _scan_range_lanes(self, length, cluster, clusters, batch):
        """:meth:`_scan_range_walk` for at most 32 scan rows whose lengths are in the lanes
        (``length``: row ``l``'s in lane ``l``)."""
        lane = cute.arch.lane_idx()
        aps = self.scan_attn_rows
        n = cutlass.Int32(0)
        if lane < batch:
            n = self._n_steps(length)
        total = n
        lead = cutlass.Int32(0)
        if lane * aps < (batch * aps) % clusters:
            lead = n
        for s in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
            lead = lead + cute.arch.shuffle_sync_bfly(lead, offset=1 << s)
        p0, p1 = self._slice_bounds(total, lead, cluster, clusters, batch)
        incl = n
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        start = incl - n
        hit = cute.arch.vote_ballot_sync(n > 0 and start <= p0 and p0 < start + n)
        row0 = batch
        off0 = cutlass.Int32(0)
        if hit != 0:
            first = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
            row0 = first
            off0 = p0 - cute.arch.shuffle_sync(start, first)
        return row0, off0, p0, p1

    @cute.jit
    def _scan_range_regs(self, mCtxLens: cute.Tensor, cluster, clusters):
        """``_scan_range_all`` from registers: lane ``l`` loads rows ``R l + [0, R)`` of the first ``32 R`` (R =
        ``SCAN_RANGE_REGS``) together, as independent loads (clamped to the last row, the rows
        past it counted as empty), and keeps them in registers; later rows take a rolled walk."""
        lane = cute.arch.lane_idx()
        batch = mCtxLens.shape[0] // self.scan_qn
        nreg = self.SCAN_RANGE_REGS
        span = 32 * nreg
        lens = [
            self._scan_len(mCtxLens, cutlass.min(nreg * lane + i, batch - 1)) for i in range(nreg)
        ]
        steps = []
        for i in cutlass.range_constexpr(nreg):
            n_i = self._n_steps(lens[i])
            if nreg * lane + i >= batch:
                n_i = cutlass.Int32(0)
            steps.append(n_i)
        mine = cutlass.Int32(0)
        lead = cutlass.Int32(0)
        aps = self.scan_attn_rows
        for i in cutlass.range_constexpr(nreg):
            mine = mine + steps[i]
            if (nreg * lane + i) * aps < (batch * aps) % clusters:
                lead = lead + steps[i]
        total = mine
        for r in cutlass.range(span + lane, batch, 32, unroll=1):
            total = total + self._n_steps(self._scan_len(mCtxLens, r))
        for s in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
            lead = lead + cute.arch.shuffle_sync_bfly(lead, offset=1 << s)
        p0, p1 = self._slice_bounds(total, lead, cluster, clusters, batch)
        # The row holding step p0: in the registers (the lane holding it walks its rows), else
        # running sums of the rows past them, 32 at a time.
        row0 = batch
        off0 = cutlass.Int32(0)
        incl = mine
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        start = incl - mine
        hit = cute.arch.vote_ballot_sync(mine > 0 and start <= p0 and p0 < start + mine)
        r_in = cutlass.Int32(0)
        o_in = cutlass.Int32(0)
        run = start
        found = cutlass.Int32(0)
        for i in cutlass.range_constexpr(nreg):
            if found == 0 and steps[i] > 0 and p0 < run + steps[i]:
                r_in = cutlass.Int32(i)
                o_in = p0 - run
                found = cutlass.Int32(1)
            run = run + steps[i]
        if hit != 0:
            src = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
            row0 = nreg * src + cute.arch.shuffle_sync(r_in, src)
            off0 = cute.arch.shuffle_sync(o_in, src)
        carry = cute.arch.shuffle_sync(incl, 31)
        for base in cutlass.range(span, batch, 32, unroll=1):
            r = base + lane
            n = cutlass.Int32(0)
            if r < batch:
                n = self._n_steps(self._scan_len(mCtxLens, r))
            incl = n
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if lane >= (1 << d):
                    incl += up
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= p0 and p0 < start + n)
            if hit != 0 and row0 == batch:
                first = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
                row0 = base + first
                off0 = p0 - cute.arch.shuffle_sync(start, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        # Lane l: row row0 + l's length, from the registers for the first rows.
        x = cutlass.min(row0 + lane, batch - 1)
        lens0 = cutlass.Int32(0)
        for i in cutlass.range_constexpr(nreg):
            v = cute.arch.shuffle_sync(lens[i], (x // nreg) % 32)
            if x % nreg == i:
                lens0 = v
        if x >= span:
            lens0 = self._scan_len(mCtxLens, x)
        return row0, off0, p0, p1, lens0

    @cute.jit
    def _scan_next(self, mCtxLens: cute.Tensor, lens_reg, row0, row, off, pos, p1):
        """The scan item at a cursor ``(row, off, pos)`` of a slice ending at ``p1``: up to
        ``chunk_steps`` pair steps of one row, and the advanced cursor. Pair step ``j`` of a row
        scores tile ``2 j`` (CTA 0) and tile ``2 j + 1`` (CTA 1) in one MMA; a tile past the
        row's end is loaded from its last page and fully masked.
        Returns (row, first step, steps (0 for a row without any), length, next row, next
        offset, next position). Warp-uniform (``lens_reg``, see :meth:`_row_value`)."""
        length = self._scan_len_value(lens_reg, mCtxLens, row0, row)
        n_steps = self._n_steps(length)
        count = cutlass.max(
            cutlass.min(cutlass.min(cutlass.Int32(self.chunk_steps), n_steps - off), p1 - pos),
            cutlass.Int32(0),
        )
        nxt_row = row
        nxt_off = off + count
        if nxt_off >= n_steps:
            nxt_row = row + 1
            nxt_off = cutlass.Int32(0)
        return row, off, count, length, nxt_row, nxt_off, pos + count

    @cute.jit
    def _scan_next_newest(self, mCtxLens: cute.Tensor, lens_reg, row0, off0, row, top, pos, p1):
        """As :meth:`_scan_next`, but each row's segment of the slice (from step ``off0`` in
        the slice's first row ``row0``, else from step 0, up to the slice's end ``p1``) goes out
        from its newest item down (each item's steps also newest first, :meth:`_item_step`):
        the cursor ``(row, top, pos)`` holds the top of the segment's steps still to scan (-1:
        the row's segment is not started)."""
        length = self._scan_len_value(lens_reg, mCtxLens, row0, row)
        n_steps = self._n_steps(length)
        lo = cutlass.Int32(0)
        if row == row0:
            lo = off0
        hi = top
        if top < 0:
            hi = cutlass.min(n_steps, lo + (p1 - pos))
        count = cutlass.max(cutlass.min(cutlass.Int32(self.chunk_steps), hi - lo), 0)
        begin = hi - count
        nxt_row = row
        nxt_top = begin
        if begin <= lo:
            nxt_row = row + 1
            nxt_top = cutlass.Int32(-1)
        return row, begin, count, length, nxt_row, nxt_top, pos + count

    @cute.jit
    def _item_step(self, begin, count, j):
        """The pair step of an item's ``j``-th step (of ``count`` from step ``begin``): with
        ``scan_newest_first`` from the item's top down, else in order."""
        if cutlass.const_expr(self.scan_newest_first):
            return begin + count - 1 - j
        return begin + j

    @cute.jit
    def _scan_next_any(self, scan: SimpleNamespace, lens_reg, row, off, pos):
        """The loader's next item of its slice: :meth:`_scan_next_newest` with
        ``scan_newest_first``, else :meth:`_scan_next`."""
        if cutlass.const_expr(self.scan_newest_first):
            return self._scan_next_newest(
                scan.mCtxLens, lens_reg, scan.row0, scan.off0, row, off, pos, scan.p1
            )
        return self._scan_next(scan.mCtxLens, lens_reg, scan.row0, row, off, pos, scan.p1)

    @cute.jit
    def _row_value(self, reg, tensor: cute.Tensor, row0, row):
        """``tensor[row]`` for a row of a slice starting at row ``row0``: lane ``r`` of ``reg``
        holds the value of row ``row0 + r`` (rows past the slice's first 32 are read from global
        memory). Warp-uniform."""
        k = row - row0
        value = cute.arch.shuffle_sync(reg, k % 32)
        if k >= 32:
            value = tensor[row]
        return value

    @cute.jit
    def _item_blocks(self, scan: SimpleNamespace, row, begin, length, sample=False, count=None):
        """The item's index-K block ids of this CTA's pages, in two registers per lane: entry
        ``i = ppt j + p`` (page ``p`` of its tile of step ``j``) is in lane ``i % 32`` of
        register ``i // 32`` (pages past the row's end repeat its last page, whose keys are
        masked; the second register repeats the first when one holds the item). With
        ``sample`` the tiles are a sample-first row's sample pages: the tile's page ``p`` is
        sample page ``k`` (row page ``s k + s / 2``) and pages past the last sample page repeat
        it. With ``count`` (``scan_newest_first``), step ``j`` is the item's ``count - 1 - j``-th
        (:meth:`_item_step`)."""
        lane = cute.arch.lane_idx()
        n_pages = (length + self.idx_page - 1) // self.idx_page
        ppt = self.idx_pages_per_tile
        regs = []
        for r in cutlass.range_constexpr(self.item_blk_regs):
            i = 32 * r + lane
            step = begin + i // ppt
            if cutlass.const_expr(count is not None):
                step = self._item_step(begin, count, i // ppt)
            page = (2 * step + scan.cta) * ppt + i % ppt
            if cutlass.const_expr(sample):
                s = self.sample_first_pages
                k = cutlass.min(page, self._sf_pages(length) - 1)
                page = s * k + s // 2
            page = cutlass.max(cutlass.min(page, n_pages - 1), 0)
            regs.append(scan.mIdxBT[(self._scan_request(row), page)])
        if cutlass.const_expr(self.item_blk_regs == 1):
            regs.append(regs[0])
        return regs[0], regs[1]

    @cute.jit
    def _done_target(self, length: cutlass.Int32) -> cutlass.Int32:
        """Counted pair steps (each CTA counts its items' steps) that finish the list of a row
        of ``length`` keys; with sample-first gates (not rescanned) one more for its listed
        sample keys."""
        target = 2 * self._n_steps(length)
        if cutlass.const_expr(self.sample_first_pages > 0 and not self.sf_rescan):
            target = target + cutlass.Int32(self._gate_rank(length) > 0)
        return target

    @cute.jit
    def _progress(self, base: cutlass.Int64, cta: cutlass.Int32, slot, value: cutlass.Int32):
        """With ``trace_progress``: store a progress counter of CTA ``cta`` (read by the host
        while debugging a hang).

        Slots: 0 scan steps loaded, 1 pair MMAs issued (leader), 2-4 steps scored by scoring
        group 0-2 (its first warp), 6 ``row << 16 | K tiles loaded``, 7 last row whose attention
        finished, 8 / 9 keep masks / items done by the list warp, 10 items set up by the loader
        (+ 1 << 20 once it wrote the closing slot), 11 items passed by scoring group 0, 12
        scoring warps scanning (2) / done (3), 14 items whose MMAs the leader issued.
        """
        if cutlass.const_expr(self.trace_progress):
            st_global_i32(base + cutlass.Int64(cta * 16 + slot) * 4, value)

    @cute.jit
    def _stamp(self, scan: SimpleNamespace, step: cutlass.Int32, col: int):
        """With ``trace_timing``: the global timer at an event of pair step ``step`` of the first
        CTA pair (with the role split the first scanning pair), in ``progress[step, col]``
        (cols: 0 TMA issued by CTA 0, 1 its ring stage seen full by the MMA warp, 2 MMA issued,
        3 / 5 accumulator seen by CTA 0 / 1, 4 CTA 0's stage released, 6 CTA 0's keep mask
        consumed by the list warp, 7 CTA 0's mask written)."""
        if cutlass.const_expr(self.trace_timing):
            b = scan.bidx - scan.trace_b0
            if b >= 0 and b < (1 if col == 1 else 2) and step < 1000:
                st_global_i32(scan.progress + cutlass.Int64(step * 8 + col) * 4, globaltimer_lo())

    @cute.jit
    def _stamp_item(self, scan: SimpleNamespace, item, col: int):
        """With ``trace_timing``: the global timer at a loader event of the traced pair's first
        CTA's ``item``-th main item (see :meth:`_stamp`), in ``progress[1100 + item, col]``
        (cols: 0 item reached, 1 slot free, 2 query slot free, 3 query / weights issued, 4 first
        stage free, 5 first scale stage free)."""
        if cutlass.const_expr(self.trace_timing):
            if scan.bidx == scan.trace_b0 and item < 100 and cute.arch.lane_idx() == 0:
                st_global_i32(
                    scan.progress + cutlass.Int64((1100 + item) * 8 + col) * 4, globaltimer_lo()
                )

    @cute.jit
    def _stamp_cta(self, scan: SimpleNamespace, row: int):
        """With ``trace_timing``: the global timer at a phase event of this CTA, in
        ``progress[row + CTA // 8, CTA % 8]`` (rows: 1220 the loader issued its main items, 1260
        a gate selected, 1240 its list built)."""
        if cutlass.const_expr(self.trace_timing):
            if scan.bidx < 160:
                st_global_i32(
                    scan.progress + cutlass.Int64(row * 8 + scan.bidx) * 4, globaltimer_lo()
                )

    @cute.jit
    def _stamp_list(self, scan: SimpleNamespace, k: int):
        """With ``trace_timing``: the global timer at step ``k`` of a list item of the first 8
        CTAs, in ``progress[1280 + k, CTA]`` (0 start, 1 row table built, 2 gates known, 3 keep
        bits stashed, 4 slots reserved, 5 entries written); by the CTA's first scoring warp."""
        if cutlass.const_expr(self.trace_timing):
            if scan.bidx < 8 and cute.arch.lane_idx() == 0:
                st_global_i32(
                    scan.progress + cutlass.Int64((1280 + k) * 8 + scan.bidx) * 4,
                    globaltimer_lo(),
                )
        self._stamp_phase(scan, 2100 + 20 * k)

    @cute.jit
    def _stamp_phase(self, scan: SimpleNamespace, row: int):
        """With ``trace_tiles`` (a progress buffer of 3520 rows): the global timer at a scan
        phase event of every CTA, in ``progress[row + CTA // 8, CTA % 8]`` (rows 2100 + 20 k:
        list item step ``k``, see :meth:`_stamp_list`; 2240 a gate's row fully scored, 2260 its
        high byte selected, 2280 the CTA's first scoring warp past its main items, 2500 warp 0
        at the cluster barrier after the scan, 2420 past it; outside the scan: 2400 / 2460 / 2480
        the rope warps' phases (:meth:`_rope_done`), 2440 the K loader's first entries issued,
        2520 the kernel's start, 2540 its tensor memory freed)."""
        if cutlass.const_expr(self.trace_tiles):
            if scan.bidx < 160 and cute.arch.lane_idx() == 0:
                st_global_i32(
                    scan.progress + cutlass.Int64(row * 8 + scan.bidx) * 4, globaltimer_lo()
                )

    # Row events (``_row_event``): progress rows ROW_EVENT_BASE + query row, one word per event.
    ROW_EVENT_BASE = 3264
    ROW_EVENT_ROWS = 256
    # Role split phase events (``_stamp_v3``): progress rows V3_STAMP_BASE + 20 k + CTA // 8.
    V3_STAMP_BASE = ROW_EVENT_BASE + ROW_EVENT_ROWS
    V3_STAMP_EVENTS = 13
    # Given-gate list batches (``_stamp_lbatch``): progress rows LBATCH_BASE + LBATCH_ROWS (2 CTA +
    # list warp) + batch.
    LBATCH_BASE = 1800
    LBATCH_ROWS = 50
    # Per-unit trace of every CTA (``trace_units``): 16 words per unit in progress rows
    # UNIT_TRACE_BASE + 2 (UNIT_TRACE_UNITS CTA + unit) and the next one; the list batches then
    # start at LBATCH_UNITS_BASE (LBATCH_BASE would overlap ``_stamp_unit``'s first four units).
    UNIT_TRACE_BASE = V3_STAMP_BASE + 20 * V3_STAMP_EVENTS
    UNIT_TRACE_UNITS = 32
    UNIT_TRACE_CTAS = 160
    LBATCH_UNITS_BASE = UNIT_TRACE_BASE + 2 * UNIT_TRACE_UNITS * UNIT_TRACE_CTAS
    # Attend-only launches with ``trace_tiles``: each CTA's dependency wait return
    # (``attend_timeline.py``).
    ATTEND_WAIT_ROW = 14400

    @cute.jit
    def _stamp_lbatch(self, scan: SimpleNamespace, which: int, b, col: int, value=None):
        """With ``trace_timing``: the global timer (or ``value``) at event ``col`` of the ``b``-th
        batch of list warp ``which`` in the traced CTA pair (see :meth:`_stamp`), in
        ``progress[LBATCH_BASE + LBATCH_ROWS (2 CTA + which) + b, col]`` (``LBATCH_UNITS_BASE``
        with ``trace_units``; cols: 0 batch start, 1 keep masks taken, 2 list slots reserved, 3
        entries stored, 4 the item's steps counted (its last batch), 5 the batch's first pair
        step, 6 its kept keys, 7 its KV-pool block ids in use)."""
        if cutlass.const_expr(self.trace_timing):
            c = scan.bidx - scan.trace_b0
            if c >= 0 and c < 2 and b < self.LBATCH_ROWS and cute.arch.lane_idx() == 0:
                v = globaltimer_lo() if value is None else value
                row = self.lbatch_base + self.LBATCH_ROWS * (2 * c + which) + b
                st_global_i32(scan.progress + cutlass.Int64(row * 8 + col) * 4, v)

    @cute.jit
    def _stamp_v3(self, scan: SimpleNamespace, k: int):
        """With ``trace_tiles`` and the role split (a progress buffer of V3_STAMP_BASE + 20
        V3_STAMP_EVENTS rows): the global timer at event ``k`` of this CTA's scan, the last one
        stored, in ``progress[V3_STAMP_BASE + 20 k + CTA // 8, CTA % 8]`` (k: 0 / 1 the loader's
        first item's query issued / first step issued, 2 its first main item's query issued, 3
        all its items issued; scoring warp 0: 4 a sample item scored, 5 a gate item done, 6 a
        main item's gate read, 7 a main item scored, 9 the closing slot reached; list warps: 10
        a batch's keep masks taken, 11 its list slots reserved, 12 a main item's entries
        written, 8 its steps counted)."""
        if cutlass.const_expr(self.trace_tiles and self.v3_split):
            self._stamp_phase(scan, self.V3_STAMP_BASE + 20 * k)

    @cute.jit
    def _stamp_scan_end(self, scan: SimpleNamespace, k: int):
        """With ``trace_tiles`` and given gates: when this CTA's scan roles finish, in
        ``progress[2100 + 20 k + CTA // 8, CTA % 8]`` (rows the in-kernel gates' list items use
        otherwise; k: 0 the loader, 1 / 2 the list warps, 3 the scan MMA warp, 4 / 5 the first
        warp of scoring groups 0 / 1, 6 the loader's stream-K share worked out; with ``sk_kept``
        7 / 8 every row counted / their counts read)."""
        if cutlass.const_expr(self.sample_stride == 0):
            self._stamp_phase(scan, 2100 + 20 * k)

    @cute.jit
    def _row_event(self, base: cutlass.Int64, row, k: int, first: bool = False):
        """With ``trace_tiles`` (a progress buffer of ROW_EVENT_BASE + ROW_EVENT_ROWS rows): the
        global timer at event ``k`` of query row ``row``, the latest over all CTAs (``first``:
        the earliest, stored inverted) in ``progress[ROW_EVENT_BASE + row, k]`` (k: 0 a warp
        counted its last scored steps, 1 the gate's CTA saw the row scored, 2 the gate
        published, 3 a list pass saw the gate, 4 a list pass (given gates: a list warp) counted
        its steps, 5 the first K tile issued (first), 6 the gate's high byte selected)."""
        if cutlass.const_expr(self.trace_tiles):
            if row >= 0 and row < self.ROW_EVENT_ROWS:
                t = globaltimer_lo()
                if cutlass.const_expr(first):
                    t = cutlass.Int32(-1) - t
                red_max_u32_global(base + cutlass.Int64((self.ROW_EVENT_BASE + row) * 8 + k) * 4, t)

    @cute.jit
    def _stamp_row(self, base: cutlass.Int64, bidx, row, col: int, cta_only: bool = True):
        """With ``trace_timing``: the global timer at an event of row ``row`` of the first CTA
        pair, in ``progress[1000 + row sequence, col]`` (cols: 0 / 1 lists of CTA 0 / 1 done,
        2 / 5 / 3 first / 16th / last K tile issued, 4 attention finished)."""
        if cutlass.const_expr(self.trace_timing):
            seq = (row - bidx // 2) // (cute.arch.grid_dim()[0] // 2)
            if bidx < (1 if cta_only else 2) and seq < 24:
                st_global_i32(base + cutlass.Int64((1000 + seq) * 8 + col) * 4, globaltimer_lo())

    def _scan_ctrl_layout(self):
        """Offsets (in 8-byte words) of the scan's barriers in K2's P buffer, then the item and
        mask slots and the gate histogram (int32):
        ``(names, counts, item_word, mask_word, hist_word, total_words)``."""
        names = (
            "ring_full", "ring_empty", "q_full", "q_empty", "w_full", "w_empty",
            "acc_full", "acc_empty", "sc_full", "sc_empty", "mask_full", "mask_empty",
            "rc_scored", "rc_low", "rc_cnt",
        )  # fmt: skip
        slots = self.scan_item_slots
        counts = (
            self.scan_ring_stages, self.scan_ring_stages, slots, slots, slots, slots,
            self.scan_acc_stages, self.scan_acc_stages,
            self.scan_sc_stages, self.scan_sc_stages,
            self.scan_mask_stages, self.scan_mask_stages,
            1, 1, 1,
        )  # fmt: skip
        n_bar = sum(counts)
        item_word = n_bar
        mask_word = item_word + self.item_words // 2 * slots
        hist_word = mask_word + self.mask_words // 2 * self.scan_mask_stages
        # Gate selection: a 256-bin histogram per scoring warp + result words, then the consumed
        # step counts of the accumulator stages (``_acc_turn_wait``), int32.
        total = hist_word + (self._acc_cnt_off() + 2 + 1) // 2
        return names, counts, item_word, mask_word, hist_word, total

    def _acc_cnt_off(self) -> int:
        """Int32 offset of the accumulator stages' consumed step counts after the histograms
        (``res_smem``, given gates: no gate histograms, the control words fit half the P
        buffer)."""
        if self.res_smem:
            return 8
        return 256 * 4 * self.scan_groups + 8

    @cute.jit
    def _acc_turn_wait(self, scan: SimpleNamespace, s: cutlass.Int32, acc_i: cutlass.Int32):
        """With more scoring groups than accumulator stages: wait until every earlier step on
        stage ``acc_i`` was consumed by its four warps (``_acc_turn_done``) before the parity
        wait for step ``s`` on it."""
        if cutlass.const_expr(self.scan_groups > self.scan_acc_stages):
            use = s // self.scan_acc_stages
            if use > 0:
                if cute.arch.lane_idx() == 0:
                    while ld_shared_i32(scan.acc_cnt + acc_i * 4) < 4 * use:
                        nanosleep(cutlass.Int32(20))
                cute.arch.sync_warp()

    @cute.jit
    def _acc_turn_done(self, scan: SimpleNamespace, acc_i: cutlass.Int32):
        """This warp's step on stage ``acc_i`` is consumed (from one elected lane)."""
        if cutlass.const_expr(self.scan_groups > self.scan_acc_stages):
            red_add_shared(scan.acc_cnt + acc_i * 4, cutlass.Int32(1))

    def _scan_ctrl_bytes(self) -> int:
        return self._scan_ctrl_layout()[5] * 8


    @cute.jit
    def _state_addr(self, states_base: cutlass.Int64, row) -> cutlass.Int64:
        """Row ``row``'s state ``states[row, :]``: list count (word 0), counted pair steps (1),
        with in-kernel gates the scored steps (2; with ``list_v2`` the written pair steps, word 1
        counting the reserved ones), gate published (3), gate fp16 bits (4), with
        stream-K the written pieces of the row for CTA 0 / 1 (5, 6) and,
        from word 32, the histogram of the sample keys' order-preserving key high bytes. Rows
        are ``STATE_WORDS`` int32 apart (their first lines are polled from every SM)."""
        return states_base + cutlass.Int64(row) * (STATE_WORDS * 4)

    @cute.jit
    def _low_hist_addr(self, scan: SimpleNamespace, row) -> cutlass.Int64:
        """Distributed gates: row ``row``'s low-byte histogram (256 int32), past its key scores
        in the scores buffer (zeroed by the kernel, :meth:`_zero_low_hists`)."""
        return (
            scan.scores_base
            + (cutlass.Int64(row) * scan.scores_stride + scan.scores_stride - LOW_HIST_SCORES) * 2
        )

    @cute.jit
    def _zero_low_hists(self, scan: SimpleNamespace, group: cutlass.Int32):
        """Distributed gates, before any step is scored, by every scoring warp: CTA 0 zeroes the
        low-byte histograms of the rows whose first step is in its pair's slice, then fences
        (the zeros are in before any of those rows' first sample adds, so before any low item
        reads its row complete); a scoring-warp barrier then orders the zeroing before the scan."""
        lane = cute.arch.lane_idx()
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nthr = self.scan_groups * 128
        t = wid * 32 + lane
        if scan.cta == 0:
            r = scan.row0
            off = scan.off0
            pos = scan.p0
            while pos < scan.p1:
                length = self._scan_len_value(scan.lens0, scan.mCtxLens, scan.row0, r)
                if off == 0 and t < 256:
                    st_global_i32(self._low_hist_addr(scan, r) + t * 4, cutlass.Int32(0))
                pos = pos + self._n_steps(length) - off
                off = cutlass.Int32(0)
                r = r + 1
            fence_gpu()
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _request(self, row):
        """The request of query row ``row`` (its block-table row)."""
        if cutlass.const_expr(self.rows_per_request == 1):
            return row
        return row // self.rows_per_request

    @cute.jit
    def _scan_request(self, srow):
        """The request of scan row ``srow``."""
        if cutlass.const_expr(self.rows_per_request == self.scan_qn):
            return srow
        return srow // (self.rows_per_request // self.scan_qn)

    @cute.jit
    def _scan_len(self, mCtxLens: cute.Tensor, srow) -> cutlass.Int32:
        """Keys scan row ``srow`` scans: those of its last (longest) query row."""
        if cutlass.const_expr(self.scan_qn == 1):
            return mCtxLens[srow]
        return mCtxLens[srow * self.scan_qn + self.scan_qn - 1]

    @cute.jit
    def _scan_len_value(self, reg, mCtxLens: cute.Tensor, row0, srow):
        """``_scan_len`` of scan row ``srow`` of a slice starting at scan row ``row0``: lane ``r``
        of ``reg`` holds that of scan row ``row0 + r`` (see :meth:`_row_value`)."""
        k = srow - row0
        value = cute.arch.shuffle_sync(reg, k % 32)
        if k >= 32:
            value = self._scan_len(mCtxLens, srow)
        return value

    @cute.jit
    def _row_gates(self, scan: SimpleNamespace, srow) -> cutlass.Float32:
        """``given_rows``: in lane ``l``, the given gate of query row ``l % scan_qn`` of scan row
        ``srow`` (loaded one item ahead of its publication)."""
        q = cute.arch.lane_idx() % self.scan_qn
        return scan.mGates[cutlass.min(srow * self.scan_qn + q, scan.batch - 1)]

    @cute.jit
    def _row_gates2(self, scan: SimpleNamespace, srow) -> cutlass.Float32:
        """``gate_counts``: in lane ``l``, the second gate of query row ``l % scan_qn`` of scan
        row ``srow`` (as :meth:`_row_gates`)."""
        q = cute.arch.lane_idx() % self.scan_qn
        return scan.mGates2[cutlass.min(srow * self.scan_qn + q, scan.batch - 1)]

    @cute.jit
    def _row_refresh_scale(self, scan: SimpleNamespace, srow) -> cutlass.Float32:
        """``refresh``: in lane ``l``, the bin scale of query row ``l % scan_qn`` of scan row
        ``srow`` (as :meth:`_row_gates`)."""
        q = cute.arch.lane_idx() % self.scan_qn
        return scan.mRefreshScale[cutlass.min(srow * self.scan_qn + q, scan.batch - 1)]

    @cute.jit
    def _refresh_counts(self, scan: SimpleNamespace, srow) -> list:
        """``refresh``: lane ``l``'s bins ``[8 l, 8 l + 8)`` of the histogram of every query row of
        scan row ``srow`` (two 16-byte L2 loads per query row, for :meth:`_refresh_floors`)."""
        lane = cute.arch.lane_idx()
        counts = []
        for q in cutlass.range_constexpr(self.scan_qn):
            qrow = cutlass.min(srow * self.scan_qn + q, scan.batch - 1)
            base = self._state_addr(scan.states_base, qrow) + self.REFRESH_HIST_WORD * 4 + lane * 32
            counts.append(ldg_cg_v4(base) + ldg_cg_v4(base + 16))
        return counts

    @cute.jit
    def _refresh_floors(self, scan: SimpleNamespace, counts) -> cutlass.Int32:
        """``refresh``: in lane ``l``, the floor bin of query row ``l % scan_qn`` from its
        histogram ``counts`` (:meth:`_refresh_counts`): the highest bin with ``refresh_budget`` of
        the row's listed keys in or above it, 0 when it has fewer."""
        lane = cute.arch.lane_idx()
        budget = scan.refresh_budget
        floor = cutlass.Int32(0)
        for q in cutlass.range_constexpr(self.scan_qn):
            c = counts[q]
            own = cutlass.Int32(0)
            for k in cutlass.range_constexpr(8):
                own = own + c[k]
            # The listed keys in bins >= 8 lane (a suffix sum over the lanes).
            above = own
            for d in cutlass.range_constexpr(5):
                v = cute.arch.shuffle_sync_down(above, 1 << d)
                if lane + (1 << d) < 32:
                    above = above + v
            acc = above - own
            hit = above >= budget and acc < budget
            b = cutlass.Int32(0)
            if hit:
                found = cutlass.Int32(0)
                for k in cutlass.range_constexpr(7, -1, -1):
                    acc = acc + c[k]
                    if found == 0 and acc >= budget:
                        b = 8 * lane + k
                        found = cutlass.Int32(1)
            # One lane at most holds it.
            m = cutlass.Int32(cute.arch.vote_ballot_sync(hit))
            src = cutlass.Int32(cute.arch.popc((m & (-m)) - 1)) & 31
            bq = cute.arch.shuffle_sync(b, src)
            if m == 0:
                bq = cutlass.Int32(0)
            if lane % self.scan_qn == q:
                floor = bq
        return floor

    @cute.jit
    def _refresh_raise(self, scan: SimpleNamespace, srow, counts):
        """``refresh``, by a list warp after each batch of an item of scan row ``srow``: raise its
        query rows' floors (states word REFRESH_FLOOR_WORD, a max over every CTA scanning the
        row; the scoring warps read it for every tile) to those of their histograms ``counts``
        (:meth:`_refresh_counts`, read at the batch's start)."""
        lane = cute.arch.lane_idx()
        floor = self._refresh_floors(scan, counts)
        if lane < self.scan_qn and floor > 0:
            qrow = cutlass.min(srow * self.scan_qn + lane, scan.batch - 1)
            red_max_u32_global(
                self._state_addr(scan.states_base, qrow) + self.REFRESH_FLOOR_WORD * 4, floor
            )

    @cute.jit
    def _refresh_floor_of(self, scan: SimpleNamespace, qrow) -> cutlass.Int32:
        """``refresh``: query row ``qrow``'s current floor bin (its states word
        REFRESH_FLOOR_WORD, read relaxed from L2)."""
        return ld_relaxed_gpu(
            self._state_addr(scan.states_base, qrow) + self.REFRESH_FLOOR_WORD * 4
        )

    @cute.jit
    def _list_sinks(self, scan, arow, list_addr, sink_word, mine, masks, a, entry0, key0, length):
        """``sink_keys``, by a list warp lane for attention row ``arow`` (``a``-th of the scan row,
        whose longest query row has ``length`` keys): the kept keys of its word if it holds sink
        keys (``sink_word``; keys from ``key0``, KV-pool rows from ``entry0``) into the list slots
        of their positions, and the row's sink count in its states (lane holding key 0)."""
        if sink_word:
            w = mine
            while w != 0:
                bit = cutlass.Int32(cute.arch.popc((w & (-w)) - 1))
                e = entry0 + bit
                if cutlass.const_expr(self.attn_mult == 2):
                    for j in cutlass.range_constexpr(2):
                        e = e | (((masks[a * 2 + j] >> bit) & 1) << (self.PAIR_BIT_0 + j))
                st_global_i32(list_addr + cutlass.Int64(key0 + bit) * 4, e)
                w = w & (w - 1)
            if key0 == 0:
                # The row's (or row pair's longer row's) keys: its sinks are its first ones.
                q_last = a * self.attn_mult + self.attn_mult - 1
                rows_len = length - (self.scan_qn - 1 - q_last)
                st_global_i32(
                    self._state_addr(scan.states_base, arow) + self.SINK_WORD * 4,
                    cutlass.min(rows_len, cutlass.Int32(self.sink_keys)),
                )

    @cute.jit
    def _refresh_bin(self, lo, hi, scale, gate, inv) -> cutlass.Int32:
        """``refresh``: the bin of a key whose head sum's fp16 halves are ``lo`` and ``hi`` and key
        scale ``scale`` (its score in fp32) over [gate, gate + REFRESH_BINS / inv), clamped to the
        first and last bins."""
        x = ((cutlass.Float32(lo) + cutlass.Float32(hi)) * scale - gate) * inv
        x = cutlass.min(
            cutlass.max(x, cutlass.Float32(0.0)), cutlass.Float32(self.REFRESH_BINS - 1)
        )
        return cutlass.Int32(x)

    @cute.jit
    def _refresh_keep(self, scan: SimpleNamespace, keep, lo, hi, scale, gate, inv, floor, qrow):
        """``refresh``: ``keep`` and the key's bin (:meth:`_refresh_bin`, bin scale ``inv``) at least
        ``floor``, the kept keys counted in query row ``qrow``'s histogram (one add per distinct
        bin)."""
        rbin = self._refresh_bin(lo, hi, scale, gate, inv)
        state = self._state_addr(scan.states_base, qrow)
        cut = cute.arch.vote_ballot_sync(keep and rbin < floor)
        keep = keep and rbin >= floor
        b = cutlass.Int32(-1)
        if keep:
            b = rbin
        self._warp_count_global(state + self.REFRESH_HIST_WORD * 4, b)
        if cute.arch.lane_idx() == 0 and cut != 0:
            red_add_global(state + self.REFRESH_CUT_WORD * 4, cutlass.Int32(cute.arch.popc(cut)))
        return keep

    @cute.jit
    def _mla_block(self, scan: SimpleNamespace, row, page) -> cutlass.Int32:
        """KV-pool block of MLA page ``page`` of row ``row``: the block table's entry times
        ``mla_block_scale`` plus ``mla_block_offset`` (a pool that interleaves layers' blocks)."""
        entry = scan.mMlaBT[(self._request(row), page)]
        return entry * scan.mla_block_scale + scan.mla_block_offset

    @cute.jit
    def _list_addr(self, lists_base: cutlass.Int64, row) -> cutlass.Int64:
        return lists_base + cutlass.Int64(row) * (self.k_cap * 4)

    # ----------------------------------------------------------------------------------------
    # Loader (both CTAs): this CTA's index-K tiles and key scales, its half of the indexer
    # query's heads and all head weights (TMA). It is the only scan role that walks the
    # cursor (with ``scan_dual_loader`` with a helper): the others take each item from its slot.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def scan_load(self, scan: SimpleNamespace, helper: cutlass.Constexpr = False):
        """The scan's loader; with ``helper`` the second loader warp (``scan_dual_loader``), which
        walks the same items but publishes none and issues only the odd pair steps."""
        ring = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.scan_ring_stages
        )
        # The key-scale ring (one stage per pair step), its index and phase carried along.
        sc_ring = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.scan_sc_stages
        )
        # Item slots: info (shared memory), query half and head weights.
        islot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.scan_item_slots
        )
        # Index-K pages into the pair MMA's A ring (the 2-CTA TMA completes on the leader's barrier).
        gIK = cute.local_tile(scan.mIdxK, (self.idx_page, self.index_dim), coord=(None, None, None))
        sIK_tma = cute.make_tensor(scan.sIK.iterator, scan.a_tma_view.outer)
        tIKs, tIKg = cpasync.tma_partition(
            scan.tma_atom_ik, 0, cute.make_layout(1), sIK_tma, cute.group_modes(gIK, 0, 2)
        )
        # Key scales into this CTA's scale ring.
        s_view = cute.make_layout(
            (self.idx_page, self.idx_pages_per_tile, self.scan_sc_stages),
            stride=(1, self.idx_page, self.scan_tile),
        )
        sIS_tma = cute.make_tensor(scan.sIS.iterator, s_view)
        gIS = cute.local_tile(scan.mIdxS, (self.idx_page,), coord=(None, None))
        tISs, tISg = cpasync.tma_partition(scan.tma_atom_is, 0, cute.make_layout(1), sIS_tma, gIS)
        # This CTA's half of the query's heads (operand B of the pair MMA).
        gIQ = cute.local_tile(
            scan.mIdxQ, cute.slice_(self.scan_mma_tiler, (0, None, None)), (None, None, None)
        )
        tCgB = scan.tiled_mma.get_slice(scan.cta).partition_B(gIQ)
        tIQs, tIQg = cpasync.tma_partition(
            scan.tma_atom_iq,
            0,
            cute.make_layout(1),
            cute.group_modes(scan.sIQ, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tIQg = tIQg[(None, 0, None, None)]
        if cutlass.const_expr(self.scan_evict_first):
            scan = SimpleNamespace(**vars(scan), l2_policy=self._scan_l2_policy(scan))
        gIW = cute.local_tile(scan.mIdxW, (self.scan_n,), coord=(None, None))
        tIWs, tIWg = cpasync.tma_partition(
            scan.tma_atom_iw,
            0,
            cute.make_layout(1),
            cute.group_modes(scan.sIW, 0, 1),
            cute.group_modes(gIW, 0, 1),
        )
        lane = cute.arch.lane_idx()
        steps = cutlass.Int32(0)
        sItem = scan.sItem
        sItemF = cute.recast_tensor(sItem, cutlass.Float32)
        # Lengths (and given gates) of the slice's first 32 rows, one per lane: walking the
        # cursor makes no global loads, so the next item's block ids can be loaded while this
        # item's steps go out.
        r_lane = cutlass.min(scan.row0 + lane, scan.srows - 1)
        if cutlass.const_expr(self.row_clusters):
            lens_reg = self._scan_len(scan.mCtxLens, r_lane)
        else:
            lens_reg = scan.lens0
        gate_f = cutlass.Float32(0.0)
        row0 = scan.row0
        p1 = scan.p1
        cur_row = row0
        cur_off = scan.off0
        cur_pos = scan.p0
        have = cur_pos < p1
        row = cur_row
        begin = cutlass.Int32(0)
        count = cutlass.Int32(0)
        length = cutlass.Int32(0)
        blk_reg = cutlass.Int32(0)
        blk_reg2 = cutlass.Int32(0)
        item_i = cutlass.Int32(0)
        if cutlass.const_expr(self.v3_split):
            # Role split: the items are walked by _scan_load_rr below.
            have = cur_pos < cutlass.Int32(0)
        if cutlass.const_expr(self.scan_newest_first):
            # The cursor's offset is the top of the row's segment still to scan (-1: not
            # started).
            cur_off = cutlass.Int32(-1)
        if have:
            row, begin, count, length, cur_row, cur_off, cur_pos = self._scan_next_any(
                scan, lens_reg, cur_row, cur_off, cur_pos
            )
            if cutlass.const_expr(self.scan_plan_given):
                # The step's plan holds the first item's block ids.
                ids = PLAN_BLOCK_IDS + scan.cta * PLAN_BLOCKS
                blk_reg = scan.mScanPlan[(scan.cluster, ids + lane)]
                blk_reg2 = blk_reg
                if cutlass.const_expr(self.item_blk_regs > 1):
                    blk_reg2 = scan.mScanPlan[(scan.cluster, ids + 32 + lane)]
            else:
                blk_reg, blk_reg2 = self._item_blocks(
                    scan, row, begin, length, count=count if self.scan_newest_first else None
                )
        self._stamp_phase(scan, 2900)
        if cutlass.const_expr(self.pdl and not helper):
            # The rows' lengths and block tables come from before the step's kernels: the first
            # item is set up before the wait for the previous kernel (the queries, the head
            # weights and the newest keys come from it). The helper waited before its role.
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.scan_only):
                # BMM is done and all scan_only CTAs are resident: arm dependent (attend_only)
                # immediately so it launches on the first SMs freed as scan_only CTAs exit.
                cute.arch.griddepcontrol_launch_dependents()
        self._stamp_phase(scan, 2700)
        gate_reg = cutlass.Float32(0.0)
        if cutlass.const_expr(self.sample_stride == 0):
            gate_reg = scan.mGates[r_lane]
        g2_reg = cutlass.Float32(0.0)
        if cutlass.const_expr(self.gate_counts and self.scan_qn == 1 and not self.v3_split):
            g2_reg = scan.mGates2[r_lane]
        if cutlass.const_expr(self.v3_split):
            ring, sc_ring, islot = self._scan_load_rr(
                scan, ring, sc_ring, islot, tIKg, tIKs, tISg, tISs, tIQg, tIQs, tIWg, tIWs, helper
            )
        gq = cutlass.Float32(0.0)
        if cutlass.const_expr(self.given_rows):
            if have:
                gq = self._row_gates(scan, row)
        # gate_counts with several query rows per scan row: the current item's second gates.
        g2q = cutlass.Float32(0.0)
        if cutlass.const_expr(self.gate_counts and self.given_rows):
            if have:
                g2q = self._row_gates2(scan, row)
        # refresh: the current item's bin scale.
        rscale = cutlass.Float32(0.0)
        if cutlass.const_expr(self.refresh):
            if have:
                rscale = self._row_refresh_scale(scan, row)
        if cutlass.const_expr(self.smem_sample_hist and not helper):
            # Zero this CTA's sample histograms (two sets of scan_qn x 256 int32); the first
            # item's w_full arrival orders the zeros before the scoring warps' adds.
            for i in cutlass.range_constexpr(2 * self.scan_qn * 256 // 32):
                st_shared_i32(
                    scan.sample_hist + (i * 32 + cute.arch.lane_idx()) * 4, cutlass.Int32(0)
                )
        while have:
            n_row = row
            n_begin = begin
            n_count = cutlass.Int32(0)
            n_length = length
            n_blk = blk_reg
            n_blk2 = blk_reg2
            n_gq = gq
            n_g2q = g2q
            have_next = cur_pos < p1
            if have_next:
                n_row, n_begin, n_count, n_length, cur_row, cur_off, cur_pos = self._scan_next_any(
                    scan, lens_reg, cur_row, cur_off, cur_pos
                )
                n_blk, n_blk2 = self._item_blocks(
                    scan,
                    n_row,
                    n_begin,
                    n_length,
                    count=n_count if self.scan_newest_first else None,
                )
                if cutlass.const_expr(self.given_rows):
                    n_gq = self._row_gates(scan, n_row)
                    if cutlass.const_expr(self.gate_counts):
                        n_g2q = self._row_gates2(scan, n_row)
            n_rscale = rscale
            if cutlass.const_expr(self.refresh):
                n_rscale = self._row_refresh_scale(scan, n_row)
            if cutlass.const_expr(self.trace_tiles):
                if item_i == 0:
                    self._stamp_phase(scan, 2840)
            if cutlass.const_expr(not helper):
                # The item's slot: only the loader publishes it.
                if count > 0:
                    self._stamp_item(scan, item_i, 0)
                    if cutlass.const_expr(self.sample_stride == 0):
                        gate_f = self._row_value(gate_reg, scan.mGates, row0, row)
                    g2_f = g2q
                    if cutlass.const_expr(self.gate_counts and self.scan_qn == 1):
                        g2_f = self._row_value(g2_reg, scan.mGates2, row0, row)
                    # The slot is rewritten only once the scoring and list warps (w_empty) and the
                    # leader's MMA warp (q_empty, committed after it read the slot) are past its
                    # previous item.
                    cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
                    cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
                    self._stamp_item(scan, item_i, 1)
                    if lane == 0:
                        sItem[(0, islot.index)] = row
                        sItem[(1, islot.index)] = begin
                        sItem[(2, islot.index)] = count
                        sItem[(3, islot.index)] = length
                        sItemF[(4, islot.index)] = gate_f
                        sItem[(5, islot.index)] = cutlass.Int32(self.ITEM_MAIN)
                        if cutlass.const_expr(self.refresh and not self.given_rows):
                            sItemF[(7, islot.index)] = rscale
                    if cutlass.const_expr(self.given_rows):
                        if lane < self.scan_qn:
                            sItemF[(8 + lane, islot.index)] = gq
                            if cutlass.const_expr(self.refresh):
                                sItemF[(12 + lane, islot.index)] = rscale
                    if cutlass.const_expr(self.gate_counts):
                        if lane < self.scan_qn:
                            sItemF[(self.gate2_word + lane, islot.index)] = g2_f
                    cute.arch.sync_warp()
                    # The row's query half (into the leader's barrier) and head weights.
                    self._stamp_item(scan, item_i, 2)
                    q_bar = scan.q_full + islot.index
                    w_bar = scan.w_full + islot.index
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            q_bar, self.scan_q_bytes, scan.leader
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(w_bar, self.scan_w_bytes)
                    cute.copy(
                        scan.tma_atom_iq,
                        tIQg[(None, 0, row)],
                        tIQs[(None, islot.index)],
                        tma_bar_ptr=q_bar,
                    )
                    cute.copy(
                        scan.tma_atom_iw,
                        tIWg[(None, 0, row)],
                        tIWs[(None, islot.index)],
                        tma_bar_ptr=w_bar,
                    )
                    self._stamp_item(scan, item_i, 3)
                    if cutlass.const_expr(self.trace_tiles):
                        if item_i == 0:
                            self._stamp_phase(scan, 2860)
                    islot.advance()
                    if lane == 0:
                        self._progress(scan.progress, scan.bidx, 10, islot.count)
            for j in cutlass.range(count, unroll=1):
                if cutlass.const_expr(self.trace_tiles):
                    if steps == 0:
                        self._stamp_phase(scan, 2720)
                ring, sc_ring = self._loader_step(
                    scan, helper, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2,
                    tIKg, tIKs, tISg, tISs, None, None,
                    self.scan_evict_first and self.sample_first_pages == 0,
                )  # fmt: skip
                steps = steps + 1
            row = n_row
            begin = n_begin
            count = n_count
            length = n_length
            blk_reg = n_blk
            blk_reg2 = n_blk2
            gq = n_gq
            g2q = n_g2q
            rscale = n_rscale
            have = have_next
            item_i = item_i + 1
        if cutlass.const_expr(helper):
            return
        if cutlass.const_expr(self.sample_stride > 0):
            # Then the gates of this cluster's rows (unless the list items select them), and the
            # list items of its slice (the main items again), made from the stored scores.
            if lane == 0:
                self._stamp_cta(scan, 1220)
            if cutlass.const_expr(self.dist_gates):
                islot = self._load_low_items(scan, islot, lens_reg, row0, p1)
            elif cutlass.const_expr(self.row_clusters or not self.list_gates):
                islot = self._load_gate_items(scan, islot)
            # List items: the slice's steps again, up to ``_list_item_rows`` rows and a stash of
            # tiles per item (with row clusters the gate item builds the lists).
            cur_row = row0
            cur_off = scan.off0
            cur_pos = scan.p0
            if cutlass.const_expr(self.row_clusters):
                cur_pos = p1
            while cur_pos < p1:
                first_row = cur_row
                first_off = cur_off
                first_pos = cur_pos
                nrows = cutlass.Int32(0)
                full = cutlass.Int32(0)
                while full == 0:
                    length = self._scan_len_value(lens_reg, scan.mCtxLens, row0, cur_row)
                    avail = self._n_steps(length) - cur_off
                    take = cutlass.min(
                        cutlass.min(avail, p1 - cur_pos),
                        self.list_stash_tiles - (cur_pos - first_pos),
                    )
                    cur_pos = cur_pos + take
                    nrows = nrows + 1
                    if take < avail:
                        # The row goes on in the next item.
                        cur_off = cur_off + take
                        full = cutlass.Int32(1)
                    else:
                        cur_row = cur_row + 1
                        cur_off = cutlass.Int32(0)
                        if nrows == self._list_item_rows():
                            full = cutlass.Int32(1)
                    if cur_pos >= p1:
                        full = cutlass.Int32(1)
                islot = self._load_side_item(
                    scan,
                    islot,
                    self.ITEM_LIST,
                    first_row,
                    first_off,
                    cur_pos - first_pos,
                    cutlass.Int32(0),
                )
        # The closing slot. The scoring and list warps release a slot (w_empty) without waiting
        # for the leader's MMA warp, which may still be items behind on side items: without the
        # q_empty wait the slot's w_full could complete a second phase before that warp waits
        # on the first, and its parity wait would then never return.
        cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
        cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
        if lane == 0:
            sItem[(5, islot.index)] = cutlass.Int32(self.ITEM_CLOSE)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.w_full + islot.index)
        if lane == 0:
            self._progress(scan.progress, scan.bidx, 10, islot.count + (1 << 20))

    @cute.jit
    def _pdl_wait_unless_scan_loader(self, warp_idx):
        """Wait for the previous kernel (programmatic dependent launch), except in the scan's
        loader, which waits in :meth:`scan_load` once its first item is set up; with
        ``attend_early`` except in the K loader and the QK warp, which wait in their unit loops
        (:meth:`load_tma_qk`, before a unit's Q)."""
        if cutlass.const_expr(self.attend_early):
            if warp_idx != self.load_tma_k_warp_id and warp_idx != self.mma_qk_warp_id:
                cute.arch.griddepcontrol_wait()
        elif cutlass.const_expr(self.attend_only):
            cute.arch.griddepcontrol_wait()
        else:
            if warp_idx != self.scan_load_warp_id:
                cute.arch.griddepcontrol_wait()

    @cute.jit
    def _loader_step(
        self, scan, helper: cutlass.Constexpr, ring, sc_ring, steps, j, item_i, blk_reg,
        blk_reg2, tIKg, tIKs, tISg, tISs, skip=None, begin=None,
        evict: cutlass.Constexpr = False,
    ):  # fmt: skip
        """Step ``j`` of the current item from this loader warp (:meth:`_issue_scan_step`): with
        ``scan_dual_loader`` the loader issues the even steps and the helper the odd ones, both
        keeping both rings' states."""
        if cutlass.const_expr(self.scan_dual_loader):
            if steps % 2 == (1 if helper else 0):
                ring, sc_ring = self._issue_scan_step(
                    scan, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2, tIKg, tIKs, tISg,
                    tISs, skip, begin, evict,
                )  # fmt: skip
            else:
                ring.advance()
                sc_ring.advance()
        else:
            ring, sc_ring = self._issue_scan_step(
                scan, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2, tIKg, tIKs, tISg, tISs,
                skip, begin, evict,
            )  # fmt: skip
        return ring, sc_ring

    @cute.jit
    def _scan_l2_policy(self, scan: SimpleNamespace) -> cutlass.Int64:
        """``scan_evict_first``: the L2 policy of the scan's index-K loads: evict-first, or with
        ``scan_evict_min_keys`` evict-first only if the query rows' lengths add up to at least
        that many keys per query row of a request (one load and a warp sum per 32 rows)."""
        policy = cutlass.Int64(L2_EVICT_FIRST)
        if cutlass.const_expr(self.scan_evict_min_keys > 0):
            lane = cute.arch.lane_idx()
            rows = scan.mCtxLens.shape[0]
            total = cutlass.Int32(0)
            for r in cutlass.range(lane, rows, 32, unroll=1):
                total = total + scan.mCtxLens[r]
            for d in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << d)
            if total < cutlass.Int32(self.scan_evict_min_keys * self.rows_per_request):
                policy = cutlass.Int64(L2_EVICT_NORMAL)
        return policy

    @cute.jit
    def _issue_scan_step(
        self, scan, ring, sc_ring, steps, j, item_i, blk_reg, blk_reg2, tIKg, tIKs, tISg, tISs,
        skip=None, begin=None, evict: cutlass.Constexpr = False,
    ):  # fmt: skip
        """Loader: the index-K tiles and key scales of step ``j`` of the current item (this CTA's
        pages, TMA) into ring stage ``ring`` and scale stage ``sc_ring`` (``steps`` modulo its
        stages); returns both rings' advanced states. With ``skip`` (a main item of a
        sample-first row, first step ``begin``) the row's sample pages are not loaded (their
        stage bytes are left stale; the scoring warps mask their keys). With ``evict`` (pages this
        launch reads once) the loads take an L2 evict-first hint (``scan_evict_first``)."""
        lane = cute.arch.lane_idx()
        ppt = self.idx_pages_per_tile
        if cutlass.const_expr(self.scan_loader_ptx):
            sc = sc_ring.index
            sc_phase = sc_ring.phase
        else:
            sc = steps % self.scan_sc_stages
            sc_phase = ((steps // self.scan_sc_stages) % 2) ^ 1
        cute.arch.mbarrier_wait(scan.ring_empty + ring.index, ring.phase)
        if j == 0:
            self._stamp_item(scan, item_i, 4)
        cute.arch.mbarrier_wait(scan.sc_empty + sc, sc_phase)
        if j == 0:
            self._stamp_item(scan, item_i, 5)
        bar = scan.ring_full + ring.index
        sc_bar = scan.sc_full + sc
        # Pages of this step that are a sample-first row's sample pages (a bit per page).
        sbits = cutlass.Int32(0)
        tile_tx = cutlass.Int32(self.scan_tile_bytes)
        scale_tx = cutlass.Int32(self.scan_scale_bytes)
        if cutlass.const_expr(skip is not None):
            s = self.sample_first_pages
            q0 = (2 * (begin + j) + scan.cta) * ppt
            if skip != 0:
                for pg in cutlass.range_constexpr(ppt):
                    if (q0 + pg) % s == s // 2:
                        sbits = sbits | cutlass.Int32(1 << pg)
            nload = ppt - cute.arch.popc(sbits)
            tile_tx = nload * (self.scan_tile_bytes // ppt)
            scale_tx = nload * (self.scan_scale_bytes // ppt)
        if cutlass.const_expr(self.scan_loader_ptx):
            # The step's block ids (uniform), then one elected thread issues all its loads.
            blks = []
            for pg in cutlass.range_constexpr(ppt):
                blk = cute.arch.shuffle_sync(blk_reg, (ppt * j + pg) % 32)
                if cutlass.const_expr(self.item_blk_regs > 1):
                    blk_hi = cute.arch.shuffle_sync(blk_reg2, (ppt * j + pg) % 32)
                    if ppt * j + pg >= 32:
                        blk = blk_hi
                blks.append(blk)
            ik_stage = self._ring_stage_addr(scan, ring.index)
            ik_dsts = [ik_stage + pg * (self.idx_page * self.index_dim) for pg in range(ppt)]
            is_dsts = [cutlass.Int32(tISs[(None, pg, sc)].iterator.toint()) for pg in range(ppt)]
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tile_tx, scan.leader)
                cute.arch.mbarrier_arrive_and_expect_tx(sc_bar, scale_tx)
                tma_scan_step(
                    scan.tma_atom_ik,
                    scan.tma_atom_is,
                    ik_dsts,
                    cutlass.Int32(bar.toint()),
                    is_dsts,
                    cutlass.Int32(sc_bar.toint()),
                    blks,
                    skip_mask=sbits if skip is not None else None,
                    cache_policy=scan.l2_policy if evict else None,
                )
            ring.advance()
            sc_ring.advance()
            if lane == 0:
                self._progress(scan.progress, scan.bidx, 0, steps + 1)
                if scan.cta == 0:
                    self._stamp(scan, steps, 0)
            return ring, sc_ring
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar, tile_tx, scan.leader)
            cute.arch.mbarrier_arrive_and_expect_tx(sc_bar, scale_tx)
        for pg in cutlass.range_constexpr(ppt):
            blk = cute.arch.shuffle_sync(blk_reg, (ppt * j + pg) % 32)
            if cutlass.const_expr(self.item_blk_regs > 1):
                blk_hi = cute.arch.shuffle_sync(blk_reg2, (ppt * j + pg) % 32)
                if ppt * j + pg >= 32:
                    blk = blk_hi
            load = True
            if cutlass.const_expr(skip is not None):
                load = ((sbits >> pg) & cutlass.Int32(1)) == 0
            if load:
                if cutlass.const_expr(evict):
                    cute.copy(
                        scan.tma_atom_ik, tIKg[(None, 0, 0, blk)], tIKs[(None, pg, ring.index)],
                        tma_bar_ptr=bar, cache_policy=scan.l2_policy,
                    )  # fmt: skip
                    cute.copy(
                        scan.tma_atom_is, tISg[(None, 0, blk)], tISs[(None, pg, sc)],
                        tma_bar_ptr=sc_bar, cache_policy=scan.l2_policy,
                    )  # fmt: skip
                else:
                    cute.copy(
                        scan.tma_atom_ik, tIKg[(None, 0, 0, blk)], tIKs[(None, pg, ring.index)],
                        tma_bar_ptr=bar,
                    )  # fmt: skip
                    cute.copy(
                        scan.tma_atom_is, tISg[(None, 0, blk)], tISs[(None, pg, sc)],
                        tma_bar_ptr=sc_bar,
                    )  # fmt: skip
        ring.advance()
        sc_ring.advance()
        if lane == 0:
            self._progress(scan.progress, scan.bidx, 0, steps + 1)
            if scan.cta == 0:
                self._stamp(scan, steps, 0)
        return ring, sc_ring

    @cute.jit
    def _load_gate_items(self, scan: SimpleNamespace, islot: pipeline.PipelineState):
        """One gate item per row of this cluster that has a gate (rows ``cluster + k clusters``);
        the k-th is computed by CTA ``k % 2``'s scoring warps (row -1 in the other CTA), so both
        CTAs publish the same items."""
        if cutlass.const_expr(self.row_clusters):
            # Every CTA of the row's cluster selects its gate and builds its lists (also for a
            # row that keeps every key).
            r = scan.cluster // self.rc_pairs
            length = cutlass.Int32(0)
            if r < scan.batch:
                length = scan.mCtxLens[r]
            if r < scan.batch:
                islot = self._load_side_item(
                    scan, islot, self.ITEM_GATE, r, cutlass.Int32(0), cutlass.Int32(0), length
                )
        else:
            islot = self._load_gate_items_all(scan, islot)
        return islot

    @cute.jit
    def _load_gate_items_all(self, scan: SimpleNamespace, islot: pipeline.PipelineState):
        """One gate item per row of this cluster that has a gate (see :meth:`_load_gate_items`).
        A warm-up pair (``code_warmup``) takes none; the other clusters share them."""
        k = cutlass.Int32(0)
        r = scan.cluster
        if cutlass.const_expr(scan.warm is not None):
            clusters = scan.clusters - scan.warm
            if scan.cluster >= clusters:
                r = scan.batch
        else:
            clusters = scan.clusters
        while r < scan.batch:
            length = scan.mCtxLens[r]
            if self._gate_rank(length) > 0:
                mine = cutlass.Int32(-1)
                if k % 2 == scan.cta:
                    mine = r
                islot = self._load_side_item(
                    scan, islot, self.ITEM_GATE, mine, cutlass.Int32(0), cutlass.Int32(0), length
                )
                k = k + 1
            r = r + clusters
        return islot

    @cute.jit
    def _load_low_items(
        self, scan: SimpleNamespace, islot: pipeline.PipelineState, lens_reg, row0, p1
    ):
        """Distributed gates: low items over this CTA pair's slice, up to ``LOW_ITEM_ROWS`` rows
        each (see :meth:`_scan_low_pass`)."""
        cur_row = row0
        cur_off = scan.off0
        cur_pos = scan.p0
        while cur_pos < p1:
            first_row = cur_row
            first_off = cur_off
            first_pos = cur_pos
            nrows = cutlass.Int32(0)
            full = cutlass.Int32(0)
            while full == 0:
                length = self._scan_len_value(lens_reg, scan.mCtxLens, row0, cur_row)
                avail = self._n_steps(length) - cur_off
                take = cutlass.min(avail, p1 - cur_pos)
                cur_pos = cur_pos + take
                nrows = nrows + 1
                if take < avail:
                    cur_off = cur_off + take
                    full = cutlass.Int32(1)
                else:
                    cur_row = cur_row + 1
                    cur_off = cutlass.Int32(0)
                    if nrows == self.LOW_ITEM_ROWS:
                        full = cutlass.Int32(1)
                if cur_pos >= p1:
                    full = cutlass.Int32(1)
            islot = self._load_side_item(
                scan, islot, self.ITEM_LOW, first_row, first_off, cur_pos - first_pos,
                cutlass.Int32(0),
            )  # fmt: skip
        return islot

    def _list_item_rows(self) -> int:
        """Scan rows per list item at most (with list gates: their gates fit
        ``LIST_GATE_SLOTS``)."""
        if not self.list_gates:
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
        """Publish an item without query or weights (gate / list items): the slot protocol is
        kept (plain arrivals on its query and weight barriers)."""
        lane = cute.arch.lane_idx()
        sItem = scan.sItem
        # As for main items: rewrite the slot only once all its readers are past it.
        cute.arch.mbarrier_wait(scan.w_empty + islot.index, islot.phase)
        cute.arch.mbarrier_wait(scan.q_empty + islot.index, islot.phase)
        if lane == 0:
            sItem[(0, islot.index)] = row
            sItem[(1, islot.index)] = begin
            sItem[(2, islot.index)] = count
            sItem[(3, islot.index)] = length
            sItem[(5, islot.index)] = cutlass.Int32(kind)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.q_full + islot.index, scan.leader)
            cute.arch.mbarrier_arrive(scan.w_full + islot.index)
        islot.advance()
        return islot

    # ----------------------------------------------------------------------------------------
    # MMA warp of the leader CTA: the pair's scoring MMA (both CTAs' 128-key tiles x the
    # query's heads, fp16 accumulation); each CTA's accumulator holds its own keys.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def scan_mma(self, scan: SimpleNamespace, tmem_ptr16, helper: cutlass.Constexpr = False):
        """The leader's scan MMA warp; with ``helper`` the second MMA warp (``scan_dual_mma``),
        which walks the same items and issues the odd pair steps' MMAs (the MMA warp the even
        ones): one warp's wait / issue / commit loop takes ~300 ns per step."""
        if scan.cta == 0:
            tiled_mma = scan.tiled_mma
            tCrA = tiled_mma.make_fragment_A(scan.sIK)
            tCrB = tiled_mma.make_fragment_B(scan.sIQ)
            acc_shape = tiled_mma.partition_shape_C(self.scan_mma_tiler[:2])
            acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.scan_acc_stages))
            tCtAcc = cute.make_tensor(tmem_ptr16 + self.scan_acc_offset * 2, acc_fake.layout)
            ring = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.scan_ring_stages
            )
            acc = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.scan_acc_stages
            )
            islot = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.scan_item_slots
            )
            done = cutlass.Int32(0)
            while done == 0:
                if cutlass.const_expr(self.scan_mma_delay > 0):
                    nanosleep(cutlass.Int32(self.scan_mma_delay))
                cute.arch.mbarrier_wait(scan.w_full + islot.index, islot.phase)
                if scan.sItem[(5, islot.index)] == self.ITEM_CLOSE:
                    done = cutlass.Int32(1)
                else:
                    # Only main items have MMAs (the others' query slots only keep the phases).
                    count = cutlass.Int32(0)
                    if (
                        scan.sItem[(5, islot.index)] == self.ITEM_MAIN
                        or scan.sItem[(5, islot.index)] == self.ITEM_SAMPLE
                    ):
                        count = scan.sItem[(2, islot.index)]
                    cute.arch.mbarrier_wait(scan.q_full + islot.index, islot.phase)
                    if cutlass.const_expr(self.trace_tiles):
                        if islot.count == 0:
                            self._stamp_phase(scan, 2760)
                    for j in cutlass.range(count, unroll=1):
                        mine = cutlass.Int32(1)
                        if cutlass.const_expr(self.scan_dual_mma):
                            # The MMA warp issues the even steps, the helper the odd ones.
                            mine = cutlass.Int32(acc.count % 2 == (1 if helper else 0))
                        if mine != 0:
                            cute.arch.mbarrier_wait(scan.ring_full + ring.index, ring.phase)
                            if cute.arch.lane_idx() == 0:
                                self._stamp(scan, acc.count, 1)
                            if cutlass.const_expr(self.trace_tiles):
                                if acc.count == 0:
                                    self._stamp_phase(scan, 2780)
                            if cutlass.const_expr(self.any_gate and self.gate_acc_stage >= 0):
                                # The gate's accumulator overlaps this stage: its first
                                # use waits until the pair's gates read it. With scan_dual_mma,
                                # both the even-step warp and odd-step helper must wait before
                                # their first step at or after gate_acc_stage.
                                gate_wait_step = (
                                    self.gate_acc_stage
                                    + (1 if (self.gate_acc_stage % 2 == 0) == helper else 0)
                                    if self.scan_dual_mma
                                    else self.gate_acc_stage
                                )
                                if acc.count == gate_wait_step:
                                    cute.arch.mbarrier_wait(scan.gate_done, 0)
                            cute.arch.mbarrier_wait(scan.acc_empty + acc.index, acc.phase)
                            if cutlass.const_expr(self.umma_ptx):
                                self._scan_mma_ptx(
                                    scan, tCtAcc[(None, None, None, acc.index)], ring.index,
                                    islot.index,
                                )  # fmt: skip
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for kb in cutlass.range_constexpr(cute.size(tCrA.shape[2])):
                                    cute.gemm(
                                        tiled_mma,
                                        tCtAcc[(None, None, None, acc.index)],
                                        tCrA[(None, None, kb, ring.index)],
                                        tCrB[(None, None, kb, islot.index)],
                                        tCtAcc[(None, None, None, acc.index)],
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            # Both CTAs' ring stage is free and their accumulators are ready.
                            with cute.arch.elect_one():
                                tcgen05.commit(
                                    scan.ring_empty + ring.index, scan.pair_mask,
                                    tcgen05.CtaGroup.TWO,
                                )  # fmt: skip
                                tcgen05.commit(
                                    scan.acc_full + acc.index, scan.pair_mask,
                                    tcgen05.CtaGroup.TWO,
                                )  # fmt: skip
                            if cutlass.const_expr(self.trace_tiles):
                                if acc.count == 0:
                                    self._stamp_phase(scan, 2740)
                            if cute.arch.lane_idx() == 0:
                                self._progress(scan.progress, scan.bidx, 1, acc.count + 1)
                                self._stamp(scan, acc.count, 2)
                        ring.advance()
                        acc.advance()
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            scan.q_empty + islot.index, scan.pair_mask, tcgen05.CtaGroup.TWO
                        )
                    islot.advance()
                    if cute.arch.lane_idx() == 0:
                        self._progress(scan.progress, scan.bidx, 14, islot.count)

    @cute.jit
    def _ring_stage_addr(self, scan: SimpleNamespace, stage) -> cutlass.Int32:
        """Shared-memory address of index-K ring stage ``stage`` (the ``scan_ring_extra`` stages
        past ``scan_stages`` are in the V ring)."""
        size = self.scan_tile * self.index_dim
        addr = cutlass.Int32(scan.sIK.iterator.toint()) + stage * size
        if cutlass.const_expr(self.scan_ring_extra > 0):
            if stage >= self.scan_stages:
                addr = scan.ring_v_base + (stage - self.scan_stages) * size
        return addr

    def _scan_mma_ptx(self, scan: SimpleNamespace, acc: cute.Tensor, ring_stage, q_slot):
        """A scan step's MMAs (M = both CTAs' 128-key tiles, N ``scan_n`` heads, K 32 each) in
        one PTX block from one elected thread (see ``_mma_qk_ptx``). Per CTA, a ring stage holds
        128 keys and a query slot ``scan_n / 2`` heads, each ``index_dim`` = 128 B per row in
        128-byte swizzled K-major tiles; a k-block step is 32 B. The first MMA overwrites the
        accumulator."""
        u = cute.arch.make_warp_uniform
        # Warp-collective: computed by the whole warp, before electing the issuing thread.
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
                # Instruction descriptor: F16 D, E4M3 A / B, both K-major, N scan_n, M 256.
                ((self.scan_n >> 3) << 17) | ((2 * self.scan_tile >> 4) << 24),
                0,
            )

    # ----------------------------------------------------------------------------------------
    # Scoring warps: groups of four warps taking the pair steps in turn.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def scan_score(self, scan: SimpleNamespace, group: cutlass.Int32):
        """Score pair steps ``s`` with ``s % scan_groups == group`` of this CTA's items (this
        warp's 32 keys of each): the keep masks against the given gates go to the list warps;
        with in-kernel gates the fp16 scores are stored instead, and gate items (a row's gate)
        and list items (this CTA's part of its slice's lists) are made by all scoring warps
        together. Every warp walks all item slots and
        frees each slot once past it (the loader refills a slot once both list warps and every
        scoring warp are done)."""
        lane = cute.arch.lane_idx()
        first = lane == 0 and cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 == 0
        if first:
            self._progress(scan.progress, scan.bidx, 12, 2)
        sItem = scan.sItem
        sItemF = cute.recast_tensor(sItem, cutlass.Float32)
        # Head weights as packed fp16 pairs (heads h, h + 1), in registers for the item.
        sIW2 = cute.recast_tensor(scan.sIW, cutlass.Int32)
        rW = cute.make_rmem_tensor(self.index_heads // 2, cutlass.Int32)
        islot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.scan_item_slots
        )
        if cutlass.const_expr(self.row_clusters):
            # Zero this CTA's sample histograms and count before any step is scored.
            wid0 = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
            t0 = wid0 * 32 + lane
            for i in cutlass.range(t0, 2 * 256 + 4, self.scan_groups * 128, unroll=1):
                st_shared_i32(scan.rc_base + i * 4, cutlass.Int32(0))
            cute.arch.barrier(
                barrier_id=self.gate_barrier_id, number_of_threads=self.scan_groups * 128
            )
        elif cutlass.const_expr(self.dist_gates):
            self._zero_low_hists(scan, group)
        steps = cutlass.Int32(0)
        # Main items' steps (their keep masks' ring; sample-first sample steps have none).
        msteps = cutlass.Int32(0)
        done = cutlass.Int32(0)
        # With in-kernel gates: this warp's scored steps of the row it is on, counted in the
        # row's state once the warp moves to another row or past its main items (one release
        # per row portion instead of one per item).
        prow = cutlass.Int32(-1)
        pend = cutlass.Int32(0)
        # smem_sample_hist: the CTA's steps before the row portion it is on, and whether that
        # portion's samples go to the shared-memory histograms.
        pstart = cutlass.Int32(0)
        psm = cutlass.Int32(0)
        while done == 0:
            cute.arch.mbarrier_wait(scan.w_full + islot.index, islot.phase)
            kind = sItem[(5, islot.index)]
            if cutlass.const_expr(self.sample_stride > 0):
                if kind != self.ITEM_MAIN and prow >= 0:
                    if cutlass.const_expr(not self.row_clusters):
                        # Past the main items: this warp's arrivals on the peer's barriers
                        # are ordered before its relaxed arrival at the cluster barrier
                        # after the scan.
                        fence_acq_rel_cluster()
                    if first and group == 0:
                        self._stamp_phase(scan, 2280)
                    if first and group == 1:
                        self._stamp_phase(scan, 2620)
                    if first and group == 2:
                        self._stamp_phase(scan, 2640)
                if kind != self.ITEM_MAIN or sItem[(0, islot.index)] != prow:
                    if cutlass.const_expr(self.smem_sample_hist):
                        nsm = cutlass.Int32(0)
                        if kind == self.ITEM_MAIN:
                            if sItem[(3, islot.index)] >= self.smem_hist_from:
                                nsm = cutlass.Int32(1)
                        if prow >= 0:
                            self._flush_smem_sample_hists(
                                scan, prow, group, pstart, steps - pstart, psm,
                                nsm == 0 or ((sItem[(0, islot.index)] ^ prow) & 1) == 0,
                            )  # fmt: skip
                        pstart = steps
                        psm = nsm
                    self._count_scored(scan, prow, pend)
                    prow = cutlass.Int32(-1)
                    if kind == self.ITEM_MAIN:
                        prow = sItem[(0, islot.index)]
                    pend = cutlass.Int32(0)
            if kind == self.ITEM_CLOSE:
                done = cutlass.Int32(1)
                if first and group == 0:
                    self._stamp_v3(scan, 9)
            else:
                if kind == self.ITEM_GATE:
                    if cutlass.const_expr(self.row_clusters):
                        self._rc_gate_list(scan, sItem[(0, islot.index)], group)
                    elif cutlass.const_expr(self.sample_first_pages > 0):
                        if sItem[(0, islot.index)] >= 0:
                            qrow = sItem[(0, islot.index)]
                            gate_key = self._scan_gate(scan, qrow, group)
                            if cutlass.const_expr(self.pair_rows):
                                gate_key1 = self._scan_gate(scan, qrow + 1, group)
                                if cutlass.const_expr(not self.sf_rescan):
                                    self._sf_list(scan, qrow, group, gate_key, gate_key1)
                            elif cutlass.const_expr(not self.sf_rescan):
                                self._sf_list(scan, qrow, group, gate_key)
                            if first and group == 0:
                                self._stamp_v3(scan, 5)
                    elif cutlass.const_expr(self.sample_stride > 0 and not self.list_gates):
                        if first and group == 0:
                            self._stamp_phase(scan, 2600)
                        if sItem[(0, islot.index)] >= 0:
                            self._scan_gate(scan, sItem[(0, islot.index)], group)
                elif kind == self.ITEM_LOW:
                    if cutlass.const_expr(self.dist_gates):
                        self._scan_low_pass(
                            scan,
                            sItem[(0, islot.index)],
                            sItem[(1, islot.index)],
                            sItem[(2, islot.index)],
                            group,
                        )
                elif kind == self.ITEM_LIST:
                    if cutlass.const_expr(self.sample_stride > 0):
                        if first and group == 0:
                            self._stamp_phase(scan, 2580)
                        if first and group == 2:
                            self._stamp_phase(scan, 2660)
                        self._scan_list_slice(
                            scan,
                            sItem[(0, islot.index)],
                            sItem[(1, islot.index)],
                            sItem[(2, islot.index)],
                            group,
                        )
                else:
                    row = sItem[(0, islot.index)]
                    begin = sItem[(1, islot.index)]
                    count = sItem[(2, islot.index)]
                    length = sItem[(3, islot.index)]
                    gate = sItemF[(4, islot.index)]
                    ag_gates = None
                    ag_gates2 = None
                    ag_gate2 = None
                    if cutlass.const_expr(self.analytic_gate_use):
                        # The analytic gates and second gates, published in the prologue (the
                        # scan row's query rows').
                        if cutlass.const_expr(self.scan_qn == 1):
                            gate, ag_gate2 = self._ag_gate(scan, row)
                        else:
                            ag_gates, ag_gates2 = self._ag_gates(scan, row * self.scan_qn)
                        if steps == 0:
                            if cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 == 0:
                                self._stamp_phase(scan, self.GATE_USE_STAMP + 20 * group)
                    if cutlass.const_expr(self.scan_qn == 1):
                        for i in cutlass.range_constexpr(self.index_heads // 2):
                            rW[i] = sIW2[(i, islot.index)]
                    j0 = (group - steps % self.scan_groups + self.scan_groups) % self.scan_groups
                    if cutlass.const_expr(self.sample_first_pages > 0):
                        sample = cutlass.Int32(kind == self.ITEM_SAMPLE)
                        sf_row = sItem[(6, islot.index)]
                        if sample == 0:
                            if cutlass.const_expr(self.scan_qn == 1):
                                # The row's published gate (selected after its sample phase;
                                # -inf for a row that keeps every key). Several query rows'
                                # gates come with the item.
                                gate = self._sf_gate(scan.states_base, row, sf_row)
                            if first and group == 0:
                                self._stamp_v3(scan, 6)
                        for j in cutlass.range(j0, count, self.scan_groups, unroll=1):
                            if cutlass.const_expr(self.scan_qn > 1):
                                self._scan_tile_rows(
                                    scan, self._item_step(begin, count, j), steps + j, row, length,
                                    islot.index,
                                    msteps + j, sample, sf_row,
                                )  # fmt: skip
                            else:
                                self._scan_tile_sf(
                                    scan, begin + j, steps + j, msteps + j, row, length, gate,
                                    rW, sample, sf_row,
                                )  # fmt: skip
                            if first:
                                self._progress(scan.progress, scan.bidx, 2 + group, steps + j + 1)
                        if sample != 0:
                            # Counted at once: a main item that waits for this row's gate may
                            # be the next one in another pair.
                            self._count_scored(
                                scan, row, (count - j0 + self.scan_groups - 1) // self.scan_groups
                            )
                            if first and group == 0:
                                self._stamp_v3(scan, 4)
                        else:
                            msteps = msteps + count
                            if first and group == 0:
                                self._stamp_v3(scan, 7)
                    elif cutlass.const_expr(self.gate_counts):
                        self._scan_item_counted(
                            scan, j0, begin, count, steps, row, length, gate, rW, islot.index,
                            first, group, ag_gate2, ag_gates, ag_gates2,
                        )  # fmt: skip
                    else:
                        for j in cutlass.range(j0, count, self.scan_groups, unroll=1):
                            self._scan_tile(
                                scan,
                                self._item_step(begin, count, j),
                                steps + j,
                                row,
                                length,
                                gate,
                                rW,
                                islot.index,
                                ag_gates=ag_gates,
                            )
                            if first:
                                self._progress(scan.progress, scan.bidx, 2 + group, steps + j + 1)
                    if cutlass.const_expr(self.sample_stride > 0):
                        pend = pend + (count - j0 + self.scan_groups - 1) // self.scan_groups
                    steps = steps + count
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(scan.w_empty + islot.index)
                islot.advance()
                if first and group == 0:
                    self._progress(scan.progress, scan.bidx, 11, islot.count)
        if first:
            self._progress(scan.progress, scan.bidx, 12, 3)

    @cute.jit
    def _scan_item_counted(
        self, scan, j0, begin, count, steps, row, length, gate, rW, wslot, first, group,
        gate2=None, ag_gates=None, ag_gates2=None,
    ):  # fmt: skip
        """``gate_counts``: this scoring warp's steps ``j0, j0 + scan_groups, ...`` of a main item
        (:meth:`_scan_tile`), then its keys at or above each query row's gate and second gate
        added to the row's states words GE_GATE_WORD and GE_GATE2_WORD (one add per query row
        and count; read after the launch). ``gate2`` (else the item's), ``ag_gates`` /
        ``ag_gates2``: the analytic gates (``analytic_gate_use``)."""
        if cutlass.const_expr(gate2 is None):
            sItemF = cute.recast_tensor(scan.sItem, cutlass.Float32)
            gate2 = sItemF[(self.gate2_word, wslot)]
        # Query row q's counts (_ge_counts), summed over the item's steps.
        c0 = cutlass.Int32(0)
        c1 = cutlass.Int32(0)
        c2 = cutlass.Int32(0)
        c3 = cutlass.Int32(0)
        for j in cutlass.range(j0, count, self.scan_groups, unroll=1):
            cnt = self._scan_tile(
                scan, self._item_step(begin, count, j), steps + j, row, length, gate, rW, wslot,
                gate2, ag_gates, ag_gates2,
            )  # fmt: skip
            c0 = c0 + cnt[0]
            if cutlass.const_expr(self.scan_qn > 1):
                c1 = c1 + cnt[1]
            if cutlass.const_expr(self.scan_qn > 2):
                c2 = c2 + cnt[2]
            if cutlass.const_expr(self.scan_qn > 3):
                c3 = c3 + cnt[3]
            if first:
                self._progress(scan.progress, scan.bidx, 2 + group, steps + j + 1)
        lane = cute.arch.lane_idx()
        c = c0
        if lane == 1:
            c = c1
        if lane == 2:
            c = c2
        if lane == 3:
            c = c3
        if lane < self.scan_qn:
            state = self._state_addr(scan.states_base, row * self.scan_qn + lane)
            if (c & 0xFFFF) != 0:
                red_add_global(state + self.GE_GATE_WORD * 4, c & 0xFFFF)
            if (c >> 16) != 0:
                red_add_global(state + self.GE_GATE2_WORD * 4, c >> 16)

    @cute.jit
    def _count_scored(self, scan: SimpleNamespace, row: cutlass.Int32, n: cutlass.Int32):
        """Count ``n`` scored steps of this warp in scan row ``row``'s query rows' states
        ``states[., 2]`` (release: the warp's score stores and histogram adds come before it)."""
        cute.arch.sync_warp()
        lane = cute.arch.lane_idx()
        if lane < self.scan_qn and n > 0:
            red_add_release_global(
                self._state_addr(scan.states_base, row * self.scan_qn + lane) + 8, n
            )
            self._row_event(scan.progress, row * self.scan_qn + lane, 0)

    @cute.jit
    def _flush_smem_sample_hists(
        self, scan: SimpleNamespace, row, group: cutlass.Int32, start, n, use, fence
    ):
        """``smem_sample_hist``, by every scoring warp once this CTA is past its ``n`` steps
        of scan row ``row`` (the CTA's steps ``start, start + 1, ...``) if their samples went to
        the shared-memory histograms (``use``), before the warps count their steps scored: the
        scoring groups that scored any of them (each group scores the steps ``group`` mod
        ``scan_groups``, so every warp that adds also counts) add each nonzero bin of the row's
        histogram set to the query rows' states histograms (``states[., 32:288]``) and zero it.
        The barrier before orders every warp's shared adds before the reads; each warp's release
        count then follows its own global adds. The next row adds into the other set;
        ``fence`` (a side item, a row of the same parity or one without shared-memory adds
        next): a second barrier orders the zeros before any later writes."""
        nthr = self.scan_groups * 128
        if use != 0:
            wl = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 * 32
            wl = wl + cute.arch.lane_idx()
            rel = (group - start % self.scan_groups + self.scan_groups) % self.scan_groups
            nf = cutlass.min(n, cutlass.Int32(self.scan_groups))
            hist = scan.sample_hist + (row & 1) * (self.scan_qn * 1024)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            if rel < nf:
                for i in cutlass.range(rel * 128 + wl, self.scan_qn * 256, nf * 128, unroll=1):
                    v = ld_shared_i32(hist + i * 4)
                    if v != 0:
                        red_add_global(
                            self._state_addr(scan.states_base, row * self.scan_qn + i // 256)
                            + 128
                            + cutlass.Int64(i % 256) * 4,
                            v,
                        )
                        st_shared_i32(hist + i * 4, cutlass.Int32(0))
            if fence:
                cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _global_sample_add(self, scan: SimpleNamespace, qrow, bits, sample):
        """``smem_sample_hist`` for a row below ``SMEM_SAMPLE_HIST_FROM_SAMPLES`` samples: this
        lane's sample key (fp16 ``bits``, if ``sample``) into query row ``qrow``'s states
        histogram, one global add per lane (``sample_lane_adds``) or per distinct bin of the warp
        (called by the whole warp), as without shared-memory histograms."""
        if cutlass.const_expr(self.sample_lane_adds):
            if sample:
                self._count_sample(self._state_addr(scan.states_base, qrow), bits)
        else:
            b = cutlass.Int32(-1)
            if sample:
                b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
            self._warp_count_global(self._state_addr(scan.states_base, qrow) + 128, b)

    @cute.jit
    def _smem_sample_add(self, scan: SimpleNamespace, q: int, row, bits, sample):
        """``smem_sample_hist``: this lane's sample key (fp16 ``bits``, if ``sample``) into
        query row ``q``'s histogram of this CTA (scan row ``row``'s set), one shared add per lane
        (``sample_lane_adds``) or per distinct bin of the warp (called by the whole warp)."""
        hist = scan.sample_hist + ((row & 1) * self.scan_qn + q) * 1024
        if cutlass.const_expr(self.sample_lane_adds):
            if sample:
                b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
                red_add_shared(hist + b * 4, cutlass.Int32(1))
        else:
            b = cutlass.Int32(-1)
            if sample:
                b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
            self._warp_count_shared(hist, b)

    @cute.jit
    def _scan_tile(
        self,
        scan: SimpleNamespace,
        step: cutlass.Int32,
        s: cutlass.Int32,
        row: cutlass.Int32,
        length: cutlass.Int32,
        gate: cutlass.Float32,
        rW: cute.Tensor,
        wslot: cutlass.Int32,
        gate2=None,
        ag_gates=None,
        ag_gates2=None,
    ):
        """Scores of this warp's 32 keys of the scan row's pair step ``step`` (this CTA's
        ``s``-th step): the keep mask against the gate goes to the list warps, or with in-kernel
        gates the fp16 scores go to the row's score buffer (with several query rows per scan
        row: each query row's scores, :meth:`_scan_tile_rows`, with the head weights of item
        slot ``wslot``; ``ag_gates`` / ``ag_gates2``: the query rows' analytic gates and second
        gates instead of the item's). With ``gate_counts`` returns each query row's
        :meth:`_ge_counts` (``gate2``: the second gate of a scan row with one query row)."""
        cnt = None
        if cutlass.const_expr(self.scan_qn > 1):
            cnt = self._scan_tile_rows(
                scan, step, s, row, length, wslot, ag_gates=ag_gates, ag_gates2=ag_gates2
            )
        else:
            cnt = [self._scan_tile_one(scan, step, s, row, length, gate, rW, wslot, gate2)]
        return cnt

    @cute.jit
    def _scan_tile_one(
        self,
        scan: SimpleNamespace,
        step: cutlass.Int32,
        s: cutlass.Int32,
        row: cutlass.Int32,
        length: cutlass.Int32,
        gate: cutlass.Float32,
        rW: cute.Tensor,
        wslot: cutlass.Int32,
        gate2=None,
    ):
        """``_scan_tile`` of a scan row with one query row (``refresh``: its bin scale in word 7 of
        item slot ``wslot``)."""
        cnt = None
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        stamp = lane == 0 and warp == 0
        if cutlass.const_expr(self.scan_queue):
            # The queue's writer is at most ``Q_AHEAD`` steps behind: when it waits for room the
            # scoring stops here, before it takes the step's accumulator, and with it the scan.
            # (Every lane polls: a lane-wise branch here would have the warp re-synchronized
            # before the step's first collective instruction.)
            while s - ld_shared_i32(scan.q_base + self.Q_CTL + 4) >= self.Q_AHEAD:
                nanosleep(cutlass.Int32(32))
        if cutlass.const_expr(self.refresh):
            # The row's floor, in flight while the step's accumulator is waited for.
            floor = self._refresh_floor_of(scan, row)
        acc_i = s % self.scan_acc_stages
        self._acc_turn_wait(scan, s, acc_i)
        cute.arch.mbarrier_wait(scan.acc_full + acc_i, (s // self.scan_acc_stages) % 2)
        if stamp:
            self._stamp(scan, s, 3 + 2 * scan.cta)
        # TMEM load of this thread's key (one TMEM lane per key, all heads). The views are built
        # here from the TMEM pointer: tensors passed in keep only dynamic layouts.
        tiled_mma = scan.tiled_mma
        acc_shape = tiled_mma.partition_shape_C(self.scan_mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.scan_acc_stages))
        tCtAcc = cute.make_tensor(scan.tmem16 + self.scan_acc_offset * 2, acc_fake.layout)
        epi_sub_mn = (self.scan_tile, self.index_heads)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.scan_tile, self.index_heads, self.index_dim),
            utils.LayoutEnum.ROW_MAJOR,
            Float16,
            Float16,
            epi_sub_mn,
            True,
        )
        tAcc = tCtAcc[(None, None, None, acc_i)][((None, None), 0, 0)]
        tAcc_epi = cute.flat_divide(tAcc, epi_sub_mn)
        tc = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
        tr = tc.get_slice(scan.local_tidx)
        tTR = tr.partition_S(tAcc_epi)
        tTR_cC = tr.partition_D(cute.make_identity_tensor(epi_sub_mn))
        tTR_rAcc = cute.make_fragment_like(tTR_cC, Float16)
        cute.copy(tc, tTR[(None, None, None, 0, 0)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        # The accumulator is in registers: free the stage for the next pair MMA (one arrival
        # per scoring warp of either CTA, on the leader's barrier).
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.acc_empty + acc_i, scan.leader)
            self._acc_turn_done(scan, acc_i)
        if stamp and scan.cta == 0:
            self._stamp(scan, s, 4)
        key = tTR_cC[0][0]
        # The step's key scales (scale ring, one stage per pair step).
        sc = s % self.scan_sc_stages
        cute.arch.mbarrier_wait(scan.sc_full + sc, (s // self.scan_sc_stages) % 2)
        scale = scan.sIS[(key, sc)]
        acc_vec = tTR_rAcc.load()
        zero = pack_f16x2(Float16(0.0), Float16(0.0))
        ps0 = zero
        ps1 = zero
        for h in cutlass.range_constexpr(0, self.index_heads, 4):
            pa01 = max_f16x2(pack_f16x2(acc_vec[h], acc_vec[h + 1]), zero)
            pa23 = max_f16x2(pack_f16x2(acc_vec[h + 2], acc_vec[h + 3]), zero)
            ps0 = fma_f16x2(pa01, rW[h // 2], ps0)
            ps1 = fma_f16x2(pa23, rW[h // 2 + 1], ps1)
        lo, hi = unpack_f16x2(add_f16x2(ps0, ps1))
        score16 = (lo + hi) * Float16(scale)
        # This warp's scales of the step are read.
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.sc_empty + sc)
        pos = (2 * step + scan.cta) * self.scan_tile + key
        if cutlass.const_expr(self.row_clusters):
            bits = pack_f16x2(score16, Float16(0.0))
            li = (step - scan.off0) * self.scan_tile + key
            if pos < length and li < self.rc_max_keys:
                st_shared_u16(scan.rc_base + self.RC_SCORES + li * 2, bits)
            if cutlass.const_expr(self.rc_global_scores):
                if pos < length:
                    st_global_u16_keep(
                        scan.scores_base + (cutlass.Int64(row) * scan.scores_stride + pos) * 2,
                        bits,
                    )
            if cutlass.const_expr(self.sample_block == 1):
                b = cutlass.Int32(-1)
                if pos < length and self._single_sample(pos):
                    b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
            else:
                off = pos - self.sample_first
                b = cutlass.Int32(-1)
                if pos < length and off >= 0 and off % self.sample_period < self.sample_block:
                    b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
            self._warp_count_shared(scan.rc_base + self.RC_HI, b)
        elif cutlass.const_expr(self.sample_stride > 0):
            bits = pack_f16x2(score16, Float16(0.0))
            if pos < length:
                # Kept in L2 for the gate and list passes (the index K streams past them).
                st_global_u16_keep(
                    scan.scores_base + (cutlass.Int64(row) * scan.scores_stride + pos) * 2, bits
                )
            # A sample key's high key byte goes to the row's histogram (the gate's first radix
            # pass, so the gate needs only one pass over the samples).
            if cutlass.const_expr(self.sample_block == 1):
                sample = pos < length and self._single_sample(pos)
            else:
                off = pos - self.sample_first
                sample = pos < length and off >= 0 and off % self.sample_period < self.sample_block
            if cutlass.const_expr(self.sample_compact):
                # Single keys: the score also goes to sample pos / s of the compact array.
                if sample:
                    st_global_u16_keep(
                        scan.scores_base
                        + (
                            cutlass.Int64(row) * scan.scores_stride
                            + scan.samples_off
                            + pos // self.sample_period
                        )
                        * 2,
                        bits,
                    )
            if cutlass.const_expr(self.smem_sample_hist):
                if length >= self.smem_hist_from:
                    self._smem_sample_add(scan, 0, row, bits, sample)
                else:
                    self._global_sample_add(scan, row, bits, sample)
            elif cutlass.const_expr(self.sample_lane_adds):
                if sample:
                    self._count_sample(self._state_addr(scan.states_base, row), bits)
            else:
                b = cutlass.Int32(-1)
                if sample:
                    b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
                self._warp_count_global(self._state_addr(scan.states_base, row) + 128, b)
        else:
            keep = (pos < length) and (cutlass.Float32(score16) >= gate)
            if cutlass.const_expr(self.gate_counts):
                cnt = self._ge_counts(keep, (pos < length) and (cutlass.Float32(score16) >= gate2))
            if cutlass.const_expr(self.refresh):
                sItemF = cute.recast_tensor(scan.sItem, cutlass.Float32)
                keep = self._refresh_keep(
                    scan, keep, lo, hi, cutlass.Float32(scale), gate, sItemF[(7, wslot)], floor,
                    row,
                )  # fmt: skip
            if cutlass.const_expr(self.sink_keys > 0):
                keep = keep or (pos < length and pos < self.sink_keys)
            word = cute.arch.vote_ballot_sync(keep)
            # Hand the step's keep mask to the list warps (word w = keys 32 w .. 32 w + 31).
            ms = s % self.scan_mask_stages
            cute.arch.mbarrier_wait(scan.mask_empty + ms, ((s // self.scan_mask_stages) % 2) ^ 1)
            # Store through a local view: an element store through ``scan`` inside a branch
            # would make the DSL carry ``scan`` out of the branch.
            sMask = scan.sMask
            mask_full = scan.mask_full
            if lane == 0:
                sMask[(warp, ms)] = word
                cute.arch.mbarrier_arrive(mask_full + ms)
        if stamp and scan.cta == 0:
            self._stamp(scan, s, 7)
        return cnt

    def _q_slot(self, k):
        """The ring slot of the launch's id ``k`` (``k % Q_IDS``: a mask where ``Q_IDS`` is a
        power of two)."""
        return k & (self.Q_IDS - 1) if self.Q_IDS & (self.Q_IDS - 1) == 0 else k % self.Q_IDS



    @cute.jit
    def _ge_counts(self, ge, ge2) -> cutlass.Int32:
        """``gate_counts``: this warp's keys with ``ge`` (low 16 bits) and with ``ge2`` (high 16
        bits)."""
        n = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(ge)))
        n2 = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(ge2)))
        return n + (n2 << 16)


    @cute.jit
    def _scan_tile_rows(
        self,
        scan: SimpleNamespace,
        step: cutlass.Int32,
        s: cutlass.Int32,
        row: cutlass.Int32,
        length: cutlass.Int32,
        wslot: cutlass.Int32,
        ms=None,
        sf_sample=None,
        sf_row=None,
        ag_gates=None,
        ag_gates2=None,
    ):
        """``_scan_tile`` with ``scan_qn`` query rows per scan row: query row ``q``'s scores come
        from accumulator columns ``[heads q, heads (q + 1))``. All rows' accumulators are loaded
        before the stage is freed. Query row ``q`` of a scan row of ``length`` keys (its last
        row's) sees ``length - (scan_qn - 1 - q)`` keys (consecutive MTP tokens of one request).
        With in-kernel gates the scores are stored; with given gates (``given_rows``) each query
        row's keep mask against its gate (item slot word ``8 + q``) goes to the list warps.
        Sample-first (``ms``: the step's index among the main steps; ``sf_sample``: a sample step,
        whose tile is the scan row's sample pages ``ppt (2 step + cta) + [0, ppt)``; ``sf_row``:
        the scan row has a sample phase): a sample step stores each query row's fp16 scores at
        their positions and counts their high bytes; a main step masks the sample pages (keeps
        them against the gates with ``sf_rescan``)."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        stamp = lane == 0 and warp == 0
        acc_i = s % self.scan_acc_stages
        self._acc_turn_wait(scan, s, acc_i)
        cute.arch.mbarrier_wait(scan.acc_full + acc_i, (s // self.scan_acc_stages) % 2)
        if stamp:
            self._stamp(scan, s, 3 + 2 * scan.cta)
        tiled_mma = scan.tiled_mma
        acc_shape = tiled_mma.partition_shape_C(self.scan_mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.scan_acc_stages))
        tCtAcc = cute.make_tensor(scan.tmem16 + self.scan_acc_offset * 2, acc_fake.layout)
        epi_sub_mn = (self.scan_tile, self.index_heads)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.scan_tile, self.index_heads, self.index_dim),
            utils.LayoutEnum.ROW_MAJOR,
            Float16,
            Float16,
            epi_sub_mn,
            True,
        )
        tAcc = tCtAcc[(None, None, None, acc_i)][((None, None), 0, 0)]
        tAcc_epi = cute.flat_divide(tAcc, epi_sub_mn)
        tc = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
        tr = tc.get_slice(scan.local_tidx)
        tTR = tr.partition_S(tAcc_epi)
        tTR_cC = tr.partition_D(cute.make_identity_tensor(epi_sub_mn))
        key = tTR_cC[0][0]
        pos = (2 * step + scan.cta) * self.scan_tile + key
        sf = self.sample_first_pages
        sf_ok = cutlass.Int32(0)
        sample_page = cutlass.Int32(0)
        if cutlass.const_expr(sf > 0):
            ppt = self.idx_pages_per_tile
            if sf_sample != 0:
                # Sample page k of the scan row (row page sf k + sf / 2).
                k = (2 * step + scan.cta) * ppt + key // self.idx_page
                pos = (sf * k + sf // 2) * self.idx_page + key % self.idx_page
                sf_ok = cutlass.Int32(k < self._sf_pages(length))
            else:
                if cutlass.const_expr(not self.sf_rescan):
                    sample_page = cutlass.Int32(
                        sf_row != 0 and (pos // self.idx_page) % sf == sf // 2
                    )
        sIW2 = cute.recast_tensor(scan.sIW, cutlass.Int32)
        zero = pack_f16x2(Float16(0.0), Float16(0.0))
        qrow0 = row * self.scan_qn
        sample = False
        any_sample = False
        policy = None
        score_addr = None
        samples_addr = None
        gates = [None] * self.scan_qn
        words = [None] * self.scan_qn
        floors = [None] * self.scan_qn
        bin_scales = [None] * self.scan_qn
        gates2 = [None] * self.scan_qn
        cnts = [None] * self.scan_qn
        if cutlass.const_expr(self.given_rows):
            sItemF = cute.recast_tensor(scan.sItem, cutlass.Float32)
            for q in cutlass.range_constexpr(self.scan_qn):
                gates[q] = sItemF[(8 + q, wslot)]
                if cutlass.const_expr(ag_gates is not None):
                    gates[q] = ag_gates[q]
                if cutlass.const_expr(self.gate_counts):
                    gates2[q] = sItemF[(self.gate2_word + q, wslot)]
                    if cutlass.const_expr(ag_gates2 is not None):
                        gates2[q] = ag_gates2[q]
                if cutlass.const_expr(self.refresh):
                    floors[q] = self._refresh_floor_of(scan, row * self.scan_qn + q)
                    bin_scales[q] = sItemF[(12 + q, wslot)]
        else:
            if cutlass.const_expr(self.sample_block == 1):
                sample = self._single_sample(pos)
            else:
                off = pos - self.sample_first
                sample = off >= 0 and off % self.sample_period < self.sample_block
            # With 16-key blocks a warp holds a step's sample keys or none (one block per sample
            # period); with single keys every warp holds some.
            any_sample = cute.arch.vote_ballot_sync(sample) != 0
            policy = l2_evict_last_policy()
            score_addr = scan.scores_base + (cutlass.Int64(qrow0) * scan.scores_stride + pos) * 2
            if cutlass.const_expr(self.sample_compact):
                # Sample pos / s of query row 0's compact array (used by sample lanes only).
                samples_addr = (
                    scan.scores_base
                    + (
                        cutlass.Int64(qrow0) * scan.scores_stride
                        + scan.samples_off
                        + pos // self.sample_period
                    )
                    * 2
                )
        sc = s % self.scan_sc_stages
        # Query rows' accumulators are loaded ``nload`` at a time (64 registers); the stage is
        # freed after the last load.
        nload = max(1, min(self.scan_qn, 128 // self.index_heads))
        scale = Float16(0.0)
        score_bits = [None] * self.scan_qn
        for q0 in cutlass.range_constexpr(0, self.scan_qn, nload):
            q1 = min(q0 + nload, self.scan_qn)
            rAcc = []
            for q in cutlass.range_constexpr(q0, q1):
                r = cute.make_fragment_like(tTR_cC, Float16)
                cute.copy(tc, tTR[(None, None, None, 0, q)], r)
                rAcc.append(r)
            if cutlass.const_expr(q0 == 0):
                cute.arch.mbarrier_wait(scan.sc_full + sc, (s // self.scan_sc_stages) % 2)
                scale = Float16(scan.sIS[(key, sc)])
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(q1 == self.scan_qn):
                # Every query row's accumulator is in registers: free the stage for the next
                # pair MMA, and this warp's key scales of the step.
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(scan.acc_empty + acc_i, scan.leader)
                    cute.arch.mbarrier_arrive(scan.sc_empty + sc)
                    self._acc_turn_done(scan, acc_i)
                if stamp and scan.cta == 0:
                    self._stamp(scan, s, 4)
            for q in cutlass.range_constexpr(q0, q1):
                acc_vec = rAcc[q - q0].load()
                ps0 = zero
                ps1 = zero
                for h in cutlass.range_constexpr(0, self.index_heads, 4):
                    pa01 = max_f16x2(pack_f16x2(acc_vec[h], acc_vec[h + 1]), zero)
                    pa23 = max_f16x2(pack_f16x2(acc_vec[h + 2], acc_vec[h + 3]), zero)
                    w = q * (self.index_heads // 2) + h // 2
                    ps0 = fma_f16x2(pa01, sIW2[(w, wslot)], ps0)
                    ps1 = fma_f16x2(pa23, sIW2[(w + 1, wslot)], ps1)
                lo, hi = unpack_f16x2(add_f16x2(ps0, ps1))
                if cutlass.const_expr(self.given_rows):
                    score16 = (lo + hi) * scale
                    if cutlass.const_expr(sf > 0):
                        within = pos < length - (self.scan_qn - 1 - q)
                        if sf_sample != 0:
                            # Query row q's sample score and its high byte.
                            bits = pack_f16x2(score16, Float16(0.0))
                            ok = sf_ok != 0 and within
                            if ok:
                                st_global_u16_keep(
                                    scan.scores_base
                                    + (cutlass.Int64(qrow0 + q) * scan.scores_stride + pos) * 2,
                                    bits,
                                )
                            b = cutlass.Int32(-1)
                            if ok:
                                b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
                            self._warp_count_global(
                                self._state_addr(scan.states_base, qrow0 + q) + 128, b
                            )
                        keep = (
                            within
                            and (cutlass.Float32(score16) >= gates[q])
                            and sample_page == 0
                            and sf_sample == 0
                        )
                        words[q] = cute.arch.vote_ballot_sync(keep)
                    else:
                        keep = (pos < length - (self.scan_qn - 1 - q)) and (
                            cutlass.Float32(score16) >= gates[q]
                        )
                        if cutlass.const_expr(self.gate_counts):
                            cnts[q] = self._ge_counts(
                                keep,
                                (pos < length - (self.scan_qn - 1 - q))
                                and (cutlass.Float32(score16) >= gates2[q]),
                            )
                        if cutlass.const_expr(self.refresh):
                            keep = self._refresh_keep(
                                scan, keep, lo, hi, cutlass.Float32(scale), gates[q],
                                bin_scales[q], floors[q], qrow0 + q,
                            )  # fmt: skip
                        if cutlass.const_expr(self.sink_keys > 0):
                            keep = keep or (
                                pos < length - (self.scan_qn - 1 - q) and pos < self.sink_keys
                            )
                        words[q] = cute.arch.vote_ballot_sync(keep)
                else:
                    score_bits[q] = pack_f16x2((lo + hi) * scale, Float16(0.0))
                    if cutlass.const_expr(nload >= self.scan_qn):
                        self._store_score(
                            scan, score_addr, pos, length, q, qrow0, score_bits[q], sample,
                            any_sample, policy, samples_addr,
                        )  # fmt: skip
        if cutlass.const_expr(self.given_rows):
            # Hand the step's keep masks to the list warps (word w + 4 q: query row q's keys
            # 32 w .. 32 w + 31); sample-first sample steps have none, and the mask ring counts
            # the main steps only.
            hand = True
            mi = s
            if cutlass.const_expr(sf > 0):
                hand = sf_sample == 0
                mi = ms
            if hand:
                mstage = mi % self.scan_mask_stages
                cute.arch.mbarrier_wait(
                    scan.mask_empty + mstage, ((mi // self.scan_mask_stages) % 2) ^ 1
                )
                sMask = scan.sMask
                mask_full = scan.mask_full
                if lane == 0:
                    for q in cutlass.range_constexpr(self.scan_qn):
                        sMask[(warp + 4 * q, mstage)] = cutlass.Int32(words[q])
                    cute.arch.mbarrier_arrive(mask_full + mstage)
        elif cutlass.const_expr(nload < self.scan_qn):
            # Rows loaded in several parts: their stores and histogram adds after the stage is
            # freed, so the stage is held only for the loads and the head sums.
            for q in cutlass.range_constexpr(self.scan_qn):
                self._store_score(
                    scan, score_addr, pos, length, q, qrow0, score_bits[q], sample, any_sample,
                    policy, samples_addr,
                )  # fmt: skip
        if stamp and scan.cta == 0:
            self._stamp(scan, s, 7)
        return cnts

    @cute.jit
    def _store_score(
        self, scan, score_addr, pos, length, q: int, qrow0, bits, sample, any_sample, policy,
        samples_addr=None,
    ):  # fmt: skip
        """Query row ``q``'s score of this lane's key (if within its keys) and its sample
        histogram add (see :meth:`_scan_tile_rows`); with single keys, a sample's score also at
        ``samples_addr`` in the row's compact sample array."""
        keep = pos < length - (self.scan_qn - 1 - q)
        if keep:
            st_global_u16_policy(score_addr + scan.scores_stride * (2 * q), bits, policy)
        if cutlass.const_expr(self.sample_compact):
            if keep and sample:
                st_global_u16_policy(samples_addr + scan.scores_stride * (2 * q), bits, policy)
        if cutlass.const_expr(self.smem_sample_hist):
            if any_sample:
                if length >= self.smem_hist_from:
                    self._smem_sample_add(scan, q, qrow0 // self.scan_qn, bits, keep and sample)
                else:
                    self._global_sample_add(scan, qrow0 + q, bits, keep and sample)
        elif cutlass.const_expr(self.sample_lane_adds):
            if keep and sample:
                self._count_sample(self._state_addr(scan.states_base, qrow0 + q), bits)
        elif any_sample:
            b = cutlass.Int32(-1)
            if keep and sample:
                b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
            self._warp_count_global(self._state_addr(scan.states_base, qrow0 + q) + 128, b)

    @cute.jit
    def _okey(self, h: cutlass.Int32) -> cutlass.Int32:
        """Order-preserving 16-bit key of the fp16 bits ``h`` (as an Int32)."""
        k = h | cutlass.Int32(0x8000)
        if (h & cutlass.Int32(0x8000)) != 0:
            k = h ^ cutlass.Int32(0xFFFF)
        return k

    @cute.jit
    def _count_sample(self, state: cutlass.Int64, bits: cutlass.Int32):
        """Add this lane's sample key (fp16 ``bits``) to its row's histogram at ``state + 128``
        (``sample_lane_adds``: one global add per sample lane)."""
        b = self._okey(bits & cutlass.Int32(0xFFFF)) >> 8
        red_add_global(state + 128 + cutlass.Int64(b) * 4, cutlass.Int32(1))

    @cute.jit
    def _warp_count_global(self, hist_addr: cutlass.Int64, b: cutlass.Int32):
        """Add one to global bin ``b`` (int32 at ``hist_addr + 4 b``) for every lane with
        ``b >= 0``: one global add per distinct bin (warp-aggregated)."""
        peers = match_any_sync(b)
        lead = peers & (cutlass.Int32(0) - peers)
        if b >= 0 and lead == (cutlass.Int32(1) << cute.arch.lane_idx()):
            red_add_global(hist_addr + cutlass.Int64(b) * 4, cutlass.Int32(cute.arch.popc(peers)))

    @cute.jit
    def _warp_count_shared(self, hist_addr: cutlass.Int32, b: cutlass.Int32):
        """``_warp_count_global`` into a shared-memory histogram at ``hist_addr``."""
        peers = match_any_sync(b)
        lead = peers & (cutlass.Int32(0) - peers)
        if b >= 0 and lead == (cutlass.Int32(1) << cute.arch.lane_idx()):
            red_add_shared(hist_addr + b * 4, cutlass.Int32(cute.arch.popc(peers)))






    @cute.jit
    def _hist_select(
        self, scan: SimpleNamespace, wid, nthr: int, need: cutlass.Int32, reduce: bool
    ):
        """The bin holding the ``need``-th highest key once the 256-bin histogram is in
        ``sHist[0:256]`` (``reduce``: first sum every warp's histogram into it): ``(bin, rank
        within it)`` (all scoring warps call it)."""
        lane = cute.arch.lane_idx()
        t = wid * 32 + lane
        nwarps = self.scan_groups * 4
        sHist = scan.sHist
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if cutlass.const_expr(reduce):
            if t < 256:
                tot = cutlass.Int32(0)
                for w in cutlass.range_constexpr(nwarps):
                    tot = tot + sHist[w * 256 + t]
                sHist[t] = tot
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        # Warp 0, lane l summing bins 255 - 8 l - [0, 8) (the highest first).
        if t < 32:
            c8 = cutlass.Int32(0)
            for q in cutlass.range_constexpr(8):
                c8 = c8 + sHist[255 - 8 * t - q]
            incl = c8
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if t >= (1 << d):
                    incl += up
            excl = incl - c8
            if excl < need and need <= incl:
                found = cutlass.Int32(0)
                for q in cutlass.range_constexpr(8):
                    c = sHist[255 - 8 * t - q]
                    if found == 0:
                        if excl + c >= need:
                            sHist[nwarps * 256] = 255 - 8 * t - q
                            sHist[nwarps * 256 + 1] = need - excl
                            found = cutlass.Int32(1)
                        else:
                            excl = excl + c
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        b = sHist[nwarps * 256]
        r = sHist[nwarps * 256 + 1]
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        return b, r

    @cute.jit
    def _scan_gate(self, scan: SimpleNamespace, row: cutlass.Int32, group: cutlass.Int32):
        """Row ``row``'s gate from its stored fp16 scores, by every scoring warp of the CTA,
        once all of the row's steps are scored: the ``rank``-th highest sample score, by a
        two-pass radix select (high, then low byte of the order-preserving keys) with per-warp
        histograms (the high bytes' histogram is filled during the scan). Publishes the gate's
        fp16 bits in ``states[row, 4]``, then ``states[row, 3]`` = 1 (release)."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        wid = group * 4 + warp
        nwarps = self.scan_groups * 4
        nthr = nwarps * 32
        t = wid * 32 + lane
        sHist = scan.sHist
        hist_base = scan.hist_base
        state = self._state_addr(scan.states_base, row)
        length = scan.mCtxLens[row]
        n_steps = self._n_steps(self._scan_len(scan.mCtxLens, row // self.scan_qn))
        if cutlass.const_expr(self.sample_first_pages > 0):
            # Only the scan row's sample phase is scored before its gate.
            n_steps = self._sf_steps(self._scan_len(scan.mCtxLens, row // self.scan_qn))
        if cutlass.const_expr(self.row_clusters):
            # Every scoring warp of this CTA is past its main items (their score stores and
            # histogram adds are done); one thread tells every CTA of the cluster (release),
            # then all wait for every CTA's word.
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            if t < 2 * self.rc_pairs:
                cute.arch.mbarrier_arrive(
                    scan.rc_scored,
                    peer_cta_rank_in_cluster=t,
                    scope=nvvm.MemScopeKind.CLUSTER,
                )
            cute.arch.mbarrier_wait(scan.rc_scored, 0)
            fence_acq_rel_cluster()
        else:
            # Every scoring warp of either CTA counts its scored steps of the row's scan row.
            if lane == 0:
                while ld_acquire_gpu(state + 8) < 8 * n_steps:
                    nanosleep(cutlass.Int32(64))
            cute.arch.sync_warp()
            if t == 0:
                self._stamp_phase(scan, 2240)
                self._row_event(scan.progress, row, 1)
        sbase = scan.scores_base + cutlass.Int64(row) * scan.scores_stride * 2
        if cutlass.const_expr(self.sample_compact):
            sbase = sbase + scan.samples_off * 2
        n = self._n_samples(length)
        need = self._gate_rank(length)
        gate_key = cutlass.Int32(0)
        if need > 0:
            # The low byte takes one pass over the samples (lane l: samples 8 (l % 2) + [0, 8) of
            # sample block 16 g + l / 2 of group g, groups g = wid + nwarps i). A rolled loop
            # that loads two groups ahead while counting one (this code runs cold once per
            # launch, see :meth:`_scan_list_pass`); the first groups load with the high byte's
            # histogram (filled during the scan).
            # Groups of 256 samples (_sample_group: 16-sample pieces of longer blocks, or 8
            # compact samples per lane).
            n_groups = (n + 255) // 256
            s0, addr = self._sample_group(sbase, n, wid)
            w0, w1, w2, w3 = ldg_cg_v4(addr)
            s1, addr = self._sample_group(sbase, n, wid + nwarps)
            v0, v1, v2, v3 = ldg_cg_v4(addr)
            if t < 256:
                sHist[t] = ldg_cg(state + 128 + 4 * t)
            if t == 0:
                # Thread 0's histogram bin landed (it and its peers' loads went out together).
                if sHist[0] >= 0:
                    self._stamp_phase(scan, 2940)
            hi, need = self._hist_select(scan, wid, nthr, need, False)
            if t == 0:
                self._stamp_phase(scan, 2260)
                self._row_event(scan.progress, row, 6)
            for q in cutlass.range_constexpr(8):
                sHist[wid * 256 + 32 * q + lane] = cutlass.Int32(0)
            cute.arch.sync_warp()
            for g0 in cutlass.range(wid, n_groups, nwarps, unroll=1):
                # Two groups ahead in flight; past the last group the loads read the row's
                # last sample block (unused).
                s2, addr = self._sample_group(sbase, n, g0 + 2 * nwarps)
                x0, x1, x2, x3 = ldg_cg_v4(addr)
                self._count_low_bytes(hist_base, wid, [w0, w1, w2, w3], s0, n, hi)
                w0, w1, w2, w3 = v0, v1, v2, v3
                v0, v1, v2, v3 = x0, x1, x2, x3
                s0 = s1
                s1 = s2
            if t == 0:
                self._stamp_phase(scan, 2880)
            lo, _ = self._hist_select(scan, wid, nthr, need, True)
            if t == 0:
                self._stamp_phase(scan, 2920)
            gate_key = hi * 256 + lo
            h = gate_key ^ cutlass.Int32(0xFFFF)
            if (gate_key & cutlass.Int32(0x8000)) != 0:
                h = gate_key ^ cutlass.Int32(0x8000)
            if cutlass.const_expr(self.row_clusters):
                # The CTA's list pass reads it here (after the scoring warps' barrier there).
                if t == 0:
                    self._stamp_cta(scan, 1260)
                    sHist[nwarps * 256 + 2] = h
                    # Published as without row clusters (nothing waits on it).
                    st_global_i32(state + 16, h)
                    st_global_i32(state + 12, cutlass.Int32(1))
            else:
                if t == 0:
                    self._stamp_cta(scan, 1260)
                    st_global_i32(state + 16, h)
                    # The gate and its flag in one word: the list passes need nothing else
                    # from this CTA, so no release / acquire.
                    st_relaxed_gpu(state + 12, cutlass.Int32(0x10000) | (h & cutlass.Int32(0xFFFF)))
                    self._row_event(scan.progress, row, 2)
        if cutlass.const_expr(self.sample_first_pages > 0):
            if need == 0:
                # A query row of a sample-first scan row that keeps every key: gate -inf (fp16
                # 0xFC00; order-preserving key 0x03FF, at or below every score).
                gate_key = cutlass.Int32(0x03FF)
                if t == 0:
                    st_global_i32(state + 16, cutlass.Int32(0xFC00))
                    st_relaxed_gpu(state + 12, cutlass.Int32(0x1FC00))
        return gate_key


    @cute.jit
    def _warp_select(self, c: list, need: cutlass.Int32, with_count: bool = False):
        """One warp: the bin holding the ``need``-th highest key of a 256-bin histogram whose
        bins ``255 - 8 l - q`` are lane ``l``'s ``c[q]`` (``q < 8``), and the rank left in it:
        ``(bin, rank)`` (``with_count``: and the bin's count), the same in every lane (``need`` at
        most the histogram's total)."""
        lane = cute.arch.lane_idx()
        c8 = cutlass.Int32(0)
        for q in cutlass.range_constexpr(8):
            c8 = c8 + c[q]
        incl = c8
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        excl = incl - c8
        hit = cute.arch.vote_ballot_sync(excl < need and need <= incl)
        src = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
        b = cutlass.Int32(0)
        r = cutlass.Int32(0)
        nb = cutlass.Int32(0)
        found = cutlass.Int32(0)
        for q in cutlass.range_constexpr(8):
            if found == 0:
                if excl + c[q] >= need:
                    b = 255 - 8 * lane - q
                    r = need - excl
                    nb = c[q]
                    found = cutlass.Int32(1)
                else:
                    excl = excl + c[q]
        if cutlass.const_expr(with_count):
            return (
                cute.arch.shuffle_sync(b, src),
                cute.arch.shuffle_sync(r, src),
                cute.arch.shuffle_sync(nb, src),
            )
        return cute.arch.shuffle_sync(b, src), cute.arch.shuffle_sync(r, src)

    @cute.jit
    def _gate_item(self, scan, k, total, gs, gn, qg, ng):
        """Sample group item ``k`` of a list item's gates (``min(k, total - 1)``; items of slot ``g`` are lane
        ``g``'s ``[gs, gs + gn)``): ``(slot, first sample, samples, address)`` of this lane's 8
        samples (see :meth:`_sample_group`)."""
        kk = cutlass.min(k, total - 1)
        hit = cute.arch.vote_ballot_sync(gn > 0 and gs <= kk and kk < gs + gn)
        g = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
        grp = kk - cute.arch.shuffle_sync(gs, g)
        q = cute.arch.shuffle_sync(qg, g)
        n = cute.arch.shuffle_sync(ng, g)
        sbase = scan.scores_base + cutlass.Int64(q) * scan.scores_stride * 2
        if cutlass.const_expr(self.sample_compact):
            sbase = sbase + scan.samples_off * 2
        s0, addr = self._sample_group(sbase, n, grp)
        return g, s0, n, addr

    # List items' gates (in-kernel gates, all-pairs scan): up to this many query rows per item,
    # each with a 256-bin low-byte histogram, then per slot its high byte, the rank left in it
    # and its fp16 bits (int32 words), at the end of the K latent ring.
    LIST_GATE_SLOTS = 16
    SG_HI, SG_NEED, SG_GATE = 0, 16, 32

    def _list_gate_bytes(self) -> int:
        return self.LIST_GATE_SLOTS * (1024 + 12)

    @cute.jit
    def _list_gates(self, scan: SimpleNamespace, wid, m, r, length, scan_length, nw: int):
        """A list item's gates, selected by every scoring warp of this CTA (each CTA that lists a
        row selects its gate itself, as soon as the row is scored): slot ``g < m nw`` is query
        row ``r + g % nw`` of row portion ``g / nw`` (lane ``p``'s ``r``, its last query row's
        keys ``length`` and its scan row's ``scan_length``). (1) Every slot with a
        gate waits until all its scan row's steps are scored (8 counts per pair step); (2) the
        high byte from the histogram the scan filled, one warp per slot; (3) the low byte from
        one pass over the slot's samples, their groups spread over all warps; (4) one warp per
        slot selects it and publishes it (``states[row, 3:5]``, as the checker reads it).
        Returns lane ``p``'s gates (fp16 bits) of its portion's ``nw`` query rows, ``0xFC00``
        (-inf: every key kept) for a row without one."""
        lane = cute.arch.lane_idx()
        nwarps = self.scan_groups * 4
        nthr = nwarps * 32
        gbase = scan.stash_base + self.list_gate_off
        loh = gbase
        sg = gbase + self.LIST_GATE_SLOTS * 1024
        n_slots = m * nw
        qg = cute.arch.shuffle_sync(r, lane // nw) + lane % nw
        # A portion's first row sees one key fewer than its second.
        ln_g = cute.arch.shuffle_sync(length, lane // nw) - (nw - 1 - lane % nw)
        st_g = self._n_steps(cute.arch.shuffle_sync(scan_length, lane // nw))
        rank_g = cutlass.Int32(0)
        ns_g = cutlass.Int32(0)
        if lane < n_slots:
            rank_g = self._gate_rank(ln_g)
            ns_g = self._n_samples(ln_g)
        gn = cutlass.Int32(0)
        if rank_g > 0:
            # Groups of 256 samples (:meth:`_sample_group`).
            gn = (ns_g + 255) // 256
        incl = gn
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        gs = incl - gn
        g_total = cute.arch.shuffle_sync(incl, 31)
        # Zero the slots' low-byte histograms (counted into after the barrier below).
        for i in cutlass.range(wid * 32 + lane, n_slots * 256, nthr, unroll=1):
            st_shared_i32(loh + i * 4, cutlass.Int32(0))
        # (1) Every warp waits for all slots (its loads below need them scored).
        if rank_g > 0:
            state = self._state_addr(scan.states_base, qg)
            while ld_acquire_gpu(state + 8) < 8 * st_g:
                nanosleep(cutlass.Int32(64))
        cute.arch.sync_warp()
        if g_total > 0:
            if wid == 0:
                self._stamp_phase(scan, 2240)
                if rank_g > 0:
                    self._row_event(scan.progress, qg, 1)
            # (2) This warp's first two sample groups in flight, then the high bytes of its slots.
            ga, sa, na, addr = self._gate_item(scan, wid, g_total, gs, gn, qg, ns_g)
            wa0, wa1, wa2, wa3 = ldg_cg_v4(addr)
            gb, sb, nb, addr = self._gate_item(scan, wid + nwarps, g_total, gs, gn, qg, ns_g)
            wb0, wb1, wb2, wb3 = ldg_cg_v4(addr)
            for g in cutlass.range(wid, n_slots, nwarps, unroll=1):
                rk = cute.arch.shuffle_sync(rank_g, g)
                if rk > 0:
                    hist = self._state_addr(scan.states_base, cute.arch.shuffle_sync(qg, g)) + 128
                    lo4 = ldg_cg_v4(hist + 4 * (248 - 8 * lane))
                    hi4 = ldg_cg_v4(hist + 4 * (252 - 8 * lane))
                    c = [hi4[3], hi4[2], hi4[1], hi4[0], lo4[3], lo4[2], lo4[1], lo4[0]]
                    hb, need = self._warp_select(c, rk)
                    if lane == 0:
                        st_shared_i32(sg + (self.SG_HI + g) * 4, hb)
                        st_shared_i32(sg + (self.SG_NEED + g) * 4, need)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            if wid == 0:
                self._stamp_phase(scan, 2260)
            # (3) The low bytes of the samples in their slot's high byte, two groups ahead.
            for it in cutlass.range(wid, g_total, nwarps, unroll=1):
                gc, sc, nc, addr = self._gate_item(scan, it + 2 * nwarps, g_total, gs, gn, qg, ns_g)
                wc0, wc1, wc2, wc3 = ldg_cg_v4(addr)
                hb = ld_shared_i32(sg + (self.SG_HI + ga) * 4)
                wa = [wa0, wa1, wa2, wa3]
                for e in cutlass.range_constexpr(8):
                    key = self._okey((wa[e // 2] >> (16 * (e % 2))) & cutlass.Int32(0xFFFF))
                    if sa + e < na and (key >> 8) == hb:
                        red_add_shared(loh + (ga * 256 + (key & cutlass.Int32(255))) * 4, 1)
                ga, sa, na = gb, sb, nb
                wa0, wa1, wa2, wa3 = wb0, wb1, wb2, wb3
                gb, sb, nb = gc, sc, nc
                wb0, wb1, wb2, wb3 = wc0, wc1, wc2, wc3
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            # (4) One warp per slot: its gate.
            for g in cutlass.range(wid, n_slots, nwarps, unroll=1):
                if cute.arch.shuffle_sync(rank_g, g) > 0:
                    cl = [ld_shared_i32(loh + (g * 256 + 255 - 8 * lane - q) * 4) for q in range(8)]
                    lb, _ = self._warp_select(cl, ld_shared_i32(sg + (self.SG_NEED + g) * 4))
                    gate_key = ld_shared_i32(sg + (self.SG_HI + g) * 4) * 256 + lb
                    h = gate_key ^ cutlass.Int32(0xFFFF)
                    if (gate_key & cutlass.Int32(0x8000)) != 0:
                        h = gate_key ^ cutlass.Int32(0x8000)
                    q = cute.arch.shuffle_sync(qg, g)
                    if lane == 0:
                        st_shared_i32(sg + (self.SG_GATE + g) * 4, h)
                        state = self._state_addr(scan.states_base, q)
                        st_global_i32(state + 16, h)
                        st_global_i32(
                            state + 12, cutlass.Int32(0x10000) | (h & cutlass.Int32(0xFFFF))
                        )
                        self._row_event(scan.progress, q, 2)
            cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
            if wid == 0:
                self._stamp_cta(scan, 1260)
        gates = []
        for j in cutlass.range_constexpr(nw):
            g = lane * nw + j
            h = cutlass.Int32(0xFC00)
            if cute.arch.shuffle_sync(rank_g, g % 32) > 0 and g < n_slots:
                h = ld_shared_i32(sg + (self.SG_GATE + g) * 4) & cutlass.Int32(0xFFFF)
            gates.append(h)
        return gates

    @cute.jit
    def _sample_group(self, sbase: cutlass.Int64, n: cutlass.Int32, g: cutlass.Int32):
        """This lane's first sample of sample group ``g`` (samples 8 (l % 2) + [0, 8) of sample
        block 16 g + l / 2, i.e. samples 256 g + 8 l + [0, 8)) and the address of its 8 stored
        scores (``sbase``: the row's scores, or with single keys its compact sample array). Lanes
        past the row's samples read the last block (their samples are masked by
        ``s0 + e < n``)."""
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.sample_compact):
            # Single keys: 8 consecutive slots of the compact array.
            s0 = 256 * g + 8 * lane
            first = cutlass.min(s0, cutlass.Int32(0) + (n - 1) // 8 * 8)
            addr = sbase + cutlass.Int64(first) * 2
        elif cutlass.const_expr(self.sample_block == 16):
            blk = 16 * g + lane // 2
            s0 = blk * self.sample_block + 8 * (lane % 2)
            blk_c = cutlass.min(blk, cutlass.Int32(0) + (n - 1) // self.sample_block)
            addr = (
                sbase
                + cutlass.Int64(self.sample_first + self.sample_period * blk_c) * 2
                + 16 * (lane % 2)
            )
        else:
            # Longer sample blocks (sample-first pages): 16-sample pieces of them.
            piece = 16 * g + lane // 2
            s0 = piece * 16 + 8 * (lane % 2)
            first = 16 * cutlass.min(piece, cutlass.Int32(0) + (n - 1) // 16)
            addr = sbase + cutlass.Int64(self._sample_pos(first)) * 2 + 16 * (lane % 2)
        return s0, addr

    @cute.jit
    def _sample_pos(self, o: cutlass.Int32) -> cutlass.Int32:
        """Row position of sample ``o`` (``SampleSpec.position``)."""
        return (
            self.sample_first
            + (o // self.sample_block) * self.sample_period
            + o % self.sample_block
        )

    @cute.jit
    def _low_byte_match(self, hi):
        """The raw fp16 pattern of high byte ``hi`` of the order-preserving keys in both halves of
        a word, and the low-byte flip: the key maps raw high byte ``hi & 0x7F`` (positive) or
        ``hi ^ 0xFF`` (negative) to ``hi`` and flips the low byte of negative scores."""
        flip = ((hi >> 7) & cutlass.Int32(1) ^ cutlass.Int32(1)) * cutlass.Int32(0xFF)
        raw_hi = (hi ^ flip) & (cutlass.Int32(0x7F) | flip)
        return (raw_hi << 8) | (raw_hi << 24), flip

    @cute.jit
    def _count_low_bytes(self, hist_base, wid, w: list, s0, n, hi):
        """Count the low key bytes of this lane's 8 samples ``w`` (from sample ``s0``) whose high
        byte is ``hi`` in warp ``wid``'s histogram (one shared add per such sample: few samples
        share the gate's high byte, so they seldom collide). The high bytes are compared on the
        raw fp16 bits (the order-preserving key maps raw high byte ``hi & 0x7F`` (positive) or
        ``hi ^ 0xFF`` (negative) to ``hi``, and flips the low byte of negative scores), two
        samples per word."""
        neg = (hi & cutlass.Int32(0x80)) == 0
        raw_hi = hi & cutlass.Int32(0x7F)
        flip = cutlass.Int32(0)
        if neg:
            raw_hi = hi ^ cutlass.Int32(0xFF)
            flip = cutlass.Int32(0xFF)
        pat = (raw_hi << 8) | (raw_hi << 24)
        for i in cutlass.range_constexpr(4):
            x = w[i] ^ pat
            if (x & cutlass.Int32(0xFF00)) == 0 and s0 + 2 * i < n:
                red_add_shared(
                    cutlass.Int32(
                        (hist_base + (wid * 256 + ((w[i] ^ flip) & cutlass.Int32(255)))).toint()
                    ),
                    cutlass.Int32(1),
                )
            if (x & cutlass.Int32(-16777216)) == 0 and s0 + 2 * i + 1 < n:
                red_add_shared(
                    cutlass.Int32(
                        (
                            hist_base + (wid * 256 + (((w[i] >> 16) ^ flip) & cutlass.Int32(255)))
                        ).toint()
                    ),
                    cutlass.Int32(1),
                )

    @cute.jit
    def _hist_when_full(self, hist: cutlass.Int64, total):
        """One warp: the 256-bin global histogram at ``hist`` (lane ``l``: bins ``255 - 8 l -
        [0, 8)``, as :meth:`_warp_select` takes them) once its bins add up to ``total``. Its adds
        only increment, so bins read with that sum are all final; no release / acquire."""
        lane = cute.arch.lane_idx()
        # (Separate scalars: the loop carries them.)
        c0 = cutlass.Int32(0)
        c1 = cutlass.Int32(0)
        c2 = cutlass.Int32(0)
        c3 = cutlass.Int32(0)
        c4 = cutlass.Int32(0)
        c5 = cutlass.Int32(0)
        c6 = cutlass.Int32(0)
        c7 = cutlass.Int32(0)
        tot = cutlass.Int32(-1)
        while tot < total:
            c4, c5, c6, c7 = ldg_cg_v4(hist + 4 * (248 - 8 * lane))
            c0, c1, c2, c3 = ldg_cg_v4(hist + 4 * (252 - 8 * lane))
            tot = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
            for d in cutlass.range_constexpr(5):
                tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1 << d)
            if tot < total:
                nanosleep(cutlass.Int32(64))
        return [c3, c2, c1, c0, c7, c6, c5, c4]

    @cute.jit
    def _low_tile(self, scan: SimpleNamespace, start, m, off_first, i):
        """Local tile ``i`` of an item whose row portions start at local tiles ``start`` (lane p:
        portion p, ``m`` portions): ``(portion, the tile's first key position)``."""
        rp = cutlass.Int32(0)
        for b in cutlass.range_constexpr(5):
            cand = rp + (16 >> b)
            s0 = cute.arch.shuffle_sync(start, cand)
            if cand < m and s0 <= i:
                rp = cand
        off = cutlass.Int32(0)
        if rp == 0:
            off = off_first
        step = off + i - cute.arch.shuffle_sync(start, rp)
        return rp, (2 * step + scan.cta) * self.scan_tile

    @cute.jit
    def _count_low_global(self, low: cutlass.Int64, w: list, pos, length, hi):
        """Add the low key bytes of the 8 scores ``w`` (keys at positions ``pos + [0, 8)``, or with
        single keys compact samples ``pos + [0, 8)``; those below ``length``) whose high byte is
        ``hi`` to the global histogram at ``low`` (raw-bit compares as in
        :meth:`_count_low_bytes`)."""
        pat, flip = self._low_byte_match(hi)
        nv = length - pos
        for i in cutlass.range_constexpr(4):
            x = w[i] ^ pat
            red_inc_global_if(
                low + cutlass.Int64((w[i] ^ flip) & cutlass.Int32(255)) * 4,
                cutlass.Int32((x & cutlass.Int32(0xFF00)) == 0) & cutlass.Int32(2 * i < nv),
            )
            red_inc_global_if(
                low + cutlass.Int64(((w[i] >> 16) ^ flip) & cutlass.Int32(255)) * 4,
                cutlass.Int32((x & cutlass.Int32(-16777216)) == 0) & cutlass.Int32(2 * i + 1 < nv),
            )

    @cute.jit
    def _low_tile_count(self, scan: SimpleNamespace, words: list, row, pos0, length, hi):
        """Count a tile's sample keys (``words``: two 4-word halves per sample block of the tile at
        key ``pos0``; with single keys 8 samples each) into row ``row``'s low-byte histogram."""
        low = self._low_hist_addr(scan, row)
        if cutlass.const_expr(self.sample_compact):
            # Samples pos0 / s + 8 v + [0, 8), those below the row's sample count.
            n = self._n_samples(length)
            for v in cutlass.range_constexpr(self.scan_tile // self.sample_period // 8):
                self._count_low_global(low, words[v], pos0 // self.sample_period + 8 * v, n, hi)
        else:
            for b in cutlass.range_constexpr(self.scan_tile // self.sample_period):
                p = pos0 + self.sample_first + b * self.sample_period
                for h in cutlass.range_constexpr(2):
                    self._count_low_global(low, words[2 * b + h], p + 8 * h, length, hi)

    @cute.jit
    def _low_tile_loads(self, scan: SimpleNamespace, row, pos0, length, ok):
        """The stored scores of a tile's sample blocks (tile at key ``pos0`` of row ``row``): two
        16-byte loads per block, each block's only if ``ok`` (Int32) and its first key is below
        ``length``. With single keys the tile's samples are slots ``pos0 / s + [0, 128 / s)`` of
        the row's compact array: 16-byte loads of 8, each only if its first is a sample of the
        row."""
        sbase = scan.scores_base + cutlass.Int64(row) * scan.scores_stride * 2
        words = []
        if cutlass.const_expr(self.sample_compact):
            n = self._n_samples(length)
            for v in cutlass.range_constexpr(self.scan_tile // self.sample_period // 8):
                c = pos0 // self.sample_period + 8 * v
                words.append(
                    ldg_cg_v4_if(
                        sbase + (scan.samples_off + cutlass.Int64(c)) * 2,
                        ok & cutlass.Int32(c < n),
                    )
                )
        else:
            for b in cutlass.range_constexpr(self.scan_tile // self.sample_period):
                p = pos0 + self.sample_first + b * self.sample_period
                for h in cutlass.range_constexpr(2):
                    words.append(
                        ldg_cg_v4_if(
                            sbase + cutlass.Int64(p + 8 * h) * 2, ok & cutlass.Int32(p < length)
                        )
                    )
        return words

    @cute.jit
    def _scan_low_pass(
        self,
        scan: SimpleNamespace,
        row_first: cutlass.Int32,
        off_first: cutlass.Int32,
        count: cutlass.Int32,
        group: cutlass.Int32,
    ):
        """Distributed gates (``dist_gates``): a low item, this CTA's tiles of ``count`` pair steps
        of its slice from row ``row_first``'s step ``off_first`` on (up to 32 rows; local tile
        ``i`` is this CTA's tile of the item's ``i``-th step), by every scoring warp of the CTA.
        (1) Each thread loads the stored scores of its tile's sample keys (this CTA's own: in
        before any row is scored); (2) one warp per row with a gate waits until the row's sample
        histogram holds all its samples and selects the gate's high byte from it; (3) the
        samples in that byte add their low byte to the row's low-byte histogram
        (:meth:`_low_hist_addr`). The list passes wait until that one holds every sample of the
        high byte's bin (:meth:`_dist_gates`)."""
        lane = cute.arch.lane_idx()
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nwarps = self.scan_groups * 4
        nthr = nwarps * 32
        t = wid * 32 + lane
        sHist = scan.sHist
        # No row in the table yet (the previous low item's warps are past their table writes);
        # then every scoring warp is past its main items (this CTA's scores are stored).
        if wid == 0:
            sHist[256 + self.LT_LOW + lane] = cutlass.Int32(-1)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        # Lane p: row portion p (row row_first + p), its first local tile in the item, and its
        # gate's rank (0: the row keeps every key).
        srow = row_first + lane
        length = cutlass.Int32(0)
        if srow < scan.srows:
            length = scan.mCtxLens[srow]
        off = cutlass.Int32(0)
        if lane == 0:
            off = off_first
        n = cutlass.max(self._n_steps(length) - off, cutlass.Int32(0))
        incl = n
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        start = incl - n
        m = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(start < count)))
        rank = cutlass.Int32(0)
        if start < count and n > 0:
            rank = self._gate_rank(length)
        # (1) This thread's first tile (later ones after the high bytes).
        rp, pos0 = self._low_tile(scan, start, m, off_first, t)
        len_t = cute.arch.shuffle_sync(length, rp)
        ok = cutlass.Int32(t < count) & cutlass.Int32(cute.arch.shuffle_sync(rank, rp) > 0)
        words = self._low_tile_loads(scan, row_first + rp, pos0, len_t, ok)
        # (2) One warp per row with a gate: its high byte once every sample is counted.
        for p in cutlass.range(wid, m, nwarps, unroll=1):
            rk = cute.arch.shuffle_sync(rank, p)
            if rk > 0:
                r = row_first + p
                state = self._state_addr(scan.states_base, r)
                c = self._hist_when_full(
                    state + 128, self._n_samples(cute.arch.shuffle_sync(length, p))
                )
                if lane == 0:
                    self._row_event(scan.progress, r, 1)
                hb, need, nb = self._warp_select(c, rk, with_count=True)
                if lane == 0:
                    sHist[self.LT_LOW + p] = hb
                    sHist[256 + self.LT_LOW + p] = r
                    sHist[512 + self.LT_LOW + p] = need
                    sHist[768 + self.LT_LOW + p] = nb
                    self._row_event(scan.progress, r, 6)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if t == 0:
            self._stamp_phase(scan, 2960)
        # (3) The samples in their row's gate byte.
        if ok != 0:
            self._low_tile_count(scan, words, row_first + rp, pos0, len_t, sHist[self.LT_LOW + rp])
        # (Warp-uniform trips: the tile lookup shuffles.)
        for i0 in cutlass.range(wid * 32 + nthr, count, nthr, unroll=1):
            i = i0 + lane
            rpi, posi = self._low_tile(scan, start, m, off_first, i)
            leni = cute.arch.shuffle_sync(length, rpi)
            oki = cutlass.Int32(i < count) & cutlass.Int32(cute.arch.shuffle_sync(rank, rpi) > 0)
            wi = self._low_tile_loads(scan, row_first + rpi, posi, leni, oki)
            if oki != 0:
                self._low_tile_count(
                    scan, wi, row_first + rpi, posi, leni, sHist[self.LT_LOW + rpi]
                )
        if t == 0:
            self._stamp_phase(scan, 2980)

    @cute.jit
    def _dist_gates(self, scan: SimpleNamespace, wid, m, r, length, rank, off_first):
        """Distributed gates: a list pass's rows' gates (lane p: row portion p, its row ``r``, keys
        ``length`` and gate rank ``rank``), one warp per row with a gate: the high byte, the rank
        left in it and its sample count (from the last low item's table, or from the row's sample
        histogram, complete since the low items read it), then the low byte from its low-byte
        histogram once that holds every sample of the high byte's bin. Each gate (fp16 pair)
        goes to every warp's table; the CTA 0 that lists the row's first step publishes it in
        ``states[row, 3:5]``. Rows without one get -inf in each warp's own table."""
        lane = cute.arch.lane_idx()
        nwarps = self.scan_groups * 4
        nthr = nwarps * 32
        sHist = scan.sHist
        if rank == 0:
            sHist[wid * 256 + self.LT_GATE + lane] = cutlass.Int32(0xFC00) | (
                cutlass.Int32(0xFC00) << 16
            )
        for p in cutlass.range(wid, m, nwarps, unroll=1):
            rk = cute.arch.shuffle_sync(rank, p)
            if rk > 0:
                rr = cute.arch.shuffle_sync(r, p)
                state = self._state_addr(scan.states_base, rr)
                hit = cute.arch.vote_ballot_sync(sHist[256 + self.LT_LOW + lane] == rr)
                hb = cutlass.Int32(0)
                need = cutlass.Int32(0)
                nb = cutlass.Int32(0)
                if hit != 0:
                    e = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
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
                    hb, need, nb = self._warp_select(c, rk, with_count=True)
                cl = self._hist_when_full(self._low_hist_addr(scan, rr), nb)
                lb, _ = self._warp_select(cl, need)
                gate_key = hb * 256 + lb
                h = gate_key ^ cutlass.Int32(0xFFFF)
                if (gate_key & cutlass.Int32(0x8000)) != 0:
                    h = gate_key ^ cutlass.Int32(0x8000)
                h = h & cutlass.Int32(0xFFFF)
                if lane < nwarps:
                    sHist[lane * 256 + self.LT_GATE + p] = h | (h << 16)
                if lane == 0 and scan.cta == 0 and (p > 0 or off_first == 0):
                    self._stamp_cta(scan, 1260)
                    st_global_i32(state + 16, h)
                    st_relaxed_gpu(state + 12, cutlass.Int32(0x10000) | h)
                    self._row_event(scan.progress, rr, 2)
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)

    @cute.jit
    def _scan_list_slice(
        self,
        scan: SimpleNamespace,
        row_first: cutlass.Int32,
        off_first: cutlass.Int32,
        count: cutlass.Int32,
        group: cutlass.Int32,
    ):
        """A list item: :meth:`_scan_list_pass` for the query rows of its scan rows."""
        if cutlass.const_expr(self.scan_qn == 1):
            self._scan_list_pass(scan, row_first, off_first, count, group, cutlass.Int32(0))
        elif cutlass.const_expr(self.pair_rows):
            # One union list per row pair (its first row's), of the scan row's one or two pairs.
            self._scan_list_pass(
                scan, row_first, off_first, count, group, cutlass.Int32(0), union=True
            )
        elif cutlass.const_expr(self.scan_qn in (2, 4)):
            # All query rows' lists in one pass.
            self._scan_list_pass(
                scan, row_first, off_first, count, group, cutlass.Int32(0), nrows=self.scan_qn
            )
        else:
            for qi in cutlass.range(self.scan_qn, unroll=1):
                self._scan_list_pass(scan, row_first, off_first, count, group, qi)

    def _raw_tile_bytes(self) -> int:
        """Shared memory per tile of a list item beyond its keep bits, block ids and count: each
        further query row's keep bits and count (the raw scores have a window of their own,
        :meth:`_raw_window_bytes`)."""
        nw = self._list_pass_rows()
        return (32 + 4) * (nw - 1)

    def _list_raw_rounds(self, kc_bytes: int) -> int:
        """Rounds of tiles (one per half-warp of the scoring warps) whose raw scores a list pass
        keeps in flight: 2 to 8, up to half of the K latent ring (DSV 32 x 128k one-row passes:
        ~7.4 rounds, all loaded while the gates are selected)."""
        per_round = 2 * self.scan_groups * 4 * 256 * self._list_pass_rows()
        return min(8, max(2, (kc_bytes // 2) // per_round))

    def _raw_window_bytes(self) -> int:
        """The list pass's raw score window: ``list_raw_rounds`` rounds of tiles x 16 lanes x 8
        fp16 scores of each query row it reads."""
        nhalf = 2 * self.scan_groups * 4
        return self.list_raw_rounds * nhalf * 256 * self._list_pass_rows()

    def _list_pass_rows(self) -> int:
        """Query rows whose scores a list pass reads (row pairs: each pair's two rows, for their
        union)."""
        return self.scan_qn if self.scan_qn in (2, 4) else 1

    @cute.jit
    def _list_round_loads(
        self, scan, raw, stash_blk, tbl, m, count, row_first, off_first, qi, nw: int, half, k0, rp,
        nxt,
    ):  # fmt: skip
        """List pass round ``k0``'s loads of this lane (tile ``half + nhalf k0`` of the item, if
        any): its query rows' 8 stored scores into slot ``(k0 % wr) nhalf + half`` of the raw
        window, its page's block table entry (first lane of each page) into the stash; one
        cp.async group. Returns the advanced cursor."""
        lane = cute.arch.lane_idx()
        nhalf = 2 * self.scan_groups * 4
        sub = lane % 16
        ppt = self.idx_pages_per_tile
        lpp = self.idx_page // 8
        sHist = scan.sHist
        t = half + nhalf * k0
        if t < count:
            rp, nxt = self._list_cursor(sHist, tbl, m, count, t, rp, nxt)
            ln = sHist[tbl + self.LT_LEN + rp]
            off = cutlass.Int32(0)
            if rp == 0:
                off = off_first
            step = off + t - sHist[tbl + self.LT_START + rp]
            pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
            qrow0 = (row_first + rp) * self.scan_qn + qi
            # Lanes past the row's keys copy its last ones (masked when tested).
            pos0c = cutlass.min(pos0, cutlass.Int32(0) + (ln - 1) // 8 * 8)
            rslot = (k0 % self.list_raw_rounds) * nhalf + half
            for j in cutlass.range_constexpr(nw):
                cp_async_16_zfill(
                    raw + ((rslot * nw + j) * 16 + sub) * 16,
                    scan.scores_base + (cutlass.Int64(qrow0 + j) * scan.scores_stride + pos0c) * 2,
                    cutlass.Int32(16),
                )
            # The first lane of each page: its block table entry.
            if sub % lpp == 0:
                last_page = (ln + self.idx_page - 1) // self.idx_page - 1
                page = cutlass.min(pos0 // self.idx_page, last_page)
                cp_async_4(
                    stash_blk + (t * ppt + sub // lpp) * 4,
                    scan.mla_bt_base
                    + (cutlass.Int64(self._request(qrow0)) * scan.mla_bt_stride + page) * 4,
                )
        cute.arch.cp_async_commit_group()
        return rp, nxt

    @cute.jit
    def _list_cursor(self, sHist: cute.Tensor, tbl, m, count, t, rp, nxt):
        """Advance a lane's cursor ``(rp, nxt)`` over a list item's row portions (portion
        ``rp``; the next one starts at local tile ``nxt``; first tiles in the table at ``tbl``)
        to the portion holding tile ``t``."""
        while t >= nxt:
            rp = rp + 1
            nxt = count
            if rp + 1 < m:
                nxt = sHist[tbl + self.LT_START + rp + 1]
        return rp, nxt

    @cute.jit
    def _list_offsets_reserve(self, scan: SimpleNamespace, cnt, count, start, m, r):
        """One warp: replace the item's per-tile kept keys ``cnt[0:count]`` (int32, shared) by
        their exclusive prefix sums (``cnt[count]`` the total), then take one reservation per
        row portion (lane i: portion i, query row ``r``) on its list count; returns the lane's
        slot base minus its portion's first offset (the slot of a tile's key is that plus the
        tile's offset plus the key's offset in the tile)."""
        lane = cute.arch.lane_idx()
        k = (count + 31) // 32
        lo = cutlass.min(lane * k, count)
        hi = cutlass.min(lo + k, count)
        mine = cutlass.Int32(0)
        for t in cutlass.range(lo, hi, unroll=1):
            mine = mine + ld_shared_i32(cnt + t * 4)
        incl = mine
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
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
        base = cutlass.Int32(0)
        if lane < m and kept > 0:
            base = atom_add_global(self._state_addr(scan.states_base, r), kept)
        return base - p0

    @cute.jit
    def _scan_list_pass(
        self,
        scan: SimpleNamespace,
        row_first: cutlass.Int32,
        off_first: cutlass.Int32,
        count: cutlass.Int32,
        group: cutlass.Int32,
        qi: cutlass.Int32,
        union: bool = False,
        nrows: int = 1,
    ):
        """Query row ``qi`` of the scan rows of a list item, by every scoring warp of the CTA
        together: this CTA's tiles of ``count`` pair steps of its slice, from scan row
        ``row_first``'s step ``off_first`` on (up to 32 scan rows; local tile ``t`` is this
        CTA's tile of the item's ``t``-th step); row portion ``p`` stands for query row
        ``(row_first + p) scan_qn + qi`` (masked at its own length). (1a) Half-warp ``h`` of
        the CTA's ``2 G 4`` loads the stored scores (8 keys per lane, into shared memory, the
        scan ring idle by now) and the MLA block ids of tiles ``h + 2 G 4 i``, before the rows'
        gates are known; (1b) tests them against their rows' gates (packed fp16 compares) and
        stashes each lane's keep bits with its slot offset in the tile and the tile's kept keys;
        (2) one warp scans the tiles' kept keys (each tile's offset in the item) and takes one
        reservation per row on its list count; (3) the kept keys' KV-pool rows are written from
        the stash; (4) each row's steps are counted (release). A row is finished when both CTAs
        of every cluster that scanned it have counted all their steps (2 per pair step). With
        ``union`` (row pairs; ``qi`` 0) each pair of the scan row's query rows (one, or two of
        four) gets the union of its two rows' selections, in its first row's list and count,
        each entry flagged with the rows that selected it (``PAIR_BIT_0``); with ``nrows`` > 1
        (``qi`` 0) the lists of the scan row's ``nrows`` query rows, warp ``q`` doing step (2) of
        row ``q``. Each row sees one key more than the one before it."""
        lane = cute.arch.lane_idx()
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        nwarps = self.scan_groups * 4
        nthr = nwarps * 32
        nhalf = 2 * nwarps
        half = 2 * wid + lane // 16
        sub = lane % 16
        sHist = scan.sHist
        # Lists built (nq) and query rows read (nw) per row portion; list qq is query row
        # ``lstep qq``'s (with ``union``, pair qq's first row).
        nq = nrows
        nw = nrows
        lstep = 1
        if cutlass.const_expr(union):
            nw = self.scan_qn
            nq = nw // 2
            lstep = 2
        two = nw > 1
        # This warp's table of the item's row portions (first local tile, length, gates), in its
        # own histogram; warp q's slot bases of query row q after its table.
        tbl = wid * 256
        # Stash: per tile, 16 lanes' keep bits | slot offset << 8 (u16), its pages' block ids,
        # and the tile's kept keys (then its offset in the item; entry ``count`` the item's
        # total). Lane ``sub`` keeps keys 8 sub .. 8 sub + 7, on the tile's page sub // lpp.
        # With several query rows, each further row's bits (union: the two rows' bits, first |
        # second << 8) and kept keys follow; then the raw scores.
        cap = self.list_stash_tiles
        ppt = self.idx_pages_per_tile
        lpp = self.idx_page // 8
        stash = scan.stash_base
        stash_blk = stash + cap * 32
        stash_cnt = stash + cap * (32 + 4 * ppt)
        row_bytes = cap * 32 + (cap + 1) * 4
        stash_bits = [stash] + [stash_cnt + (cap + 1) * 4 + j * row_bytes for j in range(nw - 1)]
        stash_cnts = [stash_cnt] + [b + cap * 32 for b in stash_bits[1:]]
        raw = (stash_cnt + (cap + 1) * 4 + (nw - 1) * row_bytes + 15) // 16 * 16
        # Every scoring warp is past its main items: this CTA's scores are stored, and no pair
        # MMA reads its ring any more.
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if wid == 0:
            self._stamp_list(scan, 0)
        # Lane i: row portion i (scan row row_first + i, query rows r and with two r + 1).
        srow = row_first + lane
        r = srow * self.scan_qn + qi
        length = cutlass.Int32(0)
        scan_length = cutlass.Int32(0)
        if srow < scan.srows:
            length = scan.mCtxLens[r]
            if cutlass.const_expr(two):
                # The rows' keys: the last (longest) row's.
                length = scan.mCtxLens[r + nw - 1]
            scan_length = self._scan_len(scan.mCtxLens, srow)
        off = cutlass.Int32(0)
        if lane == 0:
            off = off_first
        n = cutlass.max(self._n_steps(scan_length) - off, cutlass.Int32(0))
        incl = n
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl += up
        start = incl - n
        m = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(start < count)))
        sHist[tbl + self.LT_START + lane] = start
        sHist[tbl + self.LT_LEN + lane] = length
        cute.arch.sync_warp()
        if wid == 0:
            self._stamp_list(scan, 1)
        if cutlass.const_expr(self.list_window):
            # Rolled loops of one tile per half-warp and round: the pass runs once per launch, so its
            # code is fetched cold. The scores go to shared memory (``raw``: a window of ``wr``
            # rounds, one cp.async group per round), the block ids to the stash; the first ``wr``
            # rounds are in flight while the gates are selected, and each later round's loads go
            # out while an earlier round is tested. Each lane reads back only what it copied, so
            # its own waits suffice.
            rounds = (count + nhalf - 1) // nhalf
            wr = self.list_raw_rounds
            # (1a) The first ``wr`` rounds' loads (``rpl``, ``nxtl``: the loads' cursor).
            rpl = cutlass.Int32(0)
            nxtl = count
            if m > 1:
                nxtl = sHist[tbl + self.LT_START + 1]
            for k0 in cutlass.range(0, cutlass.min(rounds, wr), unroll=1):
                rpl, nxtl = self._list_round_loads(
                    scan, raw, stash_blk, tbl, m, count, row_first, off_first, qi, nw, half, k0, rpl,
                    nxtl,
                )  # fmt: skip
            if cutlass.const_expr(self.list_gates):
                # The rows' gates (fp16 pairs; -inf keeps every key), selected while the loads fly.
                gates = self._list_gates(scan, wid, m, r, length, scan_length, nw)
                for j in cutlass.range_constexpr(nw):
                    sHist[tbl + self.LT_GATE + 32 * j + lane] = (
                        gates[j] & cutlass.Int32(0xFFFF)
                    ) | (gates[j] << 16)
                if wid == 0 and start < count and n > 0:
                    self._row_event(scan.progress, r, 3)
            elif cutlass.const_expr(self.dist_gates):
                # The rows' gates, selected here once every CTA of each row counted its low bytes
                # (the loads fly meanwhile).
                rank = cutlass.Int32(0)
                if start < count and n > 0:
                    rank = self._gate_rank(length)
                self._dist_gates(scan, wid, m, r, length, rank, off_first)
                if wid == 0 and start < count and n > 0:
                    self._row_event(scan.progress, r, 3)
            else:
                # The rows' gates (fp16 pairs; -inf keeps every key), while the loads fly; row j
                # sees nw - 1 - j keys fewer than the last.
                for j in cutlass.range_constexpr(nw):
                    gate_h = cutlass.Int32(0xFC00)
                    if start < count and n > 0 and self._gate_rank(length - (nw - 1 - j)) > 0:
                        if cutlass.const_expr(self.row_clusters):
                            gate_h = sHist[nwarps * 256 + 2]
                        else:
                            state = self._state_addr(scan.states_base, r + j)
                            g = ld_relaxed_gpu(state + 12)
                            while g == 0:
                                nanosleep(cutlass.Int32(64))
                                g = ld_relaxed_gpu(state + 12)
                            gate_h = g & cutlass.Int32(0xFFFF)
                    sHist[tbl + self.LT_GATE + 32 * j + lane] = (gate_h & cutlass.Int32(0xFFFF)) | (
                        gate_h << 16
                    )
                if wid == 0 and start < count and n > 0:
                    self._row_event(scan.progress, r, 3)
            cute.arch.sync_warp()
            if wid == 0:
                self._stamp_list(scan, 2)
            # (1b) Keep bits and slot offsets (in the tile) and kept keys per tile into the stash,
            # two rounds at a time (their tiles' loads, compares and prefix sums interleave: one
            # round's dependent chain alone leaves the scoring warps mostly waiting), each round's
            # slot of the window then taking round + wr's loads. An item of at most wr rounds has
            # all its loads out: one wait. Longer ones wait for two rounds at a time and issue one
            # group per round (empty past the last round), so wr - 2 groups may stay pending.
            streamed = rounds > wr
            if not streamed:
                cute.arch.cp_async_wait_group(0)
            rp = cutlass.Int32(0)
            nxt = count
            if m > 1:
                nxt = sHist[tbl + self.LT_START + 1]
            for k1 in cutlass.range(0, (rounds + 1) // 2, unroll=1):
                if streamed:
                    cute.arch.cp_async_wait_group(wr - 2)
                tiles = []
                for u in cutlass.range_constexpr(2):
                    kr = 2 * k1 + u
                    t = half + nhalf * kr
                    tq = cutlass.min(t, count - 1)
                    rp, nxt = self._list_cursor(sHist, tbl, m, count, tq, rp, nxt)
                    rslot = (kr % wr) * nhalf + half
                    ln = sHist[tbl + self.LT_LEN + rp]
                    off = cutlass.Int32(0)
                    if rp == 0:
                        off = off_first
                    step = off + tq - sHist[tbl + self.LT_START + rp]
                    pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
                    if t >= count:
                        pos0 = ln
                    ws = []
                    for j in cutlass.range_constexpr(nw):
                        ws.append(
                            [
                                ld_shared_i32(raw + ((rslot * nw + j) * 16 + sub) * 16 + 4 * q)
                                for q in range(4)
                            ]
                        )
                    g2 = [sHist[tbl + self.LT_GATE + 32 * j + rp] for j in range(nw)]
                    tiles.append((t, ln, pos0, ws, g2))
                outs = []
                for u in cutlass.range_constexpr(2):
                    t, ln, pos0, ws, g2 = tiles[u]
                    # Row j's keep bits (each half of a compare is 1.0, 0x3C00 with bit 13 set,
                    # where the key is kept); row j sees nw - 1 - j keys fewer than the last.
                    row_bits = []
                    for j in cutlass.range_constexpr(nw):
                        bj = cutlass.Int32(0)
                        for q in cutlass.range_constexpr(4):
                            h2 = hset2_ge(ws[j][q], g2[j])
                            bj = bj | (((h2 >> 13) & cutlass.Int32(1)) << (2 * q))
                            bj = bj | (((h2 >> 29) & cutlass.Int32(1)) << (2 * q + 1))
                        nval = cutlass.max(
                            cutlass.min(ln - (nw - 1 - j) - pos0, cutlass.Int32(8)), 0
                        )
                        row_bits.append(bj & ((cutlass.Int32(1) << nval) - cutlass.Int32(1)))
                    # The stashed bits of each list: with union each pair's rows' keys in its list.
                    list_bits = row_bits
                    if cutlass.const_expr(union):
                        list_bits = [row_bits[2 * qq] | row_bits[2 * qq + 1] for qq in range(nq)]
                    cs = []
                    incls = []
                    for qq in cutlass.range_constexpr(nq):
                        c = cutlass.Int32(cute.arch.popc(list_bits[qq]))
                        incl_c = c
                        for d in cutlass.range_constexpr(4):
                            up = cute.arch.shuffle_sync_up(incl_c, 1 << d)
                            if sub >= (1 << d):
                                incl_c += up
                        cs.append(c)
                        incls.append(incl_c)
                    outs.append((row_bits, list_bits, cs, incls))
                for u in cutlass.range_constexpr(2):
                    t = tiles[u][0]
                    row_bits, list_bits, cs, incls = outs[u]
                    for qq in cutlass.range_constexpr(nq):
                        if t < count:
                            st_shared_u16(
                                stash_bits[qq] + (t * 16 + sub) * 2,
                                list_bits[qq] | ((incls[qq] - cs[qq]) << 8),
                            )
                            # Lane 15: the tile's kept keys.
                            if sub == 15:
                                st_shared_i32(stash_cnts[qq] + t * 4, incls[qq])
                    if cutlass.const_expr(union):
                        # Each pair's rows' bits (first | second << 8), after the lists' bits.
                        if t < count:
                            for qq in cutlass.range_constexpr(nq):
                                st_shared_u16(
                                    stash_bits[nq + qq] + (t * 16 + sub) * 2,
                                    row_bits[2 * qq] | (row_bits[2 * qq + 1] << 8),
                                )
                if streamed:
                    # These rounds' slots are read: rounds + wr's loads into them.
                    for u in cutlass.range_constexpr(2):
                        rpl, nxtl = self._list_round_loads(
                            scan, raw, stash_blk, tbl, m, count, row_first, off_first, qi, nw,
                            half, 2 * k1 + u + wr, rpl, nxtl,
                        )  # fmt: skip
            if streamed:
                # Every round's block ids are in (other lanes read them in step (3)).
                cute.arch.cp_async_wait_group(0)
        else:
            # Every tile's raw scores in the stash (launches with few tiles per CTA).
            # Rolled loops of one tile per half-warp and round: the pass runs once per launch, so its
            # code is fetched cold. The scores and block ids are all loaded before the gates are
            # known, the scores into shared memory (``raw``), so no load waits after the gates.
            rounds = (count + nhalf - 1) // nhalf
            # (1a) Scores and block ids of every tile (cp.async: in flight while the gates are
            # selected; each lane reads back only what it copied, so its own wait suffices).
            rp = cutlass.Int32(0)
            nxt = count
            if m > 1:
                nxt = sHist[tbl + self.LT_START + 1]
            for k0 in cutlass.range(0, rounds, unroll=1):
                t = half + nhalf * k0
                rp, nxt = self._list_cursor(
                    sHist, tbl, m, count, cutlass.min(t, count - 1), rp, nxt
                )
                ln = sHist[tbl + self.LT_LEN + rp]
                off = cutlass.Int32(0)
                if rp == 0:
                    off = off_first
                step = off + cutlass.min(t, count - 1) - sHist[tbl + self.LT_START + rp]
                pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
                qrow0 = (row_first + rp) * self.scan_qn + qi
                # Lanes past the row's keys copy its last ones (masked below); lanes past the item
                # copy nothing (their clamped tile is another lane's).
                pos0c = cutlass.min(pos0, cutlass.Int32(0) + (ln - 1) // 8 * 8)
                if t < count:
                    for j in cutlass.range_constexpr(nw):
                        cp_async_16_zfill(
                            raw + ((t * nw + j) * 16 + sub) * 16,
                            scan.scores_base
                            + (cutlass.Int64(qrow0 + j) * scan.scores_stride + pos0c) * 2,
                            cutlass.Int32(16),
                        )
                    # The first lane of each page: its block table entry.
                    if sub % lpp == 0:
                        last_page = (ln + self.idx_page - 1) // self.idx_page - 1
                        page = cutlass.min(pos0 // self.idx_page, last_page)
                        cp_async_4(
                            stash_blk + (t * ppt + sub // lpp) * 4,
                            scan.mla_bt_base
                            + (cutlass.Int64(self._request(qrow0)) * scan.mla_bt_stride + page) * 4,
                        )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(self.list_gates):
                # The rows' gates (fp16 pairs; -inf keeps every key), selected while the loads fly.
                gates = self._list_gates(scan, wid, m, r, length, scan_length, nw)
                for j in cutlass.range_constexpr(nw):
                    sHist[tbl + self.LT_GATE + 32 * j + lane] = (
                        gates[j] & cutlass.Int32(0xFFFF)
                    ) | (gates[j] << 16)
                if wid == 0 and start < count and n > 0:
                    self._row_event(scan.progress, r, 3)
            elif cutlass.const_expr(self.dist_gates):
                # The rows' gates, selected here once every CTA of each row counted its low bytes
                # (the loads fly meanwhile).
                rank = cutlass.Int32(0)
                if start < count and n > 0:
                    rank = self._gate_rank(length)
                self._dist_gates(scan, wid, m, r, length, rank, off_first)
                if wid == 0 and start < count and n > 0:
                    self._row_event(scan.progress, r, 3)
            else:
                # The rows' gates (fp16 pairs; -inf keeps every key), while the loads fly; row j
                # sees nw - 1 - j keys fewer than the last.
                for j in cutlass.range_constexpr(nw):
                    gate_h = cutlass.Int32(0xFC00)
                    if start < count and n > 0 and self._gate_rank(length - (nw - 1 - j)) > 0:
                        if cutlass.const_expr(self.row_clusters):
                            gate_h = sHist[nwarps * 256 + 2]
                        else:
                            state = self._state_addr(scan.states_base, r + j)
                            g = ld_relaxed_gpu(state + 12)
                            while g == 0:
                                nanosleep(cutlass.Int32(64))
                                g = ld_relaxed_gpu(state + 12)
                            gate_h = g & cutlass.Int32(0xFFFF)
                    sHist[tbl + self.LT_GATE + 32 * j + lane] = (gate_h & cutlass.Int32(0xFFFF)) | (
                        gate_h << 16
                    )
                if wid == 0 and start < count and n > 0:
                    self._row_event(scan.progress, r, 3)
            cute.arch.sync_warp()
            if wid == 0:
                self._stamp_list(scan, 2)
            cute.arch.cp_async_wait_group(0)
            # (1b) Keep bits and slot offsets (in the tile) and kept keys per tile into the stash.
            rp = cutlass.Int32(0)
            nxt = count
            if m > 1:
                nxt = sHist[tbl + self.LT_START + 1]
            for k0 in cutlass.range(0, rounds, unroll=1):
                t = half + nhalf * k0
                tq = cutlass.min(t, count - 1)
                rp, nxt = self._list_cursor(sHist, tbl, m, count, tq, rp, nxt)
                ln = sHist[tbl + self.LT_LEN + rp]
                off = cutlass.Int32(0)
                if rp == 0:
                    off = off_first
                step = off + tq - sHist[tbl + self.LT_START + rp]
                pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
                if t >= count:
                    pos0 = ln
                ws = []
                for j in cutlass.range_constexpr(nw):
                    ws.append(
                        [
                            ld_shared_i32(raw + ((tq * nw + j) * 16 + sub) * 16 + 4 * q)
                            for q in range(4)
                        ]
                    )
                # Row j's keep bits (each half of a compare is 1.0, 0x3C00 with bit 13 set, where the
                # key is kept); row j sees nw - 1 - j keys fewer than the last.
                row_bits = []
                for j in cutlass.range_constexpr(nw):
                    gate2 = sHist[tbl + self.LT_GATE + 32 * j + rp]
                    bj = cutlass.Int32(0)
                    for q in cutlass.range_constexpr(4):
                        h2 = hset2_ge(ws[j][q], gate2)
                        bj = bj | (((h2 >> 13) & cutlass.Int32(1)) << (2 * q))
                        bj = bj | (((h2 >> 29) & cutlass.Int32(1)) << (2 * q + 1))
                    nval = cutlass.max(cutlass.min(ln - (nw - 1 - j) - pos0, cutlass.Int32(8)), 0)
                    row_bits.append(bj & ((cutlass.Int32(1) << nval) - cutlass.Int32(1)))
                # The stashed bits of each list: with union each pair's rows' keys in its list.
                list_bits = row_bits
                if cutlass.const_expr(union):
                    list_bits = [row_bits[2 * qq] | row_bits[2 * qq + 1] for qq in range(nq)]
                for qq in cutlass.range_constexpr(nq):
                    bq = list_bits[qq]
                    c = cutlass.Int32(cute.arch.popc(bq))
                    incl_c = c
                    for d in cutlass.range_constexpr(4):
                        up = cute.arch.shuffle_sync_up(incl_c, 1 << d)
                        if sub >= (1 << d):
                            incl_c += up
                    sq = stash_bits[qq]
                    cq = stash_cnts[qq]
                    if t < count:
                        st_shared_u16(sq + (t * 16 + sub) * 2, bq | ((incl_c - c) << 8))
                        # Lane 15: the tile's kept keys.
                        if sub == 15:
                            st_shared_i32(cq + t * 4, incl_c)
                if cutlass.const_expr(union):
                    # Each pair's rows' bits (first | second << 8), after the lists' bits.
                    if t < count:
                        for qq in cutlass.range_constexpr(nq):
                            st_shared_u16(
                                stash_bits[nq + qq] + (t * 16 + sub) * 2,
                                row_bits[2 * qq] | (row_bits[2 * qq + 1] << 8),
                            )
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if wid == 0:
            self._stamp_list(scan, 3)
        # (2) Warp q: query row q's tile offsets and reservations (slot bases in its table).
        for qq in cutlass.range_constexpr(nq):
            if wid == qq:
                base = self._list_offsets_reserve(
                    scan, stash_cnts[qq], count, start, m, r + lstep * qq
                )
                sHist[qq * 256 + self.LT_BASE + lane] = base
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if wid == 0:
            self._stamp_list(scan, 4)
        # (3) The kept keys' KV-pool rows, from the stash.
        rp = cutlass.Int32(0)
        nxt = count
        if m > 1:
            nxt = sHist[tbl + self.LT_START + 1]
        for k0 in cutlass.range(0, rounds, unroll=1):
            t = half + nhalf * k0
            tq = cutlass.min(t, count - 1)
            rp, nxt = self._list_cursor(sHist, tbl, m, count, tq, rp, nxt)
            off = cutlass.Int32(0)
            if rp == 0:
                off = off_first
            step = off + tq - sHist[tbl + self.LT_START + rp]
            pos0 = (2 * step + scan.cta) * self.scan_tile + 8 * sub
            blk = ld_shared_i32(stash_blk + (tq * ppt + sub // lpp) * 4)
            # The block table's entry (copied as is).
            blk = blk * scan.mla_block_scale + scan.mla_block_offset
            for qq in cutlass.range_constexpr(nq):
                ab = cutlass.Int32(0)
                if cutlass.const_expr(union):
                    if t < count:
                        ab = ld_shared_u16(stash_bits[nq + qq] + (t * 16 + sub) * 2)
                v = cutlass.Int32(0)
                if t < count:
                    v = ld_shared_u16(stash_bits[qq] + (t * 16 + sub) * 2)
                slot = (
                    sHist[qq * 256 + self.LT_BASE + rp]
                    + ld_shared_i32(stash_cnts[qq] + tq * 4)
                    + (v >> 8)
                )
                bits = v & cutlass.Int32(0xFF)
                list_addr = self._list_addr(
                    scan.lists_base, (row_first + rp) * self.scan_qn + qi + lstep * qq
                )
                while bits != 0:
                    e = bfind_u32(bits)
                    bits = bits ^ (cutlass.Int32(1) << e)
                    if slot < self.list_cap:
                        entry = blk * self.page_size + (pos0 + e) % self.page_size
                        if cutlass.const_expr(union):
                            flags = ((ab >> e) & 1) | (((ab >> (8 + e)) & 1) << 1)
                            entry = entry | (flags << self.PAIR_BIT_0)
                        st_global_i32(list_addr + cutlass.Int64(slot) * 4, entry)
                    slot = slot + 1
        # (4) Every warp's entries are written: warp q counts query row q's steps (release).
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=nthr)
        if wid == 0:
            self._stamp_list(scan, 5)
            if lane == 0:
                self._stamp_cta(scan, 1240)
        for qq in cutlass.range_constexpr(nq):
            if wid == qq:
                if lane < m:
                    end = count
                    if lane + 1 < m:
                        end = sHist[self.LT_START + lane + 1]
                    if end > start:
                        red_add_release_global(
                            self._state_addr(scan.states_base, r + lstep * qq) + 4, end - start
                        )
                        self._row_event(scan.progress, r + lstep * qq, 4)

    # ----------------------------------------------------------------------------------------
    # List warps (two per CTA): the rows' selected-key lists from the scoring warps' keep masks.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def scan_lists(self, scan: SimpleNamespace, which: int):
        """List warp ``which`` of this CTA's two: the main items with an even (0) or odd (1)
        sequence number. Appends the kept keys (as KV-pool rows) of this CTA's tiles to the item's row's
        list, ``lists[row]`` (with ``given_rows``, each query row's list, or each row pair's union
        list with its entries flagged by row), eight pair steps at a time: the steps' keep masks are taken off the
        ring (one lane per step), the batch's list slots are reserved with one add to
        ``states[row, 0]`` (both CTAs of several CTA pairs fill a row at once) and written, and
        the item's steps are counted in ``states[row, 1]`` with release order once its entries
        are written. Two warps alternate items so that one's atomic round trip overlaps the
        other's work."""
        lane = cute.arch.lane_idx()
        sMask = scan.sMask
        sItem = scan.sItem
        mask_full = scan.mask_full
        mask_empty = scan.mask_empty
        # Pair steps and items of the main items (sample and gate items have no keep masks).
        steps = cutlass.Int32(0)
        seq = cutlass.Int32(0)
        islot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.scan_item_slots
        )
        ppt = self.idx_pages_per_tile
        # This warp's batches so far (``_stamp_lbatch``).
        nbat = cutlass.Int32(0)
        done = cutlass.Int32(0)
        while done == 0:
            cute.arch.mbarrier_wait(scan.w_full + islot.index, islot.phase)
            kind = sItem[(5, islot.index)]
            count = sItem[(2, islot.index)]
            if kind == self.ITEM_CLOSE:
                done = cutlass.Int32(1)
            else:
                if cutlass.const_expr(self.sample_stride == 0):
                    if kind == self.ITEM_MAIN and seq % len(self.scan_list_warp_ids) == which:
                        row = sItem[(0, islot.index)]
                        begin = sItem[(1, islot.index)]
                        length = sItem[(3, islot.index)]
                        last = (length + self.idx_page - 1) // self.idx_page - 1
                        # The scan row's first query row (its request's block-table row).
                        qrow0 = row * self.scan_qn
                        for b0 in cutlass.range(0, count, 8, unroll=1):
                            nb = cutlass.min(count - b0, cutlass.Int32(8))
                            self._stamp_lbatch(scan, which, nbat, 0)
                            self._stamp_lbatch(scan, which, nbat, 5, steps + b0)
                            # MLA block ids of the batch's 16 ppt pages (register j of lane l: page
                            # 2 ppt lo + 32 j + l, lo the batch's lowest pair step).
                            lo = begin + b0
                            if cutlass.const_expr(self.scan_newest_first):
                                lo = begin + count - b0 - nb
                            first_page = 2 * ppt * lo
                            blk_l = [
                                self._mla_block(
                                    scan, qrow0, cutlass.min(first_page + 32 * j + lane, last)
                                )
                                for j in range(ppt // 2)
                            ]
                            if cutlass.const_expr(self.refresh):
                                # The rows' counts so far, for their floors once the batch is
                                # listed (the item's later steps are scored against them).
                                counts = self._refresh_counts(scan, row)
                            # Lane 4 s + w takes keep-mask word w of step s (s < nb) of every query
                            # row off the ring (word w + 4 q: query row q's keys 32 w .. 32 w + 31).
                            st = lane // 4
                            sg = steps + b0 + st
                            ms = sg % self.scan_mask_stages
                            m0 = cutlass.Int32(0)
                            m1 = cutlass.Int32(0)
                            m2 = cutlass.Int32(0)
                            m3 = cutlass.Int32(0)
                            # The stage's previous step must be released first: a list warp a
                            # whole ring ahead (the other list warp's item still waiting for its
                            # masks) would otherwise see the parity of a phase that has not started
                            # as complete and take a stale mask.
                            if cutlass.const_expr(self.list_spin >= 0):
                                # Every lane polls its step's barriers until all lanes are through.
                                par = (sg // self.scan_mask_stages) % 2
                                e_addr = cutlass.Int32((mask_empty + ms).toint())
                                f_addr = cutlass.Int32((mask_full + ms).toint())
                                ok = cutlass.Int32(1)
                                if st < nb:
                                    ok = cutlass.Int32(0)
                                while cute.arch.vote_ballot_sync(ok == 0) != 0:
                                    if ok == 0:
                                        if mbarrier_test_wait(e_addr, par ^ 1) != 0:
                                            ok = mbarrier_test_wait(f_addr, par)
                                    if cutlass.const_expr(self.list_spin > 0):
                                        nanosleep(cutlass.Int32(self.list_spin))
                            if st < nb:
                                if cutlass.const_expr(self.list_spin < 0):
                                    cute.arch.mbarrier_wait(
                                        mask_empty + ms, ((sg // self.scan_mask_stages) % 2) ^ 1
                                    )
                                    cute.arch.mbarrier_wait(
                                        mask_full + ms, (sg // self.scan_mask_stages) % 2
                                    )
                                m0 = sMask[(lane % 4, ms)]
                                if cutlass.const_expr(self.mask_words > 4):
                                    m1 = sMask[(lane % 4 + 4, ms)]
                                if cutlass.const_expr(self.mask_words > 8):
                                    m2 = sMask[(lane % 4 + 8, ms)]
                                if cutlass.const_expr(self.mask_words > 12):
                                    m3 = sMask[(lane % 4 + 12, ms)]
                            cute.arch.sync_warp()
                            if st < nb and lane % 4 == 0:
                                cute.arch.mbarrier_arrive(mask_empty + ms)
                                if scan.cta == 0:
                                    self._stamp(scan, sg, 6)
                            if lane == 0:
                                self._stamp_v3(scan, 10)
                            self._stamp_lbatch(scan, which, nbat, 1)
                            if lane == 0:
                                self._progress(scan.progress, scan.bidx, 8, steps + b0 + nb)
                            masks = [m0, m1, m2, m3]
                            # Attention rows of the scan row: its query rows, or its row pairs (one
                            # union list each, entries flagged by row). Lane a reserves attention
                            # row a's list slots for the batch, all rows in one round trip.
                            n_attn = self.mask_words // 4 // self.attn_mult
                            sink_word = False
                            if cutlass.const_expr(self.sink_keys > 0):
                                # This lane's word holds sink keys (step 0's first keys, CTA 0):
                                # they take the list's first slots and reserve none.
                                rel_s = st
                                if cutlass.const_expr(self.scan_newest_first):
                                    rel_s = cutlass.max(nb - 1 - st, 0)
                                sink_word = (st < nb) and (
                                    (2 * (lo + rel_s) + scan.cta) * self.scan_tile + 32 * (lane % 4)
                                    < self.sink_keys
                                )
                            totals = []
                            for a in cutlass.range_constexpr(n_attn):
                                mine = masks[a * self.attn_mult]
                                if cutlass.const_expr(self.attn_mult == 2):
                                    mine = mine | masks[a * 2 + 1]
                                if cutlass.const_expr(self.sink_keys > 0):
                                    if sink_word:
                                        mine = cutlass.Int32(0)
                                t = cutlass.Int32(cute.arch.popc(mine))
                                for d in cutlass.range_constexpr(5):
                                    t = t + cute.arch.shuffle_sync_bfly(t, offset=1 << d)
                                totals.append(t)
                            mytot = totals[0]
                            for a in cutlass.range_constexpr(1, n_attn):
                                if lane == a:
                                    mytot = totals[a]
                            base_l = cutlass.Int32(0)
                            if cutlass.const_expr(self.list_v2 and self.sink_keys > 0):
                                # The batch holding the row's sink keys publishes their count
                                # before its reservation counts its steps: a reader that sees
                                # all of the row's steps counted (its count final) sees it too,
                                # so every warp takes the same keys (count plus sinks).
                                if cute.arch.vote_ballot_sync(sink_word) != 0:
                                    if lane < n_attn:
                                        q_last = lane * self.attn_mult + self.attn_mult - 1
                                        st_global_i32(
                                            self._state_addr(
                                                scan.states_base, qrow0 + lane * self.attn_mult
                                            )
                                            + self.SINK_WORD * 4,
                                            cutlass.min(
                                                length - (self.scan_qn - 1 - q_last),
                                                cutlass.Int32(self.sink_keys),
                                            ),
                                        )
                                    fence_gpu()
                            if cutlass.const_expr(self.list_v2):
                                # The batch's slots and its steps in one add to the row's
                                # (count, steps) words (steps also when nothing is kept).
                                if lane < n_attn:
                                    state_l = self._state_addr(
                                        scan.states_base, qrow0 + lane * self.attn_mult
                                    )
                                    add = cutlass.Int64(nb) * cutlass.Int64(
                                        1 << 32
                                    ) + cutlass.Int64(mytot)
                                    if mytot > 0:
                                        base_l = cutlass.Int32(
                                            atom_add_u64_global(state_l, add)
                                            & cutlass.Int64(0xFFFFFFFF)
                                        )
                                    else:
                                        red_add_u64_global(state_l, add)
                                if cutlass.const_expr(self.list_v2_late_ns > 0):
                                    if base_l >= 0:
                                        t_late = globaltimer_lo()
                                        waited = cutlass.Int32(0)
                                        while waited < cutlass.Int32(self.list_v2_late_ns):
                                            nanosleep(cutlass.Int32(256))
                                            waited = globaltimer_lo() - t_late
                            elif lane < n_attn and mytot > 0:
                                base_l = atom_add_global(
                                    self._state_addr(
                                        scan.states_base, qrow0 + lane * self.attn_mult
                                    ),
                                    mytot,
                                )
                            if cutlass.const_expr(self.trace_tiles and self.v3_split):
                                # (Once the reservation returned.)
                                if lane == 0 and base_l >= 0:
                                    self._stamp_v3(scan, 11)
                            if cutlass.const_expr(self.trace_timing):
                                if base_l >= 0:
                                    self._stamp_lbatch(scan, which, nbat, 2)
                                self._stamp_lbatch(scan, which, nbat, 6, totals[0])
                            # This lane's word: keys 32 (lane % 4) .. + 31 of step st's tile, all on
                            # one page (pages hold 32 or 64 keys), whose KV-pool block it looks up.
                            # The ring's step st of the batch is pair step lo + rel.
                            rel = st
                            if cutlass.const_expr(self.scan_newest_first):
                                rel = cutlass.max(nb - 1 - st, 0)
                            key0 = (2 * (lo + rel) + scan.cta) * self.scan_tile + 32 * (lane % 4)
                            bp = 2 * ppt * rel + ppt * scan.cta + (32 * (lane % 4)) // self.idx_page
                            blk = cute.arch.shuffle_sync(blk_l[0], bp % 32)
                            for j in cutlass.range_constexpr(1, ppt // 2):
                                blk_j = cute.arch.shuffle_sync(blk_l[j], bp % 32)
                                if bp // 32 == j:
                                    blk = blk_j
                            entry0 = blk * self.page_size + key0 % self.page_size
                            if cutlass.const_expr(self.trace_timing):
                                if entry0 >= 0:
                                    self._stamp_lbatch(scan, which, nbat, 7)
                            for a in cutlass.range_constexpr(n_attn):
                                list_addr = self._list_addr(
                                    scan.lists_base, qrow0 + a * self.attn_mult
                                )
                                mine = masks[a * self.attn_mult]
                                if cutlass.const_expr(self.attn_mult == 2):
                                    mine = mine | masks[a * 2 + 1]
                                if cutlass.const_expr(self.sink_keys > 0):
                                    self._list_sinks(
                                        scan, qrow0 + a * self.attn_mult, list_addr, sink_word, mine,
                                        masks, a, entry0, key0, length,
                                    )  # fmt: skip
                                    if sink_word:
                                        mine = cutlass.Int32(0)
                                # Slot offsets: an exclusive scan of the words' counts in lane order.
                                n = cutlass.Int32(cute.arch.popc(mine))
                                incl = n
                                for d in cutlass.range_constexpr(5):
                                    up = cute.arch.shuffle_sync_up(incl, 1 << d)
                                    if lane >= (1 << d):
                                        incl += up
                                if totals[a] > 0:
                                    # Every lane writes its own word's kept keys, lowest first
                                    # (past the sink keys' slots).
                                    pos = cute.arch.shuffle_sync(base_l, a) + incl - n
                                    if cutlass.const_expr(self.sink_keys > 0):
                                        pos = pos + self.sink_keys
                                    w = mine
                                    while w != 0:
                                        bit = cutlass.Int32(cute.arch.popc((w & (-w)) - 1))
                                        if pos < self.list_cap:
                                            e = entry0 + bit
                                            if cutlass.const_expr(self.attn_mult == 2):
                                                for j in cutlass.range_constexpr(2):
                                                    e = e | (
                                                        ((masks[a * 2 + j] >> bit) & 1)
                                                        << (self.PAIR_BIT_0 + j)
                                                    )
                                            st_global_i32(list_addr + cutlass.Int64(pos) * 4, e)
                                        pos = pos + 1
                                        w = w & (w - 1)
                            if cutlass.const_expr(self.trace_timing):
                                cute.arch.sync_warp()
                                self._stamp_lbatch(scan, which, nbat, 3)
                            if cutlass.const_expr(self.seam):
                                # The batch is written: its reservation, released after its
                                # entries, in the word of its first step and CTA.
                                cute.arch.sync_warp()
                                if lane < n_attn and mytot > 0 and lo < self.PRIME_STEPS:
                                    red_add_release_global(
                                        self._state_addr(
                                            scan.states_base, qrow0 + lane * self.attn_mult
                                        )
                                        + (self.PRIME_SLOT0 + 2 * lo + scan.cta) * 4,
                                        (base_l << self.PRIME_SHIFT) | mytot,
                                    )
                            if cutlass.const_expr(self.refresh):
                                self._refresh_raise(scan, row, counts)
                            nbat = nbat + 1
                        # The item's entries are written: count its steps in every attention row
                        # (release orders the entries and the reservations before it; with
                        # list_v2 in word 2, its batches counted them in word 1).
                        cute.arch.sync_warp()
                        if lane == 0:
                            self._stamp_v3(scan, 12)
                            for a in cutlass.range_constexpr(
                                self.mask_words // 4 // self.attn_mult
                            ):
                                red_add_release_global(
                                    self._state_addr(scan.states_base, qrow0 + a * self.attn_mult)
                                    + (8 if self.list_v2 else 4),
                                    count,
                                )
                                self._row_event(scan.progress, qrow0 + a * self.attn_mult, 4)
                            self._stamp_v3(scan, 8)
                        self._stamp_lbatch(scan, which, nbat - 1, 4)
                # Free the item slot (the other list warp only read the item's step count).
                if kind == self.ITEM_MAIN:
                    steps = steps + count
                    seq = seq + 1
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(scan.w_empty + islot.index)
                islot.advance()
                if lane == 0:
                    self._progress(scan.progress, scan.bidx, 9, islot.count)

    # ----------------------------------------------------------------------------------------
    # Analytic gate (``analytic_gate``): each row's gate in the prologue.
    # ----------------------------------------------------------------------------------------
    # A row's gate from its request's record (floodgate_v3o_analytic.MomentState: the covariance
    # Sigma (bf16 [128, 128]) and mean mu of its folded index keys at this layer) and its rescaled
    # index queries / weights (rq / rw: the scan's score units): one pair MMA D = Q Sigma (tcgen05
    # kind::f16, cta_group::2, M 128: both CTAs' A hold the row's queries as bf16, each CTA's B 64
    # dims of Sigma, so each CTA holds all of D), then per head m_h = q_h . mu, C_hh = q_h . D_h
    # and the rectified-Gaussian moments, u = sum_h alpha_h q_h, u Sigma u = sum_h alpha_h (D_h .
    # u), the score's mean / sd and the fit (floodgate_v3o_analytic.moment_gate). The gate warps
    # are the first softmax warpgroup (a scoring group, idle until the first scan stage lands):
    # each CTA's warp 0 issues its 64 dims of Sigma's TMA, the leader's the MMA.
    GATE_BAR_ID = 12
    # The gate warps: one per TMEM lane quarter (``analytic_gate_warps`` 8: two per quarter, each
    # taking half of a lane's columns).
    GATE_WARPS = 4
    # A's rows per CTA (the index heads, the rest zero): the pair MMA's M is twice this.
    GATE_ROWS = 64
    # Rows of at most this many keys keep every key (no gate).
    GATE_DENSE = DENSE
    # Shared memory (idle until attention in a scanning pair): A and B (bf16 [64, 128] each) in
    # the query latent buffer, small arrays in the query rope buffer (byte offsets); barriers,
    # then the rows' gate words of ``analytic_gate_all`` with ``analytic_gate_use``, after the
    # scan's control words in K2's P buffer (the scoring warps read those words through the scan,
    # while a K loader's early query may already fill the rope buffer).
    GATE_B_OFF = 16384
    # Barriers (8 bytes each): B landed (each CTA; its expect-tx arrival), A and B in (leader; one
    # arrival per CTA), D ready (each CTA; the MMA's commit), the pair's gates done (leader; one
    # arrival per CTA), this CTA's gate buffers free (each CTA), peer partial sums (sketch_gate).
    GATE_BAR_B, GATE_BAR_A, GATE_BAR_ACC, GATE_BAR_DONE, GATE_BAR_FREE, GATE_BAR_PEER = 0, 1, 2, 3, 4, 5
    GATE_BARS = 5
    # Sketch gate small-smem byte offsets inside smem_q_rope (total 768 B <= 4 KB):
    SKETCH_W_OFF = 0
    SKETCH_PART_OFF = 512
    SKETCH_PEER_OFF = 640
    SKETCH_HIST_OFF = 704
    SKETCH_SMALL_BYTES = 768
    GATE_MU_OFF = 0
    # Each head's C_hh / m_h parts, later (in the same words) u's partial sums.
    GATE_PART_OFF = GATE_MU_OFF + 512
    GATE_U_OFF = GATE_PART_OFF
    GATE_ALPHA_OFF = GATE_PART_OFF + 2 * 4 * 32 * GATE_WARPS
    GATE_RED_OFF = GATE_ALPHA_OFF + 256
    GATE_FIT_OFF = GATE_RED_OFF + 16 * GATE_WARPS
    # The record's and layer's fit inputs (words): the layer's GATE_COEFS coefficients
    # (floodgate_v3o_analytic's C_* columns), then the record's GATE_HIST_WORDS hist words (z1,
    # z2, shapes, the padding flag; with ``analytic_gate_rms`` also its sigma^2 word) and the
    # folded keys.
    GATE_PARAM_OFF = GATE_FIT_OFF + 32
    GATE_COEFS = 26
    # With ``analytic_gate_rms``: the rms margin's columns too (k, its weight, start sigma, floor).
    GATE_RMS_COEFS = 30
    GATE_HIST_WORDS = 4
    GATE_PARAM_WORDS = GATE_COEFS + GATE_HIST_WORDS + 1
    GATE_SMALL_BYTES = GATE_PARAM_OFF + 128
    # ``analytic_gate_all`` with ``analytic_gate_use``: the rows' gate and second gate words (8
    # bytes per row) after the barriers.
    GATE_SLOTS = 16
    # A row's published gate and second gate words (``analytic_gate_use`` without
    # ``analytic_gate_all``; 8-byte aligned).
    GATE_WORD = 16
    # Trace rows (``_stamp_phase``, the pair's first gate row): Sigma's TMA issued, A written,
    # the MMA issued (leader), D ready, the gate; with ``analytic_gate_use`` a scoring group's
    # first item's gate in hand (GATE_USE_STAMP + 20 group).
    GATE_STAMP = 2300
    GATE_USE_STAMP = 2040

    @staticmethod
    def gate_layouts():
        """The analytic gate's pair MMA (A the row's queries as bf16 [64, 128] per CTA, B 64 dims
        of Sigma per CTA, fp32 D), its operands' shared-memory layouts and B's TMA view (one
        64 x 128 box per CTA)."""
        m = 2 * FloodgateFusedDecodeFP8.GATE_ROWS
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K, cutlass.Float32,
            tcgen05.CtaGroup.TWO, (m, 128),
        )  # fmt: skip
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (m, 128, 128), BFloat16, 1)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, (m, 128, 128), BFloat16, 1)
        b_tma_view = sm100_utils.make_smem_layout(OperandMajorMode.K, (64, 128), BFloat16, 1)
        b_tma_view = cute.select(cute.tiled_divide(b_tma_view, (64, 128)), mode=[0, 1, 3])
        return tiled_mma, a_layout, b_layout, b_tma_view























    # ----------------------------------------------------------------------------------------
    # K loader: the row's finished list.
    # ----------------------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------
    # Fused RoPE (``fuse_rope``).
    # ----------------------------------------------------------------------------------------
    # Rope warps: 0-7, 10-11 (the list warps, idle until a scan item is scored) and 12-15.
    ROPE_WARPS = 14
    # ``role_layout``: warps per CTA, and the register counts of its softmax warps and of the
    # fifth warp group (the scan's loader, MMA issue and list work; one idle warp).
    # ``scan_queue``: the CTA's queue of kept ids, in the P buffer between the scan's control
    # words and the attention's P ring (byte offsets; the peer reads it through
    # ``shared::cluster``). Control words (int32): 0 ``tail`` = ids enqueued, 1 ``steps`` = the
    # CTA's pair steps published (both stored as one 64-bit word), 2 ``head`` = ids released
    # and 3 ``step_head`` = steps consumed (both the reader's), 4-11 the units' records
    # (``Q_UNIT_CLOSED | (r % 128) << Q_UNIT_SHIFT | ids`` of the unit of row ``r`` in word
    # ``4 + r % 8``, stored after the unit's last publication; a record that does not name the
    # row is an older unit's), 12 the CTA's scan is over. ``Q_CNT``: a byte per step, its ids.
    # ``Q_RING``: the ids (KV-pool rows), in step order and key order inside a step; id ``k``
    # of the launch in slot ``k % Q_IDS`` (``Q_IDS``: the kernel's ``queue_ids``; 1536 fills
    # the P buffer up to the P ring).
    Q_CTL = 1024
    Q_CNT = 1280
    Q_RING = 2048
    Q_IDS = 512
    Q_STEPS = 256
    Q_UNITS = 8
    Q_HEAD_W = 2
    Q_STEP_HEAD_W = 3
    Q_UNIT_W = 4
    Q_CLOSED_W = 12
    # ``concurrent``: the launch's tiles the K loader has formed (the attention's own word).
    Q_TILES_W = 13
    Q_UNIT_CLOSED = 1 << 31
    Q_UNIT_SHIFT = 24
    # Steps the scoring may be ahead of the queue's writer.
    Q_AHEAD = 4
    # The writer's own words below the ring: the current item's block ids (32 int32) and the
    # slot of unkept keys' stores.
    Q_BLK = 1536
    Q_TRASH = 1664
    # ``scan_queue_test``: the test reader's dump in the progress buffer (int32 offsets): per CTA
    # ``Q_DUMP_CTA`` words from ``Q_DUMP0``: tail, steps, the unit records (from word 2), the
    # steps' counts (from ``Q_DUMP_CNT``) and the ids in pop order (from ``Q_DUMP_IDS``).
    Q_DUMP0 = 4096
    Q_DUMP_CTA = 8192
    Q_DUMP_CNT = 16
    Q_DUMP_IDS = 1040
    ROLE_WARPS = 20
    ROLE_SCAN_REGS = 64
    # Its softmax warps' count by the correction warps' count (both plans fill the pool).
    ROLE_SOFTMAX_REGS = {152: 104, 160: 96}
    # Rope / KV vectors per thread whose positions, cos / sin and block are read before the
    # kernel's dependency wait, and query-latent vectors per batch.
    ROPE_PREP = 2
    ROPE_BATCH = 8

    @cute.jit
    def _rope_thread(self, warp_idx, tidx) -> cutlass.Int32:
        """This thread's index among the CTA's rope warps' threads."""
        return tidx - 64 * cutlass.Int32(warp_idx >= 10)

    @cute.jit
    def _rope_vec(self, scan: SimpleNamespace, rope: SimpleNamespace, j, nr):
        """Rope / KV vector ``j`` (query rope vectors first: 8 per query row, then 72 per KV
        row, as ``rope_quant_append`` lays out a 576-byte row in 16-byte bf16 vectors): its
        row, column vector, token, position, the cos / sin pairs of its 4 element pairs and its
        KV block. Reads only the step's lengths, block table and RoPE table, and nothing for
        ``j >= nr`` (no such vector)."""
        heads = self.num_heads // self.attn_mult
        n = self.rows_per_request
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
        # Rows of this CTA's tokens from ``rope.tok0`` on (KV vectors: g = tok).
        g = g + rope.tok0 * heads
        tok = tok + rope.tok0
        if j >= nqr:
            g = tok
        ok = cutlass.Int32(j < nr)
        pos = ld_s32_if(rope.kvl + cutlass.Int64(tok // n) * 4, ok) - n + tok % n
        d0 = (v % 8) * 8
        cs_row = rope.cs + cutlass.Int64(pos) * (2 * self.rope_dim * 4)
        bt = scan.mMlaBT
        entry = ld_s32_if(
            bt.iterator.toint()
            + (cutlass.Int64(self._request(tok)) * bt.stride[0] + pos // self.page_size) * 4,
            ok * cutlass.Int32(j >= nqr),
        )
        return SimpleNamespace(
            j=j, kv=j >= nqr, g=g, v=v, tok=tok, pos=pos, d0=d0,
            cs=[ld_f32x2_if(cs_row + (d0 // 2 + e) * 8, ok) for e in range(4)],
            blk=entry * scan.mla_block_scale + scan.mla_block_offset,
        )  # fmt: skip

    @cute.jit
    def _rope_prep(self, scan: SimpleNamespace, rope: SimpleNamespace, k: cutlass.Int32):
        """Before the dependency wait: the first ``ROPE_PREP`` rope / KV vectors of rope
        thread ``k`` (``_rope_vec``; none without ``rope_qkv``)."""
        heads = self.num_heads // self.attn_mult
        nr = rope.tokens * (heads * self.rope_dim + self.latent_dim + self.rope_dim) // 8
        return [
            self._rope_vec(scan, rope, rope.base + k + b * rope.stride, nr)
            for b in range(self.ROPE_PREP if self.rope_qkv else 0)
        ]

    @cute.jit
    def _rope_store(self, scan: SimpleNamespace, rope: SimpleNamespace, it, w, nr):
        """Convert rope / KV vector ``it`` (bf16 words ``w``) to 8 e4m3 bytes and store them
        (unless it is past the last one, ``nr``)."""
        row_bytes = self.latent_dim + self.rope_dim
        q0 = cvt_e4m3x4(bf16_lo(w[0]), bf16_hi(w[0]), bf16_lo(w[1]), bf16_hi(w[1]))
        q1 = cvt_e4m3x4(bf16_lo(w[2]), bf16_hi(w[2]), bf16_lo(w[3]), bf16_hi(w[3]))
        if it.v >= self.latent_dim // 8:
            r = [
                rope_pair_bf16(bf16_lo(w[e]), bf16_hi(w[e]), it.cs[e][0], it.cs[e][1])
                for e in range(4)
            ]
            q0 = cvt_e4m3x4(bf16_lo(r[0]), bf16_hi(r[0]), bf16_lo(r[1]), bf16_hi(r[1]))
            q1 = cvt_e4m3x4(bf16_lo(r[2]), bf16_hi(r[2]), bf16_lo(r[3]), bf16_hi(r[3]))
        dst = rope.q + cutlass.Int64(it.g) * row_bytes + it.v * 8
        if it.kv:
            pool_row = cutlass.Int64(it.blk) * self.page_size + it.pos % self.page_size
            dst = rope.kv + pool_row * row_bytes + it.v * 8
        if it.j < nr:
            st_global_v2(dst, q0, q1)

    @cute.jit
    def _rope_src(self, rope: SimpleNamespace, it) -> cutlass.Int64:
        """Address of rope / KV vector ``it``'s 8 bf16 inputs."""
        heads = self.num_heads // self.attn_mult
        head = it.g - it.tok * heads
        src = (
            rope.qpe
            + (cutlass.Int64(it.tok) * rope.qpe_st + cutlass.Int64(head) * rope.qpe_sh + it.d0) * 2
        )
        if it.kv:
            src = rope.lat + cutlass.Int64(it.tok) * rope.lat_st * 2 + it.v * 16
        return src

    @cute.jit
    def _rope_latent_loads(self, rope: SimpleNamespace, i, stride, nl):
        """The bf16 words of query-latent vectors ``i + b stride`` (``b < ROPE_BATCH``; zeros
        past the last one, ``nl``)."""
        row_bytes = self.latent_dim + self.rope_dim
        lat_vecs = self.latent_dim // 8
        ws = []
        for b in cutlass.range_constexpr(self.ROPE_BATCH):
            jl = i + b * stride
            g = jl // lat_vecs + rope.tok0 * (self.num_heads // self.attn_mult)
            ws.append(
                ld_v4_if(
                    rope.fq + (cutlass.Int64(g) * row_bytes + (jl % lat_vecs) * 8) * 2,
                    cutlass.Int32(jl < nl),
                )
            )
        return ws

    @cute.jit
    def _rope_latent_stores(self, rope: SimpleNamespace, i, stride, nl, ws):
        """Store :meth:`_rope_latent_loads`' vectors as e4m3 (those past ``nl`` not)."""
        row_bytes = self.latent_dim + self.rope_dim
        lat_vecs = self.latent_dim // 8
        for b in cutlass.range_constexpr(self.ROPE_BATCH):
            jl = i + b * stride
            g = jl // lat_vecs + rope.tok0 * (self.num_heads // self.attn_mult)
            w = ws[b]
            if jl < nl:
                st_global_v2(
                    rope.q + cutlass.Int64(g) * row_bytes + (jl % lat_vecs) * 8,
                    cvt_e4m3x4(bf16_lo(w[0]), bf16_hi(w[0]), bf16_lo(w[1]), bf16_hi(w[1])),
                    cvt_e4m3x4(bf16_lo(w[2]), bf16_hi(w[2]), bf16_lo(w[3]), bf16_hi(w[3])),
                )

    @cute.jit
    def _rope_work(self, scan: SimpleNamespace, rope: SimpleNamespace, k: cutlass.Int32, prep):
        """Rope thread ``k``'s share of ``rope_quant_append`` (after the dependency wait): its
        rope / KV vectors (``rope_qkv``: ``prep``, then any left), then (``rope_latent``) its
        query-latent vectors (64 per query row, converted only), then the warp counts itself done
        (release)."""
        heads = self.num_heads // self.attn_mult
        row_bytes = self.latent_dim + self.rope_dim
        lat_vecs = self.latent_dim // 8
        nr = rope.tokens * (heads * self.rope_dim + row_bytes) // 8
        nl = rope.tokens * heads * lat_vecs
        t = rope.base + k
        stride = rope.stride
        ws = [ld_v4_if(self._rope_src(rope, it), cutlass.Int32(it.j < nr)) for it in prep]
        if cutlass.const_expr(self.rope_latent):
            # The first latent batch's loads go out with the rope vectors'.
            lw = self._rope_latent_loads(rope, t, stride, nl)
        if cutlass.const_expr(self.rope_qkv):
            for b in cutlass.range_constexpr(self.ROPE_PREP):
                self._rope_store(scan, rope, prep[b], ws[b], nr)
            # Rope / KV vectors past the prepared ones (many rows only).
            jr = t + self.ROPE_PREP * stride
            while jr < nr:
                it = self._rope_vec(scan, rope, jr, nr)
                self._rope_store(scan, rope, it, ld_global_v4(self._rope_src(rope, it)), nr)
                jr = jr + stride
        if cutlass.const_expr(self.rope_latent):
            self._rope_latent_stores(rope, t, stride, nl, lw)
            i = t + self.ROPE_BATCH * stride
            while i < nl:
                self._rope_latent_stores(
                    rope, i, stride, nl, self._rope_latent_loads(rope, i, stride, nl)
                )
                i = i + self.ROPE_BATCH * stride
        self._rope_done(scan, k)

    @cute.jit
    def _rope_done(self, scan: SimpleNamespace, k: cutlass.Int32):
        """One release per CTA once all its rope warps stored (each thread first orders its
        stores before later async-proxy reads: the attention's query TMA). Row clusters write
        their own row's queries and KV row only: the cluster barrier before the attention
        orders them."""
        fence_proxy_async_global()
        if cutlass.const_expr(self.row_clusters):
            return
        if cutlass.const_expr(self.trace_tiles):
            # Rope warps' phases: 2400 / 2460 the first scoring group's warp 4 / warp 0 done with
            # their RoPE (before the barrier), 2480 warp 0 past the barrier.
            w = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if w == 4:
                self._stamp_phase(scan, 2400)
            if w == 0:
                self._stamp_phase(scan, 2460)
        cute.arch.barrier(
            barrier_id=self.rope_barrier_id,
            number_of_threads=self.ROPE_WARPS * self.threads_per_warp,
        )
        if cutlass.const_expr(self.trace_tiles):
            if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0:
                self._stamp_phase(scan, 2480)
        if k == 0:
            red_add_release_global(
                self._state_addr(scan.states_base, 0) + ROPE_DONE_WORD * 4, cutlass.Int32(1)
            )

    @cute.jit
    def _rope_wait(self, states_base: cutlass.Int64, target=None):
        """Wait until every CTA's rope warps are done (by the scan's loader once it issued its
        loads, before it turns to the attention's query TMAs and key gathers): lane 0 acquires
        their count (``target``: the CTAs with a RoPE share, by default all)."""
        if cutlass.const_expr(target is None):
            target = cute.arch.grid_dim()[0]
        if cute.arch.lane_idx() == 0:
            addr = self._state_addr(states_base, 0) + ROPE_DONE_WORD * 4
            while ld_acquire_gpu(addr) < target:
                nanosleep(cutlass.Int32(32))
        cute.arch.sync_warp()

    @cute.jit
    def _v_copy(self, p: SimpleNamespace, k_full_state, v_state):
        """Once K stage ``k_full_state`` has landed and V stage ``v_state`` is free, copy this
        CTA's two V blocks of it into its own V stage and its peer's (K2's load_tma_v, without
        waiting for them to land)."""
        load_k_pipeline = p.load_k_pipeline
        load_v_pipeline = p.load_v_pipeline
        blk_bytes = (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        cta_v = cute.arch.block_idx_in_cluster() % 2
        peer = cute.arch.block_idx_in_cluster() ^ 1
        load_k_pipeline.sync_object_full.wait(k_full_state.index, k_full_state.phase)
        load_v_pipeline.producer_acquire(v_state)
        # arrive_and_expect_tx for the four incoming blocks (elects its own thread).
        load_v_pipeline.producer_commit(v_state)
        with cute.arch.elect_one():
            # The K stage was written by cp.async (generic proxy); bulk copies read it through
            # the async proxy.
            cute.arch.fence_view_async_shared()
            mbar = cutlass.Int32(load_v_pipeline.producer_get_barrier(v_state).toint())
            peer_mbar = map_shared_rank(mbar, peer)
            k_stage_addr = p.sKC_addr + (self.iterations_qk_latent * k_full_state.index * blk_bytes)
            for j in cutlass.range_constexpr(self.iterations_pv_n):
                v_blk = j + self.iterations_pv_n * (cta_v + self.iterations_pv_k * v_state.index)
                dst = p.sVC_addr + v_blk * blk_bytes
                bulk_copy_s2s(dst, k_stage_addr + (2 * j + cta_v) * blk_bytes, blk_bytes, mbar)
                bulk_copy_s2s(
                    map_shared_rank(dst, peer),
                    k_stage_addr + (2 * j + 1 - cta_v) * blk_bytes,
                    blk_bytes,
                    peer_mbar,
                )
        k_full_state.advance()
        v_state.advance()
        return k_full_state, v_state

    @cute.jit
    def _k_release(self, p: SimpleNamespace, k_state, v_full_state):
        """Once this CTA's V stage ``v_full_state`` has landed (the copies out of this K stage
        into it and the peer's copies into it are done), free K stage ``k_state`` here and in the
        peer."""
        peer = cute.arch.block_idx_in_cluster() ^ 1
        p.load_v_pipeline.sync_object_full.wait(v_full_state.index, v_full_state.phase)
        with cute.arch.elect_one():
            k_empty = p.load_k_pipeline.sync_object_empty.get_barrier(k_state.index)
            cute.arch.mbarrier_arrive(k_empty)
            cute.arch.mbarrier_arrive(k_empty, peer_cta_rank_in_cluster=peer)
        k_state.advance()
        v_full_state.advance()
        return k_state, v_full_state

    @cute.jit
    def _v_copy_after_release(self, p, k_full_state, v_state, k_rel, v_full_state, nv, nr):
        """V copies of tile ``nv``, after freeing the K stages of the tiles up to ``nv - 2``:
        their V stage is the one tile ``nv`` reuses, and waiting for its phase once a later
        phase has completed would alias the barrier's parity."""
        while nr + 2 <= nv:
            k_rel, v_full_state = self._k_release(p, k_rel, v_full_state)
            nr = nr + 1
        k_full_state, v_state = self._v_copy(p, k_full_state, v_state)
        return k_full_state, v_state, k_rel, v_full_state, nv + 1, nr

    @cute.jit
    def load_k_upper_and_v(
        self,
        p: SimpleNamespace,
        rows: SimpleNamespace,
        split_kv,
        cache_seqs,
        tile_sched,
        work_tile,
        v_state: pipeline.PipelineState,
        k_full_state: pipeline.PipelineState,
        v_full_state: pipeline.PipelineState,
    ):
        """The V warp with ``split_k_loader``: for each K tile this CTA attends to (all work
        units in order) it frees the stage of the tile three back, copies keys [32, 64) of
        this CTA's half (lane ``l`` key 32 + l, entries read two tiles ahead), and issues the V
        copies of the tile two back; the last tiles' V copies and frees follow the loop. Its
        position in the K ring is its own (``k_prod``), the frees' (``k_rel``) and the V copies'
        (``k_full_state``) lag it."""
        load_k_pipeline = p.load_k_pipeline
        if cutlass.const_expr(self.rope_kv_wait):
            # A row's own key is the KV row the RoPE appends (in any CTA).
            self._rope_wait(p.states_base)
        k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_k_stage)
        k_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_k_stage)
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        seq = cutlass.Int32(0)
        nv = cutlass.Int32(0)
        nr = cutlass.Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, _, _, _, _ = self._row_k_tile_count(
                rows, split_kv, cache_seqs, blk_coord, tile_sched
            )
            row = blk_coord[2] * self.attn_mult
            total = self._row_count(p.states_base, row)
            list_addr = self._list_addr(p.lists_base, row)
            pos = k_index * tile_n + p.cta * self.half_tile + 32 + lane
            e0 = self._list_entry(list_addr, pos, total)
            e1 = self._list_entry(list_addr, pos + tile_n, total)
            t = cutlass.Int32(0)
            while t < k_tile_count:
                e2 = self._list_entry(list_addr, pos + (t + 2) * tile_n, total)
                # Free the stage of the tile three back (its V copies have been issued).
                while nr + 3 <= seq:
                    k_rel, v_full_state = self._k_release(p, k_rel, v_full_state)
                    nr = nr + 1
                load_k_pipeline.producer_acquire(k_prod)
                self.copy_k_rows(
                    p.kv_base, p.sKC_addr, p.sKR_addr, k_prod.index, self._pool_row(e0), 1
                )
                load_k_pipeline.producer_commit(k_prod)
                k_prod.advance()

                # V copies: the tile two back's for sure, the tile one back's if it has landed
                # (waiting for it would hold back the next gather).
                while nv + 2 <= seq:
                    k_full_state, v_state, k_rel, v_full_state, nv, nr = self._v_copy_after_release(
                        p, k_full_state, v_state, k_rel, v_full_state, nv, nr
                    )
                ready = cutlass.Int32(0)
                if nv < seq:
                    ready = cutlass.Int32(load_k_pipeline.consumer_try_wait(k_full_state))
                while nv + 1 <= seq - 1 + ready and nv < seq:
                    k_full_state, v_state, k_rel, v_full_state, nv, nr = self._v_copy_after_release(
                        p, k_full_state, v_state, k_rel, v_full_state, nv, nr
                    )
                seq = seq + 1
                t = t + 1
                e0 = e1
                e1 = e2
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        while nv < seq:
            k_full_state, v_state, k_rel, v_full_state, nv, nr = self._v_copy_after_release(
                p, k_full_state, v_state, k_rel, v_full_state, nv, nr
            )
        while nr < seq:
            k_rel, v_full_state = self._k_release(p, k_rel, v_full_state)
            nr = nr + 1
        return v_state

    def _cp_async_umma_pipeline(
        self, mbar_ptr, cta_layout_vmnk, num_stages
    ) -> pipeline.PipelineAsyncUmma:
        """A stage pipeline with ``v_gather``: one warp's ``cp.async`` (32 ``noinc`` arrivals on
        each CTA's full barrier) feeding 2-CTA UMMA, freed by the MMA's commit (multicast to both
        CTAs)."""
        producer = (
            pipeline.PipelineOp.AsyncLoad,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
        )
        consumer = (
            pipeline.PipelineOp.TCGen05Mma,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        )
        return pipeline.PipelineAsyncUmma(
            pipeline.MbarrierArray(mbar_ptr, num_stages, producer),
            pipeline.MbarrierArray(mbar_ptr + num_stages, num_stages, consumer),
            num_stages,
            None,
            pipeline.PipelineAsyncUmma._compute_peer_cta_mask(cta_layout_vmnk),
            tcgen05.CtaGroup.TWO,
        )

    @cute.jit
    def copy_v_rows(
        self, kv_base: cutlass.Int64, sVC_addr: cutlass.Int32, stage: cutlass.Int32, rows: tuple
    ):
        """Gather V stage ``stage`` of this CTA: dims ``128 (2 j + cta)`` onwards (``j`` <
        ``iterations_pv_n``) of the tile's 128 keys, into V block ``(j, h)`` for keys ``64 h +
        [0, 64)`` (the 64 x 128 SW128 layout of a K latent block). ``rows`` holds the row ids of
        keys ``l``, ``l + 32``, ``l + 64`` and ``l + 96`` for lane ``l``. Four keys per
        instruction, eight lanes per key, as :meth:`copy_k_rows`."""
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        cta = cute.arch.block_idx_in_cluster() % 2
        unit = lane % 8
        sub = lane // 8
        for h in cutlass.range_constexpr(self.iterations_pv_k):
            for g in cutlass.range_constexpr(keys // 4):
                # Key 4 g + sub of the half is lane (4 g + sub) % 32 of rows[2 h + g // 8].
                r, nbytes = self._row_or_zero_fill(
                    cute.arch.shuffle_sync(rows[2 * h + g // 8], (4 * g + sub) % 32)
                )
                kk = 4 * g + sub
                src = kv_base + cutlass.Int64(r) * row_bytes + (cta * lat_cols + unit * 16)
                dst = sVC_addr + kk * lat_cols + (unit ^ (kk % 8)) * 16
                for j in cutlass.range_constexpr(self.iterations_pv_n):
                    v_blk = j + self.iterations_pv_n * (h + self.iterations_pv_k * stage)
                    cp_async_16_zfill(dst + v_blk * blk_bytes, src + 2 * j * lat_cols, nbytes)

    @cute.jit
    def gather_v(
        self,
        p: SimpleNamespace,
        rows: SimpleNamespace,
        split_kv,
        cache_seqs,
        tile_sched,
        work_tile,
        v_state: pipeline.PipelineState,
    ):
        """The V warp with ``v_gather``: for every K tile this CTA attends to (all work units in
        order), once its V stage is free, gather the tile's V (:meth:`copy_v_rows`) from the
        row's list (entries read two tiles ahead, as the K loader does)."""
        load_v_pipeline = p.load_v_pipeline
        if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
            # A row's own key is the KV row the RoPE appends (in any CTA).
            self._rope_wait(p.states_base)
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, _, _, _, _ = self._row_k_tile_count(
                rows, split_kv, cache_seqs, blk_coord, tile_sched
            )
            row = blk_coord[2] * self.attn_mult
            total = self._row_count(p.states_base, row)
            list_addr = self._list_addr(p.lists_base, row)
            pos = k_index * tile_n + lane
            r0 = self._list_entry(list_addr, pos, total)
            r1 = self._list_entry(list_addr, pos + 32, total)
            r2 = self._list_entry(list_addr, pos + 64, total)
            r3 = self._list_entry(list_addr, pos + 96, total)
            pos = pos + tile_n
            n0 = self._list_entry(list_addr, pos, total)
            n1 = self._list_entry(list_addr, pos + 32, total)
            n2 = self._list_entry(list_addr, pos + 64, total)
            n3 = self._list_entry(list_addr, pos + 96, total)
            stamps = SimpleNamespace(tile_trace=p.tile_trace, tile_base=tbase)
            t = cutlass.Int32(0)
            while t < k_tile_count:
                pos = pos + tile_n
                m0 = cutlass.Int32(-1)
                m1 = cutlass.Int32(-1)
                m2 = cutlass.Int32(-1)
                m3 = cutlass.Int32(-1)
                if t + 2 < k_tile_count:
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                    m2 = self._list_entry(list_addr, pos + 64, total)
                    m3 = self._list_entry(list_addr, pos + 96, total)
                load_v_pipeline.producer_acquire(v_state)
                self._tile_stamp(stamps, t, 19)
                self.copy_v_rows(
                    p.kv_base,
                    p.sVC_addr,
                    v_state.index,
                    (
                        self._pool_row(r0),
                        self._pool_row(r1),
                        self._pool_row(r2),
                        self._pool_row(r3),
                    ),
                )
                load_v_pipeline.producer_commit(v_state)
                self._tile_stamp(stamps, t, 20)
                if cutlass.const_expr(self.trace_tiles):
                    # The previous tile's V landed (by now; a parity wait, nothing consumed).
                    if t > 0:
                        prev = v_state.clone()
                        prev.reverse()
                        # A producer state's phase is the full barrier's parity flipped.
                        load_v_pipeline.sync_object_full.wait(prev.index, prev.phase ^ 1)
                        self._tile_stamp(stamps, t - 1, 18)
                v_state.advance()
                t = t + 1
                r0 = n0
                r1 = n1
                r2 = n2
                r3 = n3
                n0 = m0
                n1 = m1
                n2 = m2
                n3 = m3
            if cutlass.const_expr(self.trace_tiles):
                tbase = tbase + k_tile_count
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    @cute.jit
    def copy_peer_v(
        self, kv_base: cutlass.Int64, stage_lat: cutlass.Int32, rows: tuple, cta: cutlass.Int32
    ):
        """``kv_inplace``: gather the peer's 64 keys' latent blocks ``cta`` and ``2 + cta`` (this
        CTA's dims of V) into blocks ``1 - cta`` and ``3 - cta`` of the K stage at ``stage_lat``,
        in the K blocks' 64 x 128 SW128 layout. ``rows`` holds the pool rows of the peer's keys
        ``l`` and ``l + 32`` for lane ``l``; four keys per instruction, eight lanes per key, as
        :meth:`copy_k_rows`."""
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        unit = lane % 8
        sub = lane // 8
        for half in cutlass.range_constexpr(keys // 32):
            for g in cutlass.range_constexpr(8):
                r, nbytes = self._row_or_zero_fill(cute.arch.shuffle_sync(rows[half], 4 * g + sub))
                kk = 32 * half + 4 * g + sub
                src = kv_base + cutlass.Int64(r) * row_bytes + (cta * lat_cols + unit * 16)
                dst = stage_lat + (1 - cta) * blk_bytes + kk * lat_cols + (unit ^ (kk % 8)) * 16
                for j in cutlass.range_constexpr(2):
                    cp_async_16_zfill(dst + 2 * j * blk_bytes, src + 2 * j * lat_cols, nbytes)

    @cute.jit
    def gather_peer_v(
        self,
        p: SimpleNamespace,
        rows: SimpleNamespace,
        split_kv,
        cache_seqs,
        tile_sched,
        work_tile,
        v_state: pipeline.PipelineState,
        dry=None,
    ):
        """The V warp with ``kv_inplace``: for every K tile this CTA attends to (all work units
        in order), once the tile's QK MMA is done (the V pipeline's empty barrier of its K stage),
        gather the peer's keys' blocks of this CTA's dims into the stage's dead blocks
        (:meth:`copy_peer_v`; entries read two tiles ahead, as the K loader does) and arrive on
        the stage's V full barrier. ``dry`` (``code_warmup``) 1: the rehearsal unit, every key
        masked (zero-filled, nothing read), without the RoPE wait."""
        if cutlass.const_expr(self.tile_desc):
            return self._gather_peer_v_desc(p, tile_sched, work_tile, v_state)
        load_v_pipeline = p.load_v_pipeline
        if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
            # A row's own key is the KV row the RoPE appends (in any CTA with a RoPE share).
            if cutlass.const_expr(dry is None):
                self._rope_wait(p.states_base)
            else:
                if dry == 0:
                    self._rope_wait(p.states_base, p.rope_ctas)
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = cutlass.Int32(cute.arch.block_idx_in_cluster() % 2)
        # Raw barrier pointer: the QK MMA's commit of each K stage.
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        stamps = SimpleNamespace(tile_trace=p.tile_trace, tile_base=0)
        seq = cutlass.Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, _, _, _, _ = self._row_k_tile_count(
                rows, split_kv, cache_seqs, blk_coord, tile_sched, self.ATTN_SLOW_POLL_NS, dry=dry
            )
            row = blk_coord[2] * self.attn_mult
            # (Not in a branch of its own: the roles' unit loops must not rebind ``rows``.)
            total = self._row_total(rows, blk_coord[2])
            if cutlass.const_expr(dry is not None):
                if dry != 0:
                    total = cutlass.Int32(0)
            list_addr = self._list_addr(p.lists_base, row)
            # The peer's keys of tile k: 128 k + 64 (1 - cta) + [0, 64); lane l keys l, l + 32.
            pos = k_index * tile_n + (1 - cta) * self.half_tile + lane
            r0 = self._list_entry(list_addr, pos, total)
            r1 = self._list_entry(list_addr, pos + 32, total)
            pos = pos + tile_n
            n0 = self._list_entry(list_addr, pos, total)
            n1 = self._list_entry(list_addr, pos + 32, total)
            if cutlass.const_expr(self.list_v2):
                r0, r1, n0, n1 = self._entries_ready(list_addr, pos - tile_n, total, r0, r1, n0, n1)
                if cutlass.const_expr(not self.list_v2_tile_checks):
                    if k_tile_count > 2:
                        self._written_wait(p.states_base, row)
            t = cutlass.Int32(0)
            while t < k_tile_count:
                pos = pos + tile_n
                m0 = cutlass.Int32(-1)
                m1 = cutlass.Int32(-1)
                if t + 2 < k_tile_count:
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                if cutlass.const_expr(self.list_v2_tile_checks):
                    if t >= 2:
                        r0, r1 = self._tile_entries_ready(
                            list_addr, pos - 2 * tile_n, total, r0, r1
                        )
                stage = v_state.index
                self._tile_stamp(stamps, seq, 5, ext=True)
                cute.arch.mbarrier_wait(qk_done0 + stage, (seq // self.load_k_stage) % 2)
                self._tile_stamp(stamps, seq, 18)
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(
                    p.kv_base, stage_lat, (self._pool_row(r0), self._pool_row(r1)), cta
                )
                load_v_pipeline.producer_commit(v_state)
                self._tile_stamp(stamps, seq, 19)
                v_state.advance()
                seq = seq + 1
                t = t + 1
                r0 = n0
                r1 = n1
                n0 = m0
                n1 = m1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    def _desc_word0(self) -> int:
        """``tile_desc``: the first ``sk_share`` word of its two rings (the unit words', then
        the descriptors'): past the stream-K share's words."""
        return self.SK_SHARE_WORDS if self.stream_k else 0

    @cute.jit
    def _unit_word(self, seq, row) -> cutlass.Int32:
        """``tile_desc``: the unit word of the unit whose first tile has number ``seq``,
        attention row ``row``, once the K loader has published it (lane 0 polls shared memory,
        then broadcasts)."""
        w = cutlass.Int32(0)
        if cute.arch.lane_idx() == 0:
            word = self._desc_base + ((seq & (self.TILE_DESC_RING - 1)) - self.TILE_DESC_WORD) * 4
            w = ld_shared_i32(word)
            while self._unit_word_row(w) != row + 1:
                nanosleep(cutlass.Int32(64))
                w = ld_shared_i32(word)
        cute.arch.sync_warp()
        return cute.arch.make_warp_uniform(cute.arch.shuffle_sync(w, 0))

    @cute.jit
    def _unit_keys(self, seq, row) -> cutlass.Int32:
        """``tile_desc``: the keys of the unit whose first tile has number ``seq``, attention
        row ``row`` (:meth:`_unit_word`): the row's list is complete from then on."""
        return self._unit_word(seq, row) & ((1 << self.UNIT_ROW_SHIFT) - 1)

    @cute.jit
    def _unit_word_row(self, w: cutlass.Int32) -> cutlass.Int32:
        """The row + 1 a ``tile_desc`` unit word names (0: none yet)."""
        if cutlass.const_expr(self.stream_k or self.seam):
            return (w >> self.UNIT_ROW_SHIFT) & ((1 << self.UNIT_ROW_BITS) - 1)
        return w >> self.UNIT_ROW_SHIFT


    @cute.jit
    def _gather_peer_v_desc(
        self, p: SimpleNamespace, tile_sched, work_tile, v_state: pipeline.PipelineState
    ):
        """:meth:`gather_peer_v` with ``tile_desc``: the unit's keys come from the K loader's
        unit word (the row is not polled), and the unit ends at the tile whose descriptor says
        last."""
        load_v_pipeline = p.load_v_pipeline
        if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
            # A row's own key is the KV row the RoPE appends (in any CTA with a RoPE share).
            self._rope_wait(p.states_base)
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = cutlass.Int32(cute.arch.block_idx_in_cluster() % 2)
        # Raw barrier pointer: the QK MMA's commit of each K stage.
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        stamps = SimpleNamespace(tile_trace=p.tile_trace, tile_base=0)
        seq = cutlass.Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            row = blk_coord[2]
            word = self._unit_word(seq, row)
            total = word & ((1 << self.UNIT_ROW_SHIFT) - 1)
            if cutlass.const_expr(self.seam):
                # A primed unit's word counts the written tiles, and the unit goes on past
                # them once the row is complete. An entry is read once the K loader has issued
                # the tile two before it, so it is a written one, and a tile's entries are
                # bounded by its descriptor: no count is needed.
                total = cutlass.Int32(self.list_cap)
            list_addr = self._list_addr(p.lists_base, row * self.attn_mult)
            # The peer's keys of tile k: 128 k + 64 (1 - cta) + [0, 64); lane l keys l, l + 32.
            pos = (1 - cta) * self.half_tile + lane
            if cutlass.const_expr(self.stream_k):
                # (The unit's first tile in its row; a void unit's entries are all masked.)
                pos = pos + tile_sched.off * tile_n
            r0 = self._list_entry(list_addr, pos, total)
            r1 = self._list_entry(list_addr, pos + 32, total)
            if cutlass.const_expr(self.seam and self.sink_keys > 0):
                scan = p.scan
                if (word >> self.UNIT_PRIME_BIT) & 1 != 0:
                    # Primed tiles (the row is not complete): the sink keys' slots are not
                    # written yet.
                    r0 = self._seam_entry(scan, row, list_addr, pos)
                    r1 = self._seam_entry(scan, row, list_addr, pos + 32)
            pos = pos + tile_n
            n0 = self._list_entry(list_addr, pos, total)
            n1 = self._list_entry(list_addr, pos + 32, total)
            more = cutlass.Int32(1)
            while more != 0:
                pos = pos + tile_n
                if cutlass.const_expr(not self.seam):
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                stage = v_state.index
                self._tile_stamp(stamps, seq, 5, ext=True)
                cute.arch.mbarrier_wait(qk_done0 + stage, (seq // self.load_k_stage) % 2)
                self._tile_stamp(stamps, seq, 18)
                if cutlass.const_expr(self.seam):
                    # (Read once this tile is issued: the entries two tiles on are then
                    # written ones also where the tile is a primed one.)
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                desc = self._tile_desc(seq)
                more = 1 - self._desc_last(desc)
                # The peer's keys of the tile: its half's count in the descriptor (a full half
                # masks nothing).
                valid = self._desc_half(desc, 1 - cta)
                if valid < self.half_tile:
                    r0 = self._mask_entry(r0, lane, valid)
                    r1 = self._mask_entry(r1, lane + 32, valid)
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(
                    p.kv_base, stage_lat, (self._pool_row(r0), self._pool_row(r1)), cta
                )
                load_v_pipeline.producer_commit(v_state)
                self._tile_stamp(stamps, seq, 19)
                v_state.advance()
                seq = seq + 1
                r0 = n0
                r1 = n1
                n0 = m0
                n1 = m1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    @cute.jit
    def _gather_peer_v_desc_32(
        self, p: SimpleNamespace, tile_sched, work_tile, v_state: pipeline.PipelineState
    ):
        """:meth:`gather_peer_v_32` with ``tile_desc`` (as :meth:`_gather_peer_v_desc`): the
        unit's keys come from the K loader's unit word, and the unit ends at the tile whose
        descriptor says last."""
        load_v_pipeline = p.load_v_pipeline
        if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
            # A row's own key is the KV row the RoPE appends (in any CTA with a RoPE share).
            self._rope_wait(p.states_base)
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = cutlass.Int32(cute.arch.block_idx_in_cluster() % 2)
        # Raw barrier pointer: the QK MMA's commit of each K stage.
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        stamps = SimpleNamespace(tile_trace=p.tile_trace, tile_base=0)
        seq = cutlass.Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            total = self._unit_keys(seq, blk_coord[2])
            list_addr = self._list_addr(p.lists_base, blk_coord[2] * self.attn_mult)
            # The peer's keys of tile k: 64 k + 32 (1 - cta) + [0, 32); lane l key l.
            pos = (1 - cta) * self.half_tile + lane
            if cutlass.const_expr(self.stream_k):
                # (The unit's first tile in its row; a void unit's entries are all masked.)
                pos = pos + tile_sched.off * tile_n
            e0 = self._list_entry(list_addr, pos, total)
            e1 = self._list_entry(list_addr, pos + tile_n, total)
            e2 = self._list_entry(list_addr, pos + 2 * tile_n, total)
            e3 = self._list_entry(list_addr, pos + 3 * tile_n, total)
            pos = pos + 3 * tile_n
            more = cutlass.Int32(1)
            while more != 0:
                pos = pos + tile_n
                m = self._list_entry(list_addr, pos, total)
                stage = v_state.index
                self._tile_stamp(stamps, seq, 5, ext=True)
                cute.arch.mbarrier_wait(qk_done0 + stage, (seq // self.load_k_stage) % 2)
                self._tile_stamp(stamps, seq, 18)
                more = 1 - self._desc_last(self._tile_desc(seq))
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(p.kv_base, stage_lat, (self._pool_row(e0),), cta)
                load_v_pipeline.producer_commit(v_state)
                self._tile_stamp(stamps, seq, 19)
                v_state.advance()
                seq = seq + 1
                e0 = e1
                e1 = e2
                e2 = e3
                e3 = m
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    def _gather_peer_v_any(self, *args, **kwargs):
        """The V warp's ``kv_inplace`` role at the kernel's tile size."""
        if self.half_tile == 32:
            return self.gather_peer_v_32(*args, **kwargs)
        return self.gather_peer_v(*args, **kwargs)

    @cute.jit
    def gather_peer_v_32(
        self,
        p: SimpleNamespace,
        rows: SimpleNamespace,
        split_kv,
        cache_seqs,
        tile_sched,
        work_tile,
        v_state: pipeline.PipelineState,
        dry=None,
    ):
        """:meth:`gather_peer_v` for tiles of 32 keys per CTA: lane ``l`` holds the peer's key
        ``l`` of each tile, read four tiles ahead (``entry_ahead``)."""
        if cutlass.const_expr(self.concurrent):
            return self._gather_peer_v_conc(p, tile_sched, work_tile, v_state)
        if cutlass.const_expr(self.tile_desc):
            return self._gather_peer_v_desc_32(p, tile_sched, work_tile, v_state)
        load_v_pipeline = p.load_v_pipeline
        if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
            # A row's own key is the KV row the RoPE appends (in any CTA with a RoPE share).
            if cutlass.const_expr(dry is None):
                self._rope_wait(p.states_base)
            else:
                if dry == 0:
                    self._rope_wait(p.states_base, p.rope_ctas)
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = cutlass.Int32(cute.arch.block_idx_in_cluster() % 2)
        # Raw barrier pointer: the QK MMA's commit of each K stage.
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        stamps = SimpleNamespace(tile_trace=p.tile_trace, tile_base=0)
        seq = cutlass.Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, _, _, _, _ = self._row_k_tile_count(
                rows, split_kv, cache_seqs, blk_coord, tile_sched, self.ATTN_SLOW_POLL_NS, dry=dry
            )
            row = blk_coord[2] * self.attn_mult
            total = self._row_count(p.states_base, row)
            if cutlass.const_expr(dry is not None):
                if dry != 0:
                    total = cutlass.Int32(0)
            list_addr = self._list_addr(p.lists_base, row)
            # The peer's keys of tile k: 64 k + 32 (1 - cta) + [0, 32); lane l key l.
            pos = k_index * tile_n + (1 - cta) * self.half_tile + lane
            e0 = self._list_entry(list_addr, pos, total)
            e1 = self._list_entry(list_addr, pos + tile_n, total)
            e2 = self._list_entry(list_addr, pos + 2 * tile_n, total)
            e3 = self._list_entry(list_addr, pos + 3 * tile_n, total)
            if cutlass.const_expr(self.list_v2):
                e0, e1, e2, e3 = self._entries_ready_32(list_addr, pos, total, e0, e1, e2, e3)
                if cutlass.const_expr(not self.list_v2_tile_checks):
                    if k_tile_count > 4:
                        self._written_wait(p.states_base, row)
            t = cutlass.Int32(0)
            while t < k_tile_count:
                m = cutlass.Int32(-1)
                if t + 4 < k_tile_count:
                    m = self._list_entry(list_addr, pos + (t + 4) * tile_n, total)
                if cutlass.const_expr(self.list_v2_tile_checks):
                    if t >= 4:
                        e0 = self._tile_entry_ready_32(list_addr, pos + t * tile_n, total, e0)
                stage = v_state.index
                self._tile_stamp(stamps, seq, 5, ext=True)
                cute.arch.mbarrier_wait(qk_done0 + stage, (seq // self.load_k_stage) % 2)
                self._tile_stamp(stamps, seq, 18)
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(p.kv_base, stage_lat, (self._pool_row(e0),), cta)
                load_v_pipeline.producer_commit(v_state)
                self._tile_stamp(stamps, seq, 19)
                v_state.advance()
                seq = seq + 1
                t = t + 1
                e0 = e1
                e1 = e2
                e2 = e3
                e3 = m
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    @cute.jit
    def _prefetch_q(self, qk_params: SimpleNamespace):
        """Prefetch into L2 this CTA's query rows (its 64 heads of 576 bytes) of the next work
        unit's row, if any."""
        cta_rows = self.mma_qk_tiler[0] // 2
        head0 = qk_params.scan_cta * cta_rows
        heads = cutlass.min(self.num_heads - head0, cta_rows)
        if qk_params.next_row >= 0 and heads > 0 and cute.arch.lane_idx() == 0:
            row_bytes = self.latent_dim + self.rope_dim
            bulk_prefetch_l2(
                qk_params.q_base
                + (cutlass.Int64(qk_params.next_row) * self.num_heads + head0) * row_bytes,
                heads * row_bytes,
            )

    @cute.jit
    def _pool_row(self, e: cutlass.Int32) -> cutlass.Int32:
        """The KV-pool row of list entry ``e`` (-1 stays -1): row pairs' entries carry row bits
        (applied where the entry is used, so its load stays in flight until then)."""
        if cutlass.const_expr(self.pair_rows):
            neg = cutlass.Int32(0) - ((e >> 31) & cutlass.Int32(1))
            e = e & (cutlass.Int32(self.PAIR_ROW_MASK) | neg)
        return e

    @cute.jit
    def _list_entry(
        self, list_addr: cutlass.Int64, p: cutlass.Int32, total: cutlass.Int32
    ) -> cutlass.Int32:
        """KV-pool row of key ``p`` of the list, or -1 (a zero-filled padding row) past its
        ``total`` keys."""
        e = cutlass.Int32(-1)
        if p < total:
            e = ldg_cg(list_addr + cutlass.Int64(p) * 4)
        return e

    @cute.jit
    def _list_entry_any(self, list_addr: cutlass.Int64, p: cutlass.Int32) -> cutlass.Int32:
        """Entry ``p`` of the list (within its capacity), whatever the row's count: see
        :meth:`_mask_entry`."""
        return ldg_cg(list_addr + cutlass.Int64(cutlass.min(p, self.list_cap - 1)) * 4)

    @cute.jit
    def _entries_ready(self, list_addr: cutlass.Int64, p0, total, r0, r1, n0, n1):
        """With ``list_v2``: a unit's first two tiles' entries of this lane (keys ``p0``,
        ``p0 + 32`` and the next tile's), reloaded while any below the row's count ``total`` is
        still -1 (its writer's store has not landed)."""
        p1 = p0 + self.mma_qk_tiler[1]
        bad = (
            cutlass.Int32(r0 == -1) * cutlass.Int32(p0 < total)
            + cutlass.Int32(r1 == -1) * cutlass.Int32(p0 + 32 < total)
            + cutlass.Int32(n0 == -1) * cutlass.Int32(p1 < total)
            + cutlass.Int32(n1 == -1) * cutlass.Int32(p1 + 32 < total)
        )
        while cute.arch.vote_ballot_sync(bad != 0) != 0:
            nanosleep(cutlass.Int32(32))
            r0 = self._list_entry(list_addr, p0, total)
            r1 = self._list_entry(list_addr, p0 + 32, total)
            n0 = self._list_entry(list_addr, p1, total)
            n1 = self._list_entry(list_addr, p1 + 32, total)
            bad = (
                cutlass.Int32(r0 == -1) * cutlass.Int32(p0 < total)
                + cutlass.Int32(r1 == -1) * cutlass.Int32(p0 + 32 < total)
                + cutlass.Int32(n0 == -1) * cutlass.Int32(p1 < total)
                + cutlass.Int32(n1 == -1) * cutlass.Int32(p1 + 32 < total)
            )
        return r0, r1, n0, n1

    @cute.jit
    def _tile_entries_ready(self, list_addr: cutlass.Int64, p0, total, r0, r1):
        """``list_v2_tile_checks``: a tile's entries of this lane (keys ``p0``, ``p0 + 32``),
        reloaded while either below the row's count ``total`` is still -1."""
        bad = cutlass.Int32(r0 == -1) * cutlass.Int32(p0 < total) + cutlass.Int32(
            r1 == -1
        ) * cutlass.Int32(p0 + 32 < total)
        while cute.arch.vote_ballot_sync(bad != 0) != 0:
            nanosleep(cutlass.Int32(32))
            r0 = self._list_entry(list_addr, p0, total)
            r1 = self._list_entry(list_addr, p0 + 32, total)
            bad = cutlass.Int32(r0 == -1) * cutlass.Int32(p0 < total) + cutlass.Int32(
                r1 == -1
            ) * cutlass.Int32(p0 + 32 < total)
        return r0, r1

    @cute.jit
    def _entries_ready_32(self, list_addr: cutlass.Int64, p0, total, e0, e1, e2, e3):
        """:meth:`_entries_ready` for tiles of 32 keys per CTA: this lane's entries of a unit's
        first four tiles (key ``p0`` and the keys one, two and three tiles on)."""
        tile_n = self.mma_qk_tiler[1]
        bad = (
            cutlass.Int32(e0 == -1) * cutlass.Int32(p0 < total)
            + cutlass.Int32(e1 == -1) * cutlass.Int32(p0 + tile_n < total)
            + cutlass.Int32(e2 == -1) * cutlass.Int32(p0 + 2 * tile_n < total)
            + cutlass.Int32(e3 == -1) * cutlass.Int32(p0 + 3 * tile_n < total)
        )
        while cute.arch.vote_ballot_sync(bad != 0) != 0:
            nanosleep(cutlass.Int32(32))
            e0 = self._list_entry(list_addr, p0, total)
            e1 = self._list_entry(list_addr, p0 + tile_n, total)
            e2 = self._list_entry(list_addr, p0 + 2 * tile_n, total)
            e3 = self._list_entry(list_addr, p0 + 3 * tile_n, total)
            bad = (
                cutlass.Int32(e0 == -1) * cutlass.Int32(p0 < total)
                + cutlass.Int32(e1 == -1) * cutlass.Int32(p0 + tile_n < total)
                + cutlass.Int32(e2 == -1) * cutlass.Int32(p0 + 2 * tile_n < total)
                + cutlass.Int32(e3 == -1) * cutlass.Int32(p0 + 3 * tile_n < total)
            )
        return e0, e1, e2, e3

    @cute.jit
    def _tile_entry_ready_32(self, list_addr: cutlass.Int64, p0, total, e0):
        """:meth:`_tile_entries_ready` for tiles of 32 keys per CTA: this lane's entry of key
        ``p0``."""
        bad = cutlass.Int32(e0 == -1) * cutlass.Int32(p0 < total)
        while cute.arch.vote_ballot_sync(bad != 0) != 0:
            nanosleep(cutlass.Int32(32))
            e0 = self._list_entry(list_addr, p0, total)
            bad = cutlass.Int32(e0 == -1) * cutlass.Int32(p0 < total)
        return e0

    @cute.jit
    def _written_wait(self, states_base: cutlass.Int64, qrow: cutlass.Int32):
        """With ``list_v2``: wait until all of attention row ``qrow``'s reserved steps (word 1,
        final once the row's count is) are written (the list warps' release count in word 2), so
        the warp's later reads of its list need no checks. Every lane polls (one line), so the
        loop stays warp-uniform."""
        state = self._state_addr(states_base, qrow)
        target = ld_acquire_gpu(state + 4)
        written = ld_acquire_gpu(state + 8)
        while cute.arch.vote_ballot_sync(written < target) != 0:
            nanosleep(cutlass.Int32(64))
            written = ld_acquire_gpu(state + 8)

    @cute.jit
    def _mask_entry(self, e: cutlass.Int32, p: cutlass.Int32, total: cutlass.Int32):
        """Entry ``e`` of key ``p``, or -1 (a zero-filled padding row) past the ``total`` keys."""
        if p >= total:
            e = cutlass.Int32(-1)
        return e

    @cute.jit
    def _issue_unit_q(
        self,
        common_params: SimpleNamespace,
        q_params: SimpleNamespace,
        load_q_producer_state: pipeline.PipelineState,
    ):
        """Issue this CTA's Q loads of the unit (row ``common_params.blk_coord[2]``) into the Q
        stage once the previous unit's last QK MMA has freed it.

        The QK warp of each CTA issues them, right after its last QK MMA of the previous unit,
        so the K loader never waits for the Q stage and runs on into the next unit's K tiles.
        With ``q_by_k_loader`` the K loader issues them before the unit's first K tile."""
        gQL = cute.flat_divide(q_params.mQL, cute.select(self.mma_qk_tiler, mode=[0, 2]))
        gQR = cute.flat_divide(q_params.mQR, cute.select(self.mma_qk_rope_tiler, mode=[0, 2]))
        thr_mma_qk = q_params.tiled_mma_qk.get_slice(
            common_params.blk_coord[0] % cute.size(q_params.tiled_mma_qk.thr_id)
        )
        tQsQ, tQLgQL_mkl = cpasync.tma_partition(
            q_params.tma_atom_q_latent,
            0,
            cute.make_layout(1),
            cute.group_modes(q_params.sQ, 0, 3),
            cute.group_modes(thr_mma_qk.partition_A(gQL), 0, 3),
        )
        tQsQ_rope, tQRgQR_mkl = cpasync.tma_partition(
            q_params.tma_atom_q_rope,
            0,
            cute.make_layout(1),
            cute.group_modes(q_params.sQ_rope, 0, 3),
            cute.group_modes(thr_mma_qk.partition_A(gQR), 0, 3),
        )
        load_q_pipeline = common_params.load_q_pipeline
        tma_bar_ptr = load_q_pipeline.producer_get_barrier(load_q_producer_state)
        load_q_pipeline.producer_acquire(load_q_producer_state)
        self._tile_stamp(common_params, 0, 21)
        self.issue_q_tma_load(
            q_params.tma_atom_q_latent,
            tQLgQL_mkl[None, common_params.blk_coord[1], None, common_params.blk_coord[2]],
            tQsQ,
            q_params.tma_atom_q_rope,
            tQRgQR_mkl[None, common_params.blk_coord[1], None, common_params.blk_coord[2]],
            tQsQ_rope,
            tma_bar_ptr,
        )

    def _k_stage_latent(self, sKC_addr, sVC_addr, stage):
        """Shared address of K stage ``stage``'s latent blocks: with ``kv_inplace`` the stages past
        the K buffers' are the V ring's."""
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        if cutlass.const_expr(self.res_smem):
            # Stage s: slot ``res_k_first + s`` of the K buffer, or past them slot
            # ``res_v_first + s - res_k_buf`` of the V ring.
            past = cutlass.Int32(stage >= self.res_k_buf)
            return (
                sKC_addr
                + (self.res_k_first + stage) * lat_bytes
                + past
                * (
                    sVC_addr
                    + (self.res_v_first - self.res_k_buf) * lat_bytes
                    - sKC_addr
                    - self.res_k_first * lat_bytes
                )
            )
        if cutlass.const_expr(self.k_v_first):
            # Stage 0: the V ring's second half; stages 1-3: the K buffer's; stage 4: the V
            # ring's first half (the stage before, modulo five, in today's order).
            stage = stage - 1 + self.load_k_stage * cutlass.Int32(stage == 0)
        lat = sKC_addr + stage * lat_bytes
        if cutlass.const_expr(self.kv_inplace):
            past = cutlass.Int32(stage >= self.k_ring_stages)
            lat = lat + past * (sVC_addr - sKC_addr - self.k_ring_stages * lat_bytes)
        return lat

    def _k_stage_rope(self, sKR_addr, sVC_addr, stage, count):
        """Shared address of the rope of K stage ``stage`` (the ring's ``count``-th tile): with
        four ``kv_inplace`` stages the fourth's follows its latent blocks in the V ring, with five
        tile ``count`` takes rope stage ``count % 3``."""
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        rope_bytes = (self.mma_qk_tiler[1] // 2) * self.rope_dim
        if cutlass.const_expr(self.res_smem):
            # Each K stage's rope, at the end of the V ring's first slot.
            return sVC_addr + lat_bytes - (self.load_k_stage - stage) * rope_bytes
        rope = sKR_addr + stage * rope_bytes
        if cutlass.const_expr(self.rope_carry):
            # (``count`` is the tile's rope stage: ``KvRingState.rope_index``.)
            rope = sKR_addr + count * rope_bytes
        elif cutlass.const_expr(self.kv_rope_ring):
            rope = sKR_addr + (count % self.k_ring_stages) * rope_bytes
        elif cutlass.const_expr(self.kv_inplace):
            last = cutlass.Int32(stage == self.k_ring_stages)
            rope = rope + last * (sVC_addr + lat_bytes - sKR_addr - self.k_ring_stages * rope_bytes)
        return rope

    def _mma_qk_ptx(self, qk_params: SimpleNamespace, tStS: cute.Tensor, kc_stage, k_count=None):
        """K2's QK MMA issue; with ``kv_inplace`` the K stage's operands may sit in the V ring or
        the rope ring (:meth:`_k_stage_latent`, :meth:`_k_stage_rope`; ``k_count``: the tile's
        position in the K ring's sequence)."""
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
        """K2's QK commit; with the rope ring (five ``kv_inplace`` stages) it also frees the
        tile's rope stage."""
        super()._qk_release(common_params, load_k_consumer_state)
        if cutlass.const_expr(self.rope_carry):
            count = load_k_consumer_state.count
            common_params.kv_rope_pipeline.consumer_release(
                pipeline.PipelineState(
                    self.k_ring_stages,
                    count,
                    load_k_consumer_state.rope_index,
                    load_k_consumer_state.rope_turn,
                )
            )
        elif cutlass.const_expr(self.kv_rope_ring):
            count = load_k_consumer_state.count
            n = self.k_ring_stages
            common_params.kv_rope_pipeline.consumer_release(
                pipeline.PipelineState(n, count, count % n, (count // n) % 2)
            )

    def _rope_key(self, load_k_consumer_state):
        """K2's tile count, or with ``rope_carry`` the tile's rope stage (:meth:`_k_stage_rope`)."""
        if self.rope_carry:
            return load_k_consumer_state.rope_index
        return load_k_consumer_state.count

    def _k_ring_state(self, user: pipeline.PipelineUserType):
        """A K ring pipeline state of the K loader (producer) or the QK warp (consumer); with
        ``rope_carry`` one that carries the rope ring's position."""
        state = pipeline.make_pipeline_state(user, self.load_k_stage)
        if self.rope_carry:
            state = KvRingState(
                state.stages, state.count, state.index, state.phase,
                self.k_ring_stages, cutlass.Int32(0), cutlass.Int32(0),
            )  # fmt: skip
        return state

    def _mma_pv_ptx(
        self, pv_params: SimpleNamespace, acc_stage: int, p_stage, vc_stage, accumulate
    ):
        """K2's PV MMA issue; with ``kv_inplace`` B is K stage ``vc_stage``: V of O half
        ``acc_stage`` over the keys of CTA ``ps`` is its latent block ``2 acc_stage + ps``."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_pv_ptx(pv_params, acc_stage, p_stage, vc_stage, accumulate)
        u = cute.arch.make_warp_uniform
        # A CTA's keys (one P block of 64 heads x ``keys`` B; one latent block of ``keys`` x 128
        # B), 32 per MMA; P's rows are 64-byte swizzled at 64 keys, 32-byte swizzled at 32.
        keys = self.half_tile
        mmas = [
            (0, ps * (4 * keys) + kb * 2, 1, acc_stage * (16 * keys) + ps * (8 * keys) + kb * 256)
            for ps in range(self.iterations_pv_k)
            for kb in range(keys // 32)
        ]
        d_tmem = u(pv_params.tOtO_staged[None, None, None, acc_stage].iterator.toint())
        k_lat = self._k_stage_latent(u(pv_params.sKC_addr), u(pv_params.sVC_addr), u(vc_stage))
        if cutlass.const_expr(self.p_stage_base != 0):
            p_stage = p_stage + self.p_stage_base
        addrs = [
            u(pv_params.sP.iterator.toint()) + u(p_stage) * (self.iterations_pv_k * 64 * keys),
            u(k_lat),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW64_K if keys == 64 else self.DESC_SW32_K, self.DESC_SW128_MN],
                mmas,
                (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((128 >> 4) << 24),
                accumulate,
            )

    def _tbase_next(self, tbase, k_tile_count, state: pipeline.PipelineState):
        """A role's trace tile base after a unit of ``k_tile_count`` tiles; with ``tile_desc``
        (no count) the tiles ``state`` has passed."""
        if self.tile_desc:
            return state.count
        return tbase + k_tile_count

    @cute.jit
    def _tile_desc(self, seq):
        """``tile_desc``: the descriptor of this CTA's tile number ``seq``, the same in every
        lane (stated as the row poll states its count: a warp sync, then a uniform value, so
        the branches on it do not split the warp)."""
        cute.arch.sync_warp()
        return cute.arch.make_warp_uniform(
            ld_shared_i32(self._desc_base + (seq & (self.TILE_DESC_RING - 1)) * 4)
        )

    @cute.jit
    def _desc_word(
        self, total, k_index, k_tile_count, k_tile_count_init, flags=None, primed=None
    ) -> cutlass.Int32:
        """The descriptor of the K loader's tile ``k_index`` of a row of ``total`` keys, with
        ``k_tile_count`` of the unit's ``k_tile_count_init`` tiles left (this one included):
        the list fills CTA 0's half of a tile first. ``flags``: the unit's output flags
        (:meth:`_sk_unit_flags`). ``seam``: a unit's first tile is its row's tile 0; with
        ``primed`` the tiles are primed ones (``total``: the written tiles' keys), none of
        them the unit's last."""
        half = self.half_tile
        # Both halves full, but for a unit's last tile: the keys of the row's list left at its
        # start, CTA 0's half first. (Only that tile pays for the counts.)
        halves = cutlass.Int32(half | (half << self.DESC_HALF_BITS))
        if k_tile_count == 1:
            left = total - k_index * self.mma_qk_tiler[1]
            halves = cutlass.max(cutlass.min(left, half), 0) | (
                cutlass.max(cutlass.min(left - half, half), 0) << self.DESC_HALF_BITS
            )
        first = cutlass.Int32(k_tile_count == k_tile_count_init)
        last = cutlass.Int32(k_tile_count == 1)
        if cutlass.const_expr(self.seam):
            first = first * cutlass.Int32(k_index == 0)
            if cutlass.const_expr(primed is not None):
                last = cutlass.Int32(0)
        desc = (
            halves
            | (last << self.DESC_LAST_BIT)
            | (first << self.DESC_FIRST_BIT)
            | ((k_index & self.DESC_INDEX_MASK) << self.DESC_INDEX_SHIFT)
        )
        if cutlass.const_expr(flags is not None):
            desc = desc | flags
        return desc


    @cute.jit
    def _sk_unit_plan(self, tile_sched) -> SimpleNamespace:
        """Stream-K with ``tile_desc``, K loader: the scheduler's current unit as its plan cuts
        it: ``tail`` 1 if it starts inside its row (the row's second piece), ``head`` 1 if it
        ends inside it (the first), and the planned tile ``at`` of that cut. A row is cut at
        most once (``sk_min_share``)."""
        tail = cutlass.Int32(tile_sched.off > 0)
        head = (1 - tail) * cutlass.Int32(tile_sched.rem < tile_sched.p)
        return SimpleNamespace(tail=tail, head=head, at=tile_sched.off + head * tile_sched.rem)

    @cute.jit
    def _sk_unit_flags(self, unit: SimpleNamespace, total) -> cutlass.Int32:
        """Stream-K with ``tile_desc``, K loader: the output flags of a unit
        (:meth:`_sk_unit_plan`) of a row of ``total`` keys, for its tiles' descriptors. The
        row's tail has tiles iff the row has tiles past the cut: then both pieces are cut
        pieces; else the head is a whole row and the tail a void unit."""
        tile_n = self.mma_qk_tiler[1]
        n = cutlass.max((total + tile_n - 1) // tile_n, 1)
        live = cutlass.Int32(n > unit.at)
        return (
            (((unit.tail | unit.head) & live) << self.DESC_CUT_BIT)
            | ((unit.tail & live) << self.DESC_TAIL_BIT)
            | ((unit.tail & (1 - live)) << self.DESC_VOID_BIT)
        )

    @cute.jit
    def _load_k_tile(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_index: cutlass.Int32,
        load_k_producer_state: pipeline.PipelineState,
        rows: tuple,
        first=None,
        desc=None,
    ) -> pipeline.PipelineState:
        """Copy K tile ``k_index``'s keys of this CTA (latent + rope; lane ``l`` holds the pool
        rows of keys ``l`` and ``l + 32`` in ``rows``; with ``split_k_loader`` the first 32
        only) into the next K stage. ``first``: the unit's first tile (unit trace events).
        ``desc`` (``tile_desc``): the tile's descriptor, stored once the stage is in hand and
        before it is committed."""
        load_k_pipeline = common_params.load_k_pipeline
        self._tile_stamp(common_params, k_index, 0, ext=True)
        load_k_pipeline.producer_acquire(load_k_producer_state)
        self._tile_stamp(common_params, k_index, 16)
        if cutlass.const_expr(desc is not None):
            # (Every lane stores the same word.)
            st_shared_i32(
                self._desc_base + (load_k_producer_state.count & (self.TILE_DESC_RING - 1)) * 4,
                desc,
            )
        sKC_addr = qk_params.sKC_addr
        sKR_addr = qk_params.sKR_addr
        stage = load_k_producer_state.index
        if cutlass.const_expr(self.kv_inplace):
            count = load_k_producer_state.count
            if cutlass.const_expr(self.rope_carry):
                # (As below, with the rope stage and the ring's turn from the state.)
                count = load_k_producer_state.rope_index
                cute.arch.mbarrier_wait(
                    qk_params.rope_empty + count, load_k_producer_state.rope_turn ^ 1
                )
            elif cutlass.const_expr(self.kv_rope_ring):
                # The rope stage is free once the QK MMA of its tile three back is done.
                cute.arch.mbarrier_wait(
                    qk_params.rope_empty + count % self.k_ring_stages,
                    ((count // self.k_ring_stages) % 2) ^ 1,
                )
            sKR_addr = self._k_stage_rope(sKR_addr, qk_params.sVC_addr, stage, count)
            sKC_addr = self._k_stage_latent(sKC_addr, qk_params.sVC_addr, stage)
            stage = 0
        if cutlass.const_expr(self.trace_units and first is not None):
            if first != 0:
                self._stamp_unit(qk_params.scan_progress, qk_params.unit, 12)
        self._tile_stamp(common_params, k_index, 1, ext=True)
        for half in (
            (0,) if cutlass.const_expr(self.split_k_loader or self.half_tile == 32) else (0, 1)
        ):
            self.copy_k_rows(qk_params.kv_base, sKC_addr, sKR_addr, stage, rows[half], half)
            if cutlass.const_expr(self.trace_units and first is not None and half == 0):
                if first != 0:
                    self._stamp_unit(qk_params.scan_progress, qk_params.unit, 13)
        load_k_pipeline.producer_commit(load_k_producer_state)
        self._tile_stamp(common_params, k_index, 17)
        load_k_producer_state.advance()
        return load_k_producer_state

    @cute.jit
    def load_tma_qk(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        load_k_producer_state: pipeline.PipelineState,
        primed=None,
    ) -> pipeline.PipelineState:
        """Copy this CTA's half of every K tile of the unit from the row's list (Q: see
        :meth:`_issue_unit_q`). ``primed`` (``seam``): the ``k_tile_count`` tiles are the
        row's first, issued before it is complete (the two tiles behind them are written
        too, :meth:`_seam_ready`), under a unit word of the written tiles' keys; the unit's
        other tiles follow by a second call (from ``k_index``, under the row's own unit
        word)."""
        row = common_params.blk_coord[2]
        lane = cute.arch.lane_idx()
        self._stamp_unit(qk_params.scan_progress, qk_params.unit, 10)
        if cutlass.const_expr(primed is None):
            total = self._row_count(qk_params.scan_states, row * self.attn_mult)
        else:
            # (The written tiles' keys: the row's count is not final.)
            total = (primed + 2) * self.mma_qk_tiler[1]
        if cutlass.const_expr(self.code_warmup):
            # The rehearsal unit: every key masked (its copies read nothing).
            if qk_params.dry != 0:
                total = cutlass.Int32(0)
        if cutlass.const_expr(self.unit_shared):
            # The unit word, for the unit's other roles (every lane stores the same word).
            st_shared_i32(qk_params.unit_word, ((row + 1) << self.UNIT_ROW_SHIFT) | total)
        desc_flags = None
        if cutlass.const_expr(self.tile_desc):
            # The unit word of the unit whose first tile is the next one: the V warp may read
            # the row's list from here on (with stream-K also: a cut piece, for the correction
            # warps' arrival).
            unit_word = ((row + 1) << self.UNIT_ROW_SHIFT) | total
            if cutlass.const_expr(self.stream_k):
                desc_flags = self._sk_unit_flags(qk_params.sk_unit, total)
                unit_word = unit_word | (
                    ((desc_flags >> self.DESC_CUT_BIT) & 1) << self.UNIT_CUT_BIT
                )
            if cutlass.const_expr(primed is not None):
                unit_word = unit_word | (1 << self.UNIT_PRIME_BIT)
            st_shared_i32(
                qk_params.unit_word + (load_k_producer_state.count & (self.TILE_DESC_RING - 1)) * 4,
                unit_word,
            )
        list_addr = self._list_addr(qk_params.scan_lists, row * self.attn_mult)
        # Tile k attends to keys [128 k, 128 k + 128) of the row's list; this CTA copies keys
        # 128 k + 64 cta + [0, 64), lane l keys l and l + 32. The entries of the tile two ahead
        # are read while this tile's copies go out (one tile ahead exposes part of their load
        # latency at the next tile's first shuffle).
        p = k_index * self.mma_qk_tiler[1] + qk_params.scan_cta * self.half_tile + lane
        # The first two tiles' entries load together with the count (masked once it is known).
        r0 = self._list_entry_any(list_addr, p)
        r1 = self._list_entry_any(list_addr, p + 32)
        p = p + self.mma_qk_tiler[1]
        n0 = self._list_entry_any(list_addr, p)
        n1 = self._list_entry_any(list_addr, p + 32)
        if cutlass.const_expr(primed is not None and self.sink_keys > 0):
            # (The sink keys' slots are not written before the row's last batch.)
            r0 = self._seam_entry(qk_params.seam_scan, row, list_addr, p - self.mma_qk_tiler[1])
            r1 = self._seam_entry(
                qk_params.seam_scan, row, list_addr, p - self.mma_qk_tiler[1] + 32
            )
        r0 = self._mask_entry(r0, p - self.mma_qk_tiler[1], total)
        r1 = self._mask_entry(r1, p - self.mma_qk_tiler[1] + 32, total)
        n0 = self._mask_entry(n0, p, total)
        n1 = self._mask_entry(n1, p + 32, total)
        if cutlass.const_expr(self.list_v2):
            r0, r1, n0, n1 = self._entries_ready(
                list_addr, p - self.mma_qk_tiler[1], total, r0, r1, n0, n1
            )
            if cutlass.const_expr(not self.list_v2_tile_checks):
                if k_tile_count > 2:
                    self._written_wait(qk_params.scan_states, row * self.attn_mult)
        if cutlass.const_expr(self.attend_early):
            # The KV rows (this step's own keys among them, written by the RoPE kernel this launch
            # depends on) are read past the dependency wait; the row's count and first entries,
            # from the selecting launch, were loaded before it.
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trace_units):
            # (Once the count and the first entries landed.)
            if total >= 0 and r0 >= -2:
                self._stamp_unit(qk_params.scan_progress, qk_params.unit, 11)
        k_tile_count_init = k_tile_count
        if cutlass.const_expr(self.trace_tiles):
            if qk_params.unit == 0 and lane == 0:
                st_global_i32(
                    qk_params.scan_progress + cutlass.Int64(2440 * 8 + qk_params.scan_bidx) * 4,
                    globaltimer_lo(),
                )
        # One loop for all tiles: this code runs cold at the attention's start, and a peeled
        # first tile would be a second copy of it.
        while k_tile_count > 0:
            p = p + self.mma_qk_tiler[1]
            m0 = cutlass.Int32(-1)
            m1 = cutlass.Int32(-1)
            if cutlass.const_expr(primed is not None):
                # (Behind the primed tiles the unit goes on: the entries read ahead of the
                # last two are the written tiles'.)
                m0 = self._list_entry(list_addr, p, total)
                m1 = self._list_entry(list_addr, p + 32, total)
            elif k_tile_count > 2:
                m0 = self._list_entry(list_addr, p, total)
                m1 = self._list_entry(list_addr, p + 32, total)
            if cutlass.const_expr(self.list_v2_tile_checks):
                if k_tile_count_init - k_tile_count >= 2:
                    r0, r1 = self._tile_entries_ready(
                        list_addr, p - 2 * self.mma_qk_tiler[1], total, r0, r1
                    )
            if cutlass.const_expr(self.seam_early):
                if load_k_producer_state.count == 1:
                    # The launch's second tile: its K stage is in the K buffer, which the
                    # scan's ring holds until the CTA's scoring warps are done.
                    cute.arch.barrier(
                        barrier_id=self.scan_done_barrier_id,
                        number_of_threads=self.scan_done_threads,
                    )
            load_k_producer_state = self._load_k_tile(
                common_params,
                qk_params,
                k_index,
                load_k_producer_state,
                (self._pool_row(r0), self._pool_row(r1)),
                first=cutlass.Int32(k_tile_count == k_tile_count_init),
                desc=(
                    self._desc_word(
                        total, k_index, k_tile_count, k_tile_count_init, desc_flags, primed
                    )
                    if cutlass.const_expr(self.tile_desc)
                    else None
                ),
            )
            if cutlass.const_expr(self.seam):
                if k_index == 0:
                    self._stamp_unit(qk_params.scan_progress, qk_params.unit, 7)
            elif k_tile_count == k_tile_count_init:
                self._stamp_unit(qk_params.scan_progress, qk_params.unit, 7)
            if k_tile_count == cutlass.min(k_tile_count_init, self.q_prefetch_tiles):
                self._prefetch_q(qk_params)
            if lane == 0:
                self._progress(
                    qk_params.scan_progress,
                    qk_params.scan_bidx,
                    6,
                    (row << 16) | (k_index + 1),
                )
                if k_tile_count_init == k_tile_count:
                    self._stamp_row(qk_params.scan_progress, qk_params.scan_bidx, row, 2)
                    self._row_event(qk_params.scan_progress, row * self.attn_mult, 5, first=True)
                if k_tile_count_init - k_tile_count == 15:
                    self._stamp_row(qk_params.scan_progress, qk_params.scan_bidx, row, 5)
                if k_tile_count == 1:
                    self._stamp_row(qk_params.scan_progress, qk_params.scan_bidx, row, 3)
            k_index += 1
            k_tile_count -= 1
            r0 = n0
            r1 = n1
            n0 = m0
            n1 = m1
        return load_k_producer_state




    @cute.jit
    def _gather_peer_v_conc(
        self, p: SimpleNamespace, tile_sched, work_tile, v_state: pipeline.PipelineState
    ):
        """``concurrent``: the peer re-read warp. Once a tile's QK is done, the peer's ids of the
        tile (its half's count in the descriptor) are read from the peer's queue, at the ids
        the earlier tiles' counts add up to, and their V blocks gathered as
        :meth:`_gather_peer_v_desc_32` does."""
        load_v_pipeline = p.load_v_pipeline
        if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
            self._rope_wait(p.states_base)
        lane = cute.arch.lane_idx()
        cta = cutlass.Int32(cute.arch.block_idx_in_cluster() % 2)
        ring = map_shared_rank(p.queue + self.Q_RING, 1 - cta)
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        stamps = SimpleNamespace(tile_trace=p.tile_trace, tile_base=0)
        tiles_addr = p.queue + self.Q_CTL + 4 * self.Q_TILES_W
        seq = cutlass.Int32(0)
        pos = cutlass.Int32(0)
        while work_tile.is_valid_tile:
            more = cutlass.Int32(1)
            while more != 0:
                # The tile's 32 slots of the peer's ring, read before its QK is waited for (a
                # ``shared::cluster`` round trip): they hold its ids if the K loader had formed
                # the tile by then (its ids were published before that).
                ahead = cute.arch.make_warp_uniform(cutlass.Int32(ld_shared_i32(tiles_addr) > seq))
                ids = ld_shared_cluster_i32(ring + self._q_slot(pos + lane) * 4)
                stage = v_state.index
                self._tile_stamp(stamps, seq, 5, ext=True)
                cute.arch.mbarrier_wait(qk_done0 + stage, (seq // self.load_k_stage) % 2)
                self._tile_stamp(stamps, seq, 18)
                desc = self._tile_desc(seq)
                more = 1 - self._desc_last(desc)
                valid = self._desc_half(desc, 1 - cta)
                if ahead == 0:
                    ids = ld_shared_cluster_i32(ring + self._q_slot(pos + lane) * 4)
                # (No lane-wise branch: the lanes past the peer's ids of the tile hold -1.)
                e = (ids + 1) * cutlass.Int32(lane < valid) - 1
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(p.kv_base, stage_lat, (e,), cta)
                load_v_pipeline.producer_commit(v_state)
                self._tile_stamp(stamps, seq, 19)
                v_state.advance()
                seq = seq + 1
                pos = pos + valid
                if lane == 0:
                    # (Hang diagnosis: the tiles re-read.)
                    self._progress(p.progress, cute.arch.block_idx()[0], 13, seq)
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state


    @cute.jit
    def load_tma_qk_32(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        load_k_producer_state: pipeline.PipelineState,
    ) -> pipeline.PipelineState:
        """:meth:`load_tma_qk` for tiles of 32 keys per CTA: tile k attends to keys ``[64 k, 64 k +
        64)`` of the row's list, this CTA copies keys ``64 k + 32 cta + [0, 32)``, lane ``l`` key
        ``l``. The entries of the tile four ahead (``entry_ahead``: the same keys ahead as two
        64-key tiles) are read while this tile's copies go out."""
        row = common_params.blk_coord[2]
        lane = cute.arch.lane_idx()
        tile_n = self.mma_qk_tiler[1]
        self._stamp_unit(qk_params.scan_progress, qk_params.unit, 10)
        total = self._row_count(qk_params.scan_states, row * self.attn_mult)
        if cutlass.const_expr(self.code_warmup):
            # The rehearsal unit: every key masked (its copies read nothing).
            if qk_params.dry != 0:
                total = cutlass.Int32(0)
        desc_flags = None
        if cutlass.const_expr(self.tile_desc):
            # The unit word of the unit whose first tile is the next one (as in
            # :meth:`load_tma_qk`).
            unit_word = ((row + 1) << self.UNIT_ROW_SHIFT) | total
            if cutlass.const_expr(self.stream_k):
                desc_flags = self._sk_unit_flags(qk_params.sk_unit, total)
                unit_word = unit_word | (
                    ((desc_flags >> self.DESC_CUT_BIT) & 1) << self.UNIT_CUT_BIT
                )
            st_shared_i32(
                qk_params.unit_word + (load_k_producer_state.count & (self.TILE_DESC_RING - 1)) * 4,
                unit_word,
            )
        list_addr = self._list_addr(qk_params.scan_lists, row * self.attn_mult)
        p = k_index * tile_n + qk_params.scan_cta * self.half_tile + lane
        # The first four tiles' entries load together with the count (masked once it is known).
        e0 = self._list_entry_any(list_addr, p)
        e1 = self._list_entry_any(list_addr, p + tile_n)
        e2 = self._list_entry_any(list_addr, p + 2 * tile_n)
        e3 = self._list_entry_any(list_addr, p + 3 * tile_n)
        e0 = self._mask_entry(e0, p, total)
        e1 = self._mask_entry(e1, p + tile_n, total)
        e2 = self._mask_entry(e2, p + 2 * tile_n, total)
        e3 = self._mask_entry(e3, p + 3 * tile_n, total)
        if cutlass.const_expr(self.list_v2):
            e0, e1, e2, e3 = self._entries_ready_32(list_addr, p, total, e0, e1, e2, e3)
            if cutlass.const_expr(not self.list_v2_tile_checks):
                if k_tile_count > 4:
                    self._written_wait(qk_params.scan_states, row * self.attn_mult)
        if cutlass.const_expr(self.attend_early):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trace_units):
            # (Once the count and the first entries landed.)
            if total >= 0 and e0 >= -2:
                self._stamp_unit(qk_params.scan_progress, qk_params.unit, 11)
        k_tile_count_init = k_tile_count
        if cutlass.const_expr(self.trace_tiles):
            if qk_params.unit == 0 and lane == 0:
                st_global_i32(
                    qk_params.scan_progress + cutlass.Int64(2440 * 8 + qk_params.scan_bidx) * 4,
                    globaltimer_lo(),
                )
        p = p + 3 * tile_n
        while k_tile_count > 0:
            p = p + tile_n
            m = cutlass.Int32(-1)
            if k_tile_count > 4:
                m = self._list_entry(list_addr, p, total)
            if cutlass.const_expr(self.list_v2_tile_checks):
                if k_tile_count_init - k_tile_count >= 4:
                    e0 = self._tile_entry_ready_32(list_addr, p - 4 * tile_n, total, e0)
            load_k_producer_state = self._load_k_tile(
                common_params,
                qk_params,
                k_index,
                load_k_producer_state,
                (self._pool_row(e0),),
                first=cutlass.Int32(k_tile_count == k_tile_count_init),
                desc=(
                    self._desc_word(total, k_index, k_tile_count, k_tile_count_init, desc_flags)
                    if cutlass.const_expr(self.tile_desc)
                    else None
                ),
            )
            if k_tile_count == k_tile_count_init:
                self._stamp_unit(qk_params.scan_progress, qk_params.unit, 7)
            if k_tile_count == cutlass.min(k_tile_count_init, self.q_prefetch_tiles):
                self._prefetch_q(qk_params)
            if lane == 0:
                self._progress(
                    qk_params.scan_progress,
                    qk_params.scan_bidx,
                    6,
                    (row << 16) | (k_index + 1),
                )
                if k_tile_count_init == k_tile_count:
                    self._stamp_row(qk_params.scan_progress, qk_params.scan_bidx, row, 2)
                    self._row_event(qk_params.scan_progress, row * self.attn_mult, 5, first=True)
                if k_tile_count_init - k_tile_count == 15:
                    self._stamp_row(qk_params.scan_progress, qk_params.scan_bidx, row, 5)
                if k_tile_count == 1:
                    self._stamp_row(qk_params.scan_progress, qk_params.scan_bidx, row, 3)
            k_index += 1
            k_tile_count -= 1
            e0 = e1
            e1 = e2
            e2 = e3
            e3 = m
        return load_k_producer_state

    @cute.jit
    def _list_bound(
        self,
        common_params: SimpleNamespace,
        k_index: cutlass.Int32,
        col: cutlass.Int32,
        desc=None,
    ) -> cutlass.Int32:
        """Valid keys of tile ``k_index`` in the half (64 columns) that holds column ``col``:
        tile ``k`` holds keys ``[128 k, 128 k + 128)`` of the row's ``scan_total`` keys (read
        once per work tile); with the tile's descriptor ``desc`` (``tile_desc``, a unit's last
        tile) that half's count in it."""
        if cutlass.const_expr(desc is not None):
            return self._desc_half(desc, cutlass.Int32(col >= self.half_tile))
        bound = common_params.scan_total - k_index * self.mma_qk_tiler[1]
        if col >= self.half_tile:
            bound = bound - self.half_tile
        return bound

    @cute.jit
    def _pair_keep_words(self, common_params: SimpleNamespace, k_index: cutlass.Int32):
        """Row pairs: the pair list's entries of tile ``k_index``'s 128 keys, lane ``l`` keys
        ``l + 32 q`` (for :meth:`_pair_keep_ballot`: this CTA's row's keep bits as four words,
        bit ``l`` of word ``q`` for key ``32 q + l``; entries past the list are masked by the
        list bound)."""
        base = common_params.list_base + cutlass.Int64(k_index * self.mma_qk_tiler[1]) * 4
        lane = cute.arch.lane_idx()
        return [ldg_cg(base + cutlass.Int64(lane + 32 * q) * 4) for q in range(4)]

    @cute.jit
    def _pair_keep_ballot(self, common_params: SimpleNamespace, k_index, entries: list):
        """The keep words of :meth:`_pair_keep_words`' entries of tile ``k_index`` (after the S
        wait, so their loads stay in flight across it). With ``list_v2`` an entry still -1 below
        the row's list is reloaded first (:meth:`_pair_entries_ready`): -1 carries both rows'
        bits."""
        if cutlass.const_expr(self.list_v2):
            entries = self._pair_entries_ready(common_params, k_index, entries)
        bit = self.PAIR_BIT_0 + cute.arch.block_idx_in_cluster() % 2
        return [
            cutlass.Int32(cute.arch.vote_ballot_sync(((e >> bit) & cutlass.Int32(1)) != 0))
            for e in entries
        ]

    @cute.jit
    def _pair_entries_ready(self, common_params: SimpleNamespace, k_index, entries: list):
        """``list_v2``: :meth:`_pair_keep_words`' entries of tile ``k_index``, reloaded while any
        below the row's ``scan_total`` keys is still -1 (read before its writer's store landed: a
        unit starts once the row's count is final). Past the S wait the tile's entries have
        landed (both CTAs' K loaders checked theirs before copying the tile's keys), so a reload
        finds them."""
        base = common_params.list_base + cutlass.Int64(k_index * self.mma_qk_tiler[1]) * 4
        lane = cute.arch.lane_idx()
        p0 = k_index * self.mma_qk_tiler[1] + lane
        total = common_params.scan_total
        e0, e1, e2, e3 = entries
        bad = (
            cutlass.Int32(e0 == -1) * cutlass.Int32(p0 < total)
            + cutlass.Int32(e1 == -1) * cutlass.Int32(p0 + 32 < total)
            + cutlass.Int32(e2 == -1) * cutlass.Int32(p0 + 64 < total)
            + cutlass.Int32(e3 == -1) * cutlass.Int32(p0 + 96 < total)
        )
        while cute.arch.vote_ballot_sync(bad != 0) != 0:
            nanosleep(cutlass.Int32(32))
            e0 = ldg_cg(base + cutlass.Int64(lane) * 4)
            e1 = ldg_cg(base + cutlass.Int64(lane + 32) * 4)
            e2 = ldg_cg(base + cutlass.Int64(lane + 64) * 4)
            e3 = ldg_cg(base + cutlass.Int64(lane + 96) * 4)
            bad = (
                cutlass.Int32(e0 == -1) * cutlass.Int32(p0 < total)
                + cutlass.Int32(e1 == -1) * cutlass.Int32(p0 + 32 < total)
                + cutlass.Int32(e2 == -1) * cutlass.Int32(p0 + 64 < total)
                + cutlass.Int32(e3 == -1) * cutlass.Int32(p0 + 96 < total)
            )
        return [e0, e1, e2, e3]

    @cute.jit
    def _list_first_masked_tile(self, common_params: SimpleNamespace) -> cutlass.Int32:
        """Only the row's last tile can hold columns past its ``scan_total`` keys."""
        return common_params.scan_total // self.mma_qk_tiler[1]

    # ----------------------------------------------------------------------------------------
    # Attention work tiles: the row's exact tile count, once its lists are complete.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def _row_tiles(
        self, rows: SimpleNamespace, row: cutlass.Int32, poll_ns: int = 64
    ) -> cutlass.Int32:
        """128-key tiles row ``row`` attends to, ``ceil(count / 128)`` (at least one), once all of
        the row's steps are counted. Every warp computes it (lane 0 polls every ``poll_ns``,
        then broadcasts), and all of them read the same final count. With ``unit_shared`` lane 0
        takes the count from the K loader's unit word if that names the row (the K loader's
        own call finds its previous row there and polls)."""
        n = cutlass.Int32(0)
        if cutlass.const_expr(self.unit_shared):
            # (Taken here: a namespace must not be read inside lane 0's branch.)
            unit_word = cutlass.Int32(rows.sk_pre.iterator.toint())
        if cute.arch.lane_idx() == 0:
            qrow = row * self.attn_mult
            total = cutlass.Int32(0)
            if cutlass.const_expr(self.unit_shared):
                w = ld_shared_i32(unit_word)
                total = w & ((1 << self.UNIT_ROW_SHIFT) - 1)
                if (w >> self.UNIT_ROW_SHIFT) != row + 1:
                    total = self._row_poll(rows, qrow, poll_ns)
            elif cutlass.const_expr(not self.row_clusters and not self.attend_only):
                total = self._row_poll(rows, qrow, poll_ns)
            else:
                total = self._row_count(rows.states_base, qrow)
            n = cutlass.max(
                (total + self.mma_qk_tiler[1] - 1) // self.mma_qk_tiler[1], cutlass.Int32(1)
            )
        # Orders the other lanes' reads of the row's lists and counts after lane 0's acquire.
        cute.arch.sync_warp()
        return cute.arch.make_warp_uniform(cute.arch.shuffle_sync(n, 0))

    @cute.jit
    def _row_total(self, rows: SimpleNamespace, row: cutlass.Int32) -> cutlass.Int32:
        """Keys in attention row ``row``'s final list (:meth:`_row_count`), for a role at its
        unit's start (after :meth:`_row_tiles`): with ``unit_shared`` from the K loader's unit
        word if that names the row, loaded only if not (predicated loads: no branch); with
        ``tile_desc`` the list's capacity, without a load."""
        qrow = row * self.attn_mult
        if cutlass.const_expr(self.tile_desc):
            # (No count at a unit's start: the tiles' descriptors bound the last tile's keys.)
            return cutlass.Int32(self.list_cap)
        if cutlass.const_expr(self.unit_shared):
            w = ld_shared_i32(cutlass.Int32(rows.sk_pre.iterator.toint()))
            miss = cutlass.Int32((w >> self.UNIT_ROW_SHIFT) != row + 1)
            state = self._state_addr(rows.states_base, qrow)
            total = ldg_cg_or(state, miss, w & ((1 << self.UNIT_ROW_SHIFT) - 1))
            if cutlass.const_expr(self.sink_keys > 0):
                total = total + ldg_cg_or(state + self.SINK_WORD * 4, miss, 0)
            return cutlass.min(total, cutlass.Int32(self.list_cap))
        return self._row_count(rows.states_base, qrow)

    @cute.jit
    def _row_poll(self, rows: SimpleNamespace, qrow, poll_ns: int) -> cutlass.Int32:
        """Keys in query row ``qrow``'s final list, as :meth:`_row_count`, once all of the row's
        steps are counted (polled every ``poll_ns``; one lane's)."""
        # The row's count (word 0) and counted steps (word 1) in one acquire load.
        state = self._state_addr(rows.states_base, qrow)
        target = self._done_target(self._scan_len(rows.ctx, qrow // self.scan_qn))
        v = ld_acquire_gpu_b64(state)
        while cutlass.Int32(v >> 32) < target:
            nanosleep(cutlass.Int32(poll_ns))
            v = ld_acquire_gpu_b64(state)
        total = cutlass.Int32(v & cutlass.Int64(0xFFFFFFFF))
        if cutlass.const_expr(self.sink_keys > 0):
            total = total + ldg_cg(state + self.SINK_WORD * 4)
        return cutlass.min(total, cutlass.Int32(self.list_cap))

    @cute.jit
    def _row_count(self, states_base: cutlass.Int64, row: cutlass.Int32) -> cutlass.Int32:
        """Keys in row ``row``'s final list (capped at ``k_cap``; with ``sink_keys`` its sink keys
        too; call once the row is done, see :meth:`_row_tiles`)."""
        state = self._state_addr(states_base, row)
        if cutlass.const_expr(self.sink_keys > 0):
            return cutlass.min(
                ldg_cg(state) + ldg_cg(state + self.SINK_WORD * 4), cutlass.Int32(self.list_cap)
            )
        return cutlass.min(ldg_cg(state), cutlass.Int32(self.list_cap))

    @cute.jit
    def _loader_k_tile_count(
        self,
        rows: SimpleNamespace,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        blk_coord: cute.Coord,
        tile_sched,
        dry=None,
    ):
        """:meth:`_row_k_tile_count` for the K loader, which polls its unit's row also with
        ``tile_desc``. With stream-K a piece without tiles then counts one: the void unit's
        masked tile."""
        if cutlass.const_expr(self.concurrent):
            # (No poll: the unit's tiles come as its ids are enqueued.)
            return self._row_k_tile_count(rows, split_kv, cache_seqs, blk_coord, tile_sched)
        if cutlass.const_expr(self.tile_desc and self.stream_k):
            k_index, k_tile_count, local_split_kv, q_begin, q_len, valid_q_rows = (
                self._row_k_tile_count_poll(
                    rows, split_kv, cache_seqs, blk_coord, tile_sched, dry=dry
                )
            )
            k_tile_count = cute.arch.make_warp_uniform(cutlass.max(k_tile_count, 1))
            return k_index, k_tile_count, local_split_kv, q_begin, q_len, valid_q_rows
        if cutlass.const_expr(self.tile_desc):
            return self._row_k_tile_count_poll(
                rows, split_kv, cache_seqs, blk_coord, tile_sched, dry=dry
            )
        return self._row_k_tile_count(rows, split_kv, cache_seqs, blk_coord, tile_sched, dry=dry)

    @cute.jit
    def _row_k_tile_count(
        self,
        rows: SimpleNamespace,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        blk_coord: cute.Coord,
        tile_sched,
        poll_ns: int = 64,
        dry=None,
    ):
        """K2's ``get_k_tile_count`` for a row whose length is its finished lists' tile count:
        ``(k_index, k_tile_count, split_kv, q_begin, q_len, valid_q_rows)``; with stream-K the
        current unit of ``tile_sched``. Records the row's attended keys in ``cache_seqs`` for
        the split-KV reduction. ``dry`` (``code_warmup``) 1: the rehearsal unit, WARMUP_TILES
        tiles from the first, without polling or recording the row. With ``tile_desc`` a role
        does not learn its unit's tiles here: one tile (every unit has one), the others by the
        tiles' descriptors (:meth:`_tiles_left`); only the K loader polls
        (:meth:`_loader_k_tile_count`)."""
        if cutlass.const_expr(self.tile_desc):
            return (
                # (The unit's first tile in its row: the plan's, with stream-K.)
                tile_sched.off if cutlass.const_expr(self.stream_k) else cutlass.Int32(0),
                cutlass.Int32(1),
                split_kv,
                cutlass.Int32(0),
                cutlass.Int32(self.seq_len_q),
                self.get_valid_q_rows(blk_coord[1]),
            )
        return self._row_k_tile_count_poll(
            rows, split_kv, cache_seqs, blk_coord, tile_sched, poll_ns, dry
        )

    @cute.jit
    def _row_k_tile_count_poll(
        self,
        rows: SimpleNamespace,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        blk_coord: cute.Coord,
        tile_sched,
        poll_ns: int = 64,
        dry=None,
    ):
        """:meth:`_row_k_tile_count` from the row's state."""
        row = blk_coord[2]
        if cutlass.const_expr(dry is None):
            n = self._row_tiles(rows, row, poll_ns)
        else:
            n = cutlass.Int32(self.WARMUP_TILES)
            if dry == 0:
                n = self._row_tiles(rows, row, poll_ns)
        k_index = cutlass.Int32(0)
        k_tile_count = cutlass.Int32(0)
        if cutlass.const_expr(self.stream_k):
            # The unit's planned tiles; the row's last piece also takes any past the plan.
            k_index = tile_sched.off
            take = tile_sched.take()
            last = cutlass.Int32(k_index + take == tile_sched.planned())
            end = cutlass.min(k_index + take, n) * (1 - last) + n * last
            k_tile_count = cute.arch.make_warp_uniform(cutlass.max(end - k_index, 0))
        else:
            if cutlass.const_expr(dry is None):
                if cute.arch.lane_idx() == 0 and blk_coord[3] == 0:
                    cache_seqs[row] = n * self.mma_qk_tiler[1]
            else:
                if cute.arch.lane_idx() == 0 and blk_coord[3] == 0 and dry == 0:
                    cache_seqs[row] = n * self.mma_qk_tiler[1]
            k_tile_per_cta = (n + split_kv - 1) // split_kv
            k_index = blk_coord[3] * k_tile_per_cta
            k_tile_count = cutlass.max(cutlass.min(n, k_index + k_tile_per_cta) - k_index, 0)
            if cutlass.const_expr(dry is not None):
                if dry != 0:
                    k_tile_count = n
        return (
            k_index,
            k_tile_count,
            split_kv,
            cutlass.Int32(0),
            cutlass.Int32(self.seq_len_q),
            self.get_valid_q_rows(blk_coord[1]),
        )

    # Tiles of the warm-up pair's rehearsal unit (``code_warmup``): two, so the second tile's
    # softmax group and the O rescale run as well.
    WARMUP_TILES = 2


    @cute.jit
    def _rope_ctas(self, tile_sched_params) -> cutlass.Int32:
        """CTAs that take a RoPE share and count it: all but a warm-up pair (``code_warmup``)."""
        n = cute.arch.grid_dim()[0]
        if cutlass.const_expr(self.code_warmup):
            n = n - 2 * self._warmup_launch(tile_sched_params)
        return n



    def _take_regs(self, n):
        """A warp still at the launch's register count takes ``n`` registers. A count below
        the launch's has to be a decrease (an "increase" to it is an illegal instruction). The
        launch's own count is stated too, as an increase: without an instruction of its own a
        role's code is compiled inside the smallest count of the paths that reach it."""
        if n >= self.launch_reg_num:
            cute.arch.setmaxregister_increase(n)
        else:
            cute.arch.setmaxregister_decrease(n)

    @cute.jit
    def _scan_score_role(self, scan: SimpleNamespace, tmem, tidx, warp_idx):
        """The scan's scoring, in the scoring groups' warps."""
        # Scoring group of this warp (scan_groups: not a scoring warp).
        group = cutlass.Int32(self.scan_groups)
        for g in cutlass.range_constexpr(self.scan_groups):
            if warp_idx // 4 == self.scan_group_warps[g][0] // 4:
                group = cutlass.Int32(g)
        if group < self.scan_groups:
            self.scan_score(self._epilogue_scan_view(scan, tmem.retrieve_ptr(Float16), tidx), group)
            if warp_idx % 4 == 0:
                for g in cutlass.range_constexpr(min(self.scan_groups, 2)):
                    if group == g:
                        self._stamp_scan_end(scan, 4 + g)

    @cute.jit
    def _issue_first_q(
        self, scan: SimpleNamespace, rows: SimpleNamespace, first_q: SimpleNamespace
    ):
        """``early_q``: the first unit's Q loads, issued during the scan phase by the QK warp
        (once it is past its scan MMAs, or at once with ``role_layout``, where it has none)."""
        if cutlass.const_expr(self.any_gate):
            # The unit's Q takes the gate's buffers.
            self._gate_release(
                cute.recast_ptr(first_q.storage.smem_p.data_ptr(), dtype=cutlass.Int64)
                + self._scan_ctrl_layout()[5]
            )
        first = self._attn_scheduler(first_q.tile_sched_params, rows).initial_work_tile_info()
        if first.is_valid_tile:
            if cutlass.const_expr(self.fuse_rope):
                # The queries are the rope warps' (every CTA's).
                self._rope_wait(scan.states_base)
            self._issue_unit_q(
                SimpleNamespace(
                    blk_coord=first.tile_idx,
                    load_q_pipeline=first_q.load_q_pipeline,
                    tile_trace=first_q.progress_base + 3000 * 8 * 4,
                    tile_base=cutlass.Int32(0),
                ),
                first_q.qk,
                pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_q_stage),
            )

    def _softmax_unit(self, work_tile, warp_idx):
        """Whether a softmax warp takes the work unit ``work_tile``: every valid one, or with
        ``one_softmax`` only in the first warpgroup."""
        if self.one_softmax:
            return work_tile.is_valid_tile & (warp_idx < self.second_compute_warp_ids[0])
        return work_tile.is_valid_tile

    @cute.jit
    def _softmax_keys(self, rows: SimpleNamespace, row, k_index, k_tile_count) -> cutlass.Int32:
        """The keys the softmax warps see (``K``): the row's (:meth:`_row_keys`), or with stream-K
        the end of the current unit, so its last tile is the final one of K2's non-split path
        (a split's per-tile last-tile branches cost ~20% of the softmax). Masking follows the
        row's list (``scan_total``) either way. (With ``tile_desc`` the unit's end comes with
        its last tile's descriptor.)"""
        if cutlass.const_expr(self.stream_k and not self.tile_desc):
            return (k_index + k_tile_count) * self.mma_qk_tiler[1]
        return self._row_keys(rows, row)

    @cute.jit
    def _row_keys(self, rows: SimpleNamespace, row: cutlass.Int32) -> cutlass.Int32:
        """Keys in the 128-key tiles row ``row`` attends to (its finished list's tile count),
        read after the row's steps are all counted."""
        total = self._row_total(rows, row)
        return (
            cutlass.max((total + self.mma_qk_tiler[1] - 1) // self.mma_qk_tiler[1], 1)
            * self.mma_qk_tiler[1]
        )

    # ----------------------------------------------------------------------------------------
    # Stream-K attention.
    # ----------------------------------------------------------------------------------------
    @cute.jit
    def _plan_tiles(self, length: cutlass.Int32) -> cutlass.Int32:
        """Planned attention tiles of a row of ``length`` keys: its expected kept keys
        (``min(length, topk)``) in 128-key tiles, at least one and at most ``k_cap / 128``. The
        actual count can differ; the plan only balances the work."""
        # A pair's union: about 1.5 rows' worth.
        kept = cutlass.min(length, cutlass.Int32(self.topk * (3 if self.pair_rows else 2) // 2))
        return cutlass.min(
            cutlass.max((kept + self.mma_qk_tiler[1] - 1) // self.mma_qk_tiler[1], 1),
            cutlass.Int32(self.list_cap // self.mma_qk_tiler[1]),
        )

    @cute.jit
    def _row_at(self, mCtxLens: cute.Tensor, x: cutlass.Int32):
        """The row holding planned tile ``x`` of all rows' planned tiles (rows in order), the
        planned tile it starts at and its planned tiles: ``(row, start, p)`` (``row = batch``
        past the last row). Running sums of the rows' plans, 32 rows at a time, unrolled so
        the lengths' loads go out together (one L2 round trip, ~1 us under load)."""
        lane = cute.arch.lane_idx()
        batch = mCtxLens.shape[0]
        row = batch
        start0 = cutlass.Int32(0)
        p0 = cutlass.Int32(1)
        carry = cutlass.Int32(0)
        for base in cutlass.range(0, batch, 32, unroll=4):
            r = base + lane
            n = cutlass.Int32(0)
            if r < batch:
                n = self._plan_tiles(mCtxLens[r])
            incl = n
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if lane >= (1 << d):
                    incl += up
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= x and x < start + n)
            if hit != 0 and row == batch:
                first = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
                row = base + first
                start0 = cute.arch.shuffle_sync(start, first)
                p0 = cute.arch.shuffle_sync(n, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        return row, start0, p0

    @staticmethod
    def sk_plan_max(topk: int, pair_rows: bool, list_tiles: int) -> int:
        """The most 128-key tiles a row plans (:meth:`_plan_tiles` of a row of ``topk`` keys or
        longer; a pair's union about 1.5 rows' worth), at most its list's ``list_tiles``."""
        plan_keys = topk * 3 // 2 if pair_rows else topk
        return min(max((plan_keys + 127) // 128, 1), list_tiles)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def sk_max_units(rows: int, clusters: int, plan: int) -> int:
        """The most work units a cluster runs in the stream-K plan of ``rows`` rows that each
        plan ``plan`` tiles (:meth:`_attn_range` with ``sk_min_share`` = ``plan``). A share
        that ends past a row edge by up to ``SK_SNAP`` tiles is snapped back onto it, so its
        neighbour starts that row too."""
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

    # Register table of all rows' tiles (``_tile_table``): rows per lane.
    SK_TABLE_LANE_ROWS = 16

    @cute.jit
    def _row_table(self, mCtxLens: cute.Tensor) -> SimpleNamespace:
        """All rows' plans in registers (``sk_share_regs``; ``_tile_table``). Every length is
        loaded before the first is used: one L2 round trip."""
        lane = cute.arch.lane_idx()
        batch = mCtxLens.shape[0]
        r = self.SK_TABLE_LANE_ROWS
        lens = [mCtxLens[cutlass.min(r * lane + j, batch - 1)] for j in range(r)]
        return self._tile_table([self._plan_tiles(x) for x in lens], batch)

    @cute.jit
    def _kept_tiles(self, mStates: cute.Tensor, row) -> cutlass.Int32:
        """128-key tiles attention row ``row`` attends to (``_row_tiles``' count, read once the
        row's list is counted; ``sk_kept``), from the rows' states tensor."""
        total = self._row_count(mStates.iterator.toint(), row * self.attn_mult)
        return cutlass.max(
            (total + self.mma_qk_tiler[1] - 1) // self.mma_qk_tiler[1], cutlass.Int32(1)
        )

    @cute.jit
    def _kept_wait(self, rows: SimpleNamespace, poll_ns: int = 256):
        """Wait until every row's steps are counted (``sk_kept``): each poll loads all of a
        lane's rows' states at once (one L2 round trip: the loads are unconditional, slots past
        the rows load rows spread over all of them, so that no state line takes a CTA's 16
        lanes' loads at once), then a fence orders the counts' reads after them."""
        lane = cute.arch.lane_idx()
        batch = rows.lens.shape[0]
        r = self.SK_TABLE_LANE_ROWS
        addrs = []
        targets = []
        for j in cutlass.range_constexpr(r):
            qrow = (r * lane + j) % batch * self.attn_mult
            addrs.append(self._state_addr(rows.states_base, qrow))
            targets.append(self._done_target(self._scan_len(rows.ctx, qrow // self.scan_qn)))
        left = cutlass.Int32(1)
        while left != 0:
            late = cutlass.Int32(0)
            for j in cutlass.range_constexpr(r):
                v = ld_relaxed_gpu_b64(addrs[j])
                late = late + cutlass.Int32(cutlass.Int32(v >> 32) < targets[j])
            left = cutlass.Int32(cute.arch.vote_ballot_sync(late > 0))
            if left != 0:
                nanosleep(cutlass.Int32(poll_ns))
        fence_gpu()

    @cute.jit
    def _kept_table(self, rows: SimpleNamespace) -> SimpleNamespace:
        """``_tile_table`` of the rows' kept tiles once every row is counted (``_kept_wait``),
        and ``most``, the most tiles of a row. A row's keys are counted as :meth:`_row_count`
        counts them (with ``sink_keys`` its sink keys too), so the shares, the units that walk
        them (:meth:`_kept_tiles`) and the attention (:meth:`_row_tiles`) see the same tiles."""
        lane = cute.arch.lane_idx()
        batch = rows.lens.shape[0]
        r = self.SK_TABLE_LANE_ROWS
        # Every count loaded before the first is used (slots past the rows: rows spread over all
        # of them, unused).
        states = [
            self._state_addr(rows.states_base, (r * lane + j) % batch * self.attn_mult)
            for j in range(r)
        ]
        counts = [ldg_cg(state) for state in states]
        sinks = [None] * r
        if cutlass.const_expr(self.sink_keys > 0):
            sinks = [ldg_cg(state + self.SINK_WORD * 4) for state in states]
        tiles = []
        for j in cutlass.range_constexpr(r):
            total = counts[j]
            if cutlass.const_expr(self.sink_keys > 0):
                total = total + sinks[j]
            total = cutlass.min(total, cutlass.Int32(self.list_cap))
            tiles.append(
                cutlass.max(
                    (total + self.mma_qk_tiler[1] - 1) // self.mma_qk_tiler[1], cutlass.Int32(1)
                )
            )
        table = self._tile_table(tiles, batch)
        most = cutlass.Int32(1)
        for j in cutlass.range_constexpr(r):
            most = cutlass.max(most, table.ns[j])
        for d in cutlass.range_constexpr(5):
            most = cutlass.max(most, cute.arch.shuffle_sync_bfly(most, offset=1 << d))
        table.most = most
        return table

    @cute.jit
    def _tile_table(self, tiles, batch) -> SimpleNamespace:
        """The register table of all rows' tiles (at most ``SK_TABLE_LANE_ROWS`` x 32 rows):
        lane ``l`` holds rows ``R l`` to ``R l + R - 1`` (``tiles[j]`` row ``R l + j``'s), their
        tiles ``ns`` (0 past the rows) and first tiles ``starts``, its rows' first tile ``base``
        and tiles ``sum``; ``total`` is all rows' tiles. One warp scan of the lanes' sums."""
        lane = cute.arch.lane_idx()
        r = self.SK_TABLE_LANE_ROWS
        ns = [tiles[j] * cutlass.Int32(r * lane + j < batch) for j in range(r)]
        own = cutlass.Int32(0)
        for j in cutlass.range_constexpr(r):
            own = own + ns[j]
        incl = own
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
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
    def _row_find(self, mCtxLens: cute.Tensor, x: cutlass.Int32, table=None):
        """:meth:`_row_at`, from the register table (``_tile_table``) when one is given: the
        lane whose rows hold tile ``x``, then its row."""
        row = cutlass.Int32(mCtxLens.shape[0])
        start0 = cutlass.Int32(0)
        p0 = cutlass.Int32(1)
        if cutlass.const_expr(table is None):
            row, start0, p0 = self._row_at(mCtxLens, x)
        else:
            lane = cute.arch.lane_idx()
            r = self.SK_TABLE_LANE_ROWS
            hit = cute.arch.vote_ballot_sync(
                table.sum > 0 and table.base <= x and x < table.base + table.sum
            )
            mine_row = cutlass.Int32(0)
            mine_start = cutlass.Int32(0)
            mine_p = cutlass.Int32(1)
            for j in cutlass.range_constexpr(r):
                n = table.ns[j]
                start = table.starts[j]
                if n > 0 and start <= x and x < start + n:
                    mine_row = r * lane + j
                    mine_start = start
                    mine_p = n
            if hit != 0:
                first = cutlass.Int32(cute.arch.popc((hit & (-hit)) - 1))
                row = cute.arch.shuffle_sync(mine_row, first)
                start0 = cute.arch.shuffle_sync(mine_start, first)
                p0 = cute.arch.shuffle_sync(mine_p, first)
        return row, start0, p0

    @cute.jit
    def _snap(self, mCtxLens: cute.Tensor, x: cutlass.Int32, table=None) -> cutlass.Int32:
        """Share boundary ``x`` moved to the edge of its row when it cuts fewer than
        ``sk_snap`` tiles off either side: a piece that short costs its cluster more (unit
        start, piece epilogue, combine) than the tiles it balances."""
        row, start, p = self._row_find(mCtxLens, x, table)
        y = x
        if row < mCtxLens.shape[0]:
            if x - start < self.sk_snap:
                y = start
            elif start + p - x < self.sk_snap:
                y = start + p
        return y

    @cute.jit
    def _attn_range(self, mCtxLens: cute.Tensor, cluster, clusters, v3=None, table=None):
        """This cluster's stream-K share ``[g0, g1)`` of all rows' planned tiles (rows in
        order), the row and planned tile it starts at and that row's planned tiles: ``(row0,
        off0, p0, g0, g1)``. The first ``sharing`` clusters get equal shares of at least
        ``sk_min_share`` tiles, the others none, and every boundary is snapped to a row edge
        within ``sk_snap`` tiles (:meth:`_snap`; neighbours compute the same boundary). With
        ``table`` (``_row_table``) the rows' plans come from registers instead of walks over
        the lengths."""
        lane = cute.arch.lane_idx()
        batch = mCtxLens.shape[0]
        total = cutlass.Int32(0)
        if cutlass.const_expr(table is not None):
            total = table.total
        else:
            for r in cutlass.range(lane, batch, 32, unroll=4):
                total = total + self._plan_tiles(mCtxLens[r])
            for s in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        if cutlass.const_expr(self.v3_split):
            g0, g1 = self._v3_share(mCtxLens, cluster, clusters, total, *v3, table=table)
        else:
            mins = cutlass.Int32(self.sk_min_share)
            if cutlass.const_expr(self.sk_kept and table is not None):
                # Kept tiles: shares of at least the longest row's, so a row is still cut at
                # most once.
                mins = table.most
            sharing = cutlass.min(clusters, cutlass.max(total // mins, 1))
            g0 = self._snap(mCtxLens, cutlass.min((cluster * total) // sharing, total), table)
            g1 = self._snap(mCtxLens, cutlass.min(((cluster + 1) * total) // sharing, total), table)
        row0, start0, p0 = self._row_find(mCtxLens, g0, table)
        # The same in every lane: marked so the work loops stay on the uniform datapath (as
        # vector values they cost ~40 instructions and some spills per tile in the softmax).
        u = cute.arch.make_warp_uniform
        return u(row0), u(g0 - start0), u(p0), u(g0), u(g1)


    @cute.jit
    def _attn_scheduler(self, tile_sched_params, rows: SimpleNamespace, share=None):
        """The attention work scheduler of this CTA: K2's static one, or with ``stream_k`` this
        cluster's share of all rows' planned tiles. With ``share`` (shared memory, the
        correction warps) also records this cluster (``_sk_piece``). After a scan the share
        comes from shared memory (``rows.sk_pre``). With ``concurrent`` the rows the pair
        scans (:meth:`_scan_range_conc`): equal runs of consecutive rows (the runner gives it
        a multiple of the pairs)."""
        if cutlass.const_expr(self.concurrent):
            u = cute.arch.make_warp_uniform
            per = rows.lens.shape[0] // (cute.arch.grid_dim()[0] // 2)
            return RowRunScheduler(u(cute.arch.block_idx()[0] // 2 * per), u(per))
        if cutlass.const_expr(self.stream_k):
            bidx = cute.arch.block_idx()[0]
            u = cute.arch.make_warp_uniform
            row0, off0, p0, g0, g1 = [u(rows.sk_pre[8 + i]) for i in range(5)]
            if cutlass.const_expr(share is not None):
                if cute.arch.lane_idx() == 0:
                    share[3] = bidx // 2
                cute.arch.sync_warp()
            states = rows.states if cutlass.const_expr(self.sk_kept) else None
            return StreamKScheduler(self, rows.lens, row0, off0, p0, g1 - g0, states=states)
        if cutlass.const_expr(self.row_clusters):
            return _SplitFastestTileScheduler(
                tile_sched_params,
                cute.arch.block_idx()[0],
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
            )
        return create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )

    @cute.jit
    def _sk_piece(self, common_params: SimpleNamespace, acc_lse, tail=None) -> SimpleNamespace:
        """The stream-K piece of the current unit (correction warps; from the scheduler state in
        ``common_params``, or with ``tail`` from the unit's descriptor: 1 for the row's tail).
        A cut row has two pieces (``sk_min_share``): its tail starts inside
        it, at a cluster's share start, so it is that cluster's first unit (slot ``2 c``); its
        head ends inside it, at the share end of the cluster before, as that cluster's last unit
        (slot ``2 c + 1``). Also the planned end of the piece and the addresses the combine
        needs."""
        c = cute.arch.make_warp_uniform(common_params.sk_share[3])
        if cutlass.const_expr(tail is None):
            tail = cutlass.Int32(common_params.sk_off > 0)
        take = cutlass.min(common_params.sk_p - common_params.sk_off, common_params.sk_rem)
        return SimpleNamespace(
            row=common_params.sk_row,
            cta=cute.arch.block_idx()[0] % 2,
            tail=tail,
            end=common_params.sk_off + take,
            slot=2 * c + 1 - tail,
            # The other piece: the head on cluster c - 1 (slot 2 c - 1) or the tail on c + 1.
            other_slot=2 * c + 2 - 3 * tail,
            states_base=common_params.states_base,
            ws_o=common_params.mAccO.iterator.toint(),
            ws_lse=acc_lse.iterator.toint(),
            out=common_params.mO.iterator.toint(),
            progress=common_params.progress,
        )

    @cute.jit
    def epilogue(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """K2's epilogue; with stream-K a whole row's output goes straight to ``mO``, and the
        pieces of a cut row write their partial outputs and LSEs (base 2) to their slots or,
        the one that started last, combine them with its own output (:meth:`_sk_cut_epilogue`)."""
        self._stamp_unit(common_params.progress, common_params.unit, 2)
        if cutlass.const_expr(not self.stream_k):
            if cutlass.const_expr(self.cluster_combine):
                mma_o_consumer_state = FloodgateSparseMlaDecodeFP8.epilogue(
                    self, common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
            elif cutlass.const_expr(common_params.mAccO is None):
                mma_o_consumer_state = self._whole_epilogue(
                    common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
            elif cutlass.const_expr(self.sc_compact):
                mma_o_consumer_state = self._split_combine_tmem_compact(
                    common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
            elif cutlass.const_expr(self.split_combine and self.split_combine_tmem):
                mma_o_consumer_state = self._split_combine_tmem_epilogue(
                    common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
            elif cutlass.const_expr(self.split_combine):
                mma_o_consumer_state = self._split_combine_epilogue(
                    common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
            else:
                mma_o_consumer_state = FloodgateSparseMlaDecodeFP8.epilogue(
                    self, common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
            self._stamp_unit(common_params.progress, common_params.unit, 3)
            return mma_o_consumer_state
        whole = SimpleNamespace(**vars(common_params))
        whole.mAccO = None
        # A whole row: the unit holds all its planned tiles.
        if common_params.sk_off == 0 and common_params.sk_rem >= common_params.sk_p:
            mma_o_consumer_state = self._whole_epilogue(
                whole, epilogue_params, mma_o_consumer_state, row_sum, row_max
            )
        else:
            mma_o_consumer_state = self._sk_cut_epilogue(
                common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
            )
        self._stamp_unit(common_params.progress, common_params.unit, 3)
        return mma_o_consumer_state

    @cute.jit
    def _sk_arrive_desc(
        self, states_base: cutlass.Int64, row, share, tidx: cutlass.Int32, seq: cutlass.Int32
    ):
        """``tile_desc``: :meth:`_sk_arrive` from the K loader's unit word instead of the
        scheduler's state. The correction warps' lead thread waits for the word of the unit
        whose first tile has number ``seq`` (row ``row``; published before that tile's K stage
        is taken, so before the unit's first correction factor) and counts the arrival if the
        word says cut piece. Its round trip overlaps the unit's first tile, as today."""
        if tidx % (self.num_compute_warps * self.threads_per_warp) == 0:
            word = self._desc_base + ((seq & (self.TILE_DESC_RING - 1)) - self.TILE_DESC_WORD) * 4
            w = ld_shared_i32(word)
            while self._unit_word_row(w) != row + 1:
                nanosleep(cutlass.Int32(64))
                w = ld_shared_i32(word)
            if (w >> self.UNIT_CUT_BIT) & 1 != 0:
                cta = cute.arch.block_idx()[0] % 2
                share[4] = atom_add_global(
                    self._state_addr(states_base, row * self.attn_mult) + (7 + cta) * 4,
                    cutlass.Int32(1),
                )

    @cute.jit
    def _epilogue_desc(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
        desc: cutlass.Int32,
    ) -> pipeline.PipelineState:
        """``tile_desc``: the epilogue of the unit whose last tile has descriptor ``desc``.
        With stream-K the descriptor's flags say what becomes of the unit's output: a whole
        row's goes to ``mO``, a cut piece's to the cut-row combine
        (:meth:`_sk_cut_epilogue`), and a void unit's O stages are freed unread."""
        if cutlass.const_expr(not self.stream_k):
            return self.epilogue(
                common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
            )
        self._stamp_unit(common_params.progress, common_params.unit, 2)
        whole = SimpleNamespace(**vars(common_params))
        whole.mAccO = None
        if (desc >> self.DESC_VOID_BIT) & 1 != 0:
            mma_o_consumer_state = self._void_epilogue(common_params, mma_o_consumer_state)
        else:
            if (desc >> self.DESC_CUT_BIT) & 1 != 0:
                mma_o_consumer_state = self._sk_cut_epilogue(
                    common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max, desc
                )
            else:
                mma_o_consumer_state = self._whole_epilogue(
                    whole, epilogue_params, mma_o_consumer_state, row_sum, row_max
                )
        self._stamp_unit(common_params.progress, common_params.unit, 3)
        return mma_o_consumer_state

    @cute.jit
    def _void_epilogue(
        self, common_params: SimpleNamespace, mma_o_consumer_state: pipeline.PipelineState
    ) -> pipeline.PipelineState:
        """The epilogue of a void unit (``DESC_VOID_BIT``): its O stages are freed unread."""
        for _ in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
            common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
            mma_o_consumer_state.advance()
        return mma_o_consumer_state

    @cute.jit
    def _whole_epilogue(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """K2's epilogue of a whole row (output dtype, no LSE), releasing each D tile's TMEM as
        soon as it is in registers rather than after its stores."""
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        exchange = common_params.smem_exchange
        if cutlass.const_expr(self.warps_in_n == 2):
            # Each half of the threads summed its half of the columns (as in K2's epilogue).
            exchange[tidx] = row_sum
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            row_sum = row_sum + exchange[(tidx + nthr // 2) % nthr]
        scale = epilogue_params.output_scale * cute.arch.rcp_approx(row_sum)
        for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
            self._whole_store_d_tile(common_params, mma_o_consumer_state, iter_n, scale)
            mma_o_consumer_state.advance()
        return mma_o_consumer_state

    @cute.jit
    def _whole_store_d_tile(
        self,
        common_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        iter_n: cutlass.Int32,
        scale: cutlass.Float32,
    ):
        """Store D tile ``iter_n`` of a whole row's output, scaled by ``scale``, releasing its
        TMEM once it is in registers."""
        common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
        tmem_load_tiled_copy, _, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, iter_n
        )
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
        if cutlass.const_expr(self.trace_units):
            # (The unit's O halves read out of tensor memory and released: words 14, 15.)
            if iter_n == 0:
                self._stamp_unit(common_params.progress, common_params.unit, 14)
            else:
                self._stamp_unit(common_params.progress, common_params.unit, 15)
        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            tTR_rAcc[i] = tTR_rAcc[i] * scale
        tR2G_rO = cute.make_fragment_like(tTR_gO, self.o_dtype)
        tR2G_rO.store(tTR_rAcc.load().to(self.o_dtype))
        if cute.elem_less(tTR_cO[0][0], common_params.H):
            self._store_row_segment(tR2G_rO, tTR_gO)

    @cute.jit
    def _sk_arrive(self, states_base: cutlass.Int64, tile_sched, share, tidx: cutlass.Int32):
        """Correction warps, at the start of a stream-K unit with tiles that holds a piece of a
        cut row: count its arrival (``states[row, 7 + CTA]``) and keep the earlier arrivals in
        ``share[4]`` for its epilogue (:meth:`_sk_cut_epilogue`). Pieces arrive in the order
        their units start; the atomic's round trip overlaps the unit's first tile."""
        cut = (tile_sched.off != 0) | (tile_sched.rem < tile_sched.p)
        if cut & (tidx % (self.num_compute_warps * self.threads_per_warp) == 0):
            row = tile_sched.row * self.attn_mult
            cta = cute.arch.block_idx()[0] % 2
            share[4] = atom_add_global(
                self._state_addr(states_base, row) + (7 + cta) * 4, cutlass.Int32(1)
            )

    @cute.jit
    def _sk_cut_epilogue(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
        desc=None,
    ) -> pipeline.PipelineState:
        """The epilogue of a piece of a cut row (at most two pieces, ``sk_min_share``). The
        row's pieces with tiles (``m``, :meth:`_sk_live_pieces`) counted their arrival at their
        units' start (:meth:`_sk_arrive`): the last to arrive combines (:meth:`_sk_combine`),
        an earlier one writes its partial (:meth:`_sk_write_piece`), so no piece waits for one
        that started after it. With ``desc`` (``tile_desc``: the unit's last tile's
        descriptor) the piece is the one its tail flag names, and the row has two pieces with
        tiles (a cut unit's descriptors say so; arrivals: :meth:`_sk_arrive_desc`)."""
        sk = self._sk_piece(
            common_params,
            epilogue_params.mAccLSE,
            None
            if cutlass.const_expr(desc is None)
            else cute.arch.make_warp_uniform((desc >> self.DESC_TAIL_BIT) & 1),
        )
        piece = SimpleNamespace(**{**vars(common_params), "mAccO": None}, sk=sk)
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        exchange = common_params.smem_exchange
        if cutlass.const_expr(self.warps_in_n == 2):
            # Each half of the threads summed its half of the columns (as in K2's epilogue).
            exchange[tidx] = row_sum
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            row_sum = row_sum + exchange[(tidx + nthr // 2) % nthr]
        else:
            self.epilogue_exchange_sync_bar.arrive_and_wait()
        # The barrier above orders thread 0's arrival (share[4]) before every thread's read.
        arrived = cute.arch.make_warp_uniform(common_params.sk_share[4])
        m = cutlass.Int32(2)
        if cutlass.const_expr(desc is None):
            m = self._sk_live_pieces(sk, common_params.K)
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epilogue_params.softmax_scale_log2 * row_max
        )
        if arrived == m - 1:
            if m == 1:
                mma_o_consumer_state = self._sk_combine(
                    piece, epilogue_params, mma_o_consumer_state, row_sum, lse, 1
                )
            else:
                mma_o_consumer_state = self._sk_combine(
                    piece, epilogue_params, mma_o_consumer_state, row_sum, lse, 2
                )
        else:
            mma_o_consumer_state = self._sk_write_piece(
                piece, epilogue_params, mma_o_consumer_state, row_sum, lse
            )
        return mma_o_consumer_state

    @cute.jit
    def _sk_live_pieces(self, sk: SimpleNamespace, keys: cutlass.Int32) -> cutlass.Int32:
        """Pieces of row ``sk.row`` with tiles: its head always has some; its tail has some
        iff the head's planned end is below the row's tiles (``keys / 128``)."""
        m = cutlass.Int32(2)
        if sk.tail == 0 and sk.end >= keys // self.mma_qk_tiler[1]:
            m = cutlass.Int32(1)
        return m

    def _sk_part(self, ws_o, slot, cta, tidx, iter_n: int, c):
        """Address of correction thread ``tidx``'s 32-byte chunk ``c`` (16 bf16 dims) of D tile
        ``iter_n`` in the partial of slot ``slot`` (CTA ``cta``). A thread holds one head and
        128 consecutive dims of each D tile; the threads' chunks are interleaved, so a warp
        stores or loads a chunk as 1 KB of contiguous bytes (row segments would touch 32 lines
        per warp instruction: the combine's loads ~6x slower)."""
        nthr = self.num_compute_warps * self.threads_per_warp
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        chunks = half_heads * self.latent_dim // 16
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        k = iter_n * (cols // 16) + c
        return ws_o + ((cutlass.Int64(slot) * 2 + cta) * chunks + k * nthr + tidx) * 32

    @cute.jit
    def _sk_write_piece(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        lse: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """A piece that did not arrive last: its LSE (base 2) per head and its normalized
        partial output in bf16 in its slot (:meth:`_sk_part`), then it counts as written
        (``states[row, 5 + CTA]``, release). Each D tile's TMEM is released as soon as it is in
        registers."""
        sk = common_params.sk
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        if tidx < half_heads:
            st_global_f32(
                sk.ws_lse + cutlass.Int64(sk.slot * 128 + sk.cta * half_heads + tidx) * 4, lse
            )
        # A piece whose keys are all masked has a zero sum (LSE -inf): keep its output finite.
        scale = epilogue_params.output_scale * cute.arch.rcp_approx(
            cute.arch.fmax(row_sum, cutlass.Float32(1e-30))
        )
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
            if cutlass.const_expr(iter_n == 0):
                self._stamp_sk(sk, tidx, 1360)
            tmem_load_tiled_copy, _, tTR_tAcc, _, _, tTR_rAcc = self._tmem_load_partition(
                common_params, common_params.tiled_mma_pv, iter_n
            )
            cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
            mma_o_consumer_state.advance()
            for v in cutlass.range_constexpr(cute.size(tTR_rAcc) // 16):
                st_global_v8_b32(
                    self._sk_part(sk.ws_o, sk.slot, sk.cta, tidx, iter_n, v),
                    [
                        pack_bf16x2(
                            tTR_rAcc[16 * v + 2 * i] * scale, tTR_rAcc[16 * v + 2 * i + 1] * scale
                        )
                        for i in range(8)
                    ],
                )
        self._stamp_sk(sk, tidx, 1380)
        written = self._state_addr(sk.states_base, sk.row * self.attn_mult) + (5 + sk.cta) * 4
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        if tidx == 0:
            red_add_release_global(written, cutlass.Int32(1))
        return mma_o_consumer_state

    @cute.jit
    def _sk_combine(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        lse_own: cutlass.Float32,
        n: cutlass.Constexpr,
    ) -> pipeline.PipelineState:
        """The output of a cut row by its last piece with tiles to arrive (``n`` of them, 1 or
        2): once the other counts as written (then both counters are reset for the next
        launch), ``O = sum_p exp2(lse_p - max) O_p / sum_p exp2(lse_p - max)`` goes to ``mO``,
        32 dims at a time (a thread holds one head and 128 consecutive dims of each D tile),
        with this piece's ``O_p`` from tensor memory and four 32-dim pieces of the other
        piece's bf16 partial (:meth:`_sk_part`) in flight, the first ones issued before this
        piece's last PV is waited for: L2 round trips take ~1 us under the attention's load."""
        sk = common_params.sk
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        state = self._state_addr(sk.states_base, sk.row * self.attn_mult)
        self._stamp_sk(sk, tidx, 1300)
        if cutlass.const_expr(n > 1):
            if tidx == 0:
                while ld_acquire_gpu(state + (5 + sk.cta) * 4) < n - 1:
                    nanosleep(cutlass.Int32(100))
        if tidx == 0:
            st_relaxed_gpu(state + (5 + sk.cta) * 4, cutlass.Int32(0))
            st_relaxed_gpu(state + (7 + sk.cta) * 4, cutlass.Int32(0))
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        self._stamp_sk(sk, tidx, 1340)
        head = sk.cta * half_heads + tidx % half_heads
        w_own = epilogue_params.output_scale * cute.arch.rcp_approx(row_sum)
        w_other = cutlass.Float32(0.0)
        slot = cutlass.Int32(0)
        cols = self.mma_pv_tiler[1] // self.warps_in_n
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
            lse = ldg_cg_f32(sk.ws_lse + cutlass.Int64(slot * 128 + head) * 4)
            lmax = cute.arch.fmax(lse_own, lse)
            a = cute.math.exp2(lse_own - lmax, fastmath=True)
            b = cute.math.exp2(lse - lmax, fastmath=True)
            inv = cute.arch.rcp_approx(a + b)
            w_own = w_own * a * inv
            w_other = b * inv
        out = sk.out + (cutlass.Int64(sk.row) * self.num_heads + head) * self.latent_dim * 2
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
            tmem_load_tiled_copy, _, tTR_tAcc, _, _, tTR_rAcc = self._tmem_load_partition(
                common_params, common_params.tiled_mma_pv, iter_n
            )
            assert cute.size(tTR_rAcc, mode=[2]) == reps
            frag = cute.make_fragment_like(tTR_rAcc[None, None, 0])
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
                cute.copy(tmem_load_tiled_copy, tTR_tAcc[None, None, j], frag)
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
            common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
            mma_o_consumer_state.advance()
        self._stamp_sk(sk, tidx, 1320)
        return mma_o_consumer_state

    def _split_combine_ring_bytes(self) -> int:
        """Shared memory a split's combine stages its pieces in: at most ``SC_MAX_SPLITS`` splits x
        ``ceil(chunks / splits)`` 16-dim chunks per correction thread, 32 bytes each."""
        nthr = self.num_compute_warps * self.threads_per_warp
        chunks = self.iterations_pv_n * (self.mma_pv_tiler[1] // self.warps_in_n // 16)
        most = max(n * ((chunks + n - 1) // n) for n in range(1, self.SC_MAX_SPLITS + 1))
        return most * nthr * 32

    @cute.jit
    def _split_combine_tmem_epilogue(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """``split_combine`` of two splits (``split_combine_tmem``): split ``s`` combines D tile
        ``s`` (its tensor-memory O stage ``s``) of every head of this CTA, its own part straight
        from tensor memory. It writes its LSE and only D tile ``1 - s`` of its normalized output
        (bf16, :meth:`_sk_part`), counts its arrival as :meth:`_split_combine_epilogue` does,
        stages the other split's D tile ``s`` in the (now free) K latent ring and stores the
        combined D tile; its own O stage is released after the combine (one unit per CTA pair).
        A row whose tiles all fall in split 0 stores both D tiles from tensor memory."""
        assert self.warps_in_n == 2 and self.iterations_pv_n == 2
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        cpd = cols // 16
        cta = cute.arch.block_idx()[0] % 2
        row = common_params.blk_coord[2]
        split = common_params.blk_coord[3]
        state = self._state_addr(common_params.states_base, row * self.attn_mult)
        arrived_addr = state + (self.SC_ARRIVED_WORD + cta) * 4
        gen_addr = state + (self.SC_GEN_WORD + cta) * 4
        gen0 = cutlass.Int32(0)
        if tidx == 0:
            gen0 = ld_relaxed_gpu(gen_addr)
        exchange = common_params.smem_exchange
        # Each half of the threads summed its half of the columns (as in K2's epilogue).
        exchange[tidx] = row_sum
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        row_sum = row_sum + exchange[(tidx + nthr // 2) % nthr]
        ws_o = common_params.mAccO.iterator.toint()
        ws_lse = epilogue_params.mAccLSE.iterator.toint()
        slot0 = row * 2
        other = 1 - split
        head = cta * half_heads + tidx % half_heads
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epilogue_params.softmax_scale_log2 * row_max
        )
        if tidx < half_heads:
            st_global_f32(ws_lse + cutlass.Int64((slot0 + split) * 128 + head) * 4, lse)
        # A split whose keys are all masked has a zero sum (LSE -inf): keep its output finite.
        scale = epilogue_params.output_scale * cute.arch.rcp_approx(
            cute.arch.fmax(row_sum, cutlass.Float32(1e-30))
        )
        # The splits with tiles: two, or only split 0 for a row of one tile.
        n_tiles = common_params.K // self.mma_qk_tiler[1]
        live = cutlass.Int32(1)
        if n_tiles > (n_tiles + 1) // 2:
            live = cutlass.Int32(2)
        # The O stages of D tiles 0 and 1.
        st = [mma_o_consumer_state.clone(), mma_o_consumer_state.clone()]
        st[1].advance()
        mma_o_consumer_state.advance()
        mma_o_consumer_state.advance()
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(st[iter_n])
        # A row without a partial: its output goes to ``mO`` (no workspace tile). The run-time
        # branches take fresh namespaces and plain locals (``common_params`` cannot be carried
        # through them).
        whole = SimpleNamespace(**{**vars(common_params), "mAccO": None})
        piece = SimpleNamespace(**vars(common_params))
        ring = common_params.ring
        progress = common_params.progress
        # This split's D tile ``split`` in registers (loaded before the arrival round trip).
        _, _, _, _, _, own = self._tmem_load_partition(common_params, common_params.tiled_mma_pv, 0)
        if live == 1:
            self._whole_store_d_tile(whole, st[0], 0, scale)
            self._whole_store_d_tile(whole, st[1], 1, scale)
        else:
            if split != 0:
                self._sc_tmem_write(piece, st[0], 0, ws_o, slot0 + split, scale)
                self._sc_tmem_load(piece, st[1], 1, own)
            else:
                self._sc_tmem_write(piece, st[1], 1, ws_o, slot0 + split, scale)
                self._sc_tmem_load(piece, st[0], 0, own)
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            # With trace_timing: the combine's steps in the (otherwise unused) second unit's stamps.
            self._stamp_unit(progress, 1, 0)
            if tidx == 0:
                if atom_add_acq_rel_global(arrived_addr, cutlass.Int32(1)) == 1:
                    st_relaxed_gpu(arrived_addr, cutlass.Int32(0))
                    red_add_release_global(gen_addr, cutlass.Int32(1))
                else:
                    # The count reaching both splits or, once reset, the generation's bump (as
                    # :meth:`_split_combine_epilogue`).
                    done = cutlass.Int32(0)
                    while done == 0:
                        n_arrived = ld_relaxed_gpu(arrived_addr)
                        gen = ld_relaxed_gpu(gen_addr)
                        if n_arrived == 2 or gen != gen0:
                            done = cutlass.Int32(1)
                        else:
                            nanosleep(cutlass.Int32(32))
                    fence_gpu()
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            self._stamp_unit(progress, 1, 1)
            # The other split's chunks of D tile ``split``: chunk v at (v x threads + tidx) x 32.
            for v in cutlass.range_constexpr(cpd):
                src = self._sk_part(ws_o, slot0 + other, cta, tidx, 0, split * cpd + v)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32, src, 16)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32 + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lse_o = ldg_cg_f32(ws_lse + cutlass.Int64((slot0 + other) * 128 + head) * 4)
            lmax = cute.arch.fmax(lse, lse_o)
            a = cute.math.exp2(lse - lmax, fastmath=True)
            b = cute.math.exp2(lse_o - lmax, fastmath=True)
            inv = cute.arch.rcp_approx(a + b)
            w_own = scale * a * inv
            w_other = b * inv
            cute.arch.cp_async_wait_group(0)
            self._stamp_unit(progress, 1, 2)
            self._sc_tmem_combine(piece, own, split, w_own, w_other, row, head)
        self._stamp_unit(progress, 1, 3)
        return mma_o_consumer_state

    @cute.jit
    def _split_combine_tmem_compact(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """:meth:`_split_combine_tmem_epilogue` (``sc_compact``) with the D tiles' chunks in
        run-time loops: the other split's D tile goes out chunk by chunk from tensor memory, and
        the combine loads its own chunks from tensor memory as it uses them (both O stages are
        released after the combine)."""
        assert self.warps_in_n == 2 and self.iterations_pv_n == 2
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        cpd = cols // 16
        cta = cute.arch.block_idx()[0] % 2
        row = common_params.blk_coord[2]
        split = common_params.blk_coord[3]
        state = self._state_addr(common_params.states_base, row * self.attn_mult)
        arrived_addr = state + (self.SC_ARRIVED_WORD + cta) * 4
        gen_addr = state + (self.SC_GEN_WORD + cta) * 4
        gen0 = cutlass.Int32(0)
        if tidx == 0:
            gen0 = ld_relaxed_gpu(gen_addr)
        exchange = common_params.smem_exchange
        exchange[tidx] = row_sum
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        row_sum = row_sum + exchange[(tidx + nthr // 2) % nthr]
        ws_o = common_params.mAccO.iterator.toint()
        ws_lse = epilogue_params.mAccLSE.iterator.toint()
        slot0 = row * 2
        other = 1 - split
        head = cta * half_heads + tidx % half_heads
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epilogue_params.softmax_scale_log2 * row_max
        )
        if tidx < half_heads:
            st_global_f32(ws_lse + cutlass.Int64((slot0 + split) * 128 + head) * 4, lse)
        scale = epilogue_params.output_scale * cute.arch.rcp_approx(
            cute.arch.fmax(row_sum, cutlass.Float32(1e-30))
        )
        n_tiles = common_params.K // self.mma_qk_tiler[1]
        live = cutlass.Int32(1)
        if n_tiles > (n_tiles + 1) // 2:
            live = cutlass.Int32(2)
        st = [mma_o_consumer_state.clone(), mma_o_consumer_state.clone()]
        st[1].advance()
        mma_o_consumer_state.advance()
        mma_o_consumer_state.advance()
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(st[iter_n])
        whole = SimpleNamespace(**{**vars(common_params), "mAccO": None})
        piece = SimpleNamespace(**vars(common_params))
        ring = common_params.ring
        progress = common_params.progress
        out = common_params.mO.iterator.toint()
        # This thread's lane (its warp's quarter) and D tile 0's first column.
        taddr = (
            cutlass.Int32(common_params.tmem_ptr.toint())
            + ((tidx // 32 * 32) << 16)
            + self.tmem_o_offset
        )
        if live == 1:
            self._whole_store_d_tile(whole, st[0], 0, scale)
            self._whole_store_d_tile(whole, st[1], 1, scale)
        else:
            # The other split's D tile, normalized, to this split's slot.
            for v in cutlass.range(cpd, unroll=1):
                x = tmem_ld_x16(taddr + other * cols + v * 16)
                tmem_wait_ld()
                st_global_v8_b32(
                    self._sk_part(ws_o, slot0 + split, cta, tidx, other, v),
                    [pack_bf16x2(x[2 * i] * scale, x[2 * i + 1] * scale) for i in range(8)],
                )
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            self._stamp_unit(progress, 1, 0)
            if tidx == 0:
                if atom_add_acq_rel_global(arrived_addr, cutlass.Int32(1)) == 1:
                    st_relaxed_gpu(arrived_addr, cutlass.Int32(0))
                    red_add_release_global(gen_addr, cutlass.Int32(1))
                else:
                    done = cutlass.Int32(0)
                    while done == 0:
                        n_arrived = ld_relaxed_gpu(arrived_addr)
                        gen = ld_relaxed_gpu(gen_addr)
                        if n_arrived == 2 or gen != gen0:
                            done = cutlass.Int32(1)
                        else:
                            nanosleep(cutlass.Int32(32))
                    fence_gpu()
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            self._stamp_unit(progress, 1, 1)
            for v in cutlass.range_constexpr(cpd):
                src = self._sk_part(ws_o, slot0 + other, cta, tidx, 0, split * cpd + v)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32, src, 16)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32 + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lse_o = ldg_cg_f32(ws_lse + cutlass.Int64((slot0 + other) * 128 + head) * 4)
            lmax = cute.arch.fmax(lse, lse_o)
            a = cute.math.exp2(lse - lmax, fastmath=True)
            b = cute.math.exp2(lse_o - lmax, fastmath=True)
            inv = cute.arch.rcp_approx(a + b)
            w_own = scale * a * inv
            w_other = b * inv
            cute.arch.cp_async_wait_group(0)
            self._stamp_unit(progress, 1, 2)
            d0 = split * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
            base = out + ((cutlass.Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
            for v in cutlass.range(cpd, unroll=1):
                x = tmem_ld_x16(taddr + split * cols + v * 16)
                a8 = ring + (v * nthr + tidx) * 32
                w8 = ld_shared_v4(a8) + ld_shared_v4(a8 + 16)
                tmem_wait_ld()
                if head < self.num_heads:
                    st_global_v8_b32(
                        base + 32 * v,
                        [
                            self._pack_out2(
                                w_own * x[2 * e] + w_other * bf16_lo(w8[e]),
                                w_own * x[2 * e + 1] + w_other * bf16_hi(w8[e]),
                            )
                            for e in range(8)
                        ],
                    )
            self._sc_release_o(piece, st[0], st[1])
        self._stamp_unit(progress, 1, 3)
        return mma_o_consumer_state

    @cute.jit
    def _sc_release_o(self, common_params: SimpleNamespace, st0, st1):
        """``sc_compact``: both O stages, once their tensor memory is read."""
        cute.arch.fence_view_async_tmem_load()
        common_params.mma_o_pipeline.consumer_release(st0)
        common_params.mma_o_pipeline.consumer_release(st1)

    @cute.jit
    def _sc_tmem_write(
        self, common_params: SimpleNamespace, o_state, iter_n: cutlass.Constexpr, ws_o, slot, scale
    ):
        """``split_combine_tmem``: D tile ``iter_n`` of this split's normalized output (bf16) to
        slot ``slot`` (:meth:`_sk_part`), its O stage released once in registers."""
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        cta = cute.arch.block_idx()[0] % 2
        tmem_load_tiled_copy, _, tTR_tAcc, _, _, tTR_rAcc = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, iter_n
        )
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        common_params.mma_o_pipeline.consumer_release(o_state)
        if cutlass.const_expr(self.sc_lean):
            self._sc_store_partial(tTR_rAcc, ws_o, slot, cta, tidx, iter_n, scale)
        else:
            for v in cutlass.range_constexpr(cute.size(tTR_rAcc) // 16):
                st_global_v8_b32(
                    self._sk_part(ws_o, slot, cta, tidx, iter_n, v),
                    [
                        pack_bf16x2(
                            tTR_rAcc[16 * v + 2 * i] * scale, tTR_rAcc[16 * v + 2 * i + 1] * scale
                        )
                        for i in range(8)
                    ],
                )

    @cute.jit
    def _sc_partial_d_tile(
        self, common_params: SimpleNamespace, o_state, iter_n, ws_o, slot, scale, active,
        wet=None,
    ):  # fmt: skip
        """``sc_lean``: D tile ``iter_n`` (a run-time index) of this split's normalized output to
        slot ``slot`` (:meth:`_sc_store_partial`; stored only if ``wet`` != 0 when given), its O
        stage released once in registers."""
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        cta = cute.arch.block_idx()[0] % 2
        common_params.mma_o_pipeline.consumer_wait(o_state)
        tmem_load_tiled_copy, _, tTR_tAcc, _, _, tTR_rAcc = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, iter_n
        )
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        common_params.mma_o_pipeline.consumer_release(o_state)
        if active:
            # Not ``pred``: inside a run-time ``if`` that name is the DSL's branch condition.
            self._sc_store_partial(tTR_rAcc, ws_o, slot, cta, tidx, iter_n, scale, wet)

    @cute.jit
    def _sc_store_partial(
        self, frag: cute.Tensor, ws_o, slot, cta, tidx, iter_n, scale, wet=None
    ):  # fmt: skip
        """``sc_lean``: a thread's D tile ``iter_n`` of O (``frag``, fp32) scaled by ``scale`` with
        packed multiplies, stored as bf16 to slot ``slot`` (:meth:`_sk_part`; only if ``wet`` != 0
        when given)."""
        for i in cutlass.range(cute.size(frag), vectorize=True, unroll_full=True):
            frag[i] = frag[i] * scale
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        for v in cutlass.range_constexpr(cute.size(frag) // 16):
            addr = self._sk_part(ws_o, slot, cta, tidx, iter_n, v)
            if cutlass.const_expr(self.sc_defer):
                # Head thread % 64 (+ 64 x CTA parity without row pairs), dims
                # iter_n x 256 + (thread // 64) x 128 + 16 v.
                head = tidx % half_heads
                if cutlass.const_expr(not self.pair_rows):
                    head = head + cta * half_heads
                addr = (
                    ws_o
                    + (
                        (cutlass.Int64(slot) * self.sc_defer_heads + head) * self.latent_dim
                        + iter_n * self.mma_pv_tiler[1]
                        + (tidx // half_heads) * cols
                        + v * 16
                    )
                    * 2
                )
            words = [pack_bf16x2(frag[16 * v + 2 * i], frag[16 * v + 2 * i + 1]) for i in range(8)]
            if cutlass.const_expr(wet is None):
                st_global_v8_b32(addr, words)
            else:
                st_global_v8_b32_if(addr, words, wet)

    @cute.jit
    def _sc_tmem_load(
        self, common_params: SimpleNamespace, o_state, iter_n: cutlass.Constexpr, frag: cute.Tensor
    ):
        """``split_combine_tmem``: D tile ``iter_n`` of this split's O into ``frag`` (registers),
        its O stage released once loaded."""
        tmem_load_tiled_copy, _, tTR_tAcc, _, _, _ = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, iter_n
        )
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, frag)
        cute.arch.fence_view_async_tmem_load()
        common_params.mma_o_pipeline.consumer_release(o_state)

    @cute.jit
    def _sc_tmem_combine(
        self,
        common_params: SimpleNamespace,
        own: cute.Tensor,
        d_tile,
        w_own: cutlass.Float32,
        w_other: cutlass.Float32,
        row,
        head,
    ):
        """``split_combine_tmem``: D tile ``d_tile`` of the output, ``w_own`` x this split's O
        (``own``, registers) + ``w_other`` x the other split's normalized chunks staged in the K
        latent ring."""
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        ring = common_params.ring
        out = common_params.mO.iterator.toint()
        d0 = d_tile * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
        base = out + ((cutlass.Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
        for v in cutlass.range_constexpr(cute.size(own) // 16):
            a = ring + (v * nthr + tidx) * 32
            w8 = ld_shared_v4(a) + ld_shared_v4(a + 16)
            if head < self.num_heads:
                st_global_v8_b32(
                    base + 32 * v,
                    [
                        self._pack_out2(
                            w_own * own[16 * v + 2 * e] + w_other * bf16_lo(w8[e]),
                            w_own * own[16 * v + 2 * e + 1] + w_other * bf16_hi(w8[e]),
                        )
                        for e in range(8)
                    ],
                )

    @cute.jit
    def _split_combine_epilogue(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """``split_combine``: every split of a row writes its LSE (base 2) and its normalized
        output in bf16 (:meth:`_sk_part` layout, slot ``row x split_kv + split``), counts its
        arrival (``states[row, SC_ARRIVED_WORD + CTA]``, acquire-release); the last of the row's
        splits with tiles resets the count and bumps the row's generation (release), the others
        wait for the full count or, once reset, the bump. Then split ``s`` of ``m`` combines the
        16-dim chunks ``[s c / m, (s + 1) c / m)`` of every head of this CTA (``c`` chunks per
        thread): its threads stage their chunks' pieces of every split in the (now free) K latent
        ring with cp.async, weight them by ``2^(lse - max)``, and store the output. Every split
        runs at once (one unit per CTA pair), so the waits cannot deadlock."""
        assert self.warps_in_n == 2
        nthr = self.num_compute_warps * self.threads_per_warp
        tidx = common_params.tidx % nthr
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        cpd = cols // 16
        chunks = self.iterations_pv_n * cpd
        cta = cute.arch.block_idx()[0] % 2
        row = common_params.blk_coord[2]
        split = common_params.blk_coord[3]
        n_split = common_params.split_kv
        state = self._state_addr(common_params.states_base, row * self.attn_mult)
        arrived_addr = state + (self.SC_ARRIVED_WORD + cta) * 4
        gen_addr = state + (self.SC_GEN_WORD + cta) * 4
        gen0 = cutlass.Int32(0)
        if tidx == 0:
            gen0 = ld_relaxed_gpu(gen_addr)
        exchange = common_params.smem_exchange
        # Each half of the threads summed its half of the columns (as in K2's epilogue).
        exchange[tidx] = row_sum
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        row_sum = row_sum + exchange[(tidx + nthr // 2) % nthr]
        ws_o = common_params.mAccO.iterator.toint()
        ws_lse = epilogue_params.mAccLSE.iterator.toint()
        slot0 = row * n_split
        head = cta * half_heads + tidx % half_heads
        # A CTA whose heads are all padding (64 heads, odd CTAs) only drains its pipeline.
        active = cta * half_heads < self.num_heads
        # ``code_warmup``'s rehearsal unit (``dry``) runs this code with every global store,
        # the arrival and its wait left out.
        wet = None
        if cutlass.const_expr(self.code_warmup):
            wet = 1 - common_params.dry
        if cutlass.const_expr(self.sc_defer and self.pair_rows):
            # This query row's slots (``sc_defer``).
            p_slot = (row * 2 + cta) * n_split + split
        if tidx < half_heads:
            if active:
                lse = (
                    cute.math.log2(row_sum, fastmath=True)
                    - self.p_exp_offset
                    + epilogue_params.softmax_scale_log2 * row_max
                )
                lse_addr = ws_lse + cutlass.Int64((slot0 + split) * 128 + head) * 4
                if cutlass.const_expr(self.sc_defer and self.pair_rows):
                    lse_addr = ws_lse + cutlass.Int64(p_slot * 64 + tidx % half_heads) * 4
                if cutlass.const_expr(wet is None):
                    st_global_f32(lse_addr, lse)
                else:
                    st_global_f32_if(lse_addr, lse, wet)
        # A split whose keys are all masked has a zero sum (LSE -inf): keep its output finite.
        scale = epilogue_params.output_scale * cute.arch.rcp_approx(
            cute.arch.fmax(row_sum, cutlass.Float32(1e-30))
        )
        if cutlass.const_expr(self.sc_lean):
            for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
                if cutlass.const_expr(self.sc_defer and self.pair_rows):
                    self._sc_partial_d_tile(
                        common_params, mma_o_consumer_state, iter_n, ws_o, p_slot, scale, active,
                        wet,
                    )  # fmt: skip
                else:
                    self._sc_partial_d_tile(
                        common_params, mma_o_consumer_state, iter_n, ws_o, slot0 + split, scale,
                        active, wet,
                    )  # fmt: skip
                mma_o_consumer_state.advance()
        else:
            for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
                common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
                tmem_load_tiled_copy, _, tTR_tAcc, _, _, tTR_rAcc = self._tmem_load_partition(
                    common_params, common_params.tiled_mma_pv, iter_n
                )
                cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
                cute.arch.fence_view_async_tmem_load()
                common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
                mma_o_consumer_state.advance()
                if active:
                    for v in cutlass.range_constexpr(cute.size(tTR_rAcc) // 16):
                        st_global_v8_b32(
                            self._sk_part(ws_o, slot0 + split, cta, tidx, iter_n, v),
                            [
                                pack_bf16x2(
                                    tTR_rAcc[16 * v + 2 * i] * scale,
                                    tTR_rAcc[16 * v + 2 * i + 1] * scale,
                                )
                                for i in range(8)
                            ],
                        )
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        # With trace_timing: the combine's steps in the (otherwise unused) second unit's stamps.
        self._stamp_unit(common_params.progress, 1, 0)
        # The row's splits with tiles (K2's reduction counts them the same way).
        n_tiles = common_params.K // self.mma_qk_tiler[1]
        per = (n_tiles + n_split - 1) // n_split
        live = (n_tiles + per - 1) // per
        if cutlass.const_expr(self.sc_defer):
            # The V absorb merges the splits; the first split marks the empty ones.
            if split == 0:
                if tidx < half_heads:
                    if active:
                        for q in cutlass.range(live, n_split, unroll=1):
                            lse_addr = ws_lse + cutlass.Int64((slot0 + q) * 128 + head) * 4
                            if cutlass.const_expr(self.pair_rows):
                                lse_addr = (
                                    ws_lse
                                    + (cutlass.Int64(p_slot - split + q) * 64 + tidx % half_heads)
                                    * 4
                                )
                            neg_inf = cutlass.Float32(-self.acc_dtype.inf)
                            if cutlass.const_expr(wet is None):
                                st_global_f32(lse_addr, neg_inf)
                            else:
                                st_global_f32_if(lse_addr, neg_inf, wet)
            return mma_o_consumer_state
        if cutlass.const_expr(self.sc_helpers):
            # The idle CTAs combine (_sc_helper_combine): count this split, with the live count.
            sc_word = common_params.sc_word
            if tidx == 0:
                if active:
                    if cutlass.const_expr(wet is None):
                        red_add_release_global(
                            state + (sc_word + cta) * 4,
                            cutlass.Int32(1) + (live << 16),
                        )
                    else:
                        if wet != 0:
                            red_add_release_global(
                                state + (sc_word + cta) * 4,
                                cutlass.Int32(1) + (live << 16),
                            )
            return mma_o_consumer_state
        if tidx == 0:
            if active:
                if cutlass.const_expr(wet is None):
                    self._sc_arrive_wait(common_params, arrived_addr, gen_addr, gen0, live)
                else:
                    if wet != 0:
                        self._sc_arrive_wait(common_params, arrived_addr, gen_addr, gen0, live)
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        self._stamp_unit(common_params.progress, 1, 1)
        # Plain locals: common_params cannot be carried through a run-time ``if``.
        ring = common_params.ring
        # The splits' weights in the (now free) V ring, read back per split.
        sW = cute.make_tensor(
            cute.recast_ptr(common_params.vring, dtype=cutlass.Float32),
            cute.make_layout(self.SC_MAX_SPLITS * nthr),
        )
        progress = common_params.progress
        out = common_params.mO.iterator.toint()
        if active:
            c0 = split * chunks // live
            nc = (split + 1) * chunks // live - c0
            # Stage this thread's pieces: chunk c0 + j of split q at ((j m + q) x threads + tidx) x 32.
            for j in cutlass.range(nc, unroll=1):
                for q in cutlass.range(live, unroll=1):
                    src = self._sk_part(ws_o, slot0 + q, cta, tidx, 0, c0 + j)
                    dst = ring + ((j * live + q) * nthr + tidx) * 32
                    cp_async_16_zfill(dst, src, 16)
                    cp_async_16_zfill(dst + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lses = []
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                v = cutlass.Float32(-self.acc_dtype.inf)
                if q < live:
                    v = ldg_cg_f32(ws_lse + cutlass.Int64((slot0 + q) * 128 + head) * 4)
                lses.append(v)
            lmax = cutlass.Float32(-self.acc_dtype.inf)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                lmax = cute.arch.fmax(lmax, lses[q])
            if lmax == -self.acc_dtype.inf:
                lmax = cutlass.Float32(0.0)
            wts = [cute.math.exp2(lses[q] - lmax, fastmath=True) for q in range(self.SC_MAX_SPLITS)]
            total = cutlass.Float32(0.0)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                total = total + wts[q]
            inv = cutlass.Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                sW[q * nthr + tidx] = wts[q] * inv
            cute.arch.cp_async_wait_group(0)
            self._stamp_unit(progress, 1, 2)
            acc = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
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
                    o_addr = (
                        out
                        + ((cutlass.Int64(row) * self.num_heads + head) * self.latent_dim + d) * 2
                    )
                    o_words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)]
                    if cutlass.const_expr(wet is None):
                        st_global_v8_b32(o_addr, o_words)
                    else:
                        st_global_v8_b32_if(o_addr, o_words, wet)
        self._stamp_unit(common_params.progress, 1, 3)
        return mma_o_consumer_state

    @cute.jit
    def _sc_helpers_role(
        self, tile_sched_params, rows, mAccO, mAccLSE, mO, split_kv, local_warp, progress
    ):
        """``split_combine_helpers``: in a CTA without an attention unit (the launch's units take
        the first ``2 x units`` CTAs), helper warp ``local_warp`` (correction warps first, then
        both compute groups) runs :meth:`_sc_helper_combine`."""
        per_cta = (
            len(self.correction_warp_ids)
            + len(self.compute_warp_ids)
            + len(self.second_compute_warp_ids)
        )
        units = (
            tile_sched_params.problem_shape_b
            * tile_sched_params.problem_shape_s
            * tile_sched_params.split_kv
        )
        first_idle = 2 * units
        helpers_end = cute.arch.grid_dim()[0]
        if cutlass.const_expr(self.code_warmup):
            # A warm-up pair (the last) takes no tasks: its rehearsal may still run.
            helpers_end = helpers_end - 2 * self._warmup_launch(tile_sched_params)
        idle = helpers_end - first_idle
        bidx = cute.arch.block_idx()[0]
        if bidx >= first_idle and bidx < helpers_end:
            # CTA-fastest: a launch's first tasks go to as many SMs as there are (the reads are
            # bound by each SM's load bandwidth).
            self._sc_helper_combine(
                tile_sched_params,
                rows.states_base,
                mAccO.iterator.toint(),
                mAccLSE.iterator.toint(),
                mO.iterator.toint(),
                split_kv,
                local_warp * idle + bidx - first_idle,
                idle * per_cta,
                progress,
                rows.sc_word,
            )

    @cute.jit
    def _sc_helper_combine(
        self, tile_sched_params, states_base, ws_o, ws_lse, out, split_kv, warp, n_warps, progress,
        sc_word,
    ):  # fmt: skip
        """``split_combine_helpers``: helper warp ``warp`` of ``n_warps`` (the idle CTAs')
        combines tasks ``warp, warp + n_warps, ...``; a task is one 16-dim chunk of 32 heads of a
        row's CTA parity, lane ``l`` its head ``l``: the lanes' pieces of a split are 1 KB of
        contiguous :meth:`_sk_part` workspace. The lanes poll the row's count (acquire) until
        ``live`` splits arrived (``(count >> 16) == live x live``), then merge the splits
        ``sc_helper_group`` at a time: read each one's piece and LSE, weight the pieces by
        ``2^(lse - max)`` (rescaling the running sum when a group raises the max) and store the
        output."""
        half_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        cols = self.mma_pv_tiler[1] // self.warps_in_n
        chunks = half_heads * self.latent_dim // 16
        nthr = self.num_compute_warps * self.threads_per_warp
        parities = 2 if self.num_heads > half_heads else 1
        groups = half_heads // 32
        dchunks = self.latent_dim // 16
        per_row = parities * dchunks * groups
        rows = tile_sched_params.problem_shape_b * tile_sched_params.problem_shape_s
        lane = cute.arch.lane_idx()
        stamped = cutlass.Int32(0)
        # A first, dry pass (task < 0: no poll, every load and the store predicated off) runs the
        # combine's code before the splits arrive, so the real tasks find it in this SM's caches.
        for task in cutlass.range(warp - n_warps, rows * per_row, n_warps, unroll=1):
            wet = cutlass.Int32(task >= 0)
            t = cutlass.max(task, 0)
            row = t // per_row
            cta = (t // (dchunks * groups)) % parities
            kd = (t // groups) % dchunks
            head = (t % groups) * 32 + lane
            d = kd * 16
            col = d % self.mma_pv_tiler[1]
            k = (d // self.mma_pv_tiler[1]) * (cols // 16) + (col % cols) // 16
            tid = (col // cols) * half_heads + head
            state = self._state_addr(states_base, row * self.attn_mult)
            count_addr = state + (sc_word + cta) * 4
            # Every lane polls (one request per warp; each lane's acquire orders its own reads).
            live = cutlass.Int32(0)
            if wet != 0:
                done = cutlass.Int32(0)
                while done == 0:
                    v = ld_acquire_gpu(count_addr)
                    n = v & cutlass.Int32(0xFFFF)
                    if n != 0 and (v >> 16) == n * n:
                        done = cutlass.Int32(1)
                        live = n
                    else:
                        nanosleep(cutlass.Int32(32))
            if stamped == 0:
                self._stamp_unit(progress, 1, 1)
            # A split's piece / LSE address steps by a constant: the group's loads share a base.
            slot0 = row * split_kv
            lse_base = ws_lse + cutlass.Int64(slot0 * 128 + cta * half_heads + head) * 4
            o_base = ws_o + ((cutlass.Int64(slot0) * 2 + cta) * chunks + k * nthr + tid) * 32
            lse_step = 128 * 4
            o_step = 2 * chunks * 32
            group = self.sc_helper_group
            neg_inf = cutlass.Float32(-self.acc_dtype.inf)
            acc = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
            acc.fill(0.0)
            lmax = neg_inf
            total = cutlass.Float32(0.0)
            # The dry pass runs one group, every load predicated off.
            for g in cutlass.range(0, cutlass.max(live, 1 - wet), group, unroll=1):
                gl = lse_base + cutlass.Int64(g) * lse_step
                go = o_base + cutlass.Int64(g) * o_step
                lses = []
                pieces = []
                for q in cutlass.range_constexpr(group):
                    ok = cutlass.Int32(g + q < live)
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
                    ref = cutlass.Float32(0.0)
                # The running sum's weights were relative to the previous max (0 before any).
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
            inv = cutlass.Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            o = [acc[e] * inv for e in range(16)]
            if stamped == 0:
                self._stamp_unit(progress, 1, 2)
            st_global_v8_b32_if(
                out
                + (
                    (cutlass.Int64(row) * self.num_heads + cta * half_heads + head)
                    * self.latent_dim
                    + d
                )
                * 2,
                [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)],
                wet,
            )
            stamped = stamped + wet
        self._stamp_unit(progress, 1, 3)

    @cute.jit
    def _sc_arrive_wait(self, common_params: SimpleNamespace, arrived_addr, gen_addr, gen0, live):
        """``split_combine``: count this split's arrival (acquire-release); the last of the
        row's ``live`` splits resets the count and bumps the generation (release), the others
        wait for the full count or, once reset, the bump."""
        prior = atom_add_acq_rel_global(arrived_addr, cutlass.Int32(1))
        # With trace_timing: the arrival's return (event 4) and its count (event 5).
        self._stamp_unit(common_params.progress, 1, 4)
        self._stamp_unit(common_params.progress, 1, 5, prior)
        if prior == live - 1:
            st_relaxed_gpu(arrived_addr, cutlass.Int32(0))
            red_add_release_global(gen_addr, cutlass.Int32(1))
        else:
            # The count reaching every split (as soon as the last arrival lands, before the
            # last split resets it) or, once reset, the generation's bump: both polled relaxed
            # in one round trip, then the fence makes it an acquire.
            done = cutlass.Int32(0)
            while done == 0:
                n_arrived = ld_relaxed_gpu(arrived_addr)
                gen = ld_relaxed_gpu(gen_addr)
                if n_arrived == live or gen != gen0:
                    done = cutlass.Int32(1)
                else:
                    nanosleep(cutlass.Int32(32))
            fence_gpu()

    @cute.jit
    def _stamp_sk(self, sk: SimpleNamespace, tidx: cutlass.Int32, row0: int):
        """With ``trace_timing``: the global timer at a combine event of this CTA (its last
        combine), in ``progress[row0 + CTA // 8, CTA % 8]``."""
        if cutlass.const_expr(self.trace_timing):
            bidx = cute.arch.block_idx()[0]
            if tidx == 0 and bidx < 160:
                st_global_i32(sk.progress + cutlass.Int64(row0 * 8 + bidx) * 4, globaltimer_lo())

    @cute.jit
    def _stamp_unit(self, progress_base: cutlass.Int64, unit, k: int, value=None):
        """With ``trace_timing``: event ``k`` of this CTA's ``unit``-th attention unit (the
        global timer, or ``value``) for its first four units, in ``progress[1400 + 20 (8 unit +
        k) + CTA // 8, CTA % 8]``: 0 / 1 the QK warp's first / last MMA issue, 2 / 3 the
        epilogue's start / end, 4 the tiles, 5 the row, 6 / 7 the K loader's row ready / first
        tile's copies issued. With ``trace_units`` also every unit's (a runtime ``unit``) in word
        ``k`` of its rows from ``UNIT_TRACE_BASE``, with 8 the K loader's unit start (before its
        row's poll), 9 the unit's first tile, 10 the K loader's tile loop entered, 11 its count and
        first entries landed, 12 the first tile's K stage acquired, 13 its first half's copies
        issued and 14 / 15 a whole row's O half 0 / 1 read out of tensor memory and released."""
        if cutlass.const_expr(self.trace_timing):
            bidx = cute.arch.block_idx()[0]
            v = cutlass.Int32(0)
            if cute.arch.lane_idx() == 0:
                v = globaltimer_lo()
                if cutlass.const_expr(value is not None):
                    v = value
            if cutlass.const_expr(k < 8):
                if cute.arch.lane_idx() == 0 and unit < 4 and bidx < 160:
                    st_global_i32(
                        progress_base + cutlass.Int64((1400 + 20 * (8 * unit + k)) * 8 + bidx) * 4,
                        v,
                    )
            if cutlass.const_expr(self.trace_units and not isinstance(unit, int)):
                if (
                    cute.arch.lane_idx() == 0
                    and unit < self.UNIT_TRACE_UNITS
                    and bidx < self.UNIT_TRACE_CTAS
                ):
                    w = (self.UNIT_TRACE_BASE + 2 * (bidx * self.UNIT_TRACE_UNITS + unit)) * 8 + k
                    st_global_i32(progress_base + cutlass.Int64(w) * 4, v)

    @cute.jit
    def _pack_out2(self, lo: cutlass.Float32, hi: cutlass.Float32) -> Int32:
        """Two output values packed in the output dtype (bf16 or fp16, ``lo`` in the low half)."""
        if cutlass.const_expr(self.o_dtype == cutlass.Float16):
            return pack_f16x2_rn(lo, hi)
        return pack_bf16x2(lo, hi)

    def _epilogue_scan_view(self, scan: SimpleNamespace, tmem_ptr16, tidx) -> SimpleNamespace:
        """``scan`` plus what the scoring warps need (TMEM pointer, thread index in the group)."""
        return SimpleNamespace(
            **vars(scan),
            tmem16=tmem_ptr16,
            local_tidx=tidx % (self.num_compute_warps * self.threads_per_warp),
        )

    @cute.jit
    def _run_fused(
        self,
        q_latent: cute.Tensor,
        q_rope: cute.Tensor,
        kv_pool: cute.Tensor,
        sel_idx: cute.Tensor,
        o: cute.Tensor,
        lse: cute.Tensor,
        softmax_stats: Optional[cute.Tensor],
        workspace: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: Optional[cute.Tensor],
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: Optional[cute.Tensor],
        softmax_scale: cutlass.Float32,
        output_scale: cutlass.Float32,
        refresh_scale: Optional[cute.Tensor],
        refresh_budget: Optional[cutlass.Int32],
        gates2: Optional[cute.Tensor],
        gate: tuple,
        idx_kv: cute.Tensor,
        idx_q: cute.Tensor,
        idx_w: cute.Tensor,
        idx_bt: cute.Tensor,
        mla_bt: cute.Tensor,
        mla_block_scale: cutlass.Int32,
        mla_block_offset: cutlass.Int32,
        ctx_lens: cute.Tensor,
        attn_lens: cute.Tensor,
        scan_plan: cute.Tensor,
        gates: cute.Tensor,
        lists: cute.Tensor,
        states: cute.Tensor,
        progress: cute.Tensor,
        scores: cute.Tensor,
        rope: tuple,
        stream: cuda.CUstream,
    ):
        """Execute the Multi-Head Latent Attention operation on the provided tensors.

        The method handles:
        1. Initialization of workspace for temporary split KV buffers
        2. Validation of tensor data types
        3. Initialization of hardware-specific parameters and memory layouts
        4. Configuration of TMA (Tensor Memory Access) operations
        5. Grid and work scheduling computation
        6. Kernel launch(split KV kernel and reduction kernel) with appropriate parameters

        :param q_latent: Fixed-Q query with shape
            [num_head, latent_dim, seq_len_q, batch_size], or compact variable-Q
            query with shape [num_head, latent_dim, total_q].
        :type q_latent: cute.Tensor
        :param q_rope: Fixed-Q query RoPE with shape
            [num_head, rope_dim, seq_len_q, batch_size], or compact variable-Q
            query RoPE with shape [num_head, rope_dim, total_q].
        :type q_rope: cute.Tensor
        :param c_latent: The key tensor with shape [seq_len_k, latent_dim, batch_size]
        :type c_latent: cute.Tensor
        :param c_rope: The key RoPE tensor with shape [seq_len_k, rope_dim, batch_size]
        :type c_rope: cute.Tensor
        :param page_table: The page table tensor with shape [page_count, batch_size]
        :type page_table: cute.Tensor
        :param o: Fixed-Q output with shape
            [num_head, latent_dim, seq_len_q, batch_size], or compact variable-Q
            output with shape [num_head, latent_dim, total_q].
        :type o: cute.Tensor
        :param lse: Fixed-Q LSE with shape
            [num_head, seq_len_q, batch_size], or compact variable-Q LSE with
            shape [num_head, total_q].
        :type lse: cute.Tensor
        :param softmax_stats: Optional Helix softmax statistics tensor. Fixed-Q
            uses [num_head, seq_len_q, batch_size, 2]; compact variable-Q uses
            [num_head, total_q, 2].
        :type softmax_stats: cute.Tensor
        :param workspace: The workspace tensor with 1-d shape prepared for acc_o and acc_lse
        :type workspace: cute.Tensor
        :param split_kv: The scalar factor for split KV
        :type split_kv: cutlass.Int32
        :param cache_seqs: The cache sequences tensor with shape [batch_size]
        :type cache_seqs: cute.Tensor
        :param kv_bounds: Optional int32 per-query local KV bounds for Helix,
            shaped [batch_size * seq_len_q], or [total_q] for compact Q.
            Each bound lies in [max(0, K - q_len), K].
        :type kv_bounds: Optional[cute.Tensor]
        :param cum_seq_lens_q: Query indptr with shape [batch_size + 1] for
            compact variable-Q tensors; unused for fixed Q.
        :type cum_seq_lens_q: cute.Tensor
        :param block_split_kvs: The block split KV tensor with shape [batch_size]
        :type block_split_kvs: cute.Tensor
        :param softmax_scale: The scale factor for softmax
        :type softmax_scale: cutlass.Float32
        :param output_scale: The scale factor for the output
        :type output_scale: cutlass.Float32
        :param stream: The CUDA stream to execute the kernel on
        :type stream: cuda.CUstream

        :raises TypeError: If tensor data types don't match or aren't supported
        """

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q_latent.element_type
        self.k_dtype = kv_pool.element_type
        self.v_dtype = kv_pool.element_type
        self.o_dtype = o.element_type
        if cutlass.const_expr(self.umma_ptx):
            self._check_umma_ptx()
            assert self.index_dim == 128 and self.scan_n % 16 == 0, (self.index_dim, self.scan_n)

        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype or self.q_dtype != self.v_dtype):
            raise TypeError(
                f"Type mismatch: {self.q_dtype} != {self.k_dtype} or {self.q_dtype} != {self.v_dtype}"
            )
        # check leading dimensions of input/output
        if cutlass.const_expr(q_latent.stride[1] != 1 or q_rope.stride[1] != 1):
            raise ValueError("q_latent and q_rope must have leading dimension 1")
        if cutlass.const_expr(kv_pool.stride[1] != 1):
            raise ValueError("kv_pool must have leading dimension 1")
        if cutlass.const_expr(o.stride[1] != 1):
            raise ValueError("o must have leading dimension 1")
        if cutlass.const_expr(lse.stride[0] != 1):
            raise ValueError("lse must have leading dimension 0")
        if cutlass.const_expr(
            self.emit_softmax_stats and not self.is_var_q and softmax_stats.stride[3] != 1
        ):
            raise ValueError("softmax_stats must have leading dimension 3 if not is_var_q")
        if cutlass.const_expr(
            self.emit_softmax_stats and self.is_var_q and softmax_stats.stride[2] != 1
        ):
            raise ValueError("softmax_stats must have leading dimension 2 if is_var_q")

        def _flatten_compact_q_rows(t):
            total_tokens = t.shape[2]
            num_heads = t.shape[0]
            head_dim = t.shape[1]
            token_stride = t.stride[2]
            head_stride = t.stride[0]
            dim_stride = t.stride[1]
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (total_tokens * num_heads, head_dim, 1),
                    stride=(
                        head_stride,
                        dim_stride,
                        token_stride * total_tokens,
                    ),
                ),
            )

        def _make_compact_unpacked_o(t):
            total_tokens = t.shape[2]
            num_heads = t.shape[0]
            head_dim = t.shape[1]
            token_stride = t.stride[2]
            head_stride = t.stride[0]
            dim_stride = t.stride[1]
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (num_heads, head_dim, total_tokens),
                    stride=(head_stride, dim_stride, token_stride),
                ),
            )

        def _flatten_fixed_q_rows(t):
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (self.total_q_rows, t.shape[1], t.shape[3]),
                    stride=(t.stride[0], t.stride[1], t.stride[3]),
                ),
            )

        if cutlass.const_expr(self.is_var_q):
            # Compact variable-Q tensors use one global affine row space:
            # [H, D, total_q] -> [global_token * H + head, D, 1].
            q_latent = _flatten_compact_q_rows(q_latent)
            q_rope = _flatten_compact_q_rows(q_rope)
            o_unpacked = _make_compact_unpacked_o(o)
            o = _flatten_compact_q_rows(o)
        else:
            o_unpacked = o

        m_tile = self.mma_qk_tiler_mn[0]
        runtime_batch_size = sel_idx.shape[1]
        if cutlass.const_expr(self.is_var_q):
            lse_total_tokens = lse.shape[1]
            lse_num_heads = lse.shape[0]
            lse_token_stride = lse.stride[1]
            lse_head_stride = lse.stride[0]
            lse_unpacked = cute.make_tensor(
                lse.iterator,
                cute.make_layout(
                    (lse_num_heads, lse_total_tokens),
                    stride=(lse_head_stride, lse_token_stride),
                ),
            )
            lse = cute.make_tensor(
                lse.iterator,
                cute.make_layout(
                    (lse_total_tokens * lse_num_heads, 1, 1),
                    stride=(
                        lse_head_stride,
                        lse_token_stride * lse_total_tokens,
                        lse_token_stride * lse_total_tokens,
                    ),
                ),
            )
            if cutlass.const_expr(self.emit_softmax_stats):
                stats_total_tokens = softmax_stats.shape[1]
                stats_num_heads = softmax_stats.shape[0]
                stats_head_stride = softmax_stats.stride[0]
                stats_token_stride = softmax_stats.stride[1]
                stats_value_stride = softmax_stats.stride[2]
                softmax_stats_unpacked = cute.make_tensor(
                    softmax_stats.iterator,
                    cute.make_layout(
                        (
                            stats_num_heads,
                            stats_total_tokens,
                            softmax_stats.shape[2],
                        ),
                        stride=(
                            stats_head_stride,
                            stats_token_stride,
                            stats_value_stride,
                        ),
                    ),
                )
                softmax_stats = cute.make_tensor(
                    softmax_stats.iterator,
                    cute.make_layout(
                        (
                            stats_total_tokens * stats_num_heads,
                            1,
                            1,
                            softmax_stats.shape[2],
                        ),
                        stride=(
                            stats_head_stride,
                            stats_token_stride * stats_total_tokens,
                            stats_token_stride * stats_total_tokens,
                            stats_value_stride,
                        ),
                    ),
                )

            runtime_num_q_tiles = cute.ceil_div(o_unpacked.shape[0] * self.seq_len_q, m_tile)
            acc_o, acc_lse = self.initialize_workspace(
                cutlass.Int32(m_tile),
                o.shape[1],
                runtime_num_q_tiles,
                runtime_batch_size,
                split_kv,
                self.acc_dtype,
                workspace,
            )
        else:
            # LSE is already [H, S_q, B].
            lse_unpacked = lse
            if cutlass.const_expr(self.emit_softmax_stats):
                softmax_stats_unpacked = softmax_stats

            # Flatten token-major [H, D, S_q, B] query storage while retaining
            # the fixed-Q batch mode.
            q_latent = _flatten_fixed_q_rows(q_latent)
            q_rope = _flatten_fixed_q_rows(q_rope)

            runtime_num_q_tiles = cute.ceil_div(o.shape[0] * o.shape[2], m_tile)
            o = cute.make_tensor(
                o.iterator,
                cute.make_layout(
                    (m_tile, o.shape[1], runtime_num_q_tiles, o.shape[3]),
                    stride=(
                        o.stride[0],
                        o.stride[1],
                        o.stride[0] * m_tile,
                        o.stride[3],
                    ),
                ),
            )
            lse = cute.make_tensor(
                lse.iterator,
                cute.make_layout(
                    (m_tile, runtime_num_q_tiles, lse.shape[2]),
                    stride=(
                        lse.stride[0],
                        lse.stride[0] * m_tile,
                        lse.stride[2],
                    ),
                ),
            )
            if cutlass.const_expr(self.emit_softmax_stats):
                softmax_stats = cute.make_tensor(
                    softmax_stats.iterator,
                    cute.make_layout(
                        (
                            m_tile,
                            runtime_num_q_tiles,
                            softmax_stats.shape[2],
                            softmax_stats.shape[3],
                        ),
                        stride=(
                            softmax_stats.stride[0],
                            softmax_stats.stride[0] * m_tile,
                            softmax_stats.stride[2],
                            softmax_stats.stride[3],
                        ),
                    ),
                )
            acc_o, acc_lse = self.initialize_workspace(
                o.shape[0],
                o.shape[1],
                o.shape[2],
                self.sk_slots if self.stream_k else o.shape[3],
                split_kv,
                self.acc_dtype,
                workspace,
            )

        self.q_major_mode = OperandMajorMode.K
        self.k_major_mode = OperandMajorMode.K
        self.v_major_mode = OperandMajorMode.MN

        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.TWO
        # the intermediate tensor p is from smem & k-major
        p_major_mode = OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.q_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.acc_dtype,
            cta_group,
            self.mma_qk_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype,
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.acc_dtype,
            cta_group,
            self.mma_pv_tiler[:2],
        )

        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, self.cluster_pairs)),
            (qk_tiled_mma.thr_id.shape,),
        )

        self.epi_tile = self.mma_pv_tiler[:2]

        q_latent_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.mma_qk_tiler,
            self.q_dtype,
            (self.iterations_qk_latent * self.load_q_stage),
        )
        q_latent_smem_layout_staged = cute.logical_divide(
            q_latent_smem_layout_staged, (None, None, None, self.iterations_qk_latent)
        )
        q_rope_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.mma_qk_rope_tiler,
            self.q_dtype,
            self.load_q_stage,
        )

        kc_latent_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.mma_qk_tiler,
            self.k_dtype,
            (self.iterations_qk_latent * self.k_ring_stages),
        )
        kc_page_tile_size = min(
            self.page_size, qk_tiled_mma.op.shape_mnk[0] // qk_tiled_mma.thr_id.shape
        )
        kc_latent_smem_layout_staged = cute.logical_divide(
            kc_latent_smem_layout_staged, (None, None, None, self.iterations_qk_latent)
        )

        kc_latent_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.K,
            (self.mma_qk_tiler[0] // qk_tiled_mma.thr_id.shape, self.mma_qk_tiler[2]),
            self.k_dtype,
            (self.iterations_qk_latent * self.k_ring_stages),
        )
        kc_latent_smem_layout_for_tma = cute.tiled_divide(
            kc_latent_smem_layout_for_tma, (kc_page_tile_size, self.mma_qk_tiler[2])
        )
        kc_latent_smem_layout_for_tma = cute.logical_divide(
            kc_latent_smem_layout_for_tma, (None, None, None, self.iterations_qk_latent)
        )

        kc_rope_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.mma_qk_rope_tiler,
            self.k_dtype,
            self.k_ring_stages,
        )
        kc_rope_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.K,
            (
                self.mma_qk_rope_tiler[0] // qk_tiled_mma.thr_id.shape,
                self.mma_qk_rope_tiler[2],
            ),
            self.k_dtype,
            (self.iterations_qk_rope * self.k_ring_stages),
        )
        kc_rope_smem_layout_for_tma = cute.tiled_divide(
            kc_rope_smem_layout_for_tma, (kc_page_tile_size, self.mma_qk_rope_tiler[2])
        )

        p_smem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma,
            self.mma_pv_tiler,
            self.q_dtype,
            (self.iterations_pv_k * self.p_buf_stages),
        )
        p_smem_layout_staged = cute.logical_divide(
            p_smem_layout_staged, (None, None, None, self.iterations_pv_k)
        )

        vc_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma,
            self.mma_pv_tiler,
            self.v_dtype,
            (self.iterations_pv_k * self.iterations_pv_n * self.v_ring_stages),
        )
        vc_smem_layout_staged = cute.logical_divide(
            cute.logical_divide(
                vc_smem_layout_staged,
                (None, None, None, self.iterations_pv_k * self.iterations_pv_n),
            ),
            (None, None, None, (self.iterations_pv_n, None)),
        )
        if cutlass.const_expr(self.cluster_combine):
            # The combine's owners (epilogue_combine): with at most 64 heads (the odd CTAs' heads
            # all padding) and up to 4 pairs every CTA owns a slice of the dims, else the CTAs of
            # each parity (cold sweeps of GLM-5.2 shared-layer groups: 2 / 4 pairs -2.5 to -3.9 /
            # -1.3 to -1.6 us per group, 8 pairs +1.3).
            all_owners = self.num_heads <= 64 and self.cluster_pairs <= 4
            self.cc_owners = self.cluster_pairs * (2 if all_owners else 1)
            # Its staging: the other owners' slices in the Q latent buffer, the rest in the K ring
            # past the receive slots (one per sending pair).
            slice_bytes = 64 * (self.latent_dim // self.cc_owners) * 2
            q_bytes = cute.cosize(q_latent_smem_layout_staged) * self.q_dtype.width // 8
            ring_bytes = cute.cosize(kc_latent_smem_layout_staged) * self.k_dtype.width // 8
            self.cc_stage_q_slots = min(q_bytes // slice_bytes, self.cc_owners - 1)
            self.cc_stage_ring_off = (
                (self.cluster_pairs * (slice_bytes + 64 * 4) + 1023) // 1024 * 1024
            )
            assert (
                self.cc_stage_ring_off + (self.cc_owners - 1 - self.cc_stage_q_slots) * slice_bytes
                <= ring_bytes
            ), "combine staging past the K ring"
        vc_page_tile_size = min(self.page_size, self.mma_pv_tiler[2])
        vc_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.MN,
            (self.mma_pv_tiler[1] // pv_tiled_mma.thr_id.shape, self.mma_pv_tiler[2]),
            self.v_dtype,
            (self.iterations_pv_k * self.iterations_pv_n * self.v_ring_stages),
        )
        vc_smem_layout_for_tma = cute.tiled_divide(
            vc_smem_layout_for_tma,
            (
                pv_tiled_mma.op.shape_mnk[1] // pv_tiled_mma.thr_id.shape,
                vc_page_tile_size,
            ),
        )
        vc_smem_layout_for_tma = cute.logical_divide(
            cute.logical_divide(
                vc_smem_layout_for_tma,
                (None, None, None, self.iterations_pv_k * self.iterations_pv_n),
            ),
            (None, None, None, (self.iterations_pv_n, None)),
        )
        # TMA load for Q latent and rope
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)

        q_smem_layout = cute.select(q_latent_smem_layout_staged, mode=[0, 1, 2])

        tma_atom_q_latent, tma_tensor_q_latent = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q_latent,
            q_smem_layout,
            self.mma_qk_tiler,
            qk_tiled_mma,
            cta_layout_vmnk.shape,
        )
        q_rope_smem_layout = cute.select(q_rope_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q_rope, tma_tensor_q_rope = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q_rope,
            q_rope_smem_layout,
            self.mma_qk_rope_tiler,
            qk_tiled_mma,
            cta_layout_vmnk.shape,
        )
        q_latent_copy_size = (
            cute.size_in_bytes(self.q_dtype, q_smem_layout)
            * cute.size(qk_tiled_mma.thr_id.shape)
            * self.iterations_qk_latent
        )
        q_rope_copy_size = (
            cute.size_in_bytes(self.q_dtype, q_rope_smem_layout)
            * cute.size(qk_tiled_mma.thr_id.shape)
            * self.iterations_qk_rope
        )
        self.tma_copy_q_bytes = q_latent_copy_size + q_rope_copy_size

        tile_sched_params, grid = self._compute_grid(
            runtime_batch_size,
            runtime_num_q_tiles,
            split_kv,
            self.cluster_shape_mnk,
            self.max_active_clusters,
            self.is_persistent,
        )
        # Every CTA pair scans (see _scan_item), however few rows there are to attend; with row
        # clusters, one cluster of P pairs per row. Attend-only launches without helpers or stream-K
        # launch only the active pairs from _compute_grid, freeing idle SMs for V absorb.
        if cutlass.const_expr(self.row_clusters):
            grid = (2 * self.rc_pairs * ctx_lens.shape[0], 1, 1)
        elif cutlass.const_expr(
            not (self.attend_only and not self.sc_helpers and not self.stream_k)
        ):
            grid = (2 * self.max_active_clusters, 1, 1)

        # ---- Scan: the CTA pair's MMA, keys x heads (A = both CTAs' 128-key index-K tiles,
        # B = the scan row's index queries, scan_n heads of its query rows, half of them in each
        # CTA), fp16 accumulation. tcgen05 work in one kernel must use one CTA-group size, and
        # K2 uses pairs.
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
        self.scan_mma_tiler = (2 * self.scan_tile, self.scan_n, self.index_dim)
        # The scan's accumulator stages must fit in the tensor memory after K2's columns.
        scan_acc_fake = scan_tiled_mma.make_fragment_C(
            cute.append(
                scan_tiled_mma.partition_shape_C(self.scan_mma_tiler[:2]), self.scan_acc_stages
            )
        )
        scan_acc_cols = utils.compute_tmem_cols_from_layout(scan_acc_fake.layout, Float16)
        assert self.scan_acc_offset + scan_acc_cols <= 512, (self.scan_acc_offset, scan_acc_cols)
        scan_cluster_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (scan_tiled_mma.thr_id.shape,)
        )
        scan_a_layout = sm100_utils.make_smem_layout_a(
            scan_tiled_mma, self.scan_mma_tiler, fp8, self.scan_stages
        )
        scan_b_layout = sm100_utils.make_smem_layout_b(
            scan_tiled_mma, self.scan_mma_tiler, fp8, self.scan_item_slots
        )
        # Index K cache pages: [idx_page keys x index_dim fp8][idx_page fp32 scales].
        idx_fp8 = cute.recast_tensor(idx_kv, fp8)
        idx_block_stride = idx_kv.layout.stride[0]
        num_idx_blocks = idx_kv.shape[0]
        idx_keys = cute.make_tensor(
            idx_fp8.iterator,
            cute.make_layout(
                (self.idx_page, self.index_dim, num_idx_blocks),
                stride=(self.index_dim, 1, idx_block_stride),
            ),
        )
        idx_scales = cute.recast_tensor(
            cute.make_tensor(
                idx_fp8.iterator + self.idx_page * self.index_dim,
                cute.make_layout((self.idx_page * 4, num_idx_blocks), stride=(1, idx_block_stride)),
            ),
            cutlass.Float32,
        )
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        # Operand tiles of the pair MMA complete on the leader CTA's barrier.
        g2s_pair = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        scan_a_tma_view = sm100_utils.make_smem_layout(
            OperandMajorMode.K, (self.scan_tile, self.index_dim), fp8, self.scan_stages
        )
        scan_a_tma_view = cute.tiled_divide(scan_a_tma_view, (self.idx_page, self.index_dim))
        scan_a_tma_view = cute.select(scan_a_tma_view, mode=[0, 1, 3])
        tma_atom_ik, tma_tensor_ik = cpasync.make_tiled_tma_atom(
            g2s_pair, idx_keys, scan_a_tma_view[0], (self.idx_page, self.index_dim)
        )
        tma_atom_is, tma_tensor_is = cpasync.make_tiled_tma_atom(
            g2s, idx_scales, cute.make_layout((self.idx_page,)), (self.idx_page,)
        )
        idx_q8 = cute.recast_tensor(idx_q, fp8)
        scan_b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mnk, scan_tiled_mma.thr_id
        )
        tma_atom_iq, tma_tensor_iq = cute.nvgpu.make_tiled_tma_atom_B(
            scan_b_op,
            idx_q8,
            cute.slice_(scan_b_layout, (None, None, None, 0)),
            self.scan_mma_tiler,
            scan_tiled_mma,
            scan_cluster_vmnk.shape,
        )
        # A slot's head weights (fp16) start 128-byte aligned, as a TMA destination must.
        self.scan_w_slot = (self.scan_n + 63) // 64 * 64
        scan_w_layout = cute.make_layout(
            (self.scan_n, self.scan_item_slots), stride=(1, self.scan_w_slot)
        )
        tma_atom_iw, tma_tensor_iw = cpasync.make_tiled_tma_atom(
            g2s, idx_w, cute.select(scan_w_layout, mode=[0]), (self.scan_n,)
        )
        # Bytes per CTA: keys of a pair step, their scales, the query half, the head weights.
        self.scan_tile_bytes = cute.size_in_bytes(
            fp8, cute.slice_(scan_a_layout, (None, None, None, 0))
        )
        self.scan_scale_bytes = self.scan_tile * 4
        self.scan_q_bytes = cute.size_in_bytes(
            fp8, cute.slice_(scan_b_layout, (None, None, None, 0))
        )
        assert self.scan_tile_bytes == self.scan_tile * self.index_dim, self.scan_tile_bytes
        assert self.scan_q_bytes == (self.scan_n // 2) * self.index_dim, self.scan_q_bytes
        self.scan_w_bytes = self.scan_n * 2
        # The scan's buffers fit in K2's: index-K ring in the K latent ring, key scales and head
        # weights in the V ring, query halves in the K rope ring (or, when larger, in the V ring
        # after the weights).
        assert cute.cosize(scan_a_layout) <= cute.cosize(kc_latent_smem_layout_staged), (
            cute.cosize(scan_a_layout),
            cute.cosize(kc_latent_smem_layout_staged),
        )
        scan_v_bytes = self.scan_tile * self.scan_sc_stages * 4 + self.scan_w_slot * 2 * (
            self.scan_item_slots
        )
        self.scan_q_in_v = self.scan_q_v or cute.cosize(scan_b_layout) > cute.cosize(
            kc_rope_smem_layout_staged
        )
        self.scan_q_v_off = (scan_v_bytes + 1023) // 1024 * 1024
        # Query halves in the V ring start past the key scales and head weights (sIS, sIW).
        w_end = self.scan_tile * self.scan_sc_stages * 4 + cute.cosize(scan_w_layout) * 2
        assert w_end <= self.scan_q_v_off, (w_end, self.scan_q_v_off)
        if cutlass.const_expr(self.scan_q_in_v):
            scan_v_bytes = self.scan_q_v_off + cute.cosize(scan_b_layout)
        if cutlass.const_expr(not self.scan_only):
            assert scan_v_bytes <= cute.cosize(vc_smem_layout_staged), (
                scan_v_bytes,
                cute.cosize(vc_smem_layout_staged),
            )
        # Extra index-K ring stages (1024-byte aligned, as the 128-byte swizzle needs) in the V
        # ring past the scan's own bytes.
        self.scan_ring_v_off = (scan_v_bytes + 1023) // 1024 * 1024
        if cutlass.const_expr(not self.scan_only):
            v_cap = max(cute.cosize(vc_smem_layout_staged) - self.scan_ring_v_off, 0) // (
                self.scan_tile * self.index_dim
            )
            assert self.scan_ring_extra <= v_cap, (self.scan_ring_extra, v_cap)
        assert self.scan_ring_extra == 0 or (self.scan_loader_ptx and self.umma_ptx)
        # Barriers and item / mask slots in the P buffer.
        assert self._scan_ctrl_bytes() <= cute.cosize(p_smem_layout_staged)
        if cutlass.const_expr(self.res_smem):
            self._check_resident(
                cute.cosize(scan_a_layout),
                cute.cosize(scan_b_layout),
                scan_v_bytes,
                {
                    "p": cute.cosize(p_smem_layout_staged),
                    "k": cute.cosize(kc_latent_smem_layout_staged),
                    "r": cute.cosize(kc_rope_smem_layout_staged),
                    "v": cute.cosize(vc_smem_layout_staged),
                },
            )
        # List items stash per tile 16 lanes' keep bits and slot offsets (u16), the MLA block
        # ids of its pages and its kept keys (int32, plus the item's total) in the K latent ring
        # (fp8).
        # With list gates, their histograms at its end (``_list_gates``).
        kc_bytes = cute.cosize(kc_latent_smem_layout_staged)
        assert not self.split_combine or kc_bytes >= self._split_combine_ring_bytes()
        self.list_gate_off = kc_bytes
        if cutlass.const_expr(self.list_gates):
            self.list_gate_off = (kc_bytes - self._list_gate_bytes()) // 16 * 16
        if cutlass.const_expr(self.list_window):
            self.list_raw_rounds = self._list_raw_rounds(kc_bytes)
            window = self._raw_window_bytes() + 16
        else:
            # Every tile's raw scores in the stash.
            self.list_raw_rounds = 0
            window = 0
        self.list_stash_tiles = (self.list_gate_off - 8 - 16 - window) // (
            36
            + 4 * self.idx_pages_per_tile
            + self._raw_tile_bytes()
            + (0 if self.list_window else 256 * self._list_pass_rows())
        )
        assert self.list_stash_tiles >= 2 * self.scan_groups * 4, self.list_stash_tiles

        # Row clusters keep a CTA's keys' fp16 scores after 4 KB of histograms and counts.
        self.rc_max_keys = (cute.cosize(q_latent_smem_layout_staged) - self.RC_SCORES) // 2
        assert not self.row_clusters or self.rc_max_keys >= 14336, "ROW_CLUSTER_MAX_LEN"

        # Analytic gate: its pair MMA, Sigma's TMA (one 64-dim box per CTA of a record's [128,
        # 128] bf16 tile) and its accumulator in the last tensor-memory columns; the scan MMA's
        # first use of a stage overlapping them waits for the pair's gates (``scan_mma``).
        gate_kargs = (None,) * 19
        if cutlass.const_expr(self.sketch_gate):
            (
                g_sk, g_q, g_w, g_sc, g_hist, g_nf, g_slots, g_coef, g_unit, g_rows, g_out,
                g_out2, g_ver, g_base,
            ) = gate  # fmt: skip
            sk_a_layout = sm100_utils.make_smem_layout_a(
                scan_tiled_mma, self.scan_mma_tiler, fp8, 1
            )
            sk_b_layout = sm100_utils.make_smem_layout_b(
                scan_tiled_mma, self.scan_mma_tiler, fp8, 1
            )
            sk_a_tma_view = sm100_utils.make_smem_layout(
                OperandMajorMode.K, (self.scan_tile, self.index_dim), fp8, 1
            )
            sk_a_tma_view = cute.select(
                cute.tiled_divide(sk_a_tma_view, (self.scan_tile, self.index_dim)), mode=[0, 1, 3]
            )
            g_sk_fp8 = cute.recast_tensor(g_sk, fp8)
            g_sk3 = cute.make_tensor(
                g_sk_fp8.iterator,
                cute.make_layout(
                    (self.sketch_keys, self.index_dim, g_sk.shape[0] // self.sketch_keys),
                    stride=(self.index_dim, 1, self.sketch_keys * self.index_dim),
                ),
            )
            g_atom, g_tma = cpasync.make_tiled_tma_atom(
                g2s_pair, g_sk3, sk_a_tma_view[0], (self.scan_tile, self.index_dim)
            )
            g_acc = scan_tiled_mma.make_fragment_C(
                scan_tiled_mma.partition_shape_C(self.scan_mma_tiler[:2])
            )
            g_cols = utils.compute_tmem_cols_from_layout(g_acc.layout, Float16)
            self.gate_tmem_col = 512 - g_cols
            # Serialize warp 0's sketch tcgen05.mma before warp 9's scan_mma (SM100 forbids
            # concurrent tcgen05.mma from two warps on the same CTA pair); scan_load still
            # prefetches the index-K ring in parallel while _sketch_gate_run executes.
            self.gate_acc_stage = 0
            assert self.q_dtype.width == 8, "the gate's buffers are addressed in bytes"
            q_bytes = cute.cosize(q_latent_smem_layout_staged)
            q_rope_bytes = cute.cosize(q_rope_smem_layout_staged)
            assert q_bytes >= self.GATE_B_OFF + self.scan_q_bytes, (q_bytes, self.scan_q_bytes)
            assert q_rope_bytes >= self.SKETCH_SMALL_BYTES, q_rope_bytes
            g_words = self.GATE_SLOTS if self.analytic_gate_all and self.analytic_gate_use else 0
            assert (
                self._scan_ctrl_bytes() + 8 * (self.GATE_BARS + g_words)
                <= cute.cosize(p_smem_layout_staged) * self.q_dtype.width // 8
            ), "the gate's barriers and words after the scan's in the P buffer"
            gate_kargs = (
                scan_tiled_mma, sk_a_layout, sk_b_layout, sk_a_tma_view, g_atom, g_tma, g_q, g_w,
                g_sc, g_hist, g_nf, g_slots, g_coef, g_unit, g_rows, g_out, g_out2, g_ver, g_base,
            )  # fmt: skip
        if cutlass.const_expr(self.analytic_gate):
            (
                g_sig, g_q, g_w, g_mu, g_hist, g_nf, g_slots, g_coef, g_unit, g_rows, g_out,
                g_out2, g_ver, g_base,
            ) = gate  # fmt: skip
            g_mma, g_a_layout, g_b_layout, g_b_view = self.gate_layouts()
            g_sig3 = cute.make_tensor(
                g_sig.iterator,
                cute.make_layout(
                    (self.index_dim, self.index_dim, g_sig.shape[0] // self.index_dim),
                    stride=(self.index_dim, 1, self.index_dim * self.index_dim),
                ),
            )
            g_atom, g_tma = cpasync.make_tiled_tma_atom(
                g2s, g_sig3, g_b_view[0], (64, self.index_dim)
            )
            g_acc = g_mma.make_fragment_C(g_mma.partition_shape_C((2 * self.GATE_ROWS, 128)))
            g_cols = utils.compute_tmem_cols_from_layout(g_acc.layout, cutlass.Float32)
            self.gate_tmem_col = 512 - g_cols
            stage_cols = scan_acc_cols // self.scan_acc_stages
            g_stage = self.gate_tmem_col // stage_cols
            if cutlass.const_expr(self.seam_qk):
                # (The accumulators start past the S stages' columns.)
                g_stage = max(self.gate_tmem_col - self.scan_acc_offset, 0) // stage_cols
            if cutlass.const_expr(g_stage >= self.scan_acc_stages):
                g_stage = -1
            self.gate_acc_stage = g_stage
            assert self.q_dtype.width == 8, "the gate's buffers are addressed in bytes"
            q_bytes = cute.cosize(q_latent_smem_layout_staged)
            q_rope_bytes = cute.cosize(q_rope_smem_layout_staged)
            assert q_bytes >= 2 * self.GATE_B_OFF, q_bytes
            assert q_rope_bytes >= self.GATE_SMALL_BYTES, q_rope_bytes
            g_words = self.GATE_SLOTS if self.analytic_gate_all and self.analytic_gate_use else 0
            assert (
                self._scan_ctrl_bytes() + 8 * (self.GATE_BARS + g_words)
                <= cute.cosize(p_smem_layout_staged) * self.q_dtype.width // 8
            ), "the gate's barriers and words after the scan's in the P buffer"
            gate_kargs = (
                g_mma, g_a_layout, g_b_layout, g_b_view, g_atom, g_tma, g_q, g_w, g_mu, g_hist,
                g_nf, g_slots, g_coef, g_unit, g_rows, g_out, g_out2, g_ver, g_base,
            )  # fmt: skip

        @cute.struct
        class SplitKVKernelSharedStorage:
            # Pipeline barriers
            load_q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_q_stage * 2]
            load_k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_k_stage * 2]
            load_v_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_v_stage * 2]
            # Leader CTA only: the peer CTA's K / V stage copies are complete.
            load_k_peer_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_k_stage]
            load_v_peer_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_v_stage]
            # kv_rope_ring: the rope stages' barriers (only the empty ones are used).
            kv_rope_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_ring_stages * 2]
            mma_s_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_s_stage * 2]
            p_mma_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.p_mma_stage * 2]
            p_cor_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.p_cor_stage * 2]
            mma_o_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_o_stage * 2]

            # Smem tensors
            smem_p: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(p_smem_layout_staged)],
                1024,
            ]
            smem_kc_latent: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(kc_latent_smem_layout_staged)],
                1024,
            ]

            smem_kc_rope: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(kc_rope_smem_layout_staged)],
                1024,
            ]
            smem_q_latent: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_latent_smem_layout_staged)],
                1024,
            ]
            smem_q_rope: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_rope_smem_layout_staged)],
                1024,
            ]
            smem_vc: cute.struct.Align[
                cute.struct.MemRange[self.v_dtype, cute.cosize(vc_smem_layout_staged)],
                1024,
            ]
            # 2softmax: doubled so both compute groups can write simultaneously.
            # g0 slots [0, 128); g1 slots [128, 256).
            softmax_smem_exchange: cute.struct.MemRange[
                self.acc_dtype, 2 * self.num_compute_warps * self.threads_per_warp
            ]
            epilogue_smem_exchange: cute.struct.MemRange[
                self.acc_dtype, self.num_compute_warps * self.threads_per_warp
            ]
            # Stream-K: this cluster's share (``_attn_scheduler``); ``tile_desc``'s rings
            # (:meth:`_desc_word0`).
            sk_share: cute.struct.MemRange[
                cutlass.Int32,
                self.SK_SHARE_WORDS
                + (2 * self.TILE_DESC_RING if self.tile_desc and self.stream_k else 0),
            ]
            # cluster_combine: every CTA of this parity can receive, and the pairs' slices.
            combine_lse_mbar_ptr: cutlass.Int64
            combine_o_mbar_ptr: cutlass.Int64

            # Tmem dealloc cluster barrier
            tmem_dealloc_mbar_ptr: cutlass.Int64

            # Tmem holding buffer
            tmem_holding_buf: cutlass.Int32

        scan_g_words = self.GATE_SLOTS if (self.analytic_gate_all and self.analytic_gate_use) else 0
        scan_p_sz = (
            (self._scan_ctrl_bytes() + 8 * (self.GATE_BARS + scan_g_words) + 1023) // 1024 * 1024
            if not self.scan_queue
            else cute.cosize(p_smem_layout_staged)
        )
        scan_vc_sz = (
            (self.scan_ring_v_off + self.scan_ring_extra * self.scan_tile * self.index_dim + 1023)
            // 1024
            * 1024
        )
        scan_q_lat_sz = (
            (self.GATE_B_OFF + self.scan_q_bytes + 1023) // 1024 * 1024
            if (self.sketch_gate and not self.row_clusters)
            else (
                cute.cosize(q_latent_smem_layout_staged)
                if (self.analytic_gate or self.row_clusters)
                else 16
            )
        )
        scan_q_rope_sz = (
            1024
            if (self.sketch_gate and not self.row_clusters)
            else (cute.cosize(q_rope_smem_layout_staged) if self.analytic_gate else 16)
        )
        scan_kc_rope_sz = 16 if self.scan_q_in_v else cute.cosize(kc_rope_smem_layout_staged)

        @cute.struct
        class ScanOnlySharedStorage:
            smem_p: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, scan_p_sz],
                1024,
            ]
            smem_kc_latent: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(kc_latent_smem_layout_staged)],
                1024,
            ]
            smem_kc_rope: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, scan_kc_rope_sz],
                1024,
            ]
            smem_q_latent: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, scan_q_lat_sz],
                1024,
            ]
            smem_q_rope: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, scan_q_rope_sz],
                1024,
            ]
            smem_vc: cute.struct.Align[
                cute.struct.MemRange[self.v_dtype, scan_vc_sz],
                1024,
            ]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        StorageCls = (
            ScanOnlySharedStorage
            if cutlass.const_expr(self.scan_only)
            else SplitKVKernelSharedStorage
        )
        softmax_scale_log2 = softmax_scale * LOG2_E

        kernel_fn = (
            self.scan_only_kernel
            if cutlass.const_expr(self.scan_only)
            else self.attend_only_kernel
        )
        split_kv_kernel = kernel_fn(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_q_latent,
            tma_tensor_q_latent,
            tma_atom_q_rope,
            tma_tensor_q_rope,
            kv_pool,
            sel_idx,
            o,
            lse,
            acc_o,
            acc_lse,
            split_kv,
            cache_seqs,
            kv_bounds,
            cum_seq_lens_q,
            block_split_kvs,
            softmax_scale_log2,
            output_scale,
            refresh_scale,
            refresh_budget,
            gates2,
            *gate_kargs,
            q_latent_smem_layout_staged,
            q_rope_smem_layout_staged,
            kc_latent_smem_layout_staged,
            kc_rope_smem_layout_staged,
            p_smem_layout_staged,
            vc_smem_layout_staged,
            kc_latent_smem_layout_for_tma,
            kc_rope_smem_layout_for_tma,
            vc_smem_layout_for_tma,
            cta_layout_vmnk,
            tile_sched_params,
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
            ctx_lens,
            attn_lens,
            scan_plan,
            gates,
            lists,
            states,
            scores,
            progress.iterator.toint(),
            idx_kv.iterator.toint(),
            cutlass.Int64(idx_block_stride),
            q_latent.iterator.toint(),
            *rope,
            StorageCls,
        )
        split_kv_kernel.launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.launch_cluster_mnk,
            smem=StorageCls.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.pdl,
        )
        if cutlass.const_expr(
            acc_o is not None
            and not self.stream_k
            and not self.split_combine
            and not self.scan_only
        ):
            if cutlass.const_expr(self.emit_softmax_stats):
                reduction_kernel = self.reduction_kernel(
                    o_unpacked,
                    (lse_unpacked, softmax_stats_unpacked),
                    acc_o,
                    acc_lse,
                    split_kv,
                    cache_seqs,
                    kv_bounds,
                    cum_seq_lens_q,
                    block_split_kvs,
                )
            else:
                reduction_kernel = self.reduction_kernel(
                    o_unpacked,
                    lse_unpacked,
                    acc_o,
                    acc_lse,
                    split_kv,
                    cache_seqs,
                    kv_bounds,
                    cum_seq_lens_q,
                    block_split_kvs,
                )
            reduction_kernel.launch(
                grid=(
                    o_unpacked.shape[0] * self.reducer_d_tiles,
                    self.seq_len_q,
                    runtime_batch_size,
                ),
                block=[self.threads_per_warp * self.num_compute_warps, 1, 1],
                smem=self.reducer_max_splits * self.acc_dtype.width // 8,
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )


    @cute.kernel
    def scan_only_kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_q_latent: Optional[cute.CopyAtom],
        mQL: cute.Tensor,
        tma_atom_q_rope: Optional[cute.CopyAtom],
        mQR: cute.Tensor,
        mKV: cute.Tensor,
        mPT: cute.Tensor,
        mO: Optional[cute.Tensor],
        mLSE,
        mAccO: Optional[cute.Tensor],
        mAccLSE: Optional[cute.Tensor],
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        output_scale: cutlass.Float32,
        refresh_scale: Optional[cute.Tensor],
        refresh_budget: Optional[cutlass.Int32],
        gates2: Optional[cute.Tensor],
        gate_tiled_mma: Optional[cute.TiledMma],
        gate_a_layout: Optional[cute.ComposedLayout],
        gate_b_layout: Optional[cute.ComposedLayout],
        gate_b_tma_view: Optional[cute.ComposedLayout],
        tma_atom_gs: Optional[cute.CopyAtom],
        mGateSig: Optional[cute.Tensor],
        mGateQ: Optional[cute.Tensor],
        mGateW: Optional[cute.Tensor],
        mGateMu: Optional[cute.Tensor],
        mGateHist: Optional[cute.Tensor],
        mGateNf: Optional[cute.Tensor],
        mGateSlots: Optional[cute.Tensor],
        mGateCoef: Optional[cute.Tensor],
        mGateUnit: Optional[cute.Tensor],
        mGateRows: Optional[cute.Tensor],
        mGateOut: Optional[cute.Tensor],
        mGateOut2: Optional[cute.Tensor],
        mGateVerify: Optional[cute.Tensor],
        gate_rec_base: Optional[cutlass.Int32],
        q_latent_smem_layout_staged: cute.ComposedLayout,
        q_rope_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_staged: cute.ComposedLayout,
        kc_rope_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        vc_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_for_tma: Optional[cute.ComposedLayout],
        kc_rope_smem_layout_for_tma: Optional[cute.ComposedLayout],
        vc_smem_layout_for_tma: Optional[cute.ComposedLayout],
        cta_layout_vmnk: cute.Layout,
        tile_sched_params: MLAStaticTileSchedulerParams,
        scan_tiled_mma: cute.TiledMma,
        tma_atom_ik: cute.CopyAtom,
        mIdxK: cute.Tensor,
        tma_atom_is: cute.CopyAtom,
        mIdxS: cute.Tensor,
        tma_atom_iq: cute.CopyAtom,
        mIdxQ: cute.Tensor,
        tma_atom_iw: cute.CopyAtom,
        mIdxW: cute.Tensor,
        scan_a_layout: cute.ComposedLayout,
        scan_b_layout: cute.ComposedLayout,
        scan_a_tma_view: cute.ComposedLayout,
        scan_w_layout: cute.Layout,
        mIdxBT: cute.Tensor,
        mMlaBT: cute.Tensor,
        mla_block_scale: cutlass.Int32,
        mla_block_offset: cutlass.Int32,
        mCtxLens: cute.Tensor,
        mAttnLens: cute.Tensor,
        mScanPlan: cute.Tensor,
        mGates: cute.Tensor,
        mLists: cute.Tensor,
        mStates: cute.Tensor,
        mScores: cute.Tensor,
        progress_base: cutlass.Int64,
        idx_base: cutlass.Int64,
        idx_block_bytes: cutlass.Int64,
        q_base: cutlass.Int64,
        rope_fq: cutlass.Int64,
        rope_qpe: cutlass.Int64,
        rope_qpe_st: cutlass.Int32,
        rope_qpe_sh: cutlass.Int32,
        rope_lat: cutlass.Int64,
        rope_lat_st: cutlass.Int32,
        rope_cs: cutlass.Int64,
        rope_kvl: cutlass.Int64,
        SharedStorage: cutlass.Constexpr,
    ):
        self._fused_kernel_body(
            tiled_mma_qk, tiled_mma_pv, tma_atom_q_latent, mQL, tma_atom_q_rope, mQR, mKV, mPT,
            mO, mLSE, mAccO, mAccLSE, split_kv, cache_seqs, kv_bounds, cum_seq_lens_q,
            block_split_kvs, softmax_scale_log2, output_scale, refresh_scale, refresh_budget,
            gates2, gate_tiled_mma, gate_a_layout, gate_b_layout, gate_b_tma_view, tma_atom_gs,
            mGateSig, mGateQ, mGateW, mGateMu, mGateHist, mGateNf, mGateSlots, mGateCoef,
            mGateUnit, mGateRows, mGateOut, mGateOut2, mGateVerify, gate_rec_base,
            q_latent_smem_layout_staged, q_rope_smem_layout_staged, kc_latent_smem_layout_staged,
            kc_rope_smem_layout_staged, p_smem_layout_staged, vc_smem_layout_staged,
            kc_latent_smem_layout_for_tma, kc_rope_smem_layout_for_tma, vc_smem_layout_for_tma,
            cta_layout_vmnk, tile_sched_params, scan_tiled_mma, tma_atom_ik, mIdxK, tma_atom_is,
            mIdxS, tma_atom_iq, mIdxQ, tma_atom_iw, mIdxW, scan_a_layout, scan_b_layout,
            scan_a_tma_view, scan_w_layout, mIdxBT, mMlaBT, mla_block_scale, mla_block_offset,
            mCtxLens, mAttnLens, mScanPlan, mGates, mLists, mStates, mScores, progress_base,
            idx_base, idx_block_bytes, q_base, rope_fq, rope_qpe, rope_qpe_st, rope_qpe_sh,
            rope_lat, rope_lat_st, rope_cs, rope_kvl, SharedStorage,
        )  # fmt: skip

    @cute.kernel
    def attend_only_kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_q_latent: Optional[cute.CopyAtom],
        mQL: cute.Tensor,
        tma_atom_q_rope: Optional[cute.CopyAtom],
        mQR: cute.Tensor,
        mKV: cute.Tensor,
        mPT: cute.Tensor,
        mO: Optional[cute.Tensor],
        mLSE,
        mAccO: Optional[cute.Tensor],
        mAccLSE: Optional[cute.Tensor],
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        output_scale: cutlass.Float32,
        refresh_scale: Optional[cute.Tensor],
        refresh_budget: Optional[cutlass.Int32],
        gates2: Optional[cute.Tensor],
        gate_tiled_mma: Optional[cute.TiledMma],
        gate_a_layout: Optional[cute.ComposedLayout],
        gate_b_layout: Optional[cute.ComposedLayout],
        gate_b_tma_view: Optional[cute.ComposedLayout],
        tma_atom_gs: Optional[cute.CopyAtom],
        mGateSig: Optional[cute.Tensor],
        mGateQ: Optional[cute.Tensor],
        mGateW: Optional[cute.Tensor],
        mGateMu: Optional[cute.Tensor],
        mGateHist: Optional[cute.Tensor],
        mGateNf: Optional[cute.Tensor],
        mGateSlots: Optional[cute.Tensor],
        mGateCoef: Optional[cute.Tensor],
        mGateUnit: Optional[cute.Tensor],
        mGateRows: Optional[cute.Tensor],
        mGateOut: Optional[cute.Tensor],
        mGateOut2: Optional[cute.Tensor],
        mGateVerify: Optional[cute.Tensor],
        gate_rec_base: Optional[cutlass.Int32],
        q_latent_smem_layout_staged: cute.ComposedLayout,
        q_rope_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_staged: cute.ComposedLayout,
        kc_rope_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        vc_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_for_tma: Optional[cute.ComposedLayout],
        kc_rope_smem_layout_for_tma: Optional[cute.ComposedLayout],
        vc_smem_layout_for_tma: Optional[cute.ComposedLayout],
        cta_layout_vmnk: cute.Layout,
        tile_sched_params: MLAStaticTileSchedulerParams,
        scan_tiled_mma: cute.TiledMma,
        tma_atom_ik: cute.CopyAtom,
        mIdxK: cute.Tensor,
        tma_atom_is: cute.CopyAtom,
        mIdxS: cute.Tensor,
        tma_atom_iq: cute.CopyAtom,
        mIdxQ: cute.Tensor,
        tma_atom_iw: cute.CopyAtom,
        mIdxW: cute.Tensor,
        scan_a_layout: cute.ComposedLayout,
        scan_b_layout: cute.ComposedLayout,
        scan_a_tma_view: cute.ComposedLayout,
        scan_w_layout: cute.Layout,
        mIdxBT: cute.Tensor,
        mMlaBT: cute.Tensor,
        mla_block_scale: cutlass.Int32,
        mla_block_offset: cutlass.Int32,
        mCtxLens: cute.Tensor,
        mAttnLens: cute.Tensor,
        mScanPlan: cute.Tensor,
        mGates: cute.Tensor,
        mLists: cute.Tensor,
        mStates: cute.Tensor,
        mScores: cute.Tensor,
        progress_base: cutlass.Int64,
        idx_base: cutlass.Int64,
        idx_block_bytes: cutlass.Int64,
        q_base: cutlass.Int64,
        rope_fq: cutlass.Int64,
        rope_qpe: cutlass.Int64,
        rope_qpe_st: cutlass.Int32,
        rope_qpe_sh: cutlass.Int32,
        rope_lat: cutlass.Int64,
        rope_lat_st: cutlass.Int32,
        rope_cs: cutlass.Int64,
        rope_kvl: cutlass.Int64,
        SharedStorage: cutlass.Constexpr,
    ):
        self._fused_kernel_body(
            tiled_mma_qk, tiled_mma_pv, tma_atom_q_latent, mQL, tma_atom_q_rope, mQR, mKV, mPT,
            mO, mLSE, mAccO, mAccLSE, split_kv, cache_seqs, kv_bounds, cum_seq_lens_q,
            block_split_kvs, softmax_scale_log2, output_scale, refresh_scale, refresh_budget,
            gates2, gate_tiled_mma, gate_a_layout, gate_b_layout, gate_b_tma_view, tma_atom_gs,
            mGateSig, mGateQ, mGateW, mGateMu, mGateHist, mGateNf, mGateSlots, mGateCoef,
            mGateUnit, mGateRows, mGateOut, mGateOut2, mGateVerify, gate_rec_base,
            q_latent_smem_layout_staged, q_rope_smem_layout_staged, kc_latent_smem_layout_staged,
            kc_rope_smem_layout_staged, p_smem_layout_staged, vc_smem_layout_staged,
            kc_latent_smem_layout_for_tma, kc_rope_smem_layout_for_tma, vc_smem_layout_for_tma,
            cta_layout_vmnk, tile_sched_params, scan_tiled_mma, tma_atom_ik, mIdxK, tma_atom_is,
            mIdxS, tma_atom_iq, mIdxQ, tma_atom_iw, mIdxW, scan_a_layout, scan_b_layout,
            scan_a_tma_view, scan_w_layout, mIdxBT, mMlaBT, mla_block_scale, mla_block_offset,
            mCtxLens, mAttnLens, mScanPlan, mGates, mLists, mStates, mScores, progress_base,
            idx_base, idx_block_bytes, q_base, rope_fq, rope_qpe, rope_qpe_st, rope_qpe_sh,
            rope_lat, rope_lat_st, rope_cs, rope_kvl, SharedStorage,
        )  # fmt: skip

    @cute.jit
    def _fused_kernel_body(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_q_latent: Optional[cute.CopyAtom],
        mQL: cute.Tensor,
        tma_atom_q_rope: Optional[cute.CopyAtom],
        mQR: cute.Tensor,
        mKV: cute.Tensor,
        mPT: cute.Tensor,
        mO: Optional[cute.Tensor],
        mLSE,
        mAccO: Optional[cute.Tensor],
        mAccLSE: Optional[cute.Tensor],
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        output_scale: cutlass.Float32,
        refresh_scale: Optional[cute.Tensor],
        refresh_budget: Optional[cutlass.Int32],
        gates2: Optional[cute.Tensor],
        gate_tiled_mma: Optional[cute.TiledMma],
        gate_a_layout: Optional[cute.ComposedLayout],
        gate_b_layout: Optional[cute.ComposedLayout],
        gate_b_tma_view: Optional[cute.ComposedLayout],
        tma_atom_gs: Optional[cute.CopyAtom],
        mGateSig: Optional[cute.Tensor],
        mGateQ: Optional[cute.Tensor],
        mGateW: Optional[cute.Tensor],
        mGateMu: Optional[cute.Tensor],
        mGateHist: Optional[cute.Tensor],
        mGateNf: Optional[cute.Tensor],
        mGateSlots: Optional[cute.Tensor],
        mGateCoef: Optional[cute.Tensor],
        mGateUnit: Optional[cute.Tensor],
        mGateRows: Optional[cute.Tensor],
        mGateOut: Optional[cute.Tensor],
        mGateOut2: Optional[cute.Tensor],
        mGateVerify: Optional[cute.Tensor],
        gate_rec_base: Optional[cutlass.Int32],
        q_latent_smem_layout_staged: cute.ComposedLayout,
        q_rope_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_staged: cute.ComposedLayout,
        kc_rope_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        vc_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_for_tma: Optional[cute.ComposedLayout],
        kc_rope_smem_layout_for_tma: Optional[cute.ComposedLayout],
        vc_smem_layout_for_tma: Optional[cute.ComposedLayout],
        cta_layout_vmnk: cute.Layout,
        tile_sched_params: MLAStaticTileSchedulerParams,
        scan_tiled_mma: cute.TiledMma,
        tma_atom_ik: cute.CopyAtom,
        mIdxK: cute.Tensor,
        tma_atom_is: cute.CopyAtom,
        mIdxS: cute.Tensor,
        tma_atom_iq: cute.CopyAtom,
        mIdxQ: cute.Tensor,
        tma_atom_iw: cute.CopyAtom,
        mIdxW: cute.Tensor,
        scan_a_layout: cute.ComposedLayout,
        scan_b_layout: cute.ComposedLayout,
        scan_a_tma_view: cute.ComposedLayout,
        scan_w_layout: cute.Layout,
        mIdxBT: cute.Tensor,
        mMlaBT: cute.Tensor,
        mla_block_scale: cutlass.Int32,
        mla_block_offset: cutlass.Int32,
        mCtxLens: cute.Tensor,
        mAttnLens: cute.Tensor,
        mScanPlan: cute.Tensor,
        mGates: cute.Tensor,
        mLists: cute.Tensor,
        mStates: cute.Tensor,
        mScores: cute.Tensor,
        progress_base: cutlass.Int64,
        idx_base: cutlass.Int64,
        idx_block_bytes: cutlass.Int64,
        q_base: cutlass.Int64,
        rope_fq: cutlass.Int64,
        rope_qpe: cutlass.Int64,
        rope_qpe_st: cutlass.Int32,
        rope_qpe_sh: cutlass.Int32,
        rope_lat: cutlass.Int64,
        rope_lat_st: cutlass.Int32,
        rope_cs: cutlass.Int64,
        rope_kvl: cutlass.Int64,
        SharedStorage: cutlass.Constexpr,
    ):
        """The device split_kv kernel implementation of the Multi-Head Latent Attention.

        This kernel coordinates multiple specialized warps to perform different phases of the MLA computation:
        1. Load warp: Loads Q/C latent/rope data from global memory to shared memory using TMA
        2. MMA warp: Performs matrix multiplications (Q*K^T and P*V)
        3. Compute warps: Compute softmax and do rescaling on accumulators, and store the intermediate/final results
        to global memory

        The kernel produces either intermediate or final results of the MLA computation based on the split_kv parameter.
        When split_kv is 1, the kernel generates the final results directly. Otherwise, it produces intermediate results
        that will later be combined by a reduction kernel.

        The kernel implements a complex pipeline with overlapping computation and memory operations,
        using tensor memory access (TMA) for efficient data loading, warp specialization for different
        computation phases.

        :param tiled_mma_qk: Tiled MMA for Q*K^T
        :type tiled_mma_qk: cute.TiledMma
        :param tiled_mma_pv: Tiled MMA for P*V
        :type tiled_mma_pv: cute.TiledMma
        :param tma_atom_q_latent: TMA copy atom for query latent tensor
        :type tma_atom_q_latent: cute.CopyAtom
        :param mQL: query latent tensor
        :type mQL: cute.Tensor
        :param tma_atom_q_rope: TMA copy atom for query rope tensor
        :type tma_atom_q_rope: cute.CopyAtom
        :param mQR: query rope tensor
        :type mQR: cute.Tensor
        :param mKV: KV pool ``[rows, latent_dim + rope_dim]`` (row-major)
        :type mKV: cute.Tensor
        :param mPT: Page table tensor
        :type mPT: cute.Tensor
        :param mO: Output tensor
        :type mO: cute.Tensor
        :param mLSE: Log-sum-exp tensor, or the compile-time tuple
            ``(lse, softmax_stats)`` for the Helix variant.
        :param mAccO: Intermediate accumulator output tensor
        :type mAccO: cute.Tensor
        :param mAccLSE: Intermediate accumulator log-sum-exp tensor
        :type mAccLSE: cute.Tensor
        :param split_kv: The split_kv parameter
        :type split_kv: cutlass.Int32
        :param cache_seqs: The variable sequence length tensor
        :type cache_seqs: cute.Tensor
        :param block_split_kvs: The per-block split_kv values tensor
        :type block_split_kvs: cute.Tensor
        :param softmax_scale_log2: The log2 scale factor for softmax
        :type softmax_scale_log2: cutlass.Float32
        :param output_scale: The scale factor for the output
        :type output_scale: cutlass.Float32
        :param q_latent_smem_layout_staged: Shared memory layout for query tensor
        :type q_latent_smem_layout_staged: cute.ComposedLayout
        :param q_rope_smem_layout_staged: Shared memory layout for query rope tensor
        :type q_rope_smem_layout_staged: cute.ComposedLayout
        :param kc_latent_smem_layout_staged: Shared memory layout for key tensor
        :type kc_latent_smem_layout_staged: cute.ComposedLayout
        :param kc_rope_smem_layout_staged: Shared memory layout for key rope tensor
        :type kc_rope_smem_layout_staged: cute.ComposedLayout
        :param p_smem_layout_staged: Shared memory layout for probability matrix
        :type p_smem_layout_staged: cute.ComposedLayout
        :param vc_smem_layout_staged: Shared memory layout for value tensor
        :type vc_smem_layout_staged: cute.ComposedLayout
        :param cta_layout_vmnk: Layout for compute threads
        :type cta_layout_vmnk: cute.Layout
        :param tile_sched_params: Scheduling parameters for work distribution
        :type tile_sched_params: MLAStaticTileSchedulerParams
        :param SharedStorage: Shared storage for the kernel
        :type SharedStorage: cutlass.Constexpr
        """

        mSoftmaxStats = None
        if cutlass.const_expr(self.emit_softmax_stats):
            mLSE, mSoftmaxStats = mLSE

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        if cutlass.const_expr(self.trace_tiles):
            # Every CTA's start: progress[2520 + CTA // 8, CTA % 8].
            if tidx == 0 and bidx < 160:
                st_global_i32(progress_base + cutlass.Int64(2520 * 8 + bidx) * 4, globaltimer_lo())

        if cutlass.const_expr(self.trace_tiles):
            if tidx == 0 and bidx < 160:
                st_global_i32(progress_base + cutlass.Int64(2820 * 8 + bidx) * 4, globaltimer_lo())
        # scan_head: scan row l's length in lane l, requested before the barriers are set up
        # (the lengths come from the step's metadata, written before the step's kernels).
        pre_len = None
        if cutlass.const_expr(self.scan_head):
            r_pre = cutlass.min(
                cute.arch.lane_idx(), mCtxLens.shape[0] // self.scan_qn - cutlass.Int32(1)
            )
            pre_len = self._scan_len(mCtxLens, r_pre)
        # The step's scan plan (one round trip) and, from its block ids, the first scan steps'
        # index-K pages into L2, requested while the CTA sets up.
        plan_pre = None
        if cutlass.const_expr(self.scan_plan_given and self.code_warmup):
            # With a warm-up pair the plan covers the other pairs; the warm-up pair reads the
            # last of them (its own slice is empty, see _scan_range) and prefetches nothing.
            plan_warm = self._warmup_cta(tile_sched_params)
            plan_row = cutlass.min(
                bidx // 2,
                cute.arch.grid_dim()[0] // 2 - 1 - self._warmup_launch(tile_sched_params),
            )
            plan_pre = self._load_plan(mScanPlan, plan_row)
            if warp_idx == self.scan_load_warp_id:
                lane0 = cute.arch.lane_idx()
                if lane0 < self.SCAN_PLAN_PREFETCH_PAGES and plan_warm == 0:
                    blk = mScanPlan[(plan_row, PLAN_BLOCK_IDS + (bidx % 2) * PLAN_BLOCKS + lane0)]
                    bulk_prefetch_l2(
                        idx_base + cutlass.Int64(blk) * idx_block_bytes,
                        self.idx_page * (self.index_dim + 4),
                    )
        elif cutlass.const_expr(self.scan_plan_given):
            plan_pre = self._load_plan(mScanPlan, bidx // 2)
            if warp_idx == self.scan_load_warp_id:
                lane0 = cute.arch.lane_idx()
                if lane0 < self.SCAN_PLAN_PREFETCH_PAGES:
                    blk = mScanPlan[(bidx // 2, PLAN_BLOCK_IDS + (bidx % 2) * PLAN_BLOCKS + lane0)]
                    bulk_prefetch_l2(
                        idx_base + cutlass.Int64(blk) * idx_block_bytes,
                        self.idx_page * (self.index_dim + 4),
                    )
        # Analytic / sketch gate: the gate warps' values of the pair's gate rows.
        g_first = g_step = g_row = g_rec = g_mu = g_param = g_len = g_pre = None
        if cutlass.const_expr(self.sketch_gate):
            g_first = mCtxLens.shape[0] // self.scan_qn
            g_step = cutlass.Int32(1)
        if cutlass.const_expr(self.analytic_gate):
            g_first = mCtxLens.shape[0]
            g_step = cutlass.Int32(1)
            g_row = mCtxLens.shape[0]
            g_rec = cutlass.Int32(0)
            g_slot = cutlass.Int32(0)
            g_mu = cutlass.Float32(0.0)
            g_param = cutlass.Float32(0.0)
            g_len = cutlass.Int32(0)
            g_pre_w = cutlass.Float32(0.0)
            g_pre_un = cutlass.Float32(0.0)
            g_pre_q = None
            if cutlass.const_expr(self.analytic_gate_early):
                g_pre_q = cute.make_rmem_tensor(64 // (self.GATE_WARPS // 4) // 4, Int32)
        # Prefetch tma descriptor
        if cutlass.const_expr(not self.scan_only):
            if warp_idx == self.mma_qk_warp_id:
                cpasync.prefetch_descriptor(tma_atom_q_latent)
                cpasync.prefetch_descriptor(tma_atom_q_rope)

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        if cutlass.const_expr(self.scan_queue):
            # The queue's control words start at zero (before the CTA's first barrier).
            if warp_idx == 0 and cute.arch.lane_idx() < 16:
                st_shared_i32(
                    cutlass.Int32(storage.smem_p.data_ptr().toint())
                    + self.Q_CTL
                    + 4 * cute.arch.lane_idx(),
                    cutlass.Int32(0),
                )
        if cutlass.const_expr(self.tile_desc):
            # The tile descriptor ring's address, for the roles' helpers. (The ring outlives
            # its readers: see TILE_DESC_RING.)
            assert self.load_k_stage + 2 <= self.TILE_DESC_RING
            self._desc_base = cutlass.Int32(storage.sk_share.data_ptr().toint()) + 4 * (
                self._desc_word0() + self.TILE_DESC_WORD
            )
        gate = None
        if cutlass.const_expr(self.sketch_gate):
            fp8 = cutlass.Float8E4M3FN
            g_q_lat = storage.smem_q_latent.data_ptr()
            g_small = storage.smem_q_rope.data_ptr()
            g_bars = (
                cute.recast_ptr(storage.smem_p.data_ptr(), dtype=cutlass.Int64)
                + self._scan_ctrl_layout()[5]
            )
            g_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            gate = SimpleNamespace(
                mma=gate_tiled_mma,
                tma_atom=tma_atom_gs,
                mSig=mGateSig,
                b_tma_view=gate_b_tma_view,
                sA=cute.make_tensor(
                    cute.recast_ptr(g_q_lat, swizzle_=gate_a_layout.inner, dtype=fp8),
                    gate_a_layout.outer,
                ),
                sB=cute.make_tensor(
                    cute.recast_ptr(
                        g_q_lat + self.GATE_B_OFF, swizzle_=gate_b_layout.inner, dtype=fp8
                    ),
                    gate_b_layout.outer,
                ),
                bar=g_bars,
                small_ptr=g_small,
                slot_addr=self._gate_slot_addr(storage),
                mW=mGateW,
                mMu=mGateMu,
                mHist=mGateHist,
                mNf=mGateNf,
                mSlots=mGateSlots,
                mRows=mGateRows,
                mOut=mGateOut,
                mOut2=mGateOut2,
                sk_k_base=mGateQ.iterator.toint() if mGateQ is not None else cutlass.Int64(0),
                rec_base=gate_rec_base,
                mLens=mCtxLens,
                batch=mCtxLens.shape[0],
                cta=bidx % 2,
                leader=g_rank // 2 * 2,
                pair_mask=cutlass.Int16(3) << (g_rank // 2 * 2),
            )
        if cutlass.const_expr(self.analytic_gate):
            # arrays in the query rope buffer (both idle until attention; see GATE_B_OFF).
            g_q_lat = storage.smem_q_latent.data_ptr()
            g_small = storage.smem_q_rope.data_ptr()
            # Its barriers follow the scan's control words in K2's P buffer (invalidated with the
            # scan's barriers).
            g_bars = (
                cute.recast_ptr(storage.smem_p.data_ptr(), dtype=cutlass.Int64)
                + self._scan_ctrl_layout()[5]
            )
            g_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            gate = SimpleNamespace(
                mma=gate_tiled_mma,
                tma_atom=tma_atom_gs,
                mSig=mGateSig,
                b_tma_view=gate_b_tma_view,
                sA=cute.make_tensor(
                    cute.recast_ptr(g_q_lat, swizzle_=gate_a_layout.inner, dtype=BFloat16),
                    gate_a_layout.outer,
                ),
                sB=cute.make_tensor(
                    cute.recast_ptr(
                        g_q_lat + self.GATE_B_OFF, swizzle_=gate_b_layout.inner, dtype=BFloat16
                    ),
                    gate_b_layout.outer,
                ),
                a_ptr=cute.recast_ptr(g_q_lat, dtype=BFloat16),
                a_base=cutlass.Int32(g_q_lat.toint()),
                bar=g_bars,
                small_ptr=g_small,
                slot_addr=self._gate_slot_addr(storage),
                mQ=mGateQ,
                mW=mGateW,
                mMu=mGateMu,
                mHist=mGateHist,
                mNf=mGateNf,
                mSlots=mGateSlots,
                mCoef=mGateCoef,
                mUnit=mGateUnit,
                mRows=mGateRows,
                mOut=mGateOut,
                mOut2=mGateOut2,
                mVerify=mGateVerify,
                rec_base=gate_rec_base,
                mLens=mCtxLens,
                batch=mCtxLens.shape[0],
                cta=bidx % 2,
                leader=g_rank // 2 * 2,
                pair_mask=cutlass.Int16(3) << (g_rank // 2 * 2),
            )

        # Tensor memory dealloc barrier init.
        # TMEM lifetime is owned by mma_pv warp (W11) - the LAST TMEM user.
        # W8 (mma_qk) finishes earlier via mma_s pipeline back-pressure, but W11
        # keeps reading P / writing O until its mma_o.producer_tail. Putting
        # allocate + free on W11 avoids the race where W8 frees TMEM while
        # W11 still has in-flight mma_pv.
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.mma_pv_warp_id,
            is_two_cta=self.use_2cta_instrs,
            num_allocated_columns=cute.arch.get_max_tmem_alloc_cols("sm_100"),
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        load_q_pipeline = load_k_pipeline = load_v_pipeline = kv_rope_pipeline = None
        load_k_peer = load_v_peer = None
        mma_s_pipeline = p_mma_pipeline = p_cor_pipeline = mma_o_pipeline = None
        kv_base = mKV.iterator.toint()
        if cutlass.const_expr(not self.scan_only):
            load_q_pipeline = self.make_and_init_load_qkv_pipeline(
                storage.load_q_mbar_ptr.data_ptr(),
                cta_layout_vmnk,
                self.load_q_stage,
                self.tma_copy_q_bytes,
            )
            if cutlass.const_expr(self.v_gather or self.kv_inplace):
                # K stages freed by the QK MMA commit alone; V stages filled by the V warp's cp.async.
                # With kv_inplace: K stages freed by the PV MMA's commit; the V pipeline's full
                # barriers count the V warp's gathers into a K stage, its empty barriers the stage's
                # QK MMA commit.
                load_k_pipeline = self._cp_async_umma_pipeline(
                    storage.load_k_mbar_ptr.data_ptr(), cta_layout_vmnk, self.load_k_stage
                )
                load_v_pipeline = self._cp_async_umma_pipeline(
                    storage.load_v_mbar_ptr.data_ptr(), cta_layout_vmnk, self.load_v_stage
                )
            else:
                load_k_pipeline = self.make_and_init_cp_async_umma_pipeline(
                    storage.load_k_mbar_ptr.data_ptr(), cta_layout_vmnk, self.load_k_stage
                )
                load_v_pipeline = self.make_and_init_v_from_k_pipeline(
                    storage.load_v_mbar_ptr.data_ptr(), cta_layout_vmnk, self.load_v_stage
                )
            if cutlass.const_expr(self.kv_rope_ring):
                # Rope stages: written with their tile's latent blocks (the K stage's full barrier),
                # freed by the tile's QK MMA commit.
                kv_rope_pipeline = self._cp_async_umma_pipeline(
                    storage.kv_rope_mbar_ptr.data_ptr(), cta_layout_vmnk, self.k_ring_stages
                )
            peer_group = (
                pipeline.PipelineOp.AsyncThread,
                pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            )
            load_k_peer = pipeline.MbarrierArray(
                storage.load_k_peer_mbar_ptr.data_ptr(), self.load_k_stage, peer_group
            )
            load_v_peer = pipeline.MbarrierArray(
                storage.load_v_peer_mbar_ptr.data_ptr(), self.load_v_stage, peer_group
            )
            mma_s_pipeline = self.make_and_init_mma_s_pipeline(
                storage.mma_s_mbar_ptr.data_ptr(), cta_layout_vmnk
            )
            p_mma_pipeline = self.make_and_init_p_mma_pipeline(
                storage.p_mma_mbar_ptr.data_ptr(), cta_layout_vmnk
            )
            p_cor_pipeline = self.make_and_init_p_cor_pipeline(storage.p_cor_mbar_ptr.data_ptr())
            mma_o_pipeline = self.make_and_init_mma_o_pipeline(
                storage.mma_o_mbar_ptr.data_ptr(), cta_layout_vmnk
            )

        # Scan barriers (plain mbarriers: only pointers travel through the roles' loops).
        # They live in K2's P buffer (unused until attention starts) and are invalidated after
        # the scan; the item and mask slots follow them.
        scan_bar_base = cute.recast_ptr(storage.smem_p.data_ptr(), dtype=cutlass.Int64)
        scan_bar_names, scan_bar_counts, scan_item_word, scan_mask_word, scan_hist_word, _ = (
            self._scan_ctrl_layout()
        )
        scan_bar = {}
        scan_bar_word = 0
        for name, count in zip(scan_bar_names, scan_bar_counts):
            scan_bar[name] = scan_bar_base + scan_bar_word
            scan_bar_word += count
        scan_ring_full = scan_bar["ring_full"]
        scan_ring_empty = scan_bar["ring_empty"]
        scan_q_full = scan_bar["q_full"]
        scan_q_empty = scan_bar["q_empty"]
        scan_w_full = scan_bar["w_full"]
        scan_w_empty = scan_bar["w_empty"]
        scan_acc_full = scan_bar["acc_full"]
        scan_acc_empty = scan_bar["acc_empty"]
        scan_sc_full = scan_bar["sc_full"]
        scan_sc_empty = scan_bar["sc_empty"]
        scan_mask_full = scan_bar["mask_full"]
        scan_mask_empty = scan_bar["mask_empty"]
        # Attend-only launches scan nothing: no scan barriers.
        if cutlass.const_expr(self.scan_head and not self.attend_only):
            if warp_idx == self.scan_load_warp_id:
                # As below, a barrier per lane (each array has at most 32).
                ln = cute.arch.lane_idx()
                for arr, n, count in (
                    (scan_ring_full, self.scan_ring_stages, 2),
                    (scan_ring_empty, self.scan_ring_stages, 1),
                    (scan_q_full, self.scan_item_slots, 2),
                    (scan_q_empty, self.scan_item_slots, 2 if self.scan_dual_mma else 1),
                    (scan_w_full, self.scan_item_slots, 1),
                    (
                        scan_w_empty,
                        self.scan_item_slots,
                        len(self.scan_list_warp_ids) + 4 * self.scan_groups + self.scan_queue,
                    ),
                    (scan_acc_full, self.scan_acc_stages, 1),
                    (scan_acc_empty, self.scan_acc_stages, 8),
                    (scan_sc_full, self.scan_sc_stages, 1),
                    (scan_sc_empty, self.scan_sc_stages, 4),
                    (scan_mask_full, self.scan_mask_stages, 4),
                    (scan_mask_empty, self.scan_mask_stages, 1 + self.scan_queue),
                ):
                    assert n <= 32
                    if ln < n:
                        cute.arch.mbarrier_init(arr + ln, count)
                if ln == 0:
                    cute.arch.mbarrier_init(scan_bar["rc_scored"], 2 * self.rc_pairs)
                    cute.arch.mbarrier_init(scan_bar["rc_low"], 2 * self.rc_pairs)
                    cute.arch.mbarrier_init(scan_bar["rc_cnt"], 1)
                    if cutlass.const_expr(self.row_clusters):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            scan_bar["rc_cnt"], 2 * self.rc_pairs * 4
                        )
                    if cutlass.const_expr(self.scan_groups > self.scan_acc_stages):
                        cnt = cute.recast_ptr(scan_bar_base + scan_hist_word, dtype=cutlass.Int32)
                        for i in cutlass.range_constexpr(self.scan_acc_stages):
                            st_shared_i32(
                                cutlass.Int32((cnt + self._acc_cnt_off() + i).toint()),
                                cutlass.Int32(0),
                            )
                cute.arch.mbarrier_init_fence()
        elif cutlass.const_expr(not self.attend_only):
            if warp_idx == self.scan_load_warp_id:
                with cute.arch.elect_one():
                    # ring_full / q_full / acc_empty are waited on in the leader CTA only.
                    for i in cutlass.range_constexpr(self.scan_ring_stages):
                        # One expect-tx arrival per CTA of the pair.
                        cute.arch.mbarrier_init(scan_ring_full + i, 2)
                        # The pair MMA's commit, multicast to both CTAs.
                        cute.arch.mbarrier_init(scan_ring_empty + i, 1)
                    for i in cutlass.range_constexpr(self.scan_item_slots):
                        cute.arch.mbarrier_init(scan_q_full + i, 2)
                        # The leader's MMA warp(s) commit once they issued the item's MMAs.
                        cute.arch.mbarrier_init(scan_q_empty + i, 2 if self.scan_dual_mma else 1)
                        cute.arch.mbarrier_init(scan_w_full + i, 1)
                        # Both list warps (the item's after its last keep mask) and every scoring
                        # warp.
                        cute.arch.mbarrier_init(
                            scan_w_empty + i,
                            len(self.scan_list_warp_ids) + 4 * self.scan_groups + self.scan_queue,
                        )
                    for i in cutlass.range_constexpr(self.scan_acc_stages):
                        cute.arch.mbarrier_init(scan_acc_full + i, 1)
                        # The step's four scoring warps in either CTA.
                        cute.arch.mbarrier_init(scan_acc_empty + i, 8)
                    for i in cutlass.range_constexpr(self.scan_sc_stages):
                        cute.arch.mbarrier_init(scan_sc_full + i, 1)
                        cute.arch.mbarrier_init(scan_sc_empty + i, 4)
                    for i in cutlass.range_constexpr(self.scan_mask_stages):
                        # One mask word per scoring warp of the step; freed by the item's list warp.
                        cute.arch.mbarrier_init(scan_mask_full + i, 4)
                        cute.arch.mbarrier_init(scan_mask_empty + i, 1 + self.scan_queue)
                    # Row clusters: one arrival per CTA of the cluster once its scoring is done.
                    cute.arch.mbarrier_init(scan_bar["rc_scored"], 2 * self.rc_pairs)
                    cute.arch.mbarrier_init(scan_bar["rc_low"], 2 * self.rc_pairs)
                    # The cluster's kept-key counts arrive as transaction bytes (st.async).
                    cute.arch.mbarrier_init(scan_bar["rc_cnt"], 1)
                    if cutlass.const_expr(self.row_clusters):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            scan_bar["rc_cnt"], 2 * self.rc_pairs * 4
                        )
                    if cutlass.const_expr(self.scan_groups > self.scan_acc_stages):
                        cnt = cute.recast_ptr(scan_bar_base + scan_hist_word, dtype=cutlass.Int32)
                        for i in cutlass.range_constexpr(self.scan_acc_stages):
                            st_shared_i32(
                                cutlass.Int32((cnt + self._acc_cnt_off() + i).toint()),
                                cutlass.Int32(0),
                            )
                cute.arch.mbarrier_init_fence()

        if cutlass.const_expr(self.sketch_gate):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for b, count in (
                        (self.GATE_BAR_B, 2),
                        (self.GATE_BAR_A, 2),
                        (self.GATE_BAR_ACC, 1),
                        (self.GATE_BAR_DONE, 2),
                        (self.GATE_BAR_FREE, 1),
                        (self.GATE_BAR_PEER, 1),
                    ):
                        cute.arch.mbarrier_init(gate.bar + b, count)
                cute.arch.mbarrier_init_fence()
                if cutlass.const_expr(self.analytic_gate_use and self.analytic_gate_all):
                    if cute.arch.lane_idx() < 2 * self.GATE_SLOTS:
                        st_shared_i32(gate.slot_addr + 4 * cute.arch.lane_idx(), cutlass.Int32(0))
        if cutlass.const_expr(self.analytic_gate):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    # B: this CTA's expect-tx arrival; A: one arrival per CTA; D ready: the MMA's
                    # commit; the pair's gates done: one arrival per CTA; the buffers free.
                    for b, count in (
                        (self.GATE_BAR_B, 1),
                        (self.GATE_BAR_A, 2),
                        (self.GATE_BAR_ACC, 1),
                        (self.GATE_BAR_DONE, 2),
                        (self.GATE_BAR_FREE, 1),
                    ):
                        cute.arch.mbarrier_init(gate.bar + b, count)
                cute.arch.mbarrier_init_fence()
                if cutlass.const_expr(self.analytic_gate_use and self.analytic_gate_all):
                    # The rows' gate words start unwritten (read after the CTA barrier below).
                    if cute.arch.lane_idx() < 2 * self.GATE_SLOTS:
                        st_shared_i32(gate.slot_addr + 4 * cute.arch.lane_idx(), cutlass.Int32(0))

        if cutlass.const_expr(self.cluster_combine):
            # One phase each (see FloodgateSparseMlaDecodeFP8.epilogue_combine).
            if warp_idx == self.mma_qk_warp_id:
                with cute.arch.elect_one():
                    # Every owner arrives on every sender's ready barrier; an owner receives
                    # every sending pair's slice and log-sum-exp but its own.
                    cute.arch.mbarrier_init(storage.combine_lse_mbar_ptr, self.cc_owners)
                    cute.arch.mbarrier_init(storage.combine_o_mbar_ptr, 1)
                    senders = self.cluster_pairs - 1
                    if cutlass.const_expr(self.cc_owners > self.cluster_pairs):
                        senders = (
                            self.cluster_pairs
                            - 1
                            + (cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) % 2)
                        )
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        storage.combine_o_mbar_ptr,
                        senders * (64 * self.latent_dim * 2 // self.cc_owners + 64 * 4),
                    )
            cute.arch.mbarrier_init_fence()

        if cutlass.const_expr(self.unit_shared):
            # The unit word names no row yet.
            if warp_idx == 0:
                st_shared_i32(cutlass.Int32(storage.sk_share.data_ptr().toint()), cutlass.Int32(0))
        if cutlass.const_expr(self.concurrent_stub):
            # The queue's control words: nothing enqueued, no unit closed (as ``scan_queue``
            # zeroes them).
            if warp_idx == 0:
                for i in cutlass.range_constexpr(16):
                    st_shared_i32(
                        cutlass.Int32(storage.smem_p.data_ptr().toint()) + self.Q_CTL + 4 * i,
                        cutlass.Int32(0),
                    )
        if cutlass.const_expr(self.tile_desc):
            # Nor do the unit words of the descriptor ring.
            if warp_idx == 0:
                for i in cutlass.range_constexpr(self.TILE_DESC_RING):
                    st_shared_i32(
                        cutlass.Int32(storage.sk_share.data_ptr().toint())
                        + 4 * (self._desc_word0() + i),
                        cutlass.Int32(0),
                    )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=self.launch_cluster_mnk, is_relaxed=True)

        # Generate smem tensor Q/KC/VC/exchange
        sQ = sQ_rope = sKC = sKC_rope = sVC = sP = None
        softmax_smem_exchange = epilogue_smem_exchange = None
        if cutlass.const_expr(not self.scan_only):
            # (MMA, MMA_H, MMA_R, PIPE)
            sQ = storage.smem_q_latent.get_tensor(
                q_latent_smem_layout_staged.outer, swizzle=q_latent_smem_layout_staged.inner
            )
            sQ_rope = storage.smem_q_rope.get_tensor(
                q_rope_smem_layout_staged.outer, swizzle=q_rope_smem_layout_staged.inner
            )
            # (MMA, MMA_K, MMA_R, PIPE)
            sKC = storage.smem_kc_latent.get_tensor(
                kc_latent_smem_layout_staged.outer,
                swizzle=kc_latent_smem_layout_staged.inner,
            )
            sKC_rope = storage.smem_kc_rope.get_tensor(
                kc_rope_smem_layout_staged.outer, swizzle=kc_rope_smem_layout_staged.inner
            )
            # (MMA, MMA_D, MMA_K, PIPE)
            sVC = storage.smem_vc.get_tensor(
                vc_smem_layout_staged.outer, swizzle=vc_smem_layout_staged.inner
            )
            # (MMA, MMA_H, MMA_K)
            sP = storage.smem_p.get_tensor(
                p_smem_layout_staged.outer, swizzle=p_smem_layout_staged.inner
            )
            # (compute_threads,) - doubled for 2softmax (both groups exchange concurrently).
            softmax_smem_exchange = storage.softmax_smem_exchange.get_tensor(
                cute.make_layout(2 * self.num_compute_warps * self.threads_per_warp)
            )
            epilogue_smem_exchange = storage.epilogue_smem_exchange.get_tensor(
                cute.make_layout(self.num_compute_warps * self.threads_per_warp)
            )
        scan = None
        if cutlass.const_expr(not self.attend_only):
            # The scan's buffers live in K2's K / V buffers (the scan ends before attention starts):
            # index-K ring in the K latent ring, query halves in the K rope ring, key scales and head
            # weights in the V ring.
            sIK = storage.smem_kc_latent.get_tensor(
                scan_a_layout.outer, swizzle=scan_a_layout.inner
            )
            if cutlass.const_expr(self.scan_q_in_v):
                sIQ = cute.make_tensor(
                    cute.recast_ptr(
                        storage.smem_vc.data_ptr() + self.scan_q_v_off,
                        swizzle_=scan_b_layout.inner,
                        dtype=cutlass.Float8E4M3FN,
                    ),
                    scan_b_layout.outer,
                )
            else:
                sIQ = storage.smem_kc_rope.get_tensor(
                    scan_b_layout.outer, swizzle=scan_b_layout.inner
                )
            sIS = cute.make_tensor(
                cute.recast_ptr(storage.smem_vc.data_ptr(), dtype=cutlass.Float32),
                cute.make_layout((self.scan_tile, self.scan_sc_stages)),
            )
            sIW = cute.make_tensor(
                cute.recast_ptr(
                    storage.smem_vc.data_ptr() + self.scan_tile * self.scan_sc_stages * 4,
                    dtype=Float16,
                ),
                scan_w_layout,
            )
            sMask = cute.make_tensor(
                cute.recast_ptr(scan_bar_base + scan_mask_word, dtype=cutlass.Int32),
                cute.make_layout((self.mask_words, self.scan_mask_stages)),
            )
            # Scan item slots (row, first step, steps, length, gate, kind; with given_rows the
            # query rows' gates from word 8).
            sItem = cute.make_tensor(
                cute.recast_ptr(scan_bar_base + scan_item_word, dtype=cutlass.Int32),
                cute.make_layout((self.item_words, self.scan_item_slots)),
            )
            # This cluster's slice of all rows' pair steps (see _scan_range).
            clusters = cute.arch.grid_dim()[0] // 2
            if cutlass.const_expr(self.trace_tiles):
                if tidx == 0 and bidx < 160:
                    st_global_i32(
                        progress_base + cutlass.Int64(2800 * 8 + bidx) * 4, globaltimer_lo()
                    )
            warm = None
            if cutlass.const_expr(self.code_warmup):
                warm = self._warmup_launch(tile_sched_params)
            scan_row0, scan_off0, scan_p0, scan_p1, scan_lens0 = self._scan_range(
                mCtxLens, bidx // 2, clusters, mScanPlan, plan_pre, pre_len, warm=warm
            )
            if cutlass.const_expr(self.sketch_gate):
                if warp_idx < self.GATE_WARPS:
                    g_first, g_step = self._sketch_gate_range(
                        mScanPlan, tile_sched_params, mCtxLens.shape[0] // self.scan_qn
                    )
            if cutlass.const_expr(self.analytic_gate):
                # The gate warps: the pair's gate rows (lengths, request slots and the scan plan come
                # from before the step's kernels) and the first one's length and slot, requested here;
                # the rest after the CTA barrier.
                if warp_idx < self.GATE_WARPS:
                    g_first, g_step = self._gate_rows(
                        mScanPlan, tile_sched_params, mCtxLens.shape[0]
                    )
                    g_f = cutlass.min(g_first, mCtxLens.shape[0] - 1)
                    g_len = self._gate_pair_len(mCtxLens, g_f)
                    g_slot = mGateSlots[g_f // self.rows_per_request]
            if cutlass.const_expr(self.trace_tiles):
                if tidx == 0 and bidx < 160:
                    st_global_i32(
                        progress_base + cutlass.Int64(2680 * 8 + bidx) * 4, globaltimer_lo()
                    )
            # The CTA pair whose scan steps, items and list batches ``_stamp`` / ``_stamp_item`` /
            # ``_stamp_lbatch`` record (its first CTA): pair 0, with the role split the first scanning
            # pair.
            trace_b0 = cutlass.Int32(0)
            if cutlass.const_expr(self.trace_timing and self.v3_split):
                trace_b0 = 2 * (clusters - mScanPlan[(0, self.V3_PAIRS_WORD)])
            # Gate selection histograms (256 bins per scoring warp + result words) after the slots.
            hist_base = cute.recast_ptr(scan_bar_base + scan_hist_word, dtype=cutlass.Int32)
            sHist = cute.make_tensor(hist_base, cute.make_layout(256 * 4 * self.scan_groups + 8))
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
                sIK=sIK,
                ring_v_base=cutlass.Int32(storage.smem_vc.data_ptr().toint())
                + self.scan_ring_v_off,
                sIQ=sIQ,
                sIS=sIS,
                sIW=sIW,
                sMask=sMask,
                sItem=sItem,
                cluster=bidx // 2,
                clusters=clusters,
                warm=warm,
                row0=scan_row0,
                lens0=scan_lens0,
                mScanPlan=mScanPlan,
                off0=scan_off0,
                p0=scan_p0,
                p1=scan_p1,
                ring_full=scan_ring_full,
                ring_empty=scan_ring_empty,
                q_full=scan_q_full,
                q_empty=scan_q_empty,
                w_full=scan_w_full,
                w_empty=scan_w_empty,
                acc_full=scan_acc_full,
                acc_empty=scan_acc_empty,
                sc_full=scan_sc_full,
                sc_empty=scan_sc_empty,
                mask_full=scan_mask_full,
                mask_empty=scan_mask_empty,
                mIdxBT=mIdxBT,
                mMlaBT=mMlaBT,
                mla_bt_base=mMlaBT.iterator.toint(),
                mla_bt_stride=cutlass.Int64(mMlaBT.layout.stride[0]),
                mla_block_scale=mla_block_scale,
                mla_block_offset=mla_block_offset,
                mCtxLens=mCtxLens,
                mGates=mGates,
                # refresh: each row's REFRESH_BINS / its bins' range above the gate, and the listed
                # keys a row's floor leaves above it (None otherwise).
                mRefreshScale=refresh_scale,
                refresh_budget=refresh_budget,
                # gate_counts: each row's second gate (None otherwise).
                mGates2=gates2,
                lists_base=mLists.iterator.toint(),
                states_base=mStates.iterator.toint(),
                progress=progress_base,
                batch=mCtxLens.shape[0],
                srows=mCtxLens.shape[0] // self.scan_qn,
                cta=bidx % 2,
                # The pair's leader CTA (its MMA issuer and barrier owner) and both CTAs' mask.
                leader=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) // 2 * 2,
                pair_mask=cutlass.Int16(3)
                << (cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) // 2 * 2),
                rc_scored=scan_bar["rc_scored"],
                rc_low=scan_bar["rc_low"],
                rc_cnt=scan_bar["rc_cnt"],
                rc_cnt_addr=cutlass.Int32(scan_bar["rc_cnt"].toint()),
                rc_scored_addr=cutlass.Int32(scan_bar["rc_scored"].toint()),
                rc_low_addr=cutlass.Int32(scan_bar["rc_low"].toint()),
                # Row clusters: the CTA's sample histograms, kept-key count and its keys' fp16
                # scores, in the Q latent buffer (idle until attention).
                rc_base=cutlass.Int32(storage.smem_q_latent.data_ptr().toint()),
                rank=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()),
                bidx=bidx,
                trace_b0=trace_b0,
                grid=cute.arch.grid_dim()[0],
                idx_base=idx_base,
                idx_block_bytes=idx_block_bytes,
                scores_base=mScores.iterator.toint(),
                scores_stride=cutlass.Int64(mScores.shape[1]),
                # Single keys: where each scores row's compact sample array starts (fp16 slots,
                # :func:`samples_offset`).
                samples_off=(
                    (cutlass.Int64(mScores.shape[1]) - LOW_HIST_SCORES)
                    * self.sample_stride
                    // (self.sample_stride + 1)
                    if self.sample_compact
                    else None
                ),
                sHist=sHist,
                hist_base=hist_base,
                # smem_sample_hist: this CTA's sample histograms, in the gate selection's.
                sample_hist=cutlass.Int32(hist_base.toint()) if self.smem_sample_hist else None,
                acc_cnt=cutlass.Int32((hist_base + self._acc_cnt_off()).toint()),
                # ``scan_queue``: the P buffer (``Q_*`` offsets).
                q_base=cutlass.Int32(storage.smem_p.data_ptr().toint())
                if self.scan_queue
                else None,
                stash_base=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                # Analytic / sketch gate: the pair's gates are done (the leader's barrier, ``scan_mma``).
                gate_done=gate.bar + self.GATE_BAR_DONE if self.any_gate else None,
                # ``analytic_gate_use`` with ``analytic_gate_all``: this CTA's gate words.
                ag_slot=self._gate_slot_addr(storage) if self.analytic_gate_use else None,
            )
        # What every attention role needs to size a row's work: its lists' states and length.
        rows = None
        if cutlass.const_expr(not self.scan_only):
            rows = SimpleNamespace(
                states_base=mStates.iterator.toint(),
                states=mStates,
                lists_base=mLists.iterator.toint(),
                batch=mCtxLens.shape[0],
                lens=mAttnLens,
                ctx=mCtxLens,
                # Stream-K: words 8-12 hold this cluster's share (``_attn_range``), written by the
                # scan loader before its cluster arrival.
                sk_pre=storage.sk_share.get_tensor(cute.make_layout(16)),
                # The states word of CTA parity 0's split-combine helper count.
                sc_word=self.SC_HELPER_WORD,
            )
            if cutlass.const_expr(self.attend_only and self.sc_helpers):
                rows.sc_word = (
                    self.SC_HELPER_WORD
                    + (self.SC_HELPER_ALT_WORD - self.SC_HELPER_WORD)
                    * mScanPlan[(0, self.ATTEND_PARITY_WORD)]
                )

        #
        # Cluster wait before tensor memory alloc
        #
        pipeline_init_wait(cluster_shape_mn=self.launch_cluster_mnk)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Scan: every CTA pair scores its items and fills the rows' lists, then attends.
        # ///////////////////////////////////////////////////////////////////////////////
        # W11 owns tensor memory (allocated here for the scan's accumulators, kept for K2; the
        # allocator is built knowing it, so its free() releases it).
        if warp_idx == self.mma_pv_warp_id:
            cute.arch.alloc_tmem(
                cute.arch.get_max_tmem_alloc_cols("sm_100"),
                storage.tmem_holding_buf,
                is_two_cta=self.use_2cta_instrs,
            )
        if cutlass.const_expr(self.attend_only and self.stream_k and not self.sk_kept):
            # Compute this cluster's stream-K share once on one warp before the CTA barrier (and
            # before the PDL dependency wait), instead of inlining _attn_range into every role.
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                if cutlass.const_expr(self.sk_share_regs):
                    zero = cutlass.Int32(0)
                    pre0, pre1, pre2, pre3, pre4 = zero, zero, zero, zero, zero
                    if rows.lens.shape[0] <= 32 * self.SK_TABLE_LANE_ROWS:
                        pre0, pre1, pre2, pre3, pre4 = self._attn_range(
                            rows.lens, bidx // 2, clusters_k, None, self._row_table(rows.lens)
                        )
                    else:
                        pre0, pre1, pre2, pre3, pre4 = self._attn_range(
                            rows.lens, bidx // 2, clusters_k
                        )
                    pre = (pre0, pre1, pre2, pre3, pre4)
                else:
                    pre = self._attn_range(rows.lens, bidx // 2, clusters_k)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
        cute.arch.barrier()
        if cutlass.const_expr(self.analytic_gate):
            # The gate warps' first gate row with a gate and its record (from earlier steps):
            # Sigma's TMA into this CTA's B (warp 0, on its own barrier), the record's words into
            # shared memory and, early, the row's queries. After the CTA barrier, so their
            # dependent loads hold up no other warp.
            if warp_idx < self.GATE_WARPS:
                g_row, g_rec = self._gate_first(
                    mCtxLens, mGateSlots, gate_rec_base, g_first, g_step, g_len, g_slot
                )
                if warp_idx == 0:
                    if g_row < gate.batch:
                        self._gate_tma(gate, g_rec)
                        self._stamp_phase(scan, self.GATE_STAMP)
                if cutlass.const_expr(self.analytic_gate_early):
                    # The prep's outputs are complete at the launch (see analytic_gate_early).
                    g_own = g_row
                    if cutlass.const_expr(self.gate_row_pairs):
                        g_own = g_row + gate.cta
                    g_pre_w, g_pre_un = self._gate_load_q(
                        mGateQ, mGateW, mGateUnit, g_own,
                        cutlass.Int32(g_own < mCtxLens.shape[0]), tidx, g_pre_q,
                    )  # fmt: skip
                # Only a pair with a gate row stages its record (one without publishes its rows'
                # dense gates and goes on to its RoPE share).
                if g_row < gate.batch:
                    g_mu, g_param = self._gate_load_first(
                        mGateMu, mGateHist, mGateNf, mGateCoef, g_rec, tidx
                    )
                    self._gate_store_first(gate, g_mu, g_param, tidx)
            if cutlass.const_expr(self.analytic_gate_early):
                g_pre = SimpleNamespace(q=g_pre_q, w=g_pre_w, un=g_pre_un)
        # ``code_warmup``: the warm-up pair starts its rehearsal at the dependency wait's return,
        # with no RoPE share (the others' stride skips it and the RoPE count leaves it out) and
        # no scan. (Before the wait it would share its SMs with the preceding kernel's CTAs and
        # delay that kernel's end, which every other CTA waits for.)
        warm_cta = cutlass.Int32(0)
        if cutlass.const_expr(self.code_warmup):
            warm_cta = self._warmup_cta(tile_sched_params)
            if cutlass.const_expr(self.pdl):
                if warm_cta != 0:
                    cute.arch.griddepcontrol_wait()
        rope_warp = warp_idx
        if cutlass.const_expr(self.role_layout):
            # The fifth warp group has no RoPE share: it goes the way of the two warps without
            # one.
            rope_warp = warp_idx - (warp_idx - self.mma_qk_warp_id) * cutlass.Int32(warp_idx >= 16)
        if cutlass.const_expr(self.fuse_rope):
            if rope_warp != self.mma_qk_warp_id and rope_warp != self.load_tma_k_warp_id:
                rope_ctas = cute.arch.grid_dim()[0]
                if cutlass.const_expr(self.code_warmup):
                    rope_ctas = rope_ctas - 2 * self._warmup_launch(tile_sched_params)
                rope = SimpleNamespace(
                    fq=rope_fq, qpe=rope_qpe, qpe_st=rope_qpe_st, qpe_sh=rope_qpe_sh,
                    lat=rope_lat, lat_st=rope_lat_st, cs=rope_cs, kvl=rope_kvl, q=q_base,
                    kv=mKV.iterator.toint(), tokens=mCtxLens.shape[0], tok0=cutlass.Int32(0),
                    base=bidx * (self.ROPE_WARPS * self.threads_per_warp),
                    stride=rope_ctas * (self.ROPE_WARPS * self.threads_per_warp),
                )  # fmt: skip
                if cutlass.const_expr(self.row_clusters):
                    # The cluster's row only (none past the rows).
                    csize = 2 * self.rc_pairs
                    row = bidx // csize
                    rope.tok0 = cutlass.min(row, rope.tokens)
                    rope.tokens = cutlass.Int32(row < rope.tokens)
                    rope.base = (bidx % csize) * (self.ROPE_WARPS * self.threads_per_warp)
                    rope.stride = cutlass.Int32(csize * self.ROPE_WARPS * self.threads_per_warp)
                if warm_cta == 0:
                    k = self._rope_thread(warp_idx, tidx)
                    g_vck = cutlass.Int32(0)
                    if cutlass.const_expr(self.analytic_gate_early):
                        if warp_idx < self.GATE_WARPS:
                            if cutlass.const_expr(self.sketch_gate):
                                self._sketch_gate_run(
                                    gate, scan, tmem.retrieve_ptr(Float16), g_first, g_step
                                )
                            else:
                                g_vck = self._gate_run(
                                    gate, scan, tmem.retrieve_ptr(cutlass.Float32), g_first, g_step,
                                    g_len, g_pre,
                                )  # fmt: skip
                    # Positions, cos / sin and blocks come from before the step's kernels.
                    prep = self._rope_prep(scan, rope, k)
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_wait()
                    if cutlass.const_expr(self.analytic_gate_verify):
                        if warp_idx < self.GATE_WARPS:
                            self._gate_verify(
                                mCtxLens, mGateQ, mGateW, mGateUnit, mGateVerify, g_first, g_step,
                                g_vck,
                            )  # fmt: skip
                    if cutlass.const_expr(self.any_gate and not self.analytic_gate_early):
                        # The gate warps' gates come before their RoPE share (the scan needs the
                        # gates, only the attention the RoPE).
                        if warp_idx < self.GATE_WARPS:
                            if cutlass.const_expr(self.sketch_gate):
                                self._sketch_gate_run(
                                    gate, scan, tmem.retrieve_ptr(Float16), g_first, g_step
                                )
                            else:
                                self._gate_run(
                                    gate, scan, tmem.retrieve_ptr(cutlass.Float32), g_first, g_step,
                                    g_len, g_pre,
                                )  # fmt: skip
                    self._rope_work(scan, rope, k, prep)
            elif cutlass.const_expr(self.pdl):
                if warm_cta == 0:
                    self._pdl_wait_unless_scan_loader(warp_idx)
        elif cutlass.const_expr(self.pdl):
            if warm_cta == 0:
                if cutlass.const_expr(self.attend_q_early):
                    if warp_idx == self.mma_qk_warp_id:
                        first_tile = self._attn_scheduler(
                            tile_sched_params, rows
                        ).initial_work_tile_info()
                        if first_tile.is_valid_tile:
                            self._issue_unit_q(
                                SimpleNamespace(
                                    blk_coord=first_tile.tile_idx,
                                    load_q_pipeline=load_q_pipeline,
                                    tile_trace=progress_base + 3000 * 8 * 4,
                                    tile_base=cutlass.Int32(0),
                                ),
                                SimpleNamespace(
                                    tiled_mma_qk=tiled_mma_qk,
                                    tma_atom_q_latent=tma_atom_q_latent,
                                    tma_atom_q_rope=tma_atom_q_rope,
                                    mQL=mQL,
                                    mQR=mQR,
                                    sQ=sQ,
                                    sQ_rope=sQ_rope,
                                ),
                                pipeline.make_pipeline_state(
                                    pipeline.PipelineUserType.Producer, self.load_q_stage
                                ),
                            )
                g_vck = cutlass.Int32(0)
                if cutlass.const_expr(self.analytic_gate_early):
                    if warp_idx < self.GATE_WARPS:
                        if cutlass.const_expr(self.sketch_gate):
                            self._sketch_gate_run(
                                gate, scan, tmem.retrieve_ptr(Float16), g_first, g_step
                            )
                        else:
                            g_vck = self._gate_run(
                                gate, scan, tmem.retrieve_ptr(cutlass.Float32), g_first, g_step,
                                g_len, g_pre,
                            )  # fmt: skip
                self._pdl_wait_unless_scan_loader(warp_idx)
                if cutlass.const_expr(self.analytic_gate_verify):
                    if warp_idx < self.GATE_WARPS:
                        self._gate_verify(
                            mCtxLens, mGateQ, mGateW, mGateUnit, mGateVerify, g_first, g_step,
                            g_vck,
                        )  # fmt: skip
            if cutlass.const_expr(self.attend_only and self.sc_helpers):
                # The other parity's helper count words (the previous launch's, complete now) are
                # zeroed for the next attend-only launch.
                if bidx == cute.arch.grid_dim()[0] - 1 and warp_idx == 0:
                    other = self.SC_HELPER_WORD + self.SC_HELPER_ALT_WORD - rows.sc_word
                    for r in cutlass.range(cute.arch.lane_idx(), mCtxLens.shape[0], 32):
                        zero = cutlass.Int32(0)
                        st_global_i32(self._state_addr(rows.states_base, r) + other * 4, zero)
                        st_global_i32(self._state_addr(rows.states_base, r) + (other + 1) * 4, zero)
            if cutlass.const_expr(self.trace_tiles and self.attend_only):
                # Attend-only launches: warp 0's dependency wait returned, progress[ATTEND_WAIT_ROW
                # + CTA // 8, CTA % 8].
                if warp_idx == 0 and tidx == 0 and bidx < 160:
                    st_global_i32(
                        progress_base + cutlass.Int64(self.ATTEND_WAIT_ROW * 8 + bidx) * 4,
                        globaltimer_lo(),
                    )
        if cutlass.const_expr(not self.attend_only):
            if warm_cta == 0:
                if cutlass.const_expr(self.role_layout):
                    # The scoring first: it runs at the launch's register count, and ptxas
                    # compiles code that several paths reach inside the smallest count among
                    # them, so no role that took fewer registers may fall through into it.
                    self._scan_score_role(scan, tmem, tidx, warp_idx)
                if warp_idx == self.scan_load_warp_id:
                    if cutlass.const_expr(self.role_layout):
                        self._take_regs(self.ROLE_SCAN_REGS)
                    self.scan_load(scan)
                    self._stamp_scan_end(scan, 0)
                    if cutlass.const_expr(self.stream_k):
                        # This cluster's stream-K share, worked out while the scan ends (a walk over
                        # all rows' lengths in global memory: ~3 us at the attention's start in
                        # every role otherwise); the cluster barrier publishes it to the CTA.
                        v3 = None
                        if cutlass.const_expr(self.v3_split):
                            v3 = (
                                scan.mScanPlan[(0, self.V3_PAIRS_WORD)],
                                scan.mScanPlan[(0, self.V3_SHARE_WORD)],
                            )
                        clusters_k = cute.arch.grid_dim()[0] // 2
                        if cutlass.const_expr(self.sk_kept):
                            # Once every row's list is counted: the rows' kept tiles.
                            self._kept_wait(rows)
                            self._stamp_scan_end(scan, 7)
                            table = self._kept_table(rows)
                            self._stamp_scan_end(scan, 8)
                            pre = self._attn_range(rows.lens, bidx // 2, clusters_k, v3, table)
                        elif cutlass.const_expr(self.sk_share_regs):
                            # Every row's plan in the table (one round trip) or, past its rows, the
                            # walks.
                            zero = cutlass.Int32(0)
                            pre0, pre1, pre2, pre3, pre4 = zero, zero, zero, zero, zero
                            if rows.lens.shape[0] <= 32 * self.SK_TABLE_LANE_ROWS:
                                pre0, pre1, pre2, pre3, pre4 = self._attn_range(
                                    rows.lens, bidx // 2, clusters_k, v3, self._row_table(rows.lens)
                                )
                            else:
                                pre0, pre1, pre2, pre3, pre4 = self._attn_range(
                                    rows.lens, bidx // 2, clusters_k, v3
                                )
                            pre = (pre0, pre1, pre2, pre3, pre4)
                        else:
                            pre = self._attn_range(rows.lens, bidx // 2, clusters_k, v3)
                        if cute.arch.lane_idx() == 0:
                            for i in cutlass.range_constexpr(5):
                                rows.sk_pre[8 + i] = pre[i]
                        cute.arch.sync_warp()
                        self._stamp_scan_end(scan, 6)
                    if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
                        # Off the attention's path: the loader then waits for the scan's end.
                        self._rope_wait(scan.states_base, self._rope_ctas(tile_sched_params))
                if cutlass.const_expr(self.scan_dual_loader):
                    if warp_idx == self.scan_helper_warp_id:
                        self.scan_load(scan, helper=True)
                if cutlass.const_expr(self.scan_dual_mma):
                    if warp_idx == self.scan_helper_mma_warp_id:
                        self.scan_mma(scan, tmem.retrieve_ptr(Float16), helper=True)
                first_q = None
                if cutlass.const_expr(self.early_q):
                    # What the first unit's Q loads take (:meth:`_issue_first_q`).
                    first_q = SimpleNamespace(
                        tile_sched_params=tile_sched_params,
                        storage=storage,
                        load_q_pipeline=load_q_pipeline,
                        progress_base=progress_base,
                        qk=SimpleNamespace(
                            tiled_mma_qk=tiled_mma_qk,
                            tma_atom_q_latent=tma_atom_q_latent,
                            tma_atom_q_rope=tma_atom_q_rope,
                            mQL=mQL,
                            mQR=mQR,
                            sQ=sQ,
                            sQ_rope=sQ_rope,
                        ),
                    )
                if warp_idx == self.scan_mma_warp_id:
                    if cutlass.const_expr(self.role_layout):
                        self._take_regs(self.ROLE_SCAN_REGS)
                    self.scan_mma(scan, tmem.retrieve_ptr(Float16))
                    self._stamp_scan_end(scan, 3)
                    if cutlass.const_expr(self.early_q and not self.role_layout):
                        self._issue_first_q(scan, rows, first_q)
                if cutlass.const_expr(self.role_layout):
                    # Warps 8 and 9 have no scan role here.
                    if cutlass.const_expr(self.early_q):
                        if warp_idx == self.mma_qk_warp_id:
                            self._issue_first_q(scan, rows, first_q)
                    if cutlass.const_expr(self.rope_kv_wait and not self.row_clusters):
                        # The K loader's KV rows are the rope warps' (without the role layout it
                        # waits for them as the scan's loader, above).
                        if warp_idx == self.load_tma_k_warp_id:
                            self._rope_wait(scan.states_base, self._rope_ctas(tile_sched_params))
                    if warp_idx == self.role_idle_warp_id:
                        self._take_regs(self.ROLE_SCAN_REGS)
                        if cutlass.const_expr(self.scan_queue):
                            self._queue_writer(scan)
                        if cutlass.const_expr(self.concurrent_stub):
                            self._queue_stub(
                                tile_sched_params,
                                rows,
                                cutlass.Int32(storage.smem_p.data_ptr().toint()),
                            )
                    if cutlass.const_expr(self.scan_queue_test):
                        # (The V warp is idle in the serial form's scan phase.)
                        if warp_idx == self.load_tma_v_warp_id:
                            self._queue_test_reader(scan)
                for w in cutlass.range_constexpr(len(self.scan_list_warp_ids)):
                    if warp_idx == self.scan_list_warp_ids[w]:
                        if cutlass.const_expr(self.role_layout):
                            self._take_regs(self.ROLE_SCAN_REGS)
                        self.scan_lists(scan, w)
                        self._stamp_scan_end(scan, 1 + w)
                if cutlass.const_expr(
                    self.any_gate
                    and not self.fuse_rope
                    and not (self.analytic_gate_early and self.pdl)
                ):
                    if warp_idx < self.GATE_WARPS:
                        if cutlass.const_expr(self.sketch_gate):
                            self._sketch_gate_run(
                                gate, scan, tmem.retrieve_ptr(Float16), g_first, g_step
                            )
                        else:
                            self._gate_run(
                                gate, scan, tmem.retrieve_ptr(cutlass.Float32), g_first, g_step,
                                g_len, g_pre,
                            )  # fmt: skip
                if cutlass.const_expr(not self.role_layout):
                    self._scan_score_role(scan, tmem, tidx, warp_idx)
                if cutlass.const_expr(self.trace_tiles):
                    if warp_idx == 0:
                        self._stamp_phase(scan, 2500)
        if cutlass.const_expr(self.scan_only):
            if cutlass.const_expr(self.sample_stride > 0 and not self.row_clusters):
                scoring = cutlass.Int32(0)
                for g in cutlass.range_constexpr(self.scan_groups):
                    if warp_idx // 4 == self.scan_group_warps[g][0] // 4:
                        scoring = cutlass.Int32(1)
                if scoring != 0:
                    cute.arch.cluster_arrive_relaxed()
                else:
                    cute.arch.cluster_arrive()
            else:
                cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if warp_idx == self.mma_pv_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)
            if cutlass.const_expr(self.trace_timing):
                if tidx == 0 and bidx < 1600:
                    st_global_i32(
                        progress_base + cutlass.Int64(800 * 8 + bidx) * 4, globaltimer_lo()
                    )
            return
        # Both CTAs' scans are drained (the pair MMA reads both CTAs' rings, and the CTAs arrive on
        # each other's barriers), so attention may reuse the scan's buffers once its barriers are
        # invalidated. With in-kernel gates the scoring warps arrive relaxed: their last
        # arrivals on the peer's barriers are fenced after their main items, and their list
        # entries are released by the list counts, so the arrival need not wait for those
        # global stores.
        early_k = self.early_k_loader
        if cutlass.const_expr(self.attend_only or self.concurrent):
            # No scan barriers to drain: the dependents may launch at once.
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.attend_only and self.stream_k and self.sk_kept):
            # After the dependency wait every row's kept count in states[row, 0] is final: build
            # this cluster's exact kept-tile share once on one warp without any _kept_wait.
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                table = self._kept_table(rows)
                pre = self._attn_range(rows.lens, bidx // 2, clusters_k, None, table)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
            cute.arch.barrier()
        scoring = cutlass.Int32(0)
        for g in cutlass.range_constexpr(self.scan_groups):
            if warp_idx // 4 == self.scan_group_warps[g][0] // 4:
                scoring = cutlass.Int32(1)
        if cutlass.const_expr(self.any_gate and (self.seam_qk or self.seam_early)):
            # A warp that goes on to its attention without waiting for the scan's other roles
            # issues a unit's Q into the gate's buffers: not before the gate warps freed them,
            # and before its arrival below lets the gate's barriers be invalidated.
            g_free = (
                cute.recast_ptr(storage.smem_p.data_ptr(), dtype=cutlass.Int64)
                + self._scan_ctrl_layout()[5]
            )
            # (A rehearsal CTA runs no gate: its buffers are never taken.)
            if cutlass.const_expr(self.seam_qk):
                if warp_idx == self.mma_qk_warp_id and warm_cta == 0:
                    self._gate_release(g_free)
            if cutlass.const_expr(self.seam_early):
                if warp_idx == self.load_tma_k_warp_id and warm_cta == 0:
                    self._gate_release(g_free)
        if cutlass.const_expr(not self.attend_only and not self.concurrent):
            if cutlass.const_expr(
                self.sample_stride > 0 and not self.row_clusters and not self.attend_only
            ):
                if scoring != 0:
                    cute.arch.cluster_arrive_relaxed()
                else:
                    cute.arch.cluster_arrive()
            else:
                cute.arch.cluster_arrive()
            # The scan-done barrier's warps: the CTA's scoring warps, the K loader and, with
            # ``seam_qk``, the QK warp. (``seam_early``: the QK warp does not wait here, and the K
            # loader waits before its second tile, ``scan_done_threads``.)
            nthr_scan_done = (
                self.scan_groups * 4 + (2 if self.seam_qk and not self.seam_early else 1)
            ) * self.threads_per_warp
            if cutlass.const_expr(early_k):
                # The K loader starts as soon as this CTA's scoring warps are past their list passes
                # (the last users of its K ring): it touches only its own buffers, and its row's
                # lists are complete once the row's counts say so.
                if scoring != 0:
                    cute.arch.barrier_arrive(
                        barrier_id=self.scan_done_barrier_id, number_of_threads=nthr_scan_done
                    )
            k_early = cutlass.Int32(0)
            if cutlass.const_expr(early_k):
                if warp_idx == self.load_tma_k_warp_id:
                    k_early = cutlass.Int32(1)
            if cutlass.const_expr(self.seam_qk):
                # (The QK warp leaves the scan phase with the K loader.)
                if warp_idx == self.mma_qk_warp_id:
                    k_early = cutlass.Int32(1)
            if k_early != 0:
                if cutlass.const_expr(not self.seam_early):
                    cute.arch.barrier(
                        barrier_id=self.scan_done_barrier_id, number_of_threads=nthr_scan_done
                    )
                if cutlass.const_expr(self.trace_tiles):
                    self._stamp_phase(scan, 2560)
            else:
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_tiles):
                    if warp_idx == 0:
                        self._stamp_phase(scan, 2420)
                inval_warp = self.scan_load_warp_id
                if cutlass.const_expr(early_k):
                    inval_warp = self.mma_qk_warp_id
                if cutlass.const_expr(self.seam_qk):
                    inval_warp = self.mma_pv_warp_id
                if warp_idx == inval_warp:
                    for k in cutlass.range_constexpr((scan_bar_word + 31) // 32):
                        if cute.arch.lane_idx() + 32 * k < scan_bar_word:
                            mbarrier_inval(
                                cutlass.Int32(
                                    (scan_bar_base + cute.arch.lane_idx() + 32 * k).toint()
                                )
                            )
                    if cutlass.const_expr(self.any_gate):
                        if cute.arch.lane_idx() < self.GATE_BARS:
                            g_bar = cutlass.Int32(storage.smem_p.data_ptr().toint())
                            mbarrier_inval(
                                g_bar + 8 * (self._scan_ctrl_layout()[5] + cute.arch.lane_idx())
                            )
                if cutlass.const_expr(early_k):
                    cute.arch.barrier(
                        barrier_id=self.attn_start_barrier_id,
                        number_of_threads=self.threads_per_cta
                        - self.threads_per_warp * (2 if self.seam_qk else 1),
                    )
                else:
                    cute.arch.barrier()
                # The split-KV reduction kernel may launch now (it waits for this grid's end).
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.trace_timing):
            # Every CTA's end of the scan phase: progress[800 + CTA // 8, CTA % 8].
            if tidx == 0 and bidx < 1600:
                st_global_i32(progress_base + cutlass.Int64(800 * 8 + bidx) * 4, globaltimer_lo())

        # ///////////////////////////////////////////////////////////////////////////////
        #  Load warps, including page table and data tensors
        # ///////////////////////////////////////////////////////////////////////////////
        # Note: warp 11 (formerly empty filler) is now mma_pv_warp_id - handled below.

        if warp_idx == self.load_tma_k_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            load_k_producer_state = self._k_ring_state(pipeline.PipelineUserType.Producer)
            if cutlass.const_expr(self.q_by_k_loader):
                load_q_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.load_q_stage
                )
            tile_sched = self._attn_scheduler(tile_sched_params, rows)
            work_tile = tile_sched.initial_work_tile_info()
            dry = None
            if cutlass.const_expr(self.code_warmup):
                work_tile, dry = self._warmup_tile(tile_sched_params, work_tile)
            # One unit ahead: the next unit's row, whose queries are prefetched into L2 a few
            # tiles before this unit ends (their TMA then waits on L2, not HBM).
            if cutlass.const_expr(self.stream_k):
                # A copy: building a stream-K scheduler walks all rows' lengths in global memory.
                next_sched = StreamKScheduler(
                    self,
                    rows.lens,
                    tile_sched.row,
                    tile_sched.off,
                    tile_sched.p,
                    tile_sched.rem,
                    states=tile_sched.states,
                )
            else:
                next_sched = self._attn_scheduler(tile_sched_params, rows)
            next_sched.advance_to_next_work()
            next_work = next_sched.get_current_work()
            unit = cutlass.Int32(0) if cutlass.const_expr(self.trace_timing) else 0
            tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
            q_params = None
            if cutlass.const_expr(self.q_by_k_loader):
                q_params = SimpleNamespace(
                    tiled_mma_qk=tiled_mma_qk,
                    tma_atom_q_latent=tma_atom_q_latent,
                    tma_atom_q_rope=tma_atom_q_rope,
                    mQL=mQL,
                    mQR=mQR,
                    sQ=sQ,
                    sQ_rope=sQ_rope,
                )
            # ``q_early``: the first unit's Q goes out before its row's lists are polled (its row
            # comes from the scheduler, and the queries are written: this warp's scan waited for
            # the RoPE), so it lands while the lists complete.
            # ``concurrent``: the unit's number, each CTA's ids before it and the queue's head.
            cq_unit = cutlass.Int32(0) if cutlass.const_expr(self.concurrent) else 0
            cq_own = cutlass.Int32(0) if cutlass.const_expr(self.concurrent) else 0
            cq_peer = cutlass.Int32(0) if cutlass.const_expr(self.concurrent) else 0
            cq_head = cutlass.Int32(0) if cutlass.const_expr(self.concurrent) else 0
            q_issued = cutlass.Int32(0)
            if cutlass.const_expr(self.q_early):
                if work_tile.is_valid_tile:
                    self._issue_unit_q(
                        SimpleNamespace(
                            blk_coord=work_tile.tile_idx,
                            load_q_pipeline=load_q_pipeline,
                            tile_trace=progress_base + 3000 * 8 * 4,
                            tile_base=tbase,
                        ),
                        q_params,
                        load_q_producer_state,
                    )
                    load_q_producer_state.advance()
                    q_issued = cutlass.Int32(1)
            # ``seam``: the first unit's tiles that are written before its row is complete
            # go out here; the unit's loop below polls the row and issues the others.
            primed = cutlass.Int32(0) if cutlass.const_expr(self.seam) else None
            if cutlass.const_expr(self.seam):
                if work_tile.is_valid_tile:
                    primed = self._seam_ready(rows, work_tile.tile_idx[2])
                if primed > 0:
                    load_k_producer_state = self.load_tma_qk(
                        SimpleNamespace(
                            blk_coord=work_tile.tile_idx,
                            load_k_pipeline=load_k_pipeline,
                            tile_trace=progress_base + 3000 * 8 * 4,
                            tile_base=tbase,
                        ),
                        SimpleNamespace(
                            kv_base=kv_base,
                            sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                            sKR_addr=cutlass.Int32(storage.smem_kc_rope.data_ptr().toint()),
                            sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                            rope_empty=(
                                kv_rope_pipeline.sync_object_empty.get_barrier(0)
                                if cutlass.const_expr(self.kv_rope_ring)
                                else None
                            ),
                            scan_lists=scan.lists_base,
                            scan_states=scan.states_base,
                            scan_cta=scan.cta,
                            scan_progress=scan.progress,
                            scan_bidx=scan.bidx,
                            unit=unit,
                            next_row=cutlass.Int32(-1),
                            q_base=q_base,
                            dry=dry,
                            unit_word=cutlass.Int32(storage.sk_share.data_ptr().toint())
                            + 4 * self._desc_word0(),
                            sk_unit=None,
                            seam_scan=scan,
                        ),
                        cutlass.Int32(0),
                        primed,
                        load_k_producer_state,
                        primed=primed,
                    )
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                next_row = cutlass.Int32(-1)
                if next_work.is_valid_tile:
                    next_row = next_work.tile_idx[2]
                self._stamp_unit(progress_base, unit, 8)
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    _,
                    _,
                ) = self._loader_k_tile_count(
                    rows, split_kv, cache_seqs, blk_coord, tile_sched, dry=dry
                )
                if cutlass.const_expr(self.seam):
                    # (The first unit goes on behind its primed tiles.)
                    k_index = k_index + primed
                    k_tile_count = k_tile_count - primed
                self._stamp_unit(progress_base, unit, 6)
                self._stamp_unit(progress_base, unit, 9, k_index)
                if k_tile_count > 0:
                    # Construct fixed common/tma_qk/tma_pv params for load_tma
                    tma_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        q_begin=q_begin,
                        load_q_pipeline=load_q_pipeline,
                        load_k_pipeline=load_k_pipeline,
                        load_v_pipeline=load_v_pipeline,
                        mPT=mPT,
                        tile_trace=progress_base + 3000 * 8 * 4,
                        tile_base=tbase,
                    )
                    tma_qk_params = SimpleNamespace(
                        kv_base=kv_base,
                        sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        sKR_addr=cutlass.Int32(storage.smem_kc_rope.data_ptr().toint()),
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                        rope_empty=(
                            kv_rope_pipeline.sync_object_empty.get_barrier(0)
                            if cutlass.const_expr(self.kv_rope_ring)
                            else None
                        ),
                        scan_lists=rows.lists_base,
                        scan_states=rows.states_base,
                        scan_cta=bidx % 2,
                        scan_progress=progress_base,
                        scan_bidx=bidx,
                        unit=unit,
                        next_row=next_row,
                        q_base=q_base,
                        dry=dry,
                        unit_word=(
                            cutlass.Int32(storage.sk_share.data_ptr().toint())
                            + 4 * self._desc_word0()
                            if cutlass.const_expr(self.unit_shared or self.tile_desc)
                            else None
                        ),
                        sk_unit=(
                            self._sk_unit_plan(tile_sched)
                            if cutlass.const_expr(self.tile_desc and self.stream_k)
                            else None
                        ),
                        queue=(
                            cutlass.Int32(storage.smem_p.data_ptr().toint())
                            if cutlass.const_expr(self.concurrent)
                            else None
                        ),
                    )
                    if cutlass.const_expr(self.q_by_k_loader):
                        if q_issued == 0:
                            self._issue_unit_q(tma_common_params, q_params, load_q_producer_state)
                            load_q_producer_state.advance()
                    if cutlass.const_expr(self.concurrent):
                        load_k_producer_state, cq_own, cq_peer, cq_head = self.load_tma_qk_conc(
                            tma_common_params,
                            tma_qk_params,
                            load_k_producer_state,
                            cq_unit,
                            cq_own,
                            cq_peer,
                            cq_head,
                        )
                        cq_unit = cq_unit + 1
                    elif cutlass.const_expr(self.half_tile == 32):
                        load_k_producer_state = self.load_tma_qk_32(
                            tma_common_params,
                            tma_qk_params,
                            k_index,
                            k_tile_count,
                            load_k_producer_state,
                        )
                    else:
                        load_k_producer_state = self.load_tma_qk(
                            tma_common_params,
                            tma_qk_params,
                            k_index,
                            k_tile_count,
                            load_k_producer_state,
                        )
                q_issued = cutlass.Int32(0)
                if cutlass.const_expr(self.trace_timing):
                    unit = unit + 1
                if cutlass.const_expr(self.trace_tiles):
                    tbase = tbase + k_tile_count
                    if cutlass.const_expr(self.seam):
                        tbase = tbase + primed
                if cutlass.const_expr(self.seam):
                    primed = cutlass.Int32(0)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                next_sched.advance_to_next_work()
                next_work = next_sched.get_current_work()

            if cutlass.const_expr(self.seam_early):
                if load_k_producer_state.count < 2:
                    # (Fewer than two tiles: the wait for the scoring warps was not taken.)
                    cute.arch.barrier(
                        barrier_id=self.scan_done_barrier_id,
                        number_of_threads=self.scan_done_threads,
                    )
            if cutlass.const_expr(self.q_by_k_loader):
                load_q_pipeline.producer_tail(load_q_producer_state)
            load_k_pipeline.producer_tail(load_k_producer_state)

        if warp_idx == self.load_tma_v_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            load_v_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_v_stage
            )
            k_full_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_k_stage
            )
            v_full_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_v_stage
            )
            tile_sched = self._attn_scheduler(tile_sched_params, rows)
            work_tile = tile_sched.initial_work_tile_info()
            dry = None
            if cutlass.const_expr(self.code_warmup):
                work_tile, dry = self._warmup_tile(tile_sched_params, work_tile)
            tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
            if cutlass.const_expr(self.v_gather):
                load_v_producer_state = self.gather_v(
                    SimpleNamespace(
                        load_v_pipeline=load_v_pipeline,
                        kv_base=kv_base,
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                        lists_base=rows.lists_base,
                        states_base=rows.states_base,
                        tile_trace=progress_base + 3000 * 8 * 4,
                    ),
                    rows,
                    split_kv,
                    cache_seqs,
                    tile_sched,
                    work_tile,
                    load_v_producer_state,
                )
            elif cutlass.const_expr(self.kv_inplace):
                load_v_producer_state = self._gather_peer_v_any(
                    SimpleNamespace(
                        load_v_pipeline=load_v_pipeline,
                        kv_base=kv_base,
                        sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        sKR_addr=cutlass.Int32(storage.smem_kc_rope.data_ptr().toint()),
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                        lists_base=rows.lists_base,
                        states_base=rows.states_base,
                        tile_trace=progress_base + 3000 * 8 * 4,
                        rope_ctas=(
                            self._rope_ctas(tile_sched_params)
                            if cutlass.const_expr(self.code_warmup)
                            else None
                        ),
                        queue=(
                            cutlass.Int32(storage.smem_p.data_ptr().toint())
                            if cutlass.const_expr(self.concurrent)
                            else None
                        ),
                        progress=progress_base,
                        scan=scan if cutlass.const_expr(self.seam) else None,
                    ),
                    rows,
                    split_kv,
                    cache_seqs,
                    tile_sched,
                    work_tile,
                    load_v_producer_state,
                    dry=dry,
                )
            elif cutlass.const_expr(self.split_k_loader):
                load_v_producer_state = self.load_k_upper_and_v(
                    SimpleNamespace(
                        load_k_pipeline=load_k_pipeline,
                        load_v_pipeline=load_v_pipeline,
                        kv_base=kv_base,
                        sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        sKR_addr=cutlass.Int32(storage.smem_kc_rope.data_ptr().toint()),
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                        lists_base=rows.lists_base,
                        states_base=rows.states_base,
                        cta=bidx % 2,
                    ),
                    rows,
                    split_kv,
                    cache_seqs,
                    tile_sched,
                    work_tile,
                    load_v_producer_state,
                    k_full_state,
                    v_full_state,
                )
            else:
                while work_tile.is_valid_tile:
                    blk_coord = work_tile.tile_idx
                    (
                        k_index,
                        k_tile_count,
                        local_split_kv,
                        _,
                        _,
                        _,
                    ) = self._row_k_tile_count(
                        rows,
                        split_kv,
                        cache_seqs,
                        blk_coord,
                        tile_sched,
                        self.ATTN_SLOW_POLL_NS,
                        dry=dry,
                    )
                    if k_tile_count > 0:
                        # Construct fixed common/tma_qk/tma_pv params for load_tma
                        tma_common_params = SimpleNamespace(
                            blk_coord=blk_coord,
                            local_split_kv=local_split_kv,
                            load_k_pipeline=load_k_pipeline,
                            load_v_pipeline=load_v_pipeline,
                            tile_trace=progress_base + 3000 * 8 * 4,
                            tile_base=tbase,
                        )
                        tma_pv_params = SimpleNamespace(
                            sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                            sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                        )
                        load_v_producer_state, k_full_state, v_full_state = self.load_tma_v(
                            tma_common_params,
                            tma_pv_params,
                            k_tile_count,
                            load_v_producer_state,
                            k_full_state,
                            v_full_state,
                        )
                    if cutlass.const_expr(self.trace_tiles):
                        tbase = tbase + k_tile_count
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
            load_v_pipeline.producer_tail(load_v_producer_state)

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA-QK warp (W8): issues all mma_qk, produces S via mma_s pipeline.
        #  Does NOT allocate or free TMEM (W11 owns TMEM lifetime).
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_qk_warp_id:
            cute.arch.setmaxregister_decrease(self.qk_warp_reg_num)
            # TMEM allocation done by W11; W8 just waits and retrieves the ptr.
            if cutlass.const_expr(not self.seam_qk):
                tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            # This warp loads each unit's Q unless q_by_k_loader (see _issue_unit_q).
            load_q_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_q_stage
            )
            load_q_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_q_stage
            )
            load_k_consumer_state = self._k_ring_state(pipeline.PipelineUserType.Consumer)
            mma_s_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.mma_s_stage
            )
            tile_sched = self._attn_scheduler(tile_sched_params, rows)
            work_tile = tile_sched.initial_work_tile_info()
            dry = None
            if cutlass.const_expr(self.code_warmup):
                work_tile, dry = self._warmup_tile(tile_sched_params, work_tile)
            unit = cutlass.Int32(0) if cutlass.const_expr(self.trace_timing) else 0
            tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
            # ``q_early``: the K loader issued the first unit's Q before polling its row.
            q_issued = cutlass.Int32(0)
            if cutlass.const_expr(self.q_early):
                if work_tile.is_valid_tile:
                    q_issued = cutlass.Int32(1)
            q_params = SimpleNamespace(
                tiled_mma_qk=tiled_mma_qk,
                tma_atom_q_latent=tma_atom_q_latent,
                tma_atom_q_rope=tma_atom_q_rope,
                mQL=mQL,
                mQR=mQR,
                sQ=sQ,
                sQ_rope=sQ_rope,
            )
            # The first unit's Q went out after the scan MMAs (``early_q``) or before the PDL wait
            # (``attend_q_early``).
            q_done = cutlass.Int32(0)
            if cutlass.const_expr(self.early_q or self.attend_q_early):
                if work_tile.is_valid_tile:
                    q_done = cutlass.Int32(1)
                    load_q_producer_state.advance()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                if cutlass.const_expr(self.q_first):
                    # The unit's Q needs only its row: it goes out before the row's poll.
                    if q_done == 0:
                        if cutlass.const_expr(self.attend_early):
                            # The queries are the RoPE kernel's (the dependency).
                            cute.arch.griddepcontrol_wait()
                        self._issue_unit_q(
                            SimpleNamespace(
                                blk_coord=blk_coord,
                                load_q_pipeline=load_q_pipeline,
                                tile_trace=progress_base + 3000 * 8 * 4,
                                tile_base=tbase,
                            ),
                            q_params,
                            load_q_producer_state,
                        )
                        load_q_producer_state.advance()
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    _,
                    _,
                    _,
                ) = self._row_k_tile_count(
                    rows, split_kv, cache_seqs, blk_coord, tile_sched, dry=dry
                )
                self._stamp_unit(progress_base, unit, 4, k_tile_count)
                self._stamp_unit(progress_base, unit, 5, blk_coord[2])
                self._stamp_unit(progress_base, unit, 0)
                if cutlass.const_expr(self.q_early):
                    if k_tile_count == 0 and q_issued != 0 and is_leader_cta:
                        # A unit without tiles: its early Q stage is consumed unused.
                        load_q_pipeline.consumer_wait(load_q_consumer_state)
                        load_q_pipeline.consumer_release(load_q_consumer_state)
                        load_q_consumer_state.advance()
                if k_tile_count > 0:
                    mma_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        load_q_pipeline=load_q_pipeline,
                        load_k_pipeline=load_k_pipeline,
                        load_v_pipeline=load_v_pipeline,
                        kv_rope_pipeline=kv_rope_pipeline,
                        load_k_peer=load_k_peer,
                        tmem_ptr=tmem_ptr,
                        is_leader_cta=is_leader_cta,
                        tile_trace=progress_base + 3000 * 8 * 4,
                        tile_base=tbase,
                        L=self.latent_dim,
                    )
                    mma_qk_params = SimpleNamespace(
                        mma_s_pipeline=mma_s_pipeline,
                        sQ=sQ,
                        sQ_rope=sQ_rope,
                        sKC=sKC,
                        sKC_rope=sKC_rope,
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                    )
                    if cutlass.const_expr(not self.q_by_k_loader and not self.q_first):
                        if q_done == 0:
                            if cutlass.const_expr(self.attend_early):
                                # The queries are the RoPE kernel's (the dependency); the row's
                                # count came before the wait.
                                cute.arch.griddepcontrol_wait()
                            self._issue_unit_q(mma_common_params, q_params, load_q_producer_state)
                            load_q_producer_state.advance()
                    (
                        tiled_mma_qk,
                        load_q_consumer_state,
                        load_k_consumer_state,
                        mma_s_producer_state,
                    ) = self.mma(
                        mma_common_params,
                        mma_qk_params,
                        k_tile_count,
                        tiled_mma_qk,
                        load_q_consumer_state,
                        load_k_consumer_state,
                        mma_s_producer_state,
                    )
                else:
                    if cutlass.const_expr(self.q_first):
                        # A unit without tiles: its Q stage is freed unused.
                        if is_leader_cta:
                            load_q_pipeline.consumer_wait(load_q_consumer_state)
                            load_q_pipeline.consumer_release(load_q_consumer_state)
                            load_q_consumer_state.advance()
                    elif cutlass.const_expr(self.attend_q_early):
                        if q_done != 0 and is_leader_cta:
                            load_q_pipeline.consumer_wait(load_q_consumer_state)
                            load_q_pipeline.consumer_release(load_q_consumer_state)
                            load_q_consumer_state.advance()
                self._stamp_unit(progress_base, unit, 1)
                q_done = cutlass.Int32(0)
                q_issued = cutlass.Int32(0)
                if cutlass.const_expr(self.trace_timing):
                    unit = unit + 1
                if cutlass.const_expr(self.trace_tiles):
                    tbase = self._tbase_next(tbase, k_tile_count, load_k_consumer_state)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            mma_s_pipeline.producer_tail(mma_s_producer_state)
            if cutlass.const_expr(not self.q_by_k_loader):
                load_q_pipeline.producer_tail(load_q_producer_state)
            # TMEM relinquish/free done by W11 (mma_pv warp, allocator).

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA-PV warp (W11): owns TMEM lifetime. Issues all mma_pv.
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_pv_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            # W11 (mma_pv) owns TMEM lifetime: allocated before the scan, freed after the loop.
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            load_v_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_v_stage
            )
            p_mma_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.p_mma_stage
            )
            mma_o_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.mma_o_stage
            )
            tile_sched = self._attn_scheduler(tile_sched_params, rows)
            work_tile = tile_sched.initial_work_tile_info()
            dry = None
            if cutlass.const_expr(self.code_warmup):
                work_tile, dry = self._warmup_tile(tile_sched_params, work_tile)
            tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                if cutlass.const_expr(self.trace_tiles):
                    # (Tile events 26 / 25 of a unit's first tile: the PV warp at the unit's
                    # start / with its tile count.)
                    self._tile_stamp(
                        SimpleNamespace(tile_trace=progress_base + 3000 * 8 * 4, tile_base=tbase),
                        0,
                        26,
                    )
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    _,
                    _,
                    _,
                ) = self._row_k_tile_count(
                    rows,
                    split_kv,
                    cache_seqs,
                    blk_coord,
                    tile_sched,
                    self.ATTN_SLOW_POLL_NS,
                    dry=dry,
                )
                if cutlass.const_expr(self.trace_tiles):
                    self._tile_stamp(
                        SimpleNamespace(tile_trace=progress_base + 3000 * 8 * 4, tile_base=tbase),
                        0,
                        25,
                    )
                if k_tile_count > 0:
                    mma_pv_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        load_v_pipeline=load_v_pipeline,
                        load_k_pipeline=load_k_pipeline,
                        load_v_peer=load_v_peer,
                        tmem_ptr=tmem_ptr,
                        is_leader_cta=is_leader_cta,
                        tile_trace=progress_base + 3000 * 8 * 4,
                        tile_base=tbase,
                        L=self.latent_dim,
                    )
                    mma_pv_only_params = SimpleNamespace(
                        p_mma_pipeline=p_mma_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        sP=sP,
                        sVC=sVC,
                        sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        sKR_addr=cutlass.Int32(storage.smem_kc_rope.data_ptr().toint()),
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                    )
                    (
                        tiled_mma_pv,
                        load_v_consumer_state,
                        p_mma_consumer_state,
                        mma_o_producer_state,
                    ) = self.mma_pv_warp_body(
                        mma_pv_common_params,
                        mma_pv_only_params,
                        k_tile_count,
                        tiled_mma_pv,
                        load_v_consumer_state,
                        p_mma_consumer_state,
                        mma_o_producer_state,
                    )
                if cutlass.const_expr(self.trace_tiles):
                    tbase = self._tbase_next(tbase, k_tile_count, load_v_consumer_state)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            mma_o_pipeline.producer_tail(mma_o_producer_state)
            if cutlass.const_expr(self.trace_timing):
                # progress[1000 + CTA // 8, CTA % 8] (rows past the first pair's row stamps).
                if cute.arch.lane_idx() == 0 and bidx < 1600:
                    st_global_i32(
                        progress_base + cutlass.Int64(1200 * 8 + bidx) * 4, globaltimer_lo()
                    )
            # W11 is the allocator; safe to free now that all mma_pv has retired.
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            if cutlass.const_expr(self.trace_tiles):
                if cute.arch.lane_idx() == 0 and bidx < 160:
                    st_global_i32(
                        progress_base + cutlass.Int64(2540 * 8 + bidx) * 4, globaltimer_lo()
                    )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Compute warps: group g0 (warps 0-3, even k-tiles) and g1 (warps 12-15, odd
        #  k-tiles). Both groups run one copy of the code with the group as a runtime
        #  value, so their instructions share the instruction cache. Cross-group merges
        #  happen inside softmax() via the softmax order barriers.
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.role_layout and not self.concurrent):
            # The scoring warps keep the launch's register count: with one softmax group they
            # only pass the tensor memory pointer's barrier (``concurrent``: not theirs).
            if (
                warp_idx >= self.second_compute_warp_ids[0]
                and warp_idx <= self.second_compute_warp_ids[-1]
            ):
                tmem.wait_for_alloc()
        # (The second group's first warp, or none with the role layout.)
        second_first = self.ROLE_WARPS if self.role_layout else self.second_compute_warp_ids[0]
        if (warp_idx >= self.compute_warp_ids[0] and warp_idx <= self.compute_warp_ids[-1]) or (
            warp_idx >= second_first and warp_idx <= self.second_compute_warp_ids[-1]
        ):
            is_second_compute_warp = warp_idx >= self.second_compute_warp_ids[0]
            self._take_regs(self.softmax_reg_num)
            mma_s_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_s_stage
            )
            p_mma_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.p_mma_stage
            )
            p_cor_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.p_cor_stage
            )
            mma_o_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_o_stage
            )
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            tile_sched = self._attn_scheduler(tile_sched_params, rows)
            work_tile = tile_sched.initial_work_tile_info()
            dry = None
            if cutlass.const_expr(self.code_warmup):
                work_tile, dry = self._warmup_tile(tile_sched_params, work_tile)
            if cutlass.const_expr(not self.one_softmax):
                if is_second_compute_warp:
                    # g1 starts one pipeline stage ahead of g0. Each nonempty compute() call
                    # initializes g1's peer metadata and pre-arrives softmax_order_bar_0 for
                    # that logical work item, which lets g0's first wait complete without a
                    # first-tile special case.
                    mma_s_consumer_state.advance()
                    p_mma_producer_state.advance()
                    p_cor_producer_state.advance()
            tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
            while self._softmax_unit(work_tile, warp_idx):
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    q_len,
                    _,
                ) = self._row_k_tile_count(
                    rows,
                    split_kv,
                    cache_seqs,
                    blk_coord,
                    tile_sched,
                    self.ATTN_SLOW_POLL_NS,
                    dry=dry,
                )
                if k_tile_count > 0:
                    keys = self._softmax_keys(rows, blk_coord[2], k_index, k_tile_count)
                    total = self._row_total(rows, blk_coord[2])
                    if cutlass.const_expr(self.trace_tiles):
                        # (Tile event 27 of a unit's first tile: the first softmax group's lead
                        # warp with the unit's tile count and keys.)
                        if total >= 0:
                            self._tile_stamp(
                                SimpleNamespace(
                                    tile_trace=progress_base + 3000 * 8 * 4, tile_base=tbase
                                ),
                                0,
                                27,
                                tidx == 0,
                            )
                    if cutlass.const_expr(self.code_warmup):
                        if dry != 0:
                            # Full tiles (the real units' softmax path) of zero-filled keys.
                            keys = cutlass.Int32(self.WARMUP_TILES * self.mma_qk_tiler[1])
                            total = keys
                    compute_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        split_kv=split_kv,
                        local_split_kv=local_split_kv,
                        smem_exchange=softmax_smem_exchange,
                        mAccO=None if cutlass.const_expr(self.stream_k) else mAccO,
                        mO=mO,
                        K=keys,
                        kv_bounds=kv_bounds,
                        q_begin=q_begin,
                        q_len=q_len,
                        L=self.latent_dim,
                        tmem_ptr=tmem_ptr,
                        tidx=tidx,
                        tile_trace=progress_base + 3000 * 8 * 4,
                        tile_base=tbase,
                        p_cor_pipeline=p_cor_pipeline,
                        scan_total=total,
                        list_base=self._list_addr(rows.lists_base, blk_coord[2] * self.attn_mult),
                    )
                    compute_softmax_params = SimpleNamespace(
                        tiled_mma_qk=tiled_mma_qk,
                        sP=sP,
                        mma_s_pipeline=mma_s_pipeline,
                        p_mma_pipeline=p_mma_pipeline,
                        softmax_scale_log2=softmax_scale_log2,
                    )
                    if cutlass.const_expr(self.one_softmax):
                        mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state = (
                            self._compute_one(
                                compute_common_params,
                                compute_softmax_params,
                                k_index,
                                k_tile_count,
                                mma_s_consumer_state,
                                p_mma_producer_state,
                                p_cor_producer_state,
                            )
                        )
                    else:
                        mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state = (
                            self.compute(
                                compute_common_params,
                                compute_softmax_params,
                                k_index=k_index,
                                k_tile_count=k_tile_count,
                                mma_s_consumer_state=mma_s_consumer_state,
                                p_mma_producer_state=p_mma_producer_state,
                                p_cor_producer_state=p_cor_producer_state,
                                is_second_compute_warp=is_second_compute_warp,
                            )
                        )
                if cutlass.const_expr(self.trace_tiles):
                    tbase = self._tbase_next(tbase, k_tile_count, mma_s_consumer_state)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # Neither compute group calls p_cor_pipeline.producer_tail().
            if cutlass.const_expr(self.sc_helpers):
                # A CTA without an attention unit: its compute warps combine the splits too.
                local = warp_idx + len(self.correction_warp_ids)
                if warp_idx >= self.second_compute_warp_ids[0]:
                    local = (
                        warp_idx
                        - self.second_compute_warp_ids[0]
                        + len(self.correction_warp_ids)
                        + len(self.compute_warp_ids)
                    )
                self._sc_helpers_role(
                    tile_sched_params, rows, mAccO, mAccLSE, mO, split_kv, local, progress_base
                )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction warp
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx <= self.correction_warp_ids[-1]:
            self._take_regs(self.correction_reg_num)
            p_cor_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.p_cor_stage
            )
            mma_o_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_o_stage
            )
            # sync with mma warp before retrieving tmem ptr
            tmem.wait_for_alloc()

            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            sk_share = None
            if cutlass.const_expr(self.stream_k):
                sk_share = storage.sk_share.get_tensor(cute.make_layout(16))
            combine = None
            if cutlass.const_expr(self.cluster_combine):
                combine = SimpleNamespace(
                    lse_bar=storage.combine_lse_mbar_ptr,
                    o_bar=storage.combine_o_mbar_ptr,
                    rcv=cute.recast_ptr(storage.smem_kc_latent.data_ptr(), dtype=cutlass.BFloat16),
                    # One unit per CTA (row clusters): its Q and K ring are free in the combine.
                    stage_q=cutlass.Int32(storage.smem_q_latent.data_ptr().toint()),
                    stage_q_slots=self.cc_stage_q_slots,
                    all_owners=self.cc_owners > self.cluster_pairs,
                    stage_ring=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint())
                    + self.cc_stage_ring_off,
                )
            tile_sched = self._attn_scheduler(tile_sched_params, rows, sk_share)
            work_tile = tile_sched.initial_work_tile_info()
            dry = None
            if cutlass.const_expr(self.code_warmup):
                work_tile, dry = self._warmup_tile(tile_sched_params, work_tile)
            unit = cutlass.Int32(0) if cutlass.const_expr(self.trace_timing) else 0
            tbase = cutlass.Int32(0) if cutlass.const_expr(self.trace_tiles) else 0
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    q_len,
                    valid_q_rows,
                ) = self._row_k_tile_count(
                    rows,
                    split_kv,
                    cache_seqs,
                    blk_coord,
                    tile_sched,
                    self.ATTN_SLOW_POLL_NS,
                    dry=dry,
                )
                sk_state = SimpleNamespace(
                    sk_row=blk_coord[2], sk_off=k_index, sk_p=k_index, sk_rem=k_index
                )
                if cutlass.const_expr(self.stream_k):
                    sk_state = SimpleNamespace(
                        sk_row=tile_sched.row,
                        sk_off=tile_sched.off,
                        sk_p=tile_sched.p,
                        sk_rem=tile_sched.rem,
                    )
                if k_tile_count > 0:
                    if cutlass.const_expr(self.stream_k and self.tile_desc):
                        self._sk_arrive_desc(
                            rows.states_base,
                            blk_coord[2],
                            sk_share,
                            tidx,
                            p_cor_consumer_state.count,
                        )
                    elif cutlass.const_expr(self.stream_k):
                        self._sk_arrive(rows.states_base, tile_sched, sk_share, tidx)
                    keys = self._row_keys(rows, blk_coord[2])
                    if cutlass.const_expr(self.code_warmup):
                        if dry != 0:
                            keys = cutlass.Int32(self.WARMUP_TILES * self.mma_qk_tiler[1])
                    compute_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        split_kv=split_kv,
                        local_split_kv=local_split_kv,
                        k_index=k_index,
                        **vars(sk_state),
                        sk_share=sk_share,
                        states_base=rows.states_base,
                        unit=unit,
                        progress=progress_base,
                        smem_exchange=epilogue_smem_exchange,
                        mAccO=mAccO,
                        mO=mO,
                        K=keys,
                        dry=dry,
                        kv_bounds=kv_bounds,
                        q_begin=q_begin,
                        q_len=q_len,
                        L=self.latent_dim,
                        H=valid_q_rows,
                        tmem_ptr=tmem_ptr,
                        tidx=tidx,
                        tile_trace=progress_base + 3000 * 8 * 4,
                        tile_base=tbase,
                        tiled_mma_pv=tiled_mma_pv,
                        p_cor_pipeline=p_cor_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        combine=combine,
                        ring=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        vring=storage.smem_vc.data_ptr(),
                        sc_word=rows.sc_word,
                    )
                    if cutlass.const_expr(self.emit_softmax_stats):
                        compute_epilogue_params = SimpleNamespace(
                            output_scale=output_scale,
                            softmax_scale_log2=softmax_scale_log2,
                            mAccLSE=mAccLSE,
                            mLSE=mLSE,
                            mSoftmaxStats=mSoftmaxStats,
                        )
                    else:
                        compute_epilogue_params = SimpleNamespace(
                            output_scale=output_scale,
                            softmax_scale_log2=softmax_scale_log2,
                            mAccLSE=mAccLSE,
                            mLSE=mLSE,
                        )
                    p_cor_consumer_state, mma_o_consumer_state = self.correction(
                        compute_common_params,
                        compute_epilogue_params,
                        k_tile_count=k_tile_count,
                        p_cor_consumer_state=p_cor_consumer_state,
                        mma_o_consumer_state=mma_o_consumer_state,
                    )
                else:
                    if cutlass.const_expr(self.cluster_combine):
                        # A split without keys still takes part: log-sum-exp -inf, zero slices
                        # (the MMA-O pipeline state is not advanced).
                        self.epilogue_combine(
                            SimpleNamespace(
                                blk_coord=blk_coord, smem_exchange=epilogue_smem_exchange,
                                mAccO=None, mO=mO, L=self.latent_dim, H=valid_q_rows,
                                tmem_ptr=tmem_ptr, tidx=tidx, tiled_mma_pv=tiled_mma_pv,
                                mma_o_pipeline=mma_o_pipeline, combine=combine,
                            ),
                            SimpleNamespace(output_scale=output_scale, softmax_scale_log2=0.0),
                            mma_o_consumer_state,
                            cutlass.Float32(1.0),
                            cutlass.Float32(0.0),
                            False,
                        )  # fmt: skip
                    # A stream-K piece without tiles takes no part in its row's combine.
                if cutlass.const_expr(self.trace_timing):
                    unit = unit + 1
                if cutlass.const_expr(self.trace_tiles):
                    tbase = self._tbase_next(tbase, k_tile_count, p_cor_consumer_state)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                # A CTA without an attention unit: its correction warps combine the splits.
                self._sc_helpers_role(
                    tile_sched_params, rows, mAccO, mAccLSE, mO, split_kv,
                    warp_idx - self.correction_warp_ids[0], progress_base,
                )  # fmt: skip
        return


class FusedDecodeRunner:
    """Compiles and launches :class:`FloodgateFusedDecodeFP8` (cached per static configuration)."""

    kernel_cache: Dict[tuple, object] = {}
    # The last launch's ``one_softmax`` / ``tile_keys`` / ``rope_carry`` / ``unit_shared`` /
    # ``tile_desc`` ... as it ran.
    switches: Dict[str, object] = {}
    _max_clusters: Optional[int] = None
    # Query rows up to which ``list_v2`` applies (the lists' -1 fill: rows x k_cap words), and
    # with the role split (TRTLLM_FLOODGATE_LIST_V2_SPLIT, on unless "0").
    LIST_V2_MAX_ROWS = 16
    LIST_V2_SPLIT_MAX_ROWS = 12
    # Per-device buffers (the unused progress counters, split-KV / stream-K workspaces) and
    # per-row-count ones (scores, gates, LSEs, keys per row), so a call allocates nothing once
    # warm and adds no small kernels.
    _consts: Dict[object, torch.Tensor] = {}
    # The value each refresh bin-scale buffer was last filled with (``run``'s ``refresh_range``).
    _refresh_values: Dict[tuple, float] = {}
    # The last launch's deferred split combine (``run``'s ``split_combine_defer``), None if it
    # combined its splits itself: its split-KV workspace, splits per row, query rows, heads per
    # query row, heads per slot (``FloodgateFusedDecodeFP8.sc_defer_heads``) and the LSEs' byte
    # offset in the workspace.
    deferred_split: Optional[SimpleNamespace] = None

    @classmethod
    def cta_pairs(cls) -> int:
        """CTA pairs (clusters of two CTAs) the GPU runs at once: K3's grid without row
        clusters."""
        if cls._max_clusters is None:
            cls._max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        return cls._max_clusters

    # The analytic gate's 8-warp form (both softmax warpgroups) up to this many query rows of
    # 64 index heads, with three scoring groups. Model path (DeepSeek-V3.2, 32k keys, filler +
    # block): 1 / 4 / 8 / 16 / 32 rows -0.9 / -0.8 / -0.8 / -0.7 / -0.5 us, MTP3 2 / 8 requests
    # -0.8 / -0.5; 128 rows +1.2; GLM-5.2 (32 index heads) within 0.1.
    K3_GATE_WARPS8_MAX_ROWS = 32

    @classmethod
    def k3_gate_warps(cls, rows: int, index_heads: int, scan_groups: int = 3) -> int:
        """The analytic gate's warps for a launch of ``rows`` query rows (``analytic_gate``
        without ``warps``): 8 for up to K3_GATE_WARPS8_MAX_ROWS rows of 64 index heads, else 4;
        4 when the scan has two scoring groups (the dual scan warps), which 8 would both take."""
        if scan_groups < 3:
            return 4
        return 8 if index_heads == 64 and rows <= cls.K3_GATE_WARPS8_MAX_ROWS else 4

    @staticmethod
    def _scan_unit_steps(
        rows_per_request: int, pair_rows: bool = False, rows: int = 0, pairs: int = 0
    ) -> int:
        """Default ``scan_unit_steps`` of a launch of ``rows`` attention rows on ``pairs`` CTA
        pairs: ``TRTLLM_FLOODGATE_SCAN_UNIT_STEPS_PAIRS`` (55) for row pairs,
        ``TRTLLM_FLOODGATE_SCAN_UNIT_STEPS_MTP`` (20) for MTP rows; for one query row per request
        ``TRTLLM_FLOODGATE_SCAN_UNIT_STEPS``, else ``SCAN_UNIT_STEPS_FEW`` where fewer than half
        of the pairs attend a row more than the others (``0 < rows % pairs < pairs / 2``) and
        ``SCAN_UNIT_STEPS`` otherwise."""
        if pair_rows:
            return int(os.environ.get("TRTLLM_FLOODGATE_SCAN_UNIT_STEPS_PAIRS", "55"))
        if rows_per_request > 1:
            return int(os.environ.get("TRTLLM_FLOODGATE_SCAN_UNIT_STEPS_MTP", "20"))
        steps = os.environ.get("TRTLLM_FLOODGATE_SCAN_UNIT_STEPS", "")
        if steps:
            return int(steps)
        few = pairs > 0 and 0 < 2 * (rows % pairs) < pairs
        return SCAN_UNIT_STEPS_FEW if few else SCAN_UNIT_STEPS

    @staticmethod
    def scratch(t: int, k_cap: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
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
    ):
        """The scan plan of ``t`` query rows (``scan_plan.scan_plan``) from ``cache``, planned
        there by its first request (the cache lives for one step: every selecting layer of it
        sees the same rows' key counts and indexer block table)."""
        key = (ctx_lens.data_ptr(), t, scan_qn, clusters, idx_block_table.data_ptr(), page)
        if key not in cache:
            cache[key] = scan_plan(
                ctx_lens[:t], scan_qn, clusters, idx_block_table, rows_per_request, page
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
        sample_stride: int = 0,
        max_clusters: Optional[int] = None,
    ) -> None:
        """Plan the scan that :meth:`run` with these arguments (no row clusters, in-kernel
        gates) and ``scan_plan_cache=cache`` will do, ahead of it (e.g. before the step's
        kernels that its launch follows)."""
        if sample_stride == 0:
            return
        if cls._max_clusters is None:
            cls._max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        clusters = max_clusters or cls._max_clusters
        # A launch with a warm-up pair (``code_warmup``) plans its scan over the other pairs (a
        # launch whose own conditions then rule the warm-up out plans its scan itself).
        warm = cls._code_warmup_default(t, rows_per_request, sample_stride)
        cls._planned(
            cache,
            ctx_lens,
            t,
            scan_qn,
            clusters - int(warm),
            idx_block_table,
            rows_per_request,
            page,
        )

    @staticmethod
    def _code_warmup_default(t: int, rows_per_request: int, sample_stride: int) -> bool:
        """``code_warmup`` before the launch's own conditions: ``TRTLLM_FLOODGATE_CODE_WARMUP``
        1 / 0, unset: with sampled gates up to ``CODE_WARMUP_MAX_SAMPLED_REQUESTS`` requests,
        with given gates up to ``CODE_WARMUP_MAX_ROWS`` one-row requests or
        ``CODE_WARMUP_MAX_MTP_REQUESTS`` requests of several rows."""
        env = os.environ.get("TRTLLM_FLOODGATE_CODE_WARMUP")
        if env is not None:
            return env == "1"
        if sample_stride > 0:
            return t <= CODE_WARMUP_MAX_SAMPLED_REQUESTS * rows_per_request
        if rows_per_request == 1:
            return t <= CODE_WARMUP_MAX_ROWS
        return t <= CODE_WARMUP_MAX_MTP_REQUESTS * rows_per_request

    @staticmethod
    def scan_query_rows(rows_per_request: int, scan_rows: int, sample_stride: int) -> int:
        """Query rows scanned together: with in-kernel gates, ``scan_rows`` consecutive rows of
        a request (0: pairs when the rows split into pairs, else all of them); with given gates
        ``scan_rows`` (0: every row on its own)."""
        if sample_stride == 0:
            return max(scan_rows, 1)
        if scan_rows == 0:
            scan_rows = 2 if rows_per_request % 2 == 0 else rows_per_request
        return scan_rows

    @staticmethod
    def default_dist_gates(longest: int) -> bool:
        """Whether :meth:`run` selects in-kernel gates distributed by default (``dist_gates``):
        with ``TRTLLM_FLOODGATE_DIST_GATES=1``, from ``DIST_GATES_FROM_LEN`` keys in the launch's
        longest row."""
        return (
            os.environ.get("TRTLLM_FLOODGATE_DIST_GATES", "0") == "1"
            and longest >= DIST_GATES_FROM_LEN
        )

    @classmethod
    def default_pair_rows(
        cls, h: int, rows_per_request: int, scan_rows: int, sample_stride: int
    ) -> bool:
        """Whether :meth:`run` attends in row pairs by default: two query rows of up to 64 heads
        share an MMA tile (CTA 0 the first row's heads, CTA 1 the second's) over the union of
        their selections (see ``pair_rows``)."""
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        return scan_qn in (2, 4) and 2 * h <= 128

    @classmethod
    def scores_buffer(
        cls, t: int, max_len: int, device, sample_stride: int = 0, sample_block: int = 16
    ) -> torch.Tensor:
        """The ``[t, max_len + LOW_HIST_SCORES]`` fp16 buffer in which launches with in-kernel
        gates store each row's key scores (by key position; ``max_len`` = the indexer block
        table's keys), then (distributed gates) its low-byte histogram. With single-key samples
        (``sample_block`` 1) a row holds ``m`` scores (``max_len`` rounded up to a multiple of
        ``8 sample_stride``), then its compact sample array (sample ``o``'s score at slot ``m +
        o``, ``m / sample_stride`` slots), then the histogram: the kernel finds ``m`` from the
        row stride (:func:`samples_offset`)."""
        if sample_block == 1 and sample_stride > 0:
            m = -(-max_len // (8 * sample_stride)) * 8 * sample_stride
            tail = m + m // sample_stride + LOW_HIST_SCORES
            assert samples_offset(tail, sample_stride) == m
            return cls._row_buffer("scores", t, (tail,), torch.float16, device)
        return cls._row_buffer("scores", t, (max_len + LOW_HIST_SCORES,), torch.float16, device)

    @classmethod
    def _row_buffer(cls, name: str, t: int, tail: tuple, dtype, device) -> torch.Tensor:
        """The first ``t`` rows of a zeroed ``[rows, *tail]`` buffer kept per power-of-two
        ``rows >= t``: a captured call allocates nothing, and calls with any row count share
        few buffers."""
        rows = 1 << (t - 1).bit_length()
        key = (name, rows, tail, dtype, device)
        if key not in cls._consts:
            cls._consts[key] = torch.zeros((rows,) + tail, dtype=dtype, device=device)
        return cls._consts[key][:t]

    @classmethod
    def _v3_params(cls, scan_pairs: int, share: int, chunk: int, device) -> torch.Tensor:
        """A ``[1, PLAN_WORDS]`` scan plan carrying the role split's runtime parameters
        (``FloodgateFusedDecodeFP8.V3_PAIRS_WORD`` / ``V3_SHARE_WORD`` / ``V3_CHUNK_WORD``),
        one kept per value."""
        key = ("v3_params", scan_pairs, share, chunk, device)
        if key not in cls._consts:
            plan = torch.zeros(1, PLAN_WORDS, dtype=torch.int32)
            plan[0, FloodgateFusedDecodeFP8.V3_PAIRS_WORD] = scan_pairs
            plan[0, FloodgateFusedDecodeFP8.V3_SHARE_WORD] = share
            plan[0, FloodgateFusedDecodeFP8.V3_CHUNK_WORD] = chunk
            cls._consts[key] = plan.to(device)
        return cls._consts[key]

    @classmethod
    def _attend_params(cls, parity: int, device) -> torch.Tensor:
        """A ``[1, PLAN_WORDS]`` scan plan carrying an attend-only launch's epoch parity
        (``FloodgateFusedDecodeFP8.ATTEND_PARITY_WORD``), one kept per value."""
        key = ("attend_params", parity, device)
        if key not in cls._consts:
            plan = torch.zeros(1, PLAN_WORDS, dtype=torch.int32)
            plan[0, FloodgateFusedDecodeFP8.ATTEND_PARITY_WORD] = parity
            cls._consts[key] = plan.to(device)
        return cls._consts[key]

    @classmethod
    def run(
        cls,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        mla_block_table: torch.Tensor,
        idx_q: torch.Tensor,
        idx_w: torch.Tensor,
        gates: torch.Tensor,
        idx_kv: torch.Tensor,
        idx_block_table: torch.Tensor,
        ctx_lens: torch.Tensor,
        out: torch.Tensor,
        softmax_scale: float,
        k_cap: int,
        output_scale: float = 1.0,
        lists: Optional[torch.Tensor] = None,
        states: Optional[torch.Tensor] = None,
        progress: Optional[torch.Tensor] = None,
        timing: bool = False,
        trace_tiles: bool = False,
        trace_cta: int = 0,
        scan_stages: int = 6,
        chunk_steps: int = 16,
        scan_groups: int = 3,
        sample_stride: int = 0,
        topk: int = 2048,
        split_kv: Optional[int] = None,
        workspace: Optional[torch.Tensor] = None,
        max_clusters: Optional[int] = None,
        reg_nums: tuple = (144, 152, 48),
        stream_k: Optional[bool] = None,
        mla_block_scale: int = 1,
        mla_block_offset: int = 0,
        rows_per_request: int = 1,
        scan_rows: int = 0,
        scan_plan_cache: Optional[dict] = None,
        states_cleared: bool = False,
        sample_z: float = 0.0,
        attend_only: bool = False,
        scan_only: bool = False,
        rescale_threshold: float = 4.0,
        p_exp_offset: float = 4.0,
        row_cluster_pairs: int = 0,
        pair_rows: Optional[bool] = None,
        split_k_loader: bool = False,
        v_gather: bool = False,
        kv_inplace: Optional[bool] = None,
        kv_stages: Optional[int] = None,
        umma_ptx: Optional[bool] = None,
        scan_mma_delay: int = 0,
        cluster_combine: bool = False,
        pdl: bool = False,
        rope: Optional[tuple] = None,
        rc_global_scores: bool = False,
        max_row_len: Optional[int] = None,
        list_gates: Optional[bool] = None,
        list_window: Optional[bool] = None,
        split_combine: Optional[bool] = None,
        v3_scan_pairs: int = 0,
        v3_scan_share: int = 0,
        v3_chunk: Optional[int] = None,
        v3_stream_k: Optional[bool] = None,
        sample_first: int = 0,
        sample_first_z: float = 0.0,
        scan_loader_ptx: Optional[bool] = None,
        scan_dual_loader: Optional[bool] = None,
        scan_dual_mma: Optional[bool] = None,
        sample_first_rescan: Optional[bool] = None,
        dist_gates: Optional[bool] = None,
        smem_sample_hist: Optional[bool] = None,
        scan_ring_extra: Optional[int] = None,
        split_combine_tmem: Optional[bool] = None,
        list_spin: Optional[int] = None,
        sk_share_regs: Optional[bool] = None,
        sk_kept: Optional[bool] = None,
        scan_unit_steps: Optional[int] = None,
        scan_newest_first: Optional[bool] = None,
        pair_mask_fold: Optional[bool] = None,
        split_combine_lean: Optional[bool] = None,
        q_early: Optional[bool] = None,
        q_first: Optional[bool] = None,
        pair_qn4_static: Optional[bool] = None,
        split_combine_helpers: Optional[bool] = None,
        split_combine_defer: bool = False,
        split_combine_compact: Optional[bool] = None,
        list_v2: bool = False,
        list_v2_late_ns: int = 0,
        sc_helper_group: Optional[int] = None,
        scan_head: Optional[bool] = None,
        code_warmup: Optional[bool] = None,
        list_tile_checks: Optional[bool] = None,
        split_combine_64: Optional[bool] = None,
        rope_latent: bool = True,
        rope_qkv: bool = True,
        attend_epoch: int = 0,
        attend_helpers: Optional[bool] = None,
        attend_early: Optional[bool] = None,
        attend_q_early: Optional[bool] = None,
        refresh_budget: int = 0,
        refresh_range: float = 0.0,
        refresh_scale: Optional[torch.Tensor] = None,
        plan_keys: Optional[int] = None,
        sink_keys: int = 0,
        gates2: Optional[torch.Tensor] = None,
        analytic_gate: Optional[SimpleNamespace] = None,
        sample_block: int = 16,
        one_softmax: Optional[bool] = None,
        tile_keys: Optional[int] = None,
        unit_shared: Optional[bool] = None,
        rope_carry: Optional[bool] = None,
        scan_acc_stages: Optional[int] = None,
        resident: Optional[bool] = None,
        tile_desc: Optional[bool] = None,
        role_layout: Optional[bool] = None,
        scan_queue: Optional[bool] = None,
        scan_queue_test: Optional[bool] = None,
        concurrent: Optional[bool] = None,
        queue_ids: Optional[int] = None,
        k_v_first: Optional[bool] = None,
        scan_q_v: Optional[bool] = None,
        seam: Optional[bool] = None,
        seam_early: Optional[bool] = None,
        seam_qk: Optional[bool] = None,
        seam_tiles: Optional[int] = None,
        sketch_gate: Optional[SimpleNamespace] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select every decode row's keys and attend to them in one launch.

        Args:
            q: [T, H, 576] FP8 absorbed queries (``rows_per_request`` decode rows per request; up
                to 128 heads, the rows of one MMA tile).
            kv_pool: [pool_rows, 576] FP8 MLA KV pool, row ``block * page + offset``.
            mla_block_table: [T / rows_per_request, max_blocks] int32 MLA KV block table of each
                request.
            idx_q: [T, H_idx, 128] FP8 indexer queries, rescaled for fp16 accumulation
                (``fp8_shift.rescale_fp8_tokens``).
            idx_w: [T, H_idx] indexer head weights (rescaled with ``idx_q``; fp16 avoids a cast).
            gates: [T] float32 gate of each row (``-inf`` keeps every key).
            idx_kv: [blocks, page, 1, 132] uint8 fused paged indexer K cache.
            idx_block_table: [T / rows_per_request, max_blocks] int32 indexer K-cache block
                table of each request.
            ctx_lens: [T] int32 keys each row sees.
            out: [T, H, 512] bf16 output.
            softmax_scale: scale of Q.K before the softmax.
            k_cap: keys attended per row at most (multiple of 128); a row keeps the first
                ``k_cap`` of its selected keys to reserve a list slot.
            lists / states: optional reusable int32 ``[T, k_cap]`` / ``[T, STATE_WORDS]``
                buffers (see :meth:`scratch`; the states are cleared here unless
                ``states_cleared`` says the caller zeroed them, the lists need no clearing).
            progress: optional ``[CTAs, 16]`` int32 progress counters (zeroed here; compiles a
                variant that updates them, for debugging hangs).
            timing: with ``progress`` (``[>= steps, 8]``), record the first CTA pair's per-step
                scan timestamps there instead (debugging).
            chunk_steps: pair steps (256 keys) per scan item.
            scan_groups: groups of four warps that score the scan's pair steps in turn (1-3; 1
                only with list gates).
            sample_stride: with 4 or 8, the kernel computes each row's gate itself from a 1 /
                ``sample_stride`` sample of its keys (``samp_select.SampleSpec(stride, 16,
                topk)``; ``gates`` is then ignored and may be None): the scan stores every key's
                fp16 score, and once a row is scanned one CTA selects its gate from the sample
                keys' scores; every CTA that scanned part of the row then builds that part of
                its list. The gate is published in ``states[row, 4]`` (fp16 bits;
                ``states[row, 3]`` is 1 for a row with a gate).
            sample_z: the gate's margin ``z`` (``4 z^2`` an integer, within 1e-3: snapped,
                :func:`snap_gate_z`): its rank is ``ceil(e + z sqrt(e))`` (``SampleSpec.z``).
            sample_block: with ``sample_stride``, the sample's geometry: 16 (one 16-key block in
                every ``sample_stride`` blocks) or 1 (single keys ``sample_stride`` apart, the phase
                rotating per 128-key tile: ``SampleSpec(stride, 1, topk, rotate=True)``; each sample's
                score is also stored in its row's compact sample array, see
                :meth:`scores_buffer`).
            unit_shared: static plans of whole rows with more rows than CTA pairs: the K loader
                publishes each unit's row and count in a shared-memory word, and the other roles
                start the unit from it instead of polling and loading the count (``None``:
                ``TRTLLM_FLOODGATE_UNIT_SHARED``, off).
            tile_desc: static plans of whole rows and stream-K (not the role split) with one
                softmax warpgroup and 64-key tiles, or the 32-key tiles of ``resident`` (and of
                ``role_layout``): the K loader writes a descriptor per tile
                (valid keys, last and first of its unit, and with stream-K whether the unit is
                a cut row's piece or a void one) and the other roles' tile loops end on it,
                without a row poll or a count at their unit starts (``None``:
                ``TRTLLM_FLOODGATE_TILE_DESC``, off).
            cluster_combine: with row clusters, combine each row's splits in its cluster (no
                split-KV workspace, no reduction kernel).
            split_k_loader: the V warp also gathers keys [32, 64) of this CTA's half of every K
                tile (two cp.async streams in flight instead of one; its V copies lag its gathers
                by one or two tiles). Opt-in: no in-model gain measured on DSV / GLM decode.
            v_gather: the V warp gathers each V tile from global memory (L2: the pair's K
                gathers just fetched the rows) instead of copying it out of both CTAs' K stages
                through DSMEM; a K stage is then freed by the QK MMA alone.
            kv_inplace: the PV MMA reads V from the K stages (four of them, no V ring): each CTA's
                V warp gathers the peer's keys' V blocks of its dims (L2) into a K stage once its
                QK MMA is done, instead of the two CTAs exchanging V through DSMEM (default:
                ``TRTLLM_FLOODGATE_KV_INPLACE``, else on unless the rows split into units of at
                most 2 tiles; needs ``umma_ptx``, whose default it turns on; not with ``v_gather``
                / ``split_k_loader``).
            kv_stages: K stages with ``kv_inplace``, 4 or 5 (five: the V ring holds two of them and
                the ropes have a ring of their own; default: ``TRTLLM_FLOODGATE_KV_STAGES``, auto:
                five when the rows are not split).
            umma_ptx: the scan's and each tile's MMAs issue as single PTX blocks (shared-memory
                descriptors built once, immediate offsets) instead of one cute.gemm per MMA.
                None: on, except with 128 heads for one query row per request split two or three
                ways, and for 512 or more rows (cold-cache sweeps: 1-3% slower there), unless
                ``kv_inplace``.
            scan_mma_delay: test hook: the leader's scan MMA warp sleeps this many ns before
                each item (0: off).
            trace_tiles: with ``timing``, CTA ``trace_cta``'s per-tile event clocks in
                ``progress`` rows 3000 + (32 words per tile) / 8, and per query row its
                scan-to-attention events (``progress`` of at least 3520 x 8 words); with a
                buffer of ``LBATCH_UNITS_BASE + 4 LBATCH_ROWS`` rows of 8 also every CTA's
                attention units and its scan roles' ends (``trace_units``).
            pair_rows: query rows in pairs (consecutive rows of a request scanned together, up
                to 64 heads each) share an MMA tile, CTA 0 the first row's heads and CTA 1 the
                second's, over the union of their selections; each key of a pair's list
                (``lists[2 p]``, its count in ``states[2 p, 0]``) carries bit 29 / 30 when the
                first / second row selected it (``None``: whenever the rows qualify).
            rescale_threshold: a tile rescales the running output only when it raises a row's
                max by more than this (log2 units; the FP8 probabilities stay below
                ``2 ** rescale_threshold``).
            p_exp_offset: log2 offset of the softmax's P: a row's running max maps to
                ``2 ** p_exp_offset``, so small P keep more of their value in FP8 (the row sum
                and the LSE take it out); ``p_exp_offset + rescale_threshold`` at most log2(448).
            attend_only: attend over ``lists`` / ``states`` as an earlier launch left them (same
                rows, lengths and selection settings; another layer of a group that shares one
                selection, with ``kv_pool`` shifted to this layer's rows): no scan, and the
                states are not cleared.
            split_kv: attention splits per row (``None``: as many as fill the CTA pairs, so few
                rows still use every pair; combined by K2's reduction kernel).
            workspace: optional uint8 split-KV scratch (one kept per device when missing or too
                small).
            mla_block_scale / mla_block_offset: the KV-pool block of an MLA block table entry
                ``b`` is ``b * mla_block_scale + mla_block_offset`` (a pool that interleaves the
                layers' blocks: the layer count and this layer's index).
            rows_per_request: query rows per request (1 + draft tokens): row ``r`` is token
                ``r % n`` of request ``r // n``.
            scan_rows: with in-kernel gates, consecutive rows of a request scanned together
                (a divisor of ``rows_per_request``): fewer index-K passes, but more accumulator
                columns per step (more than two rows leave two accumulator stages and two
                scoring groups). 0: pairs when the rows split into pairs, else all of them.
            stream_k: every CTA pair attends to an equal share of all rows' planned tiles, rows
                cut between pairs combined in the kernel (``None``: when there are more rows
                than CTA pairs, ``split_kv`` is not given and the static plan's busiest pairs
                take at least 0.5 rows more than the average).
            row_cluster_pairs: P > 0 launches one cluster of P CTA pairs per row, which scans,
                selects the gate, builds the lists and attends to its row (P splits combined by
                the reduction kernel) with no global polling (needs in-kernel gates, one query
                row per request, and at most as many rows as clusters of 2 P CTAs fit;
                ``split_kv``, ``max_clusters`` and ``stream_k`` are then set by it).
            pdl: launch as a programmatic dependent of the preceding kernel (its prologue
                overlaps that kernel; see ``FloodgateFusedDecodeFP8``).
            rope: ``(fused_q, q_pe, latent, cos_sin, kv_lens)``, the inputs of
                ``RopeQuantAppendRunner.run``: the kernel itself writes ``q`` (FP8 queries) and
                this step's KV rows into ``kv_pool`` first, as that kernel does
                (``FloodgateFusedDecodeFP8.fuse_rope``; ``q`` must be contiguous, the KV pages
                ``idx_kv.shape[1]`` tokens).
            rope_latent: with ``rope``, the kernel also converts the query latent (``fused_q``'s
                first ``kv_lora_rank`` columns, the q-absorb BMM's bf16 output) into ``q``;
                False: the BMM already wrote the FP8 latent into ``q``, and those columns of
                ``fused_q`` are not read.
            rope_qkv: with ``rope``, the kernel also writes the query rope dimensions and this
                step's KV rows; False: the indexer projections' prep wrote them before the launch
                (the kernel only converts the query latent; ``rope_latent`` must be True).
            rc_global_scores: row clusters also store every key's fp16 score in the global
                scores buffer (:meth:`scores_buffer`), as the other launches with in-kernel
                gates do.
            max_row_len: the longest row (keys) of this launch; row clusters keep a row's scores
                in shared memory, so it must fit them (default: the block table's capacity).
            list_gates: in-kernel gates without row clusters are selected by each list item for
                its rows (True) or by one gate item per row and published (False); default:
                :func:`default_list_gates` (list items up to ``LIST_GATES_MAX_LEN`` keys in the
                longest row, ``max_row_len``).
            list_window: list items stream their raw scores through a window of rounds (the
                default: when a CTA's scan slice holds more than ``LIST_WINDOW_FROM_TILES``
                tiles at the longest row's length).
            v3_scan_pairs / v3_scan_share: role split (given gates, stream-K): only the last
                ``v3_scan_pairs`` CTA pairs scan, the others attend from the start; the scanning
                pairs then attend to the last rows, ``v3_scan_share`` per mille of all planned
                tiles (see ``FloodgateFusedDecodeFP8``). 0: every pair scans.
            v3_chunk: role split item size in pair steps: -1 each phase's steps over the
                scanning pairs, at most ``chunk_steps`` (few rows spread over all of them); -2
                as many items per scanning pair, of about the same size; -3 -2 when a phase
                takes more than one wave of ``chunk_steps``-step items, else -1; 0
                ``chunk_steps`` (default: ``TRTLLM_FLOODGATE_V3_CHUNK``, -3: in the model's
                block (sweep.py, cold, real key positions) DSV MTP0 8-32 rows x 16k-128k with
                more than one wave -0.07 to -3.4 us, ~-1.0 on average, 28 x 16k / 32 x 32k
                +0.55; one-wave steps unchanged).
            v3_stream_k: role split attention with weighted stream-K shares (True) or split-KV
                (False); default: stream-K from one attention row per CTA pair.
            sample_first / sample_first_z: with the role split, each row's gate is selected in
                the kernel from its sample pages (one 64-key page in ``sample_first``, scanned
                first; rank ``ceil(e + z sqrt(e))``), published in ``states[row, 3:5]`` as with
                in-kernel gates; ``gates`` is then ignored (0: given gates).
            sample_first_rescan: with ``sample_first``, the main items load and score the sample
                pages again and list their kept keys with the others (1 / ``sample_first`` more
                index-K bytes) instead of one CTA listing them from the stored scores after the
                gate (default: ``TRTLLM_FLOODGATE_V3_RESCAN``, on). A row is then done at
                twice its pair steps.
            scan_loader_ptx: the scan loader issues each pair step's page and scale loads from one
                elected thread in one PTX block (default: ``TRTLLM_FLOODGATE_SCAN_LOADER_PTX``,
                ``auto``: with the extra ring stages of long scans, see ``scan_ring_extra``).
            scan_dual_loader: a second loader warp issues the odd pair steps' loads (with
                ``scan_loader_ptx``; two scoring groups; not with row clusters or scans of more
                than 128 heads; default: ``TRTLLM_FLOODGATE_SCAN_DUAL_LOADER``, ``auto``: given
                gates on the all-pairs plan with the deep ring (see ``scan_ring_extra``) from
                ``SCAN_DUAL_FROM_LEN`` keys in the longest row; ``0``: off, ``1``: on).
            scan_dual_mma: a second MMA warp in the leader issues the odd pair steps' scan MMAs
                (two scoring groups; not with row clusters or scans of more than 128 heads;
                default: ``TRTLLM_FLOODGATE_SCAN_DUAL_MMA``, as ``scan_dual_loader``).
            dist_gates: with in-kernel gates selected after the scan (no list gates or row
                clusters, one query row per scan row), every CTA that scanned part of a row counts
                its own samples' low key bytes into the row's state and the list passes select the
                gates themselves, instead of one gate item per row (default:
                :meth:`default_dist_gates`, off unless ``TRTLLM_FLOODGATE_DIST_GATES=1``, then from
                ``DIST_GATES_FROM_LEN`` keys in the longest row).
            smem_sample_hist: with in-kernel gates (no row clusters or sample-first phase), each
                CTA counts its samples' high key bytes in shared memory and adds them to the rows'
                histograms once per row it scanned part of, instead of once per bin and warp step
                (default: off; ``TRTLLM_FLOODGATE_SMEM_SAMPLE_HIST=1`` turns it on).
            scan_ring_extra: index-K ring stages beyond ``scan_stages``, in the V ring (at most
                3, 2 for scans of up to 128 heads, none for more; with ``scan_loader_ptx`` and
                ``umma_ptx``, not with row clusters; with the dual loader or MMA warps one fewer
                where the ring would be odd; default:
                ``TRTLLM_FLOODGATE_SCAN_RING_EXTRA``, ``auto``: 3 with given gates where a CTA pair
                scans at least ``SCAN_RING_EXTRA_FROM_STEPS`` pair steps, else 0).
            split_combine: split-KV partials are combined in this kernel by the row's splits
                (True) or by K2's reduction kernel (False); default: in the kernel whenever every
                split runs at once (rows x splits within the CTA pairs, at most
                ``SC_MAX_SPLITS`` splits), without row clusters, and an attention row has more
                than 64 heads.
            split_combine_tmem: with ``split_combine`` and two splits per row, split ``s`` combines
                D tile ``s`` with its own output straight from tensor memory, writing and staging
                only the other split's D tile (default: ``TRTLLM_FLOODGATE_SC_TMEM``, on).
            list_spin: with given gates, the list warps poll their keep masks' barriers without
                suspending, sleeping this many ns between polls (-1: the suspending wait; default:
                ``TRTLLM_FLOODGATE_LIST_SPIN``, 0: in the model's block (sweep.py, cold) V3-O gains
                0.95-3.75 us at DSV MTP0 1-32 rows).
            sk_share_regs: a selecting launch with given gates and stream-K works out each CTA
                pair's share from a register table of all rows' plans (one round trip for every
                length, up to ``SK_TABLE_LANE_ROWS`` x 32 attention rows) instead of four walks over
                the lengths (default: ``TRTLLM_FLOODGATE_SK_SHARE_REGS``, on: in the model's
                block (sweep.py, cold) V3-O DSV MTP0 gains 1.1-5.5 us at 96-256 rows x 8k-16k with
                stream-K; with in-kernel gates the walks are hidden and the table only costs, so
                it is not used).
            sk_kept: a selecting launch with stream-K (not the role split) splits the rows' kept
                tiles between the CTA pairs instead of their planned ones, once every row's list
                is counted, up to ``SK_TABLE_LANE_ROWS`` x 32 attention rows (default:
                ``TRTLLM_FLOODGATE_SK_KEPT``, ``auto``: given gates' row pairs, with lists past
                ``topk`` from two waves on (which then attend with stream-K), else stream-K
                launches of three waves or more; ``1``: every stream-K launch).
            scan_unit_steps: with given gates and whole-row attention units (the static plan, one
                split per row), the CTA pairs that attend one row fewer scan up to
                this many pair steps more each, so pairs end their scan and attention together;
                one-row launches then take the static plan instead of stream-K where the weights
                apply (0: equal slices; default: ``TRTLLM_FLOODGATE_SCAN_UNIT_STEPS``, else
                ``SCAN_UNIT_STEPS``, 48, or ``SCAN_UNIT_STEPS_FEW``, 56, where fewer than half of
                the pairs attend the row more: in the model's block (sweep.py, cold) V3-O DSV MTP0
                gains 2.8-7.8 us at 128-256 rows x 8k-32k with 40 against equal slices. A row's
                attention takes as long as ~55 steps, but a pair that starts its rows earlier
                attends them slower while the other pairs scan, and its second row is complete
                only when their scan ends. The fused kernel's end against 40 (us, given gates /
                analytic gate): 48 at 128 / 144 / 192 / 224 x 8k and 128 / 192 x 32k -0.2 to
                -0.9 / -0.2 to -1.6 (56 at 128 / 192 x 8k -0.1 to +0.7, 64 +0.6 to +1.7); 56 at
                176 / 240 / 256 / 320 x 8k -1.1 to -2.5 / -2.6 to -3.4, 256 x 16k -1.0 / -2.3,
                96 / 160 x 32k -1.2 / -1.6 and -6.8 / -7.6 (48 at 256 x 8k / 16k -0.6 to -1.4);
                GLM-5.2 128 / 192 / 256 x 8k -0.5 to -1.2 / -0.5 to -2.2; MTP rows
                ``TRTLLM_FLOODGATE_SCAN_UNIT_STEPS_MTP``, 20: a four-row step
                takes ~0.59 us, so 40 overshot; DSV MTP1 / MTP3 at 128-192 rows x 8k-128k
                2.5-6.7 us faster, MTP3 144 x 32k +0.1 to +0.7; row pairs
                ``TRTLLM_FLOODGATE_SCAN_UNIT_STEPS_PAIRS``, 55: a pair's unit attends to its two
                rows' union, ~24 us, ~50 steps of a four-row scan; GLM-5.2 MTP3 at 96-192
                requests x 8k-32k 9-17 us faster with exact gates, 0-10 with the recipe's
                spread).
            scan_newest_first: with given gates (not the role split), each CTA pair scans each
                row's segment of its slice from its newest pair step down, so a row's lists
                reserve its newest keys first and a list cap drops its oldest (default:
                ``TRTLLM_FLOODGATE_SCAN_NEWEST_FIRST``, on: at 64-256 rows the keys a 2048 cap
                keeps are the newest, where they were the oldest; in the model's block (sweep.py,
                cold) no time cost at DSV MTP0 1-256 rows x 8k-128k).
            pair_mask_fold: row pairs' softmax masks each score by one bit of its CTA's row's keep
                words, with the list bound folded into the words once per tile (default:
                ``TRTLLM_FLOODGATE_PAIR_MASK_FOLD``, on: the per-score bit and bound tests took
                ~1000 cycles a tile, ~260 folded; in the model's block (sweep.py, cold) GLM-5.2
                MTP1 / MTP3 64-256 requests x 8k-32k 2.5-29 us faster for V3-O, exact or the
                recipe's spread, and V2).
            split_combine_lean: with ``split_combine``, the partial outputs are written by a rolled
                loop over the D tiles with packed scaling (default: ``TRTLLM_FLOODGATE_SC_LEAN``,
                on: its code runs once per launch from HBM in the model's block; sweep.py, cold,
                V3-O DSV MTP0 1-8 rows -1.3 to -1.6 us, 16-32 rows -0.1).
            split_combine_compact: with ``split_combine_tmem``, the D tiles' 16-dim chunks go out
                and are combined in run-time loops, each loaded from tensor memory as it is used
                (default: ``TRTLLM_FLOODGATE_SC_COMPACT``, on: the combine's code runs once per
                launch, cold, on every SM at once; sweep.py, cold, V3-O DSV MTP0 26-32 rows x
                8k-128k -0.2 to -2.0 us, MTP3 8 requests x 16k-32k -0.8 to -2.6).
            q_early: with given gates, one query row per scan row and up to ``Q_EARLY_MAX_ROWS``
                attention rows, the K loader issues each CTA's first unit's Q before polling the
                unit's row (default: ``TRTLLM_FLOODGATE_Q_EARLY``, on).
            q_first: with whole-row static plans the QK warp issues a unit's Q before polling its
                row's count, and in a selecting launch the first unit's Q right after its scan MMAs
                (default: ``TRTLLM_FLOODGATE_Q_FIRST``, on: in the model's block (sweep.py, cold,
                real key positions) DSV MTP0 128-256 rows x 8k-32k and 64 x 64k -0.6 to -1.5 us,
                GLM MTP3 64 x 32k -0.5 to -1.5).
            list_v2: list protocol v2 (given gates, up to ``LIST_V2_MAX_ROWS`` query rows; see
                ``FloodgateFusedDecodeFP8.list_v2``): the lists hold -1 before the launch, filled
                here with the states unless ``states_cleared`` (the caller then filled them).
                With the role split up to ``LIST_V2_SPLIT_MAX_ROWS`` rows and without
                sample-first gates (``TRTLLM_FLOODGATE_LIST_V2_SPLIT``, on: sweep.py, cold, V3-O
                DSV MTP0 8 rows x 16k-128k -0.3 to -1.0 us, 9-12 x 16k -0.3 to -0.9, x 32k-128k
                -0.05 to +0.2, GLM MTP0 8-12 x 32k-128k -0.1 to -0.4; 16-32 rows 0 to +0.5).
            list_v2_late_ns: test hook with ``list_v2``: every list warp stores a batch's entries
                this long after reserving their slots.
            scan_head: the scan loader initializes its barriers from all lanes, and every warp
                loads the first 32 scan rows' lengths at the kernel's start, so up to 32 rows'
                slices take no further loads (default: ``TRTLLM_FLOODGATE_SCAN_HEAD``, on).
            split_combine_helpers: a selecting launch whose split units leave at least
                ``SC_HELPERS_MIN_IDLE`` CTAs without one has those CTAs combine the splits (each
                split only writes its partial; default: ``TRTLLM_FLOODGATE_SC_HELPERS`` 1 / 0,
                unset: up to ``SC_HELPERS_MAX_TASKS_PER_CTA`` helper tasks per idle CTA). With the
                role split too (``TRTLLM_FLOODGATE_SC_HELPERS_V3``, on: its units take the first
                CTA pairs as K3's do; sweep.py, cold, V3-O DSV MTP0 8 rows x 16k-128k -1.2 to -1.9
                us, the only role-split row count within the default task limit).
            split_combine_defer: a launch whose splits combine in the kernel (lean, not in tensor
                memory, no row clusters) leaves the combine to the caller's MLA V absorb
                (``v_absorb.VAbsorbRunner`` with ``deferred_split``): its splits only write their
                partials and LSEs and ``out`` stays unwritten.
            split_combine_64: attention rows of 64 heads (one CTA of each pair holds them, the
                other only pads) split and combine in the kernel as rows of 128 do, instead of
                K2's split-KV reduction kernel over fp32 partials (default:
                ``TRTLLM_FLOODGATE_SC_64``, on: sweep.py, cold, V3-O GLM MTP0 1-7 rows x 16k-32k
                -2.4 to -5.9 us, 8-38 rows -1.9 to -5.6; one split from ~48 rows on: unchanged).
            sc_helper_group: the helpers merge a row's splits this many at a time (default:
                ``TRTLLM_FLOODGATE_SC_HELPER_GROUP``, else ``SC_HELPER_GROUP`` for launches of
                at most that many splits and one pass over all of them beyond).
            pair_qn4_static: with given gates, row pairs scanned four rows at a time attend with
                the static plan past ``PAIR_QN4_STREAM_K_MAX_WAVES`` waves of rows per CTA pair,
                where the default rule takes stream-K (default:
                ``TRTLLM_FLOODGATE_PAIR_QN4_STATIC``, on: in the model's block (sweep.py, cold,
                real key positions) GLM-5.2 MTP3 56-232 requests x 8k-32k up to 18 us faster,
                exact or the recipe's spread; at 40-48 requests stream-K stays up to 5.4 us
                ahead).
            code_warmup: with the all-pairs plan and the split combine, a launch whose rows x
                splits leave the last CTA pair without an attention unit has that pair skip its
                RoPE share, scan and gate items and rehearse one (zero-filled keys, nothing
                stored), so the other pairs find the attention and epilogue code in L2 (default:
                ``TRTLLM_FLOODGATE_CODE_WARMUP`` 1 / 0, unset: see :meth:`_code_warmup_default`).
            list_tile_checks: with ``list_v2`` on the all-pairs plan, units of more than two
                tiles check each later tile's entries before its copies instead of waiting for
                the row's written steps (default: ``TRTLLM_FLOODGATE_LIST_TILE_CHECKS``, on).
            attend_epoch: an ``attend_only`` launch's index among the attend-only launches since
                its group's selecting launch (from 1; 0: unknown, no helpers): with
                ``attend_helpers`` its split-combine helper counts use the words of the epoch's
                parity, and it zeroes the other parity's for the next launch.
            attend_helpers: ``attend_only`` launches with an ``attend_epoch`` combine their splits
                with the split-combine helpers as selecting launches do (default:
                ``TRTLLM_FLOODGATE_ATTEND_HELPERS``, on).
            attend_early: ``attend_only`` launches on the all-pairs plan with ``pdl`` poll their
                rows and load their first list entries before the dependency wait, which the K
                loader and the QK warp take right before their first KV copy / Q load (default:
                :func:`attend_early_enabled`).
            refresh_budget / refresh_scale / refresh_range: with given gates, the online refresh
                (``FloodgateFusedDecodeFP8.refresh``; 0: off): each row lists only the keys in
                or above its floor, the highest of its histogram's bins with ``refresh_budget``
                of its listed keys in or above it so far, raised for every scan item. The bins
                span [gate, gate + R] in the row's score units: ``refresh_scale`` (fp32 [T],
                ``REFRESH_BINS / R`` per row), or one ``refresh_range`` R for every row. The
                states' words 32-287 then hold each row's histogram of its listed keys.
            plan_keys: with given gates (or ``attend_only`` over such lists), the keys a row is
                planned for (splits per row, and stream-K shares in place of ``topk``; default
                ``k_cap`` / ``topk``): lists of ``k_cap`` keys as a safety cap over a row's
                expected ``plan_keys`` (e.g. the refresh's budget). Units still take the rows'
                actual tiles.
            sink_keys: with given gates (or ``attend_only`` over such lists), every row lists its
                first ``sink_keys`` keys whatever their scores, in its list's first slots, so the
                cap never drops them (``FloodgateFusedDecodeFP8.sink_keys``; the states' word 0
                then counts the other keys, word ``SINK_WORD`` the sink keys).
            gates2: with given gates, each row's second gate (fp32 [T], in the gates' units;
                +inf for none): the states' word ``GE_GATE_WORD`` then counts the row's keys at
                or above its gate and word ``GE_GATE2_WORD`` those at or above its second gate,
                over all of its keys (sink keys too, by their scores), uncapped
                (``FloodgateFusedDecodeFP8.gate_counts``).
            analytic_gate: with given gates, the gate warps compute every row's analytic gate in the
                prologue (``FloodgateFusedDecodeFP8.analytic_gate``) from
                ``floodgate_v3o_analytic.MomentState``'s records: ``sig`` (bf16 [R * 128, 128]),
                ``mu`` (fp32 [R, 128]), ``hist`` (fp32 [R, 8]), ``nf`` (int32 [R]), the requests'
                ``slots`` (int32), the layer's first record ``rec_base`` and coefficient row
                ``coef`` (fp32, floodgate_v3o_analytic's C_* columns), the rows' score ``unit``
                (fp32 [T]), into ``out`` (fp32 [T], the gate in score units), ``rows`` (fp32 [T, 4],
                (g, mean, sd, L) in logit units) and, if given, ``out2`` (fp32 [T], the second gate:
                g + d sd on the records' first steps, +inf otherwise); ``all_rows``: every scanning
                pair computes every row's gate (else one pair per row); ``use``: the scan keeps the
                keys at or above these gates (else it takes ``gates``); ``early``: computed before
                the dependency wait (the queries, weights and units must be complete when the launch
                starts); ``verify`` (int32 [2], with ``early`` and ``pdl``): a debug count of gate
                threads whose pre-wait reads of the queries, weights and units differ after the
                wait, then of the launches checked; ``warps`` (4 or 8; None or absent:
                :meth:`k3_gate_warps`): the gate warps (8: both softmax warpgroups, each thread half
                a TMEM lane's columns); ``rms``: the coefficient row has the rms margin's columns
                (floodgate_v3o_analytic.C_RMS, ``FloodgateFusedDecodeFP8.analytic_gate_rms``).
            one_softmax: one softmax warpgroup (warps 0-3) takes every K tile of a unit in order
                instead of two taking them in turn; warps 12-15 then only score in the scan
                (default: ``TRTLLM_FLOODGATE_ONE_SOFTMAX``, off).
            tile_keys: keys per CTA in a K tile, 64 or 32 (default: ``TRTLLM_FLOODGATE_TILE_KEYS``,
                64). 32 applies to selecting launches on the static whole-row plan with in-place
                V and the rope ring (one row per request, no row pairs, row clusters or role
                split); every other launch keeps 64. The K, V and rope rings and the P ring keep
                their bytes and hold twice the stages; a row then has twice the tiles.
            rope_carry: with in-place V and the rope ring, the K loader and the QK warp carry each
                tile's rope stage and the ring's turn in registers instead of dividing the tile
                count by the ring's size at every tile (default: ``TRTLLM_FLOODGATE_ROPE_CARRY``,
                off).
            scan_acc_stages: at most this many scan accumulator stages in tensor memory (default:
                ``TRTLLM_FLOODGATE_SCAN_ACC_STAGES``, 0: all that fit). The index-K ring's stages
                are ``scan_stages`` (``TRTLLM_FLOODGATE_SCAN_STAGES`` overrides it) plus
                ``scan_ring_extra``.
            resident: the scan's and the attention's tensor-memory columns do not overlap (the
                accumulator stages that fit after the attention's: 2 with 32-key tiles, 1 with
                64), and with 32-key tiles neither do their shared-memory bytes: ``scan_stages``
                4 or 6 index-K ring stages without extra ones beside 5 or 3 K stages, each with
                its rope (no rope ring), and a P ring of two stages (see
                ``FloodgateFusedDecodeFP8``). Given gates on the static whole-row plan (the
                launches ``tile_keys`` applies to); default: ``TRTLLM_FLOODGATE_RESIDENT``, off.
            role_layout: the warps take the roles they would have with both pipes running at
                once (the phases still run one after the other), every role on a warp of its
                own: 20 warps per CTA, the scan's loader, MMA issue and list work on the fifth
                warp group, one scoring group on the second softmax warpgroup, no second loader
                or MMA warp; warps 0-11 keep their attention roles and have no scan role. With
                ``resident`` at 32-key tiles and ``one_softmax``, up to 128 scan heads; default:
                ``TRTLLM_FLOODGATE_ROLE_LAYOUT``, off.
            scan_queue: with ``role_layout`` (given gates, no second gates): the fifth warp
                group's fourth warp enqueues each step's kept ids in the CTA's shared-memory
                queue and waits while it is full, the scoring a few steps ahead of it
                (``FloodgateFusedDecodeFP8.Q_*``; the queue a concurrent attention reads);
                default: ``TRTLLM_FLOODGATE_SCAN_QUEUE``, off.
            scan_queue_test: with ``scan_queue``: the V warp reads the queue (a stand-in
                for the concurrent attention) and, with ``progress``, dumps the ids it pops and
                the steps' counts into it (``Q_DUMP*``; at least ``Q_DUMP0 + CTAs *
                Q_DUMP_CTA`` int32); default: ``TRTLLM_FLOODGATE_SCAN_QUEUE_TEST``, off.
            queue_ids: with ``scan_queue``: the ids a CTA's queue holds (512, 1024 or 1536);
                default: ``TRTLLM_FLOODGATE_QUEUE_IDS``, 512.
            k_v_first: with five in-place K stages of 64 keys: the K ring starts in the V
                ring's second half (``FloodgateFusedDecodeFP8.k_v_first``); default:
                ``TRTLLM_FLOODGATE_K_V_FIRST``, off.
            scan_q_v: the scan's query halves in the V ring instead of the K rope buffer
                (launches without extra index-K ring stages); default:
                ``TRTLLM_FLOODGATE_SCAN_Q_V``, off.
            seam: with ``tile_desc`` on static plans of whole rows (given gates, 64-key
                tiles) whose CTA pairs attend equally many rows, or one row or none: a CTA's
                first attention unit starts on its row's first written list entries instead of
                the complete list (``FloodgateFusedDecodeFP8.seam``); default:
                ``TRTLLM_FLOODGATE_SEAM``, off. A launch that also asks for ``seam_early``
                takes the seam form only where that role can run.
            seam_early: with ``seam``, ``k_v_first`` and ``scan_q_v`` (so no extra index-K ring
                stages, ``scan_ring_extra``): the K loader copies that unit's first tile while
                the pair's scan ends (``FloodgateFusedDecodeFP8.seam_early``); where it cannot
                run, the launch drops the seam form too; default:
                ``TRTLLM_FLOODGATE_SEAM_EARLY``, off.
            seam_qk: the QK warp starts its attention with the K loader, once the CTA's scoring
                warps are done, without waiting for the pair's other CTA or the attention's
                start (``FloodgateFusedDecodeFP8.seam_qk``; no sampled gates, the 16-warp
                layout, no row clusters, no stream-K; with ``seam_early`` it does not wait for
                the scoring warps either and issues the primed tile's QK under the scan's end);
                default: ``TRTLLM_FLOODGATE_SEAM_QK``, on.
            seam_tiles: with ``seam``: the most tiles a first unit is primed with; default:
                ``TRTLLM_FLOODGATE_SEAM_TILES``, ``FloodgateFusedDecodeFP8.SEAM_TILES``.

        Returns:
            ``(lists, states)``: each row's selected KV-pool rows (in no particular order),
            ``states[row, 0]``, the keys the row selected (only the first ``k_cap`` are kept),
            and ``states[row, 1]``, its counted pair steps (each CTA counts its items' steps,
            so a finished row has twice its pair steps).
        """
        sample_z = snap_gate_z(sample_z, "sample_z")
        sample_first_z = snap_gate_z(sample_first_z, "sample_first_z")
        assert scan_only ^ attend_only, "Unfused V2 requires exactly one of scan_only or attend_only"
        if scan_only:
            v3_scan_pairs = 0
            v3_scan_share = 0
            stream_k = False
            split_kv = 1
            split_combine = False
            split_combine_defer = False
            split_combine_helpers = False
            cluster_combine = False
            code_warmup = False
            list_v2 = False
            scan_unit_steps = 0
            q_first = False
            q_early = False
            unit_shared = False
            tile_desc = False
            concurrent = False
            resident = False
            seam = False
            seam_early = False
            seam_qk = False
            one_softmax = False
            tile_keys = 64
        t, h, d = q.shape
        rope_args = [0, 0, 0, 0, 0, 0, 0, 0]
        if rope is not None:
            assert not attend_only and q.is_contiguous()
            fused_q, q_pe, latent, cos_sin, rope_kv_lens = rope
            assert fused_q.shape == (t, h, d) and fused_q.is_contiguous()
            assert fused_q.dtype == q_pe.dtype == latent.dtype == torch.bfloat16
            assert q_pe.shape == (t, h, _ROPE) and q_pe.stride(2) == 1
            assert latent.shape[0] == t and latent.shape[1] == d and latent.stride(1) == 1
            assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous()
            assert rope_kv_lens.dtype == torch.int32 and rope_kv_lens.is_contiguous()
            assert rope_kv_lens.shape[0] * rows_per_request >= t
            rope_args = [
                fused_q.data_ptr(), q_pe.data_ptr(), q_pe.stride(0), q_pe.stride(1),
                latent.data_ptr(), latent.stride(0), cos_sin.data_ptr(), rope_kv_lens.data_ptr(),
            ]  # fmt: skip
        rope_args = [
            (cutlass.Int64 if k in (0, 1, 4, 6, 7) else cutlass.Int32)(x)
            for k, x in enumerate(rope_args)
        ]
        if cls._max_clusters is None:
            cls._max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        max_clusters = max_clusters or cls._max_clusters
        assert d == _LATENT + _ROPE and kv_pool.shape[1] == _LATENT + _ROPE
        assert h <= 128 and h % 16 == 0, "up to 128 heads (an MMA tile's rows), a multiple of 16"
        assert t % rows_per_request == 0
        assert mla_block_table.shape[0] * rows_per_request >= t
        assert idx_block_table.shape[0] * rows_per_request >= t
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        if pair_rows is None:
            pair_rows = cls.default_pair_rows(h, rows_per_request, scan_rows, sample_stride)
        if pair_rows:
            assert scan_qn in (2, 4) and 2 * h <= 128, (
                "row pairs need two or four rows scanned together, of <= 64 heads"
            )
        ta, ha = (t // 2, 2 * h) if pair_rows else (t, h)
        longest = max_row_len
        if longest is None:
            longest = idx_block_table.shape[1] * idx_kv.shape[1]
        if list_gates is None:
            list_gates = default_list_gates(longest, t, rows_per_request, idx_q.shape[1])
        list_gates = list_gates and sample_stride > 0 and row_cluster_pairs == 0 and not attend_only
        scan_plan_regs = (
            row_cluster_pairs == 0 and t // scan_qn >= FloodgateFusedDecodeFP8.SCAN_PLAN_REGS_FROM
        )
        # The step's scan plan, planned by its first launch of this shape for the rest (the cache
        # lives for one step: every selecting layer of it sees the same rows' key counts).
        plan = cls._row_buffer("scan_plan_none", 1, (PLAN_WORDS,), torch.int32, q.device)
        scan_plan_given = (
            scan_plan_cache is not None
            and row_cluster_pairs == 0
            and sample_stride > 0
            and not attend_only
        )
        # The analytic / sketch gate's z_L takes the selection's top-k, not the plans' budget below.
        real_topk = topk
        gate_topk = topk if (analytic_gate is not None or sketch_gate is not None) else 0
        if plan_keys:
            # Given gates (or attend-only launches over their lists): the top-k only sizes the
            # plans (stream-K shares per row).
            assert attend_only or (sample_stride == 0 and sample_first == 0)
            topk = plan_keys
        n_tiles = (plan_keys or k_cap) // 128 * (2 if pair_rows else 1)
        assert not cluster_combine or row_cluster_pairs > 0, "the combine runs in row clusters"
        if row_cluster_pairs > 0:
            assert sample_stride > 0 and rows_per_request == 1
            # The grid is one cluster per row (from the row count at run time); the largest
            # row count sizes the split-KV workspace.
            max_clusters = ROW_CLUSTER_ROWS[row_cluster_pairs] * row_cluster_pairs
            assert t <= ROW_CLUSTER_ROWS[row_cluster_pairs], "rows past the clusters that fit"
            if max_row_len is None:
                max_row_len = idx_block_table.shape[1] * idx_kv.shape[1]
            assert attend_only or max_row_len <= ROW_CLUSTER_MAX_LEN[row_cluster_pairs], (
                "rows longer than the clusters' shared memory holds"
            )
            split_kv = row_cluster_pairs
            stream_k = False
        if v3_scan_pairs > 0:
            assert sample_stride == 0 and row_cluster_pairs == 0 and not attend_only
            assert 0 < v3_scan_pairs < max_clusters
            assert 0 <= v3_scan_share < 1000
            # Weighted stream-K shares once there is a row per CTA pair; fewer rows split each
            # row's attention over the pairs (split-KV, the static plan) instead: a stream-K
            # share holds at least one row's plan, so one pair would attend to a whole row.
            stream_k = v3_stream_k if v3_stream_k is not None else ta >= max_clusters
            if stream_k:
                split_kv = None
            if v3_chunk is None:
                v3_chunk = int(os.environ.get("TRTLLM_FLOODGATE_V3_CHUNK", "-3"))
            plan = cls._v3_params(v3_scan_pairs, v3_scan_share, v3_chunk, q.device)
        kept_fits = (
            v3_scan_pairs == 0
            and row_cluster_pairs == 0
            and ta <= 32 * FloodgateFusedDecodeFP8.SK_TABLE_LANE_ROWS
        )
        # Given gates' row pairs: a pair plans 1.5 topk keys, but the union of an offline
        # recipe's gates keeps anything up to the lists' cap, so the planned shares' busiest pair
        # ends long after the others. In the model's block (GLM-5.2 MTP3, cold, recipe spread;
        # with exact gates, nothing to balance, the wait for the scan's last row costs +11 to
        # +17 us everywhere):
        # - lists of 1.5 topk per row: the pairs attend with stream-K over the kept tiles from
        #   two waves on (128 x 8k / 32k -43 / -40 us, 96 x 16k -21, 256 x 8k -29; 64 x 32k:
        #   the wait eats the balance);
        # - lists of topk per row (most unions at their cap, the plan off by a near-constant
        #   factor): only stream-K launches of three waves or more (128 x 8k / 16k / 32k -11 /
        #   -6 / -3, 160 / 192 x 8k -6 / -17; static plans made stream-K lose at 112 x 16k
        #   +11, 256 x 8k +1, and 80 x 32k breaks even).
        kept_auto = False
        if sk_kept is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_SK_KEPT", "auto")
            if mode not in ("auto", "0", "1"):
                raise ValueError(f"TRTLLM_FLOODGATE_SK_KEPT must be auto, 0 or 1, got {mode}")
            sk_kept = mode == "1"
            kept_auto = (
                mode == "auto"
                and pair_rows
                and sample_stride == 0
                and kept_fits
                and split_kv is None
            )
            if kept_auto and k_cap > topk and ta >= 2 * max_clusters:
                sk_kept = True
                if stream_k is None:
                    stream_k = True
        if stream_k is None:
            # Stream-K costs a CTA pair about half a 16-tile row (one more unit, a piece's
            # partial or the combine): use it when the static plan's busiest pairs do at least
            # that much more than the average (8k / 32k sweeps: wins at 80-112 and 160-176
            # rows, loses at 120-144 and 192 on 76 pairs), unless its own busiest pair then runs
            # more units than the static plan's: shares snapped past a row edge start one more
            # row (unpaired rows; DSV, cold, 8k / 16k / 64k at 112 rows +3.6 / +2.3 / +3.7 us,
            # 8k / 16k at 188 +3.5 / +2.9, 8k at 264 +2.5; at 110 / 114 / 186 / 190 it keeps its
            # 1.5 to 4.3 us wins at 16k-32k). Unpaired MTP rows past 8 waves lose
            # (DSV MTP3 at 768-1024 rows: +12 to +22 us cold), while one-row requests at 10 waves
            # and paired rows at 5 still win. Attend-only launches (every role works out its share
            # at the start, which a selecting launch does during its scan; the shares' tiles run
            # 5-10% slower) take it only for a short second wave (GLM shared layers, cold, per
            # layer: paired rows at 1.05 waves -3 to -4 us, at 1.32-2.2 waves static -0.2 to
            # -18 us; one-row requests at 1.32 waves -0.3 to -0.9 us, at 1.45 static -1 to -2 us).
            rows = ta / max_clusters
            if attend_only:
                ask = os.environ.get("TRTLLM_FLOODGATE_ATTEND_SK", "auto")
                if ask == "0":
                    stream_k = False
                elif ask in ("1", "kept"):
                    stream_k = split_kv is None and ta > max_clusters
                    if ask == "kept" and stream_k and kept_fits:
                        sk_kept = True
                else:
                    # With single-warp sk_pre in SMEM, stream-K wins whenever the static plan's
                    # wave gap >= 0.5 and stream-K does not increase max units per pair (e.g.
                    # 80-112 and 256 rows on 76 pairs); zero-wait sk_kept avoids plan/kept mismatch.
                    stream_k = (
                        split_kv is None
                        and ta > max_clusters
                        and math.ceil(rows) - rows >= 0.5
                        and not (rows_per_request > 1 and not pair_rows and rows > 8)
                        and (
                            pair_rows
                            or FloodgateFusedDecodeFP8.sk_max_units(
                                ta,
                                max_clusters,
                                FloodgateFusedDecodeFP8.sk_plan_max(
                                    real_topk if kept_fits else topk, False, n_tiles
                                ),
                            )
                            <= math.ceil(rows)
                        )
                    )
                    if (
                        stream_k
                        and kept_fits
                        and os.environ.get("TRTLLM_FLOODGATE_SK_KEPT", "auto") == "auto"
                    ):
                        sk_kept = True
            else:
                stream_k = (
                    split_kv is None
                    and ta > max_clusters
                    and math.ceil(rows) - rows >= 0.5
                    and not (rows_per_request > 1 and not pair_rows and rows > 8)
                    and (
                        pair_rows
                        or FloodgateFusedDecodeFP8.sk_max_units(
                            ta,
                            max_clusters,
                            FloodgateFusedDecodeFP8.sk_plan_max(topk, False, n_tiles),
                        )
                        <= math.ceil(rows)
                    )
                )
                if pair_qn4_static is None:
                    pair_qn4_static = os.environ.get("TRTLLM_FLOODGATE_PAIR_QN4_STATIC", "1") == "1"
                if (
                    pair_qn4_static
                    and pair_rows
                    and scan_qn == 4
                    and sample_stride == 0
                    and rows > PAIR_QN4_STREAM_K_MAX_WAVES
                ):
                    # Given-gate row pairs scanned four rows at a time take the static plan past
                    # a short second wave (GLM-5.2 MTP3, cold, real key positions: static 1.4-18
                    # us faster at 56-232 requests x 8k-32k, exact or the recipe's spread, but
                    # +1.6 / +2.1 at 80 x 8k / 32k exact; at 40-48 requests stream-K up to 5.4
                    # us faster, static at most 0.9).
                    stream_k = False
                if scan_unit_steps is None:
                    scan_unit_steps = cls._scan_unit_steps(
                        rows_per_request, pair_rows, ta, max_clusters
                    )
                if (
                    stream_k
                    and scan_unit_steps > 0
                    and sample_stride == 0
                    and row_cluster_pairs == 0
                    and v3_scan_pairs == 0
                    and scan_qn == 1
                    and rows_per_request == 1
                    and not pair_rows
                ):
                    # Whole-row units with weighted scan slices instead, where the pairs that
                    # attend a row fewer can take at least ``SCAN_UNIT_STATIC_STEPS`` extra steps
                    # each, or 3/4 of a smaller ``scan_unit_steps`` (rows of the longest length:
                    # the first ``ta % max_clusters`` rows must fit the shorter slices;
                    # --bench-model 160 / 176 x 8k -5 / -8 us against stream-K, 96 x 8k +1 with
                    # 11 extra steps). Not where the rows exceed the pairs by at most one pair in
                    # ``STREAM_K_FEW_SECOND_ROWS``: those few pairs attend their second row after
                    # every other pair is done, and the test above reads the longest row, which
                    # a captured CUDA graph holds at the configured maximum whatever the step's
                    # rows are (model's block, cold, V3-O with in-kernel gates, rows of 8k under
                    # a graph of 163840 tokens, stream-K against the static plan on 76 pairs:
                    # DSV MTP0 80 / 88 / 96 rows -7.3 / -2.6 / -0.2 us, 80 rows of 32k -6.1;
                    # GLM-5.2 80 / 88 rows -7.8 / -5.3).
                    n = (-(-longest // 128) + 1) // 2
                    r = ta % max_clusters
                    cap = n * (ta - max_clusters)
                    need = min(4 * SCAN_UNIT_STATIC_STEPS, 3 * scan_unit_steps)
                    few = STREAM_K_FEW_SECOND_ROWS * (ta - max_clusters) <= max_clusters
                    stream_k = few or 4 * cap < need * (max_clusters - r)
        if split_combine_64 is None:
            split_combine_64 = os.environ.get("TRTLLM_FLOODGATE_SC_64", "1") == "1"
        # Attention rows whose splits may combine in the kernel: 128 heads, or 64 (the second CTA
        # of each pair pads).
        combine_heads = ha > 64 or (bool(split_combine_64) and ha == 64)
        if stream_k:
            split_kv = 1
        elif split_kv is None:
            # At least 4 tiles per split: shorter splits only add combine work (cold sweeps, few
            # rows: 4 splits of 16 tiles and 8 of paired rows' 32 beat finer splits by up to 3 us).
            # Unpaired rows of 129-256 heads in all take 3 (GLM 4 rows: -0.7 to -1.9 us).
            min_tiles = 3 if not pair_rows and 128 < ta * ha <= 256 else 4
            splits = min(max_clusters // ta, 32, n_tiles // min_tiles)
            if (
                v3_scan_pairs > 0
                and splits == 3
                and max_clusters // ta == 3
                and combine_heads
                and os.environ.get("TRTLLM_FLOODGATE_V3_TWO_SPLITS", "1") == "1"
            ):
                # The role split's rows that 3 splits per row fill the CTA pairs with take 2,
                # combined in tensor memory (``split_combine_tmem``; sweep.py, cold, DSV MTP0 20-25
                # rows x 8k-128k -0.8 to -2.2 us, GLM MTP0 20-24 rows x 16k-128k -0.5 to -0.8; at
                # 17-19 rows 4 splits stay ahead of 2).
                splits = 2
            if (
                combine_heads
                and ta * FloodgateFusedDecodeFP8.SC_MAX_SPLITS <= max_clusters
                and row_cluster_pairs == 0
                and not cluster_combine
            ):
                # Up to 6 attention rows: splits combined in the kernel (``split_combine``) pay
                # down to 2 tiles each (cold sweeps, DSV s8: 1 x 32k / 1 x 128k 12 splits -1.6 /
                # -1.5 us against 6; 2-6 rows x 8k-128k 0 to -1.9 us).
                splits = max(
                    splits,
                    min(max_clusters // ta, FloodgateFusedDecodeFP8.SC_MAX_SPLITS, n_tiles // 2),
                )
            if pair_rows:
                # ``PAIR_MAX_SPLITS`` from two attention rows (``TRTLLM_FLOODGATE_PAIR_MAX_SPLITS``
                # N: at most N for any row pairs, 0: no cap).
                env = os.environ.get("TRTLLM_FLOODGATE_PAIR_MAX_SPLITS")
                if env is not None:
                    pair_max = int(env)
                else:
                    pair_max = PAIR_MAX_SPLITS if ta >= 2 else 0
                if pair_max > 0:
                    splits = min(splits, pair_max)
            per_split = math.ceil(n_tiles / max(1, splits))
            split_kv = math.ceil(n_tiles / per_split)
        assert p_exp_offset >= 0 and p_exp_offset + rescale_threshold <= math.log2(448), (
            "P up to 2 ** (p_exp_offset + rescale_threshold) must fit FP8"
        )
        if kv_inplace is None:
            env = os.environ.get("TRTLLM_FLOODGATE_KV_INPLACE")
            # K3 splits of at most 2 tiles (DSV up to 6 rows, combined in the kernel) attend
            # faster with the V exchange through DSMEM (model block, cold, DSV 1-6 rows and MTP3
            # single requests x 8k-128k: -0.2 to -1.0 us); 4-tile splits break even, and longer
            # units gain in place (8-tile splits 1.6 us, whole rows 5 to 12). Row clusters and V3
            # keep it in place.
            short_splits = n_tiles <= 2 * split_kv and row_cluster_pairs == 0 and v3_scan_pairs == 0
            kv_inplace = env == "1" if env is not None else not short_splits
        kv_inplace = bool(kv_inplace) and not (v_gather or split_k_loader)
        if umma_ptx is None:
            # In-place V needs the PTX issue; with the V exchange through DSMEM, one cute.gemm
            # per MMA was 1-3% faster in these cold sweeps.
            umma_ptx = kv_inplace or not (
                h == 128 and ((rows_per_request == 1 and 2 <= split_kv <= 3) or ta >= 512)
            )
        kv_inplace = kv_inplace and bool(umma_ptx)
        if kv_stages is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_KV_STAGES", "auto")
            # Five stages where units are whole rows (static or stream-K); split rows have short
            # units, where the deeper ring only adds start-up work.
            kv_stages = (5 if split_kv == 1 else 4) if mode == "auto" else int(mode)
        # The splits combine in the kernel (128 heads per attention row, or 64 with
        # ``split_combine_64``). Row clusters of up to 2 rows keep K2's reduction (cold, DSV rc8
        # 1 / 2 rows: -1.8 / -0.7 us; 4 rows: +1.5 to +2.2).
        can_combine = (
            split_kv > 1
            and combine_heads
            and (row_cluster_pairs == 0 or t > 2)
            and not stream_k
            and not cluster_combine
            and ta * split_kv <= max_clusters
            and split_kv <= FloodgateFusedDecodeFP8.SC_MAX_SPLITS
        )
        split_combine = can_combine if split_combine is None else (split_combine and can_combine)
        if split_combine_tmem is None:
            split_combine_tmem = os.environ.get("TRTLLM_FLOODGATE_SC_TMEM", "1") == "1"
        split_combine_tmem = bool(split_combine_tmem) and split_combine and split_kv == 2
        if split_combine_lean is None:
            split_combine_lean = os.environ.get("TRTLLM_FLOODGATE_SC_LEAN", "1") == "1"
        split_combine_lean = bool(split_combine_lean) and split_combine
        # CTAs without an attention unit, and the helpers' tasks: per attention row one per
        # 16-dim chunk of 32 heads of each CTA parity.
        idle_ctas = 2 * max_clusters - 2 * ta * split_kv
        helper_tasks = ta * (2 if ha > 64 else 1) * (_LATENT // 16) * 2
        # The helpers with the role split too (its units take the first pairs, as K3's).
        sc_helpers_v3 = os.environ.get("TRTLLM_FLOODGATE_SC_HELPERS_V3", "1") == "1"
        mode = os.environ.get("TRTLLM_FLOODGATE_SCAN_EVICT_FIRST", "auto")
        scan_evict_min_keys = 0
        if mode == "auto":
            # Few rows, or up to SCAN_EVICT_FIRST_MAX_ROWS rows whose scan covers at least
            # SCAN_EVICT_FIRST_MIN_KEYS keys (the stream outgrows L2): the keys are the step's
            # lengths, so the loader adds them up at run time (a captured graph's lengths vary).
            scan_evict_first = t <= SCAN_EVICT_FIRST_MAX_ROWS
            if t > SCAN_EVICT_FIRST_FEW_ROWS:
                scan_evict_min_keys = SCAN_EVICT_FIRST_MIN_KEYS
            if (
                not scan_evict_first
                and os.environ.get("TRTLLM_FLOODGATE_SCAN_EVICT_FIRST_LARGE", "1") == "1"
            ):
                # Past them: launches of at least SCAN_EVICT_FIRST_LARGE_ROWS rows of up to
                # SCAN_EVICT_FIRST_LARGE_HEADS heads or of one row per request, whatever their
                # lengths: the launch's shape is fixed in a captured graph, and the loader's
                # run-time key check would delay the scan's first loads.
                scan_evict_first = t >= SCAN_EVICT_FIRST_LARGE_ROWS and (
                    h <= SCAN_EVICT_FIRST_LARGE_HEADS or rows_per_request == 1
                )
                if scan_evict_first:
                    scan_evict_min_keys = 0
        else:
            scan_evict_first = mode == "1"
        # Only where every index-K page is read once (each request's rows scanned together).
        scan_evict_first = scan_evict_first and not attend_only and scan_qn == rows_per_request
        if split_combine_helpers is None:
            env = os.environ.get("TRTLLM_FLOODGATE_SC_HELPERS")
            if env is None:
                split_combine_helpers = helper_tasks <= SC_HELPERS_MAX_TASKS_PER_CTA * idle_ctas
            else:
                split_combine_helpers = env == "1"
        # Attend-only launches combine with helpers given their epoch (``attend_epoch``: the
        # launch's index among its group's attend-only launches, from 1; see
        # FloodgateFusedDecodeFP8.SC_HELPER_ALT_WORD), unless TRTLLM_FLOODGATE_ATTEND_HELPERS=0.
        # Model's block (sweep.py --shared 3, cold, GLM-5.2 groups, fused shared layers without
        # row clusters, us per shared layer, helpers on - off): MTP0 1 x 16k / 32k -1.8 / -1.8,
        # 4 x 16k / 32k -1.5 / -1.3, 8 x 16k -1.7.
        if attend_helpers is None:
            attend_helpers = os.environ.get("TRTLLM_FLOODGATE_ATTEND_HELPERS", "1") == "1"
        attend_helpers = bool(attend_helpers) and attend_only and attend_epoch > 0
        split_combine_defer = (
            bool(split_combine_defer)
            and split_combine_lean
            and not split_combine_tmem
            and row_cluster_pairs == 0
        )
        split_combine_helpers = (
            bool(split_combine_helpers)
            and not split_combine_defer
            and split_combine_lean
            and not split_combine_tmem
            and (not attend_only or attend_helpers)
            and (v3_scan_pairs == 0 or sc_helpers_v3)
            and row_cluster_pairs == 0
            and idle_ctas >= SC_HELPERS_MIN_IDLE
        )
        attend_helpers = attend_helpers and split_combine_helpers
        # Attend-only launches poll their first rows and load their first list entries before the
        # dependency wait (``attend_early``, see attend_early_enabled).
        if attend_early is None:
            attend_early = attend_early_enabled()
        attend_early = bool(attend_early) and attend_only and row_cluster_pairs == 0 and pdl
        if attend_q_early is None:
            attend_q_early = False
        attend_q_early = (
            bool(attend_q_early)
            and attend_only
            and pdl
            and not attend_early
            and row_cluster_pairs == 0
            and not (stream_k and sk_kept)
        )
        if attend_helpers:
            plan = cls._attend_params(attend_epoch % 2, q.device)
        if sc_helper_group is None:
            env = os.environ.get("TRTLLM_FLOODGATE_SC_HELPER_GROUP")
            if env:
                sc_helper_group = int(env)
            elif split_kv <= SC_HELPER_GROUP:
                sc_helper_group = SC_HELPER_GROUP
            else:
                sc_helper_group = FloodgateFusedDecodeFP8.SC_MAX_SPLITS
        sc_helper_group = min(max(sc_helper_group, 1), FloodgateFusedDecodeFP8.SC_MAX_SPLITS)
        if list_tile_checks is None:
            list_tile_checks = os.environ.get("TRTLLM_FLOODGATE_LIST_TILE_CHECKS", "1") == "1"
        list_tile_checks = bool(list_tile_checks)
        if code_warmup is None:
            code_warmup = cls._code_warmup_default(t, rows_per_request, sample_stride)
        code_warmup = (
            bool(code_warmup)
            and split_combine_lean
            and not split_combine_tmem
            and v3_scan_pairs == 0
            and not stream_k
            and not v_gather
            and not split_k_loader
            and row_cluster_pairs == 0
            and not attend_only
            and ta * split_kv < max_clusters
        )
        if scan_plan_given:
            # A warm-up pair scans nothing: the plan covers the other pairs.
            plan = cls._planned(
                scan_plan_cache,
                ctx_lens,
                t,
                scan_qn,
                max_clusters - int(code_warmup),
                idx_block_table,
                rows_per_request,
                idx_kv.shape[1],
            )
        if list_spin is None:
            list_spin = int(os.environ.get("TRTLLM_FLOODGATE_LIST_SPIN", "0"))
        list_spin = list_spin if sample_stride == 0 and not attend_only else -1
        if sk_share_regs is None:
            sk_share_regs = os.environ.get("TRTLLM_FLOODGATE_SK_SHARE_REGS", "1") == "1"
        sk_share_regs = bool(sk_share_regs) and stream_k and (attend_only or sample_stride == 0)
        if kept_auto and k_cap <= topk and stream_k and ta >= 3 * max_clusters:
            sk_kept = True
        sk_kept = bool(sk_kept) and stream_k and kept_fits
        if scan_newest_first is None:
            scan_newest_first = os.environ.get("TRTLLM_FLOODGATE_SCAN_NEWEST_FIRST", "1") == "1"
        scan_newest_first = (
            bool(scan_newest_first)
            and sample_stride == 0
            and v3_scan_pairs == 0
            and row_cluster_pairs == 0
            and not attend_only
        )
        if pair_mask_fold is None:
            pair_mask_fold = os.environ.get("TRTLLM_FLOODGATE_PAIR_MASK_FOLD", "1") == "1"
        pair_mask_fold = bool(pair_mask_fold) and pair_rows
        if scan_unit_steps is None:
            scan_unit_steps = cls._scan_unit_steps(rows_per_request, pair_rows, ta, max_clusters)
        if not (
            sample_stride == 0
            and not stream_k
            and split_kv == 1
            and not attend_only
            and row_cluster_pairs == 0
            and v3_scan_pairs == 0
        ):
            scan_unit_steps = 0
        if scan_head is None:
            scan_head = os.environ.get("TRTLLM_FLOODGATE_SCAN_HEAD", "1") == "1"
        scan_head = bool(scan_head)
        if q_first is None:
            q_first = os.environ.get("TRTLLM_FLOODGATE_Q_FIRST", "1") == "1"
        # Whole-row static plans only: with splits (few rows) the earlier Q loads cost up to
        # +1.1 us (1 x 8k s8, 32 x 128k split 2), and stream-K is unchanged.
        q_first = bool(q_first) and row_cluster_pairs == 0 and not stream_k and split_kv == 1
        if one_softmax is None:
            one_softmax = os.environ.get("TRTLLM_FLOODGATE_ONE_SOFTMAX", "0") == "1"
        one_softmax = bool(one_softmax)
        if tile_keys is None:
            tile_keys = int(os.environ.get("TRTLLM_FLOODGATE_TILE_KEYS", "64"))
        assert tile_keys in (32, 64), tile_keys
        if not (
            kv_inplace
            and kv_stages == 5
            and split_kv == 1
            and not stream_k
            and not attend_only
            and not pair_rows
            and row_cluster_pairs == 0
            and v3_scan_pairs == 0
        ):
            tile_keys = 64
        if rope_carry is None:
            rope_carry = os.environ.get("TRTLLM_FLOODGATE_ROPE_CARRY", "0") == "1"
        rope_carry = bool(rope_carry) and kv_inplace and kv_stages == 5
        if scan_acc_stages is None:
            scan_acc_stages = int(os.environ.get("TRTLLM_FLOODGATE_SCAN_ACC_STAGES", "0"))
        if os.environ.get("TRTLLM_FLOODGATE_SCAN_STAGES"):
            scan_stages = int(os.environ["TRTLLM_FLOODGATE_SCAN_STAGES"])
        if resident is None:
            resident = os.environ.get("TRTLLM_FLOODGATE_RESIDENT", "0") == "1"
        resident = (
            bool(resident)
            and kv_inplace
            and kv_stages == 5
            and split_kv == 1
            and not stream_k
            and not attend_only
            and not pair_rows
            and row_cluster_pairs == 0
            and v3_scan_pairs == 0
            and sample_stride == 0
            and sample_first == 0
            and analytic_gate is None
            and sketch_gate is None
        )
        if resident and tile_keys == 32:
            # (The index-K ring's stages are the K latent buffer's first slots only.)
            scan_ring_extra = 0
        # (What this launch runs with: read by the tests.)
        cls.switches = dict(
            one_softmax=one_softmax,
            tile_keys=tile_keys,
            rope_carry=rope_carry,
            resident=resident,
            scan_stages=scan_stages,
            scan_acc_stages=scan_acc_stages,
        )
        if split_combine_compact is None:
            split_combine_compact = os.environ.get("TRTLLM_FLOODGATE_SC_COMPACT", "1") == "1"
        sc_compact = bool(split_combine_compact) and split_combine_tmem
        ws = None
        if stream_k:
            # Partial outputs and LSEs of two slots per CTA pair (fp32, 128 heads), zeroed once:
            # the combine reads an empty piece's partial (weight 0), which must be finite.
            # Slots hold a whole MMA tile's 128 rows whatever the head count.
            ws_key = ("stream_k", q.device, max_clusters)
            if ws_key not in cls._consts:
                cls._consts[ws_key] = torch.zeros(
                    2 * max_clusters * 128 * (_LATENT + 1) * 4, dtype=torch.uint8, device=q.device
                )
            ws = cls._consts[ws_key]
        elif split_kv > 1 and not cluster_combine:
            need = FloodgateFusedDecodeFP8.get_workspace_size(
                ha, 1, _LATENT, ta, split_kv, cutlass.Float32
            )
            if workspace is None or workspace.numel() < need:
                # One buffer per device for every row count (a captured call allocates nothing):
                # the default split_kv keeps rows x splits within the CTA pairs.
                size = FloodgateFusedDecodeFP8.get_workspace_size(
                    ha, 1, _LATENT, 1, max(max_clusters, 2), cutlass.Float32
                )
                # Keyed by its size: calls with another max_clusters (row clusters) must not reuse
                # a smaller buffer, and a captured graph's buffer is never freed.
                ws_key = ("split_kv", max(need, size), q.device)
                if ws_key not in cls._consts:
                    cls._consts[ws_key] = torch.empty(
                        max(need, size), dtype=torch.uint8, device=q.device
                    )
                workspace = cls._consts[ws_key]
            assert workspace.numel() >= need
            ws = workspace[:need]
        cls.deferred_split = None
        if split_combine_defer:
            # The partials (bf16) from byte 0, the LSEs after acc_o's fp32 extent.
            cls.deferred_split = SimpleNamespace(
                workspace=ws, split_kv=split_kv, rows=t, heads=h,
                slot_heads=64 if pair_rows else 128,
                lse_off=ta * max(ha, 128) * split_kv * _LATENT * 4,
            )  # fmt: skip
        if attend_only:
            assert lists is not None and lists.shape == (t, k_cap), "attend_only reuses lists"
            assert states is not None and states.shape == (t, STATE_WORDS)
        if (
            lists is None
            or states is None
            or lists.shape != (t, k_cap)
            or states.shape != (t, STATE_WORDS)
        ):
            lists, states = cls.scratch(t, k_cap, q.device)
        list_v2 = (
            list_v2
            and sample_stride == 0
            and gates is not None
            and row_cluster_pairs == 0
            and not attend_only
            and t <= cls.LIST_V2_MAX_ROWS
            and (
                v3_scan_pairs == 0
                or (
                    sample_first == 0
                    and t <= cls.LIST_V2_SPLIT_MAX_ROWS
                    and os.environ.get("TRTLLM_FLOODGATE_LIST_V2_SPLIT", "1") == "1"
                )
            )
        )
        list_tile_checks = list_tile_checks and list_v2
        if not (states_cleared or attend_only):
            states.zero_()
            if list_v2:
                lists.fill_(-1)
        if sample_first > 0:
            assert v3_scan_pairs > 0, "sample-first gates run with the role split"
            if gates is None:
                gates = cls._row_buffer("gates", t, (), torch.float32, q.device)
        assert sample_block in (1, 16), sample_block
        if sample_stride == 0:
            sample_block = 16
        if sample_stride > 0 or sample_first > 0:
            # Every key's (sample-first: every sample key's) fp16 score, at its position.
            scores = cls.scores_buffer(
                t, idx_block_table.shape[1] * idx_kv.shape[1], q.device, sample_stride, sample_block
            )
            if gates is None:
                gates = cls._row_buffer("gates", t, (), torch.float32, q.device)
        elif gates is None:
            assert attend_only, "gates required when sample_stride == 0 and not attend_only"
            gates = cls._row_buffer("gates", t, (), torch.float32, q.device)
        elif gates.stride(0) != 1:
            # A one-row view (e.g. a column of a [1, k] tensor) keeps its parent's stride.
            gates = torch.empty_like(gates, memory_format=torch.contiguous_format).copy_(gates)
        trace_progress = progress is not None and not timing
        trace_timing = progress is not None and timing
        # Per-tile stamps of CTA trace_cta in progress rows 3000 + (32 words per tile) / 8 and
        # per-row events (``_row_event``): an opt-in with timing (lane-0 stores in every warp's
        # tile loop; a buffer of >= 3520 rows).
        trace_tiles = trace_timing and trace_tiles
        trace_cta = trace_cta if trace_tiles else 0
        if trace_tiles:
            trace_rows = (
                FloodgateFusedDecodeFP8.ROW_EVENT_BASE + FloodgateFusedDecodeFP8.ROW_EVENT_ROWS
            )
            if v3_scan_pairs > 0:
                trace_rows = (
                    FloodgateFusedDecodeFP8.V3_STAMP_BASE
                    + 20 * FloodgateFusedDecodeFP8.V3_STAMP_EVENTS
                )
            assert progress.shape[0] * progress.shape[1] >= trace_rows * 8, "tile trace rows"
        # Every CTA's units and scan roles' ends too when the buffer holds them, with the list
        # batches past them (``trace_units``).
        unit_rows = (
            FloodgateFusedDecodeFP8.LBATCH_UNITS_BASE + 4 * FloodgateFusedDecodeFP8.LBATCH_ROWS
        )
        trace_units = trace_tiles and progress.shape[0] * progress.shape[1] >= unit_rows * 8
        # ... and the tile trace's extension events when it also holds their block.
        ext_words = 3000 * 8 + FloodgateFusedDecodeFP8.TILE_TRACE_EXT_WORDS + 64 * 32
        trace_tiles_ext = trace_tiles and progress.shape[0] * progress.shape[1] >= ext_words
        refresh = refresh_budget > 0
        refresh_args = [None, None]
        if refresh:
            assert sample_stride == 0 and sample_first == 0 and gates is not None, "given gates"
            assert row_cluster_pairs == 0 and not attend_only
            if refresh_scale is None:
                assert refresh_range > 0, "refresh: a bin scale per row or one range"
                refresh_scale = cls._row_buffer("refresh_scale", t, (), torch.float32, q.device)
                # Filled only when the range changes (a captured call adds no fill).
                value = FloodgateFusedDecodeFP8.REFRESH_BINS / refresh_range
                key = (refresh_scale.data_ptr(), t)
                if cls._refresh_values.get(key) != value:
                    refresh_scale.fill_(value)
                    cls._refresh_values[key] = value
            assert refresh_scale.shape == (t,) and refresh_scale.dtype == torch.float32
            refresh_args = [refresh_scale, cutlass.Int32(refresh_budget)]
        gate_counts = gates2 is not None
        if gate_counts:
            assert sample_stride == 0 and sample_first == 0 and gates is not None, "given gates"
            assert row_cluster_pairs == 0 and not attend_only and not refresh
            assert gates2.shape == (t,) and gates2.dtype == torch.float32
            if gates2.stride(0) != 1:
                gates2 = torch.empty_like(gates2, memory_format=torch.contiguous_format).copy_(
                    gates2
                )
        if q.device not in cls._consts:
            cls._consts[q.device] = torch.zeros(1, 8, dtype=torch.int32, device=q.device)
        if progress is None:
            progress = cls._consts[q.device]
        else:
            progress.zero_()
        if sample_stride == 0 and sample_first == 0:
            unused_key = ("scores", q.device)
            if unused_key not in cls._consts:
                cls._consts[unused_key] = torch.zeros(1, 8, dtype=torch.float16, device=q.device)
            scores = cls._consts[unused_key]
        # Attention rows: query rows, or row pairs (the pair's heads, adjacent in q / out).
        q4 = q.view(ta, 1, ha, d)
        q_latent = q4[..., :_LATENT].permute(2, 3, 1, 0)
        q_rope = q4[..., _LATENT:].permute(2, 3, 1, 0)
        o4 = out.view(ta, 1, ha, _LATENT).permute(2, 3, 1, 0)
        # Unused output LSEs, and the keys each row attends to (written by the kernel for the
        # split-KV reduction).
        lse = cls._row_buffer("lse", ta, (1, ha), torch.float32, q.device).permute(2, 1, 0)
        cache_seqs = cls._row_buffer("cache_seqs", ta, (), torch.int32, q.device)
        # A pair's union list is its first row's (sel only gives the kernel the row count).
        sel = lists[::2].t() if pair_rows else lists.t()
        # A pair attends over keys its second (longer) row may see.
        attn_lens = ctx_lens[1::2] if pair_rows else ctx_lens
        idx_heads = idx_q.shape[1]
        idx_q3 = (
            idx_q.view(torch.uint8)
            .reshape(t // scan_qn, scan_qn * idx_heads, idx_q.shape[2])
            .permute(1, 2, 0)
        )
        # Pass fp16 head weights to avoid a cast per call.
        idx_w2 = idx_w.reshape(t, idx_heads)
        if idx_w2.dtype != torch.float16:
            idx_w2 = idx_w2.to(torch.float16)
        idx_w2 = idx_w2.reshape(t // scan_qn, scan_qn * idx_heads).t()
        idx_kv2 = idx_kv.reshape(idx_kv.shape[0], -1)
        gate_in = [None] * 14
        assert not (analytic_gate is not None and sketch_gate is not None), "analytic_gate and sketch_gate are mutually exclusive"
        sketch_keys = 256
        if sketch_gate is not None:
            sk = sketch_gate
            assert sample_stride == 0 and sample_first == 0 and gates is not None, "given gates"
            assert row_cluster_pairs == 0 and not attend_only
            assert sk.sk_k.dim() == 3 and sk.sk_k.shape[2] == 128
            n_rec, sketch_keys = sk.sk_k.shape[0], sk.sk_k.shape[1]
            assert sketch_keys >= 256 and sketch_keys % 256 == 0
            assert sk.sk_sc.shape == (n_rec, sketch_keys) and sk.sk_sc.dtype == torch.float32
            assert sk.hist.shape[0] == n_rec and sk.hist.dtype == torch.float32
            assert sk.nf.shape == (n_rec,) and sk.nf.dtype == torch.int32
            assert sk.slots.dtype == torch.int32 and sk.slots.shape[0] * rows_per_request >= t
            out2 = getattr(sk, "out2", None)
            if out2 is not None:
                assert out2.dtype == torch.float32 and out2.shape[0] >= t
            assert sk.rows.dtype == torch.float32 and sk.rows.shape[0] >= t
            assert sk.out.dtype == torch.float32 and sk.out.shape[0] >= t
            if getattr(sk, "use", False) and getattr(sk, "all_rows", False):
                assert t <= FloodgateFusedDecodeFP8.GATE_SLOTS, "every row per pair: 16 rows"
            w16 = idx_w.reshape(t, idx_heads)
            if w16.dtype != torch.float16:
                w16 = w16.to(torch.float16)
            sk_k2 = sk.sk_k.view(torch.uint8).reshape(n_rec * sketch_keys, 128)
            gate_in = [
                sk_k2,
                sk_k2,
                w16,
                sk.sk_sc,
                sk.hist,
                sk.nf,
                sk.slots,
                None,
                None,
                sk.rows,
                sk.out,
                out2,
                None,
                cutlass.Int32(sk.rec_base),
            ]
        if analytic_gate is not None:
            ag = analytic_gate
            assert sample_stride == 0 and sample_first == 0 and gates is not None, "given gates"
            assert row_cluster_pairs == 0 and not attend_only
            assert ag.sig.dtype == torch.bfloat16 and ag.sig.dim() == 2 and ag.sig.shape[1] == 128
            n_rec = ag.sig.shape[0] // 128
            assert ag.mu.shape == (n_rec, 128) and ag.mu.dtype == torch.float32
            assert ag.hist.shape[0] == n_rec and ag.hist.dtype == torch.float32
            assert ag.nf.shape == (n_rec,) and ag.nf.dtype == torch.int32
            assert ag.slots.dtype == torch.int32 and ag.slots.shape[0] * rows_per_request >= t
            assert ag.coef.dtype == torch.float32 and ag.coef.shape[0] >= (
                FloodgateFusedDecodeFP8.GATE_RMS_COEFS
                if getattr(ag, "rms", False)
                else FloodgateFusedDecodeFP8.GATE_COEFS
            ), "floodgate_v3o_analytic's coefficient row (C_* columns)"
            out2 = getattr(ag, "out2", None)
            if out2 is not None:
                assert out2.dtype == torch.float32 and out2.shape[0] >= t
            assert ag.unit.dtype == torch.float32 and ag.unit.shape[0] >= t
            assert ag.rows.dtype == torch.float32 and ag.rows.shape[0] >= t
            assert ag.out.dtype == torch.float32 and ag.out.shape[0] >= t
            assert idx_q.is_contiguous(), "the gate reads each row's queries at row * heads * 128"
            if getattr(ag, "use", False) and getattr(ag, "all_rows", False):
                assert t <= FloodgateFusedDecodeFP8.GATE_SLOTS, "every row per pair: 16 rows"
            w16 = idx_w.reshape(t, idx_heads)
            if w16.dtype != torch.float16:
                w16 = w16.to(torch.float16)
            verify = getattr(ag, "verify", None)
            if verify is not None:
                assert getattr(ag, "early", False), "verify: early mode's check"
                assert pdl, "verify: the check runs at the dependency wait (pdl)"
                assert verify.dtype == torch.int32 and verify.numel() >= 2
            gate_in = [
                ag.sig, idx_q.view(torch.uint8).reshape(t, idx_heads * idx_q.shape[2]), w16, ag.mu,
                ag.hist, ag.nf, ag.slots, ag.coef, ag.unit, ag.rows, ag.out, out2, verify,
                cutlass.Int32(ag.rec_base),
            ]  # fmt: skip
        # Static 4-row-scan plans without row pairs at up to two units per CTA pair: the K loader
        # issues each unit's Q (the QK warp leaves the longer scan well after the early K loader
        # starts, and with few units that costs more than the QK warp's Q saves at a boundary;
        # DSV MTP3 128 rows at 32k / 64k: +0.8 / +1.1 us cold, 512 rows: -4 to -15 us).
        q_by_k_loader = scan_qn == 4 and not pair_rows and not stream_k and ta <= 2 * max_clusters
        # Given gates' one-row scans of up to Q_EARLY_MAX_ROWS attention rows: the K loader also
        # issues the first unit's Q, before it polls the unit's row (``q_early``), as the QK warp
        # cannot (see Q_EARLY_MAX_ROWS).
        early_rows = (
            sample_stride == 0
            and scan_qn == 1
            and not pair_rows
            and not stream_k
            and row_cluster_pairs == 0
            and not attend_only
            and ta <= Q_EARLY_MAX_ROWS
        )
        if q_early is None:
            q_early = os.environ.get("TRTLLM_FLOODGATE_Q_EARLY", "1") == "1"
        q_early = bool(q_early) and early_rows
        q_by_k_loader = q_by_k_loader or q_early
        # Unaggregated sample adds with four-row scans (their sample warp aggregates four rows'
        # adds) or from SAMPLE_LANE_ADDS_FROM scan rows x sample_stride on.
        sample_lane_adds = sample_stride > 0 and (
            scan_qn >= 4 or (t // scan_qn) * sample_stride >= SAMPLE_LANE_ADDS_FROM
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        out_dtype = cutlass.BFloat16 if out.dtype == torch.bfloat16 else cutlass.Float16
        # Long scans with given gates take three extra ring stages and the PTX loader they need:
        # a CTA pair's in-order ring stalls behind single late pages; the deeper ring rides them
        # out (model's block, cold, DSV MTP0: -1.4 to -3.5 us from ~100 pair steps per pair, 128
        # x 16k / 256 x 8k up; +0.4 to +1.0 at 8 x 32k, 96 x 8k, 160 x 8k).
        pair_steps = (t // scan_qn) * ((-(-longest // 128) + 1) // 2) // max_clusters
        deep_ring = (
            sample_stride == 0
            and not attend_only
            and row_cluster_pairs == 0
            and pair_steps >= SCAN_RING_EXTRA_FROM_STEPS
        )
        if scan_loader_ptx is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_SCAN_LOADER_PTX", "auto")
            scan_loader_ptx = mode == "1" or (mode == "auto" and (deep_ring or (scan_only and sample_stride == 0 and scan_qn * idx_q.shape[1] > 128 and pair_steps >= 16)))
        scan_loader_ptx = bool(scan_loader_ptx) and not attend_only
        # The helper warps are the third scoring group's: a scan of more than 128 heads keeps
        # three groups for its epilogue.
        dual_ok = not attend_only and row_cluster_pairs == 0 and scan_qn * idx_q.shape[1] <= 128
        # Two loader and two MMA warps taking the pair steps in turn (``auto``): long rows on the
        # all-pairs plan with the deep ring, where one warp's wait / issue loop per step is close
        # to the step period (see SCAN_DUAL_FROM_LEN).
        dual_auto = deep_ring and v3_scan_pairs == 0 and longest >= SCAN_DUAL_FROM_LEN
        if scan_dual_loader is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_SCAN_DUAL_LOADER", "auto")
            scan_dual_loader = mode == "1" or (mode == "auto" and dual_auto)
        scan_dual_loader = bool(scan_dual_loader) and scan_loader_ptx and dual_ok
        if scan_dual_mma is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_SCAN_DUAL_MMA", "auto")
            scan_dual_mma = mode == "1" or (mode == "auto" and dual_auto)
        scan_dual_mma = bool(scan_dual_mma) and dual_ok
        if scan_dual_loader or scan_dual_mma:
            scan_groups = 2
        if role_layout is None:
            role_layout = os.environ.get("TRTLLM_FLOODGATE_ROLE_LAYOUT", "0") == "1"
        role_layout = bool(role_layout) and resident and tile_keys == 32 and one_softmax and dual_ok
        if role_layout:
            scan_dual_loader = False
            scan_dual_mma = False
            scan_groups = 1
        cls.switches["role_layout"] = role_layout
        if scan_queue is None:
            scan_queue = os.environ.get("TRTLLM_FLOODGATE_SCAN_QUEUE", "0") == "1"
        scan_queue = bool(scan_queue) and role_layout and scan_qn == 1 and not gate_counts
        if scan_queue_test is None:
            scan_queue_test = os.environ.get("TRTLLM_FLOODGATE_SCAN_QUEUE_TEST", "0") == "1"
        scan_queue_test = bool(scan_queue_test) and scan_queue
        cls.switches["scan_queue"] = scan_queue
        gate_warps = 4
        gate_row_pairs = False
        if analytic_gate is not None:
            gate_warps = getattr(analytic_gate, "warps", None) or cls.k3_gate_warps(
                idx_q.shape[0], idx_q.shape[1], scan_groups
            )
            # Gate row pairs where some pairs would otherwise take several gate rows.
            gate_row_pairs = getattr(analytic_gate, "row_pairs", None)
            if gate_row_pairs is None:
                gate_row_pairs = t > max_clusters
            gate_row_pairs = (
                bool(gate_row_pairs)
                and rows_per_request % 2 == 0
                and not getattr(analytic_gate, "all_rows", False)
            )
        if sample_first_rescan is None:
            sample_first_rescan = os.environ.get("TRTLLM_FLOODGATE_V3_RESCAN", "1") == "1"
        sample_first_rescan = bool(sample_first_rescan) and sample_first > 0
        if dist_gates is None:
            dist_gates = cls.default_dist_gates(longest)
        dist_gates = (
            bool(dist_gates)
            and sample_stride > 0
            and not list_gates
            and row_cluster_pairs == 0
            and not attend_only
            and scan_qn == 1
        )
        if smem_sample_hist is None:
            smem_sample_hist = os.environ.get("TRTLLM_FLOODGATE_SMEM_SAMPLE_HIST", "0") == "1"
        smem_sample_hist = (
            bool(smem_sample_hist)
            and sample_stride > 0
            and row_cluster_pairs == 0
            and sample_first == 0
            and not attend_only
        )
        if scan_ring_extra is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_SCAN_RING_EXTRA", "auto")
            wide_scan_only = scan_only and sample_stride == 0 and scan_qn * idx_q.shape[1] > 128 and pair_steps >= 16
            scan_ring_extra = (
                (3 if deep_ring else (1 if wide_scan_only else 0)) if mode == "auto" else int(mode)
            )
        if not (scan_loader_ptx and umma_ptx) or row_cluster_pairs > 0:
            scan_ring_extra = 0
        # 16 KB stages left in the V ring past the scales and weights (and the query halves of
        # scans of more than 128 heads). In scan_only, ScanOnlySharedStorage sizes smem_vc directly.
        scan_cols = scan_qn * idx_q.shape[1]
        if scan_only:
            ring_cap = 3 if scan_cols <= 64 else 2 if scan_cols <= 128 else 1
        else:
            ring_cap = 3 if scan_cols <= 64 else 2 if scan_cols <= 128 else 0
        scan_ring_extra = max(0, min(scan_ring_extra, ring_cap))
        if scan_dual_loader or scan_dual_mma:
            # Each of the two warps waits only on its own (alternate) steps' stages, which keep
            # their phases apart only on an even ring.
            scan_ring_extra = max(0, scan_ring_extra - (scan_stages + scan_ring_extra) % 2)
        # List items stream their raw scores through a window when a CTA's slice holds more
        # than LIST_WINDOW_FROM_TILES tiles (pair steps) at the longest row's length.
        if list_window is None:
            slice_tiles = -(-(t // scan_qn) * (-(-longest // 256)) // max_clusters)
            list_window = slice_tiles > LIST_WINDOW_FROM_TILES
        list_window = bool(list_window) and row_cluster_pairs == 0
        # Static plans of whole rows where CTA pairs attend to several rows: the roles take a
        # unit's row and count from the K loader's shared word
        # (``FloodgateFusedDecodeFP8.unit_shared``).
        if unit_shared is None:
            unit_shared = os.environ.get("TRTLLM_FLOODGATE_UNIT_SHARED", "0") == "1"
        unit_shared = (
            bool(unit_shared)
            and not stream_k
            and split_kv == 1
            and row_cluster_pairs == 0
            and not attend_early
            and not list_v2
            and not code_warmup
            and ta > max_clusters
        )
        # Static plans of whole rows and stream-K: the roles' tile loops end on the K loader's
        # tile descriptors (``FloodgateFusedDecodeFP8.tile_desc``).
        if tile_desc is None:
            tile_desc = os.environ.get("TRTLLM_FLOODGATE_TILE_DESC", "0") == "1"
        tile_desc = (
            bool(tile_desc)
            and one_softmax
            and (tile_keys == 64 or resident)
            and not (
                stream_k
                and (v3_scan_pairs > 0 or ta >= (1 << FloodgateFusedDecodeFP8.UNIT_ROW_BITS) - 1)
            )
            and split_kv == 1
            and row_cluster_pairs == 0
            and not attend_early
            and not list_v2
            and not code_warmup
        )
        cls.switches.update(unit_shared=unit_shared, tile_desc=tile_desc)
        # The scan and the attention of a CTA pair at once
        # (``FloodgateFusedDecodeFP8.concurrent``): every pair scans the rows it attends, an
        # equal run of consecutive rows (a multiple of the pairs, at most 32 per pair).
        if concurrent is None:
            concurrent = os.environ.get("TRTLLM_FLOODGATE_CONCURRENT", "0") == "1"
        concurrent = (
            bool(concurrent)
            and role_layout
            and tile_desc
            and sample_stride == 0
            and not stream_k
            and not attend_only
            and split_kv == 1
            and ta % max_clusters == 0
            and ta <= 32 * max_clusters
        )
        concurrent = concurrent and scan_qn == 1 and not gate_counts
        concurrent_stub = concurrent and os.environ.get("TRTLLM_FLOODGATE_CONCURRENT_STUB") == "1"
        if concurrent:
            # The scoring group fills the queues, or the stub (never the test reader).
            scan_queue = not concurrent_stub
            scan_queue_test = False
            cls.switches["scan_queue"] = scan_queue
        if queue_ids is None:
            queue_ids = int(os.environ.get("TRTLLM_FLOODGATE_QUEUE_IDS", "512"))
        if not (scan_queue or concurrent_stub):
            queue_ids = 512
        if k_v_first is None:
            k_v_first = os.environ.get("TRTLLM_FLOODGATE_K_V_FIRST", "0") == "1"
        k_v_first = (
            bool(k_v_first) and kv_inplace and kv_stages == 5 and not (resident and tile_keys == 32)
        )
        if scan_q_v is None:
            scan_q_v = os.environ.get("TRTLLM_FLOODGATE_SCAN_Q_V", "0") == "1"
        scan_q_v = (
            bool(scan_q_v)
            and not attend_only
            and not (resident and tile_keys == 32)
            and scan_ring_extra == 0
        )
        if seam is None:
            seam = os.environ.get("TRTLLM_FLOODGATE_SEAM", "0") == "1"
        if seam_early is None:
            seam_early = os.environ.get("TRTLLM_FLOODGATE_SEAM_EARLY", "0") == "1"
        seam = (
            bool(seam)
            and tile_desc
            and not stream_k
            and sample_stride == 0
            and not attend_only
            and not list_v2
            and not pair_rows
            and kv_inplace
            and kv_stages == 5
            and tile_keys == 64
            and not resident
            and split_kv == 1
            and row_cluster_pairs == 0
            and v3_scan_pairs == 0
            and not unit_shared
            and not code_warmup
            and not refresh
            and ta < (1 << FloodgateFusedDecodeFP8.UNIT_ROW_BITS) - 1
            and scan_qn == 1
            and rows_per_request == 1
            # Where CTA pairs attend different numbers of rows, the weighted scan slices
            # (``scan_unit_steps``) have every pair's first row complete before its scan ends:
            # no first unit waits for its list, and starting it on the written prefix (the
            # prefix's words, one tile, then the row's poll) is slower than starting it on the
            # complete row (model's block, cold, V3-O with in-kernel gates, 128 x 8k: +1.3 us
            # for DSV MTP0, +0.2 for GLM-5.2, against the same switches without the form).
            and not (scan_unit_steps > 0 and ta > max_clusters and ta % max_clusters != 0)
        )
        # Asked for with its early K loader, the seam form runs with it or not at all: the K
        # loader's first tile needs the V ring's second half and the rope ring during the scan
        # (``k_v_first``, ``scan_q_v``), which the deep index-K ring's extra stages take, and
        # without that role the form is slower than the same switches without it where pairs
        # attend two rows or more (model's block, cold, V3-O with in-kernel gates, the longest
        # row as a graph captured at 163840 tokens has it: DSV MTP0 +2.3 / +2.8 / +4.0 us at
        # 128 / 152 / 256 x 8k, GLM-5.2 +1.5 / +2.9 at 128 / 152 x 8k; level at 64 and 76 x 8k,
        # -0.3 at 80 x 8k).
        early_ok = seam and k_v_first and scan_q_v and scan_ring_extra == 0
        seam = seam and (early_ok or not seam_early)
        seam_early = bool(seam_early) and early_ok
        if seam_qk is None:
            seam_qk = os.environ.get("TRTLLM_FLOODGATE_SEAM_QK", "1") == "1"
        seam_qk = (
            bool(seam_qk)
            and not role_layout
            and not attend_only
            and not stream_k
            and sample_stride == 0
            and row_cluster_pairs == 0
            and not (resident and tile_keys == 32)
        )
        if seam_tiles is None:
            seam_tiles = int(
                os.environ.get(
                    "TRTLLM_FLOODGATE_SEAM_TILES", str(FloodgateFusedDecodeFP8.SEAM_TILES)
                )
            )
        if not seam:
            seam_tiles = FloodgateFusedDecodeFP8.SEAM_TILES
        cls.switches.update(
            concurrent=concurrent,
            concurrent_stub=concurrent_stub,
            queue_ids=queue_ids,
            k_v_first=k_v_first,
            scan_q_v=scan_q_v,
            seam=seam,
            seam_early=seam_early,
            seam_qk=seam_qk,
            stream_k=stream_k,
        )
        if tile_desc and stream_k and sample_stride == 0:
            # Given gates: the correction warps' tile loop holds the stream-K scheduler's values
            # and the descriptor's pipeline count next to the cut-row epilogue, and at 152
            # registers it stores and reloads the P-correction pipeline state every tile, on the
            # path from a tile's PV to the next one's (model path, 128-192 rows x 8k: +0.6 to
            # +1.5 us). Sampled gates' kernels do not spill there and lose ~0.4 us with more.
            reg_nums = (reg_nums[0], max(reg_nums[1], TILE_DESC_SK_CORRECTION_REGS), reg_nums[2])
        key = (
            h,
            idx_heads,
            idx_kv.shape[1],
            k_cap,
            scan_stages,
            chunk_steps,
            scan_groups,
            sample_stride,
            topk,
            # split_kv is a runtime argument; only whether partials are reduced is compiled in.
            split_kv > 1,
            out_dtype,
            max_clusters,
            reg_nums,
            trace_progress,
            trace_timing,
            trace_tiles,
            trace_cta,
            trace_units,
            trace_tiles_ext,
            stream_k,
            rows_per_request,
            scan_qn,
            sample_z,
            attend_only,
            scan_only,
            rescale_threshold,
            p_exp_offset,
            row_cluster_pairs,
            cluster_combine,
            pair_rows,
            pdl,
            rope is not None,
            rope is not None and rope_latent,
            rope is not None and rope_qkv,
            rc_global_scores and row_cluster_pairs > 0,
            split_k_loader,
            v_gather,
            kv_inplace,
            kv_stages,
            umma_ptx,
            scan_mma_delay,
            list_gates,
            list_window,
            split_combine,
            scan_plan_regs,
            scan_plan_given,
            q_by_k_loader,
            sample_lane_adds,
            v3_scan_pairs > 0,
            sample_first,
            sample_first_z,
            scan_loader_ptx,
            scan_dual_loader,
            scan_dual_mma,
            split_combine_tmem,
            sample_first_rescan,
            dist_gates,
            smem_sample_hist,
            scan_ring_extra,
            list_spin,
            sk_share_regs,
            sk_kept,
            scan_unit_steps,
            scan_newest_first,
            pair_mask_fold,
            split_combine_lean,
            q_early,
            q_first,
            split_combine_helpers,
            split_combine_defer,
            sc_compact,
            split_combine_helpers and sc_helpers_v3,
            list_v2,
            list_v2_late_ns if list_v2 else 0,
            scan_evict_first,
            scan_evict_min_keys if scan_evict_first else 0,
            sc_helper_group,
            scan_head,
            code_warmup,
            list_tile_checks,
            attend_helpers,
            attend_early,
            attend_q_early and not q_by_k_loader,
            refresh,
            sink_keys,
            gate_counts,
            analytic_gate is not None,
            sketch_gate is not None,
            sketch_keys if sketch_gate is not None else 0,
            bool(getattr(analytic_gate or sketch_gate, "all_rows", False)),
            bool(getattr(analytic_gate or sketch_gate, "use", False)),
            bool(getattr(analytic_gate or sketch_gate, "early", False)),
            getattr(analytic_gate, "verify", None) is not None,
            getattr(analytic_gate or sketch_gate, "out2", None) is not None,
            gate_topk,
            gate_warps,
            gate_row_pairs,
            bool(getattr(analytic_gate, "rms", False)),
            sample_block,
            unit_shared,
            tile_desc,
            concurrent,
            concurrent_stub,
            one_softmax,
            tile_keys,
            rope_carry,
            scan_acc_stages,
            resident,
            role_layout,
            scan_queue,
            scan_queue_test,
            queue_ids,
            k_v_first,
            scan_q_v,
            seam,
            seam_early,
            seam_qk,
            seam_tiles,
        )
        if key not in cls.kernel_cache:
            kernel = FloodgateFusedDecodeFP8(
                max_clusters,
                k_cap,
                page_size=idx_kv.shape[1],
                index_heads=idx_heads,
                scan_stages=scan_stages,
                chunk_steps=chunk_steps,
                scan_groups=scan_groups,
                sample_stride=sample_stride,
                topk=topk,
                reg_nums=reg_nums,
                trace_progress=trace_progress,
                trace_timing=trace_timing,
                trace_tiles=trace_tiles,
                trace_cta=trace_cta,
                trace_units=trace_units,
                trace_tiles_ext=trace_tiles_ext,
                stream_k=stream_k,
                rows_per_request=rows_per_request,
                scan_rows=scan_qn,
                num_heads=ha,
                sample_z=sample_z,
                attend_only=attend_only,
                scan_only=scan_only,
                rescale_threshold=rescale_threshold,
                p_exp_offset=p_exp_offset,
                row_cluster_pairs=row_cluster_pairs,
                cluster_combine=cluster_combine,
                pair_rows=pair_rows,
                pdl=pdl,
                fuse_rope=rope is not None,
                rope_latent=rope_latent,
                rope_qkv=rope_qkv,
                rc_global_scores=rc_global_scores and row_cluster_pairs > 0,
                split_k_loader=split_k_loader,
                v_gather=v_gather,
                kv_inplace=kv_inplace,
                kv_stages=kv_stages,
                umma_ptx=umma_ptx,
                scan_mma_delay=scan_mma_delay,
                list_gates=list_gates,
                list_window=list_window,
                split_combine=split_combine,
                scan_plan_regs=scan_plan_regs,
                scan_plan_given=scan_plan_given,
                q_by_k_loader=q_by_k_loader,
                sample_lane_adds=sample_lane_adds,
                v3_split=v3_scan_pairs > 0,
                sample_first=sample_first,
                sample_first_z=sample_first_z,
                scan_loader_ptx=scan_loader_ptx,
                scan_dual_loader=scan_dual_loader,
                scan_dual_mma=scan_dual_mma,
                split_combine_tmem=split_combine_tmem,
                sample_first_rescan=sample_first_rescan,
                dist_gates=dist_gates,
                smem_sample_hist=smem_sample_hist,
                scan_ring_extra=scan_ring_extra,
                list_spin=list_spin,
                sk_share_regs=sk_share_regs,
                sk_kept=sk_kept,
                scan_unit_steps=scan_unit_steps,
                scan_newest_first=scan_newest_first,
                pair_mask_fold=pair_mask_fold,
                split_combine_lean=split_combine_lean,
                q_early=q_early,
                q_first=q_first,
                split_combine_helpers=split_combine_helpers,
                split_combine_defer=split_combine_defer,
                sc_compact=sc_compact,
                split_combine_helpers_v3=split_combine_helpers and sc_helpers_v3,
                list_v2=list_v2,
                list_v2_late_ns=list_v2_late_ns,
                scan_evict_first=scan_evict_first,
                scan_evict_min_keys=scan_evict_min_keys if scan_evict_first else 0,
                sc_helper_group=sc_helper_group,
                scan_head=scan_head,
                code_warmup=code_warmup,
                list_tile_checks=list_tile_checks,
                attend_helpers=attend_helpers,
                attend_early=attend_early,
                attend_q_early=attend_q_early and not q_by_k_loader,
                refresh=refresh,
                sink_keys=sink_keys,
                gate_counts=gate_counts,
                analytic_gate=analytic_gate is not None,
                analytic_gate_all=bool(getattr(analytic_gate or sketch_gate, "all_rows", False)),
                analytic_gate_use=bool(getattr(analytic_gate or sketch_gate, "use", False)),
                analytic_gate_early=bool(getattr(analytic_gate or sketch_gate, "early", False)),
                analytic_gate_verify=getattr(analytic_gate, "verify", None) is not None,
                analytic_gate_out2=getattr(analytic_gate or sketch_gate, "out2", None) is not None,
                analytic_gate_topk=gate_topk,
                analytic_gate_warps=gate_warps,
                analytic_gate_row_pairs=gate_row_pairs,
                analytic_gate_rms=bool(getattr(analytic_gate, "rms", False)),
                sketch_gate=sketch_gate is not None,
                sketch_keys=sketch_keys,
                sample_block=sample_block,
                one_softmax=one_softmax,
                tile_keys=tile_keys,
                unit_shared=unit_shared,
                rope_carry=rope_carry,
                scan_acc_cap=scan_acc_stages,
                resident=resident,
                tile_desc=tile_desc,
                role_layout=role_layout,
                scan_queue=scan_queue,
                scan_queue_test=scan_queue_test,
                concurrent=concurrent,
                concurrent_stub=concurrent_stub,
                queue_ids=queue_ids,
                k_v_first=k_v_first,
                scan_q_v=scan_q_v,
                seam=seam,
                seam_early=seam_early,
                seam_qk=seam_qk,
                seam_tiles=seam_tiles,
            )

            def dyn(x, lead, align=16):
                return cute.runtime.from_dlpack(x, assumed_align=align).mark_layout_dynamic(
                    leading_dim=lead
                )

            args = [
                dyn(q_latent, 1),
                dyn(q_rope, 1),
                dyn(kv_pool, 1),
                dyn(sel, 0),
                cute.runtime.from_dlpack(o4, assumed_align=16)
                .mark_layout_dynamic(leading_dim=1)
                .mark_compact_shape_dynamic(
                    mode=1, stride_order=(3, 2, 0, 1), divisibility=128 // out_dtype.width
                ),
                dyn(lse, 0),
                (
                    cute.runtime.from_dlpack(ws, assumed_align=32).mark_layout_dynamic()
                    if ws is not None
                    else None
                ),
                split_kv,
                dyn(cache_seqs, 0),
                dyn(idx_kv2, 1),
                dyn(idx_q3, 1),
                dyn(idx_w2, 0),
                dyn(idx_block_table, 1, 4),
                dyn(mla_block_table, 1, 4),
                cutlass.Int32(mla_block_scale),
                cutlass.Int32(mla_block_offset),
                dyn(ctx_lens, 0, 4),
                cute.runtime.from_dlpack(attn_lens, assumed_align=4).mark_layout_dynamic(),
                dyn(plan, 1, 4),
                dyn(gates, 0, 4),
                dyn(lists, 1),
                dyn(states, 1),
                dyn(progress, 1),
                dyn(scores, 1),
                cutlass.Float32(softmax_scale),
                cutlass.Float32(output_scale),
                dyn(refresh_args[0], 0, 4) if refresh else None,
                refresh_args[1],
                dyn(gates2, 0, 4) if gate_counts else None,
                *(
                    [
                        dyn(gate_in[0], 1),
                        dyn(gate_in[1], 1),
                        dyn(gate_in[2], 1),
                        dyn(gate_in[3], 1),
                        dyn(gate_in[4], 1),
                        dyn(gate_in[5], 0, 4),
                        dyn(gate_in[6], 0, 4),
                        dyn(gate_in[7], 0, 4),
                        dyn(gate_in[8], 0, 4),
                        dyn(gate_in[9], 1),
                        dyn(gate_in[10], 0, 4),
                        None if gate_in[11] is None else dyn(gate_in[11], 0, 4),
                        None if gate_in[12] is None else dyn(gate_in[12], 0, 4),
                        gate_in[13],
                    ]
                    if analytic_gate is not None
                    else (
                        [
                            dyn(gate_in[0], 1),
                            dyn(gate_in[1], 1),
                            dyn(gate_in[2], 1),
                            dyn(gate_in[3], 1),
                            dyn(gate_in[4], 1),
                            dyn(gate_in[5], 0, 4),
                            dyn(gate_in[6], 0, 4),
                            None,
                            None,
                            dyn(gate_in[9], 1),
                            dyn(gate_in[10], 0, 4),
                            None if gate_in[11] is None else dyn(gate_in[11], 0, 4),
                            None,
                            gate_in[13],
                        ]
                        if sketch_gate is not None
                        else gate_in
                    )
                ),  # fmt: skip
                *rope_args,
                stream,
            ]
            cls.kernel_cache[key] = cute.compile(kernel, *args, options="--opt-level 2")
        cls.kernel_cache[key](
            q_latent,
            q_rope,
            kv_pool,
            sel,
            o4,
            lse,
            ws,
            split_kv,
            cache_seqs,
            idx_kv2,
            idx_q3,
            idx_w2,
            idx_block_table,
            mla_block_table,
            mla_block_scale,
            mla_block_offset,
            ctx_lens,
            attn_lens,
            plan,
            gates,
            lists,
            states,
            progress,
            scores,
            softmax_scale,
            output_scale,
            *refresh_args,
            gates2,
            *gate_in,
            *rope_args,
            stream,
        )
        return lists, states


_LATENT, _ROPE = 512, 64
# The longest row (keys) up to which a launch's list items select their rows' gates themselves
# (``FloodgateFusedDecodeFP8.list_gates``): each CTA that lists a row then reads all of its
# samples, which only pays while rows are short (cold bench, list items vs gate items, us:
# DSV 8k x 64 -0.3, MTP3 32 x 8k -0.3, GLM 8k x 32 -1.6, GLM MTP3 16 x 8k -2.6, DSV 16k x 32
# -0.6, GLM 16k x 16 -1.0; DSV 24k x 32 +0.2, DSV 32k x 32 +0.3, DSV 64k x 16 +1.0, 128k x 8
# +2.1).
LIST_GATES_MAX_LEN = 16384


def default_list_gates(longest: int, rows: int, rows_per_request: int, index_heads: int) -> bool:
    """Whether a launch's list items select its rows' gates (``FusedDecodeRunner.run``'s
    ``list_gates`` default): rows up to ``LIST_GATES_MAX_LEN`` keys, but not a launch of one query
    row with 64 or more indexer heads, whose one gate item is faster (model's block, cold,
    DeepSeek-V3.2 MTP0, gate item - list items, us: 1 row x 2k / 4k / 8k / 12k / 16k -0.4 / -0.8 /
    -0.9 / -0.3 / 0.0; 2 rows -0.2 to +0.6, 3-4 rows 0 to +0.5)."""
    if rows == 1 and rows_per_request == 1 and index_heads >= 64:
        return False
    return longest <= LIST_GATES_MAX_LEN


# With ``TRTLLM_FLOODGATE_DIST_GATES=1``, the longest row (keys) from which a launch with gate items
# selects its gates distributed (``FloodgateFusedDecodeFP8.dist_gates``). Off by default: in the
# model's block (sweep.py, cold: the o_proj-sized filler evicts L2 and the instruction caches) it
# costs 0.1-1.3 us (DSV 1 x 128k +0.2, 32 x 128k +1.3, 64 x 64k +1.1, GLM 32 x 128k +0.7); warm
# it saves 1.9 us at DSV 1 x 128k but still costs 0.7 at 32 x 128k: its low items and per-pass
# selects run from cold code, and every row's list then completes at once, so the attention units
# start together and their first K tiles queue.
DIST_GATES_FROM_LEN = 65536
# With ``smem_sample_hist``, the scan rows (by their own length, so also in a captured graph) of at
# least this many samples (keys / sample_stride: GLM's stride 4 from 64k keys, DSV's 8 from 128k)
# whose sample histograms are counted in shared memory; shorter rows add to the global histogram
# per warp step as without it. In the model's block (sweep.py, cold, K3 end) shared memory saves
# 2.5 us at GLM 1 x 128k and 1.4 at 2 x 128k, but costs up to 0.7 on short rows (GLM 1 x 16k).
SMEM_SAMPLE_HIST_FROM_SAMPLES = 16384
# Registers of the correction warps with tile descriptors over stream-K at given gates (see
# FusedDecodeRunner.run): with the softmax warps' 144 and the other warps' 64 the four warp
# groups' largest counts then add up to the 512 a lane's register file holds.
TILE_DESC_SK_CORRECTION_REGS = 160
# Attend-only launches use stream-K up to this many waves of attention rows per CTA pair (a
# short second wave), and paired MTP rows up to the second bound; past them the static plan
# wins (see FusedDecodeRunner.run).
ATTEND_STREAM_K_MAX_WAVES = 1.4
# Given-gate launches scan with three extra index-K ring stages (and the PTX loader) from this many
# pair steps per CTA pair (scan rows x pair steps of the longest row / pairs; see
# FusedDecodeRunner.run).
SCAN_RING_EXTRA_FROM_STEPS = 100
# ... and with two loader and two MMA warps (an even ring: 8 stages) from this many keys in the
# longest row (FusedDecodeRunner.run, ``auto``). Model's block, cold, DSV MTP0, us: 40-64 rows x
# 64k -1.1 to -1.8, 96 / 128 x 64k -1.1 / -2.5, 80-256 x 32k -0.8 to -1.6 (96 x 32k +0.5, 64 x 32k
# -0.3); at 8k-16k rows +0.3 to +1.4 (160-192 x 16k, 128-192 x 8k) but 256 x 16k -0.8.
SCAN_DUAL_FROM_LEN = 32768
# Whole-row static plans with given gates, one query row per request: the pair steps a CTA pair
# that attends one row fewer scans more than the others (``FusedDecodeRunner._scan_unit_steps``,
# ``run``'s ``scan_unit_steps``), and where fewer than half of the pairs attend the row more.
SCAN_UNIT_STEPS = 48
SCAN_UNIT_STEPS_FEW = 56
# ... and the extra steps each of those pairs must be able to take for the static plan to replace
# stream-K (FusedDecodeRunner.run).
SCAN_UNIT_STATIC_STEPS = 30
# ... unless the rows exceed the CTA pairs by at most one pair in this many: such launches keep
# stream-K whatever the longest row (FusedDecodeRunner.run).
STREAM_K_FEW_SECOND_ROWS = 6
ATTEND_STREAM_K_MAX_WAVES_PAIRS = 1.25
# Given-gate row pairs scanned four rows at a time (``pair_qn4_static``) use stream-K up to this many
# waves; past it the static plan wins (see FusedDecodeRunner.run).
PAIR_QN4_STREAM_K_MAX_WAVES = 1.4
# List items stream their raw scores through a window (``FloodgateFusedDecodeFP8.list_window``)
# when a CTA's scan slice holds more pair-step tiles than this; with fewer, every tile's raw
# scores fit the stash and one wait for all of them is faster (DSV MTP0 96 x 8k, MTP3 24 x 32k
# four-row scans: ~40 tiles; the window wins from DSV 32 x 128k four-row scans: ~170).
LIST_WINDOW_FROM_TILES = 96
# Given gates' one-row scans up to this many attention rows: the K loader issues each CTA's first
# unit's Q before it polls the unit's row (``q_early``, with ``q_by_k_loader``). Issued by the QK
# warp after its row poll, the queries landed 1.4-2.4 us after the first K tile at 1-4 rows (that
# warp leaves the scan's MMA role at the cluster barrier and runs its poll and Q code cold);
# issued by the K loader after the poll, they delay its first K tile by 1.3 us. Model's block
# (sweep.py, cold, SC_LEAN, DSV MTP0, 4 reps): 1 x 8k / 32k / 128k -0.97 / -1.10 / -0.80 us,
# 2 x 32k -0.64, 4 x 32k -0.24, 8 x 32k -0.25; 16 x 32k, 8 x 128k, 32 x 32k -0.02 / +0.12 / -0.06.
Q_EARLY_MAX_ROWS = 8
# split_combine_helpers: the fewest CTAs without an attention unit that combine a launch's splits,
# and by default the most helper tasks (16-dim chunks of 32 heads) per such CTA. A task reads ~1 KB
# of each split's partial, so an idle SM holding many is bound by its load bandwidth. Model's
# block (sweep.py, cold, 4 reps, K3 us, helpers on - off; tasks per idle CTA): DSV MTP0 1 x 8k /
# 32k / 64k / 128k -1.38 / -0.66 / -1.04 / -1.10 (0.9), 2 x 8k / 32k / 128k -1.13 / -1.18 / -1.15
# (2.1), 3 x 32k -1.19 (3.7), 4 x 32k / 128k -1.12 / -0.08 (5.8), 8 x 8k / 32k / 128k -1.14 /
# -1.45 / -1.99 (11.6); DSV MTP3 1 x 32k / 2 x 32k -0.92 / -0.96 (5.8 / 11.6); GLM MTP3 2 x 16k
# -1.01 (9.1); past the limit 6 x 32k +1.38 (13.7), 12 x 32k +1.30 (27), GLM MTP3 4 x 16k +6.48 (43),
# DSV 16 x 32k, DSV MTP3 4 x 8k, GLM MTP3 8 x 16k +10.5 to +10.8 (85).
SC_HELPERS_MIN_IDLE = 16
# scan_evict_first by default: launches of up to this many query rows, and launches of up to
# SCAN_EVICT_FIRST_MAX_ROWS rows whose scan covers at least SCAN_EVICT_FIRST_MIN_KEYS keys.
SCAN_EVICT_FIRST_FEW_ROWS = 8
SCAN_EVICT_FIRST_MAX_ROWS = 48
SCAN_EVICT_FIRST_MIN_KEYS = 600 * 1024
# ... and past them (TRTLLM_FLOODGATE_SCAN_EVICT_FIRST_LARGE, on; 0: off): launches of at least
# SCAN_EVICT_FIRST_LARGE_ROWS rows of up to SCAN_EVICT_FIRST_LARGE_HEADS heads (GLM-5.2) or of one
# row per request (DSV MTP0), whatever their lengths (decided by the runner from the launch's
# shape; no run-time key check). Model's block, cold, us (K3's own p50), evict-first on vs off:
# DSV MTP0 128 x 8k / 192 x 8k / 256 x 8k / 128 x 16k / 256 x 16k / 128 x 32k -0.85 / -0.17 /
# -1.39 / -1.44 / -2.16 / -1.82 (-0.78 / -0.26 / -1.47 / -1.46 / -2.05 / -1.83), +gq 128 x 8k /
# 256 x 8k / 128 x 16k -0.92 / -1.28 / -1.34; short rows 128 x 2k / 128 x 4k / 192 x 4k / 256 x 2k
# / 256 x 4k +0.14 / -0.49 / -0.13 / -0.04 / -0.20; GLM MTP0 128 x 2k / 4k / 8k / 16k, 256 x 4k
# -0.57 / -0.45 / -0.74 / -1.04 / -0.64; GLM MTP3 32 x 4k / 32 x 8k / 64 x 4k / 32 x 32k /
# 64 x 32k / 128 x 8k +0.02 / +0.08 / -0.13 / -0.86 / -2.27 / -1.42. Left off: DSV MTP0 64 x 64k /
# 96 x 16k +0.35 / +0.51 (K3 -2.23 / -0.09), GLM MTP0 64 x 32k / 96 x 8k +0.20 / +0.33, DSV MTP3
# 32 x 32k / 64 x 32k / 32 x 64k / 128 x 8k +0.36 / +1.36 / +0.71 / +0.32.
SCAN_EVICT_FIRST_LARGE_HEADS = 64
SCAN_EVICT_FIRST_LARGE_ROWS = 128
SC_HELPERS_MAX_TASKS_PER_CTA = 12
# The helpers merge up to this many splits in one group, every load issued before the weights;
# with more splits one pass over all of them (two groups add a round trip). Model's block
# (sweep.py, cold, 4 reps, us), one pass of 12 - groups of 8: DSV MTP0 1 x 8k / 32k / 128k
# +0.56 / +0.66 / +0.71, 2 x 32k / 128k +0.73 / +0.53, 3 x 32k +0.57, 4 x 32k +0.76, 8 x 32k /
# 128k +0.36 / +0.24; DSV MTP3 1 x 32k / 2 x 16k -0.12 / +0.12; GLM MTP3 2 x 16k (12 splits)
# -0.39. Groups of 8 - this rule: GLM MTP3 2 x 16k / 32k (12 splits) +0.44 / +0.29.
SC_HELPER_GROUP = 8
# Row pairs of at least two attention rows split into at most this many (their plan, two lists'
# cap, is ~2x the union a pair keeps, so finer splits leave more of them empty). Model's block
# (sweep.py, cold, 4 reps, us, 8 - 12 splits): GLM MTP3 1 x 16k / 32k -1.12 / -0.47, 2 x 16k / 32k
# -1.30 / -0.91, 3 x 16k / 32k -1.38 / -1.00; GLM MTP1 2 / 4 / 6 x 16k -0.53 / -1.23 / -1.64, but one
# pair row (1 x 16k) +0.33.
PAIR_MAX_SPLITS = 8
# Given-gate launches of up to this many one-row requests rehearse the attention in their idle CTA
# pair (``code_warmup``) by default. The rehearsal walks the attention's code cold in ~13 us from
# the dependency wait's return, so it is ahead of the real units only where their attention starts
# late enough. Model's block (sweep.py, cold, 4 reps, us, on - off; two grids where given): DSV MTP0
# 1 x 8k / 32k / 64k / 128k -0.52 and -0.38 / -0.53 and -0.45 / -0.87 / -0.28 and -0.85, 2 x 8k /
# 32k / 64k / 128k -0.28 and -0.25 / -0.52 and -0.73 / -0.37 / -0.31 and -0.61, 3 x 8k / 32k / 128k
# -0.30 / -0.46 / -0.49, 4 x 8k / 32k / 128k -0.45 / -0.68 / -0.76, 5 x 32k -0.47, 6 x 8k / 32k /
# 128k -0.81 / -0.90 / -0.23, 7 x 8k / 32k / 128k -0.05 / 0.00 / +0.04; GLM MTP0 (64 heads) 1 x 16k
# / 32k -0.21 / -0.33, 2-4 rows x 16k-32k -0.29 to -0.42, 6 x 32k -0.62.
CODE_WARMUP_MAX_ROWS = 6
# Given-gate launches of up to this many requests of several rows (MTP) rehearse by default as well.
# Model's block (as above): DSV MTP3 1 x 8k / 32k / 128k -0.29 / -0.84 / -0.31, 2 x 8k / 32k / 64k /
# 128k -0.48 / -0.45 / -0.26 / -0.12, 3 x 8k / 32k +0.23 / +0.84, 4 x 32k +0.15; DSV MTP1 1 x 8k /
# 32k -0.17 / -0.85, 2 x 32k -0.89, 3 x 32k +0.50, 4 x 32k / 128k -0.59 / -0.28, 6 x 32k +0.56.
# GLM's MTP launches sample their gates (see below).
CODE_WARMUP_MAX_MTP_REQUESTS = 2
# Launches with sampled gates rehearse up to this many requests by default. Model's block
# (sweep.py, cold, 4-6 reps, us, on - off): GLM MTP3 1 x 16k / 32k / 64k -0.68 / -0.57 / -1.16,
# 2 x 16k / 32k -0.01 / -0.07; GLM MTP1 1 x 16k / 32k -0.94 / -0.84, 2 x 16k / 32k -0.11 / -0.10;
# V2 (no V3-O): DSV MTP0 1 x 8k / 32k / 128k -0.20 / -0.80 / -0.69, 2 x 32k -0.13, 4 x 32k +0.33,
# 6 x 32k +0.92; DSV MTP3 1 x 32k -0.04, 2 x 32k +0.88; GLM MTP0 1 x 16k -0.02, 2 x 32k +0.13,
# 4 x 32k +0.90.
CODE_WARMUP_MAX_SAMPLED_REQUESTS = 1
# Sample lanes of one- and two-row scans add to their rows' histograms one by one
# (``sample_lane_adds``) from this many scan rows x sample_stride (DSV from 8 scan rows, GLM from
# 16): with more rows the bins are spread and the warp holding the sample block no longer lags on
# a bin match per query row; with fewer, every pair adds into the same rows' bins (GLM 1-4 rows x
# 128k: +0.6 to +2 us unaggregated). Four-row scans add one by one at any row count.
SAMPLE_LANE_ADDS_FROM = 64

# Row clusters: rows at most (clusters of 2 P CTAs that fit on a GB300 at the kernel's shared
# memory: 15 of 8 CTAs, 7 of 16) and the longest row (keys whose fp16 scores fit in each CTA's
# Q latent buffer, 14336 per CTA: 2 P CTAs x 14336 rounded down to whole 256-key pair steps).
ROW_CLUSTER_ROWS = {2: 36, 4: 15, 8: 7}
ROW_CLUSTER_MAX_LEN = {p: 2 * p * 14336 for p in ROW_CLUSTER_ROWS}
# Automatic row clusters (selecting launches) up to the longest row at which they still beat
# K3's all-pairs scan as a captured CUDA graph runs it (K3's length rules frozen at the default
# family's max_seq_len; row clusters time the same frozen at their family's length), by attention
# heads and up to how many rows: ``(rows, max_len)``, each limit between the longest measured
# length at which row clusters win and the next one (a step's longest row is its context plus the
# new token). Cold sweeps of MTP0 selecting layers (sweep/sweep.py --cycle 3, --max-seq-len
# 163840, 2 reps, both plans of a point on one node, us from the o_proj GEMM's end to the V
# absorb's end), row clusters - K3:
#   rows   4k     8k     12k    16k    32k  |  4k     8k     12k    16k    32k
#          DSV-3.2 (128 heads)              |  GLM-5.2 (64 heads)
#     3  +5.3   +6.1   +7.4   +8.2  +14.0   | +5.7   +6.1   +7.8   +8.8  +12.9
#     8  +4.8   +5.3   +6.5   +7.0  +11.4   | +3.3   +4.0   +5.4   +6.3   +9.9
#     9                                     | -0.4   -0.0          (10k +1.1)
#    10  +0.6   +1.3   +1.6   +2.5   +6.4   | -0.6   -0.0   +1.3   +1.9   +4.3
#    11                                     | -1.3   -0.6          (10k +0.3)
#    12  -0.3   +0.2   +0.9   +1.8   +5.2   | -1.8   -1.2   +0.1   +0.6   +2.8
#    15  -0.8   -0.1   +0.1   +1.0   +4.1   | -2.1   -1.6   -0.1   +0.2   +2.1
#    20  +0.5   +2.0   +3.3   +4.2  +11.5   | -2.8   -1.6   +1.1   +2.1   +8.0
#    24  -0.4   +1.2   +1.7   +3.6  +10.1   | -3.4   -2.6   -0.2   +0.2   +5.3
#    32  +0.1   +2.2   +2.5   +3.1   +8.3   | -2.1   -0.6   +1.1   +1.9   +5.7
#    36  -0.6   +0.3   +1.5   +1.2   +6.7   | -3.1   -1.9   -0.0   +0.4   +4.7
# DeepSeek-V3.2 takes none (at most 0.8 us won, at 4k only); GLM-5.2 from 10 rows. Rows not
# measured take their neighbours' limits. Requests of several query rows (MTP) take no row
# clusters.
ROW_CLUSTER_LEN_LIMITS = {
    128: (),
    64: ((9, 0), (10, 6144), (15, 10240), (19, 0), (36, 10240)),
}


def row_cluster_max_len(rows: int, heads: int = 128) -> int:
    """The longest row up to which ``rows`` rows of a selecting launch go to row clusters
    automatically (0: never)."""
    for most, max_len in ROW_CLUSTER_LEN_LIMITS[128 if heads > 64 else 64]:
        if rows <= most:
            return max_len
    return 0


def attend_early_enabled() -> bool:
    """Whether attend-only launches start early (``FusedDecodeRunner.run``'s ``attend_early``):
    unless ``TRTLLM_FLOODGATE_ATTEND_EARLY=0``. Model's block (sweep.py --shared 3, cold, GLM-5.2
    groups with V3-O, fused shared layers without row clusters, with helpers, us per shared layer,
    on - off): MTP0 1 / 4 / 8 x 16k-32k -2.3 to -2.5, 16 x 16k / 32k -2.0 / -2.0."""
    return os.environ.get("TRTLLM_FLOODGATE_ATTEND_EARLY", "1") == "1"


def row_cluster_pairs(
    rows: int,
    rows_per_request: int,
    sample_stride: int,
    max_len: int,
    mode: str = "auto",
    attend_only: bool = False,
    heads: int = 128,
) -> int:
    """CTA pairs per row cluster for a launch (0: K3's all-pairs scan and attention).

    Row clusters need in-kernel gates and one query row per request: P = 8 up to 7 rows, 4 up to
    15, 2 from 20 to 36 (16-19 rows: K3's 76 pairs scan and attend faster); a selecting launch
    takes at most 4 (cold sweeps, 6-7 rows: 8 pairs +0.1 to +2.3 us against 4, whose exchanges
    and splits are fewer). A selecting launch also needs ``max_len`` (the step's longest row) in
    the clusters' shared memory and, with ``mode`` ``"auto"``, at most
    :func:`row_cluster_max_len` (fewer pairs scan long rows slower); an attend-only launch (no
    scan) at least 2 rows and, with 2 pairs, the in-cluster combine (``heads`` > 64; without it
    K3 attends as fast). Attend-only launches of up to 64 heads (GLM-5.2's shared layers) take
    none with :func:`attend_early_enabled` (K3's early start and, at few rows, its split-combine
    helpers attend faster), else 8 pairs up to 7 rows, 4 up to 15 and 2 up to 36 (cold sweeps of
    a selecting layer's three shared layers: 16-36 rows -1.5 to -9.7 us against K3 without
    them).
    ``mode`` ``"0"`` never, ``"1"`` whenever they apply. Measured in k4_m0_log.md (M2,
    M1-in-K3).
    """
    if mode == "0" or sample_stride == 0 or rows_per_request != 1 or rows < 1:
        return 0
    if attend_only and mode == "auto" and heads <= 64:
        if attend_early_enabled():
            return 0
        return 0 if rows < 2 else 8 if rows <= 7 else 4 if rows <= 15 else 2 if rows <= 36 else 0
    p = 8 if rows <= 7 else 4 if rows <= 15 else 2 if 20 <= rows <= 36 else 0
    if p == 0:
        return 0
    if attend_only:
        if mode == "auto" and p == 2 and heads <= 64:
            return 0
        return p if rows >= 2 else 0
    p = min(p, 4)
    if mode == "auto" and max_len > row_cluster_max_len(rows, heads):
        return 0
    return p if max_len <= ROW_CLUSTER_MAX_LEN[p] else 0


def cluster_combine_for(
    rows: int, pairs: int, heads: int, mode: str = "auto", attend_only: bool = False
) -> bool:
    """Whether row clusters of ``pairs`` pairs combine a row's splits in the cluster rather than
    with the split-KV reduction kernel: it saves the reduction (~3 us, more with 128 heads) but
    costs a DSMEM exchange of every split's output. It wins with 2 pairs (20-36 rows) and with 4
    at 128 heads, or for selecting launches from 8 rows at 64 (cold sweeps: 12-15 rows -2.3 to
    -2.5 us, 2-4 rows +0.1 to +0.8); with 8 pairs (attend-only launches up to 7 rows) the
    exchange of 8 splits costs more than the reduction (coverage sweep). Attend-only launches of
    up to 64 heads combine in the cluster from 4 rows (cold sweeps of three shared layers: 8
    pairs at 4 rows -1.6 to -2.9 us, 4 pairs at 8-12 rows -2.4 to -6.4; 2 rows +0.7 to +2.7).
    ``mode`` ``"0"`` / ``"1"``: never / always (with row clusters)."""
    if pairs == 0 or mode == "0":
        return False
    if mode == "1":
        return True
    if attend_only and heads <= 64:
        return pairs == 2 or (pairs == 4 and rows >= 8) or (pairs == 8 and rows >= 4)
    return pairs == 2 or (pairs == 4 and (heads > 64 or (rows >= 8 and not attend_only)))


__all__ = [
    "FloodgateFusedDecodeFP8",
    "attend_early_enabled",
    "FusedDecodeRunner",
    "cluster_combine_for",
    "default_list_gates",
    "row_cluster_max_len",
    "row_cluster_pairs",
]


UnfusedV2DecodeRunner = FusedDecodeRunner
