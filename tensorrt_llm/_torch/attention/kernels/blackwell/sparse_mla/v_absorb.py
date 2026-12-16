# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA V absorb after the Floodgate fused decode kernel, with the split combine in its epilogue.

``out[r, h, v] = sum_k W[h, v, k] * latent[r, h, k]`` for the step's ``rows`` rows, ``W`` the bf16
``v_b_proj`` ``[H, V, 512]``. One CTA per (128 rows of ``V``, head): ``W``'s tile is the tcgen05
MMA's A operand (M = 128, K = 512, by TMA into shared memory), the B operand's columns come by TMA
too, the accumulator lives in tensor memory.

The latent comes either merged (``merge`` off: ``[rows, H, 512]``, one B column per row) or as
split partials (``merge``: the fused kernel's deferred split combine,
``FloodgateFusedDecodeFP8.sc_defer``, or the pieces of the streaming kernel,
``FloodgateStreamDecodeFP8``): every (row, split) pair is a B column (its bf16 partial,
``[slot][slot_heads][512]`` with ``slot = row x split_kv + split``; 128 heads per slot, or 64
with row pairs), and the epilogue sums each row's columns weighted by ``2^(lse - max) / sum`` of
the splits' base-2 LSEs (``slot x slot_heads + head``; a split without tiles at LSE -inf). The
weighted sum runs on the fp32 products, so nothing is rounded between the splits and the output.
A row may have any number of splits as long as ``rows x split_kv`` fits ``MAX_COLS`` columns; rows
with fewer splits than ``split_kv`` leave their last slots empty (LSE -inf).

W does not depend on the kernel before: the CTA loads it before ``griddepcontrol.wait``, so a
programmatic dependent of the fused kernel that lands on the SMs its idle CTAs leave after their
scan has W in shared memory when the fused kernel ends. W comes as bf16 (TMA), or as the
checkpoint's FP8 block-scaled weight (``w_fp8``: e4m3 ``[H, V, 512]``, fp32 scales per 128 x 128
block) that the CTA dequantizes into the same layout exactly as ``weight_dequant`` does (an fp32
product rounded once to bf16).

Warps: 0-3 wait for the kernel before, turn the LSEs into split weights and run the epilogue
(tensor memory lanes 0-127); 4 issues W's TMA and the MMAs; 5 waits and issues B's TMA; every warp
but 5 dequantizes the FP8 weight first.
"""

import os
from typing import Dict, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import dsl_user_op

@dsl_user_op
def globaltimer_lo(*, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type, [], "mov.u32 $0, %globaltimer_lo;", "=r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None) -> list:
    out = llvm.inline_asm(
        llvm.StructType.get_literal([cutlass.Int32.mlir_type] * 4),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(cutlass.Int32.mlir_type, out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ldg_cg_f32_if(addr, pred, default=0.0, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(pred).ir_value(loc=loc, ip=ip), cutlass.Float32(default).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.f32 $0, $3; @p ld.global.cg.f32 $0, [$1]; }",
            "=f,l,r,f",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def pack_bf16x2(lo: cutlass.Float32, hi: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(lo).ir_value(loc=loc, ip=ip), cutlass.Float32(hi).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 a, b; cvt.rn.bf16.f32 a, $1; cvt.rn.bf16.f32 b, $2; mov.b32 $0, {a, b}; }",
            "=r,f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc, ip=ip,
        )
    )


@dsl_user_op
def st_global_i32(addr, val, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )


@cute.jit
def f32_bits(x):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(x).ir_value()],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def bits_f32(x):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int32(x).ir_value()],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


LAT = 512
M_TILE = 128
K_TILE = 64
K_STAGES = LAT // K_TILE
EPI_THREADS = 128
THREADS = 256
MMA_WARP = 4
B_WARP = 5
# The FP8 weight's dequantization: every warp but B's (before its dependency wait).
CONV_THREADS = THREADS - 32
# Named barriers (0: the CTA, 1: the tensor memory address).
EPI_BAR = 2
# B columns per CTA at most (rows x splits; shared memory: W 128 KB + 1 KB per column).
MAX_COLS = 96
# The e4m3 W tile (64 KB) is staged in shared memory before its dequantization: with at most this
# many B columns.
W8_MAX_COLS = 32
W8_CHUNKS = 4
# With ``trace``: per CTA (``block_idx.y x grid.x + block_idx.x``) the global timer at its start,
# W ready, the dependency wait's return, B landed, the accumulator ready, its end, the split
# weights ready, the accumulator in registers.
TRACE_EVENTS = 8
TRACE_ENV = "TRTLLM_FLOODGATE_VABS_TRACE"


def n_tile_for(cols: int) -> int:
    """The MMA's N (B columns, a multiple of 16) for ``cols`` columns."""
    assert 1 <= cols <= MAX_COLS
    return max(16, -(-cols // 16) * 16)


@dsl_user_op
def st_shared_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st_shared_b32(addr, w, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def ld_shared_b32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bulk_copy_g2s(smem_addr, gmem_addr, nbytes, mbar_addr, *, loc=None, ip=None):
    """``nbytes`` (a multiple of 16) from global ``gmem_addr`` to this CTA's shared ``smem_addr``,
    completing on the mbarrier at ``mbar_addr`` (transaction bytes)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def e4m3x2_scaled_bf16x2(w16, scale, *, loc=None, ip=None):
    """Two e4m3 values (the low 16 bits of ``w16``, the first in the low byte) times ``scale`` in
    fp32, as a bf16x2 word rounded to nearest (the first value in the low half)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [
                cutlass.Int32(w16).ir_value(loc=loc, ip=ip),
                cutlass.Float32(scale).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b16 lo; .reg .b32 h2; .reg .f16 a, b; .reg .f32 fa, fb;\n"
            "cvt.u16.u32 lo, $1;\n"
            "cvt.rn.f16x2.e4m3x2 h2, lo;\n"
            "mov.b32 {a, b}, h2;\n"
            "cvt.f32.f16 fa, a; cvt.f32.f16 fb, b;\n"
            "mul.f32 fa, fa, $2; mul.f32 fb, fb, $2;\n"
            "cvt.rn.bf16x2.f32 $0, fb, fa; }",
            "=r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def st_global_b16(addr, w, *, loc=None, ip=None):
    """The low 16 bits of ``w`` to global ``addr``."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; st.global.b16 [$0], lo; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class FloodgateVAbsorb:
    """``out = latent @ W^T`` per head (module docstring), ``n_tile`` B columns per CTA."""

    def __init__(
        self, heads: int, v_dim: int, n_tile: int, merge: bool, w_fp8: bool, pdl: bool = True,
        trace: bool = False, slot_heads: int = 128,
    ):  # fmt: skip
        assert v_dim % M_TILE == 0 and n_tile % 16 == 0 and n_tile <= MAX_COLS
        assert not w_fp8 or n_tile <= W8_MAX_COLS
        self.heads = heads
        self.v_dim = v_dim
        self.n_tile = n_tile
        self.merge = merge
        self.slot_heads = slot_heads
        self.w_fp8 = w_fp8
        self.pdl = pdl
        self.trace = trace
        self.mma_tiler = (M_TILE, n_tile, K_TILE)
        self.tmem_cols = max(32, 1 << (n_tile - 1).bit_length())

    def _tiled_mma(self):
        return sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )

    @cute.jit
    def __call__(
        self,
        w: Optional[cute.Tensor],  # (V, 512, H) bf16, K-major; None with w_fp8
        w8: Optional[cute.Tensor],  # flat e4m3 bytes of [H, V, 512] (w_fp8)
        w_scale: Optional[cute.Tensor],  # flat fp32 [H, V / 128, 4] (w_fp8)
        b: cute.Tensor,  # (columns, 512, heads) bf16, K-major: the partials or the latent rows
        lse: Optional[cute.Tensor],  # merge: flat fp32 LSEs at slot x slot_heads + head
        out: cute.Tensor,  # flat bf16 [rows, H, V]
        rows: cutlass.Int32,
        split_kv: cutlass.Int32,
        stamps: Optional[cute.Tensor],  # with ``trace``: int32 [CTAs, TRACE_EVENTS]
        stream: cuda.CUstream,
    ):
        tiled_mma = self._tiled_mma()
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, K_STAGES
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, K_STAGES
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a = None
        tma_tensor_a = None
        if cutlass.const_expr(not self.w_fp8):
            a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                w,
                cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                self.mma_tiler,
                tiled_mma,
                cluster_layout_vmnk.shape,
            )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            cute.slice_(b_smem_layout_staged, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        self.a_stage_bytes = M_TILE * K_TILE * 2
        self.b_stage_bytes = self.n_tile * K_TILE * 2
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            a_smem_layout_staged,
            b_smem_layout_staged,
            cluster_layout_vmnk,
            w8,
            w_scale,
            lse,
            out,
            rows,
            split_kv,
            stamps,
        ).launch(
            grid=(self.v_dim // M_TILE, self.heads, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _a_chunk_addr(self, sA_base, m, k):
        """Byte address of the 16-byte chunk holding A's (m, k .. k + 7) (k a multiple of 8): stage
        k / 64 (16 KB), 8-row atoms of 1 KB, 128-byte rows with their 16-byte chunks swizzled by the
        row within the atom (SW128, K-major)."""
        kk = k % K_TILE
        return (
            sA_base
            + (k // K_TILE) * (M_TILE * K_TILE * 2)
            + (m // 8) * 1024
            + (m % 8) * 128
            + (((kk // 8) ^ (m % 8)) * 16)
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: Optional[cute.CopyAtom],
        mA_mkl: Optional[cute.Tensor],
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        cluster_layout_vmnk: cute.Layout,
        w8: Optional[cute.Tensor],
        w_scale: Optional[cute.Tensor],
        lse: Optional[cute.Tensor],
        out: cute.Tensor,
        rows: cutlass.Int32,
        split_kv: cutlass.Int32,
        stamps: Optional[cute.Tensor],
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, head, _ = cute.arch.block_idx()
        self._stamp(stamps, tidx, 0, 0)

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, K_STAGES]
            b_full: cute.struct.MemRange[cutlass.Int64, K_STAGES]
            w8_full: cute.struct.MemRange[cutlass.Int64, W8_CHUNKS]
            a_conv: cutlass.Int64
            acc_full: cutlass.Int64
            tmem_dealloc: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # merge: the split weight of every B column (first its LSE), and its 2^(lse - max).
            wts: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAX_COLS], 16]
            evs: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, MAX_COLS], 16]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(
            element_type=cutlass.BFloat16,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=cutlass.BFloat16,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sW8 = None
        if cutlass.const_expr(self.w_fp8):
            sW8 = smem.allocate_tensor(
                element_type=cutlass.Uint8,
                layout=cute.make_layout(M_TILE * LAT),
                byte_alignment=128,
            )
        a_full = storage.a_full.data_ptr()
        b_full = storage.b_full.data_ptr()
        w8_full = storage.w8_full.data_ptr()
        a_conv = storage.a_conv.ptr
        acc_full = storage.acc_full.ptr
        wts_base = cutlass.Int32(storage.wts.data_ptr().toint())
        evs_base = cutlass.Int32(storage.evs.data_ptr().toint())
        if warp_idx == MMA_WARP:
            if cutlass.const_expr(not self.w_fp8):
                cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(K_STAGES):
                    cute.arch.mbarrier_init(a_full + s, 1)
                    cute.arch.mbarrier_init(b_full + s, 1)
                for c in cutlass.range_constexpr(W8_CHUNKS):
                    cute.arch.mbarrier_init(w8_full + c, 1)
                cute.arch.mbarrier_init(a_conv, CONV_THREADS)
                cute.arch.mbarrier_init(acc_full, 1)
        cute.arch.mbarrier_init_fence()
        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=MMA_WARP,
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc.ptr,
        )
        cute.arch.barrier()
        # (The allocator acts in its warp only; every thread keeps its column count.)
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        thr_mma = tiled_mma.get_slice(0)

        if cutlass.const_expr(self.w_fp8):
            # The FP8 weight dequantized into A by every warp but B's, before any dependency
            # wait: the e4m3 tile (128 rows of 512 bytes, contiguous) in W8_CHUNKS bulk copies,
            # 16 bytes per task with their 128 x 128 block's scale into bf16 (an fp32 product
            # rounded once, as weight_dequant) as soon as its chunk landed.
            row0 = cutlass.Int64(head) * self.v_dim + m_tile * M_TILE
            chunk_bytes = M_TILE * LAT // W8_CHUNKS
            w8_stage = cutlass.Int32(sW8.iterator.toint())
            sA_base = cutlass.Int32(sA.iterator.toint())
            if warp_idx == MMA_WARP:
                with cute.arch.elect_one():
                    for c in cutlass.range_constexpr(W8_CHUNKS):
                        cute.arch.mbarrier_arrive_and_expect_tx(w8_full + c, chunk_bytes)
                        bulk_copy_g2s(
                            w8_stage + c * chunk_bytes,
                            w8.iterator.toint() + row0 * LAT + c * chunk_bytes,
                            chunk_bytes,
                            cutlass.Int32((w8_full + c).toint()),
                        )
            if warp_idx != B_WARP:
                ctid = tidx
                if warp_idx > B_WARP:
                    ctid = tidx - 32
                sc_base = (
                    w_scale.iterator.toint()
                    + (cutlass.Int64(head) * (self.v_dim // 128) + m_tile) * (LAT // 128) * 4
                )
                scales = [ldg_cg_f32_if(sc_base + kb * 4, cutlass.Int32(1)) for kb in range(4)]
                for q in cutlass.range(ctid, M_TILE * LAT // 16, CONV_THREADS, unroll=2):
                    m = q // (LAT // 16)
                    k = (q % (LAT // 16)) * 16
                    kb = k // 128
                    scale = scales[0]
                    if kb == 1:
                        scale = scales[1]
                    if kb == 2:
                        scale = scales[2]
                    if kb == 3:
                        scale = scales[3]
                    cute.arch.mbarrier_wait(w8_full + m // (M_TILE // W8_CHUNKS), 0)
                    words = ld_shared_v4(w8_stage + m * LAT + k)
                    packed = []
                    for e in cutlass.range_constexpr(4):
                        packed.append(e4m3x2_scaled_bf16x2(words[e], scale))
                        packed.append(e4m3x2_scaled_bf16x2(words[e] >> 16, scale))
                    st_shared_v4(self._a_chunk_addr(sA_base, m, k), *packed[0:4])
                    st_shared_v4(self._a_chunk_addr(sA_base, m, k + 8), *packed[4:8])
                # The generic-proxy A stores before the MMAs read them.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(a_conv)
                self._stamp(stamps, tidx, 1, MMA_WARP * 32)

        if warp_idx == MMA_WARP:
            # ---------------- W's TMA (bf16) and the MMAs ----------------
            if cutlass.const_expr(not self.w_fp8):
                gA_mkl = cute.local_tile(
                    mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
                )
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    0,
                    cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr_mma.partition_A(gA_mkl), 0, 3),
                )
                tAgA = tAgA[(None, m_tile, None, head)]
                for s in cutlass.range_constexpr(K_STAGES):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(a_full + s, self.a_stage_bytes)
                    cute.copy(tma_atom_a, tAgA[(None, s)], tAsA[(None, s)], tma_bar_ptr=a_full + s)
                self._stamp(stamps, tidx, 1, MMA_WARP * 32)
            else:
                cute.arch.mbarrier_wait(a_conv, 0)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for s in cutlass.range_constexpr(K_STAGES):
                if cutlass.const_expr(not self.w_fp8):
                    cute.arch.mbarrier_wait(a_full + s, 0)
                cute.arch.mbarrier_wait(b_full + s, 0)
                if cutlass.const_expr(s == K_STAGES - 1):
                    self._stamp(stamps, tidx, 3, MMA_WARP * 32)
                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, kb, s)],
                        tCrB[(None, None, kb, s)],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(acc_full)
        elif warp_idx == B_WARP:
            # ---------------- B's TMA, once the kernel before completed ----------------
            gB_nkl = cute.local_tile(
                mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gB_nkl), 0, 3),
            )
            tBgB = tBgB[(None, 0, None, head)]
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            for s in cutlass.range_constexpr(K_STAGES):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + s, self.b_stage_bytes)
                cute.copy(tma_atom_b, tBgB[(None, s)], tBsB[(None, s)], tma_bar_ptr=b_full + s)
        elif warp_idx < MMA_WARP:
            # ---------------- Epilogue warps: split weights, then the output ----------------
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            self._stamp(stamps, tidx, 2, 0)
            if cutlass.const_expr(self.merge):
                # Column c = r x split_kv + s: its LSE (one load per thread), then its weight
                # 2^(lse - max) / sum over its row's splits; columns past rows x split_kv (TMA's
                # zero fill) weigh 0.
                cols = rows * split_kv
                lse_base = lse.iterator.toint()
                c = tidx
                lv = ldg_cg_f32_if(
                    lse_base + (cutlass.Int64(c) * self.slot_heads + head) * 4,
                    cutlass.Int32(c < cols),
                )
                if c < MAX_COLS:
                    st_shared_b32(wts_base + c * 4, f32_bits(lv))
                cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
                # This column's row is columns [r0, r1): its 16-byte groups of four columns, one
                # load per group, the columns of other rows masked. First the row's maximum and
                # this column's 2^(lse - max) (one exp2 per thread, to ``evs``), then the row's
                # sum of those.
                r0 = (c // split_kv) * split_kv
                r1 = r0 + split_kv
                g0 = r0 // 4
                groups = (r1 + 3) // 4 - g0
                ev = cutlass.Float32(0.0)
                if c < cols:
                    lmax = cutlass.Float32(-cutlass.Float32.inf)
                    for g in cutlass.range(groups, unroll=1):
                        lse4 = ld_shared_v4(wts_base + (g0 + g) * 16)
                        j0 = (g0 + g) * 4
                        for e in cutlass.range_constexpr(4):
                            lmax = cute.arch.fmax(
                                lmax,
                                bits_f32(lse4[e])
                                if (j0 + e >= r0) & (j0 + e < r1)
                                else cutlass.Float32(-cutlass.Float32.inf),
                            )
                    if lmax == -cutlass.Float32.inf:
                        lmax = cutlass.Float32(0.0)
                    ev = cute.math.exp2(lv - lmax, fastmath=True)
                if c < MAX_COLS:
                    st_shared_b32(evs_base + c * 4, f32_bits(ev))
                cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
                wt = cutlass.Float32(0.0)
                if c < cols:
                    total = cutlass.Float32(0.0)
                    for g in cutlass.range(groups, unroll=1):
                        ev4 = ld_shared_v4(evs_base + (g0 + g) * 16)
                        j0 = (g0 + g) * 4
                        for e in cutlass.range_constexpr(4):
                            total = total + (
                                bits_f32(ev4[e])
                                if (j0 + e >= r0) & (j0 + e < r1)
                                else cutlass.Float32(0.0)
                            )
                    if total > 0.0:
                        wt = ev * cute.arch.rcp_approx(total)
                if c < MAX_COLS:
                    st_shared_b32(wts_base + c * 4, f32_bits(wt))
                cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
                self._stamp(stamps, tidx, 6, 0)
            cute.arch.mbarrier_wait(acc_full, 0)
            self._stamp(stamps, tidx, 4, 0)

            # Accumulator rows (V) to threads, B columns to registers.
            t2r_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), cutlass.Float32
            )
            tAcc = tCtAcc[((None, None), 0, 0)]
            t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc)
            thr_t2r = t2r.get_slice(tidx)
            tTR_c = thr_t2r.partition_D(cute.make_identity_tensor((M_TILE, self.n_tile)))
            tTR_r = cute.make_fragment_like(tTR_c, cutlass.Float32)
            cute.copy(t2r, thr_t2r.partition_S(tAcc), tTR_r)
            self._stamp(stamps, tidx, 7, 0)
            out_base = out.iterator.toint()
            v_off = cutlass.Int64(head) * self.v_dim + m_tile * M_TILE + tTR_c[0][0]
            if cutlass.const_expr(self.merge):
                # Column c = row x split_kv + split (the registers in column order): every
                # column's weight loaded first; a row's weighted sum is stored at its last split.
                wv = []
                for g in cutlass.range_constexpr(self.n_tile // 4):
                    wv += ld_shared_v4(wts_base + g * 16)
                acc = cutlass.Float32(0.0)
                s_idx = cutlass.Int32(0)
                row_addr = out_base + v_off * 2
                row_step = cutlass.Int64(self.heads) * self.v_dim * 2
                r_idx = cutlass.Int32(0)
                for i in cutlass.range_constexpr(cute.size(tTR_r)):
                    # A column of weight 0 (an empty split's stale partial) is skipped, not
                    # multiplied: it may hold non-finite values.
                    if wv[i] != 0:
                        acc = acc + bits_f32(wv[i]) * tTR_r[i]
                    s_idx = s_idx + 1
                    if s_idx == split_kv:
                        if r_idx < rows:
                            st_global_b16(row_addr, pack_bf16x2(acc, acc))
                        acc = cutlass.Float32(0.0)
                        s_idx = cutlass.Int32(0)
                        r_idx = r_idx + 1
                        row_addr = row_addr + row_step
            else:
                for i in cutlass.range_constexpr(cute.size(tTR_r)):
                    c = tTR_c[i][1]
                    if c < rows:
                        st_global_b16(
                            out_base + ((cutlass.Int64(c) * self.heads) * self.v_dim + v_off) * 2,
                            pack_bf16x2(tTR_r[i], tTR_r[i]),
                        )

        cute.arch.barrier()
        self._stamp(stamps, tidx, 5, 0)
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)

    @cute.jit
    def _stamp(self, stamps, tidx, k: int, who: int):
        """With ``trace``: event ``k`` of this CTA (thread ``who``) at the global timer."""
        if cutlass.const_expr(self.trace):
            if tidx == who:
                bx, by, _ = cute.arch.block_idx()
                cta = by * (self.v_dim // M_TILE) + bx
                st_global_i32(
                    stamps.iterator.toint() + (cutlass.Int64(cta) * TRACE_EVENTS + k) * 4,
                    globaltimer_lo(),
                )


class VAbsorbRunner:
    """Compiled :class:`FloodgateVAbsorb` per (heads, V, B columns, merge, slot heads, w_fp8,
    pdl, trace)."""

    cache: Dict[tuple, object] = {}
    # With TRTLLM_FLOODGATE_VABS_TRACE=1: the last launch's stamps (int32 [CTAs, TRACE_EVENTS]).
    stamps: Optional[torch.Tensor] = None

    @classmethod
    def run(
        cls,
        out: torch.Tensor,  # [rows, H, V] bf16, contiguous
        w: Optional[torch.Tensor] = None,  # [H, V, 512] bf16
        w8: Optional[torch.Tensor] = None,  # [H, V, 512] e4m3
        w_scale: Optional[torch.Tensor] = None,  # [H, V / 128, 4] fp32
        latent: Optional[torch.Tensor] = None,  # [rows, H, 512] bf16
        workspace: Optional[torch.Tensor] = None,  # the fused kernel's split-KV bytes (deferred)
        split_kv: int = 1,
        lse_off: int = 0,
        slot_heads: int = 128,
        pdl: bool = True,
    ) -> None:
        rows, h, v = out.shape
        assert out.is_contiguous()
        merge = workspace is not None
        assert merge or latent is not None
        assert split_kv >= 1
        cols = rows * split_kv if merge else rows
        n_tile = n_tile_for(cols)
        w_fp8 = w8 is not None and n_tile <= W8_MAX_COLS
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

        def flat(x, align=16):
            return cute.runtime.from_dlpack(
                x.reshape(-1), assumed_align=align
            ).mark_layout_dynamic()

        def k_major(x):
            # (N or M, 512, L) with K contiguous: a TMA operand.
            return cute.runtime.from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)

        if w_fp8:
            wt = None
        else:
            if w is None:
                # The bf16 weight of an FP8 one (more B columns than its staging allows).
                raise ValueError("the bf16 weight is needed for more than W8_MAX_COLS columns")
            wt = k_major(w.permute(1, 2, 0))
        if merge:
            assert h <= slot_heads
            n = cols * slot_heads
            parts = workspace[: n * LAT * 2].view(torch.bfloat16).view(cols, slot_heads, LAT)
            bt = k_major(parts.permute(0, 2, 1))
            lse = flat(workspace[lse_off : lse_off + n * 4].view(torch.float32), 4)
        else:
            bt = k_major(latent.permute(0, 2, 1))
            lse = None
        trace = os.environ.get(TRACE_ENV, "0") == "1"
        if trace and cls.stamps is None:
            # One buffer for every launch (captured graphs keep its address).
            cls.stamps = torch.zeros(1024, TRACE_EVENTS, dtype=torch.int32, device=out.device)
        assert not trace or h * (v // M_TILE) <= cls.stamps.shape[0]
        args = [
            wt,
            flat(w8.view(torch.uint8)) if w_fp8 else None,
            flat(w_scale, 4) if w_fp8 else None,
            bt,
            lse,
            flat(out),
            cutlass.Int32(rows),
            cutlass.Int32(split_kv),
            flat(cls.stamps, 4) if trace else None,
            stream,
        ]
        key = (h, v, n_tile, merge, slot_heads, w_fp8, pdl, trace)
        if key not in cls.cache:
            cls.cache[key] = cute.compile(
                FloodgateVAbsorb(h, v, n_tile, merge, w_fp8, pdl, trace, slot_heads),
                *args,
                options="--opt-level 2",
            )
        cls.cache[key](*args)
