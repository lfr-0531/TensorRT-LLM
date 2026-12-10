# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MLA generation RoPE, FP8 query quantization and latent-KV append in one CuTe DSL kernel.

The generation-row work of ``applyMLARopeAndAssignQKVKernelGeneration`` with an FP8 MLA KV cache
and unit scales, for the Floodgate fused decode path:

* ``quant_q[t, h, :512] = fp8(fused_q[t, h, :512])`` (the absorbed q_nope, bf16);
* ``quant_q[t, h, 512:] = fp8(bf16(rope(q_pe[t, h])))``;
* the token's KV row in the paged pool: ``fp8(latent[t, :512])`` and
  ``fp8(bf16(rope(latent[t, 512:])))``,

where ``rope`` rotates element pairs ``(2 p, 2 p + 1)`` by ``cos_sin[pos, p]`` in fp32 and
token ``j`` of request ``b`` (``n`` tokens per request) is at position ``kv_len[b] - n + j``.
The trtllm-gen scheduler outputs of the C++ kernel (tile counter, cumulative sequence lengths,
bmm scales) are not produced: the fused path does not use them.

The kernel is a programmatic dependent launch that lets its own dependents launch at its start
(they wait for it before reading what it writes), so their prologue overlaps it.
"""

from typing import Dict

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

LAT, ROPE = 512, 64
D = LAT + ROPE
HEADS_PER_CTA = 4
VECS = D // 8  # 16-byte bf16 vectors per row


@dsl_user_op
def ld_global_s32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r, l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ld_global_v4(addr, *, loc=None, ip=None):
    """Four 32-bit words at global ``addr`` (16-byte aligned)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([cutlass.Int32.mlir_type] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Int32(llvm.extractvalue(cutlass.Int32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def cvt_e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Four fp32 values as four packed e4m3 bytes (``a`` in the lowest byte), saturating."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
            "{ .reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi}; }",
            "=r, f, f, f, f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bf16_lo(w, *, loc=None, ip=None):
    """The low bf16 half of ``w`` as fp32."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "shl.b32 $0, $1, 16;",
            "=f, r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bf16_hi(w, *, loc=None, ip=None):
    """The high bf16 half of ``w`` as fp32."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "and.b32 $0, $1, 0xffff0000;",
            "=f, r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def st_global_v2(addr, w0, w1, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (w0, w1)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_f32x2(addr, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 2),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(2)
    ]


@dsl_user_op
def rope_pair_bf16(x, y, c, s, *, loc=None, ip=None):
    """``bf16x2(c x - s y, c y + s x)`` as one word (first value low), rounded as nvcc compiles
    ``rotary_embedding_transform``: ``fma(c, x, -rn(s y))`` and ``fma(s, x, rn(c y))``."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (x, y, c, s)],
            "{ .reg .f32 a, b, t; mul.rn.f32 t, $4, $2; neg.f32 t, t; fma.rn.f32 a, $3, $1, t; "
            "mul.rn.f32 t, $3, $2; fma.rn.f32 b, $4, $1, t; cvt.rn.bf16x2.f32 $0, b, a; }",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class RopeQuantAppend:
    """See the module docstring. Grid: (tokens, heads / 4 + 1); the last column writes KV rows."""

    def __init__(self, num_heads: int, tokens_per_block: int):
        assert num_heads % HEADS_PER_CTA == 0
        self.h = num_heads
        self.tpb = tokens_per_block
        self.threads = HEADS_PER_CTA * VECS

    @cute.jit
    def __call__(
        self,
        fused_q: cute.Tensor,  # [T * H, 576] bf16 (the first 512 columns hold q_nope absorbed)
        q_pe: cute.Tensor,  # [T, H, 64] bf16, any token / head stride
        latent: cute.Tensor,  # [T, 576] bf16
        cos_sin: cute.Tensor,  # [positions, 128] fp32: (cos, sin) of pair p at 2 p
        kv_lens: cute.Tensor,  # [B] int32, keys of each request including this step's
        block_table: cute.Tensor,  # [B, max_blocks] int32
        quant_q: cute.Tensor,  # [T * H, 576] fp8 (as uint8)
        pool: cute.Tensor,  # [rows, 576] fp8 (as uint8): the layer's pool view
        tokens: cutlass.Int32,
        n: cutlass.Int32,
        block_scale: cutlass.Int32,
        block_offset: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            fused_q, q_pe, latent, cos_sin, kv_lens, block_table, quant_q, pool, n, block_scale,
            block_offset,
        ).launch(
            grid=(tokens, self.h // HEADS_PER_CTA + 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )  # fmt: skip

    @cute.jit
    def _rope_vec(self, src, cs_row, d0):
        """Four rotated bf16 pairs (dims ``d0 .. d0 + 7`` of a 64-dim rope vector at ``src``) as
        eight e4m3 bytes in two words."""
        w = ld_global_v4(src)
        r = []
        for e in cutlass.range_constexpr(4):
            cs = ld_global_f32x2(cs_row + (d0 // 2 + e) * 8)
            r.append(rope_pair_bf16(bf16_lo(w[e]), bf16_hi(w[e]), cs[0], cs[1]))
        return (
            cvt_e4m3x4(bf16_lo(r[0]), bf16_hi(r[0]), bf16_lo(r[1]), bf16_hi(r[1])),
            cvt_e4m3x4(bf16_lo(r[2]), bf16_hi(r[2]), bf16_lo(r[3]), bf16_hi(r[3])),
        )

    @cute.jit
    def _quant_vec(self, src):
        """Eight bf16 values at ``src`` as eight e4m3 bytes in two words."""
        w = ld_global_v4(src)
        return (
            cvt_e4m3x4(bf16_lo(w[0]), bf16_hi(w[0]), bf16_lo(w[1]), bf16_hi(w[1])),
            cvt_e4m3x4(bf16_lo(w[2]), bf16_hi(w[2]), bf16_lo(w[3]), bf16_hi(w[3])),
        )

    @cute.kernel
    def kernel(
        self,
        fused_q: cute.Tensor,
        q_pe: cute.Tensor,
        latent: cute.Tensor,
        cos_sin: cute.Tensor,
        kv_lens: cute.Tensor,
        block_table: cute.Tensor,
        quant_q: cute.Tensor,
        pool: cute.Tensor,
        n: cutlass.Int32,
        block_scale: cutlass.Int32,
        block_offset: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok, col, _ = cute.arch.block_idx()
        # Dependents may launch now; they wait for this grid before reading its outputs.
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        req = tok // n
        pos = ld_global_s32(kv_lens.iterator.toint() + cutlass.Int64(req) * 4) - n + tok % n
        cs_row = cos_sin.iterator.toint() + cutlass.Int64(pos) * (cos_sin.stride[0] * 4)
        if col < self.h // HEADS_PER_CTA:
            head = col * HEADS_PER_CTA + tidx // VECS
            v = tidx % VECS
            dst = quant_q.iterator.toint() + cutlass.Int64(tok * self.h + head) * D + v * 8
            if v < LAT // 8:
                w = self._quant_vec(
                    fused_q.iterator.toint() + (cutlass.Int64(tok * self.h + head) * D + v * 8) * 2
                )
                st_global_v2(dst, w[0], w[1])
            else:
                d0 = (v - LAT // 8) * 8
                src = (
                    q_pe.iterator.toint()
                    + (
                        cutlass.Int64(tok) * q_pe.stride[0]
                        + cutlass.Int64(head) * q_pe.stride[1]
                        + d0
                    )
                    * 2
                )
                w = self._rope_vec(src, cs_row, d0)
                st_global_v2(dst, w[0], w[1])
        else:
            if tidx < VECS:
                v = tidx
                blk = ld_global_s32(
                    block_table.iterator.toint()
                    + (cutlass.Int64(req) * block_table.stride[0] + pos // self.tpb) * 4
                )
                row = (cutlass.Int64(blk) * block_scale + block_offset) * self.tpb + pos % self.tpb
                dst = pool.iterator.toint() + row * D + v * 8
                src_row = latent.iterator.toint() + cutlass.Int64(tok) * latent.stride[0] * 2
                if v < LAT // 8:
                    w = self._quant_vec(src_row + v * 16)
                    st_global_v2(dst, w[0], w[1])
                else:
                    d0 = (v - LAT // 8) * 8
                    w = self._rope_vec(src_row + (LAT + d0) * 2, cs_row, d0)
                    st_global_v2(dst, w[0], w[1])


class RopeQuantAppendRunner:
    cache: Dict[tuple, object] = {}

    @classmethod
    def run(
        cls,
        fused_q: torch.Tensor,  # [T, H, 576] bf16
        q_pe: torch.Tensor,  # [T, H, 64] bf16
        latent: torch.Tensor,  # [T, 576] bf16
        cos_sin: torch.Tensor,  # [positions, 128] (or flat) fp32
        kv_lens: torch.Tensor,  # [B] int32
        block_table: torch.Tensor,  # [B, max_blocks] int32
        quant_q: torch.Tensor,  # [T, H, 576] fp8 / uint8
        pool: torch.Tensor,  # [rows, 576] fp8 / uint8
        n: int,
        tokens_per_block: int,
        block_scale: int,
        block_offset: int,
    ) -> None:
        t, h, _ = fused_q.shape
        cs = cos_sin.view(-1, 2 * ROPE)
        qq = quant_q.view(torch.uint8).view(t * h, D)
        pl = pool.view(torch.uint8).view(-1, D)
        fq = fused_q.view(t * h, D)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        key = (h, tokens_per_block)

        def dyn(x, lead, align=16):
            return cute.runtime.from_dlpack(x, assumed_align=align).mark_layout_dynamic(
                leading_dim=lead
            )

        if key not in cls.cache:
            k = RopeQuantAppend(h, tokens_per_block)
            args = [
                dyn(fq, 1), dyn(q_pe, 2), dyn(latent, 1), dyn(cs, 1, 8), dyn(kv_lens, 0, 4),
                dyn(block_table, 1, 4), dyn(qq, 1), dyn(pl, 1), t, n, block_scale, block_offset,
                stream,
            ]  # fmt: skip
            cls.cache[key] = cute.compile(k, *args, options="--opt-level 2")
        cls.cache[key](
            fq, q_pe, latent, cs, kv_lens, block_table, qq, pl, t, n, block_scale, block_offset,
            stream,
        )  # fmt: skip


__all__ = ["RopeQuantAppend", "RopeQuantAppendRunner"]
