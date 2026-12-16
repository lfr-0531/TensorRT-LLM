# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused decode-step DSA indexer projections and MLA generation RoPE for Floodgate Unfused V2.

Computes a decode step's FP8 indexer inputs in three launches:
1. ``_wkwp_splitk_kernel``: split-K TF32 ``wk | weights_proj`` GEMM from BF16 hidden states;
2. ``wq_b`` GEMM (unchanged);
3. ``_indexer_prep_kernel``: partial-sum reduction, ``k`` LayerNorm, Q/K RoPE, UE8M0 FP8
   quantization, index-K cache append, FP16-safe query/weight rescaling, row-state clearing, and
   (when eligible) folded MLA generation RoPE + latent-KV cache append.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm.logger import logger

from .floodgate_unfused_v2 import UNFUSED_V2_ENV

PREP_ENV = "TRTLLM_FLOODGATE_INDEXER_PREP"
MAX_TOKENS = 256
PREP_TRIGGERS_DEPENDENTS = False

_buffers: Dict[Tuple, torch.Tensor] = {}


def enabled() -> bool:
    return os.environ.get(PREP_ENV, os.environ.get(UNFUSED_V2_ENV, "0")) == "1"


def applies(
    indexer, hidden_states: torch.Tensor, qr: torch.Tensor, step: Optional[SimpleNamespace] = None
) -> bool:
    """Whether :func:`pre_indexer_proj` computes ``indexer``'s projections for these tokens."""
    tokens = hidden_states.shape[0]
    return (
        enabled()
        and not indexer.use_fp4
        and not indexer._indexer_bf16
        and indexer.head_dim == 128
        and (
            (indexer.rope_dim == 64 and indexer.rotary_emb is not None)
            or (indexer.rope_dim == 0 and indexer.rotary_emb is None)
        )
        and indexer.n_heads & (indexer.n_heads - 1) == 0
        and indexer.n_heads <= 128
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and hidden_states.shape[-1] % 1024 == 0
        and 0 < tokens
        and (tokens <= MAX_TOKENS or getattr(step, "decode_only", False))
        and indexer._fused_wk_wp_weight is not None
        and indexer._fused_wk_wp_weight.dtype == torch.float32
        and indexer.k_norm.weight.dtype in (torch.float32, torch.bfloat16)
        and indexer.k_norm.bias.dtype == indexer.k_norm.weight.dtype
    )


@triton.jit
def _wkwp_splitk_kernel(
    a_ptr,
    w_ptr,
    part_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    K_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
):
    """``part[s, m, n] = sum_{k in split s} a[m, k] w[n, k]``: bf16 ``a`` [M, K], fp32 ``w`` [N, K]
    rounded to TF32 (to nearest, as cuBLAS's TF32 GEMM rounds; ``a`` is exact in TF32), fp32
    sums."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = pid_s * K_SPLIT + tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm.to(tl.int64)[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn.to(tl.int64)[None, :] * K + rk[:, None]
    in_m = rm[:, None] < M
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for kk in tl.range(0, K_SPLIT // BLOCK_K, num_stages=STAGES):
        a = tl.load(a_ptrs + kk * BLOCK_K, mask=in_m, other=0.0).to(tl.float32)
        w = tl.load(w_ptrs + kk * BLOCK_K).to(tl.int32, bitcast=True)
        w = tl.inline_asm_elementwise(
            "cvt.rna.tf32.f32 $0, $1;", "=r,r", [w], dtype=tl.int32, is_pure=True, pack=1
        ).to(tl.float32, bitcast=True)
        acc = tl.dot(a, w, acc, input_precision="tf32")
    out = part_ptr + (pid_s * M + rm.to(tl.int64))[:, None] * N + rn[None, :]
    tl.store(out, acc, mask=in_m)


@triton.jit
def _rope_pair(x1, x2, c, s):
    """Production's RoPE of a pair (flashinfer: ``x c + (-/+ y) s`` in fp32, the second product
    rounded first), rounded to bf16 as the in-place rotation stores it."""
    o1 = tl.fma(x1, c, -(x2 * s))
    o2 = tl.fma(x2, c, x1 * s)
    return o1.to(tl.bfloat16).to(tl.float32), o2.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ue8m0_scale(amax):
    """``fused_cat_fp8``'s scale: the power of two at or above ``max(amax, 1e-12) / 448``."""
    ratio = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    bits = ratio.to(tl.int32, bitcast=True)
    exp_bits = (bits & 0x7F800000) + tl.where((bits & 0x007FFFFF) != 0, 0x00800000, 0)
    return exp_bits.to(tl.float32, bitcast=True)


@triton.jit
def _mla_rope_pair(x, y, c, s):
    """The MLA generation RoPE of pairs ``(x, y)`` as ``rope_quant_append`` rounds it
    (``fma(c, x, -rn(s y))``, ``fma(s, x, rn(c y))`` in fp32), rounded to bf16."""
    a = tl.fma(c, x, -(s * y))
    b = tl.fma(s, x, c * y)
    return a.to(tl.bfloat16).to(tl.float32), b.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mla_rope_append(
    tok,
    mq_ptr,
    mq_stride,
    lat_ptr,
    lat_stride,
    mcs_ptr,
    kvl_ptr,
    bt_ptr,
    bt_stride,
    pool_ptr,
    qq_ptr,
    rows,
    n,
    block_scale,
    block_offset,
    MH: tl.constexpr,
    MH_P2: tl.constexpr,
    NOPE: tl.constexpr,
    TPB: tl.constexpr,
):
    """``rope_quant_append``'s work on generation row ``tok`` (of ``rows``; ``n`` per request)
    but the query latent: the e4m3 bytes of its ``MH`` heads' rotated rope dimensions (bf16
    ``[NOPE | 64]`` head rows of the MLA query) at columns 512-575 of ``qq`` ``[rows, MH, 576]``,
    and its KV row (``fp8(latent[:512])``, ``fp8(rope(latent[512:]))``) in the paged pool, at
    position ``kv_len - n + tok % n`` of its request. Pairs are ``(2 p, 2 p + 1)``, rotated by
    ``(cos, sin)`` at ``mcs[pos, 2 p]`` (fp32 ``[positions, 128]``)."""
    if tok < rows:
        tok64 = tok.to(tl.int64)
        req = tok // n
        pos = tl.load(kvl_ptr + req) - n + tok % n
        p = tl.arange(0, 32)
        cs = mcs_ptr + pos.to(tl.int64) * 128 + 2 * p
        c = tl.load(cs)
        s = tl.load(cs + 1)
        h = tl.arange(0, MH_P2)
        in_h = h < MH
        d = tl.arange(0, 64)
        q = tl.load(
            mq_ptr + tok64 * mq_stride + h[:, None] * (NOPE + 64) + NOPE + d[None, :],
            mask=in_h[:, None],
            other=0.0,
        )
        x, y = tl.split(tl.reshape(q.to(tl.float32), [MH_P2, 32, 2]))
        a, b = _mla_rope_pair(x, y, c[None, :], s[None, :])
        qr = tl.reshape(tl.join(a, b), [MH_P2, 64]).to(tl.float8e4nv)
        tl.store(
            qq_ptr + (tok64 * MH + h[:, None]) * 576 + 512 + d[None, :],
            qr.to(tl.uint8, bitcast=True),
            mask=in_h[:, None],
        )
        blk = tl.load(bt_ptr + req.to(tl.int64) * bt_stride + pos // TPB)
        prow = pool_ptr + ((blk.to(tl.int64) * block_scale + block_offset) * TPB + pos % TPB) * 576
        lrow = lat_ptr + tok64 * lat_stride
        e = tl.arange(0, 512)
        kv = tl.load(lrow + e).to(tl.float32).to(tl.float8e4nv)
        tl.store(prow + e, kv.to(tl.uint8, bitcast=True))
        kx, ky = tl.split(tl.reshape(tl.load(lrow + 512 + d).to(tl.float32), [32, 2]))
        ka, kb = _mla_rope_pair(kx, ky, c, s)
        kr = tl.reshape(tl.join(ka, kb), [64]).to(tl.float8e4nv)
        tl.store(prow + 512 + d, kr.to(tl.uint8, bitcast=True))


@triton.jit
def _mla_rope_kernel(
    mq_ptr,
    mq_stride,
    lat_ptr,
    lat_stride,
    mcs_ptr,
    kvl_ptr,
    bt_ptr,
    bt_stride,
    pool_ptr,
    qq_ptr,
    rows,
    n,
    block_scale,
    block_offset,
    MH: tl.constexpr,
    MH_P2: tl.constexpr,
    NOPE: tl.constexpr,
    TPB: tl.constexpr,
):
    """:func:`_mla_rope_append` alone, one program per row."""
    _mla_rope_append(
        tl.program_id(0), mq_ptr, mq_stride, lat_ptr, lat_stride, mcs_ptr, kvl_ptr, bt_ptr,
        bt_stride, pool_ptr, qq_ptr, rows, n, block_scale, block_offset, MH, MH_P2, NOPE, TPB,
    )  # fmt: skip


@triton.jit
def _cache_offset(flat, d1, d2, d3, s0, s1, s2, s3):
    """Memory offset of flat index ``flat`` (int64) in a strided [d0, d1, d2, d3] view."""
    i3 = flat % d3
    flat = flat // d3
    i2 = flat % d2
    flat = flat // d2
    i1 = flat % d1
    i0 = flat // d1
    return i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3


@triton.jit
def _natural_rows(x1, x2, xp, H: tl.constexpr, NEOX: tl.constexpr):
    """``[H, 128]`` head rows in their natural element order from the RoPE pairs' first
    elements ``x1`` ``[H, 32]``, their second ones ``x2`` and the pass-through block ``xp``."""
    if NEOX:
        rope = tl.reshape(tl.permute(tl.join(x1, x2), [0, 2, 1]), [H, 64])
    else:
        rope = tl.reshape(tl.join(x1, x2), [H, 64])
    return tl.reshape(tl.permute(tl.join(rope, xp), [0, 2, 1]), [H, 128])


# The analytic gate's record bases and count words vary by layer and step: one compiled kernel
# for all (and no scalar of value 1 turned into a constant).
@triton.jit
def _indexer_prep_kernel(
    part_ptr,
    q_ptr,
    pos_ptr,
    cos_sin_ptr,
    ln_w_ptr,
    ln_b_ptr,
    qf8_ptr,
    qs_ptr,
    kf8_ptr,
    ks_ptr,
    w_ptr,
    rq_ptr,
    rw_ptr,
    clear_ptr,
    cache_ptr,
    slot_ptr,
    slot_s_ptr,
    M,
    clear_rows,
    scatter_rows,
    cd1,
    cd2,
    cd3,
    cs0,
    cs1,
    cs2,
    cs3,
    q_stride,
    ln_eps,
    w_factor,
    rq_max,
    mq_ptr,
    mq_stride,
    lat_ptr,
    lat_stride,
    mcs_ptr,
    kvl_ptr,
    bt_ptr,
    bt_stride,
    pool_ptr,
    qq_ptr,
    rope_rows,
    rope_n,
    block_scale,
    block_offset,
    SPLITS: tl.constexpr,
    SPLITS_P2: tl.constexpr,
    H: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NEOX: tl.constexpr,
    RESCALE: tl.constexpr,
    CLEAR: tl.constexpr,
    CLEAR_P2: tl.constexpr,
    SCATTER: tl.constexpr,
    MROPE: tl.constexpr,
    MH: tl.constexpr,
    MH_P2: tl.constexpr,
    NOPE: tl.constexpr,
    TPB: tl.constexpr,
):
    """Per-token decode indexer prep (program 0: key, program 1: queries/weights, program 2: MLA RoPE)."""
    tok = tl.program_id(0)
    tok64 = tok.to(tl.int64)
    N: tl.constexpr = 128 + H
    splits = tl.arange(0, SPLITS_P2)
    in_s = splits < SPLITS
    r32 = tl.arange(0, 32)
    n64 = tl.arange(0, 64)
    h = tl.arange(0, H)
    if NEOX:
        e1 = r32
        e2 = r32 + 32
    else:
        e1 = 2 * r32
        e2 = 2 * r32 + 1
    if HAS_ROPE:
        pos = tl.load(pos_ptr + tok).to(tl.int64)
        c = tl.load(cos_sin_ptr + pos * 64 + r32)
        s = tl.load(cos_sin_ptr + pos * 64 + 32 + r32)

    if tl.program_id(1) == 0:
        d128 = tl.arange(0, 128)
        ksum = tl.sum(
            tl.load(
                part_ptr + (splits[:, None] * M + tok64) * N + d128[None, :],
                mask=in_s[:, None],
                other=0.0,
            ),
            axis=0,
        )
        k = ksum.to(tl.bfloat16).to(tl.float32)
        mean = tl.sum(k, axis=0) * (1.0 / 128.0)
        var = tl.sum((k - mean) * (k - mean), axis=0) * (1.0 / 128.0)
        ln_w = tl.load(ln_w_ptr + d128).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + d128).to(tl.float32)
        kn = ((k - mean) * tl.rsqrt(var + ln_eps) * ln_w + ln_b).to(tl.bfloat16).to(tl.float32)
        kn_half = tl.reshape(kn, [2, 64])
        k_rot = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, kn_half, 0.0), axis=0)
        k_pass = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 1, kn_half, 0.0), axis=0)
        if NEOX:
            k_rot2 = tl.reshape(k_rot, [2, 32])
            k1 = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, k_rot2, 0.0), axis=0)
            k2 = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 1, k_rot2, 0.0), axis=0)
        else:
            k_rot2 = tl.reshape(k_rot, [32, 2])
            k1 = tl.sum(tl.where(tl.arange(0, 2)[None, :] == 0, k_rot2, 0.0), axis=1)
            k2 = tl.sum(tl.where(tl.arange(0, 2)[None, :] == 1, k_rot2, 0.0), axis=1)
        if HAS_ROPE:
            k1, k2 = _rope_pair(k1, k2, c, s)
        kamax = tl.maximum(
            tl.maximum(tl.max(tl.abs(k1), axis=0), tl.max(tl.abs(k2), axis=0)),
            tl.max(tl.abs(k_pass), axis=0),
        )
        kscale = _ue8m0_scale(kamax)
        kinv = 1.0 / kscale
        k1 = (k1 * kinv).to(tl.float8e4nv)
        k2 = (k2 * kinv).to(tl.float8e4nv)
        k_pass = (k_pass * kinv).to(tl.float8e4nv)
        kbase = kf8_ptr + tok64 * 128
        tl.store(kbase + e1, k1)
        tl.store(kbase + e2, k2)
        tl.store(kbase + 64 + n64, k_pass)
        tl.store(ks_ptr + tok64, kscale)
        if SCATTER:
            if tok < scatter_rows:
                slot = tl.load(slot_ptr + tok).to(tl.int64)
                slot_s = tl.load(slot_s_ptr + tok).to(tl.int64)
                o1 = _cache_offset(slot + e1, cd1, cd2, cd3, cs0, cs1, cs2, cs3)
                o2 = _cache_offset(slot + e2, cd1, cd2, cd3, cs0, cs1, cs2, cs3)
                op = _cache_offset(slot + 64 + n64, cd1, cd2, cd3, cs0, cs1, cs2, cs3)
                osc = _cache_offset(slot_s, cd1, cd2, cd3, cs0, cs1, cs2, cs3)
                tl.store(cache_ptr + o1, k1.to(tl.uint8, bitcast=True))
                tl.store(cache_ptr + o2, k2.to(tl.uint8, bitcast=True))
                tl.store(cache_ptr + op, k_pass.to(tl.uint8, bitcast=True))
                tl.store((cache_ptr + osc).to(tl.pointer_type(tl.float32)), kscale)
    elif tl.program_id(1) == 1:
        qrow = q_ptr + tok64 * q_stride + h[:, None] * 128
        q1 = tl.load(qrow + e1[None, :]).to(tl.float32)
        q2 = tl.load(qrow + e2[None, :]).to(tl.float32)
        qp = tl.load(qrow + 64 + n64[None, :]).to(tl.float32)
        wsum = tl.sum(
            tl.load(
                part_ptr + (splits[:, None] * M + tok64) * N + 128 + h[None, :],
                mask=in_s[:, None],
                other=0.0,
            ),
            axis=0,
        )
        if HAS_ROPE:
            q1, q2 = _rope_pair(q1, q2, c[None, :], s[None, :])
        qamax = tl.maximum(
            tl.maximum(tl.max(tl.abs(q1), axis=1), tl.max(tl.abs(q2), axis=1)),
            tl.max(tl.abs(qp), axis=1),
        )
        qscale = _ue8m0_scale(qamax)
        qinv = (1.0 / qscale)[:, None]
        q1 = (q1 * qinv).to(tl.float8e4nv)
        q2 = (q2 * qinv).to(tl.float8e4nv)
        qp = (qp * qinv).to(tl.float8e4nv)
        qbase = qf8_ptr + (tok64 * H + h[:, None]) * 128
        tl.store(qbase + e1[None, :], q1)
        tl.store(qbase + e2[None, :], q2)
        tl.store(qbase + 64 + n64[None, :], qp)
        tl.store(qs_ptr + tok64 * H + h, qscale)

        w = wsum * qscale * w_factor
        tl.store(w_ptr + tok64 * H + h, w)

        if RESCALE:
            x1 = q1.to(tl.float32)
            x2 = q2.to(tl.float32)
            xp = qp.to(tl.float32)
            ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1) + tl.sum(xp * xp, axis=1)
            mag = tl.maximum(tl.sqrt(ss), 1e-30)
            shift = tl.maximum(tl.ceil(tl.log2(mag / rq_max)), 0.0)
            down = tl.exp2(-shift)[:, None]
            rbase = rq_ptr + (tok64 * H + h[:, None]) * 128
            tl.store(rbase + e1[None, :], (x1 * down).to(tl.float8e4nv))
            tl.store(rbase + e2[None, :], (x2 * down).to(tl.float8e4nv))
            tl.store(rbase + 64 + n64[None, :], (xp * down).to(tl.float8e4nv))
            ws = w * tl.exp2(shift)
            w_abs_sum = tl.maximum(tl.sum(tl.abs(ws), axis=0), 1e-30)
            w_out = ws * tl.exp2(-tl.ceil(tl.log2(w_abs_sum)))
            tl.store(rw_ptr + tok64 * H + h, w_out.to(rw_ptr.dtype.element_ty))
        if CLEAR > 0:
            if tok < clear_rows:
                words = tl.arange(0, CLEAR_P2)
                tl.store(
                    clear_ptr + tok64 * CLEAR + words,
                    tl.zeros([CLEAR_P2], tl.int32),
                    mask=words < CLEAR,
                )
    elif MROPE:
        _mla_rope_append(
            tok, mq_ptr, mq_stride, lat_ptr, lat_stride, mcs_ptr, kvl_ptr, bt_ptr, bt_stride,
            pool_ptr, qq_ptr, rope_rows, rope_n, block_scale, block_offset, MH, MH_P2, NOPE, TPB,
        )  # fmt: skip


def _buffer(key: Tuple, shape, dtype, device) -> torch.Tensor:
    rows = 1 << (shape[0] - 1).bit_length()
    full = (key, rows, tuple(shape[1:]), dtype, device)
    if full not in _buffers:
        _buffers[full] = torch.empty((rows, *shape[1:]), dtype=dtype, device=device)
    return _buffers[full][: shape[0]]


def _gemm_config(m: int) -> dict:
    return dict(
        k_split=512 if m >= 512 else 256,
        block_m=16 if m <= 16 else 32,
        block_k=64,
        warps=4,
        stages=3 if m <= 64 or m >= 512 else 2,
    )


def wkwp_partials(
    hidden_states: torch.Tensor, w: torch.Tensor, config: Optional[dict] = None
) -> Tuple[torch.Tensor, int]:
    """Split-K partial sums ``[splits * tokens, n]`` of ``hidden_states @ w.T``."""
    m, hidden = hidden_states.shape
    n = w.shape[0]
    cfg = config or _gemm_config(m)
    k_split, block_k = cfg["k_split"], cfg["block_k"]
    assert hidden % k_split == 0 and k_split % block_k == 0
    splits = hidden // k_split
    block_n = 64 if n % 64 == 0 else 32
    assert n % block_n == 0
    part = _buffer(("part", splits), (splits * m, n), torch.float32, hidden_states.device)
    _wkwp_splitk_kernel[(triton.cdiv(m, cfg["block_m"]), n // block_n, splits)](
        hidden_states, w, part, m, K=hidden, N=n, K_SPLIT=k_split, BLOCK_M=cfg["block_m"],
        BLOCK_N=block_n, BLOCK_K=block_k, STAGES=cfg["stages"], num_warps=cfg["warps"],
    )  # fmt: skip
    return part, splits


def _mla_rope_args(rope: Optional[SimpleNamespace], dummy: torch.Tensor) -> SimpleNamespace:
    if rope is None:
        return SimpleNamespace(
            args=(dummy, 0, dummy, 0, dummy, dummy, dummy, 0, dummy, dummy, 0, 1, 0, 0),
            constexprs=dict(MH=1, MH_P2=1, NOPE=0, TPB=1),
        )
    rows, heads = rope.quant_q.shape[:2]
    nope = rope.mla_q.shape[-1] // heads - 64
    assert rope.mla_q.stride(-1) == 1 and rope.mla_q.shape[-1] == heads * (nope + 64)
    assert rope.latent.stride(-1) == 1 and rope.latent.shape[-1] == 576
    assert rope.quant_q.is_contiguous() and rope.quant_q.shape[2] == 576
    assert rope.cos_sin.is_contiguous() and rope.cos_sin.shape[-1] == 128
    assert rope.block_table.stride(-1) == 1 and rope.pool.is_contiguous()
    assert rope.mla_q.shape[0] >= rows and rope.latent.shape[0] >= rows
    return SimpleNamespace(
        args=(
            rope.mla_q, rope.mla_q.stride(0), rope.latent, rope.latent.stride(0), rope.cos_sin,
            rope.kv_lens, rope.block_table, rope.block_table.stride(0),
            rope.pool.view(torch.uint8), rope.quant_q.view(torch.uint8), rows, rope.n,
            rope.block_scale, rope.block_offset,
        ),
        constexprs=dict(
            MH=heads, MH_P2=triton.next_power_of_2(heads), NOPE=nope, TPB=rope.tokens_per_block
        ),
    )  # fmt: skip


def prep(
    indexer,
    part: torch.Tensor,
    splits: int,
    q: torch.Tensor,
    position_ids: torch.Tensor,
    states: Optional[torch.Tensor] = None,
    k_cache: Optional[SimpleNamespace] = None,
    rope: Optional[SimpleNamespace] = None,
):
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import FP16_SAFE_DOT

    m = q.shape[0]
    h = indexer.n_heads
    device = q.device
    assert q.stride(-1) == 1 and q.shape[-1] == h * 128
    assert part.shape == (splits * m, 128 + h)
    q_fp8 = torch.empty(m, h, 128, dtype=torch.float8_e4m3fn, device=device)
    q_scale = torch.empty(m, h, 1, dtype=torch.float32, device=device)
    k_fp8 = torch.empty(m, 128, dtype=torch.float8_e4m3fn, device=device)
    k_scale = torch.empty(m, 1, dtype=torch.float32, device=device)
    weights = torch.empty(m, h, dtype=torch.float32, device=device)
    rescale = states is not None
    step_state = getattr(rope, "step_state", None) if rope is not None else None
    if step_state is None and k_cache is not None:
        step_state = getattr(k_cache, "step_state", None)
    layer_idx = getattr(indexer, "layer_idx", 0)
    if rescale:
        rq = _buffer(("rq", h), (m, h, 128), torch.float8_e4m3fn, device)
        rw = _buffer(("rw", h), (m, h), torch.float16, device)
        clear_words = states.numel() // states.shape[0]
        rescaled = SimpleNamespace(q=rq, w=rw, states=states, tokens=m, layer_idx=layer_idx)
    else:
        rq, rw, clear_words = q_fp8, weights, 0
        rescaled = None
    scatter = k_cache is not None
    if step_state is not None:
        step_state.rescaled = rescaled
        step_state.k_cached_layer = layer_idx if scatter else -1
        step_state.prep_rope = rope
    if scatter:
        cache = k_cache.cache
        assert cache.dim() == 4 and cache.dtype == torch.uint8
        cache_args = (cache, k_cache.slot, k_cache.slot_scale, k_cache.tokens, *cache.shape[1:],
                      *cache.stride())  # fmt: skip
    else:
        cache_args = (k_fp8, k_fp8, k_fp8, 0, 1, 1, 1, 0, 0, 0, 0)
    mrope = _mla_rope_args(rope, part)
    rope_emb = indexer.rotary_emb
    has_rope = rope_emb is not None and indexer.rope_dim == 64
    pos_arg = position_ids.reshape(-1) if has_rope else part
    cs_arg = rope_emb.rotary_cos_sin.view(rope_emb.max_positions, -1) if has_rope else part
    _indexer_prep_kernel[(m, 3 if rope is not None else 2)](
        part, q, pos_arg, cs_arg,
        indexer.k_norm.weight, indexer.k_norm.bias, q_fp8, q_scale, k_fp8, k_scale, weights,
        rq, rw, states if rescale else weights, cache_args[0], cache_args[1], cache_args[2],
        m, states.shape[0] if rescale else 0, cache_args[3], *cache_args[4:], q.stride(0),
        indexer.k_norm.variance_epsilon, indexer.weight_scale_factor,
        FP16_SAFE_DOT / (128**0.5 * 448.0), *mrope.args, SPLITS=splits,
        SPLITS_P2=triton.next_power_of_2(splits), H=h, HAS_ROPE=has_rope,
        NEOX=rope_emb.is_neox if has_rope else False, RESCALE=rescale,
        CLEAR=clear_words, CLEAR_P2=triton.next_power_of_2(max(clear_words, 1)), SCATTER=scatter,
        MROPE=rope is not None, **mrope.constexprs, num_warps=4,
    )  # fmt: skip
    return q_fp8, k_fp8, k_scale, weights, q_scale


def pre_indexer_proj(
    indexer,
    qr: torch.Tensor,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    step: Optional[SimpleNamespace] = None,
):
    """Run ``indexer.pre_indexer_proj`` for FP8 Floodgate Unfused V2 in three launches."""
    logger.info_once(
        "Floodgate Unfused V2: DSA indexer projections in three launches "
        "(split-K wk|weights_proj GEMM, wq_b, fused indexer_prep)",
        key="floodgate_indexer_prep",
    )
    part, splits = wkwp_partials(hidden_states, indexer._fused_wk_wp_weight)
    q = indexer.wq_b(qr)
    return prep(
        indexer,
        part,
        splits,
        q,
        position_ids,
        step.states if step is not None else None,
        step.k_cache if step is not None else None,
        getattr(step, "rope", None),
    )


def step_inputs(
    mla,
    attn_metadata,
    tokens: int,
    mla_q: Optional[torch.Tensor] = None,
    latent_cache: Optional[torch.Tensor] = None,
) -> Optional[SimpleNamespace]:
    """Assemble per-step decode prep inputs (row states, index-K cache append, folded MLA RoPE)."""
    from .floodgate_unfused_v2 import _step_state, indexer_prep_states, prep_rope

    indexer = getattr(mla.mqa, "indexer", None)
    md = attn_metadata
    decode_only = md is not None and md.num_contexts == 0
    if indexer is None or not enabled() or (tokens > MAX_TOKENS and not decode_only):
        return None
    st = _step_state(md) if md is not None else None
    k_cache = None
    if (
        md is not None
        and md.kv_cache_manager is not None
        and getattr(md, "slot_mapping_fp8", None) is not None
        and md.slot_mapping_scale is not None
        and 0 < md.num_tokens <= tokens
    ):
        k_cache = SimpleNamespace(
            cache=md.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx),
            slot=md.slot_mapping_fp8,
            slot_scale=md.slot_mapping_scale,
            tokens=md.num_tokens,
            step_state=st,
        )
    states = indexer_prep_states(mla, md, tokens)
    rope = None
    if (
        states is not None
        and mla_q is not None
        and latent_cache is not None
        and tokens <= MAX_TOKENS
    ):
        rope = prep_rope(mla, md, tokens, mla_q, latent_cache)
        if rope is not None:
            rope.step_state = st
    return SimpleNamespace(
        states=states, k_cache=k_cache, rope=rope, decode_only=decode_only, step_state=st
    )


__all__ = [
    "MAX_TOKENS",
    "PREP_ENV",
    "PREP_TRIGGERS_DEPENDENTS",
    "applies",
    "enabled",
    "pre_indexer_proj",
    "prep",
    "step_inputs",
    "wkwp_partials",
]
