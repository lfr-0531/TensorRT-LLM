# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Floodgate Unfused V2 sparse decode (Kernel 1 scan_only + Kernel 2 attend_only)."""

import math
import os

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import floodgate_unfused_v2 as fgv2
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import (
    UnfusedV2DecodeRunner,
    VAbsorbRunner,
)
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import rescale_fp8_tokens


def _make_decode_inputs(
    num_reqs: int,
    rpr: int,
    ctx: int,
    heads: int,
    idx_heads: int,
    tpb: int = 64,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
):
    torch.manual_seed(seed)
    rows = num_reqs * rpr
    pages = ctx // tpb
    total_blocks = num_reqs * pages
    idx_kv = torch.zeros(total_blocks, tpb, 1, 132, dtype=torch.uint8, device=device)
    k_fp8 = (torch.randn(total_blocks, tpb, 128, device=device) * 0.5).to(torch.float8_e4m3fn)
    k_sc = torch.rand(total_blocks, tpb, device=device) * 0.5 + 0.5
    flat = idx_kv.view(total_blocks, tpb * 132)
    flat[:, : tpb * 128] = k_fp8.view(torch.uint8).reshape(total_blocks, -1)
    flat[:, tpb * 128 :] = k_sc.view(torch.uint8).reshape(total_blocks, -1)

    idx_bt = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(num_reqs, pages)
    kv_pool = (torch.randn(total_blocks * tpb, 576, device=device) * 0.25).to(torch.float8_e4m3fn)
    q = (torch.randn(rows, heads, 576, device=device) * 0.25).to(torch.float8_e4m3fn)
    iq_raw = (torch.randn(rows, idx_heads, 128, device=device) * 0.5).to(torch.float8_e4m3fn)
    iw_raw = torch.randn(rows, idx_heads, device=device) * 0.5
    iq, iw = rescale_fp8_tokens(iq_raw, iw_raw)
    base_lens = torch.full((num_reqs,), ctx, dtype=torch.int32, device=device)
    if rpr > 1:
        offsets = torch.arange(1 - rpr, 1, dtype=torch.int32, device=device)
        kv_lens = (base_lens[:, None] + offsets[None, :]).reshape(-1)
    else:
        kv_lens = base_lens
    scale = 1.0 / math.sqrt(192.0)
    return dict(
        q=q,
        kv_pool=kv_pool,
        idx_bt=idx_bt,
        iq=iq,
        iw=iw,
        idx_kv=idx_kv,
        kv_lens=kv_lens,
        scale=scale,
        rows=rows,
    )


def _reference_sparse_mla(q, kv_pool, lists, kept_counts, scale, pair_rows=False):
    """PyTorch FP32 reference for variable-K sparse MLA over global KV-pool row indices."""
    rows, heads, _ = q.shape
    out = torch.empty((rows, heads, 512), dtype=torch.float32, device=q.device)
    kv_f = kv_pool.float()
    q_f = q.float()
    for r in range(rows):
        list_row = (r // 2) * 2 if pair_rows else r
        cnt = int(kept_counts[list_row].item())
        raw = lists[list_row, :cnt]
        if pair_rows:
            bit = 29 + (r % 2)
            mask = ((raw >> bit) & 1) != 0
            idx = (raw[mask] & ((1 << 29) - 1)).long()
        else:
            idx = raw.long()
        k_sel = kv_f[idx]  # [selected, 576]
        scores = torch.matmul(q_f[r], k_sel.T) * scale  # [heads, selected]
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.matmul(probs, k_sel[:, :512])
    return out


def test_opt_in_disabled_by_default(monkeypatch):
    """Floodgate Unfused V2 must be opt-in and disabled by default."""
    monkeypatch.delenv(fgv2.UNFUSED_V2_ENV, raising=False)
    assert not fgv2.enabled()
    monkeypatch.setenv(fgv2.UNFUSED_V2_ENV, "1")
    assert fgv2.enabled()


@pytest.mark.parametrize(
    "heads,idx_heads,num_reqs,rpr,ctx,pair_rows",
    [
        (128, 64, 1, 1, 4096, False),
        (128, 64, 8, 1, 8192, False),
        (128, 64, 32, 1, 8192, False),
        (128, 64, 128, 1, 4096, False),
        (128, 64, 8, 4, 8192, False),
        (64, 32, 4, 1, 8192, False),
        (64, 32, 16, 4, 8192, True),
        # Dense short-context path (L <= 2304 keeps all keys without dropping)
        (128, 64, 4, 1, 1024, False),
    ],
)
def test_unfused_v2_matches_reference(heads, idx_heads, num_reqs, rpr, ctx, pair_rows):
    """Kernel 1 (scan_only) + Kernel 2 (attend_only) match PyTorch variable-K sparse MLA."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+ required")

    device = torch.device("cuda:0")
    inp = _make_decode_inputs(num_reqs, rpr, ctx, heads, idx_heads, device=device)
    rows = inp["rows"]
    k_cap = 8192
    topk = 2048
    stride = 8
    lists, states = UnfusedV2DecodeRunner.scratch(rows, k_cap, device)
    states.zero_()
    out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    scan_rows = rpr if (rpr == 4 and num_reqs * ctx >= 450_000) else 0
    UnfusedV2DecodeRunner.run(
        inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
        inp["idx_bt"], inp["kv_lens"], out, inp["scale"], k_cap, lists=lists, states=states,
        sample_stride=stride, topk=topk, rows_per_request=rpr, states_cleared=True, pdl=True,
        sample_z=0.5, row_cluster_pairs=0, pair_rows=pair_rows, scan_rows=scan_rows,
        scan_only=True, umma_ptx=True, split_combine_defer=False,
    )
    att_sr = UnfusedV2DecodeRunner.scan_query_rows(rpr, scan_rows, stride)
    sel = fgv2.FloodgateSelection(
        topk_indices_global=lists,
        kept_counts_view=states[:rows, 0],
        pool_ptr=inp["kv_pool"].data_ptr(),
        k_cap=k_cap,
        states=states,
        rows=rows,
        rows_per_request=rpr,
        pair_rows=pair_rows,
        scan_rows=scan_rows,
        att_scan_rows=att_sr,
        topk=topk,
        block_scale=1,
        block_offset=0,
        attend_q_early=True,
        idx_q=inp["iq"],
        idx_w=inp["iw"],
        idx_kv=inp["idx_kv"],
        idx_bt=inp["idx_bt"],
        kv_lens=inp["kv_lens"],
    )
    UnfusedV2DecodeRunner.run(
        inp["q"], inp["kv_pool"], inp["idx_bt"], sel.idx_q, sel.idx_w, None, sel.idx_kv,
        sel.idx_bt, sel.kv_lens, out, inp["scale"], sel.k_cap, lists=sel.topk_indices_global,
        states=sel.states, sample_stride=0, topk=sel.topk, rows_per_request=sel.rows_per_request,
        attend_only=True, attend_early=False, attend_q_early=True, pdl=True, row_cluster_pairs=0,
        pair_rows=sel.pair_rows, scan_rows=sel.att_scan_rows, umma_ptx=True,
        split_combine_defer=False,
    )
    torch.cuda.synchronize()

    cnts = sel.contiguous_kept_counts()
    assert cnts.is_contiguous() and cnts.shape == (rows,) and cnts.dtype == torch.int32
    active = cnts[::2] if pair_rows else cnts
    assert (active > 0).all() and (active <= k_cap).all()
    if ctx <= 2048:
        assert torch.equal(active, inp["kv_lens"][::2] if pair_rows else inp["kv_lens"])

    # Verify accuracy against PyTorch FP32 reference over the exact variable-length selection lists
    check_rows = min(rows, 16)
    ref = _reference_sparse_mla(
        inp["q"][:check_rows], inp["kv_pool"], lists[:check_rows], cnts[:check_rows], inp["scale"],
        pair_rows=pair_rows,
    )
    cos = torch.nn.functional.cosine_similarity(
        out[:check_rows].float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Unfused V2 MLA cosine too low: {cos}"


def test_unfused_v2_deferred_v_absorb_and_cuda_graph():
    """Verify deferred split-KV V absorb (<=32 rows) and CUDA Graph capture/replay."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+ required")

    device = torch.device("cuda:0")
    heads, idx_heads, num_reqs, ctx, v_dim = 128, 64, 8, 8192, 128
    inp = _make_decode_inputs(num_reqs, 1, ctx, heads, idx_heads, seed=77, device=device)
    rows = inp["rows"]
    k_cap = 8192
    lists, states = UnfusedV2DecodeRunner.scratch(rows, k_cap, device)
    out_lat = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    v_b_proj = (torch.randn(heads, v_dim, 512, device=device) * 0.1).to(torch.bfloat16)
    out_v = torch.empty((rows, heads, v_dim), dtype=torch.bfloat16, device=device)

    def _step():
        states.zero_()
        UnfusedV2DecodeRunner.run(
            inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
            inp["idx_bt"], inp["kv_lens"], out_lat, inp["scale"], k_cap, lists=lists, states=states,
            sample_stride=8, topk=2048, rows_per_request=1, states_cleared=True, pdl=True,
            sample_z=0.5, row_cluster_pairs=0, scan_only=True, umma_ptx=True,
            split_combine_defer=False,
        )
        UnfusedV2DecodeRunner.run(
            inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
            inp["idx_bt"], inp["kv_lens"], out_lat, inp["scale"], k_cap, lists=lists, states=states,
            sample_stride=0, topk=2048, rows_per_request=1, attend_only=True, attend_early=False,
            attend_q_early=True, pdl=True, row_cluster_pairs=0, umma_ptx=True,
            split_combine_defer=True,
        )
        split = UnfusedV2DecodeRunner.deferred_split
        assert split is not None
        VAbsorbRunner.run(
            out_v, w=v_b_proj, workspace=split.workspace, split_kv=split.split_kv,
            lse_off=split.lse_off, slot_heads=split.slot_heads, pdl=True,
        )

    # Eager warm-up + reference
    _step()
    torch.cuda.synchronize()
    eager_v = out_v.clone()
    ref_lat = _reference_sparse_mla(inp["q"], inp["kv_pool"], lists, states[:rows, 0], inp["scale"])
    ref_v = torch.einsum("rhl,hvl->rhv", ref_lat, v_b_proj.float())
    cos = torch.nn.functional.cosine_similarity(
        eager_v.float().reshape(-1), ref_v.reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Deferred V absorb cosine too low: {cos}"

    # CUDA Graph capture + replay
    out_v.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_v.float(), eager_v.float(), atol=1e-2, rtol=1e-2)
