# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Floodgate Unfused V2 sparse decode (Kernel 1 scan_only + Kernel 2 attend_only)."""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import floodgate_unfused_v2 as fgv2
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import V2ScanRunner
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import rescale_fp8_tokens
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
    VarlenSparseMlaDecodeRunner,
)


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


def _reference_v2_scan(
    iq: torch.Tensor,
    iw: torch.Tensor,
    idx_kv: torch.Tensor,
    idx_bt: torch.Tensor,
    mla_bt: torch.Tensor,
    lengths: torch.Tensor,
    pair_rows: bool,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scores, thresholds and global pool IDs independently of the scan kernel."""
    rows = iq.shape[0]
    rpr = rows // idx_bt.shape[0]
    page = idx_kv.shape[1]
    packed = idx_kv.flatten(1)
    keys = packed[:, : page * 128].view(torch.float8_e4m3fn).reshape(-1, page, 128).float()
    scales = packed[:, page * 128 :].view(torch.float32)
    pos = torch.arange(idx_bt.shape[1] * page, device=iq.device)
    sample = (pos % 128 >= 64) & (pos % 128 < 80)
    lists = []
    counts = torch.zeros_like(lengths)
    histograms = []
    row_scores = []
    gates = torch.zeros_like(lengths)
    for req in range(idx_bt.shape[0]):
        blocks = idx_bt[req].long()
        k = keys[blocks].flatten(0, 1)
        scale = scales[blocks].flatten()
        pool_ids = (mla_bt[req, pos // page] * 2 + 1) * page + (pos % page).int()
        masks = []
        for j in range(rpr):
            row = req * rpr + j
            length = int(lengths[row])
            dots = iq[row].float() @ k.T
            scores = (dots.relu() * iw[row, :, None].float()).sum(0) * scale
            row_scores.append(scores)
            valid = pos < length
            samples = scores[sample & valid]
            # Only the histogram and published gate use the FP16 encoding.
            bits = samples.half().view(torch.int16).int() & 0xFFFF
            ordered = torch.where(bits >= 0x8000, bits ^ 0xFFFF, bits | 0x8000)
            histograms.append(torch.bincount((ordered >> 8).long(), minlength=256))
            e = 2048 * samples.numel() / length
            rank = math.ceil(e + 0.5 * math.sqrt(e))
            if length > 2048 and 0 < rank <= samples.numel():
                gate = samples.topk(rank).values[-1]
                gates[row] = gate.half().view(torch.int16).int() & 0xFFFF
                valid = valid & (scores >= gate)
            masks.append(valid)
        for j in range(0, rpr, 2 if pair_rows else 1):
            ids = pool_ids
            keep = masks[j]
            if pair_rows:
                ids = ids | (masks[j].int() << 29) | (masks[j + 1].int() << 30)
                keep = keep | masks[j + 1]
            lists.append(ids[keep])
            counts[req * rpr + j] = lists[-1].numel()
    return lists, counts, torch.stack(histograms).int(), gates, torch.stack(row_scores)


@pytest.mark.parametrize(
    "lengths,rpr,idx_heads,page,pair_rows,planned,window,clusters,groups",
    [
        ((32768,), 1, 64, 64, False, True, False, None, 3),
        ((1024, 2112, 2113, 4095), 1, 32, 32, False, False, False, None, 3),
        ((32768, 2201), 2, 64, 32, False, False, False, 1, 3),
        # The second request straddles a 128-step local and a 129-step global slice.
        ((24576, 32768, 8448), 2, 64, 64, False, True, False, 2, 3),
        ((8192, 8075), 4, 64, 64, False, True, True, 1, 2),
        # Five requests exceed the four-request limit of a Q4 list item.
        ((8192, 1024, 2113, 1440, 2115), 4, 64, 64, False, True, True, 1, 3),
        ((8192, 2114), 4, 32, 64, True, False, False, None, 3),
    ],
)
@pytest.mark.parametrize("local_scores", [False, True], ids=["global", "local"])
def test_v2_scan_matches_fp32(
    lengths: tuple[int, ...],
    rpr: int,
    idx_heads: int,
    page: int,
    pair_rows: bool,
    planned: bool,
    window: bool,
    clusters: int | None,
    groups: int,
    local_scores: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Kernel 1 alone, including ties, causal tails and both pair membership bits."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Blackwell SM100/SM103 required")

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(117)
    rows = len(lengths) * rpr
    pages = math.ceil(max(lengths) / page)
    blocks = len(lengths) * pages
    cap = pages * page
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    offsets = torch.arange(1 - rpr, 1, device=device, dtype=torch.int32)
    ctx_lens = (lens[:, None] + offsets).flatten()
    idx_bt = torch.randperm(blocks, generator=gen, device=device, dtype=torch.int32).view(-1, pages)
    mla_bt = idx_bt.flip(1)
    heads = 64 if pair_rows else 128
    q = torch.empty(rows, heads, 576, device=device, dtype=torch.float8_e4m3fn)
    kv_pool = q.new_empty((2 * blocks * page, 576))
    out = torch.empty(rows, heads, 512, device=device, dtype=torch.bfloat16)

    # Integer dot products over 32 dimensions, unit weights and binary scales keep every
    # intermediate exact in FP16. This allows strict equality with the FP32 reference.
    def ternary(*shape: int) -> torch.Tensor:
        return torch.randint(-1, 2, shape, generator=gen, device=device, dtype=torch.int32)

    keys = ternary(blocks, page, 128)
    scales = torch.exp2(ternary(blocks, page).float())
    query = ternary(rows, idx_heads, 128)
    query.view(rows, idx_heads, 32, 4)[..., 1:] = 0
    iw = ternary(rows, idx_heads).half()
    iw[::2] = -1  # Exercise negative gates and reversed low-byte order.
    if window:
        # Encode sample numbers 0..1023 using ten heads. Each gate has ties among
        # nonsampled keys, while ranks 265 and 264 have distinct scores.
        pos = torch.arange(cap, device=device, dtype=torch.int32)
        number = (pos // 128) * 16 + pos % 16
        shifts = torch.arange(10, device=device, dtype=torch.int32)
        keys[idx_bt[0], :, :10] = ((number[:, None] >> shifts) & 1).view(pages, page, 10)
        scales[idx_bt[0]] = 1
        query[:rpr] = 0
        query[:rpr, :10, :10] = torch.eye(10, dtype=torch.int32, device=device)
        iw[:rpr] = 0
        iw[:rpr, :10] = -(1 << shifts).half()

    iq = query.float().to(torch.float8_e4m3fn)
    idx_kv = torch.empty(blocks, page, 1, 132, dtype=torch.uint8, device=device)
    packed = idx_kv.flatten(1)
    packed[:, : page * 128] = keys.float().to(torch.float8_e4m3fn).view(torch.uint8).flatten(1)
    packed[:, page * 128 :] = scales.view(torch.uint8)
    lists, states = V2ScanRunner.scratch(rows, cap, device)
    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "1" if local_scores else "0")
    monkeypatch.setenv("TRTLLM_FLOODGATE_SCAN_STAGES", "6")
    monkeypatch.setenv("TRTLLM_FLOODGATE_SCAN_RING_EXTRA", "0")
    monkeypatch.setenv("TRTLLM_FLOODGATE_SCAN_GROUPS", str(groups))
    stored = V2ScanRunner.scores_buffer(rows, cap, device, 8, 16)[:, :cap]

    def scan() -> None:
        cache = {} if planned else None
        if cache is not None:
            V2ScanRunner.plan_scan(cache, ctx_lens, rows, idx_bt, page, rpr, rpr, 8, clusters)
        V2ScanRunner.run(
            q,
            kv_pool,
            mla_bt,
            iq,
            iw,
            None,
            idx_kv,
            idx_bt,
            ctx_lens,
            out,
            1.0,
            cap,
            lists=lists,
            states=states,
            sample_stride=8,
            sample_block=16,
            sample_z=0.5,
            topk=2048,
            rows_per_request=rpr,
            scan_rows=rpr,
            pair_rows=pair_rows,
            mla_block_scale=2,
            mla_block_offset=1,
            scan_plan_cache=cache,
            max_clusters=clusters,
            scan_only=True,
            list_window=window,
            pdl=planned,
        )
        if cache is not None:
            assert len(cache) == 1

    def check() -> None:
        expected, counts, hist, gates, scores = _reference_v2_scan(
            iq, iw, idx_kv, idx_bt, mla_bt, ctx_lens, pair_rows
        )
        if window:
            assert gates[:4].short().view(torch.float16).tolist() == [-264, -264, -264, -263]
        pos = torch.arange(cap, device=device)[None, :]
        valid = pos < ctx_lens[:, None]
        steps = (ctx_lens[rpr - 1 :: rpr] + 255) // 256
        if local_scores:
            sampled = (pos % 128 >= 64) & (pos % 128 < 80)
            private = valid & ~sampled
            if rpr == 2:
                # Each Q2 step needs 512 bytes. Only slices of at most 128 steps
                # fit, and a single row can have both kinds of score storage.
                assert clusters is not None
                first = (steps.cumsum(0) - steps).repeat_interleave(rpr)
                step = first[:, None] + pos // 256
                total = int(steps.sum())
                for c in range(clusters):
                    lo, hi = c * total // clusters, (c + 1) * total // clusters
                    if hi - lo > 128:
                        private &= (step < lo) | (step >= hi)
            assert torch.isnan(stored[private]).all()
            valid &= ~private
        torch.testing.assert_close(stored[valid].float(), scores[valid], rtol=0, atol=0)
        torch.testing.assert_close(states[:, 2], steps.repeat_interleave(rpr) * 8, rtol=0, atol=0)
        torch.testing.assert_close(states[:, 0], counts, rtol=0, atol=0)
        torch.testing.assert_close(states[:, 32:288], hist, rtol=0, atol=0)
        torch.testing.assert_close(states[:, 4], gates, rtol=0, atol=0)
        stride = 2 if pair_rows else 1
        for i, wanted in enumerate(expected):
            got = lists[i * stride : (i + 1) * stride].flatten()[: wanted.numel()]
            # CTA reservations may race. Compare every ID and flag, including multiplicity.
            torch.testing.assert_close(got.sort().values, wanted.sort().values, rtol=0, atol=0)
            ids = got & ((1 << 29) - 1)
            same_group = ids[1:] // 8 == ids[:-1] // 8
            assert torch.all(ids[1:][same_group] < ids[:-1][same_group])

    stored.fill_(torch.nan)
    scan()
    check()
    if (planned and rpr == 1) or (local_scores and rpr == 2 and clusters == 1):
        if rpr == 2:
            ctx_lens[:2].copy_(24576 + offsets)
            ctx_lens[2:].copy_(8192 + offsets)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            scan()
        # Q2 has 128 steps at the limit and 129 one key later. Reuse the
        # exact same graph and scratch addresses for both transitions.
        replays = (2112, 2113) if rpr == 1 else (8192, 8193, 8192)
        for length in replays:
            if rpr == 1:
                ctx_lens.fill_(length)
            else:
                ctx_lens[2:].copy_(length + offsets)
            idx_bt.copy_(idx_bt.roll(1, 1))
            mla_bt.copy_(mla_bt.roll(-1, 1))
            stored.fill_(torch.nan)
            graph.replay()
            check()


def test_wide_scan_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the four-query dispatch with the live request lengths on the host."""
    monkeypatch.delenv(fgv2.SCAN_ROWS_ENV, raising=False)
    lens = torch.full((8,), 32768, dtype=torch.int32, device="cpu")
    md = SimpleNamespace(kv_lens_runtime=lens, num_contexts=0, num_seqs=8)
    assert fgv2._wide_scan(md, 4, 64)
    assert not fgv2._wide_scan(md, 4, 32)
    lens.fill_(25000)
    assert fgv2._wide_scan(md, 4, 64)
    lens[0] -= 1
    assert not fgv2._wide_scan(md, 4, 64)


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
        (128, 64, 64, 4, 8192, False),
        (64, 32, 4, 1, 8192, False),
        (64, 32, 16, 4, 8192, True),
        # Kimi-K3.1-Pro (96H DEP8 and 48H TP2 with 32 indexer heads)
        (96, 32, 8, 1, 8192, False),
        (48, 32, 8, 1, 8192, False),
        # Dense short-context path (no sample gate below 2113 keys)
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
    lists, states = V2ScanRunner.scratch(rows, k_cap, device)
    states.zero_()
    out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    threshold = fgv2.WIDE_SCAN_TOKENS_32 if idx_heads <= 32 else fgv2.WIDE_SCAN_TOKENS_64
    scan_rows = rpr if (rpr == 4 and num_reqs * ctx >= threshold) else 0
    V2ScanRunner.run(
        inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
        inp["idx_bt"], inp["kv_lens"], out, inp["scale"], k_cap, lists=lists, states=states,
        sample_stride=stride, topk=topk, rows_per_request=rpr, states_cleared=True, pdl=True,
        sample_z=0.5, row_cluster_pairs=0, pair_rows=pair_rows, scan_rows=scan_rows,
        scan_only=True, umma_ptx=True, split_combine_defer=False,
    )
    att_sr = V2ScanRunner.scan_query_rows(rpr, scan_rows, stride)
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
    VarlenSparseMlaDecodeRunner.run(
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


def test_unfused_v2_cuda_graph_capture_and_replay():
    """Verify two-kernel (scan_only + attend_only) CUDA Graph capture and replay."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+ required")

    device = torch.device("cuda:0")
    heads, idx_heads, num_reqs, ctx = 128, 64, 8, 8192
    inp = _make_decode_inputs(num_reqs, 1, ctx, heads, idx_heads, seed=77, device=device)
    rows = inp["rows"]
    k_cap = 8192
    lists, states = V2ScanRunner.scratch(rows, k_cap, device)
    out_lat = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    def _step():
        states.zero_()
        V2ScanRunner.run(
            inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
            inp["idx_bt"], inp["kv_lens"], out_lat, inp["scale"], k_cap, lists=lists, states=states,
            sample_stride=8, topk=2048, rows_per_request=1, states_cleared=True, pdl=True,
            sample_z=0.5, row_cluster_pairs=0, scan_only=True, umma_ptx=True,
            split_combine_defer=False,
        )
        VarlenSparseMlaDecodeRunner.run(
            inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
            inp["idx_bt"], inp["kv_lens"], out_lat, inp["scale"], k_cap, lists=lists, states=states,
            sample_stride=0, topk=2048, rows_per_request=1, attend_only=True, attend_early=False,
            attend_q_early=True, pdl=True, row_cluster_pairs=0, umma_ptx=True,
            split_combine_defer=False,
        )

    _step()
    torch.cuda.synchronize()
    eager_lat = out_lat.clone()
    ref_lat = _reference_sparse_mla(inp["q"], inp["kv_pool"], lists, states[:rows, 0], inp["scale"])
    cos = torch.nn.functional.cosine_similarity(
        eager_lat.float().reshape(-1), ref_lat.reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Unfused V2 CUDA Graph cosine too low: {cos}"

    out_lat.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_lat.float(), eager_lat.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("heads", [96, 48])
def test_unfused_v2_kimi_k31_nope_prep_and_cuda_graph(heads):
    """Verify Kimi-K3.1-Pro (96H DEP8 / 48H TP2): NoPE indexer prep + two-kernel CUDA Graph."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("Blackwell SM100+ required")

    from tensorrt_llm._torch.attention.backends.sparse.dsa import floodgate_indexer_prep as fgprep

    device = torch.device("cuda:0")
    rows, idx_heads, hidden, nope, tpb = 8, 32, 7168, 128, 64
    gen = torch.Generator(device=device).manual_seed(900 + heads)

    # 1) Position-free indexer prep (rope_dim=0, rotary_emb=None, position_ids=None) + NoPE MLA rope
    hidden_states = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=gen)
    w_fused = torch.randn(128 + idx_heads, hidden, dtype=torch.float32, device=device, generator=gen) * 0.05
    q_proj = torch.randn(rows, idx_heads * 128, dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    ln_w = torch.randn(128, dtype=torch.bfloat16, device=device, generator=gen)
    ln_b = torch.randn(128, dtype=torch.bfloat16, device=device, generator=gen)
    indexer = SimpleNamespace(
        use_fp4=False,
        _indexer_bf16=False,
        head_dim=128,
        rope_dim=0,
        rotary_emb=None,
        n_heads=idx_heads,
        _fused_wk_wp_weight=w_fused,
        k_norm=SimpleNamespace(weight=ln_w, bias=ln_b, variance_epsilon=1e-6),
        weight_scale_factor=1.0 / (idx_heads**0.5),
        layer_idx=0,
    )
    mla_q = torch.randn(rows, heads * (nope + 64), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    latent = torch.randn(rows, 576, dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    cos_sin = torch.zeros(128, 128, dtype=torch.float32, device=device)
    cos_sin[:, 0::2] = 1.0  # Kimi-K3.1 identity NoPE table
    kv_lens = torch.full((rows,), 10, dtype=torch.int32, device=device)
    bt = torch.arange(rows, dtype=torch.int32, device=device).view(rows, 1)
    pool = torch.zeros(rows * tpb, 576, dtype=torch.uint8, device=device)
    quant_q = torch.zeros(rows, heads, 576, dtype=torch.uint8, device=device)
    rope_ns = SimpleNamespace(
        mla_q=mla_q, latent=latent, cos_sin=cos_sin, kv_lens=kv_lens, block_table=bt,
        pool=pool, block_scale=1, block_offset=0, tokens_per_block=tpb, quant_q=quant_q,
        rows=rows, n=1,
    )
    part, splits = fgprep.wkwp_partials(hidden_states, w_fused)
    q_fp8, k_fp8, k_scale, weights, q_scale = fgprep.prep(
        indexer, part, splits, q_proj, None, states=None, k_cache=None, rope=rope_ns
    )
    torch.cuda.synchronize()
    q_ref = q_proj.view(rows, idx_heads, 128).float()
    q_amax = q_ref.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    q_ref_scale = torch.pow(2.0, torch.ceil(torch.log2(q_amax / 448.0)))
    assert torch.allclose(q_scale, q_ref_scale, rtol=0, atol=0)
    assert torch.equal(
        q_fp8.view(torch.uint8), (q_ref / q_ref_scale).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    expected_qpe = mla_q.view(rows, heads, nope + 64)[..., nope:].to(torch.float8_e4m3fn)
    assert torch.equal(quant_q[..., 512:], expected_qpe.view(torch.uint8))

    # 2) Pure two-kernel decode + CUDA Graph for Kimi heads (96 / 48) without v_absorb
    inp = _make_decode_inputs(rows, 1, 8192, heads, idx_heads, seed=800 + heads, device=device)
    k_cap = 8192
    lists, states = V2ScanRunner.scratch(rows, k_cap, device)
    out_lat = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    def _step():
        states.zero_()
        V2ScanRunner.run(
            inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
            inp["idx_bt"], inp["kv_lens"], out_lat, inp["scale"], k_cap, lists=lists, states=states,
            sample_stride=8, topk=2048, rows_per_request=1, states_cleared=True, pdl=True,
            sample_z=0.5, row_cluster_pairs=0, scan_only=True, umma_ptx=True,
            split_combine_defer=False,
        )
        VarlenSparseMlaDecodeRunner.run(
            inp["q"], inp["kv_pool"], inp["idx_bt"], inp["iq"], inp["iw"], None, inp["idx_kv"],
            inp["idx_bt"], inp["kv_lens"], out_lat, inp["scale"], k_cap, lists=lists, states=states,
            sample_stride=0, topk=2048, rows_per_request=1, attend_only=True, attend_early=False,
            attend_q_early=True, pdl=True, row_cluster_pairs=0, umma_ptx=True,
            split_combine_defer=False,
        )

    _step()
    torch.cuda.synchronize()
    eager_lat = out_lat.clone()
    ref_lat = _reference_sparse_mla(inp["q"], inp["kv_pool"], lists, states[:rows, 0], inp["scale"])
    cos = torch.nn.functional.cosine_similarity(
        eager_lat.float().reshape(-1), ref_lat.reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Kimi-K3.1 heads={heads} cosine too low: {cos}"

    out_lat.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_lat.float(), eager_lat.float(), atol=1e-2, rtol=1e-2)
