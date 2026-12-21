# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host scheduling, FP8 scan and variable-length sparse MLA decode tests."""

import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import floodgate as fg
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import FloodgateScanRunner, scan_fp8
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import rescale_fp8_tokens
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
    SCAN_EVICT_FIRST_MIN_KEYS,
)
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_plan import (
    PLAN_BLOCK_IDS,
    PLAN_LIVE_KEYS,
    PLAN_WORDS,
    scan_plan,
)
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
    VarlenSparseMlaDecodeRunner,
)


@pytest.fixture(autouse=True)
def _isolate_runners(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("TRTLLM_FLOODGATE"):
            monkeypatch.delenv(name)
    for runner in (FloodgateScanRunner, VarlenSparseMlaDecodeRunner):
        monkeypatch.setattr(runner, "_consts", {})
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "switches", {})


@pytest.fixture
def blackwell() -> torch.device:
    """Run CuTe kernels only on the architectures supported by Floodgate."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Blackwell SM100/SM103 required")
    return torch.device("cuda", torch.cuda.current_device())


@dataclass
class _DecodeInputs:
    q: torch.Tensor
    kv_pool: torch.Tensor
    idx_bt: torch.Tensor
    iq: torch.Tensor
    iw: torch.Tensor
    idx_kv: torch.Tensor
    kv_lens: torch.Tensor
    scale: float = 1 / math.sqrt(192)

    def args(self, out: torch.Tensor, cap: int) -> tuple:
        """Positional inputs shared by the scan and attention runners."""
        return (
            self.q,
            self.kv_pool,
            self.idx_bt,
            self.iq,
            self.iw,
            None,
            self.idx_kv,
            self.idx_bt,
            self.kv_lens,
            out,
            self.scale,
            cap,
        )


def _make_decode_inputs(
    num_reqs: int,
    rpr: int,
    ctx: int,
    heads: int,
    idx_heads: int,
    *,
    device: torch.device,
    seed: int = 42,
) -> _DecodeInputs:
    gen = torch.Generator(device=device).manual_seed(seed)
    tpb = 64
    rows = num_reqs * rpr
    pages = ctx // tpb
    total_blocks = num_reqs * pages
    idx_kv = torch.empty(total_blocks, tpb, 1, 132, dtype=torch.uint8, device=device)
    k_fp8 = (torch.randn(total_blocks, tpb, 128, generator=gen, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    k_sc = torch.rand(total_blocks, tpb, generator=gen, device=device) * 0.5 + 0.5
    flat = idx_kv.view(total_blocks, tpb * 132)
    flat[:, : tpb * 128] = k_fp8.view(torch.uint8).reshape(total_blocks, -1)
    flat[:, tpb * 128 :] = k_sc.view(torch.uint8).reshape(total_blocks, -1)

    idx_bt = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(num_reqs, pages)
    kv_pool = (torch.randn(total_blocks * tpb, 576, generator=gen, device=device) * 0.25).to(
        torch.float8_e4m3fn
    )
    q = (torch.randn(rows, heads, 576, generator=gen, device=device) * 0.25).to(torch.float8_e4m3fn)
    iq_raw = (torch.randn(rows, idx_heads, 128, generator=gen, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    iw_raw = torch.randn(rows, idx_heads, generator=gen, device=device) * 0.5
    iq, iw = rescale_fp8_tokens(iq_raw, iw_raw)
    base_lens = torch.full((num_reqs,), ctx, dtype=torch.int32, device=device)
    if rpr > 1:
        offsets = torch.arange(1 - rpr, 1, dtype=torch.int32, device=device)
        kv_lens = (base_lens[:, None] + offsets[None, :]).reshape(-1)
    else:
        kv_lens = base_lens
    return _DecodeInputs(q, kv_pool, idx_bt, iq, iw, idx_kv, kv_lens)


def _checked_lists(lists: torch.Tensor, counts: torch.Tensor, paired: bool = False) -> torch.Tensor:
    """Validate the consumed prefix before comparing unordered IDs and membership flags."""
    width = lists.shape[1] * (2 if paired else 1)
    unions = lists.reshape(-1, width)
    if paired:
        counts = counts[::2]
    live = torch.arange(width, device=lists.device) < counts[:, None]
    assert (counts >= 0).all() and (counts <= width).all()
    assert (unions[live] >= 0).all()
    assert (unions[~live] == -1).all()
    if paired:
        assert (unions[live] >> 29 > 0).all()
    # Sorting now preserves the boundary between the validated prefix and padding.
    return unions.sort(descending=True).values


def _reference_sparse_mla(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    lists: torch.Tensor,
    kept_counts: torch.Tensor,
    scale: float,
    pair_rows: bool = False,
) -> torch.Tensor:
    """PyTorch FP32 reference for variable-K sparse MLA over global KV-pool row indices."""
    rows, heads, _ = q.shape
    out = torch.empty((rows, heads, 512), dtype=torch.float32, device=q.device)
    # Copy counts once and gather only the selected FP8 rows before widening.
    counts = kept_counts.tolist()
    if pair_rows:
        lists = lists.reshape(rows // 2, -1)
    q_f = q.float()
    for r in range(rows):
        if pair_rows:
            raw = lists[r // 2, : counts[r - r % 2]]
            bit = 29 + (r % 2)
            mask = ((raw >> bit) & 1) != 0
            idx = (raw[mask] & ((1 << 29) - 1)).long()
        else:
            idx = lists[r, : counts[r]].long()
        k_sel = kv_pool.view(torch.uint8).index_select(0, idx).view(kv_pool.dtype).float()
        scores = torch.matmul(q_f[r], k_sel.T) * scale  # [heads, selected]
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.matmul(probs, k_sel[:, :512])
    return out


def _reference_scan(
    iq: torch.Tensor,
    iw: torch.Tensor,
    idx_kv: torch.Tensor,
    idx_bt: torch.Tensor,
    mla_bt: torch.Tensor,
    lengths: torch.Tensor,
    pair_rows: bool,
    sample_stride: int = 8,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scores, thresholds and global pool IDs independently of the scan kernel."""
    rows = iq.shape[0]
    rpr = rows // idx_bt.shape[0]
    page = idx_kv.shape[1]
    packed = idx_kv.flatten(1)
    keys = packed[:, : page * 128].view(torch.float8_e4m3fn).reshape(-1, page, 128).float()
    scales = packed[:, page * 128 :].view(torch.float32)
    pos = torch.arange(idx_bt.shape[1] * page, device=iq.device)
    sample = pos // 16 % sample_stride == sample_stride // 2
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
    "lengths,rpr,idx_heads,page,pair_rows,planned,window,clusters,groups,sample_stride",
    [
        ((32768,), 1, 64, 64, False, True, False, None, 3, 8),
        # Cross a request boundary with different indexer and MLA page tables.
        ((32768, 2201, 3071, 8194), 1, 32, 64, False, True, False, None, 3, 8),
        ((1024, 2112, 2113, 4095), 1, 32, 32, False, False, False, None, 3, 8),
        ((32768, 2201), 2, 64, 32, False, False, False, 1, 3, 8),
        # The second request straddles a 128-step local and a 129-step global slice.
        ((24576, 32768, 8448), 2, 64, 64, False, True, False, 2, 3, 8),
        ((8192, 8075), 4, 64, 64, False, True, True, 1, 2, 8),
        # Five requests exceed the four-request limit of a Q4 list item.
        ((8192, 1024, 2113, 1440, 2115), 4, 64, 64, False, True, True, 1, 3, 8),
        # Three scoring groups wrap both TMEM slots across the 16-step item boundary.
        ((16387, 2177), 4, 64, 64, False, True, False, 4, 3, 8),
        # Three pair steps on five clusters leave two empty slices and partial last tiles.
        ((258, 127), 4, 64, 64, False, True, False, 5, 3, 8),
        # The same live rows in a sparse-capacity graph leave most clusters idle.
        ((258, 127), 4, 64, 64, False, True, False, None, 3, 8),
        ((8192, 2114), 4, 32, 64, True, False, False, None, 3, 8),
        ((4096, 2305), 1, 32, 64, False, False, False, 2, 3, 4),
    ],
)
@pytest.mark.parametrize("local_scores", [False, True], ids=["global", "local"])
def test_floodgate_scan_matches_fp32(
    blackwell: torch.device,
    lengths: tuple[int, ...],
    rpr: int,
    idx_heads: int,
    page: int,
    pair_rows: bool,
    planned: bool,
    window: bool,
    clusters: int | None,
    groups: int,
    sample_stride: int,
    local_scores: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Kernel 1 alone, including ties, causal tails and both pair membership bits."""

    device = blackwell
    gen = torch.Generator(device=device).manual_seed(117)
    rows = len(lengths) * rpr
    pages = math.ceil(max(lengths) / page)
    short_q4 = rpr == 4 and max(lengths) < 2048
    if short_q4:
        pages = (32768 if clusters is None else 2048) // page
        monkeypatch.setattr(FloodgateScanRunner, "kernel_cache", {})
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
    lists, states = FloodgateScanRunner.scratch(rows, cap, device)
    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "1" if local_scores else "0")
    scratch = FloodgateScanRunner.scores_buffer(rows, cap, device)
    monkeypatch.setattr(FloodgateScanRunner, "scores_buffer", Mock(return_value=scratch))
    stored = scratch[:, :cap]

    def scan() -> None:
        lists.fill_(-1)
        cache = {} if planned else None
        if cache is not None:
            FloodgateScanRunner.plan_scan(
                cache,
                ctx_lens,
                rows,
                idx_bt,
                page,
                rpr,
                rpr,
                sample_stride,
                clusters,
                score_short_rows=True,
            )
        FloodgateScanRunner.run(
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
            sample_stride=sample_stride,
            scan_groups=groups,
            sample_z=0.5,
            topk=2048,
            rows_per_request=rpr,
            scan_rows=rpr,
            pair_rows=pair_rows,
            mla_block_scale=2,
            mla_block_offset=1,
            scan_plan_cache=cache,
            max_clusters=clusters,
            score_short_rows=True,
            list_window=window,
            pdl=planned,
        )
        if cache is not None:
            assert len(cache) == 1
        if short_q4:
            config = next(reversed(FloodgateScanRunner.kernel_cache))
            assert config.logical_q4 == (cap > 2048)

    def check() -> None:
        expected, counts, hist, gates, scores = _reference_scan(
            iq, iw, idx_kv, idx_bt, mla_bt, ctx_lens, pair_rows, sample_stride
        )
        if window:
            assert gates[:4].short().view(torch.float16).tolist() == [-264, -264, -264, -263]
        pos = torch.arange(cap, device=device)[None, :]
        valid = pos < ctx_lens[:, None]
        steps = (ctx_lens[rpr - 1 :: rpr] + 255) // 256
        if local_scores:
            sampled = pos // 16 % sample_stride == sample_stride // 2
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
            union = lists[i * stride : (i + 1) * stride].flatten()
            got = union[: wanted.numel()]
            assert (union[wanted.numel() :] == -1).all()
            # CTA reservations may race. Compare every ID and flag, including multiplicity.
            torch.testing.assert_close(got.sort().values, wanted.sort().values, rtol=0, atol=0)
            ids = got & ((1 << 29) - 1)
            same_group = ids[1:] // 8 == ids[:-1] // 8
            assert torch.all(ids[1:][same_group] < ids[:-1][same_group])

    lists.fill_(-1)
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


@pytest.mark.cpu_only
def test_wide_scan_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the four-query dispatch with the live request lengths on the host."""
    monkeypatch.delenv(fg.SCAN_ROWS_ENV, raising=False)
    lens = torch.full((8,), 32768, dtype=torch.int32, device="cpu")
    md = SimpleNamespace(kv_lens_runtime=lens, num_contexts=0, num_seqs=8)
    assert fg._wide_scan(md, 4, 64)
    assert not fg._wide_scan(md, 4, 32)
    lens.fill_(25000)
    assert fg._wide_scan(md, 4, 64)
    lens[0] -= 1
    assert not fg._wide_scan(md, 4, 64)


@pytest.mark.parametrize("heads,threshold", [(64, 8), (32, 16)])
@pytest.mark.cpu_only
def test_wide_scan_cuda_graph(heads: int, threshold: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Warmup and capture must pick the same width even with placeholder lengths."""
    monkeypatch.delenv(fg.SCAN_ROWS_ENV, raising=False)
    md = SimpleNamespace(
        is_cuda_graph=True,
        num_generations=threshold,
        num_contexts=0,
        num_seqs=threshold,
        kv_lens_runtime=torch.ones(threshold, dtype=torch.int32, device="cpu"),
    )
    assert fg._wide_scan(md, 4, heads)
    md.is_cuda_graph = False
    assert not fg._wide_scan(md, 4, heads)
    md.kv_lens_runtime.fill_(131072)
    md.num_generations = md.num_seqs = threshold - 1
    assert fg._wide_scan(md, 4, heads)
    md.is_cuda_graph = True
    assert not fg._wide_scan(md, 4, heads)
    monkeypatch.setenv(fg.SCAN_ROWS_ENV, "4")
    assert fg._wide_scan(md, 4, heads)
    assert not fg._wide_scan(md, 4, 128)
    assert not fg._wide_scan(md, 2, heads)
    monkeypatch.setenv(fg.SCAN_ROWS_ENV, "0")
    md.num_generations = threshold
    assert not fg._wide_scan(md, 4, heads)


@pytest.mark.cpu_only
def test_floodgate_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(fg.SCAN_ROWS_ENV, raising=False)
    md = SimpleNamespace(is_cuda_graph=True, num_generations=32, kv_cache_manager=object())
    indexer = SimpleNamespace(
        use_fp4=False,
        compress_ratio=1,
        head_dim=128,
        n_heads=32,
        top_k=SimpleNamespace(needs_gvr_prior=False),
    )
    monkeypatch.setenv(fg.PAIR_ROWS_ENV, "auto")
    monkeypatch.setenv(fg.STRIDE_ENV, "4")
    with patch.object(
        FloodgateScanRunner, "scan_query_rows", wraps=FloodgateScanRunner.scan_query_rows
    ) as query_rows:
        assert fg._indexer_applies(indexer, md, 4)
        query_rows.assert_called_once_with(4, 4, 4)
    assert not FloodgateScanRunner.default_pair_rows(48, 4, 4, 8, 16)
    assert FloodgateScanRunner.default_pair_rows(64, 4, 4, 8, 16)
    for heads, n in [(0, 1), (48, 1), (8, 1), (64, 5)]:
        indexer.n_heads = heads
        assert not fg._indexer_applies(indexer, md, n)
    assert fg._list_cap(SimpleNamespace(max_seq_len=2049), 2048) == 2176
    assert fg._list_cap(SimpleNamespace(max_seq_len=32768), 2049) == 8320


@pytest.mark.parametrize(
    "rows,heads,idx_heads,rpr,length,inline,list_gates,stages",
    [
        (128, 64, 32, 1, 8192, True, False, 6),
        (192, 128, 64, 1, 8192, True, True, 8),
        (192, 128, 64, 1, 163840, True, False, 8),
        (256, 96, 32, 1, 8192, True, True, 9),
        (256, 96, 32, 1, 163840, True, True, 9),
        (256, 128, 64, 1, 8192, False, True, 6),
        (128, 128, 64, 1, 32768, True, False, 7),
        (256, 64, 32, 4, 8192, True, False, 6),
        (256, 64, 32, 4, 163840, True, True, 6),
        (256, 128, 64, 4, 8192, True, True, 5),
        (256, 128, 64, 4, 163840, True, True, 6),
        (512, 128, 64, 4, 8192, False, True, 6),
        (512, 128, 64, 4, 8192, True, True, 6),
        (128, 128, 64, 4, 32768, True, False, 5),
        (128, 128, 64, 4, 163840, True, False, 5),
        (128, 128, 64, 4, 32768, False, False, 5),
    ],
)
@pytest.mark.cpu_only
def test_floodgate_scan_schedule(
    rows: int,
    heads: int,
    idx_heads: int,
    rpr: int,
    length: int,
    inline: bool,
    list_gates: bool,
    stages: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check dispatch and cache separation without compiling or launching a GPU kernel."""

    runner = FloodgateScanRunner
    monkeypatch.delenv("TRTLLM_FLOODGATE_LOCAL_SCORES", raising=False)
    monkeypatch.delenv(fg.PAIR_ROWS_ENV, raising=False)
    monkeypatch.setattr(runner, "kernel_cache", {})
    monkeypatch.setattr(runner, "_consts", {})
    monkeypatch.setattr(runner, "cta_pairs", lambda device: 76)
    monkeypatch.setattr(
        runner,
        "scores_buffer",
        Mock(return_value=torch.empty(1, 512, dtype=torch.float16, device="cpu")),
    )
    compile_scan = Mock(return_value=Mock())
    monkeypatch.setattr(scan_fp8.cute, "compile", compile_scan)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    q = torch.empty(rows, heads, 576, device="cpu", dtype=torch.float8_e4m3fn)
    table = q.new_empty((rows // rpr, length // 64), dtype=torch.int32)
    monkeypatch.setattr(scan_fp8, "scan_plan", Mock(return_value=table.new_empty((76, PLAN_WORDS))))
    lengths = table.new_full((rows,), length)
    args = (
        q,
        q.new_empty((1, 576)),
        table,
        q.new_empty((rows, idx_heads, 128)),
        q.new_empty((rows, idx_heads), dtype=torch.float32 if inline else torch.float16),
        None,
        q.new_empty((1, 64, 1, 132), dtype=torch.uint8),
        table,
        lengths,
        q.new_empty((rows, heads, 512), dtype=torch.bfloat16),
        1.0,
        8192,
    )

    def run(first: bool = False) -> None:
        request_lens = lengths if rpr == 1 else lengths[rpr - 1 :: rpr].contiguous()
        runner.run(
            *args,
            max_clusters=76,
            pair_rows=runner.default_pair_rows(heads, rpr, rpr, 8, rows),
            rows_per_request=rpr,
            scan_rows=rpr,
            scan_plan_cache={},
            inline_rescale=inline,
            request_lens=request_lens if first else None,
        )

    run()
    cfg = next(iter(runner.kernel_cache))
    assert (cfg.list_gates, cfg.scan_ring_stages) == (list_gates, stages)
    assert cfg.wide_list == (rows >= 128 and cfg.list_window and not cfg.pair_rows)
    kernel = compile_scan.call_args.args[0]
    assert kernel.wide_masks == (cfg.wide_list and (rpr == 4 or stages <= 6))
    assert cfg.local_scores == (rpr == 1 or heads == 128 or length > 16384)
    assert cfg.batch_q4 == (rpr == 4 and idx_heads == 64 and (inline or rows >= 256))
    if rpr == 4 and idx_heads == 64:
        assert cfg.stagger_q4 == (not inline or rows >= 256)
    run(first=True)
    producer = next(reversed(runner.kernel_cache))
    assert producer.prepare_step and not producer.stagger_q4
    assert producer.scan_ring_stages == (9 if stages == 9 else 6)

    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", str(int(not cfg.local_scores)))
    run()
    override = next(reversed(runner.kernel_cache))
    assert override.local_scores != cfg.local_scores
    if cfg.pair_rows:
        assert override.list_gates == override.local_scores
    if cfg.logical_q4 and not cfg.batch_q4:
        assert not override.stagger_q4
    assert len(runner.kernel_cache) == 3


def _triton_device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    pytest.skip("Triton needs CUDA or TRITON_INTERPRET=1")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.cpu_only
def test_floodgate_rescale_no_cast_launch(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decode prologue must forward contiguous weights directly to Triton."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import fp8_shift

    launch = Mock()
    monkeypatch.setattr(fp8_shift, "_rescale_tokens_kernel", {(1,): launch})
    q = torch.empty(1, 64, 128, device="cpu", dtype=torch.float8_e4m3fn)
    weights = q.new_empty((1, 64), dtype=dtype)
    clear = q.new_empty((1, 288), dtype=torch.int32)
    rescale_fp8_tokens(q, weights, w_dtype=torch.float16, clear=clear, pdl=True)
    launch.assert_called_once()
    assert launch.call_args.args[1] is weights


@pytest.mark.parametrize(
    "dtype,heads,tokens,words,stride",
    [
        (torch.float16, 64, 1, 288, 1),
        (torch.bfloat16, 32, 8, 288, 1),
        (torch.bfloat16, 64, 8, 288, 2),
        (torch.float32, 64, 8, 288, 1),
        (torch.float16, 32, 4, 287, 2),
        (torch.bfloat16, 64, 4, 289, 2),
    ],
)
def test_floodgate_rescale_weights(
    dtype: torch.dtype, heads: int, tokens: int, words: int, stride: int
) -> None:
    """Match explicit FP32 widening bit for bit and guard the end of the state clear."""
    device = _triton_device()
    if device.type == "cuda" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Blackwell SM100/SM103 required")

    gen = torch.Generator(device=device).manual_seed(173)
    q = torch.randint(-96, 97, (tokens, heads, 128), generator=gen, device=device)
    q = q.float().to(torch.float8_e4m3fn)
    raw = torch.randn(tokens, heads * stride, generator=gen, device=device)
    weights = raw.to(dtype)[:, ::stride]
    weights[0, 0] = 65504  # Scaling before widening would overflow FP16.
    if heads == 64 and tokens > 1:
        # Two half-ULPs make the power-of-two normalization sensitive to reduction order.
        q[1].view(torch.uint8).zero_()
        weights[1].zero_()
        weights[1, 0] = 1
        weights[1, 16] = weights[1, 48] = 2**-24
    storage = torch.full((tokens * words + 4,), -1, device=device, dtype=torch.int32)
    unit = q.new_full((tokens + 1,), -1, dtype=torch.float32) if words != 288 else None
    expected_unit = unit.clone() if unit is not None else None
    expected_q, expected_w = rescale_fp8_tokens(
        q, weights.float().contiguous(), w_dtype=torch.float16, unit=expected_unit
    )
    actual_q, actual_w = rescale_fp8_tokens(
        q,
        weights,
        w_dtype=torch.float16,
        clear=storage[:-4].view(tokens, words),
        unit=unit,
        pdl=device.type == "cuda",
    )
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_w.view(torch.int16), expected_w.view(torch.int16))
    assert not storage[:-4].any() and (storage[-4:] == -1).all()
    if unit is not None:
        assert expected_unit is not None and torch.equal(unit, expected_unit)
        assert (unit[:-1] > 0).all() and unit[-1] == -1


def test_floodgate_rescale_skips_direct_requests() -> None:
    """Only requests which need Q4 scoring write rescaled operands. All states are reset."""
    device = _triton_device()
    lengths = torch.tensor([2048, 2049, 1, 4, 8500], device=device, dtype=torch.int32)
    rows = 4 * lengths.numel()
    q = torch.full((rows, 64, 128), 32.0, device=device).to(torch.float8_e4m3fn)
    w = torch.ones((rows, 64), device=device)
    states = lengths.new_full((rows, 288), -1)
    expected_q, expected_w = rescale_fp8_tokens(q, w, w_dtype=torch.float16)
    sentinel_q = q.new_empty(q.shape)
    sentinel_q.view(torch.uint8).fill_(0x55)
    sentinel_w = w.new_full(w.shape, -7, dtype=torch.float16)
    with (
        patch.object(torch, "empty_like", return_value=sentinel_q),
        patch.object(torch, "empty", return_value=sentinel_w),
    ):
        actual_q, actual_w = rescale_fp8_tokens(
            q, w, w_dtype=torch.float16, clear=states, request_lens=lengths
        )
    active = (lengths > 2048).repeat_interleave(4)
    assert torch.equal(actual_q.view(torch.uint8)[active], expected_q.view(torch.uint8)[active])
    assert torch.equal(actual_w[active], expected_w[active])
    assert (actual_q.view(torch.uint8)[~active] == 0x55).all()
    assert (actual_w[~active] == -7).all()
    assert not states.any()


@pytest.mark.parametrize("total", [614399, 614400, 614401])
def test_scan_plan_live_keys(total: int) -> None:
    """Only the longest causal row per request counts toward the eviction threshold."""
    device = _triton_device()

    # Ragged lengths leave identical rounded step counts across the three totals.
    lengths = [131071, 122881, 98301, 120004, 100007]
    lengths.append(total - sum(lengths))
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    offsets = torch.arange(-3, 1, device=device, dtype=torch.int32)
    ctx_lens = (lens[:, None] + offsets).flatten()
    table = lens.new_zeros((len(lengths), 131072 // 64))
    plan = scan_plan(ctx_lens, 4, 76, table, 4, 64)
    assert plan.shape == (76, PLAN_WORDS)
    assert (plan[:, PLAN_LIVE_KEYS] == total).all()
    assert (plan[:, PLAN_LIVE_KEYS] >= SCAN_EVICT_FIRST_MIN_KEYS).eq(total >= 614400).all()


def test_floodgate_direct_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the partition and plan cache when short rows separate two scored ranges."""
    device = _triton_device()
    if device.type == "cpu":
        monkeypatch.setattr(FloodgateScanRunner, "cta_pairs", lambda device: 76)
    clusters = min(FloodgateScanRunner.cta_pairs(device), 76)
    requests = torch.tensor(
        [8500] + [4] * 35 + [2048, 2049, 2112, 1], device=device, dtype=torch.int32
    )
    lens = (requests[:, None] + torch.arange(-3, 1, device=device, dtype=torch.int32)).flatten()
    table = requests.new_zeros((len(requests), 133))
    table[:, 0] = torch.arange(len(requests), device=device)
    cache = {}
    for topk, diagnostic in [(2048, False), (1024, False), (2048, True)]:
        FloodgateScanRunner.plan_scan(
            cache,
            lens,
            len(lens),
            table,
            64,
            4,
            4,
            max_clusters=clusters,
            topk=topk,
            score_short_rows=diagnostic,
        )
        plan = next(reversed(cache.values()))
        steps = (requests + 255) // 256
        if not diagnostic:
            steps[requests <= topk] = 0
        ends = steps.cumsum(0)
        bounds = torch.arange(clusters + 1, device=device) * ends[-1] // clusters
        owners = torch.searchsorted(ends, bounds[:-1], right=True)
        expected = torch.stack(
            (owners, bounds[:-1] - (ends - steps)[owners], bounds[:-1], bounds[1:]), dim=1
        )
        assert torch.equal(plan[:, :4], expected)
        assert (plan[:, PLAN_LIVE_KEYS] == requests.sum()).all()
    assert len(cache) == 3

    lens.fill_(2048)
    empty = scan_plan(lens, 4, 76, table, 4, 64)
    assert (empty[:, 0] == len(requests)).all()
    assert not empty[:, 1:4].any()
    assert not empty[:, PLAN_BLOCK_IDS:PLAN_LIVE_KEYS].any()


@pytest.mark.parametrize("batch,ctx", [(64, 8192), (32, 32768)])
@pytest.mark.parametrize("inline", [False, True])
def test_floodgate_q4_replay(
    blackwell: torch.device, batch: int, ctx: int, inline: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay the same producer and consumer as requests finish, including an empty scan."""
    device = blackwell
    gen = torch.Generator(device=device).manual_seed(166)
    runner = FloodgateScanRunner
    clusters = min(runner.cta_pairs(), 76)
    rows, cap, page = batch * 4, 8192, 64
    pages = math.ceil(max(ctx, 8500) / page)
    # Share a small pool of index pages but use distinct, permuted MLA pages per request.
    idx_bt = torch.arange(pages, device=device, dtype=torch.int32).repeat(batch, 1)
    mla_bt = torch.randperm(batch * pages, device=device, dtype=torch.int32, generator=gen).view(
        batch, pages
    )
    packed = torch.empty(pages, page * 132, dtype=torch.uint8, device=device)
    keys = torch.randn(pages, page * 128, device=device, generator=gen) * 0.5
    packed[:, : page * 128] = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    packed[:, page * 128 :].view(torch.float32).uniform_(0.5, 1, generator=gen)
    idx_kv = packed.view(-1, page, 1, 132)
    iq = (torch.randn(rows, 64, 128, device=device, generator=gen) * 8).to(torch.float8_e4m3fn)
    iw = torch.randn(rows, 64, device=device, generator=gen)
    ref_q, ref_w = rescale_fp8_tokens(iq, iw, w_dtype=torch.float16)
    q = iq.new_empty(rows, 128, 576)
    pool = iq.new_empty(1, 576)
    out = iq.new_empty((rows, 128, 512), dtype=torch.bfloat16)
    requests = idx_bt.new_full((batch,), ctx)
    offsets = torch.arange(-3, 1, device=device, dtype=torch.int32)
    lens = idx_bt.new_empty(rows)
    scores = runner.scores_buffer(rows, pages * page, device)
    monkeypatch.setattr(runner, "scores_buffer", Mock(return_value=scores))
    cache = {}
    clear = idx_bt.new_empty(rows, 288)
    first, cached, reference = [runner.scratch(rows, cap, device) for _ in range(3)]

    def scan(buffers: tuple[torch.Tensor, torch.Tensor], *, prepare: bool = False) -> None:
        lists, states = buffers
        lists.fill_(-1)
        diagnostic = buffers is reference
        if diagnostic:
            idx_q, idx_w = ref_q, ref_w
        elif inline:
            idx_q, idx_w = iq, iw
        else:
            idx_q, idx_w = rescale_fp8_tokens(
                iq, iw, w_dtype=torch.float16, clear=states, request_lens=requests
            )
        runner.run(
            q,
            pool,
            mla_bt,
            idx_q,
            idx_w,
            None,
            idx_kv,
            idx_bt,
            lens,
            out,
            1.0,
            cap,
            lists=lists,
            states=states,
            sample_z=0.5,
            rows_per_request=4,
            scan_rows=4,
            max_clusters=clusters,
            mla_block_scale=2,
            mla_block_offset=1,
            pdl=True,
            scan_plan_cache=None if diagnostic else cache,
            inline_rescale=inline and not diagnostic,
            score_short_rows=diagnostic,
            states_cleared=not inline and not diagnostic,
            clear_states=clear if inline and not diagnostic else None,
            request_lens=requests if prepare else None,
        )

    def step() -> None:
        scan(first, prepare=True)
        scan(cached)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    cases = [[ctx] * batch]
    if batch == 64:
        cases.extend([[8500] * 47 + [pad] * 17 for pad in (4, 1)])
        cases.append([8500] + [4] * 40 + [2112, 2049, 2048] + [8500] * 20)
        cases.append([1, 4, 1024, 2048] * 16)
    for lengths in cases:
        requests.copy_(requests.new_tensor(lengths))
        expected_lens = (requests[:, None] + offsets).clamp_min(0).flatten()
        direct = (requests <= 2048).repeat_interleave(4)
        lens.copy_(expected_lens)
        scan(reference)
        ref_lists, ref_states = reference
        expected_plan = scan_plan(lens, 4, clusters, idx_bt, 4, page)
        scores.fill_(torch.nan)
        lens.fill_(-1)
        clear.fill_(-1)
        plan = next(iter(cache.values()))
        plan.fill_(-1)
        graph.replay()
        assert torch.equal(lens, expected_lens)
        assert torch.equal(plan[:, : PLAN_LIVE_KEYS + 1], expected_plan[:, : PLAN_LIVE_KEYS + 1])
        if inline:
            assert not clear.any()
        assert torch.isnan(scores[direct]).all()
        positions = torch.arange(2048, dtype=torch.int32, device=device)
        blocks = mla_bt.repeat_interleave(4, dim=0)[direct][:, positions // page]
        ids = (blocks * 2 + 1) * page + positions % page
        ids.masked_fill_(positions >= expected_lens[direct, None], -1)
        for lists, states in (first, cached):
            assert torch.equal(states[~direct], ref_states[~direct])
            counts = ref_states[~direct, 0]
            assert torch.equal(
                _checked_lists(lists[~direct], counts), _checked_lists(ref_lists[~direct], counts)
            )
            assert torch.equal(states[direct, 0], expected_lens[direct])
            assert not states[direct, 1:].any()
            assert torch.equal(
                _checked_lists(lists[direct, :2048], expected_lens[direct]),
                ids.sort(descending=True).values,
            )
            assert (lists[direct, 2048:] == -1).all()


@pytest.mark.parametrize(
    "heads,idx_heads,rpr", [(96, 32, 1), (128, 64, 1), (64, 32, 4), (128, 64, 4)]
)
def test_floodgate_multirow_publication(
    blackwell: torch.device, heads: int, idx_heads: int, rpr: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check full and partial publication batches against independently released warp counts."""
    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "0")
    rows, cap = 256, 8704
    requests = rows // rpr
    paired = rpr == 4 and heads == 64
    runner = FloodgateScanRunner
    # Reuse one request's K pages and vary the causal boundaries. Two clusters
    # force multiple publication batches, split requests and gaps of direct rows.
    inp = _make_decode_inputs(1, rpr, cap, heads, idx_heads, device=blackwell)
    table = inp.idx_bt.repeat(requests, 1)
    last = table.new_tensor([8192, 2112, 2113, 1, 2049, 2048, 8500, 4097]).repeat(requests // 8)
    last[-1] = 8192  # Shift the cluster boundary into the next request.
    offsets = torch.arange(1 - rpr, 1, device=table.device, dtype=torch.int32)
    lengths = (last[:, None] + offsets).clamp_min(0).flatten()
    q = inp.q.new_empty((rows, heads, 576))
    out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    iq = inp.iq.repeat(requests, 1, 1)
    iw = inp.iw.repeat(requests, 1)
    scores = runner.scores_buffer(rows, cap, table.device)

    def scan(aggregate: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lists, states = runner.scratch(rows, cap, table.device)
        lists.fill_(-1)
        scores.fill_(torch.nan)
        runner.run(
            q,
            inp.kv_pool,
            table,
            iq,
            iw,
            None,
            inp.idx_kv,
            table,
            lengths,
            out,
            inp.scale,
            cap,
            lists=lists,
            states=states,
            rows_per_request=rpr,
            scan_rows=rpr,
            pair_rows=paired,
            sample_z=0.5,
            max_clusters=2,
            list_gates=aggregate,
            aggregate_scored=aggregate,
            scan_plan_cache={},
        )
        return scores.view(torch.int16).clone(), states, _checked_lists(lists, states[:, 0], paired)

    reference = scan(False)
    actual = scan(True)
    for got, expected in zip(actual, reference, strict=True):
        assert torch.equal(got, expected)


@pytest.mark.parametrize("rpr", [1, 4])
def test_floodgate_windowed_ties(
    blackwell: torch.device, rpr: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check every state word and list entry with signed-zero gates and unsampled NaNs."""
    runner = FloodgateScanRunner
    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "0")
    device = blackwell
    rows, length, capacity = 256, 8192, 163840
    inp = _make_decode_inputs(1, rpr, length, 128, 64, device=device)
    if runner.cta_pairs() < 38:
        pytest.skip("Requires 38 resident CTA pairs")
    table = inp.idx_bt.repeat(rows // rpr, 1)
    table = torch.nn.functional.pad(table, (0, (capacity - length) // 64), value=-1)
    lens = length - torch.arange(rows, device=device, dtype=torch.int32) % 4
    if rpr == 4:
        lens = lens.view(-1, 4).flip(1).flatten()
    # A unit dot product with one nonzero weight reproduces the FP16 scales.
    iq = torch.zeros(rows, 64, 128, device=device)
    iq[:, 0, 0] = 1
    iw = iq[:, :, 0].half().contiguous()
    packed = inp.idx_kv.flatten(1)
    packed[:, : 64 * 128].fill_(0x38)  # E4M3 1.0
    pos = torch.arange(length, device=device)
    sample = pos % 128 // 16 == 4
    scale = torch.tensor([0.0, -0.0, -1.0, float("nan"), 1.0, -1.0, 0.0, 1.0], device=device)
    score = scale.repeat(length // 8)
    # The 264th sample is +0 and the 265th is -0 in the ordered FP16 histogram.
    score[sample] = torch.tensor([1.0] * 263 + [0.0] + [-0.0] * 760, device=device)
    packed[:, 64 * 128 :].view(torch.float32).copy_(score.view(-1, 64))
    lists, states = runner.scratch(rows, length, device)
    lists.fill_(-1)
    runner.run(
        inp.q.new_empty((rows, 128, 576)),
        inp.kv_pool,
        table,
        iq.to(torch.float8_e4m3fn),
        iw,
        None,
        inp.idx_kv,
        table,
        lens,
        iq.new_empty((rows, 128, 512), dtype=torch.bfloat16),
        1.0,
        length,
        lists=lists,
        states=states,
        sample_z=0.5,
        rows_per_request=rpr,
        scan_rows=rpr,
        max_clusters=38,
        max_row_len=capacity,
        scan_plan_cache={},
    )
    valid = pos[None, :] < lens[:, None]
    keep = valid & (score >= 0)
    expected = torch.zeros_like(states)
    expected[:, 0] = keep.sum(1)
    expected[:, 2] = 8 * 32
    expected[:, 4] = (lens != length).int() * 0x8000
    expected[:, 3] = 0x10000 | expected[:, 4]
    expected[:, 32 + 0xBC] = 263
    expected[:, 32 + 0x80] = 1
    expected[:, 32 + 0x7F] = 760
    assert torch.equal(states, expected)
    ids = torch.where(keep, pos.int(), -1)
    assert torch.equal(_checked_lists(lists, expected[:, 0]), ids.sort(descending=True).values)
    actual = runner.scores_buffer(rows, capacity, device)[:, :length]
    ref = score.half().expand_as(actual)
    assert torch.equal(actual.isnan() & valid, ref.isnan() & valid)
    finite = valid & ~ref.isnan()
    assert torch.equal(actual.view(torch.int16)[finite], ref.view(torch.int16)[finite])


def test_floodgate_direct_pairs(blackwell: torch.device) -> None:
    """A Q2 union belongs to the even query, with the final key exclusive to its peer."""
    inp = _make_decode_inputs(2, 4, 2048, 64, 32, device=blackwell)
    lens = inp.kv_lens
    lens[:4] = lens.new_tensor([-2, -1, 0, 1])
    out = inp.q.new_empty((8, 64, 512), dtype=torch.bfloat16)
    args = inp.args(out, 1024)
    lists, states = FloodgateScanRunner.scratch(8, 1024, blackwell)
    lists.fill_(-1)
    FloodgateScanRunner.run(
        *args,
        lists=lists,
        states=states,
        rows_per_request=4,
        scan_rows=2,
        pair_rows=True,
    )
    assert not states[1::2].any()
    assert torch.equal(states[::2, 0], lens[1::2].clamp_min(0))
    for row in (2, 4, 6):
        length = int(lens[row + 1])
        ids = torch.arange(length, dtype=torch.int32, device=lens.device) + (row // 4) * 2048
        ids |= 3 << 29
        ids[-1] ^= 1 << 29
        union = lists[row : row + 2].flatten()
        assert torch.equal(union[:length].sort().values, ids.sort().values)
        assert (union[length:] == -1).all()

    # One member of the second pair has no keys, but its peer reads a large value.
    inp.q.view(torch.uint8).zero_()
    inp.kv_pool.view(torch.uint8).fill_(0x70)  # E4M3 128
    out.fill_(torch.nan)
    VarlenSparseMlaDecodeRunner.run(
        *args,
        lists=lists,
        states=states,
        rows_per_request=4,
        scan_rows=2,
        pair_rows=True,
        attend_only=True,
    )
    ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, states[:, 0], inp.scale, pair_rows=True)
    assert (out[lens <= 0] == 0).all()
    torch.testing.assert_close(out[lens > 0].float(), ref[lens > 0], rtol=0.005, atol=0)


@pytest.mark.parametrize("count", [1, 2, 3, 24, 61])
@pytest.mark.cpu_only
def test_floodgate_state_ring(count: int) -> None:
    """Simulate eager warmup and fixed-pointer graph replay, including the last-to-first edge."""
    owner = object()
    layers = []
    for i in range(count):
        for shared in (False, True):
            mla = SimpleNamespace(
                pp_mapping=owner,
                layer_idx=2 * i + int(shared),
                num_hidden_layers=2 * count,
                mqa=SimpleNamespace(indexer=None if shared else SimpleNamespace(n_heads=32)),
            )
            fg.register_layer(mla)
            if shared:
                assert not hasattr(mla, "_floodgate_selector")
            else:
                fg.register_layer(mla)
                layers.append(mla)

    draft = SimpleNamespace(
        pp_mapping=owner, layer_idx=2 * count, num_hidden_layers=2 * count, mqa=layers[0].mqa
    )
    fg.register_layer(draft)
    assert not hasattr(draft, "_floodgate_selector")
    assert layers[0]._floodgate_selector[0].selectors == count

    def capture(rows: int) -> list:
        return [
            fg._scratch_ring(layer, rows, torch.device("cpu"), 128, inline_rescale=True)
            for layer in layers
        ]

    def step(bindings: list, epoch: int) -> None:
        previous = bindings[-1][1]
        for i, (lists, active, retired) in enumerate(bindings):
            assert lists.data_ptr() == bindings[0][0].data_ptr()
            if count == 1:
                assert retired is None
                # The single-selector path invokes run with states_cleared=False.
                active.zero_()
            else:
                assert retired.data_ptr() == previous.data_ptr() != active.data_ptr()
                if i or epoch:
                    assert torch.all(retired == (epoch * count + i))
                retired.zero_()
            assert not active.any()
            active.fill_(epoch * count + i + 1)
            # A shared K2 consumes the same selection and cannot advance the ring.
            assert torch.all(active == (epoch * count + i + 1))
            previous = active

    warm = capture(4)
    step(warm, 0)
    step(capture(8), 0)
    graph = capture(4)
    assert len({active.data_ptr() for _, active, _ in graph}) == (
        1 if count == 1 else 2 + count % 2
    )
    for epoch in range(1, 4):
        step(graph, epoch)
    step(capture(4), 4)
    if count > 1:
        # A partial eager pass must not poison the next complete forward.
        _, active, _ = fg._scratch_ring(layers[0], 4, torch.device("cpu"), 128, inline_rescale=True)
        active.fill_(-1)
        step(capture(4), 0)

    other = SimpleNamespace(pp_mapping=owner, layer_idx=0, mqa=layers[0].mqa)
    fg.register_layer(other)
    assert other._floodgate_selector[0] is not layers[0]._floodgate_selector[0]
    assert layers[-1]._floodgate_selector[0].selectors == count


@pytest.mark.cpu_only
def test_cold_capture_does_not_cache_scratch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph-private allocation must never become the next graph's eager scratch."""
    layer = SimpleNamespace(pp_mapping=object(), layer_idx=0, mqa=SimpleNamespace(indexer=object()))
    fg.register_layer(layer)
    fg.register_layer(SimpleNamespace(pp_mapping=layer.pp_mapping, layer_idx=1, mqa=layer.mqa))
    device = torch.device("cuda")
    lists = Mock(is_cuda=True)
    monkeypatch.setattr(torch, "empty", Mock(return_value=lists))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _, active, retired = fg._scratch_ring(layer, 4, device, 128, inline_rescale=True)
    assert active is lists.new_empty.return_value and retired is None
    assert not layer._floodgate_selector[0].buffers

    # Neither kernel's workspace cache may retain graph-private allocations.
    monkeypatch.setattr(torch, "zeros", Mock(return_value=lists))
    monkeypatch.setattr(FloodgateScanRunner, "_consts", {})
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "_consts", {})
    lists.__getitem__ = Mock(return_value=lists)
    FloodgateScanRunner.scores_buffer(4, 128, device)
    VarlenSparseMlaDecodeRunner._row_buffer("lse", 4, (1, 64), torch.float32, device)
    assert not FloodgateScanRunner._consts and not VarlenSparseMlaDecodeRunner._consts


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.cpu_only
def test_floodgate_pair_rows_threshold(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not FloodgateScanRunner.default_pair_rows(64, 1, 0, 8, 16)
    for mode in ("auto", "0", "1"):
        monkeypatch.setenv(fg.PAIR_ROWS_ENV, mode)
        for rows in (16 - n, 16):
            for scan_rows in (0,) if n == 2 else (0, n):
                expected = rows >= 16 if mode == "auto" else mode == "1"
                assert FloodgateScanRunner.default_pair_rows(64, n, scan_rows, 8, rows) == expected
                assert not FloodgateScanRunner.default_pair_rows(128, n, scan_rows, 8, rows)


@pytest.mark.parametrize(
    "dtype,idx_heads,rpr,paired,pdl",
    [
        (torch.float32, 64, 1, False, True),
        (torch.float16, 64, 4, False, False),
        (torch.bfloat16, 32, 4, True, True),
        (torch.float32, 32, 2, False, True),
    ],
)
def test_floodgate_inline_rescale(
    blackwell: torch.device,
    dtype: torch.dtype,
    idx_heads: int,
    rpr: int,
    paired: bool,
    pdl: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare both the plan-producing and plan-consuming kernels with standalone rescaling."""
    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "0")
    # One cluster forces wraps of the three SMEM item slots, and two chunks per row.
    batch, length, cap = 5, 4352, 8192
    heads = 64 if idx_heads == 32 else 128
    inp = _make_decode_inputs(batch, rpr, length, heads, idx_heads, device=blackwell)
    rows = inp.q.shape[0]
    q = inp.q
    device = blackwell
    gen = torch.Generator(device=device).manual_seed(182)
    raw = torch.randn((rows, idx_heads + 1, 128), generator=gen, device=device)
    raw *= torch.rand((rows, idx_heads + 1, 1), generator=gen, device=device) * 110
    raw[:, 0] = 448
    raw[:, 1, :8] = torch.arange(8, device=device) * (2**-9)
    raw[:, 2] = 0
    iq = raw.clamp(-448, 448).to(torch.float8_e4m3fn)[:, :-1]
    assert not iq.is_contiguous()
    iw = torch.randn((rows, idx_heads), generator=gen, device=device).to(dtype)
    iw[0, 0] = 65504
    if idx_heads == 64:
        iq[1].view(torch.uint8).zero_()
        # The two half-ULPs must not change the unit. Keep head zero visible in the scores.
        iq[1, 0].view(torch.uint8).fill_(0x30)
        iw[1].zero_()
        iw[1, 0] = 1
        iw[1, 16] = iw[1, 48] = 2**-24
    runner = FloodgateScanRunner
    out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    lists, states = runner.scratch(rows, cap, device)
    ref_q, ref_w = rescale_fp8_tokens(iq.contiguous(), iw, w_dtype=torch.float16, clear=states)
    assert not torch.equal(ref_q.view(torch.uint8), iq.view(torch.uint8))
    lengths = inp.kv_lens
    table = inp.idx_bt
    scores = runner.scores_buffer(rows, length, device)
    monkeypatch.setattr(runner, "scores_buffer", Mock(return_value=scores))
    cache = {}
    poison = 0x5A5A5A5A
    guard = torch.full((rows * 288 + 8,), poison, device=device, dtype=torch.int32)
    clear = guard[4:-4].view(rows, 288)
    actual_lens = lengths.clone() if rpr == 1 else torch.zeros_like(lengths)
    request_lens = actual_lens if rpr == 1 else lengths[rpr - 1 :: rpr].contiguous()

    def scan(inline: bool, first: bool = False) -> None:
        lists.fill_(-1)
        scores.zero_()
        runner.run(
            q,
            inp.kv_pool,
            table,
            iq if inline else ref_q,
            iw if inline else ref_w,
            None,
            inp.idx_kv,
            table,
            actual_lens if inline else lengths,
            out,
            inp.scale,
            cap,
            lists=lists,
            states=states,
            states_cleared=True,
            max_clusters=1,
            rows_per_request=rpr,
            scan_rows=rpr,
            sample_z=0.5,
            pdl=pdl,
            pair_rows=paired,
            scan_plan_cache=cache if inline else {},
            inline_rescale=inline,
            clear_states=clear if inline else None,
            request_lens=request_lens if first else None,
        )

    scan(False)
    expected = (
        scores.view(torch.int16).clone(),
        states.clone(),
        _checked_lists(lists, states[:, 0], paired),
    )
    ref_plan = scan_plan(lengths, rpr, 1, table, rpr, 64)

    def check() -> None:
        assert not clear.any() and (guard[:4] == poison).all() and (guard[-4:] == poison).all()
        assert torch.equal(actual_lens, lengths)
        assert torch.equal(scores.view(torch.int16), expected[0])
        assert torch.equal(states, expected[1])
        assert torch.equal(_checked_lists(lists, expected[1][:, 0], paired), expected[2])
        assert len(cache) == 1
        plan = next(iter(cache.values()))
        assert torch.equal(plan[:, : PLAN_LIVE_KEYS + 1], ref_plan[:, : PLAN_LIVE_KEYS + 1])

    for first in (True, False):
        states.zero_()
        clear.fill_(poison)
        scan(True, first)
        check()

    if paired:
        # Replay the producer at fixed addresses with all its outputs poisoned.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            scan(True, True)
        for _ in range(2):
            states.zero_()
            clear.fill_(poison)
            actual_lens.fill_(-1)
            next(iter(cache.values())).fill_(-1)
            graph.replay()
            check()


@pytest.mark.parametrize("mode", ["inline", "serial", "overlap"])
@pytest.mark.cpu_only
def test_scan_plan_cache(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Exercise both forward schedules and the direct runner with one plan per step."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import fp8_shift
    from tensorrt_llm._torch.modules import multi_stream_utils

    inline = mode == "inline"
    overlap = mode == "overlap"
    fork = Mock(side_effect=lambda main, aux, *_: (main(), aux()))
    monkeypatch.setattr(multi_stream_utils, "maybe_execute_in_parallel", fork)
    monkeypatch.setattr(multi_stream_utils, "do_multi_stream", lambda: True)

    monkeypatch.delenv(fg.SCAN_PLAN_ENV, raising=False)
    monkeypatch.setenv(fg.SCAN_ROWS_ENV, "4")
    monkeypatch.setenv(fg.PAIR_ROWS_ENV, "1")
    monkeypatch.setenv(fg.STRIDE_ENV, "8")
    if inline or overlap:
        monkeypatch.delenv(fg.INLINE_RESCALE_ENV, raising=False)
    else:
        monkeypatch.setenv(fg.INLINE_RESCALE_ENV, "0")
    monkeypatch.setenv(fg.PDL_ENV, "1")
    monkeypatch.setattr(FloodgateScanRunner, "cta_pairs", lambda device: 76)
    planner = Mock(return_value=torch.empty((76, PLAN_WORDS), dtype=torch.int32, device="cpu"))
    monkeypatch.setattr(scan_fp8, "scan_plan", planner)

    def simulate_scan(*args, **kwargs) -> None:
        if kwargs["scan_plan_cache"] is not None:
            key, plan = FloodgateScanRunner._planned(
                kwargs["scan_plan_cache"],
                args[8],
                rows,
                4,
                76,
                args[7],
                4,
                64,
                prepare_step=kwargs["request_lens"] is not None,
            )
            kwargs["scan_plan_cache"][key] = plan

    scan = Mock(side_effect=simulate_scan)
    monkeypatch.setattr(FloodgateScanRunner, "run", scan)
    attend = Mock()
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "run", attend)
    batch, heads, idx_heads = (32, 128, 64) if overlap else (1, 48, 32)
    rows = batch * 4
    q = torch.empty(rows, heads, 192, device="cpu", dtype=torch.bfloat16)
    out = q.new_empty(rows, heads, 128)
    padded = idx_heads if overlap else idx_heads + 1
    iq = q.new_empty(rows + 2, padded, 128, dtype=torch.float8_e4m3fn)[:, :idx_heads]
    iw = q.new_empty(rows + 2, idx_heads, dtype=torch.float32)
    rescale = Mock(return_value=(iq[2:].contiguous(), iw[2:].half()))
    monkeypatch.setattr(fp8_shift, "rescale_fp8_tokens", rescale)
    table = q.new_zeros((batch, 64), dtype=torch.int32)
    manager = SimpleNamespace(
        tokens_per_block=64,
        max_seq_len=4096,
        get_primary_pool_page_index_params=lambda layer: (2, layer),
        get_indexer_k_cache_buffers=lambda _: q.new_empty(1, 64, 1, 132, dtype=torch.uint8),
    )
    md = SimpleNamespace(
        num_seqs=batch,
        num_generations=batch,
        num_contexts=0,
        num_ctx_tokens=2,
        kv_cache_manager=manager,
        kv_lens_cuda=table.new_full((batch,), 4096),
        indexer_k_cache_block_offsets=table,
        _cached_block_table_gen=table,
        _cached_pool_view=iq.new_empty(128, 576),
        _ensure_pool_view_cached=lambda: None,
    )
    cache = fg._scan_plan_cache(md)
    assert cache == {}

    def rope(*args: object) -> None:
        assert not planner.called

    mqa = SimpleNamespace(
        indexer=SimpleNamespace(layer_idx=0, index_topk=2048, n_heads=idx_heads),
        get_local_layer_idx=lambda _: 0,
        mla_rope_generation=rope,
    )
    mla = SimpleNamespace(
        mqa=mqa,
        num_heads_tp=heads,
        num_heads_tp_cp=heads,
        qk_head_dim=192,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        kv_lora_rank=512,
        v_head_dim=128,
        softmax_scale=1.0,
        k_b_proj_trans=q,
        _locality_domain_k_b_proj_trans_shards=None,
        _bmm_bf16_out=Mock(),
        v_b_proj=q.new_empty((heads, 512, 128)),
        _locality_domain_v_b_proj_shards=None,
        pp_mapping=object(),
        aux_stream=object(),
        ln_events=(object(), object()),
    )
    intermediates = (iq, None, None, iw, None)
    stack = [SimpleNamespace(**vars(mla), layer_idx=i) for i in range(2)]
    for member in stack:
        fg.register_layer(member)
    for layer, mla in enumerate(stack):
        mqa.indexer.layer_idx = layer
        fg.forward_generation(mla, q, md, out, None, intermediates)
        assert mla._bmm_bf16_out.call_args.args[1] is mla.v_b_proj
        assert mla._bmm_bf16_out.call_args.args[3].data_ptr() == out.data_ptr()
        assert fork.call_count == (layer + 1 if overlap else 0)
        assert scan.call_args.kwargs["scan_plan_cache"] is cache
        assert not scan.call_args.kwargs["pair_rows"]
        assert scan.call_args.kwargs["inline_rescale"] == inline
        assert (scan.call_args.kwargs["request_lens"] is not None) == (layer == 0)
        if inline:
            rescale.assert_not_called()
            assert scan.call_args.kwargs["clear_states"] is not None
            assert scan.call_args.args[3].data_ptr() == iq[2:].data_ptr()
            assert scan.call_args.args[4].data_ptr() == iw[2:].data_ptr()
        else:
            assert rescale.call_count == layer + 1
            assert rescale.call_args.kwargs["pdl"] == (not overlap)
            if overlap:
                passed_lens = rescale.call_args.kwargs["request_lens"]
                assert passed_lens.data_ptr() == md.kv_lens_cuda.data_ptr()
                assert rescale.call_args.kwargs["topk"] == 2048
            assert rescale.call_args.kwargs["clear"] is scan.call_args.kwargs["states"]
            assert rescale.call_args.args[0].is_contiguous()
            assert scan.call_args.args[3] is rescale.return_value[0]
            assert scan.call_args.args[4] is rescale.return_value[1]
        assert attend.call_args.kwargs["attend_epoch"] == 0
        active = scan.call_args.kwargs["states"]
        shared = SimpleNamespace(**vars(mla))
        shared.mqa = SimpleNamespace(indexer=None, get_local_layer_idx=lambda _: 1)
        fg.run(shared, md, None, iq.new_empty(rows, heads, 576))
        assert scan.call_count == layer + 1
        assert attend.call_args.kwargs["states"] is active
        assert attend.call_args.args[1].data_ptr() == md._cached_pool_view[64:].data_ptr()
        assert attend.call_args.kwargs["attend_epoch"] == 1
        # Use the actual runner's key with the exact inputs forwarded to K1.
        FloodgateScanRunner.plan_scan(cache, scan.call_args.args[8], rows, table, 64, 4, 4)
    assert len(cache) == 1 and not planner.called
    md._group_remap_batched = {}
    DSAtrtllmAttentionMetadata._invalidate_pool_view_cache(md)
    assert fg._scan_plan_cache(md) == {} and fg._scan_plan_cache(md) is not cache
    monkeypatch.setenv(fg.SCAN_PLAN_ENV, "0")
    assert fg._scan_plan_cache(md) is None
    single = SimpleNamespace(**vars(mla))
    del single._floodgate_selector
    fg.run(single, md, intermediates, iq.new_empty(rows, heads, 576))
    assert scan.call_args.kwargs["clear_states"] is None
    assert scan.call_args.kwargs["scan_plan_cache"] is None
    assert rescale.call_count == {"inline": 0, "overlap": 2, "serial": 3}[mode]
    if overlap:
        for value in ("1", "0"):
            monkeypatch.setenv(fg.INLINE_RESCALE_ENV, value)
            assert not fg._overlap_rescale(mla, md, rows, intermediates)
        monkeypatch.delenv(fg.INLINE_RESCALE_ENV)
        monkeypatch.setattr(multi_stream_utils, "do_multi_stream", lambda: False)
        assert not fg._overlap_rescale(mla, md, rows, intermediates)


@pytest.mark.cpu_only
def test_opt_in_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Floodgate must be opt-in and disabled by default."""
    monkeypatch.delenv(fg.FLOODGATE_ENV, raising=False)
    assert not fg.enabled()
    assert not fg.applies(Mock(), Mock(), 1)
    monkeypatch.setenv(fg.FLOODGATE_ENV, "1")
    assert fg.enabled()


@pytest.mark.parametrize(
    "heads,idx_heads,num_reqs,rpr,ctx,pair_rows",
    [
        (128, 64, 1, 1, 4096, False),
        (128, 64, 32, 1, 8192, False),
        (128, 64, 128, 1, 4096, False),
        pytest.param(128, 64, 2, 4, 32768, False, id="dm3_2x32k"),
        (128, 64, 8, 4, 8192, False),
        (128, 64, 64, 4, 8192, False),
        (64, 32, 4, 1, 8192, False),
        (64, 32, 16, 4, 8192, True),
        pytest.param(64, 32, 8, 4, 32768, True, id="gm3_8x32k"),
        pytest.param(64, 32, 64, 4, 8192, True, id="gm3_64x8k"),
        # Dense short-context path (no sample gate below 2113 keys)
        (128, 64, 4, 1, 1024, False),
    ],
)
def test_floodgate_matches_reference(
    blackwell: torch.device,
    heads: int,
    idx_heads: int,
    num_reqs: int,
    rpr: int,
    ctx: int,
    pair_rows: bool,
) -> None:
    """Kernel 1 (scan_only) + Kernel 2 (attend_only) match PyTorch variable-K sparse MLA."""

    device = blackwell
    inp = _make_decode_inputs(num_reqs, rpr, ctx, heads, idx_heads, device=device)
    rows = inp.q.shape[0]
    k_cap = 8192
    topk = 2048
    stride = 8
    lists, states = FloodgateScanRunner.scratch(rows, k_cap, device)
    states.zero_()
    out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    threshold = fg.WIDE_SCAN_TOKENS_32 if idx_heads <= 32 else fg.WIDE_SCAN_TOKENS_64
    # Exercise the four-way helper schedule below the wide-scan threshold.
    four_way = rpr == 4 and num_reqs == 2 and not pair_rows
    scan_rows = rpr if rpr == 4 and (four_way or num_reqs * ctx >= threshold) else 0
    paired_split = pair_rows and num_reqs == 8
    paired_multi_wave = pair_rows and num_reqs == 64
    mla = SimpleNamespace(softmax_scale=inp.scale)
    md = SimpleNamespace(_cached_block_table_gen=inp.idx_bt)
    sel = fg.run_scan_only(
        mla,
        md,
        inp.q,
        inp.kv_pool,
        inp.iq,
        inp.iw,
        inp.idx_kv,
        inp.idx_bt,
        inp.kv_lens,
        out,
        lists,
        states,
        rows=rows,
        n=rpr,
        topk=topk,
        stride=stride,
        z=0.5,
        scan_rows=scan_rows,
        pair_rows=pair_rows,
        block_scale=1,
        block_offset=0,
        max_len=ctx,
        scan_plan_cache={} if four_way or paired_split or paired_multi_wave else None,
    )
    fg.run_attend_only(mla, md, inp.q, inp.kv_pool, out, sel)
    torch.cuda.synchronize()

    if four_way and VarlenSparseMlaDecodeRunner.cta_pairs() == 76:
        config = VarlenSparseMlaDecodeRunner.switches
        assert (
            not config["q_by_k_loader"] and config["sc_helpers"] and config["sc_helper_group"] == 4
        )
    if paired_split and VarlenSparseMlaDecodeRunner.cta_pairs() == 76:
        config = VarlenSparseMlaDecodeRunner.switches
        assert scan_rows == 0 and sel.att_scan_rows == 2
        assert config["pair_rows"] and config["split_combine"]
        assert not (config["sc_helpers"] or config["split_combine_tmem"])
    if paired_multi_wave and VarlenSparseMlaDecodeRunner.cta_pairs() == 76:
        config = VarlenSparseMlaDecodeRunner.switches
        assert config["pair_rows"] and config["num_heads"] == 128
        assert config["k_cap"] == 8192
        assert config["kv_inplace"] and config["kv_stages"] == 5
        assert config["q_first"] and not config["q_by_k_loader"]
        assert not (config["stream_k"] or config["sk_kept"] or config["split_combine"])

    cnts = sel.contiguous_kept_counts()
    assert cnts.is_contiguous() and cnts.shape == (rows,) and cnts.dtype == torch.int32
    active = cnts[::2] if pair_rows else cnts
    assert (active > 0).all() and (active <= k_cap * (2 if pair_rows else 1)).all()
    if ctx <= 2048:
        assert torch.equal(active, inp.kv_lens[1::2].clamp_min(0) if pair_rows else inp.kv_lens)

    # Verify accuracy against PyTorch FP32 reference over the exact variable-length selection lists
    # Include the last two pool lists for paired batches spanning multiple waves.
    check = slice(-16, None) if paired_multi_wave else slice(rows if paired_split else 16)
    ref = _reference_sparse_mla(
        inp.q[check],
        inp.kv_pool,
        lists[check],
        cnts[check],
        inp.scale,
        pair_rows=pair_rows,
    )
    assert torch.isfinite(out).all()
    actual = out[check].float().flatten(1)
    expected = ref.flatten(1)
    cosine = torch.nn.functional.cosine_similarity(actual, expected)
    assert (cosine > 0.999).all()
    assert ((actual - expected).norm(dim=1) < 0.05 * expected.norm(dim=1)).all()


@pytest.mark.parametrize("heads,idx_heads,seed", [(128, 64, 77), (96, 32, 896), (48, 32, 848)])
def test_floodgate_cuda_graph_capture_and_replay(
    blackwell: torch.device, heads: int, idx_heads: int, seed: int
) -> None:
    """Check eager decode and capture/replay, including Kimi 96H and 48H."""
    device = blackwell
    rows = 8
    inp = _make_decode_inputs(rows, 1, 8192, heads, idx_heads, seed=seed, device=device)
    k_cap = 8192
    lists, states = FloodgateScanRunner.scratch(rows, k_cap, device)
    out_lat = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    args = inp.args(out_lat, k_cap)

    def _step() -> None:
        FloodgateScanRunner.run(*args, lists=lists, states=states, pdl=True, sample_z=0.5)
        VarlenSparseMlaDecodeRunner.run(
            *args,
            lists=lists,
            states=states,
            attend_only=True,
            attend_q_early=True,
            pdl=True,
            umma_ptx=True,
        )

    _step()
    torch.cuda.synchronize()
    assert ((states[:, 0] > 0) & (states[:, 0] <= k_cap)).all()
    eager_lat = out_lat.clone()
    ref_lat = _reference_sparse_mla(inp.q, inp.kv_pool, lists, states[:rows, 0], inp.scale)
    cos = torch.nn.functional.cosine_similarity(
        eager_lat.float().reshape(-1), ref_lat.reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Floodgate CUDA Graph cosine too low: {cos}"

    out_lat.zero_()
    FloodgateScanRunner._consts.clear()
    VarlenSparseMlaDecodeRunner._consts.clear()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_lat.float(), eager_lat.float(), atol=1e-2, rtol=1e-2)
    assert not FloodgateScanRunner._consts and not VarlenSparseMlaDecodeRunner._consts
    if heads == 128:
        for length, value in ((0, 1.0), (129, 2.0)):
            inp.kv_lens.fill_(length)
            inp.kv_pool.copy_(torch.full_like(inp.kv_pool, value, dtype=torch.float32))
            out_lat.fill_(torch.nan)
            g.replay()
            assert (states[:, 0] == length).all()
            if length:
                ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, inp.kv_lens, inp.scale)
                torch.testing.assert_close(out_lat.float(), ref, rtol=0.005, atol=0)
            else:
                assert (out_lat == 0).all()


def test_floodgate_attention_only_replay(blackwell: torch.device) -> None:
    """The same helper epoch must be safe without an intervening selector."""
    runner = VarlenSparseMlaDecodeRunner
    if runner.cta_pairs() < 17:
        pytest.skip("Requires at least 17 resident CTA pairs")
    inp = _make_decode_inputs(1, 1, 128, 128, 64, device=blackwell)
    out = inp.q.new_empty((1, 128, 512), dtype=torch.bfloat16)
    lists, states = runner.scratch(1, 8192, blackwell)
    lists.zero_()
    states.zero_()
    states[0, 0] = 1

    def attend() -> None:
        runner.run(
            *inp.args(out, 8192), lists=lists, states=states, attend_only=True, pair_rows=False
        )

    attend()
    assert runner.switches["sc_helpers"]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attend()
    for value in (1, 2, 4):
        inp.q.view(torch.uint8).zero_()
        inp.kv_pool.copy_(torch.full_like(inp.kv_pool, value, dtype=torch.float32))
        out.fill_(torch.nan)
        graph.replay()
        assert (out == value).all()


@pytest.mark.parametrize(
    "heads,pdl,kept",
    [
        (96, False, (1536, 1537, 2304, 2305)),
        (96, True, (2048, 2049, 2176, 2177)),
        (128, False, (1536, 1537, 2304, 2305)),
        (128, True, (2048, 2049, 2176, 2177)),
        # Two 128-head rows exceed the paired-lane limit even with enough idle CTAs.
        (128, True, (1152, 1153)),
        # A single 96-head row also checks the masked stores after the final real head.
        (96, True, (1153,)),
        (128, True, (1,)),
        # Only even CTAs publish for 64 heads. Exercise one, two, three and eight tiles.
        (64, True, (2150,)),
        (64, False, (1152, 1153)),
        (64, True, (2304, 2305)),
        (64, True, (0, 8192)),
    ],
)
def test_floodgate_helper_epochs(
    blackwell: torch.device, heads: int, pdl: bool, kept: tuple[int, ...]
) -> None:
    """Reuse both counter pairs twice and guard the physical padding beyond the last row."""

    device = blackwell
    counts = torch.tensor(kept, dtype=torch.int32, device=device)
    # An empty row still consumes a masked tile.
    tiles = ((counts + 127) // 128).clamp_min(1)
    per_split = (tiles + 8) // 9
    live = (tiles + per_split - 1) // per_split
    counter = live + ((live * live) << 16)
    expected = torch.stack((counter, counter if heads > 64 else torch.zeros_like(counter)), dim=1)
    rows, cap = counts.numel(), 8192
    runner = VarlenSparseMlaDecodeRunner
    # The helpers require at least 16 idle CTAs and at most 12 merge tasks per idle CTA.
    idle_ctas = 2 * (runner.cta_pairs() - 9 * rows)
    tasks = rows * (64 if heads == 64 else 128)
    if idle_ctas < 16 or tasks > 12 * idle_ctas:
        pytest.skip("Not enough idle clusters for nine-way split helpers")
    inp = _make_decode_inputs(rows, 1, cap, heads, 32, device=device)
    lists, states = FloodgateScanRunner.scratch(rows, cap, device)
    lists.copy_(torch.arange(rows * cap, dtype=torch.int32, device=device).view(rows, cap))
    states.zero_()
    states[:, 0] = counts
    control_states = states.clone()
    storage = torch.full((rows * heads + 32, 512), -123, device=device, dtype=torch.bfloat16)
    out = storage[:-32].view(rows, heads, 512)

    def attend(
        q: torch.Tensor,
        kv: torch.Tensor,
        epoch: int,
        result: torch.Tensor,
        counters: torch.Tensor,
        *,
        group: int | None = None,
    ) -> None:
        result.fill_(torch.nan)
        runner.run(
            q,
            kv,
            inp.idx_bt,
            inp.iq,
            inp.iw,
            None,
            inp.idx_kv,
            inp.idx_bt,
            inp.kv_lens,
            result,
            inp.scale,
            cap,
            lists=lists,
            states=counters,
            sc_helper_group=group,
            attend_only=True,
            fresh_counters=True,
            pdl=pdl,
            attend_epoch=epoch,
            attend_q_early=epoch == 0,
            umma_ptx=True,
        )

    control = torch.empty_like(out)
    # The five layers share immutable indices but have different queries and KV payloads.
    gen = torch.Generator(device=device).manual_seed(43)
    for epoch in range(5):
        q = (torch.randn(rows, heads, 576, generator=gen, device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        kv = inp.kv_pool.view(torch.uint8).roll(epoch, 0).view(torch.float8_e4m3fn)
        attend(q, kv, epoch, out, states)
        assert runner.switches["sc_helpers"]
        assert runner.switches["sc_helper_group"] == 9
        assert runner.switches["kv_inplace"]
        assert runner.switches["sc_single"]
        paired = rows * heads <= 128 and 2 * tasks <= 12 * idle_ctas
        assert runner.switches["sc_pair"] == paired
        assert runner.switches["sc_vec"] == (4 if paired or (pdl and epoch > 0) else 8)
        assert runner.switches["shared_list_early"] == (pdl and epoch > 0)
        assert (storage[-32:] == -123).all()
        current, alternate = (18, 13) if epoch % 2 == 0 else (13, 18)
        assert not states[:, alternate : alternate + 2].any()
        assert torch.equal(states[:, current : current + 2], expected)
        ref = _reference_sparse_mla(q, kv, lists, counts, inp.scale)
        cosine = torch.nn.functional.cosine_similarity(out.float().flatten(1), ref.flatten(1))
        assert (cosine[counts > 0] > 0.999).all()
        assert not out[counts == 0].any()
        # A group wider than the nine live splits takes the general one-lane
        # path with the same summation order and an extra masked load.
        if pdl or heads == 64:
            attend(q, kv, epoch, control, control_states, group=10)
            assert not runner.switches["sc_single"] and not runner.switches["sc_pair"]
            assert torch.equal(states, control_states)
            assert torch.equal(control.view(torch.int16), out.view(torch.int16))


def test_floodgate_helper_exact(blackwell: torch.device) -> None:
    """Use power-of-two softmax weights so BF16 output equals the FP32 reference exactly."""

    runner = VarlenSparseMlaDecodeRunner
    if runner.cta_pairs() < 17:
        pytest.skip("Nine active clusters and eight helper clusters required")
    device = blackwell
    heads, splits, keys, cap = 128, 9, 256, 8192
    inp = _make_decode_inputs(1, 1, splits * keys, heads, 64, device=device)
    lists, states = runner.scratch(1, cap, device)
    lists[0, : splits * keys] = torch.arange(splits * keys, dtype=torch.int32, device=device)
    states.zero_()
    states[0, 0] = splits * keys
    out = inp.q.new_empty((1, heads, 512), dtype=torch.bfloat16)
    head = torch.arange(heads, device=device)
    payload = torch.zeros((splits, 576), device=device, dtype=torch.float32)
    gen = torch.Generator(device=device).manual_seed(42)
    payload[:, :512] = torch.randint(-4, 5, (splits, 512), generator=gen, device=device)
    payload[:, 512 : 512 + splits] = 3 * torch.eye(splits, device=device)
    kv = payload.repeat_interleave(keys, dim=0).to(torch.float8_e4m3fn)
    for epoch in range(5):
        chosen = (head + epoch) % splits
        query = payload.new_zeros((1, heads, 576))
        query[0, head, 512 + chosen] = 1
        runner.run(
            query.to(torch.float8_e4m3fn),
            kv,
            inp.idx_bt,
            inp.iq,
            inp.iw,
            None,
            inp.idx_kv,
            inp.idx_bt,
            inp.kv_lens,
            out,
            math.log(2),
            cap,
            lists=lists,
            states=states,
            attend_only=True,
            attend_epoch=epoch,
            split_kv=splits,
            kv_inplace=False,
            split_combine_helpers=True,
        )
        assert runner.switches["sc_single"] and not runner.switches["kv_inplace"]
        # The chosen split gets weight 2**3. Each other split gets weight one.
        expected = (payload[:, :512].sum(0) + 7 * payload[chosen, :512]) / 16
        assert torch.equal(out[0].float(), expected)


@pytest.mark.parametrize("rows,splits", [(8, 8), (32, 2)])
def test_floodgate_48h_reduction(blackwell: torch.device, rows: int, splits: int) -> None:
    """Compare the two-split TMEM merge and eight-split vector loads to the FP32 reducer."""
    runner = VarlenSparseMlaDecodeRunner
    device = blackwell
    cap, heads = 8192, 48
    inp = _make_decode_inputs(rows, 1, 4096, heads, 32, device=device)
    if runner.cta_pairs() < 64:
        pytest.skip("Requires 64 resident CTA pairs")
    lists, states = runner.scratch(rows, cap, device)
    lists.fill_(-1)
    lists[:, :4096] = torch.arange(rows * 4096, device=device).view(rows, 4096)
    states.zero_()
    counts = states.new_tensor([0, 1, 64, 128, 129, 2048, 2203, 4096]).repeat(rows // 8)
    states[:, 0] = counts
    control = states.clone()
    storage = torch.full((rows * heads + 16, 512), -123, dtype=torch.bfloat16, device=device)
    out = storage[:-16].view(rows, heads, 512)
    ref = torch.empty_like(out)

    def attend(epoch: int, dst: torch.Tensor, counters: torch.Tensor, optimized: bool) -> None:
        dst.fill_(torch.nan)
        runner.run(
            *inp.args(dst, cap),
            lists=lists,
            states=counters,
            attend_only=True,
            attend_epoch=epoch,
            attend_q_early=epoch == 0,
            pdl=True,
            max_clusters=64,
            split_kv=None if optimized else splits,
            split_combine=None if optimized else False,
        )
        assert runner.switches["split_combine"] == (optimized and splits == 2)
        assert runner.switches["split_combine_tmem"] == (optimized and splits == 2)
        assert runner.switches["prefetch_splits"] == (8 if optimized and splits == 8 else 0)

    for epoch in range(3):
        attend(epoch, ref, control, False)
        attend(epoch, out, states, True)
        assert (storage[-16:] == -123).all()
        assert torch.equal(states[:, 0], counts) and torch.equal(control[:, 0], counts)
        assert not out[counts == 0].any()
        if splits == 8:
            assert torch.equal(out, ref)
        active = counts > 0
        assert active.any()
        similarity = torch.nn.functional.cosine_similarity(
            out[active].float().flatten(1), ref[active].float().flatten(1)
        )
        assert (similarity >= 0.99999).all()
        counts = counts.roll(1)
        states[:, 0] = counts
        control[:, 0] = counts


@pytest.mark.parametrize("rows,clusters,stream", [(64, 2, False), (65, 2, False), (73, 17, True)])
def test_floodgate_persistent_counts(
    blackwell: torch.device, rows: int, clusters: int, stream: bool
) -> None:
    """Vary a cluster's row lengths across waves and refresh them on each layer."""
    runner = VarlenSparseMlaDecodeRunner
    device = blackwell
    cap, heads = 4096, 128
    inp = _make_decode_inputs(1, 1, cap, heads, 64, device=device)
    if runner.cta_pairs() < clusters:
        pytest.skip("Not enough resident CTA pairs")
    table = inp.idx_bt.expand(rows, -1)
    lists, states = runner.scratch(rows, cap, device)
    lists.copy_(torch.arange(cap, device=device))
    states.zero_()
    counts = states.new_tensor([0, 1, 64, 128, 129, 2048, 2203, 4096])
    q = inp.q.new_zeros((rows, heads, 576))
    out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    # Zero Q makes the exact answer a prefix mean. Distinct values in adjacent
    # tiles expose stale tile counts and incorrect masks.
    values = (torch.arange(cap, device=device) // 128 % 4 + 1).float()
    kv = values[:, None].expand(-1, 576).to(q.dtype).contiguous()
    sums = torch.nn.functional.pad(values.cumsum(0), (1, 0))
    lens = states.new_full((rows,), cap)
    for epoch in range(2):
        kept = counts.roll(epoch).repeat(math.ceil(rows / len(counts)))[:rows]
        states[:, 0] = kept
        out.fill_(torch.nan)
        runner.run(
            q,
            kv,
            table,
            inp.iq,
            inp.iw,
            None,
            inp.idx_kv,
            table,
            lens,
            out,
            inp.scale,
            cap,
            lists=lists,
            states=states,
            attend_only=True,
            pdl=True,
            attend_epoch=epoch,
            max_clusters=clusters,
            stream_k=stream,
            sk_kept=stream,
        )
        assert runner.switches["cache_counts"] == (not stream and rows <= 32 * clusters)
        assert runner.switches["sk_kept"] == stream
        assert torch.equal(states[:, 0], kept)
        kept = kept.long()
        expected = sums[kept] / kept.clamp_min(1)
        torch.testing.assert_close(
            out.float(), expected[:, None, None].expand_as(out), rtol=0.006, atol=0
        )


def test_floodgate_48h_mtp_unpaired(
    blackwell: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both runners must keep independent lists for 48-head MTP queries."""

    monkeypatch.setenv(fg.PAIR_ROWS_ENV, "1")
    inp = _make_decode_inputs(1, 4, 4096, 48, 32, device=blackwell)
    out = inp.q.new_empty((4, 48, 512), dtype=torch.bfloat16)
    args = inp.args(out, 8192)
    lists, states = FloodgateScanRunner.run(*args, rows_per_request=4, scan_rows=4, sample_z=0.5)
    counts = states[:, 0]
    assert ((counts > 0) & (counts <= 4096)).all()
    VarlenSparseMlaDecodeRunner.run(
        *args,
        lists=lists,
        states=states,
        rows_per_request=4,
        scan_rows=4,
        attend_only=True,
    )
    assert not VarlenSparseMlaDecodeRunner.switches["pair_rows"]
    ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, counts, inp.scale)
    cosine = torch.nn.functional.cosine_similarity(out.float().flatten(1), ref.flatten(1))
    assert (cosine > 0.999).all()


@pytest.mark.parametrize(
    "requests,rpr,ctx,segments,idx_heads",
    [
        (1, 1, 32768, 1, 64),
        (1, 1, 32768, 1, 32),
        (4, 1, 32768, 2, 32),
        (8, 1, 32768, 2, 64),
        (32, 1, 32768, 2, 64),
        (128, 1, 8192, 3, 64),
        (32, 4, 32768, 2, 64),
        (128, 4, 8192, 3, 64),
    ],
    ids=["d1x32k", "g1x32k", "g4x32k", "d8x32k", "d32x32k", "d128x8k", "dm3_32x32k", "dm3_128x8k"],
)
def test_floodgate_short_list(
    blackwell: torch.device,
    requests: int,
    rpr: int,
    ctx: int,
    segments: int,
    idx_heads: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the Q1 short list and Q4 packed, striped list with general serial emission."""

    device = blackwell
    gen = torch.Generator(device=device).manual_seed(127)
    page, cap = 64, 8192
    rows = requests * rpr
    clusters = min(FloodgateScanRunner.cta_pairs(), 76)
    if clusters <= 64:
        pytest.skip("The multi-row cases need slices shorter than 64 steps to cross row boundaries")
    pages, steps = ctx // page, ctx // 256
    total = requests * steps
    bounds = [i * total // clusters for i in range(clusters + 1)]
    if clusters % requests == 0:
        # A request boundary coincides with a cluster boundary, including g4 on 76 clusters.
        segments = 1
    assert (
        max((hi - 1) // steps - lo // steps + 1 for lo, hi in zip(bounds, bounds[1:])) == segments
    )
    assert max(hi - lo for lo, hi in zip(bounds, bounds[1:])) <= 64
    idx_bt = torch.arange(requests * pages, dtype=torch.int32, device=device).view(requests, pages)
    mla_bt = idx_bt.flip(1)
    lengths = idx_bt.new_full((requests, rpr), ctx - 3)
    if rpr == 4:
        # Vary the final partial tile while preserving the step counts above.
        lengths -= torch.arange(requests, dtype=torch.int32, device=device)[:, None]
        lengths += torch.arange(1 - rpr, 1, dtype=torch.int32, device=device)
    lengths = lengths.flatten()
    iq = (
        torch.randint(-1, 2, (rows, idx_heads, 128), generator=gen, device=device)
        .float()
        .to(torch.float8_e4m3fn)
    )
    iw = torch.full((rows, idx_heads), -0.25, dtype=torch.float16, device=device)
    iw[1::2].neg_()
    packed = torch.empty(requests * pages, page * 132, dtype=torch.uint8, device=device)
    keys = torch.randint(
        -2, 3, (requests * pages, page * 128), dtype=torch.int8, generator=gen, device=device
    )
    packed[:, : page * 128] = keys.half().to(torch.float8_e4m3fn).view(torch.uint8)
    packed[:, page * 128 :].view(torch.float32).fill_(1)
    idx_kv = packed.view(-1, page, 1, 132)
    # Scan-only uses the shape of Q and the pool. Neither payload is read.
    q = iq.new_empty(rows, 2 * idx_heads, 576)
    pool = q.new_empty(1, 576)
    out = q.new_empty((rows, 2 * idx_heads, 512), dtype=torch.bfloat16)
    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "1")
    monkeypatch.setattr(FloodgateScanRunner, "kernel_cache", {})
    cache = {}

    def scan(optimized: bool) -> tuple[torch.Tensor, torch.Tensor]:
        lists, states = FloodgateScanRunner.scratch(rows, cap, device)
        lists.fill_(-1)
        FloodgateScanRunner.run(
            q,
            pool,
            mla_bt,
            iq,
            iw,
            None,
            idx_kv,
            idx_bt,
            lengths,
            out,
            1.0,
            cap,
            lists=lists,
            states=states,
            sample_z=0.5,
            rows_per_request=rpr,
            scan_rows=rpr,
            scan_plan_cache=cache,
            max_clusters=clusters,
            scan_groups=None if optimized else 3,
            short_list_steps=(64 if requests > 32 else None) if optimized else 0,
            mla_block_scale=2,
            mla_block_offset=1,
        )
        config = next(reversed(FloodgateScanRunner.kernel_cache))
        assert config.scan_groups == (2 if rows == 1 and optimized else 3)
        if rpr == 1 and requests <= 32:
            assert config.retire == "early_publish"
            capacity = 8 if requests <= 4 else 64
            assert config.short_list_steps == (capacity if optimized else 0)
        if rows == 1:
            assert (config.scan_ring_stages, config.scan_acc_stages) == (6, 8)
        if rpr == 4:
            assert config.scan_acc_stages == 2 and config.pipeline_q4 == optimized
            assert config.logical_q4 and config.stagger_q4
            assert config.striped_q4 == optimized
            assert config.locality_gates == (optimized and ctx == 32768)
        counts = states[:, 0]
        assert ((counts > 0) & (counts <= cap)).all()
        assert not states[:, 1].any()
        assert (states[::2, 4] & 0x8000).all()
        samples = (lengths // 128) * 16 + (lengths % 128 - 64).clamp(0, 16)
        assert torch.equal(states[:, 32:].sum(1), samples)
        assert torch.equal(states[:, 3], states[:, 4] | 65536)
        valid = torch.arange(cap, device=device)[None, :] < counts[:, None]
        assert (lists[~valid] == -1).all()
        # Atomic reservations race across CTAs. Stable grouping removes only that
        # permutation and preserves the exact emission order within each CTA.
        block = (lists // page - 1) // 2
        key = (pages - 1 - block % pages) * page + lists % page
        step = block // pages * steps + key // 256
        cluster = ((step + 1) * clusters - 1) // total
        owner = (2 * cluster + key // 128 % 2).masked_fill(~valid, 2 * clusters)
        return states, lists.gather(1, owner.argsort(dim=1, stable=True))

    # Exercise the general emission path at the same shape and keep the
    # production runner free of environment switches for individual stages.
    config_cls = scan_fp8._ScanConfig

    def serial_config(**kwargs) -> scan_fp8._ScanConfig:
        kwargs.update(pipeline_q4=False, striped_q4=False, locality_gates=False)
        return config_cls(**kwargs)

    with monkeypatch.context() as control:
        control.setattr(scan_fp8, "_ScanConfig", serial_config)
        general_state, general_ids = scan(False)
    optimized_state, optimized_ids = scan(True)
    assert torch.equal(optimized_state, general_state)
    assert torch.equal(optimized_ids, general_ids)


@pytest.mark.parametrize("ctx", [512, 16384])
def test_floodgate_short_list_clipping(
    blackwell: torch.device, ctx: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overflow a two-step or 64-step reservation without writing beyond capacity."""

    monkeypatch.setenv("TRTLLM_FLOODGATE_LOCAL_SCORES", "1")
    inp = _make_decode_inputs(1, 1, ctx, 128, 64, device=blackwell)
    inp.iw.zero_()
    out = inp.q.new_empty((1, 128, 512), dtype=torch.bfloat16)
    cap = 128
    storage = inp.idx_bt.new_full((1, ctx), -1)
    _, states = FloodgateScanRunner.scratch(1, cap, storage.device)
    FloodgateScanRunner.run(
        *inp.args(out, cap),
        lists=storage[:, :cap],
        score_short_rows=ctx == 512,
        short_list_steps=64,
        states=states,
        max_clusters=1,
        sample_z=0.5,
    )
    assert states[0, 0] == ctx
    assert states[0, 2] == (16 if ctx == 512 else 512)
    assert (storage[:, cap:] == -1).all()
    first = storage[0, 0] - 7
    assert first == 0 or first == 128
    assert torch.equal(storage[0, :cap], first + (torch.arange(cap, device=storage.device) ^ 7))


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm, supported", [(90, False), (100, True), (103, True), (120, False)])
def test_floodgate_dispatch(sm: int, supported: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm import _utils
    from tensorrt_llm._torch import cute_dsl_utils

    monkeypatch.setenv(fg.FLOODGATE_ENV, "1")
    monkeypatch.setattr(_utils, "get_sm_version", lambda: sm)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    indexer = SimpleNamespace(
        use_fp4=False,
        compress_ratio=1,
        head_dim=128,
        n_heads=32,
        top_k=SimpleNamespace(needs_gvr_prior=False),
    )
    weights = torch.empty(1, dtype=torch.bfloat16, device="cpu")
    mla = SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=2,
        pp_mapping=object(),
        mqa=SimpleNamespace(
            indexer=indexer, has_fp8_kv_cache=True, get_local_layer_idx=lambda _: 0
        ),
        kv_cache_dtype="fp8",
        num_heads_tp_cp=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        k_b_proj_trans=weights,
        v_b_proj=weights,
    )
    shared = SimpleNamespace(**vars(mla))
    shared.mqa = SimpleNamespace(
        indexer=None, has_fp8_kv_cache=True, get_local_layer_idx=lambda _: 1
    )
    shared.layer_idx = 1
    fg.register_layer(mla)
    fg.register_layer(shared)
    md = SimpleNamespace(
        num_generations=2,
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=64, get_primary_pool_page_index_params=lambda layer: (2, layer)
        ),
    )
    operands = [weights]
    assert fg.applies(mla, md, 8, operands) is supported
    assert not fg.applies(shared, md, 8)
    if not supported:
        return
    step = fg._step_state(md)
    step.selection = object()
    assert fg.applies(shared, md, 8)
    for flag in (
        "in_mtp_draft_loop",
        "is_spec_dec_tree",
        "is_spec_dec_dynamic_tree",
        "has_mixed_precision_high_rows",
    ):
        with monkeypatch.context() as context:
            context.setattr(md, flag, True, raising=False)
            assert not fg.applies(shared, md, 8)
            assert not fg.applies(mla, md, 8, operands)
        step.selection = object()
    for layer in (mla, shared):
        with monkeypatch.context() as context:
            context.setattr(layer, "layer_idx", layer.num_hidden_layers)
            assert not fg.applies(layer, md, 8, operands)
            assert not fg._step_applies(layer, md, 8)
    with monkeypatch.context() as context:
        context.setattr(
            md.kv_cache_manager, "get_primary_pool_page_index_params", lambda layer: (2, 1 - layer)
        )
        assert not fg.applies(mla, md, 8, operands)
    shared.v_b_proj = None
    assert not fg.applies(mla, md, 8, operands)
    assert step.selection is None
    shared.v_b_proj = weights
    step.selection = object()
    indexer.use_fp4 = True
    assert not fg.applies(mla, md, 8, operands)
    assert step.selection is None and not fg.applies(shared, md, 8)
    indexer.use_fp4 = False
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", False)
    assert not fg.applies(mla, md, 8, operands)


@pytest.fixture
def host_inputs(monkeypatch: pytest.MonkeyPatch) -> _DecodeInputs:
    """Minimal aligned runner inputs. No CUDA context or kernel launch is required."""
    for runner in (FloodgateScanRunner, VarlenSparseMlaDecodeRunner):
        monkeypatch.setattr(runner, "cta_pairs", lambda device: 4)
        monkeypatch.setattr(runner, "kernel_cache", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    q = torch.empty(2, 64, 576, device="cpu", dtype=torch.float8_e4m3fn)
    return _DecodeInputs(
        q,
        q.new_empty(128, 576),
        q.new_zeros((2, 2), dtype=torch.int32),
        q.new_empty(2, 32, 128),
        q.new_empty((2, 32), dtype=torch.float16),
        q.new_empty((2, 64, 1, 132), dtype=torch.uint8),
        q.new_tensor([127, 128], dtype=torch.int32),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("runner", [FloodgateScanRunner, VarlenSparseMlaDecodeRunner])
def test_floodgate_residency(runner: type, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import runner as common

    monkeypatch.setattr(runner, "_max_clusters", {})
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(device=device, cuda_stream=0)
    )
    hardware = Mock()
    hardware.return_value.get_max_active_clusters.side_effect = [76, 32]
    monkeypatch.setattr(common.cutlass.utils, "HardwareInfo", hardware)
    assert runner.cta_pairs(torch.device("cuda:0")) == 76
    assert runner.cta_pairs(torch.device("cuda:1")) == 32
    assert runner.cta_pairs(torch.device("cuda:0")) == 76
    assert hardware.call_count == 2


@pytest.mark.cpu_only
def test_floodgate_host_validation(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = host_inputs
    args = inp.args(inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16), 128)
    for clusters in (0, 5):
        with pytest.raises(ValueError, match="max_clusters"):
            FloodgateScanRunner.run(*args, max_clusters=clusters)
        with pytest.raises(ValueError, match="max_clusters"):
            VarlenSparseMlaDecodeRunner.run(*args, attend_only=True, max_clusters=clusters)
    for invalid in (
        dict(sample_stride=3),
        dict(sample_z=-0.5),
        dict(sample_z=0.3),
        dict(scan_rows=3),
        dict(pair_rows=True),
        dict(rows_per_request=0),
    ):
        with pytest.raises(ValueError):
            FloodgateScanRunner.run(*args, **invalid)
    for env in (fg.PAIR_ROWS_ENV, "TRTLLM_FLOODGATE_LOCAL_SCORES"):
        with monkeypatch.context() as context:
            context.setenv(env, "invalid")
            with pytest.raises(ValueError, match=env):
                paired = FloodgateScanRunner.default_pair_rows(64, 2, 2, 8, 2)
                FloodgateScanRunner.run(*args, pair_rows=paired, rows_per_request=2)
    lists, states = FloodgateScanRunner.scratch(2, 128, inp.q.device)
    for invalid in (
        dict(split_kv=0),
        dict(split_kv=33),
        dict(sc_helper_group=0),
        dict(sc_helper_group=33),
        dict(pair_rows=True),
    ):
        with pytest.raises(ValueError):
            VarlenSparseMlaDecodeRunner.run(
                *args, attend_only=True, lists=lists, states=states, **invalid
            )
    with pytest.raises(ValueError, match="128"):
        rescale_fp8_tokens(inp.iq.new_empty(2, 32, 256), inp.iw, bound="amax")


@pytest.mark.cpu_only
def test_floodgate_plan_failure(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = host_inputs
    args = inp.args(inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16), 128)
    lists, states = FloodgateScanRunner.scratch(2, 128, inp.q.device)
    cache = {}

    def run(**kwargs) -> None:
        FloodgateScanRunner.run(
            *args,
            lists=lists,
            states=states,
            rows_per_request=2,
            scan_plan_cache=cache,
            request_lens=inp.kv_lens[1:],
            **kwargs,
        )

    with pytest.raises(ValueError, match="clear_states"):
        run(clear_states=states)
    assert not cache
    build = Mock(side_effect=RuntimeError("compile"))
    monkeypatch.setattr(scan_fp8.cute, "compile", build)
    with pytest.raises(RuntimeError, match="compile"):
        run()
    assert not cache
    build.side_effect = None
    build.return_value = Mock(side_effect=RuntimeError("launch"))
    with pytest.raises(RuntimeError, match="launch"):
        run()
    assert not cache
    planner = Mock(return_value=states.new_empty(4, PLAN_WORDS))
    monkeypatch.setattr(scan_fp8, "scan_plan", planner)
    build.return_value.side_effect = None
    FloodgateScanRunner.run(
        *args, lists=lists, states=states, rows_per_request=2, scan_plan_cache=cache
    )
    planner.assert_called_once()
    assert list(cache.values()) == [planner.return_value]


@pytest.mark.cpu_only
def test_floodgate_workspace_alignment(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = host_inputs
    runner = VarlenSparseMlaDecodeRunner
    lists, states = runner.scratch(2, 256, inp.q.device)
    launch = Mock()
    monkeypatch.setattr(scan_fp8.cute, "compile", Mock(return_value=launch))
    monkeypatch.setenv(fg.PAIR_ROWS_ENV, "1")
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    # Direct calls agree on private lists even when the DSA policy requests pairs.
    FloodgateScanRunner.run(*inp.args(out, 256), lists=lists, states=states, rows_per_request=2)
    assert not next(iter(FloodgateScanRunner.kernel_cache)).pair_rows
    workspace = inp.q.new_empty(2**22 + 16, dtype=torch.uint8)[16:]
    runner.run(
        *inp.args(out, 256),
        lists=lists,
        states=states,
        split_kv=2,
        attend_only=True,
        rows_per_request=2,
        scan_rows=2,
        workspace=workspace,
    )
    assert not runner.switches["pair_rows"] and runner.switches["split_combine_tmem"]
    assert launch.call_args.args[5].data_ptr() % 32 == 0
    bad_out = out.new_empty(out.numel() + 8)[8:].view_as(out)
    with pytest.raises(ValueError, match="32-byte"):
        runner.run(*inp.args(bad_out, 256), lists=lists, states=states, attend_only=True)


@pytest.mark.parametrize("paired", [False, True])
def test_floodgate_ungated_nan(blackwell: torch.device, paired: bool) -> None:
    """NaN scores cannot punch holes into a causal list without a sample gate."""
    inp = _make_decode_inputs(1, 2, 2112, 64, 32, device=blackwell)
    inp.kv_lens.copy_(inp.kv_lens.new_tensor([2048, 2049]))
    inp.idx_kv.flatten(1)[:, 64 * 128 :].view(torch.float32).fill_(torch.nan)
    lists, states = FloodgateScanRunner.scratch(2, 4096, blackwell)
    lists.fill_(-1)
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    FloodgateScanRunner.run(
        *inp.args(out, 4096),
        lists=lists,
        states=states,
        pair_rows=paired,
        rows_per_request=2,
        sample_z=0.5,
    )
    expected = inp.kv_lens[1::2] if paired else inp.kv_lens
    stride = 2 if paired else 1
    assert torch.equal(states[::stride, 0], expected)
    _checked_lists(lists, states[:, 0], paired)


def test_floodgate_large_sample_rank(blackwell: torch.device) -> None:
    """The product of top-k and the sample count equals 2**31."""
    length, page, topk = 1 << 20, 64, 8192
    table = torch.arange(length // page, device=blackwell, dtype=torch.int32)[None, :]
    q = table.new_empty((1, 128, 576), dtype=torch.float8_e4m3fn)
    iq = q.new_zeros((1, 32, 128))
    iq.view(torch.uint8)[0, 0, 0] = 0x38
    iw = q.new_zeros((1, 32), dtype=torch.float16)
    iw[0, 0] = 1
    pages = table.new_full((length // page, page, 1, 132), 0x38, dtype=torch.uint8)
    scales = pages.flatten(1)[:, page * 128 :].view(torch.float32)
    scales.fill_(1)
    scales[0, 32] = 2
    _, states = FloodgateScanRunner.run(
        q,
        q.new_empty((1, 576)),
        table,
        iq,
        iw,
        None,
        pages,
        table,
        table.new_tensor([length]),
        q.new_empty((1, 128, 512), dtype=torch.bfloat16),
        1.0,
        topk,
        sample_stride=4,
        topk=topk,
    )
    assert states[0, 4] == 0x3C00  # Rank 2048 selects 1.0 instead of the lone maximum.
    assert states[0, 0] == length


def test_floodgate_extreme_logit(blackwell: torch.device) -> None:
    """Padding must not outrank a valid dot product below -1e6."""
    inp = _make_decode_inputs(1, 1, 128, 128, 64, device=blackwell)
    inp.q.view(torch.uint8).fill_(0x68)  # E4M3 64
    inp.kv_pool.view(torch.uint8).fill_(0xE8)  # E4M3 -64
    lists, states = FloodgateScanRunner.scratch(1, 128, blackwell)
    lists.zero_()
    states.zero_()
    states[0, 0] = 1
    out = inp.q.new_empty((1, 128, 512), dtype=torch.bfloat16)
    VarlenSparseMlaDecodeRunner.run(
        *inp.args(out, 128), lists=lists, states=states, attend_only=True, split_kv=1
    )
    # A large score times the log2 scale rounds before subtraction. The FP8
    # probability and FP32 sum can then differ by one BF16 step at the output.
    torch.testing.assert_close(out, torch.full_like(out, -64), rtol=0, atol=0.5)
    # A binary log2 scale makes the subtraction exact, isolating the mask.
    inp.scale = math.log(2) / 16
    VarlenSparseMlaDecodeRunner.run(
        *inp.args(out, 128), lists=lists, states=states, attend_only=True, split_kv=1
    )
    assert (out == -64).all()
