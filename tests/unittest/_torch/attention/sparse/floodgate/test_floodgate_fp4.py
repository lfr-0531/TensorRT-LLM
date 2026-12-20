# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Block-scaled Floodgate indexer scan, DSA dispatch, and FP8 sparse MLA consumption."""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import floodgate as fg
from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import (
    FloodgateScanFP4Runner,
    FloodgateScanRunner,
    fp8_shift,
)
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
    VarlenSparseMlaDecodeRunner,
)

_Format = Literal["mxfp4", "nvfp4"]
_MAX_LEN = 163840
_TOPK = 2048
_CAP = 8704
_LENGTHS = (0, 1, 4, 2048, 2049, 2112, 2113, 8500)


def _decode_e2m1(packed: torch.Tensor) -> torch.Tensor:
    data = packed.view(torch.uint8)
    nibbles = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=data.device, dtype=torch.float32)
    magnitude = values[(nibbles & 7).long()]
    return torch.where(nibbles < 8, magnitude, -magnitude)


def _decode_mxfp4(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    scales = torch.exp2(sf.view(torch.uint8).float() - 127)
    return _decode_e2m1(packed) * scales.repeat_interleave(32, dim=-1)


def _decode_nvfp4(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    scales = sf.view(torch.float8_e4m3fn).float()
    return _decode_e2m1(packed) * scales.repeat_interleave(16, dim=-1)


@pytest.mark.cpu_only
def test_fp4_decode_reference() -> None:
    """Check nibble order, sign, scale-vector boundaries and packed int32 scale layout."""
    data = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8)
    pos = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    base = torch.cat((pos, -pos))
    mx = torch.tensor([125, 126, 127, 128], dtype=torch.uint8)
    nv = torch.tensor([0.25, 0.375, 0.5, 1, 2, 4, 8, 448]).to(torch.float8_e4m3fn)
    assert torch.equal(
        _decode_mxfp4(data.repeat(8), mx.view(torch.int32)),
        torch.cat([base.repeat(2) * scale for scale in (0.25, 0.5, 1, 2)]),
    )
    assert torch.equal(
        _decode_nvfp4(data.repeat(8), nv.view(torch.int32)),
        torch.cat([base * scale for scale in nv.float()]),
    )


@dataclass
class _Case:
    sf_format: _Format
    rpr: int
    scan_rows: int
    pair_rows: bool
    requests: torch.Tensor
    lengths: torch.Tensor
    idx_q: torch.Tensor
    idx_q_scale: torch.Tensor
    weights: torch.Tensor
    idx_kv: torch.Tensor
    idx_bt: torch.Tensor
    mla_bt: torch.Tensor
    q: torch.Tensor
    pool: torch.Tensor
    out: torch.Tensor

    def scores(self, req: int) -> torch.Tensor:
        """Decode the exact FP4 bytes addressed by the request's logical page table."""
        decode = _decode_mxfp4 if self.sf_format == "mxfp4" else _decode_nvfp4
        page = self.idx_kv.shape[1]
        n = int(self.requests[req])
        blocks = self.idx_bt[req, : math.ceil(n / page)]
        packed = self.idx_kv[blocks].flatten(1)
        k = decode(
            packed[:, : page * 64].reshape(-1, 64),
            packed[:, page * 64 :].reshape(-1, self.idx_kv.shape[-1] - 64),
        )[:n]
        rows = slice(req * self.rpr, (req + 1) * self.rpr)
        q = decode(self.idx_q[rows], self.idx_q_scale[rows])
        dots = (q @ k.T).relu()
        return (dots * self.weights[rows, :, None].float()).sum(dim=1)

    def scan(
        self,
        buffers: tuple[torch.Tensor, torch.Tensor],
        *,
        local_scores: bool = False,
        cache: dict | None = None,
        prepare: bool = False,
        clear: torch.Tensor | None = None,
    ) -> None:
        lists, states = buffers
        FloodgateScanFP4Runner.run(
            self.q,
            self.pool,
            self.mla_bt,
            self.idx_q,
            self.weights,
            None,
            self.idx_kv,
            self.idx_bt,
            self.lengths,
            self.out,
            1 / math.sqrt(192),
            _CAP,
            idx_q_scale=self.idx_q_scale,
            sf_format=self.sf_format,
            lists=lists,
            states=states,
            sample_z=0.5,
            sample_stride=8,
            topk=_TOPK,
            mla_block_scale=2,
            mla_block_offset=1,
            rows_per_request=self.rpr,
            scan_rows=self.scan_rows,
            pair_rows=self.pair_rows,
            pdl=True,
            scan_plan_cache=cache,
            request_lens=self.requests if prepare else None,
            clear_states=clear,
            states_cleared=clear is not None,
            max_row_len=_MAX_LEN,
            local_scores=local_scores,
        )

    def check(
        self, buffers: tuple[torch.Tensor, torch.Tensor], stored: torch.Tensor, local_scores: bool
    ) -> None:
        lists, states = buffers
        assert states.shape == (self.idx_q.shape[0], 288)
        assert lists.shape == (self.idx_q.shape[0], _CAP)
        assert lists.dtype == states.dtype == torch.int32
        expected = torch.zeros_like(states)
        page = self.idx_kv.shape[1]
        for req, length in enumerate(self.requests.tolist()):
            start = req * self.rpr
            positions = torch.arange(length, dtype=torch.int32, device=states.device)
            sampled = (positions % 128 >= 64) & (positions % 128 < 80)
            pool_ids = (self.mla_bt[req, positions // page] * 2 + 1) * page + positions % page
            scores = self.scores(req).clamp(-65504, 65504).half() if length > _TOPK else None
            masks = []
            for j in range(self.rpr):
                row = start + j
                n = max(length - (self.rpr - 1 - j), 0)
                keep = positions < n
                # All queries in a scan share the steps of their longest causal prefix.
                extent = n + self.scan_rows - 1 - j % self.scan_rows
                if extent <= _TOPK:
                    assert stored[row].isnan().all()
                else:
                    assert scores is not None
                    expected[row, 2] = 8 * math.ceil(extent / 256)
                    publish = keep & sampled if local_scores else keep
                    actual = stored[row, :length]
                    assert actual[keep & ~publish].isnan().all()
                    torch.testing.assert_close(actual[publish], scores[j, publish], rtol=0, atol=0)
                    samples = scores[j, sampled & keep]
                    bits = samples.view(torch.int16).int() & 0xFFFF
                    ordered = torch.where(bits >= 0x8000, bits ^ 0xFFFF, bits | 0x8000)
                    expected[row, 32:] = torch.bincount(ordered >> 8, minlength=256)
                    e = _TOPK * samples.numel() / n
                    rank = math.ceil(e + 0.5 * math.sqrt(e))
                    if n > _TOPK and 0 < rank <= samples.numel():
                        gate = samples.topk(rank).values[-1]
                        expected[row, 4] = gate.view(torch.int16).int() & 0xFFFF
                        expected[row, 3] = 0x10000 | expected[row, 4]
                        keep &= scores[j] >= gate
                masks.append(keep)

            stride = 2 if self.pair_rows else 1
            for j in range(0, self.rpr, stride):
                ids = pool_ids
                keep = masks[j]
                if self.pair_rows:
                    ids = ids | (masks[j].int() << 29) | (masks[j + 1].int() << 30)
                    keep = keep | masks[j + 1]
                want = ids[keep]
                row = start + j
                expected[row, 0] = want.numel()
                got = lists[row : row + stride].flatten()
                torch.testing.assert_close(got[: want.numel()].sort().values, want.sort().values)
                assert (got[want.numel() :] == -1).all()
        torch.testing.assert_close(states, expected)


def _make_case(
    sf_format: _Format,
    idx_heads: int,
    rpr: int,
    scan_rows: int,
    pair_rows: bool,
    page: int,
    dtype: torch.dtype,
    lengths: tuple[int, ...] = _LENGTHS,
) -> _Case:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Blackwell SM100/SM103 required")
    device = torch.device("cuda:0")
    rng = torch.Generator(device=device).manual_seed(216)
    requests = torch.tensor(lengths, dtype=torch.int32, device=device)
    causal = requests[:, None] + torch.arange(1 - rpr, 1, device=device, dtype=torch.int32)
    rows = len(lengths) * rpr
    pages = math.ceil(max(lengths) / page)
    blocks = pages * len(lengths)
    idx = torch.randperm(blocks, generator=rng, dtype=torch.int32, device=device).view(-1, pages)
    padding = (0, _MAX_LEN // page - pages)
    idx_bt = torch.nn.functional.pad(idx, padding, value=-1)
    mla_bt = torch.nn.functional.pad(idx.flip(1), padding, value=-1)
    nsf = 4 if sf_format == "mxfp4" else 8

    def random_bytes(*shape: int) -> torch.Tensor:
        return torch.randint(256, shape, generator=rng, device=device, dtype=torch.uint8)

    def scales(*shape: int) -> torch.Tensor:
        # Small dyadic factors keep intermediate weighted sums exact in FP32.
        if sf_format == "mxfp4":
            return 125 + random_bytes(*shape, nsf) % 3
        return 0x28 + 4 * (random_bytes(*shape, nsf) % 4)

    idx_q = random_bytes(rows, idx_heads, 64)
    idx_q_scale = scales(rows, idx_heads)
    if sf_format == "mxfp4" or dtype == torch.float16:
        idx_q_scale = idx_q_scale.view(torch.int32)
    elif dtype == torch.bfloat16:
        idx_q_scale = idx_q_scale.view(torch.float8_e4m3fn)
    weights = ((random_bytes(rows, idx_heads) % 5).float() - 2) / 8
    weights[::2] = -0.125
    packed = torch.cat((random_bytes(blocks, page * 64), scales(blocks, page).flatten(1)), dim=1)
    if page == 32 and dtype == torch.float32:
        # Selecting one layer in the native V1 pool leaves a gap between physical blocks.
        packed = torch.stack((torch.zeros_like(packed), packed), dim=1)[:, 1]
    q = torch.empty(rows, 64 if pair_rows else 128, 576, dtype=torch.float8_e4m3fn, device=device)
    return _Case(
        sf_format,
        rpr,
        scan_rows,
        pair_rows,
        requests,
        causal.flatten(),
        idx_q,
        idx_q_scale,
        weights.to(dtype),
        packed.view(blocks, page, 1, 64 + nsf),
        idx_bt,
        mla_bt,
        q,
        q.new_empty((1, 576)),
        q.new_empty((rows, q.shape[1], 512), dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("sf_format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("local_scores", [True, False])
@pytest.mark.parametrize(
    "idx_heads,rpr,scan_rows,pair_rows,page,dtype",
    [
        (32, 1, 1, False, 32, torch.float32),
        (32, 1, 1, False, 64, torch.float16),
        (64, 1, 1, False, 32, torch.float32),
        (64, 1, 1, False, 64, torch.bfloat16),
        (32, 4, 1, False, 128, torch.float16),
        (64, 4, 1, False, 32, torch.float32),
        (32, 4, 2, True, 64, torch.float32),
        (64, 4, 2, False, 32, torch.float16),
        (32, 4, 4, True, 32, torch.float32),
        (32, 4, 4, False, 64, torch.bfloat16),
        (64, 4, 4, True, 32, torch.bfloat16),
        (64, 4, 4, True, 64, torch.float32),
        (32, 4, 4, True, 128, torch.float16),
        (64, 4, 4, False, 64, torch.float32),
    ],
)
def test_fp4_scan(
    sf_format: _Format,
    local_scores: bool,
    idx_heads: int,
    rpr: int,
    scan_rows: int,
    pair_rows: bool,
    page: int,
    dtype: torch.dtype,
) -> None:
    case = _make_case(sf_format, idx_heads, rpr, scan_rows, pair_rows, page, dtype)
    runner = FloodgateScanFP4Runner
    rows = case.q.shape[0]
    buffers = runner.scratch(rows, _CAP, case.q.device)
    stored = runner.scores_buffer(rows, _MAX_LEN, case.q.device, 8)
    buffers[0].fill_(43)
    buffers[1].fill_(-1)
    stored.fill_(torch.nan)
    case.scan(buffers, local_scores=local_scores)
    case.check(buffers, stored, local_scores)


@pytest.mark.parametrize("sf_format", ["mxfp4", "nvfp4"])
def test_fp4_long_row(sf_format: _Format) -> None:
    case = _make_case(sf_format, 64, 1, 1, False, 64, torch.float32, (_MAX_LEN,))
    buffers = FloodgateScanFP4Runner.scratch(1, _CAP, case.q.device)
    stored = FloodgateScanFP4Runner.scores_buffer(1, _MAX_LEN, case.q.device, 8)
    stored.fill_(torch.nan)
    case.scan(buffers)
    case.check(buffers, stored, False)


@pytest.mark.parametrize("sf_format", ["mxfp4", "nvfp4"])
def test_fp4_saturate_and_ties(sf_format: _Format) -> None:
    """A large finite dot can still have a small score after weighting."""
    case = _make_case(sf_format, 32, 4, 4, False, 64, torch.float32, (4096,))
    case.idx_q.fill_(0x22)  # Two E2M1 ones.
    packed = case.idx_kv.flatten(1)
    packed[:, : 64 * 64].fill_(0x22)
    # MXFP4 gives 2^127 * 2^-111 and NVFP4 gives 448 * 448 per component.
    case.idx_q_scale.view(torch.uint8).fill_(254 if sf_format == "mxfp4" else 0x7E)
    packed[:, 64 * 64 :].fill_(16 if sf_format == "mxfp4" else 0x7E)
    case.weights.zero_()
    case.weights[:, 0] = case.weights.new_tensor([1.0, -1.0, 0.0, 2.0**-20])
    buffers = FloodgateScanFP4Runner.scratch(4, _CAP, case.q.device)
    stored = FloodgateScanFP4Runner.scores_buffer(4, _MAX_LEN, case.q.device, 8)
    stored.fill_(torch.nan)
    case.scan(buffers)
    case.check(buffers, stored, False)
    assert stored[:3, 0].tolist() == [65504, -65504, 0]
    assert 0 < stored[3, 0] < 65504


@pytest.mark.parametrize("sf_format", ["mxfp4", "nvfp4"])
def test_fp4_graph_replay(sf_format: _Format) -> None:
    """Replay a three-selector stack as requests finish, including an empty scan."""
    from cuda.bindings import runtime as rt

    case = _make_case(sf_format, 64, 4, 4, False, 64, torch.float32, (8500,) * 64)
    runner = FloodgateScanFP4Runner
    rows, device = case.q.shape[0], case.q.device
    buffers = [runner.scratch(rows, _CAP, device) for _ in range(3)]
    for _, states in buffers:
        states.zero_()
    cache = {}

    def step() -> None:
        for layer, active in enumerate(buffers):
            case.scan(active, cache=cache, prepare=layer == 0, clear=buffers[layer - 1][1])

    step()
    assert len(cache) == 1
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        step()
    raw = rt.cudaGraph_t(init_value=graph.raw_cuda_graph())
    try:
        status, _, count = rt.cudaGraphGetNodes(raw)
    except TypeError:
        status, _, count = rt.cudaGraphGetNodes(raw, None, 0)
    assert status == rt.cudaError_t.cudaSuccess
    assert count == len(buffers), "Each K1 must prepare or consume its plan in one launch"
    plan = next(iter(cache.values()))
    stored = runner.scores_buffer(rows, _MAX_LEN, device, 8)
    offsets = torch.arange(-3, 1, dtype=torch.int32, device=device)
    for lengths in [(8500,) * 47 + (4,) * 17, (8500,) * 47 + (1,) * 17, (1,) * 64, _LENGTHS * 8]:
        case.requests.copy_(case.requests.new_tensor(lengths))
        case.lengths.fill_(-1)
        plan.fill_(-1)
        stored.fill_(torch.nan)
        # The address is stable but the first loader item must pick up different pages.
        case.idx_bt.copy_(case.idx_bt.roll(1, 0))
        case.mla_bt.copy_(case.mla_bt.roll(-1, 0))
        graph.replay()
        assert torch.equal(case.lengths, (case.requests[:, None] + offsets).clamp_min(0).flatten())
        assert not buffers[0][1].any() and not buffers[1][1].any()
        case.check(buffers[-1], stored, False)
        final_ids = buffers[-1][0].sort().values
        for lists, _ in buffers[:-1]:
            assert torch.equal(lists.sort().values, final_ids)


@pytest.mark.parametrize("sf_format", ["mxfp4", "nvfp4"])
def test_fp4_scan_and_fp8_mla(sf_format: _Format) -> None:
    """Compare variable-length attention with an independent exact top-2048 baseline."""
    case = _make_case(sf_format, 32, 1, 1, False, 64, torch.float32, (4096,))
    device = case.q.device
    rng = torch.Generator(device=device).manual_seed(42)
    case.q.copy_(torch.randn(case.q.shape, generator=rng, device=device) * 0.5)
    case.pool = (torch.randn(8192, 576, generator=rng, device=device) * 0.5).to(case.q.dtype)
    # Distinct high and low bands leave a small tie at the sampled gate.
    # Of the 2048 high scores, 263 are sampled. The 264th sample admits 16 more keys.
    pos = torch.arange(4096, device=device)
    sampled = (pos % 128 >= 64) & (pos % 128 < 80)
    sample_rank, other_rank = sampled.cumsum(0), (~sampled).cumsum(0)
    high = torch.where(sampled, sample_rank <= 263, other_rank <= 1785)
    tied = torch.where(sampled, sample_rank == 264, (other_rank > 1785) & (other_rank <= 1800))
    values = torch.where(high, 0x44, torch.where(tied, 0x22, 0x11)).byte()
    case.idx_q.fill_(0x22)
    case.weights.fill_(1 / 128)
    unit = 127 if sf_format == "mxfp4" else 0x38
    case.idx_q_scale.view(torch.uint8).fill_(unit)
    pages = case.idx_bt[0, :64]
    packed = case.idx_kv.flatten(1)
    packed[pages, : 64 * 64] = values.reshape(-1, 64).repeat_interleave(64, dim=1)
    packed[:, 64 * 64 :].fill_(unit)

    lists, states = FloodgateScanFP4Runner.scratch(1, _CAP, device)
    case.scan((lists, states))
    scale = 1 / math.sqrt(192)
    VarlenSparseMlaDecodeRunner.run(
        case.q,
        case.pool,
        case.mla_bt,
        case.idx_q,
        case.weights,
        None,
        case.idx_kv,
        case.idx_bt,
        case.lengths,
        case.out,
        scale,
        _CAP,
        lists=lists,
        states=states,
        sample_stride=0,
        topk=_TOPK,
        mla_block_scale=2,
        mla_block_offset=1,
        attend_only=True,
        attend_q_early=True,
        pair_rows=False,
        scan_rows=1,
        pdl=True,
    )
    assert states[0, 0] == _TOPK + 16
    top = case.scores(0)[0].topk(_TOPK).indices
    ids = (case.mla_bt[0, top // 64] * 2 + 1) * 64 + top % 64
    kv = case.pool.float()[ids]
    probs = (case.q[0].float() @ kv.T * scale).softmax(dim=-1)
    exact = probs @ kv[:, :512]
    cos = torch.nn.functional.cosine_similarity(case.out.float().flatten(), exact.flatten(), dim=0)
    assert cos > 0.99


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm,heads,rpr,page", [(100, 32, 1, 32), (103, 64, 4, 64), (103, 32, 4, 128)]
)
def test_fp4_dsa_dispatch(
    monkeypatch: pytest.MonkeyPatch, sm: int, heads: int, rpr: int, page: int
) -> None:
    """Native DSA receives packed query scales as item four of the projected tuple."""
    from tensorrt_llm import _utils
    from tensorrt_llm._torch.modules import multi_stream_utils

    monkeypatch.setattr(_utils, "get_sm_version", lambda: sm, raising=False)
    monkeypatch.setattr(multi_stream_utils, "do_multi_stream", lambda: True)
    monkeypatch.setenv(fg.FLOODGATE_ENV, "1")
    monkeypatch.setenv(fg.SCAN_PLAN_ENV, "1")
    monkeypatch.setenv(fg.SCAN_ROWS_ENV, "4")
    monkeypatch.setenv(fg.PDL_ENV, "1")
    monkeypatch.setenv(fg.PAIR_ROWS_ENV, "1")
    monkeypatch.delenv(fg.INLINE_RESCALE_ENV, raising=False)
    scan = Mock()
    attend = Mock()
    clear = Mock(wraps=FloodgateScanFP4Runner.clear_states)
    unexpected = Mock(side_effect=AssertionError("FP4 must bypass FP8 rescaling and scanning"))
    monkeypatch.setattr(FloodgateScanFP4Runner, "run", scan)
    monkeypatch.setattr(FloodgateScanFP4Runner, "clear_states", clear)
    monkeypatch.setattr(FloodgateScanRunner, "run", unexpected)
    monkeypatch.setattr(fp8_shift, "rescale_fp8_tokens", unexpected)
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "run", attend)

    batch = 64 if rpr == 4 else 1
    rows = batch * rpr
    start = 3
    q = torch.empty((rows, 64, 576), dtype=torch.uint8, device="cpu")
    packed = q.new_empty((rows + start + 1, heads, 64), dtype=torch.int8)
    scales = q.new_empty((packed.shape[0], heads, 1), dtype=torch.int32)
    weights = q.new_empty((packed.shape[0], heads), dtype=torch.float32)
    inputs = (packed, None, None, weights, scales)
    table = q.new_empty((batch + 1, _MAX_LEN // page), dtype=torch.int32)
    kv = q.new_empty((1, page, 1, 68))
    md = SimpleNamespace(
        num_generations=batch,
        num_contexts=1,
        num_ctx_tokens=start,
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=page,
            max_seq_len=_MAX_LEN,
            get_primary_pool_page_index_params=lambda _: (2, 1),
            get_indexer_k_cache_buffers=lambda _: kv,
        ),
        kv_lens_cuda=table.new_full((batch + 1,), 8192),
        indexer_k_cache_block_offsets=table,
        _cached_block_table_gen=table[1:],
        _cached_pool_view=q.new_empty((1, 576)),
        _ensure_pool_view_cached=lambda: None,
    )
    idx = SimpleNamespace(
        use_fp4=True,
        compress_ratio=1,
        head_dim=128,
        n_heads=heads,
        index_topk=_TOPK,
        top_k=SimpleNamespace(needs_gvr_prior=False),
        layer_idx=0,
    )
    mqa = SimpleNamespace(indexer=idx, has_fp8_kv_cache=True, get_local_layer_idx=lambda _: 0)
    owner = object()
    layers = [
        SimpleNamespace(
            mqa=mqa,
            layer_idx=i,
            pp_mapping=owner,
            num_heads_tp=64,
            num_heads_tp_cp=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            aux_stream=object(),
            kv_cache_dtype="fp8",
            softmax_scale=1.0,
        )
        for i in range(3)
    ]
    for layer in layers:
        fg.register_layer(layer)
    for i, layer in enumerate(layers):
        idx.layer_idx = i
        assert fg.applies(layer, md, rows, inputs)
        assert not fg._overlap_rescale(layer, md, rows, inputs)
        result = fg.run(layer, md, inputs, q)
        assert result.shape == (rows, 64 * 512)
        assert scan.call_count == attend.call_count == i + 1
        args, kwargs = scan.call_args
        assert args[3].data_ptr() == packed[start:].data_ptr() and args[3].shape[0] == rows
        assert args[4].data_ptr() == weights[start:].data_ptr() and args[4].shape[0] == rows
        assert args[6] is kv and args[7].data_ptr() == table[1:].data_ptr()
        assert kwargs["idx_q_scale"].data_ptr() == scales[start:].data_ptr()
        assert kwargs["idx_q_scale"].shape == (rows, heads, 1)
        assert kwargs["sf_format"] == "mxfp4" and not kwargs["inline_rescale"]
        assert kwargs["states_cleared"] and kwargs["pdl"]
        assert kwargs["pair_rows"] == (rpr == 4)
        assert kwargs["max_row_len"] == _MAX_LEN
        assert kwargs["scan_plan_cache"] is md._floodgate_step.scan_plan_cache
        assert (kwargs["request_lens"] is not None) == (i == 0)
        assert attend.call_args.kwargs["states"] is kwargs["states"]
        assert attend.call_args.kwargs["lists"] is kwargs["lists"]
    active = [call.kwargs["states"].data_ptr() for call in scan.call_args_list]
    retired = [call.kwargs["clear_states"].data_ptr() for call in scan.call_args_list]
    assert len(set(active)) == 3 and retired == [active[-1], *active[:-1]]
    clear.assert_called_once()
    ring = clear.call_args.args[0]
    assert ring.shape == (3, rows, 288) and not ring.any()
    # A skipped selector breaks the clearing cycle. The next layer must recover all slots.
    ring.fill_(-1)
    idx.layer_idx = 1
    fg.run(layers[1], md, inputs, q)
    assert clear.call_count == 2 and not ring.any()
    unexpected.assert_not_called()
    for field, value in (("compress_ratio", 2), ("head_dim", 64), ("n_heads", 16)):
        with monkeypatch.context() as patch:
            patch.setattr(idx, field, value)
            assert not fg.applies(layers[0], md, rows, inputs)
