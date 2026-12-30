# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.visual_gen.models.minimax_h3.vsa import (
    build_h3_vsa_metadata,
    h3_vsa_attention,
)


@pytest.mark.cpu_only
def test_h3_vsa_geometry():
    metadata = build_h3_vsa_metadata((7, 5, (5, 5, 7)), 0.9, "cpu")
    valid = metadata.source >= 0
    assert metadata.sizes.sum() == 187
    assert metadata.prefix_tiles == 2
    torch.testing.assert_close(metadata.source[metadata.inverse], torch.arange(187))
    assert torch.unique(metadata.source[valid]).numel() == 187
    # Partial text/audio tiles must not be pooled together.
    assert metadata.sizes[:2].tolist() == [7, 5]


@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("segments", [(7, 5, (5, 5, 7)), (7, (4, 4, 12))])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h3_vsa_backends_masked_reference(sparsity, batch, segments):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("PrimTS block-sparse test requires Blackwell")
    torch.manual_seed(42)
    metadata = build_h3_vsa_metadata(segments, sparsity, "cuda")
    seq_len = metadata.inverse.numel()
    q, k, v = [
        torch.randn(batch, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    gate = torch.randn_like(q) * 0.1
    backend = TrtllmAttention(
        num_heads=2,
        num_kv_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        attention_metadata_state={},
    )
    reference = []

    def run(qt, kt, vt, sparse_backend_args):
        seq = qt.shape[1]
        tensors = [x.view(batch, seq, 2, 128) for x in (qt, kt, vt)]
        actual = backend.forward(
            *tensors, batch_size=batch, seq_len=seq, sparse_backend_args=sparse_backend_args
        )
        routes = sparse_backend_args.block_sparse_inputs
        blocks = torch.zeros(batch, 2, seq // 64, seq // 64, dtype=torch.bool, device="cuda")
        for b in range(batch):
            for head in range(2):
                for row in range(seq // 64):
                    start, end = routes.block_indptr[b, head, row : row + 2].tolist()
                    blocks[b, head, row, routes.block_indices[start:end].long()] = True
        prefix = metadata.prefix_tiles
        assert blocks[:, :, :prefix].all()
        assert blocks[..., :prefix].all()
        mask = blocks.repeat_interleave(64, -2).repeat_interleave(64, -1)
        mask &= (metadata.source >= 0)[None, None, None, :]
        expected = torch.nn.functional.scaled_dot_product_attention(
            *[x.transpose(1, 2) for x in tensors],
            attn_mask=mask,
        ).transpose(1, 2)
        actual = actual.view_as(expected)
        valid = metadata.source >= 0
        torch.testing.assert_close(actual[:, valid], expected[:, valid], atol=0.02, rtol=0.02)
        pooled = [
            x.view(batch, -1, 64, 2, 128).sum(2, dtype=torch.float32)
            / metadata.sizes[None, :, None, None]
            for x in tensors
        ]
        qp, kp, vp = [x.transpose(1, 2) for x in pooled]
        coarse = (qp @ kp.transpose(-2, -1) / 128**0.5).softmax(-1) @ vp
        coarse = coarse.transpose(1, 2).to(q.dtype)[:, metadata.inverse // 64]
        reference.append(expected[:, metadata.inverse] + coarse * gate)
        return actual.flatten(2)

    output = h3_vsa_attention(q, k, v, gate, metadata, run)
    torch.testing.assert_close(output, reference[0], atol=0.02, rtol=0.02)
    cute_output = h3_vsa_attention(q, k, v, gate, metadata, None, backend="CUTEDSL")
    torch.testing.assert_close(cute_output, reference[0], atol=0.02, rtol=0.02)


@pytest.mark.parametrize("backend_name", ["TRTLLM", "CUTEDSL"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h3_vsa_replays_inside_cuda_graph(backend_name: str):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("MiniMax-H3 VSA graph test requires Blackwell")
    from unittest.mock import patch

    import tensorrt_llm._torch.visual_gen.models.minimax_h3.vsa as h3_vsa_mod

    torch.manual_seed(7)
    # High sparsity on 3 body tiles gives topk == 1 so any route flip changes the exact
    # selected KV tile ID rather than merely permuting order.
    metadata = build_h3_vsa_metadata((7, (4, 4, 12)), 0.9, "cuda")
    assert metadata.topk == 1
    seq_len = metadata.inverse.numel()
    # Assign orthogonal per-tile key signatures so steering q flips the selected video tile
    # deterministically while keeping k, v, and gate fixed across replays.
    k = torch.randn(1, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.05
    v = torch.randn(1, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16)
    ntiles = int(metadata.sizes.numel())
    tile_a = metadata.prefix_tiles
    tile_b = ntiles - 1
    assert tile_a != tile_b
    for tile_idx in range(ntiles):
        slots = metadata.source[tile_idx * 64 : tile_idx * 64 + int(metadata.sizes[tile_idx])]
        k[0, slots, :, tile_idx] = 4.0
    q = torch.zeros_like(k)
    q[..., tile_a] = 4.0
    gate = torch.full_like(q, 0.25)

    trtllm_backend = (
        TrtllmAttention(
            num_heads=2,
            num_kv_heads=2,
            head_dim=128,
            dtype=torch.bfloat16,
            attention_metadata_state={},
        )
        if backend_name == "TRTLLM"
        else None
    )
    captured_route_bufs: list[torch.Tensor] = []

    def _extract_body_route_ids(routes) -> torch.Tensor:
        prefix = metadata.prefix_tiles
        body_tiles = ntiles - prefix
        if backend_name == "CUTEDSL":
            prefix_paired = prefix + (prefix % 2)
            return routes.block_table[:, :, prefix_paired : prefix_paired + body_tiles, prefix]
        # TRTLLM BSR stores prefix rows (len ntiles) then body rows (len prefix + topk).
        body_row_len = prefix + metadata.topk
        per_head = prefix * ntiles + body_tiles * body_row_len
        per_head_indices = routes.block_indices.view(1, 2, per_head)
        body_flat = per_head_indices[:, :, prefix * ntiles :].view(1, 2, body_tiles, body_row_len)
        return body_flat[:, :, :, prefix]

    def run(*, record_routes: bool = False):
        if backend_name == "TRTLLM":

            def attn(qt, kt, vt, sparse_backend_args):
                if record_routes:
                    captured_route_bufs.append(
                        _extract_body_route_ids(sparse_backend_args.block_sparse_inputs)
                    )
                seq = qt.shape[1]
                return trtllm_backend.forward(
                    qt.view(1, seq, 2, 128),
                    kt.view(1, seq, 2, 128),
                    vt.view(1, seq, 2, 128),
                    batch_size=1,
                    seq_len=seq,
                    sparse_backend_args=sparse_backend_args,
                ).flatten(2)

            return h3_vsa_attention(q, k, v, gate, metadata, attn, backend="TRTLLM")

        orig_exec = h3_vsa_mod.execute_cute_block_sparse_attention

        def _wrapped_cute(qt, kt, vt, routes, **kwargs):
            if record_routes:
                captured_route_bufs.append(_extract_body_route_ids(routes))
            return orig_exec(qt, kt, vt, routes, **kwargs)

        with patch.object(h3_vsa_mod, "execute_cute_block_sparse_attention", _wrapped_cute):
            return h3_vsa_attention(q, k, v, gate, metadata, None, backend="CUTEDSL")

    eager = run()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        run()
    torch.cuda.current_stream().wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(record_routes=True)
    assert len(captured_route_bufs) == 1
    captured_body_routes = captured_route_bufs[0]

    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(captured_body_routes == tile_a)
    torch.testing.assert_close(captured, eager, atol=1e-2, rtol=1e-2)

    # Steer q to tile_b while holding k, v, and gate fixed so the captured graph itself
    # must overwrite the live route buffer from tile_a to tile_b on replay.
    q.zero_()
    q[..., tile_b] = 4.0
    eager_updated = run()
    assert not torch.equal(eager_updated, eager)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(captured_body_routes == tile_b)
    torch.testing.assert_close(captured, eager_updated, atol=1e-2, rtol=1e-2)
