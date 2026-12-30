# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 mixed-modality VSA routing for TRTLLM and CuTe DSL sparse attention.

The FastH3 inference contract uses 64-token (4, 4, 4) video tiles, dense
text/audio segments, and a learned additive compression gate.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseBackendForwardArgs,
)
from tensorrt_llm._torch.visual_gen.attention.backends.sparse.cute_block_sparse import (
    execute_cute_block_sparse_attention,
)


@dataclass
class H3VSAMetadata:
    source: torch.Tensor
    inverse: torch.Tensor
    sizes: torch.Tensor
    sizes_i32: torch.Tensor
    valid_bits: torch.Tensor
    prefix_tiles: int
    sparsity: float
    topk: int
    prefix_range: torch.Tensor
    all_tiles_range: torch.Tensor
    bsr_row_starts: torch.Tensor
    even_pair_query_tiles: torch.Tensor
    even_pair_restore: torch.Tensor
    even_pair_counts: torch.Tensor


_context = ContextVar("h3_vsa", default=None)


@contextmanager
def set_h3_vsa_context(metadata):
    token = _context.set(metadata)
    try:
        yield
    finally:
        _context.reset(token)


def get_h3_vsa_context():
    metadata = _context.get()
    if metadata is None:
        raise RuntimeError("MiniMax-H3 VSA requires packed-sequence metadata.")
    return metadata


def build_h3_vsa_metadata(segments, sparsity, device):
    if not 0 <= sparsity < 1:
        raise ValueError("VSA sparsity must be in [0, 1).")
    tiles = []
    cursor = 0
    prefix_tiles = 0
    for segment in segments:
        if isinstance(segment, int):
            for start in range(0, segment, 64):
                tiles.append(torch.arange(cursor + start, cursor + min(start + 64, segment)))
                prefix_tiles += 1
            cursor += segment
        else:
            t, h, w = segment
            grid = torch.arange(cursor, cursor + t * h * w).reshape(t, h, w)
            for ti in range(0, t, 4):
                for hi in range(0, h, 4):
                    for wi in range(0, w, 4):
                        tiles.append(grid[ti : ti + 4, hi : hi + 4, wi : wi + 4].flatten())
            cursor += t * h * w
    source = torch.full((len(tiles), 64), -1, dtype=torch.long)
    sizes = torch.tensor([tile.numel() for tile in tiles])
    for index, tile in enumerate(tiles):
        source[index, : tile.numel()] = tile
    source = source.flatten()
    valid = source >= 0
    inverse = torch.empty(cursor, dtype=torch.long)
    inverse[source[valid]] = torch.arange(source.numel())[valid]
    words = (valid.reshape(-1, 32).long() * (1 << torch.arange(32))).sum(-1)
    ntiles = len(tiles)
    body_tiles = ntiles - prefix_tiles
    topk = max(1, math.ceil((1 - sparsity) * body_tiles)) if body_tiles > 0 else 0
    prefix_paired = prefix_tiles + (prefix_tiles % 2)
    body_paired = body_tiles + (body_tiles % 2)
    query_tiles = list(range(prefix_tiles))
    if prefix_tiles % 2:
        query_tiles.append(prefix_tiles - 1)
    query_tiles.extend(range(prefix_tiles, ntiles))
    if body_tiles % 2:
        query_tiles.append(ntiles - 1)
    restore = torch.arange(ntiles, dtype=torch.long)
    restore[prefix_tiles:] += prefix_tiles % 2
    row_counts = [ntiles] * prefix_paired + [prefix_tiles + topk] * body_paired
    body_row_len = prefix_tiles + topk
    prefix_starts = torch.arange(prefix_tiles, dtype=torch.int32) * ntiles
    body_starts = (
        prefix_tiles * ntiles + torch.arange(body_tiles + 1, dtype=torch.int32) * body_row_len
    )
    bsr_row_starts = torch.cat((prefix_starts, body_starts), dim=0)
    sizes_dev = sizes.to(device)
    return H3VSAMetadata(
        source=source.to(device),
        inverse=inverse.to(device),
        sizes=sizes_dev,
        sizes_i32=sizes_dev.to(torch.int32).contiguous(),
        valid_bits=words.to(device=device, dtype=torch.uint32),
        prefix_tiles=prefix_tiles,
        sparsity=sparsity,
        topk=topk,
        prefix_range=torch.arange(prefix_tiles, dtype=torch.int32, device=device),
        all_tiles_range=torch.arange(ntiles, dtype=torch.int32, device=device),
        bsr_row_starts=bsr_row_starts.to(device),
        even_pair_query_tiles=torch.tensor(query_tiles, dtype=torch.long, device=device),
        even_pair_restore=restore.to(device),
        even_pair_counts=torch.tensor(row_counts, dtype=torch.int32, device=device),
    )


def h3_vsa_attention(q, k, v, gate, metadata, attention, *, backend="TRTLLM"):
    """Execute trained H3 selection, sparse fine attention and coarse merge."""
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or gate.shape != q.shape:
        raise ValueError("H3 VSA requires matching BSHD Q/K/V and compression gate.")
    if q.shape[1] != metadata.inverse.numel():
        raise ValueError("H3 VSA metadata does not match the packed sequence.")
    if backend not in ("TRTLLM", "CUTEDSL"):
        raise ValueError(f"Unsupported H3 VSA backend: {backend}")
    batch, _, heads, dim = q.shape
    ntiles = metadata.sizes.numel()
    device = q.device
    valid = (metadata.source >= 0).view(1, -1, 1, 1)

    def tile_pool(x):
        tiled = x.index_select(1, metadata.source.clamp_min(0)).masked_fill(~valid, 0)
        pooled = tiled.view(batch, ntiles, 64, heads, dim).sum(2, dtype=torch.float32)
        pooled = pooled / metadata.sizes.view(1, -1, 1, 1)
        return tiled, pooled.transpose(1, 2)

    qt, qp = tile_pool(q)
    kt, kp = tile_pool(k)
    vt, vp = tile_pool(v)
    scores = torch.matmul(qp, kp.transpose(-2, -1)) * dim**-0.5
    coarse = torch.matmul(scores.softmax(-1), vp).transpose(1, 2).to(q.dtype)
    prefix = metadata.prefix_tiles
    body_tiles = ntiles - prefix
    topk = metadata.topk
    selected_body = (
        scores[:, :, prefix:, prefix:]
        .topk(topk, dim=-1, sorted=(backend == "CUTEDSL"))
        .indices.to(torch.int32)
        + prefix
    )

    if backend == "CUTEDSL":
        # The CuTe kernel shares a route count across each pair of query tiles. Build
        # paired rows directly so dense and sparse groups each have an even tile count.
        prefix_paired = prefix + (prefix % 2)
        body_paired = body_tiles + (body_tiles % 2)
        paired_table = torch.zeros(
            (batch, heads, prefix_paired + body_paired, ntiles), dtype=torch.int32, device=device
        )
        if prefix_paired > 0:
            paired_table[:, :, :prefix_paired, :] = metadata.all_tiles_range
        if prefix > 0:
            paired_table[:, :, prefix_paired:, :prefix] = metadata.prefix_range
        paired_body = (
            selected_body
            if body_tiles % 2 == 0
            else torch.cat((selected_body, selected_body[:, :, -1:, :]), dim=2)
        )
        paired_table[:, :, prefix_paired:, prefix : prefix + topk] = paired_body
        paired_counts = metadata.even_pair_counts.view(1, 1, -1).expand(batch, heads, -1)
        paired_routes = BlockSparseForwardInputs(
            q_block_size=64,
            kv_block_size=64,
            max_blocks_per_row=ntiles,
            block_table=paired_table,
            block_counts=paired_counts,
            variable_block_sizes=metadata.sizes_i32,
        )
        queries = (
            qt.view(batch, ntiles, 64, heads, dim)
            .index_select(1, metadata.even_pair_query_tiles)
            .flatten(1, 2)
        )
        fine = execute_cute_block_sparse_attention(queries, kt, vt, paired_routes)
        fine = (
            fine.reshape(batch, -1, 64, heads, dim)
            .index_select(1, metadata.even_pair_restore)
            .flatten(1, 2)
        )
    else:
        body_row_len = prefix + topk
        per_head = prefix * ntiles + body_tiles * body_row_len
        head_offsets = (
            torch.arange(batch * heads, dtype=torch.int32, device=device).view(batch, heads, 1)
            * per_head
        )
        block_indptr = (head_offsets + metadata.bsr_row_starts.view(1, 1, -1)).contiguous()
        prefix_rows = (
            metadata.all_tiles_range.view(1, 1, 1, ntiles)
            .expand(batch, heads, prefix, ntiles)
            .reshape(batch, heads, -1)
        )
        prefix_cols = metadata.prefix_range.view(1, 1, 1, prefix).expand(
            batch, heads, body_tiles, prefix
        )
        body_rows = torch.cat((prefix_cols, selected_body.sort(dim=-1).values), dim=-1).reshape(
            batch, heads, -1
        )
        block_indices = torch.cat((prefix_rows, body_rows), dim=-1).reshape(-1).contiguous()
        routes = BlockSparseForwardInputs(
            q_block_size=64,
            kv_block_size=64,
            max_blocks_per_row=ntiles,
            block_indptr=block_indptr,
            block_indices=block_indices,
            kv_valid_bits=metadata.valid_bits[None].expand(batch, -1).contiguous(),
            variable_block_sizes=metadata.sizes_i32,
        )
        fine = attention(
            qt.flatten(2),
            kt.flatten(2),
            vt.flatten(2),
            sparse_backend_args=SparseBackendForwardArgs(block_sparse_inputs=routes),
        ).view(batch, ntiles * 64, heads, dim)
    fine = fine.index_select(1, metadata.inverse)
    coarse = coarse.index_select(1, metadata.inverse // 64)
    return torch.addcmul(fine, coarse, gate)
