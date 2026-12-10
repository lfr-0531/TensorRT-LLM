# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused decode kernel's scan plan, computed by one small launch for every selecting layer of a
step (they share the rows' lengths): each CTA pair's slice of all scan rows' pair steps, as
``FloodgateFusedDecodeFP8._scan_range_all`` plans it in the kernel."""

import torch
import triton
import triton.language as tl

# Words per CTA pair: row0, off0, p0, p1, the scan lengths of rows row0 .. row0 + 31, then each
# CTA's index-K block ids of its first item's pages (PLAN_BLOCKS each; see
# FloodgateFusedDecodeFP8._item_blocks).
PLAN_LENS = 4
PLAN_BLOCKS = 64
PLAN_BLOCK_IDS = PLAN_LENS + 32
PLAN_WORDS = PLAN_BLOCK_IDS + 2 * PLAN_BLOCKS
_PLAN_WORDS = tl.constexpr(PLAN_WORDS)
_PLAN_BLOCK_IDS = tl.constexpr(PLAN_BLOCK_IDS)
_PLAN_BLOCKS = tl.constexpr(PLAN_BLOCKS)
# Keys per index tile (a pair step scores two).
_SCAN_TILE = tl.constexpr(128)


@triton.jit
def _scan_plan_kernel(
    lens_ptr,
    plan_ptr,
    bt_ptr,
    bt_stride,
    batch,
    clusters,
    scan_qn: tl.constexpr,
    rows_per_scan_request: tl.constexpr,
    page: tl.constexpr,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    valid = s < batch
    # A scan row scans the keys of its last (longest) query row.
    lens = tl.load(lens_ptr + s * scan_qn + scan_qn - 1, mask=valid, other=0)
    n = (((lens + _SCAN_TILE - 1) // _SCAN_TILE + 1) // 2).to(tl.int32)
    n = tl.where(valid, n, 0)
    incl = tl.cumsum(n, axis=0)
    total = tl.sum(n, axis=0)
    p0 = (c * total) // clusters
    p1 = ((c + 1) * total) // clusters
    start = incl - n
    hit = valid & (n > 0) & (start <= p0) & (p0 < incl)
    row0 = tl.min(tl.where(hit, s, batch), axis=0)
    off0 = tl.sum(tl.where(s == row0, p0 - start, 0), axis=0)
    base = plan_ptr + c * _PLAN_WORDS
    tl.store(base + 0, row0)
    tl.store(base + 1, off0)
    tl.store(base + 2, p0)
    tl.store(base + 3, p1)
    j = tl.arange(0, 32)
    x = tl.minimum(row0 + j, batch - 1)
    tl.store(base + 4 + j, tl.load(lens_ptr + x * scan_qn + scan_qn - 1))
    # The first item (row row0 from step off0): entry i of CTA k is page
    # (2 (off0 + i // ppt) + k) ppt + i % ppt of the row, clamped to its pages.
    r = tl.minimum(row0, batch - 1)
    length = tl.load(lens_ptr + r * scan_qn + scan_qn - 1)
    n_pages = (length + page - 1) // page
    ppt: tl.constexpr = 128 // page
    i = tl.arange(0, _PLAN_BLOCKS)
    req = r // rows_per_scan_request
    for k in tl.static_range(2):
        pg = (2 * (off0 + i // ppt) + k) * ppt + i % ppt
        pg = tl.maximum(tl.minimum(pg, n_pages - 1), 0)
        blk = tl.load(bt_ptr + req * bt_stride + pg)
        tl.store(base + _PLAN_BLOCK_IDS + k * _PLAN_BLOCKS + i, blk)


def scan_plan(
    ctx_lens: torch.Tensor,
    scan_qn: int,
    clusters: int,
    idx_block_table: torch.Tensor,
    rows_per_request: int,
    page: int,
) -> torch.Tensor:
    """``[clusters, PLAN_WORDS]`` int32: CTA pair ``c``'s first scan row and step in it, its slice
    ``[p0, p1)`` of all scan rows' pair steps, the scan lengths of its first 32 rows (the last
    row's past the rows), and its CTAs' index-K block ids of their first item's pages, for query
    rows' key counts ``ctx_lens`` (int32, ``scan_qn`` consecutive rows per scan row) and the
    requests' indexer block table (``page`` keys per block). One launch, no host
    synchronization."""
    batch = ctx_lens.shape[0] // scan_qn
    plan = torch.empty(clusters, PLAN_WORDS, dtype=torch.int32, device=ctx_lens.device)
    block = max(32, triton.next_power_of_2(batch))
    _scan_plan_kernel[(clusters,)](
        ctx_lens, plan, idx_block_table, idx_block_table.stride(0), batch, clusters,
        scan_qn=scan_qn, rows_per_scan_request=rows_per_request // scan_qn, page=page,
        BLOCK=block,
    )  # fmt: skip
    return plan
