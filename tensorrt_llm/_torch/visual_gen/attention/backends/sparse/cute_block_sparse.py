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

"""Shared CuTe DSL block-sparse attention executor for VisualGen algorithms.

Consumes dense block-table ``BlockSparseForwardInputs`` so VisualGen algorithms
(VSA, MiniMax-H3 VSA, etc.) share one route carrier across both PrimTS and
CuTe DSL kernels without runtime format conversions.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from tensorrt_llm._torch.attention.backends.sparse.params import BlockSparseForwardInputs

_CUTE_BLOCK_SIZE = 64


def execute_cute_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_sparse_inputs: BlockSparseForwardInputs,
    *,
    kernel_fn: Optional[Callable[..., tuple[torch.Tensor, torch.Tensor]]] = None,
) -> torch.Tensor:
    """Run CuTe DSL block-sparse attention from dense-table ``BlockSparseForwardInputs``.

    Args:
        q, k, v: VisualGen NHD tensors ``[B, S, H, D]`` with ``S % 64 == 0`` and
            matching MHA shapes, devices, and dtypes.
        block_sparse_inputs: Shared 64x64 exact dense block-table routes without
            proxy summaries or ``kv_valid_bits``. When routes carry per-row
            variable ``block_counts``, query tiles must come in even-sized pairs
            that share a route count per pair ``(2*i, 2*i+1)``.
        kernel_fn: Optional override for ``block_sparse_attn_from_indices_cute``.

    Returns:
        Attention output in NHD layout ``[B, S, H, D]``.
    """
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or k.shape != v.shape
        or (q.shape[0], q.shape[2], q.shape[3]) != (k.shape[0], k.shape[2], k.shape[3])
    ):
        raise ValueError(
            "CuTe DSL block-sparse attention requires 4D [B, S, H, D] Q/K/V tensors "
            "with matching batch, head, and head_dim dimensions."
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError(
            "CuTe DSL block-sparse attention requires Q/K/V on the same device, "
            f"got {q.device}, {k.device}, {v.device}."
        )
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "CuTe DSL block-sparse attention requires matching Q/K/V dtypes, "
            f"got {q.dtype}, {k.dtype}, {v.dtype}."
        )
    if (
        block_sparse_inputs.q_block_size != _CUTE_BLOCK_SIZE
        or block_sparse_inputs.kv_block_size != _CUTE_BLOCK_SIZE
    ):
        raise ValueError(
            f"CuTe DSL block-sparse attention requires {_CUTE_BLOCK_SIZE}x{_CUTE_BLOCK_SIZE} "
            f"blocks, got {block_sparse_inputs.q_block_size}x{block_sparse_inputs.kv_block_size}."
        )
    if block_sparse_inputs.sparse_format != "table":
        raise ValueError(
            "CuTe DSL block-sparse attention requires dense block-table routes "
            f"(sparse_format='table'), got {block_sparse_inputs.sparse_format!r}."
        )
    if block_sparse_inputs.use_proxy_routes:
        raise ValueError("CuTe DSL block-sparse attention does not support proxy summary routes.")
    if block_sparse_inputs.kv_valid_bits is not None:
        raise ValueError(
            "CuTe DSL block-sparse attention uses variable_block_sizes rather than kv_valid_bits."
        )
    if (
        q.shape[1] == 0
        or k.shape[1] == 0
        or q.shape[1] % _CUTE_BLOCK_SIZE != 0
        or k.shape[1] % _CUTE_BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"CuTe DSL block-sparse attention requires positive sequence lengths divisible by "
            f"{_CUTE_BLOCK_SIZE}, got q={q.shape[1]} and k={k.shape[1]}."
        )

    if kernel_fn is None:
        from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.video_sparse_attention import (
            block_sparse_attn_from_indices_cute,
            is_cute_supported,
        )

        if not is_cute_supported(q):
            raise ValueError(
                "CuTe DSL block-sparse attention requires FP16/BF16 tensors "
                "with head_dim=128 on Blackwell."
            )
        fn = block_sparse_attn_from_indices_cute
    else:
        fn = kernel_fn

    num_q_blocks = q.shape[1] // _CUTE_BLOCK_SIZE
    num_kv_blocks = k.shape[1] // _CUTE_BLOCK_SIZE
    expected_prefix = (q.shape[0], q.shape[2], num_q_blocks)
    block_table = block_sparse_inputs.block_table
    assert block_table is not None
    if block_table.ndim != 4 or tuple(block_table.shape[:3]) != expected_prefix:
        raise ValueError(
            "Block-sparse route dimensions must match [B, H, Q_blocks, K]: "
            f"got {tuple(block_table.shape)}, expected {(*expected_prefix, 'K')}."
        )
    if block_table.device != q.device:
        raise ValueError(
            f"block_table must be on the same device as Q ({q.device}), got {block_table.device}."
        )
    if block_table.dtype != torch.int32:
        raise ValueError(f"block_table must have dtype int32, got {block_table.dtype}.")
    table_width = int(block_table.shape[-1])
    if table_width <= 0 or table_width > num_kv_blocks:
        raise ValueError(f"block_table width must be in [1, {num_kv_blocks}], got {table_width}.")
    if (
        block_sparse_inputs.max_blocks_per_row is not None
        and block_sparse_inputs.max_blocks_per_row != table_width
    ):
        raise ValueError(
            "max_blocks_per_row must match block_table width: "
            f"got {block_sparse_inputs.max_blocks_per_row} vs {table_width}."
        )
    q2k_idx = block_table.contiguous()

    block_counts = block_sparse_inputs.block_counts
    if block_counts is None:
        q2k_num = torch.full(expected_prefix, table_width, dtype=torch.int32, device=q.device)
    else:
        if num_q_blocks % 2 != 0:
            raise ValueError(
                "CuTe DSL block-sparse attention shares route counts across query tile pairs "
                "(2*i, 2*i+1) and requires an even number of query tiles for variable-count "
                f"routes; got {num_q_blocks}."
            )
        if tuple(block_counts.shape) != expected_prefix:
            raise ValueError(
                "block_counts must have shape [B, H, Q_blocks]: "
                f"got {tuple(block_counts.shape)}, expected {expected_prefix}."
            )
        if block_counts.device != q.device:
            raise ValueError(
                f"block_counts must be on the same device as Q ({q.device}), "
                f"got {block_counts.device}."
            )
        if block_counts.dtype != torch.int32:
            raise ValueError(f"block_counts must have dtype int32, got {block_counts.dtype}.")
        q2k_num = block_counts.contiguous()

    if block_sparse_inputs.variable_block_sizes is not None:
        variable_block_sizes = block_sparse_inputs.variable_block_sizes
        if variable_block_sizes.device != q.device:
            raise ValueError(
                "variable_block_sizes must be on the same device as Q "
                f"({q.device}), got {variable_block_sizes.device}."
            )
        if variable_block_sizes.dtype != torch.int32:
            raise ValueError(
                f"variable_block_sizes must have dtype int32, got {variable_block_sizes.dtype}."
            )
        if variable_block_sizes.shape != (num_kv_blocks,):
            raise ValueError(
                "variable_block_sizes must have shape [KV_blocks]: "
                f"got {tuple(variable_block_sizes.shape)}, expected {(num_kv_blocks,)}."
            )
        variable_block_sizes = variable_block_sizes.contiguous()
    else:
        variable_block_sizes = torch.full(
            (num_kv_blocks,), _CUTE_BLOCK_SIZE, dtype=torch.int32, device=q.device
        )

    output_hnd, _ = fn(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        q2k_idx=q2k_idx,
        q2k_num=q2k_num,
        variable_block_sizes=variable_block_sizes,
    )
    return output_hnd.transpose(1, 2)


__all__ = ["execute_cute_block_sparse_attention"]
