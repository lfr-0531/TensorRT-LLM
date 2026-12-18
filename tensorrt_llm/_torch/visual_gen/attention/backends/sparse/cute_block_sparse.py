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

Consumes the algorithm-neutral ``BlockSparseForwardInputs`` contract (BSR or
dense block table) so VisualGen algorithms (VSA, MiniMax-H3 VSA, etc.) share
one route contract across both PrimTS and CuTe DSL kernels.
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
    """Run CuTe DSL block-sparse attention from shared ``BlockSparseForwardInputs``.

    Args:
        q, k, v: VisualGen NHD tensors ``[B, S, H, D]`` with ``S % 64 == 0`` and
            matching MHA shapes and dtypes.
        block_sparse_inputs: Shared 64x64 exact block-sparse routes (table or BSR
            format, without proxy summaries). When routes carry per-row variable
            counts, query tiles must come in even-sized pairs that share a route
            count per pair ``(2*i, 2*i+1)``.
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
    if block_sparse_inputs.use_proxy_routes:
        raise ValueError("CuTe DSL block-sparse attention does not support proxy summary routes.")
    if q.shape[1] % _CUTE_BLOCK_SIZE != 0 or k.shape[1] % _CUTE_BLOCK_SIZE != 0:
        raise ValueError(
            f"CuTe DSL block-sparse attention requires sequence lengths divisible by "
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

    q2k_idx, q2k_num = block_sparse_inputs.to_dense_table()
    num_q_blocks = q.shape[1] // _CUTE_BLOCK_SIZE
    num_kv_blocks = k.shape[1] // _CUTE_BLOCK_SIZE
    if q2k_idx.shape[:3] != (q.shape[0], q.shape[2], num_q_blocks):
        raise ValueError(
            "Block-sparse route dimensions must match [B, H, Q_blocks]: "
            f"got {tuple(q2k_idx.shape[:3])}, expected {(q.shape[0], q.shape[2], num_q_blocks)}."
        )
    has_variable_counts = (
        block_sparse_inputs.block_counts is not None or block_sparse_inputs.sparse_format == "bsr"
    )
    if has_variable_counts and num_q_blocks % 2 != 0:
        raise ValueError(
            "CuTe DSL block-sparse attention shares route counts across query tile pairs "
            "(2*i, 2*i+1) and requires an even number of query tiles for variable-count routes; "
            f"got {num_q_blocks}."
        )

    if block_sparse_inputs.variable_block_sizes is not None:
        variable_block_sizes = block_sparse_inputs.variable_block_sizes.to(
            device=q.device, dtype=torch.int32
        )
        if variable_block_sizes.shape != (num_kv_blocks,):
            raise ValueError(
                "variable_block_sizes must have shape [KV_blocks]: "
                f"got {tuple(variable_block_sizes.shape)}, expected {(num_kv_blocks,)}."
            )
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
