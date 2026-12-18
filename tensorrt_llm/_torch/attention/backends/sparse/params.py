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
"""Shared sparse attention parameter types."""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional, Protocol, runtime_checkable

import torch

from ..cpp_schema import cpp_field

if TYPE_CHECKING:
    from ..interface import AttentionForwardArgs

_INDEXER_MQA_LOGITS_DEFAULT_ELEM_BUDGET = 1 << 31
_INDEXER_MQA_LOGITS_BYTES_PER_ELEMENT = 4


def get_indexer_mqa_logits_elem_budget() -> int:
    """Return the per-call Indexer MQA-logits cap used by the runtime."""
    return int(
        os.environ.get(
            "TLLM_INDEXER_MQA_LOGITS_ELEM_BUDGET", _INDEXER_MQA_LOGITS_DEFAULT_ELEM_BUDGET
        )
    )


def get_indexer_mqa_logits_workspace_bytes(
    max_num_tokens: Optional[int] = None, max_seq_len: Optional[int] = None
) -> int:
    """Return the reachable maximum bytes for one FP32 MQA-logits tile."""
    elem_budget = get_indexer_mqa_logits_elem_budget()
    if max_num_tokens is not None and max_seq_len is not None:
        elem_budget = min(elem_budget, max_num_tokens * max_seq_len)
    return elem_budget * _INDEXER_MQA_LOGITS_BYTES_PER_ELEMENT


@runtime_checkable
class MTPIndexShareMetadata(Protocol):
    """Draft-loop state a sparse backend exposes so MTP can share one selection.

    The three calls are used together for one draft loop, so a backend that
    implements only some of them cannot serve the reuse at all.
    """

    def set_in_mtp_draft_loop(self, active: bool) -> None:
        """Mark whether a draft loop is running."""

    def set_mtp_num_accepted(self, num_accepted: Optional[torch.Tensor]) -> None:
        """Supply the per-request accepted counts used to pick the capture row."""

    def set_skip_topk(self, skip: bool) -> None:
        """Ask the indexer to reuse its captured selection instead of scoring."""


def use_self_sampling_gvr(
    *,
    enable_heuristic_topk: bool,
    use_self_sampling_topk: bool,
    index_topk: int | None,
    compress_ratio: int,
    is_cute_dsl_available: bool,
    sm_version: int,
    is_prefill: bool = False,
) -> bool:
    """Return whether the two-level dispatch picks the self-sampling engine.

    Shared by the indexer (per-layer TopK construction) and the attention
    metadata (prior-state allocation and warmup) so both sides of the
    dispatch agree. Callers default to the decode policy; prefill callers
    opt in explicitly.
    """
    supported = (
        enable_heuristic_topk
        and use_self_sampling_topk
        and is_cute_dsl_available
        and sm_version in (100, 103, 107)
        and index_topk in (512, 1024, 2048)
        and compress_ratio in (1, 4)
    )
    # On SM107 the self-sampling decode is slower than the exact decode Top-K, so only prefill
    # callers get it there.
    return supported and (is_prefill or sm_version != 107)


class SparseParams:
    """Base parameters for a sparse attention backend."""

    algorithm: str

    def predict_sparse_attn(
        self,
        forward_args: "AttentionForwardArgs",
    ) -> Optional["SparseAttnPrediction"]:
        """Predict parameter-driven sparse attention routing or thresholds.

        Algorithms whose per-call prediction depends only on ``SparseParams``
        and ``forward_args`` (such as scheduled threshold algorithms) override
        this method so ``TrtllmAttention.sparse_attn_predict`` handles them
        without algorithm-specific branches in shared dispatch code.
        """
        return None


class SparseMetadataParams:
    """Base parameters for sparse attention metadata."""


@dataclass(kw_only=True, slots=True)
class SparseBackendForwardArgs:
    """Sparse inputs passed from an attention module to its backend."""

    # Shared by algorithms that accept precomputed top-k indices.
    topk_indices: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    # Complete block-sparse routing payload predicted by the module before the
    # core forward; the default backend hook hands it through unchanged.
    block_sparse_inputs: Optional["BlockSparseForwardInputs"] = None


@dataclass(frozen=True, slots=True)
class BlockSparseForwardInputs:
    """Block geometry and live routing payload for one attention call.

    Exactly one routing representation is present:
    - Canonical BSR: ``block_indptr`` and ``block_indices`` (with
      ``max_blocks_per_row``).
    - Packed bitmask: ``exact_block_bits`` (optionally paired with
      ``k_summary`` and ``v_summary`` for proxy routes).
    - Dense block table: ``block_table`` of shape
      ``[B, H, Q_blocks, max_blocks_per_row]`` (optionally with
      ``block_counts`` of shape ``[B, H, Q_blocks]``).

    ``variable_block_sizes`` optionally records the number of valid tokens in
    each KV block (shape ``[KV_blocks]``, int32) for padded 3D/ND block
    layouts. Both summaries are block means over the tokens present, including
    a partial final block.
    """

    q_block_size: int
    kv_block_size: int
    max_blocks_per_row: Optional[int] = None
    block_indptr: Optional[torch.Tensor] = None
    block_indices: Optional[torch.Tensor] = None
    exact_block_bits: Optional[torch.Tensor] = None
    block_table: Optional[torch.Tensor] = None
    block_counts: Optional[torch.Tensor] = None
    k_summary: Optional[torch.Tensor] = None
    v_summary: Optional[torch.Tensor] = None
    kv_valid_bits: Optional[torch.Tensor] = None
    variable_block_sizes: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        has_bsr = self.block_indptr is not None
        if has_bsr != (self.block_indices is not None):
            raise ValueError("block_indptr and block_indices must be provided together")
        has_bitmask = self.exact_block_bits is not None
        has_table = self.block_table is not None
        if self.block_counts is not None and not has_table:
            raise ValueError("block_counts requires block_table")
        if int(has_bsr) + int(has_bitmask) + int(has_table) != 1:
            raise ValueError("exactly one route representation must be provided")
        if has_bsr and self.max_blocks_per_row is None:
            raise ValueError("BSR routes require max_blocks_per_row")
        if (self.k_summary is None) != (self.v_summary is None):
            raise ValueError("k_summary and v_summary must be provided together")

    @property
    def sparse_format(self) -> Literal["bsr", "bitmask", "table"]:
        """Routing representation selected by the live payload."""
        if self.exact_block_bits is not None:
            return "bitmask"
        if self.block_table is not None:
            return "table"
        return "bsr"

    @property
    def use_proxy_routes(self) -> bool:
        """Whether unselected blocks are represented by K/V summaries."""
        return self.k_summary is not None

    @classmethod
    def from_block_mask(
        cls,
        mask: torch.Tensor,
        *,
        q_block_size: int,
        kv_block_size: int,
        kv_valid_bits: Optional[torch.Tensor] = None,
        variable_block_sizes: Optional[torch.Tensor] = None,
    ) -> "BlockSparseForwardInputs":
        """Build canonical BSR block-sparse routes from a 4D boolean block mask.

        Args:
            mask: Boolean or integer tensor of shape ``[B, H, Q_blocks, KV_blocks]``
                where non-zero entries denote attended KV blocks.
        """
        if mask.ndim != 4:
            raise ValueError(f"mask must be 4D [B, H, Q_blocks, KV_blocks], got shape {mask.shape}")
        mask_bool = mask.to(dtype=torch.bool)
        if mask_bool.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "BlockSparseForwardInputs.from_block_mask uses torch.nonzero and cannot run "
                "during CUDA Graph capture"
            )
        batch_size, num_heads, num_q_blocks, num_kv_blocks = map(int, mask_bool.shape)
        if num_q_blocks == 0:
            block_indptr = torch.zeros(
                (batch_size, num_heads, 1), dtype=torch.int32, device=mask_bool.device
            )
            block_indices = torch.empty((0,), dtype=torch.int32, device=mask_bool.device)
        else:
            counts = mask_bool.sum(dim=-1, dtype=torch.int32)
            ends = (
                counts.reshape(-1)
                .cumsum(0, dtype=torch.int32)
                .view(batch_size, num_heads, num_q_blocks)
            )
            starts = ends - counts
            block_indptr = torch.cat((starts, ends[..., -1:]), dim=-1).contiguous()
            block_indices = (
                torch.nonzero(mask_bool, as_tuple=False)[:, -1].to(dtype=torch.int32).contiguous()
            )
        return cls(
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
            max_blocks_per_row=num_kv_blocks,
            block_indptr=block_indptr,
            block_indices=block_indices,
            kv_valid_bits=kv_valid_bits,
            variable_block_sizes=variable_block_sizes,
        )

    def to_dense_table(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(block_table, block_counts)`` for kernels consuming dense block tables.

        The returned ``block_table`` has shape ``[B, H, Q_blocks, max_blocks_per_row]``
        (int32) and ``block_counts`` has shape ``[B, H, Q_blocks]`` (int32).
        """
        if self.block_table is not None:
            table = self.block_table.to(dtype=torch.int32).contiguous()
            if self.block_counts is not None:
                return table, self.block_counts.to(dtype=torch.int32).contiguous()
            counts = torch.full(
                table.shape[:3],
                table.shape[-1],
                dtype=torch.int32,
                device=table.device,
            )
            return table, counts
        if self.block_indptr is not None and self.block_indices is not None:
            assert self.max_blocks_per_row is not None
            starts = self.block_indptr[..., :-1].to(dtype=torch.int32)
            ends = self.block_indptr[..., 1:].to(dtype=torch.int32)
            counts = (ends - starts).to(dtype=torch.int32)
            width = int(self.max_blocks_per_row)
            if width == 0 or self.block_indices.numel() == 0:
                table = torch.zeros((*counts.shape, width), dtype=torch.int32, device=starts.device)
                return table, counts.contiguous()
            col = torch.arange(width, device=starts.device, dtype=torch.int32)
            valid = col < counts.unsqueeze(-1)
            flat_pos = (starts.unsqueeze(-1) + col).clamp(max=self.block_indices.numel() - 1)
            gathered = self.block_indices[flat_pos.to(dtype=torch.int64)].to(dtype=torch.int32)
            table = torch.where(
                valid, gathered, torch.zeros(1, dtype=torch.int32, device=starts.device)
            )
            return table.contiguous(), counts.contiguous()
        raise NotImplementedError(
            f"Cannot convert block-sparse format {self.sparse_format!r} to a dense block table"
        )

    def to_bsr(self, *, sort_indices: bool = True) -> "BlockSparseForwardInputs":
        """Return canonical BSR ``BlockSparseForwardInputs``."""
        if self.sparse_format == "bsr":
            return self
        if self.block_table is not None:
            table = self.block_table.to(dtype=torch.int32)
            if table.ndim != 4:
                raise ValueError(
                    f"block_table must be 4D [B, H, Q_blocks, K], got shape {table.shape}"
                )
            batch_size, num_heads, num_q_blocks, width = map(int, table.shape)
            max_blocks = self.max_blocks_per_row if self.max_blocks_per_row is not None else width
            device = table.device
            if num_q_blocks == 0:
                block_indptr = torch.zeros(
                    (batch_size, num_heads, 1), dtype=torch.int32, device=device
                )
                block_indices = torch.empty((0,), dtype=torch.int32, device=device)
            elif self.block_counts is None:
                if batch_size * num_heads * num_q_blocks * width > torch.iinfo(torch.int32).max:
                    raise OverflowError("BSR route offsets must fit in signed int32")
                row_offsets = torch.arange(num_q_blocks + 1, dtype=torch.int32, device=device)
                head_offsets = torch.arange(
                    batch_size * num_heads, dtype=torch.int32, device=device
                )
                block_indptr = (
                    head_offsets.reshape(batch_size, num_heads, 1) * (num_q_blocks * width)
                    + row_offsets.reshape(1, 1, -1) * width
                ).contiguous()
                ordered = table.sort(dim=-1).values if sort_indices else table
                block_indices = ordered.reshape(-1).contiguous()
            else:
                if table.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "BlockSparseForwardInputs.to_bsr with per-row block_counts uses "
                        "data-dependent indexing and cannot run during CUDA Graph capture"
                    )
                counts = self.block_counts.to(dtype=torch.int32).clamp(min=0, max=width)
                col = torch.arange(width, dtype=torch.int32, device=device)
                valid = col < counts.unsqueeze(-1)
                if sort_indices:
                    sentinel = torch.iinfo(torch.int32).max
                    padded = torch.where(
                        valid, table, torch.full((1,), sentinel, dtype=torch.int32, device=device)
                    )
                    ordered = padded.sort(dim=-1).values
                else:
                    ordered = table
                ends = (
                    counts.reshape(-1)
                    .cumsum(0, dtype=torch.int32)
                    .view(batch_size, num_heads, num_q_blocks)
                )
                starts = ends - counts
                block_indptr = torch.cat((starts, ends[..., -1:]), dim=-1).contiguous()
                block_indices = ordered[valid].contiguous()
            return BlockSparseForwardInputs(
                q_block_size=self.q_block_size,
                kv_block_size=self.kv_block_size,
                max_blocks_per_row=max_blocks,
                block_indptr=block_indptr,
                block_indices=block_indices,
                k_summary=self.k_summary,
                v_summary=self.v_summary,
                kv_valid_bits=self.kv_valid_bits,
                variable_block_sizes=self.variable_block_sizes,
            )
        raise NotImplementedError(
            f"Cannot convert block-sparse format {self.sparse_format!r} to BSR"
        )


@dataclass(frozen=True, slots=True)
class SparseKVPrediction:
    """Output of ``sparse_kv_predict`` for KV-cache eviction or sparsification."""

    indices: Optional[torch.Tensor] = None
    offsets: Optional[torch.Tensor] = None


@dataclass(frozen=True, slots=True)
class SparseAttnPrediction:
    """Output of ``sparse_attn_predict`` for one attention call.

    Carries whichever sparse attention representation the algorithm produced:
    token/page indices, block-sparse routes, or kernel-internal dynamic
    thresholds (e.g. SkipSoftmax). Returning ``None`` from
    ``sparse_attn_predict`` indicates a dense call.
    """

    indices: Optional[torch.Tensor] = None
    offsets: Optional[torch.Tensor] = None
    indices_block_size: Optional[int] = None
    kv_lens: Optional[torch.Tensor] = None
    aux_kv_cache_pool_ptr: Optional[int] = None
    max_num_ctas_per_seq_kv: Optional[int] = None
    block_sparse_inputs: Optional[BlockSparseForwardInputs] = None
    threshold_scale_factor_prefill: Optional[float] = None
    threshold_scale_factor_decode: Optional[float] = None


@dataclass(kw_only=True, slots=True)
class SparseRuntimeParams:
    """Complete per-attention sparse runtime state consumed by FMHA/``AttentionOp``."""

    # Sparse index inputs shared by multiple algorithms.
    sparse_kv_indices: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    sparse_kv_offsets: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    sparse_attn_indices: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    # Per-query offsets, or backend-specific secondary sparse indices
    # (DeepSeek-V4 fp8_ds_mla compressed-pool indices).
    sparse_attn_offsets: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    sparse_attn_indices_block_size: int = 0
    sparse_attn_kv_lens: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    aux_kv_cache_pool_ptr: Optional[int] = None
    # Optional TRTLLM-Gen per-sequence KV split limit.
    max_num_ctas_per_seq_kv: Optional[int] = None

    # SkipSoftmax prefill threshold; kernels divide it by context length.
    threshold_scale_factor_prefill: float = 0.0
    # SkipSoftmax decode threshold; diffusion models leave it at zero.
    threshold_scale_factor_decode: float = 0.0
    block_sparse_inputs: Optional[BlockSparseForwardInputs] = None

    def has_sparse_kv(self) -> bool:
        """Whether KV-cache sparsification indices or offsets are active."""
        return (self.sparse_kv_indices is not None and self.sparse_kv_indices.numel() > 0) or (
            self.sparse_kv_offsets is not None and self.sparse_kv_offsets.numel() > 0
        )

    def has_sparse_attn_indices(self) -> bool:
        """Whether token- or page-level sparse attention indices are active."""
        return (self.sparse_attn_indices is not None and self.sparse_attn_indices.numel() > 0) or (
            self.sparse_attn_offsets is not None and self.sparse_attn_offsets.numel() > 0
        )

    def has_block_sparse_inputs(self) -> bool:
        """Whether block-sparse attention routes are active."""
        return self.block_sparse_inputs is not None

    def has_skip_softmax(self) -> bool:
        """Whether a positive skip-softmax threshold is active."""
        return self.threshold_scale_factor_prefill > 0.0 or self.threshold_scale_factor_decode > 0.0

    def is_sparse(self) -> bool:
        """Whether any sparse attention mode is active for this forward call."""
        return (
            self.has_sparse_kv()
            or self.has_sparse_attn_indices()
            or self.has_block_sparse_inputs()
            or self.has_skip_softmax()
        )


EMPTY_SPARSE_RUNTIME_PARAMS = SparseRuntimeParams()


__all__ = [
    "BlockSparseForwardInputs",
    "EMPTY_SPARSE_RUNTIME_PARAMS",
    "SparseAttnPrediction",
    "SparseBackendForwardArgs",
    "SparseKVPrediction",
    "SparseMetadataParams",
    "SparseParams",
    "SparseRuntimeParams",
]
