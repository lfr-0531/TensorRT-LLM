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

import math
import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional, Protocol, runtime_checkable

import torch

from ..cpp_schema import cpp_field

if TYPE_CHECKING:
    from ..interface import AttentionForwardArgs, AttentionMetadata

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
        metadata: Optional["AttentionMetadata"] = None,
    ) -> Optional["SparseAttnPrediction"]:
        """Predict parameter-driven sparse attention routing or thresholds.

        Algorithms whose per-call prediction depends only on ``SparseParams``,
        ``forward_args``, and batch phase counts in ``metadata`` (such as
        scheduled threshold algorithms) override this method so
        ``TrtllmAttention.sparse_attn_predict`` handles them without
        algorithm-specific branches in shared dispatch code.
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
        if self.q_block_size <= 0 or self.kv_block_size <= 0:
            raise ValueError("q_block_size and kv_block_size must be positive")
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


def validate_nonnegative_finite_threshold(value: float, name: str) -> float:
    """Validate and normalize a skip-softmax threshold scale factor to finite nonnegative float32."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative float, got {value!r}")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative float, got {value!r}")
    try:
        fp32_value = struct.unpack("<f", struct.pack("<f", resolved))[0]
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float32 range, got {value!r}") from exc
    if not math.isfinite(fp32_value):
        raise ValueError(f"{name} exceeds finite float32 range, got {value!r}")
    if resolved > 0.0 and fp32_value == 0.0:
        raise ValueError(f"{name} underflows to float32 zero, got {value!r}")
    return fp32_value


@dataclass(frozen=True, slots=True)
class SparseKVPrediction:
    """Output of ``sparse_kv_predict`` for KV-cache eviction or sparsification."""

    indices: Optional[torch.Tensor] = None
    offsets: Optional[torch.Tensor] = None


@dataclass(frozen=True, slots=True)
class SparseAttnPrediction:
    """Output of ``sparse_attn_predict`` for one attention call.

    Carries whichever sparse attention representation the algorithm produced:
    token/page indices (``indices`` with optional page-boundary ``offsets`` or
    backend-specific ``secondary_indices``), block-sparse routes, or
    kernel-internal dynamic thresholds (e.g. SkipSoftmax). Returning ``None``
    from ``sparse_attn_predict`` indicates dense attention compute for this
    hook (independent of ``sparse_kv_predict``, which may still evict KV).
    """

    indices: Optional[torch.Tensor] = None
    offsets: Optional[torch.Tensor] = None
    secondary_indices: Optional[torch.Tensor] = None
    indices_block_size: Optional[int] = None
    kv_lens: Optional[torch.Tensor] = None
    aux_kv_cache_pool_ptr: Optional[int] = None
    max_num_ctas_per_seq_kv: Optional[int] = None
    block_sparse_inputs: Optional[BlockSparseForwardInputs] = None
    threshold_scale_factor_prefill: float = 0.0
    threshold_scale_factor_decode: float = 0.0


@dataclass(frozen=True, kw_only=True, slots=True)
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

    def has_skip_softmax(
        self,
        *,
        has_context: bool = True,
        has_generation: bool = True,
    ) -> bool:
        """Whether a positive skip-softmax threshold is active for the queried phases."""
        return (has_context and self.threshold_scale_factor_prefill > 0.0) or (
            has_generation and self.threshold_scale_factor_decode > 0.0
        )

    def is_sparse(
        self,
        *,
        has_context: bool = True,
        has_generation: bool = True,
    ) -> bool:
        """Whether any sparse attention mode is active for the queried phases."""
        return (
            self.has_sparse_kv()
            or self.has_sparse_attn_indices()
            or self.has_block_sparse_inputs()
            or self.has_skip_softmax(has_context=has_context, has_generation=has_generation)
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
    "validate_nonnegative_finite_threshold",
]
