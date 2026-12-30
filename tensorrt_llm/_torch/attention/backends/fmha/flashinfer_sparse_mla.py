# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlashInfer SM120 sparse-MLA FMHA library."""

from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.flashinfer_utils import get_sparse_mla_op
from tensorrt_llm._utils import is_sm_120f
from tensorrt_llm.logger import logger

from .interface import Fmha, FmhaPhase

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


_SUPPORTED_ALGORITHMS = frozenset({"deepseek_v4", "dsa"})


def is_flashinfer_sparse_mla_enabled(algorithm: Optional[str]) -> bool:
    """Whether FlashInfer sparse MLA is available for this model."""
    if algorithm not in _SUPPORTED_ALGORITHMS or not is_sm_120f():
        return False

    try:
        get_sparse_mla_op()
    except (AttributeError, ImportError) as error:
        logger.warning(
            "FlashInfer sparse MLA on SM120/SM121 requires private symbol "
            "flashinfer.mla._sparse_mla_sm120._sparse_mla_sm120_paged_attention "
            "from the pinned flashinfer-python==0.6.16 build; backend disabled: "
            f"{error}"
        )
        return False
    return True


class FlashInferSparseMlaFmha(Fmha):
    """SM120/SM121 sparse MLA for DSA and DeepSeek-V4."""

    supports_sparse_attn_indices = True

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        # Imported here, not at module level: loading the backends package
        # imports this module, and importing the backends must not load the
        # module-layer rotary_embedding.
        from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding

        self.rotary_emb: RotaryEmbedding = RotaryEmbedding(
            attn.rope_params,
            head_dim=attn.qk_rope_head_dim,
            is_neox=False,
        )

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if not attn.is_mla_enable or getattr(attn, "kv_cache_dtype", None) != "fp8_ds_mla":
            return False
        return is_flashinfer_sparse_mla_enabled(getattr(attn.sparse_params, "algorithm", None))

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        del k, v, phase
        if getattr(metadata, "max_draft_tokens", 0) > 0 or getattr(
            metadata, "use_spec_decoding", False
        ):
            return False
        if forward_args.attention_input_type not in (
            AttentionInputType.context_only,
            AttentionInputType.generation_only,
        ):
            return False
        if (
            forward_args.attention_mask != PredefinedAttentionMask.CAUSAL
            or forward_args.attention_mask_data is not None
            or forward_args.relative_attention_bias is not None
        ):
            return False
        if q.shape[0] == 0:
            return True
        if q.dtype != torch.bfloat16:
            return False
        sparse_runtime = forward_args.sparse_runtime_params
        indices = sparse_runtime.sparse_attn_indices
        if (
            indices is None
            or indices.numel() == 0
            or indices.dtype != torch.int32
            or indices.device != q.device
            or not indices.is_contiguous()
            or indices.ndim != 2
            or indices.shape[0] < q.shape[0]
            or indices.shape[1] <= 0
        ):
            return False
        block_size = sparse_runtime.sparse_attn_indices_block_size
        extra_indices = sparse_runtime.sparse_attn_offsets
        has_extra = extra_indices is not None and extra_indices.numel() > 0
        algorithm = getattr(self.attn.sparse_params, "algorithm", None)
        if algorithm == "deepseek_v4":
            if (
                forward_args.enable_dsv4_epilogue_fusion
                or sparse_runtime.max_num_ctas_per_seq_kv is not None
            ):
                return False
            compress_ratio = getattr(self.attn, "compress_ratio", 1)
            if compress_ratio > 1:
                return (
                    block_size == 0
                    and has_extra
                    and extra_indices.dtype == torch.int32
                    and extra_indices.device == q.device
                    and extra_indices.is_contiguous()
                    and extra_indices.ndim == 2
                    and extra_indices.shape[0] >= q.shape[0]
                    and extra_indices.shape[1] > 0
                )
            return not has_extra and block_size in (0, 1)
        if algorithm == "dsa":
            return (
                not has_extra
                and block_size in (0, 1)
                and forward_args.attention_sinks is None
                and sparse_runtime.sparse_attn_kv_lens is None
                and sparse_runtime.aux_kv_cache_pool_ptr is None
                and sparse_runtime.max_num_ctas_per_seq_kv is None
            )
        return False

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        algorithm = self.attn.sparse_params.algorithm
        if algorithm == "deepseek_v4":
            from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.flashinfer import (
                run_flashinfer_sparse_mla,
            )

            run_flashinfer_sparse_mla(self.attn, q, metadata, forward_args, self.rotary_emb)
            return
        if algorithm == "dsa":
            from tensorrt_llm._torch.attention.backends.sparse.dsa_flashinfer import (
                run_flashinfer_sparse_mla,
            )

            run_flashinfer_sparse_mla(self.attn, q, metadata, forward_args, self.rotary_emb)
            return
        raise RuntimeError(f"Unsupported FlashInfer sparse-MLA algorithm: {algorithm!r}.")


__all__ = [
    "FlashInferSparseMlaFmha",
]
