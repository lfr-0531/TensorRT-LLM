# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Floodgate threshold-based decode indexer selection for DeepSeek Sparse Attention (DSA).

Replaces exact top-k sorting and index remapping on Blackwell (SM100 / SM103, FP8 KV cache)
with a stateless 1/8 sampled threshold gate fused into the FP8 indexer scan kernel:

1. Kernel 1 (:func:`run_scan_only`, ``blackwell/floodgate/scan_fp8.py``):
   Scores all keys with FP8 MMA (keeping scores in 63-64 KiB CTA-local SMEM when a slice fits,
   with device-side global FP16 scratch fallback), estimates per-row threshold via a 1/8 sampled
   256-bin histogram + low-byte refinement (``z=0.5``), filters ``s(k) >= g``, and emits global
   KV-pool row indices (``topk_indices_global``) plus per-row counts (``kept_counts_view``)
   directly — zero remap kernel and zero persistent algorithm state.
2. Kernel 2 (:func:`run_attend_only`, ``blackwell/sparse_mla/varlen_decode_fp8.py``):
   Temporary variable-length FP8 sparse MLA decode kernel consuming :class:`FloodgateSelection`,
   followed by stock TensorRT-LLM V projection. Designed as a single-call swap boundary so
   Kernel 2 can be retired once production ``trtllm-gen`` supports per-row ``kept_counts``.

Opt-in via ``TRTLLM_FLOODGATE=1`` (default off).
"""

from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

FLOODGATE_ENV = "TRTLLM_FLOODGATE"
STRIDE_ENV = "TRTLLM_FLOODGATE_STRIDE"
Z_ENV = "TRTLLM_FLOODGATE_Z"
SCAN_PLAN_ENV = "TRTLLM_FLOODGATE_SCAN_PLAN"
SCAN_ROWS_ENV = "TRTLLM_FLOODGATE_SCAN_ROWS"
PAIR_ROWS_ENV = "TRTLLM_FLOODGATE_PAIR_ROWS"
PDL_ENV = "TRTLLM_FLOODGATE_PDL"

DEFAULT_STRIDE = 8
DEFAULT_Z = 0.5
WIDE_SCAN_TOKENS_32 = 400_000
WIDE_SCAN_TOKENS_64 = 200_000

_buffers: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
_index_heads: Optional[int] = None


def _step_state(md) -> SimpleNamespace:
    st = getattr(md, "_floodgate_step", None)
    if st is None:
        st = SimpleNamespace(row_lens=None, scan_plan_cache={}, selection=None)
        md._floodgate_step = st
    return st


@dataclasses.dataclass
class FloodgateSelection:
    """Zero-copy selection contract between Kernel 1 (indexer scan) and Kernel 2 (sparse MLA)."""

    topk_indices_global: torch.Tensor
    kept_counts_view: torch.Tensor
    pool_ptr: int
    k_cap: int
    states: torch.Tensor
    rows: int
    rows_per_request: int
    pair_rows: bool
    scan_rows: int
    att_scan_rows: int
    topk: int
    block_scale: int
    block_offset: int
    attend_q_early: bool
    idx_q: torch.Tensor
    idx_w: torch.Tensor
    idx_kv: torch.Tensor
    idx_bt: torch.Tensor
    kv_lens: torch.Tensor
    attends: int = 0

    def contiguous_kept_counts(self) -> torch.Tensor:
        return self.kept_counts_view.contiguous()


def enabled() -> bool:
    return os.environ.get(FLOODGATE_ENV, "0") == "1"


def register_layer(mla) -> None:
    global _index_heads
    ind = getattr(getattr(mla, "mqa", None), "indexer", None)
    if ind is not None and _index_heads is None:
        _index_heads = ind.n_heads


def _policy(manager) -> Tuple[int, float]:
    stride = int(os.environ.get(STRIDE_ENV, str(DEFAULT_STRIDE)))
    z = float(os.environ.get(Z_ENV, str(DEFAULT_Z)))
    if stride <= 0:
        raise ValueError(f"{STRIDE_ENV} must be positive, got {stride}")
    return stride, z


def _list_cap(manager, topk: int) -> int:
    cap = min(max(4 * topk, 8192), manager.max_seq_len)
    return (cap + 127) // 128 * 128


def _pdl() -> bool:
    return os.environ.get(PDL_ENV, "1") != "0"


def _wide_scan(md, rows_per_request: int, index_heads: Optional[int] = None) -> bool:
    mode = os.environ.get(SCAN_ROWS_ENV, "auto")
    if mode == "0" or rows_per_request != 4:
        return False
    index_heads = index_heads or _index_heads
    if index_heads is None or 4 * index_heads > 256:
        return False
    if mode == "4":
        return True
    if getattr(md, "is_cuda_graph", False):
        return md.num_generations >= (16 if index_heads <= 32 else 8)
    thresh = WIDE_SCAN_TOKENS_32 if index_heads <= 32 else WIDE_SCAN_TOKENS_64
    lens = getattr(md, "kv_lens_runtime", None)
    if lens is None or lens.device.type != "cpu":
        return False
    return int(lens[md.num_contexts : md.num_seqs].sum()) >= thresh


def _step_applies(mla, md, num_gen_tokens: int) -> bool:
    from tensorrt_llm._utils import get_sm_version

    mqa = mla.mqa
    heads = mla.num_heads_tp_cp
    return (
        enabled()
        and get_sm_version() in (100, 103)
        and getattr(mqa, "has_fp8_kv_cache", False)
        and not getattr(mqa, "has_fp4_kv_cache", False)
        and mla.kv_cache_dtype != "fp8_ds_mla"
        and not getattr(mla, "apply_rotary_emb", False)
        and not getattr(mla, "_helix_v_up_before_exchange", False)
        and getattr(getattr(mla, "mapping", None), "cp_size", 1) == 1
        and (
            getattr(mla, "k_b_proj_trans", None) is None
            or mla.k_b_proj_trans.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        )
        and (
            getattr(mla, "v_b_proj", None) is None
            or mla.v_b_proj.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        )
        and 0 < heads <= 128
        and heads % 16 == 0
        and mla.kv_lora_rank + mla.qk_rope_head_dim == 576
        and getattr(md, "sparse_offload_state", None) is None
        and not getattr(md, "is_ragged_verify", False)
        and not getattr(md, "in_mtp_draft_loop", False)
        and not getattr(md, "skip_indexer_for_gen_reqs", False)
        and md.num_generations > 0
        and num_gen_tokens > 0
        and num_gen_tokens % md.num_generations == 0
        and md.kv_cache_manager.tokens_per_block in (32, 64)
    )


def _indexer_applies(indexer, md, n: int) -> bool:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    heads = indexer.n_heads
    scan_rows = n if _wide_scan(md, n, heads) else 0
    scan_qn = FloodgateScanRunner.scan_query_rows(n, scan_rows, DEFAULT_STRIDE)
    cols = scan_qn * heads
    return (
        not indexer.use_fp4
        and indexer.compress_ratio == 1
        and indexer.head_dim == 128
        and 4 <= heads <= 128
        and heads & (heads - 1) == 0
        and cols <= 256
        and cols % 16 == 0
        and not indexer.top_k.needs_gvr_prior
    )


def applies(mla, attn_metadata, num_gen_tokens: int, indexer_intermediates=None) -> bool:
    """Whether ``mla`` runs this decode step via Floodgate."""
    md = attn_metadata
    indexer = getattr(mla.mqa, "indexer", None)
    st = getattr(md, "_floodgate_step", None)
    if indexer is None:
        group = getattr(st, "selection", None) if st is not None else None
        if group is None:
            return False
        assert _step_applies(mla, md, num_gen_tokens)
        return True
    ok = (
        indexer_intermediates is not None
        and _step_applies(mla, md, num_gen_tokens)
        and _indexer_applies(indexer, md, num_gen_tokens // md.num_generations)
    )
    if not ok and st is not None:
        st.selection = None
    return ok


def _scratch(rows: int, device: torch.device, cap: int) -> Tuple[torch.Tensor, torch.Tensor]:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    key = (device.index, rows, cap)
    buf = _buffers.get(key)
    if buf is None:
        buf = FloodgateScanRunner.scratch(rows, cap, device)
        _buffers[key] = buf
    return buf


def _scan_plan_cache(md) -> dict | None:
    if os.environ.get(SCAN_PLAN_ENV, "1") == "0":
        return None
    return _step_state(md).scan_plan_cache


def _index_block_table(md) -> torch.Tensor:
    return md.indexer_k_cache_block_offsets[md.num_contexts : md.num_contexts + md.num_generations]


def _row_lens(md, n: int) -> torch.Tensor:
    st = _step_state(md)
    if st.row_lens is None:
        lens = md.kv_lens_cuda[md.num_contexts : md.num_contexts + md.num_generations]
        if n > 1:
            offsets = torch.arange(n - 1, -1, -1, device=lens.device, dtype=lens.dtype)
            lens = (lens.unsqueeze(1) - offsets).reshape(-1)
        st.row_lens = lens.contiguous()
    return st.row_lens


def run_scan_only(
    mla,
    md,
    q: torch.Tensor,
    pool: torch.Tensor,
    idx_q: torch.Tensor,
    idx_w: torch.Tensor,
    idx_kv: torch.Tensor,
    idx_bt: torch.Tensor,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    lists: torch.Tensor,
    states: torch.Tensor,
    *,
    rows: int,
    n: int,
    topk: int,
    stride: int,
    z: float,
    scan_rows: int,
    pair_rows: bool,
    scan_plan_cache: dict | None,
    block_scale: int,
    block_offset: int,
    max_len: int,
) -> FloodgateSelection:
    """Kernel 1: score keys, estimate 1/8 sampled threshold, emit global KV-pool indices."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    logger.info_once(
        f"Floodgate decode: scan + varlen_sparse_mla (1/{stride}, z={z:g}), {rows} rows",
        key=f"floodgate_decode_{rows}_{scan_rows}_{pair_rows}",
    )
    FloodgateScanRunner.run(
        q, pool, md._cached_block_table_gen, idx_q, idx_w, None, idx_kv, idx_bt, kv_lens, out,
        mla.softmax_scale, lists.shape[1], lists=lists, states=states, sample_stride=stride,
        topk=topk, mla_block_scale=block_scale, mla_block_offset=block_offset,
        rows_per_request=n, states_cleared=True, pdl=_pdl(), sample_z=z,
        row_cluster_pairs=0, pair_rows=pair_rows, scan_rows=scan_rows, scan_only=True,
        scan_plan_cache=scan_plan_cache, umma_ptx=True, max_row_len=max_len,
    )  # fmt: skip
    att_scan_rows = FloodgateScanRunner.scan_query_rows(n, scan_rows, stride)
    return FloodgateSelection(
        topk_indices_global=lists,
        kept_counts_view=states[:rows, 0],
        pool_ptr=pool.data_ptr(),
        k_cap=lists.shape[1],
        states=states,
        rows=rows,
        rows_per_request=n,
        pair_rows=pair_rows,
        scan_rows=scan_rows,
        att_scan_rows=att_scan_rows,
        topk=topk,
        block_scale=block_scale,
        block_offset=block_offset,
        attend_q_early=True,
        idx_q=idx_q,
        idx_w=idx_w,
        idx_kv=idx_kv,
        idx_bt=idx_bt,
        kv_lens=kv_lens,
    )


def run_attend_only(
    mla,
    md,
    q: torch.Tensor,
    pool: torch.Tensor,
    out: torch.Tensor,
    selection: FloodgateSelection,
    *,
    attend_epoch: int = 0,
    attend_q_early: Optional[bool] = None,
) -> None:
    """Kernel 2: temporary variable-K FP8 sparse MLA decode attention over :class:`FloodgateSelection`."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeRunner,
    )

    q_early = selection.attend_q_early if attend_q_early is None else attend_q_early
    VarlenSparseMlaDecodeRunner.run(
        q, pool, md._cached_block_table_gen, selection.idx_q, selection.idx_w, None,
        selection.idx_kv, selection.idx_bt, selection.kv_lens, out, mla.softmax_scale,
        selection.k_cap, lists=selection.topk_indices_global, states=selection.states,
        sample_stride=0, topk=selection.topk, mla_block_scale=selection.block_scale,
        mla_block_offset=selection.block_offset, rows_per_request=selection.rows_per_request,
        attend_only=True, attend_early=False, attend_q_early=q_early, pdl=_pdl(),
        row_cluster_pairs=0, pair_rows=selection.pair_rows, scan_rows=selection.att_scan_rows,
        attend_epoch=attend_epoch, umma_ptx=True, split_combine_defer=False,
    )  # fmt: skip


_PreparedIndexer = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _rescale_indexer(
    md, indexer_intermediates, lists: torch.Tensor, states: torch.Tensor, *, pdl: bool
) -> _PreparedIndexer:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import (
        rescale_fp8_tokens,
    )

    rows = lists.shape[0]
    q_fp8, _, _, weights, _ = indexer_intermediates
    start = md.num_ctx_tokens
    idx_q, idx_w = rescale_fp8_tokens(
        q_fp8[start : start + rows].contiguous(),
        weights[start : start + rows],
        w_dtype=torch.float16,
        clear=states,
        pdl=pdl,
    )
    return idx_q, idx_w, lists, states


def run(
    mla,
    attn_metadata,
    indexer_intermediates,
    quant_q_buffer: torch.Tensor,
    *,
    prepared: _PreparedIndexer | None = None,
) -> torch.Tensor:
    """Execute Floodgate decode for a selecting or shared DSA MLA layer."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    md = attn_metadata
    st = _step_state(md)
    mqa = mla.mqa
    manager = md.kv_cache_manager
    md._ensure_pool_view_cached()
    block_scale, block_offset = manager.get_primary_pool_page_index_params(
        mqa.get_local_layer_idx(md)
    )
    pool = md._cached_pool_view.view(-1, mla.kv_lora_rank + mla.qk_rope_head_dim)
    rows = quant_q_buffer.shape[0]
    q = quant_q_buffer.view(torch.float8_e4m3fn).view(
        rows, mla.num_heads_tp, mla.kv_lora_rank + mla.qk_rope_head_dim
    )
    out = torch.empty(
        (rows, mla.num_heads_tp, mla.kv_lora_rank), dtype=torch.bfloat16, device=q.device
    )
    n = rows // md.num_generations

    if mqa.indexer is None:
        sel: FloodgateSelection = st.selection
        assert sel is not None and sel.rows == rows and sel.block_scale == block_scale
        shift = (block_offset - sel.block_offset) * manager.tokens_per_block
        assert shift >= 0, "shared layer must follow its selecting layer in the KV pool"
        sel.attends += 1
        run_attend_only(
            mla, md, q, pool[shift:], out, sel, attend_epoch=sel.attends, attend_q_early=False
        )
        return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)

    indexer = mqa.indexer
    stride, z = _policy(manager)
    topk = indexer.index_topk
    if prepared is None:
        scratch = _scratch(rows, q.device, _list_cap(manager, topk))
        prepared = _rescale_indexer(md, indexer_intermediates, *scratch, pdl=_pdl())
    idx_q, idx_w, lists, states = prepared
    idx_kv = manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    idx_bt = _index_block_table(md)
    kv_lens = _row_lens(md, n)
    scan_rows = n if _wide_scan(md, n, indexer.n_heads) else 0
    pair_mode = os.environ.get(PAIR_ROWS_ENV, "auto")
    pair_rows = (
        pair_mode != "0"
        and n >= 2
        and mla.num_heads_tp == 64
        and FloodgateScanRunner.default_pair_rows(mla.num_heads_tp, n, scan_rows, stride)
    )
    max_len = min(
        idx_bt.shape[1] * idx_kv.shape[1],
        getattr(md, "cuda_graph_seq_len_limit", None) or manager.max_seq_len,
    )
    sel = run_scan_only(
        mla, md, q, pool, idx_q, idx_w, idx_kv, idx_bt, kv_lens, out, lists, states,
        rows=rows, n=n, topk=topk, stride=stride, z=z, scan_rows=scan_rows,
        pair_rows=pair_rows, scan_plan_cache=_scan_plan_cache(md), block_scale=block_scale,
        block_offset=block_offset, max_len=max_len,
    )  # fmt: skip
    st.selection = sel
    run_attend_only(mla, md, q, pool, out, sel, attend_epoch=0)
    return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)


def forward_generation(
    mla,
    q: torch.Tensor,
    compressed_kv: torch.Tensor,
    k_pe: torch.Tensor,
    attn_metadata,
    output: torch.Tensor,
    *,
    position_ids: Optional[torch.Tensor] = None,
    latent_cache: Optional[torch.Tensor] = None,
    indexer_intermediates=None,
) -> torch.Tensor:
    """Self-contained DSA decode forward using stock TRT-LLM q-absorb, RoPE, and V projection."""
    from tensorrt_llm._torch.attention.mla import fp8_block_scaling_bmm_out

    num_tokens = q.shape[0]
    q_nope, q_pe = q.view([-1, mla.num_heads_tp, mla.qk_head_dim]).split(
        [mla.qk_nope_head_dim, mla.qk_rope_head_dim], dim=-1
    )
    quant_q_buffer = torch.empty(
        num_tokens,
        mla.num_heads_tp,
        mla.kv_lora_rank + mla.qk_rope_head_dim,
        dtype=torch.uint8,
        device=q.device,
    )
    fused_q = torch.empty(
        [num_tokens, mla.num_heads_tp, mla.kv_lora_rank + mla.qk_rope_head_dim],
        dtype=q.dtype,
        device=q.device,
    )

    def _q_absorb() -> None:
        q_nope_out = fused_q[..., : mla.kv_lora_rank].transpose(0, 1)
        if mla.k_b_proj_trans.dtype == torch.bfloat16:
            mla._bmm_bf16_out(
                q_nope.transpose(0, 1),
                mla.k_b_proj_trans,
                mla.k_b_proj_trans.transpose(1, 2),
                q_nope_out,
                mla._locality_domain_k_b_proj_trans_shards,
            )
        else:
            fp8_block_scaling_bmm_out(
                q_nope,
                mla.k_b_proj_trans,
                mla.k_b_proj_trans_scale,
                q_nope_out,
                mla.k_b_proj_trans_dequant,
                mla.use_cute_dsl_blockscaling_bmm,
            )

    prepared = None
    indexer = mla.mqa.indexer
    if indexer is None:
        _q_absorb()
    else:
        from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
            FloodgateScanRunner,
        )
        from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel

        md = attn_metadata
        manager = md.kv_cache_manager
        scratch = _scratch(num_tokens, q.device, _list_cap(manager, indexer.index_topk))
        cache = _scan_plan_cache(md)
        if cache is not None and not cache:
            n = num_tokens // md.num_generations
            stride, _ = _policy(manager)
            scan_rows = n if _wide_scan(md, n, indexer.n_heads) else 0
            FloodgateScanRunner.plan_scan(
                cache,
                _row_lens(md, n),
                num_tokens,
                _index_block_table(md),
                manager.tokens_per_block,
                n,
                scan_rows,
                stride,
            )

        def _prepare_indexer() -> _PreparedIndexer:
            return _rescale_indexer(md, indexer_intermediates, *scratch, pdl=False)

        _, prepared = maybe_execute_in_parallel(
            _q_absorb, _prepare_indexer, mla.ln_events[0], mla.ln_events[1], mla.aux_stream
        )

    num_seqs = attn_metadata.num_seqs
    cu_q = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
    cu_kv = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
    sched = torch.empty(1, dtype=torch.uint32, device=q.device)
    bmm1_s = torch.empty(2, dtype=torch.float32, device=q.device)
    bmm2_s = torch.empty(1, dtype=torch.float32, device=q.device)
    mla.mqa.mla_rope_generation(
        fused_q, q_pe, latent_cache, attn_metadata, cu_q, cu_kv, sched, bmm1_s, bmm2_s,
        quant_q_buffer,
    )

    attn_out_latent = run(
        mla, attn_metadata, indexer_intermediates, quant_q_buffer, prepared=prepared
    )
    fused_q = None
    attn_out_latent = attn_out_latent.view([-1, mla.num_heads_tp_cp, mla.kv_lora_rank])
    attn_output = output.view([num_tokens, mla.num_heads_tp_cp, mla.v_head_dim])

    v_up_override = getattr(mla, "_absorption_v_up_override", None)
    if v_up_override is not None and v_up_override(
        attn_out_latent.view(num_tokens, -1), attn_output
    ):
        return output

    if mla.v_b_proj.dtype == torch.bfloat16:
        mla._bmm_bf16_out(
            attn_out_latent.transpose(0, 1),
            mla.v_b_proj,
            mla.v_b_proj.transpose(1, 2),
            attn_output.transpose(0, 1),
            mla._locality_domain_v_b_proj_shards,
        )
    else:
        fp8_block_scaling_bmm_out(
            attn_out_latent,
            mla.v_b_proj,
            mla.v_b_proj_scale,
            attn_output.transpose(0, 1),
            mla.v_b_proj_dequant,
            mla.use_cute_dsl_blockscaling_bmm,
        )
    return output


__all__ = [
    "FLOODGATE_ENV",
    "FloodgateSelection",
    "applies",
    "enabled",
    "forward_generation",
    "register_layer",
    "run",
    "run_attend_only",
    "run_scan_only",
]
