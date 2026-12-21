# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP8 and MXFP4 decode for DeepSeek Sparse Attention on SM100 and SM103.

The scan maps short rows directly. For longer rows it estimates a gate from
sampled scores and emits global KV pool indices and counts. Sparse MLA consumes
these lists without sorting or remapping. Shared layers reuse their selector's
lists with a layer-specific offset into the same KV pool.
"""

from __future__ import annotations

import dataclasses
import os
import weakref
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.mla import MLA

    from .cache_manager import DSACacheManager, DSACacheManagerV2
    from .indexer import Indexer
    from .metadata import DSAtrtllmAttentionMetadata

FLOODGATE_ENV = "TRTLLM_FLOODGATE"
STRIDE_ENV = "TRTLLM_FLOODGATE_STRIDE"
Z_ENV = "TRTLLM_FLOODGATE_Z"
SCAN_PLAN_ENV = "TRTLLM_FLOODGATE_SCAN_PLAN"
SCAN_ROWS_ENV = "TRTLLM_FLOODGATE_SCAN_ROWS"
INLINE_RESCALE_ENV = "TRTLLM_FLOODGATE_INLINE_RESCALE"
PAIR_ROWS_ENV = "TRTLLM_FLOODGATE_PAIR_ROWS"
PDL_ENV = "TRTLLM_FLOODGATE_PDL"

DEFAULT_STRIDE = 8
DEFAULT_Z = 0.5
WIDE_SCAN_TOKENS_32 = 400_000
WIDE_SCAN_TOKENS_64 = 200_000
OVERLAP_Q4_MIN_ROWS = 128
EXTERNAL_Q4_MIN_ROWS = 256


@dataclasses.dataclass
class _ScratchRing:
    lists: torch.Tensor
    states: torch.Tensor
    rows: int
    next_index: int = -1


@dataclasses.dataclass
class _LayerStack:
    last_layer: int = -1
    selectors: int = 0
    followers: dict[int, list[MLA]] = dataclasses.field(default_factory=dict)
    buffers: dict[tuple, _ScratchRing] = dataclasses.field(default_factory=dict)


# The MLAs own the stack. A new model or draft stack can reuse the same mapping.
_stacks: weakref.WeakValueDictionary[int, _LayerStack] = weakref.WeakValueDictionary()


def _step_state(md: DSAtrtllmAttentionMetadata) -> SimpleNamespace:
    st = getattr(md, "_floodgate_step", None)
    if st is None:
        st = SimpleNamespace(row_lens=None, scan_plan_cache={}, selection=None)
        md._floodgate_step = st
    return st


@dataclasses.dataclass
class FloodgateSelection:
    """Global row IDs and state shared by FP8/FP4 indexer scans and FP8 sparse MLA.

    Counts alias column zero of the INT32 state. A paired list occupies two
    contiguous rows, with its count stored on the even row.
    """

    topk_indices_global: torch.Tensor
    kept_counts_view: torch.Tensor
    k_cap: int
    states: torch.Tensor
    rows: int
    rows_per_request: int
    pair_rows: bool
    att_scan_rows: int
    topk: int
    block_scale: int
    block_offset: int
    idx_q: torch.Tensor
    idx_w: torch.Tensor
    idx_kv: torch.Tensor
    idx_bt: torch.Tensor
    kv_lens: torch.Tensor
    attends: int = 0

    def contiguous_kept_counts(self) -> torch.Tensor:
        """Materialize one INT32 count per query row for consumers requiring dense storage."""
        return self.kept_counts_view.contiguous()


def enabled() -> bool:
    """Return whether the process opted into Floodgate decode."""
    return os.environ.get(FLOODGATE_ENV, "0") == "1"


def _layer_index(mla: MLA) -> int | None:
    layer = getattr(mla, "layer_idx", None)
    if layer is None:
        layer = getattr(getattr(mla.mqa, "indexer", None), "layer_idx", None)
    return layer


def _is_mtp_draft_layer(mla: MLA) -> bool:
    target_layers = getattr(mla, "num_hidden_layers", None)
    layer = _layer_index(mla)
    return target_layers is not None and layer is not None and layer >= target_layers


def register_layer(mla: MLA) -> None:
    """Group target selectors and their shared layers in model construction order."""
    if (
        getattr(mla, "mqa", None) is None
        or hasattr(mla, "_floodgate_selector")
        or _is_mtp_draft_layer(mla)
    ):
        return
    layer = _layer_index(mla)
    key = id(getattr(mla, "pp_mapping", None))
    stack = _stacks.get(key)
    if getattr(mla.mqa, "indexer", None) is None:
        if stack is not None and layer is not None and layer > stack.last_layer:
            stack.followers.setdefault(stack.selectors - 1, []).append(mla)
            stack.last_layer = layer
        return
    if stack is None or (layer is not None and layer <= stack.last_layer):
        stack = _LayerStack()
        _stacks[key] = stack
    if layer is not None:
        stack.last_layer = layer
    mla._floodgate_selector = (stack, stack.selectors)
    stack.selectors += 1


def _policy() -> tuple[int, float]:
    stride = int(os.environ.get(STRIDE_ENV, str(DEFAULT_STRIDE)))
    z = float(os.environ.get(Z_ENV, str(DEFAULT_Z)))
    if stride not in (4, 8):
        raise ValueError(f"{STRIDE_ENV} must be 4 or 8, got {stride}")
    return stride, z


def _list_cap(manager: DSACacheManager | DSACacheManagerV2, topk: int) -> int:
    cap = min(max(4 * topk, 8192), manager.max_seq_len)
    return (cap + 127) // 128 * 128


def _pdl() -> bool:
    return os.environ.get(PDL_ENV, "1") != "0"


def _wide_scan(md: DSAtrtllmAttentionMetadata, rows_per_request: int, index_heads: int) -> bool:
    mode = os.environ.get(SCAN_ROWS_ENV, "auto")
    if mode == "0" or rows_per_request != 4:
        return False
    if 4 * index_heads > 256:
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


def _uses_fp4(indexer: Indexer) -> bool:
    return getattr(indexer, "use_fp4", False)


def _step_applies(mla: MLA, md: DSAtrtllmAttentionMetadata, num_gen_tokens: int) -> bool:
    from tensorrt_llm._utils import get_sm_version

    mqa = mla.mqa
    indexer = mqa.indexer
    # Shared layers consume the selecting layer's global IDs without scanning the index.
    pages = (32, 64, 128) if indexer is None or _uses_fp4(indexer) else (32, 64)
    heads = mla.num_heads_tp_cp
    return (
        not _is_mtp_draft_layer(mla)
        and not getattr(md, "in_mtp_draft_loop", False)
        and not getattr(md, "has_mixed_precision_high_rows", False)
        and not getattr(md, "is_spec_dec_tree", False)
        and not getattr(md, "is_spec_dec_dynamic_tree", False)
        and get_sm_version() in (100, 103)
        and getattr(mqa, "has_fp8_kv_cache", False)
        and not getattr(mqa, "has_fp4_kv_cache", False)
        and mla.kv_cache_dtype != "fp8_ds_mla"
        and not getattr(mla, "apply_rotary_emb", False)
        and not getattr(mla, "_helix_v_up_before_exchange", False)
        and getattr(getattr(mla, "mapping", None), "cp_size", 1) == 1
        and getattr(mla, "k_b_proj_trans", None) is not None
        and mla.k_b_proj_trans.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and getattr(mla, "v_b_proj", None) is not None
        and mla.v_b_proj.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and 0 < heads <= 128
        and heads % 16 == 0
        and mla.kv_lora_rank == 512
        and mla.qk_rope_head_dim == 64
        and getattr(md, "sparse_offload_state", None) is None
        and not getattr(md, "is_ragged_verify", False)
        and not getattr(md, "skip_indexer_for_gen_reqs", False)
        and md.num_generations > 0
        and num_gen_tokens > 0
        and num_gen_tokens % md.num_generations == 0
        and md.kv_cache_manager.tokens_per_block in pages
    )


def _indexer_applies(indexer: Indexer, md: DSAtrtllmAttentionMetadata, n: int) -> bool:
    if indexer.compress_ratio != 1 or indexer.head_dim != 128:
        return False
    heads = indexer.n_heads
    if not 4 <= heads <= 128 or heads & (heads - 1) or indexer.top_k.needs_gvr_prior:
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    if _uses_fp4(indexer):
        return heads in (32, 64) and n in (1, 4)
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import FloodgateScanRunner

    scan_rows = n if _wide_scan(md, n, heads) else 0
    stride, _ = _policy()
    cols = FloodgateScanRunner.scan_query_rows(n, scan_rows, stride) * heads
    return cols <= 256 and cols % 16 == 0


def _followers_apply(mla: MLA, md: DSAtrtllmAttentionMetadata, num_gen_tokens: int) -> bool:
    # A shared layer cannot fall back to stock top-k after its selector has skipped it.
    selector = getattr(mla, "_floodgate_selector", None)
    if selector is None:
        return True
    stack, index = selector
    followers = stack.followers.get(index)
    if not followers:
        return True
    manager = md.kv_cache_manager
    scale, offset = manager.get_primary_pool_page_index_params(mla.mqa.get_local_layer_idx(md))
    for follower in followers:
        if follower.num_heads_tp_cp != mla.num_heads_tp_cp or not _step_applies(
            follower, md, num_gen_tokens
        ):
            return False
        follower_scale, follower_offset = manager.get_primary_pool_page_index_params(
            follower.mqa.get_local_layer_idx(md)
        )
        if follower_scale != scale or follower_offset < offset:
            return False
    return True


def applies(
    mla: MLA,
    attn_metadata: DSAtrtllmAttentionMetadata,
    num_gen_tokens: int,
    indexer_intermediates: list[torch.Tensor] | None = None,
) -> bool:
    """Whether ``mla`` runs this decode step via Floodgate."""
    if not enabled():
        return False
    md = attn_metadata
    indexer = getattr(mla.mqa, "indexer", None)
    st = getattr(md, "_floodgate_step", None)
    if _is_mtp_draft_layer(mla) or getattr(md, "in_mtp_draft_loop", False):
        if indexer is not None and st is not None:
            st.selection = None
        return False
    if indexer is None:
        return (
            st is not None and st.selection is not None and _step_applies(mla, md, num_gen_tokens)
        )
    ok = (
        indexer_intermediates is not None
        and _step_applies(mla, md, num_gen_tokens)
        and _indexer_applies(indexer, md, num_gen_tokens // md.num_generations)
        and (
            not _uses_fp4(indexer)
            or (len(indexer_intermediates) == 5 and indexer_intermediates[4] is not None)
        )
        and _followers_apply(mla, md, num_gen_tokens)
    )
    if not ok and st is not None:
        st.selection = None
    return ok


def _state_slot(index: int, count: int) -> int:
    """Break the alternating pattern at the last selector of an odd-length cycle."""
    return 2 if count % 2 and index == count - 1 else index % 2


def _scratch_ring(
    mla: MLA,
    rows: int,
    device: torch.device,
    cap: int,
    *,
    inline_rescale: bool,
    use_fp4: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return static list, active and retired state pointers for eager and graph execution."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.runner import STATE_WORDS

    selector = getattr(mla, "_floodgate_selector", None)
    if selector is None:
        # A direct runner call without model registration has no guaranteed successor.
        selector = (_LayerStack(selectors=1), 0)
        mla._floodgate_selector = selector
    stack, index = selector
    count = stack.selectors
    assert 0 <= index < count
    rotate = (inline_rescale or use_fp4) and count > 1
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        # A graph may replay after an interrupted eager step. Its initial state
        # must be cleared by a graph node, independent of Python ring rotation.
        lists = torch.empty((rows, cap), dtype=torch.int32, device=device)
        return lists, lists.new_empty((rows, STATE_WORDS)), None

    stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
    capacity = 1 << (rows - 1).bit_length()
    key = (device, stream, capacity, cap, rotate)
    ring = stack.buffers.get(key)
    if ring is None:
        lists = torch.empty((capacity, cap), dtype=torch.int32, device=device)
        states = lists.new_empty((3 if rotate else 1, capacity, STATE_WORDS))
        ring = _ScratchRing(lists, states, rows)
        stack.buffers[key] = ring
    lists = ring.lists[:rows]
    if not rotate:
        return lists, ring.states[0, :rows], None
    if index != ring.next_index or rows != ring.rows:
        # Initialize all slots on first use, after a skipped selector or when rows change.
        if use_fp4:
            from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import (
                FloodgateScanFP4Runner,
            )

            FloodgateScanFP4Runner.clear_states(ring.states)
        else:
            ring.states.zero_()
        ring.rows = rows
    ring.next_index = (index + 1) % count
    active = _state_slot(index, count)
    retired = _state_slot((index - 1) % count, count)
    return lists, ring.states[active, :rows], ring.states[retired, :rows]


def _scan_plan_cache(md: DSAtrtllmAttentionMetadata) -> dict | None:
    if os.environ.get(SCAN_PLAN_ENV, "1") == "0":
        return None
    return _step_state(md).scan_plan_cache


def _index_block_table(md: DSAtrtllmAttentionMetadata) -> torch.Tensor:
    return md.indexer_k_cache_block_offsets[md.num_contexts : md.num_contexts + md.num_generations]


def run_scan_only(
    mla: MLA,
    md: DSAtrtllmAttentionMetadata,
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
    inline_rescale: bool = False,
    clear_states: torch.Tensor | None = None,
    request_lens: torch.Tensor | None = None,
    idx_q_scale: torch.Tensor | None = None,
) -> FloodgateSelection:
    """Score keys, estimate the sampled threshold and emit global KV pool indices.

    MXFP4 uses packed INT32 query scales [rows, index_heads, 1] in ``idx_q_scale``.
    FP8 folds query scales into the weights and omits this argument.
    """
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import (
        FloodgateScanFP4Runner,
        FloodgateScanRunner,
    )

    logger.info_once(
        f"Floodgate decode: scan + varlen_sparse_mla (1/{stride}, z={z:g}), {rows} rows",
        key=f"floodgate_decode_{rows}_{scan_rows}_{pair_rows}",
    )
    if idx_q_scale is not None:
        run_scan = partial(FloodgateScanFP4Runner.run, idx_q_scale=idx_q_scale, sf_format="mxfp4")
        states_cleared = clear_states is not None
    else:
        run_scan = partial(FloodgateScanRunner.run, inline_rescale=inline_rescale)
        states_cleared = not inline_rescale or clear_states is not None
    run_scan(
        q,
        pool,
        md._cached_block_table_gen,
        idx_q,
        idx_w,
        None,
        idx_kv,
        idx_bt,
        kv_lens,
        out,
        mla.softmax_scale,
        lists.shape[1],
        lists=lists,
        states=states,
        sample_stride=stride,
        topk=topk,
        mla_block_scale=block_scale,
        mla_block_offset=block_offset,
        rows_per_request=n,
        states_cleared=states_cleared,
        clear_states=clear_states,
        request_lens=request_lens,
        pdl=_pdl(),
        sample_z=z,
        pair_rows=pair_rows,
        scan_rows=scan_rows,
        scan_plan_cache=scan_plan_cache,
        max_row_len=max_len,
    )
    att_scan_rows = FloodgateScanRunner.scan_query_rows(n, scan_rows, stride)
    return FloodgateSelection(
        topk_indices_global=lists,
        kept_counts_view=states[:rows, 0],
        k_cap=lists.shape[1],
        states=states,
        rows=rows,
        rows_per_request=n,
        pair_rows=pair_rows,
        att_scan_rows=att_scan_rows,
        topk=topk,
        block_scale=block_scale,
        block_offset=block_offset,
        idx_q=idx_q,
        idx_w=idx_w,
        idx_kv=idx_kv,
        idx_bt=idx_bt,
        kv_lens=kv_lens,
    )


def run_attend_only(
    mla: MLA,
    md: DSAtrtllmAttentionMetadata,
    q: torch.Tensor,
    pool: torch.Tensor,
    out: torch.Tensor,
    selection: FloodgateSelection,
    *,
    attend_epoch: int = 0,
) -> None:
    """Run FP8 sparse MLA over the selected rows for this layer."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeRunner,
    )

    VarlenSparseMlaDecodeRunner.run(
        q,
        pool,
        md._cached_block_table_gen,
        selection.idx_q,
        selection.idx_w,
        None,
        selection.idx_kv,
        selection.idx_bt,
        selection.kv_lens,
        out,
        mla.softmax_scale,
        selection.k_cap,
        lists=selection.topk_indices_global,
        states=selection.states,
        topk=selection.topk,
        rows_per_request=selection.rows_per_request,
        attend_only=True,
        fresh_counters=True,
        attend_q_early=attend_epoch == 0,
        pdl=_pdl(),
        pair_rows=selection.pair_rows,
        scan_rows=selection.att_scan_rows,
        attend_epoch=attend_epoch,
        umma_ptx=True,
    )


_PreparedIndexer = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _prefer_external_q4(
    md: DSAtrtllmAttentionMetadata,
    rows: int,
    n: int,
    heads: int,
    min_rows: int = EXTERNAL_Q4_MIN_ROWS,
) -> bool:
    """Large 4-row MTP3 scans outpace inline multi-row Q4 rescaling with a Triton pass."""
    return rows >= min_rows and n == 4 and heads in (32, 64) and _wide_scan(md, 4, heads)


def _overlap_rescale(
    mla: MLA,
    md: DSAtrtllmAttentionMetadata,
    rows: int,
    indexer_intermediates: list[torch.Tensor] | None,
) -> bool:
    """Overlap rescaling with Q absorption for large, contiguous 4-row scans.

    Other shapes use the inline producer. The explicit 0 and 1 overrides keep
    the serial and inline schedules independent of CUDA graph capture.
    """
    indexer = mla.mqa.indexer
    if (
        indexer is None
        or indexer_intermediates is None
        or _uses_fp4(indexer)
        or rows != 4 * md.num_generations
        or not _prefer_external_q4(
            md,
            rows,
            4,
            indexer.n_heads,
            OVERLAP_Q4_MIN_ROWS if indexer.n_heads == 64 else EXTERNAL_Q4_MIN_ROWS,
        )
        or os.environ.get(INLINE_RESCALE_ENV, "auto") != "auto"
        or getattr(mla, "aux_stream", None) is None
        or not indexer_intermediates[0].is_contiguous()
        or not indexer_intermediates[3].is_contiguous()
    ):
        return False
    from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream

    return do_multi_stream()


def _rescale_indexer(
    md: DSAtrtllmAttentionMetadata,
    indexer_intermediates: list[torch.Tensor],
    lists: torch.Tensor,
    states: torch.Tensor,
    *,
    topk: int,
    overlap: bool,
) -> _PreparedIndexer:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import (
        rescale_fp8_tokens,
    )

    start = md.num_ctx_tokens
    end = start + lists.shape[0]
    lengths = None
    if overlap:
        lengths = md.kv_lens_cuda[md.num_contexts : md.num_contexts + md.num_generations]
    q_fp8, _, _, weights, _ = indexer_intermediates
    idx_q, idx_w = rescale_fp8_tokens(
        q_fp8[start:end].contiguous(),
        weights[start:end],
        w_dtype=torch.float16,
        clear=states,
        pdl=not overlap and _pdl(),
        request_lens=lengths,
        topk=topk,
    )
    return idx_q, idx_w, lists, states


def run(
    mla: MLA,
    attn_metadata: DSAtrtllmAttentionMetadata,
    indexer_intermediates: list[torch.Tensor] | None,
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
        run_attend_only(mla, md, q, pool[shift:], out, sel, attend_epoch=sel.attends + 1)
        sel.attends += 1
        return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)

    indexer = mqa.indexer
    stride, z = _policy()
    topk = indexer.index_topk
    use_fp4 = _uses_fp4(indexer)
    idx_q_scale = None
    inline_rescale = False
    if prepared is None:
        assert indexer_intermediates is not None
        if not use_fp4:
            inline_mode = os.environ.get(INLINE_RESCALE_ENV, "auto")
            prefer_ext = inline_mode == "auto" and _prefer_external_q4(md, rows, n, indexer.n_heads)
            inline_rescale = inline_mode != "0" and not prefer_ext
        lists, states, clear_states = _scratch_ring(
            mla,
            rows,
            q.device,
            _list_cap(manager, topk),
            inline_rescale=inline_rescale,
            use_fp4=use_fp4,
        )
        if use_fp4 or inline_rescale:
            start = md.num_ctx_tokens
            queries, _, _, weights, q_scale = indexer_intermediates
            idx_q, idx_w = queries[start : start + rows], weights[start : start + rows]
            if use_fp4:
                idx_q_scale = q_scale[start : start + rows]
        else:
            idx_q, idx_w, _, _ = _rescale_indexer(
                md,
                indexer_intermediates,
                lists,
                states,
                topk=topk,
                overlap=False,
            )
    else:
        assert not use_fp4
        idx_q, idx_w, lists, states = prepared
        clear_states = None
    idx_kv = manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    idx_bt = _index_block_table(md)
    request_lens = None
    kv_lens = st.row_lens
    if kv_lens is None:
        request_lens = md.kv_lens_cuda[md.num_contexts : md.num_contexts + md.num_generations]
        kv_lens = request_lens if n == 1 else request_lens.new_empty(rows)
    scan_rows = n if _wide_scan(md, n, indexer.n_heads) else 0
    pair_rows = FloodgateScanRunner.default_pair_rows(mla.num_heads_tp, n, scan_rows, stride, rows)
    max_len = min(
        idx_bt.shape[1] * idx_kv.shape[1],
        getattr(md, "cuda_graph_seq_len_limit", None) or manager.max_seq_len,
    )
    sel = run_scan_only(
        mla,
        md,
        q,
        pool,
        idx_q,
        idx_w,
        idx_kv,
        idx_bt,
        kv_lens,
        out,
        lists,
        states,
        rows=rows,
        n=n,
        topk=topk,
        stride=stride,
        z=z,
        scan_rows=scan_rows,
        pair_rows=pair_rows,
        scan_plan_cache=_scan_plan_cache(md),
        block_scale=block_scale,
        block_offset=block_offset,
        max_len=max_len,
        inline_rescale=inline_rescale,
        clear_states=clear_states,
        request_lens=request_lens,
        idx_q_scale=idx_q_scale,
    )
    st.row_lens = kv_lens
    st.selection = sel
    run_attend_only(mla, md, q, pool, out, sel, attend_epoch=0)
    return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)


def forward_generation(
    mla: MLA,
    q: torch.Tensor,
    attn_metadata: DSAtrtllmAttentionMetadata,
    output: torch.Tensor,
    latent_cache: torch.Tensor | None,
    indexer_intermediates: list[torch.Tensor] | None,
) -> torch.Tensor:
    """Decode generation rows with MLA Q absorption, RoPE, selection and V projection.

    Args:
        mla: DSA module for the current layer.
        q: Query tensor with shape [tokens, heads, qk_head_dim] or its flattened view.
        attn_metadata: Request lengths, cache tables and per-step selector state.
        output: Destination for the projected attention results.
        latent_cache: Latent values for the MLA RoPE and KV append operation.
        indexer_intermediates: Indexer operands for selectors, or None on shared layers.
    """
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

    def absorb_q() -> None:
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
    if _overlap_rescale(mla, attn_metadata, num_tokens, indexer_intermediates):
        from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel

        assert indexer_intermediates is not None
        topk = mla.mqa.indexer.index_topk
        cap = _list_cap(attn_metadata.kv_cache_manager, topk)
        lists, states, _ = _scratch_ring(mla, num_tokens, q.device, cap, inline_rescale=False)

        def prepare_indexer() -> _PreparedIndexer:
            return _rescale_indexer(
                attn_metadata, indexer_intermediates, lists, states, topk=topk, overlap=True
            )

        _, prepared = maybe_execute_in_parallel(
            absorb_q, prepare_indexer, mla.ln_events[0], mla.ln_events[1], mla.aux_stream
        )
    else:
        absorb_q()

    num_seqs = attn_metadata.num_seqs
    cu_q = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
    cu_kv = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
    sched = torch.empty(1, dtype=torch.uint32, device=q.device)
    bmm1_s = torch.empty(2, dtype=torch.float32, device=q.device)
    bmm2_s = torch.empty(1, dtype=torch.float32, device=q.device)
    mla.mqa.mla_rope_generation(
        fused_q,
        q_pe,
        latent_cache,
        attn_metadata,
        cu_q,
        cu_kv,
        sched,
        bmm1_s,
        bmm2_s,
        quant_q_buffer,
    )

    attn_out_latent = run(
        mla, attn_metadata, indexer_intermediates, quant_q_buffer, prepared=prepared
    )
    fused_q = None
    attn_out_latent = attn_out_latent.view([-1, mla.num_heads_tp_cp, mla.kv_lora_rank])
    attn_output = output.view([num_tokens, mla.num_heads_tp_cp, mla.v_head_dim])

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
