# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Floodgate Unfused V2 sparse decode path for DeepSeek Sparse Attention (DSA) on Blackwell.

Decouples decode sparse selection and variable-length sparse attention into two independent
Blackwell CuTe DSL kernels connected by an explicit, production-aligned :class:`FloodgateSelection`
contract (zero per-request persistent state, complementing ``ThrowawayPrefillTopK`` on prefill):

1. Kernel 1 (:func:`run_scan_only`, ``floodgate/v2_scan_fp8.py``):
   Scores all keys with FP8 MMA into an FP16 scratch buffer, estimates a per-row threshold from a
   1/8-sampled histogram with low-byte refinement, filters keys against the threshold, and writes
   variable-length global KV-pool row indices (``topk_indices_global``) together with per-row
   selected counts (``kept_counts_view``) — matching ``DSATrtllmAttention.sparse_attn_predict``
   index semantics with no separate remap kernel.
2. Kernel 2 (:func:`run_attend_only`, ``sparse_mla/varlen_decode_fp8.py``):
   Temporary variable-length FP8 sparse MLA decode attention kernel consuming
   :class:`FloodgateSelection`, paired with deferred split-KV combine in :func:`v_absorb` for
   small batches (``<= 8`` rows) and ``VAbsorbRunner`` for ``<= 32`` rows. Designed as a drop-in
   seam so Kernel 2 can be removed once production ``trtllm-gen`` sparse MLA supports variable
   per-row ``kept_counts``.

Opt-in via ``TRTLLM_FLOODGATE_UNFUSED_V2=1`` (SM100 / SM103, FP8 KV cache).
"""

from __future__ import annotations

import dataclasses
import functools
import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm.logger import logger

UNFUSED_V2_ENV = "TRTLLM_FLOODGATE_UNFUSED_V2"
STRIDE_ENV = "TRTLLM_FLOODGATE_V2_STRIDE"
Z_ENV = "TRTLLM_FLOODGATE_V2_Z"
ROPE_ENV = "TRTLLM_FLOODGATE_ROPE"
BMM_FP8Q_ENV = "TRTLLM_FLOODGATE_BMM_FP8Q"
PREP_ROPE_ENV = "TRTLLM_FLOODGATE_PREP_ROPE"
SCAN_PLAN_ENV = "TRTLLM_FLOODGATE_SCAN_PLAN"
SCAN_ROWS_ENV = "TRTLLM_FLOODGATE_SCAN_ROWS"
PAIR_ROWS_ENV = "TRTLLM_FLOODGATE_PAIR_ROWS"
PDL_ENV = "TRTLLM_FLOODGATE_PDL"
VABS_ENV = "TRTLLM_FLOODGATE_VABS"
VABS_FP8_ENV = "TRTLLM_FLOODGATE_VABS_FP8"
VABS_DEFER_ROWS_ENV = "TRTLLM_FLOODGATE_VABS_DEFER_ROWS"
VABS_MAX_ROWS_ENV = "TRTLLM_FLOODGATE_VABS_MAX_ROWS"

DEFAULT_STRIDE = 8
DEFAULT_Z = 0.5
BMM_FP8Q_MIN_ROWS = 32
BMM_SMALL_TILE_ROWS = 64
PREP_ROPE_MIN_ROWS = 8
VABS_DEFER_ROWS = 8
VABS_MAX_ROWS = 32
WIDE_SCAN_TOKENS_32 = 400_000
WIDE_SCAN_TOKENS_64 = 200_000

_buffers: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
_prep_quant_q: Dict[Tuple, torch.Tensor] = {}
_index_heads: Optional[int] = None


def _step_state(md) -> SimpleNamespace:
    st = getattr(md, "_floodgate_step", None)
    if st is None:
        st = SimpleNamespace(
            row_lens=None,
            scan_plans=None,
            selection=None,
            rope_inputs=None,
            deferred_split=None,
            rescaled=None,
            k_cached_layer=-1,
            prep_rope=None,
        )
        md._floodgate_step = st
    return st


@dataclasses.dataclass
class FloodgateSelection:
    """Selection output contract between Kernel 1 (``v2_scan_fp8``) and Kernel 2 (``sparse_mla``).

    ``topk_indices_global`` holds global KV-pool row indices (matching
    ``DSATrtllmAttention.sparse_attn_predict`` output semantics with no remap kernel) paired with
    per-row selected counts in ``kept_counts_view`` (zero-copy view of ``states[:rows, 0]``).
    """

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

    def contiguous_kept_counts(self, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return a contiguous 1D ``int32 [rows]`` tensor of per-row selected token counts."""
        if out is not None:
            out.copy_(self.kept_counts_view)
            return out
        return self.kept_counts_view.contiguous()


def enabled() -> bool:
    """Return True when Floodgate Unfused V2 decode is enabled via environment variable."""
    return os.environ.get(UNFUSED_V2_ENV, "0") == "1"


def register_layer(mla) -> None:
    """Record the model's indexer head count during DSA layer initialization."""
    global _index_heads
    indexer = getattr(getattr(mla, "mqa", None), "indexer", None)
    if indexer is not None:
        _index_heads = max(_index_heads or 0, indexer.n_heads)


def _policy(manager) -> Tuple[int, float]:
    """Return ``(sample_stride, sample_z)`` for V2 threshold estimation."""
    stride_s = os.environ.get(STRIDE_ENV, "auto")
    if stride_s == "auto":
        stride = DEFAULT_STRIDE
    else:
        stride = int(stride_s)
        if stride not in (4, 8):
            raise ValueError(f"{STRIDE_ENV} must be auto, 4 or 8, got {stride_s}")
    z_s = os.environ.get(Z_ENV, "auto")
    z = DEFAULT_Z if z_s == "auto" else float(z_s)
    return stride, z


def _list_cap(manager, topk: int) -> int:
    """Maximum kept keys buffered per row in the global selection list."""
    return min(max(4 * topk, 8192), manager.max_seq_len)


def _pdl() -> bool:
    return os.environ.get(PDL_ENV, "1") != "0"


def _min_rows(env: str, auto: int) -> int:
    mode = os.environ.get(env, "auto")
    if mode == "auto":
        return auto
    if not mode.isdigit():
        raise ValueError(f"{env} must be 0, auto or a row count, got {mode}")
    return int(mode)


def _rope_mode() -> str:
    mode = os.environ.get(ROPE_ENV, "2")
    if mode not in ("0", "1", "2"):
        raise ValueError(f"{ROPE_ENV} must be 0, 1 or 2, got {mode}")
    return mode


def rope_enabled() -> bool:
    return _rope_mode() != "0"


def _rope_in_kernel(mla) -> bool:
    return _rope_mode() == "2" and getattr(mla.mqa, "indexer", None) is not None


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def bmm_fp8_q(mla, attn_metadata, rows: int) -> bool:
    """Whether the q-absorb BMM writes FP8 query latents directly into ``quant_q_buffer``."""
    min_rows = _min_rows(BMM_FP8Q_ENV, 1 if mla.num_heads_tp >= 128 else BMM_FP8Q_MIN_ROWS)
    return min_rows > 0 and rows >= min_rows and _rope_in_kernel(mla)


def bmm_fp8_q_tactic(rows: int) -> Tuple[bool, Tuple[int, int], Tuple[int, int]]:
    tile_rows = BMM_SMALL_TILE_ROWS if rows <= BMM_SMALL_TILE_ROWS else 128
    return False, (tile_rows, 128), (1, 1)


def bmm_fp8_q_run(mat_a: torch.Tensor, mat_b: torch.Tensor, output: torch.Tensor) -> None:
    """Run Blackwell BF16->FP8 q-absorb BMM via the standard TRT-LLM custom op runner."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

    ops._check_bf16_bmm_fp8out_args(output)
    runner = ops.CuteDSLBf16BlackwellBmmFp8OutRunner()
    runner([mat_a, mat_b, output], tactic=bmm_fp8_q_tactic(output.shape[1]))


def prep_rope(mla, attn_metadata, rows: int, mla_q, latent_cache) -> Optional[SimpleNamespace]:
    """Build folded MLA generation RoPE arguments for :mod:`floodgate_indexer_prep`."""
    md = attn_metadata
    min_rows = _min_rows(PREP_ROPE_ENV, PREP_ROPE_MIN_ROWS)
    heads = mla.num_heads_tp
    if min_rows == 0 or rows < min_rows or heads not in (64, 128) or not _rope_in_kernel(mla):
        return None
    mqa = mla.mqa
    manager = md.kv_cache_manager
    mqa._ensure_rope_table_size(md.max_seq_len)
    md._ensure_pool_view_cached()
    block_scale, block_offset = manager.get_primary_pool_page_index_params(
        mqa.get_local_layer_idx(md)
    )
    device = mla_q.device
    cap = 1 << (rows - 1).bit_length()
    key = (heads, cap, device)
    if key not in _prep_quant_q:
        _prep_quant_q[key] = torch.empty(
            cap, heads, mla.kv_lora_rank + mla.qk_rope_head_dim, dtype=torch.uint8, device=device
        )
    return SimpleNamespace(
        mla=mla,
        mla_q=mla_q,
        latent=latent_cache,
        cos_sin=mqa.rotary_cos_sin.view(-1, 2 * mla.qk_rope_head_dim),
        kv_lens=md.kv_lens_cuda_runtime[: md.num_seqs],
        block_table=md._cached_block_table_gen,
        pool=md._cached_pool_view.view(-1, mla.kv_lora_rank + mla.qk_rope_head_dim),
        block_scale=block_scale,
        block_offset=block_offset,
        tokens_per_block=manager.tokens_per_block,
        quant_q=_prep_quant_q[key][:rows],
        rows=rows,
        n=rows // md.num_generations,
    )


def prep_quant_q(mla, attn_metadata, rows: int) -> Optional[torch.Tensor]:
    """Return the pre-allocated FP8 query buffer whose RoPE slice was filled by indexer prep."""
    st = getattr(attn_metadata, "_floodgate_step", None)
    prepared = getattr(st, "prep_rope", None) if st is not None else None
    if prepared is None or prepared.mla is not mla or prepared.rows != rows:
        return None
    return prepared.quant_q


def rope(
    mla, attn_metadata, fused_q, q_pe, latent_cache, quant_q_buffer, cxx_rope, q_latent_fp8=False
) -> None:
    """Apply generation MLA RoPE + FP8 quantization + latent-KV append for Unfused V2."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.rope_quant_append import (
        RopeQuantAppendRunner,
    )

    md = attn_metadata
    st = _step_state(md)
    mqa = mla.mqa
    manager = md.kv_cache_manager
    mqa._ensure_rope_table_size(md.max_seq_len)
    if _rope_in_kernel(mla):
        prepared = st.prep_rope
        st.prep_rope = None
        rope_qkv = (
            prepared is None
            or prepared.mla is not mla
            or prepared.quant_q.data_ptr() != quant_q_buffer.data_ptr()
        )
        st.rope_inputs = None
        if rope_qkv or not q_latent_fp8:
            st.rope_inputs = (
                mla,
                (
                    fused_q,
                    q_pe,
                    latent_cache,
                    mqa.rotary_cos_sin.view(-1, 2 * mla.qk_rope_head_dim),
                    md.kv_lens_cuda_runtime[md.num_contexts : md.num_seqs],
                ),
                not q_latent_fp8,
                rope_qkv,
            )
        return
    assert not q_latent_fp8, "FP8 query latent BMM requires in-kernel RoPE on a selecting layer"
    md._ensure_pool_view_cached()
    tokens = fused_q.shape[0]
    n = tokens // md.num_generations
    block_scale, block_offset = manager.get_primary_pool_page_index_params(
        mqa.get_local_layer_idx(md)
    )
    pool = md._cached_pool_view.view(-1, mla.kv_lora_rank + mla.qk_rope_head_dim)
    kv_lens = md.kv_lens_cuda_runtime[md.num_contexts : md.num_seqs]
    RopeQuantAppendRunner.run(
        fused_q,
        q_pe,
        latent_cache,
        mqa.rotary_cos_sin,
        kv_lens,
        md._cached_block_table_gen,
        quant_q_buffer,
        pool,
        n,
        manager.tokens_per_block,
        block_scale,
        block_offset,
    )


def _wide_scan(md, rows_per_request: int, index_heads: Optional[int] = None) -> bool:
    mode = os.environ.get(SCAN_ROWS_ENV, "auto")
    if mode == "0" or rows_per_request != 4:
        return False
    index_heads = index_heads or _index_heads
    if index_heads is None or 4 * index_heads > 256:
        return False
    if mode == "4":
        return True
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
        and heads <= 128
        and heads % 16 == 0
        and mla.kv_lora_rank + mla.qk_rope_head_dim == 576
        and not getattr(md, "is_ragged_verify", False)
        and not getattr(md, "in_mtp_draft_loop", False)
        and not getattr(md, "skip_indexer_for_gen_reqs", False)
        and md.num_generations > 0
        and num_gen_tokens % md.num_generations == 0
        and md.kv_cache_manager.tokens_per_block in (32, 64)
    )


def _indexer_applies(indexer) -> bool:
    return (
        not indexer.use_fp4
        and indexer.compress_ratio == 1
        and indexer.head_dim == 128
        and indexer.n_heads % 4 == 0
        and indexer.n_heads <= 128
        and not indexer.top_k.needs_gvr_prior
    )


def applies(mla, attn_metadata, num_gen_tokens: int, indexer_intermediates=None) -> bool:
    """Whether ``mla`` runs this decode step via Floodgate Unfused V2."""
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
        and _indexer_applies(indexer)
    )
    if not ok and st is not None:
        st.selection = None
    return ok


def _scratch(rows: int, device, cap: int) -> Tuple[torch.Tensor, torch.Tensor]:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.v2_scan_fp8 import V2ScanRunner

    key = (1 << (rows - 1).bit_length(), cap, device)
    if key not in _buffers:
        _buffers[key] = V2ScanRunner.scratch(key[0], key[1], device)
    lists, states = _buffers[key]
    return lists[:rows], states[:rows]


def _scan_plans(md) -> Optional[dict]:
    if os.environ.get(SCAN_PLAN_ENV, "1") != "1":
        return None
    st = _step_state(md)
    if st.scan_plans is None:
        st.scan_plans = {}
    return st.scan_plans


def _row_lens(md, n: int) -> torch.Tensor:
    kv_lens = md.gen_indexer_kv_lens_cuda_runtime
    if n > 1:
        st = _step_state(md)
        if st.row_lens is None:
            per_req = md.gen_indexer_kv_lens_cuda_runtime[: md.num_generations]
            offsets = torch.arange(1 - n, 1, dtype=torch.int32, device=per_req.device)
            st.row_lens = (per_req[:, None] + offsets[None, :]).reshape(-1)
        kv_lens = st.row_lens
    return kv_lens


def indexer_prep_states(mla, attn_metadata, num_tokens: int) -> Optional[torch.Tensor]:
    """Return row-state scratch for :mod:`floodgate_indexer_prep` to clear on decode-only steps."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.v2_scan_fp8 import V2ScanRunner

    md = attn_metadata
    indexer = getattr(mla.mqa, "indexer", None)
    if (
        indexer is None
        or md.num_contexts != 0
        or num_tokens != md.num_tokens
        or not _step_applies(mla, md, num_tokens)
        or not _indexer_applies(indexer)
    ):
        return None
    cap = _list_cap(md.kv_cache_manager, indexer.index_topk)
    states = _scratch(num_tokens, torch.device("cuda", torch.cuda.current_device()), cap)[1]
    plans = _scan_plans(md)
    if plans is not None:
        manager = md.kv_cache_manager
        n = num_tokens // md.num_generations
        stride, _ = _policy(manager)
        idx_bt = md.indexer_k_cache_block_offsets[
            md.num_contexts : md.num_contexts + md.num_generations
        ]
        page = manager.get_indexer_k_cache_buffers(mla.layer_idx).shape[1]
        scan_rows = n if _wide_scan(md, n, indexer.n_heads) else 0
        V2ScanRunner.plan_scan(
            plans, _row_lens(md, n), num_tokens, idx_bt, page, n, scan_rows, stride
        )
    return states


def _vabs_weights(mla) -> Optional[SimpleNamespace]:
    if os.environ.get(VABS_ENV, "1") == "0":
        return None
    w = getattr(mla, "v_b_proj", None)
    w8 = scale = None
    if w is not None and w.dtype == torch.float8_e4m3fn:
        w8, scale = w, getattr(mla, "v_b_proj_scale", None)
        w = getattr(mla, "v_b_proj_dequant", None)
    if w is None or w.dtype != torch.bfloat16 or w.dim() != 3:
        return None
    if w.shape[1] % 128 != 0 or w.shape[2] != mla.kv_lora_rank:
        return None
    fp8 = (
        os.environ.get(VABS_FP8_ENV, "1") != "0"
        and w8 is not None
        and scale is not None
        and w8.is_contiguous()
        and scale.is_contiguous()
    )
    return SimpleNamespace(w=w, w8=w8 if fp8 else None, scale=scale if fp8 else None)


def v_absorb_applies(mla) -> bool:
    return _vabs_weights(mla) is not None


def _vabs_defer(rows: int) -> bool:
    return rows <= int(os.environ.get(VABS_DEFER_ROWS_ENV, str(VABS_DEFER_ROWS)))


def _vabs_fp8_fits(split, heads: int, v: int, sms: int) -> bool:
    attending = 2 * -(-split.rows * split.split_kv * split.slot_heads // 128)
    return attending + heads * (v // 128) <= sms


def v_absorb(mla, attn_metadata, latent: torch.Tensor, out: torch.Tensor) -> bool:
    """Run Floodgate V absorb (combining deferred split-KV partials when present)."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.v_absorb import VAbsorbRunner

    st = _step_state(attn_metadata)
    deferred = st.deferred_split
    st.deferred_split = None
    weights = _vabs_weights(mla)
    if weights is None:
        assert deferred is None, "deferred split-KV combine requires Floodgate V absorb"
        return False
    rows, heads, v = out.shape
    max_rows = int(os.environ.get(VABS_MAX_ROWS_ENV, str(VABS_MAX_ROWS)))
    if deferred is None:
        if rows > max_rows:
            return False
        VAbsorbRunner.run(out, w=weights.w, latent=latent.view(rows, heads, mla.kv_lora_rank), pdl=_pdl())
        return True
    split, target_ptr = deferred
    assert target_ptr == latent.data_ptr() and split.rows == rows
    w8, scale = weights.w8, weights.scale
    if w8 is not None and not _vabs_fp8_fits(split, heads, v, _sm_count(out.device.index)):
        w8 = scale = None
    VAbsorbRunner.run(
        out, w=weights.w, w8=w8, w_scale=scale, workspace=split.workspace,
        split_kv=split.split_kv, lse_off=split.lse_off, slot_heads=split.slot_heads, pdl=_pdl(),
    )  # fmt: skip
    return True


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
    scan_plans,
    block_scale: int,
    block_offset: int,
    rope_inputs,
    rope_latent: bool,
    rope_qkv: bool,
    max_len: int,
) -> FloodgateSelection:
    """Kernel 1: V2 sampled threshold selection producing a :class:`FloodgateSelection`."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.v2_scan_fp8 import V2ScanRunner

    logger.info_once(
        f"Floodgate Unfused V2 decode: scan_only + varlen_sparse_mla (1/{stride}, z={z}), {rows} rows",
        key=f"floodgate_unfused_v2_decode_{rows}_{scan_rows}_{pair_rows}",
    )
    V2ScanRunner.run(
        q, pool, md._cached_block_table_gen, idx_q, idx_w, None, idx_kv, idx_bt, kv_lens, out,
        mla.softmax_scale, lists.shape[1], lists=lists, states=states, sample_stride=stride,
        topk=topk, mla_block_scale=block_scale, mla_block_offset=block_offset,
        rows_per_request=n, states_cleared=True, pdl=_pdl(), sample_z=z, row_cluster_pairs=0,
        pair_rows=pair_rows, scan_rows=scan_rows, scan_plan_cache=scan_plans, scan_only=True,
        umma_ptx=True, rope=rope_inputs, rope_latent=rope_latent, rope_qkv=rope_qkv,
        max_row_len=max_len, split_combine_defer=False,
    )  # fmt: skip
    att_scan_rows = V2ScanRunner.scan_query_rows(n, scan_rows, stride)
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
        attend_q_early=(rope_inputs is None),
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
    defer: bool,
    attend_epoch: int = 0,
    attend_q_early: Optional[bool] = None,
) -> None:
    """Kernel 2: temporary variable-K FP8 sparse MLA decode attention over :class:`FloodgateSelection`.

    Drop-in replacement seam: once production ``trtllm-gen`` sparse MLA supports variable per-row
    ``selection.kept_counts_view`` and ``selection.k_cap`` stride, this call can be swapped directly
    without changing Kernel 1 (:func:`run_scan_only`).
    """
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
        attend_epoch=attend_epoch, umma_ptx=True, split_combine_defer=defer,
    )  # fmt: skip


def run(
    mla,
    attn_metadata,
    indexer_intermediates,
    quant_q_buffer: torch.Tensor,
    *,
    v_absorb_next: bool = False,
) -> torch.Tensor:
    """Execute Floodgate Unfused V2 decode for a selecting or shared DSA MLA layer."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import (
        rescale_fp8_tokens,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.v2_scan_fp8 import V2ScanRunner
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeRunner,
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
    defer = bool(v_absorb_next and _vabs_defer(rows))

    if mqa.indexer is None:
        sel: FloodgateSelection = st.selection
        assert sel is not None and sel.rows == rows and sel.block_scale == block_scale
        shift = (block_offset - sel.block_offset) * manager.tokens_per_block
        assert shift >= 0, "shared layer must follow its selecting layer in the KV pool"
        sel.attends += 1
        # Shared layers run RopeQuantAppendRunner right before attend_only, so wait for PDL before reading Q.
        run_attend_only(
            mla, md, q, pool[shift:], out, sel, defer=defer, attend_epoch=sel.attends,
            attend_q_early=False,
        )
        split = VarlenSparseMlaDecodeRunner.deferred_split
        st.deferred_split = (split, out.data_ptr()) if split is not None else None
        return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)

    indexer = mqa.indexer
    stride, z = _policy(manager)
    topk = indexer.index_topk
    cap = _list_cap(manager, topk)
    lists, states = _scratch(rows, q.device, cap)

    prep_saved = st.rescaled
    st.rescaled = None
    if (
        prep_saved is not None
        and prep_saved.layer_idx == getattr(indexer, "layer_idx", 0)
        and prep_saved.states.data_ptr() == states.data_ptr()
        and prep_saved.tokens == rows
    ):
        idx_q, idx_w = prep_saved.q, prep_saved.w
    else:
        q_fp8, _, _, weights, _ = indexer_intermediates
        start = md.num_ctx_tokens
        idx_q, idx_w = rescale_fp8_tokens(
            q_fp8[start : start + rows].contiguous(),
            weights[start : start + rows],
            w_dtype=torch.float16,
            clear=states,
            pdl=_pdl(),
        )

    idx_kv = manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    idx_bt = md.indexer_k_cache_block_offsets[
        md.num_contexts : md.num_contexts + md.num_generations
    ]
    kv_lens = _row_lens(md, n)
    scan_rows = n if _wide_scan(md, n, indexer.n_heads) else 0
    pair_mode = os.environ.get(PAIR_ROWS_ENV, "auto")
    pair_rows = (
        pair_mode != "0"
        and n >= 2
        and mla.num_heads_tp <= 64
        and V2ScanRunner.default_pair_rows(mla.num_heads_tp, n, scan_rows, stride)
    )
    rope_saved = st.rope_inputs
    st.rope_inputs = None
    if rope_saved is not None and rope_saved[0] is mla:
        _, rope_inputs, rope_latent, rope_qkv = rope_saved
    else:
        rope_inputs, rope_latent, rope_qkv = None, False, False

    max_len = min(
        idx_bt.shape[1] * idx_kv.shape[1],
        getattr(md, "cuda_graph_seq_len_limit", None) or manager.max_seq_len,
    )
    sel = run_scan_only(
        mla, md, q, pool, idx_q, idx_w, idx_kv, idx_bt, kv_lens, out, lists, states,
        rows=rows, n=n, topk=topk, stride=stride, z=z, scan_rows=scan_rows,
        pair_rows=pair_rows, scan_plans=_scan_plans(md), block_scale=block_scale,
        block_offset=block_offset, rope_inputs=rope_inputs, rope_latent=rope_latent,
        rope_qkv=rope_qkv, max_len=max_len,
    )
    st.selection = sel
    run_attend_only(mla, md, q, pool, out, sel, defer=defer, attend_epoch=0)
    split = VarlenSparseMlaDecodeRunner.deferred_split
    st.deferred_split = (split, out.data_ptr()) if split is not None else None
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
    """Self-contained DSA decode generation forward (zero modifications to shared ``mla.py``)."""
    from tensorrt_llm._torch.attention.mla import fp8_block_scaling_bmm_out

    num_tokens = q.shape[0]
    q_nope, q_pe = q.view([-1, mla.num_heads_tp, mla.qk_head_dim]).split(
        [mla.qk_nope_head_dim, mla.qk_rope_head_dim], dim=-1
    )
    use_rope = rope_enabled()
    quant_q_buffer = prep_quant_q(mla, attn_metadata, num_tokens) if use_rope else None
    if quant_q_buffer is None:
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
    k_b_proj_trans_bf16 = (
        mla.k_b_proj_trans
        if mla.k_b_proj_trans.dtype == torch.bfloat16
        else getattr(mla, "k_b_proj_trans_dequant", None)
    )
    q_latent_fp8 = (
        use_rope
        and k_b_proj_trans_bf16 is not None
        and bmm_fp8_q(mla, attn_metadata, num_tokens)
    )

    def _run_rope():
        if use_rope:
            rope(
                mla,
                attn_metadata,
                fused_q,
                q_pe,
                latent_cache,
                quant_q_buffer,
                None,
                q_latent_fp8=q_latent_fp8,
            )
        else:
            num_seqs = attn_metadata.num_seqs
            cu_q = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
            cu_kv = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
            sched = torch.empty(1, dtype=torch.uint32, device=q.device)
            bmm1_s = torch.empty(2, dtype=torch.float32, device=q.device)
            bmm2_s = torch.empty(1, dtype=torch.float32, device=q.device)
            mla.mqa.mla_rope_generation(
                fused_q, q_pe, latent_cache, attn_metadata, cu_q, cu_kv, sched, bmm1_s, bmm2_s,
                quant_q_buffer,
            )  # fmt: skip

    rope_stream = mla.aux_stream
    if q_latent_fp8:
        bmm_fp8_q_run(
            q_nope.transpose(0, 1),
            k_b_proj_trans_bf16,
            quant_q_buffer.view(torch.float8_e4m3fn)[..., : mla.kv_lora_rank].transpose(0, 1),
        )
        _run_rope()
    elif mla.k_b_proj_trans.dtype == torch.bfloat16:
        q_nope_out = fused_q[..., : mla.kv_lora_rank].transpose(0, 1)
        maybe_execute_in_parallel(
            lambda: mla._bmm_bf16_out(
                q_nope.transpose(0, 1),
                mla.k_b_proj_trans,
                mla.k_b_proj_trans.transpose(1, 2),
                q_nope_out,
                mla._locality_domain_k_b_proj_trans_shards,
            ),
            _run_rope,
            mla.ln_events[0],
            mla.ln_events[1],
            rope_stream,
        )
    else:
        q_nope_out = fused_q[..., : mla.kv_lora_rank].transpose(0, 1)
        maybe_execute_in_parallel(
            lambda: fp8_block_scaling_bmm_out(
                q_nope,
                mla.k_b_proj_trans,
                mla.k_b_proj_trans_scale,
                q_nope_out,
                mla.k_b_proj_trans_dequant,
                mla.use_cute_dsl_blockscaling_bmm,
            ),
            _run_rope,
            mla.ln_events[0],
            mla.ln_events[1],
            rope_stream,
        )

    vabs = v_absorb_applies(mla)
    attn_out_latent = run(
        mla, attn_metadata, indexer_intermediates, quant_q_buffer, v_absorb_next=vabs
    )
    fused_q = None
    attn_out_latent = attn_out_latent.view([-1, mla.num_heads_tp_cp, mla.kv_lora_rank])
    attn_output = output.view([num_tokens, mla.num_heads_tp_cp, mla.v_head_dim])

    if vabs and v_absorb(mla, attn_metadata, attn_out_latent, attn_output):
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
    "FloodgateSelection",
    "UNFUSED_V2_ENV",
    "applies",
    "bmm_fp8_q",
    "bmm_fp8_q_run",
    "enabled",
    "forward_generation",
    "indexer_prep_states",
    "prep_quant_q",
    "prep_rope",
    "register_layer",
    "rope",
    "rope_enabled",
    "run",
    "run_attend_only",
    "run_scan_only",
    "v_absorb",
    "v_absorb_applies",
]
