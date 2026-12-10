# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import math
from types import SimpleNamespace
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import nvvm
from cutlass.cute.arch import Arch
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import BaseDSL
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..mla.mla_helpers import (
    LOG2_E,
    MAX_SPLITS,
    MLAStaticTileScheduler,
    MLAStaticTileSchedulerParams,
    WorkTileInfo,
    ceil_div,
    compute_q_tile_layout,
    create_mla_static_tile_scheduler,
    create_mla_static_tile_scheduler_params,
    get_variable_query_tile_info,
)
from .cp_async import (
    bulk_copy_s2s,
    cp_async_16_zfill,
    map_shared_rank,
    st_async_v1_f32,
    st_async_v4_b32,
    st_global_v8_b32,
    st_shared_v4_b32,
)
from .tile_trace import clock_lo, st_global_u32
from .umma_issue import umma_2cta_f8


class _SplitFastestTileScheduler(MLAStaticTileScheduler):
    """Persistent scheduler whose work order is (pair CTA, split, q tile, batch): the pairs of a
    launched cluster take the splits of one row (``cluster_combine``)."""

    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        is_valid = self.current_work_linear_idx < self.num_blocks
        v_idx = self.current_work_linear_idx % 2
        rest, split_idx = divmod(self.current_work_linear_idx // 2, self.params.split_kv_fdd)
        rest, s_idx = divmod(rest, self.params.problem_shape_s_fdd)
        _, b_idx = divmod(rest, self.params.problem_shape_b_fdd)
        return WorkTileInfo((v_idx, s_idx, b_idx, split_idx), is_valid)

    def __new_from_mlir_values__(self, values):
        obj = super().__new_from_mlir_values__(values)
        obj.__class__ = _SplitFastestTileScheduler
        return obj


"""
A Multi-Head Latent Attention (MLA) example using fp8 inputs for NVIDIA Blackwell SM100 using CUTE DSL

This example demonstrates an implementation of inference of multi-head latent attention using a TMA + Blackwell
SM100 TensorCore warp-specialized persistent kernel. The implementation integrates the (Qc + Qr)*(Kc + Kr)^T
matrix multiplication, softmax normalization, and softmax((Qc + Qr)*(Kc + Kr)^T)*Vc into a single kernel.
The kernel provides support for page table storage and variable-length KV cache sequences. It implements KV splitting
functionality to minimize latency when processing long KV sequences.

The kernel implements key optimizations including:
- Warp specialization for different computation phases (load, MMA, softmax, correction, epilogue)
- Pipeline stages between different warps for overlapping computation and memory access
- Support for different precision data types
- Two sub-kernels (split KV kernel and reduction kernel) that enable split KV processing

To run this example:

.. code-block:: bash

    python examples/blackwell/mla_fp8.py                                 \
      --batch_size 4 --latent_dim 512 --rope_dim 64                      \
      --num_heads 128 --seq_len_q 1 --seq_len_k 1024                     \
      --in_dtype Float8E4M3FN --out_dtype Float8E4M3FN                   \
      --acc_dtype Float32 --lse_dtype Float32                            \
      --is_var_seq --is_var_split_kv                                     \
      --is_persistent

The above example runs Multi-Head Latent Attention (MLA) with the following configuration:
- Batch size: 4
- Sequence length of Q: 1
- Sequence length of K: 1024
- Latent dimension: 512
- RoPE dimension: 64
- Number of heads: 128
- Data types: Float8E4M3FN (input), Float8E4M3FN (output), Float32 (accumulation and LSE)

It utilizes page table storage for the KV cache and enables both variable-length KV cache sequences
and variable split KV processing with persistent scheduling.

To collect performance with NCU profiler:

.. code-block:: bash

    ncu python examples/blackwell/mla_fp8.py                             \
      --batch_size 4 --latent_dim 512 --rope_dim 64                      \
      --num_heads 128 --seq_len_q 1 --seq_len_k 1024                     \
      --in_dtype Float8E4M3FN --out_dtype Float8E4M3FN                   \
      --acc_dtype Float32 --lse_dtype Float32                            \
      --is_var_seq --is_var_split_kv                                     \
      --is_persistent --warmup_iterations 3                              \
      --iterations 10 --skip_ref_check

Constraints for this example:
* Data type requirements:
  - Input/output: Float8E4M3FN
  - Accumulation and LSE: Float32
* Fixed architecture parameters:
  - Number of attention heads: 128
  - Latent dimension: 512
  - RoPE dimension: 64
* Input query modes should be (NumHeads, LatentDim/RopeDim, SeqLenQ, BatchSize)
* Input kv latent/rope modes should be (SeqLenK, LatentDim/RopeDim, BatchSize)
* Query sequence length must be 1-4
* Only supports 2-CTA instructions
* Variable sequence length requires page table storage enabled
"""


class FloodgateSparseMlaDecodeFP8:
    """Sparse MLA decode over a per-token list of selected KV-pool rows (FP8 Q/KV).

    Derived from the CuTe DSL FP8 MLA decode kernel (``attention/mla/mla_decode_fp8.py``):
    every query token is its own batch entry (``seq_len_q == 1``), ``cache_seqs[t]`` is the
    number of selected keys of token t, and ``sel_idx[:, t]`` lists their global rows in the
    KV pool viewed as ``[rows, latent_dim + rope_dim]``.

    The K loader warp copies the selected rows with per-lane 16-byte ``cp.async`` straight into
    the swizzled MMA operand layout (four rows per warp instruction, one address computation per
    lane for all four 128-column chunks of a row); padded entries (``-1``) are zero filled and
    masked by the last-tile K bound. V is not read from
    global memory again: every 64-key x 128-dim V block a CTA needs is byte-identical to a K
    latent block of itself or of its peer, so the V warp assembles each V stage with DSMEM bulk
    copies once the K tile has landed. Each CTA's K / V stages complete on its own full barrier;
    in the peer CTA the otherwise idle MMA warps forward that completion to the leader, whose
    MMA warps wait for both halves. A K stage is free once the QK MMA has read it and the V
    stages of both CTAs (the destinations of the copies out of it) have landed. MMA, softmax,
    correction, split-KV and reduction are unchanged.
    """

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        lse_dtype: Type[cutlass.Numeric],
        mma_qk_tiler_mn: Tuple[int, int],
        mma_pv_tiler_mn: Tuple[int, int],
        max_active_clusters: int,
        page_size: int,
        skip_correction_threshold: float,
        is_persistent: bool,
        is_var_seq: bool,
        is_var_split_kv: bool,
        is_var_q: bool = False,
        num_heads: int = 128,
        seq_len_q: int = 1,
        reducer_d_tiles: int = 1,
        reducer_max_splits: int = MAX_SPLITS,
        emit_softmax_stats: bool = False,
        load_k_stage: int = 3,
        load_v_stage: int = 2,
        reg_nums: tuple = (152, 152, 56),
        cluster_pairs: int = 1,
        cluster_combine: bool = False,
        umma_ptx: bool = False,
        p_exp_offset: float = 0.0,
    ):
        """Initializes the configuration for a Blackwell Multi-Head Latent Attention (MLA) kernel.

        :param acc_dtype: Data type for accumulation S and O
        :type acc_dtype: Type[cutlass.Numeric]
        :param lse_dtype: Data type for output LSE
        :type lse_dtype: Type[cutlass.Numeric]
        :param mma_s_tiler: The (H, K) tile shape of the MMA instruction for S
        :type mma_s_tiler: Tuple[int, int]
        :param mma_p_tiler: The (H, D) tile shape of the MMA instruction for P
        :type mma_p_tiler: Tuple[int, int]
        :param max_active_clusters: Maximum number of active clusters
        :type max_active_clusters: int
        :param page_size: The page size
        :type page_size: int
        :param skip_correction_threshold: Threshold to skip correction
        :type skip_correction_threshold: float
        :param is_persistent: Whether to use persistent kernel mode
        :type is_persistent: bool
        :param is_var_seq: Whether to use variable sequence length
        :type is_var_seq: bool
        :param is_var_split_kv: Whether to use variable split KV
        :type is_var_split_kv: bool
        :param is_var_q: Whether query tensors use compact variable-length
            storage described by ``cum_seq_lens_q``.
        :type is_var_q: bool
        :param num_heads: Number of attention heads. Defines the flattened
            ``(query_token, head)`` row geometry and division-free causal mask.
        :type num_heads: int
        :param seq_len_q: Fixed query length, or the per-request query-length
            capacity when ``is_var_q`` is enabled. Combined with ``num_heads``
            to define the scheduler's flattened query-row extent.
        :type seq_len_q: int
        :param reducer_d_tiles: Number of independent D bands reduced per row.
        :type reducer_d_tiles: int
        :param reducer_max_splits: Compile-time reducer capacity. Direct users
            retain the generic 256-split capacity by default; callers choosing
            a smaller specialization must cap runtime split-KV accordingly.
        :type reducer_max_splits: int
        :param emit_softmax_stats: Whether to fuse Helix softmax-statistics
            stores into the attention epilogue.
        :type emit_softmax_stats: bool
        :param load_k_stage: Depth of the K tile ring.
        :type load_k_stage: int
        :param load_v_stage: Depth of the V tile ring.
        :type load_v_stage: int
        :param reg_nums: Registers per thread of the softmax, correction and other warps.
        :type reg_nums: tuple
        :param cluster_pairs: CTA pairs per launched cluster. Each pair works on its own tiles as
            with 2-CTA clusters; the pipelines see the cluster as (2, 1, pairs), so the pairs sit
            on the K mode, which no multicast mask spans. Requires the persistent scheduler.
        :type cluster_pairs: int
        :param cluster_combine: The pairs of a cluster take the ``cluster_pairs`` splits of one row
            and combine them in the cluster (no workspace, no reduction kernel): each CTA sends
            its heads' log-sum-exp to the CTAs of its parity, then its output rescaled to the
            row's log-sum-exp, in bf16, to the CTA owning each 1 / pairs of the latent dims, which
            sums the slices and stores them. The incoming slices land in the K ring, free once a
            CTA has sent its log-sum-exp. Requires ``split_kv == cluster_pairs`` and one unit
            per pair (rows x pairs within one wave).
        :type cluster_combine: bool
        :param umma_ptx: Issue each tile's QK and PV MMAs as single PTX blocks (shared-memory
            descriptors built once, immediate offsets) instead of one ``cute.gemm`` per MMA.
        :type umma_ptx: bool
        :param p_exp_offset: log2 offset of the softmax's P: a row's running max maps to
            ``2 ** p_exp_offset`` rather than 1, so small P keep more of their value in FP8 (the
            row sum and the LSE take it out). With lazy rescale P reaches
            ``2 ** (p_exp_offset + threshold)``, which must stay within FP8's 448.
        :type p_exp_offset: float
        """

        self.latent_dim = 512
        self.rope_dim = 64
        self.acc_dtype = acc_dtype
        self.lse_dtype = lse_dtype
        self.mma_qk_tiler_mn = mma_qk_tiler_mn
        self.mma_pv_tiler_mn = mma_pv_tiler_mn
        self.max_active_clusters = max_active_clusters
        self.skip_correction_threshold = skip_correction_threshold
        self.is_persistent = is_persistent
        self.page_size = page_size
        self.is_var_seq = is_var_seq
        self.is_var_split_kv = is_var_split_kv
        self.is_var_q = is_var_q
        if not 1 <= reducer_max_splits <= MAX_SPLITS:
            raise ValueError(
                f"reducer_max_splits must be in [1, {MAX_SPLITS}], got {reducer_max_splits}"
            )
        if is_var_split_kv and reducer_max_splits != MAX_SPLITS:
            raise ValueError(
                "variable split-KV requires the generic reducer capacity "
                f"of {MAX_SPLITS}, got {reducer_max_splits}"
            )
        self.reducer_max_splits = reducer_max_splits
        # ``seq_len_q`` is the compile-time query capacity.  Fixed-query
        # specializations use it as the request length; variable-query
        # specializations obtain each request's actual length from its indptr.
        # Both flatten (query token, head) into the same physical M128 mode.
        self.num_heads = num_heads
        self.seq_len_q = seq_len_q
        self.emit_softmax_stats = emit_softmax_stats
        self.k_stages = load_k_stage
        self.v_stages = load_v_stage
        # Subclasses that feed K from selected-key lists filled while the kernel runs mask every
        # tile with the lists' counts (see _list_bound) instead of the K bound.
        self.list_mask = False
        # Debug: SM-clock stamps of one CTA's per-tile events (``_tile_stamp``; CTA
        # ``trace_cta``) at ``common_params.tile_trace`` (a subclass that provides the buffer sets
        # these).
        self.trace_tiles = False
        self.trace_cta = 0
        # ... and its extension events (``_tile_stamp`` with ``ext``: each role's wait starts), in
        # a second 64 x 32 word block ``TILE_TRACE_EXT_WORDS`` words past the first.
        self.trace_tiles_ext = False
        # Warps whose cp.async arrivals complete a K stage (a subclass whose V warp copies half
        # of every K tile sets 2).
        self.k_loader_warps = 1
        # V stages written by cp.async (a subclass whose V warp gathers V from global memory)
        # instead of bulk copies: the PV MMA then orders them into the async proxy.
        self.v_gather = False
        # K stages that also hold their tile's V (a subclass whose V warp completes each K stage
        # in place with the peer's V blocks): the QK MMA's commit then marks the stage's QK done
        # (on the V pipeline's empty barrier), and the PV MMA reads V from the K stage, ordered
        # into the async proxy, and its commit frees the K stage.
        self.kv_inplace = False
        # Masks every tile's scores by per-key bits (a subclass's row pairs, _pair_keep_words).
        self.pair_mask = False
        # With pair_mask: the list bound goes into the keep words once per tile, and each score
        # tests one bit (``_mask_pair``).
        self.pair_mask_fold = False
        # Issues each tile's QK and PV MMAs as single PTX blocks (umma_issue.umma_2cta_f8) instead
        # of one cute.gemm per MMA: through cute.gemm each MMA costs ~90 cycles of issue in the
        # MMA warps, about three times its execution (see _mma_qk_ptx).
        self.umma_ptx = umma_ptx
        self.p_exp_offset = p_exp_offset
        # One softmax warpgroup (the first) takes every K tile of a unit, in order
        # (``_compute_one``); the second takes none. A subclass sets it.
        self.one_softmax = False
        # The P pipeline's stages start at this stage of the P buffer (a subclass that keeps
        # other data in the buffer's first stages sets it).
        self.p_stage_base = 0
        # The attention roles' tile loops end on the K loader's tile descriptors instead of a
        # tile count known at the unit's start (``_tile_desc``, ``_tiles_left``). A subclass
        # sets it and provides the descriptors.
        self.tile_desc = False
        # (``concurrent``, a subclass's: a unit's tiles before its last may have short halves.)
        self.concurrent = False
        (
            self.total_q_rows,
            self.num_q_tiles,
            self.tail_q_rows,
        ) = compute_q_tile_layout(num_heads, seq_len_q, mma_qk_tiler_mn[0])
        self.cluster_shape_mnk = (2, 1, 1)
        assert cluster_pairs in (1, 2, 4, 8) and (cluster_pairs == 1 or is_persistent)
        self.cluster_pairs = cluster_pairs
        assert not cluster_combine or cluster_pairs > 1
        self.cluster_combine = cluster_combine
        self.launch_cluster_mnk = (2 * cluster_pairs, 1, 1)
        self.use_2cta_instrs = True
        # When using 2 CTAs with m=128: warps 0-1 handle accumulation for first half [0, n/2),
        # while warps 2-3 handle accumulation for second half [n/2, n)
        self.warps_in_n = 2
        self.num_compute_warps = 4
        self.threads_per_warp = 32
        if reducer_d_tiles not in (1, 2, 4):
            raise ValueError(f"unsupported reducer_d_tiles={reducer_d_tiles}")
        self.reducer_d_tiles = reducer_d_tiles
        # The reduction kernel is a programmatic dependent launch: it waits for the main grid at
        # its start (a subclass that launches it so sets this).
        self.reducer_after_primary = False
        self.reducer_d_tile = self.latent_dim // reducer_d_tiles
        mma_qk_tiler_k = self.rope_dim * 2
        self.mma_qk_tiler = (
            self.mma_qk_tiler_mn[0],
            self.mma_qk_tiler_mn[1],
            mma_qk_tiler_k,
        )
        self.mma_qk_rope_tiler = (
            self.mma_qk_tiler_mn[0],
            self.mma_qk_tiler_mn[1],
            self.rope_dim,
        )
        self.mma_pv_tiler = (
            self.mma_pv_tiler_mn[0],
            self.mma_pv_tiler_mn[1],
            self.mma_qk_tiler[1] * self.mma_qk_tiler[2] // self.mma_pv_tiler_mn[1],
        )
        self.iterations_qk_latent = self.latent_dim // self.mma_qk_tiler[2]
        self.iterations_qk_rope = 1
        self.iterations_qk = self.iterations_qk_latent + self.iterations_qk_rope
        self.iterations_pv_k = self.mma_qk_tiler[1] // self.mma_pv_tiler[2]
        self.iterations_pv_n = self.latent_dim // self.mma_pv_tiler[1]

        # Set specialized warp ids
        self.compute_warp_ids = (0, 1, 2, 3)
        self.correction_warp_ids = (4, 5, 6, 7)
        self.mma_qk_warp_id = 8
        self.load_tma_k_warp_id = 9
        self.load_tma_v_warp_id = 10
        self.mma_pv_warp_id = 11
        self.second_compute_warp_ids = (12, 13, 14, 15)
        self.num_total_compute_warps = self.num_compute_warps + len(self.second_compute_warp_ids)
        self.threads_per_cta = self.threads_per_warp * len(
            (
                self.mma_qk_warp_id,
                self.load_tma_k_warp_id,
                self.load_tma_v_warp_id,
                *self.compute_warp_ids,
                *self.second_compute_warp_ids,
                *self.correction_warp_ids,
                self.mma_pv_warp_id,
            )
        )

        # register settings
        self.softmax_reg_num, self.correction_reg_num, self.other_reg_num = reg_nums
        # Named barriers
        # tmem_ptr_sync_bar: mma_qk(1) + mma_pv(1) + 8 compute + 4 correction = 14 warps * 32
        self.tmem_ptr_sync_bar = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=(
                self.threads_per_warp * 2  # mma_qk + mma_pv
                + self.threads_per_warp * self.num_total_compute_warps  # 8 compute
                + self.threads_per_warp * self.num_compute_warps  # 4 correction
            ),
        )
        # softmax_exchange covers BOTH compute groups (8 warps) for cross-group
        # row_max / row_sum merge.
        self.softmax_exchange_sync_bar_0 = pipeline.NamedBarrier(
            barrier_id=2, num_threads=(self.threads_per_warp * self.num_compute_warps)
        )
        self.softmax_exchange_sync_bar_1 = pipeline.NamedBarrier(
            barrier_id=3, num_threads=(self.threads_per_warp * self.num_compute_warps)
        )
        self.epilogue_exchange_sync_bar = pipeline.NamedBarrier(
            barrier_id=4, num_threads=(self.threads_per_warp * self.num_compute_warps)
        )
        # Pingpong order barriers (OrderedSequenceBarrier<1,2> pattern). Each
        # group waits on its own bar via arrive_and_wait (= bar.sync); the OTHER
        # group signals via split-phase .arrive() (non-blocking). num_threads
        # MUST cover both groups (256 = wait-side 128 + signal-side 128) so the
        # bar releases only after BOTH have arrived - that's the cross-group
        # serialization that gives the TMEM peer-read its happens-before.
        # Init-phase trick: g1 pre-arrives bar_0 once at warp setup so g0's
        # first arrive_and_wait completes without waiting for g1's loop arrive.
        self.softmax_order_bar_0 = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=(self.threads_per_warp * self.num_total_compute_warps),
        )
        self.softmax_order_bar_1 = pipeline.NamedBarrier(
            barrier_id=6,
            num_threads=(self.threads_per_warp * self.num_total_compute_warps),
        )
        self.softmax_warps_initial_sync_bar = pipeline.NamedBarrier(
            barrier_id=7,
            num_threads=(self.threads_per_warp * self.num_total_compute_warps),
        )
        # Init seed for TMEM corr (row_max, row_sum). load_other_group_metadata
        # reads peer's prev-tile metadata; the first tile of each group needs a
        # valid "no prev yet" seed: row_max = -inf, row_sum = 0 form the online
        # softmax identity (fmax(x, -inf) = x; running_sum * 1 + s = s).
        self.init_row_max = -float("inf")
        # TMEM corr stage: 4 32-bit cols (row_sum, row_max, corr, no_corr).
        self.tmem_corr_stage_cols = 4

    def _setup_attributes(self):
        """Set up configurations and parameters for the MLA kernel operation.

        This method initializes and configures various attributes required for the
        execution of the multi-head latent attention kernel, mainly about the pipeline stages:

        - Sets up staging parameters for Q, K, V inputs and accumulator data
        - Configures pipeline stages for softmax, correction, and epilogue operations
        """

        self.load_q_stage = 1
        self.load_k_stage = self.k_stages
        self.load_v_stage = self.v_stages
        self.mma_s_stage = 2
        self.p_mma_stage = 2
        self.p_cor_stage = 2
        self.mma_o_stage = 2

        self.tmem_o_offset = self.mma_s_stage * self.mma_qk_tiler[1] // self.warps_in_n
        self.correction_factor_offset = self.tmem_o_offset + self.latent_dim // self.warps_in_n

    @cute.jit
    def __call__(
        self,
        q_latent: cute.Tensor,
        q_rope: cute.Tensor,
        kv_pool: cute.Tensor,
        sel_idx: cute.Tensor,
        o: cute.Tensor,
        lse: cute.Tensor,
        workspace: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: Optional[cute.Tensor],
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: Optional[cute.Tensor],
        softmax_scale: cutlass.Float32,
        output_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self._run(
            q_latent,
            q_rope,
            kv_pool,
            sel_idx,
            o,
            lse,
            None,
            workspace,
            split_kv,
            cache_seqs,
            kv_bounds,
            cum_seq_lens_q,
            block_split_kvs,
            softmax_scale,
            output_scale,
            stream,
        )

    @cute.jit
    def run_with_softmax_stats(
        self,
        q_latent: cute.Tensor,
        q_rope: cute.Tensor,
        kv_pool: cute.Tensor,
        sel_idx: cute.Tensor,
        o: cute.Tensor,
        lse: cute.Tensor,
        softmax_stats: cute.Tensor,
        workspace: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: Optional[cute.Tensor],
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: Optional[cute.Tensor],
        softmax_scale: cutlass.Float32,
        output_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self._run(
            q_latent,
            q_rope,
            kv_pool,
            sel_idx,
            o,
            lse,
            softmax_stats,
            workspace,
            split_kv,
            cache_seqs,
            kv_bounds,
            cum_seq_lens_q,
            block_split_kvs,
            softmax_scale,
            output_scale,
            stream,
        )

    @cute.jit
    def _run(
        self,
        q_latent: cute.Tensor,
        q_rope: cute.Tensor,
        kv_pool: cute.Tensor,
        sel_idx: cute.Tensor,
        o: cute.Tensor,
        lse: cute.Tensor,
        softmax_stats: Optional[cute.Tensor],
        workspace: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: Optional[cute.Tensor],
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: Optional[cute.Tensor],
        softmax_scale: cutlass.Float32,
        output_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        """Execute the Multi-Head Latent Attention operation on the provided tensors.

        The method handles:
        1. Initialization of workspace for temporary split KV buffers
        2. Validation of tensor data types
        3. Initialization of hardware-specific parameters and memory layouts
        4. Configuration of TMA (Tensor Memory Access) operations
        5. Grid and work scheduling computation
        6. Kernel launch(split KV kernel and reduction kernel) with appropriate parameters

        :param q_latent: Fixed-Q query with shape
            [num_head, latent_dim, seq_len_q, batch_size], or compact variable-Q
            query with shape [num_head, latent_dim, total_q].
        :type q_latent: cute.Tensor
        :param q_rope: Fixed-Q query RoPE with shape
            [num_head, rope_dim, seq_len_q, batch_size], or compact variable-Q
            query RoPE with shape [num_head, rope_dim, total_q].
        :type q_rope: cute.Tensor
        :param c_latent: The key tensor with shape [seq_len_k, latent_dim, batch_size]
        :type c_latent: cute.Tensor
        :param c_rope: The key RoPE tensor with shape [seq_len_k, rope_dim, batch_size]
        :type c_rope: cute.Tensor
        :param page_table: The page table tensor with shape [page_count, batch_size]
        :type page_table: cute.Tensor
        :param o: Fixed-Q output with shape
            [num_head, latent_dim, seq_len_q, batch_size], or compact variable-Q
            output with shape [num_head, latent_dim, total_q].
        :type o: cute.Tensor
        :param lse: Fixed-Q LSE with shape
            [num_head, seq_len_q, batch_size], or compact variable-Q LSE with
            shape [num_head, total_q].
        :type lse: cute.Tensor
        :param softmax_stats: Optional Helix softmax statistics tensor. Fixed-Q
            uses [num_head, seq_len_q, batch_size, 2]; compact variable-Q uses
            [num_head, total_q, 2].
        :type softmax_stats: cute.Tensor
        :param workspace: The workspace tensor with 1-d shape prepared for acc_o and acc_lse
        :type workspace: cute.Tensor
        :param split_kv: The scalar factor for split KV
        :type split_kv: cutlass.Int32
        :param cache_seqs: The cache sequences tensor with shape [batch_size]
        :type cache_seqs: cute.Tensor
        :param kv_bounds: Optional int32 per-query local KV bounds for Helix,
            shaped [batch_size * seq_len_q], or [total_q] for compact Q.
            Each bound lies in [max(0, K - q_len), K].
        :type kv_bounds: Optional[cute.Tensor]
        :param cum_seq_lens_q: Query indptr with shape [batch_size + 1] for
            compact variable-Q tensors; unused for fixed Q.
        :type cum_seq_lens_q: cute.Tensor
        :param block_split_kvs: The block split KV tensor with shape [batch_size]
        :type block_split_kvs: cute.Tensor
        :param softmax_scale: The scale factor for softmax
        :type softmax_scale: cutlass.Float32
        :param output_scale: The scale factor for the output
        :type output_scale: cutlass.Float32
        :param stream: The CUDA stream to execute the kernel on
        :type stream: cuda.CUstream

        :raises TypeError: If tensor data types don't match or aren't supported
        """

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q_latent.element_type
        self.k_dtype = kv_pool.element_type
        self.v_dtype = kv_pool.element_type
        self.o_dtype = o.element_type
        if cutlass.const_expr(self.umma_ptx):
            self._check_umma_ptx()

        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype or self.q_dtype != self.v_dtype):
            raise TypeError(
                f"Type mismatch: {self.q_dtype} != {self.k_dtype} or {self.q_dtype} != {self.v_dtype}"
            )
        # check leading dimensions of input/output
        if cutlass.const_expr(q_latent.stride[1] != 1 or q_rope.stride[1] != 1):
            raise ValueError("q_latent and q_rope must have leading dimension 1")
        if cutlass.const_expr(kv_pool.stride[1] != 1):
            raise ValueError("kv_pool must have leading dimension 1")
        if cutlass.const_expr(o.stride[1] != 1):
            raise ValueError("o must have leading dimension 1")
        if cutlass.const_expr(lse.stride[0] != 1):
            raise ValueError("lse must have leading dimension 0")
        if cutlass.const_expr(
            self.emit_softmax_stats and not self.is_var_q and softmax_stats.stride[3] != 1
        ):
            raise ValueError("softmax_stats must have leading dimension 3 if not is_var_q")
        if cutlass.const_expr(
            self.emit_softmax_stats and self.is_var_q and softmax_stats.stride[2] != 1
        ):
            raise ValueError("softmax_stats must have leading dimension 2 if is_var_q")

        def _flatten_compact_q_rows(t):
            total_tokens = t.shape[2]
            num_heads = t.shape[0]
            head_dim = t.shape[1]
            token_stride = t.stride[2]
            head_stride = t.stride[0]
            dim_stride = t.stride[1]
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (total_tokens * num_heads, head_dim, 1),
                    stride=(
                        head_stride,
                        dim_stride,
                        token_stride * total_tokens,
                    ),
                ),
            )

        def _make_compact_unpacked_o(t):
            total_tokens = t.shape[2]
            num_heads = t.shape[0]
            head_dim = t.shape[1]
            token_stride = t.stride[2]
            head_stride = t.stride[0]
            dim_stride = t.stride[1]
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (num_heads, head_dim, total_tokens),
                    stride=(head_stride, dim_stride, token_stride),
                ),
            )

        def _flatten_fixed_q_rows(t):
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (self.total_q_rows, t.shape[1], t.shape[3]),
                    stride=(t.stride[0], t.stride[1], t.stride[3]),
                ),
            )

        if cutlass.const_expr(self.is_var_q):
            # Compact variable-Q tensors use one global affine row space:
            # [H, D, total_q] -> [global_token * H + head, D, 1].
            q_latent = _flatten_compact_q_rows(q_latent)
            q_rope = _flatten_compact_q_rows(q_rope)
            o_unpacked = _make_compact_unpacked_o(o)
            o = _flatten_compact_q_rows(o)
        else:
            o_unpacked = o

        m_tile = self.mma_qk_tiler_mn[0]
        runtime_batch_size = sel_idx.shape[1]
        if cutlass.const_expr(self.is_var_q):
            lse_total_tokens = lse.shape[1]
            lse_num_heads = lse.shape[0]
            lse_token_stride = lse.stride[1]
            lse_head_stride = lse.stride[0]
            lse_unpacked = cute.make_tensor(
                lse.iterator,
                cute.make_layout(
                    (lse_num_heads, lse_total_tokens),
                    stride=(lse_head_stride, lse_token_stride),
                ),
            )
            lse = cute.make_tensor(
                lse.iterator,
                cute.make_layout(
                    (lse_total_tokens * lse_num_heads, 1, 1),
                    stride=(
                        lse_head_stride,
                        lse_token_stride * lse_total_tokens,
                        lse_token_stride * lse_total_tokens,
                    ),
                ),
            )
            if cutlass.const_expr(self.emit_softmax_stats):
                stats_total_tokens = softmax_stats.shape[1]
                stats_num_heads = softmax_stats.shape[0]
                stats_head_stride = softmax_stats.stride[0]
                stats_token_stride = softmax_stats.stride[1]
                stats_value_stride = softmax_stats.stride[2]
                softmax_stats_unpacked = cute.make_tensor(
                    softmax_stats.iterator,
                    cute.make_layout(
                        (
                            stats_num_heads,
                            stats_total_tokens,
                            softmax_stats.shape[2],
                        ),
                        stride=(
                            stats_head_stride,
                            stats_token_stride,
                            stats_value_stride,
                        ),
                    ),
                )
                softmax_stats = cute.make_tensor(
                    softmax_stats.iterator,
                    cute.make_layout(
                        (
                            stats_total_tokens * stats_num_heads,
                            1,
                            1,
                            softmax_stats.shape[2],
                        ),
                        stride=(
                            stats_head_stride,
                            stats_token_stride * stats_total_tokens,
                            stats_token_stride * stats_total_tokens,
                            stats_value_stride,
                        ),
                    ),
                )

            runtime_num_q_tiles = cute.ceil_div(o_unpacked.shape[0] * self.seq_len_q, m_tile)
            acc_o, acc_lse = self.initialize_workspace(
                cutlass.Int32(m_tile),
                o.shape[1],
                runtime_num_q_tiles,
                runtime_batch_size,
                split_kv,
                self.acc_dtype,
                workspace,
            )
        else:
            # LSE is already [H, S_q, B].
            lse_unpacked = lse
            if cutlass.const_expr(self.emit_softmax_stats):
                softmax_stats_unpacked = softmax_stats

            # Flatten token-major [H, D, S_q, B] query storage while retaining
            # the fixed-Q batch mode.
            q_latent = _flatten_fixed_q_rows(q_latent)
            q_rope = _flatten_fixed_q_rows(q_rope)

            runtime_num_q_tiles = cute.ceil_div(o.shape[0] * o.shape[2], m_tile)
            o = cute.make_tensor(
                o.iterator,
                cute.make_layout(
                    (m_tile, o.shape[1], runtime_num_q_tiles, o.shape[3]),
                    stride=(
                        o.stride[0],
                        o.stride[1],
                        o.stride[0] * m_tile,
                        o.stride[3],
                    ),
                ),
            )
            lse = cute.make_tensor(
                lse.iterator,
                cute.make_layout(
                    (m_tile, runtime_num_q_tiles, lse.shape[2]),
                    stride=(
                        lse.stride[0],
                        lse.stride[0] * m_tile,
                        lse.stride[2],
                    ),
                ),
            )
            if cutlass.const_expr(self.emit_softmax_stats):
                softmax_stats = cute.make_tensor(
                    softmax_stats.iterator,
                    cute.make_layout(
                        (
                            m_tile,
                            runtime_num_q_tiles,
                            softmax_stats.shape[2],
                            softmax_stats.shape[3],
                        ),
                        stride=(
                            softmax_stats.stride[0],
                            softmax_stats.stride[0] * m_tile,
                            softmax_stats.stride[2],
                            softmax_stats.stride[3],
                        ),
                    ),
                )
            acc_o, acc_lse = self.initialize_workspace(
                o.shape[0],
                o.shape[1],
                o.shape[2],
                o.shape[3],
                split_kv,
                self.acc_dtype,
                workspace,
            )

        self.q_major_mode = OperandMajorMode.K
        self.k_major_mode = OperandMajorMode.K
        self.v_major_mode = OperandMajorMode.MN

        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.TWO
        # the intermediate tensor p is from smem & k-major
        p_major_mode = OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.q_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.acc_dtype,
            cta_group,
            self.mma_qk_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype,
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.acc_dtype,
            cta_group,
            self.mma_pv_tiler[:2],
        )

        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, self.cluster_pairs)),
            (qk_tiled_mma.thr_id.shape,),
        )

        self.epi_tile = self.mma_pv_tiler[:2]

        q_latent_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.mma_qk_tiler,
            self.q_dtype,
            (self.iterations_qk_latent * self.load_q_stage),
        )
        q_latent_smem_layout_staged = cute.logical_divide(
            q_latent_smem_layout_staged, (None, None, None, self.iterations_qk_latent)
        )
        q_rope_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.mma_qk_rope_tiler,
            self.q_dtype,
            self.load_q_stage,
        )

        kc_latent_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.mma_qk_tiler,
            self.k_dtype,
            (self.iterations_qk_latent * self.load_k_stage),
        )
        kc_page_tile_size = min(
            self.page_size, qk_tiled_mma.op.shape_mnk[0] // qk_tiled_mma.thr_id.shape
        )
        kc_latent_smem_layout_staged = cute.logical_divide(
            kc_latent_smem_layout_staged, (None, None, None, self.iterations_qk_latent)
        )

        kc_latent_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.K,
            (self.mma_qk_tiler[0] // qk_tiled_mma.thr_id.shape, self.mma_qk_tiler[2]),
            self.k_dtype,
            (self.iterations_qk_latent * self.load_k_stage),
        )
        kc_latent_smem_layout_for_tma = cute.tiled_divide(
            kc_latent_smem_layout_for_tma, (kc_page_tile_size, self.mma_qk_tiler[2])
        )
        kc_latent_smem_layout_for_tma = cute.logical_divide(
            kc_latent_smem_layout_for_tma, (None, None, None, self.iterations_qk_latent)
        )

        kc_rope_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.mma_qk_rope_tiler,
            self.k_dtype,
            self.load_k_stage,
        )
        kc_rope_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.K,
            (
                self.mma_qk_rope_tiler[0] // qk_tiled_mma.thr_id.shape,
                self.mma_qk_rope_tiler[2],
            ),
            self.k_dtype,
            (self.iterations_qk_rope * self.load_k_stage),
        )
        kc_rope_smem_layout_for_tma = cute.tiled_divide(
            kc_rope_smem_layout_for_tma, (kc_page_tile_size, self.mma_qk_rope_tiler[2])
        )

        p_smem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma,
            self.mma_pv_tiler,
            self.q_dtype,
            (self.iterations_pv_k * self.p_mma_stage),
        )
        p_smem_layout_staged = cute.logical_divide(
            p_smem_layout_staged, (None, None, None, self.iterations_pv_k)
        )

        vc_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma,
            self.mma_pv_tiler,
            self.v_dtype,
            (self.iterations_pv_k * self.iterations_pv_n * self.load_v_stage),
        )
        vc_smem_layout_staged = cute.logical_divide(
            cute.logical_divide(
                vc_smem_layout_staged,
                (None, None, None, self.iterations_pv_k * self.iterations_pv_n),
            ),
            (None, None, None, (self.iterations_pv_n, None)),
        )
        vc_page_tile_size = min(self.page_size, self.mma_pv_tiler[2])
        vc_smem_layout_for_tma = sm100_utils.make_smem_layout(
            OperandMajorMode.MN,
            (self.mma_pv_tiler[1] // pv_tiled_mma.thr_id.shape, self.mma_pv_tiler[2]),
            self.v_dtype,
            (self.iterations_pv_k * self.iterations_pv_n * self.load_v_stage),
        )
        vc_smem_layout_for_tma = cute.tiled_divide(
            vc_smem_layout_for_tma,
            (
                pv_tiled_mma.op.shape_mnk[1] // pv_tiled_mma.thr_id.shape,
                vc_page_tile_size,
            ),
        )
        vc_smem_layout_for_tma = cute.logical_divide(
            cute.logical_divide(
                vc_smem_layout_for_tma,
                (None, None, None, self.iterations_pv_k * self.iterations_pv_n),
            ),
            (None, None, None, (self.iterations_pv_n, None)),
        )
        # TMA load for Q latent and rope
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)

        q_smem_layout = cute.select(q_latent_smem_layout_staged, mode=[0, 1, 2])

        tma_atom_q_latent, tma_tensor_q_latent = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q_latent,
            q_smem_layout,
            self.mma_qk_tiler,
            qk_tiled_mma,
            cta_layout_vmnk.shape,
        )
        q_rope_smem_layout = cute.select(q_rope_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q_rope, tma_tensor_q_rope = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q_rope,
            q_rope_smem_layout,
            self.mma_qk_rope_tiler,
            qk_tiled_mma,
            cta_layout_vmnk.shape,
        )
        q_latent_copy_size = (
            cute.size_in_bytes(self.q_dtype, q_smem_layout)
            * cute.size(qk_tiled_mma.thr_id.shape)
            * self.iterations_qk_latent
        )
        q_rope_copy_size = (
            cute.size_in_bytes(self.q_dtype, q_rope_smem_layout)
            * cute.size(qk_tiled_mma.thr_id.shape)
            * self.iterations_qk_rope
        )
        self.tma_copy_q_bytes = q_latent_copy_size + q_rope_copy_size

        tile_sched_params, grid = self._compute_grid(
            runtime_batch_size,
            runtime_num_q_tiles,
            split_kv,
            self.cluster_shape_mnk,
            self.max_active_clusters,
            self.is_persistent,
        )
        if cutlass.const_expr(self.cluster_pairs > 1):
            # Whole launched clusters (max_active_clusters counts pairs).
            pairs_x2 = 2 * self.cluster_pairs
            grid = (grid[0] // pairs_x2 * pairs_x2, grid[1], grid[2])

        @cute.struct
        class SplitKVKernelSharedStorage:
            # Pipeline barriers
            load_q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_q_stage * 2]
            load_k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_k_stage * 2]
            load_v_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_v_stage * 2]
            # Leader CTA only: the peer CTA's K / V stage copies are complete.
            load_k_peer_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_k_stage]
            load_v_peer_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_v_stage]
            mma_s_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_s_stage * 2]
            p_mma_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.p_mma_stage * 2]
            p_cor_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.p_cor_stage * 2]
            mma_o_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_o_stage * 2]

            # Smem tensors
            smem_p: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(p_smem_layout_staged)],
                1024,
            ]
            smem_kc_latent: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(kc_latent_smem_layout_staged)],
                1024,
            ]

            smem_kc_rope: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(kc_rope_smem_layout_staged)],
                1024,
            ]
            smem_q_latent: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_latent_smem_layout_staged)],
                1024,
            ]
            smem_q_rope: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_rope_smem_layout_staged)],
                1024,
            ]
            smem_vc: cute.struct.Align[
                cute.struct.MemRange[self.v_dtype, cute.cosize(vc_smem_layout_staged)],
                1024,
            ]
            # 2softmax: doubled so both compute groups can write simultaneously.
            # g0 slots [0, 128); g1 slots [128, 256).
            softmax_smem_exchange: cute.struct.MemRange[
                self.acc_dtype, 2 * self.num_compute_warps * self.threads_per_warp
            ]
            epilogue_smem_exchange: cute.struct.MemRange[
                self.acc_dtype, self.num_compute_warps * self.threads_per_warp
            ]

            # Tmem dealloc cluster barrier
            tmem_dealloc_mbar_ptr: cutlass.Int64

            # Tmem holding buffer
            tmem_holding_buf: cutlass.Int32

            # cluster_combine: every CTA of this parity can receive (one arrival per pair), and
            # the output slices and log-sum-exp received from the pairs.
            combine_lse_mbar_ptr: cutlass.Int64
            combine_o_mbar_ptr: cutlass.Int64

        softmax_scale_log2 = softmax_scale * LOG2_E

        if cutlass.const_expr(self.emit_softmax_stats):
            split_kv_kernel = self.split_kv_kernel(
                qk_tiled_mma,
                pv_tiled_mma,
                tma_atom_q_latent,
                tma_tensor_q_latent,
                tma_atom_q_rope,
                tma_tensor_q_rope,
                kv_pool,
                sel_idx,
                o,
                (lse, softmax_stats),
                acc_o,
                acc_lse,
                split_kv,
                cache_seqs,
                kv_bounds,
                cum_seq_lens_q,
                block_split_kvs,
                softmax_scale_log2,
                output_scale,
                q_latent_smem_layout_staged,
                q_rope_smem_layout_staged,
                kc_latent_smem_layout_staged,
                kc_rope_smem_layout_staged,
                p_smem_layout_staged,
                vc_smem_layout_staged,
                kc_latent_smem_layout_for_tma,
                kc_rope_smem_layout_for_tma,
                vc_smem_layout_for_tma,
                cta_layout_vmnk,
                tile_sched_params,
                SplitKVKernelSharedStorage,
            )
        else:
            split_kv_kernel = self.split_kv_kernel(
                qk_tiled_mma,
                pv_tiled_mma,
                tma_atom_q_latent,
                tma_tensor_q_latent,
                tma_atom_q_rope,
                tma_tensor_q_rope,
                kv_pool,
                sel_idx,
                o,
                lse,
                acc_o,
                acc_lse,
                split_kv,
                cache_seqs,
                kv_bounds,
                cum_seq_lens_q,
                block_split_kvs,
                softmax_scale_log2,
                output_scale,
                q_latent_smem_layout_staged,
                q_rope_smem_layout_staged,
                kc_latent_smem_layout_staged,
                kc_rope_smem_layout_staged,
                p_smem_layout_staged,
                vc_smem_layout_staged,
                kc_latent_smem_layout_for_tma,
                kc_rope_smem_layout_for_tma,
                vc_smem_layout_for_tma,
                cta_layout_vmnk,
                tile_sched_params,
                SplitKVKernelSharedStorage,
            )
        split_kv_kernel.launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.launch_cluster_mnk,
            smem=SplitKVKernelSharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
        if cutlass.const_expr(acc_o is not None and not self.cluster_combine):
            if cutlass.const_expr(self.emit_softmax_stats):
                reduction_kernel = self.reduction_kernel(
                    o_unpacked,
                    (lse_unpacked, softmax_stats_unpacked),
                    acc_o,
                    acc_lse,
                    split_kv,
                    cache_seqs,
                    kv_bounds,
                    cum_seq_lens_q,
                    block_split_kvs,
                )
            else:
                reduction_kernel = self.reduction_kernel(
                    o_unpacked,
                    lse_unpacked,
                    acc_o,
                    acc_lse,
                    split_kv,
                    cache_seqs,
                    kv_bounds,
                    cum_seq_lens_q,
                    block_split_kvs,
                )
            reduction_kernel.launch(
                grid=(
                    o_unpacked.shape[0] * self.reducer_d_tiles,
                    self.seq_len_q,
                    runtime_batch_size,
                ),
                block=[self.threads_per_warp * self.num_compute_warps, 1, 1],
                smem=self.reducer_max_splits * self.acc_dtype.width // 8,
                stream=stream,
                min_blocks_per_mp=1,
            )

    @cute.jit
    def make_paged_tiled_tma_atom(
        self,
        tma_load_op: cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp,
        gmem: cute.Tensor,
        smem_layout: cute.Layout,
        mma_tiler,
        tiled_mma: cute.TiledMma,
        is_k_load: bool,
    ):
        ident = cute.make_identity_layout(gmem.shape)
        g_tile = cute.composition(ident, mma_tiler)
        cta_mn = mma_tiler[0] // tiled_mma.thr_id.shape
        cta_v_map = cute.flat_divide(g_tile, (cta_mn,))
        cta_v_map = cute.select(cta_v_map, mode=[0, 2])
        page_tile_size = (
            min(self.page_size, cta_mn) if is_k_load else min(self.page_size, mma_tiler[1])
        )
        cta_v_map = cute.zipped_divide(
            cta_v_map,
            (page_tile_size, mma_tiler[1]) if is_k_load else (cta_mn, page_tile_size),
        )
        cta_v_map = cute.select(cta_v_map, mode=[0])
        from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir

        res = _cute_nvgpu_ir.atom_make_non_exec_tiled_tma_load(
            gmem.value,
            smem_layout.value,
            cta_v_map,
            tma_load_op._to_ir(),
            num_multicast=1,
        )
        return (
            cute.CopyAtom(tma_load_op, cpasync.CopyBulkTensorTileG2SNonExecTrait(res[0])),
            res[1],
        )

    @cute.kernel
    def split_kv_kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_q_latent: Optional[cute.CopyAtom],
        mQL: cute.Tensor,
        tma_atom_q_rope: Optional[cute.CopyAtom],
        mQR: cute.Tensor,
        mKV: cute.Tensor,
        mPT: cute.Tensor,
        mO: Optional[cute.Tensor],
        mLSE,
        mAccO: Optional[cute.Tensor],
        mAccLSE: Optional[cute.Tensor],
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        output_scale: cutlass.Float32,
        q_latent_smem_layout_staged: cute.ComposedLayout,
        q_rope_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_staged: cute.ComposedLayout,
        kc_rope_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        vc_smem_layout_staged: cute.ComposedLayout,
        kc_latent_smem_layout_for_tma: Optional[cute.ComposedLayout],
        kc_rope_smem_layout_for_tma: Optional[cute.ComposedLayout],
        vc_smem_layout_for_tma: Optional[cute.ComposedLayout],
        cta_layout_vmnk: cute.Layout,
        tile_sched_params: MLAStaticTileSchedulerParams,
        SharedStorage: cutlass.Constexpr,
    ):
        """The device split_kv kernel implementation of the Multi-Head Latent Attention.

        This kernel coordinates multiple specialized warps to perform different phases of the MLA computation:
        1. Load warp: Loads Q/C latent/rope data from global memory to shared memory using TMA
        2. MMA warp: Performs matrix multiplications (Q*K^T and P*V)
        3. Compute warps: Compute softmax and do rescaling on accumulators, and store the intermediate/final results
        to global memory

        The kernel produces either intermediate or final results of the MLA computation based on the split_kv parameter.
        When split_kv is 1, the kernel generates the final results directly. Otherwise, it produces intermediate results
        that will later be combined by a reduction kernel.

        The kernel implements a complex pipeline with overlapping computation and memory operations,
        using tensor memory access (TMA) for efficient data loading, warp specialization for different
        computation phases.

        :param tiled_mma_qk: Tiled MMA for Q*K^T
        :type tiled_mma_qk: cute.TiledMma
        :param tiled_mma_pv: Tiled MMA for P*V
        :type tiled_mma_pv: cute.TiledMma
        :param tma_atom_q_latent: TMA copy atom for query latent tensor
        :type tma_atom_q_latent: cute.CopyAtom
        :param mQL: query latent tensor
        :type mQL: cute.Tensor
        :param tma_atom_q_rope: TMA copy atom for query rope tensor
        :type tma_atom_q_rope: cute.CopyAtom
        :param mQR: query rope tensor
        :type mQR: cute.Tensor
        :param mKV: KV pool ``[rows, latent_dim + rope_dim]`` (row-major)
        :type mKV: cute.Tensor
        :param mPT: Page table tensor
        :type mPT: cute.Tensor
        :param mO: Output tensor
        :type mO: cute.Tensor
        :param mLSE: Log-sum-exp tensor, or the compile-time tuple
            ``(lse, softmax_stats)`` for the Helix variant.
        :param mAccO: Intermediate accumulator output tensor
        :type mAccO: cute.Tensor
        :param mAccLSE: Intermediate accumulator log-sum-exp tensor
        :type mAccLSE: cute.Tensor
        :param split_kv: The split_kv parameter
        :type split_kv: cutlass.Int32
        :param cache_seqs: The variable sequence length tensor
        :type cache_seqs: cute.Tensor
        :param block_split_kvs: The per-block split_kv values tensor
        :type block_split_kvs: cute.Tensor
        :param softmax_scale_log2: The log2 scale factor for softmax
        :type softmax_scale_log2: cutlass.Float32
        :param output_scale: The scale factor for the output
        :type output_scale: cutlass.Float32
        :param q_latent_smem_layout_staged: Shared memory layout for query tensor
        :type q_latent_smem_layout_staged: cute.ComposedLayout
        :param q_rope_smem_layout_staged: Shared memory layout for query rope tensor
        :type q_rope_smem_layout_staged: cute.ComposedLayout
        :param kc_latent_smem_layout_staged: Shared memory layout for key tensor
        :type kc_latent_smem_layout_staged: cute.ComposedLayout
        :param kc_rope_smem_layout_staged: Shared memory layout for key rope tensor
        :type kc_rope_smem_layout_staged: cute.ComposedLayout
        :param p_smem_layout_staged: Shared memory layout for probability matrix
        :type p_smem_layout_staged: cute.ComposedLayout
        :param vc_smem_layout_staged: Shared memory layout for value tensor
        :type vc_smem_layout_staged: cute.ComposedLayout
        :param cta_layout_vmnk: Layout for compute threads
        :type cta_layout_vmnk: cute.Layout
        :param tile_sched_params: Scheduling parameters for work distribution
        :type tile_sched_params: MLAStaticTileSchedulerParams
        :param SharedStorage: Shared storage for the kernel
        :type SharedStorage: cutlass.Constexpr
        """

        mSoftmaxStats = None
        if cutlass.const_expr(self.emit_softmax_stats):
            mLSE, mSoftmaxStats = mLSE

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0

        # Prefetch tma descriptor
        if warp_idx == self.mma_qk_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q_latent)
            cpasync.prefetch_descriptor(tma_atom_q_rope)

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # Tensor memory dealloc barrier init.
        # TMEM lifetime is owned by mma_pv warp (W11) - the LAST TMEM user.
        # W8 (mma_qk) finishes earlier via mma_s pipeline back-pressure, but W11
        # keeps reading P / writing O until its mma_o.producer_tail. Putting
        # allocate + free on W11 avoids the race where W8 frees TMEM while
        # W11 still has in-flight mma_pv.
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.mma_pv_warp_id,
            is_two_cta=self.use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        load_q_pipeline = self.make_and_init_load_qkv_pipeline(
            storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk,
            self.load_q_stage,
            self.tma_copy_q_bytes,
        )
        load_k_pipeline = self.make_and_init_cp_async_umma_pipeline(
            storage.load_k_mbar_ptr.data_ptr(), cta_layout_vmnk, self.load_k_stage
        )
        load_v_pipeline = self.make_and_init_v_from_k_pipeline(
            storage.load_v_mbar_ptr.data_ptr(), cta_layout_vmnk, self.load_v_stage
        )
        peer_group = (
            pipeline.PipelineOp.AsyncThread,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        )
        load_k_peer = pipeline.MbarrierArray(
            storage.load_k_peer_mbar_ptr.data_ptr(), self.load_k_stage, peer_group
        )
        load_v_peer = pipeline.MbarrierArray(
            storage.load_v_peer_mbar_ptr.data_ptr(), self.load_v_stage, peer_group
        )
        kv_base = mKV.iterator.toint()
        mma_s_pipeline = self.make_and_init_mma_s_pipeline(
            storage.mma_s_mbar_ptr.data_ptr(), cta_layout_vmnk
        )
        p_mma_pipeline = self.make_and_init_p_mma_pipeline(
            storage.p_mma_mbar_ptr.data_ptr(), cta_layout_vmnk
        )
        p_cor_pipeline = self.make_and_init_p_cor_pipeline(storage.p_cor_mbar_ptr.data_ptr())
        mma_o_pipeline = self.make_and_init_mma_o_pipeline(
            storage.mma_o_mbar_ptr.data_ptr(), cta_layout_vmnk
        )

        if cutlass.const_expr(self.cluster_combine):
            # One phase each: every CTA of this parity can receive (one arrival per pair), and
            # the other pairs' output slices (bf16, 64 heads x 512 / pairs dims each) and
            # log-sum-exp (64 floats each), which may land before the expect_tx.
            if warp_idx == self.mma_qk_warp_id:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(storage.combine_lse_mbar_ptr, self.cluster_pairs)
                    cute.arch.mbarrier_init(storage.combine_o_mbar_ptr, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        storage.combine_o_mbar_ptr,
                        (self.cluster_pairs - 1)
                        * (64 * self.latent_dim * 2 // self.cluster_pairs + 64 * 4),
                    )
            cute.arch.mbarrier_init_fence()

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=self.launch_cluster_mnk, is_relaxed=True)

        # Generate smem tensor Q/KC/VC/exchange
        # (MMA, MMA_H, MMA_R, PIPE)
        sQ = storage.smem_q_latent.get_tensor(
            q_latent_smem_layout_staged.outer, swizzle=q_latent_smem_layout_staged.inner
        )
        sQ_rope = storage.smem_q_rope.get_tensor(
            q_rope_smem_layout_staged.outer, swizzle=q_rope_smem_layout_staged.inner
        )
        # (MMA, MMA_K, MMA_R, PIPE)
        sKC = storage.smem_kc_latent.get_tensor(
            kc_latent_smem_layout_staged.outer,
            swizzle=kc_latent_smem_layout_staged.inner,
        )
        sKC_rope = storage.smem_kc_rope.get_tensor(
            kc_rope_smem_layout_staged.outer, swizzle=kc_rope_smem_layout_staged.inner
        )
        # (MMA, MMA_D, MMA_K, PIPE)
        sVC = storage.smem_vc.get_tensor(
            vc_smem_layout_staged.outer, swizzle=vc_smem_layout_staged.inner
        )
        # (MMA, MMA_H, MMA_K)
        sP = storage.smem_p.get_tensor(
            p_smem_layout_staged.outer, swizzle=p_smem_layout_staged.inner
        )
        # (compute_threads,) - doubled for 2softmax (both groups exchange concurrently).
        softmax_smem_exchange = storage.softmax_smem_exchange.get_tensor(
            cute.make_layout(2 * self.num_compute_warps * self.threads_per_warp)
        )
        epilogue_smem_exchange = storage.epilogue_smem_exchange.get_tensor(
            cute.make_layout(self.num_compute_warps * self.threads_per_warp)
        )

        #
        # Cluster wait before tensor memory alloc
        #
        pipeline_init_wait(cluster_shape_mn=self.launch_cluster_mnk)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Load warps, including page table and data tensors
        # ///////////////////////////////////////////////////////////////////////////////
        # Note: warp 11 (formerly empty filler) is now mma_pv_warp_id - handled below.

        if warp_idx == self.load_tma_k_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            load_q_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_q_stage
            )
            load_k_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_k_stage
            )
            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    _,
                    _,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    # Construct fixed common/tma_qk/tma_pv params for load_tma
                    tma_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        q_begin=q_begin,
                        load_q_pipeline=load_q_pipeline,
                        load_k_pipeline=load_k_pipeline,
                        load_v_pipeline=load_v_pipeline,
                        mPT=mPT,
                    )
                    tma_qk_params = SimpleNamespace(
                        tiled_mma_qk=tiled_mma_qk,
                        tma_atom_q_latent=tma_atom_q_latent,
                        tma_atom_q_rope=tma_atom_q_rope,
                        mQL=mQL,
                        mQR=mQR,
                        sQ=sQ,
                        sQ_rope=sQ_rope,
                        kv_base=kv_base,
                        sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        sKR_addr=cutlass.Int32(storage.smem_kc_rope.data_ptr().toint()),
                    )
                    # Load tma
                    load_q_producer_state, load_k_producer_state = self.load_tma_qk(
                        tma_common_params,
                        tma_qk_params,
                        k_index,
                        k_tile_count,
                        load_q_producer_state,
                        load_k_producer_state,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            load_q_pipeline.producer_tail(load_q_producer_state)
            load_k_pipeline.producer_tail(load_k_producer_state)

        if warp_idx == self.load_tma_v_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            load_v_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.load_v_stage
            )
            k_full_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_k_stage
            )
            v_full_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_v_stage
            )
            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    _,
                    _,
                    _,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    # Construct fixed common/tma_qk/tma_pv params for load_tma
                    tma_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        load_k_pipeline=load_k_pipeline,
                        load_v_pipeline=load_v_pipeline,
                    )
                    tma_pv_params = SimpleNamespace(
                        sKC_addr=cutlass.Int32(storage.smem_kc_latent.data_ptr().toint()),
                        sVC_addr=cutlass.Int32(storage.smem_vc.data_ptr().toint()),
                    )
                    load_v_producer_state, k_full_state, v_full_state = self.load_tma_v(
                        tma_common_params,
                        tma_pv_params,
                        k_tile_count,
                        load_v_producer_state,
                        k_full_state,
                        v_full_state,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            load_v_pipeline.producer_tail(load_v_producer_state)

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA-QK warp (W8): issues all mma_qk, produces S via mma_s pipeline.
        #  Does NOT allocate or free TMEM (W11 owns TMEM lifetime).
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_qk_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            # TMEM allocation done by W11; W8 just waits and retrieves the ptr.
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            load_q_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_q_stage
            )
            load_k_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_k_stage
            )
            mma_s_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.mma_s_stage
            )
            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    _,
                    _,
                    _,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    mma_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        load_q_pipeline=load_q_pipeline,
                        load_k_pipeline=load_k_pipeline,
                        load_k_peer=load_k_peer,
                        tmem_ptr=tmem_ptr,
                        is_leader_cta=is_leader_cta,
                        L=self.latent_dim,
                    )
                    mma_qk_params = SimpleNamespace(
                        mma_s_pipeline=mma_s_pipeline,
                        sQ=sQ,
                        sQ_rope=sQ_rope,
                        sKC=sKC,
                        sKC_rope=sKC_rope,
                    )
                    (
                        tiled_mma_qk,
                        load_q_consumer_state,
                        load_k_consumer_state,
                        mma_s_producer_state,
                    ) = self.mma(
                        mma_common_params,
                        mma_qk_params,
                        k_tile_count,
                        tiled_mma_qk,
                        load_q_consumer_state,
                        load_k_consumer_state,
                        mma_s_producer_state,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            mma_s_pipeline.producer_tail(mma_s_producer_state)
            # TMEM relinquish/free done by W11 (mma_pv warp, allocator).

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA-PV warp (W11): owns TMEM lifetime. Issues all mma_pv.
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_pv_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            # W11 (mma_pv) owns TMEM lifetime: allocate here, free after the loop.
            tmem.allocate(cute.arch.get_max_tmem_alloc_cols("sm_100"))
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            load_v_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.load_v_stage
            )
            p_mma_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.p_mma_stage
            )
            mma_o_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.mma_o_stage
            )
            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    _,
                    _,
                    _,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    mma_pv_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        local_split_kv=local_split_kv,
                        load_v_pipeline=load_v_pipeline,
                        load_v_peer=load_v_peer,
                        tmem_ptr=tmem_ptr,
                        is_leader_cta=is_leader_cta,
                        L=self.latent_dim,
                    )
                    mma_pv_only_params = SimpleNamespace(
                        p_mma_pipeline=p_mma_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        sP=sP,
                        sVC=sVC,
                    )
                    (
                        tiled_mma_pv,
                        load_v_consumer_state,
                        p_mma_consumer_state,
                        mma_o_producer_state,
                    ) = self.mma_pv_warp_body(
                        mma_pv_common_params,
                        mma_pv_only_params,
                        k_tile_count,
                        tiled_mma_pv,
                        load_v_consumer_state,
                        p_mma_consumer_state,
                        mma_o_producer_state,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            mma_o_pipeline.producer_tail(mma_o_producer_state)
            # W11 is the allocator; safe to free now that all mma_pv has retired.
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Compute warp
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.compute_warp_ids[0] and warp_idx <= self.compute_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.softmax_reg_num)
            mma_s_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_s_stage
            )
            p_mma_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.p_mma_stage
            )
            p_cor_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.p_cor_stage
            )
            mma_o_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_o_stage
            )
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    q_len,
                    _,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    compute_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        split_kv=split_kv,
                        local_split_kv=local_split_kv,
                        smem_exchange=softmax_smem_exchange,
                        mAccO=mAccO,
                        mO=mO,
                        K=cache_seqs[blk_coord[2]],
                        kv_bounds=kv_bounds,
                        q_begin=q_begin,
                        q_len=q_len,
                        L=self.latent_dim,
                        tmem_ptr=tmem_ptr,
                        tidx=tidx,
                        p_cor_pipeline=p_cor_pipeline,
                    )
                    compute_softmax_params = SimpleNamespace(
                        tiled_mma_qk=tiled_mma_qk,
                        sP=sP,
                        mma_s_pipeline=mma_s_pipeline,
                        p_mma_pipeline=p_mma_pipeline,
                        softmax_scale_log2=softmax_scale_log2,
                    )
                    mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state = self.compute(
                        compute_common_params,
                        compute_softmax_params,
                        k_index=k_index,
                        k_tile_count=k_tile_count,
                        mma_s_consumer_state=mma_s_consumer_state,
                        p_mma_producer_state=p_mma_producer_state,
                        p_cor_producer_state=p_cor_producer_state,
                        is_second_compute_warp=False,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Compute warp - second group (g1, warps 12-15, odd k-tiles).
        #  2softmax Strategy A: alternates k-tiles with g0; cross-group merges
        #  inside softmax() via softmax_exchange_sync_bar.
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            warp_idx >= self.second_compute_warp_ids[0]
            and warp_idx <= self.second_compute_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.softmax_reg_num)
            mma_s_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_s_stage
            )
            p_mma_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.p_mma_stage
            )
            p_cor_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.p_cor_stage
            )
            mma_o_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_o_stage
            )
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            mma_s_consumer_state.advance()
            p_mma_producer_state.advance()
            p_cor_producer_state.advance()
            # Each nonempty compute() call initializes g1's peer metadata and
            # pre-arrives softmax_order_bar_0 for that logical work item. This
            # lets g0's first wait complete without a first-tile special case.
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    q_len,
                    _,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    compute_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        split_kv=split_kv,
                        local_split_kv=local_split_kv,
                        smem_exchange=softmax_smem_exchange,
                        mAccO=mAccO,
                        mO=mO,
                        K=cache_seqs[blk_coord[2]],
                        kv_bounds=kv_bounds,
                        q_begin=q_begin,
                        q_len=q_len,
                        L=self.latent_dim,
                        tmem_ptr=tmem_ptr,
                        tidx=tidx,
                        p_cor_pipeline=p_cor_pipeline,
                    )
                    compute_softmax_params = SimpleNamespace(
                        tiled_mma_qk=tiled_mma_qk,
                        sP=sP,
                        mma_s_pipeline=mma_s_pipeline,
                        p_mma_pipeline=p_mma_pipeline,
                        softmax_scale_log2=softmax_scale_log2,
                    )
                    mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state = self.compute(
                        compute_common_params,
                        compute_softmax_params,
                        k_index=k_index,
                        k_tile_count=k_tile_count,
                        mma_s_consumer_state=mma_s_consumer_state,
                        p_mma_producer_state=p_mma_producer_state,
                        p_cor_producer_state=p_cor_producer_state,
                        is_second_compute_warp=True,
                    )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # Neither compute group calls p_cor_pipeline.producer_tail().

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction warp
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx <= self.correction_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.correction_reg_num)
            p_cor_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.p_cor_stage
            )
            mma_o_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.mma_o_stage
            )
            # sync with mma warp before retrieving tmem ptr
            tmem.wait_for_alloc()

            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            combine = None
            if cutlass.const_expr(self.cluster_combine):
                combine = SimpleNamespace(
                    lse_bar=storage.combine_lse_mbar_ptr,
                    o_bar=storage.combine_o_mbar_ptr,
                    rcv=cute.recast_ptr(storage.smem_kc_latent.data_ptr(), dtype=cutlass.BFloat16),
                )

            tile_sched = self._create_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                blk_coord = work_tile.tile_idx
                (
                    k_index,
                    k_tile_count,
                    local_split_kv,
                    q_begin,
                    q_len,
                    valid_q_rows,
                ) = self.get_k_tile_count(
                    split_kv,
                    cache_seqs,
                    cum_seq_lens_q,
                    block_split_kvs,
                    blk_coord,
                )
                if k_tile_count > 0:
                    compute_common_params = SimpleNamespace(
                        blk_coord=blk_coord,
                        split_kv=split_kv,
                        local_split_kv=local_split_kv,
                        k_index=k_index,
                        smem_exchange=epilogue_smem_exchange,
                        mAccO=mAccO,
                        mO=mO,
                        K=cache_seqs[blk_coord[2]],
                        kv_bounds=kv_bounds,
                        q_begin=q_begin,
                        q_len=q_len,
                        L=self.latent_dim,
                        H=valid_q_rows,
                        tmem_ptr=tmem_ptr,
                        tidx=tidx,
                        tiled_mma_pv=tiled_mma_pv,
                        p_cor_pipeline=p_cor_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        combine=combine,
                    )
                    if cutlass.const_expr(self.emit_softmax_stats):
                        compute_epilogue_params = SimpleNamespace(
                            output_scale=output_scale,
                            softmax_scale_log2=softmax_scale_log2,
                            mAccLSE=mAccLSE,
                            mLSE=mLSE,
                            mSoftmaxStats=mSoftmaxStats,
                        )
                    else:
                        compute_epilogue_params = SimpleNamespace(
                            output_scale=output_scale,
                            softmax_scale_log2=softmax_scale_log2,
                            mAccLSE=mAccLSE,
                            mLSE=mLSE,
                        )
                    p_cor_consumer_state, mma_o_consumer_state = self.correction(
                        compute_common_params,
                        compute_epilogue_params,
                        k_tile_count=k_tile_count,
                        p_cor_consumer_state=p_cor_consumer_state,
                        mma_o_consumer_state=mma_o_consumer_state,
                    )
                if cutlass.const_expr(self.cluster_combine):
                    if k_tile_count == 0:
                        # A split without keys still takes part: log-sum-exp -inf, zero slices.
                        empty_params = SimpleNamespace(
                            blk_coord=blk_coord,
                            smem_exchange=epilogue_smem_exchange,
                            mAccO=None,
                            mO=mO,
                            L=self.latent_dim,
                            H=valid_q_rows,
                            tmem_ptr=tmem_ptr,
                            tidx=tidx,
                            tiled_mma_pv=tiled_mma_pv,
                            mma_o_pipeline=mma_o_pipeline,
                            combine=combine,
                        )
                        # Without tiles the MMA-O pipeline state is not advanced.
                        self.epilogue_combine(
                            empty_params,
                            SimpleNamespace(output_scale=output_scale, softmax_scale_log2=0.0),
                            mma_o_consumer_state,
                            cutlass.Float32(1.0),
                            cutlass.Float32(0.0),
                            False,
                        )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
        return

    @cute.kernel
    def reduction_kernel(
        self,
        mO: cute.Tensor,
        mLSE,
        mAccO: cute.Tensor,
        mAccLSE: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        kv_bounds: Optional[cute.Tensor],
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: cute.Tensor,
    ):
        """The reduction kernel for Multi-Head Latent Attention (MLA) that combines intermediate results
        from multiple split_kv blocks into final outputs.

        :param mO: Output tensor for storing final results
        :type mO: cute.Tensor
        :param mLSE: Log-sum-exp tensor, or the compile-time tuple
            ``(lse, softmax_stats)`` for the Helix variant.
        :param mAccO: Accumulated output tensor from split_kv blocks
        :type mAccO: cute.Tensor
        :param mAccLSE: Accumulated LSE tensor from split_kv blocks
        :type mAccLSE: cute.Tensor
        :param split_kv: Number of split_kv blocks
        :type split_kv: cutlass.Int32
        :param cache_seqs: Cache sequence lengths tensor
        :type cache_seqs: cute.Tensor
        :param cum_seq_lens_q: Cumulative sequence lengths tensor for queries
        :type cum_seq_lens_q: Optional[cute.Tensor]
        :param block_split_kvs: Per-block split_kv values tensor (for variable split_kv)
        :type block_split_kvs: cute.Tensor
        """
        mSoftmaxStats = None
        if cutlass.const_expr(self.emit_softmax_stats):
            mLSE, mSoftmaxStats = mLSE

        if cutlass.const_expr(self.reducer_after_primary):
            cute.arch.griddepcontrol_wait()
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        # Reducer blocks cover one D band of one logical output row.
        d_tile_idx = bidx % self.reducer_d_tiles
        head_idx = bidx // self.reducer_d_tiles
        q_begin = cutlass.Int32(0)
        q_len = cutlass.Int32(self.seq_len_q)
        is_active = True
        if cutlass.const_expr(self.is_var_q):
            q_begin, q_len, _ = get_variable_query_tile_info(
                self.num_heads,
                cutlass.Int32(0),
                bidz,
                cum_seq_lens_q,
                self.mma_qk_tiler[0],
            )
            is_active = bidy < q_len

        # Inactive variable-Q CTAs do not touch workspace or outputs.
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.reducer_max_splits * self.acc_dtype.width // 8, 16)
        lse_scale_ptr = cute.recast_ptr(storage, dtype=self.acc_dtype)
        smem_lse_scale = cute.make_tensor(lse_scale_ptr, cute.make_layout(self.reducer_max_splits))

        if is_active:
            has_local_kv = cache_seqs[bidz] > 0
            if cutlass.const_expr(kv_bounds is not None):
                q_offset = bidz * self.seq_len_q
                if cutlass.const_expr(self.is_var_q):
                    q_offset = q_begin
                has_local_kv = kv_bounds[q_offset + bidy] > 0
            flat_q_row = bidy * self.num_heads + head_idx
            # The physical M tile is fixed at 128 rows, so map with shift/mask.
            q_tile = flat_q_row >> 7
            q_tile_row = flat_q_row & 127
            local_split_kv = split_kv
            if cutlass.const_expr(self.is_var_split_kv):
                local_split_kv = block_split_kvs[bidz]
            k_tile_total = cute.ceil_div(cache_seqs[bidz], self.mma_qk_tiler[1])
            k_tile_per_cta = cute.ceil_div(k_tile_total, local_split_kv)
            if cutlass.const_expr(kv_bounds is not None):
                k_tile_per_cta = cutlass.max(k_tile_per_cta, 1)
            local_split_kv = cute.ceil_div(k_tile_total, k_tile_per_cta)

            gLSE = mAccLSE[q_tile_row, None, q_tile, bidz]
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                # calculate the global lse and exp ^ (local_lse - global_lse)
                lse_per_thread = cute.ceil_div(self.reducer_max_splits, self.threads_per_warp)

                local_lse = cute.make_rmem_tensor(cute.make_layout(lse_per_thread), self.lse_dtype)
                lse_max = -self.lse_dtype.inf
                # find the max lse
                for i in cutlass.range_constexpr(lse_per_thread):
                    split_kv_idx = tidx + i * self.threads_per_warp
                    local_lse[i] = (
                        gLSE[split_kv_idx]
                        if cute.elem_less(split_kv_idx, local_split_kv)
                        else -self.lse_dtype.inf
                    )
                    # reduce the local lse
                    lse_max = cute.arch.fmax(lse_max, local_lse[i])
                lse_max = cute.arch.warp_reduction_max(lse_max)
                lse_max = lse_max if lse_max != -self.lse_dtype.inf else 0.0
                # calculate sum_lse
                sum_lse = 0.0
                for i in cutlass.range_constexpr(lse_per_thread):
                    sum_lse += cute.math.exp2(local_lse[i] - lse_max, fastmath=True)
                sum_lse = cute.arch.warp_reduction_sum(sum_lse)
                # calculate the global_lse
                global_lse = (
                    lse_max + cute.math.log2(sum_lse, fastmath=True)
                    if not sum_lse == self.lse_dtype(0.0) or sum_lse != sum_lse
                    else self.lse_dtype.inf
                )
                if d_tile_idx == 0 and tidx == 0:
                    if cutlass.const_expr(self.is_var_q):
                        mLSE[head_idx, q_begin + bidy] = global_lse
                        if cutlass.const_expr(self.emit_softmax_stats):
                            if has_local_kv:
                                mSoftmaxStats[head_idx, q_begin + bidy, 0] = global_lse / LOG2_E
                                mSoftmaxStats[head_idx, q_begin + bidy, 1] = 1.0
                            else:
                                mSoftmaxStats[head_idx, q_begin + bidy, 0] = -self.lse_dtype.inf
                                mSoftmaxStats[head_idx, q_begin + bidy, 1] = 0.0
                    else:
                        mLSE[head_idx, bidy, bidz] = global_lse
                        if cutlass.const_expr(self.emit_softmax_stats):
                            if has_local_kv:
                                mSoftmaxStats[head_idx, bidy, bidz, 0] = global_lse / LOG2_E
                                mSoftmaxStats[head_idx, bidy, bidz, 1] = 1.0
                            else:
                                mSoftmaxStats[head_idx, bidy, bidz, 0] = -self.lse_dtype.inf
                                mSoftmaxStats[head_idx, bidy, bidz, 1] = 0.0
                # store the scale to shared memory
                for i in cutlass.range_constexpr(lse_per_thread):
                    split_kv_idx = tidx + i * self.threads_per_warp
                    if cute.elem_less(split_kv_idx, local_split_kv):
                        smem_lse_scale[split_kv_idx] = cute.math.exp2(
                            local_lse[i] - global_lse, fastmath=True
                        )

            pipeline.sync(barrier_id=4)

            elements_per_thread = cute.ceil_div(
                self.reducer_d_tile,
                self.threads_per_warp * self.num_compute_warps,
            )
            # FP8 register fragments need a full 32-bit pack. D-split reducers
            # may own only one or two output bytes per thread; pad the register
            # fragment while keeping global reads/stores limited to that band.
            fragment_elements = elements_per_thread
            if cutlass.const_expr(self.o_dtype == cutlass.Float8E4M3FN):
                fragment_elements = max(4, elements_per_thread)
            gAccO = mAccO[q_tile_row, None, None, q_tile, bidz]
            rAccO = cute.make_rmem_tensor(cute.make_layout(fragment_elements), self.acc_dtype)
            rO = cute.make_rmem_tensor(cute.make_layout(fragment_elements), self.o_dtype)
            rAccO.fill(0.0)
            for i in range(local_split_kv):
                for j in cutlass.range_constexpr(elements_per_thread):
                    element_idx = (
                        d_tile_idx * self.reducer_d_tile
                        + tidx
                        + j * self.threads_per_warp * self.num_compute_warps
                    )
                    rAccO[j] += gAccO[i, element_idx] * smem_lse_scale[i]
            rO.store(rAccO.load().to(self.o_dtype))
            for j in cutlass.range_constexpr(elements_per_thread):
                element_idx = (
                    d_tile_idx * self.reducer_d_tile
                    + tidx
                    + j * self.threads_per_warp * self.num_compute_warps
                )
                if cutlass.const_expr(self.is_var_q):
                    mO[head_idx, element_idx, q_begin + bidy] = rO[j]
                else:
                    mO[head_idx, element_idx, bidy, bidz] = rO[j]
        return

    @cute.jit
    def _list_bound(
        self,
        common_params: SimpleNamespace,
        k_index: cutlass.Int32,
        col: cutlass.Int32,
        desc=None,
    ) -> cutlass.Int32:
        """With ``list_mask``: number of valid keys of K tile ``k_index`` in the half of the tile
        that holds column ``col`` (keys at or past it are masked). ``desc``: the tile's
        descriptor (``tile_desc``), which then gives the half's count. Implemented by
        subclasses."""
        raise NotImplementedError

    @cute.jit
    def _list_first_masked_tile(self, common_params: SimpleNamespace) -> cutlass.Int32:
        """With ``list_mask``: the first K tile that holds a masked column (tiles before it take
        the unmasked path). Implemented by subclasses."""
        raise NotImplementedError

    @cute.jit
    def get_query_kv_bound(
        self, common_params: SimpleNamespace, flat_q_row: cutlass.Int32
    ) -> cutlass.Int32:
        # Padding rows must not read beyond this request's bounds.
        q_token = cutlass.min(flat_q_row // self.num_heads, common_params.q_len - 1)
        q_offset = common_params.blk_coord[2] * self.seq_len_q
        if cutlass.const_expr(self.is_var_q):
            q_offset = common_params.q_begin
        return common_params.kv_bounds[q_offset + q_token]

    @cute.jit
    def get_valid_q_rows(self, q_tile_idx: cutlass.Int32) -> cutlass.Int32:
        """Number of valid flattened query rows in one fixed-Q M tile."""
        valid_rows = self.mma_qk_tiler_mn[0]
        if q_tile_idx == self.num_q_tiles - 1:
            valid_rows = self.tail_q_rows
        return valid_rows

    @staticmethod
    def get_split_kv(B: int, S: int, K: int, mma_qk_tiler_mn: tuple, max_active_blocks: int) -> int:
        """Get the proper split_kv value for the MLA kernel based on parameters.

        :param B: Batch size
        :type B: int
        :param S: Sequence length
        :type S: int
        :param K: Sequence length
        :type K: int
        :param mma_qk_tiler_mn: MLA tiling parameters
        :type mma_qk_tiler_mn: tuple
        :param max_active_blocks: Maximum number of active blocks
        :type max_active_blocks: int
        :return: Split_kv value
        :rtype: int
        """
        max_splits = ceil_div(K, mma_qk_tiler_mn[1])
        blocks_per_batch = max(1, max_active_blocks // B // (S * 2))
        split_heur = min(max_splits, blocks_per_batch)
        k_waves = ceil_div(max_splits, split_heur)
        split_wave_aware = ceil_div(max_splits, k_waves)
        max_split_kv = 32
        return min(split_wave_aware, max_split_kv)

    @staticmethod
    def get_split_kv_simplified(B: int, S: int, max_active_blocks: int) -> int:
        blocks_per_batch = max(1, max_active_blocks // B // (S * 2))
        max_split_kv = 32
        return min(blocks_per_batch, max_split_kv)

    @cute.jit
    def get_k_tile_count(
        self,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        cum_seq_lens_q: Optional[cute.Tensor],
        block_split_kvs: cute.Tensor,
        blk_coord: cute.Coord,
    ) -> tuple[
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
    ]:
        """Get K split and request-local query metadata for one work item.

        :param split_kv: Split_kv value
        :type split_kv: cutlass.Int32
        :param cache_seqs: Cache sequence lengths tensor
        :type cache_seqs: cute.Tensor
        :param cum_seq_lens_q: Compact-query indptr, or None for fixed Q
        :type cum_seq_lens_q: cute.Tensor
        :param block_split_kvs: Per-block split_kv values tensor
        :type block_split_kvs: cute.Tensor
        :param blk_coord: Block coordinate
        :type blk_coord: cute.Coord
        :return: K range, effective split count, and request-local Q metadata
        """
        K = cache_seqs[blk_coord[2]]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[blk_coord[2]]

        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        q_begin = cutlass.Int32(0)
        q_len = cutlass.Int32(self.seq_len_q)
        if cutlass.const_expr(self.is_var_q):
            q_begin, q_len, valid_q_rows = get_variable_query_tile_info(
                self.num_heads,
                blk_coord[1],
                blk_coord[2],
                cum_seq_lens_q,
                self.mma_qk_tiler[0],
            )
            if valid_q_rows == 0:
                # Keep the rectangular scheduler slot valid.  A persistent
                # cluster may encounter a later active request after this
                # no-op slot.
                k_tile_count = cutlass.Int32(0)
        else:
            valid_q_rows = self.get_valid_q_rows(blk_coord[1])
        return (
            k_index,
            k_tile_count,
            split_kv,
            q_begin,
            q_len,
            valid_q_rows,
        )

    @cute.jit
    def load_tma_qk(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        load_q_producer_state: pipeline.PipelineState | None = None,
        load_k_producer_state: pipeline.PipelineState | None = None,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
        """Load Q once, then copy this work item's K tiles. Updates the producer states."""
        # Selected global KV rows of this query token: (k_cap,)
        mIdx = common_params.mPT[None, common_params.blk_coord[2]]

        if cutlass.const_expr(self.is_var_q):
            mQL = cute.domain_offset(
                (common_params.q_begin * self.num_heads, 0, 0),
                qk_params.mQL,
            )
            mQR = cute.domain_offset(
                (common_params.q_begin * self.num_heads, 0, 0),
                qk_params.mQR,
            )
        else:
            mQL = qk_params.mQL
            mQR = qk_params.mQR
        # (bM, bK, rM, rK, rL)
        mma_qk_tiler_mk = cute.select(self.mma_qk_tiler, mode=[0, 2])
        gQL = cute.flat_divide(mQL, mma_qk_tiler_mk)
        mma_qk_tiler_mk_rope = cute.select(self.mma_qk_rope_tiler, mode=[0, 2])
        gQR = cute.flat_divide(mQR, mma_qk_tiler_mk_rope)

        thr_mma_qk = qk_params.tiled_mma_qk.get_slice(
            common_params.blk_coord[0] % cute.size(qk_params.tiled_mma_qk.thr_id)
        )
        tSgQL = thr_mma_qk.partition_A(gQL)
        tSgQR = thr_mma_qk.partition_A(gQR)
        tQsQ, tQLgQL_mkl = cpasync.tma_partition(
            qk_params.tma_atom_q_latent,
            0,
            cute.make_layout(1),
            cute.group_modes(qk_params.sQ, 0, 3),
            cute.group_modes(tSgQL, 0, 3),
        )
        tQsQ_rope, tQRgQR_mkl = cpasync.tma_partition(
            qk_params.tma_atom_q_rope,
            0,
            cute.make_layout(1),
            cute.group_modes(qk_params.sQ_rope, 0, 3),
            cute.group_modes(tSgQR, 0, 3),
        )
        if cutlass.const_expr(self.is_var_q):
            tQLgQL = tQLgQL_mkl[None, common_params.blk_coord[1], None, 0]
            tQRgQR = tQRgQR_mkl[None, common_params.blk_coord[1], None, 0]
        else:
            tQLgQL = tQLgQL_mkl[None, common_params.blk_coord[1], None, common_params.blk_coord[2]]
            tQRgQR = tQRgQR_mkl[None, common_params.blk_coord[1], None, common_params.blk_coord[2]]

        common_params.mPT = mIdx
        qk_params.tQLgQL = tQLgQL
        qk_params.tQRgQR = tQRgQR
        qk_params.tQsQ = tQsQ
        qk_params.tQsQ_rope = tQsQ_rope

        # Lane l holds the row ids of keys l and l + 32 of this CTA's half of the tile (in
        # registers); tile k + 1's ids are loaded before tile k's copies are issued so their
        # latency is hidden.
        tile_n = self.mma_qk_tiler[1]
        cta_base = (common_params.blk_coord[0] % 2) * (tile_n // 2) + cute.arch.lane_idx()
        n0 = mIdx[k_index * tile_n + cta_base]
        n1 = mIdx[k_index * tile_n + cta_base + tile_n // 4]
        k_tile_count_init = k_tile_count
        while k_tile_count > 0:
            r0 = n0
            r1 = n1
            if k_tile_count > 1:
                n0 = mIdx[(k_index + 1) * tile_n + cta_base]
                n1 = mIdx[(k_index + 1) * tile_n + cta_base + tile_n // 4]
            load_q_producer_state, load_k_producer_state = self.load_tma_qk_one_k_tile(
                common_params,
                qk_params,
                k_index,
                k_tile_count,
                load_q_producer_state,
                load_k_producer_state,
                k_tile_count_init == k_tile_count,
                (r0, r1),
            )
            k_index += 1
            k_tile_count -= 1

        return load_q_producer_state, load_k_producer_state

    @cute.jit
    def load_tma_v(
        self,
        common_params: SimpleNamespace,
        v_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        load_v_producer_state: pipeline.PipelineState,
        k_full_state: pipeline.PipelineState,
        v_full_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """Build this work item's V tiles from its K tiles in shared memory (DSMEM bulk copies).

        V block ``(j, k_iter)`` of CTA ``c`` (keys ``[64 k_iter, +64)``, dims ``256 j + 128 c``
        onwards) holds the same bytes, in the same 64 x 128 SW128 layout, as K latent block
        ``2 j + c`` of CTA ``k_iter``. Once its own K tile has landed, each CTA copies its blocks
        ``2 j + c`` into its own V stage and its blocks ``2 j + 1 - c`` into the peer's, both at
        V block ``(j, c)``. When this CTA's V stage has landed, the copies out of this CTA's K
        stage into it and the peer's copies into it are done: the warp then arrives on the K
        stage's empty barrier here and in the peer. Returns the V producer state and the K / V
        full-barrier read states.
        """
        load_k_pipeline = common_params.load_k_pipeline
        load_v_pipeline = common_params.load_v_pipeline
        cta_v = common_params.blk_coord[0] % 2
        peer = cute.arch.block_idx_in_cluster() ^ 1
        blk_bytes = (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        kt0 = k_tile_count
        while k_tile_count > 0:
            load_k_pipeline.sync_object_full.wait(k_full_state.index, k_full_state.phase)
            self._tile_stamp(common_params, kt0 - k_tile_count, 18)
            load_v_pipeline.producer_acquire(load_v_producer_state)
            self._tile_stamp(common_params, kt0 - k_tile_count, 19)
            # arrive_and_expect_tx for the four incoming blocks (elects its own thread).
            load_v_pipeline.producer_commit(load_v_producer_state)
            with cute.arch.elect_one():
                # The K stage was written by cp.async (generic proxy); bulk copies read it through
                # the async proxy.
                cute.arch.fence_view_async_shared()
                mbar = cutlass.Int32(
                    load_v_pipeline.producer_get_barrier(load_v_producer_state).toint()
                )
                peer_mbar = map_shared_rank(mbar, peer)
                k_stage_addr = v_params.sKC_addr + (
                    self.iterations_qk_latent * k_full_state.index * blk_bytes
                )
                for j in cutlass.range_constexpr(self.iterations_pv_n):
                    v_blk = j + self.iterations_pv_n * (
                        cta_v + self.iterations_pv_k * load_v_producer_state.index
                    )
                    dst = v_params.sVC_addr + v_blk * blk_bytes
                    bulk_copy_s2s(dst, k_stage_addr + (2 * j + cta_v) * blk_bytes, blk_bytes, mbar)
                    bulk_copy_s2s(
                        map_shared_rank(dst, peer),
                        k_stage_addr + (2 * j + 1 - cta_v) * blk_bytes,
                        blk_bytes,
                        peer_mbar,
                    )
            load_v_pipeline.sync_object_full.wait(v_full_state.index, v_full_state.phase)
            self._tile_stamp(common_params, kt0 - k_tile_count, 20)
            with cute.arch.elect_one():
                k_empty = load_k_pipeline.sync_object_empty.get_barrier(k_full_state.index)
                cute.arch.mbarrier_arrive(k_empty)
                cute.arch.mbarrier_arrive(k_empty, peer_cta_rank_in_cluster=peer)
            k_full_state.advance()
            v_full_state.advance()
            load_v_producer_state.advance()
            k_tile_count -= 1
        return load_v_producer_state, k_full_state, v_full_state

    @cute.jit
    def issue_q_tma_load(
        self,
        tma_atom_q_latent: cute.CopyAtom,
        tQLgQL: cute.Tensor,
        tQsQ: cute.Tensor,
        tma_atom_q_rope: cute.CopyAtom,
        tQRgQR: cute.Tensor,
        tQsQ_rope: cute.Tensor,
        tma_bar_ptr,
    ):
        """Issue one bounded flattened query-tile load into shared Q stages."""
        for i in cutlass.range_constexpr(self.iterations_qk_latent):
            cute.copy(
                tma_atom_q_latent,
                tQLgQL[None, i],
                tQsQ[None, (i, 0)],
                tma_bar_ptr=tma_bar_ptr,
            )
        for i in cutlass.range_constexpr(self.iterations_qk_rope):
            cute.copy(
                tma_atom_q_rope,
                tQRgQR[None, i],
                tQsQ_rope[None, i],
                tma_bar_ptr=tma_bar_ptr,
            )

    @cute.jit
    def _row_or_zero_fill(self, row: cutlass.Int32):
        """Padding entries (``-1``) read nothing and zero fill: returns ``(row, src_bytes)``."""
        nbytes = cutlass.Int32(16)
        if row < cutlass.Int32(0):
            row = cutlass.Int32(0)
            nbytes = cutlass.Int32(0)
        return row, nbytes

    @cute.jit
    def load_tma_qk_one_k_tile(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        load_q_producer_state: pipeline.PipelineState,
        load_k_producer_state: pipeline.PipelineState,
        load_q: bool,
        rows: tuple,
        q_first=False,
        halves=(0, 1),
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
        """Copy one K tile (latent + rope) of this CTA's keys and, with ``load_q`` (a work
        unit's first tile), load Q: before the K tile with ``q_first`` (the kernel's first unit,
        whose Q stage is free), otherwise after it (the Q stage frees only once the previous
        unit's last QK MMA has read it, while the K ring may already have room).

        With 2-CTA MMA each CTA holds ``N / 2`` keys of the ``N``-key tile; ``rows`` holds the row
        ids of keys ``l`` and ``l + 32`` for lane ``l``.
        """
        if load_q:
            if q_first:
                self._issue_q(common_params, qk_params, k_index, load_q_producer_state)
        load_k_pipeline = common_params.load_k_pipeline
        load_k_pipeline.producer_acquire(load_k_producer_state)
        self._tile_stamp(common_params, k_index, 16)
        for half in halves:
            self.copy_k_rows(
                qk_params.kv_base,
                qk_params.sKC_addr,
                qk_params.sKR_addr,
                load_k_producer_state.index,
                rows[half],
                half,
            )
        load_k_pipeline.producer_commit(load_k_producer_state)
        self._tile_stamp(common_params, k_index, 17)
        load_k_producer_state.advance()
        if load_q:
            if not q_first:
                self._issue_q(common_params, qk_params, k_index, load_q_producer_state)
            load_q_producer_state.advance()

        return load_q_producer_state, load_k_producer_state

    @cute.jit
    def _issue_q(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_index: cutlass.Int32,
        load_q_producer_state: pipeline.PipelineState,
    ):
        """Acquire the Q stage and issue the unit's Q TMA loads."""
        load_q_pipeline = common_params.load_q_pipeline
        tma_bar_ptr = load_q_pipeline.producer_get_barrier(load_q_producer_state)
        load_q_pipeline.producer_acquire(load_q_producer_state)
        self._tile_stamp(common_params, k_index, 21)
        self.issue_q_tma_load(
            qk_params.tma_atom_q_latent,
            qk_params.tQLgQL,
            qk_params.tQsQ,
            qk_params.tma_atom_q_rope,
            qk_params.tQRgQR,
            qk_params.tQsQ_rope,
            tma_bar_ptr,
        )

    @cute.jit
    def copy_k_rows(
        self,
        kv_base: cutlass.Int64,
        sKC_addr: cutlass.Int32,
        sKR_addr: cutlass.Int32,
        stage: cutlass.Int32,
        row: cutlass.Int32,
        half: int,
    ):
        """Copy keys ``[32 half, 32 half + 32)`` of this CTA's half of a K tile into K ``stage``.

        Lane ``l`` holds the row id of key ``32 half + l``. Latent: four keys per instruction,
        eight lanes per key; each lane computes its key's address once and copies 16-byte unit
        ``l % 8`` of all four 128-column chunks (SW128: the unit is XORed with ``key % 8``).
        Rope: eight keys per instruction, four lanes per key (SW64: unit XOR ``(key // 2) % 4``).
        """
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        unit = lane % 8
        sub = lane // 8
        lat_base = sKC_addr + self.iterations_qk_latent * stage * blk_bytes
        for g in cutlass.range_constexpr(8):
            r, nbytes = self._row_or_zero_fill(cute.arch.shuffle_sync(row, 4 * g + sub))
            kk = 32 * half + 4 * g + sub
            src = kv_base + cutlass.Int64(r) * row_bytes + unit * 16
            dst = lat_base + kk * lat_cols + (unit ^ (kk % 8)) * 16
            for i in cutlass.range_constexpr(self.iterations_qk_latent):
                cp_async_16_zfill(dst + i * blk_bytes, src + i * lat_cols, nbytes)
        rope_unit = lane % 4
        rope_sub = lane // 4
        rope_base = sKR_addr + stage * (keys * self.rope_dim)
        for g in cutlass.range_constexpr(4):
            r, nbytes = self._row_or_zero_fill(cute.arch.shuffle_sync(row, 8 * g + rope_sub))
            kk = 32 * half + 8 * g + rope_sub
            cp_async_16_zfill(
                rope_base + kk * self.rope_dim + (rope_unit ^ ((kk // 2) % 4)) * 16,
                kv_base + cutlass.Int64(r) * row_bytes + self.latent_dim + rope_unit * 16,
                nbytes,
            )

    @cute.jit
    def _mask_pair(self, tTR_rAcc, tTR_tS, tTR_tS0, list_bound, keep_words):
        """Mask the scores of keys this thread's row did not select (``keep_words``, see
        ``_pair_keep_words``) or past the list (``list_bound`` in the column's 64-key half).
        ``tTR_tS0`` is thread 0's partition: a thread's columns are thread 0's in its half, so
        each element's bit position is static."""
        half = self.mma_qk_tiler[1] // 2
        upper = (tTR_tS[0][1] // half) & 1
        w_lo = keep_words[0] + (keep_words[2] - keep_words[0]) * upper
        w_hi = keep_words[1] + (keep_words[3] - keep_words[1]) * upper
        if cutlass.const_expr(self.pair_mask_fold):
            # Bit c of the half's words stays set where c < list_bound.
            lo_n = cutlass.max(cutlass.min(list_bound, 32), 0)
            hi_n = cutlass.max(cutlass.min(list_bound - 32, 32), 0)
            lo_keep = cutlass.Int32(-1)
            if lo_n < 32:
                lo_keep = (cutlass.Int32(1) << lo_n) - cutlass.Int32(1)
            hi_keep = cutlass.Int32(-1)
            if hi_n < 32:
                hi_keep = (cutlass.Int32(1) << hi_n) - cutlass.Int32(1)
            w_lo = w_lo & lo_keep
            w_hi = w_hi & hi_keep
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                c = cutlass.const_expr(tTR_tS0[i][1] % half)
                w = w_lo if cutlass.const_expr(c < 32) else w_hi
                bit = cutlass.const_expr((1 << (c % 32)) - ((1 << 32) if c % 32 == 31 else 0))
                keep = (w & cutlass.Int32(bit)) != 0
                tTR_rAcc[i] = tTR_rAcc[i] if keep else self.acc_dtype(-1.0e6)
        else:
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                c = cutlass.const_expr(tTR_tS0[i][1] % half)
                w = w_lo if cutlass.const_expr(c < 32) else w_hi
                keep = ((w >> (c % 32)) & 1) != 0
                tTR_rAcc[i] = tTR_rAcc[i] if keep & (list_bound > c) else self.acc_dtype(-1.0e6)

    # The extension events' block (``trace_tiles_ext``), in words from ``tile_trace``.
    TILE_TRACE_EXT_WORDS = (14592 - 3000) * 8

    @cute.jit
    def _tile_stamp(self, common_params: SimpleNamespace, tile, ev: int, lead=True, ext=False):
        """With ``trace_tiles``: the SM clock at event ``ev`` (< 32) of tile ``tile`` of CTA
        ``trace_cta``'s work units (``common_params.tile_base`` tiles before this unit), in word
        ``t * 32 + ev`` (``t < 64``) of ``common_params.tile_trace`` (lane 0 of the calling
        warp, where ``lead``). ``ext``: an extension event (``trace_tiles_ext``), in the second
        block: 0 / 1 K loader before its K stage acquire / copies start, 2 softmax before the
        order barrier, 3 / 4 before / after its P stage acquire, 5 V warp before the stage's QK
        wait, 6 correction warp before the tile's factor, 7 / 8 before O half 0 / 1's wait, 9 QK
        warp before its S stage acquire, 10 PV warp before its P wait."""
        if cutlass.const_expr(self.trace_tiles and (not ext or self.trace_tiles_ext)):
            t = common_params.tile_base + tile
            if cute.arch.block_idx()[0] == self.trace_cta and cute.arch.lane_idx() == 0 and t < 64:
                if lead:
                    base = self.TILE_TRACE_EXT_WORDS if ext else 0
                    st_global_u32(
                        common_params.tile_trace + cutlass.Int64(base + t * 32 + ev) * 4,
                        clock_lo(),
                    )

    @cute.jit
    def mma(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        tiled_mma_qk: cute.TiledMma,
        load_q_consumer_state: pipeline.PipelineState,
        load_k_consumer_state: pipeline.PipelineState,
        mma_s_producer_state: pipeline.PipelineState,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """MMA-QK warp body (W8). Issues K mma_qk calls producing S to TMEM.

        Split from the previous fused mma_qk_pv: PV is now handled by
        mma_pv_warp_body on W11.
        """

        tSrQ = tiled_mma_qk.make_fragment_A(qk_params.sQ)
        tSrQ_rope = tiled_mma_qk.make_fragment_A(qk_params.sQ_rope)
        tSrKC = tiled_mma_qk.make_fragment_B(qk_params.sKC)
        tSrKC_rope = tiled_mma_qk.make_fragment_B(qk_params.sKC_rope)

        tStS_shape = tiled_mma_qk.partition_shape_C(cute.select(self.mma_qk_tiler, mode=[0, 1]))
        tStS_staged_fake = tiled_mma_qk.make_fragment_C(cute.append(tStS_shape, self.mma_s_stage))
        # use real tmem ptr for tStS
        tStS_staged = cute.make_tensor(common_params.tmem_ptr, tStS_staged_fake.layout)

        # set more parameters
        qk_params.tSrQ = tSrQ
        qk_params.tSrQ_rope = tSrQ_rope
        qk_params.tSrKC = tSrKC
        qk_params.tSrKC_rope = tSrKC_rope
        qk_params.tStS_staged = tStS_staged

        load_q_pipeline = common_params.load_q_pipeline
        if common_params.is_leader_cta:
            load_q_release_state = load_q_consumer_state.clone()

            load_q_pipeline.consumer_wait(load_q_consumer_state)
            self._tile_stamp(common_params, 0, 22)
            load_q_consumer_state.advance()
            kt0 = k_tile_count
            while k_tile_count > 0:
                (
                    tiled_mma_qk,
                    load_q_consumer_state,
                    load_k_consumer_state,
                    mma_s_producer_state,
                ) = self.mma_qk(
                    common_params,
                    qk_params,
                    tiled_mma_qk,
                    load_q_consumer_state,
                    load_k_consumer_state,
                    mma_s_producer_state,
                    wait_q=False,
                    tile=self._tile_index(kt0 - k_tile_count, load_k_consumer_state, common_params),
                )
                k_tile_count = self._tiles_left(k_tile_count, load_k_consumer_state)
            # release q consumer states
            load_q_pipeline.consumer_release(load_q_release_state)
            load_q_release_state.advance()
            # NOTE: mma_pv (mainloop + epilog) is now handled by warp 11 (mma_pv_warp_body).
        else:
            load_k_consumer_state = self.forward_stage_completion(
                common_params.load_k_pipeline,
                common_params.load_k_peer,
                load_k_consumer_state,
                k_tile_count,
            )

        return (
            tiled_mma_qk,
            load_q_consumer_state,
            load_k_consumer_state,
            mma_s_producer_state,
        )

    # A tile descriptor (``tile_desc``), one word per tile, written by whoever feeds the K
    # stages and read by every other attention role through :meth:`_tile_desc` and the
    # ``_desc_*`` accessors only: the valid keys of each CTA's half of the pair tile (two
    # counts: a feeder that takes each CTA's keys from that CTA's own source fills the halves
    # apart); a flag for its unit's last tile and one for its first; the tile's index in its
    # row; and what becomes of the unit's output, the same in all its tiles: by default the
    # row's output; with the cut flag the unit is one of the two pieces of a cut row with
    # keys, whose partial output goes to the cut-row combine (the tail flag: the row's second
    # piece); with the void flag it is a piece without keys, one tile of masked keys whose
    # output is dropped (every unit has a tile, so no role needs a unit's size before its
    # first one). Whole-row plans set none of the three.
    DESC_HALF_BITS = 7
    DESC_LAST_BIT = 14
    DESC_FIRST_BIT = 15
    DESC_CUT_BIT = 16
    DESC_TAIL_BIT = 17
    DESC_VOID_BIT = 18
    DESC_INDEX_SHIFT = 19
    DESC_INDEX_MASK = 0xFFF

    def _tile_desc(self, seq):
        """``tile_desc``: the descriptor of this CTA's tile number ``seq`` (counted from the
        launch's first attention tile), the same in every lane. A role reads it after a wait
        that the tile's K stage commit precedes. A subclass provides it."""
        raise NotImplementedError

    @cute.jit
    def _desc_last(self, desc: cutlass.Int32) -> cutlass.Int32:
        """1 if the tile of descriptor ``desc`` is its unit's last."""
        return (desc >> self.DESC_LAST_BIT) & 1

    @cute.jit
    def _desc_half(self, desc: cutlass.Int32, half) -> cutlass.Int32:
        """Valid keys of CTA ``half``'s half of the pair tile of descriptor ``desc``."""
        return (desc >> (self.DESC_HALF_BITS * half)) & ((1 << self.DESC_HALF_BITS) - 1)

    @cute.jit
    def _desc_valid(self, desc: cutlass.Int32) -> cutlass.Int32:
        """Valid keys of the pair tile of descriptor ``desc`` (both halves)."""
        return self._desc_half(desc, 0) + self._desc_half(desc, 1)

    @cute.jit
    def _desc_plain(self, desc: cutlass.Int32) -> cutlass.Int32:
        """1 if the tile of descriptor ``desc`` takes the softmax's plain form: not its unit's
        last, and (``concurrent``) both halves full."""
        plain = 1 - self._desc_last(desc)
        if cutlass.const_expr(self.concurrent):
            plain = plain * cutlass.Int32(self._desc_valid(desc) == self.mma_qk_tiler[1])
        return plain

    @cute.jit
    def _desc_counts(self, desc: cutlass.Int32):
        """``(tiles left, first tiles left)`` as a counted tile loop reads them, from a tile's
        descriptor: 1 left at its unit's last tile, else 2; the two are equal only at the
        unit's first tile."""
        left = 2 - self._desc_last(desc)
        return left, left + 1 - ((desc >> self.DESC_FIRST_BIT) & 1)

    @cute.jit
    def _epilogue_desc(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
        desc: cutlass.Int32,
    ) -> pipeline.PipelineState:
        """``tile_desc``: the epilogue of the unit whose last tile has descriptor ``desc``.
        Here every unit is a whole row (:meth:`epilogue`)."""
        return self.epilogue(common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max)

    @cute.jit
    def _tiles_left(self, k_tile_count: cutlass.Int32, state: pipeline.PipelineState):
        """A role's tiles left in its unit after the tile it just finished: one fewer; with
        ``tile_desc`` (``k_tile_count`` is 1 at the unit's start) 1 until the tile whose
        descriptor says it is its row's last. ``state``: a pipeline state the role advanced
        once per tile, the finished tile's included."""
        if cutlass.const_expr(self.tile_desc):
            return 1 - self._desc_last(self._tile_desc(state.count - 1))
        return k_tile_count - 1

    @cute.jit
    def _tile_index(self, tile, state: pipeline.PipelineState, common_params: SimpleNamespace):
        """The index in its unit of the tile a role is at, for its trace events: ``tile``; with
        ``tile_desc`` from ``state`` (advanced once per finished tile) and the unit's first
        tile's number (``common_params.tile_base``)."""
        if cutlass.const_expr(self.tile_desc and self.trace_tiles):
            return state.count - common_params.tile_base
        return tile

    @cute.jit
    def forward_stage_completion(
        self,
        load_pipeline: pipeline.PipelineAsyncUmma,
        peer_full: pipeline.MbarrierArray,
        state: pipeline.PipelineState,
        k_tile_count: cutlass.Int32,
    ) -> pipeline.PipelineState:
        """Peer CTA: signal the leader's ``peer_full`` barrier once each local stage has landed."""
        leader_rank = cute.arch.block_idx_in_cluster() // 2 * 2
        while k_tile_count > 0:
            load_pipeline.consumer_wait(state)
            with cute.arch.elect_one():
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(
                    peer_full.get_barrier(state.index), peer_cta_rank_in_cluster=leader_rank
                )
            state.advance()
            k_tile_count = self._tiles_left(k_tile_count, state)
        return state

    @cute.jit
    def mma_pv_warp_body(
        self,
        common_params: SimpleNamespace,
        pv_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        tiled_mma_pv: cute.TiledMma,
        load_v_consumer_state: pipeline.PipelineState,
        p_mma_consumer_state: pipeline.PipelineState,
        mma_o_producer_state: pipeline.PipelineState,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """PV-only MMA warp body (W11). Runs K mma_pv calls - one per k-tile.

        W11 owns TMEM lifetime; allocate/free happen in the caller __call__
        branch around this loop. ACCUMULATE=False is set once before the loop;
        each mma_pv accumulates into the same TMEM O region across k-tiles.
        """
        tOrP = tiled_mma_pv.make_fragment_A(pv_params.sP)
        tOrVC = tiled_mma_pv.make_fragment_B(pv_params.sVC)

        tOtO_shape = tiled_mma_pv.partition_shape_C(cute.select(self.mma_pv_tiler, mode=[0, 1]))
        tOtO = tiled_mma_pv.make_fragment_C(tOtO_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                common_params.L // self.mma_pv_tiler[1],
                stride=self.mma_pv_tiler[1] // self.warps_in_n,
            ),
        )
        tOtO_staged = cute.make_tensor(common_params.tmem_ptr + self.tmem_o_offset, tOtO_layout)

        pv_params.tOrP = tOrP
        pv_params.tOrVC = tOrVC
        pv_params.tOtO_staged = tOtO_staged

        # mma O accumulates across k-tiles, set ACCUMULATE=False once before loop.
        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)

        if common_params.is_leader_cta:
            kt0 = k_tile_count
            while k_tile_count > 0:
                (
                    tiled_mma_pv,
                    load_v_consumer_state,
                    p_mma_consumer_state,
                    mma_o_producer_state,
                ) = self.mma_pv(
                    common_params,
                    pv_params,
                    tiled_mma_pv,
                    load_v_consumer_state,
                    p_mma_consumer_state,
                    mma_o_producer_state,
                    tile=self._tile_index(kt0 - k_tile_count, load_v_consumer_state, common_params),
                )
                k_tile_count = self._tiles_left(k_tile_count, load_v_consumer_state)
        else:
            load_v_consumer_state = self.forward_stage_completion(
                common_params.load_v_pipeline,
                common_params.load_v_peer,
                load_v_consumer_state,
                k_tile_count,
            )

        return (
            tiled_mma_pv,
            load_v_consumer_state,
            p_mma_consumer_state,
            mma_o_producer_state,
        )

    @cute.jit
    def mma_qk(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        tiled_mma_qk: cute.TiledMma,
        load_q_consumer_state: pipeline.PipelineState,
        load_k_consumer_state: pipeline.PipelineState,
        mma_s_producer_state: pipeline.PipelineState,
        wait_q: bool,
        tile=0,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """Compute one k-tile of mma for Q*K^T. Updates the tiled MMA QK and pipeline states.

        :param qk_params: The qk parameters
        :type qk_params: SimpleNamespace
        :param tiled_mma_qk: The tiled mma qk
        :type tiled_mma_qk: cute.TiledMma
        :param load_q_consumer_state: The load q consumer state
        :type load_q_consumer_state: pipeline.PipelineState
        :param load_k_consumer_state: The load k consumer state
        :type load_k_consumer_state: pipeline.PipelineState
        :param mma_s_producer_state: The mma s producer state
        :type mma_s_producer_state: pipeline.PipelineState

        :return: The tiled mma qk, the load q consumer state, the load k consumer state, and the mma s producer state
        :rtype: tuple[cute.TiledMma, pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]
        """
        tStS = qk_params.tStS_staged[None, None, None, mma_s_producer_state.index]

        self._tile_stamp(common_params, tile, 9, ext=True)
        qk_params.mma_s_pipeline.producer_acquire(mma_s_producer_state)
        self._tile_stamp(common_params, tile, 29)
        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
        load_q_pipeline = common_params.load_q_pipeline
        load_k_pipeline = common_params.load_k_pipeline
        if cutlass.const_expr(wait_q):
            load_q_pipeline.consumer_wait(load_q_consumer_state)
        load_k_pipeline.consumer_wait(load_k_consumer_state)
        self._tile_stamp(common_params, tile, 30)
        common_params.load_k_peer.wait(load_k_consumer_state.index, load_k_consumer_state.phase)
        # The stages were written by cp.async (generic proxy) and are read by UMMA (async proxy).
        cute.arch.fence_view_async_shared()
        self._tile_stamp(common_params, tile, 0)
        if cutlass.const_expr(self.umma_ptx):
            self._mma_qk_ptx(
                qk_params, tStS, load_k_consumer_state.index, self._rope_key(load_k_consumer_state)
            )
        else:
            for q_stage in range(self.iterations_qk_latent):
                kc_stage = load_k_consumer_state.index
                for k_block in cutlass.range_constexpr(cute.size(qk_params.tSrQ.shape[2])):
                    cute.gemm(
                        tiled_mma_qk,
                        tStS,
                        qk_params.tSrQ[None, None, k_block, (q_stage, 0)],
                        qk_params.tSrKC[None, None, k_block, (q_stage, kc_stage)],
                        tStS,
                    )
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)

            for q_stage in range(self.iterations_qk_rope):
                kc_stage = load_k_consumer_state.index
                for k_block in cutlass.range_constexpr(self.rope_dim // tiled_mma_qk.shape_mnk[2]):
                    cute.gemm(
                        tiled_mma_qk,
                        tStS,
                        qk_params.tSrQ_rope[None, None, k_block, q_stage],
                        qk_params.tSrKC_rope[None, None, k_block, kc_stage],
                        tStS,
                    )
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
        self._qk_release(common_params, load_k_consumer_state)
        load_k_consumer_state.advance()
        if cutlass.const_expr(wait_q):
            load_q_consumer_state.advance()

        qk_params.mma_s_pipeline.producer_commit(mma_s_producer_state)
        self._tile_stamp(common_params, tile, 1)
        mma_s_producer_state.advance()
        return (
            tiled_mma_qk,
            load_q_consumer_state,
            load_k_consumer_state,
            mma_s_producer_state,
        )

    def _rope_key(self, load_k_consumer_state):
        """What :meth:`_mma_qk_ptx` gets to find a tile's rope stage: the tile's position in the
        K ring's sequence (a subclass may carry the rope stage itself)."""
        return load_k_consumer_state.count

    def _qk_release(self, common_params: SimpleNamespace, load_k_consumer_state):
        """The QK MMA's commit of K stage ``load_k_consumer_state``: it frees the stage, or with
        ``kv_inplace`` marks its QK done (the V pipeline's empty barrier)."""
        if cutlass.const_expr(self.kv_inplace):
            common_params.load_v_pipeline.consumer_release(load_k_consumer_state)
        else:
            common_params.load_k_pipeline.consumer_release(load_k_consumer_state)

    @cute.jit
    def mma_pv(
        self,
        common_params: SimpleNamespace,
        pv_params: SimpleNamespace,
        tiled_mma_pv: cute.TiledMma,
        load_v_consumer_state: pipeline.PipelineState,
        p_mma_consumer_state: pipeline.PipelineState,
        mma_o_producer_state: pipeline.PipelineState,
        tile=0,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """Compute one k-tile of mma for P*V. Updates the tiled mma pv and pipeline states.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param pv_params: The pv parameters
        :type pv_params: SimpleNamespace
        :param tiled_mma_pv: The tiled mma pv
        :type tiled_mma_pv: cute.TiledMma
        :param load_v_consumer_state: The load v consumer state
        :type load_v_consumer_state: pipeline.PipelineState
        :param p_mma_consumer_state: The P MMA consumer state
        :type p_mma_consumer_state: pipeline.PipelineState
        :param mma_o_producer_state: The MMA o producer state
        :type mma_o_producer_state: pipeline.PipelineState

        :return: The tiled mma pv, the load v consumer state, the P MMA consumer state, and the MMA o producer state
        :rtype: tuple[cute.TiledMma, pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]
        """

        self._tile_stamp(common_params, tile, 10, ext=True)
        pv_params.p_mma_pipeline.consumer_wait(p_mma_consumer_state)
        self._tile_stamp(common_params, tile, 2)
        load_v_pipeline = common_params.load_v_pipeline
        accumulate_flag = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
        mma_o_pipeline = pv_params.mma_o_pipeline

        load_v_pipeline.consumer_wait(load_v_consumer_state)
        common_params.load_v_peer.wait(load_v_consumer_state.index, load_v_consumer_state.phase)
        if cutlass.const_expr(self.v_gather or self.kv_inplace):
            # Written by cp.async (generic proxy), read by UMMA (async proxy).
            cute.arch.fence_view_async_shared()
        self._tile_stamp(common_params, tile, 3)
        vc_stage = load_v_consumer_state.index
        for acc_stage in cutlass.range_constexpr(self.iterations_pv_n):
            mma_o_pipeline.producer_acquire(mma_o_producer_state)
            self._tile_stamp(common_params, tile, 4 + acc_stage)
            if cutlass.const_expr(self.umma_ptx):
                self._mma_pv_ptx(
                    pv_params,
                    acc_stage,
                    p_mma_consumer_state.index,
                    vc_stage,
                    cutlass.Int32(accumulate_flag),
                )
                # Later tiles accumulate into O.
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
            else:
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, accumulate_flag)
                for p_stage in range(self.iterations_pv_k):
                    tOtO = pv_params.tOtO_staged[None, None, None, acc_stage]
                    for k_block in cutlass.range_constexpr(pv_params.tOrP.shape[2]):
                        cute.gemm(
                            tiled_mma_pv,
                            tOtO,
                            pv_params.tOrP[
                                None,
                                None,
                                k_block,
                                (p_stage, p_mma_consumer_state.index),
                            ],
                            pv_params.tOrVC[None, None, k_block, ((acc_stage, p_stage), vc_stage)],
                            tOtO,
                        )
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)

            mma_o_pipeline.producer_commit(mma_o_producer_state)
            mma_o_producer_state.advance()
        if cutlass.const_expr(self.kv_inplace):
            common_params.load_k_pipeline.consumer_release(load_v_consumer_state)
        else:
            load_v_pipeline.consumer_release(load_v_consumer_state)
        self._tile_stamp(common_params, tile, 6)
        load_v_consumer_state.advance()
        pv_params.p_mma_pipeline.consumer_release(p_mma_consumer_state)
        p_mma_consumer_state.advance()

        return (
            tiled_mma_pv,
            load_v_consumer_state,
            p_mma_consumer_state,
            mma_o_producer_state,
        )

    # Shared-memory descriptor high words (layout type, SBO, version, LBO) of the attention's
    # MMA operands, as cute builds them for these layouts: 128-byte swizzled K-major tiles of 8
    # rows x 128 B (Q / K latent, SBO 1024 B), 64-byte swizzled ones (Q / K rope, P; SBO 512 B),
    # and V read MN-major from its 128-byte swizzled stage.
    DESC_SW128_K = 0x4000404000010000
    DESC_SW64_K = 0x8000402000010000
    DESC_SW128_MN = 0x4000404000000000
    # 32-byte swizzled K-major tiles of 8 rows x 32 B (P with 32 keys per CTA; SBO 256 B).
    DESC_SW32_K = 0xC000401000010000

    def _check_umma_ptx(self):
        """The operand geometry the PTX issue (_mma_qk_ptx / _mma_pv_ptx) encodes."""
        assert self.mma_qk_tiler in ((128, 128, 128), (128, 64, 128)), self.mma_qk_tiler
        assert self.mma_pv_tiler == (128, 256, self.mma_qk_tiler[1] // 2), self.mma_pv_tiler
        assert (self.latent_dim, self.rope_dim) == (512, 64)
        assert self.q_dtype.width == 8 and self.k_dtype.width == 8 and self.v_dtype.width == 8
        assert self.acc_dtype == cutlass.Float32

    def _mma_qk_ptx(self, qk_params: SimpleNamespace, tStS: cute.Tensor, kc_stage, k_count=None):
        """A tile's 18 QK MMAs (16 latent, 2 rope; M 128 over the pair, N 128 keys, K 32 each) in
        one PTX block from one elected thread. Each CTA holds 64 rows of A and 64 keys of B: a
        latent K block (128 B of K) of either is 64 x 128 B = 0x200 descriptor units (16 B), a
        k-block step 32 B; a K stage is ``iterations_qk_latent`` blocks, a rope stage 64 x 64 B.
        The first MMA overwrites S."""
        u = cute.arch.make_warp_uniform
        kc_stage = u(kc_stage)
        # Keys per CTA: a latent block of K is ``keys`` x 128 B (8 descriptor units per key).
        keys = self.mma_qk_tiler[1] // 2
        latent = [
            (0, qs * 0x200 + kb * 2, 2, qs * (8 * keys) + kb * 2)
            for qs in range(self.iterations_qk_latent)
            for kb in range(4)
        ]
        rope = [(1, kb * 2, 3, kb * 2) for kb in range(self.rope_dim // 32)]
        # Warp-collective: computed by the whole warp, before electing the issuing thread.
        d_tmem = u(tStS.iterator.toint())
        addrs = [
            u(qk_params.sQ.iterator.toint()),
            u(qk_params.sQ_rope.iterator.toint()),
            u(qk_params.sKC.iterator.toint()) + kc_stage * (self.iterations_qk_latent * keys * 128),
            u(qk_params.sKC_rope.iterator.toint()) + kc_stage * (keys * self.rope_dim),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW128_K, self.DESC_SW64_K, self.DESC_SW128_K, self.DESC_SW64_K],
                latent + rope,
                # Instruction descriptor: F32 D, E4M3 A / B, both K-major, N keys, M 128.
                (1 << 4) | ((self.mma_qk_tiler[1] >> 3) << 17) | ((128 >> 4) << 24),
                0,
            )

    def _mma_pv_ptx(
        self, pv_params: SimpleNamespace, acc_stage: int, p_stage, vc_stage, accumulate
    ):
        """O half ``acc_stage``'s 4 PV MMAs (M 128 over the pair, N 256 dims, K 32 keys each) in
        one PTX block from one elected thread: A = P (64 heads x 64 keys per p-stage block, 4 KB,
        two blocks per P stage of 8 KB), B = V read MN-major (per CTA 128 dims of this O half
        over 128 keys; a k-block of 32 keys is 4 KB, a p-stage 16 KB, an O half 8 KB, a V stage
        32 KB). The first MMA accumulates into O iff ``accumulate``."""
        u = cute.arch.make_warp_uniform
        mmas = [
            (0, ps * 256 + kb * 2, 1, acc_stage * 512 + ps * 1024 + kb * 256)
            for ps in range(self.iterations_pv_k)
            for kb in range(2)
        ]
        # Warp-collective: computed by the whole warp, before electing the issuing thread.
        d_tmem = u(pv_params.tOtO_staged[None, None, None, acc_stage].iterator.toint())
        addrs = [
            u(pv_params.sP.iterator.toint()) + u(p_stage) * 8192,
            u(pv_params.sVC.iterator.toint()) + u(vc_stage) * 32768,
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW64_K, self.DESC_SW128_MN],
                mmas,
                # F32 D, E4M3 A / B, A K-major, B MN-major, N 256, M 128.
                (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((128 >> 4) << 24),
                accumulate,
            )

    @cute.jit
    def softmax_advance_to_next_group(
        self,
        common_params: SimpleNamespace,
        p_mma_producer_state: pipeline.PipelineState,
        mma_s_consumer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """Advance the P MMA producer, MMA s consumer and P correction producer states to the next group."""
        p_mma_producer_state.advance()
        mma_s_consumer_state.advance()
        p_cor_producer_state.advance()
        common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
        return p_mma_producer_state, mma_s_consumer_state, p_cor_producer_state

    @cute.jit
    def compute(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        mma_s_consumer_state: pipeline.PipelineState,
        p_mma_producer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
        is_second_compute_warp: bool | cutlass.Boolean,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """Compute warp to compute the result of softmax, rescale, and epilogue. Updates the related pipeline states.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param softmax_params: The softmax parameters
        :type softmax_params: SimpleNamespace
        :param k_index: The index of the k-tile
        :type k_index: cutlass.Int32
        :param k_tile_count: The number of k-tiles
        :type k_tile_count: cutlass.Int32
        :param mma_s_consumer_state: The MMA s consumer state
        :type mma_s_consumer_state: pipeline.PipelineState
        :param p_mma_producer_state: The P MMA producer state
        :type p_mma_producer_state: pipeline.PipelineState
        :param p_cor_producer_state: The P correction producer state
        :type p_cor_producer_state: pipeline.PipelineState
        :param is_second_compute_warp: True for g1 (odd k-tiles), False for g0
        :type is_second_compute_warp: bool | cutlass.Boolean

        :return: The MMA s consumer state, the P MMA producer state, and the P correction producer state
        :rtype: tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]
        """

        k_tile_total = cute.ceil_div(common_params.K, self.mma_qk_tiler[1])

        # 2softmax: row_max initialised from the init seed (-inf) - same value
        # that init_p_cor_metadata writes to peer-readable TMEM below, so the
        # first tile's load_other_group_metadata + fmax(row_max_new, peer) gives
        # the correct identity for online softmax.
        row_max = self.acc_dtype(self.init_row_max)
        row_sum = self.acc_dtype(0)
        correction_factor = self.acc_dtype(1)
        k_tile_count_init = k_tile_count
        odd_k_tile = k_tile_count_init % 2 == 1
        # 2softmax: g0 takes even k-tiles, g1 takes odd k-tiles. g1 advances all
        # pipeline states once at entry to start on stage 1 (one stage per group).
        if is_second_compute_warp:
            k_index = k_index + 1
            k_tile_count = k_tile_count // 2
        else:
            k_tile_count = (k_tile_count + 1) // 2  # g0 takes the extra tile if odd
        common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)

        # Seed this group's home p_cor TMEM stage so the FIRST tile's peer-read
        # in load_other_group_metadata returns (row_max=-inf, row_sum=0) instead
        # of uninitialised TMEM. Must run after producer_acquire so this group
        # owns its stage write.
        if is_second_compute_warp:
            self.init_p_cor_metadata(common_params, softmax_params, p_cor_producer_state)
            self.softmax_order_bar_0.arrive()
        # The first tile that can contain a key at or beyond this query tile's
        # earliest causal bound.  A flat M tile starts at row q_tile * M, so
        # floor(row / H) is its earliest query token.  Later query tiles can
        # therefore keep more fully dense K tiles on the compile-time unmasked
        # path.  The token division is outside the per-score loop (and is
        # replicated by each participating CTA/compute group); tile_n is a
        # static power of two, so the remaining division is a shift.
        tile_n = self.mma_qk_tiler[1]
        first_q_token = cutlass.Int32(0)
        if cutlass.const_expr(self.num_q_tiles > 1):
            first_q_token = (common_params.blk_coord[1] * self.mma_qk_tiler[0]) // self.num_heads
        if cutlass.const_expr(common_params.kv_bounds is not None):
            # Helix bounds can start at K - q_len, before the causal bound.
            first_mask_tile_idx = cutlass.max(
                (common_params.K - common_params.q_len) // tile_n,
                cutlass.Int32(0),
            )
        else:
            first_mask_tile_idx = cutlass.max(
                (common_params.K - common_params.q_len + 1 + first_q_token) // tile_n,
                cutlass.Int32(0),
            )

        if cutlass.const_expr(self.list_mask):
            first_mask_tile_idx = self._list_first_masked_tile(common_params)

        # The non-split two-softmax path still needs its global final tile in
        # phase 2 for final metadata exchange, even when that tile is dense.
        # Masking itself remains controlled by first_mask_tile_idx below.
        first_phase_2_tile_idx = cutlass.min(first_mask_tile_idx, k_tile_total - 1)

        # Phase 1: pure unmasked bulk tiles (all columns strictly < min k_bound).
        # 2softmax: each group steps by 2 k-tiles; phase boundaries respect this.
        while k_tile_count > 0 and k_index < first_phase_2_tile_idx:
            # A unit that may be a split (partials in a workspace, or combined in the cluster)
            # ends its softmax at its own last tile; a whole row's ends in phase 2.
            is_local_last_tile = (
                False
                if cutlass.const_expr(common_params.mAccO is None and not self.cluster_combine)
                else k_tile_count == 1
            )
            # g0 owns the chain's last tile when the tile count is odd, g1 when it is even.
            is_order_chain_last_tile = (k_tile_count == 1) & (odd_k_tile != is_second_compute_warp)
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                is_second_compute_warp,
                False,
                is_local_last_tile,
                is_order_chain_last_tile,
            )
            k_index = k_index + 2
            k_tile_count = k_tile_count - 1
            if k_tile_count > 0:
                p_mma_producer_state, mma_s_consumer_state, p_cor_producer_state = (
                    self.softmax_advance_to_next_group(
                        common_params,
                        p_mma_producer_state,
                        mma_s_consumer_state,
                        p_cor_producer_state,
                    )
                )

        # Phase 2: remaining tiles that overlap the causal / K-bound region,
        # including this work-split's final tile.
        while k_tile_count > 0:
            # g0 owns the chain's last tile when the tile count is odd, g1 when it is even.
            is_order_chain_last_tile = (k_tile_count == 1) & (odd_k_tile != is_second_compute_warp)
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                is_second_compute_warp,
                k_index >= first_mask_tile_idx,
                True,
                is_order_chain_last_tile,
            )
            k_index = k_index + 2
            k_tile_count = k_tile_count - 1
            if k_tile_count > 0:
                p_mma_producer_state, mma_s_consumer_state, p_cor_producer_state = (
                    self.softmax_advance_to_next_group(
                        common_params,
                        p_mma_producer_state,
                        mma_s_consumer_state,
                        p_cor_producer_state,
                    )
                )

        if odd_k_tile:
            if is_second_compute_warp:
                # Keep g1 exactly one pipeline entry ahead of g0 at the next
                # logical work item.  When this split has one tile, g1 owns no
                # tile and needs only this single advance.  For larger odd
                # splits it also skips the final g0-owned stage below.
                p_mma_producer_state.advance()
                mma_s_consumer_state.advance()
                p_cor_producer_state.advance()
                if k_tile_count_init > 1:
                    p_mma_producer_state.advance()
                    mma_s_consumer_state.advance()
                    p_cor_producer_state.advance()
        else:
            p_mma_producer_state.advance()
            mma_s_consumer_state.advance()
            p_cor_producer_state.advance()
        if is_second_compute_warp:
            if odd_k_tile:
                self.softmax_order_bar_1.arrive_and_wait()
        else:
            if not odd_k_tile:
                self.softmax_order_bar_0.arrive_and_wait()
        return mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state

    @cute.jit
    def _compute_one(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        mma_s_consumer_state: pipeline.PipelineState,
        p_mma_producer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """:meth:`compute` with ``one_softmax``: this warpgroup takes every K tile of the unit in
        order. The running row max and sum stay in its registers (no order barriers, no read of
        another group's metadata), and each pipeline state advances one stage per tile."""
        if cutlass.const_expr(self.tile_desc):
            return self._compute_desc(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
            )
        k_tile_total = cute.ceil_div(common_params.K, self.mma_qk_tiler[1])
        row_max = self.acc_dtype(self.init_row_max)
        row_sum = self.acc_dtype(0)
        correction_factor = self.acc_dtype(1)
        tile_n = self.mma_qk_tiler[1]
        first_q_token = cutlass.Int32(0)
        if cutlass.const_expr(self.num_q_tiles > 1):
            first_q_token = (common_params.blk_coord[1] * self.mma_qk_tiler[0]) // self.num_heads
        if cutlass.const_expr(common_params.kv_bounds is not None):
            first_mask_tile_idx = cutlass.max(
                (common_params.K - common_params.q_len) // tile_n,
                cutlass.Int32(0),
            )
        else:
            first_mask_tile_idx = cutlass.max(
                (common_params.K - common_params.q_len + 1 + first_q_token) // tile_n,
                cutlass.Int32(0),
            )
        if cutlass.const_expr(self.list_mask):
            first_mask_tile_idx = self._list_first_masked_tile(common_params)
        first_phase_2_tile_idx = cutlass.min(first_mask_tile_idx, k_tile_total - 1)

        # Phase 1: unmasked tiles; phase 2: the tiles the bound masks and the unit's last one.
        while k_tile_count > 0 and k_index < first_phase_2_tile_idx:
            is_local_last_tile = (
                False
                if cutlass.const_expr(common_params.mAccO is None and not self.cluster_combine)
                else k_tile_count == 1
            )
            common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                False,
                False,
                is_local_last_tile,
                False,
            )
            k_index = k_index + 1
            k_tile_count = k_tile_count - 1
        while k_tile_count > 0:
            common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                False,
                k_index >= first_mask_tile_idx,
                True,
                False,
            )
            k_index = k_index + 1
            k_tile_count = k_tile_count - 1
        return mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state

    @cute.jit
    def _compute_desc(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        mma_s_consumer_state: pipeline.PipelineState,
        p_mma_producer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """:meth:`_compute_one` with ``tile_desc``: no tile count; after a tile's S has landed
        its descriptor says how many keys of each half are valid and whether it is the unit's
        last (so this loop waits for S, and the softmax does not again). A unit's last tile takes
        the masked, last-tile form of the softmax (as the counted loop's second phase; each half
        bounded by its own count), every other tile the plain one. (Two loops and no branch
        between the forms: a run-time branch cannot carry the softmax's parameters.)"""
        row_max = self.acc_dtype(self.init_row_max)
        row_sum = self.acc_dtype(0)
        correction_factor = self.acc_dtype(1)
        tile_n = self.mma_qk_tiler[1]
        # (Taken here: the loop cannot carry ``softmax_params``.)
        mma_s_pipeline = softmax_params.mma_s_pipeline
        common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
        mma_s_pipeline.consumer_wait(mma_s_consumer_state)
        desc = self._tile_desc(mma_s_consumer_state.count)
        while self._desc_plain(desc) != 0:
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                False,
                False,
                False,
                False,
                s_landed=True,
            )
            k_index = k_index + 1
            common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
            mma_s_pipeline.consumer_wait(mma_s_consumer_state)
            desc = self._tile_desc(mma_s_consumer_state.count)
        if cutlass.const_expr(self.concurrent):
            # Tiles with a short half before the unit's last one (one CTA's keys ran out first):
            # the masked form, not the last tile's. (A loop of its own: see above.)
            while self._desc_last(desc) == 0:
                (
                    mma_s_consumer_state,
                    p_mma_producer_state,
                    p_cor_producer_state,
                    row_max,
                    row_sum,
                    correction_factor,
                ) = self.softmax(
                    common_params,
                    softmax_params,
                    k_index,
                    mma_s_consumer_state,
                    p_mma_producer_state,
                    p_cor_producer_state,
                    row_max,
                    row_sum,
                    correction_factor,
                    False,
                    True,
                    False,
                    False,
                    desc=desc,
                    s_landed=True,
                )
                k_index = k_index + 1
                common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
                mma_s_pipeline.consumer_wait(mma_s_consumer_state)
                desc = self._tile_desc(mma_s_consumer_state.count)
        (
            mma_s_consumer_state,
            p_mma_producer_state,
            p_cor_producer_state,
            row_max,
            row_sum,
            correction_factor,
        ) = self.softmax(
            common_params,
            softmax_params,
            k_index,
            mma_s_consumer_state,
            p_mma_producer_state,
            p_cor_producer_state,
            row_max,
            row_sum,
            correction_factor,
            False,
            self._desc_valid(desc) < tile_n,
            True,
            False,
            # The unit's keys end at this tile's valid ones, counted per half.
            desc=desc,
            s_landed=True,
        )
        return mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state

    @cute.jit
    def correction(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        p_cor_consumer_state: pipeline.PipelineState,
        mma_o_consumer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
        """Compute warp to compute the result of softmax, rescale, and epilogue. Updates the related pipeline states.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param epilogue_params: The epilogue parameters
        :type epilogue_params: SimpleNamespace
        :param k_index: The index of the k-tile
        :type k_index: cutlass.Int32
        :param k_tile_count: The number of k-tiles
        :type k_tile_count: cutlass.Int32
        :param p_cor_consumer_state: The P correction consumer state
        :type p_cor_consumer_state: pipeline.PipelineState
        :param mma_o_consumer_state: The MMA o consumer state
        :type mma_o_consumer_state: pipeline.PipelineState

        :return: The P correction consumer state, and the MMA o consumer state
        :rtype: tuple[pipeline.PipelineState, pipeline.PipelineState]
        """

        k_tile_count_init = k_tile_count
        while k_tile_count > 0:
            if cutlass.const_expr(self.trace_tiles_ext):
                self._tile_stamp(
                    common_params,
                    self._tile_index(
                        k_tile_count_init - k_tile_count, p_cor_consumer_state, common_params
                    ),
                    6,
                    common_params.tidx % (self.num_compute_warps * self.threads_per_warp) == 0,
                    ext=True,
                )
            p_cor_consumer_state, row_sum, row_max, correction_factor, no_correction = (
                self.get_correction_factor(common_params, p_cor_consumer_state)
            )
            if cutlass.const_expr(self.tile_desc):
                # The tile's place in its unit from its descriptor (the counts below then read
                # as: 1 left at the unit's last tile, else 2; equal to the first count only at
                # the unit's first tile).
                desc = self._tile_desc(p_cor_consumer_state.count - 1)
                k_tile_count, k_tile_count_init = self._desc_counts(desc)
            tile = self._tile_index(
                k_tile_count_init - k_tile_count, p_cor_consumer_state, common_params
            )
            if cutlass.const_expr(self.tile_desc and self.trace_tiles):
                tile = tile - 1
            lead_warp = common_params.tidx % (self.num_compute_warps * self.threads_per_warp) == 0
            self._tile_stamp(common_params, tile, 14, lead_warp)
            if cutlass.const_expr(getattr(common_params, "dry", None) is not None):
                # A rehearsal unit (code_warmup) rescales O at every tile, so the rescale's code
                # runs as well.
                if common_params.dry != 0:
                    no_correction = cutlass.Int32(0)
            if k_tile_count_init != k_tile_count:
                mma_o_consumer_state = self.rescale(
                    common_params,
                    mma_o_consumer_state,
                    correction_factor,
                    no_correction,
                    tile,
                    lead_warp,
                )
            k_tile_count = k_tile_count - 1
            if k_tile_count == 0:
                self._tile_stamp(common_params, tile, 23, lead_warp)
                if cutlass.const_expr(self.tile_desc):
                    mma_o_consumer_state = self._epilogue_desc(
                        common_params,
                        epilogue_params,
                        mma_o_consumer_state,
                        row_sum,
                        row_max,
                        desc,
                    )
                else:
                    mma_o_consumer_state = self.epilogue(
                        common_params,
                        epilogue_params,
                        mma_o_consumer_state,
                        row_sum,
                        row_max,
                    )
                self._tile_stamp(common_params, tile, 24, lead_warp)
        return p_cor_consumer_state, mma_o_consumer_state

    @cute.jit
    def exchange_p_cor_metadata(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        correction_factor: cutlass.Float32,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
        row_max_new: cutlass.Float32,
        tAcc: cute.Tensor,
        tidx: cutlass.Int32,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, cutlass.Float32]:
        """Compute the correction factor for the last k tile."""
        no_correction = 0
        if (
            row_max_new - row_max
        ) * softmax_params.softmax_scale_log2 <= self.skip_correction_threshold:
            no_correction = 1
            row_max_new = row_max

        # pad for 4x32b
        corr_layout = cute.make_layout(
            (tAcc.shape[0], (4, tAcc.shape[1][1]), self.mma_s_stage),
            stride=(tAcc.stride[0], (1, tAcc.stride[1][1]), 4),
        )
        tCor = cute.make_tensor(
            common_params.tmem_ptr + self.correction_factor_offset,
            corr_layout,
        )
        cCor = cute.make_identity_tensor(tCor.shape)
        corr_tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        corr_tmem_store_tiled_copy = tcgen05.make_tmem_copy(corr_tmem_store_atom, tCor)
        corr_tmem_store_thr_copy = corr_tmem_store_tiled_copy.get_slice(tidx)
        cCor_for_copy = corr_tmem_store_thr_copy.partition_S(cCor)
        tCor_for_copy = corr_tmem_store_thr_copy.partition_D(tCor)
        rCor = cute.make_fragment_like(cCor_for_copy[None, None, None, 0], self.acc_dtype)
        rCor_int = cute.make_tensor(
            cute.recast_ptr(rCor.iterator, dtype=cutlass.Int32), rCor.layout
        )
        rCor[0] = row_sum
        rCor[1] = row_max_new
        rCor[2] = correction_factor
        rCor_int[3] = no_correction

        cute.copy(
            corr_tmem_store_tiled_copy,
            rCor,
            tCor_for_copy[None, None, None, p_cor_producer_state.index],
        )
        # fence between tmem store and correction warp
        cute.arch.fence_view_async_tmem_store()
        common_params.p_cor_pipeline.producer_commit(p_cor_producer_state)
        p_cor_producer_state.advance()
        return p_cor_producer_state, row_max_new

    @cute.jit
    def init_p_cor_metadata(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> None:
        """Seed the TMEM correction-factor stage owned by this softmax warp.

        Slot order matches exchange_p_cor_metadata (4 * 32-bit per stage):
            rCor[0]  = row_sum           -> 0.0
            rCor[1]  = row_max           -> -inf  (the load-bearing seed)
            rCor[2]  = correction_factor -> 1.0
            rCor[3]  = no_correction (Int32 via recast) -> 1

        Called by each softmax warpgroup once after producer_acquire on its
        starting stage (g0 -> stage 0, g1 -> stage 1), before entering the K-tile
        mainloop. Without this seed, the FIRST tile's load_other_group_metadata
        would read uninitialised TMEM and corrupt the running (row_max, row_sum).
        """
        init_tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        init_tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        init_tStS_layout = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(init_tStS_shape, self.mma_s_stage)
        ).layout
        init_tStS = cute.make_tensor(common_params.tmem_ptr, init_tStS_layout)
        init_tAcc = init_tStS[(None, None), 0, 0, 0]

        init_corr_layout = cute.make_layout(
            (init_tAcc.shape[0], 4, self.mma_s_stage),
            stride=(init_tAcc.stride[0], 1, self.tmem_corr_stage_cols),
        )
        init_tCor = cute.make_tensor(
            common_params.tmem_ptr + self.correction_factor_offset,
            init_corr_layout,
        )
        init_cCor = cute.make_identity_tensor(init_tCor.shape)
        init_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        init_tiled_copy = tcgen05.make_tmem_copy(init_store_atom, init_tCor)
        init_thr_copy = init_tiled_copy.get_slice(init_tidx)
        init_cCor_part = init_thr_copy.partition_S(init_cCor)
        init_tCor_part = init_thr_copy.partition_D(init_tCor)
        init_rCor = cute.make_fragment_like(init_cCor_part[None, None, None, 0], self.acc_dtype)
        init_rCor_int = cute.make_tensor(
            cute.recast_ptr(init_rCor.iterator, dtype=cutlass.Int32),
            init_rCor.layout,
        )
        init_rCor[0] = self.acc_dtype(0.0)
        init_rCor[1] = self.acc_dtype(self.init_row_max)
        init_rCor[2] = self.acc_dtype(1.0)
        init_rCor_int[3] = cutlass.Int32(1)
        cute.copy(
            init_tiled_copy,
            init_rCor,
            init_tCor_part[None, None, None, p_cor_producer_state.index],
        )
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def load_other_group_metadata(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Load (row_max, row_sum) from the OTHER softmax warpgroup's home
        p_cor TMEM stage.

        Each group's exchange_p_cor_metadata writes to its OWN home stage
        (g0 -> stage 0, g1 -> stage 1, due to the `advance * 2` skip in softmax).
        The OPPOSITE stage thus holds the peer's most recent metadata (or the
        init_p_cor_metadata seed before any cross-group write).

        Safety: NO pipeline acquire/release - this is a pure cross-group
        READ. The caller MUST have done a softmax_order_bar.arrive_and_wait()
        with the peer right before this load so the peer's exchange_p_cor TMEM
        store is happens-before.

        Returns: (row_max, row_sum) from slot 1 and slot 0 respectively.
        """
        other_stage = (p_cor_producer_state.index + 1) % self.mma_s_stage

        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        tStS_layout = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(tStS_shape, self.mma_s_stage)
        ).layout
        tStS = cute.make_tensor(common_params.tmem_ptr, tStS_layout)
        tAcc = tStS[(None, None), 0, 0, 0]

        corr_layout = cute.make_layout(
            (tAcc.shape[0], 4, self.mma_s_stage),
            stride=(tAcc.stride[0], 1, self.tmem_corr_stage_cols),
        )
        tCor = cute.make_tensor(common_params.tmem_ptr + self.correction_factor_offset, corr_layout)
        cCor = cute.make_identity_tensor(tCor.shape)
        load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        load_tiled_copy = tcgen05.make_tmem_copy(load_atom, tCor)
        load_thr_copy = load_tiled_copy.get_slice(tidx)
        tCor_part = load_thr_copy.partition_S(tCor)
        cCor_part = load_thr_copy.partition_D(cCor)
        rCor = cute.make_fragment_like(cCor_part[None, None, None, 0], self.acc_dtype)
        cute.copy(
            load_tiled_copy,
            tCor_part[None, None, None, other_stage],
            rCor,
        )
        return rCor[1], rCor[0]  # (row_max, row_sum)

    @cute.jit
    def store_p_cor_row_sum(
        self,
        common_params: SimpleNamespace,
        row_sum: cutlass.Float32,
        saved_stage_idx: cutlass.Int32,
        tAcc: cute.Tensor,
        tidx: cutlass.Int32,
    ) -> None:
        """Late store of row_sum ONLY (slot 0 of corr region) at the previously
        committed stage. No commit / advance - caller already committed via
        exchange_p_cor_metadata's full store. Used in pingpong's split-write
        scheme: early store commits (row_max + corr + no_corr + placeholder
        row_sum) so the correction warp can rescale; this late store patches
        in the real row_sum once it has been reduced. Correction warp uses
        row_sum only at the LAST tile (separate is_local_last_tile path), so
        race-on-row_sum is benign.
        """
        corr_layout_1 = cute.make_layout(
            (tAcc.shape[0], 1, self.mma_s_stage),
            stride=(tAcc.stride[0], 1, self.tmem_corr_stage_cols),
        )
        tCor = cute.make_tensor(
            common_params.tmem_ptr + self.correction_factor_offset,
            corr_layout_1,
        )
        cCor = cute.make_identity_tensor(tCor.shape)
        store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(1)), self.acc_dtype
        )
        tiled_copy = tcgen05.make_tmem_copy(store_atom, tCor)
        thr_copy = tiled_copy.get_slice(tidx)
        cCor_for_copy = thr_copy.partition_S(cCor)
        tCor_for_copy = thr_copy.partition_D(tCor)
        rCor = cute.make_fragment_like(cCor_for_copy[None, None, None, 0], self.acc_dtype)
        rCor[0] = row_sum
        cute.copy(
            tiled_copy,
            rCor,
            tCor_for_copy[None, None, None, saved_stage_idx],
        )
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def softmax(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        mma_s_consumer_state: pipeline.PipelineState,
        p_mma_producer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
        row_max: cutlass.Float32,
        row_sum: cutlass.Float32,
        correction_factor: cutlass.Float32,
        is_second_compute_warp: bool | cutlass.Boolean,
        apply_mask: bool,
        is_local_last_tile: cutlass.Boolean,
        is_order_chain_last_tile: cutlass.Boolean,
        desc=None,
        s_landed=False,
    ) -> tuple[
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
    ]:
        """Softmax for one k-tile. Updates the related pipeline states and returns the computed results.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param softmax_params: The softmax parameters
        :type softmax_params: SimpleNamespace
        :param k_index: The index of the k-tile
        :type k_index: cutlass.Int32
        :param mma_s_consumer_state: The MMA s consumer state
        :type mma_s_consumer_state: pipeline.PipelineState
        :param p_mma_producer_state: The P MMA producer state
        :type p_mma_producer_state: pipeline.PipelineState
        :param p_cor_producer_state: The P correction producer state
        :type p_cor_producer_state: pipeline.PipelineState
        :param row_max: The row max
        :type row_max: cutlass.Float32
        :param row_sum: The row sum
        :type row_sum: cutlass.Float32
        :param correction_factor: The correction factor
        :type correction_factor: cutlass.Float32
        :param apply_mask: Whether the tile needs K-bound / causal masking (Python bool
            for the unmasked/masked bulk loops; runtime cutlass.Boolean for a
            work-split final tile at the exact per-query-tile mask boundary).
        :type apply_mask: bool | cutlass.Boolean
        :param is_local_last_tile: Whether the last tile is local
        :type is_local_last_tile: cutlass.Boolean
        :param is_order_chain_last_tile: Whether this group owns the final tile
            in the logical work item's cross-group order chain
        :type is_order_chain_last_tile: cutlass.Boolean

        :return: The MMA s consumer, P MMA producer and P correction producer states, the row max,
            the row sum, and the correction factor.
        """

        keep_words = None
        if cutlass.const_expr(self.pair_mask):
            # Loaded before the S wait, which hides their latency.
            keep_words = self._pair_keep_words(common_params, k_index)
        if cutlass.const_expr(not s_landed):
            softmax_params.mma_s_pipeline.consumer_wait(mma_s_consumer_state)
        lead_warp = common_params.tidx % (self.num_compute_warps * self.threads_per_warp) == 0
        self._tile_stamp(common_params, k_index, 7, lead_warp)

        # load S from tmem
        tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        tStS_staged_fake = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(tStS_shape, self.mma_s_stage)
        )
        tStS_staged = cute.make_tensor(common_params.tmem_ptr, tStS_staged_fake.layout)
        tStS = tStS_staged[None, None, None, mma_s_consumer_state.index]

        tAcc = tStS[(None, None), 0, 0]
        cta_qk_tiler = (
            self.mma_qk_tiler[0] // self.cluster_shape_mnk[0],
            self.mma_qk_tiler[1],
            self.mma_qk_tiler[2],
        )
        cS = cute.make_identity_tensor(cute.select(cta_qk_tiler, mode=[0, 1]))

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_tiled_copy = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)

        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)

        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)
        tTR_tAcc = tmem_thr_copy.partition_S(tAcc)
        tTR_tS = tmem_thr_copy.partition_D(cS)
        tTR_tS0 = tmem_tiled_copy.get_slice(0).partition_D(cS)
        if cutlass.const_expr(self.pair_mask):
            keep_words = self._pair_keep_ballot(common_params, k_index, keep_words)

        tTR_rAcc = cute.make_fragment_like(tTR_tS, self.acc_dtype)

        row_max_new = row_max
        # Spec-decoding (MTP) causal mask. For flattened row
        #   r = q_token * H + q_head,
        # the usual key < K - S_q + 1 + q_token predicate is equivalent to
        #   H * (key - K + S_q) <= r.
        # This form avoids integer division/modulo. The enclosing apply_mask
        # branch remains compile-time false for dense bulk K tiles, so they do
        # not execute any of this row-dependent arithmetic.
        # Masked positions are filled with a large negative sentinel (not -inf)
        # to avoid NaN propagation when an entire row becomes masked.
        cta_m_rows = self.mma_qk_tiler[0] // self.cluster_shape_mnk[0]
        list_bound = cutlass.Int32(0)
        if cutlass.const_expr(self.pair_mask):
            list_bound = self._list_bound(common_params, k_index, tTR_tS[0][1], desc)
        elif cutlass.const_expr(self.list_mask):
            if apply_mask:
                list_bound = self._list_bound(common_params, k_index, tTR_tS[0][1], desc)
        arch = BaseDSL._get_dsl().get_arch_enum()
        if cutlass.const_expr(arch >= Arch.sm_100 and arch <= Arch.sm_100f):
            cute.copy(tmem_tiled_copy, tTR_tAcc, tTR_rAcc)
            if cutlass.const_expr(self.pair_mask):
                self._mask_pair(tTR_rAcc, tTR_tS, tTR_tS0, list_bound, keep_words)
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                if cutlass.const_expr(self.pair_mask):
                    pass
                elif apply_mask:
                    flat_q_row = (
                        common_params.blk_coord[1] * self.mma_qk_tiler[0]
                        + common_params.blk_coord[0] * cta_m_rows
                        + tTR_tS[i][0]
                    )
                    key_pos = tTR_tS[i][1] + self.mma_qk_tiler[1] * k_index
                    if cutlass.const_expr(self.list_mask):
                        tTR_rAcc[i] = (
                            tTR_rAcc[i]
                            if tTR_tS[i][1] % (self.mma_qk_tiler[1] // 2) < list_bound
                            else self.acc_dtype(-1.0e6)
                        )
                    elif cutlass.const_expr(common_params.kv_bounds is not None):
                        k_bound = self.get_query_kv_bound(common_params, flat_q_row)
                        tTR_rAcc[i] = (
                            tTR_rAcc[i]
                            if cute.elem_less(key_pos, k_bound)
                            else self.acc_dtype(-1.0e6)
                        )
                    else:
                        mask_threshold = self.num_heads * (
                            key_pos - common_params.K + common_params.q_len
                        )
                        tTR_rAcc[i] = (
                            tTR_rAcc[i]
                            if not cute.elem_less(flat_q_row, mask_threshold)
                            else self.acc_dtype(-1.0e6)
                        )
            # reduction for row_max
            row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
        # SM107 (Rubin) shares this reduction path with SM103. The arm was
        # dropped when this file was taken wholesale from main during the
        # rebase (c130d75c42); ``rubin-advance`` gates the identical body on
        # sm_101/sm_103/sm_107/sm_110. Only sm_107 is restored here -- the
        # others were never in main's copy and are not Rubin.
        elif cutlass.const_expr(
            (arch >= Arch.sm_103 and arch <= Arch.sm_103f)
            or (arch >= Arch.sm_107 and arch <= Arch.sm_107f)
        ):
            tmem_load_red_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(self.mma_qk_tiler[1] // 2),
                    redOp=tcgen05.TmemLoadRedOp.MAX,
                ),
                self.acc_dtype,
            )
            tmem_red_tiled_copy = tcgen05.make_tmem_copy(tmem_load_red_atom, tAcc)
            tmem_red_thr_copy = tmem_red_tiled_copy.get_slice(tidx)
            tTR_tAcc_red = tmem_red_thr_copy.partition_S(tAcc)
            tTR_tS_red = tmem_red_thr_copy.partition_D(cS)
            tTR_rAcc_red = cute.make_fragment_like(tTR_tS_red, self.acc_dtype)
            tTR_rMax = cute.make_rmem_tensor(
                cute.make_layout((1, tTR_tS_red.shape[1], tTR_tS_red.shape[2])),
                self.acc_dtype,
            )
            cute.copy(
                tmem_red_tiled_copy,
                tTR_tAcc_red,
                (tTR_rAcc_red, tTR_rMax),
            )
            tTR_rAcc = cute.make_tensor(tTR_rAcc_red.iterator, tTR_rAcc.layout)
            if cutlass.const_expr(self.pair_mask):
                self._mask_pair(tTR_rAcc, tTR_tS, tTR_tS0, list_bound, keep_words)
                row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
            elif apply_mask:
                for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                    flat_q_row = (
                        common_params.blk_coord[1] * self.mma_qk_tiler[0]
                        + common_params.blk_coord[0] * cta_m_rows
                        + tTR_tS[i][0]
                    )
                    key_pos = tTR_tS[i][1] + self.mma_qk_tiler[1] * k_index
                    if cutlass.const_expr(self.list_mask):
                        tTR_rAcc[i] = (
                            tTR_rAcc[i]
                            if tTR_tS[i][1] % (self.mma_qk_tiler[1] // 2) < list_bound
                            else self.acc_dtype(-1.0e6)
                        )
                    elif cutlass.const_expr(common_params.kv_bounds is not None):
                        k_bound = self.get_query_kv_bound(common_params, flat_q_row)
                        tTR_rAcc[i] = (
                            tTR_rAcc[i]
                            if cute.elem_less(key_pos, k_bound)
                            else self.acc_dtype(-1.0e6)
                        )
                    else:
                        mask_threshold = self.num_heads * (
                            key_pos - common_params.K + common_params.q_len
                        )
                        tTR_rAcc[i] = (
                            tTR_rAcc[i]
                            if not cute.elem_less(flat_q_row, mask_threshold)
                            else self.acc_dtype(-1.0e6)
                        )
                # reduction for row_max after manual masking
                row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
            else:
                row_max_new = cute.arch.fmax(row_max_new, tTR_rMax[0])
        # fence between tmem load and mma s
        cute.arch.fence_view_async_tmem_load()

        softmax_params.mma_s_pipeline.consumer_release(mma_s_consumer_state)

        # Intra-group warps_in_n=2 exchange across warps (0,1) <-> (2,3) within
        # the group. Each group writes into its own half of softmax_smem_exchange:
        # g0 -> slots [0, 128), g1 -> slots [128, 256). The named barrier covers
        # both groups (one arrive_and_wait serves both the intra-group reduce
        # AND the cross-group Sync #1 below - see the second smem_exchange read
        # which gives this thread the PEER GROUP's row_max).
        _group_offset = self.num_compute_warps * self.threads_per_warp
        _my_base = cutlass.Int32(0)
        if is_second_compute_warp:
            _my_base = cutlass.Int32(_group_offset)
        if cutlass.const_expr(self.warps_in_n == 2):
            common_params.smem_exchange[_my_base + tidx] = row_max_new
            if is_second_compute_warp:
                self.softmax_exchange_sync_bar_1.arrive_and_wait()
            else:
                self.softmax_exchange_sync_bar_0.arrive_and_wait()
            row_max_new = cute.arch.fmax(
                row_max_new,
                common_params.smem_exchange[
                    _my_base + (tidx + 64) % (self.num_compute_warps * self.threads_per_warp)
                ],
            )

        # === 2softmax cross-group merge via TMEM peer-read (tunePerf pattern) ===
        # Pingpong A: wait for the OTHER group to release us. The peer's
        # exchange_p_cor_metadata TMEM store on its prev tile is happens-before
        # the .arrive() it issues at the bottom of its prev iter, so this
        # arrive_and_wait gives us the acquire memory ordering needed for the
        # load_other_group_metadata read below. g0's first wait is satisfied
        # by g1's per-work pre-arrive of bar_0 (init-phase trick).
        self._tile_stamp(common_params, k_index, 2, lead_warp, ext=True)
        if cutlass.const_expr(not self.one_softmax):
            if is_second_compute_warp:
                self.softmax_order_bar_1.arrive_and_wait()
            else:
                self.softmax_order_bar_0.arrive_and_wait()

        # Serial inheritance: peer's prev-tile metadata IS the GLOBAL running
        # state right before THIS tile in serial tile order (pingpong serializes
        # tiles 0,1,2,3,... across g0/g1). Override (row_max, row_sum) with
        # peer's prev values so the subsequent correction = exp2(prev_global -
        # this_global) and the row_sum update gives running_sum_after_this_tile
        # = GLOBAL state.
        self._tile_stamp(common_params, k_index, 8, lead_warp)
        if cutlass.const_expr(not self.one_softmax):
            other_row_max, other_row_sum = self.load_other_group_metadata(
                common_params, softmax_params, p_cor_producer_state
            )
            row_max_new = cute.arch.fmax(row_max_new, other_row_max)
            row_max = other_row_max
            row_sum = other_row_sum

        # Lazy rescale: keep the running max unless this tile raises it by more than the
        # threshold (log2 units); P then stays below 2^threshold (FP8 holds up to 448).
        if (
            row_max_new - row_max
        ) * softmax_params.softmax_scale_log2 <= self.skip_correction_threshold:
            row_max_new = row_max
        # find correction factor
        correction_factor = cute.math.exp2(
            (row_max - row_max_new) * softmax_params.softmax_scale_log2, fastmath=True
        )
        saved_p_cor_idx = p_cor_producer_state.index
        # Early store of (row_max_new, correction_factor, no_correction) - row_sum
        # field carries the inherited peer-prev value (the global sum BEFORE this
        # tile), which is a placeholder; the real updated row_sum is patched in
        # via store_p_cor_row_sum below at saved_p_cor_idx. Safe because the
        # correction warp uses row_sum only at the LAST tile path (separate is_local_last_tile branch).
        if not is_local_last_tile:
            p_cor_producer_state, row_max_new = self.exchange_p_cor_metadata(
                common_params,
                softmax_params,
                correction_factor,
                row_sum,
                row_max,
                row_max_new,
                tAcc,
                tidx,
                p_cor_producer_state,
            )

        # softmax
        fma_b = softmax_params.softmax_scale_log2
        fma_c = (0.0 - row_max_new) * softmax_params.softmax_scale_log2 + self.p_exp_offset

        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            tTR_rAcc[i] = tTR_rAcc[i] * fma_b + fma_c
            tTR_rAcc[i] = cute.math.exp2(tTR_rAcc[i], fastmath=True)

        tTR_rS = cute.make_fragment_like(tTR_tS, self.q_dtype)

        # quantize
        tTR_rS.store(tTR_rAcc.load().to(self.q_dtype))

        # create sP
        p_stage = p_mma_producer_state.index
        if cutlass.const_expr(self.p_stage_base != 0):
            p_stage = p_stage + self.p_stage_base
        sP = softmax_params.sP[None, None, None, (None, p_stage)]
        sP_mk_view = cute.make_tensor(
            sP.iterator,
            cute.make_layout(
                (
                    (sP.shape[0][0], sP.shape[1]),
                    (sP.shape[0][1], sP.shape[2], sP.shape[3]),
                ),
                stride=(
                    (sP.stride[0][0], sP.stride[1]),
                    (sP.stride[0][1], sP.stride[2], sP.stride[3]),
                ),
            ),
        )
        # change to PISL
        sP_wo_swizzle_iter = cute.recast_ptr(sP.iterator, swizzle_=None)
        swizzle_bits = int(math.log2(self.mma_pv_tiler[2] * self.q_dtype.width // 8 // 32)) + 1
        swizzle_base = 3 if self.q_dtype.width == 16 else 4
        sP_swizzle = cute.make_swizzle(swizzle_bits, swizzle_base, 3)
        sP_mk_view = cute.make_tensor(
            sP_wo_swizzle_iter,
            cute.make_composed_layout(sP_swizzle, 0, sP_mk_view.layout),
        )
        universal_copy_bits = 128
        smem_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.q_dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        smem_tiled_copy = cute.make_tiled_copy_D(smem_copy_atom, tmem_tiled_copy)
        smem_thr_copy = smem_tiled_copy.get_slice(tidx)
        rP_copy_view = smem_thr_copy.retile(tTR_rS)
        sP_copy_view = smem_thr_copy.partition_D(sP_mk_view)

        self._tile_stamp(common_params, k_index, 3, lead_warp, ext=True)
        softmax_params.p_mma_pipeline.producer_acquire(p_mma_producer_state)
        self._tile_stamp(common_params, k_index, 4, lead_warp, ext=True)
        cute.copy(smem_tiled_copy, rP_copy_view, sP_copy_view)

        # fence between smem store and mma o
        cute.arch.fence_view_async_shared()
        softmax_params.p_mma_pipeline.producer_commit(p_mma_producer_state)
        self._tile_stamp(common_params, k_index, 9, lead_warp)
        p_mma_producer_state.advance()

        # row_sum update: tunePerf peer-inheritance pattern.
        # row_sum entering this block = peer's prev-tile row_sum (the global
        # running sum BEFORE this tile, inherited via load_other_group_metadata).
        # Apply correction (rescale prev to new row_max base) and add this tile's
        # locally reduced exp sum -> running_sum_after_this_tile = GLOBAL state.
        # No cross-group SMEM exchange needed; the next iter's peer-read picks
        # up this group's freshly written row_sum from TMEM corr.
        row_sum = row_sum * correction_factor
        row_sum_vec = (0.0, 0.0)
        for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
            row_sum_vec = cute.arch.add_packed_f32x2(row_sum_vec, (tTR_rAcc[i], tTR_rAcc[i + 1]))
        row_sum = row_sum_vec[0] + row_sum_vec[1] + row_sum

        # Late store of row_sum ONLY - patches in the real row_sum at the slot
        # committed by the early store above so peer's next-iter
        # load_other_group_metadata sees the updated global row_sum. No commit
        # / advance (already done by early store).
        if cutlass.const_expr(not self.one_softmax):
            if not is_local_last_tile:
                self.store_p_cor_row_sum(
                    common_params,
                    row_sum,
                    saved_p_cor_idx,
                    tAcc,
                    tidx,
                )

        # Pingpong B - signal the OTHER group to start its critical section.
        # Intermediate tiles use split-phase arrive so the groups overlap.  The
        # final owner waits for the peer's parity-tail rendezvous, preventing a
        # persistent group from arriving on the same named-barrier generation
        # again in the next logical work item before this one has reset.

        # split kv case
        if is_local_last_tile:
            p_cor_producer_state, row_max_new = self.exchange_p_cor_metadata(
                common_params,
                softmax_params,
                correction_factor,
                row_sum,
                row_max,
                row_max_new,
                tAcc,
                tidx,
                p_cor_producer_state,
            )
        if cutlass.const_expr(not self.one_softmax):
            if is_second_compute_warp:
                if is_order_chain_last_tile:
                    self.softmax_order_bar_0.arrive_and_wait()  # g1 -> g0, final even tile
                else:
                    self.softmax_order_bar_0.arrive()  # g1 -> g0
            else:
                if is_order_chain_last_tile:
                    self.softmax_order_bar_1.arrive_and_wait()  # g0 -> g1, final odd tile
                else:
                    self.softmax_order_bar_1.arrive()  # g0 -> g1

        self._tile_stamp(common_params, k_index, 10, lead_warp)
        mma_s_consumer_state.advance()

        return (
            mma_s_consumer_state,
            p_mma_producer_state,
            p_cor_producer_state,
            row_max_new,
            row_sum,
            correction_factor,
        )

    @cute.jit
    def _tmem_load_partition(
        self, common_params: SimpleNamespace, tiled_mma_pv: cute.TiledMma, iter_n: int
    ) -> tuple[cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma]:
        """Tensor memory load partition for rescale and epilogue.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param tiled_mma_pv: The tiled mma pv
        :type tiled_mma_pv: cute.TiledMma
        :param iter_n: The iteration number
        :type iter_n: int

        :return: The tiled mma pv, the tiled mma pv, the tiled mma pv, the tiled mma pv, the tiled mma pv
        :rtype: tuple[cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma]
        """

        tOtO_shape = tiled_mma_pv.partition_shape_C(cute.select(self.mma_pv_tiler, mode=[0, 1]))
        tOtO = tiled_mma_pv.make_fragment_C(tOtO_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                common_params.L // self.mma_pv_tiler[1],
                stride=self.mma_pv_tiler[1] // self.warps_in_n,
            ),
        )
        tOtO = cute.make_tensor(common_params.tmem_ptr + self.tmem_o_offset, tOtO_layout)
        tOtO = tOtO[None, None, None, iter_n]

        tAcc = tOtO[(None, None), 0, 0]

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_load_tiled_copy = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)
        tmem_load_thr_copy = tmem_load_tiled_copy.get_slice(
            common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        )

        cta_pv_tiler = (
            self.mma_pv_tiler[0] // self.cluster_shape_mnk[0],
            self.mma_pv_tiler[1],
            self.mma_pv_tiler[2],
        )
        # Flatten divide and partition global tensors for O
        cta_pv_tiler_mn = cute.select(cta_pv_tiler, mode=[0, 1])

        gO = None
        if cutlass.const_expr(common_params.mAccO is not None):
            gO = cute.local_tile(
                common_params.mAccO[None, common_params.blk_coord[3], None, None, None],
                cta_pv_tiler_mn,
                (
                    common_params.blk_coord[0],
                    iter_n,
                    common_params.blk_coord[1],
                    common_params.blk_coord[2],
                ),
            )
            cO = cute.local_tile(
                cute.make_identity_tensor(
                    common_params.mAccO[None, common_params.blk_coord[3], None, None, None].shape
                ),
                cta_pv_tiler_mn,
                (
                    common_params.blk_coord[0],
                    iter_n,
                    common_params.blk_coord[1],
                    common_params.blk_coord[2],
                ),
            )
        else:
            if cutlass.const_expr(self.is_var_q):
                request_o = cute.domain_offset(
                    (common_params.q_begin * self.num_heads, 0, 0),
                    common_params.mO,
                )
                request_cta_m = (
                    common_params.blk_coord[1] * self.cluster_shape_mnk[0]
                    + common_params.blk_coord[0]
                )
                gO = cute.local_tile(
                    request_o,
                    cta_pv_tiler_mn,
                    (
                        request_cta_m,
                        iter_n,
                        0,
                    ),
                )
                cO = cute.local_tile(
                    # Keep coordinates request-local so ``coord < valid_rows``
                    # remains correct for every q_tile and q_begin.
                    cute.make_identity_tensor((self.mma_qk_tiler[0], request_o.shape[1], 1)),
                    cta_pv_tiler_mn,
                    (
                        common_params.blk_coord[0],
                        iter_n,
                        0,
                    ),
                )
            else:
                gO = cute.local_tile(
                    common_params.mO,
                    cta_pv_tiler_mn,
                    (
                        common_params.blk_coord[0],
                        iter_n,
                        common_params.blk_coord[1],
                        common_params.blk_coord[2],
                    ),
                )
                cO = cute.local_tile(
                    cute.make_identity_tensor(common_params.mO.shape),
                    cta_pv_tiler_mn,
                    (
                        common_params.blk_coord[0],
                        iter_n,
                        common_params.blk_coord[1],
                        common_params.blk_coord[2],
                    ),
                )
        tTR_tAcc = tmem_load_thr_copy.partition_S(tAcc)
        tTR_gO = tmem_load_thr_copy.partition_D(gO)
        tTR_cO = tmem_load_thr_copy.partition_D(cO)
        tTR_rAcc = cute.make_fragment_like(tTR_gO, self.acc_dtype)
        return tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc

    def get_correction_factor(
        self,
        common_params: SimpleNamespace,
        p_cor_consumer_state: pipeline.PipelineState,
    ) -> tuple[
        pipeline.PipelineState,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Int32,
    ]:
        """Get the correction factor from the P correction consumer state.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param p_cor_consumer_state: The P correction consumer state
        :type p_cor_consumer_state: pipeline.PipelineState

        :return: The P correction consumer state, the row_sum, the row_max, and the correction factor
        :rtype: tuple[pipeline.PipelineState, cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Int32]
        """
        common_params.p_cor_pipeline.consumer_wait(p_cor_consumer_state)
        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        # load correction factor
        _, tAcc, _, _, _, _ = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, 0
        )
        corr_layout = cute.make_layout(
            (tAcc.shape[0], (4, tAcc.shape[1][1]), self.p_cor_stage),
            stride=(tAcc.stride[0], (1, tAcc.stride[1][1]), 4),
        )
        tCor = cute.make_tensor(common_params.tmem_ptr + self.correction_factor_offset, corr_layout)
        cCor = cute.make_identity_tensor(tCor.shape)
        corr_tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        corr_tmem_load_tiled_copy = tcgen05.make_tmem_copy(corr_tmem_load_atom, tCor)
        corr_tmem_load_thr_copy = corr_tmem_load_tiled_copy.get_slice(tidx)
        tCor_for_copy = corr_tmem_load_thr_copy.partition_S(tCor)
        cCor_for_copy = corr_tmem_load_thr_copy.partition_D(cCor)
        rCor = cute.make_fragment_like(cCor_for_copy[None, None, None, 0], self.acc_dtype)
        rCor_int = cute.make_tensor(
            cute.recast_ptr(rCor.iterator, dtype=cutlass.Int32), rCor.layout
        )
        cute.copy(
            corr_tmem_load_tiled_copy,
            tCor_for_copy[None, None, None, p_cor_consumer_state.index],
            rCor,
        )
        row_sum = rCor[0]
        row_max = rCor[1]
        correction_factor = rCor[2]
        no_correction = rCor_int[3]

        common_params.p_cor_pipeline.consumer_release(p_cor_consumer_state)
        p_cor_consumer_state.advance()
        return p_cor_consumer_state, row_sum, row_max, correction_factor, no_correction

    @cute.jit
    def _rescale_d_tile(
        self,
        common_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        iter_n: cutlass.Int32,
        correction_factor: cutlass.Float32,
        skip_correction: cutlass.Boolean,
        tile,
        lead_warp,
    ):
        """Wait for the O accumulator's D tile ``iter_n``, scale it in TMEM by
        ``correction_factor`` (unless ``skip_correction``) and release it."""
        if cutlass.const_expr(self.trace_tiles_ext):
            self._tile_stamp(common_params, tile, 7 + iter_n, lead_warp, ext=True)
        common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
        self._tile_stamp(common_params, tile, 11 + iter_n, lead_warp)
        if not skip_correction:
            self._rescale_tmem(common_params, iter_n, correction_factor)
        cute.arch.fence_view_async_tmem_store()
        common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)

    @cute.jit
    def _rescale_tmem(
        self,
        common_params: SimpleNamespace,
        iter_n: cutlass.Int32,
        correction_factor: cutlass.Float32,
    ):
        """Scale the O accumulator's D tile ``iter_n`` in TMEM by ``correction_factor``."""
        # tmem load tiled copy and partition results.
        tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, iter_n
        )

        # tmem store tiled copy
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_store_tiled_copy = tcgen05.make_tmem_copy(tmem_store_atom, tAcc)

        # load o
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
        # rescale, using `mul_packed_f32x2` to reduce the number of instructions
        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            tTR_rAcc[i] = tTR_rAcc[i] * correction_factor

        # store o to tensor memory for next k tile
        cute.copy(tmem_store_tiled_copy, tTR_rAcc, tTR_tAcc)

    @cute.jit
    def rescale(
        self,
        common_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        correction_factor: cutlass.Float32,
        no_correction: cutlass.Int32,
        tile=0,
        lead_warp=True,
    ) -> pipeline.PipelineState:
        """Rescale for one k-tile. Updates the related pipeline state.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param mma_o_consumer_state: The mma o consumer state
        :type mma_o_consumer_state: pipeline.PipelineState
        :param correction_factor: The correction factor
        :type correction_factor: cutlass.Float32
        :param no_correction: Whether to apply correction factor
        :type no_correction: cutlass.Int32

        :return: The MMA o consumer state
        :rtype: pipeline.PipelineState
        """
        skip_correction = cute.arch.vote_all_sync(no_correction == 1)
        for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
            self._rescale_d_tile(
                common_params,
                mma_o_consumer_state,
                iter_n,
                correction_factor,
                skip_correction,
                tile,
                lead_warp,
            )
            mma_o_consumer_state.advance()
        self._tile_stamp(common_params, tile, 13, lead_warp)

        return mma_o_consumer_state

    @cute.jit
    def _store_row_segment(self, src: cute.Tensor, dst: cute.Tensor):
        """Store a thread's output segment (one row's contiguous columns, 32-byte aligned)
        with 256-bit stores: half the instructions of 128-bit ones, each touching one line, so
        the epilogue holds the LSU (shared with the K loader's gathers) half as long."""
        words = cute.make_tensor(
            cute.recast_ptr(src.iterator, dtype=cutlass.Int32),
            cute.make_layout(cute.size(src) * src.element_type.width // 32),
        )
        addr = dst.iterator.toint()
        for v in cutlass.range_constexpr(cute.size(words) // 8):
            st_global_v8_b32(addr + v * 32, [words[8 * v + i] for i in range(8)])

    @cute.jit
    def epilogue(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """Epilogue for one k-tile. Updates the related pipeline state.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param epilogue_params: The epilogue parameters
        :type epilogue_params: SimpleNamespace
        :param mma_o_consumer_state: The mma o consumer state
        :type mma_o_consumer_state: pipeline.PipelineState
        :param row_sum: The row sum
        :type row_sum: cutlass.Float32
        :param row_max: The row max
        :type row_max: cutlass.Float32

        :return: The MMA o consumer state
        :rtype: pipeline.PipelineState
        """

        if cutlass.const_expr(self.cluster_combine):
            mma_o_consumer_state = self.epilogue_combine(
                common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max, True
            )
        else:
            mma_o_consumer_state = self._epilogue_store(
                common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max
            )
        return mma_o_consumer_state

    @cute.jit
    def _epilogue_store(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """Store this split's (or the whole row's) output and log-sum-exp to global memory."""
        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)

        # exchange row_sum between warps (0, 1) and (2, 3)
        if cutlass.const_expr(self.warps_in_n == 2):
            common_params.smem_exchange[tidx] = row_sum
            self.epilogue_exchange_sync_bar.wait()
            # (64, 2)
            row_sum = (
                row_sum
                + common_params.smem_exchange[
                    (tidx + 64) % (self.num_compute_warps * self.threads_per_warp)
                ]
            )
        # FP8 PV commits each D tile separately; consume every pipeline entry.
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
            # tmem load tiled copy and partition results.
            tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = (
                self._tmem_load_partition(common_params, common_params.tiled_mma_pv, iter_n)
            )

            # load o
            cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)

            # apply output scale and normalize by row_sum
            for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
                tTR_rAcc[i] = (
                    tTR_rAcc[i] * epilogue_params.output_scale * cute.arch.rcp_approx(row_sum)
                )

            # store o to global memory
            tR2G_rO_src = None
            tR2G_rO_dst = tTR_gO
            if cutlass.const_expr(common_params.mAccO is None):
                tR2G_rO_src = cute.make_fragment_like(tTR_gO, self.o_dtype)
                # using final output dtype for o
                tR2G_rO_src.store(tTR_rAcc.load().to(self.o_dtype))
            else:
                # using accumulate dtype for o
                tR2G_rO_src = tTR_rAcc

            if cute.elem_less(tTR_cO[0][0], common_params.H):
                self._store_row_segment(tR2G_rO_src, tR2G_rO_dst)

            # store the lse to global memory
            cta_pv_tiler = (
                self.mma_pv_tiler[0] // self.cluster_shape_mnk[0],
                self.mma_pv_tiler[1],
                self.mma_pv_tiler[2],
            )
            gLSE = None
            cLSE = None
            if cutlass.const_expr(epilogue_params.mAccLSE is None):
                if cutlass.const_expr(self.is_var_q):
                    request_lse = cute.domain_offset(
                        (common_params.q_begin * self.num_heads, 0, 0),
                        epilogue_params.mLSE,
                    )
                    request_cta_m = (
                        common_params.blk_coord[1] * self.cluster_shape_mnk[0]
                        + common_params.blk_coord[0]
                    )
                    gLSE = cute.local_tile(
                        request_lse,
                        (cta_pv_tiler[0], 1, 1),
                        (
                            request_cta_m,
                            0,
                            0,
                        ),
                        (1, 1, 1),
                    )
                    cLSE = cute.local_tile(
                        cute.make_identity_tensor((self.mma_qk_tiler[0], 1, 1)),
                        (cta_pv_tiler[0], 1, 1),
                        (
                            common_params.blk_coord[0],
                            0,
                            0,
                        ),
                        (1, 1, 1),
                    )
                else:
                    gLSE = cute.local_tile(
                        epilogue_params.mLSE,
                        (cta_pv_tiler[0], 1, 1),
                        (
                            common_params.blk_coord[0],
                            common_params.blk_coord[1],
                            common_params.blk_coord[2],
                        ),
                        (1, 1, 1),
                    )
                    cLSE = cute.local_tile(
                        cute.make_identity_tensor(epilogue_params.mLSE.shape),
                        (cta_pv_tiler[0], 1, 1),
                        (
                            common_params.blk_coord[0],
                            common_params.blk_coord[1],
                            common_params.blk_coord[2],
                        ),
                        (1, 1, 1),
                    )

            else:
                gLSE = cute.local_tile(
                    epilogue_params.mAccLSE[None, common_params.blk_coord[3], None, None],
                    (cta_pv_tiler[0], 1, 1),
                    (
                        common_params.blk_coord[0],
                        common_params.blk_coord[1],
                        common_params.blk_coord[2],
                    ),
                    (1, 1, 1),
                )
                cLSE = cute.local_tile(
                    cute.make_identity_tensor(
                        epilogue_params.mAccLSE[None, common_params.blk_coord[3], None, None].shape
                    ),
                    (cta_pv_tiler[0], 1, 1),
                    (
                        common_params.blk_coord[0],
                        common_params.blk_coord[1],
                        common_params.blk_coord[2],
                    ),
                    (1, 1, 1),
                )
            lse = (
                cute.math.log2(row_sum, fastmath=True)
                - self.p_exp_offset
                + epilogue_params.softmax_scale_log2 * row_max
            )
            if cutlass.const_expr(self.warps_in_n == 2):
                if cute.elem_less(cLSE[tidx][0], common_params.H):
                    has_local_kv = True
                    if cutlass.const_expr(common_params.kv_bounds is not None):
                        flat_q_row = (
                            common_params.blk_coord[1] * self.mma_qk_tiler[0] + cLSE[tidx][0]
                        )
                        k_bound = self.get_query_kv_bound(common_params, flat_q_row)
                        has_local_kv = k_bound > 0
                    gLSE[tidx] = lse
                    if cutlass.const_expr(
                        self.emit_softmax_stats and epilogue_params.mAccLSE is None and iter_n == 0
                    ):
                        if cutlass.const_expr(self.is_var_q):
                            flat_q_row = (
                                common_params.q_begin * self.num_heads
                                + common_params.blk_coord[1] * self.mma_qk_tiler[0]
                                + cLSE[tidx][0]
                            )
                            epilogue_params.mSoftmaxStats[flat_q_row, 0, 0, 0] = (
                                lse / LOG2_E if has_local_kv else -self.lse_dtype.inf
                            )
                            epilogue_params.mSoftmaxStats[flat_q_row, 0, 0, 1] = (
                                1.0 if has_local_kv else 0.0
                            )
                        else:
                            head_idx = cLSE[tidx][0]
                            epilogue_params.mSoftmaxStats[
                                head_idx, common_params.blk_coord[1], common_params.blk_coord[2], 0
                            ] = lse / LOG2_E if has_local_kv else -self.lse_dtype.inf
                            epilogue_params.mSoftmaxStats[
                                head_idx, common_params.blk_coord[1], common_params.blk_coord[2], 1
                            ] = 1.0 if has_local_kv else 0.0

            cute.arch.fence_view_async_tmem_load()
            common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
            mma_o_consumer_state.advance()

        return mma_o_consumer_state

    @cute.jit
    def epilogue_combine(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
        has_tiles: cutlass.Constexpr,
    ) -> pipeline.PipelineState:
        """Epilogue of ``cluster_combine``: combine the cluster's split partials of this CTA's 64
        heads in the cluster and store the owned 1 / pairs of the latent dims.

        The slices land in the K ring of their owner (the CTA of this parity in pair ``d * pairs
        // 512``), at the slot of the sending pair: 64 heads x 512 / pairs bf16 dims, then the
        pairs' log-sum-exp (64 floats each) after the pairs' slices. A head's 16-byte chunk ``c``
        sits at chunk ``c ^ (head % 8)`` of its row, so a warp's stores (one head per lane) spread
        over all banks.

        1. Once this CTA's last PV is done (its K ring is free: the last V stages have been
           copied out of it), arrive on the ready barrier of every CTA of this parity.
        2. Once every one of them is ready, send this split's output normalized by its row sum,
           in bf16, and its log-sum-exp to the owners (the own slice is written locally).
        3. Once all pairs' slices and log-sum-exp have arrived, weight each pair's slice by
           ``2^(lse_pair - lse_row)``, sum and store.
        A split without keys (``has_tiles`` False) sends -inf and zero slices. CTAs whose 64 heads
        are all padding (``num_heads`` <= 64, odd CTAs) only drain their pipeline.

        With staging buffers (``combine.stage_q``: a subclass that has one unit per CTA), step 2
        writes the slices to local staging (``combine.stage_q_slots`` slices from ``stage_q``,
        the rest from ``stage_ring``) while the other CTAs get ready, and one thread sends each
        owner its slice with one bulk copy (thousands of 16-byte DSMEM stores cost ~2.5 us). The
        ready barrier's second phase then tells each sender that its copies have landed, before
        the CTA exits. With ``combine.all_owners`` (at most 64 heads: the odd CTAs' heads are all
        padding) every CTA of the cluster owns ``1 / (2 pairs)`` of the dims: the even CTAs send,
        all sum.
        """
        pairs = self.cluster_pairs
        cb = common_params.combine
        bulk = hasattr(cb, "stage_q")
        all_owners = bulk and cb.all_owners
        owners = 2 * pairs if all_owners else pairs
        dims = self.latent_dim // owners
        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        parity = rank % 2
        pos = rank // 2
        o_bar = cb.o_bar.toint()
        rcv = cb.rcv.toint()
        lse_off = pairs * 64 * dims * 2  # bytes: the log-sum-exp follow the slices
        sRcvW = cute.make_tensor(
            cute.recast_ptr(cb.rcv, dtype=cutlass.Int32),
            cute.make_layout(pairs * 64 * dims // 2 + pairs * 64),
        )
        sLseAll = cute.make_tensor(
            cute.recast_ptr(cb.rcv, dtype=cutlass.Float32),
            cute.make_layout(pairs * 64 * dims // 2 + pairs * 64),
        )
        # Uniform per CTA: every row of the cluster has the same number of query rows. ``active``
        # CTAs send; owners (``my_owner``) sum the dims slice ``my_owner`` over the senders.
        active = parity * 64 < common_params.H
        owner_par = 0 if all_owners else parity
        my_owner = rank if all_owners else pos
        is_owner = True if all_owners else active
        slice_bytes = 64 * dims * 2

        if cutlass.const_expr(has_tiles and self.warps_in_n == 2):
            common_params.smem_exchange[tidx] = row_sum
            self.epilogue_exchange_sync_bar.wait()
            row_sum = (
                row_sum
                + common_params.smem_exchange[
                    (tidx + 64) % (self.num_compute_warps * self.threads_per_warp)
                ]
            )
        if cutlass.const_expr(has_tiles):
            assert self.mma_o_stage >= self.iterations_pv_n
            o_state = mma_o_consumer_state.clone()
            for _ in cutlass.range_constexpr(self.iterations_pv_n):
                common_params.mma_o_pipeline.consumer_wait(o_state)
                o_state.advance()
        _, _, _, _, tTR_cO0, _ = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, 0
        )
        head = tTR_cO0[0][0] % 64
        lse = cutlass.Float32(-self.acc_dtype.inf)
        factor = cutlass.Float32(0.0)
        if cutlass.const_expr(has_tiles):
            lse = (
                cute.math.log2(row_sum, fastmath=True)
                - self.p_exp_offset
                + epilogue_params.softmax_scale_log2 * row_max
            )
            factor = epilogue_params.output_scale * cute.arch.rcp_approx(row_sum)
        # 1. Ready to receive (every owner tells every sender).
        if is_owner:
            if tidx < pairs:
                cute.arch.mbarrier_arrive(
                    cb.lse_bar,
                    peer_cta_rank_in_cluster=2 * tidx + owner_par,
                    scope=nvvm.MemScopeKind.CLUSTER,
                )
        if cutlass.const_expr(bulk):
            mma_o_consumer_state = self._combine_stage(
                common_params, mma_o_consumer_state, factor, head, has_tiles, active, my_owner
            )
        if active:
            cute.arch.mbarrier_wait(cb.lse_bar, 0)
            if cutlass.const_expr(has_tiles):
                self._tile_stamp(common_params, 0, 25, tidx == 0)
            # 2a. The log-sum-exp, from one of the head's two threads (t and t + 64 share a head,
            #     as in the row-sum exchange).
            if tidx < 64:
                lse_word = (lse_off // 4) + pos * 64 + head
                for q in cutlass.range_constexpr(owners):
                    owner = q if all_owners else 2 * q + parity
                    if owner == rank:
                        sLseAll[lse_word] = lse
                    else:
                        st_async_v1_f32(
                            map_shared_rank(rcv + lse_word * 4, owner),
                            lse,
                            map_shared_rank(o_bar, owner),
                        )
            if cutlass.const_expr(bulk):
                # 2b. The staged slices, one bulk copy per owner.
                if tidx == 0:
                    for k in cutlass.range_constexpr(owners - 1):
                        owner = (my_owner + 1 + k) % owners
                        if cutlass.const_expr(not all_owners):
                            owner = 2 * owner + parity
                        bulk_copy_s2s(
                            map_shared_rank(rcv + pos * slice_bytes, owner),
                            self._combine_stage_addr(cb, k),
                            slice_bytes,
                            map_shared_rank(o_bar, owner),
                        )
        # 2b. Normalized bf16 slices to their owners.
        for iter_n in cutlass.range_constexpr(0 if bulk else self.iterations_pv_n):
            tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = (
                self._tmem_load_partition(common_params, common_params.tiled_mma_pv, iter_n)
            )
            tR_bf = cute.make_fragment_like(tTR_rAcc, cutlass.BFloat16)
            if cutlass.const_expr(has_tiles):
                cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
                tR_bf.store((tTR_rAcc.load() * factor).to(cutlass.BFloat16))
            else:
                tR_bf.fill(0.0)
            tR_w = cute.recast_tensor(tR_bf, cutlass.Int32)
            if active:
                for j in cutlass.range_constexpr(cute.size(tR_bf) // 8):
                    d = tTR_cO[j * 8][1]
                    owner = 2 * (d // dims) + parity
                    chunk = (d % dims) // 8 ^ head % 8
                    word = ((pos * 64 + head) * dims + chunk * 8) // 2
                    if owner == rank:
                        for k in cutlass.range_constexpr(4):
                            sRcvW[word + k] = tR_w[j * 4 + k]
                    else:
                        st_async_v4_b32(
                            map_shared_rank(rcv + word * 4, owner),
                            tR_w[j * 4],
                            tR_w[j * 4 + 1],
                            tR_w[j * 4 + 2],
                            tR_w[j * 4 + 3],
                            map_shared_rank(o_bar, owner),
                        )
            if cutlass.const_expr(has_tiles):
                cute.arch.fence_view_async_tmem_load()
                common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
                mma_o_consumer_state.advance()
        if cutlass.const_expr(has_tiles):
            self._tile_stamp(common_params, 0, 26, tidx == 0)
        # 3. Weighted sum of the owned slice over the pairs (the own pair's part was written
        #    locally by this CTA's threads).
        sRcv = cute.make_tensor(cb.rcv, cute.make_layout(pairs * 64 * dims))
        chunks_per_head = dims // 8
        threads = self.num_compute_warps * self.threads_per_warp
        if is_owner:
            cute.arch.mbarrier_wait(cb.o_bar, 0)
            if cutlass.const_expr(has_tiles):
                self._tile_stamp(common_params, 0, 27, tidx == 0)
            if cutlass.const_expr(bulk):
                # Every sender's copy to this CTA has landed: tell the senders (before this CTA's
                # output stores, which the arrival's release would otherwise wait for).
                if tidx < pairs:
                    cute.arch.mbarrier_arrive(
                        cb.lse_bar,
                        peer_cta_rank_in_cluster=2 * tidx + owner_par,
                        scope=nvvm.MemScopeKind.CLUSTER,
                    )
            self.epilogue_exchange_sync_bar.wait()
        for c in cutlass.range(tidx, 64 * chunks_per_head if is_owner else 0, threads):
            h = c // chunks_per_head
            dl = (c % chunks_per_head) * 8
            lse_max = cutlass.Float32(-self.acc_dtype.inf)
            for q in cutlass.range_constexpr(pairs):
                lse_max = cute.arch.fmax(lse_max, sLseAll[lse_off // 4 + q * 64 + h])
            if lse_max == -self.acc_dtype.inf:
                lse_max = cutlass.Float32(0.0)
            total = cutlass.Float32(0.0)
            chunk = dl // 8 ^ h % min(8, chunks_per_head)
            acc = cute.local_tile(sRcv, (8,), (h * dims // 8 + chunk,)).load().to(cutlass.Float32)
            w = cute.math.exp2(sLseAll[lse_off // 4 + h] - lse_max, fastmath=True)
            total = total + w
            acc = acc * w
            for q in cutlass.range_constexpr(1, pairs):
                w = cute.math.exp2(sLseAll[lse_off // 4 + q * 64 + h] - lse_max, fastmath=True)
                total = total + w
                acc = (
                    acc
                    + (
                        cute.local_tile(sRcv, (8,), ((q * 64 + h) * dims // 8 + chunk,))
                        .load()
                        .to(cutlass.Float32)
                    )
                    * w
                )
            inv = cutlass.Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            row = owner_par * 64 + h
            if row < common_params.H:
                gRow = common_params.mO[
                    row, None, common_params.blk_coord[1], common_params.blk_coord[2]
                ]
                gChunk = cute.local_tile(gRow, (8,), ((my_owner * dims + dl) // 8,))
                rOut = cute.make_fragment_like(gChunk, self.o_dtype)
                rOut.store((acc * inv).to(self.o_dtype))
                cute.autovec_copy(rOut, gChunk)
        if cutlass.const_expr(has_tiles):
            self._tile_stamp(common_params, 0, 31, tidx == 0)
        if cutlass.const_expr(bulk):
            if active:
                # This CTA's copies have landed in every owner once each has received all.
                cute.arch.mbarrier_wait(cb.lse_bar, 1)
        if cutlass.const_expr(has_tiles):
            self._tile_stamp(common_params, 0, 28, tidx == 0)
        return mma_o_consumer_state

    @cute.jit
    def _combine_stage_addr(self, cb: SimpleNamespace, k) -> cutlass.Int32:
        """Address of staging slice ``k`` (the slice of the ``k + 1``-th pair after this one) of
        ``epilogue_combine``."""
        owners = 2 * self.cluster_pairs if cb.all_owners else self.cluster_pairs
        slice_bytes = 64 * (self.latent_dim // owners) * 2
        addr = cb.stage_ring + (k - cb.stage_q_slots) * slice_bytes
        if k < cb.stage_q_slots:
            addr = cb.stage_q + k * slice_bytes
        return addr

    @cute.jit
    def _combine_stage(
        self,
        common_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        factor: cutlass.Float32,
        head: cutlass.Int32,
        has_tiles: cutlass.Constexpr,
        active,
        my_owner,
    ) -> pipeline.PipelineState:
        """Step 2 of ``epilogue_combine`` with staging: this split's normalized bf16 output, the
        own slice to the own receive slot and the others to their staging slices (chunks swizzled
        as in the receive slots), then made visible to the bulk copies."""
        cb = common_params.combine
        owners = 2 * self.cluster_pairs if cb.all_owners else self.cluster_pairs
        dims = self.latent_dim // owners
        pos = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) // 2
        rcv = cb.rcv.toint()
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = (
                self._tmem_load_partition(common_params, common_params.tiled_mma_pv, iter_n)
            )
            tR_bf = cute.make_fragment_like(tTR_rAcc, cutlass.BFloat16)
            if cutlass.const_expr(has_tiles):
                cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
                tR_bf.store((tTR_rAcc.load() * factor).to(cutlass.BFloat16))
            else:
                tR_bf.fill(0.0)
            tR_w = cute.recast_tensor(tR_bf, cutlass.Int32)
            if active:
                for j in cutlass.range_constexpr(cute.size(tR_bf) // 8):
                    d = tTR_cO[j * 8][1]
                    q = d // dims
                    chunk = (d % dims) // 8 ^ head % min(8, dims // 8)
                    row_bytes = (head * dims + chunk * 8) * 2
                    addr = rcv + pos * 64 * dims * 2 + row_bytes
                    if q != my_owner:
                        addr = (
                            self._combine_stage_addr(cb, (q - my_owner - 1 + owners) % owners)
                            + row_bytes
                        )
                    st_shared_v4_b32(
                        addr, tR_w[j * 4], tR_w[j * 4 + 1], tR_w[j * 4 + 2], tR_w[j * 4 + 3]
                    )
            if cutlass.const_expr(has_tiles):
                cute.arch.fence_view_async_tmem_load()
                common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
                mma_o_consumer_state.advance()
        # The staged slices are read by the bulk copies (async proxy).
        cute.arch.fence_view_async_shared()
        self.epilogue_exchange_sync_bar.wait()
        return mma_o_consumer_state

    def make_and_init_load_qkv_pipeline(
        self, load_qkv_mbar_ptr, cta_layout_vmnk, load_stages, tx_count
    ) -> pipeline.PipelineTmaUmma:
        """Create and initialize the tma load qkv pipeline.

        :param load_qkv_mbar_ptr: The load qkv mbar pointer
        :type load_qkv_mbar_ptr: cute.Tensor
        :param cta_layout_vmnk: The cta layout vmnk
        :type cta_layout_vmnk: tuple[int, int, int]
        :param load_stages: The load stages
        :type load_stages: list[int]
        :param tx_count: The tx count
        :type tx_count: int

        :return: The tma load qkv pipeline
        :rtype: pipeline.PipelineTmaUmma
        """
        load_qkv_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len([self.load_tma_k_warp_id])
        )
        load_qkv_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len([self.mma_qk_warp_id])
        )
        return pipeline.PipelineTmaUmma.create(
            barrier_storage=load_qkv_mbar_ptr,
            num_stages=load_stages,
            producer_group=load_qkv_producer_group,
            consumer_group=load_qkv_consumer_group,
            tx_count=tx_count,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )

    def make_and_init_cp_async_umma_pipeline(
        self, mbar_ptr, cta_layout_vmnk, num_stages
    ) -> pipeline.PipelineAsyncUmma:
        """K stage pipeline: ``cp.async`` producer warp, 2-CTA UMMA consumer.

        The full barrier of each CTA counts the ``noinc`` arrivals of its loader warp's lanes. The
        empty barrier of each CTA counts three arrivals: the QK MMA commit (multicast to both
        CTAs), this CTA's V warp once its own V stage has landed (the copies out of this K stage
        into it are done) and the peer's V warp once the peer's V stage has landed.
        """
        producer = (
            pipeline.PipelineOp.AsyncLoad,
            pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.threads_per_warp * self.k_loader_warps
            ),
        )
        consumer = (
            pipeline.PipelineOp.TCGen05Mma,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 3),
        )
        return pipeline.PipelineAsyncUmma(
            pipeline.MbarrierArray(mbar_ptr, num_stages, producer),
            pipeline.MbarrierArray(mbar_ptr + num_stages, num_stages, consumer),
            num_stages,
            None,
            pipeline.PipelineAsyncUmma._compute_peer_cta_mask(cta_layout_vmnk),
            tcgen05.CtaGroup.TWO,
        )

    def make_and_init_v_from_k_pipeline(
        self, mbar_ptr, cta_layout_vmnk, num_stages
    ) -> pipeline.PipelineAsyncUmma:
        """V stage pipeline: DSMEM bulk copies (transaction bytes) feeding 2-CTA UMMA.

        The producer commit is one ``arrive_and_expect_tx`` for the four 8 KB blocks a V stage
        receives (two from this CTA, two from the peer).
        """
        blk_bytes = (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        v_stage_bytes = self.iterations_pv_n * self.iterations_pv_k * blk_bytes
        producer = (
            pipeline.PipelineOp.TmaLoad,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        )
        consumer = (
            pipeline.PipelineOp.TCGen05Mma,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        )
        return pipeline.PipelineAsyncUmma(
            pipeline.MbarrierArray(mbar_ptr, num_stages, producer, tx_count=v_stage_bytes),
            pipeline.MbarrierArray(mbar_ptr + num_stages, num_stages, consumer),
            num_stages,
            None,
            pipeline.PipelineAsyncUmma._compute_peer_cta_mask(cta_layout_vmnk),
            tcgen05.CtaGroup.TWO,
        )

    def make_and_init_mma_s_pipeline(
        self, mma_s_mbar_ptr, cta_layout_vmnk
    ) -> pipeline.PipelineUmmaAsync:
        """Create and initialize the mma s pipeline.

        :param mma_s_mbar_ptr: The mma s mbar pointer
        :type mma_s_mbar_ptr: cute.Tensor
        :param cta_layout_vmnk: The cta layout vmnk
        :type cta_layout_vmnk: tuple[int, int, int]

        :return: The mma s pipeline
        :rtype: pipeline.PipelineUmmaAsync
        """

        mma_s_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len([self.mma_qk_warp_id])
        )
        consumer_thread_size = (
            self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk[0]
        )
        mma_s_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            consumer_thread_size,
        )
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mma_s_mbar_ptr,
            num_stages=self.mma_s_stage,
            producer_group=mma_s_producer_group,
            consumer_group=mma_s_consumer_group,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )

    def make_and_init_p_mma_pipeline(
        self, p_mma_mbar_ptr, cta_layout_vmnk
    ) -> pipeline.PipelineAsyncUmma:
        """Create and initialize the p mma pipeline.

        :param p_mma_mbar_ptr: The p mma mbar pointer
        :type p_mma_mbar_ptr: cute.Tensor
        :param cta_layout_vmnk: The cta layout vmnk
        :type cta_layout_vmnk: tuple[int, int, int]

        :return: The p mma pipeline
        :rtype: pipeline.PipelineAsyncUmma
        """

        producer_thread_size = (
            self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk[0]
        )
        p_mma_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            producer_thread_size,
        )
        p_mma_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len([self.mma_pv_warp_id])
        )
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=p_mma_mbar_ptr,
            num_stages=self.p_mma_stage,
            producer_group=p_mma_producer_group,
            consumer_group=p_mma_consumer_group,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )

    def make_and_init_p_cor_pipeline(self, p_cor_mbar_ptr) -> pipeline.PipelineAsyncUmma:
        """Create and initialize the p correction pipeline.

        :param p_cor_mbar_ptr: The p correction mbar pointer
        :type p_cor_mbar_ptr: cute.Tensor

        :return: The p correction pipeline
        :rtype: pipeline.PipelineAsyncUmma
        """

        producer_thread_size = self.threads_per_warp * len(self.compute_warp_ids)
        p_cor_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            producer_thread_size,
        )
        p_cor_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            producer_thread_size,
        )
        return pipeline.PipelineAsync.create(
            barrier_storage=p_cor_mbar_ptr,
            num_stages=self.p_cor_stage,
            producer_group=p_cor_producer_group,
            consumer_group=p_cor_consumer_group,
            defer_sync=True,
        )

    def make_and_init_mma_o_pipeline(
        self, mma_o_mbar_ptr, cta_layout_vmnk
    ) -> pipeline.PipelineUmmaAsync:
        """Create and initialize the mma o pipeline.

        :param mma_o_mbar_ptr: The mma o mbar pointer
        :type mma_o_mbar_ptr: cute.Tensor
        :param cta_layout_vmnk: The cta layout vmnk
        :type cta_layout_vmnk: tuple[int, int, int]

        :return: The mma o pipeline
        :rtype: pipeline.PipelineUmmaAsync
        """

        mma_o_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len([self.mma_pv_warp_id])
        )
        consumer_thread_size = (
            self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk[0]
        )
        mma_o_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            consumer_thread_size,
        )
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mma_o_mbar_ptr,
            num_stages=self.mma_o_stage,
            producer_group=mma_o_producer_group,
            consumer_group=mma_o_consumer_group,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )

    def _create_tile_scheduler(self, params, blk_coord, grid_shape):
        if cutlass.const_expr(self.cluster_combine):
            return _SplitFastestTileScheduler(params, blk_coord[0], blk_coord, grid_shape)
        return create_mla_static_tile_scheduler(params, blk_coord, grid_shape)

    @staticmethod
    def _compute_grid(
        batch_size: cutlass.Int32,
        num_q_tiles: cutlass.Int32,
        split_kv: cutlass.Int32,
        cluster_shape_mnk: Tuple[int, int, int],
        max_active_clusters: int,
        is_persistent: bool,
    ) -> Tuple[MLAStaticTileSchedulerParams, Tuple[int, int, int]]:
        """Compute grid shape for the output tensor C.

        :param c: The output tensor C
        :type c: cute.Tensor
        :param cta_tile_shape_mnk: The shape (M, N, K) of the CTA tile.
        :type cta_tile_shape_mnk: tuple[int, int, int]
        :param cluster_shape_mn: Shape of each cluster in M, N dimensions.
        :type cluster_shape_mn: tuple[int, int]

        :return: Tile scheduler parameters and grid shape.
        :rtype: tuple[MLAStaticTileSchedulerParams, tuple[int, int, int]]
        """
        tile_sched_params = create_mla_static_tile_scheduler_params(
            is_persistent,
            batch_size,
            num_q_tiles,
            cluster_shape_mnk,
            split_kv,
        )
        grid = MLAStaticTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)

        return tile_sched_params, grid

    @staticmethod
    def get_workspace_size(
        H: int,
        S: int,
        D: int,
        B: int,
        split_kv: int,
        acc_dtype: Type[cutlass.Numeric],
    ) -> int:
        """Get the extra workspace(device memory) size for the MLA kernel when split_kv is not 1.

        :param H: The height of the output tensor C
        :type H: int
        :param S: The sequence length of the output tensor C
        :type S: int
        :param D: The depth of the output tensor C
        :type D: int
        :param B: The batch size of the output tensor C
        :type B: int
        :param split_kv: The split key-value of the output tensor C
        :type split_kv: int
        :param acc_dtype: The data type of the output tensor C
        :type acc_dtype: Type[cutlass.Numeric]

        :return: The workspace size for the MLA kernel
        :rtype: int
        """
        if split_kv == 1:
            return 0
        # The first workspace mode is the physical MMA-M row extent. Direct
        # callers may still pass a logical H < 128, so preserve the M128 floor
        # used by initialize_workspace(). The flat internal path passes 128.
        workspace_rows = max(H, 128)
        return B * workspace_rows * S * split_kv * (D + 1) * acc_dtype.width // 8

    @cute.jit
    def initialize_workspace(
        self,
        H: cutlass.Int32,
        D: cutlass.Int32,
        S: cutlass.Int32,
        B: cutlass.Int32,
        split_kv: cutlass.Int32,
        acc_dtype: Type[cutlass.Numeric],
        workspace: cute.Tensor,
    ) -> tuple[cute.Tensor, cute.Tensor]:
        """Initialize the workspace for the MLA kernel. Construct the intermediate tensors
        acc_o and acc_lse.

        :param H: The height of the output tensor C
        :type H: cutlass.Int32
        :param D: The depth of the output tensor C
        :type D: cutlass.Int32
        :param S: The sequence length of the output tensor C
        :type S: cutlass.Int32
        :param B: The batch size of the output tensor C
        :type B: cutlass.Int32
        :param split_kv: The split key-value of the output tensor C
        :type split_kv: cutlass.Int32
        :param acc_dtype: The data type of the output tensor C
        :type acc_dtype: Type[cutlass.Numeric]
        :param workspace: The workspace tensor
        :type workspace: cute.Tensor

        :return: The output tensor C and the workspace tensor
        :rtype: tuple[cute.Tensor, cute.Tensor]
        """
        acc_o, acc_lse = None, None
        if cutlass.const_expr(workspace is not None):
            # The first workspace mode is the physical MMA-M row extent.
            # Preserve the M128 floor for direct callers that pass H < 128.
            workspace_rows = cutlass.max(H, cutlass.Int32(128))
            align = 256 // self.q_dtype.width
            acc_o_layout = cute.make_layout(
                (workspace_rows, split_kv, D, S, B),
                stride=(
                    cute.assume(split_kv * D, align),
                    cute.assume(D, align),
                    1,
                    cute.assume(split_kv * workspace_rows * D, align),
                    cute.assume(workspace_rows * split_kv * S * D, align),
                ),
            )
            acc_o_iter = cute.recast_ptr(workspace.iterator, dtype=acc_dtype)
            acc_o = cute.make_tensor(acc_o_iter, acc_o_layout)
            acc_lse_layout = cute.make_layout(
                (workspace_rows, split_kv, S, B),
                stride=(split_kv, 1, workspace_rows * split_kv, workspace_rows * split_kv * S),
            )
            # Advance acc_o_iter by whole elements: a byte offset off the raw
            # workspace pointer ((cosize * width) // 8) wraps the 32-bit
            # dynamic arithmetic once cosize * width reaches 2^31 bits, e.g.
            # B=64, split_kv=16.
            acc_lse_iter = acc_o_iter + cute.cosize(acc_o_layout)
            acc_lse = cute.make_tensor(acc_lse_iter, acc_lse_layout)
        return acc_o, acc_lse

    @staticmethod
    def can_implement(
        B: int,
        S: int,
        K: int,
        H: int,
        L: int,
        R: int,
        in_dtype: Type[cutlass.Numeric],
        out_dtype: Type[cutlass.Numeric],
        acc_dtype: Type[cutlass.Numeric],
        lse_dtype: Type[cutlass.Numeric],
        mma_qk_tiler_mn: Tuple[int, int],
        mma_pv_tiler_mn: Tuple[int, int],
        split_kv: int,
        is_persistent: bool,
        is_var_seq: bool,
        is_var_split_kv: bool,
        page_size: int,
    ) -> bool:
        """Check if the MLA kernel can be implemented.

        :param B: The batch size of the output tensor C
        :type B: int
        :param S: The sequence length of the output tensor C
        :type S: int
        :param K: The width of the output tensor KV
        :type K: int
        :param H: The number of heads of the output tensor C
        :type H: int
        :param L: The number of latent dimensions of the tensor KV
        :type L: int
        :param R: The number of rope dimensions of the tensor C_rope
        :type R: int
        :param in_dtype: The data type of the input tensor
        :type in_dtype: Type[cutlass.Numeric]
        :param out_dtype: The data type of the output tensor
        :type out_dtype: Type[cutlass.Numeric]
        :param acc_dtype: The data type of the accumulator
        :type acc_dtype: Type[cutlass.Numeric]
        :param lse_dtype: The data type of the log-sum-exp
        :type lse_dtype: Type[cutlass.Numeric]
        :param mma_qk_tiler_mn: The tile shape of the query-key matrix multiplication
        :type mma_qk_tiler_mn: Tuple[int, int]
        :param mma_pv_tiler_mn: The tile shape of the probability-value matrix multiplication
        :type mma_pv_tiler_mn: Tuple[int, int]
        :param split_kv: The split key-value of the output tensor C
        :type split_kv: int
        :param is_persistent: Whether to use persistent kernel optimization
        :type is_persistent: bool
        :param is_var_seq: Whether to use variable sequence length
        :type is_var_seq: bool
        :param is_var_split_kv: Whether to use variable split_kv
        :type is_var_split_kv: bool
        :param page_size: The page size of the page table
        :type page_size: int

        :return: Whether the MLA kernel can be implemented
        :rtype: bool
        """
        if L != 512 or R != 64:
            return False
        if in_dtype not in [cutlass.Float8E4M3FN]:
            return False
        # The epilogue stores through ``self.o_dtype`` (= o.element_type) with a
        # width-adaptive autovec copy, so a bf16 output is supported alongside
        # fp8 (matches flashinfer's mla_decode_fp8 can_implement). Inputs stay
        # fp8; only the attention output dtype is widened.
        if out_dtype not in [cutlass.Float8E4M3FN, cutlass.BFloat16]:
            return False
        if acc_dtype != cutlass.Float32 or lse_dtype != cutlass.Float32:
            return False
        # page size equals 1 is prohibited by tma specification, not 128B aligned.
        if mma_qk_tiler_mn[1] % page_size != 0 or page_size == 1:
            return False
        if mma_qk_tiler_mn[0] != mma_pv_tiler_mn[0] or mma_qk_tiler_mn[0] != 128:
            return False
        if is_var_split_kv and not is_var_seq:
            return False
        if H <= 0 or mma_qk_tiler_mn[0] < H:
            return False
        # Query (token, head) rows are packed continuously into 128-row M
        # tiles.  A partial final tile is supported, so any H <= M_tile and
        # S >= 1 is valid.
        if S < 1:
            return False
        if K <= 0:
            return False

        # The performance is not good when split_kv is not in [1, 32].
        if split_kv < 1 or split_kv > 32:
            return False

        # split_kv > 0 is a caller-forced split count.
        # The reduction kernel holds one LSE scale per split in a
        # MAX_SPLITS-element SMEM array, and the split-KV workspace is indexed
        # with 32-bit element arithmetic. Include padding in the final M tile;
        # automatic split counts are checked again after host resolution.
        padded_rows = ((S * H + 127) // 128) * 128
        if split_kv > 0 and B * padded_rows * split_kv * (L + 1) >= 2**31:
            return False

        return True
