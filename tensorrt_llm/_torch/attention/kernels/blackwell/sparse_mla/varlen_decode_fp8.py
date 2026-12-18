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


class _VarlenSparseMlaBaseFP8:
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
        self.prefetch_splits = 0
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
            gAccO = mAccO[q_tile_row, None, None, q_tile, bidz]
            if cutlass.const_expr(self.prefetch_splits):
                # Each of 128 threads owns four adjacent FP32 columns. Start
                # the live loads before warp zero computes the LSE weights.
                values = []
                for i in cutlass.range_constexpr(self.prefetch_splits):
                    partial = gAccO[i, None].iterator.toint() + 16 * tidx
                    values.append(ldg_f32x4_if(partial, Int32(i < local_split_kv)))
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
            rAccO = cute.make_rmem_tensor(cute.make_layout(fragment_elements), self.acc_dtype)
            rO = cute.make_rmem_tensor(cute.make_layout(fragment_elements), self.o_dtype)
            rAccO.fill(0.0)
            if cutlass.const_expr(self.prefetch_splits):
                for i in cutlass.range_constexpr(self.prefetch_splits):
                    if i < local_split_kv:
                        for j in cutlass.range_constexpr(4):
                            rAccO[j] += values[i][j] * smem_lse_scale[i]
            else:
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
                if cutlass.const_expr(self.prefetch_splits):
                    element_idx = tidx * 4 + j
                else:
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
            pass
            load_v_pipeline.producer_acquire(load_v_producer_state)
            pass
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
            pass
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
        pass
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
        pass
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
        pass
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

    TILE_TRACE_EXT_WORDS = (14592 - 3000) * 8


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
            pass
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

        pass
        qk_params.mma_s_pipeline.producer_acquire(mma_s_producer_state)
        pass
        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
        load_q_pipeline = common_params.load_q_pipeline
        load_k_pipeline = common_params.load_k_pipeline
        if cutlass.const_expr(wait_q):
            load_q_pipeline.consumer_wait(load_q_consumer_state)
        load_k_pipeline.consumer_wait(load_k_consumer_state)
        pass
        common_params.load_k_peer.wait(load_k_consumer_state.index, load_k_consumer_state.phase)
        # The stages were written by cp.async (generic proxy) and are read by UMMA (async proxy).
        cute.arch.fence_view_async_shared()
        pass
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
        pass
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

        pass
        pv_params.p_mma_pipeline.consumer_wait(p_mma_consumer_state)
        pass
        load_v_pipeline = common_params.load_v_pipeline
        accumulate_flag = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
        mma_o_pipeline = pv_params.mma_o_pipeline

        load_v_pipeline.consumer_wait(load_v_consumer_state)
        common_params.load_v_peer.wait(load_v_consumer_state.index, load_v_consumer_state.phase)
        if cutlass.const_expr(self.v_gather or self.kv_inplace):
            # Written by cp.async (generic proxy), read by UMMA (async proxy).
            cute.arch.fence_view_async_shared()
        pass
        vc_stage = load_v_consumer_state.index
        for acc_stage in cutlass.range_constexpr(self.iterations_pv_n):
            mma_o_pipeline.producer_acquire(mma_o_producer_state)
            pass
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
        pass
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
                pass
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
            pass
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
                pass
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
                pass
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
        pass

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
        pass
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
        pass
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

        pass
        softmax_params.p_mma_pipeline.producer_acquire(p_mma_producer_state)
        pass
        cute.copy(smem_tiled_copy, rP_copy_view, sP_copy_view)

        # fence between smem store and mma o
        cute.arch.fence_view_async_shared()
        softmax_params.p_mma_pipeline.producer_commit(p_mma_producer_state)
        pass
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

        pass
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
            pass
        common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
        pass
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
        pass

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
                pass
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
            pass
        # 3. Weighted sum of the owned slice over the pairs (the own pair's part was written
        #    locally by this CTA's threads).
        sRcv = cute.make_tensor(cb.rcv, cute.make_layout(pairs * 64 * dims))
        chunks_per_head = dims // 8
        threads = self.num_compute_warps * self.threads_per_warp
        if is_owner:
            cute.arch.mbarrier_wait(cb.o_bar, 0)
            if cutlass.const_expr(has_tiles):
                pass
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
            pass
        if cutlass.const_expr(bulk):
            if active:
                # This CTA's copies have landed in every owner once each has received all.
                cute.arch.mbarrier_wait(cb.lse_bar, 1)
        if cutlass.const_expr(has_tiles):
            pass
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


# --- Variable-length sparse MLA decode specialization ---
import functools
import math
import os
from collections.abc import Callable
from types import SimpleNamespace
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import dsl_user_op, if_generate
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..mla.mla_helpers import (
    LOG2_E,
    MLAStaticTileSchedulerParams,
    WorkTileInfo,
    create_mla_static_tile_scheduler,
)
from .cp_async import bulk_prefetch_l2, cp_async_16_zfill, st_global_v8_b32
from .umma_issue import umma_2cta_f8

__all__ = ["VarlenSparseMlaDecodeRunner"]

_LATENT, _ROPE = 512, 64
STATE_WORDS = 288
SC_TINY_SPLITS = 9
SC_HELPERS_MIN_IDLE = 16
SC_HELPERS_MAX_TASKS_PER_CTA = 12
PAIR_MAX_SPLITS = 8


def _asm(result, operands, text, constraints, loc, ip):
    return llvm.inline_asm(
        result,
        [x.ir_value(loc=loc, ip=ip) for x in operands],
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(op, args, constraints, loc, ip) -> Int32:
    return Int32(_asm(Int32.mlir_type, args, op, "=r," + constraints, loc, ip))


def _vector_load(dtype, size, args, op, constraints, loc, ip) -> list:
    ty = llvm.StructType.get_literal([dtype.mlir_type] * size)
    result = _asm(ty, args, op, constraints, loc, ip)
    return [
        dtype(llvm.extractvalue(dtype.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(size)
    ]


@dsl_user_op
def ldg_f32x4_if(addr, pred, *, loc=None, ip=None) -> list[Float32]:
    op = (
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4]; }"
    )
    return _vector_load(Float32, 4, [Int64(addr), Int32(pred)], op, "=f,=f,=f,=f,l,r", loc, ip)


@dsl_user_op
def ldg_cg(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.global.cg.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_acquire_gpu(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.acquire.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_relaxed_gpu(addr, *, loc=None, ip=None) -> Int32:
    return _i32("ld.relaxed.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def st_relaxed_gpu(addr, val, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr), Int32(val)], "st.relaxed.gpu.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_global_i32(addr, val, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr), Int32(val)], "st.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def red_add_release_global(addr, val, *, loc=None, ip=None) -> None:
    _asm(
        None, [Int64(addr), Int32(val)], "red.release.gpu.global.add.s32 [$0], $1;", "l,r", loc, ip
    )


@dsl_user_op
def _increment(addr, order: str, *, loc=None, ip=None) -> Int32:
    op = f"atom.{order}.gpu.global.add.s32 $0, [$1], $2;"
    return _i32(op, [Int64(addr), Int32(1)], "l,r", loc, ip)


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def nanosleep(ns, *, loc=None, ip=None) -> None:
    _asm(None, [Int32(ns)], "nanosleep.u32 $0;", "r", loc, ip)


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    return _i32("cvt.rn.bf16x2.f32 $0, $1, $2;", [Float32(hi), Float32(lo)], "f,f", loc, ip)


@dsl_user_op
def pack_f16x2_rn(lo, hi, *, loc=None, ip=None) -> Int32:
    return _i32("cvt.rn.f16x2.f32 $0, $1, $2;", [Float32(hi), Float32(lo)], "f,f", loc, ip)


@dsl_user_op
def bf16_lo(word, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(Float32.mlir_type, [Int32(word)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip))


@dsl_user_op
def bf16_hi(word, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(Float32.mlir_type, [Int32(word)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip)
    )


@dsl_user_op
def st_global_f32(addr, val, *, loc=None, ip=None) -> None:
    _asm(None, [Int64(addr), Float32(val)], "st.global.f32 [$0], $1;", "l,f", loc, ip)


@dsl_user_op
def ldg_cg_f32(addr, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(Float32.mlir_type, [Int64(addr)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc, ip)
    )


@dsl_user_op
def ldg_cg_f32_if(addr, pred, *, loc=None, ip=None) -> Float32:
    op = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.f32 $0, [$1]; }"
    return Float32(_asm(Float32.mlir_type, [Int64(addr), Int32(pred)], op, "=f,l,r", loc, ip))


@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None) -> list[Int32]:
    op = "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];"
    return _vector_load(Int32, 4, [Int32(addr)], op, "=r," * 4 + "r", loc, ip)


@dsl_user_op
def ldg_v8_no_alloc(addr, *, loc=None, ip=None) -> list[Int32]:
    op = "ld.global.L1::no_allocate.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];"
    return _vector_load(Int32, 8, [Int64(addr)], op, "=r," * 8 + "l", loc, ip)


@dsl_user_op
def ldg_partial_if(
    addr: Int64, pred: Int32, width: int, words_per_lane: int, *, loc=None, ip=None
) -> list[Int32]:
    """Load this lane's partial as one or two vectors, zeroing inactive splits."""
    regs = ", ".join(f"${i}" for i in range(width))
    zero = "".join(f"mov.b32 ${i}, 0; " for i in range(width))
    op = (
        f"{{ .reg .pred p; setp.ne.b32 p, ${width + 1}, 0; "
        f"{zero}@p ld.global.cg.v{width}.b32 {{{regs}}}, [${width}]; }}"
    )
    words = []
    for offset in range(0, words_per_lane * 4, 4 * width):
        args = [Int64(addr + offset), Int32(pred)]
        words.extend(_vector_load(Int32, width, args, op, "=r," * width + "l,r", loc, ip))
    return words


@dsl_user_op
def st_global_output_if(
    addr: Int64, words: list[Int32], pred: Int32, *, loc=None, ip=None
) -> None:
    """Write four or eight packed pairs for a live head."""
    width = len(words)
    regs = ", ".join(f"${i + 1}" for i in range(width))
    op = (
        f"{{ .reg .pred p; setp.ne.b32 p, ${width + 1}, 0; "
        f"@p st.global.L1::no_allocate.v{width}.b32 [$0], {{{regs}}}; }}"
    )
    args = [Int64(addr), *[Int32(w) for w in words], Int32(pred)]
    _asm(None, args, op, "l" + ",r" * (width + 1), loc, ip)


@dsl_user_op
def tmem_ld_x16(addr, *, loc=None, ip=None) -> list[Float32]:
    regs = ", ".join(f"${i}" for i in range(16))
    op = "tcgen05.ld.sync.aligned.32x32b.x16.b32 {" + regs + "}, [$16];"
    return _vector_load(Float32, 16, [Int32(addr)], op, "=f," * 16 + "r", loc, ip)


@dsl_user_op
def tmem_wait_ld(*, loc=None, ip=None) -> None:
    _asm(None, [], "tcgen05.wait::ld.sync.aligned;", "", loc, ip)


class StreamKScheduler:
    """Walk one cluster's contiguous share of planned tiles, one row at a time."""

    def __init__(self, kernel, lens, row, off, p, rem, states=None):
        self.kernel, self.lens, self.states = kernel, lens, states
        self.row, self.off, self.p, self.rem = row, off, p, rem

    def __extract_mlir_values__(self):
        return [x.ir_value() for x in (self.row, self.off, self.p, self.rem)]

    def __new_from_mlir_values__(self, values):
        return StreamKScheduler(self.kernel, self.lens, *map(Int32, values), states=self.states)

    def take(self):
        """Planned tiles of the current unit."""
        return cutlass.min(self.p - self.off, self.rem)

    def get_current_work(self) -> WorkTileInfo:
        cta = cute.arch.block_idx()[0] % 2
        return WorkTileInfo((cta, Int32(0), self.row, Int32(0)), self.rem > 0)

    def advance_to_next_work(self):
        u = cute.arch.make_warp_uniform
        take = self.take()
        end = self.off + take
        step = end // self.p
        self.rem = u(self.rem - take)
        self.row = u(self.row + step)
        self.off = u(end - step * self.p)
        nxt_row = cutlass.min(self.row, self.lens.shape[0] - 1)
        if cutlass.const_expr(self.states is None):
            nxt = self.kernel._plan_tiles(self.lens[nxt_row])
        else:
            nxt = self.kernel._kept_tiles(self.states, nxt_row)
        self.p = u(self.p + step * (u(nxt) - self.p))


class KvRingState(pipeline.PipelineState):
    """Advance the RoPE ring index and parity with the K pipeline, avoiding division."""

    def __init__(self, stages, count, index, phase, rope_stages, rope_index, rope_turn):
        super().__init__(stages, count, index, phase)
        self._rope_stages = rope_stages
        self.rope_index, self.rope_turn = rope_index, rope_turn

    def advance(self, *, loc=None, ip=None):
        super().advance(loc=loc, ip=ip)
        nxt = self.rope_index + 1
        (self.rope_index, self.rope_turn) = if_generate(
            nxt == self._rope_stages,
            lambda i, t: (Int32(0), t ^ 1),
            lambda i, t: (i, t),
            [nxt, self.rope_turn],
            [Int32, Int32],
        )

    def __get_mlir_types__(self):
        return super().__get_mlir_types__() + [self.rope_index.type, self.rope_turn.type]

    def __extract_mlir_values__(self):
        return super().__extract_mlir_values__() + [
            self.rope_index.ir_value(),
            self.rope_turn.ir_value(),
        ]

    def __new_from_mlir_values__(self, values):
        count, index, phase, rope_index, rope_turn = map(Int32, values)
        return KvRingState(
            self.stages, count, index, phase, self._rope_stages, rope_index, rope_turn
        )


class VarlenSparseMlaDecodeFP8(_VarlenSparseMlaBaseFP8):
    """Two-CTA sparse attention over precomputed lists of global KV pool rows."""

    PAIR_BIT_0 = 29
    PAIR_ROW_MASK = (1 << 29) - 1
    SC_ARRIVED_WORD = 9
    SC_GEN_WORD = 11
    SC_HELPER_WORD = 18
    SC_HELPER_ALT_WORD = 13
    SC_MAX_SPLITS = 12
    SK_SNAP = 4
    Q_PREFETCH_TILES = 6
    SK_SHARE_WORDS = 16
    SK_TABLE_LANE_ROWS = 16

    def __init__(
        self, max_active_clusters: int, k_cap: int, num_heads: int, topk: int,
        reg_nums: tuple, rescale_threshold: float, p_exp_offset: float,
        pair_rows: bool, pair_mask_fold: bool,
        stream_k: bool, sk_kept: bool, sk_share_regs: bool,
        kv_inplace: bool, kv_stages: int, umma_ptx: bool, rope_carry: bool, k_v_first: bool,
        one_softmax: bool, q_by_k_loader: bool, q_first: bool, pdl: bool, attend_q_early: bool,
        shared_list_early: bool, split_combine: bool, split_combine_tmem: bool,
        sc_lean: bool, sc_defer: bool,
        sc_helpers: bool, sc_helper_group: int, sc_compact: bool, sc_single: bool, sc_vec: int,
        sc_pair: bool, table_rows: int, cache_counts: bool, prefetch_splits: int,
    ) -> None:  # fmt: skip
        assert kv_stages in (4, 5)
        super().__init__(
            Float32, Float32, (128, 128), (128, 256), max_active_clusters,
            page_size=64, skip_correction_threshold=rescale_threshold,
            is_persistent=True, is_var_seq=True, is_var_split_kv=False,
            num_heads=num_heads, seq_len_q=1, reducer_max_splits=32,
            load_k_stage=kv_stages if kv_inplace else 3,
            load_v_stage=kv_stages if kv_inplace else 2,
            reg_nums=reg_nums, umma_ptx=umma_ptx, p_exp_offset=p_exp_offset,
        )  # fmt: skip
        assert k_cap % self.mma_qk_tiler[1] == 0, "k_cap must be a multiple of 128"
        self.one_softmax = one_softmax
        self.pdl = pdl
        assert (self.mma_qk_warp_id, self.load_tma_k_warp_id) == (8, 9)
        assert self.threads_per_cta == 16 * 32
        self.group_threads = self.num_compute_warps * self.threads_per_warp
        self.cta_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        self.thread_cols = self.mma_pv_tiler[1] // self.warps_in_n
        self.list_mask = True
        self.k_cap, self.half_tile = k_cap, self.mma_qk_tiler[1] // 2
        self.pair_rows = self.pair_mask = pair_rows
        self.attn_mult = 2 if pair_rows else 1
        self.list_cap = k_cap * self.attn_mult
        self.pair_mask_fold = pair_mask_fold
        self.kv_inplace = kv_inplace
        self.k_ring_stages, self.v_ring_stages = 3, 2
        self.kv_rope_ring = kv_inplace and kv_stages == 5
        self.k_v_first, self.rope_carry = k_v_first, rope_carry
        self.topk = topk
        self.stream_k, self.sk_kept, self.sk_share_regs = stream_k, sk_kept, sk_share_regs
        self.reducer_after_primary = True
        tile = self.mma_qk_tiler[1]
        self.sk_min_share = self.sk_plan_max(topk, pair_rows, self.list_cap // tile)
        self.q_by_k_loader, self.q_first = q_by_k_loader, q_first
        self.attend_q_early = attend_q_early
        self.shared_list_early = shared_list_early

        self.launch_reg_num = 65536 // self.threads_per_cta // 8 * 8
        # Each SM partition hosts two softmax warps, one correction warp and one
        # producer. A blocked register increase prevents the TMEM barrier from completing.
        compute_regs = 2 * self.softmax_reg_num + self.correction_reg_num
        producer_budget = 4 * self.launch_reg_num - compute_regs
        # Four-way helpers need the full QK register allocation even when K loads Q.
        full_qk = not self.q_by_k_loader or (sc_helpers and sc_helper_group == 4)
        self.qk_warp_reg_num = 64 if full_qk and producer_budget >= 64 else self.other_reg_num
        assert max(self.other_reg_num, self.qk_warp_reg_num) <= producer_budget

        self.split_combine, self.split_combine_tmem = split_combine, split_combine_tmem
        self.sc_lean, self.sc_defer, self.sc_compact = sc_lean, sc_defer, sc_compact
        self.sc_slot_heads = 64 if sc_defer and pair_rows else 128
        self.sc_helpers, self.sc_helper_group = sc_helpers, sc_helper_group
        self.prefetch_splits = prefetch_splits
        self.cache_counts = cache_counts
        self.table_rows = table_rows
        self.sc_single, self.sc_vec, self.sc_pair = sc_single, sc_vec, sc_pair

    @cute.jit
    def _state_addr(self, states_base: Int64, row) -> Int64:
        return states_base + Int64(row) * (STATE_WORDS * 4)

    @cute.jit
    def _list_addr(self, lists_base: Int64, row) -> Int64:
        return lists_base + Int64(row) * (self.k_cap * 4)

    def _kv_pipeline(
        self, ptr, layout, stages: int, *, is_v: bool = False
    ) -> pipeline.PipelineAsyncUmma:
        """The in-place path reuses a K stage for V after QK consumes its keys.

        With separate rings both V loaders also release the K stage after
        copying its data. One V stage receives four 8 KiB blocks.
        """
        bulk = is_v and not self.kv_inplace
        producer = (
            pipeline.PipelineOp.TmaLoad if bulk else pipeline.PipelineOp.AsyncLoad,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 if bulk else self.threads_per_warp),
        )
        consumer = (
            pipeline.PipelineOp.TCGen05Mma,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 if self.kv_inplace or is_v else 3),
        )
        full = (
            pipeline.MbarrierArray(ptr, stages, producer, tx_count=self.half_tile * self.latent_dim)
            if bulk
            else pipeline.MbarrierArray(ptr, stages, producer)
        )
        return pipeline.PipelineAsyncUmma(
            full,
            pipeline.MbarrierArray(ptr + stages, stages, consumer),
            stages,
            None,
            pipeline.PipelineAsyncUmma._compute_peer_cta_mask(layout),
            tcgen05.CtaGroup.TWO,
        )

    @cute.jit
    def copy_peer_v(self, kv_base: Int64, stage_lat: Int32, rows: tuple, cta: Int32):
        """Fill the K blocks freed by QK with this CTA's V columns for the peer's keys."""
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        unit = lane % 8
        sub = lane // 8
        for half in cutlass.range_constexpr(keys // 32):
            for g in cutlass.range_constexpr(8):
                (r, nbytes) = self._row_or_zero_fill(
                    cute.arch.shuffle_sync(rows[half], 4 * g + sub)
                )
                kk = 32 * half + 4 * g + sub
                src = kv_base + Int64(r) * row_bytes + (cta * lat_cols + unit * 16)
                dst = stage_lat + (1 - cta) * blk_bytes + kk * lat_cols + (unit ^ kk % 8) * 16
                for j in cutlass.range_constexpr(2):
                    cp_async_16_zfill(dst + 2 * j * blk_bytes, src + 2 * j * lat_cols, nbytes)

    @cute.jit
    def gather_peer_v(self, p, rows, split_kv, cache_seqs, tile_sched, work_tile, v_state):
        """Read list entries two tiles ahead and wait for QK before overwriting K."""
        load_v_pipeline = p.load_v_pipeline
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = Int32(cute.arch.block_idx_in_cluster() % 2)
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        seq = Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count = self._tile_range(
                rows, blk_coord, tile_sched, split_kv, cache_seqs
            )
            row = blk_coord[2] * self.attn_mult
            total = self._unit_total(rows, blk_coord[2])
            list_addr = self._list_addr(p.lists_base, row)
            pos = k_index * tile_n + (1 - cta) * self.half_tile + lane
            r0 = self._list_entry(list_addr, pos, total)
            r1 = self._list_entry(list_addr, pos + 32, total)
            pos = pos + tile_n
            n0 = self._list_entry(list_addr, pos, total)
            n1 = self._list_entry(list_addr, pos + 32, total)
            t = Int32(0)
            while t < k_tile_count:
                pos = pos + tile_n
                m0, m1 = Int32(-1), Int32(-1)
                if t + 2 < k_tile_count:
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                stage = v_state.index
                cute.arch.mbarrier_wait(qk_done0 + stage, seq // self.load_k_stage % 2)
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(
                    p.kv_base, stage_lat, (self._pool_row(r0), self._pool_row(r1)), cta
                )
                load_v_pipeline.producer_commit(v_state)
                v_state.advance()
                seq = seq + 1
                t = t + 1
                r0, r1, n0, n1 = n0, n1, m0, m1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    @cute.jit
    def _prefetch_q(self, kv: SimpleNamespace, next_row: Int32):
        """Prefetch the next query for this CTA into L2."""
        cta_rows = self.mma_qk_tiler[0] // 2
        head0 = kv.cta * cta_rows
        heads = cutlass.min(self.num_heads - head0, cta_rows)
        if next_row >= 0 and heads > 0 and (cute.arch.lane_idx() == 0):
            row_bytes = self.latent_dim + self.rope_dim
            bulk_prefetch_l2(
                kv.q_base + (Int64(next_row) * self.num_heads + head0) * row_bytes,
                heads * row_bytes,
            )

    @cute.jit
    def _pool_row(self, e: Int32) -> Int32:
        """Strip pair membership bits, preserving the -1 padding value."""
        if cutlass.const_expr(self.pair_rows):
            neg = Int32(0) - (e >> 31 & Int32(1))
            e = e & (Int32(self.PAIR_ROW_MASK) | neg)
        return e

    @cute.jit
    def _list_entry(self, list_addr: Int64, p: Int32, total: Int32) -> Int32:
        """Return -1 for padding so the loader zero fills the destination."""
        e = Int32(-1)
        if p < total:
            e = ldg_cg(list_addr + Int64(p) * 4)
        return e

    @cute.jit
    def _list_entry_any(self, list_addr: Int64, p: Int32) -> Int32:
        """Clamp speculative reads to the allocated list, then mask them before use."""
        return ldg_cg(list_addr + Int64(cutlass.min(p, self.list_cap - 1)) * 4)

    @cute.jit
    def _mask_entry(self, e: Int32, p: Int32, total: Int32):
        """Entry ``e`` of key ``p``, or -1 (a zero-filled padding row) past the ``total`` keys."""
        if p >= total:
            e = Int32(-1)
        return e

    @cute.jit
    def _issue_unit_q(self, coord: cute.Coord, q: SimpleNamespace, state: pipeline.PipelineState):
        """Issue both halves of Q once QK has released the previous stage."""
        thread = q.tiled_mma_qk.get_slice(coord[0] % cute.size(q.tiled_mma_qk.thr_id))

        def partition(atom, tensor, smem, tiler):
            tile = cute.flat_divide(tensor, cute.select(tiler, mode=[0, 2]))
            src = cute.group_modes(thread.partition_A(tile), 0, 3)
            dst = cute.group_modes(smem, 0, 3)
            target, source = cpasync.tma_partition(atom, 0, cute.make_layout(1), dst, src)
            return atom, source[None, coord[1], None, coord[2]], target

        latent = partition(q.tma_atom_q_latent, q.mQL, q.sQ, self.mma_qk_tiler)
        rope = partition(q.tma_atom_q_rope, q.mQR, q.sQ_rope, self.mma_qk_rope_tiler)
        barrier = q.load_q_pipeline.producer_get_barrier(state)
        q.load_q_pipeline.producer_acquire(state)
        self.issue_q_tma_load(*latent, *rope, barrier)

    def _k_stage_latent(self, sKC_addr, sVC_addr, stage):
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        if cutlass.const_expr(self.k_v_first):
            stage = stage - 1 + self.load_k_stage * Int32(stage == 0)
        lat = sKC_addr + stage * lat_bytes
        if cutlass.const_expr(self.kv_inplace):
            past = Int32(stage >= self.k_ring_stages)
            lat = lat + past * (sVC_addr - sKC_addr - self.k_ring_stages * lat_bytes)
        return lat

    def _k_stage_rope(self, sKR_addr, sVC_addr, stage, count):
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        rope_bytes = self.mma_qk_tiler[1] // 2 * self.rope_dim
        rope = sKR_addr + stage * rope_bytes
        if cutlass.const_expr(self.rope_carry):
            rope = sKR_addr + count * rope_bytes
        elif cutlass.const_expr(self.kv_rope_ring):
            rope = sKR_addr + count % self.k_ring_stages * rope_bytes
        elif cutlass.const_expr(self.kv_inplace):
            last = Int32(stage == self.k_ring_stages)
            rope = rope + last * (sVC_addr + lat_bytes - sKR_addr - self.k_ring_stages * rope_bytes)
        return rope

    def _k_ring_state(self, user: pipeline.PipelineUserType):
        """Track the independent RoPE ring when its position is carried in registers."""
        state = pipeline.make_pipeline_state(user, self.load_k_stage)
        if self.rope_carry:
            args = state.stages, state.count, state.index, state.phase
            return KvRingState(*args, self.k_ring_stages, Int32(0), Int32(0))
        return state

    def _mma_qk_ptx(self, qk_params: SimpleNamespace, tStS: cute.Tensor, kc_stage, k_count=None):
        """Address the K operands in the shared K, V and RoPE rings."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_qk_ptx(qk_params, tStS, kc_stage)
        u = cute.arch.make_warp_uniform
        kc_stage = u(kc_stage)
        latent = [
            (0, qs * 0x200 + kb * 2, 2, qs * (8 * self.half_tile) + kb * 2)
            for qs in range(self.iterations_qk_latent)
            for kb in range(4)
        ]
        rope = [(1, kb * 2, 3, kb * 2) for kb in range(self.rope_dim // 32)]
        d_tmem = u(tStS.iterator.toint())
        sVC_addr = u(qk_params.sVC_addr)
        k_lat = self._k_stage_latent(u(qk_params.sKC.iterator.toint()), sVC_addr, kc_stage)
        k_rope = self._k_stage_rope(
            u(qk_params.sKC_rope.iterator.toint()), sVC_addr, kc_stage, u(k_count)
        )
        addrs = [
            u(qk_params.sQ.iterator.toint()),
            u(qk_params.sQ_rope.iterator.toint()),
            u(k_lat),
            u(k_rope),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW128_K, self.DESC_SW64_K, self.DESC_SW128_K, self.DESC_SW64_K],
                latent + rope,
                (1 << 4) | ((self.mma_qk_tiler[1] >> 3) << 17) | ((128 >> 4) << 24),
                0,
            )

    def _qk_release(self, common_params: SimpleNamespace, load_k_consumer_state):
        super()._qk_release(common_params, load_k_consumer_state)
        if cutlass.const_expr(self.kv_rope_ring):
            n = self.k_ring_stages
            count = load_k_consumer_state.count
            if cutlass.const_expr(self.rope_carry):
                stage, turn = load_k_consumer_state.rope_index, load_k_consumer_state.rope_turn
            else:
                stage, turn = count % n, (count // n) % 2
            common_params.kv_rope_pipeline.consumer_release(
                pipeline.PipelineState(n, count, stage, turn)
            )

    def _rope_key(self, load_k_consumer_state):
        """Use the carried RoPE stage when available."""
        if self.rope_carry:
            return load_k_consumer_state.rope_index
        return load_k_consumer_state.count

    def _mma_pv_ptx(
        self, pv_params: SimpleNamespace, acc_stage: int, p_stage, vc_stage, accumulate
    ):
        """Address the V operand in the K stage after the peer gather."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_pv_ptx(pv_params, acc_stage, p_stage, vc_stage, accumulate)
        u = cute.arch.make_warp_uniform
        # Each P block has 64 heads and 64 keys. Each MMA consumes 32 keys.
        keys = self.half_tile
        mmas = [
            (0, ps * (4 * keys) + kb * 2, 1, acc_stage * (16 * keys) + ps * (8 * keys) + kb * 256)
            for ps in range(self.iterations_pv_k)
            for kb in range(keys // 32)
        ]
        d_tmem = u(pv_params.tOtO_staged[None, None, None, acc_stage].iterator.toint())
        k_lat = self._k_stage_latent(u(pv_params.sKC_addr), u(pv_params.sVC_addr), u(vc_stage))
        addrs = [
            u(pv_params.sP.iterator.toint()) + u(p_stage) * (self.iterations_pv_k * 64 * keys),
            u(k_lat),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW64_K, self.DESC_SW128_MN],
                mmas,
                (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((128 >> 4) << 24),
                accumulate,
            )

    @cute.jit
    def _load_k_tile(self, kv, state, rows) -> pipeline.PipelineState:
        """Load the 64 keys owned by this CTA, zero filling lanes past the row count."""
        load_k_pipeline = kv.load_k_pipeline
        load_k_pipeline.producer_acquire(state)
        sKC_addr = kv.sKC_addr
        sKR_addr = kv.sKR_addr
        stage = state.index
        if cutlass.const_expr(self.kv_inplace):
            count = state.count
            if cutlass.const_expr(self.rope_carry):
                count = state.rope_index
                cute.arch.mbarrier_wait(kv.rope_empty + count, state.rope_turn ^ 1)
            elif cutlass.const_expr(self.kv_rope_ring):
                cute.arch.mbarrier_wait(
                    kv.rope_empty + count % self.k_ring_stages,
                    count // self.k_ring_stages % 2 ^ 1,
                )
            sKR_addr = self._k_stage_rope(sKR_addr, kv.sVC_addr, stage, count)
            sKC_addr = self._k_stage_latent(sKC_addr, kv.sVC_addr, stage)
            stage = 0
        for half in cutlass.range_constexpr(2):
            self.copy_k_rows(kv.kv_base, sKC_addr, sKR_addr, stage, rows[half], half)
        load_k_pipeline.producer_commit(state)
        state.advance()
        return state

    @cute.jit
    def _key_entries(
        self, kv: SimpleNamespace, row: Int32, k_index: Int32, total: Int32
    ) -> tuple[Int32, Int32, Int32, Int32]:
        """Read the first two tiles, keeping pair membership bits until the copy."""
        lane = cute.arch.lane_idx()
        list_addr = self._list_addr(kv.lists_base, row * self.attn_mult)
        p = k_index * self.mma_qk_tiler[1] + kv.cta * self.half_tile + lane
        r0 = self._list_entry_any(list_addr, p)
        r1 = self._list_entry_any(list_addr, p + 32)
        p = p + self.mma_qk_tiler[1]
        n0 = self._list_entry_any(list_addr, p)
        n1 = self._list_entry_any(list_addr, p + 32)
        r0 = self._mask_entry(r0, p - self.mma_qk_tiler[1], total)
        r1 = self._mask_entry(r1, p - self.mma_qk_tiler[1] + 32, total)
        n0 = self._mask_entry(n0, p, total)
        n1 = self._mask_entry(n1, p + 32, total)
        return r0, r1, n0, n1

    @cute.jit
    def _load_keys(
        self,
        kv: SimpleNamespace,
        row: Int32,
        k_index: Int32,
        k_tile_count: Int32,
        entries: tuple,
        state: pipeline.PipelineState,
        next_row: Int32,
    ) -> pipeline.PipelineState:
        """Pipeline KV pool index loads two iterations ahead of the copies."""
        total, r0, r1, n0, n1 = entries
        list_addr = self._list_addr(kv.lists_base, row * self.attn_mult)
        p = (k_index + 1) * self.mma_qk_tiler[1] + kv.cta * self.half_tile + cute.arch.lane_idx()
        initial_count = k_tile_count
        while k_tile_count > 0:
            p = p + self.mma_qk_tiler[1]
            m0, m1 = Int32(-1), Int32(-1)
            if k_tile_count > 2:
                m0 = self._list_entry(list_addr, p, total)
                m1 = self._list_entry(list_addr, p + 32, total)
            # Decoding the lookahead entries here would stall this copy on their global loads.
            state = self._load_k_tile(kv, state, (self._pool_row(r0), self._pool_row(r1)))
            if cutlass.const_expr(not self.split_combine):
                if k_tile_count == cutlass.min(initial_count, self.Q_PREFETCH_TILES):
                    self._prefetch_q(kv, next_row)
            k_tile_count -= 1
            r0, r1, n0, n1 = n0, n1, m0, m1
        return state

    @cute.jit
    def _list_bound(self, common_params, k_index: Int32, col: Int32, desc=None) -> Int32:
        bound = common_params.total - k_index * self.mma_qk_tiler[1]
        if col >= self.half_tile:
            bound = bound - self.half_tile
        return bound

    @cute.jit
    def _pair_keep_words(self, common_params: SimpleNamespace, k_index: Int32):
        base = common_params.list_base + Int64(k_index * self.mma_qk_tiler[1]) * 4
        lane = cute.arch.lane_idx()
        return [ldg_cg(base + Int64(lane + 32 * q) * 4) for q in range(4)]

    @cute.jit
    def _pair_keep_ballot(self, common_params: SimpleNamespace, k_index, entries: list):
        bit = self.PAIR_BIT_0 + cute.arch.block_idx_in_cluster() % 2
        return [Int32(cute.arch.vote_ballot_sync(((e >> bit) & Int32(1)) != 0)) for e in entries]

    @cute.jit
    def _list_first_masked_tile(self, common_params: SimpleNamespace) -> Int32:
        """Only the row's last tile can hold columns past its ``total`` keys."""
        return common_params.total // self.mma_qk_tiler[1]

    @cute.jit
    def _row_total(self, rows: SimpleNamespace, row: Int32) -> Int32:
        state = self._state_addr(rows.states_base, row * self.attn_mult)
        return cutlass.min(ldg_cg(state), Int32(self.list_cap))

    @cute.jit
    def _unit_total(self, rows: SimpleNamespace, row: Int32) -> Int32:
        if cutlass.const_expr(self.cache_counts):
            return cute.arch.shuffle_sync(rows.counts, row // self.max_active_clusters)
        if cutlass.const_expr(self.sc_helpers):
            return rows.total
        return self._row_total(rows, row)

    @cute.jit
    def _tile_range(self, rows, coord, sched, split_kv, cache_seqs) -> tuple[Int32, Int32]:
        """Publish padded lengths for the reducer and return the live tile range."""
        if cutlass.const_expr(self.sc_helpers):
            return self._split_range(self._tile_count(rows.total), coord[3], split_kv)
        if cutlass.const_expr(self.cache_counts):
            return Int32(0), self._tile_count(self._unit_total(rows, coord[2]))
        if cutlass.const_expr(self.sk_kept):
            # The scheduler already partitioned the exact (padded) tile counts.
            return sched.off, sched.take()
        row = coord[2]
        n = Int32(0)
        if cute.arch.lane_idx() == 0:
            n = self._tile_count(self._row_total(rows, row))
        cute.arch.sync_warp()
        n = cute.arch.make_warp_uniform(cute.arch.shuffle_sync(n, 0))
        if cutlass.const_expr(self.stream_k):
            end = sched.off + sched.take()
            last = Int32(end == sched.p)
            end = cutlass.min(end, n) * (1 - last) + n * last
            return sched.off, cute.arch.make_warp_uniform(cutlass.max(end - sched.off, 0))
        if cute.arch.lane_idx() == 0 and coord[3] == 0:
            cache_seqs[row] = n * self.mma_qk_tiler[1]
        return self._split_range(n, coord[3], split_kv)

    @cute.jit
    def _split_range(self, n: Int32, split: Int32, split_kv: Int32) -> tuple[Int32, Int32]:
        """Return the live split range without publishing lengths to the reducer."""
        per = (n + split_kv - 1) // split_kv
        start = split * per
        return start, cutlass.max(cutlass.min(n, start + per) - start, 0)

    def _take_regs(self, n):
        """Pick the legal register instruction relative to the launch allocation."""
        if n >= self.launch_reg_num:
            cute.arch.setmaxregister_increase(n)
        else:
            cute.arch.setmaxregister_decrease(n)

    def _softmax_unit(self, work_tile, warp_idx):
        """The second group skips all tiles in single-group mode."""
        if self.one_softmax:
            return work_tile.is_valid_tile & (warp_idx < self.second_compute_warp_ids[0])
        return work_tile.is_valid_tile

    @cute.jit
    def _tile_count(self, total: Int32) -> Int32:
        """Every row consumes at least one tile, even when all its keys are masked."""
        tile = self.mma_qk_tiler[1]
        return cutlass.max((total + tile - 1) // tile, 1)

    @cute.jit
    def _plan_tiles(self, length: Int32) -> Int32:
        """Estimate work from the causal length and top-k, bounded by the list capacity."""
        kept = cutlass.min(length, Int32(self.topk * (3 if self.pair_rows else 2) // 2))
        return cutlass.min(self._tile_count(kept), Int32(self.list_cap // self.mma_qk_tiler[1]))

    @cute.jit
    def _row_at(self, mCtxLens: cute.Tensor, x: Int32):
        """Locate a planned tile by walking 32 rows at a time."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        row, start0, p0 = batch, Int32(0), Int32(1)
        carry = Int32(0)
        for base in cutlass.range(0, batch, 32, unroll=4):
            r = base + lane
            n = Int32(0)
            if r < batch:
                n = self._plan_tiles(mCtxLens[r])
            incl = n
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if lane >= 1 << d:
                    incl += up
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= x and (x < start + n))
            if hit != 0 and row == batch:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row = base + first
                start0 = cute.arch.shuffle_sync(start, first)
                p0 = cute.arch.shuffle_sync(n, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        return (row, start0, p0)

    @staticmethod
    def sk_plan_max(topk: int, pair_rows: bool, list_tiles: int) -> int:
        """Plan up to 1.5 times top-k keys for a paired union."""
        plan_keys = topk * 3 // 2 if pair_rows else topk
        return min(max((plan_keys + 127) // 128, 1), list_tiles)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def sk_max_units(rows: int, clusters: int, plan: int) -> int:
        """Bound the rows touched by one cluster after rounding share boundaries."""
        total = rows * plan
        sharing = min(clusters, max(total // plan, 1))
        snap = VarlenSparseMlaDecodeFP8.SK_SNAP

        def edge(x):
            start = x // plan * plan
            if x < total:
                if x - start < snap:
                    return start
                if start + plan - x < snap:
                    return start + plan
            return x

        most = 0
        for c in range(sharing):
            g0 = edge(min(c * total // sharing, total))
            g1 = edge(min((c + 1) * total // sharing, total))
            if g1 > g0:
                most = max(most, (g1 - 1) // plan - g0 // plan + 1)
        return most

    @cute.jit
    def _kept_tiles(self, mStates: cute.Tensor, row) -> Int32:
        state = self._state_addr(mStates.iterator.toint(), row * self.attn_mult)
        return self._tile_count(cutlass.min(ldg_cg(state), Int32(self.list_cap)))

    @cute.jit
    def _row_table(self, mCtxLens: cute.Tensor) -> SimpleNamespace:
        """Load all lengths before computing tile counts to hide global memory latency."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        r = self.table_rows
        lens = [mCtxLens[cutlass.min(r * lane + j, batch - 1)] for j in range(r)]
        return self._tile_table([self._plan_tiles(x) for x in lens], batch)

    @cute.jit
    def _kept_table(self, rows: SimpleNamespace) -> SimpleNamespace:
        """Count actual tiles and find the longest row to bound the size of each share."""
        lane = cute.arch.lane_idx()
        batch = rows.lens.shape[0]
        r = self.table_rows
        # Issue all reads before consuming them to overlap the L2 accesses.
        counts = [self._row_total(rows, cutlass.min(r * lane + j, batch - 1)) for j in range(r)]
        tiles = [self._tile_count(count) for count in counts]
        table = self._tile_table(tiles, batch)
        most = Int32(1)
        for j in cutlass.range_constexpr(r):
            most = cutlass.max(most, table.ns[j])
        for d in cutlass.range_constexpr(5):
            most = cutlass.max(most, cute.arch.shuffle_sync_bfly(most, offset=1 << d))
        table.most = most
        return table

    @cute.jit
    def _tile_table(self, tiles, batch) -> SimpleNamespace:
        """Prefix-sum the tile counts across lanes, with a contiguous run of rows per lane."""
        lane = cute.arch.lane_idx()
        r = self.table_rows
        ns = [tiles[j] * Int32(r * lane + j < batch) for j in range(r)]
        own = Int32(0)
        for j in cutlass.range_constexpr(r):
            own = own + ns[j]
        incl = own
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= 1 << d:
                incl += up
        base = incl - own
        starts = []
        acc = base
        for j in cutlass.range_constexpr(r):
            starts.append(acc)
            acc = acc + ns[j]
        return SimpleNamespace(
            ns=ns, starts=starts, base=base, sum=own, total=cute.arch.shuffle_sync(incl, 31)
        )

    @cute.jit
    def _row_find(self, mCtxLens: cute.Tensor, x: Int32, table=None):
        """Return the row, its starting tile and size, using the register table if available."""
        row = Int32(mCtxLens.shape[0])
        start0 = Int32(0)
        p0 = Int32(1)
        if cutlass.const_expr(table is None):
            (row, start0, p0) = self._row_at(mCtxLens, x)
        else:
            lane = cute.arch.lane_idx()
            r = self.table_rows
            hit = cute.arch.vote_ballot_sync(
                table.sum > 0 and table.base <= x and (x < table.base + table.sum)
            )
            mine_row = Int32(0)
            mine_start = Int32(0)
            mine_p = Int32(1)
            for j in cutlass.range_constexpr(r):
                n = table.ns[j]
                start = table.starts[j]
                if n > 0 and start <= x and (x < start + n):
                    mine_row = r * lane + j
                    mine_start = start
                    mine_p = n
            if hit != 0:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row = cute.arch.shuffle_sync(mine_row, first)
                start0 = cute.arch.shuffle_sync(mine_start, first)
                p0 = cute.arch.shuffle_sync(mine_p, first)
        return (row, start0, p0)

    @cute.jit
    def _snap(self, mCtxLens: cute.Tensor, x: Int32, table=None) -> Int32:
        """Move a boundary to a nearby row edge to avoid very small pieces."""
        (row, start, p) = self._row_find(mCtxLens, x, table)
        y = x
        if row < mCtxLens.shape[0]:
            if x - start < self.SK_SNAP:
                y = start
            elif start + p - x < self.SK_SNAP:
                y = start + p
        return y

    @cute.jit
    def _attn_range(self, mCtxLens: cute.Tensor, cluster, clusters, table=None):
        """Divide the planned tiles among clusters, snapping both ends to nearby row edges.

        The minimum share ensures at most two clusters touch any row."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        total = Int32(0)
        if cutlass.const_expr(table is not None):
            total = table.total
        else:
            for r in cutlass.range(lane, batch, 32, unroll=4):
                total = total + self._plan_tiles(mCtxLens[r])
            for s in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        mins = Int32(self.sk_min_share)
        if cutlass.const_expr(self.sk_kept and table is not None):
            mins = table.most
        sharing = cutlass.min(clusters, cutlass.max(total // mins, 1))
        g0 = self._snap(mCtxLens, cutlass.min(cluster * total // sharing, total), table)
        g1 = self._snap(mCtxLens, cutlass.min((cluster + 1) * total // sharing, total), table)
        (row0, start0, p0) = self._row_find(mCtxLens, g0, table)
        u = cute.arch.make_warp_uniform
        return (u(row0), u(g0 - start0), u(p0), u(g0), u(g1))

    @cute.jit
    def _attn_scheduler(self, tile_sched_params, rows: SimpleNamespace):
        """Read the share published by the K loader, or use the persistent static scheduler."""
        if cutlass.const_expr(self.stream_k):
            u = cute.arch.make_warp_uniform
            row0, off0, p0, g0, g1 = [u(rows.sk_pre[8 + i]) for i in range(5)]
            states = rows.states if cutlass.const_expr(self.sk_kept) else None
            return StreamKScheduler(self, rows.lens, row0, off0, p0, g1 - g0, states=states)
        return create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )

    @cute.jit
    def _sk_arrive(self, states_base: Int64, tile_sched, share, tidx: Int32):
        """Record arrival order for a cut row before the first tile hides the atomic latency."""
        cut = (tile_sched.off != 0) | (tile_sched.rem < tile_sched.p)
        if cut & (tidx % (self.group_threads) == 0):
            row = tile_sched.row * self.attn_mult
            cta = cute.arch.block_idx()[0] % 2
            share[4] = _increment(self._state_addr(states_base, row) + (7 + cta) * 4, "relaxed")

    def _split_combine_ring_bytes(self) -> int:
        """Reserve one 32-byte chunk per thread per staged piece."""
        nthr = self.group_threads
        chunks = self.iterations_pv_n * (self.thread_cols // 16)
        most = max((n * ((chunks + n - 1) // n) for n in range(1, self.SC_MAX_SPLITS + 1)))
        return most * nthr * 32

    @cute.jit
    def epilogue(self, common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max):
        """Dispatch to the whole-row, stream-K, split-KV or standalone reduction path."""
        p, epi, state = common_params, epilogue_params, mma_o_consumer_state
        if cutlass.const_expr(self.split_combine):
            return self._split_combine_epilogue(p, epi, state, row_sum, row_max)
        if cutlass.const_expr(not self.stream_k and p.mAccO is not None):
            return _VarlenSparseMlaBaseFP8.epilogue(self, p, epi, state, row_sum, row_max)
        row_sum = self._sum_halves(p, row_sum)
        if cutlass.const_expr(self.stream_k):
            if p.sched.off == 0 and p.sched.rem >= p.sched.p:
                whole = SimpleNamespace(**{**vars(p), "mAccO": None})
                state = self._whole_epilogue(whole, epi, state, row_sum)
            else:
                state = self._sk_cut_epilogue(p, epi, state, row_sum, row_max)
            return state
        return self._whole_epilogue(p, epi, state, row_sum)

    @cute.jit
    def _sum_halves(self, p: SimpleNamespace, row_sum: Float32) -> Float32:
        # Each half of the correction group owns half the columns for the same heads.
        tidx = p.tidx % self.group_threads
        p.smem_exchange[tidx] = row_sum
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        return row_sum + p.smem_exchange[(tidx + self.group_threads // 2) % self.group_threads]

    @cute.jit
    def _whole_epilogue(self, p, epi, state, row_sum) -> pipeline.PipelineState:
        scale = epi.output_scale * cute.arch.rcp_approx(row_sum)
        for i in cutlass.range(self.iterations_pv_n, unroll=1):
            self._whole_store_d_tile(p, state, i, scale)
            state.advance()
        return state

    @cute.jit
    def _whole_store_d_tile(self, p, o_state, iter_n: Int32, scale: Float32) -> None:
        """Release the output stage as soon as the tile is in registers."""
        p.mma_o_pipeline.consumer_wait(o_state)
        copy, _, src, dst, coords, frag_o = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
        cute.copy(copy, src, frag_o)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(o_state)
        for i in cutlass.range(cute.size(frag_o), vectorize=True, unroll_full=True):
            frag_o[i] = frag_o[i] * scale
        result = cute.make_fragment_like(dst, self.o_dtype)
        result.store(frag_o.load().to(self.o_dtype))
        if cute.elem_less(coords[0][0], p.H):
            self._store_row_segment(result, dst)

    @cute.jit
    def _sk_cut_epilogue(self, p, epi, state, row_sum, row_max) -> pipeline.PipelineState:
        """The last piece to start combines the other piece with its own TMEM output."""
        # Cluster c owns its first row's tail in slot 2c and its last row's head in 2c+1.
        cluster = cute.arch.block_idx()[0] // 2
        tail = Int32(p.sched.off > 0)
        sk = SimpleNamespace(
            row=p.sched.row,
            cta=cute.arch.block_idx()[0] % 2,
            slot=2 * cluster + 1 - tail,
            other_slot=2 * cluster + 2 - 3 * tail,
            states_base=p.states_base,
            ws_o=p.mAccO.iterator.toint(),
            ws_lse=epi.mAccLSE.iterator.toint(),
            out=p.mO.iterator.toint(),
        )
        piece = SimpleNamespace(**{**vars(p), "mAccO": None}, sk=sk)
        # The row-sum barrier orders thread zero's arrival before these reads.
        arrived = cute.arch.make_warp_uniform(p.sk_share[4])
        live = Int32(2)
        if tail == 0 and p.sched.off + p.sched.take() >= p.K // self.mma_qk_tiler[1]:
            live = Int32(1)
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epi.softmax_scale_log2 * row_max
        )
        if arrived == live - 1:
            if live == 1:
                state = self._sk_combine(piece, epi, state, row_sum, lse, 1)
            else:
                state = self._sk_combine(piece, epi, state, row_sum, lse, 2)
        else:
            tidx = p.tidx % self.group_threads
            if tidx < self.cta_heads:
                st_global_f32(
                    sk.ws_lse + Int64(sk.slot * 128 + sk.cta * self.cta_heads + tidx) * 4, lse
                )
            scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
            for i in cutlass.range_constexpr(self.iterations_pv_n):
                self._write_partial(piece, state, i, sk.ws_o, sk.slot, scale, True)
                state.advance()
            written = self._state_addr(sk.states_base, sk.row * self.attn_mult) + (5 + sk.cta) * 4
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            if tidx == 0:
                red_add_release_global(written, Int32(1))
        return state

    def _sk_part(self, ws_o, slot, cta, tidx, iter_n: int, c):
        """Interleave 16 BF16 values per thread so each warp accesses a contiguous KiB."""
        nthr, cols = self.group_threads, self.thread_cols
        chunks = self.cta_heads * self.latent_dim // 16
        k = iter_n * (cols // 16) + c
        return ws_o + ((Int64(slot) * 2 + cta) * chunks + k * nthr + tidx) * 32

    @cute.jit
    def _piece_weights(self, lse, other, scale) -> tuple[Float32, Float32]:
        lmax = cute.arch.fmax(lse, other)
        a = cute.math.exp2(lse - lmax, fastmath=True)
        b = cute.math.exp2(other - lmax, fastmath=True)
        inv = cute.arch.rcp_approx(a + b)
        return scale * a * inv, b * inv

    @cute.jit
    def _sk_combine(
        self, p, epi, o_state, row_sum, lse_own, n: cutlass.Constexpr
    ) -> pipeline.PipelineState:
        """Prefetch the neighboring piece in chunks while reading TMEM."""
        sk = p.sk
        nthr = self.group_threads
        tidx = p.tidx % nthr
        half_heads = self.cta_heads
        state = self._state_addr(sk.states_base, sk.row * self.attn_mult)
        if cutlass.const_expr(n > 1):
            if tidx == 0:
                while ld_acquire_gpu(state + (5 + sk.cta) * 4) < n - 1:
                    nanosleep(Int32(100))
        if tidx == 0:
            st_relaxed_gpu(state + (5 + sk.cta) * 4, Int32(0))
            st_relaxed_gpu(state + (7 + sk.cta) * 4, Int32(0))
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        head = sk.cta * half_heads + tidx % half_heads
        w_own = epi.output_scale * cute.arch.rcp_approx(row_sum)
        w_other = Float32(0.0)
        slot = Int32(0)
        cols = self.thread_cols
        reps = cols // 32
        order = [(i, j) for i in range(self.iterations_pv_n) for j in range(reps)]
        # Stagger the next load ahead of the TMEM read to keep the unpaired
        # Stream-K scheduler's row pointer in registers.
        depth = 4 if self.pair_rows else 5

        def chunk(k):
            i, j = order[k]
            return [
                w
                for c in range(2)
                for w in ldg_v8_no_alloc(self._sk_part(sk.ws_o, slot, sk.cta, tidx, i, 2 * j + c))
            ]

        pend = []
        if cutlass.const_expr(n > 1):
            slot = sk.other_slot
            pend = [chunk(k) for k in range(depth)]
            lse = ldg_cg_f32(sk.ws_lse + Int64(slot * 128 + head) * 4)
            w_own, w_other = self._piece_weights(lse_own, lse, w_own)
        out = sk.out + (Int64(sk.row) * self.num_heads + head) * self.latent_dim * 2
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            p.mma_o_pipeline.consumer_wait(o_state)
            copy, _, src, _, _, frag_o = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
            assert cute.size(frag_o, mode=[2]) == reps
            frag = cute.make_fragment_like(frag_o[None, None, 0])
            vals = cute.size(frag)
            d0 = iter_n * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
            for j in cutlass.range_constexpr(reps):
                k = iter_n * reps + j
                cur = []
                if cutlass.const_expr(n > 1):
                    cur = pend[0]
                    pend = pend[1:]
                    if cutlass.const_expr(k + depth < len(order)):
                        pend = pend + [chunk(k + depth)]
                cute.copy(copy, src[None, None, j], frag)
                cute.arch.fence_view_async_tmem_load()
                for q in cutlass.range_constexpr(vals // 16):
                    o = [w_own * frag[16 * q + e] for e in range(16)]
                    if cutlass.const_expr(n > 1):
                        for e in cutlass.range_constexpr(8):
                            o[2 * e] = o[2 * e] + w_other * bf16_lo(cur[8 * q + e])
                            o[2 * e + 1] = o[2 * e + 1] + w_other * bf16_hi(cur[8 * q + e])
                    if head < self.num_heads:
                        st_global_v8_b32(
                            out + (d0 + vals * j + 16 * q) * 2,
                            [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)],
                        )
            cute.arch.fence_view_async_tmem_load()
            p.mma_o_pipeline.consumer_release(o_state)
            o_state.advance()
        return o_state

    @cute.jit
    def _sc_arrive_wait(self, arrived_addr, gen_addr, gen0, live):
        """The last split resets the arrival count and advances the generation."""
        prior = _increment(arrived_addr, "acq_rel")
        if prior == live - 1:
            st_relaxed_gpu(arrived_addr, Int32(0))
            red_add_release_global(gen_addr, Int32(1))
        else:
            # Either the full count or the new generation ends the wait.
            # The fence gives the preceding relaxed polls acquire semantics.
            done = Int32(0)
            while done == 0:
                n_arrived = ld_relaxed_gpu(arrived_addr)
                gen = ld_relaxed_gpu(gen_addr)
                if n_arrived == live or gen != gen0:
                    done = Int32(1)
                else:
                    nanosleep(Int32(32))
            fence_gpu()

    @cute.jit
    def _combine_two(
        self, p, o_state, ws_o, ws_lse, slot0, head, scale, lse, arrived_addr, gen_addr, gen0
    ):
        """Split s keeps D tile s in TMEM and sends tile 1-s to its peer via the workspace."""
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        cpd = cols // 16
        tidx = p.tidx % nthr
        cta = cute.arch.block_idx()[0] % 2
        row, split = p.blk_coord[2:4]
        other = 1 - split
        st = [o_state.clone(), o_state.clone()]
        st[1].advance()
        o_state.advance()
        o_state.advance()
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            p.mma_o_pipeline.consumer_wait(st[iter_n])
        whole = SimpleNamespace(**{**vars(p), "mAccO": None})
        piece = SimpleNamespace(**vars(p))
        ring = p.ring
        out = p.mO.iterator.toint()
        # This thread's lane (its warp's quarter) and D tile 0's first column.
        taddr = Int32(p.tmem_ptr.toint()) + ((tidx // 32 * 32) << 16) + self.tmem_o_offset
        if cutlass.const_expr(not self.sc_compact):
            _, _, _, _, _, own = self._tmem_load_partition(p, p.tiled_mma_pv, 0)
        if p.K <= self.mma_qk_tiler[1]:
            self._whole_store_d_tile(whole, st[0], 0, scale)
            self._whole_store_d_tile(whole, st[1], 1, scale)
        else:
            if cutlass.const_expr(self.sc_compact):
                # The other split's D tile, normalized, to this split's slot.
                for v in cutlass.range(cpd, unroll=1):
                    x = tmem_ld_x16(taddr + other * cols + v * 16)
                    tmem_wait_ld()
                    st_global_v8_b32(
                        self._sk_part(ws_o, slot0 + split, cta, tidx, other, v),
                        [pack_bf16x2(x[2 * i] * scale, x[2 * i + 1] * scale) for i in range(8)],
                    )
            else:
                if split != 0:
                    self._write_partial(piece, st[0], 0, ws_o, slot0 + split, scale, True)
                    self._sc_tmem_load(piece, st[1], 1, own)
                else:
                    self._write_partial(piece, st[1], 1, ws_o, slot0 + split, scale, True)
                    self._sc_tmem_load(piece, st[0], 0, own)
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            if tidx == 0:
                self._sc_arrive_wait(arrived_addr, gen_addr, gen0, Int32(2))
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            for v in cutlass.range_constexpr(cpd):
                src = self._sk_part(ws_o, slot0 + other, cta, tidx, 0, split * cpd + v)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32, src, 16)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32 + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lse_o = ldg_cg_f32(ws_lse + Int64((slot0 + other) * 128 + head) * 4)
            w_own, w_other = self._piece_weights(lse, lse_o, scale)
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(self.sc_compact):
                d0 = split * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
                base = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
                for v in cutlass.range(cpd, unroll=1):
                    x = tmem_ld_x16(taddr + split * cols + v * 16)
                    a8 = ring + (v * nthr + tidx) * 32
                    w8 = ld_shared_v4(a8) + ld_shared_v4(a8 + 16)
                    tmem_wait_ld()
                    if head < self.num_heads:
                        self._store_weighted(base + 32 * v, x, w8, w_own, w_other)
                self._release_pair(piece, st[0], st[1])
            else:
                self._sc_tmem_combine(piece, own, split, w_own, w_other, row, head)
        return o_state

    @cute.jit
    def _release_pair(self, p, first, second) -> None:
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(first)
        p.mma_o_pipeline.consumer_release(second)

    @cute.jit
    def _write_partial(self, p, state, i, ws, slot, scale, active) -> None:
        """Release each PV stage once its normalized partial can be stored from registers."""
        if cutlass.const_expr(not self.split_combine_tmem):
            p.mma_o_pipeline.consumer_wait(state)
        copy, _, src, _, _, frag = self._tmem_load_partition(p, p.tiled_mma_pv, i)
        cute.copy(copy, src, frag)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(state)
        if active:
            self._sc_store_partial(
                frag, ws, slot, cute.arch.block_idx()[0] % 2, p.tidx % self.group_threads, i, scale
            )

    @cute.jit
    def _sc_store_partial(self, frag: cute.Tensor, ws_o, slot, cta, tidx, iter_n, scale):
        """Store BF16 partials in the combine layout or the caller's V-absorb layout."""
        for i in cutlass.range(cute.size(frag), vectorize=True, unroll_full=True):
            frag[i] = frag[i] * scale
        half_heads, cols = self.cta_heads, self.thread_cols
        for v in cutlass.range_constexpr(cute.size(frag) // 16):
            addr = self._sk_part(ws_o, slot, cta, tidx, iter_n, v)
            if cutlass.const_expr(self.sc_defer):
                # V absorb reads contiguous head-major partials, with one slot per query.
                head = tidx % half_heads
                if cutlass.const_expr(not self.pair_rows):
                    head = head + cta * half_heads
                row = Int64(slot) * self.sc_slot_heads + head
                col = iter_n * self.mma_pv_tiler[1] + (tidx // half_heads) * cols + v * 16
                addr = ws_o + (row * self.latent_dim + col) * 2
            words = [pack_bf16x2(frag[16 * v + 2 * i], frag[16 * v + 2 * i + 1]) for i in range(8)]
            st_global_v8_b32(addr, words)

    @cute.jit
    def _sc_tmem_load(
        self, p: SimpleNamespace, o_state, iter_n: cutlass.Constexpr, frag: cute.Tensor
    ):
        """Read and release the retained D tile."""
        copy, _, src, _, _, _ = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
        cute.copy(copy, src, frag)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(o_state)

    @cute.jit
    def _sc_tmem_combine(self, p, own, d_tile, w_own, w_other, row, head) -> None:
        """Combine a register tile with the peer partial staged in the K ring."""
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        tidx = p.tidx % nthr
        ring = p.ring
        out = p.mO.iterator.toint()
        d0 = d_tile * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
        base = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
        for v in cutlass.range_constexpr(cute.size(own) // 16):
            a = ring + (v * nthr + tidx) * 32
            w8 = ld_shared_v4(a) + ld_shared_v4(a + 16)
            if head < self.num_heads:
                x = [own[16 * v + i] for i in range(16)]
                self._store_weighted(base + 32 * v, x, w8, w_own, w_other)

    @cute.jit
    def _store_weighted(self, dst, x, words, a, b) -> None:
        pairs = [
            self._pack_out2(
                a * x[2 * i] + b * bf16_lo(words[i]), a * x[2 * i + 1] + b * bf16_hi(words[i])
            )
            for i in range(8)
        ]
        st_global_v8_b32(dst, pairs)

    @cute.jit
    def _split_combine_epilogue(self, p, epi, o_state, row_sum, row_max) -> pipeline.PipelineState:
        """Store each split and combine only the live splits of a row.

        All splits are resident together. Each split stages its share of the
        output columns in the freed K ring and weights them by their LSEs.
        """
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        tidx = p.tidx % nthr
        cpd = cols // 16
        chunks = self.iterations_pv_n * cpd
        cta = cute.arch.block_idx()[0] % 2
        row, split = p.blk_coord[2:4]
        n_split = p.split_kv
        state = self._state_addr(p.states_base, row * self.attn_mult)
        arrived_addr = state + (self.SC_ARRIVED_WORD + cta) * 4
        gen_addr = state + (self.SC_GEN_WORD + cta) * 4
        gen0 = Int32(0)
        if cutlass.const_expr(not self.sc_helpers and not self.sc_defer):
            if tidx == 0:
                gen0 = ld_relaxed_gpu(gen_addr)
        row_sum = self._sum_halves(p, row_sum)
        ws_o = p.mAccO.iterator.toint()
        ws_lse = epi.mAccLSE.iterator.toint()
        slot0 = row * n_split
        head = cta * half_heads + tidx % half_heads
        # A CTA whose heads are all padding (64 heads, odd CTAs) only drains its pipeline.
        active = cta * half_heads < self.num_heads
        slot = slot0 + split
        lse_head = head
        if cutlass.const_expr(self.sc_defer and self.pair_rows):
            slot = (row * 2 + cta) * n_split + split
            lse_head = tidx % half_heads
        lse = (
            cute.math.log2(row_sum, fastmath=True)
            - self.p_exp_offset
            + epi.softmax_scale_log2 * row_max
        )
        if tidx < half_heads and (active or self.split_combine_tmem):
            st_global_f32(ws_lse + Int64(slot * self.sc_slot_heads + lse_head) * 4, lse)
        scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
        if cutlass.const_expr(self.split_combine_tmem):
            return self._combine_two(
                p, o_state, ws_o, ws_lse, slot0, head, scale, lse, arrived_addr, gen_addr, gen0
            )
        if cutlass.const_expr(self.sc_lean and not self.sc_helpers):
            for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
                self._write_partial(p, o_state, iter_n, ws_o, slot, scale, active)
                o_state.advance()
        else:
            for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
                self._write_partial(p, o_state, iter_n, ws_o, slot, scale, active)
                o_state.advance()
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        n_tiles = p.K // self.mma_qk_tiler[1]
        per = (n_tiles + n_split - 1) // n_split
        live = (n_tiles + per - 1) // per
        if cutlass.const_expr(self.sc_defer):
            # The V projection consumes all slots. Mark the unused splits with zero weight.
            if split == 0 and tidx < half_heads and active:
                for q in cutlass.range(live, n_split, unroll=1):
                    addr = ws_lse + Int64((slot + q) * self.sc_slot_heads + lse_head) * 4
                    st_global_f32(addr, Float32(-self.acc_dtype.inf))
            return o_state
        if cutlass.const_expr(self.sc_helpers):
            if tidx == 0 and active:
                red_add_release_global(state + (p.sc_word + cta) * 4, Int32(1) + (live << 16))
            return o_state
        if tidx == 0 and active:
            self._sc_arrive_wait(arrived_addr, gen_addr, gen0, live)
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        ring = p.ring
        # The splits' weights in the (now free) V ring, read back per split.
        sW = cute.make_tensor(
            cute.recast_ptr(p.vring, dtype=Float32),
            cute.make_layout(self.SC_MAX_SPLITS * nthr),
        )
        out = p.mO.iterator.toint()
        if active:
            c0 = split * chunks // live
            nc = (split + 1) * chunks // live - c0
            # Interleave each chunk across all live splits in the freed K ring.
            for j in cutlass.range(nc, unroll=1):
                for q in cutlass.range(live, unroll=1):
                    src = self._sk_part(ws_o, slot0 + q, cta, tidx, 0, c0 + j)
                    dst = ring + ((j * live + q) * nthr + tidx) * 32
                    cp_async_16_zfill(dst, src, 16)
                    cp_async_16_zfill(dst + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            lses = []
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                v = Float32(-self.acc_dtype.inf)
                if q < live:
                    v = ldg_cg_f32(ws_lse + Int64((slot0 + q) * 128 + head) * 4)
                lses.append(v)
            lmax = Float32(-self.acc_dtype.inf)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                lmax = cute.arch.fmax(lmax, lses[q])
            if lmax == -self.acc_dtype.inf:
                lmax = Float32(0.0)
            wts = [cute.math.exp2(lses[q] - lmax, fastmath=True) for q in range(self.SC_MAX_SPLITS)]
            total = Float32(0.0)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                total = total + wts[q]
            inv = Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                sW[q * nthr + tidx] = wts[q] * inv
            cute.arch.cp_async_wait_group(0)
            acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            for j in cutlass.range(nc, unroll=1):
                acc.fill(0.0)
                for q in cutlass.range(live, unroll=1):
                    a = ring + ((j * live + q) * nthr + tidx) * 32
                    w8 = ld_shared_v4(a) + ld_shared_v4(a + 16)
                    w = sW[q * nthr + tidx]
                    for e in cutlass.range_constexpr(8):
                        acc[2 * e] = acc[2 * e] + w * bf16_lo(w8[e])
                        acc[2 * e + 1] = acc[2 * e + 1] + w * bf16_hi(w8[e])
                o = [acc[e] for e in range(16)]
                k = c0 + j
                d = (k // cpd) * self.mma_pv_tiler[1] + (tidx // half_heads) * cols + (k % cpd) * 16
                if head < self.num_heads:
                    o_addr = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d) * 2
                    o_words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)]
                    st_global_v8_b32(o_addr, o_words)
        return o_state

    @cute.jit
    def _sc_helpers_role(self, tile_sched_params, rows, mAccO, mAccLSE, mO, split_kv, local_warp):
        """Distribute merge tasks among the compute and correction warps of idle CTAs."""
        per_cta = self.num_total_compute_warps + len(self.correction_warp_ids)
        batch = tile_sched_params.problem_shape_b * tile_sched_params.problem_shape_s
        first_idle = 2 * batch * split_kv
        idle = cute.arch.grid_dim()[0] - first_idle
        bidx = cute.arch.block_idx()[0]
        if bidx >= first_idle:
            warp = local_warp * idle + bidx - first_idle
            self._sc_helper_combine(batch, rows, mAccO, mAccLSE, mO, split_kv, warp, idle * per_cta)

    @cute.jit
    def _sc_helper_combine(self, batch, rows, mAccO, mAccLSE, mO, split_kv, warp, n_warps):
        """Merge a 16-column chunk for 16 or 32 heads per warp.

        Adjacent lanes can share a head, reading consecutive 16-byte halves
        of its 32-byte partial and accumulating independent FP32 pairs.

        Each arriving split adds one to the low half of its counter and the live
        split count to the high half. The high half equals the square of the low
        half when all splits have arrived.
        """
        ws_o, ws_lse, out = mAccO.iterator.toint(), mAccLSE.iterator.toint(), mO.iterator.toint()
        half_heads, cols = self.cta_heads, self.thread_cols
        chunks = half_heads * self.latent_dim // 16
        nthr = self.group_threads
        parities = 2 if self.num_heads > half_heads else 1
        lanes_per_head = 2 if self.sc_pair else 1
        heads_per_warp = 32 // lanes_per_head
        values = 16 // lanes_per_head
        groups = half_heads // heads_per_warp
        dchunks = self.latent_dim // 16
        per_row = parities * dchunks * groups
        lane = cute.arch.lane_idx()

        for t in cutlass.range(warp, batch * per_row, n_warps, unroll=1):
            row = t // per_row
            cta = t // (dchunks * groups) % parities
            kd = t // groups % dchunks
            head = t % groups * heads_per_warp + lane // lanes_per_head
            offset = lane % lanes_per_head * values
            d = kd * 16
            col = d % self.mma_pv_tiler[1]
            k = d // self.mma_pv_tiler[1] * (cols // 16) + col % cols // 16
            tid = col // cols * half_heads + head
            state = self._state_addr(rows.states_base, row * self.attn_mult)
            count_addr = state + (rows.sc_word + cta) * 4
            live = Int32(0)
            done = Int32(0)
            while done == 0:
                v = ld_acquire_gpu(count_addr)
                n = v & Int32(65535)
                if n != 0 and v >> 16 == n * n:
                    done = Int32(1)
                    live = n
                else:
                    nanosleep(Int32(32))
            slot0 = row * split_kv
            lse_base = ws_lse + Int64(slot0 * 128 + cta * half_heads + head) * 4
            o_base = ws_o + ((Int64(slot0) * 2 + cta) * chunks + k * nthr + tid) * 32
            o_base = o_base + offset * 2
            lse_step = 128 * 4
            o_step = 2 * chunks * 32
            group = self.sc_helper_group
            neg_inf = Float32(-self.acc_dtype.inf)
            acc = cute.make_rmem_tensor(cute.make_layout(values), Float32)
            acc.fill(0.0)
            lmax = neg_inf
            total = Float32(0.0)
            # The acquire guarantees 0 < live <= split_kv. A group covering
            # split_kv has exactly one iteration and no previous sum to rescale.
            stop = 1 if cutlass.const_expr(self.sc_single) else live
            for g in cutlass.range(0, stop, group, unroll=1):
                gl = lse_base + Int64(g) * lse_step
                go = o_base + Int64(g) * o_step
                lses = []
                pieces = []
                for q in cutlass.range_constexpr(group):
                    ok = Int32(g + q < live)
                    lse = ldg_cg_f32_if(gl + q * lse_step, ok)
                    if g + q >= live:
                        lse = neg_inf
                    lses.append(lse)
                    pieces.append(ldg_partial_if(go + q * o_step, ok, self.sc_vec, values // 2))
                gmax = lmax
                for q in cutlass.range_constexpr(group):
                    gmax = cute.arch.fmax(gmax, lses[q])
                ref = gmax
                if ref == neg_inf:
                    ref = Float32(0.0)
                if cutlass.const_expr(not self.sc_single):
                    alpha = cute.math.exp2(lmax - ref, fastmath=True)
                    total = total * alpha
                    for e in cutlass.range_constexpr(values):
                        acc[e] = acc[e] * alpha
                for q in cutlass.range_constexpr(group):
                    w = cute.math.exp2(lses[q] - ref, fastmath=True)
                    total = total + w
                    for e in cutlass.range_constexpr(values // 2):
                        if cutlass.const_expr(self.sc_pair):
                            pair = (bf16_lo(pieces[q][e]), bf16_hi(pieces[q][e]))
                            acc[2 * e], acc[2 * e + 1] = cute.arch.fma_packed_f32x2(
                                pair, (w, w), (acc[2 * e], acc[2 * e + 1]), rnd="rn"
                            )
                        else:
                            acc[2 * e] = acc[2 * e] + w * bf16_lo(pieces[q][e])
                            acc[2 * e + 1] = acc[2 * e + 1] + w * bf16_hi(pieces[q][e])
                lmax = gmax
            inv = Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            o = [acc[e] * inv for e in range(values)]

            logical_head = cta * half_heads + head
            index = (Int64(row) * self.num_heads + logical_head) * self.latent_dim + d
            words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(values // 2)]
            st_global_output_if(
                out + (index + offset) * 2, words, Int32(logical_head < self.num_heads)
            )

    @cute.jit
    def _pack_out2(self, lo: Float32, hi: Float32) -> Int32:
        """Two output values packed in the output dtype (bf16 or fp16, ``lo`` in the low half)."""
        if cutlass.const_expr(self.o_dtype == cutlass.Float16):
            return pack_f16x2_rn(lo, hi)
        return pack_bf16x2(lo, hi)

    @cute.jit
    def __call__(
        self, q_latent: cute.Tensor, q_rope: cute.Tensor, kv_pool: cute.Tensor,
        o: cute.Tensor, lse: cute.Tensor, workspace: Optional[cute.Tensor],
        split_kv: Int32, cache_seqs: cute.Tensor, attn_lens: cute.Tensor,
        lists: cute.Tensor, states: cute.Tensor, softmax_scale: Float32, output_scale: Float32,
        helper_word: Int32, stream: cuda.CUstream,
    ) -> None:  # fmt: skip
        """Prepare the two-CTA MMA layouts and launch attention and any final reduction."""
        self.q_dtype = q_latent.element_type
        self.k_dtype = self.v_dtype = kv_pool.element_type
        self.o_dtype = o.element_type
        if cutlass.const_expr(self.umma_ptx):
            self._check_umma_ptx()
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Q and KV types differ ({self.q_dtype}, {self.k_dtype})")
        if cutlass.const_expr(q_latent.stride[1] != 1 or q_rope.stride[1] != 1):
            raise ValueError("q_latent and q_rope must have leading dimension 1")
        if cutlass.const_expr(kv_pool.stride[1] != 1 or o.stride[1] != 1 or lse.stride[0] != 1):
            raise ValueError("Expected contiguous KV and O columns and contiguous LSE heads")

        def flatten_q(t):
            shape = (self.total_q_rows, t.shape[1], t.shape[3])
            stride = (t.stride[0], t.stride[1], t.stride[3])
            return cute.make_tensor(t.iterator, cute.make_layout(shape, stride=stride))

        q_latent, q_rope = flatten_q(q_latent), flatten_q(q_rope)
        o_unpacked, lse_unpacked = o, lse
        m, batch = self.mma_qk_tiler[0], o.shape[3]
        q_tiles = cute.ceil_div(o.shape[0] * o.shape[2], m)
        o_stride = (o.stride[0], o.stride[1], o.stride[0] * m, o.stride[3])
        lse_stride = (lse.stride[0], lse.stride[0] * m, lse.stride[2])
        o = cute.make_tensor(
            o.iterator, cute.make_layout((m, o.shape[1], q_tiles, batch), stride=o_stride)
        )
        lse = cute.make_tensor(
            lse.iterator, cute.make_layout((m, q_tiles, batch), stride=lse_stride)
        )
        slots = 2 * self.max_active_clusters if self.stream_k else batch
        acc_o, acc_lse = self.initialize_workspace(
            m, o.shape[1], q_tiles, slots, split_kv, Float32, workspace
        )
        self._setup_attributes()
        cta_group = tcgen05.CtaGroup.TWO
        dtype = self.q_dtype
        k_major, mn_major = OperandMajorMode.K, OperandMajorMode.MN
        tiled_mma_qk = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, k_major, k_major, Float32, cta_group, self.mma_qk_tiler[:2]
        )
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, k_major, mn_major, Float32, cta_group, self.mma_pv_tiler[:2]
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_qk.thr_id.shape,)
        )

        def staged(make_layout, mma, tiler, iterations, stages):
            layout = make_layout(mma, tiler, dtype, iterations * stages)
            return cute.logical_divide(layout, (None, None, None, iterations))

        layout_a = sm100_utils.make_smem_layout_a
        layout_b = sm100_utils.make_smem_layout_b
        qk, rope, pv = self.mma_qk_tiler, self.mma_qk_rope_tiler, self.mma_pv_tiler
        iters = self.iterations_qk_latent
        q_layout = staged(layout_a, tiled_mma_qk, qk, iters, self.load_q_stage)
        k_layout = staged(layout_b, tiled_mma_qk, qk, iters, self.k_ring_stages)
        qr_layout = layout_a(tiled_mma_qk, rope, dtype, self.load_q_stage)
        kr_layout = layout_b(tiled_mma_qk, rope, dtype, self.k_ring_stages)
        p_layout = staged(layout_a, tiled_mma_pv, pv, self.iterations_pv_k, self.p_mma_stage)
        v_iters = self.iterations_pv_k * self.iterations_pv_n
        v_layout = staged(layout_b, tiled_mma_pv, pv, v_iters, self.v_ring_stages)
        v_layout = cute.logical_divide(v_layout, (None, None, None, (self.iterations_pv_n, None)))

        def query_tma(tensor, layout, tiler):
            smem = cute.select(layout, mode=[0, 1, 2])
            op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            return cute.nvgpu.make_tiled_tma_atom_A(
                op, tensor, smem, tiler, tiled_mma_qk, cta_layout_vmnk.shape
            )

        tma_atom_q_latent, tma_q = query_tma(q_latent, q_layout, qk)
        tma_atom_q_rope, tma_qr = query_tma(q_rope, qr_layout, rope)
        self.tma_copy_q_bytes = (
            cute.size_in_bytes(dtype, q_layout) + cute.size_in_bytes(dtype, qr_layout)
        ) * cute.size(tiled_mma_qk.thr_id.shape)
        params, grid = self._compute_grid(
            batch, q_tiles, split_kv, self.cluster_shape_mnk, self.max_active_clusters, True
        )
        if cutlass.const_expr(self.sc_helpers or self.stream_k):
            grid = (2 * self.max_active_clusters, 1, 1)
        kc_bytes = cute.cosize(k_layout)
        assert not self.split_combine or kc_bytes >= self._split_combine_ring_bytes()

        def aligned(layout):
            return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], 1024]

        @cute.struct
        class SplitKVKernelSharedStorage:
            load_q_bar: cute.struct.MemRange[Int64, self.load_q_stage * 2]
            load_k_bar: cute.struct.MemRange[Int64, self.load_k_stage * 2]
            load_v_bar: cute.struct.MemRange[Int64, self.load_v_stage * 2]
            load_k_peer_bar: cute.struct.MemRange[Int64, self.load_k_stage]
            load_v_peer_bar: cute.struct.MemRange[Int64, self.load_v_stage]
            kv_rope_bar: cute.struct.MemRange[Int64, self.k_ring_stages * 2]
            mma_s_bar: cute.struct.MemRange[Int64, self.mma_s_stage * 2]
            p_mma_bar: cute.struct.MemRange[Int64, self.p_mma_stage * 2]
            p_cor_bar: cute.struct.MemRange[Int64, self.p_cor_stage * 2]
            mma_o_bar: cute.struct.MemRange[Int64, self.mma_o_stage * 2]
            smem_p: aligned(p_layout)
            smem_kc_latent: aligned(k_layout)
            smem_kc_rope: aligned(kr_layout)
            smem_q_latent: aligned(q_layout)
            smem_q_rope: aligned(qr_layout)
            smem_vc: aligned(v_layout)
            softmax_exchange: cute.struct.MemRange[self.acc_dtype, 2 * self.group_threads]
            epilogue_exchange: cute.struct.MemRange[self.acc_dtype, self.group_threads]
            sk_share: cute.struct.MemRange[Int32, self.SK_SHARE_WORDS]
            tmem_dealloc_bar: Int64
            tmem_holding_buf: Int32

        layouts = (q_layout, qr_layout, k_layout, kr_layout, p_layout, v_layout)
        split_kv_kernel = self.attend_only_kernel(
            (tiled_mma_qk, tiled_mma_pv), (tma_atom_q_latent, tma_q, tma_atom_q_rope, tma_qr),
            kv_pool, (o, lse, acc_o, acc_lse), split_kv, cache_seqs,
            softmax_scale * LOG2_E, output_scale, layouts, cta_layout_vmnk, params,
            (attn_lens, lists, states), q_latent.iterator.toint(), helper_word,
            SplitKVKernelSharedStorage,
        )  # fmt: skip
        split_kv_kernel.launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.launch_cluster_mnk,
            smem=SplitKVKernelSharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.pdl,
        )
        if cutlass.const_expr(acc_o is not None and not self.stream_k and not self.split_combine):
            reduction_kernel = self.reduction_kernel(
                o_unpacked, lse_unpacked, acc_o, acc_lse, split_kv, cache_seqs, None, None, None
            )
            reduction_kernel.launch(
                grid=(o_unpacked.shape[0] * self.reducer_d_tiles, self.seq_len_q, batch),
                block=[self.group_threads, 1, 1],
                smem=self.reducer_max_splits * self.acc_dtype.width // 8,
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )

    @cute.kernel
    def attend_only_kernel(
        self, mmas: tuple, query_tma: tuple, mKV: cute.Tensor, outputs: tuple,
        split_kv: Int32, cache_seqs: cute.Tensor,
        softmax_scale_log2: Float32, output_scale: Float32,
        layouts: tuple, cta_layout_vmnk: cute.Layout, params: MLAStaticTileSchedulerParams,
        selection: tuple, q_base: Int64, helper_word: Int32, SharedStorage: cutlass.Constexpr,
    ) -> None:  # fmt: skip
        """Warp-specialized QK, PV, softmax and correction over a common tile schedule."""
        tiled_mma_qk, tiled_mma_pv = mmas
        tma_atom_q_latent, mQL, tma_atom_q_rope, mQR = query_tma
        mO, mLSE, mAccO, mAccLSE = outputs
        mAttnLens, mLists, mStates = selection
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        (tidx, _, _) = cute.arch.thread_idx()
        (bidx, _, _) = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        if warp_idx == self.mma_qk_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q_latent)
            cpasync.prefetch_descriptor(tma_atom_q_rope)
        storage = utils.SmemAllocator().allocate(SharedStorage)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.mma_pv_warp_id,
            is_two_cta=self.use_2cta_instrs,
            num_allocated_columns=cute.arch.get_max_tmem_alloc_cols("sm_100"),
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_bar,
        )
        kv_base = mKV.iterator.toint()

        # Both CTAs participate in each MMA. One warpgroup per CTA consumes
        # each score tile and produces its probabilities and correction factors.
        issuer = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.group_threads)
        pair = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.group_threads)

        def make_pipe(kind, bar, stages, producer, consumer, **kwargs):
            return kind.create(
                barrier_storage=bar.data_ptr(),
                num_stages=stages,
                producer_group=producer,
                consumer_group=consumer,
                defer_sync=True,
                cta_layout_vmnk=cta_layout_vmnk,
                **kwargs,
            )

        layout = cta_layout_vmnk
        load_q_pipeline = make_pipe(
            pipeline.PipelineTmaUmma,
            storage.load_q_bar,
            self.load_q_stage,
            issuer,
            issuer,
            tx_count=self.tma_copy_q_bytes,
        )
        load_k_pipeline = self._kv_pipeline(
            storage.load_k_bar.data_ptr(), layout, self.load_k_stage
        )
        load_v_pipeline = self._kv_pipeline(
            storage.load_v_bar.data_ptr(), layout, self.load_v_stage, is_v=True
        )
        kv_rope_pipeline = None
        if cutlass.const_expr(self.kv_rope_ring):
            kv_rope_pipeline = self._kv_pipeline(
                storage.kv_rope_bar.data_ptr(), layout, self.k_ring_stages
            )
        peer = (pipeline.PipelineOp.AsyncThread, issuer)
        barriers = pipeline.MbarrierArray
        load_k_peer = barriers(storage.load_k_peer_bar.data_ptr(), self.load_k_stage, peer)
        load_v_peer = barriers(storage.load_v_peer_bar.data_ptr(), self.load_v_stage, peer)
        mma_out, mma_in = pipeline.PipelineUmmaAsync, pipeline.PipelineAsyncUmma
        mma_s_pipeline = make_pipe(mma_out, storage.mma_s_bar, self.mma_s_stage, issuer, pair)
        mma_o_pipeline = make_pipe(mma_out, storage.mma_o_bar, self.mma_o_stage, issuer, pair)
        p_mma_pipeline = make_pipe(mma_in, storage.p_mma_bar, self.p_mma_stage, pair, issuer)
        p_cor_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.p_cor_bar.data_ptr(),
            num_stages=self.p_cor_stage,
            producer_group=group,
            consumer_group=group,
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=self.launch_cluster_mnk, is_relaxed=True)
        q_layout, qr_layout, k_layout, kr_layout, p_layout, v_layout = layouts
        sQ = storage.smem_q_latent.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sQ_rope = storage.smem_q_rope.get_tensor(qr_layout.outer, swizzle=qr_layout.inner)
        sKC = storage.smem_kc_latent.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sKC_rope = storage.smem_kc_rope.get_tensor(kr_layout.outer, swizzle=kr_layout.inner)
        sVC = storage.smem_vc.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sP = storage.smem_p.get_tensor(p_layout.outer, swizzle=p_layout.inner)
        softmax_exchange = storage.softmax_exchange.get_tensor(
            cute.make_layout(2 * self.group_threads)
        )
        epilogue_exchange = storage.epilogue_exchange.get_tensor(
            cute.make_layout(self.group_threads)
        )

        rows = SimpleNamespace(
            states_base=mStates.iterator.toint(), states=mStates,
            lists_base=mLists.iterator.toint(), lens=mAttnLens, sc_word=helper_word,
            sk_pre=storage.sk_share.get_tensor(cute.make_layout(self.SK_SHARE_WORDS)),
        )  # fmt: skip
        sKC_addr = Int32(storage.smem_kc_latent.data_ptr().toint())
        sKR_addr = Int32(storage.smem_kc_rope.data_ptr().toint())
        sVC_addr = Int32(storage.smem_vc.data_ptr().toint())
        query = SimpleNamespace(
            tiled_mma_qk=tiled_mma_qk, load_q_pipeline=load_q_pipeline,
            tma_atom_q_latent=tma_atom_q_latent, tma_atom_q_rope=tma_atom_q_rope,
            mQL=mQL, mQR=mQR, sQ=sQ, sQ_rope=sQ_rope,
        )  # fmt: skip
        rope_empty = None
        if cutlass.const_expr(self.kv_rope_ring):
            rope_empty = kv_rope_pipeline.sync_object_empty.get_barrier(0)
        kv = SimpleNamespace(
            kv_base=kv_base, q_base=q_base, cta=bidx % 2, rope_empty=rope_empty,
            sKC_addr=sKC_addr, sKR_addr=sKR_addr, sVC_addr=sVC_addr,
            lists_base=rows.lists_base, states_base=rows.states_base,
            load_k_pipeline=load_k_pipeline, load_v_pipeline=load_v_pipeline,
        )  # fmt: skip
        Producer = pipeline.PipelineUserType.Producer
        Consumer = pipeline.PipelineUserType.Consumer
        make_state = pipeline.make_pipeline_state
        pipeline_init_wait(cluster_shape_mn=self.launch_cluster_mnk)
        if warp_idx == self.mma_pv_warp_id:
            cute.arch.alloc_tmem(
                cute.arch.get_max_tmem_alloc_cols("sm_100"),
                storage.tmem_holding_buf,
                is_two_cta=self.use_2cta_instrs,
            )
        # The first selecting scan can publish causal lengths along with the lists.
        plan_from_lengths = self.stream_k and not self.sk_kept
        if cutlass.const_expr(plan_from_lengths):
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                if cutlass.const_expr(self.sk_share_regs):
                    zero = Int32(0)
                    (pre0, pre1, pre2, pre3, pre4) = (zero, zero, zero, zero, zero)
                    if rows.lens.shape[0] <= 32 * self.SK_TABLE_LANE_ROWS:
                        (pre0, pre1, pre2, pre3, pre4) = self._attn_range(
                            rows.lens, bidx // 2, clusters_k, self._row_table(rows.lens)
                        )
                    else:
                        (pre0, pre1, pre2, pre3, pre4) = self._attn_range(
                            rows.lens, bidx // 2, clusters_k
                        )
                    pre = (pre0, pre1, pre2, pre3, pre4)
                else:
                    pre = self._attn_range(rows.lens, bidx // 2, clusters_k)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
        # Helper launches have one work unit per active CTA and no shared plan.
        # The TMEM users synchronize separately at wait_for_alloc().
        if cutlass.const_expr(not self.sc_helpers):
            cute.arch.barrier()

        # A shared layer reuses the selection, but its Q and KV still depend on RoPE.
        first_start, first_count = Int32(0), Int32(0)
        first_entries = (Int32(0),) * 5
        if cutlass.const_expr(self.pdl and not self.shared_list_early):
            if cutlass.const_expr(self.attend_q_early):
                if warp_idx == self.mma_qk_warp_id:
                    first_tile = self._attn_scheduler(params, rows).get_current_work()
                    if first_tile.is_valid_tile:
                        state = make_state(Producer, self.load_q_stage)
                        self._issue_unit_q(first_tile.tile_idx, query, state)
            if cutlass.const_expr(not plan_from_lengths):
                cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.sc_pair or self.shared_list_early):
            if warp_idx == self.load_tma_k_warp_id:
                first_sched = self._attn_scheduler(params, rows)
                first_tile = first_sched.get_current_work()
                if first_tile.is_valid_tile:
                    row, split = first_tile.tile_idx[2:4]
                    total = self._row_total(kv, row)
                    # Read the common two-tile partition while the count is in flight.
                    # _key_entries clamps reads to the list and masks its unused tail.
                    if cutlass.const_expr(self.sc_pair):
                        entries = self._key_entries(kv, row, split * 2, total)
                    first_start, first_count = self._split_range(
                        self._tile_count(total), split, split_kv
                    )
                    if cutlass.const_expr(self.sc_pair):
                        if first_count > 0 and first_start != split * 2:
                            entries = self._key_entries(kv, row, first_start, total)
                        first_entries = (total, *entries)
                    elif first_count > 0:
                        first_entries = (total, *self._key_entries(kv, row, first_start, total))
        if cutlass.const_expr(self.shared_list_early):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.sc_helpers):
            # All active splits fit in one wave, so a warp handles at most one
            # row. Reuse its count for the split bounds, masking and epilogue.
            work = self._attn_scheduler(params, rows).get_current_work()
            helper_total = first_entries[0]
            read_count = work.is_valid_tile
            if cutlass.const_expr(self.sc_pair or self.shared_list_early):
                read_count = read_count & (warp_idx != self.load_tma_k_warp_id)
            if read_count:
                helper_total = self._row_total(rows, work.tile_idx[2])
            rows = SimpleNamespace(**vars(rows), total=cute.arch.make_warp_uniform(helper_total))
            # Clear the other epoch's pair of counters for the next shared layer.
            if bidx == cute.arch.grid_dim()[0] - 1 and warp_idx == 0:
                other = self.SC_HELPER_WORD + self.SC_HELPER_ALT_WORD - rows.sc_word
                for r in cutlass.range(cute.arch.lane_idx(), mStates.shape[0], 32):
                    zero = Int32(0)
                    st_global_i32(self._state_addr(rows.states_base, r) + other * 4, zero)
                    st_global_i32(self._state_addr(rows.states_base, r) + (other + 1) * 4, zero)
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.stream_k and self.sk_kept):
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                table = self._kept_table(rows)
                pre = self._attn_range(rows.lens, bidx // 2, clusters_k, table)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
            cute.arch.barrier()

        if cutlass.const_expr(self.cache_counts):
            # A whole-row cluster advances by one grid width. Each warp can fetch
            # its counts in one instruction, one lane per successive row.
            r = bidx // 2 + cute.arch.lane_idx() * self.max_active_clusters
            counts = Int32(0)
            if r < rows.lens.shape[0]:
                counts = self._row_total(rows, r)
            rows = SimpleNamespace(**vars(rows), counts=counts)

        # All roles walk the same tiles, each advancing its own pipeline state.
        if warp_idx == self.load_tma_k_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            k_write = self._k_ring_state(Producer)
            if cutlass.const_expr(self.q_by_k_loader):
                q_write = make_state(Producer, self.load_q_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            # Split-combine fits in one wave, so there is no next Q to prefetch.
            if cutlass.const_expr(not self.split_combine):
                ahead = self._attn_scheduler(params, rows)
                ahead.advance_to_next_work()
            prefetched = Int32(self.sc_pair or self.shared_list_early)
            while tile.is_valid_tile:
                next_row = Int32(-1)
                if cutlass.const_expr(not self.split_combine):
                    nxt = ahead.get_current_work()
                    if nxt.is_valid_tile:
                        next_row = nxt.tile_idx[2]
                start, count = first_start, first_count
                if prefetched == 0:
                    start, count = self._tile_range(
                        rows, tile.tile_idx, sched, split_kv, cache_seqs
                    )
                if count > 0:
                    if cutlass.const_expr(self.q_by_k_loader):
                        self._issue_unit_q(tile.tile_idx, query, q_write)
                        q_write.advance()
                    row = tile.tile_idx[2]
                    entries = first_entries
                    if prefetched == 0:
                        total = self._unit_total(rows, row)
                        entries = (total, *self._key_entries(kv, row, start, total))
                    k_write = self._load_keys(kv, row, start, count, entries, k_write, next_row)
                prefetched = Int32(0)
                sched.advance_to_next_work()
                if cutlass.const_expr(not self.split_combine):
                    ahead.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.q_by_k_loader):
                load_q_pipeline.producer_tail(q_write)
            load_k_pipeline.producer_tail(k_write)

        if warp_idx == self.load_tma_v_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            v_write = make_state(Producer, self.load_v_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            if cutlass.const_expr(self.kv_inplace):
                v_write = self.gather_peer_v(kv, rows, split_kv, cache_seqs, sched, tile, v_write)
            else:
                k_full = make_state(Consumer, self.load_k_stage)
                v_full = make_state(Consumer, self.load_v_stage)
                while tile.is_valid_tile:
                    _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                    if count > 0:
                        common = SimpleNamespace(
                            blk_coord=tile.tile_idx,
                            load_k_pipeline=load_k_pipeline,
                            load_v_pipeline=load_v_pipeline,
                        )
                        v_write, k_full, v_full = self.load_tma_v(
                            common, kv, count, v_write, k_full, v_full
                        )
                    sched.advance_to_next_work()
                    tile = sched.get_current_work()
            load_v_pipeline.producer_tail(v_write)

        # The leader issues both MMAs. Its peer forwards stage completion.
        if warp_idx == self.mma_qk_warp_id:
            cute.arch.setmaxregister_decrease(self.qk_warp_reg_num)
            tmem.wait_for_alloc()
            common = SimpleNamespace(
                load_q_pipeline=load_q_pipeline, load_k_pipeline=load_k_pipeline,
                load_v_pipeline=load_v_pipeline, kv_rope_pipeline=kv_rope_pipeline,
                load_k_peer=load_k_peer, tmem_ptr=tmem.retrieve_ptr(self.acc_dtype),
                is_leader_cta=is_leader_cta,
            )  # fmt: skip
            q_write = make_state(Producer, self.load_q_stage)
            q_read = make_state(Consumer, self.load_q_stage)
            k_read = self._k_ring_state(Consumer)
            s_write = make_state(Producer, self.mma_s_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            q_done = Int32(0)
            if cutlass.const_expr(self.attend_q_early):
                if tile.is_valid_tile:
                    q_done = Int32(1)
                    q_write.advance()
            while tile.is_valid_tile:
                if cutlass.const_expr(self.q_first):
                    if q_done == 0:
                        self._issue_unit_q(tile.tile_idx, query, q_write)
                        q_write.advance()
                _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                if count > 0:
                    qk = SimpleNamespace(
                        mma_s_pipeline=mma_s_pipeline, sVC_addr=sVC_addr,
                        sQ=sQ, sQ_rope=sQ_rope, sKC=sKC, sKC_rope=sKC_rope,
                    )  # fmt: skip
                    if cutlass.const_expr(not self.q_by_k_loader and not self.q_first):
                        if q_done == 0:
                            self._issue_unit_q(tile.tile_idx, query, q_write)
                            q_write.advance()
                    tiled_mma_qk, q_read, k_read, s_write = self.mma(
                        common, qk, count, tiled_mma_qk, q_read, k_read, s_write
                    )
                elif cutlass.const_expr(self.q_first or self.attend_q_early):
                    # Even an empty split must retire an already issued Q load.
                    if is_leader_cta and (q_done != 0 or self.q_first):
                        load_q_pipeline.consumer_wait(q_read)
                        load_q_pipeline.consumer_release(q_read)
                        q_read.advance()
                q_done = Int32(0)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            mma_s_pipeline.producer_tail(s_write)
            if cutlass.const_expr(not self.q_by_k_loader):
                load_q_pipeline.producer_tail(q_write)

        if warp_idx == self.mma_pv_warp_id:
            cute.arch.setmaxregister_decrease(self.other_reg_num)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            common = SimpleNamespace(
                load_v_pipeline=load_v_pipeline, load_k_pipeline=load_k_pipeline,
                load_v_peer=load_v_peer, tmem_ptr=tmem_ptr,
                is_leader_cta=is_leader_cta, L=self.latent_dim,
            )  # fmt: skip
            v_read = make_state(Consumer, self.load_v_stage)
            p_read = make_state(Consumer, self.p_mma_stage)
            o_write = make_state(Producer, self.mma_o_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            while tile.is_valid_tile:
                _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv, cache_seqs)
                if count > 0:
                    pv = SimpleNamespace(
                        p_mma_pipeline=p_mma_pipeline, mma_o_pipeline=mma_o_pipeline,
                        sP=sP, sVC=sVC, sKC_addr=sKC_addr, sVC_addr=sVC_addr,
                    )  # fmt: skip
                    tiled_mma_pv, v_read, p_read, o_write = self.mma_pv_warp_body(
                        common, pv, count, tiled_mma_pv, v_read, p_read, o_write
                    )
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            mma_o_pipeline.producer_tail(o_write)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # The softmax groups alternate tiles. The second starts one stage later.
        second = warp_idx >= self.second_compute_warp_ids[0]
        if warp_idx <= self.compute_warp_ids[-1] or second:
            self._take_regs(self.softmax_reg_num)
            s_read = make_state(Consumer, self.mma_s_stage)
            p_write = make_state(Producer, self.p_mma_stage)
            cor_write = make_state(Producer, self.p_cor_stage)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            if second:
                s_read.advance()
                p_write.advance()
                cor_write.advance()
            softmax = SimpleNamespace(
                tiled_mma_qk=tiled_mma_qk,
                sP=sP,
                mma_s_pipeline=mma_s_pipeline,
                p_mma_pipeline=p_mma_pipeline,
                softmax_scale_log2=softmax_scale_log2,
            )
            while self._softmax_unit(tile, warp_idx):
                coord = tile.tile_idx
                start, count = self._tile_range(rows, coord, sched, split_kv, cache_seqs)
                if count > 0:
                    total = self._unit_total(rows, coord[2])
                    keys = self._tile_count(total) * self.mma_qk_tiler[1]
                    if cutlass.const_expr(self.stream_k):
                        keys = (start + count) * self.mma_qk_tiler[1]
                    common = SimpleNamespace(
                        blk_coord=coord, smem_exchange=softmax_exchange,
                        mAccO=None if cutlass.const_expr(self.stream_k) else mAccO,
                        K=keys, kv_bounds=None, q_len=Int32(1), total=total,
                        tmem_ptr=tmem_ptr, tidx=tidx, p_cor_pipeline=p_cor_pipeline,
                        list_base=self._list_addr(rows.lists_base, coord[2] * self.attn_mult),
                    )  # fmt: skip
                    args = (common, softmax, start, count, s_read, p_write, cor_write)
                    if cutlass.const_expr(self.one_softmax):
                        s_read, p_write, cor_write = self._compute_one(*args)
                    else:
                        s_read, p_write, cor_write = self.compute(*args, second)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                local = warp_idx + len(self.correction_warp_ids)
                if second:
                    local = warp_idx - self.second_compute_warp_ids[0] + 2 * self.num_compute_warps
                self._sc_helpers_role(params, rows, mAccO, mAccLSE, mO, split_kv, local)

        # Correction warps rescale O and write complete rows or split partials.
        if warp_idx >= self.correction_warp_ids[0] and warp_idx <= self.correction_warp_ids[-1]:
            self._take_regs(self.correction_reg_num)
            cor_read = make_state(Consumer, self.p_cor_stage)
            o_read = make_state(Consumer, self.mma_o_stage)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            share = rows.sk_pre if cutlass.const_expr(self.stream_k) else None
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            epilogue = SimpleNamespace(
                output_scale=output_scale,
                softmax_scale_log2=softmax_scale_log2,
                mAccLSE=mAccLSE,
                mLSE=mLSE,
            )
            while tile.is_valid_tile:
                coord = tile.tile_idx
                _, count = self._tile_range(rows, coord, sched, split_kv, cache_seqs)
                if count > 0:
                    if cutlass.const_expr(self.stream_k):
                        self._sk_arrive(rows.states_base, sched, share, tidx)
                    common = SimpleNamespace(
                        blk_coord=coord, split_kv=split_kv, sched=sched, sk_share=share,
                        states_base=rows.states_base, sc_word=rows.sc_word,
                        smem_exchange=epilogue_exchange, mAccO=mAccO, mO=mO,
                        K=self._tile_count(self._unit_total(rows, coord[2])) * self.mma_qk_tiler[1],
                        kv_bounds=None, q_begin=Int32(0), L=self.latent_dim,
                        H=self.get_valid_q_rows(coord[1]), tmem_ptr=tmem_ptr, tidx=tidx,
                        tiled_mma_pv=tiled_mma_pv, p_cor_pipeline=p_cor_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        ring=sKC_addr, vring=storage.smem_vc.data_ptr(),
                    )  # fmt: skip
                    cor_read, o_read = self.correction(common, epilogue, count, cor_read, o_read)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                local = warp_idx - self.correction_warp_ids[0]
                self._sc_helpers_role(params, rows, mAccO, mAccLSE, mO, split_kv, local)


def _split_count(
    ta: int, ha: int, n_tiles: int, max_clusters: int, pair_rows: bool, combine_heads: bool
) -> int:
    """Fill a wave while keeping tiny batches eligible for deferred combine."""
    if combine_heads and ta * VarlenSparseMlaDecodeFP8.SC_MAX_SPLITS <= max_clusters:
        splits = min(max_clusters // ta, VarlenSparseMlaDecodeFP8.SC_MAX_SPLITS, n_tiles // 2)
    else:
        min_tiles = 3 if not pair_rows and 128 < ta * ha <= 256 else 4
        splits = min(max_clusters // ta, 32, n_tiles // min_tiles)
    if pair_rows:
        default = PAIR_MAX_SPLITS if ta >= 2 else 0
        pair_max = int(os.environ.get("TRTLLM_FLOODGATE_PAIR_MAX_SPLITS", default))
        if pair_max > 0:
            splits = min(splits, pair_max)
    per_split = math.ceil(n_tiles / max(1, splits))
    return math.ceil(n_tiles / per_split)


def _enabled(value: bool | None, name: str, default: bool = True) -> bool:
    if value is not None:
        return value
    return os.environ.get("TRTLLM_FLOODGATE_" + name, "1" if default else "0") == "1"


class VarlenSparseMlaDecodeRunner:
    """Cache and launch the attention kernel for each static decode configuration."""

    kernel_cache: dict[tuple, Callable] = {}
    switches: dict[str, object] = {}
    _max_clusters: int | None = None
    _consts: dict[object, torch.Tensor] = {}
    deferred_split: SimpleNamespace | None = None

    @classmethod
    def cta_pairs(cls) -> int:
        """Return the maximum number of resident two-CTA clusters."""
        if cls._max_clusters is None:
            cls._max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        return cls._max_clusters

    @staticmethod
    def scratch(t: int, k_cap: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate INT32 indices [T, k_cap] and row states [T, STATE_WORDS]."""
        return (
            torch.empty(t, k_cap, dtype=torch.int32, device=device),
            torch.empty(t, STATE_WORDS, dtype=torch.int32, device=device),
        )

    @classmethod
    def _row_buffer(cls, name: str, t: int, tail: tuple, dtype, device) -> torch.Tensor:
        """Bucket scratch by power of two so warmed graph captures allocate nothing."""
        rows = 1 << (t - 1).bit_length()
        key = (name, rows, tail, dtype, device)
        if key not in cls._consts:
            cls._consts[key] = torch.zeros((rows,) + tail, dtype=dtype, device=device)
        return cls._consts[key][:t]

    @classmethod
    def run(
        cls, q: torch.Tensor, kv_pool: torch.Tensor, mla_block_table: torch.Tensor,
        idx_q: torch.Tensor, idx_w: torch.Tensor, gates: torch.Tensor | None,
        idx_kv: torch.Tensor, idx_block_table: torch.Tensor, ctx_lens: torch.Tensor,
        out: torch.Tensor, softmax_scale: float, k_cap: int, output_scale: float = 1.0,
        lists: torch.Tensor | None = None, states: torch.Tensor | None = None, *,
        sample_stride: int = 0, topk: int = 2048, split_kv: int | None = None,
        workspace: torch.Tensor | None = None, max_clusters: int | None = None,
        reg_nums: tuple | None = None, stream_k: bool | None = None,
        rows_per_request: int = 1, scan_rows: int = 0, attend_only: bool = False,
        rescale_threshold: float = 4.0, p_exp_offset: float = 4.0,
        pair_rows: bool | None = None, kv_inplace: bool | None = None,
        kv_stages: int | None = None, umma_ptx: bool | None = None, pdl: bool = False,
        split_combine: bool | None = None, split_combine_tmem: bool | None = None,
        sk_share_regs: bool | None = None, sk_kept: bool | None = None,
        pair_mask_fold: bool | None = None, split_combine_lean: bool | None = None,
        q_first: bool | None = None, split_combine_helpers: bool | None = None,
        split_combine_defer: bool = False, split_combine_compact: bool | None = None,
        sc_helper_group: int | None = None, split_combine_64: bool | None = None,
        attend_epoch: int = 0, attend_helpers: bool | None = None, attend_q_early: bool = False,
        plan_keys: int | None = None, one_softmax: bool | None = None,
        rope_carry: bool | None = None, k_v_first: bool | None = None, **_legacy,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Attend to the selected KV pool rows and return the input lists and states.

        FP8 q [T, H, 576] and kv_pool [pool_rows, 576] produce BF16 or FP16
        out [T, H, 512]. INT32 lists [T, k_cap] hold global pool indices and
        states [T, 288] hold their counts in column zero. ctx_lens [T] gives
        the causal lengths for planning. The indexer arguments are accepted
        for compatibility and stay on the host side of the launch.

        When deferred_split is set, the caller combines its BF16 partials
        and FP32 log-sum-exp values in the V projection instead of reading out.
        """
        assert attend_only, "Expected precomputed lists for attend_only"
        t, h, d = q.shape
        max_clusters = max_clusters or cls.cta_pairs()
        assert d == kv_pool.shape[1] == _LATENT + _ROPE
        assert h <= 128 and h % 16 == 0, "up to 128 heads (an MMA tile's rows), a multiple of 16"
        assert t % rows_per_request == 0
        assert mla_block_table.shape[0] * rows_per_request >= t
        assert idx_block_table.shape[0] * rows_per_request >= t
        assert lists is not None and lists.shape == (t, k_cap)
        assert states is not None and states.shape == (t, STATE_WORDS)
        group_rows = max(scan_rows, 1)
        if sample_stride and not scan_rows:
            group_rows = 2 if rows_per_request % 2 == 0 else rows_per_request
        assert rows_per_request % group_rows == 0
        can_pair = group_rows in (2, 4) and h == 64
        if pair_rows is None:
            # Direct callers must interpret the same list layout as the scan runner.
            mode = os.environ.get("TRTLLM_FLOODGATE_PAIR_ROWS", "auto")
            pair_rows = can_pair and (mode == "1" or (mode == "auto" and t >= 16))
        assert not pair_rows or can_pair
        ta, ha = (t // 2, 2 * h) if pair_rows else (t, h)
        real_topk, topk = topk, plan_keys or topk
        n_tiles = (plan_keys or k_cap) // 128 * (2 if pair_rows else 1)

        if split_kv is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_SPLIT_KV", "auto")
            if mode != "auto":
                split_kv = int(mode)
                if not 1 <= split_kv <= 32:
                    raise ValueError("TRTLLM_FLOODGATE_SPLIT_KV must be auto or between 1 and 32")

        # Stream-K balances incomplete waves when the cuts add no extra work units.
        kernel_cls = VarlenSparseMlaDecodeFP8
        fits = ta <= 32 * kernel_cls.SK_TABLE_LANE_ROWS
        mode = os.environ.get("TRTLLM_FLOODGATE_SK_KEPT", "auto")
        if sk_kept is None and mode not in ("0", "1", "auto"):
            raise ValueError(f"TRTLLM_FLOODGATE_SK_KEPT must be auto, 0 or 1, got {mode}")
        auto = sk_kept is None and mode == "auto" and split_kv is None
        auto_pair = auto and pair_rows and not sample_stride and fits
        sk_kept = mode == "1" if sk_kept is None else sk_kept
        if auto_pair and k_cap > topk and ta >= 2 * max_clusters:
            sk_kept = True
            if stream_k is None:
                stream_k = True
        if stream_k is None:
            ask = os.environ.get("TRTLLM_FLOODGATE_ATTEND_SK", "auto")
            stream_k = ask != "0" and split_kv is None and ta > max_clusters
            if stream_k and ask not in ("1", "kept"):
                waves = ta / max_clusters
                stream_k = math.ceil(waves) - waves >= 0.5
                if stream_k and not pair_rows:
                    plan = kernel_cls.sk_plan_max(real_topk if fits else topk, False, n_tiles)
                    units = kernel_cls.sk_max_units(ta, max_clusters, plan)
                    stream_k = (rows_per_request == 1 or waves <= 8) and units <= math.ceil(waves)
                sk_kept = sk_kept or mode == "auto"
            sk_kept = sk_kept or ask == "kept"
        if auto_pair and k_cap <= topk and ta >= 3 * max_clusters:
            sk_kept = True
        sk_kept = sk_kept and stream_k and fits

        split_combine_64 = _enabled(split_combine_64, "SC_64")
        combine_heads = ha > 64 or (bool(split_combine_64) and ha == 64)
        auto_splits = split_kv is None
        if stream_k:
            split_kv = 1
        elif split_kv is None:
            # Estimate live tiles at 9/8 of top-k. The row count still bounds every gather.
            split_tiles = n_tiles
            if plan_keys is None and not pair_rows and combine_heads:
                split_tiles = min(n_tiles, (9 * real_topk + 1023) // 1024)
            split_kv = _split_count(ta, ha, split_tiles, max_clusters, pair_rows, combine_heads)
        assert p_exp_offset >= 0 and p_exp_offset + rescale_threshold <= math.log2(448), (
            "P up to 2 ** (p_exp_offset + rescale_threshold) must fit FP8"
        )
        fits_wave = ta * split_kv <= max_clusters
        # Preserve the 48-head split boundaries. With two splits, each keeps
        # one output tile in TMEM. Eight splits use parallel FP32 loads.
        narrow = ha == 48 and rows_per_request == 1 and not split_combine_defer
        merge_48 = narrow and split_kv == 2
        can_combine = (
            (combine_heads or merge_48) and fits_wave and 1 < split_kv <= kernel_cls.SC_MAX_SPLITS
        )
        split_combine = can_combine and (split_combine is None or bool(split_combine))
        tmem = split_combine and split_kv == 2 and _enabled(split_combine_tmem, "SC_TMEM")
        lean = split_combine and _enabled(split_combine_lean, "SC_LEAN")
        defer = split_combine_defer and lean and not tmem
        compact = tmem and _enabled(split_combine_compact, "SC_COMPACT")

        # Fewer partials leave more idle CTAs to merge them. Preserve explicit split
        # counts and the original schedule whenever helpers cannot run.
        helper_splits = min(split_kv, SC_TINY_SPLITS) if auto_splits and ta <= 4 else split_kv
        idle_ctas = 2 * (max_clusters - ta * helper_splits)
        helper_tasks = ta * (2 if ha > 64 else 1) * (_LATENT // 16) * 2
        enough_idle = helper_tasks <= SC_HELPERS_MAX_TASKS_PER_CTA * idle_ctas
        helpers = (
            lean
            and not (defer or tmem)
            and idle_ctas >= SC_HELPERS_MIN_IDLE
            and _enabled(attend_helpers, "ATTEND_HELPERS")
            and _enabled(split_combine_helpers, "SC_HELPERS", enough_idle)
        )
        if helpers:
            split_kv = helper_splits
        if reg_nums is None:
            # Correction warps need extra registers when they also merge the partials.
            correction_regs = 152
            if split_combine and not (helpers or defer):
                correction_regs = 160 if tmem else 168
            reg_nums = (144, correction_regs, 48)
        inplace_default = n_tiles > 2 * split_kv
        kv_inplace = _enabled(kv_inplace, "KV_INPLACE", inplace_default)
        if umma_ptx is None:
            umma_ptx = kv_inplace or not (
                h == 128 and (rows_per_request == 1 and 2 <= split_kv <= 3 or ta >= 512)
            )
        kv_inplace = kv_inplace and bool(umma_ptx)
        if kv_stages is None:
            mode = os.environ.get("TRTLLM_FLOODGATE_KV_STAGES", "auto")
            kv_stages = (5 if split_kv == 1 else 4) if mode == "auto" else int(mode)

        # Epoch parity is dynamic so subsequent shared layers reuse the compiled kernel.
        words = (kernel_cls.SC_HELPER_WORD, kernel_cls.SC_HELPER_ALT_WORD)
        helper_word = words[attend_epoch % 2]
        if sc_helper_group is None:
            default = min(split_kv, kernel_cls.SC_MAX_SPLITS)
            sc_helper_group = int(os.environ.get("TRTLLM_FLOODGATE_SC_HELPER_GROUP") or default)
        sc_helper_group = min(max(sc_helper_group, 1), kernel_cls.SC_MAX_SPLITS)

        q_by_k_loader = group_rows == 4 and not (pair_rows or stream_k) and ta <= 2 * max_clusters
        q_first = split_kv == 1 and not (stream_k or q_by_k_loader) and _enabled(q_first, "Q_FIRST")
        shared_list_early = pdl and attend_epoch > 0 and not stream_k
        sc_single, sc_vec, sc_pair = False, 4, False
        if helpers:
            tiny_group = sc_helper_group == SC_TINY_SPLITS
            sc_single = split_kv <= sc_helper_group and _enabled(None, "W3_SC_SINGLE", tiny_group)
            # Pair lanes for at most one 128-head tile across all rows. The doubled
            # task count must still fit the idle warps without a second iteration.
            # Explicit vector widths keep the original one-lane mapping for A/B runs.
            vec_override = os.environ.get("TRTLLM_FLOODGATE_W3_SC_VEC")
            sc_pair = (
                sc_single
                and tiny_group
                and split_kv == SC_TINY_SPLITS
                and rows_per_request == 1
                and ta * ha <= 128
                and 2 * helper_tasks <= SC_HELPERS_MAX_TASKS_PER_CTA * idle_ctas
                and vec_override is None
                and _enabled(None, "W4_SC_PAIR")
            )
            use_v8 = sc_single and tiny_group and not (shared_list_early or sc_pair)
            vec_default = 8 if use_v8 else 4
            sc_vec = vec_default if vec_override is None else int(vec_override)
            if sc_vec not in (4, 8):
                raise ValueError("TRTLLM_FLOODGATE_W3_SC_VEC must be 4 or 8")
        attend_q_early = (
            bool(attend_q_early) and pdl and attend_epoch == 0 and not sk_kept and not q_by_k_loader
        )
        rope_ring = kv_inplace and kv_stages == 5
        pair_mask_fold = pair_rows and _enabled(pair_mask_fold, "PAIR_MASK_FOLD")
        config = dict(
            max_active_clusters=max_clusters, k_cap=k_cap, num_heads=ha, topk=topk,
            reg_nums=reg_nums, rescale_threshold=rescale_threshold, p_exp_offset=p_exp_offset,
            pair_rows=pair_rows, pair_mask_fold=pair_mask_fold,
            stream_k=stream_k, sk_kept=sk_kept,
            sk_share_regs=stream_k and _enabled(sk_share_regs, "SK_SHARE_REGS"),
            kv_inplace=kv_inplace, kv_stages=kv_stages, umma_ptx=umma_ptx,
            rope_carry=rope_ring and _enabled(rope_carry, "ROPE_CARRY", False),
            k_v_first=rope_ring and _enabled(k_v_first, "K_V_FIRST", False),
            one_softmax=_enabled(one_softmax, "ONE_SOFTMAX", False),
            q_by_k_loader=q_by_k_loader, q_first=q_first, pdl=pdl, attend_q_early=attend_q_early,
            shared_list_early=shared_list_early, split_combine=split_combine,
            split_combine_tmem=tmem,
            sc_lean=lean, sc_defer=defer, sc_compact=compact,
            sc_helpers=helpers, sc_helper_group=sc_helper_group,
            sc_single=sc_single, sc_vec=sc_vec, sc_pair=sc_pair,
            prefetch_splits=8 if narrow and auto_splits and split_kv == 8 else 0,
            table_rows=8 if sk_kept and ta <= 256 else kernel_cls.SK_TABLE_LANE_ROWS,
            cache_counts=(
                not stream_k and split_kv == 1 and max_clusters < ta <= 32 * max_clusters
            ),
        )  # fmt: skip
        cls.switches = config

        ws = None
        if stream_k:
            ws_key = ("stream_k", q.device, max_clusters)
            if ws_key not in cls._consts:
                cls._consts[ws_key] = torch.zeros(
                    2 * max_clusters * 128 * (_LATENT + 1) * 4, dtype=torch.uint8, device=q.device
                )
            ws = cls._consts[ws_key]
        elif split_kv > 1:
            need = kernel_cls.get_workspace_size(ha, 1, _LATENT, ta, split_kv, Float32)
            # Both partial stores and v8 helper loads address 32-byte chunks
            # relative to the workspace base, including every split stride.
            if (
                workspace is None
                or workspace.numel() < need
                or (helpers and workspace.data_ptr() % 32)
            ):
                size = kernel_cls.get_workspace_size(
                    ha, 1, _LATENT, 1, max(max_clusters, 2), Float32
                )
                ws_key = ("split_kv", max(need, size), q.device)
                if ws_key not in cls._consts:
                    cls._consts[ws_key] = torch.empty(
                        max(need, size), dtype=torch.uint8, device=q.device
                    )
                workspace = cls._consts[ws_key]
            assert workspace.numel() >= need
            ws = workspace[:need]
        cls.deferred_split = None
        if defer:
            cls.deferred_split = SimpleNamespace(
                workspace=ws,
                split_kv=split_kv,
                rows=t,
                heads=h,
                slot_heads=64 if pair_rows else 128,
                lse_off=ta * max(ha, 128) * split_kv * _LATENT * 4,
            )
        q4 = q.view(ta, 1, ha, d)
        q_latent = q4[..., :_LATENT].permute(2, 3, 1, 0)
        q_rope = q4[..., _LATENT:].permute(2, 3, 1, 0)
        o4 = out.view(ta, 1, ha, _LATENT).permute(2, 3, 1, 0)
        lse = cls._row_buffer("lse", ta, (1, ha), torch.float32, q.device).permute(2, 1, 0)
        cache_seqs = cls._row_buffer("cache_seqs", ta, (), torch.int32, q.device)
        attn_lens = ctx_lens[1::2] if pair_rows else ctx_lens
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        key = (tuple(config.items()), split_kv > 1, out.dtype)
        if key not in cls.kernel_cache:
            kernel = kernel_cls(**config)

            def dyn(x: torch.Tensor, lead: int | None = None, *, align: int = 16) -> cute.Tensor:
                tensor = cute.runtime.from_dlpack(x, assumed_align=align)
                return tensor.mark_layout_dynamic(leading_dim=lead)

            output = dyn(o4, 1).mark_compact_shape_dynamic(
                mode=1, stride_order=(3, 2, 0, 1), divisibility=8
            )
            args = (
                dyn(q_latent, 1), dyn(q_rope, 1), dyn(kv_pool, 1), output, dyn(lse, 0),
                dyn(ws, align=32) if ws is not None else None, split_kv, dyn(cache_seqs, 0),
                dyn(attn_lens, align=4), dyn(lists, 1), dyn(states, 1),
                Float32(softmax_scale), Float32(output_scale), Int32(helper_word), stream,
            )  # fmt: skip
            cls.kernel_cache[key] = cute.compile(kernel, *args, options="--opt-level 2")
        cls.kernel_cache[key](
            q_latent, q_rope, kv_pool, o4, lse, ws, split_kv, cache_seqs,
            attn_lens, lists, states, softmax_scale, output_scale, helper_word, stream,
        )  # fmt: skip
        return lists, states
