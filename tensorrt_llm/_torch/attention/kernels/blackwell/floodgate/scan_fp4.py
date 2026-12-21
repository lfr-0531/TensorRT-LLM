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
"""Blackwell Floodgate selection for block-scaled E2M1 index queries and keys.

Two CTAs scan 256 keys per step. Each CTA stages 128 keys and half the
query heads. K scales are local to each CTA, while both CTAs stage all
query scales. Two warps turn row-major scales into 128-row UTCCP chunks
while TMA fetches the E2M1 data. A single warp issues UTCCP and both
K=64 MMAs. Scoring warps consume FP32 accumulators, reduce across heads
and publish finite FP16 scores to the common Floodgate gate and list passes.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Literal, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float4E2M1FN, Float16, Float32, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..paged_mqa_logits.fp4_paged_mqa_logits import utccp_required_smem_warp_transpose
from ..sparse_mla.cp_async import bulk_prefetch_l2
from . import scan_fp8 as fp8
from .ptx_math import pack_f16x2
from .scan_plan import PLAN_BLOCK_IDS, PLAN_BLOCKS, PLAN_LIVE_KEYS
from .tma_scan_step import tma_scan_step

__all__ = ["FloodgateScanFP4Runner"]

# One high bit per E8M0 byte, expressed as a signed Int32.
_SCALE_HIGH_BITS = 0x80808080 - (1 << 32)


@dataclass(frozen=True)
class _ScanFP4Config(fp8._ScanConfig):
    sf_format: Literal["mxfp4", "nvfp4"]
    parallel_gates: bool
    four_gates: bool


@dsl_user_op
def _round_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """Round both scores to FP16, saturating overflow and preserving NaNs."""
    return fp8._i32("cvt.rn.satfinite.f16x2.f32 $0, $2, $1;", [lo, hi], "f,f", loc, ip)


@dsl_user_op
def _pad_vector(addr: Int64, *, loc=None, ip=None) -> None:
    fp8._ptx("st.global.v4.b32 [$0], {-1,-1,-1,-1};", [addr], "l", loc, ip)


@dsl_user_op
def _mask_pair(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return fp8._i32("set.ge.u32.f16x2 $0, $1, $2;", [a, b], "r,r", loc, ip)


class _V2ScanFP4(fp8._V2Scan):
    """Specialize the two-CTA scan's operand pipelines and score reduction."""

    def __init__(self, config: _ScanFP4Config) -> None:
        super().__init__(config)
        self.sf_dtype = (
            cutlass.Float8E8M0FNU if config.sf_format == "mxfp4" else cutlass.Float8E4M3FN
        )
        self.sf_vec_size = 32 if config.sf_format == "mxfp4" else 16
        self.sf_bytes = self.index_dim // self.sf_vec_size
        self.sf_words = self.sf_bytes // 4
        self.scan_tile_bytes = self.scan_tile * self.index_dim // 2
        self.scan_q_bytes = self.scan_n // 2 * self.index_dim // 2
        self.scan_w_bytes = self.scan_n * (4 if config.weight_dtype == torch.float32 else 2)
        self.scan_scale_bytes = self.scan_tile * self.sf_bytes
        self.scan_sc_stages = config.scan_ring_stages
        # At N=256 one FP32 accumulator occupies half of TMEM. Split
        # the MMA into two N=128 instructions to keep three stages in flight.
        self.parts = 2 if self.scan_n == 256 else 1
        # The separate local loop keeps global score addressing out of each
        # slice. Building the plan or converting weights needs extra registers.
        self.split_local = (
            config.batch_q4
            and (
                (self.parts == 2 and not config.pair_rows)
                or (self.parts == 1 and config.pair_rows and config.scan_groups == 3)
            )
            and config.scan_plan_given
            and config.weight_dtype == torch.float32
        )
        self.mma_cols = self.scan_n // self.parts
        self.mma_shape = (2 * self.scan_tile, self.mma_cols, self.index_dim)
        self.padded_n = (self.scan_n + 127) // 128 * 128
        self._setup_list_storage()
        # The packed-add path doubles positive dots on a subset of heads.
        # The weight loader and both score paths must select the same heads.
        self.scale_weights = self.split_local and self.parts == 2
        self.scaled_heads_per_eight = 6
        self.guard_keys = self.scale_weights and config.sf_format == "mxfp4"
        if self.scale_weights:
            self.item_words = 6
        self.parallel_gates = config.parallel_gates and config.warp_gate
        self.four_gates = self.split_local and self.parallel_gates and config.four_gates
        self.sparse_local = (
            self.split_local
            and config.locality_gates
            and config.wide_list
            and config.scan_groups == 3
        )
        # A chunk spans a whole number of turns for either two or three groups.
        self.sample_chunk_steps = 48 if self.sparse_local else 36
        # These schedules issue a gate item even on CTAs that own no gate.
        self.fence_before_gate = self.split_local and (config.locality_gates or self.parallel_gates)
        self.early_short_fence = self.private_short and (not config.list_window or config.wide_list)
        # Wide, streaming single-query scans can move list padding to the Q
        # scale warp when each CTA has at most one gate to select.
        self.loader_pad = config.batch_q4 or (
            self.streaming_q1
            and config.local_scores
            and config.wide_list
            and config.index_heads == 64
            and config.scan_groups == 3
            and not self.parallel_gates
        )
        self.single_query = config.single_scan and config.scan_qn == 1
        self.short_stream = self.early_short_fence and self.streaming_q1 and not config.list_window
        if self.single_query:
            self.scan_item_slots = 1

    @cute.jit
    def __call__(
        self,
        idx_kv: cute.Tensor,
        idx_q: cute.Tensor,
        idx_w: cute.Tensor,
        idx_bt: cute.Tensor,
        mla_bt: cute.Tensor,
        ctx_lens: cute.Tensor,
        request_lens: Optional[cute.Tensor],
        plan: Optional[cute.Tensor],
        lists: cute.Tensor,
        states: cute.Tensor,
        clear_states: Optional[cute.Tensor],
        scores: cute.Tensor,
        mla_block_scale: Int32,
        mla_block_offset: Int32,
        idx_q_scale: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        stages = self.cfg.scan_ring_stages
        slots = self.scan_item_slots
        page = self.cfg.page_size
        tiler = self.scan_mma_tiler
        major = OperandMajorMode.K
        group = tcgen05.CtaGroup.TWO
        mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN,
            Float4E2M1FN,
            major,
            major,
            self.sf_dtype,
            self.sf_vec_size,
            group,
            tiler[:2],
        )
        cluster = cute.tiled_divide(cute.make_layout(self.cluster_shape_mnk), (mma.thr_id.shape,))
        a_layout = sm100_utils.make_smem_layout_a(mma, tiler, Float4E2M1FN, stages)
        b_layout = sm100_utils.make_smem_layout_b(mma, tiler, Float4E2M1FN, slots)
        a_view = sm100_utils.make_smem_layout(
            major, (self.scan_tile, self.index_dim), Float4E2M1FN, stages
        )
        a_view = cute.select(cute.tiled_divide(a_view, (page, self.index_dim)), mode=[0, 1, 3])
        w_layout = cute.make_layout((self.scan_n, slots), stride=(1, self.scan_w_slot))
        # The physical page stride includes the SF tail. K strides count nibbles.
        stride = idx_kv.layout.stride[0]
        blocks = idx_kv.shape[0]
        keys = cute.make_tensor(
            cute.recast_tensor(idx_kv, Float4E2M1FN).iterator,
            cute.make_layout(
                (page, self.index_dim, blocks), stride=(self.index_dim, 1, stride * 2)
            ),
        )
        sf_bytes = cute.make_tensor(
            idx_kv.iterator + page * self.index_dim // 2,
            cute.make_layout((page * self.sf_bytes, blocks), stride=(1, stride)),
        )
        packed_sf = Int32 if self.sf_words == 1 else Int64
        scales = cute.recast_tensor(sf_bytes, packed_sf)
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        k_atom, k_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(group), keys, a_view[0], (page, self.index_dim)
        )
        s_atom, s_tensor = cpasync.make_tiled_tma_atom(
            g2s, scales, cute.make_layout((page,)), (page,)
        )
        q_atom, q_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mnk, mma.thr_id),
            cute.recast_tensor(idx_q, Float4E2M1FN),
            cute.slice_(b_layout, (None, None, None, 0)),
            tiler,
            mma,
            cluster.shape,
        )
        w_atom, w_tensor = cpasync.make_tiled_tma_atom(
            g2s, idx_w, cute.select(w_layout, mode=[0]), (self.scan_n,)
        )

        pad_slots = slots if self.loader_pad else 0
        scale_slots = slots if self.scale_weights else 0
        # One flag per local step. Each step stores four FP16 rows in shared memory.
        flag_count = fp8.MAX_SMEM_BYTES // (8 * self.scan_tile) if self.guard_keys else 0

        @cute.struct
        class ScanScratch:
            keys: cute.struct.Align[cute.struct.MemRange[Float4E2M1FN, cute.cosize(a_layout)], 1024]
            queries: cute.struct.Align[
                cute.struct.MemRange[Float4E2M1FN, cute.cosize(b_layout)], 1024
            ]
            scales: cute.struct.Align[cute.struct.MemRange[packed_sf, self.scan_tile * stages], 512]
            q_scales: cute.struct.Align[
                cute.struct.MemRange[Int32, self.padded_n * self.sf_words * slots], 512
            ]
            weights: cute.struct.Align[
                cute.struct.MemRange[idx_w.element_type, self.scan_w_slot * slots], 128
            ]
            ring_full: cute.struct.MemRange[Int64, stages]
            ring_empty: cute.struct.MemRange[Int64, stages]
            sc_full: cute.struct.MemRange[Int64, stages]
            q_full: cute.struct.MemRange[Int64, slots]
            padded: cute.struct.MemRange[Int64, pad_slots]
            q_empty: cute.struct.MemRange[Int64, slots]
            scaled: cute.struct.MemRange[Int64, scale_slots]
            w_full: cute.struct.MemRange[Int64, slots]
            w_empty: cute.struct.MemRange[Int64, slots]
            acc_full: cute.struct.MemRange[Int64, self.scan_ready_stages]
            acc_empty: cute.struct.MemRange[Int64, self.cfg.scan_acc_stages]
            items: cute.struct.MemRange[Int32, self.item_words * slots]
            hist: cute.struct.Align[cute.struct.MemRange[Int32, self.hist_words], 16]
            tmem_dealloc_mbar_ptr: Int64
            tmem_holding_buf: Int32
            key_flags: cute.struct.MemRange[Int32, flag_count]

        available = fp8.MAX_SMEM_BYTES - fp8.STATIC_SMEM_BYTES - ScanScratch.size_in_bytes()
        if cutlass.const_expr(available < 0):
            raise ValueError("FP4 scan exceeds Blackwell shared memory")
        step_values = self.cfg.scan_qn * self.scan_tile
        local_score_cap = available // (2 * step_values) if self.cfg.local_scores else 0

        @cute.struct
        class ScanOnlySharedStorage:
            scratch: ScanScratch
            smem_scores: cute.struct.Align[
                cute.struct.MemRange[Float16, local_score_cap * step_values], 16
            ]

        self.scan_only_kernel(
            mma,
            k_atom,
            k_tensor,
            s_atom,
            s_tensor,
            q_atom,
            q_tensor,
            w_atom,
            w_tensor,
            a_layout,
            b_layout,
            a_view,
            w_layout,
            idx_q_scale,
            idx_bt,
            mla_bt,
            mla_block_scale,
            mla_block_offset,
            request_lens if self.cfg.prepare_step else ctx_lens,
            ctx_lens if self.cfg.prepare_step else None,
            plan,
            lists,
            states,
            clear_states,
            scores,
            idx_kv.iterator.toint(),
            Int64(stride),
            ScanOnlySharedStorage,
            local_score_cap,
        ).launch(
            grid=(2 * self.cfg.max_active_clusters, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=ScanOnlySharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.cfg.pdl,
        )

    @cute.kernel
    def scan_only_kernel(
        self,
        scan_tiled_mma: cute.TiledMma,
        tma_atom_ik: cute.CopyAtom,
        mIdxK: cute.Tensor,
        tma_atom_is: cute.CopyAtom,
        mIdxS: cute.Tensor,
        tma_atom_iq: Optional[cute.CopyAtom],
        mIdxQ: cute.Tensor,
        tma_atom_iw: Optional[cute.CopyAtom],
        mIdxW: cute.Tensor,
        scan_a_layout: cute.ComposedLayout,
        scan_b_layout: cute.ComposedLayout,
        scan_a_tma_view: cute.ComposedLayout,
        scan_w_layout: cute.Layout,
        mIdxQScale: cute.Tensor,
        mIdxBT: cute.Tensor,
        mMlaBT: cute.Tensor,
        mla_block_scale: Int32,
        mla_block_offset: Int32,
        mCtxLens: cute.Tensor,
        mRowLens: Optional[cute.Tensor],
        mScanPlan: Optional[cute.Tensor],
        mLists: cute.Tensor,
        mStates: cute.Tensor,
        mClearStates: Optional[cute.Tensor],
        mScores: cute.Tensor,
        idx_base: Int64,
        idx_block_bytes: Int64,
        SharedStorage: cutlass.Constexpr,
        local_score_cap: cutlass.Constexpr,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cluster = bidx // 2
        cta = bidx % 2
        clusters = cute.arch.grid_dim()[0] // 2
        smem = utils.SmemAllocator()
        shared = smem.allocate(SharedStorage)
        storage = shared.scratch
        # A single scan row starts at step zero. Its length and slice boundaries
        # suffice to recover the offset and the all-direct row sentinel.
        if cutlass.const_expr(self.single_query and self.cfg.scan_plan_given):
            blk_reg, blk_reg2, live_keys = self._plan_blocks(mScanPlan, cluster, cta, warp_idx)
            p0 = mScanPlan[cluster, 2]
            p1 = mScanPlan[cluster, 3]
            off0 = p0
            lens0 = mScanPlan[cluster, 4]
            row0 = Int32(lens0 <= self.cfg.direct_limit)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.tmem_warp_id,
            is_two_cta=True,
            num_allocated_columns=cute.arch.get_max_tmem_alloc_cols("sm_100"),
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )
        if warp_idx == self.descriptor_warp_id:
            cpasync.prefetch_descriptor(tma_atom_iq)
            cpasync.prefetch_descriptor(tma_atom_iw)
            cpasync.prefetch_descriptor(tma_atom_ik)
            cpasync.prefetch_descriptor(tma_atom_is)
        if warp_idx == self.scan_mma_warp_id:
            with cute.arch.elect_one():
                # Each CTA contributes one TMA arrival and one scale conversion.
                for i in cutlass.range_constexpr(self.cfg.scan_ring_stages):
                    cute.arch.mbarrier_init(storage.ring_full.data_ptr() + i, 4)
                    cute.arch.mbarrier_init(storage.ring_empty.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.sc_full.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.scan_item_slots):
                    cute.arch.mbarrier_init(storage.q_full.data_ptr() + i, 4)
                    if cutlass.const_expr(self.loader_pad):
                        cute.arch.mbarrier_init(storage.padded.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.q_empty.data_ptr() + i, 1)
                    if cutlass.const_expr(self.scale_weights):
                        cute.arch.mbarrier_init(storage.scaled.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.w_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.w_empty.data_ptr() + i, 4 * self.cfg.scan_groups
                    )
                for i in cutlass.range_constexpr(self.scan_ready_stages):
                    cute.arch.mbarrier_init(storage.acc_full.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.cfg.scan_acc_stages):
                    cute.arch.mbarrier_init(storage.acc_empty.data_ptr() + i, 8)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mnk, is_relaxed=True)
        if cutlass.const_expr(self.cfg.scan_plan_given):
            if cutlass.const_expr(not self.single_query):
                blk_reg, blk_reg2, live_keys = self._plan_blocks(mScanPlan, cluster, cta, warp_idx)
                row0, off0, p0, p1 = [mScanPlan[cluster, i] for i in range(4)]
                lens0 = mScanPlan[cluster, 4 + cute.arch.lane_idx()]
            lane = cute.arch.lane_idx()
            if warp_idx == self.scan_load_warp_id:
                length = cute.arch.shuffle_sync(lens0, 0)
                steps = cutlass.min(
                    cutlass.min(p1 - p0, self.cfg.chunk_steps), self._n_steps(length) - off0
                )
                ppt = self.idx_pages_per_tile
                # Lane i refers to page i within this CTA's interleaved tiles.
                page = (2 * (off0 + lane // ppt) + cta) * ppt + lane % ppt
                if (
                    lane < self.SCAN_PLAN_PREFETCH_PAGES
                    and lane < steps * ppt
                    and page * self.cfg.page_size < length
                ):
                    bulk_prefetch_l2(
                        idx_base + Int64(blk_reg) * idx_block_bytes,
                        self.cfg.page_size * (self.index_dim // 2 + self.sf_bytes),
                    )
        else:
            blk_reg, blk_reg2, live_keys = Int32(0), Int32(0), Int32(0)
            row0, off0, p0, p1, lens0 = self._scan_range(mCtxLens, cluster, clusters)
        hist_base = Int32(storage.hist.data_ptr().toint())
        scan = SimpleNamespace(
            tiled_mma=scan_tiled_mma,
            tma_atom_ik=tma_atom_ik,
            mIdxK=mIdxK,
            tma_atom_is=tma_atom_is,
            mIdxS=mIdxS,
            tma_atom_iq=tma_atom_iq,
            mIdxQ=mIdxQ,
            tma_atom_iw=tma_atom_iw,
            mIdxW=mIdxW,
            a_tma_view=scan_a_tma_view,
            sIK=storage.keys.get_tensor(scan_a_layout.outer, swizzle=scan_a_layout.inner),
            sIQ=storage.queries.get_tensor(scan_b_layout.outer, swizzle=scan_b_layout.inner),
            sIS=storage.scales.get_tensor(cute.make_layout((self.scan_tile, self.scan_sc_stages))),
            sIW=storage.weights.get_tensor(scan_w_layout),
            mIdxQScale=mIdxQScale,
            sIQScale=storage.q_scales.data_ptr(),
            sItem=storage.items.get_tensor(
                cute.make_layout((self.item_words, self.scan_item_slots))
            ),
            cluster=cluster,
            clusters=clusters,
            row0=row0,
            lens0=lens0,
            live_keys=live_keys,
            first_blocks=(blk_reg, blk_reg2),
            off0=off0,
            p0=p0,
            p1=p1,
            ring_full=storage.ring_full.data_ptr(),
            ring_empty=storage.ring_empty.data_ptr(),
            q_full=storage.q_full.data_ptr(),
            padded=storage.padded.data_ptr(),
            q_empty=storage.q_empty.data_ptr(),
            scaled=storage.scaled.data_ptr(),
            key_flags=Int32(storage.key_flags.data_ptr().toint()),
            w_full=storage.w_full.data_ptr(),
            w_empty=storage.w_empty.data_ptr(),
            acc_full=storage.acc_full.data_ptr(),
            acc_empty=storage.acc_empty.data_ptr(),
            sc_full=storage.sc_full.data_ptr(),
            mIdxBT=mIdxBT,
            mMlaBT=mMlaBT,
            mla_bt_base=mMlaBT.iterator.toint(),
            mla_bt_stride=Int64(mMlaBT.layout.stride[0]),
            mla_block_scale=mla_block_scale,
            mla_block_offset=mla_block_offset,
            mCtxLens=mCtxLens,
            lists_base=mLists.iterator.toint(),
            states_base=mStates.iterator.toint(),
            batch=self._rows(mCtxLens),
            srows=self._rows(mCtxLens) // self.cfg.scan_qn,
            cta=cta,
            leader=Int32(0),
            pair_mask=cutlass.Int16(3),
            # The plan can change on graph replay, even at fixed tensor shapes.
            use_local=p1 - p0 <= local_score_cap if local_score_cap else cutlass.Boolean(False),
            local_base=Int32(shared.smem_scores.data_ptr().toint()),
            scores_base=mScores.iterator.toint(),
            scores_stride=Int64(mScores.shape[1]),
            samples_off=(Int64(mScores.shape[1]) - fp8.LOW_HIST_SCORES)
            * self.cfg.sample_stride
            // (self.cfg.sample_stride + 1)
            if self.sample_compact
            else None,
            sHist=storage.hist.get_tensor(cute.make_layout(self.hist_words)),
            hist_base=hist_base,
            stash_base=Int32(storage.keys.data_ptr().toint()),
        )
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mnk)
        # row0 is past the last scan row only when the entire grid has zero steps.
        # An empty slice in a nonempty grid can still own another cluster's gate.
        scoring = row0 < scan.srows
        if scoring and warp_idx == self.tmem_warp_id:
            cute.arch.alloc_tmem(
                cute.arch.get_max_tmem_alloc_cols("sm_100"),
                storage.tmem_holding_buf,
                is_two_cta=True,
            )
        group = Int32(self.cfg.scan_groups)
        for g in cutlass.range_constexpr(self.cfg.scan_groups):
            if warp_idx // 4 == self.scan_group_warps[g]:
                group = Int32(g)
        # Only the allocator, MMA and scoring warps use TMEM. The loader can
        # start filling the initialized rings while the allocation completes.
        if scoring and (
            group < self.cfg.scan_groups
            or warp_idx == self.scan_mma_warp_id
            or warp_idx == self.tmem_warp_id
        ):
            tmem.wait_for_alloc()

        if cutlass.const_expr(self.cfg.pdl):
            if warp_idx != self.scan_load_warp_id:
                cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(
            self.cfg.prepare_step or (self.cfg.cache_plan and not self.cfg.scan_plan_given)
        ):
            if warp_idx == self.descriptor_warp_id:
                self._publish_step(scan, mScanPlan, mRowLens)
        if cutlass.const_expr(self.cfg.has_clear_states):
            # Only these warps have already waited for the previous grid under PDL.
            if group < self.cfg.scan_groups:
                threads = 128 * self.cfg.scan_groups
                first = bidx * threads + group * 128 + tidx % 128
                for vec in cutlass.range(
                    first, scan.batch * (fp8.STATE_WORDS // 4), 2 * clusters * threads, unroll=1
                ):
                    fp8._clear_state_vector((mClearStates.iterator + vec * 4).toint())
        if not scoring:
            if cutlass.const_expr(self.cfg.pdl):
                if warp_idx == self.scan_load_warp_id:
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
            self._emit_direct_rows(scan, bidx, tidx, self.threads_per_cta)
        else:
            if cutlass.const_expr(self.single_query):
                if warp_idx == self.descriptor_warp_id:
                    self._stage_q_scales(scan)
                    self._stage_k_scales(scan)
            else:
                if warp_idx == self.descriptor_warp_id:
                    self._stage_k_scales(scan)
                if warp_idx == self.tmem_warp_id:
                    self._stage_q_scales(scan)
            if cutlass.const_expr(not self.cfg.single_scan):
                if warp_idx == self.descriptor_warp_id or warp_idx == self.tmem_warp_id:
                    self._emit_direct_rows(scan, bidx, tidx % 64, 64)
            if warp_idx == self.scan_load_warp_id:
                if cutlass.const_expr(self.single_query):
                    self._load_single(scan)
                else:
                    self.scan_load(scan)
            if warp_idx == self.scan_mma_warp_id:
                self.scan_mma(scan, tmem.retrieve_ptr(Float32))
            if group < self.cfg.scan_groups:
                view = SimpleNamespace(
                    **vars(scan), tmem32=tmem.retrieve_ptr(Float32), local_tidx=tidx % 128
                )
                self.scan_score(view, group)
                if cutlass.const_expr(not self.single_query):
                    cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if warp_idx == self.tmem_warp_id:
                ptr = tmem.retrieve_ptr(Float32)
                tmem.relinquish_alloc_permit()
                tmem.free(ptr)

    @cute.jit
    def _plan_blocks(
        self, table: cute.Tensor, cluster: Int32, cta: Int32, warp_idx: Int32
    ) -> tuple[Int32, Int32, Int32]:
        """Issue the loader's page-ID reads before consuming the plan header."""
        lane = cute.arch.lane_idx()
        live_keys = Int32(0)
        loader = Int32(warp_idx == self.scan_load_warp_id)
        plan = table.iterator + cluster * table.layout.stride[0]
        ids = plan + PLAN_BLOCK_IDS + cta * PLAN_BLOCKS + lane
        blk_reg = fp8.ld_s32_if(ids.toint(), loader)
        blk_reg2 = blk_reg
        if cutlass.const_expr(self.item_blk_regs > 1):
            blk_reg2 = fp8.ld_s32_if((ids + 32).toint(), loader)
        if cutlass.const_expr(
            self.cfg.scan_evict_min_keys > 0 and self.cfg.scan_qn == self.cfg.rows_per_request
        ):
            live_keys = fp8.ld_s32_if((plan + PLAN_LIVE_KEYS).toint(), loader)
        return blk_reg, blk_reg2, live_keys

    @cute.jit
    def _load_single(self, scan: SimpleNamespace) -> None:
        """Load the only query once. Page-ID chunks share the same weight and query slot."""
        if cutlass.const_expr(self.cfg.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.cfg.scan_evict_first):
            scan = SimpleNamespace(**vars(scan), l2_policy=self._scan_l2_policy(scan))
        gIQ = cute.local_tile(
            scan.mIdxQ, cute.slice_(self.scan_mma_tiler, (0, None, None)), (None, None, None)
        )
        tCgB = scan.tiled_mma.get_slice(scan.cta).partition_B(gIQ)
        (tIQs, tIQg) = cpasync.tma_partition(
            scan.tma_atom_iq,
            0,
            cute.make_layout(1),
            cute.group_modes(scan.sIQ, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tIQg = tIQg[None, 0, None, None]
        gIW = cute.local_tile(scan.mIdxW, (self.scan_n,), coord=(None, None))
        (tIWs, tIWg) = cpasync.tma_partition(
            scan.tma_atom_iw,
            0,
            cute.make_layout(1),
            cute.group_modes(scan.sIW, 0, 1),
            cute.group_modes(gIW, 0, 1),
        )
        if scan.p0 < scan.p1:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(scan.q_full, self.scan_q_bytes, scan.leader)
                cute.arch.mbarrier_arrive_and_expect_tx(scan.w_full, self.scan_w_bytes)
            cute.copy(scan.tma_atom_iq, tIQg[None, 0, 0], tIQs[None, 0], tma_bar_ptr=scan.q_full)
            cute.copy(scan.tma_atom_iw, tIWg[None, 0, 0], tIWs[None, 0], tma_bar_ptr=scan.w_full)
            ring = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.cfg.scan_ring_stages
            )
            scales = cute.make_tensor(
                scan.sIS.iterator,
                cute.make_layout(
                    (self.cfg.page_size, self.idx_pages_per_tile, self.scan_sc_stages)
                ),
            )
            blk0, blk1 = scan.first_blocks
            length = cute.arch.shuffle_sync(scan.lens0, 0)
            for first in cutlass.range(0, scan.p1 - scan.p0, self.cfg.chunk_steps, unroll=1):
                count = cutlass.min(scan.p1 - scan.p0 - first, self.cfg.chunk_steps)
                if cutlass.const_expr(not self.cfg.scan_plan_given) or first > 0:
                    blk0, blk1 = self._item_blocks(scan, Int32(0), scan.off0 + first, length)
                for j in cutlass.range(count, unroll=1):
                    ring, _ = self._issue_scan_step(
                        scan, ring, None, j, blk0, blk1, None, None, None, scales
                    )

    @cute.jit
    def _issue_scan_step(self, scan, ring, sc_ring, j, blk_reg, blk_reg2, tIKg, tIKs, tISg, tISs):
        """K and SF share the same ring lifetime, retired by the MMA commit."""
        pages = self.idx_pages_per_tile
        page = self.cfg.page_size
        cute.arch.mbarrier_wait(scan.ring_empty + ring.index, ring.phase)
        bar = scan.ring_full + ring.index
        sc_bar = scan.sc_full + ring.index
        blks = []
        for pg in cutlass.range_constexpr(pages):
            i = pages * j + pg
            blk = cute.arch.shuffle_sync(blk_reg, i % 32)
            if cutlass.const_expr(self.item_blk_regs > 1):
                hi = cute.arch.shuffle_sync(blk_reg2, i % 32)
                if i >= 32:
                    blk = hi
            blks.append(blk)
        k_base = self._ring_stage_addr(scan, ring.index)
        k_dsts = [k_base + pg * page * (self.index_dim // 2) for pg in range(pages)]
        sf_dsts = [Int32(tISs[None, pg, ring.index].iterator.toint()) for pg in range(pages)]
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar, self.scan_tile_bytes, scan.leader)
            cute.arch.mbarrier_arrive_and_expect_tx(sc_bar, self.scan_scale_bytes)
            tma_scan_step(
                scan.tma_atom_ik,
                scan.tma_atom_is,
                k_dsts,
                Int32(bar.toint()),
                sf_dsts,
                Int32(sc_bar.toint()),
                blks,
                cache_policy=scan.l2_policy if self.cfg.scan_evict_first else None,
            )
        ring.advance()
        return ring, sc_ring

    @cute.jit
    def _stage_k_scales(self, scan: SimpleNamespace) -> None:
        """Transpose each K stage in place before letting the leader issue UTCCP."""
        stages = self.cfg.scan_ring_stages
        words = cute.recast_tensor(scan.sIS, Int32)
        lane = cute.arch.lane_idx()
        for s in cutlass.range(scan.p1 - scan.p0, unroll=1):
            stage = s % stages
            cute.arch.mbarrier_wait(scan.sc_full + stage, s // stages % 2)
            ptr = words.iterator + stage * (self.scan_tile * self.sf_words)
            if cutlass.const_expr(self.sf_words == 1 and not self.guard_keys):
                utccp_required_smem_warp_transpose(ptr)
            else:
                # Transpose each 128-row group of scales and deinterleave the NVFP4 chunks.
                k_high = Int32(0)
                values = cute.make_rmem_tensor(4 * self.sf_words, Int32)
                for i in cutlass.range_constexpr(4):
                    src = self.sf_words * ((i ^ (lane >> 3)) * 32 + lane)
                    for k in cutlass.range_constexpr(self.sf_words):
                        scale = fp8.ld_shared_i32(Int32((ptr + src + k).toint()))
                        values[self.sf_words * i + k] = scale
                        if cutlass.const_expr(self.guard_keys):
                            # K scale bytes with both high bits set have exponent > 64 or are NaNs.
                            k_high = k_high | (scale & (scale << 1))
                cute.arch.sync_warp()
                for i in cutlass.range_constexpr(4):
                    dst = lane * 4 + (i ^ (lane >> 3))
                    for k in cutlass.range_constexpr(self.sf_words):
                        fp8.st_shared_i32(
                            Int32((ptr + dst + k * 128).toint()), values[self.sf_words * i + k]
                        )
                if cutlass.const_expr(self.guard_keys):
                    if scan.use_local:
                        risky = cute.arch.vote_any_sync((k_high & Int32(_SCALE_HIGH_BITS)) != 0)
                        with cute.arch.elect_one():
                            fp8.st_shared_i32(scan.key_flags + s * 4, Int32(risky))
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(scan.ring_full + stage, scan.leader)

    @cute.jit
    def _write_q_scales(self, scan: SimpleNamespace, row: Int32, slot: Int32) -> Int32:
        """Scatter groups of 32 heads directly into the SFB chunk layout."""
        lane = cute.arch.lane_idx()
        q_high = Int32(0)
        dst = scan.sIQScale + slot * (self.sf_words * self.padded_n)
        for i in cutlass.range_constexpr(self.scan_n // 32):
            for k in cutlass.range_constexpr(self.sf_words):
                w = scan.mIdxQScale[(32 * i + lane) * self.sf_words + k, row]
                if cutlass.const_expr(self.guard_keys):
                    # Test each E8M0 byte for codes >= 160 (11xxxxxx or 101xxxxx).
                    q_high = q_high | (w & ((w << 1) | (w << 2)))
                # Each CTA holds two consecutive queries at N=256.
                # The two MMA tiles therefore consume (Q0,Q2) and (Q1,Q3).
                j = i
                if cutlass.const_expr(self.parts == 2):
                    j = (i % 4 // 2) * 4 + (i // 4) * 2 + i % 2
                chunk = j // 4 * self.sf_words + k
                off = chunk * 128 + 4 * lane + j % 4
                fp8.st_shared_i32(Int32((dst + off).toint()), w)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()
        return q_high

    @cute.jit
    def _halve_weights(self, scan: SimpleNamespace, slot: Int32, q_high: Int32) -> None:
        """Keep nonzero halved weights normal and use scalar ReLU for unsafe rows.

        With MXFP4 scales bounded by 2**32 for Q and 2**64 for K, a doubled
        dot is at most 2 * 128 * 6**2 * 2**96. NVFP4 scales are at most 448.
        Thus x + abs(x) cannot overflow on the packed path. Scaling the weight
        by 1/2 exactly cancels the factor of two within each original FMA.
        """
        if scan.use_local:
            lane = cute.arch.lane_idx()
            sIW = scan.sIW
            sItem = scan.sItem
            unsafe = cutlass.Boolean(False)
            values = []
            for i in cutlass.range_constexpr(self.scaled_heads_per_eight):
                val = Float32(sIW[lane * 8 + i, slot])
                values.append(val)
                unsafe = unsafe | ((abs(val) < Float32(2.0**-125)) & (val != Float32(0.0)))
            if cutlass.const_expr(self.guard_keys):
                unsafe = unsafe | ((q_high & Int32(_SCALE_HIGH_BITS)) != 0)
            safe = not cute.arch.vote_any_sync(unsafe)
            if safe:
                for i in cutlass.range_constexpr(self.scaled_heads_per_eight):
                    sIW[lane * 8 + i, slot] = values[i] * Float32(0.5)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                sItem[5, slot] = Int32(safe)
                cute.arch.mbarrier_arrive(scan.scaled + slot)

    @cute.jit
    def _stage_q_scales(self, scan: SimpleNamespace) -> None:
        """Overlap the first scale load with Q and weight TMA."""
        if cutlass.const_expr(self.single_query):
            # The single Q slot is never reused, so the MMA warp only needs Q and scales.
            if scan.p0 < scan.p1:
                self._write_q_scales(scan, Int32(0), Int32(0))
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(scan.q_full, scan.leader)
            return
        slot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.scan_item_slots
        )
        if scan.p0 < scan.p1:
            q_high = self._write_q_scales(scan, scan.row0, slot.index)
            # Wait for the first weight transfer before allowing slot zero to recycle.
            # A later item may reach the next phase while this transfer is still pending.
            cute.arch.mbarrier_wait(scan.w_full + slot.index, slot.phase)
            if cutlass.const_expr(self.scale_weights):
                self._halve_weights(scan, slot.index, q_high)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(scan.q_full + slot.index, scan.leader)
            if cutlass.const_expr(self.loader_pad):
                length = cute.arch.shuffle_sync(scan.lens0, 0)
                count = cutlass.min(self._n_steps(length) - scan.off0, scan.p1 - scan.p0)
                self._pad_from_loader(scan, scan.row0, length, scan.off0, count, slot.index)
            slot.advance()
        done = Int32(0)
        while done == 0:
            cute.arch.mbarrier_wait(scan.w_full + slot.index, slot.phase)
            kind = scan.sItem[4, slot.index]
            if kind == self.ITEM_CLOSE:
                done = Int32(1)
            else:
                if cutlass.const_expr(self.loader_pad):
                    row, begin, count, length = [scan.sItem[i, slot.index] for i in range(4)]
                if kind == self.ITEM_MAIN:
                    q_high = self._write_q_scales(scan, scan.sItem[0, slot.index], slot.index)
                    if cutlass.const_expr(self.scale_weights):
                        self._halve_weights(scan, slot.index, q_high)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(scan.q_full + slot.index, scan.leader)
                if cutlass.const_expr(self.loader_pad):
                    if kind == self.ITEM_MAIN:
                        self._pad_from_loader(scan, row, length, begin, count, slot.index)
                slot.advance()

    @cute.jit
    def _copy_scales(self, ptr: cute.Pointer, layout: cute.Layout, dst: cute.Tensor) -> None:
        src = cute.make_tensor(cute.recast_ptr(ptr, dtype=self.sf_dtype), layout)
        target = cute.filter_zeros(dst)
        atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.TWO), self.sf_dtype)
        copy = tcgen05.make_s2t_copy(atom, target)
        thread = copy.get_slice(0)
        smem = thread.partition_S(cute.filter_zeros(src))
        desc = tcgen05.get_s2t_smem_desc_tensor(copy, smem)
        cute.copy(copy, desc, thread.partition_D(target))

    @cute.jit
    def _score_mma(self, scan: SimpleNamespace) -> cute.TiledMma:
        if cutlass.const_expr(self.parts == 2):
            return sm100_utils.make_blockscaled_trivial_tiled_mma(
                Float4E2M1FN,
                Float4E2M1FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.sf_dtype,
                self.sf_vec_size,
                tcgen05.CtaGroup.TWO,
                self.mma_shape[:2],
            )
        return scan.tiled_mma

    @cute.jit
    def scan_mma(self, scan: SimpleNamespace, tmem: cute.Pointer) -> None:
        """The leader issues all scale copies and MMAs, in dependency order."""
        if scan.cta == 0:
            mma = self._score_mma(scan)
            tiler = self.mma_shape
            a = mma.make_fragment_A(scan.sIK)
            b_layout = sm100_utils.make_smem_layout_b(
                mma, tiler, Float4E2M1FN, self.scan_item_slots * self.parts
            )
            b = mma.make_fragment_B(cute.make_tensor(scan.sIQ.iterator, b_layout.outer))
            acc_shape = mma.partition_shape_C(tiler[:2])
            fake = mma.make_fragment_C(cute.append(acc_shape, self.cfg.scan_acc_stages))
            accum = cute.make_tensor(tmem, fake.layout)

            vec = self.sf_vec_size
            sa = blockscaled_utils.make_smem_layout_sfa(mma, tiler, vec, 1)
            sb = blockscaled_utils.make_smem_layout_sfb(mma, tiler, vec, 1)
            sa = cute.slice_(sa, (None, None, None, 0))
            sb = cute.slice_(sb, (None, None, None, 0))
            ta = blockscaled_utils.make_tmem_layout_sfa(mma, tiler, vec, sa)
            tb = blockscaled_utils.make_tmem_layout_sfb(mma, tiler, vec, sb)
            # Reserve eight columns per 128 rows, enough for both NVFP4 chunks.
            cols = self.mma_cols * self.cfg.scan_acc_stages
            assert cols + 8 + self.padded_n // 16 <= 512
            sfa = cute.make_tensor(cute.recast_ptr(tmem + cols, dtype=self.sf_dtype), ta)
            sfb = [
                cute.make_tensor(
                    cute.recast_ptr(tmem + cols + 8 * (i + 1), dtype=self.sf_dtype), tb
                )
                for i in range(self.parts)
            ]

            ring = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.cfg.scan_ring_stages
            )
            slot = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.scan_item_slots
            )
            acc = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.cfg.scan_acc_stages
            )
            ready = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.scan_ready_stages
            )
            done = Int32(0)
            while done == 0:
                if cutlass.const_expr(self.single_query):
                    done = Int32(1)
                    count = scan.p1 - scan.p0
                    kind = Int32(self.ITEM_MAIN)
                    if count == 0:
                        kind = Int32(self.ITEM_CLOSE)
                else:
                    cute.arch.mbarrier_wait(scan.w_full + slot.index, slot.phase)
                    kind = scan.sItem[4, slot.index]
                    count = Int32(0)
                if kind == self.ITEM_CLOSE:
                    done = Int32(1)
                else:
                    cute.arch.mbarrier_wait(scan.q_full + slot.index, slot.phase)
                    if kind == self.ITEM_MAIN:
                        if cutlass.const_expr(not self.single_query):
                            count = scan.sItem[2, slot.index]
                        ptr = scan.sIQScale + slot.index * (self.sf_words * self.padded_n)
                        for i in cutlass.range_constexpr(self.parts):
                            self._copy_scales(ptr + i * self.sf_words * 128, sb, sfb[i])
                        for _ in cutlass.range(count, unroll=1):
                            cute.arch.mbarrier_wait(scan.ring_full + ring.index, ring.phase)
                            self._copy_scales(
                                scan.sIS.iterator + ring.index * self.scan_tile, sa, sfa
                            )
                            for i in cutlass.range_constexpr(self.parts):
                                cute.arch.mbarrier_wait(scan.acc_empty + acc.index, acc.phase)
                                dest = accum[None, None, None, acc.index]
                                mma.set(tcgen05.Field.ACCUMULATE, False)
                                for k in cutlass.range_constexpr(2):
                                    mma.set(tcgen05.Field.SFA, sfa[None, None, k].iterator)
                                    mma.set(tcgen05.Field.SFB, sfb[i][None, None, k].iterator)
                                    cute.gemm(
                                        mma,
                                        dest,
                                        a[None, None, k, ring.index],
                                        b[None, None, k, slot.index * self.parts + i],
                                        dest,
                                    )
                                    mma.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    if cutlass.const_expr(i + 1 == self.parts):
                                        tcgen05.commit(
                                            scan.ring_empty + ring.index,
                                            scan.pair_mask,
                                            tcgen05.CtaGroup.TWO,
                                        )
                                    tcgen05.commit(
                                        scan.acc_full + ready.index,
                                        scan.pair_mask,
                                        tcgen05.CtaGroup.TWO,
                                    )
                                ready.advance()
                                acc.advance()
                            ring.advance()
                    if cutlass.const_expr(not self.single_query):
                        with cute.arch.elect_one():
                            tcgen05.commit(
                                scan.q_empty + slot.index, scan.pair_mask, tcgen05.CtaGroup.TWO
                            )
                        slot.advance()

    @cute.jit
    def _emit_direct_rows(
        self, scan: SimpleNamespace, bidx: Int32, t: Int32, threads: cutlass.Constexpr
    ) -> None:
        """Distribute direct rows across the grid, including all-padding replays."""
        stride = 2 if self.cfg.pair_rows else 1
        page = self.cfg.page_size
        # With no scored work two half-CTAs can fetch independent direct lists.
        parts = 2 if threads == self.threads_per_cta and self.cfg.rows_per_request == 4 else 1
        workers = threads // parts
        first = bidx
        if cutlass.const_expr(parts == 2):
            first = bidx * parts + t // workers
            t = t % workers
        # When the entire grid is direct, no list can extend beyond the direct limit.
        # Fill its fixed tail while the row length and first page arrive.
        fixed_tail = (
            parts == 2
            and self.split_local
            and not self.cfg.pair_rows
            and self.parallel_gates
            and self.list_cap <= 8 * 4 * workers
            and self.list_cap % (4 * workers) == 0
        )
        vectors = self.list_cap // (4 * workers)
        prefix = min(vectors, (self.cfg.direct_limit + 4 * workers - 1) // (4 * workers))
        for row in cutlass.range(
            first * stride, scan.batch, 2 * scan.clusters * parts * stride, unroll=1
        ):
            if cutlass.const_expr(parts == 2):
                direct = cutlass.Boolean(True)
            else:
                extent = self._scan_len(scan.mCtxLens, row // self.cfg.scan_qn)
                direct = extent <= self.cfg.direct_limit
            if direct:
                if cutlass.const_expr(fixed_tail):
                    # Load the first page independently of the length, including for empty rows.
                    first_page = fp8.ld_s32_if(
                        scan.mla_bt_base + Int64(self._request(row)) * scan.mla_bt_stride * 4,
                        Int32((t < page) and (scan.mMlaBT.shape[1] > 0)),
                    )
                length = cutlass.max(self._row_len(scan.mCtxLens, row + stride - 1), 0)
                dst = self._list_addr(scan.lists_base, row)
                if cutlass.const_expr(fixed_tail):
                    for i in cutlass.range_constexpr(prefix, vectors):
                        _pad_vector(dst + Int64(t + i * workers) * 16)
                if t == 0:
                    fp8.st_global_i32(self._state_addr(scan.states_base, row), length)
                written = cutlass.min(length, self.list_cap)
                if cutlass.const_expr(fixed_tail):
                    for i in cutlass.range_constexpr(prefix):
                        vec = i * workers + t
                        if vec * 4 >= written:
                            _pad_vector(dst + Int64(vec) * 16)
                first_slot = t
                if cutlass.const_expr(fixed_tail):
                    if t < page and t < written:
                        key = cutlass.min(t | 7, length - 1) - (t & 7)
                        block = first_page * scan.mla_block_scale + scan.mla_block_offset
                        fp8.st_global_i32(dst + Int64(t) * 4, block * page + key)
                    first_slot = first_slot + page
                for slot in cutlass.range(first_slot, written, workers, unroll=1):
                    key = cutlass.min(slot | 7, length - 1) - (slot & 7)
                    block = scan.mMlaBT[self._request(row), key // page]
                    block = block * scan.mla_block_scale + scan.mla_block_offset
                    entry = block * page + key % page
                    if cutlass.const_expr(self.cfg.pair_rows):
                        flags = Int32(2) | Int32(key < length - 1)
                        entry = entry | flags << self.PAIR_BIT_0
                    fp8.st_global_i32(dst + Int64(slot) * 4, entry)
                if t < ((-written) & 3):
                    fp8.st_global_i32(dst + Int64(written + t) * 4, Int32(-1))
                if cutlass.const_expr(not fixed_tail):
                    for v in cutlass.range(
                        (written + 3) // 4 + t, self.list_cap // 4, workers, unroll=1
                    ):
                        _pad_vector(dst + Int64(v) * 16)

    @cute.jit
    def _pad_from_loader(
        self,
        scan: SimpleNamespace,
        row: Int32,
        length: Int32,
        begin: Int32,
        count: Int32,
        slot: Int32,
    ) -> None:
        """Use both scale-loader warps to pad the lists while scoring is in flight."""
        thread = scan.cta * 32 + cute.arch.lane_idx()
        self._pad_lists(scan, row, length, begin, count, thread, 64)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(scan.padded + slot)

    @cute.jit
    def _pad_lists(
        self,
        scan: SimpleNamespace,
        row: Int32,
        length: Int32,
        begin: Int32,
        count: Int32,
        thread: Int32,
        threads: cutlass.Constexpr,
    ) -> None:
        # Clear disjoint stripes before releasing the scored counts. For a
        # query without a gate every key is kept and peers can already be
        # emitting, so only touch its padding.
        stride = 2 if self.cfg.pair_rows else 1
        limit = self.list_cap // 4
        nsteps = self._n_steps(length)
        if begin * 256 < limit:
            for q in cutlass.range_constexpr(0, self.cfg.scan_qn, stride):
                dst = self._list_addr(scan.lists_base, row * self.cfg.scan_qn + q)
                keys = length - (self.cfg.scan_qn - q - stride)
                start = Int32(0)
                if not self._has_sample_gate(keys):
                    start = cutlass.min(cutlass.max(keys, 0), self.list_cap)
                if begin == 0 and thread < ((-start) & 3):
                    fp8.st_global_i32(dst + Int64(start + thread) * 4, Int32(-1))
                for lo in cutlass.range(begin * 256, limit, nsteps * 256, unroll=1):
                    hi = cutlass.min(lo + count * 256, limit)
                    for v in cutlass.range(lo + thread, hi, threads, unroll=1):
                        if v >= (start + 3) // 4:
                            _pad_vector(dst + Int64(v) * 16)

    @cute.jit
    def _load_gate_items_all(
        self, scan: SimpleNamespace, islot: pipeline.PipelineState
    ) -> pipeline.PipelineState:
        """A single gate item lets independent groups iterate over their assigned rows."""
        if cutlass.const_expr(self.parallel_gates):
            zero = Int32(0)
            islot = self._load_side_item(scan, islot, self.ITEM_GATE, zero, zero, zero, zero)
        else:
            islot = fp8._V2Scan._load_gate_items_all(self, scan, islot)
        return islot

    @cute.jit
    def _four_gates(self, scan: SimpleNamespace, group: Int32) -> None:
        """Use three warps per gate to select all four queries in the same CTA."""
        wid = group * 4 + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        lane = cute.arch.lane_idx()
        q = wid // 3
        warp = wid % 3
        # Gates use private barriers 2–5 until the list rendezvous on barrier 8.
        bar = q + 2
        hist = scan.hist_base + q * 1024
        sHist = scan.sHist
        # Each gate uses 256 private bins. The high byte lives beyond all four histograms.
        high = 1024 + q
        for item in cutlass.range(
            2 * scan.cluster + scan.cta, scan.srows, 2 * scan.clusters, unroll=1
        ):
            row = 4 * item + q
            full = self._scan_len(scan.mCtxLens, item)
            length = self._row_len(scan.mCtxLens, row)
            rank = self._gate_rank(length)
            if rank > 0:
                state = self._state_addr(scan.states_base, row)
                n = self._n_samples(length)
                groups = (n + 255) // 256
                if warp == 0:
                    # The selector can start before all sample stores retire.
                    selector = fp8._V2Scan(self.cfg)
                    selector.early_list = True
                    bins = selector._hist_when_full(state + 128, n)
                    hi, need = self._warp_select(bins, rank)
                    if lane == 0:
                        sHist[high] = hi
                    for j in cutlass.range_constexpr(8):
                        sHist[q * 256 + j * 32 + lane] = Int32(0)
                    cute.arch.barrier(barrier_id=bar, number_of_threads=96)
                    cute.arch.barrier(barrier_id=bar, number_of_threads=96)
                    lo, _ = self._select_byte(hist, need, shared=True)
                    if lane == 0:
                        h = self._gate_bits(hi, lo)
                        fp8.st_global_i32(state + 16, h)
                        fp8.st_relaxed_gpu(state + 12, Int32(65536) | h)
                else:
                    if lane == 0:
                        while fp8.ld_acquire_gpu(state + 8) < 8 * self._n_steps(full):
                            fp8.nanosleep(Int32(64))
                    cute.arch.sync_warp()
                    addr = scan.scores_base + Int64(row) * scan.scores_stride * 2
                    member = warp - 1
                    s0, ptr0 = self._sample_group(addr, n, member)
                    s1, ptr1 = self._sample_group(addr, n, member + 2)
                    # Two readers alternate 256-sample groups with two loads in flight.
                    words = tuple(fp8.ldg_cg_v4_if(ptr0, Int32(member < groups)))
                    next_words = tuple(fp8.ldg_cg_v4_if(ptr1, Int32(member + 2 < groups)))
                    cute.arch.barrier(barrier_id=bar, number_of_threads=96)
                    hb = sHist[high]
                    for g in cutlass.range(member, groups, 2, unroll=1):
                        s2, ptr = self._sample_group(addr, n, g + 4)
                        prefetched = tuple(fp8.ldg_cg_v4_if(ptr, Int32(g + 4 < groups)))
                        self._count_low_bytes(hist, Int32(0), list(words), s0, n, hb)
                        words, next_words = next_words, prefetched
                        s0, s1 = s1, s2
                    cute.arch.barrier(barrier_id=bar, number_of_threads=96)

    @cute.jit
    def _parallel_gates(self, scan: SimpleNamespace, group: Int32) -> None:
        # With warp_gate, each group uses only bins [0, 256) and result words
        # [1024, 1026) relative to its own base. Offsetting by 256 words keeps
        # all three histograms and all three results disjoint.
        view = SimpleNamespace(
            sHist=cute.make_tensor(scan.sHist.iterator + group * 256, cute.make_layout(1026)),
            hist_base=scan.hist_base + group * 1024,
            states_base=scan.states_base,
            scores_base=scan.scores_base,
            scores_stride=scan.scores_stride,
            samples_off=scan.samples_off,
        )
        bidx = 2 * scan.cluster + scan.cta
        first = bidx + group * (2 * scan.clusters)
        for row in cutlass.range(
            first, scan.batch, 2 * scan.clusters * self.cfg.scan_groups, unroll=1
        ):
            length = self._row_len(scan.mCtxLens, row)
            full = self._scan_len(scan.mCtxLens, row // self.cfg.scan_qn)
            rank = self._gate_rank(length)
            if rank > 0:
                selector = fp8._V2Scan(replace(self.cfg, scan_groups=1))
                # Barriers 2–4 are private to these groups. The list pass
                # reunites all groups on barrier 8 before reusing the bins.
                selector.gate_barrier_id = 2 + group
                if cutlass.const_expr(self.split_local):
                    selector.early_list = True
                selector._scan_gate(view, row, Int32(0), rank, self._n_steps(full), length)

    @cute.jit
    def scan_score(self, scan: SimpleNamespace, group: Int32) -> None:
        """Rotate score tiles across warpgroups, then run the common gate and ID passes."""
        slot = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.scan_item_slots
        )
        item = scan.sItem
        pending = Int32(0)
        pending_row, pending_steps = Int32(0), Int32(0)
        steps = Int32(0)
        phase = Int32(0)
        done = Int32(0)
        if cutlass.const_expr(self.short_list):
            scan = SimpleNamespace(**vars(scan), short=self._short_slice(scan))
        if cutlass.const_expr(self.owner_gate):
            if group == 0 and cute.arch.warp_idx() % 4 == 0 and cute.arch.lane_idx() == 0:
                scan.sHist[self.owner_slot] = Int32(0)
        if cutlass.const_expr(self.early_list):
            # A short slice has one list item. Its starts and lengths are already
            # known, and the page array is disjoint from the live K ring and gate.
            short, short_length, n_steps, _ = scan.short
            if short:
                wid = 4 * group + cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
                self._short_pages(
                    scan,
                    scan.row0,
                    scan.off0,
                    scan.p1 - scan.p0,
                    wid,
                    short_length,
                    n_steps,
                    scan.hist_base + 4 * self.SHORT_PAGES,
                )
        if cutlass.const_expr(self.single_query):
            # The sole item spans the whole slice. Even an empty first
            # cluster owns the central gate when other clusters have work.
            if scan.p0 < scan.p1:
                single_count = scan.p1 - scan.p0
                single_length = cute.arch.shuffle_sync(scan.lens0, 0)
                cute.arch.mbarrier_wait(scan.w_full + slot.index, slot.phase)
                for j in cutlass.range(group, single_count, self.cfg.scan_groups, unroll=1):
                    self._score_tile(
                        scan, scan.off0 + j, j, Int32(0), single_length, slot.index, group, phase
                    )
                cute.arch.barrier(
                    barrier_id=self.gate_barrier_id, number_of_threads=128 * self.cfg.scan_groups
                )
                # Order the scored count and drain cluster writes with one fence.
                fp8.fence_gpu()
                if group == 0 and scan.local_tidx == 0:
                    fp8.red_add_global(
                        self._state_addr(scan.states_base, Int32(0)) + 8, 4 * single_count
                    )
            # The remaining gate and list passes only access CTA-local and
            # global data. Let the allocator retire TMEM concurrently.
            cute.arch.cluster_arrive_relaxed()
            single_length = cute.arch.shuffle_sync(scan.lens0, 0)
            if scan.cluster == 0 and scan.cta == 0:
                single_rank = self._gate_rank(single_length)
                if single_rank > 0:
                    self._scan_gate(
                        scan,
                        Int32(0),
                        group,
                        single_rank,
                        self._n_steps(single_length),
                        single_length,
                    )
            for start in cutlass.range(0, scan.p1 - scan.p0, self.list_stash_tiles, unroll=1):
                single_count = cutlass.min(scan.p1 - scan.p0 - start, self.list_stash_tiles)
                self._scan_list_slice(scan, Int32(0), scan.off0 + start, single_count, start, group)
            return
        while done == 0:
            cute.arch.mbarrier_wait(scan.w_full + slot.index, slot.phase)
            kind = item[4, slot.index]
            row = item[0, slot.index]
            begin = item[1, slot.index]
            count = item[2, slot.index]
            length = item[3, slot.index]
            if kind == self.ITEM_CLOSE:
                done = Int32(1)
            else:
                if kind == self.ITEM_MAIN:
                    if cutlass.const_expr(self.cfg.scan_qn == 4):
                        if cutlass.const_expr(not self.cfg.batch_q4):
                            thread = (2 * group + scan.cta) * 128 + scan.local_tidx
                            self._pad_lists(
                                scan, row, length, begin, count, thread, self.cfg.scan_groups * 256
                            )
                        j0 = group - (steps * self.parts) % self.cfg.scan_groups
                        if j0 < 0:
                            j0 += self.cfg.scan_groups
                    else:
                        j0 = (
                            group - steps % self.cfg.scan_groups + self.cfg.scan_groups
                        ) % self.cfg.scan_groups
                    local_loop = scan.use_local
                    if cutlass.const_expr(self.scale_weights):
                        if scan.use_local:
                            cute.arch.mbarrier_wait(scan.scaled + slot.index, slot.phase)
                            local_loop = item[5, slot.index] != 0
                    if cutlass.const_expr(self.split_local) and local_loop:
                        # Bound the sample backlog before gate selection begins.
                        for lo in cutlass.range(0, count, self.sample_chunk_steps, unroll=1):
                            hi = cutlass.min(lo + self.sample_chunk_steps, count)
                            for j in cutlass.range(
                                lo * self.parts + j0,
                                hi * self.parts,
                                self.cfg.scan_groups,
                                unroll=1,
                            ):
                                self._score_tile(
                                    scan,
                                    Int32(0),
                                    steps * self.parts + j,
                                    row,
                                    length,
                                    slot.index,
                                    group,
                                    phase,
                                    local_only=True,
                                )
                                phase ^= 1
                            self._publish_local_samples(
                                scan, group, row, length, begin + lo, steps + lo, hi - lo
                            )
                    else:
                        for j in cutlass.range(
                            j0, count * self.parts, self.cfg.scan_groups, unroll=1
                        ):
                            self._score_tile(
                                scan,
                                begin + j // self.parts,
                                steps * self.parts + j,
                                row,
                                length,
                                slot.index,
                                group,
                                phase,
                            )
                            if cutlass.const_expr(self.cfg.pipeline_q4):
                                phase ^= 1
                        # Local rows that failed the weight guard use the same
                        # publication pass as the other unsplit schedules.
                        if cutlass.const_expr(
                            self.cfg.batch_q4 and (not self.split_local or self.scale_weights)
                        ):
                            if scan.use_local:
                                self._publish_local_samples(
                                    scan, group, row, length, begin, steps, count
                                )
                    if cutlass.const_expr(self.loader_pad):
                        # Match the loader's phase before any gate can admit list writers.
                        cute.arch.mbarrier_wait(scan.padded + slot.index, slot.phase)
                    if cutlass.const_expr(
                        self.sparse_local or (self.split_local and self.parallel_gates)
                    ):
                        # Four lanes record the counts of one query quartet. The final
                        # scoring warp can release eight quartets together because all
                        # scoring items precede the gate and list phases.
                        lane = cute.arch.lane_idx()
                        writer = group == 2 and scan.local_tidx // 32 == 3
                        if writer and lane // 4 == pending:
                            pending_row = row * 4 + lane % 4
                            pending_steps = count * 4
                        pending += 1
                        if pending == 8 or steps + count == scan.p1 - scan.p0:
                            cute.arch.barrier(
                                barrier_id=self.gate_barrier_id, number_of_threads=384
                            )
                            if writer and lane < 4 * pending:
                                fp8.red_add_release_global(
                                    self._state_addr(scan.states_base, pending_row) + 8,
                                    pending_steps,
                                )
                            pending = Int32(0)
                    else:
                        self._count_scored(scan, group, row, count, Int32(0))
                    steps += count
                    if cutlass.const_expr(self.early_short_fence):
                        # The private list storage does not reuse the K ring.
                        if scan.short[0] and steps == scan.p1 - scan.p0:
                            fp8.fence_acq_rel_cluster()
                elif kind == self.ITEM_GATE:
                    if cutlass.const_expr(self.fence_before_gate):
                        fp8.fence_acq_rel_cluster()
                    if cutlass.const_expr(self.four_gates):
                        self._four_gates(scan, group)
                    elif cutlass.const_expr(self.parallel_gates):
                        self._parallel_gates(scan, group)
                    elif row >= 0:
                        if cutlass.const_expr(self.split_local and self.cfg.locality_gates):
                            # Warp zero can poll the growing histogram while
                            # the other warps wait for the scored count.
                            selector = fp8._V2Scan(self.cfg)
                            selector.early_list = True
                            selector._scan_gate(scan, row, group, begin, count, length)
                        else:
                            self._scan_gate(scan, row, group, begin, count, length)
                elif kind == self.ITEM_LIST:
                    if cutlass.const_expr(self.early_short_fence):
                        if not scan.short[0]:
                            fp8.fence_acq_rel_cluster()
                    elif cutlass.const_expr(not self.fence_before_gate):
                        fp8.fence_acq_rel_cluster()
                    self._scan_list_slice(scan, row, begin, count, length, group)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(scan.w_empty + slot.index)
                slot.advance()

    @cute.jit
    def _list_bits(self, words: list[Int32], gate: Int32) -> Int32:
        """Pack four pairs of FP16 comparison results into one byte."""
        if cutlass.const_expr(self.split_local and self.cfg.wide_list):
            # Multiplication by -65537 turns each true half (0xffff) into
            # one without carries across halves, modulo 2**32. The factors of
            # four leave even positions for the low keys and odd for the high.
            packed = Int32(0)
            for i in cutlass.range_constexpr(4):
                packed += _mask_pair(words[i], gate) * (-65537 << (2 * i))
            return (packed | packed >> 15) & Int32(255)
        if cutlass.const_expr(
            (self.split_local and self.cfg.pair_rows) or self.short_stream or self.single_query
        ):
            # True is 0x3c00 in each half. Take distinct bits for neighboring
            # keys, align the two nibbles, then fold the upper half onto the lower.
            x = [fp8.hset2_ge(words[j], gate) for j in range(4)]
            lo = x[0] & Int32(0x08000400) | x[1] & Int32(0x20001000)
            hi = x[2] & Int32(0x08000400) | x[3] & Int32(0x20001000)
            both = (lo >> 4) | hi
            return ((both >> 16 | both) >> 6) & Int32(255)
        return fp8._V2Scan._list_bits(self, words, gate)

    @cute.jit
    def _emit_bits(
        self, list_addr: Int64, slot: Int32, first_id: Int32, bits: Int32, ab: Int32
    ) -> None:
        """Emit the first two hits without a loop when few keys meet the gate."""
        if cutlass.const_expr(self.sparse_local or self.single_query):
            for i in cutlass.range_constexpr(2):
                e = fp8.bfind_u32(bits)
                if bits != 0 and slot + i < self.list_cap:
                    fp8.st_global_i32(list_addr + Int64(slot + i) * 4, first_id + e)
                bits = bits & ~(Int32(1) << (e & Int32(7)))
            slot += 2
            while bits != 0:
                e = fp8.bfind_u32(bits)
                bits = bits ^ Int32(1) << e
                if slot < self.list_cap:
                    fp8.st_global_i32(list_addr + Int64(slot) * 4, first_id + e)
                slot += 1
        else:
            fp8._V2Scan._emit_bits(self, list_addr, slot, first_id, bits, ab)

    @cute.jit
    def _publish_local_samples(
        self,
        scan: SimpleNamespace,
        group: Int32,
        row: Int32,
        length: Int32,
        begin: Int32,
        steps: Int32,
        count: Int32,
    ) -> None:
        """Publish 16 samples per query and CTA tile across all scoring warps."""
        threads = 128 * self.cfg.scan_groups
        cute.arch.barrier(barrier_id=self.gate_barrier_id, number_of_threads=threads)
        tid = group * 128 + scan.local_tidx
        policy = fp8.l2_evict_last_policy()
        for i in cutlass.range(tid, count * 64, threads, unroll=1):
            q = i // 16 % 4
            key = 64 + i % 16
            offset = ((steps * 4 + i // 16) * self.scan_tile + key) * 2
            bits = fp8.ld_shared_u16(scan.local_base + offset)
            pos = (2 * (begin + i // 64) + scan.cta) * self.scan_tile + key
            qrow = row * 4 + q
            keep = pos < length - (3 - q)
            if keep:
                addr = scan.scores_base + (Int64(qrow) * scan.scores_stride + pos) * 2
                fp8.st_global_u16_policy(addr, bits, policy)
            self._add_sample(scan, row, q, qrow, length, bits, keep)

    @cute.jit
    def _score_tile(
        self,
        scan: SimpleNamespace,
        step: Int32,
        s: Int32,
        row: Int32,
        length: Int32,
        wslot: Int32,
        group: Int32,
        phase: Int32,
        local_only: cutlass.Constexpr = False,
    ) -> None:
        if cutlass.const_expr(self.cfg.pipeline_q4):
            # Each group reads one fixed accumulator slot for the whole scan.
            slot = group
            part = s & (self.parts - 1)
        else:
            slot = s % self.cfg.scan_acc_stages
            phase = s // self.scan_ready_stages % 2
            part = s % self.parts
        tile = 2 * step + scan.cta
        first = row * self.cfg.scan_qn
        if cutlass.const_expr(self.cfg.scan_qn != 4 and not self.loader_pad):
            # Each CTA clears a disjoint stripe before publishing its scored count.
            # A query without a gate keeps every key, so its active prefix must
            # remain untouched by other CTAs that can already be emitting IDs.
            nsteps = self._n_steps(length)
            stride = 2 if self.cfg.pair_rows else 1
            for qi in cutlass.range_constexpr(0, self.cfg.scan_qn, stride * self.parts):
                q = qi + part * stride
                dst = self._list_addr(scan.lists_base, first + q)
                keys = length - (self.cfg.scan_qn - q - stride)
                start = Int32(0)
                if not self._has_sample_gate(keys):
                    start = cutlass.min(cutlass.max(keys, 0), self.list_cap)
                if scan.local_tidx < ((-start) & 3) and tile == 0:
                    fp8.st_global_i32(dst + Int64(start + scan.local_tidx) * 4, Int32(-1))
                for v in cutlass.range(
                    tile * 128 + scan.local_tidx + (start + 3) // 4,
                    self.list_cap // 4,
                    nsteps * 256,
                    unroll=1,
                ):
                    _pad_vector(dst + Int64(v) * 16)

        cute.arch.mbarrier_wait(scan.acc_full + slot, phase)
        mma = self._score_mma(scan)
        shape = mma.partition_shape_C(self.mma_shape[:2])
        fake = mma.make_fragment_C(cute.append(shape, self.cfg.scan_acc_stages))
        accum = cute.make_tensor(scan.tmem32, fake.layout)
        # A 32-column load leaves room for another in flight during reduction.
        width = 32
        epi = (self.scan_tile, width)
        atom = sm100_utils.get_tmem_load_op(
            (*epi, self.index_dim), utils.LayoutEnum.ROW_MAJOR, Float32, Float32, epi, True
        )
        acc = accum[None, None, None, slot][(None, None), 0, 0]
        parts = cute.flat_divide(acc, epi)
        tc = tcgen05.make_tmem_copy(atom, parts[None, None, 0, 0])
        thread = tc.get_slice(scan.local_tidx)
        src = thread.partition_S(parts)
        coords = thread.partition_D(cute.make_identity_tensor(epi))
        key = coords[0][0]
        pos = tile * self.scan_tile + key
        policy = fp8.l2_evict_last_policy()
        addr = scan.scores_base + (Int64(first) * scan.scores_stride + pos) * 2
        regs = [cute.make_fragment_like(coords, Float32) for _ in range(self.mma_cols // width)]
        if cutlass.const_expr(self.cfg.pipeline_q4 or self.short_stream):
            cute.copy(tc, src[None, None, None, 0, 0], regs[0])
        tile_data = SimpleNamespace(
            step=s,
            slot=slot,
            part=part,
            wslot=wslot,
            tc=tc,
            src=src,
            regs=regs,
            row=row,
            length=length,
            addr=addr,
            key=key,
            pos=pos,
            policy=policy,
        )
        if cutlass.const_expr(local_only and self.guard_keys):
            # The MMA completion also orders the K flag. Overlap its shared
            # load with the first TMEM load before choosing the reduction.
            risky = fp8.ld_shared_i32(scan.key_flags + (s >> 1) * 4)
            if risky == 0:
                self._reduce_tile(scan, tile_data, local_only)
            else:
                self._reduce_tile(scan, tile_data, local_only, restore=True)
        else:
            self._reduce_tile(scan, tile_data, local_only)

    @cute.jit
    def _reduce_tile(
        self,
        scan: SimpleNamespace,
        tile: SimpleNamespace,
        local_only: cutlass.Constexpr,
        restore: cutlass.Constexpr = False,
    ) -> None:
        """Reduce the original dot products in order, restoring weights on high-exponent K tiles."""
        s, slot, part, wslot = tile.step, tile.slot, tile.part, tile.wslot
        tc, src, regs = tile.tc, tile.src, tile.regs
        row, length, addr = tile.row, tile.length, tile.addr
        key, pos, policy = tile.key, tile.pos, tile.policy
        width = 32
        packed = []
        for qi in cutlass.range_constexpr(self.cfg.scan_qn // self.parts):
            q = qi * self.parts + part
            ps = [Float32(0.0) for _ in range(4)]
            for h0 in cutlass.range_constexpr(0, self.cfg.index_heads, width):
                base = qi * self.cfg.index_heads + h0
                w = q * self.cfg.index_heads + h0
                chunk = base // width
                if cutlass.const_expr(not self.cfg.pipeline_q4 and not self.short_stream):
                    cute.copy(tc, src[None, None, None, 0, chunk], regs[chunk])
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(base + width == self.mma_cols):
                    self._release_acc(scan, slot)
                elif cutlass.const_expr(self.cfg.pipeline_q4 or self.short_stream):
                    cute.copy(tc, src[None, None, None, 0, chunk + 1], regs[chunk + 1])
                vec = regs[chunk].load()
                for h in cutlass.range_constexpr(0, width, 2):
                    weights = Float32(scan.sIW[w + h, wslot]), Float32(scan.sIW[w + h + 1, wslot])
                    scaled = (
                        local_only and self.scale_weights and h % 8 < self.scaled_heads_per_eight
                    )
                    if cutlass.const_expr(scaled and not restore):
                        x, y = cute.arch.add_packed_f32x2(
                            (vec[h], vec[h + 1]), (abs(vec[h]), abs(vec[h + 1])), rnd="rn"
                        )
                    else:
                        x = cutlass.max(vec[h], Float32(0.0))
                        y = cutlass.max(vec[h + 1], Float32(0.0))
                    if cutlass.const_expr(scaled and restore):
                        weights = cute.arch.mul_packed_f32x2(
                            weights, (Float32(2.0), Float32(2.0)), rnd="rn"
                        )
                    j = h % 4
                    ps[j], ps[j + 1] = cute.arch.fma_packed_f32x2(
                        (x, y), weights, (ps[j], ps[j + 1]), rnd="rn"
                    )
            score = (ps[0] + ps[1]) + (ps[2] + ps[3])
            if cutlass.const_expr(self.split_local):
                if cutlass.const_expr(qi % 2 == 0):
                    first_score = score
                else:
                    pair = _round_pair(first_score, score)
                    packed.extend([pair, pair >> 16])
            else:
                if cutlass.const_expr(self.short_stream):
                    bits = _round_pair(score, Float32(0.0))
                else:
                    score = cutlass.max(cutlass.min(score, Float32(65504.0)), Float32(-65504.0))
                    bits = pack_f16x2(Float16(score), Float16(0.0))
                if cutlass.const_expr(self.cfg.batch_q4):
                    packed.append(bits)
                else:
                    self._store_score(
                        scan, row, q, s // self.parts, addr, key, pos, length, bits, policy
                    )
        if cutlass.const_expr(self.cfg.batch_q4):
            local_step = s >> 1 if self.parts == 2 else s
            if cutlass.const_expr(local_only):
                # The two-slice layout interleaves (Q0, Q2) with (Q1, Q3).
                # A single slice holds all four queries in row order.
                offset = (local_step * 4 + part) * self.scan_tile + key
                for i in cutlass.range_constexpr(4 // self.parts):
                    fp8.st_shared_u16(
                        scan.local_base + offset * 2 + i * self.parts * 2 * self.scan_tile,
                        packed[i],
                    )
            else:
                self._store_part(
                    scan, row, part, local_step, addr, key, pos, length, packed, policy
                )

    @cute.jit
    def _store_part(
        self,
        scan: SimpleNamespace,
        row: Int32,
        part: Int32,
        step: Int32,
        addr: Int64,
        key: Int32,
        pos: Int32,
        length: Int32,
        bits: list[Int32],
        policy: Int64,
    ) -> None:
        """Publish the scores for one MMA slice after releasing its TMEM slot."""
        if scan.use_local:
            for i in cutlass.range_constexpr(4 // self.parts):
                q = i * self.parts + part
                index = (step * 4 + q) * self.scan_tile + key
                fp8.st_shared_u16(scan.local_base + index * 2, bits[i])
        else:
            for i in cutlass.range_constexpr(4 // self.parts):
                q = i * self.parts + part
                if pos < length - (3 - q):
                    fp8.st_global_u16_policy(addr + scan.scores_stride * (2 * q), bits[i], policy)

            if cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 == 2:
                for i in cutlass.range_constexpr(4 // self.parts):
                    q = i * self.parts + part
                    sample = pos < length - (3 - q) and key < 80
                    self._add_sample(scan, row, q, 4 * row + q, length, bits[i], sample)

    @cute.jit
    def _publish_step(
        self, scan: SimpleNamespace, plan: Optional[cute.Tensor], rows: Optional[cute.Tensor]
    ) -> None:
        """Publish the scan plan even if the caller supplied expanded MTP lengths."""
        lane = cute.arch.lane_idx()
        cluster = scan.cluster
        if cutlass.const_expr(self.cfg.prepare_step and self.cfg.rows_per_request > 1):
            first = 32 * (2 * cluster + scan.cta) + lane
            for row in cutlass.range(first, scan.batch, 64 * scan.clusters, unroll=1):
                rows[row] = self._row_len(scan.mCtxLens, row)
        if cutlass.const_expr(self.cfg.cache_plan):
            if scan.cta == 0:
                if lane == 0:
                    plan[cluster, 0] = scan.row0
                    plan[cluster, 1] = scan.off0
                    plan[cluster, 2] = scan.p0
                    plan[cluster, 3] = scan.p1
                plan[cluster, 4 + lane] = scan.lens0
                live = Int32(0)
                for r in cutlass.range(lane, scan.srows, 32, unroll=1):
                    live += self._scan_len(scan.mCtxLens, r)
                for i in cutlass.range_constexpr(5):
                    live += cute.arch.shuffle_sync_bfly(live, offset=1 << i)
                if lane == 0:
                    plan[cluster, PLAN_LIVE_KEYS] = live
            # Match the precomputed plan, including padding beyond a short first item.
            r = cutlass.min(scan.row0, scan.srows - 1)
            length = cute.arch.shuffle_sync(scan.lens0, 0)
            last = cutlass.max((length - 1) // self.cfg.page_size, 0)
            ppt = self.idx_pages_per_tile
            for j in cutlass.range_constexpr(0, PLAN_BLOCKS, 32):
                i = j + lane
                page = (2 * (scan.off0 + i // ppt) + scan.cta) * ppt + i % ppt
                block = Int32(0)
                if scan.row0 < scan.srows:
                    block = scan.mIdxBT[self._scan_request(r), cutlass.min(page, last)]
                plan[cluster, PLAN_BLOCK_IDS + scan.cta * PLAN_BLOCKS + i] = block


class FloodgateScanFP4Runner(fp8.FloodgateScanRunner):
    """Run block-scaled K1 with the same plan and selection buffers as FP8 K1."""

    kernel_cache: dict[fp8._ScanConfig, Callable[..., None]] = {}
    _consts: dict[tuple, torch.Tensor] = {}

    @staticmethod
    def clear_states(states: torch.Tensor, *, stream: cuda.CUstream | None = None) -> None:
        """Zero a contiguous INT32 state slot or ring with a graph-capturable memset."""
        assert states.dtype == torch.int32 and states.is_contiguous()
        if states.is_cuda:
            if stream is None:
                stream = cuda.CUstream(torch.cuda.current_stream(states.device).cuda_stream)
            (status,) = cuda.cuMemsetD32Async(states.data_ptr(), 0, states.numel(), stream)
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"Failed to clear Floodgate states ({status})")
        else:
            states.zero_()

    @classmethod
    def _row_buffer(
        cls, name: str, t: int, tail: tuple, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        # Every live score is overwritten. Avoid a fill kernel on the first scan.
        rows = 1 << (t - 1).bit_length()
        key = (name, rows, tail, dtype, device)
        if key not in cls._consts:
            cls._consts[key] = torch.empty((rows,) + tail, dtype=dtype, device=device)
        return cls._consts[key][:t]

    @classmethod
    def run(
        cls,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        mla_block_table: torch.Tensor,
        idx_q: torch.Tensor,
        idx_w: torch.Tensor,
        gates: torch.Tensor | None,
        idx_kv: torch.Tensor,
        idx_block_table: torch.Tensor,
        ctx_lens: torch.Tensor,
        out: torch.Tensor,
        softmax_scale: float,
        k_cap: int,
        output_scale: float = 1.0,
        lists: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
        *,
        idx_q_scale: torch.Tensor,
        sf_format: Literal["mxfp4", "nvfp4"] = "mxfp4",
        sample_stride: int = 8,
        sample_block: int = 16,
        sample_z: float = 0.0,
        topk: int = 2048,
        max_clusters: int | None = None,
        mla_block_scale: int = 1,
        mla_block_offset: int = 0,
        rows_per_request: int = 1,
        scan_rows: int = 0,
        scan_plan_cache: dict | None = None,
        states_cleared: bool = False,
        score_short_rows: bool = False,
        clear_states: torch.Tensor | None = None,
        request_lens: torch.Tensor | None = None,
        pair_rows: bool | None = None,
        pdl: bool = False,
        max_row_len: int | None = None,
        local_scores: bool | None = None,
        scan_stages: int | None = None,
        scan_groups: int | None = None,
        scan_acc_stages: int | None = None,
        chunk_steps: int = 16,
        **_legacy,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return INT32 global MLA row IDs [T, k_cap] and selection states [T, 288].

        The packed E2M1 query idx_q is [T, H, 64] uint8 or int8. For MXFP4,
        idx_q_scale is [T, H, 1] int32 holding four UE8M0 bytes per head. NVFP4
        accepts [T, H, 8] uint8 or float8_e4m3fn, or its [T, H, 2] int32 view.
        Each uint8 idx_kv page stores all packed keys followed by all scale bytes,
        with shape [blocks, page, 1, 68] for MXFP4 or [blocks, page, 1, 72] for
        NVFP4. Pages may be interleaved across layers. The [T, H] FP32, BF16
        or FP16 idx_w includes the model's scaling.

        Both INT32 block tables are indexed by request. Share scan_plan_cache
        across selecting layers within one step. The first layer can pass INT32
        request_lens [requests] to populate the causal ctx_lens [T] and refresh
        the plan in K1. Without request_lens, K1 builds a missing plan from
        ctx_lens. Pass the zeroed active states with states_cleared=True and a
        different retired clear_states [T, 288] to clear the retired slot in K1.

        With pair_rows the even row owns a double-capacity list with membership
        in bits 29 and 30. Word zero holds the count before truncation to list
        capacity. Unused slots contain -1. Disable local_scores to inspect all
        scored positions. Attention-only arguments are accepted for compatibility
        with FP8 K1.
        """
        t, h, _ = q.shape
        page = idx_kv.shape[1]
        heads = idx_q.shape[1]
        if sf_format not in ("mxfp4", "nvfp4"):
            raise ValueError(f"Unsupported FP4 scale format {sf_format!r}")
        sf_bytes = 4 if sf_format == "mxfp4" else 8
        if idx_q_scale.dtype == torch.int32:
            scale_width = sf_bytes // 4
        elif sf_format == "nvfp4" and idx_q_scale.dtype in (torch.uint8, torch.float8_e4m3fn):
            scale_width = sf_bytes
        else:
            raise ValueError(f"Invalid {sf_format} query scale dtype {idx_q_scale.dtype}")
        if idx_q_scale.shape != (t, heads, scale_width):
            raise ValueError(
                f"Expected {sf_format} query scales of shape {(t, heads, scale_width)}"
            )
        if heads not in (32, 64) or idx_q.shape != (t, heads, 64):
            raise ValueError("Expected packed FP4 queries [T, 32 or 64, 64]")
        if idx_q.dtype not in (torch.uint8, torch.int8):
            raise ValueError("Expected packed uint8 or int8 queries")
        if idx_kv.shape[1:] != (page, 1, 64 + sf_bytes) or idx_kv.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 {sf_format} cache pages with {64 + sf_bytes} B/key")
        if idx_w.shape != (t, heads) or idx_w.dtype not in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError("Expected [T, H] FP32, BF16 or FP16 indexer weights")
        if page not in (32, 64, 128) or sample_stride not in (4, 8) or sample_block not in (1, 16):
            raise ValueError("Expected 32/64/128-key pages and sample stride 4/8, block 1/16")
        scan_qn = cls.scan_query_rows(rows_per_request, scan_rows, sample_stride)
        if rows_per_request not in (1, 4) or scan_qn not in (1, 2, 4) or rows_per_request % scan_qn:
            raise ValueError(
                "Expected one or four causal rows grouped into one, two or four queries"
            )
        if pair_rows is None:
            pair_rows = cls.default_pair_rows(h, rows_per_request, scan_rows, sample_stride, t)
        if pair_rows and (scan_qn == 1 or h != 64):
            raise ValueError("Paired lists require a two- or four-query scan with 64 MLA heads")
        if not 1 <= chunk_steps <= PLAN_BLOCKS // (128 // page):
            raise ValueError("The page IDs for a scan chunk must fit in the plan")
        if topk <= 0:
            raise ValueError("Expected a positive topk")
        if t <= 0 or t % rows_per_request or k_cap <= 0 or k_cap % 4:
            raise ValueError("Expected whole requests and a positive, 16-byte aligned list stride")
        requests = t // rows_per_request
        for operand in (idx_q, idx_q_scale, idx_w):
            assert operand.device == q.device and operand.data_ptr() % 16 == 0
            assert operand.is_contiguous()
        # V1 interleaves the indexer layers within each physical block.
        assert idx_kv.device == q.device and idx_kv.data_ptr() % 16 == 0
        assert idx_kv.stride(0) % 16 == 0 and idx_kv.stride(1) == 64 + sf_bytes
        assert idx_kv.stride(-1) == 1
        for table in (idx_block_table, mla_block_table):
            assert table.ndim == 2 and table.shape[0] >= requests and table.stride(1) == 1
            assert table.dtype == torch.int32 and table.device == q.device
        assert ctx_lens.shape == (t,) and ctx_lens.dtype == torch.int32
        assert ctx_lens.device == q.device and ctx_lens.is_contiguous()
        prepare_step = request_lens is not None
        if request_lens is not None:
            assert request_lens.shape == (requests,) and request_lens.dtype == torch.int32
            assert request_lens.is_contiguous() and request_lens.device == q.device
            assert rows_per_request > 1 or request_lens.data_ptr() == ctx_lens.data_ptr()

        clusters = max_clusters or cls.cta_pairs()
        direct_limit = 0 if score_short_rows else topk
        plan = None
        plan_given = False
        if scan_plan_cache is not None:
            cached = len(scan_plan_cache)
            # Only allocate on a miss. K1 computes the plan even when the caller
            # already supplies expanded causal lengths.
            plan = cls._planned(
                scan_plan_cache,
                ctx_lens,
                t,
                scan_qn,
                clusters,
                idx_block_table,
                rows_per_request,
                page,
                prepare_step=True,
                direct_limit=direct_limit,
            )
            plan_given = not prepare_step and len(scan_plan_cache) == cached

        scan_cols = scan_qn * heads
        # A single 32-head query needs less K lookahead and polls the gate more often.
        narrow_single = t == 1 and heads == 32
        if scan_groups is None:
            scan_groups = scan_acc_stages if scan_acc_stages is not None else 3
        if scan_stages is None:
            scan_stages = 12 if scan_qn == 4 else 9
            if narrow_single:
                scan_stages = 6
        if scan_groups not in (2, 3) or scan_stages <= 0:
            raise ValueError("Expected 2 or 3 scan groups and a positive K ring depth")
        acc_stages = scan_groups if scan_acc_stages is None else scan_acc_stages
        if acc_stages != scan_groups:
            raise ValueError("Each scan group requires its own accumulator stage")
        if local_scores is None:
            local_scores = bool(fp8._option("TRTLLM_FLOODGATE_LOCAL_SCORES", 1, (0, 1)))
        longest = max_row_len or idx_block_table.shape[1] * page
        scan_count = t // scan_qn
        slice_tiles = (scan_count * ((longest + 255) // 256) + clusters - 1) // clusters
        list_window = slice_tiles > fp8.LIST_WINDOW_FROM_TILES
        streaming = (
            scan_qn == rows_per_request and requests * longest >= fp8.SCAN_EVICT_FIRST_MIN_KEYS
        )
        unpaired_q4 = scan_qn == 4 and not pair_rows
        short_steps = 0
        wide_list = t >= 128 and list_window and not pair_rows
        # Private short lists can use the wide emitter with one central gate per CTA.
        wide_short = wide_list and heads == 32 and plan_given and t <= 2 * clusters
        if rows_per_request == 1 and local_scores and (t <= 32 or wide_short):
            short_steps = (
                _V2ScanFP4.SHORT_LIST_MAX_STEPS if t == 1 else _V2ScanFP4.SHORT_LIST_CAPACITY
            )
        if short_steps and streaming and not list_window and plan_given:
            wide_list = True
        # Computing the plan in the kernel leaves too few registers for
        # parallel gates with 32 index heads or paired lists. Short lists use
        # the same shared memory as the additional gate histograms.
        parallel_gates = (scan_qn == 4 and (plan_given or (heads == 64 and not pair_rows))) or (
            rows_per_request == 1 and plan_given and local_scores and not short_steps
        )
        config = _ScanFP4Config(
            sf_format=sf_format,
            parallel_gates=parallel_gates and t > 2 * clusters and scan_groups == 3,
            # Beyond three queries per CTA, schedule all four gates together.
            four_gates=t > 6 * clusters and plan_given,
            max_active_clusters=clusters,
            k_cap=k_cap,
            page_size=page,
            index_heads=heads,
            num_heads=h,
            rows_per_request=rows_per_request,
            scan_qn=scan_qn,
            pair_rows=pair_rows,
            inline_rescale=False,
            has_clear_states=clear_states is not None,
            weight_dtype=idx_w.dtype,
            vector_q=False,
            q_lead=1,
            w_lead=0,
            sample_stride=sample_stride,
            sample_block=sample_block,
            sample_z=fp8.snap_gate_z(sample_z),
            topk=topk,
            direct_limit=direct_limit,
            single_scan=t == scan_qn,
            wide_tail=False,
            scan_ring_stages=scan_stages,
            scan_acc_stages=acc_stages,
            chunk_steps=chunk_steps,
            scan_groups=scan_groups,
            scan_loader_ptx=True,
            local_scores=local_scores,
            warp_gate=True,
            aggregate_scored=True,
            batch_q4=scan_qn == 4 and local_scores and sample_stride == 8 and sample_block == 16,
            pipeline_q4=scan_qn == 4,
            # Every scoring group owns an accumulator, so the common loader
            # can keep Q, W and SFB live across all chunks of the same row.
            logical_q4=True,
            stagger_q4=False,
            locality_gates=unpaired_q4 and t <= 2 * clusters,
            packed_q4=unpaired_q4,
            striped_q4=unpaired_q4,
            list_coalesce=False,
            umma_ptx=False,
            scan_evict_first=streaming,
            scan_evict_min_keys=fp8.SCAN_EVICT_FIRST_MIN_KEYS if streaming else 0,
            prepare_step=prepare_step,
            cache_plan=plan is not None,
            scan_plan_given=plan_given,
            scan_plan_regs=scan_qn == 4
            and heads == 64
            and scan_count >= fp8._V2Scan.SCAN_PLAN_REGS_FROM
            and not prepare_step
            and plan is None,
            sample_lane_adds=scan_qn == 4
            or scan_count * sample_stride >= fp8.SAMPLE_LANE_ADDS_FROM,
            smem_sample_hist=False,
            smem_hist_samples=fp8.SMEM_SAMPLE_HIST_FROM_SAMPLES,
            short_list_steps=short_steps,
            owner_gate=t == 1,
            list_ns=32 if narrow_single else 64,
            retire="early_publish" if short_steps else "stock",
            list_gates=False,
            dist_gates=False,
            list_window=list_window,
            wide_list=wide_list,
            pdl=pdl,
            fuse_rope=False,
            rope_latent=False,
            rope_qkv=False,
        )

        if lists is None:
            lists = torch.empty((t, k_cap), dtype=torch.int32, device=q.device)
        if states is None:
            states = torch.empty((t, fp8.STATE_WORDS), dtype=torch.int32, device=q.device)
            states_cleared = False
        assert lists.shape == (t, k_cap) and states.shape == (t, fp8.STATE_WORDS)
        for buffer in (lists, states, clear_states):
            if buffer is not None:
                assert buffer.dtype == torch.int32 and buffer.device == q.device
                assert buffer.is_contiguous() and buffer.data_ptr() % 16 == 0
        if clear_states is not None:
            assert clear_states.shape == states.shape
            assert abs(clear_states.data_ptr() - states.data_ptr()) >= states.nbytes
        scores = cls.scores_buffer(
            t, idx_block_table.shape[1] * page, q.device, sample_stride, sample_block
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if not states_cleared:
            # Standalone or single-selector calls have no predecessor to clear their slot.
            cls.clear_states(states, stream=stream)

        # All layout transforms are views, including int8 from fused_cat_fp4.
        idx_kv2 = idx_kv.view(idx_kv.shape[0], -1)
        idx_q3 = idx_q.view(torch.uint8).view(scan_count, scan_cols, 64).permute(1, 2, 0)
        idx_w2 = idx_w.view(scan_count, scan_cols).t()
        scales = idx_q_scale.view(torch.int32).view(scan_count, -1).t()
        kernel = cls.kernel_cache.get(config)
        if kernel is None:

            def dyn(x: torch.Tensor, lead: int, align: int = 16) -> cute.Tensor:
                return cute.runtime.from_dlpack(x, assumed_align=align).mark_layout_dynamic(
                    leading_dim=lead
                )

            kernel = cute.compile(
                _V2ScanFP4(config),
                dyn(idx_kv2, 1),
                dyn(idx_q3, 1),
                dyn(idx_w2, 0),
                dyn(idx_block_table, 1, 4),
                dyn(mla_block_table, 1, 4),
                dyn(ctx_lens, 0, 4),
                dyn(request_lens, 0, 4) if request_lens is not None else None,
                dyn(plan, 1, 4) if plan is not None else None,
                dyn(lists, 1),
                dyn(states, 1),
                dyn(clear_states, 1) if clear_states is not None else None,
                dyn(scores, 1),
                Int32(mla_block_scale),
                Int32(mla_block_offset),
                dyn(scales, 0),
                stream,
                options="--opt-level 2",
            )
            cls.kernel_cache[config] = kernel
        kernel(
            idx_kv2,
            idx_q3,
            idx_w2,
            idx_block_table,
            mla_block_table,
            ctx_lens,
            request_lens,
            plan,
            lists,
            states,
            clear_states,
            scores,
            mla_block_scale,
            mla_block_offset,
            scales,
            stream,
        )
        return lists, states
