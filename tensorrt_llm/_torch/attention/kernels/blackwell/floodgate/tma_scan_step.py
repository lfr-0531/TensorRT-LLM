# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A scan step's index-K page and key-scale TMA loads as one PTX block (SM100).

``cute.copy`` with a TMA atom wraps every load in its own elected branch (ELECT, VOTE, branch,
descriptor address load, operand broadcasts): K3's scan loader spends ~107 instructions per pair
step on four loads, and its loop, not the HBM, sets the scan's rate per CTA pair (ncu, job
1184001). Here one elected thread issues all of a step's loads back to back. The TMA instruction
takes uniform operands, so the loads cannot be spread over lanes of one warp: per-lane operands
make the compiler issue them one lane at a time.
"""

from typing import Sequence

import cutlass
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import dsl_user_op

# Clearing bit 24 of a shared::cluster address selects the even (leader) CTA of a 2-CTA pair.
_CTA_GROUP_2_MBAR_MASK = 0xFEFFFFFF


def _desc_i64(tma_atom, loc, ip):
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(tma_atom._trait.value, loc=loc, ip=ip)
    desc_ptr_ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64
    )
    desc_ptr = _cute_nvgpu_ir.get_tma_desc_addr(desc_ptr_ty, exec_atom, loc=loc, ip=ip)
    return desc_ptr.toint().ir_value(loc=loc, ip=ip)


@dsl_user_op
def tma_scan_step(
    ik_atom,
    is_atom,
    ik_dsts: Sequence,
    ik_bar,
    is_dsts: Sequence,
    is_bar,
    blks: Sequence,
    skip_mask=None,
    cache_policy=None,
    *,
    loc=None,
    ip=None,
):
    """Load index-K pages ``blks`` (3D tiles ``{0, 0, blk}`` of ``ik_atom``, 2-CTA, completing on
    the leader's copy of ``ik_bar``) into ``ik_dsts`` and their key scales (2D tiles ``{0, blk}``
    of ``is_atom``) into ``is_dsts`` on ``is_bar``; with ``skip_mask``, page ``i`` is not loaded
    when bit ``i`` is set; with ``cache_policy`` (an L2 cache-policy descriptor) every load takes
    it as its L2 cache hint. Shared-memory operands are 32-bit shared-window addresses. Call from
    one (elected) thread."""
    n = len(blks)
    assert len(ik_dsts) == n and len(is_dsts) == n
    operands = [
        _desc_i64(ik_atom, loc, ip),
        _desc_i64(is_atom, loc, ip),
        (cutlass.Int32(ik_bar) & cutlass.Int32(_CTA_GROUP_2_MBAR_MASK)).ir_value(loc=loc, ip=ip),
        cutlass.Int32(is_bar).ir_value(loc=loc, ip=ip),
    ]
    operands += [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in blks]
    operands += [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in ik_dsts]
    operands += [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in is_dsts]
    if skip_mask is not None:
        operands.append(cutlass.Int32(skip_mask).ir_value(loc=loc, ip=ip))
    hint = ""
    pol = ""
    if cache_policy is not None:
        pol = f", ${len(operands)}"
        operands.append(cutlass.Int64(cache_policy).ir_value(loc=loc, ip=ip))
        hint = ".L2::cache_hint"
    lines = ["{", ".reg .b32 z;", "mov.b32 z, 0;"]
    if skip_mask is not None:
        lines += [".reg .b32 sk;", ".reg .pred ld;"]
    for i in range(n):
        blk, ikd, isd = f"${4 + i}", f"${4 + n + i}", f"${4 + 2 * n + i}"
        guard = ""
        if skip_mask is not None:
            lines.append(f"and.b32 sk, ${4 + 3 * n}, {1 << i};")
            lines.append("setp.eq.b32 ld, sk, 0;")
            guard = "@ld "
        lines.append(
            f"{guard}cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
            f".cta_group::2{hint} [{ikd}], [$0, {{z, z, {blk}}}], [$2]{pol};"
        )
        lines.append(
            f"{guard}cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
            f"{hint} [{isd}], [$1, {{z, {blk}}}], [$3]{pol};"
        )
    lines.append("}")
    llvm.inline_asm(
        None,
        operands,
        "\n".join(lines),
        ",".join(
            ["l", "l"]
            + ["r"] * (2 + 3 * n + (skip_mask is not None))
            + ["l"] * (cache_policy is not None)
        ),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


__all__ = ["tma_scan_step"]
