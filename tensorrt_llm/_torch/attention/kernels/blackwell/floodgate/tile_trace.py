# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Debug timestamps for CuTe DSL kernels: the SM clock and a plain global store."""

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def clock_lo(*, loc=None, ip=None):
    """Low 32 bits of this SM's cycle counter (``%clock``)."""
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [],
            "mov.u32 $0, %clock;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def st_global_u32(addr, val, *, loc=None, ip=None):
    """Plain 32-bit global store of ``val`` at ``addr``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.b32 [$0], $1;",
        "l, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


__all__ = ["clock_lo", "st_global_u32"]
