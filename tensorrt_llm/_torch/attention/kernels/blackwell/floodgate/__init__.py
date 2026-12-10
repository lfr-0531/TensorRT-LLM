# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Floodgate Unfused V2 Blackwell decode kernels:
- Kernel 1 (scan_only): V2 1/8 sampled threshold gate + FP8 index-K scan -> variable-length global KV lists
- Kernel 2 (attend_only): variable-length FP8 sparse MLA decode attention + deferred V absorb (<=32 rows)
"""

from .scan_plan import scan_plan
from .unfused_v2_decode_fp8 import UnfusedV2DecodeRunner
from .v_absorb import VAbsorbRunner

__all__ = ["UnfusedV2DecodeRunner", "VAbsorbRunner", "scan_plan"]
