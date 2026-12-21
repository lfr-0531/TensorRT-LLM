# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared launch limits and scratch layout for the FP8 scan and sparse MLA."""

import cuda.bindings.driver as cuda
import cutlass.utils
import torch

STATE_WORDS = 32 + 256


class SparseMlaRunner:
    """A two-CTA cluster occupies two SMs for the lifetime of its work loop."""

    _max_clusters: dict[tuple[int, int], int] = {}
    _consts: dict[tuple, torch.Tensor] = {}

    @classmethod
    def cta_pairs(cls, device: torch.device | None = None) -> int:
        """Return the resident cluster limit for the device and current SM partition."""
        stream = torch.cuda.current_stream(device)
        index = stream.device.index
        key = (index, stream.cuda_stream)
        if key not in cls._max_clusters:
            with torch.cuda.device(index):
                cls._max_clusters[key] = cutlass.utils.HardwareInfo(index).get_max_active_clusters(
                    2, cuda.CUstream(stream.cuda_stream)
                )
        return cls._max_clusters[key]

    @classmethod
    def _clusters(cls, device: torch.device, requested: int | None) -> int:
        limit = cls.cta_pairs(device)
        clusters = limit if requested is None else requested
        if not isinstance(clusters, int) or not 1 <= clusters <= limit:
            raise ValueError(f"max_clusters must be between 1 and {limit} on {device}")
        return clusters

    @staticmethod
    def scratch(t: int, k_cap: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate INT32 indices [T, k_cap] and row states [T, STATE_WORDS]."""
        return (
            torch.empty(t, k_cap, dtype=torch.int32, device=device),
            torch.empty(t, STATE_WORDS, dtype=torch.int32, device=device),
        )

    @staticmethod
    def _check_scratch(
        tensor: torch.Tensor, name: str, rows: int, width: int, device: torch.device
    ) -> None:
        if (
            tensor.shape != (rows, width)
            or tensor.device != device
            or tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                f"{name} must be a 16-byte aligned contiguous INT32 [{rows}, {width}] on {device}"
            )

    @classmethod
    def _buffer(
        cls, key: tuple, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        # During capture the graph pool owns the allocation, even after eager warmup.
        if device.type == "cuda":
            if torch.cuda.is_current_stream_capturing():
                return torch.empty(shape, dtype=dtype, device=device)
            key = (*key, torch.cuda.current_stream(device).cuda_stream)
        if key not in cls._consts:
            cls._consts[key] = torch.empty(shape, dtype=dtype, device=device)
        return cls._consts[key]

    @classmethod
    def _row_buffer(
        cls, name: str, t: int, tail: tuple, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        rows = 1 << (t - 1).bit_length()
        key = (name, rows, tail, dtype, device)
        return cls._buffer(key, (rows,) + tail, dtype, device)[:t]
