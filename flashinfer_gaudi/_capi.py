# SPDX-License-Identifier: Apache-2.0
"""Thin ctypes FFI binding to libflashinfer_gaudi.so (zero Python.h / pybind11 / torch)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

FIG_OK = 0
FIG_ERR_INVALID_ARG = -1
FIG_ERR_RUNTIME = -2
FIG_ERR_UNSUPPORTED = -3

FIG_KV_NHD = 0
FIG_KV_HND = 1


class FigPlanRequest(ctypes.Structure):
    _fields_ = [
        ("qo_indptr", ctypes.POINTER(ctypes.c_int32)),
        ("paged_kv_indptr", ctypes.POINTER(ctypes.c_int32)),
        ("paged_kv_indices", ctypes.POINTER(ctypes.c_int32)),
        ("paged_kv_last_page_len", ctypes.POINTER(ctypes.c_int32)),
        ("batch_size", ctypes.c_uint32),
        ("paged_kv_indices_len", ctypes.c_uint32),
        ("num_qo_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("page_size", ctypes.c_uint32),
        ("kv_layout", ctypes.c_uint32),
        ("causal", ctypes.c_uint32),
        ("window_left", ctypes.c_int32),
        ("has_sm_scale", ctypes.c_uint32),
        ("sm_scale", ctypes.c_float),
        ("logits_soft_cap", ctypes.c_float),
        ("max_num_pages", ctypes.c_uint32),
        ("tile_q", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("sram_capacity_bytes", ctypes.c_uint64),
    ]


class FigPlanSummary(ctypes.Structure):
    _fields_ = [
        ("num_requests", ctypes.c_uint32),
        ("total_q_tokens", ctypes.c_uint32),
        ("num_qo_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("page_size", ctypes.c_uint32),
        ("required_num_pages", ctypes.c_uint32),
        ("kv_layout", ctypes.c_uint32),
        ("tile_q", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("max_sram_bytes", ctypes.c_uint64),
        ("gather_index_count", ctypes.c_uint64),
        ("gather_index_bytes", ctypes.c_uint64),
        ("num_segments", ctypes.c_uint32),
        ("total_mme_ops", ctypes.c_uint64),
        ("total_tpc_ops", ctypes.c_uint64),
        ("total_virtual_sob_waits", ctypes.c_uint64),
        ("effective_sm_scale", ctypes.c_float),
    ]


_LIB: Optional[ctypes.CDLL] = None


def _find_library_path() -> Path:
    env_path = os.environ.get("FLASHINFER_GAUDI_LIB")
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise RuntimeError(f"FLASHINFER_GAUDI_LIB does not exist: {p}")
        return p

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "libflashinfer_gaudi.so",
        pkg_dir.parent / "build" / "libflashinfer_gaudi.so",
        pkg_dir.parent / "build-host" / "libflashinfer_gaudi.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise RuntimeError(
        f"libflashinfer_gaudi.so not found (searched: {searched}); "
        "build with CMake or set FLASHINFER_GAUDI_LIB"
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    pvp = ctypes.POINTER(vp)
    pi32 = ctypes.POINTER(ctypes.c_int32)
    pu32 = ctypes.POINTER(ctypes.c_uint32)
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    sz = ctypes.c_size_t
    cstr = ctypes.c_char_p

    lib.fig_has_device_support.argtypes = []
    lib.fig_has_device_support.restype = i32

    lib.fig_last_error.argtypes = []
    lib.fig_last_error.restype = cstr

    lib.fig_host_plan_create.argtypes = [
        ctypes.POINTER(FigPlanRequest),
        pvp,
        ctypes.POINTER(FigPlanSummary),
    ]
    lib.fig_host_plan_create.restype = i32

    lib.fig_host_plan_destroy.argtypes = [vp]
    lib.fig_host_plan_destroy.restype = None

    lib.fig_host_plan_copy_gather_indices.argtypes = [vp, pi32, sz]
    lib.fig_host_plan_copy_gather_indices.restype = i32

    lib.fig_host_plan_copy_q_offsets.argtypes = [vp, pu32, sz]
    lib.fig_host_plan_copy_q_offsets.restype = i32

    lib.fig_build_append_slots.argtypes = [
        u32, u32, pi32, pi32, pi32, pi32, u32, pi32, u32, u32, u32, u32, pi32,
    ]
    lib.fig_build_append_slots.restype = i32

    if lib.fig_has_device_support() == 1:
        lib.fig_context_create.argtypes = [u32, cstr, cstr, cstr, pvp]
        lib.fig_context_create.restype = i32

        lib.fig_context_destroy.argtypes = [vp]
        lib.fig_context_destroy.restype = None

        lib.fig_context_sync.argtypes = [vp]
        lib.fig_context_sync.restype = i32

        lib.fig_context_last_submit_seq.argtypes = [vp]
        lib.fig_context_last_submit_seq.restype = u64

        lib.fig_context_poll_completed_seq.argtypes = [vp]
        lib.fig_context_poll_completed_seq.restype = u64

        lib.fig_context_sram_capacity.argtypes = [vp]
        lib.fig_context_sram_capacity.restype = u64

        lib.fig_buffer_alloc.argtypes = [vp, sz, pvp]
        lib.fig_buffer_alloc.restype = i32

        lib.fig_buffer_free.argtypes = [vp]
        lib.fig_buffer_free.restype = None

        lib.fig_buffer_addr.argtypes = [vp]
        lib.fig_buffer_addr.restype = u64

        lib.fig_buffer_size.argtypes = [vp]
        lib.fig_buffer_size.restype = sz

        lib.fig_copy_h2d.argtypes = [vp, u64, vp, sz]
        lib.fig_copy_h2d.restype = i32

        lib.fig_copy_d2h.argtypes = [vp, vp, u64, sz]
        lib.fig_copy_d2h.restype = i32

        lib.fig_memset_u32.argtypes = [vp, u64, u32, sz]
        lib.fig_memset_u32.restype = i32

        lib.fig_compiled_plan_create.argtypes = [
            vp,
            ctypes.POINTER(FigPlanRequest),
            u64,
            sz,
            pvp,
            ctypes.POINTER(FigPlanSummary),
        ]
        lib.fig_compiled_plan_create.restype = i32

        lib.fig_compiled_plan_wait.argtypes = [vp]
        lib.fig_compiled_plan_wait.restype = i32

        lib.fig_compiled_plan_run.argtypes = [vp, u64, u64, u64, u64]
        lib.fig_compiled_plan_run.restype = i32

        lib.fig_compiled_plan_destroy.argtypes = [vp]
        lib.fig_compiled_plan_destroy.restype = None

        lib.fig_append_paged_kv_host_slots.argtypes = [
            vp, u64, u64, pi32, u32, u64, u64, u32, u32, u32, u32, u32,
        ]
        lib.fig_append_paged_kv_host_slots.restype = i32

        lib.fig_append_paged_kv_dev_slots.argtypes = [
            vp, u64, u64, u64, u32, u64, u64, u32, u32, u32, u32, u32,
        ]
        lib.fig_append_paged_kv_dev_slots.restype = i32


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_find_library_path()))
        _bind_signatures(lib)
        _LIB = lib
    return _LIB


def has_device_support() -> bool:
    return bool(get_lib().fig_has_device_support() == 1)


def check_status(rc: int) -> None:
    if rc == FIG_OK:
        return
    raw = get_lib().fig_last_error()
    msg = raw.decode("utf-8", errors="replace") if raw else f"FlashInferGaudi error code {rc}"
    if rc == FIG_ERR_INVALID_ARG:
        raise ValueError(msg)
    if rc == FIG_ERR_UNSUPPORTED:
        raise NotImplementedError(msg)
    raise RuntimeError(msg)
