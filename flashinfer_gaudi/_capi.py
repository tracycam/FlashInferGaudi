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

FIG_DTYPE_BF16 = 0
FIG_DTYPE_FP32 = 1
FIG_DTYPE_INT32 = 2
FIG_DTYPE_UINT8 = 3
FIG_DTYPE_FP8_143 = 4

FIG_MOE_QUANT_BF16 = 0
FIG_MOE_QUANT_BLOCK_FP8_128 = 1
FIG_MOE_QUANT_MXFP4 = 2

FIG_MOE_SCORING_SOFTMAX = 0
FIG_MOE_SCORING_SIGMOID = 1
FIG_MOE_SCORING_SQRT_SOFTPLUS = 2

FIG_MOE_ACT_SILU = 0
FIG_MOE_ACT_SILU_OAI = 1
FIG_MOE_ACT_GELU_TANH = 2

FIG_MOE_EXEC_AUTO = 0
FIG_MOE_EXEC_VPU_STREAMING = 1
FIG_MOE_EXEC_HYBRID_MME = 2

FIG_KV_NHD = 0
FIG_KV_HND = 1

FIG_DELTA_DECAY_SCALAR = 0
FIG_DELTA_DECAY_PER_KEY = 1

FIG_SRAM_CAPACITY_DEFAULT = (1 << 64) - 1
FIG_UNKNOWN_BYTES = (1 << 64) - 1

FIG_RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
GRT_OOB_ALLGATHER_FN = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t
)


class FigAddr(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint64),
        ("graph_id", ctypes.c_uint64),
        ("patch_id", ctypes.c_uint32),
        ("patch_offset", ctypes.c_int64),
    ]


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


class FigGraphStats(ctypes.Structure):
    _fields_ = [
        ("num_mme_ops", ctypes.c_uint64),
        ("num_tpc_ops", ctypes.c_uint64),
        ("num_edma_ops", ctypes.c_uint64),
        ("num_virtual_sob_waits", ctypes.c_uint64),
        ("immutable_blob_bytes", ctypes.c_uint64),
        ("patched_blob_bytes", ctypes.c_uint64),
        ("peak_capture_sram_bytes", ctypes.c_uint64),
    ]


class FigGemmParams(ctypes.Structure):
    _fields_ = [
        ("a", FigAddr),
        ("b", FigAddr),
        ("c", FigAddr),
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("dtype_in", ctypes.c_uint32),
        ("dtype_out", ctypes.c_uint32),
        ("trans_b", ctypes.c_uint32),
        ("accumulate", ctypes.c_uint32),
        ("batch", ctypes.c_uint32),
        ("lda", ctypes.c_uint32),
        ("ldb", ctypes.c_uint32),
        ("ldc", ctypes.c_uint32),
        ("stride_a", ctypes.c_int64),
        ("stride_b", ctypes.c_int64),
        ("stride_c", ctypes.c_int64),
    ]


class FigCausalConv1dConfig(ctypes.Structure):
    _fields_ = [
        ("dim", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("state_len", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("apply_silu", ctypes.c_uint32),
        ("pad_slot_id", ctypes.c_int32),
        ("weight_dtype", ctypes.c_uint32),
    ]


class FigDeltaRuleConfig(ctypes.Structure):
    _fields_ = [
        ("num_k_heads", ctypes.c_uint32),
        ("num_v_heads", ctypes.c_uint32),
        ("head_k_dim", ctypes.c_uint32),
        ("head_v_dim", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("decay_mode", ctypes.c_uint32),
        ("state_dtype", ctypes.c_uint32),
        ("l2_norm_qk", ctypes.c_uint32),
        ("has_q_scale", ctypes.c_uint32),
        ("q_scale", ctypes.c_float),
        ("pad_slot_id", ctypes.c_int32),
    ]


class FigDeltaWyPlanInfo(ctypes.Structure):
    _fields_ = [
        ("num_tokens", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("gqa_ratio", ctypes.c_uint32),
        ("num_chunks", ctypes.c_uint32),
        ("use_mme_scan", ctypes.c_uint32),
        ("stripe_k_heads", ctypes.c_uint32),
        ("stripe_v_heads", ctypes.c_uint32),
        ("stripe_chunks", ctypes.c_uint32),
        ("num_head_stripes", ctypes.c_uint32),
        ("num_chunk_stripes", ctypes.c_uint32),
        ("total_stripes", ctypes.c_uint32),
        ("sram_workspace_bytes", ctypes.c_uint64),
        ("total_tpc_ops", ctypes.c_uint64),
        ("total_mme_ops", ctypes.c_uint64),
        ("fits_graph_budget", ctypes.c_uint32),
    ]


class FigMoeConfig(ctypes.Structure):
    _fields_ = [
        ("num_tokens", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("local_begin", ctypes.c_uint32),
        ("local_experts", ctypes.c_uint32),
        ("quant_mode", ctypes.c_uint32),
        ("scoring_mode", ctypes.c_uint32),
        ("act_mode", ctypes.c_uint32),
        ("exec_mode", ctypes.c_uint32),
        ("mme_capacity", ctypes.c_uint32),
        ("renormalize", ctypes.c_uint32),
        ("routed_scale", ctypes.c_float),
        ("clamp_limit", ctypes.c_float),
        ("out_dtype", ctypes.c_uint32),
    ]


class FigMoePlanInfo(ctypes.Structure):
    _fields_ = [
        ("resolved_mode", ctypes.c_uint32),
        ("local_experts", ctypes.c_uint32),
        ("max_pairs", ctypes.c_uint32),
        ("max_groups", ctypes.c_uint32),
        ("i_pad", ctypes.c_uint32),
        ("h_pad", ctypes.c_uint32),
        ("mme_cap", ctypes.c_uint32),
        ("mme_num_tiles", ctypes.c_uint32),
        ("mme_zero_overflow", ctypes.c_uint32),
        ("mme_chunk_experts", ctypes.c_uint32),
        ("workspace_bytes", ctypes.c_uint64),
        ("sram_workspace_bytes", ctypes.c_uint64),
        ("fits_in_sram", ctypes.c_uint32),
        ("uses_split_sram", ctypes.c_uint32),
    ]


class FigDynamicPagedConfig(ctypes.Structure):
    _fields_ = [
        ("batch_size", ctypes.c_uint32),
        ("q_len", ctypes.c_uint32),
        ("kv_bucket_len", ctypes.c_uint32),
        ("num_qo_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("page_size", ctypes.c_uint32),
        ("max_num_pages", ctypes.c_uint32),
        ("max_blocks_per_seq", ctypes.c_uint32),
        ("kv_layout", ctypes.c_uint32),
        ("causal", ctypes.c_uint32),
        ("window_left", ctypes.c_int32),
        ("logits_soft_cap", ctypes.c_float),
        ("has_sm_scale", ctypes.c_uint32),
        ("sm_scale", ctypes.c_float),
        ("tile_q", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("derive_q_start", ctypes.c_uint32),
        ("q_start_offset", ctypes.c_uint32),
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
    f32 = ctypes.c_float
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

    lib.fig_delta_rule_wy_plan_query.argtypes = [
        ctypes.POINTER(FigDeltaRuleConfig),
        u32,
        u32,
        u64,
        ctypes.POINTER(FigDeltaWyPlanInfo),
    ]
    lib.fig_delta_rule_wy_plan_query.restype = i32

    lib.fig_moe_plan_query.argtypes = [
        ctypes.POINTER(FigMoeConfig),
        u64,
        ctypes.POINTER(FigMoePlanInfo),
    ]
    lib.fig_moe_plan_query.restype = i32

    if lib.fig_has_device_support() == 1:
        lib.fig_context_create.argtypes = [u32, cstr, cstr, cstr, pvp]
        lib.fig_context_create.restype = i32

        lib.fig_context_retain.argtypes = [vp, pvp]
        lib.fig_context_retain.restype = i32

        lib.fig_context_from_grt.argtypes = [vp, pvp]
        lib.fig_context_from_grt.restype = i32

        lib.fig_context_grt_handle.argtypes = [vp]
        lib.fig_context_grt_handle.restype = vp

        lib.fig_context_destroy.argtypes = [vp]
        lib.fig_context_destroy.restype = None

        lib.fig_context_id.argtypes = [vp]
        lib.fig_context_id.restype = u64

        lib.fig_context_module_id.argtypes = [vp]
        lib.fig_context_module_id.restype = u32

        lib.fig_context_handle_count.argtypes = [vp]
        lib.fig_context_handle_count.restype = u32

        lib.fig_context_sync.argtypes = [vp]
        lib.fig_context_sync.restype = i32

        lib.fig_context_last_submit_seq.argtypes = [vp]
        lib.fig_context_last_submit_seq.restype = u64

        lib.fig_context_poll_completed_seq.argtypes = [vp]
        lib.fig_context_poll_completed_seq.restype = u64

        lib.fig_context_sram_capacity.argtypes = [vp]
        lib.fig_context_sram_capacity.restype = u64

        lib.fig_context_sram_used.argtypes = [vp]
        lib.fig_context_sram_used.restype = u64

        lib.fig_context_hbm_allocated_bytes.argtypes = [vp]
        lib.fig_context_hbm_allocated_bytes.restype = u64

        lib.fig_context_hbm_peak_bytes.argtypes = [vp]
        lib.fig_context_hbm_peak_bytes.restype = u64

        lib.fig_context_is_capturing.argtypes = [vp]
        lib.fig_context_is_capturing.restype = i32

        lib.fig_context_capture_id.argtypes = [vp]
        lib.fig_context_capture_id.restype = u64

        lib.fig_context_captured_tpc_ops.argtypes = [vp]
        lib.fig_context_captured_tpc_ops.restype = u64

        lib.fig_context_captured_mme_ops.argtypes = [vp]
        lib.fig_context_captured_mme_ops.restype = u64

        lib.fig_context_pin_external.argtypes = [vp, u64, vp, FIG_RELEASE_FN]
        lib.fig_context_pin_external.restype = i32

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

        lib.fig_compiled_plan_update.argtypes = [
            vp,
            ctypes.POINTER(FigPlanRequest),
            sz,
            ctypes.POINTER(FigPlanSummary),
            pu32,
        ]
        lib.fig_compiled_plan_update.restype = i32

        lib.fig_compiled_plan_topology_epoch.argtypes = [vp]
        lib.fig_compiled_plan_topology_epoch.restype = u64

        lib.fig_compiled_plan_wait.argtypes = [vp]
        lib.fig_compiled_plan_wait.restype = i32

        lib.fig_compiled_plan_run.argtypes = [vp, u64, u64, u64, u64]
        lib.fig_compiled_plan_run.restype = i32

        lib.fig_compiled_plan_record.argtypes = [vp, FigAddr, FigAddr, FigAddr, FigAddr]
        lib.fig_compiled_plan_record.restype = i32

        lib.fig_compiled_plan_destroy.argtypes = [vp]
        lib.fig_compiled_plan_destroy.restype = None

        lib.fig_append_paged_kv_host_slots.argtypes = [
            vp, u64, u64, pi32, u32, u64, u64, u32, u32, u32, u32, u32,
        ]
        lib.fig_append_paged_kv_host_slots.restype = i32

        lib.fig_append_paged_kv_dev_slots.argtypes = [
            vp, FigAddr, FigAddr, FigAddr, u32, FigAddr, FigAddr, u32, u32, u32, u32, u32,
        ]
        lib.fig_append_paged_kv_dev_slots.restype = i32

        lib.fig_capture_begin.argtypes = [vp]
        lib.fig_capture_begin.restype = i32

        lib.fig_capture_param_addr.argtypes = [vp, u64, ctypes.POINTER(FigAddr)]
        lib.fig_capture_param_addr.restype = i32

        lib.fig_capture_end.argtypes = [vp, pvp]
        lib.fig_capture_end.restype = i32

        lib.fig_capture_abort.argtypes = [vp]
        lib.fig_capture_abort.restype = None

        lib.fig_graph_set_addr_checked.argtypes = [vp, FigAddr, u64, sz, vp, FIG_RELEASE_FN]
        lib.fig_graph_set_addr_checked.restype = i32

        lib.fig_graph_set_addr.argtypes = [vp, FigAddr, u64]
        lib.fig_graph_set_addr.restype = i32

        lib.fig_graph_slot_required_bytes.argtypes = [vp, FigAddr]
        lib.fig_graph_slot_required_bytes.restype = u64

        lib.fig_graph_launch.argtypes = [vp, vp]
        lib.fig_graph_launch.restype = i32

        lib.fig_graph_stats.argtypes = [vp, ctypes.POINTER(FigGraphStats)]
        lib.fig_graph_stats.restype = i32

        lib.fig_graph_destroy.argtypes = [vp]
        lib.fig_graph_destroy.restype = None

        lib.fig_gemm.argtypes = [vp, ctypes.POINTER(FigGemmParams)]
        lib.fig_gemm.restype = i32

        lib.fig_edma_copy_2d.argtypes = [vp, FigAddr, FigAddr, u32, u32, u32, u32]
        lib.fig_edma_copy_2d.restype = i32

        lib.fig_causal_conv1d_prefill.argtypes = [
            vp,
            ctypes.POINTER(FigCausalConv1dConfig),
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32,
        ]
        lib.fig_causal_conv1d_prefill.restype = i32

        lib.fig_causal_conv1d_update.argtypes = [
            vp,
            ctypes.POINTER(FigCausalConv1dConfig),
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32,
        ]
        lib.fig_causal_conv1d_update.restype = i32

        lib.fig_delta_rule_prepare_gates.argtypes = [
            vp, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32, u32, u32,
        ]
        lib.fig_delta_rule_prepare_gates.restype = i32

        lib.fig_delta_rule_recurrent.argtypes = [
            vp,
            ctypes.POINTER(FigDeltaRuleConfig),
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32,
        ]
        lib.fig_delta_rule_recurrent.restype = i32

        lib.fig_delta_rule_prefill_wy.argtypes = [
            vp,
            ctypes.POINTER(FigDeltaRuleConfig),
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32,
        ]
        lib.fig_delta_rule_prefill_wy.restype = i32

        lib.fig_rms_norm_gated.argtypes = [
            vp, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32, f32, u32, u32, u32,
        ]
        lib.fig_rms_norm_gated.restype = i32

        lib.fig_rms_norm.argtypes = [
            vp, FigAddr, FigAddr, FigAddr,
            u32, u32, f32, f32,
        ]
        lib.fig_rms_norm.restype = i32

        lib.fig_residual_add.argtypes = [
            vp, FigAddr, FigAddr, FigAddr,
            u32, u32, u32,
        ]
        lib.fig_residual_add.restype = i32

        lib.fig_fused_add_rms_norm.argtypes = [
            vp, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32, f32, f32,
        ]
        lib.fig_fused_add_rms_norm.restype = i32

        lib.fig_rotary_pos.argtypes = [
            vp, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32, u32, u32, u32, u32, u32,
        ]
        lib.fig_rotary_pos.restype = i32

        lib.fig_swiglu.argtypes = [
            vp, FigAddr, FigAddr,
            u32, u32, u32,
        ]
        lib.fig_swiglu.restype = i32

        lib.fig_gated_mul_add.argtypes = [
            vp, FigAddr, FigAddr, FigAddr, FigAddr,
            u32, u32, u32, u32, u32, u32,
        ]
        lib.fig_gated_mul_add.restype = i32

        lib.fig_moe_block.argtypes = [
            vp,
            ctypes.POINTER(FigMoeConfig),
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            u64,
        ]
        lib.fig_moe_block.restype = i32

        if hasattr(lib, "fig_paged_attention_dynamic"):
            lib.fig_paged_attention_dynamic.argtypes = [
                vp,
                ctypes.POINTER(FigDynamicPagedConfig),
                FigAddr, FigAddr, FigAddr, FigAddr, FigAddr, FigAddr,
            ]
            lib.fig_paged_attention_dynamic.restype = i32

        # Direct L3a GaudiRT C11 Comm ABI symbols (resolved transitively via libgaudirt_c.so)
        if hasattr(lib, "grt_comm_create"):
            lib.grt_last_error.argtypes = []
            lib.grt_last_error.restype = cstr

            lib.grt_comm_create.argtypes = [vp, u32, u32, GRT_OOB_ALLGATHER_FN, vp, pvp]
            lib.grt_comm_create.restype = i32

            lib.grt_comm_destroy.argtypes = [vp]
            lib.grt_comm_destroy.restype = None

            lib.grt_comm_register_buffer.argtypes = [vp, u64, sz]
            lib.grt_comm_register_buffer.restype = i32

            lib.grt_comm_unregister_buffer.argtypes = [vp, u64]
            lib.grt_comm_unregister_buffer.restype = i32

            lib.grt_comm_all_reduce_bf16_sum.argtypes = [vp, vp, FigAddr, FigAddr, sz]
            lib.grt_comm_all_reduce_bf16_sum.restype = i32

        if hasattr(lib, "grt_event_record_compute"):
            lib.grt_event_record_compute.argtypes = [vp, pvp]
            lib.grt_event_record_compute.restype = i32

            lib.grt_event_record_comm.argtypes = [vp, pvp]
            lib.grt_event_record_comm.restype = i32

            lib.grt_stream_wait_event.argtypes = [vp, vp]
            lib.grt_stream_wait_event.restype = i32

            lib.grt_comm_wait_event.argtypes = [vp, vp]
            lib.grt_comm_wait_event.restype = i32

            lib.grt_event_sync.argtypes = [vp]
            lib.grt_event_sync.restype = i32

            lib.grt_event_destroy.argtypes = [vp]
            lib.grt_event_destroy.restype = None

            lib.grt_comm_all_reduce_bf16_sum_on_comm_stream.argtypes = [
                vp, vp, FigAddr, FigAddr, sz
            ]
            lib.grt_comm_all_reduce_bf16_sum_on_comm_stream.restype = i32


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


def check_grt_status(rc: int) -> None:
    if rc == FIG_OK:
        return
    lib = get_lib()
    raw = lib.grt_last_error() if hasattr(lib, "grt_last_error") else None
    msg = raw.decode("utf-8", errors="replace") if raw else f"GaudiRT C API error code {rc}"
    if rc == FIG_ERR_INVALID_ARG:
        raise ValueError(msg)
    if rc == FIG_ERR_UNSUPPORTED:
        raise NotImplementedError(msg)
    raise RuntimeError(msg)
