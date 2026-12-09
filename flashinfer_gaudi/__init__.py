# SPDX-License-Identifier: Apache-2.0
"""FlashInferGaudi: Thin L3a/L3b Python binding over bare-metal GaudiRT v2.0."""

from ._capi import has_device_support
from .device import DeviceTensor, GaudiContext
from .graph import GaudiGraph, GraphStats, PatchParam
from .ops import (
    DeltaWyPlanInfo,
    causal_conv1d_prefill,
    causal_conv1d_update,
    delta_rule_prefill_wy,
    delta_rule_prepare_gates,
    delta_rule_recurrent,
    delta_rule_wy_plan,
    edma_copy_2d,
    gemm,
    residual_add,
    rms_norm,
    rms_norm_gated,
)
from .paged_attention import (
    BatchDecodeWithPagedKVCacheWrapper,
    BatchPrefillWithPagedKVCacheWrapper,
    PlanInfo,
    append_paged_kv_cache,
    append_paged_kv_cache_with_slots,
    build_append_slots,
    get_batch_indices_positions,
    plan_batch_paged_host,
)

__all__ = [
    "BatchDecodeWithPagedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
    "DeltaWyPlanInfo",
    "DeviceTensor",
    "GaudiContext",
    "GaudiGraph",
    "GraphStats",
    "PatchParam",
    "PlanInfo",
    "append_paged_kv_cache",
    "append_paged_kv_cache_with_slots",
    "build_append_slots",
    "causal_conv1d_prefill",
    "causal_conv1d_update",
    "delta_rule_prefill_wy",
    "delta_rule_prepare_gates",
    "delta_rule_recurrent",
    "delta_rule_wy_plan",
    "edma_copy_2d",
    "gemm",
    "get_batch_indices_positions",
    "has_device_support",
    "plan_batch_paged_host",
    "residual_add",
    "rms_norm",
    "rms_norm_gated",
]
