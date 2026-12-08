# SPDX-License-Identifier: Apache-2.0
"""FlashInferGaudi: Thin L3 FlashInfer-compatible Python binding over bare-metal GaudiRT v2.0."""

from ._capi import has_device_support
from .device import DeviceTensor, GaudiContext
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
    "DeviceTensor",
    "GaudiContext",
    "PlanInfo",
    "append_paged_kv_cache",
    "append_paged_kv_cache_with_slots",
    "build_append_slots",
    "get_batch_indices_positions",
    "has_device_support",
    "plan_batch_paged_host",
]
