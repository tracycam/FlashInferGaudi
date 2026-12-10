# SPDX-License-Identifier: Apache-2.0
"""FlashInfer-compatible Paged Attention plan()/run() wrappers over bare-metal GaudiRT v2.0."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

from ._capi import (
    FIG_KV_HND,
    FIG_KV_NHD,
    FigAddr,
    FigDynamicPagedConfig,
    FigPlanRequest,
    FigPlanSummary,
    check_status,
    get_lib,
)
from .device import (
    DeviceBufferView,
    DeviceTensor,
    GaudiContext,
    _DeviceStorage,
    extract_device_view,
    normalize_dtype,
    to_int32_array,
)
from .graph import PatchParam


def _parse_kv_layout(kv_layout: str) -> int:
    key = kv_layout.upper()
    if key == "NHD":
        return FIG_KV_NHD
    if key == "HND":
        return FIG_KV_HND
    raise ValueError(f"Unsupported kv_layout={kv_layout!r} (expected 'NHD' or 'HND')")


@dataclass(frozen=True)
class PlanInfo:
    num_requests: int
    total_q_tokens: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    required_num_pages: int
    kv_layout: str
    tile_q: int
    tile_k: int
    max_sram_bytes: int
    gather_index_count: int
    gather_index_bytes: int
    num_segments: int
    total_mme_ops: int
    total_tpc_ops: int
    total_virtual_sob_waits: int
    effective_sm_scale: float

    @classmethod
    def _from_c(cls, s: FigPlanSummary) -> "PlanInfo":
        return cls(
            num_requests=int(s.num_requests),
            total_q_tokens=int(s.total_q_tokens),
            num_qo_heads=int(s.num_qo_heads),
            num_kv_heads=int(s.num_kv_heads),
            head_dim=int(s.head_dim),
            page_size=int(s.page_size),
            required_num_pages=int(s.required_num_pages),
            kv_layout="HND" if int(s.kv_layout) == FIG_KV_HND else "NHD",
            tile_q=int(s.tile_q),
            tile_k=int(s.tile_k),
            max_sram_bytes=int(s.max_sram_bytes),
            gather_index_count=int(s.gather_index_count),
            gather_index_bytes=int(s.gather_index_bytes),
            num_segments=int(s.num_segments),
            total_mme_ops=int(s.total_mme_ops),
            total_tpc_ops=int(s.total_tpc_ops),
            total_virtual_sob_waits=int(s.total_virtual_sob_waits),
            effective_sm_scale=float(s.effective_sm_scale),
        )


def _make_c_request(
    qo_indptr: Any,
    paged_kv_indptr: Any,
    paged_kv_indices: Any,
    paged_kv_last_page_len: Any,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    *,
    kv_layout: str = "NHD",
    causal: bool = False,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: float = 0.0,
    q_data_type: Any = "bfloat16",
    kv_data_type: Any = "bfloat16",
    max_num_pages: Optional[int] = None,
    tile_q: int = 0,
    tile_k: int = 0,
    sram_capacity_bytes: int = 0,
) -> Tuple[FigPlanRequest, Tuple[Any, ...]]:
    q_dt = normalize_dtype(q_data_type)
    kv_dt = normalize_dtype(kv_data_type)
    if q_dt != "bfloat16" or kv_dt != "bfloat16":
        raise ValueError(
            f"FlashInferGaudi currently supports bfloat16 Q/KV only (got q={q_dt}, kv={kv_dt})"
        )
    if max_num_pages is not None and int(max_num_pages) <= 0:
        raise ValueError("max_num_pages must be > 0 when specified")

    qo_arr, qo_len = to_int32_array(qo_indptr, "qo_indptr")
    kvi_arr, kvi_len = to_int32_array(paged_kv_indptr, "paged_kv_indptr")
    idx_arr, idx_len = to_int32_array(paged_kv_indices, "paged_kv_indices")
    last_arr, last_len = to_int32_array(paged_kv_last_page_len, "paged_kv_last_page_len")

    if qo_len < 2 or kvi_len != qo_len or last_len != qo_len - 1:
        raise ValueError(
            f"Inconsistent CSR lengths: len(qo_indptr)={qo_len}, "
            f"len(paged_kv_indptr)={kvi_len}, len(paged_kv_last_page_len)={last_len}"
        )

    req = FigPlanRequest()
    req.qo_indptr = qo_arr
    req.paged_kv_indptr = kvi_arr
    req.paged_kv_indices = idx_arr
    req.paged_kv_last_page_len = last_arr
    req.batch_size = qo_len - 1
    req.paged_kv_indices_len = idx_len
    req.num_qo_heads = int(num_qo_heads)
    req.num_kv_heads = int(num_kv_heads)
    req.head_dim = int(head_dim)
    req.page_size = int(page_size)
    req.kv_layout = _parse_kv_layout(kv_layout)
    req.causal = 1 if causal else 0
    req.window_left = int(window_left)
    if sm_scale is None:
        req.has_sm_scale = 0
        req.sm_scale = 0.0
    else:
        req.has_sm_scale = 1
        req.sm_scale = float(sm_scale)
    req.logits_soft_cap = float(logits_soft_cap)
    req.max_num_pages = 0 if max_num_pages is None else int(max_num_pages)
    req.tile_q = int(tile_q)
    req.tile_k = int(tile_k)
    req.sram_capacity_bytes = int(sram_capacity_bytes)
    # Keep backing ctypes arrays alive while C reads pointers.
    return req, (qo_arr, kvi_arr, idx_arr, last_arr)


def plan_batch_paged_host(
    qo_indptr: Any,
    paged_kv_indptr: Any,
    paged_kv_indices: Any,
    paged_kv_last_page_len: Any,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    *,
    kv_layout: str = "NHD",
    causal: bool = False,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: float = 0.0,
    q_data_type: Any = "bfloat16",
    kv_data_type: Any = "bfloat16",
    max_num_pages: Optional[int] = None,
    tile_q: int = 0,
    tile_k: int = 0,
    sram_capacity_bytes: int = 0,
) -> Tuple[PlanInfo, list[int], list[int]]:
    """Pure-host FlashInfer paged-attention planner (zero Gaudi hardware required)."""
    req, _keepalive = _make_c_request(
        qo_indptr,
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        kv_layout=kv_layout,
        causal=causal,
        sm_scale=sm_scale,
        window_left=window_left,
        logits_soft_cap=logits_soft_cap,
        q_data_type=q_data_type,
        kv_data_type=kv_data_type,
        max_num_pages=max_num_pages,
        tile_q=tile_q,
        tile_k=tile_k,
        sram_capacity_bytes=sram_capacity_bytes,
    )
    lib = get_lib()
    plan_handle = ctypes.c_void_p()
    summary = FigPlanSummary()
    check_status(
        lib.fig_host_plan_create(ctypes.byref(req), ctypes.byref(plan_handle), ctypes.byref(summary))
    )
    try:
        info = PlanInfo._from_c(summary)
        g_buf = (ctypes.c_int32 * info.gather_index_count)()
        check_status(
            lib.fig_host_plan_copy_gather_indices(plan_handle, g_buf, info.gather_index_count)
        )
        q_buf = (ctypes.c_uint32 * info.num_requests)()
        check_status(lib.fig_host_plan_copy_q_offsets(plan_handle, q_buf, info.num_requests))
        return info, list(g_buf), list(q_buf)
    finally:
        lib.fig_host_plan_destroy(plan_handle)


def get_batch_indices_positions(
    append_indptr: Any, seq_lens: Any, nnz: int
) -> Tuple[list[int], list[int]]:
    """FlashInfer-compatible mapping from append_indptr + post-append seq_lens to (batch_indices, positions)."""
    indptr_arr, indptr_len = to_int32_array(append_indptr, "append_indptr")
    lens_arr, batch_size = to_int32_array(seq_lens, "seq_lens")
    if indptr_len != batch_size + 1 or batch_size == 0:
        raise ValueError(
            f"get_batch_indices_positions: len(append_indptr)={indptr_len} must equal len(seq_lens)+1"
        )
    if indptr_arr[0] != 0 or indptr_arr[batch_size] != int(nnz):
        raise ValueError(
            f"get_batch_indices_positions: append_indptr[0]={indptr_arr[0]}, "
            f"append_indptr[-1]={indptr_arr[batch_size]} (expected 0 and nnz={nnz})"
        )
    batch_indices: list[int] = []
    positions: list[int] = []
    for b in range(batch_size):
        start = int(indptr_arr[b])
        end = int(indptr_arr[b + 1])
        if end < start:
            raise ValueError(f"get_batch_indices_positions: non-monotonic append_indptr at req={b}")
        append_len = end - start
        seq_len = int(lens_arr[b])
        if seq_len < append_len:
            raise ValueError(
                f"get_batch_indices_positions: seq_len={seq_len} < append_len={append_len} at req={b}"
            )
        pos0 = seq_len - append_len
        for k in range(append_len):
            batch_indices.append(b)
            positions.append(pos0 + k)
    return batch_indices, positions


def build_append_slots(
    batch_indices: Any,
    positions: Any,
    kv_indptr: Any,
    kv_indices: Any,
    kv_last_page_len: Any,
    page_size: int,
    num_kv_heads: int,
    max_num_pages: int,
    kv_layout: str = "NHD",
) -> list[int]:
    """Pure-host slot calculation matching GaudiRT kv_store_inplace for both NHD and HND."""
    bi_arr, nnz_b = to_int32_array(batch_indices, "batch_indices")
    pos_arr, nnz_p = to_int32_array(positions, "positions")
    if nnz_b != nnz_p:
        raise ValueError(f"len(batch_indices)={nnz_b} != len(positions)={nnz_p}")
    kvi_arr, kvi_len = to_int32_array(kv_indptr, "kv_indptr")
    idx_arr, idx_len = to_int32_array(kv_indices, "kv_indices")
    last_arr, batch_size = to_int32_array(kv_last_page_len, "kv_last_page_len")
    if kvi_len != batch_size + 1 or batch_size == 0:
        raise ValueError(
            f"len(kv_indptr)={kvi_len} must equal len(kv_last_page_len)+1 ({batch_size + 1})"
        )
    out_arr = (ctypes.c_int32 * nnz_b)()
    check_status(
        get_lib().fig_build_append_slots(
            batch_size,
            nnz_b,
            bi_arr,
            pos_arr,
            kvi_arr,
            idx_arr,
            idx_len,
            last_arr,
            int(page_size),
            int(num_kv_heads),
            int(max_num_pages),
            _parse_kv_layout(kv_layout),
            out_arr,
        )
    )
    return list(out_arr)


def _intervals_overlap(a_ptr: int, a_bytes: int, b_ptr: int, b_bytes: int) -> bool:
    if a_bytes == 0 or b_bytes == 0:
        return False
    return a_ptr < b_ptr + b_bytes and b_ptr < a_ptr + a_bytes


def _validate_paged_kv_pair(
    paged_kv_cache: Any,
    kv_layout: str,
    *,
    expected_ctx: Optional[GaudiContext] = None,
) -> Tuple[DeviceBufferView, DeviceBufferView, int, int, int, int]:
    if not isinstance(paged_kv_cache, (tuple, list)) or len(paged_kv_cache) != 2:
        raise TypeError("paged_kv_cache must be a 2-tuple (k_cache, v_cache)")
    k_view = extract_device_view(paged_kv_cache[0], "k_cache", expected_ctx=expected_ctx)
    v_view = extract_device_view(paged_kv_cache[1], "v_cache", expected_ctx=expected_ctx)
    if k_view.dtype != "bfloat16" or v_view.dtype != "bfloat16":
        raise ValueError(
            f"paged_kv_cache must be bfloat16 (got k={k_view.dtype}, v={v_view.dtype})"
        )
    if k_view.shape != v_view.shape or len(k_view.shape) != 4:
        raise ValueError(
            f"k_cache and v_cache must share identical 4D shape, got k={k_view.shape}, v={v_view.shape}"
        )
    if kv_layout == "NHD":
        num_pages, page_size, num_kv_heads, head_dim = k_view.shape
    else:
        num_pages, num_kv_heads, page_size, head_dim = k_view.shape
    return k_view, v_view, num_pages, page_size, num_kv_heads, head_dim


def append_paged_kv_cache(
    append_key: Any,
    append_value: Any,
    batch_indices: Any,
    positions: Any,
    paged_kv_cache: Tuple[Any, Any],
    kv_indices: Any,
    kv_indptr: Any,
    kv_last_page_len: Any,
    kv_layout: str = "NHD",
    *,
    ctx: Optional[GaudiContext] = None,
) -> None:
    """FlashInfer-compatible asynchronous paged KV-cache append (supports NHD and HND)."""
    layout = "HND" if _parse_kv_layout(kv_layout) == FIG_KV_HND else "NHD"
    k_in = extract_device_view(append_key, "append_key", expected_ctx=ctx)
    v_in = extract_device_view(append_value, "append_value", expected_ctx=ctx)
    eff_ctx = ctx or k_in.ctx or v_in.ctx
    k_cache, v_cache, num_pages, page_size, num_kv_heads, head_dim = _validate_paged_kv_pair(
        paged_kv_cache, layout, expected_ctx=eff_ctx
    )
    eff_ctx = eff_ctx or k_cache.ctx or v_cache.ctx
    if eff_ctx is None:
        raise ValueError("append_paged_kv_cache: pass ctx=GaudiContext when using external tensor views")
    # Re-validate all external devices against the resolved GaudiContext module_id.
    k_in = extract_device_view(append_key, "append_key", expected_ctx=eff_ctx)
    v_in = extract_device_view(append_value, "append_value", expected_ctx=eff_ctx)
    k_cache, v_cache, num_pages, page_size, num_kv_heads, head_dim = _validate_paged_kv_pair(
        paged_kv_cache, layout, expected_ctx=eff_ctx
    )
    if k_in.dtype != "bfloat16" or v_in.dtype != "bfloat16":
        raise ValueError("append_key and append_value must be bfloat16")
    if k_in.shape != v_in.shape or len(k_in.shape) != 3:
        raise ValueError(f"append_key/value must have shape [nnz, H_kv, D], got {k_in.shape}, {v_in.shape}")
    nnz, in_kv_heads, in_hd = k_in.shape
    if in_kv_heads != num_kv_heads or in_hd != head_dim:
        raise ValueError(
            f"append_key/value heads/dim {(in_kv_heads, in_hd)} != paged_kv_cache {(num_kv_heads, head_dim)}"
        )
    if _intervals_overlap(k_cache.data_ptr, k_cache.nbytes, v_cache.data_ptr, v_cache.nbytes):
        raise ValueError("append_paged_kv_cache: k_cache and v_cache must not overlap")
    for dst_name, dst in (("k_cache", k_cache), ("v_cache", v_cache)):
        for src_name, src in (("append_key", k_in), ("append_value", v_in)):
            if _intervals_overlap(dst.data_ptr, dst.nbytes, src.data_ptr, src.nbytes):
                raise ValueError(f"append_paged_kv_cache: {dst_name} must not overlap {src_name}")

    slots = build_append_slots(
        batch_indices,
        positions,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        page_size=page_size,
        num_kv_heads=num_kv_heads,
        max_num_pages=num_pages,
        kv_layout=layout,
    )
    if len(slots) != nnz:
        raise ValueError(f"len(batch_indices)={len(slots)} != append_key.shape[0]={nnz}")
    slots_c = (ctypes.c_int32 * nnz)(*slots)
    check_status(
        get_lib().fig_append_paged_kv_host_slots(
            eff_ctx.handle,
            k_in.data_ptr,
            v_in.data_ptr,
            slots_c,
            nnz,
            k_cache.data_ptr,
            v_cache.data_ptr,
            num_kv_heads,
            head_dim,
            num_pages,
            page_size,
            _parse_kv_layout(layout),
        )
    )
    eff_ctx._pin_op_owners((k_in.owner, v_in.owner, k_cache.owner, v_cache.owner))


def append_paged_kv_cache_with_slots(
    append_key: Any,
    append_value: Any,
    dev_slots: Any,
    paged_kv_cache: Tuple[Any, Any],
    kv_layout: str = "NHD",
    *,
    nnz: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    num_pages: Optional[int] = None,
    page_size: Optional[int] = None,
    ctx: Optional[GaudiContext] = None,
) -> None:
    """Zero-H2D paged KV-cache append (Eager, static Capture & PatchParam) reusing [nnz] INT32 slots."""
    layout = "HND" if _parse_kv_layout(kv_layout) == FIG_KV_HND else "NHD"
    if not isinstance(paged_kv_cache, (tuple, list)) or len(paged_kv_cache) != 2:
        raise TypeError("paged_kv_cache must be a 2-tuple (k_cache, v_cache)")
    eff_ctx = ctx
    for obj in (append_key, append_value, dev_slots, paged_kv_cache[0], paged_kv_cache[1]):
        c = obj.ctx if isinstance(obj, PatchParam) else getattr(obj, "ctx", None)
        if isinstance(c, GaudiContext):
            if eff_ctx is None:
                eff_ctx = c
            elif not eff_ctx.same_context(c):
                raise ValueError("append_paged_kv_cache_with_slots: mismatched GaudiContext")
    if eff_ctx is None:
        raise ValueError("append_paged_kv_cache_with_slots: pass ctx=GaudiContext")

    def _res(obj: Any, name: str):
        if isinstance(obj, PatchParam):
            if not obj.ctx.same_context(eff_ctx):
                raise ValueError(f"{name}: PatchParam belongs to a different GaudiContext")
            return obj._c_addr, obj.shape, obj.dtype, None, None
        v = extract_device_view(obj, name, expected_ctx=eff_ctx)
        return FigAddr(addr=v.data_ptr, graph_id=0, patch_id=0, patch_offset=0), v.shape, v.dtype, v.owner, v

    k_addr, k_shp, k_dt, k_own, k_v = _res(append_key, "append_key")
    v_addr, v_shp, v_dt, v_own, v_v = _res(append_value, "append_value")
    s_addr, s_shp, s_dt, s_own, s_v = _res(dev_slots, "dev_slots")
    kc_addr, kc_shp, kc_dt, kc_own, kc_v = _res(paged_kv_cache[0], "k_cache")
    vc_addr, vc_shp, vc_dt, vc_own, vc_v = _res(paged_kv_cache[1], "v_cache")

    for nm, dt, exp in (
        ("append_key", k_dt, "bfloat16"),
        ("append_value", v_dt, "bfloat16"),
        ("dev_slots", s_dt, "int32"),
        ("k_cache", kc_dt, "bfloat16"),
        ("v_cache", vc_dt, "bfloat16"),
    ):
        if dt is not None and dt != exp:
            raise ValueError(f"append_paged_kv_cache_with_slots: {nm} must be {exp}, got {dt}")

    eff_nnz = nnz
    eff_hkv = num_kv_heads
    eff_hd = head_dim
    eff_np = num_pages
    eff_ps = page_size
    if k_shp is not None:
        if len(k_shp) != 3:
            raise ValueError(f"append_key must have shape [nnz, H_kv, D], got {k_shp}")
        eff_nnz = k_shp[0] if eff_nnz is None else eff_nnz
        eff_hkv = k_shp[1] if eff_hkv is None else eff_hkv
        eff_hd = k_shp[2] if eff_hd is None else eff_hd
    if kc_shp is not None:
        if len(kc_shp) != 4:
            raise ValueError(f"k_cache must be 4D, got {kc_shp}")
        if layout == "NHD":
            c_np, c_ps, c_hkv, c_hd = kc_shp
        else:
            c_np, c_hkv, c_ps, c_hd = kc_shp
        eff_np = c_np if eff_np is None else eff_np
        eff_ps = c_ps if eff_ps is None else eff_ps
        eff_hkv = c_hkv if eff_hkv is None else eff_hkv
        eff_hd = c_hd if eff_hd is None else eff_hd
    if None in (eff_nnz, eff_hkv, eff_hd, eff_np, eff_ps):
        raise ValueError("append_paged_kv_cache_with_slots: missing shape metadata for unshaped PatchParams")

    exp_kv_in = (eff_nnz, eff_hkv, eff_hd)
    exp_cache = (eff_np, eff_ps, eff_hkv, eff_hd) if layout == "NHD" else (eff_np, eff_hkv, eff_ps, eff_hd)
    if k_shp is not None and k_shp != exp_kv_in:
        raise ValueError(f"append_key shape {k_shp} != expected {exp_kv_in}")
    if v_shp is not None and v_shp != exp_kv_in:
        raise ValueError(f"append_value shape {v_shp} != expected {exp_kv_in}")
    if s_shp is not None and s_shp != (eff_nnz,):
        raise ValueError(f"dev_slots shape {s_shp} != expected {(eff_nnz,)}")
    if kc_shp is not None and kc_shp != exp_cache:
        raise ValueError(f"k_cache shape {kc_shp} != expected {exp_cache}")
    if vc_shp is not None and vc_shp != exp_cache:
        raise ValueError(f"v_cache shape {vc_shp} != expected {exp_cache}")

    if kc_v is not None and vc_v is not None and _intervals_overlap(
        kc_v.data_ptr, kc_v.nbytes, vc_v.data_ptr, vc_v.nbytes
    ):
        raise ValueError("append_paged_kv_cache_with_slots: k_cache and v_cache must not overlap")
    for dst_name, dst in (("k_cache", kc_v), ("v_cache", vc_v)):
        if dst is None:
            continue
        for src_name, src in (("append_key", k_v), ("append_value", v_v), ("dev_slots", s_v)):
            if src is not None and _intervals_overlap(dst.data_ptr, dst.nbytes, src.data_ptr, src.nbytes):
                raise ValueError(
                    f"append_paged_kv_cache_with_slots: {dst_name} must not overlap {src_name}"
                )

    check_status(
        get_lib().fig_append_paged_kv_dev_slots(
            eff_ctx.handle,
            k_addr,
            v_addr,
            s_addr,
            ctypes.c_uint32(eff_nnz),
            kc_addr,
            vc_addr,
            ctypes.c_uint32(eff_hkv),
            ctypes.c_uint32(eff_hd),
            ctypes.c_uint32(eff_np),
            ctypes.c_uint32(eff_ps),
            ctypes.c_uint32(_parse_kv_layout(layout)),
        )
    )
    eff_ctx._pin_op_owners((k_own, v_own, s_own, kc_own, vc_own))


class _BasePagedKVCacheWrapper:
    def __init__(
        self,
        float_workspace_buffer: Any,
        kv_layout: str = "NHD",
        *,
        ctx: Optional[GaudiContext] = None,
    ) -> None:
        self._kv_layout = "HND" if _parse_kv_layout(kv_layout) == FIG_KV_HND else "NHD"
        self._workspace_obj = float_workspace_buffer
        ws_view = extract_device_view(float_workspace_buffer, "float_workspace_buffer", expected_ctx=ctx)
        if ws_view.nbytes == 0:
            raise ValueError("float_workspace_buffer must be non-empty")
        eff_ctx = ctx or ws_view.ctx
        if eff_ctx is None:
            raise ValueError(
                "Wrapper requires ctx=GaudiContext when float_workspace_buffer is an external tensor view"
            )
        self._workspace = extract_device_view(
            float_workspace_buffer, "float_workspace_buffer", expected_ctx=eff_ctx
        )
        self._ctx: GaudiContext = eff_ctx
        self._plan: Optional[ctypes.c_void_p] = None
        self._plan_ws_owner: Any = None
        self._plan_ws_addr: int = 0
        self._info: Optional[PlanInfo] = None
        self._last_plan_reused_graph: bool = False

    @property
    def kv_layout(self) -> str:
        return self._kv_layout

    @property
    def plan_info(self) -> Optional[PlanInfo]:
        return self._info

    @property
    def last_plan_reused_graph(self) -> bool:
        """True if the most recent plan() call reused the compiled GraphExec (metadata-only update)."""
        return self._last_plan_reused_graph

    @property
    def topology_epoch(self) -> int:
        """Current structural topology epoch of the active compiled plan (0 if unplanned)."""
        if self._plan is None:
            return 0
        fn = getattr(get_lib(), "fig_compiled_plan_topology_epoch", None)
        return int(fn(self._plan)) if fn is not None else 1

    def _plan_impl(
        self,
        qo_indptr: Any,
        paged_kv_indptr: Any,
        paged_kv_indices: Any,
        paged_kv_last_page_len: Any,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *,
        causal: bool,
        sm_scale: Optional[float],
        window_left: int,
        logits_soft_cap: float,
        q_data_type: Any,
        kv_data_type: Any,
        max_num_pages: Optional[int],
        tile_q: int,
        tile_k: int,
    ) -> PlanInfo:
        req, _keepalive = _make_c_request(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            kv_layout=self._kv_layout,
            causal=causal,
            sm_scale=sm_scale,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            max_num_pages=max_num_pages,
            tile_q=tile_q,
            tile_k=tile_k,
        )
        lib = get_lib()
        ws_view = extract_device_view(
            self._workspace_obj, "float_workspace_buffer", expected_ctx=self._ctx
        )
        self._workspace = ws_view

        # Fast path: when updating an existing plan on the same workspace base address,
        # reuse the compiled GraphExec whenever only physical page IDs changed!
        if self._plan is not None and ws_view.data_ptr == self._plan_ws_addr:
            summary = FigPlanSummary()
            reused = ctypes.c_uint32(0)
            check_status(
                lib.fig_compiled_plan_update(
                    self._plan,
                    ctypes.byref(req),
                    ctypes.c_size_t(ws_view.nbytes),
                    ctypes.byref(summary),
                    ctypes.byref(reused),
                )
            )
            self._info = PlanInfo._from_c(summary)
            self._last_plan_reused_graph = bool(reused.value == 1)
            return self._info

        # Initial plan or changed workspace base: release any prior plan and compile fresh.
        self.end_forward()

        new_plan = ctypes.c_void_p()
        summary = FigPlanSummary()
        check_status(
            lib.fig_compiled_plan_create(
                self._ctx.handle,
                ctypes.byref(req),
                ctypes.c_uint64(ws_view.data_ptr),
                ctypes.c_size_t(ws_view.nbytes),
                ctypes.byref(new_plan),
                ctypes.byref(summary),
            )
        )
        self._plan = new_plan
        self._plan_ws_owner = ws_view.owner
        self._plan_ws_addr = ws_view.data_ptr
        if isinstance(self._plan_ws_owner, _DeviceStorage):
            self._plan_ws_owner.active_plan_count += 1
        self._info = PlanInfo._from_c(summary)
        self._last_plan_reused_graph = False
        return self._info

    def run(
        self,
        q: Any,
        paged_kv_cache: Tuple[Any, Any],
        *,
        out: Optional[Any] = None,
    ) -> Any:
        if self._plan is None or self._info is None:
            raise RuntimeError("Wrapper.plan() must be called before run()")
        info = self._info
        q_view = extract_device_view(q, "q", expected_ctx=self._ctx)
        if q_view.dtype != "bfloat16":
            raise ValueError(f"q must be bfloat16, got {q_view.dtype}")
        expected_q = (info.total_q_tokens, info.num_qo_heads, info.head_dim)
        if q_view.shape != expected_q:
            raise ValueError(f"q shape {q_view.shape} != planned {expected_q}")

        k_view, v_view, num_pages, page_size, num_kv_heads, head_dim = _validate_paged_kv_pair(
            paged_kv_cache, self._kv_layout, expected_ctx=self._ctx
        )
        if page_size != info.page_size or num_kv_heads != info.num_kv_heads or head_dim != info.head_dim:
            raise ValueError(
                f"paged_kv_cache (page_size={page_size}, H_kv={num_kv_heads}, D={head_dim}) "
                f"!= planned (page_size={info.page_size}, H_kv={info.num_kv_heads}, D={info.head_dim})"
            )
        if num_pages < info.required_num_pages:
            raise ValueError(
                f"paged_kv_cache has {num_pages} pages, but planned indices require >= {info.required_num_pages}"
            )

        if out is None:
            out_obj: Any = self._ctx.empty(expected_q, dtype="bfloat16")
            out_view = extract_device_view(out_obj, "out", expected_ctx=self._ctx)
        else:
            out_obj = out
            out_view = extract_device_view(out_obj, "out", expected_ctx=self._ctx)
            if out_view.dtype != "bfloat16" or out_view.shape != expected_q:
                raise ValueError(
                    f"out must be bfloat16 {expected_q}, got {out_view.dtype} {out_view.shape}"
                )

        # Cross-segment safety: reject output aliasing q, k_cache, v_cache, or workspace
        # (protects both single-segment and multi-segment CompiledAttention uniformly).
        for src_name, src_ptr, src_bytes in (
            ("q", q_view.data_ptr, q_view.nbytes),
            ("k_cache", k_view.data_ptr, k_view.nbytes),
            ("v_cache", v_view.data_ptr, v_view.nbytes),
            ("float_workspace_buffer", self._workspace.data_ptr, self._workspace.nbytes),
        ):
            if _intervals_overlap(out_view.data_ptr, out_view.nbytes, src_ptr, src_bytes):
                raise ValueError(f"run(): out buffer must not overlap {src_name}")

        check_status(
            get_lib().fig_compiled_plan_run(
                self._plan,
                ctypes.c_uint64(q_view.data_ptr),
                ctypes.c_uint64(k_view.data_ptr),
                ctypes.c_uint64(v_view.data_ptr),
                ctypes.c_uint64(out_view.data_ptr),
            )
        )
        self._ctx._pin_op_owners(
            (q_view.owner, k_view.owner, v_view.owner, out_view.owner, self._plan_ws_owner)
        )
        return out_obj

    def record(
        self,
        q: Any,
        paged_kv_cache: Tuple[Any, Any],
        *,
        out: Any,
    ) -> Any:
        """Record a single-segment paged-attention plan flatly into an active `with ctx.graph():` capture.

        Accepts DeviceTensor / external Gaudi tensors or PatchParams for q, k_cache, v_cache, and out.
        Multi-segment plans (>1 GraphExec segment, e.g. 16K prefill) raise NotImplementedError;
        execute those explicitly outside capture via run().
        """
        if self._plan is None or self._info is None:
            raise RuntimeError("Wrapper.plan() must be called before record()")
        if not self._ctx.is_capturing:
            raise RuntimeError("Wrapper.record() must be called inside `with ctx.graph():`")
        if not isinstance(paged_kv_cache, (tuple, list)) or len(paged_kv_cache) != 2:
            raise TypeError("paged_kv_cache must be a 2-tuple (k_cache, v_cache)")
        if out is None:
            raise ValueError("Wrapper.record() requires an explicit pre-allocated or PatchParam `out`")

        info = self._info
        expected_q = (info.total_q_tokens, info.num_qo_heads, info.head_dim)
        fixed_owners: list[Any] = [self._plan_ws_owner]

        def _resolve(obj: Any, name: str, expected_shape: Optional[Tuple[int, ...]] = None) -> FigAddr:
            if isinstance(obj, PatchParam):
                if not obj.ctx.same_context(self._ctx):
                    raise ValueError(f"{name}: PatchParam belongs to a different GaudiContext")
                if obj.dtype is not None and obj.dtype != "bfloat16":
                    raise ValueError(f"{name} must be bfloat16, got {obj.dtype}")
                if expected_shape is not None and obj.shape is not None and obj.shape != expected_shape:
                    raise ValueError(f"{name} shape {obj.shape} != planned {expected_shape}")
                return obj._c_addr
            v = extract_device_view(obj, name, expected_ctx=self._ctx)
            if v.dtype != "bfloat16":
                raise ValueError(f"{name} must be bfloat16, got {v.dtype}")
            if expected_shape is not None and v.shape != expected_shape:
                raise ValueError(f"{name} shape {v.shape} != planned {expected_shape}")
            fixed_owners.append(v.owner)
            return FigAddr(addr=v.data_ptr, graph_id=0, patch_id=0, patch_offset=0)

        q_addr = _resolve(q, "q", expected_q)
        k_addr = _resolve(paged_kv_cache[0], "k_cache")
        v_addr = _resolve(paged_kv_cache[1], "v_cache")
        out_addr = _resolve(out, "out", expected_q)

        # Validate KV cache shape when concrete tensors are passed (PatchParams checked if shaped).
        for name, kv_obj in (("k_cache", paged_kv_cache[0]), ("v_cache", paged_kv_cache[1])):
            shp = kv_obj.shape if isinstance(kv_obj, PatchParam) else extract_device_view(
                kv_obj, name, expected_ctx=self._ctx
            ).shape
            if shp is not None:
                if len(shp) != 4:
                    raise ValueError(f"{name} must be 4D, got {shp}")
                if self._kv_layout == "NHD":
                    num_pages, page_size, num_kv_heads, head_dim = shp
                else:
                    num_pages, num_kv_heads, page_size, head_dim = shp
                if page_size != info.page_size or num_kv_heads != info.num_kv_heads or head_dim != info.head_dim:
                    raise ValueError(
                        f"{name} (page_size={page_size}, H_kv={num_kv_heads}, D={head_dim}) "
                        f"!= planned (page_size={info.page_size}, H_kv={info.num_kv_heads}, D={info.head_dim})"
                    )
                if num_pages < info.required_num_pages:
                    raise ValueError(
                        f"{name} has {num_pages} pages, but planned indices require >= {info.required_num_pages}"
                    )

        check_status(
            get_lib().fig_compiled_plan_record(self._plan, q_addr, k_addr, v_addr, out_addr)
        )
        self._ctx._pin_op_owners(fixed_owners)
        return out

    def end_forward(self) -> None:
        if self._plan is not None:
            plan = self._plan
            ws_owner = self._plan_ws_owner
            self._plan = None
            self._plan_ws_owner = None
            self._plan_ws_addr = 0
            self._info = None
            self._last_plan_reused_graph = False
            lib = get_lib()
            try:
                check_status(lib.fig_compiled_plan_wait(plan))
            finally:
                lib.fig_compiled_plan_destroy(plan)
                if isinstance(ws_owner, _DeviceStorage):
                    ws_owner.active_plan_count = max(0, ws_owner.active_plan_count - 1)
                self._ctx._reap_inflight()

    close = end_forward

    def __del__(self) -> None:
        try:
            self.end_forward()
        except Exception:
            pass


class BatchPrefillWithPagedKVCacheWrapper(_BasePagedKVCacheWrapper):
    """FlashInfer-compatible ragged prefill/extend wrapper over GaudiRT 48 MiB SRAM Paged Attention."""

    def plan(
        self,
        qo_indptr: Any,
        paged_kv_indptr: Any,
        paged_kv_indices: Any,
        paged_kv_last_page_len: Any,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        page_size: int,
        *,
        causal: bool = False,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: float = 0.0,
        q_data_type: Any = "bfloat16",
        kv_data_type: Any = "bfloat16",
        max_num_pages: Optional[int] = None,
        tile_q: int = 0,
        tile_k: int = 0,
    ) -> PlanInfo:
        return self._plan_impl(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            page_size,
            causal=causal,
            sm_scale=sm_scale,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            max_num_pages=max_num_pages,
            tile_q=tile_q,
            tile_k=tile_k,
        )

    begin_forward = plan
    forward = _BasePagedKVCacheWrapper.run


class BatchDecodeWithPagedKVCacheWrapper(_BasePagedKVCacheWrapper):
    """FlashInfer-compatible decode wrapper (q_len=1 per request) over GaudiRT 48 MiB SRAM Paged Attention."""

    def plan(
        self,
        indptr: Any,
        indices: Any,
        last_page_len: Any,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: float = 0.0,
        q_data_type: Any = "bfloat16",
        kv_data_type: Any = "bfloat16",
        max_num_pages: Optional[int] = None,
        tile_k: int = 0,
    ) -> PlanInfo:
        _, kvi_len = to_int32_array(indptr, "indptr")
        if kvi_len < 2:
            raise ValueError(f"indptr must have length >= 2, got {kvi_len}")
        batch_size = kvi_len - 1
        qo_indptr = list(range(batch_size + 1))
        return self._plan_impl(
            qo_indptr,
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=True,
            sm_scale=sm_scale,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            max_num_pages=max_num_pages,
            tile_q=1,
            tile_k=tile_k,
        )

    begin_forward = plan
    forward = _BasePagedKVCacheWrapper.run


def paged_attention_with_kv_cache(
    q: Any,
    paged_kv_cache: Any,
    block_tables: Any,
    seq_lens: Any,
    *,
    out: Any = None,
    kv_bucket_len: Optional[int] = None,
    kv_layout: str = "NHD",
    causal: bool = True,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: float = 0.0,
    tile_q: int = 0,
    tile_k: int = 0,
    derive_q_start: bool = True,
    q_start_offset: int = 0,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """Device-dynamic bucketed Paged Attention reading `(block_tables, seq_lens)` on device.

    Works identically in Eager mode and inside `with ctx.graph():` / `with torch.gaudi.graph():`
    with zero host `plan()` calls and zero graph re-capture when `seq_lens` grow or physical
    page IDs change within `kv_bucket_len`.

    Shapes (NHD Q/Out):
      - `q`: `[batch_size * q_len, num_qo_heads, head_dim]` (or `[batch_size, num_qo_heads, head_dim]` for decode) BF16
      - `paged_kv_cache`: `(k_cache, v_cache)` in NHD `[num_pages, page_size, num_kv_heads, head_dim]`
        or HND `[num_pages, num_kv_heads, page_size, head_dim]` BF16
      - `block_tables`: `[batch_size, max_blocks_per_seq]` INT32 on device
      - `seq_lens`: `[batch_size]` INT32 on device (each `seq_lens[b] <= kv_bucket_len`; `0` = padded slot)
    """
    from .ops import _check_tensor_meta, _resolve_operand

    if not isinstance(paged_kv_cache, (tuple, list)) or len(paged_kv_cache) != 2:
        raise ValueError("paged_attention_with_kv_cache: paged_kv_cache must be a (k_cache, v_cache) tuple")
    k_cache, v_cache = paged_kv_cache

    eff_ctx = ctx
    if eff_ctx is None:
        for cand in (q, k_cache, v_cache, block_tables, seq_lens, out):
            if isinstance(cand, DeviceTensor):
                eff_ctx = cand.ctx
                break
            if isinstance(cand, PatchParam):
                eff_ctx = cand.ctx
                break
    if eff_ctx is None:
        raise ValueError("paged_attention_with_kv_cache: ctx=GaudiContext required for external tensor views")

    q_addr, q_shp, q_dt, q_nb, q_own = _resolve_operand(q, "q", eff_ctx)
    kc_addr, kc_shp, kc_dt, kc_nb, kc_own = _resolve_operand(k_cache, "k_cache", eff_ctx)
    vc_addr, vc_shp, vc_dt, vc_nb, vc_own = _resolve_operand(v_cache, "v_cache", eff_ctx)
    bt_addr, bt_shp, bt_dt, bt_nb, bt_own = _resolve_operand(block_tables, "block_tables", eff_ctx)
    sl_addr, sl_shp, sl_dt, sl_nb, sl_own = _resolve_operand(seq_lens, "seq_lens", eff_ctx)

    if q_shp is None or len(q_shp) != 3:
        raise ValueError(f"paged_attention_with_kv_cache: q must be 3D [total_q, Hq, D], got {q_shp}")
    if kc_shp is None or len(kc_shp) != 4 or vc_shp != kc_shp:
        raise ValueError(
            f"paged_attention_with_kv_cache: k_cache/v_cache must be matching 4D tensors, got {kc_shp} vs {vc_shp}"
        )
    if bt_shp is None or len(bt_shp) != 2:
        raise ValueError(f"paged_attention_with_kv_cache: block_tables must be 2D [B, max_blocks], got {bt_shp}")
    if sl_shp is None or len(sl_shp) != 1:
        raise ValueError(f"paged_attention_with_kv_cache: seq_lens must be 1D [B], got {sl_shp}")

    batch_size = int(bt_shp[0])
    max_blocks = int(bt_shp[1])
    if batch_size <= 0 or max_blocks <= 0 or int(sl_shp[0]) != batch_size:
        raise ValueError(
            f"paged_attention_with_kv_cache: batch mismatch block_tables={bt_shp}, seq_lens={sl_shp}"
        )
    total_q, num_qo_heads, head_dim = int(q_shp[0]), int(q_shp[1]), int(q_shp[2])
    if total_q <= 0 or (total_q % batch_size) != 0:
        raise ValueError(
            f"paged_attention_with_kv_cache: total_q={total_q} must be a positive multiple of batch_size={batch_size}"
        )
    q_len = total_q // batch_size

    lay_code = _parse_kv_layout(kv_layout)
    if lay_code == FIG_KV_HND:
        max_num_pages, num_kv_heads, page_size, kv_d = (int(x) for x in kc_shp)
    else:
        max_num_pages, page_size, num_kv_heads, kv_d = (int(x) for x in kc_shp)
    if kv_d != head_dim:
        raise ValueError(f"paged_attention_with_kv_cache: head_dim mismatch q={head_dim} vs kv={kv_d}")

    if int(window_left) < -1 or int(window_left) >= (1 << 31) - 1:
        raise ValueError(f"paged_attention_with_kv_cache: window_left={window_left} out of range")
    if int(tile_q) < 0 or int(tile_k) < 0 or int(q_start_offset) < 0:
        raise ValueError("paged_attention_with_kv_cache: tile_q, tile_k, q_start_offset must be >= 0")
    eff_bucket = int(max_blocks * page_size) if kv_bucket_len is None else int(kv_bucket_len)
    if eff_bucket <= 0 or eff_bucket > (1 << 31) - 1:
        raise ValueError(f"paged_attention_with_kv_cache: kv_bucket_len must be in [1, 2^31-1], got {eff_bucket}")

    if out is None:
        if eff_ctx.is_capturing:
            raise ValueError("paged_attention_with_kv_cache: explicit out= tensor required during capture")
        out = eff_ctx.empty((total_q, num_qo_heads, head_dim), dtype="bfloat16")
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    q_min_bytes = total_q * num_qo_heads * head_dim * 2
    kv_min_bytes = max_num_pages * page_size * num_kv_heads * head_dim * 2
    _check_tensor_meta("paged_attention_with_kv_cache", "q", q_shp, q_dt, q_nb, expected_dtype="bfloat16", min_bytes=q_min_bytes)
    _check_tensor_meta("paged_attention_with_kv_cache", "k_cache", kc_shp, kc_dt, kc_nb, expected_dtype="bfloat16", min_bytes=kv_min_bytes)
    _check_tensor_meta("paged_attention_with_kv_cache", "v_cache", vc_shp, vc_dt, vc_nb, expected_dtype="bfloat16", min_bytes=kv_min_bytes)
    _check_tensor_meta("paged_attention_with_kv_cache", "block_tables", bt_shp, bt_dt, bt_nb, expected_dtype="int32", min_bytes=batch_size * max_blocks * 4)
    _check_tensor_meta("paged_attention_with_kv_cache", "seq_lens", sl_shp, sl_dt, sl_nb, expected_dtype="int32", min_bytes=batch_size * 4)
    _check_tensor_meta("paged_attention_with_kv_cache", "out", o_shp, o_dt, o_nb, expected_dtype="bfloat16", expected_numel=total_q * num_qo_heads * head_dim, min_bytes=q_min_bytes)

    cfg = FigDynamicPagedConfig(
        batch_size=batch_size,
        q_len=q_len,
        kv_bucket_len=eff_bucket,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        max_num_pages=max_num_pages,
        max_blocks_per_seq=max_blocks,
        kv_layout=lay_code,
        causal=1 if causal else 0,
        window_left=int(window_left),
        logits_soft_cap=float(logits_soft_cap),
        has_sm_scale=0 if sm_scale is None else 1,
        sm_scale=0.0 if sm_scale is None else float(sm_scale),
        tile_q=int(tile_q),
        tile_k=int(tile_k),
        derive_q_start=1 if derive_q_start else 0,
        q_start_offset=int(q_start_offset),
    )
    check_status(
        get_lib().fig_paged_attention_dynamic(
            eff_ctx.handle,
            ctypes.byref(cfg),
            q_addr,
            kc_addr,
            vc_addr,
            bt_addr,
            sl_addr,
            o_addr,
        )
    )
    eff_ctx._pin_op_owners((q_own, kc_own, vc_own, bt_own, sl_own, o_own))
    return out
