# SPDX-License-Identifier: Apache-2.0
"""Composable single-graph Stream Capture, PatchParam hot-patching, and replay over GaudiRT."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

from ._capi import FIG_RELEASE_FN, FigAddr, FigGraphStats, check_status, get_lib
from .device import (
    GaudiContext,
    _DeviceStorage,
    _RELEASE_EXT_PIN_CB,
    _alloc_ext_pin,
    _cancel_ext_pin,
    _shape_numel,
    dtype_itemsize,
    extract_device_view,
    normalize_dtype,
)


@dataclass(frozen=True)
class GraphStats:
    num_mme_ops: int
    num_tpc_ops: int
    num_edma_ops: int
    num_virtual_sob_waits: int
    immutable_blob_bytes: int
    patched_blob_bytes: int
    peak_capture_sram_bytes: int

    @classmethod
    def _from_c(cls, s: FigGraphStats) -> "GraphStats":
        return cls(
            num_mme_ops=int(s.num_mme_ops),
            num_tpc_ops=int(s.num_tpc_ops),
            num_edma_ops=int(s.num_edma_ops),
            num_virtual_sob_waits=int(s.num_virtual_sob_waits),
            immutable_blob_bytes=int(s.immutable_blob_bytes),
            patched_blob_bytes=int(s.patched_blob_bytes),
            peak_capture_sram_bytes=int(s.peak_capture_sram_bytes),
        )


class PatchParam:
    """Hot-patchable device address slot bound to a GaudiGraph (supports byte offsets & typed views).

    Only the root PatchParam returned by `GaudiGraph.param_addr()` (`is_base == True`) may be
    rebound via `GaudiGraph.set_addr()`. Derived views/slices (even at byte offset 0) always have
    `is_base == False`, preventing a narrow slice from shrinking the whole slot's capacity check.
    """

    def __init__(
        self,
        ctx: GaudiContext,
        c_addr: FigAddr,
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[str] = None,
        nbytes: Optional[int] = None,
        is_root: bool = False,
    ) -> None:
        self._ctx = ctx
        self._c_addr = FigAddr(
            addr=int(c_addr.addr),
            graph_id=int(c_addr.graph_id),
            patch_id=int(c_addr.patch_id),
            patch_offset=int(c_addr.patch_offset),
        )
        self._shape = tuple(int(d) for d in shape) if shape is not None else None
        self._dtype = normalize_dtype(dtype) if dtype is not None else None
        self._nbytes = int(nbytes) if nbytes is not None else None
        self._is_root = bool(is_root)

    @property
    def ctx(self) -> GaudiContext:
        return self._ctx

    @property
    def graph_id(self) -> int:
        return int(self._c_addr.graph_id)

    @property
    def patch_id(self) -> int:
        return int(self._c_addr.patch_id)

    @property
    def patch_offset(self) -> int:
        return int(self._c_addr.patch_offset)

    @property
    def is_base(self) -> bool:
        return self._is_root and int(self._c_addr.patch_offset) == 0

    @property
    def shape(self) -> Optional[Tuple[int, ...]]:
        return self._shape

    @property
    def dtype(self) -> Optional[str]:
        return self._dtype

    @property
    def nbytes(self) -> Optional[int]:
        return self._nbytes

    def byte_offset(self, offset: int) -> "PatchParam":
        off = int(offset)
        if int(self._c_addr.patch_offset) + off < 0:
            raise ValueError(f"PatchParam.byte_offset: resulting offset < 0 ({self._c_addr.patch_offset} + {off})")
        derived = FigAddr(
            addr=(int(self._c_addr.addr) + off) & 0xFFFFFFFFFFFFFFFF,
            graph_id=self._c_addr.graph_id,
            patch_id=self._c_addr.patch_id,
            patch_offset=int(self._c_addr.patch_offset) + off,
        )
        return PatchParam(self._ctx, derived, is_root=False)

    def __add__(self, offset: int) -> "PatchParam":
        return self.byte_offset(offset)

    def view(self, *shape: int) -> "PatchParam":
        shp = tuple(int(d) for d in shape)
        if self._shape is not None and _shape_numel(shp) != _shape_numel(self._shape):
            raise ValueError(f"Cannot view PatchParam shape {self._shape} as {shp}")
        nbytes = (
            _shape_numel(shp) * dtype_itemsize(self._dtype)
            if self._dtype is not None
            else self._nbytes
        )
        return PatchParam(
            self._ctx, self._c_addr, shape=shp, dtype=self._dtype, nbytes=nbytes, is_root=False
        )

    def slice(self, byte_offset: int, shape: Sequence[int], dtype: Any) -> "PatchParam":
        """Create a typed sub-view sharing the same underlying PatchSlot at +byte_offset."""
        off = int(byte_offset)
        dt = normalize_dtype(dtype)
        shp = tuple(int(d) for d in shape)
        sz = _shape_numel(shp) * dtype_itemsize(dt)
        if off < 0:
            raise ValueError(f"PatchParam.slice: negative byte_offset={off}")
        if self._nbytes is not None and off + sz > self._nbytes:
            raise ValueError(
                f"PatchParam.slice([{off}, {off + sz})) exceeds base nbytes={self._nbytes}"
            )
        derived = FigAddr(
            addr=(int(self._c_addr.addr) + off) & 0xFFFFFFFFFFFFFFFF,
            graph_id=self._c_addr.graph_id,
            patch_id=self._c_addr.patch_id,
            patch_offset=int(self._c_addr.patch_offset) + off,
        )
        return PatchParam(self._ctx, derived, shape=shp, dtype=dt, nbytes=sz, is_root=False)


class GaudiGraph:
    """Single-graph bare-metal Gaudi2 Stream Capture & Replay handle.

    Usage:
        with ctx.graph() as g:
            p_x = g.param_addr(x)
            p_out = g.param_addr(out)
            gemm(p_x, weight, p_out, trans_b=True)
        g.set_addr(p_x, x_next)
        g.launch()
    """

    def __init__(self, ctx: GaudiContext) -> None:
        self._ctx: GaudiContext = ctx
        self._handle: Optional[ctypes.c_void_p] = None
        self._stats: Optional[GraphStats] = None
        self._capturing: bool = False
        # Slot-owned capacity floor (never shrinkable via derived views/slices);
        # reinforced by native C++ `fig_graph_slot_required_bytes` & `fig_graph_set_addr_checked`.
        self._slot_min_bytes: dict[int, int] = {}
        # Legacy pure-host stub fallback for external owners when C++ pin API is absent.
        self._legacy_bound_owners: dict[int, Any] = {}

    @property
    def ctx(self) -> GaudiContext:
        return self._ctx

    @property
    def is_compiled(self) -> bool:
        return self._handle is not None

    @property
    def stats(self) -> GraphStats:
        if self._stats is None:
            raise RuntimeError("GaudiGraph has not been compiled yet (or has been closed)")
        return self._stats

    def slot_required_bytes(self, param: PatchParam) -> int:
        """Minimum buffer size in bytes required by this graph for `param`'s underlying PatchSlot."""
        py_req = self._slot_min_bytes.get(param.patch_id, 0)
        if self._handle is not None:
            fn = getattr(get_lib(), "fig_graph_slot_required_bytes", None)
            if fn is not None:
                c_req = int(fn(self._handle, param._c_addr))
                return max(py_req, c_req)
        return py_req

    def __enter__(self) -> "GaudiGraph":
        if self._handle is not None or self._capturing:
            raise RuntimeError("GaudiGraph cannot be entered more than once")
        check_status(get_lib().fig_capture_begin(self._ctx.handle))
        self._capturing = True
        return self

    def param_addr(self, initial: Optional[Any] = None) -> PatchParam:
        if not self._capturing:
            raise RuntimeError("GaudiGraph.param_addr() can only be called inside `with ctx.graph():`")
        initial_ptr = 0
        shape: Optional[Tuple[int, ...]] = None
        dtype: Optional[str] = None
        nbytes: Optional[int] = None
        owner: Any = None
        if initial is not None:
            view = extract_device_view(initial, "initial", expected_ctx=self._ctx)
            initial_ptr = view.data_ptr
            shape = view.shape
            dtype = view.dtype
            nbytes = view.nbytes
            owner = view.owner

        out = FigAddr()
        check_status(
            get_lib().fig_capture_param_addr(
                self._ctx.handle, ctypes.c_uint64(initial_ptr), ctypes.byref(out)
            )
        )
        pid = int(out.patch_id)
        if nbytes is not None:
            self._slot_min_bytes[pid] = max(self._slot_min_bytes.get(pid, 0), nbytes)
        if owner is not None:
            if hasattr(get_lib(), "fig_context_pin_external"):
                if not isinstance(owner, _DeviceStorage):
                    self._ctx._pin_op_owners((owner,))
            else:
                self._legacy_bound_owners[pid] = owner
        return PatchParam(self._ctx, out, shape=shape, dtype=dtype, nbytes=nbytes, is_root=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._capturing = False
        lib = get_lib()
        if exc_type is not None:
            lib.fig_capture_abort(self._ctx.handle)
            self._slot_min_bytes.clear()
            self._legacy_bound_owners.clear()
            return
        out = ctypes.c_void_p()
        try:
            check_status(lib.fig_capture_end(self._ctx.handle, ctypes.byref(out)))
        except Exception:
            lib.fig_capture_abort(self._ctx.handle)
            self._slot_min_bytes.clear()
            self._legacy_bound_owners.clear()
            raise
        self._handle = out
        st = FigGraphStats()
        check_status(lib.fig_graph_stats(self._handle, ctypes.byref(st)))
        self._stats = GraphStats._from_c(st)

    def set_addr(self, param: PatchParam, tensor: Any) -> None:
        if self._handle is None:
            raise RuntimeError("GaudiGraph.set_addr() requires a compiled graph")
        if not isinstance(param, PatchParam):
            raise TypeError("GaudiGraph.set_addr() expects a PatchParam")
        if not param.is_base:
            raise ValueError(
                "GaudiGraph.set_addr() must be called on the root PatchParam returned by "
                "param_addr(), not a derived view or slice"
            )
        view = extract_device_view(tensor, "tensor", expected_ctx=self._ctx)
        req_bytes = self.slot_required_bytes(param)
        if req_bytes > 0 and view.nbytes < req_bytes:
            raise ValueError(
                f"GaudiGraph.set_addr(): buffer too small for PatchSlot #{param.patch_id} "
                f"({view.nbytes} < required {req_bytes} bytes)"
            )

        lib = get_lib()
        checked_fn = getattr(lib, "fig_graph_set_addr_checked", None)
        if checked_fn is not None:
            is_ext = view.owner is not None and not isinstance(view.owner, _DeviceStorage)
            tok = 0
            tok_ptr = ctypes.c_void_p(0)
            cb = FIG_RELEASE_FN(0)
            if is_ext:
                tok, tok_ptr = _alloc_ext_pin(view.owner)
                cb = _RELEASE_EXT_PIN_CB
            rc = checked_fn(
                self._handle,
                param._c_addr,
                ctypes.c_uint64(view.data_ptr),
                ctypes.c_size_t(view.nbytes),
                tok_ptr,
                cb,
            )
            if rc != 0:
                if is_ext:
                    _cancel_ext_pin(tok)
                check_status(rc)
        else:
            check_status(
                lib.fig_graph_set_addr(
                    self._handle, param._c_addr, ctypes.c_uint64(view.data_ptr)
                )
            )
            self._legacy_bound_owners[param.patch_id] = view.owner

    def launch(self, *, ctx: Optional[GaudiContext] = None) -> None:
        if self._handle is None:
            raise RuntimeError("GaudiGraph.launch() requires a compiled graph")
        eff_ctx = self._ctx if ctx is None else ctx
        if not eff_ctx.same_context(self._ctx):
            raise ValueError("GaudiGraph.launch(): ctx belongs to a different native GaudiContext")
        lib = get_lib()
        check_status(lib.fig_graph_launch(eff_ctx.handle, self._handle))
        # On native C++ builds, FigContextImpl retains all fixed buffers, bound PatchSlot
        # buffers, and ExternalPins per launched submission automatically (single FFI call!).
        if not hasattr(lib, "fig_context_pin_external") and self._legacy_bound_owners:
            eff_ctx._retain_inflight(self._legacy_bound_owners.values())

    def close(self) -> None:
        if self._handle is not None:
            h = self._handle
            self._handle = None
            self._stats = None
            self._slot_min_bytes.clear()
            self._legacy_bound_owners.clear()
            get_lib().fig_graph_destroy(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
