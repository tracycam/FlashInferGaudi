# SPDX-License-Identifier: Apache-2.0
"""Composable single-graph Stream Capture, PatchParam hot-patching, and replay over GaudiRT."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence, Tuple

from ._capi import FigAddr, FigGraphStats, check_status, get_lib
from .device import (
    GaudiContext,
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
    """Hot-patchable device address slot bound to a GaudiGraph (supports byte offsets & typed views)."""

    def __init__(
        self,
        ctx: GaudiContext,
        c_addr: FigAddr,
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[str] = None,
        nbytes: Optional[int] = None,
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
        return int(self._c_addr.patch_offset) == 0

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
        derived = FigAddr(
            addr=(int(self._c_addr.addr) + off) & 0xFFFFFFFFFFFFFFFF,
            graph_id=self._c_addr.graph_id,
            patch_id=self._c_addr.patch_id,
            patch_offset=int(self._c_addr.patch_offset) + off,
        )
        return PatchParam(self._ctx, derived)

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
        return PatchParam(self._ctx, self._c_addr, shape=shp, dtype=self._dtype, nbytes=nbytes)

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
        return PatchParam(self._ctx, derived, shape=shp, dtype=dt, nbytes=sz)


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
        self._fixed_owners: list[Any] = []
        self._fixed_owner_ids: set[int] = set()
        self._bound_owners: dict[int, Any] = {}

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

    def _record_fixed_owners(self, owners: Iterable[Any]) -> None:
        for obj in owners:
            if obj is None:
                continue
            oid = id(obj)
            if oid not in self._fixed_owner_ids:
                self._fixed_owner_ids.add(oid)
                self._fixed_owners.append(obj)

    def __enter__(self) -> "GaudiGraph":
        if self._handle is not None or self._capturing:
            raise RuntimeError("GaudiGraph cannot be entered more than once")
        check_status(get_lib().fig_capture_begin(self._ctx.handle))
        self._capturing = True
        self._ctx._set_active_capture(self)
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
        if owner is not None:
            self._bound_owners[int(out.patch_id)] = owner
        return PatchParam(self._ctx, out, shape=shape, dtype=dtype, nbytes=nbytes)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._capturing = False
        if self._ctx._get_active_capture() is self:
            self._ctx._set_active_capture(None)
        lib = get_lib()
        if exc_type is not None:
            lib.fig_capture_abort(self._ctx.handle)
            self._fixed_owners.clear()
            self._fixed_owner_ids.clear()
            self._bound_owners.clear()
            return
        out = ctypes.c_void_p()
        try:
            check_status(lib.fig_capture_end(self._ctx.handle, ctypes.byref(out)))
        except Exception:
            lib.fig_capture_abort(self._ctx.handle)
            self._fixed_owners.clear()
            self._fixed_owner_ids.clear()
            self._bound_owners.clear()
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
                "GaudiGraph.set_addr() must be called on the base PatchParam (patch_offset == 0)"
            )
        view = extract_device_view(tensor, "tensor", expected_ctx=self._ctx)
        if param.nbytes is not None and view.nbytes < param.nbytes:
            raise ValueError(
                f"GaudiGraph.set_addr(): buffer too small ({view.nbytes} < expected {param.nbytes} bytes)"
            )
        check_status(
            get_lib().fig_graph_set_addr(
                self._handle, param._c_addr, ctypes.c_uint64(view.data_ptr)
            )
        )
        self._bound_owners[param.patch_id] = view.owner

    def launch(self, *, ctx: Optional[GaudiContext] = None) -> None:
        if self._handle is None:
            raise RuntimeError("GaudiGraph.launch() requires a compiled graph")
        eff_ctx = self._ctx if ctx is None else ctx
        if not eff_ctx.same_context(self._ctx):
            raise ValueError("GaudiGraph.launch(): ctx belongs to a different native GaudiContext")
        check_status(get_lib().fig_graph_launch(eff_ctx.handle, self._handle))
        owners: list[Any] = list(self._fixed_owners)
        owners.extend(self._bound_owners.values())
        eff_ctx._retain_inflight(owners)

    def close(self) -> None:
        if self._handle is not None:
            h = self._handle
            self._handle = None
            self._stats = None
            self._fixed_owners.clear()
            self._fixed_owner_ids.clear()
            self._bound_owners.clear()
            get_lib().fig_graph_destroy(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
