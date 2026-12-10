# SPDX-License-Identifier: Apache-2.0
"""Minimal L3b Python binding over GaudiRT L3a multi-card scale-up Comm C11 ABI."""

from __future__ import annotations

import ctypes
from typing import Any, Callable, Optional

from ._capi import (
    GRT_OOB_ALLGATHER_FN,
    check_grt_status,
    get_lib,
    has_device_support,
)
from .device import GaudiContext, _shape_numel, extract_device_view
from .ops import _check_tensor_meta, _resolve_operand


class GaudiEvent:
    """Thin RAII wrapper around GaudiRT `grt_event_t` for cross-stream Eager & Fork-Join Graph sync."""

    def __init__(self, handle: ctypes.c_void_p) -> None:
        if not handle:
            raise ValueError("GaudiEvent: null native grt_event_t handle")
        self._handle: Optional[ctypes.c_void_p] = handle

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("GaudiEvent is closed")
        return self._handle

    def synchronize(self) -> None:
        h = self._require_handle()
        check_grt_status(get_lib().grt_event_sync(h))

    def close(self) -> None:
        if self._handle is not None:
            try:
                get_lib().grt_event_destroy(self._handle)
            except Exception:
                pass
            self._handle = None

    def __enter__(self) -> "GaudiEvent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GaudiComm:
    """Thin RAII wrapper around GaudiRT `grt_comm_t` bound to a shared `GaudiContext`.

    Exposes only the demand-driven TP path:
      - collective `register_buffer()` / `unregister_buffer()` (zero hidden staging)
      - `all_reduce(send, recv=None)` (BF16 Sum, Eager & composable outer `GaudiGraph` + `PatchParam`)
    """

    def __init__(
        self,
        ctx: GaudiContext,
        rank: int,
        world_size: int,
        oob_allgather: Callable[[bytes], bytes],
    ) -> None:
        if not isinstance(ctx, GaudiContext):
            raise TypeError("GaudiComm: ctx must be a GaudiContext")
        if not has_device_support():
            raise RuntimeError(
                "libflashinfer_gaudi.so was built with FLASHINFER_GAUDI_BUILD_DEVICE=OFF"
            )
        lib = get_lib()
        if not hasattr(lib, "grt_comm_create"):
            raise RuntimeError(
                "libgaudirt_c.so does not export grt_comm_create (rebuild GaudiRT + FlashInferGaudi)"
            )
        grt_ctx_addr = ctx.grt_handle
        if not grt_ctx_addr:
            raise RuntimeError("GaudiComm: GaudiContext has no native grt_context_t* handle")

        r = int(rank)
        ws = int(world_size)
        if ws < 2 or ws > 8:
            raise ValueError(f"GaudiComm: world_size must be in [2, 8], got {ws}")
        if r < 0 or r >= ws:
            raise ValueError(f"GaudiComm: rank {r} out of [0, {ws})")
        if not callable(oob_allgather):
            raise TypeError("GaudiComm: oob_allgather must be callable(bytes) -> bytes")

        self._ctx: Optional[GaudiContext] = ctx
        self._rank: int = r
        self._world_size: int = ws
        self._handle: Optional[ctypes.c_void_p] = None
        self._oob_exc: Optional[BaseException] = None

        def _c_oob(_user: Any, send_ptr: Any, recv_ptr: Any, elem_bytes: int) -> int:
            try:
                eb = int(elem_bytes)
                send_data = ctypes.string_at(send_ptr, eb) if eb > 0 else b""
                gathered = oob_allgather(send_data)
                if not isinstance(gathered, (bytes, bytearray, memoryview)):
                    raise TypeError("oob_allgather must return bytes-like object")
                raw = bytes(gathered)
                expected = ws * eb
                if len(raw) != expected:
                    raise ValueError(
                        f"oob_allgather returned {len(raw)} bytes, expected {expected}"
                    )
                if expected > 0:
                    ctypes.memmove(recv_ptr, raw, expected)
                return 0
            except BaseException as exc:  # pragma: no cover - surfaced after C call
                self._oob_exc = exc
                return -1

        # Pin ctypes callback trampoline for the full lifetime of grt_comm_t.
        self._oob_cb = GRT_OOB_ALLGATHER_FN(_c_oob)

        out = ctypes.c_void_p()
        rc = lib.grt_comm_create(
            ctypes.c_void_p(grt_ctx_addr),
            ctypes.c_uint32(r),
            ctypes.c_uint32(ws),
            self._oob_cb,
            None,
            ctypes.byref(out),
        )
        if rc != 0:
            exc = self._oob_exc
            self._oob_exc = None
            if exc is not None:
                raise RuntimeError(f"GaudiComm oob_allgather failed: {exc}") from exc
            check_grt_status(rc)
        self._handle = out

    @property
    def ctx(self) -> GaudiContext:
        if self._ctx is None or self._handle is None:
            raise RuntimeError("GaudiComm is closed")
        return self._ctx

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or self._ctx is None:
            raise RuntimeError("GaudiComm is closed")
        return self._handle

    def register_buffer(self, tensor: Any) -> None:
        h = self._require_handle()
        v = extract_device_view(tensor, "tensor", expected_ctx=self._ctx)
        self._oob_exc = None
        rc = get_lib().grt_comm_register_buffer(
            h, ctypes.c_uint64(v.data_ptr), ctypes.c_size_t(v.nbytes)
        )
        if rc != 0:
            exc = self._oob_exc
            self._oob_exc = None
            if exc is not None:
                raise RuntimeError(f"GaudiComm register_buffer oob_allgather failed: {exc}") from exc
            check_grt_status(rc)

    def unregister_buffer(self, tensor: Any) -> None:
        h = self._require_handle()
        v = extract_device_view(tensor, "tensor", expected_ctx=self._ctx)
        check_grt_status(
            get_lib().grt_comm_unregister_buffer(h, ctypes.c_uint64(v.data_ptr))
        )

    def record_event(self) -> GaudiEvent:
        """Record a completion/capture event on this Comm's logical Comm stream."""
        h = self._require_handle()
        lib = get_lib()
        if not hasattr(lib, "grt_event_record_comm"):
            raise RuntimeError(
                "libgaudirt_c.so does not export grt_event_record_comm (rebuild GaudiRT)"
            )
        out = ctypes.c_void_p()
        check_grt_status(lib.grt_event_record_comm(h, ctypes.byref(out)))
        return GaudiEvent(out)

    def wait_event(self, event: GaudiEvent) -> None:
        """Order this Comm's logical Comm stream after `event` (Fork edge in Eager & Graph)."""
        h = self._require_handle()
        if not isinstance(event, GaudiEvent):
            raise TypeError("GaudiComm.wait_event: event must be a GaudiEvent")
        lib = get_lib()
        if not hasattr(lib, "grt_comm_wait_event"):
            raise RuntimeError(
                "libgaudirt_c.so does not export grt_comm_wait_event (rebuild GaudiRT)"
            )
        check_grt_status(lib.grt_comm_wait_event(h, event._require_handle()))

    def all_reduce(
        self,
        send: Any,
        recv: Any = None,
        *,
        ctx: Optional[GaudiContext] = None,
        on_comm_stream: bool = False,
    ) -> Any:
        """BF16 Sum AllReduce on Compute Stream (`on_comm_stream=False`) or logical Comm stream.

        Works identically in Eager mode and inside `with ctx.graph() as g:` capture
        (supporting `PatchParam` hot-patching onto collectively registered buffers).
        When `recv is None`, executes in-place (`recv = send`).
        When `on_comm_stream=True`, executes in-place on this Comm's logical stream for
        Fork-Join Compute || Comm overlap (order with `comm.wait_event(ctx.record_event())`
        and join back via `ctx.wait_event(comm.record_event())`).
        """
        h = self._require_handle()
        eff_ctx = self._ctx if ctx is None else ctx
        if eff_ctx is None or not eff_ctx.same_context(self._ctx):
            raise ValueError("GaudiComm.all_reduce: ctx does not match this GaudiComm's GaudiContext")
        grt_ctx_addr = eff_ctx.grt_handle
        if not grt_ctx_addr:
            raise RuntimeError("GaudiComm.all_reduce: null grt_context_t* handle")

        dst = send if recv is None else recv
        s_addr, s_shp, s_dt, s_nb, s_own = _resolve_operand(send, "send", eff_ctx)
        r_addr, r_shp, r_dt, r_nb, r_own = _resolve_operand(dst, "recv", eff_ctx)
        if s_shp is None:
            raise ValueError("GaudiComm.all_reduce: send tensor must carry shape metadata")
        count = _shape_numel(s_shp)
        _check_tensor_meta(
            "GaudiComm.all_reduce",
            "send",
            s_shp,
            s_dt,
            s_nb,
            expected_dtype="bfloat16",
            min_bytes=count * 2,
        )
        _check_tensor_meta(
            "GaudiComm.all_reduce",
            "recv",
            r_shp,
            r_dt,
            r_nb,
            expected_dtype="bfloat16",
            expected_numel=count,
            min_bytes=count * 2,
        )
        lib = get_lib()
        if on_comm_stream:
            if not hasattr(lib, "grt_comm_all_reduce_bf16_sum_on_comm_stream"):
                raise RuntimeError(
                    "libgaudirt_c.so does not export grt_comm_all_reduce_bf16_sum_on_comm_stream "
                    "(rebuild GaudiRT)"
                )
            fn = lib.grt_comm_all_reduce_bf16_sum_on_comm_stream
        else:
            fn = lib.grt_comm_all_reduce_bf16_sum
        check_grt_status(
            fn(
                h,
                ctypes.c_void_p(grt_ctx_addr),
                s_addr,
                r_addr,
                ctypes.c_size_t(count),
            )
        )
        eff_ctx._pin_op_owners((s_own, r_own))
        return dst

    def close(self) -> None:
        if self._handle is not None:
            try:
                get_lib().grt_comm_destroy(self._handle)
            except Exception:
                pass
            self._handle = None
        self._ctx = None
        self._oob_cb = None

    def __enter__(self) -> "GaudiComm":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
