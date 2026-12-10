# SPDX-License-Identifier: Apache-2.0
"""Single-card Gaudi2 shared native context, RAII DeviceTensor, and BF16/host interop helpers."""

from __future__ import annotations

import array
from collections import deque
import ctypes
from dataclasses import dataclass
import struct
from typing import Any, Iterable, Optional, Sequence, Tuple

from ._capi import (
    FIG_DTYPE_BF16,
    FIG_DTYPE_FP8_143,
    FIG_DTYPE_FP32,
    FIG_DTYPE_INT32,
    FIG_DTYPE_UINT8,
    FIG_RELEASE_FN,
    check_status,
    get_lib,
    has_device_support,
)

_DTYPE_ITEMSIZE = {
    "bfloat16": 2,
    "int32": 4,
    "float32": 4,
    "uint8": 1,
    "fp8_143": 1,
}

_DTYPE_ENUM = {
    "bfloat16": FIG_DTYPE_BF16,
    "float32": FIG_DTYPE_FP32,
    "int32": FIG_DTYPE_INT32,
    "uint8": FIG_DTYPE_UINT8,
    "fp8_143": FIG_DTYPE_FP8_143,
}

_DTYPE_ALIASES = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "int32": "int32",
    "i32": "int32",
    "torch.int32": "int32",
    "float32": "float32",
    "f32": "float32",
    "torch.float32": "float32",
    "uint8": "uint8",
    "u8": "uint8",
    "torch.uint8": "uint8",
    "fp8_143": "fp8_143",
    "fp8": "fp8_143",
    "float8_e4m3fn": "fp8_143",
    "torch.float8_e4m3fn": "fp8_143",
}

_ALLOWED_GAUDI_DEVICE_TYPES = frozenset({"hpu", "gaudi", "gaudirt", "privateuseone"})

# Native-owned external Python object pin registry (single source of truth in C++ FigContextImpl).
_EXT_PINS: dict[int, Any] = {}
_NEXT_EXT_PIN_ID: int = 1


def _release_ext_pin_impl(token: Any, pins: dict[int, Any] = _EXT_PINS) -> None:
    try:
        key = int(token or 0)
        if key:
            pins.pop(key, None)
    except Exception:
        pass


_RELEASE_EXT_PIN_CB = FIG_RELEASE_FN(_release_ext_pin_impl)


def _alloc_ext_pin(obj: Any) -> Tuple[int, ctypes.c_void_p]:
    global _NEXT_EXT_PIN_ID
    tok = _NEXT_EXT_PIN_ID
    _NEXT_EXT_PIN_ID += 1
    _EXT_PINS[tok] = obj
    return tok, ctypes.c_void_p(tok)


def _cancel_ext_pin(tok: int) -> None:
    _EXT_PINS.pop(tok, None)


def normalize_dtype(dtype: Any) -> str:
    key = str(dtype).lower()
    if key in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[key]
    raise ValueError(f"Unsupported dtype: {dtype!r} (expected bfloat16, int32, float32, or uint8)")


def dtype_itemsize(dtype: str) -> int:
    return _DTYPE_ITEMSIZE[normalize_dtype(dtype)]


def dtype_to_fig_enum(dtype: Any) -> int:
    return _DTYPE_ENUM[normalize_dtype(dtype)]


def _shape_numel(shape: Sequence[int]) -> int:
    if not shape:
        return 1
    total = 1
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"Invalid tensor dimension: {d!r}")
        total *= d
    return total


def float32_to_bf16_u16_bytes(values: Any) -> bytes:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 uint16 little-endian bytes."""
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        t = values.detach().cpu().contiguous()
        if str(t.dtype) == "torch.bfloat16":
            import torch  # type: ignore

            return t.view(torch.uint16).numpy().tobytes()
        values = t.float().numpy()

    try:
        import numpy as np  # type: ignore

        arr = np.ascontiguousarray(values, dtype=np.float32)
        u32 = arr.view(np.uint32)
        nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        safe_u32 = np.where(nan_mask, np.uint32(0), u32)
        lsb = (safe_u32 >> np.uint32(16)) & np.uint32(1)
        rounded = (safe_u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
        bf16 = np.where(nan_mask, np.uint32(0x7FC0), rounded).astype(np.uint16)
        return bf16.tobytes()
    except ImportError:
        pass

    flat = _flatten_floats(values)
    out = array.array("H")
    for f in flat:
        u = struct.unpack("<I", struct.pack("<f", float(f)))[0]
        if (u & 0x7FFFFFFF) > 0x7F800000:
            out.append(0x7FC0)
        else:
            out.append(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
    return out.tobytes()


def bf16_u16_bytes_to_float32_list(raw: bytes) -> list[float]:
    u16 = array.array("H")
    u16.frombytes(raw)
    return [struct.unpack("<f", struct.pack("<I", (v << 16)))[0] for v in u16]


def bf16_u16_bytes_to_numpy_f32(raw: bytes, shape: Tuple[int, ...]) -> Any:
    import numpy as np  # type: ignore

    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def _flatten_floats(obj: Any) -> list[float]:
    if isinstance(obj, (int, float)):
        return [float(obj)]
    out: list[float] = []
    for item in obj:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten_floats(item))
        else:
            out.append(float(item))
    return out


def _float32_to_bytes(values: Any, dt: str) -> bytes:
    if dt == "bfloat16":
        return float32_to_bf16_u16_bytes(values)
    if dt == "float32":
        try:
            import numpy as np  # type: ignore

            return np.ascontiguousarray(values, dtype=np.float32).tobytes()
        except ImportError:
            return array.array("f", _flatten_floats(values)).tobytes()
    raise ValueError(f"float32 conversion only supports bfloat16 or float32, got {dt}")


def to_int32_array(seq: Any, name: str) -> Tuple[ctypes.Array, int]:
    """Convert host 1D integer sequence / numpy array / torch tensor into contiguous c_int32 array."""
    if hasattr(seq, "detach") and hasattr(seq, "cpu"):
        t = seq.detach().cpu().contiguous()
        if t.is_floating_point() or str(t.dtype) == "torch.bool":
            raise ValueError(f"{name}: expected integer tensor, got {t.dtype}")
        if t.ndim != 1:
            raise ValueError(f"{name}: expected 1D tensor, got shape {tuple(t.shape)}")
        vals = t.tolist()
    elif hasattr(seq, "dtype") and hasattr(seq, "ndim"):
        import numpy as np  # type: ignore

        arr = np.asarray(seq)
        if arr.ndim != 1:
            raise ValueError(f"{name}: expected 1D array, got shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name}: expected integer dtype, got {arr.dtype}")
        if arr.size > 0 and (int(arr.min()) < -(1 << 31) or int(arr.max()) > (1 << 31) - 1):
            raise ValueError(f"{name}: value out of int32 range")
        c_arr = np.ascontiguousarray(arr, dtype=np.int32)
        n = int(c_arr.size)
        buf = (ctypes.c_int32 * n)()
        if n > 0:
            ctypes.memmove(buf, c_arr.ctypes.data, n * 4)
        return buf, n
    else:
        if isinstance(seq, (str, bytes)):
            raise ValueError(f"{name}: expected 1D integer sequence")
        vals = list(seq)

    n = len(vals)
    buf = (ctypes.c_int32 * n)()
    for i, v in enumerate(vals):
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{name}[{i}]: expected int, got {type(v).__name__}")
        if v < -(1 << 31) or v > (1 << 31) - 1:
            raise ValueError(f"{name}[{i}]={v} out of int32 range")
        buf[i] = v
    return buf, n


def _parse_device_spec(dev: Any, name: str) -> Tuple[str, Optional[int]]:
    if hasattr(dev, "type"):
        dev_type = str(dev.type).strip().lower()
        idx_raw = getattr(dev, "index", None)
        if idx_raw is None:
            return dev_type, None
        if isinstance(idx_raw, bool) or not isinstance(idx_raw, int) or idx_raw < 0:
            raise ValueError(f"{name}: invalid tensor device index {idx_raw!r}")
        return dev_type, idx_raw

    text = str(dev).strip().lower()
    if not text:
        raise ValueError(f"{name}: empty tensor device specification")
    if ":" in text:
        dev_type, idx_str = text.split(":", 1)
        dev_type = dev_type.strip()
        try:
            idx = int(idx_str.strip())
        except ValueError as exc:
            raise ValueError(f"{name}: invalid tensor device {dev!r}") from exc
        if idx < 0:
            raise ValueError(f"{name}: invalid negative device index in {dev!r}")
        return dev_type, idx
    return text, None


def _validate_external_device(
    obj: Any, name: str, expected_ctx: Optional["GaudiContext"]
) -> None:
    if bool(getattr(obj, "is_cpu", False)):
        raise ValueError(f"{name}: CPU tensor cannot be passed to Gaudi2 device API")
    dev = getattr(obj, "device", None)
    if dev is not None:
        dev_type, dev_idx = _parse_device_spec(dev, name)
        if dev_type not in _ALLOWED_GAUDI_DEVICE_TYPES:
            raise ValueError(
                f"{name}: unsupported tensor device {dev!r} "
                f"(expected Gaudi device in {sorted(_ALLOWED_GAUDI_DEVICE_TYPES)})"
            )
        if dev_idx is not None and expected_ctx is not None and dev_idx != expected_ctx.module_id:
            raise ValueError(
                f"{name}: tensor is on device index {dev_idx}, "
                f"but GaudiContext targets module_id={expected_ctx.module_id}"
            )


def _same_context(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    id_a = getattr(a, "_context_id", 0)
    id_b = getattr(b, "_context_id", 0)
    return bool(id_a and id_b and id_a == id_b)


@dataclass(frozen=True)
class DeviceBufferView:
    data_ptr: int
    shape: Tuple[int, ...]
    dtype: str
    nbytes: int
    ctx: Optional["GaudiContext"]
    owner: Any = None


def extract_device_view(
    obj: Any, name: str, *, expected_ctx: Optional["GaudiContext"] = None
) -> DeviceBufferView:
    """Accept DeviceTensor or any contiguous Gaudi device object exposing data_ptr/shape/dtype."""
    if isinstance(obj, DeviceTensor):
        if expected_ctx is not None and not _same_context(obj.ctx, expected_ctx):
            raise ValueError(
                f"{name}: DeviceTensor belongs to a different native GaudiContext "
                f"(module_id={obj.ctx.module_id}, ctx_id={obj.ctx.context_id} != "
                f"module_id={expected_ctx.module_id}, ctx_id={expected_ctx.context_id})"
            )
        return DeviceBufferView(
            data_ptr=obj.data_ptr(),
            shape=obj.shape,
            dtype=obj.dtype,
            nbytes=obj.nbytes,
            ctx=obj.ctx,
            owner=obj._storage,
        )
    if not (hasattr(obj, "data_ptr") and hasattr(obj, "shape") and hasattr(obj, "dtype")):
        raise TypeError(
            f"{name}: expected DeviceTensor or device tensor with .data_ptr()/.shape/.dtype"
        )
    _validate_external_device(obj, name, expected_ctx)
    if hasattr(obj, "is_contiguous") and not obj.is_contiguous():
        raise ValueError(f"{name}: device tensor must be contiguous")
    shape = tuple(int(d) for d in obj.shape)
    dtype = normalize_dtype(obj.dtype)
    ptr = int(obj.data_ptr())
    nbytes = _shape_numel(shape) * dtype_itemsize(dtype)
    if nbytes > 0 and ptr == 0:
        raise ValueError(f"{name}: null device pointer")
    ctx = getattr(obj, "ctx", None)
    if expected_ctx is not None and ctx is not None and not _same_context(ctx, expected_ctx):
        raise ValueError(f"{name}: external tensor belongs to a different native GaudiContext")
    return DeviceBufferView(
        data_ptr=ptr, shape=shape, dtype=dtype, nbytes=nbytes, ctx=ctx, owner=obj
    )


class _DeviceStorage:
    """Ref-counted owner of a single C++ fig_buffer_t allocation shared by a tensor and its views/slices."""

    def __init__(self, ctx: "GaudiContext", buf_handle: ctypes.c_void_p) -> None:
        self.ctx = ctx
        self.buf: Optional[ctypes.c_void_p] = buf_handle
        lib = get_lib()
        self.base_addr = int(lib.fig_buffer_addr(buf_handle))
        self.alloc_size = int(lib.fig_buffer_size(buf_handle))
        self.user_freed = False
        self.last_submit_seq = 0
        self.active_plan_count = 0

    @property
    def is_live(self) -> bool:
        return (not self.user_freed) and (self.buf is not None)

    def _release_c_handle_now(self) -> None:
        if self.buf is not None:
            h = self.buf
            self.buf = None
            self.base_addr = 0
            get_lib().fig_buffer_free(h)

    def request_free(self) -> None:
        """Explicit user free(): invalidate immediately in Python, defer C free while in-flight/pinned."""
        self.user_freed = True
        if self.buf is None:
            return
        self.ctx._reap_inflight()
        if self.active_plan_count > 0 or self.last_submit_seq > self.ctx._completed_seq:
            self.ctx._defer_storage_release(self)
        else:
            self._release_c_handle_now()

    def __del__(self) -> None:
        try:
            self._release_c_handle_now()
        except Exception:
            pass


class GaudiContext:
    """Single-card Gaudi2 L3a shared native execution context.

    Multiple peer frontends (standalone Python and future PyTorch PrivateUse1) can share
    the exact same underlying native Device, Compute Stream, KernelCache, SramArena, and
    storage-lifetime registry via GaudiContext.borrow() / GaudiContext.from_native_handle().
    """

    def __init__(
        self,
        module_id: int = 2,
        *,
        aot_dir: str = "",
        include_dir: str = "",
        cache_dir: str = "",
        _retained_handle: Optional[ctypes.c_void_p] = None,
    ) -> None:
        if not has_device_support():
            raise RuntimeError(
                "libflashinfer_gaudi.so was built with FLASHINFER_GAUDI_BUILD_DEVICE=OFF"
            )
        lib = get_lib()
        if _retained_handle is not None:
            out = _retained_handle
            mod_fn = getattr(lib, "fig_context_module_id", None)
            self.module_id = int(mod_fn(out)) if mod_fn is not None else int(module_id)
        else:
            out = ctypes.c_void_p()
            rc = lib.fig_context_create(
                ctypes.c_uint32(module_id),
                aot_dir.encode("utf-8") if aot_dir else b"",
                include_dir.encode("utf-8") if include_dir else b"",
                cache_dir.encode("utf-8") if cache_dir else b"",
                ctypes.byref(out),
            )
            check_status(rc)
            self.module_id = int(module_id)

        self._handle: Optional[ctypes.c_void_p] = out
        id_fn = getattr(lib, "fig_context_id", None)
        self._context_id: int = int(id_fn(out)) if id_fn is not None else id(self)
        self._completed_seq: int = 0
        self._inflight_refs: deque[Tuple[int, Tuple[Any, ...]]] = deque()
        self._deferred_frees: list[_DeviceStorage] = []

    @classmethod
    def borrow(cls, other: "GaudiContext") -> "GaudiContext":
        """Retain an additional handle sharing the exact same native Gaudi2 context and stream."""
        if not isinstance(other, GaudiContext):
            raise TypeError("GaudiContext.borrow expects a GaudiContext instance")
        return cls.from_native_handle(other.handle, module_id=other.module_id)

    @classmethod
    def from_native_handle(
        cls, native_handle: Any, *, module_id: int = 0
    ) -> "GaudiContext":
        """Retain a raw C fig_context_t* pointer (int or c_void_p) as a shared GaudiContext."""
        if not has_device_support():
            raise RuntimeError(
                "libflashinfer_gaudi.so was built with FLASHINFER_GAUDI_BUILD_DEVICE=OFF"
            )
        raw_ptr = (
            native_handle
            if isinstance(native_handle, ctypes.c_void_p)
            else ctypes.c_void_p(int(native_handle))
        )
        if not raw_ptr.value:
            raise ValueError("from_native_handle: null fig_context_t* handle")
        out = ctypes.c_void_p()
        check_status(get_lib().fig_context_retain(raw_ptr, ctypes.byref(out)))
        return cls(module_id=module_id, _retained_handle=out)

    @classmethod
    def from_grt_handle(cls, grt_handle: Any, *, module_id: int = 0) -> "GaudiContext":
        """Retain a shared GaudiRT L3a `grt_context_t*` handle owned by a peer frontend (e.g., torch-gaudirt)."""
        if not has_device_support():
            raise RuntimeError(
                "libflashinfer_gaudi.so was built with FLASHINFER_GAUDI_BUILD_DEVICE=OFF"
            )
        raw_ptr = (
            grt_handle
            if isinstance(grt_handle, ctypes.c_void_p)
            else ctypes.c_void_p(int(grt_handle))
        )
        if not raw_ptr.value:
            raise ValueError("from_grt_handle: null grt_context_t* handle")
        out = ctypes.c_void_p()
        check_status(get_lib().fig_context_from_grt(raw_ptr, ctypes.byref(out)))
        return cls(module_id=module_id, _retained_handle=out)

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("GaudiContext is closed")
        return self._handle

    @property
    def native_handle(self) -> int:
        return int(self.handle.value or 0)

    @property
    def grt_handle(self) -> int:
        """Underlying shared GaudiRT L3a `grt_context_t*` address for zero-copy peer frontend interop."""
        fn = getattr(get_lib(), "fig_context_grt_handle", None)
        if fn is None:
            return 0
        ptr = fn(self.handle)
        return int(ptr or 0)

    @property
    def context_id(self) -> int:
        return self._context_id

    @property
    def handle_count(self) -> int:
        fn = getattr(get_lib(), "fig_context_handle_count", None)
        return int(fn(self.handle)) if fn is not None else 1

    def same_context(self, other: Any) -> bool:
        return _same_context(self, other)

    @property
    def device(self) -> str:
        return f"gaudi:{self.module_id}"

    @property
    def last_submit_seq(self) -> int:
        return int(get_lib().fig_context_last_submit_seq(self.handle))

    @property
    def sram_capacity(self) -> int:
        return int(get_lib().fig_context_sram_capacity(self.handle))

    @property
    def sram_used(self) -> int:
        return int(get_lib().fig_context_sram_used(self.handle))

    @property
    def hbm_allocated_bytes(self) -> int:
        return int(get_lib().fig_context_hbm_allocated_bytes(self.handle))

    @property
    def hbm_peak_bytes(self) -> int:
        return int(get_lib().fig_context_hbm_peak_bytes(self.handle))

    @property
    def capture_id(self) -> int:
        fn = getattr(get_lib(), "fig_context_capture_id", None)
        if fn is not None:
            return int(fn(self.handle))
        return 1 if self.is_capturing else 0

    @property
    def is_capturing(self) -> bool:
        fn = getattr(get_lib(), "fig_context_is_capturing", None)
        if fn is None:
            return False
        return bool(fn(self.handle) == 1)

    @property
    def captured_tpc_ops(self) -> int:
        return int(get_lib().fig_context_captured_tpc_ops(self.handle))

    @property
    def captured_mme_ops(self) -> int:
        return int(get_lib().fig_context_captured_mme_ops(self.handle))

    def graph(self) -> Any:
        """Return a composable single-graph Stream Capture context manager (`with ctx.graph() as g:`)."""
        from .graph import GaudiGraph

        return GaudiGraph(self)

    def _reap_inflight(self) -> None:
        if self._handle is None:
            return
        done = int(get_lib().fig_context_poll_completed_seq(self._handle))
        if done > self._completed_seq:
            self._completed_seq = done
        while self._inflight_refs and self._inflight_refs[0][0] <= self._completed_seq:
            self._inflight_refs.popleft()
        if self._deferred_frees:
            still_pending: list[_DeviceStorage] = []
            for st in self._deferred_frees:
                if st.active_plan_count == 0 and st.last_submit_seq <= self._completed_seq:
                    st._release_c_handle_now()
                else:
                    still_pending.append(st)
            self._deferred_frees = still_pending

    def _defer_storage_release(self, storage: _DeviceStorage) -> None:
        if storage not in self._deferred_frees:
            self._deferred_frees.append(storage)

    def _pin_op_owners(self, owners: Iterable[Any]) -> None:
        """Retain non-managed external Python owners in C++ native context (single source of truth).

        Native `DeviceTensor` (`_DeviceStorage`) buffers are already retained by C++ `FigContextImpl`
        (via `shared_ptr<FigBufferImpl>` in active captures and in-flight submissions). External Python
        objects are pinned directly into the active capture (keyed by native `capture_id`) or into the
        most recent Eager submission, eliminating Python-side capture/lifetime split-brain across frontends.
        """
        if self._handle is None:
            return
        lib = get_lib()
        pin_fn = getattr(lib, "fig_context_pin_external", None)
        if pin_fn is None:
            # Pure-host legacy stub fallback (no C++ FigContextImpl backing).
            if not self.is_capturing:
                self._retain_inflight(owners)
            return

        cap_id = self.capture_id
        seen_ids: set[int] = set()
        for obj in owners:
            if obj is None or isinstance(obj, _DeviceStorage):
                continue
            oid = id(obj)
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            tok, tok_ptr = _alloc_ext_pin(obj)
            rc = pin_fn(self._handle, ctypes.c_uint64(cap_id), tok_ptr, _RELEASE_EXT_PIN_CB)
            if rc != 0:
                _cancel_ext_pin(tok)
                check_status(rc)

    def _retain_inflight(self, owners: Iterable[Any]) -> None:
        if self._handle is None:
            return
        seq = int(get_lib().fig_context_last_submit_seq(self._handle))
        kept: list[Any] = []
        seen_ids: set[int] = set()
        for obj in owners:
            if obj is None:
                continue
            oid = id(obj)
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            if isinstance(obj, _DeviceStorage) and seq > obj.last_submit_seq:
                obj.last_submit_seq = seq
            kept.append(obj)
        if kept:
            self._inflight_refs.append((seq, tuple(kept)))
        self._reap_inflight()

    def record_event(self) -> Any:
        """Record a completion/capture event on this context's Compute Stream."""
        from .comm import GaudiEvent
        from ._capi import check_grt_status

        grt_h = self.grt_handle
        if not grt_h:
            raise RuntimeError("GaudiContext.record_event: null grt_context_t* handle")
        lib = get_lib()
        if not hasattr(lib, "grt_event_record_compute"):
            raise RuntimeError(
                "libgaudirt_c.so does not export grt_event_record_compute (rebuild GaudiRT)"
            )
        out = ctypes.c_void_p()
        check_grt_status(
            lib.grt_event_record_compute(ctypes.c_void_p(grt_h), ctypes.byref(out))
        )
        return GaudiEvent(out)

    def wait_event(self, event: Any) -> None:
        """Order this context's Compute Stream after `event` (Join edge in Eager & Graph)."""
        from .comm import GaudiEvent
        from ._capi import check_grt_status

        if not isinstance(event, GaudiEvent):
            raise TypeError("GaudiContext.wait_event: event must be a GaudiEvent")
        grt_h = self.grt_handle
        if not grt_h:
            raise RuntimeError("GaudiContext.wait_event: null grt_context_t* handle")
        lib = get_lib()
        if not hasattr(lib, "grt_stream_wait_event"):
            raise RuntimeError(
                "libgaudirt_c.so does not export grt_stream_wait_event (rebuild GaudiRT)"
            )
        check_grt_status(
            lib.grt_stream_wait_event(ctypes.c_void_p(grt_h), event._require_handle())
        )

    def synchronize(self) -> None:
        check_status(get_lib().fig_context_sync(self.handle))
        last_seq = int(get_lib().fig_context_last_submit_seq(self.handle))
        if last_seq > self._completed_seq:
            self._completed_seq = last_seq
        self._inflight_refs.clear()
        if self._deferred_frees:
            still_pending: list[_DeviceStorage] = []
            for st in self._deferred_frees:
                if st.active_plan_count == 0:
                    st._release_c_handle_now()
                else:
                    still_pending.append(st)
            self._deferred_frees = still_pending

    def close(self) -> None:
        if self._handle is not None:
            h = self._handle
            lib = get_lib()
            self._reap_inflight()
            cnt_fn = getattr(lib, "fig_context_handle_count", None)
            is_last = True if cnt_fn is None else (int(cnt_fn(h)) <= 1)
            # Only drain the shared stream on close when releasing the final handle OR when
            # this wrapper still holds in-flight external Python references.
            if is_last or self._inflight_refs:
                try:
                    lib.fig_context_sync(h)
                except Exception:
                    pass
            self._inflight_refs.clear()
            for st in self._deferred_frees:
                st._release_c_handle_now()
            self._deferred_frees.clear()
            lib.fig_context_destroy(h)
            self._handle = None

    def __enter__(self) -> "GaudiContext":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def empty(self, shape: Sequence[int], dtype: Any = "bfloat16") -> "DeviceTensor":
        self._reap_inflight()
        dt = normalize_dtype(dtype)
        shp = tuple(int(d) for d in shape)
        nbytes = _shape_numel(shp) * dtype_itemsize(dt)
        if nbytes == 0:
            raise ValueError("GaudiContext.empty: zero-byte allocation is not supported")
        out = ctypes.c_void_p()
        check_status(get_lib().fig_buffer_alloc(self.handle, ctypes.c_size_t(nbytes), ctypes.byref(out)))
        storage = _DeviceStorage(self, out)
        return DeviceTensor._from_storage(storage, 0, shp, dt)

    def zeros(self, shape: Sequence[int], dtype: Any = "bfloat16") -> "DeviceTensor":
        t = self.empty(shape, dtype=dtype)
        t.fill_u32(0)
        return t

    def from_host_bytes(self, data: bytes, shape: Sequence[int], dtype: Any) -> "DeviceTensor":
        t = self.empty(shape, dtype=dtype)
        t.copy_from_bytes(data)
        return t

    def from_float32(self, values: Any, shape: Optional[Sequence[int]] = None, dtype: Any = "bfloat16") -> "DeviceTensor":
        dt = normalize_dtype(dtype)
        if shape is None:
            if hasattr(values, "shape"):
                shape = tuple(int(d) for d in values.shape)
            else:
                raise ValueError("shape is required when input has no .shape attribute")
        raw = _float32_to_bytes(values, dt)
        return self.from_host_bytes(raw, shape, dt)

    def from_int32(self, values: Any, shape: Optional[Sequence[int]] = None) -> "DeviceTensor":
        c_arr, n = to_int32_array(values, "values")
        shp = tuple(int(d) for d in shape) if shape is not None else (n,)
        return self.from_host_bytes(bytes(c_arr), shp, "int32")


class DeviceTensor:
    """RAII Gaudi2 HBM tensor with FlashInfer-compatible .data_ptr()/.shape/.dtype surface."""

    def __init__(
        self,
        ctx: GaudiContext,
        buf_handle: ctypes.c_void_p,
        shape: Tuple[int, ...],
        dtype: str,
        *,
        _storage: Optional[_DeviceStorage] = None,
        _byte_offset: int = 0,
    ) -> None:
        storage = _storage if _storage is not None else _DeviceStorage(ctx, buf_handle)
        self._storage: _DeviceStorage = storage
        self._byte_offset: int = int(_byte_offset)
        self._shape = tuple(int(d) for d in shape)
        self._dtype = normalize_dtype(dtype)
        self._nbytes = _shape_numel(self._shape) * dtype_itemsize(self._dtype)
        if self._byte_offset < 0 or self._byte_offset + self._nbytes > self._storage.alloc_size:
            raise ValueError(
                f"DeviceTensor view ([{self._byte_offset}, {self._byte_offset + self._nbytes})) "
                f"exceeds allocation ({self._storage.alloc_size} bytes)"
            )

    @classmethod
    def _from_storage(
        cls,
        storage: _DeviceStorage,
        byte_offset: int,
        shape: Tuple[int, ...],
        dtype: str,
    ) -> "DeviceTensor":
        if not storage.is_live or storage.buf is None:
            raise RuntimeError("DeviceTensor has been freed")
        return cls(
            storage.ctx,
            storage.buf,
            shape,
            dtype,
            _storage=storage,
            _byte_offset=byte_offset,
        )

    @property
    def ctx(self) -> GaudiContext:
        return self._storage.ctx

    @property
    def device(self) -> str:
        return self._storage.ctx.device

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def numel(self) -> int:
        return _shape_numel(self._shape)

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        if not self._storage.is_live:
            raise RuntimeError("DeviceTensor has been freed")
        return self._storage.base_addr + self._byte_offset

    def view(self, *shape: int) -> "DeviceTensor":
        if not self._storage.is_live:
            raise RuntimeError("DeviceTensor has been freed")
        shp = tuple(int(d) for d in shape)
        if _shape_numel(shp) != self.numel():
            raise ValueError(f"Cannot view shape {self._shape} as {shp}")
        return DeviceTensor._from_storage(self._storage, self._byte_offset, shp, self._dtype)

    def byte_slice(self, offset: int, size: int, dtype: Any = "uint8") -> "DeviceTensor":
        """Create a non-owning sub-range view sharing the same underlying storage (e.g., workspace partitioning)."""
        if not self._storage.is_live:
            raise RuntimeError("DeviceTensor has been freed")
        dt = normalize_dtype(dtype)
        item = dtype_itemsize(dt)
        off = int(offset)
        sz = int(size)
        if off < 0 or sz <= 0 or off + sz > self._nbytes:
            raise ValueError(
                f"byte_slice(offset={off}, size={sz}) out of bounds for {self._nbytes}-byte tensor"
            )
        if sz % item != 0:
            raise ValueError(f"byte_slice size={sz} must be divisible by dtype itemsize={item}")
        return DeviceTensor._from_storage(
            self._storage, self._byte_offset + off, (sz // item,), dt
        )

    def fill_u32(self, value: int) -> None:
        if self._nbytes % 4 != 0:
            raise ValueError(f"fill_u32 requires 4-byte aligned size, got {self._nbytes}")
        check_status(
            get_lib().fig_memset_u32(
                self.ctx.handle,
                ctypes.c_uint64(self.data_ptr()),
                ctypes.c_uint32(value),
                ctypes.c_size_t(self._nbytes),
            )
        )
        self.ctx._reap_inflight()

    def copy_from_bytes(self, data: bytes) -> None:
        if len(data) != self._nbytes:
            raise ValueError(f"copy_from_bytes: expected {self._nbytes} bytes, got {len(data)}")
        buf = ctypes.create_string_buffer(data, self._nbytes)
        check_status(
            get_lib().fig_copy_h2d(
                self.ctx.handle,
                ctypes.c_uint64(self.data_ptr()),
                ctypes.cast(buf, ctypes.c_void_p),
                ctypes.c_size_t(self._nbytes),
            )
        )
        self.ctx._reap_inflight()

    def copy_from_float32(self, values: Any) -> None:
        raw = _float32_to_bytes(values, self._dtype)
        self.copy_from_bytes(raw)

    def copy_from_int32(self, values: Any) -> None:
        if self._dtype != "int32":
            raise ValueError(f"copy_from_int32 requires int32 tensor, got {self._dtype}")
        c_arr, _ = to_int32_array(values, "values")
        self.copy_from_bytes(bytes(c_arr))

    def to_bytes(self) -> bytes:
        buf = ctypes.create_string_buffer(self._nbytes)
        check_status(
            get_lib().fig_copy_d2h(
                self.ctx.handle,
                ctypes.cast(buf, ctypes.c_void_p),
                ctypes.c_uint64(self.data_ptr()),
                ctypes.c_size_t(self._nbytes),
            )
        )
        self.ctx._reap_inflight()
        return buf.raw

    def to_numpy_u16(self) -> Any:
        import numpy as np  # type: ignore

        if self._dtype != "bfloat16":
            raise ValueError(f"to_numpy_u16 requires bfloat16 tensor, got {self._dtype}")
        return np.frombuffer(self.to_bytes(), dtype=np.uint16).reshape(self._shape).copy()

    def to_numpy_f32(self) -> Any:
        raw = self.to_bytes()
        if self._dtype == "bfloat16":
            return bf16_u16_bytes_to_numpy_f32(raw, self._shape)
        import numpy as np  # type: ignore

        if self._dtype == "float32":
            return np.frombuffer(raw, dtype=np.float32).reshape(self._shape).copy()
        raise ValueError(f"to_numpy_f32 not supported for dtype {self._dtype}")

    def to_float32_list(self) -> list[float]:
        raw = self.to_bytes()
        if self._dtype == "bfloat16":
            return bf16_u16_bytes_to_float32_list(raw)
        if self._dtype == "float32":
            a = array.array("f")
            a.frombytes(raw)
            return list(a)
        raise ValueError(f"to_float32_list not supported for dtype {self._dtype}")

    def free(self) -> None:
        self._storage.request_free()
