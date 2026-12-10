# SPDX-License-Identifier: Apache-2.0
"""Demand-driven composable L1/L2 Gaudi2 operators (Eager, Static Capture, and PatchParam)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

from ._capi import (
    FIG_DELTA_DECAY_PER_KEY,
    FIG_DELTA_DECAY_SCALAR,
    FIG_MOE_ACT_GELU_TANH,
    FIG_MOE_ACT_SILU,
    FIG_MOE_ACT_SILU_OAI,
    FIG_MOE_EXEC_AUTO,
    FIG_MOE_EXEC_HYBRID_MME,
    FIG_MOE_EXEC_VPU_STREAMING,
    FIG_MOE_QUANT_BF16,
    FIG_MOE_QUANT_BLOCK_FP8_128,
    FIG_MOE_QUANT_MXFP4,
    FIG_MOE_SCORING_SIGMOID,
    FIG_MOE_SCORING_SOFTMAX,
    FIG_MOE_SCORING_SQRT_SOFTPLUS,
    FIG_SRAM_CAPACITY_DEFAULT,
    FIG_UNKNOWN_BYTES,
    FigAddr,
    FigCausalConv1dConfig,
    FigDeltaRuleConfig,
    FigDeltaWyPlanInfo,
    FigGemmParams,
    FigMoeConfig,
    FigMoePlanInfo,
    check_status,
    get_lib,
)
from .device import (
    DeviceBufferView,
    GaudiContext,
    _shape_numel,
    dtype_itemsize,
    dtype_to_fig_enum,
    extract_device_view,
    normalize_dtype,
)
from .graph import PatchParam


@dataclass(frozen=True)
class DeltaWyPlanInfo:
    num_tokens: int
    batch_size: int
    gqa_ratio: int
    num_chunks: int
    use_mme_scan: bool
    stripe_k_heads: int
    stripe_v_heads: int
    stripe_chunks: int
    num_head_stripes: int
    num_chunk_stripes: int
    total_stripes: int
    sram_workspace_bytes: int
    total_tpc_ops: int
    total_mme_ops: int
    fits_graph_budget: bool

    @classmethod
    def _from_c(cls, s: FigDeltaWyPlanInfo) -> "DeltaWyPlanInfo":
        return cls(
            num_tokens=int(s.num_tokens),
            batch_size=int(s.batch_size),
            gqa_ratio=int(s.gqa_ratio),
            num_chunks=int(s.num_chunks),
            use_mme_scan=bool(s.use_mme_scan == 1),
            stripe_k_heads=int(s.stripe_k_heads),
            stripe_v_heads=int(s.stripe_v_heads),
            stripe_chunks=int(s.stripe_chunks),
            num_head_stripes=int(s.num_head_stripes),
            num_chunk_stripes=int(s.num_chunk_stripes),
            total_stripes=int(s.total_stripes),
            sram_workspace_bytes=int(s.sram_workspace_bytes),
            total_tpc_ops=int(s.total_tpc_ops),
            total_mme_ops=int(s.total_mme_ops),
            fits_graph_budget=bool(s.fits_graph_budget == 1),
        )


def _infer_ctx(explicit_ctx: Optional[GaudiContext], objs: Iterable[Any], op_name: str) -> GaudiContext:
    eff = explicit_ctx
    for obj in objs:
        if obj is None:
            continue
        c = obj.ctx if isinstance(obj, PatchParam) else getattr(obj, "ctx", None)
        if isinstance(c, GaudiContext):
            if eff is None:
                eff = c
            elif not eff.same_context(c):
                raise ValueError(f"{op_name}: operands belong to different native GaudiContexts")
    if eff is None:
        raise ValueError(f"{op_name}: pass ctx=GaudiContext when using external tensor views")
    return eff


def _resolve_operand(
    obj: Any,
    name: str,
    ctx: GaudiContext,
    *,
    allow_none: bool = False,
) -> Tuple[FigAddr, Optional[Tuple[int, ...]], Optional[str], Optional[int], Any]:
    """Resolve DeviceTensor / external Gaudi tensor / PatchParam into (FigAddr, shape, dtype, nbytes, owner)."""
    if obj is None:
        if not allow_none:
            raise ValueError(f"{name}: required device operand is None")
        return FigAddr(addr=0, graph_id=0, patch_id=0, patch_offset=0), None, None, None, None
    if isinstance(obj, PatchParam):
        if not obj.ctx.same_context(ctx):
            raise ValueError(f"{name}: PatchParam belongs to a different native GaudiContext")
        return obj._c_addr, obj.shape, obj.dtype, obj.nbytes, None
    v: DeviceBufferView = extract_device_view(obj, name, expected_ctx=ctx)
    return FigAddr(addr=v.data_ptr, graph_id=0, patch_id=0, patch_offset=0), v.shape, v.dtype, v.nbytes, v.owner


def _check_tensor_meta(
    op_name: str,
    name: str,
    shp: Optional[Tuple[int, ...]],
    dt: Optional[str],
    nbytes: Optional[int],
    *,
    expected_shape: Optional[Tuple[int, ...]] = None,
    expected_dtype: Optional[str] = None,
    expected_numel: Optional[int] = None,
    min_bytes: Optional[int] = None,
) -> None:
    if expected_dtype is not None and dt is not None and dt != expected_dtype:
        raise ValueError(f"{op_name}: {name} must have dtype {expected_dtype}, got {dt}")
    if expected_shape is not None and shp is not None and shp != expected_shape:
        raise ValueError(f"{op_name}: {name} must have shape {expected_shape}, got {shp}")
    if expected_numel is not None and shp is not None and _shape_numel(shp) != expected_numel:
        raise ValueError(
            f"{op_name}: {name} shape {shp} has {_shape_numel(shp)} elements, expected {expected_numel}"
        )
    if min_bytes is not None and nbytes is not None and nbytes < min_bytes:
        raise ValueError(
            f"{op_name}: {name} buffer too small ({nbytes} < required {min_bytes} bytes)"
        )


def _parse_decay_mode(mode: str) -> int:
    key = mode.strip().lower()
    if key == "scalar":
        return FIG_DELTA_DECAY_SCALAR
    if key in ("per_key", "perkey"):
        return FIG_DELTA_DECAY_PER_KEY
    raise ValueError(f"Unsupported decay_mode={mode!r} (expected 'scalar' or 'per_key')")


def _build_delta_rule_config(
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_slots: int,
    decay_mode: str = "scalar",
    state_dtype: Any = "float32",
    l2_norm_qk: bool = True,
    q_scale: Optional[float] = None,
    pad_slot_id: int = -1,
) -> FigDeltaRuleConfig:
    cfg = FigDeltaRuleConfig()
    cfg.num_k_heads = int(num_k_heads)
    cfg.num_v_heads = int(num_v_heads)
    cfg.head_k_dim = int(head_k_dim)
    cfg.head_v_dim = int(head_v_dim)
    cfg.num_slots = int(num_slots)
    cfg.decay_mode = _parse_decay_mode(decay_mode)
    cfg.state_dtype = dtype_to_fig_enum(state_dtype)
    cfg.l2_norm_qk = 1 if l2_norm_qk else 0
    if q_scale is None:
        cfg.has_q_scale = 0
        cfg.q_scale = 0.0
    else:
        cfg.has_q_scale = 1
        cfg.q_scale = float(q_scale)
    cfg.pad_slot_id = int(pad_slot_id)
    return cfg


def _encode_sram_capacity(sram_capacity_bytes: Optional[int]) -> int:
    if sram_capacity_bytes is None:
        return FIG_SRAM_CAPACITY_DEFAULT
    val = int(sram_capacity_bytes)
    if val < 0 or val >= FIG_SRAM_CAPACITY_DEFAULT:
        raise ValueError(
            f"sram_capacity_bytes must be None (default 48 MiB) or in [0, UINT64_MAX), got {val}"
        )
    return val


def delta_rule_wy_plan(
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_slots: int,
    num_tokens: int,
    batch_size: int = 1,
    *,
    state_dtype: Any = "float32",
    l2_norm_qk: bool = True,
    q_scale: Optional[float] = None,
    pad_slot_id: int = -1,
    sram_capacity_bytes: Optional[int] = None,
) -> DeltaWyPlanInfo:
    """Pure-host query of GaudiRT DeltaRule Scalar WY chunked prefill plan (SRAM & op budgets).

    Pass ``sram_capacity_bytes=None`` for the default 48 MiB SRAM capacity; explicit ``0`` means 0 B.
    """
    sram_arg = _encode_sram_capacity(sram_capacity_bytes)
    cfg = _build_delta_rule_config(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_slots=num_slots,
        decay_mode="scalar",
        state_dtype=state_dtype,
        l2_norm_qk=l2_norm_qk,
        q_scale=q_scale,
        pad_slot_id=pad_slot_id,
    )
    info = FigDeltaWyPlanInfo()
    check_status(
        get_lib().fig_delta_rule_wy_plan_query(
            ctypes.byref(cfg),
            ctypes.c_uint32(num_tokens),
            ctypes.c_uint32(batch_size),
            ctypes.c_uint64(sram_arg),
            ctypes.byref(info),
        )
    )
    return DeltaWyPlanInfo._from_c(info)


def gemm(
    a: Any,
    b: Any,
    out: Any,
    *,
    m: Optional[int] = None,
    n: Optional[int] = None,
    k: Optional[int] = None,
    dtype_in: Any = None,
    dtype_out: Any = None,
    trans_b: bool = False,
    accumulate: bool = False,
    batch: Optional[int] = None,
    lda: int = 0,
    ldb: int = 0,
    ldc: int = 0,
    stride_a: int = -1,
    stride_b: int = -1,
    stride_c: int = -1,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """Strided 2D / 3D Batched GEMM over Gaudi2 2xMME (Eager & Capture, supports lda/ldb/ldc)."""
    eff_ctx = _infer_ctx(ctx, (a, b, out), "gemm")
    a_addr, a_shp, a_dt, a_nb, a_own = _resolve_operand(a, "a", eff_ctx)
    b_addr, b_shp, b_dt, b_nb, b_own = _resolve_operand(b, "b", eff_ctx)
    c_addr, c_shp, c_dt, c_nb, c_own = _resolve_operand(out, "out", eff_ctx)

    eff_dt_in = normalize_dtype(dtype_in) if dtype_in is not None else (a_dt or b_dt)
    eff_dt_out = normalize_dtype(dtype_out) if dtype_out is not None else c_dt
    if eff_dt_in is None or eff_dt_out is None:
        raise ValueError("gemm: specify dtype_in/dtype_out when using unshaped PatchParams")
    if a_dt is not None and a_dt != eff_dt_in:
        raise ValueError(f"gemm: a dtype {a_dt} != dtype_in {eff_dt_in}")
    if b_dt is not None and b_dt != eff_dt_in:
        raise ValueError(f"gemm: b dtype {b_dt} != dtype_in {eff_dt_in}")
    if c_dt is not None and c_dt != eff_dt_out:
        raise ValueError(f"gemm: out dtype {c_dt} != dtype_out {eff_dt_out}")

    eff_batch = batch
    eff_m, eff_n, eff_k = m, n, k
    if a_shp is not None:
        if len(a_shp) == 2:
            if eff_batch is None:
                eff_batch = 1
            if eff_m is None:
                eff_m = a_shp[0]
            if eff_k is None:
                eff_k = a_shp[1]
        elif len(a_shp) == 3:
            if eff_batch is None:
                eff_batch = a_shp[0]
            if eff_m is None:
                eff_m = a_shp[1]
            if eff_k is None:
                eff_k = a_shp[2]
    if b_shp is not None:
        b_rows, b_cols = b_shp[-2], b_shp[-1]
        if trans_b:
            if eff_n is None:
                eff_n = b_rows
            if eff_k is None:
                eff_k = b_cols
            elif lda == 0 and ldb == 0 and b_cols != eff_k:
                raise ValueError(
                    f"gemm(trans_b=True): b shape {b_shp} K={b_cols} != expected K={eff_k}"
                )
        else:
            if eff_k is None:
                eff_k = b_rows
            elif lda == 0 and ldb == 0 and b_rows != eff_k:
                raise ValueError(
                    f"gemm(trans_b=False): b shape {b_shp} K={b_rows} != expected K={eff_k}"
                )
            if eff_n is None:
                eff_n = b_cols
    if c_shp is not None and len(c_shp) >= 2:
        if eff_m is None:
            eff_m = c_shp[-2]
        elif ldc == 0 and c_shp[-2] != eff_m:
            raise ValueError(f"gemm: out shape {c_shp} M={c_shp[-2]} != expected M={eff_m}")
        if eff_n is None:
            eff_n = c_shp[-1]
        elif ldc == 0 and c_shp[-1] != eff_n:
            raise ValueError(f"gemm: out shape {c_shp} N={c_shp[-1]} != expected N={eff_n}")
    if eff_batch is None:
        eff_batch = 1
    if eff_m is None or eff_n is None or eff_k is None:
        raise ValueError("gemm: specify m, n, k when using unshaped PatchParams")

    # Byte-capacity guards for known operands (exact strided span)
    in_eb = dtype_itemsize(eff_dt_in)
    out_eb = dtype_itemsize(eff_dt_out)

    def _span(rows_v: int, fcd_v: int, ld_v: int, st_v: int, eb: int) -> int:
        eld = fcd_v if ld_v == 0 else ld_v
        est = rows_v * eld if st_v < 0 else st_v
        return ((eff_batch - 1) * est + (rows_v - 1) * eld + fcd_v) * eb

    if eff_m > 0 and eff_n > 0 and eff_k > 0 and eff_batch > 0:
        _check_tensor_meta("gemm", "a", None, None, a_nb, min_bytes=_span(eff_m, eff_k, lda, stride_a, in_eb))
        _check_tensor_meta(
            "gemm", "b", None, None, b_nb,
            min_bytes=_span(eff_n if trans_b else eff_k, eff_k if trans_b else eff_n, ldb, stride_b, in_eb),
        )
        _check_tensor_meta("gemm", "out", None, None, c_nb, min_bytes=_span(eff_m, eff_n, ldc, stride_c, out_eb))

    gp = FigGemmParams()
    gp.a = a_addr
    gp.b = b_addr
    gp.c = c_addr
    gp.m = int(eff_m)
    gp.n = int(eff_n)
    gp.k = int(eff_k)
    gp.dtype_in = dtype_to_fig_enum(eff_dt_in)
    gp.dtype_out = dtype_to_fig_enum(eff_dt_out)
    gp.trans_b = 1 if trans_b else 0
    gp.accumulate = 1 if accumulate else 0
    gp.batch = int(eff_batch)
    gp.lda = int(lda)
    gp.ldb = int(ldb)
    gp.ldc = int(ldc)
    gp.stride_a = int(stride_a)
    gp.stride_b = int(stride_b)
    gp.stride_c = int(stride_c)

    check_status(get_lib().fig_gemm(eff_ctx.handle, ctypes.byref(gp)))
    eff_ctx._pin_op_owners((a_own, b_own, c_own))
    return out


def edma_copy_2d(
    dst: Any,
    src: Any,
    *,
    row_bytes: int,
    rows: int,
    dst_stride: int = 0,
    src_stride: int = 0,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """2D strided copy on Gaudi2 5xEDMA engines (Eager & Capture; supports fixed/PatchParam)."""
    eff_ctx = _infer_ctx(ctx, (dst, src), "edma_copy_2d")
    dst_addr, _, _, dst_nb, dst_own = _resolve_operand(dst, "dst", eff_ctx)
    src_addr, _, _, src_nb, src_own = _resolve_operand(src, "src", eff_ctx)
    if rows > 0 and row_bytes > 0:
        eff_ss = row_bytes if src_stride == 0 else src_stride
        eff_ds = row_bytes if dst_stride == 0 else dst_stride
        _check_tensor_meta("edma_copy_2d", "src", None, None, src_nb, min_bytes=(rows - 1) * eff_ss + row_bytes)
        _check_tensor_meta("edma_copy_2d", "dst", None, None, dst_nb, min_bytes=(rows - 1) * eff_ds + row_bytes)
    check_status(
        get_lib().fig_edma_copy_2d(
            eff_ctx.handle,
            dst_addr,
            src_addr,
            ctypes.c_uint32(row_bytes),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(dst_stride),
            ctypes.c_uint32(src_stride),
        )
    )
    eff_ctx._pin_op_owners((src_own, dst_own))
    return dst


def causal_conv1d_prefill(
    x: Any,
    weight: Any,
    conv_state: Any,
    out: Any,
    query_start_loc: Any,
    cache_indices: Any,
    has_initial_state: Any,
    *,
    bias: Any = None,
    dim: Optional[int] = None,
    width: Optional[int] = None,
    state_len: Optional[int] = None,
    num_slots: Optional[int] = None,
    num_tokens: Optional[int] = None,
    batch_size: Optional[int] = None,
    apply_silu: bool = True,
    pad_slot_id: int = -1,
    weight_dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """True in-place variable-length Causal Conv1d prefill (Eager & Capture)."""
    op = "causal_conv1d_prefill"
    eff_ctx = _infer_ctx(
        ctx,
        (x, weight, bias, conv_state, out, query_start_loc, cache_indices, has_initial_state),
        op,
    )
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    w_addr, w_shp, w_dt, w_nb, w_own = _resolve_operand(weight, "weight", eff_ctx)
    b_addr, b_shp, b_dt, b_nb, b_own = _resolve_operand(bias, "bias", eff_ctx, allow_none=True)
    qsl_addr, qsl_shp, qsl_dt, qsl_nb, qsl_own = _resolve_operand(query_start_loc, "query_start_loc", eff_ctx)
    ci_addr, ci_shp, ci_dt, ci_nb, ci_own = _resolve_operand(cache_indices, "cache_indices", eff_ctx)
    his_addr, his_shp, his_dt, his_nb, his_own = _resolve_operand(has_initial_state, "has_initial_state", eff_ctx)
    st_addr, st_shp, st_dt, st_nb, st_own = _resolve_operand(conv_state, "conv_state", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_num_tokens = num_tokens if num_tokens is not None else (x_shp[0] if x_shp and len(x_shp) == 2 else None)
    eff_dim = dim if dim is not None else (
        x_shp[1] if x_shp and len(x_shp) == 2 else (w_shp[1] if w_shp and len(w_shp) == 2 else None)
    )
    eff_width = width if width is not None else (w_shp[0] if w_shp and len(w_shp) == 2 else None)
    eff_num_slots = num_slots if num_slots is not None else (st_shp[0] if st_shp and len(st_shp) == 3 else None)
    eff_state_len = state_len if state_len is not None else (st_shp[1] if st_shp and len(st_shp) == 3 else None)
    eff_batch = batch_size if batch_size is not None else (
        ci_shp[0] if ci_shp and len(ci_shp) == 1 else (qsl_shp[0] - 1 if qsl_shp and len(qsl_shp) == 1 else None)
    )
    eff_wdt = normalize_dtype(weight_dtype) if weight_dtype is not None else w_dt

    if None in (eff_num_tokens, eff_dim, eff_width, eff_num_slots, eff_state_len, eff_batch, eff_wdt):
        raise ValueError(
            f"{op}: missing shape/dtype metadata; pass explicit dimensions for unshaped PatchParams"
        )
    if eff_wdt not in ("bfloat16", "float32"):
        raise ValueError(f"{op}: weight_dtype must be bfloat16 or float32, got {eff_wdt}")

    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_shape=(eff_num_tokens, eff_dim), expected_dtype="bfloat16")
    _check_tensor_meta(op, "weight", w_shp, w_dt, w_nb, expected_shape=(eff_width, eff_dim), expected_dtype=eff_wdt)
    if bias is not None:
        _check_tensor_meta(op, "bias", b_shp, b_dt, b_nb, expected_shape=(eff_dim,), expected_dtype=eff_wdt)
    _check_tensor_meta(op, "query_start_loc", qsl_shp, qsl_dt, qsl_nb, expected_shape=(eff_batch + 1,), expected_dtype="int32")
    _check_tensor_meta(op, "cache_indices", ci_shp, ci_dt, ci_nb, expected_shape=(eff_batch,), expected_dtype="int32")
    _check_tensor_meta(op, "has_initial_state", his_shp, his_dt, his_nb, expected_shape=(eff_batch,), expected_dtype="int32")
    _check_tensor_meta(op, "conv_state", st_shp, st_dt, st_nb, expected_shape=(eff_num_slots, eff_state_len, eff_dim), expected_dtype="bfloat16")
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_shape=(eff_num_tokens, eff_dim), expected_dtype="bfloat16")

    cfg = FigCausalConv1dConfig()
    cfg.dim = int(eff_dim)
    cfg.width = int(eff_width)
    cfg.state_len = int(eff_state_len)
    cfg.num_slots = int(eff_num_slots)
    cfg.apply_silu = 1 if apply_silu else 0
    cfg.pad_slot_id = int(pad_slot_id)
    cfg.weight_dtype = dtype_to_fig_enum(eff_wdt)

    check_status(
        get_lib().fig_causal_conv1d_prefill(
            eff_ctx.handle,
            ctypes.byref(cfg),
            x_addr,
            w_addr,
            b_addr,
            qsl_addr,
            ci_addr,
            his_addr,
            st_addr,
            o_addr,
            ctypes.c_uint32(eff_num_tokens),
            ctypes.c_uint32(eff_batch),
        )
    )
    eff_ctx._pin_op_owners((x_own, w_own, b_own, qsl_own, ci_own, his_own, st_own, o_own))
    return out


def causal_conv1d_update(
    x: Any,
    weight: Any,
    conv_state: Any,
    out: Any,
    state_indices: Any,
    *,
    bias: Any = None,
    dim: Optional[int] = None,
    width: Optional[int] = None,
    state_len: Optional[int] = None,
    num_slots: Optional[int] = None,
    batch_size: Optional[int] = None,
    apply_silu: bool = True,
    pad_slot_id: int = -1,
    weight_dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """True in-place single-step decode Causal Conv1d update (Eager & Capture)."""
    op = "causal_conv1d_update"
    eff_ctx = _infer_ctx(
        ctx,
        (x, weight, bias, conv_state, out, state_indices),
        op,
    )
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    w_addr, w_shp, w_dt, w_nb, w_own = _resolve_operand(weight, "weight", eff_ctx)
    b_addr, b_shp, b_dt, b_nb, b_own = _resolve_operand(bias, "bias", eff_ctx, allow_none=True)
    si_addr, si_shp, si_dt, si_nb, si_own = _resolve_operand(state_indices, "state_indices", eff_ctx)
    st_addr, st_shp, st_dt, st_nb, st_own = _resolve_operand(conv_state, "conv_state", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_batch = batch_size if batch_size is not None else (
        x_shp[0] if x_shp and len(x_shp) == 2 else (si_shp[0] if si_shp and len(si_shp) == 1 else None)
    )
    eff_dim = dim if dim is not None else (
        x_shp[1] if x_shp and len(x_shp) == 2 else (w_shp[1] if w_shp and len(w_shp) == 2 else None)
    )
    eff_width = width if width is not None else (w_shp[0] if w_shp and len(w_shp) == 2 else None)
    eff_num_slots = num_slots if num_slots is not None else (st_shp[0] if st_shp and len(st_shp) == 3 else None)
    eff_state_len = state_len if state_len is not None else (st_shp[1] if st_shp and len(st_shp) == 3 else None)
    eff_wdt = normalize_dtype(weight_dtype) if weight_dtype is not None else w_dt

    if None in (eff_batch, eff_dim, eff_width, eff_num_slots, eff_state_len, eff_wdt):
        raise ValueError(
            f"{op}: missing shape/dtype metadata; pass explicit dimensions for unshaped PatchParams"
        )
    if eff_wdt not in ("bfloat16", "float32"):
        raise ValueError(f"{op}: weight_dtype must be bfloat16 or float32, got {eff_wdt}")

    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_shape=(eff_batch, eff_dim), expected_dtype="bfloat16")
    _check_tensor_meta(op, "weight", w_shp, w_dt, w_nb, expected_shape=(eff_width, eff_dim), expected_dtype=eff_wdt)
    if bias is not None:
        _check_tensor_meta(op, "bias", b_shp, b_dt, b_nb, expected_shape=(eff_dim,), expected_dtype=eff_wdt)
    _check_tensor_meta(op, "state_indices", si_shp, si_dt, si_nb, expected_shape=(eff_batch,), expected_dtype="int32")
    _check_tensor_meta(op, "conv_state", st_shp, st_dt, st_nb, expected_shape=(eff_num_slots, eff_state_len, eff_dim), expected_dtype="bfloat16")
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_shape=(eff_batch, eff_dim), expected_dtype="bfloat16")

    cfg = FigCausalConv1dConfig()
    cfg.dim = int(eff_dim)
    cfg.width = int(eff_width)
    cfg.state_len = int(eff_state_len)
    cfg.num_slots = int(eff_num_slots)
    cfg.apply_silu = 1 if apply_silu else 0
    cfg.pad_slot_id = int(pad_slot_id)
    cfg.weight_dtype = dtype_to_fig_enum(eff_wdt)

    check_status(
        get_lib().fig_causal_conv1d_update(
            eff_ctx.handle,
            ctypes.byref(cfg),
            x_addr,
            w_addr,
            b_addr,
            si_addr,
            st_addr,
            o_addr,
            ctypes.c_uint32(eff_batch),
        )
    )
    eff_ctx._pin_op_owners((x_own, w_own, b_own, si_own, st_own, o_own))
    return out


def delta_rule_prepare_gates(
    a_raw: Any,
    b_raw: Any,
    a_log: Any,
    dt_bias: Any,
    out_log_decay: Any,
    out_beta: Any,
    *,
    num_tokens: Optional[int] = None,
    num_v_heads: Optional[int] = None,
    raw_dtype: Any = None,
    param_dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Tuple[Any, Any]:
    """Fused 0-LUT GDN gate preparation: log_decay = -exp(a_log)*softplus(a_raw+dt_bias), beta = sigmoid(b_raw).

    Outputs `out_log_decay` and `out_beta` are always FP32 `[num_tokens, num_v_heads]`.
    """
    op = "delta_rule_prepare_gates"
    eff_ctx = _infer_ctx(
        ctx,
        (a_raw, b_raw, a_log, dt_bias, out_log_decay, out_beta),
        op,
    )
    ar_addr, ar_shp, ar_dt, ar_nb, ar_own = _resolve_operand(a_raw, "a_raw", eff_ctx)
    br_addr, br_shp, br_dt, br_nb, br_own = _resolve_operand(b_raw, "b_raw", eff_ctx)
    al_addr, al_shp, al_dt, al_nb, al_own = _resolve_operand(a_log, "a_log", eff_ctx)
    dt_addr, dt_shp, dt_dt, dt_nb, dt_own = _resolve_operand(dt_bias, "dt_bias", eff_ctx)
    g_addr, g_shp, g_dt, g_nb, g_own = _resolve_operand(out_log_decay, "out_log_decay", eff_ctx)
    be_addr, be_shp, be_dt, be_nb, be_own = _resolve_operand(out_beta, "out_beta", eff_ctx)

    eff_t = num_tokens if num_tokens is not None else (
        ar_shp[0] if ar_shp and len(ar_shp) == 2 else (br_shp[0] if br_shp and len(br_shp) == 2 else None)
    )
    eff_hv = num_v_heads if num_v_heads is not None else (
        ar_shp[1] if ar_shp and len(ar_shp) == 2 else (
            al_shp[0] if al_shp and len(al_shp) == 1 else (dt_shp[0] if dt_shp and len(dt_shp) == 1 else None)
        )
    )
    eff_rdt = normalize_dtype(raw_dtype) if raw_dtype is not None else (ar_dt or br_dt)
    eff_pdt = normalize_dtype(param_dtype) if param_dtype is not None else (al_dt or dt_dt)
    if None in (eff_t, eff_hv, eff_rdt, eff_pdt):
        raise ValueError(f"{op}: missing shape/dtype metadata")
    if eff_rdt not in ("float32", "bfloat16"):
        raise ValueError(f"{op}: raw_dtype must be float32 or bfloat16, got {eff_rdt}")
    if eff_pdt not in ("bfloat16", "float32"):
        raise ValueError(f"{op}: param_dtype must be bfloat16 or float32, got {eff_pdt}")

    out_bytes = eff_t * eff_hv * 4
    raw_bytes = eff_t * eff_hv * dtype_itemsize(eff_rdt)
    param_bytes = eff_hv * dtype_itemsize(eff_pdt)

    _check_tensor_meta(op, "a_raw", ar_shp, ar_dt, ar_nb, expected_shape=(eff_t, eff_hv), expected_dtype=eff_rdt, min_bytes=raw_bytes)
    _check_tensor_meta(op, "b_raw", br_shp, br_dt, br_nb, expected_shape=(eff_t, eff_hv), expected_dtype=eff_rdt, min_bytes=raw_bytes)
    _check_tensor_meta(op, "a_log", al_shp, al_dt, al_nb, expected_shape=(eff_hv,), expected_dtype=eff_pdt, min_bytes=param_bytes)
    _check_tensor_meta(op, "dt_bias", dt_shp, dt_dt, dt_nb, expected_shape=(eff_hv,), expected_dtype=eff_pdt, min_bytes=param_bytes)
    _check_tensor_meta(op, "out_log_decay", g_shp, g_dt, g_nb, expected_shape=(eff_t, eff_hv), expected_dtype="float32", min_bytes=out_bytes)
    _check_tensor_meta(op, "out_beta", be_shp, be_dt, be_nb, expected_shape=(eff_t, eff_hv), expected_dtype="float32", min_bytes=out_bytes)

    check_status(
        get_lib().fig_delta_rule_prepare_gates(
            eff_ctx.handle,
            ar_addr,
            br_addr,
            al_addr,
            dt_addr,
            g_addr,
            be_addr,
            ctypes.c_uint32(eff_t),
            ctypes.c_uint32(eff_hv),
            ctypes.c_uint32(dtype_to_fig_enum(eff_rdt)),
            ctypes.c_uint32(dtype_to_fig_enum(eff_pdt)),
        )
    )
    eff_ctx._pin_op_owners((ar_own, br_own, al_own, dt_own, g_own, be_own))
    return out_log_decay, out_beta


def _delta_rule_impl(
    fn_name: str,
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    query_start_loc: Any,
    cache_indices: Any,
    has_initial_state: Any,
    ssm_state: Any,
    out: Any,
    *,
    num_k_heads: Optional[int],
    num_v_heads: Optional[int],
    head_k_dim: Optional[int],
    head_v_dim: Optional[int],
    num_slots: Optional[int],
    num_tokens: Optional[int],
    batch_size: Optional[int],
    decay_mode: str,
    state_dtype: Any,
    l2_norm_qk: bool,
    q_scale: Optional[float],
    pad_slot_id: int,
    ctx: Optional[GaudiContext],
) -> Any:
    eff_ctx = _infer_ctx(
        ctx,
        (q, k, v, log_decay, beta, query_start_loc, cache_indices, has_initial_state, ssm_state, out),
        fn_name,
    )
    q_addr, q_shp, q_dt, q_nb, q_own = _resolve_operand(q, "q", eff_ctx)
    k_addr, k_shp, k_dt, k_nb, k_own = _resolve_operand(k, "k", eff_ctx)
    v_addr, v_shp, v_dt, v_nb, v_own = _resolve_operand(v, "v", eff_ctx)
    g_addr, g_shp, g_dt, g_nb, g_own = _resolve_operand(log_decay, "log_decay", eff_ctx)
    b_addr, b_shp, b_dt, b_nb, b_own = _resolve_operand(beta, "beta", eff_ctx)
    qsl_addr, qsl_shp, qsl_dt, qsl_nb, qsl_own = _resolve_operand(query_start_loc, "query_start_loc", eff_ctx)
    ci_addr, ci_shp, ci_dt, ci_nb, ci_own = _resolve_operand(cache_indices, "cache_indices", eff_ctx)
    his_addr, his_shp, his_dt, his_nb, his_own = _resolve_operand(has_initial_state, "has_initial_state", eff_ctx)
    st_addr, st_shp, st_dt, st_nb, st_own = _resolve_operand(ssm_state, "ssm_state", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_t = num_tokens if num_tokens is not None else (q_shp[0] if q_shp and len(q_shp) == 3 else None)
    eff_hk = num_k_heads if num_k_heads is not None else (q_shp[1] if q_shp and len(q_shp) == 3 else None)
    eff_kd = head_k_dim if head_k_dim is not None else (q_shp[2] if q_shp and len(q_shp) == 3 else None)
    eff_hv = num_v_heads if num_v_heads is not None else (v_shp[1] if v_shp and len(v_shp) == 3 else None)
    eff_vd = head_v_dim if head_v_dim is not None else (v_shp[2] if v_shp and len(v_shp) == 3 else None)
    eff_slots = num_slots if num_slots is not None else (st_shp[0] if st_shp and len(st_shp) == 4 else None)
    eff_batch = batch_size if batch_size is not None else (
        ci_shp[0] if ci_shp and len(ci_shp) == 1 else (qsl_shp[0] - 1 if qsl_shp and len(qsl_shp) == 1 else None)
    )
    eff_sdt = normalize_dtype(state_dtype) if state_dtype is not None else st_dt

    if None in (eff_t, eff_hk, eff_kd, eff_hv, eff_vd, eff_slots, eff_batch, eff_sdt):
        raise ValueError(f"{fn_name}: missing shape/dtype metadata")

    mode_enum = _parse_decay_mode(decay_mode)
    exp_g_shp = (eff_t, eff_hv, eff_kd) if mode_enum == FIG_DELTA_DECAY_PER_KEY else (eff_t, eff_hv)

    _check_tensor_meta(fn_name, "q", q_shp, q_dt, q_nb, expected_shape=(eff_t, eff_hk, eff_kd), expected_dtype="bfloat16")
    _check_tensor_meta(fn_name, "k", k_shp, k_dt, k_nb, expected_shape=(eff_t, eff_hk, eff_kd), expected_dtype="bfloat16")
    _check_tensor_meta(fn_name, "v", v_shp, v_dt, v_nb, expected_shape=(eff_t, eff_hv, eff_vd), expected_dtype="bfloat16")
    _check_tensor_meta(fn_name, "log_decay", g_shp, g_dt, g_nb, expected_shape=exp_g_shp, expected_dtype="float32")
    _check_tensor_meta(fn_name, "beta", b_shp, b_dt, b_nb, expected_shape=(eff_t, eff_hv), expected_dtype="float32")
    _check_tensor_meta(fn_name, "query_start_loc", qsl_shp, qsl_dt, qsl_nb, expected_shape=(eff_batch + 1,), expected_dtype="int32")
    _check_tensor_meta(fn_name, "cache_indices", ci_shp, ci_dt, ci_nb, expected_shape=(eff_batch,), expected_dtype="int32")
    _check_tensor_meta(fn_name, "has_initial_state", his_shp, his_dt, his_nb, expected_shape=(eff_batch,), expected_dtype="int32")
    _check_tensor_meta(fn_name, "ssm_state", st_shp, st_dt, st_nb, expected_shape=(eff_slots, eff_hv, eff_vd, eff_kd), expected_dtype=eff_sdt)
    _check_tensor_meta(fn_name, "out", o_shp, o_dt, o_nb, expected_shape=(eff_t, eff_hv, eff_vd), expected_dtype="bfloat16")

    cfg = _build_delta_rule_config(
        num_k_heads=eff_hk,
        num_v_heads=eff_hv,
        head_k_dim=eff_kd,
        head_v_dim=eff_vd,
        num_slots=eff_slots,
        decay_mode=decay_mode,
        state_dtype=eff_sdt,
        l2_norm_qk=l2_norm_qk,
        q_scale=q_scale,
        pad_slot_id=pad_slot_id,
    )
    c_fn = getattr(get_lib(), fn_name)
    check_status(
        c_fn(
            eff_ctx.handle,
            ctypes.byref(cfg),
            q_addr,
            k_addr,
            v_addr,
            g_addr,
            b_addr,
            qsl_addr,
            ci_addr,
            his_addr,
            st_addr,
            o_addr,
            ctypes.c_uint32(eff_t),
            ctypes.c_uint32(eff_batch),
        )
    )
    eff_ctx._pin_op_owners((q_own, k_own, v_own, g_own, b_own, qsl_own, ci_own, his_own, st_own, o_own))
    return out


def delta_rule_recurrent(
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    query_start_loc: Any,
    cache_indices: Any,
    has_initial_state: Any,
    ssm_state: Any,
    out: Any,
    *,
    num_k_heads: Optional[int] = None,
    num_v_heads: Optional[int] = None,
    head_k_dim: Optional[int] = None,
    head_v_dim: Optional[int] = None,
    num_slots: Optional[int] = None,
    num_tokens: Optional[int] = None,
    batch_size: Optional[int] = None,
    decay_mode: str = "scalar",
    state_dtype: Any = None,
    l2_norm_qk: bool = True,
    q_scale: Optional[float] = None,
    pad_slot_id: int = -1,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """Unified DeltaRule token-by-token recurrence (Scalar GDN & PerKey KDA; Eager & Capture)."""
    return _delta_rule_impl(
        "fig_delta_rule_recurrent",
        q, k, v, log_decay, beta, query_start_loc, cache_indices, has_initial_state, ssm_state, out,
        num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
        num_slots=num_slots, num_tokens=num_tokens, batch_size=batch_size,
        decay_mode=decay_mode, state_dtype=state_dtype, l2_norm_qk=l2_norm_qk,
        q_scale=q_scale, pad_slot_id=pad_slot_id, ctx=ctx,
    )


def delta_rule_prefill_wy(
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    query_start_loc: Any,
    cache_indices: Any,
    has_initial_state: Any,
    ssm_state: Any,
    out: Any,
    *,
    num_k_heads: Optional[int] = None,
    num_v_heads: Optional[int] = None,
    head_k_dim: Optional[int] = None,
    head_v_dim: Optional[int] = None,
    num_slots: Optional[int] = None,
    num_tokens: Optional[int] = None,
    batch_size: Optional[int] = None,
    state_dtype: Any = None,
    l2_norm_qk: bool = True,
    q_scale: Optional[float] = None,
    pad_slot_id: int = -1,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """48 MiB SRAM + 2xMME Scalar WY Chunked Prefill (C=64; Eager & Capture)."""
    return _delta_rule_impl(
        "fig_delta_rule_prefill_wy",
        q, k, v, log_decay, beta, query_start_loc, cache_indices, has_initial_state, ssm_state, out,
        num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
        num_slots=num_slots, num_tokens=num_tokens, batch_size=batch_size,
        decay_mode="scalar", state_dtype=state_dtype, l2_norm_qk=l2_norm_qk,
        q_scale=q_scale, pad_slot_id=pad_slot_id, ctx=ctx,
    )


def rms_norm_gated(
    x: Any,
    gate: Any,
    gamma: Any,
    out: Any,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    eps: float = 1e-6,
    sigmoid_gate: bool = False,
    norm_before_gate: bool = True,
    gamma_f32: Optional[bool] = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """BF16 Gated RMSNorm (SiLU or Sigmoid gate, norm_before_gate, BF16 or FP32 gamma; Eager & Capture)."""
    op = "rms_norm_gated"
    eff_ctx = _infer_ctx(ctx, (x, gate, gamma, out), op)
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    g_addr, g_shp, g_dt, g_nb, g_own = _resolve_operand(gate, "gate", eff_ctx)
    gm_addr, gm_shp, gm_dt, gm_nb, gm_own = _resolve_operand(gamma, "gamma", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_cols = cols if cols is not None else (
        gm_shp[-1] if gm_shp else (x_shp[-1] if x_shp else None)
    )
    if rows is not None:
        eff_rows = rows
    elif x_shp is not None and eff_cols is not None:
        total = _shape_numel(x_shp)
        if total % eff_cols != 0:
            raise ValueError(f"{op}: x shape {x_shp} not divisible by cols={eff_cols}")
        eff_rows = total // eff_cols
    else:
        eff_rows = None
    eff_gf32 = gamma_f32 if gamma_f32 is not None else (gm_dt == "float32" if gm_dt is not None else False)
    if eff_rows is None or eff_cols is None:
        raise ValueError(f"{op}: specify rows/cols for unshaped PatchParams")

    exp_numel = eff_rows * eff_cols
    exp_g_dt = "float32" if eff_gf32 else "bfloat16"
    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_dtype="bfloat16", expected_numel=exp_numel)
    _check_tensor_meta(op, "gate", g_shp, g_dt, g_nb, expected_dtype="bfloat16", expected_numel=exp_numel)
    _check_tensor_meta(op, "gamma", gm_shp, gm_dt, gm_nb, expected_dtype=exp_g_dt, expected_numel=eff_cols)
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_dtype="bfloat16", expected_numel=exp_numel)

    check_status(
        get_lib().fig_rms_norm_gated(
            eff_ctx.handle,
            x_addr,
            g_addr,
            gm_addr,
            o_addr,
            ctypes.c_uint32(eff_rows),
            ctypes.c_uint32(eff_cols),
            ctypes.c_float(eps),
            ctypes.c_uint32(1 if sigmoid_gate else 0),
            ctypes.c_uint32(1 if norm_before_gate else 0),
            ctypes.c_uint32(1 if eff_gf32 else 0),
        )
    )
    eff_ctx._pin_op_owners((x_own, g_own, gm_own, o_own))
    return out


def rms_norm(
    x: Any,
    gamma: Any,
    out: Any,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """BF16 RMSNorm (Eager & Capture)."""
    op = "rms_norm"
    eff_ctx = _infer_ctx(ctx, (x, gamma, out), op)
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    gm_addr, gm_shp, gm_dt, gm_nb, gm_own = _resolve_operand(gamma, "gamma", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_cols = cols if cols is not None else (
        gm_shp[-1] if gm_shp else (x_shp[-1] if x_shp else None)
    )
    if rows is not None:
        eff_rows = rows
    elif x_shp is not None and eff_cols is not None:
        total = _shape_numel(x_shp)
        if total % eff_cols != 0:
            raise ValueError(f"{op}: x shape {x_shp} not divisible by cols={eff_cols}")
        eff_rows = total // eff_cols
    else:
        eff_rows = None
    if eff_rows is None or eff_cols is None:
        raise ValueError(f"{op}: specify rows/cols for unshaped PatchParams")

    exp_numel = eff_rows * eff_cols
    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_dtype="bfloat16", expected_numel=exp_numel)
    _check_tensor_meta(op, "gamma", gm_shp, gm_dt, gm_nb, expected_dtype="bfloat16", expected_numel=eff_cols)
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_dtype="bfloat16", expected_numel=exp_numel)

    check_status(
        get_lib().fig_rms_norm(
            eff_ctx.handle,
            x_addr,
            gm_addr,
            o_addr,
            ctypes.c_uint32(eff_rows),
            ctypes.c_uint32(eff_cols),
            ctypes.c_float(eps),
            ctypes.c_float(weight_offset),
        )
    )
    eff_ctx._pin_op_owners((x_own, gm_own, o_own))
    return out


def residual_add(
    a: Any,
    b: Any,
    out: Any,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """Elementwise residual add out = a + b (BF16 or FP32; Eager & Capture)."""
    op = "residual_add"
    eff_ctx = _infer_ctx(ctx, (a, b, out), op)
    a_addr, a_shp, a_dt, a_nb, a_own = _resolve_operand(a, "a", eff_ctx)
    b_addr, b_shp, b_dt, b_nb, b_own = _resolve_operand(b, "b", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_dt = normalize_dtype(dtype) if dtype is not None else (a_dt or b_dt or o_dt)
    eff_cols = cols if cols is not None else (a_shp[-1] if a_shp else None)
    if rows is not None:
        eff_rows = rows
    elif a_shp is not None and eff_cols is not None:
        total = _shape_numel(a_shp)
        if total % eff_cols != 0:
            raise ValueError(f"{op}: a shape {a_shp} not divisible by cols={eff_cols}")
        eff_rows = total // eff_cols
    else:
        eff_rows = None
    if None in (eff_rows, eff_cols, eff_dt):
        raise ValueError(f"{op}: specify rows, cols, dtype for unshaped PatchParams")

    exp_numel = eff_rows * eff_cols
    _check_tensor_meta(op, "a", a_shp, a_dt, a_nb, expected_dtype=eff_dt, expected_numel=exp_numel)
    _check_tensor_meta(op, "b", b_shp, b_dt, b_nb, expected_dtype=eff_dt, expected_numel=exp_numel)
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_dtype=eff_dt, expected_numel=exp_numel)

    check_status(
        get_lib().fig_residual_add(
            eff_ctx.handle,
            a_addr,
            b_addr,
            o_addr,
            ctypes.c_uint32(eff_rows),
            ctypes.c_uint32(eff_cols),
            ctypes.c_uint32(dtype_to_fig_enum(eff_dt)),
        )
    )
    eff_ctx._pin_op_owners((a_own, b_own, o_own))
    return out


def fused_add_rms_norm(
    x: Any,
    residual: Any,
    gamma: Any,
    residual_out: Any,
    norm_out: Any,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    ctx: Optional[GaudiContext] = None,
) -> Tuple[Any, Any]:
    """BF16 Fused Residual-Add + RMSNorm (supports in-place residual_out == residual; Eager & Capture)."""
    op = "fused_add_rms_norm"
    eff_ctx = _infer_ctx(ctx, (x, residual, gamma, residual_out, norm_out), op)
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    r_addr, r_shp, r_dt, r_nb, r_own = _resolve_operand(residual, "residual", eff_ctx)
    gm_addr, gm_shp, gm_dt, gm_nb, gm_own = _resolve_operand(gamma, "gamma", eff_ctx)
    ro_addr, ro_shp, ro_dt, ro_nb, ro_own = _resolve_operand(residual_out, "residual_out", eff_ctx)
    no_addr, no_shp, no_dt, no_nb, no_own = _resolve_operand(norm_out, "norm_out", eff_ctx)

    eff_cols = cols if cols is not None else (
        gm_shp[-1] if gm_shp else (x_shp[-1] if x_shp else None)
    )
    if rows is not None:
        eff_rows = rows
    elif x_shp is not None and eff_cols is not None:
        total = _shape_numel(x_shp)
        if total % eff_cols != 0:
            raise ValueError(f"{op}: x shape {x_shp} not divisible by cols={eff_cols}")
        eff_rows = total // eff_cols
    else:
        eff_rows = None
    if eff_rows is None or eff_cols is None:
        raise ValueError(f"{op}: specify rows/cols for unshaped PatchParams")

    exp_numel = eff_rows * eff_cols
    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_dtype="bfloat16", expected_numel=exp_numel)
    _check_tensor_meta(op, "residual", r_shp, r_dt, r_nb, expected_dtype="bfloat16", expected_numel=exp_numel)
    _check_tensor_meta(op, "gamma", gm_shp, gm_dt, gm_nb, expected_dtype="bfloat16", expected_numel=eff_cols)
    _check_tensor_meta(op, "residual_out", ro_shp, ro_dt, ro_nb, expected_dtype="bfloat16", expected_numel=exp_numel)
    _check_tensor_meta(op, "norm_out", no_shp, no_dt, no_nb, expected_dtype="bfloat16", expected_numel=exp_numel)

    check_status(
        get_lib().fig_fused_add_rms_norm(
            eff_ctx.handle,
            x_addr,
            r_addr,
            gm_addr,
            ro_addr,
            no_addr,
            ctypes.c_uint32(eff_rows),
            ctypes.c_uint32(eff_cols),
            ctypes.c_float(eps),
            ctypes.c_float(weight_offset),
        )
    )
    eff_ctx._pin_op_owners((x_own, r_own, gm_own, ro_own, no_own))
    return residual_out, norm_out


def rotary_pos(
    query: Any,
    key: Any,
    positions: Any,
    cos_sin_cache: Any,
    query_out: Any = None,
    key_out: Any = None,
    *,
    num_tokens: Optional[int] = None,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    rotary_dim: Optional[int] = None,
    max_pos: Optional[int] = None,
    is_neox: bool = True,
    ctx: Optional[GaudiContext] = None,
) -> Tuple[Any, Any]:
    """Fused Q+K Rotary Position Embedding (true in-place when query_out is None/query; Eager & Capture)."""
    op = "rotary_pos"
    q_out = query if query_out is None else query_out
    k_out = key if key_out is None else key_out
    eff_ctx = _infer_ctx(ctx, (query, key, positions, cos_sin_cache, q_out, k_out), op)
    q_addr, q_shp, q_dt, q_nb, q_own = _resolve_operand(query, "query", eff_ctx)
    k_addr, k_shp, k_dt, k_nb, k_own = _resolve_operand(key, "key", eff_ctx)
    p_addr, p_shp, p_dt, p_nb, p_own = _resolve_operand(positions, "positions", eff_ctx)
    cs_addr, cs_shp, cs_dt, cs_nb, cs_own = _resolve_operand(cos_sin_cache, "cos_sin_cache", eff_ctx)
    qo_addr, qo_shp, qo_dt, qo_nb, qo_own = _resolve_operand(q_out, "query_out", eff_ctx)
    ko_addr, ko_shp, ko_dt, ko_nb, ko_own = _resolve_operand(k_out, "key_out", eff_ctx)

    eff_t = num_tokens if num_tokens is not None else (
        p_shp[0] if p_shp and len(p_shp) == 1 else (q_shp[0] if q_shp and len(q_shp) >= 2 else None)
    )
    eff_d = head_dim if head_dim is not None else (
        q_shp[2] if q_shp and len(q_shp) == 3 else (k_shp[2] if k_shp and len(k_shp) == 3 else None)
    )
    eff_hq = num_q_heads
    if eff_hq is None and q_shp is not None:
        if len(q_shp) == 3:
            eff_hq = q_shp[1]
        elif len(q_shp) == 2 and eff_d is not None and q_shp[1] % eff_d == 0:
            eff_hq = q_shp[1] // eff_d
    eff_hkv = num_kv_heads
    if eff_hkv is None and k_shp is not None:
        if len(k_shp) == 3:
            eff_hkv = k_shp[1]
        elif len(k_shp) == 2 and eff_d is not None and k_shp[1] % eff_d == 0:
            eff_hkv = k_shp[1] // eff_d
    eff_max_pos = max_pos if max_pos is not None else (cs_shp[0] if cs_shp and len(cs_shp) == 2 else None)
    eff_rd = rotary_dim if rotary_dim is not None else (cs_shp[1] if cs_shp and len(cs_shp) == 2 else eff_d)

    if None in (eff_t, eff_hq, eff_hkv, eff_d, eff_rd, eff_max_pos):
        raise ValueError(f"{op}: missing shape metadata; pass explicit dimensions for 2D/unshaped operands")

    q_numel = eff_t * eff_hq * eff_d
    k_numel = eff_t * eff_hkv * eff_d
    _check_tensor_meta(op, "query", q_shp, q_dt, q_nb, expected_dtype="bfloat16", expected_numel=q_numel)
    _check_tensor_meta(op, "key", k_shp, k_dt, k_nb, expected_dtype="bfloat16", expected_numel=k_numel)
    _check_tensor_meta(op, "positions", p_shp, p_dt, p_nb, expected_dtype="int32", expected_numel=eff_t)
    _check_tensor_meta(op, "cos_sin_cache", cs_shp, cs_dt, cs_nb, expected_shape=(eff_max_pos, eff_rd), expected_dtype="bfloat16")
    _check_tensor_meta(op, "query_out", qo_shp, qo_dt, qo_nb, expected_dtype="bfloat16", expected_numel=q_numel)
    _check_tensor_meta(op, "key_out", ko_shp, ko_dt, ko_nb, expected_dtype="bfloat16", expected_numel=k_numel)

    check_status(
        get_lib().fig_rotary_pos(
            eff_ctx.handle,
            q_addr,
            k_addr,
            p_addr,
            cs_addr,
            qo_addr,
            ko_addr,
            ctypes.c_uint32(eff_t),
            ctypes.c_uint32(eff_hq),
            ctypes.c_uint32(eff_hkv),
            ctypes.c_uint32(eff_d),
            ctypes.c_uint32(eff_rd),
            ctypes.c_uint32(eff_max_pos),
            ctypes.c_uint32(1 if is_neox else 0),
        )
    )
    eff_ctx._pin_op_owners((q_own, k_own, p_own, cs_own, qo_own, ko_own))
    return q_out, k_out


def swiglu(
    gate_up: Any,
    out: Any,
    *,
    rows: Optional[int] = None,
    inter_dim: Optional[int] = None,
    dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """SwiGLU activation silu(gate) * up from packed [rows, 2 * inter_dim] (Eager & Capture)."""
    op = "swiglu"
    eff_ctx = _infer_ctx(ctx, (gate_up, out), op)
    gu_addr, gu_shp, gu_dt, gu_nb, gu_own = _resolve_operand(gate_up, "gate_up", eff_ctx)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_dt = normalize_dtype(dtype) if dtype is not None else (gu_dt or o_dt)
    eff_inter = inter_dim if inter_dim is not None else (
        o_shp[-1] if o_shp else (gu_shp[-1] // 2 if gu_shp and gu_shp[-1] % 2 == 0 else None)
    )
    if rows is not None:
        eff_rows = rows
    elif o_shp is not None and eff_inter is not None:
        total = _shape_numel(o_shp)
        if total % eff_inter != 0:
            raise ValueError(f"{op}: out shape {o_shp} not divisible by inter_dim={eff_inter}")
        eff_rows = total // eff_inter
    elif gu_shp is not None and eff_inter is not None:
        total = _shape_numel(gu_shp)
        if total % (2 * eff_inter) != 0:
            raise ValueError(f"{op}: gate_up shape {gu_shp} not divisible by 2*inter_dim={2 * eff_inter}")
        eff_rows = total // (2 * eff_inter)
    else:
        eff_rows = None
    if None in (eff_rows, eff_inter, eff_dt):
        raise ValueError(f"{op}: specify rows, inter_dim, dtype for unshaped PatchParams")

    _check_tensor_meta(op, "gate_up", gu_shp, gu_dt, gu_nb, expected_dtype=eff_dt, expected_numel=eff_rows * 2 * eff_inter)
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_dtype=eff_dt, expected_numel=eff_rows * eff_inter)

    check_status(
        get_lib().fig_swiglu(
            eff_ctx.handle,
            gu_addr,
            o_addr,
            ctypes.c_uint32(eff_rows),
            ctypes.c_uint32(eff_inter),
            ctypes.c_uint32(dtype_to_fig_enum(eff_dt)),
        )
    )
    eff_ctx._pin_op_owners((gu_own, o_own))
    return out


def gated_mul_add(
    x: Any,
    gate: Any,
    out: Any,
    *,
    residual: Any = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    sigmoid_gate: bool = True,
    gate_is_row_scalar: Optional[bool] = None,
    dtype: Any = None,
    gate_dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """Fused gated-multiply + optional residual add: out = x * act(gate) [+ residual] (Eager & Capture)."""
    op = "gated_mul_add"
    eff_ctx = _infer_ctx(ctx, (x, gate, residual, out), op)
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    g_addr, g_shp, g_dt, g_nb, g_own = _resolve_operand(gate, "gate", eff_ctx)
    r_addr, r_shp, r_dt, r_nb, r_own = _resolve_operand(residual, "residual", eff_ctx, allow_none=True)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)

    eff_dt = normalize_dtype(dtype) if dtype is not None else (x_dt or o_dt or r_dt)
    eff_gdt = normalize_dtype(gate_dtype) if gate_dtype is not None else (g_dt or eff_dt)
    eff_cols = cols if cols is not None else (x_shp[-1] if x_shp else (o_shp[-1] if o_shp else None))
    if rows is not None:
        eff_rows = rows
    elif x_shp is not None and eff_cols is not None:
        total = _shape_numel(x_shp)
        if total % eff_cols != 0:
            raise ValueError(f"{op}: x shape {x_shp} not divisible by cols={eff_cols}")
        eff_rows = total // eff_cols
    else:
        eff_rows = None
    if None in (eff_rows, eff_cols, eff_dt, eff_gdt):
        raise ValueError(f"{op}: specify rows, cols, dtype, gate_dtype for unshaped PatchParams")

    if gate_is_row_scalar is None:
        eff_row_scalar = bool(
            g_shp is not None and _shape_numel(g_shp) == eff_rows and eff_cols != 1
        )
    else:
        eff_row_scalar = bool(gate_is_row_scalar)

    exp_numel = eff_rows * eff_cols
    exp_gate_numel = eff_rows if eff_row_scalar else exp_numel
    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_dtype=eff_dt, expected_numel=exp_numel)
    _check_tensor_meta(op, "gate", g_shp, g_dt, g_nb, expected_dtype=eff_gdt, expected_numel=exp_gate_numel)
    if residual is not None:
        _check_tensor_meta(op, "residual", r_shp, r_dt, r_nb, expected_dtype=eff_dt, expected_numel=exp_numel)
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_dtype=eff_dt, expected_numel=exp_numel)

    check_status(
        get_lib().fig_gated_mul_add(
            eff_ctx.handle,
            x_addr,
            g_addr,
            r_addr,
            o_addr,
            ctypes.c_uint32(eff_rows),
            ctypes.c_uint32(eff_cols),
            ctypes.c_uint32(1 if sigmoid_gate else 0),
            ctypes.c_uint32(1 if eff_row_scalar else 0),
            ctypes.c_uint32(dtype_to_fig_enum(eff_dt)),
            ctypes.c_uint32(dtype_to_fig_enum(eff_gdt)),
        )
    )
    eff_ctx._pin_op_owners((x_own, g_own, r_own, o_own))
    return out


_MOE_QUANT_MAP = {
    "bf16": FIG_MOE_QUANT_BF16,
    "bfloat16": FIG_MOE_QUANT_BF16,
    "block_fp8": FIG_MOE_QUANT_BLOCK_FP8_128,
    "block_fp8_128": FIG_MOE_QUANT_BLOCK_FP8_128,
    "blockfp8": FIG_MOE_QUANT_BLOCK_FP8_128,
    "fp8": FIG_MOE_QUANT_BLOCK_FP8_128,
    "mxfp4": FIG_MOE_QUANT_MXFP4,
}

_MOE_SCORING_MAP = {
    "softmax": FIG_MOE_SCORING_SOFTMAX,
    "sigmoid": FIG_MOE_SCORING_SIGMOID,
    "sqrt_softplus": FIG_MOE_SCORING_SQRT_SOFTPLUS,
    "sqrtsoftplus": FIG_MOE_SCORING_SQRT_SOFTPLUS,
}

_MOE_ACT_MAP = {
    "silu": FIG_MOE_ACT_SILU,
    "silu_oai": FIG_MOE_ACT_SILU_OAI,
    "gelu_tanh": FIG_MOE_ACT_GELU_TANH,
}

_MOE_EXEC_MAP = {
    "auto": FIG_MOE_EXEC_AUTO,
    "vpu": FIG_MOE_EXEC_VPU_STREAMING,
    "vpu_streaming": FIG_MOE_EXEC_VPU_STREAMING,
    "hybrid_mme": FIG_MOE_EXEC_HYBRID_MME,
    "mme": FIG_MOE_EXEC_HYBRID_MME,
}


def _parse_enum_str(mapping: dict[str, int], value: str, name: str) -> int:
    key = value.strip().lower()
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unsupported {name}={value!r} (expected one of {sorted(set(mapping.keys()))})")


@dataclass(frozen=True)
class MoePlanInfo:
    resolved_mode: str
    local_experts: int
    max_pairs: int
    max_groups: int
    i_pad: int
    h_pad: int
    mme_cap: int
    mme_num_tiles: int
    mme_zero_overflow: bool
    mme_chunk_experts: int
    workspace_bytes: int
    sram_workspace_bytes: int
    fits_in_sram: bool
    uses_split_sram: bool

    @classmethod
    def _from_c(cls, s: FigMoePlanInfo) -> "MoePlanInfo":
        return cls(
            resolved_mode="hybrid_mme" if int(s.resolved_mode) == FIG_MOE_EXEC_HYBRID_MME else "vpu_streaming",
            local_experts=int(s.local_experts),
            max_pairs=int(s.max_pairs),
            max_groups=int(s.max_groups),
            i_pad=int(s.i_pad),
            h_pad=int(s.h_pad),
            mme_cap=int(s.mme_cap),
            mme_num_tiles=int(s.mme_num_tiles),
            mme_zero_overflow=bool(s.mme_zero_overflow == 1),
            mme_chunk_experts=int(s.mme_chunk_experts),
            workspace_bytes=int(s.workspace_bytes),
            sram_workspace_bytes=int(s.sram_workspace_bytes),
            fits_in_sram=bool(s.fits_in_sram == 1),
            uses_split_sram=bool(s.uses_split_sram == 1),
        )


def _build_moe_config(
    *,
    num_tokens: int,
    hidden_dim: int,
    inter_dim: int,
    num_experts: int,
    top_k: int,
    local_begin: int = 0,
    local_experts: int = 0,
    quant_mode: str = "bf16",
    scoring_mode: str = "softmax",
    act_mode: str = "silu",
    exec_mode: str = "auto",
    mme_capacity: int = 0,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    clamp_limit: float = 0.0,
    out_dtype: Any = "bfloat16",
) -> FigMoeConfig:
    cfg = FigMoeConfig()
    cfg.num_tokens = int(num_tokens)
    cfg.hidden_dim = int(hidden_dim)
    cfg.inter_dim = int(inter_dim)
    cfg.num_experts = int(num_experts)
    cfg.top_k = int(top_k)
    cfg.local_begin = int(local_begin)
    cfg.local_experts = int(local_experts)
    cfg.quant_mode = _parse_enum_str(_MOE_QUANT_MAP, quant_mode, "quant_mode")
    cfg.scoring_mode = _parse_enum_str(_MOE_SCORING_MAP, scoring_mode, "scoring_mode")
    cfg.act_mode = _parse_enum_str(_MOE_ACT_MAP, act_mode, "act_mode")
    cfg.exec_mode = _parse_enum_str(_MOE_EXEC_MAP, exec_mode, "exec_mode")
    cfg.mme_capacity = int(mme_capacity)
    cfg.renormalize = 1 if renormalize else 0
    cfg.routed_scale = float(routed_scale)
    cfg.clamp_limit = float(clamp_limit)
    cfg.out_dtype = dtype_to_fig_enum(out_dtype)
    return cfg


def moe_plan(
    num_tokens: int,
    hidden_dim: int,
    inter_dim: int,
    num_experts: int,
    top_k: int,
    *,
    local_begin: int = 0,
    local_experts: int = 0,
    quant_mode: str = "bf16",
    scoring_mode: str = "softmax",
    act_mode: str = "silu",
    exec_mode: str = "auto",
    mme_capacity: int = 0,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    clamp_limit: float = 0.0,
    out_dtype: Any = "bfloat16",
    sram_capacity_bytes: Optional[int] = None,
) -> MoePlanInfo:
    """Pure-host query of GaudiRT MoE execution plan (engine selection, SRAM/HBM workspace sizes).

    Pass ``sram_capacity_bytes=None`` for the default 48 MiB SRAM capacity; explicit ``0`` means
    0 bytes of SRAM (pure-HBM workspace planning).
    """
    sram_arg = _encode_sram_capacity(sram_capacity_bytes)
    cfg = _build_moe_config(
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_experts=num_experts,
        top_k=top_k,
        local_begin=local_begin,
        local_experts=local_experts,
        quant_mode=quant_mode,
        scoring_mode=scoring_mode,
        act_mode=act_mode,
        exec_mode=exec_mode,
        mme_capacity=mme_capacity,
        renormalize=renormalize,
        routed_scale=routed_scale,
        clamp_limit=clamp_limit,
        out_dtype=out_dtype,
    )
    info = FigMoePlanInfo()
    check_status(
        get_lib().fig_moe_plan_query(
            ctypes.byref(cfg),
            ctypes.c_uint64(sram_arg),
            ctypes.byref(info),
        )
    )
    return MoePlanInfo._from_c(info)


def moe_block(
    x: Any,
    w_router: Any,
    w13: Any,
    w2: Any,
    out: Any,
    *,
    top_k: int,
    correction_bias: Any = None,
    w13_scale: Any = None,
    w2_scale: Any = None,
    residual: Any = None,
    hbm_workspace: Any = None,
    num_tokens: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    inter_dim: Optional[int] = None,
    num_experts: Optional[int] = None,
    local_begin: int = 0,
    local_experts: Optional[int] = None,
    quant_mode: str = "bf16",
    scoring_mode: str = "softmax",
    act_mode: str = "silu",
    exec_mode: str = "auto",
    mme_capacity: int = 0,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    clamp_limit: float = 0.0,
    out_dtype: Any = None,
    ctx: Optional[GaudiContext] = None,
) -> Any:
    """Full End-to-End MoE Block (Router + Top-K + Routed Experts + Optional Fused Residual; Eager & Capture).

    Canonical weight layouts (Gaudi2 FCD-first; stored as [E_local, K, N_fcd] in row-major view):
      - bf16         : w13 [E_local, H, 2*I] bf16, w2 [E_local, I, H] bf16
      - block_fp8_128: w13 [E_local, H, 2*I] fp8_143/u8, w13_scale [E_local, ceil(H/128), ceil(2*I/128)] f32,
                       w2  [E_local, I, H]   fp8_143/u8, w2_scale  [E_local, ceil(I/128), ceil(H/128)]   f32
      - mxfp4        : w13 [E_local, H, I]   u8 (packed 2xE2M1), w13_scale [E_local, H/32, 2*I] u8 (OCP E8M0),
                       w2  [E_local, I, H/2] u8 (packed 2xE2M1), w2_scale  [E_local, I/32, H]   u8 (OCP E8M0)
    """
    op = "moe_block"
    eff_ctx = _infer_ctx(
        ctx,
        (x, w_router, correction_bias, w13, w13_scale, w2, w2_scale, residual, out, hbm_workspace),
        op,
    )
    x_addr, x_shp, x_dt, x_nb, x_own = _resolve_operand(x, "x", eff_ctx)
    wr_addr, wr_shp, wr_dt, wr_nb, wr_own = _resolve_operand(w_router, "w_router", eff_ctx)
    cb_addr, cb_shp, cb_dt, cb_nb, cb_own = _resolve_operand(correction_bias, "correction_bias", eff_ctx, allow_none=True)
    w13_addr, w13_shp, w13_dt, w13_nb, w13_own = _resolve_operand(w13, "w13", eff_ctx)
    w13s_addr, w13s_shp, w13s_dt, w13s_nb, w13s_own = _resolve_operand(w13_scale, "w13_scale", eff_ctx, allow_none=True)
    w2_addr, w2_shp, w2_dt, w2_nb, w2_own = _resolve_operand(w2, "w2", eff_ctx)
    w2s_addr, w2s_shp, w2s_dt, w2s_nb, w2s_own = _resolve_operand(w2_scale, "w2_scale", eff_ctx, allow_none=True)
    res_addr, res_shp, res_dt, res_nb, res_own = _resolve_operand(residual, "residual", eff_ctx, allow_none=True)
    o_addr, o_shp, o_dt, o_nb, o_own = _resolve_operand(out, "out", eff_ctx)
    ws_addr, ws_shp, ws_dt, ws_nb, ws_own = _resolve_operand(hbm_workspace, "hbm_workspace", eff_ctx, allow_none=True)

    q_enum = _parse_enum_str(_MOE_QUANT_MAP, quant_mode, "quant_mode")
    eff_t = num_tokens if num_tokens is not None else (x_shp[0] if x_shp and len(x_shp) == 2 else None)
    eff_h = hidden_dim if hidden_dim is not None else (
        x_shp[1] if x_shp and len(x_shp) == 2 else (wr_shp[1] if wr_shp and len(wr_shp) == 2 else None)
    )
    eff_e = num_experts if num_experts is not None else (wr_shp[0] if wr_shp and len(wr_shp) == 2 else None)
    eff_el = local_experts if local_experts is not None else (
        w13_shp[0] if w13_shp and len(w13_shp) == 3 else (w2_shp[0] if w2_shp and len(w2_shp) == 3 else 0)
    )
    if inter_dim is not None:
        eff_i = inter_dim
    elif w2_shp is not None and len(w2_shp) == 3:
        eff_i = w2_shp[1]
    elif w13_shp is not None and len(w13_shp) == 3:
        eff_i = w13_shp[2] if q_enum == FIG_MOE_QUANT_MXFP4 else (w13_shp[2] // 2 if w13_shp[2] % 2 == 0 else None)
    else:
        eff_i = None
    eff_odt = normalize_dtype(out_dtype) if out_dtype is not None else (o_dt or "bfloat16")

    if None in (eff_t, eff_h, eff_i, eff_e):
        raise ValueError(f"{op}: missing shape metadata; pass explicit dimensions for unshaped PatchParams")
    if eff_odt not in ("bfloat16", "float32"):
        raise ValueError(f"{op}: out_dtype must be bfloat16 or float32, got {eff_odt}")

    eff_el_resolved = eff_e if eff_el == 0 else eff_el
    out_eb = dtype_itemsize(eff_odt)
    _check_tensor_meta(op, "x", x_shp, x_dt, x_nb, expected_shape=(eff_t, eff_h), expected_dtype="bfloat16")
    _check_tensor_meta(op, "w_router", wr_shp, wr_dt, wr_nb, expected_shape=(eff_e, eff_h), expected_dtype="bfloat16")
    if correction_bias is not None:
        _check_tensor_meta(op, "correction_bias", cb_shp, cb_dt, cb_nb, expected_shape=(eff_e,), expected_dtype="float32")
    _check_tensor_meta(op, "out", o_shp, o_dt, o_nb, expected_shape=(eff_t, eff_h), expected_dtype=eff_odt, min_bytes=eff_t * eff_h * out_eb)
    if residual is not None:
        _check_tensor_meta(op, "residual", res_shp, res_dt, res_nb, expected_shape=(eff_t, eff_h), expected_dtype=eff_odt, min_bytes=eff_t * eff_h * out_eb)

    if q_enum == FIG_MOE_QUANT_BF16:
        _check_tensor_meta(op, "w13", w13_shp, w13_dt, w13_nb, expected_dtype="bfloat16", expected_numel=eff_el_resolved * eff_h * 2 * eff_i)
        _check_tensor_meta(op, "w2", w2_shp, w2_dt, w2_nb, expected_dtype="bfloat16", expected_numel=eff_el_resolved * eff_i * eff_h)
    elif q_enum == FIG_MOE_QUANT_BLOCK_FP8_128:
        if w13_dt is not None and w13_dt not in ("fp8_143", "uint8"):
            raise ValueError(f"{op}: w13 must have dtype fp8_143 or uint8 for block_fp8_128, got {w13_dt}")
        if w2_dt is not None and w2_dt not in ("fp8_143", "uint8"):
            raise ValueError(f"{op}: w2 must have dtype fp8_143 or uint8 for block_fp8_128, got {w2_dt}")
        if w13_scale is None or w2_scale is None:
            raise ValueError(f"{op}: w13_scale and w2_scale are required for block_fp8_128")
        _check_tensor_meta(op, "w13", w13_shp, None, w13_nb, expected_numel=eff_el_resolved * eff_h * 2 * eff_i)
        _check_tensor_meta(op, "w2", w2_shp, None, w2_nb, expected_numel=eff_el_resolved * eff_i * eff_h)
        n13_b, h_b, i_b = (2 * eff_i + 127) // 128, (eff_h + 127) // 128, (eff_i + 127) // 128
        _check_tensor_meta(op, "w13_scale", w13s_shp, w13s_dt, w13s_nb, expected_dtype="float32", expected_numel=eff_el_resolved * h_b * n13_b)
        _check_tensor_meta(op, "w2_scale", w2s_shp, w2s_dt, w2s_nb, expected_dtype="float32", expected_numel=eff_el_resolved * i_b * h_b)
    else:
        # OCP MXFP4
        if eff_h % 32 != 0 or eff_i % 32 != 0:
            raise ValueError(f"{op}: mxfp4 requires hidden_dim and inter_dim divisible by 32")
        if w13_scale is None or w2_scale is None:
            raise ValueError(f"{op}: w13_scale and w2_scale are required for mxfp4")
        _check_tensor_meta(op, "w13", w13_shp, w13_dt, w13_nb, expected_dtype="uint8", expected_numel=eff_el_resolved * eff_h * eff_i)
        _check_tensor_meta(op, "w13_scale", w13s_shp, w13s_dt, w13s_nb, expected_dtype="uint8", expected_numel=eff_el_resolved * (eff_h // 32) * 2 * eff_i)
        _check_tensor_meta(op, "w2", w2_shp, w2_dt, w2_nb, expected_dtype="uint8", expected_numel=eff_el_resolved * eff_i * (eff_h // 2))
        _check_tensor_meta(op, "w2_scale", w2s_shp, w2s_dt, w2s_nb, expected_dtype="uint8", expected_numel=eff_el_resolved * (eff_i // 32) * eff_h)

    cfg = _build_moe_config(
        num_tokens=eff_t,
        hidden_dim=eff_h,
        inter_dim=eff_i,
        num_experts=eff_e,
        top_k=top_k,
        local_begin=local_begin,
        local_experts=eff_el,
        quant_mode=quant_mode,
        scoring_mode=scoring_mode,
        act_mode=act_mode,
        exec_mode=exec_mode,
        mme_capacity=mme_capacity,
        renormalize=renormalize,
        routed_scale=routed_scale,
        clamp_limit=clamp_limit,
        out_dtype=eff_odt,
    )

    # Pass exact known workspace capacity to C++ for single-point validation against
    # the aligned remaining-SRAM plan (zero duplicated planning in Python).
    if hbm_workspace is None:
        ws_bytes_arg = 0
    elif ws_nb is not None:
        ws_bytes_arg = int(ws_nb)
    else:
        ws_bytes_arg = FIG_UNKNOWN_BYTES

    check_status(
        get_lib().fig_moe_block(
            eff_ctx.handle,
            ctypes.byref(cfg),
            x_addr,
            wr_addr,
            cb_addr,
            w13_addr,
            w13s_addr,
            w2_addr,
            w2s_addr,
            res_addr,
            o_addr,
            ws_addr,
            ctypes.c_uint64(ws_bytes_arg),
        )
    )
    eff_ctx._pin_op_owners((x_own, wr_own, cb_own, w13_own, w13s_own, w2_own, w2s_own, res_own, o_own, ws_own))
    return out
