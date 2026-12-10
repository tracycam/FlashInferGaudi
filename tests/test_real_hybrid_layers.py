# SPDX-License-Identifier: Apache-2.0
"""Stage 4c+: Complete real-weight single-card hybrid Transformer layer validation on Gaudi2.

All model-specific safetensors key mapping and offline weight layout transforms live strictly in
this L4 test module — zero model hardcoding exists in L0-L3 (GaudiRT / FlashInferGaudi).

Coverage:
  1. Complete Real-Weight Linear-Attention + 512-Expert BF16 MoE + SharedExpert Layer
     (Prefill T=128 -> 4 Decode steps T=1 on shared in-place conv_state & ssm_state):
       RMSNorm -> GatedDeltaNet -> FusedAddRMSNorm -> 512-Expert MoE + Residual -> SharedExpert
     Verifies Eager vs Whole-Layer Single-Graph `GaudiGraph` (0 bit diffs), independent FP64
     pointwise + L2 parity, and latency breakdown.
  2. Complete Real-Weight Full-Attention (GQA=12, D=256, Partial NeoX RoPE=64, QK-Norm, Sigmoid
     Output Gate, Paged KV Cache) + 512-Expert BF16 MoE + SharedExpert Layer:
       RMSNorm -> QKV+QKNorm+RoPE+AppendPagedKV+PagedAttn+SigmoidGate+OutProj
               -> FusedAddRMSNorm -> 512-Expert MoE + Residual -> SharedExpert
     Verifies Eager vs Whole-Layer Single-Graph `GaudiGraph` (0 bit diffs), metadata-only page-ID
     plan reuse on live outer graph, independent FP64 pointwise + L2 parity, and latency breakdown.
  3. Real-Checkpoint OCP MXFP4 MoE Block (E=384, H=5120, I=2304, top_k=6, SqrtSoftplus,
     correction_bias, routed_scale=1.5, clamp_limit=10.0; real E2M1 nibbles + OCP E8M0 scales):
     Verifies BOTH Decode (T=1 VpuStreaming) and Prefill (T=128 HybridMme zero-BF16 W4A8_E4M3)
     against independent FP64 reference, Eager vs GaudiGraph 0 bit diffs, and memory/latency receipt.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import flashinfer_gaudi as fig
from flashinfer_gaudi.device import bf16_u16_bytes_to_numpy_f32, float32_to_bf16_u16_bytes

MODULE_ID = int(os.environ.get("FLASHINFER_GAUDI_MODULE_ID", "2"))
HYBRID_MODEL_DIR_ENV = "GAUDI_REAL_LAYER_MODEL_DIR"
MXFP4_MODEL_DIR_ENV = "GAUDI_REAL_MXFP4_MODEL_DIR"


def _get_dir_env(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


pytestmark = pytest.mark.skipif(
    not fig.has_device_support(),
    reason="libflashinfer_gaudi.so built without Gaudi2 device support",
)


# =============================================================================
# Shared L4 Helpers: Safetensors Reader & Quantitative FP64 Verification Gates
# =============================================================================


def _read_safetensors_raw(
    model_dir: Path, keys: List[str]
) -> Dict[str, Tuple[Tuple[int, ...], str, bytes]]:
    """Read raw tensor bytes from single or sharded safetensors without requiring safetensors/torch."""
    index_path = model_dir / "model.safetensors.index.json"
    by_shard: Dict[Path, List[str]] = {}
    if index_path.is_file():
        wm = json.loads(index_path.read_text())["weight_map"]
        for k in keys:
            if k not in wm:
                raise KeyError(f"Missing safetensors key: {k}")
            by_shard.setdefault(model_dir / wm[k], []).append(k)
    else:
        single = model_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors[.index.json] found in {model_dir}")
        by_shard[single] = list(keys)

    out: Dict[str, Tuple[Tuple[int, ...], str, bytes]] = {}
    for shard_path, shard_keys in by_shard.items():
        with open(shard_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_start = 8 + hlen
            for k in shard_keys:
                meta = hdr[k]
                shp = tuple(int(d) for d in meta["shape"])
                dt = str(meta["dtype"])
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                f.seek(data_start + off0)
                out[k] = (shp, dt, f.read(off1 - off0))
    return out


def _as_bf16_bytes(raw_map: Dict[str, Tuple[Tuple[int, ...], str, bytes]], key: str, expected_shape: Tuple[int, ...]) -> bytes:
    shp, dt, raw = raw_map[key]
    assert shp == expected_shape, f"{key}: shape {shp} != expected {expected_shape}"
    if dt == "BF16":
        return raw
    if dt == "F32":
        return float32_to_bf16_u16_bytes(np.frombuffer(raw, dtype=np.float32).reshape(shp))
    raise ValueError(f"{key}: unsupported dtype {dt}")


def _bf16_bytes_to_f64(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    return bf16_u16_bytes_to_numpy_f32(raw, shape).astype(np.float64)


def _quantize_bf16_f32(arr: np.ndarray) -> np.ndarray:
    return bf16_u16_bytes_to_numpy_f32(float32_to_bf16_u16_bytes(arr), arr.shape)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softplus_f64(x: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    return np.where(x > threshold, x, np.log1p(np.exp(np.minimum(x, threshold))))


def _rms_norm_f64(x: np.ndarray, gamma: np.ndarray, eps: float, weight_offset: float = 0.0) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * inv_rms) * (gamma + weight_offset)


def _assert_pointwise_and_l2(
    got: np.ndarray,
    ref: np.ndarray,
    *,
    atol: float,
    rtol: float,
    max_l2_rel: float,
    label: str,
) -> Tuple[float, float]:
    assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
    assert np.all(np.isfinite(got)), f"{label}: non-finite values in device output!"
    got64 = got.astype(np.float64)
    ref64 = ref.astype(np.float64)
    abs_err = np.abs(got64 - ref64)
    tol = atol + rtol * np.abs(ref64)
    margin = abs_err - tol
    worst_flat = int(np.argmax(margin))
    worst_idx = np.unravel_index(worst_flat, ref64.shape)
    max_abs = float(np.max(abs_err))
    ref_norm = float(np.linalg.norm(ref64))
    l2_rel = float(np.linalg.norm(got64 - ref64) / max(ref_norm, 1e-12))
    assert float(margin[worst_idx]) <= 0.0, (
        f"{label}: pointwise FP64 tolerance exceeded at idx={worst_idx}: "
        f"got={got64[worst_idx]:.6e}, ref={ref64[worst_idx]:.6e}, "
        f"abs_err={abs_err[worst_idx]:.6e} > limit={tol[worst_idx]:.6e} "
        f"(atol={atol}, rtol={rtol})"
    )
    assert l2_rel <= max_l2_rel, f"{label}: l2_rel={l2_rel:.4e} > max_l2_rel={max_l2_rel}"
    return max_abs, l2_rel


def _bench_graph(ctx: fig.GaudiContext, g: fig.GaudiGraph, warmup: int = 5, iters: int = 20) -> Tuple[float, float]:
    """Return (single_step_sync_us, steady_state_amortized_us)."""
    for _ in range(warmup):
        g.launch()
    ctx.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        g.launch()
        ctx.synchronize()
    sync_us = (time.perf_counter() - t0) * 1e6 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        g.launch()
    ctx.synchronize()
    amort_us = (time.perf_counter() - t1) * 1e6 / iters
    return sync_us, amort_us


# =============================================================================
# Shared L4 MoE + SharedExpert Block (BF16 Real 512-Expert Checkpoint)
# =============================================================================


@dataclass(frozen=True)
class Bf16MoeSharedConfig:
    hidden_size: int
    moe_inter_size: int
    shared_inter_size: int
    num_experts: int
    top_k: int
    rms_norm_eps: float


@dataclass(frozen=True)
class Bf16MoeSharedWeightsHost:
    cfg: Bf16MoeSharedConfig
    gamma_mlp_bf16: bytes       # [H]
    w_router_bf16: bytes        # [E, H]
    w13_fcd_u16: np.ndarray     # [E, H, 2*I] uint16 (Gaudi2 FCD-first {2*I, H, E})
    w2_fcd_u16: np.ndarray      # [E, I, H]   uint16 (Gaudi2 FCD-first {H, I, E})
    w_sh_gu_bf16: bytes         # [2*I_sh, H] (concat [gate_proj, up_proj])
    w_sh_down_bf16: bytes       # [H, I_sh]
    w_sh_gate_bf16: bytes       # [1, H]


def _load_bf16_moe_shared(model_dir: Path, layer_idx: int) -> Bf16MoeSharedWeightsHost:
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    tc = cfg_raw.get("text_config", cfg_raw)
    cfg = Bf16MoeSharedConfig(
        hidden_size=int(tc["hidden_size"]),
        moe_inter_size=int(tc["moe_intermediate_size"]),
        shared_inter_size=int(tc["shared_expert_intermediate_size"]),
        num_experts=int(tc["num_experts"]),
        top_k=int(tc["num_experts_per_tok"]),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
    )
    prefix = f"model.language_model.layers.{layer_idx}"
    keys = [
        f"{prefix}.mlp_hyper_connection.hc_norm.weight",
        f"{prefix}.mlp.gate.weight",
        f"{prefix}.mlp.experts.gate_up_proj",
        f"{prefix}.mlp.experts.down_proj",
        f"{prefix}.mlp.shared_expert.gate_proj.weight",
        f"{prefix}.mlp.shared_expert.up_proj.weight",
        f"{prefix}.mlp.shared_expert.down_proj.weight",
        f"{prefix}.mlp.shared_expert_gate.weight",
    ]
    raw_map = _read_safetensors_raw(model_dir, keys)

    H = cfg.hidden_size
    I = cfg.moe_inter_size
    Ish = cfg.shared_inter_size
    E = cfg.num_experts

    # Extract real [H] RMSNorm weight slice from Layer's hc_norm [4*H]
    _, _, hc_raw = raw_map[f"{prefix}.mlp_hyper_connection.hc_norm.weight"]
    gamma_mlp_bf16 = hc_raw[: H * 2]

    w_router_bf16 = _as_bf16_bytes(raw_map, f"{prefix}.mlp.gate.weight", (E, H))
    w13_raw = _as_bf16_bytes(raw_map, f"{prefix}.mlp.experts.gate_up_proj", (E, 2 * I, H))
    w2_raw = _as_bf16_bytes(raw_map, f"{prefix}.mlp.experts.down_proj", (E, H, I))

    # Offline L4 layout transform: [E, N, K] -> Gaudi2 FCD-first [E, K, N] (single host copy!)
    w13_fcd_u16 = np.ascontiguousarray(
        np.frombuffer(w13_raw, dtype=np.uint16).reshape(E, 2 * I, H).transpose(0, 2, 1)
    )
    w2_fcd_u16 = np.ascontiguousarray(
        np.frombuffer(w2_raw, dtype=np.uint16).reshape(E, H, I).transpose(0, 2, 1)
    )

    w_sh_g = _as_bf16_bytes(raw_map, f"{prefix}.mlp.shared_expert.gate_proj.weight", (Ish, H))
    w_sh_u = _as_bf16_bytes(raw_map, f"{prefix}.mlp.shared_expert.up_proj.weight", (Ish, H))
    w_sh_gu_bf16 = w_sh_g + w_sh_u  # [2*Ish, H]
    w_sh_down_bf16 = _as_bf16_bytes(raw_map, f"{prefix}.mlp.shared_expert.down_proj.weight", (H, Ish))
    w_sh_gate_bf16 = _as_bf16_bytes(raw_map, f"{prefix}.mlp.shared_expert_gate.weight", (1, H))

    return Bf16MoeSharedWeightsHost(
        cfg=cfg,
        gamma_mlp_bf16=gamma_mlp_bf16,
        w_router_bf16=w_router_bf16,
        w13_fcd_u16=w13_fcd_u16,
        w2_fcd_u16=w2_fcd_u16,
        w_sh_gu_bf16=w_sh_gu_bf16,
        w_sh_down_bf16=w_sh_down_bf16,
        w_sh_gate_bf16=w_sh_gate_bf16,
    )


def _u16_bf16_to_f64(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def _moe_shared_forward_ref_f64(
    w: Bf16MoeSharedWeightsHost,
    attn_out_f64: np.ndarray,
    residual_f64: np.ndarray,
) -> np.ndarray:
    """Independent FP64 reference for FusedAddRMSNorm + 512-Expert Softmax MoE + SharedExpert."""
    cfg = w.cfg
    T, H = attn_out_f64.shape
    I = cfg.moe_inter_size
    Ish = cfg.shared_inter_size

    # 1. FusedAddRMSNorm (BF16 residual_out + RMSNorm)
    h_mid = attn_out_f64 + residual_f64
    gamma_mlp = _bf16_bytes_to_f64(w.gamma_mlp_bf16, (H,))
    ffn_in = _rms_norm_f64(h_mid, gamma_mlp, cfg.rms_norm_eps, weight_offset=0.0)

    # 2. Router Softmax + Top-K + Renormalize
    w_router = _bf16_bytes_to_f64(w.w_router_bf16, (cfg.num_experts, H))
    logits = ffn_in @ w_router.T  # [T, E]
    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-20

    # Top-K by logits (exact tie-break by lowest index)
    moe_out = h_mid.copy()
    expert_cache_w13: Dict[int, np.ndarray] = {}
    expert_cache_w2: Dict[int, np.ndarray] = {}
    for t in range(T):
        order = np.argsort(-logits[t], kind="stable")[: cfg.top_k]
        tw = probs[t, order]
        tw = tw / (np.sum(tw) + 1e-20)
        xt = ffn_in[t]
        acc = np.zeros(H, dtype=np.float64)
        for idx, wt in zip(order, tw):
            e = int(idx)
            if e not in expert_cache_w13:
                expert_cache_w13[e] = _u16_bf16_to_f64(w.w13_fcd_u16[e]).T  # [2*I, H]
                expert_cache_w2[e] = _u16_bf16_to_f64(w.w2_fcd_u16[e]).T    # [H, I]
            gu = expert_cache_w13[e] @ xt  # [2*I]
            act = _silu_f64(gu[:I]) * gu[I:]
            acc += wt * (expert_cache_w2[e] @ act)
        moe_out[t] += acc

    # 3. Shared Expert + Sigmoid scalar gate + residual add
    w_sh_gu = _bf16_bytes_to_f64(w.w_sh_gu_bf16, (2 * Ish, H))
    w_sh_down = _bf16_bytes_to_f64(w.w_sh_down_bf16, (H, Ish))
    w_sh_gate = _bf16_bytes_to_f64(w.w_sh_gate_bf16, (1, H))
    sh_gu = ffn_in @ w_sh_gu.T
    sh_act = _silu_f64(sh_gu[:, :Ish]) * sh_gu[:, Ish:]
    sh_down = sh_act @ w_sh_down.T
    sh_gate = _sigmoid_f64(ffn_in @ w_sh_gate.T)  # [T, 1]
    return moe_out + sh_down * sh_gate


class Bf16MoeSharedDeviceBlock:
    """Reusable real-weight BF16 MoE + SharedExpert block (works in Eager & outer GaudiGraph)."""

    def __init__(self, ctx: fig.GaudiContext, w: Bf16MoeSharedWeightsHost, max_tokens: int) -> None:
        self.ctx = ctx
        self.cfg = w.cfg
        H, I, Ish, E = w.cfg.hidden_size, w.cfg.moe_inter_size, w.cfg.shared_inter_size, w.cfg.num_experts
        self.gamma_mlp = ctx.from_host_bytes(w.gamma_mlp_bf16, (H,), "bfloat16")
        self.w_router = ctx.from_host_bytes(w.w_router_bf16, (E, H), "bfloat16")
        self.w13 = ctx.from_host_bytes(w.w13_fcd_u16.tobytes(), (E, H, 2 * I), "bfloat16")
        self.w2 = ctx.from_host_bytes(w.w2_fcd_u16.tobytes(), (E, I, H), "bfloat16")
        self.w_sh_gu = ctx.from_host_bytes(w.w_sh_gu_bf16, (2 * Ish, H), "bfloat16")
        self.w_sh_down = ctx.from_host_bytes(w.w_sh_down_bf16, (H, Ish), "bfloat16")
        self.w_sh_gate = ctx.from_host_bytes(w.w_sh_gate_bf16, (1, H), "bfloat16")

        self._h_mid = ctx.empty((max_tokens, H), dtype="bfloat16")
        self._ffn_in = ctx.empty((max_tokens, H), dtype="bfloat16")
        self._moe_out = ctx.empty((max_tokens, H), dtype="bfloat16")
        self._sh_gu = ctx.empty((max_tokens, 2 * Ish), dtype="bfloat16")
        self._sh_act = ctx.empty((max_tokens, Ish), dtype="bfloat16")
        self._sh_down = ctx.empty((max_tokens, H), dtype="bfloat16")
        self._sh_gate = ctx.empty((max_tokens, 1), dtype="float32")

        # Query MoE plan for max_tokens to allocate HBM scratch only if needed
        p_max = fig.moe_plan(
            num_tokens=max_tokens, hidden_dim=H, inter_dim=I, num_experts=E,
            top_k=w.cfg.top_k, quant_mode="bf16", scoring_mode="softmax", act_mode="silu",
            exec_mode="auto", sram_capacity_bytes=ctx.sram_capacity,
        )
        self._moe_ws = (
            ctx.empty((p_max.workspace_bytes,), dtype="uint8") if not p_max.fits_in_sram else None
        )

    @staticmethod
    def _slice(buf: fig.DeviceTensor, t: int, cols: int) -> fig.DeviceTensor:
        eb = 2 if buf.dtype == "bfloat16" else 4
        return buf.byte_slice(0, t * cols * eb, buf.dtype).view(t, cols)

    def emit_ops(self, attn_out, residual_in, y_out, t_len: int) -> None:
        H, Ish = self.cfg.hidden_size, self.cfg.shared_inter_size
        h_mid = self._slice(self._h_mid, t_len, H)
        ffn_in = self._slice(self._ffn_in, t_len, H)
        moe_out = self._slice(self._moe_out, t_len, H)
        sh_gu = self._slice(self._sh_gu, t_len, 2 * Ish)
        sh_act = self._slice(self._sh_act, t_len, Ish)
        sh_down = self._slice(self._sh_down, t_len, H)
        sh_gate = self._slice(self._sh_gate, t_len, 1)

        # 1. Fused residual add + post-attention RMSNorm
        fig.fused_add_rms_norm(
            attn_out, residual_in, self.gamma_mlp, h_mid, ffn_in,
            eps=self.cfg.rms_norm_eps, weight_offset=0.0,
        )
        # 2. 512-Expert BF16 MoE Block with fused residual writeback (h_mid + routed_experts)
        plan = fig.moe_plan(
            num_tokens=t_len, hidden_dim=H, inter_dim=self.cfg.moe_inter_size,
            num_experts=self.cfg.num_experts, top_k=self.cfg.top_k,
            quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
            sram_capacity_bytes=self.ctx.sram_capacity,
        )
        ws = None if plan.fits_in_sram else self._moe_ws
        fig.moe_block(
            ffn_in, self.w_router, self.w13, self.w2, moe_out,
            top_k=self.cfg.top_k, residual=h_mid, hbm_workspace=ws,
            quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
        )
        # 3. Shared Expert (GateUp GEMM -> SwiGLU -> Down GEMM) + scalar sigmoid gate + residual add
        fig.gemm(ffn_in, self.w_sh_gu, sh_gu, trans_b=True)
        fig.gemm(ffn_in, self.w_sh_gate, sh_gate, trans_b=True, dtype_out="float32")
        fig.swiglu(sh_gu, sh_act)
        fig.gemm(sh_act, self.w_sh_down, sh_down, trans_b=True)
        fig.gated_mul_add(
            sh_down, sh_gate, y_out,
            residual=moe_out, sigmoid_gate=True, gate_is_row_scalar=True,
        )


@pytest.fixture(scope="module")
def gaudi_ctx():
    with fig.GaudiContext(module_id=MODULE_ID) as ctx:
        yield ctx
        ctx.synchronize()
    gc.collect()


@pytest.fixture(autouse=True)
def _reap_tensors_after_test():
    yield
    gc.collect()


# =============================================================================
# Test 1: Complete Real-Weight Hybrid Linear-Attn (GDN) + 512-Expert MoE Layer
# =============================================================================


@pytest.mark.skipif(
    _get_dir_env(HYBRID_MODEL_DIR_ENV) is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run real-weight hybrid layer tests",
)
def test_real_hybrid_linear_attn_plus_moe_layer(gaudi_ctx: fig.GaudiContext):
    from test_real_qwen_linear_attn_layer import (
        RealLinearAttnDeviceLayer,
        linear_attn_forward_ref_f64,
        load_real_linear_attn_layer,
    )

    mdir = _get_dir_env(HYBRID_MODEL_DIR_ENV)
    assert mdir is not None

    lin_w = load_real_linear_attn_layer(mdir, layer_idx=0)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=0)
    H = lin_w.cfg.hidden_size
    assert H == moe_w.cfg.hidden_size

    # Real input norm slice from Layer 0 attn_hyper_connection.hc_norm [4*H]
    raw_hc = _read_safetensors_raw(mdir, ["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"])
    gamma_attn_bf16 = raw_hc["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"][2][: H * 2]
    gamma_attn_f64 = _bf16_bytes_to_f64(gamma_attn_bf16, (H,))

    rng = np.random.default_rng(4242)
    t_pre = 128
    n_dec = 4
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

    # 1. Independent FP64 CPU Reference
    cs_ref = np.zeros((lin_w.cfg.conv_state_len, lin_w.cfg.qkv_dim), dtype=np.float64)
    ss_ref = np.zeros((lin_w.cfg.num_v_heads, lin_w.cfg.head_v_dim, lin_w.cfg.head_k_dim), dtype=np.float64)
    h_pre_norm = _rms_norm_f64(x_pre_h.astype(np.float64), gamma_attn_f64, lin_w.cfg.rms_norm_eps)
    attn_pre_ref, cs_ref, ss_ref = linear_attn_forward_ref_f64(lin_w, h_pre_norm.astype(np.float32), cs_ref, ss_ref)
    y_pre_ref = _moe_shared_forward_ref_f64(moe_w, attn_pre_ref, x_pre_h.astype(np.float64))

    y_dec_refs: List[np.ndarray] = []
    for step in range(n_dec):
        hn = _rms_norm_f64(x_dec_h[step].astype(np.float64), gamma_attn_f64, lin_w.cfg.rms_norm_eps)
        ao, cs_ref, ss_ref = linear_attn_forward_ref_f64(lin_w, hn.astype(np.float32), cs_ref, ss_ref)
        y_dec_refs.append(_moe_shared_forward_ref_f64(moe_w, ao, x_dec_h[step].astype(np.float64)))

    # 2. Device execution (Eager vs Whole-Layer Single-Graph GaudiGraph)
    ctx = gaudi_ctx
    gamma_attn_d = ctx.from_host_bytes(gamma_attn_bf16, (H,), "bfloat16")
    lin_dev = RealLinearAttnDeviceLayer(ctx, lin_w, num_slots=2, slot_id=1, max_prefill_tokens=t_pre)
    moe_dev = Bf16MoeSharedDeviceBlock(ctx, moe_w, max_tokens=t_pre)

    h_norm_buf = ctx.empty((t_pre, H), dtype="bfloat16")
    attn_out_buf = ctx.empty((t_pre, H), dtype="bfloat16")
    qsl_pre = ctx.from_int32([0, t_pre])
    x_pre_d = ctx.from_float32(x_pre_h, dtype="bfloat16")
    y_pre_d = ctx.empty((t_pre, H), dtype="bfloat16")
    x_dec_ds = [ctx.from_float32(arr, dtype="bfloat16") for arr in x_dec_h]
    y_dec_ds = [ctx.empty((1, H), dtype="bfloat16") for _ in range(n_dec)]

    def emit_full_layer(x_in, y_out, t_len: int, is_prefill: bool) -> None:
        hn = h_norm_buf.byte_slice(0, t_len * H * 2, "bfloat16").view(t_len, H)
        ao = attn_out_buf.byte_slice(0, t_len * H * 2, "bfloat16").view(t_len, H)
        fig.rms_norm(x_in, gamma_attn_d, hn, eps=lin_w.cfg.rms_norm_eps)
        if is_prefill:
            lin_dev.emit_prefill_ops(hn, ao, qsl_pre, t_len, has_init=False)
        else:
            lin_dev.emit_decode_ops(hn, ao)
        moe_dev.emit_ops(ao, x_in, y_out, t_len)

    # --- Eager ---
    lin_dev.reset_states()
    y_pre_d.fill_u32(0x7FC17FC1)
    sub0 = ctx.last_submit_seq
    emit_full_layer(x_pre_d, y_pre_d, t_pre, is_prefill=True)
    eager_pre_submits = ctx.last_submit_seq - sub0
    y_pre_eager_u16 = y_pre_d.to_numpy_u16()
    y_pre_eager_f32 = y_pre_d.to_numpy_f32()

    y_dec_eager_u16: List[np.ndarray] = []
    y_dec_eager_f32: List[np.ndarray] = []
    eager_dec_submits = 0
    for step in range(n_dec):
        y_dec_ds[step].fill_u32(0x7FC17FC1)
        s0 = ctx.last_submit_seq
        emit_full_layer(x_dec_ds[step], y_dec_ds[step], 1, is_prefill=False)
        eager_dec_submits = ctx.last_submit_seq - s0
        y_dec_eager_u16.append(y_dec_ds[step].to_numpy_u16())
        y_dec_eager_f32.append(y_dec_ds[step].to_numpy_f32())
    cs_eager_u16 = lin_dev.conv_state.to_numpy_u16()[1]
    ss_eager_f32 = lin_dev.ssm_state.to_numpy_f32()[1]

    # --- Whole-Layer Single-Graph GaudiGraph ---
    with ctx.graph() as g_pre:
        p_x_pre = g_pre.param_addr(x_pre_d)
        p_y_pre = g_pre.param_addr(y_pre_d)
        emit_full_layer(p_x_pre, p_y_pre, t_pre, is_prefill=True)

    with ctx.graph() as g_dec:
        p_x_dec = g_dec.param_addr(x_dec_ds[0])
        p_y_dec = g_dec.param_addr(y_dec_ds[0])
        emit_full_layer(p_x_dec, p_y_dec, 1, is_prefill=False)

    # Standalone breakdown graphs for T=1 decode (LinearAttn vs MoE+Shared)
    with ctx.graph() as g_dec_attn:
        hn1 = h_norm_buf.byte_slice(0, H * 2, "bfloat16").view(1, H)
        ao1 = attn_out_buf.byte_slice(0, H * 2, "bfloat16").view(1, H)
        fig.rms_norm(x_dec_ds[0], gamma_attn_d, hn1, eps=lin_w.cfg.rms_norm_eps)
        lin_dev.emit_decode_ops(hn1, ao1)
    with ctx.graph() as g_dec_moe:
        ao1 = attn_out_buf.byte_slice(0, H * 2, "bfloat16").view(1, H)
        moe_dev.emit_ops(ao1, x_dec_ds[0], y_dec_ds[0], 1)

    try:
        lin_dev.reset_states()
        y_pre_d.fill_u32(0x7FC27FC2)
        g_pre.set_addr(p_x_pre, x_pre_d)
        g_pre.set_addr(p_y_pre, y_pre_d)
        s_pre = ctx.last_submit_seq
        g_pre.launch()
        assert ctx.last_submit_seq - s_pre == 1
        y_pre_graph_u16 = y_pre_d.to_numpy_u16()

        y_dec_graph_u16: List[np.ndarray] = []
        for step in range(n_dec):
            y_dec_ds[step].fill_u32(0x7FC27FC2)
            g_dec.set_addr(p_x_dec, x_dec_ds[step])
            g_dec.set_addr(p_y_dec, y_dec_ds[step])
            s_dec = ctx.last_submit_seq
            g_dec.launch()
            assert ctx.last_submit_seq - s_dec == 1
            y_dec_graph_u16.append(y_dec_ds[step].to_numpy_u16())

        cs_graph_u16 = lin_dev.conv_state.to_numpy_u16()[1]
        ss_graph_f32 = lin_dev.ssm_state.to_numpy_f32()[1]

        # 0 bit diffs Eager vs Single-Graph!
        assert int(np.sum(y_pre_eager_u16 != y_pre_graph_u16)) == 0
        for step in range(n_dec):
            assert int(np.sum(y_dec_eager_u16[step] != y_dec_graph_u16[step])) == 0
        assert int(np.sum(cs_eager_u16 != cs_graph_u16)) == 0
        assert int(np.sum(ss_eager_f32.view(np.uint32) != ss_graph_f32.view(np.uint32))) == 0

        # Pointwise + L2 FP64 gates
        pre_max, pre_l2 = _assert_pointwise_and_l2(
            y_pre_eager_f32, y_pre_ref, atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
            label="Hybrid Layer 0 (GDN+512MoE) prefill(T=128) y",
        )
        dec_max, dec_l2 = 0.0, 0.0
        for step in range(n_dec):
            dm, dl = _assert_pointwise_and_l2(
                y_dec_eager_f32[step], y_dec_refs[step], atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                label=f"Hybrid Layer 0 (GDN+512MoE) decode[{step}] y",
            )
            dec_max, dec_l2 = max(dec_max, dm), max(dec_l2, dl)
        ss_max, ss_l2 = _assert_pointwise_and_l2(
            ss_eager_f32, ss_ref, atol=1.5e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
            label="Hybrid Layer 0 final ssm_state",
        )

        # Latency breakdown
        pre_sync_us, pre_amort_us = _bench_graph(ctx, g_pre, warmup=3, iters=10)
        dec_sync_us, dec_amort_us = _bench_graph(ctx, g_dec, warmup=5, iters=30)
        _, attn_dec_us = _bench_graph(ctx, g_dec_attn, warmup=5, iters=30)
        _, moe_dec_us = _bench_graph(ctx, g_dec_moe, warmup=5, iters=30)

        print(
            f"\n  [Complete Real Hybrid Layer 0: GDN + 512-Expert BF16 MoE + SharedExpert]\n"
            f"    Eager vs Whole-Layer Graph      : 0 bit diffs (prefill, 4x decode, conv_state, ssm_state)\n"
            f"    Host submits (Eager -> Graph)   : prefill {eager_pre_submits} -> 1, decode {eager_dec_submits} -> 1\n"
            f"    Prefill(T=128) vs FP64          : max_abs={pre_max:.4e}, l2_rel={pre_l2:.4e}\n"
            f"    Decode(4 steps) vs FP64         : worst max_abs={dec_max:.4e}, l2_rel={dec_l2:.4e}\n"
            f"    Final ssm_state vs FP64         : max_abs={ss_max:.4e}, l2_rel={ss_l2:.4e}\n"
            f"    Prefill(T=128) Graph latency    : sync={pre_sync_us:.1f} us, amort={pre_amort_us:.1f} us "
            f"(MME={g_pre.stats.num_mme_ops}, TPC={g_pre.stats.num_tpc_ops}, peak_SRAM={g_pre.stats.peak_capture_sram_bytes / (1024**2):.2f} MiB)\n"
            f"    Decode(T=1) Graph latency       : sync={dec_sync_us:.1f} us, amort={dec_amort_us:.1f} us "
            f"(breakdown: GDN={attn_dec_us:.1f} us, MoE+Shared={moe_dec_us:.1f} us)\n"
            f"    Tracked HBM peak                : {ctx.hbm_peak_bytes / (1024**3):.2f} GiB"
        )
    finally:
        g_pre.close()
        g_dec.close()
        g_dec_attn.close()
        g_dec_moe.close()


# =============================================================================
# Test 2: Complete Real-Weight Full-Attn (D=256, GQA=12, RoPE=64) + 512-Expert MoE
# =============================================================================


@dataclass(frozen=True)
class FullAttnConfig:
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    rms_norm_eps: float


@dataclass(frozen=True)
class FullAttnWeightsHost:
    cfg: FullAttnConfig
    gamma_attn_bf16: bytes  # [H]
    w_q_bf16: bytes         # [Hq*D, H] (deinterleaved once in L4 loader from q_proj [Hq, 2, D, H])
    w_gate_bf16: bytes      # [Hq*D, H]
    w_k_bf16: bytes         # [Hkv*D, H]
    w_v_bf16: bytes         # [Hkv*D, H]
    w_o_bf16: bytes         # [H, Hq*D]
    q_norm_bf16: bytes      # [D] (weight_offset=1.0)
    k_norm_bf16: bytes      # [D] (weight_offset=1.0)


def _load_real_full_attn_layer(model_dir: Path, layer_idx: int = 3) -> FullAttnWeightsHost:
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    tc = cfg_raw.get("text_config", cfg_raw)
    hd = int(tc["head_dim"])
    rp = tc.get("rope_parameters", {})
    rot_factor = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0)))
    rot_dim = int(round(hd * rot_factor))
    cfg = FullAttnConfig(
        hidden_size=int(tc["hidden_size"]),
        num_q_heads=int(tc["num_attention_heads"]),
        num_kv_heads=int(tc["num_key_value_heads"]),
        head_dim=hd,
        rotary_dim=rot_dim,
        rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0))),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
    )
    prefix = f"model.language_model.layers.{layer_idx}"
    keys = [
        f"{prefix}.attn_hyper_connection.hc_norm.weight",
        f"{prefix}.self_attn.q_proj.weight",
        f"{prefix}.self_attn.k_proj.weight",
        f"{prefix}.self_attn.v_proj.weight",
        f"{prefix}.self_attn.o_proj.weight",
        f"{prefix}.self_attn.q_norm.weight",
        f"{prefix}.self_attn.k_norm.weight",
    ]
    raw_map = _read_safetensors_raw(model_dir, keys)

    H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    gamma_attn_bf16 = raw_map[f"{prefix}.attn_hyper_connection.hc_norm.weight"][2][: H * 2]

    # Offline L4 deinterleave of q_proj [Hq*2*D, H] -> [Hq, 2, D, H] -> w_q [Hq*D, H] + w_gate [Hq*D, H]
    q_proj_raw = _as_bf16_bytes(raw_map, f"{prefix}.self_attn.q_proj.weight", (Hq * 2 * D, H))
    q_proj_u16 = np.frombuffer(q_proj_raw, dtype=np.uint16).reshape(Hq, 2, D, H)
    w_q_bf16 = np.ascontiguousarray(q_proj_u16[:, 0, :, :].reshape(Hq * D, H)).tobytes()
    w_gate_bf16 = np.ascontiguousarray(q_proj_u16[:, 1, :, :].reshape(Hq * D, H)).tobytes()

    return FullAttnWeightsHost(
        cfg=cfg,
        gamma_attn_bf16=gamma_attn_bf16,
        w_q_bf16=w_q_bf16,
        w_gate_bf16=w_gate_bf16,
        w_k_bf16=_as_bf16_bytes(raw_map, f"{prefix}.self_attn.k_proj.weight", (Hkv * D, H)),
        w_v_bf16=_as_bf16_bytes(raw_map, f"{prefix}.self_attn.v_proj.weight", (Hkv * D, H)),
        w_o_bf16=_as_bf16_bytes(raw_map, f"{prefix}.self_attn.o_proj.weight", (H, Hq * D)),
        q_norm_bf16=_as_bf16_bytes(raw_map, f"{prefix}.self_attn.q_norm.weight", (D,)),
        k_norm_bf16=_as_bf16_bytes(raw_map, f"{prefix}.self_attn.k_norm.weight", (D,)),
    )


def _build_cos_sin_cache(max_pos: int, rotary_dim: int, theta: float) -> Tuple[bytes, np.ndarray]:
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    pos = np.arange(max_pos, dtype=np.float64)
    angles = np.outer(pos, inv_freq)  # [max_pos, half]
    cs_f32 = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)
    raw = float32_to_bf16_u16_bytes(cs_f32)
    return raw, _bf16_bytes_to_f64(raw, (max_pos, rotary_dim))


def _apply_neox_rope_f64(x: np.ndarray, positions: np.ndarray, cos_sin_f64: np.ndarray, rotary_dim: int) -> np.ndarray:
    """x: [T, H, D], positions: [T], cos_sin_f64: [max_pos, rotary_dim]."""
    half = rotary_dim // 2
    out = x.copy()
    c = cos_sin_f64[positions, :half][:, None, :]  # [T, 1, half]
    s = cos_sin_f64[positions, half:][:, None, :]
    x0 = x[:, :, :half]
    x1 = x[:, :, half:rotary_dim]
    out[:, :, :half] = x0 * c - x1 * s
    out[:, :, half:rotary_dim] = x1 * c + x0 * s
    return out


def _full_attn_step_ref_f64(
    w: FullAttnWeightsHost,
    x_f64: np.ndarray,
    positions: np.ndarray,
    cos_sin_f64: np.ndarray,
    k_hist: List[np.ndarray],
    v_hist: List[np.ndarray],
) -> np.ndarray:
    """Independent FP64 reference for FullAttn (RMSNorm -> QKV+QKNorm+RoPE+CausalGQA+SigmoidGate+OutProj)."""
    cfg = w.cfg
    T, H = x_f64.shape
    Hq, Hkv, D = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    gqa = Hq // Hkv

    gamma_attn = _bf16_bytes_to_f64(w.gamma_attn_bf16, (H,))
    hn = _rms_norm_f64(x_f64, gamma_attn, cfg.rms_norm_eps)

    q = (hn @ _bf16_bytes_to_f64(w.w_q_bf16, (Hq * D, H)).T).reshape(T, Hq, D)
    gate = (hn @ _bf16_bytes_to_f64(w.w_gate_bf16, (Hq * D, H)).T).reshape(T, Hq, D)
    k = (hn @ _bf16_bytes_to_f64(w.w_k_bf16, (Hkv * D, H)).T).reshape(T, Hkv, D)
    v = (hn @ _bf16_bytes_to_f64(w.w_v_bf16, (Hkv * D, H)).T).reshape(T, Hkv, D)

    q = _rms_norm_f64(q, _bf16_bytes_to_f64(w.q_norm_bf16, (D,)), cfg.rms_norm_eps, weight_offset=1.0)
    k = _rms_norm_f64(k, _bf16_bytes_to_f64(w.k_norm_bf16, (D,)), cfg.rms_norm_eps, weight_offset=1.0)
    q = _apply_neox_rope_f64(q, positions, cos_sin_f64, cfg.rotary_dim)
    k = _apply_neox_rope_f64(k, positions, cos_sin_f64, cfg.rotary_dim)

    k_hist.append(k)
    v_hist.append(v)
    k_all = np.concatenate(k_hist, axis=0)  # [kv_len, Hkv, D]
    v_all = np.concatenate(v_hist, axis=0)
    kv_len = k_all.shape[0]
    q_start = kv_len - T

    scale = 1.0 / math.sqrt(float(D))
    attn_out = np.zeros((T, Hq, D), dtype=np.float64)
    for hq in range(Hq):
        hkv = hq // gqa
        scores = (q[:, hq, :] @ k_all[:, hkv, :].T) * scale  # [T, kv_len]
        for ti in range(T):
            scores[ti, q_start + ti + 1 :] = -1e30
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out[:, hq, :] = probs @ v_all[:, hkv, :]

    gated = (attn_out * _sigmoid_f64(gate)).reshape(T, Hq * D)
    return gated @ _bf16_bytes_to_f64(w.w_o_bf16, (H, Hq * D)).T


@pytest.mark.skipif(
    _get_dir_env(HYBRID_MODEL_DIR_ENV) is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run real-weight hybrid layer tests",
)
def test_real_hybrid_full_attn_plus_moe_layer(gaudi_ctx: fig.GaudiContext):
    mdir = _get_dir_env(HYBRID_MODEL_DIR_ENV)
    assert mdir is not None

    attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
    cfg = attn_w.cfg
    H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim

    rng = np.random.default_rng(3030)
    t_pre = 128
    n_dec = 4
    page_size = 16
    max_pages = 32
    max_pos = 512

    cos_sin_bf16, cos_sin_f64 = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

    # 1. Independent FP64 CPU reference: Prefill (T=128) -> 4 Decode steps (T=1)
    k_hist: List[np.ndarray] = []
    v_hist: List[np.ndarray] = []
    ao_pre_ref = _full_attn_step_ref_f64(
        attn_w, x_pre_h.astype(np.float64), np.arange(t_pre, dtype=np.int32), cos_sin_f64, k_hist, v_hist
    )
    y_pre_ref = _moe_shared_forward_ref_f64(moe_w, ao_pre_ref, x_pre_h.astype(np.float64))

    y_dec_refs: List[np.ndarray] = []
    for step in range(n_dec):
        pos_s = np.array([t_pre + step], dtype=np.int32)
        ao_s = _full_attn_step_ref_f64(attn_w, x_dec_h[step].astype(np.float64), pos_s, cos_sin_f64, k_hist, v_hist)
        y_dec_refs.append(_moe_shared_forward_ref_f64(moe_w, ao_s, x_dec_h[step].astype(np.float64)))

    # Non-trivial scrambled physical page order (9 pages for 128 + 4 = 132 tokens)
    phys_pages = [11, 3, 27, 5, 19, 1, 24, 9, 14]

    ctx = gaudi_ctx
    gamma_attn_d = ctx.from_host_bytes(attn_w.gamma_attn_bf16, (H,), "bfloat16")
    w_q_d = ctx.from_host_bytes(attn_w.w_q_bf16, (Hq * D, H), "bfloat16")
    w_gate_d = ctx.from_host_bytes(attn_w.w_gate_bf16, (Hq * D, H), "bfloat16")
    w_k_d = ctx.from_host_bytes(attn_w.w_k_bf16, (Hkv * D, H), "bfloat16")
    w_v_d = ctx.from_host_bytes(attn_w.w_v_bf16, (Hkv * D, H), "bfloat16")
    w_o_d = ctx.from_host_bytes(attn_w.w_o_bf16, (H, Hq * D), "bfloat16")
    q_norm_d = ctx.from_host_bytes(attn_w.q_norm_bf16, (D,), "bfloat16")
    k_norm_d = ctx.from_host_bytes(attn_w.k_norm_bf16, (D,), "bfloat16")
    cos_sin_d = ctx.from_host_bytes(cos_sin_bf16, (max_pos, cfg.rotary_dim), "bfloat16")
    moe_dev = Bf16MoeSharedDeviceBlock(ctx, moe_w, max_tokens=t_pre)

    # Paged KV cache (HND layout) & FlashInferGaudi wrappers
    k_cache = ctx.zeros((max_pages, Hkv, page_size, D), dtype="bfloat16")
    v_cache = ctx.zeros((max_pages, Hkv, page_size, D), dtype="bfloat16")
    ws_pre = ctx.empty((1024 * 1024,), dtype="uint8")
    ws_dec = ctx.empty((1024 * 1024,), dtype="uint8")
    w_pre = fig.BatchPrefillWithPagedKVCacheWrapper(ws_pre, kv_layout="HND")
    w_dec = fig.BatchDecodeWithPagedKVCacheWrapper(ws_dec, kv_layout="HND")

    # Scratch buffers
    hn_buf = ctx.empty((t_pre, H), dtype="bfloat16")
    q_buf = ctx.empty((t_pre, Hq, D), dtype="bfloat16")
    g_buf = ctx.empty((t_pre, Hq, D), dtype="bfloat16")
    k_buf = ctx.empty((t_pre, Hkv, D), dtype="bfloat16")
    v_buf = ctx.empty((t_pre, Hkv, D), dtype="bfloat16")
    ao_buf = ctx.empty((t_pre, Hq, D), dtype="bfloat16")
    ag_buf = ctx.empty((t_pre, Hq * D), dtype="bfloat16")
    o_buf = ctx.empty((t_pre, H), dtype="bfloat16")

    x_pre_d = ctx.from_float32(x_pre_h, dtype="bfloat16")
    y_pre_d = ctx.empty((t_pre, H), dtype="bfloat16")
    x_dec_ds = [ctx.from_float32(arr, dtype="bfloat16") for arr in x_dec_h]
    y_dec_ds = [ctx.empty((1, H), dtype="bfloat16") for _ in range(n_dec)]

    # Precompute prefill slots & positions
    pre_pages = phys_pages[:8]
    pre_slots = fig.build_append_slots(
        [0] * t_pre, list(range(t_pre)), [0, 8], pre_pages, [page_size],
        page_size=page_size, num_kv_heads=Hkv, max_num_pages=max_pages, kv_layout="HND",
    )
    pos_pre_d = ctx.from_int32(list(range(t_pre)))
    slots_pre_d = ctx.from_int32(pre_slots)

    def _sl(buf: fig.DeviceTensor, t: int, trailing: Tuple[int, ...]) -> fig.DeviceTensor:
        numel = t
        for d in trailing:
            numel *= d
        return buf.byte_slice(0, numel * 2, "bfloat16").view(t, *trailing)

    def emit_full_attn_sublayer(x_in, o_out, pos_d, slots_d, wrapper, t_len: int, *, use_record: bool) -> None:
        hn = _sl(hn_buf, t_len, (H,))
        q = _sl(q_buf, t_len, (Hq, D))
        gate = _sl(g_buf, t_len, (Hq, D))
        k = _sl(k_buf, t_len, (Hkv, D))
        v = _sl(v_buf, t_len, (Hkv, D))
        ao = _sl(ao_buf, t_len, (Hq, D))
        ag = _sl(ag_buf, t_len, (Hq * D,))

        fig.rms_norm(x_in, gamma_attn_d, hn, eps=cfg.rms_norm_eps)
        fig.gemm(hn, w_q_d, q.view(t_len, Hq * D), trans_b=True)
        fig.gemm(hn, w_gate_d, gate.view(t_len, Hq * D), trans_b=True)
        fig.gemm(hn, w_k_d, k.view(t_len, Hkv * D), trans_b=True)
        fig.gemm(hn, w_v_d, v.view(t_len, Hkv * D), trans_b=True)
        fig.rms_norm(q.view(t_len * Hq, D), q_norm_d, q.view(t_len * Hq, D), eps=cfg.rms_norm_eps, weight_offset=1.0)
        fig.rms_norm(k.view(t_len * Hkv, D), k_norm_d, k.view(t_len * Hkv, D), eps=cfg.rms_norm_eps, weight_offset=1.0)
        fig.rotary_pos(q, k, pos_d, cos_sin_d, is_neox=True)
        fig.append_paged_kv_cache_with_slots(k, v, slots_d, (k_cache, v_cache), kv_layout="HND")
        if use_record:
            wrapper.record(q, (k_cache, v_cache), out=ao)
        else:
            wrapper.run(q, (k_cache, v_cache), out=ao)
        fig.gated_mul_add(ao.view(t_len, Hq * D), gate.view(t_len, Hq * D), ag, sigmoid_gate=True)
        fig.gemm(ag, w_o_d, o_out, trans_b=True)

    try:
        # --- Plan Prefill ---
        w_pre.plan(
            [0, t_pre], [0, 8], pre_pages, [page_size],
            Hq, Hkv, D, page_size, causal=True, max_num_pages=max_pages,
        )

        # --- Mode 1: Eager (Prefill + 4 Decode steps) ---
        k_cache.fill_u32(0)
        v_cache.fill_u32(0)
        y_pre_d.fill_u32(0x7FC17FC1)
        o_pre = _sl(o_buf, t_pre, (H,))
        emit_full_attn_sublayer(x_pre_d, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=False)
        moe_dev.emit_ops(o_pre, x_pre_d, y_pre_d, t_pre)
        y_pre_eager_u16 = y_pre_d.to_numpy_u16()
        y_pre_eager_f32 = y_pre_d.to_numpy_f32()

        y_dec_eager_u16: List[np.ndarray] = []
        y_dec_eager_f32: List[np.ndarray] = []
        pos_dec_ds: List[fig.DeviceTensor] = []
        slots_dec_ds: List[fig.DeviceTensor] = []
        for step in range(n_dec):
            pos_val = t_pre + step
            last_len = step + 1
            dec_slots = fig.build_append_slots(
                [0], [pos_val], [0, 9], phys_pages, [last_len],
                page_size=page_size, num_kv_heads=Hkv, max_num_pages=max_pages, kv_layout="HND",
            )
            pos_d = ctx.from_int32([pos_val])
            sl_d = ctx.from_int32(dec_slots)
            pos_dec_ds.append(pos_d)
            slots_dec_ds.append(sl_d)
            w_dec.plan([0, 9], phys_pages, [last_len], Hq, Hkv, D, page_size, max_num_pages=max_pages)
            y_dec_ds[step].fill_u32(0x7FC17FC1)
            o1 = _sl(o_buf, 1, (H,))
            emit_full_attn_sublayer(x_dec_ds[step], o1, pos_d, sl_d, w_dec, 1, use_record=False)
            moe_dev.emit_ops(o1, x_dec_ds[step], y_dec_ds[step], 1)
            y_dec_eager_u16.append(y_dec_ds[step].to_numpy_u16())
            y_dec_eager_f32.append(y_dec_ds[step].to_numpy_f32())

        # --- Mode 2: Whole-Layer Single-Graph GaudiGraph (Prefill + final Decode step + page-ID reuse!) ---
        k_cache.fill_u32(0)
        v_cache.fill_u32(0)
        with ctx.graph() as g_pre:
            p_x = g_pre.param_addr(x_pre_d)
            p_y = g_pre.param_addr(y_pre_d)
            o_pre = _sl(o_buf, t_pre, (H,))
            emit_full_attn_sublayer(p_x, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=True)
            moe_dev.emit_ops(o_pre, p_x, p_y, t_pre)

        y_pre_d.fill_u32(0x7FC27FC2)
        s_pre = ctx.last_submit_seq
        g_pre.launch()
        assert ctx.last_submit_seq - s_pre == 1
        y_pre_graph_u16 = y_pre_d.to_numpy_u16()
        assert int(np.sum(y_pre_eager_u16 != y_pre_graph_u16)) == 0, "FullAttn+MoE prefill Eager vs Graph mismatch!"

        # Run decode steps 0..2 eager, then capture & launch step 3 (kv_len=132) as ONE WHOLE-LAYER GRAPH!
        for step in range(n_dec - 1):
            w_dec.plan([0, 9], phys_pages, [step + 1], Hq, Hkv, D, page_size, max_num_pages=max_pages)
            o1 = _sl(o_buf, 1, (H,))
            emit_full_attn_sublayer(x_dec_ds[step], o1, pos_dec_ds[step], slots_dec_ds[step], w_dec, 1, use_record=False)
            moe_dev.emit_ops(o1, x_dec_ds[step], y_dec_ds[step], 1)
        ctx.synchronize()

        w_dec.plan([0, 9], phys_pages, [n_dec], Hq, Hkv, D, page_size, max_num_pages=max_pages)
        with ctx.graph() as g_dec:
            p_xd = g_dec.param_addr(x_dec_ds[-1])
            p_yd = g_dec.param_addr(y_dec_ds[-1])
            o1 = _sl(o_buf, 1, (H,))
            emit_full_attn_sublayer(p_xd, o1, pos_dec_ds[-1], slots_dec_ds[-1], w_dec, 1, use_record=True)
            moe_dev.emit_ops(o1, p_xd, p_yd, 1)

        # Breakdown graphs for T=1 decode (FullAttn vs MoE+Shared)
        with ctx.graph() as g_dec_attn:
            o1 = _sl(o_buf, 1, (H,))
            emit_full_attn_sublayer(x_dec_ds[-1], o1, pos_dec_ds[-1], slots_dec_ds[-1], w_dec, 1, use_record=True)
        with ctx.graph() as g_dec_moe:
            o1 = _sl(o_buf, 1, (H,))
            moe_dev.emit_ops(o1, x_dec_ds[-1], y_dec_ds[-1], 1)

        try:
            y_dec_ds[-1].fill_u32(0x7FC27FC2)
            s_dec = ctx.last_submit_seq
            g_dec.launch()
            assert ctx.last_submit_seq - s_dec == 1
            y_dec_last_graph_u16 = y_dec_ds[-1].to_numpy_u16()
            assert int(np.sum(y_dec_eager_u16[-1] != y_dec_last_graph_u16)) == 0, (
                "FullAttn+MoE decode Eager vs Graph mismatch!"
            )

            # Metadata-only page-ID reuse check: same topology/kv_len, reversed page IDs ->
            # outer graph stays valid without recompiling and reads the updated page table!
            alt_pages = list(reversed(phys_pages))
            w_dec.plan([0, 9], alt_pages, [n_dec], Hq, Hkv, D, page_size, max_num_pages=max_pages)
            assert w_dec.last_plan_reused_graph is True
            g_dec.launch()
            y_alt_u16 = y_dec_ds[-1].to_numpy_u16()
            assert int(np.sum(y_alt_u16 != y_dec_eager_u16[-1])) > 0, (
                "Outer graph did not observe updated page table after metadata-only plan() reuse!"
            )
            # Restore original pages -> bit-exact match restored with zero graph recompilation!
            w_dec.plan([0, 9], phys_pages, [n_dec], Hq, Hkv, D, page_size, max_num_pages=max_pages)
            assert w_dec.last_plan_reused_graph is True
            g_dec.launch()
            assert int(np.sum(y_dec_ds[-1].to_numpy_u16() != y_dec_eager_u16[-1])) == 0

            # Pointwise + L2 FP64 parity gates
            pre_max, pre_l2 = _assert_pointwise_and_l2(
                y_pre_eager_f32, y_pre_ref, atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                label="Hybrid Layer 3 (FullAttn+512MoE) prefill(T=128) y",
            )
            dec_max, dec_l2 = 0.0, 0.0
            for step in range(n_dec):
                dm, dl = _assert_pointwise_and_l2(
                    y_dec_eager_f32[step], y_dec_refs[step], atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                    label=f"Hybrid Layer 3 (FullAttn+512MoE) decode[{step}] y",
                )
                dec_max, dec_l2 = max(dec_max, dm), max(dec_l2, dl)

            pre_sync_us, pre_amort_us = _bench_graph(ctx, g_pre, warmup=3, iters=10)
            dec_sync_us, dec_amort_us = _bench_graph(ctx, g_dec, warmup=5, iters=30)
            _, attn_dec_us = _bench_graph(ctx, g_dec_attn, warmup=5, iters=30)
            _, moe_dec_us = _bench_graph(ctx, g_dec_moe, warmup=5, iters=30)

            print(
                f"\n  [Complete Real Hybrid Layer 3: FullAttn(Hq={Hq},Hkv={Hkv},D={D},RoPE={cfg.rotary_dim}) + 512-Expert BF16 MoE]\n"
                f"    Eager vs Whole-Layer Graph      : 0 bit diffs (prefill T=128 & decode T=1); metadata-only page reuse OK\n"
                f"    Prefill(T=128) vs FP64          : max_abs={pre_max:.4e}, l2_rel={pre_l2:.4e}\n"
                f"    Decode(4 steps) vs FP64         : worst max_abs={dec_max:.4e}, l2_rel={dec_l2:.4e}\n"
                f"    Prefill(T=128) Graph latency    : sync={pre_sync_us:.1f} us, amort={pre_amort_us:.1f} us "
                f"(MME={g_pre.stats.num_mme_ops}, TPC={g_pre.stats.num_tpc_ops}, peak_SRAM={g_pre.stats.peak_capture_sram_bytes / (1024**2):.2f} MiB)\n"
                f"    Decode(T=1) Graph latency       : sync={dec_sync_us:.1f} us, amort={dec_amort_us:.1f} us "
                f"(breakdown: FullAttn={attn_dec_us:.1f} us, MoE+Shared={moe_dec_us:.1f} us)\n"
                f"    Tracked HBM peak                : {ctx.hbm_peak_bytes / (1024**3):.2f} GiB"
            )
        finally:
            g_pre.close()
            g_dec.close()
            g_dec_attn.close()
            g_dec_moe.close()
    finally:
        w_pre.end_forward()
        w_dec.end_forward()


# =============================================================================
# Test 3: Real-Checkpoint OCP MXFP4 MoE (E=384, H=5120, I=2304, SqrtSoftplus)
# =============================================================================

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def _pack_mxfp4_ckpt_to_gaudi_fcd(w_ckpt_u8: np.ndarray, s_ckpt_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """L4 offline layout converter for OCP MXFP4 checkpoint tensors:
      Input : w_ckpt_u8 [N, K/2] uint8 (low nibble -> 2*k, high nibble -> 2*k+1)
              s_ckpt_u8 [N, K/32] uint8 (OCP E8M0)
      Output: w_fcd_u8  [K, N/2] uint8 (low nibble -> 2*n, high nibble -> 2*n+1; Gaudi2 {N/2, K})
              s_fcd_u8  [K/32, N] uint8 (Gaudi2 {N, K/32})
    """
    N, half_K = w_ckpt_u8.shape
    K = half_K * 2
    assert N % 2 == 0 and s_ckpt_u8.shape == (N, K // 32)
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = w_ckpt_u8 & np.uint8(0x0F)
    nib[:, 1::2] = (w_ckpt_u8 >> np.uint8(4)) & np.uint8(0x0F)
    nib_t = nib.T  # [K, N]
    w_fcd = np.ascontiguousarray(nib_t[:, 0::2] | (nib_t[:, 1::2] << np.uint8(4)))
    s_fcd = np.ascontiguousarray(s_ckpt_u8.T)
    return w_fcd, s_fcd


def _dequant_mxfp4_ckpt_f64(w_ckpt_u8: np.ndarray, s_ckpt_u8: np.ndarray) -> np.ndarray:
    """Exact FP64 OCP MXFP4 dequantization directly from raw checkpoint [N, K/2] + [N, K/32]."""
    N, half_K = w_ckpt_u8.shape
    K = half_K * 2
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = w_ckpt_u8 & np.uint8(0x0F)
    nib[:, 1::2] = (w_ckpt_u8 >> np.uint8(4)) & np.uint8(0x0F)
    vals = _E2M1_LUT[nib].reshape(N, K // 32, 32)
    scales = np.where(
        s_ckpt_u8 == 255,
        np.nan,
        np.ldexp(1.0, s_ckpt_u8.astype(np.int32) - 127),
    )
    return (vals * scales[:, :, None]).reshape(N, K)


@pytest.mark.skipif(
    _get_dir_env(MXFP4_MODEL_DIR_ENV) is None,
    reason=f"Set {MXFP4_MODEL_DIR_ENV} to run real-checkpoint OCP MXFP4 MoE test",
)
def test_real_checkpoint_mxfp4_moe_block(gaudi_ctx: fig.GaudiContext):
    mdir = _get_dir_env(MXFP4_MODEL_DIR_ENV)
    assert mdir is not None

    cfg_raw = json.loads((mdir / "config.json").read_text())
    tc = cfg_raw.get("text_config", cfg_raw)
    H = int(tc["hidden_size"])
    I = int(tc["moe_intermediate_size"])
    E = int(tc["n_routed_experts"])
    top_k = int(tc["num_experts_per_tok"])
    routed_scale = float(tc["routed_scaling_factor"])
    clamp_limit = float(tc.get("swiglu_limit", 0.0))

    # Support EP shard (e.g. local_experts=64 for fast CI) or full 384 experts via env var
    local_experts = int(os.environ.get("GAUDI_REAL_MXFP4_LOCAL_EXPERTS", "64"))
    local_begin = 0
    assert 0 < local_experts <= E

    pref = "layers.1.ffn"
    keys = [f"{pref}.gate.weight", f"{pref}.gate.bias"]
    for e in range(local_begin, local_begin + local_experts):
        keys.extend([
            f"{pref}.experts.{e}.w1.weight", f"{pref}.experts.{e}.w1.scale",
            f"{pref}.experts.{e}.w3.weight", f"{pref}.experts.{e}.w3.scale",
            f"{pref}.experts.{e}.w2.weight", f"{pref}.experts.{e}.w2.scale",
        ])
    t_load0 = time.perf_counter()
    raw_map = _read_safetensors_raw(mdir, keys)

    w_router_bf16 = _as_bf16_bytes(raw_map, f"{pref}.gate.weight", (E, H))
    bias_shp, bias_dt, bias_raw = raw_map[f"{pref}.gate.bias"]
    assert bias_shp == (E,) and bias_dt == "F32"
    bias_f32 = np.frombuffer(bias_raw, dtype=np.float32).copy()

    w13_fcd = np.empty((local_experts, H, I), dtype=np.uint8)
    w13s_fcd = np.empty((local_experts, H // 32, 2 * I), dtype=np.uint8)
    w2_fcd = np.empty((local_experts, I, H // 2), dtype=np.uint8)
    w2s_fcd = np.empty((local_experts, I // 32, H), dtype=np.uint8)

    # Keep raw checkpoint arrays for on-demand FP64 reference
    ckpt_e: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for li, e in enumerate(range(local_begin, local_begin + local_experts)):
        w1_u8 = np.frombuffer(raw_map[f"{pref}.experts.{e}.w1.weight"][2], dtype=np.uint8).reshape(I, H // 2)
        w1_sc = np.frombuffer(raw_map[f"{pref}.experts.{e}.w1.scale"][2], dtype=np.uint8).reshape(I, H // 32)
        w3_u8 = np.frombuffer(raw_map[f"{pref}.experts.{e}.w3.weight"][2], dtype=np.uint8).reshape(I, H // 2)
        w3_sc = np.frombuffer(raw_map[f"{pref}.experts.{e}.w3.scale"][2], dtype=np.uint8).reshape(I, H // 32)
        w2_u8 = np.frombuffer(raw_map[f"{pref}.experts.{e}.w2.weight"][2], dtype=np.uint8).reshape(H, I // 2)
        w2_sc = np.frombuffer(raw_map[f"{pref}.experts.{e}.w2.scale"][2], dtype=np.uint8).reshape(H, I // 32)

        w13_cat = np.concatenate([w1_u8, w3_u8], axis=0)
        w13s_cat = np.concatenate([w1_sc, w3_sc], axis=0)
        w13_fcd[li], w13s_fcd[li] = _pack_mxfp4_ckpt_to_gaudi_fcd(w13_cat, w13s_cat)
        w2_fcd[li], w2s_fcd[li] = _pack_mxfp4_ckpt_to_gaudi_fcd(w2_u8, w2_sc)
        ckpt_e[e] = (w13_cat, w13s_cat, w2_u8, w2_sc)
    load_s = time.perf_counter() - t_load0

    # Pick realistic tokens; adjust bias slightly ONLY for the EP-shard test? NO — use real gate.weight +
    # real gate.bias verbatim and construct tokens that naturally route some experts into [0..local_experts-1]
    # (just sample from N(0, 0.5) and verify >= 1 local expert hit on T=1 and many hits on T=128!).
    w_router_f64 = _bf16_bytes_to_f64(w_router_bf16, (E, H))
    bias_f64 = bias_f32.astype(np.float64)

    def _ref_mxfp4_moe(x_bf16_f32: np.ndarray, res_bf16_f32: np.ndarray) -> Tuple[np.ndarray, int]:
        x64 = x_bf16_f32.astype(np.float64)
        T = x64.shape[0]
        logits = x64 @ w_router_f64.T
        scores = np.where(logits < -30.0, np.exp(0.5 * logits), np.sqrt(_softplus_f64(logits)))
        choice = scores + bias_f64[None, :]
        out = res_bf16_f32.astype(np.float64).copy()
        deq_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        local_hits = 0
        for t in range(T):
            order = np.argsort(-choice[t], kind="stable")[:top_k]
            tw = scores[t, order]
            tw = tw * (routed_scale / (np.sum(tw) + 1e-20))
            for idx, wt in zip(order, tw):
                e = int(idx)
                if local_begin <= e < local_begin + local_experts:
                    local_hits += 1
                    if e not in deq_cache:
                        c13, s13, c2, s2 = ckpt_e[e]
                        deq_cache[e] = (_dequant_mxfp4_ckpt_f64(c13, s13), _dequant_mxfp4_ckpt_f64(c2, s2))
                    dw13, dw2 = deq_cache[e]
                    gu = dw13 @ x64[t]
                    g = np.minimum(gu[:I], clamp_limit) if clamp_limit > 0.0 else gu[:I]
                    u = np.clip(gu[I:], -clamp_limit, clamp_limit) if clamp_limit > 0.0 else gu[I:]
                    act = _silu_f64(g) * u
                    out[t] += wt * (dw2 @ act)
        return out, local_hits

    rng = np.random.default_rng(1017)
    # Find a natural T=1 token that activates at least 2 local experts in [0..local_experts)
    x1_h = None
    for _ in range(64):
        cand = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32))
        logits1 = cand.astype(np.float64) @ w_router_f64.T
        sc1 = np.sqrt(_softplus_f64(logits1)) + bias_f64[None, :]
        top1 = np.argsort(-sc1[0], kind="stable")[:top_k]
        if int(np.sum((top1 >= local_begin) & (top1 < local_begin + local_experts))) >= 2:
            x1_h = cand
            break
    assert x1_h is not None, "Could not find natural token hitting >=2 local experts"
    res1_h = _quantize_bf16_f32(rng.normal(0.0, 0.2, size=(1, H)).astype(np.float32))

    t_pre = 128
    x128_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    res128_h = _quantize_bf16_f32(rng.normal(0.0, 0.2, size=(t_pre, H)).astype(np.float32))

    y1_ref, hits1 = _ref_mxfp4_moe(x1_h, res1_h)
    y128_ref, hits128 = _ref_mxfp4_moe(x128_h, res128_h)
    assert hits1 >= 2 and hits128 > 0

    ctx = gaudi_ctx
    wr_d = ctx.from_host_bytes(w_router_bf16, (E, H), "bfloat16")
    cb_d = ctx.from_host_bytes(bias_f32.tobytes(), (E,), "float32")
    w13_d = ctx.from_host_bytes(w13_fcd.tobytes(), (local_experts, H, I), "uint8")
    w13s_d = ctx.from_host_bytes(w13s_fcd.tobytes(), (local_experts, H // 32, 2 * I), "uint8")
    w2_d = ctx.from_host_bytes(w2_fcd.tobytes(), (local_experts, I, H // 2), "uint8")
    w2s_d = ctx.from_host_bytes(w2s_fcd.tobytes(), (local_experts, I // 32, H), "uint8")

    x1_d = ctx.from_float32(x1_h, dtype="bfloat16")
    res1_d = ctx.from_float32(res1_h, dtype="bfloat16")
    out1_d = ctx.empty((1, H), dtype="bfloat16")
    x128_d = ctx.from_float32(x128_h, dtype="bfloat16")
    res128_d = ctx.from_float32(res128_h, dtype="bfloat16")
    out128_d = ctx.empty((t_pre, H), dtype="bfloat16")

    p1 = fig.moe_plan(
        1, H, I, E, top_k, local_begin=local_begin, local_experts=local_experts,
        quant_mode="mxfp4", scoring_mode="sqrt_softplus", act_mode="silu",
        exec_mode="vpu_streaming", routed_scale=routed_scale, clamp_limit=clamp_limit,
        sram_capacity_bytes=ctx.sram_capacity,
    )
    p128 = fig.moe_plan(
        t_pre, H, I, E, top_k, local_begin=local_begin, local_experts=local_experts,
        quant_mode="mxfp4", scoring_mode="sqrt_softplus", act_mode="silu",
        exec_mode="hybrid_mme", routed_scale=routed_scale, clamp_limit=clamp_limit,
        sram_capacity_bytes=ctx.sram_capacity,
    )
    ws1 = None if p1.fits_in_sram else ctx.empty((p1.workspace_bytes,), dtype="uint8")
    ws128 = None if p128.fits_in_sram else ctx.empty((p128.workspace_bytes,), dtype="uint8")

    common_kw = dict(
        top_k=top_k, correction_bias=cb_d, w13_scale=w13s_d, w2_scale=w2s_d,
        local_begin=local_begin, local_experts=local_experts,
        quant_mode="mxfp4", scoring_mode="sqrt_softplus", act_mode="silu",
        routed_scale=routed_scale, clamp_limit=clamp_limit,
    )

    # --- T=1 VpuStreaming: Eager vs Graph vs FP64 ---
    out1_d.fill_u32(0x7FC17FC1)
    fig.moe_block(x1_d, wr_d, w13_d, w2_d, out1_d, residual=res1_d, hbm_workspace=ws1, exec_mode="vpu_streaming", **common_kw)
    y1_eager_u16 = out1_d.to_numpy_u16()
    y1_eager_f32 = out1_d.to_numpy_f32()

    with ctx.graph() as g1:
        fig.moe_block(x1_d, wr_d, w13_d, w2_d, out1_d, residual=res1_d, hbm_workspace=ws1, exec_mode="vpu_streaming", **common_kw)
    out1_d.fill_u32(0x7FC27FC2)
    g1.launch()
    assert int(np.sum(y1_eager_u16 != out1_d.to_numpy_u16())) == 0

    # --- T=128 HybridMme (Zero-BF16 W4A8_E4M3): Eager vs Graph vs FP64 ---
    out128_d.fill_u32(0x7FC17FC1)
    fig.moe_block(x128_d, wr_d, w13_d, w2_d, out128_d, residual=res128_d, hbm_workspace=ws128, exec_mode="hybrid_mme", **common_kw)
    y128_eager_u16 = out128_d.to_numpy_u16()
    y128_eager_f32 = out128_d.to_numpy_f32()

    with ctx.graph() as g128:
        fig.moe_block(x128_d, wr_d, w13_d, w2_d, out128_d, residual=res128_d, hbm_workspace=ws128, exec_mode="hybrid_mme", **common_kw)
    out128_d.fill_u32(0x7FC27FC2)
    g128.launch()
    assert int(np.sum(y128_eager_u16 != out128_d.to_numpy_u16())) == 0

    try:
        # FP8 activation quantization noise is ~1/16 ULP (~3-5% L2 rel across 2 sequential W4A8 GEMMs)
        m1, l1 = _assert_pointwise_and_l2(
            y1_eager_f32, y1_ref, atol=4.0e-2, rtol=8.0e-2, max_l2_rel=4.0e-2,
            label="Real OCP MXFP4 MoE T=1 VpuStreaming",
        )
        m128, l128 = _assert_pointwise_and_l2(
            y128_eager_f32, y128_ref, atol=6.0e-2, rtol=1.0e-1, max_l2_rel=5.0e-2,
            label="Real OCP MXFP4 MoE T=128 HybridMme",
        )
        t1_sync, t1_amort = _bench_graph(ctx, g1, warmup=5, iters=30)
        t128_sync, t128_amort = _bench_graph(ctx, g128, warmup=3, iters=15)

        weight_bytes = w13_d.nbytes + w13s_d.nbytes + w2_d.nbytes + w2s_d.nbytes
        bf16_equiv = local_experts * (2 * I * H + H * I) * 2
        print(
            f"\n  [Real-Checkpoint OCP MXFP4 MoE (H={H}, I={I}, E={E}, local={local_experts}, K={top_k}, SqrtSoftplus+Bias+Clamp={clamp_limit})]\n"
            f"    Loader + pack time              : {load_s:.2f} s\n"
            f"    MXFP4 weights + E8M0 scales     : {weight_bytes / (1024**2):.1f} MiB vs BF16 {bf16_equiv / (1024**2):.1f} MiB "
            f"(-{100.0 * (1.0 - weight_bytes / bf16_equiv):.1f}%)\n"
            f"    T=1   VpuStreaming (hits={hits1:3d}) : max_abs={m1:.4e}, l2_rel={l1:.4e}, "
            f"sync={t1_sync:.1f} us, amort={t1_amort:.1f} us, SRAM={p1.sram_workspace_bytes / (1024**2):.2f} MiB, HBM_ws={0 if p1.fits_in_sram else p1.workspace_bytes / (1024**2):.2f} MiB\n"
            f"    T=128 HybridMme    (hits={hits128:3d}) : max_abs={m128:.4e}, l2_rel={l128:.4e}, "
            f"sync={t128_sync:.1f} us, amort={t128_amort:.1f} us, SRAM={p128.sram_workspace_bytes / (1024**2):.2f} MiB, HBM_ws={0 if p128.fits_in_sram else p128.workspace_bytes / (1024**2):.2f} MiB"
        )
    finally:
        g1.close()
        g128.close()
