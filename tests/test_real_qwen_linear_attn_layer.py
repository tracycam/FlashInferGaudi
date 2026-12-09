# SPDX-License-Identifier: Apache-2.0
"""Stage 4c: First real-weight single-card model layer validation on Gaudi2 Mod 2.

Loads real Layer 0 linear-attention (GatedDeltaNet) weights from a safetensors checkpoint
specified via `GAUDI_REAL_LAYER_MODEL_DIR` (L4 model adapter strictly isolated in this file),
and validates:
  1. Prefill (WY 48 MiB SRAM + 2xMME) -> 8 consecutive single-token Decode steps (recurrent)
     sharing the exact same in-place `conv_state` and `ssm_state` pools.
  2. Point-by-point parity against an independent FP64 CPU reference on:
       - prefill output y [T, H]
       - every decode step output y[step] [1, H]
       - final conv_state [slot, 3, D_conv]
       - final ssm_state  [slot, H_v, V, K]
  3. Exact Eager (op-by-op) vs Whole-Layer Single-Graph `GaudiGraph` capture parity:
       - bit-level output & state comparison
       - host submission count (N submits vs 1 submit)
       - first-compile latency, steady-state prefill & decode latency, HBM peak, SRAM watermark.
"""

from __future__ import annotations

from dataclasses import dataclass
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
MODEL_DIR_ENV = "GAUDI_REAL_LAYER_MODEL_DIR"
LAYER_PREFIX_ENV = "GAUDI_REAL_LAYER_PREFIX"


def _get_model_dir() -> Optional[Path]:
    raw = os.environ.get(MODEL_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


pytestmark = [
    pytest.mark.skipif(
        not fig.has_device_support(),
        reason="libflashinfer_gaudi.so built without Gaudi2 device support",
    ),
    pytest.mark.skipif(
        _get_model_dir() is None,
        reason=f"Set {MODEL_DIR_ENV} to a safetensors checkpoint directory to run real-weight layer tests",
    ),
]


# =============================================================================
# L4 Model-Specific Safetensors Loader (kept strictly outside L0-L3!)
# =============================================================================


@dataclass(frozen=True)
class LinearAttnLayerConfig:
    hidden_size: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_dim: int
    rms_norm_eps: float

    @property
    def q_dim(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def k_dim(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def v_dim(self) -> int:
        return self.num_v_heads * self.head_v_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + self.k_dim + self.v_dim

    @property
    def conv_state_len(self) -> int:
        return self.conv_kernel_dim - 1


@dataclass(frozen=True)
class RealLinearAttnWeightsHost:
    cfg: LinearAttnLayerConfig
    # Exact BF16 raw bytes + FP32 unpacked arrays for FP64 reference
    in_proj_qkv_bf16: bytes       # [qkv_dim, H]
    in_proj_z_bf16: bytes         # [v_dim, H]
    in_proj_a_bf16: bytes         # [H_v, H]
    in_proj_b_bf16: bytes         # [H_v, H]
    conv1d_weight_fcd_bf16: bytes # [W, qkv_dim] (transposed from [qkv_dim, 1, W] in L4 adapter)
    a_log_bf16: bytes             # [H_v]
    dt_bias_bf16: bytes           # [H_v]
    norm_weight_bf16: bytes       # [V]
    out_proj_bf16: bytes          # [H, v_dim]

    in_proj_qkv_f32: np.ndarray
    in_proj_z_f32: np.ndarray
    in_proj_a_f32: np.ndarray
    in_proj_b_f32: np.ndarray
    conv1d_weight_fcd_f32: np.ndarray
    a_log_f32: np.ndarray
    dt_bias_f32: np.ndarray
    norm_weight_f32: np.ndarray
    out_proj_f32: np.ndarray


def _read_safetensors_bf16_keys(model_dir: Path, keys: List[str]) -> Dict[str, Tuple[Tuple[int, ...], bytes]]:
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

    loaded: Dict[str, Tuple[Tuple[int, ...], bytes]] = {}
    for shard_path, shard_keys in by_shard.items():
        with open(shard_path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
            data_start = 8 + header_len
            for k in shard_keys:
                meta = header[k]
                dtype = meta["dtype"]
                shape = tuple(int(d) for d in meta["shape"])
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                f.seek(data_start + off0)
                raw = f.read(off1 - off0)
                if dtype == "BF16":
                    loaded[k] = (shape, raw)
                elif dtype == "F32":
                    f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                    loaded[k] = (shape, float32_to_bf16_u16_bytes(f32))
                else:
                    raise ValueError(f"Unsupported checkpoint dtype {dtype} for key {k}")
    return loaded


def load_real_linear_attn_layer(model_dir: Path, layer_idx: int = 0) -> RealLinearAttnWeightsHost:
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    tc = cfg_raw.get("text_config", cfg_raw)
    cfg = LinearAttnLayerConfig(
        hidden_size=int(tc["hidden_size"]),
        num_k_heads=int(tc["linear_num_key_heads"]),
        num_v_heads=int(tc["linear_num_value_heads"]),
        head_k_dim=int(tc["linear_key_head_dim"]),
        head_v_dim=int(tc["linear_value_head_dim"]),
        conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
    )

    prefix_override = os.environ.get(LAYER_PREFIX_ENV, "").strip()
    if prefix_override:
        prefix = prefix_override
    else:
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            wm = json.loads(index_path.read_text())["weight_map"]
            cand_a = f"model.language_model.layers.{layer_idx}.linear_attn"
            cand_b = f"model.layers.{layer_idx}.linear_attn"
            prefix = cand_a if f"{cand_a}.in_proj_qkv.weight" in wm else cand_b
        else:
            prefix = f"model.layers.{layer_idx}.linear_attn"

    suffixes = [
        "in_proj_qkv.weight",
        "in_proj_z.weight",
        "in_proj_a.weight",
        "in_proj_b.weight",
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "norm.weight",
        "out_proj.weight",
    ]
    full_keys = [f"{prefix}.{s}" for s in suffixes]
    raw_map = _read_safetensors_bf16_keys(model_dir, full_keys)

    def _get(suf: str, expected_shape: Tuple[int, ...]) -> Tuple[bytes, np.ndarray]:
        shp, b = raw_map[f"{prefix}.{suf}"]
        assert shp == expected_shape, f"{suf}: shape {shp} != expected {expected_shape}"
        return b, bf16_u16_bytes_to_numpy_f32(b, shp)

    w_qkv_b, w_qkv_f = _get("in_proj_qkv.weight", (cfg.qkv_dim, cfg.hidden_size))
    w_z_b, w_z_f = _get("in_proj_z.weight", (cfg.v_dim, cfg.hidden_size))
    w_a_b, w_a_f = _get("in_proj_a.weight", (cfg.num_v_heads, cfg.hidden_size))
    w_b_b, w_b_f = _get("in_proj_b.weight", (cfg.num_v_heads, cfg.hidden_size))
    a_log_b, a_log_f = _get("A_log", (cfg.num_v_heads,))
    dt_bias_b, dt_bias_f = _get("dt_bias", (cfg.num_v_heads,))
    norm_w_b, norm_w_f = _get("norm.weight", (cfg.head_v_dim,))
    w_out_b, w_out_f = _get("out_proj.weight", (cfg.hidden_size, cfg.v_dim))

    # L4 adapter layout transform: PyTorch depthwise conv1d.weight [D_conv, 1, W] -> FCD-first [W, D_conv]
    conv_shp, conv_raw = raw_map[f"{prefix}.conv1d.weight"]
    assert conv_shp == (cfg.qkv_dim, 1, cfg.conv_kernel_dim)
    conv_u16 = np.frombuffer(conv_raw, dtype=np.uint16).reshape(cfg.qkv_dim, cfg.conv_kernel_dim)
    conv_fcd_u16 = np.ascontiguousarray(conv_u16.T)  # [W, qkv_dim]
    conv_fcd_b = conv_fcd_u16.tobytes()
    conv_fcd_f = bf16_u16_bytes_to_numpy_f32(conv_fcd_b, (cfg.conv_kernel_dim, cfg.qkv_dim))

    return RealLinearAttnWeightsHost(
        cfg=cfg,
        in_proj_qkv_bf16=w_qkv_b,
        in_proj_z_bf16=w_z_b,
        in_proj_a_bf16=w_a_b,
        in_proj_b_bf16=w_b_b,
        conv1d_weight_fcd_bf16=conv_fcd_b,
        a_log_bf16=a_log_b,
        dt_bias_bf16=dt_bias_b,
        norm_weight_bf16=norm_w_b,
        out_proj_bf16=w_out_b,
        in_proj_qkv_f32=w_qkv_f,
        in_proj_z_f32=w_z_f,
        in_proj_a_f32=w_a_f,
        in_proj_b_f32=w_b_f,
        conv1d_weight_fcd_f32=conv_fcd_f,
        a_log_f32=a_log_f,
        dt_bias_f32=dt_bias_f,
        norm_weight_f32=norm_w_f,
        out_proj_f32=w_out_f,
    )


# =============================================================================
# Independent FP64 Reference Implementation (Zero GaudiRT Code Shared)
# =============================================================================


def _quantize_bf16_f32(arr: np.ndarray) -> np.ndarray:
    return bf16_u16_bytes_to_numpy_f32(float32_to_bf16_u16_bytes(arr), arr.shape)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _softplus_f64(x: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    return np.where(x > threshold, x, np.log1p(np.exp(np.minimum(x, threshold))))


def linear_attn_forward_ref_f64(
    w: RealLinearAttnWeightsHost,
    x_bf16_f32: np.ndarray,
    conv_state: np.ndarray,
    ssm_state: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent FP64 reference for one GatedDeltaNet segment (T >= 1 tokens).

    Updates copies of `conv_state` [W-1, qkv_dim] and `ssm_state` [H_v, V, K] and returns
    (y_f64 [T, H], new_conv_state_f64, new_ssm_state_f64).
    """
    cfg = w.cfg
    t_len = x_bf16_f32.shape[0]
    x64 = x_bf16_f32.astype(np.float64)

    # 1. Input projections
    qkv = x64 @ w.in_proj_qkv_f32.astype(np.float64).T  # [T, qkv_dim]
    z = x64 @ w.in_proj_z_f32.astype(np.float64).T      # [T, v_dim]
    a_raw = x64 @ w.in_proj_a_f32.astype(np.float64).T  # [T, H_v]
    b_raw = x64 @ w.in_proj_b_f32.astype(np.float64).T  # [T, H_v]

    # 2. Causal Conv1d + SiLU + state shift
    w_len = cfg.conv_kernel_dim
    hist_len = w_len - 1
    assert conv_state.shape == (hist_len, cfg.qkv_dim)
    padded = np.concatenate([conv_state.astype(np.float64), qkv], axis=0)  # [hist_len + T, qkv_dim]
    w_conv64 = w.conv1d_weight_fcd_f32.astype(np.float64)  # [W, qkv_dim]
    conv_pre = np.zeros((t_len, cfg.qkv_dim), dtype=np.float64)
    for tap in range(w_len):
        conv_pre += padded[tap : tap + t_len, :] * w_conv64[tap : tap + 1, :]
    qkv_conv = _silu_f64(conv_pre)
    new_conv_state = padded[t_len : t_len + hist_len, :].copy()

    # 3. Split Q, K, V
    q = qkv_conv[:, : cfg.q_dim].reshape(t_len, cfg.num_k_heads, cfg.head_k_dim)
    k = qkv_conv[:, cfg.q_dim : cfg.q_dim + cfg.k_dim].reshape(t_len, cfg.num_k_heads, cfg.head_k_dim)
    v = qkv_conv[:, cfg.q_dim + cfg.k_dim :].reshape(t_len, cfg.num_v_heads, cfg.head_v_dim)

    # 4. Prepare Scalar GDN gates
    a_log64 = w.a_log_f32.astype(np.float64)
    dt_bias64 = w.dt_bias_f32.astype(np.float64)
    log_decay = -np.exp(a_log64[None, :]) * _softplus_f64(a_raw + dt_bias64[None, :])
    beta = 1.0 / (1.0 + np.exp(-b_raw))

    # 5. Token-by-token exact Scalar DeltaRule recurrence (with GQA = H_v // H_k)
    gqa = cfg.num_v_heads // cfg.num_k_heads
    q_scale = 1.0 / math.sqrt(float(cfg.head_k_dim))
    q_norm = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) * q_scale
    k_norm = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)

    state = ssm_state.astype(np.float64).copy()  # [H_v, V, K]
    attn_out = np.zeros((t_len, cfg.num_v_heads, cfg.head_v_dim), dtype=np.float64)
    for t in range(t_len):
        decay_t = np.exp(log_decay[t])  # [H_v]
        beta_t = beta[t]                # [H_v]
        q_t = np.repeat(q_norm[t], gqa, axis=0)  # [H_v, K]
        k_t = np.repeat(k_norm[t], gqa, axis=0)  # [H_v, K]
        v_t = v[t]                               # [H_v, V]
        state *= decay_t[:, None, None]
        v_pred = np.einsum("hvk,hk->hv", state, k_t)
        delta = (v_t - v_pred) * beta_t[:, None]
        state += delta[:, :, None] * k_t[:, None, :]
        attn_out[t] = np.einsum("hvk,hk->hv", state, q_t)

    # 6. Gated RMSNorm (norm_before_gate=True, SiLU gate, direct BF16 gamma)
    ao_2d = attn_out.reshape(t_len * cfg.num_v_heads, cfg.head_v_dim)
    z_2d = z.reshape(t_len * cfg.num_v_heads, cfg.head_v_dim)
    inv_rms = 1.0 / np.sqrt(np.mean(ao_2d * ao_2d, axis=-1, keepdims=True) + cfg.rms_norm_eps)
    norm_out = (ao_2d * inv_rms) * w.norm_weight_f32.astype(np.float64)[None, :] * _silu_f64(z_2d)

    # 7. Output projection
    y = norm_out.reshape(t_len, cfg.v_dim) @ w.out_proj_f32.astype(np.float64).T
    return y, new_conv_state, state


# =============================================================================
# L4 Real Layer Execution Engine over FlashInferGaudi (Eager & Single-Graph)
# =============================================================================


class RealLinearAttnDeviceLayer:
    """Executes one real-weight GatedDeltaNet layer in EITHER Eager OR Single-Graph GaudiGraph mode.

    Both modes share the exact same weight tensors, state pools, scratch buffers, and op emission
    sequence — proving zero divergence between op-by-op execution and whole-layer GraphExec replay.
    """

    def __init__(
        self,
        ctx: fig.GaudiContext,
        weights: RealLinearAttnWeightsHost,
        *,
        num_slots: int = 2,
        slot_id: int = 1,
        max_prefill_tokens: int = 512,
    ) -> None:
        self.ctx = ctx
        self.cfg = weights.cfg
        self.num_slots = num_slots
        self.slot_id = slot_id
        self.max_prefill_tokens = max_prefill_tokens

        # Upload real checkpoint weights once
        self.w_qkv = ctx.from_host_bytes(weights.in_proj_qkv_bf16, (self.cfg.qkv_dim, self.cfg.hidden_size), "bfloat16")
        self.w_z = ctx.from_host_bytes(weights.in_proj_z_bf16, (self.cfg.v_dim, self.cfg.hidden_size), "bfloat16")
        self.w_a = ctx.from_host_bytes(weights.in_proj_a_bf16, (self.cfg.num_v_heads, self.cfg.hidden_size), "bfloat16")
        self.w_b = ctx.from_host_bytes(weights.in_proj_b_bf16, (self.cfg.num_v_heads, self.cfg.hidden_size), "bfloat16")
        self.w_conv = ctx.from_host_bytes(weights.conv1d_weight_fcd_bf16, (self.cfg.conv_kernel_dim, self.cfg.qkv_dim), "bfloat16")
        self.a_log = ctx.from_host_bytes(weights.a_log_bf16, (self.cfg.num_v_heads,), "bfloat16")
        self.dt_bias = ctx.from_host_bytes(weights.dt_bias_bf16, (self.cfg.num_v_heads,), "bfloat16")
        self.norm_w = ctx.from_host_bytes(weights.norm_weight_bf16, (self.cfg.head_v_dim,), "bfloat16")
        self.w_out = ctx.from_host_bytes(weights.out_proj_bf16, (self.cfg.hidden_size, self.cfg.v_dim), "bfloat16")

        # Persistent in-place state pools shared seamlessly between prefill & decode
        self.conv_state = ctx.zeros((num_slots, self.cfg.conv_state_len, self.cfg.qkv_dim), dtype="bfloat16")
        self.ssm_state = ctx.zeros((num_slots, self.cfg.num_v_heads, self.cfg.head_v_dim, self.cfg.head_k_dim), dtype="float32")

        # Pre-allocated scratch buffers (sized for max_prefill_tokens; sliced for smaller T / T=1)
        t_max = max_prefill_tokens
        self._qkv = ctx.empty((t_max, self.cfg.qkv_dim), dtype="bfloat16")
        self._qkv_conv = ctx.empty((t_max, self.cfg.qkv_dim), dtype="bfloat16")
        self._z = ctx.empty((t_max, self.cfg.v_dim), dtype="bfloat16")
        self._a_raw = ctx.empty((t_max, self.cfg.num_v_heads), dtype="float32")
        self._b_raw = ctx.empty((t_max, self.cfg.num_v_heads), dtype="float32")
        self._log_decay = ctx.empty((t_max, self.cfg.num_v_heads), dtype="float32")
        self._beta = ctx.empty((t_max, self.cfg.num_v_heads), dtype="float32")
        self._q_buf = ctx.empty((t_max, self.cfg.num_k_heads, self.cfg.head_k_dim), dtype="bfloat16")
        self._k_buf = ctx.empty((t_max, self.cfg.num_k_heads, self.cfg.head_k_dim), dtype="bfloat16")
        self._v_buf = ctx.empty((t_max, self.cfg.num_v_heads, self.cfg.head_v_dim), dtype="bfloat16")
        self._attn_out = ctx.empty((t_max, self.cfg.num_v_heads, self.cfg.head_v_dim), dtype="bfloat16")
        self._norm_out = ctx.empty((t_max, self.cfg.v_dim), dtype="bfloat16")

        # Static index metadata buffers for single-sequence prefill / decode
        self._cache_idx = ctx.from_int32([slot_id])
        self._has_init_false = ctx.from_int32([0])
        self._has_init_true = ctx.from_int32([1])
        self._qsl_decode = ctx.from_int32([0, 1])

    def reset_states(self) -> None:
        self.conv_state.fill_u32(0)
        self.ssm_state.fill_u32(0)

    def _slice_rows(self, buf: fig.DeviceTensor, t: int, trailing: Tuple[int, ...]) -> fig.DeviceTensor:
        item = 2 if buf.dtype == "bfloat16" else 4
        row_elems = 1
        for d in trailing:
            row_elems *= d
        return buf.byte_slice(0, t * row_elems * item, buf.dtype).view(t, *trailing)

    def emit_prefill_ops(self, x_in, y_out, qsl_prefill: fig.DeviceTensor, t_len: int, *, has_init: bool = False) -> None:
        cfg = self.cfg
        qkv = self._slice_rows(self._qkv, t_len, (cfg.qkv_dim,))
        qkv_conv = self._slice_rows(self._qkv_conv, t_len, (cfg.qkv_dim,))
        z = self._slice_rows(self._z, t_len, (cfg.v_dim,))
        a_raw = self._slice_rows(self._a_raw, t_len, (cfg.num_v_heads,))
        b_raw = self._slice_rows(self._b_raw, t_len, (cfg.num_v_heads,))
        log_decay = self._slice_rows(self._log_decay, t_len, (cfg.num_v_heads,))
        beta = self._slice_rows(self._beta, t_len, (cfg.num_v_heads,))
        q_buf = self._slice_rows(self._q_buf, t_len, (cfg.num_k_heads, cfg.head_k_dim))
        k_buf = self._slice_rows(self._k_buf, t_len, (cfg.num_k_heads, cfg.head_k_dim))
        v_buf = self._slice_rows(self._v_buf, t_len, (cfg.num_v_heads, cfg.head_v_dim))
        attn_out = self._slice_rows(self._attn_out, t_len, (cfg.num_v_heads, cfg.head_v_dim))
        norm_out = self._slice_rows(self._norm_out, t_len, (cfg.v_dim,))
        his = self._has_init_true if has_init else self._has_init_false

        # 1. Input projections (MME)
        fig.gemm(x_in, self.w_qkv, qkv, trans_b=True)
        fig.gemm(x_in, self.w_a, a_raw, trans_b=True, dtype_out="float32")
        fig.gemm(x_in, self.w_b, b_raw, trans_b=True, dtype_out="float32")
        fig.gemm(x_in, self.w_z, z, trans_b=True)

        # 2. Causal Conv1d prefill (TPC) + Gate prep (TPC) — overlap with MME via Virtual SOBs
        fig.causal_conv1d_prefill(
            qkv, self.w_conv, self.conv_state, qkv_conv,
            qsl_prefill, self._cache_idx, his, apply_silu=True,
        )
        fig.delta_rule_prepare_gates(a_raw, b_raw, self.a_log, self.dt_bias, log_decay, beta)

        # 3. Split Q/K/V via 5xEDMA 2D strided copy (zero TPC cycles!)
        q_bytes = cfg.q_dim * 2
        k_bytes = cfg.k_dim * 2
        v_bytes = cfg.v_dim * 2
        row_stride = cfg.qkv_dim * 2
        total_bytes = t_len * row_stride
        fig.edma_copy_2d(q_buf, qkv_conv, row_bytes=q_bytes, rows=t_len, dst_stride=q_bytes, src_stride=row_stride)
        fig.edma_copy_2d(
            k_buf,
            qkv_conv.byte_slice(q_bytes, total_bytes - q_bytes, "uint8"),
            row_bytes=k_bytes, rows=t_len, dst_stride=k_bytes, src_stride=row_stride,
        )
        fig.edma_copy_2d(
            v_buf,
            qkv_conv.byte_slice(q_bytes + k_bytes, total_bytes - (q_bytes + k_bytes), "uint8"),
            row_bytes=v_bytes, rows=t_len, dst_stride=v_bytes, src_stride=row_stride,
        )

        # 4. 48 MiB SRAM + 2xMME Scalar WY Chunked Prefill (true in-place ssm_state)
        fig.delta_rule_prefill_wy(
            q_buf, k_buf, v_buf, log_decay, beta,
            qsl_prefill, self._cache_idx, his,
            self.ssm_state, attn_out, l2_norm_qk=True,
        )

        # 5. Gated RMSNorm (TPC) + Output projection (MME)
        fig.rms_norm_gated(
            attn_out.view(t_len * cfg.num_v_heads, cfg.head_v_dim),
            z.view(t_len * cfg.num_v_heads, cfg.head_v_dim),
            self.norm_w,
            norm_out.view(t_len * cfg.num_v_heads, cfg.head_v_dim),
            eps=cfg.rms_norm_eps,
            sigmoid_gate=False,
            norm_before_gate=True,
            gamma_f32=False,
        )
        fig.gemm(norm_out, self.w_out, y_out, trans_b=True)

    def emit_decode_ops(self, x_in, y_out) -> None:
        """Single-step decode (T=1): ZERO Q/K/V copy (in-place contiguous byte slices!)."""
        cfg = self.cfg
        qkv = self._slice_rows(self._qkv, 1, (cfg.qkv_dim,))
        qkv_conv = self._slice_rows(self._qkv_conv, 1, (cfg.qkv_dim,))
        z = self._slice_rows(self._z, 1, (cfg.v_dim,))
        a_raw = self._slice_rows(self._a_raw, 1, (cfg.num_v_heads,))
        b_raw = self._slice_rows(self._b_raw, 1, (cfg.num_v_heads,))
        log_decay = self._slice_rows(self._log_decay, 1, (cfg.num_v_heads,))
        beta = self._slice_rows(self._beta, 1, (cfg.num_v_heads,))
        attn_out = self._slice_rows(self._attn_out, 1, (cfg.num_v_heads, cfg.head_v_dim))
        norm_out = self._slice_rows(self._norm_out, 1, (cfg.v_dim,))

        # 1. Input projections (MME)
        fig.gemm(x_in, self.w_qkv, qkv, trans_b=True)
        fig.gemm(x_in, self.w_a, a_raw, trans_b=True, dtype_out="float32")
        fig.gemm(x_in, self.w_b, b_raw, trans_b=True, dtype_out="float32")
        fig.gemm(x_in, self.w_z, z, trans_b=True)

        # 2. True in-place Causal Conv1d update (TPC) + Gate prep (TPC)
        fig.causal_conv1d_update(
            qkv, self.w_conv, self.conv_state, qkv_conv,
            self._cache_idx, apply_silu=True,
        )
        fig.delta_rule_prepare_gates(a_raw, b_raw, self.a_log, self.dt_bias, log_decay, beta)

        # 3. T=1 ZERO-COPY Q/K/V sub-views directly over qkv_conv!
        q_bytes = cfg.q_dim * 2
        k_bytes = cfg.k_dim * 2
        v_bytes = cfg.v_dim * 2
        q_view = qkv_conv.byte_slice(0, q_bytes, "bfloat16").view(1, cfg.num_k_heads, cfg.head_k_dim)
        k_view = qkv_conv.byte_slice(q_bytes, k_bytes, "bfloat16").view(1, cfg.num_k_heads, cfg.head_k_dim)
        v_view = qkv_conv.byte_slice(q_bytes + k_bytes, v_bytes, "bfloat16").view(1, cfg.num_v_heads, cfg.head_v_dim)

        # 4. Token-by-token Scalar DeltaRule recurrence (true in-place ssm_state)
        fig.delta_rule_recurrent(
            q_view, k_view, v_view, log_decay, beta,
            self._qsl_decode, self._cache_idx, self._has_init_true,
            self.ssm_state, attn_out, decay_mode="scalar", l2_norm_qk=True,
        )

        # 5. Gated RMSNorm (TPC) + Output projection (MME)
        fig.rms_norm_gated(
            attn_out.view(cfg.num_v_heads, cfg.head_v_dim),
            z.view(cfg.num_v_heads, cfg.head_v_dim),
            self.norm_w,
            norm_out.view(cfg.num_v_heads, cfg.head_v_dim),
            eps=cfg.rms_norm_eps,
            sigmoid_gate=False,
            norm_before_gate=True,
            gamma_f32=False,
        )
        fig.gemm(norm_out, self.w_out, y_out, trans_b=True)

    def compile_prefill_graph(
        self, x_proto: fig.DeviceTensor, y_proto: fig.DeviceTensor, qsl_prefill: fig.DeviceTensor, t_len: int
    ) -> Tuple[fig.GaudiGraph, fig.PatchParam, fig.PatchParam]:
        with self.ctx.graph() as g:
            p_x = g.param_addr(x_proto)
            p_y = g.param_addr(y_proto)
            self.emit_prefill_ops(p_x, p_y, qsl_prefill, t_len, has_init=False)
        return g, p_x, p_y

    def compile_decode_graph(
        self, x_proto: fig.DeviceTensor, y_proto: fig.DeviceTensor
    ) -> Tuple[fig.GaudiGraph, fig.PatchParam, fig.PatchParam]:
        with self.ctx.graph() as g:
            p_x = g.param_addr(x_proto)
            p_y = g.param_addr(y_proto)
            self.emit_decode_ops(p_x, p_y)
        return g, p_x, p_y


# =============================================================================
# Quantitative Accuracy Helpers & Real-Weight Tests
# =============================================================================


def _err_metrics(got: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    assert got.shape == ref.shape
    assert np.all(np.isfinite(got)), "Non-finite values in device output!"
    diff = got.astype(np.float64) - ref.astype(np.float64)
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref.astype(np.float64)))
    l2_rel = float(np.linalg.norm(diff) / max(ref_norm, 1e-12))
    return max_abs, l2_rel


def _assert_pointwise_and_l2(
    got: np.ndarray,
    ref: np.ndarray,
    *,
    atol: float,
    rtol: float,
    max_l2_rel: float,
    label: str,
) -> Tuple[float, float]:
    """Point-by-point FP64 gate (`|got - ref| <= atol + rtol * |ref|`) + full-tensor relative L2 gate."""
    max_abs, l2_rel = _err_metrics(got, ref)
    got64 = got.astype(np.float64)
    ref64 = ref.astype(np.float64)
    abs_err = np.abs(got64 - ref64)
    tol = atol + rtol * np.abs(ref64)
    margin = abs_err - tol
    worst_flat = int(np.argmax(margin))
    worst_idx = np.unravel_index(worst_flat, ref64.shape)
    assert float(margin[worst_idx]) <= 0.0, (
        f"{label}: pointwise FP64 tolerance exceeded at idx={worst_idx}: "
        f"got={got64[worst_idx]:.6e}, ref={ref64[worst_idx]:.6e}, "
        f"abs_err={abs_err[worst_idx]:.6e} > limit={tol[worst_idx]:.6e} "
        f"(atol={atol}, rtol={rtol})"
    )
    assert l2_rel <= max_l2_rel, f"{label}: l2_rel={l2_rel:.4e} > max_l2_rel={max_l2_rel}"
    return max_abs, l2_rel


@pytest.fixture(scope="module")
def real_weights() -> RealLinearAttnWeightsHost:
    mdir = _get_model_dir()
    assert mdir is not None
    return load_real_linear_attn_layer(mdir, layer_idx=0)


@pytest.fixture(scope="module")
def gaudi_ctx():
    with fig.GaudiContext(module_id=MODULE_ID) as ctx:
        yield ctx


def test_real_layer_prefill_and_multistep_decode_eager_vs_graph_vs_fp64(
    gaudi_ctx: fig.GaudiContext, real_weights: RealLinearAttnWeightsHost
):
    """End-to-end Prefill (T=128) -> 8 consecutive Decode steps with real Layer 0 weights.

    Checks point-by-point:
      - Eager vs Whole-Layer Single-Graph `GaudiGraph`: 0 bit diffs across all outputs & states
      - Host submission count: 12->1 (prefill), 9->1 (decode)
      - Device vs Independent FP64 Reference: prefill y, every decode y[0..7], final conv_state, final ssm_state
    """
    cfg = real_weights.cfg
    rng = np.random.default_rng(777)
    t_prefill = 128
    n_decode = 8
    slot_id = 1

    # Realistic normalized hidden-state activations (~unit variance BF16)
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_prefill, cfg.hidden_size)).astype(np.float32))
    x_dec_h = [
        _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, cfg.hidden_size)).astype(np.float32))
        for _ in range(n_decode)
    ]

    # 1. Independent FP64 CPU reference: prefill -> 8 consecutive decode steps
    cs_ref = np.zeros((cfg.conv_state_len, cfg.qkv_dim), dtype=np.float64)
    ss_ref = np.zeros((cfg.num_v_heads, cfg.head_v_dim, cfg.head_k_dim), dtype=np.float64)
    y_pre_ref, cs_ref, ss_ref = linear_attn_forward_ref_f64(real_weights, x_pre_h, cs_ref, ss_ref)
    y_dec_refs: List[np.ndarray] = []
    for step in range(n_decode):
        y_s, cs_ref, ss_ref = linear_attn_forward_ref_f64(real_weights, x_dec_h[step], cs_ref, ss_ref)
        y_dec_refs.append(y_s)

    # 2. Build device layer & buffers
    layer = RealLinearAttnDeviceLayer(
        gaudi_ctx, real_weights, num_slots=2, slot_id=slot_id, max_prefill_tokens=t_prefill
    )
    qsl_pre = gaudi_ctx.from_int32([0, t_prefill])
    x_pre_d = gaudi_ctx.from_float32(x_pre_h, dtype="bfloat16")
    y_pre_d = gaudi_ctx.empty((t_prefill, cfg.hidden_size), dtype="bfloat16")
    x_dec_ds = [gaudi_ctx.from_float32(arr, dtype="bfloat16") for arr in x_dec_h]
    y_dec_ds = [gaudi_ctx.empty((1, cfg.hidden_size), dtype="bfloat16") for _ in range(n_decode)]

    # --- Mode 1: Op-by-Op Eager ---
    layer.reset_states()
    y_pre_d.fill_u32(0x7FC17FC1)
    sub0 = gaudi_ctx.last_submit_seq
    layer.emit_prefill_ops(x_pre_d, y_pre_d, qsl_pre, t_prefill, has_init=False)
    eager_prefill_submits = gaudi_ctx.last_submit_seq - sub0
    y_pre_eager_u16 = y_pre_d.to_numpy_u16()
    y_pre_eager_f32 = y_pre_d.to_numpy_f32()

    y_dec_eager_u16: List[np.ndarray] = []
    y_dec_eager_f32: List[np.ndarray] = []
    eager_decode_submits_per_step = 0
    for step in range(n_decode):
        y_dec_ds[step].fill_u32(0x7FC17FC1)
        s0 = gaudi_ctx.last_submit_seq
        layer.emit_decode_ops(x_dec_ds[step], y_dec_ds[step])
        eager_decode_submits_per_step = gaudi_ctx.last_submit_seq - s0
        # Immediate readback without manual synchronize()!
        y_dec_eager_u16.append(y_dec_ds[step].to_numpy_u16())
        y_dec_eager_f32.append(y_dec_ds[step].to_numpy_f32())

    cs_eager_u16 = layer.conv_state.to_numpy_u16()[slot_id]
    cs_eager_f32 = layer.conv_state.to_numpy_f32()[slot_id]
    ss_eager_f32 = layer.ssm_state.to_numpy_f32()[slot_id]

    assert eager_prefill_submits == 12
    assert eager_decode_submits_per_step == 9

    # --- Mode 2: Whole-Layer Single-Graph `GaudiGraph` Capture ---
    t_c0 = time.perf_counter()
    g_pre, p_x_pre, p_y_pre = layer.compile_prefill_graph(x_pre_d, y_pre_d, qsl_pre, t_prefill)
    compile_pre_ms = (time.perf_counter() - t_c0) * 1e3

    t_c1 = time.perf_counter()
    g_dec, p_x_dec, p_y_dec = layer.compile_decode_graph(x_dec_ds[0], y_dec_ds[0])
    compile_dec_ms = (time.perf_counter() - t_c1) * 1e3

    try:
        layer.reset_states()
        y_pre_d.fill_u32(0x7FC27FC2)
        g_pre.set_addr(p_x_pre, x_pre_d)
        g_pre.set_addr(p_y_pre, y_pre_d)
        sub1 = gaudi_ctx.last_submit_seq
        g_pre.launch()
        graph_prefill_submits = gaudi_ctx.last_submit_seq - sub1
        assert graph_prefill_submits == 1
        # Immediate readback after g_pre.launch() without manual synchronize()!
        y_pre_graph_u16 = y_pre_d.to_numpy_u16()

        y_dec_graph_u16: List[np.ndarray] = []
        for step in range(n_decode):
            y_dec_ds[step].fill_u32(0x7FC27FC2)
            g_dec.set_addr(p_x_dec, x_dec_ds[step])
            g_dec.set_addr(p_y_dec, y_dec_ds[step])
            s1 = gaudi_ctx.last_submit_seq
            g_dec.launch()
            assert gaudi_ctx.last_submit_seq - s1 == 1
            # Immediate readback after g_dec.launch() without manual synchronize()!
            y_dec_graph_u16.append(y_dec_ds[step].to_numpy_u16())

        cs_graph_u16 = layer.conv_state.to_numpy_u16()[slot_id]
        ss_graph_f32 = layer.ssm_state.to_numpy_f32()[slot_id]

        # 3. Verify Eager vs Single-Graph BIT-EXACT parity on outputs & final states!
        assert int(np.sum(y_pre_eager_u16 != y_pre_graph_u16)) == 0, "Prefill y: Eager vs Graph bit mismatch!"
        for step in range(n_decode):
            diffs = int(np.sum(y_dec_eager_u16[step] != y_dec_graph_u16[step]))
            assert diffs == 0, f"Decode step {step}: Eager vs Graph {diffs} bit diffs!"
        assert int(np.sum(cs_eager_u16 != cs_graph_u16)) == 0, "Final conv_state: Eager vs Graph bit mismatch!"
        assert int(np.sum(ss_eager_f32.view(np.uint32) != ss_graph_f32.view(np.uint32))) == 0, (
            "Final ssm_state: Eager vs Graph bit mismatch!"
        )

        # 4. Verify Device vs Independent FP64 Reference point-by-point (atol + rtol*|ref|) AND L2!
        pre_max, pre_l2 = _assert_pointwise_and_l2(
            y_pre_eager_f32, y_pre_ref, atol=2.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2,
            label="prefill(T=128) y",
        )
        cs_max, cs_l2 = _assert_pointwise_and_l2(
            cs_eager_f32, cs_ref, atol=2.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2,
            label="final conv_state",
        )
        ss_max, ss_l2 = _assert_pointwise_and_l2(
            ss_eager_f32, ss_ref, atol=1.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2,
            label="final ssm_state",
        )
        dec_max_all = 0.0
        dec_l2_all = 0.0
        for step in range(n_decode):
            dm, dl = _assert_pointwise_and_l2(
                y_dec_eager_f32[step], y_dec_refs[step], atol=2.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2,
                label=f"decode step {step} y",
            )
            dec_max_all = max(dec_max_all, dm)
            dec_l2_all = max(dec_l2_all, dl)

        print(
            f"\n  [Real Layer 0 Correctness (H={cfg.hidden_size}, Hk={cfg.num_k_heads}, Hv={cfg.num_v_heads}, D={cfg.head_k_dim})]\n"
            f"    Eager vs Single-Graph bit diffs : prefill_y=0, decode_y[0..7]=0, conv_state=0, ssm_state=0\n"
            f"    Host submits (Eager -> Graph)   : prefill {eager_prefill_submits} -> {graph_prefill_submits}, "
            f"decode {eager_decode_submits_per_step} -> 1 per step\n"
            f"    First-compile latency           : prefill(T=128)={compile_pre_ms:.2f}ms, decode(T=1)={compile_dec_ms:.2f}ms\n"
            f"    Prefill(T=128) y vs FP64        : max_abs={pre_max:.4e}, l2_rel={pre_l2:.4e}\n"
            f"    Decode(8 steps) y vs FP64       : worst max_abs={dec_max_all:.4e}, worst l2_rel={dec_l2_all:.4e}\n"
            f"    Final conv_state vs FP64        : max_abs={cs_max:.4e}, l2_rel={cs_l2:.4e}\n"
            f"    Final ssm_state  vs FP64        : max_abs={ss_max:.4e}, l2_rel={ss_l2:.4e}\n"
            f"    Prefill Graph stats             : MME={g_pre.stats.num_mme_ops}, TPC={g_pre.stats.num_tpc_ops}, "
            f"EDMA={g_pre.stats.num_edma_ops}, SOB={g_pre.stats.num_virtual_sob_waits}, "
            f"peak_SRAM={g_pre.stats.peak_capture_sram_bytes / (1024**2):.2f} MiB\n"
            f"    Decode  Graph stats             : MME={g_dec.stats.num_mme_ops}, TPC={g_dec.stats.num_tpc_ops}, "
            f"EDMA={g_dec.stats.num_edma_ops}, SOB={g_dec.stats.num_virtual_sob_waits}, "
            f"peak_SRAM={g_dec.stats.peak_capture_sram_bytes / (1024**2):.2f} MiB"
        )
        assert g_pre.stats.peak_capture_sram_bytes <= gaudi_ctx.sram_capacity
    finally:
        g_pre.close()
        g_dec.close()


def test_real_layer_prefill_512_and_steady_state_performance_receipt(
    gaudi_ctx: fig.GaudiContext, real_weights: RealLinearAttnWeightsHost
):
    """Real Layer 0 Prefill (T=512) FP64 verification + Eager vs Single-Graph latency & memory receipt."""
    cfg = real_weights.cfg
    rng = np.random.default_rng(2027)
    t_prefill = 512
    slot_id = 0

    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_prefill, cfg.hidden_size)).astype(np.float32))
    x_dec_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, cfg.hidden_size)).astype(np.float32))

    # FP64 reference for T=512 prefill + 1 decode step
    cs_ref = np.zeros((cfg.conv_state_len, cfg.qkv_dim), dtype=np.float64)
    ss_ref = np.zeros((cfg.num_v_heads, cfg.head_v_dim, cfg.head_k_dim), dtype=np.float64)
    y_pre_ref, cs_ref, ss_ref = linear_attn_forward_ref_f64(real_weights, x_pre_h, cs_ref, ss_ref)
    y_dec_ref, cs_ref, ss_ref = linear_attn_forward_ref_f64(real_weights, x_dec_h, cs_ref, ss_ref)

    layer = RealLinearAttnDeviceLayer(
        gaudi_ctx, real_weights, num_slots=1, slot_id=slot_id, max_prefill_tokens=t_prefill
    )
    qsl_pre = gaudi_ctx.from_int32([0, t_prefill])
    x_pre_d = gaudi_ctx.from_float32(x_pre_h, dtype="bfloat16")
    y_pre_d = gaudi_ctx.empty((t_prefill, cfg.hidden_size), dtype="bfloat16")
    x_dec_d = gaudi_ctx.from_float32(x_dec_h, dtype="bfloat16")
    y_dec_d = gaudi_ctx.empty((1, cfg.hidden_size), dtype="bfloat16")

    t_c0 = time.perf_counter()
    g_pre, _, _ = layer.compile_prefill_graph(x_pre_d, y_pre_d, qsl_pre, t_prefill)
    compile_pre_512_ms = (time.perf_counter() - t_c0) * 1e3

    t_c1 = time.perf_counter()
    g_dec, _, _ = layer.compile_decode_graph(x_dec_d, y_dec_d)
    compile_dec_1_ms = (time.perf_counter() - t_c1) * 1e3

    try:
        # 1. Verify T=512 prefill -> T=1 decode accuracy against FP64 reference
        layer.reset_states()
        y_pre_d.fill_u32(0x7FC17FC1)
        y_dec_d.fill_u32(0x7FC17FC1)
        g_pre.launch()
        g_dec.launch()
        y_pre_got = y_pre_d.to_numpy_f32()
        y_dec_got = y_dec_d.to_numpy_f32()
        cs_got = layer.conv_state.to_numpy_f32()[slot_id]
        ss_got = layer.ssm_state.to_numpy_f32()[slot_id]

        pre_max, pre_l2 = _assert_pointwise_and_l2(
            y_pre_got, y_pre_ref, atol=2.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2, label="prefill(T=512) y"
        )
        dec_max, dec_l2 = _assert_pointwise_and_l2(
            y_dec_got, y_dec_ref, atol=2.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2, label="post-512 decode y"
        )
        cs_max, cs_l2 = _assert_pointwise_and_l2(
            cs_got, cs_ref, atol=2.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2, label="post-512 conv_state"
        )
        ss_max, ss_l2 = _assert_pointwise_and_l2(
            ss_got, ss_ref, atol=1.0e-2, rtol=2.5e-2, max_l2_rel=1.5e-2, label="post-512 ssm_state"
        )

        # 2. Steady-state latency comparison: Eager vs Single-Graph (identical weights & buffers)
        # Warmup
        for _ in range(4):
            layer.emit_prefill_ops(x_pre_d, y_pre_d, qsl_pre, t_prefill, has_init=False)
            g_pre.launch()
            layer.emit_decode_ops(x_dec_d, y_dec_d)
            g_dec.launch()
        gaudi_ctx.synchronize()

        # Prefill T=512 (amortized over 16 runs)
        n_pre = 16
        t0 = time.perf_counter()
        for _ in range(n_pre):
            layer.emit_prefill_ops(x_pre_d, y_pre_d, qsl_pre, t_prefill, has_init=False)
        gaudi_ctx.synchronize()
        eager_pre_ms = (time.perf_counter() - t0) * 1e3 / n_pre

        t1 = time.perf_counter()
        for _ in range(n_pre):
            g_pre.launch()
        gaudi_ctx.synchronize()
        graph_pre_ms = (time.perf_counter() - t1) * 1e3 / n_pre

        # Decode T=1: measure BOTH single-step sync latency AND steady-state amortized latency
        n_dec_sync = 32
        t2 = time.perf_counter()
        for _ in range(n_dec_sync):
            layer.emit_decode_ops(x_dec_d, y_dec_d)
            gaudi_ctx.synchronize()
        eager_dec_sync_us = (time.perf_counter() - t2) * 1e6 / n_dec_sync

        t3 = time.perf_counter()
        for _ in range(n_dec_sync):
            g_dec.launch()
            gaudi_ctx.synchronize()
        graph_dec_sync_us = (time.perf_counter() - t3) * 1e6 / n_dec_sync

        # Measure pure non-blocking host submit overhead inside the 32-deep Stream ring
        n_host = 16
        t_h = time.perf_counter()
        for _ in range(n_host):
            g_dec.launch()
        graph_dec_host_us = (time.perf_counter() - t_h) * 1e6 / n_host
        gaudi_ctx.synchronize()

        n_dec_amort = 64
        t4 = time.perf_counter()
        for _ in range(n_dec_amort):
            layer.emit_decode_ops(x_dec_d, y_dec_d)
        gaudi_ctx.synchronize()
        eager_dec_amort_us = (time.perf_counter() - t4) * 1e6 / n_dec_amort

        t5 = time.perf_counter()
        for _ in range(n_dec_amort):
            g_dec.launch()
        gaudi_ctx.synchronize()
        graph_dec_amort_us = (time.perf_counter() - t5) * 1e6 / n_dec_amort
        assert np.all(np.isfinite(y_dec_d.to_numpy_f32()))

        hbm_alloc_mb = gaudi_ctx.hbm_allocated_bytes / (1024**2)
        hbm_peak_mb = gaudi_ctx.hbm_peak_bytes / (1024**2)
        sram_pre_mb = g_pre.stats.peak_capture_sram_bytes / (1024**2)

        print(
            f"\n  [Real Layer 0 Receipt (T=512 prefill + T=1 decode, Mod {MODULE_ID})]\n"
            f"    Accuracy vs FP64   : prefill(512) max={pre_max:.3e} l2={pre_l2:.3e} | "
            f"decode(1) max={dec_max:.3e} l2={dec_l2:.3e} | "
            f"conv_st l2={cs_l2:.3e} | ssm_st l2={ss_l2:.3e}\n"
            f"    First compile      : prefill(512)={compile_pre_512_ms:.2f}ms, decode(1)={compile_dec_1_ms:.2f}ms\n"
            f"    Prefill(T=512)     : Eager={eager_pre_ms:.3f}ms (12 submits) | "
            f"Graph={graph_pre_ms:.3f}ms (1 submit, {eager_pre_ms / graph_pre_ms:.2f}x)\n"
            f"    Decode(T=1) sync   : Eager={eager_dec_sync_us:.1f}us (9 submits) | "
            f"Graph={graph_dec_sync_us:.1f}us (1 submit, {eager_dec_sync_us / graph_dec_sync_us:.2f}x)\n"
            f"    Decode(T=1) amort  : Eager={eager_dec_amort_us:.1f}us | "
            f"Graph={graph_dec_amort_us:.1f}us (host_submit={graph_dec_host_us:.1f}us, "
            f"{eager_dec_amort_us / graph_dec_amort_us:.2f}x)\n"
            f"    Memory watermarks  : HBM_live={hbm_alloc_mb:.2f} MiB, HBM_peak={hbm_peak_mb:.2f} MiB, "
            f"SRAM_prefill_peak={sram_pre_mb:.2f} / {gaudi_ctx.sram_capacity / (1024**2):.1f} MiB\n"
            f"    Graph(T=512) ops   : MME={g_pre.stats.num_mme_ops}, TPC={g_pre.stats.num_tpc_ops}, "
            f"EDMA={g_pre.stats.num_edma_ops}, SOB={g_pre.stats.num_virtual_sob_waits}\n"
            f"    Graph(T=1)   ops   : MME={g_dec.stats.num_mme_ops}, TPC={g_dec.stats.num_tpc_ops}, "
            f"EDMA={g_dec.stats.num_edma_ops}, SOB={g_dec.stats.num_virtual_sob_waits}"
        )
    finally:
        g_pre.close()
        g_dec.close()
