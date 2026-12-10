# SPDX-License-Identifier: Apache-2.0
"""Stage 3 + Stage 4 Real-Checkpoint Single-Card vs 2-Card TP=2 Layer Verification.

Uses the exact same real hybrid Transformer checkpoint (`GAUDI_REAL_LAYER_MODEL_DIR`)
as `test_real_hybrid_layers.py` (Layer 3: Full GQA Attention + 512-Expert BF16 MoE +
SharedExpert) with fixed global model dimensions sharded across TP=2 (2 independent OS
processes via multiprocessing `spawn` + Pipe OOB, zero GIL interference):
  - Attention sublayer (TP=2): column-parallel Q/Gate/K/V (Hq=24->12, Hkv=2->1, 2x smaller KV),
    local QK-Norm/RoPE/PagedAttn/SigmoidGate, row-parallel o_proj -> 1x AllReduce -> FusedAddRMSNorm
  - MoE + SharedExpert sublayer (EP=2 + TP=2): 512->256 local routed experts/card +
    SharedExpert Ish=640->320/card -> 1x AllReduce (summing both MoE & SharedExpert partials!) -> ResidualAdd

Verifies against BOTH single-card silicon reference AND independent FP64 CPU reference:
  1. Rank 0 vs Rank 1: 0 bit diffs across Prefill (T=128) & 4 Decode steps (T=1).
  2. 2-card Eager vs 2-card Single-Graph (`GaudiGraph` with 2 AllReduces + PatchParam): 0 bit diffs.
  3. Immediate `.to_numpy_u16()` readback right after Eager `all_reduce` without manual sync.
  4. Pointwise `atol + rtol * |ref|` & `l2_rel` parity vs 1-card silicon and FP64.
  5. Honest 1-card vs 2-card accounting: per-card HBM memory, Prefill (T=128) & Decode (T=1)
     single-step sync and steady-state amortized latency breakdown (Attn, MoE+Shared, Full Layer).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

import flashinfer_gaudi as fig
from test_real_hybrid_layers import (
    Bf16MoeSharedDeviceBlock,
    Bf16MoeSharedWeightsHost,
    FullAttnWeightsHost,
    HYBRID_MODEL_DIR_ENV,
    _assert_pointwise_and_l2,
    _bench_graph,
    _build_cos_sin_cache,
    _full_attn_step_ref_f64,
    _get_dir_env,
    _load_bf16_moe_shared,
    _load_real_full_attn_layer,
    _moe_shared_forward_ref_f64,
    _quantize_bf16_f32,
)


def _tp_modules() -> Tuple[int, int]:
    raw = os.environ.get("FLASHINFER_GAUDI_TP_MODULES", "2,3")
    parts = [int(p.strip()) for p in raw.split(",") if p.strip()]
    if len(parts) < 2 or parts[0] == parts[1]:
        raise ValueError(f"FLASHINFER_GAUDI_TP_MODULES must specify 2 distinct modules, got {raw!r}")
    return parts[0], parts[1]


def _slice_bf16_rows(raw: bytes, total_rows: int, cols: int, r0: int, r1: int) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(total_rows, cols)
    return np.ascontiguousarray(arr[r0:r1, :]).tobytes()


def _slice_bf16_cols(raw: bytes, rows: int, total_cols: int, c0: int, c1: int) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(rows, total_cols)
    return np.ascontiguousarray(arr[:, c0:c1]).tobytes()


def _sl(buf: fig.DeviceTensor, t: int, trailing: Tuple[int, ...]) -> fig.DeviceTensor:
    numel = t
    for d in trailing:
        numel *= d
    return buf.byte_slice(0, numel * 2, "bfloat16").view(t, *trailing)


def _pipe_oob_allgather(conn: Any, rank: int, send_bytes: bytes) -> bytes:
    """2-rank in-order Pipe OOB allgather (used strictly in control plane: create & register_buffer)."""
    conn.send(send_bytes)
    peer_bytes = conn.recv()
    return (send_bytes + peer_bytes) if rank == 0 else (peer_bytes + send_bytes)


def _pipe_barrier(conn: Any, rank: int) -> None:
    _ = _pipe_oob_allgather(conn, rank, b"\x01")


def _bench_graph_sync_ranks(
    ctx: fig.GaudiContext,
    g: fig.GaudiGraph,
    conn: Any,
    rank: int,
    warmup: int = 5,
    iters: int = 20,
) -> Tuple[float, float]:
    for _ in range(warmup):
        g.launch()
    ctx.synchronize()
    _pipe_barrier(conn, rank)

    t0 = time.perf_counter()
    for _ in range(iters):
        g.launch()
        ctx.synchronize()
    sync_us = (time.perf_counter() - t0) * 1e6 / iters
    _pipe_barrier(conn, rank)

    t1 = time.perf_counter()
    for _ in range(iters):
        g.launch()
    ctx.synchronize()
    amort_us = (time.perf_counter() - t1) * 1e6 / iters
    _pipe_barrier(conn, rank)
    return sync_us, amort_us


def _run_single_card_layer3(
    mdir: Path,
    mod_id: int,
    x_pre_h: np.ndarray,
    x_dec_h: List[np.ndarray],
    phys_pages: List[int],
    page_size: int,
    max_pages: int,
    max_pos: int,
) -> Dict[str, Any]:
    """Run real Layer 3 (FullAttn + 512-Expert MoE + SharedExpert) on 1 card as exact baseline."""
    attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
    cfg = attn_w.cfg
    H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    t_pre = x_pre_h.shape[0]
    n_dec = len(x_dec_h)
    cos_sin_bf16, _ = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)

    with fig.GaudiContext(module_id=mod_id) as ctx:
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

        k_cache = ctx.zeros((max_pages, Hkv, page_size, D), dtype="bfloat16")
        v_cache = ctx.zeros((max_pages, Hkv, page_size, D), dtype="bfloat16")
        ws_pre = ctx.empty((1024 * 1024,), dtype="uint8")
        ws_dec = ctx.empty((1024 * 1024,), dtype="uint8")
        w_pre = fig.BatchPrefillWithPagedKVCacheWrapper(ws_pre, kv_layout="HND")
        w_dec = fig.BatchDecodeWithPagedKVCacheWrapper(ws_dec, kv_layout="HND")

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

        pre_pages = phys_pages[:8]
        pre_slots = fig.build_append_slots(
            [0] * t_pre, list(range(t_pre)), [0, 8], pre_pages, [page_size],
            page_size=page_size, num_kv_heads=Hkv, max_num_pages=max_pages, kv_layout="HND",
        )
        pos_pre_d = ctx.from_int32(list(range(t_pre)))
        slots_pre_d = ctx.from_int32(pre_slots)

        def emit_attn(x_in, o_out, pos_d, slots_d, wrapper, t_len: int, *, use_record: bool) -> None:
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
            w_pre.plan(
                [0, t_pre], [0, 8], pre_pages, [page_size],
                Hq, Hkv, D, page_size, causal=True, max_num_pages=max_pages,
            )
            with ctx.graph() as g_pre_full:
                o_pre = _sl(o_buf, t_pre, (H,))
                emit_attn(x_pre_d, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=True)
                moe_dev.emit_ops(o_pre, x_pre_d, y_pre_d, t_pre)
            with ctx.graph() as g_pre_attn:
                o_pre = _sl(o_buf, t_pre, (H,))
                emit_attn(x_pre_d, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=True)
            with ctx.graph() as g_pre_moe:
                o_pre = _sl(o_buf, t_pre, (H,))
                moe_dev.emit_ops(o_pre, x_pre_d, y_pre_d, t_pre)

            k_cache.fill_u32(0)
            v_cache.fill_u32(0)
            y_pre_d.fill_u32(0x7FC17FC1)
            g_pre_full.launch()
            y_pre_f32 = y_pre_d.to_numpy_f32()
            o_pre_f32 = _sl(o_buf, t_pre, (H,)).to_numpy_f32()

            # 4 consecutive decode steps (step 0..2 eager, step 3 captured in single graph)
            y_dec_f32: List[np.ndarray] = []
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
                emit_attn(x_dec_ds[step], o1, pos_d, sl_d, w_dec, 1, use_record=False)
                moe_dev.emit_ops(o1, x_dec_ds[step], y_dec_ds[step], 1)
                y_dec_f32.append(y_dec_ds[step].to_numpy_f32())

            # Capture decode graphs at step 3 (kv_len = 132)
            with ctx.graph() as g_dec_full:
                o1 = _sl(o_buf, 1, (H,))
                emit_attn(x_dec_ds[-1], o1, pos_dec_ds[-1], slots_dec_ds[-1], w_dec, 1, use_record=True)
                moe_dev.emit_ops(o1, x_dec_ds[-1], y_dec_ds[-1], 1)
            with ctx.graph() as g_dec_attn:
                o1 = _sl(o_buf, 1, (H,))
                emit_attn(x_dec_ds[-1], o1, pos_dec_ds[-1], slots_dec_ds[-1], w_dec, 1, use_record=True)
            with ctx.graph() as g_dec_moe:
                o1 = _sl(o_buf, 1, (H,))
                moe_dev.emit_ops(o1, x_dec_ds[-1], y_dec_ds[-1], 1)

            pre_full_sync, pre_full_amort = _bench_graph(ctx, g_pre_full, warmup=3, iters=10)
            pre_attn_sync, pre_attn_amort = _bench_graph(ctx, g_pre_attn, warmup=3, iters=10)
            pre_moe_sync, pre_moe_amort = _bench_graph(ctx, g_pre_moe, warmup=3, iters=10)
            dec_full_sync, dec_full_amort = _bench_graph(ctx, g_dec_full, warmup=5, iters=25)
            dec_attn_sync, dec_attn_amort = _bench_graph(ctx, g_dec_attn, warmup=5, iters=25)
            dec_moe_sync, dec_moe_amort = _bench_graph(ctx, g_dec_moe, warmup=5, iters=25)

            hbm_live = ctx.hbm_allocated_bytes
            hbm_peak = ctx.hbm_peak_bytes

            g_pre_full.close()
            g_pre_attn.close()
            g_pre_moe.close()
            g_dec_full.close()
            g_dec_attn.close()
            g_dec_moe.close()
        finally:
            w_pre.close()
            w_dec.close()

    return {
        "y_pre_f32": y_pre_f32,
        "o_pre_f32": o_pre_f32,
        "y_dec_f32": y_dec_f32,
        "hbm_live_mib": hbm_live / (1024.0 * 1024.0),
        "hbm_peak_mib": hbm_peak / (1024.0 * 1024.0),
        "perf": {
            "pre_full": (pre_full_sync, pre_full_amort),
            "pre_attn": (pre_attn_sync, pre_attn_amort),
            "pre_moe": (pre_moe_sync, pre_moe_amort),
            "dec_full": (dec_full_sync, dec_full_amort),
            "dec_attn": (dec_attn_sync, dec_attn_amort),
            "dec_moe": (dec_moe_sync, dec_moe_amort),
        },
    }


def _tp2_worker_process(
    rank: int,
    mod_id: int,
    mdir_str: str,
    x_pre_h: np.ndarray,
    x_dec_h: List[np.ndarray],
    phys_pages: List[int],
    page_size: int,
    max_pages: int,
    max_pos: int,
    oob_conn: Any,
    result_queue: Any,
) -> None:
    """Independent OS process per Gaudi2 card running real Layer 3 TP=2 + EP=2."""
    try:
        mdir = Path(mdir_str)
        attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
        moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
        cfg = attn_w.cfg
        mcfg = moe_w.cfg

        H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        I, Ish, E = mcfg.moe_inter_size, mcfg.shared_inter_size, mcfg.num_experts
        assert Hq % 2 == 0 and Hkv % 2 == 0 and E % 2 == 0 and Ish % 2 == 0
        Hq_loc = Hq // 2
        Hkv_loc = Hkv // 2
        E_loc = E // 2
        Ish_loc = Ish // 2
        t_pre = x_pre_h.shape[0]
        n_dec = len(x_dec_h)
        cos_sin_bf16, _ = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)

        # Shard real checkpoint weights cleanly for this rank (50% weights + 50% KV cache!)
        q0, q1 = rank * Hq_loc * D, (rank + 1) * Hq_loc * D
        kv0, kv1 = rank * Hkv_loc * D, (rank + 1) * Hkv_loc * D
        w_q_r = _slice_bf16_rows(attn_w.w_q_bf16, Hq * D, H, q0, q1)
        w_gate_r = _slice_bf16_rows(attn_w.w_gate_bf16, Hq * D, H, q0, q1)
        w_k_r = _slice_bf16_rows(attn_w.w_k_bf16, Hkv * D, H, kv0, kv1)
        w_v_r = _slice_bf16_rows(attn_w.w_v_bf16, Hkv * D, H, kv0, kv1)
        w_o_r = _slice_bf16_cols(attn_w.w_o_bf16, H, Hq * D, q0, q1)

        e0, e1 = rank * E_loc, (rank + 1) * E_loc
        w13_r = np.ascontiguousarray(moe_w.w13_fcd_u16[e0:e1]).tobytes()
        w2_r = np.ascontiguousarray(moe_w.w2_fcd_u16[e0:e1]).tobytes()

        sh_g_full = moe_w.w_sh_gu_bf16[: Ish * H * 2]
        sh_u_full = moe_w.w_sh_gu_bf16[Ish * H * 2 :]
        s0, s1 = rank * Ish_loc, (rank + 1) * Ish_loc
        w_sh_gu_r = _slice_bf16_rows(sh_g_full, Ish, H, s0, s1) + _slice_bf16_rows(sh_u_full, Ish, H, s0, s1)
        w_sh_down_r = _slice_bf16_cols(moe_w.w_sh_down_bf16, H, Ish, s0, s1)

        with fig.GaudiContext(module_id=mod_id) as ctx:
            comm = fig.GaudiComm(
                ctx,
                rank=rank,
                world_size=2,
                oob_allgather=lambda b: _pipe_oob_allgather(oob_conn, rank, b),
            )
            try:
                # Upload ONLY this rank's sharded weights
                gamma_attn_d = ctx.from_host_bytes(attn_w.gamma_attn_bf16, (H,), "bfloat16")
                w_q_d = ctx.from_host_bytes(w_q_r, (Hq_loc * D, H), "bfloat16")
                w_gate_d = ctx.from_host_bytes(w_gate_r, (Hq_loc * D, H), "bfloat16")
                w_k_d = ctx.from_host_bytes(w_k_r, (Hkv_loc * D, H), "bfloat16")
                w_v_d = ctx.from_host_bytes(w_v_r, (Hkv_loc * D, H), "bfloat16")
                w_o_d = ctx.from_host_bytes(w_o_r, (H, Hq_loc * D), "bfloat16")
                q_norm_d = ctx.from_host_bytes(attn_w.q_norm_bf16, (D,), "bfloat16")
                k_norm_d = ctx.from_host_bytes(attn_w.k_norm_bf16, (D,), "bfloat16")
                cos_sin_d = ctx.from_host_bytes(cos_sin_bf16, (max_pos, cfg.rotary_dim), "bfloat16")

                gamma_mlp_d = ctx.from_host_bytes(moe_w.gamma_mlp_bf16, (H,), "bfloat16")
                w_router_d = ctx.from_host_bytes(moe_w.w_router_bf16, (E, H), "bfloat16")
                w13_d = ctx.from_host_bytes(w13_r, (E_loc, H, 2 * I), "bfloat16")
                w2_d = ctx.from_host_bytes(w2_r, (E_loc, I, H), "bfloat16")
                w_sh_gu_d = ctx.from_host_bytes(w_sh_gu_r, (2 * Ish_loc, H), "bfloat16")
                w_sh_down_d = ctx.from_host_bytes(w_sh_down_r, (H, Ish_loc), "bfloat16")
                w_sh_gate_d = ctx.from_host_bytes(moe_w.w_sh_gate_bf16, (1, H), "bfloat16")

                # Local sharded KV cache (Hkv_loc = 1 -> strictly 50% KV HBM!)
                k_cache = ctx.zeros((max_pages, Hkv_loc, page_size, D), dtype="bfloat16")
                v_cache = ctx.zeros((max_pages, Hkv_loc, page_size, D), dtype="bfloat16")
                ws_pre = ctx.empty((1024 * 1024,), dtype="uint8")
                ws_dec = ctx.empty((1024 * 1024,), dtype="uint8")
                w_pre = fig.BatchPrefillWithPagedKVCacheWrapper(ws_pre, kv_layout="HND")
                w_dec = fig.BatchDecodeWithPagedKVCacheWrapper(ws_dec, kv_layout="HND")

                # Scratch buffers + collectively registered AllReduce buffers (zero hidden staging!)
                hn_buf = ctx.empty((t_pre, H), dtype="bfloat16")
                q_buf = ctx.empty((t_pre, Hq_loc, D), dtype="bfloat16")
                g_buf = ctx.empty((t_pre, Hq_loc, D), dtype="bfloat16")
                k_buf = ctx.empty((t_pre, Hkv_loc, D), dtype="bfloat16")
                v_buf = ctx.empty((t_pre, Hkv_loc, D), dtype="bfloat16")
                ao_buf = ctx.empty((t_pre, Hq_loc, D), dtype="bfloat16")
                ag_buf = ctx.empty((t_pre, Hq_loc * D), dtype="bfloat16")
                o_buf = ctx.empty((t_pre, H), dtype="bfloat16")
                h_mid_buf = ctx.empty((t_pre, H), dtype="bfloat16")
                ffn_in_buf = ctx.empty((t_pre, H), dtype="bfloat16")
                moe_part_buf = ctx.empty((t_pre, H), dtype="bfloat16")
                sh_gu_buf = ctx.empty((t_pre, 2 * Ish_loc), dtype="bfloat16")
                sh_act_buf = ctx.empty((t_pre, Ish_loc), dtype="bfloat16")
                sh_down_buf = ctx.empty((t_pre, H), dtype="bfloat16")
                sh_gate_buf = ctx.empty((t_pre, 1), dtype="float32")
                ffn_part_buf = ctx.empty((t_pre, H), dtype="bfloat16")

                comm.register_buffer(o_buf)
                comm.register_buffer(ffn_part_buf)

                p_max = fig.moe_plan(
                    t_pre, H, I, E, mcfg.top_k,
                    local_begin=e0, local_experts=E_loc,
                    quant_mode="bf16", scoring_mode="softmax", act_mode="silu",
                )
                moe_hbm_ws = ctx.empty((p_max.workspace_bytes,), dtype="uint8") if not p_max.fits_in_sram else None

                x_pre_d = ctx.from_float32(x_pre_h, dtype="bfloat16")
                y_pre_d = ctx.empty((t_pre, H), dtype="bfloat16")
                x_dec_ds = [ctx.from_float32(arr, dtype="bfloat16") for arr in x_dec_h]
                y_dec_ds = [ctx.empty((1, H), dtype="bfloat16") for _ in range(n_dec)]

                pre_pages = phys_pages[:8]
                pre_slots = fig.build_append_slots(
                    [0] * t_pre, list(range(t_pre)), [0, 8], pre_pages, [page_size],
                    page_size=page_size, num_kv_heads=Hkv_loc, max_num_pages=max_pages, kv_layout="HND",
                )
                pos_pre_d = ctx.from_int32(list(range(t_pre)))
                slots_pre_d = ctx.from_int32(pre_slots)

                def emit_attn_tp2(x_in, o_out, pos_d, slots_d, wrapper, t_len: int, *, use_record: bool) -> None:
                    hn = _sl(hn_buf, t_len, (H,))
                    q = _sl(q_buf, t_len, (Hq_loc, D))
                    gate = _sl(g_buf, t_len, (Hq_loc, D))
                    k = _sl(k_buf, t_len, (Hkv_loc, D))
                    v = _sl(v_buf, t_len, (Hkv_loc, D))
                    ao = _sl(ao_buf, t_len, (Hq_loc, D))
                    ag = _sl(ag_buf, t_len, (Hq_loc * D,))

                    fig.rms_norm(x_in, gamma_attn_d, hn, eps=cfg.rms_norm_eps)
                    fig.gemm(hn, w_q_d, q.view(t_len, Hq_loc * D), trans_b=True)
                    fig.gemm(hn, w_gate_d, gate.view(t_len, Hq_loc * D), trans_b=True)
                    fig.gemm(hn, w_k_d, k.view(t_len, Hkv_loc * D), trans_b=True)
                    fig.gemm(hn, w_v_d, v.view(t_len, Hkv_loc * D), trans_b=True)
                    fig.rms_norm(q.view(t_len * Hq_loc, D), q_norm_d, q.view(t_len * Hq_loc, D), eps=cfg.rms_norm_eps, weight_offset=1.0)
                    fig.rms_norm(k.view(t_len * Hkv_loc, D), k_norm_d, k.view(t_len * Hkv_loc, D), eps=cfg.rms_norm_eps, weight_offset=1.0)
                    fig.rotary_pos(q, k, pos_d, cos_sin_d, is_neox=True)
                    fig.append_paged_kv_cache_with_slots(k, v, slots_d, (k_cache, v_cache), kv_layout="HND")
                    if use_record:
                        wrapper.record(q, (k_cache, v_cache), out=ao)
                    else:
                        wrapper.run(q, (k_cache, v_cache), out=ao)
                    fig.gated_mul_add(ao.view(t_len, Hq_loc * D), gate.view(t_len, Hq_loc * D), ag, sigmoid_gate=True)
                    fig.gemm(ag, w_o_d, o_out, trans_b=True)
                    # Collective #1: row-parallel o_proj AllReduce (BF16 Sum, in-place)
                    comm.all_reduce(o_out)

                def emit_moe_shared_ep_tp2(o_in, res_in, y_out, t_len: int) -> None:
                    h_mid = _sl(h_mid_buf, t_len, (H,))
                    ffn_in = _sl(ffn_in_buf, t_len, (H,))
                    moe_p = _sl(moe_part_buf, t_len, (H,))
                    sh_gu = _sl(sh_gu_buf, t_len, (2 * Ish_loc,))
                    sh_act = _sl(sh_act_buf, t_len, (Ish_loc,))
                    sh_dn = _sl(sh_down_buf, t_len, (H,))
                    sh_gt = sh_gate_buf.byte_slice(0, t_len * 4, "float32").view(t_len, 1)
                    ffn_p = _sl(ffn_part_buf, t_len, (H,))

                    fig.fused_add_rms_norm(o_in, res_in, gamma_mlp_d, h_mid, ffn_in, eps=mcfg.rms_norm_eps)
                    fig.moe_block(
                        ffn_in, w_router_d, w13_d, w2_d, moe_p,
                        top_k=mcfg.top_k, local_begin=e0, local_experts=E_loc,
                        residual=None, hbm_workspace=moe_hbm_ws,
                        quant_mode="bf16", scoring_mode="softmax", act_mode="silu",
                    )
                    fig.gemm(ffn_in, w_sh_gu_d, sh_gu, trans_b=True)
                    fig.swiglu(sh_gu, sh_act)
                    fig.gemm(sh_act, w_sh_down_d, sh_dn, trans_b=True)
                    fig.gemm(ffn_in, w_sh_gate_d, sh_gt, trans_b=True)
                    fig.gated_mul_add(sh_dn, sh_gt, ffn_p, residual=moe_p, sigmoid_gate=True)
                    # Collective #2: combined EP=2 MoE + TP=2 SharedExpert AllReduce (BF16 Sum)
                    comm.all_reduce(ffn_p)
                    fig.residual_add(h_mid, ffn_p, y_out)

                try:
                    w_pre.plan(
                        [0, t_pre], [0, 8], pre_pages, [page_size],
                        Hq_loc, Hkv_loc, D, page_size, causal=True, max_num_pages=max_pages,
                    )

                    # --- Mode 1: 2-Card Eager (Prefill + immediate readback after trailing AR + 4 Decode steps) ---
                    k_cache.fill_u32(0)
                    v_cache.fill_u32(0)
                    y_pre_d.fill_u32(0x7FC17FC1)
                    o_pre = _sl(o_buf, t_pre, (H,))
                    _pipe_barrier(oob_conn, rank)
                    emit_attn_tp2(x_pre_d, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=False)
                    # Immediate D2H readback right after Eager trailing AllReduce (zero manual sync!)
                    o_pre_eager_u16 = o_pre.to_numpy_u16()
                    o_pre_eager_f32 = o_pre.to_numpy_f32()

                    emit_moe_shared_ep_tp2(o_pre, x_pre_d, y_pre_d, t_pre)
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
                            page_size=page_size, num_kv_heads=Hkv_loc, max_num_pages=max_pages, kv_layout="HND",
                        )
                        pos_d = ctx.from_int32([pos_val])
                        sl_d = ctx.from_int32(dec_slots)
                        pos_dec_ds.append(pos_d)
                        slots_dec_ds.append(sl_d)
                        w_dec.plan([0, 9], phys_pages, [last_len], Hq_loc, Hkv_loc, D, page_size, max_num_pages=max_pages)
                        y_dec_ds[step].fill_u32(0x7FC17FC1)
                        o1 = _sl(o_buf, 1, (H,))
                        _pipe_barrier(oob_conn, rank)
                        emit_attn_tp2(x_dec_ds[step], o1, pos_d, sl_d, w_dec, 1, use_record=False)
                        emit_moe_shared_ep_tp2(o1, x_dec_ds[step], y_dec_ds[step], 1)
                        y_dec_eager_u16.append(y_dec_ds[step].to_numpy_u16())
                        y_dec_eager_f32.append(y_dec_ds[step].to_numpy_f32())

                    # --- Mode 2: 2-Card Whole-Layer Single-Graph `GaudiGraph` (2 AllReduces + PatchParam!) ---
                    with ctx.graph() as g_pre_full:
                        p_x = g_pre_full.param_addr(x_pre_d)
                        p_y = g_pre_full.param_addr(y_pre_d)
                        o_pre = _sl(o_buf, t_pre, (H,))
                        emit_attn_tp2(p_x, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=True)
                        emit_moe_shared_ep_tp2(o_pre, p_x, p_y, t_pre)
                    with ctx.graph() as g_pre_attn:
                        o_pre = _sl(o_buf, t_pre, (H,))
                        emit_attn_tp2(x_pre_d, o_pre, pos_pre_d, slots_pre_d, w_pre, t_pre, use_record=True)
                    with ctx.graph() as g_pre_moe:
                        o_pre = _sl(o_buf, t_pre, (H,))
                        emit_moe_shared_ep_tp2(o_pre, x_pre_d, y_pre_d, t_pre)

                    k_cache.fill_u32(0)
                    v_cache.fill_u32(0)
                    y_pre_d.fill_u32(0x7FC27FC2)
                    _pipe_barrier(oob_conn, rank)
                    g_pre_full.launch()
                    y_pre_graph_u16 = y_pre_d.to_numpy_u16()

                    # Populate decode steps 0..2, then capture & run step 3 (kv_len=132) as ONE Graph!
                    for step in range(n_dec - 1):
                        w_dec.plan([0, 9], phys_pages, [step + 1], Hq_loc, Hkv_loc, D, page_size, max_num_pages=max_pages)
                        o1 = _sl(o_buf, 1, (H,))
                        _pipe_barrier(oob_conn, rank)
                        emit_attn_tp2(x_dec_ds[step], o1, pos_dec_ds[step], slots_dec_ds[step], w_dec, 1, use_record=False)
                        emit_moe_shared_ep_tp2(o1, x_dec_ds[step], y_dec_ds[step], 1)
                    ctx.synchronize()

                    w_dec.plan([0, 9], phys_pages, [n_dec], Hq_loc, Hkv_loc, D, page_size, max_num_pages=max_pages)
                    with ctx.graph() as g_dec_full:
                        p_xd = g_dec_full.param_addr(x_dec_ds[-1])
                        p_yd = g_dec_full.param_addr(y_dec_ds[-1])
                        o1 = _sl(o_buf, 1, (H,))
                        emit_attn_tp2(p_xd, o1, pos_dec_ds[-1], slots_dec_ds[-1], w_dec, 1, use_record=True)
                        emit_moe_shared_ep_tp2(o1, p_xd, p_yd, 1)
                    with ctx.graph() as g_dec_attn:
                        o1 = _sl(o_buf, 1, (H,))
                        emit_attn_tp2(x_dec_ds[-1], o1, pos_dec_ds[-1], slots_dec_ds[-1], w_dec, 1, use_record=True)
                    with ctx.graph() as g_dec_moe:
                        o1 = _sl(o_buf, 1, (H,))
                        emit_moe_shared_ep_tp2(o1, x_dec_ds[-1], y_dec_ds[-1], 1)

                    y_dec_ds[-1].fill_u32(0x7FC27FC2)
                    _pipe_barrier(oob_conn, rank)
                    g_dec_full.launch()
                    y_dec_last_graph_u16 = y_dec_ds[-1].to_numpy_u16()

                    # Synchronized 2-card benchmarks (Prefill T=128 & Decode T=1)
                    pre_full_sync, pre_full_amort = _bench_graph_sync_ranks(ctx, g_pre_full, oob_conn, rank, warmup=3, iters=10)
                    pre_attn_sync, pre_attn_amort = _bench_graph_sync_ranks(ctx, g_pre_attn, oob_conn, rank, warmup=3, iters=10)
                    pre_moe_sync, pre_moe_amort = _bench_graph_sync_ranks(ctx, g_pre_moe, oob_conn, rank, warmup=3, iters=10)
                    dec_full_sync, dec_full_amort = _bench_graph_sync_ranks(ctx, g_dec_full, oob_conn, rank, warmup=5, iters=25)
                    dec_attn_sync, dec_attn_amort = _bench_graph_sync_ranks(ctx, g_dec_attn, oob_conn, rank, warmup=5, iters=25)
                    dec_moe_sync, dec_moe_amort = _bench_graph_sync_ranks(ctx, g_dec_moe, oob_conn, rank, warmup=5, iters=25)

                    hbm_live = ctx.hbm_allocated_bytes
                    hbm_peak = ctx.hbm_peak_bytes

                    g_pre_full.close()
                    g_pre_attn.close()
                    g_pre_moe.close()
                    g_dec_full.close()
                    g_dec_attn.close()
                    g_dec_moe.close()
                finally:
                    w_pre.close()
                    w_dec.close()
                    comm.unregister_buffer(o_buf)
                    comm.unregister_buffer(ffn_part_buf)
            finally:
                comm.close()

        result_queue.put({
            "rank": rank,
            "ok": True,
            "o_pre_eager_u16": o_pre_eager_u16,
            "o_pre_eager_f32": o_pre_eager_f32,
            "y_pre_eager_u16": y_pre_eager_u16,
            "y_pre_eager_f32": y_pre_eager_f32,
            "y_pre_graph_u16": y_pre_graph_u16,
            "y_dec_eager_u16": y_dec_eager_u16,
            "y_dec_eager_f32": y_dec_eager_f32,
            "y_dec_last_graph_u16": y_dec_last_graph_u16,
            "hbm_live_mib": hbm_live / (1024.0 * 1024.0),
            "hbm_peak_mib": hbm_peak / (1024.0 * 1024.0),
            "perf": {
                "pre_full": (pre_full_sync, pre_full_amort),
                "pre_attn": (pre_attn_sync, pre_attn_amort),
                "pre_moe": (pre_moe_sync, pre_moe_amort),
                "dec_full": (dec_full_sync, dec_full_amort),
                "dec_attn": (dec_attn_sync, dec_attn_amort),
                "dec_moe": (dec_moe_sync, dec_moe_amort),
            },
        })
    except BaseException as exc:
        import traceback

        result_queue.put({"rank": rank, "ok": False, "error": f"{exc}\n{traceback.format_exc()}"})


@pytest.mark.skipif(
    _get_dir_env(HYBRID_MODEL_DIR_ENV) is None or not fig.has_device_support(),
    reason=f"Set {HYBRID_MODEL_DIR_ENV} and build with device support to run real TP=2 layer test",
)
def test_real_checkpoint_layer3_1card_vs_tp2():
    mdir = _get_dir_env(HYBRID_MODEL_DIR_ENV)
    assert mdir is not None
    mod0, mod1 = _tp_modules()

    attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
    cfg = attn_w.cfg
    H = cfg.hidden_size

    rng = np.random.default_rng(3030)
    t_pre = 128
    n_dec = 4
    page_size = 16
    max_pages = 32
    max_pos = 512
    phys_pages = [11, 3, 27, 5, 19, 1, 24, 9, 14]

    _, cos_sin_f64 = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

    # 1. Independent FP64 CPU reference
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

    # 2. Single-card silicon baseline (Mod mod0, closed cleanly before launching 2-card processes)
    ref_1c = _run_single_card_layer3(
        mdir, mod0, x_pre_h, x_dec_h, phys_pages, page_size, max_pages, max_pos
    )

    # 3. 2-Card TP=2 + EP=2 in two independent spawned OS processes (Mod mod0 <-> Mod mod1)
    mp_ctx = mp.get_context("spawn")
    conn0, conn1 = mp_ctx.Pipe(duplex=True)
    q = mp_ctx.Queue()
    p0 = mp_ctx.Process(
        target=_tp2_worker_process,
        args=(0, mod0, str(mdir), x_pre_h, x_dec_h, phys_pages, page_size, max_pages, max_pos, conn0, q),
    )
    p1 = mp_ctx.Process(
        target=_tp2_worker_process,
        args=(1, mod1, str(mdir), x_pre_h, x_dec_h, phys_pages, page_size, max_pages, max_pos, conn1, q),
    )
    p0.start()
    p1.start()

    res_by_rank: Dict[int, Dict[str, Any]] = {}
    for _ in range(2):
        r = q.get(timeout=240.0)
        res_by_rank[r["rank"]] = r
    p0.join(timeout=30.0)
    p1.join(timeout=30.0)
    conn0.close()
    conn1.close()

    for rk in (0, 1):
        assert res_by_rank[rk]["ok"], f"Rank {rk} failed:\n{res_by_rank[rk].get('error')}"

    r0, r1 = res_by_rank[0], res_by_rank[1]

    # --- Accuracy Gate 1: Cross-rank 0 bit diffs & Eager vs Single-Graph 0 bit diffs (W == 2) ---
    assert int(np.sum(r0["o_pre_eager_u16"] != r1["o_pre_eager_u16"])) == 0, "Attn o_proj AR rank0!=rank1!"
    assert int(np.sum(r0["y_pre_eager_u16"] != r1["y_pre_eager_u16"])) == 0, "Prefill Eager rank0!=rank1!"
    assert int(np.sum(r0["y_pre_graph_u16"] != r1["y_pre_graph_u16"])) == 0, "Prefill Graph rank0!=rank1!"
    assert int(np.sum(r0["y_pre_eager_u16"] != r0["y_pre_graph_u16"])) == 0, "Prefill Eager!=Graph!"
    for step in range(n_dec):
        assert int(np.sum(r0["y_dec_eager_u16"][step] != r1["y_dec_eager_u16"][step])) == 0, (
            f"Decode step {step} rank0!=rank1!"
        )
    assert int(np.sum(r0["y_dec_last_graph_u16"] != r1["y_dec_last_graph_u16"])) == 0, "Decode Graph rank0!=rank1!"
    assert int(np.sum(r0["y_dec_eager_u16"][-1] != r0["y_dec_last_graph_u16"])) == 0, "Decode Eager!=Graph!"

    # --- Accuracy Gate 2: Pointwise + L2 parity vs FP64 AND vs 1-card silicon ---
    o_max_fp64, o_l2_fp64 = _assert_pointwise_and_l2(
        r0["o_pre_eager_f32"], ao_pre_ref, atol=0.12, rtol=0.05, max_l2_rel=0.015,
        label="TP2 Attn-o_proj Prefill vs FP64",
    )
    o_max_1c, o_l2_1c = _assert_pointwise_and_l2(
        r0["o_pre_eager_f32"], ref_1c["o_pre_f32"], atol=0.08, rtol=0.04, max_l2_rel=0.012,
        label="TP2 Attn-o_proj Prefill vs 1-Card",
    )
    pre_max_fp64, pre_l2_fp64 = _assert_pointwise_and_l2(
        r0["y_pre_eager_f32"], y_pre_ref, atol=0.18, rtol=0.05, max_l2_rel=0.015,
        label="TP2 FullLayer Prefill(128) vs FP64",
    )
    pre_max_1c, pre_l2_1c = _assert_pointwise_and_l2(
        r0["y_pre_eager_f32"], ref_1c["y_pre_f32"], atol=0.12, rtol=0.04, max_l2_rel=0.012,
        label="TP2 FullLayer Prefill(128) vs 1-Card",
    )
    dec_worst_fp64 = (0.0, 0.0)
    dec_worst_1c = (0.0, 0.0)
    for step in range(n_dec):
        ma, l2 = _assert_pointwise_and_l2(
            r0["y_dec_eager_f32"][step], y_dec_refs[step], atol=0.18, rtol=0.05, max_l2_rel=0.015,
            label=f"TP2 FullLayer Decode[{step}] vs FP64",
        )
        dec_worst_fp64 = (max(dec_worst_fp64[0], ma), max(dec_worst_fp64[1], l2))
        ma1, l21 = _assert_pointwise_and_l2(
            r0["y_dec_eager_f32"][step], ref_1c["y_dec_f32"][step], atol=0.12, rtol=0.04, max_l2_rel=0.012,
            label=f"TP2 FullLayer Decode[{step}] vs 1-Card",
        )
        dec_worst_1c = (max(dec_worst_1c[0], ma1), max(dec_worst_1c[1], l21))

    # --- Honest 1-Card vs 2-Card Real Checkpoint Accounting Receipt ---
    p1c = ref_1c["perf"]
    p2c = r0["perf"]
    print(f"\n[Real Checkpoint Layer 3: 1-Card (Mod {mod0}) vs 2-Card TP=2+EP=2 (Mod {mod0} <-> Mod {mod1})]")
    print(
        f"  Accuracy : rank0==rank1 0 bit diffs | Eager==Graph 0 bit diffs\n"
        f"             Attn o_proj Pre(128): vs FP64 max={o_max_fp64:.4e} l2={o_l2_fp64:.4e} | "
        f"vs 1-Card max={o_max_1c:.4e} l2={o_l2_1c:.4e}\n"
        f"             FullLayer   Pre(128): vs FP64 max={pre_max_fp64:.4e} l2={pre_l2_fp64:.4e} | "
        f"vs 1-Card max={pre_max_1c:.4e} l2={pre_l2_1c:.4e}\n"
        f"             FullLayer   Dec(4x1): vs FP64 worst_max={dec_worst_fp64[0]:.4e} l2={dec_worst_fp64[1]:.4e} | "
        f"vs 1-Card worst_max={dec_worst_1c[0]:.4e} l2={dec_worst_1c[1]:.4e}"
    )
    print(
        f"  Per-Card HBM: 1-Card live={ref_1c['hbm_live_mib']:.2f} MiB (peak={ref_1c['hbm_peak_mib']:.2f} MiB) -> "
        f"2-Card/rank live={r0['hbm_live_mib']:.2f} MiB (peak={r0['hbm_peak_mib']:.2f} MiB, "
        f"-{100.0 * (1.0 - r0['hbm_live_mib'] / ref_1c['hbm_live_mib']):.1f}%)"
    )
    for tag, label in [
        ("pre_attn", "Prefill T=128  Attn (+AR_1)      "),
        ("pre_moe",  "Prefill T=128  MoE+Shared (+AR_2)"),
        ("pre_full", "Prefill T=128  Whole Layer       "),
        ("dec_attn", "Decode  T=1    Attn (+AR_1)      "),
        ("dec_moe",  "Decode  T=1    MoE+Shared (+AR_2)"),
        ("dec_full", "Decode  T=1    Whole Layer       "),
    ]:
        s1, a1 = p1c[tag]
        s2, a2 = p2c[tag]
        print(
            f"  {label} | 1-Card: sync={s1:7.1f} us, amort={a1:7.1f} us | "
            f"2-Card: sync={s2:7.1f} us ({s1/s2:4.2f}x), amort={a2:7.1f} us ({a1/a2:4.2f}x)"
        )
