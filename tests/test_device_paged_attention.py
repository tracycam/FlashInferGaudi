# SPDX-License-Identifier: Apache-2.0
"""Real-silicon Mod 2 end-to-end verification & benchmark suite for FlashInferGaudi."""

from __future__ import annotations

import gc
import math
import os
import time
from typing import List, Tuple

import numpy as np
import pytest

import flashinfer_gaudi as fig
from flashinfer_gaudi.device import bf16_u16_bytes_to_numpy_f32, float32_to_bf16_u16_bytes

MODULE_ID = int(os.environ.get("FLASHINFER_GAUDI_MODULE_ID", "2"))

pytestmark = pytest.mark.skipif(
    not fig.has_device_support(),
    reason="libflashinfer_gaudi.so built without Gaudi2 device support",
)


def quantize_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round FP32 array to exact BF16 values represented in FP32 for apples-to-apples FP64 reference."""
    return bf16_u16_bytes_to_numpy_f32(float32_to_bf16_u16_bytes(arr), arr.shape)


def sdpa_ref_f64(
    q_nhd: np.ndarray,
    k_nhd: np.ndarray,
    v_nhd: np.ndarray,
    *,
    causal: bool = True,
    window_left: int = -1,
    sm_scale: float | None = None,
    logits_soft_cap: float = 0.0,
) -> np.ndarray:
    """Exact FP64 GQA attention reference with FlashInfer bottom-right causal & window_left semantics."""
    q_len, h_q, d = q_nhd.shape
    kv_len, h_kv, _ = k_nhd.shape
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(float(d))) if sm_scale is None else float(sm_scale)
    q_start = (kv_len - q_len) if causal else 0

    q64 = q_nhd.astype(np.float64)
    k64 = k_nhd.astype(np.float64)
    v64 = v_nhd.astype(np.float64)
    out = np.zeros((q_len, h_q, d), dtype=np.float64)

    q_pos = np.arange(q_len, dtype=np.int64)[:, None] + q_start
    k_pos = np.arange(kv_len, dtype=np.int64)[None, :]
    mask = np.ones((q_len, kv_len), dtype=bool)
    if causal:
        mask &= (k_pos <= q_pos)
    if window_left >= 0:
        mask &= (k_pos >= (q_pos - window_left))

    for hk in range(h_kv):
        kh = k64[:, hk, :]  # [kv_len, D]
        vh = v64[:, hk, :]  # [kv_len, D]
        for gi in range(g):
            hq = hk * g + gi
            scores = (q64[:, hq, :] @ kh.T) * scale
            if logits_soft_cap > 0.0:
                scores = logits_soft_cap * np.tanh(scores / logits_soft_cap)
            scores = np.where(mask, scores, -np.inf)
            m = np.max(scores, axis=-1, keepdims=True)
            valid_row = np.isfinite(m)
            safe_m = np.where(valid_row, m, 0.0)
            p = np.where(mask, np.exp(scores - safe_m), 0.0)
            denom = np.sum(p, axis=-1, keepdims=True)
            probs = np.where(denom > 0.0, p / np.where(denom > 0.0, denom, 1.0), 0.0)
            out[:, hq, :] = probs @ vh
    return out


def assert_close_f64(got: np.ndarray, ref: np.ndarray, atol: float = 2.5e-2, label: str = "") -> float:
    assert got.shape == ref.shape
    assert np.all(np.isfinite(got)), f"{label}: non-finite values detected"
    max_abs = float(np.max(np.abs(got.astype(np.float64) - ref)))
    assert max_abs <= atol, f"{label}: max_abs={max_abs:.5g} > atol={atol}"
    return max_abs


@pytest.fixture(scope="module")
def gaudi_ctx():
    with fig.GaudiContext(module_id=MODULE_ID) as ctx:
        yield ctx


def _make_shuffled_pages(num_pages: int, stride: int = 37, offset: int = 11) -> List[int]:
    assert math.gcd(stride, num_pages) == 1
    return [(i * stride + offset) % num_pages for i in range(num_pages)]


def test_prefill_nhd_and_hnd_append_and_parity(gaudi_ctx: fig.GaudiContext):
    """Ragged 4-request extend/prefill + append_paged_kv_cache: NHD vs HND 0-diff bit parity + 100% FP64."""
    rng = np.random.default_rng(42)
    h_q, h_kv, d = 32, 4, 128  # Real Qwen3-30B-A3B head geometry (G=8)
    page_size = 16
    specs = [
        (1, 64),     # short decode
        (1, 580),    # multi-tile decode
        (29, 350),   # unaligned chunked extend
        (160, 512),  # multi-tile prefill
    ]
    num_pages = 128
    perm = _make_shuffled_pages(num_pages, stride=37, offset=11)

    qo_indptr = [0]
    kv_indptr = [0]
    kv_indices: List[int] = []
    last_page_len: List[int] = []
    seq_lens: List[int] = []
    append_indptr = [0]
    q_list, k_list, v_list = [], [], []

    pcur = 0
    for q_len, kv_len in specs:
        np_req = (kv_len + page_size - 1) // page_size
        qo_indptr.append(qo_indptr[-1] + q_len)
        kv_indptr.append(kv_indptr[-1] + np_req)
        kv_indices.extend(perm[pcur : pcur + np_req])
        pcur += np_req
        rem = kv_len % page_size
        last_page_len.append(page_size if rem == 0 else rem)
        seq_lens.append(kv_len)
        append_indptr.append(append_indptr[-1] + kv_len)

        q_list.append(quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(q_len, h_q, d)).astype(np.float32)))
        k_list.append(quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(kv_len, h_kv, d)).astype(np.float32)))
        v_list.append(quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(kv_len, h_kv, d)).astype(np.float32)))

    q_packed = np.concatenate(q_list, axis=0)
    k_all = np.concatenate(k_list, axis=0)
    v_all = np.concatenate(v_list, axis=0)
    bi, pos = fig.get_batch_indices_positions(append_indptr, seq_lens, nnz=k_all.shape[0])

    d_q = gaudi_ctx.from_float32(q_packed, dtype="bfloat16")
    d_k_in = gaudi_ctx.from_float32(k_all, dtype="bfloat16")
    d_v_in = gaudi_ctx.from_float32(v_all, dtype="bfloat16")
    ws = gaudi_ctx.empty((4 * 1024 * 1024,), dtype="uint8")

    # NHD path
    kc_nhd = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    vc_nhd = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    fig.append_paged_kv_cache(
        d_k_in, d_v_in, bi, pos, (kc_nhd, vc_nhd),
        kv_indices, kv_indptr, last_page_len, kv_layout="NHD",
    )
    w_nhd = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    info_nhd = w_nhd.plan(
        qo_indptr, kv_indptr, kv_indices, last_page_len,
        h_q, h_kv, d, page_size, causal=True,
    )
    out_nhd = gaudi_ctx.empty(q_packed.shape, dtype="bfloat16")
    out_nhd.fill_u32(0x7FC17FC1)
    w_nhd.run(d_q, (kc_nhd, vc_nhd), out=out_nhd)
    w_nhd.end_forward()

    # HND path (explicitly reuses same workspace after w_nhd releases its claim)
    kc_hnd = gaudi_ctx.zeros((num_pages, h_kv, page_size, d), dtype="bfloat16")
    vc_hnd = gaudi_ctx.zeros((num_pages, h_kv, page_size, d), dtype="bfloat16")
    fig.append_paged_kv_cache(
        d_k_in, d_v_in, bi, pos, (kc_hnd, vc_hnd),
        kv_indices, kv_indptr, last_page_len, kv_layout="HND",
    )
    w_hnd = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="HND")
    info_hnd = w_hnd.plan(
        qo_indptr, kv_indptr, kv_indices, last_page_len,
        h_q, h_kv, d, page_size, causal=True,
    )
    out_hnd = gaudi_ctx.empty(q_packed.shape, dtype="bfloat16")
    out_hnd.fill_u32(0x7FC27FC2)
    w_hnd.run(d_q, (kc_hnd, vc_hnd), out=out_hnd)
    w_hnd.end_forward()

    assert info_nhd.num_segments == 1 and info_hnd.num_segments == 1
    assert info_nhd.max_sram_bytes <= gaudi_ctx.sram_capacity
    u16_nhd = out_nhd.to_numpy_u16()
    u16_hnd = out_hnd.to_numpy_u16()
    assert int(np.sum(u16_nhd != u16_hnd)) == 0, "NHD vs HND paged attention must be bit-identical"

    got = out_nhd.to_numpy_f32()
    for i, (q_len, _kv_len) in enumerate(specs):
        s0, s1 = qo_indptr[i], qo_indptr[i + 1]
        ref = sdpa_ref_f64(q_list[i], k_list[i], v_list[i], causal=True)
        assert_close_f64(got[s0:s1], ref, atol=2.5e-2, label=f"prefill req#{i}")


def test_decode_wrapper_heterogeneous_batch(gaudi_ctx: fig.GaudiContext):
    """BatchDecodeWithPagedKVCacheWrapper over 8 heterogeneous decode requests (kv=17..4096, G=8)."""
    rng = np.random.default_rng(123)
    h_q, h_kv, d = 32, 4, 128
    page_size = 16
    kv_lens = [17, 64, 129, 256, 513, 1024, 2048, 4096]
    num_pages = 600
    perm = _make_shuffled_pages(num_pages, stride=59, offset=13)

    kv_indptr = [0]
    kv_indices: List[int] = []
    last_page_len: List[int] = []
    append_indptr = [0]
    q_list, k_list, v_list = [], [], []

    pcur = 0
    for kv_len in kv_lens:
        np_req = (kv_len + page_size - 1) // page_size
        kv_indptr.append(kv_indptr[-1] + np_req)
        kv_indices.extend(perm[pcur : pcur + np_req])
        pcur += np_req
        rem = kv_len % page_size
        last_page_len.append(page_size if rem == 0 else rem)
        append_indptr.append(append_indptr[-1] + kv_len)
        q_list.append(quantize_bf16_f32(rng.uniform(-0.6, 0.6, size=(1, h_q, d)).astype(np.float32)))
        k_list.append(quantize_bf16_f32(rng.uniform(-0.6, 0.6, size=(kv_len, h_kv, d)).astype(np.float32)))
        v_list.append(quantize_bf16_f32(rng.uniform(-0.6, 0.6, size=(kv_len, h_kv, d)).astype(np.float32)))

    q_dec = np.concatenate(q_list, axis=0)  # [8, 32, 128]
    k_all = np.concatenate(k_list, axis=0)
    v_all = np.concatenate(v_list, axis=0)
    bi, pos = fig.get_batch_indices_positions(append_indptr, kv_lens, nnz=k_all.shape[0])

    d_q = gaudi_ctx.from_float32(q_dec, dtype="bfloat16")
    d_k = gaudi_ctx.from_float32(k_all, dtype="bfloat16")
    d_v = gaudi_ctx.from_float32(v_all, dtype="bfloat16")
    ws = gaudi_ctx.empty((4 * 1024 * 1024,), dtype="uint8")

    for layout in ("NHD", "HND"):
        kc_shape = (num_pages, page_size, h_kv, d) if layout == "NHD" else (num_pages, h_kv, page_size, d)
        kc = gaudi_ctx.zeros(kc_shape, dtype="bfloat16")
        vc = gaudi_ctx.zeros(kc_shape, dtype="bfloat16")
        fig.append_paged_kv_cache(
            d_k, d_v, bi, pos, (kc, vc), kv_indices, kv_indptr, last_page_len, kv_layout=layout,
        )
        w = fig.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout=layout)
        info = w.plan(kv_indptr, kv_indices, last_page_len, h_q, h_kv, d, page_size)
        assert info.tile_q == 1 and info.tile_k == 1024
        out = gaudi_ctx.empty(q_dec.shape, dtype="bfloat16")
        out.fill_u32(0x7FC07FC0)
        w.run(d_q, (kc, vc), out=out)
        gaudi_ctx.synchronize()
        got = out.to_numpy_f32()
        w.end_forward()
        for i in range(len(kv_lens)):
            ref = sdpa_ref_f64(q_list[i], k_list[i], v_list[i], causal=True)
            assert_close_f64(got[i : i + 1], ref, atol=2.5e-2, label=f"decode {layout} req#{i}")


def test_sliding_window_non_causal_and_softcap(gaudi_ctx: fig.GaudiContext):
    """Exact verification of window_left=0/63, causal=False, and logits_soft_cap=30.0."""
    rng = np.random.default_rng(777)
    h_q, h_kv, d = 16, 4, 128
    page_size, q_len, kv_len = 16, 80, 220
    num_pages = 32
    pages = _make_shuffled_pages(num_pages, stride=5, offset=3)[: (kv_len + page_size - 1) // page_size]
    rem = kv_len % page_size
    last_len = [page_size if rem == 0 else rem]

    q_np = quantize_bf16_f32(rng.uniform(-0.8, 0.8, size=(q_len, h_q, d)).astype(np.float32))
    k_np = quantize_bf16_f32(rng.uniform(-0.8, 0.8, size=(kv_len, h_kv, d)).astype(np.float32))
    v_np = quantize_bf16_f32(rng.uniform(-0.8, 0.8, size=(kv_len, h_kv, d)).astype(np.float32))

    d_q = gaudi_ctx.from_float32(q_np, dtype="bfloat16")
    d_k = gaudi_ctx.from_float32(k_np, dtype="bfloat16")
    d_v = gaudi_ctx.from_float32(v_np, dtype="bfloat16")
    kc = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    vc = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    bi, pos = fig.get_batch_indices_positions([0, kv_len], [kv_len], nnz=kv_len)
    fig.append_paged_kv_cache(d_k, d_v, bi, pos, (kc, vc), pages, [0, len(pages)], last_len)
    ws = gaudi_ctx.empty((1 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")

    cases = [
        ("window_left=0", dict(causal=True, window_left=0, logits_soft_cap=0.0)),
        ("window_left=63", dict(causal=True, window_left=63, logits_soft_cap=0.0)),
        ("non_causal", dict(causal=False, window_left=-1, logits_soft_cap=0.0)),
        ("softcap=30", dict(causal=True, window_left=-1, logits_soft_cap=30.0)),
    ]
    for label, kwargs in cases:
        w.plan([0, q_len], [0, len(pages)], pages, last_len, h_q, h_kv, d, page_size, **kwargs)
        out = gaudi_ctx.empty(q_np.shape, dtype="bfloat16")
        out.fill_u32(0x7FC07FC0)
        w.run(d_q, (kc, vc), out=out)
        gaudi_ctx.synchronize()
        ref = sdpa_ref_f64(q_np, k_np, v_np, **kwargs)
        assert_close_f64(out.to_numpy_f32(), ref, atol=2.5e-2, label=label)


def test_multi_layer_zero_recompile_reuse_and_step_swap(gaudi_ctx: fig.GaudiContext):
    """Single plan() -> 8 distinct unsynced layers run() -> immediate step 2 plan() reusing same workspace."""
    rng = np.random.default_rng(2026)
    h_q, h_kv, d = 16, 4, 128
    page_size, num_pages, num_layers = 16, 64, 8
    specs = [(1, 140), (24, 210)]
    perm = _make_shuffled_pages(num_pages, stride=19, offset=5)
    qo_indptr = [0, 1, 25]
    kv_indptr = [0, 9, 23]  # 140->9 pages, 210->14 pages
    kv_indices = perm[:23]
    last_page_len = [12, 2]
    seq_lens = [140, 210]
    bi, pos = fig.get_batch_indices_positions([0, 140, 350], seq_lens, nnz=350)
    slots_host = fig.build_append_slots(
        bi, pos, kv_indptr, kv_indices, last_page_len, page_size, h_kv, num_pages, "NHD",
    )
    d_slots = gaudi_ctx.from_int32(slots_host)

    ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    w.plan(qo_indptr, kv_indptr, kv_indices, last_page_len, h_q, h_kv, d, page_size, causal=True)

    layer_data = []
    for _ in range(num_layers):
        q0 = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(1, h_q, d)).astype(np.float32))
        q1 = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(24, h_q, d)).astype(np.float32))
        k0 = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(140, h_kv, d)).astype(np.float32))
        k1 = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(210, h_kv, d)).astype(np.float32))
        v0 = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(140, h_kv, d)).astype(np.float32))
        v1 = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(210, h_kv, d)).astype(np.float32))
        dq = gaudi_ctx.from_float32(np.concatenate([q0, q1], axis=0), dtype="bfloat16")
        dk = gaudi_ctx.from_float32(np.concatenate([k0, k1], axis=0), dtype="bfloat16")
        dv = gaudi_ctx.from_float32(np.concatenate([v0, v1], axis=0), dtype="bfloat16")
        kc = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
        vc = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
        out = gaudi_ctx.empty((25, h_q, d), dtype="bfloat16")
        out.fill_u32(0x7FC07FC0)
        layer_data.append((q0, q1, k0, k1, v0, v1, dq, dk, dv, kc, vc, out))

    # Enqueue ALL 8 layers back-to-back with ZERO host syncs!
    for _, _, _, _, _, _, dq, dk, dv, kc, vc, out in layer_data:
        fig.append_paged_kv_cache_with_slots(dk, dv, d_slots, (kc, vc), kv_layout="NHD")
        w.run(dq, (kc, vc), out=out)

    # Immediately re-plan step 2 on the SAME workspace WITHOUT manual sync first!
    # plan() must automatically wait for step 1's last_run_ev before overwriting ws.
    q2_np = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(32, h_q, d)).astype(np.float32))
    k2_np = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(96, h_kv, d)).astype(np.float32))
    v2_np = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(96, h_kv, d)).astype(np.float32))
    dq2 = gaudi_ctx.from_float32(q2_np, dtype="bfloat16")
    dk2 = gaudi_ctx.from_float32(k2_np, dtype="bfloat16")
    dv2 = gaudi_ctx.from_float32(v2_np, dtype="bfloat16")
    kc2 = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    vc2 = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    pages2 = perm[30:36]
    bi2, pos2 = fig.get_batch_indices_positions([0, 96], [96], nnz=96)
    fig.append_paged_kv_cache(dk2, dv2, bi2, pos2, (kc2, vc2), pages2, [0, 6], [16])
    w.plan([0, 32], [0, 6], pages2, [16], h_q, h_kv, d, page_size, causal=True)
    out2 = w.run(dq2, (kc2, vc2))
    gaudi_ctx.synchronize()

    for li, (q0, q1, k0, k1, v0, v1, *_rest, out) in enumerate(layer_data):
        got = out.to_numpy_f32()
        assert_close_f64(got[0:1], sdpa_ref_f64(q0, k0, v0), atol=2.5e-2, label=f"layer{li} req0")
        assert_close_f64(got[1:25], sdpa_ref_f64(q1, k1, v1), atol=2.5e-2, label=f"layer{li} req1")
    assert_close_f64(out2.to_numpy_f32(), sdpa_ref_f64(q2_np, k2_np, v2_np), atol=2.5e-2, label="step2")


def test_long_sequence_16k_multisegment_paged(gaudi_ctx: fig.GaudiContext):
    """16,384-token multi-segment paged prefill (3 GraphExec segments) with Q/K-sensitive full-buffer audit."""
    s, h_q, h_kv, d = 16384, 16, 4, 128
    page_size = 64
    num_pages = s // page_size
    pages = _make_shuffled_pages(num_pages, stride=53, offset=7)

    # Analytic Q/K-sensitive pattern: K[:,:,0] = +k/-k alternating, V = 1.0/5.0, Q[:,:,0] = q_val.
    # Completely distinguishes correct execution from ignored Q/K (which outputs 3.0) or stale bindings.
    def make_analytic_buffers(q_val: float, k_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.zeros((s, h_q, d), dtype=np.float32)
        q[:, :, 0] = q_val
        kc = np.zeros((num_pages, page_size, h_kv, d), dtype=np.float32)
        vc = np.zeros((num_pages, page_size, h_kv, d), dtype=np.float32)
        even_mask = (np.arange(page_size) & 1) == 0
        # Since page_size=64 is even, token parity == offset parity inside every page!
        k_pat = np.where(even_mask, k_val, -k_val).astype(np.float32)
        v_pat = np.where(even_mask, 1.0, 5.0).astype(np.float32)
        kc[:, :, :, 0] = k_pat[None, :, None]
        vc[:, :, :, :] = v_pat[None, :, None, None]
        return q, kc, vc

    q_a, kc_a, vc_a = make_analytic_buffers(8.0, 1.0)
    q_b, kc_b, vc_b = make_analytic_buffers(-16.0, 2.0)

    dq_a = gaudi_ctx.from_float32(q_a, dtype="bfloat16")
    dkc_a = gaudi_ctx.from_float32(kc_a, dtype="bfloat16")
    dvc_a = gaudi_ctx.from_float32(vc_a, dtype="bfloat16")
    dq_b = gaudi_ctx.from_float32(q_b, dtype="bfloat16")
    dkc_b = gaudi_ctx.from_float32(kc_b, dtype="bfloat16")
    dvc_b = gaudi_ctx.from_float32(vc_b, dtype="bfloat16")
    out_a = gaudi_ctx.empty((s, h_q, d), dtype="bfloat16")
    out_b = gaudi_ctx.empty((s, h_q, d), dtype="bfloat16")
    out_a.fill_u32(0x7FC17FC1)
    out_b.fill_u32(0x7FC27FC2)

    ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    info = w.plan([0, s], [0, num_pages], pages, [page_size], h_q, h_kv, d, page_size, causal=True)
    assert info.tile_q == 512 and info.tile_k == 512
    assert info.num_segments == 3
    assert info.max_sram_bytes <= gaudi_ctx.sram_capacity

    # Launch Pass A and Pass B back-to-back unsynced!
    w.run(dq_a, (dkc_a, dvc_a), out=out_a)
    w.run(dq_b, (dkc_b, dvc_b), out=out_b)
    gaudi_ctx.synchronize()

    sc = 1.0 / math.sqrt(float(d))
    L = np.arange(1, s + 1, dtype=np.float64)
    n_even = ((L + 1) // 2).astype(np.float64)
    n_odd = (L // 2).astype(np.float64)
    for tag, out_buf, q_val, k_val in [("A", out_a, 8.0, 1.0), ("B", out_b, -16.0, 2.0)]:
        got = out_buf.to_numpy_f32()
        assert np.all(np.isfinite(got)), f"16K pass {tag}: non-finite output"
        w_e = math.exp(q_val * k_val * sc)
        w_o = math.exp(q_val * -k_val * sc)
        exp_row = (n_even * w_e * 1.0 + n_odd * w_o * 5.0) / (n_even * w_e + n_odd * w_o)
        err = np.max(np.abs(got.astype(np.float64) - exp_row[:, None, None]))
        assert float(err) <= 3.5e-2, f"16K pass {tag}: max_abs={err:.5g}"


def test_device_error_guards(gaudi_ctx: fig.GaudiContext):
    """Fail-fast guards on workspace size, unplanned run, shape/page mismatch, and q==out alias."""
    h_q, h_kv, d, page_size = 16, 4, 128, 16
    tiny_ws = gaudi_ctx.empty((64,), dtype="uint8")
    w_tiny = fig.BatchPrefillWithPagedKVCacheWrapper(tiny_ws)
    with pytest.raises(ValueError, match="float_workspace_buffer too small"):
        w_tiny.plan([0, 4], [0, 2], [0, 1], [16], h_q, h_kv, d, page_size)

    ws = gaudi_ctx.empty((1 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws)
    q = gaudi_ctx.zeros((4, h_q, d), dtype="bfloat16")
    kc = gaudi_ctx.zeros((4, page_size, h_kv, d), dtype="bfloat16")
    vc = gaudi_ctx.zeros((4, page_size, h_kv, d), dtype="bfloat16")

    with pytest.raises(RuntimeError, match="plan\\(\\) must be called"):
        w.run(q, (kc, vc))

    w.plan([0, 4], [0, 2], [2, 3], [16], h_q, h_kv, d, page_size)  # requires >= 4 pages
    kc_small = gaudi_ctx.zeros((3, page_size, h_kv, d), dtype="bfloat16")
    vc_small = gaudi_ctx.zeros((3, page_size, h_kv, d), dtype="bfloat16")
    with pytest.raises(ValueError, match="require >= 4"):
        w.run(q, (kc_small, vc_small))

    # Cross-segment output alias guard blocks out overlapping q, k_cache, or workspace cleanly!
    with pytest.raises(ValueError, match="must not overlap q"):
        w.run(q, (kc, vc), out=q)

    class _AliasOut:
        def __init__(self, ptr: int):
            self._ptr = ptr
            self.shape = (4, h_q, d)
            self.dtype = "bfloat16"

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return True

    with pytest.raises(ValueError, match="must not overlap k_cache"):
        w.run(q, (kc, vc), out=_AliasOut(kc.data_ptr()))
    with pytest.raises(ValueError, match="must not overlap float_workspace_buffer"):
        w.run(q, (kc, vc), out=_AliasOut(ws.data_ptr()))

    # Subsequent valid run succeeds immediately!
    out = w.run(q, (kc, vc))
    assert np.all(np.isfinite(out.to_numpy_f32()))

    # CPU and wrong-card external tensors are rejected before address submission!
    class _BadDevTensor:
        def __init__(self, ptr: int, dev: str):
            self._ptr = ptr
            self.shape = (4, h_q, d)
            self.dtype = "bfloat16"
            self.device = dev

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return True

    with pytest.raises(ValueError, match="unsupported tensor device"):
        w.run(_BadDevTensor(q.data_ptr(), "cpu"), (kc, vc))
    wrong_mod = 0 if gaudi_ctx.module_id != 0 else 1
    with pytest.raises(ValueError, match=f"module_id={gaudi_ctx.module_id}"):
        w.run(_BadDevTensor(q.data_ptr(), f"hpu:{wrong_mod}"), (kc, vc))
    w.end_forward()


def test_dual_wrapper_workspace_ownership_no_page_corruption(gaudi_ctx: fig.GaudiContext):
    """P1 #1 regression: exclusive workspace ownership prevents dual-wrapper page-table corruption."""
    h_q, h_kv, d, page_size = 16, 4, 128, 16
    q = gaudi_ctx.zeros((1, h_q, d), dtype="bfloat16")
    kc = gaudi_ctx.zeros((2, page_size, h_kv, d), dtype="bfloat16")
    vc_np = np.zeros((2, page_size, h_kv, d), dtype=np.float32)
    vc_np[0, :, :, :] = 2.0  # Physical page 0 -> constant 2.0
    vc_np[1, :, :, :] = 6.0  # Physical page 1 -> constant 6.0
    vc = gaudi_ctx.from_float32(vc_np, dtype="bfloat16")

    ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")

    # 1. Two wrappers targeting the SAME workspace region: B.plan() MUST fail fast (no silent overwrite of A!)
    wa = fig.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    wb = fig.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    wa.plan([0, 1], [0], [page_size], h_q, h_kv, d, page_size)
    assert_close_f64(wa.run(q, (kc, vc)).to_numpy_f32(), np.full((1, h_q, d), 2.0), atol=1e-3, label="A first")
    with pytest.raises(ValueError, match="overlaps an active compiled plan"):
        wb.plan([0, 1], [1], [page_size], h_q, h_kv, d, page_size)
    # A's page table must remain completely uncorrupted!
    assert_close_f64(wa.run(q, (kc, vc)).to_numpy_f32(), np.full((1, h_q, d), 2.0), atol=1e-3, label="A after rejected B")
    wa.end_forward()

    # 2. Two concurrent wrappers using disjoint byte_slice() intervals of ONE shared workspace buffer:
    #    A reads page 0 (2.0), B reads page 1 (6.0), A STILL reads page 0 (2.0)!
    ws_a = ws.byte_slice(0, 1024 * 1024)
    ws_b = ws.byte_slice(1024 * 1024, 1024 * 1024)
    wa2 = fig.BatchDecodeWithPagedKVCacheWrapper(ws_a, kv_layout="NHD")
    wb2 = fig.BatchDecodeWithPagedKVCacheWrapper(ws_b, kv_layout="NHD")
    wa2.plan([0, 1], [0], [page_size], h_q, h_kv, d, page_size)
    wb2.plan([0, 1], [1], [page_size], h_q, h_kv, d, page_size)
    # Launch A, B, A, B back-to-back unsynced and verify exact page isolation!
    out_a1 = wa2.run(q, (kc, vc))
    out_b1 = wb2.run(q, (kc, vc))
    out_a2 = wa2.run(q, (kc, vc))
    out_b2 = wb2.run(q, (kc, vc))
    assert_close_f64(out_a1.to_numpy_f32(), np.full((1, h_q, d), 2.0), atol=1e-3, label="concurrent A1")
    assert_close_f64(out_b1.to_numpy_f32(), np.full((1, h_q, d), 6.0), atol=1e-3, label="concurrent B1")
    assert_close_f64(out_a2.to_numpy_f32(), np.full((1, h_q, d), 2.0), atol=1e-3, label="concurrent A2")
    assert_close_f64(out_b2.to_numpy_f32(), np.full((1, h_q, d), 6.0), atol=1e-3, label="concurrent B2")

    # 3. After releasing wa2, a new wrapper can cleanly take over ws_a with page 1 (6.0).
    wa2.end_forward()
    wc = fig.BatchDecodeWithPagedKVCacheWrapper(ws_a, kv_layout="NHD")
    wc.plan([0, 1], [1], [page_size], h_q, h_kv, d, page_size)
    assert_close_f64(wc.run(q, (kc, vc)).to_numpy_f32(), np.full((1, h_q, d), 6.0), atol=1e-3, label="handoff C")
    wc.end_forward()
    wb2.end_forward()


def test_async_temporary_tensor_delete_and_explicit_free(gaudi_ctx: fig.GaudiContext):
    """P1 #2 regression: deleting or calling free() on temporary Q/KV/views right after async run() stays safe."""
    rng = np.random.default_rng(909)
    h_q, h_kv, d, page_size = 16, 4, 128, 16
    q_len, kv_len = 256, 1024
    num_pages = kv_len // page_size
    pages = _make_shuffled_pages(num_pages, stride=13, offset=5)

    q_np = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(q_len, h_q, d)).astype(np.float32))
    k_np = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(kv_len, h_kv, d)).astype(np.float32))
    v_np = quantize_bf16_f32(rng.uniform(-0.7, 0.7, size=(kv_len, h_kv, d)).astype(np.float32))
    ref = sdpa_ref_f64(q_np, k_np, v_np, causal=True)

    kc = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    vc = gaudi_ctx.zeros((num_pages, page_size, h_kv, d), dtype="bfloat16")
    bi, pos = fig.get_batch_indices_positions([0, kv_len], [kv_len], nnz=kv_len)

    # Async append with immediate explicit free() of temporary append_key/append_value!
    dk_tmp = gaudi_ctx.from_float32(k_np, dtype="bfloat16")
    dv_tmp = gaudi_ctx.from_float32(v_np, dtype="bfloat16")
    fig.append_paged_kv_cache(dk_tmp, dv_tmp, bi, pos, (kc, vc), pages, [0, num_pages], [page_size])
    dk_tmp.free()
    dv_tmp.free()

    ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    w.plan([0, q_len], [0, num_pages], pages, [page_size], h_q, h_kv, d, page_size, causal=True)

    # Case A: del temporary Q right after async run() + allocate HBM noise to stress allocator reuse
    q_del = gaudi_ctx.from_float32(q_np, dtype="bfloat16")
    out_a = w.run(q_del, (kc, vc))
    del q_del
    gc.collect()
    noise = gaudi_ctx.empty((q_len, h_q, d), dtype="bfloat16")
    noise.fill_u32(0x3F803F80)

    # Case B: explicit free() on Q view right after async run()
    q_free = gaudi_ctx.from_float32(q_np, dtype="bfloat16")
    q_view = q_free.view(q_len, h_q, d)
    out_b = w.run(q_view, (kc, vc))
    q_free.free()
    del q_free, q_view
    noise2 = gaudi_ctx.empty((q_len, h_q, d), dtype="bfloat16")
    noise2.fill_u32(0xBF80BF80)

    assert_close_f64(out_a.to_numpy_f32(), ref, atol=2.5e-2, label="temp del Q")
    assert_close_f64(out_b.to_numpy_f32(), ref, atol=2.5e-2, label="temp explicit free Q view")
    w.end_forward()
    noise.free()
    noise2.free()


def test_prefill_default_causal_false_and_sm_scale_zero_analytic(gaudi_ctx: fig.GaudiContext):
    """P1 #3 regression: BatchPrefill default causal=False and explicit sm_scale=0.0 vs None on Mod 2."""
    h_q, h_kv, d, page_size = 16, 4, 128, 16
    ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")

    # Part 1: Q=K=0, V=[2, 6] (2 tokens) -> omitted causal (False) gives [4, 4]; causal=True gives [2, 4]!
    q0 = gaudi_ctx.zeros((2, h_q, d), dtype="bfloat16")
    kc0 = gaudi_ctx.zeros((1, page_size, h_kv, d), dtype="bfloat16")
    vc0_np = np.zeros((1, page_size, h_kv, d), dtype=np.float32)
    vc0_np[0, 0, :, :] = 2.0
    vc0_np[0, 1, :, :] = 6.0
    vc0 = gaudi_ctx.from_float32(vc0_np, dtype="bfloat16")

    w.plan([0, 2], [0, 1], [0], [2], h_q, h_kv, d, page_size)  # causal omitted -> False!
    got_default = w.run(q0, (kc0, vc0)).to_numpy_f32()
    assert_close_f64(got_default[0], np.full((h_q, d), 4.0), atol=1e-3, label="default causal=False tok0")
    assert_close_f64(got_default[1], np.full((h_q, d), 4.0), atol=1e-3, label="default causal=False tok1")

    w.plan([0, 2], [0, 1], [0], [2], h_q, h_kv, d, page_size, causal=True)
    got_causal = w.run(q0, (kc0, vc0)).to_numpy_f32()
    assert_close_f64(got_causal[0], np.full((h_q, d), 2.0), atol=1e-3, label="explicit causal=True tok0")
    assert_close_f64(got_causal[1], np.full((h_q, d), 4.0), atol=1e-3, label="explicit causal=True tok1")

    # Part 2: Explicit sm_scale=0.0 vs sm_scale=None on Q/K-sensitive multi-tile causal & non-causal!
    # 256 tokens across 2 KV tiles (tile_k=128) tests BOTH uniform weighting AND masked (-inf * 0.0) NaN safety!
    s = 256
    num_pages = s // page_size
    pages = list(range(num_pages))
    q_qk = np.zeros((s, h_q, d), dtype=np.float32)
    q_qk[:, :, 0] = 8.0
    kc_qk = np.zeros((num_pages, page_size, h_kv, d), dtype=np.float32)
    vc_qk = np.zeros((num_pages, page_size, h_kv, d), dtype=np.float32)
    even = (np.arange(page_size) & 1) == 0
    kc_qk[:, :, :, 0] = np.where(even, 1.0, -1.0)[None, :, None]
    vc_qk[:, :, :, :] = np.where(even, 1.0, 5.0)[None, :, None, None]

    dq_qk = gaudi_ctx.from_float32(q_qk, dtype="bfloat16")
    dkc_qk = gaudi_ctx.from_float32(kc_qk, dtype="bfloat16")
    dvc_qk = gaudi_ctx.from_float32(vc_qk, dtype="bfloat16")

    # sm_scale=None (default 1/sqrt(128)) -> skewed weights (~1.78228)
    w.plan([0, s], [0, num_pages], pages, [page_size], h_q, h_kv, d, page_size,
           causal=False, sm_scale=None, tile_q=128, tile_k=128)
    got_auto = w.run(dq_qk, (dkc_qk, dvc_qk)).to_numpy_f32()
    we = math.exp(8.0 / math.sqrt(float(d)))
    wo = math.exp(-8.0 / math.sqrt(float(d)))
    exp_auto = (we * 1.0 + wo * 5.0) / (we + wo)
    assert_close_f64(got_auto, np.full((s, h_q, d), exp_auto), atol=2.5e-2, label="sm_scale=None non-causal")

    # Explicit sm_scale=0.0 (non-causal) -> exact uniform mean 3.0!
    w.plan([0, s], [0, num_pages], pages, [page_size], h_q, h_kv, d, page_size,
           causal=False, sm_scale=0.0, tile_q=128, tile_k=128)
    got_zero_nc = w.run(dq_qk, (dkc_qk, dvc_qk)).to_numpy_f32()
    assert_close_f64(got_zero_nc, np.full((s, h_q, d), 3.0), atol=1.5e-2, label="sm_scale=0.0 non-causal")

    # Explicit sm_scale=0.0 (causal, multi-tile) -> prefix mean (no (-inf)*0.0 NaNs on masked 4-row tiles!)
    w.plan([0, s], [0, num_pages], pages, [page_size], h_q, h_kv, d, page_size,
           causal=True, sm_scale=0.0, tile_q=128, tile_k=128)
    got_zero_c = w.run(dq_qk, (dkc_qk, dvc_qk)).to_numpy_f32()
    L = np.arange(1, s + 1, dtype=np.float64)
    n_even = ((L + 1) // 2).astype(np.float64)
    n_odd = (L // 2).astype(np.float64)
    exp_prefix = ((n_even * 1.0 + n_odd * 5.0) / L)[:, None, None]
    assert_close_f64(got_zero_c, np.broadcast_to(exp_prefix, (s, h_q, d)), atol=2.0e-2, label="sm_scale=0.0 causal multi-tile")
    w.end_forward()


def test_immediate_readback_without_manual_sync(gaudi_ctx: fig.GaudiContext):
    """P1 #4 regression: run().to_numpy_f32() & append->to_numpy_f32() synchronize producer automatically."""
    h_q, h_kv, d, page_size = 16, 4, 128, 64
    s = 2048  # Heavy enough (~0.85 ms on Mod 2) that an unsynced RX PDMA immediately reads stale sentinel!
    num_pages = s // page_size
    pages = _make_shuffled_pages(num_pages, stride=7, offset=3)

    q_np = np.zeros((s, h_q, d), dtype=np.float32)
    kc_np = np.zeros((num_pages, page_size, h_kv, d), dtype=np.float32)
    vc_a = np.full((num_pages, page_size, h_kv, d), 2.5, dtype=np.float32)
    vc_b = np.full((num_pages, page_size, h_kv, d), -3.5, dtype=np.float32)

    dq = gaudi_ctx.from_float32(q_np, dtype="bfloat16")
    dkc = gaudi_ctx.from_float32(kc_np, dtype="bfloat16")
    dvc_a = gaudi_ctx.from_float32(vc_a, dtype="bfloat16")
    dvc_b = gaudi_ctx.from_float32(vc_b, dtype="bfloat16")
    ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    w.plan([0, s], [0, num_pages], pages, [page_size], h_q, h_kv, d, page_size, causal=True)

    # 1. Immediate chained wrapper.run(...).to_numpy_f32() with ZERO manual synchronize()!
    out_reuse = gaudi_ctx.empty((s, h_q, d), dtype="bfloat16")
    for expected, dvc in [(2.5, dvc_a), (-3.5, dvc_b), (2.5, dvc_a)]:
        out_reuse.fill_u32(0x7FC17FC1)
        got = w.run(dq, (dkc, dvc), out=out_reuse).to_numpy_f32()
        assert_close_f64(got, np.full((s, h_q, d), expected), atol=1e-2, label=f"immediate readback {expected}")

    # 2. Immediate out = w.run(...) (freshly allocated) -> .to_numpy_f32() without synchronize()!
    got_fresh = w.run(dq, (dkc, dvc_b)).to_numpy_f32()
    assert_close_f64(got_fresh, np.full((s, h_q, d), -3.5), atol=1e-2, label="immediate fresh out readback")

    # 3. Immediate readback of KV cache right after async append_paged_kv_cache (zero manual sync)!
    kc_app = gaudi_ctx.zeros((2, 16, h_kv, d), dtype="bfloat16")
    vc_app = gaudi_ctx.zeros((2, 16, h_kv, d), dtype="bfloat16")
    k_src = gaudi_ctx.from_float32(np.full((16, h_kv, d), 4.25, dtype=np.float32), dtype="bfloat16")
    v_src = gaudi_ctx.from_float32(np.full((16, h_kv, d), -1.75, dtype=np.float32), dtype="bfloat16")
    bi, pos = fig.get_batch_indices_positions([0, 16], [16], nnz=16)
    fig.append_paged_kv_cache(k_src, v_src, bi, pos, (kc_app, vc_app), [1], [0, 1], [16], kv_layout="NHD")
    got_kc = kc_app.to_numpy_f32()
    got_vc = vc_app.to_numpy_f32()
    assert_close_f64(got_kc[1], np.full((16, h_kv, d), 4.25), atol=1e-3, label="immediate append k_cache readback")
    assert_close_f64(got_vc[1], np.full((16, h_kv, d), -1.75), atol=1e-3, label="immediate append v_cache readback")
    w.end_forward()


def test_plan_metadata_only_reuse_correctness_and_speedup(gaudi_ctx: fig.GaudiContext):
    """Real Mod 2 verification of plan() metadata-only reuse (page IDs change -> 0 recompile!)."""
    h_q, h_kv, d, ps = 32, 4, 128, 16
    num_pages_active = 256  # kv_len = 4096
    pool_pages = 512

    q = gaudi_ctx.zeros((1, h_q, d), dtype="bfloat16")
    kc = gaudi_ctx.zeros((pool_pages, ps, h_kv, d), dtype="bfloat16")
    # First 256 pages hold V=2.0; second 256 pages hold V=6.0.
    v_host = np.empty((pool_pages, ps, h_kv, d), dtype=np.float32)
    v_host[:256] = 2.0
    v_host[256:] = 6.0
    vc = gaudi_ctx.from_float32(v_host, dtype="bfloat16")
    out = gaudi_ctx.empty((1, h_q, d), dtype="bfloat16")
    ws = gaudi_ctx.empty((4 * 1024 * 1024,), dtype="uint8")

    w = fig.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    pages_a = list(range(0, num_pages_active))
    pages_b = list(range(256, 256 + num_pages_active))

    # 1. Initial plan() compiles GraphExec (reused == False) and reads pages_a -> V=2.0
    t0 = time.perf_counter()
    info_a = w.plan([0, num_pages_active], pages_a, [ps], h_q, h_kv, d, ps, max_num_pages=pool_pages)
    first_plan_ms = (time.perf_counter() - t0) * 1e3
    assert not w.last_plan_reused_graph
    assert info_a.num_segments == 1
    out.fill_u32(0x7FC17FC1)
    got_a = w.run(q, (kc, vc), out=out).to_numpy_f32()
    assert_close_f64(got_a, np.full((1, h_q, d), 2.0), atol=1e-2, label="metadata reuse page A")

    # 2. Metadata-only update: different page IDs (pages_b), identical topology & max_num_pages!
    t1 = time.perf_counter()
    info_b = w.plan([0, num_pages_active], pages_b, [ps], h_q, h_kv, d, ps, max_num_pages=pool_pages)
    reuse_plan_ms = (time.perf_counter() - t1) * 1e3
    assert w.last_plan_reused_graph, "Expected metadata-only GraphExec reuse when only page IDs changed!"
    assert info_b.num_segments == info_a.num_segments
    assert info_b.total_mme_ops == info_a.total_mme_ops
    assert info_b.total_tpc_ops == info_a.total_tpc_ops
    out.fill_u32(0x7FC27FC2)
    got_b = w.run(q, (kc, vc), out=out).to_numpy_f32()
    assert_close_f64(got_b, np.full((1, h_q, d), 6.0), atol=1e-2, label="metadata reuse page B")

    # 3. Switch back to mixed pages (first 128 from A=2.0, next 128 from B=6.0 -> mean 4.0!)
    pages_mix = list(range(0, 128)) + list(range(256, 384))
    w.plan([0, num_pages_active], pages_mix, [ps], h_q, h_kv, d, ps, max_num_pages=pool_pages)
    assert w.last_plan_reused_graph
    got_mix = w.run(q, (kc, vc), out=out).to_numpy_f32()
    assert_close_f64(got_mix, np.full((1, h_q, d), 4.0), atol=1e-2, label="metadata reuse mixed A+B")

    # Measure steady-state metadata-only re-plan latency (alternating pages_a / pages_b)
    n_replan = 16
    t_ss = time.perf_counter()
    for i in range(n_replan):
        w.plan(
            [0, num_pages_active],
            pages_a if (i & 1) == 0 else pages_b,
            [ps],
            h_q, h_kv, d, ps,
            max_num_pages=pool_pages,
        )
        assert w.last_plan_reused_graph
    steady_reuse_ms = (time.perf_counter() - t_ss) * 1e3 / n_replan

    # 4. Structural change (shorter kv_len: 16 pages instead of 256) triggers clean rebuild!
    w.plan([0, 16], pages_b[:16], [ps], h_q, h_kv, d, ps, max_num_pages=pool_pages)
    assert not w.last_plan_reused_graph
    got_short = w.run(q, (kc, vc), out=out).to_numpy_f32()
    assert_close_f64(got_short, np.full((1, h_q, d), 6.0), atol=1e-2, label="structural rebuild short kv")
    print(
        f"  [plan reuse B=1 kv=4096] first_plan={first_plan_ms:.3f}ms, "
        f"first_reuse={reuse_plan_ms:.3f}ms, steady_reuse={steady_reuse_ms:.3f}ms"
    )
    w.end_forward()


def test_shared_context_borrow_and_composable_outer_graph_capture(gaudi_ctx: fig.GaudiContext):
    """Real Mod 2 verification of:
    1. Shared native context via GaudiContext.borrow() and from_native_handle()
    2. Composable outer single-graph capture combining rms_norm + gemm + wrapper.record() + residual_add
    3. Exact Eager vs Graph bit parity (0 bit diffs), 1 host submit vs 4, immediate readback
    4. Metadata-only page update replayed cleanly by the SAME outer GaudiGraph
    5. Late-bound distinct-PatchParam alias rejection + clean recovery
    6. Multi-segment (16K) plan rejection inside single-graph record() with clean rollback.
    """
    rng = np.random.default_rng(2026)
    ctx_b = fig.GaudiContext.borrow(gaudi_ctx)
    ctx_raw = fig.GaudiContext.from_native_handle(gaudi_ctx.native_handle)
    ctx_grt = fig.GaudiContext.from_grt_handle(gaudi_ctx.grt_handle)
    assert gaudi_ctx.grt_handle != 0
    assert ctx_b.context_id == gaudi_ctx.context_id == ctx_raw.context_id == ctx_grt.context_id
    assert gaudi_ctx.handle_count >= 4

    try:
        seq_q, h_q, h_kv, d, ps = 16, 16, 4, 128, 16
        hidden = h_q * d  # 2048
        num_pages = 16

        x1_h = quantize_bf16_f32(rng.uniform(-0.5, 0.5, size=(seq_q, hidden)).astype(np.float32))
        x2_h = quantize_bf16_f32(rng.uniform(-0.5, 0.5, size=(seq_q, hidden)).astype(np.float32))
        gamma_h = quantize_bf16_f32(rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32))
        wq_h = quantize_bf16_f32((rng.normal(0.0, 0.03, size=(hidden, hidden))).astype(np.float32))
        k_h = quantize_bf16_f32(rng.uniform(-0.4, 0.4, size=(num_pages, ps, h_kv, d)).astype(np.float32))
        v_h = quantize_bf16_f32(rng.uniform(-0.4, 0.4, size=(num_pages, ps, h_kv, d)).astype(np.float32))

        # Mix allocations across gaudi_ctx and borrowed ctx_b to prove zero-copy shared context!
        x1 = gaudi_ctx.from_float32(x1_h, dtype="bfloat16")
        x2 = ctx_b.from_float32(x2_h, dtype="bfloat16")
        gamma = ctx_b.from_float32(gamma_h, dtype="bfloat16")
        wq = gaudi_ctx.from_float32(wq_h, dtype="bfloat16")
        kc = gaudi_ctx.from_float32(k_h, dtype="bfloat16")
        vc = ctx_b.from_float32(v_h, dtype="bfloat16")

        ws = gaudi_ctx.empty((2 * 1024 * 1024,), dtype="uint8")
        x_norm = gaudi_ctx.empty((seq_q, hidden), dtype="bfloat16")
        q_buf = ctx_b.empty((seq_q, hidden), dtype="bfloat16")
        attn_out = gaudi_ctx.empty((seq_q, hidden), dtype="bfloat16")
        y_eager = gaudi_ctx.empty((seq_q, hidden), dtype="bfloat16")
        y_graph = ctx_b.empty((seq_q, hidden), dtype="bfloat16")

        pages_1 = [0, 3, 5, 7]  # kv_len = 64
        pages_2 = [1, 4, 6, 8]  # kv_len = 64 (same topology, different physical pages!)
        w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        info = w.plan([0, seq_q], [0, 4], pages_1, [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)
        assert info.num_segments == 1

        # 1. Run op-by-op Eager on x1 (counts 4 host submissions)
        sub0 = gaudi_ctx.last_submit_seq
        fig.rms_norm(x1, gamma, x_norm, eps=1e-6)
        fig.gemm(x_norm, wq, q_buf, trans_b=True, ctx=ctx_b)
        w.run(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
        fig.residual_add(attn_out, x1, y_eager)
        eager_submits = gaudi_ctx.last_submit_seq - sub0
        assert eager_submits == 4
        eager_x1_u16 = y_eager.to_numpy_u16()

        # 2. Capture the EXACT same 4-op pipeline into ONE outer GaudiGraph!
        with gaudi_ctx.graph() as g:
            p_x = g.param_addr(x1)
            p_y = g.param_addr(y_graph)
            fig.rms_norm(p_x, gamma, x_norm, eps=1e-6)
            fig.gemm(x_norm, wq, q_buf, trans_b=True, ctx=ctx_b)
            w.record(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
            fig.residual_add(attn_out, p_x, p_y)

        assert g.stats.num_mme_ops >= 3
        assert g.stats.num_tpc_ops >= 4
        assert g.stats.peak_capture_sram_bytes >= info.max_sram_bytes

        # 3. Replay on x1 via borrowed ctx_b: ONE host submit, immediate readback (0 manual sync), 0 bit diffs!
        y_graph.fill_u32(0x7FC17FC1)
        sub1 = ctx_b.last_submit_seq
        g.launch(ctx=ctx_b)
        assert ctx_b.last_submit_seq - sub1 == 1
        graph_x1_u16 = y_graph.to_numpy_u16()
        assert int(np.sum(graph_x1_u16 != eager_x1_u16)) == 0, "Eager vs Single-Graph bit mismatch on x1!"

        # 4. Hot-patch p_x -> x2 AND metadata-only update page table -> pages_2, replay SAME outer graph!
        epoch_before = w.topology_epoch
        w.plan([0, seq_q], [0, 4], pages_2, [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)
        assert w.last_plan_reused_graph
        assert w.topology_epoch == epoch_before
        fig.rms_norm(x2, gamma, x_norm, eps=1e-6)
        fig.gemm(x_norm, wq, q_buf, trans_b=True)
        w.run(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
        fig.residual_add(attn_out, x2, y_eager)
        eager_x2_u16 = y_eager.to_numpy_u16()

        y_graph.fill_u32(0x7FC27FC2)
        g.set_addr(p_x, x2)
        g.launch()
        graph_x2_u16 = y_graph.to_numpy_u16()
        assert int(np.sum(graph_x2_u16 != eager_x2_u16)) == 0, "Eager vs Single-Graph bit mismatch on x2+pages_2!"

        # 4b. Structural plan() change (8 pages instead of 4 -> kv_len changed) MUST increment
        #     topology_epoch and invalidate future launches of old outer graph `g` BEFORE submitting!
        w.plan([0, seq_q], [0, 8], list(range(8)), [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)
        assert not w.last_plan_reused_graph
        assert w.topology_epoch == epoch_before + 1
        sub_before_stale = gaudi_ctx.last_submit_seq
        with pytest.raises(RuntimeError, match="topology changed"):
            g.launch()
        assert gaudi_ctx.last_submit_seq == sub_before_stale
        g.close()

        # 4c. Recording a fresh outer graph, then closing wrapper & handing workspace to wrapper B,
        #     MUST also invalidate old outer graph BEFORE submitting!
        with gaudi_ctx.graph() as g_handoff:
            w.record(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
        w.end_forward()
        w_other = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        w_other.plan([0, seq_q], [0, 4], pages_1, [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)
        with pytest.raises(RuntimeError, match="destroyed|released"):
            g_handoff.launch()
        g_handoff.close()
        w_other.end_forward()
        # Re-establish `w` for subsequent checks
        w.plan([0, seq_q], [0, 4], pages_2, [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)

        # 5. Late-bound distinct-PatchParam alias rejection inside outer GaudiGraph + clean recovery!
        with gaudi_ctx.graph() as g_alias:
            pq = g_alias.param_addr(q_buf.view(seq_q, h_q, d))
            po = g_alias.param_addr(attn_out.view(seq_q, h_q, d))
            w.record(pq, (kc, vc), out=po)
        # 5b. Zero-offset slice capacity guard (both Python & C++ native checked rebind) + prior binding preserved!
        pq_zero_slice = pq.slice(0, (1, 1, 16), "bfloat16")  # 32 B slice at offset 0 of 64 KiB slot
        small_buf = gaudi_ctx.empty((1, 1, 16), dtype="bfloat16")
        assert pq_zero_slice.patch_offset == 0 and not pq_zero_slice.is_base
        assert g_alias.slot_required_bytes(pq) == q_buf.nbytes
        with pytest.raises(ValueError, match="root PatchParam"):
            g_alias.set_addr(pq_zero_slice, small_buf)
        with pytest.raises(ValueError, match="too small"):
            g_alias.set_addr(pq, small_buf)
        # Also verify raw C ABI `fig_graph_set_addr` enforces capacity directly on managed buffers!
        rc_small = fig._capi.get_lib().fig_graph_set_addr(
            g_alias._handle, pq._c_addr, small_buf.data_ptr()
        )
        assert rc_small == fig._capi.FIG_ERR_INVALID_ARG
        # Original valid binding MUST still launch cleanly after failed rebind attempts!
        g_alias.launch()
        assert np.all(np.isfinite(attn_out.to_numpy_f32()))

        # Bind distinct PatchParams to the SAME buffer -> L0 alias guard MUST reject at launch()!
        g_alias.set_addr(po, q_buf.view(seq_q, h_q, d))
        with pytest.raises((ValueError, RuntimeError)):
            g_alias.launch()
        # Re-bind to disjoint buffer -> cleanly recovers and matches Eager!
        g_alias.set_addr(po, attn_out.view(seq_q, h_q, d))
        g_alias.launch()
        got_rec = attn_out.to_numpy_f32()
        assert np.all(np.isfinite(got_rec))
        g_alias.close()
        w.end_forward()

        # 5c. Cross-frontend native capture + sequential A/B launches with external owner pins!
        #     Simulates a C++ frontend (e.g. torch-gaudirt) starting/ending capture on the shared
        #     native handle while Python emits ops and binds/drops external objects mid-flight.
        import ctypes
        import weakref

        lib = fig._capi.get_lib()
        a_h = quantize_bf16_f32(np.full((8, 16), 1.5, dtype=np.float32))
        b_h = quantize_bf16_f32(np.full((8, 16), -2.0, dtype=np.float32))
        w_h = quantize_bf16_f32(np.eye(16, dtype=np.float32))
        a_dev = gaudi_ctx.from_float32(a_h, dtype="bfloat16")
        b_dev = gaudi_ctx.from_float32(b_h, dtype="bfloat16")
        w_dev = gaudi_ctx.from_float32(w_h, dtype="bfloat16")
        out_a = gaudi_ctx.empty((8, 16), dtype="bfloat16")
        out_b = gaudi_ctx.empty((8, 16), dtype="bfloat16")

        class ExtView:
            def __init__(self, backing: fig.DeviceTensor):
                self._backing = backing
                self.shape = backing.shape
                self.dtype = backing.dtype
                self.device = backing.device

            def data_ptr(self) -> int:
                return self._backing.data_ptr()

            def is_contiguous(self) -> bool:
                return True

        ext_w = ExtView(w_dev)
        ext_a = ExtView(a_dev)
        ext_b = ExtView(b_dev)
        ref_w = weakref.ref(ext_w)
        ref_a = weakref.ref(ext_a)
        ref_b = weakref.ref(ext_b)

        # Native C API starts capture directly (Python GaudiGraph.__enter__ NEVER called!)
        fig._capi.check_status(lib.fig_capture_begin(gaudi_ctx.handle))
        assert gaudi_ctx.is_capturing and gaudi_ctx.capture_id > 0
        c_pa = fig._capi.FigAddr()
        c_po = fig._capi.FigAddr()
        fig._capi.check_status(lib.fig_capture_param_addr(gaudi_ctx.handle, 0, ctypes.byref(c_pa)))
        fig._capi.check_status(lib.fig_capture_param_addr(gaudi_ctx.handle, 0, ctypes.byref(c_po)))
        pa = fig.PatchParam(ctx_b, c_pa, shape=(8, 16), dtype="bfloat16", nbytes=256, is_root=True)
        po = fig.PatchParam(ctx_b, c_po, shape=(8, 16), dtype="bfloat16", nbytes=256, is_root=True)
        # Python emits op on borrowed ctx_b using external ext_w -> C++ pins ext_w to active capture!
        fig.gemm(pa, ext_w, po, ctx=ctx_b)
        c_graph = ctypes.c_void_p()
        fig._capi.check_status(lib.fig_capture_end(gaudi_ctx.handle, ctypes.byref(c_graph)))
        del ext_w
        gc.collect()
        assert ref_w() is not None, "External weight dropped while native-captured graph is live!"

        # Wrap compiled native handle temporarily via checked rebind + consecutive launches A then B
        g_nat = fig.GaudiGraph(gaudi_ctx)
        g_nat._handle = c_graph
        g_nat.set_addr(pa, ext_a)
        g_nat.set_addr(po, out_a)
        g_nat.launch(ctx=ctx_b)
        g_nat.set_addr(pa, ext_b)
        g_nat.set_addr(po, out_b)
        g_nat.launch(ctx=ctx_b)
        del ext_a
        del ext_b
        gc.collect()
        assert_close_f64(out_a.to_numpy_f32(), a_h, atol=1e-2, label="cross-frontend launch A")
        assert_close_f64(out_b.to_numpy_f32(), b_h, atol=1e-2, label="cross-frontend launch B")
        g_nat.close()
        gaudi_ctx.synchronize()
        gc.collect()
        assert ref_w() is None and ref_a() is None and ref_b() is None

        # 5d. Composable append_paged_kv_cache_with_slots with PatchParam inside outer capture!
        kc_p = gaudi_ctx.zeros((2, 16, h_kv, d), dtype="bfloat16")
        vc_p = gaudi_ctx.zeros((2, 16, h_kv, d), dtype="bfloat16")
        ks_p = gaudi_ctx.from_float32(np.full((4, h_kv, d), 3.25, dtype=np.float32), dtype="bfloat16")
        vs_p = gaudi_ctx.from_float32(np.full((4, h_kv, d), -2.25, dtype=np.float32), dtype="bfloat16")
        sl_p = gaudi_ctx.from_int32([16, 17, 18, 19])
        with gaudi_ctx.graph() as g_app:
            pk_s = g_app.param_addr(ks_p)
            pv_s = g_app.param_addr(vs_p)
            fig.append_paged_kv_cache_with_slots(pk_s, pv_s, sl_p, (kc_p, vc_p), kv_layout="NHD")
        g_app.launch()
        assert_close_f64(kc_p.to_numpy_f32()[1, :4], np.full((4, h_kv, d), 3.25), atol=1e-3, label="captured append K")
        assert_close_f64(vc_p.to_numpy_f32()[1, :4], np.full((4, h_kv, d), -2.25), atol=1e-3, label="captured append V")
        g_app.close()

        # 6. Multi-segment (16K, 3 segments) plan MUST raise NotImplementedError on record() and roll back!
        s16k, ps16 = 16384, 64
        np16 = s16k // ps16
        w16 = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        info16 = w16.plan([0, s16k], [0, np16], list(range(np16)), [ps16], 16, 4, 128, ps16, causal=True)
        assert info16.num_segments > 1
        with pytest.raises(NotImplementedError, match="multi-segment"):
            with gaudi_ctx.graph() as g16:
                pq16 = g16.param_addr()
                pk16 = g16.param_addr()
                pv16 = g16.param_addr()
                po16 = g16.param_addr()
                w16.record(pq16, (pk16, pv16), out=po16)
        assert not gaudi_ctx.is_capturing
        w16.end_forward()
    finally:
        ctx_grt.close()
        ctx_raw.close()
        ctx_b.close()
        assert gaudi_ctx.handle_count >= 1
        assert gaudi_ctx.hbm_peak_bytes > 0


def test_moe_block_single_point_workspace_capacity_guards(gaudi_ctx: fig.GaudiContext):
    """Real Mod 2 verification that fig_moe_block validates HBM workspace capacity in C++
    against its single aligned remaining-SRAM plan BEFORE emitting/launching any op:
      - missing workspace -> rejected (0 submits, NaN sentinel intact)
      - 1 byte short fixed tensor in Eager & Capture -> rejected before launch/record
      - 1 byte short shaped PatchParam -> rejected before record
      - 1 byte short rebind on unshaped PatchParam -> rejected at set_addr()
      - exact required workspace -> Eager & GraphExec succeed with 0 bit diffs.
    """
    t_len, h_dim, i_dim, n_exp, top_k = 4096, 512, 256, 16, 8
    plan = fig.moe_plan(
        t_len, h_dim, i_dim, n_exp, top_k,
        quant_mode="bf16", sram_capacity_bytes=gaudi_ctx.sram_capacity,
    )
    assert not plan.fits_in_sram and plan.workspace_bytes > 0

    x = gaudi_ctx.zeros((t_len, h_dim), dtype="bfloat16")
    wr = gaudi_ctx.zeros((n_exp, h_dim), dtype="bfloat16")
    w13 = gaudi_ctx.zeros((n_exp, h_dim, 2 * i_dim), dtype="bfloat16")
    w2 = gaudi_ctx.zeros((n_exp, i_dim, h_dim), dtype="bfloat16")
    out = gaudi_ctx.empty((t_len, h_dim), dtype="bfloat16")
    ws_full = gaudi_ctx.empty((plan.workspace_bytes,), dtype="uint8")
    ws_short = ws_full.byte_slice(0, plan.workspace_bytes - 1, "uint8")

    out.fill_u32(0x7FC07FC0)
    sub0 = gaudi_ctx.last_submit_seq

    # 1. Missing workspace in Eager -> rejected before launch
    with pytest.raises(ValueError, match="requires explicit hbm_workspace"):
        fig.moe_block(x, wr, w13, w2, out, top_k=top_k, quant_mode="bf16")
    assert gaudi_ctx.last_submit_seq == sub0

    # 2. 1-byte-short fixed workspace in Eager -> rejected before launch
    with pytest.raises(ValueError, match="hbm_workspace too small"):
        fig.moe_block(x, wr, w13, w2, out, top_k=top_k, hbm_workspace=ws_short, quant_mode="bf16")
    assert gaudi_ctx.last_submit_seq == sub0
    assert int(np.sum(out.to_numpy_u16() != 0x7FC0)) == 0

    # 3. 1-byte-short fixed workspace & shaped PatchParam in Capture -> rejected before recording any op
    with pytest.raises(ValueError, match="hbm_workspace too small"):
        with gaudi_ctx.graph():
            fig.moe_block(x, wr, w13, w2, out, top_k=top_k, hbm_workspace=ws_short, quant_mode="bf16")
    assert not gaudi_ctx.is_capturing

    with pytest.raises(ValueError, match="hbm_workspace too small"):
        with gaudi_ctx.graph() as g_bad:
            p_ws_bad = g_bad.param_addr(ws_short)
            fig.moe_block(x, wr, w13, w2, out, top_k=top_k, hbm_workspace=p_ws_bad, quant_mode="bf16")
    assert not gaudi_ctx.is_capturing

    # 4. Unshaped PatchParam records cleanly; rebinding 1-byte-short buffer MUST fail at set_addr()
    with gaudi_ctx.graph() as g_ok:
        p_ws = g_ok.param_addr()
        fig.moe_block(x, wr, w13, w2, out, top_k=top_k, hbm_workspace=p_ws, quant_mode="bf16")
    with pytest.raises(ValueError):
        g_ok.set_addr(p_ws, ws_short)

    # 5. Exact required workspace succeeds in both Eager and GraphExec with 0 bit diffs!
    fig.moe_block(x, wr, w13, w2, out, top_k=top_k, hbm_workspace=ws_full, quant_mode="bf16")
    eager_u16 = out.to_numpy_u16()
    assert np.all(np.isfinite(out.to_numpy_f32()))

    out.fill_u32(0x7FC07FC0)
    g_ok.set_addr(p_ws, ws_full)
    g_ok.launch()
    graph_u16 = out.to_numpy_u16()
    assert int(np.sum(graph_u16 != eager_u16)) == 0
    g_ok.close()


def run_mod2_benchmark() -> None:
    """Real Mod 2 end-to-end plan()/run() latency & SRAM watermark benchmark."""
    with fig.GaudiContext(module_id=MODULE_ID) as ctx:
        ws = ctx.empty((8 * 1024 * 1024,), dtype="uint8")
        print(f"\n=== FlashInferGaudi Mod 2 Benchmark (module={MODULE_ID}, SRAM={ctx.sram_capacity / (1024**2):.1f} MiB) ===")

        # 1. Decode sweep (Qwen3-30B-A3B geometry: H_q=32, H_kv=4, D=128)
        for bs, kv_len in [(1, 1024), (1, 4096), (8, 1024), (16, 1024)]:
            h_q, h_kv, d, ps = 32, 4, 128, 16
            np_req = kv_len // ps
            num_pages = bs * np_req
            indptr = [i * np_req for i in range(bs + 1)]
            indices = list(range(num_pages))
            last_len = [ps] * bs
            q = ctx.zeros((bs, h_q, d), dtype="bfloat16")
            kc = ctx.zeros((num_pages, ps, h_kv, d), dtype="bfloat16")
            vc = ctx.zeros((num_pages, ps, h_kv, d), dtype="bfloat16")
            out = ctx.empty((bs, h_q, d), dtype="bfloat16")
            w = fig.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
            t0 = time.perf_counter()
            info = w.plan(indptr, indices, last_len, h_q, h_kv, d, ps)
            plan_ms = (time.perf_counter() - t0) * 1e3
            for _ in range(5):
                w.run(q, (kc, vc), out=out)
            ctx.synchronize()
            t_single0 = time.perf_counter()
            for _ in range(16):
                w.run(q, (kc, vc), out=out)
                ctx.synchronize()
            single_us = (time.perf_counter() - t_single0) * 1e6 / 16
            iters = 32
            t1 = time.perf_counter()
            for _ in range(iters):
                w.run(q, (kc, vc), out=out)
            submit_us = (time.perf_counter() - t1) * 1e6 / iters
            ctx.synchronize()
            e2e_us = (time.perf_counter() - t1) * 1e6 / iters
            print(
                f"  Decode  B={bs:2d} kv={kv_len:4d} (G=8,D=128) | tile=({info.tile_q},{info.tile_k:4d}) | "
                f"segs={info.num_segments} | SRAM={info.max_sram_bytes/(1024**2):5.2f}M | "
                f"plan={plan_ms:5.2f}ms | host_submit={submit_us:5.1f}us | "
                f"single_e2e={single_us:6.1f}us | amort_e2e={e2e_us:6.1f}us"
            )
            w.end_forward()

        # 2. Prefill sweep (8K & 16K paged causal, H_q=16, H_kv=4, D=128)
        for s in (2048, 8192, 16384):
            h_q, h_kv, d, ps = 16, 4, 128, 64
            num_pages = s // ps
            q = ctx.zeros((s, h_q, d), dtype="bfloat16")
            kc = ctx.zeros((num_pages, ps, h_kv, d), dtype="bfloat16")
            vc = ctx.zeros((num_pages, ps, h_kv, d), dtype="bfloat16")
            out = ctx.empty((s, h_q, d), dtype="bfloat16")
            w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
            t0 = time.perf_counter()
            info = w.plan([0, s], [0, num_pages], list(range(num_pages)), [ps], h_q, h_kv, d, ps, causal=True)
            plan_ms = (time.perf_counter() - t0) * 1e3
            w.run(q, (kc, vc), out=out)
            ctx.synchronize()
            iters = 6 if s <= 8192 else 4
            t1 = time.perf_counter()
            for _ in range(iters):
                w.run(q, (kc, vc), out=out)
            ctx.synchronize()
            e2e_ms = (time.perf_counter() - t1) * 1e3 / iters
            flops = 2.0 * h_q * s * s * d  # causal 4*H*S^2*D / 2
            tflops = flops / (e2e_ms * 1e-3) / 1e12
            print(
                f"  Prefill S={s:5d} paged (G=4,D=128)  | tile=({info.tile_q:3d},{info.tile_k:3d}) | "
                f"segs={info.num_segments} | SRAM={info.max_sram_bytes/(1024**2):5.2f}M | "
                f"plan={plan_ms:5.2f}ms | layer_e2e={e2e_ms:6.2f}ms ({tflops:4.1f}T)"
            )
            w.end_forward()


if __name__ == "__main__":
    run_mod2_benchmark()
