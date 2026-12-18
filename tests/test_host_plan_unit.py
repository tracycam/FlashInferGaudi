# SPDX-License-Identifier: Apache-2.0
"""Pure-host unit tests for FlashInferGaudi (zero Gaudi hardware / SDK required)."""

from __future__ import annotations

import ctypes
import gc
import math
import struct
from types import SimpleNamespace
import warnings
import weakref

import pytest

import flashinfer_gaudi as fig
from flashinfer_gaudi import _capi
from flashinfer_gaudi.device import (
    DeviceTensor,
    GaudiContext,
    bf16_u16_bytes_to_float32_list,
    extract_device_view,
    float32_to_bf16_u16_bytes,
)


def test_host_plan_nhd_and_hnd_gather_indices_exact():
    # Two heterogeneous requests: req0 (q=1, kv=35 -> 3 pages), req1 (q=12, kv=140 -> 9 pages)
    page_size = 16
    h_q, h_kv, d = 16, 4, 128
    qo_indptr = [0, 1, 13]
    kv_indptr = [0, 3, 12]
    kv_indices = [7, 2, 11, 5, 0, 9, 1, 8, 3, 4, 10, 6]
    last_page_len = [3, 12]  # req0: 2*16+3=35, req1: 8*16+12=140

    info_nhd, g_nhd, q_off_nhd = fig.plan_batch_paged_host(
        qo_indptr, kv_indptr, kv_indices, last_page_len,
        h_q, h_kv, d, page_size, kv_layout="NHD", causal=True, tile_q=64, tile_k=128,
    )
    info_hnd, g_hnd, q_off_hnd = fig.plan_batch_paged_host(
        qo_indptr, kv_indptr, kv_indices, last_page_len,
        h_q, h_kv, d, page_size, kv_layout="HND", causal=True, tile_q=64, tile_k=128,
    )

    assert info_nhd.num_requests == 2
    assert info_nhd.total_q_tokens == 13
    assert info_nhd.required_num_pages == 12  # max(kv_indices) + 1 = 11 + 1
    assert info_nhd.kv_layout == "NHD"
    assert info_hnd.kv_layout == "HND"
    assert q_off_nhd == [0, 1]
    assert q_off_hnd == [0, 1]
    assert info_nhd.gather_index_count == info_hnd.gather_index_count
    assert info_nhd.gather_index_bytes == info_nhd.gather_index_count * 4
    # req0: 1 KV tile (128), req1: 2 KV tiles (256) -> total = (1 + 2) * 4 * 128 = 1536
    assert info_nhd.gather_index_count == 3 * h_kv * 128

    # Verify exact NHD and HND indices for req0 (tile 0: kv_len=35, pages=[7,2,11])
    for h in range(h_kv):
        # k_pos = 0 -> page 7, off 0
        assert g_nhd[h * 128 + 0] == (7 * page_size + 0) * h_kv + h
        assert g_hnd[h * 128 + 0] == (7 * h_kv + h) * page_size + 0
        # k_pos = 19 -> page 2, off 3
        assert g_nhd[h * 128 + 19] == (2 * page_size + 3) * h_kv + h
        assert g_hnd[h * 128 + 19] == (2 * h_kv + h) * page_size + 3
        # k_pos = 34 (last valid) -> page 11, off 2
        assert g_nhd[h * 128 + 34] == (11 * page_size + 2) * h_kv + h
        assert g_hnd[h * 128 + 34] == (11 * h_kv + h) * page_size + 2
        # k_pos = 35 (padding >= kv_len) -> safely aliases page_table[0]=7, off=0
        assert g_nhd[h * 128 + 35] == (7 * page_size + 0) * h_kv + h
        assert g_hnd[h * 128 + 35] == (7 * h_kv + h) * page_size + 0

    # Verify explicit max_num_pages override
    info_big, _, _ = fig.plan_batch_paged_host(
        qo_indptr, kv_indptr, kv_indices, last_page_len,
        h_q, h_kv, d, page_size, kv_layout="HND", max_num_pages=64,
    )
    assert info_big.required_num_pages == 64


def test_host_plan_window_left_tile_skipping_and_causal_guard():
    # Single decode req with kv_len=1024 (8 tiles of 128):
    # window_left=-1 visits all 8 KV tiles; window_left=0 visits only 1 KV tile!
    page_size = 16
    pages = list(range(64))
    info_full, _, _ = fig.plan_batch_paged_host(
        [0, 1], [0, 64], pages, [16], 16, 4, 128, page_size,
        causal=True, window_left=-1, tile_q=1, tile_k=128,
    )
    info_w0, _, _ = fig.plan_batch_paged_host(
        [0, 1], [0, 64], pages, [16], 16, 4, 128, page_size,
        causal=True, window_left=0, tile_q=1, tile_k=128,
    )
    info_w127, _, _ = fig.plan_batch_paged_host(
        [0, 1], [0, 64], pages, [16], 16, 4, 128, page_size,
        causal=True, window_left=127, tile_q=1, tile_k=128,
    )
    assert info_w0.total_tpc_ops < info_full.total_tpc_ops
    assert info_w0.total_mme_ops == 2  # single KV tile: 1 QK^T + 1 PV
    assert info_w127.total_mme_ops == 2  # last 128 tokens live inside tile 7 alone
    assert info_full.total_mme_ops == 16  # 8 KV tiles * 2

    # window_left >= 0 with causal=False must fail fast (zero silent semantic drift)
    with pytest.raises(ValueError, match="causal=True"):
        fig.plan_batch_paged_host(
            [0, 1], [0, 64], pages, [16], 16, 4, 128, page_size,
            causal=False, window_left=63,
        )


def test_host_plan_auto_tile_selection():
    # 1. Decode: auto-scales tile_k to match kv_len without over-padding or exceeding budget
    p_short, _, _ = fig.plan_batch_paged_host(
        [0, 1], [0, 4], [0, 1, 2, 3], [16], 32, 4, 128, 16,
    )
    assert (p_short.tile_q, p_short.tile_k) == (1, 128)

    p_long_dec, _, _ = fig.plan_batch_paged_host(
        [0, 1], [0, 256], list(range(256)), [16], 32, 4, 128, 16,
    )
    assert (p_long_dec.tile_q, p_long_dec.tile_k) == (1, 1024)
    assert p_long_dec.max_sram_bytes <= 48 * 1024 * 1024

    # 2. 8K prefill: auto-selects 512x512 fitting inside 48 MiB SRAM
    p_8k, _, _ = fig.plan_batch_paged_host(
        [0, 8192], [0, 128], list(range(128)), [64], 16, 4, 128, 64, causal=True,
    )
    assert (p_8k.tile_q, p_8k.tile_k) == (512, 512)
    assert p_8k.max_sram_bytes <= 48 * 1024 * 1024

    # 3. Wide GQA (G=32, D=256, kv=1024): 512x512 needs >80 MiB/group, so auto-picker shrinks cleanly
    p_wide, _, _ = fig.plan_batch_paged_host(
        [0, 512], [0, 64], list(range(64)), [16], 64, 2, 256, 16, causal=True,
    )
    assert p_wide.max_sram_bytes <= 48 * 1024 * 1024
    assert p_wide.tile_q <= 256 or p_wide.tile_k <= 256

    # 4. Explicit uncompilable tiles (>1023 TPC ops per unit) fail fast via L2 single-source budget!
    pages_40k = list(range(40960 // 64))
    with pytest.raises(ValueError, match="Virtual SOB budget"):
        fig.plan_batch_paged_host(
            [0, 1], [0, len(pages_40k)], pages_40k, [64], 16, 4, 128, 64,
            causal=True, tile_q=1, tile_k=128,
        )


def test_host_defaults_causal_false_and_sm_scale_semantics():
    # Upstream FlashInfer BatchPrefill default is causal=False:
    # q_len=30 > kv_len=24 is legal under default causal=False, rejected when causal=True.
    p_def, _, _ = fig.plan_batch_paged_host(
        [0, 30], [0, 2], [3, 1], [8], 16, 4, 128, 16,
    )
    assert p_def.total_q_tokens == 30
    assert math.isclose(p_def.effective_sm_scale, 1.0 / math.sqrt(128.0), rel_tol=1e-6)

    # For q_len=256, kv_len=512, tile_q=128, tile_k=128:
    # causal=False visits all 4 KV tiles for both Q tiles (2*4*2=16 MME ops);
    # causal=True skips tile 3 for Q tile 0 (only 3+4=7 KV tiles -> 14 MME ops).
    pages = list(range(32))
    p_nc, _, _ = fig.plan_batch_paged_host(
        [0, 256], [0, 32], pages, [16], 16, 4, 128, 16, tile_q=128, tile_k=128,
    )
    p_c, _, _ = fig.plan_batch_paged_host(
        [0, 256], [0, 32], pages, [16], 16, 4, 128, 16, causal=True, tile_q=128, tile_k=128,
    )
    assert p_nc.total_mme_ops == 16 and p_c.total_mme_ops == 14

    # Explicit sm_scale=0.0 MUST stay 0.0 (not fallback to 1/sqrt(D)); negative must fail.
    p_zero, _, _ = fig.plan_batch_paged_host(
        [0, 4], [0, 2], [0, 1], [8], 16, 4, 128, 16, sm_scale=0.0,
    )
    assert p_zero.effective_sm_scale == 0.0
    p_custom, _, _ = fig.plan_batch_paged_host(
        [0, 4], [0, 2], [0, 1], [8], 16, 4, 128, 16, sm_scale=0.25,
    )
    assert math.isclose(p_custom.effective_sm_scale, 0.25, rel_tol=1e-6)
    with pytest.raises(ValueError, match="sm_scale"):
        fig.plan_batch_paged_host(
            [0, 4], [0, 2], [0, 1], [8], 16, 4, 128, 16, sm_scale=-0.1,
        )


def test_get_batch_indices_positions_and_append_slots():
    # Batch of 3 requests:
    # req0: append 1 token (post seq_len=35 -> pos 34)
    # req1: append 3 tokens (post seq_len=20 -> pos 17, 18, 19)
    # req2: append 2 tokens (post seq_len=16 -> pos 14, 15)
    append_indptr = [0, 1, 4, 6]
    seq_lens = [35, 20, 16]
    bi, pos = fig.get_batch_indices_positions(append_indptr, seq_lens, nnz=6)
    assert bi == [0, 1, 1, 1, 2, 2]
    assert pos == [34, 17, 18, 19, 14, 15]

    page_size = 16
    num_kv_heads = 4
    kv_indptr = [0, 3, 5, 6]
    kv_indices = [7, 2, 11, 5, 9, 4]
    kv_last_page_len = [3, 4, 16]

    slots_nhd = fig.build_append_slots(
        bi, pos, kv_indptr, kv_indices, kv_last_page_len,
        page_size=page_size, num_kv_heads=num_kv_heads, max_num_pages=16, kv_layout="NHD",
    )
    slots_hnd = fig.build_append_slots(
        bi, pos, kv_indptr, kv_indices, kv_last_page_len,
        page_size=page_size, num_kv_heads=num_kv_heads, max_num_pages=16, kv_layout="HND",
    )
    # req0 pos=34 -> page_idx=2 (phys=11), off=2
    # req1 pos=17,18,19 -> page_idx=1 (phys=9), off=1,2,3
    # req2 pos=14,15 -> page_idx=0 (phys=4), off=14,15
    assert slots_nhd == [11 * 16 + 2, 9 * 16 + 1, 9 * 16 + 2, 9 * 16 + 3, 4 * 16 + 14, 4 * 16 + 15]
    assert slots_hnd == [
        11 * num_kv_heads * 16 + 2,
        9 * num_kv_heads * 16 + 1,
        9 * num_kv_heads * 16 + 2,
        9 * num_kv_heads * 16 + 3,
        4 * num_kv_heads * 16 + 14,
        4 * num_kv_heads * 16 + 15,
    ]


def test_host_fail_fast_validation_guards():
    valid = dict(
        qo_indptr=[0, 4],
        paged_kv_indptr=[0, 2],
        paged_kv_indices=[3, 1],
        paged_kv_last_page_len=[8],
        num_qo_heads=16,
        num_kv_heads=4,
        head_dim=128,
        page_size=16,
    )
    # Non-zero start
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "qo_indptr": [1, 5]})
    # Empty request q_len == 0
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "qo_indptr": [0, 0]})
    # Non-monotonic kv_indptr
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "paged_kv_indptr": [0, 0]})
    # last_page_len out of [1, page_size]
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "paged_kv_last_page_len": [0]})
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "paged_kv_last_page_len": [17]})
    # causal with kv_len < q_len (kv_len=16+8=24 < q_len=30)
    with pytest.raises(ValueError, match="kv_len >= q_len"):
        fig.plan_batch_paged_host(**{**valid, "qo_indptr": [0, 30], "causal": True})
    # Negative physical page id
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "paged_kv_indices": [-1, 1]})
    # Physical page >= max_num_pages
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "max_num_pages": 3})
    # Unsupported head_dim
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "head_dim": 96})
    # Unsupported kv_layout / dtype
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "kv_layout": "BAD"})
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "q_data_type": "float16"})
    # Float / bool / overflow in indptr
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "qo_indptr": [0.0, 4.0]})
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "qo_indptr": [False, True]})
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "paged_kv_indices": [1 << 32, 1]})
    # window_left boundary
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "window_left": -2})
    with pytest.raises(ValueError):
        fig.plan_batch_paged_host(**{**valid, "window_left": (1 << 31) - 1})
    # Append slot out-of-range position & page
    with pytest.raises(ValueError):
        fig.build_append_slots([0], [24], [0, 2], [3, 1], [8], 16, 4, 8, "NHD")
    with pytest.raises(ValueError):
        fig.build_append_slots([0], [0], [0, 2], [8, 1], [8], 16, 4, 8, "NHD")


def test_bf16_rne_and_duck_typed_device_view():
    # Check IEEE-754 RNE rounding including ties-to-even, +/-0, +/-Inf, NaN without warnings!
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vals = [0.0, -0.0, 1.0, 1.00390625, 1.01171875, float("inf"), float("-inf"), float("nan")]
        raw = float32_to_bf16_u16_bytes(vals)
        u16s = struct.unpack(f"<{len(vals)}H", raw)
        # 1.00390625 = 1.0 + 0.5 ULP (even LSB -> ties to 1.0 = 0x3F80)
        # 1.01171875 = 1.0078125 + 0.5 ULP (odd LSB -> ties to 1.015625 = 0x3F82)
        assert u16s[0] == 0x0000
        assert u16s[1] == 0x8000
        assert u16s[2] == 0x3F80
        assert u16s[3] == 0x3F80
        assert u16s[4] == 0x3F82
        assert u16s[5] == 0x7F80
        assert u16s[6] == 0xFF80
        assert u16s[7] == 0x7FC0
        rt = bf16_u16_bytes_to_float32_list(raw)
        assert rt[2] == 1.0 and math.isinf(rt[5]) and math.isnan(rt[7])

    class FakeTensor:
        def __init__(
            self,
            ptr: int,
            shape: tuple[int, ...],
            dtype: str,
            contig: bool = True,
            device=None,
            is_cpu: bool = False,
        ):
            self._ptr = ptr
            self.shape = shape
            self.dtype = dtype
            self._contig = contig
            if device is not None:
                self.device = device
            if is_cpu:
                self.is_cpu = True

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return self._contig

    fake_ctx = SimpleNamespace(module_id=2)
    v = extract_device_view(FakeTensor(0x100000, (4, 16, 128), "torch.bfloat16"), "q", expected_ctx=fake_ctx)
    assert v.data_ptr == 0x100000 and v.dtype == "bfloat16" and v.nbytes == 4 * 16 * 128 * 2

    # Valid Gaudi device specifications on matching module_id
    for ok_dev in ("hpu:2", "gaudi:2", "hpu", SimpleNamespace(type="privateuseone", index=2)):
        ok_v = extract_device_view(
            FakeTensor(0x200000, (4, 16, 128), "bfloat16", device=ok_dev), "q", expected_ctx=fake_ctx
        )
        assert ok_v.data_ptr == 0x200000

    # Reject CPU, CUDA, MPS, Meta, and wrong Gaudi card index before any address submission!
    for bad_dev in ("cpu", "cuda:0", "mps", "meta", SimpleNamespace(type="cpu", index=None)):
        with pytest.raises(ValueError, match="unsupported tensor device"):
            extract_device_view(
                FakeTensor(0x100000, (4, 16, 128), "bfloat16", device=bad_dev), "q", expected_ctx=fake_ctx
            )
    with pytest.raises(ValueError, match="CPU tensor"):
        extract_device_view(
            FakeTensor(0x100000, (4, 16, 128), "bfloat16", is_cpu=True), "q", expected_ctx=fake_ctx
        )
    with pytest.raises(ValueError, match="module_id=2"):
        extract_device_view(
            FakeTensor(0x100000, (4, 16, 128), "bfloat16", device="hpu:0"), "q", expected_ctx=fake_ctx
        )
    with pytest.raises(ValueError, match="module_id=2"):
        extract_device_view(
            FakeTensor(0x100000, (4, 16, 128), "bfloat16", device=SimpleNamespace(type="gaudi", index=1)),
            "q",
            expected_ctx=fake_ctx,
        )

    with pytest.raises(ValueError, match="contiguous"):
        extract_device_view(FakeTensor(0x100000, (4, 16, 128), "bfloat16", contig=False), "q")
    with pytest.raises(ValueError, match="null device pointer"):
        extract_device_view(FakeTensor(0, (4, 16, 128), "bfloat16"), "q")


def test_recording_stub_inflight_storage_retention_and_defaults(monkeypatch):
    """Pure-host recording C-ABI stub verifying async tensor/view/external lifetimes & causal=False default."""
    state = {
        "next_addr": 0x10000000,
        "next_handle": 100,
        "bufs": {},          # handle -> (addr, size)
        "freed_handles": [],
        "submit_seq": 0,
        "completed_seq": 0,
        "plan_reqs": [],
        "active_plans": set(),
    }

    class RecordingStubLib:
        def fig_has_device_support(self):
            return 1

        def fig_last_error(self):
            return b"stub error"

        def fig_context_create(self, mod_id, aot, inc, cache, out_ptr):
            out_ptr._obj.value = 1
            return _capi.FIG_OK

        def fig_context_destroy(self, ctx):
            pass

        def fig_context_sync(self, ctx):
            state["completed_seq"] = state["submit_seq"]
            return _capi.FIG_OK

        def fig_context_last_submit_seq(self, ctx):
            return state["submit_seq"]

        def fig_context_poll_completed_seq(self, ctx):
            return state["completed_seq"]

        def fig_context_sram_capacity(self, ctx):
            return 48 * 1024 * 1024

        def fig_buffer_alloc(self, ctx, size, out_ptr):
            sz = int(size.value if hasattr(size, "value") else size)
            h = state["next_handle"]
            state["next_handle"] += 1
            addr = state["next_addr"]
            state["next_addr"] += ((sz + 4095) // 4096) * 4096
            state["bufs"][h] = (addr, sz)
            out_ptr._obj.value = h
            return _capi.FIG_OK

        def fig_buffer_free(self, handle):
            h = int(handle.value if hasattr(handle, "value") else handle)
            state["freed_handles"].append(h)

        def fig_buffer_addr(self, handle):
            h = int(handle.value if hasattr(handle, "value") else handle)
            return state["bufs"][h][0]

        def fig_buffer_size(self, handle):
            h = int(handle.value if hasattr(handle, "value") else handle)
            return state["bufs"][h][1]

        def fig_memset_u32(self, ctx, addr, val, sz):
            return _capi.FIG_OK

        def fig_compiled_plan_create(self, ctx, req_ptr, ws_addr, ws_sz, out_plan, out_summary):
            req = req_ptr._obj
            state["plan_reqs"].append((int(req.causal), int(req.has_sm_scale), float(req.sm_scale)))
            h = state["next_handle"]
            state["next_handle"] += 1
            state["active_plans"].add(h)
            out_plan._obj.value = h
            s = out_summary._obj
            s.num_requests = req.batch_size
            s.total_q_tokens = 2
            s.num_qo_heads = req.num_qo_heads
            s.num_kv_heads = req.num_kv_heads
            s.head_dim = req.head_dim
            s.page_size = req.page_size
            s.required_num_pages = 2
            s.kv_layout = req.kv_layout
            s.tile_q = 2
            s.tile_k = 128
            s.effective_sm_scale = req.sm_scale if req.has_sm_scale else (1.0 / math.sqrt(req.head_dim))
            return _capi.FIG_OK

        def fig_compiled_plan_wait(self, plan):
            return _capi.FIG_OK

        def fig_compiled_plan_destroy(self, plan):
            h = int(plan.value if hasattr(plan, "value") else plan)
            state["active_plans"].discard(h)

        def fig_compiled_plan_run(self, plan, q, k, v, out):
            state["submit_seq"] += 1
            return _capi.FIG_OK

    stub = RecordingStubLib()
    monkeypatch.setattr(_capi, "get_lib", lambda: stub)
    monkeypatch.setattr(_capi, "has_device_support", lambda: True)
    monkeypatch.setattr("flashinfer_gaudi.device.get_lib", lambda: stub)
    monkeypatch.setattr("flashinfer_gaudi.device.has_device_support", lambda: True)
    monkeypatch.setattr("flashinfer_gaudi.paged_attention.get_lib", lambda: stub)

    ctx = GaudiContext(module_id=2)
    ws = ctx.empty((1024 * 1024,), dtype="uint8")
    kc = ctx.empty((2, 16, 4, 128), dtype="bfloat16")
    vc = ctx.empty((2, 16, 4, 128), dtype="bfloat16")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws)

    # Default prefill causal MUST be False (0) and explicit sm_scale=0.0 MUST set has_sm_scale=1!
    info = w.plan([0, 2], [0, 1], [0], [2], 16, 4, 128, 16, sm_scale=0.0)
    assert state["plan_reqs"][-1] == (0, 1, 0.0)
    assert info.effective_sm_scale == 0.0

    # 1. Dropping the last Python reference to Q right after async run() MUST NOT free its HBM buffer!
    q_tmp = ctx.empty((2, 16, 128), dtype="bfloat16")
    q_handle = int(q_tmp._storage.buf.value)
    out = w.run(q_tmp, (kc, vc))
    del q_tmp
    gc.collect()
    assert q_handle not in state["freed_handles"], "In-flight Q was freed prematurely on del!"

    # 2. Explicit q2.free() right after async run() invalidates Python handle but DEFERS fig_buffer_free!
    q2 = ctx.empty((2, 16, 128), dtype="bfloat16")
    q2_view = q2.view(2, 16, 128)
    q2_handle = int(q2._storage.buf.value)
    w.run(q2_view, (kc, vc), out=out)
    q2.free()
    with pytest.raises(RuntimeError, match="freed"):
        q2_view.data_ptr()
    assert q2_handle not in state["freed_handles"], "Explicit free() bypassed in-flight deferral!"

    # 3. External Python tensor passed to async run() stays alive until completion!
    class ExtTensor:
        def __init__(self, ptr: int):
            self._ptr = ptr
            self.shape = (2, 16, 128)
            self.dtype = "bfloat16"
            self.device = "gaudi:2"

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return True

    ext_q = ExtTensor(0x90000000)
    ext_ref = weakref.ref(ext_q)
    w.run(ext_q, (kc, vc), out=out)
    del ext_q
    gc.collect()
    assert ext_ref() is not None, "External tensor was GC'd before async run() completed!"

    # 4. Once hardware completion advances via synchronize(), ALL retired buffers & external refs release!
    ctx.synchronize()
    gc.collect()
    assert q_handle in state["freed_handles"]
    assert q2_handle in state["freed_handles"]
    assert ext_ref() is None
    w.end_forward()
    ctx.close()


def test_host_delta_rule_wy_plan_query():
    # Real Qwen3-Next linear-attention geometry:
    # H_k=16, H_v=48 (GQA=3), K=V=128, FP32 state, single-sequence T=512 and T=4096.
    p512 = fig.delta_rule_wy_plan(
        num_k_heads=16,
        num_v_heads=48,
        head_k_dim=128,
        head_v_dim=128,
        num_slots=4,
        num_tokens=512,
        batch_size=1,
    )
    assert p512.gqa_ratio == 3
    assert p512.num_chunks == 8
    assert p512.use_mme_scan is True
    assert p512.fits_graph_budget is True
    assert 0 < p512.sram_workspace_bytes <= 48 * 1024 * 1024

    p4k = fig.delta_rule_wy_plan(
        num_k_heads=16,
        num_v_heads=48,
        head_k_dim=128,
        head_v_dim=128,
        num_slots=4,
        num_tokens=4096,
        batch_size=1,
    )
    assert p4k.use_mme_scan is True
    assert p4k.fits_graph_budget is True
    assert p4k.sram_workspace_bytes <= 48 * 1024 * 1024

    # Multi-sequence varlen (B=2) falls back cleanly to VRF varlen TPC scan.
    p_varlen = fig.delta_rule_wy_plan(
        num_k_heads=16,
        num_v_heads=48,
        head_k_dim=128,
        head_v_dim=128,
        num_slots=4,
        num_tokens=256,
        batch_size=2,
    )
    assert p_varlen.use_mme_scan is False
    assert p_varlen.fits_graph_budget is True

    # Fail-fast validation on invalid GQA / K alignment.
    with pytest.raises(ValueError):
        fig.delta_rule_wy_plan(16, 47, 128, 128, 4, 128, 1)
    with pytest.raises(ValueError):
        fig.delta_rule_wy_plan(16, 48, 7, 128, 4, 128, 1)


def test_recording_stub_shared_context_plan_reuse_and_graph_capture(monkeypatch):
    """Pure-host recording C-ABI stub covering:
    - GaudiContext.borrow / from_native_handle ref-counted zero-copy interop
    - plan() metadata-only reuse (fig_compiled_plan_update) vs structural rebuild
    - Composable outer `with ctx.graph() as g:` capture, rollback on exception, PatchParam slicing,
      and async lifetime retention for fixed + bound external tensors.
    """
    state = {
        "next_addr": 0x20000000,
        "next_handle": 500,
        "next_ctx_id": 1,
        "ctx_handles": {},   # handle -> ctx_id
        "ctx_refcnt": {},    # ctx_id -> count
        "ctx_syncs": [],
        "bufs": {},          # handle -> (addr, size)
        "submit_seq": 0,
        "completed_seq": 0,
        "capturing": False,
        "capture_aborts": 0,
        "next_patch_id": 1,
        "plan_creates": 0,
        "plan_updates": 0,
        "plan_destroys": 0,
        "plan_records": 0,
        "gemm_calls": [],
        "graph_set_addrs": [],
        "graph_launches": 0,
        "last_plan_pages": None,
    }

    class StubLib:
        def fig_has_device_support(self):
            return 1

        def fig_last_error(self):
            return b"stub error"

        def fig_context_create(self, mod_id, aot, inc, cache, out_ptr):
            cid = state["next_ctx_id"]
            state["next_ctx_id"] += 1
            h = state["next_handle"]
            state["next_handle"] += 1
            state["ctx_handles"][h] = cid
            state["ctx_refcnt"][cid] = 1
            out_ptr._obj.value = h
            return _capi.FIG_OK

        def fig_context_retain(self, ctx, out_ptr):
            raw = int(ctx.value if hasattr(ctx, "value") else ctx)
            cid = state["ctx_handles"][raw]
            h = state["next_handle"]
            state["next_handle"] += 1
            state["ctx_handles"][h] = cid
            state["ctx_refcnt"][cid] += 1
            out_ptr._obj.value = h
            return _capi.FIG_OK

        def fig_context_destroy(self, ctx):
            raw = int(ctx.value if hasattr(ctx, "value") else ctx)
            cid = state["ctx_handles"].pop(raw, None)
            if cid is not None:
                state["ctx_refcnt"][cid] -= 1

        def fig_context_id(self, ctx):
            raw = int(ctx.value if hasattr(ctx, "value") else ctx)
            return state["ctx_handles"][raw]

        def fig_context_module_id(self, ctx):
            return 2

        def fig_context_handle_count(self, ctx):
            raw = int(ctx.value if hasattr(ctx, "value") else ctx)
            return state["ctx_refcnt"][state["ctx_handles"][raw]]

        def fig_context_sync(self, ctx):
            raw = int(ctx.value if hasattr(ctx, "value") else ctx)
            state["ctx_syncs"].append(raw)
            state["completed_seq"] = state["submit_seq"]
            return _capi.FIG_OK

        def fig_context_last_submit_seq(self, ctx):
            return state["submit_seq"]

        def fig_context_poll_completed_seq(self, ctx):
            return state["completed_seq"]

        def fig_context_sram_capacity(self, ctx):
            return 48 * 1024 * 1024

        def fig_context_is_capturing(self, ctx):
            return 1 if state["capturing"] else 0

        def fig_buffer_alloc(self, ctx, size, out_ptr):
            sz = int(size.value if hasattr(size, "value") else size)
            h = state["next_handle"]
            state["next_handle"] += 1
            addr = state["next_addr"]
            state["next_addr"] += ((sz + 4095) // 4096) * 4096
            state["bufs"][h] = (addr, sz)
            out_ptr._obj.value = h
            return _capi.FIG_OK

        def fig_buffer_free(self, handle):
            pass

        def fig_buffer_addr(self, handle):
            h = int(handle.value if hasattr(handle, "value") else handle)
            return state["bufs"][h][0]

        def fig_buffer_size(self, handle):
            h = int(handle.value if hasattr(handle, "value") else handle)
            return state["bufs"][h][1]

        def _fill_summary(self, req, s):
            s.num_requests = req.batch_size
            s.total_q_tokens = 2
            s.num_qo_heads = req.num_qo_heads
            s.num_kv_heads = req.num_kv_heads
            s.head_dim = req.head_dim
            s.page_size = req.page_size
            s.required_num_pages = 4
            s.kv_layout = req.kv_layout
            s.tile_q = 2
            s.tile_k = 128
            s.num_segments = 1
            s.effective_sm_scale = 1.0 / math.sqrt(req.head_dim)

        def fig_compiled_plan_create(self, ctx, req_ptr, ws_addr, ws_sz, out_plan, out_summary):
            state["plan_creates"] += 1
            req = req_ptr._obj
            state["last_plan_pages"] = int(req.paged_kv_indices_len)
            h = state["next_handle"]
            state["next_handle"] += 1
            out_plan._obj.value = h
            self._fill_summary(req, out_summary._obj)
            return _capi.FIG_OK

        def fig_compiled_plan_update(self, plan, req_ptr, ws_sz, out_summary, out_reused):
            state["plan_updates"] += 1
            req = req_ptr._obj
            reused = 1 if int(req.paged_kv_indices_len) == state["last_plan_pages"] else 0
            state["last_plan_pages"] = int(req.paged_kv_indices_len)
            out_reused._obj.value = reused
            self._fill_summary(req, out_summary._obj)
            return _capi.FIG_OK

        def fig_compiled_plan_wait(self, plan):
            return _capi.FIG_OK

        def fig_compiled_plan_destroy(self, plan):
            state["plan_destroys"] += 1

        def fig_compiled_plan_record(self, plan, q, k, v, out):
            state["plan_records"] += 1
            return _capi.FIG_OK

        def fig_capture_begin(self, ctx):
            state["capturing"] = True
            return _capi.FIG_OK

        def fig_capture_param_addr(self, ctx, initial_addr, out_param):
            pid = state["next_patch_id"]
            state["next_patch_id"] += 1
            p = out_param._obj
            p.addr = int(initial_addr.value if hasattr(initial_addr, "value") else initial_addr)
            p.graph_id = 77
            p.patch_id = pid
            p.patch_offset = 0
            return _capi.FIG_OK

        def fig_capture_end(self, ctx, out_graph):
            state["capturing"] = False
            h = state["next_handle"]
            state["next_handle"] += 1
            out_graph._obj.value = h
            return _capi.FIG_OK

        def fig_capture_abort(self, ctx):
            state["capturing"] = False
            state["capture_aborts"] += 1

        def fig_graph_stats(self, graph, out_stats):
            st = out_stats._obj
            st.num_mme_ops = 3
            st.num_tpc_ops = 2
            st.num_edma_ops = 1
            st.peak_capture_sram_bytes = 1024 * 1024
            return _capi.FIG_OK

        def fig_graph_set_addr(self, graph, param, new_addr):
            addr = int(new_addr.value if hasattr(new_addr, "value") else new_addr)
            state["graph_set_addrs"].append((int(param.patch_id), addr))
            return _capi.FIG_OK

        def fig_graph_launch(self, ctx, graph):
            state["graph_launches"] += 1
            state["submit_seq"] += 1
            return _capi.FIG_OK

        def fig_graph_destroy(self, graph):
            pass

        def fig_gemm(self, ctx, gp_ptr):
            gp = gp_ptr._obj
            state["gemm_calls"].append(
                (int(gp.m), int(gp.n), int(gp.k), int(gp.a.patch_id), int(gp.a.patch_offset))
            )
            if not state["capturing"]:
                state["submit_seq"] += 1
            return _capi.FIG_OK

    stub = StubLib()
    for mod in (
        _capi,
        "flashinfer_gaudi.device",
        "flashinfer_gaudi.graph",
        "flashinfer_gaudi.ops",
        "flashinfer_gaudi.paged_attention",
    ):
        if isinstance(mod, str):
            monkeypatch.setattr(f"{mod}.get_lib", lambda: stub)
        else:
            monkeypatch.setattr(mod, "get_lib", lambda: stub)
    monkeypatch.setattr(_capi, "has_device_support", lambda: True)
    monkeypatch.setattr("flashinfer_gaudi.device.has_device_support", lambda: True)

    ctx = GaudiContext(module_id=2)
    ctx_b = GaudiContext.borrow(ctx)
    ctx_c = GaudiContext.from_native_handle(ctx.native_handle)
    ctx_other = GaudiContext(module_id=2)

    assert ctx.context_id == ctx_b.context_id == ctx_c.context_id
    assert ctx.context_id != ctx_other.context_id
    assert ctx.handle_count == 3

    # Tensor allocated on ctx works zero-copy on borrowed ctx_b, rejected on unrelated ctx_other!
    a = ctx.empty((8, 16), dtype="bfloat16")
    b = ctx_b.empty((32, 16), dtype="bfloat16")
    c = ctx.empty((8, 32), dtype="bfloat16")
    fig.gemm(a, b, c, trans_b=True, ctx=ctx_b)
    assert state["gemm_calls"][-1] == (8, 32, 16, 0, 0)

    other_t = ctx_other.empty((8, 16), dtype="bfloat16")
    with pytest.raises(ValueError, match="different native GaudiContext"):
        fig.gemm(other_t, b, c, trans_b=True)

    # Closing a borrowed handle with no pending external refs MUST NOT sync the shared stream!
    ctx_c.close()
    assert len(state["ctx_syncs"]) == 0
    assert ctx.handle_count == 2

    # plan() metadata-only reuse vs structural rebuild
    ws = ctx.empty((1024 * 1024,), dtype="uint8")
    kc = ctx.empty((4, 16, 4, 128), dtype="bfloat16")
    vc = ctx.empty((4, 16, 4, 128), dtype="bfloat16")
    w = fig.BatchPrefillWithPagedKVCacheWrapper(ws)
    w.plan([0, 2], [0, 1], [0], [2], 16, 4, 128, 16, max_num_pages=4)
    assert state["plan_creates"] == 1 and state["plan_updates"] == 0
    assert w.last_plan_reused_graph is False

    # Same topology, different page ID -> metadata-only update (0 destroys, 0 creates!)
    w.plan([0, 2], [0, 1], [2], [2], 16, 4, 128, 16, max_num_pages=4)
    assert state["plan_creates"] == 1 and state["plan_updates"] == 1 and state["plan_destroys"] == 0
    assert w.last_plan_reused_graph is True

    # Structural change (2 pages instead of 1) -> rebuild via update (reused=False)
    w.plan([0, 2], [0, 2], [2, 3], [2], 16, 4, 128, 16, max_num_pages=4)
    assert state["plan_updates"] == 2 and w.last_plan_reused_graph is False

    # Exception inside `with ctx.graph():` triggers clean abort_capture()!
    with pytest.raises(RuntimeError, match="boom"):
        with ctx.graph() as g_fail:
            _ = g_fail.param_addr(a)
            raise RuntimeError("boom")
    assert state["capture_aborts"] == 1
    assert not ctx.is_capturing

    # Normal composable capture with borrowed context + PatchParam slice + paged attention record
    q = ctx.empty((2, 16, 128), dtype="bfloat16")
    out_attn = ctx.empty((2, 16, 128), dtype="bfloat16")
    with ctx.graph() as g:
        p_a = g.param_addr(a)
        p_a_half = p_a.slice(128, (4, 16), "bfloat16")
        p_c_half = g.param_addr(c).slice(0, (4, 32), "bfloat16")
        fig.gemm(p_a_half, b, p_c_half, trans_b=True, ctx=ctx_b)
        w.record(q, (kc, vc), out=out_attn)
    assert g.is_compiled
    assert g.stats.num_mme_ops == 3 and g.stats.peak_capture_sram_bytes == 1024 * 1024
    assert state["gemm_calls"][-1] == (4, 32, 16, p_a.patch_id, 128)
    assert state["plan_records"] == 1

    # Reject set_addr on BOTH non-zero AND zero-offset slices (slice cannot shrink slot capacity)!
    p_a_zero_slice = p_a.slice(0, (1, 16), "bfloat16")  # 32 B view at offset 0 of 256 B slot
    assert p_a_zero_slice.patch_offset == 0
    assert not p_a_zero_slice.is_base
    small_32b = ctx.empty((1, 16), dtype="bfloat16")
    with pytest.raises(ValueError, match="root PatchParam"):
        g.set_addr(p_a_half, a)
    with pytest.raises(ValueError, match="root PatchParam"):
        g.set_addr(p_a_zero_slice, small_32b)
    with pytest.raises(ValueError, match="too small"):
        g.set_addr(p_a, small_32b)

    # delta_rule_prepare_gates MUST reject BF16/undersized outputs & mismatched b_raw/dt_bias in Eager & Capture!
    ar = ctx.empty((2, 48), dtype="float32")
    br_ok = ctx.empty((2, 48), dtype="float32")
    br_bad_dt = ctx.empty((2, 48), dtype="bfloat16")
    br_bad_shp = ctx.empty((3, 48), dtype="float32")
    al = ctx.empty((48,), dtype="bfloat16")
    dt_ok = ctx.empty((48,), dtype="bfloat16")
    dt_bad_dt = ctx.empty((48,), dtype="float32")
    out_bf16 = ctx.empty((2, 48), dtype="bfloat16")  # 192 B != 384 B FP32!
    out_f32 = ctx.empty((2, 48), dtype="float32")
    with pytest.raises(ValueError, match="out_log_decay must have dtype float32"):
        fig.delta_rule_prepare_gates(ar, br_ok, al, dt_ok, out_bf16, out_f32)
    with pytest.raises(ValueError, match="out_beta must have dtype float32"):
        fig.delta_rule_prepare_gates(ar, br_ok, al, dt_ok, out_f32, out_bf16)
    with pytest.raises(ValueError, match="b_raw must have dtype float32"):
        fig.delta_rule_prepare_gates(ar, br_bad_dt, al, dt_ok, out_f32, out_f32)
    with pytest.raises(ValueError, match="b_raw must have shape"):
        fig.delta_rule_prepare_gates(ar, br_bad_shp, al, dt_ok, out_f32, out_f32)
    with pytest.raises(ValueError, match="dt_bias must have dtype bfloat16"):
        fig.delta_rule_prepare_gates(ar, br_ok, al, dt_bad_dt, out_f32, out_f32)
    with pytest.raises(ValueError, match="out_log_decay must have dtype float32"):
        with ctx.graph() as g_bad_gate:
            p_g = g_bad_gate.param_addr(out_bf16)
            fig.delta_rule_prepare_gates(ar, br_ok, al, dt_ok, p_g, out_f32)
    assert not ctx.is_capturing

    # Binding an external Python tensor to a PatchParam keeps it alive across async g.launch()!
    class ExtMat:
        def __init__(self, ptr: int):
            self._ptr = ptr
            self.shape = (8, 16)
            self.dtype = "bfloat16"
            self.device = "gaudi:2"

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return True

    ext_a = ExtMat(0x91000000)
    ext_ref = weakref.ref(ext_a)
    g.set_addr(p_a, ext_a)
    g.launch(ctx=ctx_b)
    del ext_a
    gc.collect()
    assert state["graph_launches"] == 1
    assert ext_ref() is not None, "External tensor bound to PatchParam was GC'd while launch in flight!"

    # Synchronize & release graph -> external tensor is freed cleanly!
    g.set_addr(p_a, a)
    ctx_b.synchronize()
    gc.collect()
    assert ext_ref() is None

    g.close()
    w.end_forward()
    ctx_b.close()
    ctx.close()
    ctx_other.close()


def test_host_moe_plan_query_bf16_and_mxfp4():
    # 1. Real 512-expert BF16 MoE geometry (H=2560, I=640, E=512, top_k=10):
    p_dec = fig.moe_plan(
        num_tokens=1, hidden_dim=2560, inter_dim=640, num_experts=512, top_k=10,
        quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
    )
    assert p_dec.resolved_mode == "vpu_streaming"
    assert p_dec.local_experts == 512
    assert p_dec.fits_in_sram is True
    assert p_dec.sram_workspace_bytes <= 48 * 1024 * 1024

    p_pre = fig.moe_plan(
        num_tokens=128, hidden_dim=2560, inter_dim=640, num_experts=512, top_k=10,
        quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
    )
    assert p_pre.local_experts == 512
    assert p_pre.workspace_bytes > 0

    # 2. Real 384-expert OCP MXFP4 MoE geometry (H=5120, I=2304, E=384, top_k=6, SqrtSoftplus):
    p_mx_dec = fig.moe_plan(
        num_tokens=1, hidden_dim=5120, inter_dim=2304, num_experts=384, top_k=6,
        quant_mode="mxfp4", scoring_mode="sqrt_softplus", act_mode="silu",
        exec_mode="auto", routed_scale=1.5, clamp_limit=10.0,
    )
    assert p_mx_dec.resolved_mode == "vpu_streaming"
    assert p_mx_dec.fits_in_sram is True

    p_mx_pre = fig.moe_plan(
        num_tokens=128, hidden_dim=5120, inter_dim=2304, num_experts=384, top_k=6,
        local_begin=0, local_experts=64,
        quant_mode="mxfp4", scoring_mode="sqrt_softplus", act_mode="silu",
        exec_mode="hybrid_mme", routed_scale=1.5, clamp_limit=10.0,
    )
    assert p_mx_pre.resolved_mode == "hybrid_mme"
    assert p_mx_pre.local_experts == 64
    assert p_mx_pre.mme_cap > 0 and p_mx_pre.mme_num_tiles > 0

    # 2b. Exact out-of-band SRAM capacity contract (0 B == literal 0 B pure-HBM, NOT 48 MiB!)
    #     Regression table for BF16 T=256, H=2048, I=768, E=128, top_k=8:
    p_0 = fig.moe_plan(256, 2048, 768, 128, 8, quant_mode="bf16", sram_capacity_bytes=0)
    p_1 = fig.moe_plan(256, 2048, 768, 128, 8, quant_mode="bf16", sram_capacity_bytes=1)
    p_48m = fig.moe_plan(256, 2048, 768, 128, 8, quant_mode="bf16", sram_capacity_bytes=48 * 1024 * 1024)
    p_def = fig.moe_plan(256, 2048, 768, 128, 8, quant_mode="bf16", sram_capacity_bytes=None)
    # HybridMme includes one 256-byte predicate line for this geometry.
    expected_bytes = 23_773_440
    for plan in (p_0, p_1):
        assert plan.fits_in_sram is False
        assert plan.sram_workspace_bytes == 0
        assert plan.workspace_bytes == expected_bytes
    for plan in (p_48m, p_def):
        assert plan.fits_in_sram is True
        assert plan.sram_workspace_bytes == plan.workspace_bytes == expected_bytes

    # Hold the algorithm fixed at the boundary. Auto may select VpuStreaming.
    def hybrid_plan(capacity):
        return fig.moe_plan(
            256, 2048, 768, 128, 8, quant_mode="bf16", exec_mode="hybrid_mme",
            sram_capacity_bytes=capacity,
        )

    exact = hybrid_plan(expected_bytes)
    short = hybrid_plan(expected_bytes - 1)
    assert exact.fits_in_sram is True
    assert exact.sram_workspace_bytes == expected_bytes
    assert short.fits_in_sram is False
    assert short.sram_workspace_bytes <= expected_bytes - 1
    assert short.workspace_bytes > 0

    # DeltaRule WY plan also treats explicit 0 B literally (no silent fallback to 48 MiB).
    with pytest.raises(ValueError, match="sram_capacity_bytes"):
        fig.delta_rule_wy_plan(16, 48, 128, 128, 4, 128, 1, sram_capacity_bytes=0)
    with pytest.raises(ValueError, match="sram_capacity_bytes"):
        fig.moe_plan(1, 2560, 640, 512, 10, sram_capacity_bytes=-1)
    with pytest.raises(ValueError, match="sram_capacity_bytes"):
        fig.delta_rule_wy_plan(16, 48, 128, 128, 4, 128, 1, sram_capacity_bytes=-1)

    # 3. Fail-fast validation guards
    with pytest.raises(ValueError):
        fig.moe_plan(1, 2560, 640, 512, 10, quant_mode="bad_quant")
    with pytest.raises(ValueError):
        fig.moe_plan(1, 2560, 640, 512, 10, scoring_mode="bad_score")
    with pytest.raises(ValueError):
        fig.moe_plan(1, 2560, 640, 512, 0)
    with pytest.raises(ValueError):
        fig.moe_plan(1, 2560, 640, 512, 10, clamp_limit=-1.0)
    with pytest.raises(ValueError):
        fig.moe_plan(1, 2560, 640, 512, 10, local_begin=500, local_experts=32)


def test_recording_stub_new_composable_ops_validation(monkeypatch):
    """Pure-host recording stub verifying metadata validation & C-ABI dispatch for
    fused_add_rms_norm, rotary_pos, swiglu, gated_mul_add, and moe_block.
    """
    calls: list[tuple] = []
    state = {"next_addr": 0x30000000, "next_handle": 1, "bufs": {}}

    class OpStubLib:
        def fig_has_device_support(self):
            return 1

        def fig_last_error(self):
            return b"stub error"

        def fig_context_create(self, mod_id, aot, inc, cache, out_ptr):
            out_ptr._obj.value = 1
            return _capi.FIG_OK

        def fig_context_destroy(self, ctx):
            pass

        def fig_context_id(self, ctx):
            return 1

        def fig_context_module_id(self, ctx):
            return 2

        def fig_context_handle_count(self, ctx):
            return 1

        def fig_context_sync(self, ctx):
            return _capi.FIG_OK

        def fig_context_last_submit_seq(self, ctx):
            return len(calls)

        def fig_context_poll_completed_seq(self, ctx):
            return len(calls)

        def fig_context_sram_capacity(self, ctx):
            return 48 * 1024 * 1024

        def fig_context_sram_used(self, ctx):
            return 0

        def fig_context_is_capturing(self, ctx):
            return 0

        def fig_buffer_alloc(self, ctx, size, out_ptr):
            sz = int(size.value if hasattr(size, "value") else size)
            h = state["next_handle"]
            state["next_handle"] += 1
            addr = state["next_addr"]
            state["next_addr"] += ((sz + 4095) // 4096) * 4096
            state["bufs"][h] = (addr, sz)
            out_ptr._obj.value = h
            return _capi.FIG_OK

        def fig_buffer_free(self, handle):
            pass

        def fig_buffer_addr(self, handle):
            return state["bufs"][int(handle.value)][0]

        def fig_buffer_size(self, handle):
            return state["bufs"][int(handle.value)][1]

        def fig_fused_add_rms_norm(self, ctx, x, r, g, ro, no, rows, cols, eps, wo):
            calls.append(("fused_add_rms_norm", int(rows.value), int(cols.value), float(wo.value)))
            return _capi.FIG_OK

        def fig_rotary_pos(self, ctx, q, k, p, cs, qo, ko, t, hq, hkv, d, rd, mp, neox):
            calls.append(("rotary_pos", int(t.value), int(hq.value), int(hkv.value), int(d.value), int(rd.value), int(neox.value)))
            return _capi.FIG_OK

        def fig_swiglu(self, ctx, gu, out, rows, inter, dt):
            calls.append(("swiglu", int(rows.value), int(inter.value), int(dt.value)))
            return _capi.FIG_OK

        def fig_gated_mul_add(self, ctx, x, g, r, out, rows, cols, sig, row_sc, dt, gdt):
            calls.append(("gated_mul_add", int(rows.value), int(cols.value), int(sig.value), int(row_sc.value), int(r.addr != 0)))
            return _capi.FIG_OK

        def fig_moe_block(self, ctx, cfg_p, x, wr, cb, w13, w13s, w2, w2s, res, out, ws, ws_bytes):
            c = cfg_p._obj
            wb = int(ws_bytes.value if hasattr(ws_bytes, "value") else ws_bytes)
            calls.append(("moe_block", int(c.num_tokens), int(c.hidden_dim), int(c.inter_dim), int(c.num_experts), int(c.top_k), int(c.quant_mode), wb))
            return _capi.FIG_OK

        def fig_moe_plan_query(self, *args, **kwargs):
            raise AssertionError("moe_block must NOT call fig_moe_plan_query from Python (single-point C++ planning)")

    stub = OpStubLib()
    for mod in (_capi, "flashinfer_gaudi.device", "flashinfer_gaudi.ops"):
        if isinstance(mod, str):
            monkeypatch.setattr(f"{mod}.get_lib", lambda: stub)
        else:
            monkeypatch.setattr(mod, "get_lib", lambda: stub)
    monkeypatch.setattr(_capi, "has_device_support", lambda: True)
    monkeypatch.setattr("flashinfer_gaudi.device.has_device_support", lambda: True)

    ctx = GaudiContext(module_id=2)
    x = ctx.empty((4, 256), dtype="bfloat16")
    res = ctx.empty((4, 256), dtype="bfloat16")
    gamma = ctx.empty((256,), dtype="bfloat16")
    norm = ctx.empty((4, 256), dtype="bfloat16")
    fig.fused_add_rms_norm(x, res, gamma, res, norm, eps=1e-6, weight_offset=1.0)
    assert calls[-1] == ("fused_add_rms_norm", 4, 256, 1.0)
    with pytest.raises(ValueError, match="gamma must have dtype bfloat16"):
        fig.fused_add_rms_norm(x, res, ctx.empty((256,), dtype="float32"), res, norm)

    q = ctx.empty((4, 8, 256), dtype="bfloat16")
    k = ctx.empty((4, 2, 256), dtype="bfloat16")
    pos = ctx.empty((4,), dtype="int32")
    cs = ctx.empty((128, 64), dtype="bfloat16")
    fig.rotary_pos(q, k, pos, cs)
    assert calls[-1] == ("rotary_pos", 4, 8, 2, 256, 64, 1)
    with pytest.raises(ValueError, match="positions must have dtype int32"):
        fig.rotary_pos(q, k, ctx.empty((4,), dtype="float32"), cs)

    gu = ctx.empty((4, 256), dtype="bfloat16")
    act = ctx.empty((4, 128), dtype="bfloat16")
    fig.swiglu(gu, act)
    assert calls[-1] == ("swiglu", 4, 128, _capi.FIG_DTYPE_BF16)
    with pytest.raises(ValueError, match="gate_up"):
        fig.swiglu(ctx.empty((4, 128), dtype="bfloat16"), act)

    g_2d = ctx.empty((4, 256), dtype="bfloat16")
    g_row = ctx.empty((4, 1), dtype="float32")
    fig.gated_mul_add(x, g_2d, norm, sigmoid_gate=True)
    assert calls[-1] == ("gated_mul_add", 4, 256, 1, 0, 0)
    fig.gated_mul_add(x, g_row, norm, residual=res, sigmoid_gate=True)
    assert calls[-1] == ("gated_mul_add", 4, 256, 1, 1, 1)
    with pytest.raises(ValueError, match="gate"):
        fig.gated_mul_add(x, ctx.empty((4, 8), dtype="bfloat16"), norm, gate_is_row_scalar=False)

    # MoE BF16 & MXFP4 validation (verifies exact hbm_workspace_bytes forwarding & 0 redundant Python queries)
    wr = ctx.empty((8, 256), dtype="bfloat16")
    w13_bf = ctx.empty((8, 256, 256), dtype="bfloat16")
    w2_bf = ctx.empty((8, 128, 256), dtype="bfloat16")
    fig.moe_block(x, wr, w13_bf, w2_bf, norm, top_k=2, residual=res, quant_mode="bf16")
    assert calls[-1] == ("moe_block", 4, 256, 128, 8, 2, _capi.FIG_MOE_QUANT_BF16, 0)

    ws_exact = ctx.empty((4096,), dtype="uint8")
    fig.moe_block(x, wr, w13_bf, w2_bf, norm, top_k=2, hbm_workspace=ws_exact, quant_mode="bf16")
    assert calls[-1] == ("moe_block", 4, 256, 128, 8, 2, _capi.FIG_MOE_QUANT_BF16, 4096)

    w13_mx = ctx.empty((8, 256, 128), dtype="uint8")
    w13s_mx = ctx.empty((8, 8, 256), dtype="uint8")
    w2_mx = ctx.empty((8, 128, 128), dtype="uint8")
    w2s_mx = ctx.empty((8, 4, 256), dtype="uint8")
    fig.moe_block(
        x, wr, w13_mx, w2_mx, norm, top_k=2,
        w13_scale=w13s_mx, w2_scale=w2s_mx, quant_mode="mxfp4",
        scoring_mode="sqrt_softplus", routed_scale=1.5, clamp_limit=10.0,
    )
    assert calls[-1] == ("moe_block", 4, 256, 128, 8, 2, _capi.FIG_MOE_QUANT_MXFP4, 0)
    with pytest.raises(ValueError, match="w13_scale and w2_scale are required"):
        fig.moe_block(x, wr, w13_mx, w2_mx, norm, top_k=2, quant_mode="mxfp4")

    ctx.close()


def test_gaudi_comm_host_validation_and_stub(monkeypatch):
    """Pure-host validation of GaudiComm C11 FFI binding, OOB trampoline, and dtype/shape guards."""
    from flashinfer_gaudi import _capi
    from flashinfer_gaudi.comm import GaudiComm

    calls = []
    state = {"next_handle": 1, "next_addr": 0x4000_0000, "bufs": {}, "oob_cb": None}

    class CommStubLib:
        def fig_has_device_support(self):
            return 1

        def fig_last_error(self):
            return b"fig stub error"

        def grt_last_error(self):
            return b"grt stub error"

        def fig_context_create(self, mod_id, aot, inc, cache, out_ptr):
            out_ptr._obj.value = 11
            return _capi.FIG_OK

        def fig_context_destroy(self, ctx):
            pass

        def fig_context_id(self, ctx):
            return 101

        def fig_context_module_id(self, ctx):
            return 2

        def fig_context_handle_count(self, ctx):
            return 1

        def fig_context_grt_handle(self, ctx):
            return 0xBEEF

        def fig_context_sync(self, ctx):
            return _capi.FIG_OK

        def fig_context_last_submit_seq(self, ctx):
            return len(calls)

        def fig_context_poll_completed_seq(self, ctx):
            return len(calls)

        def fig_context_sram_capacity(self, ctx):
            return 48 * 1024 * 1024

        def fig_context_sram_used(self, ctx):
            return 0

        def fig_context_is_capturing(self, ctx):
            return 0

        def fig_buffer_alloc(self, ctx, size, out_ptr):
            sz = int(size.value if hasattr(size, "value") else size)
            h = state["next_handle"]
            state["next_handle"] += 1
            addr = state["next_addr"]
            state["next_addr"] += ((sz + 4095) // 4096) * 4096
            state["bufs"][h] = (addr, sz)
            out_ptr._obj.value = h
            return _capi.FIG_OK

        def fig_buffer_free(self, handle):
            pass

        def fig_buffer_addr(self, handle):
            return state["bufs"][int(handle.value)][0]

        def fig_buffer_size(self, handle):
            return state["bufs"][int(handle.value)][1]

        def grt_comm_create(self, grt_ctx, rank, ws, oob_cb, user_ctx, out_comm):
            # Exercise the C->Python OOB callback trampoline with a 4-byte payload!
            send_b = (ctypes.c_uint8 * 4)(1, 2, 3, 4)
            recv_b = (ctypes.c_uint8 * (4 * int(ws.value)))()
            rc = oob_cb(None, ctypes.addressof(send_b), ctypes.addressof(recv_b), 4)
            if rc != 0:
                return _capi.FIG_ERR_RUNTIME
            state["oob_cb"] = oob_cb
            calls.append(("create", int(grt_ctx.value), int(rank.value), int(ws.value), bytes(recv_b)))
            out_comm._obj.value = 77
            return _capi.FIG_OK

        def grt_comm_destroy(self, comm):
            calls.append(("destroy", int(comm.value)))

        def grt_comm_register_buffer(self, comm, addr, nbytes):
            calls.append(("reg", int(comm.value), int(addr.value), int(nbytes.value)))
            return _capi.FIG_OK

        def grt_comm_unregister_buffer(self, comm, addr):
            calls.append(("unreg", int(comm.value), int(addr.value)))
            return _capi.FIG_OK

        def grt_comm_all_reduce_bf16_sum(self, comm, grt_ctx, s_addr, r_addr, count):
            calls.append(("ar", int(comm.value), int(grt_ctx.value), int(s_addr.addr), int(r_addr.addr), int(count.value)))
            return _capi.FIG_OK

        def grt_comm_all_reduce_bf16_sum_on_comm_stream(self, comm, grt_ctx, s_addr, r_addr, count):
            calls.append(("ar_comm", int(comm.value), int(grt_ctx.value), int(s_addr.addr), int(r_addr.addr), int(count.value)))
            return _capi.FIG_OK

        def grt_event_record_compute(self, grt_ctx, out_ev):
            h = state["next_handle"]
            state["next_handle"] += 1
            calls.append(("ev_rec_comp", int(grt_ctx.value), h))
            out_ev._obj.value = h
            return _capi.FIG_OK

        def grt_event_record_comm(self, comm, out_ev):
            h = state["next_handle"]
            state["next_handle"] += 1
            calls.append(("ev_rec_comm", int(comm.value), h))
            out_ev._obj.value = h
            return _capi.FIG_OK

        def grt_stream_wait_event(self, grt_ctx, ev):
            calls.append(("comp_wait_ev", int(grt_ctx.value), int(ev.value)))
            return _capi.FIG_OK

        def grt_comm_wait_event(self, comm, ev):
            calls.append(("comm_wait_ev", int(comm.value), int(ev.value)))
            return _capi.FIG_OK

        def grt_event_sync(self, ev):
            calls.append(("ev_sync", int(ev.value)))
            return _capi.FIG_OK

        def grt_event_destroy(self, ev):
            calls.append(("ev_destroy", int(ev.value)))

        def fig_paged_attention_dynamic(self, ctx, cfg_ptr, qa, kca, vca, bta, sla, oa):
            c = cfg_ptr._obj
            calls.append((
                "dyn_paged",
                int(c.batch_size), int(c.q_len), int(c.kv_bucket_len),
                int(c.num_qo_heads), int(c.num_kv_heads), int(c.head_dim),
                int(c.page_size), int(c.max_num_pages), int(c.max_blocks_per_seq),
                int(c.kv_layout), int(c.window_left),
            ))
            return _capi.FIG_OK

    stub = CommStubLib()
    for mod in (_capi, "flashinfer_gaudi.device", "flashinfer_gaudi.ops", "flashinfer_gaudi.comm"):
        if isinstance(mod, str):
            monkeypatch.setattr(f"{mod}.get_lib", lambda: stub)
        else:
            monkeypatch.setattr(mod, "get_lib", lambda: stub)
    monkeypatch.setattr(_capi, "has_device_support", lambda: True)
    monkeypatch.setattr("flashinfer_gaudi.device.has_device_support", lambda: True)
    monkeypatch.setattr("flashinfer_gaudi.comm.has_device_support", lambda: True)

    ctx = GaudiContext(module_id=2)
    with pytest.raises(ValueError, match="world_size"):
        GaudiComm(ctx, 0, 1, lambda b: b)
    with pytest.raises(ValueError, match="rank"):
        GaudiComm(ctx, 2, 2, lambda b: b)

    comm = GaudiComm(ctx, 0, 2, lambda b: b + b[::-1])
    assert calls[-1] == ("create", 0xBEEF, 0, 2, bytes([1, 2, 3, 4, 4, 3, 2, 1]))

    buf = ctx.empty((4, 256), dtype="bfloat16")
    bad_f32 = ctx.empty((4, 256), dtype="float32")
    comm.register_buffer(buf)
    assert calls[-1] == ("reg", 77, buf.data_ptr(), 4 * 256 * 2)

    comm.all_reduce(buf)
    assert calls[-1] == ("ar", 77, 0xBEEF, buf.data_ptr(), buf.data_ptr(), 1024)

    # Fork-Join cross-stream event + comm-stream AllReduce sequence
    ev_fork = ctx.record_event()
    ev_fork_h = calls[-1][2]
    assert calls[-1] == ("ev_rec_comp", 0xBEEF, ev_fork_h)
    comm.wait_event(ev_fork)
    assert calls[-1] == ("comm_wait_ev", 77, ev_fork_h)
    comm.all_reduce(buf, on_comm_stream=True)
    assert calls[-1] == ("ar_comm", 77, 0xBEEF, buf.data_ptr(), buf.data_ptr(), 1024)
    ev_join = comm.record_event()
    ev_join_h = calls[-1][2]
    assert calls[-1] == ("ev_rec_comm", 77, ev_join_h)
    ctx.wait_event(ev_join)
    assert calls[-1] == ("comp_wait_ev", 0xBEEF, ev_join_h)
    ev_join.synchronize()
    assert calls[-1] == ("ev_sync", ev_join_h)
    ev_fork.close()
    assert calls[-1] == ("ev_destroy", ev_fork_h)
    ev_join.close()
    assert calls[-1] == ("ev_destroy", ev_join_h)

    with pytest.raises(RuntimeError, match="closed"):
        ctx.wait_event(ev_join)
    with pytest.raises(TypeError, match="GaudiEvent"):
        comm.wait_event(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bfloat16"):
        comm.all_reduce(bad_f32)

    # Device-dynamic bucketed Paged Attention binding check (HND layout, B=2, window_left=63)
    q_d = ctx.empty((2, 12, 256), dtype="bfloat16")
    kc_d = ctx.empty((32, 1, 16, 256), dtype="bfloat16")
    vc_d = ctx.empty((32, 1, 16, 256), dtype="bfloat16")
    bt_d = ctx.empty((2, 16), dtype="int32")
    sl_d = ctx.empty((2,), dtype="int32")
    out_d = ctx.empty((2, 12, 256), dtype="bfloat16")
    monkeypatch.setattr("flashinfer_gaudi.paged_attention.get_lib", lambda: stub)
    res_o = fig.paged_attention_with_kv_cache(
        q_d, (kc_d, vc_d), bt_d, sl_d, out=out_d, kv_bucket_len=256, kv_layout="HND", window_left=63
    )
    assert res_o is out_d
    assert calls[-1] == ("dyn_paged", 2, 1, 256, 12, 1, 256, 16, 32, 16, _capi.FIG_KV_HND, 63)
    with pytest.raises(ValueError, match="int32"):
        fig.paged_attention_with_kv_cache(
            q_d, (kc_d, vc_d), bt_d, bad_f32[:2] if hasattr(bad_f32, "__getitem__") else ctx.empty((2,), dtype="float32"),
            out=out_d, kv_layout="HND",
        )

    comm.unregister_buffer(buf)
    assert calls[-1] == ("unreg", 77, buf.data_ptr())
    comm.close()
    assert calls[-1] == ("destroy", 77)
    ctx.close()
