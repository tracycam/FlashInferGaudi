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
