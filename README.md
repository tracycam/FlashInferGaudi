# FlashInferGaudi

Thin, FlashInfer-compatible Python L3 binding over bare-metal **GaudiRT v2.0** (`libgaudirt.so` + `libgaudirt_ops.so`) for Intel Gaudi2 (HL-225).

**Strict Layer Isolation**:
- Pure C11 ABI shared library (`libflashinfer_gaudi.so`) linking **only** `libgaudirt_ops.so` and `libgaudirt.so`.
- **Zero** `libSynapse.so`, **zero** `libhcl.so`, **zero** `libtorch`, **zero** `pybind11` / `Python.h`, **zero** direct `libscal` / `libhl-thunk` `NEEDED` entries (enforced by CTest `test_00_ldd_layer_boundary`).
- Zero-dependency pure-Python `ctypes` package (works across Python 3.10 / 3.12 / 3.14+ without rebuilding extensions).

## Supported Single-Card Paged Attention API

- `GaudiContext(module_id=...)` — owns per-device `Device`, primary `Compute Stream`, `KernelCache`, and `SramArena` with cycle-free RAII lifetime safety and automatic in-flight storage retention until hardware completion.
- `DeviceTensor` — RAII HBM buffer exposing `.data_ptr()`, `.shape`, `.dtype`, `.nbytes`, `.view()`, `.byte_slice(offset, size)` (for partitioning a workspace buffer across concurrent wrappers), and `.free()` (defers HBM release until all in-flight ops complete). Synchronous host readbacks (`.to_bytes()` / `.to_numpy_f32()`) automatically wait on the producing Compute event; host writes wait on prior in-flight uses. External contiguous Gaudi objects exposing `.data_ptr()/.shape/.dtype` are accepted (with CPU and mismatched-card devices rejected fail-fast) and kept alive in Python until their submitted work completes.
- `BatchPrefillWithPagedKVCacheWrapper(float_workspace_buffer, kv_layout="NHD"|"HND")` — FlashInfer `plan()` / `run()` (plus `begin_forward` / `forward` / `end_forward` aliases):
  - Heterogeneous ragged extend/prefill batches with automatic `(tile_q, tile_k)` selection driven by L2's single-source `AttentionPlan::fits_graph_unit_budget()` and 1..N `GraphExec` segmentation (`CompiledAttention::compile_batch_paged`).
  - Each live compiled plan exclusively owns its claimed `[workspace_addr, workspace_addr + gather_index_bytes)` interval (overlapping active plans fail fast instead of silently overwriting page tables; use separate buffers or disjoint `ws.byte_slice(...)` ranges for concurrent live wrappers, or call `end_forward()` to hand off); `run()` hot-patches `PatchSlot`s asynchronously with zero host sync across Transformer layers.
  - Matches upstream FlashInfer defaults and semantics: `BatchPrefillWithPagedKVCacheWrapper.plan()` defaults to `causal=False`, preserves explicit `sm_scale=0.0` vs `sm_scale=None` (`1/sqrt(head_dim)`), and supports `NHD`/`HND`, `window_left=-1|>=0` (with `causal=True`), `logits_soft_cap`, and `head_dim in {64, 128, 256}` (BF16).
  - Enforces cross-segment `out` non-overlap against `{q, k_cache, v_cache, float_workspace_buffer}` before dispatch.
- `BatchDecodeWithPagedKVCacheWrapper(float_workspace_buffer, kv_layout="NHD"|"HND")` — decode (`q_len=1` per request) wrapper sharing the same compiled engine.
- `get_batch_indices_positions(...)`, `build_append_slots(...)`, `append_paged_kv_cache(...)`, `append_paged_kv_cache_with_slots(...)` — asynchronous paged KV-cache append for both `NHD` and `HND`.

## Build & Test

### Pure-Host Build & Unit Tests (No Gaudi Hardware Required)

```bash
cmake -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DFLASHINFER_GAUDI_BUILD_DEVICE=OFF \
  -DGAUDIRT_SOURCE_DIR=../GaudiRT
cmake --build build-host -j$(nproc)
ctest --test-dir build-host --output-on-failure
FLASHINFER_GAUDI_LIB=$PWD/build-host/libflashinfer_gaudi.so PYTHONPATH=$PWD pytest -v
```

### Gaudi2 Single-Card Build, ELF Audit & Mod 2 Verification

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DFLASHINFER_GAUDI_BUILD_DEVICE=ON \
  -DGAUDIRT_SOURCE_DIR=../GaudiRT \
  -DGAUDIRT_BUILD_DIR=../GaudiRT/build
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
FLASHINFER_GAUDI_LIB=$PWD/build/libflashinfer_gaudi.so PYTHONPATH=$PWD \
  FLASHINFER_GAUDI_MODULE_ID=2 pytest -v
```

## Mod 2 Silicon Verification Receipts

- **Build & Guards**: GCC 15.2.0 Release `0` warnings; `test_00_clean_capi_header` (`cc -std=c11 -Wall -Wextra -Werror`) + `test_00_ldd_layer_boundary` (verifying BOTH `libgaudirt_ops.so` and `libgaudirt.so` direct `NEEDED`) `2/2` PASS; pure-host Release & Debug+UBSan `8/8` PASS (incl. recording stub for async tensor/view/external lifetimes & CPU/wrong-card guards); Python 3.14.4 stdlib-only Mod 2 immediate-readback smoke PASS (`max_err=0`); Python 3.12 full suite **`18/18` PASS** (NHD vs HND `0/782,336` BF16 bit diffs, 8-req heterogeneous decode `kv=17..4096`, `window_left=0/63` + non-causal + `softcap=30.0`, 8-layer unsynced zero-recompile reuse + step swap, 16K 3-segment Q/K-sensitive 33.55M-element full-buffer audit, exclusive dual-wrapper workspace ownership, async temp tensor `del`/`free()` safety, `causal=False` default & explicit `sm_scale=0.0` vs `None`, immediate `.to_numpy_f32()` readback without manual sync, and CPU/wrong-card guards).
- **Mod 2 End-to-End Benchmarks (`0` HBM intermediate scratch, 48 MiB SRAM)**:

| Workload | Tile `(q, k)` | Segs | SRAM | `plan()` | Single-Req E2E | Steady-State Amortized E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decode `B=1, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `3.11 ms` (cold AOT) | **`81.0 µs`** | **`34.7 µs`** (32-iter) |
| Decode `B=1, kv=4096` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.23 MiB` | `1.22 ms` | **`154.4 µs`** | **`106.5 µs`** (32-iter) |
| Decode `B=8, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `1.99 ms` | **`274.7 µs`** | **`223.3 µs`** (32-iter) |
| Decode `B=16, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `2.98 ms` | **`506.7 µs`** | **`442.1 µs`** (32-iter) |
| Paged Prefill `S=2048` (`G=4, D=128`) | `(512, 512)` | 1 | `35.12 MiB` | `1.83 ms` | — | **`0.86 ms` (`19.9 T`)** |
| Paged Prefill `S=8192` (`G=4, D=128`) | `(512, 512)` | 1 | `35.12 MiB` | `19.30 ms` | — | **`10.61 ms` (`25.9 T`)** |
| Paged Prefill `S=16384` (`G=4, D=128`) | `(512, 512)` | 3 | `35.12 MiB` | `76.08 ms` | — | **`40.40 ms` (`27.2 T`)** |
