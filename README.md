# FlashInferGaudi

Thin, FlashInfer-compatible Python L3 binding over bare-metal **GaudiRT v2.0** (`libgaudirt.so` + `libgaudirt_ops.so`) for Intel Gaudi2 (HL-225).

**Strict Layer Isolation**:
- Pure C11 ABI shared library (`libflashinfer_gaudi.so`) linking **only** `libgaudirt_ops.so` and `libgaudirt.so`.
- **Zero** `libSynapse.so`, **zero** `libhcl.so`, **zero** `libtorch`, **zero** `pybind11` / `Python.h`, **zero** direct `libscal` / `libhl-thunk` `NEEDED` entries (enforced by CTest `test_00_ldd_layer_boundary`).
- Zero-dependency pure-Python `ctypes` package (works across Python 3.10 / 3.12 / 3.14+ without rebuilding extensions).

## Supported Single-Card Paged Attention API

- `GaudiContext(module_id=...)` — owns per-device `Device`, primary `Compute Stream`, `KernelCache`, and `SramArena` with `shared_ptr` lifetime safety against arbitrary Python GC teardown order.
- `DeviceTensor` — RAII HBM buffer exposing `.data_ptr()`, `.shape`, `.dtype`, `.nbytes`, `.view()`. All wrappers also accept any external contiguous device object exposing `.data_ptr()/.shape/.dtype`.
- `BatchPrefillWithPagedKVCacheWrapper(float_workspace_buffer, kv_layout="NHD"|"HND")` — FlashInfer `plan()` / `run()` (plus `begin_forward` / `forward` / `end_forward` aliases):
  - Heterogeneous ragged extend/prefill batches with automatic `(tile_q, tile_k)` selection and 1..N `GraphExec` segmentation (`CompiledAttention::compile_batch_paged`).
  - Uploads flat gather indices once into `float_workspace_buffer` during `plan()` (with automatic race-free wait before overwriting across steps); `run()` hot-patches `PatchSlot`s asynchronously with zero host sync across Transformer layers.
  - Supports `NHD` (`[num_pages, page_size, H_kv, D]`) and `HND` (`[num_pages, H_kv, page_size, D]`), `causal=True|False`, `window_left=-1|>=0` (`window_size = window_left + 1` inclusive when `causal=True`), `logits_soft_cap`, custom `sm_scale`, and `head_dim in {64, 128, 256}` (BF16).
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

- **Build & Guards**: GCC 15.2.0 Release `0` warnings; `test_00_clean_capi_header` (`cc -std=c11 -Wall -Wextra -Werror`) + `test_00_ldd_layer_boundary` `2/2` PASS; pure-host Release & Debug+UBSan `6/6` PASS; Python 3.14.4 stdlib-only Mod 2 decode smoke PASS (`max_err=0`); Python 3.12 full suite **`12/12` PASS** (NHD vs HND `0/782,336` BF16 bit diffs, 8-req heterogeneous decode `kv=17..4096`, `window_left=0/63` + non-causal + `softcap=30.0`, 8-layer unsynced zero-recompile reuse + step swap, 16K 3-segment Q/K-sensitive 33.55M-element full-buffer audit, and fail-fast error/alias guards).
- **Mod 2 End-to-End Benchmarks (`0` HBM intermediate scratch, 48 MiB SRAM)**:

| Workload | Tile `(q, k)` | Segs | SRAM | `plan()` | Host Submit | Layer E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decode `B=1, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `2.70 ms` (cold AOT) | `15.9 µs` | **`33.7 µs`** |
| Decode `B=1, kv=4096` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.23 MiB` | `1.04 ms` | `16.8 µs` | **`106.0 µs`** |
| Decode `B=8, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `1.51 ms` | `18.7 µs` | **`221.7 µs`** |
| Decode `B=16, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `1.81 ms` | `22.3 µs` | **`437.0 µs`** |
| Paged Prefill `S=2048` (`G=4, D=128`) | `(512, 512)` | 1 | `35.12 MiB` | `1.12 ms` | — | **`0.85 ms` (`20.1 T`)** |
| Paged Prefill `S=8192` (`G=4, D=128`) | `(512, 512)` | 1 | `35.12 MiB` | `18.73 ms` | — | **`10.60 ms` (`25.9 T`)** |
| Paged Prefill `S=16384` (`G=4, D=128`) | `(512, 512)` | 3 | `35.12 MiB` | `77.27 ms` | — | **`40.41 ms` (`27.2 T`)** |
