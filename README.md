# FlashInferGaudi

Thin, FlashInfer-compatible L3a/L3b shared native execution context & Python binding over bare-metal **[GaudiRT v2.0](https://github.com/tracycam/GaudiRT)** (`libgaudirt.so` + `libgaudirt_ops.so`) for Intel Gaudi2 (HL-225).

**Strict Layer Isolation**:
- Pure C11 ABI shared library (`libflashinfer_gaudi.so`) linking **only** `libgaudirt_ops.so` and `libgaudirt.so`.
- **Zero** `libSynapse.so`, **zero** `libhcl.so`, **zero** `libtorch`, **zero** `pybind11` / `Python.h`, **zero** direct `libscal` / `libhl-thunk` `NEEDED` entries (enforced by CTest `test_00_ldd_layer_boundary`).
- Zero-dependency pure-Python `ctypes` package (works across Python 3.10 / 3.12 / 3.14+ without rebuilding extensions).

## Core API Surface

### 1. Shared Native Execution Context & RAII Storage
- `GaudiContext(module_id=...)`, `GaudiContext.borrow(ctx)`, `GaudiContext.from_native_handle(ptr)` — ref-counted native execution context owning `Device`, primary `Compute Stream`, `KernelCache`, `SramArena`, HBM/SRAM watermark tracking (`hbm_allocated_bytes`, `hbm_peak_bytes`, `sram_used`), and in-flight buffer retention. Peer frontends (standalone Python and future `torch-gaudirt` `PrivateUse1`) share the exact same native context (`context_id`) zero-copy; dropping a borrowed handle does not stall the shared stream.
- `DeviceTensor` — RAII HBM buffer exposing `.data_ptr()`, `.shape`, `.dtype`, `.nbytes`, `.view()`, `.byte_slice(offset, size)`, and `.free()` (defers HBM release until all in-flight ops complete). Synchronous host readbacks (`.to_bytes()` / `.to_numpy_f32()`) automatically wait on the producing Compute event; host writes wait on prior in-flight uses. External contiguous Gaudi objects exposing `.data_ptr()/.shape/.dtype` are accepted (CPU and mismatched-card devices rejected fail-fast) and kept alive until hardware completion.

### 2. Paged Attention (`plan()` Metadata-Only Reuse + Composable Capture)
- `BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper` (plus `begin_forward` / `forward` / `end_forward` aliases):
  - **Metadata-only `plan()` reuse**: when physical page IDs change while batch topology, shapes, config, and `max_num_pages` stay compatible, `fig_compiled_plan_update()` drains prior in-flight uses, uploads only the updated `flat_gather_indices`, and reuses the compiled `GraphExec` with **zero recompilation** (`wrapper.last_plan_reused_graph == True`). Structural changes compile the replacement first (strong exception safety).
  - **Composable outer capture**: single-segment plans can be recorded flatly into `with ctx.graph() as g:` via `wrapper.record(q, (k_cache, v_cache), out=out)` (supporting fixed buffers and `PatchParam`s). Multi-segment plans (`>1` segment, e.g., 16K prefill) fail fast on `record()` with `NotImplementedError` and run explicitly outside capture via `run()`.
  - Matches upstream FlashInfer defaults and semantics (`causal=False` default for prefill, explicit `sm_scale=0.0` vs `None`, `NHD`/`HND`, `window_left`, `logits_soft_cap`, `head_dim in {64, 128, 256}`), exclusive workspace claims, and cross-segment `out` non-overlap checks.
- `get_batch_indices_positions(...)`, `build_append_slots(...)`, `append_paged_kv_cache(...)`, `append_paged_kv_cache_with_slots(...)`.

### 3. Composable Single-Graph Capture & Demand-Driven Ops
- `with ctx.graph() as g:` (`GaudiGraph` + `PatchParam`) — captures multi-engine (`2xMME + 24xTPC + 5xEDMA`) sequences into ONE bare-metal `GraphExec` with automatic exception rollback (`fig_capture_abort`), hot-patchable `PatchParam`s (including typed `.slice(byte_offset, shape, dtype)` sub-views sharing one `PatchSlot`), `g.stats` (`num_{mme,tpc,edma}_ops`, `num_virtual_sob_waits`, `peak_capture_sram_bytes`), and full lifetime/readback tracking across `g.launch()`.
- Demand-driven composable L1/L2 ops (working identically in Eager, static Capture, and `PatchParam` Capture): `gemm` (strided `lda`/`ldb`/`ldc` + 3D BMM), `edma_copy_2d`, `causal_conv1d_{prefill,update}`, `delta_rule_prepare_gates`, `delta_rule_recurrent`, `delta_rule_prefill_wy`, `delta_rule_wy_plan` (pure-host), `rms_norm_gated`, `rms_norm`, `residual_add`.

## Build & Test

### Pure-Host Build & Unit Tests (No Gaudi Hardware Required)

```bash
git clone https://github.com/tracycam/GaudiRT.git ../GaudiRT
cmake -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DFLASHINFER_GAUDI_BUILD_DEVICE=OFF \
  -DGAUDIRT_SOURCE_DIR=../GaudiRT
cmake --build build-host -j$(nproc)
ctest --test-dir build-host --output-on-failure
FLASHINFER_GAUDI_LIB=$PWD/build-host/libflashinfer_gaudi.so PYTHONPATH=$PWD pytest -v tests/test_host_plan_unit.py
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
# Optional real-weight Layer 0 linear-attention validation:
GAUDI_REAL_LAYER_MODEL_DIR=/path/to/safetensors/checkpoint \
  FLASHINFER_GAUDI_LIB=$PWD/build/libflashinfer_gaudi.so PYTHONPATH=$PWD \
  FLASHINFER_GAUDI_MODULE_ID=2 pytest -v -s tests/test_real_qwen_linear_attn_layer.py
```

## Mod 2 Silicon Verification Receipts

- **Build & Guards**: GCC 15.2.0 Release `0` warnings; `test_00_clean_capi_header` (`cc -std=c11 -Wall -Wextra -Werror`) + `test_00_ldd_layer_boundary` (`libgaudirt_ops.so` + `libgaudirt.so` only) `2/2` PASS; pure-host Release & Debug+UBSan `10/10` PASS; full Mod 2 pytest suite **`24/24` PASS (`12.08s`)**.
- **Stage 4b-2 Hardening & Contracts**:
  - `plan()` metadata-only reuse (`B=1, kv=4096, G=8, D=128`): first `plan()` **`0.722 ms`** → page-ID-only update **`0.325 ms`** steady-state (`0` recompile, `topology_epoch` unchanged, `V=2/6/4` exact).
  - Outer `GaudiGraph` stale-plan protection: structural `plan()` rebuilds (incrementing `topology_epoch`) or `end_forward()` workspace handoffs fail fast before submitting.
  - Slot-owned capacity enforcement (C++ + Python): derived views/slices (including zero-offset `.slice(0, ...)`) cannot shrink a `PatchSlot`'s required byte span; rejected rebinds leave the prior binding intact.
  - Native single-source capture & external pin ownership (`fig_context_capture_id`, `fig_context_pin_external`, `fig_graph_set_addr_checked`): verified cross-frontend native `fig_capture_begin` → Python op → `fig_capture_end` → consecutive `A`/`B` launches with mid-flight `del`, plus full input/output shape & dtype checks across all composable ops (incl. `delta_rule_prepare_gates` FP32 outputs and `PatchParam`-enabled `append_paged_kv_cache_with_slots`).
- **First Real-Weight Layer Deliverable (`Qwen3-Next` Layer 0 `GatedDeltaNet`: `H=2560, H_k=16, H_v=48, D=128, W=4`, Mod 2)**:
  - **Correctness**: Eager vs Whole-Layer Single-Graph `GaudiGraph` **`0` bit diffs** on `prefill_y`, all 8 consecutive `decode_y[0..7]`, final `conv_state`, and final `ssm_state`. Independent FP64 reference passes **both** pointwise `|got - ref| <= atol + rtol * |ref|` (`atol=2e-2` BF16 / `1e-2` FP32 state, `rtol=2.5e-2`) and relative L2 on 100% of elements: `Prefill(T=128)` `max_abs=4.69e-3 / l2_rel=6.14e-3`, `Decode(8 steps)` worst `max_abs=2.27e-3 / l2_rel=6.66e-3`, final `conv_state l2_rel=1.64e-3`, final `ssm_state l2_rel=5.17e-3`; `Prefill(T=512)` `max_abs=6.44e-3 / l2_rel=6.64e-3`.
  - **Performance & Context-Tracked Memory Watermarks**:

| Workload (Real Layer 0 Weights) | First Compile | Host Submits (Eager → Graph) | Eager E2E | Single-Graph E2E | Speedup | Graph Ops & Peak SRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Prefill `T=512` (WY + 5×EDMA split) | `1.43 ms` | `12 → 1` | `1.846 ms` | **`1.582 ms`** | `1.17×` | `87 MME, 25 TPC, 3 EDMA, 52 SOB`; **`33.44 / 48.0 MiB`** SRAM |
| Decode `T=1` single-step sync | `0.67 ms` | `9 → 1` | `624.0 µs` | **`110.9 µs`** | **`5.62×`** | `5 MME, 4 TPC, 0 EDMA, 6 SOB`; `0.00 MiB` SRAM |
| Decode `T=1` steady-state amort | `0.67 ms` | `9 → 1` | `521.5 µs` | **`85.8 µs`** (`5.0 µs` submit) | **`6.08×`** | `~1.42 TB/s` eff. HBM BW; tracked HBM live=peak `166.99 MiB` |

- **Paged Attention Mod 2 Benchmarks (`0` HBM intermediate scratch, 48 MiB SRAM)**:

| Workload | Tile `(q, k)` | Segs | SRAM | `plan()` | Single-Req E2E | Steady-State Amortized E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decode `B=1, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `3.11 ms` (cold AOT) | **`81.0 µs`** | **`34.7 µs`** (32-iter) |
| Decode `B=1, kv=4096` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.23 MiB` | `0.84 ms` (`0.32 ms` reuse) | **`154.4 µs`** | **`106.5 µs`** (32-iter) |
| Decode `B=8, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `1.99 ms` | **`274.7 µs`** | **`223.3 µs`** (32-iter) |
| Decode `B=16, kv=1024` (`G=8, D=128`) | `(1, 1024)` | 1 | `2.21 MiB` | `2.98 ms` | **`506.7 µs`** | **`442.1 µs`** (32-iter) |
| Paged Prefill `S=2048` (`G=4, D=128`) | `(512, 512)` | 1 | `35.12 MiB` | `1.83 ms` | — | **`0.86 ms` (`19.9 T`)** |
| Paged Prefill `S=8192` (`G=4, D=128`) | `(512, 512)` | 1 | `35.12 MiB` | `19.30 ms` | — | **`10.61 ms` (`25.9 T`)** |
| Paged Prefill `S=16384` (`G=4, D=128`) | `(512, 512)` | 3 | `35.12 MiB` | `76.08 ms` | — | **`40.40 ms` (`27.2 T`)** |

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
