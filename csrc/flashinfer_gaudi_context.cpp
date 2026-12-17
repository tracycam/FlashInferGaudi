// SPDX-License-Identifier: Apache-2.0
// Thin delegation from FlashInferGaudi context/buffer C ABI to GaudiRT L3a libgaudirt_c.so.
// Zero duplicated runtime/stream/buffer/lifetime state — FlashInferGaudi and sibling peer
// frontends (e.g., torch-gaudirt) share the exact same underlying `grt_context_t*`.
#include "flashinfer_gaudi_internal.hpp"

using namespace flashinfer_gaudi::detail;

struct fig_buffer_t {
  grt_buffer_t* grt = nullptr;
};

extern "C" {

int32_t fig_has_device_support(void) {
  return 1;
}

int32_t fig_context_create(uint32_t module_id,
                           const char* aot_dir,
                           const char* include_dir,
                           const char* cache_dir,
                           fig_context_t** out_ctx) {
  clear_last_error();
  if (!out_ctx) {
    set_last_error("fig_context_create: out_ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  grt_context_t* grt = nullptr;
  const int32_t rc = grt_context_create(module_id, aot_dir, include_dir, cache_dir, &grt);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  *out_ctx = new fig_context_t{grt};
  return FIG_OK;
}

int32_t fig_context_retain(fig_context_t* ctx, fig_context_t** out_ctx) {
  clear_last_error();
  if (!ctx || !ctx->grt || !out_ctx) {
    set_last_error("fig_context_retain: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  grt_context_t* retained = nullptr;
  const int32_t rc = grt_context_retain(ctx->grt, &retained);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  *out_ctx = new fig_context_t{retained};
  return FIG_OK;
}

int32_t fig_context_from_grt(void* grt_ctx, fig_context_t** out_ctx) {
  clear_last_error();
  if (!grt_ctx || !out_ctx) {
    set_last_error("fig_context_from_grt: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  grt_context_t* retained = nullptr;
  const int32_t rc = grt_context_retain(static_cast<grt_context_t*>(grt_ctx), &retained);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  *out_ctx = new fig_context_t{retained};
  return FIG_OK;
}

void* fig_context_grt_handle(const fig_context_t* ctx) {
  return ctx ? static_cast<void*>(ctx->grt) : nullptr;
}

void fig_context_destroy(fig_context_t* ctx) {
  if (!ctx) return;
  flashinfer_gaudi::detail::close_grt_context_logged(ctx->grt, "fig_context_destroy");
  delete ctx;
}

uint64_t fig_context_id(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_id(ctx->grt) : 0ull;
}

uint32_t fig_context_module_id(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_module_id(ctx->grt) : 0u;
}

uint32_t fig_context_handle_count(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_handle_count(ctx->grt) : 0u;
}

int32_t fig_context_sync(fig_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_context_sync: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_context_sync(ctx->grt));
}

uint64_t fig_context_last_submit_seq(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_last_submit_seq(ctx->grt) : 0ull;
}

uint64_t fig_context_poll_completed_seq(fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_poll_completed_seq(ctx->grt) : 0ull;
}

uint64_t fig_context_sram_capacity(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_sram_capacity(ctx->grt) : 0ull;
}

uint64_t fig_context_sram_used(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_sram_used(ctx->grt) : 0ull;
}

uint64_t fig_context_hbm_allocated_bytes(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_hbm_allocated_bytes(ctx->grt) : 0ull;
}

uint64_t fig_context_hbm_peak_bytes(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_hbm_peak_bytes(ctx->grt) : 0ull;
}

int32_t fig_context_is_capturing(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_is_capturing(ctx->grt) : 0;
}

uint64_t fig_context_capture_id(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_capture_id(ctx->grt) : 0ull;
}

uint64_t fig_context_captured_tpc_ops(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_captured_tpc_ops(ctx->grt) : 0ull;
}

uint64_t fig_context_captured_mme_ops(const fig_context_t* ctx) {
  return (ctx && ctx->grt) ? grt_context_captured_mme_ops(ctx->grt) : 0ull;
}

int32_t fig_context_pin_external(fig_context_t* ctx,
                                 uint64_t expected_capture_id,
                                 void* opaque,
                                 fig_release_fn_t release_fn) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_context_pin_external: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(
      grt_context_pin_external(ctx->grt, expected_capture_id, opaque, release_fn));
}

int32_t fig_buffer_alloc(fig_context_t* ctx, size_t bytes, fig_buffer_t** out_buf) {
  clear_last_error();
  if (!ctx || !ctx->grt || !out_buf) {
    set_last_error("fig_buffer_alloc: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_buf = nullptr;
  grt_buffer_t* gb = nullptr;
  const int32_t rc = grt_buffer_alloc(ctx->grt, bytes, &gb);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  *out_buf = new fig_buffer_t{gb};
  return FIG_OK;
}

void fig_buffer_free(fig_buffer_t* buf) {
  if (!buf) return;
  grt_buffer_free(buf->grt);
  delete buf;
}

uint64_t fig_buffer_addr(const fig_buffer_t* buf) {
  return (buf && buf->grt) ? grt_buffer_addr(buf->grt) : 0ull;
}

size_t fig_buffer_size(const fig_buffer_t* buf) {
  return (buf && buf->grt) ? grt_buffer_size(buf->grt) : 0u;
}

int32_t fig_copy_h2d(fig_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_copy_h2d: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_copy_h2d(ctx->grt, dst_addr, src, bytes));
}

int32_t fig_copy_d2h(fig_context_t* ctx, void* dst, uint64_t src_addr, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_copy_d2h: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_copy_d2h(ctx->grt, dst, src_addr, bytes));
}

int32_t fig_memset_u32(fig_context_t* ctx, uint64_t dst_addr, uint32_t value, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_memset_u32: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_memset_u32(ctx->grt, dst_addr, value, bytes));
}

}  // extern "C"
