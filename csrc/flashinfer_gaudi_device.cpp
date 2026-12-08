// SPDX-License-Identifier: Apache-2.0
#include "flashinfer_gaudi_internal.hpp"

#include "gaudirt/device.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/ops.hpp"
#include "gaudirt/stream.hpp"

#include <deque>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr size_t kMaxStagingSlots = 128u;

struct PendingStaging {
  gaudirt::Buffer buf;
  gaudirt::Event ev;
};

// Reference-counted device/stream state so child Buffers & CompiledPlans can never
// outlive the underlying Gaudi2 Device/Stream regardless of Python GC order.
struct FigContextImpl {
  std::unique_ptr<gaudirt::Device> dev;
  gaudirt::Stream stream;
  gaudirt::ops::KernelCache cache;
  gaudirt::SramArena sram;
  std::deque<PendingStaging> staging;

  FigContextImpl(uint32_t module_id, gaudirt::ops::KernelCacheOptions opts)
      : dev(gaudirt::Device::open(module_id)),
        stream(*dev, gaudirt::StreamKind::Compute, 0u),
        cache(*dev, std::move(opts)),
        sram(dev->sram_arena()) {}

  ~FigContextImpl() {
    try {
      stream.sync();
    } catch (...) {
      // Destructor must not throw; Stream::~Stream handles drain safety.
    }
    staging.clear();
  }

  void defer_free(gaudirt::Buffer buf) {
    if (staging.size() >= kMaxStagingSlots) {
      if (staging.front().ev.valid()) staging.front().ev.sync();
      staging.pop_front();
    }
    gaudirt::Event ev = stream.record();
    staging.push_back(PendingStaging{std::move(buf), std::move(ev)});
  }

  void sync() {
    stream.sync();
    staging.clear();
  }
};

}  // namespace

struct fig_context_t {
  std::shared_ptr<FigContextImpl> impl;
};

struct fig_buffer_t {
  std::shared_ptr<FigContextImpl> owner;
  gaudirt::Buffer buf;
};

struct fig_compiled_plan_t {
  std::shared_ptr<FigContextImpl> owner;
  fig_plan_summary_t summary{};
  uint64_t workspace_addr = 0;
  gaudirt::ops::CompiledAttention compiled;
  gaudirt::Event last_run_ev;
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
  flashinfer_gaudi::detail::clear_last_error();
  if (!out_ctx) {
    flashinfer_gaudi::detail::set_last_error("fig_context_create: out_ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  try {
    gaudirt::ops::KernelCacheOptions opts{};
    if (aot_dir && aot_dir[0] != '\0') opts.aot_kernel_dir = aot_dir;
    if (include_dir && include_dir[0] != '\0') opts.include_dir = include_dir;
    if (cache_dir && cache_dir[0] != '\0') opts.jit_cache_dir = cache_dir;
    auto impl = std::make_shared<FigContextImpl>(module_id, std::move(opts));
    *out_ctx = new fig_context_t{std::move(impl)};
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

void fig_context_destroy(fig_context_t* ctx) {
  if (!ctx) return;
  try {
    if (ctx->impl) ctx->impl->sync();
  } catch (...) {
  }
  delete ctx;
}

int32_t fig_context_sync(fig_context_t* ctx) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl) {
    flashinfer_gaudi::detail::set_last_error("fig_context_sync: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    ctx->impl->sync();
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

uint64_t fig_context_sram_capacity(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->sram.capacity()) : 0ull;
}

int32_t fig_buffer_alloc(fig_context_t* ctx, size_t bytes, fig_buffer_t** out_buf) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl || !out_buf) {
    flashinfer_gaudi::detail::set_last_error("fig_buffer_alloc: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_buf = nullptr;
  try {
    if (bytes == 0u) {
      throw std::invalid_argument("fig_buffer_alloc: bytes must be > 0");
    }
    auto* hb = new fig_buffer_t{ctx->impl, ctx->impl->dev->alloc_hbm(bytes)};
    *out_buf = hb;
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

void fig_buffer_free(fig_buffer_t* buf) {
  delete buf;
}

uint64_t fig_buffer_addr(const fig_buffer_t* buf) {
  return buf ? buf->buf.addr() : 0ull;
}

size_t fig_buffer_size(const fig_buffer_t* buf) {
  return buf ? buf->buf.size : 0u;
}

int32_t fig_copy_h2d(fig_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl || dst_addr == 0ull || (bytes > 0u && !src)) {
    flashinfer_gaudi::detail::set_last_error("fig_copy_h2d: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) ctx->impl->dev->copy_h2d(dst_addr, src, bytes);
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_copy_d2h(fig_context_t* ctx, void* dst, uint64_t src_addr, size_t bytes) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl || src_addr == 0ull || (bytes > 0u && !dst)) {
    flashinfer_gaudi::detail::set_last_error("fig_copy_d2h: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) ctx->impl->dev->copy_d2h(dst, src_addr, bytes);
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_memset_u32(fig_context_t* ctx, uint64_t dst_addr, uint32_t value, size_t bytes) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl || dst_addr == 0ull) {
    flashinfer_gaudi::detail::set_last_error("fig_memset_u32: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) ctx->impl->dev->memset_u32(dst_addr, value, bytes);
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_compiled_plan_create(fig_context_t* ctx,
                                 const fig_plan_request_t* req,
                                 uint64_t workspace_addr,
                                 size_t workspace_bytes,
                                 fig_compiled_plan_t** out_plan,
                                 fig_plan_summary_t* out_summary) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl || !req || !out_plan) {
    flashinfer_gaudi::detail::set_last_error("fig_compiled_plan_create: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_plan = nullptr;
  try {
    if (workspace_addr == 0ull) {
      throw std::invalid_argument("fig_compiled_plan_create: workspace_addr is null");
    }
    auto& c = *ctx->impl;
    auto built = flashinfer_gaudi::detail::build_batch_plan(*req, c.sram.remaining());
    const size_t need_bytes = static_cast<size_t>(built.summary.gather_index_bytes);
    if (workspace_bytes < need_bytes) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: float_workspace_buffer too small (have " << workspace_bytes
          << " bytes, need >= " << need_bytes << " bytes for flat paged gather indices)";
      throw std::invalid_argument(oss.str());
    }

    auto compiled = gaudirt::ops::CompiledAttention::compile_batch_paged(
        c.stream, c.cache, c.sram, built.plan, built.max_slots);

    if (need_bytes > 0u) {
      c.dev->copy_h2d(workspace_addr, built.plan.flat_gather_indices.data(), need_bytes);
    }

    built.summary.num_segments = static_cast<uint32_t>(compiled.num_segments());
    built.summary.total_mme_ops = compiled.total_mme_ops();
    built.summary.total_tpc_ops = compiled.total_tpc_ops();
    built.summary.total_virtual_sob_waits = compiled.total_virtual_sob_waits();

    auto* handle = new fig_compiled_plan_t{};
    handle->owner = ctx->impl;
    handle->summary = built.summary;
    handle->workspace_addr = workspace_addr;
    handle->compiled = std::move(compiled);

    if (out_summary) *out_summary = handle->summary;
    *out_plan = handle;
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_compiled_plan_wait(fig_compiled_plan_t* plan) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!plan) return FIG_OK;
  try {
    if (plan->last_run_ev.valid()) {
      plan->last_run_ev.sync();
    }
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_compiled_plan_run(fig_compiled_plan_t* plan,
                              uint64_t q_addr,
                              uint64_t k_cache_addr,
                              uint64_t v_cache_addr,
                              uint64_t out_addr) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!plan || !plan->owner) {
    flashinfer_gaudi::detail::set_last_error("fig_compiled_plan_run: null plan");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    auto& c = *plan->owner;
    plan->compiled.launch_paged(c.stream,
                                q_addr,
                                k_cache_addr,
                                v_cache_addr,
                                plan->workspace_addr,
                                out_addr);
    plan->last_run_ev = c.stream.record();
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

void fig_compiled_plan_destroy(fig_compiled_plan_t* plan) {
  delete plan;
}

int32_t fig_append_paged_kv_dev_slots(fig_context_t* ctx,
                                      uint64_t key_addr,
                                      uint64_t value_addr,
                                      uint64_t dev_slots_addr,
                                      uint32_t nnz,
                                      uint64_t k_cache_addr,
                                      uint64_t v_cache_addr,
                                      uint32_t num_kv_heads,
                                      uint32_t head_dim,
                                      uint32_t max_num_pages,
                                      uint32_t page_size,
                                      uint32_t kv_layout) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl) {
    flashinfer_gaudi::detail::set_last_error("fig_append_paged_kv_dev_slots: null ctx");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (nnz == 0u) return FIG_OK;
    if (key_addr == 0ull || value_addr == 0ull || dev_slots_addr == 0ull ||
        k_cache_addr == 0ull || v_cache_addr == 0ull) {
      throw std::invalid_argument("fig_append_paged_kv_dev_slots: null device address");
    }
    if (page_size == 0u || max_num_pages == 0u) {
      throw std::invalid_argument("fig_append_paged_kv_dev_slots: page_size and max_num_pages must be > 0");
    }
    if (kv_layout != FIG_KV_NHD && kv_layout != FIG_KV_HND) {
      throw std::invalid_argument("fig_append_paged_kv_dev_slots: invalid kv_layout");
    }
    const uint64_t max_slots64 = static_cast<uint64_t>(max_num_pages) * page_size;
    if (max_slots64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("fig_append_paged_kv_dev_slots: max_slots exceeds INT32_MAX");
    }
    const gaudirt::ops::KvLayout lay =
        (kv_layout == FIG_KV_HND) ? gaudirt::ops::KvLayout::HND : gaudirt::ops::KvLayout::NHD;
    auto& c = *ctx->impl;
    gaudirt::ops::kv_store_inplace(c.stream, c.cache,
                                   key_addr, value_addr, dev_slots_addr,
                                   k_cache_addr, v_cache_addr,
                                   nnz, num_kv_heads, head_dim,
                                   static_cast<uint32_t>(max_slots64),
                                   lay, page_size);
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_append_paged_kv_host_slots(fig_context_t* ctx,
                                       uint64_t key_addr,
                                       uint64_t value_addr,
                                       const int32_t* host_slots,
                                       uint32_t nnz,
                                       uint64_t k_cache_addr,
                                       uint64_t v_cache_addr,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t max_num_pages,
                                       uint32_t page_size,
                                       uint32_t kv_layout) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl) {
    flashinfer_gaudi::detail::set_last_error("fig_append_paged_kv_host_slots: null ctx");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (nnz == 0u) return FIG_OK;
    if (!host_slots) {
      throw std::invalid_argument("fig_append_paged_kv_host_slots: host_slots is null");
    }
    auto& c = *ctx->impl;
    const size_t bytes = static_cast<size_t>(nnz) * sizeof(int32_t);
    gaudirt::Buffer slots_buf = c.dev->alloc_hbm(bytes);
    c.dev->copy_h2d(slots_buf.addr(), host_slots, bytes);
    const int32_t rc = fig_append_paged_kv_dev_slots(
        ctx, key_addr, value_addr, slots_buf.addr(), nnz,
        k_cache_addr, v_cache_addr, num_kv_heads, head_dim,
        max_num_pages, page_size, kv_layout);
    if (rc != FIG_OK) return rc;
    c.defer_free(std::move(slots_buf));
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

}  // extern "C"
