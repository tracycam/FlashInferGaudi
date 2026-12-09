// SPDX-License-Identifier: Apache-2.0
#include "flashinfer_gaudi_internal.hpp"

#include "gaudirt/device.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/ops.hpp"
#include "gaudirt/stream.hpp"

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr size_t kMaxInflightSubmissions = 256u;

bool intervals_overlap_u64(uint64_t a0, size_t a_len, uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  const uint64_t a_end = (a_len > std::numeric_limits<uint64_t>::max() - a0)
                             ? std::numeric_limits<uint64_t>::max()
                             : (a0 + a_len);
  const uint64_t b_end = (b_len > std::numeric_limits<uint64_t>::max() - b0)
                             ? std::numeric_limits<uint64_t>::max()
                             : (b0 + b_len);
  return a0 < b_end && b0 < a_end;
}

struct FigContextImpl;

// Reference-counted HBM buffer state (zero cycle with FigContextImpl via weak_ptr!).
// External handles (`fig_buffer_t`, `fig_compiled_plan_t`) hold strong `shared_ptr<FigContextImpl>`
// so `Device` always outlives every `FigBufferImpl` regardless of host GC / destruction order.
struct FigBufferImpl {
  std::weak_ptr<FigContextImpl> owner_weak;
  gaudirt::Buffer buf;
  uint64_t base_addr = 0;
  size_t size = 0;
  gaudirt::Event last_write_ev;
  gaudirt::Event last_use_ev;

  FigBufferImpl(std::weak_ptr<FigContextImpl> owner, gaudirt::Buffer b)
      : owner_weak(std::move(owner)),
        buf(std::move(b)),
        base_addr(buf.addr()),
        size(buf.size) {}

  ~FigBufferImpl();
};

struct LiveBufEntry {
  const FigBufferImpl* tag = nullptr;
  std::weak_ptr<FigBufferImpl> wp;
};

struct ActiveWorkspaceClaim {
  const fig_compiled_plan_t* plan = nullptr;
  uint64_t addr = 0;
  size_t bytes = 0;
};

struct InflightSubmission {
  uint64_t seq = 0;
  gaudirt::Event ev;
  std::vector<std::shared_ptr<FigBufferImpl>> keep_buffers;
  std::vector<gaudirt::Buffer> temp_buffers;
};

// Reference-counted device/stream state so child Buffers & CompiledPlans can never
// outlive the underlying Gaudi2 Device/Stream regardless of Python GC order.
struct FigContextImpl {
  std::unique_ptr<gaudirt::Device> dev;
  gaudirt::Stream stream;
  gaudirt::ops::KernelCache cache;
  gaudirt::SramArena sram;

  // Live managed HBM allocations ordered by base_addr (non-owning weak refs).
  std::map<uint64_t, LiveBufEntry> live_buffers;
  // Exclusive workspace intervals owned by live compiled plans.
  std::vector<ActiveWorkspaceClaim> active_ws_claims;
  // FIFO queue of in-flight async Compute submissions retaining touched device storage.
  std::deque<InflightSubmission> inflight;
  uint64_t submit_seq = 0;
  uint64_t completed_seq = 0;
  gaudirt::Event last_compute_ev;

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
    completed_seq = submit_seq;
    inflight.clear();
    live_buffers.clear();
  }

  void unregister_buffer(uint64_t addr, const FigBufferImpl* tag) noexcept {
    auto it = live_buffers.find(addr);
    if (it != live_buffers.end() && it->second.tag == tag) {
      live_buffers.erase(it);
    }
  }

  std::vector<std::shared_ptr<FigBufferImpl>> find_overlapping_buffers(
      uint64_t addr, size_t bytes) {
    std::vector<std::shared_ptr<FigBufferImpl>> out;
    if (addr == 0ull || bytes == 0u || live_buffers.empty()) return out;
    const uint64_t end = (bytes > std::numeric_limits<uint64_t>::max() - addr)
                             ? std::numeric_limits<uint64_t>::max()
                             : (addr + bytes);
    auto it = live_buffers.upper_bound(addr);
    if (it != live_buffers.begin()) {
      --it;
    }
    while (it != live_buffers.end() && it->first < end) {
      if (auto sp = it->second.wp.lock()) {
        if (intervals_overlap_u64(sp->base_addr, sp->size, addr, bytes)) {
          out.push_back(std::move(sp));
        }
        ++it;
      } else {
        it = live_buffers.erase(it);
      }
    }
    return out;
  }

  std::shared_ptr<FigBufferImpl> find_containing_buffer(uint64_t addr) {
    auto hits = find_overlapping_buffers(addr, 1u);
    return hits.empty() ? nullptr : std::move(hits.front());
  }

  bool has_active_workspace_overlap(uint64_t addr, size_t bytes,
                                    const fig_compiled_plan_t* ignore_plan = nullptr) const {
    for (const auto& c : active_ws_claims) {
      if (c.plan == ignore_plan) continue;
      if (intervals_overlap_u64(c.addr, c.bytes, addr, bytes)) return true;
    }
    return false;
  }

  void release_workspace_claim(const fig_compiled_plan_t* plan) noexcept {
    active_ws_claims.erase(
        std::remove_if(active_ws_claims.begin(), active_ws_claims.end(),
                       [plan](const ActiveWorkspaceClaim& c) { return c.plan == plan; }),
        active_ws_claims.end());
  }

  void reap_completed() {
    while (!inflight.empty() && inflight.front().ev.is_complete()) {
      completed_seq = inflight.front().seq;
      inflight.pop_front();
    }
  }

  void wait_for_readback(uint64_t addr, size_t bytes) {
    auto bufs = find_overlapping_buffers(addr, bytes);
    if (!bufs.empty()) {
      for (const auto& b : bufs) {
        if (b->last_write_ev.valid()) b->last_write_ev.sync();
      }
    } else if (last_compute_ev.valid()) {
      // Unmanaged / external device pointer: drain compute producer before RX PDMA.
      last_compute_ev.sync();
    }
    reap_completed();
  }

  void wait_for_host_write(uint64_t addr, size_t bytes) {
    auto bufs = find_overlapping_buffers(addr, bytes);
    if (!bufs.empty()) {
      for (const auto& b : bufs) {
        if (b->last_use_ev.valid()) b->last_use_ev.sync();
      }
    } else if (last_compute_ev.valid()) {
      last_compute_ev.sync();
    }
    reap_completed();
  }

  gaudirt::Event record_submission(const std::vector<uint64_t>& read_addrs,
                                   const std::vector<uint64_t>& write_addrs,
                                   std::vector<gaudirt::Buffer> temp_bufs = {}) {
    gaudirt::Event ev = stream.record();
    ++submit_seq;
    last_compute_ev = ev;

    std::vector<std::shared_ptr<FigBufferImpl>> kept;
    auto retain_addr = [&](uint64_t addr, bool is_write) {
      if (auto sp = find_containing_buffer(addr)) {
        sp->last_use_ev = ev;
        if (is_write) sp->last_write_ev = ev;
        for (const auto& existing : kept) {
          if (existing.get() == sp.get()) return;
        }
        kept.push_back(std::move(sp));
      }
    };
    for (uint64_t a : read_addrs) retain_addr(a, /*is_write=*/false);
    for (uint64_t a : write_addrs) retain_addr(a, /*is_write=*/true);

    inflight.push_back(InflightSubmission{
        submit_seq, ev, std::move(kept), std::move(temp_bufs)});
    reap_completed();
    if (inflight.size() > kMaxInflightSubmissions) {
      if (inflight.front().ev.valid()) inflight.front().ev.sync();
      reap_completed();
    }
    return ev;
  }

  void sync() {
    stream.sync();
    completed_seq = submit_seq;
    inflight.clear();
  }
};

FigBufferImpl::~FigBufferImpl() {
  if (auto sp = owner_weak.lock()) {
    sp->unregister_buffer(base_addr, this);
  }
}

int32_t submit_append_paged_kv(FigContextImpl& c,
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
                               uint32_t kv_layout,
                               std::vector<gaudirt::Buffer> temp_bufs = {}) {
  if (nnz == 0u) return FIG_OK;
  if (key_addr == 0ull || value_addr == 0ull || dev_slots_addr == 0ull ||
      k_cache_addr == 0ull || v_cache_addr == 0ull) {
    throw std::invalid_argument("append_paged_kv: null device address");
  }
  if (page_size == 0u || max_num_pages == 0u) {
    throw std::invalid_argument("append_paged_kv: page_size and max_num_pages must be > 0");
  }
  if (kv_layout != FIG_KV_NHD && kv_layout != FIG_KV_HND) {
    throw std::invalid_argument("append_paged_kv: invalid kv_layout");
  }
  const uint64_t max_slots64 = static_cast<uint64_t>(max_num_pages) * page_size;
  if (max_slots64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("append_paged_kv: max_slots exceeds INT32_MAX");
  }
  const gaudirt::ops::KvLayout lay =
      (kv_layout == FIG_KV_HND) ? gaudirt::ops::KvLayout::HND : gaudirt::ops::KvLayout::NHD;
  gaudirt::ops::kv_store_inplace(c.stream, c.cache,
                                 key_addr, value_addr, dev_slots_addr,
                                 k_cache_addr, v_cache_addr,
                                 nnz, num_kv_heads, head_dim,
                                 static_cast<uint32_t>(max_slots64),
                                 lay, page_size);
  c.record_submission(
      /*read_addrs=*/{key_addr, value_addr, dev_slots_addr},
      /*write_addrs=*/{k_cache_addr, v_cache_addr},
      std::move(temp_bufs));
  return FIG_OK;
}

}  // namespace

struct fig_context_t {
  std::shared_ptr<FigContextImpl> impl;
};

struct fig_buffer_t {
  std::shared_ptr<FigContextImpl> owner;
  std::shared_ptr<FigBufferImpl> impl;
};

struct fig_compiled_plan_t {
  std::shared_ptr<FigContextImpl> owner;
  std::shared_ptr<FigBufferImpl> workspace_buf;
  fig_plan_summary_t summary{};
  uint64_t workspace_addr = 0;
  size_t workspace_used_bytes = 0;
  gaudirt::ops::CompiledAttention compiled;
  gaudirt::Event last_run_ev;

  ~fig_compiled_plan_t() {
    if (last_run_ev.valid()) {
      try {
        last_run_ev.sync();
      } catch (...) {
      }
    }
    if (owner) {
      owner->release_workspace_claim(this);
      try {
        owner->reap_completed();
      } catch (...) {
      }
    }
  }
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

uint64_t fig_context_last_submit_seq(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->submit_seq : 0ull;
}

uint64_t fig_context_poll_completed_seq(fig_context_t* ctx) {
  if (!ctx || !ctx->impl) return 0ull;
  try {
    ctx->impl->reap_completed();
  } catch (...) {
  }
  return ctx->impl->completed_seq;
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
    auto& c = *ctx->impl;
    c.reap_completed();
    auto bimpl = std::make_shared<FigBufferImpl>(ctx->impl, c.dev->alloc_hbm(bytes));
    c.live_buffers[bimpl->base_addr] = LiveBufEntry{bimpl.get(), bimpl};
    *out_buf = new fig_buffer_t{ctx->impl, std::move(bimpl)};
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

void fig_buffer_free(fig_buffer_t* buf) {
  if (!buf) return;
  auto owner = buf->owner;
  delete buf;
  if (owner) {
    try {
      owner->reap_completed();
    } catch (...) {
    }
  }
}

uint64_t fig_buffer_addr(const fig_buffer_t* buf) {
  return (buf && buf->impl) ? buf->impl->base_addr : 0ull;
}

size_t fig_buffer_size(const fig_buffer_t* buf) {
  return (buf && buf->impl) ? buf->impl->size : 0u;
}

int32_t fig_copy_h2d(fig_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!ctx || !ctx->impl || dst_addr == 0ull || (bytes > 0u && !src)) {
    flashinfer_gaudi::detail::set_last_error("fig_copy_h2d: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (bytes > 0u) {
      auto& c = *ctx->impl;
      if (c.has_active_workspace_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            "fig_copy_h2d: destination overlaps an active compiled plan's gather workspace");
      }
      c.wait_for_host_write(dst_addr, bytes);
      c.dev->copy_h2d(dst_addr, src, bytes);
    }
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
    if (bytes > 0u) {
      auto& c = *ctx->impl;
      c.wait_for_readback(src_addr, bytes);
      c.dev->copy_d2h(dst, src_addr, bytes);
    }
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
    if (bytes > 0u) {
      auto& c = *ctx->impl;
      if (c.has_active_workspace_overlap(dst_addr, bytes)) {
        throw std::invalid_argument(
            "fig_memset_u32: destination overlaps an active compiled plan's gather workspace");
      }
      c.wait_for_host_write(dst_addr, bytes);
      c.dev->memset_u32(dst_addr, value, bytes);
    }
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
    if (need_bytes > 0u && c.has_active_workspace_overlap(workspace_addr, need_bytes)) {
      throw std::invalid_argument(
          "FlashInferGaudi: workspace gather region overlaps an active compiled plan; "
          "give concurrent wrappers separate workspace buffers or disjoint byte_slice() ranges, "
          "or call end_forward()/close() on the previous wrapper first");
    }

    auto compiled = gaudirt::ops::CompiledAttention::compile_batch_paged(
        c.stream, c.cache, c.sram, built.plan, built.max_slots);

    if (need_bytes > 0u) {
      c.wait_for_host_write(workspace_addr, need_bytes);
      c.dev->copy_h2d(workspace_addr, built.plan.flat_gather_indices.data(), need_bytes);
    }

    built.summary.num_segments = static_cast<uint32_t>(compiled.num_segments());
    built.summary.total_mme_ops = compiled.total_mme_ops();
    built.summary.total_tpc_ops = compiled.total_tpc_ops();
    built.summary.total_virtual_sob_waits = compiled.total_virtual_sob_waits();

    auto handle = std::make_unique<fig_compiled_plan_t>();
    handle->owner = ctx->impl;
    handle->workspace_buf = c.find_containing_buffer(workspace_addr);
    handle->summary = built.summary;
    handle->workspace_addr = workspace_addr;
    handle->workspace_used_bytes = need_bytes;
    handle->compiled = std::move(compiled);
    if (need_bytes > 0u) {
      c.active_ws_claims.push_back(ActiveWorkspaceClaim{handle.get(), workspace_addr, need_bytes});
    }

    if (out_summary) *out_summary = handle->summary;
    *out_plan = handle.release();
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
    if (plan->owner) plan->owner->reap_completed();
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
    plan->last_run_ev = c.record_submission(
        /*read_addrs=*/{q_addr, k_cache_addr, v_cache_addr, plan->workspace_addr},
        /*write_addrs=*/{out_addr});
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
    return submit_append_paged_kv(
        *ctx->impl, key_addr, value_addr, dev_slots_addr, nnz,
        k_cache_addr, v_cache_addr, num_kv_heads, head_dim,
        max_num_pages, page_size, kv_layout);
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
    c.reap_completed();
    const size_t bytes = static_cast<size_t>(nnz) * sizeof(int32_t);
    gaudirt::Buffer slots_buf = c.dev->alloc_hbm(bytes);
    const uint64_t slots_addr = slots_buf.addr();
    c.dev->copy_h2d(slots_addr, host_slots, bytes);
    std::vector<gaudirt::Buffer> temps;
    temps.push_back(std::move(slots_buf));
    return submit_append_paged_kv(
        c, key_addr, value_addr, slots_addr, nnz,
        k_cache_addr, v_cache_addr, num_kv_heads, head_dim,
        max_num_pages, page_size, kv_layout, std::move(temps));
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

}  // extern "C"
