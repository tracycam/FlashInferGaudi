// SPDX-License-Identifier: Apache-2.0
// Shared native Gaudi2 execution context, managed HBM buffer registry, external-pin
// lifetime tracking, and synchronized host<->device transfers.
#include "flashinfer_gaudi_internal.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flashinfer_gaudi::detail {

namespace {

std::atomic<uint64_t> g_next_context_id{1ull};

}  // namespace

void push_unique_buf(std::vector<std::shared_ptr<FigBufferImpl>>& dst,
                     std::shared_ptr<FigBufferImpl> sp) {
  if (!sp) return;
  for (const auto& cur : dst) {
    if (cur.get() == sp.get()) return;
  }
  dst.push_back(std::move(sp));
}

FigContextImpl::FigContextImpl(uint32_t mod_id, gaudirt::ops::KernelCacheOptions opts)
    : context_id(g_next_context_id.fetch_add(1ull, std::memory_order_relaxed)),
      module_id(mod_id),
      dev(gaudirt::Device::open(mod_id)),
      stream(*dev, gaudirt::StreamKind::Compute, 0u),
      cache(*dev, std::move(opts)),
      sram(dev->sram_arena()) {}

FigContextImpl::~FigContextImpl() {
  try {
    if (stream.is_capturing()) {
      stream.abort_capture();
    }
    capture.reset();
    stream.sync();
  } catch (...) {
    // Destructor must not throw; Stream::~Stream handles drain safety.
  }
  completed_seq = submit_seq;
  inflight.clear();
  live_buffers.clear();
  hbm_allocated_bytes = 0u;
}

void FigContextImpl::unregister_buffer(uint64_t addr, size_t bytes,
                                       const FigBufferImpl* tag) noexcept {
  auto it = live_buffers.find(addr);
  if (it != live_buffers.end() && it->second.tag == tag) {
    live_buffers.erase(it);
  }
  hbm_allocated_bytes =
      (hbm_allocated_bytes >= bytes) ? (hbm_allocated_bytes - bytes) : 0u;
}

std::vector<std::shared_ptr<FigBufferImpl>> FigContextImpl::find_overlapping_buffers(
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

std::shared_ptr<FigBufferImpl> FigContextImpl::find_containing_buffer(uint64_t addr) {
  auto hits = find_overlapping_buffers(addr, 1u);
  return hits.empty() ? nullptr : std::move(hits.front());
}

bool FigContextImpl::has_active_workspace_overlap(
    uint64_t addr, size_t bytes, const fig_compiled_plan_t* ignore_plan) const {
  for (const auto& c : active_ws_claims) {
    if (c.plan == ignore_plan) continue;
    if (intervals_overlap_u64(c.addr, c.bytes, addr, bytes)) return true;
  }
  return false;
}

void FigContextImpl::release_workspace_claim(const fig_compiled_plan_t* plan) noexcept {
  active_ws_claims.erase(
      std::remove_if(active_ws_claims.begin(), active_ws_claims.end(),
                     [plan](const ActiveWorkspaceClaim& c) { return c.plan == plan; }),
      active_ws_claims.end());
}

void FigContextImpl::update_workspace_claim(const fig_compiled_plan_t* plan,
                                            uint64_t addr, size_t bytes) {
  release_workspace_claim(plan);
  if (bytes > 0u) {
    active_ws_claims.push_back(ActiveWorkspaceClaim{plan, addr, bytes});
  }
}

void FigContextImpl::reap_completed() {
  while (!inflight.empty() && inflight.front().ev.is_complete()) {
    completed_seq = inflight.front().seq;
    inflight.pop_front();
  }
}

void FigContextImpl::wait_for_readback(uint64_t addr, size_t bytes) {
  auto bufs = find_overlapping_buffers(addr, bytes);
  if (!bufs.empty()) {
    for (const auto& b : bufs) {
      if (b->last_write_ev.valid()) b->last_write_ev.sync();
    }
  } else if (last_compute_ev.valid()) {
    last_compute_ev.sync();
  }
  reap_completed();
}

void FigContextImpl::wait_for_host_write(uint64_t addr, size_t bytes) {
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

gaudirt::Event FigContextImpl::record_submission(const std::vector<uint64_t>& read_addrs,
                                                 const std::vector<uint64_t>& write_addrs,
                                                 std::vector<gaudirt::Buffer> temp_bufs) {
  gaudirt::Event ev = stream.record();
  ++submit_seq;
  last_compute_ev = ev;

  std::vector<std::shared_ptr<FigBufferImpl>> kept;
  auto retain_addr = [&](uint64_t addr, bool is_write) {
    if (auto sp = find_containing_buffer(addr)) {
      sp->last_use_ev = ev;
      if (is_write) sp->last_write_ev = ev;
      push_unique_buf(kept, std::move(sp));
    }
  };
  for (uint64_t a : read_addrs) retain_addr(a, /*is_write=*/false);
  for (uint64_t a : write_addrs) retain_addr(a, /*is_write=*/true);

  inflight.push_back(InflightSubmission{
      submit_seq, ev, std::move(kept), {}, std::move(temp_bufs)});
  reap_completed();
  if (inflight.size() > kMaxInflightSubmissions) {
    if (inflight.front().ev.valid()) inflight.front().ev.sync();
    reap_completed();
  }
  return ev;
}

gaudirt::Event FigContextImpl::record_graph_submission(
    const std::vector<std::shared_ptr<FigBufferImpl>>& fixed_reads,
    const std::vector<std::shared_ptr<FigBufferImpl>>& fixed_writes,
    const std::vector<std::shared_ptr<ExternalPin>>& fixed_exts,
    const std::unordered_map<uint32_t, TrackedPatchSlot>& patches) {
  gaudirt::Event ev = stream.record();
  ++submit_seq;
  last_compute_ev = ev;

  std::vector<std::shared_ptr<FigBufferImpl>> kept;
  std::vector<std::shared_ptr<ExternalPin>> kept_exts = fixed_exts;
  auto retain_buf = [&](const std::shared_ptr<FigBufferImpl>& sp, bool is_write) {
    if (!sp) return;
    sp->last_use_ev = ev;
    if (is_write) sp->last_write_ev = ev;
    push_unique_buf(kept, sp);
  };
  for (const auto& b : fixed_reads) retain_buf(b, /*is_write=*/false);
  for (const auto& b : fixed_writes) retain_buf(b, /*is_write=*/true);
  for (const auto& kv : patches) {
    const auto& ps = kv.second;
    if (ps.bound_buf) {
      retain_buf(ps.bound_buf, ps.is_write);
    } else if (ps.current_addr != 0ull) {
      retain_buf(find_containing_buffer(ps.current_addr), ps.is_write);
    }
    if (ps.bound_ext) {
      kept_exts.push_back(ps.bound_ext);
    }
  }

  inflight.push_back(InflightSubmission{
      submit_seq, ev, std::move(kept), std::move(kept_exts), {}});
  reap_completed();
  if (inflight.size() > kMaxInflightSubmissions) {
    if (inflight.front().ev.valid()) inflight.front().ev.sync();
    reap_completed();
  }
  return ev;
}

void FigContextImpl::track_op_operands(const std::vector<OperandSpan>& read_spans,
                                       const std::vector<OperandSpan>& write_spans,
                                       size_t op_sram_bytes) {
  if (stream.is_capturing()) {
    capture.peak_sram_bytes = std::max(capture.peak_sram_bytes, sram.used() + op_sram_bytes);
    auto track_one = [&](const OperandSpan& sp, bool is_write) {
      const fig_addr_t& r = sp.addr;
      if (r.patch_id != 0u) {
        if (r.patch_offset < 0ll) {
          throw std::invalid_argument("PatchParam byte offset must be >= 0");
        }
        auto it = capture.patches.find(r.patch_id);
        if (it != capture.patches.end()) {
          it->second.touched = true;
          if (is_write) it->second.is_write = true;
          const size_t need = checked_add_sz(
              static_cast<size_t>(r.patch_offset), sp.bytes, "PatchParam span");
          if (need > it->second.min_required_bytes) {
            it->second.min_required_bytes = need;
          }
        }
      } else if (r.addr != 0ull) {
        if (auto buf = find_containing_buffer(r.addr)) {
          if (is_write) {
            push_unique_buf(capture.fixed_write_bufs, std::move(buf));
          } else {
            push_unique_buf(capture.fixed_read_bufs, std::move(buf));
          }
        }
      }
    };
    for (const auto& s : read_spans) track_one(s, /*is_write=*/false);
    for (const auto& s : write_spans) track_one(s, /*is_write=*/true);
    return;
  }

  std::vector<uint64_t> reads;
  std::vector<uint64_t> writes;
  reads.reserve(read_spans.size());
  writes.reserve(write_spans.size());
  for (const auto& s : read_spans) {
    if (s.addr.addr != 0ull) reads.push_back(s.addr.addr);
  }
  for (const auto& s : write_spans) {
    if (s.addr.addr != 0ull) writes.push_back(s.addr.addr);
  }
  record_submission(reads, writes);
}

void FigContextImpl::sync() {
  stream.sync();
  completed_seq = submit_seq;
  inflight.clear();
}

FigBufferImpl::~FigBufferImpl() {
  if (auto sp = owner_weak.lock()) {
    sp->unregister_buffer(base_addr, size, this);
  }
}

}  // namespace flashinfer_gaudi::detail

using namespace flashinfer_gaudi::detail;

struct fig_buffer_t {
  std::shared_ptr<FigContextImpl> owner;
  std::shared_ptr<FigBufferImpl> impl;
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
  try {
    gaudirt::ops::KernelCacheOptions opts{};
    if (aot_dir && aot_dir[0] != '\0') opts.aot_kernel_dir = aot_dir;
    if (include_dir && include_dir[0] != '\0') opts.include_dir = include_dir;
    if (cache_dir && cache_dir[0] != '\0') opts.jit_cache_dir = cache_dir;
    auto impl = std::make_shared<FigContextImpl>(module_id, std::move(opts));
    *out_ctx = new fig_context_t{std::move(impl)};
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_context_retain(fig_context_t* ctx, fig_context_t** out_ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_ctx) {
    set_last_error("fig_context_retain: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_ctx = nullptr;
  try {
    ctx->impl->handle_refcount.fetch_add(1u, std::memory_order_relaxed);
    *out_ctx = new fig_context_t{ctx->impl};
    return FIG_OK;
  } catch (const std::exception& e) {
    ctx->impl->handle_refcount.fetch_sub(1u, std::memory_order_relaxed);
    return translate_exception(e);
  }
}

void fig_context_destroy(fig_context_t* ctx) {
  if (!ctx) return;
  if (ctx->impl) {
    const uint32_t prev = ctx->impl->handle_refcount.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev == 1u) {
      try {
        if (ctx->impl->stream.is_capturing()) {
          ctx->impl->stream.abort_capture();
          ctx->impl->capture.reset();
        }
        ctx->impl->sync();
      } catch (...) {
      }
    }
  }
  delete ctx;
}

uint64_t fig_context_id(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->context_id : 0ull;
}

uint32_t fig_context_module_id(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? ctx->impl->module_id : 0u;
}

uint32_t fig_context_handle_count(const fig_context_t* ctx) {
  return (ctx && ctx->impl)
             ? ctx->impl->handle_refcount.load(std::memory_order_acquire)
             : 0u;
}

int32_t fig_context_sync(fig_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("fig_context_sync: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    ctx->impl->sync();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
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

uint64_t fig_context_sram_used(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->sram.used()) : 0ull;
}

uint64_t fig_context_hbm_allocated_bytes(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->hbm_allocated_bytes) : 0ull;
}

uint64_t fig_context_hbm_peak_bytes(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->hbm_peak_bytes) : 0ull;
}

int32_t fig_context_is_capturing(const fig_context_t* ctx) {
  return (ctx && ctx->impl && ctx->impl->stream.is_capturing()) ? 1 : 0;
}

uint64_t fig_context_capture_id(const fig_context_t* ctx) {
  return (ctx && ctx->impl && ctx->impl->stream.is_capturing())
             ? ctx->impl->capture.capture_id
             : 0ull;
}

uint64_t fig_context_captured_tpc_ops(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->stream.captured_tpc_ops()) : 0ull;
}

uint64_t fig_context_captured_mme_ops(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->stream.captured_mme_ops()) : 0ull;
}

int32_t fig_context_pin_external(fig_context_t* ctx,
                                 uint64_t expected_capture_id,
                                 void* opaque,
                                 fig_release_fn_t release_fn) {
  clear_last_error();
  if (!ctx || !ctx->impl || !release_fn) {
    set_last_error("fig_context_pin_external: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    if (expected_capture_id != 0ull) {
      if (!c.stream.is_capturing() || c.capture.capture_id != expected_capture_id) {
        throw std::invalid_argument(
            "fig_context_pin_external: expected_capture_id does not match active capture");
      }
      c.capture.fixed_exts.push_back(std::make_shared<ExternalPin>(opaque, release_fn));
      return FIG_OK;
    }
    if (c.stream.is_capturing()) {
      throw std::invalid_argument(
          "fig_context_pin_external: context is capturing; pass active capture_id");
    }
    auto pin = std::make_shared<ExternalPin>(opaque, release_fn);
    if (!c.inflight.empty()) {
      c.inflight.back().keep_externals.push_back(std::move(pin));
    }
    // If inflight is empty (already completed or no-op), `pin` releases immediately on return.
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_buffer_alloc(fig_context_t* ctx, size_t bytes, fig_buffer_t** out_buf) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_buf) {
    set_last_error("fig_buffer_alloc: null argument");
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
    c.hbm_allocated_bytes += bimpl->size;
    if (c.hbm_allocated_bytes > c.hbm_peak_bytes) {
      c.hbm_peak_bytes = c.hbm_allocated_bytes;
    }
    *out_buf = new fig_buffer_t{ctx->impl, std::move(bimpl)};
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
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
  clear_last_error();
  if (!ctx || !ctx->impl || dst_addr == 0ull || (bytes > 0u && !src)) {
    set_last_error("fig_copy_h2d: null argument");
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
    return translate_exception(e);
  }
}

int32_t fig_copy_d2h(fig_context_t* ctx, void* dst, uint64_t src_addr, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || src_addr == 0ull || (bytes > 0u && !dst)) {
    set_last_error("fig_copy_d2h: null argument");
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
    return translate_exception(e);
  }
}

int32_t fig_memset_u32(fig_context_t* ctx, uint64_t dst_addr, uint32_t value, size_t bytes) {
  clear_last_error();
  if (!ctx || !ctx->impl || dst_addr == 0ull) {
    set_last_error("fig_memset_u32: null argument");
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
    return translate_exception(e);
  }
}

}  // extern "C"
