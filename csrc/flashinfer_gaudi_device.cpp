// SPDX-License-Identifier: Apache-2.0
#include "flashinfer_gaudi_internal.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flashinfer_gaudi::detail {

namespace {

std::atomic<uint64_t> g_next_context_id{1ull};

uint32_t float_to_bits(float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

void push_unique_buf(std::vector<std::shared_ptr<FigBufferImpl>>& dst,
                     std::shared_ptr<FigBufferImpl> sp) {
  if (!sp) return;
  for (const auto& cur : dst) {
    if (cur.get() == sp.get()) return;
  }
  dst.push_back(std::move(sp));
}

struct ReqTopologyKey {
  uint32_t q_len = 0;
  uint32_t kv_len = 0;
  uint32_t q_start_offset = 0;
  uint32_t q_token_offset = 0;
  size_t gather_index_offset = 0;
  uint32_t head_groups_per_pass = 0;
  size_t sram_bytes_required = 0;

  bool operator==(const ReqTopologyKey&) const = default;
};

struct PlanTopologyKey {
  uint32_t num_q_heads = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t page_size = 0;
  uint32_t max_slots = 0;
  uint32_t tile_q = 0;
  uint32_t tile_k = 0;
  uint32_t effective_scale_bits = 0;
  uint32_t softcap_bits = 0;
  bool causal = false;
  int32_t window_size = 0;
  gaudirt::ops::KvLayout kv_layout = gaudirt::ops::KvLayout::NHD;
  size_t sram_mark = 0;
  size_t gather_index_count = 0;
  std::vector<ReqTopologyKey> reqs;

  bool operator==(const PlanTopologyKey&) const = default;
};

PlanTopologyKey make_plan_topology_key(const BuiltBatchPlan& built, size_t sram_mark) {
  PlanTopologyKey key{};
  const auto& scfg = built.plan.shared_cfg;
  key.num_q_heads = scfg.num_q_heads;
  key.num_kv_heads = scfg.num_kv_heads;
  key.head_dim = scfg.head_dim;
  key.page_size = built.summary.page_size;
  key.max_slots = built.max_slots;
  key.tile_q = built.summary.tile_q;
  key.tile_k = built.summary.tile_k;
  key.effective_scale_bits = float_to_bits(built.summary.effective_sm_scale);
  key.softcap_bits = float_to_bits(scfg.softcap);
  key.causal = scfg.causal;
  key.window_size = scfg.window_size;
  key.kv_layout = scfg.kv_layout;
  key.sram_mark = sram_mark;
  key.gather_index_count = built.plan.flat_gather_indices.size();
  key.reqs.reserve(built.plan.requests.size());
  for (size_t i = 0; i < built.plan.requests.size(); ++i) {
    const auto& rp = built.plan.requests[i];
    ReqTopologyKey rk{};
    rk.q_len = rp.cfg.q_len;
    rk.kv_len = rp.cfg.kv_len;
    rk.q_start_offset = rp.cfg.q_start_offset;
    rk.q_token_offset = built.plan.q_token_offsets[i];
    rk.gather_index_offset = built.plan.gather_index_offsets[i];
    rk.head_groups_per_pass = rp.head_groups_per_pass;
    rk.sram_bytes_required = rp.sram_bytes_required;
    key.reqs.push_back(rk);
  }
  return key;
}

}  // namespace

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
    // Unmanaged / external device pointer: drain compute producer before RX PDMA.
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
      submit_seq, ev, std::move(kept), std::move(temp_bufs)});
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
    const std::unordered_map<uint32_t, TrackedPatchSlot>& patches) {
  gaudirt::Event ev = stream.record();
  ++submit_seq;
  last_compute_ev = ev;

  std::vector<std::shared_ptr<FigBufferImpl>> kept;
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
  }

  inflight.push_back(InflightSubmission{submit_seq, ev, std::move(kept), {}});
  reap_completed();
  if (inflight.size() > kMaxInflightSubmissions) {
    if (inflight.front().ev.valid()) inflight.front().ev.sync();
    reap_completed();
  }
  return ev;
}

void FigContextImpl::track_op_operands(const std::vector<fig_addr_t>& read_refs,
                                       const std::vector<fig_addr_t>& write_refs,
                                       size_t op_sram_bytes) {
  if (stream.is_capturing()) {
    capture.peak_sram_bytes = std::max(capture.peak_sram_bytes, sram.used() + op_sram_bytes);
    auto track_one = [&](const fig_addr_t& r, bool is_write) {
      if (r.patch_id != 0u) {
        auto it = capture.patches.find(r.patch_id);
        if (it != capture.patches.end() && is_write) {
          it->second.is_write = true;
        }
      } else if (r.addr != 0ull) {
        if (auto sp = find_containing_buffer(r.addr)) {
          if (is_write) {
            push_unique_buf(capture.fixed_write_bufs, std::move(sp));
          } else {
            push_unique_buf(capture.fixed_read_bufs, std::move(sp));
          }
        }
      }
    };
    for (const auto& r : read_refs) track_one(r, /*is_write=*/false);
    for (const auto& w : write_refs) track_one(w, /*is_write=*/true);
    return;
  }

  std::vector<uint64_t> reads;
  std::vector<uint64_t> writes;
  reads.reserve(read_refs.size());
  writes.reserve(write_refs.size());
  for (const auto& r : read_refs) {
    if (r.addr != 0ull) reads.push_back(r.addr);
  }
  for (const auto& w : write_refs) {
    if (w.addr != 0ull) writes.push_back(w.addr);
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

namespace {

using namespace flashinfer_gaudi::detail;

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
  if (c.stream.is_capturing()) {
    c.track_op_operands(
        {{key_addr, 0, 0, 0}, {value_addr, 0, 0, 0}, {dev_slots_addr, 0, 0, 0}},
        {{k_cache_addr, 0, 0, 0}, {v_cache_addr, 0, 0, 0}});
  } else {
    c.record_submission(
        /*read_addrs=*/{key_addr, value_addr, dev_slots_addr},
        /*write_addrs=*/{k_cache_addr, v_cache_addr},
        std::move(temp_bufs));
  }
  return FIG_OK;
}

}  // namespace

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
  uint32_t max_slots = 0;
  gaudirt::ops::BatchAttentionPlan built_plan;
  PlanTopologyKey topology;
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

struct fig_graph_t {
  std::shared_ptr<FigContextImpl> owner;
  gaudirt::GraphExec exec;
  size_t peak_capture_sram_bytes = 0;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_read_bufs;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_write_bufs;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;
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

uint64_t fig_context_captured_tpc_ops(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->stream.captured_tpc_ops()) : 0ull;
}

uint64_t fig_context_captured_mme_ops(const fig_context_t* ctx) {
  return (ctx && ctx->impl) ? static_cast<uint64_t>(ctx->impl->stream.captured_mme_ops()) : 0ull;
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

int32_t fig_compiled_plan_create(fig_context_t* ctx,
                                 const fig_plan_request_t* req,
                                 uint64_t workspace_addr,
                                 size_t workspace_bytes,
                                 fig_compiled_plan_t** out_plan,
                                 fig_plan_summary_t* out_summary) {
  clear_last_error();
  if (!ctx || !ctx->impl || !req || !out_plan) {
    set_last_error("fig_compiled_plan_create: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_plan = nullptr;
  try {
    if (workspace_addr == 0ull) {
      throw std::invalid_argument("fig_compiled_plan_create: workspace_addr is null");
    }
    auto& c = *ctx->impl;
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          "fig_compiled_plan_create: cannot call plan() while stream is capturing; "
          "call plan() before entering ctx.graph(), then call wrapper.record() inside");
    }
    auto built = build_batch_plan(*req, c.sram.remaining());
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

    const size_t sram_mark = c.sram.used();
    PlanTopologyKey topo = make_plan_topology_key(built, sram_mark);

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
    handle->max_slots = built.max_slots;
    handle->built_plan = std::move(built.plan);
    handle->topology = std::move(topo);
    handle->compiled = std::move(compiled);
    if (need_bytes > 0u) {
      c.active_ws_claims.push_back(ActiveWorkspaceClaim{handle.get(), workspace_addr, need_bytes});
    }

    if (out_summary) *out_summary = handle->summary;
    *out_plan = handle.release();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_compiled_plan_update(fig_compiled_plan_t* plan,
                                 const fig_plan_request_t* req,
                                 size_t workspace_bytes,
                                 fig_plan_summary_t* out_summary,
                                 uint32_t* out_reused_graph) {
  clear_last_error();
  if (!plan || !plan->owner || !req) {
    set_last_error("fig_compiled_plan_update: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  if (out_reused_graph) *out_reused_graph = 0u;
  try {
    auto& c = *plan->owner;
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          "fig_compiled_plan_update: cannot call plan() while stream is capturing");
    }
    auto built = build_batch_plan(*req, c.sram.remaining());
    const size_t need_bytes = static_cast<size_t>(built.summary.gather_index_bytes);
    if (workspace_bytes < need_bytes) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: float_workspace_buffer too small (have " << workspace_bytes
          << " bytes, need >= " << need_bytes << " bytes for flat paged gather indices)";
      throw std::invalid_argument(oss.str());
    }
    if (need_bytes > 0u &&
        c.has_active_workspace_overlap(plan->workspace_addr, need_bytes, /*ignore_plan=*/plan)) {
      throw std::invalid_argument(
          "FlashInferGaudi: updated workspace gather region overlaps another active compiled plan");
    }

    const size_t sram_mark = c.sram.used();
    PlanTopologyKey new_topo = make_plan_topology_key(built, sram_mark);

    if (new_topo == plan->topology) {
      // Metadata-only fast path: page IDs changed while topology, shapes, config, and max_slots
      // stayed identical. Wait for any in-flight uses of this workspace, upload new gather indices,
      // and reuse the compiled GraphExec without recompiling.
      if (plan->last_run_ev.valid()) {
        plan->last_run_ev.sync();
      }
      if (need_bytes > 0u) {
        c.wait_for_host_write(plan->workspace_addr, need_bytes);
        c.dev->copy_h2d(plan->workspace_addr, built.plan.flat_gather_indices.data(), need_bytes);
      }
      built.summary.num_segments = static_cast<uint32_t>(plan->compiled.num_segments());
      built.summary.total_mme_ops = plan->compiled.total_mme_ops();
      built.summary.total_tpc_ops = plan->compiled.total_tpc_ops();
      built.summary.total_virtual_sob_waits = plan->compiled.total_virtual_sob_waits();

      plan->built_plan = std::move(built.plan);
      plan->summary = built.summary;
      plan->workspace_used_bytes = need_bytes;
      c.update_workspace_claim(plan, plan->workspace_addr, need_bytes);
      if (out_summary) *out_summary = plan->summary;
      if (out_reused_graph) *out_reused_graph = 1u;
      return FIG_OK;
    }

    // Structural rebuild path: compile replacement FIRST for strong exception safety.
    auto new_compiled = gaudirt::ops::CompiledAttention::compile_batch_paged(
        c.stream, c.cache, c.sram, built.plan, built.max_slots);

    if (plan->last_run_ev.valid()) {
      plan->last_run_ev.sync();
    }
    if (need_bytes > 0u) {
      c.wait_for_host_write(plan->workspace_addr, need_bytes);
      c.dev->copy_h2d(plan->workspace_addr, built.plan.flat_gather_indices.data(), need_bytes);
    }

    built.summary.num_segments = static_cast<uint32_t>(new_compiled.num_segments());
    built.summary.total_mme_ops = new_compiled.total_mme_ops();
    built.summary.total_tpc_ops = new_compiled.total_tpc_ops();
    built.summary.total_virtual_sob_waits = new_compiled.total_virtual_sob_waits();

    plan->compiled = std::move(new_compiled);
    plan->built_plan = std::move(built.plan);
    plan->topology = std::move(new_topo);
    plan->max_slots = built.max_slots;
    plan->summary = built.summary;
    plan->workspace_used_bytes = need_bytes;
    c.update_workspace_claim(plan, plan->workspace_addr, need_bytes);

    if (out_summary) *out_summary = plan->summary;
    if (out_reused_graph) *out_reused_graph = 0u;
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_compiled_plan_wait(fig_compiled_plan_t* plan) {
  clear_last_error();
  if (!plan) return FIG_OK;
  try {
    if (plan->last_run_ev.valid()) {
      plan->last_run_ev.sync();
    }
    if (plan->owner) plan->owner->reap_completed();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_compiled_plan_run(fig_compiled_plan_t* plan,
                              uint64_t q_addr,
                              uint64_t k_cache_addr,
                              uint64_t v_cache_addr,
                              uint64_t out_addr) {
  clear_last_error();
  if (!plan || !plan->owner) {
    set_last_error("fig_compiled_plan_run: null plan");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    auto& c = *plan->owner;
    if (c.stream.is_capturing()) {
      throw std::runtime_error(
          "fig_compiled_plan_run: cannot launch CompiledAttention during active capture; "
          "use wrapper.record() for single-segment plans or run multi-segment plans outside capture");
    }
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
    return translate_exception(e);
  }
}

int32_t fig_compiled_plan_record(fig_compiled_plan_t* plan,
                                 fig_addr_t q_addr,
                                 fig_addr_t k_cache_addr,
                                 fig_addr_t v_cache_addr,
                                 fig_addr_t out_addr) {
  clear_last_error();
  if (!plan || !plan->owner) {
    set_last_error("fig_compiled_plan_record: null plan");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    auto& c = *plan->owner;
    if (!c.stream.is_capturing()) {
      throw std::invalid_argument(
          "fig_compiled_plan_record: must be called inside active capture (with ctx.graph())");
    }
    if (plan->compiled.num_segments() != 1u) {
      std::ostringstream oss;
      oss << "fig_compiled_plan_record: multi-segment paged attention ("
          << plan->compiled.num_segments()
          << " segments) cannot be recorded into a single outer GraphExec; "
             "execute standalone via wrapper.run() outside capture";
      throw UnsupportedError(oss.str());
    }
    const fig_addr_t ws_ref{plan->workspace_addr, 0ull, 0u, 0ll};
    gaudirt::ops::batch_paged_attention_sram(
        c.stream, c.cache, c.sram, plan->built_plan,
        to_addr_ref(q_addr),
        to_addr_ref(k_cache_addr),
        to_addr_ref(v_cache_addr),
        to_addr_ref(ws_ref),
        plan->max_slots,
        to_addr_ref(out_addr));
    c.track_op_operands(
        {q_addr, k_cache_addr, v_cache_addr, ws_ref},
        {out_addr},
        plan->built_plan.max_sram_bytes_required);
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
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
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("fig_append_paged_kv_dev_slots: null ctx");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    return submit_append_paged_kv(
        *ctx->impl, key_addr, value_addr, dev_slots_addr, nnz,
        k_cache_addr, v_cache_addr, num_kv_heads, head_dim,
        max_num_pages, page_size, kv_layout);
  } catch (const std::exception& e) {
    return translate_exception(e);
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
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("fig_append_paged_kv_host_slots: null ctx");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (nnz == 0u) return FIG_OK;
    if (!host_slots) {
      throw std::invalid_argument("fig_append_paged_kv_host_slots: host_slots is null");
    }
    auto& c = *ctx->impl;
    if (c.stream.is_capturing()) {
      throw std::invalid_argument(
          "fig_append_paged_kv_host_slots: cannot allocate temporary host-slot buffer during capture; "
          "upload slots before capture and call append_paged_kv_cache_with_slots()");
    }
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
    return translate_exception(e);
  }
}

// =============================================================================
// Composable Outer Single-Graph Capture & Replay
// =============================================================================

int32_t fig_capture_begin(fig_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->impl) {
    set_last_error("fig_capture_begin: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    c.stream.begin_capture();
    c.capture.reset();
    c.capture.active = true;
    c.capture.peak_sram_bytes = c.sram.used();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_capture_param_addr(fig_context_t* ctx,
                               uint64_t initial_addr,
                               fig_addr_t* out_param) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_param) {
    set_last_error("fig_capture_param_addr: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    auto& c = *ctx->impl;
    gaudirt::AddrRef ref = c.stream.param_addr(initial_addr);
    TrackedPatchSlot ps{};
    ps.slot = ref.slot();
    ps.current_addr = initial_addr;
    if (initial_addr != 0ull) {
      ps.bound_buf = c.find_containing_buffer(initial_addr);
    }
    ps.is_write = false;
    c.capture.patches[ref.patch_id] = std::move(ps);

    out_param->addr = ref.addr;
    out_param->graph_id = ref.graph_id;
    out_param->patch_id = ref.patch_id;
    out_param->patch_offset = ref.patch_offset;
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_capture_end(fig_context_t* ctx, fig_graph_t** out_graph) {
  clear_last_error();
  if (!ctx || !ctx->impl || !out_graph) {
    set_last_error("fig_capture_end: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_graph = nullptr;
  try {
    auto& c = *ctx->impl;
    ActiveCaptureState cap = std::move(c.capture);
    c.capture.reset();
    gaudirt::GraphExec exec = c.stream.end_capture();

    auto g = std::make_unique<fig_graph_t>();
    g->owner = ctx->impl;
    g->exec = std::move(exec);
    g->peak_capture_sram_bytes = cap.peak_sram_bytes;
    g->fixed_read_bufs = std::move(cap.fixed_read_bufs);
    g->fixed_write_bufs = std::move(cap.fixed_write_bufs);
    g->patches = std::move(cap.patches);
    *out_graph = g.release();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void fig_capture_abort(fig_context_t* ctx) {
  if (!ctx || !ctx->impl) return;
  ctx->impl->stream.abort_capture();
  ctx->impl->capture.reset();
}

int32_t fig_graph_set_addr(fig_graph_t* graph,
                           fig_addr_t param,
                           uint64_t new_addr) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("fig_graph_set_addr: null graph");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (param.patch_id == 0u || param.graph_id == 0ull) {
      throw std::invalid_argument("fig_graph_set_addr: param is not a valid PatchParam");
    }
    if (param.patch_offset != 0ll) {
      throw std::invalid_argument(
          "fig_graph_set_addr: must bind the base PatchParam (patch_offset == 0), not a sliced view");
    }
    const gaudirt::PatchSlot slot{param.graph_id, param.patch_id};
    graph->exec.set_addr(slot, new_addr);
    auto it = graph->patches.find(param.patch_id);
    if (it != graph->patches.end()) {
      it->second.current_addr = new_addr;
      it->second.bound_buf = (new_addr != 0ull) ? graph->owner->find_containing_buffer(new_addr) : nullptr;
    }
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_graph_launch(fig_context_t* ctx, fig_graph_t* graph) {
  clear_last_error();
  if (!ctx || !ctx->impl || !graph || !graph->owner) {
    set_last_error("fig_graph_launch: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (graph->owner.get() != ctx->impl.get()) {
      throw std::invalid_argument(
          "fig_graph_launch: graph belongs to a different native GaudiContext");
    }
    auto& c = *ctx->impl;
    c.stream.launch(graph->exec);
    c.record_graph_submission(graph->fixed_read_bufs, graph->fixed_write_bufs, graph->patches);
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_graph_stats(const fig_graph_t* graph, fig_graph_stats_t* out_stats) {
  clear_last_error();
  if (!graph || !out_stats) {
    set_last_error("fig_graph_stats: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  out_stats->num_mme_ops = static_cast<uint64_t>(graph->exec.num_mme_ops());
  out_stats->num_tpc_ops = static_cast<uint64_t>(graph->exec.num_tpc_ops());
  out_stats->num_edma_ops = static_cast<uint64_t>(graph->exec.num_edma_ops());
  out_stats->num_virtual_sob_waits = static_cast<uint64_t>(graph->exec.num_virtual_sob_waits());
  out_stats->immutable_blob_bytes = static_cast<uint64_t>(graph->exec.immutable_blob_bytes());
  out_stats->patched_blob_bytes = static_cast<uint64_t>(graph->exec.patched_blob_bytes());
  out_stats->peak_capture_sram_bytes = static_cast<uint64_t>(graph->peak_capture_sram_bytes);
  return FIG_OK;
}

void fig_graph_destroy(fig_graph_t* graph) {
  delete graph;
}

}  // extern "C"
