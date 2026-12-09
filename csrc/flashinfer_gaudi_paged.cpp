// SPDX-License-Identifier: Apache-2.0
// Paged-attention compiled plan lifecycle, metadata-only GraphExec reuse, topology epoch
// leases for outer single-graph capture, and composable paged KV-cache append.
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

namespace {

using namespace flashinfer_gaudi::detail;

uint32_t float_to_bits(float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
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

int32_t submit_append_paged_kv(FigContextImpl& c,
                               fig_addr_t key_addr,
                               fig_addr_t value_addr,
                               fig_addr_t dev_slots_addr,
                               uint32_t nnz,
                               fig_addr_t k_cache_addr,
                               fig_addr_t v_cache_addr,
                               uint32_t num_kv_heads,
                               uint32_t head_dim,
                               uint32_t max_num_pages,
                               uint32_t page_size,
                               uint32_t kv_layout,
                               std::vector<gaudirt::Buffer> temp_bufs = {}) {
  if (nnz == 0u) return FIG_OK;
  if (!c.stream.is_capturing()) {
    require_eager_fixed(key_addr, "append_paged_kv");
    require_eager_fixed(value_addr, "append_paged_kv");
    require_eager_fixed(dev_slots_addr, "append_paged_kv");
    require_eager_fixed(k_cache_addr, "append_paged_kv");
    require_eager_fixed(v_cache_addr, "append_paged_kv");
  }
  auto is_absent = [](const fig_addr_t& a) { return a.patch_id == 0u && a.addr == 0ull; };
  if (is_absent(key_addr) || is_absent(value_addr) || is_absent(dev_slots_addr) ||
      is_absent(k_cache_addr) || is_absent(v_cache_addr)) {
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
                                 to_addr_ref(key_addr),
                                 to_addr_ref(value_addr),
                                 to_addr_ref(dev_slots_addr),
                                 to_addr_ref(k_cache_addr),
                                 to_addr_ref(v_cache_addr),
                                 nnz, num_kv_heads, head_dim,
                                 static_cast<uint32_t>(max_slots64),
                                 lay, page_size);
  if (c.stream.is_capturing()) {
    const size_t kv_in_bytes = checked_mul_sz(
        checked_mul_sz(nnz, num_kv_heads, "append_paged_kv"),
        checked_mul_sz(head_dim, 2u, "append_paged_kv"),
        "append_paged_kv");
    const size_t slots_bytes = checked_mul_sz(nnz, sizeof(int32_t), "append_paged_kv");
    const size_t cache_bytes = checked_mul_sz(
        checked_mul_sz(static_cast<size_t>(max_slots64), num_kv_heads, "append_paged_kv"),
        checked_mul_sz(head_dim, 2u, "append_paged_kv"),
        "append_paged_kv");
    c.track_op_operands(
        {{key_addr, kv_in_bytes}, {value_addr, kv_in_bytes}, {dev_slots_addr, slots_bytes}},
        {{k_cache_addr, cache_bytes}, {v_cache_addr, cache_bytes}});
  } else {
    c.record_submission(
        /*read_addrs=*/{key_addr.addr, value_addr.addr, dev_slots_addr.addr},
        /*write_addrs=*/{k_cache_addr.addr, v_cache_addr.addr},
        std::move(temp_bufs));
  }
  return FIG_OK;
}

}  // namespace

struct fig_compiled_plan_t {
  std::shared_ptr<FigContextImpl> owner;
  std::shared_ptr<FigBufferImpl> workspace_buf;
  std::shared_ptr<PlanLease> lease;
  fig_plan_summary_t summary{};
  uint64_t workspace_addr = 0;
  size_t workspace_used_bytes = 0;
  uint32_t max_slots = 0;
  gaudirt::ops::BatchAttentionPlan built_plan;
  PlanTopologyKey topology;
  gaudirt::ops::CompiledAttention compiled;
  gaudirt::Event last_run_ev;

  ~fig_compiled_plan_t() {
    if (lease) {
      lease->alive.store(false, std::memory_order_release);
    }
    if (last_run_ev.valid()) {
      try {
        last_run_ev.sync();
      } catch (...) {
      }
    }
    if (owner) {
      // Also drain any in-flight outer GraphExec reading this workspace BEFORE releasing
      // the exclusive workspace claim to another wrapper.
      if (workspace_addr != 0ull && workspace_used_bytes > 0u) {
        try {
          owner->wait_for_host_write(workspace_addr, workspace_used_bytes);
        } catch (...) {
        }
      }
      owner->release_workspace_claim(this);
      try {
        owner->reap_completed();
      } catch (...) {
      }
    }
  }
};

extern "C" {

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

    auto lease = std::make_shared<PlanLease>();
    lease->workspace_addr = workspace_addr;
    lease->workspace_bytes = need_bytes;

    auto handle = std::make_unique<fig_compiled_plan_t>();
    handle->owner = ctx->impl;
    handle->workspace_buf = c.find_containing_buffer(workspace_addr);
    handle->lease = std::move(lease);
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
      // stayed identical. Keep lease->topology_epoch unchanged so outer graphs remain valid.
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
      if (plan->lease) plan->lease->workspace_bytes = need_bytes;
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
    const size_t drain_bytes = std::max(plan->workspace_used_bytes, need_bytes);
    if (drain_bytes > 0u) {
      c.wait_for_host_write(plan->workspace_addr, drain_bytes);
    }
    if (need_bytes > 0u) {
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
    if (plan->lease) {
      plan->lease->workspace_bytes = need_bytes;
      plan->lease->topology_epoch.fetch_add(1ull, std::memory_order_acq_rel);
    }
    c.update_workspace_claim(plan, plan->workspace_addr, need_bytes);

    if (out_summary) *out_summary = plan->summary;
    if (out_reused_graph) *out_reused_graph = 0u;
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t fig_compiled_plan_topology_epoch(const fig_compiled_plan_t* plan) {
  return (plan && plan->lease) ? plan->lease->topology_epoch.load(std::memory_order_acquire) : 0ull;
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

    const auto& scfg = plan->built_plan.shared_cfg;
    const size_t q_bytes = checked_mul_sz(
        checked_mul_sz(plan->built_plan.total_q_tokens, scfg.num_q_heads, "compiled_plan_record"),
        checked_mul_sz(scfg.head_dim, 2u, "compiled_plan_record"),
        "compiled_plan_record");
    const size_t kv_bytes = checked_mul_sz(
        checked_mul_sz(plan->max_slots, scfg.num_kv_heads, "compiled_plan_record"),
        checked_mul_sz(scfg.head_dim, 2u, "compiled_plan_record"),
        "compiled_plan_record");
    c.track_op_operands(
        {{q_addr, q_bytes},
         {k_cache_addr, kv_bytes},
         {v_cache_addr, kv_bytes},
         {ws_ref, plan->workspace_used_bytes}},
        {{out_addr, q_bytes}},
        plan->built_plan.max_sram_bytes_required);
    if (plan->lease) {
      c.capture.recorded_plans.push_back(RecordedPlanDep{
          plan->lease, plan->lease->topology_epoch.load(std::memory_order_acquire)});
    }
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void fig_compiled_plan_destroy(fig_compiled_plan_t* plan) {
  delete plan;
}

int32_t fig_append_paged_kv_dev_slots(fig_context_t* ctx,
                                      fig_addr_t key_addr,
                                      fig_addr_t value_addr,
                                      fig_addr_t dev_slots_addr,
                                      uint32_t nnz,
                                      fig_addr_t k_cache_addr,
                                      fig_addr_t v_cache_addr,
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
        c,
        fig_addr_t{key_addr, 0ull, 0u, 0ll},
        fig_addr_t{value_addr, 0ull, 0u, 0ll},
        fig_addr_t{slots_addr, 0ull, 0u, 0ll},
        nnz,
        fig_addr_t{k_cache_addr, 0ull, 0u, 0ll},
        fig_addr_t{v_cache_addr, 0ull, 0u, 0ll},
        num_kv_heads, head_dim,
        max_num_pages, page_size, kv_layout, std::move(temps));
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

}  // extern "C"
