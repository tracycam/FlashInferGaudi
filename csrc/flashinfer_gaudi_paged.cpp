// SPDX-License-Identifier: Apache-2.0
// Paged-attention compiled plan lifecycle, metadata-only GraphExec reuse, generic
// grt_lease_t workspace/epoch leases for outer single-graph capture, and paged KV append.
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

int32_t submit_append_paged_kv(grt_context_t* grt,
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
  if (nnz == 0u) return FIG_OK;
  gaudirt::capi::ContextLock lk(grt);
  auto& stream = gaudirt::capi::stream(grt);
  auto& cache = gaudirt::capi::kernel_cache(grt);
  if (!stream.is_capturing()) {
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
  const size_t kv_in_bytes = checked_mul_sz(
      checked_mul_sz(nnz, num_kv_heads, "append_paged_kv"),
      checked_mul_sz(head_dim, 2u, "append_paged_kv"),
      "append_paged_kv");
  const size_t slots_bytes = checked_mul_sz(nnz, sizeof(int32_t), "append_paged_kv");
  const size_t cache_bytes = checked_mul_sz(
      checked_mul_sz(static_cast<size_t>(max_slots64), num_kv_heads, "append_paged_kv"),
      checked_mul_sz(head_dim, 2u, "append_paged_kv"),
      "append_paged_kv");
  PreparedOpScope prep_op(
      grt,
      {{key_addr, kv_in_bytes}, {value_addr, kv_in_bytes}, {dev_slots_addr, slots_bytes}},
      {{k_cache_addr, cache_bytes}, {v_cache_addr, cache_bytes}});
  gaudirt::ops::kv_store_inplace(stream, cache,
                                 to_addr_ref(key_addr),
                                 to_addr_ref(value_addr),
                                 to_addr_ref(dev_slots_addr),
                                 to_addr_ref(k_cache_addr),
                                 to_addr_ref(v_cache_addr),
                                 nnz, num_kv_heads, head_dim,
                                 static_cast<uint32_t>(max_slots64),
                                 lay, page_size);
  prep_op.commit();
  return FIG_OK;
}

}  // namespace

struct fig_compiled_plan_t {
  grt_context_t* owner = nullptr;
  grt_lease_t* lease = nullptr;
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
    if (lease) {
      // Drains any in-flight outer GraphExec uses of this workspace, invalidates future outer
      // launches bound to this lease, and releases the exclusive interval claim.
      grt_lease_destroy(lease);
      lease = nullptr;
    }
    if (owner) {
      close_grt_context_logged(owner, "~fig_compiled_plan_t");
      owner = nullptr;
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
  if (!ctx || !ctx->grt || !req || !out_plan) {
    set_last_error("fig_compiled_plan_create: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_plan = nullptr;
  try {
    if (workspace_addr == 0ull) {
      throw std::invalid_argument("fig_compiled_plan_create: workspace_addr is null");
    }
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    auto& stream = gaudirt::capi::stream(grt);
    auto& cache = gaudirt::capi::kernel_cache(grt);
    auto& sram = gaudirt::capi::sram_arena(grt);
    if (stream.is_capturing()) {
      throw std::runtime_error(
          "fig_compiled_plan_create: cannot call plan() while stream is capturing; "
          "call plan() before entering ctx.graph(), then call wrapper.record() inside");
    }
    auto built = build_batch_plan(*req, sram.remaining());
    const size_t need_bytes = static_cast<size_t>(built.summary.gather_index_bytes);
    if (workspace_bytes < need_bytes) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: float_workspace_buffer too small (have " << workspace_bytes
          << " bytes, need >= " << need_bytes << " bytes for flat paged gather indices)";
      throw std::invalid_argument(oss.str());
    }

    // Claim exclusive lease first so concurrent overlapping wrappers fail fast before compiling.
    grt_lease_t* raw_lease = nullptr;
    const int32_t lease_rc = grt_lease_create(grt, workspace_addr, need_bytes, &raw_lease);
    if (lease_rc != GRT_OK) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: workspace gather region overlaps an active compiled plan ("
          << grt_last_error() << ")";
      throw std::invalid_argument(oss.str());
    }
    std::unique_ptr<grt_lease_t, decltype(&grt_lease_destroy)> lease_guard(
        raw_lease, &grt_lease_destroy);

    const size_t sram_mark = sram.used();
    PlanTopologyKey topo = make_plan_topology_key(built, sram_mark);

    auto compiled = gaudirt::ops::CompiledAttention::compile_batch_paged(
        stream, cache, sram, built.plan, built.max_slots);

    if (need_bytes > 0u) {
      check_grt_throw(grt_lease_wait_and_copy_h2d(
          lease_guard.get(), built.plan.flat_gather_indices.data(), need_bytes, need_bytes));
    }

    built.summary.num_segments = static_cast<uint32_t>(compiled.num_segments());
    built.summary.total_mme_ops = compiled.total_mme_ops();
    built.summary.total_tpc_ops = compiled.total_tpc_ops();
    built.summary.total_virtual_sob_waits = compiled.total_virtual_sob_waits();

    grt_context_t* retained_owner = nullptr;
    check_grt_throw(grt_context_retain(grt, &retained_owner));

    auto handle = std::make_unique<fig_compiled_plan_t>();
    handle->owner = retained_owner;
    handle->lease = lease_guard.release();
    handle->summary = built.summary;
    handle->workspace_addr = workspace_addr;
    handle->workspace_used_bytes = need_bytes;
    handle->max_slots = built.max_slots;
    handle->built_plan = std::move(built.plan);
    handle->topology = std::move(topo);
    handle->compiled = std::move(compiled);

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
  if (!plan || !plan->owner || !plan->lease || !req) {
    set_last_error("fig_compiled_plan_update: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  if (out_reused_graph) *out_reused_graph = 0u;
  try {
    grt_context_t* grt = plan->owner;
    gaudirt::capi::ContextLock lk(grt);
    auto& stream = gaudirt::capi::stream(grt);
    auto& cache = gaudirt::capi::kernel_cache(grt);
    auto& sram = gaudirt::capi::sram_arena(grt);
    if (stream.is_capturing()) {
      throw std::runtime_error(
          "fig_compiled_plan_update: cannot call plan() while stream is capturing");
    }
    auto built = build_batch_plan(*req, sram.remaining());
    const size_t need_bytes = static_cast<size_t>(built.summary.gather_index_bytes);
    if (workspace_bytes < need_bytes) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: float_workspace_buffer too small (have " << workspace_bytes
          << " bytes, need >= " << need_bytes << " bytes for flat paged gather indices)";
      throw std::invalid_argument(oss.str());
    }

    const size_t sram_mark = sram.used();
    PlanTopologyKey new_topo = make_plan_topology_key(built, sram_mark);

    if (new_topo == plan->topology) {
      // Metadata-only fast path: page IDs changed while topology, shapes, config, and max_slots
      // stayed identical. Keep lease topology_epoch unchanged so outer graphs remain valid.
      check_grt_throw(grt_lease_update(plan->lease, need_bytes, /*bump_epoch=*/0u));
      if (plan->last_run_ev.valid()) {
        plan->last_run_ev.sync();
      }
      if (need_bytes > 0u) {
        check_grt_throw(grt_lease_wait_and_copy_h2d(
            plan->lease, built.plan.flat_gather_indices.data(), need_bytes,
            std::max(plan->workspace_used_bytes, need_bytes)));
      }
      built.summary.num_segments = static_cast<uint32_t>(plan->compiled.num_segments());
      built.summary.total_mme_ops = plan->compiled.total_mme_ops();
      built.summary.total_tpc_ops = plan->compiled.total_tpc_ops();
      built.summary.total_virtual_sob_waits = plan->compiled.total_virtual_sob_waits();

      plan->built_plan = std::move(built.plan);
      plan->summary = built.summary;
      plan->workspace_used_bytes = need_bytes;
      if (out_summary) *out_summary = plan->summary;
      if (out_reused_graph) *out_reused_graph = 1u;
      return FIG_OK;
    }

    // Structural rebuild path: compile replacement FIRST for strong exception safety.
    auto new_compiled = gaudirt::ops::CompiledAttention::compile_batch_paged(
        stream, cache, sram, built.plan, built.max_slots);

    // Validate resize & bump epoch atomically; if overlap fails, old plan & epoch remain intact.
    const size_t prev_bytes = plan->workspace_used_bytes;
    check_grt_throw(grt_lease_update(plan->lease, need_bytes, /*bump_epoch=*/1u));

    if (plan->last_run_ev.valid()) {
      plan->last_run_ev.sync();
    }
    const size_t drain_bytes = std::max(prev_bytes, need_bytes);
    if (drain_bytes > 0u) {
      check_grt_throw(grt_lease_wait_and_copy_h2d(
          plan->lease,
          need_bytes > 0u ? built.plan.flat_gather_indices.data() : nullptr,
          need_bytes, drain_bytes));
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

    if (out_summary) *out_summary = plan->summary;
    if (out_reused_graph) *out_reused_graph = 0u;
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

uint64_t fig_compiled_plan_topology_epoch(const fig_compiled_plan_t* plan) {
  return (plan && plan->lease) ? grt_lease_epoch(plan->lease) : 0ull;
}

int32_t fig_compiled_plan_wait(fig_compiled_plan_t* plan) {
  clear_last_error();
  if (!plan) return FIG_OK;
  try {
    if (plan->last_run_ev.valid()) {
      plan->last_run_ev.sync();
    }
    if (plan->owner) (void)grt_context_poll_completed_seq(plan->owner);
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
    grt_context_t* grt = plan->owner;
    gaudirt::capi::ContextLock lk(grt);
    auto& stream = gaudirt::capi::stream(grt);
    if (stream.is_capturing()) {
      throw std::runtime_error(
          "fig_compiled_plan_run: cannot launch CompiledAttention during active capture; "
          "use wrapper.record() for single-segment plans or run multi-segment plans outside capture");
    }
    const fig_addr_t q_ref{q_addr, 0ull, 0u, 0ll};
    const fig_addr_t k_ref{k_cache_addr, 0ull, 0u, 0ll};
    const fig_addr_t v_ref{v_cache_addr, 0ull, 0u, 0ll};
    const fig_addr_t ws_ref{plan->workspace_addr, 0ull, 0u, 0ll};
    const fig_addr_t out_ref{out_addr, 0ull, 0u, 0ll};
    {
      PreparedOpScope prep_op(
          grt,
          {{q_ref, q_addr ? 1u : 0u},
           {k_ref, k_cache_addr ? 1u : 0u},
           {v_ref, v_cache_addr ? 1u : 0u},
           {ws_ref, plan->workspace_addr ? (plan->workspace_used_bytes ? plan->workspace_used_bytes : 1u) : 0u}},
          {{out_ref, out_addr ? 1u : 0u}});
      plan->compiled.launch_paged(stream,
                                  q_addr,
                                  k_cache_addr,
                                  v_cache_addr,
                                  plan->workspace_addr,
                                  out_addr);
      prep_op.commit();
    }
    plan->last_run_ev = stream.record();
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
    grt_context_t* grt = plan->owner;
    gaudirt::capi::ContextLock lk(grt);
    auto& stream = gaudirt::capi::stream(grt);
    auto& cache = gaudirt::capi::kernel_cache(grt);
    auto& sram = gaudirt::capi::sram_arena(grt);
    if (!stream.is_capturing()) {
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
    const auto& scfg = plan->built_plan.shared_cfg;
    const size_t q_bytes = checked_mul_sz(
        checked_mul_sz(plan->built_plan.total_q_tokens, scfg.num_q_heads, "compiled_plan_record"),
        checked_mul_sz(scfg.head_dim, 2u, "compiled_plan_record"),
        "compiled_plan_record");
    const size_t kv_bytes = checked_mul_sz(
        checked_mul_sz(plan->max_slots, scfg.num_kv_heads, "compiled_plan_record"),
        checked_mul_sz(scfg.head_dim, 2u, "compiled_plan_record"),
        "compiled_plan_record");
    {
      PreparedOpScope prep_op(
          grt,
          {{q_addr, q_bytes},
           {k_cache_addr, kv_bytes},
           {v_cache_addr, kv_bytes},
           {ws_ref, plan->workspace_used_bytes}},
          {{out_addr, q_bytes}},
          plan->built_plan.max_sram_bytes_required);
      gaudirt::ops::batch_paged_attention_sram(
          stream, cache, sram, plan->built_plan,
          to_addr_ref(q_addr),
          to_addr_ref(k_cache_addr),
          to_addr_ref(v_cache_addr),
          to_addr_ref(ws_ref),
          plan->max_slots,
          to_addr_ref(out_addr));
      prep_op.commit();
    }
    if (plan->lease) {
      check_grt_throw(grt_lease_attach_to_capture(grt, plan->lease));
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
  if (!ctx || !ctx->grt) {
    set_last_error("fig_append_paged_kv_dev_slots: null ctx");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    return submit_append_paged_kv(
        ctx->grt, key_addr, value_addr, dev_slots_addr, nnz,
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
  if (!ctx || !ctx->grt) {
    set_last_error("fig_append_paged_kv_host_slots: null ctx");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (nnz == 0u) return FIG_OK;
    if (!host_slots) {
      throw std::invalid_argument("fig_append_paged_kv_host_slots: host_slots is null");
    }
    grt_context_t* grt = ctx->grt;
    if (grt_context_is_capturing(grt) == 1) {
      throw std::invalid_argument(
          "fig_append_paged_kv_host_slots: cannot allocate temporary host-slot buffer during capture; "
          "upload slots before capture and call append_paged_kv_cache_with_slots()");
    }
    (void)grt_context_poll_completed_seq(grt);
    const size_t bytes = checked_mul_sz(nnz, sizeof(int32_t), "fig_append_paged_kv_host_slots");
    grt_buffer_t* raw_slots = nullptr;
    check_grt_throw(grt_buffer_alloc(grt, bytes, &raw_slots));
    ScopedGrtBuffer slots_buf(raw_slots);
    const uint64_t slots_addr = grt_buffer_addr(slots_buf.get());
    check_grt_throw(grt_copy_h2d(grt, slots_addr, host_slots, bytes));
    // `submit_append_paged_kv` prepares retention on `slots_buf` via `grt`'s buffer registry
    // before launch, so releasing `slots_buf` on return keeps HBM alive until completion/close.
    return submit_append_paged_kv(
        grt,
        fig_addr_t{key_addr, 0ull, 0u, 0ll},
        fig_addr_t{value_addr, 0ull, 0u, 0ll},
        fig_addr_t{slots_addr, 0ull, 0u, 0ll},
        nnz,
        fig_addr_t{k_cache_addr, 0ull, 0u, 0ll},
        fig_addr_t{v_cache_addr, 0ull, 0u, 0ll},
        num_kv_heads, head_dim,
        max_num_pages, page_size, kv_layout);
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_paged_attention_dynamic(fig_context_t* ctx,
                                    const fig_dynamic_paged_config_t* cfg,
                                    fig_addr_t q_addr,
                                    fig_addr_t k_cache_addr,
                                    fig_addr_t v_cache_addr,
                                    fig_addr_t block_tables_addr,
                                    fig_addr_t seq_lens_addr,
                                    fig_addr_t out_addr) {
  clear_last_error();
  if (!ctx || !ctx->grt || !cfg) {
    set_last_error("fig_paged_attention_dynamic: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    auto& stream = gaudirt::capi::stream(grt);
    auto& cache = gaudirt::capi::kernel_cache(grt);
    auto& sram = gaudirt::capi::sram_arena(grt);
    if (!stream.is_capturing()) {
      require_eager_fixed(q_addr, "paged_attention_dynamic");
      require_eager_fixed(k_cache_addr, "paged_attention_dynamic");
      require_eager_fixed(v_cache_addr, "paged_attention_dynamic");
      require_eager_fixed(block_tables_addr, "paged_attention_dynamic");
      require_eager_fixed(seq_lens_addr, "paged_attention_dynamic");
      require_eager_fixed(out_addr, "paged_attention_dynamic");
    }
    if (cfg->kv_layout != FIG_KV_NHD && cfg->kv_layout != FIG_KV_HND) {
      throw std::invalid_argument("fig_paged_attention_dynamic: invalid kv_layout");
    }
    if (cfg->window_left < -1) {
      throw std::invalid_argument("fig_paged_attention_dynamic: window_left must be >= -1");
    }
    gaudirt::ops::AttentionConfig acfg{};
    acfg.num_q_heads = cfg->num_qo_heads;
    acfg.num_kv_heads = cfg->num_kv_heads;
    acfg.head_dim = cfg->head_dim;
    acfg.q_len = cfg->q_len;
    acfg.kv_len = cfg->kv_bucket_len;
    acfg.tile_q = cfg->tile_q;
    acfg.tile_k = cfg->tile_k;
    acfg.use_custom_scale = (cfg->has_sm_scale != 0u);
    acfg.scale = acfg.use_custom_scale ? cfg->sm_scale : 0.0f;
    acfg.softcap = cfg->logits_soft_cap;
    acfg.causal = (cfg->causal != 0u);
    acfg.window_size = (cfg->window_left >= 0) ? (cfg->window_left + 1) : 0;
    acfg.q_start_offset = cfg->q_start_offset;
    acfg.dynamic_kv_len = true;
    acfg.q_layout = gaudirt::ops::KvLayout::NHD;
    acfg.kv_layout =
        (cfg->kv_layout == FIG_KV_HND) ? gaudirt::ops::KvLayout::HND : gaudirt::ops::KvLayout::NHD;
    acfg.out_layout = gaudirt::ops::KvLayout::NHD;

    const size_t rem_sram = sram.remaining();
    const size_t aligned_rem = (rem_sram >= 256u) ? (rem_sram & ~size_t{255u}) : 0u;
    const auto plan = gaudirt::ops::AttentionPlan::plan_auto(acfg, aligned_rem);

    const size_t q_bytes = checked_mul_sz(
        checked_mul_sz(static_cast<size_t>(cfg->batch_size) * cfg->q_len, cfg->num_qo_heads, "paged_attention_dynamic"),
        checked_mul_sz(cfg->head_dim, 2u, "paged_attention_dynamic"),
        "paged_attention_dynamic");
    const size_t kv_bytes = checked_mul_sz(
        checked_mul_sz(static_cast<size_t>(cfg->max_num_pages) * cfg->page_size, cfg->num_kv_heads, "paged_attention_dynamic"),
        checked_mul_sz(cfg->head_dim, 2u, "paged_attention_dynamic"),
        "paged_attention_dynamic");
    const size_t bt_bytes = checked_mul_sz(
        static_cast<size_t>(cfg->batch_size) * cfg->max_blocks_per_seq,
        sizeof(int32_t), "paged_attention_dynamic");
    const size_t sl_bytes = checked_mul_sz(
        cfg->batch_size, sizeof(int32_t), "paged_attention_dynamic");
    PreparedOpScope prep_op(
        grt,
        {{q_addr, q_bytes},
         {k_cache_addr, kv_bytes},
         {v_cache_addr, kv_bytes},
         {block_tables_addr, bt_bytes},
         {seq_lens_addr, sl_bytes}},
        {{out_addr, q_bytes}},
        plan.sram_bytes_required);
    gaudirt::ops::paged_attention_dynamic_sram(
        stream, cache, sram, plan, cfg->batch_size,
        to_addr_ref(q_addr),
        to_addr_ref(k_cache_addr),
        to_addr_ref(v_cache_addr),
        to_addr_ref(block_tables_addr),
        cfg->max_blocks_per_seq,
        to_addr_ref(seq_lens_addr),
        cfg->page_size,
        cfg->max_num_pages,
        to_addr_ref(out_addr),
        cfg->derive_q_start != 0u);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

}  // extern "C"
