// SPDX-License-Identifier: Apache-2.0
// Composable outer single-graph Stream Capture, PatchSlot capacity enforcement,
// recorded-plan topology lease checks, and hot-patched replay.
#include "flashinfer_gaudi_internal.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace flashinfer_gaudi::detail;

std::atomic<uint64_t> g_next_capture_id{1ull};

size_t managed_avail_bytes(const std::shared_ptr<FigBufferImpl>& buf, uint64_t addr) noexcept {
  if (!buf || addr < buf->base_addr) return 0u;
  const uint64_t off = addr - buf->base_addr;
  return (off < buf->size) ? static_cast<size_t>(buf->size - off) : 0u;
}

}  // namespace

struct fig_graph_t {
  std::shared_ptr<FigContextImpl> owner;
  gaudirt::GraphExec exec;
  size_t peak_capture_sram_bytes = 0;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_read_bufs;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_write_bufs;
  std::vector<std::shared_ptr<ExternalPin>> fixed_exts;
  std::vector<RecordedPlanDep> recorded_plans;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;
};

extern "C" {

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
    c.capture.capture_id = g_next_capture_id.fetch_add(1ull, std::memory_order_relaxed);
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
    g->fixed_exts = std::move(cap.fixed_exts);
    g->recorded_plans = std::move(cap.recorded_plans);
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

int32_t fig_graph_set_addr_checked(fig_graph_t* graph,
                                   fig_addr_t param,
                                   uint64_t new_addr,
                                   size_t buffer_bytes,
                                   void* external_opaque,
                                   fig_release_fn_t external_release_fn) {
  clear_last_error();
  if (!graph || !graph->owner) {
    set_last_error("fig_graph_set_addr_checked: null graph");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    if (param.patch_id == 0u || param.graph_id == 0ull) {
      throw std::invalid_argument("fig_graph_set_addr: param is not a valid PatchParam");
    }
    if (param.patch_offset != 0ll) {
      throw std::invalid_argument(
          "fig_graph_set_addr: must bind the root PatchParam (patch_offset == 0), not a sliced view");
    }
    auto it = graph->patches.find(param.patch_id);
    if (it == graph->patches.end() || it->second.slot.graph_id != param.graph_id) {
      throw std::invalid_argument("fig_graph_set_addr: PatchParam does not belong to this graph");
    }

    auto managed = (new_addr != 0ull) ? graph->owner->find_containing_buffer(new_addr) : nullptr;
    const size_t req_bytes = it->second.min_required_bytes;
    if (req_bytes > 0u) {
      if (new_addr == 0ull) {
        throw std::invalid_argument("fig_graph_set_addr: cannot bind null address to active PatchSlot");
      }
      if (managed) {
        const size_t m_avail = managed_avail_bytes(managed, new_addr);
        const size_t eff_avail = (buffer_bytes > 0u) ? std::min(m_avail, buffer_bytes) : m_avail;
        if (eff_avail < req_bytes) {
          std::ostringstream oss;
          oss << "fig_graph_set_addr: buffer too small for PatchSlot #" << param.patch_id
              << " (have " << eff_avail << " bytes, graph requires >= " << req_bytes << " bytes)";
          throw std::invalid_argument(oss.str());
        }
      } else if (buffer_bytes > 0u && buffer_bytes < req_bytes) {
        std::ostringstream oss;
        oss << "fig_graph_set_addr: external buffer too small for PatchSlot #" << param.patch_id
            << " (have " << buffer_bytes << " bytes, graph requires >= " << req_bytes << " bytes)";
        throw std::invalid_argument(oss.str());
      }
    }

    // Mutate GraphExec only AFTER capacity validation passes; prior binding stays intact on error.
    const gaudirt::PatchSlot slot{param.graph_id, param.patch_id};
    graph->exec.set_addr(slot, new_addr);

    it->second.current_addr = new_addr;
    it->second.bound_bytes = buffer_bytes;
    it->second.bound_buf = std::move(managed);
    it->second.bound_ext = external_release_fn
                               ? std::make_shared<ExternalPin>(external_opaque, external_release_fn)
                               : nullptr;
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_graph_set_addr(fig_graph_t* graph,
                           fig_addr_t param,
                           uint64_t new_addr) {
  return fig_graph_set_addr_checked(graph, param, new_addr, 0u, nullptr, nullptr);
}

uint64_t fig_graph_slot_required_bytes(const fig_graph_t* graph, fig_addr_t param) {
  if (!graph || param.patch_id == 0u) return 0ull;
  auto it = graph->patches.find(param.patch_id);
  if (it == graph->patches.end() || it->second.slot.graph_id != param.graph_id) return 0ull;
  return static_cast<uint64_t>(it->second.min_required_bytes);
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
    if (c.stream.is_capturing()) {
      throw std::runtime_error("fig_graph_launch: cannot launch GraphExec during active capture");
    }

    // 1. Verify all recorded paged-attention plans still match their captured topology epoch
    //    and have not been destroyed / handed over to another wrapper.
    for (const auto& dep : graph->recorded_plans) {
      auto lease = dep.lease.lock();
      if (!lease || !lease->alive.load(std::memory_order_acquire)) {
        throw std::runtime_error(
            "fig_graph_launch: recorded paged-attention plan was destroyed or released its workspace; "
            "re-capture outer graph");
      }
      const uint64_t cur_epoch = lease->topology_epoch.load(std::memory_order_acquire);
      if (cur_epoch != dep.expected_epoch) {
        std::ostringstream oss;
        oss << "fig_graph_launch: recorded paged-attention plan topology changed (captured epoch="
            << dep.expected_epoch << ", current epoch=" << cur_epoch
            << "); structural plan() updates require re-capturing the outer graph";
        throw std::runtime_error(oss.str());
      }
    }

    // 2. Verify all touched PatchSlots hold valid buffers covering their full required byte span
    //    (protects both initial bindings and re-bound addresses uniformly).
    for (const auto& kv : graph->patches) {
      const auto& ps = kv.second;
      if (!ps.touched || ps.min_required_bytes == 0u) continue;
      if (ps.current_addr == 0ull) {
        std::ostringstream oss;
        oss << "fig_graph_launch: PatchSlot #" << kv.first << " is unbound (addr == 0)";
        throw std::invalid_argument(oss.str());
      }
      if (ps.bound_buf) {
        const size_t m_avail = managed_avail_bytes(ps.bound_buf, ps.current_addr);
        const size_t eff_avail = (ps.bound_bytes > 0u) ? std::min(m_avail, ps.bound_bytes) : m_avail;
        if (eff_avail < ps.min_required_bytes) {
          std::ostringstream oss;
          oss << "fig_graph_launch: PatchSlot #" << kv.first << " bound buffer too small (have "
              << eff_avail << " bytes, graph requires >= " << ps.min_required_bytes << " bytes)";
          throw std::invalid_argument(oss.str());
        }
      } else if (ps.bound_bytes > 0u && ps.bound_bytes < ps.min_required_bytes) {
        std::ostringstream oss;
        oss << "fig_graph_launch: PatchSlot #" << kv.first << " external buffer too small (have "
            << ps.bound_bytes << " bytes, graph requires >= " << ps.min_required_bytes << " bytes)";
        throw std::invalid_argument(oss.str());
      }
    }

    c.stream.launch(graph->exec);
    c.record_graph_submission(
        graph->fixed_read_bufs, graph->fixed_write_bufs, graph->fixed_exts, graph->patches);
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
