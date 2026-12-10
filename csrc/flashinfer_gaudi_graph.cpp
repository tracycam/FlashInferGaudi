// SPDX-License-Identifier: Apache-2.0
// Thin delegation from FlashInferGaudi graph capture/replay C ABI to GaudiRT L3a libgaudirt_c.so.
#include "flashinfer_gaudi_internal.hpp"

using namespace flashinfer_gaudi::detail;

struct fig_graph_t {
  grt_graph_t* grt = nullptr;
};

extern "C" {

int32_t fig_capture_begin(fig_context_t* ctx) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_capture_begin: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_capture_begin(ctx->grt));
}

int32_t fig_capture_param_addr(fig_context_t* ctx,
                               uint64_t initial_addr,
                               fig_addr_t* out_param) {
  clear_last_error();
  if (!ctx || !ctx->grt || !out_param) {
    set_last_error("fig_capture_param_addr: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  grt_addr_t gp{};
  const int32_t rc = grt_capture_param_addr(ctx->grt, initial_addr, &gp);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  *out_param = from_grt_addr(gp);
  return FIG_OK;
}

int32_t fig_capture_end(fig_context_t* ctx, fig_graph_t** out_graph) {
  clear_last_error();
  if (!ctx || !ctx->grt || !out_graph) {
    set_last_error("fig_capture_end: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_graph = nullptr;
  grt_graph_t* gg = nullptr;
  const int32_t rc = grt_capture_end(ctx->grt, &gg);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  *out_graph = new fig_graph_t{gg};
  return FIG_OK;
}

void fig_capture_abort(fig_context_t* ctx) {
  if (!ctx || !ctx->grt) return;
  grt_capture_abort(ctx->grt);
}

int32_t fig_graph_set_addr_checked(fig_graph_t* graph,
                                   fig_addr_t param,
                                   uint64_t new_addr,
                                   size_t buffer_bytes,
                                   void* external_opaque,
                                   fig_release_fn_t external_release_fn) {
  clear_last_error();
  if (!graph || !graph->grt) {
    set_last_error("fig_graph_set_addr_checked: null graph");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_graph_set_addr_checked(
      graph->grt, to_grt_addr(param), new_addr, buffer_bytes,
      external_opaque, external_release_fn));
}

int32_t fig_graph_set_addr(fig_graph_t* graph,
                           fig_addr_t param,
                           uint64_t new_addr) {
  return fig_graph_set_addr_checked(graph, param, new_addr, 0u, nullptr, nullptr);
}

uint64_t fig_graph_slot_required_bytes(const fig_graph_t* graph, fig_addr_t param) {
  return (graph && graph->grt) ? grt_graph_slot_required_bytes(graph->grt, to_grt_addr(param)) : 0ull;
}

int32_t fig_graph_launch(fig_context_t* ctx, fig_graph_t* graph) {
  clear_last_error();
  if (!ctx || !ctx->grt || !graph || !graph->grt) {
    set_last_error("fig_graph_launch: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  return propagate_grt_status(grt_graph_launch(ctx->grt, graph->grt));
}

int32_t fig_graph_stats(const fig_graph_t* graph, fig_graph_stats_t* out_stats) {
  clear_last_error();
  if (!graph || !graph->grt || !out_stats) {
    set_last_error("fig_graph_stats: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  grt_graph_stats_t gs{};
  const int32_t rc = grt_graph_stats(graph->grt, &gs);
  if (rc != GRT_OK) return propagate_grt_status(rc);
  out_stats->num_mme_ops = gs.num_mme_ops;
  out_stats->num_tpc_ops = gs.num_tpc_ops;
  out_stats->num_edma_ops = gs.num_edma_ops;
  out_stats->num_virtual_sob_waits = gs.num_virtual_sob_waits;
  out_stats->immutable_blob_bytes = gs.immutable_blob_bytes;
  out_stats->patched_blob_bytes = gs.patched_blob_bytes;
  out_stats->peak_capture_sram_bytes = gs.peak_capture_sram_bytes;
  return FIG_OK;
}

void fig_graph_destroy(fig_graph_t* graph) {
  if (!graph) return;
  grt_graph_destroy(graph->grt);
  delete graph;
}

}  // extern "C"
