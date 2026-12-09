// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flashinfer_gaudi_capi.h"
#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/linear_attn_plan.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef FLASHINFER_GAUDI_WITH_DEVICE
#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/ops.hpp"
#include "gaudirt/stream.hpp"
#endif

namespace flashinfer_gaudi::detail {

struct UnsupportedError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

void clear_last_error() noexcept;
void set_last_error(const std::string& msg) noexcept;
int32_t translate_exception(const std::exception& e) noexcept;

struct BuiltBatchPlan {
  gaudirt::ops::BatchAttentionPlan plan;
  fig_plan_summary_t summary{};
  uint32_t max_slots = 0;
};

BuiltBatchPlan build_batch_plan(const fig_plan_request_t& req,
                                size_t default_sram_bytes);

gaudirt::DType parse_fig_dtype(uint32_t dt, const char* op_name);

gaudirt::ops::DeltaRuleConfig parse_delta_rule_config(
    const fig_delta_rule_config_t& cfg, const char* op_name);

#ifdef FLASHINFER_GAUDI_WITH_DEVICE

constexpr size_t kMaxInflightSubmissions = 256u;

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len,
                                  uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  const uint64_t a_end = (a_len > std::numeric_limits<uint64_t>::max() - a0)
                             ? std::numeric_limits<uint64_t>::max()
                             : (a0 + a_len);
  const uint64_t b_end = (b_len > std::numeric_limits<uint64_t>::max() - b0)
                             ? std::numeric_limits<uint64_t>::max()
                             : (b0 + b_len);
  return a0 < b_end && b0 < a_end;
}

inline gaudirt::AddrRef to_addr_ref(const fig_addr_t& a) noexcept {
  if (a.patch_id != 0u) {
    return gaudirt::AddrRef(a.addr, a.graph_id, a.patch_id, a.patch_offset);
  }
  return gaudirt::AddrRef(a.addr);
}

inline void require_eager_fixed(const fig_addr_t& a, const char* op_name) {
  if (a.patch_id != 0u) {
    throw std::invalid_argument(
        std::string(op_name) + ": PatchParam cannot be used outside active capture");
  }
}

struct FigContextImpl;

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

struct TrackedPatchSlot {
  gaudirt::PatchSlot slot{};
  uint64_t current_addr = 0;
  std::shared_ptr<FigBufferImpl> bound_buf;
  bool is_write = false;
};

struct ActiveCaptureState {
  bool active = false;
  size_t peak_sram_bytes = 0;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_read_bufs;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_write_bufs;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;

  void reset() noexcept {
    active = false;
    peak_sram_bytes = 0;
    fixed_read_bufs.clear();
    fixed_write_bufs.clear();
    patches.clear();
  }
};

struct FigContextImpl {
  uint64_t context_id = 0;
  uint32_t module_id = 0;
  std::atomic<uint32_t> handle_refcount{1u};

  std::unique_ptr<gaudirt::Device> dev;
  gaudirt::Stream stream;
  gaudirt::ops::KernelCache cache;
  gaudirt::SramArena sram;

  // Live managed HBM allocations ordered by base_addr (non-owning weak refs).
  std::map<uint64_t, LiveBufEntry> live_buffers;
  size_t hbm_allocated_bytes = 0;
  size_t hbm_peak_bytes = 0;

  // Exclusive workspace intervals owned by live compiled plans.
  std::vector<ActiveWorkspaceClaim> active_ws_claims;

  // Active outer single-graph capture metadata.
  ActiveCaptureState capture;

  // FIFO queue of in-flight async Compute submissions retaining touched device storage.
  std::deque<InflightSubmission> inflight;
  uint64_t submit_seq = 0;
  uint64_t completed_seq = 0;
  gaudirt::Event last_compute_ev;

  FigContextImpl(uint32_t mod_id, gaudirt::ops::KernelCacheOptions opts);
  ~FigContextImpl();

  void unregister_buffer(uint64_t addr, size_t bytes, const FigBufferImpl* tag) noexcept;
  std::vector<std::shared_ptr<FigBufferImpl>> find_overlapping_buffers(uint64_t addr, size_t bytes);
  std::shared_ptr<FigBufferImpl> find_containing_buffer(uint64_t addr);
  bool has_active_workspace_overlap(uint64_t addr, size_t bytes,
                                    const fig_compiled_plan_t* ignore_plan = nullptr) const;
  void release_workspace_claim(const fig_compiled_plan_t* plan) noexcept;
  void update_workspace_claim(const fig_compiled_plan_t* plan, uint64_t addr, size_t bytes);
  void reap_completed();
  void wait_for_readback(uint64_t addr, size_t bytes);
  void wait_for_host_write(uint64_t addr, size_t bytes);

  gaudirt::Event record_submission(const std::vector<uint64_t>& read_addrs,
                                   const std::vector<uint64_t>& write_addrs,
                                   std::vector<gaudirt::Buffer> temp_bufs = {});

  gaudirt::Event record_graph_submission(
      const std::vector<std::shared_ptr<FigBufferImpl>>& fixed_reads,
      const std::vector<std::shared_ptr<FigBufferImpl>>& fixed_writes,
      const std::unordered_map<uint32_t, TrackedPatchSlot>& patches);

  void track_op_operands(const std::vector<fig_addr_t>& read_refs,
                         const std::vector<fig_addr_t>& write_refs,
                         size_t op_sram_bytes = 0u);

  void sync();
};

#endif  // FLASHINFER_GAUDI_WITH_DEVICE

}  // namespace flashinfer_gaudi::detail

#ifdef FLASHINFER_GAUDI_WITH_DEVICE
struct fig_context_t {
  std::shared_ptr<flashinfer_gaudi::detail::FigContextImpl> impl;
};
#endif
