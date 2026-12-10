// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flashinfer_gaudi_capi.h"
#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/linear_attn_plan.hpp"
#include "gaudirt/ops/moe_plan.hpp"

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

gaudirt::ops::MoeConfig parse_moe_config(
    const fig_moe_config_t& cfg, const char* op_name);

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

inline size_t checked_mul_sz(size_t a, size_t b, const char* what) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(what) + ": byte size overflow");
  }
  return a * b;
}

inline size_t checked_add_sz(size_t a, size_t b, const char* what) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    throw std::invalid_argument(std::string(what) + ": byte size overflow");
  }
  return a + b;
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

struct OperandSpan {
  fig_addr_t addr{};
  size_t bytes = 0;
};

struct ExternalPin {
  void* opaque = nullptr;
  fig_release_fn_t release_fn = nullptr;

  ExternalPin(void* opq, fig_release_fn_t fn) noexcept
      : opaque(opq), release_fn(fn) {}
  ExternalPin(const ExternalPin&) = delete;
  ExternalPin& operator=(const ExternalPin&) = delete;

  ~ExternalPin() noexcept {
    if (release_fn) {
      try {
        release_fn(opaque);
      } catch (...) {
      }
    }
  }
};

struct PlanLease {
  std::atomic<uint64_t> topology_epoch{1ull};
  std::atomic<bool> alive{true};
  uint64_t workspace_addr = 0;
  size_t workspace_bytes = 0;
};

struct RecordedPlanDep {
  std::weak_ptr<PlanLease> lease;
  uint64_t expected_epoch = 0;
};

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
  std::vector<std::shared_ptr<ExternalPin>> keep_externals;
  std::vector<gaudirt::Buffer> temp_buffers;
};

struct TrackedPatchSlot {
  gaudirt::PatchSlot slot{};
  uint64_t current_addr = 0;
  size_t bound_bytes = 0;         // Explicit caller buffer_bytes (0 = unknown/check managed buf)
  size_t min_required_bytes = 0;  // Max(patch_offset + op_bytes) across all ops using this slot
  std::shared_ptr<FigBufferImpl> bound_buf;
  std::shared_ptr<ExternalPin> bound_ext;
  bool is_write = false;
  bool touched = false;
};

struct ActiveCaptureState {
  uint64_t capture_id = 0;
  size_t peak_sram_bytes = 0;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_read_bufs;
  std::vector<std::shared_ptr<FigBufferImpl>> fixed_write_bufs;
  std::vector<std::shared_ptr<ExternalPin>> fixed_exts;
  std::vector<RecordedPlanDep> recorded_plans;
  std::unordered_map<uint32_t, TrackedPatchSlot> patches;

  void reset() noexcept {
    capture_id = 0;
    peak_sram_bytes = 0;
    fixed_read_bufs.clear();
    fixed_write_bufs.clear();
    fixed_exts.clear();
    recorded_plans.clear();
    patches.clear();
  }
};

void push_unique_buf(std::vector<std::shared_ptr<FigBufferImpl>>& dst,
                     std::shared_ptr<FigBufferImpl> sp);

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

  // Active outer single-graph capture metadata (single source of truth across all frontends).
  ActiveCaptureState capture;

  // FIFO queue of in-flight async Compute submissions retaining touched device/external storage.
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
      const std::vector<std::shared_ptr<ExternalPin>>& fixed_exts,
      const std::unordered_map<uint32_t, TrackedPatchSlot>& patches);

  void track_op_operands(const std::vector<OperandSpan>& read_spans,
                         const std::vector<OperandSpan>& write_spans,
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
