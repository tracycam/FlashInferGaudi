// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flashinfer_gaudi_capi.h"
#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/linear_attn_plan.hpp"
#include "gaudirt/ops/moe_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef FLASHINFER_GAUDI_WITH_DEVICE
#include "gaudirt/c_api.h"
#include "gaudirt/c_interop.hpp"
#include "gaudirt/ops/ops.hpp"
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

inline grt_addr_t to_grt_addr(const fig_addr_t& a) noexcept {
  return grt_addr_t{a.addr, a.graph_id, a.patch_id, a.patch_offset};
}

inline fig_addr_t from_grt_addr(const grt_addr_t& a) noexcept {
  return fig_addr_t{a.addr, a.graph_id, a.patch_id, a.patch_offset};
}

inline void require_eager_fixed(const fig_addr_t& a, const char* op_name) {
  if (a.patch_id != 0u) {
    throw std::invalid_argument(
        std::string(op_name) + ": PatchParam cannot be used outside active capture");
  }
}

inline int32_t propagate_grt_status(int32_t rc) noexcept {
  if (rc == GRT_OK) return FIG_OK;
  const char* msg = grt_last_error();
  if (msg && msg[0] != '\0') {
    set_last_error(msg);
  }
  if (rc == GRT_ERR_INVALID_ARG) return FIG_ERR_INVALID_ARG;
  if (rc == GRT_ERR_UNSUPPORTED) return FIG_ERR_UNSUPPORTED;
  return FIG_ERR_RUNTIME;
}

inline void check_grt_throw(int32_t rc) {
  if (rc == GRT_OK) return;
  const char* msg = grt_last_error();
  const std::string text = (msg && msg[0] != '\0') ? std::string(msg) : "GaudiRT C API error";
  if (rc == GRT_ERR_INVALID_ARG) throw std::invalid_argument(text);
  if (rc == GRT_ERR_UNSUPPORTED) throw UnsupportedError(text);
  throw std::runtime_error(text);
}

struct OperandSpan {
  fig_addr_t addr{};
  size_t bytes = 0;
};

// Unified RAII Prepare -> Submit -> Commit/Abort scope over GaudiRT v20007
// `grt_context_{prepare,commit,abort}_op`. Holds `grt_context_lock(grt)` (reentrant)
// and pre-allocates buffer retention strictly BEFORE any hardware command is emitted
// (stack-buffered for <= 16 spans per side).
class PreparedOpScope {
 public:
  PreparedOpScope(grt_context_t* grt,
                  const OperandSpan* r_in,
                  size_t r_in_len,
                  const OperandSpan* w_in,
                  size_t w_in_len,
                  size_t op_sram_bytes = 0u)
      : grt_(grt) {
    if (!grt) {
      throw std::invalid_argument("PreparedOpScope: grt context is null");
    }
    grt_context_lock(grt);
    try {
      constexpr size_t kStackSpans = 16u;
      grt_operand_span_t r_stack[kStackSpans];
      grt_operand_span_t w_stack[kStackSpans];
      std::vector<grt_operand_span_t> r_heap;
      std::vector<grt_operand_span_t> w_heap;
      auto pack = [](const OperandSpan* src, size_t len, grt_operand_span_t* sbuf,
                     std::vector<grt_operand_span_t>& hbuf,
                     const grt_operand_span_t** out_p, size_t* out_n) {
        size_t cnt = 0u;
        for (size_t i = 0u; i < len; ++i) {
          if (src[i].bytes > 0u) ++cnt;
        }
        grt_operand_span_t* dst = sbuf;
        if (cnt > kStackSpans) {
          hbuf.resize(cnt);
          dst = hbuf.data();
        }
        size_t k = 0u;
        for (size_t i = 0u; i < len; ++i) {
          if (src[i].bytes > 0u) {
            dst[k++] = grt_operand_span_t{to_grt_addr(src[i].addr), src[i].bytes};
          }
        }
        *out_p = (k > 0u) ? dst : nullptr;
        *out_n = k;
      };
      const grt_operand_span_t* r_ptr = nullptr;
      const grt_operand_span_t* w_ptr = nullptr;
      size_t r_len = 0u;
      size_t w_len = 0u;
      pack(r_in, r_in_len, r_stack, r_heap, &r_ptr, &r_len);
      pack(w_in, w_in_len, w_stack, w_heap, &w_ptr, &w_len);
      check_grt_throw(grt_context_prepare_op(grt, r_ptr, r_len, w_ptr, w_len, op_sram_bytes));
      active_ = true;
    } catch (...) {
      grt_context_unlock(grt);
      grt_ = nullptr;
      throw;
    }
  }

  PreparedOpScope(grt_context_t* grt,
                  std::initializer_list<OperandSpan> reads,
                  std::initializer_list<OperandSpan> writes,
                  size_t op_sram_bytes = 0u)
      : PreparedOpScope(grt, reads.begin(), reads.size(), writes.begin(), writes.size(),
                        op_sram_bytes) {}

  ~PreparedOpScope() noexcept {
    if (grt_ != nullptr) {
      if (active_) {
        grt_context_abort_op(grt_);
      }
      grt_context_unlock(grt_);
    }
  }

  PreparedOpScope(const PreparedOpScope&) = delete;
  PreparedOpScope& operator=(const PreparedOpScope&) = delete;
  PreparedOpScope(PreparedOpScope&&) = delete;
  PreparedOpScope& operator=(PreparedOpScope&&) = delete;

  void commit() {
    if (!active_) return;
    active_ = false;
    const int32_t rc = grt_context_commit_op(grt_);
    if (rc != GRT_OK) {
      check_grt_throw(rc);
    }
  }

  void abort() noexcept {
    if (!active_) return;
    active_ = false;
    grt_context_abort_op(grt_);
  }

 private:
  grt_context_t* grt_ = nullptr;
  bool active_ = false;
};

struct GrtBufferDeleter {
  void operator()(grt_buffer_t* b) const noexcept {
    if (b) grt_buffer_free(b);
  }
};
using ScopedGrtBuffer = std::unique_ptr<grt_buffer_t, GrtBufferDeleter>;

inline void close_grt_context_logged(grt_context_t* grt, const char* where) noexcept {
  if (!grt) return;
  uint32_t close_state = 0u;
  const int32_t crc = grt_context_close_v2(grt, &close_state);
  if (crc == GRT_ERR_INFLIGHT) {
    const char* msg = grt_last_error();
    std::fprintf(stderr,
                 "[flashinfer_gaudi WARN] %s: grt_context_close_v2 returned GRT_ERR_INFLIGHT "
                 "(state=%u: %s)\n",
                 where ? where : "close", close_state,
                 msg ? msg : "hardware stop not confirmed");
  }
}

#endif  // FLASHINFER_GAUDI_WITH_DEVICE

}  // namespace flashinfer_gaudi::detail

#ifdef FLASHINFER_GAUDI_WITH_DEVICE
struct fig_context_t {
  grt_context_t* grt = nullptr;
};
#endif
