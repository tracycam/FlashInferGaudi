// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flashinfer_gaudi_capi.h"
#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/linear_attn_plan.hpp"
#include "gaudirt/ops/moe_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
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

inline void track_fig_operands(grt_context_t* grt,
                               const std::vector<OperandSpan>& read_spans,
                               const std::vector<OperandSpan>& write_spans,
                               size_t op_sram_bytes = 0u) {
  std::vector<grt_operand_span_t> r;
  std::vector<grt_operand_span_t> w;
  r.reserve(read_spans.size());
  w.reserve(write_spans.size());
  for (const auto& s : read_spans) {
    r.push_back(grt_operand_span_t{to_grt_addr(s.addr), s.bytes});
  }
  for (const auto& s : write_spans) {
    w.push_back(grt_operand_span_t{to_grt_addr(s.addr), s.bytes});
  }
  gaudirt::capi::track_op(grt, r, w, op_sram_bytes);
}

#endif  // FLASHINFER_GAUDI_WITH_DEVICE

}  // namespace flashinfer_gaudi::detail

#ifdef FLASHINFER_GAUDI_WITH_DEVICE
struct fig_context_t {
  grt_context_t* grt = nullptr;
};
#endif
