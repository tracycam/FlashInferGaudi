// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flashinfer_gaudi_capi.h"
#include "gaudirt/ops/attention_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

namespace flashinfer_gaudi::detail {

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

}  // namespace flashinfer_gaudi::detail
