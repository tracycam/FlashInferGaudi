// SPDX-License-Identifier: Apache-2.0
#include "flashinfer_gaudi_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flashinfer_gaudi::detail {

namespace {

thread_local std::string g_last_error;

constexpr uint64_t kDefaultSramBytes = 48ull * 1024ull * 1024ull;
constexpr uint64_t kMaxI32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

std::pair<uint32_t, uint32_t> choose_attention_tiles(
    const gaudirt::ops::AttentionConfig& base_cfg,
    uint32_t max_q_len,
    uint32_t max_kv_len,
    uint32_t req_tile_q,
    uint32_t req_tile_k,
    size_t sram_capacity_bytes) {
  std::vector<std::pair<uint32_t, uint32_t>> cands;
  auto add = [&](uint32_t tq, uint32_t tk) {
    tq = std::max(1u, std::min(tq, max_q_len));
    for (const auto& p : cands) {
      if (p.first == tq && p.second == tk) return;
    }
    cands.emplace_back(tq, tk);
  };

  if (req_tile_q > 0u && req_tile_k > 0u) {
    return {req_tile_q, req_tile_k};
  } else if (req_tile_q > 0u) {
    for (uint32_t tk : {1024u, 512u, 256u, 128u}) add(req_tile_q, tk);
  } else if (req_tile_k > 0u) {
    for (uint32_t tq : {512u, 256u, 128u, 64u, 32u, 16u, 1u}) add(tq, req_tile_k);
  } else if (max_q_len == 1u) {
    uint32_t cap_tk = 1024u;
    if (max_kv_len <= 128u) cap_tk = 128u;
    else if (max_kv_len <= 256u) cap_tk = 256u;
    else if (max_kv_len <= 512u) cap_tk = 512u;
    for (uint32_t tk : {1024u, 512u, 256u, 128u}) {
      if (tk <= cap_tk) add(1u, tk);
    }
    // If huge KV sequence needs larger tile_k than cap_tk (shouldn't happen since cap_tk=1024)
    add(1u, 1024u);
  } else {
    if (max_q_len >= 512u && max_kv_len >= 512u) {
      add(512u, 512u);
      add(256u, 512u);
      add(256u, 256u);
      add(128u, 256u);
      add(128u, 128u);
      add(64u, 128u);
      add(32u, 128u);
    } else if (max_kv_len >= 512u) {
      add(256u, 512u);
      add(256u, 256u);
      add(128u, 512u);
      add(128u, 256u);
      add(128u, 128u);
      add(64u, 128u);
      add(32u, 128u);
    } else if (max_kv_len <= 128u) {
      add(256u, 128u);
      add(128u, 128u);
      add(64u, 128u);
      add(32u, 128u);
      add(16u, 128u);
    } else {
      add(256u, 256u);
      add(128u, 256u);
      add(128u, 128u);
      add(64u, 128u);
      add(32u, 128u);
      add(16u, 128u);
    }
    // Fallback larger tile_k for extreme context lengths (> 32K) if needed
    add(64u, 1024u);
    add(16u, 1024u);
    add(1u, 1024u);
  }

  for (const auto& [tq, tk] : cands) {
    gaudirt::ops::AttentionConfig probe = base_cfg;
    probe.q_len = max_q_len;
    probe.kv_len = max_kv_len;
    probe.q_start_offset = (probe.causal && max_kv_len >= max_q_len) ? (max_kv_len - max_q_len) : 0u;
    probe.tile_q = tq;
    probe.tile_k = tk;
    try {
      const auto ap = gaudirt::ops::AttentionPlan::plan(probe, sram_capacity_bytes);
      if (ap.fits_graph_unit_budget()) {
        return {tq, tk};
      }
    } catch (const std::invalid_argument&) {
      // SRAM exceeded for this candidate; try smaller tile.
    }
  }
  throw std::invalid_argument(
      "FlashInferGaudi: no (tile_q, tile_k) fits inside remaining SRAM and L2 Gaudi2 GraphExec budget");
}

}  // namespace

void clear_last_error() noexcept {
  g_last_error.clear();
}

void set_last_error(const std::string& msg) noexcept {
  g_last_error = msg;
}

int32_t translate_exception(const std::exception& e) noexcept {
  set_last_error(e.what());
  if (dynamic_cast<const UnsupportedError*>(&e) != nullptr) {
    return FIG_ERR_UNSUPPORTED;
  }
  if (dynamic_cast<const std::invalid_argument*>(&e) != nullptr ||
      dynamic_cast<const std::out_of_range*>(&e) != nullptr) {
    return FIG_ERR_INVALID_ARG;
  }
  return FIG_ERR_RUNTIME;
}

gaudirt::DType parse_fig_dtype(uint32_t dt, const char* op_name) {
  switch (dt) {
    case FIG_DTYPE_BF16:
      return gaudirt::DType::BF16;
    case FIG_DTYPE_FP32:
      return gaudirt::DType::FP32;
    case FIG_DTYPE_INT32:
      return gaudirt::DType::INT32;
    case FIG_DTYPE_UINT8:
      return gaudirt::DType::UINT8;
    case FIG_DTYPE_FP8_143:
      return gaudirt::DType::FP8_143;
    default:
      throw std::invalid_argument(std::string(op_name) + ": unsupported fig_dtype_t value");
  }
}

gaudirt::ops::DeltaRuleConfig parse_delta_rule_config(
    const fig_delta_rule_config_t& cfg, const char* op_name) {
  gaudirt::ops::DeltaRuleConfig out{};
  out.num_k_heads = cfg.num_k_heads;
  out.num_v_heads = cfg.num_v_heads;
  out.head_k_dim = cfg.head_k_dim;
  out.head_v_dim = cfg.head_v_dim;
  out.num_slots = cfg.num_slots;
  if (cfg.decay_mode == FIG_DELTA_DECAY_SCALAR) {
    out.decay_mode = gaudirt::ops::DeltaDecayMode::Scalar;
  } else if (cfg.decay_mode == FIG_DELTA_DECAY_PER_KEY) {
    out.decay_mode = gaudirt::ops::DeltaDecayMode::PerKey;
  } else {
    throw std::invalid_argument(std::string(op_name) + ": invalid decay_mode");
  }
  out.state_dtype = parse_fig_dtype(cfg.state_dtype, op_name);
  if (out.state_dtype != gaudirt::DType::FP32 && out.state_dtype != gaudirt::DType::BF16) {
    throw std::invalid_argument(std::string(op_name) + ": state_dtype must be FP32 or BF16");
  }
  if (cfg.l2_norm_qk != 0u && cfg.l2_norm_qk != 1u) {
    throw std::invalid_argument(std::string(op_name) + ": l2_norm_qk must be 0 or 1");
  }
  out.l2_norm_qk = (cfg.l2_norm_qk == 1u);
  if (cfg.has_q_scale != 0u && cfg.has_q_scale != 1u) {
    throw std::invalid_argument(std::string(op_name) + ": has_q_scale must be 0 or 1");
  }
  if (cfg.has_q_scale == 1u) {
    if (!std::isfinite(cfg.q_scale)) {
      throw std::invalid_argument(std::string(op_name) + ": q_scale must be finite");
    }
    out.q_scale = cfg.q_scale;
  }
  out.pad_slot_id = cfg.pad_slot_id;
  return out;
}

gaudirt::ops::MoeConfig parse_moe_config(
    const fig_moe_config_t& cfg, const char* op_name) {
  gaudirt::ops::MoeConfig out{};
  out.num_tokens = cfg.num_tokens;
  out.hidden_dim = cfg.hidden_dim;
  out.inter_dim = cfg.inter_dim;
  out.num_experts = cfg.num_experts;
  out.top_k = cfg.top_k;
  out.local_begin = cfg.local_begin;
  out.local_experts = cfg.local_experts;

  switch (cfg.quant_mode) {
    case FIG_MOE_QUANT_BF16:
      out.quant_mode = gaudirt::ops::MoeQuantMode::BF16;
      break;
    case FIG_MOE_QUANT_BLOCK_FP8_128:
      out.quant_mode = gaudirt::ops::MoeQuantMode::BlockFP8_128;
      break;
    case FIG_MOE_QUANT_MXFP4:
      out.quant_mode = gaudirt::ops::MoeQuantMode::MXFP4;
      break;
    default:
      throw std::invalid_argument(std::string(op_name) + ": invalid quant_mode");
  }
  switch (cfg.scoring_mode) {
    case FIG_MOE_SCORING_SOFTMAX:
      out.scoring_mode = gaudirt::ops::MoeScoringMode::Softmax;
      break;
    case FIG_MOE_SCORING_SIGMOID:
      out.scoring_mode = gaudirt::ops::MoeScoringMode::Sigmoid;
      break;
    case FIG_MOE_SCORING_SQRT_SOFTPLUS:
      out.scoring_mode = gaudirt::ops::MoeScoringMode::SqrtSoftplus;
      break;
    default:
      throw std::invalid_argument(std::string(op_name) + ": invalid scoring_mode");
  }
  switch (cfg.act_mode) {
    case FIG_MOE_ACT_SILU:
      out.act_mode = gaudirt::ops::MoeActMode::SiLU;
      break;
    case FIG_MOE_ACT_SILU_OAI:
      out.act_mode = gaudirt::ops::MoeActMode::SiLU_OAI;
      break;
    case FIG_MOE_ACT_GELU_TANH:
      out.act_mode = gaudirt::ops::MoeActMode::GeLU_Tanh;
      break;
    default:
      throw std::invalid_argument(std::string(op_name) + ": invalid act_mode");
  }
  switch (cfg.exec_mode) {
    case FIG_MOE_EXEC_AUTO:
      out.exec_mode = gaudirt::ops::MoeExecMode::Auto;
      break;
    case FIG_MOE_EXEC_VPU_STREAMING:
      out.exec_mode = gaudirt::ops::MoeExecMode::VpuStreaming;
      break;
    case FIG_MOE_EXEC_HYBRID_MME:
      out.exec_mode = gaudirt::ops::MoeExecMode::HybridMme;
      break;
    default:
      throw std::invalid_argument(std::string(op_name) + ": invalid exec_mode");
  }
  out.mme_capacity = cfg.mme_capacity;
  if (cfg.renormalize != 0u && cfg.renormalize != 1u) {
    throw std::invalid_argument(std::string(op_name) + ": renormalize must be 0 or 1");
  }
  out.renormalize = (cfg.renormalize == 1u);
  if (!std::isfinite(cfg.routed_scale)) {
    throw std::invalid_argument(std::string(op_name) + ": routed_scale must be finite");
  }
  out.routed_scale = cfg.routed_scale;
  if (!std::isfinite(cfg.clamp_limit) || cfg.clamp_limit < 0.0f) {
    throw std::invalid_argument(std::string(op_name) + ": clamp_limit must be finite and >= 0");
  }
  out.clamp_limit = cfg.clamp_limit;
  out.out_dtype = parse_fig_dtype(cfg.out_dtype, op_name);
  if (out.out_dtype != gaudirt::DType::BF16 && out.out_dtype != gaudirt::DType::FP32) {
    throw std::invalid_argument(std::string(op_name) + ": out_dtype must be BF16 or FP32");
  }
  return out;
}

BuiltBatchPlan build_batch_plan(const fig_plan_request_t& req,
                                size_t default_sram_bytes) {
  using namespace gaudirt::ops;

  if (!req.qo_indptr || !req.paged_kv_indptr || !req.paged_kv_indices || !req.paged_kv_last_page_len) {
    throw std::invalid_argument("FlashInferGaudi: null CSR indptr/indices/last_page_len pointer");
  }
  if (req.batch_size == 0u) {
    throw std::invalid_argument("FlashInferGaudi: batch_size must be > 0");
  }
  if (req.page_size == 0u) {
    throw std::invalid_argument("FlashInferGaudi: page_size must be > 0");
  }
  if (req.head_dim != 64u && req.head_dim != 128u && req.head_dim != 256u) {
    throw std::invalid_argument("FlashInferGaudi: paged attention requires head_dim in {64, 128, 256}");
  }
  if (req.kv_layout != FIG_KV_NHD && req.kv_layout != FIG_KV_HND) {
    throw std::invalid_argument("FlashInferGaudi: kv_layout must be NHD (0) or HND (1)");
  }
  if (req.causal != 0u && req.causal != 1u) {
    throw std::invalid_argument("FlashInferGaudi: causal must be 0 or 1");
  }
  if (req.window_left < -1) {
    throw std::invalid_argument("FlashInferGaudi: window_left must be >= -1");
  }
  if (req.window_left >= 0 && req.causal == 0u) {
    throw std::invalid_argument(
        "FlashInferGaudi: window_left >= 0 requires causal=True (GaudiRT sliding window is causal left-window)");
  }
  if (req.window_left >= std::numeric_limits<int32_t>::max()) {
    throw std::invalid_argument("FlashInferGaudi: window_left overflows int32 window_size");
  }
  if (req.has_sm_scale != 0u && req.has_sm_scale != 1u) {
    throw std::invalid_argument("FlashInferGaudi: has_sm_scale must be 0 or 1");
  }
  if (!std::isfinite(req.logits_soft_cap)) {
    throw std::invalid_argument("FlashInferGaudi: logits_soft_cap must be finite");
  }
  if (req.has_sm_scale == 1u && (!std::isfinite(req.sm_scale) || req.sm_scale < 0.0f)) {
    throw std::invalid_argument("FlashInferGaudi: explicit sm_scale must be finite and >= 0.0");
  }
  if (req.qo_indptr[0] != 0 || req.paged_kv_indptr[0] != 0) {
    throw std::invalid_argument("FlashInferGaudi: qo_indptr[0] and paged_kv_indptr[0] must be 0");
  }

  std::vector<BatchAttentionRequest> batch_reqs;
  batch_reqs.reserve(req.batch_size);

  uint32_t max_q_len = 0u;
  uint32_t max_kv_len = 0u;
  uint32_t max_page_seen = 0u;
  bool any_page = false;

  for (uint32_t b = 0u; b < req.batch_size; ++b) {
    const int32_t q0 = req.qo_indptr[b];
    const int32_t q1 = req.qo_indptr[b + 1u];
    if (q0 < 0 || q1 <= q0) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: non-positive or invalid q_len at req=" << b
          << " (qo_indptr=[" << q0 << ", " << q1 << "])";
      throw std::invalid_argument(oss.str());
    }
    const uint32_t q_len = static_cast<uint32_t>(static_cast<int64_t>(q1) - static_cast<int64_t>(q0));

    const int32_t p0 = req.paged_kv_indptr[b];
    const int32_t p1 = req.paged_kv_indptr[b + 1u];
    if (p0 < 0 || p1 <= p0) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: empty or invalid paged_kv_indptr at req=" << b
          << " (paged_kv_indptr=[" << p0 << ", " << p1 << "])";
      throw std::invalid_argument(oss.str());
    }
    if (static_cast<uint64_t>(p1) > static_cast<uint64_t>(req.paged_kv_indices_len)) {
      throw std::invalid_argument(
          "FlashInferGaudi: paged_kv_indptr exceeds paged_kv_indices length");
    }
    const uint32_t num_pages_b =
        static_cast<uint32_t>(static_cast<int64_t>(p1) - static_cast<int64_t>(p0));

    const int32_t last_len_i32 = req.paged_kv_last_page_len[b];
    if (last_len_i32 <= 0 || static_cast<uint32_t>(last_len_i32) > req.page_size) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: paged_kv_last_page_len[" << b << "]=" << last_len_i32
          << " must be in [1, page_size=" << req.page_size << "]";
      throw std::invalid_argument(oss.str());
    }
    const uint64_t kv_len64 =
        static_cast<uint64_t>(num_pages_b - 1u) * req.page_size + static_cast<uint64_t>(last_len_i32);
    if (kv_len64 == 0ull || kv_len64 > kMaxI32) {
      throw std::invalid_argument("FlashInferGaudi: resolved kv_len out of range");
    }
    const uint32_t kv_len = static_cast<uint32_t>(kv_len64);

    if (req.causal == 1u && kv_len < q_len) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: causal attention requires kv_len >= q_len at req=" << b
          << " (q_len=" << q_len << ", kv_len=" << kv_len << ")";
      throw std::invalid_argument(oss.str());
    }

    BatchAttentionRequest br{};
    br.q_len = q_len;
    br.kv_len = kv_len;
    br.q_start_offset = (req.causal == 1u) ? (kv_len - q_len) : 0u;
    br.page_table.resize(num_pages_b);
    for (uint32_t pi = 0u; pi < num_pages_b; ++pi) {
      const int32_t pid = req.paged_kv_indices[static_cast<uint32_t>(p0) + pi];
      if (pid < 0) {
        throw std::invalid_argument("FlashInferGaudi: negative physical page id in paged_kv_indices");
      }
      const uint32_t upid = static_cast<uint32_t>(pid);
      if (req.max_num_pages > 0u && upid >= req.max_num_pages) {
        std::ostringstream oss;
        oss << "FlashInferGaudi: physical page id " << upid
            << " >= max_num_pages=" << req.max_num_pages;
        throw std::invalid_argument(oss.str());
      }
      if (!any_page || upid > max_page_seen) {
        max_page_seen = upid;
        any_page = true;
      }
      br.page_table[pi] = pid;
    }

    max_q_len = std::max(max_q_len, q_len);
    max_kv_len = std::max(max_kv_len, kv_len);
    batch_reqs.push_back(std::move(br));
  }

  const uint32_t required_num_pages =
      (req.max_num_pages > 0u) ? req.max_num_pages : (max_page_seen + 1u);
  const uint64_t max_slots64 = static_cast<uint64_t>(required_num_pages) * req.page_size;
  if (max_slots64 == 0ull || max_slots64 > kMaxI32) {
    throw std::invalid_argument("FlashInferGaudi: required_num_pages * page_size exceeds INT32_MAX");
  }
  const uint32_t max_slots = static_cast<uint32_t>(max_slots64);

  const size_t sram_cap =
      (req.sram_capacity_bytes != 0ull && req.sram_capacity_bytes != FIG_SRAM_CAPACITY_DEFAULT)
          ? static_cast<size_t>(req.sram_capacity_bytes)
          : default_sram_bytes;

  AttentionConfig shared{};
  shared.num_q_heads = req.num_qo_heads;
  shared.num_kv_heads = req.num_kv_heads;
  shared.head_dim = req.head_dim;
  shared.use_custom_scale = (req.has_sm_scale == 1u);
  shared.scale = (req.has_sm_scale == 1u) ? req.sm_scale : 0.0f;
  shared.softcap = req.logits_soft_cap;
  shared.causal = (req.causal == 1u);
  shared.window_size = (req.window_left >= 0) ? (req.window_left + 1) : 0;
  shared.q_layout = KvLayout::NHD;
  shared.kv_layout = (req.kv_layout == FIG_KV_HND) ? KvLayout::HND : KvLayout::NHD;
  shared.out_layout = KvLayout::NHD;

  const auto [tq, tk] = choose_attention_tiles(
      shared, max_q_len, max_kv_len, req.tile_q, req.tile_k, sram_cap);
  shared.tile_q = tq;
  shared.tile_k = tk;

  BatchAttentionPlan bp = BatchAttentionPlan::plan(shared, batch_reqs, req.page_size, max_slots, sram_cap);
  for (size_t ri = 0; ri < bp.requests.size(); ++ri) {
    if (!bp.requests[ri].fits_graph_unit_budget()) {
      std::ostringstream oss;
      oss << "FlashInferGaudi: request " << ri
          << " with tile=(" << tq << ", " << tk
          << ") exceeds L2 Gaudi2 per-GraphExec Virtual SOB budget; increase tile_k or use auto tiles";
      throw std::invalid_argument(oss.str());
    }
  }

  BuiltBatchPlan out{};
  out.max_slots = max_slots;
  out.summary.num_requests = static_cast<uint32_t>(bp.requests.size());
  out.summary.total_q_tokens = bp.total_q_tokens;
  out.summary.num_qo_heads = shared.num_q_heads;
  out.summary.num_kv_heads = shared.num_kv_heads;
  out.summary.head_dim = shared.head_dim;
  out.summary.page_size = req.page_size;
  out.summary.required_num_pages = required_num_pages;
  out.summary.kv_layout = req.kv_layout;
  out.summary.tile_q = tq;
  out.summary.tile_k = tk;
  out.summary.max_sram_bytes = bp.max_sram_bytes_required;
  out.summary.gather_index_count = bp.flat_gather_indices.size();
  out.summary.gather_index_bytes = bp.flat_gather_indices.size() * sizeof(int32_t);
  out.summary.num_segments = 0u;
  out.summary.total_mme_ops = bp.total_estimated_mme_ops;
  out.summary.total_tpc_ops = bp.total_estimated_tpc_ops;
  out.summary.total_virtual_sob_waits = 0u;
  out.summary.effective_sm_scale = bp.requests.empty() ? 0.0f : bp.requests[0].effective_scale;
  out.plan = std::move(bp);
  return out;
}

}  // namespace flashinfer_gaudi::detail

struct fig_host_plan_t {
  flashinfer_gaudi::detail::BuiltBatchPlan built;
};

extern "C" {

const char* fig_last_error(void) {
  return flashinfer_gaudi::detail::g_last_error.c_str();
}

#ifndef FLASHINFER_GAUDI_WITH_DEVICE
int32_t fig_has_device_support(void) {
  return 0;
}
#endif

int32_t fig_host_plan_create(const fig_plan_request_t* req,
                             fig_host_plan_t** out_plan,
                             fig_plan_summary_t* out_summary) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!req || !out_plan) {
    flashinfer_gaudi::detail::set_last_error("fig_host_plan_create: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  *out_plan = nullptr;
  try {
    auto built = flashinfer_gaudi::detail::build_batch_plan(*req, 48ull * 1024ull * 1024ull);
    auto* handle = new fig_host_plan_t{std::move(built)};
    if (out_summary) *out_summary = handle->built.summary;
    *out_plan = handle;
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

void fig_host_plan_destroy(fig_host_plan_t* plan) {
  delete plan;
}

int32_t fig_host_plan_copy_gather_indices(const fig_host_plan_t* plan,
                                          int32_t* dst,
                                          size_t dst_count) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!plan || !dst) {
    flashinfer_gaudi::detail::set_last_error("fig_host_plan_copy_gather_indices: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  const auto& vec = plan->built.plan.flat_gather_indices;
  if (dst_count < vec.size()) {
    flashinfer_gaudi::detail::set_last_error("fig_host_plan_copy_gather_indices: buffer too small");
    return FIG_ERR_INVALID_ARG;
  }
  if (!vec.empty()) {
    std::memcpy(dst, vec.data(), vec.size() * sizeof(int32_t));
  }
  return FIG_OK;
}

int32_t fig_host_plan_copy_q_offsets(const fig_host_plan_t* plan,
                                     uint32_t* dst,
                                     size_t dst_count) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!plan || !dst) {
    flashinfer_gaudi::detail::set_last_error("fig_host_plan_copy_q_offsets: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  const auto& vec = plan->built.plan.q_token_offsets;
  if (dst_count < vec.size()) {
    flashinfer_gaudi::detail::set_last_error("fig_host_plan_copy_q_offsets: buffer too small");
    return FIG_ERR_INVALID_ARG;
  }
  if (!vec.empty()) {
    std::memcpy(dst, vec.data(), vec.size() * sizeof(uint32_t));
  }
  return FIG_OK;
}

int32_t fig_build_append_slots(uint32_t batch_size,
                               uint32_t nnz,
                               const int32_t* batch_indices,
                               const int32_t* positions,
                               const int32_t* kv_indptr,
                               const int32_t* kv_indices,
                               uint32_t kv_indices_len,
                               const int32_t* kv_last_page_len,
                               uint32_t page_size,
                               uint32_t num_kv_heads,
                               uint32_t max_num_pages,
                               uint32_t kv_layout,
                               int32_t* out_slots) {
  flashinfer_gaudi::detail::clear_last_error();
  try {
    if (batch_size == 0u || page_size == 0u || num_kv_heads == 0u || max_num_pages == 0u) {
      throw std::invalid_argument(
          "fig_build_append_slots: batch_size, page_size, num_kv_heads, and max_num_pages must be > 0");
    }
    if (kv_layout != FIG_KV_NHD && kv_layout != FIG_KV_HND) {
      throw std::invalid_argument("fig_build_append_slots: kv_layout must be NHD (0) or HND (1)");
    }
    if (!kv_indptr || !kv_indices || !kv_last_page_len) {
      throw std::invalid_argument("fig_build_append_slots: null kv CSR pointer");
    }
    if (nnz > 0u && (!batch_indices || !positions || !out_slots)) {
      throw std::invalid_argument("fig_build_append_slots: null batch_indices/positions/out_slots");
    }
    if (kv_indptr[0] != 0) {
      throw std::invalid_argument("fig_build_append_slots: kv_indptr[0] must be 0");
    }

    // Pre-validate CSR ranges and per-request kv_len once.
    std::vector<uint32_t> req_kv_lens(batch_size, 0u);
    for (uint32_t b = 0u; b < batch_size; ++b) {
      const int32_t p0 = kv_indptr[b];
      const int32_t p1 = kv_indptr[b + 1u];
      if (p0 < 0 || p1 < p0 || static_cast<uint64_t>(p1) > kv_indices_len) {
        throw std::invalid_argument("fig_build_append_slots: invalid kv_indptr range");
      }
      const uint32_t np = static_cast<uint32_t>(static_cast<int64_t>(p1) - static_cast<int64_t>(p0));
      if (np == 0u) {
        req_kv_lens[b] = 0u;
        continue;
      }
      const int32_t ll = kv_last_page_len[b];
      if (ll <= 0 || static_cast<uint32_t>(ll) > page_size) {
        throw std::invalid_argument("fig_build_append_slots: kv_last_page_len out of [1, page_size]");
      }
      const uint64_t kl = static_cast<uint64_t>(np - 1u) * page_size + static_cast<uint64_t>(ll);
      if (kl > flashinfer_gaudi::detail::kMaxI32) {
        throw std::invalid_argument("fig_build_append_slots: kv_len exceeds INT32_MAX");
      }
      req_kv_lens[b] = static_cast<uint32_t>(kl);
    }

    const bool is_hnd = (kv_layout == FIG_KV_HND);
    const uint64_t max_slots64 = static_cast<uint64_t>(max_num_pages) * page_size;
    if (max_slots64 * num_kv_heads > flashinfer_gaudi::detail::kMaxI32) {
      throw std::invalid_argument("fig_build_append_slots: max_slots * num_kv_heads exceeds INT32_MAX");
    }

    for (uint32_t t = 0u; t < nnz; ++t) {
      const int32_t b = batch_indices[t];
      const int32_t pos = positions[t];
      if (b < 0 || static_cast<uint32_t>(b) >= batch_size) {
        throw std::invalid_argument("fig_build_append_slots: batch_indices out of range");
      }
      if (pos < 0 || static_cast<uint32_t>(pos) >= req_kv_lens[static_cast<uint32_t>(b)]) {
        throw std::invalid_argument("fig_build_append_slots: positions out of request kv_len range");
      }
      const uint32_t ub = static_cast<uint32_t>(b);
      const uint32_t upos = static_cast<uint32_t>(pos);
      const uint32_t logical_page = upos / page_size;
      const uint32_t off = upos % page_size;
      const uint32_t p_idx = static_cast<uint32_t>(kv_indptr[ub]) + logical_page;
      const int32_t phys_page = kv_indices[p_idx];
      if (phys_page < 0 || static_cast<uint32_t>(phys_page) >= max_num_pages) {
        throw std::invalid_argument("fig_build_append_slots: physical page id out of range");
      }
      const uint64_t u_phys = static_cast<uint64_t>(phys_page);
      const uint64_t slot_val = is_hnd
          ? (u_phys * num_kv_heads * page_size + off)
          : (u_phys * page_size + off);
      out_slots[t] = static_cast<int32_t>(slot_val);
    }
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_delta_rule_wy_plan_query(const fig_delta_rule_config_t* cfg,
                                     uint32_t num_tokens,
                                     uint32_t batch_size,
                                     uint64_t sram_capacity_bytes,
                                     fig_delta_wy_plan_info_t* out_info) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!cfg || !out_info) {
    flashinfer_gaudi::detail::set_last_error("fig_delta_rule_wy_plan_query: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    const auto dcfg = flashinfer_gaudi::detail::parse_delta_rule_config(
        *cfg, "fig_delta_rule_wy_plan_query");
    const size_t sram_cap =
        (sram_capacity_bytes == FIG_SRAM_CAPACITY_DEFAULT)
            ? static_cast<size_t>(flashinfer_gaudi::detail::kDefaultSramBytes)
            : static_cast<size_t>(sram_capacity_bytes);
    const auto plan = gaudirt::ops::DeltaRulePlan::plan(dcfg, num_tokens, batch_size, sram_cap);
    out_info->num_tokens = plan.num_tokens;
    out_info->batch_size = plan.batch_size;
    out_info->gqa_ratio = plan.gqa_ratio;
    out_info->num_chunks = plan.num_chunks;
    out_info->use_mme_scan = plan.use_mme_scan ? 1u : 0u;
    out_info->stripe_k_heads = plan.stripe_k_heads;
    out_info->stripe_v_heads = plan.stripe_v_heads;
    out_info->stripe_chunks = plan.stripe_chunks;
    out_info->num_head_stripes = plan.num_head_stripes;
    out_info->num_chunk_stripes = plan.num_chunk_stripes;
    out_info->total_stripes = plan.total_stripes;
    out_info->sram_workspace_bytes = static_cast<uint64_t>(plan.sram_workspace_bytes);
    out_info->total_tpc_ops = static_cast<uint64_t>(plan.total_tpc_ops);
    out_info->total_mme_ops = static_cast<uint64_t>(plan.total_mme_ops);
    out_info->fits_graph_budget = plan.fits_graph_budget ? 1u : 0u;
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

int32_t fig_moe_plan_query(const fig_moe_config_t* cfg,
                           uint64_t sram_capacity_bytes,
                           fig_moe_plan_info_t* out_info) {
  flashinfer_gaudi::detail::clear_last_error();
  if (!cfg || !out_info) {
    flashinfer_gaudi::detail::set_last_error("fig_moe_plan_query: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    const auto mcfg = flashinfer_gaudi::detail::parse_moe_config(*cfg, "fig_moe_plan_query");
    const size_t sram_cap =
        (sram_capacity_bytes == FIG_SRAM_CAPACITY_DEFAULT)
            ? static_cast<size_t>(flashinfer_gaudi::detail::kDefaultSramBytes)
            : static_cast<size_t>(sram_capacity_bytes);
    const auto plan = gaudirt::ops::MoePlan::plan(mcfg, sram_cap);
    out_info->resolved_mode =
        (plan.resolved_mode == gaudirt::ops::MoeExecMode::HybridMme)
            ? FIG_MOE_EXEC_HYBRID_MME
            : FIG_MOE_EXEC_VPU_STREAMING;
    out_info->local_experts = plan.local_experts;
    out_info->max_pairs = plan.max_pairs;
    out_info->max_groups = plan.max_groups;
    out_info->i_pad = plan.i_pad;
    out_info->h_pad = plan.h_pad;
    out_info->mme_cap = plan.mme_cap;
    out_info->mme_num_tiles = plan.mme_num_tiles;
    out_info->mme_zero_overflow = plan.mme_zero_overflow ? 1u : 0u;
    out_info->mme_chunk_experts = plan.mme_chunk_experts;
    out_info->workspace_bytes = static_cast<uint64_t>(plan.workspace_bytes);
    out_info->sram_workspace_bytes = static_cast<uint64_t>(plan.sram_workspace_bytes);
    out_info->fits_in_sram = plan.fits_in_sram ? 1u : 0u;
    out_info->uses_split_sram = plan.uses_split_sram ? 1u : 0u;
    return FIG_OK;
  } catch (const std::exception& e) {
    return flashinfer_gaudi::detail::translate_exception(e);
  }
}

}  // extern "C"
