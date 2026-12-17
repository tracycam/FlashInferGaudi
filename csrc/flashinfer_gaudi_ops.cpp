// SPDX-License-Identifier: Apache-2.0
// Demand-driven composable L1/L2 operator wrappers for FlashInferGaudi.
// Every op accepts fig_addr_t (fixed HBM address or PatchParam + byte offset), tracks
// exact byte spans on PatchSlots for graph rebind capacity checks, and works identically
// in Eager mode and outer single-graph Stream Capture.
#include "flashinfer_gaudi_internal.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

using namespace flashinfer_gaudi::detail;

void check_eager_refs(grt_context_t* grt,
                      const std::initializer_list<fig_addr_t>& refs,
                      const char* op_name) {
  if (!gaudirt::capi::stream(grt).is_capturing()) {
    for (const auto& r : refs) {
      require_eager_fixed(r, op_name);
    }
  }
}

size_t matrix_span_bytes(uint32_t batch, uint32_t rows, uint32_t fcd,
                         uint32_t ld, int64_t stride, size_t elem_bytes,
                         const char* what) {
  if (batch == 0u || rows == 0u || fcd == 0u) return 0u;
  const size_t eff_ld = (ld == 0u) ? static_cast<size_t>(fcd) : static_cast<size_t>(ld);
  const size_t eff_stride = (stride < 0)
                                ? checked_mul_sz(rows, eff_ld, what)
                                : static_cast<size_t>(stride);
  const size_t batch_span = checked_mul_sz(batch - 1u, eff_stride, what);
  const size_t row_span = checked_mul_sz(rows - 1u, eff_ld, what);
  const size_t total_elems = checked_add_sz(checked_add_sz(batch_span, row_span, what), fcd, what);
  return checked_mul_sz(total_elems, elem_bytes, what);
}

gaudirt::ops::CausalConv1dConfig parse_conv1d_config(
    const fig_causal_conv1d_config_t& cfg, const char* op_name) {
  gaudirt::ops::CausalConv1dConfig out{};
  out.dim = cfg.dim;
  out.width = cfg.width;
  out.state_len = cfg.state_len;
  out.num_slots = cfg.num_slots;
  if (cfg.apply_silu != 0u && cfg.apply_silu != 1u) {
    throw std::invalid_argument(std::string(op_name) + ": apply_silu must be 0 or 1");
  }
  out.apply_silu = (cfg.apply_silu == 1u);
  out.pad_slot_id = cfg.pad_slot_id;
  out.weight_dtype = parse_fig_dtype(cfg.weight_dtype, op_name);
  if (out.weight_dtype != gaudirt::DType::BF16 && out.weight_dtype != gaudirt::DType::FP32) {
    throw std::invalid_argument(std::string(op_name) + ": weight_dtype must be BF16 or FP32");
  }
  return out;
}

}  // namespace

extern "C" {

int32_t fig_gemm(fig_context_t* ctx, const fig_gemm_params_t* params) {
  clear_last_error();
  if (!ctx || !ctx->grt || !params) {
    set_last_error("fig_gemm: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {params->a, params->b, params->c}, "fig_gemm");
    if (params->trans_b > 1u || params->accumulate > 1u) {
      throw std::invalid_argument("fig_gemm: trans_b and accumulate must be 0 or 1");
    }

    gaudirt::GemmParams gp{};
    gp.addr_a = to_addr_ref(params->a);
    gp.addr_b = to_addr_ref(params->b);
    gp.addr_c = to_addr_ref(params->c);
    gp.M = params->m;
    gp.N = params->n;
    gp.K = params->k;
    gp.dtype_in = parse_fig_dtype(params->dtype_in, "fig_gemm");
    gp.dtype_out = parse_fig_dtype(params->dtype_out, "fig_gemm");
    gp.trans_b = (params->trans_b == 1u);
    gp.accumulate = (params->accumulate == 1u);
    gp.batch = (params->batch == 0u) ? 1u : params->batch;
    gp.lda = params->lda;
    gp.ldb = params->ldb;
    gp.ldc = params->ldc;
    gp.stride_a = params->stride_a;
    gp.stride_b = params->stride_b;
    gp.stride_c = params->stride_c;

    const size_t in_b = gaudirt::dtype_size(gp.dtype_in);
    const size_t out_b = gaudirt::dtype_size(gp.dtype_out);
    const size_t a_bytes = matrix_span_bytes(gp.batch, gp.M, gp.K, gp.lda, gp.stride_a, in_b, "fig_gemm A");
    const size_t b_bytes = matrix_span_bytes(
        gp.batch, gp.trans_b ? gp.N : gp.K, gp.trans_b ? gp.K : gp.N,
        gp.ldb, gp.stride_b, in_b, "fig_gemm B");
    const size_t c_bytes = matrix_span_bytes(gp.batch, gp.M, gp.N, gp.ldc, gp.stride_c, out_b, "fig_gemm C");
    PreparedOpScope prep_op(grt, {{params->a, a_bytes}, {params->b, b_bytes}}, {{params->c, c_bytes}});
    gaudirt::capi::stream(grt).gemm(gp);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_edma_copy_2d(fig_context_t* ctx,
                         fig_addr_t dst,
                         fig_addr_t src,
                         uint32_t row_bytes,
                         uint32_t rows,
                         uint32_t dst_stride,
                         uint32_t src_stride) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_edma_copy_2d: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {dst, src}, "fig_edma_copy_2d");
    gaudirt::EdmaCopy2DParams ep{};
    ep.dst = to_addr_ref(dst);
    ep.src = to_addr_ref(src);
    ep.row_bytes = row_bytes;
    ep.rows = rows;
    ep.dst_stride = dst_stride;
    ep.src_stride = src_stride;
    const size_t eff_ss = (src_stride == 0u) ? static_cast<size_t>(row_bytes) : static_cast<size_t>(src_stride);
    const size_t eff_ds = (dst_stride == 0u) ? static_cast<size_t>(row_bytes) : static_cast<size_t>(dst_stride);
    const size_t src_bytes = (rows == 0u)
                                 ? 0u
                                 : checked_add_sz(checked_mul_sz(rows - 1u, eff_ss, "fig_edma_copy_2d"),
                                                  row_bytes, "fig_edma_copy_2d");
    const size_t dst_bytes = (rows == 0u)
                                 ? 0u
                                 : checked_add_sz(checked_mul_sz(rows - 1u, eff_ds, "fig_edma_copy_2d"),
                                                  row_bytes, "fig_edma_copy_2d");
    PreparedOpScope prep_op(grt, {{src, src_bytes}}, {{dst, dst_bytes}});
    gaudirt::capi::stream(grt).edma_copy_2d(ep);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_causal_conv1d_prefill(fig_context_t* ctx,
                                  const fig_causal_conv1d_config_t* cfg,
                                  fig_addr_t x,
                                  fig_addr_t weight,
                                  fig_addr_t bias,
                                  fig_addr_t query_start_loc,
                                  fig_addr_t cache_indices,
                                  fig_addr_t has_initial_state,
                                  fig_addr_t conv_state,
                                  fig_addr_t out,
                                  uint32_t num_tokens,
                                  uint32_t batch_size) {
  clear_last_error();
  if (!ctx || !ctx->grt || !cfg) {
    set_last_error("fig_causal_conv1d_prefill: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {x, weight, bias, query_start_loc, cache_indices,
                           has_initial_state, conv_state, out},
                     "fig_causal_conv1d_prefill");
    const auto ccfg = parse_conv1d_config(*cfg, "fig_causal_conv1d_prefill");
    const size_t wb = gaudirt::dtype_size(ccfg.weight_dtype);
    const size_t x_bytes = checked_mul_sz(checked_mul_sz(num_tokens, ccfg.dim, "conv1d"), 2u, "conv1d");
    const size_t w_bytes = checked_mul_sz(checked_mul_sz(ccfg.width, ccfg.dim, "conv1d"), wb, "conv1d");
    const size_t b_bytes = (bias.patch_id != 0u || bias.addr != 0ull)
                               ? checked_mul_sz(ccfg.dim, wb, "conv1d")
                               : 0u;
    const size_t qsl_bytes = checked_mul_sz(static_cast<size_t>(batch_size) + 1u, 4u, "conv1d");
    const size_t idx_bytes = checked_mul_sz(batch_size, 4u, "conv1d");
    const size_t st_bytes = checked_mul_sz(
        checked_mul_sz(ccfg.num_slots, ccfg.state_len, "conv1d"),
        checked_mul_sz(ccfg.dim, 2u, "conv1d"), "conv1d");
    PreparedOpScope prep_op(
        grt,
        {{x, x_bytes}, {weight, w_bytes}, {bias, b_bytes},
         {query_start_loc, qsl_bytes}, {cache_indices, idx_bytes}, {has_initial_state, idx_bytes}},
        {{conv_state, st_bytes}, {out, x_bytes}});
    gaudirt::ops::causal_conv1d_prefill(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt), ccfg,
        to_addr_ref(x), to_addr_ref(weight), to_addr_ref(bias),
        to_addr_ref(query_start_loc), to_addr_ref(cache_indices),
        to_addr_ref(has_initial_state),
        to_addr_ref(conv_state), to_addr_ref(out),
        num_tokens, batch_size);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_causal_conv1d_update(fig_context_t* ctx,
                                 const fig_causal_conv1d_config_t* cfg,
                                 fig_addr_t x,
                                 fig_addr_t weight,
                                 fig_addr_t bias,
                                 fig_addr_t state_indices,
                                 fig_addr_t conv_state,
                                 fig_addr_t out,
                                 uint32_t batch_size) {
  clear_last_error();
  if (!ctx || !ctx->grt || !cfg) {
    set_last_error("fig_causal_conv1d_update: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {x, weight, bias, state_indices, conv_state, out},
                     "fig_causal_conv1d_update");
    const auto ccfg = parse_conv1d_config(*cfg, "fig_causal_conv1d_update");
    const size_t wb = gaudirt::dtype_size(ccfg.weight_dtype);
    const size_t x_bytes = checked_mul_sz(checked_mul_sz(batch_size, ccfg.dim, "conv1d"), 2u, "conv1d");
    const size_t w_bytes = checked_mul_sz(checked_mul_sz(ccfg.width, ccfg.dim, "conv1d"), wb, "conv1d");
    const size_t b_bytes = (bias.patch_id != 0u || bias.addr != 0ull)
                               ? checked_mul_sz(ccfg.dim, wb, "conv1d")
                               : 0u;
    const size_t idx_bytes = checked_mul_sz(batch_size, 4u, "conv1d");
    const size_t st_bytes = checked_mul_sz(
        checked_mul_sz(ccfg.num_slots, ccfg.state_len, "conv1d"),
        checked_mul_sz(ccfg.dim, 2u, "conv1d"), "conv1d");
    PreparedOpScope prep_op(
        grt,
        {{x, x_bytes}, {weight, w_bytes}, {bias, b_bytes}, {state_indices, idx_bytes}},
        {{conv_state, st_bytes}, {out, x_bytes}});
    gaudirt::ops::causal_conv1d_update(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt), ccfg,
        to_addr_ref(x), to_addr_ref(weight), to_addr_ref(bias),
        to_addr_ref(state_indices),
        to_addr_ref(conv_state), to_addr_ref(out),
        batch_size);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_delta_rule_prepare_gates(fig_context_t* ctx,
                                     fig_addr_t a_raw,
                                     fig_addr_t b_raw,
                                     fig_addr_t a_log,
                                     fig_addr_t dt_bias,
                                     fig_addr_t out_log_decay,
                                     fig_addr_t out_beta,
                                     uint32_t num_tokens,
                                     uint32_t num_v_heads,
                                     uint32_t raw_dtype,
                                     uint32_t param_dtype) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_delta_rule_prepare_gates: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {a_raw, b_raw, a_log, dt_bias, out_log_decay, out_beta},
                     "fig_delta_rule_prepare_gates");
    const auto rdt = parse_fig_dtype(raw_dtype, "fig_delta_rule_prepare_gates");
    const auto pdt = parse_fig_dtype(param_dtype, "fig_delta_rule_prepare_gates");
    const size_t elems = checked_mul_sz(num_tokens, num_v_heads, "delta_rule_prepare_gates");
    const size_t raw_bytes = checked_mul_sz(elems, gaudirt::dtype_size(rdt), "delta_rule_prepare_gates");
    const size_t param_bytes = checked_mul_sz(num_v_heads, gaudirt::dtype_size(pdt), "delta_rule_prepare_gates");
    const size_t out_bytes = checked_mul_sz(elems, sizeof(float), "delta_rule_prepare_gates");
    PreparedOpScope prep_op(
        grt,
        {{a_raw, raw_bytes}, {b_raw, raw_bytes}, {a_log, param_bytes}, {dt_bias, param_bytes}},
        {{out_log_decay, out_bytes}, {out_beta, out_bytes}});
    gaudirt::ops::delta_rule_prepare_gates(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(a_raw), to_addr_ref(b_raw),
        to_addr_ref(a_log), to_addr_ref(dt_bias),
        to_addr_ref(out_log_decay), to_addr_ref(out_beta),
        num_tokens, num_v_heads, rdt, pdt);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

namespace {

struct DeltaRuleSpans {
  std::array<OperandSpan, 8> reads{};
  std::array<OperandSpan, 2> writes{};
};

DeltaRuleSpans compute_delta_rule_spans(const gaudirt::ops::DeltaRuleConfig& dcfg,
                                        fig_addr_t q, fig_addr_t k, fig_addr_t v,
                                        fig_addr_t log_decay, fig_addr_t beta,
                                        fig_addr_t query_start_loc, fig_addr_t cache_indices,
                                        fig_addr_t has_initial_state,
                                        fig_addr_t ssm_state, fig_addr_t out,
                                        uint32_t num_tokens, uint32_t batch_size) {
  const size_t qk_bytes = checked_mul_sz(
      checked_mul_sz(num_tokens, dcfg.num_k_heads, "delta_rule"),
      checked_mul_sz(dcfg.head_k_dim, 2u, "delta_rule"), "delta_rule");
  const size_t vo_bytes = checked_mul_sz(
      checked_mul_sz(num_tokens, dcfg.num_v_heads, "delta_rule"),
      checked_mul_sz(dcfg.head_v_dim, 2u, "delta_rule"), "delta_rule");
  const size_t beta_bytes = checked_mul_sz(
      checked_mul_sz(num_tokens, dcfg.num_v_heads, "delta_rule"), 4u, "delta_rule");
  const size_t g_bytes = (dcfg.decay_mode == gaudirt::ops::DeltaDecayMode::PerKey)
                             ? checked_mul_sz(beta_bytes, dcfg.head_k_dim, "delta_rule")
                             : beta_bytes;
  const size_t qsl_bytes = checked_mul_sz(static_cast<size_t>(batch_size) + 1u, 4u, "delta_rule");
  const size_t idx_bytes = checked_mul_sz(batch_size, 4u, "delta_rule");
  const size_t st_bytes = checked_mul_sz(
      checked_mul_sz(dcfg.num_slots, dcfg.num_v_heads, "delta_rule"),
      checked_mul_sz(checked_mul_sz(dcfg.head_v_dim, dcfg.head_k_dim, "delta_rule"),
                     gaudirt::dtype_size(dcfg.state_dtype), "delta_rule"),
      "delta_rule");
  return DeltaRuleSpans{
      {{{q, qk_bytes}, {k, qk_bytes}, {v, vo_bytes},
        {log_decay, g_bytes}, {beta, beta_bytes},
        {query_start_loc, qsl_bytes}, {cache_indices, idx_bytes}, {has_initial_state, idx_bytes}}},
      {{{ssm_state, st_bytes}, {out, vo_bytes}}}};
}

}  // namespace

int32_t fig_delta_rule_recurrent(fig_context_t* ctx,
                                 const fig_delta_rule_config_t* cfg,
                                 fig_addr_t q,
                                 fig_addr_t k,
                                 fig_addr_t v,
                                 fig_addr_t log_decay,
                                 fig_addr_t beta,
                                 fig_addr_t query_start_loc,
                                 fig_addr_t cache_indices,
                                 fig_addr_t has_initial_state,
                                 fig_addr_t ssm_state,
                                 fig_addr_t out,
                                 uint32_t num_tokens,
                                 uint32_t batch_size) {
  clear_last_error();
  if (!ctx || !ctx->grt || !cfg) {
    set_last_error("fig_delta_rule_recurrent: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {q, k, v, log_decay, beta, query_start_loc,
                           cache_indices, has_initial_state, ssm_state, out},
                     "fig_delta_rule_recurrent");
    const auto dcfg = parse_delta_rule_config(*cfg, "fig_delta_rule_recurrent");
    const auto spans = compute_delta_rule_spans(dcfg, q, k, v, log_decay, beta,
                                                query_start_loc, cache_indices, has_initial_state,
                                                ssm_state, out, num_tokens, batch_size);
    PreparedOpScope prep_op(grt,
                            spans.reads.data(), spans.reads.size(),
                            spans.writes.data(), spans.writes.size());
    gaudirt::ops::delta_rule_recurrent(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt), dcfg,
        to_addr_ref(q), to_addr_ref(k), to_addr_ref(v),
        to_addr_ref(log_decay), to_addr_ref(beta),
        to_addr_ref(query_start_loc), to_addr_ref(cache_indices),
        to_addr_ref(has_initial_state),
        to_addr_ref(ssm_state), to_addr_ref(out),
        num_tokens, batch_size);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_delta_rule_prefill_wy(fig_context_t* ctx,
                                  const fig_delta_rule_config_t* cfg,
                                  fig_addr_t q,
                                  fig_addr_t k,
                                  fig_addr_t v,
                                  fig_addr_t log_decay,
                                  fig_addr_t beta,
                                  fig_addr_t query_start_loc,
                                  fig_addr_t cache_indices,
                                  fig_addr_t has_initial_state,
                                  fig_addr_t ssm_state,
                                  fig_addr_t out,
                                  uint32_t num_tokens,
                                  uint32_t batch_size) {
  clear_last_error();
  if (!ctx || !ctx->grt || !cfg) {
    set_last_error("fig_delta_rule_prefill_wy: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    auto& sram = gaudirt::capi::sram_arena(grt);
    check_eager_refs(grt, {q, k, v, log_decay, beta, query_start_loc,
                           cache_indices, has_initial_state, ssm_state, out},
                     "fig_delta_rule_prefill_wy");
    const auto dcfg = parse_delta_rule_config(*cfg, "fig_delta_rule_prefill_wy");
    const auto plan = gaudirt::ops::DeltaRulePlan::plan(
        dcfg, num_tokens, batch_size, sram.remaining());
    const auto spans = compute_delta_rule_spans(dcfg, q, k, v, log_decay, beta,
                                                query_start_loc, cache_indices, has_initial_state,
                                                ssm_state, out, num_tokens, batch_size);
    PreparedOpScope prep_op(grt,
                            spans.reads.data(), spans.reads.size(),
                            spans.writes.data(), spans.writes.size(),
                            plan.sram_workspace_bytes);
    gaudirt::ops::delta_rule_prefill_wy(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt), sram, plan,
        to_addr_ref(q), to_addr_ref(k), to_addr_ref(v),
        to_addr_ref(log_decay), to_addr_ref(beta),
        to_addr_ref(query_start_loc), to_addr_ref(cache_indices),
        to_addr_ref(has_initial_state),
        to_addr_ref(ssm_state), to_addr_ref(out));
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_rms_norm_gated(fig_context_t* ctx,
                           fig_addr_t x,
                           fig_addr_t gate,
                           fig_addr_t gamma,
                           fig_addr_t out,
                           uint32_t rows,
                           uint32_t cols,
                           float eps,
                           uint32_t sigmoid_gate,
                           uint32_t norm_before_gate,
                           uint32_t gamma_f32) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_rms_norm_gated: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {x, gate, gamma, out}, "fig_rms_norm_gated");
    if (sigmoid_gate > 1u || norm_before_gate > 1u || gamma_f32 > 1u) {
      throw std::invalid_argument(
          "fig_rms_norm_gated: sigmoid_gate, norm_before_gate, and gamma_f32 must be 0 or 1");
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
      throw std::invalid_argument("fig_rms_norm_gated: eps must be finite and >= 0");
    }
    const size_t x_bytes = checked_mul_sz(checked_mul_sz(rows, cols, "rms_norm_gated"), 2u, "rms_norm_gated");
    const size_t g_bytes = checked_mul_sz(cols, gamma_f32 == 1u ? 4u : 2u, "rms_norm_gated");
    PreparedOpScope prep_op(grt, {{x, x_bytes}, {gate, x_bytes}, {gamma, g_bytes}}, {{out, x_bytes}});
    gaudirt::ops::rms_norm_gated(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(x), to_addr_ref(gate), to_addr_ref(gamma), to_addr_ref(out),
        rows, cols, eps,
        sigmoid_gate == 1u, norm_before_gate == 1u, gamma_f32 == 1u);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_rms_norm(fig_context_t* ctx,
                     fig_addr_t x,
                     fig_addr_t gamma,
                     fig_addr_t out,
                     uint32_t rows,
                     uint32_t cols,
                     float eps,
                     float weight_offset) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_rms_norm: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {x, gamma, out}, "fig_rms_norm");
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(weight_offset)) {
      throw std::invalid_argument("fig_rms_norm: eps must be finite >= 0 and weight_offset finite");
    }
    const size_t x_bytes = checked_mul_sz(checked_mul_sz(rows, cols, "rms_norm"), 2u, "rms_norm");
    const size_t g_bytes = checked_mul_sz(cols, 2u, "rms_norm");
    PreparedOpScope prep_op(grt, {{x, x_bytes}, {gamma, g_bytes}}, {{out, x_bytes}});
    gaudirt::ops::rms_norm(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(x), to_addr_ref(gamma), to_addr_ref(out),
        rows, cols, eps, weight_offset);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_residual_add(fig_context_t* ctx,
                         fig_addr_t a,
                         fig_addr_t b,
                         fig_addr_t out,
                         uint32_t rows,
                         uint32_t cols,
                         uint32_t dtype) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_residual_add: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {a, b, out}, "fig_residual_add");
    const auto dt = parse_fig_dtype(dtype, "fig_residual_add");
    const size_t bytes = checked_mul_sz(
        checked_mul_sz(rows, cols, "residual_add"), gaudirt::dtype_size(dt), "residual_add");
    PreparedOpScope prep_op(grt, {{a, bytes}, {b, bytes}}, {{out, bytes}});
    gaudirt::ops::residual_add(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(a), to_addr_ref(b), to_addr_ref(out),
        rows, cols, dt);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_fused_add_rms_norm(fig_context_t* ctx,
                               fig_addr_t x,
                               fig_addr_t residual,
                               fig_addr_t gamma,
                               fig_addr_t residual_out,
                               fig_addr_t norm_out,
                               uint32_t rows,
                               uint32_t cols,
                               float eps,
                               float weight_offset) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_fused_add_rms_norm: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {x, residual, gamma, residual_out, norm_out}, "fig_fused_add_rms_norm");
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(weight_offset)) {
      throw std::invalid_argument(
          "fig_fused_add_rms_norm: eps must be finite >= 0 and weight_offset finite");
    }
    const size_t x_bytes = checked_mul_sz(checked_mul_sz(rows, cols, "fused_add_rms_norm"), 2u, "fused_add_rms_norm");
    const size_t g_bytes = checked_mul_sz(cols, 2u, "fused_add_rms_norm");
    PreparedOpScope prep_op(
        grt,
        {{x, x_bytes}, {residual, x_bytes}, {gamma, g_bytes}},
        {{residual_out, x_bytes}, {norm_out, x_bytes}});
    gaudirt::ops::fused_add_rms_norm(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(x), to_addr_ref(residual), to_addr_ref(gamma),
        to_addr_ref(residual_out), to_addr_ref(norm_out),
        rows, cols, eps, weight_offset);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_rotary_pos(fig_context_t* ctx,
                       fig_addr_t query,
                       fig_addr_t key,
                       fig_addr_t positions,
                       fig_addr_t cos_sin_cache,
                       fig_addr_t query_out,
                       fig_addr_t key_out,
                       uint32_t num_tokens,
                       uint32_t num_q_heads,
                       uint32_t num_kv_heads,
                       uint32_t head_dim,
                       uint32_t rotary_dim,
                       uint32_t max_pos,
                       uint32_t is_neox) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_rotary_pos: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {query, key, positions, cos_sin_cache, query_out, key_out}, "fig_rotary_pos");
    if (is_neox > 1u) {
      throw std::invalid_argument("fig_rotary_pos: is_neox must be 0 or 1");
    }
    const size_t q_bytes = checked_mul_sz(
        checked_mul_sz(num_tokens, checked_mul_sz(num_q_heads, head_dim, "rotary_pos"), "rotary_pos"),
        2u, "rotary_pos");
    const size_t k_bytes = checked_mul_sz(
        checked_mul_sz(num_tokens, checked_mul_sz(num_kv_heads, head_dim, "rotary_pos"), "rotary_pos"),
        2u, "rotary_pos");
    const size_t pos_bytes = checked_mul_sz(num_tokens, 4u, "rotary_pos");
    const size_t cs_bytes = checked_mul_sz(
        checked_mul_sz(max_pos, rotary_dim, "rotary_pos"), 2u, "rotary_pos");
    PreparedOpScope prep_op(
        grt,
        {{query, q_bytes}, {key, k_bytes}, {positions, pos_bytes}, {cos_sin_cache, cs_bytes}},
        {{query_out, q_bytes}, {key_out, k_bytes}});
    gaudirt::ops::rotary_pos(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(query), to_addr_ref(key),
        to_addr_ref(positions), to_addr_ref(cos_sin_cache),
        to_addr_ref(query_out), to_addr_ref(key_out),
        num_tokens, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, max_pos, is_neox == 1u);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_swiglu(fig_context_t* ctx,
                   fig_addr_t gate_up,
                   fig_addr_t out,
                   uint32_t rows,
                   uint32_t inter_dim,
                   uint32_t dtype) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_swiglu: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {gate_up, out}, "fig_swiglu");
    const auto dt = parse_fig_dtype(dtype, "fig_swiglu");
    const size_t eb = gaudirt::dtype_size(dt);
    const size_t out_bytes = checked_mul_sz(checked_mul_sz(rows, inter_dim, "swiglu"), eb, "swiglu");
    const size_t in_bytes = checked_mul_sz(out_bytes, 2u, "swiglu");
    PreparedOpScope prep_op(grt, {{gate_up, in_bytes}}, {{out, out_bytes}});
    gaudirt::ops::swiglu(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(gate_up), to_addr_ref(out),
        rows, inter_dim, dt);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_gated_mul_add(fig_context_t* ctx,
                          fig_addr_t x,
                          fig_addr_t gate,
                          fig_addr_t residual,
                          fig_addr_t out,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t sigmoid_gate,
                          uint32_t gate_is_row_scalar,
                          uint32_t dtype,
                          uint32_t gate_dtype) {
  clear_last_error();
  if (!ctx || !ctx->grt) {
    set_last_error("fig_gated_mul_add: ctx is null");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    check_eager_refs(grt, {x, gate, residual, out}, "fig_gated_mul_add");
    if (sigmoid_gate > 1u || gate_is_row_scalar > 1u) {
      throw std::invalid_argument(
          "fig_gated_mul_add: sigmoid_gate and gate_is_row_scalar must be 0 or 1");
    }
    const auto dt = parse_fig_dtype(dtype, "fig_gated_mul_add");
    const auto gdt = parse_fig_dtype(gate_dtype, "fig_gated_mul_add");
    const size_t x_bytes = checked_mul_sz(
        checked_mul_sz(rows, cols, "gated_mul_add"), gaudirt::dtype_size(dt), "gated_mul_add");
    const size_t gate_elems = (gate_is_row_scalar == 1u)
                                  ? static_cast<size_t>(rows)
                                  : checked_mul_sz(rows, cols, "gated_mul_add");
    const size_t g_bytes = checked_mul_sz(gate_elems, gaudirt::dtype_size(gdt), "gated_mul_add");
    const size_t res_bytes = (residual.patch_id != 0u || residual.addr != 0ull) ? x_bytes : 0u;
    PreparedOpScope prep_op(grt, {{x, x_bytes}, {gate, g_bytes}, {residual, res_bytes}}, {{out, x_bytes}});
    gaudirt::ops::gated_mul_add(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt),
        to_addr_ref(x), to_addr_ref(gate), to_addr_ref(residual), to_addr_ref(out),
        rows, cols,
        sigmoid_gate == 1u, gate_is_row_scalar == 1u, dt, gdt);
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int32_t fig_moe_block(fig_context_t* ctx,
                      const fig_moe_config_t* cfg,
                      fig_addr_t x_bf16,
                      fig_addr_t w_router_bf16,
                      fig_addr_t correction_bias,
                      fig_addr_t w13,
                      fig_addr_t w13_scale,
                      fig_addr_t w2,
                      fig_addr_t w2_scale,
                      fig_addr_t residual,
                      fig_addr_t out,
                      fig_addr_t hbm_workspace,
                      uint64_t hbm_workspace_bytes) {
  clear_last_error();
  if (!ctx || !ctx->grt || !cfg) {
    set_last_error("fig_moe_block: null argument");
    return FIG_ERR_INVALID_ARG;
  }
  try {
    grt_context_t* grt = ctx->grt;
    gaudirt::capi::ContextLock lk(grt);
    auto& sram = gaudirt::capi::sram_arena(grt);
    check_eager_refs(grt,
                     {x_bf16, w_router_bf16, correction_bias, w13, w13_scale,
                      w2, w2_scale, residual, out, hbm_workspace},
                     "fig_moe_block");
    const auto mcfg = parse_moe_config(*cfg, "fig_moe_block");
    const size_t aligned_used = (sram.used() + 255u) & ~size_t(255u);
    const size_t aligned_rem = (aligned_used <= sram.capacity()) ? (sram.capacity() - aligned_used) : 0u;
    const auto plan = gaudirt::ops::MoePlan::plan(mcfg, aligned_rem);

    // Single-point HBM workspace validation against the exact plan about to execute.
    const bool ws_present = (hbm_workspace.patch_id != 0u || hbm_workspace.addr != 0ull);
    if (!plan.fits_in_sram) {
      if (!ws_present) {
        throw std::invalid_argument(
            "fig_moe_block: plan requires explicit hbm_workspace (" +
            std::to_string(plan.workspace_bytes) + " bytes; available aligned SRAM = " +
            std::to_string(aligned_rem) + " bytes)");
      }
      if (hbm_workspace_bytes != FIG_UNKNOWN_BYTES &&
          hbm_workspace_bytes < plan.workspace_bytes) {
        throw std::invalid_argument(
            "fig_moe_block: hbm_workspace too small (" +
            std::to_string(hbm_workspace_bytes) + " < required " +
            std::to_string(plan.workspace_bytes) + " bytes)");
      }
    }

    const size_t T = plan.cfg.num_tokens;
    const size_t H = plan.cfg.hidden_dim;
    const size_t I = plan.cfg.inter_dim;
    const size_t E = plan.cfg.num_experts;
    const size_t El = plan.local_experts;
    const size_t out_eb = gaudirt::dtype_size(plan.cfg.out_dtype);

    const size_t x_bytes = checked_mul_sz(checked_mul_sz(T, H, "moe_block"), 2u, "moe_block");
    const size_t wr_bytes = checked_mul_sz(checked_mul_sz(E, H, "moe_block"), 2u, "moe_block");
    const size_t cb_bytes =
        (correction_bias.patch_id != 0u || correction_bias.addr != 0ull)
            ? checked_mul_sz(E, 4u, "moe_block")
            : 0u;
    const size_t out_bytes = checked_mul_sz(checked_mul_sz(T, H, "moe_block"), out_eb, "moe_block");
    const size_t res_bytes =
        (residual.patch_id != 0u || residual.addr != 0ull) ? out_bytes : 0u;

    size_t w13_bytes = 0u, w13s_bytes = 0u, w2_bytes = 0u, w2s_bytes = 0u;
    if (plan.cfg.quant_mode == gaudirt::ops::MoeQuantMode::BF16) {
      w13_bytes = checked_mul_sz(checked_mul_sz(checked_mul_sz(2u * I, H, "moe_block"), El, "moe_block"), 2u, "moe_block");
      w2_bytes = checked_mul_sz(checked_mul_sz(checked_mul_sz(H, I, "moe_block"), El, "moe_block"), 2u, "moe_block");
    } else if (plan.cfg.quant_mode == gaudirt::ops::MoeQuantMode::BlockFP8_128) {
      w13_bytes = checked_mul_sz(checked_mul_sz(2u * I, H, "moe_block"), El, "moe_block");
      w2_bytes = checked_mul_sz(checked_mul_sz(H, I, "moe_block"), El, "moe_block");
      const size_t n13_blk = (2u * I + 127u) / 128u;
      const size_t h_blk = (H + 127u) / 128u;
      const size_t i_blk = (I + 127u) / 128u;
      w13s_bytes = checked_mul_sz(checked_mul_sz(checked_mul_sz(n13_blk, h_blk, "moe_block"), El, "moe_block"), 4u, "moe_block");
      w2s_bytes = checked_mul_sz(checked_mul_sz(checked_mul_sz(h_blk, i_blk, "moe_block"), El, "moe_block"), 4u, "moe_block");
    } else {
      // OCP MXFP4: w13 {I, H, El} u8, w13_scale {2*I, H/32, El} u8, w2 {H/2, I, El} u8, w2_scale {H, I/32, El} u8
      w13_bytes = checked_mul_sz(checked_mul_sz(I, H, "moe_block"), El, "moe_block");
      w13s_bytes = checked_mul_sz(checked_mul_sz(2u * I, H / 32u, "moe_block"), El, "moe_block");
      w2_bytes = checked_mul_sz(checked_mul_sz(H / 2u, I, "moe_block"), El, "moe_block");
      w2s_bytes = checked_mul_sz(checked_mul_sz(H, I / 32u, "moe_block"), El, "moe_block");
    }

    const size_t ws_bytes = plan.fits_in_sram ? 0u : plan.workspace_bytes;
    PreparedOpScope prep_op(
        grt,
        {{x_bf16, x_bytes}, {w_router_bf16, wr_bytes}, {correction_bias, cb_bytes},
         {w13, w13_bytes}, {w13_scale, w13s_bytes},
         {w2, w2_bytes}, {w2_scale, w2s_bytes},
         {residual, res_bytes}},
        {{out, out_bytes}, {hbm_workspace, ws_bytes}},
        plan.sram_workspace_bytes);
    gaudirt::ops::moe_block(
        gaudirt::capi::stream(grt), gaudirt::capi::kernel_cache(grt), sram, plan,
        to_addr_ref(x_bf16),
        to_addr_ref(w_router_bf16), to_addr_ref(correction_bias),
        to_addr_ref(w13), to_addr_ref(w13_scale),
        to_addr_ref(w2), to_addr_ref(w2_scale),
        to_addr_ref(residual), to_addr_ref(out),
        to_addr_ref(hbm_workspace));
    prep_op.commit();
    return FIG_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

}  // extern "C"
