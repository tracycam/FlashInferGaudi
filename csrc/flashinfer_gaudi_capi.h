// SPDX-License-Identifier: Apache-2.0
// Pure C11 ABI for FlashInferGaudi (L3a shared native execution context & thin binding
// over GaudiRT v2.0 L0/L1/L2).
// Strictly self-contained C11 header depending only on <stddef.h> and <stdint.h>.
#ifndef FLASHINFER_GAUDI_CAPI_H_
#define FLASHINFER_GAUDI_CAPI_H_

#include <stddef.h>
#include <stdint.h>

// Out-of-band sentinel for default 48 MiB on-chip SRAM capacity in plan queries.
// Literal 0 always means 0 bytes of available SRAM (e.g., pure-HBM MoE planning).
#define FIG_SRAM_CAPACITY_DEFAULT UINT64_MAX

// Out-of-band sentinel for unknown caller buffer capacity (e.g., unshaped PatchParam
// or bare raw pointer; PatchParams remain validated on graph set_addr()).
#define FIG_UNKNOWN_BYTES UINT64_MAX

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fig_status_t {
  FIG_OK = 0,
  FIG_ERR_INVALID_ARG = -1,
  FIG_ERR_RUNTIME = -2,
  FIG_ERR_UNSUPPORTED = -3,
} fig_status_t;

typedef enum fig_dtype_t {
  FIG_DTYPE_BF16 = 0,
  FIG_DTYPE_FP32 = 1,
  FIG_DTYPE_INT32 = 2,
  FIG_DTYPE_UINT8 = 3,
  FIG_DTYPE_FP8_143 = 4,
} fig_dtype_t;

typedef enum fig_moe_quant_mode_t {
  FIG_MOE_QUANT_BF16 = 0,
  FIG_MOE_QUANT_BLOCK_FP8_128 = 1,
  FIG_MOE_QUANT_MXFP4 = 2,
} fig_moe_quant_mode_t;

typedef enum fig_moe_scoring_mode_t {
  FIG_MOE_SCORING_SOFTMAX = 0,
  FIG_MOE_SCORING_SIGMOID = 1,
  FIG_MOE_SCORING_SQRT_SOFTPLUS = 2,
} fig_moe_scoring_mode_t;

typedef enum fig_moe_act_mode_t {
  FIG_MOE_ACT_SILU = 0,
  FIG_MOE_ACT_SILU_OAI = 1,
  FIG_MOE_ACT_GELU_TANH = 2,
} fig_moe_act_mode_t;

typedef enum fig_moe_exec_mode_t {
  FIG_MOE_EXEC_AUTO = 0,
  FIG_MOE_EXEC_VPU_STREAMING = 1,
  FIG_MOE_EXEC_HYBRID_MME = 2,
} fig_moe_exec_mode_t;

typedef enum fig_kv_layout_t {
  FIG_KV_NHD = 0,  // [num_pages, page_size, num_kv_heads, head_dim]
  FIG_KV_HND = 1,  // [num_pages, num_kv_heads, page_size, head_dim]
} fig_kv_layout_t;

typedef enum fig_delta_decay_mode_t {
  FIG_DELTA_DECAY_SCALAR = 0,  // GDN: log_decay [num_tokens, num_v_heads] FP32
  FIG_DELTA_DECAY_PER_KEY = 1, // KDA: log_decay [num_tokens, num_v_heads, head_k_dim] FP32
} fig_delta_decay_mode_t;

// Optional release callback for pinning foreign/external host tensor owners across
// async submissions and captured graphs without leaking Python/Torch into C11 ABI.
typedef void (*fig_release_fn_t)(void* opaque);

// Device address reference mirroring gaudirt::AddrRef:
//   - Fixed device address : patch_id == 0, graph_id == 0, patch_offset == 0, addr == dev_ptr (0 = absent)
//   - Patchable graph slot : patch_id > 0, graph_id > 0, patch_offset == byte offset from patched base
typedef struct fig_addr_t {
  uint64_t addr;
  uint64_t graph_id;
  uint32_t patch_id;
  int64_t patch_offset;
} fig_addr_t;

typedef struct fig_plan_request_t {
  const int32_t* qo_indptr;               // [batch_size + 1]
  const int32_t* paged_kv_indptr;         // [batch_size + 1]
  const int32_t* paged_kv_indices;        // [paged_kv_indices_len]
  const int32_t* paged_kv_last_page_len;  // [batch_size]
  uint32_t batch_size;
  uint32_t paged_kv_indices_len;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t page_size;
  uint32_t kv_layout;           // fig_kv_layout_t
  uint32_t causal;              // 0 or 1
  int32_t window_left;          // -1 = disabled; >= 0 -> inclusive window_left + 1 tokens
  uint32_t has_sm_scale;        // 0 = auto 1/sqrt(head_dim); 1 = use explicit sm_scale (incl. 0.0)
  float sm_scale;               // Used verbatim (>= 0.0) when has_sm_scale == 1
  float logits_soft_cap;        // <= 0 -> disabled
  uint32_t max_num_pages;       // 0 = infer max(paged_kv_indices) + 1
  uint32_t tile_q;              // 0 = auto
  uint32_t tile_k;              // 0 = auto
  uint64_t sram_capacity_bytes; // 0 = default 48 MiB (or context remaining SRAM)
} fig_plan_request_t;

typedef struct fig_plan_summary_t {
  uint32_t num_requests;
  uint32_t total_q_tokens;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t page_size;
  uint32_t required_num_pages;
  uint32_t kv_layout;
  uint32_t tile_q;
  uint32_t tile_k;
  uint64_t max_sram_bytes;
  uint64_t gather_index_count;
  uint64_t gather_index_bytes;
  uint32_t num_segments;
  uint64_t total_mme_ops;
  uint64_t total_tpc_ops;
  uint64_t total_virtual_sob_waits;
  float effective_sm_scale;
} fig_plan_summary_t;

typedef struct fig_graph_stats_t {
  uint64_t num_mme_ops;
  uint64_t num_tpc_ops;
  uint64_t num_edma_ops;
  uint64_t num_virtual_sob_waits;
  uint64_t immutable_blob_bytes;
  uint64_t patched_blob_bytes;
  uint64_t peak_capture_sram_bytes;
} fig_graph_stats_t;

typedef struct fig_gemm_params_t {
  fig_addr_t a;
  fig_addr_t b;
  fig_addr_t c;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t dtype_in;    // FIG_DTYPE_BF16 or FIG_DTYPE_FP32
  uint32_t dtype_out;   // FIG_DTYPE_BF16 or FIG_DTYPE_FP32
  uint32_t trans_b;     // 0 or 1
  uint32_t accumulate;  // 0 or 1
  uint32_t batch;       // >= 1
  uint32_t lda;         // 0 = contiguous default (elements)
  uint32_t ldb;         // 0 = contiguous default (elements)
  uint32_t ldc;         // 0 = contiguous default (elements)
  int64_t stride_a;     // < 0 = contiguous default, 0 = broadcast, > 0 = strided (elements)
  int64_t stride_b;
  int64_t stride_c;
} fig_gemm_params_t;

typedef struct fig_causal_conv1d_config_t {
  uint32_t dim;
  uint32_t width;
  uint32_t state_len;
  uint32_t num_slots;
  uint32_t apply_silu;    // 0 or 1
  int32_t pad_slot_id;
  uint32_t weight_dtype;  // FIG_DTYPE_BF16 or FIG_DTYPE_FP32
} fig_causal_conv1d_config_t;

typedef struct fig_delta_rule_config_t {
  uint32_t num_k_heads;
  uint32_t num_v_heads;
  uint32_t head_k_dim;
  uint32_t head_v_dim;
  uint32_t num_slots;
  uint32_t decay_mode;   // fig_delta_decay_mode_t
  uint32_t state_dtype;  // FIG_DTYPE_FP32 or FIG_DTYPE_BF16
  uint32_t l2_norm_qk;   // 0 or 1
  uint32_t has_q_scale;  // 0 = auto 1/sqrt(head_k_dim); 1 = explicit q_scale
  float q_scale;
  int32_t pad_slot_id;
} fig_delta_rule_config_t;

typedef struct fig_delta_wy_plan_info_t {
  uint32_t num_tokens;
  uint32_t batch_size;
  uint32_t gqa_ratio;
  uint32_t num_chunks;
  uint32_t use_mme_scan;
  uint32_t stripe_k_heads;
  uint32_t stripe_v_heads;
  uint32_t stripe_chunks;
  uint32_t num_head_stripes;
  uint32_t num_chunk_stripes;
  uint32_t total_stripes;
  uint64_t sram_workspace_bytes;
  uint64_t total_tpc_ops;
  uint64_t total_mme_ops;
  uint32_t fits_graph_budget;
} fig_delta_wy_plan_info_t;

typedef struct fig_moe_config_t {
  uint32_t num_tokens;
  uint32_t hidden_dim;
  uint32_t inter_dim;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t local_begin;
  uint32_t local_experts;  // 0 = num_experts (full single-card MoE)
  uint32_t quant_mode;     // fig_moe_quant_mode_t
  uint32_t scoring_mode;   // fig_moe_scoring_mode_t
  uint32_t act_mode;       // fig_moe_act_mode_t
  uint32_t exec_mode;      // fig_moe_exec_mode_t
  uint32_t mme_capacity;   // 0 = auto
  uint32_t renormalize;    // 0 or 1
  float routed_scale;
  float clamp_limit;       // <= 0 disabled
  uint32_t out_dtype;      // FIG_DTYPE_BF16 or FIG_DTYPE_FP32
} fig_moe_config_t;

typedef struct fig_moe_plan_info_t {
  uint32_t resolved_mode;       // fig_moe_exec_mode_t
  uint32_t local_experts;
  uint32_t max_pairs;
  uint32_t max_groups;
  uint32_t i_pad;
  uint32_t h_pad;
  uint32_t mme_cap;
  uint32_t mme_num_tiles;
  uint32_t mme_zero_overflow;   // 0 or 1
  uint32_t mme_chunk_experts;
  uint64_t workspace_bytes;
  uint64_t sram_workspace_bytes;
  uint32_t fits_in_sram;        // 0 or 1
  uint32_t uses_split_sram;     // 0 or 1
} fig_moe_plan_info_t;

typedef struct fig_host_plan_t fig_host_plan_t;
typedef struct fig_context_t fig_context_t;
typedef struct fig_buffer_t fig_buffer_t;
typedef struct fig_compiled_plan_t fig_compiled_plan_t;
typedef struct fig_graph_t fig_graph_t;

// Returns 1 if compiled with Gaudi2 device support, 0 for pure-host planning builds.
int32_t fig_has_device_support(void);

// Thread-local error message from the most recent failing C API call.
const char* fig_last_error(void);

// =============================================================================
// Pure-Host Planning & Slot Mapping (always available, zero Gaudi SDK required)
// =============================================================================

int32_t fig_host_plan_create(const fig_plan_request_t* req,
                             fig_host_plan_t** out_plan,
                             fig_plan_summary_t* out_summary);

void fig_host_plan_destroy(fig_host_plan_t* plan);

int32_t fig_host_plan_copy_gather_indices(const fig_host_plan_t* plan,
                                          int32_t* dst,
                                          size_t dst_count);

int32_t fig_host_plan_copy_q_offsets(const fig_host_plan_t* plan,
                                     uint32_t* dst,
                                     size_t dst_count);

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
                               int32_t* out_slots);

// Pure-host query of GaudiRT DeltaRule Scalar WY chunked prefill plan (SRAM & op budgets).
// Pass FIG_SRAM_CAPACITY_DEFAULT (UINT64_MAX) for the default 48 MiB SRAM capacity;
// literal 0 means 0 bytes of available SRAM.
int32_t fig_delta_rule_wy_plan_query(const fig_delta_rule_config_t* cfg,
                                     uint32_t num_tokens,
                                     uint32_t batch_size,
                                     uint64_t sram_capacity_bytes,
                                     fig_delta_wy_plan_info_t* out_info);

// Pure-host query of GaudiRT MoE execution plan (engine selection, SRAM/HBM workspace sizes).
// Pass FIG_SRAM_CAPACITY_DEFAULT (UINT64_MAX) for the default 48 MiB SRAM capacity;
// literal 0 always means 0 bytes of available SRAM (pure-HBM mode).
int32_t fig_moe_plan_query(const fig_moe_config_t* cfg,
                           uint64_t sram_capacity_bytes,
                           fig_moe_plan_info_t* out_info);

// =============================================================================
// Single-Card Gaudi2 Shared Native Context & Execution API
// (available when fig_has_device_support() == 1)
// =============================================================================

int32_t fig_context_create(uint32_t module_id,
                           const char* aot_dir,
                           const char* include_dir,
                           const char* cache_dir,
                           fig_context_t** out_ctx);

// Retains an additional shared handle to the exact same native Device, Compute Stream,
// KernelCache, SramArena, and buffer lifetime registry (for zero-copy peer frontend interop).
int32_t fig_context_retain(fig_context_t* ctx, fig_context_t** out_ctx);

// Retains an existing GaudiRT L3a `grt_context_t*` handle (passed as opaque void*) owned by a
// sibling frontend (e.g., PyTorch PrivateUse1) for zero-copy same-stream/same-graph interop.
int32_t fig_context_from_grt(void* grt_ctx, fig_context_t** out_ctx);

// Returns the underlying `grt_context_t*` handle (borrowed; valid while `ctx` is alive).
void* fig_context_grt_handle(const fig_context_t* ctx);

// Releases one handle; drains the Compute Stream only when the final context handle closes.
void fig_context_destroy(fig_context_t* ctx);

uint64_t fig_context_id(const fig_context_t* ctx);
uint32_t fig_context_module_id(const fig_context_t* ctx);
uint32_t fig_context_handle_count(const fig_context_t* ctx);

int32_t fig_context_sync(fig_context_t* ctx);

// Monotonic submission sequence counter and non-blocking completion poll (also reaps retired buffers).
uint64_t fig_context_last_submit_seq(const fig_context_t* ctx);
uint64_t fig_context_poll_completed_seq(fig_context_t* ctx);

uint64_t fig_context_sram_capacity(const fig_context_t* ctx);
uint64_t fig_context_sram_used(const fig_context_t* ctx);
uint64_t fig_context_hbm_allocated_bytes(const fig_context_t* ctx);
uint64_t fig_context_hbm_peak_bytes(const fig_context_t* ctx);

int32_t fig_context_is_capturing(const fig_context_t* ctx);
// Monotonic non-zero ID of the currently active capture (0 when not capturing).
uint64_t fig_context_capture_id(const fig_context_t* ctx);
uint64_t fig_context_captured_tpc_ops(const fig_context_t* ctx);
uint64_t fig_context_captured_mme_ops(const fig_context_t* ctx);

// Pins an unmanaged external host owner to either the active capture (when expected_capture_id > 0)
// or the most recent Eager submission (when expected_capture_id == 0).
// On FIG_OK, ownership transfers to the native context and release_fn(opaque) is invoked once
// the owning graph/submission completes; on error, release_fn is NOT invoked.
int32_t fig_context_pin_external(fig_context_t* ctx,
                                 uint64_t expected_capture_id,
                                 void* opaque,
                                 fig_release_fn_t release_fn);

int32_t fig_buffer_alloc(fig_context_t* ctx, size_t bytes, fig_buffer_t** out_buf);

// Releases caller's buffer handle; underlying HBM remains allocated until all in-flight ops complete.
void fig_buffer_free(fig_buffer_t* buf);

uint64_t fig_buffer_addr(const fig_buffer_t* buf);

size_t fig_buffer_size(const fig_buffer_t* buf);

// Synchronous host<->device transfers; automatically wait for in-flight Compute dependencies
// on the target address range before overwriting (H2D/memset) or reading back (D2H).
int32_t fig_copy_h2d(fig_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes);

int32_t fig_copy_d2h(fig_context_t* ctx, void* dst, uint64_t src_addr, size_t bytes);

int32_t fig_memset_u32(fig_context_t* ctx, uint64_t dst_addr, uint32_t value, size_t bytes);

// =============================================================================
// Paged Attention Compiled Plan (Metadata-Only Reuse + Topology Epoch + Capture)
// =============================================================================

int32_t fig_compiled_plan_create(fig_context_t* ctx,
                                 const fig_plan_request_t* req,
                                 uint64_t workspace_addr,
                                 size_t workspace_bytes,
                                 fig_compiled_plan_t** out_plan,
                                 fig_plan_summary_t* out_summary);

// Updates an existing compiled plan in place at the same workspace base address.
// - Page-ID-only update (*out_reused_graph = 1): topology_epoch stays UNCHANGED; any outer
//   GraphExec that recorded this plan remains valid and reads the new page table on next launch.
// - Structural rebuild (*out_reused_graph = 0): compiles replacement first (strong exception
//   safety), drains in-flight uses of the workspace, uploads new gather indices, and increments
//   topology_epoch so stale outer graphs fail fast before submitting.
int32_t fig_compiled_plan_update(fig_compiled_plan_t* plan,
                                 const fig_plan_request_t* req,
                                 size_t workspace_bytes,
                                 fig_plan_summary_t* out_summary,
                                 uint32_t* out_reused_graph);

uint64_t fig_compiled_plan_topology_epoch(const fig_compiled_plan_t* plan);

int32_t fig_compiled_plan_wait(fig_compiled_plan_t* plan);

int32_t fig_compiled_plan_run(fig_compiled_plan_t* plan,
                              uint64_t q_addr,
                              uint64_t k_cache_addr,
                              uint64_t v_cache_addr,
                              uint64_t out_addr);

// Records a single-segment paged-attention plan flatly into the active outer capture
// via L2 batch_paged_attention_sram (supports fixed addresses and PatchSlots).
// Binds the outer graph to `plan`'s current topology_epoch and live lease; structural plan()
// rebuilds or plan destruction invalidate future launches of the recorded outer graph.
int32_t fig_compiled_plan_record(fig_compiled_plan_t* plan,
                                 fig_addr_t q_addr,
                                 fig_addr_t k_cache_addr,
                                 fig_addr_t v_cache_addr,
                                 fig_addr_t out_addr);

// Drains any in-flight run() or outer GraphExec using this plan's workspace, invalidates its
// lease for future outer graph launches, and releases its exclusive workspace claim.
void fig_compiled_plan_destroy(fig_compiled_plan_t* plan);

// Appends K/V tokens [nnz, num_kv_heads, head_dim] BF16 into paged KV cache (NHD or HND)
// asynchronously on ctx's Compute Stream using pre-computed host or device slots.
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
                                       uint32_t kv_layout);

// Composable device-slot append accepting fig_addr_t (works in Eager, static Capture & PatchParam).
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
                                      uint32_t kv_layout);

// =============================================================================
// Composable Outer Single-Graph Capture & Replay
// =============================================================================

int32_t fig_capture_begin(fig_context_t* ctx);

int32_t fig_capture_param_addr(fig_context_t* ctx,
                               uint64_t initial_addr,
                               fig_addr_t* out_param);

int32_t fig_capture_end(fig_context_t* ctx, fig_graph_t** out_graph);

void fig_capture_abort(fig_context_t* ctx);

// Updates a base PatchParam slot address. Validates against the slot's recorded minimum
// required byte span (for managed buffers automatically, and against buffer_bytes when > 0).
// On error, leaves the prior binding untouched so the graph remains launchable.
// If external_release_fn != NULL, pins external_opaque to this slot (and retains it across
// every launched submission using this binding until that submission completes).
int32_t fig_graph_set_addr_checked(fig_graph_t* graph,
                                   fig_addr_t param,
                                   uint64_t new_addr,
                                   size_t buffer_bytes,
                                   void* external_opaque,
                                   fig_release_fn_t external_release_fn);

int32_t fig_graph_set_addr(fig_graph_t* graph,
                           fig_addr_t param,
                           uint64_t new_addr);

uint64_t fig_graph_slot_required_bytes(const fig_graph_t* graph, fig_addr_t param);

int32_t fig_graph_launch(fig_context_t* ctx, fig_graph_t* graph);

int32_t fig_graph_stats(const fig_graph_t* graph, fig_graph_stats_t* out_stats);

void fig_graph_destroy(fig_graph_t* graph);

// =============================================================================
// Demand-Driven Composable L1/L2 Ops (work identically in Eager & Capture)
// =============================================================================

int32_t fig_gemm(fig_context_t* ctx, const fig_gemm_params_t* params);

int32_t fig_edma_copy_2d(fig_context_t* ctx,
                         fig_addr_t dst,
                         fig_addr_t src,
                         uint32_t row_bytes,
                         uint32_t rows,
                         uint32_t dst_stride,
                         uint32_t src_stride);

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
                                  uint32_t batch_size);

int32_t fig_causal_conv1d_update(fig_context_t* ctx,
                                 const fig_causal_conv1d_config_t* cfg,
                                 fig_addr_t x,
                                 fig_addr_t weight,
                                 fig_addr_t bias,
                                 fig_addr_t state_indices,
                                 fig_addr_t conv_state,
                                 fig_addr_t out,
                                 uint32_t batch_size);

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
                                     uint32_t param_dtype);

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
                                 uint32_t batch_size);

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
                                  uint32_t batch_size);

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
                           uint32_t gamma_f32);

int32_t fig_rms_norm(fig_context_t* ctx,
                     fig_addr_t x,
                     fig_addr_t gamma,
                     fig_addr_t out,
                     uint32_t rows,
                     uint32_t cols,
                     float eps,
                     float weight_offset);

int32_t fig_residual_add(fig_context_t* ctx,
                         fig_addr_t a,
                         fig_addr_t b,
                         fig_addr_t out,
                         uint32_t rows,
                         uint32_t cols,
                         uint32_t dtype);

int32_t fig_fused_add_rms_norm(fig_context_t* ctx,
                               fig_addr_t x,
                               fig_addr_t residual,
                               fig_addr_t gamma,
                               fig_addr_t residual_out,
                               fig_addr_t norm_out,
                               uint32_t rows,
                               uint32_t cols,
                               float eps,
                               float weight_offset);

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
                       uint32_t is_neox);

int32_t fig_swiglu(fig_context_t* ctx,
                   fig_addr_t gate_up,
                   fig_addr_t out,
                   uint32_t rows,
                   uint32_t inter_dim,
                   uint32_t dtype);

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
                          uint32_t gate_dtype);

// hbm_workspace_bytes: exact byte capacity of `hbm_workspace` (0 if absent;
// FIG_UNKNOWN_BYTES only for unshaped PatchParams / raw pointers without known size).
// Capacity is validated in C++ against the single aligned remaining-SRAM plan before launch/capture.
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
                      uint64_t hbm_workspace_bytes);

typedef struct fig_dynamic_paged_config_t {
  uint32_t batch_size;
  uint32_t q_len;
  uint32_t kv_bucket_len;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t page_size;
  uint32_t max_num_pages;
  uint32_t max_blocks_per_seq;
  uint32_t kv_layout;       // FIG_KV_NHD or FIG_KV_HND
  uint32_t causal;          // 0 or 1
  int32_t window_left;      // -1 disables; >= 0 => window_size = window_left + 1
  float logits_soft_cap;    // <= 0 disables
  uint32_t has_sm_scale;    // 0 = auto 1/sqrt(head_dim), 1 = explicit sm_scale
  float sm_scale;
  uint32_t tile_q;          // 0 = auto
  uint32_t tile_k;          // 0 = auto
  uint32_t derive_q_start;  // 1 = max(0, seq_len - q_len), 0 = q_start_offset
  uint32_t q_start_offset;
} fig_dynamic_paged_config_t;

// Device-dynamic bucketed Paged Attention (reads block_tables & seq_lens on device).
// Works identically in Eager mode and inside outer single-graph capture (zero recompile
// as seq_lens grow or page IDs change within kv_bucket_len).
int32_t fig_paged_attention_dynamic(fig_context_t* ctx,
                                    const fig_dynamic_paged_config_t* cfg,
                                    fig_addr_t q_addr,
                                    fig_addr_t k_cache_addr,
                                    fig_addr_t v_cache_addr,
                                    fig_addr_t block_tables_addr,
                                    fig_addr_t seq_lens_addr,
                                    fig_addr_t out_addr);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // FLASHINFER_GAUDI_CAPI_H_
