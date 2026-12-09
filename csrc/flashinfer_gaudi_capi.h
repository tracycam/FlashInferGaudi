// SPDX-License-Identifier: Apache-2.0
// Pure C11 ABI for FlashInferGaudi (L3 thin binding over GaudiRT v2.0 L0/L2).
// Strictly self-contained C11 header depending only on <stddef.h> and <stdint.h>.
#ifndef FLASHINFER_GAUDI_CAPI_H_
#define FLASHINFER_GAUDI_CAPI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fig_status_t {
  FIG_OK = 0,
  FIG_ERR_INVALID_ARG = -1,
  FIG_ERR_RUNTIME = -2,
  FIG_ERR_UNSUPPORTED = -3,
} fig_status_t;

typedef enum fig_kv_layout_t {
  FIG_KV_NHD = 0,  // [num_pages, page_size, num_kv_heads, head_dim]
  FIG_KV_HND = 1,  // [num_pages, num_kv_heads, page_size, head_dim]
} fig_kv_layout_t;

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

typedef struct fig_host_plan_t fig_host_plan_t;
typedef struct fig_context_t fig_context_t;
typedef struct fig_buffer_t fig_buffer_t;
typedef struct fig_compiled_plan_t fig_compiled_plan_t;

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

// =============================================================================
// Single-Card Gaudi2 Execution API (available when fig_has_device_support() == 1)
// =============================================================================

int32_t fig_context_create(uint32_t module_id,
                           const char* aot_dir,
                           const char* include_dir,
                           const char* cache_dir,
                           fig_context_t** out_ctx);

void fig_context_destroy(fig_context_t* ctx);

int32_t fig_context_sync(fig_context_t* ctx);

// Monotonic submission sequence counter and non-blocking completion poll (also reaps retired buffers).
uint64_t fig_context_last_submit_seq(const fig_context_t* ctx);
uint64_t fig_context_poll_completed_seq(fig_context_t* ctx);

uint64_t fig_context_sram_capacity(const fig_context_t* ctx);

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

// Compiles a FlashInfer paged-attention batch into 1..N GraphExec segments and uploads
// flat_gather_indices ONCE into [workspace_addr, workspace_addr + gather_index_bytes).
// Each live compiled plan exclusively owns its claimed workspace byte interval; overlapping
// an active plan's workspace interval fails fast with FIG_ERR_INVALID_ARG until that plan is destroyed.
int32_t fig_compiled_plan_create(fig_context_t* ctx,
                                 const fig_plan_request_t* req,
                                 uint64_t workspace_addr,
                                 size_t workspace_bytes,
                                 fig_compiled_plan_t** out_plan,
                                 fig_plan_summary_t* out_summary);

// Waits for any in-flight run() of `plan` to complete.
int32_t fig_compiled_plan_wait(fig_compiled_plan_t* plan);

// Launches compiled paged attention asynchronously on ctx's Compute Stream (zero sync!).
int32_t fig_compiled_plan_run(fig_compiled_plan_t* plan,
                              uint64_t q_addr,
                              uint64_t k_cache_addr,
                              uint64_t v_cache_addr,
                              uint64_t out_addr);

// Waits for any in-flight run() of `plan` before releasing its exclusive workspace claim.
void fig_compiled_plan_destroy(fig_compiled_plan_t* plan);

// Appends K/V tokens [nnz, num_kv_heads, head_dim] BF16 into paged KV cache (NHD or HND)
// asynchronously on ctx's Compute Stream using pre-computed device or host slots.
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

int32_t fig_append_paged_kv_dev_slots(fig_context_t* ctx,
                                      uint64_t key_addr,
                                      uint64_t value_addr,
                                      uint64_t dev_slots_addr,
                                      uint32_t nnz,
                                      uint64_t k_cache_addr,
                                      uint64_t v_cache_addr,
                                      uint32_t num_kv_heads,
                                      uint32_t head_dim,
                                      uint32_t max_num_pages,
                                      uint32_t page_size,
                                      uint32_t kv_layout);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // FLASHINFER_GAUDI_CAPI_H_
