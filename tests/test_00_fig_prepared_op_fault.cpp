// SPDX-License-Identifier: Apache-2.0
// Cross-boundary fault-injection regression suite against the UNMODIFIED
// `libflashinfer_gaudi.so` + `libgaudirt_c.so` under `LD_PRELOAD=libgaudirt_test_mock_scal.so`.
#include "flashinfer_gaudi_capi.h"
#include "gaudirt/c_api.h"
#include "test_mock_scal.h"

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {
thread_local int g_alloc_fail_countdown = -1;
thread_local const volatile uint32_t* g_alloc_trigger_ptr = nullptr;
thread_local uint32_t g_alloc_trigger_val = 0u;
thread_local int g_alloc_injected = 0;

bool should_fail_alloc() noexcept {
  if (g_alloc_fail_countdown < 0) return false;
  if (g_alloc_trigger_ptr != nullptr && *g_alloc_trigger_ptr < g_alloc_trigger_val) {
    return false;
  }
  if (g_alloc_fail_countdown == 0) {
    g_alloc_fail_countdown = -1;
    ++g_alloc_injected;
    return true;
  }
  --g_alloc_fail_countdown;
  return false;
}

struct AllocFaultScope {
  explicit AllocFaultScope(int countdown,
                           const volatile uint32_t* trigger_ptr = nullptr,
                           uint32_t trigger_val = 0u) noexcept {
    g_alloc_injected = 0;
    g_alloc_trigger_ptr = trigger_ptr;
    g_alloc_trigger_val = trigger_val;
    g_alloc_fail_countdown = countdown;
  }
  ~AllocFaultScope() noexcept {
    g_alloc_fail_countdown = -1;
    g_alloc_trigger_ptr = nullptr;
    g_alloc_trigger_val = 0u;
  }
};
}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define FIG_TEST_ALLOC_ATTR __attribute__((noinline, visibility("default")))
#else
#define FIG_TEST_ALLOC_ATTR
#endif

FIG_TEST_ALLOC_ATTR void* operator new(std::size_t sz) {
  if (should_fail_alloc()) throw std::bad_alloc();
  if (void* p = std::malloc(sz ? sz : 1u)) return p;
  throw std::bad_alloc();
}
FIG_TEST_ALLOC_ATTR void* operator new[](std::size_t sz) { return ::operator new(sz); }
FIG_TEST_ALLOC_ATTR void* operator new(std::size_t sz, std::align_val_t al) {
  if (should_fail_alloc()) throw std::bad_alloc();
  std::size_t a = static_cast<std::size_t>(al);
  if (a < sizeof(void*)) a = sizeof(void*);
  void* p = nullptr;
  if (::posix_memalign(&p, a, sz ? sz : 1u) == 0) return p;
  throw std::bad_alloc();
}
FIG_TEST_ALLOC_ATTR void* operator new[](std::size_t sz, std::align_val_t al) {
  return ::operator new(sz, al);
}
FIG_TEST_ALLOC_ATTR void operator delete(void* p) noexcept { std::free(p); }
FIG_TEST_ALLOC_ATTR void operator delete(void* p, std::size_t) noexcept { std::free(p); }
FIG_TEST_ALLOC_ATTR void operator delete[](void* p) noexcept { std::free(p); }
FIG_TEST_ALLOC_ATTR void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
FIG_TEST_ALLOC_ATTR void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
FIG_TEST_ALLOC_ATTR void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
FIG_TEST_ALLOC_ATTR void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
FIG_TEST_ALLOC_ATTR void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
#undef FIG_TEST_ALLOC_ATTR

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "FAIL at %s:%d: %s (fig='%s' grt='%s')\n", __FILE__, __LINE__,   \
                   #cond, fig_last_error() ? fig_last_error() : "",                         \
                   grt_last_error() ? grt_last_error() : "");                               \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  auto* get_ctrl = reinterpret_cast<grt_mock_scal_ctrl_t* (*)(void)>(
      ::dlsym(RTLD_DEFAULT, "grt_mock_scal_control"));
  auto* reset_fn = reinterpret_cast<void (*)(void)>(
      ::dlsym(RTLD_DEFAULT, "grt_mock_scal_reset"));
  CHECK(get_ctrl != nullptr && reset_fn != nullptr);
  grt_mock_scal_ctrl_t* ctrl = get_ctrl();
  CHECK(ctrl->active == 1u);

  constexpr uint32_t kFakeMod = 99u;

  // 1. fig_edma_copy_2d pre- and post-submit bad_alloc sweep.
  for (int phase = 0; phase < 2; ++phase) {
    for (int n = 0; n <= 16; ++n) {
      reset_fn();
      grt_context_t* grt = nullptr;
      CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &grt) == GRT_OK);
      fig_context_t* fctx = nullptr;
      CHECK(fig_context_from_grt(grt, &fctx) == FIG_OK);
      grt_buffer_t *a = nullptr, *b = nullptr;
      CHECK(grt_buffer_alloc(grt, 4096u, &a) == GRT_OK);
      CHECK(grt_buffer_alloc(grt, 4096u, &b) == GRT_OK);
      const fig_addr_t sa{grt_buffer_addr(a), 0ull, 0u, 0ll};
      const fig_addr_t da{grt_buffer_addr(b), 0ull, 0u, 0ll};

      ctrl->hold_completions = 1;
      const uint32_t sub0 = ctrl->compute_submit_calls;
      const uint64_t seq0 = grt_context_last_submit_seq(grt);
      int32_t rc = FIG_OK;
      int injected = 0;
      {
        AllocFaultScope af(n, phase == 1 ? &ctrl->compute_submit_calls : nullptr, sub0 + 1u);
        rc = fig_edma_copy_2d(fctx, da, sa, 256u, 4u, 256u, 256u);
        injected = g_alloc_injected;
      }
      const uint32_t sub_d = ctrl->compute_submit_calls - sub0;
      const uint32_t f0 = ctrl->free_buf_calls;
      grt_buffer_free(a);
      grt_buffer_free(b);
      if (phase == 1) {
        CHECK(rc == FIG_OK);
        CHECK(injected == 0);
        CHECK(sub_d == 1u);
        CHECK(grt_context_last_submit_seq(grt) == seq0 + 1ull);
        CHECK(ctrl->free_buf_calls - f0 == 0u);
        ctrl->hold_completions = 0;
        CHECK(grt_context_sync(grt) == GRT_OK);
        CHECK(ctrl->free_buf_calls - f0 == 2u);
      } else if (sub_d == 0u) {
        CHECK(rc != FIG_OK);
        CHECK(ctrl->free_buf_calls - f0 == 2u);
        ctrl->hold_completions = 0;
        CHECK(grt_context_sync(grt) == GRT_OK);
      } else {
        CHECK(ctrl->free_buf_calls - f0 == 0u);
        ctrl->hold_completions = 0;
        CHECK(grt_context_sync(grt) == GRT_OK);
        CHECK(ctrl->free_buf_calls - f0 == 2u);
      }
      fig_context_destroy(fctx);
      CHECK(ctrl->close_ok_calls == 0u);
      uint32_t cs = 0u;
      CHECK(grt_context_close_v2(grt, &cs) == GRT_OK);
      CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }
  }
  std::printf("  PASS [1]: fig_edma_copy_2d bad_alloc sweep (pre & post-submit)\n");

  // 2. fig_gemm post-submit bad_alloc sweep (0 post-submit allocations, retained until sync).
  for (int n = 0; n <= 10; ++n) {
    reset_fn();
    grt_context_t* grt = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &grt) == GRT_OK);
    fig_context_t* fctx = nullptr;
    CHECK(fig_context_from_grt(grt, &fctx) == FIG_OK);
    grt_buffer_t *a = nullptr, *b = nullptr, *c = nullptr;
    const size_t nb = 16u * 16u * 2u;
    CHECK(grt_buffer_alloc(grt, nb, &a) == GRT_OK);
    CHECK(grt_buffer_alloc(grt, nb, &b) == GRT_OK);
    CHECK(grt_buffer_alloc(grt, nb, &c) == GRT_OK);
    fig_gemm_params_t gp{};
    gp.a = {grt_buffer_addr(a), 0ull, 0u, 0ll};
    gp.b = {grt_buffer_addr(b), 0ull, 0u, 0ll};
    gp.c = {grt_buffer_addr(c), 0ull, 0u, 0ll};
    gp.m = 16u;
    gp.n = 16u;
    gp.k = 16u;
    gp.dtype_in = FIG_DTYPE_BF16;
    gp.dtype_out = FIG_DTYPE_BF16;
    gp.batch = 1u;
    gp.stride_a = -1;
    gp.stride_b = -1;
    gp.stride_c = -1;

    ctrl->hold_completions = 1;
    const uint32_t sub0 = ctrl->compute_submit_calls;
    int32_t rc = FIG_OK;
    int injected = 0;
    {
      AllocFaultScope af(n, &ctrl->compute_submit_calls, sub0 + 1u);
      rc = fig_gemm(fctx, &gp);
      injected = g_alloc_injected;
    }
    CHECK(rc == FIG_OK);
    CHECK(injected == 0);
    const uint32_t f0 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    grt_buffer_free(c);
    CHECK(ctrl->free_buf_calls - f0 == 0u);
    ctrl->hold_completions = 0;
    CHECK(grt_context_sync(grt) == GRT_OK);
    CHECK(ctrl->free_buf_calls - f0 == 3u);
    fig_context_destroy(fctx);
    CHECK(grt_context_close_v2(grt, nullptr) == GRT_OK);
  }
  std::printf("  PASS [2]: fig_gemm post-submit bad_alloc sweep\n");

  // 3. Submit fault in fig_edma_copy_2d + multi-holder fig_context_destroy.
  {
    reset_fn();
    grt_context_t* grt = nullptr;
    CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &grt) == GRT_OK);
    fig_context_t* fctx = nullptr;
    CHECK(fig_context_from_grt(grt, &fctx) == FIG_OK);
    grt_buffer_t *a = nullptr, *b = nullptr;
    CHECK(grt_buffer_alloc(grt, 4096u, &a) == GRT_OK);
    CHECK(grt_buffer_alloc(grt, 4096u, &b) == GRT_OK);
    const fig_addr_t sa{grt_buffer_addr(a), 0ull, 0u, 0ll};
    const fig_addr_t da{grt_buffer_addr(b), 0ull, 0u, 0ll};
    ctrl->hold_completions = 1;
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "compute");
    ctrl->fail_submit_after = 0;
    CHECK(fig_edma_copy_2d(fctx, da, sa, 256u, 4u, 256u, 256u) != FIG_OK);
    const uint32_t f0 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    CHECK(ctrl->free_buf_calls - f0 == 0u);
    fig_context_destroy(fctx);
    CHECK(ctrl->close_ok_calls == 0u);
    uint32_t cs = 0u;
    CHECK(grt_context_close_v2(grt, &cs) == GRT_ERR_RUNTIME);
    CHECK(cs == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT);
    CHECK(ctrl->close_ok_calls == 1u);
  }
  std::printf("  PASS [3]: fig_edma_copy_2d submit fault + multi-holder close_v2\n");

  std::printf("=== TEST 00 PREPARED OP FAULT (FLASHINFER-GAUDI) PASSED ===\n");
  return 0;
}
