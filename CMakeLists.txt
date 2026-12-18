# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(FlashInferGaudi VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FLASHINFER_GAUDI_BUILD_DEVICE
       "Link against libgaudirt_ops.so + libgaudirt.so for Gaudi2 execution" ON)

set(GAUDIRT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../GaudiRT" CACHE PATH
    "Path to GaudiRT v2.0 source tree (public headers only)")
set(GAUDIRT_BUILD_DIR "${GAUDIRT_SOURCE_DIR}/build" CACHE PATH
    "Path to built GaudiRT v2.0 directory containing libgaudirt.so & libgaudirt_ops.so")

enable_testing()

# Guard 1: Pure C11 ABI header must never leak C++, Python, Torch, or vendor headers,
# and must parse cleanly under a strict C11 compiler.
add_test(
  NAME test_00_clean_capi_header
  COMMAND sh -c "! grep -rnE 'scal\\.h|hlthunk|gaudi2_|synapse|hccl|torch|Python\\.h|pybind11|namespace ' ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flashinfer_gaudi_capi.h && cc -std=c11 -Wall -Wextra -Werror -x c -fsyntax-only ${CMAKE_CURRENT_SOURCE_DIR}/csrc/flashinfer_gaudi_capi.h"
)

if(FLASHINFER_GAUDI_BUILD_DEVICE)
  find_library(GAUDIRT_CORE_LIB
    NAMES gaudirt
    PATHS "${GAUDIRT_BUILD_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
  )
  find_library(GAUDIRT_OPS_LIB
    NAMES gaudirt_ops
    PATHS "${GAUDIRT_BUILD_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
  )
  find_library(GAUDIRT_C_LIB
    NAMES gaudirt_c
    PATHS "${GAUDIRT_BUILD_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
  )

  add_library(flashinfer_gaudi SHARED
    csrc/flashinfer_gaudi_plan.cpp
    csrc/flashinfer_gaudi_context.cpp
    csrc/flashinfer_gaudi_paged.cpp
    csrc/flashinfer_gaudi_graph.cpp
    csrc/flashinfer_gaudi_ops.cpp
  )
  target_compile_definitions(flashinfer_gaudi PRIVATE FLASHINFER_GAUDI_WITH_DEVICE=1)
  target_include_directories(flashinfer_gaudi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${GAUDIRT_SOURCE_DIR}/include"
  )
  target_link_libraries(flashinfer_gaudi PRIVATE
    "${GAUDIRT_C_LIB}"
    "${GAUDIRT_OPS_LIB}"
    "${GAUDIRT_CORE_LIB}"
  )
  set_target_properties(flashinfer_gaudi PROPERTIES
    BUILD_RPATH "${GAUDIRT_BUILD_DIR}"
    INSTALL_RPATH "${GAUDIRT_BUILD_DIR}"
  )

  # Guard 2: Strict L3 boundary check — zero Synapse/HCL/Torch/Python/SCAL/hl-thunk direct NEEDED.
  add_test(
    NAME test_00_ldd_layer_boundary
    COMMAND sh "${GAUDIRT_SOURCE_DIR}/tests/check_elf_deps.sh"
      $<TARGET_FILE:flashinfer_gaudi>
      --forbid-ldd "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython"
      --forbid-needed "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython|libscal|libhl-thunk"
      --require-needed "libgaudirt_c\\.so"
      --require-needed "libgaudirt_ops\\.so"
      --require-needed "libgaudirt\\.so"
  )

  if(EXISTS "${GAUDIRT_BUILD_DIR}/libgaudirt_test_mock_scal.so"
     AND EXISTS "${GAUDIRT_SOURCE_DIR}/tests/test_mock_scal.h")
    add_executable(test_00_fig_prepared_op_fault tests/test_00_fig_prepared_op_fault.cpp)
    target_include_directories(test_00_fig_prepared_op_fault PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
      "${GAUDIRT_SOURCE_DIR}/include"
      "${GAUDIRT_SOURCE_DIR}/tests"
    )
    target_link_libraries(test_00_fig_prepared_op_fault PRIVATE
      flashinfer_gaudi
      "${GAUDIRT_C_LIB}"
      dl
      pthread
    )
    set_target_properties(test_00_fig_prepared_op_fault PROPERTIES
      BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${GAUDIRT_BUILD_DIR}"
    )
    target_compile_options(test_00_fig_prepared_op_fault PRIVATE -Wall -Wextra -Werror)
    add_test(NAME test_00_fig_prepared_op_fault COMMAND test_00_fig_prepared_op_fault)
    set_tests_properties(test_00_fig_prepared_op_fault PROPERTIES
      ENVIRONMENT "LD_PRELOAD=${GAUDIRT_BUILD_DIR}/libgaudirt_test_mock_scal.so"
    )
  endif()
else()
  # Pure-host build: zero Gaudi SDK / SCAL / hl-thunk required; tests the exact C++ planning code.
  add_library(flashinfer_gaudi SHARED
    csrc/flashinfer_gaudi_plan.cpp
    "${GAUDIRT_SOURCE_DIR}/src/mme_desc.cpp"
    "${GAUDIRT_SOURCE_DIR}/src/ops/attention_plan.cpp"
    "${GAUDIRT_SOURCE_DIR}/src/ops/linear_attn_plan.cpp"
    "${GAUDIRT_SOURCE_DIR}/src/ops/moe_plan.cpp"
  )
  target_include_directories(flashinfer_gaudi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${GAUDIRT_SOURCE_DIR}/include"
    "${GAUDIRT_SOURCE_DIR}/src"
  )
endif()

add_test(
  NAME test_00_no_post_submit_track_op
  COMMAND sh -c "! grep -rnE '\\b(grt_context_track_op|track_op|track_fig_operands|record_submission|grt_context_destroy|grt_context_close|grt_host_unregister|grt_host_unregister_v2|grt_op_verify_tree_sample)\\s*\\(' ${CMAKE_CURRENT_SOURCE_DIR}/csrc/"
)

target_compile_options(flashinfer_gaudi PRIVATE -Wall -Wextra)
