#------------------------------------------------------------------------------#
# Copyright 2026 Stanford University, NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#------------------------------------------------------------------------------#

cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(LegionTest_autotrace_waits)

# Only search if were building stand-alone and not as part of Legion
if(NOT Legion_SOURCE_DIR)
  find_package(Legion REQUIRED)
endif()

add_executable(autotrace_waits autotrace_waits.cc)
target_link_libraries(autotrace_waits Legion::Legion)
if(Legion_ENABLE_TESTING)
  add_test(NAME autotrace_waits_wait_all COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode wait_all)
  add_test(NAME autotrace_waits_metadata_trace COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode metadata_trace)
  add_test(NAME autotrace_waits_inline_points COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode inline_points -lg:enable_pointwise_analysis)
  add_test(NAME autotrace_waits_inline_reduction COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode inline_reduction -lg:enable_pointwise_analysis)
  add_test(NAME autotrace_waits_inline_reduction_no_auto COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode inline_reduction -lg:enable_pointwise_analysis -lg:no_auto_tracing)
  add_test(NAME autotrace_waits_shard_metadata COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode shard_metadata -ll:cpu 2)
  # The diagnostic harness runs its own CPU-only children without a network.
  add_test(NAME autotrace_waits_blocking_checks COMMAND $<TARGET_FILE:autotrace_waits> -mode blocking_checks)
  set_tests_properties(autotrace_waits_blocking_checks PROPERTIES TIMEOUT 60)
  add_test(NAME autotrace_waits_yield_loop COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode yield_loop)
  add_test(NAME autotrace_waits_yield_loop_safe COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode yield_loop -lg:safe_ctrlrepl 1)
  add_test(NAME autotrace_waits_barrier_wait COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode barrier_wait)
  add_test(NAME autotrace_waits_barrier_wait_safe COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:autotrace_waits> ${Legion_TEST_ARGS} -mode barrier_wait -lg:safe_ctrlrepl 1)
endif()
