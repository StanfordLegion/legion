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
project(LegionTest_inline_semantics)

# Only search if were building stand-alone and not as part of Legion
if(NOT Legion_SOURCE_DIR)
  find_package(Legion REQUIRED)
endif()

add_executable(inline_semantics inline_semantics.cc)
target_link_libraries(inline_semantics Legion::Legion)
if(Legion_ENABLE_TESTING)
  add_test(NAME inline_semantics_predicates COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:inline_semantics> ${Legion_TEST_ARGS} -mode predicates -ll:cpu 2)
  add_test(NAME inline_semantics_fence COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:inline_semantics> ${Legion_TEST_ARGS} -mode fence -ll:cpu 2)
  add_test(NAME inline_semantics_fence_no_auto COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:inline_semantics> ${Legion_TEST_ARGS} -mode fence -ll:cpu 2 -lg:no_auto_tracing)
  add_test(NAME inline_semantics_fence_traced COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:inline_semantics> ${Legion_TEST_ARGS} -mode fence_traced -ll:cpu 2)
endif()
