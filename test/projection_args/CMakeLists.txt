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

cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(LegionTest_projection_args)

if(NOT Legion_SOURCE_DIR)
  find_package(Legion REQUIRED)
endif()

add_executable(projection_args projection_args.cc)
target_link_libraries(projection_args Legion::Legion)
if(Legion_ENABLE_TESTING)
  add_test(NAME projection_args COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:projection_args> ${Legion_TEST_ARGS} -ll:report_sparsity_leaks)
  add_test(NAME projection_args_replicated COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:projection_args> ${Legion_TEST_ARGS} -ll:cpu 4 -replicate -ll:report_sparsity_leaks)
  add_test(NAME projection_args_replicated_empty_shards COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:projection_args> ${Legion_TEST_ARGS} -ll:cpu 8 -replicate -ll:report_sparsity_leaks)
  if(Legion_SPY)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME projection_args_spy COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verify.py ${Legion_TEST_LAUNCHER} $<TARGET_FILE:projection_args> ${Legion_TEST_ARGS})
    add_test(NAME projection_args_spy_replicated COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verify.py ${Legion_TEST_LAUNCHER} $<TARGET_FILE:projection_args> ${Legion_TEST_ARGS} -ll:cpu 4 -replicate)
    add_test(NAME projection_args_spy_replicated_empty_shards COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verify.py ${Legion_TEST_LAUNCHER} $<TARGET_FILE:projection_args> ${Legion_TEST_ARGS} -ll:cpu 8 -replicate)
    add_test(NAME spy_projection_args_unit COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/test_spy.py)
  endif()
endif()
