# Copyright 2026 Stanford University
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(LegionTest_indirect_copy)

if(NOT Legion_SOURCE_DIR)
  find_package(Legion REQUIRED)
endif()

add_executable(indirect_copy indirect_copy.cc)
target_link_libraries(indirect_copy Legion::Legion)
target_compile_options(indirect_copy PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CXX_BUILD_WARNING_FLAGS}>)
if(Legion_ENABLE_TESTING)
  add_test(NAME indirect_copy_precondition COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:indirect_copy> ${Legion_TEST_ARGS} -ll:cpu 4 -lg:no_auto_tracing)
  add_test(NAME indirect_copy_postcondition COMMAND ${Legion_TEST_LAUNCHER} $<TARGET_FILE:indirect_copy> ${Legion_TEST_ARGS} -ll:cpu 4 -lg:no_auto_tracing -postcondition)
  set_tests_properties(indirect_copy_precondition indirect_copy_postcondition PROPERTIES PROCESSORS 4 TIMEOUT 60)
endif()
