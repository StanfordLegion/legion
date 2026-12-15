# Copyright 2026 Stanford University, NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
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

#region Global Test Properties
set(TEST_RESOURCE_LOCK)
set(TEST_DEFAULT_ARGS)
set(TEST_ARGS
    ""
    CACHE STRING "Default arguments for tests"
)

if(NOT TEST_PROCESSORS)
  if(MPIEXEC_EXECUTABLE)
    set(TEST_PROCESSORS 2)
  else()
    set(TEST_PROCESSORS 1)
  endif()
endif()

# The MPI launcher goes in front of the integration tests' commands rather than into
#  the TEST_LAUNCHER test property: that property only exists from CMake 3.29, and even
#  there it is only applied when the command names an executable target - the
#  integration tests use $<TARGET_FILE:...>, so with the property every one of them ran
#  on a single rank.
set(TEST_COMMAND_PREFIX ${CMAKE_TEST_LAUNCHER})
if(MPIEXEC_EXECUTABLE)
  list(APPEND TEST_COMMAND_PREFIX "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG}
       ${TEST_PROCESSORS} ${MPIEXEC_PREFLAGS}
  )
  list(APPEND TEST_RESOURCE_LOCK network)
endif()

if(REALM_USE_CUDA OR REALM_USE_HIP)
  list(APPEND TEST_RESOURCE_LOCK gpu)
  list(APPEND TEST_DEFAULT_ARGS -ll:gpu 1)
  set(TEST_USE_GPU TRUE)
  set(TEST_GPU_LIBS $<TARGET_NAME_IF_EXISTS:CUDA::cudart> $<TARGET_NAME_IF_EXISTS:hip::host>)
endif()

if(REALM_USE_KOKKOS AND REALM_USE_OPENMP)
  list(APPEND TEST_DEFAULT_ARGS -ll:ocpu 1 -ll:onuma 0)
endif()

if(NOT TEST_ARGS)
  set(TEST_ARGS ${TEST_DEFAULT_ARGS})
endif()

if(REALM_USE_PYTHON)
  list(APPEND TEST_ENV "REALM_PYTHON_LIB=$<TARGET_FILE:Python3::Python>")
endif()

if(REALM_USE_UCX)
  list(APPEND TEST_LIB_PATH "$<TARGET_FILE_DIR:realm_ucp_bootstrap_mpi>")
endif()
cmake_path(CONVERT "${TEST_LIB_PATH}" TO_NATIVE_PATH_LIST TEST_LIB_PATH NORMALIZE)

# tells rank_count_check how many ranks the launcher below is supposed to start, so
#  that a launcher that silently stops applying fails the suite instead of turning
#  every multi-rank test into a single-rank one
list(APPEND TEST_ENV "REALM_TEST_EXPECTED_RANKS=${TEST_PROCESSORS}")

#endregion

# TODO(cperry): Move these tests to this directory
set(REALM_TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
cmake_path(ABSOLUTE_PATH REALM_TEST_DIR BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)

#region Unit Tests

cpmfindpackage(
  NAME
  googletest
  GIT_REPOSITORY
  https://github.com/google/googletest.git
  GIT_TAG
  v1.15.2
  EXCLUDE_FROM_ALL
  YES
  SYSTEM
  YES
  OPTIONS
  "INSTALL_GTEST OFF"
  "BUILD_SHARED_LIBS OFF"
)
if(googletest_ADDED)
  set_property(GLOBAL APPEND PROPERTY PACKAGES_FOUND googletest)
  get_property(_NOT_FOUND GLOBAL PROPERTY PACKAGES_NOT_FOUND)
  list(REMOVE_ITEM _NOT_FOUND googletest)
  set_property(GLOBAL PROPERTY PACKAGES_NOT_FOUND "${_NOT_FOUND}")
endif()

list(
  APPEND
  REALM_UNIT_TESTS
  striped_rwlock_test.cc
  actmsg_fragmentation_test.cc
  actmsg_chunked_send_test.cc
  bgwork_test.cc
  fragmented_message_test.cc
  incoming_message_manager_test.cc
  memcpy_channel_test.cc
  comp_queue_test.cc
  event_test.cc
  path_cache_test.cc
  transfer_utils_test.cc
  ib_redistribute_test.cc
  address_list_test.cc
  cmdline_parser_test.cc
  sequence_assembler_test.cc
  dynamic_table_test.cc
  range_allocator_test.cc
  pri_queue_test.cc
  intrusive_list_test.cc
  repl_heap_test.cc
  nodeset_test.cc
  transfer_iterator_test.cc
  idindexed_fields_iterator_test.cc
  lowlevel_dma_test.cc
  circ_queue_test.cc
  gather_scatter_test.cc
  sparsity_map_test.cc
  addrsplit_channel_test.cc
  topology_test.cc
  hash.cc
  hpp_span_test.cc
  hpp_runtime_test.cc
  hpp_event_test.cc
  key_value_store_test.cc
  deferred_alloc_test.cc
  logging_test.cc
  timers_test.cc
)
if(REALM_USE_OPENMP AND NOT REALM_OPENMP_SYSTEM_RUNTIME)
  list(APPEND REALM_UNIT_TESTS openmp_threadpool_test.cc)
endif()
list(TRANSFORM REALM_UNIT_TESTS PREPEND "${REALM_TEST_DIR}/unit_tests/")
add_executable(realm_unit_tests ${REALM_UNIT_TESTS})
# Needed for designated initializers
# TODO(apriakhin): to be removed
target_compile_features(realm_unit_tests PUBLIC cxx_std_20)
target_link_libraries(
  realm_unit_tests PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS}
)

# TODO(wei): To be merged into realm_unit_tests once runtime singleton is
# removed from all unit tests
list(
  APPEND
  REALM_C_UNIT_TESTS
  c_processor_query.cc
  c_memory_query.cc
  c_processor_attr.cc
  c_memory_attr.cc
  c_processor_task.cc
  c_event.cc
  c_barrier.cc
  c_inst.cc
  c_external_inst.cc
  c_inst_copy.cc
  c_runtime_version.cc
  c_runtime_attr.cc
  c_affinity.cc
  best_affinity_test.cc
  machine_query_cache_test.cc
)
list(TRANSFORM REALM_C_UNIT_TESTS PREPEND "${REALM_TEST_DIR}/unit_tests/")
add_executable(realm_c_unit_tests ${REALM_C_UNIT_TESTS})
# Needed for designated initializers
# TODO(apriakhin): to be removed
target_compile_features(realm_c_unit_tests PUBLIC cxx_std_20)
target_link_libraries(
  realm_c_unit_tests PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS}
)

# Verifies that constructing a GenEventImpl performs no heap allocations.  It replaces
# the global operator new/delete to count allocations, so it lives in its own
# executable and is skipped under sanitizers (which install their own allocator hooks).
if(NOT REALM_SANITIZER OR REALM_SANITIZER STREQUAL "NONE")
  add_executable(realm_event_alloc_test "${REALM_TEST_DIR}/unit_tests/event_alloc_test.cc")
  target_link_libraries(
    realm_event_alloc_test PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES}
                                   ${REALM_EXTRA_OBJS}
  )
endif()

include(GoogleTest)
if(REALM_USE_PYTHON)
  add_executable(realm_python_interpreter_test unit_tests/python_interpreter_test.cc)
  target_link_libraries(
    realm_python_interpreter_test PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES}
                                          ${REALM_EXTRA_OBJS}
  )
  add_test(NAME python_interpreter_shutdown COMMAND realm_python_interpreter_test)
  set_tests_properties(
    python_interpreter_shutdown PROPERTIES LABELS "unit" ENVIRONMENT
                                           "REALM_PYTHON_LIB=$<TARGET_FILE:Python3::Python>"
  )
endif()

if((NOT REALM_SANITIZER OR REALM_SANITIZER STREQUAL "NONE")
   AND NOT WIN32
   AND NOT CMAKE_CROSSCOMPILING
)
  gtest_discover_tests(realm_unit_tests NO_PRETTY_TYPES NO_PRETTY_VALUES PROPERTIES LABELS "unit")
  gtest_discover_tests(
    realm_event_alloc_test NO_PRETTY_TYPES NO_PRETTY_VALUES PROPERTIES LABELS "unit"
  )
  # Discover c_unit_tests but exclude BestAffinityTest (runtime init not safe for per-test isolation)
  gtest_discover_tests(
    realm_c_unit_tests NO_PRETTY_TYPES NO_PRETTY_VALUES TEST_FILTER "-BestAffinityTest.*"
    PROPERTIES LABELS "unit"
  )
  # Add BestAffinityTest as a single batch test
  add_test(NAME BestAffinityTest COMMAND $<TARGET_FILE:realm_c_unit_tests>
                                         "--gtest_filter=BestAffinityTest.*"
  )
  set_tests_properties(BestAffinityTest PROPERTIES LABELS "unit")
else()
  add_test(NAME realm_unit_tests COMMAND $<TARGET_FILE:realm_unit_tests>)
  add_test(NAME realm_c_unit_tests COMMAND $<TARGET_FILE:realm_c_unit_tests>)
  set_tests_properties(realm_unit_tests realm_c_unit_tests PROPERTIES LABELS "unit")
  if(TARGET realm_event_alloc_test)
    add_test(NAME realm_event_alloc_test COMMAND $<TARGET_FILE:realm_event_alloc_test>)
    set_tests_properties(realm_event_alloc_test PROPERTIES LABELS "unit")
  endif()
endif()

if(REALM_SANITIZER STREQUAL "ASAN")
  # Disable leak checking on realm_unit_tests
  # TODO(apriakhin): fix this
  set_tests_properties(realm_unit_tests PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0")
endif()

if(REALM_ENABLE_COVERAGE)
  if(OPENCPPCOV_PATH)
    cmake_path(CONVERT ${PROJECT_SOURCE_DIR} TO_NATIVE_PATH_LIST NATIVE_SRC_DIR)
    cmake_path(CONVERT ${PROJECT_BINARY_DIR} TO_NATIVE_PATH_LIST NATIVE_BIN_DIR)
    add_custom_target(
      coverage
      COMMAND
        "${OPENCPPCOV_PATH}" "--export_type=cobertura:${NATIVE_BIN_DIR}\\coverage.xml"
        --cover_children --sources "${NATIVE_SRC_DIR}" --modules "${NATIVE_BIN_DIR}"
        --excluded_sources "${NATIVE_BIN_DIR}\\_deps" -- "${CMAKE_CTEST_COMMAND}" -T Test -T
        Coverage -L unit
      BYPRODUCTS coverage.xml
      WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
      DEPENDS realm_unit_tests realm_c_unit_tests VERBATIUM
      COMMENT "Running opencppcoverage to produce Cobertura coverage report"
    )
    # Show info where to find the report
    add_custom_command(
      TARGET coverage
      POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E echo
              "Cobertura coverage report saved in ${PROJECT_BINARY_DIR}/coverage.xml"
    )
  else()
    set(CODE_COVERAGE_VERBOSE TRUE)
    set(GCOVR_ADDITIONAL_ARGS "-j")
    append_coverage_compiler_flags_to_target(realm_unit_tests)
    append_coverage_compiler_flags_to_target(realm_c_unit_tests)
    # TODO(cperry): fix base directory when sources are moved over
    setup_target_for_coverage_gcovr_xml(
      NAME
      coverage
      EXECUTABLE
      "${CMAKE_CTEST_COMMAND}"
      -T
      Test
      -T
      Coverage
      -L
      unit
      DEPENDENCIES
      realm_unit_tests
      realm_c_unit_tests
      BASE_DIRECTORY
      "${REALM_TEST_DIR}/../.."
      EXCLUDE
      "${PROJECT_BINARY_DIR}/*"
      "${REALM_TEST_DIR}/*"
    )
  endif()
endif()

#endregion

#region Integration Tests
set(_integ_list)
# tests that reuse an integration test executable with different arguments
set(_integ_extra_tests)

# Given target and list of sources, compiles the executable and adds it as a test, with the default benchmark arguments
# TODO(cperry): make a cmake script that will allow to override test arguments at runtime
macro(add_integration_test target)
  add_executable(${target} ${ARGN})
  if(REALM_USE_HIP)
    set(SRC_LIST ${ARGN})
    list(FILTER SRC_LIST INCLUDE REGEX "\.cu")
    list(TRANSFORM SRC_LIST REPLACE ".*:(.*\.cu)>" "\\1")
    set_source_files_properties(${SRC_LIST} PROPERTIES LANGUAGE HIP)
  endif()
  target_link_libraries(${target} Realm::Realm)
  add_test(NAME ${target} COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:${target}>
                                  ${MPIEXEC_POSTFLAGS} ${${target}_ARGS}
  )
  set_property(
    TEST ${target} PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}
                            ${${target}_RESOURCE_LOCK}>
  )
  if(REALM_USE_UCX)
    add_dependencies(${target} realm_ucp_bootstrap_mpi)
  endif()
  list(APPEND _integ_list ${target})
endmacro()

add_integration_test(version_check "${REALM_TEST_DIR}/version_check.cc")
add_integration_test(rank_count_check "${REALM_TEST_DIR}/rank_count_check.cc")
# startup with an MPI whose barrier can return before its last message is delivered
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND REALM_USE_SHM
   AND REALM_USE_MPI
   AND MPIEXEC_EXECUTABLE
   AND TEST_PROCESSORS GREATER 1
)
  set(mpi_startup_progress_ARGS -ll:networks mpi)
  add_integration_test(mpi_startup_progress "${REALM_TEST_DIR}/mpi_startup_progress.cc")
  target_link_libraries(mpi_startup_progress MPI::MPI_CXX)
  # Make the MPI wrappers visible when Realm is linked as a shared library.
  set_target_properties(mpi_startup_progress PROPERTIES ENABLE_EXPORTS TRUE)
  add_test(NAME mpi_startup_asymmetric_csize
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:mpi_startup_progress> ${MPIEXEC_POSTFLAGS}
                   ${mpi_startup_progress_ARGS} -test:asymmetric-csize
  )
  set_tests_properties(
    mpi_startup_progress mpi_startup_asymmetric_csize PROPERTIES RESOURCE_LOCK
                                                                 "${TEST_RESOURCE_LOCK}" TIMEOUT 60
  )
  list(APPEND _integ_extra_tests mpi_startup_asymmetric_csize)
endif()
if(REALM_USE_CUDA AND TEST_PROCESSORS GREATER 1)
  add_integration_test(cuda_ipc_startup "${REALM_TEST_DIR}/gpu_ipc_startup.cc")
  add_test(NAME cuda_ipc_startup_gpu_on_peer
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:cuda_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   -test:gpu-rank 1
  )
  add_test(NAME cuda_ipc_startup_ipc_disabled
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:cuda_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   -test:gpu-rank -1 -test:ipc-disabled-rank 1
  )
  set_tests_properties(
    cuda_ipc_startup cuda_ipc_startup_gpu_on_peer cuda_ipc_startup_ipc_disabled
    PROPERTIES RESOURCE_LOCK "${TEST_RESOURCE_LOCK}" TIMEOUT 60
  )
  list(APPEND _integ_extra_tests cuda_ipc_startup_gpu_on_peer cuda_ipc_startup_ipc_disabled)
endif()
if(REALM_USE_HIP
   AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND TEST_PROCESSORS GREATER 1
)
  set(hip_ipc_startup_ARGS -test:backend hip)
  add_integration_test(hip_ipc_startup "${REALM_TEST_DIR}/gpu_ipc_startup.cc")
  add_test(NAME hip_ipc_startup_gpu_on_peer
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:hip_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   ${hip_ipc_startup_ARGS} -test:gpu-rank 1
  )
  add_test(NAME hip_ipc_shutdown
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:hip_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   ${hip_ipc_startup_ARGS} -test:gpu-rank -1 -test:ipc-disabled-rank 1
  )
  set_tests_properties(
    hip_ipc_startup hip_ipc_startup_gpu_on_peer hip_ipc_shutdown
    PROPERTIES RESOURCE_LOCK "${TEST_RESOURCE_LOCK}" TIMEOUT 60
  )
  list(APPEND _integ_extra_tests hip_ipc_startup_gpu_on_peer hip_ipc_shutdown)
endif()
add_integration_test(serializing "${REALM_TEST_DIR}/serializing.cc")
set(ctxswitch_ARGS -ll:io 1 -t 30 -i 10000)
add_integration_test(ctxswitch "${REALM_TEST_DIR}/ctxswitch.cc")
add_integration_test(barrier_reduce "${REALM_TEST_DIR}/barrier_reduce.cc")
add_integration_test(taskreg "${REALM_TEST_DIR}/taskreg.cc")
add_integration_test(idcheck "${REALM_TEST_DIR}/idcheck.cc")
add_integration_test(inst_reuse "${REALM_TEST_DIR}/inst_reuse.cc")
set(transpose_ARGS -unit_test 1) # Run short test
add_integration_test(transpose "${REALM_TEST_DIR}/transpose.cc")
set(proc_group_ARGS -ll:cpu 4)
add_integration_test(proc_group "${REALM_TEST_DIR}/proc_group.cc")
add_integration_test(deppart "${REALM_TEST_DIR}/deppart.cc")
# Use one partitioning worker so the local approximate image runs before a
# deferred sparse target is populated. A dense target builds the tester inline.
set(empty_preimage_ARGS
    -ll:bgwork
    1
    -ll:bgnuma
    0
    -ll:cpu_bgwork
    0
    -ll:util_bgwork
    0
    -dp:workers
    0
    -dp:inline_ok
    1
)
add_integration_test(empty_preimage "${REALM_TEST_DIR}/empty_preimage.cc")
set_tests_properties(empty_preimage PROPERTIES TIMEOUT 120)
set(scatter_ARGS -p1 2 -p2 2)
add_integration_test(scatter "${REALM_TEST_DIR}/scatter.cc")
set(proc_group_ARGS -ll:cpu 4)
add_integration_test(event_subscribe "${REALM_TEST_DIR}/event_subscribe.cc")
set(compqueue_ARGS -ll:cpu 4 -timeout 120)
add_integration_test(compqueue "${REALM_TEST_DIR}/compqueue.cc")
add_integration_test(test_nodeset "${REALM_TEST_DIR}/test_nodeset.cc")
add_integration_test(subgraphs "${REALM_TEST_DIR}/subgraphs.cc")
add_integration_test(large_tls "${REALM_TEST_DIR}/large_tls.cc")
add_integration_test(stack_guard "${REALM_TEST_DIR}/stack_guard.cc")
add_integration_test(memmodel "${REALM_TEST_DIR}/memmodel.cc")
add_integration_test(coverings "${REALM_TEST_DIR}/coverings.cc")
set(alltoall_ARGS -ll:csize 1024)
add_integration_test(alltoall "${REALM_TEST_DIR}/alltoall.cc")
add_integration_test(realm_reinit "${REALM_TEST_DIR}/realm_reinit.cc")
# Large and fragmented active message payloads between real ranks.  Uses the internals
#  (activemsg.h), so it links realm_obj the way the unit tests do rather than the public
#  Realm::Realm, but otherwise joins the integration tests (and their launcher).
add_executable(actmsg_chunking "${REALM_TEST_DIR}/actmsg_chunking.cc")
target_link_libraries(actmsg_chunking PRIVATE realm_obj ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS})
# global task registration needs the task's symbol in the dynamic symbol table
set_target_properties(actmsg_chunking PROPERTIES ENABLE_EXPORTS TRUE)
set(actmsg_chunking_ARGS -ll:cpu 3)
add_test(NAME actmsg_chunking COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:actmsg_chunking>
                                      ${MPIEXEC_POSTFLAGS} ${actmsg_chunking_ARGS}
)
set_property(TEST actmsg_chunking PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>)
set_tests_properties(actmsg_chunking PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
if(REALM_USE_UCX)
  add_dependencies(actmsg_chunking realm_ucp_bootstrap_mpi)
endif()
list(APPEND _integ_list actmsg_chunking)
if(REALM_USE_GASNETEX)
  # Exercise fragmentation even when the conduit normally supports large messages.
  add_test(NAME actmsg_chunking_small_medium
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:actmsg_chunking> ${MPIEXEC_POSTFLAGS}
                   ${actmsg_chunking_ARGS} -gex:maxmed 1024
  )
  set_tests_properties(
    actmsg_chunking_small_medium
    PROPERTIES RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>" SKIP_RETURN_CODE 77
               TIMEOUT 240
  )
  list(APPEND _integ_list actmsg_chunking_small_medium)
endif()
set(sparse_construct_ARGS -verbose)
add_integration_test(sparse_construct "${REALM_TEST_DIR}/sparse_construct.cc")
add_integration_test(extres_alias "${REALM_TEST_DIR}/extres_alias.cc")
add_integration_test(reservations "${REALM_TEST_DIR}/reservations.cc")
set(machine_queries_ARGS -ll:cpu 4 -ll:util 2)
add_integration_test(machine_queries "${REALM_TEST_DIR}/machine_queries.cc")
# the same checks with the shared query cache disabled, so the uncached query
# paths (walks of the machine model) are exercised too; the two must agree everywhere
add_test(NAME machine_queries_nocache
         COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:machine_queries> ${MPIEXEC_POSTFLAGS}
                 ${machine_queries_ARGS} -ll:machine_query_cache 0
)
set_property(
  TEST machine_queries_nocache PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}
                                        ${machine_queries_RESOURCE_LOCK}>
)
# a test without an executable of its own: gets the test properties below, but
# must not appear in the dependency list of the check target
list(APPEND _integ_extra_tests machine_queries_nocache)
set(machine_config_test_ARGS
    -test_args
    1
    -ll:cpu
    4
    -ll:util
    2
    -ll:io
    1
    -ll:csize
    16
    -ll:stacksize
    4
    -ll:pin_util
    1
    -ll:ext_sysmem
    0
    -ll:rsize
    2
    -ll:nsize
    2
    -ll:ncsize
    1
    -ll:ncpu
    1
    -numa:pin
)
if(TEST_USE_GPU)
  list(
    APPEND
    machine_config_test_ARGS
    -ll:gpu
    1
    -ll:fsize
    1024
    -ll:zsize
    8
    -ll:ib_fsize
    16
    -ll:ib_zsize
    32
    -ll:msize
    64
    -ll:streams
    2
    -ll:d2d_streams
    2
    -ll:p2p_streams
    2
    -ll:hd_streams
    3
  )
  if(REALM_USE_CUDA)
    list(
      APPEND
      machine_config_test_ARGS
      -cuda:dynfb
      1
      -cuda:dynfb_max
      128
      -cuda:host_copy_blocks_per_sm
      1
    )
  endif()
  if(REALM_USE_HIP)
    list(
      APPEND
      machine_config_test_ARGS
      -hip:dynfb
      1
      -hip:dynfb_max
      128
      -hip:host_copy_blocks
      8
    )
  endif()
endif()
if(REALM_USE_OPENMP)
  list(
    APPEND
    machine_config_test_ARGS
    -ll:ocpu
    1
    -ll:othr
    2
    -ll:onuma
    0
    -ll:ostack
    4
  )
endif()
if(REALM_USE_PYTHON)
  list(APPEND machine_config_test_ARGS -ll:py 1 -ll:pystack 4)
endif()
add_integration_test(machine_config_test "${REALM_TEST_DIR}/machine_config_test.cc")
# the same test again, but configured through the typed module config structs
#  rather than the command line (see test_args in machine_config_test.cc)
add_test(NAME machine_config_test_typed
         COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:machine_config_test>
                 ${MPIEXEC_POSTFLAGS} -test_args 2
)
set_property(
  TEST machine_config_test_typed
  PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}
           ${machine_config_test_RESOURCE_LOCK}>
)
list(APPEND _integ_extra_tests machine_config_test_typed)
add_integration_test(rsrv_acquire_poisoned "${REALM_TEST_DIR}/rsrv_acquire_poisoned.cc")
add_integration_test(refcount_image_test "${REALM_TEST_DIR}/refcount_image_test.cc")
set(inst_chain_redistrict_ARGS -i 2)
add_integration_test(inst_chain_redistrict "${REALM_TEST_DIR}/inst_chain_redistrict.cc")
add_integration_test(refcount_preimage_test "${REALM_TEST_DIR}/refcount_preimage_test.cc")
add_integration_test(
  test_profiling "${REALM_TEST_DIR}/test_profiling.cc"
  "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/test_profiling_gpu.cu>"
)
add_integration_test(
  memspeed "${REALM_TEST_DIR}/memspeed.cc"
  "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/memspeed_gpu.cu>"
)
target_link_libraries(memspeed ${TEST_GPU_LIBS})
set(simple_reduce_ARGS -all)
if(REALM_USE_HIP AND TEST_USE_GPU)
  # HIP variant: hipLaunchKernel accepts host-side void* pointers directly,
  # so the kernel registration works correctly even with shared libs.
  add_integration_test(
    simple_reduce "${REALM_TEST_DIR}/simple_reduce.cc" "${REALM_TEST_DIR}/simple_reduce_gpu.hip"
  )
  set_source_files_properties("${REALM_TEST_DIR}/simple_reduce_gpu.hip" PROPERTIES LANGUAGE HIP)
  # Test that reductions fall back to the basic stride loop when only the 4
  # basic kernels are registered (advanced/transpose slots remain null).
  set(hip_reduce_basic_ARGS -ll:gpu 1)
  set(hip_reduce_basic_RESOURCE_LOCK gpu)
  add_integration_test(
    hip_reduce_basic "${REALM_TEST_DIR}/hip_reduce_basic.cc"
    "${REALM_TEST_DIR}/hip_reduce_basic.hip"
  )
  set_source_files_properties("${REALM_TEST_DIR}/hip_reduce_basic.hip" PROPERTIES LANGUAGE HIP)
  set_target_properties(hip_reduce_basic PROPERTIES ENABLE_EXPORTS TRUE)
elseif(NOT BUILD_SHARED_LIBS OR NOT REALM_ENABLE_HIP)
  # simple_reduce registers a kernel with the runtime, but uses a different instance of the runtime
  # than in librealm.so, which causes an "invalid device function" error.  This has been solved in
  # the CUDA module but not for HIP + shared libs.
  add_integration_test(
    simple_reduce "${REALM_TEST_DIR}/simple_reduce.cc"
    "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/simple_reduce_gpu.cu>"
  )
endif()
add_integration_test(
  multiaffine "${REALM_TEST_DIR}/multiaffine.cc"
  "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/multiaffine_gpu.cu>"
)
target_link_libraries(multiaffine ${TEST_GPU_LIBS})
if(TEST_USE_GPU)
  if(REALM_USE_CUDA)
    set(cuda_memcpy_test_ARGS
        -ll:gpu
        1
        -sparse
        64
        -gap
        0
        -chunks
        32
        -test-sparse
        -rects
        8
        -verify
    )
    set(cuda_memcpy_test_RESOURCE_LOCK gpu)
    add_integration_test(cuda_memcpy_test "${REALM_TEST_DIR}/cuda_memcpy_test.cc")
    set(cuda_scatter_test_ARGS -ll:gpu 1)
    set(cuda_scatter_test_RESOURCE_LOCK gpu)
    add_integration_test(cuda_scatter_test "${REALM_TEST_DIR}/cuda_scatter_test.cc")
    set(test_cuhook_ARGS -ll:gpu 1)
    set(test_cuhook_RESOURCE_LOCK gpu)
    add_integration_test(
      test_cuhook "${REALM_TEST_DIR}/test_cuhook.cc" "${REALM_TEST_DIR}/test_cuhook_gpu.cu"
    )
    target_link_libraries(cuda_memcpy_test CUDA::cudart)
    target_link_libraries(cuda_scatter_test CUDA::cudart)
    target_link_libraries(test_cuhook CUDA::cudart)
    set(cuda_reduce_basic_ARGS -ll:gpu 1)
    set(cuda_reduce_basic_RESOURCE_LOCK gpu)
    add_integration_test(
      cuda_reduce_basic "${REALM_TEST_DIR}/cuda_reduce_basic.cc"
      "${REALM_TEST_DIR}/cuda_reduce_basic_gpu.cu"
    )
    target_link_libraries(cuda_reduce_basic CUDA::cudart)
    set(multifield_transfer_ARGS -ll:gpu 1)
    set(multifield_transfer_RESOURCE_LOCK gpu)
    add_integration_test(multifield_transfer "${REALM_TEST_DIR}/multifield_transfer.cc")
    target_link_libraries(multifield_transfer CUDA::cudart)
  endif()
  set(transpose_test_gpu_ARGS -ll:gpu 1)
  set(transpose_test_gpu_RESOURCE_LOCK gpu)
  add_integration_test(transpose_test_gpu "${REALM_TEST_DIR}/transpose_test_gpu.cc")
  target_link_libraries(transpose_test_gpu ${TEST_GPU_LIBS})
  # GPU transposes of padded arrays of structures, and of rows wider than a kernel tile
  set(gpu_transpose_padded_ARGS -ll:gpu 1)
  set(gpu_transpose_padded_RESOURCE_LOCK gpu)
  add_integration_test(gpu_transpose_padded "${REALM_TEST_DIR}/gpu_transpose_padded.cc")
  set_tests_properties(gpu_transpose_padded PROPERTIES SKIP_RETURN_CODE 77)
  set(task_stream_ARGS -ll:gpu 1)
  set(task_stream_RESOURCE_LOCK gpu)
  add_integration_test(
    task_stream "${REALM_TEST_DIR}/task_stream.cc" "${REALM_TEST_DIR}/task_stream_gpu.cu"
  )
  target_link_libraries(task_stream ${TEST_GPU_LIBS})
  # randomly shaped copies through the affine copy kernels: with the default grids, with
  #  host copies at a one-block grid, and with row pitches on both sides of 2^26 bytes
  set(gpu_copy_shapes_ARGS -ll:gpu 1 -ll:fsize 256 -ll:csize 256)
  set(gpu_copy_shapes_RESOURCE_LOCK gpu)
  add_integration_test(gpu_copy_shapes "${REALM_TEST_DIR}/gpu_copy_shapes.cc")
  if(REALM_USE_CUDA)
    set(gpu_copy_shapes_host_cap -cuda:host_copy_blocks_per_sm 1)
  else()
    set(gpu_copy_shapes_host_cap -hip:host_copy_blocks 1)
  endif()
  add_test(NAME gpu_copy_shapes_host_cap
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:gpu_copy_shapes> ${MPIEXEC_POSTFLAGS}
                   ${gpu_copy_shapes_ARGS} -seed 2 ${gpu_copy_shapes_host_cap}
  )
  add_test(NAME gpu_copy_shapes_large
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:gpu_copy_shapes> ${MPIEXEC_POSTFLAGS}
                   -ll:gpu 1 -ll:fsize 1024 -ll:csize 1024 -cases 0 -large 1
  )
  set_tests_properties(gpu_copy_shapes PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(
    gpu_copy_shapes_host_cap gpu_copy_shapes_large
    PROPERTIES RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK};gpu>" SKIP_RETURN_CODE 77
               TIMEOUT 600
  )
  list(APPEND _integ_extra_tests gpu_copy_shapes_host_cap gpu_copy_shapes_large)
  # two GPU processors may not share a device: naming one twice in -ll:gpu_ids must
  #  abort, which takes a wrapper to check (see expect_fatal.cmake)
  add_executable(gpu_ids_alias "${REALM_TEST_DIR}/gpu_ids_alias.cc")
  target_link_libraries(gpu_ids_alias Realm::Realm)
  if(REALM_USE_UCX)
    add_dependencies(gpu_ids_alias realm_ucp_bootstrap_mpi)
  endif()
  add_test(
    NAME gpu_ids_alias
    COMMAND
      ${CMAKE_COMMAND} "-DEXPECTED_OUTPUT=duplicate (cuda|hip) device id" -P
      "${REALM_TEST_DIR}/expect_fatal.cmake" -- ${TEST_COMMAND_PREFIX} $<TARGET_FILE:gpu_ids_alias>
      ${MPIEXEC_POSTFLAGS} -ll:gpu 2 -ll:gpu_ids 0,0
  )
  set_tests_properties(gpu_ids_alias PROPERTIES RESOURCE_LOCK "${TEST_RESOURCE_LOCK}")
  list(APPEND _integ_list gpu_ids_alias)
endif()

#### C API tests
add_integration_test(c_runtime "${REALM_TEST_DIR}/c/test_runtime.cc")
add_integration_test(c_processor_query "${REALM_TEST_DIR}/c/test_processor_query.cc")
add_integration_test(c_memory_query "${REALM_TEST_DIR}/c/test_memory_query.cc")
add_integration_test(c_event "${REALM_TEST_DIR}/c/test_event.cc")
add_integration_test(c_inst "${REALM_TEST_DIR}/c/test_c_inst.cc")
# TODO(weiwu): designated initializers require c++20, should be removed
target_compile_features(c_inst PUBLIC cxx_std_20)

add_integration_test(c_external_inst "${REALM_TEST_DIR}/c/test_c_external_inst.cc")
# TODO(weiwu): test crashes on windows
if(WIN32)
  set_property(TEST c_external_inst PROPERTY DISABLED TRUE)
endif()
# TODO(weiwu): designated initializers require c++20, should be removed
target_compile_features(c_external_inst PUBLIC cxx_std_20)
target_link_libraries(c_external_inst ${TEST_GPU_LIBS})

add_integration_test(c_event_poisoned "${REALM_TEST_DIR}/c/test_event_poisoned.cc")
set(c_barrier_ARGS -ll:cpu 2)
add_integration_test(c_barrier "${REALM_TEST_DIR}/c/test_barrier.cc")
set(c_barrier_c_ARGS -ll:cpu 2)
add_integration_test(c_barrier_c "${REALM_TEST_DIR}/c/test_barrier_c.c")

if(REALM_USE_CUDA OR REALM_USE_HIP)
  set(gpu_ipc_streams_ARGS -ll:p2p_streams 3)
  add_integration_test(gpu_ipc_streams "${REALM_TEST_DIR}/gpu_ipc_streams.cc")
  target_link_libraries(gpu_ipc_streams ${TEST_GPU_LIBS} $<TARGET_NAME_IF_EXISTS:CUDA::cuda_driver>)
  if(REALM_USE_CUDA)
    target_include_directories(gpu_ipc_streams PRIVATE ${CUDAToolkit_CUPTI_INCLUDE_DIR})
  endif()
  set_tests_properties(gpu_ipc_streams PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(REALM_USE_CUDA)
  target_link_libraries(
    machine_config_test ${TEST_GPU_LIBS} $<TARGET_NAME_IF_EXISTS:CUDA::cuda_driver>
  )
endif()
target_link_libraries(test_profiling ${TEST_GPU_LIBS})
if(REALM_USE_LIBDL)
  target_link_libraries(taskreg ${CMAKE_DL_LIBS})
endif()

# These executables use global registration and require -rdynamic to be set in order to retrieve the symbol name and offset
set_target_properties(taskreg PROPERTIES ENABLE_EXPORTS TRUE)
set_target_properties(scatter PROPERTIES ENABLE_EXPORTS TRUE)
if(REALM_USE_CUDA)
  set_target_properties(cuda_scatter_test PROPERTIES ENABLE_EXPORTS TRUE)
  set_target_properties(cuda_reduce_basic PROPERTIES ENABLE_EXPORTS TRUE)
endif()

set_tests_properties(
  ${_integ_list} ${_integ_extra_tests} PROPERTIES PROCESSORS ${TEST_PROCESSORS} ENVIRONMENT
                                                  "${TEST_ENV}" LABELS "integration"
)

string(REPLACE ";" " " TEST_ARGS "${TEST_ARGS}")

if(MSVC)
  set_tests_properties(
    ${_integ_list} ${_integ_extra_tests}
    PROPERTIES
      ENVIRONMENT_MODIFICATION
      "REALM_DEFAULT_ARGS=string_prepend:${TEST_ARGS} ;PATH=path_list_append:${TEST_LIB_PATH}"
  )
else()
  set_tests_properties(
    ${_integ_list} ${_integ_extra_tests}
    PROPERTIES
      ENVIRONMENT_MODIFICATION
      "REALM_DEFAULT_ARGS=string_prepend:${TEST_ARGS} ;LD_LIBRARY_PATH=path_list_append:${TEST_LIB_PATH}"
  )
endif()

#endregion

#region GDB Script Tests
# realm-gdb.py is only embedded in librealm for Debug and RelWithDebInfo
# builds on ELF platforms (see src/CMakeLists.txt).  The tests drive a real
# gdb, so they need one, plus Python 3 for the test driver.  Off by default:
# the gdb CI jobs turn them on.
option(REALM_BUILD_GDB_TESTS "Test realm-gdb.py, if gdb is available" OFF)
if(REALM_BUILD_GDB_TESTS
   AND REALM_EMBED_GDB_SCRIPT
   AND NOT CMAKE_CROSSCOMPILING
   AND (NOT REALM_SANITIZER OR REALM_SANITIZER STREQUAL "NONE")
)
  find_program(REALM_GDB_EXECUTABLE gdb)
  find_package(Python3 COMPONENTS Interpreter)
  if(REALM_GDB_EXECUTABLE AND Python3_Interpreter_FOUND)
    add_subdirectory(gdb)
  else()
    message(STATUS "gdb or Python 3 not found: not testing realm-gdb.py")
  endif()
endif()
#endregion

add_custom_target(
  check
  DEPENDS ${_integ_list} realm_unit_tests realm_c_unit_tests
  COMMAND ${CMAKE_CTEST_COMMAND} -j --output-on-failure
)
if(TARGET realm_gdb_test)
  add_dependencies(check realm_gdb_test)
endif()
