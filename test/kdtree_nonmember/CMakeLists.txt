# Copyright 2026 Stanford University
# SPDX-License-Identifier: Apache-2.0

add_executable(kdtree_nonmember kdtree_nonmember.cc)
target_link_libraries(kdtree_nonmember Legion::Legion)
if(Legion_ENABLE_TESTING)
  add_test(
    NAME kdtree_nonmember
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:kdtree_nonmember>
            ${MPIEXEC_POSTFLAGS} ${Legion_TEST_ARGS} -ll:cpu 1 -ll:util 1)
  set_tests_properties(kdtree_nonmember PROPERTIES PROCESSORS 4 TIMEOUT 60)
endif()
