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

# Runs a command that is expected to die with a fatal error:
#
#   cmake -DEXPECTED_OUTPUT=<regex> -P expect_fatal.cmake -- <command> [<arg>...]
#
# (The command is rebuilt as a CMake list, so its arguments can't contain ';'.)
#
# Passes if the command fails and its output (stdout and stderr) matches EXPECTED_OUTPUT.
#  CTest can't check this by itself: a test killed by a signal, as abort() does, fails
#  even with WILL_FAIL set.

if(NOT DEFINED EXPECTED_OUTPUT)
  message(FATAL_ERROR "EXPECTED_OUTPUT is not set")
endif()

set(_command)
set(_after_separator FALSE)
math(EXPR _last "${CMAKE_ARGC} - 1")
foreach(_i RANGE 1 ${_last})
  if(_after_separator)
    list(APPEND _command "${CMAKE_ARGV${_i}}")
  elseif("${CMAKE_ARGV${_i}}" STREQUAL "--")
    set(_after_separator TRUE)
  endif()
endforeach()
if(NOT _command)
  message(FATAL_ERROR "no command given after --")
endif()

execute_process(
  COMMAND ${_command}
  RESULT_VARIABLE _result
  OUTPUT_VARIABLE _output
  ERROR_VARIABLE _output
)
message("${_output}")

if("${_result}" STREQUAL "0")
  message(FATAL_ERROR "the command succeeded, but it should have failed")
endif()
if(NOT _output MATCHES "${EXPECTED_OUTPUT}")
  message(FATAL_ERROR "the command failed (${_result}), "
                      "but its output does not match '${EXPECTED_OUTPUT}'"
  )
endif()
message("the command failed as expected (${_result})")
