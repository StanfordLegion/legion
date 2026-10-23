#------------------------------------------------------------------------------#
# Copyright 2026 Kitware, Inc.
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
#------------------------------------------------------------------------------#

# Use at least CMake v3.26's version of FindCUDAToolit.cmake
if(CMAKE_VERSION VERSION_LESS "3.26")
  include(${CMAKE_CURRENT_LIST_DIR}/newcmake/FindCUDAToolkit.cmake)
else()
  include(${CMAKE_ROOT}/Modules/FindCUDAToolkit.cmake)
endif()

# CUDA 13 moved the CCCL headers (cuda/std, cub, thrust) into include/cccl.
# nvcc adds this directory implicitly, but host compilers do not, and older
# versions of FindCUDAToolkit.cmake do not add it to the include directories.
# CMake fixes this natively with versions 3.31.8 / 4.0.3.
if(CUDAToolkit_FOUND)
  foreach(_legion_cuda_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(IS_DIRECTORY "${_legion_cuda_inc}/cccl")
      if(NOT "${_legion_cuda_inc}/cccl" IN_LIST CUDAToolkit_INCLUDE_DIRS)
        list(APPEND CUDAToolkit_INCLUDE_DIRS "${_legion_cuda_inc}/cccl")
        if(TARGET CUDA::toolkit)
          get_target_property(_legion_toolkit_incs CUDA::toolkit INTERFACE_INCLUDE_DIRECTORIES)
          if(NOT "${_legion_cuda_inc}/cccl" IN_LIST _legion_toolkit_incs)
            set_property(TARGET CUDA::toolkit APPEND PROPERTY
              INTERFACE_INCLUDE_DIRECTORIES "${_legion_cuda_inc}/cccl")
          endif()
          unset(_legion_toolkit_incs)
        endif()
      endif()
    endif()
  endforeach()
  unset(_legion_cuda_inc)
endif()
