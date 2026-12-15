/*
 * Copyright 2026 Stanford University, NVIDIA Corporation
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "realm.h"
#ifdef REALM_USE_CUDA
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdint>

__global__ void spin_kernel(uint64_t t_ns)
{
  uint64_t start = 0, current = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(current));
  } while((current - start) < t_ns);
}

void launch_spin_kernel(uint64_t t_ns, CUstream stream)
{
  void *args[] = {&t_ns};
  cudaError_t err = cudaLaunchKernel(reinterpret_cast<void *>(spin_kernel), dim3(1),
                                     dim3(1), args, 0, static_cast<cudaStream_t>(stream));
}
#endif

#ifdef REALM_USE_HIP
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdint>

#ifdef __HIP_PLATFORM_AMD__
// clock64() counts shader-core cycles at a variable frequency, so spin on the
//  constant-rate wall clock instead (its rate is in kHz)
__global__ void spin_kernel(uint64_t t_ns, uint64_t wall_clock_khz)
{
  uint64_t target_ticks = (t_ns * wall_clock_khz) / 1000000;
  uint64_t start = wall_clock64();
  uint64_t current = start;
  while((current - start) < target_ticks) {
    current = wall_clock64();
  }
}

void launch_spin_kernel(uint64_t t_ns, hipStream_t stream)
{
  int device = 0;
  int rate_khz = 0;
  hipError_t err = hipGetDevice(&device);
  assert(err == hipSuccess);
  err = hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, device);
  assert((err == hipSuccess) && (rate_khz > 0));
  uint64_t wall_clock_khz = rate_khz;
  void *args[] = {&t_ns, &wall_clock_khz};
  err = hipLaunchKernel(reinterpret_cast<void *>(spin_kernel), dim3(1), dim3(1), args, 0,
                        stream);
  if(err != hipSuccess) {
    printf("Error launching spin kernel: %s\n", hipGetErrorString(err));
  }
}
#else
// HIP on the NVIDIA platform: use the nanosecond global timer as CUDA does
__global__ void spin_kernel(uint64_t t_ns)
{
  uint64_t start = 0, current = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(current));
  } while((current - start) < t_ns);
}

void launch_spin_kernel(uint64_t t_ns, hipStream_t stream)
{
  void *args[] = {&t_ns};
  hipError_t err = hipLaunchKernel(reinterpret_cast<void *>(spin_kernel), dim3(1),
                                   dim3(1), args, 0, stream);
  if(err != hipSuccess) {
    printf("Error launching spin kernel: %s\n", hipGetErrorString(err));
  }
}
#endif
#endif