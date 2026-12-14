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

// configuration of the CUDA module - this header has no dependency on CUDA
//  and is installed with every Realm build so that applications can refer to
//  Realm::Cuda::CudaModuleConfig unconditionally (see
//  Runtime::get_module_config<T>())

#ifndef REALM_CUDA_MODULE_CONFIG_H
#define REALM_CUDA_MODULE_CONFIG_H

#include "realm/module_config.h"

#include <string>
#include <vector>

namespace Realm {

  namespace Cuda {

    // the resources the CudaModule discovers when its configuration is created
    //  (and reports through ModuleConfig::get_resource()) - these are not
    //  settings, so they are kept apart from them: a copy of a configuration
    //  carries them along, but assigning one configuration to another leaves
    //  the destination's discovered resources alone
    struct REALM_PUBLIC_API CudaModuleResources {
    public:
      // true once the module has successfully discovered its resources
      bool resources_discovered(void) const { return resource_discover_finished; }
      // the discovered resources, read-only: the module records them during
      //  discovery, and get_resource() reaches the same values by name
      int get_num_gpus(void) const { return res_num_gpus; }
      size_t get_min_fbmem_size(void) const { return res_min_fbmem_size; }
      const std::vector<size_t> &get_fbmem_sizes(void) const { return res_fbmem_sizes; }

    protected:
      CudaModuleResources(void) = default;
      CudaModuleResources(const CudaModuleResources &) = default;
      CudaModuleResources &operator=(const CudaModuleResources &) { return *this; }

      bool resource_discover_finished = false;
      int res_num_gpus = 0;
      size_t res_min_fbmem_size = 0;
      std::vector<size_t> res_fbmem_sizes;
    };

    class REALM_PUBLIC_API CudaModuleConfig : public ModuleConfig,
                                              public CudaModuleResources {
      friend class CudaModule;

    public:
      static constexpr const char *MODULE_NAME = "cuda";

      // a default-constructed object holds Realm's default settings - it may be
      //  copied freely and assigned to the object owned by the runtime (see the
      //  notes on copying in module_config.h)
      CudaModuleConfig(void)
        : ModuleConfig(MODULE_NAME)
      {}

      // parses this module's command-line options - invoked by the runtime via
      //  ModuleConfig::configure_from_cmdline(), not for application use
      void parse_cmdline(std::vector<std::string> &cmdline);

    protected:
      bool discover_resource(void);

    public:
      // configurations
      size_t cfg_zc_mem_size = 64 << 20, cfg_zc_ib_size = 256 << 20;
      size_t cfg_fb_mem_size = 256 << 20, cfg_fb_ib_size = 128 << 20;
      size_t cfg_uvm_mem_size = 0;
      bool cfg_use_dynamic_fb = true;
      size_t cfg_dynfb_max_size = ~size_t(0);
      int cfg_num_gpus = 0;
      std::string cfg_gpu_idxs;
      unsigned cfg_task_streams = 12, cfg_d2d_streams = 4;
      // Number of streams per peer GPU, including imported CUDA IPC memories.
      // With a single stream per (src,dst) pair --
      // the historical behaviour, still available as -ll:p2p_streams 1 -- copies to
      // the same peer queue behind one another, and a small copy can wait for an
      // unrelated bulk transfer to drain.  8 is the measured floor of that effect:
      // a contended peer copy runs at 1.02x its uncontended time at 8 streams,
      // versus 7.07x at 4 and 14.85x at 1, with no measurable cost when idle.
      // The requirement scales as (queued transfers + batches of the copy in
      // flight), which is why 4 is not enough.
      unsigned cfg_p2p_streams = 8;

      // Number of streams per direction for host<->device copies.  With a single stream
      // each -- the historical behaviour, still available as -ll:hd_streams 1 -- every
      // host->FB copy for a GPU queues on one stream and every FB->host copy on another,
      // so a small copy waits for whatever bulk transfer is already in flight.  Measured
      // on P100: a 256 KiB host->FB copy takes 49.5 us alone and 2786 us behind 32 MiB of
      // same-GPU traffic (56x), while 96 MiB on OTHER GPUs' streams costs only 2.7x.
      //
      // 2 is the measured optimum, and the sweep {1,2,4,8,16} is the reason it is not
      // higher.  Going 1 -> 2 raises AGGREGATE host<->device bandwidth by ~1.5x (h2d
      // 11.26 -> 17.07 GiB/s, d2h 12.43 -> 18.75 GiB/s), i.e. one stream cannot saturate
      // PCIe on its own, and roughly halves the head-of-line penalty.  Beyond 2 the d2h
      // direction merely plateaus, but h2d REGRESSES all the way back to single-stream
      // throughput (11.23 GiB/s at 4, 8 and 16) -- reproducible to <1.5 % and not yet
      // explained, so do not raise this default without re-measuring on the target
      // hardware.  Note the knob only ever buys ~2x: the residual contention is the copy
      // engine / link, not the stream count.
      unsigned cfg_hd_streams = 2;
      // Grid limit for affine host/device copy kernels, in blocks per SM. A small
      // grid can leave room for task kernels when the host link limits throughput.
      // Zero uses the normal occupancy-based grid.
      unsigned cfg_host_copy_blocks_per_sm = 0;
      bool cfg_use_worker_threads = false, cfg_use_shared_worker = true,
           cfg_pin_sysmem = true;
      bool cfg_fences_use_callbacks = false;
      bool cfg_suppress_hijack_warning = false;
      unsigned cfg_skip_gpu_count = 0;
      bool cfg_skip_busy_gpus = false;
      size_t cfg_min_avail_mem = 0;
      int cfg_task_legacy_sync = 0;   // 0 = no, 1 = yes
      int cfg_task_context_sync = -1; // 0 = no, 1 = yes, -1 = default (based on hijack)
      int cfg_max_ctxsync_threads = 4;
      bool cfg_lmem_resize_to_max = false;
      bool cfg_multithread_dma = false;
      size_t cfg_hostreg_limit = 1 << 30;
      // Relative priority of every stream used for DMA: intra-GPU, peer, host<->device
      // and CUDA IPC copies.  Lower values are higher priority, and task streams are
      // always created at relative priority 0.  CUDA dispatches the pending blocks of
      // higher-priority streams first, so the default of -1 keeps a copy kernel from
      // waiting behind every block of the task kernels that were launched before it.
      int cfg_dma_stream_priority = -1;
      bool cfg_use_cuda_ipc = true;
      int cfg_pageable_access = 0;
      bool cfg_enable_cupti = false;
      bool cfg_enable_cuhook = false;
      // how the CUDA runtime hijack treats synchronization calls made outside
      //  of a GPU task: 0 = ignore, 1 = warn, 2 = fatal error (only honored
      //  when Realm is built with the CUDA runtime hijack)
      int cfg_hijack_nongpu_sync = 2;
    };

  }; // namespace Cuda

}; // namespace Realm

#endif // ifndef REALM_CUDA_MODULE_CONFIG_H
