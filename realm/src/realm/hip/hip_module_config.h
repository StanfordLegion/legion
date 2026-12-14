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

// configuration of the HIP module - this header has no dependency on HIP
//  and is installed with every Realm build so that applications can refer to
//  Realm::Hip::HipModuleConfig unconditionally (see
//  Runtime::get_module_config<T>())

#ifndef REALM_HIP_MODULE_CONFIG_H
#define REALM_HIP_MODULE_CONFIG_H

#include "realm/module_config.h"

#include <string>
#include <vector>

namespace Realm {

  namespace Hip {

    // the resources the HipModule discovers when its configuration is created
    //  (and reports through ModuleConfig::get_resource()) - these are not
    //  settings, so they are kept apart from them: a copy of a configuration
    //  carries them along, but assigning one configuration to another leaves
    //  the destination's discovered resources alone
    struct REALM_PUBLIC_API HipModuleResources {
    public:
      // true once the module has successfully discovered its resources
      bool resources_discovered(void) const { return resource_discover_finished; }
      // the discovered resources, read-only: the module records them during
      //  discovery, and get_resource() reaches the same values by name
      int get_num_gpus(void) const { return res_num_gpus; }
      size_t get_min_fbmem_size(void) const { return res_min_fbmem_size; }
      const std::vector<size_t> &get_fbmem_sizes(void) const { return res_fbmem_sizes; }

    protected:
      HipModuleResources(void) = default;
      HipModuleResources(const HipModuleResources &) = default;
      HipModuleResources &operator=(const HipModuleResources &) { return *this; }

      bool resource_discover_finished = false;
      int res_num_gpus = 0;
      size_t res_min_fbmem_size = 0;
      std::vector<size_t> res_fbmem_sizes;
    };

    class REALM_PUBLIC_API HipModuleConfig : public ModuleConfig,
                                             public HipModuleResources {
      friend class HipModule;

    public:
      static constexpr const char *MODULE_NAME = "hip";

      // a default-constructed object holds Realm's default settings - it may be
      //  copied freely and assigned to the object owned by the runtime (see the
      //  notes on copying in module_config.h)
      HipModuleConfig(void)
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
      // Number of streams per peer GPU, including imported HIP IPC framebuffers.  With a
      // single stream per (src,dst) pair -- the historical behaviour, still available as
      // -ll:p2p_streams 1 -- copies to the same peer queue behind one another, and a
      // small copy can wait for an unrelated bulk transfer to drain.  ROCm maps the
      // streams of each priority onto at most GPU_MAX_HW_QUEUES hardware queues per
      // device (default 4), so more streams than that add no concurrency.  On MI250X,
      // a small IPC copy queued behind four 16 MiB copies to the same peer took 418us
      // with one stream and 231us with four, with no further gain from 8 or 16 unless
      // GPU_MAX_HW_QUEUES was raised.  Peer copies between two GPUs of one process
      // showed no gain from any stream count in the same test.
      unsigned cfg_p2p_streams = 4;
      // Number of streams per direction for host<->device copies.  With a single stream
      // each -- the historical behaviour, still available as -ll:hd_streams 1 -- every
      // host->FB copy for a GPU queues on one stream and every FB->host copy on another,
      // so a small copy waits for whatever bulk transfer is already in flight.  The
      // default matches the CUDA module, where 2 was the measured optimum and larger
      // values were no better.  On MI250X, where these copies are copy kernels rather
      // than copy-engine transfers, a 256 KiB copy queued behind four 16 MiB copies in
      // the same direction was no faster with 2 streams than with 1, and 4 or 8
      // streams helped only for some GPU_MAX_HW_QUEUES settings.
      unsigned cfg_hd_streams = 2;
      // Grid limit, in blocks, for the affine copy kernels of copies that read or write
      // host memory over a host link.  Zero uses the occupancy limit, as copies within
      // GPU memory do.  Ignored on a GPU whose host memory is its own memory (an
      // integrated GPU such as MI300A), where these copies are not link-bound.
      //
      // A host<->device copy is limited by the host link, and a block keeps about 4KiB
      // of it in flight (one 16-byte element per thread), so the grid only needs to
      // cover the link's bandwidth-delay product.  On MI250X one block moved about
      // 5GB/s, and 16 reached the link's full bandwidth for contiguous, strided and
      // 4-rectangle copies in both directions; more moved no more.  Every block beyond
      // that only spreads the copy's host accesses, which take microseconds, over more
      // CUs, and an application kernel's memory instructions on those CUs wait behind
      // them.  With sixteen 16MiB copies queued, a wave of task kernels that takes 78ms
      // on its own took 79ms beside host<->device copies at 16 blocks against 102-111ms
      // at one block per CU (110 blocks), and a wave of 232-register task kernels
      // 144-146ms against 270-338ms.  The count is a property of the host link, not of
      // the number of CUs, so it is a block count rather than blocks per CU: a faster
      // link may need more blocks.  Two blocks per CU cut the delay to the task kernels
      // within one GPU (a 77ms wave took 83ms instead of 91ms), but made a copy queued
      // behind four concurrent 16MiB copies take 1.4x as long within a GPU and 1.9x
      // between GPUs: capped copy kernels share the GPU instead of each taking it in
      // turn, so the first copy ahead finishes last.
      unsigned cfg_host_copy_blocks = 16;
      bool cfg_use_worker_threads = false, cfg_use_shared_worker = true,
           cfg_pin_sysmem = true;
      bool cfg_fences_use_callbacks = false;
      unsigned cfg_skip_gpu_count = 0;
      bool cfg_skip_busy_gpus = false;
      size_t cfg_min_avail_mem = 0;
      int cfg_task_context_sync = -1; // 0 = no, 1 = yes, -1 = default (based on hijack)
      int cfg_max_ctxsync_threads = 4;
      bool cfg_multithread_dma = false;
      size_t cfg_hostreg_limit = 1 << 30;
      // Relative priority of every stream used for DMA: intra-GPU, peer, host<->device
      // and HIP IPC copies.  Lower values are higher priority, and task streams are
      // always created at relative priority 0.  The default of -1 is meant to keep a
      // copy kernel from waiting behind every block of the task kernels that were
      // launched before it, as measured for the CUDA module.  On HIP every affine copy
      // is a kernel, including host<->device and single-rectangle copies, so this
      // applies to every path.  ROCm also gives each priority its own pool of
      // GPU_MAX_HW_QUEUES hardware queues, so -1 also moves DMA off the hardware
      // queues shared by the task streams.  The cost is that sustained DMA delays the
      // task kernels instead.  On MI250X, an 88KiB copy issued while task kernels
      // were running waited for the whole task wave (75ms) at priority 0 and took
      // about 130us at -1, and copies that small did not slow the task kernels.  With
      // sixteen 16MiB copies queued ahead of each of 40 measured copies, a wave of
      // task kernels that takes 77ms on its own finished 1.02x later at -1 than at 0
      // for host->device and device->host copies, 1.5x for peer copies (on the
      // destination GPU, which runs them) and 1.17x within the GPU.  For host<->device
      // copies this was 6.2x and 4.6x with copy kernels at the occupancy limit and 1.4x
      // and 1.3x at one block per CU (see cfg_host_copy_blocks); for peer
      // and intra-GPU copies it was 1.4x and 1.1x before they used their own streams.
      // With 64KiB copies the delay was under 1%.  Raising GPU_MAX_HW_QUEUES to 16 made
      // the task kernels about 4% slower at -1 and gave copies occasional stalls of tens
      // of milliseconds.
      int cfg_dma_stream_priority = -1;
      bool cfg_use_hip_ipc = true;
    };

  }; // namespace Hip

}; // namespace Realm

#endif // ifndef REALM_HIP_MODULE_CONFIG_H
