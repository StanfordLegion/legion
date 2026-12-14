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

#include "realm/cuda/cuda_module.h"
#include "realm/cuda/cuda_access.h"
#include "realm/cuda/cuda_internal.h"
#include "realm/cuda/cuda_memcpy.h"

#include "realm/tasks.h"
#include "realm/logging.h"
#include "realm/cmdline.h"
#include "realm/event_impl.h"
#include "realm/idx_impl.h"
#include "realm/realm_assert.h"

#include "realm/transfer/lowlevel_dma.h"
#include "realm/transfer/channel.h"
#include "realm/transfer/ib_memory.h"

#ifdef REALM_USE_CUDART_HIJACK
#include "realm/cuda/cudart_hijack.h"
#endif

#ifdef REALM_USE_DLFCN
#include <dlfcn.h>
#endif

#include "realm/mutex.h"
#include "realm/utils.h"

#ifdef REALM_USE_VALGRIND_ANNOTATIONS
#include <valgrind/memcheck.h>
#endif

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <unordered_map>
#include <utility>

// The embedded fat binary that holds all the internal
// realm cuda kernels (see generated file realm_fatbin.c)
extern const unsigned char realm_fatbin[];

namespace Realm {

  extern Logger log_taskreg;

  namespace Cuda {

    enum CudaIpcResponseType
    {
      CUDA_IPC_RESPONSE_TYPE_IPC = 0,
      CUDA_IPC_RESPONSE_TYPE_FABRIC,
    };

    /// @brief Helper structure for describing a particular memory being imported via CUDA
    /// IPC
    struct CudaIpcResponseEntry {
      /// UUID of the source gpu this memory belongs to
      CUuuid src_gpu_uuid;
      /// Realm::Memory associated with this entry
      Memory mem;
      /// The base GPU address from the source GPU in the source process
      uintptr_t base_ptr = 0;
      size_t size = 0;
      CudaIpcResponseType type = CUDA_IPC_RESPONSE_TYPE_IPC;
      union CudaIpcHandle {
        /// IPC handle to be opened for the underlying memory
        CUipcMemHandle ipc_handle;
#if CUDA_VERSION >= 12030
        struct CudaFabricInfo {
          unsigned clique_id;
          CUuuid cluster_uuid;
          CUmemFabricHandle handle;
        } fabric;
#endif
      } data;
    };

    Logger log_gpu("gpu");
    Logger log_gpudma("gpudma");
    Logger log_cudart("cudart");
    Logger log_cudaipc("cudaipc");
    Logger log_cupti("cupti");
    Logger log_cuhook("cuhook");

    Logger log_stream("gpustream");
    bool nvml_api_fnptrs_loaded = false;
    bool nvml_initialized = false;
    bool cupti_api_fnptrs_loaded = false;
    bool cupti_api_initialized = false;
    CUresult cuda_init_code = CUDA_ERROR_UNKNOWN;

    bool cuda_api_fnptrs_loaded = false;

// Make sure to only use decltype here, to ensure it matches the cuda.h definition
#define DEFINE_FNPTR(name, ver) decltype(&name) name##_fnptr = 0;

    CUDA_DRIVER_APIS(DEFINE_FNPTR);
#undef DEFINE_FNPTR

    static unsigned ctz(uint64_t v)
    {
#ifdef REALM_ON_WINDOWS
      unsigned long index;
#ifdef _WIN64
      if(_BitScanForward64(&index, v))
        return index;
#else
      unsigned v_lo = v;
      unsigned v_hi = v >> 32;
      if(_BitScanForward(&index, v_lo))
        return index;
      else if(_BitScanForward(&index, v_hi))
        return index + 32;
#endif
      else
        return 0;
#else
      return __builtin_ctzll(v);
#endif
    }

#define DEFINE_FNPTR(name) decltype(&name) name##_fnptr = 0;

    NVML_APIS(DEFINE_FNPTR);
    CUPTI_APIS(DEFINE_FNPTR);
#undef DEFINE_FNPTR

    namespace ThreadLocal {
      thread_local GPUStream *current_gpu_stream = nullptr;
      thread_local std::set<GPUStream *> *created_gpu_streams = nullptr;
      static thread_local int context_sync_required = 0;
      thread_local bool block_on_synchronize = false;
    }; // namespace ThreadLocal

    ////////////////////////////////////////////////////////////////////////
    //
    // CUDA driver-API hook (validates Realm-task CUDA usage via CUPTI)

    namespace Cuhook {

      using StreamMap =
          std::unordered_map<CUstream, std::pair<CUpti_CallbackId, CUevent>>;

      static bool enabled = false;
      static CUpti_SubscriberHandle subscriber;

      static thread_local StreamMap *stream_status = nullptr;
      static thread_local int nb_calls_per_task = 0;

      static void record_call(CUpti_CallbackId cbid, const char *function_name,
                              const char *symbol_name, CUstream stream, CUevent event)
      {
        log_cuhook.debug("Record driver API: %s, %s on stream %p, event %p", symbol_name,
                         function_name, static_cast<void *>(stream),
                         static_cast<void *>(event));
        stream_status->operator[](stream) = std::make_pair(cbid, event);
      }

      static void clear_stream(const char *function_name, CUstream stream)
      {
        log_cuhook.debug("Clear Stream driver API: %s on stream %p", function_name,
                         static_cast<void *>(stream));
        auto it = stream_status->find(stream);
        if(it != stream_status->end()) {
          stream_status->erase(it);
        }
      }

      static void clear_event(const char *function_name, CUevent event)
      {
        log_cuhook.debug("Clear Event driver API: %s on event %p", function_name,
                         static_cast<void *>(event));
        for(auto it = stream_status->begin(); it != stream_status->end(); ++it) {
          if(it->second.second == event) {
            stream_status->erase(it);
            break;
          }
        }
      }

      static void clear_ctx(const char *function_name)
      {
        log_cuhook.debug("Clear CTX driver API: %s", function_name);
        stream_status->clear();
      }

      static void CUPTIAPI callback(void *userdata, CUpti_CallbackDomain domain,
                                    CUpti_CallbackId cbid,
                                    const CUpti_CallbackData *cbInfo)
      {
        if(ThreadLocal::current_gpu_stream == nullptr) {
          log_cuhook.debug("Callback outside task, function: %s", cbInfo->functionName);
          return;
        }

        if(domain != CUPTI_CB_DOMAIN_DRIVER_API ||
           cbInfo->callbackSite != CUPTI_API_ENTER) {
          return;
        }

        const char *function_name = cbInfo->functionName;

        switch(cbid) {
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
        {
          CUstream stream =
              static_cast<const cuLaunchKernel_params *>(cbInfo->functionParams)->hStream;
          record_call(cbid, function_name, cbInfo->symbolName, stream, nullptr);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2:
        {
          CUstream stream =
              static_cast<const cuMemcpyHtoDAsync_v2_params *>(cbInfo->functionParams)
                  ->hStream;
          record_call(cbid, function_name, nullptr, stream, nullptr);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2:
        {
          CUstream stream =
              static_cast<const cuMemcpyDtoHAsync_v2_params *>(cbInfo->functionParams)
                  ->hStream;
          record_call(cbid, function_name, nullptr, stream, nullptr);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2:
        {
          CUstream stream =
              static_cast<const cuMemcpyDtoDAsync_v2_params *>(cbInfo->functionParams)
                  ->hStream;
          record_call(cbid, function_name, nullptr, stream, nullptr);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2:
        {
          CUstream stream =
              static_cast<const cuMemcpy2DAsync_v2_params *>(cbInfo->functionParams)
                  ->hStream;
          record_call(cbid, function_name, nullptr, stream, nullptr);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2:
        {
          CUstream stream =
              static_cast<const cuMemcpy3DAsync_v2_params *>(cbInfo->functionParams)
                  ->hStream;
          record_call(cbid, function_name, nullptr, stream, nullptr);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize:
        {
          CUstream stream =
              static_cast<const cuStreamSynchronize_params *>(cbInfo->functionParams)
                  ->hStream;
          clear_stream(function_name, stream);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuEventRecord:
        {
          const cuEventRecord_params *params =
              static_cast<const cuEventRecord_params *>(cbInfo->functionParams);
          record_call(cbid, function_name, nullptr, params->hStream, params->hEvent);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize:
        {
          CUevent event =
              static_cast<const cuEventSynchronize_params *>(cbInfo->functionParams)
                  ->hEvent;
          clear_event(function_name, event);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize:
        {
          clear_ctx(function_name);
          break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy:
        case CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy_v2:
        {
          // cuStreamDestroy_params and cuStreamDestroy_v2_params share the same
          // layout (a single CUstream hStream field).
          CUstream destroyed =
              static_cast<const cuStreamDestroy_v2_params *>(cbInfo->functionParams)
                  ->hStream;
          CUstream task_stream = ThreadLocal::current_gpu_stream->get_stream();
          if(destroyed == task_stream) {
            log_cuhook.fatal(
                "The task is destroying a Realm-owned CUDA stream %p via %s; "
                "tasks must NOT call cuStreamDestroy/cudaStreamDestroy on streams "
                "returned by get_task_cuda_stream",
                static_cast<void *>(destroyed), function_name);
            REALM_ASSERT(false);
          }
          return;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset:
        {
          log_cuhook.fatal("The task is resetting the primary context via %s; "
                           "tasks must NOT destroy the primary context.",
                           function_name);
          REALM_ASSERT(false);
          return;
        }
        default:
          return;
        }

        nb_calls_per_task++;
      }

      static void sanity_check(CUstream current_task_stream,
                               Processor::TaskFuncID task_id)
      {
        if(stream_status->size() == 0) {
          log_cuhook.info("END Task %u, cuda stream sanity check: safe, nb_calls %d",
                          task_id, nb_calls_per_task);
        } else {
          // we remove streams that are realm's task streams
          StreamMap::iterator stream_it = stream_status->find(current_task_stream);
          if(stream_it != stream_status->end()) {
            stream_status->erase(stream_it);
          }
          if(stream_status->size() == 0) {
            log_cuhook.info("END Task %u, cuda stream sanity check: safe, nb calls %d",
                            task_id, nb_calls_per_task);
          } else {
            log_cuhook.warning(
                "END Task %u, cuda stream sanity check: unsafe, leak %ld, nb calls %d",
                task_id, stream_status->size(), nb_calls_per_task);
          }
        }
      }

      static void init()
      {
        CHECK_CUPTI(CUPTI_FNPTR(cuptiSubscribe)(
            &subscriber, reinterpret_cast<CUpti_CallbackFunc>(callback), nullptr));
        // init cuda driver api callbacks
        const CUpti_CallbackId enabled_callbacks[] = {
            // launch kernel
            CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
            // memcpy
            CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2,
            // stream
            CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
            // catch user-task code that destroys a Realm-owned task stream
            CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy,
            CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy_v2,
            // event
            CUPTI_DRIVER_TRACE_CBID_cuEventRecord,
            CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,
            // ctx
            CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,
            CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset,
        };

        for(const auto &cbid : enabled_callbacks) {
          CHECK_CUPTI(CUPTI_FNPTR(cuptiEnableCallback)(1, subscriber,
                                                       CUPTI_CB_DOMAIN_DRIVER_API, cbid));
        }
        enabled = true;
      }

      static void start_task(GPUStream *current_stream)
      {
        assert(ThreadLocal::current_gpu_stream == current_stream);
        assert(stream_status == nullptr);
        stream_status = new StreamMap();
        nb_calls_per_task = 0;
      }

      static void end_task(GPUStream *current_task_stream, Processor::TaskFuncID task_id)
      {
        assert(ThreadLocal::current_gpu_stream == current_task_stream);
        sanity_check(current_task_stream->get_stream(), task_id);
        delete stream_status;
        stream_status = nullptr;
      }

    } // namespace Cuhook

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUStream

    GPUStream::GPUStream(GPU *_gpu, GPUWorker *_worker, int rel_priority /*= 0*/)
      : gpu(_gpu)
      , worker(_worker)
    {
      assert(worker != 0);
      // the math here is designed to balance the context's priority range
      //  around a relative priority of 0, favoring an extra negative (higher
      //  priority) option
      int abs_priority =
          (gpu->greatest_stream_priority + rel_priority +
           ((gpu->least_stream_priority - gpu->greatest_stream_priority + 1) / 2));
      // CUDA promises to clamp to the actual range, so we don't have to
      CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamCreateWithPriority)(
          &stream, CU_STREAM_NON_BLOCKING, abs_priority));
      log_stream.info() << "stream created: gpu=" << gpu << " stream=" << stream
                        << " priority=" << abs_priority;
    }

    GPUStream::~GPUStream(void)
    {
      // log_stream.info() << "CUDA stream " << stream << " destroyed - max copies = "
      // 			<< pending_copies.capacity() << ", max events = " <<
      // pending_events.capacity();

      CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamDestroy)(stream));
    }

    GPU *GPUStream::get_gpu(void) const { return gpu; }

    CUstream GPUStream::get_stream(void) const { return stream; }

    void GPUStream::add_fence(GPUWorkFence *fence)
    {
      CUevent e = gpu->event_pool.get_event();

      CHECK_CU(CUDA_DRIVER_FNPTR(cuEventRecord)(e, stream));

      log_stream.debug() << "CUDA fence event " << e << " recorded on stream " << stream
                         << " (GPU " << gpu << ")";

      add_event(e, fence, 0);
    }

    void GPUStream::add_start_event(GPUWorkStart *start)
    {
      CUevent e = gpu->event_pool.get_event();

      CHECK_CU(CUDA_DRIVER_FNPTR(cuEventRecord)(e, stream));

      log_stream.debug() << "CUDA start event " << e << " recorded on stream " << stream
                         << " (GPU " << gpu << ")";

      // record this as a start event
      add_event(e, 0, 0, start);
    }

    void GPUStream::add_notification(GPUCompletionNotification *notification)
    {
      CUevent e = gpu->event_pool.get_event();

      CHECK_CU(CUDA_DRIVER_FNPTR(cuEventRecord)(e, stream));

      add_event(e, 0, notification);
    }

    void GPUStream::add_event(CUevent event, GPUWorkFence *fence,
                              GPUCompletionNotification *notification,
                              GPUWorkStart *start)
    {
      bool add_to_worker = false;
      {
        AutoLock<> al(mutex);

        // if we didn't already have work AND if there's not an active
        //  worker issuing copies, request attention
        add_to_worker = pending_events.empty();

        PendingEvent e;
        e.event = event;
        e.fence = fence;
        e.start = start;
        e.notification = notification;

        pending_events.push_back(e);
      }

      if(add_to_worker)
        worker->add_stream(this);
    }

    void GPUStream::wait_on_streams(const std::set<GPUStream *> &other_streams)
    {
      assert(!other_streams.empty());
      for(std::set<GPUStream *>::const_iterator it = other_streams.begin();
          it != other_streams.end(); it++) {
        if(*it == this)
          continue;
        CUevent e = gpu->event_pool.get_event();

        CHECK_CU(CUDA_DRIVER_FNPTR(cuEventRecord)(e, (*it)->get_stream()));

        log_stream.debug() << "CUDA stream " << stream << " waiting on stream "
                           << (*it)->get_stream() << " (GPU " << gpu << ")";

        CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamWaitEvent)(stream, e, 0));

        // record this event on our stream
        add_event(e, 0);
      }
    }

    bool GPUStream::has_work(void) const { return (!pending_events.empty()); }

    // atomically checks rate limit counters and returns true if 'bytes'
    //  worth of copies can be submitted or false if not (in which case
    //  the progress counter on the xd will be updated when it should try
    //  again)
    bool GPUStream::ok_to_submit_copy(size_t bytes, XferDes *xd) { return true; }

    bool GPUStream::reap_events(TimeLimit work_until)
    {
      // peek at the first event
      CUevent event;
      bool event_valid = false;
      {
        AutoLock<> al(mutex);

        if(pending_events.empty())
          // no events left, but stream might have other work left
          return has_work();

        event = pending_events.front().event;
        event_valid = true;
      }

      // we'll keep looking at events until we find one that hasn't triggered
      bool work_left = true;
      while(event_valid) {
        CUresult res = CUDA_DRIVER_FNPTR(cuEventQuery)(event);

        if(res == CUDA_ERROR_NOT_READY)
          return true; // oldest event hasn't triggered - check again later

        // no other kind of error is expected
        if(res != CUDA_SUCCESS) {
          const char *ename = 0;
          const char *estr = 0;
          CUDA_DRIVER_FNPTR(cuGetErrorName)(res, &ename);
          CUDA_DRIVER_FNPTR(cuGetErrorString)(res, &estr);
          log_gpu.fatal() << "CUDA error reported on GPU " << gpu->info->index << ": "
                          << estr << " (" << ename << ")";
          assert(0);
        }

        log_stream.debug() << "CUDA event " << event << " triggered on stream " << stream
                           << " (GPU " << gpu << ")";

        // give event back to GPU for reuse
        gpu->event_pool.return_event(event);

        // this event has triggered, so figure out the fence/notification to trigger
        //  and also peek at the next event
        GPUWorkFence *fence = 0;
        GPUWorkStart *start = 0;
        GPUCompletionNotification *notification = 0;

        {
          AutoLock<> al(mutex);

          const PendingEvent &e = pending_events.front();
          assert(e.event == event);
          fence = e.fence;
          start = e.start;
          notification = e.notification;
          pending_events.pop_front();

          if(pending_events.empty()) {
            event_valid = false;
            work_left = has_work();
          } else
            event = pending_events.front().event;
        }

        if(start) {
          start->mark_gpu_work_start();
        }
        if(fence)
          fence->mark_finished(true /*successful*/);

        if(notification)
          notification->request_completed();

        // don't repeat if we're out of time
        if(event_valid && work_until.is_expired())
          return true;
      }

      // if we get here, we ran out of events, but there might have been
      //  other kinds of work that we need to let the caller know about
      return work_left;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUWorkFence

    GPUWorkFence::GPUWorkFence(GPU *_gpu, Realm::Operation *op)
      : Realm::Operation::AsyncWorkItem(op)
      , gpu(_gpu)
    {
      if(op->wants_gpu_work_start() && cupti_api_initialized &&
         CUPTI_HAS_FNPTR(cuptiActivityEnableContext)) {
        {
          AutoLock<> al(gpu->alloc_mutex); // TODO(cperry): more fine grained lock
          if(gpu->cupti_activity_refcount++ == 0) {
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityEnableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_KERNEL));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityEnableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_MEMCPY));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityEnableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_MEMCPY2));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityEnableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_MEMSET));
            // Required for the external correlation apis to function
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityEnableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_DRIVER));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityEnableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_RUNTIME));
          }
        }
      }
    }

    GPUWorkFence::~GPUWorkFence()
    {
      if(op->wants_gpu_work_start() && cupti_api_initialized &&
         CUPTI_HAS_FNPTR(cuptiActivityDisableContext)) {
        {
          AutoLock<> al(gpu->alloc_mutex); // TODO(cperry): more fine grained lock
          if(gpu->cupti_activity_refcount-- == 1) {
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityDisableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_KERNEL));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityDisableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_MEMCPY));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityDisableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_MEMCPY2));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityDisableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_MEMSET));
            // Required for the external correlation apis to function
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityDisableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_DRIVER));
            CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityDisableContext)(
                gpu->context, CUPTI_ACTIVITY_KIND_RUNTIME));
          }
        }
        CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityFlushAll)(0));
      }
    }

    void GPUWorkFence::mark_finished(bool successful)
    {
      if(op->wants_gpu_work_start()) {
        if(cupti_api_initialized && CUPTI_HAS_FNPTR(cuptiActivityFlushAll)) {
          // Flush all the activities for this so we can retrieve them now
          CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityFlushAll)(0));
        } else {
          op->add_gpu_work_end(Clock::current_time_in_nanoseconds());
        }
      }
      AsyncWorkItem::mark_finished(successful);
    }

    void GPUWorkFence::request_cancellation(void)
    {
      // ignored - no way to shoot down CUDA work
    }

    void GPUWorkFence::print(std::ostream &os) const { os << "GPUWorkFence"; }

    void GPUWorkFence::enqueue_on_stream(GPUStream *stream)
    {
      if(stream->get_gpu()->module->config->cfg_fences_use_callbacks) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamAddCallback)(stream->get_stream(),
                                                        &cuda_callback, (void *)this, 0));
      } else {
        stream->add_fence(this);
      }
    }

    /*static*/ void GPUWorkFence::cuda_callback(CUstream stream, CUresult res, void *data)
    {
      GPUWorkFence *me = (GPUWorkFence *)data;

      assert(res == CUDA_SUCCESS);
      me->mark_finished(true /*succesful*/);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUWorkStart
    GPUWorkStart::GPUWorkStart(Realm::Operation *op)
      : Realm::Operation::AsyncWorkItem(op)
    {}

    void GPUWorkStart::print(std::ostream &os) const { os << "GPUWorkStart"; }

    void GPUWorkStart::enqueue_on_stream(GPUStream *stream)
    {
      if(stream->get_gpu()->module->config->cfg_fences_use_callbacks) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamAddCallback)(
            stream->get_stream(), &cuda_start_callback, (void *)this, 0));
      } else {
        stream->add_start_event(this);
      }
    }

    void GPUWorkStart::mark_gpu_work_start()
    {
      op->mark_gpu_work_start();
      mark_finished(true);
    }

    /*static*/ void GPUWorkStart::cuda_start_callback(CUstream stream, CUresult res,
                                                      void *data)
    {
      GPUWorkStart *me = (GPUWorkStart *)data;
      assert(res == CUDA_SUCCESS);
      // record the real start time for the operation
      me->mark_gpu_work_start();
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUEventPool

    GPUEventPool::GPUEventPool(int _batch_size)
      : batch_size(_batch_size)
      , current_size(0)
      , total_size(0)
      , external_count(0)
    {
      // don't immediately fill the pool because we're not managing the context ourselves
    }

    // allocating the initial batch of events and cleaning up are done with
    //  these methods instead of constructor/destructor because we don't
    //  manage the GPU context in this helper class
    void GPUEventPool::init_pool(int init_size /*= 0 -- default == batch size */)
    {
      assert(available_events.empty());

      if(init_size == 0)
        init_size = batch_size;

      available_events.resize(init_size);

      current_size = init_size;
      total_size = init_size;

      for(int i = 0; i < init_size; i++)
        CHECK_CU(CUDA_DRIVER_FNPTR(cuEventCreate)(&available_events[i],
                                                  CU_EVENT_DISABLE_TIMING));
    }

    void GPUEventPool::empty_pool(void)
    {
      // shouldn't be any events running around still
      assert((current_size + external_count) == total_size);
      if(external_count)
        log_stream.warning() << "Application leaking " << external_count
                             << " cuda events";

      for(int i = 0; i < current_size; i++)
        CHECK_CU(CUDA_DRIVER_FNPTR(cuEventDestroy)(available_events[i]));

      current_size = 0;
      total_size = 0;

      // free internal vector storage
      std::vector<CUevent>().swap(available_events);
    }

    CUevent GPUEventPool::get_event(bool external)
    {
      AutoLock<> al(mutex);

      if(current_size == 0) {
        // if we need to make an event, make a bunch
        current_size = batch_size;
        total_size += batch_size;

        log_stream.info() << "event pool " << this << " depleted - adding " << batch_size
                          << " events";

        // resize the vector (considering all events that might come back)
        available_events.resize(total_size);

        for(int i = 0; i < batch_size; i++)
          CHECK_CU(CUDA_DRIVER_FNPTR(cuEventCreate)(&available_events[i],
                                                    CU_EVENT_DISABLE_TIMING));
      }

      if(external)
        external_count++;

      return available_events[--current_size];
    }

    void GPUEventPool::return_event(CUevent e, bool external)
    {
      AutoLock<> al(mutex);

      assert(current_size < total_size);

      if(external) {
        assert(external_count);
        external_count--;
      }

      available_events[current_size++] = e;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class ContextSynchronizer

    ContextSynchronizer::ContextSynchronizer(GPU *_gpu, CUcontext _context,
                                             CoreReservationSet &crs, int _max_threads)
      : gpu(_gpu)
      , context(_context)
      , max_threads(_max_threads)
      , condvar(mutex)
      , shutdown_flag(false)
      , total_threads(0)
      , sleeping_threads(0)
      , syncing_threads(0)
    {
      Realm::CoreReservationParameters params;
      params.set_num_cores(1);
      params.set_alu_usage(params.CORE_USAGE_SHARED);
      params.set_fpu_usage(params.CORE_USAGE_MINIMAL);
      params.set_ldst_usage(params.CORE_USAGE_MINIMAL);
      params.set_max_stack_size(1 << 20);

      std::string name = stringbuilder() << "GPU ctxsync " << context;

      core_rsrv = new Realm::CoreReservation(name, crs, params);
    }

    ContextSynchronizer::~ContextSynchronizer()
    {
      assert(total_threads == 0);
      delete core_rsrv;
    }

    void ContextSynchronizer::shutdown_threads()
    {
      // set the shutdown flag and wake up everybody
      {
        AutoLock<> al(mutex);
        shutdown_flag = true;
        if(sleeping_threads > 0)
          condvar.broadcast();
      }

      for(int i = 0; i < total_threads; i++) {
        worker_threads[i]->join();
        delete worker_threads[i];
      }

      worker_threads.clear();
      total_threads = false;
      sleeping_threads = false;
      syncing_threads = false;
      shutdown_flag = false;
    }

    void ContextSynchronizer::add_fence(GPUWorkFence *fence)
    {
      bool start_new_thread = false;
      {
        AutoLock<> al(mutex);

        fences.push_back(fence);

        // if all the current threads are asleep or busy syncing, we
        //  need to do something
        if((sleeping_threads + syncing_threads) == total_threads) {
          // is there a sleeping thread we can wake up to handle this?
          if(sleeping_threads > 0) {
            // just poke one of them
            condvar.signal();
          } else {
            // can we start a new thread?  (if not, we'll just have to
            //  be patient)
            if(total_threads < max_threads) {
              total_threads++;
              syncing_threads++; // threads starts as if it's syncing
              start_new_thread = true;
            }
          }
        }
      }

      if(start_new_thread) {
        Realm::ThreadLaunchParameters tlp;

        Thread *t =
            Realm::Thread::create_kernel_thread<ContextSynchronizer,
                                                &ContextSynchronizer::thread_main>(
                this, tlp, *core_rsrv, 0);
        // need the mutex to put this thread in the list
        {
          AutoLock<> al(mutex);
          worker_threads.push_back(t);
        }
      }
    }

    void ContextSynchronizer::thread_main()
    {
      while(true) {
        GPUWorkFence::FenceList my_fences;

        // attempt to get a non-empty list of fences to synchronize,
        //  sleeping when needed and paying attention to the shutdown
        //  flag
        {
          AutoLock<> al(mutex);

          syncing_threads--;

          while(true) {
            if(shutdown_flag)
              return;

            if(fences.empty()) {
              // sleep until somebody tells us there's stuff to do
              sleeping_threads++;
              condvar.wait();
              sleeping_threads--;
            } else {
              // grab everything (a single sync covers however much stuff
              //  was pushed ahead of it)
              syncing_threads++;
              my_fences.swap(fences);
              break;
            }
          }
        }

        // shouldn't get here with an empty list
        assert(!my_fences.empty());

        log_stream.debug() << "starting ctx sync: ctx=" << context;

        {
          AutoGPUContext agc(gpu);

#if CUDA_VERSION >= 13000
          CUresult res = CUDA_DRIVER_FNPTR(cuCtxSynchronize)(gpu->context);
#else
          CUresult res = CUDA_DRIVER_FNPTR(cuCtxSynchronize)();
#endif

          // complain loudly about any errors
          if(res != CUDA_SUCCESS) {
            const char *ename = 0;
            const char *estr = 0;
            CUDA_DRIVER_FNPTR(cuGetErrorName)(res, &ename);
            CUDA_DRIVER_FNPTR(cuGetErrorString)(res, &estr);
            log_gpu.fatal() << "CUDA error reported on GPU " << gpu->info->index << ": "
                            << estr << " (" << ename << ")";
            abort();
          }
        }

        log_stream.debug() << "finished ctx sync: ctx=" << context;

        // mark all the fences complete
        while(!my_fences.empty()) {
          GPUWorkFence *fence = my_fences.pop_front();
          fence->mark_finished(true /*successful*/);
        }

        // and go back around for more...
      }
    }

#ifdef REALM_USE_CUDART_HIJACK
    // this flag will be set on the first call into any of the hijack code in
    //  cudart_hijack.cc
    //  an application is linked with -lcudart, we will NOT be hijacking the
    //  application's calls, and the cuda module needs to know that)
    /*extern*/ bool cudart_hijack_active = false;

    // for most CUDART API entry points, calling them from a non-GPU task is
    //  a fatal error - for others (e.g. cudaDeviceSynchronize), it's either
    //  silently permitted (0), warned (1), or a fatal error (2) based on this
    //  setting
    /*extern*/ int cudart_hijack_nongpu_sync = 2;
#endif

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUContextManager

    GPUContextManager::GPUContextManager(GPU *_gpu, GPUProcessor *_proc)
      : gpu(_gpu)
      , proc(_proc)
    {}

    void *GPUContextManager::create_context(Task *task) const
    {
      // push the CUDA context for this GPU onto this thread
      gpu->push_context();

      // bump the current stream
      // TODO: sanity-check whether this even works right when GPU tasks suspend
      assert(ThreadLocal::current_gpu_stream == 0);
      GPUStream *s = gpu->get_next_task_stream();
      ThreadLocal::current_gpu_stream = s;
      assert(!ThreadLocal::created_gpu_streams);

      if(Cuhook::enabled) {
        Cuhook::start_task(s);
      }

      // a task can force context sync on task completion either on or off during
      //  execution, so use -1 as a "no preference" value
      ThreadLocal::context_sync_required = -1;

      // we'll use a "work fence" to track when the kernels launched by this task actually
      //  finish - this must be added to the task _BEFORE_ we execute
      Event finish_event = task->get_finish_event();
      GPUWorkFence *fence = new GPUWorkFence(gpu, task);
      task->add_async_work_item(fence);

      // Push the finish event as the unique ID for this task for correlation later.
      if(cupti_api_initialized &&
         CUPTI_HAS_FNPTR(cuptiActivityPushExternalCorrelationId) &&
         finish_event != Event::NO_EVENT) {
        CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityPushExternalCorrelationId)(
            CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM2, finish_event.id));
      } else if(task->wants_gpu_work_start()) {
        // event to record the GPU start time for the task, if requested
        GPUWorkStart *start = new GPUWorkStart(task);
        task->add_async_work_item(start);
        start->enqueue_on_stream(s);
      }
      return fence;
    }

    void GPUContextManager::destroy_context(Task *task, void *context) const
    {
      GPUWorkFence *fence = static_cast<GPUWorkFence *>(context);
      GPUStream *s = ThreadLocal::current_gpu_stream;
      // if the user could have put work on any other streams then make our
      // stream wait on those streams as well
      // TODO: update this so that it works when GPU tasks suspend
      if(ThreadLocal::created_gpu_streams) {
        s->wait_on_streams(*ThreadLocal::created_gpu_streams);
        delete ThreadLocal::created_gpu_streams;
        ThreadLocal::created_gpu_streams = 0;
      }
      // if this is our first task, we might need to decide whether
      //  full context synchronization is required for a task to be
      //  "complete"
      if(gpu->module->config->cfg_task_context_sync < 0) {
        // if legacy stream sync was requested, default for ctxsync is off
        if(gpu->module->config->cfg_task_legacy_sync) {
          gpu->module->config->cfg_task_context_sync = 0;
        } else {
#ifdef REALM_USE_CUDART_HIJACK
          // normally hijack code will catch all the work and put it on the
          //  right stream, but if we haven't seen it used, there may be a
          //  static copy of the cuda runtime that's in use and foiling the
          //  hijack
          if(cudart_hijack_active) {
            gpu->module->config->cfg_task_context_sync = 0;
          } else {
            if(!gpu->module->config->cfg_suppress_hijack_warning)
              log_gpu.warning()
                  << "CUDART hijack code not active"
                  << " - device synchronizations required after every GPU task!";
            gpu->module->config->cfg_task_context_sync = 1;
          }
#else
          // without hijack or legacy sync requested, ctxsync is needed
          gpu->module->config->cfg_task_context_sync = 1;
#endif
        }
      }

      // if requested, use a cuda event to couple legacy stream work into
      //  the current task's stream
      if(gpu->module->config->cfg_task_legacy_sync) {
        CUevent e = gpu->event_pool.get_event();
        CHECK_CU(CUDA_DRIVER_FNPTR(cuEventRecord)(e, CU_STREAM_LEGACY));
        CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamWaitEvent)(s->get_stream(), e, 0));
        gpu->event_pool.return_event(e);
      }

      if((ThreadLocal::context_sync_required > 0) ||
         ((ThreadLocal::context_sync_required < 0) &&
          gpu->module->config->cfg_task_context_sync)) {
#if(CUDA_VERSION >= 12050)
        // If this driver supports retrieving an event for the context's current work,
        // retrieve and wait for it.  This will still over-synchronize with work from the
        // DMA engine, but at least this is completely asynchronous and doesn't require a
        // separate thread.
        if(CUDA_DRIVER_HAS_FNPTR(cuCtxRecordEvent)) {
          CUevent e = gpu->event_pool.get_event();
          CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxRecordEvent)(gpu->context, e));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamWaitEvent)(s->get_stream(), e, 0));
          s->add_event(e, fence);
        } else
#endif
        {
          // Add the context sync to the thread
          gpu->ctxsync.add_fence(fence);
        }
      } else {
        // Just wait for the fence
        fence->enqueue_on_stream(s);
      }
      // A useful debugging macro
#ifdef FORCE_GPU_STREAM_SYNCHRONIZE
      CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamSynchronize)(s->get_stream()));
#endif

      // Pop the finish event as the unique ID for this task for correlation later.
      Event finish_event = task->get_finish_event();
      if(cupti_api_initialized && (finish_event != Event::NO_EVENT)) {
        uint64_t id = 0;
        CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityPopExternalCorrelationId)(
            CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM2, &id));
        assert(id == finish_event.id);
      }

      // pop the CUDA context for this GPU back off
      gpu->pop_context();

      // cuda stream sanity check and clear cuda hook calls
      // we only check against the current_gpu_stream because it is impossible to launch
      // tasks onto other realm gpu streams
      if(Cuhook::enabled) {
        Cuhook::end_task(s, task->func_id);
      }

      ThreadLocal::current_gpu_stream = nullptr;
    }

    void *GPUContextManager::create_context(InternalTask *task) const
    {
      // push the CUDA context for this GPU onto this thread
      gpu->push_context();

      assert(ThreadLocal::current_gpu_stream == 0);
      GPUStream *s = gpu->get_next_task_stream();
      ThreadLocal::current_gpu_stream = s;
      assert(ThreadLocal::created_gpu_streams == nullptr);
      // internal tasks aren't allowed to wait on events, so any cuda synch
      //  calls inside the call must be blocking
      ThreadLocal::block_on_synchronize = true;

      return nullptr;
    }

    void GPUContextManager::destroy_context(InternalTask *task, void *context) const
    {
      GPUStream *s = ThreadLocal::current_gpu_stream;
      assert(context == nullptr);
      if(ThreadLocal::created_gpu_streams) {
        s->wait_on_streams(*ThreadLocal::created_gpu_streams);
        delete ThreadLocal::created_gpu_streams;
        ThreadLocal::created_gpu_streams = 0;
      }

      // we didn't use streams here, so synchronize the whole context
#if CUDA_VERSION >= 13000
      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxSynchronize)(gpu->context));
#else
      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxSynchronize)());
#endif
      ThreadLocal::block_on_synchronize = false;

      // pop the CUDA context for this GPU back off
      gpu->pop_context();
      ThreadLocal::current_gpu_stream = nullptr;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUProcessor

    GPUProcessor::GPUProcessor(RuntimeImpl *runtime_impl, GPU *_gpu, Processor _me,
                               Realm::CoreReservationSet &crs, size_t _stack_size)
      : LocalTaskProcessor(runtime_impl, _me, Processor::TOC_PROC)
      , gpu(_gpu)
    {
      Realm::CoreReservationParameters params;

      if(_gpu->info->has_numa_preference) {
        // Pick the first numa domain in the retrieved numa mask that is available
        // TODO: pass the mask directly to params instead of picking the first one
        const Realm::HardwareTopology *topology = crs.get_core_map();
        for(size_t numa_idx = 0; numa_idx < _gpu->info->MAX_NUMA_NODE_LEN; numa_idx++) {
          int numa_domain = 0;
          bool found_numa = false;
          for(size_t numa_offset = 0;
              numa_offset < sizeof(_gpu->info->numa_node_affinity[0]); numa_offset++) {
            numa_domain =
                numa_offset + numa_idx * sizeof(_gpu->info->numa_node_affinity[0]);
            if((_gpu->info->numa_node_affinity[numa_idx] & (1UL << numa_offset)) &&
               topology->numa_domain_has_processors(numa_domain)) {
              found_numa = true;
              break;
            }
          }
          if(found_numa) {
            params.set_numa_domain(numa_domain);
            break;
          }
        }
      }
      params.set_num_cores(1);
      params.set_alu_usage(params.CORE_USAGE_SHARED);
      params.set_fpu_usage(params.CORE_USAGE_SHARED);
      params.set_ldst_usage(params.CORE_USAGE_SHARED);
      params.set_max_stack_size(_stack_size);

      std::string name = stringbuilder() << "GPU proc " << _me;

      core_rsrv = new Realm::CoreReservation(name, crs, params);

      Realm::ThreadedTaskScheduler *sched = nullptr;

#ifdef REALM_USE_USER_THREADS_FOR_GPU
      sched = new Realm::UserThreadTaskScheduler(me, *core_rsrv);
#else
      sched = new Realm::KernelThreadTaskScheduler(me, *core_rsrv);
#endif
      sched->add_task_context(new GPUContextManager(_gpu, this));

      set_scheduler(sched);
    }

    GPUProcessor::~GPUProcessor(void) { delete core_rsrv; }

    GPUStream *GPU::find_stream(CUstream stream) const
    {
      for(std::vector<GPUStream *>::const_iterator it = task_streams.begin();
          it != task_streams.end(); it++)
        if((*it)->get_stream() == stream)
          return *it;
      return NULL;
    }

    bool GPU::can_access_peer(const GPU *peer) const
    {
      return (peer != NULL) &&
             (info->peers.find(peer->info->device) != info->peers.end());
    }

    GPUStream *GPU::get_null_task_stream(void) const
    {
      GPUStream *stream = ThreadLocal::current_gpu_stream;
      assert(stream != NULL);
      return stream;
    }

    GPUStream *GPU::get_next_task_stream(bool create)
    {
      if(create && !ThreadLocal::created_gpu_streams) {
        // First time we get asked to create, user our current stream
        ThreadLocal::created_gpu_streams = new std::set<GPUStream *>();
        assert(ThreadLocal::current_gpu_stream);
        ThreadLocal::created_gpu_streams->insert(ThreadLocal::current_gpu_stream);
        return ThreadLocal::current_gpu_stream;
      }
      unsigned index = next_task_stream.fetch_add(1) % task_streams.size();
      GPUStream *result = task_streams[index];
      if(create)
        ThreadLocal::created_gpu_streams->insert(result);
      return result;
    }

    GPUStream *GPU::get_next_d2d_stream()
    {
      unsigned d2d_stream_index =
          (next_d2d_stream.fetch_add(1) % module->config->cfg_d2d_streams);
      return device_to_device_streams[d2d_stream_index];
    }

    GPUStream *GPU::get_next_h2d_stream()
    {
      unsigned k = (next_h2d_stream.fetch_add(1) % hd_streams_per_dir);
      return host_to_device_streams[k];
    }

    GPUStream *GPU::get_next_d2h_stream()
    {
      unsigned k = (next_d2h_stream.fetch_add(1) % hd_streams_per_dir);
      return device_to_host_streams[k];
    }

    GPUStream *GPU::get_next_p2p_stream(int target_index)
    {
      const unsigned tgt = static_cast<unsigned>(target_index);
      unsigned k = (next_p2p_stream[tgt].fetch_add(1) % p2p_streams_per_peer);
      return peer_to_peer_streams[(tgt * p2p_streams_per_peer) + k];
    }

    static void launch_kernel(const Realm::Cuda::GPU::GPUFuncInfo &func_info,
                              void *params, size_t num_elems, GPUStream *stream)
    {
      unsigned int num_blocks = 0, num_threads = 0;
      void *args[] = {params};

      num_threads = std::min(static_cast<unsigned int>(func_info.occ_num_threads),
                             static_cast<unsigned int>(num_elems));
      num_blocks = std::min(
          static_cast<unsigned int>((num_elems + num_threads - 1) / num_threads),
          static_cast<unsigned int>(
              func_info.occ_num_blocks)); // Cap the grid based on the given volume

      CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchKernel)(func_info.func, num_blocks, 1, 1,
                                                 num_threads, 1, 1, 0,
                                                 stream->get_stream(), args, nullptr));
    }

    void GPU::launch_transpose_kernel(MemcpyTransposeInfo<size_t> &copy_info,
                                      size_t elem_size, GPUStream *stream)
    {
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);
      size_t num_elems = copy_info.extents[1] * copy_info.extents[2];
      assert((1ULL << log_elem_size) <= elem_size);

      GPUFuncInfo &func_info = transpose_kernels[log_elem_size];

      unsigned int num_blocks = 0, num_threads = 0;
      assert(copy_info.extents[0] <= CUDA_MAX_FIELD_BYTES);

      size_t chunks = copy_info.extents[0] / elem_size;
      copy_info.tile_size = static_cast<size_t>(
          static_cast<size_t>(std::sqrt(func_info.occ_num_threads) / chunks) * chunks);
      assert(copy_info.tile_size > 0); // see transpose_kernel_fits
      size_t shared_mem_bytes =
          (copy_info.tile_size * (copy_info.tile_size + 1)) * copy_info.extents[0];

      num_threads = copy_info.tile_size * copy_info.tile_size;
      num_blocks =
          std::min(static_cast<unsigned int>((num_elems + num_threads - 1) / num_threads),
                   static_cast<unsigned int>(func_info.occ_num_blocks));

      void *args[] = {&copy_info};
      CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchKernel)(func_info.func, num_blocks, 1, 1,
                                                 num_threads, 1, 1, shared_mem_bytes,
                                                 stream->get_stream(), args, NULL));
    }

    bool GPU::transpose_kernel_fits(size_t row_bytes, size_t elem_size) const
    {
      // launch_transpose_kernel makes its square tiles a whole number of rows of
      // row_bytes / elem_size elements wide, and no wider than the square root of the
      // kernel's block size
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);
      const GPUFuncInfo &func_info = transpose_kernels[log_elem_size];
      const size_t chunks = row_bytes / elem_size;
      return (chunks > 0) &&
             (static_cast<size_t>(std::sqrt(func_info.occ_num_threads) / chunks) > 0);
    }

    void GPU::launch_indirect_copy_kernel(void *copy_info, size_t dim, size_t addr_size,
                                          size_t field_size, size_t volume,
                                          GPUStream *stream)
    {
      size_t log_addr_size = std::min(static_cast<size_t>(ctz(addr_size)),
                                      CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);
      size_t log_field_size = std::min(static_cast<size_t>(ctz(field_size)),
                                       CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);

      assert((1ULL << log_field_size) <= field_size);
      assert(dim <= CUDA_MAX_DIM);
      assert(dim >= 1);

      GPUFuncInfo &func_info =
          indirect_copy_kernels[dim - 1][log_addr_size][log_field_size];
      launch_kernel(func_info, copy_info, volume, stream);
    }

    void GPU::launch_batch_affine_fill_kernel(void *fill_info, size_t dim,
                                              size_t elem_size, size_t volume,
                                              GPUStream *stream)
    {
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);

      assert((1ULL << log_elem_size) == elem_size);
      assert(dim <= REALM_MAX_DIM);
      assert(dim >= 1);

      // TODO: probably replace this
      // with a better data-structure
      GPUFuncInfo &func_info = batch_fill_affine_kernels[dim - 1][log_elem_size];
      launch_kernel(func_info, fill_info, volume, stream);
    }

    void GPU::launch_batch_affine_kernel(void *copy_info, size_t dim, size_t elem_size,
                                         size_t volume, bool multifield_optimized,
                                         GPUStream *stream, uint64_t max_blocks)
    {
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);

      assert((1ULL << log_elem_size) == elem_size);
      assert(dim <= REALM_MAX_DIM);
      assert(dim >= 1);

      GPUFuncInfo func_info = multifield_optimized
                                  ? multi_batch_affine_kernels[dim - 1][log_elem_size]
                                  : batch_affine_kernels[dim - 1][log_elem_size];
      // The kernel loops over the copy, so reducing the grid still covers every element.
      if(max_blocks != 0) {
        func_info.occ_num_blocks =
            static_cast<int>(std::min<uint64_t>(func_info.occ_num_blocks, max_blocks));
      }
      launch_kernel(func_info, copy_info, volume, stream);
    }

    const GPU::CudaIpcMapping *GPU::find_ipc_mapping(Memory mem) const
    {
      for(const CudaIpcMapping &mapping : cudaipc_mappings) {
        if(mapping.mem == mem) {
          return &mapping;
        }
      }

      return nullptr;
    }
    bool GPU::register_reduction(
        ReductionOpID redop_id, CUfunction apply_excl, CUfunction apply_nonexcl,
        CUfunction fold_excl, CUfunction fold_nonexcl, CUfunction apply_excl_advanced,
        CUfunction apply_nonexcl_advanced, CUfunction fold_excl_advanced,
        CUfunction fold_nonexcl_advanced, CUfunction apply_excl_transpose,
        CUfunction apply_nonexcl_transpose, CUfunction fold_excl_transpose,
        CUfunction fold_nonexcl_transpose)
    {
      AutoLock<> al(alloc_mutex);
      return gpu_reduction_table
          .insert({redop_id,
                   {apply_excl, apply_nonexcl, fold_excl, fold_nonexcl,
                    apply_excl_advanced, apply_nonexcl_advanced, fold_excl_advanced,
                    fold_nonexcl_advanced, apply_excl_transpose, apply_nonexcl_transpose,
                    fold_excl_transpose, fold_nonexcl_transpose}})
          .second;
    }

    bool GPUProcessor::register_task(Processor::TaskFuncID func_id,
                                     CodeDescriptor &codedesc,
                                     const ByteArrayRef &user_data)
    {
      // see if we have a function pointer to register
      const FunctionPointerImplementation *fpi =
          codedesc.find_impl<FunctionPointerImplementation>();

      // if we don't have a function pointer implementation, see if we can make one
      if(fpi == nullptr) {
        for(CodeTranslator *const translator : get_runtime()->get_code_translators()) {
          if(!translator->can_translate<FunctionPointerImplementation>(codedesc)) {
            continue;
          }
          FunctionPointerImplementation *newfpi =
              translator->translate<FunctionPointerImplementation>(codedesc);
          if(newfpi) {
            log_taskreg.info() << "function pointer created: trans=" << translator->name
                               << " fnptr=" << (void *)(newfpi->fnptr);
            codedesc.add_implementation(newfpi);
            fpi = newfpi;
            break;
          }
        }
      }

      assert(fpi != 0);

      {
        RWLock::AutoWriterLock al(task_table_mutex);

        // first, make sure we haven't seen this task id before
        if(gpu_task_table.count(func_id) > 0) {
          log_taskreg.fatal() << "duplicate task registration: proc=" << me
                              << " func=" << func_id;
          return false;
        }

        GPUTaskTableEntry &tte = gpu_task_table[func_id];

        // figure out what type of function we have
        if(codedesc.type() == TypeConv::from_cpp_type<Processor::TaskFuncPtr>()) {
          tte.fnptr = (Processor::TaskFuncPtr)(fpi->fnptr);
          tte.stream_aware_fnptr = 0;
        } else if(codedesc.type() ==
                  TypeConv::from_cpp_type<Cuda::StreamAwareTaskFuncPtr>()) {
          tte.fnptr = 0;
          tte.stream_aware_fnptr = (Cuda::StreamAwareTaskFuncPtr)(fpi->fnptr);
        } else {
          log_taskreg.fatal() << "attempt to register a task function of improper type: "
                              << codedesc.type();
          assert(0);
        }
        // figure out what type of function we have
        if(codedesc.type() == TypeConv::from_cpp_type<Processor::TaskFuncPtr>()) {
          tte.fnptr = (Processor::TaskFuncPtr)(fpi->fnptr);
          tte.stream_aware_fnptr = 0;
        } else if(codedesc.type() ==
                  TypeConv::from_cpp_type<Cuda::StreamAwareTaskFuncPtr>()) {
          tte.fnptr = 0;
          tte.stream_aware_fnptr = (Cuda::StreamAwareTaskFuncPtr)(fpi->fnptr);
        } else {
          log_taskreg.fatal() << "attempt to register a task function of improper type: "
                              << codedesc.type();
          assert(0);
        }

        tte.user_data = user_data;
      }

      log_taskreg.info() << "task " << func_id << " registered on " << me << ": "
                         << codedesc;

      return true;
    }

    void GPUProcessor::execute_task(Processor::TaskFuncID func_id,
                                    const ByteArrayRef &task_args)
    {
      const GPUTaskTableEntry *tte = nullptr;
      if(func_id == Processor::TASK_ID_PROCESSOR_NOP) {
        return;
      }

      {
        RWLock::AutoReaderLock al(task_table_mutex);

        std::map<Processor::TaskFuncID, GPUTaskTableEntry>::const_iterator it =
            gpu_task_table.find(func_id);
        if(it == gpu_task_table.end()) {
          log_taskreg.fatal() << "task " << func_id << " not registered on " << me;
          assert(0);
        }
        tte = &it->second;
      }

      if(tte->stream_aware_fnptr) {
        // shouldn't be here without a valid stream
        assert(ThreadLocal::current_gpu_stream != nullptr);
        CUstream stream = ThreadLocal::current_gpu_stream->get_stream();

        log_taskreg.debug() << "task " << func_id << " executing on " << me << ": "
                            << ((void *)(tte->stream_aware_fnptr)) << " (stream aware)";

        (tte->stream_aware_fnptr)(task_args.base(), task_args.size(),
                                  tte->user_data.base(), tte->user_data.size(), me,
                                  stream);
      } else {
        assert(tte->fnptr != nullptr);
        log_taskreg.debug() << "task " << func_id << " executing on " << me << ": "
                            << ((void *)(tte->fnptr));

        (tte->fnptr)(task_args.base(), task_args.size(), tte->user_data.base(),
                     tte->user_data.size(), me);
      }
    }

    void GPUProcessor::shutdown(void)
    {
      log_gpu.info("shutting down");

      // shut down threads/scheduler
      LocalTaskProcessor::shutdown();
    }

    GPUWorker::GPUWorker(void)
      : BackgroundWorkItem("gpu worker")
      , condvar(lock)
      , core_rsrv(0)
      , worker_thread(0)
      , thread_sleeping(false)
      , worker_shutdown_requested(false)
    {}

    GPUWorker::~GPUWorker(void)
    {
      // shutdown should have already been called
      assert(worker_thread == 0);
    }

    void GPUWorker::start_background_thread(Realm::CoreReservationSet &crs,
                                            size_t stack_size)
    {
      // shouldn't be doing this if we've registered as a background work item
      assert(manager == 0);

      core_rsrv = new Realm::CoreReservation("GPU worker thread", crs,
                                             Realm::CoreReservationParameters());

      Realm::ThreadLaunchParameters tlp;

      worker_thread =
          Realm::Thread::create_kernel_thread<GPUWorker, &GPUWorker::thread_main>(
              this, tlp, *core_rsrv, 0);
    }

    void GPUWorker::shutdown_background_thread(void)
    {
      {
        AutoLock<> al(lock);
        worker_shutdown_requested.store(true);
        if(thread_sleeping) {
          thread_sleeping = false;
          condvar.broadcast();
        }
      }

      worker_thread->join();
      delete worker_thread;
      worker_thread = 0;

      delete core_rsrv;
      core_rsrv = 0;
    }

    void GPUWorker::add_stream(GPUStream *stream)
    {
      bool was_empty = false;
      {
        AutoLock<> al(lock);

#ifdef DEBUG_REALM
        // insist that the caller de-duplicate these
        for(ActiveStreamQueue::iterator it = active_streams.begin();
            it != active_streams.end(); ++it)
          assert(*it != stream);
#endif
        was_empty = active_streams.empty();
        active_streams.push_back(stream);

        if(thread_sleeping) {
          thread_sleeping = false;
          condvar.broadcast();
        }
      }

      // if we're a background work item, request attention if needed
      if(was_empty && (manager != 0))
        make_active();
    }

    bool GPUWorker::do_work(TimeLimit work_until)
    {
      // pop the first stream off the list and immediately become re-active
      //  if more streams remain
      GPUStream *stream = 0;
      bool still_not_empty = false;
      {
        AutoLock<> al(lock);

        assert(!active_streams.empty());
        stream = active_streams.front();
        active_streams.pop_front();
        still_not_empty = !active_streams.empty();
      }
      if(still_not_empty) {
        make_active();
      }

      // do work for the stream we popped, paying attention to the cutoff
      //  time
      bool was_empty = false;
      if(stream->reap_events(work_until)) {
        AutoLock<> al(lock);

        was_empty = active_streams.empty();
        active_streams.push_back(stream);
      }
      // note that we can need requeueing even if we called make_active above!
      return was_empty;
    }

    bool GPUWorker::process_streams(bool sleep_on_empty)
    {
      GPUStream *cur_stream = 0;
      GPUStream *first_stream = 0;
      bool requeue_stream = false;

      while(true) {
        // grab the front stream in the list
        {
          AutoLock<> al(lock);

          // if we didn't finish work on the stream from the previous
          //  iteration, add it back to the end
          if(requeue_stream)
            active_streams.push_back(cur_stream);

          while(active_streams.empty()) {
            // sleep only if this was the first attempt to get a stream
            if(sleep_on_empty && (first_stream == 0) &&
               !worker_shutdown_requested.load()) {
              thread_sleeping = true;
              condvar.wait();
            } else
              return false;
          }

          cur_stream = active_streams.front();
          // did we wrap around?  if so, stop for now
          if(cur_stream == first_stream)
            return true;

          active_streams.pop_front();
          if(!first_stream)
            first_stream = cur_stream;
        }

        // and do some work for it
        requeue_stream = false;

        //  reap_events report whether any kind of work
        //  remains, so we have to be careful to avoid double-requeueing -
        //  if the first call returns false, we can't try the second one
        //  because we may be doing (or failing to do and then requeuing)
        //  somebody else's work
        if(!cur_stream->reap_events(TimeLimit()))
          continue;

        // if we fall all the way through, the queues never went empty at
        //  any time, so it's up to us to requeue
        requeue_stream = true;
      }
    }

    void GPUWorker::thread_main(void)
    {
      // TODO: consider busy-waiting in some cases to reduce latency?
      while(!worker_shutdown_requested.load()) {
        bool work_left = process_streams(true);

        // if there was work left, yield our thread for now to avoid a tight spin loop
        // TODO: enqueue a callback so we can go to sleep and wake up sooner than a kernel
        //  timeslice?
        if(work_left)
          Realm::Thread::yield();
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class BlockingCompletionNotification

    class BlockingCompletionNotification : public GPUCompletionNotification {
    public:
      BlockingCompletionNotification(void);
      virtual ~BlockingCompletionNotification(void);

      virtual void request_completed(void);

      virtual void wait(void);

    public:
      atomic<bool> completed;
    };

    BlockingCompletionNotification::BlockingCompletionNotification(void)
      : completed(false)
    {}

    BlockingCompletionNotification::~BlockingCompletionNotification(void) {}

    void BlockingCompletionNotification::request_completed(void)
    {
      // no condition variable needed - the waiter is spinning
      completed.store(true);
    }

    void BlockingCompletionNotification::wait(void)
    {
      // blocking completion is horrible and should die as soon as possible
      // in the mean time, we need to assist with background work to avoid
      //  the risk of deadlock
      // note that this means you can get NESTED blocking completion
      //  notifications, which is just one of the ways this is horrible
      BackgroundWorkManager::Worker worker;

      worker.set_manager(&(get_runtime()->bgwork));

      while(!completed.load())
        worker.do_work(-1 /* as long as it takes */, &completed /* until this is set */);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUFBMemory

    GPUFBMemory::GPUFBMemory(RuntimeImpl *_runtime_impl, Memory _me, GPU *_gpu,
                             CUdeviceptr _base, size_t _size)
      : LocalManagedMemory(_runtime_impl, _me, _size, MKIND_GPUFB, 512,
                           Memory::GPU_FB_MEM, 0)
      , gpu(_gpu)
      , base(_base)
    {
      // mark what context we belong to
      add_module_specific(new CudaDeviceMemoryInfo(gpu->context));

      // advertise for potential gpudirect support
      local_segment.assign(NetworkSegmentInfo::CudaDeviceMem,
                           reinterpret_cast<void *>(base), size,
                           reinterpret_cast<uintptr_t>(gpu));
      segment = &local_segment;
    }

    GPUFBMemory::~GPUFBMemory(void) {}

    // these work, but they are SLOW
    void GPUFBMemory::get_bytes(off_t offset, void *dst, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpyDtoH)(
            dst, reinterpret_cast<CUdeviceptr>(base + offset), size));
      }
    }

    void GPUFBMemory::put_bytes(off_t offset, const void *src, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpyHtoD)(
            reinterpret_cast<CUdeviceptr>(base + offset), src, size));
      }
    }

    void *GPUFBMemory::get_direct_ptr(off_t offset, size_t size)
    {
      return (void *)(base + offset);
    }

    // GPUFBMemory supports ExternalCudaMemoryResource and
    //  ExternalCudaArrayResource
    bool GPUFBMemory::attempt_register_external_resource(RegionInstanceImpl *inst,
                                                         size_t &inst_offset)
    {
      switch(inst->metadata.ext_resource->get_type_id()) {
      case REALM_HASH_TOKEN(Realm::ExternalCudaMemoryResource):
      {
        ExternalCudaMemoryResource *res =
            static_cast<ExternalCudaMemoryResource *>(inst->metadata.ext_resource);
        // automatic success
        inst_offset = res->base - base; // offset relative to our base
        return true;
      }
      case REALM_HASH_TOKEN(Realm::ExternalCudaArrayResource):
      {
        ExternalCudaArrayResource *res =
            static_cast<ExternalCudaArrayResource *>(inst->metadata.ext_resource);
        // automatic success
        inst_offset = 0;
        inst->metadata.add_mem_specific(new MemSpecificCudaArray(res->array));
        return true;
      }
      default:
        break;
      }

      return false;
    }

    void GPUFBMemory::unregister_external_resource(RegionInstanceImpl *inst)
    {
      // TODO: clean up surface/texture objects
      MemSpecificCudaArray *ms = inst->metadata.find_mem_specific<MemSpecificCudaArray>();
      if(ms) {
        ms->array = 0;
      }
    }

    // for re-registration purposes, generate an ExternalInstanceResource *
    //  (if possible) for a given instance, or a subset of one
    ExternalInstanceResource *
    GPUFBMemory::generate_resource_info(RegionInstanceImpl *inst,
                                        const IndexSpaceGeneric *subspace,
                                        span<const FieldID> fields, bool read_only)
    {
      // compute the bounds of the instance relative to our base
      assert(inst->metadata.is_valid() &&
             "instance metadata must be valid before accesses are performed");
      assert(inst->metadata.layout);
      InstanceLayoutGeneric *ilg = inst->metadata.layout;
      uintptr_t rel_base, extent;
      if(subspace == 0) {
        // want full instance
        rel_base = 0;
        extent = ilg->bytes_used;
      } else {
        assert(!fields.empty());
        uintptr_t limit;
        for(size_t i = 0; i < fields.size(); i++) {
          uintptr_t f_base, f_limit;
          if(!subspace->impl->compute_affine_bounds(ilg, fields[i], f_base, f_limit))
            return 0;
          if(i == 0) {
            rel_base = f_base;
            limit = f_limit;
          } else {
            rel_base = std::min(rel_base, f_base);
            limit = std::max(limit, f_limit);
          }
        }
        extent = limit - rel_base;
      }

      uintptr_t abs_base = (this->base + inst->metadata.inst_offset + rel_base);

      return new ExternalCudaMemoryResource(gpu->info->index, abs_base, extent,
                                            read_only);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUDynamicMemory

    GPUDynamicFBMemory::GPUDynamicFBMemory(RuntimeImpl *_runtime_impl, Memory _me,
                                           GPU *_gpu, size_t _max_size)
      : MemoryImpl(_runtime_impl, _me, _max_size, MKIND_GPUFB, Memory::GPU_DYNAMIC_MEM, 0)
      , gpu(_gpu)
      , cur_size(0)
    {
      // mark what context we belong to
      add_module_specific(new CudaDeviceMemoryInfo(gpu->context));

      // advertise for potential (on-demand) gpudirect support
      local_segment.assign(NetworkSegmentInfo::CudaDeviceMem, 0 /*base*/, 0 /*size*/,
                           reinterpret_cast<uintptr_t>(gpu),
                           NetworkSegmentInfo::OptionFlags::OnDemandRegistration);
      segment = &local_segment;
    }

    GPUDynamicFBMemory::~GPUDynamicFBMemory(void) { cleanup(); }

    void GPUDynamicFBMemory::cleanup(void)
    {
      AutoLock<> al(mutex);
      if(alloc_bases.empty())
        return;
      // free any remaining allocations
      AutoGPUContext agc(gpu);
      for(std::map<RegionInstance, std::pair<CUdeviceptr, size_t>>::const_iterator it =
              alloc_bases.begin();
          it != alloc_bases.end(); ++it)
        if(it->second.first)
          CHECK_CU(CUDA_DRIVER_FNPTR(cuMemFree)(it->second.first));
      alloc_bases.clear();
    }

    MemoryImpl::AllocationResult
    GPUDynamicFBMemory::allocate_storage_immediate(RegionInstanceImpl *inst,
                                                   bool need_alloc_result, bool poisoned,
                                                   TimeLimit work_until)
    {
      // poisoned allocations are cancellled
      if(poisoned) {
        inst->notify_allocation(ALLOC_CANCELLED, RegionInstanceImpl::INSTOFFSET_FAILED,
                                work_until);
        return ALLOC_CANCELLED;
      }

      // attempt cuMemAlloc, except for bytes=0 allocations
      size_t bytes = inst->metadata.layout->bytes_used;
      CUdeviceptr base = 0;
      if(bytes > 0) {
        // before we attempt an allocation with cuda, make sure we're not
        //  going over our usage limit
        bool limit_ok;
        size_t cur_snapshot;
        {
          AutoLock<> al(mutex);
          cur_snapshot = cur_size;
          if((cur_size + bytes) <= size) {
            cur_size += bytes;
            limit_ok = true;
          } else
            limit_ok = false;
        }

        if(!limit_ok) {
          log_gpu.warning() << "dynamic allocation limit reached: mem=" << me
                            << " cur_size=" << cur_snapshot << " bytes=" << bytes
                            << " limit=" << size;
          inst->notify_allocation(ALLOC_INSTANT_FAILURE,
                                  RegionInstanceImpl::INSTOFFSET_FAILED, work_until);
          return ALLOC_INSTANT_FAILURE;
        }

        CUresult ret = CUDA_SUCCESS;
        {
          AutoGPUContext agc(gpu);
          // TODO: handle large alignments?
          ret = CUDA_DRIVER_FNPTR(cuMemAlloc)(&base, bytes);
          if((ret != CUDA_SUCCESS) && (ret != CUDA_ERROR_OUT_OF_MEMORY)) {
            REPORT_CU_ERROR(Logger::LEVEL_FATAL, "cuMemAlloc", ret);
            abort();
          }
        }
        if(ret == CUDA_ERROR_OUT_OF_MEMORY) {
          log_gpu.warning() << "out of memory in cuMemAlloc: bytes=" << bytes;
          inst->notify_allocation(ALLOC_INSTANT_FAILURE,
                                  RegionInstanceImpl::INSTOFFSET_FAILED, work_until);
          return ALLOC_INSTANT_FAILURE;
        }
      }

      // insert entry into our alloc_bases map
      {
        AutoLock<> al(mutex);
        alloc_bases[inst->me] = std::make_pair(base, bytes);
      }

      inst->notify_allocation(ALLOC_INSTANT_SUCCESS, base, work_until);
      return ALLOC_INSTANT_SUCCESS;
    }

    void GPUDynamicFBMemory::release_storage_immediate(RegionInstanceImpl *inst,
                                                       bool poisoned,
                                                       TimeLimit work_until)
    {
      // ignore poisoned releases
      if(poisoned)
        return;

      // for external instances, all we have to do is ack the destruction
      if(inst->metadata.ext_resource != 0) {
        unregister_external_resource(inst);
        inst->notify_deallocation();
        return;
      }

      CUdeviceptr base;
      {
        AutoLock<> al(mutex);
        std::map<RegionInstance, std::pair<CUdeviceptr, size_t>>::iterator it =
            alloc_bases.find(inst->me);
        if(it == alloc_bases.end()) {
          log_gpu.fatal() << "attempt to release unknown instance: inst=" << inst->me;
          abort();
        }
        base = it->second.first;
        assert(cur_size >= it->second.second);
        cur_size -= it->second.second;
        alloc_bases.erase(it);
      }

      if(base != 0) {
        AutoGPUContext agc(gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemFree)(base));
      }

      inst->notify_deallocation();
    }

    // these work, but they are SLOW
    void GPUDynamicFBMemory::get_bytes(off_t offset, void *dst, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpyDtoH)(dst, CUdeviceptr(offset), size));
      }
    }

    void GPUDynamicFBMemory::put_bytes(off_t offset, const void *src, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpyHtoD)(CUdeviceptr(offset), src, size));
      }
    }

    void *GPUDynamicFBMemory::get_direct_ptr(off_t offset, size_t size)
    {
      // offset 'is' the pointer for instances in this memory
      return reinterpret_cast<void *>(offset);
    }

    // GPUFBMemory supports ExternalCudaMemoryResource and
    //  ExternalCudaArrayResource
    bool GPUDynamicFBMemory::attempt_register_external_resource(RegionInstanceImpl *inst,
                                                                size_t &inst_offset)
    {
      {
        ExternalCudaMemoryResource *res =
            dynamic_cast<ExternalCudaMemoryResource *>(inst->metadata.ext_resource);
        if(res) {
          // automatic success
          inst_offset = res->base; // "offsets" are absolute in dynamic fbmem
          return true;
        }
      }

      {
        ExternalCudaArrayResource *res =
            dynamic_cast<ExternalCudaArrayResource *>(inst->metadata.ext_resource);
        if(res) {
          // automatic success
          inst_offset = 0;
          CUarray array = reinterpret_cast<CUarray>(res->array);
          inst->metadata.add_mem_specific(new MemSpecificCudaArray(array));
          return true;
        }
      }

      // not a kind we recognize
      return false;
    }

    void GPUDynamicFBMemory::unregister_external_resource(RegionInstanceImpl *inst)
    {
      // TODO: clean up surface/texture objects
      MemSpecificCudaArray *ms = inst->metadata.find_mem_specific<MemSpecificCudaArray>();
      if(ms) {
        ms->array = 0;
      }
    }

    // for re-registration purposes, generate an ExternalInstanceResource *
    //  (if possible) for a given instance, or a subset of one
    ExternalInstanceResource *
    GPUDynamicFBMemory::generate_resource_info(RegionInstanceImpl *inst,
                                               const IndexSpaceGeneric *subspace,
                                               span<const FieldID> fields, bool read_only)
    {
      // compute the bounds of the instance relative to our base
      assert(inst->metadata.is_valid() &&
             "instance metadata must be valid before accesses are performed");
      assert(inst->metadata.layout);
      InstanceLayoutGeneric *ilg = inst->metadata.layout;
      uintptr_t rel_base, extent;
      if(subspace == 0) {
        // want full instance
        rel_base = 0;
        extent = ilg->bytes_used;
      } else {
        assert(!fields.empty());
        uintptr_t limit;
        for(size_t i = 0; i < fields.size(); i++) {
          uintptr_t f_base, f_limit;
          if(!subspace->impl->compute_affine_bounds(ilg, fields[i], f_base, f_limit))
            return 0;
          if(i == 0) {
            rel_base = f_base;
            limit = f_limit;
          } else {
            rel_base = std::min(rel_base, f_base);
            limit = std::max(limit, f_limit);
          }
        }
        extent = limit - rel_base;
      }

      uintptr_t abs_base = (inst->metadata.inst_offset + rel_base);

      return new ExternalCudaMemoryResource(gpu->info->index, abs_base, extent,
                                            read_only);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUZCMemory

    GPUZCMemory::GPUZCMemory(RuntimeImpl *_runtime_impl, GPU *gpu, Memory _me,
                             CUdeviceptr _gpu_base, void *_cpu_base, size_t _size,
                             MemoryKind _kind, Memory::Kind _lowlevel_kind)
      : LocalManagedMemory(_runtime_impl, _me, _size, _kind, 256, _lowlevel_kind, 0)
      , gpu_base(_gpu_base)
      , cpu_base((char *)_cpu_base)
    {
      add_module_specific(new CudaDeviceMemoryInfo(gpu->context));
      // advertise ourselves as a host or managed memory, as appropriate
      NetworkSegmentInfo::MemoryType mtype;
      if(_kind == MemoryImpl::MKIND_MANAGED)
        mtype = NetworkSegmentInfo::CudaManagedMem;
      else
        mtype = NetworkSegmentInfo::HostMem;
      local_segment.assign(mtype, cpu_base, size);
      segment = &local_segment;
    }

    GPUZCMemory::~GPUZCMemory(void) {}

    void GPUZCMemory::get_bytes(off_t offset, void *dst, size_t size)
    {
      memcpy(dst, cpu_base + offset, size);
    }

    void GPUZCMemory::put_bytes(off_t offset, const void *src, size_t size)
    {
      memcpy(cpu_base + offset, src, size);
    }

    void *GPUZCMemory::get_direct_ptr(off_t offset, size_t size)
    {
      return (cpu_base + offset);
    }

    // GPUZCMemory supports ExternalCudaPinnedHostResource
    bool GPUZCMemory::attempt_register_external_resource(RegionInstanceImpl *inst,
                                                         size_t &inst_offset)
    {
      {
        ExternalCudaPinnedHostResource *res =
            dynamic_cast<ExternalCudaPinnedHostResource *>(inst->metadata.ext_resource);
        if(res) {
          // automatic success - offset relative to our base
          inst_offset = res->base - reinterpret_cast<uintptr_t>(cpu_base);
          return true;
        }
      }

      // not a kind we recognize
      return false;
    }

    void GPUZCMemory::unregister_external_resource(RegionInstanceImpl *inst)
    {
      // nothing actually to clean up
    }

    // for re-registration purposes, generate an ExternalInstanceResource *
    //  (if possible) for a given instance, or a subset of one
    ExternalInstanceResource *
    GPUZCMemory::generate_resource_info(RegionInstanceImpl *inst,
                                        const IndexSpaceGeneric *subspace,
                                        span<const FieldID> fields, bool read_only)
    {
      // compute the bounds of the instance relative to our base
      assert(inst->metadata.is_valid() &&
             "instance metadata must be valid before accesses are performed");
      assert(inst->metadata.layout);
      InstanceLayoutGeneric *ilg = inst->metadata.layout;
      uintptr_t rel_base, extent;
      if(subspace == 0) {
        // want full instance
        rel_base = 0;
        extent = ilg->bytes_used;
      } else {
        assert(!fields.empty());
        uintptr_t limit;
        for(size_t i = 0; i < fields.size(); i++) {
          uintptr_t f_base, f_limit;
          if(!subspace->impl->compute_affine_bounds(ilg, fields[i], f_base, f_limit))
            return 0;
          if(i == 0) {
            rel_base = f_base;
            limit = f_limit;
          } else {
            rel_base = std::min(rel_base, f_base);
            limit = std::max(limit, f_limit);
          }
        }
        extent = limit - rel_base;
      }

      void *mem_base = (this->cpu_base + inst->metadata.inst_offset + rel_base);

      return new ExternalCudaPinnedHostResource(reinterpret_cast<uintptr_t>(mem_base),
                                                extent, read_only);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUFBIBMemory

    GPUFBIBMemory::GPUFBIBMemory(RuntimeImpl *_runtime_impl, Memory _me, GPU *_gpu,
                                 CUdeviceptr _base, size_t _size)
      : IBMemory(_runtime_impl, _me, _size, MKIND_GPUFB, Memory::GPU_FB_MEM,
                 reinterpret_cast<void *>(_base), 0)
      , gpu(_gpu)
      , base(_base)
    {
      add_module_specific(new CudaDeviceMemoryInfo(gpu->context));
      // advertise for potential gpudirect support
      local_segment.assign(NetworkSegmentInfo::CudaDeviceMem,
                           reinterpret_cast<void *>(_base), _size,
                           reinterpret_cast<uintptr_t>(_gpu));
      segment = &local_segment;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPU

    GPU::GPU(CudaModule *_module, GPUInfo *_info, GPUWorker *_worker, CUcontext _context)
      : ctxsync(this, _context, get_runtime()->core_reservation_set(),
                _module->config->cfg_max_ctxsync_threads)
      , module(_module)
      , info(_info)
      , worker(_worker)
      , context(_context)
    {
      push_context();

      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxGetStreamPriorityRange)(&least_stream_priority,
                                                              &greatest_stream_priority));

      event_pool.init_pool();

      hd_streams_per_dir = std::max(1u, module->config->cfg_hd_streams);
      host_to_device_streams.resize(hd_streams_per_dir, nullptr);
      device_to_host_streams.resize(hd_streams_per_dir, nullptr);
      for(unsigned k = 0; k < hd_streams_per_dir; k++) {
        host_to_device_streams[k] =
            new GPUStream(this, worker, module->config->cfg_dma_stream_priority);
        device_to_host_streams[k] =
            new GPUStream(this, worker, module->config->cfg_dma_stream_priority);
      }

      if(module->config->cfg_host_copy_blocks_per_sm != 0) {
        int num_sms = 0;
        CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
            &num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, info->device));
        host_copy_max_blocks =
            static_cast<uint64_t>(module->config->cfg_host_copy_blocks_per_sm) * num_sms;
      }

      CHECK_CU(CUDA_DRIVER_FNPTR(cuModuleLoadDataEx)(&device_module, realm_fatbin, 0,
                                                     NULL, NULL));
      for(unsigned int log_bit_sz = 0; log_bit_sz < CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES;
          log_bit_sz++) {
        const unsigned int bit_sz = 8U << log_bit_sz;
        GPUFuncInfo func_info;
        char name[30];
        std::snprintf(name, sizeof(name), "memcpy_transpose%u", bit_sz);
        CHECK_CU(
            CUDA_DRIVER_FNPTR(cuModuleGetFunction)(&func_info.func, device_module, name));

        auto blocksize_to_sharedmem = [](int block_size) -> size_t {
          int tile_size = sqrt(block_size);
          return static_cast<size_t>(tile_size * (tile_size + 1) * CUDA_MAX_FIELD_BYTES);
        };

        CHECK_CU(CUDA_DRIVER_FNPTR(cuOccupancyMaxPotentialBlockSize)(
            &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func,
            blocksize_to_sharedmem, 0, 0));

        transpose_kernels[log_bit_sz] = func_info;

        for(unsigned int d = 1; d <= CUDA_MAX_DIM; d++) {
          std::snprintf(name, sizeof(name), "memcpy_affine_batch%uD_%u", d, bit_sz);
          CHECK_CU(CUDA_DRIVER_FNPTR(cuModuleGetFunction)(&func_info.func, device_module,
                                                          name));
          // Here, we don't have a constraint on the block size, so allow
          // the driver to decide the best combination we can launch
          CHECK_CU(CUDA_DRIVER_FNPTR(cuOccupancyMaxPotentialBlockSize)(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0, 0,
              0));
          batch_affine_kernels[d - 1][log_bit_sz] = func_info;

          std::snprintf(name, sizeof(name), "multi_affine_batch%uD_%u", d, bit_sz);
          CHECK_CU(CUDA_DRIVER_FNPTR(cuModuleGetFunction)(&func_info.func, device_module,
                                                          name));

          CHECK_CU(CUDA_DRIVER_FNPTR(cuOccupancyMaxPotentialBlockSize)(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0, 0,
              0));
          multi_batch_affine_kernels[d - 1][log_bit_sz] = func_info;

          std::snprintf(name, sizeof(name), "fill_affine_large%uD_%u", d, bit_sz);
          CHECK_CU(CUDA_DRIVER_FNPTR(cuModuleGetFunction)(&func_info.func, device_module,
                                                          name));
          // Here, we don't have a constraint on the block size, so allow
          // the driver to decide the best combination we can launch
          CHECK_CU(CUDA_DRIVER_FNPTR(cuOccupancyMaxPotentialBlockSize)(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0, 0,
              0));
          fill_affine_large_kernels[d - 1][log_bit_sz] = func_info;

          std::snprintf(name, sizeof(name), "fill_affine_batch%uD_%u", d, bit_sz);
          CHECK_CU(CUDA_DRIVER_FNPTR(cuModuleGetFunction)(&func_info.func, device_module,
                                                          name));
          // Here, we don't have a constraint on the block size, so allow
          // the driver to decide the best combination we can launch
          CHECK_CU(CUDA_DRIVER_FNPTR(cuOccupancyMaxPotentialBlockSize)(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0, 0,
              0));
          batch_fill_affine_kernels[d - 1][log_bit_sz] = func_info;

          for(unsigned int log_addr_bit_sz = 2; log_addr_bit_sz < 4; log_addr_bit_sz++) {
            const unsigned int addr_bit_sz = 8U << log_addr_bit_sz;
            std::snprintf(name, sizeof(name), "memcpy_indirect%uD_%u%u", d, bit_sz,
                          addr_bit_sz);

            CHECK_CU(CUDA_DRIVER_FNPTR(cuModuleGetFunction)(&func_info.func,
                                                            device_module, name));

            CHECK_CU(CUDA_DRIVER_FNPTR(cuOccupancyMaxPotentialBlockSize)(
                &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0,
                0, 0));

            indirect_copy_kernels[d - 1][log_addr_bit_sz][log_bit_sz] = func_info;
          }
        }
      }

      device_to_device_streams.resize(module->config->cfg_d2d_streams, 0);
      for(unsigned i = 0; i < module->config->cfg_d2d_streams; i++) {
        device_to_device_streams[i] =
            new GPUStream(this, worker, module->config->cfg_dma_stream_priority);
      }

      // Create peer_to_peer streams for all our known devices.  This isolates the DMA
      // requests for each GPU from one another; cfg_p2p_streams of them per peer also
      // lets concurrent copies to the SAME peer overlap rather than serialising behind
      // whatever is already queued.  Clamped to >=1 so the round-robin modulo in
      // get_next_p2p_stream cannot divide by zero.
      p2p_streams_per_peer = std::max(1u, module->config->cfg_p2p_streams);
      peer_to_peer_streams.resize(module->gpu_info.size() * p2p_streams_per_peer,
                                  nullptr);
      next_p2p_stream.resize(module->gpu_info.size(), atomic<unsigned>(0));
      for(const GPUInfo *gpu_info : module->gpu_info) {
        if(gpu_info->index != info->index) {
          for(unsigned k = 0; k < p2p_streams_per_peer; k++) {
            peer_to_peer_streams[(gpu_info->index * p2p_streams_per_peer) + k] =
                new GPUStream(this, worker, module->config->cfg_dma_stream_priority);
          }
        }
      }

      task_streams.resize(module->config->cfg_task_streams);
      for(size_t i = 0; i < task_streams.size(); i++) {
        task_streams[i] = new GPUStream(this, worker);
      }

      pop_context();

#ifdef REALM_USE_CUDART_HIJACK
      // now hook into the cuda runtime fatbin/etc. registration path
      GlobalRegistrations::add_gpu_context(this);
#endif
    }

    GPU::~GPU(void)
    {
      push_context();

      // Free up all the allocations for this GPU
      allocations.clear();

      event_pool.empty_pool();

      // destroy streams
      delete_container_contents(host_to_device_streams);
      delete_container_contents(device_to_host_streams);

      delete_container_contents(device_to_device_streams);

      delete_container_contents(peer_to_peer_streams);
      for(auto &peer : cudaipc_streams)
        delete_container_contents(peer.second.streams);
      delete_container_contents(task_streams);

      if(fb_dmem) {
        fb_dmem->cleanup();
      }

      ctxsync.shutdown_threads();

#if CUDA_VERSION >= 13000
      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxSynchronize)(context));
#else
      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxSynchronize)());
#endif

      pop_context();

      CHECK_CU(CUDA_DRIVER_FNPTR(cuDevicePrimaryCtxRelease)(info->device));
    }

    void GPU::push_context(void)
    {
      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxPushCurrent)(context));
    }

    void GPU::pop_context(void)
    {
      // the context we pop had better be ours...
      CUcontext popped;
      CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxPopCurrent)(&popped));
      assert(popped == context);
    }

    GPUAllocation &GPU::add_allocation(GPUAllocation &&alloc)
    {
      AutoLock<> al(alloc_mutex);
      assert(((!!alloc) && (alloc.get_dptr() != 0)) && "Given allocation is not valid!");
      return allocations.emplace(std::make_pair(alloc.get_dptr(), std::move(alloc)))
          .first->second;
    }

    void GPU::create_processor(RuntimeImpl *runtime, size_t stack_size)
    {
      Processor p = runtime->next_local_processor_id();
      proc =
          new GPUProcessor(runtime, this, p, runtime->core_reservation_set(), stack_size);
      runtime->add_processor(proc);

      // this processor is able to access its own FB and the ZC mem (if any)
      if(fbmem) {
        Machine::ProcessorMemoryAffinity pma;
        pma.p = p;
        pma.m = fbmem->me;
        pma.bandwidth = info->logical_peer_bandwidth[info->index];
        pma.latency = info->logical_peer_latency[info->index];
        runtime->add_proc_mem_affinity(pma);
      }

      if(fb_dmem) {
        Machine::ProcessorMemoryAffinity pma;
        pma.p = p;
        pma.m = fb_dmem->me;
        pma.bandwidth = info->logical_peer_bandwidth[info->index];
        pma.latency = info->logical_peer_latency[info->index];
        runtime->add_proc_mem_affinity(pma);
      }

      for(std::set<Memory>::const_iterator it = pinned_sysmems.begin();
          it != pinned_sysmems.end(); ++it) {
        // no processor affinity to IB memories
        if(!ID(*it).is_memory())
          continue;

        Machine::ProcessorMemoryAffinity pma;
        pma.p = p;
        pma.m = *it;
        pma.bandwidth = std::max(info->c2c_bandwidth, info->pci_bandwidth);
        pma.latency = 200; // "bad"
        runtime->add_proc_mem_affinity(pma);
      }

      for(std::set<Memory>::const_iterator it = managed_mems.begin();
          it != managed_mems.end(); ++it) {
        // no processor affinity to IB memories
        if(!ID(*it).is_memory())
          continue;

        Machine::ProcessorMemoryAffinity pma;
        pma.p = p;
        pma.m = *it;
        pma.bandwidth = info->pci_bandwidth; // Not quite correct, but be pessimistic here
        pma.latency = 300;                   // "worse" (pessimistically assume faults)
        runtime->add_proc_mem_affinity(pma);
      }

      // peer access
      for(size_t i = 0; i < module->gpus.size(); i++) {
        GPU *peer_gpu = module->gpus[i];
        // ignore ourselves
        if(peer_gpu == this)
          continue;

        // ignore gpus that we don't expect to be able to peer with
        if(info->peers.count(peer_gpu->info->index) == 0)
          continue;

        // ignore gpus with no fb
        if(peer_gpu->fbmem == nullptr)
          continue;

        // enable peer access (it's ok if it's already been enabled)
        //  (don't try if it's the same physical device underneath)
        if(info != peer_gpu->info) {
          AutoGPUContext agc(this);

          CUresult ret = CUDA_DRIVER_FNPTR(cuCtxEnablePeerAccess)(peer_gpu->context, 0);
          if((ret != CUDA_SUCCESS) && (ret != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)) {
            REPORT_CU_ERROR(Logger::LEVEL_FATAL,
                            "cuCtxEnablePeerAccess(peer_gpu->context, 0)", ret);
            abort();
          }
        }
        log_gpu.info() << "peer access enabled from GPU " << p << " to FB "
                       << peer_gpu->fbmem->me;
        peer_fbs.insert(peer_gpu->fbmem->me);

        {
          Machine::ProcessorMemoryAffinity pma;
          pma.p = p;
          pma.m = peer_gpu->fbmem->me;
          pma.bandwidth = info->logical_peer_bandwidth[i];
          pma.latency = info->logical_peer_latency[i];
          runtime->add_proc_mem_affinity(pma);
        }

        if(peer_gpu->fb_ibmem != nullptr) {
          // Don't add fb_ibmem to affinity topology as this is an internal
          // memory
          peer_fbs.insert(peer_gpu->fb_ibmem->me);
        }
      }

      // look for any other local memories that belong to our context or
      //  peer-able contexts
      const Node &n = get_runtime()->nodes[Network::my_node_id];
      for(std::vector<MemoryImpl *>::const_iterator it = n.memories.begin();
          it != n.memories.end(); ++it) {
        CudaDeviceMemoryInfo *cdm = (*it)->find_module_specific<CudaDeviceMemoryInfo>();
        if(!cdm)
          continue;
        if(cdm->gpu && info->index != cdm->gpu->info->index &&
           (info->peers.count(cdm->gpu->info->index) > 0)) {
          Machine::ProcessorMemoryAffinity pma;
          pma.p = p;
          pma.m = (*it)->me;
          pma.bandwidth = info->logical_peer_bandwidth[cdm->gpu->info->index];
          pma.latency = info->logical_peer_latency[cdm->gpu->info->index];

          runtime->add_proc_mem_affinity(pma);
        }
      }
    }

    static CUdeviceptr allocate_device_memory(GPU *gpu, size_t size)
    {
      GPUAllocation *alloc = nullptr;
      // The total fb size requested to allocate
      // TODO: consider padding these sizes to 2MiB alignment
      int mmap_supported = 0, mmap_supports_rdma = 0, rdma_supported = 0;

      CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)
      (&mmap_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
       gpu->info->device);
      CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)
      (&rdma_supported, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, gpu->info->device);
      CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)
      (&mmap_supports_rdma, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
       gpu->info->device);

      // To prevent bit-rot, and because there's no advantage to not using the
      // cuMemMap APIs, use them by default unless we need a feature they
      // don't support.
      if((!gpu->module->config->cfg_use_cuda_ipc || gpu->info->fabric_supported) &&
         mmap_supported && !(rdma_supported && !mmap_supports_rdma)) {
        CUmemAllocationProp mem_prop;
        memset(&mem_prop, 0, sizeof(mem_prop));
        mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        mem_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        mem_prop.location.id = gpu->info->index;
        mem_prop.win32HandleMetaData = GPUAllocation::get_win32_shared_attributes();
        mem_prop.allocFlags.compressionType = 0;
        // TODO: check if fb_mem actually needs to be rdma capable
        mem_prop.allocFlags.gpuDirectRDMACapable = mmap_supports_rdma;
        mem_prop.allocFlags.usage = 0;
        // Try fabric first.  This can fail for a number of reasons, but most commonly,
        // it's because the application isn't bound to an IMEX channel
        if(gpu->info->fabric_supported != 0) {
#if CUDA_VERSION >= 12030
          mem_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
#endif
          alloc = GPUAllocation::allocate_mmap(gpu, mem_prop, size, 0,
                                               /*peer_enabled=*/true);
        }
      }
      if(alloc == nullptr) {
        alloc = GPUAllocation::allocate_dev(gpu, size, /*peer_enabled=*/true,
                                            /*shareable=*/true);
      }

      if(alloc == nullptr) {
        log_gpu.fatal() << "Failed to allocate GPU memory of size " << size;
        abort();
      }

      return alloc->get_dptr();
    }

    void GPU::create_fb_memory(RuntimeImpl *runtime, size_t size, size_t ib_size)
    {

      if(size > 0) {
        Memory m = runtime->next_local_memory_id();
        fbmem_base = allocate_device_memory(this, size);
        fbmem = new GPUFBMemory(runtime, m, this, fbmem_base, size);
        runtime->add_memory(fbmem);
      }

      if(ib_size > 0) {
        Memory m = runtime->next_local_ib_memory_id();
        fb_ibmem_base = allocate_device_memory(this, ib_size);
        fb_ibmem = new GPUFBIBMemory(runtime, m, this, fb_ibmem_base, ib_size);
        runtime->add_ib_memory(fb_ibmem);
      }
    }

    void GPU::create_dynamic_fb_memory(RuntimeImpl *runtime, size_t max_size)
    {
      // if the max_size is non-zero, also limit by what appears to be
      //  currently available
      if(max_size > 0) {
        AutoGPUContext agc(this);

        size_t free_bytes, total_bytes;
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemGetInfo)(&free_bytes, &total_bytes));
        if(total_bytes < max_size)
          max_size = total_bytes;
      }

      Memory m = runtime->next_local_memory_id();
      // TODO(apryakhin@): Determine if we need to keep the pointer.
      fb_dmem = new GPUDynamicFBMemory(runtime, m, this, max_size);
      runtime->add_memory(fb_dmem);
    }

    void GPU::create_dma_channels(Realm::RuntimeImpl *r)
    {
      // we used to skip gpu dma channels when there was no fbmem, but in
      //  theory nvlink'd gpus can help move sysmem data even, so let's just
      //  always create the channels

      r->add_dma_channel(new GPUChannel(this, XFER_GPU_IN_FB, &r->bgwork));
      r->add_dma_channel(new GPUIndirectChannel(this, XFER_GPU_SC_IN_FB, &r->bgwork));
      r->add_dma_channel(new GPUfillChannel(this, &r->bgwork));
      r->add_dma_channel(new GPUreduceChannel(this, &r->bgwork));

      // treat managed mem like pinned sysmem on the assumption that most data
      //  is usually in system memory
      if(!pinned_sysmems.empty() || !managed_mems.empty()) {
        r->add_dma_channel(new GPUChannel(this, XFER_GPU_TO_FB, &r->bgwork));
        r->add_dma_channel(new GPUChannel(this, XFER_GPU_FROM_FB, &r->bgwork));
      } else {
        log_gpu.warning() << "GPU " << proc->me << " has no accessible system memories!?";
      }

      // only create a p2p channel if we have peers (and an fb)
      if(!peer_fbs.empty() || !cudaipc_mappings.empty()) {
        r->add_dma_channel(new GPUChannel(this, XFER_GPU_PEER_FB, &r->bgwork));
        r->add_dma_channel(new GPUIndirectChannel(this, XFER_GPU_SC_PEER_FB, &r->bgwork));
      }

      // add processor memory affinity for pageable access host memory.
      // this is done here because this is a place where all the local memories
      //  for the other modules are known to have been created such that when
      //  we iterate them, we are sure to iterate over all of them.
      if(info->pageable_access_supported && (module->config->cfg_pageable_access != 0)) {
        Node &n = r->nodes[Network::my_node_id];
        for(MemoryImpl *mem : n.memories) {
          if(mem->get_kind() == Memory::SOCKET_MEM ||
             mem->get_kind() == Memory::SYSTEM_MEM ||
             mem->get_kind() == Memory::FILE_MEM || mem->get_kind() == Memory::HDF_MEM) {
            Machine::ProcessorMemoryAffinity pma;
            pma.p = proc->me;
            pma.m = mem->me;
            pma.bandwidth = info->c2c_bandwidth;
            pma.latency = 1000;
            r->add_proc_mem_affinity(pma);
          }
        }
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class AutoGPUContext

    AutoGPUContext::AutoGPUContext(GPU &_gpu)
      : gpu(&_gpu)
    {
      gpu->push_context();
    }

    AutoGPUContext::AutoGPUContext(GPU *_gpu)
      : gpu(_gpu)
    {
      if(gpu)
        gpu->push_context();
    }

    AutoGPUContext::~AutoGPUContext(void)
    {
      if(gpu)
        gpu->pop_context();
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class CudaModuleConfig

    bool CudaModuleConfig::discover_resource(void)
    {
      CUresult ret = CUDA_DRIVER_FNPTR(cuInit)(0);
      cuda_init_code = ret;
      if(ret != CUDA_SUCCESS) {
        const char *err_name, *err_str;
        CUDA_DRIVER_FNPTR(cuGetErrorName)(ret, &err_name);
        CUDA_DRIVER_FNPTR(cuGetErrorString)(ret, &err_str);
        log_gpu.warning() << "cuInit(0) returned " << ret << " (" << err_name
                          << "): " << err_str << ", resource discovery failed";
      } else {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetCount)(&res_num_gpus));
        res_fbmem_sizes.resize(res_num_gpus);
        for(int i = 0; i < res_num_gpus; i++) {
          CUdevice device;
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGet)(&device, i));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceTotalMem)(&res_fbmem_sizes[i], device));
        }
        res_min_fbmem_size =
            *std::min_element(res_fbmem_sizes.begin(), res_fbmem_sizes.end());
        resource_discover_finished = true;
      }
      return resource_discover_finished;
    }

    void CudaModuleConfig::parse_cmdline(std::vector<std::string> &cmdline)
    {
      assert(finish_configured == false);
      // first order of business - read command line parameters
      CommandLineParser cp;

      cp.add_option_int_units("-ll:fsize", cfg_fb_mem_size, 'm')
          .add_option_int_units("-ll:zsize", cfg_zc_mem_size, 'm')
          .add_option_int_units("-ll:ib_fsize", cfg_fb_ib_size, 'm')
          .add_option_int_units("-ll:ib_zsize", cfg_zc_ib_size, 'm')
          .add_option_int_units("-ll:msize", cfg_uvm_mem_size, 'm')
          .add_option_int("-cuda:dynfb", cfg_use_dynamic_fb)
          .add_option_int_units("-cuda:dynfb_max", cfg_dynfb_max_size, 'm')
          .add_option_int("-ll:gpu", cfg_num_gpus)
          .add_option_string("-ll:gpu_ids", cfg_gpu_idxs)
          .add_option_int("-ll:streams", cfg_task_streams)
          .add_option_int("-ll:d2d_streams", cfg_d2d_streams)
          .add_option_int("-ll:p2p_streams", cfg_p2p_streams)
          .add_option_int("-ll:hd_streams", cfg_hd_streams)
          .add_option_int("-ll:dma_stream_priority", cfg_dma_stream_priority)
          .add_option_int("-ll:gpuworkthread", cfg_use_worker_threads)
          .add_option_int("-ll:gpuworker", cfg_use_shared_worker)
          .add_option_int("-ll:pin", cfg_pin_sysmem)
          .add_option_bool("-cuda:callbacks", cfg_fences_use_callbacks)
          .add_option_bool("-cuda:nohijack", cfg_suppress_hijack_warning)
          .add_option_int("-cuda:skipgpus", cfg_skip_gpu_count)
          .add_option_bool("-cuda:skipbusy", cfg_skip_busy_gpus)
          .add_option_int_units("-cuda:minavailmem", cfg_min_avail_mem, 'm')
          .add_option_int("-cuda:legacysync", cfg_task_legacy_sync)
          .add_option_int("-cuda:contextsync", cfg_task_context_sync)
          .add_option_int("-cuda:maxctxsync", cfg_max_ctxsync_threads)
          .add_option_int("-cuda:lmemresize", cfg_lmem_resize_to_max)
          .add_option_int("-cuda:mtdma", cfg_multithread_dma)
          .add_option_int_units("-cuda:hostreg", cfg_hostreg_limit, 'm')
          .add_option_int("-cuda:host_copy_blocks_per_sm", cfg_host_copy_blocks_per_sm)
          .add_option_int("-cuda:pageable_access", cfg_pageable_access)
          .add_option_int("-cuda:cupti", cfg_enable_cupti)
          .add_option_int("-cuda:ipc", cfg_use_cuda_ipc)
          .add_option_bool("-cuda:validation", cfg_enable_cuhook)
          .add_option_int("-cuda:nongpusync", cfg_hijack_nongpu_sync);

      bool ok = cp.parse_command_line(cmdline);
      if(!ok) {
        printf("error reading CUDA command line parameters\n");
        exit(1);
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class CudaModule

    // our interface to the rest of the runtime

    CudaModule *cuda_module_singleton = 0;

    CudaModule::CudaModule(RuntimeImpl *_runtime)
      : Module("cuda")
      , config(nullptr)
      , runtime(_runtime)
      , shared_worker(0)
      , zcmem_cpu_base(0)
      , zcib_cpu_base(0)
      , zcmem(0)
      , uvm_base(0)
      , uvmmem(0)
      , cudaipc_condvar(cudaipc_mutex)
    {
      assert(!cuda_module_singleton);
      cuda_module_singleton = this;
      rh_listener = new GPUReplHeapListener(this);
    }

    CudaModule::~CudaModule(void)
    {
      assert(config != nullptr);
      config = nullptr;
      delete_container_contents(gpu_info);
      assert(cuda_module_singleton == this);
      cuda_module_singleton = 0;
      delete rh_listener;
    }

    static std::string convert_uuid(CUuuid &cu_uuid)
    {
      stringbuilder ss;
      ss << "GPU-";
      for(size_t i = 0; i < 16; i++) {
        switch(i) {
        case 4:
        case 6:
        case 8:
        case 10:
          ss << '-';
        }
        ss << std::hex << std::setfill('0') << std::setw(2)
           << (0xFF & (int)cu_uuid.bytes[i]);
      }
      return ss;
    }

#ifndef STRINGIFY
#define STRINGIFY(s) #s
#endif

    // Small rant: this is arguably more effort than it's worth, especially since there is
    // a maintaince burden on us to keep tabs on what version each new API we want to use
    // is introduced in order to properly retrieve the correct function.  We could just
    // use dlopen/dlsym and not use cuGetProcAddress altogether.  We already cannot use
    // the PFN_ types that cuda defines since they won't match with what we expect.
    // Unfortunately, due to cuda's loader chain issues on some platforms,
    // cuGetProcAddress has better performance as it requires the fewest jumps to get to
    // the real driver.  If we had a cleaner version of cuGetProcAddress, this wouldn't be
    // a problem.
    template <typename LoaderFn, typename Fn>
    static void cuGetProcAddress_stable(LoaderFn loader, Fn &fnptr, const char *name,
                                        int version, const char *err_msg)
    {
      CUresult ret = CUDA_SUCCESS;
      // When using cuGetProcAddress, we need to make sure to specify the either the
      // version the API was introduced, or the current compatible compilation version,
      // whichever is newer.  This is to deal with CUDA changing the API signature for
      // the same API, but also allows us to retrieve APIs from drivers newer than what
      // we're compiling with We need to use CUDA_VERSION_COMPAT as the minimum here in
      // order to ensure the function pointer returned matches what is in cuda.h
#if CUDA_VERSION < 12000
      ret = (loader)(name, reinterpret_cast<void **>(&fnptr),
                     std::max(CUDA_VERSION_COMPAT, version), CU_GET_PROC_ADDRESS_DEFAULT);
#else
      // cuGetProcAddress changed signature in 12.0+ to include more diagnostic
      // information we don't need.
      ret = (loader)(name, reinterpret_cast<void **>(&fnptr),
                     std::max(CUDA_VERSION_COMPAT, version), CU_GET_PROC_ADDRESS_DEFAULT,
                     nullptr);
#endif
      if(ret != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, err_msg, ret);
      }
    }

    static bool resolve_cuda_api_fnptrs(void)
    {
      if(cuda_api_fnptrs_loaded) {
        return true;
      }

      decltype(&cuGetProcAddress) cuGetProcAddress_fnptr = nullptr;

#if defined(REALM_USE_LIBDL)
      log_gpu.info() << "dynamically loading libcuda.so";
      void *libcuda = dlopen("libcuda.so.1", RTLD_NOW);
      if(!libcuda) {
        log_gpu.info() << "could not open libcuda.so: " << strerror(errno);
        return false;
      }
      // Use the symbol we get from the dynamically loaded library
      cuGetProcAddress_fnptr = reinterpret_cast<decltype(cuGetProcAddress_fnptr)>(
          dlsym(libcuda, STRINGIFY(cuGetProcAddress)));
#else
      // Use the statically available symbol
      cuGetProcAddress_fnptr = &cuGetProcAddress;
#endif

      if(cuGetProcAddress_fnptr != nullptr) {
#define DRIVER_GET_FNPTR(name, ver)                                                      \
  cuGetProcAddress_stable(cuGetProcAddress_fnptr, name##_fnptr, #name, ver,              \
                          "Could not retrieve symbol " #name);

        CUDA_DRIVER_APIS(DRIVER_GET_FNPTR);
#undef DRIVER_GET_FNPTR
      } else {
#if defined(REALM_USE_LIBDL)
#define DRIVER_GET_FNPTR(name, ver)                                                      \
  if(CUDA_SUCCESS != (nullptr != (name##_fnptr = reinterpret_cast<decltype(&name)>(      \
                                      dlsym(libcuda, STRINGIFY(name)))))) {              \
    log_gpu.info() << "Could not retrieve symbol " #name;                                \
  }
        CUDA_DRIVER_APIS(DRIVER_GET_FNPTR)
#undef DRIVER_GET_FNPTR
#else
#define DRIVER_GET_FNPTR(name, ver) name##_fnptr = &name;
        // Only enumerate the driver apis for the base toolkit version, extra features
        // cannot be enumerated
        CUDA_DRIVER_APIS_BASE(DRIVER_GET_FNPTR);
#undef DRIVER_GET_FNPTR
#endif /* REALM_USE_LIBDL */
      }

      cuda_api_fnptrs_loaded = true;

      return true;
    }

    static bool resolve_nvml_api_fnptrs()
    {
#ifdef REALM_USE_LIBDL
      void *libnvml = NULL;
      if(nvml_api_fnptrs_loaded)
        return true;
      log_gpu.info() << "dynamically loading libnvidia-ml.so";
      libnvml = dlopen("libnvidia-ml.so.1", RTLD_NOW);
      if(libnvml == NULL) {
        log_gpu.info() << "could not open libnvidia-ml.so" << strerror(errno);
        return false;
      }

#define DRIVER_GET_FNPTR(name)                                                           \
  do {                                                                                   \
    void *sym = dlsym(libnvml, STRINGIFY(name));                                         \
    if(!sym) {                                                                           \
      log_gpu.info() << "symbol '" STRINGIFY(name) " missing from libnvidia-ml.so!";     \
    }                                                                                    \
    name##_fnptr = reinterpret_cast<decltype(&name)>(sym);                               \
  } while(0)

      NVML_APIS(DRIVER_GET_FNPTR);
#undef DRIVER_GET_FNPTR

      nvml_api_fnptrs_loaded = true;
      return true;
#else
      return false;
#endif
    }

    static bool resolve_cupti_api_fnptrs()
    {
#if defined(REALM_USE_LIBDL)
      void *libcupti = NULL;
      if(cupti_api_fnptrs_loaded) {
        return true;
      }
      log_gpu.info("dynamically loading libcupti.so");
      libcupti = dlopen("libcupti.so", RTLD_NOW);
      if(libcupti == NULL) {
        log_gpu.info("Failed to retrieve libcupti.so from LD_LIBRARY_PATH, trying "
                     "/usr/local/cuda/extras/CUPTI/lib64!");
        libcupti = dlopen("/usr/local/cuda/extras/CUPTI/lib64/libcupti.so", RTLD_NOW);
        if(libcupti == NULL) {
          log_gpu.info() << "Could not open libcupti.so" << strerror(errno);
          return false;
        }
      }

#define DRIVER_GET_FNPTR(name)                                                           \
  do {                                                                                   \
    void *sym = dlsym(libcupti, STRINGIFY(name));                                        \
    if(!sym) {                                                                           \
      log_gpu.info() << "symbol '" STRINGIFY(name) " missing from libcupti.so!";         \
    }                                                                                    \
    name##_fnptr = reinterpret_cast<decltype(&name)>(sym);                               \
  } while(0)

      CUPTI_APIS(DRIVER_GET_FNPTR);
#undef DRIVER_GET_FNPTR

      log_gpu.info() << "Loaded cupti!";
      cupti_api_fnptrs_loaded = true;
      return true;
#else
      return false;
#endif
    }

    /*static*/ ModuleConfig *CudaModule::create_module_config(RuntimeImpl *runtime)
    {
      static constexpr ModuleConfig::Property properties[] = {
          ModuleConfig::property<&CudaModuleConfig::cfg_num_gpus>("gpu"),
          ModuleConfig::property<&CudaModuleConfig::cfg_zc_mem_size>("zcmem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_fb_mem_size>("fbmem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_fb_ib_size>("ib_fbmem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_zc_ib_size>("ib_zcmem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_uvm_mem_size>("uvmem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_use_dynamic_fb>("use_dynamic_fb"),
          ModuleConfig::property<&CudaModuleConfig::cfg_dynfb_max_size>("dynfb_max_size"),
          ModuleConfig::property<&CudaModuleConfig::cfg_task_streams>("task_streams"),
          ModuleConfig::property<&CudaModuleConfig::cfg_d2d_streams>("d2d_streams"),
          ModuleConfig::property<&CudaModuleConfig::cfg_p2p_streams>("p2p_streams"),
          ModuleConfig::property<&CudaModuleConfig::cfg_hd_streams>("hd_streams"),
          ModuleConfig::property<&CudaModuleConfig::cfg_host_copy_blocks_per_sm>(
              "host_copy_blocks_per_sm"),
          ModuleConfig::property<&CudaModuleConfig::cfg_dma_stream_priority>(
              "dma_stream_priority"),
          ModuleConfig::property<&CudaModuleConfig::cfg_use_worker_threads>(
              "use_worker_threads"),
          ModuleConfig::property<&CudaModuleConfig::cfg_use_shared_worker>(
              "use_shared_worker"),
          ModuleConfig::property<&CudaModuleConfig::cfg_pin_sysmem>("pin_sysmem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_fences_use_callbacks>(
              "fences_use_callbacks"),
          ModuleConfig::property<&CudaModuleConfig::cfg_suppress_hijack_warning>(
              "suppress_hijack_warning"),
          ModuleConfig::property<&CudaModuleConfig::cfg_skip_gpu_count>("skip_gpu_count"),
          ModuleConfig::property<&CudaModuleConfig::cfg_skip_busy_gpus>("skip_busy_gpus"),
          ModuleConfig::property<&CudaModuleConfig::cfg_min_avail_mem>("min_avail_mem"),
          ModuleConfig::property<&CudaModuleConfig::cfg_task_legacy_sync>(
              "task_legacy_sync"),
          ModuleConfig::property<&CudaModuleConfig::cfg_task_context_sync>(
              "task_context_sync"),
          ModuleConfig::property<&CudaModuleConfig::cfg_max_ctxsync_threads>(
              "max_ctxsync_threads"),
          ModuleConfig::property<&CudaModuleConfig::cfg_lmem_resize_to_max>(
              "lmem_resize_to_max"),
          ModuleConfig::property<&CudaModuleConfig::cfg_multithread_dma>(
              "multithread_dma"),
          ModuleConfig::property<&CudaModuleConfig::cfg_hostreg_limit>("hostreg_limit"),
          ModuleConfig::property<&CudaModuleConfig::cfg_use_cuda_ipc>("use_cuda_ipc"),
          ModuleConfig::property<&CudaModuleConfig::cfg_pageable_access>(
              "pageable_access"),
          ModuleConfig::property<&CudaModuleConfig::cfg_enable_cupti>("enable_cupti"),
          ModuleConfig::property<&CudaModuleConfig::cfg_enable_cuhook>("enable_cuhook"),
          ModuleConfig::property<&CudaModuleConfig::cfg_hijack_nongpu_sync>(
              "hijack_nongpu_sync"),
      };
      static constexpr ModuleConfig::Property resources[] = {
          ModuleConfig::property<CudaModuleConfig, &CudaModuleConfig::res_num_gpus>(
              "gpu"),
          ModuleConfig::property<CudaModuleConfig, &CudaModuleConfig::res_min_fbmem_size>(
              "fbmem"),
      };
      CudaModuleConfig *config = new CudaModuleConfig();
      ModuleConfig::bind<CudaModuleConfig>(properties, resources);
      // load the cuda lib
      if(!resolve_cuda_api_fnptrs()) {
        // warning was printed in resolve function
        delete config;
        return nullptr;
      }
      if(!config->discover_resource()) {
        log_gpu.error("We are not able to discover the CUDA resources.");
      }
      return config;
    }

    template <typename T>
    static void get_nvml_field_value(const nvmlFieldValue_t &field_value, T &value)
    {
      if(field_value.nvmlReturn != NVML_SUCCESS) {
        return;
      }
      switch(field_value.valueType) {
      case NVML_VALUE_TYPE_DOUBLE:
        value = static_cast<T>(field_value.value.dVal);
        break;
#if CUDA_VERSION >= 12020
      case NVML_VALUE_TYPE_SIGNED_INT:
        value = static_cast<T>(field_value.value.siVal);
        break;
#endif
      case NVML_VALUE_TYPE_SIGNED_LONG_LONG:
        value = static_cast<T>(field_value.value.sllVal);
        break;
      case NVML_VALUE_TYPE_UNSIGNED_INT:
        value = static_cast<T>(field_value.value.uiVal);
        break;
      case NVML_VALUE_TYPE_UNSIGNED_LONG:
        value = static_cast<T>(field_value.value.ulVal);
        break;
      case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
        value = static_cast<T>(field_value.value.ullVal);
        break;
      default:
        log_gpu.info("Unknown nvml field value %d",
                     static_cast<int>(field_value.valueType));
        break;
      }
    }

    static std::ostream &operator<<(std::ostream &s, const CUpti_ActivityAPI &activity)
    {
      return s << "CUPTIActivityAPI[corrId=" << activity.correlationId << ','
               << "cbid=" << activity.cbid << ',' << "start=" << activity.start << ','
               << "end=" << activity.end << ']';
    }

    static std::ostream &operator<<(std::ostream &s,
                                    const CUpti_ActivityKernel3 &activity)
    {
      return s << "CUPTIActivityKernel[corrId=" << activity.correlationId << ','
               << "name=" << activity.name << ',' << "devId=" << activity.deviceId << ','
               << "start=" << activity.start << ',' << "end=" << activity.end << ']';
    }

    static std::ostream &operator<<(std::ostream &s,
                                    const CUpti_ActivityExternalCorrelation &activity)
    {
      return s << "CUPTIActivityExternalCorrelation[kind=" << activity.externalKind << ','
               << "extid=" << activity.externalId << ','
               << "corid=" << activity.correlationId << ']';
    }
    static std::ostream &operator<<(std::ostream &s,
                                    const CUpti_ActivityMemcpy3 &activity)
    {
      return s << "CUPTIActivityMemcpy5[start=" << activity.start << ','
               << "end=" << activity.end << ',' << "corid=" << activity.correlationId
               << ']';
    }
    static std::ostream &operator<<(std::ostream &s,
                                    const CUpti_ActivityMemcpyPtoP &activity)
    {
      return s << "CUPTIActivityMemcpyPtoP4[start=" << activity.start << ','
               << "end=" << activity.end << ',' << "corid=" << activity.correlationId
               << ']';
    }
    static std::ostream &operator<<(std::ostream &s, const CUpti_ActivityMemset &activity)
    {
      return s << "CUPTIActivityMemset[start=" << activity.start << ','
               << "end=" << activity.end << ',' << "corid=" << activity.correlationId
               << ']';
    }

    static std::ostream &operator<<(std::ostream &s, const CUpti_Activity &activity)
    {
      switch(activity.kind) {
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_KERNEL:
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
        return s << reinterpret_cast<const CUpti_ActivityKernel3 &>(activity);
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION:
        return s << reinterpret_cast<const CUpti_ActivityExternalCorrelation &>(activity);
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_DRIVER:
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_RUNTIME:
        return s << reinterpret_cast<const CUpti_ActivityAPI &>(activity);
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_MEMCPY:
        return s << reinterpret_cast<const CUpti_ActivityMemcpy3 &>(activity);
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_MEMCPY2:
        return s << reinterpret_cast<const CUpti_ActivityMemcpyPtoP &>(activity);
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_MEMSET:
        return s << reinterpret_cast<const CUpti_ActivityMemset &>(activity);
      default:
        return s << "CUPTIActivityUnknown[kind=" << activity.kind << ']';
      }
    }

    static void cupti_handle_activity(CUpti_Activity *record,
                                      Operation *&current_operation,
                                      uint64_t &operation_corrId)
    {
      // Ugh, to work around the fact that ID(T) is not explicit... Will fix later.
      if(log_cupti.want_debug()) {
        std::stringstream ss;
        ss << *record;
        log_cupti.debug("Received %s", ss.str().c_str());
      }

      // Note: The reinterpret_cast types here are carefully chosen to pick the oldest
      // structure that is forward ABI compatible for all the versions of CUPTI we may
      // need to support.  When adding items here, make sure it is the oldest that has the
      // same offsets for the members you're interested in (most of the structures CUPTI
      // exposes only extend the end of the structure, so usually the oldest defined
      // structure is fine, but some exceptions exist)
      switch(record->kind) {
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_MEMCPY:
      {
        CUpti_ActivityMemcpy3 *memcpy_activity =
            reinterpret_cast<CUpti_ActivityMemcpy3 *>(record);
        if((memcpy_activity->correlationId != operation_corrId) ||
           (current_operation == nullptr)) {
          log_cupti.info("\tNot related to the current correlation record, ignoring...");
          return;
        }
        current_operation->add_gpu_work_start(memcpy_activity->start);
        current_operation->add_gpu_work_end(memcpy_activity->end);
      } break;
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_MEMCPY2:
      {
        CUpti_ActivityMemcpyPtoP *memcpy_activity =
            reinterpret_cast<CUpti_ActivityMemcpyPtoP *>(record);
        if((memcpy_activity->correlationId != operation_corrId) ||
           (current_operation == nullptr)) {
          log_cupti.info("\tNot related to the current correlation record, ignoring...");
          return;
        }
        current_operation->add_gpu_work_start(memcpy_activity->start);
        current_operation->add_gpu_work_end(memcpy_activity->end);
      } break;
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_MEMSET:
      {
        CUpti_ActivityMemset4 *memset_activity =
            reinterpret_cast<CUpti_ActivityMemset4 *>(record);
        if((memset_activity->correlationId != operation_corrId) ||
           (current_operation == nullptr)) {
          log_cupti.info("\tNot related to the current correlation record, ignoring...");
          return;
        }
        current_operation->add_gpu_work_start(memset_activity->start);
        current_operation->add_gpu_work_end(memset_activity->end);
      } break;
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_KERNEL:
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
      {
        CUpti_ActivityKernel3 *kernel_activity =
            reinterpret_cast<CUpti_ActivityKernel3 *>(record);
        if((kernel_activity->correlationId != operation_corrId) ||
           (current_operation == nullptr)) {
          log_cupti.info("\tNot related to the current correlation record, ignoring...");
          return;
        }
        current_operation->add_gpu_work_start(kernel_activity->start);
        current_operation->add_gpu_work_end(kernel_activity->end);
      } break;
      case CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION:
      {
        // Retrieve the finish_event -> operation for the given external
        // correlation id so the next records with this correlation id we
        // find we'll know the operation to update.  This activity is
        // pushed just before every other real activity.
        bool poisoned = false;
        ID id;
        GenEventImpl *event_impl = nullptr;
        CUpti_ActivityExternalCorrelation *ext_corr_activity =
            reinterpret_cast<CUpti_ActivityExternalCorrelation *>(record);
        if(ext_corr_activity->externalKind != CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM2) {
          log_cupti.info("\tIgnoring unknown external coorelation record");
          return;
        }
        id = ID(ID::IDType(ext_corr_activity->externalId));

        event_impl = get_runtime()->get_genevent_impl(id.convert<Event>());
        if(event_impl == nullptr) {
          log_cupti.info("\tCorrelated gen event not found, ignoring...");
          return;
        }
        if(event_impl->has_triggered(id.event_generation(), poisoned)) {
          log_cupti.info("\tFound an activity record for a task that has already "
                         "completed.  Ignoring...");
          return;
        }
        current_operation = event_impl->current_trigger_op;
        operation_corrId = ext_corr_activity->correlationId;
      } break;
      default:
        log_cupti.info("Ignoring unhandled activity %d", static_cast<int>(record->kind));
        break;
      }
    }

    // Quick buffer allocator callback for cupti
    static void CUPTIAPI cupti_request_buffer_cb(uint8_t **buffer, size_t *size,
                                                 size_t *max_num_records)
    {
      // TODO(cperry): leverage some reuse of the allocated buffers as needed.
      static const size_t BUFFER_SIZE = 32ULL * 1024ULL * sizeof(uint8_t);
      static const size_t ALIGNMENT = 128;
      *size = BUFFER_SIZE;
      *buffer = reinterpret_cast<uint8_t *>(aligned_alloc(ALIGNMENT, BUFFER_SIZE));
      *max_num_records = 0;
    }

    // Handles when a buffer is complete and in need of processing.
    static void CUPTIAPI cupti_buffer_complete_cb(CUcontext, uint32_t, uint8_t *buffer,
                                                  size_t size, size_t valid_size)
    {
      if(valid_size > 0) {
        CUpti_Activity *record = nullptr;
        CUptiResult status = CUPTI_SUCCESS;
        Operation *current_op = nullptr;
        uint64_t current_op_corrId = 0;
        while(status == CUPTI_SUCCESS) {
          status = CUPTI_FNPTR(cuptiActivityGetNextRecord)(buffer, valid_size, &record);
          if(status == CUPTI_SUCCESS) {
            cupti_handle_activity(record, current_op, current_op_corrId);
          }
        }
        if(status != CUPTI_ERROR_MAX_LIMIT_REACHED) {
          REPORT_CUPTI_ERROR(Logger::LEVEL_ERROR, "cuptiActivityGetNextRecord", status);
        }
      }
      // TODO(cperry): append buffer to free list for reuse?
      free(buffer);
    }

    // Quick callback for cupti for timeline correlation
    static uint64_t CUPTIAPI cupti_timestamp_cb(void)
    {
      return Clock::current_time_in_nanoseconds();
    }

    /*static*/ Module *CudaModule::create_module(RuntimeImpl *runtime)
    {
      CudaModuleConfig *config = runtime->get_module_config<CudaModuleConfig>();
      if(!config) {
        return nullptr;
      }

      CudaModule *m = new CudaModule(runtime);
      assert(config->finish_configured);
      assert(m->name == config->get_name());
      assert(m->config == nullptr);
      m->config = config;
#ifdef REALM_USE_CUDART_HIJACK
      cudart_hijack_nongpu_sync = config->cfg_hijack_nongpu_sync;
#endif

      // check if gpus have been requested
      bool init_required =
          ((m->config->cfg_num_gpus > 0) || !m->config->cfg_gpu_idxs.empty());

      // check if cuda can be initialized
      if(cuda_init_code != CUDA_SUCCESS && init_required) {
        // failure to initialize the driver is a fatal error if we know gpus
        //  have been requested
        log_gpu.warning() << "gpus requested, but cuInit(0) returned " << cuda_init_code;
        init_required = false;
      }

      // do not create the module if previous steps are failed
      if(!init_required) {
        const char *err_name, *err_str;
        CUDA_DRIVER_FNPTR(cuGetErrorName)(cuda_init_code, &err_name);
        CUDA_DRIVER_FNPTR(cuGetErrorString)(cuda_init_code, &err_str);
        log_gpu.info() << "cuda module is not loaded, cuInit(0) returned:" << err_name
                       << " (" << err_str << ")";
        delete m;
        return nullptr;
      }

      CHECK_CU(CUDA_DRIVER_FNPTR(cuDriverGetVersion)(&m->cuda_api_version));

      // check if nvml can be initialized
      // we will continue create cuda module even if nvml can not be initialized
      if(!nvml_initialized && resolve_nvml_api_fnptrs()) {
        nvmlReturn_t res = NVML_FNPTR(nvmlInit)();
        if(res == NVML_SUCCESS) {
          nvml_initialized = true;
        } else {
          log_gpu.info() << "Unable to initialize nvml: Error(" << (unsigned long long)res
                         << ')';
        }
      }

      if(m->config->cfg_enable_cupti && !resolve_cupti_api_fnptrs()) {
        log_cupti.info() << "Unable to load cupti, gpu timelines may be inaccurate";
      }

      if(m->config->cfg_enable_cuhook && !resolve_cupti_api_fnptrs()) {
        log_cuhook.info() << "Unable to load cuhook because of missing CUPTI";
      }

      // create GPUInfo
      std::vector<GPUInfo *> infos;
      {
        for(int i = 0; i < config->res_num_gpus; i++) {
          GPUInfo *info = new GPUInfo;
          info->index = i;
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGet)(&info->device, i));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetName)(info->name, sizeof(info->name),
                                                      info->device));
          CHECK_CU(
              CUDA_DRIVER_FNPTR(cuDeviceTotalMem)(&info->totalGlobalMem, info->device));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetUuid)(&info->uuid, info->device));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
              &info->major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, info->device));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
              &info->minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, info->device));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
              &info->pci_busid, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, info->device));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
              &info->pci_deviceid, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, info->device));
          CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
              &info->pci_domainid, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, info->device));
          const auto optional_attribute = [&](CUdevice_attribute attribute) {
            int value = 0;
            return (CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
                        &value, attribute, info->device) == CUDA_SUCCESS) &&
                   (value != 0);
          };
          info->host_gpu_same_va = optional_attribute(
              CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM);
#if CUDA_VERSION >= 12030
          info->fabric_supported =
              (m->cuda_api_version >= 12030) &&
              optional_attribute(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED);
#endif
          info->pageable_access_supported =
              optional_attribute(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS);
          // Assume x16 PCI-e 2.0 = 8000 MB/s, which is reasonable for most
          // systems
          info->pci_bandwidth = 8000;
          info->logical_peer_bandwidth.resize(config->res_num_gpus, 0);
          info->logical_peer_latency.resize(config->res_num_gpus, SIZE_MAX);

          info->has_numa_preference = false;
          memset(info->numa_node_affinity, 0xff, sizeof(info->numa_node_affinity));

          if(nvml_initialized) {
            // Convert uuid bytes to uuid string for nvml
            std::string uuid = convert_uuid(info->uuid);
            if(NVML_SUCCESS !=
               NVML_FNPTR(nvmlDeviceGetHandleByUUID)(uuid.c_str(), &info->nvml_dev)) {
              // Unfortunately, CUDA doesn't provide a way to query if a device is in MIG
              // or not, and for some god awful reason NVML decided it must prefix the
              // UUID with either GPU- or MIG-.  So try 'GPU-' first, if it fails, try
              // 'MIG-'.
              uuid[0] = 'M';
              uuid[1] = 'I';
              uuid[2] = 'G';
              CHECK_NVML(
                  NVML_FNPTR(nvmlDeviceGetHandleByUUID)(uuid.c_str(), &info->nvml_dev));
              // Then translate it to a physical device handle since that's all we'll
              // really be caring about for the following queries
              CHECK_NVML(NVML_FNPTR(nvmlDeviceGetDeviceHandleFromMigDeviceHandle)(
                  info->nvml_dev, &info->nvml_dev));
            }
            unsigned int gen, buswidth;
            // Rates in MB/s from https://en.wikipedia.org/wiki/PCI_Express
            static const unsigned int rates[] = {250, 500, 985, 1969, 3938, 7563, 15125};
            static const unsigned int rates_len = sizeof(rates) / sizeof(rates[0]);
            // Use the max pcie link information here, as when the GPU is not in use,
            // the OS may power down some links to conserve power, but we want to
            // estimate the bandwidth when in use.
            CHECK_NVML(
                NVML_FNPTR(nvmlDeviceGetMaxPcieLinkGeneration)(info->nvml_dev, &gen));
            CHECK_NVML(
                NVML_FNPTR(nvmlDeviceGetMaxPcieLinkWidth)(info->nvml_dev, &buswidth));
            if(gen >= sizeof(rates) / sizeof(rates[0])) {
              log_gpu.warning() << "Unknown PCIe generation version '" << gen
                                << "', assuming '" << rates_len << '\'';
              gen = rates_len;
            }
            info->pci_bandwidth = (rates[gen - 1] * buswidth);

#if NVML_API_VERSION >= 11
            {
              memset(info->numa_node_affinity, 0, sizeof(info->numa_node_affinity));
              nvmlReturn_t ret = NVML_FNPTR(nvmlDeviceGetMemoryAffinity)(
                  info->nvml_dev, info->MAX_NUMA_NODE_LEN, info->numa_node_affinity,
                  NVML_AFFINITY_SCOPE_NODE);
              if(ret != NVML_SUCCESS) {
                memset(info->numa_node_affinity, -1, sizeof(info->numa_node_affinity));
              }
            }
#endif
#if NVML_API_VERSION >= 12
            {
              nvmlGpuFabricInfo_t fabric_info;
              if((NVML_FNPTR(nvmlDeviceGetGpuFabricInfo) != nullptr) &&
                 (NVML_SUCCESS ==
                  NVML_FNPTR(nvmlDeviceGetGpuFabricInfo)(info->nvml_dev, &fabric_info))) {
                if(fabric_info.status != NVML_SUCCESS) {
                  log_gpu.info() << "Unable to retrieve fabric information from NVML, "
                                    "fabric import/export may not work properly";
                } else {
                  // NVML decided to change the name of this field between minor versions,
                  // but NVML doesn't have a way to distinguish between minor versions, so
                  // we have to use CUDA_VERSION...
#if CUDA_VERSION >= 12030
                  info->fabric_clique = fabric_info.cliqueId;
#else
                  info->fabric_clique = fabric_info.partitionId;
#endif
                  memcpy(info->fabric_uuid.bytes, fabric_info.clusterUuid,
                         sizeof(fabric_info.clusterUuid));
                }
              }
            }
#endif
          }

          // For fast lookups, check if we actually have a numa preference
          for(size_t j = 0; j < info->MAX_NUMA_NODE_LEN; j++) {
            if(info->numa_node_affinity[j] != (unsigned long)-1) {
              info->has_numa_preference = true;
              break;
            }
          }

          log_gpu.info() << "GPU #" << i << ": " << info->name << " (" << info->major
                         << '.' << info->minor << ") " << (info->totalGlobalMem >> 20)
                         << " MB";

          infos.push_back(info);
        }

        if(nvml_initialized) {
          for(GPUInfo *info : infos) {
            // clang-format off
            nvmlFieldValue_t values[] = {
#if CUDA_VERSION >= 12000
              {NVML_FI_DEV_NVLINK_GET_SPEED, 0, 0, 0, NVML_VALUE_TYPE_COUNT, NVML_SUCCESS, { 0 }},
#else
              {NVML_FI_DEV_NVLINK_SPEED_MBPS_L0, 0, 0, 0, NVML_VALUE_TYPE_COUNT, NVML_SUCCESS, { 0 }},
#endif
#if CUDA_VERSION >= 12030
              {NVML_FI_DEV_C2C_LINK_GET_STATUS, 0, 0, 0, NVML_VALUE_TYPE_COUNT, NVML_SUCCESS, { 0 }},
              {NVML_FI_DEV_C2C_LINK_COUNT, 0, 0, 0, NVML_VALUE_TYPE_COUNT, NVML_SUCCESS, { 0 }},
              {NVML_FI_DEV_C2C_LINK_GET_MAX_BW, 0, 0, 0, NVML_VALUE_TYPE_COUNT, NVML_SUCCESS, { 0 }},
#endif
            };
            // clang-format on

            CHECK_NVML(NVML_FNPTR(nvmlDeviceGetFieldValues)(
                info->nvml_dev, sizeof(values) / sizeof(values[0]), values));
#if CUDA_VERSION >= 12030
            int c2c_status = 0;
            get_nvml_field_value(values[1], c2c_status);
            if(c2c_status != 0) {
              size_t c2c_rate = 0;
              size_t c2c_count = 0;
              get_nvml_field_value(values[2], c2c_count);
              get_nvml_field_value(values[3], c2c_rate);
              info->c2c_bandwidth = c2c_count * c2c_rate;
            }
#endif

            size_t nvlink_rate = 0;
            get_nvml_field_value(values[0], nvlink_rate);

            // Iterate each of the links for this GPU and find what's on the other end
            // of the link, adding this link's bandwidth to the accumulated peer pair
            // bandwidth.
            for(size_t i = 0; i < NVML_NVLINK_MAX_LINKS; i++) {
              nvmlIntNvLinkDeviceType_t dev_type;
              nvmlEnableState_t link_state;
              nvmlPciInfo_t pci_info;
              nvmlReturn_t status =
                  NVML_FNPTR(nvmlDeviceGetNvLinkState)(info->nvml_dev, i, &link_state);
              if(status != NVML_SUCCESS || link_state != NVML_FEATURE_ENABLED) {
                continue;
              }

              if(NVML_FNPTR(nvmlDeviceGetNvLinkRemoteDeviceType) != nullptr) {
                CHECK_NVML(NVML_FNPTR(nvmlDeviceGetNvLinkRemoteDeviceType)(info->nvml_dev,
                                                                           i, &dev_type));
              } else {
                // GetNvLinkRemoteDeviceType not found, probably an older nvml driver, so
                // assume GPU
                dev_type = NVML_NVLINK_DEVICE_TYPE_GPU;
              }

              if(dev_type == NVML_NVLINK_DEVICE_TYPE_GPU) {
                CHECK_NVML(NVML_FNPTR(nvmlDeviceGetNvLinkRemotePciInfo)(info->nvml_dev, i,
                                                                        &pci_info));
                // Unfortunately NVML doesn't give a way to return a GPU handle for a
                // remote end point, so we have to search for the remote GPU using the
                // PCIe information...
                int peer_gpu_idx = 0;
                for(peer_gpu_idx = 0; peer_gpu_idx < config->res_num_gpus;
                    peer_gpu_idx++) {
                  if(infos[peer_gpu_idx]->pci_busid == static_cast<int>(pci_info.bus) &&
                     infos[peer_gpu_idx]->pci_deviceid ==
                         static_cast<int>(pci_info.device) &&
                     infos[peer_gpu_idx]->pci_domainid ==
                         static_cast<int>(pci_info.domain)) {
                    // Found the peer device on the other end of the link!  Add this
                    // link's bandwidth to the logical peer link
                    info->logical_peer_bandwidth[peer_gpu_idx] += nvlink_rate;
                    info->logical_peer_latency[peer_gpu_idx] = 100;
                    break;
                  }
                }

                if(peer_gpu_idx == config->res_num_gpus) {
                  // We can't make any assumptions about this link, since we don't know
                  // what's on the other side.  This could be a GPU that was removed via
                  // CUDA_VISIBLE_DEVICES, or NVSWITCH / P9 NPU on a system with an
                  // slightly older driver that doesn't support "GetNvlinkRemotePciInfo"
                  log_gpu.info()
                      << "GPU " << info->index << " has active NVLINK to unknown device "
                      << pci_info.busId << "(" << std::hex << pci_info.pciDeviceId
                      << "), ignoring...";
                }
              } else if(dev_type == NVML_NVLINK_DEVICE_TYPE_SWITCH) {
                // Accumulate the link bandwidth for one gpu and assume symmetry
                // across all GPUs, and all GPus have access to the NVSWITCH fabric
                info->nvswitch_bandwidth += nvlink_rate;
              } else if((info == infos[0]) &&
                        (dev_type == NVML_NVLINK_DEVICE_TYPE_IBMNPU)) {
                // TODO: use the npu_bandwidth for sysmem affinities
                // npu_bandwidth += nvlink_bandwidth;
              }
            }
          }
        }

        // query peer-to-peer access (all pairs)
        for(size_t i = 0; i < infos.size(); i++) {
          // two contexts on the same device can always "peer to peer"
          infos[i]->peers.insert(infos[i]->index);
          {
            // Gather the framebuffer bandwidth and latency from CUDA
            int memclk /*kHz*/, buswidth;
            CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
                &memclk, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, infos[i]->device));
            CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
                &buswidth, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
                infos[i]->device));
            // Account for double-data rate memories
            if(memclk > 0) {
              infos[i]->logical_peer_bandwidth[i] =
                  (250ULL * memclk * buswidth) / 1000000ULL;
              infos[i]->logical_peer_latency[i] = std::max(1ULL, 10000000ULL / memclk);
            } else {
              // HACK: if the GPU doesn't have a discrete memory, it means the system only
              // has unified host memory, so we use the C2C bandwidth as the peer
              // bandwidth
              infos[i]->logical_peer_bandwidth[i] = infos[i]->c2c_bandwidth;
              infos[i]->logical_peer_latency[i] = 200;
            }
            log_gpu.info() << "GPU #" << i
                           << " local memory: " << infos[i]->logical_peer_bandwidth[i]
                           << " MB/s, " << infos[i]->logical_peer_latency[i] << " ns";
          }
          for(size_t j = 0; j < infos.size(); j++) {
            int can_access;
            if(i == j) {
              continue;
            }
            CHECK_CU(CUDA_DRIVER_FNPTR(cuDeviceCanAccessPeer)(
                &can_access, infos[i]->device, infos[j]->device));
            if(can_access) {
              infos[i]->peers.insert(infos[j]->index);
              if(infos[i]->logical_peer_bandwidth[j] == 0) {
                // Not nvlink (otherwise this would have been enumerated
                // earlier), so assume this is NVSWITCH (if we detected nvswitch
                // earlier) or PCIe
                infos[i]->logical_peer_bandwidth[j] =
                    std::max(infos[i]->nvswitch_bandwidth,
                             std::min(infos[i]->pci_bandwidth, infos[j]->pci_bandwidth));
                infos[i]->logical_peer_latency[j] = 400;
              }
              log_gpu.info() << "p2p access from device " << infos[i]->index
                             << " to device " << infos[j]->index
                             << " bandwidth: " << infos[i]->logical_peer_bandwidth[j]
                             << " MB/s"
                             << " latency: " << infos[i]->logical_peer_latency[j]
                             << " ns";
            }
          }
        }

        // give the gpu info we assembled to the module
        m->gpu_info.swap(infos);
      }

      return m;
    }

    // do any general initialization - this is called after all configuration is
    //  complete
    void CudaModule::initialize(RuntimeImpl *runtime)
    {
      assert(config != NULL);
      Module::initialize(runtime);

      // if we are using a shared worker, create that next
      if(config->cfg_use_shared_worker) {
        shared_worker = new GPUWorker;

        if(config->cfg_use_worker_threads)
          shared_worker->start_background_thread(runtime->core_reservation_set(),
                                                 1 << 20); // hardcoded worker stack size
        else
          shared_worker->add_to_manager(&(runtime->bgwork));
      }

      // decode specific device id list if given
      std::vector<unsigned> fixed_indices;
      if(!config->cfg_gpu_idxs.empty()) {
        const char *p = config->cfg_gpu_idxs.c_str();
        while(true) {
          if(!isdigit(*p)) {
            log_gpu.fatal() << "invalid number in cuda device list: '" << p << "'";
            abort();
          }
          unsigned v = 0;
          do {
            v = (v * 10) + (*p++ - '0');
          } while(isdigit(*p));
          if(v >= gpu_info.size()) {
            log_gpu.fatal() << "requested cuda device id out of range: " << v
                            << " >= " << gpu_info.size();
            abort();
          }
          // each GPU processor must have a device of its own
          if(std::find(fixed_indices.begin(), fixed_indices.end(), v) !=
             fixed_indices.end()) {
            log_gpu.fatal() << "duplicate cuda device id in device list: " << v
                            << " (a device can be used by only one GPU processor)";
            abort();
          }
          fixed_indices.push_back(v);
          if(!*p)
            break;
          if(*p == ',') {
            p++; // skip comma and parse another integer
          } else {
            log_gpu.fatal() << "invalid separator in cuda device list: '" << p << "'";
            abort();
          }
        }
        // if num_gpus was specified, they should match
        if(config->cfg_num_gpus > 0) {
          if(config->cfg_num_gpus != static_cast<int>(fixed_indices.size())) {
            log_gpu.fatal() << "mismatch between '-ll:gpu' and '-ll:gpu_ids'";
            abort();
          }
        } else
          config->cfg_num_gpus = fixed_indices.size();
        // also disable skip count and skip busy options
        config->cfg_skip_gpu_count = 0;
        config->cfg_skip_busy_gpus = false;
      }

      gpus.resize(config->cfg_num_gpus);
      unsigned gpu_count = 0;
      // try to get cfg_num_gpus, working through the list in order
      for(size_t i = config->cfg_skip_gpu_count;
          (i < gpu_info.size()) && (static_cast<int>(gpu_count) < config->cfg_num_gpus);
          i++) {
        int idx = (fixed_indices.empty() ? i : fixed_indices[i]);

        // try to create a context and possibly check available memory - in order
        //  to be compatible with an application's use of the cuda runtime, we
        //  need this to be the device's "primary context"

        // set context flags before we create it, but it's ok to be told that
        //  it's too late (unless lmem resize is wrong)
        {
          unsigned flags = CU_CTX_SCHED_BLOCKING_SYNC;
          if(config->cfg_lmem_resize_to_max)
            flags |= CU_CTX_LMEM_RESIZE_TO_MAX;

          CUresult res =
              CUDA_DRIVER_FNPTR(cuDevicePrimaryCtxSetFlags)(gpu_info[idx]->device, flags);
          if(res != CUDA_SUCCESS) {
            bool lmem_ok;
            if(res == CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE) {
              if(config->cfg_lmem_resize_to_max) {
                unsigned act_flags = 0;
                CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxGetFlags)(&act_flags));
                lmem_ok = ((act_flags & CU_CTX_LMEM_RESIZE_TO_MAX) != 0);
              } else
                lmem_ok = true;
            } else
              lmem_ok = false;

            if(!lmem_ok) {
              REPORT_CU_ERROR(Logger::LEVEL_FATAL, "cuDevicePrimaryCtxSetFlags", res);
              abort();
            }
          }
        }

        CUcontext context;
        CUresult res =
            CUDA_DRIVER_FNPTR(cuDevicePrimaryCtxRetain)(&context, gpu_info[idx]->device);
        // a busy GPU might return INVALID_DEVICE or OUT_OF_MEMORY here
        if((res == CUDA_ERROR_INVALID_DEVICE) || (res == CUDA_ERROR_OUT_OF_MEMORY)) {
          if(config->cfg_skip_busy_gpus) {
            log_gpu.info() << "GPU " << gpu_info[idx]->device
                           << " appears to be busy (res=" << res << ") - skipping";
            continue;
          } else {
            log_gpu.fatal() << "GPU " << gpu_info[idx]->device
                            << " appears to be in use - use CUDA_VISIBLE_DEVICES, "
                               "-cuda:skipgpus, or -cuda:skipbusy to select other GPUs";
            abort();
          }
        }
        // any other error is a (unknown) problem
        CHECK_CU(res);

        if(config->cfg_min_avail_mem > 0) {
          size_t total_mem, avail_mem;
          {
            CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxPushCurrent)(context));
            CHECK_CU(CUDA_DRIVER_FNPTR(cuMemGetInfo)(&avail_mem, &total_mem));
            CUcontext popped;
            CHECK_CU(CUDA_DRIVER_FNPTR(cuCtxPopCurrent)(&popped));
            assert(popped == context);
          }
          if(avail_mem < config->cfg_min_avail_mem) {
            log_gpu.info() << "GPU " << gpu_info[idx]->device
                           << " does not have enough available memory (" << avail_mem
                           << " < " << config->cfg_min_avail_mem << ") - skipping";
            CHECK_CU(CUDA_DRIVER_FNPTR(cuDevicePrimaryCtxRelease)(gpu_info[idx]->device));
            continue;
          }
        }

        // either create a worker for this GPU or use the shared one
        GPUWorker *worker;
        if(config->cfg_use_shared_worker) {
          worker = shared_worker;
        } else {
          worker = new GPUWorker;

          if(config->cfg_use_worker_threads)
            worker->start_background_thread(runtime->core_reservation_set(),
                                            1 << 20); // hardcoded worker stack size
          else
            worker->add_to_manager(&(runtime->bgwork));
        }

        GPU *g = new GPU(this, gpu_info[idx], worker, context);

        if(!config->cfg_use_shared_worker)
          dedicated_workers[g] = worker;

        gpus[gpu_count++] = g;
      }

      // did we actually get the requested number of GPUs?
      if(static_cast<int>(gpu_count) < config->cfg_num_gpus) {
        log_gpu.fatal() << config->cfg_num_gpus << " GPUs requested, but only "
                        << gpu_count << " available!";
        assert(false);
      }

      // make sure we hear about any changes to the size of the replicated
      //  heap
      runtime->repl_heap.add_listener(rh_listener);
    }

    // create any memories provided by this module (default == do nothing)
    //  (each new MemoryImpl should use a Memory from RuntimeImpl::next_local_memory_id)
    void CudaModule::create_memories(RuntimeImpl *runtime)
    {
      Module::create_memories(runtime);

      // each GPU needs its FB memory
      if(config->cfg_fb_mem_size > 0)
        for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++)
          (*it)->create_fb_memory(runtime, config->cfg_fb_mem_size,
                                  config->cfg_fb_ib_size);

      if(config->cfg_use_dynamic_fb)
        for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++)
          (*it)->create_dynamic_fb_memory(runtime, config->cfg_dynfb_max_size);

      // Allocate and assign sysmem memories
      if(!gpus.empty()) {
        IBMemory *ib_mem = nullptr;

        if(config->cfg_zc_mem_size > 0) {
          // In order to work around a bug in 12.3 and 12.4 drivers with shareable host
          // allocations, disable the shareable path if the driver we're running on does
          // not support at least 12.5
          GPUAllocation *alloc = GPUAllocation::allocate_host(
              gpus[0], config->cfg_zc_mem_size, /*peer_enabled=*/true,
              /*shareable=*/cuda_api_version >= 12050,
              /*same_va=*/true);
          if(alloc == nullptr) {
            log_gpu.fatal() << "Insufficient zero-copy device-mappable host memory: "
                            << config->cfg_zc_mem_size << " total bytes needed";
            abort();
          }
          Memory m = runtime->next_local_memory_id();
          zcmem = new GPUZCMemory(runtime, gpus[0], m, alloc->get_dptr(),
                                  alloc->get_hptr(), config->cfg_zc_mem_size,
                                  MemoryImpl::MKIND_ZEROCOPY, Memory::Kind::Z_COPY_MEM);
          runtime->add_memory(zcmem);
        }

        if(config->cfg_zc_ib_size > 0) {
          // In order to work around a bug in 12.3 and 12.4 drivers with shareable host
          // allocations, disable the shareable path if the driver we're running on does
          // not support at least 12.5
          GPUAllocation *alloc = GPUAllocation::allocate_host(
              gpus[0], config->cfg_zc_ib_size, /*peer_enabled=*/true,
              /*shareable=*/cuda_api_version >= 12050,
              /*same_va=*/false);
          if(alloc == nullptr) {
            log_gpu.fatal() << "Insufficient ib device-mappable host memory: "
                            << config->cfg_zc_ib_size << " total bytes needed";
            abort();
          }
          Memory m = runtime->next_local_ib_memory_id();
          ib_mem =
              new IBMemory(runtime, m, config->cfg_zc_ib_size, MemoryImpl::MKIND_ZEROCOPY,
                           Memory::Z_COPY_MEM, alloc->get_hptr(), nullptr);
          ib_mem->add_module_specific(new CudaDeviceMemoryInfo(gpus[0]->context));
          runtime->add_ib_memory(ib_mem);
        }

        // add the new memories as a pinned memory to all GPUs that support unified
        // addressing (as they'll all have the same VA on the device and on the host)
        for(GPU *gpu : gpus) {
          int uva_supported = 0;
          CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)
          (&uva_supported, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, gpu->info->device);
          if(uva_supported != 0) {
            if(zcmem != nullptr) {
              gpu->pinned_sysmems.insert(zcmem->me);
            }
            if(ib_mem != nullptr) {
              gpu->pinned_sysmems.insert(ib_mem->me);
            }
          } else {
            log_gpu.warning() << "GPU #" << gpu->info->index
                              << " does not support unified addressing and thus cannot "
                                 "access allocated sysmem";
          }
        }
      }

      // a single unified (managed) memory for everybody
      if((config->cfg_uvm_mem_size > 0) && !gpus.empty()) {
        CUdeviceptr uvm_gpu_base = 0;
        {
          GPUAllocation *alloc =
              GPUAllocation::allocate_managed(gpus[0], config->cfg_uvm_mem_size);
          if(alloc == nullptr) {
            log_gpu.fatal() << "Insufficient managed memory: " << config->cfg_uvm_mem_size
                            << " total bytes needed";
            abort();
          }
          uvm_gpu_base = alloc->get_dptr();
        }

        uvm_base = reinterpret_cast<void *>(uvm_gpu_base);
        Memory m = runtime->next_local_memory_id();
        uvmmem = new GPUZCMemory(runtime, gpus[0], m, uvm_gpu_base, uvm_base,
                                 config->cfg_uvm_mem_size, MemoryImpl::MKIND_MANAGED,
                                 Memory::Kind::GPU_MANAGED_MEM);
        runtime->add_memory(uvmmem);

        // add the managed memory to any GPU capable of concurrent access
        for(GPU *gpu : gpus) {
          int concurrent_access = 0;
          CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)
          (&concurrent_access, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
           gpu->info->device);

          if(concurrent_access) {
            gpu->managed_mems.insert(uvmmem->me);
          } else {
            log_gpu.warning()
                << "GPU #" << gpu->info->index
                << " is not capable of concurrent access to managed memory!";
          }
        }
      }
    }

    template <typename Container>
    static void enumerate_ipc_entries(std::vector<CudaIpcResponseEntry> &entries,
                                      Container container)
    {
      for(typename Container::value_type const mem : container) {
        CudaIpcResponseEntry entry;
        const CudaDeviceMemoryInfo *cdm =
            mem->template find_module_specific<CudaDeviceMemoryInfo>();
        if((cdm == nullptr) || (mem->size == 0)) {
          continue;
        }
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(mem->get_direct_ptr(0, 0));
        if(dptr != 0) {
          GPUAllocation &alloc = cdm->gpu->allocations[dptr];
          entry.src_gpu_uuid = cdm->gpu->info->uuid;
          entry.mem = mem->me;
          entry.base_ptr = dptr;
          entry.size = mem->size;
          if(alloc.get_ipc_handle(entry.data.ipc_handle)) {
            entry.type = CUDA_IPC_RESPONSE_TYPE_IPC;
          }
#if CUDA_VERSION >= 12030
          else if(alloc.get_fabric_handle(entry.data.fabric.handle)) {
            entry.type = CUDA_IPC_RESPONSE_TYPE_FABRIC;
            entry.data.fabric.clique_id = cdm->gpu->info->fabric_clique;
            memcpy(entry.data.fabric.cluster_uuid.bytes,
                   cdm->gpu->info->fabric_uuid.bytes,
                   sizeof(cdm->gpu->info->fabric_uuid.bytes));
          }
#endif
          else {
            continue;
          }

          entries.push_back(entry);
        }
      }
    }

    // create any processors provided by the module (default == do nothing)
    //  (each new ProcessorImpl should use a Processor from
    //   RuntimeImpl::next_local_processor_id)
    void CudaModule::create_processors(RuntimeImpl *runtime)
    {
      Module::create_processors(runtime);

      // each GPU needs a processor
      for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++)
        (*it)->create_processor(runtime,
                                2 << 20); // TODO: don't use hardcoded stack size...
    }

    template <typename MemoryType>
    static void advise_cpu_memories_to_cpu(const std::vector<MemoryType *> &mems)
    {
      for(MemoryType *mem : mems) {
        switch(mem->kind) {
        case MemoryImpl::MKIND_GPUFB:
        case MemoryImpl::MKIND_ZEROCOPY:
        case MemoryImpl::MKIND_MANAGED:
          break;
        default:
          void *ptr = mem->get_direct_ptr(0, 0);
          if(ptr != nullptr) {
            // We're ignoring the error here as there's no real indication other than
            // pageeable memory access that cuMemAdvise will work with pageeable memory.
            // It does on some systems, not on others.  Either way, make the attempt and
            // move on
#if CUDA_VERSION < 13000
            (void)CUDA_DRIVER_FNPTR(cuMemAdvise)(
                reinterpret_cast<CUdeviceptr>(ptr), mem->size,
                CU_MEM_ADVISE_SET_PREFERRED_LOCATION, CU_DEVICE_CPU);
#else
            // Prepare for the default function change for 13.0
            CUmemLocation location;
            location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT;
            location.id = 0;
            (void)CUDA_DRIVER_FNPTR(cuMemAdvise)(
                reinterpret_cast<CUdeviceptr>(ptr), mem->size,
                CU_MEM_ADVISE_SET_PREFERRED_LOCATION, location);
#endif
          }
          break;
        }
      }
    }

    /*static*/ void CudaModule::configure_ipc_peers()
    {
      CudaModule *module = cuda_module_singleton;
      const bool enabled =
          module && module->config->cfg_use_cuda_ipc && !module->gpus.empty();
      const bool fabric = enabled && std::any_of(module->gpus.begin(), module->gpus.end(),
                                                 [](const GPU *gpu) {
                                                   return gpu->info->fabric_supported;
                                                 });
      NodeSet peers = Network::find_ipc_peers(enabled, fabric);
      if(enabled)
        module->cudaipc_pending_peers.swap(peers);
    }

    // create any DMA channels provided by the module (default == do nothing)
    void CudaModule::create_dma_channels(RuntimeImpl *runtime)
    {
      // before we create dma channels, see how many of the system memory ranges
      //  we can register with CUDA
      if(config->cfg_pin_sysmem && !gpus.empty()) {
        const std::vector<MemoryImpl *> &local_mems =
            runtime->nodes[Network::my_node_id].memories;
        // <NEW_DMA> also add intermediate buffers into local_mems
        const std::vector<IBMemory *> &local_ib_mems =
            runtime->nodes[Network::my_node_id].ib_memories;
        std::set<MemoryImpl *> all_local_mems;
        all_local_mems.insert(local_mems.begin(), local_mems.end());
        all_local_mems.insert(local_ib_mems.begin(), local_ib_mems.end());
        // </NEW_DMA>
        assert(all_local_mems.size() == (local_ib_mems.size() + local_mems.size()));
        for(MemoryImpl *mem_impl : all_local_mems) {
          // ignore FB/ZC/managed memories or anything that doesn't have a
          //   "direct" pointer
          if((mem_impl->kind == MemoryImpl::MKIND_GPUFB) ||
             (mem_impl->kind == MemoryImpl::MKIND_ZEROCOPY) ||
             (mem_impl->kind == MemoryImpl::MKIND_MANAGED))
            continue;

          // skip any memory that's over the max size limit for host
          //  registration
          if((config->cfg_hostreg_limit > 0) &&
             (mem_impl->size > config->cfg_hostreg_limit)) {
            log_gpu.info() << "memory " << mem_impl->me
                           << " is larger than hostreg limit (" << mem_impl->size << " > "
                           << config->cfg_hostreg_limit << ") - skipping registration";
            continue;
          }

          void *base = mem_impl->get_direct_ptr(0, mem_impl->size);
          if(base == 0) {
            continue;
          }

          GPUAllocation *alloc =
              GPUAllocation::register_allocation(gpus[0], base, mem_impl->size);
          if(alloc == nullptr) {
            log_gpu.info() << "failed to register mem " << mem_impl->me << " (" << base
                           << " + " << mem_impl->size << ")";
            continue;
          }

          // Make sure each gpu knows that this is a pinned sysmem it can use
          for(GPU *gpu : gpus) {
            gpu->pinned_sysmems.insert(mem_impl->me);
          }
        }
      }

      // Regardless of whether we pin the various sysmem allocations or not, we need to
      // make sure the sysmem allocations do not migrate on systems where pageable gpu
      // access is allowed
      bool has_pageable_access = false;
      for(GPU *gpu : gpus) {
        if(gpu->info->pageable_access_supported) {
          has_pageable_access = true;
        }
      }

      if(has_pageable_access) {
        advise_cpu_memories_to_cpu(runtime->nodes[Network::my_node_id].memories);
        advise_cpu_memories_to_cpu(runtime->nodes[Network::my_node_id].ib_memories);
      }

      // Until cudaipc_ready is published, only this thread accesses the peer set.
      if(!cudaipc_pending_peers.empty()) {
        const NodeSet &ipc_peers = cudaipc_pending_peers;
        log_cudaipc.info() << "Sending cuda ipc handles to " << ipc_peers.size()
                           << " peers";
        const Node &n = runtime->nodes[Network::my_node_id];
        std::vector<CudaIpcResponseEntry> entries;
        enumerate_ipc_entries(entries, n.memories);
        enumerate_ipc_entries(entries, n.ib_memories);

        size_t datalen = entries.size() * sizeof(entries[0]);
        ActiveMessage<CudaIpcImportRequest> amsg(
            ipc_peers,
            ActiveMessage<CudaIpcImportRequest>::recommended_max_payload(
                ipc_peers, entries.data(), HOST_NAME_MAX + datalen, 1, datalen, true));
#if !defined(REALM_ON_WINDOWS)
        amsg->hostid = gethostid();
        char hostname[HOST_NAME_MAX] = {};
        gethostname(hostname, sizeof(hostname));
        amsg.add_payload(hostname, sizeof(hostname));
#endif
        amsg->count = entries.size();
        amsg.add_payload(entries.data(), datalen);
        amsg.commit();

        log_cudaipc.debug() << "Sent " << entries.size() << " IPC entries";
      }
      {
        AutoLock<> al(cudaipc_mutex);
        cudaipc_ready = true;
        cudaipc_condvar.broadcast();
        while(!cudaipc_pending_peers.empty())
          cudaipc_condvar.wait();
      }

      // now actually let each GPU make its channels
      for(GPU *gpu : gpus) {
        gpu->create_dma_channels(runtime);
      }

      Module::create_dma_channels(runtime);

      if(cupti_api_fnptrs_loaded) {
        if(config->cfg_enable_cupti &&
           CUPTI_HAS_FNPTR(cuptiActivityPushExternalCorrelationId)) {
          // Wait until the clock is fully calibrated before we register the timestamp
          // callback, otherwise cupti will normalize to the wrong timestamp and the GPU
          // timings will be incorrectly translated
          CHECK_CUPTI(
              CUPTI_FNPTR(cuptiActivityRegisterTimestampCallback)(cupti_timestamp_cb));
          CHECK_CUPTI(CUPTI_FNPTR(cuptiActivityRegisterCallbacks)(
              cupti_request_buffer_cb, cupti_buffer_complete_cb));
          CHECK_CUPTI(
              CUPTI_FNPTR(cuptiActivityEnable)(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION));
          cupti_api_initialized = true;
        }
        if(config->cfg_enable_cuhook && CUPTI_HAS_FNPTR(cuptiSubscribe)) {
          Cuhook::init();
        }
      }
    }

    // create any code translators provided by the module (default == do nothing)
    void CudaModule::create_code_translators(RuntimeImpl *runtime)
    {
      Module::create_code_translators(runtime);
    }

    // if a module has to do cleanup that involves sending messages to other
    //  nodes, this must be done in the pre-detach cleanup
    void CudaModule::pre_detach_cleanup(void) {}

    // clean up any common resources created by the module - this will be called
    //  after all memories/processors/etc. have been shut down and destroyed
    void CudaModule::cleanup(void)
    {
      // clean up worker(s)
      if(shared_worker) {
#ifdef DEBUG_REALM
        shared_worker->shutdown_work_item();
#endif
        if(config->cfg_use_worker_threads)
          shared_worker->shutdown_background_thread();

        delete shared_worker;
        shared_worker = 0;
      }
      for(std::map<GPU *, GPUWorker *>::iterator it = dedicated_workers.begin();
          it != dedicated_workers.end(); it++) {
        GPUWorker *worker = it->second;

#ifdef DEBUG_REALM
        worker->shutdown_work_item();
#endif
        if(config->cfg_use_worker_threads)
          worker->shutdown_background_thread();

        delete worker;
      }
      dedicated_workers.clear();

      // and clean up anything that was needed for the replicated heap
      runtime->repl_heap.remove_listener(rh_listener);

      for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++) {
#ifdef REALM_USE_CUDART_HIJACK
        GlobalRegistrations::remove_gpu_context(*it);
#endif
        delete *it;
      }
      gpus.clear();

      Module::cleanup();
    }

    CUstream_st *CudaModule::get_task_cuda_stream()
    {
      // if we're not in a gpu task, this'll be null
      if(ThreadLocal::current_gpu_stream)
        return ThreadLocal::current_gpu_stream->get_stream();
      else
        return 0;
    }

    void CudaModule::set_task_ctxsync_required(bool is_required)
    {
      // if we're not in a gpu task, setting this will have no effect
      ThreadLocal::context_sync_required = (is_required ? 1 : 0);
    }

    static void CUDA_CB event_trigger_callback(void *userData)
    {
      UserEvent realm_event;
      realm_event.id = reinterpret_cast<Realm::Event::id_t>(userData);
      realm_event.trigger();
    }

    Event CudaModule::make_realm_event(CUevent_st *cuda_event)
    {
      CUresult res = CUDA_DRIVER_FNPTR(cuEventQuery)(cuda_event);
      if(res == CUDA_SUCCESS) {
        // This CUDA event is already completed, no need to create a new event.
        return Event::NO_EVENT;
      } else if(res != CUDA_ERROR_NOT_READY) {
        CHECK_CU(res);
      }
      UserEvent realm_event = UserEvent::create_user_event();
      bool free_stream = false;
      CUstream cuda_stream = 0;
      if(ThreadLocal::current_gpu_stream != nullptr) {
        cuda_stream = ThreadLocal::current_gpu_stream->get_stream();
      } else {
        // Create a temporary stream to push the signaling onto.  This will ensure there's
        // no direct dependency on the signaling other than the event
        CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamCreate)(&cuda_stream, CU_STREAM_NON_BLOCKING));
        free_stream = true;
      }
      CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamWaitEvent)(cuda_stream, cuda_event,
                                                    CU_EVENT_WAIT_DEFAULT));
      CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchHostFunc)(
          cuda_stream, event_trigger_callback, reinterpret_cast<void *>(realm_event.id)));
      if(free_stream) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuStreamDestroy)(cuda_stream));
      }

      return realm_event;
    }

    Event CudaModule::make_realm_event(CUstream_st *cuda_stream)
    {
      CUresult res = CUDA_DRIVER_FNPTR(cuStreamQuery)(cuda_stream);
      if(res == CUDA_SUCCESS) {
        // This CUDA stream is already completed, no need to create a new event.
        return Event::NO_EVENT;
      } else if(res != CUDA_ERROR_NOT_READY) {
        CHECK_CU(res);
      }
      UserEvent realm_event = UserEvent::create_user_event();
      CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchHostFunc)(
          cuda_stream, event_trigger_callback, reinterpret_cast<void *>(realm_event.id)));
      return realm_event;
    }

    bool CudaModule::get_cuda_device_uuid(Processor p, Uuid *uuid) const
    {
      for(const GPU *gpu : gpus) {
        if((gpu->proc->me) == p) {
          static_assert(sizeof(CUuuid) == sizeof(char) * UUID_SIZE,
                        "UUID_SIZE is not set correctly");
          memcpy(uuid, &(gpu->info->uuid), sizeof(CUuuid));
          return true;
        }
      }
      // can not find the Processor p, so return false
      return false;
    }

    bool CudaModule::get_cuda_device_id(Processor p, int *device) const
    {
      for(const GPU *gpu : gpus) {
        if((gpu->proc->me) == p) {
          *device = gpu->info->index;
          return true;
        }
      }
      // can not find the Processor p, so return false
      return false;
    }

    bool CudaModule::get_cuda_context(Processor p, CUctx_st **context) const
    {
      for(const GPU *gpu : gpus) {
        if((gpu->proc->me) == p) {
          *context = const_cast<CUcontext>(gpu->context);
          return true;
        }
      }
      // can not find the Processor p, so return false
      return false;
    }

    bool CudaModule::register_reduction(Event &event, const CudaRedOpDesc *descs,
                                        size_t num)
    {
      std::vector<GPU *> redop_gpus(num, nullptr);
      std::vector<Event> events(num, Event::NO_EVENT);

      // Double check that all specified processors are GPU processors
      for(size_t didx = 0; didx < num; didx++) {
        // Ensure there's a reduction operator available
        ReductionOpUntyped *redop_untyped =
            get_runtime()->reduce_op_table.get(descs[didx].redop_id, nullptr);
        if(redop_untyped == nullptr) {
          log_gpu.debug("Failed to find pre-registered reduction operator");
          return false;
        }
        for(GPU *g : gpus) {
          if((g->proc->me) == descs[didx].proc) {
            redop_gpus[didx] = g;
            break;
          }
        }
        if(redop_gpus[didx] == nullptr) {
          return false;
        }
      }

      bool failed_reg = false;
      for(size_t didx = 0; didx < num; didx++) {
        if(!redop_gpus[didx]->register_reduction(
               descs[didx].redop_id, descs[didx].apply_excl, descs[didx].apply_nonexcl,
               descs[didx].fold_excl, descs[didx].fold_nonexcl,
               descs[didx].apply_excl_advanced, descs[didx].apply_nonexcl_advanced,
               descs[didx].fold_excl_advanced, descs[didx].fold_nonexcl_advanced,
               descs[didx].apply_excl_transpose, descs[didx].apply_nonexcl_transpose,
               descs[didx].fold_excl_transpose, descs[didx].fold_nonexcl_transpose)) {
          failed_reg = true;
          break;
        }
        // Update everyone's view of the reduction api
        // TODO: batch this notification to reduce the number of separate messages sent
        events[didx] = get_runtime()->notify_register_reduction(descs[didx].redop_id);
      }

      event = Event::merge_events(events);

      return !failed_reg;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // struct CudaIpcImportRequest

    /*static*/ void CudaIpcImportRequest::handle_message(NodeID sender,
                                                         const CudaIpcImportRequest &args,
                                                         const void *data, size_t datalen)
    {
      const CudaIpcResponseEntry *entries = nullptr;
      CudaModule *module = cuda_module_singleton;
      if(!module)
        return;
      bool allow_ipc = Network::shared_peers.contains(sender);

      log_cudaipc.debug() << "IPC request from " << sender;

      {
        // A peer can send while this rank is still preparing local GPU mappings.
        AutoLock<> al(module->cudaipc_mutex);
        while(!module->cudaipc_ready)
          module->cudaipc_condvar.wait();
        if(!module->cudaipc_pending_peers.contains(sender))
          return;
      }

      if(args.count == 0) {
        log_cudaipc.info("Sender sent no entries to import, skipping import...");
        goto Done;
      }

#if !defined(REALM_ON_WINDOWS)
      // If shared_peers_use_network_module == false, we can safely rely on
      //  the Network::shared_peers created by ipc mailbox. Otherwise,
      //  the shared_peers could be all_peers, therefore, we try to use
      //  hostid and hostname to check if two peers are on the same physical
      //  node. However, the hostid and hostname are likely the same on containers
      //  that are not cuda ipc capable. This can lead to a failure when opening
      //  the ipc handle from another physical node, or it could succeed and we
      //  could end up getting corrupted results.
      if(allow_ipc && module->runtime->shared_peers_use_network_module) {
        char local_hostname[HOST_NAME_MAX] = {0};
        assert(datalen > sizeof(local_hostname));
        gethostname(local_hostname, sizeof(local_hostname));
        if((strncmp(local_hostname, static_cast<const char *>(data),
                    sizeof(local_hostname)) != 0) &&
           (args.hostid != gethostid())) {
          log_cudaipc.info() << "Sender " << sender
                             << " is not an ipc-capable node, skipping ipc import";
          allow_ipc = false;
        }
      }
      data = static_cast<const char *>(data) + HOST_NAME_MAX;
      datalen -= HOST_NAME_MAX;
#endif

      entries = static_cast<const CudaIpcResponseEntry *>(data);
      assert(datalen == (args.count * sizeof(CudaIpcResponseEntry)));

      // For each entry
      //  if type == fabric: find a gpu with the same clique/cluster, import it and peer
      //  access for everyone with the same clique/cluster
      //    for each gpu: add an ipc mapping
      //  if type == ipc and allow IPC:
      //    for each gpu: open_ipc(), add an ipc mapping.
      for(GPU *gpu : module->gpus) {
        for(size_t i = 0; i < args.count; i++) {
          const CudaIpcResponseEntry &entry = entries[i];
          GPU::CudaIpcMapping mapping;
          GPUAllocation *alloc = nullptr;

          mapping.src_gpu = nullptr;
          mapping.owner = sender;
          mapping.mem = entry.mem;

          for(GPU *mapping_gpu : module->gpus) {
            if(memcmp(&mapping_gpu->info->uuid, &entries[i].src_gpu_uuid,
                      sizeof(mapping_gpu->info->uuid)) == 0) {
              mapping.src_gpu = mapping_gpu;
            }
          }

          switch(entry.type) {
          case CUDA_IPC_RESPONSE_TYPE_IPC:
            if(allow_ipc) {
              alloc = GPUAllocation::open_ipc(gpu, entry.data.ipc_handle);
            }
            break;
#if CUDA_VERSION >= 12030
          case CUDA_IPC_RESPONSE_TYPE_FABRIC:
            // TODO(cperry): Seperate this out such that we can leverage the same VA
            // across all GPUs that can import this memory to reduce the import time cost
            if(gpu->info->fabric_supported &&
               (gpu->info->fabric_clique == entry.data.fabric.clique_id) &&
               (memcmp(gpu->info->fabric_uuid.bytes, entry.data.fabric.cluster_uuid.bytes,
                       sizeof(gpu->info->fabric_uuid.bytes)) == 0)) {
              alloc =
                  GPUAllocation::open_fabric(gpu, entry.data.fabric.handle, entry.size,
                                             false, false); // Should be allow_ipc
            }
            break;
#endif
          default:
            log_cudaipc.fatal("Invalid ipc entry type received: %d",
                              static_cast<int>(entry.type));
            break;
          }

          if(alloc != nullptr) {
            AutoLock<> al(module->cudaipc_mutex);

            if(alloc->get_hptr() != nullptr) {
              gpu->pinned_sysmems.insert(entry.mem);
            }

            mapping.local_base = alloc->get_dptr();
            mapping.address_offset = entry.base_ptr - alloc->get_dptr();

            // A rank can export several GPUs, and each GPU can export several
            // memories (e.g. framebuffer and intermediate buffers). Isolate GPUs
            // while sharing a counter and pool across one GPU's memory mappings.
            GPU::IpcStreamKey key;
            key.first = sender;
            memcpy(key.second.data(), entry.src_gpu_uuid.bytes, key.second.size());
            GPU::IpcStreamPool &pool = gpu->cudaipc_streams[key];
            if(pool.streams.empty()) {
              AutoGPUContext ag(gpu);
              for(unsigned k = 0; k < gpu->p2p_streams_per_peer; k++)
                pool.streams.push_back(new GPUStream(
                    gpu, gpu->worker, gpu->module->config->cfg_dma_stream_priority));
            }
            mapping.stream_pool = &pool;
            gpu->cudaipc_mappings.push_back(mapping);
          } else {
            log_cudaipc.info("Unable to import given memory from sender %u",
                             static_cast<unsigned>(sender));
          }
        }
      }

    Done:
    {
      // Empty or unimportable announcements complete the exchange too.
      AutoLock<> al(module->cudaipc_mutex);
      module->cudaipc_pending_peers.remove(sender);
      if(module->cudaipc_pending_peers.empty())
        module->cudaipc_condvar.signal();
    }
    }

    ActiveMessageHandlerReg<CudaIpcImportRequest> cuda_ipc_request_handler;

    GPUAllocation::GPUAllocation(GPUAllocation &&other) noexcept
      : gpu(other.gpu)
      , dev_ptr(other.dev_ptr)
      , host_ptr(other.host_ptr)
      , size(other.size)
      , deleter(other.deleter)
      , mmap_handle(other.mmap_handle)
      , owns_va(other.owns_va)
      , has_ipc_handle(other.has_ipc_handle)
      , ipc_handle(other.ipc_handle)
    {
      other.gpu = nullptr;
      other.dev_ptr = 0;
      other.host_ptr = nullptr;
      other.size = 0;
      other.deleter = nullptr;
      other.mmap_handle = 0;
      other.owns_va = false;
      other.has_ipc_handle = false;
    }

    GPUAllocation &GPUAllocation::operator=(GPUAllocation &&other) noexcept
    {
      if(this != &other) {
        if(deleter != nullptr) {
          deleter(*this);
        }

        gpu = other.gpu;
        dev_ptr = other.dev_ptr;
        host_ptr = other.host_ptr;
        size = other.size;
        deleter = other.deleter;
        mmap_handle = other.mmap_handle;
        owns_va = other.owns_va;
        has_ipc_handle = other.has_ipc_handle;
        ipc_handle = other.ipc_handle;

        other.gpu = nullptr;
        other.dev_ptr = 0;
        other.host_ptr = nullptr;
        other.size = 0;
        other.deleter = nullptr;
        other.mmap_handle = 0;
        other.owns_va = false;
        other.has_ipc_handle = false;
      }
      return *this;
    }

    GPUAllocation::~GPUAllocation()
    {
      if(deleter != nullptr) {
        deleter(*this);
      }
    }

    OsHandle GPUAllocation::get_os_handle() const
    {
      OsHandle handle = Realm::INVALID_OS_HANDLE;
      if(mmap_handle != 0) {
        CUresult res = CUDA_SUCCESS;
#if defined(REALM_ON_WINDOWS)
        CUmemAllocationHandleType handle_type = CU_MEM_HANDLE_TYPE_WIN32;
#else
        CUmemAllocationHandleType handle_type = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#endif
        res = CUDA_DRIVER_FNPTR(cuMemExportToShareableHandle)(&handle, mmap_handle,
                                                              handle_type, 0);
        if(res == CUDA_SUCCESS) {
          REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemExportToShareableHandle", res);
        }
      }
      return handle;
    }

#if CUDA_VERSION >= 12030
    bool GPUAllocation::get_fabric_handle(CUmemFabricHandle &handle) const
    {
      CUresult res = CUDA_SUCCESS;
      if(mmap_handle == 0) {
        return false;
      }
      res = CUDA_DRIVER_FNPTR(cuMemExportToShareableHandle)(&handle, mmap_handle,
                                                            CU_MEM_HANDLE_TYPE_FABRIC, 0);
      if(res != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemExportToShareableHandle", res);
      }
      return res == CUDA_SUCCESS;
    }
#endif

    /*static*/ void *GPUAllocation::get_win32_shared_attributes(void)
    {
#if defined(REALM_IS_WINDOWS)
      // If we require a win32 handle type, then set the security descriptor
      static OBJECT_ATTRIBUTES objAttributes;
      static bool objAttributesConfigured = false;

      // TODO: Should put this in a std::call_once?  Current uses are only
      // single-threaded.
      if(!objAttributesConfigured) {
        // This default security descriptor is fairly permissive and should be tuned
        // properly
        const char sddl[] = "D:P(OA;;GARCSDWDWOCCDCLCSWLODTWPRPCRFA;;;WD)";
        PSECURITY_DESCRIPTOR secDesc;

        if(!ConvertStringSecurityDescriptorToSecurityDescriptorA(sddl, SDDL_REVISION_1,
                                                                 &secDesc, NULL)) {
          log_gpu.info("Failed to create security descriptor: (%d)", GetLastError());
          return nullptr;
        }

        InitializeObjectAttributes(&objAttributes, NULL, 0, NULL, secDesc);
        objAttributesConfigured = true;
      }
      return &objAttributes;
#else
      return nullptr;
#endif
    }

    /*static*/ GPUAllocation *
    GPUAllocation::allocate_dev(GPU *gpu, size_t size, bool peer_enabled, bool shareable)
    {
      GPUAllocation alloc;
      AutoGPUContext agc(gpu);
      alloc.size = size;
      alloc.gpu = gpu;
      alloc.deleter = &GPUAllocation::cuda_malloc_free;
      if(CUDA_DRIVER_FNPTR(cuMemAlloc)(&alloc.dev_ptr, alloc.size) != CUDA_SUCCESS) {
        return nullptr;
      }

      if(shareable) {
        alloc.has_ipc_handle = true;
        CHECK_CU(CUDA_DRIVER_FNPTR(cuIpcGetMemHandle)(&alloc.ipc_handle, alloc.dev_ptr));
      }

      return &gpu->add_allocation(std::move(alloc));
    }

    /*static*/ GPUAllocation *
    GPUAllocation::allocate_mmap(GPU *gpu, const CUmemAllocationProp &prop, size_t size,
                                 CUdeviceptr vaddr /*= 0*/, bool peer_enabled /*= true*/)
    {
      CUresult ret = CUDA_SUCCESS;
      GPUAllocation alloc;
#if CUDA_VERSION >= 12030
      bool map_host = prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
#else
      bool map_host = false;
#endif

      size = GPUAllocation::align_size(prop, size);

      ret = CUDA_DRIVER_FNPTR(cuMemCreate)(&alloc.mmap_handle, size, &prop, 0);
      if(ret != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemCreate", ret);
        return nullptr;
      }

      ret = alloc.map_allocation(gpu, alloc.mmap_handle, size, vaddr, 0, peer_enabled,
                                 map_host);
      if(ret != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemMap", ret);
        return nullptr;
      }

      return &gpu->add_allocation(std::move(alloc));
    }

    /*static*/ GPUAllocation *GPUAllocation::allocate_host(GPU *gpu, size_t size,
                                                           bool peer_enabled /*= true*/,
                                                           bool shareable /*= true*/,
                                                           bool same_va /*= true*/)
    {
      CUresult ret = CUDA_SUCCESS;
      GPUAllocation alloc;
      AutoGPUContext ac(gpu);
      unsigned int cuda_flags = CU_MEMHOSTALLOC_DEVICEMAP;

      if(shareable) {
#if CUDA_VERSION >= 12030
        int numa = -1;
        GPUAllocation *shared_alloc = nullptr;
        if((CUDA_SUCCESS ==
            CUDA_DRIVER_FNPTR(cuDeviceGetAttribute)(
                &numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, gpu->info->device)) &&
           (numa >= 0)) {
          CUmemAllocationProp mem_prop;
          memset(&mem_prop, 0, sizeof(mem_prop));
          mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
          mem_prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
          mem_prop.location.id = numa;
          mem_prop.win32HandleMetaData = GPUAllocation::get_win32_shared_attributes();

          // Try fabric first.  This can fail for a number of reasons, but most commonly,
          // it's because the application isn't bound to an IMEX channel
          if(gpu->info->fabric_supported) {
#if CUDA_VERSION >= 12030
            mem_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
#endif
            shared_alloc = allocate_mmap(gpu, mem_prop, size, 0, peer_enabled);
            if(shared_alloc != nullptr) {
              return shared_alloc;
            }
          }

          // Fallback to OS handle.
#if defined(REALM_ON_WINDOWS)
          mem_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_WIN32;
#else
          mem_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#endif

          shared_alloc = allocate_mmap(gpu, mem_prop, size, 0, peer_enabled);
          if(shared_alloc != nullptr) {
            return shared_alloc;
          }
          // Fallback to non-shareable if, for some reason, the platform cannot allocate
          // the memory
        }
#endif
      }

      if(peer_enabled) {
        cuda_flags |= CU_MEMHOSTALLOC_PORTABLE;
      }
      alloc.size = size;
      alloc.gpu = gpu;
      alloc.deleter = &GPUAllocation::cuda_malloc_host_free;

      ret = CUDA_DRIVER_FNPTR(cuMemHostAlloc)(&alloc.host_ptr, size, cuda_flags);
      if(ret != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemHostAlloc", ret);
        return nullptr;
      }
      CHECK_CU(CUDA_DRIVER_FNPTR(cuMemHostGetDevicePointer)(&alloc.dev_ptr,
                                                            alloc.host_ptr, 0));

      return &gpu->add_allocation(std::move(alloc));
    }

    /*static*/ GPUAllocation *GPUAllocation::allocate_managed(GPU *gpu, size_t size)
    {
      CUresult ret = CUDA_SUCCESS;
      GPUAllocation alloc;
      AutoGPUContext ac(gpu);
      alloc.size = size;
      alloc.gpu = gpu;
      alloc.deleter = &GPUAllocation::cuda_malloc_free;

      ret = CUDA_DRIVER_FNPTR(cuMemAllocManaged)(&alloc.dev_ptr, size,
                                                 CU_MEM_ATTACH_GLOBAL);
      if(ret != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemAllocManaged", ret);
        return nullptr;
      }
      alloc.host_ptr = reinterpret_cast<void *>(alloc.dev_ptr);

      return &gpu->add_allocation(std::move(alloc));
    }

    /*static*/ GPUAllocation *
    GPUAllocation::register_allocation(GPU *gpu, void *ptr, size_t size,
                                       bool peer_enabled /*= true*/)
    {
      CUresult ret = CUDA_SUCCESS;
      CUdeviceptr dev_ptr = 0;
      GPUAllocation alloc;
      AutoGPUContext ac(gpu);
      unsigned int cuda_flags = CU_MEMHOSTREGISTER_DEVICEMAP;

      if(peer_enabled) {
        cuda_flags |= CU_MEMHOSTREGISTER_PORTABLE;
      }

      alloc.size = size;
      alloc.gpu = gpu;
      alloc.deleter = &GPUAllocation::cuda_register_free;

      ret = CUDA_DRIVER_FNPTR(cuMemHostGetDevicePointer)(&dev_ptr, ptr, 0);
      if(ret != CUDA_SUCCESS) {
        // Not a CUDA registered address, so register it!
        ret = CUDA_DRIVER_FNPTR(cuMemHostRegister)(ptr, size, cuda_flags);
        if(ret != CUDA_SUCCESS) {
          REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemHostRegister", ret);
          return nullptr;
        }
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemHostGetDevicePointer)(&alloc.dev_ptr, ptr, 0));
        alloc.host_ptr = ptr;
        alloc.owns_va = true;
      } else {
        // This allocation is already registered, so check if the allocation range is
        // actually pinned, then track it without releasing it ourselves (weak_ptr
        // semantics)
        size_t registered_size = 0;
        CUdeviceptr base_addr = 0;
        void *values[] = {(void *)&base_addr, (void *)&registered_size};
        CUpointer_attribute attrs[] = {CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                                       CU_POINTER_ATTRIBUTE_RANGE_SIZE};
        ret = CUDA_DRIVER_FNPTR(cuPointerGetAttributes)(sizeof(attrs) / sizeof(attrs[0]),
                                                        attrs, values, alloc.dev_ptr);
        if(ret != CUDA_SUCCESS) {
          REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuPointerGetAttributes", ret);
          return nullptr;
        }
        if((registered_size - (alloc.dev_ptr - base_addr)) < size) {
          log_gpu.info()
              << "Requested registered memory is already mapped, but requested "
                 "size is too large";
          return nullptr;
        }
        alloc.dev_ptr = dev_ptr;
        alloc.host_ptr = ptr;
        alloc.owns_va = false; // Don't free this VA, as it is managed externally
      }

      return &gpu->add_allocation(std::move(alloc));
    }

    /*static*/ GPUAllocation *GPUAllocation::open_ipc(GPU *gpu,
                                                      const CUipcMemHandle &mem_hdl)
    {
      CUresult ret = CUDA_SUCCESS;
      GPUAllocation alloc;
      AutoGPUContext ac(gpu);
      alloc.deleter = &GPUAllocation::cuda_ipc_free;
      alloc.gpu = gpu;
      ret = CUDA_DRIVER_FNPTR(cuIpcOpenMemHandle)(&alloc.dev_ptr, mem_hdl,
                                                  CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
      if(ret != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuIpcOpenMemHandle", ret);
        return nullptr;
      }
      CHECK_CU(
          CUDA_DRIVER_FNPTR(cuMemGetAddressRange)(nullptr, &alloc.size, alloc.dev_ptr));

      return &gpu->add_allocation(std::move(alloc));
    }

    /*static*/ GPUAllocation *GPUAllocation::open_handle(GPU *gpu, OsHandle hdl,
                                                         size_t size,
                                                         bool peer_enabled /*= true*/)
    {
      GPUAllocation alloc;
      CUmemGenericAllocationHandle cuda_hdl;
      CUmemAllocationProp mem_prop{};
      bool map_host = false;
      void *casted_handle = reinterpret_cast<void *>(static_cast<uintptr_t>(hdl));
#if defined(REALM_ON_WINDOWS)
      CUmemAllocationHandleType handle_type = CU_MEM_HANDLE_TYPE_WIN32;
#else
      CUmemAllocationHandleType handle_type = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#endif

      CHECK_CU(CUDA_DRIVER_FNPTR(cuMemImportFromShareableHandle)(&cuda_hdl, casted_handle,
                                                                 handle_type));
      CHECK_CU(
          CUDA_DRIVER_FNPTR(cuMemGetAllocationPropertiesFromHandle)(&mem_prop, cuda_hdl));
#if CUDA_VERSION >= 12030
      map_host = (mem_prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA);
#endif

      if(alloc.map_allocation(gpu, cuda_hdl, size, 0, 0, peer_enabled, map_host) !=
         CUDA_SUCCESS) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemRelease)(cuda_hdl));
        return nullptr;
      }

      alloc.mmap_handle = cuda_hdl;

      return &gpu->add_allocation(std::move(alloc));
    }

#if CUDA_VERSION >= 12030
    /*static*/ GPUAllocation *
    GPUAllocation::open_fabric(GPU *gpu, const CUmemFabricHandle &hdl, size_t size,
                               bool peer_enabled /*= true*/, bool is_local /* = false*/)
    {
      GPUAllocation alloc;
      CUmemGenericAllocationHandle cuda_hdl;
      CUmemAllocationProp mem_prop{};
      CUmemAllocationHandleType handle_type = CU_MEM_HANDLE_TYPE_FABRIC;

      CUresult res = CUDA_DRIVER_FNPTR(cuMemImportFromShareableHandle)(
          &cuda_hdl, const_cast<void *>(reinterpret_cast<const void *>(&hdl)),
          handle_type);
      if(res != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemImportFromShareableHandle", res);
        return nullptr;
      }

      CHECK_CU(
          CUDA_DRIVER_FNPTR(cuMemGetAllocationPropertiesFromHandle)(&mem_prop, cuda_hdl));

      // Unfortunately HOST_NUMA memory cannot be mapped to the CPU if it exists on
      // another node, only to the GPU.

      if(alloc.map_allocation(
             gpu, cuda_hdl, size, 0, 0, peer_enabled,
             is_local && (mem_prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA)) !=
         CUDA_SUCCESS) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemRelease)(cuda_hdl));
        return nullptr;
      }

      alloc.mmap_handle = cuda_hdl;

      return &gpu->add_allocation(std::move(alloc));
    }
#endif

    CUresult GPUAllocation::map_allocation(GPU *gpu, CUmemGenericAllocationHandle handle,
                                           size_t size, CUdeviceptr vaddr /*= 0*/,
                                           size_t offset /*= 0*/,
                                           bool peer_enabled /*= false*/,
                                           bool map_host /*= false*/)
    {
      CUresult res = CUDA_SUCCESS;
      std::vector<CUmemAccessDesc> desc;

      this->gpu = gpu;
      this->size = size;
      dev_ptr = vaddr;
      owns_va = vaddr == 0;
      deleter = &GPUAllocation::cuda_memmap_free;

      if(vaddr == 0) {
        res = CUDA_DRIVER_FNPTR(cuMemAddressReserve)(&dev_ptr, size, 0ULL, 0ULL, 0ULL);
        if(res != CUDA_SUCCESS) {
          REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemAddressReserve", res);
          goto Done;
        }
      }

      res = CUDA_DRIVER_FNPTR(cuMemMap)(dev_ptr, size, 0, handle, offset);
      if(res != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemMap", res);
        goto Done;
      }

      if(map_host) {
#if CUDA_VERSION >= 12030
        // map the host memory to all GPUs
        size_t peer_offset = 0;
        desc.resize(gpu->module->gpus.size() + 1);
        for(GPU *peer_gpu : gpu->module->gpus) {
          desc[peer_offset].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          desc[peer_offset].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
          desc[peer_offset].location.id = peer_gpu->info->index;
          peer_offset++;
        }
        // Map this to the CPU as well!
        desc.back().flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        desc.back().location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        desc.back().location.id = 0;
#else
        res = CUDA_ERROR_NOT_SUPPORTED;
        goto Done;
#endif // CUDA_VERSION >= 12000
      } else {
        if(!peer_enabled) {
          desc.resize(1);
          desc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          desc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
          desc[0].location.id = gpu->info->index;
        } else {
          size_t peer_offset = 0;
          desc.resize(gpu->info->peers.size());
          for(int peer_idx : gpu->info->peers) {
            desc[peer_offset].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            desc[peer_offset].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            desc[peer_offset].location.id = peer_idx;
            peer_offset++;
          }
        }
      }

      res = CUDA_DRIVER_FNPTR(cuMemSetAccess)(dev_ptr, size, desc.data(), desc.size());
      if(res != CUDA_SUCCESS) {
        REPORT_CU_ERROR(Logger::LEVEL_INFO, "cuMemSetAccess", res);
        goto Done;
      }

      if(map_host) {
        host_ptr = reinterpret_cast<void *>(dev_ptr);
      }

    Done:
      if(res != CUDA_SUCCESS) {
        deleter(*this);
      }

      return res;
    }

    /*static*/ size_t GPUAllocation::align_size(const CUmemAllocationProp &prop,
                                                size_t size)
    {
      size_t granularity = 0;
      CHECK_CU(CUDA_DRIVER_FNPTR(cuMemGetAllocationGranularity)(
          &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
      // Round up size to the recommended granularity
      return (size + granularity - 1) & ~(granularity - 1);
    }

    /*static*/ void GPUAllocation::cuda_malloc_free(GPUAllocation &alloc)
    {
      if(alloc.dev_ptr != 0) {
        AutoGPUContext ac(alloc.gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemFree)(alloc.dev_ptr));
        alloc.host_ptr = nullptr;
        alloc.dev_ptr = 0;
      }
    }
    /*static*/ void GPUAllocation::cuda_malloc_host_free(GPUAllocation &alloc)
    {
      if(alloc.host_ptr != nullptr) {
        AutoGPUContext ac(alloc.gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemFreeHost)(alloc.host_ptr));
        alloc.host_ptr = nullptr;
        alloc.dev_ptr = 0;
      }
    }
    /*static*/ void GPUAllocation::cuda_register_free(GPUAllocation &alloc)
    {
      if((alloc.host_ptr != nullptr) && alloc.owns_va) {
        AutoGPUContext ac(alloc.gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemHostUnregister)(alloc.host_ptr));
        alloc.host_ptr = nullptr;
        alloc.dev_ptr = 0;
      }
    }
    /*static*/ void GPUAllocation::cuda_ipc_free(GPUAllocation &alloc)
    {
      if(alloc.dev_ptr != 0) {
        AutoGPUContext ac(alloc.gpu);
        CHECK_CU(CUDA_DRIVER_FNPTR(cuIpcCloseMemHandle)(alloc.dev_ptr));
        alloc.dev_ptr = 0;
      }
    }
    /*static*/ void GPUAllocation::cuda_memmap_free(GPUAllocation &alloc)
    {
      if(alloc.mmap_handle != 0) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemRelease)(alloc.mmap_handle));
        alloc.mmap_handle = 0;
      }
      if(alloc.dev_ptr != 0) {
        CHECK_CU(CUDA_DRIVER_FNPTR(cuMemUnmap)(alloc.dev_ptr, alloc.size));
        if(alloc.owns_va) {
          CHECK_CU(CUDA_DRIVER_FNPTR(cuMemAddressFree)(alloc.dev_ptr, alloc.size));
        }
        alloc.dev_ptr = 0;
        alloc.host_ptr = nullptr;
      }
    }

  }; // namespace Cuda
};   // namespace Realm
