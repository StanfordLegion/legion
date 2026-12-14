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

#include "realm/hip/hip_module.h"
#include "realm/hip/hip_internal.h"
#include "realm/hip/hip_access.h"

#include "realm/tasks.h"
#include "realm/logging.h"
#include "realm/cmdline.h"
#include "realm/event_impl.h"
#include "realm/idx_impl.h"

#include "realm/transfer/lowlevel_dma.h"
#include "realm/transfer/channel.h"
#include "realm/transfer/ib_memory.h"

#include "realm/mutex.h"
#include "realm/utils.h"

#ifdef REALM_USE_VALGRIND_ANNOTATIONS
#include <valgrind/memcheck.h>
#endif

#include <stdio.h>
#include <string.h>
#include <dlfcn.h>
#include <math.h>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <utility>

#define IS_DEFAULT_STREAM(stream) ((stream) == 0)

extern const unsigned char realm_hip_fatbin[];
namespace Realm {

  extern Logger log_taskreg;

  namespace Hip {

    Logger log_gpu("hip");
    Logger log_gpudma("hipdma");
    Logger log_cudart("cudart");
    Logger log_hipipc("hipipc");

    Logger log_stream("hipstream");
    hipError_t hip_init_code = hipErrorUnknown;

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
      CHECK_HIP(hipStreamCreateWithPriority(&stream, hipStreamNonBlocking, abs_priority));
      log_stream.info() << "stream created: gpu=" << gpu << " stream=" << stream
                        << " priority=" << abs_priority;
    }

    GPUStream::~GPUStream(void)
    {
      // log_stream.info() << "HIP stream " << stream << " destroyed - max copies = "
      // 			<< pending_copies.capacity() << ", max events = " <<
      // pending_events.capacity();

      CHECK_HIP(hipStreamDestroy(stream));
    }

    GPU *GPUStream::get_gpu(void) const { return gpu; }

    hipStream_t GPUStream::get_stream(void) const { return stream; }

    void GPUStream::add_fence(GPUWorkFence *fence)
    {
      hipEvent_t e = gpu->event_pool.get_event();

      CHECK_HIP(hipEventRecord(e, stream));

      log_stream.debug() << "HIP fence event " << e << " recorded on stream " << stream
                         << " (GPU " << gpu << ")";

      add_event(e, fence, 0);
    }

    void GPUStream::add_start_event(GPUWorkStart *start)
    {
      hipEvent_t e = gpu->event_pool.get_event();

      CHECK_HIP(hipEventRecord(e, stream));

      log_stream.debug() << "HIP start event " << e << " recorded on stream " << stream
                         << " (GPU " << gpu << ")";

      // record this as a start event
      add_event(e, 0, 0, start);
    }

    void GPUStream::add_notification(GPUCompletionNotification *notification)
    {
      hipEvent_t e = gpu->event_pool.get_event();

      CHECK_HIP(hipEventRecord(e, stream));

      add_event(e, 0, notification);
    }

    void GPUStream::add_event(hipEvent_t event, GPUWorkFence *fence,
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
        hipEvent_t e = gpu->event_pool.get_event();

        CHECK_HIP(hipEventRecord(e, (*it)->get_stream()));

        log_stream.debug() << "HIP stream " << stream << " waiting on stream "
                           << (*it)->get_stream() << " (GPU " << gpu << ")";

        CHECK_HIP(hipStreamWaitEvent(stream, e, 0));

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
      hipEvent_t event;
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
        hipError_t res = hipEventQuery(event);

        if(res == hipErrorNotReady)
          return true; // oldest event hasn't triggered - check again later

        // no other kind of error is expected
        if(res != hipSuccess) {
          const char *ename = 0;
          const char *estr = 0;
          ename = hipGetErrorName(res);
          estr = hipGetErrorString(res);
          log_gpu.fatal() << "HIP error reported on GPU " << gpu->info->index << ": "
                          << estr << " (" << ename << ")";
          assert(0);
        }

        log_stream.debug() << "HIP event " << event << " triggered on stream " << stream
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

    void GPU::create_dma_channels(Realm::RuntimeImpl *r)
    {
      // if we don't have any framebuffer memory, we can't do any DMAs
      if(!fbmem)
        return;

      r->add_dma_channel(new GPUChannel(this, XFER_GPU_IN_FB, &r->bgwork));
      r->add_dma_channel(new GPUfillChannel(this, &r->bgwork));
      r->add_dma_channel(new GPUreduceChannel(this, &r->bgwork));
      r->add_dma_channel(new GPUIndirectChannel(this, XFER_GPU_SC_IN_FB, &r->bgwork));
      // treat managed mem like pinned sysmem on the assumption that most data
      //  is usually in system memory
      if(!pinned_sysmems.empty() || !managed_mems.empty()) {
        r->add_dma_channel(new GPUChannel(this, XFER_GPU_TO_FB, &r->bgwork));
        r->add_dma_channel(new GPUChannel(this, XFER_GPU_FROM_FB, &r->bgwork));
      } else {
        log_gpu.warning() << "GPU " << proc->me << " has no accessible system memories!?";
      }

      // only create a p2p channel if we have peers (and an fb)
      if(!peer_fbs.empty() || !hipipc_mappings.empty()) {
        r->add_dma_channel(new GPUChannel(this, XFER_GPU_PEER_FB, &r->bgwork));
        r->add_dma_channel(new GPUIndirectChannel(this, XFER_GPU_SC_PEER_FB, &r->bgwork));
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUWorkFence

    GPUWorkFence::GPUWorkFence(Realm::Operation *op)
      : Realm::Operation::AsyncWorkItem(op)
    {}

    void GPUWorkFence::mark_finished(bool successful)
    {
      if(op->wants_gpu_work_start()) {
        op->add_gpu_work_end(Clock::current_time_in_nanoseconds());
      }
      AsyncWorkItem::mark_finished(successful);
    }

    void GPUWorkFence::request_cancellation(void)
    {
      // ignored - no way to shoot down HIP work
    }

    void GPUWorkFence::print(std::ostream &os) const { os << "GPUWorkFence"; }

    void GPUWorkFence::enqueue_on_stream(GPUStream *stream)
    {
      if(stream->get_gpu()->module->config->cfg_fences_use_callbacks) {
        CHECK_HIP(
            hipStreamAddCallback(stream->get_stream(), &cuda_callback, (void *)this, 0));
      } else {
        stream->add_fence(this);
      }
    }

    /*static*/ void GPUWorkFence::cuda_callback(hipStream_t stream, hipError_t res,
                                                void *data)
    {
      GPUWorkFence *me = (GPUWorkFence *)data;

      assert(res == hipSuccess);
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
        CHECK_HIP(hipStreamAddCallback(stream->get_stream(), &cuda_start_callback,
                                       (void *)this, 0));
      } else {
        stream->add_start_event(this);
      }
    }

    void GPUWorkStart::mark_gpu_work_start()
    {
      op->mark_gpu_work_start();
      mark_finished(true);
    }

    /*static*/ void GPUWorkStart::cuda_start_callback(hipStream_t stream, hipError_t res,
                                                      void *data)
    {
      GPUWorkStart *me = (GPUWorkStart *)data;
      assert(res == hipSuccess);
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

      // TODO: measure how much benefit is derived from CU_EVENT_DISABLE_TIMING and
      //  consider using them for completion callbacks
      for(int i = 0; i < init_size; i++)
        CHECK_HIP(hipEventCreateWithFlags(&available_events[i], hipEventDefault));
    }

    void GPUEventPool::empty_pool(void)
    {
      // shouldn't be any events running around still
      assert((current_size + external_count) == total_size);
      if(external_count)
        log_stream.warning() << "Application leaking " << external_count << " hip events";

      for(int i = 0; i < current_size; i++)
        CHECK_HIP(hipEventDestroy(available_events[i]));

      current_size = 0;
      total_size = 0;

      // free internal vector storage
      std::vector<hipEvent_t>().swap(available_events);
    }

    hipEvent_t GPUEventPool::get_event(bool external)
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
          CHECK_HIP(hipEventCreateWithFlags(&available_events[i], hipEventDefault));
      }

      if(external)
        external_count++;

      return available_events[--current_size];
    }

    void GPUEventPool::return_event(hipEvent_t e, bool external)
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

    ContextSynchronizer::ContextSynchronizer(GPU *_gpu, int _device_id,
                                             CoreReservationSet &crs, int _max_threads)
      : gpu(_gpu)
      , device_id(_device_id)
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

      std::string name = stringbuilder() << "GPU ctxsync " << device_id;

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

        log_stream.debug() << "starting ctx sync: ctx=" << device_id;

        {
          AutoGPUContext agc(gpu);

          hipError_t res = hipDeviceSynchronize();

          // complain loudly about any errors
          if(res != hipSuccess) {
            const char *ename = 0;
            const char *estr = 0;
            ename = hipGetErrorName(res);
            estr = hipGetErrorString(res);
            log_gpu.fatal() << "HIP error reported on GPU " << gpu->info->index << ": "
                            << estr << " (" << ename << ")";
            abort();
          }
        }

        log_stream.debug() << "finished ctx sync: ctx=" << device_id;

        // mark all the fences complete
        while(!my_fences.empty()) {
          GPUWorkFence *fence = my_fences.pop_front();
          fence->mark_finished(true /*successful*/);
        }

        // and go back around for more...
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUTaskScheduler<T>

    // we want to subclass the scheduler to replace the execute_task method, but we also
    // want to
    //  allow the use of user or kernel threads, so we apply a bit of template magic
    //  (which only works because the constructors for the KernelThreadTaskScheduler and
    //  UserThreadTaskScheduler classes have the same prototypes)

    template <typename T>
    class GPUTaskScheduler : public T {
    public:
      GPUTaskScheduler(Processor _proc, Realm::CoreReservation &_core_rsrv,
                       GPUProcessor *_gpu_proc);

      virtual ~GPUTaskScheduler(void);

    protected:
      virtual bool execute_task(Task *task);
      virtual void execute_internal_task(InternalTask *task);

      // might also need to override the thread-switching methods to keep TLS up to date

      GPUProcessor *gpu_proc;
    };

    template <typename T>
    GPUTaskScheduler<T>::GPUTaskScheduler(Processor _proc,
                                          Realm::CoreReservation &_core_rsrv,
                                          GPUProcessor *_gpu_proc)
      : T(_proc, _core_rsrv)
      , gpu_proc(_gpu_proc)
    {
      // nothing else
    }

    template <typename T>
    GPUTaskScheduler<T>::~GPUTaskScheduler(void)
    {}

    namespace ThreadLocal {
      static thread_local GPUProcessor *current_gpu_proc = 0;
      static thread_local GPUStream *current_gpu_stream = 0;
      static thread_local std::set<GPUStream *> *created_gpu_streams = 0;
      static thread_local int context_sync_required = 0;
    }; // namespace ThreadLocal

    template <typename T>
    bool GPUTaskScheduler<T>::execute_task(Task *task)
    {
      // use TLS to make sure that the task can find the current GPU processor when it
      // makes
      //  HIP RT calls
      // TODO: either eliminate these asserts or do TLS swapping when using user threads
      assert(ThreadLocal::current_gpu_proc == 0);
      ThreadLocal::current_gpu_proc = gpu_proc;

      // push the HIP context for this GPU onto this thread
      gpu_proc->gpu->push_context();

      // bump the current stream
      // TODO: sanity-check whether this even works right when GPU tasks suspend
      assert(ThreadLocal::current_gpu_stream == 0);
      GPUStream *s = gpu_proc->gpu->get_next_task_stream();
      ThreadLocal::current_gpu_stream = s;
      assert(!ThreadLocal::created_gpu_streams);

      // a task can force context sync on task completion either on or off during
      //  execution, so use -1 as a "no preference" value
      ThreadLocal::context_sync_required = -1;

      // we'll use a "work fence" to track when the kernels launched by this task actually
      //  finish - this must be added to the task _BEFORE_ we execute
      GPUWorkFence *fence = new GPUWorkFence(task);
      task->add_async_work_item(fence);

      // event to record the GPU start time for the task, if requested
      if(task->wants_gpu_work_start()) {
        GPUWorkStart *start = new GPUWorkStart(task);
        task->add_async_work_item(start);
        start->enqueue_on_stream(s);
      }

      bool ok = T::execute_task(task);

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
      if(gpu_proc->gpu->module->config->cfg_task_context_sync < 0) {
        gpu_proc->gpu->module->config->cfg_task_context_sync = 1;
      }

      if((ThreadLocal::context_sync_required > 0) ||
         ((ThreadLocal::context_sync_required < 0) &&
          gpu_proc->gpu->module->config->cfg_task_context_sync))
        gpu_proc->ctxsync.add_fence(fence);
      else
        fence->enqueue_on_stream(s);

        // A useful debugging macro
#ifdef FORCE_GPU_STREAM_SYNCHRONIZE
      CHECK_HIP(hipStreamSynchronize(s->get_stream()));
#endif

      // pop the HIP context for this GPU back off
      gpu_proc->gpu->pop_context();

      assert(ThreadLocal::current_gpu_proc == gpu_proc);
      ThreadLocal::current_gpu_proc = 0;
      assert(ThreadLocal::current_gpu_stream == s);
      ThreadLocal::current_gpu_stream = 0;

      return ok;
    }

    template <typename T>
    void GPUTaskScheduler<T>::execute_internal_task(InternalTask *task)
    {
      // use TLS to make sure that the task can find the current GPU processor when it
      // makes
      //  HIP RT calls
      // TODO: either eliminate these asserts or do TLS swapping when using user threads
      assert(ThreadLocal::current_gpu_proc == 0);
      ThreadLocal::current_gpu_proc = gpu_proc;

      // push the HIP context for this GPU onto this thread
      gpu_proc->gpu->push_context();

      assert(ThreadLocal::current_gpu_stream == 0);
      GPUStream *s = gpu_proc->gpu->get_next_task_stream();
      ThreadLocal::current_gpu_stream = s;
      assert(!ThreadLocal::created_gpu_streams);

      // internal tasks aren't allowed to wait on events, so any cuda synch
      //  calls inside the call must be blocking
      gpu_proc->block_on_synchronize = true;

      // execute the internal task, whatever it is
      T::execute_internal_task(task);

      // if the user could have put work on any other streams then make our
      // stream wait on those streams as well
      // TODO: update this so that it works when GPU tasks suspend
      if(ThreadLocal::created_gpu_streams) {
        s->wait_on_streams(*ThreadLocal::created_gpu_streams);
        delete ThreadLocal::created_gpu_streams;
        ThreadLocal::created_gpu_streams = 0;
      }

      // we didn't use streams here, so synchronize the whole context
      CHECK_HIP(hipDeviceSynchronize());
      gpu_proc->block_on_synchronize = false;

      // pop the HIP context for this GPU back off
      gpu_proc->gpu->pop_context();

      assert(ThreadLocal::current_gpu_proc == gpu_proc);
      ThreadLocal::current_gpu_proc = 0;
      assert(ThreadLocal::current_gpu_stream == s);
      ThreadLocal::current_gpu_stream = 0;
    }

    ///////////////////////////////////////////////////////////////////////
    //
    // class GPUProcessor

    GPUProcessor::GPUProcessor(RuntimeImpl *runtime_impl, GPU *_gpu, Processor _me,
                               Realm::CoreReservationSet &crs, size_t _stack_size)
      : LocalTaskProcessor(runtime_impl, _me, Processor::TOC_PROC)
      , gpu(_gpu)
      , block_on_synchronize(false)
      , ctxsync(_gpu, _gpu->device_id, crs, _gpu->module->config->cfg_max_ctxsync_threads)
    {
      Realm::CoreReservationParameters params;
      params.set_num_cores(1);
      params.set_alu_usage(params.CORE_USAGE_SHARED);
      params.set_fpu_usage(params.CORE_USAGE_SHARED);
      params.set_ldst_usage(params.CORE_USAGE_SHARED);
      params.set_max_stack_size(_stack_size);

      std::string name = stringbuilder() << "GPU proc " << _me;

      core_rsrv = new Realm::CoreReservation(name, crs, params);

#ifdef REALM_USE_USER_THREADS_FOR_GPU
      Realm::UserThreadTaskScheduler *sched =
          new GPUTaskScheduler<Realm::UserThreadTaskScheduler>(me, *core_rsrv, this);
      // no config settings we want to tweak yet
#else
      Realm::KernelThreadTaskScheduler *sched =
          new GPUTaskScheduler<Realm::KernelThreadTaskScheduler>(me, *core_rsrv, this);
      // no config settings we want to tweak yet
#endif
      set_scheduler(sched);
    }

    GPUProcessor::~GPUProcessor(void) { delete core_rsrv; }

    GPUStream *GPU::find_stream(hipStream_t stream) const
    {
      for(std::vector<GPUStream *>::const_iterator it = task_streams.begin();
          it != task_streams.end(); it++)
        if((*it)->get_stream() == stream)
          return *it;
      return NULL;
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

    const GPU::HipIpcMapping *GPU::find_ipc_mapping(Memory mem) const
    {
      for(std::vector<HipIpcMapping>::const_iterator it = hipipc_mappings.begin();
          it != hipipc_mappings.end(); ++it)
        if(it->mem == mem)
          return &*it;

      return 0;
    }

    bool GPUProcessor::register_task(Processor::TaskFuncID func_id,
                                     CodeDescriptor &codedesc,
                                     const ByteArrayRef &user_data)
    {
      // see if we have a function pointer to register
      const FunctionPointerImplementation *fpi =
          codedesc.find_impl<FunctionPointerImplementation>();

      // if we don't have a function pointer implementation, see if we can make one
      if(!fpi) {
        const std::vector<CodeTranslator *> &translators =
            get_runtime()->get_code_translators();
        for(std::vector<CodeTranslator *>::const_iterator it = translators.begin();
            it != translators.end(); it++)
          if((*it)->can_translate<FunctionPointerImplementation>(codedesc)) {
            FunctionPointerImplementation *newfpi =
                (*it)->translate<FunctionPointerImplementation>(codedesc);
            if(newfpi) {
              log_taskreg.info() << "function pointer created: trans=" << (*it)->name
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
                  TypeConv::from_cpp_type<Hip::StreamAwareTaskFuncPtr>()) {
          tte.fnptr = 0;
          tte.stream_aware_fnptr = (Hip::StreamAwareTaskFuncPtr)(fpi->fnptr);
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
      if(func_id == Processor::TASK_ID_PROCESSOR_NOP)
        return;

      std::map<Processor::TaskFuncID, GPUTaskTableEntry>::const_iterator it;
      {
        RWLock::AutoReaderLock al(task_table_mutex);

        it = gpu_task_table.find(func_id);
        if(it == gpu_task_table.end()) {
          log_taskreg.fatal() << "task " << func_id << " not registered on " << me;
          assert(0);
        }
      }

      const GPUTaskTableEntry &tte = it->second;

      if(tte.stream_aware_fnptr) {
        // shouldn't be here without a valid stream
        assert(ThreadLocal::current_gpu_stream);
        hipStream_t stream = ThreadLocal::current_gpu_stream->get_stream();

        log_taskreg.debug() << "task " << func_id << " executing on " << me << ": "
                            << ((void *)(tte.stream_aware_fnptr)) << " (stream aware)";

        (tte.stream_aware_fnptr)(task_args.base(), task_args.size(), tte.user_data.base(),
                                 tte.user_data.size(), me, stream);
      } else {
        assert(tte.fnptr);
        log_taskreg.debug() << "task " << func_id << " executing on " << me << ": "
                            << ((void *)(tte.fnptr));

        (tte.fnptr)(task_args.base(), task_args.size(), tte.user_data.base(),
                    tte.user_data.size(), me);
      }
    }

    void GPUProcessor::shutdown(void)
    {
      log_gpu.info("shutting down");

      // shut down threads/scheduler
      LocalTaskProcessor::shutdown();

      ctxsync.shutdown_threads();

      // synchronize the device so we can flush any printf buffers - do
      //  this after shutting down the threads so that we know all work is done
      {
        AutoGPUContext agc(gpu);

        CHECK_HIP(hipDeviceSynchronize());
      }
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
      if(still_not_empty)
        make_active();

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
                             char *_base, size_t _size)
      : LocalManagedMemory(_runtime_impl, _me, _size, MKIND_GPUFB, 512,
                           Memory::GPU_FB_MEM, 0)
      , gpu(_gpu)
      , base(_base)
    {
      // advertise for potential gpudirect support
      local_segment.assign(NetworkSegmentInfo::HipDeviceMem,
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
        CHECK_HIP(hipMemcpy(dst, reinterpret_cast<void *>(base + offset), size,
                            hipMemcpyDeviceToHost));
      }
    }

    void GPUFBMemory::put_bytes(off_t offset, const void *src, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_HIP(hipMemcpy(reinterpret_cast<void *>(base + offset), src, size,
                            hipMemcpyHostToDevice));
      }
    }

    void *GPUFBMemory::get_direct_ptr(off_t offset, size_t size)
    {
      return (void *)(base + offset);
    }

    // GPUFBMemory supports ExternalHipMemoryResource and
    //  ExternalHipArrayResource (not implemented)
    bool GPUFBMemory::attempt_register_external_resource(RegionInstanceImpl *inst,
                                                         size_t &inst_offset)
    {
      switch(inst->metadata.ext_resource->get_type_id()) {
      case REALM_HASH_TOKEN(Realm::ExternalHipMemoryResource):
      {
        ExternalHipMemoryResource *res =
            static_cast<ExternalHipMemoryResource *>(inst->metadata.ext_resource);
        // automatic success
        inst_offset =
            res->base - reinterpret_cast<uintptr_t>(base); // offset relative to our base
        return true;
      }
      // TODO: add hip array
      default:
        break;
      }

      return false;
    }

    void GPUFBMemory::unregister_external_resource(RegionInstanceImpl *inst)
    {
      // TODO: add hip array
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

      uintptr_t abs_base = (reinterpret_cast<uintptr_t>(this->base) +
                            inst->metadata.inst_offset + rel_base);

      return new ExternalHipMemoryResource(gpu->info->index, abs_base, extent, read_only);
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
      add_module_specific(new HipDeviceMemoryInfo(gpu->device_id));
    }

    GPUDynamicFBMemory::~GPUDynamicFBMemory(void) { cleanup(); }

    void GPUDynamicFBMemory::cleanup(void)
    {
      AutoLock<> al(mutex);
      if(alloc_bases.empty())
        return;
      // free any remaining allocations
      AutoGPUContext agc(gpu);
      for(std::map<RegionInstance, std::pair<void *, size_t>>::const_iterator it =
              alloc_bases.begin();
          it != alloc_bases.end(); ++it)
        CHECK_HIP(hipFree(it->second.first));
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

      // attempt hipMalloc, except for size=0 allocations
      size_t bytes = inst->metadata.layout->bytes_used;
      void *base = NULL;
      if(bytes > 0) {
        // before we attempt an allocation with cuda, make sure we're not
        //  going over our usage limit
        bool limit_ok;
        size_t cur_snapshot;
        {
          AutoLock<> al(mutex);
          cur_snapshot = cur_size;
          limit_ok = (cur_size + bytes) <= size;
          if(limit_ok) {
            cur_size += bytes;
          }
        }

        if(!limit_ok) {
          log_gpu.warning() << "dynamic allocation limit reached: mem=" << me
                            << " cur_size=" << cur_snapshot << " bytes=" << bytes
                            << " limit=" << size;
          inst->notify_allocation(ALLOC_INSTANT_FAILURE,
                                  RegionInstanceImpl::INSTOFFSET_FAILED, work_until);
          return ALLOC_INSTANT_FAILURE;
        }

        hipError_t ret;
        {
          AutoGPUContext agc(gpu);
          // TODO: handle large alignments?
          ret = hipMalloc(&base, bytes);
          if((ret != hipSuccess) && (ret != hipErrorOutOfMemory))
            REPORT_HIP_ERROR("hipMalloc", ret);
        }
        if(ret == hipErrorOutOfMemory) {
          log_gpu.warning() << "out of memory in hipMalloc: bytes=" << bytes;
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

      inst->notify_allocation(ALLOC_INSTANT_SUCCESS, reinterpret_cast<size_t>(base),
                              work_until);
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

      void *base;
      {
        AutoLock<> al(mutex);
        std::map<RegionInstance, std::pair<void *, size_t>>::iterator it =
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
        CHECK_HIP(hipFree(base));
      }

      inst->notify_deallocation();
    }

    // these work, but they are SLOW
    void GPUDynamicFBMemory::get_bytes(off_t offset, void *dst, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_HIP(hipMemcpy(dst, reinterpret_cast<void *>(offset), size,
                            hipMemcpyDeviceToHost));
      }
    }

    void GPUDynamicFBMemory::put_bytes(off_t offset, const void *src, size_t size)
    {
      // use a blocking copy - host memory probably isn't pinned anyway
      {
        AutoGPUContext agc(gpu);
        CHECK_HIP(hipMemcpy(reinterpret_cast<void *>(offset), src, size,
                            hipMemcpyHostToDevice));
      }
    }

    void *GPUDynamicFBMemory::get_direct_ptr(off_t offset, size_t size)
    {
      // offset 'is' the pointer for instances in this memory
      return reinterpret_cast<void *>(offset);
    }

    // GPUFBMemory supports ExternalHipMemoryResource and
    //  ExternalHipArrayResource (not implemented)
    bool GPUDynamicFBMemory::attempt_register_external_resource(RegionInstanceImpl *inst,
                                                                size_t &inst_offset)
    {
      {
        ExternalHipMemoryResource *res =
            dynamic_cast<ExternalHipMemoryResource *>(inst->metadata.ext_resource);
        if(res) {
          // automatic success
          inst_offset = res->base; // "offsets" are absolute in dynamic fbmem
          return true;
        }
      }

      // TODO: add hip array

      // not a kind we recognize
      return false;
    }

    void GPUDynamicFBMemory::unregister_external_resource(RegionInstanceImpl *inst)
    {
      // TODO: add hip array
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

      return new ExternalHipMemoryResource(gpu->info->index, abs_base, extent, read_only);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUZCMemory

    GPUZCMemory::GPUZCMemory(RuntimeImpl *_runtime_impl, Memory _me, char *_gpu_base,
                             void *_cpu_base, size_t _size, MemoryKind _kind,
                             Memory::Kind _lowlevel_kind)
      : LocalManagedMemory(_runtime_impl, _me, _size, _kind, 256, _lowlevel_kind, 0)
      , gpu_base(_gpu_base)
      , cpu_base((char *)_cpu_base)
    {
      // advertise ourselves as a host or managed memory, as appropriate
      NetworkSegmentInfo::MemoryType mtype;
      if(_kind == MemoryImpl::MKIND_MANAGED)
        mtype = NetworkSegmentInfo::HipManagedMem;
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

    // GPUZCMemory supports ExternalHipPinnedHostResource
    bool GPUZCMemory::attempt_register_external_resource(RegionInstanceImpl *inst,
                                                         size_t &inst_offset)
    {
      {
        ExternalHipPinnedHostResource *res =
            dynamic_cast<ExternalHipPinnedHostResource *>(inst->metadata.ext_resource);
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

      return new ExternalHipPinnedHostResource(reinterpret_cast<uintptr_t>(mem_base),
                                               extent, read_only);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUFBIBMemory

    GPUFBIBMemory::GPUFBIBMemory(RuntimeImpl *_runtime_impl, Memory _me, GPU *_gpu,
                                 char *_base, size_t _size)
      : IBMemory(_runtime_impl, _me, _size, MKIND_GPUFB, Memory::GPU_FB_MEM,
                 reinterpret_cast<void *>(_base), 0)
      , gpu(_gpu)
      , base(_base)
    {
      // advertise for potential gpudirect support
      local_segment.assign(NetworkSegmentInfo::HipDeviceMem,
                           reinterpret_cast<void *>(_base), _size,
                           reinterpret_cast<uintptr_t>(_gpu));
      segment = &local_segment;
    }

    // Helper methods for emulating the cuda runtime
    /*static*/ GPUProcessor *GPUProcessor::get_current_gpu_proc(void)
    {
      return ThreadLocal::current_gpu_proc;
    }

    void GPUProcessor::stream_wait_on_event(hipStream_t stream, hipEvent_t event)
    {
      if(IS_DEFAULT_STREAM(stream))
        CHECK_HIP(
            hipStreamWaitEvent(ThreadLocal::current_gpu_stream->get_stream(), event, 0));
      else
        CHECK_HIP(hipStreamWaitEvent(stream, event, 0));
    }

    void GPUProcessor::stream_synchronize(hipStream_t stream)
    {
      // same as device_synchronize if stream is zero
      if(!IS_DEFAULT_STREAM(stream)) {
        if(!block_on_synchronize) {
          GPUStream *s = gpu->find_stream(stream);
          if(s) {
            // We don't actually want to block the GPU processor
            // when synchronizing, so we instead register a cuda
            // event on the stream and then use it triggering to
            // indicate that the stream is caught up
            // Make a completion notification to be notified when
            // the event has actually triggered
            GPUPreemptionWaiter waiter(gpu);
            // Register the waiter with the stream
            s->add_notification(&waiter);
            // Perform the wait, this will preempt the thread
            waiter.preempt();
          } else {
            log_gpu.warning() << "WARNING: Detected unknown HIP stream " << stream
                              << " that Realm did not create which suggests "
                              << "that there is another copy of the HIP runtime "
                              << "somewhere making its own streams... be VERY careful.";
            CHECK_HIP(hipStreamSynchronize(stream));
          }
        } else {
          // oh well...
          CHECK_HIP(hipStreamSynchronize(stream));
        }
      } else
        device_synchronize();
    }

    GPUPreemptionWaiter::GPUPreemptionWaiter(GPU *g)
      : gpu(g)
    {
      GenEventImpl *impl = GenEventImpl::create_genevent();
      wait_event = impl->current_event();
    }

    void GPUPreemptionWaiter::request_completed(void)
    {
      GenEventImpl::trigger(wait_event, false /*poisoned*/);
    }

    void GPUPreemptionWaiter::preempt(void)
    {
      // Realm threads don't obey a stack discipline for
      // preemption so we can't leave our context on the stack
      gpu->pop_context();
      wait_event.wait();
      // When we wake back up, we have to push our context again
      gpu->push_context();
    }

    void GPUProcessor::device_synchronize(void)
    {
      GPUStream *current = ThreadLocal::current_gpu_stream;

      if(ThreadLocal::created_gpu_streams) {
        current->wait_on_streams(*ThreadLocal::created_gpu_streams);
        delete ThreadLocal::created_gpu_streams;
        ThreadLocal::created_gpu_streams = 0;
      }

      if(!block_on_synchronize) {
        // We don't actually want to block the GPU processor
        // when synchronizing, so we instead register a cuda
        // event on the stream and then use it triggering to
        // indicate that the stream is caught up
        // Make a completion notification to be notified when
        // the event has actually triggered
        GPUPreemptionWaiter waiter(gpu);
        // Register the waiter with the stream
        current->add_notification(&waiter);
        // Perform the wait, this will preempt the thread
        waiter.preempt();
      } else {
        // oh well...
        CHECK_HIP(hipStreamSynchronize(current->get_stream()));
      }
    }

    static void launch_kernel(const Realm::Hip::GPU::GPUFuncInfo &func_info, void *params,
                              size_t num_elems, size_t arg_size, GPUStream *stream)
    {
      unsigned int num_blocks = 0, num_threads = 0;
      num_threads = std::min(static_cast<unsigned int>(func_info.occ_num_threads),
                             static_cast<unsigned int>(num_elems));
      num_blocks = std::min(
          static_cast<unsigned int>((num_elems + num_threads - 1) / num_threads),
          static_cast<unsigned int>(
              func_info.occ_num_blocks)); // Cap the grid based on the given volume
      void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, params,
                        HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size, HIP_LAUNCH_PARAM_END};
      CHECK_HIP(hipModuleLaunchKernel(func_info.func, num_blocks, 1, 1, num_threads, 1, 1,
                                      /* shared_mem_bytes */ 0, stream->get_stream(),
                                      nullptr, config));
    }

    void GPU::launch_transpose_kernel(MemcpyTransposeInfo<size_t> &copy_info,
                                      size_t elem_size, GPUStream *stream)
    {
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);
      size_t num_elems = copy_info.extents[1] * copy_info.extents[2];
      assert((1ULL << log_elem_size) <= elem_size);

      const GPUFuncInfo &func_info = transpose_kernels[log_elem_size];
      unsigned int num_blocks = 0, num_threads = 0;
      size_t chunks = copy_info.extents[0] / elem_size;
      copy_info.tile_size = static_cast<size_t>(
          static_cast<size_t>(sqrt(func_info.occ_num_threads) / chunks) * chunks);
      assert(copy_info.tile_size > 0); // see transpose_kernel_fits
      size_t shared_mem_bytes =
          (copy_info.tile_size * (copy_info.tile_size + 1)) * copy_info.extents[0];

      num_threads = copy_info.tile_size * copy_info.tile_size;

      num_blocks =
          std::min(static_cast<unsigned int>((num_elems + num_threads - 1) / num_threads),
                   static_cast<unsigned int>(func_info.occ_num_blocks));
      size_t offset = sizeof(copy_info);
      void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &copy_info,
                        HIP_LAUNCH_PARAM_BUFFER_SIZE, &offset, HIP_LAUNCH_PARAM_END};
      CHECK_HIP(hipModuleLaunchKernel(func_info.func, num_blocks, 1, 1, num_threads, 1, 1,
                                      shared_mem_bytes, stream->get_stream(), nullptr,
                                      config));
    }

    // The number of tiles the gfx9 copy kernel splits a batch of rectangles into (see
    // copy_rect in hip_memcpy.hip): 64 elements of a row, or as many whole rows of a
    // narrower row as fit in 64 lanes while both row pitches are below 2^26 bytes.
    static size_t count_copy_tiles(const AffineCopyInfo<3> &info, size_t log_elem_size)
    {
      const size_t pitch_limit = size_t(1) << (26 - log_elem_size); // in elements
      size_t tiles = 0;
      for(unsigned i = 0; i < info.num_rects; i++) {
        const AffineCopyPair<3> &r = info.subrects[i];
        const size_t e0 = r.extents[0], e1 = r.extents[1], e2 = r.extents[2];
        if((e1 == 1) && (e2 == 1)) {
          tiles += (e0 + 63) / 64;
        } else if(e0 >= 64) {
          tiles += ((e0 + 63) / 64) * e1 * e2;
        } else {
          const size_t rows_per_tile =
              ((r.src.strides[0] | r.dst.strides[0]) < pitch_limit) ? (64 / e0) : 1;
          tiles += ((e1 + rows_per_tile - 1) / rows_per_tile) * e2;
        }
      }
      return tiles;
    }

    bool GPU::transpose_kernel_fits(size_t row_bytes, size_t elem_size) const
    {
      // launch_transpose_kernel makes its square tiles a whole number of rows of
      // row_bytes / elem_size elements wide, and no wider than the square root of the
      // kernel's block size
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);
      const GPUFuncInfo &func_info = transpose_kernels[log_elem_size];
      const size_t chunks = row_bytes / elem_size;
      return (chunks > 0) &&
             (static_cast<size_t>(sqrt(func_info.occ_num_threads) / chunks) > 0);
    }

    void GPU::launch_batch_affine_kernel(void *copy_info, size_t dim, size_t elem_size,
                                         size_t volume, GPUStream *stream,
                                         size_t arg_size, unsigned max_blocks,
                                         bool host_copy)
    {
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);

      assert((1ULL << log_elem_size) == elem_size);
      assert(dim <= REALM_MAX_DIM);
      assert(dim >= 1);
      log_gpudma.info() << "launching batch affine kernel ";
      const GPUFuncInfo &func_info =
          host_copy ? batch_affine_host_kernels[dim - 1][log_elem_size]
                    : batch_affine_kernels[dim - 1][log_elem_size];
      if(volume == 0) {
        return; // no rectangles; the kernel copies the first one without checking
      }
      // The kernel works in 256-thread blocks (on gfx9 each of the four waves copies
      // whole tiles of the copy; see hip_memcpy.hip), so the blocks are always full
      // size, and it loops over the copy, so a smaller grid is still correct.
      // occ_num_blocks is the occupancy limit for blocks of this size (see the GPU
      // constructor).
      const unsigned num_threads = COPY_KERNEL_THREADS;
      unsigned grid_cap = static_cast<unsigned>(func_info.occ_num_blocks);
      if(max_blocks > 0) {
        grid_cap = std::min(grid_cap, max_blocks);
      }
      size_t wanted = (volume + num_threads - 1) / num_threads;
      if(tile_copy_kernels && (dim == 3)) {
        // On gfx9 a wave copies whole tiles, so a grid of one thread per element is too
        // small when the tiles are mostly empty: single-element rows whose pitch is 2^26
        // bytes or more put one element in each tile, and 256 of them would get one
        // block, whose four waves would copy 64 tiles each, one after another.  Ask for
        // a wave per tile.
        const size_t tiles = count_copy_tiles(
            *static_cast<const AffineCopyInfo<3> *>(copy_info), log_elem_size);
        wanted = std::max(wanted, (tiles + 3) / 4);
      }
      const unsigned num_blocks =
          static_cast<unsigned>(std::min(wanted, static_cast<size_t>(grid_cap)));
      void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, copy_info,
                        HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size, HIP_LAUNCH_PARAM_END};
      CHECK_HIP(hipModuleLaunchKernel(func_info.func, num_blocks, 1, 1, num_threads, 1, 1,
                                      /* shared_mem_bytes */ 0, stream->get_stream(),
                                      nullptr, config));
    }

    void GPU::launch_indirect_copy_kernel(void *copy_info, size_t dim, size_t addr_size,
                                          size_t field_size, size_t volume,
                                          size_t arg_size, GPUStream *stream)
    {
      size_t log_addr_size = std::min(static_cast<size_t>(ctz(addr_size)),
                                      HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);
      size_t log_field_size = std::min(static_cast<size_t>(ctz(field_size)),
                                       HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);

      assert((1ULL << log_field_size) <= field_size);
      assert(dim <= REALM_MAX_DIM);
      assert(dim >= 1);
      log_gpudma.info() << "launching indirect copy kernel ";
      GPUFuncInfo &func_info =
          indirect_copy_kernels[dim - 1][log_addr_size][log_field_size];
      launch_kernel(func_info, copy_info, volume, arg_size, stream);
    }

    void GPU::launch_batch_affine_fill_kernel(void *fill_info, size_t dim,
                                              size_t elem_size, size_t volume,
                                              size_t arg_size, GPUStream *stream)
    {
      size_t log_elem_size = std::min(static_cast<size_t>(ctz(elem_size)),
                                      HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES - 1);

      assert((1ULL << log_elem_size) == elem_size);
      assert(dim <= REALM_MAX_DIM);
      assert(dim >= 1);
      log_gpudma.info() << "launching batch affine fill kernel ";
      GPUFuncInfo &func_info = batch_affine_fill_kernels[dim - 1][log_elem_size];
      launch_kernel(func_info, fill_info, volume, arg_size, stream);
    }

    void GPUProcessor::gpu_memcpy(void *dst, const void *src, size_t size,
                                  hipMemcpyKind kind)
    {
      hipStream_t current = ThreadLocal::current_gpu_stream->get_stream();
      // the synchronous copy still uses cuMemcpyAsync so that we can limit the
      //  synchronization to just the right stream
      CHECK_HIP(hipMemcpyAsync(dst, src, size, kind, current));
      stream_synchronize(current);
    }

    void GPUProcessor::gpu_memcpy_async(void *dst, const void *src, size_t size,
                                        hipMemcpyKind kind, hipStream_t stream)
    {
      if(IS_DEFAULT_STREAM(stream))
        stream = ThreadLocal::current_gpu_stream->get_stream();
      CHECK_HIP(hipMemcpyAsync(dst, src, size, kind, stream));
      // no synchronization here
    }

    void GPUProcessor::gpu_memset(void *dst, int value, size_t count)
    {
      hipStream_t current = ThreadLocal::current_gpu_stream->get_stream();
      CHECK_HIP(hipMemsetAsync(dst, (unsigned char)value, count, current));
    }

    void GPUProcessor::gpu_memset_async(void *dst, int value, size_t count,
                                        hipStream_t stream)
    {
      if(IS_DEFAULT_STREAM(stream))
        stream = ThreadLocal::current_gpu_stream->get_stream();
      CHECK_HIP(hipMemsetAsync(dst, (unsigned char)value, count, stream));
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPU

    GPU::GPU(HipModule *_module, GPUInfo *_info, GPUWorker *_worker, int _device_id)
      : module(_module)
      , info(_info)
      , worker(_worker)
      , device_id(_device_id)
    {
      push_context();

      CHECK_HIP(hipDeviceGetStreamPriorityRange(&least_stream_priority,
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

      hipDevice_t dev;

      CHECK_HIP(hipGetDevice(&dev));

      // An integrated GPU's host memory is its own memory, so copies to and from it are
      // not limited by a host link (see cfg_host_copy_blocks).
      int integrated = 0;
      CHECK_HIP(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev));
      host_link = (integrated == 0);
      host_copy_max_blocks = host_link ? module->config->cfg_host_copy_blocks : 0;
#ifdef __HIP_PLATFORM_AMD__
      // gfx9 (CDNA) GPUs run the tile copy kernel (see hip_memcpy.hip)
      tile_copy_kernels = (info->major == 9);
#endif
      log_gpu.info() << "GPU " << info->index << ": integrated=" << integrated
                     << " host_copy_max_blocks=" << host_copy_max_blocks;

      CHECK_HIP(hipModuleLoadData(&device_module, (void *)realm_hip_fatbin));

      // hipModuleOccupancyMaxPotentialBlockSize ignores __launch_bounds__ on HIP (unlike
      // CUDA's cuOccupancyMaxPotentialBlockSize). Query the kernel's declared maximum and
      // pass it as blockSizeLimit so the occupancy calculator doesn't exceed it.
      auto occupancy_max_block_size = [](int *grid_size, int *block_size,
                                         hipFunction_t func, size_t dyn_shared_mem) {
        int max_tpb = 0;
        hipError_t e =
            hipFuncGetAttribute(&max_tpb, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func);
        if(e != hipSuccess)
          return e;
        return hipModuleOccupancyMaxPotentialBlockSize(grid_size, block_size, func,
                                                       dyn_shared_mem, max_tpb);
      };

      // The batch affine copy kernels always run in blocks of COPY_KERNEL_THREADS (see
      // launch_batch_affine_kernel), so their grid limit is the number of blocks of that
      // size that fit on the GPU at once, not the one for whatever block size the
      // occupancy calculator would prefer.
      int num_cus = 0;
      CHECK_HIP(
          hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, dev));
      auto copy_kernel_occupancy = [num_cus](GPUFuncInfo &fi) {
        int blocks_per_cu = 0;
        hipError_t e = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_cu, fi.func, COPY_KERNEL_THREADS, 0);
        fi.occ_num_threads = COPY_KERNEL_THREADS;
        fi.occ_num_blocks = std::max(blocks_per_cu, 1) * std::max(num_cus, 1);
        return e;
      };

      for(unsigned int log_bit_sz = 0; log_bit_sz < HIP_MEMCPY_KERNEL_MAX2_LOG2_BYTES;
          log_bit_sz++) {
        const unsigned int bit_sz = 8U << log_bit_sz;
        GPUFuncInfo func_info;
        char name[64];
        std::snprintf(name, sizeof(name), "memcpy_transpose%u", bit_sz);
        CHECK_HIP(hipModuleGetFunction(&func_info.func, device_module, name));

        // hipModuleOccupancyMaxPotentialBlockSize takes a fixed dynSharedMemPerBlk rather
        // than a callback (unlike cuOccupancyMaxPotentialBlockSize). Use a two-step
        // approach: query without shared-mem constraint to get an initial block size,
        // find the largest tile_size whose shared-mem fits, then re-query with that
        // constraint to get the optimal block count.
        {
          int max_shared_mem = 0;
          CHECK_HIP(hipDeviceGetAttribute(
              &max_shared_mem, hipDeviceAttributeMaxSharedMemoryPerBlock, dev));
          CHECK_HIP(occupancy_max_block_size(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0));
          int tile_size =
              static_cast<int>(sqrt(static_cast<double>(func_info.occ_num_threads)));
          size_t sharedmem_needed = 0;
          while(tile_size > 0) {
            sharedmem_needed =
                static_cast<size_t>(tile_size * (tile_size + 1)) * HIP_MAX_FIELD_BYTES;
            if(sharedmem_needed <= static_cast<size_t>(max_shared_mem))
              break;
            tile_size--;
          }
          CHECK_HIP(occupancy_max_block_size(&func_info.occ_num_blocks,
                                             &func_info.occ_num_threads, func_info.func,
                                             sharedmem_needed));
          // Clamp to tile_size^2: the occupancy call may suggest a larger block size
          // than the tile can accommodate.
          func_info.occ_num_threads = tile_size * tile_size;
        }
        transpose_kernels[log_bit_sz] = func_info;

        for(unsigned int d = 1; d <= HIP_MAX_DIM; d++) {
          std::snprintf(name, sizeof(name), "memcpy_affine_batch%uD_%u", d, bit_sz);
          CHECK_HIP(hipModuleGetFunction(&func_info.func, device_module, name));
          CHECK_HIP(copy_kernel_occupancy(func_info));
          batch_affine_kernels[d - 1][log_bit_sz] = func_info;

          std::snprintf(name, sizeof(name), "memcpy_affine_host_batch%uD_%u", d, bit_sz);
          CHECK_HIP(hipModuleGetFunction(&func_info.func, device_module, name));
          CHECK_HIP(copy_kernel_occupancy(func_info));
          batch_affine_host_kernels[d - 1][log_bit_sz] = func_info;

          std::snprintf(name, sizeof(name), "fill_affine_large%uD_%u", d, bit_sz);
          CHECK_HIP(hipModuleGetFunction(&func_info.func, device_module, name));
          CHECK_HIP(occupancy_max_block_size(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0));
          fill_affine_large_kernels[d - 1][log_bit_sz] = func_info;

          std::snprintf(name, sizeof(name), "fill_affine_batch%uD_%u", d, bit_sz);
          CHECK_HIP(hipModuleGetFunction(&func_info.func, device_module, name));
          CHECK_HIP(occupancy_max_block_size(
              &func_info.occ_num_blocks, &func_info.occ_num_threads, func_info.func, 0));
          batch_affine_fill_kernels[d - 1][log_bit_sz] = func_info;

          for(unsigned int log_addr_bit_sz = 2; log_addr_bit_sz < 4; log_addr_bit_sz++) {
            const unsigned int addr_bit_sz = 8U << log_addr_bit_sz;
            std::snprintf(name, sizeof(name), "memcpy_indirect%uD_%u%u", d, bit_sz,
                          addr_bit_sz);

            CHECK_HIP(hipModuleGetFunction(&func_info.func, device_module, name));

            CHECK_HIP(occupancy_max_block_size(&func_info.occ_num_blocks,
                                               &func_info.occ_num_threads, func_info.func,
                                               0));
            indirect_copy_kernels[d - 1][log_addr_bit_sz][log_bit_sz] = func_info;
          }
        }
      }

      device_to_device_streams.resize(module->config->cfg_d2d_streams, 0);
      for(unsigned i = 0; i < module->config->cfg_d2d_streams; i++)
        device_to_device_streams[i] =
            new GPUStream(this, worker, module->config->cfg_dma_stream_priority);

      // only create p2p streams for devices we can talk to.  cfg_p2p_streams of them
      // per peer lets concurrent copies to the SAME peer overlap rather than serialising
      // behind whatever is already queued.  Clamped to >=1 so the round-robin modulo in
      // get_next_p2p_stream cannot divide by zero.  info->peers includes this GPU
      // itself, but copies within one GPU use the d2d streams, so skip it.
      p2p_streams_per_peer = std::max(1u, module->config->cfg_p2p_streams);
      peer_to_peer_streams.resize(module->gpu_info.size() * p2p_streams_per_peer,
                                  nullptr);
      next_p2p_stream.resize(module->gpu_info.size(), atomic<unsigned>(0));
      for(std::vector<GPUInfo *>::const_iterator it = module->gpu_info.begin();
          it != module->gpu_info.end(); ++it)
        if(((*it)->index != info->index) && (info->peers.count((*it)->device) != 0))
          for(unsigned k = 0; k < p2p_streams_per_peer; k++)
            peer_to_peer_streams[((*it)->index * p2p_streams_per_peer) + k] =
                new GPUStream(this, worker, module->config->cfg_dma_stream_priority);

      task_streams.resize(module->config->cfg_task_streams);
      for(unsigned i = 0; i < module->config->cfg_task_streams; i++)
        task_streams[i] = new GPUStream(this, worker);

      pop_context();
    }

    GPU::~GPU(void)
    {
      push_context();

      event_pool.empty_pool();

      // destroy streams
      delete_container_contents(host_to_device_streams);
      delete_container_contents(device_to_host_streams);

      delete_container_contents(device_to_device_streams);

      for(std::vector<GPUStream *>::iterator it = peer_to_peer_streams.begin();
          it != peer_to_peer_streams.end(); ++it)
        if(*it)
          delete *it;

      for(auto &peer : hipipc_streams)
        delete_container_contents(peer.second.streams);

      delete_container_contents(task_streams);

      // free memory
      if(fbmem_base)
        CHECK_HIP(hipFree((void *)fbmem_base));

      if(fb_dmem) {
        fb_dmem->cleanup();
      }

      if(fb_ibmem_base)
        CHECK_HIP(hipFree((void *)fb_ibmem_base));

      // CHECK_HIP( hipDevicePrimaryCtxRelease(info->device) );
    }

    void GPU::push_context(void)
    {
      // CHECK_HIP( hipCtxPushCurrent(context) );
      CHECK_HIP(hipSetDevice(device_id));
    }

    void GPU::pop_context(void)
    {
      // the context we pop had better be ours...
      // hipCtx_t popped;
      // CHECK_HIP( hipCtxPopCurrent(&popped) );
      // assert(popped == context);
    }

    bool GPU::can_access_peer(const GPU *peer) const
    {
      return (peer != NULL) &&
             (info->peers.find(peer->info->device) != info->peers.end());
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
        pma.bandwidth = 200; // "big"
        pma.latency = 5;     // "ok"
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
        pma.bandwidth = 20; // "medium"
        pma.latency = 200;  // "bad"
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
        pma.bandwidth = 20; // "medium"
        pma.latency = 300;  // "worse" (pessimistically assume faults)
        runtime->add_proc_mem_affinity(pma);
      }

      // peer access
      for(std::vector<GPU *>::iterator it = module->gpus.begin();
          it != module->gpus.end(); it++) {
        // ignore ourselves
        if(*it == this)
          continue;

        // ignore gpus that we don't expect to be able to peer with
        if(info->peers.count((*it)->info->device) == 0)
          continue;

        // ignore gpus with no fb
        if(!((*it)->fbmem))
          continue;

        // enable peer access (this part is different from CUDA since runtime API has no
        // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)
        //  (don't try if it's the same physical device underneath)
        if(info != (*it)->info) {
          AutoGPUContext agc(this);

          CHECK_HIP(hipDeviceEnablePeerAccess((*it)->device_id, 0));
        }
        log_gpu.info() << "peer access enabled from GPU " << p << " to FB "
                       << (*it)->fbmem->me;
        peer_fbs.insert((*it)->fbmem->me);

        if((*it)->fb_ibmem)
          peer_fbs.insert((*it)->fb_ibmem->me);

        {
          Machine::ProcessorMemoryAffinity pma;
          pma.p = p;
          pma.m = (*it)->fbmem->me;
          pma.bandwidth = 10; // assuming pcie, this should be ~half the bw and
          pma.latency = 400;  // ~twice the latency as zcmem
          runtime->add_proc_mem_affinity(pma);
        }
      }

      // look for any other local memories that belong to our context or
      //  peer-able contexts
      const Node &n = get_runtime()->nodes[Network::my_node_id];
      for(std::vector<MemoryImpl *>::const_iterator it = n.memories.begin();
          it != n.memories.end(); ++it) {
        HipDeviceMemoryInfo *cdm = (*it)->find_module_specific<HipDeviceMemoryInfo>();
        if(!cdm)
          continue;
        if(cdm->device_id == device_id) {
          Machine::ProcessorMemoryAffinity pma;
          pma.p = p;
          pma.m = (*it)->me;
          pma.bandwidth = 200; // "big"
          pma.latency = 5;     // "ok"
          runtime->add_proc_mem_affinity(pma);
        } else {
          // if the other context is associated with a gpu and we've got peer
          //  access, use it
          // TODO: add option to enable peer access at this point?  might be
          //  expensive...
          if(cdm->gpu && (info->peers.count(cdm->gpu->info->device) > 0)) {
            Machine::ProcessorMemoryAffinity pma;
            pma.p = p;
            pma.m = (*it)->me;
            pma.bandwidth = 10; // assuming pcie, this should be ~half the bw and
            pma.latency = 400;  // ~twice the latency as zcmem
            runtime->add_proc_mem_affinity(pma);
          }
        }
      }
    }

    void GPU::create_fb_memory(RuntimeImpl *runtime, size_t size, size_t ib_size)
    {
      // need the context so we can get an allocation in the right place
      {
        AutoGPUContext agc(this);

        hipError_t ret = hipMalloc((void **)&fbmem_base, size);
        assert(ret == hipSuccess);
        if(ret != hipSuccess) {
          if(ret == hipErrorMemoryAllocation) {
            size_t free_bytes, total_bytes;
            CHECK_HIP(hipMemGetInfo(&free_bytes, &total_bytes));
            log_gpu.fatal() << "insufficient memory on gpu " << info->index << ": "
                            << size << " bytes needed (from -ll:fsize), " << free_bytes
                            << " (out of " << total_bytes << ") available";
          } else {
            const char *errstring = "error message not available";
            errstring = hipGetErrorName(ret);
            log_gpu.fatal() << "unexpected error from hipMalloc on gpu " << info->index
                            << ": result=" << ret << " (" << errstring << ")";
          }
          abort();
        }
      }

      Memory m = runtime->next_local_memory_id();
      fbmem = new GPUFBMemory(runtime, m, this, static_cast<char *>(fbmem_base), size);
      runtime->add_memory(fbmem);

      // FB ibmem is a separate allocation for now (consider merging to make
      //  total number of allocations, network registrations, etc. smaller?)
      if(ib_size > 0) {
        {
          AutoGPUContext agc(this);

          hipError_t ret = hipMalloc((void **)&fb_ibmem_base, ib_size);
          if(ret != hipSuccess) {
            if(ret == hipErrorMemoryAllocation) {
              size_t free_bytes, total_bytes;
              CHECK_HIP(hipMemGetInfo(&free_bytes, &total_bytes));
              log_gpu.fatal() << "insufficient memory on gpu " << info->index << ": "
                              << ib_size << " bytes needed (from -ll:ib_fsize), "
                              << free_bytes << " (out of " << total_bytes
                              << ") available";
            } else {
              const char *errstring = "error message not available";
              errstring = hipGetErrorName(ret);
              log_gpu.fatal() << "unexpected error from hipMalloc on gpu " << info->index
                              << ": result=" << ret << " (" << errstring << ")";
            }
            abort();
          }
        }

        Memory m = runtime->next_local_ib_memory_id();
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
        CHECK_HIP(hipMemGetInfo(&free_bytes, &total_bytes));
        if(total_bytes < max_size)
          max_size = total_bytes;
      }

      Memory m = runtime->next_local_memory_id();
      fb_dmem = new GPUDynamicFBMemory(runtime, m, this, max_size);
      runtime->add_memory(fb_dmem);
    }

    hipModule_t GPU::load_hip_module(const void *data)
    {
      assert(0);
      hipModule_t module;
      return module;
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
    // class HipModuleConfig

    bool HipModuleConfig::discover_resource(void)
    {
      hip_init_code = hipGetDeviceCount(&res_num_gpus);
      if(res_num_gpus == 0) {
        // continue on so that we recognize things like -ll:gpu, but there
        //  are no devices to be found
        log_gpu.info() << "hipInit reports no devices found";
      } else {
        res_fbmem_sizes.resize(res_num_gpus);
        for(int i = 0; i < res_num_gpus; i++) {
          hipDeviceProp_t dev_prop;
          CHECK_HIP(hipGetDeviceProperties(&dev_prop, i));
          res_fbmem_sizes[i] = dev_prop.totalGlobalMem;
        }
        res_min_fbmem_size =
            *std::min_element(res_fbmem_sizes.begin(), res_fbmem_sizes.end());
        resource_discover_finished = true;
      }
      return resource_discover_finished;
    }

    void HipModuleConfig::parse_cmdline(std::vector<std::string> &cmdline)
    {
      // first order of business - read command line parameters
      CommandLineParser cp;

      cp.add_option_int_units("-ll:fsize", cfg_fb_mem_size, 'm')
          .add_option_int_units("-ll:zsize", cfg_zc_mem_size, 'm')
          .add_option_int_units("-ll:ib_fsize", cfg_fb_ib_size, 'm')
          .add_option_int_units("-ll:ib_zsize", cfg_zc_ib_size, 'm')
          .add_option_int_units("-ll:msize", cfg_uvm_mem_size, 'm')
          .add_option_int("-hip:dynfb", cfg_use_dynamic_fb)
          .add_option_int_units("-hip:dynfb_max", cfg_dynfb_max_size, 'm')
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
          .add_option_bool("-hip:callbacks", cfg_fences_use_callbacks)
          .add_option_int("-hip:skipgpus", cfg_skip_gpu_count)
          .add_option_bool("-hip:skipbusy", cfg_skip_busy_gpus)
          .add_option_int_units("-hip:minavailmem", cfg_min_avail_mem, 'm')
          .add_option_int("-hip:contextsync", cfg_task_context_sync)
          .add_option_int("-hip:maxctxsync", cfg_max_ctxsync_threads)
          .add_option_int("-hip:mtdma", cfg_multithread_dma)
          .add_option_int_units("-hip:hostreg", cfg_hostreg_limit, 'm')
          .add_option_int("-hip:host_copy_blocks", cfg_host_copy_blocks)
          .add_option_int("-hip:ipc", cfg_use_hip_ipc);

      bool ok = cp.parse_command_line(cmdline);
      if(!ok) {
        log_gpu.fatal() << "error reading HIP command line parameters";
        exit(1);
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class CudaModule

    // our interface to the rest of the runtime

    HipModule *hip_module_singleton = 0;

    HipModule::HipModule(RuntimeImpl *_runtime)
      : Module("hip")
      , config(nullptr)
      , runtime(_runtime)
      , shared_worker(0)
      , zcmem_cpu_base(0)
      , zcib_cpu_base(0)
      , zcmem(0)
      , uvm_base(0)
      , uvmmem(0)
      , hipipc_condvar(hipipc_mutex)
    {
      assert(!hip_module_singleton);
      hip_module_singleton = this;
      rh_listener = new GPUReplHeapListener(this);
    }

    HipModule::~HipModule(void)
    {
      assert(config != nullptr);
      config = nullptr;
      delete_container_contents(gpu_info);
      assert(hip_module_singleton == this);
      hip_module_singleton = 0;
      delete rh_listener;
    }

    /*static*/ ModuleConfig *HipModule::create_module_config(RuntimeImpl *runtime)
    {
      static constexpr ModuleConfig::Property properties[] = {
          ModuleConfig::property<&HipModuleConfig::cfg_num_gpus>("gpu"),
          ModuleConfig::property<&HipModuleConfig::cfg_zc_mem_size>("zcmem"),
          ModuleConfig::property<&HipModuleConfig::cfg_fb_mem_size>("fbmem"),
          ModuleConfig::property<&HipModuleConfig::cfg_fb_ib_size>("ib_fbmem"),
          ModuleConfig::property<&HipModuleConfig::cfg_zc_ib_size>("ib_zcmem"),
          ModuleConfig::property<&HipModuleConfig::cfg_uvm_mem_size>("uvmem"),
          ModuleConfig::property<&HipModuleConfig::cfg_use_dynamic_fb>("use_dynamic_fb"),
          ModuleConfig::property<&HipModuleConfig::cfg_dynfb_max_size>("dynfb_max_size"),
          ModuleConfig::property<&HipModuleConfig::cfg_task_streams>("task_streams"),
          ModuleConfig::property<&HipModuleConfig::cfg_d2d_streams>("d2d_streams"),
          ModuleConfig::property<&HipModuleConfig::cfg_p2p_streams>("p2p_streams"),
          ModuleConfig::property<&HipModuleConfig::cfg_hd_streams>("hd_streams"),
          ModuleConfig::property<&HipModuleConfig::cfg_host_copy_blocks>(
              "host_copy_blocks"),
          ModuleConfig::property<&HipModuleConfig::cfg_dma_stream_priority>(
              "dma_stream_priority"),
          ModuleConfig::property<&HipModuleConfig::cfg_use_worker_threads>(
              "use_worker_threads"),
          ModuleConfig::property<&HipModuleConfig::cfg_use_shared_worker>(
              "use_shared_worker"),
          ModuleConfig::property<&HipModuleConfig::cfg_pin_sysmem>("pin_sysmem"),
          ModuleConfig::property<&HipModuleConfig::cfg_fences_use_callbacks>(
              "fences_use_callbacks"),
          ModuleConfig::property<&HipModuleConfig::cfg_skip_gpu_count>("skip_gpu_count"),
          ModuleConfig::property<&HipModuleConfig::cfg_skip_busy_gpus>("skip_busy_gpus"),
          ModuleConfig::property<&HipModuleConfig::cfg_min_avail_mem>("min_avail_mem"),
          ModuleConfig::property<&HipModuleConfig::cfg_task_context_sync>(
              "task_context_sync"),
          ModuleConfig::property<&HipModuleConfig::cfg_max_ctxsync_threads>(
              "max_ctxsync_threads"),
          ModuleConfig::property<&HipModuleConfig::cfg_multithread_dma>(
              "multithread_dma"),
          ModuleConfig::property<&HipModuleConfig::cfg_hostreg_limit>("hostreg_limit"),
          ModuleConfig::property<&HipModuleConfig::cfg_use_hip_ipc>("use_hip_ipc"),
      };
      static constexpr ModuleConfig::Property resources[] = {
          ModuleConfig::property<HipModuleConfig, &HipModuleConfig::res_num_gpus>("gpu"),
          ModuleConfig::property<HipModuleConfig, &HipModuleConfig::res_min_fbmem_size>(
              "fbmem"),
      };
      HipModuleConfig *config = new HipModuleConfig();
      ModuleConfig::bind<HipModuleConfig>(properties, resources);
      if(config->discover_resource() == false) {
        log_gpu.error("We are not able to discover the HIP resources.");
      }
      return config;
    }

    /*static*/ Module *HipModule::create_module(RuntimeImpl *runtime)
    {
      HipModule *m = new HipModule(runtime);
      HipModuleConfig *config = runtime->get_module_config<HipModuleConfig>();
      assert(config != nullptr);
      assert(config->finish_configured);
      assert(m->name == config->get_name());
      assert(m->config == nullptr);
      m->config = config;

      // // check if gpus have been requested
      bool init_required =
          ((m->config->cfg_num_gpus > 0) || !m->config->cfg_gpu_idxs.empty());

      // check if hip can be initialized
      if(hip_init_code != hipSuccess && init_required) {
        // failure to initialize the driver is a fatal error if we know gpus
        //  have been requested
        log_gpu.warning() << "gpus requested, but hipInit returned " << hip_init_code;
        init_required = false;
      }

      // do not create the module if previous steps are failed
      if(!init_required) {
#if HIP_VERBOSE_ERROR_MSG == 1
        const char *err_name, *err_str;
        err_name = hipGetErrorName(hip_init_code);
        err_str = hipGetErrorString(hip_init_code);
        log_gpu.info() << "hip module is not loaded, cuInit(0) returned:" << err_name
                       << " (" << err_str << ")";
#else
        log_gpu.info() << "hip module is not loaded, cuInit(0) returned:"
                       << hip_init_code;
#endif
        delete m;
        return nullptr;
      }

      // create GPUInfo
      std::vector<GPUInfo *> infos;
      {
        for(int i = 0; i < config->res_num_gpus; i++) {
          GPUInfo *info = new GPUInfo;

          info->index = i;
          info->device = i;
          hipDeviceProp_t dev_prop;
          CHECK_HIP(hipGetDeviceProperties(&dev_prop, info->device));
          memcpy(info->name, dev_prop.name, GPUInfo::MAX_NAME_LEN);
          info->major = dev_prop.major;
          info->minor = dev_prop.minor;
          info->totalGlobalMem = dev_prop.totalGlobalMem;
          log_gpu.info() << "GPU #" << i << ": " << info->name << " (" << info->major
                         << '.' << info->minor << ") " << (info->totalGlobalMem >> 20)
                         << " MB";

          infos.push_back(info);
        }

        if(infos.empty()) {
          log_gpu.warning() << "no HIP-capable GPUs found - module not loaded";
          return 0;
        }

        // query peer-to-peer access (all pairs)
        for(std::vector<GPUInfo *>::iterator it1 = infos.begin(); it1 != infos.end();
            it1++)
          for(std::vector<GPUInfo *>::iterator it2 = infos.begin(); it2 != infos.end();
              it2++)
            if(it1 != it2) {
              int can_access;
              CHECK_HIP(
                  hipDeviceCanAccessPeer(&can_access, (*it1)->device, (*it2)->device));
              if(can_access) {
                log_gpu.info() << "p2p access from device " << (*it1)->index
                               << " to device " << (*it2)->index;
                (*it1)->peers.insert((*it2)->device);
              }
            } else {
              // two contexts on the same device can always "peer to peer"
              (*it1)->peers.insert((*it2)->device);
            }
      }

      // give the gpu info we assembled to the module
      m->gpu_info.swap(infos);

      return m;
    }

    // do any general initialization - this is called after all configuration is
    //  complete
    void HipModule::initialize(RuntimeImpl *runtime)
    {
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
            log_gpu.fatal() << "invalid number in hip device list: '" << p << "'";
            abort();
          }
          unsigned v = 0;
          do {
            v = (v * 10) + (*p++ - '0');
          } while(isdigit(*p));
          if(v >= gpu_info.size()) {
            log_gpu.fatal() << "requested hip device id out of range: " << v
                            << " >= " << gpu_info.size();
            abort();
          }
          // each GPU processor must have a device of its own
          if(std::find(fixed_indices.begin(), fixed_indices.end(), v) !=
             fixed_indices.end()) {
            log_gpu.fatal() << "duplicate hip device id in device list: " << v
                            << " (a device can be used by only one GPU processor)";
            abort();
          }
          fixed_indices.push_back(v);
          if(!*p)
            break;
          if(*p == ',') {
            p++; // skip comma and parse another integer
          } else {
            log_gpu.fatal() << "invalid separator in hip device list: '" << p << "'";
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

      // just use the GPUs in order right now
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
        //  it's too late
        // {
        //   hipError_t res = hipDevicePrimaryCtxSetFlags(gpu_info[i]->device,
        //               hipDeviceScheduleBlockingSync);
        //   assert((res == hipSuccess) || (res == hipErrorSetOnActiveProcess) || (res ==
        //   hipErrorContextAlreadyInUse));
        // }
        //
        // hipCtx_t context;
        //         hipError_t res = hipDevicePrimaryCtxRetain(&context,
        //                                                    gpu_info[i]->device);
        hipError_t res = hipSetDevice(gpu_info[idx]->device);
        CHECK_HIP(hipSetDeviceFlags(hipDeviceMapHost | hipDeviceScheduleBlockingSync));
        // a busy GPU might return INVALID_DEVICE or OUT_OF_MEMORY here
        if((res == hipErrorInvalidDevice) || (res == hipErrorOutOfMemory)) {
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
        CHECK_HIP(res);

        if(config->cfg_min_avail_mem > 0) {
          size_t total_mem, avail_mem;
          CHECK_HIP(hipMemGetInfo(&avail_mem, &total_mem));
          if(avail_mem < config->cfg_min_avail_mem) {
            log_gpu.info() << "GPU " << gpu_info[idx]->device
                           << " does not have enough available memory (" << avail_mem
                           << " < " << config->cfg_min_avail_mem << ") - skipping";
            // CHECK_HIP( hipDevicePrimaryCtxRelease(gpu_info[i]->device) );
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

        GPU *g = new GPU(this, gpu_info[idx], worker, idx);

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
    void HipModule::create_memories(RuntimeImpl *runtime)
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

      // a single ZC memory for everybody
      if((config->cfg_zc_mem_size > 0) && !gpus.empty()) {
        char *zcmem_gpu_base;
        // borrow GPU 0's context for the allocation call
        {
          AutoGPUContext agc(gpus[0]);

          hipError_t ret = hipHostMalloc(&zcmem_cpu_base, config->cfg_zc_mem_size,
                                         hipHostMallocPortable | hipHostMallocMapped);
          if(ret != hipSuccess) {
            if(ret == hipErrorMemoryAllocation) {
              log_gpu.fatal() << "insufficient device-mappable host memory: "
                              << config->cfg_zc_mem_size
                              << " bytes needed (from -ll:zsize)";
            } else {
              const char *errstring = "error message not available";
#if HIP_VERBOSE_ERROR_MSG == 1
              errstring = hipGetErrorName(ret);
#endif
              log_gpu.fatal() << "unexpected error from cuMemHostAlloc: result=" << ret
                              << " (" << errstring << ")";
            }
            abort();
          }
          CHECK_HIP(hipHostGetDevicePointer((void **)&zcmem_gpu_base, zcmem_cpu_base, 0));
          // right now there are asssumptions in several places that unified addressing
          // keeps
          //  the CPU and GPU addresses the same
          assert(zcmem_cpu_base == (void *)zcmem_gpu_base);
        }

        Memory m = runtime->next_local_memory_id();
        zcmem = new GPUZCMemory(runtime, m, zcmem_gpu_base, zcmem_cpu_base,
                                config->cfg_zc_mem_size, MemoryImpl::MKIND_ZEROCOPY,
                                Memory::Kind::Z_COPY_MEM);
        runtime->add_memory(zcmem);

        // add the ZC memory as a pinned memory to all GPUs
        for(unsigned i = 0; i < gpus.size(); i++) {
          char *gpuptr;
          hipError_t ret;
          {
            AutoGPUContext agc(gpus[i]);
            ret = hipHostGetDevicePointer((void **)&gpuptr, zcmem_cpu_base, 0);
          }
          if((ret == hipSuccess) && (gpuptr == zcmem_gpu_base)) {
            gpus[i]->pinned_sysmems.insert(zcmem->me);
          } else {
            log_gpu.warning() << "GPU #" << i
                              << " has an unexpected mapping for ZC memory!";
          }
        }
      }

      // allocate intermediate buffers in ZC memory for DMA engine
      if((config->cfg_zc_ib_size > 0) && !gpus.empty()) {
        char *zcib_gpu_base;
        {
          AutoGPUContext agc(gpus[0]);
          CHECK_HIP(hipHostMalloc(&zcib_cpu_base, config->cfg_zc_ib_size,
                                  hipHostMallocPortable | hipHostMallocMapped));
          CHECK_HIP(hipHostGetDevicePointer((void **)&zcib_gpu_base, zcib_cpu_base, 0));
          // right now there are asssumptions in several places that unified addressing
          // keeps
          //  the CPU and GPU addresses the same
          assert(zcib_cpu_base == (void *)zcib_gpu_base);
        }
        Memory m = runtime->next_local_ib_memory_id();
        IBMemory *ib_mem;
        ib_mem =
            new IBMemory(runtime, m, config->cfg_zc_ib_size, MemoryImpl::MKIND_ZEROCOPY,
                         Memory::Z_COPY_MEM, zcib_cpu_base, 0);
        runtime->add_ib_memory(ib_mem);
        // add the ZC memory as a pinned memory to all GPUs
        for(unsigned i = 0; i < gpus.size(); i++) {
          char *gpuptr;
          hipError_t ret;
          {
            AutoGPUContext agc(gpus[i]);
            ret = hipHostGetDevicePointer((void **)&gpuptr, zcib_cpu_base, 0);
          }
          if((ret == hipSuccess) && (gpuptr == zcib_gpu_base)) {
            gpus[i]->pinned_sysmems.insert(ib_mem->me);
          } else {
            log_gpu.warning() << "GPU #" << i << "has an unexpected mapping for"
                              << " intermediate buffers in ZC memory!";
          }
        }
      }

      // a single unified (managed) memory for everybody
      if((config->cfg_uvm_mem_size > 0) && !gpus.empty()) {
        char *uvm_gpu_base;
        // borrow GPU 0's context for the allocation call
        {
          AutoGPUContext agc(gpus[0]);

          hipError_t ret = hipMallocManaged((void **)&uvm_gpu_base,
                                            config->cfg_uvm_mem_size, hipMemAttachGlobal);
          if(ret != hipSuccess) {
            if(ret == hipErrorOutOfMemory) {
              log_gpu.fatal() << "unable to allocate managed memory: "
                              << config->cfg_uvm_mem_size
                              << " bytes needed (from -ll:msize)";
            } else {
              const char *errstring = hipGetErrorString(ret);
              log_gpu.fatal() << "unexpected error from cuMemAllocManaged: result=" << ret
                              << " (" << errstring << ")";
            }
            abort();
          }
        }

        uvm_base = reinterpret_cast<void *>(uvm_gpu_base);
        Memory m = runtime->next_local_memory_id();
        uvmmem =
            new GPUZCMemory(runtime, m, uvm_gpu_base, uvm_base, config->cfg_uvm_mem_size,
                            MemoryImpl::MKIND_MANAGED, Memory::Kind::GPU_MANAGED_MEM);
        runtime->add_memory(uvmmem);

        // add the managed memory to any GPU capable of coherent access
        for(unsigned i = 0; i < gpus.size(); i++) {
          auto *gpu = gpus[i];
          int concurrent_access = 0;
          hipError_t status;
          {
            AutoGPUContext agc(gpu);
            status = hipDeviceGetAttribute(&concurrent_access,
                                           hipDeviceAttributeConcurrentManagedAccess,
                                           gpu->info->device);
          }

          if((status == hipSuccess) && concurrent_access) {
            gpu->managed_mems.insert(uvmmem->me);
          } else {
            log_gpu.warning()
                << "GPU #" << i
                << " is not capable of concurrent access to managed memory!";
          }
        }
      }
    }

    // create any processors provided by the module (default == do nothing)
    //  (each new ProcessorImpl should use a Processor from
    //   RuntimeImpl::next_local_processor_id)
    void HipModule::create_processors(RuntimeImpl *runtime)
    {
      Module::create_processors(runtime);

      // each GPU needs a processor
      for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++)
        (*it)->create_processor(runtime,
                                2 << 20); // TODO: don't use hardcoded stack size...
    }

    /*static*/ void HipModule::configure_ipc_peers()
    {
#ifdef REALM_ON_LINUX
      HipModule *module = hip_module_singleton;
      const bool enabled =
          module && module->config->cfg_use_hip_ipc && !module->gpus.empty();
      NodeSet peers = Network::find_ipc_peers(enabled);
      if(enabled)
        module->hipipc_pending_responses.swap(peers);
#endif
    }

    // create any DMA channels provided by the module (default == do nothing)
    void HipModule::create_dma_channels(RuntimeImpl *runtime)
    {
      // before we create dma channels, see how many of the system memory ranges
      //  we can register with HIP
      if(config->cfg_pin_sysmem && !gpus.empty()) {
        const std::vector<MemoryImpl *> &local_mems =
            runtime->nodes[Network::my_node_id].memories;
        // <NEW_DMA> also add intermediate buffers into local_mems
        const std::vector<IBMemory *> &local_ib_mems =
            runtime->nodes[Network::my_node_id].ib_memories;
        std::vector<MemoryImpl *> all_local_mems;
        all_local_mems.insert(all_local_mems.end(), local_mems.begin(), local_mems.end());
        all_local_mems.insert(all_local_mems.end(), local_ib_mems.begin(),
                              local_ib_mems.end());
        // </NEW_DMA>
        for(std::vector<MemoryImpl *>::iterator it = all_local_mems.begin();
            it != all_local_mems.end(); it++) {
          // ignore FB/ZC memories or anything that doesn't have a "direct" pointer
          if(((*it)->kind == MemoryImpl::MKIND_GPUFB) ||
             ((*it)->kind == MemoryImpl::MKIND_ZEROCOPY) ||
             ((*it)->kind == MemoryImpl::MKIND_MANAGED))
            continue;

          // skip any memory that's over the max size limit for host
          //  registration
          if((config->cfg_hostreg_limit > 0) &&
             ((*it)->size > config->cfg_hostreg_limit)) {
            log_gpu.info() << "memory " << (*it)->me << " is larger than hostreg limit ("
                           << (*it)->size << " > " << config->cfg_hostreg_limit
                           << ") - skipping registration";
            continue;
          }

          void *base = (*it)->get_direct_ptr(0, (*it)->size);
          if(base == 0)
            continue;

          // using GPU 0's context, attempt a portable registration
          hipError_t ret;
          {
            AutoGPUContext agc(gpus[0]);
            ret = hipHostRegister(base, (*it)->size,
                                  hipHostRegisterPortable | hipHostRegisterMapped);
          }
          if(ret != hipSuccess) {
            log_gpu.info() << "failed to register mem " << (*it)->me << " (" << base
                           << " + " << (*it)->size << ") : " << ret;
            continue;
          }
          registered_host_ptrs.push_back(base);

          // now go through each GPU and verify that it got a GPU pointer (it may not
          // match the CPU
          //  pointer, but that's ok because we'll never refer to it directly)
          for(unsigned i = 0; i < gpus.size(); i++) {
            char *gpuptr;
            hipError_t ret;
            {
              AutoGPUContext agc(gpus[i]);
              ret = hipHostGetDevicePointer((void **)&gpuptr, base, 0);
            }
            if(ret == hipSuccess) {
              // no test for && ((void *)gpuptr == base)) {
              log_gpu.info() << "memory " << (*it)->me
                             << " successfully registered with GPU " << gpus[i]->proc->me;
              gpus[i]->pinned_sysmems.insert((*it)->me);
            } else {
              log_gpu.warning()
                  << "GPU #" << i << " has no mapping for registered memory ("
                  << (*it)->me << " at " << base << ") !?";
            }
          }
        }
      }

#ifdef REALM_ON_LINUX
      // Responses can arrive as soon as the request is sent.
      const NodeSet ipc_peers = hipipc_pending_responses;
      if(!ipc_peers.empty()) {
        log_hipipc.info() << "requesting hip ipc handles from " << ipc_peers.size()
                          << " peers";

        ActiveMessage<HipIpcRequest> amsg(ipc_peers);
        amsg->hostid = gethostid();
        amsg.commit();

        {
          AutoLock<> al(hipipc_mutex);
          while(!hipipc_pending_responses.empty())
            hipipc_condvar.wait();
        }
        log_hipipc.info() << "responses complete";
      }
#endif

      // now actually let each GPU make its channels
      for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++)
        (*it)->create_dma_channels(runtime);

      Module::create_dma_channels(runtime);
    }

    // create any code translators provided by the module (default == do nothing)
    void HipModule::create_code_translators(RuntimeImpl *runtime)
    {
      Module::create_code_translators(runtime);
    }

    // if a module has to do cleanup that involves sending messages to other
    //  nodes, this must be done in the pre-detach cleanup
    void HipModule::pre_detach_cleanup(void)
    {
      for(GPU *gpu : gpus) {
        if(gpu->hipipc_mappings.empty())
          continue;
        AutoGPUContext agc(gpu);
        for(const GPU::HipIpcMapping &mapping : gpu->hipipc_mappings)
          CHECK_HIP(hipIpcCloseMemHandle(reinterpret_cast<void *>(mapping.local_base)));
        gpu->hipipc_mappings.clear();
      }
    }

    // clean up any common resources created by the module - this will be called
    //  after all memories/processors/etc. have been shut down and destroyed
    void HipModule::cleanup(void)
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

      // use GPU 0's context to free ZC memory (if any)
      if(zcmem_cpu_base) {
        assert(!gpus.empty());
        AutoGPUContext agc(gpus[0]);
        CHECK_HIP(hipHostFree(zcmem_cpu_base));
      }

      if(zcib_cpu_base) {
        assert(!gpus.empty());
        AutoGPUContext agc(gpus[0]);
        CHECK_HIP(hipHostFree(zcib_cpu_base));
      }

      if(uvm_base) {
        assert(!gpus.empty());
        AutoGPUContext agc(gpus[0]);
        CHECK_HIP(hipFree(uvm_base));
      }

      // also unregister any host memory at this time
      if(!registered_host_ptrs.empty()) {
        AutoGPUContext agc(gpus[0]);
        for(std::vector<void *>::const_iterator it = registered_host_ptrs.begin();
            it != registered_host_ptrs.end(); ++it)
          CHECK_HIP(hipHostUnregister(*it));
        registered_host_ptrs.clear();
      }

      // and clean up anything that was needed for the replicated heap
      runtime->repl_heap.remove_listener(rh_listener);

      for(std::vector<GPU *>::iterator it = gpus.begin(); it != gpus.end(); it++) {
        delete *it;
      }
      gpus.clear();

      Module::cleanup();
    }

    unifiedHipStream_t *HipModule::get_task_hip_stream()
    {
      // if we're not in a gpu task, this'll be null
      if(ThreadLocal::current_gpu_stream)
        return ThreadLocal::current_gpu_stream->get_stream();
      else
        return 0;
    }

    void HipModule::set_task_ctxsync_required(bool is_required)
    {
      // if we're not in a gpu task, setting this will have no effect
      ThreadLocal::context_sync_required = (is_required ? 1 : 0);
    }

    bool HipModule::register_reduction(Event &event, const HipRedOpDesc *descs,
                                       size_t num)
    {
      std::vector<Event> events(num, Event::NO_EVENT);

      // Validate all entries before making any changes
      for(size_t didx = 0; didx < num; didx++) {
        ReductionOpUntyped *redop =
            get_runtime()->reduce_op_table.get(descs[didx].redop_id, nullptr);
        if(redop == nullptr) {
          log_gpu.debug("Failed to find pre-registered reduction operator %d",
                        descs[didx].redop_id);
          return false;
        }
        // Validate that proc is a GPU managed by this module
        bool found_gpu = false;
        for(GPU *g : gpus) {
          if(g->proc->me == descs[didx].proc) {
            found_gpu = true;
            break;
          }
        }
        if(!found_gpu) {
          log_gpu.debug("register_reduction: proc not found in HIP module");
          return false;
        }
      }

      for(size_t didx = 0; didx < num; didx++) {
        ReductionOpUntyped *redop =
            get_runtime()->reduce_op_table.get(descs[didx].redop_id, nullptr);
        assert(redop != nullptr); // already validated above

        // store basic kernel host function pointers
        if(descs[didx].apply_excl)
          redop->hip_apply_excl_fn = descs[didx].apply_excl;
        if(descs[didx].apply_nonexcl)
          redop->hip_apply_nonexcl_fn = descs[didx].apply_nonexcl;
        if(descs[didx].fold_excl)
          redop->hip_fold_excl_fn = descs[didx].fold_excl;
        if(descs[didx].fold_nonexcl)
          redop->hip_fold_nonexcl_fn = descs[didx].fold_nonexcl;

        // store advanced affine kernel host function pointers
        if(descs[didx].apply_excl_advanced)
          redop->hip_apply_excl_fn_advanced = descs[didx].apply_excl_advanced;
        if(descs[didx].apply_nonexcl_advanced)
          redop->hip_apply_nonexcl_fn_advanced = descs[didx].apply_nonexcl_advanced;
        if(descs[didx].fold_excl_advanced)
          redop->hip_fold_excl_fn_advanced = descs[didx].fold_excl_advanced;
        if(descs[didx].fold_nonexcl_advanced)
          redop->hip_fold_nonexcl_fn_advanced = descs[didx].fold_nonexcl_advanced;

        // store transpose kernel host function pointers
        if(descs[didx].apply_excl_transpose)
          redop->hip_apply_excl_fn_transpose = descs[didx].apply_excl_transpose;
        if(descs[didx].apply_nonexcl_transpose)
          redop->hip_apply_nonexcl_fn_transpose = descs[didx].apply_nonexcl_transpose;
        if(descs[didx].fold_excl_transpose)
          redop->hip_fold_excl_fn_transpose = descs[didx].fold_excl_transpose;
        if(descs[didx].fold_nonexcl_transpose)
          redop->hip_fold_nonexcl_fn_transpose = descs[didx].fold_nonexcl_transpose;

        events[didx] = get_runtime()->notify_register_reduction(descs[didx].redop_id);
      }

      event = Event::merge_events(events);
      return true;
    }

    // active messages for establishing HIP IPC mappings

    struct HipIpcResponseEntry {
      Memory mem;
      uintptr_t base_ptr;
      hipIpcMemHandle_t handle;
    };

    ////////////////////////////////////////////////////////////////////////
    //
    // struct HipIpcRequest

    /*static*/ void HipIpcRequest::handle_message(NodeID sender,
                                                  const HipIpcRequest &args,
                                                  const void *data, size_t datalen)
    {
      log_hipipc.info() << "request from node " << sender;
      HipModule *module = hip_module_singleton;

      std::vector<HipIpcResponseEntry> exported;

      bool do_export = false;
#ifdef REALM_ON_LINUX
      if(module && module->config->cfg_use_hip_ipc &&
         Network::shared_peers.contains(sender)) {
        // host id has to match as well
        long hostid = gethostid();
        if(hostid == args.hostid)
          do_export = true;
        else
          log_hipipc.info() << "hostid mismatch - us=" << hostid
                            << " them=" << args.hostid;
      }
#endif

      if(do_export) {
        for(GPU *gpu : module->gpus) {
          if(!gpu->fbmem)
            continue;
          HipIpcResponseEntry entry;
          AutoGPUContext agc(gpu);
          hipError_t ret = hipIpcGetMemHandle(&entry.handle, gpu->fbmem_base);
          log_hipipc.info() << "getmem handle " << static_cast<void *>(gpu->fbmem_base)
                            << " -> " << ret;
          if(ret == hipSuccess) {
            entry.mem = gpu->fbmem->me;
            entry.base_ptr = reinterpret_cast<uintptr_t>(gpu->fbmem_base);
            exported.push_back(entry);
          }
        }
      }

      size_t bytes = exported.size() * sizeof(HipIpcResponseEntry);
      ActiveMessage<HipIpcResponse> amsg(sender, bytes);
      amsg->count = exported.size();
      amsg.add_payload(exported.data(), bytes);
      amsg.commit();
    }

    ActiveMessageHandlerReg<HipIpcRequest> hip_ipc_request_handler;

    ////////////////////////////////////////////////////////////////////////
    //
    // struct HipIpcResponse

    /*static*/ void HipIpcResponse::handle_message(NodeID sender,
                                                   const HipIpcResponse &args,
                                                   const void *data, size_t datalen)
    {
      HipModule *module = hip_module_singleton;
      assert(module);

      assert(datalen == (args.count * sizeof(HipIpcResponseEntry)));
      const HipIpcResponseEntry *entries = static_cast<const HipIpcResponseEntry *>(data);

      if(args.count != 0) {
        for(GPU *gpu : module->gpus) {
          AutoGPUContext agc(gpu);
          for(unsigned i = 0; i < args.count; i++) {
            void *dptr = nullptr;
            hipError_t ret = hipIpcOpenMemHandle(&dptr, entries[i].handle,
                                                 hipIpcMemLazyEnablePeerAccess);
            log_hipipc.info() << "open result " << entries[i].mem << " orig=" << std::hex
                              << entries[i].base_ptr << " local=" << dptr << std::dec
                              << " ret=" << ret;
            if(ret != hipSuccess)
              continue;

            GPU::HipIpcMapping mapping;
            mapping.owner = sender;
            mapping.mem = entries[i].mem;
            mapping.local_base = reinterpret_cast<uintptr_t>(dptr);
            mapping.address_offset = entries[i].base_ptr - mapping.local_base;

            AutoLock<> al(module->hipipc_mutex);
            GPU::IpcStreamPool &pool = gpu->hipipc_streams[mapping.mem];
            if(pool.streams.empty()) {
              for(unsigned k = 0; k < gpu->p2p_streams_per_peer; k++)
                pool.streams.push_back(new GPUStream(
                    gpu, gpu->worker, module->config->cfg_dma_stream_priority));
            }
            mapping.stream_pool = &pool;
            gpu->hipipc_mappings.push_back(mapping);
          }
        }
      }

      {
        AutoLock<> al(module->hipipc_mutex);
        module->hipipc_pending_responses.remove(sender);
        if(module->hipipc_pending_responses.empty())
          module->hipipc_condvar.broadcast();
      }
    }

    ActiveMessageHandlerReg<HipIpcResponse> hip_ipc_response_handler;

    extern "C" {
    REALM_PUBLIC_API
    hipStream_t hipGetTaskStream() { return 0; }
    }; // extern "C"

  }; // namespace Hip
};   // namespace Realm
