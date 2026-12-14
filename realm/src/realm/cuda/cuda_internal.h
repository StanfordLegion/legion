/*
 * Copyright 2026 Stanford University, NVIDIA Corporation, Los Alamos National Laboratory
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

#ifndef REALM_CUDA_INTERNAL_H
#define REALM_CUDA_INTERNAL_H

#include "realm/cuda/cuda_module.h"

#include <array>
#include <memory>
#include <unordered_map>
#if !defined(CUDA_ENABLE_DEPRECATED)
// Ignore deprecation warnings from cuda headers
#define CUDA_ENABLE_DEPRECATED 1
#endif
#include <cuda.h>
#include <nvml.h>
#include <cupti.h>
#if defined(REALM_USE_CUDART_HIJACK)
#include <cuda_runtime_api.h> // For cudaDeviceProp
#endif

// For CUDA runtime's dim3 definition
#include <vector_types.h>

#include "realm/operation.h"
#include "realm/threads.h"
#include "realm/circ_queue.h"
#include "realm/indexspace.h"
#include "realm/proc_impl.h"
#include "realm/mem_impl.h"
#include "realm/bgwork.h"
#include "realm/transfer/channel.h"
#include "realm/transfer/ib_memory.h"
#include "realm/cuda/cuda_memcpy.h"

// Since CUDA TK11.0, runtime and driver error codes are 1:1 correlated
#define CHECK_CUDART(cmd) CHECK_CU((CUresult)(cmd))

#define REPORT_CU_ERROR(level, cmd, ret)                                                 \
  do {                                                                                   \
    const char *name, *str;                                                              \
    CUDA_DRIVER_FNPTR(Realm::Cuda::cuGetErrorName)(ret, &name);                          \
    CUDA_DRIVER_FNPTR(Realm::Cuda::cuGetErrorString)(ret, &str);                         \
    log_gpu.newmsg(level) << __FILE__ << '(' << __LINE__ << "):" << cmd << " = " << ret  \
                          << '(' << name << "): " << str;                                \
  } while(0)

#define CHECK_CU(cmd)                                                                    \
  do {                                                                                   \
    CUresult ret = (cmd);                                                                \
    if(ret != CUDA_SUCCESS) {                                                            \
      REPORT_CU_ERROR(Logger::LEVEL_FATAL, #cmd, ret);                                   \
      abort();                                                                           \
    }                                                                                    \
  } while(0)

#define REPORT_NVML_ERROR(level, cmd, ret)                                               \
  do {                                                                                   \
    log_gpu.newmsg(level) << __FILE__ << '(' << __LINE__ << "):" << cmd << " = " << ret; \
  } while(0)

#define CHECK_NVML(cmd)                                                                  \
  do {                                                                                   \
    nvmlReturn_t ret = (cmd);                                                            \
    if(ret != NVML_SUCCESS) {                                                            \
      REPORT_NVML_ERROR(Logger::LEVEL_FATAL, #cmd, ret);                                 \
      abort();                                                                           \
    }                                                                                    \
  } while(0)

#define IS_DEFAULT_STREAM(stream)                                                        \
  (((stream) == 0) || ((stream) == CU_STREAM_LEGACY) ||                                  \
   ((stream) == CU_STREAM_PER_THREAD))

#define REPORT_CUPTI_ERROR(level, cmd, ret)                                              \
  do {                                                                                   \
    log_gpu.newmsg(level) << __FILE__ << '(' << __LINE__ << "):" << cmd << " = " << ret; \
  } while(0)

#define CHECK_CUPTI(cmd)                                                                 \
  do {                                                                                   \
    CUptiResult ret = (cmd);                                                             \
    if(ret != CUPTI_SUCCESS) {                                                           \
      REPORT_CUPTI_ERROR(Logger::LEVEL_FATAL, #cmd, ret);                                \
      abort();                                                                           \
    }                                                                                    \
  } while(0)

namespace Realm {

  namespace Cuda {

    struct GPUInfo {
      int index; // index used by CUDA runtime
      CUdevice device;
      nvmlDevice_t nvml_dev;
      CUuuid uuid;
      int major;
      int minor;
      static const size_t MAX_NAME_LEN = 256;
      char name[MAX_NAME_LEN];
      size_t totalGlobalMem;
      static const size_t MAX_NUMA_NODE_LEN = 20;
      bool has_numa_preference;
      unsigned long numa_node_affinity[MAX_NUMA_NODE_LEN];
      std::set<CUdevice> peers; // other GPUs we can do p2p copies with
      int pci_busid;
      int pci_domainid;
      int pci_deviceid;
      size_t c2c_bandwidth = 0;      // Current enabled c2c bandwidth
      size_t pci_bandwidth = 0;      // Current enabled pci-e bandwidth
      size_t nvswitch_bandwidth = 0; // Current enabled nvswitch bandwidth
      bool host_gpu_same_va = false;
      std::vector<size_t> logical_peer_bandwidth;
      std::vector<size_t> logical_peer_latency;
      // Fabric information for this gpu
      bool fabric_supported = false;
      unsigned fabric_clique = -1U;
      CUuuid fabric_uuid = {0};
      bool pageable_access_supported = false;

#ifdef REALM_USE_CUDART_HIJACK
      cudaDeviceProp prop;
#endif
    };

    enum GPUMemcpyKind
    {
      GPU_MEMCPY_HOST_TO_DEVICE,
      GPU_MEMCPY_DEVICE_TO_HOST,
      GPU_MEMCPY_DEVICE_TO_DEVICE,
      GPU_MEMCPY_PEER_TO_PEER,
    };

    // Forard declaration
    class GPUProcessor;
    class GPUWorker;
    class GPUStream;
    class GPUFBMemory;
    class GPUDynamicFBMemory;
    class GPUZCMemory;
    class GPUFBIBMemory;
    class GPUAllocation;
    class GPU;
    class CudaModule;

    extern CudaModule *cuda_module_singleton;

    class GPUContextManager : public TaskContextManager {
    public:
      GPUContextManager(GPU *_gpu, GPUProcessor *proc);
      void *create_context(Task *task) const override;
      void destroy_context(Task *task, void *context) const override;
      void *create_context(InternalTask *task) const override;
      void destroy_context(InternalTask *task, void *context) const override;
      GPU *gpu = nullptr;
      GPUProcessor *proc = nullptr; // TODO(cperry): delete me
    };

    // an interface for receiving completion notification for a GPU operation
    //  (right now, just copies)
    class GPUCompletionNotification {
    public:
      virtual ~GPUCompletionNotification(void) {}

      virtual void request_completed(void) = 0;
    };

    class GPUWorkFence : public Realm::Operation::AsyncWorkItem {
    public:
      GPUWorkFence(GPU *gpu, Realm::Operation *op);
      ~GPUWorkFence();

      virtual void mark_finished(bool successful);

      virtual void request_cancellation(void);

      void enqueue_on_stream(GPUStream *stream);

      virtual void print(std::ostream &os) const;

      IntrusiveListLink<GPUWorkFence> fence_list_link;
      REALM_PMTA_DEFN(GPUWorkFence, IntrusiveListLink<GPUWorkFence>, fence_list_link);
      typedef IntrusiveList<GPUWorkFence, REALM_PMTA_USE(GPUWorkFence, fence_list_link),
                            DummyLock>
          FenceList;

    protected:
      static void cuda_callback(CUstream stream, CUresult res, void *data);
      GPU *gpu = nullptr;
    };

    class GPUWorkStart : public Realm::Operation::AsyncWorkItem {
    public:
      GPUWorkStart(Realm::Operation *op);

      virtual void request_cancellation(void) { return; };

      void enqueue_on_stream(GPUStream *stream);

      virtual void print(std::ostream &os) const;

      void mark_gpu_work_start();

    protected:
      static void cuda_start_callback(CUstream stream, CUresult res, void *data);
    };

    // a class that represents a CUDA stream and work associated with
    //  it (e.g. queued copies, events in flight)
    // a stream is also associated with a GPUWorker that it will register
    //  with when async work needs doing
    class GPUStream {
    public:
      GPUStream(GPU *_gpu, GPUWorker *_worker, int rel_priority = 0);
      ~GPUStream(void);

      GPU *get_gpu(void) const;
      REALM_INTERNAL_API_EXTERNAL_LINKAGE CUstream
      get_stream(void) const; // needed by librealm_kokkos.so

      // may be called by anybody to enqueue a copy or an event
      void add_fence(GPUWorkFence *fence);
      void add_start_event(GPUWorkStart *start);
      void add_notification(GPUCompletionNotification *notification);
      void add_event(CUevent event, GPUWorkFence *fence,
                     GPUCompletionNotification *notification = NULL,
                     GPUWorkStart *start = NULL);
      void wait_on_streams(const std::set<GPUStream *> &other_streams);

      // atomically checks rate limit counters and returns true if 'bytes'
      //  worth of copies can be submitted or false if not (in which case
      //  the progress counter on the xd will be updated when it should try
      //  again)
      bool ok_to_submit_copy(size_t bytes, XferDes *xd);
      bool reap_events(TimeLimit work_until);

    protected:
      // may only be tested with lock held
      bool has_work(void) const;

      GPU *gpu;
      GPUWorker *worker;

      CUstream stream;

      Mutex mutex;
      struct PendingEvent {
        CUevent event;
        GPUWorkFence *fence;
        GPUWorkStart *start;
        GPUCompletionNotification *notification;
      };
#ifdef USE_CQ
      Realm::CircularQueue<PendingEvent> pending_events;
#else
      std::deque<PendingEvent> pending_events;
#endif
    };

    // a GPUWorker is responsible for making progress on one or more GPUStreams -
    //  this may be done directly by a GPUProcessor or in a background thread
    //  spawned for the purpose
    class GPUWorker : public BackgroundWorkItem {
    public:
      GPUWorker(void);
      virtual ~GPUWorker(void);

      // adds a stream that has work to be done
      void add_stream(GPUStream *s);

      // used to start a dedicate thread (mutually exclusive with being
      //  registered with a background work manager)
      void start_background_thread(Realm::CoreReservationSet &crs, size_t stack_size);
      void shutdown_background_thread(void);

      bool do_work(TimeLimit work_until);

    public:
      void thread_main(void);

    protected:
      // used by the background thread
      // processes work on streams, optionally sleeping for work to show up
      // returns true if work remains to be done
      bool process_streams(bool sleep_on_empty);

      Mutex lock;
      Mutex::CondVar condvar;

      typedef CircularQueue<GPUStream *, 16> ActiveStreamQueue;
      ActiveStreamQueue active_streams;

      // used by the background thread (if any)
      Realm::CoreReservation *core_rsrv;
      Realm::Thread *worker_thread;
      bool thread_sleeping;
      atomic<bool> worker_shutdown_requested;
    };

    // a little helper class to manage a pool of CUevents that can be reused
    //  to reduce alloc/destroy overheads
    class GPUEventPool {
    public:
      GPUEventPool(int _batch_size = 256);

      // allocating the initial batch of events and cleaning up are done with
      //  these methods instead of constructor/destructor because we don't
      //  manage the GPU context in this helper class
      void init_pool(int init_size = 0 /* default == batch size */);
      void empty_pool(void);

      CUevent get_event(bool external = false);
      void return_event(CUevent e, bool external = false);

    protected:
      Mutex mutex;
      int batch_size, current_size, total_size, external_count;
      std::vector<CUevent> available_events;
    };

    // when the runtime hijack is not enabled/active, a cuCtxSynchronize
    //  is required to ensure a task's completion event covers all of its
    //  actions - rather than blocking an important thread, we create a
    //  small thread pool to handle these
    class ContextSynchronizer {
    public:
      ContextSynchronizer(GPU *_gpu, CUcontext _context, CoreReservationSet &crs,
                          int _max_threads);
      ~ContextSynchronizer();

      void add_fence(GPUWorkFence *fence);

      void shutdown_threads();

      void thread_main();

    protected:
      GPU *gpu;
      CUcontext context;
      int max_threads;
      Mutex mutex;
      Mutex::CondVar condvar;
      bool shutdown_flag;
      GPUWorkFence::FenceList fences;
      int total_threads, sleeping_threads, syncing_threads;
      std::vector<Thread *> worker_threads;
      CoreReservation *core_rsrv;
    };

    struct FatBin;
    struct RegisteredVariable;
    struct RegisteredFunction;

    // a GPU object represents our use of a given CUDA-capable GPU - this will
    //  have an associated CUDA context, a (possibly shared) worker thread, a
    //  processor, and an FB memory (the ZC memory is shared across all GPUs)
    class GPU {
    public:
      GPU(CudaModule *_module, GPUInfo *_info, GPUWorker *worker, CUcontext _context);
      ~GPU(void);

      void push_context(void);
      void pop_context(void);

      GPUAllocation &add_allocation(GPUAllocation &&alloc);

      void create_processor(RuntimeImpl *runtime, size_t stack_size);
      void create_fb_memory(RuntimeImpl *runtime, size_t size, size_t ib_size);
      void create_dynamic_fb_memory(RuntimeImpl *runtime, size_t max_size);

      void create_dma_channels(Realm::RuntimeImpl *r);

      bool can_access_peer(const GPU *peer) const;

      GPUStream *find_stream(CUstream stream) const;
      REALM_INTERNAL_API_EXTERNAL_LINKAGE GPUStream *
      get_null_task_stream(void) const; // needed by librealm_kokkos.so
      GPUStream *get_next_task_stream(bool create = false);
      GPUStream *get_next_d2d_stream();
      // Round-robins over the cfg_p2p_streams streams dedicated to `target_index`.
      GPUStream *get_next_p2p_stream(int target_index);
      // Round-robin over this GPU's host<->device stream pools (-ll:hd_streams).
      GPUStream *get_next_h2d_stream();
      GPUStream *get_next_d2h_stream();

      void launch_batch_affine_fill_kernel(void *fill_info, size_t dim, size_t elemSize,
                                           size_t volume, GPUStream *stream);
      void launch_batch_affine_kernel(void *copy_info, size_t dim, size_t elemSize,
                                      size_t volume, bool multifield_optimized,
                                      GPUStream *stream, uint64_t max_blocks);
      void launch_transpose_kernel(MemcpyTransposeInfo<size_t> &copy_info,
                                   size_t elemSize, GPUStream *stream);
      // Whether launch_transpose_kernel can copy rows of row_bytes bytes in elements of
      // elem_size bytes: a tile of the kernel must be at least one row wide.
      bool transpose_kernel_fits(size_t row_bytes, size_t elem_size) const;

      void launch_indirect_copy_kernel(void *copy_info, size_t dim, size_t addr_size,
                                       size_t field_size, size_t volume,
                                       GPUStream *stream);
      bool is_accessible_host_mem(const MemoryImpl *mem) const;
      bool is_accessible_gpu_mem(const MemoryImpl *mem) const;

      bool register_reduction(
          ReductionOpID redop_id, CUfunction apply_excl, CUfunction apply_nonexcl,
          CUfunction fold_excl, CUfunction fold_nonexcl, CUfunction apply_excl_advanced,
          CUfunction apply_nonexcl_advanced, CUfunction fold_excl_advanced,
          CUfunction fold_nonexcl_advanced, CUfunction apply_excl_transpose,
          CUfunction apply_nonexcl_transpose, CUfunction fold_excl_transpose,
          CUfunction fold_nonexcl_transpose);

    protected:
      CUmodule load_cuda_module(const void *data);

    public:
      ContextSynchronizer ctxsync;
      CudaModule *module = nullptr;
      GPUInfo *info = nullptr;
      GPUWorker *worker = nullptr;
      GPUProcessor *proc = nullptr;

      std::map<CUdeviceptr, GPUAllocation> allocations;
      GPUFBMemory *fbmem = nullptr;
      GPUDynamicFBMemory *fb_dmem = nullptr;
      GPUFBIBMemory *fb_ibmem = nullptr;

      CUcontext context = nullptr;

      CUmodule device_module = nullptr;

      struct GPUFuncInfo {
        CUfunction func;
        int occ_num_threads;
        int occ_num_blocks;
      };

      // The maximum value of log2(type_bytes) that cuda kernels handle.
      // log2(1 byte)   --> 0
      // log2(2 bytes)  --> 1
      // log2(4 bytes)  --> 2
      // log2(8 bytes)  --> 3
      // log2(16 bytes) --> 4
      static const size_t CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES = 5;

      GPUFuncInfo indirect_copy_kernels[REALM_MAX_DIM][CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES]
                                       [CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES];
      GPUFuncInfo batch_affine_kernels[REALM_MAX_DIM][CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES];
      GPUFuncInfo multi_batch_affine_kernels[REALM_MAX_DIM]
                                            [CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES];
      GPUFuncInfo batch_fill_affine_kernels[REALM_MAX_DIM]
                                           [CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES];
      GPUFuncInfo fill_affine_large_kernels[REALM_MAX_DIM]
                                           [CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES];
      GPUFuncInfo transpose_kernels[CUDA_MEMCPY_KERNEL_MAX2_LOG2_BYTES];
      uint64_t host_copy_max_blocks = 0; // blocks per SM times this GPU's SM count

      CUdeviceptr fbmem_base = 0;

      CUdeviceptr fb_ibmem_base = 0;

      // which system memories have been registered and can be used for cuMemcpyAsync
      std::set<Memory> pinned_sysmems;

      // managed memories we can concurrently access
      std::set<Memory> managed_mems;

      // which other FBs we have peer access to
      std::set<Memory> peer_fbs;

      // streams for different copy types and a pile for actual tasks
      // One pool per direction.  These were single streams until measurement showed a
      // 256 KiB host->FB copy taking 56x longer when it queued behind bulk traffic on the
      // same GPU, while identical traffic on OTHER GPUs' streams cost 2.7x -- the same
      // head-of-line blocking the peer streams had.  hd_streams_per_dir is clamped to >=1
      // so the round-robin modulo cannot divide by zero.
      std::vector<GPUStream *> host_to_device_streams;
      std::vector<GPUStream *> device_to_host_streams;
      unsigned hd_streams_per_dir = 1; // == max(1, cfg_hd_streams), fixed at ctor
      atomic<unsigned> next_h2d_stream = atomic<unsigned>(0);
      atomic<unsigned> next_d2h_stream = atomic<unsigned>(0);
      GPUStream *device_to_device_stream = nullptr;
      std::vector<GPUStream *> device_to_device_streams;
      // flat: [target_index * p2p_streams_per_peer + k].  Flat rather than nested so
      // the single delete_container_contents() in the destructor still works; entries
      // for this GPU itself stay null (deleting null is fine).
      std::vector<GPUStream *> peer_to_peer_streams;
      unsigned p2p_streams_per_peer = 1; // == max(1, cfg_p2p_streams), fixed at ctor
      std::vector<GPUStream *> task_streams;
      atomic<unsigned> next_task_stream = atomic<unsigned>(0);
      atomic<unsigned> next_d2d_stream = atomic<unsigned>(0);
      // One rotation counter PER TARGET.  A single shared counter (as the d2d path
      // uses, where there is only ever one target) would correlate with the target:
      // with 2 streams and 2 active peers the counter alternates, so one peer would
      // always land on stream 0 and the other always on stream 1 -- each peer would
      // use exactly one stream and the extra streams would do nothing.
      std::vector<atomic<unsigned>> next_p2p_stream;
      size_t cupti_activity_refcount = 0;

      GPUEventPool event_pool;

      // this can technically be different in each context (but probably isn't
      //  in practice)
      int least_stream_priority, greatest_stream_priority;

      // All imported memories from one remote GPU share a pool. The pool is
      // constructed during IPC setup and remains stable until GPU shutdown.
      struct IpcStreamPool {
        std::vector<GPUStream *> streams;
        atomic<unsigned> next_stream = atomic<unsigned>(0);

        GPUStream *get_next_stream()
        {
          assert(!streams.empty());
          return streams[next_stream.fetch_add(1) % streams.size()];
        }
      };
      using IpcStreamKey = std::pair<NodeID, std::array<char, sizeof(CUuuid)>>;

      struct CudaIpcMapping {
        NodeID owner;
        GPU *src_gpu;
        IpcStreamPool *stream_pool = nullptr;
        Memory mem;
        uintptr_t local_base;
        uintptr_t address_offset; // add to convert from original to local base
      };
      std::vector<CudaIpcMapping> cudaipc_mappings;
      std::map<IpcStreamKey, IpcStreamPool> cudaipc_streams;
      Mutex alloc_mutex;
      const CudaIpcMapping *find_ipc_mapping(Memory mem) const;

      struct GPUReductionOpEntry {
        CUfunction apply_nonexcl = nullptr;
        CUfunction apply_excl = nullptr;
        CUfunction fold_nonexcl = nullptr;
        CUfunction fold_excl = nullptr;
        CUfunction apply_nonexcl_advanced = nullptr;
        CUfunction apply_excl_advanced = nullptr;
        CUfunction fold_nonexcl_advanced = nullptr;
        CUfunction fold_excl_advanced = nullptr;
        CUfunction apply_nonexcl_transpose = nullptr;
        CUfunction apply_excl_transpose = nullptr;
        CUfunction fold_nonexcl_transpose = nullptr;
        CUfunction fold_excl_transpose = nullptr;
      };

      std::unordered_map<ReductionOpID, GPUReductionOpEntry> gpu_reduction_table;
    };

    // helper to push/pop a GPU's context by scope
    class AutoGPUContext {
    public:
      AutoGPUContext(GPU &_gpu);
      AutoGPUContext(GPU *_gpu);
      ~AutoGPUContext(void);

    protected:
      GPU *gpu;
    };

    class REALM_INTERNAL_API_EXTERNAL_LINKAGE GPUProcessor // needed by librealm_kokkos.so
      : public Realm::LocalTaskProcessor {
    public:
      GPUProcessor(RuntimeImpl *runtime_impl, GPU *_gpu, Processor _me,
                   Realm::CoreReservationSet &crs, size_t _stack_size);
      virtual ~GPUProcessor(void);

    public:
      virtual bool register_task(Processor::TaskFuncID func_id, CodeDescriptor &codedesc,
                                 const ByteArrayRef &user_data);

      virtual void shutdown(void);

    protected:
      virtual void execute_task(Processor::TaskFuncID func_id,
                                const ByteArrayRef &task_args);

    public:
      GPU *gpu;

    protected:
      Realm::CoreReservation *core_rsrv;

      struct GPUTaskTableEntry {
        Processor::TaskFuncPtr fnptr;
        Cuda::StreamAwareTaskFuncPtr stream_aware_fnptr;
        ByteArray user_data;
      };

      // we're not using the parent's task table, but we can use the mutex
      // RWLock task_table_mutex;
      std::map<Processor::TaskFuncID, GPUTaskTableEntry> gpu_task_table;
    };

    // this can be attached to any MemoryImpl if the underlying memory is
    //  guaranteed to belong to a given CUcontext - this will allow that
    //  context's processor and dma channels to work with it
    // the creator is expected to know what CUcontext they want but need
    //  not know which GPU object that corresponds to
    class CudaDeviceMemoryInfo : public ModuleSpecificInfo {
    public:
      CudaDeviceMemoryInfo(CUcontext _context);

      CUcontext context;
      GPU *gpu;
    };

    class GPUFBMemory : public LocalManagedMemory {
    public:
      GPUFBMemory(RuntimeImpl *_runtime_impl, Memory _me, GPU *_gpu, CUdeviceptr _base,
                  size_t _size);

      virtual ~GPUFBMemory(void);

      // these work, but they are SLOW
      virtual void get_bytes(off_t offset, void *dst, size_t size);
      virtual void put_bytes(off_t offset, const void *src, size_t size);

      virtual void *get_direct_ptr(off_t offset, size_t size);

      // GPUFBMemory supports ExternalCudaMemoryResource and
      //  ExternalCudaArrayResource
      virtual bool attempt_register_external_resource(RegionInstanceImpl *inst,
                                                      size_t &inst_offset);
      virtual void unregister_external_resource(RegionInstanceImpl *inst);

      // for re-registration purposes, generate an ExternalInstanceResource *
      //  (if possible) for a given instance, or a subset of one
      virtual ExternalInstanceResource *
      generate_resource_info(RegionInstanceImpl *inst, const IndexSpaceGeneric *subspace,
                             span<const FieldID> fields, bool read_only);

    public:
      GPU *gpu;
      CUdeviceptr base;
      NetworkSegment local_segment;
    };

    class GPUDynamicFBMemory : public MemoryImpl {
    public:
      GPUDynamicFBMemory(RuntimeImpl *_runtime_impl, Memory _me, GPU *_gpu,
                         size_t _max_size);

      virtual ~GPUDynamicFBMemory(void);
      void cleanup(void);

      // deferred allocation not supported
      virtual AllocationResult allocate_storage_immediate(RegionInstanceImpl *inst,
                                                          bool need_alloc_result,
                                                          bool poisoned,
                                                          TimeLimit work_until);

      virtual void release_storage_immediate(RegionInstanceImpl *inst, bool poisoned,
                                             TimeLimit work_until);

      // these work, but they are SLOW
      virtual void get_bytes(off_t offset, void *dst, size_t size);
      virtual void put_bytes(off_t offset, const void *src, size_t size);

      virtual void *get_direct_ptr(off_t offset, size_t size);

      // GPUDynamicFBMemory supports ExternalCudaMemoryResource and
      //  ExternalCudaArrayResource
      virtual bool attempt_register_external_resource(RegionInstanceImpl *inst,
                                                      size_t &inst_offset);
      virtual void unregister_external_resource(RegionInstanceImpl *inst);

      // for re-registration purposes, generate an ExternalInstanceResource *
      //  (if possible) for a given instance, or a subset of one
      virtual ExternalInstanceResource *
      generate_resource_info(RegionInstanceImpl *inst, const IndexSpaceGeneric *subspace,
                             span<const FieldID> fields, bool read_only);

    public:
      GPU *gpu;
      Mutex mutex;
      size_t cur_size;
      std::map<RegionInstance, std::pair<CUdeviceptr, size_t>> alloc_bases;
      NetworkSegment local_segment;
    };

    class GPUZCMemory : public LocalManagedMemory {
    public:
      GPUZCMemory(RuntimeImpl *_runtime_impl, GPU *gpu, Memory _me, CUdeviceptr _gpu_base,
                  void *_cpu_base, size_t _size, MemoryKind _kind,
                  Memory::Kind _lowlevel_kind);

      virtual ~GPUZCMemory(void);

      virtual void get_bytes(off_t offset, void *dst, size_t size);

      virtual void put_bytes(off_t offset, const void *src, size_t size);

      virtual void *get_direct_ptr(off_t offset, size_t size);

      // GPUZCMemory supports ExternalCudaPinnedHostResource
      virtual bool attempt_register_external_resource(RegionInstanceImpl *inst,
                                                      size_t &inst_offset);
      virtual void unregister_external_resource(RegionInstanceImpl *inst);

      // for re-registration purposes, generate an ExternalInstanceResource *
      //  (if possible) for a given instance, or a subset of one
      virtual ExternalInstanceResource *
      generate_resource_info(RegionInstanceImpl *inst, const IndexSpaceGeneric *subspace,
                             span<const FieldID> fields, bool read_only);

    public:
      CUdeviceptr gpu_base;
      char *cpu_base;
      NetworkSegment local_segment;
    };

    class GPUFBIBMemory : public IBMemory {
    public:
      GPUFBIBMemory(RuntimeImpl *_runtime_impl, Memory _me, GPU *_gpu, CUdeviceptr _base,
                    size_t _size);

    public:
      GPU *gpu;
      CUdeviceptr base;
      NetworkSegment local_segment;
    };

    class GPURequest;

    class GPUCompletionEvent : public GPUCompletionNotification {
    public:
      void request_completed(void);

      GPURequest *req;
    };

    class GPURequest : public Request {
    public:
      const void *src_base;
      void *dst_base;
      // off_t src_gpu_off, dst_gpu_off;
      GPU *dst_gpu;
      GPUCompletionEvent event;
    };

    class GPUIndirectTransferCompletion : public GPUCompletionNotification {
    public:
      GPUIndirectTransferCompletion(
          XferDes *_xd, int _read_port_idx, size_t _read_offset, size_t _read_size,
          int _write_port_idx, size_t _write_offset, size_t _write_size,
          int _read_ind_port_idx = -1, size_t _read_ind_offset = 0,
          size_t _read_ind_size = 0, int _write_ind_port_idx = -1,
          size_t _write_ind_offset = 0, size_t _write_ind_size = 0);

      virtual void request_completed(void);

    protected:
      XferDes *xd;
      int read_port_idx;
      size_t read_offset, read_size;
      int read_ind_port_idx;
      size_t read_ind_offset, read_ind_size;
      int write_port_idx;
      size_t write_offset, write_size;
      int write_ind_port_idx;
      size_t write_ind_offset, write_ind_size;
    };

    class GPUTransferCompletion : public GPUCompletionNotification {
    public:
      GPUTransferCompletion(XferDes *_xd, int _read_port_idx, size_t _read_offset,
                            size_t _read_size, int _write_port_idx, size_t _write_offset,
                            size_t _write_size);

      virtual void request_completed(void);

    protected:
      XferDes *xd;
      int read_port_idx;
      size_t read_offset, read_size;
      int write_port_idx;
      size_t write_offset, write_size;
    };

    class MemSpecificCudaArray : public MemSpecificInfo {
    public:
      MemSpecificCudaArray(CUarray _array);
      virtual ~MemSpecificCudaArray();

      CUarray array;
    };

    class AddressInfoCudaArray : public TransferIterator::AddressInfoCustom {
    public:
      virtual int set_rect(const RegionInstanceImpl *inst,
                           const InstanceLayoutPieceBase *piece, size_t field_size,
                           size_t field_offset, int ndims, const int64_t lo[/*ndims*/],
                           const int64_t hi[/*ndims*/], const int order[/*ndims*/]);

      CUarray array;
      int dim;
      size_t pos[3];
      size_t width_in_bytes, height, depth;
    };

    class GPUChannel;

    class GPUXferDes : public XferDes {
    public:
      GPUXferDes(uintptr_t _dma_op, Channel *_channel, NodeID _launch_node,
                 XferDesID _guid, const std::vector<XferDesPortInfo> &inputs_info,
                 const std::vector<XferDesPortInfo> &outputs_info, int _priority);

      long get_requests(Request **requests, long nr);

      bool progress_xd(GPUChannel *channel, TimeLimit work_until);

      static size_t read_address_entry(AffineCopyInfo<3> &copy_infos, size_t &min_align,
                                       MemcpyTransposeInfo<size_t> &transpose_info,
                                       AddressListCursor &in_alc, uintptr_t in_base,
                                       AddressListCursor &out_alc, uintptr_t out_base,
                                       size_t bytes_left, size_t max_xfer_fields,
                                       size_t &fields_total);

    private:
      std::vector<GPU *> src_gpus, dst_gpus;
      std::vector<bool> dst_is_ipc;

      // Mininum amount to transfer in a single quantum before returning in order to
      // ensure forward progress
      // TODO: make controllable
      static constexpr size_t min_xfer_size = 4 << 20;
      // Maximum amount to transfer in a single quantum in order to ensure other requests
      // have a chance to make forward progress.  This should be large enough that the
      // overhead of splitting the copy shouldn't be noticable in terms of latency (4GiB
      // should be good here for most purposes)
      // TODO: make controllable
      static constexpr size_t max_xfer_size = 4ULL * 1024ULL * 1024ULL * 1024ULL;
      static constexpr size_t max_xfer_fields = 2000;
    };

    class GPUIndirectChannel;

    class GPUIndirectXferDes : public XferDes {
    public:
      GPUIndirectXferDes(uintptr_t _dma_op, Channel *_channel, NodeID _launch_node,
                         XferDesID _guid, const std::vector<XferDesPortInfo> &inputs_info,
                         const std::vector<XferDesPortInfo> &outputs_info, int _priority,
                         XferDesRedopInfo _redop_info);

      long get_requests(Request **requests, long nr);
      bool progress_xd(GPUIndirectChannel *channel, TimeLimit work_until);

    protected:
      std::vector<GPU *> src_gpus, dst_gpus;
      std::vector<bool> dst_is_ipc;
    };

    class GPUIndirectChannel
      : public SingleXDQChannel<GPUIndirectChannel, GPUIndirectXferDes> {
    public:
      GPUIndirectChannel(GPU *_src_gpu, XferDesKind _kind, BackgroundWorkManager *bgwork);
      ~GPUIndirectChannel();

      // multi-threading of cuda copies for a given device is disabled by
      //  default (can be re-enabled with -cuda:mtdma 1)
      static const bool is_ordered = true;

      virtual bool needs_wrapping_iterator() const;
      virtual Memory suggest_ib_memories() const;

      virtual RemoteChannelInfo *construct_remote_info() const;

      virtual uint64_t
      supports_path(ChannelCopyInfo channel_copy_info, CustomSerdezID src_serdez_id,
                    CustomSerdezID dst_serdez_id, ReductionOpID redop_id,
                    size_t total_bytes, const std::vector<size_t> *src_frags,
                    const std::vector<size_t> *dst_frags, XferDesKind *kind_ret = 0,
                    unsigned *bw_ret = 0, unsigned *lat_ret = 0);

      virtual bool supports_indirection_memory(Memory mem) const;

      virtual XferDes *create_xfer_des(uintptr_t dma_op, NodeID launch_node,
                                       XferDesID guid,
                                       const std::vector<XferDesPortInfo> &inputs_info,
                                       const std::vector<XferDesPortInfo> &outputs_info,
                                       int priority, XferDesRedopInfo redop_info,
                                       const void *fill_data, size_t fill_size,
                                       size_t fill_total);

      long submit(Request **requests, long nr);
      GPU *get_gpu() const { return src_gpu; }

    protected:
      friend class GPUIndirectXferDes;
      GPU *src_gpu;
    };

    class GPUIndirectRemoteChannelInfo : public SimpleRemoteChannelInfo {
    public:
      GPUIndirectRemoteChannelInfo(NodeID _owner, XferDesKind _kind,
                                   uintptr_t _remote_ptr,
                                   const std::vector<Channel::SupportedPath> &_paths,
                                   const std::vector<Memory> &_indirect_memories);

      virtual RemoteChannel *create_remote_channel();

      template <typename S>
      bool serialize(S &serializer) const;

      template <typename S>
      static RemoteChannelInfo *deserialize_new(S &deserializer);

    protected:
      static Serialization::PolymorphicSerdezSubclass<RemoteChannelInfo,
                                                      GPUIndirectRemoteChannelInfo>
          serdez_subclass;
    };

    class GPUIndirectRemoteChannel : public RemoteChannel {
      friend class GPUIndirectRemoteChannelInfo;

    public:
      GPUIndirectRemoteChannel(uintptr_t _remote_ptr,
                               const std::vector<Memory> &_indirect_memories);
      virtual Memory suggest_ib_memories() const;
      virtual bool needs_wrapping_iterator() const;
      virtual uint64_t
      supports_path(ChannelCopyInfo channel_copy_info, CustomSerdezID src_serdez_id,
                    CustomSerdezID dst_serdez_id, ReductionOpID redop_id,
                    size_t total_bytes, const std::vector<size_t> *src_frags,
                    const std::vector<size_t> *dst_frags, XferDesKind *kind_ret /*= 0*/,
                    unsigned *bw_ret /*= 0*/, unsigned *lat_ret /*= 0*/);
    };

    class GPUChannel : public SingleXDQChannel<GPUChannel, GPUXferDes> {
    public:
      GPUChannel(GPU *_src_gpu, XferDesKind _kind, BackgroundWorkManager *bgwork);
      ~GPUChannel();

      // multi-threading of cuda copies for a given device is disabled by
      //  default (can be re-enabled with -cuda:mtdma 1)
      static const bool is_ordered = true;

      virtual XferDes *create_xfer_des(uintptr_t dma_op, NodeID launch_node,
                                       XferDesID guid,
                                       const std::vector<XferDesPortInfo> &inputs_info,
                                       const std::vector<XferDesPortInfo> &outputs_info,
                                       int priority, XferDesRedopInfo redop_info,
                                       const void *fill_data, size_t fill_size,
                                       size_t fill_total);

      long submit(Request **requests, long nr);
      GPU *get_gpu() const { return src_gpu; }

      virtual RemoteChannelInfo *construct_remote_info() const;

      virtual bool support_idindexed_fields(Memory src_mem, Memory dst_mem) const
      {
        return true;
      }

    private:
      GPU *src_gpu;
    };

    class GPURemoteChannelInfo : public SimpleRemoteChannelInfo {
    public:
      GPURemoteChannelInfo(NodeID _owner, XferDesKind _kind, uintptr_t _remote_ptr,
                           const std::vector<Channel::SupportedPath> &_paths);

      virtual RemoteChannel *create_remote_channel();

      template <typename S>
      bool serialize(S &serializer) const;

      template <typename S>
      static RemoteChannelInfo *deserialize_new(S &deserializer);

    protected:
      static Serialization::PolymorphicSerdezSubclass<RemoteChannelInfo,
                                                      GPURemoteChannelInfo>
          serdez_subclass;
    };

    class GPURemoteChannel : public RemoteChannel {
      friend class GPURemoteChannelInfo;

      GPURemoteChannel(uintptr_t _remote_ptr);

    public:
      virtual bool support_idindexed_fields(Memory src_mem, Memory dst_mem) const
      {
        return true;
      }
    };

    class GPUfillChannel;

    class GPUfillXferDes : public XferDes {
    public:
      GPUfillXferDes(uintptr_t _dma_op, Channel *_channel, NodeID _launch_node,
                     XferDesID _guid, const std::vector<XferDesPortInfo> &inputs_info,
                     const std::vector<XferDesPortInfo> &outputs_info, int _priority,
                     const void *_fill_data, size_t _fill_size, size_t _fill_total);

      long get_requests(Request **requests, long nr);

      bool progress_xd(GPUfillChannel *channel, TimeLimit work_until);

    protected:
      size_t reduced_fill_size;
    };

    class GPUfillChannel : public SingleXDQChannel<GPUfillChannel, GPUfillXferDes> {
    public:
      GPUfillChannel(GPU *_gpu, BackgroundWorkManager *bgwork);

      // multiple concurrent cuda fills ok
      static const bool is_ordered = false;

      virtual XferDes *create_xfer_des(uintptr_t dma_op, NodeID launch_node,
                                       XferDesID guid,
                                       const std::vector<XferDesPortInfo> &inputs_info,
                                       const std::vector<XferDesPortInfo> &outputs_info,
                                       int priority, XferDesRedopInfo redop_info,
                                       const void *fill_data, size_t fill_size,
                                       size_t fill_total);

      long submit(Request **requests, long nr);

    protected:
      friend class GPUfillXferDes;

      GPU *gpu;
    };

    class GPUreduceChannel;

    struct KernelVariantDesc {
      void *host_proxy;
      CUfunction GPU::GPUReductionOpEntry::*cache_field;
    };

    class GPUreduceXferDes : public XferDes {
    public:
      GPUreduceXferDes(uintptr_t _dma_op, Channel *_channel, NodeID _launch_node,
                       XferDesID _guid, const std::vector<XferDesPortInfo> &inputs_info,
                       const std::vector<XferDesPortInfo> &outputs_info, int _priority,
                       XferDesRedopInfo _redop_info);

      long get_requests(Request **requests, long nr);

      bool progress_xd(GPUreduceChannel *channel, TimeLimit work_until);
      bool fast_reduction_kernel_mode(GPUreduceChannel *channel, const size_t max_bytes,
                                      XferPort *in_port, XferPort *out_port,
                                      const size_t in_span_start,
                                      const size_t out_span_start);

      void setup_redop_kernel(GPUreduceChannel *channel, void *params,
                              const size_t in_span_start, const size_t out_span_start,
                              const size_t in_elem_size, const size_t out_elem_size,
                              const size_t elems, const bool has_transpose);
      void record_redop_advanced_kernel(GPU *gpu);

      KernelVariantDesc describe_kernel_variant(GPU *cpu, bool is_advanced);
      bool resolve_kernel_slot(GPU *gpu, void *host_proxy, CUfunction &kernel_out,
                               CUfunction GPU::GPUReductionOpEntry::*cache_field);

    protected:
      XferDesRedopInfo redop_info;
      const ReductionOpUntyped *redop;
      CUfunction kernel;
      CUfunction kernel_advanced;
      CUfunction kernel_transpose;
      const void *kernel_host_proxy;
      const void *kernel_host_proxy_advanced;
      const void *kernel_host_proxy_transpose;
      GPUStream *stream;
      std::vector<GPU *> src_gpus;
      std::vector<bool> src_is_ipc;
    };

    class GPUreduceChannel : public SingleXDQChannel<GPUreduceChannel, GPUreduceXferDes> {
    public:
      GPUreduceChannel(GPU *_gpu, BackgroundWorkManager *bgwork);

      // multiple concurrent cuda reduces ok
      static const bool is_ordered = false;

      // helper method here so that GPUreduceRemoteChannel can use it too
      bool supports_redop(ReductionOpID redop_id) const override;

      RemoteChannelInfo *construct_remote_info() const override;

      XferDes *create_xfer_des(uintptr_t dma_op, NodeID launch_node, XferDesID guid,
                               const std::vector<XferDesPortInfo> &inputs_info,
                               const std::vector<XferDesPortInfo> &outputs_info,
                               int priority, XferDesRedopInfo redop_info,
                               const void *fill_data, size_t fill_size,
                               size_t fill_total) override;

      long submit(Request **requests, long nr) override;

    protected:
      friend class GPUreduceXferDes;

      GPU *gpu;
    };

    class GPUreduceRemoteChannelInfo : public SimpleRemoteChannelInfo {
    public:
      GPUreduceRemoteChannelInfo(NodeID _owner, XferDesKind _kind, uintptr_t _remote_ptr,
                                 const std::vector<Channel::SupportedPath> &_paths);

      virtual RemoteChannel *create_remote_channel();

      template <typename S>
      bool serialize(S &serializer) const;

      template <typename S>
      static RemoteChannelInfo *deserialize_new(S &deserializer);

    protected:
      static Serialization::PolymorphicSerdezSubclass<RemoteChannelInfo,
                                                      GPUreduceRemoteChannelInfo>
          serdez_subclass;
    };

    class GPUreduceRemoteChannel : public RemoteChannel {
      friend class GPUreduceRemoteChannelInfo;

      GPUreduceRemoteChannel(uintptr_t _remote_ptr);
    };

    // active message for establishing cuda ipc mappings
    struct CudaIpcImportRequest {
      unsigned count = 0;
#if !defined(REALM_ON_WINDOWS)
      long hostid = 0;
#endif
      static void handle_message(NodeID sender, const CudaIpcImportRequest &args,
                                 const void *data, size_t datalen);
    };

    class GPUReplHeapListener : public ReplicatedHeap::Listener {
    public:
      GPUReplHeapListener(CudaModule *_module);

      virtual void chunk_created(void *base, size_t bytes);
      virtual void chunk_destroyed(void *base, size_t bytes);

    protected:
      CudaModule *module;
    };

    /// @brief Class for managing the lifetime of a given gpu allocation.  As instances of
    /// this class own an underlying resource they are not copyable and must be
    /// std::move'd (thus invalidating the original variable) or references made
    class GPUAllocation {
    public:
      // -- Constructors --
      GPUAllocation(void) = default;
      GPUAllocation(GPUAllocation &&other) noexcept;
      GPUAllocation(const GPUAllocation &) = delete;
      GPUAllocation &operator=(GPUAllocation &&) noexcept;
      GPUAllocation &operator=(const GPUAllocation &) = delete;
      ~GPUAllocation();

      // --- Accessors ---
      inline operator bool(void) const { return dev_ptr != 0; }
      /// @brief Accessor for the file descriptor or win32 HANDLE associated with the
      /// allocation.  This handle can be shared with other APIs or other processes and
      /// opened with GPUAllocation::open_handle.
      /// @note it is the caller's responsibility to close the handle afterward to prevent
      /// resource leaks.
      OsHandle get_os_handle(void) const;

      /// @brief Retrieves the CUipcMemHandle for this allocation that can be used with
      /// GPUAllocation::open_ipc
      /// @param handle The CUipcMemHandle associated with this allocation
      /// @return True if this allocation has an IPC handle to retrieve, false otherwise.
      inline bool get_ipc_handle(CUipcMemHandle &handle) const
      {
        if(has_ipc_handle) {
          handle = ipc_handle;
        }
        return has_ipc_handle;
      }
#if CUDA_VERSION >= 12030
      /// @brief Retrieves the CUmemFabricHandle associated with the allocation that can
      /// be used with GPUAllocation::open_fabric
      /// @param handle The CUmemFabricHandle associated with this allocation
      /// @return True if the allocation has a fabric handle to retrieve, false otherwise.
      bool get_fabric_handle(CUmemFabricHandle &handle) const;
#endif
      /// @brief Retrieves the base CUdeviceptr for the associated allocation that can be
      /// used to access the underlying memory of the allocation from the device or with
      /// cuda apis that take a CUdeviceptr.
      /// @note This device pointer is relative to the owning GPU, not to other GPUs. This
      /// is typically not an issue unless CUDA's unified virtual addressing is not
      /// available, which for almost all supported systems is always the case and is
      /// detected and handled elsewhere.
      /// @return The device address to use.
      inline CUdeviceptr get_dptr(void) const { return dev_ptr; }
      /// @brief Retrieves the owning GPU.
      /// @return GPU that owns this allocation
      inline GPU *get_gpu(void) const { return gpu; }
      /// @brief Retrieves the given size of the allocation
      /// @return The size of this allocation
      inline size_t get_size(void) const { return size; }

      /// @brief Retrieves the CPU accessible base address for the allocation, or nullptr
      /// if there is no way to access this allocation from the CPU
      /// @tparam T The type of the return type to cast to
      /// @return The CPU visible address for accessing this allocation, or nullptr if no
      /// such access is possible
      template <typename T = void>
      T *get_hptr(void) const
      {
        return static_cast<T *>(host_ptr);
      }

      /// @brief Retrieves the default win32 shared attributes for creating a shared
      /// object that can be set in CUmemAllocationProp::win32Metadata and passed to
      /// GPUAllocation::allocate_mmap.
      /// @return A pointer to the default shared attributes.  This pointer is internally
      /// managed and should never be freed
      static void *get_win32_shared_attributes(void);

      // -- Allocators --

      /// @brief Allocates device-located memory for the given gpu with the given size and
      /// features
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param size Size of the requested allocation
      /// @param peer_enabled True if the allocation needs to be accessible via all the
      /// GPU's peers
      /// @param shareable True if the allocation needs to be shareable
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *allocate_dev(GPU *gpu, size_t size, bool peer_enabled = true,
                                         bool shareable = true);
      /// @brief Allocates memory based on the CUmemAllocationProp passed to it, and maps
      /// the memory according to the given vaddr or a newly retrieve vaddr if one is not
      /// provided.
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param prop Memory properties to be passed to cuMemCreate for allocation
      /// @param size Size of the requested allocation
      /// @param vaddr An externally managed virtual address to map the created allocation
      /// to.  Passing zero here indicates that a new virtual address range should be
      /// requested and assigned, which can be retrieved via GPUAllocation::get_dptr
      /// @param peer_enabled True if the allocation needs to be accessible via all the
      /// GPU's peers
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *allocate_mmap(GPU *gpu, const CUmemAllocationProp &prop,
                                          size_t size, CUdeviceptr vaddr = 0,
                                          bool peer_enabled = true);
      /// @brief Allocate CPU-located memory for the given gpu with the given size and
      /// features
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param size Size of the requested allocation
      /// @param peer_enabled True if the allocation needs to be accessible via all the
      /// GPU's peers
      /// @param shareable True if the allocation needs to be shareable
      /// @param same_va True if the allocation must have the same GPU and CPU virtual
      /// addresses (e.g. get_dptr() == get_hptr()).
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *allocate_host(GPU *gpu, size_t size, bool peer_enabled = true,
                                          bool shareable = true, bool same_va = true);
      /// @brief Allocate migratable memory that can be used with CUDA's managed memory
      /// APIs (cuMemPrefetchAsync, etc).
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param size Size of the requested allocation
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *allocate_managed(GPU *gpu, size_t size);
      /// @brief Create an allocation that registers the given CPU address range with
      /// CUDA, making it accessible from the device.
      /// @note This object instance only manages the lifetime of the registration to
      /// CUDA.  The given address range must be managed externally.
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param ptr Base address to register.
      /// @param size Size of the requested allocation
      /// @param peer_enabled True if this memory needs to be accessible by this GPU's
      /// peers
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *register_allocation(GPU *gpu, void *ptr, size_t size,
                                                bool peer_enabled = true);
      /// @brief Retrieves the GPUAllocation given the CUipcMemHandle
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param mem_hdl CUipcMemHandle e.g. retrieved from GPUAllocation::get_ipc_handle
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *open_ipc(GPU *gpu, const CUipcMemHandle &mem_hdl);
      /// @brief Retrieves the GPUAllocation given the OsHandle
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param hdl The OsHandle e.g. retrieved from GPUAllocation::get_os_handle
      /// @param size Size of the requested allocation
      /// @param peer_enabled True if this memory needs to be accessible by this GPU's
      /// peers
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *open_handle(GPU *gpu, OsHandle hdl, size_t size,
                                        bool peer_enabled = true);
#if CUDA_VERSION >= 12030
      /// @brief Retrieves the GPUAllocaiton given the fabric handle
      /// @param gpu GPU this allocation is destined for and for which it's lifetime is
      /// assured
      /// @param hdl The OsHandle e.g. retrieved from GPUAllocation::get_os_handle
      /// @param size Size of the requested allocation
      /// @param peer_enabled True if this memory needs to be accessible by this GPU's
      /// peers
      /// @param is_local True if the memory decribed by \p hdl is local to the current
      /// physical system (determined by some other mechanism, like hostname, etc)
      /// @return The GPUAllocation, or nullptr if unsuccessful
      static GPUAllocation *open_fabric(GPU *gpu, const CUmemFabricHandle &hdl,
                                        size_t size, bool peer_enabled = true,
                                        bool is_local = false);
#endif

    private:
      CUresult map_allocation(GPU *gpu, CUmemGenericAllocationHandle handle, size_t size,
                              CUdeviceptr va = 0, size_t offset = 0,
                              bool peer_enabled = false, bool map_host = false);

      /// @brief Helper function to return the aligned size for the allocation given the
      /// prop.
      /// @param prop Properties of the memory for which to retrieve alignment for
      /// @param size Requested size of the allocation
      /// @return Aligned size of the request
      static size_t align_size(const CUmemAllocationProp &prop, size_t size);
      // -- Deleters --
      typedef void (*DeleterCallback)(GPUAllocation &alloc);

      // These are helper functions to manage what freeing strategy needs to be used to
      // properly free the allocation
      static void cuda_malloc_free(GPUAllocation &alloc);
      static void cuda_malloc_host_free(GPUAllocation &alloc);
      static void cuda_register_free(GPUAllocation &alloc);
      static void cuda_ipc_free(GPUAllocation &alloc);
      static void cuda_memmap_free(GPUAllocation &alloc);

      // -- Members --
      /// Owning GPU.
      GPU *gpu = nullptr;
      /// Device-accessible address relative to the owning GPU
      CUdeviceptr dev_ptr = 0;
      /// CPU-accessible address
      void *host_ptr = nullptr;
      /// Size of the allocation
      size_t size = 0;
      /// The chosen deleter strategy for the underlying allocation mechanism
      DeleterCallback deleter = nullptr;
      /// The generic allocation handle
      CUmemGenericAllocationHandle mmap_handle = 0;
      // True if VA needs to be released for cuMemMap'ed memory
      // or if the registered memory actually needs to be unregistered
      bool owns_va = true;
      /// True if GPUAllocation::ipc_handle is a valid handle
      bool has_ipc_handle = false;
      /// The ipc_handle that can be used with cuIpc* APIs.
      CUipcMemHandle ipc_handle;
    };

    // Define these APIs locally here if we know the definition isn't in cuda.h.  This
    // allows us to use this driver function even if it is unavailable to our current
    // toolkit

#if CUDA_VERSION < 12050
    CUresult cuCtxRecordEvent(CUcontext hctx, CUevent event);
#endif

#if CUDA_VERSION >= 13000
// Unfortunately, 13.0 violates it's own source compatibility rules versus
// cuGetProcAddress, so fix that ourselves here.
#if !defined(cuCtxGetDevice)
#define cuCtxGetDevice cuCtxGetDevice_v2
#endif
#if !defined(cuCtxSynchronize)
#define cuCtxSynchronize cuCtxSynchronize_v2
#endif
#if !defined(cuStreamGetCtx)
#define cuStreamGetCtx cuStreamGetCtx_v2
#endif
#endif

    // cuda driver and/or runtime entry points
#define CUDA_DRIVER_HAS_FNPTR(name) ((name##_fnptr) != nullptr)
#define CUDA_DRIVER_FNPTR(name) (assert(name##_fnptr != nullptr), name##_fnptr)

// Only APIs that are available in the minimum base driver version that Realm supports
// should be listed here

// Note: it is imperative for APIs introduced in minor versions after
// the minimum version defined above to explicitly denote the version they were
// introduced, otherwise it is possible to retrieve the wrong API and crash when called.

// The mininum base driver version Realm supports
#define CUDA_VERSION_MIN 11080
// Source compatible version of cuda.h (the minimum version where the decltype(&fn)
// matches the function returned from cuGetProcAddress(fn, CUDA_VERSION_COMPAT) )
#define CUDA_VERSION_COMPAT ((CUDA_VERSION / 1000) * 1000)

#define CUDA_DRIVER_APIS(__op__)                                                         \
  __op__(cuModuleGetFunction, CUDA_VERSION_MIN);                                         \
  __op__(cuCtxGetDevice, CUDA_VERSION_MIN);                                              \
  __op__(cuCtxEnablePeerAccess, CUDA_VERSION_MIN);                                       \
  __op__(cuCtxGetFlags, CUDA_VERSION_MIN);                                               \
  __op__(cuCtxGetStreamPriorityRange, CUDA_VERSION_MIN);                                 \
  __op__(cuCtxPopCurrent, CUDA_VERSION_MIN);                                             \
  __op__(cuCtxPushCurrent, CUDA_VERSION_MIN);                                            \
  __op__(cuCtxSynchronize, CUDA_VERSION_MIN);                                            \
  __op__(cuDeviceCanAccessPeer, CUDA_VERSION_MIN);                                       \
  __op__(cuDeviceGet, CUDA_VERSION_MIN);                                                 \
  __op__(cuDeviceGetUuid, CUDA_VERSION_MIN);                                             \
  __op__(cuDeviceGetAttribute, CUDA_VERSION_MIN);                                        \
  __op__(cuDeviceGetCount, CUDA_VERSION_MIN);                                            \
  __op__(cuDeviceGetName, CUDA_VERSION_MIN);                                             \
  __op__(cuDevicePrimaryCtxRelease, CUDA_VERSION_MIN);                                   \
  __op__(cuDevicePrimaryCtxRetain, CUDA_VERSION_MIN);                                    \
  __op__(cuDevicePrimaryCtxSetFlags, CUDA_VERSION_MIN);                                  \
  __op__(cuDeviceTotalMem, CUDA_VERSION_MIN);                                            \
  __op__(cuEventCreate, CUDA_VERSION_MIN);                                               \
  __op__(cuEventDestroy, CUDA_VERSION_MIN);                                              \
  __op__(cuEventQuery, CUDA_VERSION_MIN);                                                \
  __op__(cuEventRecord, CUDA_VERSION_MIN);                                               \
  __op__(cuGetErrorName, CUDA_VERSION_MIN);                                              \
  __op__(cuGetErrorString, CUDA_VERSION_MIN);                                            \
  __op__(cuInit, CUDA_VERSION_MIN);                                                      \
  __op__(cuIpcCloseMemHandle, CUDA_VERSION_MIN);                                         \
  __op__(cuIpcGetMemHandle, CUDA_VERSION_MIN);                                           \
  __op__(cuIpcOpenMemHandle, CUDA_VERSION_MIN);                                          \
  __op__(cuLaunchKernel, CUDA_VERSION_MIN);                                              \
  __op__(cuMemAllocManaged, CUDA_VERSION_MIN);                                           \
  __op__(cuMemAlloc, CUDA_VERSION_MIN);                                                  \
  __op__(cuMemcpy2DAsync, CUDA_VERSION_MIN);                                             \
  __op__(cuMemcpy3DAsync, CUDA_VERSION_MIN);                                             \
  __op__(cuMemcpyAsync, CUDA_VERSION_MIN);                                               \
  __op__(cuMemcpyDtoDAsync, CUDA_VERSION_MIN);                                           \
  __op__(cuMemcpyDtoH, CUDA_VERSION_MIN);                                                \
  __op__(cuMemcpyDtoHAsync, CUDA_VERSION_MIN);                                           \
  __op__(cuMemcpyHtoD, CUDA_VERSION_MIN);                                                \
  __op__(cuMemcpyHtoDAsync, CUDA_VERSION_MIN);                                           \
  __op__(cuMemFreeHost, CUDA_VERSION_MIN);                                               \
  __op__(cuMemFree, CUDA_VERSION_MIN);                                                   \
  __op__(cuMemGetInfo, CUDA_VERSION_MIN);                                                \
  __op__(cuMemHostAlloc, CUDA_VERSION_MIN);                                              \
  __op__(cuMemHostGetDevicePointer, CUDA_VERSION_MIN);                                   \
  __op__(cuMemHostRegister, CUDA_VERSION_MIN);                                           \
  __op__(cuMemHostUnregister, CUDA_VERSION_MIN);                                         \
  __op__(cuMemsetD16Async, CUDA_VERSION_MIN);                                            \
  __op__(cuMemsetD2D16Async, CUDA_VERSION_MIN);                                          \
  __op__(cuMemsetD2D32Async, CUDA_VERSION_MIN);                                          \
  __op__(cuMemsetD2D8Async, CUDA_VERSION_MIN);                                           \
  __op__(cuMemsetD32Async, CUDA_VERSION_MIN);                                            \
  __op__(cuMemsetD8Async, CUDA_VERSION_MIN);                                             \
  __op__(cuModuleLoadDataEx, CUDA_VERSION_MIN);                                          \
  __op__(cuStreamAddCallback, CUDA_VERSION_MIN);                                         \
  __op__(cuStreamCreate, CUDA_VERSION_MIN);                                              \
  __op__(cuStreamCreateWithPriority, CUDA_VERSION_MIN);                                  \
  __op__(cuStreamDestroy, CUDA_VERSION_MIN);                                             \
  __op__(cuStreamSynchronize, CUDA_VERSION_MIN);                                         \
  __op__(cuOccupancyMaxPotentialBlockSize, CUDA_VERSION_MIN);                            \
  __op__(cuOccupancyMaxPotentialBlockSizeWithFlags, CUDA_VERSION_MIN);                   \
  __op__(cuEventSynchronize, CUDA_VERSION_MIN);                                          \
  __op__(cuEventElapsedTime, CUDA_VERSION_MIN);                                          \
  __op__(cuOccupancyMaxActiveBlocksPerMultiprocessor, CUDA_VERSION_MIN);                 \
  __op__(cuMemAddressReserve, CUDA_VERSION_MIN);                                         \
  __op__(cuMemAddressFree, CUDA_VERSION_MIN);                                            \
  __op__(cuMemCreate, CUDA_VERSION_MIN);                                                 \
  __op__(cuMemRelease, CUDA_VERSION_MIN);                                                \
  __op__(cuMemMap, CUDA_VERSION_MIN);                                                    \
  __op__(cuMemUnmap, CUDA_VERSION_MIN);                                                  \
  __op__(cuMemSetAccess, CUDA_VERSION_MIN);                                              \
  __op__(cuMemGetAllocationGranularity, CUDA_VERSION_MIN);                               \
  __op__(cuMemGetAllocationPropertiesFromHandle, CUDA_VERSION_MIN);                      \
  __op__(cuMemExportToShareableHandle, CUDA_VERSION_MIN);                                \
  __op__(cuMemImportFromShareableHandle, CUDA_VERSION_MIN);                              \
  __op__(cuStreamWaitEvent, CUDA_VERSION_MIN);                                           \
  __op__(cuStreamQuery, CUDA_VERSION_MIN);                                               \
  __op__(cuMemGetAddressRange, CUDA_VERSION_MIN);                                        \
  __op__(cuPointerGetAttributes, CUDA_VERSION_MIN);                                      \
  __op__(cuDriverGetVersion, CUDA_VERSION_MIN);                                          \
  __op__(cuMemAdvise, CUDA_VERSION_MIN);                                                 \
  __op__(cuMemPrefetchAsync, CUDA_VERSION_MIN);                                          \
  __op__(cuCtxSetSharedMemConfig, CUDA_VERSION_MIN);                                     \
  __op__(cuCtxSetCacheConfig, CUDA_VERSION_MIN);                                         \
  __op__(cuCtxSetLimit, CUDA_VERSION_MIN);                                               \
  __op__(cuCtxGetLimit, CUDA_VERSION_MIN);                                               \
  __op__(cuFuncSetAttribute, CUDA_VERSION_MIN);                                          \
  __op__(cuFuncSetCacheConfig, CUDA_VERSION_MIN);                                        \
  __op__(cuFuncSetSharedMemConfig, CUDA_VERSION_MIN);                                    \
  __op__(cuFuncGetAttribute, CUDA_VERSION_MIN);                                          \
  __op__(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, CUDA_VERSION_MIN);        \
  __op__(cuArray3DCreate, CUDA_VERSION_MIN);                                             \
  __op__(cuArrayDestroy, CUDA_VERSION_MIN);                                              \
  __op__(cuSurfObjectCreate, CUDA_VERSION_MIN);                                          \
  __op__(cuSurfObjectDestroy, CUDA_VERSION_MIN);                                         \
  __op__(cuLaunchCooperativeKernel, CUDA_VERSION_MIN);                                   \
  __op__(cuModuleGetGlobal, CUDA_VERSION_MIN);                                           \
  __op__(cuLaunchHostFunc, CUDA_VERSION_MIN);                                            \
  __op__(cuCtxRecordEvent, 12050);                                                       \
  __op__(cuArrayGetMemoryRequirements, CUDA_VERSION_MIN);

// Make sure to only use decltype, to ensure it matches the cuda.h definition
#define DECL_FNPTR_EXTERN(name, ver) extern decltype(&name) name##_fnptr;
    CUDA_DRIVER_APIS(DECL_FNPTR_EXTERN);
#undef DECL_FNPTR_EXTERN

#define NVML_FNPTR(name) (name##_fnptr)

#if NVML_API_VERSION >= 11
#define NVML_11_APIS(__op__) __op__(nvmlDeviceGetMemoryAffinity);
#else
#define NVML_11_APIS(__op__)
#endif

#if NVML_API_VERSION >= 12
#define NVML_12_APIS(__op__) __op__(nvmlDeviceGetGpuFabricInfo)
#else
#define NVML_12_APIS(__op__)
#endif

#define NVML_APIS(__op__)                                                                \
  __op__(nvmlInit);                                                                      \
  __op__(nvmlDeviceGetHandleByUUID);                                                     \
  __op__(nvmlDeviceGetMaxPcieLinkWidth);                                                 \
  __op__(nvmlDeviceGetMaxPcieLinkGeneration);                                            \
  __op__(nvmlDeviceGetNvLinkState);                                                      \
  __op__(nvmlDeviceGetNvLinkVersion);                                                    \
  __op__(nvmlDeviceGetNvLinkRemotePciInfo);                                              \
  __op__(nvmlDeviceGetNvLinkRemoteDeviceType);                                           \
  __op__(nvmlDeviceGetDeviceHandleFromMigDeviceHandle);                                  \
  __op__(nvmlDeviceGetFieldValues);                                                      \
  NVML_11_APIS(__op__);                                                                  \
  NVML_12_APIS(__op__);

#define DECL_FNPTR_EXTERN(name) extern decltype(&name) name##_fnptr;
    NVML_APIS(DECL_FNPTR_EXTERN)
#undef DECL_FNPTR_EXTERN

#define CUPTI_APIS(__op__)                                                               \
  __op__(cuptiActivityRegisterCallbacks);                                                \
  __op__(cuptiActivityEnable);                                                           \
  __op__(cuptiActivityDisable);                                                          \
  __op__(cuptiActivityEnableContext);                                                    \
  __op__(cuptiActivityDisableContext);                                                   \
  __op__(cuptiActivityFlushAll);                                                         \
  __op__(cuptiActivityGetNextRecord);                                                    \
  __op__(cuptiActivityRegisterTimestampCallback);                                        \
  __op__(cuptiActivityPushExternalCorrelationId);                                        \
  __op__(cuptiActivityPopExternalCorrelationId);                                         \
  __op__(cuptiSubscribe);                                                                \
  __op__(cuptiEnableCallback);                                                           \
  __op__(cuptiUnsubscribe);

#define DECL_FNPTR_EXTERN(name) extern decltype(&name) name##_fnptr;
    CUPTI_APIS(DECL_FNPTR_EXTERN)
#undef DECL_FNPTR_EXTERN

#define CUPTI_HAS_FNPTR(name) (name##_fnptr != nullptr)
#define CUPTI_FNPTR(name) (assert(name##_fnptr != nullptr), name##_fnptr)

  }; // namespace Cuda

}; // namespace Realm

#endif
