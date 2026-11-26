/* Copyright 2026 Stanford University, NVIDIA Corporation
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

#ifndef __LEGION_AUTOMATIC_TRACING_H__
#define __LEGION_AUTOMATIC_TRACING_H__

#include "legion/tracing/recognizer.h"

namespace Legion {
  namespace Internal {

    /**
     * \class AutoTracing
     * The auto-tracing class provides an overload of the
     * add_to_dependence_queue method that will hook in the auto tracing
     * infrastructure and use the trace recognizer to see if we can find
     * traces that we will try to replay.
     */
    template<typename T>
    class AutoTracing : public T {
    public:
      template<typename... Args>
      AutoTracing(const Mapper::ContextConfigOutput& config, Args&&... args)
        : T(config, std::forward<Args>(args)...), recognizer(this, config),
          opidx(0), boundary_opidx(0), blocking_watermark(0),
          recognizing(false), issue_next_frame(false)
      { }
    public:
      virtual bool add_to_dependence_queue(
          Operation* op,
          const std::vector<StaticDependence>* dependences = nullptr,
          bool unordered = false, bool outermost = true) override;
    protected:
      // If the application performs a blocking operation, we need to know
      // about that, so override TaskContext::record_blocking_call().
      virtual void record_blocking_call(const BlockingCall& call) override;
      virtual void end_task_internal(
          const void* res, size_t res_size, bool owned, PhysicalInstance inst,
          FutureFunctor* callback_functor,
          const Realm::ExternalInstanceResource* resource,
          void (*freefunc)(const Realm::ExternalInstanceResource&),
          const void* metadataptr, size_t metadatasize,
          ApEvent effects) override;
      // An explicit trace from the application must not overtake the
      // operations we are buffering. These hooks run after the base
      // context has verified the API call across replicated shards.
      virtual void begin_trace_internal(
          TraceID tid, bool logical_only, bool static_trace,
          const std::set<RegionTreeID>* managed, bool deprecated,
          Provenance* provenance) override;
      // With max_outstanding_frames, TaskContext::complete_frame() waits
      // for the oldest frame, which must not be buffered.
      virtual void complete_frame_internal(Provenance* provenance) override;
    public:
      // Unordered operations the application asks for go after everything
      // we are buffering, so override
      // TaskContext::progress_unordered_operations().
      virtual void progress_unordered_operations(bool end_task) override;
    private:
      // Marks the calls into the recognizer: from inside them the trace
      // cache issues operations and replays traces (through begin_trace),
      // and unordered operations must not be inserted among them.
      class Recognizing {
      public:
        explicit Recognizing(AutoTracing& ctx)
          : owner(ctx), previous_recognizing(ctx.recognizing),
            previous_hold(ctx.hold_unordered_ops)
        {
          owner.recognizing = true;
          owner.hold_unordered_ops = true;
        }
        ~Recognizing(void)
        {
          owner.recognizing = previous_recognizing;
          owner.hold_unordered_ops = previous_hold;
        }
      private:
        AutoTracing& owner;
        const bool previous_recognizing;
        const bool previous_hold;
      };
      // Insert an untraceable point in the recognizer, which issues every
      // buffered operation (as an untraceable operation would).
      void interrupt(void);
      // Forget the recorded operations the trace cache has issued.
      void retire_issued(void);
      bool is_buffered(const Operation* op) const;
    private:
      TraceRecognizer recognizer;
      uint64_t opidx;
      // opidx at the last untraceable point the recognizer saw
      uint64_t boundary_opidx;
      // A recorded operation that the trace cache may still be buffering:
      // its opidx, and a lower bound on the blocking indices of its futures
      // (unordered operations, which bypass the cache, do not move the
      // bound: a wait on one of their futures can flush needlessly).
      struct Buffered {
        Operation* op;
        uint64_t opidx;
        uint64_t first_blocking_index;
      };
      // The recorded operations not yet issued, in program order. A
      // blocking call must flush the cache when it waits on one of them: on
      // a blocking index at or past the oldest one's bound.
      std::deque<Buffered> buffered;
      // next_blocking_index when the application's last operation reached
      // add_to_dependence_queue: the futures of its next one come after it.
      uint64_t blocking_watermark;
      bool recognizing;
      // complete_frame is about to wait for the frame it records.
      bool issue_next_frame;
    };

  }  // namespace Internal
}  // namespace Legion

#endif  // __LEGION_AUTOMATIC_TRACING_H__
