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

#include "legion/tracing/automatic.h"
#include "legion/contexts/replicate.h"
#include "legion/operations/frame.h"

namespace Legion {
  namespace Internal {

    /////////////////////////////////////////////////////////////
    // Auto Tracing
    /////////////////////////////////////////////////////////////

    //--------------------------------------------------------------------------
    template<typename T>
    bool AutoTracing<T>::add_to_dependence_queue(
        Operation* op, const std::vector<StaticDependence>* dependences,
        bool unordered, bool outermost)
    //--------------------------------------------------------------------------
    {
      // If we're unordered or inside an explicit trace then pass through
      // Note that we might set outermost to false if we're being flushed
      // from the trace cache so set it back to true for the context
      if (unordered || (this->current_trace != nullptr) || !outermost ||
          this->task_executed)
      {
        const bool result = T::add_to_dependence_queue(
            op, dependences, unordered, true /*outermost*/);
        if (!unordered && outermost && !this->recognizing)
          this->blocking_watermark = this->next_blocking_index;
        return result;
      }
      // The trace cache replays traces from inside the recognizer, and
      // their trace operations come back through here: pass them through
      // without touching our bookkeeping.
      const bool nested = this->recognizing;
      // The futures of this operation were made since the last one came
      const uint64_t first_blocking_index = this->blocking_watermark;
      bool recorded;
      {
        Recognizing scope(*this);
        recorded = op->record_trace_hash(this->recognizer, this->opidx);
      }
      if (recorded)
      {
        legion_assert(!nested);
        this->buffered.emplace_back(
            Buffered{op, this->opidx++, first_blocking_index});
        // The cache may have issued it at once, or with others in a flush
        // or the replay of a trace.
        this->retire_issued();
        this->blocking_watermark = this->next_blocking_index;
        if (this->issue_next_frame)
        {
          // This is the frame that complete_frame will wait for
          this->issue_next_frame = false;
          if (is_buffered(op))
            this->interrupt();
        }
        return true;
      }
      // Increment the current trace blocking index so we know
      // when we need to flush operations under blocking calls
      this->current_trace_blocking_index = this->next_blocking_index;
      if (nested)
        return T::add_to_dependence_queue(op, dependences);
      // An untraceable operation: the recognizer issued every buffered
      // operation before it. Or the trace operation of an explicit trace,
      // after begin_trace flushed the cache.
      this->retire_issued();
      legion_assert(this->buffered.empty());
      this->boundary_opidx = this->opidx;
      const bool result = T::add_to_dependence_queue(op, dependences);
      this->blocking_watermark = this->next_blocking_index;
      return result;
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::record_blocking_call(const BlockingCall& call)
    //--------------------------------------------------------------------------
    {
      // Verify replicated calls before interrupting the recognizer: a flush
      // can start collectives whose IDs must agree across all the shards.
      // Also record any blocking call on the current trace before flushing.
      T::record_blocking_call(call);
      if (!call.has_producer())
      {
        // Inline work, yields and waits on application events depend on
        // something the recognizer cannot see, so issue everything buffered
        // to keep them in program order with all earlier operations. A
        // second such wait with nothing issued since the last one finds
        // the boundary unchanged and does nothing.
        if (!this->recognizing && (this->current_trace == nullptr) &&
            (this->opidx != this->boundary_opidx))
          this->interrupt();
        return;
      }
      const uint64_t blocking_index = call.coordinate.context_index;
      // Check to see if the blocking operation happens for any operation
      // that occurs inside of the range of operations that we are buffering.
      // The first test is on the operations made since the last untraceable
      // point or replay. But a replay issues the operations at the front of
      // the cache and moves current_trace_blocking_index past the ones it
      // leaves buffered, so also test against the oldest operation still
      // buffered. Calls that wait only for a future map's producer to be
      // analyzed (get_future and argument maps of replicated future maps)
      // need just the second test: whether that producer is still
      // buffered, which every shard of a replicated context decides the
      // same way. Metadata and unknown-size waits instead use the ordinary
      // blocking-call path on every shard.
      const bool buffered_producer =
          !this->buffered.empty() &&
          (this->buffered.front().first_blocking_index <= blocking_index);
      if ((blocking_index != InnerContext::NO_BLOCKING_INDEX) &&
          (this->current_trace == nullptr) &&
          (buffered_producer ||
           (!call.only_if_buffered() &&
            (this->current_trace_blocking_index <= blocking_index))))
      {
        // Handling waits from the application is very similar
        // to the case in add_to_dependence_queue when we encounter an
        // operation that is not traceable. We interrupt traces in
        // the identifier, and flush the watcher and replayer. We identify
        // whether a wait is coming from the application by seeing if the
        // future being waited on has a valid coordinate.
        this->interrupt();
      }
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::end_task_internal(
        const void* res, size_t res_size, bool owned,
        PhysicalInstance deferred_result_instance,
        FutureFunctor* callback_functor,
        const Realm::ExternalInstanceResource* resource,
        void (*freefunc)(const Realm::ExternalInstanceResource&),
        const void* metadataptr, size_t metadatasize, ApEvent effects)
    //--------------------------------------------------------------------------
    {
      // Flush any buffered operations. The base context can still add
      // operations (deletions, the completion of a previous trace), so keep
      // opidx counting only recorded operations, as the trace cache does.
      {
        Recognizing scope(*this);
        this->recognizer.record_operation_untraceable(nullptr, this->opidx);
      }
      this->retire_issued();
      legion_assert(this->buffered.empty());
      T::end_task_internal(
          res, res_size, owned, deferred_result_instance, callback_functor,
          resource, freefunc, metadataptr, metadatasize, effects);
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::begin_trace_internal(
        TraceID tid, bool logical_only, bool static_trace,
        const std::set<RegionTreeID>* managed, bool deprecated,
        Provenance* provenance)
    //--------------------------------------------------------------------------
    {
      // The operations of an explicit trace pass the recognizer by (see
      // add_to_dependence_queue), so the operations we still buffer must be
      // issued first, before begin_trace decides how this trace follows the
      // previous one: an explicit trace from the application is then an
      // untraceable point. Also when nothing is buffered, if the recognizer
      // has seen operations since its last untraceable point: otherwise it
      // learns sequences across explicit traces, which never replay. The
      // trace cache's replays come through here from inside the recognizer
      // and must not.
      if (!this->recognizing && (this->current_trace == nullptr) &&
          (this->opidx != this->boundary_opidx))
        this->interrupt();
      T::begin_trace_internal(
          tid, logical_only, static_trace, managed, deprecated, provenance);
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::complete_frame_internal(Provenance* provenance)
    //--------------------------------------------------------------------------
    {
      // Frames are buffered and replayed in traces like other operations
      // (which needs frames to be memoizable). Once this frame makes
      // max_outstanding_frames of them, the base waits for the oldest
      // outstanding frame to commit (bypassing record_blocking_call): a
      // frame still buffered would never commit. With control replication
      // every shard decides the same, though frame_ops shrinks as frames
      // commit, at different times on each shard: if the oldest frame is
      // buffered on one shard with max_frames - 1 frames outstanding, the
      // cache buffers that frame and every newer one on every shard (its
      // decisions are the same on all shards), so they are all outstanding
      // there too, and since no shard enters here with max_frames frames
      // outstanding, every shard has exactly these outstanding.
      const unsigned max_frames =
          this->context_configuration.max_outstanding_frames;
      if ((max_frames > 0) && !this->recognizing &&
          (this->current_trace == nullptr))
      {
        if (max_frames == 1)
          // The frame waited for is this one
          this->issue_next_frame = true;
        else if (!this->buffered.empty())
        {
          const Operation* oldest = nullptr;
          {
            AutoLock child_lock(this->child_op_lock);
            if ((this->frame_ops.size() + 1) == max_frames)
              oldest = this->frame_ops.front();
          }
          if ((oldest != nullptr) && is_buffered(oldest))
            this->interrupt();
        }
      }
      T::complete_frame_internal(provenance);
      this->issue_next_frame = false;
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::progress_unordered_operations(bool end_task)
    //--------------------------------------------------------------------------
    {
      // The unordered operations go after everything buffered, so issue the
      // buffer first at an untraceable point; every shard makes this call
      // (end_task has already flushed)
      if (!end_task && !this->recognizing && (this->current_trace == nullptr))
        this->interrupt();
      T::progress_unordered_operations(end_task);
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::interrupt(void)
    //--------------------------------------------------------------------------
    {
      {
        Recognizing scope(*this);
        this->recognizer.record_operation_untraceable(nullptr, this->opidx);
      }
      this->retire_issued();
      legion_assert(this->buffered.empty());
      this->current_trace_blocking_index = this->next_blocking_index;
      this->boundary_opidx = this->opidx;
    }

    //--------------------------------------------------------------------------
    template<typename T>
    void AutoTracing<T>::retire_issued(void)
    //--------------------------------------------------------------------------
    {
      const uint64_t start = this->recognizer.get_buffered_start();
      bool issued = false;
      while (!this->buffered.empty() && (this->buffered.front().opidx < start))
      {
        this->buffered.pop_front();
        issued = true;
      }
      // The cache buffers exactly the recorded operations from start on
      legion_assert(this->buffered.size() == (this->opidx - start));
      // Unordered operations wait while operations that preceded them in
      // program order are buffered (see InnerContext::add_to_dependence_queue);
      // once the cache has issued everything they can go in
      if (issued && this->buffered.empty())
      {
        AutoLock d_lock(this->dependence_lock);
        this->insert_unordered_ops(d_lock);
      }
    }

    //--------------------------------------------------------------------------
    template<typename T>
    bool AutoTracing<T>::is_buffered(const Operation* op) const
    //--------------------------------------------------------------------------
    {
      for (const Buffered& entry : this->buffered)
        if (entry.op == op)
          return true;
      return false;
    }

    template class AutoTracing<InnerContext>;
    template class AutoTracing<ReplicateContext>;

  }  // namespace Internal
}  // namespace Legion
