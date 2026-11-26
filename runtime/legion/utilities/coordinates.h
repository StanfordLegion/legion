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

#ifndef __LEGION_COORDINATES_H__
#define __LEGION_COORDINATES_H__

#include "legion/utilities/serdez.h"

namespace Legion {
  namespace Internal {

    /**
     * \struct ContextCoordinate
     * A struct that can uniquely identify an operation inside
     * the context of a parent task by the context_index which
     * is the number of the operation in the context, and the
     * index_point specifying which point in the case of an
     * index space operation
     */
    struct ContextCoordinate {
      inline ContextCoordinate(void) : context_index(SIZE_MAX) { }
      // Prevent trivally copying for serialize/deserialize
      inline ContextCoordinate(const ContextCoordinate& rhs)
        : context_index(rhs.context_index), index_point(rhs.index_point)
      { }
      inline ContextCoordinate(ContextCoordinate&& rhs) noexcept
        : context_index(rhs.context_index), index_point(rhs.index_point)
      { }
      inline ContextCoordinate(uint64_t index) : context_index(index) { }
      inline ContextCoordinate(uint64_t index, const DomainPoint& p)
        : context_index(index), index_point(p)
      { }
      inline ContextCoordinate& operator=(const ContextCoordinate& rhs)
      {
        context_index = rhs.context_index;
        index_point = rhs.index_point;
        return *this;
      }
      inline ContextCoordinate& operator=(ContextCoordinate&& rhs) noexcept
      {
        context_index = rhs.context_index;
        index_point = rhs.index_point;
        return *this;
      }
      inline bool operator==(const ContextCoordinate& rhs) const
      {
        return (
            (context_index == rhs.context_index) &&
            (index_point == rhs.index_point));
      }
      inline bool operator!=(const ContextCoordinate& rhs) const
      {
        return !((*this) == rhs);
      }
      inline bool operator<(const ContextCoordinate& rhs) const
      {
        if (context_index < rhs.context_index)
          return true;
        if (context_index > rhs.context_index)
          return false;
        return index_point < rhs.index_point;
      }
      inline void serialize(Serializer& rez) const
      {
        rez.serialize(context_index);
        rez.serialize(index_point);
      }
      inline void deserialize(Deserializer& derez)
      {
        derez.deserialize(context_index);
        derez.deserialize(index_point);
      }
      uint64_t context_index;
      DomainPoint index_point;
    };

    // A call from the application that may block its thread until an
    // earlier operation of this context has made progress. The call is
    // reported before anything tests whether it would block, so that the
    // reports depend on program order alone and every shard of a
    // replicated task makes the same ones.
    struct BlockingCall {
    public:
      enum Kind {
        FUTURE_RESULT,          // the value of a future
        FUTURE_SIZE,            // the size of a future's value
        FUTURE_METADATA,        // the metadata of a future
        FUTURE_EMPTINESS,       // whether a future is empty
        FUTURE_MAP_RESULTS,     // all the values of a future map
        FUTURE_MAP_POINT,       // one future of a replicated future map
        FUTURE_MAP_ALL_POINTS,  // all the futures of a replicated map
        REGION_VALID,           // an inline mapping to be valid
        INLINE_CHILD,           // a child run inline waits on its inputs
        YIELD,                  // the task gives up its processor to poll
        PHASE_BARRIER,          // a phase barrier's previous generation
        LOCK_ACQUIRE,           // a lock to be granted
        HANDSHAKE,              // the external side of a handshake
        LAST_KIND,              // must be last
      };
      static constexpr const char* const KIND_NAMES[] = {
          "FUTURE_RESULT",
          "FUTURE_SIZE",
          "FUTURE_METADATA",
          "FUTURE_EMPTINESS",
          "FUTURE_MAP_RESULTS",
          "FUTURE_MAP_POINT",
          "FUTURE_MAP_ALL_POINTS",
          "REGION_VALID",
          "INLINE_CHILD",
          "YIELD",
          "PHASE_BARRIER",
          "LOCK_ACQUIRE",
          "HANDSHAKE",
      };
      static_assert(
          (sizeof(KIND_NAMES) / sizeof(KIND_NAMES[0])) == LAST_KIND,
          "every blocking call kind has a name");
    public:
      BlockingCall(Kind k, const ContextCoordinate& producer)
        : kind(k), coordinate(producer)
      { }
      BlockingCall(
          Kind k, const ContextCoordinate& producer, const DomainPoint& p)
        : kind(k), coordinate(producer), point(p)
      { }
    public:
      // Whether a physical trace recording this call can never replay: it
      // waits for a result the replay delivers only once every operation
      // of the trace is issued. Size queries are answered as the producer
      // maps, and the future-map calls wait only for its sharding analysis.
      inline bool invalidates_trace(void) const
      {
        return (kind != FUTURE_SIZE) && (kind != FUTURE_MAP_POINT) &&
               (kind != FUTURE_MAP_ALL_POINTS);
      }
      // Whether automatic tracing need only issue a producer it still
      // buffers, the call waiting for its sharding analysis alone
      inline bool only_if_buffered(void) const
      {
        return (kind == FUTURE_MAP_POINT) || (kind == FUTURE_MAP_ALL_POINTS);
      }
      // Whether the call waits for the producer to commit, when its
      // region-tree changes are back in the parent: in a replicated task
      // every shard's copy of the producer must commit before any shard
      // may use the result, so these waits are collective
      inline bool waits_for_commit(void) const
      {
        return (kind == FUTURE_RESULT) || (kind == FUTURE_MAP_RESULTS);
      }
      // Whether the call names the operation it waits for: inlined work,
      // yields and waits on application events (barriers, locks and
      // handshakes) instead wait on something unknown, so they count as a
      // wait on everything issued before them
      inline bool has_producer(void) const
      {
        return (kind != INLINE_CHILD) && (kind != YIELD) &&
               (kind != PHASE_BARRIER) && (kind != LOCK_ACQUIRE) &&
               (kind != HANDSHAKE);
      }
      inline const char* get_kind_name(void) const { return KIND_NAMES[kind]; }
    public:
      const Kind kind;
      // The producer waited for; its context_index is NO_BLOCKING_INDEX
      // for a future the application made itself
      const ContextCoordinate coordinate;
      // The point asked for of a future map
      const DomainPoint point;
    };

    //--------------------------------------------------------------------------
    inline std::ostream& operator<<(
        std::ostream& os, const ContextCoordinate& coordinate)
    //--------------------------------------------------------------------------
    {
      os << '<' << coordinate.context_index << ',' << coordinate.index_point
         << '>';
      return os;
    }

    /**
     * \class TaskTreeCoordinates
     * This represents a stack of context coordinates at every level of the
     * task tree from the root down to the current task or operation
     */
    class TaskTreeCoordinates {
    public:
      bool operator==(const TaskTreeCoordinates& rhs) const;
      bool operator!=(const TaskTreeCoordinates& rhs) const;
      bool same_index_space(const TaskTreeCoordinates& rhs) const;
    public:
      inline void clear(void) { coordinates.clear(); }
      inline bool empty(void) const { return coordinates.empty(); }
      inline size_t size(void) const { return coordinates.size(); }
      inline ContextCoordinate& back(void) { return coordinates.back(); }
      inline const ContextCoordinate& back(void) const
      {
        return coordinates.back();
      }
      inline ContextCoordinate& operator[](unsigned idx)
      {
        return coordinates[idx];
      }
      inline const ContextCoordinate& operator[](unsigned idx) const
      {
        return coordinates[idx];
      }
      inline void emplace_back(ContextCoordinate&& coordinate)
      {
        coordinates.emplace_back(coordinate);
      }
      inline void reserve(size_t size) { coordinates.reserve(size); }
      inline void swap(TaskTreeCoordinates& coords)
      {
        coordinates.swap(coords.coordinates);
      }
    public:
      void serialize(Serializer& rez) const;
      void deserialize(Deserializer& derez);
    private:
      std::vector<ContextCoordinate> coordinates;
    };

  }  // namespace Internal
}  // namespace Legion

#endif  // __LEGION_COORDINATES_H__
