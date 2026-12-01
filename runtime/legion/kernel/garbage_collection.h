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

#ifndef __LEGION_GARBAGE_COLLECTION_H__
#define __LEGION_GARBAGE_COLLECTION_H__

#include "legion/api/types.h"
#include "legion/kernel/metatask.h"
#include "legion/utilities/bitmask.h"

namespace Legion {
  namespace Internal {

    enum DistCollectableType {
      PHYSICAL_MANAGER_DC = 0x1,
      INDEX_SPACE_NODE_DC = 0x2,
      INDEX_PART_NODE_DC = 0x3,
      MATERIALIZED_VIEW_DC = 0x4,
      REDUCTION_VIEW_DC = 0x5,
      REPLICATED_VIEW_DC = 0x6,
      ALLREDUCE_VIEW_DC = 0x7,
      FILL_VIEW_DC = 0x8,
      FUTURE_DC = 0x9,
      FUTURE_MAP_DC = 0xA,
      INDEX_EXPR_NODE_DC = 0xB,
      FIELD_SPACE_DC = 0xC,
      REGION_TREE_NODE_DC = 0xD,
      EQUIVALENCE_SET_DC = 0xE,
      PHI_VIEW_DC = 0xF,
      LEAF_CONTEXT_DC = 0x10,
      INNER_CONTEXT_DC = 0x11,
      SHARD_MANAGER_DC = 0x12,
      CONSTRAINT_SET_DC = 0x13,
      // be careful making this last one bigger than 0x20! see instance encoding
      DIST_TYPE_LAST_DC = 0x20,  // must be last
    };

    enum ReferenceSource {
      INTERNAL_VALID_REF = 0,
      DEFERRED_TASK_REF = 1,
      VERSION_MANAGER_REF = 2,
      PHYSICAL_ANALYSIS_REF = 3,
      PENDING_UNBOUND_REF = 4,
      PHYSICAL_REGION_REF = 5,
      SINGLE_TASK_REF = 6,
      REMOTE_DID_REF = 7,
      PENDING_COLLECTIVE_REF = 8,
      MEMORY_MANAGER_REF = 9,
      PENDING_REFINEMENT_REF = 10,
      FIELD_ALLOCATOR_REF = 11,
      REMOTE_CREATE_REF = 12,
      MAPPER_REF = 13,
      APPLICATION_REF = 14,
      MAPPING_ACQUIRE_REF = 15,
      NEVER_GC_REF = 16,
      CONTEXT_REF = 17,
      RESTRICTED_REF = 18,
      META_TASK_REF = 19,
      PHYSICAL_USER_REF = 20,
      INSTANCE_BUILDER_REF = 21,
      REGION_TREE_REF = 22,
      LAYOUT_DESC_REF = 23,
      RUNTIME_REF = 24,
      LIVE_EXPR_REF = 25,
      TRACE_REF = 26,
      AGGREGATOR_REF = 27,
      FIELD_STATE_REF = 28,
      COPY_ACROSS_REF = 29,
      CANONICAL_REF = 30,
      DISJOINT_COMPLETE_REF = 31,
      REPLICATION_REF = 32,
      COLLECTIVE_REF = 33,
      INDEX_SPACE_VALUE_REF = 34,
      PROJECTION_REF = 35,
      REFINEMENT_REF = 36,
      OUTPUT_REGION_REF = 37,
      POINTWISE_DEPENDENCE_REF = 38,
      UNBOUNDED_POOL_REF = 39,
      TOP_LEVEL_REF = 40,
      LIVE_NODE_REF = 41,
      LAST_SOURCE_REF = 42,
    };

    enum ReferenceKind {
      GC_REF_KIND = 0,
      VALID_REF_KIND = 1,
      RESOURCE_REF_KIND = 2,
    };

#define REFERENCE_NAMES_ARRAY(names)                \
  const char* const names[LAST_SOURCE_REF] = {      \
      "Internal Nested Valid Reference",            \
      "Deferred Task Reference",                    \
      "Version Manager Reference",                  \
      "Physical Analysis Reference",                \
      "Pending Unbound Reference",                  \
      "Physical Region Reference",                  \
      "Single Task Reference",                      \
      "Remote Distributed ID Reference",            \
      "Pending Collective Reference",               \
      "Memory Manager Reference",                   \
      "Pending Refinement Reference",               \
      "Field Allocator Reference",                  \
      "Remote Creation Reference",                  \
      "Mapper Reference",                           \
      "Application Reference",                      \
      "Mapping Acquire Reference",                  \
      "Never GC Reference",                         \
      "Context Reference",                          \
      "Restricted Reference",                       \
      "Meta-Task Reference",                        \
      "Physical User Reference",                    \
      "Instance Builder Reference",                 \
      "Region Tree Reference",                      \
      "Layout Description Reference",               \
      "Runtime Reference",                          \
      "Live Index Space Expression Reference",      \
      "Physical Trace Reference",                   \
      "Aggregator Reference",                       \
      "Field State Reference",                      \
      "Copy Across Executor Reference",             \
      "Canonical Index Space Expression Reference", \
      "Disjoint Complete Reference",                \
      "Replication Reference",                      \
      "Collective Reference",                       \
      "Index Space Value Reference",                \
      "Projection Reference",                       \
      "Refinement Reference",                       \
      "Output Region Reference",                    \
      "Pointwise Dependence Reference",             \
      "Unbounded Pool Reference",                   \
      "Top Level Task Reference",                   \
      "Live Tree Node Reference",                   \
  }

    /**
     * \class Collectable
     * We'll use this class for reference
     * counting objects to know when they
     * can be garbage collected.  We rely
     * on GCC built-in atomics to do this
     * efficiently without needing locks.
     * If remove reference returns true
     * then that was the last reference and
     * the object should be garbage
     * collected.  This kind of collectable
     * is only valid on a single node.  Below
     * we define other kinds of collectables
     * that work in a distributed environment.
     */
    class Collectable {
    public:
      Collectable(unsigned init = 0) : references(init) { }
    public:
      inline void add_reference(unsigned cnt = 1);
      inline bool remove_reference(unsigned cnt = 1);
      inline bool check_add_reference(unsigned cnt = 1);
    protected:
      std::atomic<unsigned int> references;
    };

    /**
     * \class ImplicitReferenceTracker
     * This class tracks implicit references that are held either by
     * an application runtime API call or a meta-task. At the end of the
     * runtime API call or meta-task the references are updated.
     */
    class ImplicitReferenceTracker {
    public:
      ImplicitReferenceTracker(bool push = true);
      ImplicitReferenceTracker(const ImplicitReferenceTracker&) = delete;
      ~ImplicitReferenceTracker(void);
    public:
      ImplicitReferenceTracker& operator=(const ImplicitReferenceTracker&) =
          delete;
    public:
      static inline void record_live_expression(IndexSpaceExpression* expr);
      static inline void record_live_node(DistributedCollectable* node);
      static inline void record_invalid_operation(IndexSpaceOperation* op);
      void push_reference_tracker(void);
      void pop_reference_tracker(void);
      void handoff_reference_tracker(ImplicitReferenceTracker& next);
      void invalidate_operations(void);
    public:
      size_t count_invalid_operations(void) const;
      IndexSpaceOperation* get_invalid_operation(unsigned index) const;
    private:
      void drain_tracked_references(void);
    private:
      std::vector<IndexSpaceExpression*> live_expressions;
      std::vector<DistributedCollectable*> live_nodes;
      std::vector<IndexSpaceOperation*> invalid_operations;
      ImplicitReferenceTracker* previous = nullptr;
      bool pending_invalidation = false;
    };

    /**
     * \class Distributed Collectable
     * This is the base class for handling all the reference
     * counting logic for any objects in the runtime which
     * have distributed copies of themselves across multiple
     * nodes and therefore have to have a distributed
     * reference counting scheme to determine when they
     * can be collected. Distributed collectable objects
     * are only collected once it is safe to collect all of
     * them. There are three "levels" they can be at. The
     * objects will descend down through the levels collectively
     * across all their copies and monotonically. The last level
     * only guarantees that the object is kept alive locally.
     */
    class DistributedCollectable {
    public:
      enum State {
        DELETED_REF_STATE = 0,
        LOCAL_REF_STATE = 1,
        PENDING_LOCAL_REF_STATE = 2,
        GLOBAL_REF_STATE = 3,
        PENDING_GLOBAL_REF_STATE = 4,
        VALID_REF_STATE = 5,  // a second global ref state
      };
    public:
      // Apply an ownership transfer received off the wire; shared by the
      // downgrade update message handler and the runtime's parked-update
      // application at registration (finding F18)
      static void process_downgrade_update_message(
          DistributedCollectable* dc, State state, uint64_t owner_version,
          LamportClock lamport_clock);
    public:
      DistributedCollectable(
          DistributedID did, bool register_with_runtime = true,
          CollectiveMapping* mapping = nullptr,
          State initial_state = GLOBAL_REF_STATE);
      DistributedCollectable(const DistributedCollectable& rhs) = delete;
      virtual ~DistributedCollectable(void);
    public:
      DistributedCollectable& operator=(const DistributedCollectable& rhs) =
          delete;
    public:
      inline void add_base_gc_ref(ReferenceSource source, int cnt = 1);
      inline void add_nested_gc_ref(DistributedID source, int cnt = 1);
      inline bool remove_base_gc_ref(ReferenceSource source, int cnt = 1);
      inline bool remove_nested_gc_ref(DistributedID source, int cnt = 1);
    public:
      inline void add_base_resource_ref(ReferenceSource source, int cnt = 1);
      inline void add_nested_resource_ref(DistributedID source, int cnt = 1);
      inline bool remove_base_resource_ref(ReferenceSource source, int cnt = 1);
      inline bool remove_nested_resource_ref(DistributedID source, int cnt = 1);
    public:
      void pack_global_ref(Serializer& rez, unsigned cnt = 1);
      void pack_global_ref(LamportClock& lamport_clock, unsigned cnt = 1);
      void unpack_global_ref(Deserializer& derez, unsigned cnt = 1);
      void unpack_global_ref(LamportClock lamport_clock, unsigned cnt = 1);
      static LamportClock unpack_global_ref_clock(Deserializer& derez);
    public:
      inline bool has_gc_reference(void) const;
      template<bool NEED_LOCK = true>
      bool is_global(void) const;
      // Atomic check and increment operations
      inline bool check_global_and_increment(ReferenceSource src, int cnt = 1);
      inline bool check_global_and_increment(DistributedID source, int cnt = 1);
      // Adds references only if some are already held; never blocks
      inline bool check_add_base_gc_ref(ReferenceSource source, int cnt = 1);
      friend class DistributedGlobalAcquireRequest;
      friend class DistributedGlobalAcquireResponse;
      friend class DistributedDowngradeRequest;
      friend class DistributedDowngradeResponse;
      friend class DistributedDowngradeSuccess;
      friend class DistributedDowngradeUpdate;
      friend class DistributedDowngradeRestart;
      friend class DistributedRegistrationResponse;
    private:
      // Apply a reference granted by the acquire protocol: the counted
      // reference packed by the downgrade owner rolls back any ready
      // vote this replica cast in the round the acquire raced
      void record_acquired_global_reference(int cnt);
#ifndef LEGION_DEBUG_GC
    private:
      void add_gc_reference(int cnt);
      bool remove_gc_reference(int cnt);
      bool acquire_global(int cnt);
      bool acquire_global_remote(
          AddressSpaceID& forward, int count, AddressSpaceID source,
          LamportClock& lamport_clock);
    private:
      void add_resource_reference(int cnt);
      bool remove_resource_reference(int cnt);
#else
    private:
      void add_base_gc_ref_internal(ReferenceSource source, int cnt);
      bool check_add_base_gc_ref_internal(ReferenceSource source, int cnt);
      void add_nested_gc_ref_internal(DistributedID source, int cnt);
      bool remove_base_gc_ref_internal(ReferenceSource source, int cnt);
      bool remove_nested_gc_ref_internal(DistributedID source, int cnt);
      template<typename T>
      bool acquire_global(int cnt, T source, std::map<T, int>& gc_references);
      bool acquire_global_remote(
          AddressSpaceID& forward, int count, AddressSpaceID source,
          LamportClock& lamport_clock);
    public:
      void add_base_resource_ref_internal(ReferenceSource source, int cnt);
      void add_nested_resource_ref_internal(DistributedID source, int cnt);
      bool remove_base_resource_ref_internal(ReferenceSource source, int cnt);
      bool remove_nested_resource_ref_internal(DistributedID source, int cnt);
#endif
    public:
      // Notify that this is no long globally available
      virtual void notify_local(void) = 0;
    public:
      inline bool is_owner(void) const { return (owner_space == local_space); }
      inline bool is_registered(void) const { return registered_with_runtime; }
      bool has_remote_instance(AddressSpaceID remote_space) const;
      // Set 'registration' when recording a remote instance in response to
      // a remote registration message (as opposed to recording an instance
      // that we are creating ourselves by sending a reference or handle to
      // the target); registrations nudge the downgrade owner so any round
      // that already fanned out re-runs to include the new instance
      void update_remote_instances(
          AddressSpaceID remote_inst, bool registration = false,
          LamportClock* registration_clock = nullptr);
    public:
      inline bool has_remote_instances(void) const;
      template<typename FUNCTOR>
      inline void map_over_remote_instances(FUNCTOR& functor);
    public:
      void register_with_runtime(void);
    public:
      // This for remote nodes only
      void unregister_collectable(std::set<RtEvent>& done_events);
    public:
      void send_remote_registration(void);
      void process_global_acquire_request(
          AddressSpaceID source, int count, std::atomic<bool>* result,
          RtUserEvent ready);
    protected:
      bool can_delete(AutoLock& gc);
      virtual bool can_downgrade(void) const;
      virtual bool perform_downgrade(AutoLock& gc);
      virtual void process_downgrade_update(
          AutoLock& gc, State to_check, LamportClock lamport_clock);
      virtual void accumulate_local_references(void);
      virtual void record_pending_downgrade(void);
      // Whether there are packed references at the current level that
      // have not been matched by unpacks (level-aware: valid objects at
      // the valid level check their valid-level counts as well)
      virtual bool has_packed_references(void) const;
      // Record that a packed reference is stamped with the valid level
      // because this node is at the valid level; counts the send at the
      // valid level as well so a valid-level downgrade round cannot
      // commit while the (potentially replica-creating) reference is in
      // flight; returns true when the stamp applies
      virtual bool record_valid_stamp(unsigned cnt);
      virtual void resolve_valid_stamp_escrow(AutoLock& gc);
      // Apply the valid-level stamp of an unpacked reference: count the
      // receipt at the valid level and enforce that replicas are born in
      // the creator's known state
      virtual void apply_valid_stamp(unsigned cnt);
      void check_for_downgrade(
          AutoLock& gc, AddressSpaceID round_owner, LamportClock lamport_clock);
      // Fold the owner space's (possibly F16-bumped) clock from our
      // registration acknowledgement; must happen before the
      // registration event triggers
      bool process_registration_response(LamportClock lamport_clock);
      void check_for_downgrade_restart(
          AutoLock& gc, AddressSpaceID candidate, uint64_t candidate_version,
          LamportClock lamport_clock);
      void process_downgrade_request(
          AddressSpaceID source, AddressSpaceID owner, uint64_t owner_version,
          State to_check, LamportClock lamport_clock);
      bool process_downgrade_response(
          AddressSpaceID notready, uint64_t total_sent, uint64_t total_received,
          LamportClock lamport_clock);
      void send_downgrade_notifications(State to_downgrade);
      void process_downgrade_success(State old_state);
      void finalize_remote_iterators(void);
    public:
      const DistributedID did;
      const AddressSpaceID owner_space;
      const AddressSpaceID local_space;
      CollectiveMapping* const collective_mapping;
    protected:
      mutable LocalLock gc_lock;
    protected:
      State current_state;
    protected:
#ifdef LEGION_DEBUG_GC
      int gc_references;
      int resource_references;
#else
      std::atomic<int> gc_references;
      std::atomic<int> resource_references;
#endif
#ifdef LEGION_DEBUG_GC
    protected:
      std::map<ReferenceSource, int> detailed_base_gc_references;
      std::map<DistributedID, int> detailed_nested_gc_references;
      std::map<ReferenceSource, int> detailed_base_resource_references;
      std::map<DistributedID, int> detailed_nested_resource_references;
#endif
    protected:
      // Track all the remote instances (relative to ourselves) we know about
      NodeSet<LONG_LIFETIME> remote_instances;
      // An event that needs to be triggered once the remote registration is
      // done
      RtUserEvent pending_remote_registered;
      // Track if we're iterating over the remote instances
      std::atomic<unsigned> remote_iterators = 0;
      // Valid while an update_remote_instances is waiting for the iterators to
      // drain. A value member (not a pointer-to-stack-local) so it can't
      // dangle; concurrent waiters share it by value.
      RtUserEvent remote_iteration_waiter;
    protected:
      // Which node we currently believe is responsible for initiating
      // downgrade rounds, tagged with a version that increments on every
      // ownership transfer; ownership is only ever adopted from strictly
      // newer versions so stale transfers and restarts cannot resurrect
      // a previous owner (or a dead object)
      AddressSpaceID downgrade_owner;
      uint64_t downgrade_owner_version = 0;
      // The owner of the downgrade round we are currently participating
      // in (valid while remaining_responses > 0); this can differ from
      // downgrade_owner when we decline to adopt a stale round's owner
      // but still vote in its round
      AddressSpaceID round_owner;
      // The node that sent us the current round's request, to which our
      // response is owed. Responses must return to the REQUESTER (which
      // counted us in its remaining_responses), never to a recomputed
      // topological target: for a non-member instance of a collective
      // mapping, find_nearest routes by address-space ID and generally
      // picks a different member than the sender, silently corrupting
      // that member's aggregation (the 2026-08-24 fuzzer failures).
      AddressSpaceID round_parent;
      AddressSpaceID notready_owner;
      uint64_t sent_global_references, received_global_references;
      uint64_t total_sent_references, total_received_references;
      LamportClock downgrade_lamport_clock = 0;
      LamportClock pending_downgrade_lamport_clock = 0;
      unsigned remaining_responses;
      // Whether we need to bump the downgrade lamport clock on a pack
      bool bump_downgrade_lamport_clock = false;
      // Serves two related purposes, both of which veto the next ready
      // vote at this node (checked at every vote: leaf, relay, and root):
      // (1) an unpack_*_ref happened while we held references or while a
      // downgrade round was in flight, so the downgrade owner could not
      // be notified immediately; drained into one consolidated
      // DowngradeRestart when the relevant reference count returns to
      // zero outside of a round
      // (2) a DowngradeRestart arrived that we could neither act on
      // (mid-round, or not the downgrade owner) nor forward to a
      // provably-fresher owner; parked here so the restart cannot be
      // lost while its cause is still unresolved
      bool pending_downgrade_restart = false;
      // Record whether we've observed our remote registration response
      bool remote_registered = true;
    protected:
      mutable bool registered_with_runtime;
    };

    /**
     * \class ValidDistributedCollectable
     * The valid distributed collectable class is a distributed collectable
     * that also happens to be have an additional state that it goes through
     * before it can be deleted
     */
    class ValidDistributedCollectable : public DistributedCollectable {
    public:
      ValidDistributedCollectable(
          DistributedID did, bool register_with_runtime = true,
          CollectiveMapping* mapping = nullptr,
          bool start_in_valid_state = true);
      ValidDistributedCollectable(const ValidDistributedCollectable& rhs) =
          delete;
      virtual ~ValidDistributedCollectable(void) override;
    public:
      inline void add_base_valid_ref(ReferenceSource source, int cnt = 1);
      inline void add_nested_valid_ref(DistributedID source, int cnt = 1);
      inline bool remove_base_valid_ref(ReferenceSource source, int cnt = 1);
      inline bool remove_nested_valid_ref(DistributedID source, int cnt = 1);
    public:
      inline bool has_valid_reference(void) const;
      template<bool NEED_LOCK = true>
      bool is_valid(void) const;
      bool check_valid_and_increment(ReferenceSource source, int cnt = 1);
      bool check_valid_and_increment(DistributedID source, int cnt = 1);
      void process_valid_acquire_request(
          AddressSpaceID source, int count, std::atomic<bool>* result,
          RtUserEvent ready);
      friend class DistributedValidAcquireRequest;
      friend class DistributedValidAcquireResponse;
    private:
      // Apply a reference granted by the acquire protocol: the counted
      // reference packed by the downgrade owner rolls back any ready
      // vote this replica cast in the round the acquire raced
      void record_acquired_valid_reference(int cnt);
#ifndef LEGION_DEBUG_GC
    private:
      void add_valid_reference(int cnt);
      bool remove_valid_reference(int cnt);
      bool acquire_valid(int cnt);
      bool acquire_valid_remote(
          AddressSpaceID& forward, int count, AddressSpaceID source,
          LamportClock& lamport_clock);
#else
    public:
      void add_base_valid_ref_internal(ReferenceSource source, int cnt);
      void add_nested_valid_ref_internal(DistributedID source, int cnt);
      bool remove_base_valid_ref_internal(ReferenceSource source, int cnt);
      bool remove_nested_valid_ref_internal(DistributedID source, int cnt);
      template<typename T>
      bool acquire_valid(int cnt, T source, std::map<T, int>& valid_references);
      bool acquire_valid_remote(
          AddressSpaceID& forward, int count, AddressSpaceID source,
          LamportClock& lamport_clock);
#endif
    public:
      void pack_valid_ref(Serializer& rez, unsigned cnt = 1);
      void unpack_valid_ref(Deserializer& derez, unsigned cnt = 1);
    protected:
      virtual bool can_downgrade(void) const override;
      virtual bool perform_downgrade(AutoLock& gc) override;
      virtual void process_downgrade_update(
          AutoLock& gc, State to_check, LamportClock lamport_clock) override;
      virtual void accumulate_local_references(void) override;
      virtual void record_pending_downgrade(void) override;
      virtual bool has_packed_references(void) const override;
      virtual bool record_valid_stamp(unsigned cnt) override;
      virtual void resolve_valid_stamp_escrow(AutoLock& gc) override;
      virtual void apply_valid_stamp(unsigned cnt) override;
    public:
      // Notify that this is no longer globally valid
      virtual void notify_invalid(void) = 0;
    protected:
#ifdef LEGION_DEBUG_GC
      int valid_references;
#else
      std::atomic<int> valid_references;
#endif
#ifdef LEGION_DEBUG_GC
    protected:
      std::map<ReferenceSource, int> detailed_base_valid_references;
      std::map<DistributedID, int> detailed_nested_valid_references;
#endif
    protected:
      uint64_t sent_valid_references, received_valid_references;
      // Set when this replica applies its VALID-level downgrade; a
      // valid stamp arriving afterwards is provably stale (the tripwire
      // for the stamp-escrow invariant enforced at the pack side)
      bool performed_valid_downgrade;
    };

  }  // namespace Internal
}  // namespace Legion

#include "legion/kernel/garbage_collection.inl"

#endif  // __LEGION_GARBAGE_COLLECTION_H__
