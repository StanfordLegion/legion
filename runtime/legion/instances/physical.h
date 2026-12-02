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

#ifndef __LEGION_PHYSICAL_INSTANCE_H__
#define __LEGION_PHYSICAL_INSTANCE_H__

#include "legion/instances/instance.h"
#include "legion/managers/memory.h"

namespace Legion {
  namespace Internal {

    /**
     * \class PhysicalManager
     * This is an abstract intermediate class for representing an allocation
     * of data; this includes both individual instances and collective instances
     */
    class PhysicalManager : public InstanceManager,
                            public Heapify<PhysicalManager, LONG_LIFETIME> {
    public:
      enum InstanceKind {
        // Normal Realm allocations
        INTERNAL_INSTANCE_KIND,
        // External allocations imported by attach operations
        EXTERNAL_ATTACHED_INSTANCE_KIND,
        // Instance not yet bound
        UNBOUND_INSTANCE_KIND,
      };
      enum GarbageCollectionState {
        VALID_GC_STATE,
        COLLECTABLE_GC_STATE,
        PENDING_COLLECTED_GC_STATE,
        COLLECTED_GC_STATE,
      };
    public:
      struct DeferPhysicalManagerArgs
        : public LgTaskArgs<DeferPhysicalManagerArgs> {
      public:
        static constexpr LgTaskID TASK_ID = LG_DEFER_PHYSICAL_MANAGER_TASK_ID;
      public:
        DeferPhysicalManagerArgs(void) = default;
        DeferPhysicalManagerArgs(
            DistributedID d, Memory m, PhysicalInstance i, size_t f,
            IndexSpaceExpression* lx, FieldSpace fs, RegionTreeID tid,
            LayoutConstraintID l, ApEvent use, LgEvent unique,
            InstanceKind kind, ReductionOpID redop, const void* piece_list,
            size_t piece_list_size, GarbageCollectionState state,
            GCPriority priority, bool tree_released);
        void execute(void) const;
      public:
        DistributedID did;
        Memory mem;
        PhysicalInstance inst;
        size_t footprint;
        IndexSpaceExpression* local_expr;
        FieldSpace space;
        RegionTreeID tree_id;
        LayoutConstraintID layout_id;
        ApEvent use_event;
        LgEvent unique_event;
        InstanceKind kind;
        ReductionOpID redop;
        const void* piece_list;
        size_t piece_list_size;
        GarbageCollectionState state;
        GCPriority priority;
        bool tree_released;
      };
    public:
      struct DeferDeletePhysicalManager
        : public LgTaskArgs<DeferDeletePhysicalManager> {
      public:
        static constexpr LgTaskID TASK_ID =
            LG_DEFER_DELETE_PHYSICAL_MANAGER_TASK_ID;
      public:
        DeferDeletePhysicalManager(void) = default;
        DeferDeletePhysicalManager(PhysicalManager* manager_);
        void execute(void) const;
      public:
        PhysicalManager* manager;
      };
      struct RemoteCreateViewArgs : public LgTaskArgs<RemoteCreateViewArgs> {
      public:
        static constexpr LgTaskID TASK_ID = LG_REMOTE_VIEW_CREATION_TASK_ID;
      public:
        RemoteCreateViewArgs(void) = default;
        RemoteCreateViewArgs(
            PhysicalManager* man, InnerContext* ctx, AddressSpaceID log,
            CollectiveMapping* map, std::atomic<DistributedID>* tar,
            AddressSpaceID src, RtUserEvent done)
          : LgTaskArgs<RemoteCreateViewArgs>(false, false), manager(man),
            context(ctx), logical_owner(log), mapping(map), target(tar),
            source(src), done_event(done)
        { }
        void execute(void) const;
      public:
        PhysicalManager* manager;
        InnerContext* context;
        AddressSpaceID logical_owner;
        CollectiveMapping* mapping;
        std::atomic<DistributedID>* target;
        AddressSpaceID source;
        RtUserEvent done_event;
      };
    public:
      PhysicalManager(
          DistributedID did, MemoryManager* memory, PhysicalInstance inst,
          IndexSpaceExpression* instance_domain, const void* piece_list,
          size_t piece_list_size, FieldSpaceNode* node, RegionTreeID tree_id,
          LayoutDescription* desc, ReductionOpID redop, bool register_now,
          size_t footprint, ApEvent use_event, LgEvent unique_event,
          InstanceKind kind, const ReductionOp* op = nullptr,
          CollectiveMapping* collective_mapping = nullptr,
          ApEvent producer_event = ApEvent::NO_AP_EVENT,
          GarbageCollectionState init = COLLECTABLE_GC_STATE,
          GCPriority priority = 0);
      PhysicalManager(const PhysicalManager& rhs) = delete;
      virtual ~PhysicalManager(void);
    public:
      PhysicalManager& operator=(const PhysicalManager& rhs) = delete;
    public:
      virtual PointerConstraint get_pointer_constraint(void) const override;
    public:
      void log_instance_creation(
          UniqueID creator_id, Processor proc,
          const std::vector<LogicalRegion>& regions) const;
    public:
      ApEvent get_use_event(ApEvent e = ApEvent::NO_AP_EVENT) const;
      inline LgEvent get_unique_event(void) const { return unique_event; }
      PhysicalInstance get_instance(void) const;
      inline Memory get_memory(void) const { return memory_manager->memory; }
      void compute_copy_offsets(
          const FieldMask& copy_mask, std::vector<CopySrcDstField>& fields);
    public:
      inline bool is_unbound(void) const
      {
        return (kind.load() == UNBOUND_INSTANCE_KIND);
      }
      inline void add_base_valid_ref(ReferenceSource source, int cnt = 1);
      inline void add_nested_valid_ref(DistributedID source, int cnt = 1);
      inline bool acquire_instance(ReferenceSource source);
      inline bool acquire_instance(DistributedID source);
      inline bool remove_base_valid_ref(ReferenceSource source, int cnt = 1);
      inline bool remove_nested_valid_ref(DistributedID source, int cnt = 1);
    public:
      void pack_valid_ref(Serializer& rez);
      void pack_valid_ref(LamportClock& lamport_clock);
      void unpack_valid_ref(Deserializer& derez);
      void unpack_valid_ref(LamportClock lamport_clock);
    protected:
      friend class GarbageCollectionAcquireResponse;
      // Internal valid reference counting
      void add_valid_reference(int cnt, bool need_check = true);
#ifdef LEGION_DEBUG_GC
      void add_base_valid_ref_internal(ReferenceSource source, int cnt);
      void add_nested_valid_ref_internal(DistributedID source, int cnt);
      bool remove_base_valid_ref_internal(ReferenceSource source, int cnt);
      bool remove_nested_valid_ref_internal(DistributedID source, int cnt);
      template<typename T>
      bool acquire_internal(T source, std::map<T, int>& valid_references);
#else
      bool acquire_internal(void);
      bool remove_valid_reference(int cnt);
#endif
      void notify_valid(bool need_check);
      bool notify_invalid(AutoLock& i_lock);
    public:
      virtual void send_manager(AddressSpaceID target);
    public:
      virtual void notify_local(void) override;
    public:
      bool is_collected(void) const;
      bool can_collect(bool& already_collected) const;
      bool acquire_collect(
          std::set<ApEvent>& gc_events, uint64_t& sent_valid,
          uint64_t& received_valid, LamportClock lamport_clock,
          LamportClock& collect_clock);
      // 'eager' is for a caller that asks for nothing but the collection
      // that eager priority calls for, which the owner node does not
      // perform unless eager priority is what the instance has there
      bool collect(
          RtEvent& collected, PhysicalInstance* hole = nullptr,
          AutoLock* i_lock = nullptr, bool eager = false);
      void notify_remote_deletion(void);
      // Record the priority that an instance is being created with on
      // the owner node, the first mapper to set a priority replaces it
      void initialize_garbage_collection_priority(GCPriority priority);
      // On the owner node: if the instance has LEGION_GC_NEVER_PRIORITY
      // then go back to the default priority and forget what the mappers
      // asked for. This is for shutdown.
      void reset_never_priority(void);
      // On the owner node: the region tree of the instance has been
      // deleted, so nothing can use the instance for anything new. From
      // now on it has eager priority no matter what the mappers asked
      // for, and no mapper can change its priority anymore.
      void release_region_tree(void);
      // The priority that currently decides about this instance
      GCPriority get_garbage_collection_priority(void) const;
      // On the owner node: if the instance was created with eager priority
      // and that is still waiting to take effect then it does now
      void activate_eager_priority(void);
      RtEvent set_garbage_collection_priority(
          MapperID mapper_id, Processor p, GCPriority priority);
      // Tell the other nodes that know about this instance about a change
      // of its priority to or from eager priority, or (tree_released) that
      // its region tree has been deleted, see release_region_tree
      RtEvent broadcast_garbage_collection_priority_update(
          GCPriority priority, bool tree_released = false);
      RtEvent perform_deletion(
          AddressSpaceID source, PhysicalInstance* hole = nullptr,
          AutoLock* i_lock = nullptr);
      void force_deletion(void);
      RtEvent attach_external_instance(void);
      void detach_external_instance(void);
      bool has_visible_from(const std::set<Memory>& memories) const;
      uintptr_t get_instance_pointer(void) const;
      size_t get_instance_size(void) const;
    public:
      bool update_physical_instance(
          PhysicalInstance new_instance, RtEvent ready, size_t new_footprint);
      void broadcast_manager_update(void);
      void pack_fields(
          Serializer& rez, const std::vector<CopySrcDstField>& fields) const;
      void initialize_across_helper(
          CopyAcrossHelper* across_helper, const FieldMask& mask,
          const std::vector<unsigned>& src_indexes,
          const std::vector<unsigned>& dst_indexes);
    public:
      // Methods for creating/finding/destroying logical top views
      IndividualView* find_or_create_instance_top_view(
          InnerContext* context, AddressSpaceID logical_owner,
          CollectiveMapping* mapping);
      IndividualView* construct_top_view(
          AddressSpaceID logical_owner, DistributedID did, InnerContext* ctx,
          CollectiveMapping* mapping);
      bool register_deletion_subscriber(
          InstanceDeletionSubscriber* subscriber,
          bool allow_duplicates = false);
      void unregister_deletion_subscriber(
          InstanceDeletionSubscriber* subscriber);
      void unregister_active_context(InnerContext* context);
    public:
      PieceIteratorImpl* create_piece_iterator(IndexSpaceNode* privilege_node);
      // The external entry: callers must hold a valid reference on this
      // manager when initially recording a user (TLA+ InstanceGC F1)
      void record_instance_user(ApEvent term_event, std::set<RtEvent>& applied);
      // Internal reinvocations only (the owner-side handler of
      // GarbageCollectionRecordEvent and the round-commit shipping call
      // in GarbageCollectionAcquire): these can legally run without a
      // valid reference and while not in VALID_GC_STATE
      void record_instance_user_internal(
          ApEvent term_event, std::set<RtEvent>& applied);
    protected:
      // Insert a user event into gc_events (with epoch-based pruning);
      // must be called while holding the instance lock
      void record_gc_event(ApEvent term_event);
    public:
      void process_remote_reference_mismatch(
          uint64_t sent, uint64_t received, LamportClock lamport_clock);
      void find_shutdown_preconditions(std::set<ApEvent>& preconditions);
    public:
      bool meets_regions(
          const std::vector<LogicalRegion>& regions,
          bool tight_region_bounds = false,
          const Domain* padding_delta = nullptr) const;
      bool meets_expression(
          IndexSpaceExpression* expr, bool tight_bounds = false,
          const Domain* padding_delta = nullptr) const;
    public:
      void find_padded_reservations(
          const FieldMask& mask, Operation* op, unsigned index);
      void find_field_reservations(
          const FieldMask& mask, std::vector<Reservation>& results);
      void update_field_reservations(
          const FieldMask& mask, const std::vector<Reservation>& reservations);
    protected:
      void pack_garbage_collection_state(
          Serializer& rez, AddressSpaceID target, bool need_lock);
      // Take a collect() caller back out of pending_changes, must be
      // called while holding the instance lock. Returns whether it was
      // the last one, which means that the collection round is over.
      bool remove_pending_change(void);
    public:
      static void create_remote_manager(
          DistributedID did, Memory mem, PhysicalInstance inst,
          size_t inst_footprint, IndexSpaceExpression* inst_domain,
          const void* piece_list, size_t piece_list_size,
          FieldSpaceNode* space_node, RegionTreeID tree_id,
          LayoutConstraints* constraints, ApEvent use_event, LgEvent unique,
          InstanceKind kind, ReductionOpID redop, GarbageCollectionState state,
          GCPriority priority, bool tree_released);
    public:
      ApEvent fetch_metadata(ApEvent use_event) const;
      static void process_top_view_request(
          PhysicalManager* manager, InnerContext* context,
          AddressSpaceID logical_owner, CollectiveMapping* mapping,
          std::atomic<DistributedID>* target, AddressSpaceID source,
          RtUserEvent done_event);
    public:
      MemoryManager* const memory_manager;
      // Unique identifier event that is common across nodes
      // Note this is just an LgEvent which suggests you shouldn't be using
      // it for anything other than logging
      const LgEvent unique_event;
      size_t instance_footprint;
      const ReductionOp* reduction_op;
      const ReductionOpID redop;
      const void* const piece_list;
      const size_t piece_list_size;
    public:
      PhysicalInstance instance;
      // Event that needs to trigger before we can start using
      // this physical instance.
      ApUserEvent use_event;
      // Event that signifies if the instance name is available
      RtUserEvent instance_ready;
      std::atomic<InstanceKind> kind;
      // Completion event of the task that sets a realm instance
      // to this manager. Valid only when the kind is UNBOUND
      // initially, otherwise NO_AP_EVENT.
      const ApEvent producer_event;
    protected:
      mutable LocalLock inst_lock;
      std::set<InstanceDeletionSubscriber*> subscribers;
      typedef std::pair<IndividualView*, unsigned> ViewEntry;
      std::map<DistributedID, ViewEntry> context_views;
      std::map<DistributedID, RtUserEvent> pending_views;
    protected:
      // Stuff for garbage collection
      std::atomic<GarbageCollectionState> gc_state;
      // Count of collect() callers that have joined the current
      // collection round and not yet woken from collection_ready. Every
      // wake path decrements it; the last waiter to drain a failed round
      // returns gc_state to COLLECTABLE, and no new round may begin
      // until it reaches zero (TLA+ InstanceGC F4: otherwise a stranded
      // waiter can decide a later, half-collected round).
      unsigned pending_changes = 0;
      // Whether the current collection round's decision has been made
      // (decide-once, F4): later wakers only drain pending_changes
      bool collection_decided = false;
      // Whether the current collection round has failed without anybody
      // having been found using the instance, in which case its result
      // says nothing and the waiters of the round run another one. Set
      // together with collection_decided.
      bool collection_inconclusive = false;
      // Whether everybody who has asked for the current collection round
      // so far has done so only for the sake of eager priority, in which
      // case the round fails if the instance no longer has eager priority
      // by the time that the round is decided, see collect
      bool collection_eager_only = false;
      // Whether a copy of this manager was sent to a node while the
      // current collection round was in flight, so that the round did
      // not ask that node, see pack_garbage_collection_state
      std::atomic<bool> collection_escaped = false;
      std::atomic<unsigned> failed_collection_count = 0;
      RtEvent collection_ready;
      // For the collect() callers that have to go again after a failed
      // round, which they can only do once all of its waiters have
      // drained: triggered when pending_changes goes back to zero, see
      // remove_pending_change
      RtUserEvent collection_drained;
      // Garbage collection priorities
      GCPriority min_gc_priority;
      RtEvent priority_update_done;
      std::map<std::pair<MapperID, Processor>, GCPriority> mapper_gc_priorities;
      // Whether this instance was created with LEGION_GC_EAGER_PRIORITY and
      // that is still waiting to take effect until the instance is used
      // for the first time, only on the owner node and protected by the
      // instance lock
      bool eager_after_first_use = false;
      // Whether the region tree of this instance has been deleted, see
      // release_region_tree. Protected by the instance lock, and known
      // on every node that has this manager.
      bool region_tree_released = false;
    protected:
      // Events for application users of this instance that must trigger
      // before we could possibly do a deferred deletion
      std::set<ApEvent> gc_events;
      // The number of events added since the last time we pruned the list
      unsigned added_gc_events;
    private:
#ifdef LEGION_DEBUG_GC
      int valid_references;
#else
      std::atomic<int> valid_references;
#endif
      uint64_t sent_valid_references, received_valid_references;
      // Round-local accumulators for remote reference-count reports
      // (analogous to the downgrade protocol's total_sent/received):
      // remote mismatch reports fold in HERE, never into the primary
      // counters above, and they are simply reset at the next round
      // start. The primary counters are the node's cumulative log and
      // are never restored (TLA+ InstanceGC F2: the old
      // snapshot/restore erased legitimate mid-round reference traffic
      // at an acquire-saved owner).
      uint64_t total_sent_valid_references, total_received_valid_references;
      // Lamport clock for the valid-reference instance-collection protocol
      // (analogous to DistributedCollectable::downgrade_lamport_clock, but for
      // this separate protocol and guarded by inst_lock). Stamped onto packed
      // valid references and merged on unpack so that a valid reference packed
      // after a node has committed its contribution to a collection round can
      // be detected and force the round to fail and retry.
      LamportClock collect_lamport_clock;
      // Snapshot of collect_lamport_clock for the in-progress collection round
      // (the round's cutoff). The round is only allowed to succeed if no node
      // observed a packed valid reference newer than this snapshot, i.e. if
      // collect_lamport_clock <= pending_collect_lamport_clock.
      LamportClock pending_collect_lamport_clock;
      // Whether the next packed valid reference must bump the clock (armed once
      // we accumulate/freeze our counts for a collection round).
      bool bump_collect_lamport_clock;
      std::map<unsigned, Reservation>* padded_reservations;
#ifdef LEGION_DEBUG_GC
    private:
      std::map<ReferenceSource, int> detailed_base_valid_references;
      std::map<DistributedID, int> detailed_nested_valid_references;
#endif
    };

  }  // namespace Internal
}  // namespace Legion

#include "legion/instances/physical.inl"

#endif  // __LEGION_PHYSICAL_INSTANCE_H__
