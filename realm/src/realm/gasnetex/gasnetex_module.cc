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

// GASNet-EX network module implementation for Realm

#include "realm/realm_config.h"

#include "realm/network.h"

#include "realm/gasnetex/gasnetex_module.h"
#include "realm/gasnetex/gasnetex_internal.h"

#include "realm/runtime_impl.h"
#include "realm/mem_impl.h"
#include "realm/logging.h"
#include "realm/transfer/ib_memory.h"

#ifdef REALM_GASNETEX_MODULE_DYNAMIC
REGISTER_REALM_NETWORK_MODULE_DYNAMIC(Realm::GASNetEXModule);
#endif

namespace Realm {

  Logger log_gex("gex");

  // bit twiddling tricks
  static bool is_pow2(size_t val) { return ((val & (val - 1)) == 0); }

  template <typename T>
  static T roundup_pow2(T val, size_t alignment)
  {
    assert(is_pow2(alignment));
    return ((val + alignment - 1) & ~(alignment - 1));
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class GASNetEXRemoteMemory
  //

  class GASNetEXRemoteMemory : public RemoteMemory {
  public:
    GASNetEXRemoteMemory(RuntimeImpl *_runtime_impl, Memory _me, size_t _size,
                         Memory::Kind k, uintptr_t _regbase, gex_ep_index_t _ep_index);

    virtual void get_bytes(off_t offset, void *dst, size_t size);
    virtual void put_bytes(off_t offset, const void *src, size_t size);

    virtual bool get_remote_addr(off_t offset, RemoteAddress &remote_addr);

  protected:
    uintptr_t regbase;
    gex_ep_index_t ep_index;
  };

  GASNetEXRemoteMemory::GASNetEXRemoteMemory(RuntimeImpl *_runtime_impl, Memory _me,
                                             size_t _size, Memory::Kind k,
                                             uintptr_t _regbase, gex_ep_index_t _ep_index)
    : RemoteMemory(_runtime_impl, _me, _size, k, MKIND_RDMA)
    , regbase(_regbase)
    , ep_index(_ep_index)
  {}

  void GASNetEXRemoteMemory::get_bytes(off_t offset, void *dst, size_t size)
  {
    // TODO
    assert(0);
  }

  void GASNetEXRemoteMemory::put_bytes(off_t offset, const void *src, size_t size)
  {
    // TODO
    assert(0);
  }

  bool GASNetEXRemoteMemory::get_remote_addr(off_t offset, RemoteAddress &remote_addr)
  {
    remote_addr.ptr = regbase + offset;
    remote_addr.extra = ep_index;
    return true;
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class GASNetEXIBMemory
  //

  class GASNetEXIBMemory : public IBMemory {
  public:
    GASNetEXIBMemory(RuntimeImpl *_runtime_impl, Memory _me, size_t _size, Memory::Kind k,
                     uintptr_t _regbase, gex_ep_index_t _ep_index);

    virtual bool get_remote_addr(off_t offset, RemoteAddress &remote_addr);

  protected:
    uintptr_t regbase;
    gex_ep_index_t ep_index;
  };

  GASNetEXIBMemory::GASNetEXIBMemory(RuntimeImpl *_runtime_impl, Memory _me, size_t _size,
                                     Memory::Kind k, uintptr_t _regbase,
                                     gex_ep_index_t _ep_index)
    : IBMemory(_runtime_impl, _me, _size, MKIND_REMOTE, k, 0, 0)
    , regbase(_regbase)
    , ep_index(_ep_index)
  {}

  bool GASNetEXIBMemory::get_remote_addr(off_t offset, RemoteAddress &remote_addr)
  {
    remote_addr.ptr = regbase + offset;
    remote_addr.extra = ep_index;
    return true;
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class GASNetEXMessageImpl
  //

  class GASNetEXMessageImpl : public ActiveMessageImpl {
  public:
    GASNetEXMessageImpl(GASNetEXInternal *_internal, NodeID _target,
                        unsigned short _msgid, size_t _header_size,
                        size_t _max_payload_size, const void *_src_payload_addr,
                        size_t _src_payload_lines, size_t _src_payload_line_stride,
                        uintptr_t _dest_payload_addr, gex_ep_index_t _dest_ep_index);
    GASNetEXMessageImpl(GASNetEXInternal *_internal, const Realm::NodeSet &_targets,
                        unsigned short _msgid, size_t _header_size,
                        size_t _max_payload_size, const void *_src_payload_addr,
                        size_t _src_payload_lines, size_t _src_payload_line_stride);

    virtual ~GASNetEXMessageImpl();

    virtual void *add_local_completion(size_t size);
    virtual void *add_remote_completion(size_t size);

    virtual void commit(size_t act_payload_size);
    virtual void cancel();

  protected:
    GASNetEXInternal *internal;
    NodeID target;
    Realm::NodeSet targets;
    bool is_multicast;
    unsigned short msgid;
    const void *src_payload_addr;
    size_t src_payload_lines;
    size_t src_payload_line_stride;
    PreparedMessage *msg;
    size_t header_size;
    PendingCompletion *comp;
    static const size_t INLINE_SIZE = 128;
    gex_am_arg_t msg_data[INLINE_SIZE / sizeof(gex_am_arg_t)];
#if 0
    size_t header_size;
    struct FullHeader : public BaseMedium {
      unsigned short msgid;
      unsigned short sender;
      unsigned payload_len;
      unsigned long msg_header;  // type is unknown
    };
    FullHeader args; // must be last thing
#endif
  };

  GASNetEXMessageImpl::GASNetEXMessageImpl(
      GASNetEXInternal *_internal, NodeID _target, unsigned short _msgid,
      size_t _header_size, size_t _max_payload_size, const void *_src_payload_addr,
      size_t _src_payload_lines, size_t _src_payload_line_stride,
      uintptr_t _dest_payload_addr, gex_ep_index_t _dest_ep_index)
    : internal(_internal)
    , target(_target)
    , is_multicast(false)
    , msgid(_msgid)
    , src_payload_addr(_src_payload_addr)
    , src_payload_lines(_src_payload_lines)
    , src_payload_line_stride(_src_payload_line_stride)
    , comp(nullptr)
  {
    assert(_header_size <= INLINE_SIZE);
    header_size = _header_size;
    header_base = &msg_data[0]; // may be modified by prepare_message below
    size_t header_padded = roundup_pow2(header_size, 8);

    payload_size = _max_payload_size;
    if(payload_size > 0) {
      if((src_payload_addr != nullptr) && (src_payload_lines <= 1)) {
        // contiguous source data can be offered up directly
        payload_base = const_cast<void *>(src_payload_addr);
      } else if((header_padded + payload_size) <= INLINE_SIZE) {
        // offer up the rest of our internal storage for the payload
        payload_base = &msg_data[header_padded / sizeof(gex_am_arg_t)];
      } else {
        // internal logic will have to find us some memory to use
        payload_base = nullptr;
      }
    } else
      payload_base = nullptr; // no payload

    msg =
        internal->prepare_message(target, _dest_ep_index, msgid, header_base, header_size,
                                  payload_base, payload_size, _dest_payload_addr);
  }

  GASNetEXMessageImpl::GASNetEXMessageImpl(
      GASNetEXInternal *_internal, const Realm::NodeSet &_targets, unsigned short _msgid,
      size_t _header_size, size_t _max_payload_size, const void *_src_payload_addr,
      size_t _src_payload_lines, size_t _src_payload_line_stride)
    : internal(_internal)
    , targets(_targets)
    , is_multicast(true)
    , msgid(_msgid)
    , src_payload_addr(_src_payload_addr)
    , src_payload_lines(_src_payload_lines)
    , src_payload_line_stride(_src_payload_line_stride)
    , comp(nullptr)
  {
    // for multicast messages, we store the payload in a temp buffer
    assert(_header_size <= INLINE_SIZE);
    header_size = _header_size;
    header_base = &msg_data[0];
    size_t header_padded = roundup_pow2(header_size, 8);

    payload_size = _max_payload_size;
    if(payload_size > 0) {
      if(src_payload_addr != nullptr) {
        // use the caller's storage for now
        payload_base = const_cast<void *>(src_payload_addr);
      } else if((header_padded + payload_size) <= INLINE_SIZE) {
        // we can use the rest of our internal storage
        payload_base = &msg_data[header_padded / sizeof(gex_am_arg_t)];
      } else {
        // have to dynamically allocate storage
        payload_base = malloc(payload_size);
        assert(payload_base != 0);
      }
    } else
      payload_base = nullptr;
  }

  GASNetEXMessageImpl::~GASNetEXMessageImpl() {}

  void *GASNetEXMessageImpl::add_local_completion(size_t size)
  {
    // if we don't already have a pending completion object, get one
    if(!comp)
      comp = internal->get_available_comp();
    return comp->add_local_completion(size);
  }

  void *GASNetEXMessageImpl::add_remote_completion(size_t size)
  {
    // if we don't already have a pending completion object, get one
    if(!comp)
      comp = internal->get_available_comp();
    return comp->add_remote_completion(size);
  }

  void GASNetEXMessageImpl::commit(size_t act_payload_size)
  {
    if(is_multicast) {
      // if/when we build a tree for multicast, expected local may be
      //  lower than expected remote
      unsigned exp_local = targets.size();
      unsigned exp_remote = exp_local;
      if(comp && !comp->mark_ready(exp_local, exp_remote))
        comp = nullptr;

      for(NodeID tgt : targets) {
        void *act_header = header_base;
        // can't use src payload directly if it's 2d
        void *act_payload = ((src_payload_lines <= 1) ? payload_base : nullptr);

        PreparedMessage *msg;
        msg = internal->prepare_message(tgt, 0 /*always prim EP*/, msgid, act_header,
                                        header_size, act_payload, act_payload_size,
                                        0 /* no RDMA destination*/);

        if(act_header != header_base)
          memcpy(act_header, header_base, header_size);
        if(act_payload != payload_base) {
          if(src_payload_lines > 1) {
            // copy line by line
            size_t bytes_per_line = act_payload_size / src_payload_lines;
            for(size_t i = 0; i < src_payload_lines; i++)
              memcpy(static_cast<char *>(act_payload) + (i * bytes_per_line),
                     static_cast<const char *>(payload_base) +
                         (i * src_payload_line_stride),
                     bytes_per_line);
          } else {
            // simple memcpy
            memcpy(act_payload, payload_base, act_payload_size);
          }
        }

        internal->commit_message(msg, comp, act_header, header_size, act_payload,
                                 act_payload_size);
      }

      // if we dynamically allocated space for the payload, free that now
      if((payload_size > 0) && (src_payload_addr == nullptr) &&
         ((header_size + payload_size) > INLINE_SIZE))
        free(payload_base);
    } else {
      // arm the pending completion (if present)
      if(comp && !comp->mark_ready(1 /*exp_local*/, 1 /*exp_remote*/))
        comp = nullptr;

      if((src_payload_addr != 0) && (payload_base != src_payload_addr)) {
        if(src_payload_lines > 1) {
          // copy line by line
          size_t bytes_per_line = act_payload_size / src_payload_lines;
          for(size_t i = 0; i < src_payload_lines; i++)
            memcpy(static_cast<char *>(payload_base) + (i * bytes_per_line),
                   static_cast<const char *>(src_payload_addr) +
                       (i * src_payload_line_stride),
                   bytes_per_line);
        } else {
          // simple memcpy
          memcpy(payload_base, src_payload_addr, act_payload_size);
        }

        comp = internal->early_local_completion(comp);
      }

      internal->commit_message(msg, comp, header_base, header_size, payload_base,
                               act_payload_size);
    }
  }

  void GASNetEXMessageImpl::cancel()
  {
    if(is_multicast) {
      // we never told the internal gex logic about this, so all we have to
      //  is free payload memory if we allocated it
      if((payload_size > 0) && (src_payload_addr == nullptr) &&
         ((header_size + payload_size) > INLINE_SIZE))
        free(payload_base);
    } else {
      internal->cancel_message(msg);
    }
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class GASNetEXModuleConfig
  //

  void GASNetEXModuleConfig::parse_cmdline(std::vector<std::string> &cmdline)
  {
    CommandLineParser cp;
    cp.add_option_int("-gex:immediate", cfg_use_immediate)
        .add_option_int("-gex:negotiated", cfg_use_negotiated)
        .add_option_int_units("-gex:maxmed", cfg_max_medium)
        .add_option_int_units("-gex:maxlong", cfg_max_long, 'm')
        .add_option_int("-gex:crittime", cfg_crit_timeout)
        .add_option_int("-gex:bindhost", cfg_bind_hostmem)
        .add_option_int("-gex:bindcuda", cfg_bind_cudamem)
        .add_option_int("-gex:bindhip", cfg_bind_hipmem)
        .add_option_int("-gex:cksum", cfg_do_checksums)
        .add_option_int("-gex:batch", cfg_batch_messages)
        .add_option_int("-gex:obcount", cfg_outbuf_count)
        .add_option_int_units("-gex:obsize", cfg_outbuf_size)
        .add_option_int("-gex:forcerma", cfg_force_rma)
        .add_option_int("-gex:rmaput", cfg_use_rma_put)
        .add_option_int("-gex:amlimit", cfg_am_limit);
    size_t deprecated_gsize = 0;
    cp.add_option_int_units("-ll:gsize", deprecated_gsize, 'm');

    bool ok = cp.parse_command_line(cmdline);
    assert(ok);

    if(deprecated_gsize > 0) {
      log_gex.fatal() << "Realm GASNetEX implementation does not provide a 'global' "
                         "memory - '-ll:gsize' not permitted";
      abort();
    }
  }

  ////////////////////////////////////////////////////////////////////////
  //
  // class GASNetEXModule
  //

  GASNetEXModule::GASNetEXModule()
    : NetworkModule(GASNetEXModuleConfig::MODULE_NAME)
    , config(nullptr)
    , internal(nullptr)
  {}

  GASNetEXModule::~GASNetEXModule() { delete internal; }

  /*static*/ NetworkModule *GASNetEXModule::create_network_module(RuntimeImpl *runtime,
                                                                  int *argc,
                                                                  const char ***argv)
  {
    GASNetEXModule *mod = new GASNetEXModule;

    mod->internal = new GASNetEXInternal(mod, runtime);

#ifdef REALM_GASNETEX_MODULE_DYNAMIC
    // if we're a dynamic module, we can't have GASNet trying to do stuff
    //  in atexit handlers - we will have been unloaded at that point
    setenv("GASNET_CATCH_EXIT", "0", 1 /*overwrite!*/);

    // if enabled, IBV's ODP (on-demand pinning) registers an atexit handler
    //  as well, so make sure it's not enabled (Realm doesn't really need ODP)
    setenv("GASNET_USE_ODP", "0", 1 /*overwrite!*/);
#endif

    // Setting FI_MR_CACHE_MAX_COUNT does two things:
    //
    //  * GASNet sets -1 by default, which under memhooks and userfaultfd means
    //    "unlimited", but under kdreg2 gets rejected outright, disabling the
    //    cache entirely. This results in about a 10% performance penalty on its
    //    own regardless of anything else. GASNet's setting was intended for
    //    applications with large numbers of network-registered memory
    //    allocations, which does not apply to Realm and is not a concern here
    //    (see https://gasnet-bugs.lbl.gov/bugzilla/show_bug.cgi?id=4676).
    //
    //  * kdreg2 with cache disabled on libfabric 2.0 through 2.7 incorrectly
    //    computes offsets, resulting in memory corruption and crashes. Setting
    //    any finite value re-enables the cache and works around this
    //    bug. Expected to be fixed in libfabric 2.8. See:
    //    https://github.com/StanfordLegion/realm/issues/528
    setenv("FI_MR_CACHE_MAX_COUNT", "4096", 0 /*!overwrite*/);

    // GASNetEX no longer modifies argc/argv, but we've got it here, so share
    //  with gasnet anyway
    if(!mod->internal->init(argc, argv)) {
      delete mod;
      return nullptr;
    }

    return mod;
  }

  ModuleConfig *GASNetEXModule::create_module_config(RuntimeImpl *runtime)
  {
    assert(config == nullptr);
    static constexpr ModuleConfig::Property properties[] = {
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_use_immediate>("use_immediate"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_use_negotiated>(
            "use_negotiated"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_crit_timeout>("crit_timeout"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_max_medium>("max_medium"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_max_long>("max_long"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_bind_hostmem>("bind_hostmem"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_bind_cudamem>("bind_cudamem"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_bind_hipmem>("bind_hipmem"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_do_checksums>("do_checksums"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_batch_messages>(
            "batch_messages"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_outbuf_count>("outbuf_count"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_outbuf_size>("outbuf_size"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_force_rma>("force_rma"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_use_rma_put>("use_rma_put"),
        ModuleConfig::property<&GASNetEXModuleConfig::cfg_am_limit>("am_limit"),
    };
    config = new GASNetEXModuleConfig;
    ModuleConfig::bind<GASNetEXModuleConfig>(properties);

    // in GASNet releases before 2021.8.3, bugs 4148 and 4150 made RMA puts
    // unsafe to use for ibv + CUDA_UVA memory, so disable them by default
    if(gex_wrapper_handle.GEX_RELEASE < 20210803) {
      config->cfg_use_rma_put = false;
    }

    return config;
  }

  void GASNetEXModule::get_shared_peers(NodeSet &shared_peers)
  {
    internal->get_shared_peers(shared_peers);
  }

  // acts on the (complete) configuration before the network is attached
  void GASNetEXModule::finish_configure(RuntimeImpl *runtime)
  {
    assert(config != nullptr);

    // enforce a minimum outbuf count for now - right now we need at least one
    //  pktbuf and at least one databuf per rank (TODO: shrink this by stealing
    //  outbufs from idle endpoints)
    const size_t min_obufs = 2 * size_t(Network::max_node_id /* i.e. prim_size - 1 */);
    if(config->cfg_outbuf_count < min_obufs) {
      // issue a warning unless the user asked for 0 to mean "minimum"
      if((config->cfg_outbuf_count > 0) && (Network::my_node_id == 0))
        log_gex.warning() << "outbuf count raised from requested "
                          << config->cfg_outbuf_count << " to required minimum "
                          << min_obufs
                          << " - if memory capacity issues result, reduce outbuf size "
                             "using -gex:obsize";
      config->cfg_outbuf_count = min_obufs;
    }

    // the gasnet UDP job spawner (amudprun) seems to buffer stdout, so make stderr the
    // default
    if(gex_wrapper_handle.conduit == GEX_WRAPPER_CONDUIT_UDP &&
       Config::logname == "stdout") {
      log_gex.warning() << "GASNet UDP job spawner could buffer stdout, so please set "
                           "-logfile to stderr or filename";
    }
  }

  // "attaches" to the network, if that is meaningful - attempts to
  //  bind/register/(pick your network-specific verb) the requested memory
  //  segments with the network
  void GASNetEXModule::attach(RuntimeImpl *runtime,
                              std::vector<NetworkSegment *> &segments)
  {
    // total up the size of all segments we'll try to fit into the gasnet
    //  segment
    size_t inseg_bytes = 0;
    for(std::vector<NetworkSegment *>::iterator it = segments.begin();
        it != segments.end(); ++it) {
      // must be asking for non-zero storage
      if((*it)->bytes == 0)
        continue;
      // must not already be assigned an address
      if((*it)->base != 0)
        continue;
      // must be host memory (for now at least)
      if((*it)->memtype != NetworkSegmentInfo::HostMem)
        continue;
      // must not be asking for ODR
      if(((*it)->flags & NetworkSegmentInfo::OptionFlags::OnDemandRegistration) != 0)
        continue;
      // TODO: consider alignment
      inseg_bytes += (*it)->bytes;
    }

    uintptr_t segbase = internal->attach(inseg_bytes);

    // for any segment that was pre-allocated, attempt to bind it
    for(NetworkSegment *seg : segments) {
      if(seg->base == nullptr)
        continue;
      // must not be asking for ODR
      if((seg->flags & NetworkSegmentInfo::OptionFlags::OnDemandRegistration) != 0)
        continue;

      gex_ep_index_t ep_index = 0;
      bool ok = internal->attempt_binding(seg->base, seg->bytes, seg->memtype,
                                          seg->memextra, &ep_index);
      if(ok) {
        GASNetEXRDMAInfo info;
        info.base = reinterpret_cast<uintptr_t>(seg->base);
        info.ep_index = ep_index;
        seg->add_rdma_info(this, &info, sizeof(info));
      }
    }

    // now assign the base to any segments we allocated
    uintptr_t offset = 0;
    for(std::vector<NetworkSegment *>::iterator it = segments.begin();
        it != segments.end(); ++it) {
      // must be asking for non-zero storage
      if((*it)->bytes == 0)
        continue;
      // must not already be assigned an address
      if((*it)->base != 0)
        continue;
      // must be host memory (for now at least)
      if((*it)->memtype != NetworkSegmentInfo::HostMem)
        continue;
      // TODO: consider alignment
      (*it)->base = reinterpret_cast<void *>(segbase + offset);
      GASNetEXRDMAInfo info;
      info.base = segbase + offset;
      info.ep_index = 0; // primordial endpoint is always #0
      (*it)->add_rdma_info(this, &info, sizeof(info));
      offset += (*it)->bytes;
    }

    // all done - publish our bindings (collective across all nodes)
    internal->publish_bindings();
  }

  void GASNetEXModule::create_memories(RuntimeImpl *runtime) {}

  // detaches from the network
  void GASNetEXModule::detach(RuntimeImpl *runtime,
                              std::vector<NetworkSegment *> &segments)
  {
    internal->detach();
  }

  // collective communication within this network
  void GASNetEXModule::barrier(void) { internal->barrier(); }

  //  static const int GASNET_COLL_FLAGS = GASNET_COLL_IN_MYSYNC | GASNET_COLL_OUT_MYSYNC
  //  | GASNET_COLL_LOCAL;

  void GASNetEXModule::broadcast(NodeID root, const void *val_in, void *val_out,
                                 size_t bytes)
  {
    internal->broadcast(root, val_in, val_out, bytes);
  }

  void GASNetEXModule::gather(NodeID root, const void *val_in, void *vals_out,
                              size_t bytes)
  {
    internal->gather(root, val_in, vals_out, bytes);
  }

  void GASNetEXModule::allgatherv(const char *val_in, size_t bytes,
                                  std::vector<char> &vals_out,
                                  std::vector<size_t> &lengths)
  {
    internal->allgatherv(val_in, bytes, vals_out, lengths);
  }

  void GASNetEXModule::sample_quiescence_state(QuiescenceState &state)
  {
    internal->sample_quiescence_state(state);
  }

  void GASNetEXModule::quiescence_allreduce_sum(const uint64_t *local_counts,
                                                uint64_t *total_counts, size_t count)
  {
    internal->quiescence_allreduce_sum(local_counts, total_counts, count);
  }

  // used to create a remote proxy for a memory
  MemoryImpl *GASNetEXModule::create_remote_memory(RuntimeImpl *runtime, Memory m,
                                                   size_t size, Memory::Kind kind,
                                                   const ByteArray &rdma_info)
  {
    assert(kind != Memory::GLOBAL_MEM);

    assert(rdma_info.size() == sizeof(GASNetEXRDMAInfo));
    GASNetEXRDMAInfo info;
    memcpy(&info, rdma_info.base(), sizeof(GASNetEXRDMAInfo));

    return new GASNetEXRemoteMemory(runtime, m, size, kind, info.base, info.ep_index);
  }

  IBMemory *GASNetEXModule::create_remote_ib_memory(RuntimeImpl *runtime, Memory m,
                                                    size_t size, Memory::Kind kind,
                                                    const ByteArray &rdma_info)
  {
    assert(rdma_info.size() == sizeof(GASNetEXRDMAInfo));
    GASNetEXRDMAInfo info;
    memcpy(&info, rdma_info.base(), sizeof(GASNetEXRDMAInfo));

    return new GASNetEXIBMemory(runtime, m, size, kind, info.base, info.ep_index);
  }

  ActiveMessageImpl *GASNetEXModule::create_active_message_impl(
      NodeID target, unsigned short msgid, size_t header_size, size_t max_payload_size,
      const void *src_payload_addr, size_t src_payload_lines,
      size_t src_payload_line_stride, void *storage_base, size_t storage_size)
  {
    // if checksums are enabled, we'll tack it on to the end of the header
    //  to avoid any alignment issues
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    assert(storage_size >= sizeof(GASNetEXMessageImpl));
    GASNetEXMessageImpl *impl = new(storage_base) GASNetEXMessageImpl(
        internal, target, msgid, header_size, max_payload_size, src_payload_addr,
        src_payload_lines, src_payload_line_stride, 0, 0);
    return impl;
  }

  ActiveMessageImpl *GASNetEXModule::create_active_message_impl(
      NodeID target, unsigned short msgid, size_t header_size, size_t max_payload_size,
      const LocalAddress &src_payload_addr, size_t src_payload_lines,
      size_t src_payload_line_stride, const RemoteAddress &dest_payload_addr,
      void *storage_base, size_t storage_size)
  {
    // if checksums are enabled, we'll tack it on to the end of the header
    //  to avoid any alignment issues
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    assert(storage_size >= sizeof(GASNetEXMessageImpl));
    // TODO: pass along the full LocalAddress so that we don't have to do
    //  range checks later
    char *src_ptr =
        (static_cast<char *>(src_payload_addr.segment->base) + src_payload_addr.offset);
    GASNetEXMessageImpl *impl = new(storage_base)
        GASNetEXMessageImpl(internal, target, msgid, header_size, max_payload_size,
                            src_ptr, src_payload_lines, src_payload_line_stride,
                            dest_payload_addr.ptr, dest_payload_addr.extra);
    return impl;
  }

  ActiveMessageImpl *GASNetEXModule::create_active_message_impl(
      NodeID target, unsigned short msgid, size_t header_size, size_t max_payload_size,
      const RemoteAddress &dest_payload_addr, void *storage_base, size_t storage_size)
  {
    // if checksums are enabled, we'll tack it on to the end of the header
    //  to avoid any alignment issues
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    assert(storage_size >= sizeof(GASNetEXMessageImpl));
    GASNetEXMessageImpl *impl = new(storage_base)
        GASNetEXMessageImpl(internal, target, msgid, header_size, max_payload_size, 0, 0,
                            0, dest_payload_addr.ptr, dest_payload_addr.extra);
    return impl;
  }

  ActiveMessageImpl *GASNetEXModule::create_active_message_impl(
      const NodeSet &targets, unsigned short msgid, size_t header_size,
      size_t max_payload_size, const void *src_payload_addr, size_t src_payload_lines,
      size_t src_payload_line_stride, void *storage_base, size_t storage_size)
  {
    // if checksums are enabled, we'll tack it on to the end of the header
    //  to avoid any alignment issues
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    assert(storage_size >= sizeof(GASNetEXMessageImpl));
    if(targets.size() == 1) {
      // optimization - if there's exactly 1 target, redirect to the unicast mode
      NodeID target = *(targets.begin());
      GASNetEXMessageImpl *impl = new(storage_base) GASNetEXMessageImpl(
          internal, target, msgid, header_size, max_payload_size, src_payload_addr,
          src_payload_lines, src_payload_line_stride, 0, 0);
      return impl;
    } else {
      // zero or 2+ targets - we'll make a temporary copy of the payload for now
      GASNetEXMessageImpl *impl = new(storage_base) GASNetEXMessageImpl(
          internal, targets, msgid, header_size, max_payload_size, src_payload_addr,
          src_payload_lines, src_payload_line_stride);
      return impl;
    }
  }

  // The Realm header travels in AM arguments: GASNet-EX allows 16 of them (the
  //  gex_AM_MaxArgs() of every conduit, and the size of the wrapper's argument
  //  arrays), and the first carries the message ID, so this is the most header -
  //  checksum included - that any message can have.
  static const size_t MAX_HEADER_BYTES = 15 * sizeof(gex_am_arg_t);
  // ActiveMessageHandlerReg holds every fragment header to this budget, so it must
  //  still fit once the checksum is added
  static_assert((MAX_FRAGMENT_HEADER_BYTES + sizeof(gex_am_arg_t)) <= MAX_HEADER_BYTES,
                "MAX_FRAGMENT_HEADER_BYTES does not fit in GASNet-EX's AM arguments");

  size_t GASNetEXModule::recommended_max_payload(NodeID target, bool with_congestion,
                                                 size_t header_size)
  {
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    // a header that does not fit leaves room for no payload at all (and asking
    //  GASNet about it would exceed gex_AM_MaxArgs())
    if(header_size > MAX_HEADER_BYTES)
      return 0;

    return internal->recommended_max_payload(target, 0 /*ep_index*/, with_congestion,
                                             header_size, 0 /*no dest_ptr*/);
  }

  size_t GASNetEXModule::recommended_max_payload(const NodeSet &targets,
                                                 bool with_congestion, size_t header_size)
  {
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    if(targets.size() == 1) {
      // optimization - if there's exactly 1 target, redirect to the unicast mode
      NodeID target = *(targets.begin());
      return internal->recommended_max_payload(target, 0 /*ep_index*/, with_congestion,
                                               header_size, 0 /*no dest_ptr*/);
    } else {
      // ask without specifying a target - gets conservative answer
      return internal->recommended_max_payload(with_congestion, header_size);
    }
  }

  size_t GASNetEXModule::recommended_max_payload(NodeID target,
                                                 const RemoteAddress &dest_payload_addr,
                                                 bool with_congestion, size_t header_size)
  {
    if(config->cfg_do_checksums)
      header_size =
          roundup_pow2(header_size + sizeof(gex_am_arg_t), sizeof(gex_am_arg_t));

    return internal->recommended_max_payload(target, dest_payload_addr.extra,
                                             with_congestion, header_size,
                                             dest_payload_addr.ptr);
  }

  size_t GASNetEXModule::recommended_max_payload(NodeID target, const void *data,
                                                 size_t bytes_per_line, size_t lines,
                                                 size_t line_stride, bool with_congestion,
                                                 size_t header_size)
  {
    return internal->recommended_max_payload(target, 0 /*ep_index*/, data, bytes_per_line,
                                             lines, line_stride, with_congestion,
                                             header_size, 0 /*no dest_ptr*/);
  }

  size_t GASNetEXModule::recommended_max_payload(const NodeSet &targets, const void *data,
                                                 size_t bytes_per_line, size_t lines,
                                                 size_t line_stride, bool with_congestion,
                                                 size_t header_size)
  {
    if(targets.size() == 1) {
      // optimization - if there's exactly 1 target, redirect to the unicast mode
      NodeID target = *(targets.begin());
      return internal->recommended_max_payload(
          target, 0 /*ep_index*/, data, bytes_per_line, lines, line_stride,
          with_congestion, header_size, 0 /*no dest_ptr*/);
    } else {
      // ask without specifying a target - gets conservative answer
      return internal->recommended_max_payload(with_congestion, header_size);
    }
  }

  size_t GASNetEXModule::recommended_max_payload(NodeID target,
                                                 const LocalAddress &src_payload_addr,
                                                 size_t bytes_per_line, size_t lines,
                                                 size_t line_stride,
                                                 const RemoteAddress &dest_payload_addr,
                                                 bool with_congestion, size_t header_size)
  {
    char *data =
        static_cast<char *>(src_payload_addr.segment->base) + src_payload_addr.offset;
    return internal->recommended_max_payload(
        target, dest_payload_addr.extra, data, bytes_per_line, lines, line_stride,
        with_congestion, header_size, dest_payload_addr.ptr);
  }

  size_t GASNetEXModule::max_payload_size(size_t header_size,
                                          const void *src_payload_addr)
  {
    // without a RemoteAddress destination, GASNet-EX always uses Medium
    //  messages regardless of whether the source is in a registered segment
    //  (Long messages require a dest_payload_addr)
    // this is 0 if the header itself is too large for the AM arguments, which
    //  ActiveMessage reports by name when it needs to fragment such a message
    (void)src_payload_addr;
    return recommended_max_payload(Network::my_node_id, false /*with_congestion*/,
                                   header_size);
  }

}; // namespace Realm
