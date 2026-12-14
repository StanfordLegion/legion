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

#include "realm/cuda/cuda_internal.h"
#include "realm/cuda/cuda_module.h"
#include "realm/cuda/cuda_access.h"
#include "realm/cuda/cuda_memcpy.h"
#include "realm/realm_assert.h"

#include <cstring>

namespace Realm {

  extern Logger log_xd;

  namespace Cuda {

    extern Logger log_gpu;
    extern Logger log_stream;
    extern Logger log_gpudma;
    Logger log_reduc_gpu("reduc_gpu");

    namespace ThreadLocal {
      extern thread_local GPUStream *current_gpu_stream;
    }

    typedef int (*PFN_cudaLaunchKernel)(const void *func, dim3 gridDim, dim3 blockDim,
                                        void **args, size_t sharedMem, CUstream stream);
    typedef int (*PFN_cudaGetFuncBySymbol)(void *functionPtr, const void *symbolPtr);

    ////////////////////////////////////////////////////////////////////////
    //
    // class CudaDeviceMemoryInfo

    CudaDeviceMemoryInfo::CudaDeviceMemoryInfo(CUcontext _context)
      : context(_context)
      , gpu(0)
    {
      // see if we can match this context to one of our GPU objects - handle
      //  the case where the cuda module didn't load though
      CudaModule *mod = get_runtime()->get_module<CudaModule>("cuda");
      if(mod) {
        for(std::vector<GPU *>::const_iterator it = mod->gpus.begin();
            it != mod->gpus.end(); ++it)
          if((*it)->context == _context) {
            gpu = *it;
            break;
          }
      }
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class MemSpecificCudaArray
    //

    MemSpecificCudaArray::MemSpecificCudaArray(CUarray _array)
      : array(_array)
    {}

    MemSpecificCudaArray::~MemSpecificCudaArray() { assert(array == 0); }

    ////////////////////////////////////////////////////////////////////////
    //
    // class AddressInfoCudaArray

    int AddressInfoCudaArray::set_rect(const RegionInstanceImpl *inst,
                                       const InstanceLayoutPieceBase *piece,
                                       size_t field_size, size_t field_offset, int ndims,
                                       const int64_t lo[/*ndims*/],
                                       const int64_t hi[/*ndims*/],
                                       const int order[/*ndims*/])
    {
      assert(ndims <= 3);
      const MemSpecificCudaArray *ms =
          inst->metadata.find_mem_specific<MemSpecificCudaArray>();
      assert(ms);
      array = ms->array;
      dim = ndims;
      pos[0] = (ndims >= 1) ? lo[0] * field_size : 0; // x is measured in bytes
      pos[1] = (ndims >= 2) ? lo[1] : 0;
      pos[2] = (ndims >= 3) ? lo[2] : 0;
      width_in_bytes = field_size;
      height = 1;
      depth = 1;
      // can only handle non-trivial dimensions in ascending order
      int ok_dims = 0;
      int prev_dim = -1;
      while(ok_dims < ndims) {
        int di = order[ok_dims];
        if(hi[di] != lo[di]) {
          if(di <= prev_dim)
            break;
          prev_dim = di;
          switch(di) {
          case 0:
            width_in_bytes *= (hi[0] - lo[0] + 1);
            break;
          case 1:
            height = hi[1] - lo[1] + 1;
            break;
          case 2:
            depth = hi[2] - lo[2] + 1;
            break;
          default:
            assert(0);
          }
        }
        ok_dims++;
      }

      return ok_dims;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUXferDes

    static GPU *mem_to_gpu(const MemoryImpl *mem)
    {
      // see if it has CudaDeviceMemoryInfo with a valid gpu
      const CudaDeviceMemoryInfo *cdm = mem->find_module_specific<CudaDeviceMemoryInfo>();
      if(cdm && cdm->gpu) {
        return cdm->gpu;
      }

      // not a gpu-associated memory
      return nullptr;
    }

    GPUXferDes::GPUXferDes(uintptr_t _dma_op, Channel *_channel, NodeID _launch_node,
                           XferDesID _guid,
                           const std::vector<XferDesPortInfo> &inputs_info,
                           const std::vector<XferDesPortInfo> &outputs_info,
                           int _priority)
      : XferDes(_dma_op, _channel, _launch_node, _guid, inputs_info, outputs_info,
                _priority, 0, 0)
    {
      kind = XFER_GPU_IN_FB; // TODO: is this needed at all?

      src_gpus.resize(inputs_info.size(), 0);
      for(size_t i = 0; i < input_ports.size(); i++) {
        src_gpus[i] = mem_to_gpu(input_ports[i].mem);
        // sanity-check
        if(input_ports[i].mem->kind == MemoryImpl::MKIND_GPUFB)
          assert(src_gpus[i]);
      }

      dst_gpus.resize(outputs_info.size(), 0);
      dst_is_ipc.resize(outputs_info.size(), false);
      for(size_t i = 0; i < output_ports.size(); i++) {
        dst_gpus[i] = mem_to_gpu(output_ports[i].mem);
        if(output_ports[i].mem->kind == MemoryImpl::MKIND_GPUFB) {
          // sanity-check
          assert(dst_gpus[i]);
        } else {
          // assume a memory owned by another node is ipc
          if(NodeID(ID(output_ports[i].mem->me).memory_owner_node()) !=
             Network::my_node_id)
            dst_is_ipc[i] = true;
        }
      }
    }

    long GPUXferDes::get_requests(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    static GPUStream *select_stream(GPU *dst, GPU *src, GPU *channel_gpu,
                                    const GPU::CudaIpcMapping *dst_mapping,
                                    MemoryImpl *src_mem, MemoryImpl *dst_mem)
    {
      assert(channel_gpu != nullptr);
      // Assume the channel_gpu is always available and will fill in the role for when src
      // or dst is null.  This could be the case if the src/dst mem is pageable and we
      // have pageable access
      if(src == nullptr) {
        src = channel_gpu;
      }
      if(dst == nullptr) {
        dst = channel_gpu;
      }

      // IPC copy
      if(dst_mapping != nullptr) {
        return dst_mapping->stream_pool->get_next_stream();
      }

      const bool src_gpu_mem = src->is_accessible_gpu_mem(src_mem);
      const bool dst_gpu_mem = src->is_accessible_gpu_mem(dst_mem);
      if(src_gpu_mem && dst_gpu_mem) {
        // Intra-GPU copy
        if(src == dst) {
          return src->get_next_d2d_stream();
        }
        // P2P copy
        return src->get_next_p2p_stream(dst->info->index);
      }
      // D2H copy
      if(src_gpu_mem) {
        return src->get_next_d2h_stream();
      }
      // H2D or H2H copy.  We use the destination gpu here instead, since it does not
      // matter what GPU actually accesses the host memory, as we want to minimize any
      // peer traffic that might occur
      return dst->get_next_h2d_stream();
    }

    static void get_nonaffine_strides(size_t &pitch, size_t &height,
                                      AddressInfoCudaArray &ainfo, AddressListCursor &alc,
                                      size_t bytes)
    {
      bool shape_ok = false;
      pitch = 1;  // Set a default for pitch and height
      height = 1; // Don't set these to zero, as the driver will patch a pitch that may be
                  // non-sensical
      if(ainfo.dim <= 2) {
        if((alc.get_dim() == 1) || (alc.remaining(0) >= bytes)) {
          // contiguous input range
          pitch = ainfo.width_in_bytes;
          height = ainfo.height;
          alc.advance(0, bytes);
        } else {
          // width has to match
          assert(alc.remaining(0) == ainfo.width_in_bytes);
          assert(alc.remaining(1) >= ainfo.height);
          pitch = alc.get_stride(1);
          height = ainfo.height;
          alc.advance(1, ainfo.height);
        }
        shape_ok = true;
      } else {
        if((alc.get_dim() == 1) || (alc.remaining(0) >= bytes)) {
          // contiguous input range
          pitch = ainfo.width_in_bytes;
          height = ainfo.height;
          alc.advance(0, bytes);
          shape_ok = true;
        } else {
          // if it's not contiguous, width must be exactly what
          // we need for either 1 or 2 leading dimensions
          if(alc.remaining(0) == ainfo.width_in_bytes) {
            if((alc.get_dim() == 2) ||
               (alc.remaining(1) >= (ainfo.height * ainfo.depth))) {
              // input dim 1 covers output 1 and 2
              pitch = alc.get_stride(1);
              height = ainfo.height;
              alc.advance(1, (ainfo.height * ainfo.depth));
              shape_ok = true;
            } else {
              // for a full 3 dimensions, we need need dim 1 to
              // match exactly AND the stride for dim 2 has to
              // be a multiple of dim 1's stride due to
              // cuMemcpy3D restrictions
              if((alc.remaining(1) == ainfo.height) && (alc.get_dim() >= 3) &&
                 (alc.remaining(2) >= ainfo.depth) &&
                 ((alc.get_stride(2) % alc.get_stride(1)) == 0)) {
                pitch = alc.get_stride(1);
                height = (alc.get_stride(2) / alc.get_stride(1));
                alc.advance(2, ainfo.depth);
                shape_ok = true;
              }
            }
          } else {
            if((alc.remaining(0) == (ainfo.width_in_bytes * ainfo.height)) &&
               (alc.remaining(1) >= ainfo.depth) &&
               ((alc.get_stride(1) % ainfo.width_in_bytes) == 0)) {
              pitch = ainfo.width_in_bytes;
              height = (alc.get_stride(1) / ainfo.width_in_bytes);
              alc.advance(1, ainfo.depth);
              shape_ok = true;
            }
          }
        }
      }
      if(!shape_ok) {
        log_gpudma.fatal() << "array copy shape mismatch: alc=" << alc
                           << " ainfo=" << ainfo.width_in_bytes << "x" << ainfo.height
                           << "x" << ainfo.depth;
        abort();
      }
    }

    static bool needs_transpose(size_t in_lstride, size_t in_pstride, size_t out_lstride,
                                size_t out_pstride)
    {
      return in_lstride > in_pstride || out_lstride > out_pstride;
    }

    static size_t calculate_type_alignment(size_t v)
    {
      // We don't need a full log2 here
      for(size_t a = 16; a > 1; a >>= 1) {
        if((v & (a - 1)) == 0)
          return a;
      }
      return 1; // Unfortunately this can only be byte aligned :(
    }

    size_t GPUXferDes::read_address_entry(AffineCopyInfo<3> &copy_infos,
                                          size_t &min_align,
                                          MemcpyTransposeInfo<size_t> &transpose_info,
                                          AddressListCursor &src_cur, uintptr_t in_base,
                                          AddressListCursor &dst_cur, uintptr_t out_base,
                                          size_t bytes_left, size_t max_xfer_fields,
                                          size_t &fields_total)
    {
      AffineCopyPair<3> &copy_info = copy_infos.subrects[copy_infos.num_rects++];

      using std::max;
      using std::min;

      // ---------------------------------------------------------------------------
      // helpers
      // ---------------------------------------------------------------------------

      const auto attach_fields = [&](AddressListCursor &c, AffineSubRect<3> &subr) {
        if(c.field_block()) {
          subr.num_fields = min(max_xfer_fields, c.remaining_fields());
          subr.fields = c.fields_data();
          fields_total = max(fields_total, subr.num_fields);
        }
      };

      size_t icount = src_cur.remaining(0);
      size_t ocount = dst_cur.remaining(0);

      const uintptr_t in_offset = src_cur.get_offset();
      const uintptr_t out_offset = dst_cur.get_offset();

      int in_dim = src_cur.get_dim();
      int out_dim = dst_cur.get_dim();

      const size_t contig_bytes = min({icount, ocount, bytes_left});

      // After we know the volume of the rectangle, decide how many
      // fields we can really move without exceeding bytes_left and
      // update both sub-rects’ num_fields accordingly.
      //
      // The lambda returns the final field‐count so callers can pass
      // it straight to `AddressListCursor::advance`.
      const auto final_field_count = [&](size_t rect_volume, size_t left_bytes, size_t ic,
                                         size_t oc) -> size_t {
        size_t rect_fields =
            max<size_t>(1, max(copy_info.src.num_fields, copy_info.dst.num_fields));

        // TODO(apryakhin:): Use left_bytes
        size_t left = bytes_left;

        if(src_cur.field_block()) {
          left = min(left, src_cur.partial
                               ? ic
                               : ic * max(size_t(1), ic * copy_info.src.num_fields));
        } else {
          left = min(left, ic);
        }

        if(dst_cur.field_block()) {
          left = min(left, dst_cur.partial
                               ? oc
                               : oc * max(size_t(1), oc * copy_info.dst.num_fields));
        } else {
          left = min(left, oc);
        }

        size_t max_by_bytes = (rect_volume == 0) ? 0 : (left / rect_volume);
        rect_fields = max(size_t(1), min(rect_fields, max_by_bytes));

        if(copy_info.src.num_fields) {
          copy_info.src.num_fields = min(copy_info.src.num_fields, rect_fields);
        }

        if(copy_info.dst.num_fields) {
          copy_info.dst.num_fields = min(copy_info.dst.num_fields, rect_fields);
        }

        return rect_fields;
      };

      auto advance = [&](AddressListCursor &c, int dim, size_t amount, size_t scale,
                         size_t fields) {
        if(c.field_block())
          c.advance(dim, amount * scale, fields);
        else
          c.advance(dim, amount * scale * fields);
      };

      log_gpudma.info() << "IN: " << in_dim << ' ' << icount << ' ' << in_offset << ' '
                        << contig_bytes;
      log_gpudma.info() << "OUT: " << out_dim << ' ' << ocount << ' ' << out_offset << ' '
                        << contig_bytes << " left:" << bytes_left;

      assert(in_dim > 0 && out_dim > 0);

      copy_info.src.addr = in_base + in_offset;
      copy_info.dst.addr = out_base + out_offset;
      copy_info.extents[1] = 1;
      copy_info.extents[2] = 1;

      min_align = min(min_align, calculate_type_alignment(copy_info.src.addr));
      min_align = min(min_align, calculate_type_alignment(copy_info.dst.addr));
      min_align = min(min_align, calculate_type_alignment(contig_bytes));

      attach_fields(src_cur, copy_info.src);
      attach_fields(dst_cur, copy_info.dst);

      if(src_cur.field_block() && dst_cur.field_block()) {
        copy_info.src.field_stride = src_cur.addrlist->full_field_bytes();
        copy_info.dst.field_stride = dst_cur.addrlist->full_field_bytes();
      } else if(src_cur.field_block()) {
        copy_info.src.field_stride = copy_info.dst.field_stride =
            src_cur.addrlist->full_field_bytes();
      } else if(dst_cur.field_block()) {
        copy_info.dst.field_stride = copy_info.src.field_stride =
            dst_cur.addrlist->full_field_bytes();
      }

      // ---------------------------------------------------------------------------
      // fast path – pure 1‑D
      // ---------------------------------------------------------------------------
      if((contig_bytes == bytes_left) || ((contig_bytes == icount) && (in_dim == 1)) ||
         ((contig_bytes == ocount) && (out_dim == 1))) {
        copy_info.extents[0] = contig_bytes;
        copy_info.src.strides[0] = contig_bytes;
        copy_info.dst.strides[0] = contig_bytes;
        copy_info.volume = contig_bytes;

        fields_total = final_field_count(copy_info.src.field_stride, copy_info.volume,
                                         icount, ocount);
        advance(src_cur, 0, contig_bytes, 1, fields_total);
        advance(dst_cur, 0, contig_bytes, 1, fields_total);
        return contig_bytes * fields_total;
      }

      // ---------------------------------------------------------------------------
      // grow to 2‑D  (id/od == sub‑dimension chosen for “lines")
      // ---------------------------------------------------------------------------
      int id;
      size_t iscale;
      uintptr_t in_lstride;
      if(contig_bytes < icount) {
        // second input dim comes from splitting first
        id = 0;
        in_lstride = contig_bytes;
        size_t ilines = icount / contig_bytes;
        if((ilines * contig_bytes) != icount)
          in_dim = 1; // leftover means we can't go beyond this
        icount = ilines;
        iscale = contig_bytes;
      } else {
        assert(in_dim > 1);
        id = 1;
        icount = src_cur.remaining(id);
        in_lstride = src_cur.get_stride(id);
        iscale = 1;
      }

      int od;
      size_t oscale;
      uintptr_t out_lstride;
      if(contig_bytes < ocount) {
        // second output dim comes from splitting first
        od = 0;
        out_lstride = contig_bytes;
        size_t olines = ocount / contig_bytes;
        if((olines * contig_bytes) != ocount)
          out_dim = 1; // leftover means we can't go beyond this
        ocount = olines;
        oscale = contig_bytes;
      } else {
        assert(out_dim > 1);
        od = 1;
        ocount = dst_cur.remaining(od);
        out_lstride = dst_cur.get_stride(od);
        oscale = 1;
      }

      const size_t lines = min(min(icount, ocount), bytes_left / contig_bytes);

      min_align = min(min_align, calculate_type_alignment(in_lstride));
      min_align = min(min_align, calculate_type_alignment(out_lstride));

      if(((contig_bytes * lines) == bytes_left) ||
         ((lines == icount) && (id == in_dim - 1)) ||
         ((lines == ocount) && (od == out_dim - 1))) {
        copy_info.src.strides[0] = in_lstride;
        copy_info.src.strides[1] = lines;
        copy_info.dst.strides[0] = out_lstride;
        copy_info.dst.strides[1] = lines;
        copy_info.extents[0] = contig_bytes;
        copy_info.extents[1] = lines;
        copy_info.volume = lines * contig_bytes;

        fields_total = final_field_count(copy_info.src.field_stride, copy_info.volume,
                                         in_lstride * icount, ocount * out_lstride);
        advance(src_cur, id, lines, iscale, fields_total);
        advance(dst_cur, od, lines, oscale, fields_total);
        return copy_info.volume * fields_total;
      }

      // ---------------------------------------------------------------------------
      // need full 3‑D or transpose
      // ---------------------------------------------------------------------------
      uintptr_t in_pstride;
      if(lines < icount) {
        // third input dim comes from splitting current
        in_pstride = in_lstride * lines;
        size_t iplanes = icount / lines;
        // check for leftovers here if we go beyond 3D!
        icount = iplanes;
        iscale *= lines;
      } else {
        id++;
        assert(in_dim > id);
        icount = src_cur.remaining(id);
        in_pstride = src_cur.get_stride(id);
        iscale = 1;
      }

      uintptr_t out_pstride;
      if(lines < ocount) {
        // third output dim comes from splitting current
        out_pstride = out_lstride * lines;
        size_t oplanes = ocount / lines;
        // check for leftovers here if we go beyond 3D!
        ocount = oplanes;
        oscale *= lines;
      } else {
        od++;
        assert(out_dim > od);
        ocount = dst_cur.remaining(od);
        out_pstride = dst_cur.get_stride(od);
        oscale = 1;
      }

      const size_t planes =
          min(min(icount, ocount), (bytes_left / (contig_bytes * lines)));
      const bool do_transpose = (in_lstride > in_pstride) || (out_lstride > out_pstride);

      if(do_transpose) {
        // The transpose kernel works in elements of min_align bytes and divides every
        // stride by that size, so the plane strides must be multiples of it too.  (A
        // batched rectangle records its plane stride as a number of lines instead.)
        // For example, reading an array of 6-byte structures across its elements gives
        // a plane stride of 6 bytes, while the field, the addresses and the line
        // strides may all be multiples of 4.
        min_align = min(min_align, calculate_type_alignment(in_pstride));
        min_align = min(min_align, calculate_type_alignment(out_pstride));

        transpose_info.src = in_base + in_offset;
        transpose_info.dst = out_base + out_offset;
        transpose_info.src_strides[0] = in_lstride;
        transpose_info.src_strides[1] = in_pstride;
        transpose_info.dst_strides[0] = out_lstride;
        transpose_info.dst_strides[1] = out_pstride;
        transpose_info.extents[0] = contig_bytes;
        transpose_info.extents[1] = lines;
        transpose_info.extents[2] = planes;
        copy_infos.num_rects--;
      } else {
        copy_info.src.strides[0] = in_lstride;
        copy_info.src.strides[1] = in_pstride / in_lstride;
        copy_info.dst.strides[0] = out_lstride;
        copy_info.dst.strides[1] = out_pstride / out_lstride;
        copy_info.extents[0] = contig_bytes;
        copy_info.extents[1] = lines;
        copy_info.extents[2] = planes;
        copy_info.volume = planes * lines * contig_bytes;
      }

      fields_total =
          final_field_count(copy_info.src.field_stride, planes * lines * contig_bytes,
                            in_pstride * icount, ocount * out_pstride);

      advance(src_cur, id, planes, iscale, fields_total);
      advance(dst_cur, od, planes, oscale, fields_total);
      return contig_bytes * lines * planes * fields_total;
    }

    bool GPU::is_accessible_host_mem(const MemoryImpl *mem) const
    {
      assert(mem != nullptr);

      if(info->pageable_access_supported && (module->config->cfg_pageable_access != 0)) {
        // System that support full unified memory access may access any host accessible
        // memory, so exclude all memories that are not host accessible.  This assumes
        // that the memory given is somehow accessible by the current node
        switch(mem->get_kind()) {
        case Memory::GPU_DYNAMIC_MEM:
        case Memory::GPU_FB_MEM:
          return false;
        default:
          break;
        }
        return true;
      }

      return pinned_sysmems.count(mem->me) > 0;
    }

    bool GPU::is_accessible_gpu_mem(const MemoryImpl *mem) const
    {
      assert(mem != nullptr);

      switch(mem->get_kind()) {
      case Memory::GPU_DYNAMIC_MEM:
      case Memory::GPU_FB_MEM:
      {
        const CudaDeviceMemoryInfo *mem_info =
            mem->find_module_specific<CudaDeviceMemoryInfo>();
        return (mem_info != nullptr) &&
               ((mem_info->gpu == this) ||
                (info->peers.find(mem_info->gpu->info->index) != info->peers.end()));
      }
      default:
        break;
      }
      return false;
    }

    bool GPUXferDes::progress_xd(GPUChannel *channel, TimeLimit work_until)
    {
      ReadSequenceCache rseqcache(this, 2 << 20);
      WriteSequenceCache wseqcache(this, 2 << 20);
      GPUStream *stream = 0;
      size_t total_bytes = 0;

      AffineCopyInfo<3> copy_infos;
      CUDA_MEMCPY3D cuda_copy;
      MemcpyTransposeInfo<size_t> transpose_copy;

      memset(&cuda_copy, 0, sizeof(cuda_copy));
      memset(&transpose_copy, 0, sizeof(transpose_copy));
      memset(&copy_infos, 0, sizeof(copy_infos));

      // The general algorithm here can be described in three loops:
      // 1) Outer loop - iterates over all the addresses for each request.  This
      // typically corresponds to each rectangle in an index space transfer. 2) Batch
      // loop - Map the address list that can be a mix of different rectangle sizes to a
      // batch of copies that can be pushed in a single launch (either kernel or
      // cuMemcpy call)
      //   2.a) At this point advancing the address list commits us to submitting the
      //   copy in #3, thus flow control happens here.
      // 3) Copy loop  - Based on the batch, descide the best copy to push.

      // 1) Outer loop - iterate over all the addresses for each request
      while(true) {
        XferPort *in_port = nullptr, *out_port = nullptr;
        size_t in_span_start = 0, out_span_start = 0;
        GPU *in_gpu = 0, *out_gpu = 0;
        const GPU::CudaIpcMapping *out_mapping = 0;
        uintptr_t in_base = 0, out_base = 0;
        bool out_is_ipc = false;
        bool needs_kernel_copy = false;

        const InstanceLayoutPieceBase *in_nonaffine, *out_nonaffine;

        if(((total_bytes >= min_xfer_size) && work_until.is_expired()) ||
           (total_bytes >= max_xfer_size)) {
          log_gpudma.info() << "Flow control hit, copied " << total_bytes
                            << " max_xfer_size:" << max_xfer_size
                            << " min_xfer_size:" << min_xfer_size << " xd=" << std::hex
                            << guid << std::dec;
          break;
        }

        const size_t max_bytes =
            get_addresses(min_xfer_size, &rseqcache, in_nonaffine, out_nonaffine);

        if(max_bytes == 0) {
          break;
        }

        if(input_control.current_io_port >= 0) {
          in_port = &input_ports[input_control.current_io_port];
          in_span_start = in_port->local_bytes_total;
          in_gpu = src_gpus[input_control.current_io_port];
          if(in_gpu == nullptr) {
            in_gpu = channel->get_gpu();
          }
        }
        if(output_control.current_io_port >= 0) {
          out_port = &output_ports[output_control.current_io_port];
          out_span_start = out_port->local_bytes_total;
          out_gpu = dst_gpus[output_control.current_io_port];
          if(out_gpu == nullptr) {
            out_gpu = channel->get_gpu();
          }
          out_is_ipc = dst_is_ipc[output_control.current_io_port];
        }

        // We need a kernel copy if this is a H2H copy, as CUDA forces the calling
        // thread to perform H2H copies synchronously with cuMemcpyAsync.  We have
        // decided that the GPU is the best one to do this (either via a faster
        // inter-connect than one CPU thread can saturate or the fact it can be done
        // asynchronously)
        needs_kernel_copy =
            (in_port != nullptr) && (in_gpu->is_accessible_host_mem(in_port->mem)) &&
            (out_port != nullptr) && (out_gpu->is_accessible_host_mem(out_port->mem));

        if(in_port == 0 || out_port == 0) {
          if(in_port) {
            in_port->addrcursor.skip_bytes(max_bytes);
            rseqcache.add_span(input_control.current_io_port, in_span_start, max_bytes);
          } else if(out_port) {
            out_port->addrcursor.skip_bytes(max_bytes);
          } else {
            wseqcache.add_span(output_control.current_io_port, out_span_start, max_bytes);
          }
          // No in- or out- port here, so skip these bytes and move on to the next!
          continue;
        }

        assert(in_port && out_port);
        if(!in_nonaffine) {
          in_base = reinterpret_cast<uintptr_t>(in_port->mem->get_direct_ptr(0, 0));
        }

        if(!out_nonaffine) {
          if(out_is_ipc) {
            out_mapping = in_gpu->find_ipc_mapping(out_port->mem->me);
            assert(out_mapping);
            out_base = out_mapping->local_base;
          } else {
            out_base = reinterpret_cast<uintptr_t>(out_port->mem->get_direct_ptr(0, 0));
          }
        }

        stream = select_stream(out_gpu, in_gpu, channel->get_gpu(), out_mapping,
                               in_port->mem, out_port->mem);
        assert(stream != NULL);

        AutoGPUContext agc(stream->get_gpu());
        size_t copy_info_total = 0;
        size_t min_align = 16; // Hope for the highest type alignment we can get, 16 bytes
        copy_infos.num_rects = 0;
        size_t bytes_left = std::min(max_xfer_size - total_bytes, max_bytes);

        if(cuda_copy.WidthInBytes != 0) {
          memset(&cuda_copy, 0, sizeof(cuda_copy));
        }
        if(transpose_copy.src != 0) {
          memset(&transpose_copy, 0, sizeof(transpose_copy));
        }

        bool needs_fast_multifield = false;
        size_t fields_total = 1;

        // 2) Batch loop - Collect all the rectangles for this inport/outport pair by
        // iterating the address list cursor for each and figure out what copy we can do
        // that best fits the layout of the source and destinations
        while(bytes_left > 0 && copy_infos.num_rects < AffineCopyInfo<3>::MAX_NUM_RECTS &&
              !needs_fast_multifield) {
          AddressListCursor &src_cur = in_port->addrcursor;
          AddressListCursor &dst_cur = out_port->addrcursor;

          if(!in_nonaffine && !out_nonaffine) {
            // log_gpudma.info() << "Affine -> Affine";
            //  limit transfer size for host<->device copies
            //  this is because CUDA stages these copies through a staging buffer and is
            //  a blocking call. Thus to limit the amount of time spent within the cuda
            //  driver and to allow us to time out early if needed, split these larger
            //  copies into smaller ones ourselves
            if(!in_gpu || (!out_gpu && !out_is_ipc)) {
              bytes_left = std::min(bytes_left, (size_t)(4U << 20U));
            }

            size_t bytes_to_copy = 0;
            bytes_to_copy = read_address_entry(copy_infos, min_align, transpose_copy,
                                               src_cur, in_base, dst_cur, out_base,
                                               bytes_left, max_xfer_fields, fields_total);

            // Either src or dst can't be accessed with a kernel, so just break out and
            // perform a standard cuMemcpy
            if(transpose_copy.extents[0] != 0 || (in_gpu == NULL) ||
               !in_gpu->can_access_peer(out_gpu)) {
              break;
            }

            log_gpudma.info() << "\tAdded " << bytes_to_copy
                              << " Bytes left= " << (bytes_left - bytes_to_copy)
                              << " xd=" << std::hex << guid << std::dec;

            assert(bytes_to_copy <= bytes_left);
            copy_info_total += bytes_to_copy;
            bytes_left -= bytes_to_copy;

            if(src_cur.field_block() || dst_cur.field_block()) {
              needs_fast_multifield = true;
              break;
            }
          } else { // Non-affine transfers
            AddressInfoCudaArray ainfo;

            if(in_nonaffine) {
              assert(!out_nonaffine);
              /// log_gpudma.info() << "Array -> Affine";
              size_t bytes = in_port->iter->step_custom(bytes_left, ainfo, false);
              if(bytes == 0)
                break; // flow control or end of array
              cuda_copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
              cuda_copy.srcArray = ainfo.array;
              cuda_copy.srcXInBytes = ainfo.pos[0];
              cuda_copy.srcY = ainfo.pos[1];
              cuda_copy.srcZ = ainfo.pos[2];
              cuda_copy.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
              cuda_copy.dstDevice =
                  static_cast<CUdeviceptr>(out_base + dst_cur.get_offset());
              get_nonaffine_strides(cuda_copy.dstPitch, cuda_copy.dstHeight, ainfo,
                                    dst_cur, bytes);
            } else {
              assert(!in_nonaffine);
              log_gpudma.info() << "Affine -> Array";
              size_t bytes = out_port->iter->step_custom(bytes_left, ainfo, false);
              if(bytes == 0)
                break; // flow control or end of array
              cuda_copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
              cuda_copy.dstArray = ainfo.array;
              cuda_copy.dstXInBytes = ainfo.pos[0];
              cuda_copy.dstY = ainfo.pos[1];
              cuda_copy.dstZ = ainfo.pos[2];
              cuda_copy.srcMemoryType = CU_MEMORYTYPE_UNIFIED;
              cuda_copy.srcDevice =
                  static_cast<CUdeviceptr>(in_base + src_cur.get_offset());
              get_nonaffine_strides(cuda_copy.srcPitch, cuda_copy.srcHeight, ainfo,
                                    src_cur, bytes);
            }
            cuda_copy.WidthInBytes = ainfo.width_in_bytes;
            cuda_copy.Height = ainfo.height;
            cuda_copy.Depth = ainfo.depth;
            assert(bytes_left >=
                   cuda_copy.WidthInBytes * cuda_copy.Height * cuda_copy.Depth);
            bytes_left -= cuda_copy.WidthInBytes * cuda_copy.Height * cuda_copy.Depth;
            break; // TODO: buffer these non-affine transfers
          }
        }
        // 3) Copy loop - Actually perform the copies enumerated earlier and track their
        // completion This logic will determine which path was ultimately chosen based
        // on the enumeration logic and should only be one launch API call, regardless
        // of the size of the batch.  These copies *must* be submitted and cannot be
        // interrupted, as we've already updated the addresslistcursor and committed to
        // submitting them
        size_t bytes_to_fence = 0;
        if(cuda_copy.WidthInBytes != 0) {
          // First the non-affine copies
          const size_t bytes =
              cuda_copy.WidthInBytes * cuda_copy.Height * cuda_copy.Depth;
          CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpy3DAsync)(&cuda_copy, stream->get_stream()));
          bytes_to_fence += bytes;
        }

        // The transpose kernel takes rows of up to CUDA_MAX_FIELD_BYTES, and only as many
        // elements of min_align bytes as fit across one of its tiles.  Anything else
        // goes through the 2D copies below.
        if(in_gpu && in_gpu->can_access_peer(out_gpu) && transpose_copy.extents[0] != 0 &&
           transpose_copy.extents[0] <= CUDA_MAX_FIELD_BYTES &&
           stream->get_gpu()->transpose_kernel_fits(transpose_copy.extents[0],
                                                    min_align)) {
          stream->get_gpu()->launch_transpose_kernel(transpose_copy, min_align, stream);
          bytes_to_fence += transpose_copy.extents[0] * transpose_copy.extents[1] *
                            transpose_copy.extents[2];
        } else if(transpose_copy.extents[0] != 0) {
          CUDA_MEMCPY2D d2_copy_info;
          memset(&d2_copy_info, 0, sizeof(d2_copy_info));
          d2_copy_info.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
          d2_copy_info.srcMemoryType = CU_MEMORYTYPE_UNIFIED;
          d2_copy_info.srcPitch = transpose_copy.src_strides[0];
          d2_copy_info.dstPitch = transpose_copy.dst_strides[0];
          d2_copy_info.WidthInBytes = transpose_copy.extents[0];
          d2_copy_info.Height = transpose_copy.extents[1];

          size_t planes = transpose_copy.extents[2];
          size_t act_planes = 0;
          while(act_planes < planes) {
            if(!stream->ok_to_submit_copy(d2_copy_info.WidthInBytes * d2_copy_info.Height,
                                          this)) {
              break;
            }

            d2_copy_info.dstDevice =
                transpose_copy.dst + act_planes * transpose_copy.dst_strides[1];
            d2_copy_info.srcDevice =
                transpose_copy.src + act_planes * transpose_copy.src_strides[1];

            log_gpudma.info() << "\t Launching 2D CE transpose srcPitch="
                              << d2_copy_info.srcPitch
                              << " dstpitch=" << d2_copy_info.dstPitch
                              << " WidthInBytes=" << d2_copy_info.WidthInBytes
                              << " Height=" << d2_copy_info.Height
                              << " dstDevice=" << d2_copy_info.dstDevice
                              << " srcDevice=" << d2_copy_info.srcDevice;

            CHECK_CU(
                CUDA_DRIVER_FNPTR(cuMemcpy2DAsync)(&d2_copy_info, stream->get_stream()));
            act_planes++;
          }
          // transpose sets up all 3 dims for extents.
          bytes_to_fence += transpose_copy.extents[0] * transpose_copy.extents[1] *
                            transpose_copy.extents[2];
        }

        // if(needs_fast_multifield) {
        if((copy_infos.num_rects > 1) || needs_kernel_copy || needs_fast_multifield) {
          // Adjust all the rectangles' sizes to account for the element size based on
          // the calculated alignment
          for(size_t i = 0; (min_align > 1) && (i < copy_infos.num_rects); i++) {
            copy_infos.subrects[i].dst.strides[0] /= min_align;
            copy_infos.subrects[i].src.strides[0] /= min_align;
            if(copy_infos.subrects[i].src.field_stride) {
              copy_infos.subrects[i].src.field_stride /= min_align;
            }
            if(copy_infos.subrects[i].dst.field_stride) {
              copy_infos.subrects[i].dst.field_stride /= min_align;
            }
            copy_infos.subrects[i].extents[0] /= min_align;
            copy_infos.subrects[i].volume /= min_align;
          }

          // TODO: add some heuristics here, like if some rectangles are very large, do
          // a cuMemcpy instead, possibly utilizing the copy engines or better optimized
          // kernels
          log_gpudma.info() << "\tLaunching kernel for rects=" << copy_infos.num_rects
                            << " xd=" << std::hex << guid << std::dec
                            << " bytes=" << copy_info_total
                            << " out_is_ipc=" << out_is_ipc << " fields=" << fields_total
                            << " needs_multi:" << needs_fast_multifield;

          GPU *gpu = stream->get_gpu();
          uint64_t max_blocks = 0;
          if(gpu->host_copy_max_blocks != 0 && !out_is_ipc) {
            const bool src_host = gpu->is_accessible_host_mem(in_port->mem);
            const bool dst_host = gpu->is_accessible_host_mem(out_port->mem);
            if(src_host != dst_host &&
               gpu->is_accessible_gpu_mem(src_host ? out_port->mem : in_port->mem)) {
              max_blocks = gpu->host_copy_max_blocks;
            }
          }
          gpu->launch_batch_affine_kernel(&copy_infos, 3, min_align,
                                          copy_info_total / min_align,
                                          needs_fast_multifield, stream, max_blocks);
          bytes_to_fence += copy_info_total;
        } else if(copy_infos.num_rects == 1) {
          // Then the affine copies to/from the device
          // We default to cuMemcpy3D here since that's the most efficient for this copy
          AffineCopyPair<3> &copy_info = copy_infos.subrects[0];
          assert(copy_infos.num_rects == 1);

          cuda_copy.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
          cuda_copy.srcMemoryType = CU_MEMORYTYPE_UNIFIED;
          cuda_copy.WidthInBytes = copy_info.extents[0];
          cuda_copy.Height = copy_info.extents[1];
          cuda_copy.Depth = copy_info.extents[2];

          cuda_copy.srcPitch = copy_info.src.strides[0];
          cuda_copy.srcHeight = copy_info.src.strides[1];
          cuda_copy.dstPitch = copy_info.dst.strides[0];
          cuda_copy.dstHeight = copy_info.dst.strides[1];

          cuda_copy.dstDevice = copy_info.dst.addr;
          cuda_copy.srcDevice = copy_info.src.addr;

          log_gpudma.info() << "\tLaunching 3D CE "
                            << "xd=" << std::hex << guid << std::dec << " bytes="
                            << copy_info.extents[0] * copy_info.extents[1] *
                                   copy_info.extents[2]
                            << " srcPitch=" << cuda_copy.srcPitch
                            << " srcHeight=" << cuda_copy.srcHeight
                            << " srcDevice=" << std::hex << cuda_copy.srcDevice
                            << std::dec << " dstPitch=" << cuda_copy.dstPitch
                            << " dstHeight=" << cuda_copy.dstHeight
                            << " dstDevice=" << std::hex << cuda_copy.dstDevice;

          CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpy3DAsync)(&cuda_copy, stream->get_stream()));

          bytes_to_fence +=
              copy_info.extents[0] * copy_info.extents[1] * copy_info.extents[2];
        }

        if(bytes_to_fence > 0) {
          assert(bytes_to_fence <= max_bytes);
          add_reference(); // released by transfer completion)
          log_gpudma.info() << "gpu memcpy fence: stream=" << stream << " xd=" << std::hex
                            << guid << std::dec << " bytes=" << bytes_to_fence;

          stream->add_notification(new GPUTransferCompletion(
              this, input_control.current_io_port, in_span_start, bytes_to_fence,
              output_control.current_io_port, out_span_start, bytes_to_fence));
          record_address_consumption(bytes_to_fence, bytes_to_fence);
          total_bytes += bytes_to_fence;
        }
      }

      rseqcache.flush();
      wseqcache.flush();

      return total_bytes > 0;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUIndirectXferDes

    static void launch_indirect_kernel(GPU *gpu, GPUStream *stream, size_t num_dims,
                                       size_t addr_type_size, size_t field_size,
                                       size_t bytes, const std::vector<size_t> &strides,
                                       uintptr_t in_base, uintptr_t out_base,
                                       uintptr_t src_ind_base, uintptr_t dst_ind_base)
    {
      MemcpyIndirectInfo<3, size_t> memcpy_info;
      memset(&memcpy_info, 0, sizeof(MemcpyIndirectInfo<3, size_t>));
      memcpy_info.src_ind_addr = src_ind_base;
      memcpy_info.dst_ind_addr = dst_ind_base;
      memcpy_info.src_addr = in_base;
      memcpy_info.dst_addr = out_base;
      memcpy_info.field_size = field_size;
      assert(memcpy_info.field_size > 0);
      memcpy_info.volume = bytes / field_size;
      assert(memcpy_info.volume > 0);
      for(size_t i = 0; i < num_dims; i++) {
        memcpy_info.src_strides[i] = strides[i] / field_size;
        memcpy_info.dst_strides[i] = strides[i] / field_size;
      }
      gpu->launch_indirect_copy_kernel(&memcpy_info, num_dims, addr_type_size,
                                       memcpy_info.field_size, memcpy_info.volume,
                                       stream);
    }

    GPUIndirectXferDes::GPUIndirectXferDes(
        uintptr_t _dma_op, Channel *_channel, NodeID _launch_node, XferDesID _guid,
        const std::vector<XferDesPortInfo> &inputs_info,
        const std::vector<XferDesPortInfo> &outputs_info, int _priority,
        XferDesRedopInfo _redop_info)
      : XferDes(_dma_op, _channel, _launch_node, _guid, inputs_info, outputs_info,
                _priority, 0, 0)
    {
      kind = XFER_GPU_IN_FB;

      src_gpus.resize(inputs_info.size(), 0);
      for(size_t i = 0; i < input_ports.size(); i++) {
        src_gpus[i] = mem_to_gpu(input_ports[i].mem);
        if(input_ports[i].mem->kind == MemoryImpl::MKIND_GPUFB)
          assert(src_gpus[i]);
      }

      dst_gpus.resize(outputs_info.size(), 0);
      dst_is_ipc.resize(outputs_info.size(), false);
      for(size_t i = 0; i < output_ports.size(); i++) {
        dst_gpus[i] = mem_to_gpu(output_ports[i].mem);
        if(output_ports[i].mem->kind == MemoryImpl::MKIND_GPUFB) {
          assert(dst_gpus[i]);
        } else {
          if(NodeID(ID(output_ports[i].mem->me).memory_owner_node()) !=
             Network::my_node_id)
            dst_is_ipc[i] = true;
        }
      }
    }

    long GPUIndirectXferDes::get_requests(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    bool GPUIndirectXferDes::progress_xd(GPUIndirectChannel *channel,
                                         TimeLimit work_until)
    {
      bool did_work = false;
      // TODO: add span
      ReadSequenceCache rseqcache(this, 2 << 20);

      while(true) {
        size_t min_xfer_size = 4 << 20;
        const InstanceLayoutPieceBase *in_nonaffine, *out_nonaffine;

        size_t in_span_start = 0, out_span_start = 0;
        XferPort *in_port = nullptr, *out_port = nullptr;
        GPU *in_gpu = 0, *out_gpu = 0;
        bool out_is_ipc = false;

        if(input_control.current_io_port >= 0) {
          in_port = &input_ports[input_control.current_io_port];
          in_gpu = this->src_gpus[input_control.current_io_port];
          in_span_start = in_port->local_bytes_total;
        }

        if(output_control.current_io_port >= 0) {
          out_port = &output_ports[output_control.current_io_port];
          out_gpu = this->dst_gpus[output_control.current_io_port];
          out_is_ipc = this->dst_is_ipc[output_control.current_io_port];
          out_span_start = out_port->local_bytes_total;
        }

        assert(in_port != nullptr);
        assert(out_port != nullptr);

        size_t max_bytes =
            get_addresses(min_xfer_size, &rseqcache, in_nonaffine, out_nonaffine);
        log_gpudma.info() << "cuda gather/scatter copy"
                          << " xd=" << std::hex << guid << std::dec
                          << " min_xfer_size=" << min_xfer_size
                          << " max_bytes=" << max_bytes << " xd=" << std::hex
                          << out_port->peer_guid << std::dec;

        if(max_bytes == 0) {
          break;
        }

        size_t total_bytes = 0;

        uintptr_t in_base = 0;
        if(!in_nonaffine) {
          in_base = reinterpret_cast<uintptr_t>(in_port->mem->get_direct_ptr(0, 0));
        }

        uintptr_t out_base = 0;
        const GPU::CudaIpcMapping *out_mapping = 0;
        if(!out_nonaffine) {
          if(out_is_ipc) {
            out_mapping = in_gpu->find_ipc_mapping(out_port->mem->me);
            assert(out_mapping);
            out_base = out_mapping->local_base;
          } else {
            out_base = reinterpret_cast<uintptr_t>(out_port->mem->get_direct_ptr(0, 0));
          }
        }

        TransferIterator::AddressInfo addr_info;
        memset(&addr_info, 0, sizeof(TransferIterator::AddressInfo));

        size_t addr_size = 0;

        AddressListCursor &src_cur = in_port->addrcursor;
        AddressListCursor &dst_cur = out_port->addrcursor;

        size_t write_ind_bytes = 0;
        uintptr_t dst_ind_base = 0;
        if(out_port->indirect_port_idx >= 0) {
          // scatter
          out_port->iter->step(max_bytes, addr_info, 0, 0);
          addr_size = out_port->iter->get_address_size();

          dst_ind_base = reinterpret_cast<uintptr_t>(
              input_ports[out_port->indirect_port_idx].mem->get_direct_ptr(
                  out_port->iter->get_base_offset(), 0));

          out_base += addr_info.base_offset;
          dst_ind_base += (dst_cur.get_offset() / addr_info.bytes_per_chunk) * addr_size;
        } else {
          out_base += dst_cur.get_offset();
        }

        size_t read_ind_bytes = 0;
        uintptr_t src_ind_base = 0;
        if(in_port->indirect_port_idx >= 0) {
          // gather
          in_port->iter->step(max_bytes, addr_info, 0, 0);
          addr_size = in_port->iter->get_address_size();

          src_ind_base = reinterpret_cast<uintptr_t>(
              input_ports[in_port->indirect_port_idx].mem->get_direct_ptr(
                  in_port->iter->get_base_offset(), 0));

          in_base += addr_info.base_offset;
          src_ind_base += (src_cur.get_offset() / addr_info.bytes_per_chunk) * addr_size;
        } else {
          in_base += src_cur.get_offset();
        }

        log_gpudma.info() << "cuda gathe/scatter bytes_per_chunk="
                          << addr_info.bytes_per_chunk
                          << " num_lines=" << addr_info.num_lines
                          << " line_stride=" << addr_info.line_stride
                          << " num_planes=" << addr_info.num_planes
                          << " plane_stride=" << addr_info.plane_stride
                          << " base_offset=" << in_port->iter->get_base_offset();

        std::vector<size_t> strides{addr_info.bytes_per_chunk, addr_info.line_stride,
                                    addr_info.plane_stride};
        size_t field_size = strides[0];
        size_t num_dims =
            addr_info.num_planes > 0 ? 3 : (addr_info.num_lines > 0 ? 2 : 1);
        for(size_t i = 1; i < num_dims; i++) {
          if(strides[i] > 0 && field_size >= strides[i]) {
            field_size = strides[i];
          }
        }

        size_t addr_type_size = addr_size / num_dims;

        if(in_port->indirect_port_idx >= 0)
          read_ind_bytes = (max_bytes / field_size) * addr_size;
        else
          write_ind_bytes = (max_bytes / field_size) * addr_size;

        auto stream = select_stream(out_gpu, in_gpu, channel->get_gpu(), out_mapping,
                                    in_port->mem, out_port->mem);
        AutoGPUContext agc(stream->get_gpu());

        // We can't do gather-scatter yet.
        assert(!(out_port->indirect_port_idx >= 0 && in_port->indirect_port_idx >= 0));
        assert(!in_nonaffine && !out_nonaffine);

        log_gpudma.info() << "\t launching cuda gather/scatter "
                          << "xd:" << std::hex << guid << std::dec
                          << " bytes:" << max_bytes << " addr_size:" << addr_size
                          << " num_dims:" << num_dims
                          << " addr_type_size:" << addr_type_size;

        launch_indirect_kernel(in_gpu, stream, num_dims, addr_type_size, field_size,
                               max_bytes, strides, in_base, out_base, src_ind_base,
                               dst_ind_base);

        src_cur.advance(0, max_bytes);
        dst_cur.advance(0, max_bytes);

        // TODO(apryakhin@): Add control flow
        total_bytes += max_bytes;
        size_t bytes_to_fence = total_bytes;
        if((total_bytes >= min_xfer_size) && work_until.is_expired()) {
          break;
        }

        if(bytes_to_fence > 0) {
          add_reference();
          log_gpudma.info() << "cuda gather/scatter fence: stream=" << stream << " "
                            << " xd=" << std::hex << guid << std::dec
                            << " bytes:" << bytes_to_fence
                            << " in_spart_start:" << in_span_start
                            << " out_span_start:" << out_span_start
                            << " read_ind_bytes:" << read_ind_bytes
                            << " write_ind_bytes:" << write_ind_bytes;

          stream->add_notification(new GPUIndirectTransferCompletion(
              this, input_control.current_io_port, in_span_start, total_bytes,
              output_control.current_io_port, out_span_start, bytes_to_fence,
              in_port->indirect_port_idx, 0, read_ind_bytes, out_port->indirect_port_idx,
              0, write_ind_bytes));
        }

        if(total_bytes > 0) {
          did_work = true;
          bool done = record_address_consumption(total_bytes, total_bytes);
          if(done || work_until.is_expired()) {
            break;
          }
        }
      }

      rseqcache.flush();
      return did_work;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUIndirectChannel

    static bool supports_scatter_gather_path(const ChannelCopyInfo &channel_copy_info,
                                             NodeID node)
    {
      // TODO(apryakhin): remove this condition when it's supported.
      // is_directt=false means we gather/scatter to the buffer which
      // won't be correct if ib smaller that overall size of
      // gather/scatter
      if(channel_copy_info.addr_size > sizeof(size_t) || channel_copy_info.is_ranges ||
         channel_copy_info.num_spaces > 1 || channel_copy_info.oor_possible) {
        return false;
      }

      if(channel_copy_info.ind_mem == Memory::NO_MEMORY) {
        return false;
      }

      if(channel_copy_info.src_mem.kind() != Memory::GPU_FB_MEM ||
         channel_copy_info.dst_mem.kind() != Memory::GPU_FB_MEM) {
        return false;
      }
      // TODO(apryakhin@): Consider checking for gpu access
      return true;
    }

    GPUIndirectChannel::GPUIndirectChannel(GPU *_src_gpu, XferDesKind _kind,
                                           BackgroundWorkManager *bgwork)
      : SingleXDQChannel<GPUIndirectChannel, GPUIndirectXferDes>(
            bgwork, _kind,
            stringbuilder() << "cuda channel (gpu=" << _src_gpu->info->index
                            << " kind=" << (int)_kind << ")")
    {
      src_gpu = _src_gpu;

      // switch out of ordered mode if multi-threaded dma is requested
      if(_src_gpu->module->config->cfg_multithread_dma) {
        xdq.ordered_mode = false;
      }

      std::vector<Memory> local_gpu_mems;
      if(src_gpu->fbmem != nullptr) {
        local_gpu_mems.push_back(src_gpu->fbmem->me);
      }
      if(src_gpu->fb_ibmem != nullptr) {
        local_gpu_mems.push_back(src_gpu->fb_ibmem->me);
      }
      if(src_gpu->fb_dmem != nullptr) {
        local_gpu_mems.push_back(src_gpu->fb_dmem->me);
      }

      switch(_kind) {
      case XFER_GPU_SC_IN_FB:
      {
        // self-path
        // HACK - cut the bandwidth in half to account for indirection lookup
        unsigned bw = src_gpu->info->logical_peer_bandwidth[src_gpu->info->index] / 2;
        unsigned latency = src_gpu->info->logical_peer_latency[src_gpu->info->index];
        // TODO(apriakhin): Consider tweaking this value.
        unsigned frag_overhead = 200; // HACK - estimate at 2 us

        add_path(local_gpu_mems, local_gpu_mems, bw, latency, frag_overhead,
                 XFER_GPU_SC_IN_FB)
            .allow_redops()
            .set_max_dim(3);

        break;
      }

      case XFER_GPU_SC_PEER_FB:
      {
        for(GPU *peer_gpu : src_gpu->module->gpus) {
          // Skip paths to the same GPU
          if(peer_gpu == src_gpu)
            continue;
          if(src_gpu->info->peers.find(peer_gpu->info->index) ==
             src_gpu->info->peers.end()) {
            continue;
          }
          {
            unsigned bw = static_cast<unsigned>(
                src_gpu->info->logical_peer_bandwidth[peer_gpu->info->index]);
            unsigned latency = static_cast<unsigned>(
                src_gpu->info->logical_peer_latency[peer_gpu->info->index]);
            unsigned frag_overhead = 2000; // HACK - estimate at 2 us
            if(peer_gpu->fbmem != nullptr) {
              add_path(local_gpu_mems, peer_gpu->fbmem->me, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
            if(peer_gpu->fb_dmem != nullptr) {
              add_path(local_gpu_mems, peer_gpu->fb_dmem->me, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
            if(peer_gpu->fb_ibmem != nullptr) {
              add_path(local_gpu_mems, peer_gpu->fb_ibmem->me, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
            // Add paths for peer managed memories
            for(Realm::Memory mem : peer_gpu->managed_mems) {
              size_t bw =
                  std::max(src_gpu->info->pci_bandwidth, src_gpu->info->c2c_bandwidth);
              size_t latency = 2000;         // HACK - estimate at 2 us
              unsigned frag_overhead = 2000; // HACK - estimate at 2 us
              add_path(local_gpu_mems, mem, bw, latency, frag_overhead, XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
          }
        }
        for(const GPU::CudaIpcMapping &mapping : src_gpu->cudaipc_mappings) {
          size_t bw =
              std::max(src_gpu->info->pci_bandwidth, src_gpu->info->nvswitch_bandwidth);
          size_t latency = 1000;         // HACK - estimate at 1 us
          unsigned frag_overhead = 2000; // HACK - estimate at 2 us
          if(mapping.src_gpu != nullptr) {
            bw = src_gpu->info->logical_peer_bandwidth[mapping.src_gpu->info->index];
            latency = src_gpu->info->logical_peer_latency[mapping.src_gpu->info->index];
          }
          add_path(local_gpu_mems, mapping.mem, bw, latency, frag_overhead,
                   XFER_GPU_PEER_FB)
              .set_max_dim(3);
        }

        break;
      }

      default:
        assert(0);
      }
    }

    GPUIndirectChannel::~GPUIndirectChannel() {}

    Memory GPUIndirectChannel::suggest_ib_memories() const
    {
      Node &n = get_runtime()->nodes[node];
      for(std::vector<IBMemory *>::const_iterator it = n.ib_memories.begin();
          it != n.ib_memories.end(); ++it) {
        if((*it)->lowlevel_kind == Memory::GPU_FB_MEM) {
          return (*it)->me;
        }
      }
      return Memory::NO_MEMORY;
    }

    bool GPUIndirectChannel::needs_wrapping_iterator() const { return true; }

    uint64_t GPUIndirectChannel::supports_path(
        ChannelCopyInfo channel_copy_info, CustomSerdezID src_serdez_id,
        CustomSerdezID dst_serdez_id, ReductionOpID redop_id, size_t total_bytes,
        const std::vector<size_t> *src_frags, const std::vector<size_t> *dst_frags,
        XferDesKind *kind_ret /*= 0*/, unsigned *bw_ret /*= 0*/,
        unsigned *lat_ret /*= 0*/)
    {
      if(!supports_scatter_gather_path(channel_copy_info, node)) {
        return 0;
      }
      return Channel::supports_path(channel_copy_info, src_serdez_id, dst_serdez_id,
                                    redop_id, total_bytes, src_frags, dst_frags, kind_ret,
                                    bw_ret, lat_ret);
    }

    bool GPUIndirectChannel::supports_indirection_memory(Memory memory) const
    {
      // TODO: support all memories accessible by the source gpu
      return (memory.kind() == Memory::GPU_FB_MEM) &&
             (NodeID(ID(memory).memory_owner_node()) == node);
    }

    XferDes *GPUIndirectChannel::create_xfer_des(
        uintptr_t dma_op, NodeID launch_node, XferDesID guid,
        const std::vector<XferDesPortInfo> &inputs_info,
        const std::vector<XferDesPortInfo> &outputs_info, int priority,
        XferDesRedopInfo redop_info, const void *fill_data, size_t fill_size,
        size_t fill_total)
    {
      // assert(redop_info.id == 0);
      assert(fill_size == 0);
      return new GPUIndirectXferDes(dma_op, this, launch_node, guid, inputs_info,
                                    outputs_info, priority, redop_info);
    }

    long GPUIndirectChannel::submit(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUIndirectRemoteChannelInfo
    //

    GPUIndirectRemoteChannelInfo::GPUIndirectRemoteChannelInfo(
        NodeID _owner, XferDesKind _kind, uintptr_t _remote_ptr,
        const std::vector<Channel::SupportedPath> &_paths,
        const std::vector<Memory> &_indirect_memories)
      : SimpleRemoteChannelInfo(_owner, _kind, _remote_ptr, _paths, _indirect_memories)
    {}

    RemoteChannel *GPUIndirectRemoteChannelInfo::create_remote_channel()
    {
      GPUIndirectRemoteChannel *rc =
          new GPUIndirectRemoteChannel(remote_ptr, indirect_memories);
      rc->node = owner;
      rc->kind = kind;
      rc->paths.swap(paths);
      return rc;
    }

    template <typename S>
    bool GPUIndirectRemoteChannelInfo::serialize(S &serializer) const
    {
      return ((serializer << owner) && (serializer << kind) &&
              (serializer << remote_ptr) && (serializer << paths) &&
              (serializer << indirect_memories));
    }

    template <typename S>
    /*static*/ RemoteChannelInfo *
    GPUIndirectRemoteChannelInfo::deserialize_new(S &deserializer)
    {
      NodeID owner;
      XferDesKind kind;
      uintptr_t remote_ptr;
      std::vector<Channel::SupportedPath> paths;
      std::vector<Memory> indirect_memories;

      if((deserializer >> owner) && (deserializer >> kind) &&
         (deserializer >> remote_ptr) && (deserializer >> paths) &&
         (deserializer >> indirect_memories)) {
        return new GPUIndirectRemoteChannelInfo(owner, kind, remote_ptr, paths,
                                                indirect_memories);
      }
      return nullptr;
    }

    /*static*/ Serialization::PolymorphicSerdezSubclass<RemoteChannelInfo,
                                                        GPUIndirectRemoteChannelInfo>
        GPUIndirectRemoteChannelInfo::serdez_subclass;

    RemoteChannelInfo *GPUIndirectChannel::construct_remote_info() const
    {
      std::vector<Memory> indirect_memories;
      for(NodeID n = 0; n < Network::max_node_id + 1; n++) {
        Node &node = get_runtime()->nodes[n];
        for(MemoryImpl *impl : node.memories) {
          if(supports_indirection_memory(impl->me)) {
            indirect_memories.push_back(impl->me);
          }
        }
        for(IBMemory *impl : node.ib_memories) {
          if(supports_indirection_memory(impl->me)) {
            indirect_memories.push_back(impl->me);
          }
        }
      }
      return new GPUIndirectRemoteChannelInfo(
          node, kind, reinterpret_cast<uintptr_t>(this), paths, indirect_memories);
    }
    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUIndirectRemoteChannel
    //

    GPUIndirectRemoteChannel::GPUIndirectRemoteChannel(
        uintptr_t _remote_ptr, const std::vector<Memory> &indirect_memories)
      : RemoteChannel(_remote_ptr, indirect_memories)
    {}

    Memory GPUIndirectRemoteChannel::suggest_ib_memories() const
    {
      Node &n = get_runtime()->nodes[node];
      for(std::vector<IBMemory *>::const_iterator it = n.ib_memories.begin();
          it != n.ib_memories.end(); ++it) {
        if((*it)->lowlevel_kind == Memory::GPU_FB_MEM) {
          return (*it)->me;
        }
      }
      return Memory::NO_MEMORY;
    }

    uint64_t GPUIndirectRemoteChannel::supports_path(
        ChannelCopyInfo channel_copy_info, CustomSerdezID src_serdez_id,
        CustomSerdezID dst_serdez_id, ReductionOpID redop_id, size_t total_bytes,
        const std::vector<size_t> *src_frags, const std::vector<size_t> *dst_frags,
        XferDesKind *kind_ret /*= 0*/, unsigned *bw_ret /*= 0*/,
        unsigned *lat_ret /*= 0*/)
    {
      if(!supports_scatter_gather_path(channel_copy_info, node)) {
        return 0;
      }

      return RemoteChannel::supports_path(channel_copy_info, src_serdez_id, dst_serdez_id,
                                          redop_id, total_bytes, src_frags, dst_frags,
                                          kind_ret, bw_ret, lat_ret);
    }

    bool GPUIndirectRemoteChannel::needs_wrapping_iterator() const { return true; }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUChannel

    GPUChannel::GPUChannel(GPU *_src_gpu, XferDesKind _kind,
                           BackgroundWorkManager *bgwork)
      : SingleXDQChannel<GPUChannel, GPUXferDes>(
            bgwork, _kind,
            stringbuilder() << "cuda channel (gpu=" << _src_gpu->info->index
                            << " kind=" << (int)_kind << ")")
    {
      src_gpu = _src_gpu;

      // switch out of ordered mode if multi-threaded dma is requested
      if(_src_gpu->module->config->cfg_multithread_dma)
        xdq.ordered_mode = false;

      std::vector<Memory> local_gpu_mems;
      if(src_gpu->fbmem != nullptr) {
        local_gpu_mems.push_back(src_gpu->fbmem->me);
      }
      if(src_gpu->fb_ibmem != nullptr) {
        local_gpu_mems.push_back(src_gpu->fb_ibmem->me);
      }
      if(src_gpu->fb_dmem != nullptr) {
        local_gpu_mems.push_back(src_gpu->fb_dmem->me);
      }

      std::vector<Memory> mapped_cpu_mems;
      mapped_cpu_mems.insert(mapped_cpu_mems.end(), src_gpu->pinned_sysmems.begin(),
                             src_gpu->pinned_sysmems.end());
      // treat managed memory as usually being on the host as well
      mapped_cpu_mems.insert(mapped_cpu_mems.end(), src_gpu->managed_mems.begin(),
                             src_gpu->managed_mems.end());

      switch(_kind) {
      case XFER_GPU_TO_FB:
      {
        unsigned bw =
            std::max(src_gpu->info->c2c_bandwidth, src_gpu->info->pci_bandwidth);
        unsigned latency = 1000;       // HACK - estimate at 1 us
        unsigned frag_overhead = 2000; // HACK - estimate at 2 us

        if(src_gpu->info->pageable_access_supported &&
           (src_gpu->module->config->cfg_pageable_access != 0)) {
          // GPU can access all host memories, so add a path for each memory kind that is
          // accessible to the host as the source
          // TODO(cperry): Add a query for the memory kind that it is CPU accessible.
          size_t num_kinds = 0;
#define COUNTER(kind, desc) num_kinds++;
          REALM_MEMORY_KINDS(COUNTER)
#undef COUNTER

          for(size_t i = (NO_MEMKIND + 1); i < num_kinds; i++) {
            switch(i) {
            case GPU_DYNAMIC_MEM:
            case GPU_FB_MEM:
              continue;
            default:
              add_path(static_cast<Memory::Kind>(i), /*src_global=*/false, local_gpu_mems,
                       bw, latency, frag_overhead, XFER_GPU_TO_FB)
                  .set_max_dim(2);
              // Advertise all the H2H paths
              for(size_t j = (NO_MEMKIND + 1); j < num_kinds; j++) {
                add_path(static_cast<Memory::Kind>(i), false,
                         static_cast<Memory::Kind>(j), false, bw, latency, frag_overhead,
                         XFER_GPU_TO_FB)
                    .set_max_dim(2);
              }
              break;
            }
          }
        } else {
          add_path(mapped_cpu_mems, local_gpu_mems, bw, latency, frag_overhead,
                   XFER_GPU_TO_FB)
              .set_max_dim(2); // D->H cudamemcpy3d is unrolled into 2d copies
          // Advertise all the H2H paths
          add_path(mapped_cpu_mems, mapped_cpu_mems, bw, latency, frag_overhead,
                   XFER_GPU_TO_FB)
              .set_max_dim(2); // H->D cudamemcpy3d is unrolled into 2d copies
        }

        break;
      }

      case XFER_GPU_FROM_FB:
      {
        unsigned bw =
            std::max(src_gpu->info->c2c_bandwidth, src_gpu->info->pci_bandwidth);
        unsigned latency = 1000;       // HACK - estimate at 1 us
        unsigned frag_overhead = 2000; // HACK - estimate at 2 us

        if(src_gpu->info->pageable_access_supported &&
           (src_gpu->module->config->cfg_pageable_access != 0)) {
          // GPU can access all host memories, so add a path for each memory kind that is
          // accessible to the host as the source
          // TODO(cperry): Add a query for the memory kind that it is CPU accessible.
          size_t num_kinds = 0;
#define COUNTER(kind, desc) num_kinds++;
          REALM_MEMORY_KINDS(COUNTER)
#undef COUNTER

          for(size_t i = (NO_MEMKIND + 1); i < num_kinds; i++) {
            switch(i) {
            case GPU_DYNAMIC_MEM:
            case GPU_FB_MEM:
              continue;
            default:
              add_path(local_gpu_mems, static_cast<Memory::Kind>(i),
                       /*src_global=*/false, bw, latency, frag_overhead, XFER_GPU_FROM_FB)
                  .set_max_dim(2);
              break;
            }
          }
        } else {
          add_path(local_gpu_mems, mapped_cpu_mems, bw, latency, frag_overhead,
                   XFER_GPU_FROM_FB)
              .set_max_dim(2); // H->D cudamemcpy3d is unrolled into 2d copies
        }

        break;
      }

      case XFER_GPU_IN_FB:
      {
        // self-path
        unsigned bw = src_gpu->info->logical_peer_bandwidth[_src_gpu->info->index];
        unsigned latency = src_gpu->info->logical_peer_latency[_src_gpu->info->index];
        unsigned frag_overhead = 2000; // HACK - estimate at 2 us

        add_path(local_gpu_mems, local_gpu_mems, bw, latency, frag_overhead,
                 XFER_GPU_IN_FB)
            .set_max_dim(3);

        break;
      }

      case XFER_GPU_PEER_FB:
      {
        // just do paths to peers - they'll do the other side
        for(GPU *peer_gpu : src_gpu->module->gpus) {
          // Skip paths to the same GPU
          if(peer_gpu == src_gpu)
            continue;
          if(src_gpu->info->peers.find(peer_gpu->info->index) ==
             src_gpu->info->peers.end()) {
            continue;
          }
          {
            unsigned bw = static_cast<unsigned>(
                src_gpu->info->logical_peer_bandwidth[peer_gpu->info->index]);
            unsigned latency = static_cast<unsigned>(
                src_gpu->info->logical_peer_latency[peer_gpu->info->index]);
            unsigned frag_overhead = 2000; // HACK - estimate at 2 us
            if(peer_gpu->fbmem != nullptr) {
              add_path(local_gpu_mems, peer_gpu->fbmem->me, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
            if(peer_gpu->fb_dmem != nullptr) {
              add_path(local_gpu_mems, peer_gpu->fb_dmem->me, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
            if(peer_gpu->fb_ibmem != nullptr) {
              add_path(local_gpu_mems, peer_gpu->fb_ibmem->me, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .set_max_dim(3);
            }
          }
          // Add paths for peer managed memories
          for(Realm::Memory mem : peer_gpu->managed_mems) {
            size_t bw =
                std::max(src_gpu->info->c2c_bandwidth, src_gpu->info->pci_bandwidth);
            size_t latency = 2000;         // HACK - estimate at 2 us
            unsigned frag_overhead = 2000; // HACK - estimate at 2 us
            add_path(local_gpu_mems, mem, bw, latency, frag_overhead, XFER_GPU_PEER_FB)
                .set_max_dim(3);
          }
        }

        for(const GPU::CudaIpcMapping &mapping : src_gpu->cudaipc_mappings) {
          size_t bw =
              std::max(src_gpu->info->pci_bandwidth, src_gpu->info->nvswitch_bandwidth);
          size_t latency = 1000;         // HACK - estimate at 1 us
          unsigned frag_overhead = 2000; // HACK - estimate at 2 us
          if(mapping.src_gpu != nullptr) {
            bw = src_gpu->info->logical_peer_bandwidth[mapping.src_gpu->info->index];
            latency = src_gpu->info->logical_peer_latency[mapping.src_gpu->info->index];
          }
          add_path(local_gpu_mems, mapping.mem, bw, latency, frag_overhead,
                   XFER_GPU_PEER_FB)
              .set_max_dim(3);
          bw = std::max(src_gpu->info->pci_bandwidth, src_gpu->info->c2c_bandwidth);
          add_path(mapped_cpu_mems, mapping.mem, bw, latency, frag_overhead,
                   XFER_GPU_PEER_FB)
              .set_max_dim(3);
        }

        break;
      }

      default:
        assert(0);
      }
    }

    GPUChannel::~GPUChannel() {}

    XferDes *GPUChannel::create_xfer_des(uintptr_t dma_op, NodeID launch_node,
                                         XferDesID guid,
                                         const std::vector<XferDesPortInfo> &inputs_info,
                                         const std::vector<XferDesPortInfo> &outputs_info,
                                         int priority, XferDesRedopInfo redop_info,
                                         const void *fill_data, size_t fill_size,
                                         size_t fill_total)
    {
      assert(redop_info.id == 0);
      assert(fill_size == 0);
      return new GPUXferDes(dma_op, this, launch_node, guid, inputs_info, outputs_info,
                            priority);
    }

    long GPUChannel::submit(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    RemoteChannelInfo *GPUChannel::construct_remote_info() const
    {
      return new GPURemoteChannelInfo(node, kind, reinterpret_cast<uintptr_t>(this),
                                      paths);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPURemoteChannelInfo
    //

    GPURemoteChannelInfo::GPURemoteChannelInfo(
        NodeID _owner, XferDesKind _kind, uintptr_t _remote_ptr,
        const std::vector<Channel::SupportedPath> &_paths)
      : SimpleRemoteChannelInfo(_owner, _kind, _remote_ptr, _paths)
    {}

    RemoteChannel *GPURemoteChannelInfo::create_remote_channel()
    {
      GPURemoteChannel *rc = new GPURemoteChannel(remote_ptr);
      rc->node = owner;
      rc->kind = kind;
      rc->paths.swap(paths);
      return rc;
    }

    // these templates can go here because they're only used by the helper below
    template <typename S>
    bool GPURemoteChannelInfo::serialize(S &serializer) const
    {
      return ((serializer << owner) && (serializer << kind) &&
              (serializer << remote_ptr) && (serializer << paths));
    }

    template <typename S>
    /*static*/ RemoteChannelInfo *GPURemoteChannelInfo::deserialize_new(S &deserializer)
    {
      NodeID owner;
      XferDesKind kind;
      uintptr_t remote_ptr;
      std::vector<Channel::SupportedPath> paths;

      if((deserializer >> owner) && (deserializer >> kind) &&
         (deserializer >> remote_ptr) && (deserializer >> paths)) {
        return new GPURemoteChannelInfo(owner, kind, remote_ptr, paths);
      } else {
        return 0;
      }
    }

    /*static*/ Serialization::PolymorphicSerdezSubclass<RemoteChannelInfo,
                                                        GPURemoteChannelInfo>
        GPURemoteChannelInfo::serdez_subclass;

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPURemoteChannel
    //

    GPURemoteChannel::GPURemoteChannel(uintptr_t _remote_ptr)
      : RemoteChannel(_remote_ptr)
    {}

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUCompletionEvent

    void GPUCompletionEvent::request_completed(void)
    {
      req->xd->notify_request_read_done(req);
      req->xd->notify_request_write_done(req);
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUIndirectTransferCompletion

    GPUIndirectTransferCompletion::GPUIndirectTransferCompletion(
        XferDes *_xd, int _read_port_idx, size_t _read_offset, size_t _read_size,
        int _write_port_idx, size_t _write_offset, size_t _write_size,
        int _read_ind_port_idx, size_t _read_ind_offset, size_t _read_ind_size,
        int _write_ind_port_idx, size_t _write_ind_offset, size_t _write_ind_size)
      : xd(_xd)
      , read_port_idx(_read_port_idx)
      , read_offset(_read_offset)
      , read_size(_read_size)
      , read_ind_port_idx(_read_ind_port_idx)
      , read_ind_offset(_read_ind_offset)
      , read_ind_size(_read_ind_size)
      , write_port_idx(_write_port_idx)
      , write_offset(_write_offset)
      , write_size(_write_size)
      , write_ind_port_idx(_write_ind_port_idx)
      , write_ind_offset(_write_ind_offset)
      , write_ind_size(_write_ind_size)
    {}

    void GPUIndirectTransferCompletion::request_completed(void)
    {

      log_gpudma.info() << "gpu gather complete: xd=" << std::hex << xd->guid << std::dec
                        << " read=" << read_port_idx << "/" << read_offset
                        << " write=" << write_port_idx << "/" << write_offset
                        << " bytes=" << write_size;

      if(read_ind_port_idx >= 0) {
        XferDes::XferPort &iip = xd->input_ports[read_ind_port_idx];
        xd->update_bytes_read(read_ind_port_idx, iip.local_bytes_total, read_ind_size);
        iip.local_bytes_total += read_ind_size;
      }

      if(write_ind_port_idx >= 0) {
        XferDes::XferPort &iip = xd->input_ports[write_ind_port_idx];
        xd->update_bytes_read(write_ind_port_idx, iip.local_bytes_total, write_ind_size);
        iip.local_bytes_total += write_ind_size;
      }

      if(read_port_idx >= 0) {
        xd->update_bytes_read(read_port_idx, read_offset, read_size);
      }
      if(write_port_idx >= 0) {
        xd->update_bytes_write(write_port_idx, write_offset, write_size);
      }

      xd->update_progress();
      xd->remove_reference();
      // TODO(apryakhin@): Do we need to update this?
      delete this;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUTransferCompletion

    GPUTransferCompletion::GPUTransferCompletion(XferDes *_xd, int _read_port_idx,
                                                 size_t _read_offset, size_t _read_size,
                                                 int _write_port_idx,
                                                 size_t _write_offset, size_t _write_size)
      : xd(_xd)
      , read_port_idx(_read_port_idx)
      , read_offset(_read_offset)
      , read_size(_read_size)
      , write_port_idx(_write_port_idx)
      , write_offset(_write_offset)
      , write_size(_write_size)
    {}

    void GPUTransferCompletion::request_completed(void)
    {
      log_gpudma.info() << "gpu memcpy complete: xd=" << std::hex << xd->guid << std::dec
                        << " read=" << read_port_idx << "/" << read_offset
                        << " write=" << write_port_idx << "/" << write_offset
                        << " bytes=" << write_size;
      if(read_port_idx >= 0)
        xd->update_bytes_read(read_port_idx, read_offset, read_size);
      if(write_port_idx >= 0)
        xd->update_bytes_write(write_port_idx, write_offset, write_size);
      xd->remove_reference();
      delete this; // TODO: recycle these!
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUfillXferDes

    GPUfillXferDes::GPUfillXferDes(uintptr_t _dma_op, Channel *_channel,
                                   NodeID _launch_node, XferDesID _guid,
                                   const std::vector<XferDesPortInfo> &inputs_info,
                                   const std::vector<XferDesPortInfo> &outputs_info,
                                   int _priority, const void *_fill_data,
                                   size_t _fill_size, size_t _fill_total)
      : XferDes(_dma_op, _channel, _launch_node, _guid, inputs_info, outputs_info,
                _priority, _fill_data, _fill_size)
    {
      kind = XFER_GPU_IN_FB;

      // no direct input data for us, but we know how much data to produce
      //  (in case the output is an intermediate buffer)
      assert(input_control.control_port_idx == -1);
      input_control.current_io_port = -1;
      input_control.remaining_count = _fill_total;
      input_control.eos_received = true;

      // cuda memsets are ideally 8/16/32 bits, so try to _reduce_ the fill
      // size if there's duplication, but use the largest fill size we can support for
      // best bandwidth.  Default to doing the fill in pieces.
      reduced_fill_size = fill_size;

      // Is the fill size already "reduced" (i.e. a supported memset fill size?)
      if(((fill_size & (fill_size - 1)) != 0) || (fill_size > 16)) {
        // Iterate through and find the largest size memset can support
        for(size_t test_fill_size = 16; test_fill_size > 0; test_fill_size >>= 1) {
          // We can support this test fill size if all the fill data can be divided into
          // equal test_fill_size parts and the data within them is the same.
          if((fill_size > test_fill_size) && ((fill_size & (test_fill_size - 1)) == 0) &&
             memcmp(fill_data, static_cast<char *>(fill_data) + test_fill_size,
                    fill_size - test_fill_size) == 0) {
            reduced_fill_size = test_fill_size;
            break;
          }
        }
      }
    }

    long GPUfillXferDes::get_requests(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    bool GPUfillXferDes::progress_xd(GPUfillChannel *channel, TimeLimit work_until)
    {
      bool did_work = false;
      ReadSequenceCache rseqcache(this, 2 << 20);
      WriteSequenceCache wseqcache(this, 2 << 20);

      while(true) {
        size_t min_xfer_size = 4096; // TODO: make controllable
        size_t max_bytes = get_addresses(min_xfer_size, &rseqcache);
        if(max_bytes == 0)
          break;

        XferPort *out_port = 0;
        size_t out_span_start = 0;
        if(output_control.current_io_port >= 0) {
          out_port = &output_ports[output_control.current_io_port];
          out_span_start = out_port->local_bytes_total;
        }

        bool done = false;

        size_t total_bytes = 0;
        if(out_port != 0) {
          // input and output both exist - transfer what we can
          log_gpudma.info() << "gpufill chunk: min=" << min_xfer_size
                            << " max=" << max_bytes;

          uintptr_t out_base =
              reinterpret_cast<uintptr_t>(out_port->mem->get_direct_ptr(0, 0));

          AutoGPUContext agc(channel->gpu);
          GPUStream *stream = channel->gpu->get_next_d2d_stream();
          Realm::Cuda::AffineFillInfo<2, size_t> fill_info{};
          size_t total_info_bytes = 0;
          for(size_t offset = 0;
              (offset + reduced_fill_size) < sizeof(fill_info.fill_value);
              offset += reduced_fill_size) {
            memcpy(fill_info.fill_value + offset, fill_data, reduced_fill_size);
          }
          fill_info.num_rects = 0;

          while(total_bytes < max_bytes) {
            AddressListCursor &dst_cur = out_port->addrcursor;

            uintptr_t out_offset = dst_cur.get_offset();

            // the reported dim is reduced for partially consumed address
            //  ranges - whatever we get can be assumed to be regular
            int out_dim = dst_cur.get_dim();
            if((reduced_fill_size < sizeof(fill_info.fill_value)) &&
               ((reduced_fill_size & (reduced_fill_size - 1)) == 0)) {
              const size_t bytes = std::min(dst_cur.remaining(0), max_bytes);
              size_t lines = (out_dim > 1 ? dst_cur.remaining(1) : 1);
              if((lines * bytes) > max_bytes) {
                lines = std::max<size_t>(1, max_bytes / bytes);
              }

              // Fill repeated patterns of the reduced fill size so we can expand it later
              fill_info.subrects[fill_info.num_rects].addr = out_base + out_offset;
              fill_info.subrects[fill_info.num_rects].volume =
                  (bytes * lines) / reduced_fill_size;
              fill_info.subrects[fill_info.num_rects].extents[0] =
                  bytes / reduced_fill_size;
              fill_info.subrects[fill_info.num_rects].extents[1] = lines;
              fill_info.subrects[fill_info.num_rects].strides[0] =
                  (out_dim > 1 ? dst_cur.get_stride(1) : bytes) / reduced_fill_size;
              fill_info.num_rects++;
              total_info_bytes += bytes;

              if(fill_info.num_rects ==
                 Realm::Cuda::AffineFillInfo<2, size_t>::MAX_NUM_RECTS) {
                // Filled the current info, time to start all over
                log_gpudma.info() << "pushing fill kernel";
                stream->get_gpu()->launch_batch_affine_fill_kernel(
                    &fill_info, 2, reduced_fill_size,
                    total_info_bytes / reduced_fill_size, stream);
                fill_info.num_rects = 0;
                total_info_bytes = 0;
              }

              total_bytes += bytes * lines;
              dst_cur.advance((out_dim == 1 ? 0 : 1), (out_dim == 1 ? bytes : lines));
            } else {
              // more general approach - use strided 2d copies to fill the first
              //  line, and then we can use logarithmic doublings to deal with
              //  multiple lines and/or planes
              size_t bytes = dst_cur.remaining(0);
              size_t elems = bytes / reduced_fill_size;
#ifdef DEBUG_REALM
              assert((bytes % reduced_fill_size) == 0);
#endif
              // these strided 2d copies have very poor performance, so don't
              //  do more than ~32kb worth of them and switch to the repeated
              //  doubling of them for very long lines
              size_t fill_elems =
                  ((bytes <= 32768)              ? elems
                   : (reduced_fill_size > 32768) ? 1
                                                 : (32768 / reduced_fill_size));

              size_t partial_bytes = 0;
              if((reduced_fill_size & 3) == 0) {
                // 32-bit partial fills allowed
                while(partial_bytes <= (reduced_fill_size - 4)) {
                  uint32_t fill_u32;
                  memcpy(&fill_u32,
                         reinterpret_cast<const uint8_t *>(fill_data) + partial_bytes, 4);
                  CHECK_CU(CUDA_DRIVER_FNPTR(cuMemsetD2D32Async)(
                      CUdeviceptr(out_base + out_offset + partial_bytes),
                      reduced_fill_size, fill_u32, 1 /*"width"*/, fill_elems /*"height"*/,
                      stream->get_stream()));
                  partial_bytes += 4;
                }
              }
              if((reduced_fill_size & 1) == 0) {
                // 16-bit partial fills allowed
                while(partial_bytes <= (reduced_fill_size - 2)) {
                  uint16_t fill_u16;
                  memcpy(&fill_u16,
                         reinterpret_cast<const uint8_t *>(fill_data) + partial_bytes, 2);
                  CHECK_CU(CUDA_DRIVER_FNPTR(cuMemsetD2D16Async)(
                      CUdeviceptr(out_base + out_offset + partial_bytes),
                      reduced_fill_size, fill_u16, 1 /*"width"*/, fill_elems /*"height"*/,
                      stream->get_stream()));
                  partial_bytes += 2;
                }
              }
              // leftover or unaligned bytes are done 8 bits at a time
              while(partial_bytes < reduced_fill_size) {
                uint8_t fill_u8;
                memcpy(&fill_u8,
                       reinterpret_cast<const uint8_t *>(fill_data) + partial_bytes, 1);
                CHECK_CU(CUDA_DRIVER_FNPTR(cuMemsetD2D8Async)(
                    CUdeviceptr(out_base + out_offset + partial_bytes), reduced_fill_size,
                    fill_u8, 1 /*"width"*/, fill_elems /*"height"*/,
                    stream->get_stream()));
                partial_bytes += 1;
              }

              while(fill_elems < elems) {
                size_t todo = std::min(fill_elems, elems - fill_elems);
                CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpyAsync)(
                    CUdeviceptr(out_base + out_offset + (fill_elems * reduced_fill_size)),
                    CUdeviceptr(out_base + out_offset), todo * reduced_fill_size,
                    stream->get_stream()));
                fill_elems += todo;
              }

              if(out_dim == 1) {
                // all done
                dst_cur.advance(0, bytes);
                total_bytes += bytes;
              } else {
                size_t lines = dst_cur.remaining(1);
                size_t lstride = dst_cur.get_stride(1);

                CUDA_MEMCPY2D copy2d;
                copy2d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                copy2d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                copy2d.srcDevice = CUdeviceptr(out_base + out_offset);
                copy2d.srcHost = 0;
                copy2d.srcPitch = lstride;
                copy2d.srcY = 0;
                copy2d.srcXInBytes = 0;
                copy2d.dstHost = 0;
                copy2d.dstPitch = lstride;
                copy2d.dstY = 0;
                copy2d.dstXInBytes = 0;
                copy2d.WidthInBytes = bytes;

                size_t lines_done = 1; // first line already valid
                while(lines_done < lines) {
                  size_t todo = std::min(lines_done, lines - lines_done);
                  copy2d.dstDevice =
                      CUdeviceptr(out_base + out_offset + (lines_done * lstride));
                  copy2d.Height = todo;
                  CHECK_CU(
                      CUDA_DRIVER_FNPTR(cuMemcpy2DAsync)(&copy2d, stream->get_stream()));
                  lines_done += todo;
                }

                if(out_dim == 2) {
                  dst_cur.advance(1, lines);
                  total_bytes += bytes * lines;
                } else {
                  size_t planes = dst_cur.remaining(2);
                  size_t pstride = dst_cur.get_stride(2);

                  // logarithmic version requires that pstride be a multiple of
                  //  lstride
                  if((pstride % lstride) == 0) {
                    CUDA_MEMCPY3D copy3d;

                    copy3d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                    copy3d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                    copy3d.srcDevice = CUdeviceptr(out_base + out_offset);
                    copy3d.srcHost = 0;
                    copy3d.srcPitch = lstride;
                    copy3d.srcHeight = pstride / lstride;
                    copy3d.srcY = 0;
                    copy3d.srcZ = 0;
                    copy3d.srcXInBytes = 0;
                    copy3d.srcLOD = 0;
                    copy3d.dstHost = 0;
                    copy3d.dstPitch = lstride;
                    copy3d.dstHeight = pstride / lstride;
                    copy3d.dstY = 0;
                    copy3d.dstZ = 0;
                    copy3d.dstXInBytes = 0;
                    copy3d.dstLOD = 0;
                    copy3d.WidthInBytes = bytes;
                    copy3d.Height = lines;

                    size_t planes_done = 1; // first plane already valid
                    while(planes_done < planes) {
                      size_t todo = std::min(planes_done, planes - planes_done);
                      copy3d.dstDevice =
                          CUdeviceptr(out_base + out_offset + (planes_done * pstride));
                      copy3d.Depth = todo;
                      CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpy3DAsync)(&copy3d,
                                                                  stream->get_stream()));
                      planes_done += todo;
                    }

                    dst_cur.advance(2, planes);
                    total_bytes += bytes * lines * planes;
                  } else {
                    // plane-at-a-time fallback - can reuse most of copy2d
                    //  setup above
                    copy2d.Height = lines;

                    for(size_t p = 1; p < planes; p++) {
                      copy2d.dstDevice =
                          CUdeviceptr(out_base + out_offset + (p * pstride));
                      CHECK_CU(CUDA_DRIVER_FNPTR(cuMemcpy2DAsync)(&copy2d,
                                                                  stream->get_stream()));
                    }
                    dst_cur.advance(2, planes);
                    total_bytes += bytes * lines * planes;
                  }
                }
              }
            }

            // stop if it's been too long, but make sure we do at least the
            //  minimum number of bytes
            if((total_bytes >= min_xfer_size) && work_until.is_expired())
              break;
          }

          if(fill_info.num_rects > 0) {
            log_gpudma.info() << "pushing fill kernel";
            stream->get_gpu()->launch_batch_affine_fill_kernel(
                &fill_info, 2, reduced_fill_size, total_info_bytes / reduced_fill_size,
                stream);
          }

          // however many fills/copies we submitted, put in a single fence that
          //  will tell us that they're all done
          add_reference(); // released by transfer completion
          stream->add_notification(
              new GPUTransferCompletion(this, -1, 0, 0, output_control.current_io_port,
                                        out_span_start, total_bytes));
          out_span_start += total_bytes;
        }

        done = record_address_consumption(total_bytes, total_bytes);

        did_work = true;

        if(done || work_until.is_expired())
          break;
      }

      rseqcache.flush();

      return did_work;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUfillChannel

    GPUfillChannel::GPUfillChannel(GPU *_gpu, BackgroundWorkManager *bgwork)
      : SingleXDQChannel<GPUfillChannel, GPUfillXferDes>(
            bgwork, XFER_GPU_IN_FB,
            stringbuilder() << "cuda fill channel (gpu=" << _gpu->info->index << ")")
      , gpu(_gpu)
    {
      std::vector<Memory> mapped_cpu_mems;
      std::vector<Memory> local_gpu_mems;
      if(gpu->fbmem != nullptr) {
        local_gpu_mems.push_back(gpu->fbmem->me);
      }
      if(gpu->fb_ibmem != nullptr) {
        local_gpu_mems.push_back(gpu->fb_ibmem->me);
      }
      if(gpu->fb_dmem != nullptr) {
        local_gpu_mems.push_back(gpu->fb_dmem->me);
      }

      unsigned bw = gpu->info->logical_peer_bandwidth[gpu->info->index];
      unsigned latency = gpu->info->logical_peer_latency[gpu->info->index];
      unsigned frag_overhead = 2000; // HACK - estimate at 2 us

      mapped_cpu_mems.insert(mapped_cpu_mems.end(), gpu->pinned_sysmems.begin(),
                             gpu->pinned_sysmems.end());
      // treat managed memory as usually being on the host as well
      mapped_cpu_mems.insert(mapped_cpu_mems.end(), gpu->managed_mems.begin(),
                             gpu->managed_mems.end());

      add_path(Memory::NO_MEMORY, local_gpu_mems, bw, latency, frag_overhead,
               XFER_GPU_IN_FB)
          .set_max_dim(2);
      bw = std::max(gpu->info->c2c_bandwidth, gpu->info->pci_bandwidth);

      // TODO(cperry): Even though this is a HOST fill, mark it as a GPU_TO_FB xfer kind.
      // Is it really necesscary to annotate the kind of transfer?
      if(gpu->info->pageable_access_supported &&
         (gpu->module->config->cfg_pageable_access != 0)) {
        // GPU can access all host memories, so add a path for each memory kind that is
        // accessible to the host
        // TODO(cperry): Add a query for the memory kind that it is CPU accessible.
        size_t num_kinds = 0;
#define COUNTER(kind, desc) num_kinds++;
        REALM_MEMORY_KINDS(COUNTER)
#undef COUNTER
        for(size_t i = (NO_MEMKIND + 1); i < num_kinds; i++) {
          switch(i) {
          case GPU_DYNAMIC_MEM:
          case GPU_FB_MEM:
            continue;
          default:
            add_path(Memory::Kind::NO_MEMKIND, false, static_cast<Memory::Kind>(i), false,
                     bw, latency, frag_overhead, XFER_GPU_TO_FB);
            break;
          }
        }
      } else {
        add_path(Memory::NO_MEMORY, mapped_cpu_mems, bw, latency, frag_overhead,
                 XFER_GPU_TO_FB)
            .set_max_dim(2);
      }

      xdq.add_to_manager(bgwork);
    }

    XferDes *
    GPUfillChannel::create_xfer_des(uintptr_t dma_op, NodeID launch_node, XferDesID guid,
                                    const std::vector<XferDesPortInfo> &inputs_info,
                                    const std::vector<XferDesPortInfo> &outputs_info,
                                    int priority, XferDesRedopInfo redop_info,
                                    const void *fill_data, size_t fill_size,
                                    size_t fill_total)
    {
      assert(redop_info.id == 0);
      return new GPUfillXferDes(dma_op, this, launch_node, guid, inputs_info,
                                outputs_info, priority, fill_data, fill_size, fill_total);
    }

    long GPUfillChannel::submit(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUreduceXferDes

    GPUreduceXferDes::GPUreduceXferDes(uintptr_t _dma_op, Channel *_channel,
                                       NodeID _launch_node, XferDesID _guid,
                                       const std::vector<XferDesPortInfo> &inputs_info,
                                       const std::vector<XferDesPortInfo> &outputs_info,
                                       int _priority, XferDesRedopInfo _redop_info)
      : XferDes(_dma_op, _channel, _launch_node, _guid, inputs_info, outputs_info,
                _priority, 0, 0)
      , redop_info(_redop_info)
    {
      kind = XFER_GPU_IN_FB;
      redop = get_runtime()->reduce_op_table.get(redop_info.id, 0);
      kernel = 0;
      kernel_host_proxy = nullptr;

      kernel_advanced = 0;
      kernel_transpose = 0;

      kernel_host_proxy_advanced = nullptr;
      kernel_host_proxy_transpose = nullptr;
      assert(redop);

      src_is_ipc.resize(inputs_info.size(), false);
      src_gpus.resize(inputs_info.size(), 0);
      for(size_t i = 0; i < input_ports.size(); i++) {
        src_gpus[i] = mem_to_gpu(input_ports[i].mem);
        // sanity-check
        if(input_ports[i].mem->kind == MemoryImpl::MKIND_GPUFB) {
          assert(src_gpus[i]);
        } else {
          // assume a memory owned by another node is ipc
          if(NodeID(ID(input_ports[i].mem->me).memory_owner_node()) !=
             Network::my_node_id)
            src_is_ipc[i] = true;
        }
      }

      GPU *gpu = checked_cast<GPUreduceChannel *>(channel)->gpu;
      stream = gpu->get_next_d2d_stream();

      // Per-GPU kernel caching: Check if we already have a kernel for this specific GPU
      // IMPORTANT: CUfunction pointers are context-specific - a kernel obtained for
      // GPU0's context cannot be used on GPU1's context. In multi-GPU setups, each GPU
      // must have its own cached kernel obtained in the correct CUDA context.
      {
        AutoLock<Mutex> al(gpu->alloc_mutex);
        std::unordered_map<ReductionOpID, GPU::GPUReductionOpEntry>::const_iterator
            gpu_red_it = gpu->gpu_reduction_table.find(redop_info.id);
        if(gpu_red_it != gpu->gpu_reduction_table.end()) {
          kernel = (redop_info.is_fold
                        ? (redop_info.is_exclusive ? gpu_red_it->second.fold_excl
                                                   : gpu_red_it->second.fold_nonexcl)
                        : (redop_info.is_exclusive ? gpu_red_it->second.apply_excl
                                                   : gpu_red_it->second.apply_nonexcl));
        }
      }

      if(kernel == nullptr) {
        // select reduction kernel now - translate to CUfunction if possible
        void *host_proxy =
            (redop_info.is_fold
                 ? (redop_info.is_exclusive ? redop->cuda_fold_excl_fn
                                            : redop->cuda_fold_nonexcl_fn)
                 : (redop_info.is_exclusive ? redop->cuda_apply_excl_fn
                                            : redop->cuda_apply_nonexcl_fn));

        if(redop->cudaGetFuncBySymbol_fn != 0) {
          // We can ask the runtime to perform the mapping for us
          // CRITICAL: Must obtain the kernel within the correct GPU's CUDA context
          // to ensure the CUfunction pointer is valid for this specific GPU
          gpu->push_context();

          int result = reinterpret_cast<PFN_cudaGetFuncBySymbol>(
              redop->cudaGetFuncBySymbol_fn)((void **)&kernel, host_proxy);
          CHECK_CUDART(result);

          gpu->pop_context();

          // Cache this kernel in the GPU's local reduction table for future reuse
          // This avoids repeated cudaGetFuncBySymbol calls and ensures each GPU
          // has its own context-specific kernel instance
          {
            AutoLock<Mutex> al(gpu->alloc_mutex);
            GPU::GPUReductionOpEntry &entry = gpu->gpu_reduction_table[redop_info.id];
            if(redop_info.is_fold) {
              if(redop_info.is_exclusive)
                entry.fold_excl = kernel;
              else
                entry.fold_nonexcl = kernel;
            } else {
              if(redop_info.is_exclusive)
                entry.apply_excl = kernel;
              else
                entry.apply_nonexcl = kernel;
            }
          }
        } else {
          // no way to ask the runtime to perform the mapping, so we'll have
          //  to actually launch the kernels with the runtime API using the launch
          //  kernel function provided
          kernel_host_proxy = host_proxy;
          assert(redop->cudaLaunchKernel_fn != 0);
        }
      }
      // record advanced reduction kernels
      record_redop_advanced_kernel(gpu);
    }

    long GPUreduceXferDes::get_requests(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    // Helper: resolve a single kernel slot, translating host→CUfunction and caching
    // per-GPU Returns true if the kernel was successfully resolved.
    bool GPUreduceXferDes::resolve_kernel_slot(
        GPU *gpu, void *host_proxy, CUfunction &kernel_out,
        CUfunction GPU::GPUReductionOpEntry::*cache_field)
    {
      // Fast path: check cache under lock
      {
        AutoLock<Mutex> al(gpu->alloc_mutex);
        auto it = gpu->gpu_reduction_table.find(redop_info.id);
        if(it != gpu->gpu_reduction_table.end()) {
          CUfunction cached = it->second.*cache_field;
          if(cached != nullptr) {
            kernel_out = cached;
            return true;
          }
        }
      }
      if(host_proxy == nullptr) {
        return false;
      }
      if(redop->cudaGetFuncBySymbol_fn != 0) {
        // Resolve host symbol → CUfunction within the correct GPU context
        gpu->push_context();
        int result = reinterpret_cast<PFN_cudaGetFuncBySymbol>(
            redop->cudaGetFuncBySymbol_fn)((void **)&kernel_out, host_proxy);
        CHECK_CUDART(result);
        gpu->pop_context();
        // Write back to cache
        {
          AutoLock<Mutex> al(gpu->alloc_mutex);
          gpu->gpu_reduction_table[redop_info.id].*cache_field = kernel_out;
        }
        return true;
      } else {
        // Fall back to runtime launch via cudaLaunchKernel
        assert(redop->cudaLaunchKernel_fn != 0);
        return false;
      }
    }

    KernelVariantDesc GPUreduceXferDes::describe_kernel_variant(GPU *gpu,
                                                                bool is_advanced)
    {
      // Select the four-way fold×exclusive host function pointer
      void *host_proxy;
      CUfunction GPU::GPUReductionOpEntry::*cache_field;
      if(is_advanced) {
        host_proxy =
            redop_info.is_fold
                ? (redop_info.is_exclusive ? redop->cuda_fold_excl_fn_advanced
                                           : redop->cuda_fold_nonexcl_fn_advanced)
                : (redop_info.is_exclusive ? redop->cuda_apply_excl_fn_advanced
                                           : redop->cuda_apply_nonexcl_fn_advanced);
        cache_field = redop_info.is_fold
                          ? (redop_info.is_exclusive
                                 ? &GPU::GPUReductionOpEntry::fold_excl_advanced
                                 : &GPU::GPUReductionOpEntry::fold_nonexcl_advanced)
                          : (redop_info.is_exclusive
                                 ? &GPU::GPUReductionOpEntry::apply_excl_advanced
                                 : &GPU::GPUReductionOpEntry::apply_nonexcl_advanced);
      } else {
        // transpose variant
        host_proxy =
            redop_info.is_fold
                ? (redop_info.is_exclusive ? redop->cuda_fold_excl_fn_transpose
                                           : redop->cuda_fold_nonexcl_fn_transpose)
                : (redop_info.is_exclusive ? redop->cuda_apply_excl_fn_transpose
                                           : redop->cuda_apply_nonexcl_fn_transpose);
        cache_field = redop_info.is_fold
                          ? (redop_info.is_exclusive
                                 ? &GPU::GPUReductionOpEntry::fold_excl_transpose
                                 : &GPU::GPUReductionOpEntry::fold_nonexcl_transpose)
                          : (redop_info.is_exclusive
                                 ? &GPU::GPUReductionOpEntry::apply_excl_transpose
                                 : &GPU::GPUReductionOpEntry::apply_nonexcl_transpose);
      }

      return {host_proxy, cache_field};
    }

    void GPUreduceXferDes::record_redop_advanced_kernel(GPU *gpu)
    {
      // IMPORTANT: CUfunction pointers are context-specific.
      // Each GPU must resolve and cache its own instance.
      auto adv = describe_kernel_variant(gpu, /*is_advanced=*/true);
      if(!resolve_kernel_slot(gpu, adv.host_proxy, kernel_advanced, adv.cache_field)) {
        kernel_host_proxy_advanced = adv.host_proxy; // fall back to runtime launch
      }
      auto trans = describe_kernel_variant(gpu, /*is_advanced=*/false);
      if(!resolve_kernel_slot(gpu, trans.host_proxy, kernel_transpose,
                              trans.cache_field)) {
        kernel_host_proxy_transpose = trans.host_proxy;
      }
    }
    void GPUreduceXferDes::setup_redop_kernel(
        GPUreduceChannel *channel, void *redop_args, const size_t in_span_start,
        const size_t out_span_start, const size_t in_elem_size,
        const size_t out_elem_size, const size_t elems, const bool has_transpose)
    {
      AutoGPUContext agc(channel->gpu);
      size_t threads_per_block = 256;
      size_t blocks_per_grid = 1 + ((elems - 1) / threads_per_block);
      const void *host_proxy = nullptr;
      CUfunction kernel_ptr = nullptr;
      // select reduction kernel now - translate to CUfunction if possible
      if(!has_transpose) {
        kernel_ptr = kernel_advanced;
        host_proxy = kernel_host_proxy_advanced;
      } else {
        kernel_ptr = kernel_transpose;
        host_proxy = kernel_host_proxy_transpose;
      }
      // launch based on kernel or host_proxy
      AffineReducInfo<3> *args_copy = nullptr;
      MemReducInfo<size_t> *args_copy_trans = nullptr;
      size_t reduc_size = redop->sizeof_userdata;
      if(kernel_ptr != nullptr) {
        // fill in the arguments to the kernel
        if(!has_transpose) {
          // pack the arguments
          args_copy = static_cast<AffineReducInfo<3> *>(
              alloca(reduc_size + sizeof(AffineReducInfo<3>)));

          // copy the reduc affine info
          memcpy(args_copy, redop_args, sizeof(AffineReducInfo<3>));

          // copy reduc user info
          if(redop->sizeof_userdata)
            memcpy(args_copy + 1, redop->userdata, redop->sizeof_userdata);

          // update reduc arg size
          reduc_size = reduc_size + sizeof(AffineReducInfo<3>);

          // setup the params
          void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, (void *)args_copy,
                           CU_LAUNCH_PARAM_BUFFER_SIZE, (void *)&reduc_size,
                           CU_LAUNCH_PARAM_END};
          CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchKernel)(
              kernel_ptr, blocks_per_grid, 1, 1, threads_per_block, 1, 1, 0 /*sharedmem*/,
              stream->get_stream(), 0 /*params*/, extra));
        }
        // has transpose
        else {
          // pack the transpose arguments
          args_copy_trans = static_cast<MemReducInfo<size_t> *>(
              alloca(reduc_size + sizeof(MemReducInfo<size_t>)));
          // copy the reduc transpose info
          memcpy(args_copy_trans, redop_args, sizeof(MemReducInfo<size_t>));

          // copy reduc user info
          if(redop->sizeof_userdata)
            memcpy(args_copy_trans + 1, redop->userdata, redop->sizeof_userdata);

          // update reduc arg size
          reduc_size = reduc_size + sizeof(MemReducInfo<size_t>);

          // setup the params
          void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, (void *)args_copy_trans,
                           CU_LAUNCH_PARAM_BUFFER_SIZE, (void *)&reduc_size,
                           CU_LAUNCH_PARAM_END};
          CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchKernel)(
              kernel_ptr, blocks_per_grid, 1, 1, threads_per_block, 1, 1, 0 /*sharedmem*/,
              stream->get_stream(), 0 /*params*/, extra));
        }
      } else {
        // fill in the arguments to the kernel via params
        reduc_size = redop->sizeof_userdata;
        void *args = static_cast<void *>(alloca(reduc_size));
        memcpy(args, redop->userdata, redop->sizeof_userdata);

        void *args1 = nullptr;
        if(!has_transpose) {
          // args_copy : AffineReducInfo
          args1 = static_cast<void *>(alloca(sizeof(AffineReducInfo<3>)));
          memcpy(args1, redop_args, sizeof(AffineReducInfo<3>));
        } else {
          // args_copy : MemReducInfo
          args1 = static_cast<void *>(alloca(sizeof(MemReducInfo<size_t>)));
          memcpy(args1, redop_args, sizeof(MemReducInfo<size_t>));
        }
        void *params[] = {args1, args};
        // setup the params
        CHECK_CUDART(reinterpret_cast<PFN_cudaLaunchKernel>(redop->cudaLaunchKernel_fn)(
            host_proxy, dim3(blocks_per_grid, 1, 1), dim3(threads_per_block, 1, 1),
            params, 0 /*sharedMem*/, stream->get_stream()));
      }
      // insert fence to track completion of reduction kernel
      add_reference(); // released by transfer completion
      stream->add_notification(new GPUTransferCompletion(
          this, input_control.current_io_port, in_span_start, elems * in_elem_size,
          output_control.current_io_port, out_span_start, elems * out_elem_size));
    }

    bool GPUreduceXferDes::progress_xd(GPUreduceChannel *channel, TimeLimit work_until)
    {
      bool did_work = false;
      bool done = false;
      ReadSequenceCache rseqcache(this, 2 << 20);
      ReadSequenceCache wseqcache(this, 2 << 20);

      const size_t in_elem_size = redop->sizeof_rhs;
      const size_t out_elem_size =
          (redop_info.is_fold ? redop->sizeof_rhs : redop->sizeof_lhs);
      assert(redop_info.in_place); // TODO: support for out-of-place reduces

      struct KernelArgs {
        uintptr_t dst_base, dst_stride;
        uintptr_t src_base, src_stride;
        uintptr_t count;
      };
      KernelArgs *args = nullptr; // allocate on demand
      const size_t args_size = sizeof(KernelArgs) + redop->sizeof_userdata;
      const bool has_fast_kernels =
          (kernel_advanced != 0 || kernel_host_proxy_advanced != nullptr) &&
          (kernel_transpose != 0 || kernel_host_proxy_transpose != nullptr);
      const size_t min_xfer_size = 4096; // TODO: make controllable
      while(true) {
        const InstanceLayoutPieceBase *in_nonaffine = nullptr;
        const InstanceLayoutPieceBase *out_nonaffine = nullptr;
        size_t max_bytes =
            get_addresses(min_xfer_size, &rseqcache, in_nonaffine, out_nonaffine);
        const bool non_affine = in_nonaffine || out_nonaffine;
        if(max_bytes == 0) {
          break;
        }
        XferPort *in_port = nullptr, *out_port = nullptr;
        size_t in_span_start = 0, out_span_start = 0;
        if(input_control.current_io_port >= 0) {
          in_port = &input_ports[input_control.current_io_port];
          in_span_start = in_port->local_bytes_total;
        }
        if(output_control.current_io_port >= 0) {
          out_port = &output_ports[output_control.current_io_port];
          out_span_start = out_port->local_bytes_total;
        }
        // add optimized kernels if the condition is satisfied
        // TODO: support different elem sizes
        if(in_port && out_port && !non_affine && (in_elem_size == out_elem_size) &&
           has_fast_kernels) {
          done = fast_reduction_kernel_mode(channel, max_bytes, in_port, out_port,
                                            in_span_start, out_span_start);
          did_work = true;
          if(done || work_until.is_expired())
            break;
        } else {
          // have to count in terms of elements, which requires redoing some math
          //  if in/out sizes do not match
          size_t max_elems;
          if(in_elem_size == out_elem_size) {
            max_elems = max_bytes / in_elem_size;
          } else {
            max_elems = std::min(input_control.remaining_count / in_elem_size,
                                 output_control.remaining_count / out_elem_size);
            if(in_port != 0) {
              max_elems =
                  std::min(max_elems, in_port->addrlist.bytes_pending() / in_elem_size);
              if(in_port->peer_guid != XFERDES_NO_GUID) {
                size_t read_bytes_avail = in_port->seq_remote.span_exists(
                    in_port->local_bytes_total, (max_elems * in_elem_size));
                max_elems = std::min(max_elems, (read_bytes_avail / in_elem_size));
              }
            }
            if(out_port != 0) {
              max_elems =
                  std::min(max_elems, out_port->addrlist.bytes_pending() / out_elem_size);
              // no support for reducing into an intermediate buffer
              assert(out_port->peer_guid == XFERDES_NO_GUID);
            }
          }

          size_t total_elems = 0;
          if(in_port != 0) {
            if(out_port != 0) {
              // input and output both exist - transfer what we can
              log_xd.info() << "gpureduce chunk: min=" << min_xfer_size
                            << " max_elems=" << max_elems;

              uintptr_t in_base = 0;
              uintptr_t out_base =
                  reinterpret_cast<uintptr_t>(out_port->mem->get_direct_ptr(0, 0));

              GPU *in_gpu = nullptr;

              bool in_is_ipc = false;
              if(input_control.current_io_port >= 0) {
                in_gpu = src_gpus[input_control.current_io_port];
                if(in_gpu == nullptr) {
                  in_gpu = channel->gpu;
                }
                in_is_ipc = src_is_ipc[input_control.current_io_port];
              }

              if(in_is_ipc) {
                const GPU::CudaIpcMapping *in_mapping =
                    channel->gpu->find_ipc_mapping(in_port->mem->me);
                assert(in_mapping);
                in_base = in_mapping->local_base;
              } else {
                in_base = reinterpret_cast<uintptr_t>(in_port->mem->get_direct_ptr(0, 0));
              }

              while(total_elems < max_elems) {
                AddressListCursor &in_alc = in_port->addrcursor;
                AddressListCursor &out_alc = out_port->addrcursor;

                const uintptr_t in_offset = in_alc.get_offset();
                const uintptr_t out_offset = out_alc.get_offset();

                // the reported dim is reduced for partially consumed address
                //  ranges - whatever we get can be assumed to be regular
                int in_dim = in_alc.get_dim();
                int out_dim = out_alc.get_dim();

                // the current reduction op interface can reduce multiple elements
                //  with a fixed address stride, which looks to us like either
                //  1D (stride = elem_size), or 2D with 1 elem/line

                size_t icount = in_alc.remaining(0) / in_elem_size;
                size_t ocount = out_alc.remaining(0) / out_elem_size;
                size_t istride, ostride;
                if((in_dim > 1) && (icount == 1)) {
                  in_dim = 2;
                  icount = in_alc.remaining(1);
                  istride = in_alc.get_stride(1);
                } else {
                  in_dim = 1;
                  istride = in_elem_size;
                }
                if((out_dim > 1) && (ocount == 1)) {
                  out_dim = 2;
                  ocount = out_alc.remaining(1);
                  ostride = out_alc.get_stride(1);
                } else {
                  out_dim = 1;
                  ostride = out_elem_size;
                }

                const size_t elems_left = max_elems - total_elems;
                const size_t elems = std::min(std::min(icount, ocount), elems_left);
                assert(elems > 0);

                // allocate kernel arg structure if this is our first call
                if(!args) {
                  args = static_cast<KernelArgs *>(alloca(args_size));
                  if(redop->sizeof_userdata)
                    memcpy(args + 1, redop->userdata, redop->sizeof_userdata);
                }

                args->dst_base = out_base + out_offset;
                args->dst_stride = ostride;
                args->src_base = in_base + in_offset;
                args->src_stride = istride;
                args->count = elems;

                const size_t threads_per_block = 256;
                const size_t blocks_per_grid =
                    std::min(1 + ((elems - 1) / threads_per_block),
                             static_cast<size_t>(CUDA_MAX_BLOCKS_PER_GRID));

                {
                  AutoGPUContext agc(channel->gpu);

                  if(kernel != 0) {
                    // Use params array to pass kernel arguments (pointers to each
                    // parameter) instead of CU_LAUNCH_PARAM_BUFFER_POINTER (packed
                    // buffer). The params array method is more robust for reduction
                    // operators with small userdata structs (e.g., 1-byte REDOP structs),
                    // as it avoids alignment issues that can cause
                    // CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (error 701). The last parameter
                    // (args + 1) points to the REDOP struct stored after KernelArgs.
                    void *params[] = {&args->dst_base, &args->dst_stride,
                                      &args->src_base, &args->src_stride,
                                      &args->count,    args + 1};

                    CHECK_CU(CUDA_DRIVER_FNPTR(cuLaunchKernel)(
                        kernel, blocks_per_grid, 1, 1, threads_per_block, 1, 1,
                        0 /*sharedmem*/, stream->get_stream(), params, 0 /*extra*/));
                  } else {
                    // Runtime API fallback path - also use params array for consistency
                    void *params[] = {&args->dst_base, &args->dst_stride,
                                      &args->src_base, &args->src_stride,
                                      &args->count,    args + 1};
                    assert(redop->cudaLaunchKernel_fn != 0);
                    CHECK_CUDART(reinterpret_cast<PFN_cudaLaunchKernel>(
                        redop->cudaLaunchKernel_fn)(
                        kernel_host_proxy, dim3(blocks_per_grid, 1, 1),
                        dim3(threads_per_block, 1, 1), params, 0 /*sharedMem*/,
                        stream->get_stream()));
                  }

                  // insert fence to track completion of reduction kernel
                  add_reference(); // released by transfer completion
                  stream->add_notification(new GPUTransferCompletion(
                      this, input_control.current_io_port, in_span_start,
                      elems * in_elem_size, output_control.current_io_port,
                      out_span_start, elems * out_elem_size));
                }

                in_span_start += elems * in_elem_size;
                out_span_start += elems * out_elem_size;

                in_alc.advance(in_dim - 1, elems * ((in_dim == 1) ? in_elem_size : 1));
                out_alc.advance(out_dim - 1,
                                elems * ((out_dim == 1) ? out_elem_size : 1));

#ifdef DEBUG_REALM
                assert(elems <= elems_left);
#endif
                total_elems += elems;

                // stop if it's been too long, but make sure we do at least the
                //  minimum number of bytes
                if(((total_elems * in_elem_size) >= min_xfer_size) &&
                   work_until.is_expired())
                  break;
              }
            } else {
              // input but no output, so skip input bytes
              total_elems = max_elems;
              in_port->addrcursor.skip_bytes(total_elems * in_elem_size);

              rseqcache.add_span(input_control.current_io_port, in_span_start,
                                 total_elems * in_elem_size);
              in_span_start += total_elems * in_elem_size;
            }
          } else {
            if(out_port != 0) {
              // output but no input, so skip output bytes
              total_elems = max_elems;
              out_port->addrcursor.skip_bytes(total_elems * out_elem_size);

              wseqcache.add_span(output_control.current_io_port, out_span_start,
                                 total_elems * out_elem_size);
              out_span_start += total_elems * out_elem_size;
            } else {
              // skipping both input and output is possible for simultaneous
              //  gather+scatter
              total_elems = max_elems;
            }
          }

          done = record_address_consumption(total_elems * in_elem_size,
                                            total_elems * out_elem_size);

          did_work = true;

          if(done || work_until.is_expired())
            break;
        } // ends the slow case
      }
      rseqcache.flush();
      wseqcache.flush();

      return did_work;
    }

    static size_t populate_affine_reduc_info(AffineReducInfo<3> &copy_infos,
                                             MemReducInfo<size_t> &transpose_info,
                                             AddressListCursor &in_alc, uintptr_t in_base,
                                             GPU *in_gpu, AddressListCursor &out_alc,
                                             uintptr_t out_base, GPU *out_gpu,
                                             size_t bytes_left, size_t in_elem_size,
                                             size_t out_elem_size)
    {
      AffineReducPair<3> &copy_info = copy_infos.subrects[copy_infos.num_rects];
      uintptr_t in_offset = in_alc.get_offset();
      uintptr_t out_offset = out_alc.get_offset();
      // the reported dim is reduced for partially consumed address
      // ranges - whatever we get can be assumed to be regular
      int in_dim = in_alc.get_dim();
      int out_dim = out_alc.get_dim();
      size_t icount = in_alc.remaining(0);
      size_t ocount = out_alc.remaining(0);

      // contig bytes is always the min of the first dimensions
      size_t contig_bytes = std::min(std::min(icount, ocount), bytes_left);

      log_reduc_gpu.info() << "IN: " << in_dim << ' ' << icount << ' ' << in_offset << ' '
                           << contig_bytes << ' ' << in_elem_size;
      log_reduc_gpu.info() << "OUT: " << out_dim << ' ' << ocount << ' ' << out_offset
                           << ' ' << contig_bytes << ' ' << out_elem_size;

      assert(in_dim > 0);
      assert(out_dim > 0);
      copy_info.src.addr = static_cast<uintptr_t>(in_base + in_offset);
      copy_info.dst.addr = static_cast<uintptr_t>(out_base + out_offset);
      log_reduc_gpu.info() << "src_addr: " << copy_info.src.addr
                           << ", dst_addr:" << copy_info.dst.addr;
      copy_info.src.elem_size = in_elem_size;
      copy_info.dst.elem_size = out_elem_size;
      copy_info.extents[1] = 1;
      copy_info.extents[2] = 1;
      // catch simple 1D case first
      if((contig_bytes == bytes_left) || ((contig_bytes == icount) && (in_dim == 1)) ||
         ((contig_bytes == ocount) && (out_dim == 1))) {
        copy_info.extents[0] = contig_bytes / in_elem_size;
        copy_info.src.strides[0] = contig_bytes;
        copy_info.dst.strides[0] = contig_bytes;
        copy_info.volume = contig_bytes / in_elem_size;
        copy_infos.num_rects++;
        in_alc.advance(0, contig_bytes);
        out_alc.advance(0, contig_bytes);
        return contig_bytes;
      }
      // grow to a 2D copy
      int id;
      size_t iscale;
      uintptr_t in_lstride;
      if(contig_bytes < icount) {
        // second input dim comes from splitting first
        id = 0;
        in_lstride = contig_bytes;
        size_t ilines = icount / contig_bytes;
        if((ilines * contig_bytes) != icount)
          in_dim = 1; // leftover means we can't go beyond this
        icount = ilines;
        iscale = contig_bytes;
      } else {
        assert(in_dim > 1);
        id = 1;
        icount = in_alc.remaining(id);
        in_lstride = in_alc.get_stride(id);
        iscale = 1;
      }
      int od;
      size_t oscale;
      uintptr_t out_lstride;
      if(contig_bytes < ocount) {
        // second output dim comes from splitting first
        od = 0;
        out_lstride = contig_bytes;
        size_t olines = ocount / contig_bytes;
        if((olines * contig_bytes) != ocount)
          out_dim = 1; // leftover means we can't go beyond this
        ocount = olines;
        oscale = contig_bytes;
      } else {
        assert(out_dim > 1);
        od = 1;
        ocount = out_alc.remaining(od);
        out_lstride = out_alc.get_stride(od);
        oscale = 1;
      }
      size_t lines = std::min(std::min(icount, ocount), bytes_left / contig_bytes);
      // *_lstride is the number of bytes for each line
      // see if we need to stop at 2D
      if(((contig_bytes * lines) == bytes_left) ||
         ((lines == icount) && (id == (in_dim - 1))) ||
         ((lines == ocount) && (od == (out_dim - 1)))) {
        copy_info.src.strides[0] = in_lstride;
        copy_info.src.strides[1] = lines;
        copy_info.dst.strides[0] = out_lstride;
        copy_info.dst.strides[1] = lines;
        copy_info.extents[0] = contig_bytes / in_elem_size;
        copy_info.extents[1] = lines;
        copy_info.volume = (lines * contig_bytes) / in_elem_size;
        copy_info.src.elem_size = in_elem_size;
        copy_info.dst.elem_size = out_elem_size;
        copy_infos.num_rects++;
        in_alc.advance(id, lines * iscale);
        out_alc.advance(od, lines * oscale);
        return lines * contig_bytes;
      }
      // Grow to a 3D copy
      uintptr_t in_pstride;
      if(lines < icount) {
        // third input dim comes from splitting current
        in_pstride = in_lstride * lines;
        size_t iplanes = icount / lines;
        // check for leftovers here if we go beyond 3D!
        icount = iplanes;
        iscale *= lines;
      } else {
        id++;
        assert(in_dim > id);
        icount = in_alc.remaining(id);
        in_pstride = in_alc.get_stride(id);
        iscale = 1;
      }
      uintptr_t out_pstride;
      if(lines < ocount) {
        // third output dim comes from splitting current
        out_pstride = out_lstride * lines;
        size_t oplanes = ocount / lines;
        // check for leftovers here if we go beyond 3D!
        ocount = oplanes;
        oscale *= lines;
      } else {
        od++;
        assert(out_dim > od);
        ocount = out_alc.remaining(od);
        out_pstride = out_alc.get_stride(od);
        oscale = 1;
      }
      const size_t planes =
          std::min(std::min(icount, ocount), (bytes_left / (contig_bytes * lines)));
      if(needs_transpose(in_lstride, in_pstride, out_lstride, out_pstride)) {
        transpose_info.src = static_cast<uintptr_t>(in_base + in_offset);
        transpose_info.dst = static_cast<uintptr_t>(out_base + out_offset);
        transpose_info.src_strides[0] = in_lstride / in_elem_size;
        transpose_info.src_strides[1] = in_pstride / in_elem_size;
        transpose_info.dst_strides[0] = out_lstride / out_elem_size;
        transpose_info.dst_strides[1] = out_pstride / out_elem_size;
        transpose_info.extents[0] = contig_bytes / in_elem_size;
        transpose_info.extents[1] = lines;
        transpose_info.extents[2] = planes;
        transpose_info.volume = (planes * lines * contig_bytes) / in_elem_size;
        transpose_info.elem_size = in_elem_size;
      } else {
        copy_info.dst.strides[0] = out_lstride;
        copy_info.dst.strides[1] = out_pstride / out_lstride;
        copy_info.extents[0] = contig_bytes / in_elem_size;
        copy_info.extents[1] = lines;
        copy_info.extents[2] = planes;
        copy_info.src.strides[0] = in_lstride;
        copy_info.src.strides[1] = in_pstride / in_lstride;
        copy_info.src.elem_size = in_elem_size;
        copy_info.dst.elem_size = out_elem_size;
        copy_info.volume = (planes * lines * contig_bytes) / in_elem_size;
        copy_infos.num_rects++;
      }
      in_alc.advance(id, planes * iscale);
      out_alc.advance(od, planes * oscale);
      return planes * lines * contig_bytes;
    }
    static void print_copy_info(const AffineReducInfo<3> &copy_infos)
    {
      for(unsigned i = 0; i < copy_infos.num_rects; i++) {
        const AffineReducPair<3> &copy_info = copy_infos.subrects[i];
        log_reduc_gpu.info() << "RECT[" << i << "]:"
                             << "copy_info.dst.strides[0]:width in bytes "
                             << copy_info.dst.strides[0]
                             << ", copy_info.dst.strides[1]: " << copy_info.dst.strides[1]
                             << ", copy_info.src.strides[0]:width in bytes  "
                             << copy_info.src.strides[0]
                             << ", copy_info.src.strides[1]: " << copy_info.src.strides[1]
                             << ", copy_info.extents[0]:contig_elems "
                             << copy_info.extents[0] << ", copy_info.extents[1]:lines "
                             << copy_info.extents[1] << ", copy_info.extents[2]:planes "
                             << copy_info.extents[2]
                             << " copy_info.volume: " << copy_info.volume
                             << " copy_info.src.elem_size: " << copy_info.src.elem_size
                             << " copy_info.dst.elem_size: " << copy_info.dst.elem_size;
      }
    }
    static void print_transpose_info(const MemReducInfo<size_t> &copy_info)
    {
      log_reduc_gpu.info() << "TRANSPOSE: "
                           << "copy_info.dst_strides[0]: " << copy_info.dst_strides[0]
                           << ", copy_info.dst_strides[1]: " << copy_info.dst_strides[1]
                           << ", copy_info.src_strides[0]: " << copy_info.src_strides[0]
                           << ", copy_info.src_strides[1]: " << copy_info.src_strides[1]
                           << ", copy_info.extents[0]:contig_bytes "
                           << copy_info.extents[0] << ", copy_info.extents[1]:lines "
                           << copy_info.extents[1] << ", copy_info.extents[2]:planes "
                           << copy_info.extents[2]
                           << " copy_info.volume: " << copy_info.volume
                           << " copy_info.elem_size:" << copy_info.elem_size;
    }

    bool GPUreduceXferDes::fast_reduction_kernel_mode(
        GPUreduceChannel *channel, const size_t max_bytes, XferPort *in_port,
        XferPort *out_port, const size_t in_span_start, const size_t out_span_start)

    {
      AffineReducInfo<3> copy_infos;
      MemReducInfo<size_t> transpose_copy;
      memset(&transpose_copy, 0, sizeof(transpose_copy));
      memset(&copy_infos, 0, sizeof(copy_infos));
      GPU *in_gpu = 0, *out_gpu = 0;
      size_t max_elems = 0;
      const size_t in_elem_size = redop->sizeof_rhs;
      const size_t out_elem_size =
          (redop_info.is_fold ? redop->sizeof_rhs : redop->sizeof_lhs);
      REALM_ASSERT(redop_info.in_place); // TODO: support for out-of-place reduces
      REALM_ASSERT(in_elem_size == out_elem_size); // TODO: support different elem sizes
      bool in_is_ipc = false;
      in_gpu = src_gpus[input_control.current_io_port];
      if(in_gpu == nullptr) {
        in_gpu = channel->gpu;
      }
      in_is_ipc = src_is_ipc[input_control.current_io_port];
      out_gpu = channel->gpu;
      // have to count in terms of elements, which requires redoing some math
      // if in/out sizes do not match
      if(in_elem_size == out_elem_size) {
        max_elems = max_bytes / in_elem_size;
      } else {
        max_elems = std::min(input_control.remaining_count / in_elem_size,
                             output_control.remaining_count / out_elem_size);
        if(in_port != 0) {
          max_elems =
              std::min(max_elems, in_port->addrlist.bytes_pending() / in_elem_size);
          if(in_port->peer_guid != XFERDES_NO_GUID) {
            size_t read_bytes_avail = in_port->seq_remote.span_exists(
                in_port->local_bytes_total, (max_elems * in_elem_size));
            max_elems = std::min(max_elems, (read_bytes_avail / in_elem_size));
          }
        }
        if(out_port != 0) {
          max_elems =
              std::min(max_elems, out_port->addrlist.bytes_pending() / out_elem_size);
          // no support for reducing into an intermediate buffer
          assert(out_port->peer_guid == XFERDES_NO_GUID);
        }
      }

      AddressListCursor &in_alc = in_port->addrcursor;
      AddressListCursor &out_alc = out_port->addrcursor;
      uintptr_t in_base = 0;
      if(in_is_ipc) {
        const GPU::CudaIpcMapping *in_mapping =
            channel->gpu->find_ipc_mapping(in_port->mem->me);
        assert(in_mapping);
        in_base = in_mapping->local_base;
      } else {
        in_base = reinterpret_cast<uintptr_t>(in_port->mem->get_direct_ptr(0, 0));
      }
      uintptr_t out_base =
          reinterpret_cast<uintptr_t>(out_port->mem->get_direct_ptr(0, 0));
      size_t bytes_left = max_bytes;
      bool has_transpose = false;
      size_t bytes_to_copy = 0;
      bytes_to_copy = populate_affine_reduc_info(
          copy_infos, transpose_copy, in_alc, in_base, in_gpu, out_alc, out_base, out_gpu,
          bytes_left, in_elem_size, out_elem_size);
      has_transpose = (transpose_copy.extents[0] != 0);
      log_reduc_gpu.info() << "bytes to reduce: " << bytes_to_copy
                           << ", has_transpose: " << has_transpose;
      // fill in the arguments to the kernel
      size_t elems = bytes_to_copy / in_elem_size;
      if(has_transpose) {
        setup_redop_kernel(channel, /*params*/ (void *)&transpose_copy, in_span_start,
                           out_span_start, in_elem_size, out_elem_size, elems,
                           has_transpose);
      } else {
        setup_redop_kernel(channel, /*params*/ (void *)&copy_infos, in_span_start,
                           out_span_start, in_elem_size, out_elem_size, elems,
                           has_transpose);
      }
      size_t total_read_bytes = elems * in_elem_size;
      size_t total_write_bytes = elems * out_elem_size;
      if(log_reduc_gpu.want_info()) {
        if(has_transpose)
          print_transpose_info(transpose_copy);
        else {
          print_copy_info(copy_infos);
        }
      }
      log_reduc_gpu.info() << "record_address_consumption: read: " << total_read_bytes
                           << ", write: " << total_write_bytes;
      bool done = record_address_consumption(total_read_bytes, total_write_bytes);
      return done;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUreduceChannel

    GPUreduceChannel::GPUreduceChannel(GPU *_gpu, BackgroundWorkManager *bgwork)
      : SingleXDQChannel<GPUreduceChannel, GPUreduceXferDes>(
            bgwork, XFER_GPU_IN_FB,
            stringbuilder() << "cuda reduce channel (gpu=" << _gpu->info->index << ")")
      , gpu(_gpu)
    {
      std::vector<Memory> local_gpu_mems;
      if(gpu->fbmem != nullptr) {
        local_gpu_mems.push_back(gpu->fbmem->me);
      }
      if(gpu->fb_ibmem != nullptr) {
        local_gpu_mems.push_back(gpu->fb_ibmem->me);
      }
      if(gpu->fb_dmem != nullptr) {
        local_gpu_mems.push_back(gpu->fb_dmem->me);
      }

      std::vector<Memory> mapped_cpu_mems;
      mapped_cpu_mems.insert(mapped_cpu_mems.end(), gpu->pinned_sysmems.begin(),
                             gpu->pinned_sysmems.end());
      // treat managed memory as usually being on the host as well
      mapped_cpu_mems.insert(mapped_cpu_mems.end(), gpu->managed_mems.begin(),
                             gpu->managed_mems.end());

      // intra-FB reduction
      {
        unsigned bw = gpu->info->logical_peer_bandwidth[gpu->info->index];
        unsigned latency = gpu->info->logical_peer_latency[gpu->info->index];
        unsigned frag_overhead = 2000; // HACK - estimate at 2 us

        add_path(local_gpu_mems, local_gpu_mems, bw, latency, frag_overhead,
                 XFER_GPU_IN_FB)
            .allow_redops()
            .set_max_dim(3);
      }

      // zero-copy to FB (no need for intermediate buffer in FB)
      {
        unsigned bw = std::max(gpu->info->c2c_bandwidth, gpu->info->pci_bandwidth);
        unsigned latency = 1000;       // HACK - estimate at 1 us
        unsigned frag_overhead = 2000; // HACK - estimate at 2 us

        add_path(mapped_cpu_mems, local_gpu_mems, bw, latency, frag_overhead,
                 XFER_GPU_TO_FB)
            .allow_redops()
            .set_max_dim(3);
      }

      // unlike normal cuda p2p copies where we want to push from the source,
      //  reductions are always sent to the destination memory's gpu to keep the
      //  RMW loop as tight as possible
      {
        for(GPU *peer_gpu : gpu->module->gpus) {
          // Skip paths to the same GPU
          if(peer_gpu == gpu)
            continue;
          if(gpu->info->peers.find(peer_gpu->info->index) == gpu->info->peers.end()) {
            continue;
          }
          {
            unsigned bw = static_cast<unsigned>(
                gpu->info->logical_peer_bandwidth[peer_gpu->info->index]);
            unsigned latency = static_cast<unsigned>(
                gpu->info->logical_peer_latency[peer_gpu->info->index]);
            unsigned frag_overhead = 2000; // HACK - estimate at 2 us
            if(peer_gpu->fbmem != nullptr) {
              add_path(peer_gpu->fbmem->me, local_gpu_mems, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .allow_redops();
            }
            if(peer_gpu->fb_dmem != nullptr) {
              add_path(peer_gpu->fb_dmem->me, local_gpu_mems, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .allow_redops()
                  .set_max_dim(3);
            }
            if(peer_gpu->fb_ibmem != nullptr) {
              add_path(peer_gpu->fb_ibmem->me, local_gpu_mems, bw, latency, frag_overhead,
                       XFER_GPU_PEER_FB)
                  .allow_redops()
                  .set_max_dim(3);
            }
          }
          // Add paths for peer managed memories
          for(Realm::Memory mem : peer_gpu->managed_mems) {
            size_t bw = std::max(gpu->info->c2c_bandwidth, gpu->info->pci_bandwidth);
            size_t latency = 2000;         // HACK - estimate at 2 us
            unsigned frag_overhead = 2000; // HACK - estimate at 2 us
            add_path(mem, local_gpu_mems, bw, latency, frag_overhead, XFER_GPU_PEER_FB)
                .allow_redops();
          }
          for(const GPU::CudaIpcMapping &mapping : gpu->cudaipc_mappings) {
            size_t bw = std::max(gpu->info->pci_bandwidth, gpu->info->nvswitch_bandwidth);
            size_t latency = 1000;         // HACK - estimate at 1 us
            unsigned frag_overhead = 2000; // HACK - estimate at 2 us
            if(mapping.src_gpu != nullptr) {
              bw = gpu->info->logical_peer_bandwidth[mapping.src_gpu->info->index];
              latency = gpu->info->logical_peer_latency[mapping.src_gpu->info->index];
            }
            add_path(mapping.mem, local_gpu_mems, bw, latency, frag_overhead,
                     XFER_GPU_PEER_FB)
                .allow_redops()
                .set_max_dim(3);
          }
        }
      }

      xdq.add_to_manager(bgwork);
    }

    bool GPUreduceChannel::supports_redop(ReductionOpID redop_id) const
    {
      // This channel can only handle redops, not normal copies
      if(redop_id == 0) {
        return false;
      }

      // Is this redop in our gpu's reduction table? (i.e. registered with a CUfunc)
      {
        // TODO: if we see a performance issue, this is the place where we could
        // investigate
        AutoLock<Mutex> al(gpu->alloc_mutex);
        if(gpu->gpu_reduction_table.find(redop_id) != gpu->gpu_reduction_table.end()) {
          return true;
        }
      }

      // Now check if it was registered along with the host pointer with a valid cuda
      // runtime host proxy pointer
      ReductionOpUntyped *redop = get_runtime()->reduce_op_table.get(redop_id, 0);

      // there's four different kernels, but they should be all or nothing, so
      //  just check one
      return (redop != nullptr) && (redop->cuda_apply_excl_fn != nullptr);
    }

    RemoteChannelInfo *GPUreduceChannel::construct_remote_info() const
    {
      return new GPUreduceRemoteChannelInfo(node, kind, reinterpret_cast<uintptr_t>(this),
                                            paths);
    }

    XferDes *GPUreduceChannel::create_xfer_des(
        uintptr_t dma_op, NodeID launch_node, XferDesID guid,
        const std::vector<XferDesPortInfo> &inputs_info,
        const std::vector<XferDesPortInfo> &outputs_info, int priority,
        XferDesRedopInfo redop_info, const void *fill_data, size_t fill_size,
        size_t fill_total)
    {
      assert(fill_size == 0);
      return new GPUreduceXferDes(dma_op, this, launch_node, guid, inputs_info,
                                  outputs_info, priority, redop_info);
    }

    long GPUreduceChannel::submit(Request **requests, long nr)
    {
      // unused
      assert(0);
      return 0;
    }

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUreduceRemoteChannelInfo
    //

    GPUreduceRemoteChannelInfo::GPUreduceRemoteChannelInfo(
        NodeID _owner, XferDesKind _kind, uintptr_t _remote_ptr,
        const std::vector<Channel::SupportedPath> &_paths)
      : SimpleRemoteChannelInfo(_owner, _kind, _remote_ptr, _paths)
    {}

    RemoteChannel *GPUreduceRemoteChannelInfo::create_remote_channel()
    {
      GPUreduceRemoteChannel *rc = new GPUreduceRemoteChannel(remote_ptr);
      rc->node = owner;
      rc->kind = kind;
      rc->paths.swap(paths);
      return rc;
    }

    // these templates can go here because they're only used by the helper below
    template <typename S>
    bool GPUreduceRemoteChannelInfo::serialize(S &serializer) const
    {
      return ((serializer << owner) && (serializer << kind) &&
              (serializer << remote_ptr) && (serializer << paths));
    }

    template <typename S>
    /*static*/ RemoteChannelInfo *
    GPUreduceRemoteChannelInfo::deserialize_new(S &deserializer)
    {
      NodeID owner;
      XferDesKind kind;
      uintptr_t remote_ptr;
      std::vector<Channel::SupportedPath> paths;

      if((deserializer >> owner) && (deserializer >> kind) &&
         (deserializer >> remote_ptr) && (deserializer >> paths)) {
        return new GPUreduceRemoteChannelInfo(owner, kind, remote_ptr, paths);
      } else {
        return 0;
      }
    }

    /*static*/ Serialization::PolymorphicSerdezSubclass<RemoteChannelInfo,
                                                        GPUreduceRemoteChannelInfo>
        GPUreduceRemoteChannelInfo::serdez_subclass;

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUreduceRemoteChannel
    //

    GPUreduceRemoteChannel::GPUreduceRemoteChannel(uintptr_t _remote_ptr)
      : RemoteChannel(_remote_ptr)
    {}

    ////////////////////////////////////////////////////////////////////////
    //
    // class GPUReplHeapListener
    //

    GPUReplHeapListener::GPUReplHeapListener(CudaModule *_module)
      : module(_module)
    {}

    void GPUReplHeapListener::chunk_created(void *base, size_t bytes)
    {
      if(!module->gpus.empty()) {
        log_gpu.info() << "registering replicated heap chunk: base=" << base
                       << " size=" << bytes;

        CUresult ret;
        {
          AutoGPUContext agc(module->gpus[0]);
          ret = CUDA_DRIVER_FNPTR(cuMemHostRegister)(
              base, bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
        }
        if(ret != CUDA_SUCCESS) {
          log_gpu.fatal() << "failed to register replicated heap chunk: base=" << base
                          << " size=" << bytes << " ret=" << ret;
          abort();
        }
      }
    }

    void GPUReplHeapListener::chunk_destroyed(void *base, size_t bytes)
    {
      if(!module->gpus.empty()) {
        log_gpu.info() << "unregistering replicated heap chunk: base=" << base
                       << " size=" << bytes;

        CUresult ret;
        {
          AutoGPUContext agc(module->gpus[0]);
          ret = CUDA_DRIVER_FNPTR(cuMemHostUnregister)(base);
        }
        if(ret != CUDA_SUCCESS)
          log_gpu.warning() << "failed to unregister replicated heap chunk: base=" << base
                            << " size=" << bytes << " ret=" << ret;
      }
    }

  }; // namespace Cuda

}; // namespace Realm
