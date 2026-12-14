/*
 * Copyright 2026 Stanford University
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

// Copies a field between instances with different dimension orders, which GPU copies
// do with a transpose, and checks every copied byte:
//  * one side is an array of structures whose element size is not a multiple of the
//    field's alignment, with rows a multiple of 16 elements long, so that its row pitch
//    is better aligned than its element size;
//  * both sides are structures of arrays of a 1-byte field whose rows are 47 bytes long,
//    with their other two dimensions swapped, so that each row of the transpose is 47
//    unaligned bytes.
// Covers copies from GPU memory to GPU memory, from GPU memory to host memory and from
// host memory to GPU memory.

#include "realm.h"
#include "realm/cmdline.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace Realm;

Logger log_app("app");

enum
{
  TOP_LEVEL_TASK = Processor::TASK_ID_FIRST_AVAILABLE + 0,
};

enum
{
  FID_PRE = 100,
  FID_DATA,
  FID_POST,
};

// An instance: its dimension order and the padding before and after the field in each
// element (no padding: a structure of arrays).
template <int N>
struct Layout {
  int dim_order[N];
  size_t pre, post;
};

template <int N>
static RegionInstance make_instance(Memory mem, const Rect<N> &bounds, const Layout<N> &l,
                                    size_t field_size)
{
  InstanceLayoutConstraints ilc;
  ilc.field_groups.resize(1);
  auto add_field = [&ilc](FieldID fid, size_t offset, size_t size) {
    InstanceLayoutConstraints::FieldInfo fi;
    fi.field_id = fid;
    fi.fixed_offset = true;
    fi.offset = offset;
    fi.size = size;
    fi.alignment = 1; // no rounding of the element size
    ilc.field_groups[0].push_back(fi);
  };
  if(l.pre > 0)
    add_field(FID_PRE, 0, l.pre);
  add_field(FID_DATA, l.pre, field_size);
  if(l.post > 0)
    add_field(FID_POST, l.pre + field_size, l.post);
  std::unique_ptr<InstanceLayoutGeneric> ilg(
      InstanceLayoutGeneric::choose_instance_layout<N, int>(IndexSpace<N>(bounds), ilc,
                                                            l.dim_order));
  RegionInstance inst = RegionInstance::NO_INST;
  RegionInstance::create_instance(inst, mem, *ilg, ProfilingRequestSet()).wait();
  return inst;
}

template <int N>
static void copy_data(const Rect<N> &bounds, RegionInstance src, RegionInstance dst,
                      size_t field_size)
{
  std::vector<CopySrcDstField> srcs(1), dsts(1);
  srcs[0].set_field(src, FID_DATA, field_size);
  dsts[0].set_field(dst, FID_DATA, field_size);
  IndexSpace<N>(bounds).copy(srcs, dsts, ProfilingRequestSet()).wait();
}

// The address of the field of the element at p, in CPU-accessible memory
template <int N>
static unsigned char *element(RegionInstance inst, const Point<N> &p)
{
  const InstanceLayout<N, int> *il =
      dynamic_cast<const InstanceLayout<N, int> *>(inst.get_layout());
  assert(il != nullptr);
  const InstanceLayoutGeneric::FieldLayout &fl = il->fields.at(FID_DATA);
  const AffineLayoutPiece<N, int> *piece =
      dynamic_cast<const AffineLayoutPiece<N, int> *>(
          il->piece_lists[fl.list_idx].pieces[0]);
  assert(piece != nullptr);
  size_t offset = piece->offset + fl.rel_offset;
  for(int d = 0; d < N; d++)
    offset += size_t(p[d]) * piece->strides[d];
  return static_cast<unsigned char *>(inst.pointer_untyped(0, il->bytes_used)) + offset;
}

template <int N>
static unsigned char pattern(const Point<N> &p, size_t k)
{
  uint32_t h = 2166136261u;
  for(int d = 0; d < N; d++)
    h = (h ^ uint32_t(p[d])) * 16777619u;
  h = (h ^ uint32_t(k)) * 16777619u;
  return static_cast<unsigned char>(h ^ (h >> 8) ^ (h >> 16));
}

// Copies from an instance with layout `from` in `src_mem` to one with layout `to` in
// `dst_mem`; returns the number of wrong bytes.
template <int N>
static size_t run(Memory host, Memory src_mem, Memory dst_mem, const Rect<N> &bounds,
                  size_t field_size, const Layout<N> &from, const Layout<N> &to,
                  const std::string &what)
{
  RegionInstance hsrc = make_instance(host, bounds, from, field_size);
  RegionInstance hdst = make_instance(host, bounds, to, field_size);
  for(PointInRectIterator<N> pir(bounds); pir.valid; pir.step()) {
    unsigned char *s = element(hsrc, pir.p), *d = element(hdst, pir.p);
    for(size_t k = 0; k < field_size; k++) {
      s[k] = pattern(pir.p, k);
      d[k] = 0;
    }
  }
  // stage the source in src_mem and the destination in dst_mem, in their own layouts
  RegionInstance src = hsrc, dst = hdst;
  if(src_mem != host) {
    src = make_instance(src_mem, bounds, from, field_size);
    copy_data(bounds, hsrc, src, field_size);
  }
  if(dst_mem != host) {
    dst = make_instance(dst_mem, bounds, to, field_size);
    copy_data(bounds, hdst, dst, field_size);
  }
  copy_data(bounds, src, dst, field_size); // the transposing copy
  if(dst != hdst)
    copy_data(bounds, dst, hdst, field_size);

  size_t errors = 0;
  for(PointInRectIterator<N> pir(bounds); pir.valid; pir.step()) {
    const unsigned char *d = element(hdst, pir.p);
    for(size_t k = 0; k < field_size; k++)
      if(d[k] != pattern(pir.p, k)) {
        if(errors++ == 0)
          log_app.error() << "FAILED " << what << ": point " << pir.p << " byte " << k;
      }
  }
  if(src != hsrc)
    src.destroy();
  if(dst != hdst)
    dst.destroy();
  hsrc.destroy();
  hdst.destroy();
  return errors;
}

static void top_level_task(const void *args, size_t arglen, const void *userdata,
                           size_t userlen, Processor p)
{
  Machine machine = Machine::get_machine();
  Memory fb = Machine::MemoryQuery(machine)
                  .local_address_space()
                  .only_kind(Memory::GPU_FB_MEM)
                  .first();
  Memory host = Machine::MemoryQuery(machine)
                    .local_address_space()
                    .only_kind(Memory::SYSTEM_MEM)
                    .first();
  if(!fb.exists() || !host.exists()) {
    std::cout << "no GPU framebuffer or system memory (run with -ll:gpu), skipping"
              << std::endl;
    Runtime::get_runtime().shutdown(Processor::get_current_finish_event(), 77);
    return;
  }

  int cases = 0, failed = 0;
  struct Path {
    const char *name;
    Memory src, dst;
  };
  const Path paths[] = {{"d2d", fb, fb}, {"d2h", fb, host}, {"h2d", host, fb}};
  static const size_t field_sizes[] = {2, 4, 8, 16};
  for(const Path &path : paths)
    for(size_t f : field_sizes)
      // element sizes of f + 1, f + 2 and f + f/2 + 1 bytes, with and without padding
      // before the field
      for(size_t post : {size_t(1), size_t(2), f / 2 + 1})
        for(size_t pre : {size_t(0), size_t(1)})
          for(bool aos_first : {true, false}) {
            Layout<2> aos = {{0, 1}, pre, post}; // x fastest, padded
            Layout<2> soa = {{1, 0}, 0, 0};      // y fastest
            std::ostringstream what;
            what << path.name << " 2D field=" << f << " pre=" << pre << " post=" << post
                 << (aos_first ? " aos->soa" : " soa->aos");
            const Rect<2> bounds(Point<2>(0, 2), Point<2>(47, 30));
            size_t errors =
                run<2>(host, path.src, path.dst, bounds, f, aos_first ? aos : soa,
                       aos_first ? soa : aos, what.str());
            cases++;
            failed += (errors > 0) ? 1 : 0;
          }
#if REALM_MAX_DIM >= 3
  for(const Path &path : paths)
    for(size_t f : field_sizes) {
      Layout<3> aos = {{0, 1, 2}, 0, f / 2 + 1};
      Layout<3> soa = {{2, 0, 1}, 0, 0};
      std::ostringstream what;
      what << path.name << " 3D field=" << f << " post=" << (f / 2 + 1);
      const Rect<3> bounds(Point<3>(0, 1, 2), Point<3>(31, 13, 9));
      size_t errors = run<3>(host, path.src, path.dst, bounds, f, aos, soa, what.str());
      cases++;
      failed += (errors > 0) ? 1 : 0;
    }
  for(const Path &path : paths) {
    Layout<3> xyz = {{0, 1, 2}, 0, 0};
    Layout<3> xzy = {{0, 2, 1}, 0, 0};
    std::ostringstream what;
    what << path.name << " 3D field=1 rows of 47 bytes";
    const Rect<3> bounds(Point<3>(0, 0, 0), Point<3>(46, 5, 7));
    size_t errors = run<3>(host, path.src, path.dst, bounds, 1, xyz, xzy, what.str());
    cases++;
    failed += (errors > 0) ? 1 : 0;
  }
#endif
  std::cout << "gpu_transpose_padded: " << cases << " cases, " << failed << " failed"
            << std::endl;
  Runtime::get_runtime().shutdown(Processor::get_current_finish_event(),
                                  (failed > 0) ? 1 : 0);
}

int main(int argc, char **argv)
{
  Runtime rt;
  rt.init(&argc, &argv);
  Processor::register_task_by_kind(Processor::LOC_PROC, false /*!global*/, TOP_LEVEL_TASK,
                                   CodeDescriptor(top_level_task), ProfilingRequestSet())
      .wait();
  Processor p = Machine::ProcessorQuery(Machine::get_machine())
                    .only_kind(Processor::LOC_PROC)
                    .first();
  assert(p.exists());
  rt.collective_spawn(p, TOP_LEVEL_TASK, 0, 0);
  return rt.wait_for_shutdown();
}
