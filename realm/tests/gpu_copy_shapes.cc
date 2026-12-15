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

// Copies randomly shaped data within a GPU, between GPUs and between a GPU and host
// memory, and checks every byte of each destination instance: the copied elements must
// hold the source's values and every other byte must be unchanged.  The shapes aim at
// the GPU modules' affine copy kernels: 1D to 3D index spaces, dense or made of many
// rectangles (so that kernel launches carry batches of up to MAX_NUM_RECTS rectangles
// and more than one launch is needed), elements whose size, offset and padding select
// every kernel element size from 1 to 16 bytes, row widths at and around multiples of 64
// elements, padded instance bounds and, with -large, row pitches on both sides of 2^26
// bytes.  Run it with different -cuda:host_copy_blocks_per_sm or -hip:host_copy_blocks
// settings to vary the grids of host copies.
//
// With -transpose 1, 30% of the random cases also give the two sides different
// dimension orders.  Those copies take the transpose path instead of the affine copy
// kernels, so they are off by default.
//
// Options: -seed S, -cases N (random cases), -large 0|1, -transpose 0|1, -only I (run
// only case I), -verbose 0|1.

#include "realm.h"
#include "realm/cmdline.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace Realm;

Logger log_app("app");

enum
{
  TOP_LEVEL_TASK = Processor::TASK_ID_FIRST_AVAILABLE + 0,
};

// Every byte of an element belongs to a field: the data field, which the tested copy
// moves, and the padding around it, which only the setup and check copies move.
enum
{
  FID_PRE = 100,
  FID_DATA,
  FID_POST,
};

namespace TestConfig {
  unsigned seed = 12345;
  int cases = 200;
  bool large = false;
  bool transpose = false;
  int only = -1;
  bool verbose = false;
  // largest instance of a random case
  size_t max_inst_bytes = 16 << 20;
}; // namespace TestConfig

// what every byte of a destination instance holds before the copy
static const unsigned char SENTINEL = 0xa5;

// Byte k of the source element at p.  Never SENTINEL, so a missing write shows.
template <int N>
static unsigned char pattern(int salt, const Point<N> &p, size_t k)
{
  uint64_t h = 0x9e3779b97f4a7c15ULL * uint64_t(salt + 1);
  for(int d = 0; d < N; d++)
    h = (h ^ uint64_t(uint32_t(p[d]))) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ uint64_t(k)) * 0x94d049bb133111ebULL;
  h ^= h >> 31;
  const unsigned char v = static_cast<unsigned char>(h >> 24);
  return (v == SENTINEL) ? 0x5a : v;
}

template <int N>
struct InstSpec {
  Rect<N> bounds;
  int dim_order[N];
  size_t pre = 0, post = 0; // padding bytes before and after the data in an element

  size_t bytes(size_t field_size) const
  {
    return bounds.volume() * (pre + field_size + post);
  }
};

template <int N>
struct Case {
  int id = 0;
  std::string path; // d2d, p2p, h2d or d2h
  size_t field_size = 0;
  InstSpec<N> src, dst;
  std::vector<Rect<N>> rects; // disjoint, inside both instances' bounds

  std::string describe() const
  {
    std::ostringstream os;
    os << "case " << id << ": path=" << path << " dim=" << N << " field=" << field_size
       << " rects=" << rects.size();
    Rect<N> bbox = rects[0];
    size_t vol = 0;
    for(const Rect<N> &r : rects) {
      bbox = bbox.union_bbox(r);
      vol += r.volume();
    }
    os << " bbox=" << bbox << " volume=" << vol;
    auto side = [&os](const char *name, const InstSpec<N> &s) {
      os << " " << name << "={bounds=" << s.bounds << " order=";
      for(int d = 0; d < N; d++)
        os << s.dim_order[d];
      os << " pre=" << s.pre << " post=" << s.post << "}";
    };
    side("src", src);
    side("dst", dst);
    return os.str();
  }
};

template <int N>
static RegionInstance make_instance(Memory mem, const InstSpec<N> &s, size_t field_size)
{
  InstanceLayoutConstraints ilc;
  ilc.field_groups.resize(1);
  auto add_field = [&ilc](FieldID fid, size_t offset, size_t size) {
    InstanceLayoutConstraints::FieldInfo fi;
    fi.field_id = fid;
    fi.fixed_offset = true;
    fi.offset = offset;
    fi.size = size;
    fi.alignment = 1; // the data field is unaligned when the padding before it is
    ilc.field_groups[0].push_back(fi);
  };
  if(s.pre > 0)
    add_field(FID_PRE, 0, s.pre);
  add_field(FID_DATA, s.pre, field_size);
  if(s.post > 0)
    add_field(FID_POST, s.pre + field_size, s.post);
  std::unique_ptr<InstanceLayoutGeneric> ilg(
      InstanceLayoutGeneric::choose_instance_layout<N, int>(IndexSpace<N>(s.bounds), ilc,
                                                            s.dim_order));
  RegionInstance inst;
  RegionInstance::create_instance(inst, mem, *ilg, ProfilingRequestSet()).wait();
  return inst;
}

// Every field of an instance (so that a copy of all of them covers every byte)
template <int N>
static std::vector<std::pair<FieldID, size_t>> all_fields(const InstSpec<N> &s,
                                                          size_t field_size)
{
  std::vector<std::pair<FieldID, size_t>> f;
  if(s.pre > 0)
    f.push_back({FID_PRE, s.pre});
  f.push_back({FID_DATA, field_size});
  if(s.post > 0)
    f.push_back({FID_POST, s.post});
  return f;
}

template <int N>
static void copy_fields(const IndexSpace<N> &is, RegionInstance src, RegionInstance dst,
                        const std::vector<std::pair<FieldID, size_t>> &fields)
{
  std::vector<CopySrcDstField> srcs(fields.size()), dsts(fields.size());
  for(size_t i = 0; i < fields.size(); i++) {
    srcs[i].set_field(src, fields[i].first, fields[i].second);
    dsts[i].set_field(dst, fields[i].first, fields[i].second);
  }
  is.copy(srcs, dsts, ProfilingRequestSet()).wait();
}

// The data field of an instance in CPU-accessible memory
template <int N>
struct HostField {
  unsigned char *base = nullptr;
  size_t bytes = 0, offset = 0;
  size_t strides[N];

  HostField(RegionInstance inst)
  {
    const InstanceLayout<N, int> *il =
        dynamic_cast<const InstanceLayout<N, int> *>(inst.get_layout());
    assert(il != nullptr);
    const InstanceLayoutGeneric::FieldLayout &fl = il->fields.at(FID_DATA);
    const InstancePieceList<N, int> &pl = il->piece_lists[fl.list_idx];
    assert(pl.pieces.size() == 1);
    const AffineLayoutPiece<N, int> *piece =
        dynamic_cast<const AffineLayoutPiece<N, int> *>(pl.pieces[0]);
    assert(piece != nullptr);
    bytes = il->bytes_used;
    base = static_cast<unsigned char *>(inst.pointer_untyped(0, bytes));
    assert(base != nullptr);
    offset = piece->offset + fl.rel_offset;
    for(int d = 0; d < N; d++)
      strides[d] = piece->strides[d];
  }

  // (coordinates are never negative here)
  unsigned char *at(const Point<N> &p) const
  {
    size_t o = offset;
    for(int d = 0; d < N; d++)
      o += size_t(p[d]) * strides[d];
    assert(o < bytes);
    return base + o;
  }
};

struct Mems {
  Memory host;
  std::vector<Memory> fbs;
};

template <int N>
static bool run_case(const Mems &m, const Case<N> &c)
{
  const size_t F = c.field_size;
  const bool src_gpu = (c.path != "h2d");
  const bool dst_gpu = (c.path != "d2h");
  if(TestConfig::verbose)
    std::cout << c.describe() << std::endl;

  IndexSpace<N> domain =
      (c.rects.size() == 1) ? IndexSpace<N>(c.rects[0]) : IndexSpace<N>(c.rects, true);
  domain.make_valid().wait();

  // The source's values are written only at the copied points, and every byte of the
  // destination starts out as SENTINEL.
  RegionInstance hsrc = make_instance(m.host, c.src, F);
  RegionInstance hdst = make_instance(m.host, c.dst, F);
  HostField<N> hs(hsrc), hd(hdst);
  for(const Rect<N> &r : c.rects)
    for(PointInRectIterator<N> pir(r); pir.valid; pir.step())
      for(size_t k = 0; k < F; k++)
        hs.at(pir.p)[k] = pattern(c.id, pir.p, k);
  memset(hd.base, SENTINEL, hd.bytes);

  RegionInstance from = hsrc, to = hdst;
  RegionInstance gsrc = RegionInstance::NO_INST, gdst = RegionInstance::NO_INST;
  if(src_gpu) {
    gsrc = make_instance(m.fbs[0], c.src, F);
    copy_fields(domain, hsrc, gsrc, {{FID_DATA, F}});
    from = gsrc;
  }
  if(dst_gpu) {
    gdst = make_instance(m.fbs[(c.path == "p2p") ? 1 : 0], c.dst, F);
    copy_fields(IndexSpace<N>(c.dst.bounds), hdst, gdst, all_fields(c.dst, F));
    to = gdst;
  }

  // the copy under test
  copy_fields(domain, from, to, {{FID_DATA, F}});

  if(dst_gpu)
    copy_fields(IndexSpace<N>(c.dst.bounds), gdst, hdst, all_fields(c.dst, F));

  // Check the copied bytes, putting the sentinel back as we go, and then that every
  // byte of the destination holds the sentinel.
  size_t errors = 0;
  auto report = [&](const std::string &what) {
    if(errors == 0)
      log_app.error() << "FAILED " << c.describe();
    if(errors < 10)
      log_app.error() << "  " << what;
    errors++;
  };
  for(const Rect<N> &r : c.rects)
    for(PointInRectIterator<N> pir(r); pir.valid; pir.step()) {
      unsigned char *e = hd.at(pir.p);
      for(size_t k = 0; k < F; k++) {
        const unsigned char want = pattern(c.id, pir.p, k);
        if(e[k] != want) {
          std::ostringstream os;
          os << "point " << pir.p << " byte " << k << ": got " << unsigned(e[k])
             << ", expected " << unsigned(want);
          report(os.str());
        }
        e[k] = SENTINEL;
      }
    }
  for(size_t i = 0; i < hd.bytes; i++)
    if(hd.base[i] != SENTINEL) {
      std::ostringstream os;
      os << "byte " << i << " of the destination outside the copy was overwritten ("
         << unsigned(hd.base[i]) << ")";
      report(os.str());
    }
  if(errors > 0)
    log_app.error() << "  " << errors << " wrong bytes in case " << c.id;

  hsrc.destroy();
  hdst.destroy();
  if(gsrc.exists())
    gsrc.destroy();
  if(gdst.exists())
    gdst.destroy();
  if(!domain.dense())
    domain.destroy();
  return errors == 0;
}

typedef std::mt19937_64 Rng;

// uniform in [lo, hi]
static size_t rnd(Rng &rng, size_t lo, size_t hi)
{
  return std::uniform_int_distribution<size_t>(lo, hi)(rng);
}

// Width of a copy in its first dimension: mostly near the tile width of 64 elements.
static size_t random_width(Rng &rng)
{
  switch(rnd(rng, 0, 12)) {
  case 0:
    return 1;
  case 1:
    return rnd(rng, 2, 32);
  case 2:
  case 3:
    return rnd(rng, 33, 63);
  case 4:
    return 64;
  case 5:
    return rnd(rng, 65, 70);
  case 6:
    return 128;
  case 7:
    return rnd(rng, 127, 131);
  case 8:
    return rnd(rng, 190, 260);
  case 9:
    return rnd(rng, 1000, 5000);
  case 10:
    // big enough to need more blocks than fit on the GPU at once
    return rnd(rng, 100000, 1000000);
  default:
    return rnd(rng, 1, 300);
  }
}

template <int N>
static void random_order(Rng &rng, int order[N])
{
  for(int d = 0; d < N; d++)
    order[d] = d;
  if(rnd(rng, 0, 9) < 3)
    std::shuffle(order, order + N, rng);
}

template <int N>
static InstSpec<N> random_inst(Rng &rng, const Rect<N> &bbox, size_t field_size)
{
  InstSpec<N> s;
  for(int d = 0; d < N; d++) {
    // extra elements on each side of the copy, which change the pitches
    size_t below = 0, above = 0;
    switch(rnd(rng, 0, 3)) {
    case 0:
    case 1:
      break;
    case 2:
      below = rnd(rng, 0, 3);
      above = rnd(rng, 0, 3);
      break;
    default:
      below = rnd(rng, 0, 64);
      above = rnd(rng, 0, 64);
      break;
    }
    s.bounds.lo[d] = bbox.lo[d] - int(std::min<size_t>(below, bbox.lo[d]));
    s.bounds.hi[d] = bbox.hi[d] + int(above);
  }
  random_order<N>(rng, s.dim_order);
  if(rnd(rng, 0, 1) == 1) {
    // array of structures: padding around the data
    s.pre = rnd(rng, 0, 2 * field_size);
    s.post = rnd(rng, 0, 2 * field_size);
  }
  return s;
}

// Splits [lo, hi] into at most `pieces` consecutive ranges.
static std::vector<std::pair<int, int>> split(Rng &rng, int lo, int hi, size_t pieces)
{
  std::vector<int> cuts;
  const size_t n = std::min<size_t>(pieces, size_t(hi - lo + 1));
  for(size_t i = 1; i < n; i++)
    cuts.push_back(lo + int(rnd(rng, 1, size_t(hi - lo))));
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  std::vector<std::pair<int, int>> ranges;
  int start = lo;
  for(int c : cuts) {
    ranges.push_back({start, c - 1});
    start = c;
  }
  ranges.push_back({start, hi});
  return ranges;
}

template <int N>
static Case<N> random_case(Rng &rng, int id, bool have_peer)
{
  Case<N> c;
  c.id = id;
  static const size_t sizes[] = {1, 2, 4, 8, 16};
  c.field_size = sizes[rnd(rng, 0, 4)];
  static const char *paths[] = {"d2d", "h2d", "d2h", "p2p"};
  c.path = paths[rnd(rng, 0, have_peer ? 3 : 2)];

  // the copy's bounding box, of at most 2^20 elements and a fifth of the largest
  // instance
  const size_t max_vol =
      std::min<size_t>(size_t(1) << 20, TestConfig::max_inst_bytes / (5 * c.field_size));
  Rect<N> bbox;
  size_t vol = 1;
  for(int d = 0; d < N; d++) {
    size_t e = (d == 0) ? random_width(rng) : rnd(rng, 1, (N == 2) ? 300 : 40);
    e = std::max<size_t>(1, std::min<size_t>(e, max_vol / vol));
    vol *= e;
    bbox.lo[d] = int(rnd(rng, 0, 5));
    bbox.hi[d] = bbox.lo[d] + int(e) - 1;
  }

  for(int attempt = 0;; attempt++) {
    c.src = random_inst<N>(rng, bbox, c.field_size);
    c.dst = random_inst<N>(rng, bbox, c.field_size);
    if(!TestConfig::transpose || (rnd(rng, 0, 9) < 7))
      std::copy(c.src.dim_order, c.src.dim_order + N, c.dst.dim_order);
    if((c.src.bytes(c.field_size) <= TestConfig::max_inst_bytes) &&
       (c.dst.bytes(c.field_size) <= TestConfig::max_inst_bytes))
      break;
    if(attempt == 20) {
      // too much padding keeps coming up: no padding at all
      for(InstSpec<N> *s : {&c.src, &c.dst}) {
        s->bounds = bbox;
        s->pre = s->post = 0;
      }
      break;
    }
  }

  if(rnd(rng, 0, 1) == 0) {
    c.rects.push_back(bbox);
  } else {
    // A grid of disjoint blocks over the bounding box, each kept or dropped, for up to
    // a few times MAX_NUM_RECTS rectangles.
    std::vector<std::vector<std::pair<int, int>>> ranges(N);
    for(int d = 0; d < N; d++) {
      size_t pieces = (N == 1) ? 160 : ((d == N - 1) ? 40 : 4);
      ranges[d] = split(rng, bbox.lo[d], bbox.hi[d], rnd(rng, 1, pieces));
    }
    const size_t keep = rnd(rng, 3, 10);
    std::vector<size_t> idx(N, 0);
    while(true) {
      if(rnd(rng, 0, 9) < keep) {
        Rect<N> r;
        for(int d = 0; d < N; d++) {
          r.lo[d] = ranges[d][idx[d]].first;
          r.hi[d] = ranges[d][idx[d]].second;
        }
        c.rects.push_back(r);
      }
      int d = 0;
      while((d < N) && (++idx[d] == ranges[d].size()))
        idx[d++] = 0;
      if(d == N)
        break;
    }
    if(c.rects.empty())
      c.rects.push_back(bbox);
  }
  return c;
}

// Rows of a few elements whose pitch is just below, or at, 2^26 bytes, on either side.
// The HIP tile kernel packs several narrow rows into one tile only while both pitches
// are below 2^26 bytes.
static std::vector<Case<2>> large_cases(int first_id, bool have_peer)
{
  std::vector<Case<2>> cases;
  int id = first_id;
  static const size_t sizes[] = {1, 4, 16};
  static const int widths[] = {1, 5, 33, 64, 65};
  static const char *paths[] = {"d2d", "h2d", "d2h", "p2p"};
  for(size_t f : sizes)
    for(int w : widths)
      for(int combo = 0; combo < 4; combo++) {
        Case<2> c;
        c.id = id++;
        c.field_size = f;
        c.path = paths[c.id % (have_peer ? 4 : 3)];
        const int x0 = 3; // an unaligned first column
        c.rects.push_back(Rect<2>(Point<2>(x0, 0), Point<2>(x0 + w - 1, 1)));
        auto side = [f](InstSpec<2> &s, bool at_limit) {
          const int row = int((size_t(1) << 26) / f) - (at_limit ? 0 : 1);
          s.bounds = Rect<2>(Point<2>(0, 0), Point<2>(row - 1, 1));
          s.dim_order[0] = 0;
          s.dim_order[1] = 1;
        };
        side(c.src, (combo & 1) != 0);
        side(c.dst, (combo & 2) != 0);
        cases.push_back(c);
      }
  return cases;
}

static void top_level_task(const void *args, size_t arglen, const void *userdata,
                           size_t userlen, Processor p)
{
  Machine machine = Machine::get_machine();
  Mems m;
  Machine::MemoryQuery fbq =
      Machine::MemoryQuery(machine).local_address_space().only_kind(Memory::GPU_FB_MEM);
  for(Machine::MemoryQuery::iterator it = fbq.begin(); it; ++it)
    if((*it).capacity() > 0)
      m.fbs.push_back(*it);
  // the largest local system memory
  Machine::MemoryQuery hq =
      Machine::MemoryQuery(machine).local_address_space().only_kind(Memory::SYSTEM_MEM);
  for(Machine::MemoryQuery::iterator it = hq.begin(); it; ++it)
    if(!m.host.exists() || ((*it).capacity() > m.host.capacity()))
      m.host = *it;
  if(m.fbs.empty() || !m.host.exists()) {
    std::cout << "no GPU framebuffer or system memory (run with -ll:gpu), skipping"
              << std::endl;
    Runtime::get_runtime().shutdown(Processor::get_current_finish_event(), 77);
    return;
  }
  const bool have_peer = (m.fbs.size() > 1);
  std::cout << "gpu_copy_shapes: seed=" << TestConfig::seed
            << " cases=" << TestConfig::cases << " large=" << TestConfig::large
            << " transpose=" << TestConfig::transpose << " fbs=" << m.fbs.size()
            << " host=" << m.host << std::endl;

  Rng rng(TestConfig::seed);
  int run = 0, failed = 0;
  auto want = [](int id) { return (TestConfig::only < 0) || (TestConfig::only == id); };
  for(int i = 0; i < TestConfig::cases; i++) {
    const int dim = 1 + int(rnd(rng, 0, std::min(REALM_MAX_DIM, 3) - 1));
    bool ok = true;
    if(dim == 1) {
      Case<1> c = random_case<1>(rng, i, have_peer);
      if(!want(i))
        continue;
      ok = run_case(m, c);
    }
#if REALM_MAX_DIM >= 2
    else if(dim == 2) {
      Case<2> c = random_case<2>(rng, i, have_peer);
      if(!want(i))
        continue;
      ok = run_case(m, c);
    }
#endif
#if REALM_MAX_DIM >= 3
    else {
      Case<3> c = random_case<3>(rng, i, have_peer);
      if(!want(i))
        continue;
      ok = run_case(m, c);
    }
#endif
    run++;
    failed += ok ? 0 : 1;
  }
#if REALM_MAX_DIM >= 2
  if(TestConfig::large) {
    for(const Case<2> &c : large_cases(TestConfig::cases, have_peer)) {
      if(!want(c.id))
        continue;
      run++;
      failed += run_case(m, c) ? 0 : 1;
    }
  }
#endif
  std::cout << "gpu_copy_shapes: " << run << " cases, " << failed << " failed"
            << std::endl;
  Runtime::get_runtime().shutdown(Processor::get_current_finish_event(),
                                  (failed > 0) ? 1 : 0);
}

int main(int argc, char **argv)
{
  Runtime rt;
  rt.init(&argc, &argv);

  CommandLineParser cp;
  cp.add_option_int("-seed", TestConfig::seed)
      .add_option_int("-cases", TestConfig::cases)
      .add_option_bool("-large", TestConfig::large)
      .add_option_bool("-transpose", TestConfig::transpose)
      .add_option_int("-only", TestConfig::only)
      .add_option_bool("-verbose", TestConfig::verbose);
  if(!cp.parse_command_line(argc, const_cast<const char **>(argv))) {
    log_app.error() << "invalid gpu_copy_shapes arguments";
    return 1;
  }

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
