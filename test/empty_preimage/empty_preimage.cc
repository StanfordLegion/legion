/* Copyright 2026 Stanford University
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

// Tests that a copy which ends up copying nothing (an indirect copy whose
// preimages are all empty, or a copy or gather between disjoint index
// spaces) still orders later users of its destination after the
// destination's previous writer, and that traced replays of indirect copies
// use the preimages they compute.
//
//   empty_preimage [-n N] [-iters K] [-delay MS] [-pdelay MS]
//                  [-kind gather|scatter|copy|disjoint] [-mode alt|empty|full]
//                  [-trace 0|1] -ll:cpu 3
//
// Each iteration i of the loop (one physical trace unless -trace 0):
//   W  (on the second CPU) sleeps -delay ms, then writes D[j] = wval(i, j).
//   P  (on the third CPU) sleeps -pdelay ms, then writes the pointers:
//      PTR[j] = j (in range) or N + j (out of range), see -mode.
//   C  -kind gather: D[j] = S[PTR[j]]; scatter: D[PTR[j]] = S[j]; both allow
//      out-of-range pointers and the mapper asks for preimages, so with
//      every pointer out of range all preimages are empty and C copies
//      nothing. -kind copy: a copy into D from a region whose index space
//      is disjoint from D's, which never copies anything. -kind disjoint: a
//      gather D[j] = S[PTR'[j]] whose pointers PTR' are in a region whose
//      index space is disjoint from D's, so the copy is empty before any
//      preimage is computed; P then writes S (the same values) instead of
//      the pointers, see -pdelay.
//   T  (on the third CPU) reads D and counts the points that are not S[j]
//      (pointers in range) or wval(i, j) (nothing copied).
// T depends on W only through C: C's destination user covers W's, so the
// physical analysis (and the trace template) orders T after C alone.
// -mode empty: pointers always out of range; alt: in range on even
// iterations (the trace records a real copy) and out of range on odd ones;
// full: always in range. -pdelay keeps P's preimage pending when C maps,
// so that C completes in a deferred stage, which shows the bug without
// tracing (-trace 0). With -kind disjoint it keeps C's source pending when
// C and T map: an untraced empty gather completes with its own source
// precondition, and if that has already triggered, T finds C's user done
// and orders itself after W anyway, so it needs -pdelay to show the bug.
// (An empty scatter or full indirection already completes after its
// destination's previous writer, so -kind disjoint is a gather only.)
// The test relies on W still sleeping when T runs: it cannot fail with a
// correct runtime, but may miss a broken one on a loaded machine.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "legion.h"
#include "mappers/default_mapper.h"
#include "realm/cmdline.h"

using namespace Legion;
using namespace Legion::Mapping;

enum {
  TOP_TASK_ID,
  INIT_TASK_ID,
  WRITE_TASK_ID,
  PTR_TASK_ID,
  SRC_TASK_ID,
  CHECK_TASK_ID,
};

enum {
  FID_D = 1,
  FID_PTR = 2,
  FID_S = 3,
};

enum Mode {
  MODE_ALT,
  MODE_EMPTY,
  MODE_FULL,
};

enum Kind {
  KIND_GATHER,
  KIND_SCATTER,
  KIND_COPY,
  KIND_DISJOINT,
};

namespace Config {
  long n = 1024;
  int iters = 20, delay_ms = 100, pdelay_ms = 0, trace = 1;
  Mode mode = MODE_ALT;
  Kind kind = KIND_GATHER;
};  // namespace Config

struct IterArgs {
  int iter;
  int delay_ms;
};

// Whether the pointers are in range in iteration iter
static bool in_range(int iter)
{
  return (Config::mode == MODE_FULL) ||
         ((Config::mode == MODE_ALT) && ((iter % 2) == 0));
}

// Whether C copies anything in iteration iter
static bool copies(int iter)
{
  return (Config::kind != KIND_COPY) && (Config::kind != KIND_DISJOINT) &&
         in_range(iter);
}

static long wval(int iter, long j)
{
  return 1000000L * (iter + 1) + j;
}

static long sval(long j)
{
  return -(7 * j + 3);
}

static void init_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const FieldAccessor<LEGION_WRITE_DISCARD, long, 1> s(regions[0], FID_S);
  const Rect<1> rect = runtime->get_index_space_domain(
      ctx, task->regions[0].region.get_index_space());
  for (PointInRectIterator<1> p(rect); p(); p++) s[*p] = sval((*p)[0]);
}

// W: the slow previous writer of D
static void write_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const IterArgs& args = *static_cast<const IterArgs*>(task->args);
  usleep(1000 * args.delay_ms);
  const FieldAccessor<LEGION_READ_WRITE, long, 1> d(regions[0], FID_D);
  const Rect<1> rect = runtime->get_index_space_domain(
      ctx, task->regions[0].region.get_index_space());
  for (PointInRectIterator<1> p(rect); p(); p++)
    d[*p] = wval(args.iter, (*p)[0]);
}

// P: the pointers of the gather or scatter
static void ptr_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const IterArgs& args = *static_cast<const IterArgs*>(task->args);
  usleep(1000 * args.delay_ms);
  const FieldAccessor<LEGION_READ_WRITE, Point<1>, 1> ptr(regions[0], FID_PTR);
  const Rect<1> rect = runtime->get_index_space_domain(
      ctx, task->regions[0].region.get_index_space());
  const long offset = in_range(args.iter) ? 0 : Config::n;
  for (PointInRectIterator<1> p(rect); p(); p++)
    ptr[*p] = Point<1>(offset + (*p)[0]);
}

// P with -kind disjoint: rewrites the gather's source S with the same values
static void src_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const IterArgs& args = *static_cast<const IterArgs*>(task->args);
  usleep(1000 * args.delay_ms);
  const FieldAccessor<LEGION_WRITE_DISCARD, long, 1> s(regions[0], FID_S);
  const Rect<1> rect = runtime->get_index_space_domain(
      ctx, task->regions[0].region.get_index_space());
  for (PointInRectIterator<1> p(rect); p(); p++) s[*p] = sval((*p)[0]);
}

// T: reads D after C and returns the number of wrong points
static int check_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const IterArgs& args = *static_cast<const IterArgs*>(task->args);
  const FieldAccessor<LEGION_READ_ONLY, long, 1> d(regions[0], FID_D);
  const FieldAccessor<LEGION_READ_ONLY, long, 1> s(regions[1], FID_S);
  const Rect<1> rect = runtime->get_index_space_domain(
      ctx, task->regions[0].region.get_index_space());
  const bool copied = copies(args.iter);
  int wrong = 0;
  for (PointInRectIterator<1> p(rect); p(); p++)
  {
    const long expected = copied ? s[*p] : wval(args.iter, (*p)[0]);
    if (d[*p] != expected)
      wrong++;
  }
  return wrong;
}

static void top_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const long n = Config::n;
  const IndexSpace is = runtime->create_index_space(ctx, Rect<1>(0, n - 1));
  // For -kind copy and disjoint: a source or pointers whose index space is
  // disjoint from D's
  const IndexSpace is_far =
      runtime->create_index_space(ctx, Rect<1>(n, 2 * n - 1));
  const FieldSpace fs_d = runtime->create_field_space(ctx);
  {
    FieldAllocator fa = runtime->create_field_allocator(ctx, fs_d);
    fa.allocate_field(sizeof(long), FID_D);
    fa.allocate_field(sizeof(Point<1>), FID_PTR);
  }
  const FieldSpace fs_s = runtime->create_field_space(ctx);
  {
    FieldAllocator fa = runtime->create_field_allocator(ctx, fs_s);
    fa.allocate_field(sizeof(long), FID_S);
  }
  const LogicalRegion lr_d = runtime->create_logical_region(ctx, is, fs_d);
  const LogicalRegion lr_s = runtime->create_logical_region(ctx, is, fs_s);
  const LogicalRegion lr_far =
      runtime->create_logical_region(ctx, is_far, fs_s);
  const LogicalRegion lr_ptr_far =
      runtime->create_logical_region(ctx, is_far, fs_d);
  runtime->fill_field<long>(ctx, lr_d, lr_d, FID_D, -1);
  runtime->fill_field<Point<1> >(ctx, lr_d, lr_d, FID_PTR, Point<1>(0));
  runtime->fill_field<long>(ctx, lr_far, lr_far, FID_S, 42);
  runtime->fill_field<Point<1> >(
      ctx, lr_ptr_far, lr_ptr_far, FID_PTR, Point<1>(0));
  {
    TaskLauncher launcher(INIT_TASK_ID, TaskArgument());
    launcher.add_region_requirement(
        RegionRequirement(lr_s, LEGION_WRITE_DISCARD, LEGION_EXCLUSIVE, lr_s));
    launcher.add_field(0, FID_S);
    runtime->execute_task(ctx, launcher);
  }
  runtime->issue_execution_fence(ctx).wait();

  std::vector<Future> checks;
  for (int iter = 0; iter < Config::iters; iter++)
  {
    if (Config::trace)
      runtime->begin_trace(ctx, 1);
    const IterArgs write_args = {iter, Config::delay_ms};
    const IterArgs ptr_args = {iter, Config::pdelay_ms};
    {  // W
      TaskLauncher launcher(
          WRITE_TASK_ID, TaskArgument(&write_args, sizeof(write_args)));
      launcher.add_region_requirement(
          RegionRequirement(lr_d, LEGION_READ_WRITE, LEGION_EXCLUSIVE, lr_d));
      launcher.add_field(0, FID_D);
      runtime->execute_task(ctx, launcher);
    }
    if (Config::kind == KIND_DISJOINT)
    {  // P
      TaskLauncher launcher(
          SRC_TASK_ID, TaskArgument(&ptr_args, sizeof(ptr_args)));
      launcher.add_region_requirement(RegionRequirement(
          lr_s, LEGION_WRITE_DISCARD, LEGION_EXCLUSIVE, lr_s));
      launcher.add_field(0, FID_S);
      runtime->execute_task(ctx, launcher);
    }
    else
    {  // P
      TaskLauncher launcher(
          PTR_TASK_ID, TaskArgument(&ptr_args, sizeof(ptr_args)));
      launcher.add_region_requirement(
          RegionRequirement(lr_d, LEGION_READ_WRITE, LEGION_EXCLUSIVE, lr_d));
      launcher.add_field(0, FID_PTR);
      runtime->execute_task(ctx, launcher);
    }
    {  // C
      const LogicalRegion src = (Config::kind == KIND_COPY) ? lr_far : lr_s;
      CopyLauncher launcher;
      launcher.add_copy_requirements(
          RegionRequirement(src, LEGION_READ_ONLY, LEGION_EXCLUSIVE, src),
          RegionRequirement(lr_d, LEGION_READ_WRITE, LEGION_EXCLUSIVE, lr_d));
      launcher.add_src_field(0, FID_S);
      launcher.add_dst_field(0, FID_D);
      const RegionRequirement ptr_req(
          lr_d, LEGION_READ_ONLY, LEGION_EXCLUSIVE, lr_d);
      const RegionRequirement ptr_far_req(
          lr_ptr_far, LEGION_READ_ONLY, LEGION_EXCLUSIVE, lr_ptr_far);
      if (Config::kind == KIND_GATHER)
      {
        launcher.add_src_indirect_field(FID_PTR, ptr_req);
        launcher.possible_src_indirect_out_of_range = true;
      }
      else if (Config::kind == KIND_DISJOINT)
      {
        launcher.add_src_indirect_field(FID_PTR, ptr_far_req);
        launcher.possible_src_indirect_out_of_range = true;
      }
      else if (Config::kind == KIND_SCATTER)
      {
        launcher.add_dst_indirect_field(FID_PTR, ptr_req);
        launcher.possible_dst_indirect_out_of_range = true;
        launcher.possible_dst_indirect_aliasing = false;
      }
      runtime->issue_copy_operation(ctx, launcher);
    }
    {  // T
      TaskLauncher launcher(
          CHECK_TASK_ID, TaskArgument(&write_args, sizeof(write_args)));
      launcher.add_region_requirement(
          RegionRequirement(lr_d, LEGION_READ_ONLY, LEGION_EXCLUSIVE, lr_d));
      launcher.add_field(0, FID_D);
      launcher.add_region_requirement(
          RegionRequirement(lr_s, LEGION_READ_ONLY, LEGION_EXCLUSIVE, lr_s));
      launcher.add_field(1, FID_S);
      checks.emplace_back(runtime->execute_task(ctx, launcher));
    }
    if (Config::trace)
      runtime->end_trace(ctx, 1);
  }
  static const char* const kinds[] = {"gather", "scatter", "copy", "disjoint"};
  static const char* const modes[] = {"alt", "empty", "full"};
  long total = 0;
  int wrong_iters = 0, empty_iters = 0;
  for (int iter = 0; iter < Config::iters; iter++)
  {
    const int wrong = checks[iter].get_result<int>();
    total += wrong;
    if (wrong > 0)
      wrong_iters++;
    if (!copies(iter))
      empty_iters++;
    printf(
        "iteration %d (%s): %d of %ld points wrong\n", iter,
        copies(iter) ? "copy" : "nothing copied", wrong, n);
  }
  printf(
      "repro: %s: %d of %d iterations wrong (%d copy nothing), %ld points; "
      "kind %s, mode %s, trace %d, delay %d ms\n",
      (total > 0) ? "FAIL" : "PASS", wrong_iters, Config::iters, empty_iters,
      total, kinds[Config::kind], modes[Config::mode], Config::trace,
      Config::delay_ms);
  runtime->destroy_logical_region(ctx, lr_d);
  runtime->destroy_logical_region(ctx, lr_s);
  runtime->destroy_logical_region(ctx, lr_far);
  runtime->destroy_logical_region(ctx, lr_ptr_far);
  runtime->destroy_field_space(ctx, fs_d);
  runtime->destroy_field_space(ctx, fs_s);
  runtime->destroy_index_space(ctx, is);
  runtime->destroy_index_space(ctx, is_far);
  if (total > 0)
    Runtime::set_return_code(1);
}

// The default mapper, except that W runs on the second CPU and P and T on
// the third, so that T can run while W is still sleeping, and copies compute
// preimages.
class EmptyPreimageMapper : public DefaultMapper {
public:
  EmptyPreimageMapper(MapperRuntime* rt, Machine machine, Processor local)
    : DefaultMapper(rt, machine, local, "empty preimage mapper")
  {
    if (local_cpus.size() < 3)
    {
      fprintf(stderr, "empty_preimage: needs at least 3 CPUs (-ll:cpu 3)\n");
      abort();
    }
  }
  void select_task_options(
      const MapperContext ctx, const Task& task, TaskOptions& output) override
  {
    DefaultMapper::select_task_options(ctx, task, output);
    if (task.task_id == WRITE_TASK_ID)
      output.initial_proc = local_cpus[1];
    else if (
        (task.task_id == PTR_TASK_ID) || (task.task_id == SRC_TASK_ID) ||
        (task.task_id == CHECK_TASK_ID))
      output.initial_proc = local_cpus[2];
  }
  void map_copy(
      const MapperContext ctx, const Copy& copy, const MapCopyInput& input,
      MapCopyOutput& output) override
  {
    DefaultMapper::map_copy(ctx, copy, input, output);
    output.compute_preimages = true;
  }
};

static void create_mappers(
    Machine machine, Runtime* runtime, const std::set<Processor>& local_procs)
{
  for (Processor proc : local_procs)
    runtime->replace_default_mapper(
        new EmptyPreimageMapper(runtime->get_mapper_runtime(), machine, proc),
        proc);
}

int main(int argc, char** argv)
{
  std::string kind = "gather", mode = "alt";
  Realm::CommandLineParser clp;
  clp.add_option_int("-n", Config::n)
      .add_option_int("-iters", Config::iters)
      .add_option_int("-delay", Config::delay_ms)
      .add_option_int("-pdelay", Config::pdelay_ms)
      .add_option_int("-trace", Config::trace)
      .add_option_string("-kind", kind)
      .add_option_string("-mode", mode);
  if (!clp.parse_command_line(argc, argv))
  {
    fprintf(stderr, "empty_preimage: bad arguments\n");
    return 2;
  }
  if (kind == "gather")
    Config::kind = KIND_GATHER;
  else if (kind == "scatter")
    Config::kind = KIND_SCATTER;
  else if (kind == "copy")
    Config::kind = KIND_COPY;
  else if (kind == "disjoint")
    Config::kind = KIND_DISJOINT;
  else
  {
    fprintf(stderr, "empty_preimage: unknown -kind %s\n", kind.c_str());
    return 2;
  }
  if (mode == "alt")
    Config::mode = MODE_ALT;
  else if (mode == "empty")
    Config::mode = MODE_EMPTY;
  else if (mode == "full")
    Config::mode = MODE_FULL;
  else
  {
    fprintf(stderr, "empty_preimage: unknown -mode %s\n", mode.c_str());
    return 2;
  }

  Runtime::set_top_level_task_id(TOP_TASK_ID);
  {
    TaskVariantRegistrar registrar(TOP_TASK_ID, "top_level");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    Runtime::preregister_task_variant<top_task>(registrar, "top_level");
  }
  {
    TaskVariantRegistrar registrar(INIT_TASK_ID, "init");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<init_task>(registrar, "init");
  }
  {
    TaskVariantRegistrar registrar(WRITE_TASK_ID, "write");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<write_task>(registrar, "write");
  }
  {
    TaskVariantRegistrar registrar(PTR_TASK_ID, "ptr");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<ptr_task>(registrar, "ptr");
  }
  {
    TaskVariantRegistrar registrar(SRC_TASK_ID, "src");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<src_task>(registrar, "src");
  }
  {
    TaskVariantRegistrar registrar(CHECK_TASK_ID, "check");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<int, check_task>(registrar, "check");
  }
  Runtime::add_registration_callback(create_mappers);
  return Runtime::start(argc, argv);
}
