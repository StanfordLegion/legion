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

// Waits made by the application thread while the runtime is tracing. Each
// mode is one regression that hung or asserted before its fix:
//   -mode wait_all        (default) 1000 double-buffered steps of two index
//                         launches each under automatic tracing, then
//                         get_result on every step's reduced future
//   -mode metadata_trace  an explicit trace with a get_metadata between its
//                         two launches: the trace must not be memoized
//   -mode inline_points   an inlined index launch whose point futures come
//                         from an earlier launch; run with
//                         -lg:enable_pointwise_analysis
//   -mode inline_reduction the same point dependencies with a reduced result,
//                         alternating leaf/non-leaf variants, reduction order,
//                         point futures, and ready/task-produced initial values
//   -mode shard_metadata  the top-level task replicated on two local CPUs
//                         (-ll:cpu 2); every step calls get_metadata on the
//                         report from eight steps earlier under automatic
//                         tracing, so the shards' recognizers must agree
//   -mode blocking_checks verifies shard-call mismatch diagnostics at fences,
//                         task returns, explicit traces, and frame boundaries,
//                         plus legal controls, in child processes
//   -mode yield_loop      launches every step, then waits for each result in
//                         a do-while polling loop with a yield on each pass:
//                         the first yield issues what automatic tracing holds
//                         back, and the shards' numbers of yields differ
//   -mode barrier_wait    every step's launch arrives on a phase barrier and
//                         every tenth step waits on it: the wait must issue
//                         the arriving tasks automatic tracing holds back
// Options: -steps N (1000) for the step loops, -iterations N (100) for the
// inlined launches.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#include "legion.h"
#include "mappers/default_mapper.h"

using namespace Legion;
using namespace Legion::Mapping;

enum TaskIDs {
  TOP_TASK_ID = 1,
  INIT_TASK_ID,
  UPDATE_TASK_ID,
  REPORT_TASK_ID,
  PRODUCE_TASK_ID,
  SOURCE_POINT_TASK_ID,
  INLINE_POINT_TASK_ID,
  INLINE_REDUCE_TASK_ID,
  INLINE_REDUCE_NONLEAF_TASK_ID,
};
enum FieldIDs { FID_A = 100, FID_B = 101 };
enum Mode {
  WAIT_ALL,
  METADATA_TRACE,
  INLINE_POINTS,
  SHARD_METADATA,
  INLINE_REDUCTION,
  BLOCKING_CHECKS,
  YIELD_LOOP,
  BARRIER_WAIT
};
static const char* const MODE_NAMES[] = {
    "wait_all", "metadata_trace", "inline_points", "shard_metadata",
    "inline_reduction", "blocking_checks", "yield_loop", "barrier_wait"};

static const TraceID TRACE_ID = 7;
static const int POINTS = 4;
static const int METADATA_LAG = 8;
static const unsigned TRACE_ITERATIONS = 40;
static const unsigned BARRIER_EVERY = 10;
static Mode mode = WAIT_ALL;
static int steps = 1000;
static int iterations = 100;
// Points of the current inlined launch whose bodies have run
static std::atomic<unsigned> inline_points_completed(0);
static std::atomic<unsigned> inline_reduction_premaps(0);

enum BlockingTail {
  CHECK_FENCE,
  CHECK_RETURN,
  CHECK_TRACE,
  CHECK_FRAME
};
struct BlockingCheck {
  unsigned launches;
  int check_level;
  bool size_query;
  bool all_shards;
  BlockingTail tail;
};
static BlockingCheck blocking_check;

struct StepArgs {
  int step;
  int cur;  // index of the field holding the current values: 0 = FID_A
};

static FieldID field_of(int idx) { return (idx == 0) ? FID_A : FID_B; }

// Point i holds i + step + 1 after step's update, summed over the 4 points
static int64_t expected_sum(int step) { return 4 * (int64_t(step) + 1) + 6; }

static void fail(const char* message)
{
  fprintf(stderr, "autotrace_waits: %s\n", message);
  Runtime::set_return_code(1);
}

class WaitMapper : public DefaultMapper {
public:
  WaitMapper(MapperRuntime* rt, Machine machine, Processor local)
    : DefaultMapper(rt, machine, local, "autotrace_waits_mapper")
  {
    Machine::ProcessorQuery query(machine);
    query.only_kind(Processor::LOC_PROC);
    for (Machine::ProcessorQuery::iterator it = query.begin();
         it != query.end(); it++)
      if (it->address_space() == local.address_space())
        local_cpus.push_back(*it);
  }

  virtual void select_task_options(
      const MapperContext ctx, const Task& task, TaskOptions& output) override
  {
    DefaultMapper::select_task_options(ctx, task, output);
    if (((mode == SHARD_METADATA) || (mode == BLOCKING_CHECKS)) &&
        (task.task_id == TOP_TASK_ID))
      output.replicate = true;
    if ((task.task_id == INLINE_POINT_TASK_ID) ||
        (task.task_id == INLINE_REDUCE_TASK_ID) ||
        (task.task_id == INLINE_REDUCE_NONLEAF_TASK_ID))
      output.inline_task = true;
  }

  virtual void premap_task(
      const MapperContext ctx, const Task& task, const PremapTaskInput& input,
      PremapTaskOutput& output) override
  {
    DefaultMapper::premap_task(ctx, task, input, output);
    if ((task.task_id == INLINE_REDUCE_TASK_ID) ||
        (task.task_id == INLINE_REDUCE_NONLEAF_TASK_ID))
      inline_reduction_premaps.fetch_add(1);
  }

  virtual void configure_context(
      const MapperContext ctx, const Task& task,
      ContextConfigOutput& output) override
  {
    DefaultMapper::configure_context(ctx, task, output);
    if (mode == BLOCKING_CHECKS)
    {
      // The first repeat analysis is queued at the hundredth launch.
      output.auto_tracing_ruler_function = 100;
      output.auto_tracing_window_size = 1000;
      if (blocking_check.tail == CHECK_FRAME)
        output.max_outstanding_frames = 1;
    }
  }

  virtual void replicate_task(
      MapperContext ctx, const Task& task, const ReplicateTaskInput& input,
      ReplicateTaskOutput& output) override
  {
    if (task.task_id != TOP_TASK_ID)
    {
      DefaultMapper::replicate_task(ctx, task, input, output);
      return;
    }
    // Replicated tasks cannot inline their launches, so the inlining mode
    // runs the top-level task on one shard even with several nodes
    if ((mode == INLINE_POINTS) || (mode == INLINE_REDUCTION))
      return;
    if ((mode != SHARD_METADATA) && (mode != BLOCKING_CHECKS))
    {
      DefaultMapper::replicate_task(ctx, task, input, output);
      return;
    }
    // Two shards on this node share the futures of their launches
    const VariantInfo chosen = default_find_preferred_variant(
        task, ctx, true /*needs tight bound*/, true /*cache*/,
        task.target_proc.kind());
    if (!chosen.is_replicable || (local_cpus.size() < 2))
    {
      fprintf(stderr, "autotrace_waits: -mode shard_metadata needs a "
                      "replicable top-level task and -ll:cpu 2\n");
      exit(2);
    }
    output.chosen_variant = chosen.variant;
    output.target_processors.assign(local_cpus.begin(), local_cpus.begin() + 2);
  }

private:
  std::vector<Processor> local_cpus;
};

static void mapper_registration(
    Machine machine, Runtime* runtime, const std::set<Processor>& local_procs)
{
  for (std::set<Processor>::const_iterator it = local_procs.begin();
       it != local_procs.end(); it++)
    runtime->replace_default_mapper(
        new WaitMapper(runtime->get_mapper_runtime(), machine, *it), *it);
}

static void init_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const int point = task->index_point[0];
  const FieldAccessor<WRITE_DISCARD, int64_t, 1> a(regions[0], FID_A);
  const FieldAccessor<WRITE_DISCARD, int64_t, 1> b(regions[0], FID_B);
  a[point] = point;
  b[point] = 0;
}

static void update_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const StepArgs& args = *static_cast<const StepArgs*>(task->args);
  const int point = task->index_point[0];
  const FieldAccessor<READ_ONLY, int64_t, 1> in(
      regions[0], field_of(args.cur));
  const FieldAccessor<WRITE_DISCARD, int64_t, 1> out(
      regions[1], field_of(1 - args.cur));
  out[point] = in[point] + 1;
}

static int64_t report_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const StepArgs& args = *static_cast<const StepArgs*>(task->args);
  const int point = task->index_point[0];
  const FieldAccessor<READ_ONLY, int64_t, 1> in(
      regions[0], field_of(1 - args.cur));
  return in[point];
}

static unsigned produce_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  return *static_cast<const unsigned*>(task->args);
}

static unsigned source_point_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const unsigned iteration = *static_cast<const unsigned*>(task->args);
  return 10 * iteration + task->index_point[0];
}

static unsigned inline_point_value(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const unsigned iteration = *static_cast<const unsigned*>(task->args);
  const unsigned expected = 10 * iteration + task->index_point[0];
  if ((mode != INLINE_REDUCTION) || ((iteration % 16) < 8))
  {
    if ((task->futures.size() != 1) ||
        (task->futures[0].get_result<unsigned>() != expected))
      fail("an inlined point saw the wrong point future");
  }
  else if (!task->futures.empty())
    fail("an inlined point unexpectedly received a point future");
  inline_points_completed.fetch_add(1);
  return expected;
}

static void inline_point_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  inline_point_value(task, regions, ctx, runtime);
}

struct Loop {
  Runtime* runtime;
  Context ctx;
  IndexSpace color_is;
  LogicalRegion lr;
  LogicalPartition lp;
  std::vector<Future> reports;
  int mismatches;
};

// One step: update reads F[cur] and writes F[1-cur] = F[cur] + 1, report
// reads F[1-cur] into a sum-reduced future
static void run_step(Loop& loop, int step)
{
  StepArgs args;
  args.step = step;
  args.cur = step % 2;
  {
    IndexTaskLauncher update(
        UPDATE_TASK_ID, loop.color_is, TaskArgument(&args, sizeof(args)),
        ArgumentMap());
    update.add_region_requirement(
        RegionRequirement(loop.lp, 0, READ_ONLY, EXCLUSIVE, loop.lr));
    update.region_requirements[0].add_field(field_of(args.cur));
    update.add_region_requirement(
        RegionRequirement(loop.lp, 0, WRITE_DISCARD, EXCLUSIVE, loop.lr));
    update.region_requirements[1].add_field(field_of(1 - args.cur));
    loop.runtime->execute_index_space(loop.ctx, update);
  }
  {
    IndexTaskLauncher report(
        REPORT_TASK_ID, loop.color_is, TaskArgument(&args, sizeof(args)),
        ArgumentMap());
    report.add_region_requirement(
        RegionRequirement(loop.lp, 0, READ_ONLY, EXCLUSIVE, loop.lr));
    report.region_requirements[0].add_field(field_of(1 - args.cur));
    loop.reports.push_back(loop.runtime->execute_index_space(
        loop.ctx, report, LEGION_REDOP_SUM_INT64));
  }
  if ((mode == SHARD_METADATA) && (step >= METADATA_LAG))
  {
    // Every shard makes this call at the same point of its program
    size_t size = 0;
    loop.reports[step - METADATA_LAG].get_metadata(&size);
  }
}

static void check_report(Loop& loop, int step)
{
  const int64_t value =
      loop.reports[step].get_result<int64_t>(true /*silence warnings*/);
  if (value != expected_sum(step))
  {
    fprintf(stderr, "autotrace_waits: report %d is %lld, not %lld\n", step,
            (long long)value, (long long)expected_sum(step));
    loop.mismatches++;
  }
}

static void run_steps(Context ctx, Runtime* runtime)
{
  Loop loop;
  loop.runtime = runtime;
  loop.ctx = ctx;
  loop.mismatches = 0;
  IndexSpace is = runtime->create_index_space(ctx, Rect<1>(0, POINTS - 1));
  loop.color_is = runtime->create_index_space(ctx, Rect<1>(0, POINTS - 1));
  FieldSpace fs = runtime->create_field_space(ctx);
  {
    FieldAllocator allocator = runtime->create_field_allocator(ctx, fs);
    allocator.allocate_field(sizeof(int64_t), FID_A);
    allocator.allocate_field(sizeof(int64_t), FID_B);
  }
  loop.lr = runtime->create_logical_region(ctx, is, fs);
  IndexPartition ip = runtime->create_equal_partition(ctx, is, loop.color_is);
  loop.lp = runtime->get_logical_partition(ctx, loop.lr, ip);
  {
    IndexTaskLauncher init(
        INIT_TASK_ID, loop.color_is, TaskArgument(), ArgumentMap());
    init.add_region_requirement(
        RegionRequirement(loop.lp, 0, WRITE_DISCARD, EXCLUSIVE, loop.lr));
    init.region_requirements[0].add_field(FID_A);
    init.region_requirements[0].add_field(FID_B);
    runtime->execute_index_space(ctx, init);
  }
  for (int step = 0; step < steps; step++)
    run_step(loop, step);
  // Many of these producers are still buffered by the automatic tracer
  for (int step = 0; step < steps; step++)
    check_report(loop, step);
  loop.reports.clear();
  runtime->issue_execution_fence(ctx).get_void_result(true);
  runtime->destroy_logical_region(ctx, loop.lr);
  runtime->destroy_field_space(ctx, fs);
  runtime->destroy_index_space(ctx, is);
  runtime->destroy_index_space(ctx, loop.color_is);
  if (loop.mismatches > 0)
    fail("report values were wrong");
}

static void run_metadata_trace(Context ctx, Runtime* runtime)
{
  for (unsigned i = 0; i < TRACE_ITERATIONS; i++)
  {
    runtime->begin_trace(ctx, TRACE_ID);
    Future first = runtime->execute_task(
        ctx, TaskLauncher(PRODUCE_TASK_ID, TaskArgument(&i, sizeof(i))));
    // Metadata exists once the task has run. A replay could not run it
    // before the second launch below is issued, so the trace must not be
    // memoized.
    size_t bytes = 0;
    if ((first.get_metadata(&bytes) != nullptr) || (bytes != 0))
      fail("a task without metadata reported some");
    runtime->execute_task(
        ctx, TaskLauncher(PRODUCE_TASK_ID, TaskArgument(&i, sizeof(i))));
    runtime->end_trace(ctx, TRACE_ID);
    if (first.get_result<unsigned>(true /*silence warnings*/) != i)
      fail("a traced task returned the wrong value");
  }
}

static void run_yield_loop(Context ctx, Runtime* runtime)
{
  // Launch everything first so that automatic tracing has recognized the
  // repeated launches and is holding the latest ones back when the polling
  // starts, then poll for each result in turn. A polling loop must yield on
  // every pass: the first yield issues what is held back, so the loop can
  // end, and how many more passes each shard makes depends on timing.
  std::vector<Future> futures;
  for (unsigned i = 0; i < unsigned(steps); i++)
    futures.push_back(runtime->execute_task(
        ctx, TaskLauncher(PRODUCE_TASK_ID, TaskArgument(&i, sizeof(i)))));
  for (unsigned i = 0; i < unsigned(steps); i++)
  {
    do {
      runtime->yield(ctx);
    } while (!futures[i].is_ready(true /*subscribe*/));
    if (futures[i].get_result<unsigned>(true /*silence warnings*/) != i)
      fail("a polled task returned the wrong value");
  }
}

static void run_barrier_wait(Context ctx, Runtime* runtime)
{
  // Each step's launch arrives on the barrier, which then advances; every
  // tenth step waits for the generation it arrived on. Automatic tracing
  // may still be holding those launches back, so the wait is a blocking
  // call that issues them, or it would never end. A launch arrives once
  // from every shard of a replicated task.
  PhaseBarrier barrier =
      runtime->create_phase_barrier(ctx, runtime->get_num_shards(ctx, true));
  for (unsigned i = 0; i < unsigned(steps); i++)
  {
    TaskLauncher launcher(PRODUCE_TASK_ID, TaskArgument(&i, sizeof(i)));
    launcher.add_arrival_barrier(barrier);
    runtime->execute_task(ctx, launcher);
    barrier = runtime->advance_phase_barrier(ctx, barrier);
    if ((i % BARRIER_EVERY) == (BARRIER_EVERY - 1))
      barrier.wait();
  }
  runtime->destroy_phase_barrier(ctx, barrier);
}

static void run_inline_points(Context ctx, Runtime* runtime)
{
  IndexSpace colors = runtime->create_index_space(ctx, Rect<1>(0, POINTS - 1));
  for (unsigned i = 0; i < unsigned(iterations); i++)
  {
    IndexTaskLauncher producer(
        SOURCE_POINT_TASK_ID, colors, TaskArgument(&i, sizeof(i)),
        ArgumentMap());
    FutureMap sources = runtime->execute_index_space(ctx, producer);
    // The inlined points depend pointwise on the producer's points, which
    // can still be mapping when the parent issues this launch
    TaskID consumer_id = INLINE_POINT_TASK_ID;
    if (mode == INLINE_REDUCTION)
      consumer_id = ((i % 8) < 4) ? INLINE_REDUCE_TASK_ID :
                                   INLINE_REDUCE_NONLEAF_TASK_ID;
    IndexTaskLauncher consumer(
        consumer_id, colors, TaskArgument(&i, sizeof(i)), ArgumentMap());
    if ((mode != INLINE_REDUCTION) || ((i % 16) < 8))
      consumer.point_futures.emplace_back(ArgumentMap(sources));
    consumer.enable_inlining = true;
    inline_points_completed.store(0);
    Future reduced;
    const unsigned initial = ((i % 4) < 2) ? 100 : 0;
    if (mode == INLINE_REDUCTION)
    {
      if (initial != 0)
      {
        if ((i % 16) < 8)
          consumer.initial_value = Future::from_value(initial);
        else
          consumer.initial_value = runtime->execute_task(
              ctx, TaskLauncher(
                       PRODUCE_TASK_ID,
                       TaskArgument(&initial, sizeof(initial))));
      }
      reduced = runtime->execute_index_space(
          ctx, consumer, LEGION_REDOP_SUM_UINT32, (i % 2) == 0);
    }
    else
    {
      consumer.elide_future_return = true;
      runtime->execute_index_space(ctx, consumer);
    }
    // An inlined launch returns once every point's body has run
    if (inline_points_completed.load() != unsigned(POINTS))
      fail("an inlined launch returned before all of its points ran");
    if (mode == INLINE_REDUCTION)
    {
      const unsigned expected =
          initial + 10 * i * POINTS + POINTS * (POINTS - 1) / 2;
      if (reduced.get_result<unsigned>(true /*silence warnings*/) != expected)
        fail("an inlined reduction returned the wrong value");
      if (inline_reduction_premaps.load() != i + 1)
        fail("an inlined reduction did not invoke premapping exactly once");
    }
  }
  runtime->issue_execution_fence(ctx).get_void_result(true);
  runtime->destroy_index_space(ctx, colors);
}

static void run_blocking_check(Context ctx, Runtime* runtime)
{
  const unsigned value = 42;
  Future last;
  for (unsigned i = 0; i < blocking_check.launches; i++)
    last = runtime->execute_task(
        ctx,
        TaskLauncher(PRODUCE_TASK_ID, TaskArgument(&value, sizeof(value))));
  if (blocking_check.all_shards || (runtime->get_shard_id(ctx, true) == 0))
  {
    if (blocking_check.size_query)
    {
      if (last.get_untyped_size() != sizeof(value))
        fail("a blocking-check future has the wrong size");
    }
    else
    {
      size_t bytes = 0;
      if ((last.get_metadata(&bytes) != nullptr) || (bytes != 0))
        fail("a blocking-check future unexpectedly has metadata");
    }
  }
  switch (blocking_check.tail)
  {
    case CHECK_FENCE:
      runtime->issue_execution_fence(ctx).get_void_result(true);
      break;
    case CHECK_RETURN:
      break;
    case CHECK_TRACE:
      runtime->begin_trace(ctx, TRACE_ID);
      runtime->end_trace(ctx, TRACE_ID);
      break;
    case CHECK_FRAME:
      runtime->complete_frame(ctx);
      break;
  }
}

static void top_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  switch (mode)
  {
    case WAIT_ALL:
    case SHARD_METADATA:
      run_steps(ctx, runtime);
      break;
    case METADATA_TRACE:
      run_metadata_trace(ctx, runtime);
      break;
    case INLINE_POINTS:
    case INLINE_REDUCTION:
      run_inline_points(ctx, runtime);
      break;
    case BLOCKING_CHECKS:
      run_blocking_check(ctx, runtime);
      break;
    case YIELD_LOOP:
      run_yield_loop(ctx, runtime);
      break;
    case BARRIER_WAIT:
      run_barrier_wait(ctx, runtime);
      break;
  }
  if (runtime->get_shard_id(ctx, true) == 0)
    printf("autotrace_waits: completed mode %s\n", MODE_NAMES[mode]);
}

static void parse_args(int argc, char** argv)
{
  for (int i = 1; i < argc; i++)
  {
    const bool more = (i + 1) < argc;
    if (!strcmp(argv[i], "-mode") && more)
    {
      const char* name = argv[++i];
      bool found = false;
      for (unsigned m = 0; m < sizeof(MODE_NAMES) / sizeof(MODE_NAMES[0]); m++)
        if (!strcmp(name, MODE_NAMES[m]))
        {
          mode = Mode(m);
          found = true;
        }
      if (!found)
      {
        fprintf(stderr, "autotrace_waits: unknown mode %s\n", name);
        exit(2);
      }
    }
    else if (!strcmp(argv[i], "-steps") && more)
      steps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-iterations") && more)
      iterations = atoi(argv[++i]);
  }
  if ((steps <= METADATA_LAG) || (iterations <= 0))
  {
    fprintf(stderr, "autotrace_waits: -steps must exceed %d and -iterations "
                    "must be positive\n", METADATA_LAG);
    exit(2);
  }
}

static int start_runtime(int argc, char** argv)
{
  Runtime::set_top_level_task_id(TOP_TASK_ID);
  {
    TaskVariantRegistrar registrar(TOP_TASK_ID, "top");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_replicable();
    Runtime::preregister_task_variant<top_task>(registrar, "top");
  }
  {
    TaskVariantRegistrar registrar(INIT_TASK_ID, "init");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<init_task>(registrar, "init");
  }
  {
    TaskVariantRegistrar registrar(UPDATE_TASK_ID, "update");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<update_task>(registrar, "update");
  }
  {
    TaskVariantRegistrar registrar(REPORT_TASK_ID, "report");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<int64_t, report_task>(
        registrar, "report");
  }
  {
    TaskVariantRegistrar registrar(PRODUCE_TASK_ID, "produce");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<unsigned, produce_task>(
        registrar, "produce");
  }
  {
    TaskVariantRegistrar registrar(SOURCE_POINT_TASK_ID, "source_point");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<unsigned, source_point_task>(
        registrar, "source_point");
  }
  {
    TaskVariantRegistrar registrar(INLINE_POINT_TASK_ID, "inline_point");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<inline_point_task>(
        registrar, "inline_point");
  }
  {
    TaskVariantRegistrar registrar(INLINE_REDUCE_TASK_ID, "inline_reduce");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<unsigned, inline_point_value>(
        registrar, "inline_reduce");
  }
  {
    TaskVariantRegistrar registrar(
        INLINE_REDUCE_NONLEAF_TASK_ID, "inline_reduce_nonleaf");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    Runtime::preregister_task_variant<unsigned, inline_point_value>(
        registrar, "inline_reduce_nonleaf");
  }
  Runtime::add_registration_callback(mapper_registration);
  return Runtime::start(argc, argv);
}

static bool check_blocking_diagnostic(const char* program)
{
  FILE* capture = tmpfile();
  if (capture == nullptr)
    return false;
  fflush(nullptr);
  const pid_t child = fork();
  if (child == 0)
  {
    if ((dup2(fileno(capture), STDOUT_FILENO) < 0) ||
        (dup2(fileno(capture), STDERR_FILENO) < 0))
      _exit(1);
    // Expected failures use local shards and no network, so an abort cannot
    // terminate a surrounding MPI launcher before this parent checks it.
    std::vector<std::string> arguments = {
        program,
        "-ll:networks",
        "none",
        "-ll:cpu",
        "2",
        "-ll:util",
        "2",
        "-lg:safe_ctrlrepl",
        std::to_string(blocking_check.check_level)};
    std::vector<char*> args;
    for (std::string& argument : arguments) args.push_back(argument.data());
    args.push_back(nullptr);
    const int result =
        start_runtime(static_cast<int>(args.size()) - 1, args.data());
    fflush(nullptr);
    _exit(result);
  }
  int status = 0;
  const bool waited = (child > 0) && (waitpid(child, &status, 0) == child);
  if (!waited || (fseek(capture, 0, SEEK_END) != 0))
  {
    fclose(capture);
    return false;
  }
  const long length = ftell(capture);
  if ((length < 0) || (fseek(capture, 0, SEEK_SET) != 0))
  {
    fclose(capture);
    return false;
  }
  std::string output(size_t(length), '\0');
  const bool read =
      (fread(output.data(), 1, output.size(), capture) == output.size());
  fclose(capture);
  const bool success = WIFEXITED(status) && (WEXITSTATUS(status) == 0);
  const bool violation =
      output.find("control replication violation") != std::string::npos;
  const bool assertion = output.find("Assertion failed") != std::string::npos;
  const bool passed = read && (blocking_check.all_shards ?
                                   success :
                                   (!success && violation && !assertion));
  if (!passed)
    fprintf(
        stderr,
        "blocking diagnostic check failed (size=%d, launches=%u, "
        "level=%d, all=%d, tail=%d):\n%s\n",
        blocking_check.size_query, blocking_check.launches,
        blocking_check.check_level, blocking_check.all_shards,
        blocking_check.tail, output.c_str());
  return passed;
}

int main(int argc, char** argv)
{
  parse_args(argc, argv);
  if (mode == BLOCKING_CHECKS)
  {
    // One lone-shard violation and one legal control per tail, with the
    // blocking call made at the hundredth launch, the first at which the
    // recognizer has a repeat to analyze and so something to flush. The
    // call kind and the checking level do not change the outcome, so each
    // is covered once across the tails.
    for (unsigned tail = CHECK_FENCE; tail <= CHECK_FRAME; tail++)
    {
      const bool size_query = (tail % 2) != 0;
      blocking_check = {100, 1, size_query, false, BlockingTail(tail)};
      if (!check_blocking_diagnostic(argv[0]))
        return 1;
      blocking_check = {100, 2, size_query, true, BlockingTail(tail)};
      if (!check_blocking_diagnostic(argv[0]))
        return 1;
    }
    puts(
        "autotrace_waits: blocking checks passed (four violations, four "
        "controls)");
    return 0;
  }
  return start_runtime(argc, argv);
}
