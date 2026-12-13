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

// Semantics of tasks inlined into an inner task. Each mode is a regression:
//   -mode predicates  (default) inline launches whose dynamic predicate is
//                     still pending when they are issued. A false predicate
//                     must publish the false result of single launches,
//                     index launches and reductions instead of hanging; a
//                     true one must run the task, also when the task cannot
//                     be inlined because the parent has not mapped its region
//   -mode fence       a task records an asynchronous effect, the parent issues
//                     an execution fence, then inlines a task that must not
//                     start before that effect
//   -mode fence_traced the same without waits between trials and with eager
//                     automatic tracing, so the tracer may still be buffering
//                     the fence when the inline task is issued
// Run with -ll:cpu 2 so tasks that block on events use the other processor.

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "legion.h"
#include "mappers/default_mapper.h"

using namespace Legion;
using namespace Legion::Mapping;

enum TaskIDs {
  TOP_LEVEL_TASK_ID,
  GATED_BOOL_TASK_ID,
  VALUE_TASK_ID,
  CHILD_TASK_ID,
  REGION_CHILD_TASK_ID,
  EFFECT_TASK_ID,
  RELEASE_TASK_ID,
  FENCE_CHILD_TASK_ID,
};

enum FieldIDs {
  FID_VAL = 100,
};

static const int NUM_POINTS = 4;
static const int CHILD_VALUE = 3;
static const int FALSE_VALUE = 7;
static const int FALSE_FUTURE_VALUE = 9;
static const int INITIAL_VALUE = 5;
static const int FENCE_TRIALS = 10;
static const int TRACED_FENCE_TRIALS = 40;
// Yields made by the releasing task before it triggers the effect, so that an
// inline task that ignores the fence gets to run first
static const int RELEASE_YIELDS = 100;

// Set before the runtime starts when automatic tracing should find short
// traces at once
static bool eager_auto_tracing = false;
// Triggered and cleared by the mapper when it is asked about the next inline
// launch; set and cleared only on the top-level task's thread, where the
// runtime asks the mapper about an inline launch while issuing it
static Realm::UserEvent launch_gate;
// The asynchronous effect of the task before the latest fence
static Realm::UserEvent fence_effect;

static void fail(const char* message)
{
  fprintf(stderr, "inline_semantics: %s\n", message);
  Runtime::set_return_code(1);
}

// Raw Realm waits do not restore Legion's per-task thread state, so poll
// the gate and yield to the runtime until it triggers
static void wait_for_gate(Realm::UserEvent gate, Context ctx, Runtime* runtime)
{
  while (!gate.has_triggered())
    runtime->yield(ctx);
}

struct GatedBoolArgs {
  bool value;
  Realm::UserEvent gate;
};

// Returns its value once the mapper sees the next inline launch, so a
// predicate made from its future is still pending when that launch is issued
bool gated_bool_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const GatedBoolArgs* args = static_cast<const GatedBoolArgs*>(task->args);
  wait_for_gate(args->gate, ctx, runtime);
  return args->value;
}

int value_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  return *static_cast<const int*>(task->args);
}

int child_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  return CHILD_VALUE;
}

int region_child_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const FieldAccessor<LEGION_READ_WRITE, int, 1> acc(regions[0], FID_VAL);
  acc[Point<1>(0)] = CHILD_VALUE;
  return CHILD_VALUE;
}

void effect_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  runtime->record_asynchronous_effect(
      ctx, *static_cast<const Realm::UserEvent*>(task->args));
}

struct ReleaseArgs {
  Realm::UserEvent gate;
  Realm::UserEvent effect;
};

// Triggers the effect only after the inline launch has been issued
void release_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const ReleaseArgs* args = static_cast<const ReleaseArgs*>(task->args);
  wait_for_gate(args->gate, ctx, runtime);
  for (int idx = 0; idx < RELEASE_YIELDS; idx++)
    runtime->yield(ctx);
  args->effect.trigger();
}

// Reports whether the effect before the fence was complete when it started
int fence_child_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  return fence_effect.has_triggered() ? 1 : 0;
}

class InlineMapper : public DefaultMapper {
public:
  InlineMapper(Machine machine, Runtime* rt, Processor local)
    : DefaultMapper(rt->get_mapper_runtime(), machine, local, "inline_mapper")
  {}
  void select_task_options(
      const MapperContext ctx, const Task& task, TaskOptions& output) override
  {
    DefaultMapper::select_task_options(ctx, task, output);
    switch (task.task_id)
    {
      case CHILD_TASK_ID:
      case REGION_CHILD_TASK_ID:
      case FENCE_CHILD_TASK_ID:
        {
          output.inline_task = true;
          // Release whatever waits for this launch to be issued
          if (launch_gate.exists())
          {
            const Realm::UserEvent gate = launch_gate;
            launch_gate = Realm::UserEvent::NO_USER_EVENT;
            gate.trigger();
          }
          break;
        }
      case GATED_BOOL_TASK_ID:
      case RELEASE_TASK_ID:
        {
          // These block on events, so keep them off the parent's processor
          output.initial_proc = other_cpu(task.parent_task->current_proc);
          break;
        }
      default:
        break;
    }
  }
  void configure_context(
      const MapperContext ctx, const Task& task,
      ContextConfigOutput& output) override
  {
    DefaultMapper::configure_context(ctx, task, output);
    if (eager_auto_tracing && (task.task_id == TOP_LEVEL_TASK_ID))
    {
      output.auto_tracing_window_size = 32;
      output.auto_tracing_ruler_function = 8;
      output.auto_tracing_min_trace_length = 3;
      output.auto_tracing_visit_threshold = 2;
      output.auto_tracing_turbo_lag = 0;
    }
  }
private:
  Processor other_cpu(Processor parent_proc) const
  {
    Machine::ProcessorQuery query(machine);
    query.only_kind(Processor::LOC_PROC);
    query.local_address_space();
    for (Machine::ProcessorQuery::iterator it = query.begin(); it != query.end();
         it++)
      if (*it != parent_proc)
        return *it;
    return parent_proc;
  }
};

static void create_mappers(
    Machine machine, Runtime* runtime, const std::set<Processor>& local_procs)
{
  for (std::set<Processor>::const_iterator it = local_procs.begin();
       it != local_procs.end(); it++)
    runtime->replace_default_mapper(
        new InlineMapper(machine, runtime, *it), *it);
}

// A predicate that resolves to 'value' only after the next inline launch
static Predicate make_pending_predicate(
    Context ctx, Runtime* runtime, bool value)
{
  GatedBoolArgs args;
  args.value = value;
  args.gate = Realm::UserEvent::create_user_event();
  launch_gate = args.gate;
  TaskLauncher launcher(GATED_BOOL_TASK_ID, TaskArgument(&args, sizeof(args)));
  const Future result = runtime->execute_task(ctx, launcher);
  return runtime->create_predicate(ctx, result);
}

static Future make_value(Context ctx, Runtime* runtime, int value)
{
  TaskLauncher launcher(VALUE_TASK_ID, TaskArgument(&value, sizeof(value)));
  return runtime->execute_task(ctx, launcher);
}

static void check_value(int actual, int expected, const char* scenario)
{
  printf("RESULT scenario=%s value=%d expected=%d\n", scenario, actual, expected);
  fflush(stdout);
  if (actual != expected)
    fail(scenario);
}

static void run_predicates(Context ctx, Runtime* runtime)
{
  const IndexSpace launch_space =
      runtime->create_index_space(ctx, Rect<1>(0, NUM_POINTS - 1));
  const int false_value = FALSE_VALUE;
  {
    TaskLauncher launcher(
        CHILD_TASK_ID, TaskArgument(),
        make_pending_predicate(ctx, runtime, false));
    launcher.predicate_false_result =
        UntypedBuffer(&false_value, sizeof(false_value));
    launcher.enable_inlining = true;
    check_value(
        runtime->execute_task(ctx, launcher).get_result<int>(), FALSE_VALUE,
        "single_false_result");
  }
  {
    const Future false_future = make_value(ctx, runtime, FALSE_FUTURE_VALUE);
    TaskLauncher launcher(
        CHILD_TASK_ID, TaskArgument(),
        make_pending_predicate(ctx, runtime, false));
    launcher.predicate_false_future = false_future;
    launcher.enable_inlining = true;
    check_value(
        runtime->execute_task(ctx, launcher).get_result<int>(),
        FALSE_FUTURE_VALUE, "single_false_future");
  }
  {
    IndexTaskLauncher launcher(
        CHILD_TASK_ID, launch_space, TaskArgument(), ArgumentMap(),
        make_pending_predicate(ctx, runtime, false));
    launcher.predicate_false_result =
        UntypedBuffer(&false_value, sizeof(false_value));
    launcher.enable_inlining = true;
    const FutureMap results = runtime->execute_index_space(ctx, launcher);
    for (int point = 0; point < NUM_POINTS; point++)
      check_value(
          results.get_result<int>(DomainPoint(Point<1>(point))), FALSE_VALUE,
          "index_false_result");
  }
  {
    const Future initial = make_value(ctx, runtime, INITIAL_VALUE);
    IndexTaskLauncher launcher(
        CHILD_TASK_ID, launch_space, TaskArgument(), ArgumentMap(),
        make_pending_predicate(ctx, runtime, false));
    launcher.initial_value = initial;
    launcher.enable_inlining = true;
    check_value(
        runtime->execute_index_space(ctx, launcher, LEGION_REDOP_SUM_INT32)
            .get_result<int>(),
        INITIAL_VALUE, "reduction_false_initial_value");
  }
  {
    IndexTaskLauncher launcher(
        CHILD_TASK_ID, launch_space, TaskArgument(), ArgumentMap(),
        make_pending_predicate(ctx, runtime, false));
    launcher.enable_inlining = true;
    check_value(
        runtime->execute_index_space(ctx, launcher, LEGION_REDOP_SUM_INT32)
            .get_result<int>(),
        0 /*identity*/, "reduction_false_identity");
  }
  {
    // A constant false predicate takes the same result without a launch
    IndexTaskLauncher launcher(
        CHILD_TASK_ID, launch_space, TaskArgument(), ArgumentMap(),
        Predicate::FALSE_PRED);
    launcher.enable_inlining = true;
    check_value(
        runtime->execute_index_space(ctx, launcher, LEGION_REDOP_SUM_INT32)
            .get_result<int>(),
        0 /*identity*/, "reduction_constant_false_identity");
  }
  {
    TaskLauncher launcher(
        CHILD_TASK_ID, TaskArgument(),
        make_pending_predicate(ctx, runtime, true));
    launcher.enable_inlining = true;
    check_value(
        runtime->execute_task(ctx, launcher).get_result<int>(), CHILD_VALUE,
        "single_true_inlined");
  }
  {
    // The parent made this region but has not mapped it, so the launch
    // cannot be inlined and goes through the normal pipeline instead
    const IndexSpace one = runtime->create_index_space(ctx, Rect<1>(0, 0));
    const FieldSpace fs = runtime->create_field_space(ctx);
    {
      FieldAllocator allocator = runtime->create_field_allocator(ctx, fs);
      allocator.allocate_field(sizeof(int), FID_VAL);
    }
    const LogicalRegion lr = runtime->create_logical_region(ctx, one, fs);
    TaskLauncher launcher(
        REGION_CHILD_TASK_ID, TaskArgument(),
        make_pending_predicate(ctx, runtime, true));
    launcher.add_region_requirement(
        RegionRequirement(lr, LEGION_READ_WRITE, LEGION_EXCLUSIVE, lr));
    launcher.add_field(0, FID_VAL);
    launcher.enable_inlining = true;
    launcher.silence_warnings = true;
    check_value(
        runtime->execute_task(ctx, launcher).get_result<int>(), CHILD_VALUE,
        "single_true_not_inlined");
    runtime->destroy_logical_region(ctx, lr);
    runtime->destroy_field_space(ctx, fs);
    runtime->destroy_index_space(ctx, one);
  }
  runtime->destroy_index_space(ctx, launch_space);
}

// Returns the result of the inline task issued after the fence
static Future run_fence_trial(
    Context ctx, Runtime* runtime, std::vector<Future>& done)
{
  ReleaseArgs args;
  args.gate = Realm::UserEvent::create_user_event();
  args.effect = Realm::UserEvent::create_user_event();
  launch_gate = args.gate;
  fence_effect = args.effect;
  done.emplace_back(runtime->execute_task(
      ctx, TaskLauncher(RELEASE_TASK_ID, TaskArgument(&args, sizeof(args)))));
  done.emplace_back(runtime->execute_task(
      ctx, TaskLauncher(
               EFFECT_TASK_ID, TaskArgument(&args.effect, sizeof(args.effect)))));
  runtime->issue_execution_fence(ctx);
  TaskLauncher launcher(FENCE_CHILD_TASK_ID, TaskArgument());
  launcher.enable_inlining = true;
  const Future result = runtime->execute_task(ctx, launcher);
  // A later operation makes the traces span the fence, so the tracer may
  // still be buffering the fence when the inline task is issued
  const int unused = 0;
  done.emplace_back(runtime->execute_task(
      ctx, TaskLauncher(VALUE_TASK_ID, TaskArgument(&unused, sizeof(unused)))));
  return result;
}

static void run_fence(Context ctx, Runtime* runtime, bool traced)
{
  std::vector<Future> done;
  std::vector<Future> results;
  const int trials = traced ? TRACED_FENCE_TRIALS : FENCE_TRIALS;
  for (int trial = 0; trial < trials; trial++)
  {
    results.emplace_back(run_fence_trial(ctx, runtime, done));
    // Waiting here interrupts automatic tracing, so only the untraced mode does
    if (!traced)
      check_value(
          results.back().get_result<int>(), 1, "inline_after_execution_fence");
  }
  if (traced)
    for (const Future& result : results)
      check_value(
          result.get_result<int>(), 1, "inline_after_traced_execution_fence");
  for (const Future& future : done)
    future.get_void_result();
}

void top_level_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const char* mode = "predicates";
  const InputArgs& input = Runtime::get_input_args();
  for (int idx = 1; idx < input.argc; idx++)
    if (!strcmp(input.argv[idx], "-mode") && ((idx + 1) < input.argc))
      mode = input.argv[++idx];
  if (!strcmp(mode, "predicates"))
    run_predicates(ctx, runtime);
  else if (!strcmp(mode, "fence"))
    run_fence(ctx, runtime, false /*traced*/);
  else if (!strcmp(mode, "fence_traced"))
    run_fence(ctx, runtime, true /*traced*/);
  else
    fail("unknown mode");
}

template<typename T, T (*TASK_PTR)(
                         const Task*, const std::vector<PhysicalRegion>&,
                         Context, Runtime*)>
static void register_leaf(TaskID id, const char* name)
{
  TaskVariantRegistrar registrar(id, name);
  registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  registrar.set_leaf();
  Runtime::preregister_task_variant<T, TASK_PTR>(registrar, name);
}

template<void (*TASK_PTR)(
    const Task*, const std::vector<PhysicalRegion>&, Context, Runtime*)>
static void register_void_leaf(TaskID id, const char* name)
{
  TaskVariantRegistrar registrar(id, name);
  registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  registrar.set_leaf();
  Runtime::preregister_task_variant<TASK_PTR>(registrar, name);
}

int main(int argc, char** argv)
{
  for (int idx = 1; (idx + 1) < argc; idx++)
    if (!strcmp(argv[idx], "-mode") && !strcmp(argv[idx + 1], "fence_traced"))
      eager_auto_tracing = true;
  Runtime::set_top_level_task_id(TOP_LEVEL_TASK_ID);
  Runtime::add_registration_callback(create_mappers);
  {
    TaskVariantRegistrar registrar(TOP_LEVEL_TASK_ID, "top_level");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    Runtime::preregister_task_variant<top_level_task>(registrar, "top_level");
  }
  register_leaf<bool, gated_bool_task>(GATED_BOOL_TASK_ID, "gated_bool");
  register_leaf<int, value_task>(VALUE_TASK_ID, "value");
  register_leaf<int, child_task>(CHILD_TASK_ID, "child");
  register_leaf<int, region_child_task>(REGION_CHILD_TASK_ID, "region_child");
  register_void_leaf<effect_task>(EFFECT_TASK_ID, "effect");
  register_void_leaf<release_task>(RELEASE_TASK_ID, "release");
  register_leaf<int, fence_child_task>(FENCE_CHILD_TASK_ID, "fence_child");
  return Runtime::start(argc, argv);
}
