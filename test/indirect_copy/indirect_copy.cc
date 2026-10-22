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

// Exercise both halves of collective indirect-copy synchronization with two
// point copies. Collective source/destination indirections exchange elements;
// non-collective indirections refer only to their own point's element.
//
// The precondition case delays source 1 while a task observes destination 0.
// The postcondition case delays point 1's indirections while a later task
// overwrites source 0. Without collective synchronization these tasks can run
// too early, releasing the delayed producer and exposing the wrong data.
//
// A mapper handshake starts the delay after both copy-mapping callbacks. A
// bounded wait breaks the intentional cycle in the correct execution, where
// the observing/overwriting task cannot run until the delayed producer does.
// The local mapper keeps the task arguments' shared control pointer local,
// including when this test is launched with a networking-enabled runtime.

#include "legion.h"
#include "mappers/default_mapper.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

using namespace Legion;
using namespace Legion::Mapping;

enum TaskIDs {
  TOP_TASK_ID,
  POINTER_TASK_ID,
  WRITE_TASK_ID,
  RELEASE_TASK_ID,
  CHECK_TASK_ID
};
enum FieldIDs {
  FID_VALUE = 1,
  FID_SOURCE_PTR,
  FID_DESTINATION_PTR
};

struct Control {
  std::atomic<unsigned> mapped_copies{0};
  std::atomic<bool> release{false};
  std::mutex instance_lock;
  PhysicalInstance source_instance;
};

struct Arguments {
  Control* control;
  bool postcondition;
  bool collective_source;
  bool collective_destination;
};

static void delay_producer(Control* control)
{
  using Clock = std::chrono::steady_clock;
  const auto mapping_deadline = Clock::now() + std::chrono::seconds(10);
  while (control->mapped_copies.load() < 2)
  {
    if (Clock::now() >= mapping_deadline)
    {
      fprintf(stderr, "indirect_copy: copies did not reach mapping\n");
      abort();
    }
    std::this_thread::yield();
  }
  const auto deadline = Clock::now() + std::chrono::seconds(1);
  while (!control->release.load() && Clock::now() < deadline)
    std::this_thread::yield();
}

class IndirectCopyMapper : public DefaultMapper {
public:
  IndirectCopyMapper(
      MapperRuntime* runtime, Machine machine, Processor local,
      const std::vector<Processor>& cpus)
    : DefaultMapper(runtime, machine, local, "indirect copy test"), cpus(cpus)
  { }

  void select_task_options(
      MapperContext ctx, const Task& task, TaskOptions& output) override
  {
    DefaultMapper::select_task_options(ctx, task, output);
    output.initial_proc = cpus.front();
    output.inline_task = false;
    output.stealable = false;
  }

  void slice_task(
      MapperContext ctx, const Task& task, const SliceTaskInput& input,
      SliceTaskOutput& output) override
  {
    for (Domain::DomainPointIterator it(input.domain); it; it++)
      output.slices.emplace_back(
          Domain(it.p, it.p), cpus[it.p[0] % cpus.size()], false /*recurse*/,
          false /*stealable*/);
  }

  void map_copy(
      MapperContext ctx, const Copy& copy, const MapCopyInput& input,
      MapCopyOutput& output) override
  {
    DefaultMapper::map_copy(ctx, copy, input, output);
    Control* control = *static_cast<Control* const *>(copy.mapper_data);
    if (copy.index_point[0] == 0)
    {
      std::lock_guard<std::mutex> lock(control->instance_lock);
      control->source_instance = output.src_instances[0].front();
    }
    control->mapped_copies.fetch_add(1);
  }

  void map_task(
      MapperContext ctx, const Task& task, const MapTaskInput& input,
      MapTaskOutput& output) override
  {
    DefaultMapper::map_task(ctx, task, input, output);
    // Keep the top-level task and producers on their selected processors so
    // polling cannot prevent the top-level task from resuming to issue the copy.
    if (task.task_id == TOP_TASK_ID || task.task_id == POINTER_TASK_ID ||
        task.task_id == WRITE_TASK_ID)
      output.target_procs.assign(1, task.target_proc);
    if (task.task_id != RELEASE_TASK_ID)
      return;
    const Arguments& args = *static_cast<const Arguments*>(task.args);
    if (!args.postcondition)
      return;
    // Force the later writer to reuse the copy's source instance. Writing a
    // different instance could hide the missing anti-dependence.
    std::lock_guard<std::mutex> lock(args.control->instance_lock);
    const PhysicalInstance instance = args.control->source_instance;
    if (output.chosen_instances[0].size() == 1 &&
        output.chosen_instances[0][0] == instance)
      return;
    runtime->release_instances(ctx, output.chosen_instances[0]);
    if (!runtime->acquire_instance(ctx, instance))
    {
      fprintf(stderr, "indirect_copy: could not acquire source instance\n");
      abort();
    }
    output.chosen_instances[0].assign(1, instance);
  }
private:
  const std::vector<Processor> cpus;
};

static void register_mappers(
    Machine machine, Runtime* runtime, const std::set<Processor>& local_procs)
{
  std::vector<Processor> cpus;
  for (Processor proc : local_procs)
    if (proc.kind() == Processor::LOC_PROC)
      cpus.push_back(proc);
  if (cpus.size() < 2)
  {
    fprintf(stderr, "indirect_copy requires at least two CPUs (-ll:cpu 2)\n");
    abort();
  }
  for (Processor proc : cpus)
    runtime->replace_default_mapper(
        new IndirectCopyMapper(
            runtime->get_mapper_runtime(), machine, proc, cpus),
        proc);
}

static void pointer_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const Arguments& args = *static_cast<const Arguments*>(task->args);
  const int point = task->index_point[0];
  if (args.postcondition && point == 1)
    delay_producer(args.control);
  FieldAccessor<LEGION_WRITE_DISCARD, Point<1>, 1> source(
      regions[0], FID_SOURCE_PTR);
  FieldAccessor<LEGION_WRITE_DISCARD, Point<1>, 1> destination(
      regions[0], FID_DESTINATION_PTR);
  source[point] = Point<1>(args.collective_source ? 1 - point : point);
  destination[point] =
      Point<1>(args.collective_destination ? 1 - point : point);
}

static void write_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const Arguments& args = *static_cast<const Arguments*>(task->args);
  const int point = task->index_point[0];
  if (!args.postcondition && point == 1)
    delay_producer(args.control);
  FieldAccessor<LEGION_WRITE_DISCARD, int, 1> value(regions[0], FID_VALUE);
  value[point] = 100 + point;
}

static void release_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const Arguments& args = *static_cast<const Arguments*>(task->args);
  if (args.postcondition)
  {
    FieldAccessor<LEGION_READ_WRITE, int, 1> value(regions[0], FID_VALUE);
    value[0] = 999;
  }
  args.control->release.store(true);
}

static bool check_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  const Arguments& args = *static_cast<const Arguments*>(task->args);
  FieldAccessor<LEGION_READ_ONLY, int, 1> value(regions[0], FID_VALUE);
  bool success = true;
  for (int point = 0; point < 2; point++)
  {
    const int expected =
        100 + ((args.collective_source != args.collective_destination) ?
                   1 - point :
                   point);
    if (value[point] != expected)
    {
      fprintf(
          stderr, "%s (source=%d destination=%d): dst[%d]=%d, expected %d\n",
          args.postcondition ? "postcondition" : "precondition",
          args.collective_source, args.collective_destination, point,
          int(value[point]), expected);
      success = false;
    }
  }
  return success;
}

static bool run_case(
    Context ctx, Runtime* runtime, bool postcondition, bool collective_source,
    bool collective_destination)
{
  Control control;
  Control* control_ptr = &control;
  const Arguments args{
      &control, postcondition, collective_source, collective_destination};
  const IndexSpace space = runtime->create_index_space(ctx, Rect<1>(0, 1));
  const IndexSpace colors = runtime->create_index_space(ctx, Rect<1>(0, 1));
  const FieldSpace fields = runtime->create_field_space(ctx);
  {
    FieldAllocator allocator = runtime->create_field_allocator(ctx, fields);
    allocator.allocate_field(sizeof(int), FID_VALUE);
    allocator.allocate_field(sizeof(Point<1>), FID_SOURCE_PTR);
    allocator.allocate_field(sizeof(Point<1>), FID_DESTINATION_PTR);
  }
  const LogicalRegion source =
      runtime->create_logical_region(ctx, space, fields);
  const LogicalRegion destination =
      runtime->create_logical_region(ctx, space, fields);
  const LogicalRegion pointers =
      runtime->create_logical_region(ctx, space, fields);
  const IndexPartition partition =
      runtime->create_equal_partition(ctx, space, colors);
  const LogicalPartition source_parts =
      runtime->get_logical_partition(ctx, source, partition);
  const LogicalPartition destination_parts =
      runtime->get_logical_partition(ctx, destination, partition);
  const LogicalPartition pointer_parts =
      runtime->get_logical_partition(ctx, pointers, partition);

  // Initialize and retain the source storage throughout the test. The mapper
  // also forces the later writer to reuse the instance chosen for the copy.
  int source_values[2] = {-1, -1};
  Realm::ExternalMemoryResource resource(source_values, sizeof(source_values));
  AttachLauncher attach(
      LEGION_EXTERNAL_INSTANCE, source, source, true /*restricted*/,
      false /*mapped*/);
  attach.initialize_constraints(false, true, std::vector<FieldID>{FID_VALUE});
  attach.privilege_fields.insert(FID_VALUE);
  attach.external_resource = &resource;
  const PhysicalRegion attached =
      runtime->attach_external_resource(ctx, attach);

  IndexLauncher init(
      POINTER_TASK_ID, colors, TaskArgument(&args, sizeof(args)),
      ArgumentMap());
  init.add_region_requirement(
      RegionRequirement(
          pointer_parts, 0, LEGION_WRITE_DISCARD, LEGION_EXCLUSIVE, pointers)
          .add_field(FID_SOURCE_PTR)
          .add_field(FID_DESTINATION_PTR));
  runtime->execute_index_space(ctx, init);
  IndexLauncher write(
      WRITE_TASK_ID, colors, TaskArgument(&args, sizeof(args)), ArgumentMap());
  write.add_region_requirement(
      RegionRequirement(
          source_parts, 0, LEGION_WRITE_DISCARD, LEGION_EXCLUSIVE, source)
          .add_field(FID_VALUE));
  runtime->execute_index_space(ctx, write);

  IndexCopyLauncher copy(colors);
  copy.map_arg = UntypedBuffer(&control_ptr, sizeof(control_ptr));
  copy.add_copy_requirements(
      RegionRequirement(
          source_parts, 0, LEGION_READ_ONLY, LEGION_EXCLUSIVE, source)
          .add_field(FID_VALUE),
      RegionRequirement(
          destination_parts, 0, LEGION_WRITE_DISCARD, LEGION_EXCLUSIVE,
          destination)
          .add_field(FID_VALUE));
  copy.add_src_indirect_field(
      FID_SOURCE_PTR,
      RegionRequirement(
          pointer_parts, 0, LEGION_READ_ONLY, LEGION_EXCLUSIVE, pointers),
      false);
  copy.add_dst_indirect_field(
      FID_DESTINATION_PTR,
      RegionRequirement(
          pointer_parts, 0, LEGION_READ_ONLY, LEGION_EXCLUSIVE, pointers),
      false);
  copy.collective_src_indirect_points = collective_source;
  copy.collective_dst_indirect_points = collective_destination;
  copy.possible_src_indirect_out_of_range = false;
  copy.possible_dst_indirect_out_of_range = false;
  copy.possible_dst_indirect_aliasing = false;
  runtime->issue_copy_operation(ctx, copy);

  TaskLauncher release(RELEASE_TASK_ID, TaskArgument(&args, sizeof(args)));
  const LogicalRegion observed = runtime->get_logical_subregion_by_color(
      ctx, postcondition ? source_parts : destination_parts, 0);
  release.add_region_requirement(
      RegionRequirement(
          observed, postcondition ? LEGION_READ_WRITE : LEGION_READ_ONLY,
          LEGION_EXCLUSIVE, postcondition ? source : destination)
          .add_field(FID_VALUE));
  const Future released = runtime->execute_task(ctx, release);
  TaskLauncher check(CHECK_TASK_ID, TaskArgument(&args, sizeof(args)));
  check.add_region_requirement(
      RegionRequirement(
          destination, LEGION_READ_ONLY, LEGION_EXCLUSIVE, destination)
          .add_field(FID_VALUE));
  const bool success = runtime->execute_task(ctx, check).get_result<bool>();
  released.get_void_result();
  runtime->detach_external_resource(ctx, attached).get_void_result();
  runtime->destroy_logical_region(ctx, source);
  runtime->destroy_logical_region(ctx, destination);
  runtime->destroy_logical_region(ctx, pointers);
  runtime->destroy_field_space(ctx, fields);
  runtime->destroy_index_space(ctx, space);
  runtime->destroy_index_space(ctx, colors);
  return success;
}

static void top_task(
    const Task*, const std::vector<PhysicalRegion>&, Context ctx,
    Runtime* runtime)
{
  bool postcondition = false;
  const InputArgs& args = Runtime::get_input_args();
  for (int i = 1; i < args.argc; i++)
    if (!strcmp(args.argv[i], "-postcondition"))
      postcondition = true;
  bool success = true;
  for (unsigned flags = 0; flags < 4; flags++)
    if (!run_case(ctx, runtime, postcondition, flags & 1, flags & 2))
      success = false;
  printf(
      "indirect_copy %s: %s\n",
      postcondition ? "postcondition" : "precondition",
      success ? "PASS" : "FAIL");
  if (!success)
    Runtime::set_return_code(1);
}

int main(int argc, char** argv)
{
  Runtime::set_top_level_task_id(TOP_TASK_ID);
  Runtime::add_registration_callback(register_mappers);
  TaskVariantRegistrar top(TOP_TASK_ID, "top");
  top.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  Runtime::preregister_task_variant<top_task>(top, "top");
  TaskVariantRegistrar pointers(POINTER_TASK_ID, "pointers");
  pointers.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  pointers.set_leaf();
  Runtime::preregister_task_variant<pointer_task>(pointers, "pointers");
  TaskVariantRegistrar write(WRITE_TASK_ID, "write");
  write.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  write.set_leaf();
  Runtime::preregister_task_variant<write_task>(write, "write");
  TaskVariantRegistrar release(RELEASE_TASK_ID, "release");
  release.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  release.set_leaf();
  Runtime::preregister_task_variant<release_task>(release, "release");
  TaskVariantRegistrar check(CHECK_TASK_ID, "check");
  check.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  check.set_leaf();
  Runtime::preregister_task_variant<bool, check_task>(check, "check");
  return Runtime::start(argc, argv);
}
