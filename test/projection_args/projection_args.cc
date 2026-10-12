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

#include <cassert>
#include <cstdio>
#include <cstring>
#include "legion.h"
#include "default_mapper.h"

using namespace Legion;

enum TaskIDs { TOP_LEVEL_TASK_ID, WRITE_TASK_ID, CHECK_TASK_ID };
enum { FID_VALUE, PROJECTION_ID = 1, PARTITION_COLOR = 7, NUM_POINTS = 4 };

bool replicate = false;

class ReplicationMapper : public Mapping::DefaultMapper {
public:
  ReplicationMapper(Machine machine, Runtime *runtime, Processor local)
    : DefaultMapper(runtime->get_mapper_runtime(), machine, local)
  {
    Machine::ProcessorQuery query(machine);
    query.only_kind(Processor::LOC_PROC);
    for (auto it = query.begin(); it != query.end(); it++)
      cpus.push_back(*it);
  }

  void select_task_options(Mapping::MapperContext ctx, const Task &task,
                          TaskOptions &output) override
  {
    DefaultMapper::select_task_options(ctx, task, output);
    output.replicate = replicate && task.task_id == TOP_LEVEL_TASK_ID;
  }

  void replicate_task(Mapping::MapperContext ctx, const Task &task,
                      const ReplicateTaskInput &input,
                      ReplicateTaskOutput &output) override
  {
    assert(cpus.size() > 1);
    output.chosen_variant = default_find_preferred_variant(
        task, ctx, true, true, Processor::LOC_PROC).variant;
    output.target_processors = cpus;
  }
private:
  std::vector<Processor> cpus;
};

void register_mappers(Machine machine, Runtime *runtime,
                      const std::set<Processor> &local_procs)
{
  for (Processor local : local_procs)
    runtime->replace_default_mapper(new ReplicationMapper(machine, runtime, local), local);
}

// The same registered functor selects different subregions based on its
// requirement arguments. Depth one prevents the shallow-disjoint shortcut
// from hiding the need to distinguish the projection identities in Spy.
class ArgumentProjection : public ProjectionFunctor {
public:
  bool is_functional(void) const override { return true; }
  unsigned get_depth(void) const override { return 1; }

  LogicalRegion project(LogicalRegion upper, const DomainPoint &point,
                        const Domain &launch_domain) override
  {
    const unsigned char offset = 0;
    return project(upper, point, launch_domain, &offset, sizeof(offset));
  }

  LogicalRegion project(LogicalRegion upper, const DomainPoint &point,
                        const Domain &launch_domain,
                        const void *args, size_t size) override
  {
    assert(size > 0);
    const unsigned char offset = *static_cast<const unsigned char*>(args);
    LogicalPartition partition =
      runtime->get_logical_partition_by_color(upper, PARTITION_COLOR);
    return runtime->get_logical_subregion_by_color(
        partition, DomainPoint(Point<1>(point[0] + offset)));
  }
};

void write_task(const Task *task, const std::vector<PhysicalRegion> &regions,
                Context ctx, Runtime *runtime)
{
  const int value = *static_cast<const int*>(task->args);
  const FieldAccessor<WRITE_DISCARD, int, 1> accessor(regions[0], FID_VALUE);
  const Rect<1> bounds = runtime->get_index_space_domain(
      ctx, task->regions[0].region.get_index_space());
  for (PointInRectIterator<1> point(bounds); point(); point++)
    accessor[*point] = value;
}

void check_task(const Task *task, const std::vector<PhysicalRegion> &regions,
                Context ctx, Runtime *runtime)
{
  const FieldAccessor<READ_ONLY, int, 1> accessor(regions[0], FID_VALUE);
  for (int point = 0; point < 2 * NUM_POINTS; point++)
    assert(accessor[Point<1>(point)] == (point < NUM_POINTS ? 40 : 20));
  printf("Projection argument test passed\n");
}

RegionRequirement projected_requirement(LogicalRegion region,
    PrivilegeMode privilege, const void *args, size_t size)
{
  RegionRequirement req(region, PROJECTION_ID, privilege, EXCLUSIVE, region);
  req.add_field(FID_VALUE);
  if (size > 0)
    req.set_projection_args(args, size);
  return req;
}

void top_level_task(const Task *task, const std::vector<PhysicalRegion> &regions,
                    Context ctx, Runtime *runtime)
{
  assert(!replicate || task->get_total_shards() > 1);
  const IndexSpace elements = runtime->create_index_space(ctx, Rect<1>(0, 2 * NUM_POINTS - 1));
  const IndexSpace colors = runtime->create_index_space(ctx, Rect<1>(0, 2 * NUM_POINTS - 1));
  const IndexSpace launch = runtime->create_index_space(ctx, Rect<1>(0, NUM_POINTS - 1));
  const IndexPartition partition = runtime->create_equal_partition(
      ctx, elements, colors, 1, PARTITION_COLOR);
  const FieldSpace fields = runtime->create_field_space(ctx);
  runtime->create_field_allocator(ctx, fields).allocate_field(sizeof(int), FID_VALUE);
  const LogicalRegion input = runtime->create_logical_region(ctx, elements, fields);
  const LogicalRegion output = runtime->create_logical_region(ctx, elements, fields);

  const unsigned char first = 0, same_first = 0, second = NUM_POINTS;
  // Include a full hash block and a tail, with the same first byte but a
  // different length from 'first'. The functor deliberately ignores the tail.
  const unsigned char longer_first[17] = {};
  const void *args[] = {&first, &same_first, &second, longer_first, nullptr};
  const size_t sizes[] = {1, 1, 1, sizeof(longer_first), 0};
  const int values[] = {10, 10, 20, 30, 40};
  for (unsigned idx = 0; idx < 5; idx++) {
    IndexLauncher launcher(WRITE_TASK_ID, launch,
        TaskArgument(&values[idx], sizeof(int)), ArgumentMap());
    launcher.add_region_requirement(projected_requirement(
        input, WRITE_DISCARD, args[idx], sizes[idx]));
    runtime->execute_index_space(ctx, launcher);
  }

  const int initial = -1;
  IndexFillLauncher fill(colors, runtime->get_logical_partition(ctx, output, partition),
                         output, UntypedBuffer(&initial, sizeof(initial)));
  fill.add_field(FID_VALUE);
  runtime->fill_fields(ctx, fill);

  for (unsigned idx = 0; idx < 2; idx++) {
    IndexCopyLauncher copy(launch);
    const unsigned char src_offset = idx == 0 ? first : second;
    const unsigned char dst_offset = src_offset;
    copy.add_copy_requirements(
        projected_requirement(input, READ_ONLY, &src_offset, sizeof(src_offset)),
        projected_requirement(output, WRITE_DISCARD, &dst_offset, sizeof(dst_offset)));
    runtime->issue_copy_operation(ctx, copy);
  }

  TaskLauncher check(CHECK_TASK_ID, TaskArgument());
  check.add_region_requirement(RegionRequirement(output, READ_ONLY, EXCLUSIVE, output));
  check.region_requirements[0].add_field(FID_VALUE);
  runtime->execute_task(ctx, check);

  runtime->destroy_logical_region(ctx, input);
  runtime->destroy_logical_region(ctx, output);
  runtime->destroy_field_space(ctx, fields);
  runtime->destroy_index_space(ctx, elements);
  runtime->destroy_index_space(ctx, colors);
  runtime->destroy_index_space(ctx, launch);
}

int main(int argc, char **argv)
{
  for (int idx = 1; idx < argc; idx++)
    if (strcmp(argv[idx], "-replicate") == 0)
      replicate = true;
  Runtime::add_registration_callback(register_mappers);
  Runtime::set_top_level_task_id(TOP_LEVEL_TASK_ID);
  Runtime::preregister_projection_functor(PROJECTION_ID, new ArgumentProjection());
  {
    TaskVariantRegistrar registrar(TOP_LEVEL_TASK_ID, "top_level");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_replicable();
    Runtime::preregister_task_variant<top_level_task>(registrar, "top_level");
  }
  {
    TaskVariantRegistrar registrar(WRITE_TASK_ID, "write");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<write_task>(registrar, "write");
  }
  {
    TaskVariantRegistrar registrar(CHECK_TASK_ID, "check");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<check_task>(registrar, "check");
  }
  return Runtime::start(argc, argv);
}
