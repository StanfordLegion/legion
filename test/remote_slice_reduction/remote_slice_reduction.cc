/* Copyright 2026 NVIDIA Corporation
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

// A non-deterministic sum over an index launch whose slice runs on another
// address space, where every point returns its value in file memory. The
// remote slice then seeds its reduction buffer with the reduction identity.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

#include "legion.h"
#include "mappers/default_mapper.h"

using namespace Legion;
using namespace Legion::Mapping;

enum TaskIDs {
  TOP_LEVEL_TASK_ID,
  FILE_VALUE_TASK_ID,
  REMOVE_FILE_TASK_ID,
};

class FileValues {
public:
  static std::string file_name(coord_t point)
  {
    char buffer[128];
    snprintf(
        buffer, sizeof(buffer), "remote_slice_reduction_%d_%lld.dat",
        int(getpid()), (long long)point);
    return std::string(buffer);
  }
  // The file is removed by remove_file_task, not when the future is freed
  static void keep_file(const Realm::ExternalInstanceResource&) { }
  static int placeholder;
};

int FileValues::placeholder = 0;

class RemoteSliceMapper : public DefaultMapper {
public:
  RemoteSliceMapper(MapperRuntime* rt, Machine machine, Processor local)
    : DefaultMapper(rt, machine, local, "remote_slice_mapper")
  { }
  void slice_task(
      const MapperContext ctx, const Task& task, const SliceTaskInput& input,
      SliceTaskOutput& output) override
  {
    if ((task.task_id != FILE_VALUE_TASK_ID) &&
        (task.task_id != REMOVE_FILE_TASK_ID))
    {
      DefaultMapper::slice_task(ctx, task, input, output);
      return;
    }
    // Send every point to one CPU on the last address space, so the slice
    // is remote whenever there is more than one address space
    Machine::ProcessorQuery cpus(machine);
    cpus.only_kind(Processor::LOC_PROC);
    Processor target = local_proc;
    for (Machine::ProcessorQuery::iterator it = cpus.begin(); it != cpus.end();
         it++)
      if (it->address_space() > target.address_space())
        target = *it;
    output.slices.emplace_back(
        input.domain, target, false /*recurse*/, false /*stealable*/);
  }
  static void register_mappers(
      Machine machine, Runtime* runtime, const std::set<Processor>& procs)
  {
    for (Processor proc : procs)
      runtime->replace_default_mapper(
          new RemoteSliceMapper(runtime->get_mapper_runtime(), machine, proc),
          proc);
  }
};

static void file_value_task(
    const void* args, size_t arglen, const void* userdata, size_t userlen,
    Realm::Processor p)
{
  const Task* task;
  const std::vector<PhysicalRegion>* regions;
  Context ctx;
  Runtime* runtime;
  Runtime::legion_task_preamble(args, arglen, p, task, regions, ctx, runtime);
  const coord_t point = task->index_point[0];
  const int value = int(point) + 1;
  const std::string name = FileValues::file_name(point);
  FILE* file = fopen(name.c_str(), "wb");
  if ((file == nullptr) || (fwrite(&value, sizeof(value), 1, file) != 1) ||
      (fclose(file) != 0))
  {
    fprintf(stderr, "CHECK_FAIL cannot write %s\n", name.c_str());
    abort();
  }
  // The result lives in file memory, which the runtime cannot read directly
  const Realm::ExternalFileResource resource(name, REALM_FILE_READ_ONLY);
  Runtime::legion_task_postamble(
      ctx, &FileValues::placeholder, sizeof(value), true /*owned*/, resource,
      FileValues::keep_file);
}

static void remove_file_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  unlink(FileValues::file_name(task->index_point[0]).c_str());
}

static void top_level_task(
    const Task* task, const std::vector<PhysicalRegion>& regions, Context ctx,
    Runtime* runtime)
{
  int points = 8, trials = 4;
  const InputArgs& args = Runtime::get_input_args();
  for (int i = 1; i < args.argc; i++)
  {
    if (!strcmp(args.argv[i], "-n") && ((i + 1) < args.argc))
      points = atoi(args.argv[++i]);
    if (!strcmp(args.argv[i], "-trials") && ((i + 1) < args.argc))
      trials = atoi(args.argv[++i]);
  }
  Machine::ProcessorQuery cpus(Machine::get_machine());
  cpus.only_kind(Processor::LOC_PROC);
  AddressSpace spaces = 0;
  for (Machine::ProcessorQuery::iterator it = cpus.begin(); it != cpus.end();
       it++)
    if (it->address_space() >= spaces)
      spaces = it->address_space() + 1;
  if (spaces < 2)
    printf("note: one address space, so the slice is not remote\n");
  const Rect<1> bounds(0, points - 1);
  const int expected = points * (points + 1) / 2;
  int failures = 0;
  for (int trial = 0; trial < trials; trial++)
  {
    IndexTaskLauncher launcher(
        FILE_VALUE_TASK_ID, bounds, UntypedBuffer(), ArgumentMap());
    const Future sum = runtime->execute_index_space(
        ctx, launcher, LEGION_REDOP_SUM_INT32, false /*deterministic*/);
    const int value = sum.get_result<int>();
    if (value != expected)
    {
      printf(
          "CHECK_FAIL trial %d: sum %d, expected %d\n", trial, value, expected);
      failures++;
    }
    else
      printf("trial %d: sum %d\n", trial, value);
    IndexTaskLauncher remover(
        REMOVE_FILE_TASK_ID, bounds, UntypedBuffer(), ArgumentMap());
    runtime->execute_index_space(ctx, remover).wait_all_results();
  }
  printf("done: failures=%d\n", failures);
  if (failures > 0)
    Runtime::set_return_code(1);
}

int main(int argc, char** argv)
{
  Runtime::set_top_level_task_id(TOP_LEVEL_TASK_ID);
  {
    TaskVariantRegistrar registrar(TOP_LEVEL_TASK_ID, "top_level");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    Runtime::preregister_task_variant<top_level_task>(registrar, "top_level");
  }
  {
    TaskVariantRegistrar registrar(FILE_VALUE_TASK_ID, "file_value");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant(
        registrar, CodeDescriptor(file_value_task), nullptr, 0, "file_value",
        LEGION_AUTO_GENERATE_ID, sizeof(int), true /*has_return_type_size*/);
  }
  {
    TaskVariantRegistrar registrar(REMOVE_FILE_TASK_ID, "remove_file");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<remove_file_task>(
        registrar, "remove_file");
  }
  Runtime::add_registration_callback(RemoteSliceMapper::register_mappers);
  return Runtime::start(argc, argv);
}
