/* Copyright 2026 NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <sys/wait.h>
#include <unistd.h>

#include <stdio.h>
#include <legion.h>

using namespace Legion;

// The parameters are one argument :a:b:c:d (later fields optional):
//   a  every shard launches the same task (1) or shard 0 a different one (0)
//   b  whether -lg:safe_ctrlrepl is on, so a divergence is expected to abort
//   c  a blocking call to make (Test::BlockingCall), 0 for none
//   d  the call is made by every shard (1) or by shard 0 alone (0)
// A divergent configuration (a=0, or c>0 with d=0) under the checks aborts
// the Legion process on purpose; the parent still reports a pass, but a
// launcher such as mpirun reports the abort, so run those by hand with at
// least two shards, e.g. mpirun -n 2 ctrl_repl_safety :1:1:1:0 -lg:safe_ctrlrepl 1

template<typename T,
         T (FN)(const Task *task,
                const std::vector<PhysicalRegion> &regions,
                Context ctx,
                Runtime *runtime)>
void regLocTask(TaskID task_id, const char *name)
{
  TaskVariantRegistrar reg(task_id, name);
  reg.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  reg.set_replicable();
  Runtime::preregister_task_variant<T, FN>(reg, name);
}

struct Test
{
  enum ID
  {
    TASK_TOP_LEVEL,
    TASK_POSITIVE,
    TASK_NEGATIVE,
    REDOP_INTEGER_ADD,
  };

  // A blocking call some shards make and others may not
  enum BlockingCall
  {
    BLOCKING_NONE,
    BLOCKING_METADATA,   // Future::get_metadata on the reduced future
    BLOCKING_SIZE,       // Future::get_untyped_size on a task's future
    BLOCKING_MAP_POINT,  // FutureMap::get_future on an index launch
    BLOCKING_REGION,     // PhysicalRegion::wait_until_valid on an inline mapping
    BLOCKING_YIELD,      // Runtime::yield, a runtime call like the others
  };

  struct Params
  {
    int is_always_positive;
    int is_check_enabled;
    int blocking_call;  // a BlockingCall
    int blocking_all;   // every shard makes it, not only shard 0
  };

  struct Result
  {
    size_t shard_count;
    int sum;
    bool is_complete;
  };

  class IntegerAdd
  {
  public:
    typedef int RHS;
    typedef int LHS;
    static const RHS identity = 0;
    template<bool EXCL> void apply(LHS &acc, RHS cur) const { acc += cur; }
    template<bool EXCL> void fold(RHS &a, RHS b) const { a += b; }
  };

  static const int TASK_COUNT = 4;

  static void register_ops()
  {
    Runtime::register_reduction_op<IntegerAdd>(REDOP_INTEGER_ADD);
    regLocTask<int, positive>(TASK_POSITIVE, "positive");
    regLocTask<int, negative>(TASK_NEGATIVE, "negative");
    regLocTask<Result, top_level>(TASK_TOP_LEVEL, "top_level");
  }

  static Result top_level(const Task *task,
                          const std::vector<PhysicalRegion> &regions,
                          Context ctx,
                          Runtime *rt)
  {
    const Params *p = (Params *)task->args;
    const ShardID shard = rt->get_shard_id(ctx, true);
    bool pick_positive = p->is_always_positive || shard == 0;

    IndexTaskLauncher launcher(pick_positive ? TASK_POSITIVE : TASK_NEGATIVE,
                               Rect<1>(0, TASK_COUNT - 1),
                               UntypedBuffer(),
                               ArgumentMap());

    Future f = rt->execute_index_space(ctx, launcher, REDOP_INTEGER_ADD);

    // Every shard makes the same launches; only the blocking call differs
    IndexTaskLauncher points(TASK_POSITIVE, Rect<1>(0, TASK_COUNT - 1),
                             UntypedBuffer(), ArgumentMap());
    FutureMap fm = rt->execute_index_space(ctx, points);
    TaskLauncher single(TASK_POSITIVE, UntypedBuffer());
    single.point = Point<1>(0);
    Future g = rt->execute_task(ctx, single);
    IndexSpace is = rt->create_index_space(ctx, Rect<1>(0, TASK_COUNT - 1));
    FieldSpace fs = rt->create_field_space(ctx);
    rt->create_field_allocator(ctx, fs).allocate_field(sizeof(int), 0);
    LogicalRegion lr = rt->create_logical_region(ctx, is, fs);
    InlineLauncher inline_launcher(
        RegionRequirement(lr, LEGION_READ_WRITE, LEGION_EXCLUSIVE, lr));
    inline_launcher.requirement.add_field(0);
    PhysicalRegion pr = rt->map_region(ctx, inline_launcher);

    if (p->blocking_all || shard == 0)
    {
      switch (p->blocking_call)
      {
        case BLOCKING_METADATA:
        {
          size_t size = 0;
          f.get_metadata(&size);
          break;
        }
        case BLOCKING_SIZE:
          g.get_untyped_size();
          break;
        case BLOCKING_MAP_POINT:
          fm.get_future(Point<1>(0));
          break;
        case BLOCKING_REGION:
          pr.wait_until_valid(true /*silence warnings*/);
          break;
        case BLOCKING_YIELD:
          rt->yield(ctx);
          break;
        default:
          break;
      }
    }

    const Result result{rt->get_num_shards(ctx, true), f.get_result<int>()};
    rt->unmap_region(ctx, pr);
    rt->destroy_logical_region(ctx, lr);
    rt->destroy_field_space(ctx, fs);
    rt->destroy_index_space(ctx, is);
    return result;
  }

  static int positive(const Task *task,
                      const std::vector<PhysicalRegion> &regions,
                      Context ctx,
                      Runtime *rt)
  {
    return task->index_point[0] + 1;
  }

  static int negative(const Task *task,
                      const std::vector<PhysicalRegion> &regions,
                      Context ctx,
                      Runtime *rt)
  {
    return -positive(task, regions, ctx, rt);
  }

  static Result launch(const Params *params)
  {
    Runtime *rt = Runtime::get_runtime();
    TaskLauncher task(Test::TASK_TOP_LEVEL,
                      UntypedBuffer(params, sizeof *params));

    return rt->launch_top_level_task(task).get_result<Result>();
  }

  static Params parse(int argc, char **argv)
  {
    Params p{};
    // default values
    p.is_always_positive = true;

    // The parameters are the one argument of the form :a:b[:c[:d]]
    for (int i = 1; i < argc; i++)
    {
      if (argv[i][0] == ':') {
        sscanf(argv[i],
               ":%d:%d:%d:%d",
               &p.is_always_positive,
               &p.is_check_enabled,
               &p.blocking_call,
               &p.blocking_all);
        break;
      }
    }

    return p;
  }

  static bool is_expected(const Result *r, const Params *p)
  {
    int exp_sum = 0;
    for (int i = 1; i <= TASK_COUNT; i++) {
      exp_sum += i;
    }

    bool divergent_launch = !p->is_always_positive;
    bool divergent_call =
        (p->blocking_call != BLOCKING_NONE) && !p->blocking_all;
    // An aborted run reports no shard count: only the checks abort, and
    // only on something that diverges between shards
    if (!r->is_complete)
      return p->is_check_enabled && (divergent_launch || divergent_call);

    // With one shard nothing can diverge
    bool replicated = (r->shard_count > 1);
    bool expected_complete =
        !p->is_check_enabled ||
        !((divergent_launch || divergent_call) && replicated);
    bool actually_correct = (exp_sum == r->sum);
    bool expected_correct = !(divergent_launch && replicated);
    return expected_complete && actually_correct == expected_correct;
  }
};

int main(int argc, char **argv)
{
  ssize_t ret = 0;
  int result_pipe[2];
  ret = pipe(result_pipe);
  if (ret != 0) {
    return -1;
  }

  Test::Params params = Test::parse(argc, argv);
  Test::Result result{0};

  pid_t child = fork();
  if (child == 0) {
    close(result_pipe[0]);

    // Run legion in the child
    Test::register_ops();
    Runtime::start(argc, argv, /* background = */ true);
    result = Test::launch(&params);

    // Seems we haven't crashed, write result to the pipe
    result.is_complete = true;
    ret = write(result_pipe[1], &result, sizeof result);
    if (ret != sizeof result) {
      exit(-1);
    }
    exit(Runtime::wait_for_shutdown());
  }

  close(result_pipe[1]);
  // if the child crashes, it won't actually write to the pipe
  ret = read(result_pipe[0], &result, sizeof result);
  if (ret != 0 && ret != sizeof result) {
    return -1;
  }

  int status = 0;
  pid_t finished = waitpid(child, &status, 0);
  assert(finished == child);

  printf("TASK_COUNT = %d\n", Test::TASK_COUNT);

  printf("Params(is_always_positive = %d, is_check_enabled = %d, "
         "blocking_call = %d, blocking_all = %d)\n",
         params.is_always_positive,
         params.is_check_enabled,
         params.blocking_call,
         params.blocking_all);

  printf("Result(shard_count = %zd, sum = %d, is_complete = %d)\n",
         result.shard_count,
         result.sum,
         result.is_complete);

  bool passed = Test::is_expected(&result, &params);
  printf("Test %s\n", passed ? "passed" : "failed");
  return !passed;
}
