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

#include "common.h"
#include "realm.h"
#include "realm/realm_c.h"
#include "realm/logging.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

Realm::Logger log_app("app");

#define VERIFY(cond)                                                                     \
  do {                                                                                   \
    if(!(cond)) {                                                                        \
      fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      abort();                                                                           \
    }                                                                                    \
  } while(0)

#define VERIFY_REALM(expr)                                                               \
  do {                                                                                   \
    realm_status_t _s = (expr);                                                          \
    if(_s != REALM_SUCCESS) {                                                            \
      fprintf(stderr, "REALM ERROR %d at %s:%d: %s\n", (int)_s, __FILE__, __LINE__,      \
              #expr);                                                                    \
      abort();                                                                           \
    }                                                                                    \
  } while(0)

enum
{
  TOP_LEVEL_TASK = REALM_TASK_ID_FIRST_AVAILABLE + 0,
  PHASE_WORKER_TASK,
  REDUCE_WORKER_TASK,
  ALTER_WORKER_TASK,
  REMOTE_ALTER_WORKER_TASK,
  CHECK_RESULT_TASK,
  WAIT_ON_BARRIER_TASK,
};

enum
{
  REDOP_ADD = 1,
};

class ReductionOpLongAdd {
public:
  typedef long long LHS;
  typedef long long RHS;

  template <bool EXCL>
  static void apply(LHS &lhs, RHS rhs)
  {
    lhs += rhs;
  }

  static const RHS identity;

  template <bool EXCL>
  static void fold(RHS &rhs1, RHS rhs2)
  {
    rhs1 += rhs2;
  }
};

const ReductionOpLongAdd::RHS ReductionOpLongAdd::identity = 0;

struct ProcCollectArgs {
  std::vector<realm_processor_t> procs;
};

static realm_status_t REALM_FNPTR collect_proc(realm_processor_t p, void *user_data)
{
  ProcCollectArgs *args = reinterpret_cast<ProcCollectArgs *>(user_data);
  args->procs.push_back(p);
  return REALM_SUCCESS;
}

struct PhaseWorkerArgs {
  realm_barrier_t barrier;
  int num_phases;
  int worker_id;
};

void REALM_FNPTR phase_worker_task(const void *args, size_t arglen, const void *userdata,
                                   size_t userlen, realm_processor_t proc)
{
  VERIFY(arglen == sizeof(PhaseWorkerArgs));
  const PhaseWorkerArgs *a = reinterpret_cast<const PhaseWorkerArgs *>(args);
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));

  realm_barrier_t b = a->barrier;
  for(int p = 0; p < a->num_phases; p++) {
    realm_barrier_t prev = REALM_NO_BARRIER;
    VERIFY_REALM(realm_barrier_get_previous_phase(runtime, b, &prev));
    int prev_triggered = 0;
    VERIFY_REALM(realm_event_has_triggered(runtime, prev.id, &prev_triggered, nullptr));
    VERIFY(prev_triggered == 1);

    VERIFY_REALM(realm_barrier_arrive(runtime, b, 1, REALM_NO_EVENT, nullptr, 0));
    int poisoned = 1;
    VERIFY_REALM(realm_event_wait(runtime, b.id, REALM_WAIT_INFINITE, &poisoned));
    VERIFY(poisoned == 0);

    int triggered = 0;
    VERIFY_REALM(realm_event_has_triggered(runtime, b.id, &triggered, &poisoned));
    VERIFY(triggered == 1);
    VERIFY(poisoned == 0);

    VERIFY_REALM(realm_barrier_advance(runtime, b, &b));
    VERIFY(b.id != REALM_NO_EVENT);
    VERIFY(b.timestamp == 0ULL);
  }
}

struct ReduceWorkerArgs {
  realm_barrier_t barrier;
  int num_phases;
  int worker_id;
  int num_workers;
  long long init_val;
};

void REALM_FNPTR reduce_worker_task(const void *args, size_t arglen, const void *userdata,
                                    size_t userlen, realm_processor_t proc)
{
  VERIFY(arglen == sizeof(ReduceWorkerArgs));
  const ReduceWorkerArgs *a = reinterpret_cast<const ReduceWorkerArgs *>(args);
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));

  realm_barrier_t b = a->barrier;
  for(int p = 0; p < a->num_phases; p++) {
    long long val = (long long)(p + 1) * (long long)(a->worker_id + 1);
    VERIFY_REALM(realm_barrier_arrive(runtime, b, 1, REALM_NO_EVENT, &val, sizeof(val)));

    // Subscribe and wait, then retrieve reduction result
    VERIFY_REALM(realm_event_subscribe(runtime, b.id));
    int poisoned = 1;
    VERIFY_REALM(realm_event_wait(runtime, b.id, REALM_WAIT_INFINITE, &poisoned));
    VERIFY(poisoned == 0);

    long long result = 0;
    int ready = 0;
    VERIFY_REALM(realm_barrier_get_result(runtime, b, &result, sizeof(result), &ready));
    VERIFY(ready == 1);
    long long expected = a->init_val + (long long)(p + 1) * (long long)a->num_workers *
                                           (long long)(a->num_workers + 1) / 2;
    VERIFY(result == expected);

    VERIFY_REALM(realm_barrier_advance(runtime, b, &b));
  }
}

struct CheckResultArgs {
  realm_barrier_t barrier;
  long long expected;
};

void REALM_FNPTR check_result_task(const void *args, size_t arglen, const void *userdata,
                                   size_t userlen, realm_processor_t proc)
{
  VERIFY(arglen == sizeof(CheckResultArgs));
  const CheckResultArgs *a = reinterpret_cast<const CheckResultArgs *>(args);
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));

  long long result = 0;
  int ready = 0;
  VERIFY_REALM(
      realm_barrier_get_result(runtime, a->barrier, &result, sizeof(result), &ready));
  VERIFY(ready == 1);
  VERIFY(result == a->expected);
}

struct AlterWorkerArgs {
  realm_barrier_t barrier;
  unsigned arrive_count;
};

void REALM_FNPTR alter_worker_task(const void *args, size_t arglen, const void *userdata,
                                   size_t userlen, realm_processor_t proc)
{
  VERIFY(arglen == sizeof(AlterWorkerArgs));
  const AlterWorkerArgs *a = reinterpret_cast<const AlterWorkerArgs *>(args);
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));
  VERIFY_REALM(realm_barrier_arrive(runtime, a->barrier, a->arrive_count, REALM_NO_EVENT,
                                    nullptr, 0));
}

struct RemoteAlterWorkerArgs {
  realm_barrier_t barrier;
};

void REALM_FNPTR remote_alter_worker_task(const void *args, size_t arglen,
                                          const void *userdata, size_t userlen,
                                          realm_processor_t proc)
{
  VERIFY(arglen == sizeof(RemoteAlterWorkerArgs));
  const RemoteAlterWorkerArgs *a = reinterpret_cast<const RemoteAlterWorkerArgs *>(args);
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));

  // Raise count by +1 from this (potentially remote) rank; make both the reserved
  // arrival and the added arrival on the returned handle carrying the alteration
  // timestamp.
  realm_barrier_t b1_raised = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_alter_arrival_count(runtime, a->barrier, 1, &b1_raised));
  VERIFY(b1_raised.timestamp != 0ULL);

  VERIFY_REALM(realm_barrier_arrive(runtime, b1_raised, 2, REALM_NO_EVENT, nullptr, 0));

  VERIFY_REALM(realm_event_subscribe(runtime, a->barrier.id));
  int poisoned = 1;
  VERIFY_REALM(realm_event_wait(runtime, a->barrier.id, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);

  // Gen 2 uses the base arrival count of 2 (1 from owner, 1 from this worker).
  realm_barrier_t b2 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_advance(runtime, b1_raised, &b2));
  VERIFY(b2.timestamp == 0ULL);
  VERIFY_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, b2.id, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);
}

static std::atomic<int> wait_on_barrier_ran{0};

void REALM_FNPTR wait_on_barrier_task(const void *args, size_t arglen,
                                      const void *userdata, size_t userlen,
                                      realm_processor_t proc)
{
  wait_on_barrier_ran.fetch_add(1);
}

static void test_multi_phase_plain_barrier(realm_runtime_t runtime,
                                           const std::vector<realm_processor_t> &procs)
{
  const int num_workers = 4;
  const int num_phases = 5;

  realm_barrier_t b = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_create(runtime, num_workers, 0, nullptr, 0, &b));
  VERIFY(b.id != REALM_NO_EVENT);
  VERIFY(b.timestamp == 0ULL);

  std::vector<realm_event_t> task_events(num_workers, REALM_NO_EVENT);
  for(int i = 0; i < num_workers; i++) {
    PhaseWorkerArgs args{b, num_phases, i};
    VERIFY_REALM(realm_processor_spawn(runtime, procs[i % procs.size()],
                                       PHASE_WORKER_TASK, &args, sizeof(args), nullptr,
                                       REALM_NO_EVENT, 0, &task_events[i]));
  }

  realm_event_t all_done = REALM_NO_EVENT;
  VERIFY_REALM(
      realm_event_merge(runtime, task_events.data(), task_events.size(), &all_done, 0));
  int poisoned = 1;
  VERIFY_REALM(realm_event_wait(runtime, all_done, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);
  VERIFY_REALM(realm_barrier_destroy(runtime, b));
  log_app.info("test_multi_phase_plain_barrier PASSED");
}

static void test_deferred_arrive_timedwait_and_merge(realm_runtime_t runtime,
                                                     realm_processor_t proc)
{
  realm_barrier_t b1 = REALM_NO_BARRIER;
  realm_barrier_t b2 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b1));
  VERIFY_REALM(realm_barrier_create(runtime, 1, 0, nullptr, 0, &b2));

  realm_user_event_t gate = REALM_NO_USER_EVENT;
  VERIFY_REALM(realm_user_event_create(runtime, &gate));

  // First arrival immediate, second deferred on user event `gate`
  VERIFY_REALM(realm_barrier_arrive(runtime, b1, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_barrier_arrive(runtime, b1, 1, gate, nullptr, 0));

  // Spawn a task preconditioned directly on barrier `b1.id`
  wait_on_barrier_ran.store(0);
  realm_event_t task_ev = REALM_NO_EVENT;
  VERIFY_REALM(realm_processor_spawn(runtime, proc, WAIT_ON_BARRIER_TASK, nullptr, 0,
                                     nullptr, b1.id, 0, &task_ev));

  // Merge barrier b1.id and barrier b2.id
  realm_event_t to_merge[2] = {b1.id, b2.id};
  realm_event_t merged = REALM_NO_EVENT;
  VERIFY_REALM(realm_event_merge(runtime, to_merge, 2, &merged, 0));

  // Timed wait before gate triggers should time out without triggering
  int poisoned = 1;
  VERIFY_REALM(realm_event_wait(runtime, b1.id, 1000000LL /* 1ms */, &poisoned));
  int triggered = 1;
  VERIFY_REALM(realm_event_has_triggered(runtime, b1.id, &triggered, &poisoned));
  VERIFY(triggered == 0);
  VERIFY(poisoned == 0);
  VERIFY(wait_on_barrier_ran.load() == 0);

  // Trigger gate -> b1 triggers -> task runs
  VERIFY_REALM(realm_user_event_trigger(runtime, gate, REALM_NO_EVENT, 0));
  VERIFY_REALM(realm_event_wait(runtime, b1.id, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);
  VERIFY_REALM(realm_event_wait(runtime, task_ev, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);
  VERIFY(wait_on_barrier_ran.load() == 1);

  // Merged event still waits on b2
  VERIFY_REALM(realm_event_has_triggered(runtime, merged, &triggered, nullptr));
  VERIFY(triggered == 0);

  // Arrive on b2 preconditioned on b1.id (barrier-on-barrier wait_on)
  VERIFY_REALM(realm_barrier_arrive(runtime, b2, 1, b1.id, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, merged, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);

  VERIFY_REALM(realm_barrier_destroy(runtime, b1));
  VERIFY_REALM(realm_barrier_destroy(runtime, b2));
  log_app.info("test_deferred_arrive_timedwait_and_merge PASSED");
}

static void test_alter_arrival_count(realm_runtime_t runtime,
                                     const std::vector<realm_processor_t> &procs)
{
  // Create barrier with initial expected_arrivals = 2
  realm_barrier_t b1 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b1));

  // Raise count by +2 (total 4), keeping a reserved arrival and sending all
  // altered arrivals on the returned handle b1_raised
  realm_barrier_t b1_raised = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_alter_arrival_count(runtime, b1, 2, &b1_raised));
  VERIFY(b1_raised.timestamp != 0ULL);

  // Spawn 3 worker arrivals on b1_raised
  std::vector<realm_event_t> worker_evs(3, REALM_NO_EVENT);
  for(int i = 0; i < 3; i++) {
    AlterWorkerArgs args{b1_raised, 1};
    VERIFY_REALM(realm_processor_spawn(runtime, procs[i % procs.size()],
                                       ALTER_WORKER_TASK, &args, sizeof(args), nullptr,
                                       REALM_NO_EVENT, 0, &worker_evs[i]));
  }
  realm_event_t workers_done = REALM_NO_EVENT;
  VERIFY_REALM(
      realm_event_merge(runtime, worker_evs.data(), worker_evs.size(), &workers_done, 0));
  VERIFY_REALM(realm_event_wait(runtime, workers_done, REALM_WAIT_INFINITE, nullptr));

  // Only 3 of 4 arrivals done -> gen 1 still open
  int triggered = 1;
  VERIFY_REALM(realm_event_has_triggered(runtime, b1.id, &triggered, nullptr));
  VERIFY(triggered == 0);

  // Make the reserved arrival on b1_raised -> gen 1 triggers
  VERIFY_REALM(realm_barrier_arrive(runtime, b1_raised, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, b1.id, REALM_WAIT_INFINITE, nullptr));

  // Gen 2 uses the base arrival count of 2
  realm_barrier_t b2 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_advance(runtime, b1_raised, &b2));
  VERIFY(b2.timestamp == 0ULL);

  VERIFY_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_has_triggered(runtime, b2.id, &triggered, nullptr));
  VERIFY(triggered == 0);
  VERIFY_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, b2.id, REALM_WAIT_INFINITE, nullptr));

  // Lower a barrier with base arrival count 4 by -2 so it triggers after 2 arrivals
  realm_barrier_t b_dec = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_create(runtime, 4, 0, nullptr, 0, &b_dec));
  realm_barrier_t b_dec_lowered = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_alter_arrival_count(runtime, b_dec, -2, &b_dec_lowered));
  VERIFY_REALM(
      realm_barrier_arrive(runtime, b_dec_lowered, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_has_triggered(runtime, b_dec.id, &triggered, nullptr));
  VERIFY(triggered == 0);
  VERIFY_REALM(
      realm_barrier_arrive(runtime, b_dec_lowered, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, b_dec.id, REALM_WAIT_INFINITE, nullptr));

  // Next phase of b_dec uses base count 4 again
  realm_barrier_t b_dec2 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_advance(runtime, b_dec_lowered, &b_dec2));
  VERIFY_REALM(realm_barrier_arrive(runtime, b_dec2, 4, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, b_dec2.id, REALM_WAIT_INFINITE, nullptr));

  VERIFY_REALM(realm_barrier_destroy(runtime, b1));
  VERIFY_REALM(realm_barrier_destroy(runtime, b_dec));
  log_app.info("test_alter_arrival_count PASSED");
}

static void test_remote_alter_and_subscribe(realm_runtime_t runtime,
                                            const std::vector<realm_processor_t> &procs)
{
  realm_barrier_t b1 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b1));

  // Spawn worker on procs.back() (a remote rank when running multi-rank)
  RemoteAlterWorkerArgs args{b1};
  realm_event_t worker_ev = REALM_NO_EVENT;
  VERIFY_REALM(realm_processor_spawn(runtime, procs.back(), REMOTE_ALTER_WORKER_TASK,
                                     &args, sizeof(args), nullptr, REALM_NO_EVENT, 0,
                                     &worker_ev));

  // Owner makes its 1 pre-existing arrival on gen 1 (worker raises +1 and makes 2)
  VERIFY_REALM(realm_barrier_arrive(runtime, b1, 1, REALM_NO_EVENT, nullptr, 0));
  int poisoned = 1;
  VERIFY_REALM(realm_event_wait(runtime, b1.id, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);

  // Gen 2 uses the base arrival count of 2: owner makes 1, worker makes 1
  realm_barrier_t b2 = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_advance(runtime, b1, &b2));
  VERIFY_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, nullptr, 0));
  VERIFY_REALM(realm_event_wait(runtime, b2.id, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);

  VERIFY_REALM(realm_event_wait(runtime, worker_ev, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);
  VERIFY_REALM(realm_barrier_destroy(runtime, b1));
  log_app.info("test_remote_alter_and_subscribe PASSED");
}

static void test_reduction_barrier(realm_runtime_t runtime,
                                   const std::vector<realm_processor_t> &procs)
{
  const int num_workers = 4;
  const int num_phases = 3;
  const long long init_val = 42;

  realm_barrier_t b = REALM_NO_BARRIER;
  VERIFY_REALM(realm_barrier_create(runtime, num_workers, REDOP_ADD, &init_val,
                                    sizeof(init_val), &b));

  // Spawn check tasks preconditioned on each phase's barrier before workers arrive
  std::vector<realm_event_t> task_events;
  {
    realm_barrier_t cb = b;
    for(int p = 0; p < num_phases; p++) {
      long long expected =
          init_val + (long long)(p + 1) * num_workers * (num_workers + 1) / 2;
      CheckResultArgs args{cb, expected};
      realm_event_t ev = REALM_NO_EVENT;
      VERIFY_REALM(realm_processor_spawn(runtime, procs[p % procs.size()],
                                         CHECK_RESULT_TASK, &args, sizeof(args), nullptr,
                                         cb.id, 0, &ev));
      task_events.push_back(ev);
      VERIFY_REALM(realm_barrier_advance(runtime, cb, &cb));
    }
  }

  for(int i = 0; i < num_workers; i++) {
    ReduceWorkerArgs args{b, num_phases, i, num_workers, init_val};
    realm_event_t ev = REALM_NO_EVENT;
    VERIFY_REALM(realm_processor_spawn(runtime, procs[i % procs.size()],
                                       REDUCE_WORKER_TASK, &args, sizeof(args), nullptr,
                                       REALM_NO_EVENT, 0, &ev));
    task_events.push_back(ev);
  }

  realm_event_t all_done = REALM_NO_EVENT;
  VERIFY_REALM(
      realm_event_merge(runtime, task_events.data(), task_events.size(), &all_done, 0));
  int poisoned = 1;
  VERIFY_REALM(realm_event_wait(runtime, all_done, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);
  VERIFY_REALM(realm_barrier_destroy(runtime, b));
  log_app.info("test_reduction_barrier PASSED");
}

void REALM_FNPTR top_level_task(const void *args, size_t arglen, const void *userdata,
                                size_t userlen, realm_processor_t proc)
{
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));

  realm_processor_query_t proc_query;
  VERIFY_REALM(realm_processor_query_create(runtime, &proc_query));
  VERIFY_REALM(realm_processor_query_restrict_to_kind(proc_query, LOC_PROC));
  ProcCollectArgs collected;
  VERIFY_REALM(
      realm_processor_query_iter(proc_query, collect_proc, &collected, SIZE_MAX));
  VERIFY_REALM(realm_processor_query_destroy(proc_query));
  VERIFY(!collected.procs.empty());

  test_multi_phase_plain_barrier(runtime, collected.procs);
  test_deferred_arrive_timedwait_and_merge(runtime, proc);
  test_alter_arrival_count(runtime, collected.procs);
  test_remote_alter_and_subscribe(runtime, collected.procs);
  test_reduction_barrier(runtime, collected.procs);
}

int main(int argc, char **argv)
{
  realm_runtime_t runtime;
  VERIFY_REALM(realm_runtime_create(&runtime));
  VERIFY_REALM(realm_runtime_init(runtime, &argc, &argv));

  // Register reduction op via C++ Runtime interface for reduction barrier tests
  VERIFY(Realm::Runtime::get_runtime().register_reduction<ReductionOpLongAdd>(REDOP_ADD));

  struct TaskReg {
    realm_task_func_id_t id;
    realm_task_pointer_t fn;
  } tasks[] = {
      {TOP_LEVEL_TASK, top_level_task},
      {PHASE_WORKER_TASK, phase_worker_task},
      {REDUCE_WORKER_TASK, reduce_worker_task},
      {ALTER_WORKER_TASK, alter_worker_task},
      {REMOTE_ALTER_WORKER_TASK, remote_alter_worker_task},
      {CHECK_RESULT_TASK, check_result_task},
      {WAIT_ON_BARRIER_TASK, wait_on_barrier_task},
  };

  for(const TaskReg &t : tasks) {
    realm_event_t reg_ev = REALM_NO_EVENT;
    VERIFY_REALM(realm_processor_register_task_by_kind(
        runtime, LOC_PROC, REALM_REGISTER_TASK_DEFAULT, t.id, t.fn, nullptr, 0, &reg_ev));
    VERIFY_REALM(realm_event_wait(runtime, reg_ev, REALM_WAIT_INFINITE, nullptr));
  }

  realm_processor_query_t proc_query;
  VERIFY_REALM(realm_processor_query_create(runtime, &proc_query));
  VERIFY_REALM(realm_processor_query_restrict_to_kind(proc_query, LOC_PROC));
  realm_processor_t proc = REALM_NO_PROC;
  realm_processor_query_first(proc_query, &proc);
  VERIFY_REALM(realm_processor_query_destroy(proc_query));
  VERIFY(proc != REALM_NO_PROC);

  realm_event_t e = REALM_NO_EVENT;
  VERIFY_REALM(realm_runtime_collective_spawn(runtime, proc, TOP_LEVEL_TASK, nullptr, 0,
                                              REALM_NO_EVENT, 0, &e));

  VERIFY_REALM(realm_runtime_signal_shutdown(runtime, e, 0));
  VERIFY_REALM(realm_runtime_wait_for_shutdown(runtime));
  VERIFY_REALM(realm_runtime_destroy(runtime));

  return 0;
}
