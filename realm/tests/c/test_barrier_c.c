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

/* Pure C test verifying C99/C11 compatibility of realm.h / realm_c.h barrier API */

#include "realm.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
  WORKER_TASK,
};

typedef struct worker_args_t {
  realm_barrier_t barrier;
  int phases;
} worker_args_t;

static realm_status_t REALM_FNPTR retrieve_first_proc(realm_processor_t p,
                                                      void *user_data)
{
  realm_processor_t *out = (realm_processor_t *)user_data;
  *out = p;
  return REALM_SUCCESS;
}

static void REALM_FNPTR worker_task(const void *args, size_t arglen, const void *userdata,
                                    size_t userlen, realm_processor_t proc)
{
  const worker_args_t *wa = (const worker_args_t *)args;
  realm_runtime_t runtime = NULL;
  realm_barrier_t b;
  int i;

  (void)userdata;
  (void)userlen;
  (void)proc;
  VERIFY(arglen == sizeof(worker_args_t));
  VERIFY_REALM(realm_runtime_get_runtime(&runtime));

  b = wa->barrier;
  for(i = 0; i < wa->phases; i++) {
    int poisoned = 1;
    VERIFY_REALM(realm_barrier_arrive(runtime, b, 1, REALM_NO_EVENT, NULL, 0));
    VERIFY_REALM(realm_event_subscribe(runtime, b.id));
    VERIFY_REALM(realm_event_wait(runtime, b.id, REALM_WAIT_INFINITE, &poisoned));
    VERIFY(poisoned == 0);
    VERIFY_REALM(realm_barrier_advance(runtime, b, &b));
    VERIFY(b.id != REALM_NO_EVENT);
    VERIFY(b.timestamp == 0ULL);
  }
}

static void REALM_FNPTR top_level_task(const void *args, size_t arglen,
                                       const void *userdata, size_t userlen,
                                       realm_processor_t proc)
{
  realm_runtime_t runtime = NULL;
  realm_barrier_t b = REALM_NO_BARRIER;
  realm_barrier_t b_alt = REALM_NO_BARRIER;
  realm_barrier_t b_prev = REALM_NO_BARRIER;
  realm_event_t ev1 = REALM_NO_EVENT;
  realm_event_t ev2 = REALM_NO_EVENT;
  realm_event_t evs[2];
  realm_event_t merged = REALM_NO_EVENT;
  worker_args_t wa;
  int triggered = 0;
  int poisoned = 1;

  (void)args;
  (void)arglen;
  (void)userdata;
  (void)userlen;

  VERIFY(REALM_BARRIER_MAX_PHASES > 0U);
  VERIFY(b.id == REALM_NO_EVENT);
  VERIFY(b.timestamp == 0ULL);

  VERIFY_REALM(realm_runtime_get_runtime(&runtime));
  VERIFY_REALM(realm_barrier_create(runtime, 2, 0, NULL, 0, &b));
  VERIFY(b.id != REALM_NO_EVENT);

  /* Raise phase 1 count from 2 to 3 (two workers + top_level_task); later phases use 2 */
  VERIFY_REALM(realm_barrier_alter_arrival_count(runtime, b, 1, &b_alt));
  VERIFY(b_alt.timestamp != 0ULL);

  /* Previous phase of generation 1 is generation 0 (already triggered) */
  VERIFY_REALM(realm_barrier_get_previous_phase(runtime, b_alt, &b_prev));
  VERIFY(b_prev.timestamp == 0ULL);
  VERIFY_REALM(realm_event_has_triggered(runtime, b_prev.id, &triggered, &poisoned));
  VERIFY(triggered == 1);
  VERIFY(poisoned == 0);

  wa.barrier = b_alt;
  wa.phases = 3;
  VERIFY_REALM(realm_processor_spawn(runtime, proc, WORKER_TASK, &wa, sizeof(wa), NULL,
                                     REALM_NO_EVENT, 0, &ev1));
  VERIFY_REALM(realm_processor_spawn(runtime, proc, WORKER_TASK, &wa, sizeof(wa), NULL,
                                     REALM_NO_EVENT, 0, &ev2));

  /* Satisfy the extra arrival added to phase 1 */
  VERIFY_REALM(realm_barrier_arrive(runtime, b_alt, 1, REALM_NO_EVENT, NULL, 0));

  evs[0] = ev1;
  evs[1] = ev2;
  VERIFY_REALM(realm_event_merge(runtime, evs, 2, &merged, 0));
  VERIFY_REALM(realm_event_wait(runtime, merged, REALM_WAIT_INFINITE, &poisoned));
  VERIFY(poisoned == 0);

  VERIFY_REALM(realm_barrier_destroy(runtime, b));
}

int main(int argc, char **argv)
{
  realm_runtime_t runtime = NULL;
  realm_event_t reg_ev = REALM_NO_EVENT;
  realm_processor_query_t proc_query = NULL;
  realm_processor_t proc = REALM_NO_PROC;
  realm_event_t e = REALM_NO_EVENT;

  VERIFY_REALM(realm_runtime_create(&runtime));
  VERIFY_REALM(realm_runtime_init(runtime, &argc, &argv));

  VERIFY_REALM(realm_processor_register_task_by_kind(
      runtime, LOC_PROC, REALM_REGISTER_TASK_DEFAULT, TOP_LEVEL_TASK, top_level_task,
      NULL, 0, &reg_ev));
  VERIFY_REALM(realm_event_wait(runtime, reg_ev, REALM_WAIT_INFINITE, NULL));

  VERIFY_REALM(realm_processor_register_task_by_kind(
      runtime, LOC_PROC, REALM_REGISTER_TASK_DEFAULT, WORKER_TASK, worker_task, NULL, 0,
      &reg_ev));
  VERIFY_REALM(realm_event_wait(runtime, reg_ev, REALM_WAIT_INFINITE, NULL));

  VERIFY_REALM(realm_processor_query_create(runtime, &proc_query));
  VERIFY_REALM(realm_processor_query_restrict_to_kind(proc_query, LOC_PROC));
  VERIFY_REALM(realm_processor_query_iter(proc_query, retrieve_first_proc, &proc, 1));
  VERIFY_REALM(realm_processor_query_destroy(proc_query));
  VERIFY(proc != REALM_NO_PROC);

  VERIFY_REALM(realm_runtime_collective_spawn(runtime, proc, TOP_LEVEL_TASK, NULL, 0,
                                              REALM_NO_EVENT, 0, &e));

  VERIFY_REALM(realm_runtime_signal_shutdown(runtime, e, 0));
  VERIFY_REALM(realm_runtime_wait_for_shutdown(runtime));
  VERIFY_REALM(realm_runtime_destroy(runtime));

  return 0;
}
