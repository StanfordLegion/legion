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

// Run with -ll:gpu_ids naming the same device twice (see tests/CMakeLists.txt).  Two
//  GPU processors may not share a device, so the runtime must abort during init with
//  a fatal error; tests/expect_fatal.cmake checks that it does.

#include "realm.h"

#include <cstdio>

using namespace Realm;

int main(int argc, char **argv)
{
  Runtime rt;
  rt.init(&argc, &argv);

  // getting here means the runtime accepted the duplicate device id
  size_t gpus = Machine::ProcessorQuery(Machine::get_machine())
                    .only_kind(Processor::TOC_PROC)
                    .count();
  fprintf(stderr,
          "gpu_ids_alias: FAILED - the runtime started with %zu GPU processor(s) "
          "instead of aborting\n",
          gpus);
  rt.shutdown(Event::NO_EVENT, 1);
  rt.wait_for_shutdown();
  return 1;
}
