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

// Enable the header-only half operators even when runtime registration of half
// reductions is disabled. This keeps their regression tests in ordinary builds.
#ifndef LEGION_REDOP_HALF
#define LEGION_REDOP_HALF
#endif
#include "legion/api/redop.h"
#include <cassert>

using namespace Legion;

template <bool APPLY_EXCLUSIVE, bool FOLD_EXCLUSIVE>
static void test_half_min(float a, float b, float expected) {
  // The pre-C++20 half CAS path accesses a complete aligned 32-bit word.
  alignas(4) __half folded[2] = {__half(a), __half(0.f)};
  alignas(4) __half sequential[2] = {__half(10.f), __half(0.f)};
  alignas(4) __half grouped[2] = {__half(10.f), __half(0.f)};
  MinReduction<__half>::fold<FOLD_EXCLUSIVE>(folded[0], __half(b));
  assert(float(folded[0]) == expected);
  MinReduction<__half>::apply<APPLY_EXCLUSIVE>(sequential[0], __half(a));
  MinReduction<__half>::apply<APPLY_EXCLUSIVE>(sequential[0], __half(b));
  MinReduction<__half>::apply<APPLY_EXCLUSIVE>(grouped[0], folded[0]);
  assert(float(sequential[0]) == expected);
  assert(float(grouped[0]) == expected);
  assert(float(folded[1]) == 0.f);
  assert(float(sequential[1]) == 0.f);
  assert(float(grouped[1]) == 0.f);
}

template <bool APPLY_EXCLUSIVE, bool FOLD_EXCLUSIVE>
static void test_half_min_cases() {
  test_half_min<APPLY_EXCLUSIVE, FOLD_EXCLUSIVE>(-2.f, -1.f, -2.f);
  test_half_min<APPLY_EXCLUSIVE, FOLD_EXCLUSIVE>(-1.f, -2.f, -2.f);
  test_half_min<APPLY_EXCLUSIVE, FOLD_EXCLUSIVE>(1.f, -2.f, -2.f);
  test_half_min<APPLY_EXCLUSIVE, FOLD_EXCLUSIVE>(-2.f, 1.f, -2.f);
}

int main() {
  test_half_min_cases<true, true>();
  test_half_min_cases<true, false>();
  test_half_min_cases<false, true>();
  test_half_min_cases<false, false>();
  return 0;
}
