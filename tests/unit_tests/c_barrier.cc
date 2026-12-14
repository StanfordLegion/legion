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

#include "realm/realm_c.h"
#include "realm/barrier_impl.h"
#include "realm/core_module_config.h"
#include "realm/redop.h"
#include "test_mock.h"
#include "test_common.h"
#include <gtest/gtest.h>
#include <limits>
#include <memory>

using namespace Realm;

namespace Realm {
  extern bool enable_unit_tests;
  extern RuntimeImpl *runtime_singleton;
}; // namespace Realm

namespace {

  enum
  {
    TEST_REDOP_ADD = 1,
    TEST_REDOP_UNREGISTERED = 99,
  };

  class TestReductionOpIntAdd {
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

  const TestReductionOpIntAdd::RHS TestReductionOpIntAdd::identity = 0;

  class MockRuntimeImplWithBarrierFreeList : public MockRuntimeImplWithEventFreeList {
  public:
    MockRuntimeImplWithBarrierFreeList(void)
      : MockRuntimeImplWithEventFreeList()
    {}

    void init(int num_nodes = 1)
    {
      MockRuntimeImplWithEventFreeList::init(num_nodes);
      core_config = std::make_unique<CoreModuleConfig>();
      module_configs[CoreModuleConfig::MODULE_NAME] = core_config.get();
      Realm::runtime_singleton = this;
      BarrierImpl::barrier_adjustment_timestamp.store(
          (((Barrier::timestamp_t)(Network::my_node_id))
           << BarrierImpl::BARRIER_TIMESTAMP_NODEID_SHIFT) +
          1);
      local_barrier_free_list = new BarrierTableAllocator::FreeList(nodes[0].barriers, 0);
      redop = ReductionOpUntyped::create_reduction_op<TestReductionOpIntAdd>();
      reduce_op_table.put(TEST_REDOP_ADD, redop);
    }

    void finalize(void)
    {
      reduce_op_table.map.clear();
      free(redop);
      redop = nullptr;
      delete local_barrier_free_list;
      local_barrier_free_list = nullptr;
      Realm::runtime_singleton = nullptr;
      module_configs.erase(CoreModuleConfig::MODULE_NAME);
      core_config.reset();
      MockRuntimeImplWithEventFreeList::finalize();
    }

    std::unique_ptr<CoreModuleConfig> core_config;
    ReductionOpUntyped *redop{nullptr};
  };

} // namespace

class CBarrierTest : public ::testing::Test {
protected:
  void SetUp() override
  {
    Realm::enable_unit_tests = true;
    runtime_impl = std::make_unique<MockRuntimeImplWithBarrierFreeList>();
    runtime_impl->init();
  }

  void TearDown() override { runtime_impl->finalize(); }

  std::unique_ptr<MockRuntimeImplWithBarrierFreeList> runtime_impl{nullptr};
};

// --- realm_barrier_create ---

TEST_F(CBarrierTest, CreateNullRuntime)
{
  realm_barrier_t barrier = REALM_NO_BARRIER;
  realm_status_t status = realm_barrier_create(nullptr, 1, 0, nullptr, 0, &barrier);
  EXPECT_EQ(status, REALM_RUNTIME_ERROR_NOT_INITIALIZED);
}

TEST_F(CBarrierTest, CreateNullBarrier)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_status_t status = realm_barrier_create(runtime, 1, 0, nullptr, 0, nullptr);
  EXPECT_EQ(status, REALM_BARRIER_ERROR_INVALID_BARRIER);
}

TEST_F(CBarrierTest, CreateZeroExpectedArrivals)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  realm_status_t status = realm_barrier_create(runtime, 0, 0, nullptr, 0, &barrier);
  EXPECT_EQ(status, REALM_BARRIER_ERROR_INVALID_ARRIVAL_COUNT);
  EXPECT_EQ(barrier.id, REALM_NO_EVENT);
}

TEST_F(CBarrierTest, CreatePlainBarrierWithInitialValueFails)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  long long init_val = 42;
  EXPECT_EQ(realm_barrier_create(runtime, 1, 0, &init_val, sizeof(init_val), &barrier),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
  EXPECT_EQ(realm_barrier_create(runtime, 1, 0, &init_val, 0, &barrier),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
  EXPECT_EQ(realm_barrier_create(runtime, 1, 0, nullptr, sizeof(init_val), &barrier),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
}

TEST_F(CBarrierTest, CreateReductionBarrierInvalidRedop)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  long long init_val = 10;
  EXPECT_EQ(realm_barrier_create(runtime, 1, TEST_REDOP_UNREGISTERED, &init_val,
                                 sizeof(init_val), &barrier),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
}

TEST_F(CBarrierTest, CreateReductionBarrierInvalidInitialValue)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  int wrong_size_val = 10;
  EXPECT_EQ(realm_barrier_create(runtime, 1, TEST_REDOP_ADD, nullptr, sizeof(long long),
                                 &barrier),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
  EXPECT_EQ(realm_barrier_create(runtime, 1, TEST_REDOP_ADD, &wrong_size_val,
                                 sizeof(wrong_size_val), &barrier),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
}

TEST_F(CBarrierTest, CreatePlainBarrierSuccess)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  realm_status_t status = realm_barrier_create(runtime, 2, 0, nullptr, 0, &barrier);
  EXPECT_EQ(status, REALM_SUCCESS);
  EXPECT_NE(barrier.id, REALM_NO_EVENT);
  EXPECT_TRUE(ID(barrier.id).is_barrier());
  EXPECT_EQ(ID(barrier.id).barrier_generation(), 1U);
  EXPECT_EQ(barrier.timestamp, 0ULL);

  int has_triggered = -1;
  int poisoned = -1;
  EXPECT_EQ(realm_event_has_triggered(runtime, barrier.id, &has_triggered, &poisoned),
            REALM_SUCCESS);
  EXPECT_EQ(has_triggered, 0);
  EXPECT_EQ(poisoned, 0);
}

TEST_F(CBarrierTest, CreateReductionBarrierSuccess)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  long long init_val = 42;
  realm_status_t status = realm_barrier_create(runtime, 2, TEST_REDOP_ADD, &init_val,
                                               sizeof(init_val), &barrier);
  EXPECT_EQ(status, REALM_SUCCESS);
  EXPECT_TRUE(ID(barrier.id).is_barrier());
  EXPECT_EQ(ID(barrier.id).barrier_generation(), 1U);
  EXPECT_EQ(barrier.timestamp, 0ULL);
}

// --- realm_barrier_destroy ---

TEST_F(CBarrierTest, DestroyValidation)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 1, 0, nullptr, 0, &barrier));

  EXPECT_EQ(realm_barrier_destroy(nullptr, barrier), REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(realm_barrier_destroy(runtime, REALM_NO_BARRIER),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  realm_user_event_t user_event = REALM_NO_USER_EVENT;
  ASSERT_REALM(realm_user_event_create(runtime, &user_event));
  realm_barrier_t not_a_barrier{user_event, 0ULL};
  EXPECT_EQ(realm_barrier_destroy(runtime, not_a_barrier),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  realm_barrier_t bad_node{ID::make_barrier(5, 0, 1).id, 0ULL};
  EXPECT_EQ(realm_barrier_destroy(runtime, bad_node),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  EXPECT_EQ(realm_barrier_destroy(runtime, barrier), REALM_SUCCESS);
}

// --- realm_barrier_advance ---

TEST_F(CBarrierTest, AdvanceValidationAndSemantics)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t barrier = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &barrier));

  realm_barrier_t next = REALM_NO_BARRIER;
  EXPECT_EQ(realm_barrier_advance(nullptr, barrier, &next),
            REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(realm_barrier_advance(runtime, REALM_NO_BARRIER, &next),
            REALM_BARRIER_ERROR_INVALID_BARRIER);
  EXPECT_EQ(realm_barrier_advance(runtime, barrier, nullptr),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  // Advancing clears timestamp
  realm_barrier_t altered = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_alter_arrival_count(runtime, barrier, 1, &altered));
  EXPECT_NE(altered.timestamp, 0ULL);

  ASSERT_REALM(realm_barrier_advance(runtime, altered, &next));
  EXPECT_TRUE(ID(next.id).is_barrier());
  EXPECT_EQ(ID(next.id).barrier_creator_node(), ID(barrier.id).barrier_creator_node());
  EXPECT_EQ(ID(next.id).barrier_barrier_idx(), ID(barrier.id).barrier_barrier_idx());
  EXPECT_EQ(ID(next.id).barrier_generation(), 2U);
  EXPECT_EQ(next.timestamp, 0ULL);

  // In-place advance works cleanly
  ASSERT_REALM(realm_barrier_advance(runtime, next, &next));
  EXPECT_EQ(ID(next.id).barrier_generation(), 3U);
  EXPECT_EQ(next.timestamp, 0ULL);

  // Advancing past REALM_BARRIER_MAX_PHASES returns REALM_NO_BARRIER
  realm_barrier_t max_phase{ID::make_barrier(0, 0, REALM_BARRIER_MAX_PHASES).id, 123ULL};
  realm_barrier_t past_max = barrier;
  ASSERT_REALM(realm_barrier_advance(runtime, max_phase, &past_max));
  EXPECT_EQ(past_max.id, REALM_NO_EVENT);
  EXPECT_EQ(past_max.timestamp, 0ULL);

  // Trigger the altered generation so BarrierImpl releases its Generation tracker
  ASSERT_REALM(realm_barrier_arrive(runtime, altered, 3, REALM_NO_EVENT, nullptr, 0));
}

// --- realm_barrier_get_previous_phase ---

TEST_F(CBarrierTest, GetPreviousPhaseValidationAndSemantics)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t b1 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b1));

  realm_barrier_t prev = REALM_NO_BARRIER;
  EXPECT_EQ(realm_barrier_get_previous_phase(nullptr, b1, &prev),
            REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(realm_barrier_get_previous_phase(runtime, REALM_NO_BARRIER, &prev),
            REALM_BARRIER_ERROR_INVALID_BARRIER);
  EXPECT_EQ(realm_barrier_get_previous_phase(runtime, b1, nullptr),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  realm_barrier_t b2 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_advance(runtime, b1, &b2));
  realm_barrier_t b2_altered = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_alter_arrival_count(runtime, b2, 1, &b2_altered));
  EXPECT_NE(b2_altered.timestamp, 0ULL);

  // Previous phase from gen 2 returns gen 1 and clears timestamp
  ASSERT_REALM(realm_barrier_get_previous_phase(runtime, b2_altered, &prev));
  EXPECT_EQ(prev.id, b1.id);
  EXPECT_EQ(prev.timestamp, 0ULL);

  // Previous phase from gen 1 returns gen 0 (already triggered)
  realm_barrier_t b0 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_get_previous_phase(runtime, b1, &b0));
  EXPECT_EQ(ID(b0.id).barrier_generation(), 0U);
  EXPECT_EQ(b0.timestamp, 0ULL);

  int has_triggered = 0;
  int poisoned = 1;
  ASSERT_REALM(realm_event_has_triggered(runtime, b0.id, &has_triggered, &poisoned));
  EXPECT_EQ(has_triggered, 1);
  EXPECT_EQ(poisoned, 0);

  // Previous phase from gen 0 stays clamped at gen 0
  realm_barrier_t b0_again = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_get_previous_phase(runtime, b0, &b0_again));
  EXPECT_EQ(b0_again.id, b0.id);
  EXPECT_EQ(b0_again.timestamp, 0ULL);

  // Trigger gens 1 and 2 so BarrierImpl releases its Generation tracker
  ASSERT_REALM(realm_barrier_arrive(runtime, b1, 2, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_barrier_arrive(runtime, b2_altered, 3, REALM_NO_EVENT, nullptr, 0));
}

// --- realm_barrier_alter_arrival_count ---

TEST_F(CBarrierTest, AlterArrivalCountValidation)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t b = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b));

  realm_barrier_t out = REALM_NO_BARRIER;
  EXPECT_EQ(realm_barrier_alter_arrival_count(nullptr, b, 1, &out),
            REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(realm_barrier_alter_arrival_count(runtime, b, 1, nullptr),
            REALM_BARRIER_ERROR_INVALID_BARRIER);
  EXPECT_EQ(realm_barrier_alter_arrival_count(runtime, REALM_NO_BARRIER, 1, &out),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  realm_barrier_t bad_node{ID::make_barrier(5, 0, 1).id, 0ULL};
  EXPECT_EQ(realm_barrier_alter_arrival_count(runtime, bad_node, 1, &out),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  // Gen 0 cannot be altered by non-zero delta
  realm_barrier_t b0 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_get_previous_phase(runtime, b, &b0));
  EXPECT_EQ(realm_barrier_alter_arrival_count(runtime, b0, 1, &out),
            REALM_BARRIER_ERROR_INVALID_BARRIER);
  // Delta 0 is a no-op returning handle unchanged
  EXPECT_EQ(realm_barrier_alter_arrival_count(runtime, b0, 0, &out), REALM_SUCCESS);
  EXPECT_EQ(out.id, b0.id);
  EXPECT_EQ(out.timestamp, b0.timestamp);
}

TEST_F(CBarrierTest, AlterArrivalCountRaiseAndLower)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t b1 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b1));

  // Raise gen 1 expected arrivals from 2 to 4
  realm_barrier_t b1_raised = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_alter_arrival_count(runtime, b1, 2, &b1_raised));
  EXPECT_EQ(b1_raised.id, b1.id);
  EXPECT_NE(b1_raised.timestamp, 0ULL);

  // Delta 0 preserves existing timestamp
  realm_barrier_t b1_same = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_alter_arrival_count(runtime, b1_raised, 0, &b1_same));
  EXPECT_EQ(b1_same.id, b1_raised.id);
  EXPECT_EQ(b1_same.timestamp, b1_raised.timestamp);

  // 3 arrivals should NOT trigger gen 1 (count is 4)
  int triggered = 0;
  ASSERT_REALM(realm_barrier_arrive(runtime, b1_raised, 3, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b1.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 0);

  // 4th arrival triggers gen 1
  ASSERT_REALM(realm_barrier_arrive(runtime, b1_raised, 1, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b1.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 1);

  // Gen 2 still expects the base arrival count of 2
  realm_barrier_t b2 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_advance(runtime, b1_raised, &b2));
  EXPECT_EQ(b2.timestamp, 0ULL);
  ASSERT_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b2.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 0);
  ASSERT_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b2.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 1);

  // Lowering gen 1 from 4 to 2 triggers after 2 arrivals
  realm_barrier_t b_dec = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 4, 0, nullptr, 0, &b_dec));
  ASSERT_REALM(realm_barrier_arrive(runtime, b_dec, 2, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b_dec.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 0);

  realm_barrier_t b_dec_lowered = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_alter_arrival_count(runtime, b_dec, -2, &b_dec_lowered));
  EXPECT_EQ(b_dec_lowered.id, b_dec.id);
  ASSERT_REALM(realm_event_has_triggered(runtime, b_dec.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 1);

  // Chained raise (+2) and lower (-1) on the same generation (net count 3)
  realm_barrier_t b_chain = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &b_chain));
  realm_barrier_t b_chain_raised = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_alter_arrival_count(runtime, b_chain, 2, &b_chain_raised));
  EXPECT_NE(b_chain_raised.timestamp, 0ULL);
  realm_barrier_t b_chain_final = REALM_NO_BARRIER;
  ASSERT_REALM(
      realm_barrier_alter_arrival_count(runtime, b_chain_raised, -1, &b_chain_final));
  EXPECT_EQ(b_chain_final.id, b_chain.id);
  EXPECT_EQ(b_chain_final.timestamp, b_chain_raised.timestamp);

  ASSERT_REALM(
      realm_barrier_arrive(runtime, b_chain_final, 2, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b_chain.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 0);
  ASSERT_REALM(
      realm_barrier_arrive(runtime, b_chain_final, 1, REALM_NO_EVENT, nullptr, 0));
  ASSERT_REALM(realm_event_has_triggered(runtime, b_chain.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 1);
}

// --- realm_barrier_arrive ---

TEST_F(CBarrierTest, ArriveValidation)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t plain = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, 0, nullptr, 0, &plain));

  long long init_val = 0;
  realm_barrier_t red = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 2, TEST_REDOP_ADD, &init_val,
                                    sizeof(init_val), &red));

  EXPECT_EQ(realm_barrier_arrive(nullptr, plain, 1, REALM_NO_EVENT, nullptr, 0),
            REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(
      realm_barrier_arrive(runtime, REALM_NO_BARRIER, 1, REALM_NO_EVENT, nullptr, 0),
      REALM_BARRIER_ERROR_INVALID_BARRIER);

  realm_barrier_t bad_node{ID::make_barrier(5, 0, 1).id, 0ULL};
  EXPECT_EQ(realm_barrier_arrive(runtime, bad_node, 1, REALM_NO_EVENT, nullptr, 0),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  // Invalid wait_on (not an event or barrier)
  realm_event_t bad_wait = ID::make_memory(0, 0).id;
  EXPECT_EQ(realm_barrier_arrive(runtime, plain, 1, bad_wait, nullptr, 0),
            REALM_EVENT_ERROR_INVALID_EVENT);

  // Null reduce_value with non-zero size
  EXPECT_EQ(
      realm_barrier_arrive(runtime, red, 1, REALM_NO_EVENT, nullptr, sizeof(long long)),
      REALM_BARRIER_ERROR_INVALID_REDUCTION);

  // Gen 0 cannot be arrived on
  realm_barrier_t b0 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_get_previous_phase(runtime, plain, &b0));
  EXPECT_EQ(realm_barrier_arrive(runtime, b0, 1, REALM_NO_EVENT, nullptr, 0),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  // Reduction value on plain barrier rejected on owner
  long long v = 7;
  EXPECT_EQ(realm_barrier_arrive(runtime, plain, 1, REALM_NO_EVENT, &v, sizeof(v)),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);

  // Wrong reduction value size on reduction barrier rejected on owner
  int wrong = 7;
  EXPECT_EQ(realm_barrier_arrive(runtime, red, 1, REALM_NO_EVENT, &wrong, sizeof(wrong)),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);

  // Count > INT_MAX with reduction value rejected
  unsigned big_count = static_cast<unsigned>(std::numeric_limits<int>::max()) + 1U;
  EXPECT_EQ(realm_barrier_arrive(runtime, red, big_count, REALM_NO_EVENT, &v, sizeof(v)),
            REALM_BARRIER_ERROR_INVALID_ARRIVAL_COUNT);

  // Count == 0 is a no-op returning REALM_SUCCESS
  EXPECT_EQ(realm_barrier_arrive(runtime, plain, 0, REALM_NO_EVENT, nullptr, 0),
            REALM_SUCCESS);
  int triggered = 1;
  ASSERT_REALM(realm_event_has_triggered(runtime, plain.id, &triggered, nullptr));
  EXPECT_EQ(triggered, 0);
}

// --- realm_barrier_get_result ---

TEST_F(CBarrierTest, GetResultValidationAndReductionLifecycle)
{
  realm_runtime_t runtime = *runtime_impl;
  long long init_val = 100;
  realm_barrier_t b1 = REALM_NO_BARRIER;
  ASSERT_REALM(
      realm_barrier_create(runtime, 2, TEST_REDOP_ADD, &init_val, sizeof(init_val), &b1));

  long long result = 0;
  int ready = -1;

  EXPECT_EQ(realm_barrier_get_result(nullptr, b1, &result, sizeof(result), &ready),
            REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(realm_barrier_get_result(runtime, REALM_NO_BARRIER, &result, sizeof(result),
                                     &ready),
            REALM_BARRIER_ERROR_INVALID_BARRIER);
  EXPECT_EQ(realm_barrier_get_result(runtime, b1, nullptr, sizeof(result), &ready),
            REALM_ERROR_INVALID_PARAMETER);
  EXPECT_EQ(realm_barrier_get_result(runtime, b1, &result, 0, &ready),
            REALM_ERROR_INVALID_PARAMETER);
  EXPECT_EQ(realm_barrier_get_result(runtime, b1, &result, sizeof(result), nullptr),
            REALM_ERROR_INVALID_PARAMETER);

  realm_barrier_t b0 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_get_previous_phase(runtime, b1, &b0));
  EXPECT_EQ(realm_barrier_get_result(runtime, b0, &result, sizeof(result), &ready),
            REALM_BARRIER_ERROR_INVALID_BARRIER);

  // Not yet triggered -> ready == 0
  ASSERT_REALM(realm_barrier_get_result(runtime, b1, &result, sizeof(result), &ready));
  EXPECT_EQ(ready, 0);

  long long v1 = 15, v2 = 27;
  ASSERT_REALM(realm_barrier_arrive(runtime, b1, 1, REALM_NO_EVENT, &v1, sizeof(v1)));
  ASSERT_REALM(realm_barrier_get_result(runtime, b1, &result, sizeof(result), &ready));
  EXPECT_EQ(ready, 0);

  ASSERT_REALM(realm_barrier_arrive(runtime, b1, 1, REALM_NO_EVENT, &v2, sizeof(v2)));

  // Wrong buffer size after trigger -> REALM_BARRIER_ERROR_INVALID_REDUCTION
  int small_buf = 0;
  EXPECT_EQ(realm_barrier_get_result(runtime, b1, &small_buf, sizeof(small_buf), &ready),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);

  // Right buffer size -> ready == 1, result == 100 + 15 + 27 = 142
  ASSERT_REALM(realm_barrier_get_result(runtime, b1, &result, sizeof(result), &ready));
  EXPECT_EQ(ready, 1);
  EXPECT_EQ(result, 142LL);

  // Advance to gen 2 and verify fresh initial_value
  realm_barrier_t b2 = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_advance(runtime, b1, &b2));
  ASSERT_REALM(realm_barrier_get_result(runtime, b2, &result, sizeof(result), &ready));
  EXPECT_EQ(ready, 0);

  long long v3 = 5, v4 = 8;
  ASSERT_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, &v3, sizeof(v3)));
  ASSERT_REALM(realm_barrier_arrive(runtime, b2, 1, REALM_NO_EVENT, &v4, sizeof(v4)));
  ASSERT_REALM(realm_barrier_get_result(runtime, b2, &result, sizeof(result), &ready));
  EXPECT_EQ(ready, 1);
  EXPECT_EQ(result, 113LL);

  // Plain barrier get_result returns REALM_BARRIER_ERROR_INVALID_REDUCTION once triggered
  realm_barrier_t plain = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 1, 0, nullptr, 0, &plain));
  ASSERT_REALM(realm_barrier_arrive(runtime, plain, 1, REALM_NO_EVENT, nullptr, 0));
  EXPECT_EQ(realm_barrier_get_result(runtime, plain, &result, sizeof(result), &ready),
            REALM_BARRIER_ERROR_INVALID_REDUCTION);
}

// --- Event API interoperability ---

TEST_F(CBarrierTest, EventSubscribeAndUserEventTriggerInterop)
{
  realm_runtime_t runtime = *runtime_impl;
  realm_barrier_t b = REALM_NO_BARRIER;
  ASSERT_REALM(realm_barrier_create(runtime, 1, 0, nullptr, 0, &b));

  EXPECT_EQ(realm_event_subscribe(nullptr, b.id), REALM_RUNTIME_ERROR_NOT_INITIALIZED);
  EXPECT_EQ(realm_event_subscribe(runtime, REALM_NO_EVENT), REALM_SUCCESS);
  EXPECT_EQ(realm_event_subscribe(runtime, b.id), REALM_SUCCESS);

  realm_event_t bad_event = ID::make_memory(0, 0).id;
  EXPECT_EQ(realm_event_subscribe(runtime, bad_event), REALM_EVENT_ERROR_INVALID_EVENT);

  realm_event_t bad_node_barrier = ID::make_barrier(5, 0, 1).id;
  EXPECT_EQ(realm_event_subscribe(runtime, bad_node_barrier),
            REALM_EVENT_ERROR_INVALID_EVENT);
  int triggered = 0;
  EXPECT_EQ(realm_event_has_triggered(runtime, bad_node_barrier, &triggered, nullptr),
            REALM_EVENT_ERROR_INVALID_EVENT);

  // UserEvent trigger must reject a barrier ID as its target event
  EXPECT_EQ(realm_user_event_trigger(runtime, b.id, REALM_NO_EVENT, 0),
            REALM_EVENT_ERROR_INVALID_EVENT);
}
