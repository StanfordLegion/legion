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

#include "realm/timers.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <string>

using namespace Realm;

namespace {

  // the most a converted interval of d units may be off when the slopes are
  //  truncated to 32.32 fixed point - round((d - 1) / 2^32), which is 0 for
  //  d <= 2^31
  uint64_t max_error(uint64_t d) { return (((d - 1) >> 31) + 1) >> 1; }

  uint64_t distance(uint64_t x, uint64_t y) { return (x > y) ? (x - y) : (y - x); }

  // learns a conversion from two samples, (ta1, tb1) and (ta1 + a_delta,
  //  tb1 + b_delta), and checks that it maps each sample and each interval
  //  onto the other within max_error
  void check_calibration(uint64_t ta1, uint64_t tb1, uint64_t a_delta, uint64_t b_delta)
  {
    SCOPED_TRACE("ta1=" + std::to_string(ta1) + " tb1=" + std::to_string(tb1) +
                 " a_delta=" + std::to_string(a_delta) +
                 " b_delta=" + std::to_string(b_delta));
    uint64_t ta2 = ta1 + a_delta;
    uint64_t tb2 = tb1 + b_delta;
    uint64_t a_tol = max_error(b_delta); // b_delta converted to a
    uint64_t b_tol = max_error(a_delta); // a_delta converted to b

    Clock::TimescaleConverter c;
    ASSERT_TRUE(c.set(ta1, tb1, ta2, tb2));

    EXPECT_EQ(c.convert_forward_absolute(ta1), tb1);
    EXPECT_EQ(c.convert_reverse_absolute(tb1), ta1);
    EXPECT_LE(distance(c.convert_forward_absolute(ta2), tb2), b_tol);
    EXPECT_LE(distance(c.convert_reverse_absolute(tb2), ta2), a_tol);
    EXPECT_LE(distance(uint64_t(c.convert_forward_delta(int64_t(a_delta))), b_delta),
              b_tol);
    EXPECT_LE(distance(uint64_t(-c.convert_forward_delta(-int64_t(a_delta))), b_delta),
              b_tol);
    EXPECT_LE(distance(uint64_t(c.convert_reverse_delta(int64_t(b_delta))), a_delta),
              a_tol);
    EXPECT_LE(distance(uint64_t(-c.convert_reverse_delta(-int64_t(b_delta))), a_delta),
              a_tol);
  }

  const uint64_t SEC = 1000000000; // nanoseconds

} // namespace

// a tsc calibration window of the usual length (10-20ms)
TEST(TimescaleConverterTest, ShortTscCalibration)
{
  check_calibration(10650848713780040ULL, 1796009403986455550ULL, 36862460, 10000040);
  check_calibration(10650848713780040ULL, 1796009403986455550ULL, 47890001, 19999987);
}

// a calibration window stretched past 2^31 tsc ticks, e.g. because the
//  calibrating thread was descheduled inside it
TEST(TimescaleConverterTest, LongTscCalibration)
{
  // a 1.01s window of a 2.394486GHz tsc: converting a_delta to nanoseconds
  //  comes out one short
  check_calibration(10650848713780040ULL, 1796009403986455550ULL, 2426918287ULL,
                    1013544450ULL);
  // windows longer than 2^32 nanoseconds
  check_calibration(10650848713780040ULL, 1796009403986455550ULL, 12008197215ULL,
                    5015000123ULL);
  check_calibration(10650848713780040ULL, 1796009403986455550ULL, 110587380000ULL,
                    30000000000ULL);
}

// -ll:tscfreq F: one second of a tsc at F MHz
TEST(TimescaleConverterTest, FixedTscFrequency)
{
  for(uint64_t mhz = 100; mhz <= 5000; mhz++)
    check_calibration(10650848713780040ULL, 1796009403986455550ULL, mhz * 1000000, SEC);
}

TEST(TimescaleConverterTest, RandomIntervalsUpTo2To31AreExact)
{
  std::mt19937_64 rng(1);
  for(int i = 0; i < 100000; i++) {
    uint64_t a_delta = 1 + (rng() & ((uint64_t(1) << 31) - 1));
    uint64_t b_delta = 1 + (rng() & ((uint64_t(1) << 31) - 1));
    if(((a_delta >> 16) >= b_delta) || ((b_delta >> 16) >= a_delta))
      continue; // ratio too large for set()
    check_calibration(rng() >> 2, rng() >> 2, a_delta, b_delta);
  }
}

TEST(TimescaleConverterTest, RandomIntervalsUpTo2To40)
{
  std::mt19937_64 rng(2);
  for(int i = 0; i < 100000; i++) {
    uint64_t a_delta = 1 + (rng() & ((uint64_t(1) << 40) - 1));
    uint64_t b_delta = 1 + (rng() & ((uint64_t(1) << 40) - 1));
    if(((a_delta >> 16) >= b_delta) || ((b_delta >> 16) >= a_delta))
      continue; // ratio too large for set()
    check_calibration(rng() >> 2, rng() >> 2, a_delta, b_delta);
  }
}
