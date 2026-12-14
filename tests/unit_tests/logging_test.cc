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

#include "realm/logging.h"

#include <gtest/gtest.h>

#include <iomanip>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace Realm {

  namespace {

    class CapturingLoggerOutput : public LoggerOutputStream {
    public:
      virtual void log_msg(Logger::LoggingLevel level, const char *name,
                           const char *msgdata, size_t msglen)
      {
        messages.push_back(std::string(msgdata, msglen));
      }

      virtual void flush(void) {}

      std::vector<std::string> messages;
    };

    // records each message and each flush, in the order they happen
    class RecordingLoggerOutput : public LoggerOutputStream {
    public:
      virtual void log_msg(Logger::LoggingLevel level, const char *name,
                           const char *msgdata, size_t msglen)
      {
        events.push_back(std::string(msgdata, msglen));
      }

      virtual void flush(void) { events.push_back("<flush>"); }

      std::vector<std::string> events;
    };

    class TestLogger : public Logger {
    public:
      TestLogger(const std::string &name, LoggerOutputStream *output)
        : Logger(name)
      {
        configured = true;
        log_level = LEVEL_SPEW;
        add_stream(output, LEVEL_SPEW, false /*delete_when_done*/,
                   false /*flush_each_write*/);
      }

      // bypasses the compile-time level checks in Logger::print() and friends
      void log(LoggingLevel level, const std::string &msg)
      {
        log_msg(level, msg.data(), msg.size());
      }
    };

    // a logger that is left unconfigured, as every logger is before the
    //  command line has been read
    class UnconfiguredLogger : public Logger {
    public:
      UnconfiguredLogger(const std::string &name)
        : Logger(name)
      {}

      bool is_configured(void) const { return configured; }

      void log(LoggingLevel level, const std::string &msg)
      {
        log_msg(level, msg.data(), msg.size());
      }

      void finish_configuring(LoggerOutputStream *output)
      {
        add_stream(output, LEVEL_SPEW, false /*delete_when_done*/,
                   false /*flush_each_write*/);
        configure_done();
      }
    };

    class TestLoggerMessage : public LoggerMessage {
    public:
      TestLoggerMessage(Logger &logger, bool active)
        : LoggerMessage(&logger, active, Logger::LEVEL_INFO)
      {}

      TestLoggerMessage(TestLoggerMessage &&to_move)
        : LoggerMessage(std::move(to_move))
      {}
    };

    static_assert(!std::is_copy_constructible<LoggerMessage>::value,
                  "LoggerMessage must not be copy constructible");
    static_assert(!std::is_copy_assignable<LoggerMessage>::value,
                  "LoggerMessage must not be copy assignable");
    static_assert(std::is_move_constructible<LoggerMessage>::value,
                  "LoggerMessage must be move constructible");
    static_assert(!std::is_move_assignable<LoggerMessage>::value,
                  "LoggerMessage must not be move assignable");

    TEST(LoggerMessageTest, MoveTransfersBufferedMessage)
    {
      CapturingLoggerOutput output;
      TestLogger logger("move_buffered_message", &output);
      const std::string message(256, 'x');

      {
        TestLoggerMessage source(logger, true);
        source << message;

        TestLoggerMessage destination(std::move(source));

        EXPECT_FALSE(source.is_active());
        EXPECT_TRUE(destination.is_active());
      }

      ASSERT_EQ(output.messages.size(), 1U);
      EXPECT_EQ(output.messages.front(), message);
    }

    TEST(LoggerMessageTest, MovePreservesStreamFormatting)
    {
      CapturingLoggerOutput output;
      TestLogger logger("move_stream_formatting", &output);

      {
        TestLoggerMessage source(logger, true);
        source << "value=" << std::hex << std::showbase;

        TestLoggerMessage destination(std::move(source));
        destination << 42;
      }

      ASSERT_EQ(output.messages.size(), 1U);
      EXPECT_EQ(output.messages.front(), "value=0x2a");
    }

    TEST(LoggerMessageTest, MovePreservesInactiveState)
    {
      CapturingLoggerOutput output;
      TestLogger logger("move_inactive_message", &output);

      {
        TestLoggerMessage source(logger, true);
        source << "deactivated";
        source.deactivate();

        TestLoggerMessage destination(std::move(source));

        EXPECT_FALSE(source.is_active());
        EXPECT_FALSE(destination.is_active());
      }

      EXPECT_TRUE(output.messages.empty());
    }

    // abort() does not flush stdio buffers, so a fatal message left in a
    //  buffered stream is lost if the process aborts right after logging it -
    //  errors may be recoverable and repeated, so they are not flushed
    TEST(LoggerFlushTest, FatalFlushesAfterWriting)
    {
      RecordingLoggerOutput output;
      TestLogger logger("flush_on_fatal", &output);

      logger.log(Logger::LEVEL_INFO, "info");
      logger.log(Logger::LEVEL_PRINT, "print");
      logger.log(Logger::LEVEL_WARNING, "warning");
      logger.log(Logger::LEVEL_ERROR, "error");
      logger.log(Logger::LEVEL_FATAL, "fatal");

      const std::vector<std::string> expected = {"info",  "print", "warning",
                                                 "error", "fatal", "<flush>"};
      EXPECT_EQ(output.events, expected);
    }

    // before the command line is read, a logger's messages wait in memory, where
    //  an abort would lose them, so errors must be written out at once
    TEST(LoggerUnconfiguredTest, ErrorsGoToStderrAtOnce)
    {
      UnconfiguredLogger logger("unconfigured_errors");
      if(logger.is_configured())
        GTEST_SKIP() << "the logger command line was already read in this process";

      testing::internal::CaptureStderr();
      logger.log(Logger::LEVEL_WARNING, "delayed warning");
      logger.log(Logger::LEVEL_ERROR, "early error");
      logger.log(Logger::LEVEL_FATAL, "early fatal");
      const std::string err = testing::internal::GetCapturedStderr();

      EXPECT_NE(err.find("{unconfigured_errors}: early error\n"), std::string::npos)
          << err;
      EXPECT_NE(err.find("{unconfigured_errors}: early fatal\n"), std::string::npos)
          << err;
      EXPECT_EQ(err.find("delayed warning"), std::string::npos) << err;

      // the warning is still delayed until the logger is configured, and the
      //  errors, already written, are not written a second time
      RecordingLoggerOutput output;
      logger.finish_configuring(&output);
      const std::vector<std::string> expected = {"delayed warning"};
      EXPECT_EQ(output.events, expected);
    }

  }; // anonymous namespace

}; // namespace Realm
