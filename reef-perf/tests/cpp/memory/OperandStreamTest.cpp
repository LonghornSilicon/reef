//===- OperandStreamTest.cpp - Operand FIFO tests -------------------------===//

#include "memory/OperandStream.h"
#include "memory/Tcm.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace reef_perf;

namespace {

/// A DTCM with a 1-cycle SRAM and a stream with room for two units.
struct OperandStreamFixture : public ::testing::Test {
  Tcm DTCM{"dtcm", 1, 16, 1};
  OperandStream Stream{DTCM, 2, 16, 4};

  void go(uint32_t Len, uint32_t Unit, Cycle At) {
    Stream.writeRegister(StreamLen, Len, At);
    Stream.writeRegister(StreamUnit, Unit, At);
    Stream.writeRegister(StreamGo, 0x10000, At);
  }
};

TEST_F(OperandStreamFixture, AFullFifoWaitsForAPop) {
  go(256, 64, 0); // Four units of 4 beats; setup 4.
  EXPECT_EQ(Stream.pop(0), 8U);
  EXPECT_EQ(Stream.pop(100), 100U);
  // The third unit's read started at the first pop, the fourth's at 100.
  EXPECT_EQ(Stream.pop(100), 100U);
  EXPECT_EQ(Stream.pop(100), 104U);
  EXPECT_EQ(Stream.getStats().StallCycles, 12U);
  EXPECT_EQ(Stream.getStats().Underflows, 0U);
}

TEST_F(OperandStreamFixture, Int4UnitsReadHalfTheBytes) {
  go(64, 32, 0);
  EXPECT_EQ(Stream.getStats().Pushed, 2U);
  EXPECT_EQ(Stream.pop(0), 6U);
  EXPECT_EQ(Stream.pop(0), 8U);
}

TEST_F(OperandStreamFixture, ACoreAccessPushesAReadOut) {
  go(64, 64, 0); // Beats at 4-7.
  const std::vector<MemAccess> Load{{0x10100, 16, false}};
  MemRequest Request;
  Request.Requester = RequesterKind::LSU;
  Request.Accesses = Load;
  Request.Earliest = 5;
  EXPECT_EQ(DTCM.access(Request).Start, 5U); // The core does not wait.
  EXPECT_EQ(Stream.pop(0), 9U);
}

TEST_F(OperandStreamFixture, APopWithNoUnitIsCounted) {
  EXPECT_EQ(Stream.pop(7), 7U);
  EXPECT_EQ(Stream.getStats().Underflows, 1U);
}

} // namespace
