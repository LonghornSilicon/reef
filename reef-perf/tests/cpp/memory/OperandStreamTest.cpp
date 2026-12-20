//===- OperandStreamTest.cpp - Weight stream tests ------------------------===//

#include "memory/Dma.h"
#include "memory/MemTiming.h"
#include "memory/OperandStream.h"
#include "memory/Tcm.h"

#include <gtest/gtest.h>

#include <cstdint>

using namespace reef_perf;

namespace {

/// A flash at 1 B/cycle with a 26-cycle latency, a DTCM, and a DMA that
/// streams into the weight FIFO.
struct OperandStreamFixture : public ::testing::Test {
  ExtMemModel Flash{"ext_mem_link", 26, 26, 1.0, 0};
  Tcm DTCM{"dtcm", 1, 16, 1};
  OperandStream Stream;
  Dma DMA{20, 16, [this](Address) { return &Flash; },
          [this](Address Addr) -> Tcm * {
            return Addr >= 0x10000 && Addr < 0x18000 ? &DTCM : nullptr;
          }};

  OperandStreamFixture() { DMA.setStream(&Stream); }

  void program(Address Dst, uint32_t Len) {
    DMA.writeRegister(DmaSrc, 0x20000000, 0);
    DMA.writeRegister(DmaDst, Dst, 0);
    DMA.writeRegister(DmaLen, Len, 0);
    DMA.writeRegister(DmaGo, 1, 0);
  }
};

TEST(OperandStreamWindows, OnlyTheWeightWindowsStream) {
  EXPECT_EQ(OperandStream::getWindow(0x50000000), 0);
  EXPECT_EQ(OperandStream::getWindow(0x52000040), 2);
  EXPECT_EQ(OperandStream::getWindow(0x51000000), -1); // The KV window.
  EXPECT_EQ(OperandStream::getWindow(0x10000), -1);
}

TEST_F(OperandStreamFixture, Int8UnitsArriveWithTheirLastByte) {
  // Begin 20, first byte at 46, then 1 B per cycle: unit 0's last byte is in
  // with the beat that holds byte 63.
  program(0x50000000, 128);
  EXPECT_EQ(Stream.getStats().Pushed, 2U);
  const Cycle First = Stream.pop(0);
  const Cycle Second = Stream.pop(0);
  EXPECT_GT(First, 46U);
  EXPECT_EQ(Second - First, 64U);
  EXPECT_EQ(Stream.getStats().Underflows, 0U);
}

TEST_F(OperandStreamFixture, Int4UnitsTakeHalfTheBytes) {
  program(0x52000000, 128);
  EXPECT_EQ(Stream.getStats().Pushed, 4U);
  const Cycle First = Stream.pop(0);
  EXPECT_EQ(Stream.pop(0) - First, 32U);
}

TEST_F(OperandStreamFixture, AStreamedTransferBooksNoTcm) {
  program(0x50000000, 64);
  EXPECT_EQ(DTCM.getStats(RequesterKind::AxiSlave).Bytes, 0U);
}

TEST_F(OperandStreamFixture, APopWithNoUnitIsCounted) {
  EXPECT_EQ(Stream.pop(7), 7U);
  EXPECT_EQ(Stream.getStats().Underflows, 1U);
}

} // namespace
