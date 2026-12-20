//===- OperandStream.h - DTCM to matrix engine operand FIFO -----*- C++ -*-===//
///
/// \file
/// A FIFO that feeds the matrix engine's B operand straight from the DTCM,
/// without vector loads. Not in M3: a design-space assumption
/// (docs/deviations.md, A9). It does nothing until a program writes its
/// registers, which follow the DMA's (getDmaRegsRegion()):
///
/// | Offset | Register | Access |
/// | --- | --- | --- |
/// | 0x20 | STREAM_LEN | store: DTCM bytes per GO |
/// | 0x24 | STREAM_UNIT | store: DTCM bytes per FIFO unit (64 int8, 32 int4) |
/// | 0x28 | STREAM_GO | store: the DTCM address to stream from |
///
/// A unit is the B operand of one MAC: 64 int8 values. int4 units are
/// expanded on the way in at no cost. The FIFO holds `fifo_depth` units: that
/// many are read ahead, and each pop starts the next unit's read. Reads take
/// DTCM port cycles the core leaves free, like the DMA's.
///
//===----------------------------------------------------------------------===//

#ifndef REEF_PERF_MEMORY_OPERANDSTREAM_H
#define REEF_PERF_MEMORY_OPERANDSTREAM_H

#include "common/Interfaces.h"
#include "common/Types.h"
#include "memory/Tcm.h"

#include <cstddef>
#include <cstdint>
#include <deque>

namespace reef_perf {

/// Offsets of the stream's registers in getDmaRegsRegion().
enum StreamRegister : uint32_t {
  StreamLen = 0x20,
  StreamUnit = 0x24,
  StreamGo = 0x28,
};

/// Totals for the end-of-run summary.
struct OperandStreamStats {
  uint64_t Pushed = 0;      ///< Units asked for by GO stores.
  uint64_t Popped = 0;      ///< Units MACs took.
  uint64_t Bytes = 0;       ///< DTCM bytes asked for.
  uint64_t Underflows = 0;  ///< Pops with no unit asked for (firmware bug).
  uint64_t StallCycles = 0; ///< Cycles MACs waited for their unit.
};

/// The operand FIFO and its DTCM reader.
class OperandStream : public OperandStreamInterface {
public:
  /// Creates a stream from \p Source holding \p Depth units, which reads
  /// \p BeatBytes at a time from \p SetupCycles after a GO store.
  /// \throws std::invalid_argument for no depth or a beat outside 1-255.
  OperandStream(Tcm &Source, uint32_t Depth, uint32_t BeatBytes,
                uint32_t SetupCycles);

  /// Applies a store of \p Value to register \p Offset at \p Arrive.
  void writeRegister(uint32_t Offset, uint64_t Value, Cycle Arrive);

  Cycle pop(Cycle At) override;

  /// \returns the totals so far.
  const OperandStreamStats &getStats() const { return Stats; }

private:
  struct Unit {
    Address Addr;
    uint32_t Bytes;
    Cycle Earliest; // Setup after its GO store is done.
    Cycle Ready;    // In the FIFO; set when the read is booked.
  };
  /// Books reads, from \p At on, until the FIFO is full.
  void fill(Cycle At);

  Tcm &Source;
  uint32_t Depth;
  uint32_t BeatBytes;
  uint32_t SetupCycles;
  uint32_t Len = 0;
  uint32_t UnitBytes = 64;
  std::deque<Unit> Units; // Not popped yet, in order.
  size_t Booked = 0;      // How many of them have a booked read.
  OperandStreamStats Stats;
};

} // namespace reef_perf

#endif // REEF_PERF_MEMORY_OPERANDSTREAM_H
