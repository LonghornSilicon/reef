//===- OperandStream.h - Weight stream into the matrix engine ---*- C++ -*-===//
///
/// \file
/// A FIFO in the matrix engine that the DMA fills straight from external
/// memory, so weights never pass through the DTCM or the vector registers
/// (the weight stream of the link study, studies/link-study-100-50,
/// sim10.patch). Not in M3: a design-space assumption (docs/deviations.md,
/// A9).
///
/// A DMA transfer whose destination is in a stream window pushes its bytes
/// into the FIFO, one unit per MAC's B operand (64 int8 values), each when
/// its bytes have come in over the link:
///
/// | Window | Address | Unit in |
/// | --- | --- | --- |
/// | 0 | 0x50000000 | 64 int8 bytes |
/// | 2 | 0x52000000 | 32 int4 bytes, expanded to 64 int8 at no cost |
///
/// (Window 1, the link study's KV stream, is not modeled.) A MAC with
/// B = v25 pops one unit (Matrix, `mtx_stream_b`). The FIFO has no size
/// limit; the firmware keeps a few chunks in flight, and the end-of-run
/// statistics report the most units it held.
///
//===----------------------------------------------------------------------===//

#ifndef REEF_PERF_MEMORY_OPERANDSTREAM_H
#define REEF_PERF_MEMORY_OPERANDSTREAM_H

#include "common/Interfaces.h"
#include "common/Types.h"

#include <cstddef>
#include <cstdint>
#include <deque>

namespace reef_perf {

/// The stream windows: DMA destinations that go into the FIFO.
constexpr Address StreamBase = 0x50000000;
constexpr Address StreamWindowBytes = 0x01000000;
constexpr unsigned StreamInt8Window = 0;
constexpr unsigned StreamInt4Window = 2;

/// Totals for the end-of-run summary.
struct OperandStreamStats {
  uint64_t Pushed = 0;      ///< Units the DMA delivered.
  uint64_t Popped = 0;      ///< Units MACs took.
  uint64_t Bytes = 0;       ///< External bytes streamed.
  uint64_t Underflows = 0;  ///< Pops with no unit pushed (firmware bug).
  uint64_t StallCycles = 0; ///< Cycles MACs waited for their unit.
  uint64_t MaxHeld = 0;     ///< Most units in the FIFO at a pop.
};

/// The weight FIFO.
class OperandStream : public OperandStreamInterface {
public:
  /// \returns the window \p Addr is in, or -1 if it is not a stream address.
  static int getWindow(Address Addr);

  /// \returns the external bytes per unit for \p Window: 32 for int4, else
  /// 64.
  static uint32_t getUnitInBytes(unsigned Window);

  /// Adds a unit whose bytes are in at \p Ready, from \p InBytes external
  /// bytes.
  void push(Cycle Ready, uint32_t InBytes);

  Cycle pop(Cycle At) override;

  /// \returns the totals so far.
  const OperandStreamStats &getStats() const { return Stats; }

private:
  std::deque<Cycle> Ready; // Not popped yet, in order.
  OperandStreamStats Stats;
};

} // namespace reef_perf

#endif // REEF_PERF_MEMORY_OPERANDSTREAM_H
