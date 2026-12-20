//===- OperandStream.cpp - Weight stream into the matrix engine -----------===//

#include "memory/OperandStream.h"

#include <algorithm>
#include <cstdint>

using namespace reef_perf;

int OperandStream::getWindow(Address Addr) {
  if (Addr < StreamBase || Addr - StreamBase >= 3 * StreamWindowBytes)
    return -1;
  const auto Window =
      static_cast<unsigned>((Addr - StreamBase) / StreamWindowBytes);
  return Window == StreamInt8Window || Window == StreamInt4Window
             ? static_cast<int>(Window)
             : -1;
}

uint32_t OperandStream::getUnitInBytes(unsigned Window) {
  return Window == StreamInt4Window ? 32 : 64;
}

void OperandStream::push(Cycle When, uint32_t InBytes) {
  Ready.push_back(When);
  ++Stats.Pushed;
  Stats.Bytes += InBytes;
}

Cycle OperandStream::pop(Cycle At) {
  if (Ready.empty()) {
    ++Stats.Underflows;
    return At;
  }
  // Units in by At are held; the rest are still on their way.
  uint64_t Held = 0;
  for (Cycle C : Ready) {
    if (C > At)
      break;
    ++Held;
  }
  Stats.MaxHeld = std::max(Stats.MaxHeld, Held);
  const Cycle Start = std::max(At, Ready.front());
  Stats.StallCycles += Start - At;
  Ready.pop_front();
  ++Stats.Popped;
  return Start;
}
