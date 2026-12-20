//===- OperandStream.cpp - DTCM to matrix engine operand FIFO -------------===//

#include "memory/OperandStream.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace reef_perf;

OperandStream::OperandStream(Tcm &Source, uint32_t Depth, uint32_t BeatBytes,
                             uint32_t SetupCycles)
    : Source(Source), Depth(Depth), BeatBytes(BeatBytes),
      SetupCycles(SetupCycles) {
  if (Depth == 0)
    throw std::invalid_argument("fifo_depth must be at least 1");
  if (BeatBytes == 0 || BeatBytes > 255)
    throw std::invalid_argument("fifo_beat_bytes must be 1-255");
}

void OperandStream::writeRegister(uint32_t Offset, uint64_t Value,
                                  Cycle Arrive) {
  switch (Offset) {
  case StreamLen:
    Len = static_cast<uint32_t>(Value);
    break;
  case StreamUnit:
    UnitBytes = std::max<uint32_t>(1, static_cast<uint32_t>(Value));
    break;
  case StreamGo:
    for (uint32_t Done = 0; Done < Len; Done += UnitBytes) {
      const uint32_t Bytes = std::min(UnitBytes, Len - Done);
      Units.push_back({static_cast<Address>(Value) + Done, Bytes,
                       Arrive + SetupCycles, 0});
      ++Stats.Pushed;
      Stats.Bytes += Bytes;
    }
    fill(Arrive);
    break;
  default:
    break;
  }
}

void OperandStream::fill(Cycle At) {
  while (Booked < Units.size() && Booked < Depth) {
    Unit &Next = Units[Booked];
    std::vector<MemAccess> Beats;
    for (uint32_t Done = 0; Done < Next.Bytes; Done += BeatBytes)
      Beats.push_back(
          {Next.Addr + Done,
           static_cast<uint8_t>(std::min(BeatBytes, Next.Bytes - Done)),
           false});
    MemRequest Request;
    Request.Requester = RequesterKind::Matrix;
    Request.Accesses = Beats;
    Request.Earliest = std::max(At, Next.Earliest);
    // A core access can push the read out while the unit is still waiting.
    // Units are numbered from the first GO; earlier ones are gone.
    const uint64_t Number = Stats.Popped + Booked;
    Request.OnFinishMoved = [this, Number](Cycle Moved) {
      if (Number >= Stats.Popped)
        Units[Number - Stats.Popped].Ready = Moved;
    };
    const Tcm::Booking Read = Source.book(Request);
    Next.Ready = Read.Response.Start + Read.Response.Latency;
    ++Booked;
  }
}

Cycle OperandStream::pop(Cycle At) {
  if (Units.empty()) {
    ++Stats.Underflows;
    return At;
  }
  const Cycle Start = std::max(At, Units.front().Ready);
  Stats.StallCycles += Start - At;
  Units.pop_front();
  --Booked;
  ++Stats.Popped;
  fill(Start);
  return Start;
}
