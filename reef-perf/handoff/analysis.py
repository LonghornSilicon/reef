"""Tables that show how latency moves as the hardware gets simpler.

Every value is a percent change in latency from M3 as built (positive is
slower) on the same workload and memory profile. Nothing here ranks or picks a
configuration.
"""

from __future__ import annotations

import itertools

import sweeps

CORE = sweeps.CORE
PROFILES = ["default", "datasheet"]


class Latencies:
    """Looks up finished runs by configuration."""

    def __init__(self, cycles: dict) -> None:
        """Takes run id -> ROI cycles."""
        self.cycles = cycles

    def get(
        self, wl: str, lsu: str, profile: str, over: dict
    ) -> tuple[float, float] | tuple[None, None]:
        """(latency in ms, percent change from M3), or Nones if not run."""
        found = self.cycles.get(sweeps.run_id(wl, lsu, profile, over))
        if found is None:
            return None, None
        base = dict(dma_channels=2) if sweeps.WORKLOADS[wl].get("dual") else {}
        ref = self.cycles[sweeps.run_id(wl, "v2", profile, base)]
        return (
            round(1000 * found / sweeps.CLOCK_HZ, 4),
            round(100 * (found / ref - 1), 2),
        )


def design_space(lat: Latencies) -> tuple[list[str], list[list]]:
    """One row per combination of block levels, over the core workloads."""
    blocks = list(sweeps.LEVELS)
    header = [
        "memory_profile",
        *blocks,
        *[f"{wl} %" for wl in CORE],
        "smallest %",
        "largest %",
        *[f"{wl} ms" for wl in CORE],
    ]
    rows = []
    for profile in PROFILES:
        for choice in itertools.product(*sweeps.LEVELS.values()):
            levels = dict(zip(blocks, choice, strict=True))
            got = []
            for wl in CORE:
                lsu, over = sweeps.design_point(wl, levels)
                got.append(lat.get(wl, lsu, profile, over))
            pcts = [pct for _, pct in got]
            done = [p for p in pcts if p is not None]
            rows.append(
                [
                    profile,
                    *choice,
                    *pcts,
                    min(done, default=None),
                    max(done, default=None),
                    *[ms for ms, _ in got],
                ]
            )
    return header, rows


def all_workloads(lat: Latencies) -> tuple[list[str], list[list]]:
    """First and last level of each block, on every non-kernel workload."""
    blocks = list(sweeps.END_LEVELS)
    names = [w for w in sweeps.WORKLOADS if w not in sweeps.KERNELS]
    header = ["memory_profile", *blocks, *[f"{wl} %" for wl in names]]
    rows = []
    for profile in PROFILES:
        for choice in itertools.product(*sweeps.END_LEVELS.values()):
            levels = dict(zip(blocks, choice, strict=True))
            row = [profile, *choice]
            for wl in names:
                lsu, over = sweeps.design_point(wl, levels)
                # The link-study ELFs only run with datasheet memory.
                skip = wl in sweeps.DUAL and profile != "datasheet"
                row.append(None if skip else lat.get(wl, lsu, profile, over)[1])
            rows.append(row)
    return header, rows


def one_setting(lat: Latencies) -> tuple[list[str], list[list]]:
    """One row per setting value, everything else as M3."""
    header = [
        "memory_profile",
        "setting",
        "value",
        "M3 value",
        *[f"{wl} %" for wl in CORE],
    ]
    defaults = {n: v for n, (_, v) in sweeps.KNOBS.items()}
    defaults |= {n: d[i] for n, (_, i, d) in sweeps.LISTS.items()}
    rows = []
    for profile, (knob, values) in itertools.product(
        PROFILES, sweeps.RANGES.items()
    ):
        for value in values:
            m3 = defaults[knob]
            if knob in sweeps.UNIFIED_KNOBS:
                m3 = "not in M3 (separate units)"
            row = [profile, knob, value, m3]
            for wl in CORE:
                unused = knob.startswith("mtx_") and not sweeps.uses_matrix(wl)
                row.append(
                    None
                    if unused
                    else lat.get(wl, "v2", profile, {knob: value})[1]
                )
            rows.append(row)
    return header, rows


def one_block(lat: Latencies, profile: str) -> tuple[list[str], list[list]]:
    """Each block level on its own, the other blocks as M3."""
    header = ["block", "level", *[f"{wl} %" for wl in CORE]]
    rows = []
    for block, levels in sweeps.LEVELS.items():
        for level in levels:
            row = [block, level]
            for wl in CORE:
                lsu, over = sweeps.design_point(wl, {block: level})
                unused = block == "matrix" and not sweeps.uses_matrix(wl)
                row.append(
                    None if unused else lat.get(wl, lsu, profile, over)[1]
                )
            rows.append(row)
    return header, rows


def block_levels() -> tuple[list[str], list[list]]:
    """What each level changes from M3."""
    header = ["block", "level", "LSU definition", "settings changed from M3"]
    rows = []
    for block, levels in sweeps.LEVELS.items():
        for level, (lsu, over) in levels.items():
            changed = ", ".join(f"{k}={v}" for k, v in over.items())
            rows.append([block, level, lsu or "", changed])
    return header, rows
