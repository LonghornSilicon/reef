"""The deck's simulator numbers and the runs behind them.

Numbers are from "Final Reef Handoff.pdf", the Dec 24 draft.

check_rows() returns one dict per number: the deck's value, the value from the
sweep, and the difference. Where the deck does not say which LSU 2.5 it used,
each definition is compared and the closest one is reported.
"""

from __future__ import annotations

import itertools

import sweeps

CORE4 = ["7m-decode200", "7m-prefill16", "5.8m-matrix", "5.8m-nomatrix"]
LSU25 = ["v2.5-load-only", "v2.5-linkstudy", "lsuv3-2slot", "lsuv3-1slot"]


def run_id(
    workload: str,
    lsu: str = "v2",
    profile: str = "default",
    over: dict | None = None,
    matrix: str | None = None,
) -> str:
    """The id sweeps.py gives this run."""
    saved = dict(sweeps.runs)
    sweeps.runs.clear()
    sweeps.add("lookup", workload, lsu, profile, over, matrix=matrix)
    found = next(iter(sweeps.runs))
    sweeps.runs.clear()
    sweeps.runs.update(saved)
    return found


class Checks:
    """Collects deck-against-sweep comparisons."""

    def __init__(self, data: dict) -> None:
        """Takes run id -> parsed reef_perf output."""
        self.data = data
        self.rows: list[dict] = []

    def cycles(
        self,
        workload: str,
        lsu: str = "v2",
        profile: str = "default",
        over: dict | None = None,
    ) -> int | None:
        """ROI cycles of the run run_id() names, if it is in the sweep."""
        found = self.data.get(run_id(workload, lsu, profile, over))
        return found["roi_cycles"] if found else None

    def add(
        self,
        slide: int,
        label: str,
        deck: float,
        got: float | None,
        unit: str,
        tolerance: float,
        note: str = "",
    ) -> None:
        """Records one deck number against its reproduced value."""
        diff = None if got is None else round(got - deck, 3)
        status = (
            "not run"
            if got is None
            else "matches"
            if abs(diff) <= tolerance
            else "DIFFERS"
        )
        self.rows.append(
            dict(
                slide=slide,
                quantity=label,
                deck=deck,
                reproduced=None if got is None else round(got, 3),
                difference=diff,
                unit=unit,
                status=status,
                note=note,
            )
        )


def pct(new: float | None, old: float | None) -> float | None:
    """Percent change from old to new."""
    return None if new is None or old is None else (new / old - 1) * 100


def ms(cycles: int | None) -> float | None:
    """Cycles as milliseconds at the Reef clock."""
    return None if cycles is None else cycles / sweeps.CLOCK_HZ * 1000


def tps(cycles: int | None) -> float | None:
    """Decode tokens per second."""
    return None if cycles is None else sweeps.CLOCK_HZ / cycles


def closest(deck_values: list, per_definition: dict) -> str:
    """The LSU 2.5 definition whose values are nearest the deck's."""

    def error(values: list) -> float:
        pairs = [
            (v, d)
            for v, d in zip(values, deck_values, strict=False)
            if v is not None
        ]
        return (
            sum(abs(v - d) for v, d in pairs) / len(pairs)
            if len(pairs) == len(deck_values)
            else 1e9
        )

    return min(per_definition, key=lambda k: error(per_definition[k]))


def check_rows(data: dict) -> list[dict]:
    """Compares every deck number with the sweep."""
    c = Checks(data)

    # Slide 5: one cut at a time, ROB 8 + LSU v2. Values are read off the chart.
    slide5 = [
        ("predictor", "none", 0.05, 0.1),
        ("fetch_width", 2, 0.05, 0.1),
        ("fetch_width", 1, 3.0, 5.0),
        ("ibuf_entries", 4, 0.8, 0.65),
        ("ibuf_entries", 2, 2.25, 1.8),
        ("ibuf_entries", 1, 7.1, 9.4),
        ("fetch_interval", 3, 0.05, 0.25),
        ("fetch_interval", 4, 0.15, 0.55),
        ("fetch_interval", 5, 0.95, 1.95),
        ("fetch_interval", 6, 2.6, 4.75),
        ("fetch_interval", 7, 4.9, 8.3),
        ("fetch_interval", 8, 6.95, 11.75),
    ]
    for knob, value, *deck in slide5:
        for wl, expected in zip(CORE4[:2], deck, strict=True):
            got = pct(c.cycles(wl, over={knob: value}), c.cycles(wl))
            c.add(
                5,
                f"{wl}: {knob}={value}",
                expected,
                got,
                "% more cycles",
                0.25,
                "deck value read from chart",
            )

    # Slides 6, 7: the four 1-step cuts together.
    for wl, deck in (("7m-decode200", 2.95), ("7m-prefill16", 3.37)):
        got = pct(c.cycles(wl, over=sweeps.FE_ONE_STEP), c.cycles(wl))
        c.add(
            6,
            f"{wl}: all four 1-step cuts",
            deck,
            got,
            "% more cycles",
            0.15,
            "deck value read from chart",
        )
    slide7 = {
        (8, "v2"): [2.9, 3.4, 4.7, 7.8],
        (16, "v2"): [1.6, 4.6, 7.7, 7.8],
        (32, "v2"): [1.7, 4.6, 7.6, 8.0],
        (8, "v2.5"): [1.9, 3.5, 6.9, 12.3],
        (16, "v2.5"): [2.4, 6.3, 16.0, 14.6],
        (32, "v2.5"): [2.5, 6.8, 14.1, 14.7],
    }

    def one_step(lsu: str, rob: int) -> list:
        return [
            pct(
                c.cycles(wl, lsu, over={**sweeps.FE_ONE_STEP, "rob": rob}),
                c.cycles(wl, lsu, over={"rob": rob}),
            )
            for wl in CORE4
        ]

    for (rob, lsu), deck in slide7.items():
        if lsu == "v2":
            got, note = one_step("v2", rob), ""
        else:
            options = {name: one_step(name, rob) for name in LSU25[:2]}
            best = closest(deck, options)
            got, note = options[best], f"closest LSU 2.5 definition: {best}"
        for wl, expected, value in zip(CORE4, deck, got, strict=True):
            c.add(
                7,
                f"{wl}: 1-step frontend, ROB {rob}, LSU {lsu}",
                expected,
                value,
                "% more cycles",
                0.15,
                note,
            )

    # Slide 9: each cut alone, worst of the four workloads.
    cuts = [
        (
            "predictor off",
            {"predictor": "none"},
            [0.14, 0.13, 0.14, 0.34, 0.30, 0.30],
        ),
        (
            "fetch width 2",
            {"fetch_width": 2},
            [0.43, 0.51, 0.59, 0.68, 1.1, 0.60],
        ),
        ("fetch width 1", {"fetch_width": 1}, [7.4, 14, 15, 14, 28, 30]),
        ("4-entry buffer", {"ibuf_entries": 4}, [1.9, 1.5, 1.5, 2.4, 2.3, 2.3]),
        (
            "fetch interval 3",
            {"fetch_interval": 3},
            [0.90, 0.85, 0.96, 1.4, 1.5, 1.3],
        ),
        (
            "fetch interval 4",
            {"fetch_interval": 4},
            [2.3, 3.2, 3.0, 4.7, 5.5, 5.0],
        ),
    ]
    for label, over, deck in cuts:
        for column, (lsu, rob) in enumerate(
            itertools.product(["v2", "v2.5"], [8, 16, 32])
        ):

            def worst(
                name: str, over: dict = over, rob: int = rob
            ) -> float | None:
                values = [
                    pct(
                        c.cycles(wl, name, over={**over, "rob": rob}),
                        c.cycles(wl, name, over={"rob": rob}),
                    )
                    for wl in CORE4
                ]
                return None if None in values else max(values)

            if lsu == "v2":
                got, note = worst("v2"), ""
            else:
                options = {name: [worst(name)] for name in LSU25[:2]}
                best = closest([deck[column]], options)
                got, note = (
                    options[best][0],
                    f"closest LSU 2.5 definition: {best}",
                )
            tolerance = 0.6 if deck[column] >= 7 else 0.15
            c.add(
                9,
                f"{label}, ROB {rob}, LSU {lsu}",
                deck[column],
                got,
                "% more cycles",
                tolerance,
                note,
            )

    # Slides 15-20: backend sweeps on 7M, ms at 50 MHz.
    backend = [
        (
            15,
            "rob",
            {
                4: (129.42, 78.48),
                8: (89.76, 53.71),
                16: (82.81, 51.06),
                32: (82.69, 50.95),
            },
        ),
        (
            18,
            "retire",
            {
                1: (90.78, 54.36),
                2: (89.96, 53.86),
                4: (89.76, 53.71),
                8: (89.76, 53.71),
            },
        ),
        (
            19,
            "scalar_dispatch",
            {1: (91.15, 54.67), 2: (90.07, 53.95), 8: (89.60, 53.64)},
        ),
        (20, "scalar_alu", {1: (90.09, 53.94), 2: (89.85, 53.77)}),
    ]
    for slide, knob, table in backend:
        for value, (prefill, decode) in table.items():
            for wl, deck in (
                ("7m-prefill16", prefill),
                ("7m-decode200", decode),
            ):
                c.add(
                    slide,
                    f"{wl}: {knob}={value}",
                    deck,
                    ms(c.cycles(wl, over={knob: value})),
                    "ms",
                    0.01,
                )
    for value, (prefill, decode) in {
        1: (0.167, 0.017),
        2: (0.0, 0.0),
        8: (0.0, 0.0),
        16: (0.0, 0.0),
    }.items():
        for wl, deck in (("7m-prefill16", prefill), ("7m-decode200", decode)):
            got = pct(c.cycles(wl, over={"lsu_queue": value}), c.cycles(wl))
            c.add(
                17,
                f"{wl}: lsu_queue={value}",
                deck,
                got,
                "% more cycles",
                0.005,
            )

    # Slides 21, 22: vector-load overhead against flash bandwidth.
    gains = {
        2: {2: (5.52, 6.12), 1: (6.55, 7.29), 0: (7.54, 8.36)},
        4: {2: (15.07, 9.49), 1: (28.25, 17.08), 0: (42.87, 23.86)},
    }
    for bw, table in gains.items():
        for cost, (decode_gain, prefill_cut) in table.items():
            over, base = (
                {"lsu_load_cost": cost, "flash_bw": bw},
                {"lsu_load_cost": 3, "flash_bw": bw},
            )
            d0, d1 = (
                c.cycles("7m-decode200", over=base),
                c.cycles("7m-decode200", over=over),
            )
            p0, p1 = (
                c.cycles("7m-prefill16", over=base),
                c.cycles("7m-prefill16", over=over),
            )
            c.add(
                22,
                f"decode speed gain, load overhead {cost}, flash {bw} B/cyc",
                decode_gain,
                None if d1 is None else (d0 / d1 - 1) * 100,
                "%",
                0.05,
            )
            c.add(
                22,
                f"prefill latency cut, load overhead {cost}, flash {bw} B/cyc",
                prefill_cut,
                None if p1 is None else (1 - p1 / p0) * 100,
                "%",
                0.05,
            )

    # Slide 23: LsuV3 with one and two slots. The deck does not give the
    # rest of the configuration.
    for slots, decode_tps, prefill_ms in ((1, 21.15, 76.35), (2, 21.44, 75.13)):
        options = {}
        for rob, profile, bus in itertools.product(
            [8, 16, 32], ["default", "datasheet"], [16, 32]
        ):
            key = f"ROB {rob}, {profile} memory, {bus} B bus"
            over = {"rob": rob, "lsu_v3_bus_bytes": bus}
            options[key] = [
                tps(
                    c.cycles(
                        "7m-decode200", f"lsuv3-{slots}slot", profile, over
                    )
                ),
                ms(
                    c.cycles(
                        "7m-prefill16", f"lsuv3-{slots}slot", profile, over
                    )
                ),
            ]
        best = closest([decode_tps, prefill_ms], options)
        note = f"configuration not stated; closest of 12 tried: {best}"
        c.add(
            23,
            f"7M decode tokens/s, {slots} slot(s)",
            decode_tps,
            options[best][0],
            "tokens/s",
            0.05,
            note,
        )
        c.add(
            23,
            f"7M prefill16 latency, {slots} slot(s)",
            prefill_ms,
            options[best][1],
            "ms",
            0.1,
            note,
        )

    # Slide 30: flash x PSRAM bandwidth, 7M decode tokens/s, datasheet memory.
    heat = {
        "today": {
            2: [6.3, 12.0, 16.8, 18.8, 18.9, 18.9],
            1: [6.3, 12.0, 16.7, 18.8, 18.8, 18.8],
            0.5: [6.3, 11.7, 16.3, 18.1, 18.2, 18.2],
            0.25: [6.1, 11.1, 15.1, 16.7, 16.8, 16.8],
        },
        "fix": {
            2: [6.4, 12.3, 17.6, 22.4, 30.4, 33.4],
            1: [6.4, 12.2, 17.5, 22.2, 30.0, 32.9],
            0.5: [6.3, 11.9, 16.8, 21.1, 28.1, 30.7],
            0.25: [6.1, 11.2, 15.6, 19.2, 24.8, 26.8],
        },
    }
    cores = {"today": ("v2", {}), "fix": ("v2.5-linkstudy", {"rob": 16})}
    for core, table in heat.items():
        lsu, core_over = cores[core]
        for psram, values in table.items():
            for flash, deck in zip([0.5, 1, 1.5, 2, 3, 4], values, strict=True):
                over = {
                    **core_over,
                    "flash_bw": flash,
                    "psram_bw": psram,
                    "psram_burst": {0.25: 93, 0.5: 186}.get(psram, 372),
                }
                got = tps(c.cycles("7m-decode200", lsu, "datasheet", over))
                c.add(
                    30,
                    f"{'today' if core == 'today' else 'LSU 2.5 + ROB 16'}: "
                    f"flash {flash * 50:g} MB/s, PSRAM {psram * 50:g} MB/s",
                    deck,
                    got,
                    "tokens/s",
                    0.06,
                )

    # Slides 32, 33, 34, 38.
    for core, deck16, deck_whole in (("today", 7.8, 18.8), ("fix", 7.9, 22.2)):
        lsu, over = cores[core]
        c.add(
            32,
            f"{core}: 16 B per flash command",
            deck16,
            tps(
                c.cycles(
                    "7m-decode200",
                    lsu,
                    "datasheet",
                    {**over, "flash_burst": 16},
                )
            ),
            "tokens/s",
            0.06,
        )
        c.add(
            32,
            f"{core}: whole transfer per flash command",
            deck_whole,
            tps(c.cycles("7m-decode200", lsu, "datasheet", over)),
            "tokens/s",
            0.06,
        )
    for depth, deck in ((1, 2720607), (2, 2665859), (4, 2665859)):
        c.add(
            33,
            f"DMA queue depth {depth}",
            deck,
            c.cycles("7m-decode200", "v2", "datasheet", {"dma_queue": depth}),
            "cycles",
            15,
        )
    c.add(
        38,
        "DTCM 64 KB: 16-token prefill",
        60,
        ms(c.cycles("7m-dtcm64-prefill", "v2", "datasheet")),
        "ms",
        0.6,
    )
    base = c.cycles("7m-decode200", "v2", "datasheet")
    wide = c.cycles("7m-decode200", "v2", "datasheet", {"dtcm_port_bytes": 32})
    narrow = c.cycles("7m-decode200", "v2", "datasheet", {"dtcm_port_bytes": 8})
    c.add(
        38,
        "DTCM port 32 B: decode speedup",
        6.5,
        None if wide is None else (1 - wide / base) * 100,
        "%",
        0.15,
    )
    c.add(
        38,
        "DTCM port 8 B: decode slowdown",
        13,
        None if narrow is None else (narrow / base - 1) * 100,
        "%",
        0.6,
    )

    # Slides 35, 37, 41: dual-link.
    for fw, decks in (
        ("flash", (18.5, 21.6, 22.3)),
        ("dual", (17.9, 24.5, 28.8)),
    ):
        for (label, lsu, over), deck in zip(
            (
                ("today", "v2", {}),
                ("LSU 2.5", "v2.5-linkstudy", {}),
                ("LSU 2.5 + ROB 16", "v2.5-linkstudy", {"rob": 16}),
            ),
            decks,
            strict=True,
        ):
            got = tps(
                c.cycles(f"7m-link-{fw}-decode200", lsu, "datasheet", over)
            )
            c.add(35, f"{fw} weights, {label}", deck, got, "tokens/s", 0.06)
    got = tps(
        c.cycles(
            "7m-link-dual-decode200",
            "v2.5-linkstudy",
            "datasheet",
            {"rob": 16, "dma_channels": 1},
        )
    )
    c.add(
        35,
        "dual-link with one DMA channel",
        16.5,
        got,
        "tokens/s",
        0.06,
        "core not stated; matches LSU 2.5 + ROB 16",
    )

    # Slides 60-63: vector engine sizes, worst case over 9 cores
    # (ROB x LSU definition).
    with_matrix = CORE4[:3]

    def worst(over: dict, workloads: list) -> float | None:
        values = [
            pct(
                c.cycles(wl, lsu, over={**over, "rob": rob}),
                c.cycles(wl, lsu, over={"rob": rob}),
            )
            for wl, rob, lsu in itertools.product(
                workloads, sweeps.ROBS, sweeps.MAIN_LSUS
            )
        ]
        return None if None in values else max(values)

    note = (
        "9 cores taken as ROB 8/16/32 x LSU v2, v2.5-load-only, v2.5-linkstudy"
    )
    for size, deck_mtx, deck_none in (
        ("vec-half", 0.4, 0.9),
        ("vec-half-1mac", 0.6, 6.5),
        ("vec-small", 0.7, 8.9),
        ("vec-too-far", 9.0, 16.1),
    ):
        over = sweeps.VECTOR_SIZES[size]
        c.add(
            61,
            f"{size}: with matrix, worst",
            deck_mtx,
            worst(over, with_matrix),
            "% more cycles",
            0.2,
            note,
        )
        c.add(
            61,
            f"{size}: no matrix, worst",
            deck_none,
            worst(over, CORE4[3:]),
            "% more cycles",
            0.5,
            note,
        )
    return c.rows
