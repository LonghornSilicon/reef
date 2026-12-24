#!/usr/bin/env python3
"""Writes results.csv and reef_handoff_results.xlsx from results/.

uv run --no-project --with openpyxl python make_sheet.py
"""

from __future__ import annotations

import csv
import hashlib
import json

import analysis
import slide_checks
import sweeps
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

HERE = sweeps.HERE
MEMORY_KNOBS = [
    k
    for k, (path, _) in sweeps.KNOBS.items()
    if path.startswith((sweeps.MEM, sweeps.MTX))
]
LSUV3_KNOBS = ["lsu_v3", "lsu_v3_slots", "lsu_v3_bus_bytes"]
STALLS = [
    "stall_rob_full",
    "stall_raw_hazard",
    "stall_waw_hazard",
    "stall_lsu_queue_full",
    "stall_ibuf_empty",
]
BUSY = {
    "flash_link": "ext_mem_link",
    "psram_link": "ext_ram_link",
    "scalar_lsu": "lsu",
    "dtcm": "dtcm",
    "matrix_array": "matrix_array",
    "vec_alu": "vec_alu",
    "vec_mac": "vec_mul",
}
RESULT_COLUMNS = [
    "run_id",
    "group",
    "config_name",
    "workload",
    "elf",
    "model",
    "phase",
    "simulator",
    "memory_profile",
    "lsu",
    "vector_organization",
    "matrix_preset",
    "roi_cycles",
    "latency_ms",
    "tokens_per_s",
    "pct_vs_m3",
    "total_cycles",
    "instructions",
    "ipc",
]
KNOB_COLUMNS = [*sweeps.KNOBS, *sweeps.LISTS]


def effective_settings(run: dict) -> dict:
    """Every knob's value for a run: M3 values plus the run's overrides."""
    out = {name: default for name, (_, default) in sweeps.KNOBS.items()}
    out.update(
        {
            name: default[index]
            for name, (_, index, default) in sweeps.LISTS.items()
        }
    )
    if run["profile"] == "tcm-only":
        out.update({name: None for name in MEMORY_KNOBS})
    if run["build"] != "lsuv3":
        out.update({name: None for name in LSUV3_KNOBS})
    absent = sweeps.UNIFIED_KNOBS
    if sweeps.UNIFIED in run["configs"]:
        # The shared lanes replace the per-type pools and FIFOs.
        absent = [
            k
            for k in sweeps.LISTS
            if k.startswith("vec_") and k not in sweeps.UNIFIED_KNOBS
        ]
    out.update({name: None for name in absent})
    # An array preset file sets the matrix values; see its file for them.
    if matrix_preset(run):
        out.update({k: None for k in sweeps.KNOBS if k.startswith("mtx_")})
    out.update(run["settings"])
    return out


def matrix_preset(run: dict) -> str | None:
    """The array preset file a run adds to M3's matrix engine, if any."""
    extra = run["configs"][len(sweeps.M3_CONFIGS) :]
    found = [c for c in extra if c.startswith("matrix/")]
    return (
        found[0].removeprefix("matrix/").removesuffix(".yaml")
        if found
        else None
    )


def share(data: dict, pool: str) -> float | None:
    """Percent of cycles a resource pool was busy."""
    entry = data["pools"].get(pool)
    if not entry or not data["cycles"]:
        return None
    return round(
        100 * entry["busy_cycles"] / (entry["count"] * data["cycles"]), 1
    )


def reference_key(run: dict) -> tuple:
    """What a run is compared against."""
    return run["workload"], run["profile"], run["build"] == "lsuv3"


def make_rows(runs: list[dict], results: dict) -> list[dict]:
    """One spreadsheet row per run."""
    # M3 as built, per workload, memory profile and simulator family.
    references = {}
    for run in runs:
        workload = sweeps.WORKLOADS[run["workload"]]
        lsu = "v2-in-lsuv3-build" if run["build"] == "lsuv3" else "v2"
        over = {"dma_channels": 2} if workload.get("dual") else None
        ref = sweeps.run_id(run["workload"], lsu, run["profile"], over)
        if ref in results and results[ref]["status"] == "ok":
            references[reference_key(run)] = results[ref]["data"]["roi_cycles"]

    rows = []
    for run in runs:
        workload = sweeps.WORKLOADS[run["workload"]]
        result = results[run["id"]]
        row = {
            "run_id": run["id"],
            "group": " ".join(run["groups"]),
            "config_name": run["name"],
            "workload": run["workload"],
            "elf": workload["elf"],
            "model": workload["model"],
            "phase": workload["phase"],
            "simulator": run["build"],
            "memory_profile": run["profile"],
            "lsu": run["lsu"],
            "vector_organization": "one shared set of lanes"
            if sweeps.UNIFIED in run["configs"]
            else "separate units (M3)",
            "matrix_preset": matrix_preset(run),
            "status": result["status"],
            **effective_settings(run),
            "dtcm_map": "highmem (1 MB)"
            if workload.get("highmem")
            else "M3 (32 KB)",
            "command": f"python3 run_sweep.py --only {run['id']}",
        }
        if result["status"] == "ok":
            data = result["data"]
            cycles = data["roi_cycles"]
            latency = cycles / sweeps.CLOCK_HZ
            reference = references.get(reference_key(run))
            row.update(
                roi_cycles=cycles,
                latency_ms=round(latency * 1000, 4),
                tokens_per_s=None
                if workload.get("kernel")
                else round(workload["tokens"] / latency, 3),
                pct_vs_m3=None
                if reference is None
                else round(100 * (cycles / reference - 1), 3),
                total_cycles=data["cycles"],
                instructions=data["instructions"],
                ipc=round(data["ipc"], 4),
            )
            for stall in STALLS:
                row[f"{stall}_pct"] = round(
                    100 * data["dispatch"][stall] / data["cycles"], 1
                )
            for label, pool in BUSY.items():
                row[f"{label}_busy_pct"] = share(data, pool)
        else:
            row["error"] = result["error"]
        rows.append(row)
    order = list(sweeps.WORKLOADS)
    rows.sort(
        key=lambda r: (
            order.index(r["workload"]),
            r["memory_profile"],
            r["group"],
            r.get("roi_cycles", 0),
        )
    )
    return rows


def columns(rows: list[dict]) -> list[str]:
    """Column names, in order, that any row fills."""
    tail = [
        "dtcm_map",
        *[f"{s}_pct" for s in STALLS],
        *[f"{b}_busy_pct" for b in BUSY],
        "status",
        "error",
        "command",
    ]
    wanted = [*RESULT_COLUMNS, *KNOB_COLUMNS, *tail]
    return [c for c in wanted if any(c in r for r in rows)]


# ---- Workbook ---------------------------------------------------------------

HEAD = PatternFill("solid", fgColor="1F3864")
WARN = PatternFill("solid", fgColor="FCE4D6")


def table(
    ws: Worksheet,
    header: list[str],
    rows: list[list],
    widths: dict | None = None,
    at: int = 1,
) -> None:
    """Writes a header row and rows starting at row `at`."""
    for c, name in enumerate(header, 1):
        cell = ws.cell(at, c, name)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for r, row in enumerate(rows, at + 1):
        for c, value in enumerate(row, 1):
            ws.cell(r, c, value)
    for c, name in enumerate(header, 1):
        ws.column_dimensions[get_column_letter(c)].width = (widths or {}).get(
            name, max(11, min(24, len(name) + 2))
        )


START_NOTES = [
    "Reef handoff results. 'All results' has one row per simulator run; "
    "filter by workload, then by setting.",
    "Latency = ROI cycles (first to last mcycle read) / 50 MHz. "
    "Decode rows: one token. Prefill rows: 16 tokens.",
    "These are reef-perf simulator results, not RTL or silicon "
    "measurements. Area is not estimated.",
    "'default' memory = what the deck's frontend and backend slides used; "
    "'datasheet' = what its memory section used.",
    "lsuv3 is a newer simulator commit with other fixes: compare its rows "
    "only with its own v2-in-lsuv3-build rows.",
    "'Design space' has every combination of block levels (see 'Block "
    "levels') on the four core workloads. Filter or sort on its % columns.",
    "'One setting' changes one setting at a time, down to the smallest the "
    "simulator accepts. 'All ELFs' repeats the end levels on every model ELF.",
    "Percentages are latency changes from M3 as built; positive is slower.",
    "The simulator has not been checked against RTL for these reduced "
    "designs. Removing a whole unit (vector, FPU) needs ELFs built for it.",
    "'Slide check' lists deck numbers that did and did not reproduce.",
]
WIDE = {b: 34 for b in sweeps.LEVELS} | {f"{w} %": 16 for w in sweeps.WORKLOADS}


def sheet(
    wb: Workbook, title: str, data: tuple[list[str], list[list]], freeze: str
) -> None:
    """Adds a filterable tab."""
    ws = wb.create_sheet(title)
    table(ws, *data, WIDE)
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions


def workbook(
    rows: list[dict], checks: list[dict], lat: analysis.Latencies
) -> Workbook:
    """Builds every tab."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Start here"
    for i, note in enumerate(START_NOTES, 1):
        ws.cell(i, 1, note)
    main = ["7m-decode200", "7m-prefill16", "5.8m-matrix", "5.8m-nomatrix"]
    by_id = {r["run_id"]: r for r in rows}
    at = len(START_NOTES) + 2
    for profile in ["default", "datasheet"]:
        ws.cell(
            at,
            1,
            f"Headline configurations, {profile} memory: "
            "latency in ms (% vs M3 as built)",
        ).font = Font(bold=True)
        body = []
        for label, (lsu, over) in sweeps.NAMED.items():
            line = [label]
            for wl in main:
                r = by_id[sweeps.run_id(wl, lsu, profile, over)]
                line += [r.get("latency_ms"), r.get("pct_vs_m3")]
            body.append(line)
        table(
            ws,
            [
                "configuration",
                *[h for wl in main for h in (f"{wl} ms", f"{wl} %")],
            ],
            body,
            at=at + 1,
        )
        at += len(body) + 4
    for profile in ["default", "datasheet"]:
        title = f"One block at a time, {profile} memory: % vs M3 as built"
        ws.cell(at, 1, title).font = Font(bold=True)
        header, body = analysis.one_block(lat, profile)
        table(ws, header, body, at=at + 1)
        at += len(body) + 4
    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 48

    sheet(wb, "Design space", analysis.design_space(lat), "H2")
    sheet(wb, "One setting", analysis.one_setting(lat), "E2")
    sheet(wb, "Block levels", analysis.block_levels(), "C2")
    sheet(wb, "All ELFs", analysis.all_workloads(lat), "H2")

    ws = wb.create_sheet("All results")
    cols = columns(rows)
    table(
        ws,
        cols,
        [[r.get(c) for c in cols] for r in rows],
        {
            "elf": 42,
            "model": 30,
            "command": 60,
            "config_name": 34,
            "workload": 30,
        },
    )
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions

    ws = wb.create_sheet("Slide check")
    header = [
        "slide",
        "quantity",
        "deck",
        "reproduced",
        "difference",
        "unit",
        "status",
        "note",
    ]
    table(
        ws,
        header,
        [[c[h] for h in header] for c in checks],
        {"quantity": 62, "note": 80},
    )
    for i, check in enumerate(checks, 2):
        if check["status"] != "matches":
            ws.cell(i, 7).fill = WARN
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    sources = {
        s["file"]: s
        for s in json.loads((HERE / "elfs/sources.json").read_text())
    }
    ws = wb.create_sheet("Workloads")
    header = [
        "workload",
        "elf",
        "model",
        "phase",
        "what it is",
        "sha256",
        "source ref",
        "source path",
        "commit",
        "author",
        "date",
    ]
    body = []
    for name, w in sweeps.WORKLOADS.items():
        s = sources[w["elf"]]
        body.append(
            [
                name,
                w["elf"],
                w["model"],
                w["phase"],
                w["note"],
                s["sha256"],
                s["source_ref"],
                s["source_path"],
                s["commit"],
                s["author"],
                s["date"],
            ]
        )
    table(
        ws,
        header,
        body,
        {
            "workload": 30,
            "elf": 44,
            "model": 44,
            "what it is": 60,
            "source path": 60,
        },
    )

    ws = wb.create_sheet("Simulators & knobs")
    builds = [
        ["base", "b9dc6b6", "", "all rows unless noted"],
        [
            "basefifo",
            "b9dc6b6",
            "patches/weight_stream.patch",
            "flash_fifo ELFs",
        ],
        [
            "duallink",
            "06bcf53",
            "patches/duallink_sim10.patch",
            "link-study (dual-link) ELFs",
        ],
        [
            "lsuv3",
            "9915cba",
            "",
            "LsuV3 rows and their v2-in-lsuv3-build references",
        ],
    ]
    table(
        ws,
        ["simulator", "commit", "patch", "used for"],
        builds,
        {"patch": 32, "used for": 50},
    )
    at = len(builds) + 3
    knobs = [[n, p, str(v)] for n, (p, v) in sweeps.KNOBS.items()]
    knobs += [
        [n, f"{p}[{i}]", str(d[i])] for n, (p, i, d) in sweeps.LISTS.items()
    ]
    table(
        ws,
        ["knob", "reef_perf parameter", "M3 value"],
        knobs,
        {"knob": 22, "reef_perf parameter": 60},
        at=at,
    )
    at += len(knobs) + 3
    defs = [[n, json.dumps(v)] for n, v in sweeps.LSU_DEFS.items()]
    table(
        ws,
        ["LSU definition", "settings changed from M3"],
        defs,
        {"LSU definition": 24},
        at=at,
    )
    at += len(defs) + 3
    table(
        ws,
        ["memory profile", "settings"],
        [[n, json.dumps(v)] for n, v in sweeps.PROFILES.items()],
        at=at,
    )
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 60

    ws = wb.create_sheet("Not reproduced")
    missing = list(csv.reader((HERE / "not_reproduced.csv").open()))
    table(
        ws,
        missing[0],
        missing[1:],
        {missing[0][0]: 60, missing[0][1]: 20, missing[0][2]: 90},
    )
    return wb


def main() -> None:
    """Writes both output files."""
    runs = sweeps.build_runs()
    results = {}
    for run in runs:
        path = HERE / "results" / f"{run['id']}.json"
        if not path.exists():
            raise SystemExit(
                f"run {run['id']} has no result; run run_sweep.py first"
            )
        results[run["id"]] = json.loads(path.read_text())
    for source in json.loads((HERE / "elfs/sources.json").read_text()):
        actual = hashlib.sha256(
            (HERE / source["file"]).read_bytes()
        ).hexdigest()
        if actual != source["sha256"]:
            raise SystemExit(
                f"{source['file']} does not match its recorded sha256"
            )

    checks = slide_checks.check_rows(
        {i: r["data"] for i, r in results.items() if r["status"] == "ok"}
    )
    rows = make_rows(runs, results)
    with (HERE / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, columns(rows), extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    lat = analysis.Latencies(
        {
            i: r["data"]["roi_cycles"]
            for i, r in results.items()
            if r["status"] == "ok"
        }
    )
    for name, (header, body) in {
        "design_space.csv": analysis.design_space(lat),
        "one_setting.csv": analysis.one_setting(lat),
    }.items():
        with (HERE / name).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(body)
    workbook(rows, checks, lat).save(HERE / "reef_handoff_results.xlsx")
    status = [c["status"] for c in checks]
    failed = sum(r["status"] != "ok" for r in rows)
    print(f"{len(rows)} rows, {failed} failed runs")
    print("slide checks:", {s: status.count(s) for s in set(status)})


if __name__ == "__main__":
    main()
