"""Every run in the handoff spreadsheet: settings, workloads and sweep groups.

A run is (simulator build, ELF, config files, parameter overrides). Settings are
named by short names (KNOBS); run_sweep.py turns them into reef_perf -p options.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOCK_HZ = 50_000_000

FRONT = "top.frontend.params."
DISP = "top.core.dispatch.params."
SCAL = "top.core.scalar_exec.params."
LSU = "top.core.lsu.params."
ROB = "top.core.rob.params."
VEC = "top.vector.params."
MTX = "top.matrix.params."
MEM = "top.memory.params."

# short name: (parameter path, M3 value)
KNOBS = {
    "predictor": (FRONT + "predictor", "btfn"),
    "fetch_width": (FRONT + "fetch_width", 4),
    "fetch_interval": (FRONT + "fetch_interval", 2),
    "ibuf_entries": (FRONT + "ibuf_entries", 8),
    "scalar_dispatch": (DISP + "dispatch_width", 4),
    "scalar_alu": (SCAL + "alu_count", 4),
    "rob": (ROB + "rob_entries", 8),
    "retire": (ROB + "retire_width", 8),
    "lsu_queue": (LSU + "lsu_queue_entries", 4),
    "lsu_load_cost": (LSU + "lsu_vector_load_reg_overhead", 3),
    "lsu_store_cost": (LSU + "lsu_vector_store_reg_overhead", 2),
    "lsu_switch": (LSU + "lsu_vector_switch_cycles", 1),
    "lsu_scalar_occ": (LSU + "lsu_scalar_occupancy_overhead", 3),
    "lsu_scalar_lat": (LSU + "lsu_scalar_latency_overhead", 3),
    "lsu_v3": (LSU + "lsu_v3", False),
    "lsu_v3_slots": (LSU + "lsu_v3_slots", 1),
    "lsu_v3_bus_bytes": (LSU + "lsu_v3_bus_bytes", 16),
    "vec_cq": (VEC + "vec_queue_entries", 8),
    "vec_lcq": (VEC + "vec_legal_queue_entries", 8),
    "vec_uop_queue": (VEC + "vec_uop_queue_entries", 16),
    "vec_decode": (VEC + "vec_de2_uop_width", 6),
    "vec_dispatch": (VEC + "vec_dispatch_width", 3),
    "vec_retire": (VEC + "vec_retire_width", 4),
    "vec_rob": (VEC + "vec_rob_entries", 8),
    "vec_lsu_fifo": (VEC + "vec_lsu_station_entries", 4),
    "mtx_rows": (MTX + "mtx_pe_rows", 8),
    "mtx_cols": (MTX + "mtx_pe_cols", 8),
    "mtx_stream_b": (MTX + "mtx_stream_b", False),
    "flash_bw": (MEM + "ext_mem_bytes_per_cycle", 2),
    "flash_latency": (MEM + "ext_mem_latency", 68),
    "flash_burst": (MEM + "ext_mem_max_burst_bytes", 0),
    "psram_bw": (MEM + "ext_ram_bytes_per_cycle", 1),
    "psram_latency": (MEM + "ext_ram_latency", 30),
    "psram_write_latency": (MEM + "ext_ram_write_latency", 16),
    "psram_burst": (MEM + "ext_ram_max_burst_bytes", 100),
    "psram_mb": (MEM + "ext_ram_mb", 8),
    "dma_setup": (MEM + "dma_setup_cycles", 20),
    "dma_queue": (MEM + "dma_queue_depth", 0),
    "dma_channels": (MEM + "dma_channels", 1),
    "dtcm_port_bytes": (MEM + "dtcm_line_bytes", 16),
    "host_boot": (MEM + "host_boot", True),
}
# Elements of list parameters: short name: (path, index, default list)
LISTS = {
    "vec_alus": (VEC + "vec_pool_counts", 0, [2, 2, 1, 1, 2, 1, 1]),
    "vec_macs": (VEC + "vec_pool_counts", 1, [2, 2, 1, 1, 2, 1, 1]),
    "vec_alu_fifo": (VEC + "vec_station_entries", 0, [8, 8, 4, 8, 4]),
    "vec_mac_fifo": (VEC + "vec_station_entries", 1, [8, 8, 4, 8, 4]),
    "vec_div_fifo": (VEC + "vec_station_entries", 2, [8, 8, 4, 8, 4]),
    "vec_fma_fifo": (VEC + "vec_station_entries", 3, [8, 8, 4, 8, 4]),
    "vec_perm_fifo": (VEC + "vec_station_entries", 4, [8, 8, 4, 8, 4]),
}

# ---- Memory profiles and LSU definitions -----------------------------------

PROFILES = {
    # reef-perf b9dc6b6 memory overlays: what the deck's frontend, backend and
    # 5.8M numbers use.
    "default": {"flash_latency": 68, "psram_latency": 30, "psram_burst": 100},
    # Datasheet values: what the deck's memory section uses.
    "datasheet": {"flash_latency": 18, "psram_latency": 28, "psram_burst": 372},
    # Kernel benchmarks: TCMs only, no external memory, no matrix engine.
    "tcm-only": {},
}

LSU_DEFS = {
    "v2": {},
    # LSU v2 in the lsuv3 build: the reference for that build's rows
    # (9915cba has other M3 fixes too).
    "v2-in-lsuv3-build": {},
    # Deck backend section: only the vector-load overhead drops, 3 to 1.
    "v2.5-load-only": {"lsu_load_cost": 1},
    # studies/link-study-100-50/lsu25/lsu25.yaml (deck memory section).
    "v2.5-linkstudy": {
        "lsu_load_cost": 1,
        "lsu_store_cost": 1,
        "lsu_switch": 0,
        "lsu_scalar_occ": 1,
    },
    # "v3" in studies/link-study-100-50/dual-link/run.sh: an LsuV2 overlay.
    "v3-overlay-duallink": {
        "lsu_load_cost": 0,
        "lsu_store_cost": 0,
        "lsu_switch": 2,
    },
    # The real LsuV3 model, only in the lsuv3 build (9915cba).
    "lsuv3-1slot": {"lsu_v3": True, "lsu_v3_slots": 1},
    "lsuv3-2slot": {"lsu_v3": True, "lsu_v3_slots": 2},
}

# ---- Workloads -------------------------------------------------------------

M7 = "7M (config #92: 512 hidden, 1 layer, MLP 2048, vocab 8192)"
M58 = "5.8M (config #16: 256 hidden, 6 layers, MLP 1024, vocab 4096)"


def workload(
    elf: str,
    model: str,
    phase: str,
    note: str,
    tokens: int = 1,
    **extra: object,
) -> dict:
    """One ELF and what it runs."""
    return {
        "elf": "elfs/" + elf,
        "model": model,
        "phase": phase,
        "note": note,
        "tokens": tokens,
        **extra,
    }


WORKLOADS = {
    "7m-decode200": workload(
        "7m/baseline_decode_p200.elf", M7, "decode", "int4 baseline, token 200"
    ),
    "7m-prefill16": workload(
        "7m/baseline_prefill_16.elf",
        M7,
        "prefill",
        "int4 baseline, 16-token prompt",
        16,
    ),
    "5.8m-matrix": workload(
        "5p8m/baseline.elf", M58, "decode", "int4 baseline, token 200"
    ),
    "5.8m-nomatrix": workload(
        "5p8m/no_matrix_engine.elf",
        M58,
        "decode",
        "every MAC on the vector unit",
    ),
}
CORE = list(WORKLOADS)

for _v, _note in {
    "dtcm64": "64 KB DTCM firmware",
    "dynamic": "dynamic quantization",
    "per_channel": "per-channel quantization",
    "w8a8kv8": "int8 weights, activations and KV",
    "flash_fifo": "weights streamed from flash into a matrix-engine FIFO",
}.items():
    for _phase, _file, _tok in (
        ("decode", "decode_p200", 1),
        ("prefill", "prefill_16", 16),
    ):
        if _v == "dynamic" and _phase == "prefill":
            continue
        _extra = {}
        if _v == "dtcm64":
            _extra = {"highmem": True}
        if _v == "flash_fifo":
            _extra = {"build": "basefifo", "params": {"mtx_stream_b": True}}
        WORKLOADS[f"7m-{_v}-{_phase}"] = workload(
            f"7m/{_v}_{_file}.elf", M7, _phase, _note, _tok, **_extra
        )

for _v, _note in {
    "no_int4": "int8 weights and KV",
    "native_int4_lane": "native int4 matrix lane (timing model only)",
    "int8_kv_cache": "int8 KV cache",
    "no_dma": "no DMA: core copies flash and PSRAM",
    "no_matrix_engine+no_dma": "no matrix engine and no DMA",
    "no_int4+no_matrix_engine": "int8, MACs on the vector unit",
    "native_int4_lane+int8_kv_cache": "native int4 lane, int8 KV (timing only)",
}.items():
    WORKLOADS[f"5.8m-{_v}"] = workload(f"5p8m/{_v}.elf", M58, "decode", _note)

for _v, _model, _note in (
    (
        "256x6_mlp512",
        "256 hidden, 6 layers, MLP 512, vocab 4096",
        "config #16 with MLP 512",
    ),
    (
        "256x8_mlp512",
        "256 hidden, 8 layers, MLP 512, vocab 4096",
        "8 layers, MLP 512",
    ),
    (
        "192x8_mlp768",
        "192 hidden, 8 layers, 12 heads, MLP 768",
        "narrower, deeper",
    ),
    (
        "256x6_vocab2k",
        "256 hidden, 6 layers, MLP 1024, vocab 2048",
        "config #16 with a 2k vocab",
    ),
    ("cfg16_lowrank64", "config #16, rank-64 linears", "low rank"),
):
    WORKLOADS[f"shape-{_v}"] = workload(
        f"shapes/{_v}.elf", _model, "decode", _note + " (untrained shape)"
    )
SHAPES = [w for w in WORKLOADS if w.startswith("shape-")]

DUAL = []
for _fw, _pos in [
    (f, p) for f in ("flash", "dual") for p in (17, 100, 200, 255)
] + [
    ("dual256", 200),
    ("dual304", 200),
    ("dual368", 200),
]:
    _name = f"7m-link-{_fw}-decode{_pos}"
    DUAL.append(_name)
    WORKLOADS[_name] = workload(
        f"duallink/{_fw}_p{_pos}.elf",
        M7,
        "decode",
        "link study, clang build, "
        + ("flash only" if _fw == "flash" else f"dual-link weights ({_fw})")
        + f", token {_pos}",
        build="duallink",
        dual=_fw != "flash",
    )

KERNELS = []
KERNEL_NAMES = (
    "activation_int8",
    "attention",
    "attention_int8",
    "embedding_int8",
    "layernorm",
    "layernorm_int8",
    "linear_int8",
    "mlp_int8",
)
for _k in KERNEL_NAMES:
    KERNELS.append(f"kernel-{_k}")
    WORKLOADS[f"kernel-{_k}"] = workload(
        f"kernels/{_k}.elf",
        "single kernel",
        "kernel",
        "M3 kernel benchmark",
        kernel=True,
    )

# ---- Runs ------------------------------------------------------------------

M3_CONFIGS = [
    "machines/m3.yaml",
    "machines/m3_vme.yaml",
    "matrix/coral_vme.yaml",
    "memory/xspi_dtr.yaml",
    "memory/psram_kv.yaml",
]

runs: dict[str, dict] = {}
_elf_sha: dict[str, str] = {}


def sha(path: str) -> str:
    """sha256 of a file under this directory."""
    if path not in _elf_sha:
        _elf_sha[path] = hashlib.sha256((HERE / path).read_bytes()).hexdigest()
    return _elf_sha[path]


def make_id(
    build: str, elf_sha: str, configs: list, settings: dict, flags: list
) -> str:
    """Keys a run on its effective configuration.

    A setting written out at its M3 value is the same run as one left out.
    """
    preset = len(configs) > len(
        M3_CONFIGS
    )  # an array preset changes the matrix defaults
    defaults = {n: v for n, (_, v) in KNOBS.items()} | {
        n: d[i] for n, (_, i, d) in LISTS.items()
    }
    changed = sorted(
        (n, v)
        for n, v in settings.items()
        if v != defaults[n] or (preset and n.startswith("mtx_"))
    )
    key = json.dumps([build, elf_sha, configs, changed, flags])
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def add(
    group: str,
    wl: str,
    lsu: str = "v2",
    profile: str = "default",
    over: dict | None = None,
    name: str = "",
    matrix: str | None = None,
) -> None:
    """Registers one run. A repeat of an earlier run only adds its group."""
    w = WORKLOADS[wl]
    build = w.get("build", "base")
    if "lsuv3" in lsu:
        if build != "base":
            return
        build = "lsuv3"
    if w.get("kernel"):
        profile, configs, settings = "tcm-only", ["machines/m3.yaml"], {}
    else:
        configs = list(M3_CONFIGS)
        if matrix:
            configs.append(f"matrix/{matrix}.yaml")
        settings = {
            "psram_bw": 1,
            "host_boot": True,
            "flash_bw": 2,
            **PROFILES[profile],
        }
        if build == "duallink":
            settings.update(psram_mb=32, dma_channels=2 if w.get("dual") else 1)
    settings.update(LSU_DEFS[lsu])
    settings.update(w.get("params", {}))
    settings.update(over or {})
    flags = [] if w.get("kernel") else ["--ext-mem-mb", "160"]
    if w.get("highmem"):
        flags.append("--highmem")
    run_id = make_id(build, sha(w["elf"]), configs, settings, flags)
    if run_id in runs:
        if group not in runs[run_id]["groups"]:
            runs[run_id]["groups"].append(group)
        if name and name not in runs[run_id]["name"].split("; "):
            runs[run_id]["name"] = "; ".join(
                filter(None, [runs[run_id]["name"], name])
            )
        return
    runs[run_id] = dict(
        id=run_id,
        groups=[group],
        name=name,
        workload=wl,
        build=build,
        lsu=lsu,
        profile=profile,
        configs=configs,
        settings=settings,
        flags=flags,
    )


def lists_to_paths(settings: dict) -> dict:
    """Short names to {parameter path: value}, merging list elements."""
    out: dict = {}
    for name, value in settings.items():
        if name in LISTS:
            path, index, default = LISTS[name]
            out.setdefault(path, list(default))[index] = value
        else:
            out[KNOBS[name][0]] = value
    return out


# Frontend cuts one step below M3 (deck slide 7).
FE_ONE_STEP = {
    "predictor": "none",
    "fetch_width": 2,
    "ibuf_entries": 4,
    "fetch_interval": 3,
}
# Vector engine sizes (deck slides 57-61).
_HALF = {
    "vec_decode": 4,
    "vec_dispatch": 2,
    "vec_retire": 2,
    "vec_cq": 4,
    "vec_lcq": 4,
    "vec_uop_queue": 8,
    "vec_alu_fifo": 4,
    "vec_mac_fifo": 4,
    "vec_div_fifo": 2,
    "vec_fma_fifo": 2,
    "vec_perm_fifo": 2,
    "vec_lsu_fifo": 2,
}
_SMALL = {
    **_HALF,
    "vec_decode": 2,
    "vec_uop_queue": 4,
    "vec_mac_fifo": 2,
    "vec_macs": 1,
}
VECTOR_SIZES = {
    "vec-half": _HALF,
    "vec-half-1mac": {**_HALF, "vec_macs": 1},
    "vec-small": _SMALL,
    "vec-too-far": {**_SMALL, "vec_alus": 1, "vec_rob": 4},
}
VECTOR_CUTS = {
    "widths4/2/2": {"vec_decode": 4, "vec_dispatch": 2, "vec_retire": 2},
    "queues-halved": {"vec_cq": 4, "vec_lcq": 4, "vec_uop_queue": 8},
    "fifos-halved": {k: v for k, v in _HALF.items() if k.endswith("_fifo")},
    "1mac": {"vec_macs": 1},
}
VECTOR_PARTS = {
    "vec_decode": [1, 2, 3, 4, 6],
    "vec_dispatch": [1, 2, 3],
    "vec_retire": [1, 2, 3, 4],
    "vec_rob": [2, 4, 6, 8, 16],
    "vec_cq": [2, 4, 8],
    "vec_lcq": [2, 4, 8],
    "vec_uop_queue": [4, 6, 8, 12, 16],
    "vec_alu_fifo": [1, 2, 4, 8],
    "vec_mac_fifo": [1, 2, 4, 8],
    "vec_lsu_fifo": [1, 2, 4],
    "vec_alus": [1, 2, 4],
    "vec_macs": [1, 2, 4],
}
ROBS = [8, 16, 32]
MAIN_LSUS = ["v2", "v2.5-load-only", "v2.5-linkstudy"]
CORES = {"m3": ("v2", {}), "lsu2.5+rob16": ("v2.5-linkstudy", {"rob": 16})}

# Named configurations: the deck's recommendations one at a time and stacked.
NAMED = {
    "M3 as built": ("v2", {}),
    "ROB 16": ("v2", {"rob": 16}),
    "LSU 2.5 (link study)": ("v2.5-linkstudy", {}),
    "LSU 2.5 (link study) + ROB 16": ("v2.5-linkstudy", {"rob": 16}),
    "frontend 1-step-down": ("v2", FE_ONE_STEP),
    "scalar dispatch 2": ("v2", {"scalar_dispatch": 2}),
    "scalar ALUs 2": ("v2", {"scalar_alu": 2}),
    "retire 4": ("v2", {"retire": 4}),
    "vector half": ("v2", _HALF),
    "vector half + 1 MAC": ("v2", VECTOR_SIZES["vec-half-1mac"]),
    "LSU 2.5 + ROB 16 + vector half": ("v2.5-linkstudy", {"rob": 16, **_HALF}),
    "all recommended cuts": (
        "v2.5-linkstudy",
        {
            "rob": 16,
            **FE_ONE_STEP,
            **_HALF,
            "scalar_dispatch": 2,
            "scalar_alu": 2,
            "retire": 4,
            "lsu_queue": 2,
        },
    ),
}


def _add_memory(wl: str, lsu: str, core: dict, extra: dict) -> None:
    add("memory", wl, lsu, "datasheet", {**core, **extra})


def build_runs() -> list[dict]:
    """Every run in the sweep, without duplicates."""
    runs.clear()
    # Frontend: full factorial on the core workloads.
    for pred, width, ibuf, interval in itertools.product(
        ["btfn", "none"], [4, 2, 1], [8, 4, 2, 1], range(2, 9)
    ):
        fe = {
            "predictor": pred,
            "fetch_width": width,
            "ibuf_entries": ibuf,
            "fetch_interval": interval,
        }
        for wl, rob, lsu in itertools.product(
            CORE, ROBS, ["v2", "v2.5-linkstudy", "v2.5-load-only"]
        ):
            add("frontend", wl, lsu, over={**fe, "rob": rob})
        for wl, (lsu, core) in itertools.product(CORE, CORES.values()):
            add("frontend", wl, lsu, "datasheet", over={**fe, **core})

    # Backend: one setting at a time on each LSU definition and ROB size.
    one_at_a_time = {
        "rob": [4, 8, 16, 32, 64],
        "lsu_queue": [1, 2, 4, 8, 16],
        "retire": [1, 2, 4, 8],
        "scalar_dispatch": [1, 2, 4, 8],
        "scalar_alu": [1, 2, 4],
        "lsu_load_cost": [0, 1, 2, 3],
        "lsu_store_cost": [0, 1, 2],
        "lsu_switch": [0, 1, 2],
        "lsu_scalar_occ": [0, 1, 3],
    }
    for wl, profile in itertools.product(CORE, ["default", "datasheet"]):
        for lsu, rob in itertools.product(["v2", "v2.5-linkstudy"], [8, 16]):
            for knob, values in one_at_a_time.items():
                for value in values:
                    add("backend", wl, lsu, profile, {"rob": rob, knob: value})
        for lsu, rob in itertools.product(LSU_DEFS, [4, 8, 16, 32]):
            add("backend", wl, lsu, profile, {"rob": rob})
        for slots, bus, rob in itertools.product([1, 2], [16, 32], ROBS):
            add(
                "backend",
                wl,
                f"lsuv3-{slots}slot",
                profile,
                {"rob": rob, "lsu_v3_bus_bytes": bus},
            )
        # Deck slide 21-22: load overhead against flash bandwidth.
        for cost, bw in itertools.product([0, 1, 2, 3], [2, 4]):
            add(
                "backend",
                wl,
                "v2",
                profile,
                {"lsu_load_cost": cost, "flash_bw": bw},
            )

    # Memory, on today's core and on LSU 2.5 + ROB 16.
    for wl, (lsu, over) in itertools.product(CORE, CORES.values()):
        mem = functools.partial(_add_memory, wl, lsu, over)

        for flash, psram in itertools.product(
            [0.5, 1, 1.5, 2, 3, 4], [0.25, 0.5, 1, 2]
        ):
            chips_burst = {0.25: 93, 0.5: 186, 1: 372, 2: 372}[psram]
            mem(
                {
                    "flash_bw": flash,
                    "psram_bw": psram,
                    "psram_burst": chips_burst,
                }
            )
        for flash, burst in itertools.product(
            [0.5, 1, 1.5, 2, 3, 4], [16, 64, 256, 0]
        ):
            mem({"flash_bw": flash, "flash_burst": burst})
        for depth in [1, 2, 4, 0]:
            mem({"dma_queue": depth})
        for setup in [0, 20, 50, 100]:
            mem({"dma_setup": setup})
        for port in [8, 16, 32]:
            mem({"dtcm_port_bytes": port})
        for latency in [18, 24, 68]:
            mem({"flash_latency": latency})
        for burst in [93, 170, 372]:
            mem({"psram_burst": burst})

    # Vector engine: parts alone, the 2^4 cuts and the named sizes on 9 cores.
    for wl, rob, lsu in itertools.product(CORE, ROBS, MAIN_LSUS):
        core = {"rob": rob}
        add("vector", wl, lsu, over=core)
        for n in range(1, len(VECTOR_CUTS) + 1):
            for combo in itertools.combinations(VECTOR_CUTS, n):
                merged = {
                    k: v for c in combo for k, v in VECTOR_CUTS[c].items()
                }
                add(
                    "vector",
                    wl,
                    lsu,
                    over={**core, **merged},
                    name="cuts: " + " + ".join(combo),
                )
        for size, over in VECTOR_SIZES.items():
            add("vector", wl, lsu, over={**core, **over}, name=size)
    for wl, (lsu, over) in itertools.product(
        CORE, [("v2", {}), ("v2.5-linkstudy", {"rob": 16})]
    ):
        for knob, values in VECTOR_PARTS.items():
            for value in values:
                add("vector", wl, lsu, over={**over, knob: value})

    for wl, rob, lsu in itertools.product(
        CORE,
        ROBS,
        [
            "v3-overlay-duallink",
            "v2-in-lsuv3-build",
            "lsuv3-1slot",
            "lsuv3-2slot",
        ],
    ):
        add("vector", wl, lsu, over={"rob": rob})
        for size, over in VECTOR_SIZES.items():
            add("vector", wl, lsu, over={"rob": rob, **over}, name=size)

    # Matrix engine size and array type (timing only; same firmware).
    matrix_workloads = [w for w in CORE if "nomatrix" not in w]
    for wl, rob, lsu, profile in itertools.product(
        matrix_workloads, ROBS, MAIN_LSUS, ["default", "datasheet"]
    ):
        # Coral sizes by PE count. The deck names them by tile:
        # "16x16" = 64 PEs, "8x8" = 32 PEs.
        # "4x4" (16 PEs) is below what the coral mapping models.
        for rows, cols, label in [
            (8, 16, "128 PEs"),
            (8, 8, "64 PEs (deck 16x16)"),
            (8, 4, "32 PEs (deck 8x8)"),
        ]:
            add(
                "matrix",
                wl,
                lsu,
                profile,
                {"rob": rob, "mtx_rows": rows, "mtx_cols": cols},
                name=f"coral {label}",
            )
        for preset in ["os_systolic_16x16", "ws_systolic_16x16", "tree_8x8"]:
            add(
                "matrix",
                wl,
                lsu,
                profile,
                {"rob": rob},
                name=preset,
                matrix=preset,
            )

    for wl in WORKLOADS:
        if wl in DUAL:
            continue
        for (label, (lsu, over)), profile in itertools.product(
            NAMED.items(), ["default", "datasheet"]
        ):
            add("named", wl, lsu, profile, over, name=label)

    # Every other ELF on a spread of hardware settings.
    others = [
        w
        for w in WORKLOADS
        if w not in CORE and w not in DUAL and w not in KERNELS
    ]
    for wl, profile in itertools.product(others, ["default", "datasheet"]):
        for lsu, rob in itertools.product(
            [
                "v2",
                "v2.5-load-only",
                "v2.5-linkstudy",
                "v2-in-lsuv3-build",
                "lsuv3-1slot",
                "lsuv3-2slot",
            ],
            ROBS,
        ):
            add("other-workloads", wl, lsu, profile, {"rob": rob})
        for (lsu, over), flash in itertools.product(
            CORES.values(), [0.5, 1, 1.5, 3, 4]
        ):
            add(
                "other-workloads", wl, lsu, profile, {**over, "flash_bw": flash}
            )

    for wl, lsu, rob in itertools.product(
        DUAL,
        ["v2", "v2.5-load-only", "v2.5-linkstudy", "v3-overlay-duallink"],
        ROBS,
    ):
        add("dual-link", wl, lsu, "datasheet", {"rob": rob})
        if WORKLOADS[wl]["dual"]:
            add(
                "dual-link",
                wl,
                lsu,
                "datasheet",
                {"rob": rob, "dma_channels": 1},
            )
    for wl, (lsu, over), flash in itertools.product(
        DUAL, CORES.values(), [1, 1.5, 3, 4]
    ):
        add("dual-link", wl, lsu, "datasheet", {**over, "flash_bw": flash})

    for wl, lsu, rob in itertools.product(
        KERNELS, ["v2", "v2.5-load-only", "v2.5-linkstudy"], [4, *ROBS]
    ):
        add("kernels", wl, lsu, over={"rob": rob})
    for wl in KERNELS:
        for size, over in VECTOR_SIZES.items():
            add("kernels", wl, over=over, name=size)
    return list(runs.values())
