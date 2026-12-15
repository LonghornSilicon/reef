#!/usr/bin/env python3
"""Runs the config #92 int4 firmware on reef-perf with hardware parameters you pick.

    run.py                                   # M3 target, decode and prefill
    run.py --set flash_bw=4 --set lsu_load_cost=1
    run.py --set vec_scale=4                 # 4x vector engine (bundle)
    run.py --set dtcm_kb=64                  # picks the dtcm64 firmware
    run.py --sweep flash_bw=1,2,4,8 --workload decode
    run.py --list                            # every parameter and its default

Parameters are short names from params.json, or full reef-perf paths
(--set top.memory.params.dtcm_latency=2). Hardware parameters become a reef-perf
config overlay; firmware parameters (dtcm_kb, matrix) pick the ELF variant.
Every value is checked against the config reef-perf reports it used.

reef-perf: set REEF_PERF_DIR to a reef-perf checkout built at the commit in
manifest.json (binary in build/bin/reef_perf). It runs in Docker image
$REEF_PERF_IMAGE (default joshv-reef:latest); set REEF_PERF_NATIVE=1 to run the
binary directly (Linux, built outside Docker).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DSE = Path(__file__).resolve().parent
ENGINE = DSE.parent.parent
ELFS = DSE / "elfs"
RUNS = ENGINE / "build" / "dse_runs"
CLOCK_MHZ = 50

# Units whose busy share the report shows, as (JSON pool name, label).
UNITS = [
    ("ext_mem_link", "flash"),
    ("ext_ram_link", "psram"),
    ("lsu", "lsu"),
    ("dtcm", "dtcm"),
    ("alu", "vec_alu"),
    ("mul", "vec_mul"),
    ("permute_reduce", "vec_permute"),
    ("matrix_array", "matrix"),
]


def load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


MANIFEST = load(DSE / "manifest.json")
PARAMS = load(DSE / "params.json")


# ---- Settings --------------------------------------------------------------


def parse_value(text: str) -> Any:
    """Parses a command-line or reef-perf config value."""
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    if text.startswith("[") and text.endswith("]"):
        return [parse_value(x) for x in text[1:-1].split(",") if x.strip()]
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    if text.startswith("0x"):
        return int(text, 16)
    return text


def expand(settings: list[str]) -> dict[str, Any]:
    """Turns NAME=VALUE strings into {short name or path: value}, bundles expanded."""
    out: dict[str, Any] = {}
    bundles = PARAMS["bundles"]
    for item in settings:
        if "=" not in item:
            sys.exit(f"error: --set {item!r}: expected NAME=VALUE")
        name, text = item.split("=", 1)
        name = name.strip()
        value = parse_value(text)
        if name in bundles:
            for member in bundles[name]["scales"]:
                out[member] = PARAMS["params"][member]["default"] * value
        elif name in PARAMS["params"] or name.startswith("top."):
            out[name] = value
        else:
            close = [p for p in PARAMS["params"] if name in p or p in name]
            hint = f" (did you mean {', '.join(close)}?)" if close else ""
            sys.exit(f"error: unknown parameter {name!r}{hint}; run.py --list shows them")
    return out


def pick_variant(settings: dict[str, Any]) -> str:
    """Chooses the firmware variant from the firmware parameters."""
    dtcm_kb = settings.get("dtcm_kb", PARAMS["params"]["dtcm_kb"]["default"])
    matrix = str(settings.get("matrix", "on"))
    if matrix not in ("on", "off"):
        sys.exit("error: matrix must be on or off")
    fits = [
        (v["min_dtcm_kb"], name)
        for name, v in MANIFEST["variants"].items()
        if v["matrix"] == matrix and v["min_dtcm_kb"] <= dtcm_kb
    ]
    if not fits:
        have = ", ".join(
            f"{n} (matrix {v['matrix']}, >= {v['min_dtcm_kb']} KB)"
            for n, v in MANIFEST["variants"].items()
        )
        sys.exit(f"error: no firmware for matrix={matrix}, dtcm_kb={dtcm_kb}; built: {have}")
    return max(fits)[1]  # the variant that uses the most of the DTCM


def overlay(settings: dict[str, Any]) -> dict[str, Any]:
    """Maps hardware settings to {reef-perf path: value}, list parameters merged."""
    paths: dict[str, Any] = {}
    for name, value in settings.items():
        if name.startswith("top."):
            paths[name] = value
            continue
        spec = PARAMS["params"][name]
        if spec.get("firmware"):
            continue
        if "index" in spec:
            base = paths.get(spec["path"]) or list(MANIFEST["list_defaults"][spec["path"]])
            base[spec["index"]] = value
            paths[spec["path"]] = base
        else:
            paths[spec["path"]] = value
    return paths


def nested(paths: dict[str, Any]) -> dict:
    tree: dict = {}
    for path, value in paths.items():
        node = tree
        *parents, leaf = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return tree


# ---- Work per kernel and floors -------------------------------------------


def linear_bytes(in_dim: int, out_dim: int) -> int:
    """Packed int4 weights of one linear plus its int32 bias trailers."""
    return out_dim // 64 * (in_dim * 32 + 256)


def kernel_sequence(workload: str, variant: str) -> list[tuple[str, int, int, int]]:
    """(kernel, tokens, start_pos, layer) for each mcycle interval, in main.cc order."""
    m = MANIFEST["model"]
    w = MANIFEST["workloads"][workload]
    layer_kernels = ["ln1", "qkv", "attention", "attn_out", "ln2", "fc1", "fc2"]
    seq = []
    if workload == "decode":
        blocks = [(w["start_pos"], 1)]
    else:
        size = MANIFEST["variants"][variant]["block_tokens"]
        blocks = [(s, min(size, w["prompt"] - s)) for s in range(0, w["prompt"], size)]
    for start, tokens in blocks:
        seq.append(("embed", tokens, start, 0))
        for layer in range(m["layers"]):
            seq += [(k, tokens, start, layer) for k in layer_kernels]
    seq += [("ln_f", 1, 0, 0), ("lm_head", 1, 0, 0)]
    return seq


def kernel_work(kernel: str, tokens: int, start: int, layer: int) -> dict[str, int]:
    """Bytes over the flash and PSRAM links and int8 MACs for one kernel call."""
    m = MANIFEST["model"]
    h, mlp, heads, hd = m["hidden"], m["mlp"], m["heads"], m["head_dim"]
    flash = psram = macs = 0
    if kernel == "embed":
        flash = tokens * 2 * (h // 2)
    elif kernel in ("ln1", "ln2", "ln_f"):
        flash = h  # gamma | beta, packed
    elif kernel == "qkv":
        flash, macs = 3 * linear_bytes(h, h), 3 * h * h * tokens
    elif kernel == "attn_out":
        flash, macs = linear_bytes(h, h), h * h * tokens
    elif kernel == "fc1":
        flash, macs = linear_bytes(h, mlp), h * mlp * tokens
    elif kernel == "fc2":
        flash, macs = linear_bytes(mlp, h), mlp * h * tokens
    elif kernel == "lm_head":
        flash, macs = linear_bytes(h, m["vocab_padded"]), h * m["vocab_padded"]
    elif kernel == "attention":
        local, window = layer % 2 == 1, m["local_window"]
        first = (start + 1 - window) >> 4 if local and start + 1 > window else 0
        blocks = (start >> 4) + 1 - first
        packed = 16 * hd // 2  # one packed 16-position K or V block
        psram = heads * 2 * packed * (blocks + 1)  # read K, V; write back the newest block
        keys = sum(min(p + 1, window) if local else p + 1 for p in range(start, start + tokens))
        macs = 2 * heads * hd * keys  # q.K and P.V
    return {"flash": flash, "psram": psram, "macs": macs}


# ---- reef-perf -------------------------------------------------------------


def reef_perf_dir() -> Path:
    path = os.environ.get("REEF_PERF_DIR")
    if not path:
        sys.exit(
            "error: set REEF_PERF_DIR to a reef-perf checkout built at commit "
            f"{MANIFEST['reef_perf']['commit']} (see README.md)"
        )
    root = Path(path).resolve()
    if not (root / "build/bin/reef_perf").exists():
        sys.exit(f"error: {root}/build/bin/reef_perf not found; build reef-perf first (README.md)")
    return root


def check_commit(root: Path) -> None:
    want = MANIFEST["reef_perf"]["commit"]
    try:
        have = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        print(f"warning: cannot tell which commit {root} is; the ELFs were measured at {want}")
        return
    if not have.startswith(want):
        print(f"warning: reef-perf is at {have[:9]}, the ELFs were measured at {want}")


def parse_final_config(path: Path) -> dict[str, Any]:
    """Reads reef-perf's --write-final-config YAML into {dotted path: value}."""
    values: dict[str, Any] = {}
    stack: list[tuple[int, str]] = []
    for line in path.read_text().splitlines():
        match = re.match(r"^(\s*)([A-Za-z0-9_]+):\s*([^#]*?)\s*(#.*)?$", line)
        if not match:
            continue
        indent, key, value = len(match[1]), match[2], match[3]
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if value == "":
            stack.append((indent, key))
        else:
            values[".".join([k for _, k in stack] + [key])] = parse_value(value)
    return values


def run_reef_perf(variant: str, workload: str, paths: dict[str, Any], fresh: bool) -> Path:
    """Runs one ELF with the overlay; returns the run directory (cached by inputs)."""
    v = MANIFEST["variants"][variant]
    elf = ELFS / variant / MANIFEST["workloads"][workload]["elf"]
    if not elf.exists():
        sys.exit(f"error: {elf} missing; run build_elfs.sh")
    digest = hashlib.sha256(
        elf.read_bytes() + json.dumps(paths, sort_keys=True).encode()
    ).hexdigest()[:12]
    out = RUNS / f"{variant}-{workload}-{digest}"
    if not fresh and (out / "reef_perf.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlay.yaml").write_text(json.dumps(nested(paths), indent=2) + "\n" if paths else "{}\n")

    root = reef_perf_dir()
    native = os.environ.get("REEF_PERF_NATIVE") == "1"
    rp, dse, o = (root, DSE, out) if native else (Path("/rp"), Path("/dse"), Path("/o"))
    configs = [rp / c for c in MANIFEST["reef_perf"]["configs"]]
    configs += [dse / c for c in MANIFEST["reef_perf"]["dse_configs"]]
    if paths:
        configs.append(o / "overlay.yaml")
    cmd = [str(rp / "build/bin/reef_perf"), "--elf", str(dse / elf.relative_to(DSE))]
    for c in configs:
        cmd += ["-c", str(c)]
    cmd += ["--ext-mem-mb", str(MANIFEST["reef_perf"]["ext_mem_mb"])]
    if v["highmem"]:
        cmd.append("--highmem")
    cmd += ["--write-final-config", str(o / "final.yaml"), "--json", str(o / "reef_perf.json")]
    if not native:
        image = os.environ.get("REEF_PERF_IMAGE", "joshv-reef:latest")
        cmd = [
            "docker", "run", "--rm",
            "-v", f"{root}:/rp:ro", "-v", f"{DSE}:/dse:ro", "-v", f"{out}:/o",
            image, *cmd,
        ]  # fmt: skip
    (out / "command.txt").write_text(" ".join(cmd) + "\n")
    with open(out / "reef_perf.log", "w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not (out / "reef_perf.json").exists():
        (out / "reef_perf.json").unlink(missing_ok=True)
        tail = (out / "reef_perf.log").read_text().splitlines()[-15:]
        sys.exit(f"error: reef-perf failed ({out}/reef_perf.log):\n" + "\n".join(tail))
    return out


# ---- Results ---------------------------------------------------------------


def analyze(variant: str, workload: str, out: Path, paths: dict[str, Any]) -> dict:
    data = load(out / "reef_perf.json")
    final = parse_final_config(out / "final.yaml")
    for path, want in paths.items():
        have = final.get(path)
        if have is None:
            sys.exit(f"error: reef-perf has no parameter {path}")
        if have != want and not (isinstance(want, (int, float)) and have == float(want)):
            sys.exit(f"error: asked for {path}={want}, reef-perf used {have}")

    reads = data["mcycle_reads"]
    seq = kernel_sequence(workload, variant)
    if len(reads) - 1 != len(seq):
        sys.exit(
            f"error: {len(reads) - 1} timed intervals in {out}, expected {len(seq)}; "
            "the firmware's mark() calls and kernel_sequence() disagree"
        )
    flash_bw = final["top.memory.params.ext_mem_bytes_per_cycle"]
    psram_bw = final["top.memory.params.ext_ram_bytes_per_cycle"]
    peak_macs = (
        final["top.matrix.params.mtx_pe_rows"]
        * final["top.matrix.params.mtx_pe_cols"]
        * final["top.matrix.params.mtx_macs_per_pe_int8"]
        if MANIFEST["variants"][variant]["matrix"] == "on"
        else None
    )
    kernels: dict[str, dict] = {}
    for i, (name, tokens, start, layer) in enumerate(seq):
        k = kernels.setdefault(name, {"cycles": 0, "flash": 0, "psram": 0, "macs": 0})
        k["cycles"] += reads[i + 1] - reads[i]
        for key, value in kernel_work(name, tokens, start, layer).items():
            k[key] += value

    def floors(k: dict) -> dict:
        f = {"flash": k["flash"] / flash_bw, "psram": k["psram"] / psram_bw}
        if peak_macs:
            f["compute"] = k["macs"] / peak_macs
        return f

    for k in kernels.values():
        k["floors"] = floors(k)
    total = {key: sum(k[key] for k in kernels.values()) for key in ("cycles", "flash", "psram", "macs")}
    total["floors"] = floors(total)
    run_cycles = data["cycles"] - data.get("boot_cycles", 0)
    pools = data["pools"]
    busy = {
        label: pools[name]["busy_cycles"] / (pools[name]["count"] * run_cycles)
        for name, label in UNITS
        if name in pools
    }
    return {
        "variant": variant,
        "workload": workload,
        "reef_perf_overrides": paths,
        "cycles": data["roi_cycles"],
        "kernels": kernels,
        "total": total,
        "busy": busy,
        "run_dir": str(out),
    }


def limit_text(cycles: int, floors: dict) -> str:
    unit, floor = max(floors.items(), key=lambda kv: kv[1])
    ratio = cycles / floor if floor else float("inf")
    if ratio <= 1.25:
        return f"{unit} floor ({ratio:.2f}x)"
    return f"{ratio:.1f}x over {unit} floor"


def baseline_of(workload: str) -> dict | None:
    return MANIFEST["baselines"].get("baseline", {}).get(workload)


def pct(new: float, old: float | None) -> str:
    return f"{(new - old) / old * 100:+.1f}%" if old else "-"


def report(r: dict) -> None:
    base = baseline_of(r["workload"])
    bk = (base or {}).get("kernels", {})
    print(f"\n{r['workload']}: {MANIFEST['workloads'][r['workload']]['desc']}  [firmware {r['variant']}]")
    print(f"  {'kernel':<10} {'cycles':>11} {'vs M3':>8} {'floor':>11}  limit")
    for name, k in r["kernels"].items():
        floor = max(k["floors"].values())
        print(
            f"  {name:<10} {k['cycles']:>11,} {pct(k['cycles'], bk.get(name)):>8} "
            f"{floor:>11,.0f}  {limit_text(k['cycles'], k['floors'])}"
        )
    c = r["cycles"]
    t = r["total"]
    print(
        f"  {'total':<10} {c:>11,} {pct(c, base and base['cycles']):>8} "
        f"{max(t['floors'].values()):>11,.0f}  {limit_text(c, t['floors'])}"
    )
    ms = c / (CLOCK_MHZ * 1000)
    rate = f", {1000 / ms:.1f} tok/s" if r["workload"] == "decode" else ""
    print(f"  {ms:.1f} ms at {CLOCK_MHZ} MHz{rate}")
    print("  busy: " + "  ".join(f"{u} {b * 100:.0f}%" for u, b in r["busy"].items()))
    top = max(r["busy"].items(), key=lambda kv: kv[1])
    print(f"  busiest unit: {top[0]} ({top[1] * 100:.0f}%)")


def run_point(settings: dict[str, Any], workloads: list[str], fresh: bool, jobs: int) -> list[dict]:
    variant = pick_variant(settings)
    paths = overlay(settings)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_reef_perf, variant, w, paths, fresh) for w in workloads]
        outs = [f.result() for f in futures]
    return [analyze(variant, w, o, paths) for w, o in zip(workloads, outs)]


def record_baseline(fresh: bool, jobs: int) -> None:
    """Measures every variant at the M3 target and writes the results to manifest.json."""
    baselines = {}
    for variant, v in MANIFEST["variants"].items():
        settings = {"dtcm_kb": v["min_dtcm_kb"], "matrix": v["matrix"]}
        for r in run_point(settings, list(MANIFEST["workloads"]), fresh, jobs):
            baselines.setdefault(variant, {})[r["workload"]] = {
                "cycles": r["cycles"],
                "kernels": {n: k["cycles"] for n, k in r["kernels"].items()},
                "elf_sha256": hashlib.sha256(
                    (ELFS / variant / MANIFEST["workloads"][r["workload"]]["elf"]).read_bytes()
                ).hexdigest(),
            }
            print(f"{variant:<10} {r['workload']:<8} {r['cycles']:>12,} cycles")
    MANIFEST["baselines"] = baselines
    (DSE / "manifest.json").write_text(json.dumps(MANIFEST, indent=2) + "\n")
    print("wrote manifest.json")


def list_params() -> None:
    print(f"{'name':<20} {'default':>8}  {'unit':<12} description")
    for name, p in PARAMS["params"].items():
        print(f"{name:<20} {str(p['default']):>8}  {p['unit']:<12} {p['desc']}")
    for name, b in PARAMS["bundles"].items():
        print(f"{name:<20} {'1':>8}  {'x':<12} {b['desc']}")
    print("\nAny reef-perf parameter also works by full path, e.g. top.memory.params.dtcm_latency=2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="hardware parameter")
    ap.add_argument("--sweep", metavar="NAME=V1,V2,...", help="run one point per value (with the --set values)")
    ap.add_argument("--workload", choices=["decode", "prefill", "all"], default="all")
    ap.add_argument("--json", type=Path, help="also write the results here")
    ap.add_argument("--fresh", action="store_true", help="rerun even if a cached result exists")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="reef-perf runs at once")
    ap.add_argument("--list", action="store_true", help="list parameters and exit")
    ap.add_argument("--record-baseline", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.list:
        return list_params()
    root = reef_perf_dir()
    check_commit(root)
    if args.record_baseline:
        return record_baseline(args.fresh, args.jobs)
    workloads = list(MANIFEST["workloads"]) if args.workload == "all" else [args.workload]
    settings = expand(args.set)

    if not args.sweep:
        results = run_point(settings, workloads, args.fresh, args.jobs)
        shown = ", ".join(f"{k}={v}" for k, v in settings.items()) or "M3 target (no changes)"
        print(f"point: {shown}")
        for r in results:
            report(r)
        if args.json:
            args.json.write_text(json.dumps({"settings": settings, "results": results}, indent=2))
        return

    name, _, values = args.sweep.partition("=")
    points = []
    for value in values.split(","):
        point = dict(settings)
        point.update(expand([f"{name}={value}"]))
        points.append((value, point))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs // len(workloads))) as pool:
        futures = [pool.submit(run_point, p, workloads, args.fresh, len(workloads)) for _, p in points]
        rows = [(value, f.result()) for (value, _), f in zip(points, futures)]
    fixed = ", ".join(f"{k}={v}" for k, v in settings.items())
    print(f"sweep {name}" + (f" with {fixed}" if fixed else ""))
    head = f"  {name:>14}"
    for w in workloads:
        head += f" {w + ' cycles':>16} {'vs M3':>8}  {'limit':<26}"
    print(head + " busiest")
    for value, results in rows:
        line = f"  {value:>14}"
        for r in results:
            base = baseline_of(r["workload"])
            line += (
                f" {r['cycles']:>16,} {pct(r['cycles'], base and base['cycles']):>8}  "
                f"{limit_text(r['cycles'], r['total']['floors']):<26}"
            )
        top = max(results[0]["busy"].items(), key=lambda kv: kv[1])
        print(line + f" {top[0]} {top[1] * 100:.0f}%")
    if args.json:
        args.json.write_text(json.dumps([{"value": v, "results": r} for v, r in rows], indent=2))


if __name__ == "__main__":
    main()
