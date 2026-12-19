#!/usr/bin/env python3
"""Reads runs/*.json into results.json and prints the tables in README.md."""
import glob, json, os, re

here = os.path.dirname(os.path.abspath(__file__))
KERNELS = ["embed", "ln1", "qkv", "attention", "attn_out", "ln2", "fc1", "fc2", "ln_f", "lm_head"]
WEIGHT_KERNELS = ["qkv", "attn_out", "fc1", "fc2", "lm_head"]
res = {}
for path in sorted(glob.glob(os.path.join(here, "runs", "*.json"))):
    m = re.match(r"(\w+?)_p(\d+)_(.+)_ch(\d)\.json", os.path.basename(path))
    d = json.load(open(path))
    reads = d["mcycle_reads"]
    cycles = reads[-1] - reads[0]
    kernels = dict(zip(KERNELS, [reads[i + 1] - reads[i] for i in range(len(reads) - 1)]))
    busy = lambda pool: round(100 * d["pools"][pool]["busy_cycles"] / cycles, 1)
    res[f"{m[1]}_p{m[2]}_{m[3]}_ch{m[4]}"] = {
        "firmware": m[1], "token": int(m[2]), "core": m[3], "dma_channels": int(m[4]),
        "cycles": cycles, "tok_s": round(50e6 / cycles, 2),
        "flash_busy_pct": busy("ext_mem_link"), "psram_busy_pct": busy("ext_ram_link"), "lsu_busy_pct": busy("lsu"),
        "weight_cycles": sum(kernels[k] for k in WEIGHT_KERNELS), "attention_cycles": kernels["attention"],
        "kernels": kernels,
    }
json.dump(res, open(os.path.join(here, "results.json"), "w"), indent=1)
for core in ("today", "lsu25", "lsu25_rob16", "v3_rob16"):
    for token in (17, 100, 200, 255):
        f, d = res[f"flash_p{token}_{core}_ch1"], res[f"dual_p{token}_{core}_ch2"]
        print(f"{core:12} token {token:3}: flash only {f['tok_s']:5.2f}  dual-link {d['tok_s']:5.2f}"
              f"  (flash {d['flash_busy_pct']:.0f}%, PSRAM {d['psram_busy_pct']:.0f}% busy)")
for key in ("dual_p200_today_ch1", "dual_p200_lsu25_rob16_ch1", "dual256_p200_lsu25_rob16_ch2", "dual304_p200_lsu25_rob16_ch2",
            "dual368_p200_lsu25_rob16_ch2", "flash_p200_ideal_rob64_ch1", "dual_p200_ideal_rob64_ch2"):
    print(f"{key:30} {res[key]['tok_s']:5.2f}")
