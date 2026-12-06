"""results.py: runs/*.json -> results.json {design|engine|M: [MACs/cycle, flash busy %, LSU busy %]} and printed tables."""
import json
Ms = [1, 2, 4, 8, 16, 32]
designs = ["m3", "m3rob", "coral", "coralrob", "ideal"]
engines = ["mm", "vv1", "vv4", "vv8"]
res = {}
for d in designs:
    for e in engines:
        for M in Ms:
            j = json.load(open(f"runs/{e}_{d}_M{M}.json"))
            r = j["mcycle_reads"]; roi = r[-1] - r[0]
            res[f"{d}|{e}|{M}"] = [M * 4096 * 32 / roi, j["pools"]["ext_mem_link"]["busy_cycles"] / roi * 100,
                                   j["pools"]["lsu"]["busy_cycles"] / j["cycles"] * 100]
json.dump(res, open("results.json", "w"))
for d in designs:
    print(f"\n== {d}: MACs/cycle (flash busy %)")
    for e in engines:
        print(f"{e:4} " + " ".join(f"{res[f'{d}|{e}|{M}'][0]:7.2f}({res[f'{d}|{e}|{M}'][1]:3.0f}%)" for M in Ms))
