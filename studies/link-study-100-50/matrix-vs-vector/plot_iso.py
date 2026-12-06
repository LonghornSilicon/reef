import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = {tuple(k.split("|")): v for k, v in json.load(open("results.json")).items()}
Ms = [1, 2, 4, 8, 16, 32]
designs = [("m3", "M3 as built\n(ROB 8, M3 LSU)"), ("m3rob", "M3 LSU + ROB 64"),
           ("coral", "Coral core\n(ROB 16, LsuV3)"), ("coralrob", "LsuV3 + ROB 64"),
           ("ideal", "Reference: ideal core\n(ROB 64, 0-cost LSU)")]
series = [("mm", "matrix (32 PEs)", "#257de0"), ("vv1", "vector x1", "#f47230"),
          ("vv4", "vector x4", "#00b894"), ("vv8", "vector x8 (x4 overlaps)", "#6a4ce2")]
ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(1, 5, figsize=(19, 4.9), sharey=True)
for ax, (d, title) in zip(axes, designs):
    ax.plot(Ms, [2 * m for m in Ms], ls=(0, (4, 3)), lw=1.2, color="#9c9c9c", zorder=1)
    for e, lab, c in series:
        y = [R[(d, e, str(m))][0] for m in Ms]
        ax.plot(Ms, y, lw=2, color=c, marker="o", ms=6, mec="white", mew=1.5, zorder=3, label=lab)
    m32 = R[(d, "mm", "32")][0]; v8 = R[(d, "vv8", "32")][0]
    ax.annotate(f"{m32:.0f}", (32, m32), xytext=(-4, 8), textcoords="offset points", ha="right", color=ink, fontsize=10)
    ax.annotate(f"{v8:.1f}", (32, v8), xytext=(0, 7), textcoords="offset points", ha="center", color=ink, fontsize=10)
    ax.text(0.03, 0.97, f"M=32: matrix {m32 / v8:.0f}x vector x8", transform=ax.transAxes, va="top", fontsize=9.5, color=ink2)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xticks(Ms); ax.set_xticklabels(Ms); ax.set_yticks([1, 2, 4, 8, 16, 32, 64]); ax.set_yticklabels([1, 2, 4, 8, 16, 32, 64])
    ax.set_ylim(1, 100); ax.set_title(title, fontsize=11, color=ink, loc="left")
    ax.set_xlabel("M (rows sharing each weight: batch / tokens)", fontsize=9.5, color=ink2)
    ax.grid(True, color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=ink2, labelsize=9)
axes[0].set_ylabel("MACs per cycle (weights streamed from flash)", fontsize=10, color=ink2)
axes[0].text(1.1, 9, "dashed: flash limit\n(2 B/cycle, 1 MAC per\nbyte per row)", fontsize=8.5, color=ink2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("Matrix engine vs iso-area vector units, C[M x 32] += A[M x 4096] x B[4096 x 32] int8, B streamed from flash at 100 MB/s",
             x=0.01, y=1.0, ha="left", fontsize=12.5, color=ink)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("mb_iso_normal.png", dpi=150, bbox_inches="tight", facecolor="white")
