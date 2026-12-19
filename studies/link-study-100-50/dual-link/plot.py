import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
TXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": TXT, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200})
cores = ["Today's core", "LSU 2.5", "LSU 2.5 + ROB 16"]
flash = [18.5, 21.6, 22.3]; dual = [17.9, 24.5, 28.8]
fig, ax = plt.subplots(figsize=(9.5, 5.2))
w = 0.34
def bar(x, h, col):
    ax.add_patch(FancyBboxPatch((x - w / 2, 0), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=col, ec="none", zorder=3, mutation_aspect=8))
    ax.add_patch(plt.Rectangle((x - w / 2, 0), w, h / 2, fc=col, ec="none", zorder=3))
for i, (f, d) in enumerate(zip(flash, dual)):
    bar(i - w / 2 - 0.02, f, BLUE); bar(i + w / 2 + 0.02, d, ORANGE)
    ax.text(i - w / 2 - 0.02, f + 0.6, f"{f:.1f}", ha="center", va="bottom", fontsize=11.5)
    ax.text(i + w / 2 + 0.02, d + 0.6, f"{d:.1f}", ha="center", va="bottom", fontsize=11.5)
for y, lab, col in ((24.8, "memory ceiling, flash only (24.8)", BLUE), (35.6, "memory ceiling, dual-link (35.6)", ORANGE)):
    ax.axhline(y, color=col, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(-0.57, y + 0.5, lab, ha="left", va="bottom", fontsize=10, color=SUB)
ax.set_xlim(-0.6, 2.65); ax.set_ylim(0, 46); ax.set_xticks(range(3)); ax.set_xticklabels(cores); ax.set_ylabel("Decode speed (tokens/s)")
ax.grid(axis="x", visible=False)
h = [plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=ORANGE)]
ax.legend(h, ["Flash only: 100 MB/s", "Dual-link: flash 100 MB/s + PSRAM 50 MB/s"], loc="upper right", frameon=False, fontsize=10.5)
fig.suptitle("Dual-link weights: a third of the weights streamed over the PSRAM link, KV traffic included", x=0.02, ha="left", fontsize=14, y=1.0)
fig.text(0.02, -0.01, "Simulated 7M decode at token 200 with two real links and two DMA channels. Each 1 KB weight chunk is 688 B from flash and 336 B from PSRAM;\nKV is read and written on the PSRAM link every token. Clang build of the PR #64 kernels. Ceilings are from the analytical model (memory only).", fontsize=9, color=SUB, ha="left", va="top")
fig.tight_layout(); fig.savefig("duallink.png", bbox_inches="tight", facecolor="white")
