import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
TXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, LIGHT = "#257de0", "#d3e5f9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": TXT, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200, "hatch.linewidth": 1.2})
# (step, tokens/s, simulated?)
steps = [("Today's core, flash only", 18.5, True),
         ("+ LSU 2.5 + ROB 16", 22.3, True),
         ("+ dual-link weights\n(2 DMA channels)", 28.8, True),
         ("+ weight FIFO\n(with int4 unpack)", 33, False),
         ("+ KV loads under\nthe weights", 35, False)]
fig, ax = plt.subplots(figsize=(9.5, 4.6))
for i, (name, v, sim) in enumerate(steps):
    y = len(steps) - 1 - i
    if sim:
        ax.barh(y, v, height=0.56, color=BLUE, zorder=3)
    else:
        ax.barh(y, v, height=0.56, color=LIGHT, edgecolor=BLUE, hatch="///", linewidth=1.2, zorder=3)
    ax.text(v + 0.5, y, f"{v:.1f}" if sim else f"~{v}", va="center", ha="left", fontsize=12)
ax.set_yticks(range(len(steps))); ax.set_yticklabels([s[0] for s in steps][::-1])
ax.set_xlim(0, 40); ax.set_xlabel("Decode speed (tokens/s)"); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
h = [plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec=BLUE, hatch="///")]
ax.legend(h, ["Simulated", "Estimate"], loc="upper right", frameon=False, fontsize=10.5)
fig.suptitle("7M decode at token 200: what each step adds", x=0.02, ha="left", fontsize=14, y=1.0)
fig.text(0.02, -0.01, "Each row adds to the one above. Simulated: two real links, flash 100 MB/s + PSRAM 50 MB/s, KV on the PSRAM link every token.\n"
         "Estimates: the simulated 28.8 run minus the cycles the streaming stress test and the analytical model say each step recovers.",
         fontsize=9, color=SUB, ha="left", va="top")
fig.tight_layout(); fig.savefig("ladder.png", bbox_inches="tight", facecolor="white")
