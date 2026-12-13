"""Render the Studies 007–008 overview from the two archived summaries.

Run python -m scripts.plot_horizons in the repository root.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = ("4", "8", "12", "24", "48", "600")
INK, MUTED = "#153f4f", "#456372"
RUST, VIOLET, TEAL = "#aa4720", "#6550a1", "#00796b"
# Three 17-state banks and three 23-state banks with equal weights.
UNIFORM = 100 * (1 / 17 + 1 / 23) / 2
STYLES = [
    ("Ordinary Cayley", RUST, "s"),
    ("Scaled Cayley", VIOLET, "^"),
    ("Squared Cayley", TEAL, "o"),
]


def series():
    def summary(checkpoint):
        return json.loads((ROOT / "experiments" / checkpoint / "summary.json").read_text())

    original = summary("checkpoint015")["arm_means"]
    scaled = summary("checkpoint017")["scaled_means_pct"]

    def pct(name):
        return np.array([100 * original[name][k] for k in LENGTHS])

    return [
        [pct("cayley1"), np.array([scaled[k] for k in LENGTHS]), pct("cayley_sq")],
        [pct("cayley1_1200"), None, pct("cayley_sq_1200")],
    ]


def panel(ax, budget, arms):
    x = np.arange(len(LENGTHS))
    ax.set(xticks=x, xticklabels=LENGTHS, yticks=np.arange(0, 101, 20),
           xlim=(-.45, 5.48), ylim=(0, 105))
    ax.set_title(f"{budget:,} training updates", loc="left", fontsize=13, pad=12,
                 weight="bold", color=INK)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6e2e3", lw=.7)
    ax.axhline(UNIFORM, color=MUTED, ls=(0, (4, 3)), lw=1.15)
    for j, (values, (_, color, marker)) in enumerate(zip(arms, STYLES)):
        if values is None:
            continue
        # A small horizontal dodge distinguishes coincident means at a category.
        xx = x + (j - 1) * .145
        ax.plot(xx, values, marker=marker, ms=7.5, lw=2, color=color,
                mec="white", mew=1, solid_capstyle="round")
        i = LENGTHS.index("12") if budget == 300 else LENGTHS.index("600")
        offset = [(-6, 9), (5, 9), (5, 9)][j] if budget == 300 else (-4, 12 if j == 0 else -9)
        ax.annotate(f"{values[i]:.2f}%", (xx[i], values[i]),
                    xytext=offset,
                    textcoords="offset points", ha="left" if budget == 300 else "right",
                    color=color, weight="bold", fontsize=10)
    if budget == 300:
        last = [a[-1] for a in arms]
        ax.plot([5, 5], [max(last) + 3, 13], lw=.9, color=MUTED)
        ax.annotate(f"{min(last):.2f}–{max(last):.2f}%", (5.33, max(last)),
                    xytext=(0, 19), textcoords="offset points", ha="right",
                    color=INK, weight="bold", fontsize=10)


def main():
    with mpl.rc_context({"svg.hashsalt": "studies-007-008", "svg.fonttype": "path",
                         "font.family": "DejaVu Sans", "font.size": 10.5,
                         "text.color": INK, "xtick.color": INK, "ytick.color": MUTED,
                         "axes.labelcolor": INK}):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.5))
        fig.subplots_adjust(left=.088, bottom=.22, right=.97, top=.67, wspace=.18)
        fig.text(.038, .90, "How far can a learned state tracker go?", fontsize=22, weight="bold")
        fig.text(.04, .835, "Models trained on three operations per word were tested on unseen maps "
                 "at six lengths.", fontsize=12, color=MUTED)
        for ax, budget, arms in zip(axes, (300, 1200), series()):
            panel(ax, budget, arms)
        axes[0].set_ylabel("Endpoint accuracy (%)", labelpad=8)
        handles = [Line2D([], [], label=name, color=color, marker=marker, ms=7, lw=2)
                   for name, color, marker in STYLES]
        handles.append(Line2D([], [], label=f"Uniform guessing ({UNIFORM:.2f}%)",
                              color=MUTED, ls=(0, (4, 3)), lw=1.15))
        fig.legend(handles=handles, ncol=4, loc="center left", bbox_to_anchor=(.04, .77),
                   borderaxespad=0, borderpad=0, frameon=False, columnspacing=2.4)
        fig.text(.53, .135, "Operations per test word", ha="center", fontsize=11, weight="bold")
        fig.add_artist(Line2D([.04, .97], [.102, .102], color="#d6e2e3", lw=.8))
        fig.text(.04, .05, "Studies 007 and 008   •   Means over six fixed tasks and 12 seeds. "
                 "Scaled Cayley was tested only at 300 updates.", color=MUTED, fontsize=9.5)
        fig.savefig(ROOT / "paper" / "horizons.svg", metadata={"Date": None})
        plt.close(fig)
        svg = ROOT / "paper" / "horizons.svg"
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
