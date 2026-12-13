"""Render Study 007 from the archived predictions package and verified summary.

From the repository root run python -m scripts.plot007.
"""
import json
import tarfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments" / "checkpoint015"
LENGTHS = ("4", "8", "12", "24", "48", "600")
TASKS = ("mod17", "mod23", "perm23", "aff17_7007", "perm17_7007", "perm23_7007")
INK, TEAL, RUST = "#153f4f", "#00796b", "#aa4720"


def matched(ax, summary, rows):
    """Each small point averages all six tasks for a single training seed."""
    x = np.arange(len(LENGTHS))
    for name, label, color, shift, marker in [
        ("cayley1", "Ordinary", RUST, -.14, "s"),
        ("cayley_sq", "Squared", TEAL, .14, "o"),
    ]:
        a = np.array([[[rows[t, s, name][k] for k in LENGTHS]
                       for t in TASKS] for s in range(301, 313)])
        seeds = 100 * a.mean(axis=1)
        means = 100 * np.array([summary["arm_means"][name][k] for k in LENGTHS])
        np.testing.assert_allclose(seeds.mean(axis=0), means, atol=1e-12, rtol=0)
        ax.scatter(x + shift + np.linspace(-.085, .085, 12)[:, None],
                   seeds, s=7, lw=0, marker=marker, color=color, alpha=.40)
        ax.plot(x + shift, means, marker=marker, ms=5.5, color=color, lw=1.25,
                mec="white", mew=.6, label=label)
    ax.set(ylim=(-1, 104), yticks=range(0, 101, 20), xticks=x, xticklabels=LENGTHS,
           xlabel="Test word length", ylabel="Endpoint accuracy (%)", xlim=(-.45, 5.45))
    ax.legend(frameon=False, loc="upper right", handlelength=1.6, handletextpad=.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.5, color="#cfdcdd")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("A   Cayley at 300 updates", loc="left", pad=10)


def diagnostics(ax, summary):
    columns = ("cayley_sq", "simplex_cayley_sq", "exact_perturbed", "cayley_sq_1200")
    a = 100 * np.array([[summary["task_arm_means"][t][c]["600"] for c in columns]
                        for t in TASKS])
    cmap = LinearSegmentedColormap.from_list("teals", ["#f3f8f7", "#b3d4d1", "#00675e", "#153f4f", "#102936"])
    ax.pcolormesh(np.arange(5) - .5, np.arange(7) - .5, a, cmap=cmap,
                  vmin=0, vmax=100, edgecolors="white", lw=.4)
    ax.invert_yaxis()
    for (i, j), value in np.ndenumerate(a):
        ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                color="white" if value >= 40 else "#061d24")
    ax.set(xticks=range(4), xticklabels=["Joint\n300", "Fixed\n300", "Noisy\n300", "Joint\n1200"],
           yticks=range(6), yticklabels=TASKS)
    ax.tick_params(length=0, pad=5)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.axhline(2.5, lw=1.5, color="white")
    ax.set_title("B   Squared Cayley at length 600 (%)", pad=13, loc="right")


def main():
    summary = json.loads((ARCHIVE / "summary.json").read_text())
    with tarfile.open(ARCHIVE / "study007-predictions.tar.gz") as archive:
        records = json.load(archive.extractfile("./results.json"))
    rows = {(r["task"], r["seed"], r["arm"]): r for r in records}
    with mpl.rc_context({"svg.hashsalt": "007", "font.size": 8, "axes.titlesize": 9,
                         "axes.titleweight": "bold", "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(16 / 2.54, 7.3 / 2.54),
                                         width_ratios=(1.15, 1))
        fig.subplots_adjust(left=.093, right=.99, top=.86, bottom=.18, wspace=.55)
        matched(left, summary, rows)
        diagnostics(right, summary)
        right.set_position([right.get_position().x0, .12, right.get_position().width, .62])
        fig.savefig(ROOT / "paper" / "accuracy007.svg", metadata={"Date": None})
        plt.close(fig)
        svg = ROOT / "paper" / "accuracy007.svg"
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
