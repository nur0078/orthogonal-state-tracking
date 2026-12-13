"""Rebuild the technical report from archived data. Run python -m scripts.report."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import typst

from scripts import plot007, plot_horizons

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def depth():
    """Study 006 trajectories on the same length-12 words at every step."""
    rows = json.loads((ROOT / "experiments/checkpoint010/results.json").read_text())
    arms = [("low", "Weight 0.1", "#516691", "s"),
            ("unit", "Weight 1", "#00796b", "o"),
            ("shift", "Shifted target", "#aa4720", "^")]
    with mpl.rc_context({"svg.hashsalt": "006", "font.size": 8, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b6c6cb", "text.color": "#153f4f"}):
        fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.65), sharey=True)
        x = np.arange(1, 13)
        for ax, task in zip(axes, ("mod17", "mod23", "perm23")):
            for arm, label, color, marker in arms:
                entries = [r for r in rows if r["task"] == task and r["arm"] == arm]
                assert sorted(r["seed"] for r in entries) == list(range(201, 213))
                values = np.asarray([r["depth"] for r in entries])
                np.testing.assert_array_equal(values[:, -1], [r["12"] for r in entries])
                y = 100 * values
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.1, lw=0)
                ax.plot(x, y.mean(0), marker=marker, ms=3, lw=1.3, color=color, label=label)
            ax.axhline(100/int(task[-2:]), ls=":", color="#153f4f", lw=.9, label="Uniform")
            ax.set(title=task, xticks=[1, 3, 6, 9, 12], ylim=(0, 104), xlabel="Executed steps")
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.45, color="#dae3e5")
            ax.tick_params(length=0, pad=4)
        axes[0].set_ylabel("State accuracy (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
        fig.subplots_adjust(left=.103, right=.985, top=.88, bottom=.31, wspace=.16)
        output = PAPER / "depth.svg"
        fig.savefig(output, metadata={"Date": None})
        plt.close(fig)
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    depth()
    plot007.main()
    plot_horizons.main()
    typst.compile(str(PAPER / "finite-execution.typ"), output=str(PAPER / "finite-execution.pdf"))
