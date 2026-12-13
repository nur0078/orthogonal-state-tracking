"""One new scale control on the frozen 007 design. Run as a module."""
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from src import study007 as study


class ScaleControl(study.Tracker):
    def matrices(self):
        return self.cayley(2 * self.raw)


def initialize():
    torch.set_num_threads(1)
    # Worker-local substitution preserves the exact squared-arm initialization
    # and all other code paths in the frozen runner.
    study.Tracker = ScaleControl
    study.ARMS["scaled"] = study.ARMS["cayley_sq"]


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(t, s, "scaled", out) for t in study.TASKS for s in study.SEEDS]
    with ProcessPoolExecutor(2, initializer=initialize) as pool:
        rows = list(pool.map(study.fit, jobs))
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    (out / "environment.json").write_text(json.dumps(dict(
        python=sys.version, torch=torch.__version__, numpy=np.__version__,
        platform=platform.platform()), indent=1))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
