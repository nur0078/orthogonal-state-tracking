"""Rescore 008 against archived 007. Arguments are extracted 007 and 008 directories."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts import audit007 as audit
from scripts import verify007 as v


def verify(base, new):
    config = json.loads((base / "config.json").read_text())
    audit.check_config(config)
    targets = v.check_design(config)
    scores = {}
    for path, arms in [(base, ("cayley1", "cayley_sq")), (new, ("scaled",))]:
        rows = json.loads((path / "results.json").read_text())
        for r in rows:
            t, s, a = r["task"], r["seed"], r["arm"]
            if path == base and a not in arms:
                continue
            key = (t, s, a)
            v.require(a in arms and t in v.TASKS and s in v.SEEDS and key not in scores,
                      f"invalid or duplicate {key}")
            n = len(config["tasks"][t]["bank"][0])
            v.require(r["params"] == 7*n*n + 6*n, f"parameters {key}")
            counts = audit.check_row(path, r, config["tasks"][t], targets)
            scores[key] = {k: int(count) / len(targets[t, k]) for k, count in counts.items()}
            v.require(all(scores[key][k] == r[k] for k in v.LENGTHS), f"score {key}")
    v.require(len(scores) == 216, "incomplete pairing")
    out = {"scaled_means_pct": {k: mean(100 * scores[t, s, "scaled"][k]
                                      for t in v.TASKS for s in v.SEEDS) for k in v.LENGTHS}}
    for a, b in [("cayley_sq", "scaled"), ("scaled", "cayley1")]:
        out[a + "_vs_" + b] = {k: v.paired(scores, a, b, k) for k in v.LENGTHS}
    primary = out["cayley_sq_vs_scaled"]["12"]
    strata = {k: mean(primary["task_means_pp"][t] for t in tasks) for k, tasks in v.STRATA.items()}
    primary["strata_mean_pp"] = strata
    primary["consistent_gain"] = primary["sign_test"]["p"] < .05 and min(strata.values()) > 0
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.base, args.new), indent=1))
