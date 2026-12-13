"""Independently rescore study 007 from archived integer predictions and compute statistics."""
import argparse
import gzip
import json
import random
from collections import defaultdict
from itertools import product
from math import comb, isclose
from pathlib import Path
from statistics import mean

import numpy as np

TASKS = ("mod17", "mod23", "perm23", "aff17_7007", "perm17_7007", "perm23_7007")
STRATA = {"A": TASKS[:3], "B": TASKS[3:]}
SEEDS = range(301, 313)
LENGTHS = ("4", "8", "12", "24", "48", "600")
CONTRASTS = {
    "primary_cayley_sq_vs_cayley1": ("cayley_sq", "cayley1"),
    "cayley2_vs_cayley1": ("cayley2", "cayley1"),
    "householder_vs_cayley1": ("householder", "cayley1"),
    "cayley_sq_vs_shift": ("cayley_sq", "cayley_sq_shift"),
    "simplex_cayley_sq_vs_simplex_cayley1": ("simplex_cayley_sq", "simplex_cayley1"),
    "cayley_sq_1200_vs_cayley1_1200": ("cayley_sq_1200", "cayley1_1200"),
    "simplex_cayley_sq_vs_cayley_sq": ("simplex_cayley_sq", "cayley_sq"),
}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def clean(seq):
    return all(seq[i:i+2] != (1, 3) for i in range(len(seq) - 1))


def endpoint(table, seq, start):
    for op in seq:
        start = table[op][start]
    return start


def check_design(config):
    train = [s for s in product(range(5), repeat=3) if clean(s)]
    require(config["train"] == list(map(list, train)), "training triples differ")
    targets = {}
    for task in TASKS:
        cfg = config["tasks"][task]
        table = cfg["bank"]
        n = len(table[0])
        require(len(table) == 5 and all(sorted(r) == list(range(n)) for r in table), f"{task} bank not permutations")
        sig = lambda s: tuple(endpoint(table, s, x) for x in range(n))
        seen = {sig(s[:i]) for s in train for i in (1, 2, 3)}
        for key in LENGTHS:
            seqs = [tuple(s) for s in cfg["sets"][key]]
            require(len(seqs) == 32 and all(len(s) == int(key) and clean(s) for s in seqs), f"{task} {key} malformed")
            for s in seqs:
                k = sig(s)
                require(k not in seen, f"{task} {key} reuses a map")
                seen.add(k)
            targets[task, key] = [endpoint(table, s, x) for s in seqs for x in range(n)]
    return targets


def sign_test(values):
    pos, neg = sum(v > 0 for v in values), sum(v < 0 for v in values)
    n = pos + neg
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)
    return dict(positive=pos, negative=neg, ties=len(values) - n, p=p)


def paired(acc, a, b, key, tasks=TASKS):
    per_seed = [100 * mean(acc[t, s, a][key] - acc[t, s, b][key] for t in tasks) for s in SEEDS]
    boot = np.random.default_rng(7007).choice(per_seed, size=(50_000, len(per_seed))).mean(1)
    return dict(mean_pp=float(mean(per_seed)), ci95_pp=np.percentile(boot, (2.5, 97.5)).tolist(),
                sign_test=sign_test(per_seed),
                task_means_pp={t: float(100 * mean(acc[t, s, a][key] - acc[t, s, b][key] for s in SEEDS))
                               for t in tasks})


def verify(directory):
    config = json.loads((directory / "config.json").read_text())
    rows = json.loads((directory / "results.json").read_text())
    targets = check_design(config)
    arms = list(config["arms"])
    expected = {(t, 0, "exact_cayley_sq") for t in TASKS} | {(t, s, a) for t in TASKS for s in SEEDS for a in arms}
    acc = {}
    for row in rows:
        key = (row["task"], row["seed"], row["arm"])
        require(key in expected and key not in acc, f"unexpected fit {key}")
        with gzip.open(directory / (row["id"] + ".json.gz"), "rt") as f:
            raw = json.load(f)
        scores = {}
        for length in LENGTHS:
            gold = targets[row["task"], length]
            pred = raw[length]
            require(len(pred) == len(gold), f"{row['id']} {length} wrong size")
            scores[length] = sum(p == g for p, g in zip(pred, gold)) / len(gold)
            require(isclose(scores[length], row[length], abs_tol=1e-12), f"{row['id']} {length} score mismatch")
        acc[key] = scores
    require(set(acc) == expected, "missing fits")
    for t in TASKS:
        require(all(acc[t, 0, "exact_cayley_sq"][k] == 1.0 for k in LENGTHS), f"exact witness fails on {t}")
    summary = {"verified_fits": len(acc), "exact_witness_all_lengths": 1.0}
    primary = paired(acc, "cayley_sq", "cayley1", "12")
    strata = {k: paired(acc, "cayley_sq", "cayley1", "12", v)["mean_pp"] for k, v in STRATA.items()}
    primary["strata_mean_pp"] = strata
    primary["consistent_gain"] = primary["sign_test"]["p"] < .05 and all(v > 0 for v in strata.values())
    summary["primary"] = primary
    summary["contrasts"] = {name: {k: paired(acc, a, b, k) for k in LENGTHS} for name, (a, b) in CONTRASTS.items()}
    means = defaultdict(dict)
    by = {(r["task"], r["seed"], r["arm"]): r for r in rows}
    fields = ["primitive", "rel_rms", "bias_rms", "min_real_eig", "feedback_12", "feedback_48", "wrong_12", *LENGTHS]
    for t in TASKS:
        for a in arms:
            means[t][a] = {f: float(mean(by[t, s, a][f] for s in SEEDS)) for f in fields}
    summary["task_arm_means"] = means
    summary["arm_means"] = {a: {f: float(mean(means[t][a][f] for t in TASKS)) for f in fields} for a in arms}
    summary["depth_48"] = {a: np.mean([by[t, s, a]["depth"] for t in TASKS for s in SEEDS], 0).tolist() for a in arms}
    summary["rel_drift_48"] = {a: np.mean([by[t, s, a]["rel_drift"] for t in TASKS for s in SEEDS], 0).tolist()
                               for a in arms}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, help="write UTF-8 JSON here instead of stdout")
    args = parser.parse_args()
    text = json.dumps(verify(args.directory), indent=1) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
