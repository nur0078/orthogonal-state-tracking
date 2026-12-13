"""Supplement the frozen endpoint verifier: python -m scripts.audit007 EXTRACTED_DIR.

Requires the original Study 007 source, protocol and PyTorch RNG. No fitting.
Rotated-ID predictions, intermediate states and model weights were not saved.
"""
import argparse
import gzip
import hashlib
import json
import math
from functools import cache
from pathlib import Path

import numpy as np
import torch

from scripts import verify007 as v
from src import study007 as s


def check_bank(bank):
    """Certify double transitivity and count minus-one eigenvalues by cycles."""
    n = len(bank[0])
    orbit = {(0, 1)}
    todo = list(orbit)
    while todo:
        i, j = todo.pop()
        for p in bank:
            pair = p[i], p[j]
            if pair not in orbit:
                orbit.add(pair)
                todo.append(pair)
    v.require(len(orbit) == n * (n - 1), "incomplete ordered-pair orbit")
    counts = []
    for p in bank:
        visited = set()
        even = 0
        for i in range(n):
            if i in visited:
                continue
            length = 0
            while i not in visited:
                visited.add(i)
                i = p[i]
                length += 1
            even += int(length % 2 == 0)
        counts.append(even)
    v.require(any(counts), "missing spectral obstruction")
    return counts


@cache
def draw_hash(n, steps, seed):
    base = {300: 30000, 1200: 40000}[steps]
    rng = torch.Generator().manual_seed(base + seed)
    indices = torch.randint(115 * n, (steps, 32), generator=rng)
    return hashlib.sha256(indices.numpy().tobytes()).hexdigest()


def check_config(config):
    source = Path(s.__file__)
    protocol = source.parents[1] / "research/protocol007.md"
    hashes = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in (source, protocol)}
    expected = dict(tasks={t: s.design(t) for t in v.TASKS}, train=s.TRIPLES,
                    seeds=list(v.SEEDS), lengths=s.LENGTHS, arms=s.ARMS,
                    scale=s.SCALE, hashes=hashes)
    for k, value in json.loads(json.dumps(expected)).items():
        v.require(config[k] == value, f"regenerated {k} differs")


def check_row(directory, row, task, targets):
    name = row["id"]
    t, seed, arm = row["task"], row["seed"], row["arm"]
    v.require(name == f"{t}-{seed}-{arm}", "wrong prediction identifier")
    bank = task["bank"]
    n = len(bank[0])
    steps = 0 if arm == "exact_cayley_sq" else s.ARMS["cayley_sq" if arm == "scaled" else arm][2]
    v.require(row["steps"] == steps, f"{name} steps")
    if steps:
        v.require(row["draws_sha256"] == draw_hash(n, steps, seed), f"{name} draws")
    with gzip.open(directory / (name + ".json.gz"), "rt") as f:
        raw = json.load(f)
    table = np.asarray(raw["decoded_table"])
    v.require(table.shape == (5, n) and table.dtype.kind in "iu"
              and table.min() >= 0 and table.max() < n, f"{name} decoded table")
    v.require(np.mean(table == bank) == row["primitive"], f"{name} primitive")
    counts = {}
    for k in v.LENGTHS:
        pred = np.asarray(raw[k])
        gold = targets[t, k]
        v.require(pred.shape == (len(gold),) and pred.dtype.kind in "iu"
                  and pred.min() >= 0 and pred.max() < n, f"{name} predictions {k}")
        counts[k] = np.count_nonzero(pred == gold)
        words = np.asarray(task["sets"][k])
        states = np.broadcast_to(np.arange(n), (len(words), n))
        for operations in words.T:
            states = table[operations[:, None], states]
        v.require(np.mean(states.ravel() == gold) == row["feedback_" + k],
                  f"{name} feedback {k}")
    v.require(len(row["depth"]) == len(row["rel_drift"]) == 48
              and row["depth"][-1] == row["48"], f"{name} depth")
    v.require(math.isclose(row["rel_rms"] * row["pair_rms"], row["rms"]),
              f"{name} relative RMS")
    return counts


def audit(directory):
    config = json.loads((directory / "config.json").read_text())
    check_config(config)
    targets = v.check_design(config)
    tasks = config["tasks"]
    for t, task in tasks.items():
        print(t, "even cycles per generator", check_bank(task["bank"]))
    rows = json.loads((directory / "results.json").read_text())
    counts = {(r["task"], r["seed"], r["arm"]):
              check_row(directory, r, tasks[r["task"]], targets) for r in rows}
    summary = v.verify(directory)
    v.require(summary == json.loads((directory / "summary.json").read_text()),
              "recomputed summary differs from archive")
    # Use a common integer denominator so exact ties cannot acquire a sign.
    for name, (a, b) in v.CONTRASTS.items():
        for k in v.LENGTHS:
            denom = math.lcm(*(len(targets[t, k]) for t in v.TASKS))
            differences = [sum((counts[t, i, a][k] - counts[t, i, b][k])
                               * (denom // len(targets[t, k])) for t in v.TASKS)
                           for i in v.SEEDS]
            v.require(v.sign_test(differences) == summary["contrasts"][name][k]["sign_test"],
                      f"integer sign check failed for {name} at {k}")
    print(f"Verified {len(rows)} rows, {sum(r['steps'] > 0 for r in rows)} draw hashes, "
          f"{len(v.CONTRASTS) * len(v.LENGTHS)} paired sign tests and archived summary.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
