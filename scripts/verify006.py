"""Recompute study 006 results from the saved integer predictions."""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
from itertools import product
import json
from math import comb, isclose
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch


TASKS = ("mod17", "mod23", "perm23")
SEEDS = range(201, 213)
TUNING_SEEDS = range(181, 184)
ARMS = {"zero": 0.0, "low": 0.1, "unit": 1.0, "high": 10.0, "shift": 1.0}
GRID = [
    ("endpoint", 0.003, 0.0), ("endpoint", 0.01, 0.0),
    ("trace", 0.003, 0.0), ("trace", 0.003, 1.0),
    ("trace", 0.01, 0.0), ("trace", 0.01, 1.0),
]
SPLIT_SIZES = {4: 32, 7: 64, 12: 64}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean(sequence):
    return all(sequence[i:i+2] != (1, 3) for i in range(len(sequence) - 1))


def trace(table, sequence, start):
    states = []
    for op in sequence:
        start = table[op][start]
        states.append(start)
    return states


def signature(table, sequence):
    return tuple(trace(table, sequence, start)[-1] for start in range(len(table[0])))


def evaluate_targets(table, sequences):
    return [trace(table, seq, start) for seq in sequences for start in range(len(table[0]))]


def load_design(config):
    train = [seq for seq in product(range(5), repeat=3) if clean(seq)]
    require(len(train) == 115 and config["train"] == list(map(list, train)),
            "training triples differ from the fixed protocol")
    require(config["seeds"] == list(SEEDS) and config["grid"] == list(map(list, GRID))
            and config["arms"] == ARMS and set(config["tasks"]) == set(TASKS),
            "fit design differs from the fixed protocol")
    targets, tables, test_sets, references = {}, {}, {}, {}
    for task in TASKS:
        n = int(task[-2:])
        rng = random.Random(6006)
        if task == "perm23":
            table = [rng.sample(range(n), n) for _ in range(5)]
        else:
            table = [[(s + 1) % n for s in range(n)], [(s + 3) % n for s in range(n)],
                     [(2 * s) % n for s in range(n)], [(3 * s) % n for s in range(n)],
                     [(-s) % n for s in range(n)]]
        task_config = config["tasks"][task]
        require(task_config["bank"] == table, f"{task} differs from its fixed operator bank")
        require(set(task_config["sets"]) == set(map(str, SPLIT_SIZES)), f"{task} has incorrect splits")
        tables[task] = table
        excluded = {signature(table, seq[:depth]) for seq in train for depth in (1, 2, 3)}
        for depth, size in SPLIT_SIZES.items():
            key = str(depth)
            accepted = []
            for _ in range(100_000):
                seq = tuple(rng.randrange(5) for _ in range(depth))
                if not clean(seq):
                    continue
                sig = signature(table, seq)
                if sig in excluded:
                    continue
                excluded.add(sig)
                accepted.append(seq)
                if len(accepted) == size:
                    break
            require(len(accepted) == size and task_config["sets"][key] == list(map(list, accepted)),
                    f"{task} length {depth} violates the frozen split or map exclusions")
            test_sets[task, key] = accepted
            targets[task, key] = evaluate_targets(table, accepted)
        rotated = [tuple((op + 1) % 5 for op in seq) for seq in test_sets[task, "12"]]
        original = targets[task, "12"]
        references[task] = sum(
            x[-1] == y[-1] for x, y in zip(original, evaluate_targets(table, rotated))
        ) / len(original)
    return train, tables, test_sets, targets, references


def verify_draws(train, tables):
    hashes, frequency = {}, {}
    for task, table in tables.items():
        n = len(table[0])
        for seed in (*TUNING_SEEDS, *SEEDS):
            draw = torch.randint(
                len(train) * n, (300, 32),
                generator=torch.Generator(device="cpu").manual_seed(10000 + seed),
                device="cpu", dtype=torch.int64,
            )
            hashes[task, seed] = hashlib.sha256(draw.numpy().tobytes()).hexdigest()
            if seed in TUNING_SEEDS:
                continue
            recovered = [[None] * n for _ in range(5)]
            for index in set(draw.reshape(-1).tolist()):
                seq = train[index // n]
                state = index % n
                for op in seq:
                    successor = table[op][state]
                    recovered[op][state] = successor
                    state = successor
            require(recovered == table, f"{task} seed {seed} lacks complete transition coverage")
            frequency[task, seed] = recovered
    return hashes, frequency


def fit_id(key):
    return "-".join(map(str, key))


def keyed_rows(rows, expected, draw_hashes):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in ("task", "seed", "arm", "lr", "weight"))
        require(key in expected and key not in result, f"unexpected or duplicate fit {key}")
        require(row["id"] == fit_id(key), f"{key} has an incorrect artifact ID")
        require(row["draws_sha256"] == draw_hashes[key[:2]], f"{key} has incorrect paired draws")
        result[key] = row
    require(result.keys() == expected, f"missing fits {sorted(expected - result.keys())}")
    return result


def check_score(row, metric, value):
    require(isclose(row[metric], value, abs_tol=1e-12, rel_tol=0),
            f"{row['id']} {metric} saved {row[metric]}, recomputed {value}")


def check_vector(vector, size, n, context):
    require(len(vector) == size and all(type(x) is int and 0 <= x < n for x in vector),
            f"{context} has incorrect prediction size or state IDs")


def score_predictions(row, raw, target, key, n):
    predictions = raw[key]
    depth = int(key)
    require(len(predictions) == len(target), f"{row['id']} length {key} has incorrect row count")
    for prediction in predictions:
        check_vector(prediction, depth, n, row["id"])
    correct = tuple(sum(p[i] == y[i] for p, y in zip(predictions, target)) for i in range(depth))
    check_score(row, key, correct[-1] / len(target))
    if depth == 12:
        require(len(row["depth"]) == depth, f"{row['id']} has incorrect depth metric count")
        for i, matches in enumerate(correct):
            require(isclose(row["depth"][i], matches / len(target), abs_tol=1e-12, rel_tol=0),
                    f"{row['id']} has incorrect accuracy at depth {i + 1}")
    return Fraction(correct[-1], len(target))


def read_predictions(directory, row, keys):
    with gzip.open(directory / (row["id"] + ".json.gz"), "rt") as stream:
        predictions = json.load(stream)
    require(set(predictions) == keys, f"{row['id']} has wrong fields or test exposure")
    return predictions


def evaluate_tuning(directory, rows, targets):
    candidate_scores = defaultdict(list)
    for (task, _, arm, lr, weight), row in rows.items():
        raw = read_predictions(directory, row, {"4"})
        score = score_predictions(row, raw, targets[task, "4"], "4", int(task[-2:]))
        candidate_scores[task, arm, lr, weight].append(score)
    winners = {}
    for task in TASKS:
        for arm in ("endpoint", "trace"):
            winners[task, arm] = max(
                (g for g in GRID if g[0] == arm),
                key=lambda g: sum(candidate_scores[task, *g]),
            )
    return winners


def evaluate_final(directory, rows, tables, tests, targets, frequency):
    metrics = {}
    for (task, seed, arm, lr, weight), row in rows.items():
        raw = read_predictions(directory, row, {"4", "7", "12", "frequency_table",
                                               "decoded_table", "feedback", "wrong"})
        n = len(tables[task][0])
        require(raw["frequency_table"] == frequency[task, seed],
                f"{row['id']} has incorrect learned frequency table")
        decoded = raw["decoded_table"]
        require(len(decoded) == 5, f"{row['id']} has wrong number of decoded operations")
        for vector in decoded:
            check_vector(vector, n, n, row["id"])
        primitive = sum(
            a == b for vector, gold in zip(decoded, tables[task]) for a, b in zip(vector, gold)
        ) / (5 * n)
        check_score(row, "primitive", primitive)
        scores = {"primitive": primitive}
        for key in ("4", "7", "12"):
            scores[key] = score_predictions(row, raw, targets[task, key], key, n)
        gold = targets[task, "12"]
        predicted_feedback = [states[-1] for states in evaluate_targets(decoded, tests[task, "12"])]
        require(raw["feedback"] == predicted_feedback,
                f"{row['id']} feedback disagrees with its decoded primitive table")
        for metric in ("feedback", "wrong"):
            check_vector(raw[metric], len(gold), n, f"{row['id']} {metric}")
            score = sum(p == y[-1] for p, y in zip(raw[metric], gold)) / len(gold)
            check_score(row, metric, score)
            scores[metric] = score
        metrics[task, seed, arm] = scores
    return metrics


def summarize(metrics):
    task_deltas = {
        task: [metrics[task, seed, "unit"]["12"] - metrics[task, seed, "low"]["12"] for seed in SEEDS]
        for task in TASKS
    }
    paired = [mean(deltas) for deltas in zip(*(task_deltas[task] for task in TASKS))]
    positive = sum(d > 0 for d in paired)
    negative = sum(d < 0 for d in paired)
    n = positive + negative
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(positive, negative) + 1)) / 2**n)
    paired_pp = np.array([float(100 * d) for d in paired])
    rng = np.random.default_rng(6006)
    bootstrap = rng.choice(paired_pp, size=(50_000, len(paired_pp)), replace=True).mean(axis=1)
    ci = np.percentile(bootstrap, (2.5, 97.5)).tolist()
    task_means_pp = {task: float(100 * mean(deltas)) for task, deltas in task_deltas.items()}
    return {
        "mean_pp": float(100 * mean(paired)),
        "ci95_pp": ci,
        "bootstrap_resamples": len(bootstrap),
        "bootstrap_seed": 6006,
        "sign_test": {"positive": positive, "negative": negative, "ties": len(paired) - n, "p": p},
        "consistent_gain": all(d > 0 for d in task_means_pp.values()) and p < 0.05,
        "task_means_pp": task_means_pp,
        "per_seed_pp": [
            {"seed": seed, "mean": float(pp), **{
                task: float(100 * task_deltas[task][i]) for task in TASKS
            }}
            for i, (seed, pp) in enumerate(zip(SEEDS, paired_pp))
        ],
    }


def verify(directory):
    def load(name):
        return json.loads((directory / (name + ".json")).read_text())

    train, tables, tests, targets, references = load_design(load("config"))
    hashes, frequency = verify_draws(train, tables)
    tuning_keys = {(task, seed, *g) for task, seed, g in product(TASKS, TUNING_SEEDS, GRID)}
    tuning_rows = keyed_rows(load("tuning"), tuning_keys, hashes)
    winners = evaluate_tuning(directory, tuning_rows, targets)
    selection = [
        [task, seed, *g]
        for task, seed in product(TASKS, SEEDS)
        for g in ([(arm, 0.003, weight) for arm, weight in ARMS.items()]
                  + [winners[task, arm] for arm in ("endpoint", "trace")])
    ]
    require(load("selection") == [key + [False] for key in selection],
            "final selection disagrees with validation predictions")
    final_rows = keyed_rows(load("results"), set(map(tuple, selection)), hashes)
    expected_gz = {row["id"] + ".json.gz" for row in (*tuning_rows.values(), *final_rows.values())}
    require({path.name for path in directory.glob("*.json.gz")} == expected_gz,
            "missing or extra raw prediction files")
    metrics = evaluate_final(directory, final_rows, tables, tests, targets, frequency)
    task_arm_means = {
        task: {
            arm: {metric: float(mean(metrics[task, seed, arm][metric] for seed in SEEDS))
                  for metric in metrics[task, SEEDS[0], arm]}
            for arm in (*ARMS, "endpoint", "trace")
        }
        for task in TASKS
    }
    return {
        "verified": {"tuning_fits": len(tuning_rows), "final_fits": len(final_rows)},
        "primary": summarize(metrics),
        "task_arm_means": task_arm_means,
        "rotated_instruction_oracle_agreement": references,
        "validation_winners": {task: {arm: winners[task, arm][1:] for arm in ("endpoint", "trace")}
                               for task in TASKS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.directory)
    except (OSError, ValueError, TypeError, KeyError, EOFError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
