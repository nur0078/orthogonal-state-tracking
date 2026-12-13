"""Paired consistency study. Run as python -m src.study006 OUTPUT [workers]."""
import gzip
import hashlib
import itertools
import json
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

TASKS = ("mod17", "mod23", "perm23")
ARMS = {"zero": 0., "low": .1, "unit": 1., "high": 10., "shift": 1.}
TRIPLES = [s for s in itertools.product(range(5), repeat=3) if (1, 3) not in zip(s, s[1:])]
SEEDS = range(201, 213)
GRID = [(kind, lr, w) for kind in ("endpoint", "trace")
        for lr in (.003, .01) for w in ((0.,) if kind == "endpoint" else (0., 1.))]


def mapping(bank, seq):
    states = tuple(range(len(bank[0])))
    for op in seq:
        states = tuple(bank[op][x] for x in states)
    return states


def design(task):
    n = int(task[-2:])
    rng = random.Random(6006)
    bank = [[(a*x+b) % n for x in range(n)] for a, b in ((1,1),(1,3),(2,0),(3,0),(-1,0))]
    if task == "perm23":
        bank = [rng.sample(range(n), n) for _ in range(5)]
    seen = {mapping(bank, s[:i]) for s in TRIPLES for i in (1, 2, 3)}
    sets = {}
    for length, count in [(4, 32), (7, 64), (12, 64)]:
        seqs = []
        for _ in range(100000):
            s = tuple(rng.randrange(5) for _ in range(length))
            if (1, 3) in zip(s, s[1:]):
                continue
            key = mapping(bank, s)
            if key not in seen:
                seen.add(key)
                seqs.append(s)
            if len(seqs) == count:
                break
        if len(seqs) != count:
            raise ValueError("insufficient maps")
        sets[str(length)] = seqs
    return dict(bank=bank, sets=sets)


def dataset(bank, seqs):
    n = len(bank[0])
    x = torch.arange(n).repeat(len(seqs))
    ops = torch.tensor(seqs).repeat_interleave(n, dim=0)
    table = torch.tensor(bank)
    states = [x]
    for op in ops.T:
        states.append(table[op, states[-1]])
    return x, ops, torch.stack(states[1:], 1)


class Executor(nn.Module):
    def __init__(self, n, recurrent):
        super().__init__()
        h = n - 1
        self.embed = nn.Embedding(n, h)
        self.decode = nn.Linear(h, n)
        self.recurrent = recurrent
        if recurrent:
            self.action = nn.Embedding(5, h)
            self.cell = nn.GRUCell(h, h)
        else:
            self.raw = nn.Parameter(.02 * torch.randn(5, h, h))
            self.bias = nn.Parameter(torch.zeros(5, h))

    def forward(self, x, ops):
        z = self.embed(x)
        if not self.recurrent:
            skew = self.raw - self.raw.mT
            eye = torch.eye(skew.size(-1))
            bank = torch.linalg.solve(eye-skew, eye+skew)
        states = []
        for a in ops.T:
            if self.recurrent:
                z = self.cell(self.action(a), z)
            else:
                z = torch.bmm(bank[a], z.unsqueeze(-1)).squeeze(-1) + self.bias[a]
            states.append(z)
        states = torch.stack(states, 1)
        return self.decode(states), states


def fit(job):
    task, seed, arm, lr, weight, tuning, out = job
    cfg = design(task)
    bank = cfg["bank"]
    n = len(bank[0])
    torch.manual_seed(seed)
    model = Executor(n, arm in ("endpoint", "trace"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    x, a, y = dataset(bank, TRIPLES)
    draws = torch.randint(len(x), (300, 32), generator=torch.Generator().manual_seed(10000+seed))
    target = (y + int(arm == "shift")) % n
    start = time.perf_counter()
    for ids in draws:
        logits, z = model(x[ids], a[ids])
        if arm == "endpoint":
            loss = F.cross_entropy(logits[:, -1], y[ids, -1])
        else:
            loss = F.cross_entropy(logits.flatten(0, 1), y[ids].flatten())
            loss = loss + weight * F.mse_loss(z, model.embed(target[ids]).detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    row = dict(task=task, seed=seed, arm=arm, lr=lr, weight=weight,
               train_seconds=time.perf_counter()-start, params=sum(p.numel() for p in model.parameters()),
               draws_sha256=hashlib.sha256(draws.numpy().tobytes()).hexdigest())
    raw = {}
    with torch.no_grad():
        if not tuning:
            ids = draws.flatten()
            table = torch.full((5,n), -1)
            prev = torch.cat((x[:, None], y[:, :-1]), 1)
            table[a[ids], prev[ids]] = y[ids]
            if table.tolist() != bank:
                raise ValueError("missing primitive supervision in traces")
            raw["frequency_table"] = table.tolist()
            px, pa, py = dataset(bank, [[i] for i in range(5)])
            p, z = model(px, pa)
            learned = p.argmax(-1).reshape(5, n)
            raw["decoded_table"] = learned.tolist()
            row["primitive"] = float((learned == table).double().mean())
            row["rms"] = float((z-model.embed(py)).square().mean().sqrt())
        for key, seqs in cfg["sets"].items():
            if tuning and key != "4":
                continue
            xx, aa, yy = dataset(bank, seqs)
            start = time.perf_counter()
            logits, z = model(xx, aa)
            row["seconds_"+key] = time.perf_counter()-start
            pred = logits.argmax(-1)
            raw[key] = pred.tolist()
            row[key] = float((pred[:, -1] == yy[:, -1]).double().mean())
            if key == "12":
                row["depth"] = (pred == yy).double().mean(0).tolist()
                row["drift"] = (z-model.embed(yy)).square().mean((0, 2)).sqrt().tolist()
                feedback = xx
                for op in aa.T:
                    feedback = learned[op, feedback]
                wrong = model(xx, (aa+1)%5)[0][:, -1].argmax(-1)
                for name, vec in (("feedback", feedback), ("wrong", wrong)):
                    raw[name] = vec.tolist()
                    row[name] = float((vec == yy[:, -1]).double().mean())
    name = f"{task}-{seed}-{arm}-{lr}-{weight}"
    row["id"] = name
    with gzip.open(out / (name+".json.gz"), "wt") as f:
        json.dump(raw, f)
    return row


def run(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    config = dict(tasks={task: design(task) for task in TASKS}, train=TRIPLES, grid=GRID,
                  seeds=list(SEEDS), arms=ARMS, command=sys.argv, torch=torch.__version__,
                  python=sys.version, platform=platform.platform(),
                  hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path("research/protocol006.md"))})
    (out/"config.json").write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        tune = list(pool.map(fit, [(t, s, *g, True, out) for t in TASKS
                                   for s in range(181, 184) for g in GRID]))
        (out/"tuning.json").write_text(json.dumps(tune, indent=2))
        jobs = []
        for t in TASKS:
            def score(g):
                return sum(r["4"] for r in tune if r["task"] == t and
                           (r["arm"], r["lr"], r["weight"]) == g)
            winners = [max([g for g in GRID if g[0] == kind], key=score)
                       for kind in ("endpoint", "trace")]
            for s in SEEDS:
                jobs.extend((t, s, *g, False, out) for g in
                            [(arm, .003, w) for arm, w in ARMS.items()] + winners)
        (out/"selection.json").write_text(json.dumps([j[:-1] for j in jobs]))
        rows = list(pool.map(fit, jobs))
        (out/"results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 4)
