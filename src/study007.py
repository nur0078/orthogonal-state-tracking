"""Study 007: representability versus optimization. Run as python -m src.study007 OUTPUT [workers]."""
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

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRIPLES = [s for s in itertools.product(range(5), repeat=3) if (1, 3) not in zip(s, s[1:])]
SEEDS = range(301, 313)
LENGTHS = (4, 8, 12, 24, 48, 600)
PER_LENGTH = 32
TASKS = ("mod17", "mod23", "perm23", "aff17_7007", "perm17_7007", "perm23_7007")
# arm -> (parameterization, fixed simplex codes, steps, shifted target, exact init)
ARMS = {
    "cayley1": ("cayley1", False, 300, False, False),
    "cayley_sq": ("cayley_sq", False, 300, False, False),
    "cayley2": ("cayley2", False, 300, False, False),
    "householder": ("householder", False, 300, False, False),
    "cayley_sq_shift": ("cayley_sq", False, 300, True, False),
    "simplex_cayley1": ("cayley1", True, 300, False, False),
    "simplex_cayley_sq": ("cayley_sq", True, 300, False, False),
    "simplex_householder": ("householder", True, 300, False, False),
    "exact_perturbed": ("cayley_sq", False, 300, False, True),
    "cayley1_1200": ("cayley1", False, 1200, False, False),
    "cayley_sq_1200": ("cayley_sq", False, 1200, False, False),
}
SCALE = {"cayley1": .02, "cayley_sq": .01, "cayley2": .01, "householder": 1.}


def _primitive_root(g, p):
    return len({pow(g, k, p) for k in range(1, p)}) == p - 1


def banks():
    out = {}
    for p in (17, 23):
        out[f"mod{p}"] = [[(a*x+b) % p for x in range(p)] for a, b in ((1, 1), (1, 3), (2, 0), (3, 0), (-1, 0))]
    rng = random.Random(6006)
    out["perm23"] = [rng.sample(range(23), 23) for _ in range(5)]
    rng = random.Random(7007)
    p = 17
    b1, b2 = rng.sample(range(1, p), 2)
    g = rng.choice([g for g in range(2, p - 1) if _primitive_root(g, p)])
    m2 = rng.choice([m for m in range(2, p - 1) if m != g])
    c = rng.randrange(p)
    out["aff17_7007"] = [[(a*x+b) % p for x in range(p)] for a, b in ((1, b1), (1, b2), (g, 0), (m2, 0), (-1, c))]
    out["perm17_7007"] = [rng.sample(range(17), 17) for _ in range(5)]
    out["perm23_7007"] = [rng.sample(range(23), 23) for _ in range(5)]
    return out


def mapping(bank, seq):
    states = tuple(range(len(bank[0])))
    for op in seq:
        states = tuple(bank[op][x] for x in states)
    return states


def clean_word(rng, length):
    seq = [rng.randrange(5)]
    while len(seq) < length:
        op = rng.randrange(5)
        if not (seq[-1] == 1 and op == 3):
            seq.append(op)
    return tuple(seq)


def design(task):
    bank = banks()[task]
    rng = random.Random(7007 + TASKS.index(task))
    seen = {mapping(bank, s[:i]) for s in TRIPLES for i in (1, 2, 3)}
    sets = {}
    for length in LENGTHS:
        seqs = []
        for _ in range(200000):
            s = clean_word(rng, length) if length > 48 else tuple(rng.randrange(5) for _ in range(length))
            if (1, 3) in zip(s, s[1:]):
                continue
            key = mapping(bank, s)
            if key not in seen:
                seen.add(key)
                seqs.append(s)
            if len(seqs) == PER_LENGTH:
                break
        if len(seqs) != PER_LENGTH:
            raise ValueError(f"insufficient maps for {task} at {length}")
        sets[str(length)] = seqs
    return dict(bank=bank, sets=sets)


def dataset(bank, seqs, all_steps=True):
    n = len(bank[0])
    x = torch.arange(n).repeat(len(seqs))
    ops = torch.tensor(seqs).repeat_interleave(n, dim=0)
    table = torch.tensor(bank)
    s, states = x, []
    for op in ops.T:
        s = table[op, s]
        if all_steps:
            states.append(s)
    return x, ops, (torch.stack(states, 1) if all_steps else s)


def simplex(n):
    basis = np.linalg.qr((np.eye(n) - 1/n)[:, :-1])[0]
    return np.hstack([basis, np.zeros((n, 1))])


def exact_bank(bank):
    """Skew A_a with C(A_a)^2 = diag(U_a, det U_a), via the polar square root."""
    n = len(bank[0])
    codes = simplex(n)
    basis = codes[:, :-1]
    eye = np.eye(n)
    out = []
    for op in bank:
        q = np.zeros((n, n))
        q[:-1, :-1] = basis.T @ eye[:, op] @ basis
        q[-1, -1] = round(np.linalg.det(q[:-1, :-1]))
        w, sig, vt = np.linalg.svd(q + eye)
        pos = sig > 1e-9
        root = w[:, pos] @ vt[pos]
        kernel = vt[~pos].T
        for j in range(0, kernel.shape[1], 2):
            u, v = kernel[:, j], kernel[:, j+1]
            root += np.outer(v, u) - np.outer(u, v)
        a = (root - eye) @ np.linalg.inv(root + eye)
        out.append((a - a.T) / 2)
    return codes, np.array(out)


class Tracker(nn.Module):
    def __init__(self, n, kind, fixed):
        super().__init__()
        self.n, self.kind = n, kind
        self.embed = nn.Embedding(n, n)
        self.decode = nn.Linear(n, n)
        self.raw = nn.Parameter(SCALE[kind] * torch.randn(5, n, n))
        if kind == "cayley2":
            self.raw2 = nn.Parameter(SCALE[kind] * torch.randn(5, n, n))
        self.bias = nn.Parameter(torch.zeros(5, n))
        if fixed:
            codes = torch.tensor(simplex(n), dtype=torch.float32)
            with torch.no_grad():
                self.embed.weight.copy_(codes)
                self.decode.weight.copy_(codes)
                self.decode.bias.zero_()
            for p in (self.embed.weight, self.decode.weight, self.decode.bias, self.bias):
                p.requires_grad_(False)

    def cayley(self, raw):
        skew = raw - raw.mT
        eye = torch.eye(self.n)
        return torch.linalg.solve(eye - skew, eye + skew)

    def matrices(self):
        if self.kind == "cayley1":
            return self.cayley(self.raw)
        if self.kind == "cayley_sq":
            c = self.cayley(self.raw)
            return c @ c
        if self.kind == "cayley2":
            return self.cayley(self.raw) @ self.cayley(self.raw2)
        v = F.normalize(self.raw, dim=-1, eps=1e-12)
        q = torch.eye(self.n).expand(5, -1, -1)
        for j in range(self.n):
            vj = v[:, j]
            q = q - 2 * (q @ vj.unsqueeze(-1)) * vj.unsqueeze(1)
        return q

    def forward(self, x, ops, keep=True):
        q = self.matrices()
        z = self.embed(x)
        zs = []
        for a in ops.T:
            z = torch.bmm(q[a], z.unsqueeze(-1)).squeeze(-1) + self.bias[a]
            if keep:
                zs.append(z)
        if keep:
            zs = torch.stack(zs, 1)
            return self.decode(zs), zs
        return self.decode(z), z


def build(task, seed, arm, bank):
    kind, fixed, _, _, exact = ARMS[arm]
    n = len(bank[0])
    torch.manual_seed(seed)
    model = Tracker(n, kind, fixed)
    if exact:
        codes, skew = exact_bank(bank)
        with torch.no_grad():
            model.embed.weight.copy_(torch.tensor(codes))
            model.decode.weight.copy_(torch.tensor(codes))
            model.decode.bias.zero_()
            model.bias.zero_()
            model.raw.copy_(torch.tensor(skew / 2))
            gen = torch.Generator().manual_seed(70000 + seed)
            for p in model.parameters():
                p.add_(.05 * torch.randn(p.shape, generator=gen))
    return model


def exact_model(bank):
    n = len(bank[0])
    model = Tracker(n, "cayley_sq", True)
    _, skew = exact_bank(bank)
    with torch.no_grad():
        model.raw.copy_(torch.tensor(skew / 2))
    return model


@torch.no_grad()
def evaluate(model, bank, sets):
    n = len(bank[0])
    row, raw = {}, {}
    px, pa, py = dataset(bank, [[i] for i in range(5)])
    p, z = model(px, pa)
    learned = p.argmax(-1).reshape(5, n)
    row["primitive"] = float((learned == torch.tensor(bank)).double().mean())
    raw["decoded_table"] = learned.tolist()
    emb = model.embed.weight
    off = ~torch.eye(n, dtype=torch.bool)
    pair = (emb[:, None] - emb[None]).square().sum(-1)[off]
    row["pair_rms"] = float((pair / n).mean().sqrt())
    row["min_pair"] = float(pair.min().sqrt())
    row["rms"] = float((z - model.embed(py)).square().mean().sqrt())
    row["rel_rms"] = row["rms"] / row["pair_rms"]
    row["bias_rms"] = float(model.bias.square().mean().sqrt())
    row["min_real_eig"] = float(torch.linalg.eigvals(model.matrices().double()).real.min())
    for key, seqs in sets.items():
        x, a, y = dataset(bank, seqs, all_steps=int(key) <= 48)
        start = time.perf_counter()
        if int(key) <= 48:
            logits, zs = model(x, a)
            pred = logits.argmax(-1)
            end, target = pred[:, -1], y[:, -1]
            if key == "48":
                row["depth"] = (pred == y).double().mean(0).tolist()
                drift = (zs - model.embed(y)).square().mean((0, 2)).sqrt()
                row["rel_drift"] = (drift / row["pair_rms"]).tolist()
        else:
            logits, _ = model(x, a, keep=False)
            end, target = logits.argmax(-1), y
        row["seconds_" + key] = time.perf_counter() - start
        raw[key] = end.tolist()
        row[key] = float((end == target).double().mean())
        fb = x
        for op in a.T:
            fb = learned[op, fb]
        row["feedback_" + key] = float((fb == target).double().mean())
        if key in ("12", "48"):
            wrong = model(x, (a + 1) % 5, keep=False)[0].argmax(-1)
            row["wrong_" + key] = float((wrong == target).double().mean())
    return row, raw


def fit(job):
    task, seed, arm, out = job
    cfg = design(task)
    bank = cfg["bank"]
    n = len(bank[0])
    if arm == "exact_cayley_sq":
        model = exact_model(bank)
        row = dict(task=task, seed=seed, arm=arm, steps=0, train_seconds=0.)
    else:
        _, _, steps, shift, _ = ARMS[arm]
        model = build(task, seed, arm, bank)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=.003)
        x, a, y = dataset(bank, TRIPLES)
        base = 30000 if steps == 300 else 40000
        draws = torch.randint(len(x), (steps, 32), generator=torch.Generator().manual_seed(base + seed))
        target = (y + int(shift)) % n
        start = time.perf_counter()
        for ids in draws:
            logits, z = model(x[ids], a[ids])
            loss = F.cross_entropy(logits.flatten(0, 1), y[ids].flatten())
            loss = loss + F.mse_loss(z, model.embed(target[ids]).detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
        row = dict(task=task, seed=seed, arm=arm, steps=steps, train_seconds=time.perf_counter() - start,
                   params=sum(p.numel() for p in params),
                   draws_sha256=hashlib.sha256(draws.numpy().tobytes()).hexdigest())
    metrics, raw = evaluate(model, bank, cfg["sets"])
    row.update(metrics)
    row["id"] = f"{task}-{seed}-{arm}"
    with gzip.open(out / (row["id"] + ".json.gz"), "wt") as f:
        json.dump(raw, f)
    return row


def run(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__)
    config = dict(tasks={t: design(t) for t in TASKS}, train=TRIPLES, seeds=list(SEEDS), lengths=LENGTHS,
                  arms={k: list(v) for k, v in ARMS.items()}, scale=SCALE, command=sys.argv,
                  torch=torch.__version__, python=sys.version, platform=platform.platform(),
                  hashes={p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for p in (here, here.parents[1] / "research/protocol007.md")})
    (out / "config.json").write_text(json.dumps(config), encoding="utf-8")
    jobs = [(t, 0, "exact_cayley_sq", out) for t in TASKS]
    jobs += [(t, s, arm, out) for t in TASKS for s in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(fit, jobs, chunksize=4))
    (out / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8)
