"""Cayley approximation of the exact parity lift. All matrices act on columns."""
import json
import math

import numpy as np

from src.study006 import design


def make_lift(epsilon):
    bank = np.asarray(design("mod17")["bank"])
    n = bank.shape[1]
    basis = np.linalg.qr((np.eye(n) - 1/n)[:, :-1])[0]
    codes = np.vstack((basis.T, np.zeros(n)))
    exact, approx, skews = [], [], []
    for op in bank:
        target = np.zeros((n, n))
        target[:-1, :-1] = basis.T @ np.eye(n)[:, op] @ basis
        target[-1, -1] = round(np.linalg.det(target[:-1, :-1]))
        # Pair the even-dimensional -1 space and reduce each pi angle by epsilon.
        _, singular, vt = np.linalg.svd(target + np.eye(n))
        minus = vt[singular < 1e-10].T
        u, v = minus[:, ::2], minus[:, 1::2]
        q = (target + (1-math.cos(epsilon)) * (minus @ minus.T)
             + math.sin(epsilon) * (u @ v.T - v @ u.T))
        skew = np.linalg.solve(q+np.eye(n), q-np.eye(n))
        skew = (skew-skew.T)/2
        exact.append(target)
        approx.append(np.linalg.solve(np.eye(n)-skew, np.eye(n)+skew))
        skews.append(skew)
    return bank, codes, np.array(exact), np.array(approx), np.array(skews)


def repeated_negation(epsilon):
    bank, codes, exact, approx, skews = make_lift(epsilon)
    error = float(np.linalg.norm(exact-approx, ord=2, axis=(1, 2)).max())
    safe = math.ceil(1/(math.sqrt(2)*2*math.sin(epsilon/2))) - 1
    z = codes.copy()
    state = np.arange(len(bank[0]))
    for step in range(1, math.ceil(math.pi/epsilon)+2):
        z = approx[4] @ z
        state = bank[4, state]
        logits = codes.T @ z
        gaps = logits.max(axis=0) - logits[state, np.arange(len(state))]
        if gaps.max() > 1e-8:
            return dict(epsilon=epsilon, max_error=error, certified_steps=safe,
                        skew_norm=float(np.linalg.norm(skews, ord=2, axis=(1, 2)).max()),
                        first_strict_negation_error=step, start=int(gaps.argmax()),
                        gap=float(gaps.max()))
    raise RuntimeError("expected a strict wrong prediction")


if __name__ == "__main__":
    print(json.dumps([repeated_negation(e) for e in (.1, .03, .01, .003)], indent=2))
