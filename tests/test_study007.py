import numpy as np
import pytest
import torch

from src import study007 as s


@pytest.mark.parametrize("task", s.TASKS)
def test_disjoint_maps_and_obstruction(task):
    cfg = s.design(task)
    bank = cfg["bank"]
    n = len(bank[0])
    seen = {s.mapping(bank, q[:i]) for q in s.TRIPLES for i in (1, 2, 3)}
    for length in s.LENGTHS:
        seqs = cfg["sets"][str(length)]
        assert len(seqs) == 32
        for q in seqs:
            assert len(q) == length and (1, 3) not in zip(q, q[1:])
            key = s.mapping(bank, q)
            assert key not in seen
            seen.add(key)
    basis = s.simplex(n)[:, :-1]
    minus = [np.sum(np.abs(np.linalg.eigvals(basis.T @ np.eye(n)[:, op] @ basis) + 1) < 1e-7) for op in bank]
    assert max(minus) > 0  # ordinary Cayley is obstructed at every width


@pytest.mark.parametrize("task", s.TASKS)
def test_exact_witness(task):
    cfg = s.design(task)
    _, skew = s.exact_bank(cfg["bank"])
    assert np.abs(skew + skew.transpose(0, 2, 1)).max() < 1e-12
    assert np.linalg.norm(skew, 2, axis=(1, 2)).max() <= 1 + 1e-9
    row, _ = s.evaluate(s.exact_model(cfg["bank"]), cfg["bank"], cfg["sets"])
    assert all(row[str(k)] == 1.0 for k in s.LENGTHS)


def test_matched_parameters():
    counts = {}
    for kind in ("cayley1", "cayley_sq", "householder"):
        counts[kind] = sum(p.numel() for p in s.Tracker(17, kind, False).parameters())
    assert len(set(counts.values())) == 1 == len({counts["cayley1"]})
    m = s.Tracker(17, "householder", False).matrices().detach()
    torch.testing.assert_close(m.mT @ m, torch.eye(17).expand_as(m), atol=1e-5, rtol=0)
    assert torch.allclose(torch.linalg.det(m), -torch.ones(5), atol=1e-4)
