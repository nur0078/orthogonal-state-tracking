import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

from scripts.verify006 import verify
from src.horizon import make_lift, repeated_negation
from src.study006 import TASKS, TRIPLES, dataset, design, mapping

ARCHIVE = Path(__file__).resolve().parents[1] / "experiments/checkpoint010"


@pytest.mark.parametrize("task", TASKS)
def test_prefix_disjointness_and_labels(task):
    cfg = design(task)
    bank = cfg["bank"]
    n = len(bank[0])
    seen = {mapping(bank, seq[:j]) for seq in TRIPLES for j in (1, 2, 3)}
    for length, size in ((4, 32), (7, 64), (12, 64)):
        seqs = cfg["sets"][str(length)]
        assert len(seqs) == size
        _, _, labels = dataset(bank, seqs)
        for i, seq in enumerate(seqs):
            assert len(seq) == length and (1, 3) not in zip(seq, seq[1:])
            sig = mapping(bank, seq)
            assert sig not in seen
            seen.add(sig)
            assert torch.equal(labels[i*n:(i+1)*n, -1], torch.tensor(sig))


def test_lift_and_finite_witness():
    bank, codes, exact, near, skew = make_lift(.003)
    for op, q, approx, a in zip(bank, exact, near, skew):
        np.testing.assert_allclose(q @ codes, codes[:, op], atol=1e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(17), atol=1e-12)
        assert np.linalg.det(q) == pytest.approx(1)
        np.testing.assert_allclose(a.T, -a, atol=1e-12)
        assert np.linalg.norm(q-approx, 2) <= 2*np.sin(.003/2)+1e-12
    result = repeated_negation(.003)
    assert result["certified_steps"] == 235
    assert result["first_strict_negation_error"] == 524


def test_raw_archive(tmp_path):
    path = ARCHIVE / "predictions.tar.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (ARCHIVE / "raw.sha256").read_text().split()[0]
    with tarfile.open(path) as archive:
        archive.extractall(tmp_path, filter="data")
    run = tmp_path / "study006"
    for name in ("config", "tuning", "selection", "results"):
        assert (run / f"{name}.json").read_bytes() == (ARCHIVE / f"{name}.json").read_bytes()
    summary = verify(run)
    assert json.loads(json.dumps(summary)) == json.loads((ARCHIVE / "summary.json").read_text())
    assert summary["primary"]["sign_test"]["p"] == 2/4096
    for name, digest in json.loads((run / "config.json").read_text())["hashes"].items():
        source = ARCHIVE.parents[1] / ("src" if name.endswith(".py") else "research") / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
