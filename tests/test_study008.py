import json
import tarfile
from pathlib import Path

import pytest
import torch

from scripts import verify008
from scripts.run008 import ScaleControl
from src import study007


@pytest.mark.parametrize("n", [17, 23])
def test_scale_pairing(n):
    for seed in study007.SEEDS:
        torch.manual_seed(seed)
        scaled = ScaleControl(n, "cayley_sq", False)
        torch.manual_seed(seed)
        squared = study007.Tracker(n, "cayley_sq", False)
        torch.manual_seed(seed)
        ordinary = study007.Tracker(n, "cayley1", False)
        for p, q in zip(scaled.parameters(), squared.parameters(), strict=True):
            assert torch.equal(p, q)
        assert torch.equal(scaled.matrices(), ordinary.matrices())
        assert not torch.equal(scaled.matrices(), squared.matrices())


def test_scale_replay(tmp_path):
    root = Path(__file__).resolve().parents[1] / "experiments"
    for study, checkpoint in [("007", "015"), ("008", "017")]:
        with tarfile.open(root / f"checkpoint{checkpoint}/study{study}-predictions.tar.gz") as archive:
            archive.extractall(tmp_path / study, filter="data")
    summary = verify008.verify(tmp_path / "007", tmp_path / "008")
    assert summary == json.loads((root / "checkpoint017/summary.json").read_text())
