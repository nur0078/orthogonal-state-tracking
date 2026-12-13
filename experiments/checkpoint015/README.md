# Study 007 evidence

Development run 49076294044 at 35fe0979bd05d2db87e9b3fd2b40094abd42ee7f, branch research/execute-007. GitHub artifact checkpoint007-verified (16659788766), 3,245,235 ZIP bytes, SHA-256 d7096593dda402c5c18da05a4dd407b5e4a6c4fbeac545d2d511633260157894. Preserved all three payloads unchanged, flattening verified007/summary.json here. The inner tar also includes this summary. Run from repository root after CPU setup.

```bash
(cd experiments/checkpoint015 && sha256sum -c study007-predictions.sha256)
mkdir -p runs/replay007
tar xzf experiments/checkpoint015/study007-predictions.tar.gz -C runs/replay007
python -m scripts.verify007 runs/replay007 --out runs/recomputed007.json
cmp runs/replay007/summary.json experiments/checkpoint015/summary.json
cmp runs/recomputed007.json experiments/checkpoint015/summary.json
```

The frozen verifier recomputes endpoint scores and paired statistics. Latent metrics and timings are training logs. Files contain predictions, not weights. The six seed-zero records are analytic controls, leaving 792 fitted models.

Run `python -m scripts.audit007 runs/replay007` for seed-based reconstruction of the banks, word sets and draw hashes, integer sign checks, orbit and even-cycle checks, primitive scores and all decoded feedback scores. The audit checks source and protocol hashes. Rotated-ID results and intermediate trajectories are logged only. To refit on CPU use `python -m src.study007 runs/refit007 2` then `python -m scripts.verify007 runs/refit007 --out runs/refit007/summary.json`. Timings and floating-point results may vary.
