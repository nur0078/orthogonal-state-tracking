# Experiment registry

Start with the [CPU setup and replay](../README.md#reproduce-the-report). The report uses Studies 006–008. Training is optional. Run commands from the repository root, choosing fresh output directories for refits.

## Study 006 · predictive consistency

[Protocol](../research/protocol006.md) · [Summary](checkpoint010/summary.json) · [Predictions](checkpoint010/predictions.tar.gz)

Checkpoint 010 includes 54 tuning and 252 final fits. The archive expands into `study006/`. The replay script adds the archived JSON configuration and results before rescoring. To train again with four CPU workers, run

```bash
python -m src.study006 runs/new006 4
python -m scripts.verify006 runs/new006 > runs/new006/summary.json
cmp runs/new006/summary.json experiments/checkpoint010/summary.json
```

## Studies 007 and 008 · parameterization and scale

- [Study 007 archive and refit](checkpoint015) preserves all payloads from run 49076294044. Checkpoint 016 independently replayed the predictions. The experiment used Python 3.12.16 and PyTorch 2.10.0+cpu.
- [Study 008 archive and refit](checkpoint017) adds 72 scaled single-transform fits paired with the original sample. The CPU follow-up used Python 3.12.14, PyTorch 2.10.0+cpu and NumPy 2.3.5.

Endpoints and discrete feedback can be recovered from the Study 007 and 008 predictions and tables. Rotated-ID scores, timings and intermediate latent trajectories are logged diagnostics. The archives omit learned weights. A fresh fit can vary with the numerical environment.

## Provenance

This public snapshot contains the material for Studies 006–008. Historical commit IDs refer to the original development repository. For Study 006 the launch path is relative and the public archive omits machine-specific ownership metadata. All compressed prediction files were compared byte for byte with their originals. The public checksum covers the repacked archive. The original tarball had SHA-256 `36ea8da14ca2628fefdb1dbe6da82d01663d6d781f53dc2e818c43ec771cbb3b`. The Study 007 and 008 archives are unchanged.
