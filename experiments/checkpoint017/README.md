# Study 008 scale control

[Protocol](../../research/protocol008.md) and [runner](../../scripts/run008.py) frozen at 079f93b. The tar contains environment.json, results.json and 72 compressed prediction records. Task definitions, splits, ordinary and squared control fits come from [checkpoint015](../checkpoint015). The summary reports accuracies in percent and differences in percentage points. Only the squared minus scaled contrast at length 12 was primary for this follow-up. Use the repository [CPU instructions](../../README.md#reproduce-the-report).

CPU rerun with two workers from the repository root, after extracting the 007 archive to `runs/replay007` as shown in [checkpoint015](../checkpoint015).

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.run008 runs/refit008
python -m scripts.verify008 runs/replay007 runs/refit008 > runs/refit008-summary.json
cmp experiments/checkpoint017/summary.json runs/refit008-summary.json
```

No archived weights are required. The worker substitutes the scaled transition inside the unchanged 007 runner. The score check recomposes the gold endpoints, checks draw hashes and verifies all 216 records. Model replay may vary across numerical environments. Compare predictions and scores, since gzip timestamps and timings vary.
