# When every step is right but the sequence goes wrong

**[Read the technical report (PDF)](paper/finite-execution.pdf)** · [Reproduce the figures](#reproduce-the-report) · [Explore the evidence](experiments/README.md)

*Finite success and exact execution in orthogonal state trackers*

Technical report v1.0 · 13 December 2026 · Not peer reviewed

Imagine a counter that wraps around at 17. Start at 4, add 3, double the result, then negate it. The counter visits **4 → 7 → 14 → 3**. A recurrent model has to carry the state forward as it reads each instruction.

We trained models on sequences of three operations. With squared Cayley transitions and 300 training updates, **all 72 trained models got every individual transition right** when given the correct starting state. Yet after 600 operations their mean accuracy was **5.16%**. Uniform guessing would score 5.12%.

Why did those same models fail? An intermediate vector can land on the right side of a classification boundary and still be a poor input to the next operation. We checked what happens when we decode each intermediate prediction and feed its state embedding back in. For those 72 models, the recovered transition tables were exact. With that reset, correctness follows for any length by induction. Without it, the continuous trajectory can drift.

## What changed when we squared the transition?

The ordinary Cayley transform converts a skew-symmetric matrix into an orthogonal update. It preserves distances but cannot reverse a direction exactly. Each of our six tasks requires at least one such reversal for perfect execution at every length. The [proof](paper/finite-execution.pdf) explains why an affine classifier cannot work around that restriction, even with extra hidden dimensions.

Squaring each transform makes the required transitions reachable at the tested width. We kept the same number of learned parameters, batches and updates in the primary comparison. Squaring costs an extra matrix multiplication.

![Endpoint accuracy at six lengths. At 300 updates the squared model leads at length 12 but all three models approach chance by 600. At 1,200 updates the squared model reaches 48.11% at 600.](paper/horizons.svg)

| Test length | Training updates | Ordinary | Squared | Paired gain in percentage points (95% interval) |
|---:|---:|---:|---:|---:|
| **12** | **300** | **9.66%** | **64.01%** | **+54.35 [49.92, 58.70]** |
| 48 | 300 | 5.11% | 10.07% | +4.95 [3.21, 6.99] |
| 600 | 300 | 5.11% | 5.16% | +0.05 [−0.19, 0.32] |
| 600 | 1,200 | 5.15% | 48.11% | +42.96 [32.79, 53.54] |

The first row was the primary test. All 12 seed averages improved across the six fixed tasks (two-sided exact sign test, *p* = 0.000488). The intervals resample seeds and do not cover uncertainty about new tasks or test sets. Each length uses different unseen final permutations. The other rows are exploratory.

## How much came from optimization?

Squaring also changes the sensitivity of the update to its parameters. In [Study 008](research/protocol008.md) we rescaled the ordinary transform to match the squared transform locally around zero. Its 12-step accuracy rose to **27.10%**, even though the set of reachable matrices stayed the same. The squared model still led by **36.91 points** (95% interval 33.88–39.95). This follow-up reused the original tasks, seeds and comparison fits. The remaining difference could reflect both representation and optimization.

Both 5.16% and 48.11% at length 600 came from squared Cayley. The longer runs used a separate batch stream and four times as many updates. The 1,200-update comparison between ordinary and squared Cayley used matched batches.

The longer training run gives a second warning. Of 72 squared models, 45 were perfect on the length-48 test and only two were perfect at 600. Even a perfect test can be misleading. We constructed an ordinary Cayley model guaranteed to succeed on **every word through 235 steps**. Repeated negation produces a strict error at step 524.

**The practical lesson** is to test the transition table, the continuous trajectory and the long-horizon endpoint separately. Each answers a different question. These experiments concern supplied operations on 17 or 23 states. They do not establish that a model can discover plans or generalize to language.

## Reproduce the report

Run from the repository root on Linux with Python 3.12. The replay uses archived predictions and requires no training, cloud credentials or GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
bash scripts/setup-cloud.sh
python -m pip install numpy==2.3.5 matplotlib==3.10.8 typst==0.15.2
bash scripts/replay_report.sh
python -m pytest -q
python -m src.horizon
python -m scripts.report
```

The replay checks archive hashes, recomputes scores and compares all three summaries. It writes to a fresh directory under `runs/`. The last command regenerates the three SVG figures and [PDF](paper/finite-execution.pdf) from the archived results and [Typst source](paper/finite-execution.typ). The [experiment registry](experiments/README.md) includes CPU retraining instructions, numerical environment details and limits on what predictions can verify.

| Study | Question | Protocol | Evidence |
|---|---|---|---|
| 006 | Does stronger consistency help? | [Design](research/protocol006.md) | [306 fits](experiments/checkpoint010) |
| 007 | Does removing the spectral restriction help? | [Design](research/protocol007.md) | [792 fits and six exact controls](experiments/checkpoint015) |
| 008 | How much does local scale matter? | [Design](research/protocol008.md) | [72 additional fits](experiments/checkpoint017) |

## Technical feedback

We welcome proof critiques, independent replications and related work. In particular, can you identify an earlier result with the same all-start decoding assumptions, or a control that isolates representability from optimization? [Open an issue](https://github.com/nur0078/orthogonal-state-tracking/issues/new) with the relevant theorem, figure or reproduction command.

[Source and citation notes](paper/sources.md)
