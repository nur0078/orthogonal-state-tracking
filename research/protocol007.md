# Experiment 007 | Representability versus optimization (fixed before fitting)

## Question

Theorem 1 shows that a single ordinary Cayley transform per operation cannot execute any of the study tasks at any width, because each task has a generator whose centered action has eigenvalue −1. Does removing this obstruction, while keeping the parameter count fixed, improve learned execution? Does it give long-horizon execution beyond the training length of three?

## Parameterizations (width m = n, so the sign lift diag(U_a, det U_a) lies in SO(n))

- `cayley1`: Q_a = C(A_a) = (I − A_a)^{-1}(I + A_a). Cannot represent eigenvalue −1 at any finite parameter norm.
- `cayley_sq`: Q_a = C(A_a)^2. Same parameters and shapes as `cayley1`. Surjective onto SO(n) with ‖A_a‖₂ ≤ 1. Its Jacobian loses k(k−1) directions at targets with a −1 eigenspace of dimension 2k ≥ 4.
- `cayley2`: Q_a = C(A_a)C(A'_a). A submersion onto SO(n) everywhere. It has 5n(n−1)/2 more effective parameters, so it is a diagnostic rather than a matched arm.
- `householder`: product of n unit-normalized reflections. For odd n this covers O⁻(n), which contains diag(U_a, −det U_a). Same raw parameter count as `cayley1`.

Raw initialization: `cayley1` 0.02·N(0,1); `cayley_sq` 0.01·N(0,1), which matches ‖Q_a(0) − I‖ to first order on the same Gaussian draw; `cayley2` 0.01·N(0,1) per factor; `householder` N(0,1), because reflections are scale invariant in v.

## Tasks

Six doubly transitive tasks, each with five operations. Stratum A: `mod17`, `mod23`, and `perm23`, using the Study 006 banks. Stratum B: fresh banks drawn from `random.Random(7007)`, namely `aff17_7007`, `perm17_7007` and `perm23_7007`. Every task has a generator whose centered action has eigenvalue −1, so `cayley1` is obstructed on all six.

Training uses the 115 triples that avoid adjacent IDs (1, 3), with all three steps supervised. Test lengths are 4, 8, 12, 24, 48 and 600, with 32 sequences per length. Each test sequence's final map is absent from every training prefix and from every other test sequence. Lengths up to 48 use rejection sampling. Length 600 samples clean words directly, then applies the same map exclusion. All starts are used. There is no validation tuning: learning rate 0.003, batch size 32, AdamW and consistency weight λ = 1 are fixed from Study 006.

## Arms

Each (task, seed) block uses seeds 301–312, with 300-step draws from generator 30000 + seed and 1200-step draws from generator 40000 + seed. Draws and initial embeddings and decoders are shared across arms within a block.

| Arm | Steps | Notes |
|---|---:|---|
| `cayley1`, `cayley_sq`, `householder` | 300 | joint learning of codes, operators, biases and readout |
| `cayley2` | 300 | diagnostic, more parameters |
| `cayley_sq_shift` | 300 | negative control: consistency target shifted by one state, classification correct |
| `simplex_cayley1`, `simplex_cayley_sq`, `simplex_householder` | 300 | codes and readout frozen at the lifted simplex, biases zero; only operators learn |
| `exact_perturbed` | 300 | `cayley_sq` initialized at the exact solution with N(0, 0.05²) noise on all parameters |
| `cayley1_1200`, `cayley_sq_1200` | 1200 | budget diagnostic |
| `exact_cayley_sq` | 0 | analytic witness, one per task; must score 100% at every length |

## Estimand and decision rule

The primary estimand is the paired change in length-12 endpoint accuracy, `cayley_sq` minus `cayley1`. For each seed it is averaged equally over the six tasks. Inference uses a two-sided exact sign test over the 12 seed means and a paired seed bootstrap percentile interval (50,000 resamples, seed 7007). Calling the gain consistent requires p < 0.05 and a positive mean in both strata. Results for every other length, arm and contrast are secondary and exploratory, and are reported with the same statistics. The tasks are fixed, so the uncertainty covers initialization and minibatch draws only.

## Logged diagnostics

Primitive accuracy, one-step RMS residual, mean pairwise code distance (`pair_rms`), `rel_rms` = RMS / `pair_rms`, per-step relative drift and accuracy through length 48, decoded feedback, rotated operation IDs, bias RMS, minimum real eigenvalue of the learned Q_a, and timing. Predictions are archived. `scripts/verify007.py` regenerates tasks and splits, checks the draws and the exact witness, rescores the archived predictions, and recomputes the statistics.

## Scope

The study tests execution of supplied operation sequences on small permutation tasks. It makes no claims about plan discovery, language, or efficiency across architectures. Seed 201 diagnostics run before this protocol was written informed the arm list. They used different seeds and splits and are excluded from all reported statistics.
