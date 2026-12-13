#set document(title: "Finite success and exact execution in orthogonal state trackers", date: datetime(year: 2026, month: 12, day: 13))
#set page(paper: "a4", margin: (x: 23mm, y: 23mm), numbering: "1", header: [
#set text(size: 8pt, fill: rgb("#426574"))
FINITE STATE TRACKING #h(1fr) TECHNICAL REPORT   /   13 DECEMBER 2026
#v(-3pt)
#line(length: 100%, stroke: .5pt + rgb("#c3d6da"))])
#set text(size: 10.8pt, lang: "en")
#set par(justify: true, leading: .64em)
#set heading(numbering: "1.")
#show heading: set text(fill: rgb("#154759"))
#let accent = rgb("#00796b")
#let refitem(url, body) = block(above: 6pt, below: 6pt)[#link(url, text(fill: accent, body))]
#show figure.caption: set text(size: 9.4pt, fill: rgb("#264d5d"))
#text(size: 24pt, weight: "bold", fill: rgb("#154759"))[Finite success and exact execution #linebreak()in orthogonal state trackers]
#v(4pt)

*Abstract.* A recurrent model can classify every individual operation correctly and still fail when it applies those operations in sequence. We characterize when affine isometries with an affine classifier can decode every nonempty word from every start. For doubly transitive permutation actions, the transitions must contain a common copy of the centered action. This condition also suffices. It rules out a single ordinary Cayley transform per operation at any finite width on six fixed tasks. Squaring the transform removes the obstruction. After 300 updates on triples, mean accuracy at length 12 rose from 9.66% to 64.01% (paired gain 54.35 percentage points, 95% seed bootstrap interval 49.92–58.70). Matching local parameter scale reduced the gain to 36.91 points. At length 600 both original models were near chance. After 1,200 updates the squared model reached 48.11%. These comparisons leave the effects of global optimization geometry and exact representability intertwined.

#figure(image("horizons.svg", width: 100%), caption: [The panels compare training budgets. Each point averages final-state accuracy over 32 words per task and every starting state, then equally over tasks and seeds. Lengths are shown as categories. Each uses a different set of final permutations.])

#block(fill: rgb("#ebf5f2"), inset: 10pt, width: 100%)[
*Why the distinction matters.* At 300 updates, every squared model in the primary comparison recovered its complete one-step table. Resetting to the predicted state's embedding after each operation would therefore execute any word correctly. Carrying the continuous vector forward gave just 5.16% at length 600. The distinction lies in what the recurrence passes to the next step.
]
#pagebreak()
= Exact execution from every start

Consider a counter modulo 17. Starting at 4, adding 3, multiplying by 2 and negating gives $4 arrow.r 7 arrow.r 14 arrow.r 3$. The tracker sees the start and each operation in order. It must identify the final state. We ask when one fixed set of transitions can do this for every start and every possible sequence length.

Can a tracker classify every word correctly without transporting a designated set of state embeddings exactly? An affine classifier can assign the same symbol to many hidden states. We therefore constrain only the ranking of its output logits.

*Model.* Let the $n >= 2$ states be acted on by permutation matrices $P_a$ for a finite nonempty alphabet. A supplied word $w=a_1 dots a_k$ acts by $P_w=P_(a_k) dots P_(a_1)$. The set of transitions is called a bank. The tracker has arbitrary start codes $x_s in RR^m$, updates $z arrow.r Q_a z+b_a$ with $Q_a$ real orthogonal, and logits $D z + h$. It receives no further access to the initial state, word length or past inputs. Success means that the correct logit is strictly largest, for every start and every nonempty word. Products $Q_w$ and $U_w$ follow the same order as $P_w$. All theoretical statements use exact real arithmetic.

*Geometry.* Let $d=n-1$, and let $B$ be an $n times d$ orthonormal basis matrix for the subspace perpendicular to the all-ones vector. Put $U_a=B^top P_a B$. We say that the bank contains the centered action when there is a matrix $J$ with $J^top J=I_d$ and $Q_a J=J U_a$ simultaneously for all generators.

#block(fill: rgb("#ebf5f2"), inset: 10pt, width: 100%)[
*Theorem 1.* Suppose the generated group acts transitively on ordered pairs of distinct states. For fixed $Q_a$, some choice of start codes, biases and affine readout succeeds on all nonempty words if and only if the bank contains the centered action. Necessity also holds for weakly correct rankings with at least one strict comparison somewhere.
]

In particular $m>=d$, and at equality each generator must have the same determinant and spectrum as its true centered action. At larger width only the common invariant subspace is constrained. The result applies to a single time-homogeneous bank with an affine readout. Nonlinear recurrences, discrete resets, additional layers and word-dependent parameters lie outside its scope.

== Why the same subspace must work for every operation

The simplex construction is easy to visualize for three states. Place their codes at the vertices of an equilateral triangle centered at the origin. A cyclic permutation rotates the triangle and a transposition reflects it. Both act on the same plane. In higher dimensions, matching the eigenvalues of each transition separately leaves open whether they act on one shared copy of the simplex.

The difficulty in proving necessity is that the classifier only ranks scores. An entire region can decode to a single state, and positive margins can approach zero along longer words. We first remove translations by comparing all starts together. Weakly correct rankings then bound the size of the centered score matrix by a sum of correct-class advantages. If there is no shared copy, averaging over random suffixes drives that sum toward zero. A finite set of prefixes spanning the reachable space gives a conflicting positive lower bound. This argument also yields a length bound for a failing word.

#pagebreak()
= Proof and finite failure bound

*Sufficiency.* Use $x_s=J B^top e_s$, zero biases and $D=B J^top$. Logits are the correct one-hot vector minus its mean, with unit margin.

*Centering.* Let $H=B B^top$, $W=B^top D$ and $X=[x_1 dots x_n] B$. Write $S_w$ for the matrix of logits with rows indexed by classes and columns by starts. Translation at the end of a word is common to every column. Since the targets form a permutation, the sum of true logits minus their respective column means is
$ F(w)=tr(P_w^top H S_w)=tr(U_w^top W Q_w X). $
Here $H S_w H=B W Q_w X B^top$. If every start is weakly correct, the gap matrix $G_(i s)=(S_w)_(w(s),s)-(S_w)_(i s)$ is entrywise nonnegative, with sum $n F(w)$. Since $H G H=-H S_w H$ and each $H e_i e_s^top H$ has Frobenius norm $d/n$, the triangle inequality gives
$ norm(W Q_w X)_F <= d F(w). $ <gap>
This inequality uses no exact transport assumption or uniform margin.

*Contraction.* On $d times m$ matrices define $T(M)=(M+ "avg"_a U_a^top M Q_a)/2$ with uniform averaging. The identity and each map $M arrow.r U_a^top M Q_a$ preserve Frobenius norm. If the induced norm $rho$ of $T$ equals one, compactness of the unit sphere and equality in the triangle inequality give a nonzero $M$ with $M Q_a=U_a M$ for every $a$. Then $M M^top$ commutes with the centered action. Its lift $B M M^top B^top$ has constant diagonal and constant off-diagonal entries by double transitivity, and annihilates the ones vector. Thus $M M^top=c I_d$ with $c>0$, giving $J=M^top / sqrt(c)$. Without containment we therefore have $rho<1$.

*Rank-deficient codes.* Restrict the latent space to the span $R$ of the columns of all $Q_p X$, including the empty prefix. This space is invariant under each orthogonal generator and its inverse. Only this space affects the doubly centered scores and $F$. If $R$ is zero or $W$ vanishes there, $F$ vanishes identically, and weak correctness forces every gap to vanish. Otherwise take orthonormal coordinates on $R$ of dimension $r$, restricting $W,Q,X,T$ accordingly. Take prefixes $p$ of lengths zero through $r-1$ and let $C$ concatenate the matrices $Q_p X$. These span $R$. The span increases in dimension until it is invariant, starting with dimension at least one. Thus $C$ has full row rank.

*Finite witness.* Let $N$ count the prefixes and set $b=sigma_"min"(C) norm(W)_F / d > 0$. For any common suffix $v$ of positive length, weak correctness of all $p v$ and the gap inequality imply
$ sum_p F(p v) >= norm(W Q_v C)_F / d >= b. $
Choose $v$ to begin with any fixed letter $a$ followed by $L$ independent lazy steps, each either skipped with probability one half or chosen uniformly from the alphabet. The expectation of $U_v^top W Q_v$ is $U_a^top T^L(W) Q_a$. Cauchy–Schwarz bounds the expected sum above by $N norm(W)_F norm(X)_F rho^L$. As soon as this is below $b$, some word of length at most $r+L$ has a strictly higher competing logit. This proves necessity and gives a conservative finite bound. A spanning subset of prefixes suffices throughout.

#pagebreak()
= The Cayley restriction

On states modulo 17, addition by one and multiplication by three generate the affine group. Indeed $3^8=-1$ modulo 17, so three has order 16. Translations together with every nonzero multiplier send any ordered pair of distinct points to any other. Multiplication by three is a 16-cycle fixing zero, hence its centered determinant is negative. At width 16, special orthogonal banks cannot execute every word. Following the sign-coordinate lift of Shikder et al., at width 17 the bank $Q_a="diag"(U_a,det U_a)$ is special orthogonal and executes exactly by Theorem 1.

For any finite real skew matrix $A$, the ordinary Cayley update $Q=(I-A)^(-1)(I+A)$ satisfies $Q+I=2(I-A)^(-1)$. It cannot have eigenvalue $-1$. The centered action of negation has eight such eigenvalues, from its eight disjoint swaps. Consequently *no finite width* with this ordinary parameterization can implement strict all-word decoding on this task. Adding a dimension fixes the determinant obstruction for general special orthogonal matrices, but the spectral restriction remains for ordinary Cayley matrices. A signed or multi-factor parameterization requires a separate analysis.

== Why finite tests can miss the obstruction

Start with the width-17 special orthogonal lift above. Its minus-one eigenspaces are even dimensional. Replace each pair of minus-one directions by a planar rotation through $pi-epsilon$ for $0<epsilon<pi/2$, keeping all other directions fixed. Each new matrix admits a finite skew Cayley parameter by the inverse formula $(Q-I)(Q+I)^(-1)$. Its distance in operator norm to the original is at most $2 sin(epsilon/2)$. Applying the perturbation argument of Shikder et al., telescoping bounds the state error after $L$ steps by $2 L sin(epsilon/2)$ for the unit-bounded simplex codes. The distance to the closest separating hyperplane is $1/sqrt(2)$. Taking the bound strictly below this margin certifies every start and every word through $L$.

#align(center)[#table(columns: 4, align: (left,right,right,right), stroke: (x: none, y: .4pt + luma(190)), fill: (_, y) => if y == 0 { rgb("#ebf5f2") }, inset: 5pt,
  [Angle error], [Max. skew norm], [Guaranteed steps], [Negation failure],
  [0.100], [19.98], [7], [16],
  [0.030], [66.66], [23], [53],
  [0.010], [200.00], [70], [158],
  [0.003], [666.67], [235], [524],
)]
*Table 1.* Analytic guarantee and first observed strict error on the repeated-negation word in double precision. The guarantee applies to all words. The last column supplies one failing word and does not minimize over words. The construction uses known operations, with no training.

By decreasing $epsilon$ one obtains success through any prescribed finite horizon with the same width. On a swapped pair, the difference of its codes lies in the minus-one space. After correcting for the true alternating sign, its component along the original difference is proportional to $cos(L epsilon)$. When this becomes negative, both starts cannot be correct against each other. Thus a long perfect prefix can coexist with an explicit later failure. The construction does not provide a uniform bound on parameter norms as the horizon grows.

#pagebreak()
= Paired study of predictive consistency

We test a finite-horizon question separately. Given the correct successor $s_t$, train with mean stepwise classification loss plus $lambda$ times mean squared coordinate error to the current embedding of $s_t$, stopping gradients through that target. The classifier, embeddings and transitions are learned jointly. For the primary comparison only $lambda$ changes. Reusing the online embedding does not constitute a full predictive world-model architecture.

*Populations.* Use addition by 1 and 3, multiplication by 2 and 3, and negation modulo 17 or 23. A third task fixes five random permutations of 23 states. The alphabet is indexed from zero in that order. Train on 115 triples omitting the consecutive IDs (1,3). Include every start in the pool. Exclude all maps implemented by eligible training prefixes and sample previously unused maps sequentially for lengths 4, 7 and 12 (32, 64, 64 maps). One sequence per map, every start, no held pair. These populations are disjoint by final function within the study. The test is conditional on these particular sets. We make no claim of disjointness from historical modular tasks.

*Training.* Per task, each of 12 seeds pairs initial parameters and draws across five Cayley arms. Width is state count minus one. AdamW uses learning rate 0.003 for 300 updates of 32 triples, giving 28,800 step labels. The zero-weight arm retains classification at every step. A negative control targets embeddings shifted cyclically by one state while preserving the correct class labels. Two GRU baselines use endpoint or trace supervision. We choose learning rate from 0.003 and 0.01 and trace weight from 0 and 1 by mean length-four accuracy on three separate seeds. The endpoint GRU uses only final-step cross-entropy. Equal updates do not match recurrent and bank FLOPs. The primary arms use the same graph, shapes and supervision.

#align(center)[#table(columns: 4, align: (left,right,right,right), stroke: (x: none, y: .4pt + luma(190)), fill: (_, y) => if y == 0 { rgb("#ebf5f2") }, inset: 4pt,
  [Model or condition], [Mod 17], [Mod 23], [Perm 23],
  [Cayley, 0], [5.90], [4.39], [5.46],
  [Cayley, 0.1], [6.22], [4.72], [5.97],
  [Cayley, 1], [7.96], [6.97], [9.90],
  [Cayley, 10], [7.84], [7.45], [8.79],
  [Cayley, shifted target], [5.64], [4.56], [4.66],
  [GRU, endpoint], [5.95], [4.26], [4.33],
  [GRU, trace], [7.03], [4.70], [4.44],
  [Uniform expectation], [5.88], [4.35], [4.35],
)]
*Table 2.* Mean final accuracy (%) at length 12. Per-seed results and raw predictions accompany the report.

*Primary test.* The protocol fixed before fitting compared weights 1 and 0.1. From unrounded scores the gains were 1.74, 2.25 and 3.92 percentage points. All 12 equal-task seed averages improved (two-sided exact sign test, $p=2/2^12=0.000488$). The mean gain was 2.64 points (descriptive 95% percentile interval 2.35–2.94, 50,000 paired seed resamples). This test assumes independent seed blocks and an equiprobable sign under the null. The interval excludes uncertainty over tasks and splits. The local protocol was not externally preregistered.

#pagebreak()
= What consistency changes

#figure(image("depth.svg", width: 100%), caption: [Mean state accuracy through the length-12 sequences. Bands show the minimum and maximum across seeds. Dotted lines show uniform guessing. Earlier prefixes can implement training maps.])

*What the gain means.* Stronger alignment helped at the measured horizon, with substantial decay from earlier steps. The correctly targeted weight-1 Cayley arm averaged over 99% primitive accuracy on each task. A table built from the sampled supervised transitions covers every primitive on every final seed and therefore executes all sequences exactly by induction. Simply decoding the learned weight-1 primitive table and feeding predictions back achieved 90.10%, 99.21% and 100% at length 12. This intervention changes state access. It does not identify a unique cause for errors. Rotating operation IDs at inference reduced weight-1 accuracy to 6.23%, 4.29% and 4.22%. Some rotated sequences can produce the correct answer by coincidence.

*Limits.* The experiment tests execution of supplied plans in small, fully observed domains. It provides no evidence of search savings, language transfer or generalization across independently sampled tasks. The exact obstruction does not quantify typical accuracy at length 12. Appendix A verifies the group assumptions for all three tasks. Changing latent scale and inversely scaling decoder weights can preserve logits while changing raw squared error. The loss weight comparison is conditional on the specified training recipe. Larger weights did not yield monotonic gains.

*What the loss measures.* Let $E$ denote the embedding table, $s_t$ the true state, $z_t$ the recurrent vector and $"sg"$ the identity with zero derivative during backpropagation. For a training triple, the objective is
$ cal(L) = 1/3 sum_(t=1)^3 ( - log p(s_t | z_t) + lambda/m norm(z_t - "sg"(E(s_t)))^2 ). $
Here $p$ is the softmax of the affine logits. Each step supplies a target, but the next step takes the continuous $z_t$ as input. The model receives no intermediate state labels at test time.

*From consistency to coverage.* A model may learn a usable one-step table while moving away from its learned codes on the next step. Even an exact table cannot certify its continuous trajectories. The ordinary Cayley map adds a separate mathematical constraint. Study 007 changes the parameterization while keeping the weight fixed. It also changes width and test populations relative to Study 006, so comparisons across studies cannot identify the effect of width.

#pagebreak()
#include "results.typ"
#pagebreak()
= A local scale control

Study 008 asks how much of the observed difference survives a change of coordinates within the obstructed family. With the same raw initialization as the squared arm, replace its transition by $C(2A)$. This gives the original ordinary arm's initial matrices, but doubles the argument scale throughout training. Near zero the geometric series gives
$ C(2A) = I + 4 A + 8 A^2 + 16 A^3 + O(norm(A)^4), $
$ C(A)^2 = I + 4 A + 8 A^2 + 12 A^3 + O(norm(A)^4). $
The derivatives agree through second order at zero. Their Jacobians can already differ at the sampled nonzero initialization. Scaling by two leaves the set of reachable matrices unchanged for the ordinary chart.

*Paired sensitivity analysis.* We froze this comparison after inspecting Study 007. We fit 72 scaled models with the same 300 updates and reused the archived ordinary and squared results. At 12 steps the scaled arm averaged 27.10%, gaining 17.44 points over ordinary (15.65–19.51). Squared still gained 36.91 points over scaled (33.88–39.95, 12 positive signs, $p=0.000488$), with stratum means of 39.92 and 33.90. At 600 steps the residual was −0.09 points (−0.29 to 0.13, $p=0.388$). The decision rule and resampling match Study 007. Reusing seeds and tests makes this a sensitivity check within the same sample.

*Seed variation in Study 007.* At 1200 updates, 45 of 72 squared fits were perfect on the 48-step test. Only two were perfect on the 600-step test (mod17 seed 307 and the new affine bank seed 302). On perm23, all 12 were perfect at 48 but their 600-step scores ranged from 5.7% to 94.8%. Even the noisy-solution arm made one error at 48 despite a mean that rounds to 100% at two decimal places. These are different test sets, so they do not locate a first failing step.

*Conclusion.* Rescaling the ordinary model alone gained 17.44 points without changing which matrices it could reach. The remainder compares maps with different global derivatives and reachable sets. No part of that remainder can be uniquely attributed to removing the spectral obstruction from these comparisons alone. The theorem specifies what an exact solution must contain. Which solutions training reaches depends strongly on the parameterization, the initial state geometry and the update budget. Even a perfect finite score leaves the all-word question open.

*Evidence and reproducibility.* The #link("https://github.com/nur0078/orthogonal-state-tracking")[companion repository] contains frozen protocols 006–008, splits, fit records, endpoint predictions and CPU replay commands. Study 007 ran at commit #raw("35fe0979") and Study 008 was frozen at #raw("079f93b"). We checked the archived predictions against recomputed targets, reconstructed draw hashes and decoded feedback, and reproduced one squared fit (mod17, seed 301) including all predictions. Rotated-ID scores and latent trajectories remain logged diagnostics. Training used float32 on CPU with PyTorch 2.10.0. Exact-arithmetic results concern the mathematical model.

#pagebreak()
= Related work

Helfrich, Willmott and Ye (2018) describe the excluded eigenvalue of the ordinary Cayley chart and introduce diagonal signs. The issue here is why an affine classifier must encounter that restriction even when it can assign many vectors to one class. Grazzi et al. (2025) analyze negative eigenvalues and generalized reflections. Siems et al. (2025) study products of generalized Householder updates. Our reflection control uses a fixed number of orthogonal reflections per letter. Shakerinava et al. (2026) analyze diagonal recurrences in finite precision. Our matrices can be dense and noncommuting.

Shikder et al. (2026) study representations in recurrent memory and group word problems. All-start predictions jointly determine a permutation, so a comparison with group readout is relevant. Our criterion requires an isometric copy of a specified representation inside the transition bank. An abstract group quotient alone would be weaker. For instance, the cyclic group of planar quarter turns maps onto the two-element group, yet a quarter turn has no real minus-one direction. This observation concerns quotients alone. We make no priority claim over earlier characterization results.

Ye et al. (2021) use detached targets for consistency in a richer predictive model. Here labels identify the target codes directly. Chung et al. (2026) emphasize error along discriminative directions, which cautions against reading the total drift in Section 7 as a decision margin. These experiments concern supplied words and fully observed starts. They do not test search, language transfer or new task populations.

#heading(numbering: none)[References]
#refitem("https://arxiv.org/abs/2605.07755")[Chung, Choi and Kim (2026). Rethinking State Tracking in Recurrent Models Through Error Control Dynamics.]
#refitem("https://arxiv.org/abs/2411.12537")[Grazzi et al. (2025). Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues. ICLR.]
#refitem("https://proceedings.mlr.press/v80/helfrich18a.html")[Helfrich, Willmott and Ye (2018). Orthogonal Recurrent Neural Networks with Scaled Cayley Transform. ICML.]
#refitem("https://arxiv.org/abs/2603.01959")[Shakerinava et al. (2026). The Expressive Limits of Diagonal SSMs for State-Tracking. ICLR.]
#refitem("https://arxiv.org/abs/2611.17162")[Shikder et al. (2026). Symmetry in Time: A Representation Theory of Linear Recurrent Memory.]
#refitem("https://arxiv.org/abs/2502.10297")[Siems et al. (2025). DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products.]
#refitem("https://arxiv.org/abs/2111.00210")[Ye et al. (2021). Mastering Atari Games with Limited Data. NeurIPS.]
#v(9pt)
*Report status.* Technical report, version 1.0. This work has not undergone external peer review. The #link("https://github.com/nur0078/orthogonal-state-tracking/blob/main/paper/sources.md")[companion source notes] identify which comparisons were checked against full texts and which rely on author materials. The proof is self-contained.
#pagebreak()
#include "geometry.typ"
