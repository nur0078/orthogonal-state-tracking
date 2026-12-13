= Does broader coverage improve learning?

Study 007 compares $C(A)$ and $C(A)^2$ at width $n$. Both use one dense matrix $M$ per letter with $A=M-M^top$. The second can realize every special orthogonal matrix, including an exact lift for each task (Appendix A). Only the first excludes the eigenvalue $-1$. We test whether the second learns more accurate finite executions. Changing parameterizations also changes optimization.

*Design.* Stratum A repeats the three banks in Study 006. Stratum B adds a random affine bank modulo 17 and two banks of random permutations on 17 and 23 points (Python random seed 7007). For each bank we use the same 115 training triples as before. At each length in Table 3 we take 32 new words, evaluating every start. In increasing length order we reject final maps seen at any training prefix or previously accepted test word. All words avoid adjacent IDs (1,3). Through 48 we reject invalid uniform words. At 600 we sample one valid letter at a time. Thus the test distributions differ by more than length. For example, on mod17 only 36 of the 272 group elements remain eligible before selecting the final 32.

*Training.* Use the stepwise objective of Study 006 at $lambda=1$, AdamW at 0.003 (weight decay 0.01), 300 batches of 32, no tuning. Within each bank and seed, the primary arms share starting codes, decoder and batches. Biases of the transitions start at zero. The ordinary and squared raw matrices use the same standard Gaussian draw scaled by 0.02 and 0.01, respectively, matching rotations to first order. Squaring adds matrix multiplication. We match parameter counts and updates, without equating FLOPs. A pilot on a different split informed arm choice and contributes no observations.

*Inference.* First subtract endpoint accuracies within each task and seed. Average the six differences equally within each seed (301–312). For the mean of these 12 numbers we give a 95% percentile interval from 50,000 paired seed resamples (seed 7007). Separately, an exact two-sided sign test assumes independent seeds with fair nonzero signs under the null. It tests direction, whereas the interval estimates mean magnitude. Neither includes task or split uncertainty. The frozen rule requires $p<0.05$ and positive means in both strata at length 12. Other contrasts are exploratory without multiplicity adjustment.

#align(center)[#set text(size: 9.6pt)
#table(columns: 7, align: (left,right,right,right,right,right,right), stroke: (x:none,y:.4pt + luma(190)), fill: (_, y) => if y == 0 { rgb("#ebf5f2") }, inset: (x: 5pt, y: 3.6pt),
[Transition / condition],[4],[8],[12],[24],[48],[600],
[Ordinary],[64.56],[19.36],[9.66],[5.33],[5.11],[5.11],
[Squared],[98.40],[83.32],[64.01],[27.29],[10.07],[5.16],
[Two independent factors],[98.41],[84.96],[66.89],[30.08],[11.50],[5.11],
[Householder],[36.25],[10.65],[6.52],[5.24],[5.11],[5.16],
[Squared, shifted targets],[72.31],[20.73],[9.15],[5.25],[5.14],[5.18],
[Ordinary, fixed simplex],[93.31],[62.60],[38.20],[11.03],[5.75],[5.17],
[Squared, fixed simplex],[99.77],[99.61],[99.45],[98.41],[95.62],[14.64],
[Householder, fixed simplex],[32.49],[11.32],[6.85],[5.08],[5.22],[5.12],
[Squared, noisy solution],[100],[100],[100],[100],[99.998],[25.04],
[Ordinary, 1200 updates],[99.84],[88.72],[70.56],[31.06],[10.75],[5.15],
[Squared, 1200 updates],[99.99],[99.74],[99.06],[94.91],[87.14],[48.11],
)]
*Table 3.* Endpoint accuracy (%) by word length, averaged equally across banks and seeds. Six additional analytic controls scored 100% throughout without training.

#pagebreak()
= Where execution fails

#figure(image("accuracy007.svg", width: 100%), caption: [Small markers average the six tasks for one seed. Large markers average seeds. Lengths are categorical. The right panel shows means across seeds. The lower three banks are new to Study 007.])

*Primary result.* At 12 operations, the mean gain was 54.35 percentage points (49.92–58.70). All 12 paired averages improved ($p=0.000488$). Gains were 56.17 and 52.53 points in strata A and B, satisfying the decision rule. Individual bank gains in figure order were 56.91, 56.22, 55.38, 44.49, 53.92 and 59.18 points. The weakest squared mean was 55.07% on the new affine task. At 48 the advantage was 4.95 points (3.21–6.99). At 600 it was 0.05 (−0.19 to 0.32, five positive signs, $p=0.774$). Both means were near the uniform benchmark of 5.12%. This comparison cannot establish equivalence.

*Correct primitives, failed trajectories.* Every primary squared table at 300 updates classified every one-step transition correctly. Resetting to the predicted state’s embedding after each step therefore suffices for all words by induction. Continuous execution instead fell from 100% to 64.82% to 10.07% at steps 1, 12 and 48 within the same length-48 words. Logged RMS distance to the correct code, divided by the RMS distance between distinct codes, rose from 0.37 to 0.73 to 0.95. This measures total error, including components irrelevant to the decision boundary.

*Controls.* Shifting consistency targets cyclically by one while keeping classification labels correct cost 54.86 points at 12 (50.32–59.21). Rotating operation IDs by one at evaluation gave 5.08% for the squared arm. Two independent Cayley factors add parameters. A product of $n$ reflections covers an exact solution yet lost 3.14 points against ordinary Cayley (−3.61 to −2.68). Its initialization and optimization differ. Coverage alone gives no performance ranking.

*Budget and initialization.* Freezing simplex codes, readout and zero biases yielded 95.62% at 48 with squared operators but only 14.64% at 600. Starting all parameters near the analytic solution (Gaussian noise, standard deviation 0.05) also left substantial errors. At 1200 updates, using a separate batch stream shared between arms, the squared advantage at 600 was 42.96 points (32.79–53.54, 12 positive signs). Even here the squared mean ranged from 35.72% on mod17 to 61.35% on perm23. The longer budget changes the empirical conclusion at 600.
