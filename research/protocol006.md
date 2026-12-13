# Experiment 006 | Fixed before fitting

## Question and decision

Does increasing detached state consistency from 0.1 to 1 improve continuous execution on unseen transformations at length 12? Primary estimand is the mean paired percentage-point change for the Cayley model, averaged equally over three fixed tasks within each of 12 training seeds (201–212). Report individual task effects as well. Require a positive mean for every task and a two-sided exact paired sign test below 0.05 on the 12 seed averages to call this a consistent gain. The sign test concerns the probability of positive change over initialization and draws, assuming independent seeds and dropping ties. Tasks are fixed, not sampled. Report paired seed bootstrap intervals for the mean as descriptive uncertainty. No selection on the primary test.

## Design

Use the original five operations modulo 17 and 23 and five fixed random permutations on 23 states. Width is state count minus one. Use the 115 triples avoiding adjacent IDs (1,3), supervising all three steps. Hold out maps of every eligible prefix. Draw 32 distinct maps at length four for validation, then 64 each at lengths seven and twelve, without map reuse across splits. Use one sequence per map, every start, no held pair. Fresh lengths do not ensure novel maps relative to prior studies. Freeze splits before fitting. Check full primitive transition coverage from actual sampled traces and score a frequency table executor. It has privileged discrete state access.

Within each task and seed pair the minibatches, initial weights, 300 updates, AdamW learning rate .003, batch size 32, 28,800 step labels, and tensor computations. Compare weights 0, 0.1, 1 and 10 and a weight-1 negative control with a fixed cyclic shift of target state IDs only. Classification always uses the correct labels. Report primitive accuracy, one-step residual, error by depth, rotated operations and feedback. All contrasts beyond the primary are exploratory.

For context tune a direct GRU with endpoint labels and a trace-supervised GRU on validation only. Use learning rates .003 and .01, trace weights 0 and 1, endpoint weight 0. Select by mean validation accuracy over separate seeds 181–183 per task and supervision type, ties by grid order. Evaluate winners on the same 12 final seeds. Keep equal updates and examples. These GRUs have different compute and supervision budgets from the banks, so no architecture or efficiency conclusion. Primary comparisons within Cayley arms use identical compute graphs. Preserve predictions and report negative results.
