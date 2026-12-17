# Can a smaller self-play network make ChessZero stronger per dollar?

**Hypothesis.** At equal training spend, an 8×128 teacher trained on games from a continuously distilled 6×96 student will beat an identical teacher trained on its own games. The student can afford more search positions per dollar. The risk is that its search misses good moves and its game results teach the teacher to undervalue difficult wins.

## What changes

Start both arms from the same saved 8×128 checkpoint, Adam state and replay snapshot. Record the commit, checkpoint hash, seeds and hardware. Use the same worker count, batch sizes, replay sampling and update count per epoch. Freeze the starting learning rate and use 64 simulations per move throughout the pilot so schedule changes cannot favor the faster arm.

| Arm | Who plays both sides? | What trains the teacher? |
| --- | --- | --- |
| A · Baseline | Current teacher with MCTS | Its search visit distributions and game outcomes |
| B · Distillation | One student replicated across workers with MCTS | Student search visit distributions and game outcomes |

In B, bootstrap the student on replay positions labeled by the starting teacher. After each epoch, update the teacher, then distill its legal-move probabilities and scalar values into the student on positions from that epoch. Minimize forward KL from teacher to student plus value MSE. Refresh all workers together. Record the actor version and keep these fresh positions separate from historical replay for distillation.

The fresh positions are on-policy for the student **with search**. The teacher learns from another policy's games. Keep expensive teacher search out of B initially to isolate the cost and quality of this loop. No external engine supplies training labels.

## Proposed pilot · $20 maximum incremental spend

| Cap | Experiment |
| ---: | --- |
| $2 | Time matched batches on the same L4 setup. Include student initialization, teacher labeling, training, CPU and worker overhead. Estimate full-epoch and evaluation costs. |
| $7 each | Continue A and B independently. Charge B for all distillation, including initialization, even if the benchmark produced a reusable student. |
| $4 | Evaluate the two final teachers against each other and the starting checkpoint. |

Count each bill once. Include retries and startup time. Stop before launching a job whose conservative cost estimate exceeds the remaining allowance. Existing checkpoint creation is a sunk cost. These caps are proposals, not throughput estimates.

**Cheap stopping rule.** Stop after timing if B projects less than 1.5× as many new self-play positions per training dollar, either arm cannot complete two epochs, or the evaluation budget cannot cover 50 paired openings head-to-head. The 1.5× threshold is a practical margin for lower-quality targets. Track capped draws and game lengths so longer games cannot masquerade as better learning.

## How we decide

Compare the latest checkpoints at matched cumulative spend within 5%, including student costs. Save intermediate checkpoints and log dollars, games, positions, updates and student–teacher KL. If spend cannot be matched, report feasibility only.

Before training, fix the number of held-out openings the evaluation budget supports. Play each twice with colors reversed, 64 simulations per move, deterministic move selection and no root noise. Score a win as 1, a draw as ½ and a loss as 0. Bootstrap whole opening pairs for a 95% interval on B's mean score against A. Reserve part of the evaluation budget for the same paired comparison against the starting teacher to detect regression.

- **Repeat with independent training seeds** if B scores above 50% against A with the entire interval above 50% and also scores above 50% against the starting teacher.
- **Investigate target quality** if B is faster but clearly loses. Next, replace student policy targets on a random 10% of positions with teacher MCTS targets and charge the extra search to B. This still leaves student outcome bias in the value targets.
- **Call it inconclusive** if the interval includes 50% or both teachers regress. Report the interval and costs before funding a larger run.

A single run can screen for a large effect. The interval measures opening variation for these checkpoints. Establishing a repeatable advantage requires independent training runs. A later comparison against randomized playout caps would test whether a simpler speedup works as well.

## Related work

[Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) motivates collecting student-generated states. [MuZero Reanalyse](https://arxiv.org/abs/2104.06294) motivates revisiting targets. [KataGo](https://arxiv.org/abs/1902.10565) provides the randomized search-budget comparison.
