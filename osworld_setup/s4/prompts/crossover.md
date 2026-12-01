## This step: crossover

This step combines two existing versions of the interface instead of improving one.

- **Parent A**: code in `crossover_parent_a/`, its training-task trajectories in `eval_results_parent_a/`.
- **Parent B**: code in `crossover_parent_b/`, its training-task trajectories in `eval_results_parent_b/`.

Use these two trajectory folders in place of `eval_results/`. `shadow_interface/` already holds Parent A's code, so port into it what Parent B does better:

1. Capabilities in B but not A: port them.
2. Capabilities in A but not B: keep them.
3. Different approaches to the same thing: keep whichever the trajectories show working better for agents.
4. Make sure the merged code is coherent and every helper still has a clear signature and docstring.

Judge the parents from what their trajectories show agents doing. The parents' training scores in the step instructions follow the scoring rules above.
