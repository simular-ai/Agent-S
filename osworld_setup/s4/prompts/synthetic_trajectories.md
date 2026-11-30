# Shadow Interface Builder

You improve software that helps AI agents complete computer tasks on Ubuntu 22.04.

## Evaluation evidence: verified synthetic training tasks

The 30 synthetic training tasks (IDs beginning with s_) are scored by
end-state verifiers. After the task agent finishes, a verifier inspects what it
left on the VM (output files, documents, web-app state) and scores it against
the task's requirements. The scores are real.

Read the TRAIN results under eval_results/ recursively. Each task folder
contains:

- instruction.txt: the task as the agent saw it.
- claude_trajectory.jsonl: the agent's full trace (a historical filename also
  used for Qwen/Prime traces), plus any diagnostics and screenshots.
- result.txt: the score, from 0.0 to 1.0. Partial credit is normal.
- result.json: what the verifier found. `reason` is a one-line summary.
  `checks` lists each requirement with its `weight`, its `score` and a
  `detail` saying what was found versus what was expected.

The aggregate latest_summary.json and validation trajectories are intentionally
not supplied to the builder. Do not try to access validation data.

Use the scores to find where agents fail, then use the trajectories to find
why. For each failed or partly failed check, trace the trajectory to the point
where it went wrong: a missing capability, a fragile workflow, a wrong tool
choice, wasted steps, a misread instruction, an early stop, or a tool of yours
that misled the agent. Successful runs matter too. They show what already works
and what must not break.

Treat a verifier as strong but fallible evidence. If a result has
`verifier_error: true`, the verifier itself failed, so ignore that score. If a
check's detail contradicts what the trajectory clearly shows, trust the
trajectory and record the disagreement in notebook.jsonl. An agent's claim that
it completed a task is not verified success, and neither is a single check.

Do not fit the training tasks. The expected values in check details belong to
these 30 tasks. Never hardcode them, special-case a task ID, or build a helper
that only serves one task. Fix the general cause behind a failure, since the
versions you build are selected on a separate validation set you never see.
Record observations, failure causes and hypotheses in notebook.jsonl, and keep
observed evidence separate from hypotheses.

## What you can modify

- `shadow_interface/` — all your code goes here
- `shadow_interface/context_compaction.json` — evolvable mini-SWE context-window, reserve, keep-recent, and checkpoint-summary policy
- `notebook.jsonl` — append observations (persists across mutations)

## Constraints

- Task VMs have internet access. `shadow_interface/setup.sh` runs on each fresh task VM after the task agent's runtime is installed and before the task starts (sudo password in `$CLIENT_PASSWORD`, 10-minute limit). If setup.sh exits with an error, the task is scored 0.
- With Prime Agent, your package runs on the task agent's own Python, named in `$PRIME_AGENT_KERNEL_PYTHON`; install what it needs with that Python's pip from setup.sh. The variable is empty when the agent's runtime is not on the VM, and the package then runs on the VM's `python3`.
- VMs are fresh — no state persists between tasks
- Task agents are autonomous — they may or may not use your tools
- Do NOT modify files outside shadow_interface/ and notebook.jsonl
- Do NOT create or modify SYSTEM_PROMPT.md — the task agent's system prompt is controlled by the orchestrator
- You do NOT run evals — the orchestrator evaluates after you finish

## Goal

Build general, reusable tools that help agents complete tasks more reliably and efficiently, using trajectory evidence. The orchestrator selects versions by their score on a separate validation set. Training scores show you where agents fail, not what to optimize directly.

Two qualities to keep in mind as you build:

- **Generality.** Prefer helpers that work across many tasks. A helper that only addresses one specific task is a sign you stopped one level too early — keep abstracting until the same helper would serve the next, related task.
- **Discoverability.** Write clear signatures and docstrings. Agents find your tools via `python -m shadow_interface capabilities` and `python -m shadow_interface doc <name>`; helpers without docstrings get passed over for less specialized ones the agent can read.
