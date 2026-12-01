# Synthetic OSWorld-V2 training tasks

The evolution launcher trains the Builder on the paper's 30 synthetic
OSWorld-V2 tasks (IDs from `s_001` to `s_036`, not contiguous; the list is in
`eval_sets/synthetic_train_30.json`). They are not stored in git; download the
archive from Hugging Face:

[simular-ai/evolving_agent_interfaces_synthetic_tasks](https://huggingface.co/datasets/simular-ai/evolving_agent_interfaces_synthetic_tasks)

| File | Size | SHA-256 |
|---|---|---|
| `osworld_synthetic.tar.xz` | 290 MB (332 MB unpacked) | `de9876300d9150d021d5e14d5586f9834bb0af2cce4603f773ed68f68e937ba0` |

From `osworld_setup/s4/`, download it under the name the launcher looks for:

```bash
curl -L -o data/osworld_synthetic_30.tar.xz \
    https://huggingface.co/datasets/simular-ai/evolving_agent_interfaces_synthetic_tasks/resolve/main/osworld_synthetic.tar.xz
sha256sum data/osworld_synthetic_30.tar.xz   # must match the table above
```

```text
osworld_setup/s4/data/
  osworld_synthetic_30.tar.xz
```

`scripts/eval/run_osworld_v2_qwen_synthetic_30_15.sh` unpacks it to
`data/osworld_synthetic_30/` on first use (or set `OSWORLD_SYNTHETIC_ROOT` to
an unpacked copy elsewhere). Thirteen tasks open the OSWorld-V2 mock websites, so
configure the package for your deployment once before the first run:

```bash
tar -xJf data/osworld_synthetic_30.tar.xz -C data
python3 scripts/eval/prepare_osworld_synthetic.py [--scheme http] [--origin APP=URL ...]
```

Each task's `evaluator` field is a placeholder that always returns `0.0`. Its
score comes from its verifier in `verifiers/<task id>.py`, which reads the files
and application state the agent leaves on the VM and returns a score between 0
and 1 (`SHADOW_EVOL_SYNTHETIC_VERIFIERS=0` restores the placeholder zero). The
Builder sees these training scores; with `SHADOW_EVOL_BUILDER_RESULTS=minimal`
it sees each task's instruction, trajectory and score but not the verifier's
checks. Fitness still comes from the official validation split.
