"""Small utility helpers used across agent_s4.

Moved out of island_common.py during the framework refactor.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil

from agent_s4.benchmark_spec import ns
from agent_s4.constants import EVAL_CACHE_DIR, EVAL_SETS_DIR

_PRIME_MESSAGE_UPDATE_LINE = re.compile(
    rb'^\s*\{\s*"type"\s*:\s*"message_update"\s*[,}]',
)


def compact_prime_trajectory_jsonl(data: bytes) -> bytes:
    """Drop Prime's redundant streaming snapshots from trajectory JSONL.

    ``message_update`` records repeatedly contain the growing in-progress
    message and can make a single trajectory exceed a gigabyte.  Complete
    messages are independently recorded by ``message_end``; tool and terminal
    events are separate records.  Preserve every other line verbatim,
    including malformed lines, so artifact validation can still diagnose
    genuine corruption.
    """
    return b"".join(
        line
        for line in data.splitlines(keepends=True)
        if not _PRIME_MESSAGE_UPDATE_LINE.match(line)
    )


def now_iso() -> str:
    """Current local time as ISO 8601 (no timezone). Matches the format
    used throughout the variants/history tables."""
    return datetime.datetime.now().isoformat()


def get_next_variant_num(island_data: dict, clone_dir: str | None = None) -> int:
    """Thin shim around git_utils.next_variant_num_from_population_and_tags
    that matches the old island_common call shape.

    island_data is expected to have a 'population' key → list of variant dicts.
    """
    from agent_s4.git_utils import next_variant_num_from_population_and_tags

    return next_variant_num_from_population_and_tags(
        island_data["population"],
        clone_dir,
    )


def _load_val_tasks(base_dir: str, val_set_file: str | None) -> list[str]:
    """Read the val task list from eval_sets/<val_set_file>.

    Returns [] when val is disabled (val_set_file is None or "none").
    Otherwise reads the JSON file and returns its task_ids list. Raises
    FileNotFoundError if the file is missing — callers should validate
    config-time existence to surface this early.
    """
    if val_set_file is None or val_set_file == "none":
        return []
    path = os.path.join(base_dir, EVAL_SETS_DIR, val_set_file)
    with open(path) as f:
        return json.load(f)


BUILDER_RESULTS_ENV = "SHADOW_EVOL_BUILDER_RESULTS"
_TASK_MARKERS = ("instruction.txt", "claude_trajectory.jsonl", "result.txt", "result.json")


def _hidden_from_builder(directory: str, name: str, *, src_abs: str, val_ids: set, is_dir: bool) -> bool:
    """The SL-purity skip rules, shared by the full and the minimal copy so a new
    rule cannot reach one mode and leak through the other (see
    stage_results_for_builder for why each rule exists)."""
    if is_dir:
        if name in val_ids or name in ("host_logs", "_task_cache"):
            return True
        return name == "validation_reevaluations" and os.path.abspath(directory) == src_abs
    return name == "latest_summary.json"


def _stage_minimal_results(src: str, dst: str, val_ids: set) -> None:
    """SHADOW_EVOL_BUILDER_RESULTS=minimal: one folder per training task.

    eval_results/<task id>/ holds instruction.txt, trajectory.jsonl (the
    task agent's full trajectory, Prime ``message_update`` snapshots removed)
    and result.txt (the score) and nothing else, so the Builder sees each
    task's score but not the names, weights or details of its checks.
    result.txt is left out when the verifier crashed or the score was
    imputed for an infrastructure failure: neither is the agent's result.
    Val task dirs, validation re-evaluations, host logs and task caches are
    skipped as in the full copy.
    """
    os.makedirs(dst)
    src_abs = os.path.abspath(src)
    for directory, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if not _hidden_from_builder(
            directory, d, src_abs=src_abs, val_ids=val_ids, is_dir=True)]
        task_id = os.path.basename(directory)
        if os.path.abspath(directory) == src_abs or task_id in val_ids:
            continue
        if not any(name in filenames for name in _TASK_MARKERS):
            continue
        target = os.path.join(dst, task_id)
        if os.path.exists(target):
            continue
        os.makedirs(target)
        if "instruction.txt" in filenames:
            shutil.copy2(os.path.join(directory, "instruction.txt"), target)
        if "claude_trajectory.jsonl" in filenames:
            with open(os.path.join(directory, "claude_trajectory.jsonl"), "rb") as source, \
                    open(os.path.join(target, "trajectory.jsonl"), "wb") as out:
                for line in source:
                    if not _PRIME_MESSAGE_UPDATE_LINE.match(line):
                        out.write(line)
        if "result.txt" in filenames:
            details = {}
            if "result.json" in filenames:
                try:
                    with open(os.path.join(directory, "result.json"), encoding="utf-8") as fh:
                        details = json.load(fh)
                except (OSError, ValueError):
                    details = {}
            if not isinstance(details, dict):
                details = {}
            not_a_result = (details.get("verifier_error") is True
                            or details.get("imputed_zero") is True
                            or details.get("valid_for_fitness") is False)
            if not not_a_result:
                shutil.copy2(os.path.join(directory, "result.txt"), target)


KEEP_TIMED_OUT_ENV = "SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER"


def builder_run_failed(result, clone_dir: str, child_id: str, *, exit_code_counts: bool) -> bool:
    """Whether an operator must discard this Builder run.

    A run stopped by its time limit is decided by SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER
    in both operators: with the flag, its package is kept only if it compiles
    (keep_timed_out_package). Without it, and for every run that did not time
    out, each operator keeps its own rule: mutation fails on ``crashed`` only,
    crossover also on a non-zero exit (exit_code_counts=True). A real timeout
    has ``crashed=False``, so mutation keeps an unflagged timed-out package as
    it always has; that is how the paper's runs were made.
    """
    if getattr(result, "timed_out", False) and os.environ.get(KEEP_TIMED_OUT_ENV, "").strip() == "1":
        return not keep_timed_out_package(result, clone_dir, child_id)
    return bool(result.crashed or (exit_code_counts and result.exit_code != 0))


def keep_timed_out_package(result, clone_dir: str, child_id: str) -> bool:
    """With SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER=1, a Builder stopped by its time
    limit is not a crash: its shadow_interface/ as it stands is evaluated,
    provided every .py file compiles and setup.sh parses. Anything else (a
    crash, a failed exit, a package that does not compile) returns False."""
    import logging
    import subprocess

    log = logging.getLogger("agent_s4.utils")
    if os.environ.get(KEEP_TIMED_OUT_ENV, "").strip() != "1" or not getattr(
        result, "timed_out", False
    ):
        return False
    pkg = os.path.join(clone_dir, "shadow_interface")
    problems = []
    for root, dirs, files in os.walk(pkg):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                try:
                    with open(path, encoding="utf-8") as fh:
                        compile(fh.read(), path, "exec")
                except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
                    problems.append(f"{os.path.relpath(path, pkg)}: {exc}")
    setup = os.path.join(pkg, "setup.sh")
    if os.path.exists(setup):
        r = subprocess.run(["bash", "-n", setup], capture_output=True, text=True)
        if r.returncode != 0:
            problems.append(f"setup.sh: {r.stderr.strip()[:200]}")
    if problems:
        log.warning(
            "Builder for %s ran out of time and its package does not compile; "
            "treating it as a crash: %s",
            child_id,
            problems[:5],
        )
        return False
    log.warning(
        "Builder for %s ran out of time; keeping its package as it stands and "
        "evaluating it",
        child_id,
    )
    return True


def stage_results_for_builder(
    variant_id: str,
    base_dir: str,
    clone_dir: str,
    conn,
    *,
    benchmark: str = "osworld",
    dest_name: str = "eval_results",
) -> None:
    """Copy the parent's eval_cache content into clone_dir/<dest_name>/
    (default "eval_results"), omitting val task trajectories, re-scoring
    rounds, host logs and every latest_summary.json. dest_name lets a caller stage more than one variant
    into distinct dirs (e.g. crossover stages both parents).

    SL-purity boundary: this is the single function through which eval_cache
    content reaches the builder. Other callers that need eval trajectories in
    the builder's working tree must go through here. The DB is the source of
    truth for which task_ids are val (no in-memory list lookup).

    Filter rules:
      1. Per-task subdirs whose name appears in val_set are skipped (val IDs
         are UUIDs, no realistic collision with intermediate dirs like
         shadow_eval / screenshot / haiku).
      2. latest_summary.json and host_logs/ are skipped at any depth — the
         summary's results array lists val task IDs and scores, and host
         logs print val task instructions.
      3. validation_reevaluations/ at the variant root is skipped whole.
         Re-scoring rounds re-run only val tasks, and each round writes its
         own summary and host logs beside the per-task dirs.
      4. Evaluator-local VM caches, recordings, and Prime's duplicate
         ``mini_stdout.log`` are not useful builder evidence and are skipped.
      5. Prime trajectory ``message_update`` snapshots are removed while all
         semantically complete events and malformed diagnostic lines remain.
    """
    from agent_s4.db import get_val_task_ids

    val_ids = set(get_val_task_ids(conn))

    src = os.path.join(base_dir, ns(EVAL_CACHE_DIR, benchmark), variant_id)
    dst = os.path.join(clone_dir, dest_name)

    if os.path.exists(dst):
        shutil.rmtree(dst)

    if not os.path.exists(src):
        os.makedirs(dst)
        return

    if os.environ.get(BUILDER_RESULTS_ENV, "").strip().lower() == "minimal":
        _stage_minimal_results(src, dst, val_ids)
        return

    src_abs = os.path.abspath(src)

    def ignore(directory, names):
        skip = set()
        for name in names:
            is_dir = os.path.isdir(os.path.join(directory, name))
            if _hidden_from_builder(directory, name, src_abs=src_abs, val_ids=val_ids, is_dir=is_dir):
                skip.add(name)
            elif name in {"mini_stdout.log", "recording.mp4"}:
                skip.add(name)  # not useful evidence, and not a purity rule
        return skip

    def copy_for_builder(src_path, dst_path, *, follow_symlinks=True):
        basename = os.path.basename(src_path)
        if basename.startswith("claude_trajectory") and basename.endswith(".jsonl"):
            with open(src_path, "rb") as source, open(dst_path, "wb") as target:
                for line in source:
                    if not _PRIME_MESSAGE_UPDATE_LINE.match(line):
                        target.write(line)
            shutil.copystat(src_path, dst_path, follow_symlinks=follow_symlinks)
            return dst_path
        return shutil.copy2(
            src_path,
            dst_path,
            follow_symlinks=follow_symlinks,
        )

    shutil.copytree(src, dst, ignore=ignore, copy_function=copy_for_builder)
