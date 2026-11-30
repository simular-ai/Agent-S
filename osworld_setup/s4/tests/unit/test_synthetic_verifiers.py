from __future__ import annotations

import json
import sys

import pytest

from agent_s4 import synthetic_tasks
from agent_s4.synthetic_tasks import SyntheticTask, run_verifier


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A package root whose verifiers/ holds one good, one broken and one bad-score verifier."""
    root = tmp_path / "pkg"
    (root / "verifiers").mkdir(parents=True)
    (root / "verifiers" / "__init__.py").write_text("")
    (root / "verifiers" / "_common.py").write_text("WEIGHT = 0.5\n")
    (root / "verifiers" / "s_901.py").write_text(
        "from . import _common\n"
        "def evaluate(env, task):\n"
        "    return {'score': 0.75, 'reason': task['id'],\n"
        "            'checks': [{'name': 'a', 'weight': _common.WEIGHT, 'score': 1.0}]}\n"
    )
    (root / "verifiers" / "s_902.py").write_text(
        "def evaluate(env, task):\n    raise RuntimeError('boom')\n")
    (root / "verifiers" / "s_903.py").write_text(
        "def evaluate(env, task):\n    return {'score': 7}\n")
    monkeypatch.delenv(synthetic_tasks.VERIFIERS_ENV, raising=False)
    yield root
    for name in [m for m in sys.modules if m == "verifiers" or m.startswith("verifiers.")]:
        del sys.modules[name]
    if str(root) in sys.path:
        sys.path.remove(str(root))


def test_verifier_scores_the_task(package):
    out = run_verifier(object(), {"id": "s_901"}, package)
    assert out["score"] == 0.75 and out["reason"] == "s_901" and out["verifier"] == "s_901"
    assert out["checks"][0]["weight"] == 0.5


def test_task_object_evaluates_through_its_verifier(package):
    task = SyntheticTask({"id": "s_901"})
    task.package_root = package
    assert task.evaluate(object())["score"] == 0.75


def test_missing_broken_and_out_of_range_verifiers(package):
    missing = run_verifier(object(), {"id": "s_999"}, package)
    assert missing["score"] == 0.0 and missing["verifier"] is None
    broken = run_verifier(object(), {"id": "s_902"}, package)
    assert broken["score"] == 0.0 and broken["verifier_error"] is True
    assert "boom" in broken["reason"]
    assert run_verifier(object(), {"id": "s_903"}, package)["score"] == 1.0


def test_verifiers_can_be_switched_off(package, monkeypatch):
    monkeypatch.setenv(synthetic_tasks.VERIFIERS_ENV, "0")
    out = run_verifier(object(), {"id": "s_901"}, package)
    assert out["score"] == 0.0 and out["verifier"] is None


def test_minimal_builder_results(tmp_path, monkeypatch):
    from agent_s4.utils import _stage_minimal_results

    src = tmp_path / "cache"
    for task_id, details in (("s_001", {"score": 0.5}), ("s_002", {"verifier_error": True}),
                             ("val_1", {"score": 1.0})):
        d = src / task_id
        d.mkdir(parents=True)
        (d / "instruction.txt").write_text("do it")
        (d / "result.txt").write_text("0.5")
        (d / "result.json").write_text(json.dumps(details))
        (d / "claude_trajectory.jsonl").write_text(
            '{"type":"message_update","x":1}\n{"type":"message_end"}\n')
    (src / "host_logs").mkdir()
    (src / "latest_summary.json").write_text("{}")
    dst = tmp_path / "eval_results"
    _stage_minimal_results(str(src), str(dst), {"val_1"})
    assert sorted(p.name for p in dst.iterdir()) == ["s_001", "s_002"]
    assert sorted(p.name for p in (dst / "s_001").iterdir()) == [
        "instruction.txt", "result.txt", "trajectory.jsonl"]
    assert (dst / "s_001" / "trajectory.jsonl").read_text() == '{"type":"message_end"}\n'
    # A crashed verifier's zero is not the agent's result, so the score is left out.
    assert not (dst / "s_002" / "result.txt").exists()
