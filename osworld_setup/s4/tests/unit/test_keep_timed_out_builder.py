from __future__ import annotations

from pathlib import Path

from agent_s4.harness.base import BuilderResult
from agent_s4.utils import keep_timed_out_package


def _result(timed_out: bool) -> BuilderResult:
    return BuilderResult(exit_code=-15, cost_usd=1.0, log_path=Path("x"), crashed=False,
                         timed_out=timed_out)


def _package(tmp_path: Path, code: str = "x = 1\n", setup: str = "echo ok\n") -> str:
    pkg = tmp_path / "shadow_interface"
    pkg.mkdir(parents=True)
    (pkg / "mod.py").write_text(code)
    (pkg / "setup.sh").write_text(setup)
    return str(tmp_path)


def test_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER", raising=False)
    assert not keep_timed_out_package(_result(True), _package(tmp_path), "if-001")


def test_keeps_a_timed_out_package_that_compiles(tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER", "1")
    assert keep_timed_out_package(_result(True), _package(tmp_path), "if-001")


def test_never_keeps_a_crash_that_was_not_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER", "1")
    assert not keep_timed_out_package(_result(False), _package(tmp_path), "if-001")


def test_rejects_a_package_that_does_not_compile_or_parse(tmp_path, monkeypatch):
    monkeypatch.setenv("SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER", "1")
    assert not keep_timed_out_package(
        _result(True), _package(tmp_path / "a", code="def broken(:\n"), "if-001")
    assert not keep_timed_out_package(
        _result(True), _package(tmp_path / "b", setup="if then fi (\n"), "if-001")


def _run(*, timed_out: bool, crashed: bool, exit_code: int) -> BuilderResult:
    return BuilderResult(exit_code=exit_code, cost_usd=1.0, log_path=Path("x"), crashed=crashed,
                         timed_out=timed_out)


# A real timeout: run_builder_subprocess sets timed_out but not crashed (that is
# reserved for sub-30 s exits and rate limits), and the killed process exits non-zero.
REAL_TIMEOUT = dict(timed_out=True, crashed=False, exit_code=-15)


def test_flag_decides_a_real_timeout_the_same_way_in_both_operators(tmp_path, monkeypatch):
    from agent_s4.utils import builder_run_failed

    monkeypatch.setenv("SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER", "1")
    good = _package(tmp_path / "good")
    bad = _package(tmp_path / "bad", code="def broken(:\n")
    for exit_code_counts in (False, True):  # mutation, crossover
        assert not builder_run_failed(_run(**REAL_TIMEOUT), good, "if-001", exit_code_counts=exit_code_counts)
        assert builder_run_failed(_run(**REAL_TIMEOUT), bad, "if-001", exit_code_counts=exit_code_counts)


def test_without_the_flag_each_operator_keeps_its_rule(tmp_path, monkeypatch):
    from agent_s4.utils import builder_run_failed

    monkeypatch.delenv("SHADOW_EVOL_KEEP_TIMED_OUT_BUILDER", raising=False)
    pkg = _package(tmp_path, code="def broken(:\n")
    # Mutation evaluates an unflagged timed-out package, as the paper's runs did;
    # crossover refuses it because the killed Builder exited non-zero.
    assert not builder_run_failed(_run(**REAL_TIMEOUT), pkg, "if-001", exit_code_counts=False)
    assert builder_run_failed(_run(**REAL_TIMEOUT), pkg, "if-001", exit_code_counts=True)
    for exit_code_counts in (False, True):
        assert builder_run_failed(_run(timed_out=False, crashed=True, exit_code=1), pkg, "if-001",
                                  exit_code_counts=exit_code_counts)
