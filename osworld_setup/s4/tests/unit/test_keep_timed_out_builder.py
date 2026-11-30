from __future__ import annotations

from pathlib import Path

from agent_s4.harness.base import BuilderResult
from agent_s4.utils import keep_timed_out_package


def _result(timed_out: bool) -> BuilderResult:
    return BuilderResult(exit_code=-15, cost_usd=1.0, log_path=Path("x"), crashed=True,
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
