from __future__ import annotations

import io
import json
from pathlib import Path

from agent_s4.harness.prime.runner import (
    build_prime_command,
    relay_jsonl,
)


def test_command_uses_official_headless_json_mode_and_keeps_session(tmp_path):
    command = build_prime_command(
        prime_bin="/opt/prime-agent/prime-agent",
        task="fix it",
        system_prompt="builder rules",
        model="openai/gpt-5",
        cwd=tmp_path,
        session_dir=tmp_path / "sessions",
    )
    assert command[:3] == ["/opt/prime-agent/prime-agent", "--mode", "json"]
    assert command[command.index("--daemon-socket") + 1] == str(
        tmp_path / "daemon.sock"
    )
    assert command[command.index("--cwd") + 1] == str(tmp_path)
    assert command[command.index("--append-system-prompt") + 1] == "builder rules"
    assert "--system-prompt" not in command
    assert "--no-context-files" in command
    assert "--offline" in command
    assert "--session-dir" in command
    assert "--no-session" not in command
    assert command[-2:] == ["--", "fix it"]


def test_relay_preserves_native_events_and_counts_message_end_cost_once():
    events = [
        {"type": "session", "version": 3},
        {"type": "compaction_start", "reason": "threshold"},
        {"type": "message_end", "message": {
            "role": "assistant", "usage": {"cost": {"total": 0.125}},
        }},
        {"type": "turn_end", "message": {
            "role": "assistant", "usage": {"cost": {"total": 0.125}},
        }},
        {"type": "compaction_end", "reason": "threshold", "aborted": False},
        {"type": "agent_end", "messages": []},
    ]
    native = [json.dumps(event, separators=(",", ":")) + "\n" for event in events]
    output = io.StringIO()
    cost, ended, errored = relay_jsonl(native, output)
    assert output.getvalue() == "".join(native)
    assert cost == 0.125
    assert ended is True
    assert errored is False


def test_relay_wraps_unexpected_stdout_as_json():
    output = io.StringIO()
    cost, ended, errored = relay_jsonl(["startup diagnostic\n"], output)
    assert json.loads(output.getvalue()) == {
        "type": "prime_agent_raw", "text": "startup diagnostic",
    }
    assert cost == 0.0
    assert ended is False
    assert errored is False


def test_relay_marks_assistant_stop_error_even_when_agent_ends():
    native = [
        json.dumps({
            "type": "message_end",
            "message": {"role": "assistant", "stopReason": "error"},
        }) + "\n",
        '{"type":"agent_end","messages":[]}\n',
    ]
    cost, ended, errored = relay_jsonl(native, io.StringIO())
    assert cost == 0.0
    assert ended is True
    assert errored is True


def test_relay_allows_recovery_after_assistant_timeout():
    native = [
        json.dumps({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "A Timeout Occurred",
            },
        }) + "\n",
        json.dumps({
            "type": "turn_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "A Timeout Occurred",
            },
        }) + "\n",
        json.dumps({
            "type": "message_end",
            "message": {"role": "assistant", "stopReason": "stop"},
        }) + "\n",
        '{"type":"agent_end","messages":[]}\n',
    ]
    _, ended, errored = relay_jsonl(native, io.StringIO())
    assert ended is True
    assert errored is False


def test_relay_does_not_recover_explicit_agent_error():
    native = [
        '{"type":"agent_error","error":"fatal"}\n',
        json.dumps({
            "type": "message_end",
            "message": {"role": "assistant", "stopReason": "stop"},
        }) + "\n",
        '{"type":"agent_end","messages":[]}\n',
    ]
    _, ended, errored = relay_jsonl(native, io.StringIO())
    assert ended is True
    assert errored is True


def test_relay_rejects_agent_end_when_every_tool_failed():
    native = [
        '{"type":"tool_execution_end","toolName":"ipython",'
        '"isError":true,"result":{"content":[]}}\n',
        '{"type":"agent_end","messages":[]}\n',
    ]
    _, ended, errored = relay_jsonl(native, io.StringIO())
    assert ended is True
    assert errored is True


def test_relay_allows_recovery_after_tool_failure():
    native = [
        '{"type":"tool_execution_end","toolName":"ipython",'
        '"isError":true,"result":{"content":[]}}\n',
        '{"type":"tool_execution_end","toolName":"ipython",'
        '"isError":false,"result":{"content":[]}}\n',
        '{"type":"agent_end","messages":[]}\n',
    ]
    _, ended, errored = relay_jsonl(native, io.StringIO())
    assert ended is True
    assert errored is False


def test_command_loads_extensions_before_the_task(tmp_path):
    extension = tmp_path / "sampling_temperature.ts"
    command = build_prime_command(
        prime_bin="prime-agent", task="fix it", system_prompt="rules",
        model="m", cwd=tmp_path, session_dir=tmp_path / "sessions",
        extensions=[extension],
    )
    assert command[command.index("--extension") + 1] == str(extension)
    assert command.index("--extension") < command.index("--")
    assert command[-1] == "fix it"


def test_command_has_no_extension_by_default(tmp_path):
    command = build_prime_command(
        prime_bin="prime-agent", task="fix it", system_prompt="rules",
        model="m", cwd=tmp_path, session_dir=tmp_path / "sessions",
    )
    assert "--extension" not in command


def test_continue_flag_only_on_resume(tmp_path):
    kwargs = dict(
        prime_bin="prime-agent", task="t", system_prompt="s", model="m",
        cwd=tmp_path, session_dir=tmp_path / "sessions",
    )
    assert "--continue" not in build_prime_command(**kwargs)
    assert "--continue" in build_prime_command(**kwargs, continue_session=True)


def test_provider_errors_split_into_transient_and_permanent():
    from agent_s4.harness.prime.runner import provider_error_is_transient

    for error in ("429 Too Many Requests", "503 Service Unavailable", "Error code: 529 - overloaded",
                  "HTTP 502 from upstream", "status code 500", "Provider overloaded",
                  "stream interrupted", "request timed out", "terminated",
                  "Auto-compaction failed: Summarization failed: terminated", "Connection error.",
                  "Stream interrupted: the connection to the upstream model server was lost"):
        assert provider_error_is_transient(error), error
    # Words and numbers that look like provider failures but are not.
    for error in (None, "", "401 invalid api key", "400 maximum context length exceeded",
                  "something else", "max_tokens 500 exceeds the model limit",
                  "tool returned 503 rows", "process terminated by user request",
                  "timeout must be a positive number", "context timed out was not set"):
        assert not provider_error_is_transient(error), error


def _fake_prime(tmp_path, first_error):
    """A stand-in prime-agent: the first call ends on a provider error, a
    --continue call ends normally. Each call is logged to calls.jsonl."""
    script = tmp_path / "fake_prime.py"
    script.write_text(f'''import json, sys
with open({str(tmp_path / "calls.jsonl")!r}, "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
if "--continue" in sys.argv:
    msg = {{"role": "assistant", "stopReason": "stop", "content": []}}
else:
    msg = {{"role": "assistant", "stopReason": "error", "errorMessage": {first_error!r}, "content": []}}
print(json.dumps({{"type": "message_end", "message": msg}}))
print(json.dumps({{"type": "agent_end", "messages": []}}))
''')
    return script


def _run_args(tmp_path, script, delays):
    import sys
    from agent_s4.harness.prime.runner import parse_args

    wrapper = tmp_path / "prime-agent"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    wrapper.chmod(0o755)
    return parse_args([
        "--prime-bin", str(wrapper), "--task", "do it", "--system-prompt", "s",
        "--model", "m", "--cwd", str(tmp_path), "--session-dir", str(tmp_path / "sessions"),
        "--provider-retry-delays", delays,
    ])


def test_transient_provider_error_resumes_the_session(tmp_path, capsys):
    from agent_s4.harness.prime.runner import RESUME_MESSAGE, run

    args = _run_args(tmp_path, _fake_prime(tmp_path, "429 rate limited"), "0")
    assert run(args) == 0
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2
    assert "--continue" not in calls[0] and calls[0][-1] == "do it"
    assert "--continue" in calls[1] and calls[1][-1] == RESUME_MESSAGE
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["attempt"] for e in out if e["type"] == "builder_provider_retry"] == [1]
    assert out[-1]["type"] == "result" and out[-1]["provider_retries"] == 1
    assert out[-1]["is_error"] is False


def test_permanent_provider_error_and_no_delays_do_not_resume(tmp_path, capsys):
    from agent_s4.harness.prime.runner import run

    args = _run_args(tmp_path, _fake_prime(tmp_path, "401 invalid api key"), "0")
    assert run(args) == 1
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1

    (tmp_path / "calls.jsonl").unlink()
    args = _run_args(tmp_path, _fake_prime(tmp_path, "429 rate limited"), "")
    assert run(args) == 1
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1
