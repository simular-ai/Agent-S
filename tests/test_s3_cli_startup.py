import importlib.util
import sys
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def cli(monkeypatch, tmp_path):
    # Import a fresh CLI without installing its signal handler or root loggers.
    monkeypatch.chdir(tmp_path)
    for name in (
        "pyautogui",
        "PIL",
        "gui_agents.s3.agents.grounding",
        "gui_agents.s3.agents.agent_s",
    ):
        monkeypatch.setitem(sys.modules, name, Mock())

    spec = importlib.util.find_spec("gui_agents.s3.cli_app")
    module = importlib.util.module_from_spec(spec)
    with patch("signal.signal"), patch("logging.getLogger"), patch(
        "logging.FileHandler"
    ):
        spec.loader.exec_module(module)
    module.pyautogui.size.return_value = (800, 600)
    return module


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("interactive", [True, False])
def test_local_environment_notice(cli, monkeypatch, capsys, enabled, interactive):
    args = [
        "agent_s",
        "--ground_provider=test",
        "--ground_url=https://example.invalid",
        "--ground_model=test",
        "--grounding_width=800",
        "--grounding_height=600",
    ]
    if enabled:
        args.append("--enable_local_env")
    if not interactive:
        args.extend(["--task", "first"])
    monkeypatch.setattr(sys, "argv", args)

    replies = iter(["first", "y", "second", "n"] if interactive else [])

    def answer(prompt):
        print(prompt)
        return next(replies)

    monkeypatch.setattr("builtins.input", answer)
    cli.run_agent = Mock(side_effect=lambda agent, task, w, h: print(f"Run {task}"))
    cli.main()

    tasks = [call.args[1] for call in cli.run_agent.call_args_list]
    assert tasks == (["first", "second"] if interactive else ["first"])
    output = capsys.readouterr().out
    start = output.index("Query: " if interactive else "Run first")
    link = (
        "https://github.com/simular-ai/Agent-S/blob/main/"
        "gui_agents/s3/README.md#local-coding-environment-details"
    )
    for text in (
        "Local environment — this computer",
        "This will execute arbitrary code locally!",
        link,
    ):
        assert output.count(text) == (1 if enabled else 0)
        if enabled:
            assert text in output[:start]
