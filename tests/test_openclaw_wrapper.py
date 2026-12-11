import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

WRAPPER_PATH = (
    Path(__file__).resolve().parents[1]
    / "integrations"
    / "openclaw"
    / "agent_s_wrapper.py"
)
spec = importlib.util.spec_from_file_location("agent_s_wrapper", WRAPPER_PATH)
agent_s_wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_s_wrapper)


class TestOpenClawWrapper(unittest.TestCase):
    def _run_and_get_model(self, env):
        with patch.dict(os.environ, env, clear=True), patch.object(
            agent_s_wrapper.shutil, "which", return_value="/usr/bin/agent_s"
        ), patch.object(
            agent_s_wrapper.subprocess,
            "run",
            return_value=MagicMock(returncode=0),
        ) as mock_run:
            agent_s_wrapper.run_agent_s("open the calculator")
        cmd = mock_run.call_args.args[0]
        return cmd[cmd.index("--model") + 1]

    def test_default_model_is_not_retired(self):
        # claude-sonnet-4-5 was retired on 2026-11-30.
        self.assertEqual(self._run_and_get_model({}), "claude-sonnet-4-6")

    def test_model_can_be_overridden_from_env(self):
        model = self._run_and_get_model({"AGENT_S_MODEL": "claude-haiku-4-5"})
        self.assertEqual(model, "claude-haiku-4-5")


if __name__ == "__main__":
    unittest.main()
