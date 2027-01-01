import subprocess
import time
import unittest
from unittest.mock import patch

from gui_agents.s3.utils.local_env import LocalController


class TestRunPythonScriptTimeout(unittest.TestCase):
    def test_timeout_is_set_by_default(self):
        completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            LocalController().run_python_script("pass")

        self.assertEqual(run.call_args.kwargs.get("timeout"), 30)

    def test_script_that_never_finishes_is_stopped(self):
        code = "import time\nprint('started', flush=True)\ntime.sleep(20)"
        start = time.monotonic()
        result = LocalController().run_python_script(code, timeout=2)

        self.assertLess(time.monotonic() - start, 15)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["return_code"], -1)
        self.assertEqual(result["output"], "started\n")
        self.assertIn("TimeoutExpired", result["error"])

    def test_script_that_finishes_is_unchanged(self):
        code = "import sys\nprint('out')\nprint('err', file=sys.stderr)\nsys.exit(3)"
        self.assertEqual(
            LocalController().run_python_script(code),
            {"status": "error", "return_code": 3, "output": "out\n", "error": "err\n"},
        )


if __name__ == "__main__":
    unittest.main()
