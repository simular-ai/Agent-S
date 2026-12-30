import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import MagicMock, patch


def _load_code_agent_module():
    stub_mllm = types.ModuleType("gui_agents.s3.core.mllm")
    stub_mllm.LMMAgent = object
    stub_mem = types.ModuleType("gui_agents.s3.memory.procedural_memory")
    stub_mem.PROCEDURAL_MEMORY = types.SimpleNamespace(
        CODE_AGENT_PROMPT="code_sys",
        CODE_SUMMARY_AGENT_PROMPT="sum_sys",
    )
    stub_utils = types.ModuleType("gui_agents.s3.utils.common_utils")
    stub_utils.call_llm_safe = lambda *a, **kw: ""

    def _split(resp):
        t = (
            resp.split("<thoughts>")[1].split("</thoughts>")[0]
            if "<thoughts>" in resp
            else ""
        )
        a = (
            resp.split("<answer>")[1].split("</answer>")[0]
            if "<answer>" in resp
            else resp
        )
        return a, t

    stub_utils.split_thinking_response = _split

    mod_path = (
        Path(__file__).resolve().parents[1]
        / "gui_agents"
        / "s3"
        / "agents"
        / "code_agent.py"
    )
    with patch.dict(
        sys.modules,
        {
            "gui_agents": types.ModuleType("gui_agents"),
            "gui_agents.s3": types.ModuleType("gui_agents.s3"),
            "gui_agents.s3.core": types.ModuleType("gui_agents.s3.core"),
            "gui_agents.s3.core.mllm": stub_mllm,
            "gui_agents.s3.memory": types.ModuleType("gui_agents.s3.memory"),
            "gui_agents.s3.memory.procedural_memory": stub_mem,
            "gui_agents.s3.utils": types.ModuleType("gui_agents.s3.utils"),
            "gui_agents.s3.utils.common_utils": stub_utils,
        },
    ):
        spec = importlib.util.spec_from_file_location("code_agent_under_test", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def test_code_agent_records_execution_results_in_summary():
    mod = _load_code_agent_module()
    captured_prompts = []

    class DummyLMMAgent:
        def __init__(self, engine_params=None, system_prompt=None):
            self.messages = []

        def reset(self):
            self.messages = []

        def add_message(self, text, image_content=None, role="user"):
            self.messages.append((role, text))
            if role == "user" and "Please provide a concise summary" in text:
                captured_prompts.append(text)

    responses = iter(
        [
            "<thoughts>Check dir</thoughts>\n<answer>```bash\nls /missing_dir\n```</answer>",
            "<thoughts>Stop</thoughts>\n<answer>FAIL</answer>",
            "Step 1 failed with No such file or directory.",
        ]
    )

    env_controller = MagicMock()
    env_controller.run_bash_script.return_value = {
        "status": "error",
        "output": "ls: cannot access '/missing_dir': No such file or directory",
        "returncode": 2,
    }

    mod.LMMAgent = DummyLMMAgent
    mod.call_llm_safe = lambda *a, **kw: next(responses)

    agent = mod.CodeAgent(engine_params={"engine_type": "openai"}, budget=4)
    res = agent.execute("Inspect /missing_dir", b"fake_png", env_controller)

    assert res["execution_history"][0]["result"]["status"] == "error"
    assert len(captured_prompts) == 1
    assert "No such file or directory" in captured_prompts[0]
    assert "Status: error" in captured_prompts[0]
