import importlib.util
from io import BytesIO
from pathlib import Path
import sys
import types
from unittest.mock import patch

from PIL import Image


def _load_grounding_module(fake_ocr_dict):
    fake_pytesseract = types.ModuleType("pytesseract")
    fake_pytesseract.Output = types.SimpleNamespace(DICT="dict")
    fake_pytesseract.image_to_data = lambda img, output_type=None: fake_ocr_dict

    stub_mllm = types.ModuleType("gui_agents.s3.core.mllm")
    stub_mllm.LMMAgent = object
    stub_mem = types.ModuleType("gui_agents.s3.memory.procedural_memory")
    stub_mem.PROCEDURAL_MEMORY = types.SimpleNamespace()
    stub_utils = types.ModuleType("gui_agents.s3.utils.common_utils")
    stub_utils.call_llm_safe = lambda *a, **kw: ""
    stub_ca = types.ModuleType("gui_agents.s3.agents.code_agent")
    stub_ca.CodeAgent = object

    mod_path = (
        Path(__file__).resolve().parents[1]
        / "gui_agents"
        / "s3"
        / "agents"
        / "grounding.py"
    )
    with patch.dict(
        sys.modules,
        {
            "pytesseract": fake_pytesseract,
            "gui_agents": types.ModuleType("gui_agents"),
            "gui_agents.s3": types.ModuleType("gui_agents.s3"),
            "gui_agents.s3.core": types.ModuleType("gui_agents.s3.core"),
            "gui_agents.s3.core.mllm": stub_mllm,
            "gui_agents.s3.memory": types.ModuleType("gui_agents.s3.memory"),
            "gui_agents.s3.memory.procedural_memory": stub_mem,
            "gui_agents.s3.utils": types.ModuleType("gui_agents.s3.utils"),
            "gui_agents.s3.utils.common_utils": stub_utils,
            "gui_agents.s3.agents": types.ModuleType("gui_agents.s3.agents"),
            "gui_agents.s3.agents.code_agent": stub_ca,
        },
    ):
        spec = importlib.util.spec_from_file_location("grounding_under_test", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def test_get_ocr_elements_preserves_numeric_tokens():
    fake_data = {
        "text": ["Invoice", "2026", "$199.50", "***", "v2"],
        "block_num": [1, 1, 1, 1, 1],
        "left": [10, 80, 140, 200, 240],
        "top": [10, 10, 10, 10, 10],
        "width": [60, 40, 50, 20, 20],
        "height": [20, 20, 20, 20, 20],
    }
    mod = _load_grounding_module(fake_data)
    buf = BytesIO()
    Image.new("RGB", (300, 40), (255, 255, 255)).save(buf, format="PNG")

    aci = object.__new__(mod.OSWorldACI)
    ocr_table, ocr_elements = aci.get_ocr_elements(buf.getvalue())
    texts = [el["text"] for el in ocr_elements]
    assert texts == ["Invoice", "2026", "199.50", "v2"]
    assert "2026" in ocr_table
    assert "199.50" in ocr_table
