"""Security regression tests for CWE-95: safe XML coordinate/size parsing (#535)."""

import ast
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from gui_agents.s1.aci.windowsagentarena.GroundingAgent import GroundingAgent
from gui_agents.s1.aci.windowsagentarena.GroundingAgent import (
    component_ns as win_component_ns,
)
from gui_agents.s1.aci.windowsagentarena.GroundingAgent import state_ns as win_state_ns
from gui_agents.s1.utils import common_utils

PROBE_ENV = "AGENTS_CWE95_RCE_PROBE"
RCE_PAYLOAD = (
    f"(__import__('os').environ.__setitem__({PROBE_ENV!r}, 'executed') or (10, 20))"
)


@pytest.fixture(autouse=True)
def _clean_probe_env(monkeypatch):
    monkeypatch.delenv(PROBE_ENV, raising=False)


def _make_node(
    *,
    tag: str = "push-button",
    name: str = "OK",
    state_ns: str = win_state_ns,
    component_ns: str = win_component_ns,
    screencoord: str = "(100, 200)",
    size: str = "(40, 20)",
    visible: str = "true",
    enabled: str = "true",
    showing: str = "true",
) -> ET.Element:
    elem = ET.Element(tag)
    elem.set("name", name)
    elem.set(f"{{{state_ns}}}visible", visible)
    elem.set(f"{{{state_ns}}}enabled", enabled)
    elem.set(f"{{{state_ns}}}showing", showing)
    elem.set(f"{{{component_ns}}}screencoord", screencoord)
    elem.set(f"{{{component_ns}}}size", size)
    return elem


def _make_tree(node: ET.Element) -> ET.ElementTree:
    root = ET.Element("desktop")
    root.append(node)
    return ET.ElementTree(root)


def test_grounding_agent_filter_nodes_blocks_eval_rce():
    """Malicious screencoord in XML must not execute Python code in filter_nodes."""
    agent = GroundingAgent(vm_version="win")
    bad_node = _make_node(screencoord=RCE_PAYLOAD)
    good_node = _make_node(screencoord="(100, 200)")
    root = ET.Element("desktop")
    root.extend([bad_node, good_node])
    tree = ET.ElementTree(root)

    preserved_visible = agent.filter_nodes(tree, show_all=False)
    preserved_all = agent.filter_nodes(tree, show_all=True)

    assert PROBE_ENV not in os.environ
    assert preserved_visible == [good_node]
    assert preserved_all == [good_node]


def test_grounding_agent_actions_block_eval_rce_and_preserve_valid_coords():
    """click/type/drag_and_drop/scroll/add_ocr_elements must not eval() XML attributes."""
    agent = GroundingAgent(vm_version="win")
    malicious = _make_node(screencoord="(100, 200)", size=RCE_PAYLOAD)
    valid = _make_node(screencoord="(100, 200)", size="(40, 20)")
    agent.nodes = [malicious, valid]

    agent.click(0)
    agent.type("hello", element_id=0)
    agent.drag_and_drop(0, 1)
    agent.scroll(0, 3)
    assert PROBE_ENV not in os.environ

    click_cmd = agent.click(1)
    assert "pyautogui.click(120, 210," in click_cmd
    type_cmd = agent.type("hi", element_id=1)
    assert "pyautogui.click(120, 210);" in type_cmd
    scroll_cmd = agent.scroll(1, -2)
    assert "pyautogui.moveTo(120, 210); pyautogui.scroll(-2)" in scroll_cmd


def test_common_utils_judge_node_blocks_eval_rce():
    """common_utils.judge_node rejects malicious XML attributes without executing code."""
    bad_node = _make_node(
        state_ns="uri:deskat:state.at-spi.gnome.org",
        component_ns="uri:deskat:component.at-spi.gnome.org",
        screencoord=RCE_PAYLOAD,
        size=RCE_PAYLOAD,
    )
    good_node = _make_node(
        state_ns="uri:deskat:state.at-spi.gnome.org",
        component_ns="uri:deskat:component.at-spi.gnome.org",
        screencoord="(50, 60)",
        size="(20, 10)",
    )

    assert common_utils.judge_node(bad_node, platform="ubuntu") is False
    assert common_utils.judge_node(good_node, platform="ubuntu") is True
    assert PROBE_ENV not in os.environ


def test_parse_int_pair_validates_strict_two_int_tuples():
    """parse_int_pair accepts only strict 2-tuples of non-bool ints."""
    parse_int_pair = common_utils.parse_int_pair
    assert parse_int_pair("(100, 200)") == (100, 200)
    assert parse_int_pair(" (-5, 0) ") == (-5, 0)
    assert parse_int_pair(None) == (-1, -1)
    assert parse_int_pair("") == (-1, -1)
    assert parse_int_pair("(True, False)") == (-1, -1)
    assert parse_int_pair("(1.5, 2.5)") == (-1, -1)
    assert parse_int_pair("(1, 2, 3)") == (-1, -1)
    assert parse_int_pair("[1, 2]") == (-1, -1)
    assert parse_int_pair("not a tuple") == (-1, -1)
    assert parse_int_pair(RCE_PAYLOAD) == (-1, -1)
    assert PROBE_ENV not in os.environ


def test_no_bare_eval_calls_in_xml_grounding_modules():
    """Static AST check: none of the accessibility XML grounding modules call eval()."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / "gui_agents/s1/aci/windowsagentarena/GroundingAgent.py",
        repo_root / "gui_agents/s1/aci/LinuxOSACI.py",
        repo_root / "gui_agents/s1/utils/common_utils.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        eval_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "eval"
        ]
        assert eval_lines == [], (
            f"Found bare eval() in {path.name} at lines {eval_lines}"
        )
