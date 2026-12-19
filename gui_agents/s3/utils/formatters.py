"""This file contains various formatting checks used to reprompt an agent for correctly formatted responses."""

import ast
import inspect
import math
import typing

from gui_agents.s3.utils.common_utils import (
    parse_code_from_string,
    split_thinking_response,
)
from gui_agents.utils import parse_agent_action


def single_action_check(response):
    # AST, not regex: valid calls with multiline strings or args split over lines must pass.
    try:
        body = ast.parse(parse_code_from_string(response).strip()).body
    except SyntaxError:
        return False
    return (
        len(body) == 1
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Call)
        and isinstance(body[0].value.func, ast.Attribute)
        and isinstance(body[0].value.func.value, ast.Name)
        and body[0].value.func.value.id == "agent"
    )


single_action_error_msg = (
    "Incorrect code: There must be a single agent action in the code response."
)
SINGLE_ACTION_FORMATTER = lambda response: (
    single_action_check(response),
    single_action_error_msg,
)


def _matches_annotation(value, annotation, default):
    if annotation is inspect.Parameter.empty or annotation is typing.Any:
        return True
    if value is None and default is None:
        return True
    origin, targs = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Union:
        return any(_matches_annotation(value, t, default) for t in targs)
    if annotation is type(None):
        return value is None
    # Keep numeric coercion while rejecting non-finite floats in generated code.
    if annotation in (int, float):
        try:
            number = annotation(value)
        except (ValueError, TypeError, OverflowError):
            return False
        return annotation is int or math.isfinite(number)
    if annotation in (str, bool):
        return isinstance(value, annotation)
    if annotation in (list, dict) or origin in (list, dict):
        container = origin or annotation
        if container is list:
            if not isinstance(value, (list, tuple)):
                return False
            return not targs or all(
                _matches_annotation(v, targs[0], None) for v in value
            )
        if not isinstance(value, dict):
            return False
        return len(targs) != 2 or all(
            _matches_annotation(k, targs[0], None)
            and _matches_annotation(v, targs[1], None)
            for k, v in value.items()
        )
    return True


def _valid_action_signature(agent, code):
    """Check one agent action, its literal arguments and their types without executing it."""
    try:
        method, args, kwargs = parse_agent_action(agent, code)
        sig = inspect.signature(method)
        bound = sig.bind(*args, **kwargs)
        for name, value in bound.arguments.items():
            param = sig.parameters[name]
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            if not _matches_annotation(value, param.annotation, param.default):
                return False
        return True
    except (ValueError, TypeError):
        return False


code_valid_check = lambda agent, obs, response: _valid_action_signature(
    agent, parse_code_from_string(response)
)
code_valid_error_msg = "Incorrect code: The agent action must be a valid function and use valid parameters from the docstring list."
CODE_VALID_FORMATTER = lambda agent, obs, response: (
    code_valid_check(agent, obs, response),
    code_valid_error_msg,
)


def thoughts_answer_tag_check(response):
    tags = ("<thoughts>", "</thoughts>", "<answer>", "</answer>")
    tag_positions = [response.find(tag) for tag in tags]
    if -1 in tag_positions or tag_positions != sorted(tag_positions):
        return False

    return split_thinking_response(response)[1] != ""


thoughts_answer_tag_error_msg = "Incorrect response: The response must contain both <thoughts>...</thoughts> and <answer>...</answer> tags."
THOUGHTS_ANSWER_TAG_FORMATTER = lambda response: (
    thoughts_answer_tag_check(response),
    thoughts_answer_tag_error_msg,
)

integer_answer_check = (
    lambda response: split_thinking_response(response)[0].strip().isdigit()
)
integer_answer_error_msg = (
    "Incorrect response: The <answer>...</answer> tag must contain a single integer."
)
INTEGER_ANSWER_FORMATTER = lambda response: (
    integer_answer_check(response),
    integer_answer_error_msg,
)
