import pytest

from optiagent.agent import parse_tool_call


def test_reads_a_tool_call():
    reply = 'Let me solve it.\n<tool_call>\n{"name": "solve", "arguments": {"blocked": [["D", "G1"]]}}\n</tool_call>'
    assert parse_tool_call(reply) == ("solve", {"blocked": [["D", "G1"]]})


def test_ignores_tool_calls_in_the_thinking():
    draft = '<tool_call>{"name": "submit", "arguments": {"plan_id": 9}}</tool_call>'
    final = '<tool_call>{"name": "submit", "arguments": {"plan_id": 1}}</tool_call>'
    assert parse_tool_call(f"<think>Maybe {draft}</think>\n{final}") == ("submit", {"plan_id": 1})


@pytest.mark.parametrize("reply, message", [
    ("The cheapest plan is A on G4.", "found 0"),
    ('<tool_call>{"name": "submit", "arguments": {"plan_id": 1}}</tool_call>' * 2, "found 2"),
    ('<tool_call>{"name": "submit", "arguments": {"plan_id": 1}}', "found 0"),
    ("<tool_call>{'name': 'submit'}</tool_call>", "not valid JSON"),
    ('<tool_call>[1, 2]</tool_call>', '"name" and "arguments"'),
    ('<tool_call>{"name": "submit"}</tool_call>', '"name" and "arguments"'),
    ('<tool_call>{"name": "delete", "arguments": {}}</tool_call>', "unknown tool: delete"),
])
def test_bad_tool_calls_give_a_clear_error(reply, message):
    with pytest.raises(ValueError, match=message):
        parse_tool_call(reply)
