import json

import pytest

from optiagent.agent import SYSTEM, run_episode
from optiagent.benchmark import load

GOOD = {"rack_limits": {"East": 1}, "blocked": [["D", "G1"], ["D", "G0"]], "separate": []}
OTHER = {"rack_limits": {}, "blocked": [], "separate": []}


def call(name, **arguments):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": arguments})}\n</tool_call>'


def scripted(*replies):
    """A pretend model that gives these replies in order, then rambles."""
    remaining = list(replies)
    return lambda messages: remaining.pop(0) if remaining else "I'm not sure."


@pytest.fixture
def example():
    return load("dev")[4]


def run(example, *replies):
    return run_episode(scripted(*replies), example["problem"], example["request"])


def results(trace):
    return [json.loads(m["content"]) for m in trace["messages"] if m["role"] == "tool"]


def test_solve_then_submit(example):
    trace = run(example, call("solve", **GOOD), call("submit", plan_id=1))
    assert trace["submitted"] is True
    assert trace["rules"] == GOOD
    assert trace["plan"] == (4, 5, 0, 3)
    assert trace["messages"][:2] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": example["request"]},
    ]
    assert [m["role"] for m in trace["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert results(trace)[0]["plan_id"] == 1
    assert results(trace)[0]["cost"] == 10


def test_can_submit_the_first_of_two_plans(example):
    trace = run(example, call("solve", **GOOD), call("solve", **OTHER), call("submit", plan_id=1))
    assert trace["rules"] == GOOD
    assert trace["plan"] == (4, 5, 0, 3)


def test_third_solve_is_refused(example):
    trace = run(example, *[call("solve", **GOOD)] * 3, call("submit", plan_id=2))
    assert "error" in results(trace)[2]
    assert trace["submitted"] is True


def test_unreadable_rules_do_not_use_up_a_solve(example):
    bad = call("solve", separate=[["D", "G0"]])
    trace = run(example, bad, bad, bad, call("solve", **GOOD), call("submit", plan_id=1))
    assert trace["submitted"] is True


def test_impossible_rules_do_use_up_a_solve(example):
    impossible = call("solve", rack_limits={"East": 0})
    trace = run(example, impossible, impossible, call("solve", **GOOD))
    assert "error" in results(trace)[2]


def test_recovers_from_mistakes(example):
    trace = run(example, "The answer is G4.", call("solve", blocked=[["E", "G1"]]),
                call("solve", **GOOD), call("submit", plan_id=1))
    assert "found 0" in results(trace)[0]["error"]
    assert results(trace)[1] == {"error": "unknown job: E"}
    assert trace["plan"] == (4, 5, 0, 3)


@pytest.mark.parametrize("plan_id", [0, 2, "1", None, [1]])
def test_submitting_a_plan_that_does_not_exist(example, plan_id):
    trace = run(example, call("solve", **GOOD), call("submit", plan_id=plan_id), call("submit", plan_id=1))
    assert "error" in results(trace)[1]
    assert trace["submitted"] is True


def test_impossible_result_cannot_be_submitted(example):
    trace = run(example, call("solve", rack_limits={"East": 0}), call("submit", plan_id=1))
    assert results(trace)[0] == {"status": "INFEASIBLE"}
    assert trace["submitted"] is False


def test_gives_up_after_six_replies(example):
    trace = run(example)
    assert sum(m["role"] == "assistant" for m in trace["messages"]) == 6
    assert (trace["submitted"], trace["rules"], trace["plan"]) == (False, None, None)


def test_nothing_carries_over_to_the_next_episode(example):
    run(example, call("solve", **GOOD), call("submit", plan_id=1))
    trace = run(example, call("submit", plan_id=1))
    assert trace["submitted"] is False


def test_trace_can_be_saved_as_json(example):
    json.dumps(run(example, call("solve", **GOOD), call("submit", plan_id=1)))
