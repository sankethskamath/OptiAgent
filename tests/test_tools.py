import json

import numpy as np
import pytest

from optiagent.benchmark import load
from optiagent.brute_force import brute_force
from optiagent.grader import legal_plans
from optiagent.request import JOBS, RACKS
from optiagent.tools import build_problem, solve_tool


def true_rules(problem):
    """The rules a perfect model would write."""
    return {
        "rack_limits": {RACKS[r]: int(c) for r, c in enumerate(problem.rack_capacities) if c < 3},
        "blocked": [[JOBS[j], f"G{g}"] for j, g in np.argwhere(~problem.eligibility)],
        "separate": [[JOBS[a], JOBS[b]] for a, b in problem.separation_pairs],
    }


@pytest.fixture
def real():
    return load("dev")[4]["problem"]     # East holds 1, and D can't use G0 or G1


def test_builds_the_rules_it_is_given(real):
    problem = build_problem(real, {
        "rack_limits": {"West": 2},
        "blocked": [["A", "G5"], ["C", "G0"]],
        "separate": [["A", "C"]],
    })
    assert np.array_equal(problem.costs, real.costs)
    assert np.array_equal(problem.gpu_to_rack, real.gpu_to_rack)
    assert problem.rack_capacities[1] == 2
    assert np.argwhere(~problem.eligibility).tolist() == [[0, 5], [2, 0]]
    assert problem.separation_pairs == [(0, 2)]


def test_no_rules_leaks_nothing_from_the_real_problem(real):
    problem = build_problem(real, {"rack_limits": {}, "blocked": [], "separate": []})
    assert len(legal_plans(problem)) == 360     # every plan is allowed
    assert len(legal_plans(real)) < 360


def test_does_not_change_the_real_problem(real):
    before = legal_plans(real)
    build_problem(real, {"rack_limits": {"East": 0}, "blocked": [["A", "G3"]], "separate": [["A", "B"]]})
    assert legal_plans(real) == before


@pytest.mark.parametrize("name", ["dev", "test_c"])
def test_true_rules_rebuild_the_real_problem(name):
    for example in load(name)[:100]:
        real = example["problem"]
        assert legal_plans(build_problem(real, true_rules(real))) == legal_plans(real)


def test_missing_key_means_no_rules_of_that_kind(real):
    assert len(legal_plans(build_problem(real, {}))) == 360


@pytest.mark.parametrize("rules, message", [
    ({"blocked": [["E", "G1"]]}, "unknown job: E"),
    ({"blocked": [["D", "G9"]]}, "unknown GPU: G9"),
    ({"blocked": [["D", "G-1"]]}, "unknown GPU: G-1"),
    ({"rack_limits": {"North": 1}}, "unknown rack: North"),
    ({"separate": [["A", "A"]]}, "two different jobs"),
    ({"separate": [["D", "G0"]]}, "separate takes two jobs, but G0 is a GPU"),
    ({"rack_limits": {"East": "two"}}, "whole number"),
    ({"rack_limits": {"East": 1.5}}, "whole number"),
    ({"rack_limits": {"East": True}}, "whole number"),
    ({"rack_limits": {"East": -1}}, "whole number"),
    ({"rack_limits": [["East", 1]]}, "rack_limits must look like"),
    ({"blocked": ["D", "G1"]}, "blocked must look like"),
    ({"blocked": [["D", "G1", "G2"]]}, "blocked must look like"),
    ({"blocked": [[3, 1]]}, "blocked must look like"),
    ({"blocked": None}, "blocked must look like"),
    ({"separate": [["A"]]}, "separate must look like"),
    ({"rack_limit": {"East": 1}}, "unknown key: rack_limit"),
    ([], "rules must be an object"),
    ("no rules", "rules must be an object"),
])
def test_bad_rules_give_a_clear_error(real, rules, message):
    with pytest.raises(ValueError, match=message):
        build_problem(real, rules)


def test_solve_tool_returns_the_best_plan(real):
    assert solve_tool(real, true_rules(real)) == {
        "status": "OPTIMAL",
        "cost": 10,
        "plan": {"A": "G4", "B": "G5", "C": "G0", "D": "G3"},
    }


def test_solve_tool_uses_only_the_models_rules(real):
    # Without the limit on East, a plan the real rules forbid can win.
    result = solve_tool(real, {"blocked": [["A", "G4"], ["D", "G0"], ["D", "G1"]]})
    assert result["plan"] == {"A": "G2", "B": "G5", "C": "G0", "D": "G3"}


def test_solve_tool_says_when_nothing_is_possible(real):
    assert solve_tool(real, {"rack_limits": {"East": 0}}) == {"status": "INFEASIBLE"}


@pytest.mark.parametrize("rules, message", [
    ({"blocked": [["E", "G1"]]}, "unknown job: E"),
    ({"blocked": [["D", "G9"]]}, "unknown GPU: G9"),
    ("no rules", "rules must be an object"),
])
def test_solve_tool_returns_errors_instead_of_crashing(real, rules, message):
    assert solve_tool(real, rules) == {"error": message}


def test_solve_tool_agrees_with_brute_force():
    for example in load("dev")[:50]:
        real = example["problem"]
        result = solve_tool(real, true_rules(real))
        json.dumps(result)     # the model reads this as JSON, so it must convert
        best_cost, best_plans = brute_force(real)
        assert result["cost"] == best_cost
        assert tuple(int(result["plan"][job][1:]) for job in JOBS) in best_plans
