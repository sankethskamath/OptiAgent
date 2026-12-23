from dataclasses import replace

import numpy as np
import pytest

from optiagent.brute_force import brute_force, first_violation
from optiagent.generator import generate
from optiagent.grader import grade, legal_plans
from test_brute_force import two_job_problem
from test_problem import four_job_problem

ALL_RULES = {"capacity", "eligibility", "separation"}


def forget(problem, rule):
    """The rules a model would propose if it missed one of them."""
    return replace(problem, **{
        "capacity": {"rack_capacities": np.array([3, 3])},
        "eligibility": {"eligibility": np.ones_like(problem.eligibility)},
        "separation": {"separation_pairs": []},
    }[rule])


def test_legal_plans_two_jobs():
    assert legal_plans(two_job_problem()) == {(0, 2), (1, 2), (2, 1)}


def test_right_plan_right_rules():
    problem = four_job_problem()
    assert grade(problem, four_job_problem(), (0, 4, 5, 1)) == (True, True, None)


def test_right_plan_wrong_rules():
    # The lucky answer: forgetting that Y can't use G0 still gives the best plan.
    real = two_job_problem()
    proposed = replace(real, eligibility=np.ones((2, 3), dtype=bool))
    assert grade(real, proposed, (1, 2)) == (True, False, (2, 0))


@pytest.mark.parametrize("plan", [
    pytest.param((3, 0, 4, 1), id="legal_but_not_cheapest"),
    pytest.param((2, 4, 5, 1), id="cheaper_but_illegal"),
    pytest.param((0, 4, 5), id="job_missing"),
    pytest.param((0, 4, 5, 99), id="gpu_does_not_exist"),
    pytest.param(None, id="no_plan"),
])
def test_wrong_plan_right_rules(plan):
    problem = four_job_problem()
    assert grade(problem, four_job_problem(), plan) == (False, True, None)


def test_every_tied_plan_counts():
    problem = replace(two_job_problem(), costs=np.ones((2, 3), dtype=int))
    for plan in [(0, 2), (1, 2), (2, 1)]:
        assert grade(problem, problem, plan)[0] is True


def test_same_rules_written_differently():
    real = four_job_problem()
    reordered = replace(real, separation_pairs=[(3, 2)])
    assert grade(real, reordered, (0, 4, 5, 1)) == (True, True, None)
    # A limit of 3 and a limit of 5 allow the same plans, because West has 3 GPUs.
    looser = replace(real, rack_capacities=np.array([2, 5]))
    assert grade(real, looser, (0, 4, 5, 1)) == (True, True, None)


def test_invented_rule_is_wrong():
    real = four_job_problem()
    proposed = replace(real, separation_pairs=[(2, 3), (0, 1)])
    _, formulation_correct, example = grade(real, proposed, (0, 4, 5, 1))
    assert formulation_correct is False
    assert example in legal_plans(real) - legal_plans(proposed)


@pytest.mark.parametrize("rule", sorted(ALL_RULES))
def test_forgotten_rule_is_caught(rule):
    for seed in range(20):
        real = generate(seed, {rule})
        proposed = forget(real, rule)
        _, formulation_correct, example = grade(real, proposed, brute_force(proposed)[1][0])
        assert formulation_correct is False
        # The example shows the mistake: the model allows it, the real rules don't.
        assert first_violation(proposed, example) is None
        assert first_violation(real, example) is not None
