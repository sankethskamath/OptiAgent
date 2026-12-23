from dataclasses import replace

import numpy as np
import pytest

from optiagent.brute_force import brute_force, first_violation
from optiagent.problem import AssignmentProblem
from test_problem import four_job_problem


def two_job_problem():
    eligibility = np.ones((2, 3), dtype=bool)
    eligibility[1, 0] = False
    return AssignmentProblem(
        costs=np.array([[5, 1, 4], [2, 6, 3]]),
        gpu_to_rack=np.array([0, 0, 1]),
        rack_capacities=np.array([1, 2]),
        eligibility=eligibility,
        separation_pairs=[(0, 1)],
    )


@pytest.mark.parametrize("plan", [(0, 2), (1, 2), (2, 1)])
def test_two_job_legal_plans(plan):
    assert first_violation(two_job_problem(), plan) is None


@pytest.mark.parametrize("plan", [(0, 1), (1, 0), (2, 0), (1, 1)])
def test_two_job_illegal_plans(plan):
    assert isinstance(first_violation(two_job_problem(), plan), str)


@pytest.mark.parametrize("plan", [(0, 4, 5, 1), (3, 0, 4, 1)])
def test_four_job_legal_plans(plan):
    assert first_violation(four_job_problem(), plan) is None


# Each plan breaks exactly one rule, so removing any check makes a test fail.
@pytest.mark.parametrize("plan", [
    pytest.param((0, 4, 5), id="too_short"),
    pytest.param((0, 4, 5, 1, 2), id="too_long"),
    pytest.param((0, 4, 5, 6), id="gpu_does_not_exist"),
    pytest.param((0, 4, 1, -1), id="negative_gpu"),
    pytest.param((0, 4, 4, 1), id="gpu_used_twice"),
    pytest.param((2, 4, 5, 1), id="not_eligible"),
    pytest.param((0, 1, 2, 3), id="rack_over_capacity"),
    pytest.param((0, 1, 5, 4), id="pair_on_same_rack"),
])
def test_four_job_illegal_plans(plan):
    assert isinstance(first_violation(four_job_problem(), plan), str)


def test_brute_force_two_jobs():
    assert brute_force(two_job_problem()) == (4, [(1, 2)])


# The README example: raising one price changes the best cost from 2 to 7.
@pytest.mark.parametrize("price, best_cost", [(1, 2), (6, 7)])
def test_brute_force_readme_example(price, best_cost):
    problem = AssignmentProblem(
        costs=np.array([[1, 9, 8, 9], [9, 2, price, 7]]),
        gpu_to_rack=np.array([0, 0, 1, 1]),
        rack_capacities=np.array([1, 2]),
        eligibility=np.ones((2, 4), dtype=bool),
        separation_pairs=[],
    )
    assert brute_force(problem) == (best_cost, [(0, 2)])


def test_brute_force_returns_every_tie():
    problem = replace(two_job_problem(), costs=np.ones((2, 3), dtype=int))
    best_cost, best_plans = brute_force(problem)
    assert best_cost == 2
    assert set(best_plans) == {(0, 2), (1, 2), (2, 1)}
    assert len(best_plans) == 3


def test_brute_force_more_jobs_than_gpus():
    problem = AssignmentProblem(
        costs=np.ones((5, 3), dtype=int),
        gpu_to_rack=np.array([0, 0, 1]),
        rack_capacities=np.array([2, 1]),
        eligibility=np.ones((5, 3), dtype=bool),
        separation_pairs=[],
    )
    assert brute_force(problem) == (None, [])


def test_brute_force_job_without_a_gpu():
    problem = two_job_problem()
    problem.eligibility[0, :] = False
    assert brute_force(problem) == (None, [])
