import numpy as np
import pytest

from optiagent.brute_force import brute_force
from optiagent.optimizer import solve_cpsat
from optiagent.problem import AssignmentProblem, validate
from test_brute_force import two_job_problem
from test_problem import four_job_problem


def random_problem(seed):
    rng = np.random.default_rng(seed)
    jobs = int(rng.integers(2, 5))
    gpus = int(rng.integers(3, 7))
    racks = int(rng.integers(2, 4))
    pairs = [(i, j) for i in range(jobs) for j in range(i + 1, jobs)]
    return AssignmentProblem(
        costs=rng.integers(1, 10, size=(jobs, gpus)),
        gpu_to_rack=rng.integers(0, racks, size=gpus),
        rack_capacities=rng.integers(1, 4, size=racks),
        eligibility=rng.random((jobs, gpus)) < 0.75,
        separation_pairs=[pair for pair in pairs if rng.random() < 0.3],
    )


def test_two_jobs():
    assert solve_cpsat(two_job_problem()) == ("OPTIMAL", 4, (1, 2))


def test_four_jobs():
    assert solve_cpsat(four_job_problem()) == ("OPTIMAL", 14, (0, 4, 5, 1))


def test_impossible():
    problem = two_job_problem()
    problem.eligibility[0, :] = False
    assert solve_cpsat(problem) == ("INFEASIBLE", None, None)


@pytest.mark.parametrize("seed", range(100))
def test_agrees_with_brute_force(seed):
    problem = random_problem(seed)
    validate(problem)
    best_cost, best_plans = brute_force(problem)
    status, cost, plan = solve_cpsat(problem)
    if not best_plans:
        assert (status, cost, plan) == ("INFEASIBLE", None, None)
    else:
        assert status == "OPTIMAL"
        assert cost == best_cost
        assert plan in best_plans
