from dataclasses import replace

import numpy as np
import pytest

from optiagent.problem import AssignmentProblem, validate


def four_job_problem():
    costs = np.array([[4, 8, 3, 7, 6, 9],      
                  [5, 2, 7, 8, 4, 6],
                  [8, 6, 5, 3, 7, 2],
                  [7, 4, 8, 6, 2, 5]])     
    gpu_to_rack = np.array([0, 0, 0, 1, 1, 1])
    rack_capacities = np.array([2, 3])
    eligibility = np.ones((4, 6), dtype=bool)
    eligibility[0, 2] = False         
    separation_pairs = [(2, 3)]       
    p = AssignmentProblem(
        costs = costs,
        gpu_to_rack = gpu_to_rack,
        rack_capacities = rack_capacities,
        eligibility = eligibility,
        separation_pairs = separation_pairs
    )
    return p

def test_counts_four_jobs():

    p = four_job_problem()

    assert p.num_gpus == 6
    assert p.num_jobs == 4
    assert p.num_racks == 2

def test_counts_two_jobs():
    costs = np.array([[5, 1, 4],      # job X (row 0)
                  [2, 6, 3]])     # job Y (row 1)
    gpu_to_rack = np.array([0, 0, 1])
    rack_capacities = np.array([1, 2])
    eligibility = np.ones((2, 3), dtype=bool)
    eligibility[1, 0] = False         # Y can't use G0
    separation_pairs = [(0, 1)]       # X and Y
    p = AssignmentProblem(
        costs = costs,
        gpu_to_rack = gpu_to_rack,
        rack_capacities = rack_capacities,
        eligibility = eligibility,
        separation_pairs = separation_pairs
    )

    assert p.num_gpus == 3
    assert p.num_jobs == 2
    assert p.num_racks == 2


@pytest.mark.parametrize("field, bad_value, word", [
    ("costs", np.array([1, 2, 3]), "costs"),                              # 1D
    ("costs", np.ones((4, 6)), "costs"),                                  # decimals
    ("gpu_to_rack", np.array([0, 0, 0, 1, 1]), "gpu_to_rack"),            # 5 entries, needs 6
    ("gpu_to_rack", np.zeros((6, 1), dtype=int), "gpu_to_rack"),          # 2D
    ("gpu_to_rack", np.array([0, 0, 0, 1, 1, 0.5]), "gpu_to_rack"),       # decimal rack
    ("gpu_to_rack", np.array([0, 0, 0, 1, 1, -1]), "gpu_to_rack"),        # negative rack
    ("gpu_to_rack", np.array([0, 0, 0, 1, 1, 2]), "gpu_to_rack"),         # only racks 0 and 1 exist
    ("rack_capacities", np.array([[2, 3]]), "rack_capacities"),           # 2D
    ("rack_capacities", np.array([2.5, 3]), "rack_capacities"),           # decimal capacity
    ("rack_capacities", np.array([-1, 3]), "rack_capacities"),            # negative capacity
    ("eligibility", np.ones((4, 5), dtype=bool), "eligibility"),          # wrong shape
    ("eligibility", np.ones((4, 6), dtype=int), "eligibility"),           # not booleans
    ("separation_pairs", [(0, 4)], "separation_pairs"),                   # only jobs 0 to 3 exist
    ("separation_pairs", [(-1, 0)], "separation_pairs"),                  # negative job
    ("separation_pairs", [(1, 1)], "separation_pairs"),                   # same job twice
])
def test_rejects_bad_input(field, bad_value, word):
    problem = replace(four_job_problem(), **{field: bad_value})
    with pytest.raises(ValueError, match=word):
        validate(problem)


def job_without_a_gpu():
    eligibility = np.ones((4, 6), dtype=bool)
    eligibility[0, :] = False
    return eligibility


# Unusual or impossible problems are still valid inputs.
@pytest.mark.parametrize("changes", [
    {},                                                                   # the four-job problem
    {"costs": np.ones((4, 6), dtype=np.int32)},                           # another integer size
    {"separation_pairs": []},
    {"rack_capacities": np.array([0, 3])},
    {"eligibility": job_without_a_gpu()},
])
def test_accepts_valid_input(changes):
    validate(replace(four_job_problem(), **changes))


def test_accepts_more_jobs_than_gpus():
    validate(AssignmentProblem(
        costs=np.ones((5, 3), dtype=int),
        gpu_to_rack=np.array([0, 0, 1]),
        rack_capacities=np.array([2, 1]),
        eligibility=np.ones((5, 3), dtype=bool),
        separation_pairs=[],
    ))
