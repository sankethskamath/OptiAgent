import numpy as np
from optiagent.problem import AssignmentProblem

def generate(seed, rules) -> AssignmentProblem:
    rng = np.random.default_rng(seed)
    num_jobs = 4
    num_gpus = 6
    num_racks = 2

    costs = rng.integers(1, 10, size = (num_jobs, num_gpus))
    rack_capacities = np.array([3, 3])
    gpu_to_rack = rng.permutation([0]*3 + [1] * 3)
    eligibility = np.ones((num_jobs, num_gpus), dtype=bool)
    separation_pairs = []

    if "capacity" in rules:
        i = rng.integers(0, num_racks)
        limit = rng.integers(1, 3)
        rack_capacities[i] = limit
    
    if "eligibility" in rules:
        num = rng.integers(1, 4)
        for i in range(num):
            j = rng.integers(0, num_jobs)
            g = rng.integers(0, num_gpus)
            eligibility[j, g] = False
    
    if "separation" in rules:
        two_unique = rng.choice(np.arange(0, num_jobs), size=2, replace=False)
        separation_pairs.append((two_unique[0], two_unique[1]))

    return AssignmentProblem(
        costs = costs,
        gpu_to_rack = gpu_to_rack,
        rack_capacities =  rack_capacities,
        eligibility = eligibility, 
        separation_pairs = separation_pairs
    )