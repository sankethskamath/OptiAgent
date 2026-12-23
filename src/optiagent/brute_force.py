from optiagent.problem import AssignmentProblem
import numpy as np
from itertools import permutations


def first_violation(problem: AssignmentProblem, assignment: tuple[int, ...]) -> str | None:
    if problem.num_jobs != len(assignment):
        return "Num jobs does not match assignment length"
    
    for i in range(len(assignment)):
        if assignment[i] >= problem.num_gpus or assignment[i] < 0:
            return f"Job {i} is assigned an invalid gpu"
        
        if not problem.eligibility[i][assignment[i]]:
            return f"Job {i} is not allowed on GPU {assignment[i]}"
        
    if len(set(assignment)) != problem.num_jobs:
        return "At least one GPU appears twice"
    

    for pair in problem.separation_pairs:
        i, j = pair
        if problem.gpu_to_rack[assignment[i]] == problem.gpu_to_rack[assignment[j]]:
            return f"({i}, {j}) are not allowed to be on the same rack"
        
    jobs_per_rack = np.zeros(problem.num_racks)

    for i in range(len(assignment)):
        jobs_per_rack[problem.gpu_to_rack[assignment[i]]] += 1

    for i in range(len(problem.rack_capacities)):
        if problem.rack_capacities[i] < jobs_per_rack[i]:
            return f"Rack {i} is over-capacity"
    
    return None

def brute_force(problem: AssignmentProblem):
    best_cost = float('inf')
    best_plans = []
    for assignment in permutations(range(problem.num_gpus), problem.num_jobs):
        if first_violation(problem, assignment) is not None:
            continue
    
        cost = 0
        for i in range(problem.num_jobs):
            cost += problem.costs[i, assignment[i]]
        if cost == best_cost:
            best_plans.append(assignment)
        elif cost < best_cost:
            best_plans = [assignment]
            best_cost = cost
    if best_cost == float('inf'):
        return (None, [])
    return (best_cost, best_plans)



