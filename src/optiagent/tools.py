from optiagent.problem import AssignmentProblem, validate
import numpy as np
from optiagent.optimizer import solve_cpsat

JOB_IDS = {"A": 0, "B": 1, "C": 2, "D": 3}
GPU_IDS = {"G0": 0, "G1": 1, "G2": 2, "G3": 3, "G4": 4, "G5": 5}
RACK_IDS = {"East": 0, "West": 1}
JOBS = "ABCD"

def look_up(name, ids, kind):
    """Turn a name into its number: look_up("D", JOB_IDS, "job") gives 3."""
    if name not in ids:
        raise ValueError(f"unknown {kind}: {name}")
    return ids[name]

def check_format(rules) -> dict:
    """Raise a ValueError unless rules has the right shape. A missing key means no rules of that kind."""
    if not isinstance(rules, dict):
        raise ValueError("rules must be an object")
    full = {"rack_limits": {}, "blocked": [], "separate": []}
    for key in rules:
        if key not in full:
            raise ValueError(f"unknown key: {key}. Use rack_limits, blocked and separate")
    full.update(rules)

    if not isinstance(full["rack_limits"], dict):
        raise ValueError('rack_limits must look like {"East": 2}')
    for rack, limit in full["rack_limits"].items():
        if type(limit) is not int or limit < 0:
            raise ValueError(f"rack_limits: the limit for {rack} must be a whole number, 0 or more")

    for key, example in [("blocked", '[["A", "G0"]]'), ("separate", '[["A", "B"]]')]:
        entries = full[key]
        if not isinstance(entries, list) or not all(
            isinstance(entry, list) and len(entry) == 2 and all(isinstance(name, str) for name in entry)
            for entry in entries
        ):
            raise ValueError(f"{key} must look like {example}")
    return full


def build_problem(real: AssignmentProblem, rules: dict) -> AssignmentProblem:
    """Combine the real costs and racks with only the rules the model wrote."""
    rules = check_format(rules)
    costs = real.costs
    gpu_to_rack = real.gpu_to_rack
    num_jobs = real.num_jobs
    num_gpus = real.num_gpus
    num_racks = real.num_racks
    rack_capacities = np.full(num_racks, num_gpus)     # a limit this high is no limit
    separation_pairs = []

    eligibility = np.ones((num_jobs, num_gpus), dtype=bool)

    for rack, limit in rules["rack_limits"].items():
        rack_capacities[look_up(rack, RACK_IDS, 'rack')] = limit

    for blocked in rules["blocked"]:
        eligibility[look_up(blocked[0], JOB_IDS, 'job'), look_up(blocked[1], GPU_IDS, 'GPU')] = False

    for separated in rules["separate"]:
        for name in separated:
            if name in GPU_IDS:
                raise ValueError(f"separate takes two jobs, but {name} is a GPU. To keep a job off a GPU, use blocked")
        separation_pairs.append((look_up(separated[0], JOB_IDS, 'job'), look_up(separated[1], JOB_IDS, 'job')))

    problem = AssignmentProblem(
        costs = costs,
        gpu_to_rack = gpu_to_rack,
        rack_capacities = rack_capacities,
        eligibility = eligibility,
        separation_pairs = separation_pairs
    )
    validate(problem)
    return problem

def solve_tool(real: AssignmentProblem, rules: dict) -> dict:
    """The tool the model calls: solve the problem its rules describe."""
    try:
        problem = build_problem(real, rules)
    except ValueError as error:
        return {"error": str(error)}

    status, cost, assignment = solve_cpsat(problem)
    if status != "OPTIMAL":
        return {"status": status}

    plan = {}
    for job, gpu in enumerate(assignment):
        plan[JOBS[job]] = f"G{gpu}"
    return {"status": status, "cost": cost, "plan": plan}
