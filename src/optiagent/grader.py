from optiagent.brute_force import first_violation, brute_force
from itertools import permutations

def legal_plans(problem) -> set:
    legal_assignments = set()
    for assignment in permutations(range(problem.num_gpus), problem.num_jobs):
        if first_violation(problem, assignment) is not None:
            continue
        legal_assignments.add(assignment)
    return legal_assignments

def grade(real, proposed, plan):
    solution_correct = plan in brute_force(real)[1]
    real_legal_plans = legal_plans(real)
    proposed_legal_plans = legal_plans(proposed)
    formulation_correct = real_legal_plans == proposed_legal_plans
    example = None
    if not formulation_correct:
        example = next(iter(real_legal_plans ^ proposed_legal_plans), None)
    return (solution_correct, formulation_correct, example)



    
    