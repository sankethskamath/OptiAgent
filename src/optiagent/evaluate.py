from optiagent.tools import build_problem
from optiagent.grader import grade, legal_plans

def score_episode(real, trace) -> dict:
    if not trace['submitted']:
        return {
            "submitted": False,
            "solution_correct": False,
            "formulation_correct": False,
            "missed_rule": False,
            "invented_rule": False
        }
    proposed = build_problem(real, trace['rules'])
    solution_correct, formulation_correct, _ = grade(real, proposed, trace["plan"])
    lp_real = legal_plans(real) 
    lp_proposed = legal_plans(proposed)
    invented_rule = True if len(lp_real - lp_proposed) != 0 else False
    missed_rule = True if len(lp_proposed - lp_real) != 0 else False

    return {
        "submitted": True,
        "solution_correct": solution_correct,
        "formulation_correct": formulation_correct,
        "missed_rule": missed_rule,
        "invented_rule": invented_rule
    }