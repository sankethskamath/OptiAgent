from optiagent.benchmark import load
from optiagent.evaluate import score_episode

KEYS = ["submitted", "solution_correct", "formulation_correct", "missed_rule", "invented_rule"]
D_BLOCKED = [["D", "G1"], ["D", "G0"]]


def score(plan=(4, 5, 0, 3), submitted=True, **rules):
    """Score a pretend conversation about dev question 4: East holds 1, and D can't use G0 or G1."""
    trace = {"messages": [], "submitted": submitted, "rules": rules, "plan": plan}
    result = score_episode(load("dev")[4]["problem"], trace)
    return [result[key] for key in KEYS]


def test_everything_right():
    assert score(rack_limits={"East": 1}, blocked=D_BLOCKED) == [True, True, True, False, False]


def test_wrong_plan_with_the_right_rules():
    assert score(plan=(4, 5, 3, 2), rack_limits={"East": 1}, blocked=D_BLOCKED) == [True, False, True, False, False]


def test_missed_rule():
    # Still the best plan, but the model forgot that D can't use G1.
    assert score(rack_limits={"East": 1}, blocked=[["D", "G0"]]) == [True, True, False, True, False]


def test_invented_rule():
    blocked = D_BLOCKED + [["A", "G0"]]
    assert score(rack_limits={"East": 1}, blocked=blocked) == [True, True, False, False, True]


def test_missed_one_rule_and_invented_another():
    blocked = [["D", "G0"], ["A", "G0"]]
    assert score(rack_limits={"East": 1}, blocked=blocked) == [True, True, False, True, True]


def test_never_submitted():
    assert score_episode(load("dev")[4]["problem"], {
        "messages": [], "submitted": False, "rules": None, "plan": None,
    }) == dict.fromkeys(KEYS, False)
