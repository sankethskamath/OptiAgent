import json
from collections import Counter

import pytest

from optiagent.benchmark import DATA, SPLITS, build, load, problem_to_dict
from optiagent.brute_force import brute_force
from optiagent.grader import grade
from optiagent.problem import validate
from optiagent.request import (
    UNSEEN_CAPACITY,
    UNSEEN_ELIGIBILITY,
    UNSEEN_OPENINGS,
    UNSEEN_SEPARATION,
)


def key(example):
    return json.dumps(problem_to_dict(example["problem"]))


@pytest.mark.parametrize("name", SPLITS)
def test_saved_files_match_the_code(name):
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as file:
        assert [json.loads(line) for line in file] == build(name)


def test_no_problem_appears_twice():
    # Test B is left out because it reuses Test A's problems on purpose.
    keys = [key(example) for name in ["train", "dev", "test_a", "test_c"] for example in load(name)]
    assert len(keys) == len(set(keys)) == 3200


def test_b_is_test_a_with_new_wording():
    for a, b in zip(load("test_a"), load("test_b"), strict=True):
        assert key(a) == key(b)
        assert a["request"] != b["request"]


def test_unseen_wording_appears_only_in_test_b():
    unseen = UNSEEN_CAPACITY + UNSEEN_ELIGIBILITY + UNSEEN_SEPARATION + UNSEEN_OPENINGS
    # The longest piece of each phrasing without a blank in it.
    pieces = [max(text.replace("{b}", "{a}").split("{a}"), key=len) for text in unseen]
    for name in SPLITS:
        text = "\n".join(example["request"] for example in load(name))
        for piece in pieces:
            assert (piece in text) == (name == "test_b"), piece


def test_three_rules_together_appear_only_in_test_c():
    for name in SPLITS:
        most_rules = max(len(example["rules"]) for example in load(name))
        assert most_rules == (3 if name == "test_c" else 2)


def test_rule_mixes_are_balanced():
    counts = Counter(tuple(example["rules"]) for example in load("train"))
    assert len(counts) == 7
    assert max(counts.values()) - min(counts.values()) <= 1


@pytest.mark.parametrize("name", ["dev", "test_a", "test_c"])
def test_correct_answers_get_full_marks(name):
    for example in load(name)[:50]:
        problem = example["problem"]
        validate(problem)
        for plan in brute_force(problem)[1]:
            assert grade(problem, problem, plan) == (True, True, None)
