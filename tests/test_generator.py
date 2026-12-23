import numpy as np
import pytest

from optiagent.brute_force import brute_force
from optiagent.generator import generate
from optiagent.problem import validate

ALL_RULES = {"capacity", "eligibility", "separation"}
SEEDS = range(200)


@pytest.mark.parametrize("rules", [
    set(),
    {"capacity"},
    {"eligibility"},
    {"separation"},
    {"capacity", "eligibility"},
    {"capacity", "separation"},
    {"eligibility", "separation"},
    ALL_RULES,
], ids=lambda rules: "+".join(sorted(rules)) or "no_rules")
def test_only_requested_rules_appear(rules):
    for seed in SEEDS:
        problem = generate(seed, rules)
        validate(problem)
        assert (problem.num_jobs, problem.num_gpus, problem.num_racks) == (4, 6, 2)
        assert sorted(problem.gpu_to_rack) == [0, 0, 0, 1, 1, 1]
        assert problem.costs.min() >= 1 and problem.costs.max() <= 9
        # A rack limit of 3 is no limit at all, because each rack has 3 GPUs.
        assert (problem.rack_capacities.min() < 3) == ("capacity" in rules)
        assert (not problem.eligibility.all()) == ("eligibility" in rules)
        assert len(problem.separation_pairs) == ("separation" in rules)


def test_every_problem_has_a_solution():
    for seed in range(50):
        assert brute_force(generate(seed, ALL_RULES))[1]


def test_same_seed_gives_same_problem():
    a, b = generate(7, ALL_RULES), generate(7, ALL_RULES)
    assert np.array_equal(a.costs, b.costs)
    assert np.array_equal(a.gpu_to_rack, b.gpu_to_rack)
    assert np.array_equal(a.rack_capacities, b.rack_capacities)
    assert np.array_equal(a.eligibility, b.eligibility)
    assert a.separation_pairs == b.separation_pairs


def test_different_seeds_give_different_problems():
    assert not np.array_equal(generate(1, set()).costs, generate(2, set()).costs)


def test_random_choices_cover_every_option():
    problems = [generate(seed, ALL_RULES) for seed in SEEDS]
    limited = {(int(p.rack_capacities.argmin()), int(p.rack_capacities.min())) for p in problems}
    assert limited == {(0, 1), (0, 2), (1, 1), (1, 2)}
    assert {int(job) for p in problems for pair in p.separation_pairs for job in pair} == {0, 1, 2, 3}
    assert {int((~p.eligibility).sum()) for p in problems} == {1, 2, 3}
    assert not np.logical_and.reduce([p.eligibility for p in problems]).any()
