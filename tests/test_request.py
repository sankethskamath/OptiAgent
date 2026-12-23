import re
from itertools import combinations

import numpy as np
import pytest

from optiagent.generator import generate
from optiagent.request import (
    CAPACITY,
    ELIGIBILITY,
    JOBS,
    RACKS,
    SEPARATION,
    UNSEEN_CAPACITY,
    UNSEEN_ELIGIBILITY,
    UNSEEN_SEPARATION,
    describe_rules,
    render,
)

ALL_RULES = ("capacity", "eligibility", "separation")
EVERY_COMBINATION = [set(c) for n in range(4) for c in combinations(ALL_RULES, n)]


def pattern(template):
    text = re.escape(template).replace(r"\{a\}", "(?P<a>.+?)").replace(r"\{b\}", "(?P<b>.+?)")
    return re.compile(text)


def read_back(sentences, unseen=False):
    """Recover the rules from the English alone."""
    phrasings = [
        ("limit", UNSEEN_CAPACITY if unseen else CAPACITY),
        ("blocked", UNSEEN_ELIGIBILITY if unseen else ELIGIBILITY),
        ("pair", UNSEEN_SEPARATION if unseen else SEPARATION),
    ]
    limits, blocked, pairs = {}, set(), set()
    for sentence in sentences:
        found = [
            (kind, match["a"], match["b"])
            for kind, templates in phrasings
            for template in templates
            if (match := pattern(template).fullmatch(sentence))
        ]
        assert len(found) == 1, f"{sentence!r} matches {len(found)} templates"
        kind, a, b = found[0]
        if kind == "limit":
            limits[RACKS.index(a)] = int(b.split()[0])
        elif kind == "blocked":
            blocked.add((JOBS.index(a), int(b.removeprefix("G"))))
        else:
            pairs.add(frozenset((JOBS.index(a), JOBS.index(b))))
    return limits, blocked, pairs


@pytest.mark.parametrize("unseen", [False, True], ids=["normal", "unseen"])
@pytest.mark.parametrize("rules", EVERY_COMBINATION, ids=lambda r: "+".join(sorted(r)) or "no_rules")
def test_english_matches_the_problem(rules, unseen):
    for seed in range(100):
        problem = generate(seed, rules)
        sentences = describe_rules(problem, np.random.default_rng(seed), unseen)
        limits, blocked, pairs = read_back(sentences, unseen)
        assert limits == {r: c for r, c in enumerate(problem.rack_capacities) if c < 3}
        assert blocked == {(j, g) for j, g in np.argwhere(~problem.eligibility)}
        assert pairs == {frozenset(pair) for pair in problem.separation_pairs}


def test_every_phrasing_gets_used():
    sentences = [s for seed in range(300)
                 for s in describe_rules(generate(seed, ALL_RULES), np.random.default_rng(seed))]
    for template in CAPACITY + ELIGIBILITY + SEPARATION:
        assert any(pattern(template).fullmatch(s) for s in sentences), template


def test_same_seed_gives_same_request():
    problem = generate(3, ALL_RULES)
    assert render(problem, 5) == render(problem, 5)
    assert len({render(problem, seed) for seed in range(20)}) > 10


def test_request_shows_racks_and_costs():
    problem = generate(0, ALL_RULES)
    text = render(problem, 0)
    assert "Rack East: G2, G3, G5" in text
    assert "Rack West: G0, G1, G4" in text
    assert "A | 8 | 6 | 5 | 3 | 3 | 1" in text
    assert "{" not in text and "np." not in text
