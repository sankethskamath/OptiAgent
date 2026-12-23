"""Build the frozen benchmark: uv run python -m optiagent.benchmark"""

import json
from pathlib import Path

import numpy as np

from optiagent.generator import generate
from optiagent.problem import AssignmentProblem
from optiagent.request import render

DATA = Path(__file__).parents[2] / "data"

UP_TO_TWO_RULES = [
    [],
    ["capacity"],
    ["eligibility"],
    ["separation"],
    ["capacity", "eligibility"],
    ["capacity", "separation"],
    ["eligibility", "separation"],
]
ALL_THREE_RULES = [["capacity", "eligibility", "separation"]]

# Each set gets its own range of seeds, so no two sets can share one.
# Test B reuses Test A's problems with new wording, so any gap comes from the wording.
SPLITS = {
    "train": {"first_seed": 0, "size": 2000, "rules": UP_TO_TWO_RULES, "unseen": False},
    "dev": {"first_seed": 10_000, "size": 200, "rules": UP_TO_TWO_RULES, "unseen": False},
    "test_a": {"first_seed": 20_000, "size": 500, "rules": UP_TO_TWO_RULES, "unseen": False},
    "test_b": {"first_seed": 20_000, "size": 500, "rules": UP_TO_TWO_RULES, "unseen": True},
    "test_c": {"first_seed": 30_000, "size": 500, "rules": ALL_THREE_RULES, "unseen": False},
}


def problem_to_dict(problem) -> dict:
    return {
        "costs": problem.costs.tolist(),
        "gpu_to_rack": problem.gpu_to_rack.tolist(),
        "rack_capacities": problem.rack_capacities.tolist(),
        "eligibility": problem.eligibility.tolist(),
        "separation_pairs": [[int(a), int(b)] for a, b in problem.separation_pairs],
    }


def problem_from_dict(data) -> AssignmentProblem:
    return AssignmentProblem(
        costs=np.array(data["costs"]),
        gpu_to_rack=np.array(data["gpu_to_rack"]),
        rack_capacities=np.array(data["rack_capacities"]),
        eligibility=np.array(data["eligibility"], dtype=bool),
        separation_pairs=[tuple(pair) for pair in data["separation_pairs"]],
    )


def build(name) -> list[dict]:
    split = SPLITS[name]
    examples = []
    for i in range(split["size"]):
        seed = split["first_seed"] + i
        rules = split["rules"][i % len(split["rules"])]     # take turns, so each mix is equally common
        problem = generate(seed, rules)
        examples.append({
            "id": f"{name}-{i:04d}",
            "seed": seed,
            "rules": rules,
            "request": render(problem, seed, split["unseen"]),
            "problem": problem_to_dict(problem),            # the answer key: never show this to a model
        })
    return examples


def load(name) -> list[dict]:
    """Read a saved set. Each example's problem comes back as an AssignmentProblem."""
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as file:
        examples = [json.loads(line) for line in file]
    for example in examples:
        example["problem"] = problem_from_dict(example["problem"])
    return examples


def main():
    DATA.mkdir(exist_ok=True)
    for name in SPLITS:
        examples = build(name)
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as file:
            for example in examples:
                file.write(json.dumps(example) + "\n")
        print(f"{name}: {len(examples)} examples")


if __name__ == "__main__":
    main()
