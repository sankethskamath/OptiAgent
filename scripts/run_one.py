"""Run one practice question: uv run --group model python scripts/run_one.py 4"""

import sys

from optiagent.agent import run_episode
from optiagent.benchmark import load
from optiagent.grader import grade
from optiagent.model import load_model
from optiagent.tools import build_problem

number = int(sys.argv[1]) if len(sys.argv) > 1 else 4
example = load("dev")[number]
real = example["problem"]

model = load_model("Qwen/Qwen3-1.7B")
trace = run_episode(model, real, example["request"])

for message in trace["messages"][1:]:
    print(f"\n--- {message['role']} ---\n{message['content']}")

print("\n--- grade ---")
if trace["submitted"]:
    right_plan, right_rules, counterexample = grade(real, build_problem(real, trace["rules"]), trace["plan"])
    print("Right plan: ", right_plan)
    print("Right rules:", right_rules)
    if counterexample:
        print("Plan that shows the mistake:", counterexample)
else:
    print("Never submitted a plan")
