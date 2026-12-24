import json
import re
from optiagent.tools import GPU_IDS, solve_tool

SYSTEM = """You place jobs on GPUs at the lowest total cost.

First work out the rules in the user's request and call solve with them. Then call submit with the plan_id of the plan you want. You can call solve at most twice. Include only rules the user states.

Make exactly one tool call per reply."""

PAIR = {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "solve",
            "description": "Find the cheapest plan that follows these rules.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rack_limits": {
                        "type": "object",
                        "description": 'The most jobs a rack can hold, such as {"East": 2}. Leave out racks with no limit.',
                    },
                    "blocked": {
                        "type": "array",
                        "items": PAIR,
                        "description": 'Jobs that cannot use a GPU, such as [["A", "G0"]].',
                    },
                    "separate": {
                        "type": "array",
                        "items": PAIR,
                        "description": 'Jobs that must be in different racks, such as [["A", "B"]].',
                    },
                },
                "required": ["rack_limits", "blocked", "separate"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit a plan that solve returned. This ends the task.",
            "parameters": {
                "type": "object",
                "properties": {"plan_id": {"type": "integer"}},
                "required": ["plan_id"],
            },
        },
    },
]


def parse_tool_call(reply: str) -> tuple[str, dict]:
    """Read the one tool call in a reply, or raise a ValueError the model can learn from."""
    answer = reply.split("</think>")[-1]     # ignore anything the model wrote while thinking
    calls = re.findall(r"<tool_call>(.*?)</tool_call>", answer, re.DOTALL)
    if len(calls) != 1:
        raise ValueError(f"expected exactly one tool call, found {len(calls)}")
    try:
        call = json.loads(calls[0])
    except json.JSONDecodeError:
        raise ValueError("the tool call is not valid JSON") from None
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        raise ValueError('a tool call needs a "name" and "arguments"')
    if call.get("name") not in ("solve", "submit"):
        raise ValueError(f"unknown tool: {call.get('name')}")
    return call["name"], call["arguments"]

def run_episode(model, real, request) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": request},
    ]
    solves = 0
    plans = {}
    for i in range(6):
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})

        try:
            name, arguments = parse_tool_call(reply)
            if name == "solve":
                if solves >= 2:
                    raise ValueError("Too many solve attempts")
                result = solve_tool(real, arguments)
                if "error" not in result:
                    solves += 1     # rules the solver couldn't read don't use up an attempt
                if "plan" in result:
                    result["plan_id"] = solves
                    numbers = tuple(GPU_IDS[gpu] for gpu in result["plan"].values())
                    plans[solves] = (arguments, numbers)
            else:
                plan_id = arguments.get("plan_id")
                if type(plan_id) is not int or plan_id not in plans:
                    raise ValueError(f"no plan with id {plan_id}")
                rules, plan = plans[plan_id]
                return {"messages": messages, "submitted": True, "rules": rules, "plan": plan}
        except ValueError as error:
                result = {"error": str(error)}
        messages.append({"role": "tool", "content": json.dumps(result)})
    
        
    return {"messages": messages, "submitted": False, "rules": None, "plan": None}