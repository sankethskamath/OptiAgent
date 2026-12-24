"""Score a served model on a question set.

uv run --group eval python scripts/evaluate.py --model Qwen/Qwen3-8B --url http://localhost:8000
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from optiagent.agent import TOOLS, run_episode
from optiagent.benchmark import load
from optiagent.evaluate import score_episode

# Qwen3's recommended settings: https://huggingface.co/Qwen/Qwen3-8B
THINKING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 4096}
NOT_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 512}
SCORES = ["submitted", "solution_correct", "formulation_correct", "missed_rule", "invented_rule"]


def served_model(name, url, thinking):
    """Like load_model, but the model runs in a vLLM server, so many questions can run at once."""
    tokenizer = AutoTokenizer.from_pretrained(name)

    def model(messages):
        prompt = tokenizer.apply_chat_template(
            messages, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        body = {"model": name, "prompt": prompt, **(THINKING if thinking else NOT_THINKING)}
        request = urllib.request.Request(
            f"{url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.load(response)["choices"][0]["text"].strip()

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--out", required=True, help="where to save the results, without an extension")
    args = parser.parse_args()

    examples = load(args.split)[:args.limit]
    model = served_model(args.model, args.url, args.thinking)

    def run(example):
        trace = run_episode(model, example["problem"], example["request"])
        return {
            "id": example["id"],
            "rule_types": example["rules"],
            **score_episode(example["problem"], trace),
            "replies": sum(m["role"] == "assistant" for m in trace["messages"]),
            "errors": sum(m["role"] == "tool" and "error" in json.loads(m["content"]) for m in trace["messages"]),
            "trace": trace,
        }

    start = time.time()
    with ThreadPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(run, examples))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")

    summary = {
        "model": args.model,
        "thinking": args.thinking,
        "split": args.split,
        "questions": len(rows),
        **{score: sum(row[score] for row in rows) for score in SCORES},
        "had_an_error": sum(row["errors"] > 0 for row in rows),
        "average_replies": round(sum(row["replies"] for row in rows) / len(rows), 2),
        "seconds": round(time.time() - start),
    }
    Path(f"{out}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
