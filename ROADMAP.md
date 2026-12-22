# OptiAgent course

Six assignments, from an empty repo to a trained and deployed model. You write the code. An AI teacher guides you, following [AGENTS.md](AGENTS.md). [PROGRESS.md](PROGRESS.md) tracks where you are.

**To start or resume a session, tell the AI:** "Read AGENTS.md and teach me the next step."

| # | Assignment | You finish with |
|---|---|---|
| 1 | [Environment and grader](#1-environment-and-grader) | A tested problem generator, solver and grader |
| 2 | [Agent and baseline](#2-agent-and-baseline) | A working agent and a decision on whether training is worth it |
| 3 | [Supervised fine-tuning](#3-supervised-fine-tuning) | A trained adapter compared fairly with prompting |
| 4 | [Deployment](#4-deployment) | A served model with measured latency and a tested rollback |
| 5 | [Reinforcement learning](#5-reinforcement-learning) | A GRPO run comparing two rewards |
| 6 | [Scale up and publish](#6-scale-up-and-publish) | A larger model and a finished portfolio page |

[Optional extensions](#optional-extensions) come after assignment 6. Assignments 1–4 already make a complete project.

**How to use each step.** Read the resource, build to the spec, then meet the **Done when** line. Steps marked **Core** are yours to write without generated code. Signatures are suggestions, so change them if you can say why.

**Before you start:** CS336 Assignment 1, or equivalent knowledge of transformers and training loops.

---

## 1. Environment and grader

**Big picture.** You need a program that can say whether an answer is right before you can improve a model. You'll solve each problem two independent ways, so a bug in one shows up as a disagreement. No GPU needed.

### 1.1 Represent a problem · Core

**Build** `AssignmentProblem` in `src/optiagent/problem.py`.

| Field | Shape | Meaning |
|---|---|---|
| `costs` | jobs × GPUs, integers | Cost of each placement |
| `gpu_to_rack` | one per GPU | Rack ID, starting at 0 |
| `rack_capacities` | one per rack | Most jobs allowed at once |
| `eligibility` | jobs × GPUs, booleans | Which placements are allowed |
| `separation_pairs` | list of job pairs | Jobs that must be in different racks |

Each job gets exactly one GPU, and each GPU holds at most one job. Use this fixture throughout:

| Job | G0 | G1 | G2 | G3 | G4 | G5 |
|---|---:|---:|---:|---:|---:|---:|
| A | 4 | 8 | 3 | 7 | 6 | 9 |
| B | 5 | 2 | 7 | 8 | 4 | 6 |
| C | 8 | 6 | 5 | 3 | 7 | 2 |
| D | 7 | 4 | 8 | 6 | 2 | 5 |

G0–G2 are in East (capacity 2) and G3–G5 in West (capacity 3). A can't use G2. C and D need different racks.

**Done when** a test builds the fixture and derives 4 jobs, 6 GPUs and 2 racks from the arrays. Also find, by hand, the cost of A→G0, B→G4, C→G5, D→G1 and whether it's legal.

### 1.2 Validate inputs · Core

**Read** [pytest parametrization](https://docs.pytest.org/en/stable/how-to/parametrize.html).
**Build** `validate(problem)`, which raises a clear error for bad shapes, types, rack IDs, capacities or job pairs.
**Watch for** malformed versus impossible. Five jobs on three GPUs is a valid problem with no solution.
**Done when** each kind of bad input has a test, and the impossible case passes validation.

### 1.3 Solve by brute force · Core

**Read** [itertools.permutations](https://docs.python.org/3/library/itertools.html#itertools.permutations).
**Build**
- `first_violation(problem, assignment) -> str | None`
- `brute_force(problem) -> (best_cost, all_best_assignments)`

**Done when** it handles ties and impossible problems, and matches the [two-job example](README.md#a-failure-worth-catching) before and after the price change.

### 1.4 Solve with OR-Tools · Core

**Read** [Assignment with Teams](https://developers.google.com/optimization/assignment/assignment_teams), then [CP-SAT statuses](https://developers.google.com/optimization/cp/cp_solver).
**Build** `solve_cpsat(problem)`, returning status, cost and assignment. Write the constraints on paper first. Don't reuse code from 1.3.
**Done when** both solvers agree on 100 seeded problems, including impossible ones.

### 1.5 Generate problems and requests · Core

**Build**
- `generate(seed, ...) -> AssignmentProblem`
- `render(problem, seed) -> str`, the request the model will see

Write varied, realistic requests with indirect phrasing, irrelevant details and rules mentioned out of order. Check that each version still means the same thing.
**Watch for** leaks. The model must never see the answer or the structured rules, and position shouldn't give anything away.
**Done when** you've checked 20 requests by hand and know how often each rule actually changes the set of legal assignments.

### 1.6 Grade answers · Core

**Read** [Hamel Husain on evals](https://hamel.dev/blog/posts/evals/).
**Build** `grade(problem, proposed_rules, assignment)` with two scores:
- **Solution:** is the plan legal and the cheapest possible?
- **Formulation:** do the proposed rules allow exactly the same assignments as the real ones? If not, return one assignment that shows the difference.

**Done when** the grader catches a removed rule, a tightened capacity and swapped IDs whenever they change the legal assignments, and gives credit to equivalent rules.

### 1.7 Freeze the benchmark

**Build** splits by underlying problem, with saved seeds and no duplicates:

| Split | Cases | Contents |
|---|---:|---|
| Training | as needed | One or two rule types |
| Development | 200 | For prompts, debugging and choosing checkpoints |
| Test A | 500 | Familiar rule combinations |
| Test B | 500 | New wording |
| Test C | 500 | All three rule types together |

**Why 500?** At around 80% accuracy, 50 cases leave about ±11 points of uncertainty. 500 leave about ±3.5.
**Done when** one command rebuilds the same benchmark. Set up CI here so tests run on every push. Don't look at test scores until assignment 3.

> **Explain without notes:** How could both solvers agree and still be wrong?

---

## 2. Agent and baseline

**Big picture.** The model reads a request, proposes rules, calls the solver and submits a plan. Then you find out how good it is before any training.

### 2.1 Run the model

**Read** the [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B).
**Build** a script that renders a chat template, prints the token IDs, generates, and decodes only the new tokens.
**Done when** you can point to every special token and say what it does.

### 2.2 Tools and agent loop · Core

**Read** [Transformers tool use](https://huggingface.co/docs/transformers/chat_extras).
**Build**
- `solve(rules)`, returning a plan ID, status, cost and assignment
- `submit(plan_id)`, ending the episode
- `run_episode(model, task) -> Trace`, allowing two solves and one submission

**Watch for** malformed calls, old plan IDs, missing submissions, and anything left over from the last episode. Never run model output as code.
**Done when** each of those has a test and a saved trace can be replayed.

### 2.3 Measure the baselines

**Build** a comparison on the 200 development cases: direct prediction, few-shot, and few-shot with one revision. Record accuracy, invalid calls, tokens and latency. Log runs in a tracker such as Weights & Biases.
**Done when** one command reproduces the table, and you've sorted the failures into bad format, missed rule, invented rule and bad revision.

### 2.4 Checkpoint: is training worth it?

Look at the best few-shot formulation score.

| Score | Do this |
|---|---|
| Below about 20% | Simplify the requests, or try a larger model |
| About 20–70% | Go to assignment 3 |
| Above about 70% | Add rule types or harder requests, then rebuild the benchmark |

The cutoffs are rules of thumb. If most failures are formatting, fix the interface first.
**Done when** you've written a short note with your decision and the evidence.

> **Explain without notes:** When would a better prompt or parser beat a training run?

---

## 3. Supervised fine-tuning

**Big picture.** Show the model verified examples of good behavior, and train a small set of added weights to imitate them.

### 3.1 Make demonstrations

**Build** about 500 training examples using real solver responses, including some that recover from an error.
**Done when** every example replays correctly and uses only information the agent would have had.

### 3.2 Mask the loss · Core

**Build** `build_labels(...)`, so only the assistant's own tokens count toward the loss.
**Done when** you've printed the trained-on tokens for one example and confirmed that requests, solver output and padding are excluded and the final submission isn't cut off.

### 3.3 Write LoRA by hand · Core

**Read** [LoRA, section 4](https://arxiv.org/abs/2106.09685) and the [PEFT guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).
**Build** `LoRALinear`, wrapping a frozen linear layer.
**Done when** tests show the output starts unchanged, only the adapter trains, and the merged and unmerged versions match.

### 3.4 Train

**Read** [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer), then skim [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/).
**Build** a TRL and PEFT training script. First overfit 16 examples to prove the wiring works. Then restart from the base model and train for one epoch at rank 16.
**Done when** you have loss, gradient norm, memory and time logged for a full run.

### 3.5 Evaluate

**Build** a comparison of the reloaded adapter against your best prompt, with the same tools and limits. Tune on development cases, then run the test sets once.
**Done when** you have a results table with uncertainty, and you know how much of the gain is just better formatting.

> **Explain without notes:** Training loss fell and formatting improved, but fewer plans are correct. What do you check first?

---

## 4. Deployment

**Big picture.** Turn a checkpoint into something another engineer could run. Doing this before RL gives you a complete project early.

### 4.1 Serve it

**Read** [vLLM serving](https://docs.vllm.ai/en/stable/serving/online_serving/).
**Build** an endpoint and a small command-line demo, with the model, adapter, tokenizer and dependencies pinned.
**Done when** a fresh setup works from the README alone.

### 4.2 Measure and improve it

**Read** the Scaling Book on [inference](https://jax-ml.github.io/scaling-book/inference/).
**Build** a load test reporting median and p95 latency, throughput and memory. Then change one thing, such as batching or quantization.
**Done when** you have before and after numbers for both speed and accuracy.

### 4.3 Roll it back

**Build** a regression check that blocks a bad model and restores the previous model and prompt.
**Done when** you've broken it on purpose and watched it recover.

> **Explain without notes:** Could a faster model with more invalid plans cost more per correct answer?

---

## 5. Reinforcement learning

**Big picture.** Instead of copying examples, the model tries several answers and learns from which ones score well. The interesting question is what it learns when the score has a loophole.

### 5.1 Write the loss · Core

**Read** the [RLHF Book](https://rlhfbook.com/) on policy gradients and [DeepSeekMath](https://arxiv.org/abs/2402.03300) on GRPO. [CS336 Assignment 5](https://github.com/stanford-cs336/assignment5-alignment) covers the same ground.
**Build**
- `group_advantages(rewards)`
- `policy_loss(logprobs, mask, advantages)`

**Done when** tests show that raising a good answer's probability lowers the loss, and a group with identical rewards doesn't produce NaNs.

### 5.2 Test the rewards first

**Build** four samples for each of 32 training problems, scored with both rewards:
- **Outcome only:** the plan is legal and cheapest
- **Outcome plus rules:** the proposed rules must also match

**Watch for** groups where every answer gets the same reward. The model learns nothing from those.
**Done when** you know how often groups are mixed, and how often the two rewards disagree.

### 5.3 Train and compare

**Read** [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer).
**Build** one small single-turn run per reward, plus extra SFT from the same checkpoint for comparison. Generate a fresh test set for this.
**Done when** you can show how each run changed solution and formulation accuracy, and what each one cost.

> **Explain without notes:** Why might reward go up while performance on new rule combinations goes down?

---

## 6. Scale up and publish

### 6.1 Train a larger model

**Build** your best recipe on a 7–8B model. Estimate memory and cost before renting anything. [QLoRA](https://arxiv.org/abs/2305.14314) can help if memory is tight.
**Done when** you have the same results table and a note on what broke or changed.

### 6.2 Publish

**Build** a README that opens with results, a short demo and one interesting failure, plus commands that reproduce them.
**Done when** you can give a five-minute walkthrough: the request, the wrong answer that looks right, how the grader catches it, what training changed, and what still fails.

---

## Optional extensions

- **Learn from failures.** Compare random new training data with data aimed at the model's weak spots, using the same budget. Read [Iterative SFT](https://labs.baseten.co/articles/iterative-sft).
- **Run generated code safely.** Let the model write Python in an isolated sandbox with no network, secrets or access to the grader. Read the [gVisor docs](https://gvisor.dev/docs/).
- **Multi-turn RL.** Give the model one chance to correct itself during training, and exclude tool output from the loss.
- **Realistic scheduling.** Add job arrivals, deadlines or multi-GPU jobs, one at a time. [Gavel](https://github.com/stanford-futuredata/gavel) is a good reference.

## Experiment checklist

Record these for every run:

- **Question:** what would you do differently depending on the result?
- **Reproduction:** commit, command, model version, config, data version and seed
- **Budget:** hardware, GPU-hours and cost
- **Results:** counts as well as percentages, with failed and invalid runs included
- **Limits:** what the result doesn't show, such as only one training seed

**Compute.** Assignment 1 needs no GPU. Start with a ceiling of 10 A100-hours for assignments 2–4. That's a guess, so time 20 episodes and 20 training steps before committing. Budget assignments 5 and 6 separately.
