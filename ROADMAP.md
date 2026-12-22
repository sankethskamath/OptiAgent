# OptiAgent engineering roadmap

[Project overview](README.md) · [First release](#first-release) · [Experiment checklist](#experiment-checklist)

This is a build plan. Check off a task when someone else can inspect the evidence. Each stage ends with a question worth being able to answer in an engineering interview. Keep the answer grounded in a test, trace or measurement from this repository.

## Working method

1. Write down a concrete failure you want to catch.
2. Build the smallest implementation that exposes it. Work through the central calculation by hand.
3. Compare it with a trusted implementation or an independent check.
4. Save one successful example and one informative failure.
5. Write a short decision note explaining what changed, what it cost and what remains uncertain.

Work in one repository. Add a module when it has a caller and a test. Keep large checkpoints and raw traces outside Git. Commit small examples, configurations, dataset manifests and summaries that make a run reproducible.

## 1. Foundations

Completed separately through CS336 Assignment 1. Reuse the understanding of attention, tokenization, optimization and gradient accumulation. When training starts, trace one example through the chat template, label mask, logits, loss and parameter update. That exercise connects the earlier transformer implementation to this project.

## 2. Build the evaluation environment

**Goal:** turn a natural-language business rule into something a program can verify. Finish this stage on CPU.

### 2.1 Represent one problem

Start in `src/optiagent/problem.py` with an `AssignmentProblem` dataclass. Represent the inputs independently of any solver. Keep the eventual assignment in a separate result object.

| Input | Suggested representation | Meaning |
|---|---|---|
| `costs` | Integer array, jobs × GPUs | Cost of placing each job on each GPU |
| `gpu_to_rack` | Integer vector, one entry per GPU | Zero-based rack ID |
| `rack_capacities` | Integer vector, one entry per rack | Number of simultaneous jobs allowed |
| `eligibility` | Boolean array matching costs | Which placements are permitted |
| `separation_pairs` | List of job index pairs | Jobs that must occupy different racks |

Use this first fixture throughout development.

| Job | G0 | G1 | G2 | G3 | G4 | G5 |
|---|---:|---:|---:|---:|---:|---:|
| A | 4 | 8 | 3 | 7 | 6 | 9 |
| B | 5 | 2 | 7 | 8 | 4 | 6 |
| C | 8 | 6 | 5 | 3 | 7 | 2 |
| D | 7 | 4 | 8 | 6 | 2 | 5 |

G0–G2 are in East, with capacity two. G3–G5 are in West, with capacity three. A cannot use G2. C and D need different racks. Each job gets exactly one GPU and each GPU hosts at most one job.

- [ ] Derive job, GPU and rack counts from the arrays. Verify that the fixture returns 4, 6 and 2.
- [ ] Express the fixture in a test. Change its size to catch hardcoded dimensions.
- [ ] Calculate the cost and check the legality of A→G0, B→G4, C→G5, D→G1 by hand. Use the next two mini-projects to determine whether it is optimal.

### 2.2 Validate the input contract

- [ ] Check dimensions before indexing shapes. Require the entire GPU mapping shape to equal `(num_gpus,)`. A matrix with six rows is still invalid.
- [ ] Check dtypes, bounds, nonnegative capacities, pair length and distinct job IDs. Include expected and received values in errors.
- [ ] Reject an unknown rack ID. Accept five jobs competing for three GPUs as a well-formed instance. The solver should report it as infeasible.
- [ ] Parameterize the tests with [pytest](https://docs.pytest.org/en/stable/how-to/parametrize.html). Include an empty pair list, a zero-capacity rack and a job with no eligible GPU.

### 2.3 Write an exhaustive reference in plain Python

- [ ] Use [permutations](https://docs.python.org/3/library/itertools.html#itertools.permutations) to assign distinct GPUs to jobs. A tuple's position identifies the job and its value identifies the GPU.
- [ ] Check eligibility, rack counts and separation by hand in code. Return the first violated rule for debugging.
- [ ] Keep all minimum-cost assignments on tiny cases. Handle an empty feasible set explicitly. Test ties and the [two-job counterexample](README.md#a-failure-worth-catching).

### 2.4 Implement a second solver with OR-Tools

Let x[i,j] be 1 when job i uses GPU j. Minimize the sum of cost times x. Each row sums to one, each column sums to at most one, and x cannot exceed eligibility. Sum assignments over each rack to enforce its cap. For each separated pair and each rack, the two jobs together can occupy at most one GPU in that rack.

- [ ] Implement these constraints independently in CP-SAT. Do not call the exhaustive checker to build them.
- [ ] Distinguish proven optimal, feasible but unproven, infeasible, unknown and invalid model. A timeout alone proves neither infeasibility nor optimality.
- [ ] Compare the optimum and feasibility against enumeration on 100 seeded small instances. Save any discrepancy as a regression test.

Read [Assignment with Teams](https://developers.google.com/optimization/assignment/assignment_teams) followed by [CP-SAT solver statuses](https://developers.google.com/optimization/cp/cp_solver).

### 2.5 Generate problems and prompts

- [ ] Sample a structured instance first. For solvable examples, start with a witness assignment and generate constraints that allow it. Keep independently constructed impossible cases for testing.
- [ ] Render the cost table, rack map and rules into a request. Keep the witness, structured rule labels and optimum private. Randomize ordering so the answer cannot be inferred from a fixed slot.
- [ ] Check whether each restriction removes any assignments. Track redundant constraints separately. Manually review 20 prompts against their structured source.

### 2.6 Verify outputs

- [ ] Recompute the final cost from the submitted assignment. Reject reused GPUs, missing jobs and unauthorized placements regardless of the cost reported by the model.
- [ ] Compare the candidate and reference feasible sets over the same distinct assignments. Save one assignment accepted only by the candidate or only by the reference. This gives a concrete explanation of a missing or invented restriction.
- [ ] Deliberately remove a rule, tighten a cap and swap two IDs. Verify the grader detects every change that alters the feasible set. Equivalent formulations deserve credit.
- [ ] Keep the base assignment rules and objective fixed in the tool. Feasible-set equality alone cannot verify a freely generated objective or prove correctness on other instances.

### 2.7 Freeze the benchmark

| Split | Intended use |
|---|---|
| Training | Single rule families and pairs, with a separate pool for mining failures |
| Development | Prompt selection, debugging and checkpoint selection |
| Test A, 50 cases | Familiar rule combinations on new instances |
| Test B, 50 cases | Familiar combinations expressed with withheld wording |
| Test C, 50 cases | All three rule families together, using familiar wording |

- [ ] Assign the underlying instances to splits before paraphrasing. Deduplicate by structured content. Keep seeds, template versions and split hashes.
- [ ] Match problem sizes across slices. Record feasible-set sizes and constraint activity so changes in difficulty are visible. Treat 50 cases per slice as a pilot.
- [ ] Keep the final test sealed until comparisons are fixed. If a result inspires a new hypothesis, generate a fresh evaluation for that follow-up.

**Evidence:** tests, a reproducible manifest and a case where cost alone would have misled the evaluator. **Interview question:** How do you know both solvers did not inherit the same mistake?

Read [Hamel Husain on evaluations](https://hamel.dev/blog/posts/evals/) for the testing workflow and [NL4Opt](https://arxiv.org/abs/2303.08233) for a related formulation task.

## 3. Build the tool-using agent

**Goal:** understand what happens between model generation and a change in environment state.

- [ ] **3.1 Inference.** Start with [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) as a candidate small checkpoint. Render one chat template, inspect token IDs, disable extended thinking for the first timing run and decode only the generated suffix.
- [ ] **3.2 Tools.** Define a restricted rule schema. Implement `solve(rules)` returning a plan ID, status, cost and assignment. Implement `submit(plan_id)` for the current episode. Validate arguments and bind each ID to its exact rules. Never execute text as Python here.
- [ ] **3.3 Agent loop.** Allow two solver attempts and one submission. Log prompts, responses, tool observations, timings and token counts. Reset all state after each episode. Test stale IDs, malformed calls, timeouts and missing submissions.
- [ ] **3.4 Baselines.** On 30 development cases compare direct rule prediction with one automatic solve, few-shot prompting and a tool loop with one opportunity to revise. Keep the task information and total generation cap fixed. Record extra prompt tokens separately.
- [ ] **3.5 Error analysis.** Inspect each miss. Separate invalid format, missed rule, invented rule, faulty revision and infrastructure error. Count both successful repairs and correct answers broken by a revision.

**Evidence:** a replayable trace and a table showing whether another tool call was worth the cost. **Interview question:** If most failures come from schema parsing, what should change before training?

Read [Transformers tool use](https://huggingface.co/docs/transformers/chat_extras) and skim the evaluation design in [τ-bench](https://arxiv.org/abs/2406.12045).

## 4. Specialize a model with supervised fine-tuning

**Goal:** get from a versioned dataset to a reloadable model and explain exactly which parameters and tokens affected training.

- [ ] **4.1 Demonstrations.** Generate 500 training examples using the structured source and actual solver responses. Include direct successes and recoverable errors. Replay every example and discard invalid traces. A correction can use only information available to the agent.
- [ ] **4.2 Loss masking.** Print the decoded tokens contributing to the loss for one example. Supervise assistant calls and submissions. Exclude padding, instructions, user messages and solver observations. Check truncation does not remove the final submission.
- [ ] **4.3 LoRA by hand.** Add a low-rank update to one frozen linear layer. Verify the initial output matches the original, only adapter parameters train and a merged update reproduces the unmerged output within tolerance.
- [ ] **4.4 First run.** Overfit 16 examples as a wiring test. Restart from the original checkpoint. Try one epoch with rank 16 using PEFT and TRL. Log effective batch size, learning rate, loss, gradient norms, training tokens, peak memory and elapsed time.
- [ ] **4.5 Reload and evaluate.** Load the saved adapter in a fresh process. Compare against the strongest prompting baseline using the same tool and decoding limits. Check whether better formatting accounts for most of the improvement.

Read [PEFT concepts](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora), [LoRA §4](https://arxiv.org/abs/2106.09685) and [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer). Consult [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) before tuning. Use [QLoRA](https://arxiv.org/abs/2305.14314) if memory becomes a constraint.

### First release

A reviewer should be able to reproduce the small CPU fixture, replay one failure and inspect a benchmark comparison without training a model. Publish the setup commands once tested, a pinned environment, a small trace, the evaluation configuration and an adapter training recipe. State which results require a GPU. Use development scores if the stage 5 comparison is still open.

**Interview question:** Training loss fell and tool syntax improved, but fewer plans satisfy every rule. Which examples and metrics would you inspect first?

## 5. Turn failures into a data experiment

**Goal:** decide how to spend the next fixed training budget.

- [ ] **5.1 Collect failures.** Run the stage 4 checkpoint on a separate training pool. Measure the failure rate within each category, accounting for how often the category appears. Inspect representative misses before automating selection.
- [ ] **5.2 Construct two datasets.** Arm A draws random fresh demonstrations. Arm B draws fresh demonstrations emphasizing weak categories. Hold the teacher, verification rules, starting checkpoint and optimizer settings fixed. Match total training tokens and updates as closely as possible and report deviations.
- [ ] **5.3 Compare checkpoints.** Freeze the choices. Score both arms and the original checkpoint on the same unseen instances. Count paired wins, losses and ties by slice. Bootstrap over independent problems for an interval on the difference. This measures case variability, not uncertainty across training seeds.
- [ ] **5.4 Make a decision.** Include one regression, one successful repair if available and the marginal cost of each method. Recommend which checkpoint to keep. If the gain is uncertain, say so. A third arm using verified repairs is optional.

**Evidence:** a one-page experiment report with a decision that follows from the data. **Interview question:** Did the model learn a rule, memorize a template or simply produce valid JSON more often?

Read [Iterative SFT](https://labs.baseten.co/articles/iterative-sft) for repair-based training and [STaR](https://arxiv.org/abs/2203.14465) for bootstrapping.

## 6A. Execute generated optimization code

**Goal:** build and evaluate an execution environment for untrusted output. This is a separate extension from RL.

- [ ] **6A.1 Interface.** Require a function that accepts a public problem instance and returns a plan. The private checker stays outside the worker. Keep structured tool calls as the control.
- [ ] **6A.2 Isolation.** Use a disposable sandbox with an appropriate isolation boundary, no secrets, no network, no host mounts and no access to the container engine. Limit CPU, memory, process count, output and elapsed time. Keep arbitrary execution disabled until isolation is available and tested.
- [ ] **6A.3 Lifecycle.** Test normal completion, an exception, excessive output, timeout, cleanup and state reset using controlled fixtures. Distinguish runtime failures from mathematical mistakes.
- [ ] **6A.4 Recovery.** Compare one attempt with one repair using runtime feedback. Evaluate the same submitted program on fresh prices. Report behavioral success on those cases. A handful of program executions cannot establish full formulation equivalence.

**Evidence:** isolation assumptions, lifecycle tests and a trace of an agent recovering from a solver error. **Interview question:** Which state could leak across episodes, and how would you detect it?

Read [gVisor](https://gvisor.dev/docs/), [resource controls](https://docs.docker.com/engine/containers/resource_constraints/) and [network isolation](https://docs.docker.com/engine/network/drivers/none/). Resource limits alone do not establish a secure execution boundary.

## 6B. Train with verifiable rewards

**Goal:** connect the mathematics of policy optimization to observable agent behavior. Start with structured outputs so reward errors can be isolated from execution failures.

- [ ] **6B.1 Objective.** Implement a policy-gradient loss and group-relative advantages on toy tensors. Test that increasing a rewarded completion's log probability lowers the loss. Handle equal-reward groups without NaNs. Compare with [CS336 Assignment 5](https://github.com/stanford-cs336/assignment5-alignment).
- [ ] **6B.2 Rollout pilot.** Sample four completions on each of 32 training problems. Count groups containing both successes and failures. If rewards are almost always identical within groups, investigate difficulty, parsing and reward code before paying for training.
- [ ] **6B.3 Reward comparison.** First reward a feasible optimal assignment. Then require feasible-set agreement as well. Use the README counterexample to test both rewards. Invalid or missing submissions receive no success credit.
- [ ] **6B.4 Small GRPO run.** Begin with one prediction and an automatic solve. Compare against further SFT from the same checkpoint. Track reward, independent accuracy, output length, invalid calls, rollout time, training time and total cost. Report any unmatched budgets.
- [ ] **6B.5 Multi-turn extension.** Introduce one correction opportunity only after the single-turn run works. Check that tool responses are excluded from policy loss. Inspect whether higher reward reflects better reasoning, extra calls or a grading loophole.

**Evidence:** loss tests, a rollout audit and a comparison against a simpler alternative. **Interview question:** Why might average reward rise while performance on new rule combinations falls?

Read [RLHF Book](https://rlhfbook.com/) on policy gradients, [DeepSeekMath](https://arxiv.org/abs/2402.03300) on GRPO, [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) for implementation and [Learning to Model Optimization Problems from Solver Outcomes](https://arxiv.org/abs/2604.00442) for a domain example.

## 7. Serve, measure and upgrade the model

**Goal:** turn the best justified checkpoint into something another engineer can operate.

- [ ] **7.1 Measure.** Separate model loading, prompt processing, token generation, solver time and end-to-end latency. Record workload size, concurrency, hardware, warmup, peak memory and median and p95 latency.
- [ ] **7.2 Optimize.** Test one change at a time, such as batching or quantization. Compare throughput and verified quality on the same requests. Divide total run cost, including failed attempts, by successful submissions. Report zero successes explicitly.
- [ ] **7.3 Package.** Pin model, adapter, tokenizer, chat template, dependencies and solver. Provide a local CLI first. Add a serving endpoint if concurrency matters. Run a fresh startup with external networking disabled and replay a small fixture suite.
- [ ] **7.4 Roll back.** Load the previous known-good model when a candidate fails a regression check. Demonstrate that both model and prompt versions are restored.
- [ ] **7.5 Upgrade.** Swap the base checkpoint, rerun the benchmark and regenerate the tokenized data for its template. Reuse the task generator and verified demonstrations. Check adapter compatibility before reuse. Record what broke and what transferred.

**Evidence:** a short demo, measurements before and after one optimization, and a tested rollback procedure. **Interview question:** Would a faster checkpoint with more invalid plans actually be cheaper per completed task?

Read [Scaling Book, rooflines](https://jax-ml.github.io/scaling-book/roofline/), [inference](https://jax-ml.github.io/scaling-book/inference/), [Transformers offline mode](https://huggingface.co/docs/transformers/installation#offline-mode) and [vLLM serving](https://docs.vllm.ai/en/stable/serving/online_serving/).

## Experiment checklist

For each report, record the following before interpreting results.

- **Decision.** What would change if the experiment succeeded? Which simpler baseline needs to be beaten?
- **Reproduction.** Git commit, exact command, package lock, model revision, adapter, prompt, tool schema, generator version, split hashes and random seeds.
- **Budget.** Hardware, precision, batch size, maximum tokens, calls per episode, wall time, accelerator hours and any paid external calls.
- **Results.** Counts as well as rates. Use all scheduled cases as the denominator for headline success rates. Break out invalid calls, missing submissions, timeouts and infrastructure failures. Identify reruns explicitly.
- **Limitations.** Distinguish synthetic tasks from production workloads, changes in wording from new combinations, and one training seed from a replicated result.

| Run | Cases | Optimal plans | Equivalent rules | Invalid episodes | p95 latency | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| Base | — | — | — | — | — | — |
| Few-shot | — | — | — | — | — | — |
| LoRA | — | — | — | — | — | — |
| Additional random SFT | — | — | — | — | — | — |
| Additional targeted SFT | — | — | — | — | — | — |

Repeat the table per test slice. Dashes indicate unmeasured values. Report rule equivalence only for interfaces where the complete proposed constraints are available.

### Compute plan

Target a ceiling of **10 single-A100 hours for stages 2–5** as a planning exercise. This is unmeasured. Allocate 1 hour to profiling, 2 to baselines, 2 to initial training, 3 across both data arms and 2 to final evaluation. Time 20 episodes and 20 steady-state optimizer steps before committing to a run. If the projection exceeds the cap, scale down both arms equally or stop after the first release. Budget RL separately after measuring rollout speed.

### Optional systems extensions

Move beyond one-slot placement only after the core measurements work. Add heterogeneous runtimes, multi-GPU jobs, topology penalties and deadlines one at a time. Compare against simple scheduling heuristics and track completion time, utilization and missed deadlines. [Gavel](https://github.com/stanford-futuredata/gavel) and [Alibaba cluster traces](https://github.com/alibaba/clusterdata) are starting points for realistic workload design. Trace replay is a separate experiment from evaluating natural-language interpretation.

## Final portfolio walkthrough

Aim for a five-minute demonstration. Start with the request and the deceptive low-cost answer. Replay the exact tool calls. Show the witness assignment that reveals a missing rule. Compare a prompt change with a trained adapter. Finish with a deployment decision supported by quality, latency and cost. Include a case where the system still fails and explain the next test you would run.
