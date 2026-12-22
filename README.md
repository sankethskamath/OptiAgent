# OptiAgent

**Can a small language model turn a researcher's GPU allocation request into a correct optimization model, use a solver, and recognize when its first attempt is wrong?**

OptiAgent is a hands-on project in applied LLM engineering. It follows one task from a plain Python correctness checker through tool use, model training, evaluation and offline deployment. The first task is assigning jobs to GPUs in a simulated cluster for one time slot.

**Status · Design and roadmap.** This repository currently contains the project specification. The implementation, experiments and measurements below are planned. No model results are claimed.

[Detailed build plan and study resources](ROADMAP.md) · [First coding session](ROADMAP.md#21-represent-one-problem) · [Experiment checklist](ROADMAP.md#experiment-checklist)

## The engineering goal

I want to be able to take ownership of a model improvement project from the first ambiguous requirement to a reproducible deployment. That includes deciding when a better prompt, a stricter tool interface or an ordinary software fix would do more good than another training run.

GPU allocation puts two skills to work at once. Operations research supplies a precise definition of correctness. ML engineering supplies the tools to measure, improve and serve a model that has to interpret human instructions. Reproducing a known technique, finding where it breaks and explaining a decision with measurements all count as successful outcomes.

## A failure worth catching

> Run jobs A and B on separate GPUs at minimum total cost. G0 and G1 share rack East, which can accept at most one job. G2 and G3 are in West.

| Cost per assignment | G0 | G1 | G2 | G3 |
|---|---:|---:|---:|---:|
| A | 1 | 9 | 8 | 9 |
| B | 9 | 2 | 1 | 7 |

The cheapest plan assigns A to G0 and B to G2, for a total of **2**. An agent that forgets the East limit also gets **2**. A grader that checks only this plan would miss the mistake.

Now change just one price. Raise B's cost on G2 from 1 to 6. The correct minimum becomes **7**. The faulty model reports **3** by placing both jobs in East.

This gives the project two separate measures of success.

- **Solution accuracy** asks whether the returned plan obeys the original request and achieves the true minimum cost. Any tied optimum counts.
- **Formulation accuracy** asks whether the proposed rules allow exactly the same assignments as the intended rules, given the same jobs, hardware, base assignment rules and objective.

There are only 12 ways to assign these two jobs to distinct GPUs. Ten respect the rack limit. Checking all 12 exposes the missing rule even before a price changes. The initial four-job, six-GPU benchmark has just 360 possibilities per instance, making exhaustive CPU verification practical.

## How the agent will work

```mermaid
flowchart TD
    A[Structured problem] --> B[Request and cost table]
    A --> C[Private reference checker]
    B --> D[Language model]
    D --> E[Proposed constraints]
    E --> F[OR-Tools solver]
    F -->|Status and candidate plan| D
    D -->|Final submission| C
    C --> G[Scores and failure report]
    G -->|Training cases only| H[Verified demonstrations and rewards]
    H --> I[Updated checkpoint]
```

The agent interprets the request. The solver optimizes the rules it receives. An independent checker evaluates the submission against the original problem. The agent never gets the answer key during an episode.

The first version uses typed tool calls. A later experiment gives the model a sandbox for generated Python. Both interfaces solve the same tasks, so the extra flexibility can be judged against its cost and failure modes.

## Build sequence

| Stage | Mini-project | Evidence of competence |
|---|---|---|
| 1 | Transformer fundamentals, completed separately through CS336 | Trace a token from input to loss and explain the training loop |
| 2 | GPU assignment environment | Tested generator, independent checker and a benchmark that catches lucky answers |
| 3 | Tool-using agent | Replayable episodes and a comparison of prompting strategies |
| 4 | Supervised fine-tuning with LoRA | Reloadable adapter, verified loss masks and a fair comparison with prompting |
| 5 | Learning from failures | Controlled comparison of random and targeted training data |
| 6A | Sandboxed execution | Isolated workers, recovery tests and a comparison with structured tools |
| 6B | Reinforcement learning with verifiable rewards | Tested policy loss, rollout diagnostics and reward analysis |
| 7 | Private inference and deployment | Offline demo, performance measurements, rollback and a model upgrade exercise |

**First release target:** finish stages 2–4. A reviewer should be able to reproduce one failure, inspect the model's tool calls, see how the grader reached its verdict and compare the original and fine-tuned checkpoints. Stage 5 adds a controlled data experiment. The two stage 6 extensions can be pursued independently. Deployment can start as soon as a checkpoint is ready.

## What this portfolio should demonstrate

| Role | What a reviewer should be able to inspect |
|---|---|
| Applied post-training engineer | How training examples were selected, how masking was checked and whether the adapter generalized |
| Evaluation or RL environments engineer | How the grader was tested, where information can leak and how flawed rewards can mislead training |
| ML systems engineer | Which component limits throughput, what memory the model uses and how changes affect quality |
| Forward-deployed ML engineer | How a policy became a testable requirement, how failures are diagnosed and how an update can be reversed |

## Scope

The first release assumes integer costs, a fixed set of jobs and one GPU per job. Static assignment is a starting point for scheduling. Multi-GPU placement, job arrivals, deadlines and measured runtime estimates belong to later extensions. Simulating six GPUs requires no physical GPU cluster.

The project also separates cluster allocation from inference serving. OptiAgent decides where jobs could run. A serving engine such as vLLM can later host the agent and schedule its inference requests.

## Where to start

Open the [stage-by-stage roadmap](ROADMAP.md). The first exercise is to encode a four-job problem, distinguish malformed inputs from infeasible requests and test the representation. A GPU is unnecessary until the model baseline.
