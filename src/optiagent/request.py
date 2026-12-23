import numpy as np

JOBS = "ABCD"
RACKS = ["East", "West"]

ELIGIBILITY = [
    "Job {a} cannot run on {b}.",
    "Make sure job {a} isn't on {b}.",
    "{b} won't work for job {a}.",
    "Whatever you do, don't give {b} to job {a}.",
]
SEPARATION = [
    "Keep {a} and {b} on different racks.",
    "Jobs {a} and {b} can't share a rack.",
    "Whichever rack {a} ends up on, {b} has to go on the other one.",
    "If one rack goes down, we can't lose both {a} and {b}, so split them across racks.",
]
CAPACITY = [
    "Rack {a} can hold at most {b}.",
    "Do not put more than {b} on rack {a}.",
    "{a} is short on power, so {b} is the limit there.",
    "We only have room for {b} in {a}.",
]

OPENINGS = [
    "Place jobs A, B, C and D as cheaply as possible.",
    "I need the lowest-cost placement for jobs A, B, C and D.",
    "Can you find the cheapest way to run jobs A, B, C and D?",
]
# True to life but irrelevant: none of these changes the answer.
EXTRAS = [
    "The demo is on Friday.",
    "Finance asked about this again yesterday.",
    "Job {a} is the one the research team keeps asking about.",
    "We upgraded the drivers last week.",
]


def describe_rules(problem, rng) -> list[str]:
    sentences = []
    for i in range(problem.num_jobs):
        for j in range(problem.num_gpus):
            if not problem.eligibility[i, j]:
                template = rng.choice(ELIGIBILITY)
                sentences.append(template.format(a=JOBS[i], b=f"G{j}"))

    for i, j in problem.separation_pairs:
        template = rng.choice(SEPARATION)
        sentences.append(template.format(a=JOBS[i], b=JOBS[j]))

    for i in range(problem.num_racks):
        limit = problem.rack_capacities[i]
        gpus_in_rack = np.sum(problem.gpu_to_rack == i)
        # A limit that covers every GPU in the rack isn't really a rule.
        if limit < gpus_in_rack:
            template = rng.choice(CAPACITY)
            sentences.append(template.format(a=RACKS[i], b="1 job" if limit == 1 else f"{limit} jobs"))

    rng.shuffle(sentences)
    return sentences


def describe_cluster(problem) -> str:
    """The racks and costs, which the model is always given."""
    lines = []
    for r in range(problem.num_racks):
        gpus = [f"G{g}" for g in range(problem.num_gpus) if problem.gpu_to_rack[g] == r]
        lines.append(f"Rack {RACKS[r]}: {', '.join(gpus)}")
    lines.append("")
    lines.append("Cost | " + " | ".join(f"G{g}" for g in range(problem.num_gpus)))
    for j in range(problem.num_jobs):
        lines.append(f"{JOBS[j]} | " + " | ".join(str(cost) for cost in problem.costs[j]))
    return "\n".join(lines)


def render(problem, seed) -> str:
    """Write the full message the model sees. The seed picks the wording."""
    rng = np.random.default_rng(seed)
    sentences = describe_rules(problem, rng)
    if rng.random() < 0.5:
        extra = rng.choice(EXTRAS).format(a=rng.choice(list(JOBS)))
        sentences.insert(rng.integers(len(sentences) + 1), extra)
    message = [str(rng.choice(OPENINGS)), "Each job needs its own GPU.", *sentences]
    return " ".join(message) + "\n\n" + describe_cluster(problem)
