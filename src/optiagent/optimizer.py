from ortools.sat.python import cp_model


def solve_cpsat(problem):

    num_jobs = problem.num_jobs
    num_gpus = problem.num_gpus

    model = cp_model.CpModel()

    x = {(j, g): model.new_bool_var(f"x_{j}_{g}") for j in range(num_jobs) for g in range(num_gpus)}

    for j in range(num_jobs):
        model.add(sum(x[j, g] for g in range(num_gpus)) == 1)


    for g in range(num_gpus):
        model.add(sum(x[j, g] for j in range(num_jobs)) <= 1)
    
    for j in range(num_jobs):
        for g in range(num_gpus):
            if not problem.eligibility[j, g]:
                model.add(x[j, g] == 0)

    rack_gpus = [[] for _ in range(problem.num_racks)]
    for i in range(problem.num_gpus):
        rack_gpus[problem.gpu_to_rack[i]].append(i)
    
    for i in range(problem.num_racks):
        model.add(sum(sum(x[j, g] for j in range(num_jobs)) for g in rack_gpus[i]) <= problem.rack_capacities[i])
    
    # Two separated jobs can't both be in the same rack.
    for a, b in problem.separation_pairs:
        for r in range(problem.num_racks):
            model.add(sum(x[a, g] + x[b, g] for g in rack_gpus[r]) <= 1)

    model.minimize(sum(problem.costs[j, g] * x[j, g] for j in range(num_jobs) for g in range(num_gpus)))


    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1     # same answer every time, even when plans tie
    status = solver.solve(model)
    if status != cp_model.OPTIMAL:
        return solver.status_name(status), None, None

    # Each job has exactly one variable equal to 1, so this adds one GPU per job.
    plan = []
    for j in range(num_jobs):
        for g in range(num_gpus):
            if solver.value(x[j, g]) == 1:
                plan.append(g)

    # objective_value is a decimal, such as 9.999999999999998, so round it.
    return "OPTIMAL", round(solver.objective_value), tuple(plan)
