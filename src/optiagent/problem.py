from dataclasses import dataclass
import numpy as np

@dataclass
class AssignmentProblem:
    # variables
    costs: np.ndarray
    gpu_to_rack: np.ndarray
    rack_capacities: np.ndarray
    eligibility: np.ndarray
    separation_pairs: list[tuple[int, int]]

    @property
    def num_gpus(self):
        return self.costs.shape[1]
    
    @property
    def num_jobs(self):
        return self.costs.shape[0]
    
    @property
    def num_racks(self):
        return self.rack_capacities.shape[0]
    

def validate(problem: AssignmentProblem) -> None:
    costs = problem.costs
    gpu_to_rack = problem.gpu_to_rack
    rack_capacities = problem.rack_capacities
    eligibility = problem.eligibility
    separation_pairs = problem.separation_pairs

    if costs.ndim != 2:
        raise ValueError(f"costs: expected 2 dimensions, got shape {costs.shape}")

    if not np.issubdtype(costs.dtype, np.integer):
        raise ValueError(f"costs: expected integers, got dtype {costs.dtype}")

    if gpu_to_rack.shape != (problem.num_gpus,):
        raise ValueError(f"gpu_to_rack: expected shape ({problem.num_gpus},), got {gpu_to_rack.shape}")

    if len(rack_capacities.shape) != 1:
        raise ValueError(f"rack_capacities: expected 1 dimension, got shape {rack_capacities.shape}")

    if not np.issubdtype(gpu_to_rack.dtype, np.integer):
        raise ValueError(f"gpu_to_rack: expected integers, got dtype {gpu_to_rack.dtype}")

    for i in range(gpu_to_rack.shape[0]):
        if gpu_to_rack[i] < 0 or gpu_to_rack[i] >= rack_capacities.shape[0]:
            raise ValueError(f"gpu_to_rack: expected rack IDs from 0 to {problem.num_racks - 1}, got {gpu_to_rack[i]} for GPU {i}")

    if not np.issubdtype(rack_capacities.dtype, np.integer):
        raise ValueError(f"rack_capacities: expected integers, got dtype {rack_capacities.dtype}")

    if np.sum(rack_capacities < 0) != 0:
        raise ValueError(f"rack_capacities: expected no negative values, got {rack_capacities}")

    if eligibility.shape != costs.shape:
        raise ValueError(f"eligibility: expected shape {costs.shape}, got {eligibility.shape}")

    if eligibility.dtype != 'bool':
        raise ValueError(f"eligibility: expected booleans, got dtype {eligibility.dtype}")

    for pair in separation_pairs:
        i, j = pair
        if i < 0 or i >= problem.num_jobs or j < 0 or j >= problem.num_jobs:
            raise ValueError(f"separation_pairs: expected job numbers from 0 to {problem.num_jobs - 1}, got ({i}, {j})")
        if i == j:
            raise ValueError(f"separation_pairs: expected two different jobs, got ({i}, {j})")
