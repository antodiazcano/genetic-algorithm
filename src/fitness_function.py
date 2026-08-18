"""Script to define the fitness function."""

import numpy as np


def bag_fitness_function(
    solution: np.ndarray, weights: np.ndarray, max_weight: float, values: np.ndarray
) -> float:
    """Fitness function for the bag problem.

    Args:
        solution: Binary vector representing the solution.
        weights: Weight of each object.
        max_weight: Max allowed weight in the bag.
        values: Value of each object.

    Returns:
        Fitness value of the individual.
    """

    if np.sum(solution * weights) > max_weight:
        return 0.0

    return -np.sum(solution * values)
