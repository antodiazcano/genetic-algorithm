"""Main script."""

from functools import partial

import numpy as np

from src.cross import UniformCrossover
from src.genetic_algorithm import GeneticAlgorithm
from src.mutation import BitMutation
from src.replacement import ElitistReplacement
from src.selection import Tournament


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


def main() -> None:
    """Main function."""

    n = 50
    n_features = 100
    epochs = 100
    path = "images/training.png"
    max_weight_per_feature = 5
    max_weight = n_features * max_weight_per_feature // 7
    max_value = 10

    weights = np.random.randint(0, max_weight_per_feature, size=(n_features,))
    values = np.random.randint(0, max_value, size=(n_features,))
    fitness_function = partial(
        bag_fitness_function, weights=weights, max_weight=max_weight, values=values
    )

    selection_method = Tournament(tournament_size=5)
    cross_method = UniformCrossover()
    mutation_method = BitMutation(p=0.05)
    replace_method = ElitistReplacement(elitism=0.05)

    genetic_algorithm = GeneticAlgorithm(
        n,
        n_features,
        fitness_function=fitness_function,
        selection_method=selection_method,
        cross_method=cross_method,
        mutation_method=mutation_method,
        replace_method=replace_method,
    )
    best_solution = genetic_algorithm.fit(epochs=epochs, path=path)
    print(f"Best solution: {best_solution}")


if __name__ == "__main__":
    main()
