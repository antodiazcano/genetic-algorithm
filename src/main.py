"""Main script."""

from functools import partial

import numpy as np

from src.cross import UniformCrossover
from src.genetic_algorithm import GeneticAlgorithm
from src.mutation import BitMutation
from src.replacement import ElitistReplacement
from src.selection import Tournament
from src.fitness_function import bag_fitness_function


def main() -> None:
    """Main function."""

    # Parameters for the problem
    n = 50
    n_features = 100
    epochs = 100
    path = "images/training.png"
    max_weight_per_feature = 5
    max_weight = n_features * max_weight_per_feature // 7
    max_value = 10
    # These parameters are defined by the previous ones
    weights = np.random.randint(0, max_weight_per_feature, size=(n_features,))
    values = np.random.randint(0, max_value, size=(n_features,))
    fitness_function = partial(
        bag_fitness_function, weights=weights, max_weight=max_weight, values=values
    )

    # Parameters for the genetic algorithm
    selection_method = Tournament(tournament_size=5)
    cross_method = UniformCrossover()
    mutation_method = BitMutation(p=0.05)
    replace_method = ElitistReplacement(elitism=0.05)

    # Train!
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
