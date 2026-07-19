"""Script to implement a genetic algorithm."""

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.cross import CrossMethod
from src.mutation import MutationMethod
from src.replacement import ReplaceMethod
from src.selection import SelectionMethod


class GeneticAlgorithm:
    """Class to implement a genetic algorithm."""

    def __init__(
        self,
        n: int,
        n_features: int,
        *,
        fitness_function: Callable[[np.ndarray], float],
        selection_method: SelectionMethod,
        cross_method: CrossMethod,
        mutation_method: MutationMethod,
        replace_method: ReplaceMethod,
    ) -> None:
        """Constructor of the class.

        Args:
            n: Size of the population.
            n_features: Number of features of each solution.
            fitness_function: Fitness function to minimize.
            selection_method: Selection method.
            cross_method: Cross method.
            mutation_method: Mutation method.
            replace_method: Replace method.
        """

        self.fitness_function = fitness_function
        self.selection_method = selection_method
        self.cross_method = cross_method
        self.mutation_method = mutation_method
        self.replace_method = replace_method
        self.population = self._generate_random_population(n, n_features)
        self.fitness = self._evaluate_population(self.population)

    def _generate_random_population(self, n: int, n_features: int) -> np.ndarray:
        """Generates a random population.

        Args:
            n: Size of the population.
            n_features: Number of features of each solution.

        Returns:
            Random population. Dimensions: [n, n_features].
        """

        return np.random.randint(0, 2, size=(n, n_features))

    def _evaluate_population(self, eval_population: np.ndarray) -> np.ndarray:
        """Obtains the fitness of the entire population.

        Args:
            eval_population: Population to evaluate. Dimensions: [n, n_features].

        Returns:
            Fitness of each individual. Dimensions: [n].
        """

        return np.array(
            [self.fitness_function(solution) for solution in eval_population]
        )

    def _train_one_epoch(self) -> None:
        """Trains one epoch."""

        parents = self.selection_method.select(self.population, self.fitness)
        children = self.cross_method.cross(parents)
        mutated_children = self.mutation_method.mutate(children)
        self.population = self.replace_method.replace(
            self.population,
            mutated_children,
            self.fitness,
            self._evaluate_population(mutated_children),
        )
        self.fitness = self._evaluate_population(self.population)

    def fit(self, epochs: int, path: str = "") -> np.ndarray:
        """Training of the genetic algorithm.

        Args:
            epochs: Number of epochs we train.
            path: Path to save the evolution of the training.

        Returns:
            Best solution found.
        """

        best_fitness = []

        for _ in tqdm(range(epochs)):
            self._train_one_epoch()
            best_fitness.append(min(self.fitness))

        if path:
            self.plot_loss_evolution(path, best_fitness)

        return self.population[np.argmin(self.fitness)]

    @staticmethod
    def plot_loss_evolution(path: str, best_fitness: list[float]) -> None:
        """Plots and saves the training evolution.

        Args:
            path: Path where the figure is saved.
            best_fitness: Best fitness of each epoch.
        """

        _, axs = plt.subplots()
        axs.plot(best_fitness)
        axs.set_xlabel("Epoch")
        axs.set_ylabel("Best fitness")
        axs.grid()
        plt.savefig(path)
