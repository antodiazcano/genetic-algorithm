"""Script to define a mutation method."""

from abc import ABC, abstractmethod

import numpy as np


class MutationMethod(ABC):
    """Interface for a mutation method."""

    def __init__(self, p: float = 0.05) -> None:
        """Constructor of the class.

        Args:
            p: Probability of mutation.
        """

        self.p = p

    @abstractmethod
    def mutate(self, population: np.ndarray) -> np.ndarray:
        """Mutates a new population.

        Args:
            population: Population to mutate. Dimensions: [n, n_features].

        Returns:
            Mutated population. Dimensions: [n, n_features].
        """


class SwapMutation(MutationMethod):
    """Swap mutation method."""

    def mutate(self, population: np.ndarray) -> np.ndarray:
        """Mutates a new population.

        Args:
            population: Population to mutate. Dimensions: [n, n_features].

        Returns:
            Mutated population. Dimensions: [n, n_features].
        """

        n_features = population.shape[1]

        for i, _ in enumerate(population):
            dice = np.random.uniform()
            if dice <= self.p:
                idx_1 = np.random.randint(0, n_features)
                idx_2 = np.random.randint(0, n_features)
                while idx_1 == idx_2:
                    idx_1 = np.random.randint(0, n_features)
                    idx_2 = np.random.randint(0, n_features)
                population[i][idx_1], population[i][idx_2] = (
                    population[i][idx_2],
                    population[i][idx_1],
                )

        return population


class BitMutation(MutationMethod):
    """Bit mutation method. Note that it only works if the solution is binary, i.e., it
    consists only of 0s and 1s."""

    def mutate(self, population: np.ndarray) -> np.ndarray:
        """Mutates a new population.

        Args:
            population: Population to mutate. Dimensions: [n, n_features].

        Returns:
            Mutated population. Dimensions: [n, n_features].
        """

        n_features = population.shape[1]

        for i, _ in enumerate(population):
            for j in range(n_features):
                dice = np.random.uniform()
                if dice <= self.p:
                    population[i][j] = 1 - population[i][j]

        return population
