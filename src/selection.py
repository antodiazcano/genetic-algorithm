"""Script to define a selection method."""

from typing import Protocol

import numpy as np


class SelectionMethod(Protocol):
    """Interface for a selection method."""

    def select(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """Selects the parents for the new generation.

        Args:
            population: Population of the previous generation. Dimensions: [n,
                n_features].
            fitness: Fitness of each individual. Dimensions: [n].

        Returns:
            Parents of the new population. Dimensions: [n, n_features].
        """


class Roulette:
    """Roulette selection method."""

    def select(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """Selects the parents for the new generation.

        Args:
            population: Population of the previous generation. Dimensions: [n,
                n_features].
            fitness: Fitness of each individual. Dimensions: [n].

        Returns:
            Parents of the new population. Dimensions: [n, n_features].
        """

        total_fitness = sum(fitness)
        probs = [f / total_fitness for f in fitness]
        indices = np.random.choice(
            len(population), size=len(population), replace=True, p=probs
        )

        return population[indices]


class Tournament:
    """Tournament selection method."""

    def __init__(self, tournament_size: int = 5) -> None:
        """Constructor of the class.

        Args:
            tournament_size: Size of the tournament.
        """

        self.tournament_size = tournament_size

    def select(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """Selects the parents for the new generation.

        Args:
            population: Population of the previous generation. Dimensions: [n,
                n_features].
            fitness: Fitness of each individual. Dimensions: [n].

        Returns:
            Parents of the new population. Dimensions: [n, n_features].
        """

        n_individuals = population.shape[0]
        new_parents = np.zeros_like(population)

        for i in range(n_individuals):
            indices = np.random.choice(
                n_individuals, size=self.tournament_size, replace=False
            )
            winner_idx = indices[np.argmax(fitness[indices])]
            new_parents[i, :] = population[winner_idx]

        return new_parents
