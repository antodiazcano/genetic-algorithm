"""Script to define a replacement method."""

from typing import Protocol

import numpy as np


class ReplaceMethod(Protocol):
    """Interface for a replace method."""

    def replace(
        self,
        old_population: np.ndarray,
        children: np.ndarray,
        fitness_old_population: np.ndarray,
        fitness_children: np.ndarray,
    ) -> np.ndarray:
        """Replaces the old population.

        Args:
            old_population: Previous generation. Dimensions: [n, n_features].
            children: New generation. Dimensions: [n, n_features].
            fitness_old_population: Fitness of the previous generation. Dimensions: [n].
            fitness_children: Fitness of the new generation. Dimensions: [n].

        Returns:
            New generation. Dimensions: [n, n_features].
        """


class BaselineReplacement:
    """Baseline replacement method."""

    def replace(
        self,
        old_population: np.ndarray,
        children: np.ndarray,
        fitness_old_population: np.ndarray,
        fitness_children: np.ndarray,
    ) -> np.ndarray:
        """Replaces the old population.

        Args:
            old_population: Previous generation. Dimensions: [n, n_features].
            children: New generation. Dimensions: [n, n_features].
            fitness_old_population: Fitness of the previous generation. Dimensions: [n].
            fitness_children: Fitness of the new generation. Dimensions: [n].

        Returns:
            New generation. Dimensions: [n, n_features].
        """

        return children


class ElitistReplacement:
    """Elitist replacement method."""

    def __init__(self, elitism: float = 0.05) -> None:
        """Constructor of the class.

        Args:
            elitism: Percentage of individuals of the previous generation we keep.
        """

        self.elitism = elitism

    def replace(
        self,
        old_population: np.ndarray,
        children: np.ndarray,
        fitness_old_population: np.ndarray,
        fitness_children: np.ndarray,
    ) -> np.ndarray:
        """Replaces the old population.

        Args:
            old_population: Previous generation. Dimensions: [n, n_features].
            children: New generation. Dimensions: [n, n_features].
            fitness_old_population: Fitness of the previous generation. Dimensions: [n].
            fitness_children: Fitness of the new generation. Dimensions: [n].

        Returns:
            New generation. Dimensions: [n, n_features].
        """

        population_size = len(old_population)

        # Number of elite individuals to keep
        num_elites = max(1, int(population_size * self.elitism))

        # Best individuals from the previous generation
        elite_indices = np.argsort(fitness_old_population)[:num_elites]
        elite_individuals = old_population[elite_indices]

        # Number of children needed to complete the population
        num_children_needed = population_size - num_elites

        # Best children
        best_child_indices = np.argsort(fitness_children)[:num_children_needed]
        best_children = children[best_child_indices]

        # New population
        new_population = np.concatenate([elite_individuals, best_children], axis=0)

        return new_population
