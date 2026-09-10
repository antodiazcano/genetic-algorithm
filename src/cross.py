"""Script to define a cross method."""

from typing import Protocol

import numpy as np


# We could use `@staticmethod` in the `Protocol`, as no implementation uses `self`
# attributes. It's there just for flexibility.


class CrossMethod(Protocol):
    """Interface for a cross method."""

    def cross(self, parents: np.ndarray) -> np.ndarray:
        """Generates a new generation based on the parents.

        Args:
            parents: Parents of the new generation. Dimensions: [n, n_features].

        Returns:
            New generated population. Dimensions: [n, n_features].
        """


class UniformCrossover:
    """Uniform crossover."""

    def cross(self, parents: np.ndarray) -> np.ndarray:
        """Generates a new generation based on the parents.

        Args:
            parents: Parents of the new generation. Dimensions: [n, n_features].

        Returns:
            New generated population. Dimensions: [n, n_features].
        """

        n_individuals, n_features = parents.shape
        children = np.zeros_like(parents)

        for i in range(n_individuals):
            parent_1 = parents[i]
            if i == n_individuals - 1:
                parent_2 = parents[np.random.randint(0, n_individuals)]
            else:
                parent_2 = parents[i + 1]

            child = []
            for j in range(n_features):
                dice = np.random.uniform(0, 1)
                if dice <= 0.5:
                    child.append(parent_1[j])
                else:
                    child.append(parent_2[j])

            children[i, :] = child

        return children


class SinglePointCrossover:
    """Single point crossover."""

    def cross(self, parents: np.ndarray) -> np.ndarray:
        """Generates a new generation based on the parents.

        Args:
            parents: Parents of the new generation. Dimensions: [n, n_features].

        Returns:
            New generated population. Dimensions: [n, n_features].
        """

        n_individuals, n_features = parents.shape
        children = np.zeros_like(parents)

        for i in range(n_individuals):
            parent_1 = parents[i]
            if i == n_individuals - 1:
                parent_2 = parents[np.random.randint(0, n_individuals)]
            else:
                parent_2 = parents[i + 1]

            cut = np.random.randint(0, n_features)
            child = np.concatenate([parent_1[:cut], parent_2[cut:]])
            children[i, :] = child

        return children
