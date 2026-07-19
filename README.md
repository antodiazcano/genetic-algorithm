# Genetic Algorithm

A modular genetic algorithm implementation in Python.

## The Problem

Given a set of items, each with a **weight** and a **value**, determine which items to include in a collection so that the total weight does not exceed a given capacity and the total value is maximized.

Each item is either taken (`1`) or not taken (`0`) — hence the binary representation.

## Project Structure

```
src/
├── genetic_algorithm.py   # Core GA engine (population, evaluation, training loop)
├── selection.py           # Parent selection methods (Roulette, Tournament)
├── cross.py               # Crossover methods (Uniform, Single Point)
├── mutation.py            # Mutation methods (Bit, Swap)
├── replacement.py         # Replacement strategies (Baseline, Elitist)
└── main.py                # Entry point with knapsack setup
```

## Setup

```bash
# Create and activate virtual environment
uv venv .venv
source .venv/bin/activate

# Install dependencies
uv sync

# Run the algorithm
python -m src.main
```

The training plot is saved to `images/training.png`.

## Architecture

The `GeneticAlgorithm` class is problem-agnostic. The fitness function is passed as a callable, making it easy to reuse the engine for other optimization problems.

```python
from functools import partial

fitness_fn = partial(bag_fitness_function, weights=weights, max_weight=max_weight, values=values)

ga = GeneticAlgorithm(
    n=50,
    n_features=10,
    fitness_function=fitness_fn,
    selection_method=Tournament(tournament_size=5),
    cross_method=UniformCrossover(),
    mutation_method=BitMutation(p=0.05),
    replace_method=ElitistReplacement(elitism=0.05),
)

best = ga.fit(epochs=100, path="images/training.png")
```

## Available Methods

| Component         | Method                | Description                                                 |
|-------------------|-----------------------|-------------------------------------------------------------|
| **Selection**     | `Roulette`            | Probability-proportional to fitness                         |
|                   | `Tournament`          | Picks the best from a random subset                         |
| **Crossover**     | `UniformCrossover`    | Each gene is randomly inherited from either parent          |
|                   | `SinglePointCrossover`| Cuts at one random point and swaps tails                    |
| **Mutation**      | `BitMutation`         | Flips each bit with probability `p` (binary solutions only) |
|                   | `SwapMutation`        | Swaps two random genes with probability `p`                 |
| **Replacement**   | `BaselineReplacement` | Children fully replace the old population                   |
|                   | `ElitistReplacement`  | Keeps the top `elitism` fraction from the old population    |

## Adding a New Method

Each component follows a Protocol (or ABC for mutation). To add a new method, implement the interface:

```python
class MySelection:
    def select(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        ...
```

Then pass an instance to `GeneticAlgorithm` — no changes to the engine needed.
