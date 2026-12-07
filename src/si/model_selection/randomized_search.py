import numpy as np
from si.model_selection.grid_search import _make_folds, _cross_validate, _results


def log_uniform(low, high):
    """Sampler: 10 ** uniform(log10(low), log10(high))."""
    def sampler(rng):
        return 10 ** rng.uniform(np.log10(low), np.log10(high))
    return sampler


def randomized_search_cv(model, dataset, hyperparameter_distributions, scoring=None,
                         cv=5, n_iter=10, seed=None):
    rng = np.random.default_rng(seed)
    folds = _make_folds(dataset.X.shape[0], cv, rng)

    configurations, scores = [], []
    for _ in range(n_iter):
        configuration = {}
        for name, dist in hyperparameter_distributions.items():
            if callable(dist):
                configuration[name] = dist(rng)                      # sampler function
            else:
                configuration[name] = dist[rng.integers(len(dist))]  # uniform choice
        configurations.append(configuration)
        scores.append(_cross_validate(model, dataset, configuration, folds, scoring))

    return _results(configurations, scores)