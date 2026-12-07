import copy
import itertools
import numpy as np
from si.data.dataset import Dataset


def _make_folds(n_samples, cv, rng):
    """Shuffle the sample indices once and split them into cv folds."""
    return np.array_split(rng.permutation(n_samples), cv)


def _subset(dataset, idx):
    return Dataset(
        X=dataset.X[idx],
        y=dataset.y[idx] if dataset.y is not None else None,
        features=dataset.features,
        label=dataset.label,
    )


def _new_model(model, configuration):
    """A fresh model for this configuration (builder function or model to copy)."""
    if callable(model) and not hasattr(model, 'fit'):
        return model(**configuration)
    new_model = copy.deepcopy(model)
    for name, value in configuration.items():
        setattr(new_model, name, value)
    return new_model


def _cross_validate(model, dataset, configuration, folds, scoring):
    """Mean validation score of one configuration over the k folds."""
    scores = []
    for i, val_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        train, val = _subset(dataset, train_idx), _subset(dataset, val_idx)

        fresh = _new_model(model, configuration)      # never reuse a fitted model
        fresh.fit(train)
        if scoring is None:
            scores.append(fresh.score(val))
        else:
            scores.append(scoring(val.y, fresh.predict(val)))
    return float(np.mean(scores))


def _results(configurations, scores):
    best = int(np.argmax(scores))                     # highest mean score wins
    return {
        'hyperparameters': configurations,
        'scores': scores,
        'best_hyperparameters': configurations[best],
        'best_score': scores[best],
    }


def grid_search_cv(model, dataset, hyperparameter_grid, scoring=None, cv=5, seed=None):
    rng = np.random.default_rng(seed)
    folds = _make_folds(dataset.X.shape[0], cv, rng)          # same folds for everyone

    configurations, scores = [], []
    for values in itertools.product(*hyperparameter_grid.values()):
        configuration = dict(zip(hyperparameter_grid.keys(), values))
        configurations.append(configuration)
        scores.append(_cross_validate(model, dataset, configuration, folds, scoring))

    return _results(configurations, scores)