"""Extremely randomised trees written for the painted mask: learning, balance, determinism, and the numba
kernels against their NumPy references."""

import numpy as np
import pytest

from al_dvc.mask.forest import (
    Forest,
    ForestParams,
    predict_forest,
    predict_forest_reference,
    train_forest,
    train_forest_reference,
)


def _two_blobs(n0=400, n1=400, features=6, seed=0, shift=1.5):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, (n0, features))
    x1 = rng.normal(0.0, 1.0, (n1, features))
    x1[:, 2] += shift  # one informative feature among noise
    x = np.vstack([x0, x1]).astype(np.float32)
    y = np.concatenate([np.zeros(n0, np.uint8), np.ones(n1, np.uint8)])
    return x, y


def test_params_are_checked_and_round_trip():
    p = ForestParams(trees=8, depth=6, seed=3)
    assert ForestParams.from_dict(p.as_dict()) == p
    assert ForestParams.from_dict({**p.as_dict(), "newer": 1}) == p
    for bad in ({"trees": 0}, {"depth": 0}, {"depth": 40}, {"min_split": 1}, {"seed": -1}, {"trees": 2.5}, {"trees": True}):
        with pytest.raises(ValueError):
            ForestParams(**bad)


def _bayes_accuracy(shift: float) -> float:
    """Best possible accuracy on two unit Gaussians ``shift`` apart along one axis: the midpoint split."""
    from scipy.stats import norm

    return float(norm.cdf(shift / 2.0))


@pytest.mark.parametrize("shift", [2.0, 4.0])
def test_accuracy_is_close_to_the_best_possible(shift):
    x, y = _two_blobs(shift=shift)
    forest = train_forest(x, y, ForestParams(trees=32, depth=12, seed=1))
    test_x, test_y = _two_blobs(n0=5000, n1=5000, seed=9, shift=shift)  # 1e4 samples: the estimate is good to 0.3 %
    p = predict_forest(forest, test_x)
    assert p.dtype == np.float32 and p.shape == (len(test_y),) and np.all((p >= 0) & (p <= 1))
    assert np.mean((p > 0.5) == test_y.astype(bool)) > _bayes_accuracy(shift) - 0.015


def test_a_rare_class_is_not_drowned():
    """The painted examples of one class can be fifty times fewer than the other's, with overlapping classes.

    The ideal split puts the boundary at the midpoint whatever the sample counts, so both classes are
    recognised at the Bayes rate (0.84 here). A forest voting by sample counts gives the rare class
    almost nothing (recall about 0.03, measured); weights alone 0.3; balanced subsets per tree 0.83.
    """
    test_x, test_y = _two_blobs(n0=5000, n1=5000, seed=99, shift=2.0)
    recall, specificity = [], []
    for seed in range(3):
        x, y = _two_blobs(n0=2000, n1=40, shift=2.0, seed=seed)
        p = predict_forest(train_forest(x, y, ForestParams(trees=32, depth=12, seed=seed)), test_x)
        recall.append(np.mean(p[test_y == 1] > 0.5))
        specificity.append(np.mean(p[test_y == 0] <= 0.5))
    best = _bayes_accuracy(2.0)
    assert np.mean(recall) > best - 0.1 and np.mean(specificity) > best - 0.1
    assert abs(np.mean(recall) - np.mean(specificity)) < 0.1  # no class is preferred


def test_balanced_subsets_take_every_rare_sample():
    from al_dvc.mask.forest import balanced_subset

    y = np.array([0] * 30 + [1] * 5, np.uint8)
    params = ForestParams(seed=3)
    a, b = balanced_subset(y, params, 0), balanced_subset(y, params, 1)
    for s in (a, b):
        assert np.all(np.diff(s) > 0) and np.count_nonzero(y[s] == 1) == 5 and np.count_nonzero(y[s] == 0) == 5
    assert not np.array_equal(a, b)  # trees see different samples of the larger class
    np.testing.assert_array_equal(balanced_subset(y, params, 0), a)
    np.testing.assert_array_equal(balanced_subset(np.array([0, 1, 0, 1], np.uint8), params, 0), np.arange(4))


def test_same_seed_same_forest_and_another_seed_another():
    x, y = _two_blobs()
    a = train_forest(x, y, ForestParams(trees=8, depth=6, seed=5))
    b = train_forest(x, y, ForestParams(trees=8, depth=6, seed=5))
    c = train_forest(x, y, ForestParams(trees=8, depth=6, seed=6))
    for name in ("feature", "threshold", "left", "right", "value", "roots"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.threshold, c.threshold) or not np.array_equal(a.feature, c.feature)


def test_numba_training_matches_its_reference():
    x, y = _two_blobs(n0=150, n1=90, features=5, seed=3, shift=1.0)
    params = ForestParams(trees=4, depth=7, seed=11)
    fast = train_forest(x, y, params)
    slow = train_forest_reference(x, y, params)
    for name in ("feature", "threshold", "left", "right", "value", "roots"):
        np.testing.assert_array_equal(getattr(fast, name), getattr(slow, name), err_msg=name)


def test_numba_prediction_matches_its_reference():
    x, y = _two_blobs(seed=4, shift=1.0)
    forest = train_forest(x, y, ForestParams(trees=12, depth=10, seed=4))
    grid = np.random.default_rng(8).normal(0.0, 2.0, (3000, x.shape[1])).astype(np.float32)
    np.testing.assert_array_equal(predict_forest(forest, grid), predict_forest_reference(forest, grid))
    out = np.empty(len(grid), np.float32)
    assert predict_forest(forest, grid, out=out) is out


def test_depth_and_size_limits():
    x, y = _two_blobs(seed=5, shift=0.5)
    forest = train_forest(x, y, ForestParams(trees=3, depth=4, seed=0))
    assert isinstance(forest, Forest) and forest.trees == 3 and len(forest.roots) == 3
    assert forest.max_depth() <= 4
    assert forest.nodes <= 3 * (2**5 - 1)
    assert forest.nbytes < 10_000


def test_constant_features_give_one_balanced_leaf():
    x = np.ones((50, 3), np.float32)
    y = np.array([0] * 40 + [1] * 10, np.uint8)
    forest = train_forest(x, y, ForestParams(trees=2, depth=6, seed=0))
    assert forest.nodes == 2  # a root that is a leaf, per tree
    np.testing.assert_allclose(predict_forest(forest, x[:3]), 0.5)  # the classes weigh the same


@pytest.mark.parametrize(
    "x, y, message",
    [
        (np.zeros((4, 2), np.float32), np.zeros(4, np.uint8), "both classes"),
        (np.zeros((4, 2), np.float32), np.array([0, 1, 0], np.uint8), "one label per sample"),
        (np.zeros(4, np.float32), np.array([0, 1, 0, 1], np.uint8), "2-D"),
        (np.array([[0.0, np.nan], [1, 1], [2, 2], [3, 3]], np.float32), np.array([0, 1, 0, 1], np.uint8), "finite"),
        (np.zeros((4, 2), np.float32), np.array([0, 1, 2, 1], np.uint8), "0 or 1"),
    ],
)
def test_bad_training_data_is_refused(x, y, message):
    with pytest.raises(ValueError, match=message):
        train_forest(x, y, ForestParams(trees=2, depth=3))


def test_prediction_checks_the_feature_count():
    x, y = _two_blobs(features=4)
    forest = train_forest(x, y, ForestParams(trees=2, depth=3))
    with pytest.raises(ValueError, match="4 features"):
        predict_forest(forest, np.zeros((5, 3), np.float32))
