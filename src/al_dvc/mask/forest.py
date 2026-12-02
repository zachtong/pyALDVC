"""Extremely randomised trees: the classifier behind the painted mask.

Two classes (0: keep, 1: leave out), a few thousand training samples, millions of samples to classify.
Each node of a tree draws a few features at random and one threshold for each, uniformly between the
smallest and largest value of that feature among the node's samples, and keeps the split with the
lowest weighted Gini impurity (Geurts, Ernst & Wehenkel 2006, *Extremely randomized trees*). There
is no bootstrap. The classes count the same whatever their sample counts, so a class painted with a
few strokes is not drowned by one painted with many: every tree is grown on all the samples of the
smaller class and as many of the larger (:func:`balanced_subset`), and the class weights make the
impurity a function of the per-class counts, which is why the result does not depend on the order
the samples are visited in.

The random numbers are drawn in NumPy, one table per tree indexed by the order the nodes are created
in, and passed to the kernels: the numba training kernel and its plain reference build the same tree
from the same table, bit for bit, and a given seed gives the same forest on every machine.

Trees are stored flattened: ``feature[k] < 0`` marks a leaf whose probability of class 1 is
``value[k]``; an internal node sends a sample to ``left[k]`` when ``x[feature[k]] <= threshold[k]``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
from numpy.typing import NDArray

from .._numba_compat import JIT_CACHE, njit, prange

MAX_DEPTH = 16  # a deeper tree only memorises the painted samples
LEAF = -1

__all__ = [
    "Forest",
    "ForestParams",
    "predict_forest",
    "predict_forest_reference",
    "train_forest",
    "train_forest_reference",
]


@dataclass(frozen=True)
class ForestParams:
    """Settings of the forest.

    Attributes:
        trees: number of trees; the probability is their average.
        depth: largest depth of a tree (the root is depth 0).
        min_split: a node with fewer samples is a leaf.
        tries: features drawn at each node; 0 takes the square root of the feature count.
        seed: of the random tables, so that a replay builds the same forest.
    """

    trees: int = 32
    depth: int = 12
    min_split: int = 4
    tries: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        for name, low, high in (
            ("trees", 1, 1024),
            ("depth", 1, MAX_DEPTH),
            ("min_split", 2, 1 << 30),
            ("tries", 0, 1024),
            ("seed", 0, (1 << 63) - 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer, got {value!r}")
            if not low <= int(value) <= high:
                raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
            object.__setattr__(self, name, int(value))

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> ForestParams:
        """The inverse of :meth:`as_dict`; keys of a newer version are ignored."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(data or {}).items() if k in known})


@dataclass(frozen=True, eq=False)
class Forest:
    """Trained trees, flattened into one set of arrays; ``roots[t]`` is the root node of tree ``t``."""

    feature: NDArray[np.int32]
    threshold: NDArray[np.float32]
    left: NDArray[np.int32]
    right: NDArray[np.int32]
    value: NDArray[np.float32]
    roots: NDArray[np.int32]
    features: int  # the number of features a sample has

    @property
    def trees(self) -> int:
        return int(len(self.roots))

    @property
    def nodes(self) -> int:
        return int(len(self.feature))

    @property
    def nbytes(self) -> int:
        return int(sum(getattr(self, n).nbytes for n in ("feature", "threshold", "left", "right", "value", "roots")))

    def max_depth(self) -> int:
        """Depth of the deepest leaf (the root is depth 0)."""
        deepest = 0
        for root in self.roots:
            stack = [(int(root), 0)]
            while stack:
                k, d = stack.pop()
                if self.feature[k] < 0:
                    deepest = max(deepest, d)
                else:
                    stack.append((int(self.left[k]), d + 1))
                    stack.append((int(self.right[k]), d + 1))
        return deepest


# ----------------------------------------------------------------------------- inputs
def _check_training(x, y) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"the samples must be a 2-D array (samples, features), got shape {x.shape}")
    if y.ndim != 1 or len(y) != len(x):
        raise ValueError(f"one label per sample is needed: {len(x)} samples, labels of shape {y.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("every feature value must be finite")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be 0 or 1")
    if y.min() == y.max():
        raise ValueError("examples of both classes are needed to train the classifier")
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.uint8)


def _tries(params: ForestParams, n_features: int) -> int:
    k = params.tries if params.tries > 0 else int(round(math.sqrt(n_features)))
    return max(1, min(k, n_features))


def _class_weights(y: NDArray[np.uint8]) -> tuple[float, float]:
    n1 = int(np.count_nonzero(y))
    n0 = len(y) - n1
    return 0.5 / n0, 0.5 / n1


def _tables(params: ForestParams, tree: int, rows: int, n_features: int) -> tuple[NDArray, NDArray]:
    """The random numbers of one tree: which features a node tries, and where their thresholds fall."""
    rng = np.random.default_rng([params.seed, tree])
    return rng.random((rows, n_features)), rng.random((rows, n_features))


def _table_rows(params: ForestParams, n: int) -> int:
    """Nodes a tree can have: a full tree of the depth limit, or one leaf per sample."""
    return int(min(2 ** (params.depth + 1) - 1, 2 * n - 1))


# ----------------------------------------------------------------------------- training
@njit(cache=JIT_CACHE)
def _gini(a: float, b: float) -> float:
    s = a + b
    if s <= 0.0:
        return 0.0
    return 1.0 - (a / s) ** 2 - (b / s) ** 2


@njit(cache=JIT_CACHE)
def _pick(order_u, row, k, chosen):
    """The ``k`` features with the smallest random numbers of the node, in that order (first one wins a tie)."""
    nf = order_u.shape[1]
    used = np.zeros(nf, np.bool_)
    for j in range(k):
        best = -1
        for f in range(nf):
            if not used[f] and (best < 0 or order_u[row, f] < order_u[row, best]):
                best = f
        used[best] = True
        chosen[j] = best


@njit(cache=JIT_CACHE)
def _grow_tree(x, y, w0, w1, order_u, thresh_u, k, max_depth, min_split, feature, threshold, left, right, value):
    """Build one tree into the given arrays (one row per node, in creation order); returns the node count."""
    n = x.shape[0]
    idx = np.arange(n)
    stack_node = np.empty(feature.shape[0], np.int64)
    stack_start = np.empty(feature.shape[0], np.int64)
    stack_end = np.empty(feature.shape[0], np.int64)
    stack_depth = np.empty(feature.shape[0], np.int64)
    chosen = np.empty(k, np.int64)
    top = 0
    stack_node[0], stack_start[0], stack_end[0], stack_depth[0] = 0, 0, n, 0
    top = 1
    count = 1
    while top > 0:
        top -= 1
        node, start, end, depth = stack_node[top], stack_start[top], stack_end[top], stack_depth[top]
        n1 = 0
        for s in range(start, end):
            n1 += y[idx[s]]
        n0 = (end - start) - n1
        a, b = n0 * w0, n1 * w1
        value[node] = np.float32(b / (a + b))
        feature[node] = -1
        if depth >= max_depth or end - start < min_split or n0 == 0 or n1 == 0:
            continue
        _pick(order_u, node, k, chosen)
        best_f, best_t, best_imp = -1, 0.0, 0.0
        for j in range(k):
            f = chosen[j]
            lo, hi = np.inf, -np.inf
            for s in range(start, end):
                v = x[idx[s], f]
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            if not hi > lo:
                continue
            t = np.float64(np.float32(lo + thresh_u[node, f] * (hi - lo)))
            l0, l1 = 0, 0
            for s in range(start, end):
                if x[idx[s], f] <= t:
                    if y[idx[s]] == 1:
                        l1 += 1
                    else:
                        l0 += 1
            r0, r1 = n0 - l0, n1 - l1
            if l0 + l1 == 0 or r0 + r1 == 0:
                continue
            la, lb, ra, rb = l0 * w0, l1 * w1, r0 * w0, r1 * w1
            imp = ((la + lb) * _gini(la, lb) + (ra + rb) * _gini(ra, rb)) / (a + b)
            if best_f < 0 or imp < best_imp:
                best_f, best_t, best_imp = f, t, imp
        if best_f < 0:
            continue
        # partition the node's samples: the left ones first
        i, j2 = start, end - 1
        while i <= j2:
            if x[idx[i], best_f] <= best_t:
                i += 1
            else:
                tmp = idx[i]
                idx[i] = idx[j2]
                idx[j2] = tmp
                j2 -= 1
        feature[node] = best_f
        threshold[node] = np.float32(best_t)
        left[node], right[node] = count, count + 1
        # the right child first on the stack, so that the left one is built first
        stack_node[top], stack_start[top], stack_end[top], stack_depth[top] = count + 1, i, end, depth + 1
        top += 1
        stack_node[top], stack_start[top], stack_end[top], stack_depth[top] = count, start, i, depth + 1
        top += 1
        count += 2
    return count


def _grow_tree_reference(x, y, w0, w1, order_u, thresh_u, k, max_depth, min_split, feature, threshold, left, right, value):
    """Plain-Python :func:`_grow_tree`: the same nodes in the same order, for the tests."""
    count = 1
    stack = [(0, np.arange(len(x)), 0)]
    while stack:
        node, members, depth = stack.pop()
        n1 = int(np.count_nonzero(y[members]))
        n0 = len(members) - n1
        a, b = n0 * w0, n1 * w1
        value[node] = np.float32(b / (a + b))
        feature[node] = -1
        if depth >= max_depth or len(members) < min_split or n0 == 0 or n1 == 0:
            continue
        order = []
        for _ in range(k):  # the k smallest random numbers, first one wins a tie, as in _pick
            free = [f for f in range(order_u.shape[1]) if f not in order]
            order.append(min(free, key=lambda f: (order_u[node, f], f)))
        best = None
        for f in order:
            values = x[members, f].astype(np.float64)
            lo, hi = float(values.min()), float(values.max())
            if not hi > lo:
                continue
            t = float(np.float32(lo + thresh_u[node, f] * (hi - lo)))
            go_left = values <= t
            l1 = int(np.count_nonzero(y[members][go_left]))
            l0 = int(np.count_nonzero(go_left)) - l1
            r0, r1 = n0 - l0, n1 - l1
            if l0 + l1 == 0 or r0 + r1 == 0:
                continue
            la, lb, ra, rb = l0 * w0, l1 * w1, r0 * w0, r1 * w1
            imp = ((la + lb) * _gini_reference(la, lb) + (ra + rb) * _gini_reference(ra, rb)) / (a + b)
            if best is None or imp < best[2]:
                best = (f, t, imp)
        if best is None:
            continue
        f, t, _ = best
        go_left = x[members, f].astype(np.float64) <= t
        feature[node], threshold[node] = f, np.float32(t)
        left[node], right[node] = count, count + 1
        stack.append((count + 1, members[~go_left], depth + 1))
        stack.append((count, members[go_left], depth + 1))
        count += 2
    return count


def _gini_reference(a: float, b: float) -> float:
    s = a + b
    return 0.0 if s <= 0.0 else 1.0 - (a / s) ** 2 - (b / s) ** 2


def balanced_subset(y: NDArray[np.uint8], params: ForestParams, tree: int) -> NDArray[np.intp]:
    """The samples tree ``tree`` is grown on: every sample of the smaller class and as many of the larger
    one, drawn at random (sorted, so the tree does not depend on the draw's order).

    Class weights alone do not balance a forest grown to pure leaves: a few samples of one class among
    many of the other end up in small leaves of their own, and the region they stand for is mostly
    voted to the larger class (measured: 50 to 1 with overlapping classes, recall 0.3 against an ideal
    0.84). Drawing a balanced subset for every tree (Chen, Liaw & Breiman 2004) brings it to 0.83.
    """
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    small, big = (i0, i1) if len(i0) <= len(i1) else (i1, i0)
    if len(big) == len(small):
        return np.arange(len(y))
    rng = np.random.default_rng([params.seed, tree, 1])
    taken = rng.choice(big, size=len(small), replace=False)
    return np.sort(np.concatenate([small, taken]))


def _train(x, y, params: ForestParams, grow) -> Forest:
    x, y = _check_training(x, y)
    params = params if params is not None else ForestParams()
    nf = x.shape[1]
    k = _tries(params, nf)
    parts = []
    offset = 0
    roots = np.empty(params.trees, np.int32)
    for t in range(params.trees):
        subset = balanced_subset(y, params, t)
        xs, ys = (x, y) if len(subset) == len(y) else (np.ascontiguousarray(x[subset]), y[subset])
        w0, w1 = _class_weights(ys)
        rows = _table_rows(params, len(ys))
        order_u, thresh_u = _tables(params, t, rows, nf)
        feature = np.full(rows, LEAF, np.int32)
        threshold = np.zeros(rows, np.float32)
        left = np.full(rows, LEAF, np.int32)
        right = np.full(rows, LEAF, np.int32)
        value = np.zeros(rows, np.float32)
        used = int(
            grow(xs, ys, w0, w1, order_u, thresh_u, k, params.depth, params.min_split, feature, threshold, left, right, value)
        )
        inner = feature[:used] >= 0
        left[:used][inner] += offset
        right[:used][inner] += offset
        parts.append((feature[:used], threshold[:used], left[:used], right[:used], value[:used]))
        roots[t] = offset
        offset += used
    feature, threshold, left, right, value = (np.concatenate(a) for a in zip(*parts))
    return Forest(feature, threshold, left, right, value, roots, features=nf)


def train_forest(x, y, params: ForestParams | None = None) -> Forest:
    """Train on ``x`` ``(samples, features)`` with labels ``y`` (0 keep, 1 leave out)."""
    return _train(x, y, params, _grow_tree)


def train_forest_reference(x, y, params: ForestParams | None = None) -> Forest:
    """:func:`train_forest` without numba, for the tests: the same forest."""
    return _train(x, y, params, _grow_tree_reference)


# ----------------------------------------------------------------------------- prediction
@njit(parallel=True, cache=JIT_CACHE)
def _predict_columns(cols, feature, threshold, left, right, value, roots, out):
    """Probability of class 1 for every sample; ``cols`` is ``(features, samples)``."""
    n = cols.shape[1]
    nt = roots.shape[0]
    for i in prange(n):
        s = 0.0
        for t in range(nt):
            k = roots[t]
            while feature[k] >= 0:
                if cols[feature[k], i] <= threshold[k]:
                    k = left[k]
                else:
                    k = right[k]
            s += value[k]
        out[i] = np.float32(s / nt)


def _check_prediction(forest: Forest, cols) -> NDArray:
    if cols.ndim != 2 or cols.shape[0] != forest.features:
        raise ValueError(f"the forest was trained on {forest.features} features, got samples of shape {cols.shape[::-1]}")
    return cols


def predict_forest(forest: Forest, x, *, columns: bool = False, out: NDArray[np.float32] | None = None) -> NDArray[np.float32]:
    """Probability of class 1 (leave out) for every sample of ``x``.

    ``x`` is ``(samples, features)``, or ``(features, samples)`` with ``columns=True`` -- the layout the
    painted mask keeps its features in, so that they are not copied for the prediction.
    """
    cols = np.asarray(x, dtype=np.float32)
    cols = _check_prediction(forest, cols if columns else cols.T)
    n = cols.shape[1]
    if out is None:
        out = np.empty(n, np.float32)
    elif out.shape != (n,) or out.dtype != np.float32:
        raise ValueError(f"out must be float32 of shape ({n},)")
    _predict_columns(cols, forest.feature, forest.threshold, forest.left, forest.right, forest.value, forest.roots, out)
    return out


def predict_forest_reference(forest: Forest, x, *, columns: bool = False) -> NDArray[np.float32]:
    """:func:`predict_forest` in NumPy (every sample at once, tree by tree), for the tests."""
    cols = np.asarray(x, dtype=np.float32)
    cols = _check_prediction(forest, cols if columns else cols.T)
    n = cols.shape[1]
    total = np.zeros(n, np.float64)
    samples = np.arange(n)
    for root in forest.roots:
        node = np.full(n, root, np.int64)
        while True:
            inner = forest.feature[node] >= 0
            if not inner.any():
                break
            k = node[inner]
            go_left = cols[forest.feature[k], samples[inner]] <= forest.threshold[k]
            node[inner] = np.where(go_left, forest.left[k], forest.right[k])
        total += forest.value[node]
    return (total / len(forest.roots)).astype(np.float32)
