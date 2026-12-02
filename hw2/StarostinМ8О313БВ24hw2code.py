import numpy as np
from collections import Counter
from math import ceil
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    order = np.argsort(feature_vector)
    values = np.asarray(feature_vector, dtype=float)[order]
    targets = np.asarray(target_vector)[order]

    positions = np.flatnonzero(values[1:] != values[:-1])
    thresholds = (values[positions] + values[positions + 1]) / 2
    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None

    positives = np.cumsum(targets == targets[0])
    left_size = positions + 1
    right_size = len(values) - left_size
    left_positive = positives[positions]
    right_positive = positives[-1] - left_positive

    left_gini = 2 * left_positive * (left_size - left_positive) / left_size
    right_gini = 2 * right_positive * (right_size - right_positive) / right_size
    ginis = -(left_gini + right_gini) / len(values)

    best = np.flatnonzero(ginis >= ginis.max() - 1e-14)[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if (
            np.all(sub_y == sub_y[0])
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(sub_y) < self._min_samples_split
            or len(sub_y) < 2 * self._min_samples_leaf
        ):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        gini_best = -np.inf
        for feature in range(sub_X.shape[1]):
            values = sub_X[:, feature]
            if self.feature_types[feature] == "real":
                feature_vector = values.astype(float)
            else:
                categories, codes, counts = np.unique(
                    values, return_inverse=True, return_counts=True
                )
                positives = np.bincount(codes[sub_y == self.classes_[-1]], minlength=len(categories))
                order = np.argsort(positives / counts, kind="stable")
                ranks = np.argsort(order)
                feature_vector = ranks[codes]

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue

            if self._min_samples_leaf > 1:
                left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (left_sizes >= self._min_samples_leaf) & (
                    len(sub_y) - left_sizes >= self._min_samples_leaf
                )
                thresholds = thresholds[valid]
                ginis = ginis[valid]
                if len(thresholds) == 0:
                    continue
                best = np.flatnonzero(ginis >= ginis.max() - 1e-14)[0]
                threshold = thresholds[best]
                gini = ginis[best]

            if gini > gini_best:
                gini_best = gini
                split = feature_vector < threshold
                node["feature_split"] = feature
                if self.feature_types[feature] == "categorical":
                    node["categories_split"] = set(categories[ranks < threshold])
                else:
                    node["threshold"] = threshold

        if gini_best == -np.inf:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = "left_child" if go_left else "right_child"
        return self._predict_node(x, node[child])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("Укажите тип каждого признака")
        if any(kind not in ("real", "categorical") for kind in self.feature_types):
            raise ValueError("Неизвестный тип признака")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._min_samples_split = 2 if self.min_samples_split is None else self.min_samples_split
        self._min_samples_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf
        if isinstance(self._min_samples_split, (float, np.floating)):
            self._min_samples_split = max(2, ceil(self._min_samples_split * len(y)))
        if isinstance(self._min_samples_leaf, (float, np.floating)):
            self._min_samples_leaf = ceil(self._min_samples_leaf * len(y))

        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        return np.array([self._predict_node(x, self._tree) for x in np.asarray(X)])
