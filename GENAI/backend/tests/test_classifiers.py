"""Tests for ML classifiers."""

import numpy as np
import pytest

from app.ml.classifiers.random_forest import evaluate_random_forest
from app.ml.classifiers.svm import evaluate_svm


@pytest.fixture
def simple_dataset():
    """Linearly separable 3-class dataset with stratified train/test split."""
    rng = np.random.default_rng(99)
    n_per_class = 30
    X_parts = [
        rng.normal(loc=[0, 0], scale=0.3, size=(n_per_class, 2)),
        rng.normal(loc=[3, 0], scale=0.3, size=(n_per_class, 2)),
        rng.normal(loc=[1.5, 2.5], scale=0.3, size=(n_per_class, 2)),
    ]
    y_parts = [np.full(n_per_class, i) for i in range(3)]
    X = np.concatenate(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(int)

    # Stratified shuffle split: pick 80% per class for train
    train_idx = []
    test_idx = []
    for c in range(3):
        c_indices = np.where(y == c)[0]
        rng.shuffle(c_indices)
        n_tr = int(0.8 * len(c_indices))
        train_idx.extend(c_indices[:n_tr])
        test_idx.extend(c_indices[n_tr:])

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


class TestRandomForest:
    def test_returns_expected_keys(self, simple_dataset):
        X_tr, y_tr, X_te, y_te = simple_dataset
        result = evaluate_random_forest(
            X_tr, y_tr, X_te, y_te,
            class_labels=["class_0", "class_1", "class_2"],
            n_estimators=20, random_seed=42,
        )
        for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                    "confusion_matrix", "per_class_metrics", "train_samples", "test_samples"]:
            assert key in result, f"Missing key: {key}"

    def test_accuracy_on_separable_data(self, simple_dataset):
        X_tr, y_tr, X_te, y_te = simple_dataset
        result = evaluate_random_forest(
            X_tr, y_tr, X_te, y_te,
            class_labels=["class_0", "class_1", "class_2"],
            n_estimators=50, random_seed=42,
        )
        assert result["accuracy"] >= 0.9, f"Expected high accuracy on separable data, got {result['accuracy']}"

    def test_no_test_leakage(self, simple_dataset):
        """Test set metrics must be derived from held-out data only."""
        X_tr, y_tr, X_te, y_te = simple_dataset
        result = evaluate_random_forest(
            X_tr, y_tr, X_te, y_te,
            class_labels=["class_0", "class_1", "class_2"],
        )
        assert result["test_samples"] == len(X_te)
        assert result["train_samples"] == len(X_tr)

    def test_3d_input_flattened(self):
        """Classifier should handle 3D [N, seq, features] input."""
        rng = np.random.default_rng(1)
        X = rng.random((40, 10, 5)).astype(np.float32)
        y = rng.integers(0, 2, size=40)
        result = evaluate_random_forest(
            X[:30], y[:30], X[30:], y[30:],
            class_labels=["a", "b"],
            n_estimators=10,
        )
        assert "accuracy" in result


class TestSVM:
    def test_returns_expected_keys(self, simple_dataset):
        X_tr, y_tr, X_te, y_te = simple_dataset
        result = evaluate_svm(
            X_tr, y_tr, X_te, y_te,
            class_labels=["class_0", "class_1", "class_2"],
        )
        for key in ["accuracy", "f1_macro", "confusion_matrix"]:
            assert key in result, f"Missing key: {key}"

    def test_accuracy_on_separable_data(self, simple_dataset):
        X_tr, y_tr, X_te, y_te = simple_dataset
        result = evaluate_svm(
            X_tr, y_tr, X_te, y_te,
            class_labels=["class_0", "class_1", "class_2"],
            kernel="rbf", C=1.0,
        )
        assert result["accuracy"] >= 0.9, f"Expected high accuracy, got {result['accuracy']}"

