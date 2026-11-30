"""SVM classifier wrapper for motion classification evaluation."""

import logging
from typing import Optional

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

logger = logging.getLogger(__name__)


def evaluate_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_labels: list,
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str = "scale",
    random_seed: int = 42,
) -> dict:
    """
    Train an SVM on (X_train, y_train) and evaluate on (X_test, y_test).

    Preprocessing: StandardScaler fitted only on training data.

    Args:
        X_train, y_train: Training features and labels
        X_test,  y_test:  Held-out test features and labels
        class_labels:     List of string class names
        kernel:           SVM kernel ('rbf', 'linear', 'poly')
        C:                Regularization strength
        gamma:            Kernel coefficient
        random_seed:      For reproducibility

    Returns:
        dict with accuracy, precision, recall, f1, confusion_matrix, per_class_metrics
    """
    # Flatten sequences if 3D or 4D: [N, seq_len, landmarks, features] -> [N, seq_len * landmarks * features]
    if X_train.ndim > 2:
        X_train = X_train.reshape(X_train.shape[0], -1)
        X_test = X_test.reshape(X_test.shape[0], -1)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Scikit-learn SVC requires >= 2 distinct classes to fit a separating hyperplane
    if len(np.unique(y_train)) < 2:
        y_pred = np.full_like(y_test, y_train[0])
        return _build_metrics(y_test, y_pred, class_labels, X_train.shape[0], X_test.shape[0])

    clf = SVC(kernel=kernel, C=C, gamma=gamma, random_state=random_seed, probability=False)
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    return _build_metrics(y_test, y_pred, class_labels, X_train.shape[0], X_test.shape[0])


def _build_metrics(y_test, y_pred, class_labels, n_train, n_test) -> dict:
    labels_idx = list(range(len(class_labels)))
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, labels=labels_idx, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, labels=labels_idx, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, labels=labels_idx, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=labels_idx).tolist()
    report = classification_report(
        y_test, y_pred, labels=labels_idx, target_names=class_labels, output_dict=True, zero_division=0
    )
    per_class = {
        label: {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        }
        for label in class_labels
        if label in report
    }
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
        "class_labels": class_labels,
        "train_samples": n_train,
        "test_samples": n_test,
    }

