"""Model inputs and fixed classifiers for the WL feature experiment."""

import warnings

import numpy as np
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ..models.benchmark import matrix

MODELS = ("svm", "logistic_regression", "catboost")
CATBOOST_CAP = 4096


def numeric_features(splits, names):
    arrays = {split: matrix(frame, names) for split, (frame, _) in splits.items()}
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(arrays["train"])
    arrays = {split: imputer.transform(values) for split, values in arrays.items()}
    scaler = StandardScaler().fit(arrays["train"])
    scaled = {split: sparse.csr_matrix(scaler.transform(values), dtype=np.float32)
              for split, values in arrays.items()}
    raw = {split: sparse.csr_matrix(values, dtype=np.float32)
           for split, values in arrays.items()}
    return scaled, raw


def model_matrices(matrices, model, numeric=None, norms=None):
    if model == "catboost":
        # Bounded train-only frequency filtering prevents very wide CatBoost fits.
        train = matrices["train"]
        df = np.asarray(train.getnnz(axis=0)).ravel()
        cols = np.flatnonzero(df >= 2)
        if not len(cols):
            cols = np.flatnonzero(df)
        order = np.lexsort((cols, -df[cols]))
        cols = np.sort(cols[order[:CATBOOST_CAP]])
        output = {split: mat[:, cols].tocsr() for split, mat in matrices.items()}
    else:
        # Inner product of normalized WL feature maps is the normalized subtree kernel.
        output = {split: mat.multiply((1.0 / norms[split])[:, None]).astype(np.float32).tocsr()
                  for split, mat in matrices.items()}
    if numeric is not None:
        output = {split: sparse.hstack((numeric[split], mat), format="csr")
                  for split, mat in output.items()}
    return output


def fit(model, x, y):
    # A sparse-safe constant test. No dense n-by-feature or n-by-n allocation.
    rows = x.tocsr()
    first = rows[0]
    constant = all((rows[i] != first).nnz == 0 for i in range(1, rows.shape[0]))
    if constant:
        estimator = DummyClassifier(strategy="prior")
        status = "constant_prior"
    elif model == "svm":
        estimator = LinearSVC(
            C=1, loss="squared_hinge", dual=False, random_state=42, max_iter=10000
        )
        status = "trained"
    elif model == "logistic_regression":
        estimator = LogisticRegression(C=1, max_iter=2000, random_state=42)
        status = "trained"
    elif model == "catboost":
        from catboost import CatBoostClassifier
        estimator = CatBoostClassifier(
            iterations=60, depth=5, learning_rate=0.1, border_count=16,
            rsm=0.5, random_seed=42, thread_count=2,
            verbose=False, allow_writing_files=False,
        )
        status = "trained"
    else:
        raise ValueError(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        status = "convergence_warning"
    return estimator, status


def predict(estimator, x):
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(x)
    return estimator.predict_proba(x)[:, 1]
