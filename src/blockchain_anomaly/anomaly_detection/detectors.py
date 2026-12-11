"""Established novelty detectors and control-only preprocessing."""
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

SEED = 42
GRID = {
    "isolation_forest": (256, 512),
    "local_outlier_factor": (10, 20),
    "one_class_svm": (0.05, 0.15),
    "elliptic_envelope": (0.1,),
    "pca_reconstruction": (0.8, 0.95),
}


class NotApplicable(ValueError):
    """The training sample cannot support this detector."""


@dataclass
class Preprocessor:
    columns: np.ndarray
    imputer: SimpleImputer
    scaler: StandardScaler

    @classmethod
    def fit(cls, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not len(x) or np.isinf(x).any():
            raise ValueError("Invalid control training matrix")
        columns = ~np.isnan(x).all(axis=0)
        if not columns.any():
            raise NotApplicable("All control training features missing")
        imputer = SimpleImputer(strategy="median")
        z = imputer.fit_transform(x[:, columns])
        return cls(columns, imputer, StandardScaler().fit(z))

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        if np.isinf(x).any():
            raise ValueError("Infinite input feature")
        z = self.scaler.transform(self.imputer.transform(x[:, self.columns]))
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite standardized feature")
        return z


def control_training(frame, labels, names):
    if not frame.index.equals(labels.index):
        raise ValueError("Training keys or order mismatch")
    if not set(labels.unique()) <= {0, 1} or not labels.eq(0).any():
        raise ValueError("Missing controls or invalid training labels")
    return frame.loc[labels.eq(0), names].to_numpy(dtype=float)


@dataclass
class Detector:
    name: str
    estimator: object

    def score(self, x):
        if self.name == "pca_reconstruction":
            diff = x - self.estimator.inverse_transform(self.estimator.transform(x))
            score = np.mean(np.square(diff), axis=1)
        else:
            score = -self.estimator.score_samples(x)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite anomaly score")
        return score


def fit_detector(name, parameter, x):
    """All detectors consume controls only; larger scores mean more anomalous."""
    n, d = x.shape
    if n < 3:
        raise NotApplicable("Fewer than three control observations")
    if name == "isolation_forest":
        estimator = IsolationForest(n_estimators=100, max_samples=min(n, parameter),
                                    random_state=SEED, n_jobs=1)
    elif name == "local_outlier_factor":
        if n <= parameter:
            raise NotApplicable("Control sample too small for fixed neighbor count")
        estimator = LocalOutlierFactor(n_neighbors=parameter, novelty=True, n_jobs=1)
    elif name == "one_class_svm":
        estimator = OneClassSVM(kernel="rbf", gamma="scale", nu=parameter)
    elif name == "elliptic_envelope":
        rank = np.linalg.matrix_rank(x - x.mean(axis=0))
        if rank < d or n <= d + 1:
            raise NotApplicable(f"Singular or underdetermined covariance: rank={rank}, d={d}, n={n}")
        estimator = EllipticEnvelope(contamination=parameter, random_state=SEED)
    elif name == "pca_reconstruction":
        rank = np.linalg.matrix_rank(x - x.mean(axis=0))
        if not rank or d < 2:
            raise NotApplicable(f"No nontrivial PCA subspace: rank={rank}, d={d}")
        # Fit variance-based PCA on controls, with a genuinely reduced ambient subspace.
        fitted = PCA(n_components=parameter, svd_solver="full").fit(x)
        estimator = PCA(n_components=min(fitted.n_components_, d - 1, rank),
                        svd_solver="full")
    else:
        raise ValueError(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(x)
    if name == "elliptic_envelope" and np.linalg.matrix_rank(estimator.covariance_) < d:
        raise NotApplicable("Robust covariance is singular after fitting")
    return Detector(name, estimator), [str(w.message) for w in caught]
