import numpy as np
import pandas as pd
import pytest

from blockchain_anomaly.anomaly_detection.detectors import (
    GRID, NotApplicable, Preprocessor, control_training, fit_detector,
)


def test_preprocessing_is_control_only_and_frozen():
    f = pd.DataFrame({"a": [1., 3., 1000.], "b": [np.nan, np.nan, 7.]})
    y = pd.Series([0, 0, 1])
    prep = Preprocessor.fit(control_training(f, y, ["a", "b"]))
    assert prep.columns.tolist() == [True, False]
    assert prep.scaler.mean_.tolist() == [2.]
    np.testing.assert_allclose(prep.transform([[5., 1.]]), [[3.]])
    assert prep.scaler.mean_.tolist() == [2.]


def test_singular_covariance_and_degenerate_pca():
    x = np.ones((40, 3))
    for name in ("elliptic_envelope", "pca_reconstruction"):
        with pytest.raises(NotApplicable):
            fit_detector(name, GRID[name][0], x)
    with pytest.raises(NotApplicable):
        fit_detector("local_outlier_factor", 20, x[:10])


@pytest.mark.parametrize("name", list(GRID))
def test_detectors_score_remote_outlier(name):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(150, 3))
    d, _ = fit_detector(name, GRID[name][0], x)
    if name == "pca_reconstruction":
        # Offset orthogonally to learned principal directions.
        test = np.vstack([d.estimator.mean_, d.estimator.mean_ +
                          30 * np.linalg.svd(d.estimator.components_, full_matrices=True)[2][-1]])
    else:
        test = np.array([[0., 0., 0.], [20., 20., 20.]])
    score = d.score(test)
    assert np.isfinite(score).all() and score[1] > score[0]
