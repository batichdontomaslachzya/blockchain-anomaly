import numpy as np
import pandas as pd
import pytest

from blockchain_anomaly.models.benchmark import (
    matrix, choose_threshold, scores, fit_model, validate_splits, model_factories
)


def test_missingness_is_only_availability():
    frame = pd.DataFrame({"a": [1., 9., None], "b": [None, 0., 2.]})
    np.testing.assert_array_equal(matrix(frame, ["a", "b"], True),
                                  [[0, 1], [0, 0], [1, 0]])
    np.testing.assert_array_equal(matrix(frame * 100, ["a", "b"], True),
                                  matrix(frame, ["a", "b"], True))


def test_threshold_and_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([.1, .2, .7, .8])
    threshold = choose_threshold(y, p)
    assert threshold == pytest.approx(.7)
    result = scores(y, p, threshold)
    assert result["average_precision"] == result["roc_auc"] == result["f1"] == 1
    assert result["mcc"] == 1
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (2, 0, 0, 2)
    assert result["brier"] == pytest.approx(np.mean((y-p)**2))


def test_train_only_imputer():
    x = np.array([[0., 1.], [2., np.nan], [4., 3.], [6., 4.]])
    y = np.array([0, 0, 1, 1])
    model, status = fit_model("logistic_regression", model_factories()["logistic_regression"], x, y)
    assert status == "trained"
    assert model.named_steps["imputer"].statistics_[0] == 3
    model.predict_proba(np.array([[999., np.nan]]))
    assert model.named_steps["imputer"].statistics_[0] == 3


def test_constant_prior_explicit():
    x = np.ones((4, 2))
    model, status = fit_model("random_forest", model_factories()["random_forest"],
                              x, np.array([0, 0, 0, 1]))
    assert status == "constant_prior"
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], .25)


def test_split_overlap_rejected():
    splits = {k: pd.Series([0, 1], index=[k+"0", k+"1"])
              for k in ("train", "validation", "test")}
    validate_splits(splits)
    splits["test"] = splits["train"]
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(splits)
