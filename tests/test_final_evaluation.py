import numpy as np
import pandas as pd

from blockchain_anomaly.models.final_evaluation import evaluate, group_summary, signer_cohort


def test_unseen_requires_all_signers_and_complete_observation():
    accounts = pd.DataFrame({
        "tx_id": ["train", "mixed", "mixed", "novel", "missing", "unsigned", "partial", "partial"],
        "account_id": ["a", "a", "b", "b", None, "c", "b", None],
        "signer": [True, True, True, True, True, False, True, True],
    })
    test = pd.Index(["mixed", "novel", "missing", "unsigned", "partial", "absent"])
    assert signer_cohort(test, accounts, pd.Index(["train"])).tolist() == ["novel"]


def test_group_control_count_and_single_class_metrics():
    frame = pd.DataFrame({"group": ["a", "a", "b"], "label": [0, 1, 1], "slot": [1, 2, 3]})
    summary = group_summary(frame)
    assert summary.controls.gt(0).sum() == 1
    result = evaluate(pd.Series([1, 1]), pd.Series([.9, .1]), .5)
    assert np.isnan(result["average_precision"]) and np.isnan(result["roc_auc"])
    assert result["tp"] == result["fn"] == 1
    assert result["recall"] == .5


def test_binary_metrics_use_fixed_threshold():
    result = evaluate(pd.Series([0, 1, 0, 1]), pd.Series([.1, .4, .6, .9]), .5)
    assert result["tp"] == result["fp"] == result["tn"] == result["fn"] == 1
    assert result["f1"] == .5
    assert result["threshold"] == .5
