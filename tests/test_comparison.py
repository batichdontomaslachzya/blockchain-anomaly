"""Frozen comparison utilities never equate cohorts merely by their size."""
import pandas as pd
import pytest
from blockchain_anomaly.comparison import keys, cohort_checks, selected


def test_exact_membership_not_just_counts():
    frame = pd.DataFrame(dict(domain=['real']*2, split=['test']*2,
                              tx_id=['a','b'], label=[0,1]))
    reference = {('real','test'): keys(frame)}
    assert cohort_checks(frame, ['domain','split'], reference)[0]['exact_match']
    other = frame.assign(tx_id=['c','b'])
    row = cohort_checks(other, ['domain','split'], reference)[0]
    assert not row['exact_match'] and row['missing'] == row['extra'] == 1
    assert not cohort_checks(frame.assign(label=[1,0]), ['domain','split'], reference)[0]['exact_match']


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        keys(pd.DataFrame(dict(tx_id=['a','a'], label=[0,1])))


def test_selection_uses_prespecified_config_not_test_maximum():
    metrics = pd.DataFrame(dict(model=['a','b'], split=['test','test'], average_precision=[.2,.9]))
    result = selected(metrics, pd.DataFrame(dict(model=['a'])), ['model'])
    assert result.model.tolist() == ['a']
