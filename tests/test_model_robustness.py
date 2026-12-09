import numpy as np
import pandas as pd
import pytest
from blockchain_anomaly.models.robustness import ablation_sets, evaluate


def test_frozen_feature_groups():
    frozen = {'baseline': ['b'], 'combined': ['b', 's', 'c', 'h', 'f']}
    groups = {'b': 'baseline', 's': 'structural', 'c': 'connectivity',
              'h': 'heterogeneous', 'f': 'financial'}
    assert ablation_sets(frozen, groups) == {
        'baseline': ['b'], 'baseline_structural': ['b', 's'],
        'baseline_connectivity': ['b', 'c'], 'baseline_heterogeneous': ['b', 'h'],
        'combined': ['b', 's', 'c', 'h', 'f']}


def test_missing_objects_not_imputed_or_ranked():
    y = np.array([1, 0, 1, 0])
    p = np.array([.9, .1, np.nan, np.nan])
    r = evaluate(y, p, .5)
    assert r['coverage'] == .5 and r['positive_coverage'] == .5
    assert r['average_precision'] == 1 and r['recall'] == 1
    assert r['end_to_end_recall'] == .5 and r['missing_positives'] == 1
    assert r['missing_controls'] == 1 and r['end_to_end_f1'] == pytest.approx(2/3)


def test_empty_and_single_class_survivors():
    y = np.array([0, 1])
    assert np.isnan(evaluate(y, [np.nan, np.nan], .5)['average_precision'])
    r = evaluate(y, [np.nan, .8], .5)
    assert np.isnan(r['average_precision']) and r['recall'] == 1
    assert r['coverage'] == .5
