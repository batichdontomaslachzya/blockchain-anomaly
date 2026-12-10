import numpy as np
import pandas as pd

from blockchain_anomaly.models.transferability import (
    collisions, common_names, comparison, duplicate_pairs, real_family, target_cohorts,
)


def test_collision_counts_include_missing_and_opposite_labels():
    frame = pd.DataFrame({'a': [1, 1, 1, 2, 2], 'b': [np.nan, np.nan, np.nan, 3, 3]})
    y = pd.Series([0, 1, 1, 0, 0])
    summary, members = collisions(frame, y)
    assert summary['mixed_vectors'] == 1
    assert summary['ambiguous_objects'] == 3
    assert summary['minimum_errors'] == 1
    assert len(members) == 3


def test_common_names_train_only_and_high_risk():
    a = pd.DataFrame({'a': [1, 2], 'b': [1, np.nan], 'c': [1, 2]})
    b = pd.DataFrame({'a': [2, 2], 'b': [1, 2], 'c': [1, 2]})
    assert common_names(['a', 'b', 'c'], [a, b], {'c'}) == ['a']


def test_distribution_missingness_separate():
    result = comparison(pd.Series([1, 2, np.nan]), pd.Series([1, 2, 2]))
    assert result['real_available'] == 2
    assert result['synthetic_available'] == 3
    assert np.isclose(result['ks'], 1/6)


def test_family_subset_does_not_relabel_other_positives():
    frame = pd.DataFrame({'a': [1, 2, 3, 4]}, index=list('abcd'))
    y = pd.Series([1, 0, 1, 0], index=frame.index)
    labels = pd.DataFrame({'family': ['AAT', 'control', 'ISA', 'control']}, index=frame.index)
    x, yy = real_family(frame, y, labels, 'AAT')
    assert x.index.tolist() == ['a', 'b', 'd']
    assert yy.tolist() == [1, 0, 0]
    assert target_cohorts('real', 'real') == ('all', 'AAT', 'ISA', 'STMT')
    assert target_cohorts('synthetic_ISA', 'real') == ('all', 'ISA')
    assert target_cohorts('real', 'synthetic_ISA') == ('all',)


def test_duplicate_pairs_use_nonconstant_exact_training_equality():
    a = pd.DataFrame({'b': [1, 2, 3], 'g': [1, 2, 3], 'c': [0, 0, 0], 'h': [0, 0, 0]})
    b = pd.DataFrame({'b': [1, 2, 3], 'g': [3, 2, 1], 'c': [0, 0, 0], 'h': [0, 0, 0]})
    domains = {'real': {'train': (b, None)}, 'synthetic_AAT': {'train': (a, None)}}
    pairs = duplicate_pairs(domains, ['b', 'c'], ['g', 'h'])
    assert pairs == [{'domain': 'synthetic_AAT', 'baseline': 'b', 'graph': 'g'}]
