from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from blockchain_anomaly.feature_analysis.statistics import (
    bh, describe, domain, effect, pairwise, robustness)
from blockchain_anomaly.feature_analysis.sets import exact


def test_descriptive_constant_and_missing():
    q=describe(pd.Series([1.,2.,3.,np.nan]))
    assert q["available"]==3 and q["missing"]==1
    assert q["median"]==2 and q["mad"]==1 and q["iqr"]==1
    assert q["std"]==pytest.approx(1)
    assert not q["constant"]
    assert describe(pd.Series([3,3,None]))["constant"]
    assert describe(pd.Series([None,None]))["distinct"]==0


def test_rank_effect_and_mutual_information():
    r=effect(pd.Series([3,4]),pd.Series([1,2]))
    assert r["u"]==4 and r["cliff_delta"]==1
    assert r["mutual_information_nats"]==pytest.approx(np.log(2))
    t=effect(pd.Series([1,2]),pd.Series([1,2]))
    assert t["u"]==2 and t["cliff_delta"]==0
    assert t["mutual_information_nats"]==pytest.approx(0)
    # Rare binary value must not be erased by tied quantile cutpoints.
    r=effect(pd.Series([0]*100+[1]),pd.Series([0]*101))
    assert r["mutual_information_nats"]>0
    assert "u" not in effect(pd.Series([None]),pd.Series([1]))


def test_bh_known_example():
    q=bh([.01,.04,.03,.002,np.nan])
    assert q[:4]==pytest.approx([.02,.04,.04,.008])
    assert np.isnan(q[4])


def test_pairwise_and_domain():
    r=pairwise(pd.Series([1,2,3,None]),pd.Series([3,2,1,7]))
    assert r["n"]==3
    assert r["spearman"]==pytest.approx(-1)
    assert r["pearson"]==pytest.approx(-1)
    assert pairwise(pd.Series([1,1,1]),pd.Series([1,2,3]))["spearman"] is None
    d=domain(pd.Series([1,2]),pd.Series([3,4]))
    assert d["ks"]==1


def test_robustness_and_exact_decimal():
    a=pd.Series([Decimal("9009999999997000"),Decimal(0),None,Decimal(4)],
                index=list("abcd"),dtype=object)
    b=pd.Series([Decimal("9009999999997001"),Decimal(2),Decimal(1),None],
                index=list("abcd"),dtype=object)
    r=robustness(a,b)
    assert r["retained"]==4 and r["paired"]==2
    assert r["unchanged_fraction"]==0
    assert r["mean_absolute_change"]==1.5
    assert r["relative_denominator_count"]==1
    assert exact(a,b)==dict(paired=2,mismatches=2,missing_disagreements=2)
    with pytest.raises(AssertionError):
        robustness(a,b.iloc[::-1])


def test_technical_and_undefined_nulls():
    from blockchain_anomaly.feature_analysis.validation import null_reasons
    frame=pd.DataFrame({"fin_native_event_count":[0,1,1,1],
        "fin_native_unknown_count":[0,1,0,0],"fin_native_volume_atoms":[None,None,0,5],
        "fin_native_amount_entropy":[None,None,None,0]})
    catalog={n:{"group":"financial","table":"transaction","applicability":"both"}
             for n in frame}
    rows={r["feature"]:r for r in null_reasons(frame,set(),catalog,True)}
    row=rows["fin_native_amount_entropy"]
    assert row["source_unavailable"]==row["mathematically_undefined"]==row["no_observed_layer"]==1
    assert row["residual_ambiguous"]==0
