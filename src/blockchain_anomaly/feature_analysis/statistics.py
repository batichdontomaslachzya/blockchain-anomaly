"""Standard descriptive and exploratory statistics; missing is never zero."""
import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mutual_info_score


def numeric(series):
    return pd.to_numeric(series, errors="raise").astype("float64")


def describe(series):
    x = numeric(series).to_numpy()
    valid = x[np.isfinite(x)]
    result = dict(rows=len(x), available=len(valid), missing=int(np.isnan(x).sum()),
                  infinity=int(np.isinf(x).sum()))
    result["coverage"] = len(valid)/len(x) if len(x) else None
    if not len(valid):
        return dict(result, distinct=0, constant=False, almost_constant=False)
    # Count distinct raw values (including exact Decimal values).
    counts = series.dropna().value_counts()
    q = np.quantile(valid, [.01, .05, .25, .5, .75, .95, .99])
    return dict(result, distinct=len(counts), constant=len(counts)==1,
                almost_constant=bool(counts.iloc[0]/len(valid)>=.99),
                dominant_fraction=float(counts.iloc[0]/len(valid)),
                minimum=float(valid.min()), maximum=float(valid.max()),
                mean=float(valid.mean()), median=float(q[3]),
                std=float(valid.std(ddof=1)) if len(valid)>1 else None,
                mad=float(stats.median_abs_deviation(valid)),
                iqr=float(q[4]-q[2]), q01=float(q[0]), q05=float(q[1]),
                q25=float(q[2]), q75=float(q[4]), q95=float(q[5]), q99=float(q[6]))


def pairwise(a, b):
    mask = a.notna() & b.notna()
    x, y = numeric(a[mask]), numeric(b[mask])
    n = len(x)
    if n < 3 or x.nunique()<2 or y.nunique()<2:
        return dict(n=n, spearman=None, pearson=None)
    # Pearson only for linear association; not a normality/significance claim.
    return dict(n=n, spearman=float(stats.spearmanr(x,y).statistic),
                pearson=float(stats.pearsonr(x,y).statistic))


def effect(x, y):
    """U for positive x, delta=P(x>y)-P(x<y); nominal p ignores clustering."""
    x = numeric(x).dropna().to_numpy()
    y = numeric(y).dropna().to_numpy()
    result = dict(n_positive=len(x), n_control=len(y))
    if not len(x) or not len(y):
        return result
    u = stats.mannwhitneyu(x,y,alternative="two-sided",method="asymptotic")
    pooled = np.concatenate([x,y])
    unique = np.unique(pooled)
    if len(unique) <= 20:
        # Preserve rare observed discrete values, including binary/count features.
        discretized = np.searchsorted(unique, pooled)
    else:
        bins = np.unique(np.quantile(pooled, np.linspace(.1,.9,9)))
        bins = bins[bins < unique[-1]]
        # Include the minimum cut if repeated: separate a large atom at zero.
        discretized = np.searchsorted(bins, pooled, side="left")
    contingency = np.zeros((2, int(discretized.max())+1), dtype=np.int64)
    np.add.at(contingency, (np.r_[np.ones(len(x),dtype=int),np.zeros(len(y),dtype=int)],
                          discretized), 1)
    mi = mutual_info_score(None,None,contingency=contingency)
    return dict(result, u=float(u.statistic), cliff_delta=float(2*u.statistic/(len(x)*len(y))-1),
                nominal_p=float(u.pvalue), mutual_information_nats=float(mi),
                positive_median=float(np.median(x)), control_median=float(np.median(y)),
                positive_q25=float(np.quantile(x,.25)), positive_q75=float(np.quantile(x,.75)),
                control_q25=float(np.quantile(y,.25)), control_q75=float(np.quantile(y,.75)))


def bh(values):
    """Benjamini-Hochberg adjusted nominal p-values, within each analysis family."""
    p = np.asarray(values, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid], kind="stable")]
    m = len(order)
    if m:
        out[order] = np.minimum(1, np.minimum.accumulate(
            (p[order]*m/np.arange(1,m+1))[::-1])[::-1])
    return out


def domain(a,b):
    x,y = numeric(a).dropna(),numeric(b).dropna()
    out = dict(n_real=len(x),n_synthetic=len(y))
    if not len(x) or not len(y):
        return out
    vx = x.var(ddof=1) if len(x)>1 else np.nan
    vy = y.var(ddof=1) if len(y)>1 else np.nan
    scale = np.sqrt((vx+vy)/2)
    return dict(out, ks=float(stats.ks_2samp(x,y).statistic),
                standardized_difference=float((x.mean()-y.mean())/scale)
                if np.isfinite(scale) and scale>0 else None,
                real_q25=float(x.quantile(.25)), real_median=float(x.median()),
                real_q75=float(x.quantile(.75)), synthetic_q25=float(y.quantile(.25)),
                synthetic_median=float(y.median()), synthetic_q75=float(y.quantile(.75)))


def robustness(a,b):
    assert a.index.equals(b.index)
    mask = a.notna() & b.notna()
    x,y = numeric(a[mask]),numeric(b[mask])
    # Compare exact atomic amounts before float conversion.
    equal = a[mask].eq(b[mask])
    delta = numeric((b[mask]-a[mask]).abs()) if mask.any() else x
    denom = x.abs()>0
    return dict(retained=len(a), full_available=int(a.notna().sum()),
                masked_available=int(b.notna().sum()), paired=len(x),
                availability_change=(b.notna().sum()-a.notna().sum())/len(a) if len(a) else None,
                mean_absolute_change=float(delta.mean()) if len(x) else None,
                median_absolute_change=float(delta.median()) if len(x) else None,
                relative_denominator_count=int(denom.sum()),
                median_relative_change=float((delta[denom]/x[denom].abs()).median())
                if denom.any() else None,
                unchanged_fraction=float(equal.mean()) if len(x) else None,
                rank_spearman=pairwise(a,b)["spearman"])
