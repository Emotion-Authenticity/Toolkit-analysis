# Subject-level inference. No extraction dependencies and no frame-level tests.
import hashlib
from itertools import product
import numpy as np
import pandas as pd


def rng_for(seed, *keys):
    digest = hashlib.sha256(repr((seed, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def adjust(pvalues, method='bh'):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    n = len(order)
    if method == 'bh':
        values = np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1]
    elif method == 'holm':
        values = np.maximum.accumulate(p[order]*(n-np.arange(n)))
    else:
        raise ValueError(method)
    out[order] = np.minimum(1, values)
    return out


def paired_summary(genuine, posed, cfg, *keys):
    g, p = np.asarray(genuine, float), np.asarray(posed, float)
    finite = np.isfinite(g) & np.isfinite(p)
    g, p = g[finite], p[finite]
    d = p-g
    n = len(d)
    result = dict(n_pairs=n, difference_direction='posed_minus_genuine')
    for label, a in [('genuine',g),('posed',p)]:
        result.update({f'{label}_mean':np.mean(a) if n else np.nan,
                       f'{label}_median':np.median(a) if n else np.nan,
                       f'{label}_sd':np.std(a,ddof=1) if n>1 else np.nan})
    result.update(mean_difference=np.mean(d) if n else np.nan,
                  positive_percent=100*np.mean(d>0) if n else np.nan,
                  negative_percent=100*np.mean(d<0) if n else np.nan,
                  tie_percent=100*np.mean(d==0) if n else np.nan)
    if n<2:
        result.update(p_value=np.nan,ci_low=np.nan,ci_high=np.nan,cohen_dz=np.nan,status='fewer_than_two_pairs')
        return result
    rng = rng_for(cfg['seed'],*keys)
    obs = abs(d.mean())
    exceed = 0
    for start in range(0,cfg['permutations'],1000):
        k=min(1000,cfg['permutations']-start)
        null=(rng.choice([-1,1],size=(k,n))*d).mean(axis=1)
        exceed+=int(np.sum(np.abs(null)>=obs-1e-14))
    boot=np.mean(d[rng.integers(0,n,size=(cfg['bootstrap_resamples'],n))],axis=1)
    low,high=np.quantile(boot,[.025,.975])
    sd=d.std(ddof=1)
    result.update(p_value=(exceed+1)/(cfg['permutations']+1),ci_low=low,ci_high=high,
                  cohen_dz=d.mean()/sd if sd>0 else np.nan,status='ok')
    return result


def feature_tests(features, cfg, experiment, feature):
    subset=features[features.feature.eq(feature)&features.eligible]
    rows=[]
    group=['scenario','toolkit','emotion','au']
    modality=features.modality.iloc[0]
    tools=cfg['toolkits'] if modality=='occurrence' else cfg['intensity_toolkits']
    for key in product(sorted(features.scenario.unique()),tools,cfg['emotions'],cfg[modality+'_aus']):
        d=subset
        for column,value in zip(group,key):d=d[d[column].eq(value)]
        pair=d.pivot(index='subject',columns='authenticity',values='value')
        row=dict(zip(group,key));row.update(experiment=experiment,feature=feature)
        row.update(paired_summary(pair.get('genuine',pd.Series(dtype=float)),pair.get('posed',pd.Series(dtype=float)),cfg,experiment,feature,*key))
        rows.append(row)
    return pd.DataFrame(rows)
