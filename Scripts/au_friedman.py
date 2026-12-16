# Participant-blocked Friedman omnibus tests of toolkit authenticity effects.
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata,chi2,friedmanchisquare
from au_statistics import rng_for,adjust
from au_between_toolkits import load_saved_features
from au_data import HERE


# Rows are subjects, columns are toolkit posed-minus-genuine effects.
# The primary p-value is calibrated by shuffling toolkit labels independently
# within each subject. The conventional chi-square approximation is retained.   
def friedman_permutation(values,cfg,*keys):
    x=np.asarray(values,float)
    if x.ndim!=2 or x.shape[1]<3:raise ValueError('Friedman requires at least three paired toolkit columns')
    if not np.isfinite(x).all():raise ValueError('Pass complete participant blocks; do not impute missing effects')
    n,k=x.shape
    base=dict(n_subjects=n,n_toolkits=k)
    if n<2:return dict(base,statistic=np.nan,p_value=np.nan,p_chi_square=np.nan,kendall_w=np.nan,status='fewer_than_two_complete_subjects')
    ranks=rankdata(x,axis=1,method='average')
    ties=0
    for row in x:
        _,counts=np.unique(row,return_counts=True)
        ties+=int(np.sum(counts**3-counts))
    correction=1-ties/(n*(k**3-k))
    if correction<=1e-14:
        return dict(base,statistic=0.,p_value=1.,p_chi_square=1.,kendall_w=0.,
            tie_correction=0.,status='all_toolkit_effects_tied_within_each_subject',
            **{f'mean_rank_{j}':float(v) for j,v in enumerate(ranks.mean(axis=0))})
    def statistic(sums):
        raw=12*np.sum(sums**2,axis=-1)/(n*k*(k+1))-3*n*(k+1)
        return np.maximum(raw/correction,0.)
    observed=float(statistic(ranks.sum(axis=0)))
    reference=float(friedmanchisquare(*x.T).statistic)
    if not np.isclose(observed,reference,rtol=1e-10,atol=1e-10):raise ValueError('Friedman statistic disagrees with SciPy')
    rng=rng_for(cfg['seed'],'friedman',*keys);exceed=0
    for start in range(0,cfg['permutations'],500):
        b=min(500,cfg['permutations']-start)
        order=np.argsort(rng.random((b,n,k)),axis=2)
        shuffled=np.take_along_axis(np.broadcast_to(ranks,(b,n,k)),order,axis=2)
        null=statistic(shuffled.sum(axis=1))
        exceed+=int(np.sum(null>=observed-1e-12))
    return dict(base,statistic=observed,p_value=(exceed+1)/(cfg['permutations']+1),
        p_chi_square=float(chi2.sf(observed,k-1)),kendall_w=observed/(n*(k-1)),
        tie_correction=correction,status='ok',
        **{f'mean_rank_{j}':float(v) for j,v in enumerate(ranks.mean(axis=0))})


def omnibus_tests(features,cfg):
    tools=cfg['toolkits'];rows=[];audit=[]
    occurrence=features[features.modality.eq('occurrence')&features.feature.isin(['aggregate','middle_prominence','early_to_late'])]
    for feature,scenario,emotion,au in product(['aggregate','middle_prominence','early_to_late'],sorted(occurrence.scenario.unique()),cfg['emotions'],cfg['occurrence_aus']):
        d=occurrence[occurrence.feature.eq(feature)&occurrence.scenario.eq(scenario)&occurrence.emotion.eq(emotion)&occurrence.au.eq(au)&occurrence.eligible]
        wide=d.pivot(index='subject',columns=['toolkit','authenticity'],values='value')
        columns=pd.MultiIndex.from_product([tools,['genuine','posed']])
        complete=wide.reindex(columns=columns).dropna()
        effects=np.column_stack([(complete[(tool,'posed')]-complete[(tool,'genuine')]).to_numpy() for tool in tools])
        row=dict(feature=feature,scenario=scenario,emotion=emotion,au=au,
            family='friedman_'+feature,secondary=feature=='early_to_late',
            inference='within_subject_toolkit_label_permutation_of_friedman_statistic',
            effect_definition='posed_minus_genuine',added_after_original_results=True,
            **friedman_permutation(effects,cfg,feature,scenario,emotion,au))
        for j,tool in enumerate(tools):
            row['mean_rank_'+tool]=row.pop(f'mean_rank_{j}',np.nan)
        rows.append(row)
        audit.append(dict(feature=feature,scenario=scenario,emotion=emotion,au=au,
            n_complete_subjects=len(complete),n_incomplete_subjects=len(wide)-len(complete)))
    results=pd.DataFrame(rows);results['p_fdr']=np.nan
    for _,idx in results.groupby(['family','scenario']).groups.items():
        results.loc[idx,'p_fdr']=adjust(results.loc[idx,'p_value'])
    results['q_value']=results.p_fdr;results['significant_fdr']=results.p_fdr.lt(.05)
    return results,pd.DataFrame(audit)


def main():
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    results,audit=omnibus_tests(load_saved_features(),cfg)
    results.to_csv(HERE/'friedman_results.csv',index=False)
    audit.to_csv(HERE/'friedman_pair_audit.csv',index=False)
    summary=results.groupby(['feature','scenario'],as_index=False).agg(tests=('p_value','size'),significant_fdr=('significant_fdr','sum'))
    summary.to_csv(HERE/'tables'/'friedman_summary.csv',index=False)
    primary=results[results.scenario.eq('primary')]
    assert primary.groupby('feature').size().to_dict()=={'aggregate':30,'early_to_late':30,'middle_prominence':30}
    assert audit.n_incomplete_subjects.eq(0).all()
    print(summary.to_string(index=False),flush=True)
    return results


if __name__=='__main__':main()
