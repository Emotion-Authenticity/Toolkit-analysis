# Direct paired contrasts between toolkit authenticity effects.
# Added at the user's matrix-comparison request after the original results.
# Reads saved sequence features only; no extraction or classifier fitting.

from itertools import combinations,product
import json
from pathlib import Path
import numpy as np
import pandas as pd
from au_statistics import paired_summary,rng_for,adjust

HERE=Path(__file__).resolve().parent


def dz(values,axis=-1):
    values=np.asarray(values,float)
    mean=np.mean(values,axis=axis)
    sd=np.std(values,axis=axis,ddof=1)
    return np.divide(mean,sd,out=np.full_like(mean,np.nan,dtype=float),where=sd>0)


def standardized_contrasts(a,b,cfg,*keys):
    # Compare dz_b-dz_a and |dz_b|-|dz_a with paired resampling/swaps.
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape:raise ValueError('Unpaired toolkit difference vectors')
    valid=np.isfinite(a)&np.isfinite(b);a,b=a[valid],b[valid]
    n=len(a)
    da,db=(float(dz(a)),float(dz(b))) if n>=2 else (np.nan,np.nan)
    base=dict(n_pairs=n,toolkit_a_dz=da,toolkit_b_dz=db)
    names=['signed_delta_dz','absolute_delta_dz']
    if n<2 or not np.isfinite([da,db]).all():
        return [dict(base,estimand=name,estimate=np.nan,ci_low=np.nan,ci_high=np.nan,p_value=np.nan,
                     status='fewer_than_two_pairs' if n<2 else 'undefined_toolkit_dz_zero_difference_variance') for name in names]
    rng=rng_for(cfg['seed'],'between_standardized',*keys)
    idx=rng.integers(0,n,size=(cfg['bootstrap_resamples'],n))
    ba,bb=dz(a[idx],axis=1),dz(b[idx],axis=1)
    null_signed=[];null_absolute=[]
    for start in range(0,cfg['permutations'],1000):
        count=min(1000,cfg['permutations']-start)
        swap=rng.integers(0,2,size=(count,n)).astype(bool)
        pa=dz(np.where(swap,b,a),axis=1);pb=dz(np.where(swap,a,b),axis=1)
        null_signed.extend(pb-pa);null_absolute.extend(np.abs(pb)-np.abs(pa))
    rows=[]
    for name,obs,bs,null in [
        ('signed_delta_dz',db-da,bb-ba,np.asarray(null_signed)),
        ('absolute_delta_dz',abs(db)-abs(da),np.abs(bb)-np.abs(ba),np.asarray(null_absolute))]:
        finite_bs=np.isfinite(bs);finite_null=np.isfinite(null)
        # Do not silently assign zero to undefined standardized effects.
        low,high=np.quantile(bs,[.025,.975]) if finite_bs.all() else (np.nan,np.nan)
        p=(1+np.sum(np.abs(null)>=abs(obs)-1e-14))/(cfg['permutations']+1) if finite_null.all() else np.nan
        status='ok' if finite_bs.all() and finite_null.all() else 'undefined_standardized_effect_in_resamples'
        rows.append(dict(base,estimand=name,estimate=obs,ci_low=low,ci_high=high,p_value=p,status=status,
            valid_bootstrap_resamples=int(finite_bs.sum()),valid_permutations=int(finite_null.sum()),
            inference='paired_subject_bootstrap_and_within_subject_toolkit_swap'))
    return rows


def load_saved_features():
    names=['occurrence_features.csv','intensity_features.csv','ordered_frame_features.csv']
    tables=[]
    for name in names:
        d=pd.read_csv(HERE/name,dtype={'subject':str})
        if not d.empty:tables.append(d)
    f=pd.concat(tables,ignore_index=True)
    if f.duplicated(['subject','emotion','authenticity','toolkit','scenario','modality','au','feature']).any():
        raise ValueError('Duplicate saved sequence features')
    return f


def direct_tests(features,cfg):
    plan=[('occurrence_effect','occurrence','aggregate'),
          ('occurrence_progression','occurrence','middle_prominence'),
          ('intensity_standardized_effect','intensity','aggregate'),
          ('intensity_standardized_progression','intensity','middle_prominence')]
    rows=[];audit=[]
    for family,modality,feature in plan:
        tools=cfg['toolkits'] if modality=='occurrence' else cfg['intensity_toolkits']
        block=features[features.modality.eq(modality)&features.feature.eq(feature)]
        for scenario,(ta,tb),emotion,au in product(sorted(block.scenario.unique()),combinations(tools,2),cfg['emotions'],cfg[modality+'_aus']):
            d=block[block.scenario.eq(scenario)&block.toolkit.isin([ta,tb])&block.emotion.eq(emotion)&block.au.eq(au)&block.eligible]
            pivot=d.pivot(index='subject',columns=['toolkit','authenticity'],values='value')
            cols=pd.MultiIndex.from_product([[ta,tb],['genuine','posed']])
            complete=pivot.reindex(columns=cols).dropna()
            audit.append(dict(family=family,scenario=scenario,toolkit_a=ta,toolkit_b=tb,emotion=emotion,au=au,
                              n_matched_subjects=len(complete),n_unmatched_subjects=len(pivot)-len(complete)))
            base=dict(family=family,scenario=scenario,modality=modality,feature=feature,
                      toolkit_a=ta,toolkit_b=tb,emotion=emotion,au=au,
                      effect_direction='toolkit_b_minus_toolkit_a_of_posed_minus_genuine',
                      added_after_original_results=True)
            a=(complete[(ta,'posed')]-complete[(ta,'genuine')]).to_numpy()
            b=(complete[(tb,'posed')]-complete[(tb,'genuine')]).to_numpy()
            if modality=='occurrence':
                stats=paired_summary(a,b,cfg,'matrix',family,scenario,ta,tb,emotion,au)
                row=dict(base,n_pairs=stats['n_pairs'],estimand='difference_in_differences',
                    estimate=stats['mean_difference'],ci_low=stats['ci_low'],ci_high=stats['ci_high'],
                    p_value=stats['p_value'],contrast_dz=stats['cohen_dz'],
                    toolkit_a_mean_effect=float(a.mean()) if len(a) else np.nan,
                    toolkit_b_mean_effect=float(b.mean()) if len(b) else np.nan,
                    toolkit_a_dz=float(dz(a)) if len(a)>1 else np.nan,
                    toolkit_b_dz=float(dz(b)) if len(b)>1 else np.nan,
                    positive_percent=stats['positive_percent'],negative_percent=stats['negative_percent'],tie_percent=stats['tie_percent'],
                    status=stats['status'],inference='subject_sign_flip_of_difference_in_differences')
                rows.append(row)
            else:
                rows.extend(dict(base,**r) for r in standardized_contrasts(a,b,cfg,family,scenario,ta,tb,emotion,au))
    results=pd.DataFrame(rows)
    results['p_fdr']=np.nan
    # Four new families, with sensitivities corrected separately. Both signed
    # and absolute standardized contrasts are included in each intensity family.
    for _,idx in results.groupby(['family','scenario']).groups.items():
        results.loc[idx,'p_fdr']=adjust(results.loc[idx,'p_value'])
    results['q_value']=results.p_fdr;results['significant_fdr']=results.p_fdr.lt(.05)
    return results,pd.DataFrame(audit)


def matrix_coverage(results):
    rows=[]
    tools=['openface_2.2','openface_3.0','py-feat','libreface']
    for ta,tb in combinations(tools,2):
        d=results[results.scenario.eq('primary')&(((results.toolkit_a==ta)&(results.toolkit_b==tb))|((results.toolkit_a==tb)&(results.toolkit_b==ta)))]
        rows.append(dict(toolkit_a=ta,toolkit_b=tb,
            occurrence_effect_tests=int(d.family.eq('occurrence_effect').sum()),
            occurrence_progression_tests=int(d.family.eq('occurrence_progression').sum()),
            standardized_intensity_effect_tests=int((d.family.eq('intensity_standardized_effect')&d.estimand.eq('signed_delta_dz')).sum()),
            standardized_intensity_progression_tests=int((d.family.eq('intensity_standardized_progression')&d.estimand.eq('signed_delta_dz')).sum()),
            classification_comparisons='completed_in_classification_comparisons.csv'))
    return pd.DataFrame(rows)


def report_section(results):
    from au_reporting import md_table
    primary=results[results.scenario.eq('primary')]
    summary=primary.groupby(['family','estimand'],as_index=False).agg(
        tests=('p_value','size'),defined_tests=('p_value','count'),significant_fdr=('significant_fdr','sum'))
    text=['## Direct between-toolkit comparisons: matrix extension',
        'These analyses were added at the user’s request after the original four experiments were inspected. They are supplemental extensions, not retrospectively preregistered tests. No extraction models or classifiers were rerun.',
        'For each subject, emotion and AU, define D_t = posed_t − genuine_t. Occurrence tests compare D_b − D_a using 10,000 two-sided subject-level sign flips and 2,000 paired-subject bootstrap resamples. The same four-toolkit complete-pair cohort is retained. A positive contrast means a more positive posed-minus-genuine effect in toolkit b; it does not automatically mean stronger discrimination.',
        'Intensity aggregate and middle-prominence comparisons use Δdz = dz_b − dz_a. Bootstrap samples resample the same subjects in both tools and recompute each dz denominator. Permutation tests swap the two toolkit-specific difference values within each subject and recompute dz. This tests the stronger null of within-subject toolkit exchangeability; it is not a distribution-free test of equality of standardized effects alone. Δ|dz| is additionally reported to compare effect magnitude regardless of direction. Positive Δ|dz| means a larger observed standardized effect magnitude for toolkit b, without establishing true AU accuracy.',
        'BH-FDR is applied separately across each of four new modality/feature families and separately by sensitivity scenario. Occurrence families have 180 primary tests each (six toolkit pairs × five AUs × six emotions). Each intensity family has 144 primary contrasts: 72 signed and 72 absolute standardized-effect comparisons, adjusted jointly. Undefined standardized effects and resamples are explicitly recorded; no undefined result is replaced by zero.',
        md_table(summary),
        'Complete results: [between_toolkit_tests.csv](between_toolkit_tests.csv). Matrix coverage: [comparison_matrix_coverage.csv](comparison_matrix_coverage.csv). Pair audit: [between_toolkit_pair_audit.csv](between_toolkit_pair_audit.csv). Classification AUC and ΔAUC inference remains in [classification_comparisons.csv](classification_comparisons.csv).',
        'These direct tests compare toolkit authenticity effects. A significant effect within one toolkit and a nonsignificant effect within another is not itself evidence of a between-toolkit difference.']
    return '\n\n'.join(text)+'\n'


def matrix_document(coverage):
    tools=['openface_2.2','openface_3.0','py-feat','libreface']
    lines=['# Completed statistical comparison matrix','',
        'Within-toolkit tests are in the Experiment 1–3 tables. Direct between-toolkit tests are in `between_toolkit_tests.csv`. AUC comparisons are in `classification_comparisons.csv`. Off-diagonal cells are symmetric references to the same paired tests, not duplicate analyses.','',
        '| Toolkit | '+' | '.join(tools)+' |',
        '| --- | '+' | '.join(['---']*4)+' |']
    for a in tools:
        cells=[]
        for b in tools:
            if a==b:
                cells.append('Occurrence paired tests + progression; dz, CIs, BH-FDR; AUC and ΔAUC'+('; intensity + intensity progression' if a in ['openface_2.2','libreface'] else ''))
            else:
                cell='30 occurrence-effect + 30 occurrence-progression tests; paired AUC comparisons'
                if {a,b}=={'openface_2.2','libreface'}:
                    cell+='; 72 signed standardized intensity + 72 intensity-progression tests (plus absolute-effect contrasts)'
                cells.append(cell)
        lines.append('| '+a+' | '+' | '.join(cells)+' |')
    (HERE/'comparison_matrix.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def figures(results):
    import matplotlib.pyplot as plt
    from au_reporting import savefig
    primary=results[results.scenario.eq('primary')]
    emotion_order=json.loads((HERE/'analysis_config.json').read_text())['emotions']
    for (family,estimand),d in primary.groupby(['family','estimand']):
        pairs=list(d.groupby(['toolkit_a','toolkit_b']))
        ncols=min(3,len(pairs));nrows=(len(pairs)+ncols-1)//ncols
        fig,axes=plt.subplots(nrows,ncols,figsize=(6*ncols,4*nrows if len(pairs)>1 else 6),squeeze=False)
        finite=d.estimate[np.isfinite(d.estimate)]
        bound=max(float(finite.abs().max()),.001) if len(finite) else 1.
        for ax,((ta,tb),block) in zip(axes.flat,pairs):
            values=block.pivot(index='au',columns='emotion',values='estimate').reindex(columns=emotion_order)
            q=block.pivot(index='au',columns='emotion',values='p_fdr').reindex(index=values.index,columns=values.columns)
            im=ax.imshow(values,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
            ax.set_title(f'{tb} − {ta}');ax.set_xticks(range(len(values.columns)),values.columns,rotation=30,ha='right')
            ax.set_yticks(range(len(values)),values.index)
            for i,j in zip(*np.where(q.to_numpy()<.05)):ax.text(j,i,'*',ha='center',va='center',color='black')
        for ax in list(axes.flat)[len(pairs):]:ax.set_visible(False)
        fig.suptitle(f'{family.replace("_"," ")}: {estimand.replace("_"," ")}\n* BH-FDR < 0.05')
        fig.colorbar(im,ax=list(axes.flat),label='Signed contrast: toolkit b − toolkit a')
        savefig(fig,f'between_toolkit_{family}_{estimand}')


def main():
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    results,audit=direct_tests(load_saved_features(),cfg)
    results.to_csv(HERE/'between_toolkit_tests.csv',index=False)
    audit.to_csv(HERE/'between_toolkit_pair_audit.csv',index=False)
    matrix_coverage(results).to_csv(HERE/'comparison_matrix_coverage.csv',index=False)
    matrix_document(matrix_coverage(results))
    for family,d in results.groupby('family'):
        d.to_csv(HERE/f'between_toolkit_{family}.csv',index=False)
    section=report_section(results)
    (HERE/'between_toolkit_report.md').write_text(section,encoding='utf-8')
    report=HERE/'results_report.md'
    if report.exists():
        existing=report.read_text(encoding='utf-8').split('## Direct between-toolkit comparisons: matrix extension')[0].rstrip()
        existing=existing.replace('Primary decisions were fixed in `analysis_config.json` before statistical outcomes.',
            'The original four-experiment decisions preceded the initial statistical outcomes; the matrix extension was requested afterward and is documented separately below.')
        report.write_text(existing+'\n\n'+section,encoding='utf-8')
    expected={'occurrence_effect':180,'occurrence_progression':180,'intensity_standardized_effect':144,'intensity_standardized_progression':144}
    actual=results[results.scenario.eq('primary')].groupby('family').size().to_dict()
    if actual!=expected:raise ValueError(f'Unexpected primary test counts: {actual}')
    if audit.n_unmatched_subjects.ne(0).any():raise ValueError('Unequal paired toolkit cohorts; inspect pair audit')
    for _,d in results.groupby(['family','scenario']):
        np.testing.assert_allclose(d.p_fdr,adjust(d.p_value),equal_nan=True)
    figures(results)
    summary=dict(status='complete',primary_test_counts=actual,total_tests=len(results),
        undefined_tests=int(results.p_value.isna().sum()),unmatched_toolkit_cohorts=0)
    (HERE/'between_toolkit_status.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
