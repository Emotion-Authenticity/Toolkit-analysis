# Reviewer robustness extensions using the original data and inference functions.
# Invoked through analysis/run.py. All new results stay in results_revision/.

import json
import hashlib
import shutil
import re
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from au_data import ROOT,HERE,audit,features,mapping
from au_statistics import feature_tests,adjust
from au_statistics import paired_summary,rng_for
from au_data import valid_mask,ID
from au_friedman import friedman_permutation
from au_between_toolkits import dz
from intensity_effect_comparison import joint_bootstrap_effects
from bootstrap_occurrence_effects import bootstrap_paired_effects

OUT=ROOT/'results_revision'

# Partition supplied positions BEFORE removing failed detections.
# For odd lengths numpy.array_split puts the extra frame in earlier portions.
# Thus last_half/last_third contain floor(n/2)/floor(n/3) supplied frames.
def window_positions(n,window):
    if window=='full':return np.arange(n)
    if window not in ['last_half','last_third']:raise ValueError(window)
    return np.array_split(np.arange(n),2 if window=='last_half' else 3)[-1]


def build_window_features(cfg,sequences,manifest,cache):
    maps=mapping(cfg);rows=[];coverage=[]
    paired=manifest.set_index('relative_folder').matched_pair_available.to_dict()
    for seq in sequences:
        rel=seq['relative_folder']
        for modality in ['occurrence','intensity']:
            tools=cfg['toolkits'] if modality=='occurrence' else cfg['intensity_toolkits']
            for window in ['full','last_half','last_third']:
                positions=window_positions(seq['n_original_frames'],window)
                eligible=bool(paired[rel])
                masks={}
                for tool in tools:
                    d=cache[(rel,tool)]
                    mm=maps[maps.toolkit.eq(tool)&maps.modality.eq(modality)&maps.confirmatory]
                    mask=valid_mask(d,mm.raw_column)[positions]
                    masks[tool]=mask
                    fraction=float(mask.mean()) if len(mask) else 0.
                    eligible=eligible and fraction>=cfg['minimum_valid_frame_coverage'] and mask.any()
                    coverage.append(dict(**{k:seq[k] for k in ID},toolkit=tool,modality=modality,window=window,
                        supplied_window_frames=len(positions),valid_window_frames=int(mask.sum()),coverage=fraction,
                        own_coverage_pass=bool(fraction>=cfg['minimum_valid_frame_coverage'] and mask.any())))
                for threshold in ([.5,.3,.7] if modality=='occurrence' and window=='full' else [.5]):
                    scenario='primary' if window=='full' and threshold==.5 else f'threshold_{threshold:.2f}' if window=='full' else window
                    for tool in tools:
                        d=cache[(rel,tool)];mask=masks[tool]
                        for au in cfg[modality+'_aus']:
                            raw=maps[maps.toolkit.eq(tool)&maps.modality.eq(modality)&maps.au.eq(au)].raw_column.item()
                            values=d[raw].to_numpy(float)[positions]
                            if modality=='occurrence' and tool in ['openface_3.0','py-feat']:
                                values=(values>=threshold).astype(float)
                            rows.append(dict(**{k:seq[k] for k in ID},toolkit=tool,modality=modality,window=window,
                                scenario=scenario,threshold=threshold if modality=='occurrence' else np.nan,
                                au=au,feature='aggregate',value=float(values[mask].mean()) if mask.any() else np.nan,
                                coverage=float(mask.mean()) if len(mask) else 0.,eligible=bool(eligible)))
                        if modality=='occurrence' and window=='full' and threshold==.5:
                            values=[]
                            for au in ['AU06','AU12']:
                                raw=maps[maps.toolkit.eq(tool)&maps.modality.eq(modality)&maps.au.eq(au)].raw_column.item()
                                x=d[raw].to_numpy(float)[positions]
                                values.append(x>=threshold if tool in ['openface_3.0','py-feat'] else x==1)
                            rows.append(dict(**{k:seq[k] for k in ID},toolkit=tool,modality=modality,window=window,
                                scenario='cooccurrence',threshold=.5,au='AU06_AND_AU12',feature='aggregate',
                                value=float((values[0]&values[1])[mask].mean()) if mask.any() else np.nan,
                                coverage=float(mask.mean()) if len(mask) else 0.,eligible=bool(eligible)))
    f=pd.DataFrame(rows)
    for _,idx in f.groupby(['modality','scenario','subject','emotion'],sort=False).groups.items():
        block=f.loc[idx]
        tools=cfg['toolkits'] if block.modality.iloc[0]=='occurrence' else cfg['intensity_toolkits']
        complete=len(block[['toolkit','authenticity']].drop_duplicates())==len(tools)*2
        f.loc[idx,'eligible']=bool(block.eligible.all() and complete)
    return f,pd.DataFrame(coverage)


def within_tests(f,cfg,modality):
    block=f[f.modality.eq(modality)&~f.scenario.eq('cooccurrence')]
    experiment='experiment_1_statistics' if modality=='occurrence' else 'experiment_2_statistics'
    rows=[]
    for (scenario,tool,emotion,au),d in block.groupby(['scenario','toolkit','emotion','au'],sort=False):
        pair=d[d.eligible].pivot(index='subject',columns='authenticity',values='value').dropna().sort_index()
        # Keep binary tools' permutation/bootstrap draws identical when only score
        # thresholds change. Their measurements and unadjusted inference are unchanged.
        seed_scenario='primary' if scenario.startswith('threshold_') and tool not in ['openface_3.0','py-feat'] else scenario
        keys=(experiment,'aggregate',seed_scenario,tool,emotion,au)
        g=pair.get('genuine',pd.Series(dtype=float));p=pair.get('posed',pd.Series(dtype=float))
        s=paired_summary(g,p,cfg,*keys)
        if len(pair)>=2:s.update(bootstrap_paired_effects(g,p,cfg,*keys))
        rows.append(dict(scenario=scenario,window=d.window.iloc[0],toolkit=tool,emotion=emotion,au=au,**s))
    result=pd.DataFrame(rows);result['q_pooled']=np.nan;result['q_per_toolkit']=np.nan
    expected=120 if modality=='occurrence' else 144
    for scenario,idx in result.groupby('scenario').groups.items():
        if len(idx)!=expected:raise ValueError(f'Incorrect FDR family: {scenario}/{len(idx)}')
        result.loc[idx,'q_pooled']=adjust(result.loc[idx,'p_value'])
    for _,idx in result.groupby(['scenario','toolkit']).groups.items():
        result.loc[idx,'q_per_toolkit']=adjust(result.loc[idx,'p_value'])
    result['significant_fdr']=result.q_pooled.lt(.05)
    return result


def complete_wide(f,scenario,modality,emotion,au,cfg):
    d=f[f.scenario.eq(scenario)&f.modality.eq(modality)&f.emotion.eq(emotion)&f.au.eq(au)&f.eligible]
    tools=cfg['toolkits'] if modality=='occurrence' else cfg['intensity_toolkits']
    return d.pivot(index='subject',columns=['toolkit','authenticity'],values='value').reindex(
        columns=pd.MultiIndex.from_product([tools,['genuine','posed']])).dropna().sort_index()


def bootstrap_mean_samples(d,cfg,*keys):
    d=np.asarray(d,float);n=len(d)
    if n<2:return np.full(cfg['bootstrap_resamples'],np.nan)
    rng=rng_for(cfg['seed'],*keys)
    for start in range(0,cfg['permutations'],1000):
        rng.choice([-1,1],size=(min(1000,cfg['permutations']-start),n))
    return d[rng.integers(0,n,size=(cfg['bootstrap_resamples'],n))].mean(axis=1)


def equivalence_flag(low,high,bound=.10):
    return bool(np.isfinite([low,high]).all() and low>-bound and high<bound)


def between_and_friedman(f,cfg):
    between=[];friedman=[]
    for scenario in ['primary','last_half','last_third']:
        window='full' if scenario=='primary' else scenario
        for emotion in cfg['emotions']:
            for au in cfg['occurrence_aus']:
                wide=complete_wide(f,scenario,'occurrence',emotion,au,cfg)
                effects={t:(wide[(t,'posed')]-wide[(t,'genuine')]).to_numpy() for t in cfg['toolkits']}
                fr=friedman_permutation(np.column_stack(list(effects.values())),cfg,'aggregate',scenario,emotion,au)
                friedman.append(dict(window=window,emotion=emotion,au=au,**fr))
                for ta,tb in combinations(cfg['toolkits'],2):
                    a,b=effects[ta],effects[tb]
                    keys=('matrix','occurrence_effect',scenario,ta,tb,emotion,au)
                    s=paired_summary(b,a,cfg,*keys)
                    # Generic paired_summary names its inputs genuine/posed;
                    # here inputs are toolkit effects, so remove those labels.
                    s={k:v for k,v in s.items() if not k.startswith(('genuine_','posed_'))}
                    s['difference_direction']='toolkit_a_effect_minus_toolkit_b_effect'
                    low,high=np.quantile(bootstrap_mean_samples(a-b,cfg,*keys),[.05,.95])
                    between.append(dict(window=window,emotion=emotion,au=au,toolkit_a=ta,toolkit_b=tb,
                        mean_effect_a=float(a.mean()) if len(a) else np.nan,mean_effect_b=float(b.mean()) if len(b) else np.nan,
                        **s,within_toolkit_effect_direction='posed_minus_genuine',ci90_low=low,ci90_high=high,equivalence_bound=.10,equivalent_90ci=equivalence_flag(low,high),
                        equivalence_method='90_percent_participant_percentile_bootstrap_CI_inclusion; alpha_0.05; no_parametric_TOST_p_value'))
    between=pd.DataFrame(between);friedman=pd.DataFrame(friedman)
    for table,size in [(between,180),(friedman,30)]:
        table['q_value']=np.nan
        for _,idx in table.groupby('window').groups.items():
            if len(idx)!=size:raise ValueError('Incorrect comparison family size')
            table.loc[idx,'q_value']=adjust(table.loc[idx,'p_value'])
    return between,friedman


def cooccurrence_tests(f,cfg):
    rows=[]
    for (tool,emotion),d in f[f.scenario.eq('cooccurrence')].groupby(['toolkit','emotion'],sort=False):
        pair=d[d.eligible].pivot(index='subject',columns='authenticity',values='value').dropna().sort_index()
        keys=('revision_cooccurrence','aggregate','primary',tool,emotion,'AU06_AND_AU12')
        s=paired_summary(pair.genuine,pair.posed,cfg,*keys)
        if len(pair)>=2:s.update(bootstrap_paired_effects(pair.genuine,pair.posed,cfg,*keys))
        rows.append(dict(window='full',toolkit=tool,emotion=emotion,au='AU06_AND_AU12',**s))
    result=pd.DataFrame(rows)
    if len(result)!=24:raise ValueError('Cooccurrence requires 24 tests')
    result['q_value']=adjust(result.p_value)
    return result


def intensity_between(f,cfg,within):
    rows=[]
    for scenario in ['primary','last_half','last_third']:
        for emotion in cfg['emotions']:
            for au in cfg['intensity_aus']:
                w=complete_wide(f,scenario,'intensity',emotion,au,cfg)
                go,po,gl,pl=[w[c].to_numpy() for c in [('openface_2.2','genuine'),('openface_2.2','posed'),('libreface','genuine'),('libreface','posed')]]
                if len(w)<2:
                    rows.append(dict(window='full' if scenario=='primary' else scenario,emotion=emotion,au=au,n_participants=len(w),status='fewer_than_two_pairs'))
                    continue
                s=joint_bootstrap_effects(go,po,gl,pl,cfg,'intensity_standardized_effect',scenario,'openface_2.2','libreface',emotion,au)
                row=dict(window='full' if scenario=='primary' else scenario,emotion=emotion,au=au,**s,
                    of2_difference_sd=float((po-go).std(ddof=1)),libreface_difference_sd=float((pl-gl).std(ddof=1)),
                    contrast_direction='OF2_minus_LibreFace')
                for tool,prefix in [('openface_2.2','of2'),('libreface','libreface')]:
                    ref=within[within.scenario.eq(scenario)&within.toolkit.eq(tool)&within.emotion.eq(emotion)&within.au.eq(au)].iloc[0]
                    row[prefix+'_permutation_p']=ref.p_value
                    row[prefix+'_q_pooled144']=ref.q_pooled
                    row[prefix+'_q_per_toolkit72']=ref.q_per_toolkit
                rows.append(row)
    return pd.DataFrame(rows)


def agreement_from_counts(n00,n01,n10,n11):
    n=n00+n01+n10+n11
    if not n:return dict(n_jointly_valid=0,kappa=np.nan,ac1=np.nan,percent_agreement=np.nan,prevalence_a=np.nan,prevalence_b=np.nan)
    pa=(n10+n11)/n;pb=(n01+n11)/n;observed=(n00+n11)/n
    chance=pa*pb+(1-pa)*(1-pb);pooled=(pa+pb)/2;acchance=2*pooled*(1-pooled)
    return dict(n_jointly_valid=int(n),kappa=(observed-chance)/(1-chance) if chance<1 else np.nan,
        ac1=(observed-acchance)/(1-acchance),percent_agreement=100*observed,prevalence_a=pa,prevalence_b=pb,
        n00=int(n00),n01=int(n01),n10=int(n10),n11=int(n11))


def correlation_values(a,b):
    from scipy.stats import pearsonr,spearmanr
    a,b=np.asarray(a,float),np.asarray(b,float)
    valid=np.isfinite(a)&np.isfinite(b);a,b=a[valid],b[valid]
    if len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0:return dict(n_observations=len(a),pearson=np.nan,spearman=np.nan,status='constant_or_insufficient_values')
    return dict(n_observations=len(a),pearson=float(pearsonr(a,b).statistic),spearman=float(spearmanr(a,b).statistic),status='ok')


def agreement_analyses(cfg,sequences,cache,f):
    maps=mapping(cfg);aus=cfg['occurrence_aus']+['AU06_AND_AU12'];counts={};intensities={au:[[],[]] for au in cfg['intensity_aus']}
    occ=f[f.scenario.eq('primary')&f.modality.eq('occurrence')]
    intensity=f[f.scenario.eq('primary')&f.modality.eq('intensity')]
    eligible_occ=set(occ[occ.eligible].relative_folder)
    eligible_int=set(intensity[intensity.eligible].relative_folder)
    for seq in sequences:
        rel=seq['relative_folder'];n=seq['n_original_frames']
        if rel in eligible_occ:
            binary={};masks={}
            for tool in cfg['toolkits']:
                d=cache[(rel,tool)];mm=maps[maps.toolkit.eq(tool)&maps.modality.eq('occurrence')&maps.confirmatory]
                masks[tool]=valid_mask(d,mm.raw_column)
                binary[tool]={}
                for r in mm.itertuples():
                    v=d[r.raw_column].to_numpy(float)
                    binary[tool][r.au]=v>=.5 if tool in ['openface_3.0','py-feat'] else v==1
                binary[tool]['AU06_AND_AU12']=binary[tool]['AU06']&binary[tool]['AU12']
            for ta,tb in combinations(cfg['toolkits'],2):
                joint=masks[ta]&masks[tb]
                for au in aus:
                    key=(ta,tb,au)
                    item=counts.setdefault(key,dict(count=np.zeros(4,dtype=np.int64),supplied=0,valid_a=0,valid_b=0,matched_keys=0))
                    a,b=binary[ta][au][joint],binary[tb][au][joint]
                    item['count']+=np.bincount(a.astype(int)*2+b.astype(int),minlength=4)
                    item['supplied']+=n;item['matched_keys']+=n
                    item['valid_a']+=int(masks[ta].sum());item['valid_b']+=int(masks[tb].sum())
        if rel in eligible_int:
            d1,d2=cache[(rel,'openface_2.2')],cache[(rel,'libreface')]
            m1=maps[maps.toolkit.eq('openface_2.2')&maps.modality.eq('intensity')&maps.confirmatory]
            m2=maps[maps.toolkit.eq('libreface')&maps.modality.eq('intensity')&maps.confirmatory]
            joint=valid_mask(d1,m1.raw_column)&valid_mask(d2,m2.raw_column)
            for au in cfg['intensity_aus']:
                intensities[au][0].append(d1[m1[m1.au.eq(au)].raw_column.item()].to_numpy(float)[joint])
                intensities[au][1].append(d2[m2[m2.au.eq(au)].raw_column.item()].to_numpy(float)[joint])
    rows=[]
    for (ta,tb,au),item in counts.items():
        s=agreement_from_counts(*item['count'])
        rows.append(dict(toolkit_a=ta,toolkit_b=tb,au=au,**s,supplied_frames_in_eligible_cohort=item['supplied'],
            fraction_frame_keys_matched=item['matched_keys']/item['supplied'],
            fraction_jointly_valid_frames=s['n_jointly_valid']/item['supplied'],
            fraction_valid_a_matched_to_valid_b=s['n_jointly_valid']/item['valid_a'],
            fraction_valid_b_matched_to_valid_a=s['n_jointly_valid']/item['valid_b'],
            cohort='original_four_toolkit_complete_pair_80pct_cohort; pairwise_valid_frame_intersection'))
    save(pd.DataFrame(rows),'frame_occurrence_agreement')
    save(pd.DataFrame([dict(au=au,toolkit_a='openface_2.2',toolkit_b='libreface',
        **correlation_values(np.concatenate(v[0]),np.concatenate(v[1])),
        inference='descriptive_frame_correlation; no_independent_frame_p_values') for au,v in intensities.items()]),'frame_intensity_correlations')
    correlations=[]
    full=f[f.scenario.isin(['primary','cooccurrence'])&f.modality.eq('occurrence')&f.eligible]
    for ta,tb in combinations(cfg['toolkits'],2):
        for au in aus:
            d=full[full.au.eq(au)&full.toolkit.isin([ta,tb])]
            for emotion in ['all']+cfg['emotions']:
                block=d if emotion=='all' else d[d.emotion.eq(emotion)]
                wide=block.pivot(index=['subject','emotion','authenticity'],columns='toolkit',values='value').reindex(columns=[ta,tb]).dropna()
                s=correlation_values(wide[ta],wide[tb]);s.pop('pearson')
                correlations.append(dict(emotion=emotion,au=au,toolkit_a=ta,toolkit_b=tb,level='sequence_occurrence_proportion',**s))
                g=wide.xs('genuine',level='authenticity');p=wide.xs('posed',level='authenticity');contrast=(p-g).dropna()
                s=correlation_values(contrast[ta],contrast[tb]);s.pop('pearson')
                correlations.append(dict(emotion=emotion,au=au,toolkit_a=ta,toolkit_b=tb,level='participant_protocol_condition_contrast',**s))
    # Keep the pooled rows rather than turning the 'all' label into missing.
    result=pd.DataFrame(correlations)
    save(result,'sequence_and_contrast_spearman')


def step1():
    status=json.loads((OUT/'step0_status.json').read_text())
    if not status['step0_passed']:raise ValueError('Step 0 replication failed: Step 1 is blocked')
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    if cfg!=json.loads((OUT/'configuration.json').read_text()):raise ValueError('Configuration changed since Step 0')
    protected=list(HERE.glob('experiment_*_*.csv'))+list((HERE/'tables').glob('*.csv'))
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    for filename in ['revision.py','au_data.py','au_statistics.py','au_friedman.py','run.py']:
        shutil.copy2(HERE/filename,OUT/(filename+'.snapshot.txt'))
    print('Step 1: loading audited original outputs; no extraction',flush=True)
    seq,manifest,quality,cache,summary=audit(cfg,output_directory=OUT)
    if not summary['all_extractions_complete']:raise ValueError('Invalid original output')
    f,coverage=build_window_features(cfg,seq,manifest,cache)
    save(f,'revision_sequence_features');save(coverage,'revision_window_coverage')
    exclusions=[]
    for key,d in f.groupby(['scenario','modality','toolkit','emotion'],sort=False):
        by=d.groupby('subject').eligible.all()
        exclusions.append(dict(zip(['scenario','modality','toolkit','emotion'],key),n_total=len(by),n_eligible=int(by.sum()),n_excluded=int((~by).sum())))
    save(pd.DataFrame(exclusions),'revision_participant_exclusions')
    print('Within-toolkit occurrence and intensity tests',flush=True)
    occurrence=within_tests(f,cfg,'occurrence');intensity=within_tests(f,cfg,'intensity')
    # Fresh full-window aggregation must still reproduce the Step 0 measurements.
    old=pd.read_csv(OUT/'step0_occurrence_replication.csv')
    merged=occurrence[occurrence.scenario.eq('primary')].merge(old,on=['toolkit','emotion','au'],suffixes=('_new','_step0'),validate='one_to_one')
    for c in ['genuine_mean','posed_mean','cohen_dz','p_value']:
        np.testing.assert_allclose(merged[c+'_new'],merged[c+'_step0'],atol=1e-12,rtol=1e-10,equal_nan=True)
    save(occurrence[~occurrence.scenario.str.startswith('threshold_')],'occurrence_window_tests')
    save(occurrence[occurrence.scenario.str.startswith('threshold_')],'occurrence_threshold_sensitivity')
    save(intensity,'intensity_window_tests')
    print('Between-toolkit equivalence and Friedman tests',flush=True)
    between,friedman=between_and_friedman(f,cfg)
    save(between,'pairwise_occurrence_equivalence');save(friedman,'friedman_window_tests')
    co=cooccurrence_tests(f,cfg);save(co,'cooccurrence_tests')
    ib=intensity_between(f,cfg,intensity);save(ib,'intensity_standardized_comparisons')
    print('Frame and sequence agreement',flush=True)
    agreement_analyses(cfg,seq,cache,f)
    write_revision_summary(cfg,occurrence,intensity,between,co)
    verified=pd.DataFrame([dict(path=p,sha256_before=h,sha256_after=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p,h in before.items()])
    verified['unchanged']=verified.sha256_before.eq(verified.sha256_after)
    save(verified,'original_result_integrity')
    if not verified.unchanged.all():raise ValueError('An original protected result changed')
    verify_completed_revision()
    (OUT/'revision_status.json').write_text(json.dumps(dict(status='complete',seed=cfg['seed'],permutations=cfg['permutations'],
        bootstrap_resamples=cfg['bootstrap_resamples'],equivalence_bound=.10,extraction_rerun=False),indent=2))
    print('Revision analyses complete',flush=True)
    return 0


def write_revision_summary(cfg,occurrence,intensity,between,co):
    focus=occurrence[occurrence.scenario.isin(['primary','last_half','last_third'])&(
        (occurrence.emotion.eq('happy')&occurrence.au.isin(['AU01','AU06','AU12']))|
        (occurrence.emotion.eq('sad')&occurrence.au.eq('AU12')))]
    focus=ordered(focus);co=ordered(co)
    save(focus,'summary_key_occurrence_results')
    wide=focus.pivot(index=['emotion','au','toolkit'],columns='scenario',values=['cohen_dz','q_pooled'])
    wide.columns=[f'{value}_{scenario.replace("primary","full")}' for value,scenario in wide.columns]
    save(wide.reset_index(),'summary_key_occurrence_full_vs_late')
    equivalents=between.groupby('window',sort=False).agg(comparisons=('equivalent_90ci','size'),equivalent=('equivalent_90ci','sum')).reset_index()
    save(equivalents,'summary_equivalence_counts')
    original=pd.read_csv(HERE/'experiment_2_results.csv');original=original[original.scenario.eq('primary')]
    joined=intensity[intensity.scenario.eq('primary')].merge(original,on=['toolkit','emotion','au'],validate='one_to_one')
    qchecks=[]
    for c in ['q_pooled','q_per_toolkit']:
        qchecks.append(dict(grouping=c,matches_existing_q=bool(np.allclose(joined[c],joined.p_fdr,atol=1e-12)),
            max_absolute_difference=float(np.max(np.abs(joined[c]-joined.p_fdr)))))
    save(pd.DataFrame(qchecks),'summary_intensity_fdr_replication')
    ag=pd.read_csv(OUT/'frame_occurrence_agreement.csv')
    lines=[f'Seed {cfg["seed"]}; {cfg["permutations"]} paired permutations; {cfg["bootstrap_resamples"]} participant-cluster bootstrap resamples.',
        'All differences are posed-minus-genuine SASE-FE protocol-condition contrasts. These analyses do not establish emotional authenticity or AU ground-truth accuracy.',
        'Late windows use supplied positions before failed-frame removal: the last numpy.array_split portion of two or three. Coverage is recalculated inside each window; exclusions propagate across both conditions and all compared tools.',
        'Full/half/third within occurrence BH families each have 120 tests. Each threshold family also has 120 tests, including unchanged binary measurements and p-values. Intensity pooled families have 144 tests; per-tool families have 72. Co-occurrence has one 24-test family.',
        'Equivalence uses the requested nominal 90% percentile-bootstrap CI strictly inside (-0.10,+0.10). This is a bootstrap CI-inclusion equivalence assessment at nominal alpha .05, not a parametric t-distribution TOST; no parametric TOST p-value is claimed. No multiplicity adjustment is applied to equivalence flags.',
        'Equivalence counts:\n'+equivalents.to_string(index=False),
        'Key occurrence results (dz with pooled q; full-sequence baseline included):\n'+focus[['emotion','au','toolkit','scenario','cohen_dz','q_pooled']].to_string(index=False),
        'Threshold significant counts:\n'+occurrence.groupby(['scenario','toolkit']).significant_fdr.sum().to_string(),
        f'Frame agreement kappa range {ag.kappa.min():.6f} to {ag.kappa.max():.6f}; AC1 range {ag.ac1.min():.6f} to {ag.ac1.max():.6f}. Coefficients are descriptive; frame dependence is not treated as independent sampling.',
        'Co-occurrence:\n'+co[['emotion','toolkit','mean_difference','cohen_dz','q_value']].to_string(index=False),
        'Intensity FDR reproduction:\n'+pd.DataFrame(qchecks).to_string(index=False),
        'Frame matching reports both exact source-key matching and jointly valid fractions. Validity uses the original shared confirmatory-AU masks. Failed detections are excluded, never converted to AU absence. Intensity agreement uses both-tool valid-frame intersections.',
        'Sequence correlations are descriptive Spearman coefficients; pooled correlations combine emotions and are supplemented by emotion-specific coefficients. Frame correlations have no independent-frame significance tests.',
        'OpenFace 3.0 uses the user-adopted official demo labels. OpenFace 2.2 was invoked with FeatureExtraction -fdir -au_static per sequence; sequence columns alone cannot prove dynamic normalization. Nominal intensity scales need not share calibration.']
    (OUT/'detailed_methods_and_results.txt').write_text('\n\n'.join(lines),encoding='utf-8')
    write_short_summary(cfg,ag,occurrence,intensity,between,co)


def ordered(frame):
    frame=frame.copy()
    if 'emotion' in frame:
        order=['happy','sad','anger','disgust','surprise','contempt','all']
        frame['emotion']=pd.Categorical(frame.emotion,categories=order,ordered=True)
        frame=frame.sort_values('emotion',kind='stable')
    return frame


def save(frame,name):
    OUT.mkdir(exist_ok=True)
    ordered(frame).to_csv(OUT/(name+'.csv'),index=False)


def write_short_summary(cfg,ag,occurrence,intensity,between,co):
    def significant_keys(d):
        return set(d.loc[d.q_pooled.lt(.05),['emotion','au','toolkit']].itertuples(index=False,name=None))
    def key_list(keys):
        rank={e:i for i,e in enumerate(cfg['emotions'])}
        return '; '.join(f'{e} {a} ({t})' for e,a,t in sorted(keys,key=lambda k:(rank[k[0]],k[1],k[2]))) or 'none'
    primary=occurrence[occurrence.scenario.eq('primary')]
    short=[f'Completed reviewer robustness extension. Seed {cfg["seed"]}; {cfg["permutations"]:,} permutations and {cfg["bootstrap_resamples"]:,} participant-cluster bootstrap resamples. Step 0 reproduced all {len(primary)} original occurrence tests, with {int(primary.q_pooled.lt(.05).sum())} FDR-significant findings.']
    for scenario in ['last_half','last_third']:
        block=occurrence[occurrence.scenario.eq(scenario)]
        happy=block[block.emotion.eq('happy')&block.au.isin(['AU06','AU12'])]
        short.append(f'{scenario}: {int(block.q_pooled.lt(.05).sum())}/{len(block)} occurrence tests survive BH-FDR. For happiness AU06/AU12, {int(happy.q_pooled.lt(.05).sum())}/{len(happy)} toolkit contrasts survive; dz ranges from {happy.cohen_dz.min():+.3f} to {happy.cohen_dz.max():+.3f}. See summary_key_occurrence_full_vs_late.csv for full/half/third dz and q side by side.')
    for emotion,au,tool in [('sad','AU12','openface_2.2'),('happy','AU01','openface_3.0')]:
        parts=[]
        for scenario in ['primary','last_half','last_third']:
            row=occurrence[occurrence.scenario.eq(scenario)&occurrence.emotion.eq(emotion)&occurrence.au.eq(au)&occurrence.toolkit.eq(tool)].iloc[0]
            parts.append(f'{scenario}: dz {row.cohen_dz:+.3f}, q {row.q_pooled:.4f}')
        short.append(f'{emotion} {au}, {tool}: '+ '; '.join(parts)+'.')
    baseline=significant_keys(primary)
    for scenario in ['threshold_0.30','threshold_0.70']:
        block=occurrence[occurrence.scenario.eq(scenario)];current=significant_keys(block)
        short.append(f'{scenario}: {len(current)}/{len(block)} tests significant. Newly significant relative to 0.50: {key_list(current-baseline)}. No longer significant: {key_list(baseline-current)}. Binary measurements and raw p-values are unchanged; their pooled q-values can change as the family changes.')
    equivalent_parts=[]
    for window,block in between.groupby('window',sort=False):
        equivalent_parts.append(f'{window} {int(block.equivalent_90ci.sum())}/{len(block)}')
    short.extend(['Equivalent within +/-0.10: '+ '; '.join(equivalent_parts)+'. Decisions use the requested nominal 90% percentile-bootstrap CI-inclusion rule, not parametric TOST p-values; flags are not multiplicity adjusted.',
        f'Frame-level agreement: kappa {ag.kappa.min():.3f} to {ag.kappa.max():.3f}; Gwet AC1 {ag.ac1.min():.3f} to {ag.ac1.max():.3f}. Exact source-frame key-match fraction ranges from {ag.fraction_frame_keys_matched.min():.6f} to {ag.fraction_frame_keys_matched.max():.6f}; jointly valid fractions are separate. Coefficients are descriptive and include each toolkit prevalence.'])
    happy=co[co.emotion.eq('happy')]
    short.append('Full-sequence happiness AU06+AU12 co-occurrence: '+ '; '.join(f'{r.toolkit} dz {r.cohen_dz:+.3f}, q {r.q_value:.4f}' for r in happy.itertuples())+f'. Other emotions: {int(co[~co.emotion.eq("happy")].q_value.lt(.05).sum())} significant tests after BH24.')
    qchecks=pd.read_csv(OUT/'summary_intensity_fdr_replication.csv')
    short.append('Intensity FDR replication: '+ '; '.join(f'{r.grouping}: matches original q = {r.matches_existing_q}' for r in qchecks.itertuples())+'. Pooled = 144 tests; per toolkit = 72. Both are supplied.')
    short.append('Intensity pooled-significant counts: '+ '; '.join(f'{s} {int(b.q_pooled.lt(.05).sum())}/{len(b)}' for s,b in intensity.groupby('scenario',sort=False))+'.')
    fr=pd.read_csv(OUT/'friedman_window_tests.csv')
    short.append('Friedman BH30-significant counts: '+ '; '.join(f'{s} {int(b.q_value.lt(.05).sum())}/{len(b)}' for s,b in fr.groupby('window',sort=False))+'.')
    ex=pd.read_csv(OUT/'revision_participant_exclusions.csv')
    short.append('Eligible participant count ranges across emotions/tools/modalities: '+ '; '.join(f'{s}: {b.n_eligible.min()} to {b.n_eligible.max()}' for s,b in ex[ex.scenario.isin(['primary','last_half','last_third'])].groupby('scenario',sort=False))+'. Coverage is recalculated within each window, so eligible cohorts can change. The original full-sequence contempt exclusion is not retained automatically.')
    degenerate=co[co.cohen_dz.isna()]
    if len(degenerate):short.append('Undefined co-occurrence dz (zero paired-difference variance): '+ '; '.join(f'{r.emotion}, {r.toolkit}' for r in degenerate.itertuples())+'. Undefined effects are not assigned zero.')
    short.extend(['These are contrasts between SASE-FE protocol-defined conditions, not evidence of emotional authenticity. Changes across windows cannot establish which specific protocol component caused a full-sequence difference.',
        'OpenFace 2.2 used sequence input with explicit -au_static separately per sequence. Official 2.2 source sets dynamic=false for that flag; frame/timestamp columns do not imply dynamic person-specific normalization. OpenFace 3.0 uses the previously accepted official demo labels.',
        'No AU extraction was rerun. Original statistical CSV integrity is verified in original_result_integrity.csv. See implementation_notes.txt for the inadvertent legacy status-metadata write during initial report serialization.'])
    (OUT/'summary.txt').write_text('\n\n'.join(short),encoding='utf-8')


def refresh_reports():
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    occurrence=pd.concat([pd.read_csv(OUT/'occurrence_window_tests.csv'),pd.read_csv(OUT/'occurrence_threshold_sensitivity.csv')],ignore_index=True)
    intensity=pd.read_csv(OUT/'intensity_window_tests.csv');between=pd.read_csv(OUT/'pairwise_occurrence_equivalence.csv');co=pd.read_csv(OUT/'cooccurrence_tests.csv')
    between=between.drop(columns=[c for c in between if c.startswith(('genuine_','posed_'))])
    between['difference_direction']='toolkit_a_effect_minus_toolkit_b_effect'
    between['within_toolkit_effect_direction']='posed_minus_genuine'
    save(between,'pairwise_occurrence_equivalence')
    write_revision_summary(cfg,occurrence,intensity,between,co)
    save(pd.read_csv(OUT/'sequence_and_contrast_spearman.csv'),'sequence_and_contrast_spearman')
    mode=pd.read_csv(OUT/'step0_openface2_mode.csv')
    mode['dynamic_au_model']=False
    mode['dynamic_person_specific_au_normalization']=False
    mode['evidence']='au_extract.py explicit -au_static; official OpenFace_2.2.0 FaceAnalyserParameters.cpp sets dynamic=false'
    save(mode,'step0_openface2_mode')
    for filename in ['revision.py','au_data.py','au_statistics.py','au_friedman.py','run.py']:
        shutil.copy2(HERE/filename,OUT/(filename+'.snapshot.txt'))
    verify_completed_revision()
    import importlib.metadata
    import sys
    versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn']}
    (OUT/'revision_software_versions.json').write_text(json.dumps(dict(python=sys.version,packages=versions),indent=2))
    return 0


def verify_completed_revision():
    # Check real output dimensions, corrections, alignment and preserved results.
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    checks=[]
    specs=[('occurrence_window_tests',360,'scenario','q_pooled',120),
        ('occurrence_threshold_sensitivity',240,'scenario','q_pooled',120),
        ('intensity_window_tests',432,'scenario','q_pooled',144),
        ('pairwise_occurrence_equivalence',540,'window','q_value',180),
        ('friedman_window_tests',90,'window','q_value',30),
        ('cooccurrence_tests',24,None,'q_value',24)]
    for name,size,group,qcol,family in specs:
        d=pd.read_csv(OUT/(name+'.csv'))
        assert len(d)==size,(name,len(d),size)
        groups=[(None,d)] if group is None else list(d.groupby(group))
        for key,block in groups:
            assert len(block)==family,(name,key)
            np.testing.assert_allclose(block[qcol],adjust(block.p_value),atol=1e-12,equal_nan=True)
        checks.append(dict(check=name+'_dimensions_and_BH',passed=True,rows=len(d)))
    intensity=pd.read_csv(OUT/'intensity_window_tests.csv')
    for _,b in intensity.groupby(['scenario','toolkit']):
        assert len(b)==72
        np.testing.assert_allclose(b.q_per_toolkit,adjust(b.p_value),atol=1e-12,equal_nan=True)
    checks.append(dict(check='intensity_per_toolkit_BH72',passed=True))
    equiv=pd.read_csv(OUT/'pairwise_occurrence_equivalence.csv')
    np.testing.assert_array_equal(equiv.equivalent_90ci, (equiv.ci90_low>-.10)&(equiv.ci90_high<.10))
    assert (equiv.ci90_low>=equiv.ci_low-1e-12).all() and (equiv.ci90_high<=equiv.ci_high+1e-12).all()
    checks.append(dict(check='fixed_equivalence_bound_and_nested_intervals',passed=True))
    occurrence=pd.read_csv(OUT/'occurrence_window_tests.csv')
    threshold=pd.read_csv(OUT/'occurrence_threshold_sensitivity.csv')
    for _,d in threshold.groupby('scenario'):
        binary=d[d.toolkit.isin(['openface_2.2','libreface'])].merge(occurrence[occurrence.scenario.eq('primary')],on=['toolkit','emotion','au'],suffixes=('_threshold','_full'))
        for col in ['genuine_mean','posed_mean','cohen_dz','p_value']:
            np.testing.assert_allclose(binary[col+'_threshold'],binary[col+'_full'],atol=1e-12,equal_nan=True)
    checks.append(dict(check='binary_outputs_and_raw_inference_unchanged_at_new_thresholds',passed=True))
    for name,size in [('frame_occurrence_agreement',36),('frame_intensity_correlations',12),('sequence_and_contrast_spearman',504),('intensity_standardized_comparisons',216)]:
        d=pd.read_csv(OUT/(name+'.csv'));assert len(d)==size
        checks.append(dict(check=name+'_dimensions',passed=True,rows=size))
    original=pd.read_csv(OUT/'original_result_integrity.csv')
    for row in original.itertuples():assert hashlib.sha256(Path(row.path).read_bytes()).hexdigest()==row.sha256_before
    checks.append(dict(check='original_statistical_CSV_hashes_unchanged',passed=True,rows=len(original)))
    old=pd.read_csv(HERE/'extraction_quality.csv')
    new=pd.read_csv(OUT/'extraction_quality.csv')
    merged=new.merge(old,on=['toolkit','relative_folder'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(merged)==2400 and merged.sha256_new.eq(merged.sha256_old).all()
    checks.append(dict(check='all_2400_extraction_CSV_hashes_match_original_audit',passed=True,rows=2400))
    save(pd.DataFrame(checks),'verification_checks')
    print('All revision output and original-data integrity checks passed',flush=True)


def step0():
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    OUT.mkdir(exist_ok=True)
    (OUT/'configuration.json').write_text(json.dumps(cfg,indent=2))
    print('Step 0: loading original CSVs; no extraction',flush=True)
    seq,manifest,quality,cache,summary=audit(cfg,output_directory=OUT)
    if not summary['all_extractions_complete']:raise ValueError('Missing or invalid original outputs')
    f=features(cfg,seq,manifest,cache,output_directory=OUT)
    occurrence=f[f.modality.eq('occurrence')&f.scenario.eq('primary')]
    repeated=feature_tests(occurrence,cfg,'experiment_1_statistics','aggregate')
    repeated['p_fdr']=adjust(repeated.p_value)
    repeated['significant_fdr']=repeated.p_fdr.lt(.05)
    save(repeated,'step0_occurrence_replication')
    old=pd.read_csv(HERE/'experiment_1_results.csv')
    old=old[old.scenario.eq('primary')]
    keys=['toolkit','emotion','au']
    merged=repeated.merge(old,on=keys,suffixes=('_rerun','_original'),validate='one_to_one')
    cols=['genuine_mean','posed_mean','mean_difference','cohen_dz','p_value','p_fdr','ci_low','ci_high','n_pairs']
    checks=[]
    for col in cols:
        a,b=merged[col+'_rerun'].to_numpy(),merged[col+'_original'].to_numpy()
        checks.append(dict(check=col,passed=bool(np.allclose(a,b,atol=1e-12,rtol=1e-10,equal_nan=True)),
            maximum_absolute_difference=float(np.nanmax(np.abs(a-b)))))
    examples={'openface_2.2':(52.360,33.865,-.592),'py-feat':(88.780,74.568,-.627)}
    for tool,expected in examples.items():
        row=repeated[repeated.toolkit.eq(tool)&repeated.emotion.eq('happy')&repeated.au.eq('AU06')].iloc[0]
        actual=(row.genuine_mean*100,row.posed_mean*100,row.cohen_dz)
        checks.append(dict(check='published_happy_AU06_'+tool,passed=all(abs(a-b)<=.00051 for a,b in zip(actual,expected)),
            actual=str(actual),expected=str(expected)))
    checks.append(dict(check='published_significant_10_of_120',passed=bool(len(repeated)==120 and repeated.significant_fdr.sum()==10),
        actual=f'{repeated.significant_fdr.sum()} of {len(repeated)}'))
    save(pd.DataFrame(checks),'step0_replication_checks')
    ranges={};headers=[];mode=[]
    maps=mapping(cfg)
    for s in seq:
        for tool in cfg['toolkits']:
            path=ROOT/tool/s['relative_folder']/'aus.csv'
            columns=pd.read_csv(path,nrows=0).columns.tolist()
            au=[c for c in columns if re.match(r'(?i)^au(?:\d|_)',c)]
            headers.append(dict(toolkit=tool,relative_folder=s['relative_folder'],au_columns=';'.join(au)))
            if tool=='openface_2.2':
                mode.append(dict(relative_folder=s['relative_folder'],frame_column='frame' in columns,timestamp_column='timestamp' in columns,
                    executable_mode='FeatureExtraction -fdir, separate executable invocation per sequence',
                    au_model_flag='-au_static (explicit static AU models)',
                    dynamic_au_model=False,dynamic_person_specific_au_normalization=False,
                    evidence='au_extract.py explicit -au_static; official OpenFace_2.2.0 FaceAnalyserParameters.cpp sets dynamic=false',
                    normalization_caution='frame/timestamp columns alone do not establish dynamic AU normalization; explicit -au_static in extraction source'))
            if tool in ['openface_3.0','py-feat']:
                d=cache[(s['relative_folder'],tool)]
                for c in au:
                    vals=d[c].to_numpy(float);finite=vals[np.isfinite(vals)]
                    if not len(finite):continue
                    k=(tool,c);lo,hi=ranges.get(k,(np.inf,-np.inf))
                    ranges[k]=(min(lo,float(finite.min())),max(hi,float(finite.max())))
    save(pd.DataFrame(headers),'step0_exported_au_columns_by_sequence')
    save(pd.DataFrame(headers).drop(columns='relative_folder').drop_duplicates(),'step0_exported_au_columns')
    save(pd.DataFrame(mode),'step0_openface2_mode')
    save(pd.DataFrame([dict(toolkit=t,au_column=c,minimum=lo,maximum=hi,within_zero_one=lo>=0 and hi<=1) for (t,c),(lo,hi) in ranges.items()]),'step0_score_ranges')
    framecounts=[]
    for modality in ['occurrence','intensity']:
        q=quality[quality.toolkit.isin(cfg['toolkits'] if modality=='occurrence' else cfg['intensity_toolkits'])]
        for key,d in q.groupby(['toolkit','emotion','authenticity'],sort=False):
            framecounts.append(dict(zip(['toolkit','emotion','condition'],key),modality=modality,
                supplied_frames=int(d.n_original_frames.sum()),valid_frames=int(d[modality+'_valid_frames'].sum())))
    save(pd.DataFrame(framecounts),'step0_valid_frames')
    excluded=[]
    for key,d in f.groupby(['modality','scenario','feature','toolkit','emotion'],sort=False):
        by=d.groupby('subject').eligible.all()
        excluded.append(dict(zip(['modality','scenario','feature','toolkit','emotion'],key),participants_total=len(by),
            participants_eligible=int(by.sum()),participants_excluded=int((~by).sum())))
    save(pd.DataFrame(excluded),'step0_eligibility_exclusions')
    families=[dict(analysis='within_intensity_mean',family='scenario',size=144,code='run.py run_statistics: BH per scenario across both tools, 12 AUs, 6 emotions'),
        dict(analysis='within_occurrence_middle_prominence',family='scenario, occurrence',size=120,code='run.py run_statistics'),
        dict(analysis='within_intensity_middle_prominence',family='scenario, intensity',size=144,code='run.py run_statistics'),
        dict(analysis='within_early_to_late',family='scenario, modality, feature',size='120 occurrence / 144 intensity',code='run.py secondary loop'),
        dict(analysis='between_occurrence_progression',family='scenario, feature',size=180,code='au_between_toolkits.py; ordered_progression_tests.py'),
        dict(analysis='between_standardized_intensity_progression',family='scenario, feature; signed and absolute contrasts jointly',size=144,code='au_between_toolkits.py'),
        dict(analysis='between_nominal_intensity_progression',family='modality, feature, between scope',size=72,code='ordered_progression_tests.py')]
    save(pd.DataFrame(families),'step0_fdr_families')
    return finalize_step0(cfg)


def finalize_step0(cfg):
    # Finalize the completed replication/audit; also recover a failed report write.
    repeated=pd.read_csv(OUT/'step0_occurrence_replication.csv')
    checked=pd.read_csv(OUT/'step0_replication_checks.csv').fillna('')
    checks=checked.to_dict('records')
    for c in checks:c['passed']=bool(c['passed'])
    passed=all(c['passed'] for c in checks)
    report=dict(step0_passed=passed,seed=cfg['seed'],permutations=cfg['permutations'],bootstrap_resamples=cfg['bootstrap_resamples'],
        occurrence_tests=len(repeated),significant_tests=int(repeated.significant_fdr.sum()),
        action='Report Step 0 before Step 1' if passed else 'STOP: do not run Step 1; replication mismatch',checks=checks)
    (OUT/'step0_status.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return 0 if passed else 2
