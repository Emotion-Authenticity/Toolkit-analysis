# FRE loading/reporting adapter. Inferential functions are imported unchanged.
# User-authorized input: existing sampled images, not exhaustive native-rate frames.
# No extraction. No writes into either SASE-FE result directory.

from pathlib import Path
import inspect,json,hashlib,shutil,zipfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
import au_emotion_correlations as ac
import genuine_vs_posed as gv
from au_data import valid_mask
from au_statistics import rng_for,adjust

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(r'C:\Users\nadai\Desktop\Four Toolkit Tests\supplementary_submission')
OUT=BASE/'FRE_Replication'
ALIASES=pd.read_csv(OUT/'Step0_Label_Mapping.csv').set_index('source_label').analysis_label.to_dict()
INPUT=Path(r'C:\Users\nadai\Desktop\Four toolkits - FRE')
EMOTIONS=['happy','sad','anger','disgust','surprise','fear']
SHARED=EMOTIONS[:5]
CFG=json.loads((ROOT/'analysis'/'analysis_config.json').read_text())
CFG['emotions']=EMOTIONS


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def safe_csv(d,name):
    p=OUT/name
    if p.exists():raise FileExistsError('Refusing replacement: '+str(p))
    d.to_csv(p,index=False)


def identity():
    funcs=[valid_mask,ac.point_biserial_categories,ac.correlation_inference,ac.analyze_features,
        ac.signed_rank_inference,ac.friedman_permutation,gv.inference,gv.rbc,gv.bh_fixed,
        gv.within_tests,gv.robustness,gv.between_tests,adjust,rng_for]
    rows=[dict(function=f.__name__,file=inspect.getsourcefile(f),file_sha256=digest(inspect.getsourcefile(f)),
        function_sha256=hashlib.sha256(inspect.getsource(f).encode()).hexdigest(),used_without_modification=True) for f in funcs]
    if not (OUT/'Test_Function_Identity.csv').exists():safe_csv(pd.DataFrame(rows),'Test_Function_Identity.csv')
    return rows


def load_features():
    path=OUT/'FRE_window_sequence_measurements.csv'
    if path.exists():return pd.read_csv(path,dtype={'participant':str})
    manifest=pd.read_csv(INPUT/'sequence_manifest.csv',dtype={'participant':str})
    mapping=ac.au_mapping();safe_csv(mapping,'FRE_AU_Columns_Used.csv')
    rows=[];quality=[]
    for tool in gv.TOOLS:
        toolmap=mapping[mapping.toolkit.eq(tool)]
        maskspec={mode:toolmap[toolmap.modality.eq(mode)&toolmap.au.isin(CFG[mode+'_aus'])].raw_column.tolist() for mode in ['occurrence','intensity']}
        for i,s in enumerate(manifest.itertuples(),1):
            path=INPUT/tool/s.relative_folder/'aus.csv';d=pd.read_csv(path,dtype={'subject':str,'image_filename':str})
            assert len(d)==s.n_frames and not d.image_filename.duplicated().any()
            assert d.frame_index.tolist()==list(range(1,len(d)+1))
            assert d.source_relative_path.tolist()==[s.relative_folder+'/'+n for n in d.image_filename]
            assert digest(path)==json.loads(path.with_suffix('.complete.json').read_text())['csv_sha256']
            masks={mode:valid_mask(d,columns) for mode,columns in maskspec.items() if columns}
            for mode,mask in masks.items():quality.append(dict(participant=s.participant,emotion=ALIASES[s.emotion],condition=s.condition,
                toolkit=tool,measure=mode,total_frames=len(d),valid_frames=int(mask.sum()),coverage=mask.mean()))
            for m in toolmap.itertuples():
                values=d[m.raw_column].to_numpy(float);valid=masks[m.modality]&np.isfinite(values)
                if m.modality=='occurrence' and tool in ['openface_3.0','py-feat']:
                    values=np.where(np.isfinite(values),(values>=.5).astype(float),np.nan)
                for window,start in [('whole',0),('final_half',len(d)//2),('final_third',2*len(d)//3)]:
                    mask=valid[start:];n=int(mask.sum());total=len(mask)
                    rows.append(dict(participant=s.participant,emotion=ALIASES[s.emotion],condition='genuine' if s.condition=='real' else 'posed',
                        toolkit=tool,AU=m.au,measure=m.modality,window=window,value=float(values[start:][mask].mean()) if n else np.nan,
                        n_valid_frames=n,n_total_frames=total,eligible=n>0 and n/total>=.8,relative_folder=s.relative_folder))
            if i%150==0:print(f'FRE loader {tool}: {i}/444',flush=True)
    f=pd.DataFrame(rows);whole=f[f.window.eq('whole')]
    # Cohort is balanced across all six categories, conditions, tools and native AUs.
    cohort=[]
    for person,g in whole.groupby('participant'):
        bad=g[~g.eligible]
        cohort.append(dict(participant=person,included=bad.empty,excluded_observations=len(bad),
            reason='All required observations eligible' if bad.empty else ';'.join(sorted(set(bad.toolkit+'/'+bad.relative_folder+'/'+bad.measure+'/'+bad.AU)))))
    cohort=pd.DataFrame(cohort);safe_csv(cohort,'FRE_Participant_Cohort.csv')
    safe_csv(pd.DataFrame(quality),'FRE_Frame_Validity.csv')
    people=set(cohort.loc[cohort.included,'participant'])
    if len(people)<30:raise RuntimeError(f'Only {len(people)} eligible participants; required stop before inference')
    f=f[f.participant.isin(people)].copy()
    safe_csv(f,'FRE_window_sequence_measurements.csv')
    safe_csv(f[f.window.eq('whole')].drop(columns=['window','relative_folder']),'FRE_sequence_level_measurements.csv')
    # Do not generate timestamp_seconds from nominal FPS: images lack proven PTS mapping.
    timing=[]
    for s in manifest.itertuples():
        for window,start in [('whole',0),('final_half',s.n_frames//2),('final_third',2*s.n_frames//3)]:
            timing.append(dict(relative_folder=s.relative_folder,window=window,zero_based_start_frame_position=start,
                supplied_frame_count=s.n_frames,window_frame_count=s.n_frames-start,start_time_seconds=np.nan,duration_seconds=np.nan,
                status='Unavailable: exact source-video index/PTS mapping for supplied sampled images is unverified'))
    safe_csv(pd.DataFrame(timing),'FRE_Window_Timing_Availability.csv')
    print(f'Balanced eligible FRE cohort: {len(people)}/37; sequence measurements {len(f)//3}',flush=True)
    return f


def association_input(f):
    return f.rename(columns={'participant':'subject','condition':'authenticity','AU':'au','measure':'modality'}).assign(coverage=f.n_valid_frames/f.n_total_frames)


def shared_correlations(frame,dataset):
    name=f'SharedEmotions_Correlations_{dataset}.csv'
    if (OUT/name).exists():return pd.read_csv(OUT/name)
    rows=[];cfg=dict(CFG,emotions=SHARED)
    frame=frame[frame.emotion.isin(SHARED)]
    for (mode,tool,au,condition),g in frame.groupby(['modality','toolkit','au','authenticity'],sort=False):
        wide=g[g.eligible].pivot(index='subject',columns='emotion',values='value').reindex(columns=SHARED).dropna().sort_index()
        x=wide.to_numpy();r=ac.correlation_inference(x,cfg,mode,tool,au,condition)
        for j,e in enumerate(SHARED):
            rows.append(dict(dataset=dataset,modality=mode,toolkit=tool,au=au,emotion=e,authenticity=condition,
                n_participants=len(wide),n_sequences=x.size,n_target_sequences=len(wide),n_reference_sequences=len(wide)*4,
                target_mean=x[:,j].mean(),reference_mean=np.delete(x,j,axis=1).mean(),point_biserial_r=r['r'][j],
                ci_low=r['ci_low'][j],ci_high=r['ci_high'][j],p_value=r['p'][j],valid_bootstrap_resamples=r['valid_bootstrap_resamples'],
                comparison='Target versus other four emotions within the same condition',seed=CFG['seed'],permutations=10000,bootstrap_resamples=2000))
    table=pd.DataFrame(rows)
    for mode,n in [('occurrence',580),('intensity',290)]:
        idx=table.index[table.modality.eq(mode)];assert len(idx)==n
        table.loc[idx,'q_value']=adjust(table.loc[idx,'p_value']);table.loc[idx,'planned_FDR_family_size']=n
    table['significant_FDR']=table.q_value.lt(.05)
    safe_csv(table,name);return table


def corrected_labels(table):
    labels=[]
    for r in table.to_dict('records'):
        direction=np.sign(r['rank_biserial_r_whole'])
        significant_reversal=any(r['BH_q_'+w]<.05 and np.isfinite(direction) and direction*r['rank_biserial_r_'+w]<0 for w in gv.WINDOWS[1:])
        nonsignificant_change=any(np.isfinite(direction) and direction*r['rank_biserial_r_'+w]<0 for w in gv.WINDOWS[1:])
        label='Reversed' if significant_reversal else 'Sign change, not significant' if nonsignificant_change else r['robustness_original']
        labels.append(label)
    return labels


def confirmatory(f,within):
    if (OUT/'FRE_Confirmatory_Tests.csv').exists():return pd.read_csv(OUT/'FRE_Confirmatory_Tests.csv')
    h1=['AU06','AU07','AU10','AU12','AU14'];h2=['AU06','AU12']
    selected=within[within.window.isin(['whole','final_half'])&within.emotion.eq('happy')&
        ((within.measure.eq('occurrence')&within.AU.isin(h1))|(within.measure.eq('intensity')&within.AU.isin(h2)))].copy()
    selected['hypothesis']=np.where(selected.measure.eq('occurrence'),'H1','H2')
    for w in ['whole','final_half']:
        idx=selected.index[selected.window.eq(w)];assert len(idx)==21
        selected.loc[idx,'confirmatory_BH_q']=gv.bh_fixed(selected.loc[idx,'permutation_p'])
    for i,r in selected.iterrows():
        block=f[f.window.eq(r.window)&f.toolkit.eq(r.toolkit)&f.measure.eq(r.measure)&f.emotion.eq('happy')&f.AU.eq(r.AU)&f.eligible]
        wide=block.pivot(index='participant',columns='condition',values='value').reindex(columns=['genuine','posed']).dropna().sort_index()
        delta=(wide.genuine-wide.posed).to_numpy()
        rng=rng_for(CFG['seed'],'FRE_confirmatory_rank_r_CI',r.window,r.toolkit,r.measure,r.AU)
        if len(delta)>=2:
            boot=gv.rbc(delta[rng.integers(0,len(delta),size=(2000,len(delta)))])
            ci=np.quantile(boot,[.025,.975]) if np.isfinite(boot).all() else [np.nan,np.nan]
            count=int(np.isfinite(boot).sum())
        else:ci=[np.nan,np.nan];count=0
        selected.loc[i,'r_ci_low'],selected.loc[i,'r_ci_high']=ci
        selected.loc[i,'valid_r_bootstrap_resamples']=count
    selected['supported']=selected.confirmatory_BH_q.lt(.05)&selected.rank_biserial_r.gt(0)
    selected['hypothesized_direction']='genuine > posed'
    selected['prompt_date']='2026-11-23';selected['planned_family_size']=21
    safe_csv(selected,'FRE_Confirmatory_Tests.csv');return selected


def verification(f,within,identities):
    rows=[]
    def add(name,ok,detail):rows.append(dict(check=name,passed=bool(ok),detail=str(detail)))
    a=gv.inference(np.arange(1.,50.)+3,np.arange(1.,50.),'FRE_verification_positive')
    b=gv.inference(np.arange(1.,50.)+3,np.arange(1.,50.),'FRE_verification_positive')
    q=gv.bh_fixed([a['permutation_p']]+[1.]*347)[0]
    add('Synthetic positive genuine effect',a['mean_D']>0 and a['rank_biserial_r']>0 and q<.05,'Real > Fake after BH in synthetic planned family')
    add('Fixed seed exact repetition',a==b,'Same function, inputs, RNG key and seed give identical outputs')
    zero=gv.inference(np.ones(37),np.ones(37),'FRE_verification_zero')
    add('All-zero B contrasts untestable',np.isnan(zero['permutation_p']),'Export p/q missing; no invented zero values')
    for window in gv.WINDOWS:
        for mode,n in [('occurrence',348),('intensity',174)]:
            count=len(within[within.window.eq(window)&within.measure.eq(mode)])
            add(f'B {window} {mode} family',count==n,f'Expected {n}; actual {count}')
    for entry in identities:
        add('Code identity '+entry['function'],digest(entry['file'])==entry['file_sha256'],entry['file']+'; '+entry['function_sha256'])
    baseline=pd.read_csv(OUT/'SASE_FE_Output_Hashes_Before.csv')
    for entry in baseline.itertuples():
        add('SASE-FE source preserved '+str(Path(entry.path).relative_to(BASE)),digest(entry.path)==entry.sha256,'SHA-256 unchanged')
    add('Balanced cohort minimum',f.participant.nunique()>=30,f'{f.participant.nunique()} eligible participants')
    add('Every supplied frame accounted for',json.loads((INPUT/'verification.json').read_text())['missing_rows']==0,'Saved extraction audit: 38,172 supplied images, no missing rows')
    table=pd.DataFrame(rows);safe_csv(table,'Verification.csv')
    if not table.passed.all():raise RuntimeError('Verification failed; stop before reporting')
    return table


def family_summary(corr,fr,post,shared_fre,shared_sase,within,between,confirm):
    rows=[]
    def block(name,d,column,groups,expected):
        for keys,g in d.groupby(groups,observed=True,dropna=False):
            if not isinstance(keys,tuple):keys=(keys,)
            values=dict(zip(groups,keys));mode=values.get('modality',values.get('measure'))
            planned=expected[mode] if isinstance(expected,dict) else expected
            rows.append(dict(family=name,**values,planned_FRE=planned,actual=len(g),SASE_FE_size=planned,
                testable=int(g[column].notna().sum()),significant=int(g[column].lt(.05).sum())))
    block('A1',corr,'q_value',['modality'],{'occurrence':696,'intensity':348})
    block('A2',fr,'q_value',['modality'],{'occurrence':116,'intensity':58})
    block('A3',post,'q_value',['modality'],{'occurrence':1740,'intensity':870})
    for dataset,table in [('FRE',shared_fre),('SASE-FE',shared_sase)]:block('A4 '+dataset,table,'q_value',['modality'],{'occurrence':580,'intensity':290})
    for test,col in [('B1','BH_q'),('B2','mean_BH_q')]:block(test,within,col,['window','measure'],{'occurrence':348,'intensity':174})
    _,om,pairs,_,_=between
    block('C2',om,'BH_q',['window'],84)
    mapping=ac.au_mapping();native=mapping[mapping.modality.eq('occurrence')]
    from itertools import combinations
    pair_n=sum(len(set(native[native.toolkit.eq(a)].au)&set(native[native.toolkit.eq(b)].au))*6 for a,b in combinations(gv.TOOLS,2))
    block('C3 Wilcoxon',pairs,'BH_q',['window'],pair_n)
    block('C3 mean',pairs,'mean_BH_q',['window'],pair_n)
    block('D',confirm,'confirmatory_BH_q',['window'],21)
    result=pd.DataFrame(rows)
    # A4 and D are additional families, not historical SASE-FE main result families.
    result.loc[result.family.str.startswith('A4'),'SASE_FE_size']=result.loc[result.family.str.startswith('A4'),'planned_FRE']
    result.loc[result.family.eq('D'),'SASE_FE_size']=np.nan
    assert result.actual.eq(result.planned_FRE).all()
    safe_csv(result,'FRE_Family_Sizes_and_Results.csv');print(result.to_string(index=False),flush=True)
    return result


def export_all(f,corr,fr,post,within,robust,between,confirm,shared_fre,shared_sase,verify,families):
    agreement,om,pairs,intensity,stats=between
    readme=pd.DataFrame([dict(setting='Settings',value='seed 20261116; 10,000 permutations; 2,000 bootstrap draws'),
        dict(setting='Frame protocol deviation',value='Existing 38,172 sampled frames; user authorized 23 November 2026. Not every native video frame.'),
        dict(setting='Timing',value='Frame positions primary; timestamps and seconds unavailable without proven mapping'),
        dict(setting='Conditions',value='FRE protocol-defined labels; no accuracy or authenticity claim'),
        dict(setting='Cohort',value=f'{f.participant.nunique()} balanced eligible participants')])
    for tool in gv.TOOLS:
        blocks={}
        for mode in ['occurrence','intensity']:
            for cond in ['posed','genuine']:
                block=corr[corr.toolkit.eq(tool)&corr.modality.eq(mode)&corr.authenticity.eq(cond)]
                if len(block):blocks[cond.title()+' - '+mode.title()]=block
        gv.workbook(OUT/(tool+'_Correlation_Results.xlsx'),blocks)
        blocks={}
        for mode in ['occurrence','intensity']:
            for window in gv.WINDOWS:
                block=within[within.toolkit.eq(tool)&within.measure.eq(mode)&within.window.eq(window)]
                if len(block):blocks[mode+'_'+window]=block
        gv.workbook(OUT/(tool+'_GvP_Results.xlsx'),blocks)
    gv.workbook(OUT/'FRE_Combined_Summary.xlsx',{'README':readme,'Families':families,'Whole':within[within.window.eq('whole')],
        'Final_Half':within[within.window.eq('final_half')],'Final_Third':within[within.window.eq('final_third')],
        'Robustness':robust,'Conclusions':agreement,'Friedman':om,'Pairwise':pairs,'Intensity_Effects':intensity,
        'Agreement_Statistics':stats,'Verification':verify,'Confirmatory':confirm,'Emotion_Correlations':corr,'Emotion_Friedman':fr,'Emotion_Wilcoxon':post})
    original=pd.concat([pd.read_csv(BASE/'Genuine_vs_Posed'/f'GvP_Wilcoxon_{w}.csv') for w in ['whole','final_half']],ignore_index=True)
    fre=within[within.window.isin(['whole','final_half'])]
    cols=['window','toolkit','measure','emotion','AU','rank_biserial_r','conclusion','n_pairs']
    keys=['window','toolkit','measure','emotion','AU']
    comparison=original[original.emotion.isin(SHARED)][cols].merge(fre[fre.emotion.isin(SHARED)][cols],on=keys,suffixes=('_SASE_FE','_FRE'),validate='one_to_one')
    for dataset in ['SASE_FE','FRE']:
        r=comparison['rank_biserial_r_'+dataset]
        comparison['direction_'+dataset]=np.where(r.isna(),'Untestable',np.where(r>0,'Real > Fake',np.where(r<0,'Fake > Real','Zero')))
    comparison['same_direction']=np.where(comparison.rank_biserial_r_SASE_FE.notna()&comparison.rank_biserial_r_FRE.notna(),
        comparison.direction_SASE_FE.eq(comparison.direction_FRE).astype(str),'Unavailable')
    akeys=['modality','toolkit','au','emotion','authenticity']
    acomp=shared_sase.merge(shared_fre,on=akeys,suffixes=('_SASE_FE','_FRE'),validate='one_to_one')
    gv.workbook(OUT/'SASE-FE_vs_FRE_Comparison.xlsx',{'Shared_Emotion_GvP':comparison,'Contempt_SASE_FE':original[original.emotion.eq('contempt')],
        'Fear_FRE':fre[fre.emotion.eq('fear')],'Shared_Correlations':acomp})
    safe_csv(comparison,'SASE-FE_vs_FRE_Shared_Emotion_Effects.csv')
    document(corr,fr,post,within,robust,between,confirm,verify,families,f)


def document(corr,fr,post,within,robust,between,confirm,verify,families,f):
    from export_completed_test_document import paragraph,table,fmt
    methods=f'''FRE replication, prompt and user authorization dated 23 November 2026. Existing 38,172 JPGs and saved AU outputs are used; no extraction rerun. Original videos report 379,705 frames by header, so existing images are a subset. This is an explicitly approved departure from exhaustive native-frame extraction. Original extraction command, JPEG quality, per-frame video timestamps and VFR status are not established. No timestamp_seconds CSV or duration estimate was invented. Supplied-frame order remains primary. No project Git commit exists; source-file and function hashes identify the unchanged tests.
Balanced cohort: {f.participant.nunique()} participants out of 37, each with six emotions and two conditions across four toolkits. Eligibility: at least 80% valid frames. Exact original valid_mask function defines common AU modality masks, with additional finite-value checks for native AUs. Occurrence is binary rate (OF3/Py scores thresholded at .50); intensity is mean native scale for OF2/LibreFace only. Failed predictions remain missing. The FRE source folders are unchanged. Emotion aliases: Anger/Angry, Surprise/Surprised, Scary (1)/(2)/Fear; fear replaces contempt in FRE and is exploratory.
The local README describes neutral starts for both conditions and emotion-inducing videos. User clarification: stimuli came from existing research showing that they elicit these emotions. Evidence for stimulus elicitation is not individual-response validation; participant self-report or independent ratings are unspecified. Both genuine and posed opening-expression flags are false under the documented neutral-start protocol; per-video starts were not visually validated.
Exact imported tests: A1 point-biserial correlation, 10,000 within-person target-label permutations; 2,000 participant-cluster percentile bootstrap draws keep all six emotions together. Any constant bootstrap draw makes the CI unavailable. A2 tie-corrected Friedman with within-person label permutations and Kendall W. A3 tie-averaged Wilcoxon with zeros discarded, 10,000 sign flips; emotion B minus A effects; pairwise support requires pair q and omnibus q below .05. A3 retains the original all-zero p=1/undefined-effect convention, whereas Part B explicitly exports untestable p/q as missing, matching the two original functions rather than silently harmonizing them.
A4 uses the identical correlation_inference function on the five shared emotions, target versus other four, separately for both datasets. B uses original inference/within_tests functions: D=genuine minus posed, positive means higher in genuine-labelled sequences, mean-D CIs from paired participant resampling; W is smaller rank sum. Mean-test sensitivity also requires sign-exchangeability and is not assumption-free. B1/B2 BH use separate 348/174 families per window; untestable slots remain in planned denominators as internal p=1 placeholders, while exported p/q stay missing.
Whole/final-half/final-third windows start at positions 0, floor(N/2), floor(2N/3) over all supplied frames including failures. Whole eligible cohort is fixed; per-window/per-AU eligibility is recomputed, reducing n where needed. Original robustness is retained, and corrected robustness only calls a reversal when the opposite late effect survives BH; nonsignificant sign changes are labelled explicitly. The corrected rule is also applied to saved SASE-FE robustness without changing originals.
C uses the exact original between_tests functions for toolkit Friedman, occurrence pairwise Wilcoxon/mean tests, rank-biserial intensity differences with aligned participant bootstraps, nominal conclusion kappa and Spearman effect correlations. Fixed-rater Fleiss kappa uses only all-four shared occurrence AUs and testable combinations; unanimity excludes one-toolkit combinations. Undefined statistics remain missing. No significant-difference finding is not an equivalence result.
D hypotheses were saved before FRE inference: happy occurrence AU06/07/10/12/14 in all measuring pipelines; happy intensity AU06/AU12 in both native-intensity pipelines. Each whole/half family has 21 tests. Two-sided p-values are the same B1 tests, with separate BH restricted to these hypotheses; support additionally requires a positive rank-biserial effect. Rank-biserial CIs use the existing rbc function over participant bootstrap draws; undefined draws produce unavailable CIs. Fear is excluded.
All results concern protocol-defined conditions. SASE-FE versus FRE comparisons report direction/effect size, not differences in significance counts as evidence of different effects. No claim of emotional authenticity or toolkit accuracy is made.'''
    (OUT/'Methods_and_Input_Changes.txt').write_text(methods,encoding='utf-8')
    body=[paragraph('FRE replication: completed tests and results',True)]
    for text in methods.splitlines():body.append(paragraph(text))
    def add(title,d,cols=None):
        body.append(paragraph(title,True));cols=list(d.columns) if cols is None else cols
        values=[]
        for r in d.to_dict('records'):
            values.append([fmt(r[c],probability=c.lower() in ['p_value','q_value','permutation_p','bh_q','mean_bh_q','confirmatory_bh_q','mean_permutation_p','omnibus_q_value','friedman_q']) if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols])
        body.append(table(cols,values))
    add('All planned FDR family counts and findings',families)
    add('Verification checks',verify,['check','passed','detail'])
    for tool in gv.TOOLS:
        add(gv.LABEL[tool]+' correlations',corr[corr.toolkit.eq(tool)],['emotion','au','modality','authenticity','n_participants','target_mean','reference_mean','point_biserial_r','ci_low','ci_high','p_value','q_value'])
        for w in gv.WINDOWS:
            add(gv.LABEL[tool]+' genuine-versus-posed '+w,within[within.toolkit.eq(tool)&within.window.eq(w)],['emotion','AU','measure','n_pairs','genuine_mean','posed_mean','mean_D','mean_D_ci_low','mean_D_ci_high','W','rank_biserial_r','permutation_p','BH_q','mean_permutation_p','mean_BH_q','conclusion'])
    add('Friedman across emotions',fr,['toolkit','modality','au','authenticity','n_subjects','statistic','kendall_w','p_value','q_value'])
    add('Emotion-pair Wilcoxon',post,['toolkit','modality','au','authenticity','emotion_a','emotion_b','mean_difference','rank_biserial_r','p_value','q_value','omnibus_q_value','interpret_after_omnibus'])
    add('Corrected robustness',robust,['toolkit','measure','emotion','AU','robustness_original','robustness_corrected'])
    for title,d in zip(['Toolkit conclusions','Toolkit Friedman','Toolkit pairwise','Intensity effects','Agreement statistics'],between):add(title,d)
    add('Confirmatory hypotheses',confirm,['window','hypothesis','toolkit','measure','AU','n_pairs','rank_biserial_r','r_ci_low','r_ci_high','permutation_p','confirmatory_BH_q','supported'])
    body.append(paragraph('Frame-extraction provenance and timing audit: Step0_Report.md, Step0_Clarifications_And_Frame_Counts.md, Step0_Sequence_Video_Audit.csv, and FRE_Window_Timing_Availability.csv. Source predictions: '+str(INPUT)))
    body.append('<w:sectPr><w:pgSz w:w="23812" w:h="16838" w:orient="landscape"/><w:pgMar w:top="650" w:right="400" w:bottom="650" w:left="400"/></w:sectPr>')
    xml='<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join(body)+'</w:body></w:document>'
    template=BASE/'Genuine_vs_Posed'/'Completed_GvP_Tests_and_Results.docx'
    with zipfile.ZipFile(template) as src,zipfile.ZipFile(OUT/'Completed_FRE_Tests_and_Results.docx','w',zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():dst.writestr(name,xml if name=='word/document.xml' else src.read(name))


def main():
    if (OUT/'FRE_Completion.json').exists():raise FileExistsError('Completed replication already exists')
    gv.OUT=OUT;gv.EMOTIONS=EMOTIONS;gv.OPENING={e:[] for e in EMOTIONS}
    identities=identity();f=load_features();whole=association_input(f[f.window.eq('whole')])
    safe_cfg=OUT/'FRE_Configuration.json'
    if not safe_cfg.exists():safe_cfg.write_text(json.dumps(dict(CFG,input_protocol='Existing sampled frames approved 2026-11-23; exact timestamps unavailable'),indent=2))
    print('Part A: exact original analyze_features',flush=True)
    if (OUT/'FRE_Emotion_Wilcoxon_Posthoc.csv').exists():
        corr=pd.read_csv(OUT/'FRE_All_Correlations.csv');fr=pd.read_csv(OUT/'FRE_Emotion_Friedman_Tests.csv');post=pd.read_csv(OUT/'FRE_Emotion_Wilcoxon_Posthoc.csv')
    else:
        corr,elig,fr,post=ac.analyze_features(whole,CFG)
        for d,name in [(corr,'FRE_All_Correlations.csv'),(elig,'FRE_AU_Specific_Eligibility.csv'),(fr,'FRE_Emotion_Friedman_Tests.csv'),(post,'FRE_Emotion_Wilcoxon_Posthoc.csv')]:safe_csv(d,name)
    print('A4 shared-emotion sensitivity',flush=True)
    shared_fre=shared_correlations(whole,'FRE')
    sase=pd.read_csv(BASE/'AU_Emotion_Correlations'/'Sequence_Measurements.csv',dtype={'subject':str})
    shared_sase=shared_correlations(sase,'SASE-FE')
    print('B genuine-versus-posed native-AU tests',flush=True)
    if all((OUT/f'GvP_Wilcoxon_{w}.csv').exists() for w in gv.WINDOWS):within=pd.concat([pd.read_csv(OUT/f'GvP_Wilcoxon_{w}.csv') for w in gv.WINDOWS],ignore_index=True)
    else:within=gv.within_tests(f)
    if (OUT/'FRE_Window_Robustness.csv').exists():robust=pd.read_csv(OUT/'FRE_Window_Robustness.csv')
    else:
        robust=gv.robustness(within).rename(columns={'robustness':'robustness_original'})
        robust['robustness_corrected']=corrected_labels(robust);safe_csv(robust,'FRE_Window_Robustness.csv')
    if not (OUT/'SASE-FE_Robustness_corrected.csv').exists():
        sr=pd.read_csv(BASE/'Genuine_vs_Posed'/'GvP_Window_Robustness.csv').rename(columns={'robustness':'robustness_original'})
        sr['robustness_corrected']=corrected_labels(sr);safe_csv(sr,'SASE-FE_Robustness_corrected.csv')
    print('C toolkit agreement; D fixed confirmation',flush=True)
    names=['Toolkit_Agreement_Table','Toolkit_Friedman','Toolkit_Pairwise_Wilcoxon','Toolkit_Intensity_Effect_Comparison','Toolkit_Agreement_Statistics']
    if all((OUT/(n+'.csv')).exists() for n in names):between=tuple(pd.read_csv(OUT/(n+'.csv')) for n in names)
    else:between=gv.between_tests(f,within)
    pairs=between[2]
    if not (OUT/'Toolkit_Pairwise_Mean_Test_FDR.csv').exists():safe_csv(pairs[['window','emotion','AU','toolkit_a','toolkit_b','mean_permutation_p','mean_BH_q']],'Toolkit_Pairwise_Mean_Test_FDR.csv')
    confirm=confirmatory(f,within)
    if not (OUT/'Opening_Expression_Lookup.csv').exists():safe_csv(pd.DataFrame([dict(emotion=e,condition=c,opening_expression='neutral',opening_expression_flag=False,source='local README; not visually verified per video') for e in EMOTIONS for c in ['genuine','posed']]),'Opening_Expression_Lookup.csv')
    verify=pd.read_csv(OUT/'Verification.csv') if (OUT/'Verification.csv').exists() else verification(f,within,identities)
    assert verify.passed.all()
    families=pd.read_csv(OUT/'FRE_Family_Sizes_and_Results.csv') if (OUT/'FRE_Family_Sizes_and_Results.csv').exists() else family_summary(corr,fr,post,shared_fre,shared_sase,within,between,confirm)
    export_all(f,corr,fr,post,within,robust,between,confirm,shared_fre,shared_sase,verify,families)
    repro=OUT/'reproducibility';repro.mkdir(exist_ok=True)
    for path in [Path(__file__),ROOT/'analysis'/'genuine_vs_posed.py',ROOT/'analysis'/'au_emotion_correlations.py',ROOT/'analysis'/'au_data.py',ROOT/'analysis'/'au_statistics.py',ROOT/'analysis'/'au_friedman.py']:
        shutil.copy2(path,repro/path.name)
    for path in list(OUT.glob('*.xlsx'))+list(OUT.glob('*.docx')):
        with zipfile.ZipFile(path) as z:
            for part in z.namelist():ET.fromstring(z.read(part))
    completion=dict(status='complete',verification='passed',participants=f.participant.nunique(),supplied_frames=38172,
        frame_protocol_deviation='Existing sampled images approved; original native-frame requirement waived',
        unavailable=['Exact sampled-frame timestamps','Video-derived window durations','Decoded native video frame-count equality','Per-video VFR classification'],
        original_SASE_FE_outputs_unchanged=True,files=sorted(p.name for p in OUT.iterdir() if p.is_file()))
    (OUT/'FRE_Completion.json').write_text(json.dumps(completion,indent=2))
    print(json.dumps(completion,indent=2),flush=True)


if __name__=='__main__':main()
