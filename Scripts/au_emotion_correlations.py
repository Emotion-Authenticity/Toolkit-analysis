# Exploratory AU/category associations, extending the existing analysis entry point.
# Uses existing sequence features and validated frame outputs; no extraction imports.

from pathlib import Path
import csv,hashlib,importlib.util,json,re,shutil,zipfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import rankdata
from au_data import ROOT,HERE
from au_statistics import rng_for,adjust
from au_friedman import friedman_permutation

SUBMISSION=Path(r'C:\Users\nadai\Desktop\Four Toolkit Tests\supplementary_submission')
STATS=SUBMISSION.parent/'Statistics'
OUT=SUBMISSION/'AU_Emotion_Correlations'
TOOLS=['openface_2.2','openface_3.0','py-feat','libreface']
LABEL=dict(zip(TOOLS,['OpenFace 2.2','OpenFace 3.0','Py-Feat','LibreFace']))
EMOTIONS=['happy','sad','anger','disgust','surprise','contempt']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit_statistics():
    rows=[]
    for p in sorted(STATS.rglob('*')):
        if not p.is_file():continue
        if p.suffix.lower()!='.csv':raise ValueError('Additional Statistics format requires review: '+str(p))
        d=pd.read_csv(p)
        rows.append(dict(path=str(p),rows=len(d),columns=';'.join(d.columns),sha256=sha(p),mtime_ns=p.stat().st_mtime_ns,
            contains_requested_correlations='point_biserial_r' in d or 'target_category' in d))
    if any(r['contains_requested_correlations'] for r in rows):raise ValueError('Existing AU-category correlations found; inspect before calculating')
    pd.DataFrame(rows).to_csv(OUT/'Statistics_Source_Audit.csv',index=False)
    return rows


def au_mapping():
    exported=pd.read_csv(ROOT/'results_revision'/'step0_exported_au_columns.csv')
    rows=[]
    for r in exported.itertuples():
        for c in r.au_columns.split(';'):
            modality='intensity' if c.endswith(('_r','_intensity')) else 'occurrence'
            n=int(re.search(r'\d+',c).group())
            rows.append(dict(toolkit=r.toolkit,modality=modality,au=f'AU{n:02d}',raw_column=c))
    mapping=pd.DataFrame(rows)
    assert mapping.groupby('modality').size().to_dict()=={'intensity':29,'occurrence':58}
    assert not mapping.duplicated(['toolkit','modality','au']).any()
    return mapping


def category_order(cfg):return [(e,a) for e in cfg['emotions'] for a in ['genuine','posed']]


def build_measurements(cfg):
    cache=ROOT/'results_revision'/'revision_sequence_features.csv'
    base=pd.read_csv(cache,dtype={'subject':str})
    base=base[base.scenario.eq('primary')&base.feature.eq('aggregate')]
    # Require complete original eligible 12-category blocks, common to all tools
    # and both modalities. This yields 49 balanced participants in this dataset.
    complete=[]
    for subject,d in base.groupby('subject'):
        valid=d[d.eligible]
        if len(valid)==12*(4*5+2*12):complete.append(subject)
    people=sorted(complete);assert len(people)==49
    manifest=pd.read_csv(ROOT/'results_revision'/'sequence_manifest_wide.csv',dtype={'subject':str})
    sequences=manifest[manifest.subject.isin(people)].to_dict('records')
    assert len(sequences)==49*12
    mapping=au_mapping();mapping.to_csv(OUT/'AU_Columns_Used.csv',index=False)
    rows=[];sources=[dict(path=str(cache),sha256=sha(cache),purpose='Reuse existing shared-AU sequence summaries')]
    records=base[base.subject.isin(people)]
    for r in records.itertuples():
        rows.append(dict(subject=r.subject,emotion=r.emotion,authenticity=r.authenticity,relative_folder=r.relative_folder,
            toolkit=r.toolkit,modality=r.modality,au=r.au,value=r.value,coverage=r.coverage,eligible=True,
            summary_source='existing_sequence_summary'))
    for tool in TOOLS:
        known=set(zip(records[records.toolkit.eq(tool)].modality,records[records.toolkit.eq(tool)].au))
        extras=mapping[mapping.toolkit.eq(tool)&~mapping[['modality','au']].apply(tuple,axis=1).isin(known)]
        occ=extras[extras.modality.eq('occurrence')];inten=extras[extras.modality.eq('intensity')]
        for j,s in enumerate(sequences,1):
            rel=s['relative_folder']
            path=HERE/'harmonized_frame_level_data'/tool/rel/'frames.csv.gz'
            cols=['image_filename','frame_index','occurrence_valid']+occ.raw_column.tolist()
            if len(inten):cols+=['intensity_valid']
            d=pd.read_csv(path,usecols=cols,dtype={'image_filename':str})
            assert len(d)==s['n_original_frames'] and not d.image_filename.duplicated().any()
            assert d.frame_index.tolist()==list(range(1,len(d)+1))
            sources.append(dict(path=str(path),sha256=sha(path),purpose='Reuse original frame validity and additional AU outputs'))
            rawint=None
            if len(inten):
                ipath=ROOT/tool/rel/'aus.csv'
                rawint=pd.read_csv(ipath,usecols=['image_filename']+inten.raw_column.tolist(),dtype={'image_filename':str})
                assert rawint.image_filename.tolist()==d.image_filename.tolist()
                sources.append(dict(path=str(ipath),sha256=sha(ipath),purpose='Additional OF2 intensity columns absent from harmonized cache'))
            for m in extras.itertuples():
                valid=d[m.modality+'_valid'].to_numpy(bool)
                values=(d if m.modality=='occurrence' else rawint)[m.raw_column].to_numpy(float)
                valid=valid&np.isfinite(values)
                if m.modality=='occurrence' and tool in ['openface_3.0','py-feat']:values=(values>=cfg['primary_threshold']).astype(float)
                coverage=float(valid.mean())
                rows.append(dict(subject=s['subject'],emotion=s['emotion'],authenticity=s['authenticity'],relative_folder=rel,
                    toolkit=tool,modality=m.modality,au=m.au,value=float(values[valid].mean()) if valid.any() else np.nan,
                    coverage=coverage,eligible=bool(valid.any() and coverage>=cfg['minimum_valid_frame_coverage']),summary_source='additional_AU_summary_from_existing_predictions'))
            if j%100==0:print(f'Additional AU summaries: {tool} {j}/{len(sequences)} sequences',flush=True)
    f=pd.DataFrame(rows)
    assert len(f)==49*12*87 and not f.duplicated(['subject','emotion','authenticity','toolkit','modality','au']).any()
    f.to_csv(OUT/'Sequence_Measurements.csv',index=False)
    pd.DataFrame(sources).to_csv(OUT/'Input_Provenance.csv',index=False)
    allpeople=sorted(manifest.subject.unique())
    pd.DataFrame([dict(subject=p,in_balanced_cohort=p in people,
        reason='All 12 original sequence categories eligible' if p in people else 'Incomplete original eligible 12-category block; participant 33 contempt pair fails original coverage rule') for p in allpeople]).to_csv(OUT/'Participant_Cohort.csv',index=False)
    return f


def point_biserial_categories(x):
    # Rows=participants; columns=categories; one sequence summary per cell.
    x=np.asarray(x,float);k=x.shape[-1]
    mean=x.mean(axis=(-2,-1));variance=np.maximum(0,(x*x).mean(axis=(-2,-1))-mean*mean)
    target=x.mean(axis=-2)
    denom=np.sqrt((k-1)*variance)
    r=np.divide(target-mean[...,None],denom[...,None],out=np.full_like(target,np.nan),where=denom[...,None]>0)
    return r


def correlation_inference(x,cfg,*keys):
    x=np.asarray(x,float);n,k=x.shape
    if n<2 or not np.isfinite(x).all():raise ValueError('Complete finite participant blocks required')
    r=point_biserial_categories(x)
    mean=x.mean();var=max(0.,float((x*x).mean()-mean*mean));denom=np.sqrt((k-1)*var)
    rng=rng_for(cfg['seed'],'AU_category_cluster_bootstrap',*keys)
    indices=rng.integers(0,n,size=(cfg['bootstrap_resamples'],n))
    boot=point_biserial_categories(x[indices])
    defined=np.isfinite(boot).all(axis=1)
    if defined.all() and np.isfinite(r).all():low,high=np.quantile(boot,[.025,.975],axis=0)
    else:low=high=np.full(k,np.nan)
    rng=rng_for(cfg['seed'],'AU_category_within_participant_permutation',*keys)
    exceed=np.zeros(k,int)
    if denom>0:
        for start in range(0,cfg['permutations'],1000):
            count=min(1000,cfg['permutations']-start)
            # Under the null, the positive target indicator can occupy any of
            # the category positions within each participant, one positive per person.
            positions=rng.integers(0,k,size=(count,n))
            selected=x[np.arange(n)[None,:],positions]
            null=(selected.mean(axis=1)-mean)/denom
            exceed+=(np.abs(null[:,None])>=np.abs(r)[None,:]-1e-14).sum(axis=0)
        p=(exceed+1)/(cfg['permutations']+1)
    else:p=np.full(k,np.nan)
    return dict(r=r,ci_low=low,ci_high=high,p=p,valid_bootstrap_resamples=int(defined.sum()))


def analyze_features(f,cfg):
    rows=[];eligibility=[];omnibus=[];posthoc=[]
    for (modality,tool,au,condition),d in f.groupby(['modality','toolkit','au','authenticity'],sort=False):
        good=d.groupby('subject').eligible.all()
        selected=good[good].index
        wide=d[d.subject.isin(selected)].pivot(index='subject',columns='emotion',values='value').reindex(columns=cfg['emotions']).sort_index()
        assert not wide.isna().any().any()
        x=wide.to_numpy(float);result=correlation_inference(x,cfg,modality,tool,au,condition)
        eligibility.append(dict(modality=modality,toolkit=tool,au=au,authenticity=condition,n_balanced_participants=len(good),n_included=len(wide),n_excluded_for_additional_AU_coverage=int((~good).sum())))
        fr=friedman_permutation(x,cfg,'within_condition_emotion',modality,tool,au,condition)
        fr['n_emotions']=fr.pop('n_toolkits')
        for i,e in enumerate(cfg['emotions']):fr['mean_rank_'+e]=fr.pop('mean_rank_'+str(i),np.nan)
        omnibus.append(dict(modality=modality,toolkit=tool,au=au,authenticity=condition,**fr))
        for ia,ib in combinations(range(6),2):
            posthoc.append(dict(modality=modality,toolkit=tool,au=au,authenticity=condition,
                emotion_a=cfg['emotions'][ia],emotion_b=cfg['emotions'][ib],
                **signed_rank_inference(x[:,ia],x[:,ib],cfg,modality,tool,au,condition,cfg['emotions'][ia],cfg['emotions'][ib])))
        for i,emotion in enumerate(cfg['emotions']):
            target_mean=float(x[:,i].mean());rest_mean=float(np.delete(x,i,axis=1).mean())
            rows.append(dict(modality=modality,toolkit=tool,au=au,emotion=emotion,authenticity=condition,
                target_category=emotion+'_'+condition,comparison='Target emotion versus other five emotions within the same condition',
                n_participants=len(wide),n_sequences=x.size,n_target_sequences=len(wide),n_reference_sequences=len(wide)*5,
                target_mean=target_mean,reference_mean=rest_mean,point_biserial_r=float(result['r'][i]),
                ci_low=float(result['ci_low'][i]),ci_high=float(result['ci_high'][i]),p_value=float(result['p'][i]),
                seed=cfg['seed'],permutations=cfg['permutations'],bootstrap_resamples=cfg['bootstrap_resamples'],
                valid_bootstrap_resamples=result['valid_bootstrap_resamples'],
                status='constant_AU_measurement' if not np.isfinite(result['r'][i]) else 'CI_undefined_in_bootstrap_draw' if not np.isfinite(result['ci_low'][i]) else 'ok'))
    result=pd.DataFrame(rows);result['q_value']=np.nan
    for modality,planned in [('occurrence',696),('intensity',348)]:
        idx=result.index[result.modality.eq(modality)];assert len(idx)==planned
        result.loc[idx,'q_value']=adjust(result.loc[idx,'p_value'])
        result.loc[idx,'planned_FDR_family_size']=planned
        result.loc[idx,'defined_FDR_family_size']=result.loc[idx,'p_value'].notna().sum()
    result['significant_FDR']=result.q_value.lt(.05)
    result['emotion']=pd.Categorical(result.emotion,categories=cfg['emotions'],ordered=True)
    result['authenticity']=pd.Categorical(result.authenticity,categories=['genuine','posed'],ordered=True)
    result['toolkit']=pd.Categorical(result.toolkit,categories=TOOLS,ordered=True)
    result=result.sort_values(['emotion','authenticity','toolkit','au'],kind='stable')
    omnibus=pd.DataFrame(omnibus);posthoc=pd.DataFrame(posthoc)
    for table,expected in [(omnibus,{'occurrence':116,'intensity':58}),(posthoc,{'occurrence':1740,'intensity':870})]:
        table['q_value']=np.nan
        for modality,idx in table.groupby('modality').groups.items():
            assert len(idx)==expected[modality]
            table.loc[idx,'q_value']=adjust(table.loc[idx,'p_value'])
        table['significant_FDR']=table.q_value.lt(.05)
    key=['modality','toolkit','au','authenticity']
    posthoc=posthoc.merge(omnibus[key+['q_value']].rename(columns={'q_value':'omnibus_q_value'}),on=key,validate='many_to_one')
    posthoc['interpret_after_omnibus']=posthoc.significant_FDR&posthoc.omnibus_q_value.lt(.05)
    for table in [omnibus,posthoc]:
        table['toolkit']=pd.Categorical(table.toolkit,categories=TOOLS,ordered=True)
        table['authenticity']=pd.Categorical(table.authenticity,categories=['genuine','posed'],ordered=True)
    omnibus=omnibus.sort_values(['modality','toolkit','authenticity','au'])
    posthoc['emotion_a']=pd.Categorical(posthoc.emotion_a,categories=cfg['emotions'],ordered=True)
    posthoc['emotion_b']=pd.Categorical(posthoc.emotion_b,categories=cfg['emotions'],ordered=True)
    posthoc=posthoc.sort_values(['emotion_a','emotion_b','toolkit','authenticity','au'])
    return result,pd.DataFrame(eligibility),omnibus,posthoc


def signed_rank_inference(a,b,cfg,*keys):
    # Two-sided Wilcoxon signed-rank statistic with explicit sign-flip p.
#
    # Zero differences omitted; average ranks for tied magnitudes. The test null
    # assumes a paired-difference distribution symmetric about zero.
    #
    a,b=np.asarray(a,float),np.asarray(b,float);d=b-a
    nonzero=d[d!=0];n=len(nonzero)
    base=dict(n_participants=len(d),n_nonzero=n,n_zero_differences=int((d==0).sum()),mean_a=float(a.mean()),
        mean_b=float(b.mean()),mean_difference=float(d.mean()),median_paired_difference=float(np.median(d)),difference_direction='emotion_b_minus_emotion_a')
    if n==0:return dict(base,wilcoxon_statistic=0.,rank_biserial_r=np.nan,p_value=1.,status='all_paired_differences_zero')
    ranks=rankdata(np.abs(nonzero),method='average')
    plus=float(ranks[nonzero>0].sum());minus=float(ranks[nonzero<0].sum());observed=abs(plus-minus)
    rng=rng_for(cfg['seed'],'within_condition_Wilcoxon',*keys);exceed=0
    for start in range(0,cfg['permutations'],1000):
        count=min(1000,cfg['permutations']-start)
        null=(rng.choice([-1,1],size=(count,n))*ranks).sum(axis=1)
        exceed+=int((np.abs(null)>=observed-1e-14).sum())
    return dict(base,wilcoxon_statistic=min(plus,minus),rank_biserial_r=(plus-minus)/(plus+minus),
        p_value=(exceed+1)/(cfg['permutations']+1),status='ok')


def export_results(result,cfg):
    fmtpath=ROOT/'results_revision'/'tables'/'export_manuscript_tables.py'
    spec=importlib.util.spec_from_file_location('correlation_presentation',fmtpath);fmt=importlib.util.module_from_spec(spec);spec.loader.exec_module(fmt)
    blocks={};titles={}
    for modality in ['occurrence','intensity']:
        d=result[result.modality.eq(modality)]
        d.to_csv(OUT/(modality+'_correlations.csv'),index=False)
        titles[modality]=(modality.title()+' AU/category correlations',
            'Point-biserial correlations compare each target emotion with the other five emotions separately within genuine and posed conditions using participant-level uncertainty.')
        rows=[]
        for r in d.itertuples():
            unit=100 if modality=='occurrence' else 1
            rows.append([r.emotion.title(),r.authenticity.title(),r.au,LABEL[str(r.toolkit)],r.n_participants,r.n_sequences,
                fmt.number(r.target_mean,unit),fmt.number(r.reference_mean,unit),fmt.number(r.point_biserial_r),
                fmt.interval(pd.Series(r._asdict()),'ci_low','ci_high'),fmt.prob(r.p_value),fmt.prob(r.q_value),r.status.replace('_',' ')])
        blocks[modality]=[('All exported AUs — emotion versus other five emotions in the same condition',
            ['Emotion','Protocol condition','AU','Toolkit','Participants','Sequences','Target mean (%)' if modality=='occurrence' else 'Target intensity mean',
             'Other categories mean (%)' if modality=='occurrence' else 'Other categories intensity mean','Point-biserial r','95% participant-bootstrap CI','Permutation p','BH q','Status'],rows)]
    fr=pd.read_csv(OUT/'Emotion_Friedman_Tests.csv')
    titles['friedman']=('Friedman tests across six emotions','Each AU is compared across six repeated emotion measurements separately in genuine and posed conditions, with participant-label permutation p-values and BH correction by modality.')
    blocks['friedman']=[('Within-condition six-emotion omnibus tests',
        ['Measurement','Toolkit','Condition','AU','Participants','Friedman chi-square','Kendall W','Permutation p','BH q','Status'],
        [[r.modality.title(),LABEL[r.toolkit],r.authenticity.title(),r.au,r.n_subjects,fmt.number(r.statistic),fmt.number(r.kendall_w),fmt.prob(r.p_value),fmt.prob(r.q_value),r.status.replace('_',' ')] for r in fr.itertuples()])]
    ph=pd.read_csv(OUT/'Emotion_Wilcoxon_Posthoc.csv')
    titles['wilcoxon']=('Wilcoxon emotion-pair post-hoc tests','All 15 emotion pairs are evaluated within each AU and condition; interpret a pairwise finding only when its full-family BH q and corresponding omnibus q are both below .050.')
    blocks['wilcoxon']=[('Mean differences and rank-biserial direction: emotion B minus emotion A',
        ['Measurement','Toolkit','Condition','AU','Emotion A','Emotion B','Participants','Zero differences','Wilcoxon statistic','Rank-biserial r','Mean A','Mean B','Mean difference B minus A','Median paired difference','Permutation p','BH q','Omnibus BH q','Passes both criteria','Status'],
        [[r.modality.title(),LABEL[r.toolkit],r.authenticity.title(),r.au,r.emotion_a.title(),r.emotion_b.title(),r.n_participants,r.n_zero_differences,
          fmt.number(r.wilcoxon_statistic),fmt.number(r.rank_biserial_r),fmt.number(r.mean_a),fmt.number(r.mean_b),fmt.number(r.mean_difference),fmt.number(r.median_paired_difference),
          fmt.prob(r.p_value),fmt.prob(r.q_value),fmt.prob(r.omnibus_q_value),'Yes' if r.interpret_after_omnibus else 'No',r.status.replace('_',' ')] for r in ph.itertuples()])]
    # Reuse the already validated OOXML presentation functions; no statistics.
    # Writer's schema is submission-specific, so use the generic formatter's
    # workbook with just these two sheets, then replace its fixed README text.
    fmt.OUT=OUT;fmt.SHEETS=titles
    # Its standard README includes S7-specific wording; construct a truthful
    # README as an explicit first table instead of using that standard README.
    custom_workbook(fmt,blocks,titles,cfg)


def custom_workbook(fmt,blocks,titles,cfg):
    NS,REL=fmt.NS,fmt.REL
    names=['README']+list(titles);book=ET.Element('{'+NS+'}workbook');sheets=fmt.node(book,'sheets')
    relationships=ET.Element('Relationships',{'xmlns':'http://schemas.openxmlformats.org/package/2006/relationships'})
    package=ET.Element('Relationships',{'xmlns':'http://schemas.openxmlformats.org/package/2006/relationships'})
    ET.SubElement(package,'Relationship',Id='rId1',Type=REL+'/officeDocument',Target='xl/workbook.xml')
    types=ET.Element('Types',{'xmlns':'http://schemas.openxmlformats.org/package/2006/content-types'})
    for extension,kind in [('rels','application/vnd.openxmlformats-package.relationships+xml'),('xml','application/xml')]:ET.SubElement(types,'Default',Extension=extension,ContentType=kind)
    for path,kind in [('/xl/workbook.xml','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml'),('/xl/styles.xml','application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml')]:ET.SubElement(types,'Override',PartName=path,ContentType=kind)
    readme=[('Definition and inference',['Item','Value'],[
        ['Target','Each emotion versus the other five, analyzed separately in genuine and posed conditions'],
        ['Measurement','Sequence occurrence proportions at threshold 0.500; mean AU intensity separately'],
        ['Cohort','49 participants with 12 eligible sequences each; original participant 33 excluded from this balanced analysis'],
        ['Bootstrap','2000 participant-cluster resamples preserving all six emotions within each condition'],
        ['Permutation','10000 within-participant reassignments among six emotions; assumes emotion exchangeability under the null'],
        ['FDR','696 occurrence tests; 348 intensity tests, separate pooled BH families; undefined tests reported'],
        ['Friedman','116 occurrence and 58 intensity tests; separate BH families'],
        ['Wilcoxon','1740 occurrence and 870 intensity post-hoc tests; full-family correction, with omnibus gate for interpretation'],
        ['Seed',str(cfg['seed'])],['Interpretation','Positive r means higher AU measurements in the target category, not emotional authenticity or AU estimation accuracy'],
        ['Extraction','No extraction rerun; all shared-AU summaries reused, only additional-AU summaries formed from existing predictions']])]
    with zipfile.ZipFile(OUT/'AU_Emotion_Correlations.xlsx','w',zipfile.ZIP_DEFLATED) as archive:
        for i,name in enumerate(names,1):
            fmt.node(sheets,'sheet',{'name':name,'sheetId':str(i),'{'+REL+'}id':f'rId{i}'})
            ET.SubElement(relationships,'Relationship',Id=f'rId{i}',Type=REL+'/worksheet',Target=f'worksheets/sheet{i}.xml')
            ET.SubElement(types,'Override',PartName=f'/xl/worksheets/sheet{i}.xml',ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml')
            title,caption=('AU / emotion-condition association analysis','Correlations describe protocol-category associations using existing AU measurements, with no extraction rerun.') if name=='README' else titles[name]
            content,count=fmt.worksheet(title,caption,readme if name=='README' else blocks[name]);archive.writestr(f'xl/worksheets/sheet{i}.xml',content)
        ET.SubElement(relationships,'Relationship',Id=f'rId{len(names)+1}',Type=REL+'/styles',Target='styles.xml')
        for path,data in [('xl/workbook.xml',fmt.xml(book)),('xl/styles.xml',fmt.styles()),('xl/_rels/workbook.xml.rels',ET.tostring(relationships)),('_rels/.rels',ET.tostring(package)),('[Content_Types].xml',ET.tostring(types))]:archive.writestr(path,data)


def figures(result,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    display_categories=[(e,a) for a in ['genuine','posed'] for e in cfg['emotions']]
    categories=[e+'_'+a for e,a in display_categories]
    for (modality,tool),d in result.groupby(['modality','toolkit'],observed=True):
        table=d.pivot(index='au',columns='target_category',values='point_biserial_r').reindex(columns=categories)
        q=d.pivot(index='au',columns='target_category',values='q_value').reindex(index=table.index,columns=categories)
        fig,ax=plt.subplots(figsize=(15,max(5,len(table)*.38)))
        im=ax.imshow(table.to_numpy(),vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
        ax.set_xticks(range(12),[e.title()+'\n'+a.title() for e,a in display_categories],fontsize=9)
        ax.axvline(5.5,color='black',linewidth=1.5)
        ax.set_yticks(range(len(table)),table.index)
        for i in range(len(table)):
            for j in range(12):
                v=table.iloc[i,j]
                if np.isfinite(v):ax.text(j,i,f'{v:.3f}'+('*' if q.iloc[i,j]<.05 else ''),ha='center',va='center',fontsize=7,color='white' if abs(v)>.55 else 'black')
        ax.set_title(LABEL[str(tool)]+' — '+modality+'\nEach emotion versus other five within the same condition; * BH q < .050')
        fig.colorbar(im,ax=ax,label='Point-biserial correlation r');fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(OUT/(str(tool)+'_'+modality+'_correlations.'+ext),dpi=220,bbox_inches='tight')
        plt.close(fig)


def write_report(result,cfg):
    strongest=[]
    for (modality,emotion,auth,tool),d in result.groupby(['modality','emotion','authenticity','toolkit'],observed=True,sort=False):
        positive=d[d.point_biserial_r.gt(0)]
        if len(positive):strongest.append(positive.loc[positive.point_biserial_r.idxmax()].to_dict())
    pd.DataFrame(strongest).to_csv(OUT/'Strongest_Positive_Association_By_Category.csv',index=False)
    summary=result.groupby(['modality','toolkit'],observed=True).agg(tests=('point_biserial_r','size'),defined=('point_biserial_r','count'),significant_FDR=('significant_FDR','sum')).reset_index()
    summary.to_csv(OUT/'Association_Test_Summary.csv',index=False)
    text=[f'AU/category correlations completed. Seed {cfg["seed"]}; {cfg["permutations"]} permutations; {cfg["bootstrap_resamples"]} participant-cluster bootstrap resamples.',
        'The six emotions are analyzed separately within genuine and posed conditions. Each AU is correlated with a binary indicator for one emotion (1 = target, 0 = other five emotions within that same condition). Correlations use sequence-level summaries, not individual frames. Positive r means higher measurements for that emotion relative to the other five; negative r means lower measurements.',
        'All exported AUs are included: 58 toolkit/AU occurrence combinations (696 tests) and 29 intensity combinations (348 tests). OpenFace 3 and Py-Feat scores are thresholded at >=0.500 for occurrence, as in the original analysis. Binary occurrence is unchanged. Intensity is analyzed on its original nominal scale.',
        'The balanced cohort has 49 participants and 588 sequences: every participant contributes all 12 original eligible categories. Participant 33 lacks an eligible original contempt pair and is excluded entirely from this new balanced analysis, including ten otherwise eligible sequences. Earlier analyses and results remain unchanged. Additional-AU coverage exclusions, if any, are recorded per AU.',
        'The coefficient is the ordinary point-biserial/Pearson correlation between emotion membership and AU measurement. Bootstrap samples resample participants with replacement, retaining all six emotions within the analyzed condition. No independent-frame or independent-sequence parametric p-values are used. Correlations are not first estimated from six points per participant and then averaged.',
        'Permutation p-values reassign the target indicator to one of six emotion positions within each participant, preserving one target observation per person. The six emotion tests for a given AU/condition share a marginal null sample. This assumes within-participant emotion exchangeability under the null; these exploratory tests are not randomized-protocol causal tests.',
        'BH-FDR pools all occurrence tests across toolkits/AUs/categories (planned 696) and separately all intensity tests (planned 348). Undefined constant-variable tests are labeled and omitted by the original finite-value BH implementation. If any bootstrap draw has undefined r, no CI is imputed.',
        summary.to_string(index=False),
        'Interpretation: a category association may reflect emotion, elicitation protocol, initial expression, or sequence composition. It is not a genuine-versus-posed contrast within that emotion, a calibrated emotion probability, evidence of emotional authenticity, or proof of AU accuracy. Positive associations need not be unique to a category.',
        'New Friedman tests compare six emotions within each toolkit/AU/condition: 116 occurrence and 58 intensity omnibus tests, BH separately by modality. They are different from the original Friedman comparisons of four toolkits. Kendall W is reported. Existing genuine-versus-posed tests are reused, not rerun.',
        'Wilcoxon post-hoc tests compare all 15 emotion pairs within each AU/condition. Use average ranks for tied magnitudes and omit zero differences. Two-sided sign-flip p-values use exactly 10000 draws. Rank-biserial r is reported; undefined all-zero cases are labeled. BH uses the full planned 1740 occurrence or 870 intensity pairwise family, without shrinking correction after omnibus selection. Interpret a pair as a post-hoc finding only if its pairwise q and its omnibus q are both below .05.',
        'Wilcoxon tests a symmetric paired-difference null, not a distribution-free median difference without further assumptions. There is no separate neutral baseline, so above-neutral activation is not tested. Duration in seconds and physical-time AUC cannot be established from the supplied frames. McNemar/peak-frame and frame-level mixed models are not required for these aggregated-data questions. Adding only a participant random intercept would not fully model within-sequence serial dependence.',
        'Method references: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html ; https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html . Primary p-values here use the documented permutation procedures rather than the asymptotic chi-square approximation alone.',
        'All original Statistics files remain unchanged. Source summaries for the original five occurrence AUs and 12 intensity AUs were reused; only additional-AU sequence summaries were constructed from existing validated predictions. No extraction or previous statistical result was rerun.']
    (OUT/'README.txt').write_text('\n\n'.join(text),encoding='utf-8')


def refresh_presentation():
    # Read completed results; never repeats permutation/bootstrap inference.
    cfg=json.loads((OUT/'Configuration.json').read_text())
    result=pd.read_csv(OUT/'All_Correlations.csv')
    fr=pd.read_csv(OUT/'Emotion_Friedman_Tests.csv');ph=pd.read_csv(OUT/'Emotion_Wilcoxon_Posthoc.csv')
    assert len(result)==1044 and len(fr)==174 and len(ph)==2610
    assert result.n_participants.eq(49).all() and result.n_sequences.eq(294).all()
    assert result.n_target_sequences.eq(49).all() and result.n_reference_sequences.eq(245).all()
    assert not result.duplicated(['modality','toolkit','au','emotion','authenticity']).any()
    assert result.point_biserial_r.between(-1,1).all()
    for table,counts in [(result,{'occurrence':696,'intensity':348}),(fr,{'occurrence':116,'intensity':58}),(ph,{'occurrence':1740,'intensity':870})]:
        for modality,block in table.groupby('modality'):
            assert len(block)==counts[modality]
            np.testing.assert_allclose(block.q_value,adjust(block.p_value),atol=1e-12,equal_nan=True)
    for tool in TOOLS:
        folder=OUT/tool;folder.mkdir(exist_ok=True)
        for modality in ['occurrence','intensity']:
            d=result[result.toolkit.eq(tool)&result.modality.eq(modality)]
            if len(d):d.to_csv(folder/(modality+'_correlations.csv'),index=False)
        fr[fr.toolkit.eq(tool)].to_csv(folder/'friedman_across_emotions.csv',index=False)
        ph[ph.toolkit.eq(tool)].to_csv(folder/'wilcoxon_emotion_pairs.csv',index=False)
    example=result[result.modality.eq('occurrence')&result.emotion.eq('happy')&result.au.eq('AU12')]
    example.to_csv(OUT/'AU12_Happiness_Example.csv',index=False)
    summary=[]
    for name,table,flag in [('Emotion correlations',result,'significant_FDR'),('Friedman across emotions',fr,'significant_FDR'),('Wilcoxon with omnibus gate',ph,'interpret_after_omnibus')]:
        for (modality,condition),d in table.groupby(['modality','authenticity']):
            summary.append(dict(analysis=name,modality=modality,condition=condition,tests=len(d),significant=int(d[flag].sum())))
    pd.DataFrame(summary).to_csv(OUT/'Complete_Test_Summary.csv',index=False)
    export_results(result,cfg);figures(result,cfg);write_report(result,cfg)
    with zipfile.ZipFile(OUT/'AU_Emotion_Correlations.xlsx') as archive:
        assert archive.testzip() is None
        ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
        workbook=ET.fromstring(archive.read('xl/workbook.xml'))
        names=[s.attrib['name'] for s in workbook.findall('{'+ns+'}sheets/{'+ns+'}sheet')]
        assert names==['README','occurrence','intensity','friedman','wilcoxon']
        for name in archive.namelist():
            if name.endswith('.xml'):assert not ET.fromstring(archive.read(name)).findall('.//{'+ns+'}f')
    audit=pd.read_csv(OUT/'Statistics_Source_Audit.csv')
    for r in audit.itertuples():
        p=Path(r.path);assert sha(p)==r.sha256 and p.stat().st_mtime_ns==r.mtime_ns
    repro=OUT/'reproducibility'
    for name in ['au_emotion_correlations.py','au_statistics.py','au_data.py','au_friedman.py','au_between_toolkits.py']:shutil.copy2(HERE/name,repro/name)
    shutil.copy2(HERE/'tests'/'test_au_emotion_correlations.py',repro/'test_au_emotion_correlations.py')
    (OUT/'Analysis_Validation.json').write_text(json.dumps(dict(status='passed',within_condition_reference_emotions=5,
        participants_per_analysis=49,sequences_per_condition=294,correlations=1044,friedman_tests=174,wilcoxon_tests=2610,
        workbook_formulas=0,original_Statistics_files_unchanged=len(audit),presentation_refresh_only=True),indent=2))
    print('Presentation and validation complete; no statistical tests repeated.',flush=True)
    return 0


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'Analysis_Status.json').exists() and json.loads((OUT/'Analysis_Status.json').read_text()).get('status')=='complete':
        print('Existing completed correlations found; no duplicate calculation.',flush=True);return 0
    cfg=json.loads((HERE/'analysis_config.json').read_text())
    audit=audit_statistics()
    if (OUT/'Configuration.json').exists():assert json.loads((OUT/'Configuration.json').read_text())==cfg
    (OUT/'Configuration.json').write_text(json.dumps(cfg,indent=2))
    if (OUT/'Sequence_Measurements.csv').exists():
        f=pd.read_csv(OUT/'Sequence_Measurements.csv',dtype={'subject':str});assert len(f)==49*12*87
    else:f=build_measurements(cfg)
    if (OUT/'All_Correlations.csv').exists() and (OUT/'AU_Specific_Eligibility.csv').exists() and (OUT/'Emotion_Friedman_Tests.csv').exists() and (OUT/'Emotion_Wilcoxon_Posthoc.csv').exists():
        result=pd.read_csv(OUT/'All_Correlations.csv');eligibility=pd.read_csv(OUT/'AU_Specific_Eligibility.csv')
        print('Reusing completed correlation statistics; only finishing presentation.',flush=True)
    else:
        print('Computing new AU/category correlations from saved sequence measurements.',flush=True)
        result,eligibility,omnibus,posthoc=analyze_features(f,cfg)
        result.to_csv(OUT/'All_Correlations.csv',index=False);eligibility.to_csv(OUT/'AU_Specific_Eligibility.csv',index=False)
        omnibus.to_csv(OUT/'Emotion_Friedman_Tests.csv',index=False);posthoc.to_csv(OUT/'Emotion_Wilcoxon_Posthoc.csv',index=False)
    assert len(result)==1044
    export_results(result,cfg);figures(result,cfg);write_report(result,cfg)
    integrity=[]
    for r in audit:
        p=Path(r['path']);unchanged=sha(p)==r['sha256'] and p.stat().st_mtime_ns==r['mtime_ns'];assert unchanged
        integrity.append(dict(path=str(p),unchanged=unchanged,sha256=r['sha256']))
    pd.DataFrame(integrity).to_csv(OUT/'Original_Statistics_Integrity.csv',index=False)
    repro=OUT/'reproducibility';repro.mkdir(exist_ok=True)
    for name in ['au_emotion_correlations.py','au_statistics.py','au_data.py','au_friedman.py','au_between_toolkits.py']:shutil.copy2(HERE/name,repro/name)
    (OUT/'Analysis_Status.json').write_text(json.dumps(dict(status='complete',seed=cfg['seed'],occurrence_tests=696,intensity_tests=348,participants=49,extraction_rerun=False),indent=2))
    print('AU/category association analysis complete.',flush=True)
    return 0
