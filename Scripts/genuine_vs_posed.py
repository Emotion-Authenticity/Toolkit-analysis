# Native-AU paired SASE-FE contrasts, extending existing validated aggregations.
# No extraction imports. Outputs are isolated from all earlier analyses.

from pathlib import Path
from itertools import combinations
import argparse, csv, hashlib, importlib.util, json, shutil, zipfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import fleiss_kappa
from au_statistics import rng_for
from au_friedman import friedman_permutation
from au_emotion_correlations import au_mapping

ROOT=Path(__file__).resolve().parents[1]
SUBMISSION=Path(r'C:\Users\nadai\Desktop\Four Toolkit Tests\supplementary_submission')
SOURCE=SUBMISSION/'AU_Emotion_Correlations'/'Sequence_Measurements.csv'
OUT=SUBMISSION/'Genuine_vs_Posed'
TOOLS=['openface_2.2','openface_3.0','py-feat','libreface']
LABEL=dict(zip(TOOLS,['OpenFace 2.2','OpenFace 3.0','Py-Feat','LibreFace']))
EMOTIONS=['happy','sad','anger','disgust','surprise','contempt']
WINDOWS=['whole','final_half','final_third']
CFG=dict(seed=20261116,permutations=10000,bootstrap_resamples=2000)
OPENING={'happy':['AU01','AU04','AU15','AU17'],
         **{e:['AU06','AU12','AU25'] for e in ['sad','anger','disgust','contempt']},
         'surprise':['AU04','AU09','AU10']}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def rbc(d):
    # Average nonzero absolute ranks; supports batches on the last axis.
    d=np.asarray(d,float)
    rank=rankdata(np.abs(d),axis=-1,method='average')-(d==0).sum(axis=-1,keepdims=True)
    rank=np.where(d==0,0,rank)
    denom=rank.sum(axis=-1)
    return np.divide((rank*np.sign(d)).sum(axis=-1),denom,
        out=np.full(np.shape(denom),np.nan),where=denom>0)


def inference(g,p,*keys):
    g,p=np.asarray(g,float),np.asarray(p,float)
    finite=np.isfinite(g)&np.isfinite(p);g,p=g[finite],p[finite];d=g-p
    result=dict(n_pairs=len(d),n_nonzero_pairs=int((d!=0).sum()),
        genuine_mean=float(g.mean()) if len(d) else np.nan,
        posed_mean=float(p.mean()) if len(d) else np.nan,
        mean_D=float(d.mean()) if len(d) else np.nan,median_D=float(np.median(d)) if len(d) else np.nan,
        difference_direction='genuine_minus_posed')
    if len(d)<2:
        return dict(result,mean_D_ci_low=np.nan,mean_D_ci_high=np.nan,W=np.nan,
            rank_biserial_r=np.nan,permutation_p=np.nan,mean_permutation_p=np.nan,status='fewer_than_two_pairs')
    rng=rng_for(CFG['seed'],'GvP_mean_CI',*keys)
    boot=d[rng.integers(0,len(d),size=(CFG['bootstrap_resamples'],len(d)))].mean(axis=1)
    low,high=np.quantile(boot,[.025,.975])
    result.update(mean_D_ci_low=low,mean_D_ci_high=high)
    z=d[d!=0]
    if not len(z):
        return dict(result,W=np.nan,rank_biserial_r=np.nan,permutation_p=np.nan,
            mean_permutation_p=np.nan,status='untestable_all_zero_differences')
    ranks=rankdata(abs(z),method='average');signed=float((ranks*np.sign(z)).sum())
    rng=rng_for(CFG['seed'],'GvP_sign_permutation',*keys);rank_exceed=mean_exceed=0
    for start in range(0,CFG['permutations'],1000):
        b=min(1000,CFG['permutations']-start)
        signs=rng.choice([-1,1],size=(b,len(z)))
        rank_exceed+=int((abs((signs*ranks).sum(axis=1))>=abs(signed)-1e-14).sum())
        mean_exceed+=int((abs((signs*z).sum(axis=1)/len(d))>=abs(d.mean())-1e-14).sum())
    result.update(W=(ranks.sum()-abs(signed))/2,rank_biserial_r=signed/ranks.sum(),
        permutation_p=(rank_exceed+1)/(CFG['permutations']+1),
        mean_permutation_p=(mean_exceed+1)/(CFG['permutations']+1),status='ok')
    return result


def bh_fixed(values):
    # Keep planned family size including untestable slots, restoring their NaNs.
    p=np.asarray(values,float);good=np.isfinite(p);filled=np.where(good,p,1.)
    order=np.argsort(filled);q=np.empty(len(p))
    q[order]=np.minimum(1,np.minimum.accumulate((filled[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    q[~good]=np.nan
    return q


def audit_inputs():
    audit=[]
    for path in sorted((SUBMISSION.parent/'Statistics').rglob('*')):
        if path.is_file():
            if path.suffix.lower()!='.csv':raise ValueError('Inspect additional Statistics file before continuing: '+str(path))
            frame=pd.read_csv(path)
            audit.append(dict(path=str(path),rows=len(frame),columns=';'.join(frame.columns),sha256=sha(path),mtime_ns=path.stat().st_mtime_ns))
    # Existing tables concern a restricted AU set, different cohort or different tests.
    pd.DataFrame(audit).to_csv(OUT/'Existing_Statistics_Audit.csv',index=False)
    d=pd.read_csv(SOURCE,dtype={'subject':str})
    assert len(d)==51156 and d.subject.nunique()==49 and '33' not in set(d.subject)
    mapping=au_mapping()
    inventory=[]
    for s in d[['toolkit','relative_folder']].drop_duplicates().itertuples():
        path=ROOT/'analysis'/'harmonized_frame_level_data'/s.toolkit/s.relative_folder/'frames.csv.gz'
        if not path.exists():raise FileNotFoundError(path)
        inventory.append(dict(toolkit=s.toolkit,relative_folder=s.relative_folder,path=str(path),sha256=sha(path)))
    pd.DataFrame(inventory).to_csv(OUT/'Frame_Input_Inventory.csv',index=False)
    (OUT/'Step0_Input_Report.txt').write_text(f'Sequence measurements: {SOURCE}\nRows: {len(d)}\nParticipants: 49; participant 33 excluded.\nAll 2,352 balanced-cohort toolkit/sequence frame files exist; supplied order is verified during aggregation.\nExisting Statistics folder audited before calculations. Full native sets and requested tests require new contrasts; existing means and validity masks are reused.\n',encoding='utf-8')
    print(f'STEP 0: {SOURCE}; {len(d)} rows. All four ordered-frame caches present.',flush=True)
    return d,mapping,audit


def aggregate(d,mapping):
    rows=[];sources=[]
    for tool in TOOLS:
        sequences=d[d.toolkit.eq(tool)][['subject','emotion','authenticity','relative_folder']].drop_duplicates()
        maps=mapping[mapping.toolkit.eq(tool)]
        for j,s in enumerate(sequences.itertuples(),1):
            path=ROOT/'analysis'/'harmonized_frame_level_data'/tool/s.relative_folder/'frames.csv.gz'
            f=pd.read_csv(path)
            assert f.frame_index.tolist()==list(range(1,len(f)+1)) and not f.image_filename.duplicated().any()
            raw=None
            for m in maps.itertuples():
                if m.raw_column in f:values=f[m.raw_column].to_numpy(float)
                else:
                    if raw is None:
                        rp=ROOT/tool/s.relative_folder/'aus.csv';raw=pd.read_csv(rp)
                        assert raw.image_filename.tolist()==f.image_filename.tolist()
                        sources.append(dict(path=str(rp),sha256=sha(rp)))
                    values=raw[m.raw_column].to_numpy(float)
                valid=f[m.modality+'_valid'].to_numpy(bool)&np.isfinite(values)
                if m.modality=='occurrence' and tool in ['openface_3.0','py-feat']:
                    values=(values>=.5).astype(float)
                for window,start in [('whole',0),('final_half',len(f)//2),('final_third',2*len(f)//3)]:
                    mask=valid[start:];count=int(mask.sum());total=len(mask)
                    rows.append(dict(participant=s.subject,emotion=s.emotion,condition=s.authenticity,
                        toolkit=tool,AU=m.au,measure=m.modality,window=window,
                        value=float(values[start:][mask].mean()) if count else np.nan,
                        n_valid_frames=count,n_total_frames=total,eligible=count>0 and count/total>=.8))
            if j%150==0:print(f'Aggregated {tool} {j}/{len(sequences)} sequences',flush=True)
    allfeatures=pd.DataFrame(rows)
    # Whole sequence values are taken from the saved correlation input after validating
    # frame-level reconstruction, so the published source numbers are preserved.
    old=d.rename(columns={'subject':'participant','authenticity':'condition','au':'AU','modality':'measure'})
    keys=['participant','emotion','condition','toolkit','AU','measure']
    whole=allfeatures[allfeatures.window.eq('whole')]
    check=whole.merge(old[keys+['value']],on=keys,suffixes=('_frame','_saved'),validate='one_to_one')
    assert len(check)==51156 and np.allclose(check.value_frame,check.value_saved,rtol=1e-10,atol=1e-12,equal_nan=True)
    values=old.set_index(keys).value
    allfeatures.loc[whole.index,'value']=[values.loc[tuple(r)] for r in whole[keys].itertuples(index=False,name=None)]
    allfeatures.to_csv(OUT/'window_sequence_measurements.csv',index=False)
    allfeatures[allfeatures.window.eq('whole')].drop(columns='window').to_csv(OUT/'sequence_level_measurements.csv',index=False)
    pd.DataFrame(sources).drop_duplicates().to_csv(OUT/'Additional_Raw_Intensity_Sources.csv',index=False)
    return allfeatures


def sort_results(d):
    d=d.copy()
    if 'emotion' in d:d['emotion']=pd.Categorical(d.emotion,EMOTIONS,ordered=True)
    return d.sort_values([c for c in ['window','emotion','AU','toolkit','measure'] if c in d])


def within_tests(f):
    results=[]
    for window,block in f.groupby('window',sort=False):
        rows=[]
        for (tool,measure,emotion,au),g in block.groupby(['toolkit','measure','emotion','AU']):
            wide=g[g.eligible].pivot(index='participant',columns='condition',values='value').reindex(columns=['genuine','posed']).dropna()
            rows.append(dict(window=window,toolkit=tool,measure=measure,emotion=emotion,AU=au,
                opening_expression_flag=au in OPENING[emotion],
                **inference(wide.genuine.to_numpy(),wide.posed.to_numpy(),window,tool,measure,emotion,au)))
        table=pd.DataFrame(rows)
        for measure,expected in [('occurrence',348),('intensity',174)]:
            idx=table.index[table.measure.eq(measure)];assert len(idx)==expected
            table.loc[idx,'BH_q']=bh_fixed(table.loc[idx,'permutation_p'])
            table.loc[idx,'mean_BH_q']=bh_fixed(table.loc[idx,'mean_permutation_p'])
            table.loc[idx,'planned_family_size']=expected
            table.loc[idx,'testable_family_size']=table.loc[idx,'permutation_p'].notna().sum()
        table['conclusion']=np.where(table.BH_q.lt(.05),np.where(table.rank_biserial_r.gt(0),'Real > Fake','Fake > Real'),'No difference')
        table.loc[table.permutation_p.isna(),'conclusion']='Untestable'
        table=sort_results(table);table.to_csv(OUT/f'GvP_Wilcoxon_{window}.csv',index=False)
        results.append(table)
        print(f'{window}: '+str(table.groupby("measure").BH_q.apply(lambda x:int(x.lt(.05).sum())).to_dict()),flush=True)
    return pd.concat(results,ignore_index=True)


def robustness(results):
    keys=['toolkit','measure','emotion','AU'];wide=results.pivot(index=keys,columns='window',values=['BH_q','mean_D','rank_biserial_r','n_pairs'])
    wide.columns=['_'.join(c) for c in wide.columns];wide=wide.reset_index()
    labels=[]
    for r in wide.to_dict('records'):
        full=r['BH_q_whole']<.05;half=r['BH_q_final_half']<.05;third=r['BH_q_final_third']<.05
        direction=np.sign(r['rank_biserial_r_whole'])
        reverse=any(np.isfinite(r['rank_biserial_r_'+w]) and direction*r['rank_biserial_r_'+w]<0 for w in WINDOWS[1:])
        if reverse:label='Reversed'
        elif full and half:label='Robust'
        elif full and direction*np.sign(r['rank_biserial_r_final_half'])>0:label='Attenuated'
        elif not full and (half or third):label='Late only'
        elif full:label='Attenuated to zero or untestable'
        else:label='No significant finding'
        labels.append(label)
    wide['robustness']=labels;wide['opening_expression_flag']=[a in OPENING[e] for a,e in zip(wide.AU,wide.emotion)]
    wide=sort_results(wide);wide.to_csv(OUT/'GvP_Window_Robustness.csv',index=False)
    return wide


def effect_wide(f,window,emotion,au,measure):
    g=f[f.window.eq(window)&f.emotion.eq(emotion)&f.AU.eq(au)&f.measure.eq(measure)&f.eligible]
    wide=g.pivot(index='participant',columns=['toolkit','condition'],values='value')
    effects={}
    for t in TOOLS:
        if (t,'genuine') in wide and (t,'posed') in wide:effects[t]=wide[t,'genuine']-wide[t,'posed']
    return pd.DataFrame(effects)


def between_tests(f,results):
    agreements=[];omnibus=[];pairs=[];intensity=[];statistics=[]
    for window in ['whole','final_half']:
        r=results[results.window.eq(window)]
        for (measure,emotion,au),g in r.groupby(['measure','emotion','AU']):
            conclusions=dict(zip(g.toolkit,g.conclusion));valid=[v for v in conclusions.values() if v!='Untestable']
            counts=pd.Series(valid).value_counts()
            consensus='All agree' if len(counts)==1 and len(valid)==len(g) else 'Majority' if len(counts) and counts.iloc[0]>len(g)/2 else 'Disagree'
            agreements.append(dict(window=window,measure=measure,emotion=emotion,AU=au,
                **{t:conclusions.get(t,'Not measured') for t in TOOLS},n_toolkits_measuring=len(g),
                n_toolkits_testable=len(valid),consensus=consensus,opening_expression_flag=au in OPENING[emotion]))
            if measure!='occurrence':continue
            wide=effect_wide(f,window,emotion,au,measure);tools=list(wide.columns)
            if len(tools)>=3:
                complete=wide.dropna()
                fr=friedman_permutation(complete.to_numpy(),CFG,'GvP_between',window,emotion,au)
                for j,t in enumerate(tools):fr['mean_rank_'+t]=fr.pop('mean_rank_'+str(j),np.nan)
                omnibus.append(dict(window=window,emotion=emotion,AU=au,toolkits=';'.join(tools),**fr))
            for a,b in combinations(tools,2):
                complete=wide[[a,b]].dropna()
                pairs.append(dict(window=window,emotion=emotion,AU=au,toolkit_a=a,toolkit_b=b,
                    k_measuring=len(tools),test_role='posthoc' if len(tools)>=3 else 'direct_two_toolkit',
                    **inference(complete[a].to_numpy(),complete[b].to_numpy(),'toolkit_difference',window,emotion,au,a,b)))
        # Standardized native intensity effects: aligned participant bootstrap of both r.
        native=f[f.window.eq(window)&f.measure.eq('intensity')]
        aus=set(native[native.toolkit.eq('openface_2.2')].AU)&set(native[native.toolkit.eq('libreface')].AU)
        for emotion in EMOTIONS:
            for au in sorted(aus):
                wide=effect_wide(f,window,emotion,au,'intensity')[['openface_2.2','libreface']].dropna()
                if len(wide)<2:continue
                values=wide.to_numpy();rng=rng_for(CFG['seed'],'GvP_delta_r',window,emotion,au)
                indices=rng.integers(0,len(wide),size=(CFG['bootstrap_resamples'],len(wide)))
                boot=rbc(values[:,0][indices])-rbc(values[:,1][indices]);defined=np.isfinite(boot)
                ci=np.quantile(boot,[.025,.975]) if defined.all() else [np.nan,np.nan]
                ra,rb=map(float,[rbc(values[:,0]),rbc(values[:,1])])
                intensity.append(dict(window=window,emotion=emotion,AU=au,n_pairs=len(wide),
                    OF2_rank_biserial_r=ra,LibreFace_rank_biserial_r=rb,delta_r=ra-rb,
                    delta_r_ci_low=ci[0],delta_r_ci_high=ci[1],valid_bootstrap_resamples=int(defined.sum()),
                    status='ok' if defined.all() else 'undefined_bootstrap_effect'))
        # Categorical agreement on common testable conclusions only.
        for measure in ['occurrence','intensity']:
            rr=r[r.measure.eq(measure)]
            for a,b in combinations(TOOLS,2):
                aa=rr[rr.toolkit.eq(a)];bb=rr[rr.toolkit.eq(b)]
                common=aa.merge(bb,on=['emotion','AU'],suffixes=('_a','_b'),validate='one_to_one')
                common=common[common.permutation_p_a.notna()&common.permutation_p_b.notna()]
                if not len(common):continue
                rho=spearmanr(common.rank_biserial_r_a,common.rank_biserial_r_b).statistic
                with np.errstate(invalid='ignore',divide='ignore'):
                    kappa=cohen_kappa_score(common.conclusion_a,common.conclusion_b,labels=['Real > Fake','Fake > Real','No difference'])
                statistics.append(dict(window=window,measure=measure,statistic_type='pairwise',
                    toolkit_a=a,toolkit_b=b,n_combinations=len(common),cohen_kappa=kappa,
                    spearman_r=rho,percent_agreement=100*common.conclusion_a.eq(common.conclusion_b).mean()))
        # Fleiss requires fixed number of raters; use only common all-four occurrence AUs.
        rr=r[r.measure.eq('occurrence')].pivot(index=['emotion','AU'],columns='toolkit',values='conclusion').reindex(columns=TOOLS).dropna()
        rr=rr[~rr.eq('Untestable').any(axis=1)]
        categories=['Real > Fake','Fake > Real','No difference']
        count=np.array([[sum(row==c) for c in categories] for row in rr.to_numpy()])
        with np.errstate(invalid='ignore',divide='ignore'):
            fk=float(fleiss_kappa(count)) if len(count) else np.nan
        statistics.append(dict(window=window,measure='occurrence',statistic_type='overall_four_toolkit_common_AUs',n_combinations=len(rr),fleiss_kappa=fk))
    agreements=sort_results(pd.DataFrame(agreements));omnibus=sort_results(pd.DataFrame(omnibus));pairs=sort_results(pd.DataFrame(pairs));intensity=sort_results(pd.DataFrame(intensity))
    for window in ['whole','final_half']:
        idx=omnibus.index[omnibus.window.eq(window)];omnibus.loc[idx,'BH_q']=bh_fixed(omnibus.loc[idx,'p_value'])
        idx=pairs.index[pairs.window.eq(window)];pairs.loc[idx,'BH_q']=bh_fixed(pairs.loc[idx,'permutation_p'])
        pairs.loc[idx,'mean_BH_q']=bh_fixed(pairs.loc[idx,'mean_permutation_p'])
    pairs=pairs.merge(omnibus[['window','emotion','AU','BH_q']].rename(columns={'BH_q':'Friedman_q'}),on=['window','emotion','AU'],how='left',validate='many_to_one')
    pairs['supported']=pairs.BH_q.lt(.05)&pairs.Friedman_q.lt(.05)
    pairs['direct_two_toolkit_significant']=pairs.test_role.eq('direct_two_toolkit')&pairs.BH_q.lt(.05)
    pairs=pairs.rename(columns={'genuine_mean':'toolkit_A_mean_D','posed_mean':'toolkit_B_mean_D','mean_D':'mean_delta_D','median_D':'median_delta_D','mean_D_ci_low':'delta_D_ci_low','mean_D_ci_high':'delta_D_ci_high'})
    pairs['difference_direction']='D_toolkit_A_minus_D_toolkit_B'
    for window in ['whole','final_half']:
        for measure in ['occurrence','intensity']:
            g=agreements[agreements.window.eq(window)&agreements.measure.eq(measure)&agreements.n_toolkits_measuring.ge(2)]
            statistics.append(dict(window=window,measure=measure,statistic_type='all_measuring_toolkits_at_least_two',
                n_combinations=len(g),percent_agreement=100*g.consensus.eq('All agree').mean()))
    statistics=pd.DataFrame(statistics)
    for name,table in [('Toolkit_Agreement_Table',agreements),('Toolkit_Friedman',omnibus),('Toolkit_Pairwise_Wilcoxon',pairs),('Toolkit_Intensity_Effect_Comparison',intensity),('Toolkit_Agreement_Statistics',statistics)]:table.to_csv(OUT/f'{name}.csv',index=False)
    return agreements,omnibus,pairs,intensity,statistics


def verify(d,features,results,audit):
    checks=[]
    def add(name,passed,detail):checks.append(dict(check=name,passed=bool(passed),detail=str(detail)))
    positive=inference(np.arange(1.,50.)+2,np.arange(1.,50.),'synthetic_positive')
    add('Synthetic positive effect',positive['mean_D']>0 and positive['rank_biserial_r']>0 and positive['permutation_p']<.05,positive)
    zero=inference(np.ones(49),np.ones(49),'synthetic_zero')
    add('All-zero untestable',np.isnan(zero['permutation_p']) and zero['status'].startswith('untestable'),zero['status'])
    again=inference(np.arange(1.,50.)+2,np.arange(1.,50.),'synthetic_positive')
    add('Fixed-seed repeatability',positive==again,'Repeated synthetic permutation and bootstrap results exactly equal')
    for w in WINDOWS:
        for m,expected in [('occurrence',348),('intensity',174)]:
            actual=len(results[results.window.eq(w)&results.measure.eq(m)])
            add(f'{w} {m} planned family count',actual==expected,f'Expected {expected}; actual {actual}')
    old=d[d.toolkit.eq('openface_2.2')&d.emotion.eq('happy')&d.au.eq('AU12')&d.modality.eq('occurrence')].groupby('authenticity').value.mean()
    row=results[results.window.eq('whole')&results.toolkit.eq('openface_2.2')&results.emotion.eq('happy')&results.AU.eq('AU12')&results.measure.eq('occurrence')].iloc[0]
    add('Happy OF2 AU12 saved-source match',np.isclose(row.genuine_mean,old.genuine) and np.isclose(row.posed_mean,old.posed),f'genuine {old.genuine:.12f}; posed {old.posed:.12f}')
    add('Happy OF2 AU12 approximate requested values',abs(old.genuine-.794)<.002 and abs(old.posed-.574)<.002,'Requested approximately .794 and .574')
    add('All-source cohort preserved',set(features.participant.astype(str))==set(d.subject.astype(str)) and features.participant.nunique()==49,'49 participants; no participant 33')
    for r in audit:
        path=Path(r['path']);add('Original Statistics unchanged: '+path.name,sha(path)==r['sha256'] and path.stat().st_mtime_ns==r['mtime_ns'],'Hash and modification time preserved')
    table=pd.DataFrame(checks);table.to_csv(OUT/'Verification.csv',index=False)
    if not table.passed.all():raise ValueError('Verification failed; see Verification.csv. Do not report inferential results yet.')
    return table


def workbook(path,blocks):
    # Reuse validated presentation writer; retain full precision in numeric cells.
    import export_toolkit_correlation_workbooks as x
    names=list(blocks)
    ns=x.NS
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        overrides=''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(names)+1))
        z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'+overrides+'</Types>')
        z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        wb=ET.Element('workbook',xmlns=ns,attrib={'xmlns:r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'});sheets=ET.SubElement(wb,'sheets');rels=[]
        for i,(name,frame) in enumerate(blocks.items(),1):
            ET.SubElement(sheets,'sheet',name=name,sheetId=str(i),attrib={'r:id':f'rId{i}'})
            rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>')
            root=ET.Element('worksheet',xmlns=ns);views=ET.SubElement(root,'sheetViews');view=ET.SubElement(views,'sheetView',workbookViewId='0');ET.SubElement(view,'pane',ySplit='1',topLeftCell='A2',activePane='bottomLeft',state='frozen')
            data=ET.SubElement(root,'sheetData')
            values=[list(frame.columns)]+frame.astype(object).where(frame.notna(),'Unavailable').values.tolist()
            for ri,row in enumerate(values,1):
                node=ET.SubElement(data,'row',r=str(ri))
                for ci,value in enumerate(row,1):
                    cell=ET.SubElement(node,'c',r=f'{x.colname(ci)}{ri}')
                    if isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_)):
                        ET.SubElement(cell,'v').text=str(value)
                    else:
                        cell.set('t','inlineStr');ET.SubElement(ET.SubElement(cell,'is'),'t').text=str(value)
            ET.SubElement(root,'autoFilter',ref=f'A1:{x.colname(len(frame.columns))}{len(frame)+1}')
            z.writestr(f'xl/worksheets/sheet{i}.xml',ET.tostring(root,encoding='utf-8',xml_declaration=True))
        z.writestr('xl/workbook.xml',ET.tostring(wb,encoding='utf-8',xml_declaration=True))
        z.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(rels)+'</Relationships>')
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():ET.fromstring(z.read(name))


def report(results,robust,between,verification,summary):
    from export_completed_test_document import paragraph,table,fmt
    agreements,omnibus,pairs,intensity,statistics=between
    methods='''Data: balanced 49-participant cohort (participant 33 excluded), all native AUs, 80% valid frames. Occurrence is a valid-frame activation proportion at threshold .50 for OpenFace 3/Py-Feat; intensity is the native mean for OpenFace 2.2/LibreFace. Differences D=genuine minus posed: positive indicates higher measurements in sequences labelled genuine. No extraction was rerun.
Inference: 10,000 sign flips of tie-averaged Wilcoxon ranks after discarding zero differences; W is the smaller rank sum. All-zero Wilcoxon and mean contrasts are marked untestable with missing p/q, not p=1. Mean-D 95% percentile CIs use 2,000 paired participant bootstrap draws. Seed 20261116. The mean-sign-flip sensitivity test is also subject to sign-exchangeability; switching to a mean statistic does not remove that assumption. With observational protocol-defined labels, do not describe either test as an assumption-free randomization test.
FDR: per window, 348 occurrence slots across all four toolkits and 174 intensity slots across the two native-intensity toolkits. Untestable hypotheses remain in the planned denominator as internal p=1 placeholders, but exported p/q remain missing. Mean-test p-values have separate BH families of the same sizes. Conclusions use Wilcoxon q<.05 and signed rank-biserial direction. 'No difference' means not statistically detected, not equivalence. Untestable is retained as an extra state rather than falsely declaring no difference.
Late windows: final half starts at floor(N/2); final third starts at floor(2N/3), counting all supplied frames including failures. Eligibility is recalculated within each window per participant/sequence/AU; excluded window observations stay missing. The original 49-person pool is fixed, but some tests may have fewer pairs. No elapsed time is inferred.
Robustness labels: reversal takes precedence when rank-biserial direction changes in either late window, regardless of late significance; robust requires whole and final-half q<.05 in the same direction without a third-window reversal. Attenuation is whole significance lost in final half. Late-only requires a late significant effect without whole significance. Null and zero/untestable states receive explicit additional labels. A reversal label alone is not evidence of a statistically supported reversal.
Toolkit comparisons: whole and final-half windows. Friedman uses complete participant D vectors for AUs measured by at least three toolkits, with 10,000 within-person toolkit-label permutations and tie correction. Omnibus BH families pool emotion/AU combinations within window. Pairwise toolkit Wilcoxon families pool all occurrence pairs/emotions/AUs within window. Supported post-hoc findings require both pairwise q and Friedman q<.05. Exactly-two-toolkit AUs have direct pair tests, no Friedman gate, and are separately flagged. Between-toolkit raw-D tests are occurrence only. Intensity compares rank-biserial effects using aligned participant bootstrap draws; any undefined bootstrap effect makes its CI unavailable.
Categorical agreement: pairwise Cohen kappa and Spearman correlations use shared, testable AU/emotion combinations. Standard Fleiss kappa needs fixed raters, so the overall four-toolkit statistic uses only AUs common to all four occurrence sets. Intensity has two pipelines and no four-rater Fleiss statistic. Percent unanimity includes combinations measured by at least two pipelines; untestable conclusions cannot count as agreement. Majority means strictly more than half of measuring toolkits; one-toolkit rows are not cross-toolkit evidence.
All findings concern SASE-FE protocol-defined conditions and do not establish emotional authenticity or toolkit accuracy.'''
    (OUT/'Methods_and_Limitations.txt').write_text(methods,encoding='utf-8')
    body=[paragraph('Genuine-versus-posed AU tests and results',True),paragraph('Scope and methods',True)]
    for line in methods.splitlines():body.append(paragraph(line))
    body.extend([paragraph('Test-family summary',True),table(list(summary.columns),summary.astype(str).values.tolist()),paragraph('Verification',True),table(list(verification.columns),verification.astype(str).values.tolist())])
    def append_frame(title,frame,columns):
        body.append(paragraph(title,True))
        body.append(table(columns,[[fmt(r[c],probability=('q' in c.lower() or c in ['p_value','permutation_p','mean_permutation_p'])) if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in columns] for r in frame.to_dict('records')]))
    for tool in TOOLS:
        for window in WINDOWS:
            append_frame(f'{LABEL[tool]}: {window.replace("_"," ")} paired results',results[results.toolkit.eq(tool)&results.window.eq(window)],['emotion','AU','measure','n_pairs','n_nonzero_pairs','genuine_mean','posed_mean','mean_D','median_D','mean_D_ci_low','mean_D_ci_high','W','rank_biserial_r','permutation_p','BH_q','mean_permutation_p','mean_BH_q','conclusion','opening_expression_flag'])
    for title,frame,columns in [
        ('Window robustness',robust,['toolkit','measure','emotion','AU','robustness','opening_expression_flag']),
        ('Toolkit conclusions',agreements,['window','measure','emotion','AU',*TOOLS,'consensus']),
        ('Toolkit Friedman tests',omnibus,['window','emotion','AU','n_subjects','n_toolkits','statistic','kendall_w','p_value','BH_q']),
        ('Toolkit pairwise occurrence tests',pairs,['window','emotion','AU','toolkit_a','toolkit_b','n_pairs','mean_delta_D','rank_biserial_r','permutation_p','BH_q','Friedman_q','supported','direct_two_toolkit_significant']),
        ('Native-intensity standardized effect comparison',intensity,['window','emotion','AU','n_pairs','OF2_rank_biserial_r','LibreFace_rank_biserial_r','delta_r','delta_r_ci_low','delta_r_ci_high']),
        ('Agreement statistics',statistics,list(statistics.columns))]:append_frame(title,frame,columns)
    body.extend([paragraph('Source files',True),paragraph(str(SOURCE)),paragraph(str(ROOT/'analysis'/'harmonized_frame_level_data')),paragraph(str(ROOT/'results_revision'/'step0_exported_au_columns.csv'))])
    body.append('<w:sectPr><w:pgSz w:w="23812" w:h="16838" w:orient="landscape"/><w:pgMar w:top="650" w:right="500" w:bottom="650" w:left="500"/></w:sectPr>')
    template=ROOT/'results_15_visuals'/'reports'/'Completed_AU_Tests_and_Results_By_Toolkit.docx'
    document='<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join(body)+'</w:body></w:document>'
    with zipfile.ZipFile(template) as src,zipfile.ZipFile(OUT/'Completed_GvP_Tests_and_Results.docx','w',zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():dst.writestr(name,document if name=='word/document.xml' else src.read(name))
    readme=pd.DataFrame([dict(setting='Seed',value='20261116'),dict(setting='Permutations',value='10000'),dict(setting='Bootstrap draws',value='2000'),dict(setting='Difference',value='Genuine minus posed'),dict(setting='Missing',value='Unavailable; never filled with zero'),dict(setting='Source',value=str(SOURCE))])
    for tool in TOOLS:
        blocks={}
        for measure in ['occurrence','intensity']:
            for window in WINDOWS:
                g=results[results.toolkit.eq(tool)&results.measure.eq(measure)&results.window.eq(window)]
                if len(g):blocks[f'{measure}_{window}']=g
        workbook(OUT/(tool.replace('.','_')+'_GvP_Results.xlsx'),blocks)
    workbook(OUT/'Combined_Summary.xlsx',{'README':readme,'Test_Summary':summary,'Whole':results[results.window.eq('whole')],'Final_Half':results[results.window.eq('final_half')],'Final_Third':results[results.window.eq('final_third')],'Robustness':robust,'Conclusions':agreements,'Friedman':omnibus,'Pairwise':pairs,'Intensity_Effects':intensity,'Agreement_Statistics':statistics,'Verification':verification})


def main():
    parser=argparse.ArgumentParser(description='Native-AU paired SASE-FE contrasts, extending existing validated aggregations.\n\nNo extraction imports. Outputs are isolated from all earlier analyses.\n');parser.add_argument('--presentation-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'Completion.json').exists():raise FileExistsError('Completed output exists; refuse overwriting')
    if args.presentation_only:
        results=pd.concat([pd.read_csv(OUT/f'GvP_Wilcoxon_{w}.csv') for w in WINDOWS],ignore_index=True)
        robust=pd.read_csv(OUT/'GvP_Window_Robustness.csv')
        between=tuple(pd.read_csv(OUT/f'{n}.csv') for n in ['Toolkit_Agreement_Table','Toolkit_Friedman','Toolkit_Pairwise_Wilcoxon','Toolkit_Intensity_Effect_Comparison','Toolkit_Agreement_Statistics'])
        verification=pd.read_csv(OUT/'Verification.csv');assert verification.passed.all()
    else:
        d,mapping,audit=audit_inputs()
        features=aggregate(d,mapping);results=within_tests(features)
        verification=verify(d,features,results,audit)
        robust=robustness(results);between=between_tests(features,results)
        (OUT/'Opening_Expression_Lookup.json').write_text(json.dumps(OPENING,indent=2))
    summary=results.groupby(['window','measure'],observed=True).agg(expected_tests=('planned_family_size','first'),actual_tests=('AU','size'),testable_tests=('permutation_p','count'),significant_Wilcoxon=('BH_q',lambda x:int(x.lt(.05).sum())),significant_mean=('mean_BH_q',lambda x:int(x.lt(.05).sum()))).reset_index()
    summary.to_csv(OUT/'Test_Family_Summary.csv',index=False)
    report(results,robust,between,verification,summary)
    repro=OUT/'reproducibility';repro.mkdir(exist_ok=True)
    for name in ['genuine_vs_posed.py','au_statistics.py','au_friedman.py','au_emotion_correlations.py','export_completed_test_document.py','export_toolkit_correlation_workbooks.py']:
        shutil.copy2(ROOT/'analysis'/name,repro/name)
    skipped=['No four-toolkit intensity Fleiss kappa: only two toolkits export native intensities; pairwise Cohen kappa provided.','All-zero contrasts are untestable; p/q remain missing.','Mean sign-flip inference is not assumption-free; sign-exchangeability is required.']
    completion=dict(status='complete',verification='passed',settings=CFG,source=str(SOURCE),files=sorted(p.name for p in OUT.iterdir() if p.is_file()),notes=skipped)
    (OUT/'Completion.json').write_text(json.dumps(completion,indent=2))
    print(summary.to_string(index=False));print('Verification: PASS');print(json.dumps(completion,indent=2),flush=True)


if __name__=='__main__':main()
