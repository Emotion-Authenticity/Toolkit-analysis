"""Ten-segment AU trajectories and frame-level synchronization, saved-output only."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'2')
from pathlib import Path
from itertools import combinations
import argparse,csv,gzip,hashlib,inspect,json,shutil,zipfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from au_dynamic_data import ROOT,HOME,BASE,TAG,TOOLS,LABEL,EMOTIONS,dataset_info,sequences,au_mapping,load_group,sha
from au_dynamic_statistics import trajectory,signed_rank_batch,correct_families,SEED,B,P
from genuine_vs_posed import workbook


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,default=str),encoding='utf-8');tmp.replace(path)


def audit(info):
    out=info['output'];out.mkdir(parents=True,exist_ok=True)
    dest=out/'Existing_Statistics_Inventory.csv'
    if dest.exists():return pd.read_csv(dest)
    records=[]
    roots=[HOME/'SASE-FE Dataset'/'Statistics',HOME/'FRE Dataset'/'Statistics',BASE.parent/'Statistics']
    for folder in roots:
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or TAG in path.parts:continue
            record=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,kind=path.suffix.lower())
            if path.suffix.lower()=='.csv':
                with path.open(encoding='utf-8-sig',newline='') as f:
                    reader=csv.reader(f);headers=next(reader,[]);n=sum(1 for _ in reader)
                record.update(rows=n,columns=';'.join(headers))
            elif path.suffix.lower()=='.xlsx':
                with zipfile.ZipFile(path) as z:
                    node=ET.fromstring(z.read('xl/workbook.xml'))
                    record['sheets']=';'.join(s.attrib['name'] for s in node.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet'))
                    record['rows']=sum(len(ET.fromstring(z.read(n)).findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row')) for n in z.namelist() if n.startswith('xl/worksheets/') and n.endswith('.xml'))
            elif path.suffix.lower()=='.json':
                value=json.loads(path.read_text(encoding='utf-8-sig'));record['description']=str(list(value) if isinstance(value,dict) else type(value).__name__)
            elif path.suffix.lower() in ['.txt','.md','.py']:
                text=path.read_text(encoding='utf-8-sig');record['description']=text[:300]
            records.append(record)
    pd.DataFrame(records).to_csv(dest,index=False)
    (out/'Reuse_Decisions.txt').write_text('All pre-existing Statistics files were inventoried and inspected by format before new inference.\nExisting occurrence/mean-intensity tests, three-part progression contrasts and within-condition emotion correlations do not contain the requested ten-bin global profile tests or native frame-pair synchronization metrics.\nReuse: existing extraction CSVs, AU mapping, validity function, balanced-cohort manifests, RNG and signed-rank effect/FDR helpers. New computations are limited to the requested ten-bin summaries, profile tests and synchronization measurements/comparisons.\n',encoding='utf-8')
    return pd.DataFrame(records)


def process_group(info,tool,emotion,manifest,people,mapping):
    out=info['output'];folder=out/'computed'/tool/emotion;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    write_json(out/'status.json',dict(status='computing',dataset=info['dataset'],toolkit=tool,emotion=emotion))
    spec,segments,quality,provenance=load_group(info,tool,emotion,manifest,people,mapping)
    trajectories=[];curves=[];synctests=[];eligibility=[];svalues=[]
    for (window,measure),block in spec.items():
        for j,au in enumerate(block['aus']):
            candidate=block['eligible'][:,:,j].all(axis=1)
            complete=candidate&np.isfinite(block['profiles'][:,:,:,j]).all(axis=(1,2))
            g=block['profiles'][complete,0,:,j];p=block['profiles'][complete,1,:,j]
            stats,arrays=trajectory(g,p,info['dataset'],tool,emotion,window,measure,au)
            context=dict(dataset=info['dataset'],toolkit=tool,emotion=emotion,window=window,measure=measure,AU=au)
            trajectories.append(dict(**context,**stats,n_candidate_participants=len(people),n_window_eligible_pairs=int(candidate.sum()),
                excluded_for_empty_segments=int((candidate&~complete).sum()),difference_direction='genuine_minus_posed'))
            eligibility.append(dict(**context,n_candidate_participants=len(people),n_window_eligible_pairs=int(candidate.sum()),
                n_complete_profile_pairs=int(complete.sum()),excluded_for_window_coverage=int((~candidate).sum()),excluded_for_empty_segments=int((candidate&~complete).sum())))
            if arrays is not None:
                for k in range(10):curves.append(dict(**context,segment=k+1,relative_center_percent=5+10*k,n_pairs=len(g),**{key:float(value[k]) for key,value in arrays.items()}))
        meta=[{key:value for key,value in c.items() if not key.startswith('index_')} for c in block['meta']]
        tests=signed_rank_batch(block['sync'][:,0,:],block['sync'][:,1,:],meta,info['dataset'],tool,emotion,window,measure)
        for key,value in dict(dataset=info['dataset'],toolkit=tool,emotion=emotion,window=window,measure=measure).items():tests[key]=value
        tests['difference_direction']='genuine_minus_posed'
        synctests.append(tests)
        # Machine-readable participant metrics: undefined denominators/events stay NaN.
        for pi,person in enumerate(people):
            for ci,condition in enumerate(['genuine','posed']):
                for k,c in enumerate(meta):
                    svalues.append(dict(dataset=info['dataset'],toolkit=tool,emotion=emotion,window=window,measure=measure,
                        participant=person,condition=condition,**c,value=block['sync'][pi,ci,k],
                        valid_frames=int(block['sync_counts'][pi,ci,k]),window_frames=int(block['nframes'][pi,ci]),
                        eligible=bool(block['sync_eligible'][pi,ci,k])))
    pd.DataFrame(trajectories).to_csv(folder/'trajectory_tests.csv',index=False)
    pd.DataFrame(curves).to_csv(folder/'curves.csv',index=False)
    pd.concat(synctests,ignore_index=True).to_csv(folder/'synchronization_tests.csv',index=False)
    pd.DataFrame(eligibility).to_csv(folder/'eligibility.csv',index=False)
    segments.to_csv(folder/'participant_segments.csv.gz',index=False)
    pd.DataFrame(svalues).to_csv(folder/'participant_synchronization.csv.gz',index=False)
    quality.to_csv(folder/'quality.csv',index=False);provenance.to_csv(folder/'provenance.csv',index=False)
    write_json(folder/'complete.json',dict(complete=True,source_files=len(provenance),tests_trajectory=len(trajectories),tests_synchronization=sum(len(d) for d in synctests)))
    print(f'{info["dataset"]} {tool} {emotion}: {len(trajectories)} profiles; {sum(len(d) for d in synctests)} synchronization tests',flush=True)


def combine_compressed(paths,target):
    with gzip.open(target,'wt',encoding='utf-8',newline='') as output:
        first=True
        for path in paths:
            with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
                header=f.readline()
                if first:output.write(header);first=False
                shutil.copyfileobj(f,output)


def gather(info,mapping):
    out=info['output'];folders=[out/'computed'/tool/e for tool in TOOLS for e in info['emotions']]
    def read(name):return pd.concat([pd.read_csv(folder/name) for folder in folders],ignore_index=True)
    tr,sync,families=correct_families(read('trajectory_tests.csv'),read('synchronization_tests.csv'))
    tr['global_statistic']=tr.rms_difference**2
    for window in ['whole','final_half']:
        for measure,expected in [('occurrence',348),('intensity',174)]:
            assert len(tr[tr.window.eq(window)&tr.measure.eq(measure)])==expected
        for measure,factors in [('occurrence',{'cooccurrence':1,'conditional_occurrence':2,'jaccard':1,'activation_order':1}),
                                ('intensity',{'intensity_pearson':1,'intensity_spearman':1})]:
            counts=mapping[mapping.modality.eq(measure)].groupby('toolkit').size()
            pairs=int(sum(n*(n-1)//2 for n in counts))
            for family,factor in factors.items():
                actual=len(sync[sync.window.eq(window)&sync.measure.eq(measure)&sync.family.eq(family)])
                assert actual==pairs*6*factor,(measure,family,actual,pairs*6*factor)
    curves=read('curves.csv');elig=read('eligibility.csv');quality=read('quality.csv');prov=read('provenance.csv')
    for d in [tr,sync,curves,elig,quality]:
        d['emotion']=pd.Categorical(d.emotion,info['emotions'],ordered=True)
        d['window']=pd.Categorical(d.window,['whole','final_half'],ordered=True)
        d.sort_values([c for c in ['window','emotion','toolkit','measure','AU','AU_A','AU_B','metric','segment'] if c in d],inplace=True,kind='stable')
    for name,frame in [('Global_Trajectory_Tests',tr),('Synchronization_Tests',sync),('Trajectory_Curves',curves),('Trajectory_Eligibility',elig),
                       ('Frame_Window_Quality',quality),('Source_Frame_Output_Provenance',prov),('FDR_Families',families)]:frame.to_csv(out/(name+'.csv'),index=False)
    combine_compressed([folder/'participant_segments.csv.gz' for folder in folders],out/'Participant_Ten_Segment_Measurements.csv.gz')
    combine_compressed([folder/'participant_synchronization.csv.gz' for folder in folders],out/'Participant_Synchronization_Measurements.csv.gz')
    return tr,sync,curves,elig,quality,prov,families


def plots(info,tr,curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'axes.labelsize':9,'pdf.fonttype':42})
    out=info['output'];figure_index=[]
    for (window,tool,measure,emotion),tt in tr.groupby(['window','toolkit','measure','emotion'],observed=True,sort=False):
        folder=out/'Graphs'/window/tool/str(emotion);folder.mkdir(parents=True,exist_ok=True)
        cc=curves[curves.window.eq(window)&curves.toolkit.eq(tool)&curves.measure.eq(measure)&curves.emotion.eq(emotion)]
        aus=sorted(tt.AU.unique());cols=4;rows=int(np.ceil(len(aus)/cols));title=f'{info["dataset"]} | {LABEL[tool]} | {str(emotion).title()} | {measure} | {window.replace("_"," ")}'
        for kind in ['progression','difference','heatmap']:
            stem=f'{measure}_{kind}';png=folder/(stem+'.png');pdf=folder/(stem+'.pdf')
            figure_index.append(dict(dataset=info['dataset'],window=window,toolkit=tool,measure=measure,emotion=str(emotion),kind=kind,png=str(png),pdf=str(pdf)))
            if png.exists() and pdf.exists():continue
            if kind!='heatmap':
                fig,axes=plt.subplots(rows,cols,figsize=(14,max(3,rows*2.25)),squeeze=False)
                for ax,au in zip(axes.flat,aus):
                    g=cc[cc.AU.eq(au)].sort_values('segment');stat=tt[tt.AU.eq(au)].iloc[0]
                    q=stat.q_value;qtext='NA' if pd.isna(q) else '<.001' if q<.001 else f'{q:.3f}'
                    ax.set_title(f'{au} | n={int(stat.n_pairs)} | global q={qtext}')
                    if len(g):
                        x=g.relative_center_percent.to_numpy(float)
                        if kind=='progression':
                            for condition,color,style in [('genuine','#0072B2','-'),('posed','#D55E00','--')]:
                                ax.plot(x,g[condition+'_mean'],style,color=color,lw=1.5,label=condition.title())
                                ax.fill_between(x,g[condition+'_low'].to_numpy(float),g[condition+'_high'].to_numpy(float),color=color,alpha=.18,lw=0)
                            ax.set_ylim(0,1 if measure=='occurrence' else 5)
                        else:
                            ax.plot(x,g.difference,color='#009E73',lw=1.5)
                            ax.fill_between(x,g.difference_low.to_numpy(float),g.difference_high.to_numpy(float),color='#009E73',alpha=.2,lw=0)
                            ax.axhline(0,color='gray',ls=':',lw=.8)
                    else:ax.text(.5,.5,'No eligible complete profiles',transform=ax.transAxes,ha='center',fontsize=8)
                    ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.grid(alpha=.2)
                for ax in list(axes.flat)[len(aus):]:ax.set_visible(False)
                if kind=='progression':fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False)
                fig.supxlabel('Relative supplied-frame position within selected window (%)')
                fig.supylabel(('Genuine minus posed ' if kind=='difference' else '')+('occurrence proportion' if measure=='occurrence' else 'native mean intensity'))
                fig.suptitle(title+'\nParticipant-bootstrap pointwise 95% CIs; ten ordered-frame segments',fontsize=11)
                fig.tight_layout(rect=[.02,.03,1,.94])
            else:
                fig,axes=plt.subplots(1,3,figsize=(15,max(4,len(aus)*.29)))
                for ax,field,label in zip(axes,['genuine_mean','posed_mean','difference'],['Genuine','Posed','Genuine minus posed']):
                    mat=cc.pivot(index='AU',columns='segment',values=field).reindex(index=aus,columns=range(1,11))
                    values=mat.to_numpy(float);diff=field=='difference'
                    scale=float(np.nanmax(abs(values))) if np.isfinite(values).any() else 1.
                    if diff:
                        lim=max(scale,1e-6);norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
                    else:norm=plt.Normalize(0,1 if measure=='occurrence' else 5)
                    img=ax.imshow(np.ma.masked_invalid(values),aspect='auto',cmap='RdBu_r' if diff else 'viridis',norm=norm,interpolation='none')
                    ax.set_yticks(range(len(aus)),aus);ax.set_xticks(range(10),[str(i) for i in range(1,11)]);ax.set(xlabel='Relative frame segment',title=label)
                    fig.colorbar(img,ax=ax,shrink=.75)
                fig.suptitle(title+'\nEqual participant weighting; AU-specific paired complete-profile cohorts',fontsize=11);fig.tight_layout(rect=[0,0,1,.91])
            fig.savefig(png,dpi=300,bbox_inches='tight');fig.savefig(pdf,bbox_inches='tight');plt.close(fig)
        print(f'Graphs: {info["dataset"]} {tool} {emotion} {window} {measure}',flush=True)
    pd.DataFrame(figure_index).to_csv(out/'Figure_Index.csv',index=False)
    return pd.DataFrame(figure_index)


METHODS='''These analyses read existing AU outputs only. SASE-FE retains the original balanced 49-person cohort (participant 33 excluded); FRE retains its original 37-person cohort. All native AU occurrence outputs and OF2/LibreFace native intensity outputs are included. Occurrence threshold is .50 for OF3/Py-Feat, native binary otherwise. OF3 scores are normalized cosine similarities, not sigmoid probabilities. The inherited validity mask requires success=1 and finite shared modality AUs, followed by finite native AU/pair checks. Window coverage must be at least 80%. Failed/missing positions are never collapsed, filled or interpolated. A global ten-bin profile test is different from earlier scalar whole-sequence/three-part contrasts; different findings are not necessarily contradictions.
Windows are complete sequences and the final half, starting at zero-based floor(N/2). Each selected window is split with numpy.array_split into ten consecutive supplied-position bins with sizes differing by at most one. Every bin position, including failed frames, belongs to exactly one bin. A segment mean uses only its valid frames; no extra 80% requirement is imposed per segment. Trajectory inference/plots require both window observations eligible and all ten segment values present. These AU-specific paired cohorts and exclusions are exported. Curves average participants equally, not frames or sequence lengths.
The global profile statistic is mean over ten segments of squared participant-mean genuine-minus-posed differences. Each of 10,000 draws gives one +/- sign to each person's entire difference vector, preserving cross-segment dependence. It tests any combined level/profile difference, not an isolated shape effect after mean removal. Raw RMS difference is in occurrence-proportion or native-intensity units; signed mean-profile difference describes average direction. rms_segment_dz and mean_profile_dz are supplemental standardized effects, missing where required variance is zero. A global significant profile can have cancelling positive/negative segments. RMS is nonnegative; its percentile CI is descriptive and its lower bound above zero is not a substitute for the permutation test.
All CIs use 2,000 percentile bootstrap draws, seed 20261116, paired at participant level. Curve CIs are pointwise, not simultaneous. Each curve draw resamples the same people for genuine and posed and their ten-bin differences. Global-profile sign flips require sign-exchangeability of difference profiles under the null; no randomized-condition or authenticity claim is made.
Synchronization uses all unordered native AU pairs, per selected sequence/window, on jointly valid frames. Cooccurrence = both active / jointly valid frames. Conditional_B_given_A = both active / A-active frames; Conditional_A_given_B uses B-active frames. Zero conditional denominators stay missing. Jaccard = both active / either active; two empty activation sets are undefined, not assigned similarity 1. Activation order is (first observed B position - first observed A position)/(window supplied frames - 1); positive means A is observed earlier than B. Both must be observed. Positions retain failed-frame gaps. This is first-observed order, not physiological onset, velocity or timing; initially active AUs and missing preceding frames can censor the true activation history. Constant intensity series have undefined Pearson/Spearman correlation; no Fisher transformation is applied. Native intensity correlations are within-toolkit frame associations. Paired inference conditions on the metric being defined in both observations; absence of events can therefore select different participant subsets across metrics and toolkits. The exported n_pairs must be examined, especially for sparse AUs.
Synchronization compares genuine minus posed participant measurements using tie-averaged, zero-discarding paired Wilcoxon ranks; W is the smaller rank sum and signed rank-biserial r is the effect. Two-sided p-values use 10,000 participant sign flips. Batched draws are shared across hypotheses within a toolkit/emotion/window/modality group; marginal sign tests are unchanged. Missing pairs and all-zero differences are untestable (export p/q missing). Mean-difference and rank-biserial bootstrap CIs are separately labelled. If any rank bootstrap draw is undefined, the rank CI is unavailable; the mean CI remains where defined. A significant rank effect need not match the sign of an outlier-sensitive mean difference.
BH-FDR is separate for each dataset and window. Global profiles pool all toolkits/emotions within modality: occurrence 348, intensity 174 hypotheses. Synchronization pools all toolkits/emotions within each prespecified metric family: cooccurrence 2,622; conditional occurrence 5,244 (both directions pooled); Jaccard 2,622; activation order 2,622; Pearson intensity correlation 1,212; Spearman intensity correlation 1,212. Untestable slots retain the planned denominator internally as p=1 placeholders, but exported p/q stay missing. Nominal p<.05 with q>=.05 is labelled exploratory/unadjusted only, not an established finding.
Cross-toolkit and cross-dataset comparisons summarize actual effect magnitudes, directions and adjusted/unadjusted decisions. They are descriptive, not new tests of toolkit-by-condition or dataset-by-condition interactions. A significant result in one dataset/toolkit and nonsignificant result in another is not itself a significant difference. Raw intensity amplitudes are not calibrated across toolkits; prefer standardized profile effects and rank-biserial synchronization effects for those comparisons. Correlation/coactivation does not establish causal coupling or toolkit accuracy. All available emotions are analysed; only Happy, Sad, Anger, Disgust and Surprise enter matched cross-dataset comparisons. Contempt (SASE-FE) and Fear (FRE) remain separate; Fear is exploratory.
Original SASE-FE timing is unverified. FRE uses the user-approved existing 38,172 sampled images, not all 379,705 video-header frames; exact sample-to-video timestamps are not established. All figures therefore use relative supplied-frame positions, not seconds. Original statistics and extraction outputs remain unchanged. No hypothetical or synthetic examples are generated; every figure is drawn from computed observations.'''


def verify(info,inventory,tr,sync,curves,prov,mapping):
    checks=[]
    def add(name,passed,detail):checks.append(dict(check=name,passed=bool(passed),detail=str(detail)))
    for r in inventory.itertuples():add('Existing statistics preserved: '+r.path,sha(r.path)==r.sha256,'SHA-256 unchanged')
    for r in prov.itertuples():add('Frame outputs preserved: '+r.path,sha(r.path)==r.sha256,'SHA-256 unchanged')
    add('Trajectory hypotheses',len(tr)==1044,f'Actual {len(tr)}; planned 2 windows x (348+174)')
    add('Synchronization hypotheses',len(sync)==31068,f'Actual {len(sync)}; planned 2 x (5*2622+2*1212)')
    for col in ['genuine_mean','posed_mean']:
        occ=curves[curves.measure.eq('occurrence')][col].dropna();add('Occurrence graph bounds '+col,occ.between(-1e-12,1+1e-12).all(),'Means are activation proportions')
    for family,subset in sync.groupby('family'):
        finite=subset.rank_biserial_r.dropna();add('Rank effect bounds '+family,finite.between(-1-1e-12,1+1e-12).all(),'Rank-biserial r bounded [-1,1]')
    zeros=sync[sync.status.eq('untestable_all_zero_differences')]
    add('All-zero Wilcoxon p/q missing',zeros.p_value.isna().all() and zeros.q_value.isna().all(),len(zeros))
    add('Nonnegative profile magnitudes',tr.rms_difference.dropna().ge(0).all(),'RMS is a nonnegative effect magnitude, not a directional coefficient')
    # Reconstruct observed RMS and signed means from actual exported profiles.
    reconstruction=curves.groupby(['window','toolkit','emotion','measure','AU'],observed=True).difference.agg(lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))).rename('reconstructed').reset_index()
    merged=tr.merge(reconstruction,on=['window','toolkit','emotion','measure','AU'],how='left',validate='one_to_one')
    add('Curve/profile effect reconstruction',np.allclose(merged.rms_difference,merged.reconstructed,equal_nan=True,rtol=1e-12,atol=1e-12),'Actual ten-segment mean differences reconstruct reported RMS')
    # Real-data repeatability check, not an invented example.
    first=next((info['output']/'computed').rglob('participant_segments.csv.gz'))
    raw=pd.read_csv(first,dtype={'participant':str});key=raw[['window','measure','AU']].iloc[0]
    part=raw[raw.window.eq(key.window)&raw.measure.eq(key.measure)&raw.AU.eq(key.AU)&raw.window_eligible]
    wide=part.pivot(index='participant',columns=['condition','segment'],values='value').reindex(columns=pd.MultiIndex.from_product([['genuine','posed'],range(1,11)])).dropna()
    if len(wide)>=2:
        g=wide.genuine.to_numpy();p=wide.posed.to_numpy()
        a,_=trajectory(g,p,'real_data_reproducibility');b,_=trajectory(g,p,'real_data_reproducibility')
        add('Fixed-seed real-data reproducibility',all((pd.isna(a[k]) and pd.isna(b[k])) or a[k]==b[k] for k in a),'Two calls on actual saved participant profiles')
    result=pd.DataFrame(checks);result.to_csv(info['output']/'Verification.csv',index=False)
    if not result.passed.all():raise ValueError('Dataset verification failed: '+str(result[~result.passed]))
    return result


def summary_tables(info,tr,sync):
    rows=[]
    for table,label,pcol in [(tr,'trajectory','global_p'),(sync,'synchronization','p_value')]:
        keys=['window','emotion','toolkit','measure']+(['family'] if label=='synchronization' else [])
        for key,g in table.groupby(keys,observed=True,sort=False):
            rows.append(dict(analysis=label,**dict(zip(keys,key)),planned=len(g),testable=int(g[pcol].notna().sum()),
                significant_FDR=int(g.q_value.lt(.05).sum()),exploratory_unadjusted_only=int((g[pcol].lt(.05)&~g.q_value.lt(.05)).sum())))
    summary=pd.DataFrame(rows);summary.to_csv(info['output']/'Results_By_Emotion_Toolkit.csv',index=False)
    tr[tr.significant_FDR].to_csv(info['output']/'Significant_Trajectories.csv',index=False)
    sync[sync.significant_FDR].to_csv(info['output']/'Significant_Synchronization.csv',index=False)
    tr[tr.exploratory_unadjusted_only].to_csv(info['output']/'Exploratory_Trajectories_Unadjusted_Only.csv',index=False)
    sync[sync.exploratory_unadjusted_only].to_csv(info['output']/'Exploratory_Synchronization_Unadjusted_Only.csv',index=False)
    return summary


def report(info,tr,sync,families,summary,figures,verification):
    from export_completed_test_document import paragraph,table,fmt
    out=info['output'];body=[paragraph(info['dataset']+': AU progression and synchronization',True)]
    for text in METHODS.splitlines():body.append(paragraph(text))
    def append(title,frame,columns):
        body.append(paragraph(title,True))
        body.append(table(columns,[[fmt(r[c],probability=c in ['p_value','global_p','q_value']) if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in columns] for r in frame.to_dict('records')]))
    append('FDR families and results',families,list(families.columns))
    for emotion in info['emotions']:
        append(emotion.title()+' results by toolkit/window',summary[summary.emotion.eq(emotion)],list(summary.columns))
        for window in ['whole','final_half']:
            tt=tr[tr.emotion.eq(emotion)&tr.window.eq(window)]
            ss=sync[sync.emotion.eq(emotion)&sync.window.eq(window)]
            counts=tt[tt.significant_FDR].groupby('measure',observed=True).size().to_dict()
            body.append(paragraph(f'{emotion.title()}, {window.replace("_"," ")}: {counts.get("occurrence",0)} occurrence and {counts.get("intensity",0)} intensity global profile tests survive FDR. These refer to complete profiles; average direction can conceal opposite segment-specific differences.'))
            for mode in ['occurrence','intensity']:
                hits=tt[tt.measure.eq(mode)&tt.significant_FDR].sort_values(['q_value','global_p'])
                if len(hits):
                    hit=hits.iloc[0];direction='genuine-labelled' if hit.signed_mean_difference>0 else 'posed-labelled' if hit.signed_mean_difference<0 else 'neither condition on average'
                    body.append(paragraph(f'The lowest-q {mode} profile is {LABEL[hit.toolkit]} {hit.AU}: paired n={int(hit.n_pairs)}, RMS difference={fmt(hit.rms_difference)}, average genuine-minus-posed difference={fmt(hit.signed_mean_difference)} (higher in {direction} sequences on average), global p={fmt(hit.global_p,True)}, q={fmt(hit.q_value,True)}. Selection by q is descriptive, not an independently validated AU selection.'))
            synhits=ss[ss.significant_FDR]
            body.append(paragraph(f'Synchronization: {len(synhits)} paired tests survive their metric-family FDR correction. '+('; '.join(f'{name}: {len(g)}' for name,g in synhits.groupby('family',observed=True)) if len(synhits) else 'No synchronization contrast is established by these corrected tests.')))
            if len(synhits):
                hit=synhits.sort_values(['q_value','p_value']).iloc[0]
                body.append(paragraph(f'The lowest-q synchronization contrast is {LABEL[hit.toolkit]} {hit.AU_A}/{hit.AU_B}, {hit.metric}: n={int(hit.n_pairs)}, genuine mean={fmt(hit.genuine_mean)}, posed mean={fmt(hit.posed_mean)}, rank-biserial r={fmt(hit.rank_biserial_r)} (95% bootstrap CI [{fmt(hit.r_ci_low)}, {fmt(hit.r_ci_high)}]), p={fmt(hit.p_value,True)}, q={fmt(hit.q_value,True)}. For activation order, a larger value means a larger B-minus-A first-observed relative position, not greater AU activation.'))
            body.append(paragraph(f'Exploratory unadjusted tendencies: {int(tt.exploratory_unadjusted_only.sum())} profiles and {int(ss.exploratory_unadjusted_only.sum())} synchronization contrasts have p<.05 without surviving FDR. They are listed separately and are not treated as confirmed findings.'))
            append(f'{emotion.title()} {window}: global FDR findings',tt[tt.significant_FDR],['toolkit','measure','AU','n_pairs','signed_mean_difference','rms_difference','mean_profile_dz','global_p','q_value'])
            append(f'{emotion.title()} {window}: strongest synchronization FDR findings (up to 20; full CSV supplied)',ss[ss.significant_FDR].sort_values(['q_value','p_value']).head(20),['toolkit','measure','AU_A','AU_B','metric','n_pairs','mean_difference','rank_biserial_r','r_ci_low','r_ci_high','p_value','q_value'])
            append(f'{emotion.title()} {window}: exploratory global profiles, not FDR findings',tt[tt.exploratory_unadjusted_only].sort_values('global_p').head(12),['toolkit','measure','AU','signed_mean_difference','rms_difference','global_p','q_value'])
            append(f'{emotion.title()} {window}: exploratory synchronization, not FDR findings (up to 12)',ss[ss.exploratory_unadjusted_only].sort_values('p_value').head(12),['toolkit','AU_A','AU_B','metric','rank_biserial_r','p_value','q_value'])
    append('Complete global trajectory results',tr,['window','emotion','toolkit','measure','AU','n_pairs','signed_mean_difference','rms_difference','rms_ci_low','rms_ci_high','rms_segment_dz','mean_profile_dz','global_p','q_value'])
    body.append(paragraph('Complete synchronization results, including all confidence intervals, are in Synchronization_Tests.csv and the Sync_Tests sheet of Consolidated_Results.xlsx. Publication graphs are indexed in Figure_Index.csv; Graph_Gallery.html links every figure. Participant-level CSV.GZ files are standard gzip-compressed CSVs.',False))
    body.append(paragraph(f'All {len(verification)} data, identity, count and preservation checks passed. No inference uses synthetic observations. Source files, previous statistics inventory and reproducibility scripts are saved alongside this report.'))
    body.append('<w:sectPr><w:pgSz w:w="23812" w:h="16838" w:orient="landscape"/><w:pgMar w:top="650" w:right="500" w:bottom="650" w:left="500"/></w:sectPr>')
    xml='<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join(body)+'</w:body></w:document>'
    template=BASE/'Genuine_vs_Posed'/'Completed_GvP_Tests_and_Results.docx'
    with zipfile.ZipFile(template) as src,zipfile.ZipFile(out/'Comprehensive_Report.docx','w',zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():dst.writestr(name,xml if name=='word/document.xml' else src.read(name))
    from html import escape
    gallery=['<!doctype html><meta charset="utf-8"><title>AU progression graphs</title><style>body{font:16px sans-serif;max-width:1400px;margin:auto;padding:25px}img{width:100%}article{margin:35px 0}a{color:#0072b2}</style>',f'<h1>{escape(info["dataset"])}: actual computed AU progression graphs</h1><p>Solid blue: genuine; dashed orange: posed. Bands are participant-bootstrap pointwise 95% CIs. Difference = genuine minus posed. Global q-values correct the full profile families. Relative frame position is not physical time.</p>']
    for r in figures.itertuples():
        png=Path(r.png).relative_to(out).as_posix();pdf=Path(r.pdf).relative_to(out).as_posix()
        gallery.append(f'<article><h2>{escape(r.emotion.title()+" / "+LABEL[r.toolkit]+" / "+r.window+" / "+r.measure+" / "+r.kind)}</h2><a href="{escape(pdf)}">Vector PDF</a> | <a href="{escape(png)}">300-DPI PNG</a><br><img loading="lazy" src="{escape(png)}"></article>')
    (out/'Graph_Gallery.html').write_text('\n'.join(gallery),encoding='utf-8')


def run_dataset(dataset,skip_plots=False):
    info=dataset_info(dataset);out=info['output'];out.mkdir(parents=True,exist_ok=True)
    inventory=audit(info)
    manifest,people=sequences(dataset);mapping=au_mapping()
    write_json(out/'Configuration.json',dict(dataset=dataset,seed=SEED,permutations=P,bootstrap_resamples=B,
        segments=10,window_start='whole=0; final_half=floor(N/2)',bins='numpy.array_split on supplied positions',
        people=people,n_participants=len(people),emotions=info['emotions'],valid_window_coverage=.8,threshold=.5,
        fdr='dataset/window/modality for trajectories; dataset/window/modality/metric-family for synchronization'))
    mapping.to_csv(out/'AU_Mapping.csv',index=False)
    for tool in TOOLS:
        for emotion in info['emotions']:process_group(info,tool,emotion,manifest,people,mapping)
    tr,sync,curves,elig,quality,prov,families=gather(info,mapping)
    verification=verify(info,inventory,tr,sync,curves,prov,mapping)
    summary=summary_tables(info,tr,sync)
    figures=plots(info,tr,curves) if not skip_plots else pd.DataFrame()
    settings=pd.DataFrame([dict(setting='Seed',value=str(SEED)),dict(setting='Permutations',value=str(P)),dict(setting='Bootstrap resamples',value=str(B)),dict(setting='Methods',value=METHODS),dict(setting='All observations',value='Actual saved outputs only; no extraction or synthetic examples')])
    workbook(out/'Consolidated_Results.xlsx',{'Settings':settings,'FDR_Families':families,'Trajectory_Tests':tr,'Trajectory_Curves':curves,
        'Sync_Tests':sync,'By_Emotion':summary,'Trajectory_Eligibility':elig,'Frame_Quality':quality,'Verification':verification})
    (out/'Methods.txt').write_text(METHODS,encoding='utf-8')
    if not skip_plots:report(info,tr,sync,families,summary,figures,verification)
    repro=out/'reproducibility';repro.mkdir(exist_ok=True)
    for name in ['au_dynamic_data.py','au_dynamic_statistics.py','run_au_dynamics.py']:
        shutil.copy2(ROOT/'analysis'/name,repro/name)
    write_json(out/'status.json',dict(status='complete' if not skip_plots else 'statistics_complete_graphs_pending',dataset=dataset,trajectory_tests=len(tr),synchronization_tests=len(sync),figure_sets=len(figures)))
    print(families.to_string(index=False),flush=True)
    return info,tr,sync,families


def compare(outputs):
    a,b=outputs;info=a[0];folder=info['output']/'Cross_Dataset_Comparison';folder.mkdir(exist_ok=True)
    combined=[]
    for idx,name,keys,fields in [(1,'Trajectory',['window','emotion','toolkit','measure','AU'],['n_pairs','signed_mean_difference','rms_difference','mean_profile_dz','rms_segment_dz','global_p','q_value','significant_FDR','exploratory_unadjusted_only']),
                                (2,'Synchronization',['window','emotion','toolkit','measure','AU_A','AU_B','metric'],['n_pairs','mean_difference','rank_biserial_r','r_ci_low','r_ci_high','p_value','q_value','significant_FDR','exploratory_unadjusted_only'])]:
        left=a[idx];right=b[idx]
        match=left[left.emotion.isin(EMOTIONS)][keys+fields].merge(right[right.emotion.isin(EMOTIONS)][keys+fields],on=keys,suffixes=('_SASE_FE','_FRE'),validate='one_to_one')
        effect='signed_mean_difference' if idx==1 else 'rank_biserial_r'
        x,y=match[effect+'_SASE_FE'],match[effect+'_FRE']
        match['same_direction']=np.where(x.notna()&y.notna(),np.where(np.sign(x)==np.sign(y),'Same','Opposite'),'Undefined')
        match['effect_FRE_minus_SASE_FE']=y-x
        if idx==1:
            # Shape consistency is descriptive; ten correlated bins are not
            # treated as independent observations for a correlation p-value.
            c1=pd.read_csv(a[0]['output']/'Trajectory_Curves.csv')
            c2=pd.read_csv(b[0]['output']/'Trajectory_Curves.csv')
            ck=keys+['segment']
            profile=c1[c1.emotion.isin(EMOTIONS)][ck+['difference']].merge(c2[c2.emotion.isin(EMOTIONS)][ck+['difference']],on=ck,suffixes=('_SASE_FE','_FRE'),validate='one_to_one')
            shape=[]
            for kk,g in profile.groupby(keys,observed=True,sort=False):
                xx=g.difference_SASE_FE.to_numpy();yy=g.difference_FRE.to_numpy()
                denominator=np.linalg.norm(xx)*np.linalg.norm(yy)
                shape.append(dict(zip(keys,kk),difference_profile_cosine_similarity=float(xx@yy/denominator) if len(g)==10 and denominator>0 and np.isfinite(xx).all() and np.isfinite(yy).all() else np.nan))
            match=match.merge(pd.DataFrame(shape),on=keys,how='left',validate='one_to_one')
        match['FDR_status']=np.select([match.significant_FDR_SASE_FE&match.significant_FDR_FRE,
            match.significant_FDR_SASE_FE,match.significant_FDR_FRE],['Both','SASE-FE only','FRE only'],default='Neither')
        match.to_csv(folder/(name+'_Cross_Dataset.csv'),index=False);combined.append(match)
    # Descriptive toolkit comparisons within each dataset, shared measured AUs/pairs only.
    toolkit_tables=[]
    for output in outputs:
        for idx,name,key,fields,effect in [(1,'trajectory',['window','emotion','measure','AU'],['rms_difference','mean_profile_dz','signed_mean_difference','q_value','n_pairs'],'signed_mean_difference'),
             (2,'synchronization',['window','emotion','measure','AU_A','AU_B','metric'],['rank_biserial_r','mean_difference','q_value','n_pairs'],'rank_biserial_r')]:
            table=output[idx]
            for tool_a,tool_b in combinations(TOOLS,2):
                x=table[table.toolkit.eq(tool_a)][key+fields];y=table[table.toolkit.eq(tool_b)][key+fields]
                match=x.merge(y,on=key,suffixes=('_A','_B'),validate='one_to_one')
                match['dataset']=output[0]['dataset'];match['analysis']=name;match['toolkit_A']=tool_a;match['toolkit_B']=tool_b
                ea,eb=match[effect+'_A'],match[effect+'_B']
                match['same_direction']=np.where(ea.notna()&eb.notna(),np.where(np.sign(ea)==np.sign(eb),'Same','Opposite'),'Undefined')
                toolkit_tables.append(match)
    tk=pd.concat(toolkit_tables,ignore_index=True);tk.to_csv(folder/'Cross_Toolkit_Descriptive_Comparisons.csv',index=False)
    notes=pd.DataFrame([dict(note='These tables compare observed effects and significance descriptively; no dataset-interaction or toolkit-interaction inferential test was run.'),
        dict(note='Only five shared emotions enter matched cross-dataset rows. Raw native intensity amplitudes are not calibrated across toolkits; use standardized profile effects or rank-biserial r.'),
        dict(note='Global profile significance is nondirectional: same_direction compares signed average differences only and can miss profile-shape reversals.'),
        dict(note='p<.05 with q>=.05 is exploratory only. Comparing significance across datasets is not a test of dataset difference.')])
    workbook(folder/'Both_Datasets_Comparison.xlsx',{'Notes':notes,'Trajectory':combined[0],'Synchronization':combined[1],'Between_Toolkits':tk,
        'SASE_FE_Contempt':a[1][a[1].emotion.eq('contempt')],'FRE_Fear':b[1][b[1].emotion.eq('fear')]})
    summaries=[]
    for table,name in zip(combined,['trajectory','synchronization']):
        for (window,emotion),g in table.groupby(['window','emotion'],observed=True):
            summaries.append(dict(analysis=name,window=window,emotion=emotion,comparisons=len(g),defined_direction=int(g.same_direction.ne('Undefined').sum()),
                same_direction=int(g.same_direction.eq('Same').sum()),both_FDR=int(g.FDR_status.eq('Both').sum()),
                SASE_FE_only_FDR=int(g.FDR_status.eq('SASE-FE only').sum()),FRE_only_FDR=int(g.FDR_status.eq('FRE only').sum()),
                both_nominal_only=int((g.exploratory_unadjusted_only_SASE_FE&g.exploratory_unadjusted_only_FRE).sum())))
    summary=pd.DataFrame(summaries)
    summary['emotion']=pd.Categorical(summary.emotion,EMOTIONS,ordered=True)
    summary['window']=pd.Categorical(summary.window,['whole','final_half'],ordered=True)
    summary=summary.sort_values(['analysis','window','emotion'],kind='stable')
    summary.to_csv(folder/'Cross_Dataset_Summary.csv',index=False)
    from export_completed_test_document import paragraph,table,fmt
    body=[paragraph('SASE-FE and FRE: progression and synchronization consistency',True),paragraph(METHODS),
        paragraph('Descriptive cross-dataset summary; counts do not test dataset differences',True),table(list(summary.columns),summary.astype(str).values.tolist())]
    for dataset,_,_,families in outputs:
        body.extend([paragraph(dataset['dataset']+' FDR families',True),table(list(families.columns),families.astype(str).values.tolist()),
            paragraph('Detailed per-emotion methods/results and graph gallery: '+str(dataset['output']/'Comprehensive_Report.docx'))])
    for emotion in EMOTIONS:
        for window in ['whole','final_half']:
            body.append(paragraph(f'{emotion.title()} - {window.replace("_"," ")}',True))
            for result,label in zip(combined,['Trajectory','Synchronization']):
                subset=result[result.emotion.eq(emotion)&result.window.eq(window)]
                defined=subset.same_direction.ne('Undefined');same=subset.same_direction.eq('Same')
                both=subset.FDR_status.eq('Both')
                body.append(paragraph(f'{label}: {int(same.sum())}/{int(defined.sum())} defined comparisons have the same signed direction; {int(both.sum())} are FDR-significant in both datasets. SASE-FE-only significance occurs in {int(subset.FDR_status.eq("SASE-FE only").sum())} rows and FRE-only in {int(subset.FDR_status.eq("FRE only").sum())}. These counts are descriptive and do not test a difference between datasets.'))
                shared=subset[both&same]
                if len(shared):
                    cols=['toolkit','measure']+(['AU','signed_mean_difference_SASE_FE','signed_mean_difference_FRE','rms_difference_SASE_FE','rms_difference_FRE','difference_profile_cosine_similarity'] if label=='Trajectory' else ['AU_A','AU_B','metric','rank_biserial_r_SASE_FE','rank_biserial_r_FRE'])+['q_value_SASE_FE','q_value_FRE']
                    top=shared.sort_values(['q_value_FRE','q_value_SASE_FE']).head(20)
                    body.append(paragraph('Concordant FDR findings (up to 20; descriptive selection)',True))
                    body.append(table(cols,[[fmt(r[c],probability=c.startswith('q_value')) if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols] for r in top.to_dict('records')]))
    for note in notes.note:body.append(paragraph(note))
    body.append('<w:sectPr><w:pgSz w:w="23812" w:h="16838" w:orient="landscape"/></w:sectPr>')
    xml='<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join(body)+'</w:body></w:document>'
    with zipfile.ZipFile(a[0]['output']/'Comprehensive_Report.docx') as src,zipfile.ZipFile(folder/'Cross_Dataset_Report.docx','w',zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():dst.writestr(name,xml if name=='word/document.xml' else src.read(name))
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',choices=['SASE-FE','FRE','both'],default='both');parser.add_argument('--statistics-only',action='store_true');args=parser.parse_args()
    datasets=['SASE-FE','FRE'] if args.dataset=='both' else [args.dataset]
    outputs=[run_dataset(dataset,args.statistics_only) for dataset in datasets]
    if len(outputs)==2 and not args.statistics_only:compare(outputs)
    print('Finished requested stages.',flush=True)


if __name__=='__main__':main()
