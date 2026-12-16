"""Validate actual computed exports and add descriptive consistency reporting.

No extraction, permutation or bootstrap inference is performed here.
"""
from pathlib import Path
import inspect,json,sys,zipfile,importlib.metadata,shutil
from itertools import combinations
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata
from au_dynamic_data import dataset_info,EMOTIONS,ROOT,TOOLS,sha
from genuine_vs_posed import rbc,bh_fixed,workbook
from au_data import valid_mask
from au_statistics import rng_for
from export_completed_test_document import paragraph,table,fmt


def synchronization_plots(info):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from html import escape
    from au_dynamic_data import LABEL
    out=info['output'];source=pd.read_csv(out/'Synchronization_Tests.csv');mapping=pd.read_csv(out/'AU_Mapping.csv')
    figures=[]
    for window in ['whole','final_half']:
        for emotion in info['emotions']:
            for tool in TOOLS:
                for measure in ['occurrence','intensity']:
                    g=source[source.window.eq(window)&source.emotion.eq(emotion)&source.toolkit.eq(tool)&source.measure.eq(measure)]
                    if not len(g):continue
                    aus=sorted(mapping[mapping.toolkit.eq(tool)&mapping.modality.eq(measure)].au)
                    index={a:i for i,a in enumerate(aus)}
                    metrics=['cooccurrence','conditional_occurrence','jaccard','activation_order'] if measure=='occurrence' else ['intensity_pearson','intensity_spearman']
                    folder=out/'Synchronization_Graphs'/window/tool/emotion;folder.mkdir(parents=True,exist_ok=True)
                    png=folder/(measure+'_synchronization.png');pdf=folder/(measure+'_synchronization.pdf')
                    figures.append(dict(dataset=info['dataset'],window=window,toolkit=tool,emotion=emotion,measure=measure,png=str(png),pdf=str(pdf)))
                    if png.exists() and pdf.exists():continue
                    fig,axes=plt.subplots(len(metrics),3,figsize=(16,len(metrics)*4.1),squeeze=False)
                    for ri,metric in enumerate(metrics):
                        block=g[g.family.eq(metric)]
                        for ci,field in enumerate(['genuine_mean','posed_mean','mean_difference']):
                            matrix=np.full((len(aus),len(aus)),np.nan);qq=np.full_like(matrix,np.nan)
                            for row in block.itertuples():
                                a,b=index[row.AU_A],index[row.AU_B]
                                value=getattr(row,field)
                                if row.metric=='conditional_A_given_B':a,b=b,a
                                matrix[a,b]=value;qq[a,b]=row.q_value
                                if metric!='conditional_occurrence':
                                    matrix[b,a]=-value if metric=='activation_order' else value
                                    qq[b,a]=row.q_value
                            signed=metric in ['activation_order','intensity_pearson','intensity_spearman']
                            difference=field=='mean_difference'
                            cmap=plt.get_cmap('RdBu_r' if signed or difference else 'viridis').copy();cmap.set_bad('#E6E6E6')
                            limit=2 if signed and difference else 1
                            ax=axes[ri,ci]
                            image=ax.imshow(np.ma.masked_invalid(matrix),vmin=-limit if signed or difference else 0,vmax=limit,
                                cmap=cmap,interpolation='none',aspect='equal')
                            if difference:
                                y,x=np.where(np.isfinite(matrix)&(qq<.05));ax.scatter(x,y,marker='*',c='black',s=12)
                            ax.set_xticks(range(len(aus)),aus,rotation=90,fontsize=6)
                            ax.set_yticks(range(len(aus)),aus,fontsize=6)
                            ax.set_title(metric.replace('_',' ')+' | '+['Genuine','Posed','Genuine minus posed'][ci],fontsize=9)
                            if metric=='conditional_occurrence':ax.set(xlabel='Target AU',ylabel='Conditioning AU')
                            elif metric=='activation_order':ax.set(xlabel='AU B',ylabel='AU A (positive = A observed earlier)')
                            else:ax.set(xlabel='AU B',ylabel='AU A')
                            fig.colorbar(image,ax=ax,shrink=.75)
                    fig.suptitle(f'{info["dataset"]} | {LABEL[tool]} | {emotion.title()} | {window.replace("_"," ")}\nPaired participant means; gray = not estimated; * = paired Wilcoxon family q<.05\nMirrored cells repeat one unordered-pair hypothesis; raw mean difference and rank-effect direction can differ.',fontsize=11)
                    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(png,dpi=300,bbox_inches='tight');fig.savefig(pdf,bbox_inches='tight');plt.close(fig)
        print(f'Synchronization heatmaps: {info["dataset"]} {window}',flush=True)
    frame=pd.DataFrame(figures);frame.to_csv(out/'Synchronization_Figure_Index.csv',index=False)
    html=['<!doctype html><meta charset="utf-8"><title>AU synchronization heatmaps</title><style>body{font:16px sans-serif;max-width:1500px;margin:auto;padding:24px}img{width:100%}</style>',f'<h1>{info["dataset"]}: computed synchronization heatmaps</h1><p>Pairwise participant means use subjects whose metric is defined in both conditions. Gray indicates missing/undefined or a diagonal not estimated. Stars mark Wilcoxon q&lt;.05; colors show raw means/differences, not rank-biserial r. Conditional maps read P(column AU | row AU). Activation-order maps show first-observed column-minus-row position, normalized by supplied-window length. Mirrored cells do not create extra hypotheses.</p>']
    for row in frame.itertuples():
        p=Path(row.png).relative_to(out).as_posix();v=Path(row.pdf).relative_to(out).as_posix()
        html.append(f'<h2>{escape(row.emotion.title()+" / "+LABEL[row.toolkit]+" / "+row.window+" / "+row.measure)}</h2><a href="{escape(v)}">PDF</a><br><img loading="lazy" src="{escape(p)}">')
    (out/'Synchronization_Graph_Gallery.html').write_text('\n'.join(html),encoding='utf-8')


def check_packages(path):
    rowcounts={};ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('Office ZIP CRC failure: '+str(path))
        for name in z.namelist():
            if name.startswith('xl/worksheets/') and name.endswith('.xml'):
                count=0
                with z.open(name) as f:
                    for _,node in ET.iterparse(f,events=['end']):
                        if node.tag=='{'+ns+'}f':raise ValueError('Unexpected Excel formula')
                        if node.tag=='{'+ns+'}row':count+=1
                        node.clear()
                rowcounts[name]=count-1
            elif name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
    return rowcounts


def validate_dataset(info):
    out=info['output'];checks=[]
    def add(name,ok,detail=''):checks.append(dict(check=name,passed=bool(ok),detail=str(detail)))
    state=json.loads((out/'status.json').read_text());add('All dataset stages complete',state['status']=='complete',state)
    tr=pd.read_csv(out/'Global_Trajectory_Tests.csv');sync=pd.read_csv(out/'Synchronization_Tests.csv')
    curves=pd.read_csv(out/'Trajectory_Curves.csv');families=pd.read_csv(out/'FDR_Families.csv')
    add('Profile hypotheses',len(tr)==1044,len(tr));add('Synchronization hypotheses',len(sync)==31068,len(sync))
    add('Profile hypotheses unique',not tr.duplicated(['window','toolkit','emotion','measure','AU']).any())
    add('Synchronization hypotheses unique',not sync.duplicated(['window','toolkit','emotion','measure','AU_A','AU_B','metric']).any())
    for label,d,pcol,group in [('trajectory',tr,'global_p',['window','measure']),('sync',sync,'p_value',['window','measure','family'])]:
        finite=d[pcol].dropna();add(label+' p-value bounds',finite.between(1/10001-1e-14,1).all())
        add(label+' permutation grid',np.allclose(finite*10001,np.round(finite*10001),atol=1e-9,rtol=0),'Plus-one Monte Carlo p-values')
        for key,g in d.groupby(group,observed=True):
            q=bh_fixed(g[pcol]);add(label+' fixed-family BH '+str(key),np.allclose(q,g.q_value,equal_nan=True,atol=1e-12))
        add(label+' significance flags',d.significant_FDR.eq(d.q_value.lt(.05)).all())
    actual_frames=0
    for folder in (out/'computed').glob('*/*'):
        if not folder.is_dir():continue
        seg=pd.read_csv(folder/'participant_segments.csv.gz',dtype={'participant':str})
        quality=pd.read_csv(folder/'quality.csv',dtype={'participant':str})
        cols=['participant','condition','window','measure','AU']
        summaries=seg.sort_values('segment').groupby(cols,sort=False).agg(n_bins=('segment','size'),frames=('total_frames','sum'))
        add('Ten segments in '+str(folder.relative_to(out)),summaries.n_bins.eq(10).all())
        ordered=seg.sort_values(cols+['segment'])
        gaps=ordered.groupby(cols,sort=False).original_start_position.shift(-1)-ordered.original_end_position-1
        add('Original positions continuous in '+str(folder.relative_to(out)),gaps.dropna().eq(0).all())
        expected=summaries.reset_index().merge(quality[['participant','condition','window','measure','window_frames']],on=['participant','condition','window','measure'],validate='many_to_one')
        add('All supplied positions assigned in '+str(folder.relative_to(out)),expected.frames.eq(expected.window_frames).all())
        add('Segment counts valid in '+str(folder.relative_to(out)),seg.valid_frames.le(seg.total_frames).all())
        # Verify signed-rank W/r on actual saved paired synchronization metrics.
        met=pd.read_csv(folder/'participant_synchronization.csv.gz',dtype={'participant':str})
        for sample in met[['window','measure','AU_A','AU_B','metric']].drop_duplicates().head(4).to_dict('records'):
            mask=np.ones(len(met),bool)
            for k,v in sample.items():mask&=met[k].eq(v).to_numpy()
            pairs=met[mask].pivot(index='participant',columns='condition',values='value').reindex(columns=['genuine','posed']).dropna()
            d=(pairs.genuine-pairs.posed).to_numpy();nz=d[d!=0]
            if not len(nz):continue
            ranks=rankdata(abs(nz));w=min(ranks[nz>0].sum(),ranks[nz<0].sum())
            mask2=sync.toolkit.eq(folder.parent.name)&sync.emotion.eq(folder.name)
            for k,v in sample.items():mask2&=sync[k].eq(v)
            row=sync[mask2].iloc[0]
            add('Actual-data W/r '+str(sample),np.isclose(w,row.W) and np.isclose(rbc(d),row.rank_biserial_r),len(d))
    primary=pd.read_csv(out/'Figure_Index.csv');secondary=pd.read_csv(out/'Synchronization_Figure_Index.csv')
    add('216 progression figure specifications',len(primary)==216,len(primary))
    add('72 synchronization figure specifications',len(secondary)==72,len(secondary))
    index=pd.concat([primary,secondary],ignore_index=True)
    for r in index.itertuples():
        png=Path(r.png);pdf=Path(r.pdf)
        with Image.open(png) as im:
            dpi=im.info.get('dpi',(0,0));size=im.size
            ok=min(size)>800 and all(299<=x<=301 for x in dpi);im.verify()
        add('300-DPI PNG '+str(png.relative_to(out)),ok,dict(pixels=size,dpi=dpi))
        with pdf.open('rb') as f:
            header=f.read(5);f.seek(max(0,pdf.stat().st_size-1024));tail=f.read()
        add('PDF '+str(pdf.relative_to(out)),header==b'%PDF-' and b'%%EOF' in tail)
    rows=check_packages(out/'Consolidated_Results.xlsx')
    add('Consolidated workbook data rows',31068 in rows.values() and 1044 in rows.values(),rows)
    check_packages(out/'Comprehensive_Report.docx');add('Word report package',True)
    for source_table,label in [('Existing_Statistics_Inventory.csv','previous statistics'),('Source_Frame_Output_Provenance.csv','frame outputs')]:
        entries=pd.read_csv(out/source_table)
        add(label+' unchanged',all(sha(r.path)==r.sha256 for r in entries.itertuples()),len(entries))
    previous=pd.read_csv(out/'Verification.csv');add('Original numerical checks passed',previous.passed.all(),len(previous))
    result=pd.DataFrame(checks);result.to_csv(out/'Final_Deliverable_Verification.csv',index=False)
    if not result.passed.all():raise ValueError(result[~result.passed].to_string())
    return dict(dataset=info['dataset'],verification_checks=len(result),figure_specs=len(index),pngs=len(index),pdfs=len(index),
        global_tests=len(tr),sync_tests=len(sync),FDR_significant_trajectories=int(tr.significant_FDR.sum()),FDR_significant_sync=int(sync.significant_FDR.sum()))


def exploratory_and_toolkit_reports(infos):
    folder=infos[0]['output']/'Cross_Dataset_Comparison';all_tendencies=[];notes=[]
    for name,pcol,effect in [('Trajectory','global_p','signed_mean_difference'),('Synchronization','p_value','rank_biserial_r')]:
        matched=pd.read_csv(folder/(name+'_Cross_Dataset.csv'))
        candidate=matched[(matched.same_direction.eq('Same'))&matched[pcol+'_SASE_FE'].lt(.05)&matched[pcol+'_FRE'].lt(.05)&~matched.FDR_status.eq('Both')].copy()
        candidate['selection']='Same signed direction; both nominal p<.05; not FDR-significant in both datasets'
        candidate['larger_nominal_p']=candidate[[pcol+'_SASE_FE',pcol+'_FRE']].max(axis=1)
        candidate['emotion']=pd.Categorical(candidate.emotion,EMOTIONS,ordered=True)
        candidate['window']=pd.Categorical(candidate.window,['whole','final_half'],ordered=True)
        candidate=candidate.sort_values(['window','emotion','larger_nominal_p'],kind='stable')
        candidate.to_csv(folder/(name+'_Exploratory_Concordance.csv'),index=False);all_tendencies.append(candidate)
        notes.append(dict(analysis=name,matched_tests=len(matched),FDR_in_both=int(matched.FDR_status.eq('Both').sum()),
            FDR_in_both_same_mean_direction=int((matched.FDR_status.eq('Both')&matched.same_direction.eq('Same')).sum()),
            exploratory_concordant=len(candidate)))
    # Consensus over all measuring toolkits; no new inferential comparison.
    consensuses=[]
    for info in infos:
        for name,key,effect in [('Trajectory',['window','emotion','measure','AU'],'signed_mean_difference'),
             ('Synchronization',['window','emotion','measure','AU_A','AU_B','metric'],'rank_biserial_r')]:
            source=pd.read_csv(info['output']/('Global_Trajectory_Tests.csv' if name=='Trajectory' else 'Synchronization_Tests.csv'))
            rows=[]
            for kk,g in source.groupby(key,observed=True,sort=False):
                if len(g)<2:continue
                finite=g[effect].notna();sgn=np.sign(g.loc[finite,effect])
                same=len(sgn)==len(g) and len(set(sgn))==1
                rows.append(dict(dataset=info['dataset'],analysis=name,**dict(zip(key,kk)),n_measuring=len(g),
                    n_defined=int(finite.sum()),n_FDR=int(g.q_value.lt(.05).sum()),all_same_direction=same,
                    all_FDR_same_direction=same and g.q_value.lt(.05).all(),
                    effect_min=g.loc[finite,effect].min(),effect_max=g.loc[finite,effect].max(),toolkits=';'.join(g.toolkit)))
            frame=pd.DataFrame(rows);frame['emotion']=pd.Categorical(frame.emotion,info['emotions'],ordered=True)
            frame['window']=pd.Categorical(frame.window,['whole','final_half'],ordered=True)
            frame=frame.sort_values(['window','emotion']+(['AU'] if name=='Trajectory' else ['AU_A','AU_B','metric']),kind='stable')
            frame.to_csv(folder/(info['dataset']+'_'+name+'_Toolkit_Concordance.csv'),index=False);consensuses.append(frame)
    summary=pd.DataFrame(notes);summary.to_csv(folder/'Exploratory_And_FDR_Concordance_Summary.csv',index=False)
    context=pd.DataFrame([dict(note='Exploratory concordance is selected after observing nominal p-values and does not survive FDR in both datasets. Thousands of comparisons can produce chance concordance. These are tendencies, not confirmatory replication.'),
        dict(note='For global profiles the direction variable is the average genuine-minus-posed difference, not a global shape direction. Difference-profile cosine similarity measures the alignment of the actual ten-bin mean-difference vectors; no p-value is assigned to ten dependent bins.'),
        dict(note='Toolkit concordance is descriptive agreement of effects and q decisions, not a formal interaction or difference-of-effects test.')])
    workbook(folder/'Exploratory_And_Toolkit_Concordance.xlsx',{'Notes':context,'Summary':summary,'Trajectory_Tendencies':all_tendencies[0],
        'Sync_Tendencies':all_tendencies[1],'SASE_Traj_Toolkits':consensuses[0],'SASE_Sync_Toolkits':consensuses[1],
        'FRE_Traj_Toolkits':consensuses[2],'FRE_Sync_Toolkits':consensuses[3]})
    extra=[paragraph('Additional descriptive consistency and exploratory findings',True)]
    for text in context.note:extra.append(paragraph(text))
    extra.append(table(list(summary.columns),summary.astype(str).values.tolist()))
    for emotion in EMOTIONS:
        for window in ['whole','final_half']:
            extra.append(paragraph(emotion.title()+' / '+window.replace('_',' '),True))
            for frame,name,effect,pcol in [(all_tendencies[0],'Trajectory','signed_mean_difference','global_p'),
                                          (all_tendencies[1],'Synchronization','rank_biserial_r','p_value')]:
                g=frame[frame.emotion.eq(emotion)&frame.window.eq(window)]
                extra.append(paragraph(f'{name}: {len(g)} same-direction nominal tendencies are present without FDR significance in both datasets. They are exploratory only.'))
                if len(g):
                    cols=['toolkit','measure']+(['AU'] if name=='Trajectory' else ['AU_A','AU_B','metric'])+[
                        effect+'_SASE_FE',effect+'_FRE',pcol+'_SASE_FE',pcol+'_FRE','q_value_SASE_FE','q_value_FRE']
                    top=g.sort_values('larger_nominal_p').head(20)
                    extra.append(table(cols,[[fmt(r[c],probability=c.startswith(('global_p','p_value','q_value'))) if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols] for r in top.to_dict('records')]))
    for consensus in consensuses:
        if not len(consensus):continue
        chosen=consensus[consensus.all_FDR_same_direction]
        label=consensus.dataset.iloc[0]+' '+consensus.analysis.iloc[0]
        extra.append(paragraph(label+': all-measuring-toolkit concordance',True))
        extra.append(paragraph(f'{len(chosen)} AU/emotion/window/measurement combinations are FDR-significant in every measuring toolkit (at least two), with the same signed direction. This is descriptive concordance, not proof of equivalent effects.'))
        if len(chosen):extra.append(table(list(chosen.columns),chosen.astype(str).values.tolist()))
    ns='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    original=folder/'Cross_Dataset_Report.docx'
    target=folder/'Cross_Dataset_Report_With_Exploratory_Findings.docx'
    with zipfile.ZipFile(original) as src,zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as dst:
        root=ET.fromstring(src.read('word/document.xml'));body=root.find('{'+ns+'}body')
        section=body.find('{'+ns+'}sectPr')
        if section is not None:body.remove(section)
        fragment=ET.fromstring('<w:body xmlns:w="'+ns+'">'+''.join(extra)+'</w:body>')
        for node in fragment:body.append(node)
        if section is not None:body.append(section)
        for name in src.namelist():dst.writestr(name,ET.tostring(root,encoding='utf-8',xml_declaration=True) if name=='word/document.xml' else src.read(name))
    check_packages(target);check_packages(folder/'Exploratory_And_Toolkit_Concordance.xlsx')
    check_packages(folder/'Both_Datasets_Comparison.xlsx')
    return summary


def main():
    infos=[dataset_info(d) for d in ['SASE-FE','FRE']]
    for info in infos:synchronization_plots(info)
    checks=[validate_dataset(info) for info in infos]
    concordance=exploratory_and_toolkit_reports(infos)
    versions={}
    for package in ['numpy','pandas','scipy','matplotlib','scikit-learn','Pillow']:
        versions[package]=importlib.metadata.version(package)
    versions['python']=sys.version
    identities=[]
    for func in [valid_mask,rbc,bh_fixed,rng_for]:
        identities.append(dict(function=func.__name__,source_file=inspect.getsourcefile(func),
            file_sha256=sha(inspect.getsourcefile(func)),source=inspect.getsource(func)))
    for info,check in zip(infos,checks):
        out=info['output'];(out/'Software_Versions.json').write_text(json.dumps(versions,indent=2))
        (out/'Reused_Functions.json').write_text(json.dumps(identities,indent=2))
        (out/'Completion.json').write_text(json.dumps(dict(status='complete',all_checks_passed=True,**check),indent=2))
        repro=out/'reproducibility'
        shutil.copy2(Path(__file__),repro/Path(__file__).name)
        text='''Completed ten-segment AU progression and frame-level synchronization analysis.
Use Comprehensive_Report.docx for methods and per-emotion findings.
Open Graph_Gallery.html to browse all 216 progression figures for this dataset;
Synchronization_Graph_Gallery.html contains 72 synchronization heatmap figures.
Figure_Index.csv and Synchronization_Figure_Index.csv list 300-DPI PNG and PDF paths.
Each toolkit/emotion/window/modality has progression,
genuine-minus-posed difference, and heatmap figures, covering every native AU.
Consolidated_Results.xlsx contains all profile/synchronization tests, curve estimates,
eligibility and quality summaries. Full participant measurements are CSV.GZ files
(gzip-compressed CSV); these long files are not intended as one Excel worksheet.
FDR families are explicit in FDR_Families.csv. Raw-p-only exploratory tendencies
are exported separately. All-zero or undefined synchronization metrics stay missing
in inference; raw AU absence is not treated as a detection failure.
Only existing outputs were read. No AU model was rerun, no previous result overwritten,
and no hypothetical/synthetic observations or illustrative results were generated.
The sibling Cross_Dataset_Comparison directory is saved under the SASE-FE dataset's
new Statistics subfolder and compares both datasets descriptively, including
exploratory concordance and toolkit consistency. Its most complete narrative is
Cross_Dataset_Report_With_Exploratory_Findings.docx.
Software versions and reused function source identities are included. Run the scripts
from their original project analysis directory, with the existing input directories;
the reproduction subfolder is a source snapshot, not a standalone data bundle.
'''
        (out/'README.txt').write_text(text,encoding='utf-8')
    summary_path=infos[0]['output']/'Cross_Dataset_Comparison'/'Whole_Study_Summary.txt'
    lines=['Observed FDR findings (seed 20261116; 10,000 permutations; 2,000 participant draws):']
    for info in infos:
        families=pd.read_csv(info['output']/'FDR_Families.csv')
        lines.append(info['dataset']+'\n'+families.to_string(index=False))
    lines.extend(['\nCross-dataset concordance is descriptive, not an interaction test.',concordance.to_string(index=False),
        '\nAll publication images, Office exports, hypotheses/family counts and original file hashes passed validation.',
        'All results use supplied relative frame positions, not seconds; FRE uses the approved sampled images.',
        'No absence of significance should be interpreted as equivalence or proof of emotional authenticity.'])
    summary_path.write_text('\n\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(status='complete',datasets=checks,comparison=concordance.to_dict('records')),indent=2))


if __name__=='__main__':main()
