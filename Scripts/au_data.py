# Audit source images and completed CSVs; construct separate harmonized values.
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ID=['subject','emotion','authenticity','sequence','relative_folder']


def of3_mapping_usable(cfg):
    return cfg.get('openface3_au_order_verified',False) or cfg.get('openface3_demo_mapping_accepted',False)


def mapping_status(tool,cfg):
    if tool!='openface_3.0':return 'verified_named_output'
    if cfg.get('openface3_au_order_verified',False):return 'verified_named_output'
    if cfg.get('openface3_demo_mapping_accepted',False):return 'official_demo_labels_adopted_by_user'
    return 'blocked_unverified_checkpoint_order'


def natural(name):
    return [int(v) if v.isdigit() else v.lower() for v in re.split(r'(\d+)',name)]


def source_sequences(cfg):
    result=[]
    for directory,dirs,files in os.walk(ROOT/cfg['dataset_directory']):
        dirs.sort(key=natural)
        names=sorted([n for n in files if Path(n).suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}],key=natural)
        if not names:continue
        order_keys=[tuple(int(x) for x in re.findall(r'\d+',Path(name).stem)) for name in names]
        if any(not key for key in order_keys) or len(set(order_keys))!=len(order_keys):
            raise ValueError(f'Ambiguous numerical filename order in {directory}')
        rel=Path(directory).relative_to(ROOT/cfg['dataset_directory'])
        label=cfg['sequence_labels'].get(rel.name)
        if label is None:raise ValueError(f'Unmapped sequence label: {rel}')
        if len(rel.parts)!=2:raise ValueError(f'Unrecognized subject/sequence hierarchy: {rel}')
        result.append(dict(subject=rel.parts[0],sequence=rel.name,emotion=label[0],authenticity=label[1],
            relative_folder=rel.as_posix(),n_original_frames=len(names),filenames=names))
    if not result:raise ValueError('No original images found')
    return result


def mapping(cfg):
    rows=[]
    for tool in cfg['toolkits']:
        all_occ={'openface_2.2':[1,2,4,5,6,7,9,10,12,14,15,17,20,23,25,26,28,45],
                 'openface_3.0':[1,2,4,6,9,12,25,26],
                 'py-feat':[1,2,4,5,6,7,9,10,11,12,14,15,17,20,23,24,25,26,28,43],
                 'libreface':[1,2,4,6,7,10,12,14,15,17,23,24]}
        for modality,aus in [('occurrence',[f'AU{i:02d}' for i in all_occ[tool]]),('intensity',cfg['intensity_aus'])]:
            if modality=='intensity' and tool not in cfg['intensity_toolkits']:continue
            for au in aus:
                n=int(au[2:])
                raw=(au+('_c' if modality=='occurrence' else '_r') if tool=='openface_2.2' else
                     au+'_prob' if tool=='openface_3.0' else au if tool=='py-feat' else
                     f'au_{n}'+('_intensity' if modality=='intensity' else ''))
                binary=modality=='occurrence' and tool in ['openface_2.2','libreface']
                rows.append(dict(toolkit=tool,modality=modality,au=au,raw_column=raw,confirmatory=au in cfg[modality+'_aus'],
                    harmonized_column=f'{modality}_{au}',output_type='binary' if binary else 'intensity' if modality=='intensity' else 'detection_score',
                    minimum=0,maximum=5 if modality=='intensity' else 1,
                    mapping_status=mapping_status(tool,cfg),
                    implementation=cfg['versions'][tool]))
    return pd.DataFrame(rows)


def bin_labels(n):
    out=np.empty(n,dtype=object)
    for label,idx in zip(['early','middle','late'],np.array_split(np.arange(n),3)):
        out[idx]=label
    return out


def valid_mask(d,columns):
    return d.success.eq(1).to_numpy() & np.isfinite(d[columns].to_numpy(float)).all(axis=1)


def complete_pair(counts,subject,emotion):
    return all(counts.get((subject,emotion,a),0)==1 for a in ['genuine','posed'])


def load_output(seq,tool,maps,cfg):
    path=ROOT/tool/seq['relative_folder']/'aus.csv'
    marker=path.with_suffix('.complete.json')
    if not path.exists() or not marker.exists():return None,dict(status='pending_extraction')
    columns=pd.read_csv(path,nrows=0).columns.tolist()
    required=['subject','sequence','emotion','condition','frame_index','image_filename','source_relative_path','success']
    raw=maps.loc[maps.toolkit.eq(tool),'raw_column'].tolist()
    missing=[c for c in required+raw if c not in columns]
    if missing:return None,dict(status='invalid',reason='missing_columns:'+','.join(missing))
    d=pd.read_csv(path,usecols=required+raw,dtype={'subject':str,'image_filename':str})
    expected=seq['filenames']
    problems=[]
    duplicates=int(d.image_filename.duplicated().sum())
    missing_frames=len(set(expected)-set(d.image_filename))
    extra_frames=len(set(d.image_filename)-set(expected))
    if duplicates:problems.append(f'duplicate_frames:{duplicates}')
    if missing_frames or extra_frames:problems.append(f'missing_frames:{missing_frames};extra_frames:{extra_frames}')
    if d.image_filename.tolist()!=expected:problems.append('frame_order_mismatch')
    expected_paths=[seq['relative_folder']+'/'+n for n in expected]
    if d.source_relative_path.tolist()!=expected_paths:problems.append('source_path_mismatch')
    if d.frame_index.tolist()!=list(range(1,len(expected)+1)):problems.append('frame_index_mismatch')
    if not d.subject.eq(seq['subject']).all() or not d.sequence.eq(seq['sequence']).all() or not d.emotion.eq(seq['emotion']).all():problems.append('identity_or_emotion_mismatch')
    condition='real' if seq['authenticity']=='genuine' else 'fake'
    if not d.condition.eq(condition).all():problems.append('authenticity_mismatch')
    completed=json.loads(marker.read_text())
    if completed.get('frames')!=len(expected):problems.append('completion_marker_count_mismatch')
    if not d.success.isin([0,1]).all():problems.append('invalid_success_flag')
    for r in maps[maps.toolkit.eq(tool)].itertuples():
        vals=pd.to_numeric(d[r.raw_column],errors='coerce')
        if (d.success.eq(1)&~np.isfinite(vals)).any():
            # Missing AU predictions are audited separately; never replaced by zero.
            pass
        finite=vals.dropna()
        if ((finite<r.minimum-1e-7)|(finite>r.maximum+1e-7)).any():problems.append('out_of_range:'+r.raw_column)
        if r.output_type=='binary' and not finite.isin([0,1]).all():problems.append('nonbinary:'+r.raw_column)
        d[r.raw_column]=vals
    quality=dict(status='invalid' if problems else 'complete',reason='|'.join(problems),
        duplicate_records=duplicates,missing_frame_records=missing_frames,extra_frame_records=extra_frames,
        n_output_rows=len(d),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if problems:return None,quality
    d['bin']=bin_labels(len(expected))
    return d,quality


def audit(cfg,write_frames=False,output_directory=None):
    HERE=Path(output_directory) if output_directory is not None else globals()['HERE']
    HERE.mkdir(parents=True,exist_ok=True)
    sequences=source_sequences(cfg)
    maps=mapping(cfg);maps.to_csv(HERE/'toolkit_au_mapping.csv',index=False)
    counts={}
    for seq in sequences:
        k=(seq['subject'],seq['emotion'],seq['authenticity']);counts[k]=counts.get(k,0)+1
    exceptions=[]
    for subject,emotion in sorted({(s['subject'],s['emotion']) for s in sequences}):
        g=counts.get((subject,emotion,'genuine'),0);p=counts.get((subject,emotion,'posed'),0)
        if g!=1 or p!=1:exceptions.append(dict(subject=subject,emotion=emotion,genuine_sequences=g,posed_sequences=p))
    pd.DataFrame(exceptions,columns=['subject','emotion','genuine_sequences','posed_sequences']).to_csv(HERE/'pair_exceptions.csv',index=False)
    manifest=[];quality=[];cache={};bin_rows=[]
    for seq in sequences:
        row={k:v for k,v in seq.items() if k!='filenames'}
        paired=complete_pair(counts,seq['subject'],seq['emotion'])
        row['matched_pair_available']=paired
        for tool in cfg['toolkits']:
            d,q=load_output(seq,tool,maps,cfg)
            q.update({k:seq[k] for k in ID});q['toolkit']=tool;q['n_original_frames']=seq['n_original_frames']
            row[tool+'_status']=q['status']
            if d is not None:
                detection=d.success.eq(1).to_numpy()
                q['n_detection_success']=int(detection.sum())
                q['detection_success_rate']=float(detection.mean())
                row[tool+'_detection_success_rate']=q['detection_success_rate']
                row[tool+'_n_detection_success']=q['n_detection_success']
                for modality in ['occurrence','intensity']:
                    mm=maps[(maps.toolkit==tool)&(maps.modality==modality)&maps.confirmatory]
                    if mm.empty:continue
                    valid=valid_mask(d,mm.raw_column)
                    q[modality+'_valid_frames']=int(valid.sum())
                    q[modality+'_coverage']=float(valid.mean())
                    q[modality+'_missing_predictions_after_detection']=int((detection&~valid).sum())
                    row[tool+'_'+modality+'_valid_frames']=int(valid.sum())
                    row[tool+'_'+modality+'_coverage']=float(valid.mean())
                    for b in ['early','middle','late']:
                        mask=d.bin.eq(b).to_numpy()
                        bin_rows.append(dict(**{k:seq[k] for k in ID},toolkit=tool,modality=modality,bin=b,
                            original_frames=int(mask.sum()),valid_frames=int((mask&valid).sum()),
                            missing_frames=int((mask&~valid).sum())))
                    d[modality+'_valid']=valid
                    for m in mm.itertuples():
                        # Raw values retained in separate columns, including failure rows.
                        d['raw_'+m.raw_column]=d[m.raw_column]
                        d[f'{modality}_{m.au}']=d[m.raw_column].where(valid)
                cache[(seq['relative_folder'],tool)]=d
                d['au_mapping_status']=mapping_status(tool,cfg)
                if tool=='openface_3.0' and not of3_mapping_usable(cfg):
                    d.drop(columns=[c for c in d if c.startswith('occurrence_AU')],inplace=True)
                if write_frames:
                    out=HERE/'harmonized_frame_level_data'/tool/seq['relative_folder']/'frames.csv.gz'
                    out.parent.mkdir(parents=True,exist_ok=True)
                    d.to_csv(out,index=False,compression='gzip')
            else:
                for suffix in ['detection_success_rate','n_detection_success','occurrence_valid_frames','occurrence_coverage']:
                    row[tool+'_'+suffix]=np.nan
            quality.append(q)
        row['exclusion_reason']='unmatched_or_duplicate_sequence_pair' if not paired else ''
        manifest.append(row)
    manifest=pd.DataFrame(manifest);quality=pd.DataFrame(quality)
    manifest.to_csv(HERE/'sequence_manifest_wide.csv',index=False)
    long=quality.copy().rename(columns={'subject':'subject_id','sequence':'sequence_id','relative_folder':'relative_path','n_original_frames':'total_frames','occurrence_valid_frames':'valid_frames','occurrence_coverage':'valid_frame_fraction'})
    long['failed_frames']=long.total_frames-long.get('valid_frames',np.nan)
    first=['subject_id','emotion','authenticity','sequence_id','relative_path','total_frames','toolkit','valid_frames','failed_frames','valid_frame_fraction']
    long.reindex(columns=first+[c for c in long if c not in first]).to_csv(HERE/'dataset_manifest.csv',index=False)
    pairs=manifest[manifest.matched_pair_available].groupby('emotion',as_index=False).agg(n_sequences=('sequence','size'),n_complete_pairs=('subject','nunique'))
    pairs.to_csv(HERE/'complete_pair_summary.csv',index=False)
    quality.to_csv(HERE/'extraction_quality.csv',index=False)
    pd.DataFrame(bin_rows).to_csv(HERE/'bin_missingness.csv',index=False)
    completed=int(quality.status.eq('complete').sum())
    summary=dict(subjects=manifest.subject.nunique(),sequences=len(sequences),
        original_retained_images=int(manifest.n_original_frames.sum()),
        matched_genuine_posed_pairs=int(manifest.matched_pair_available.sum()//2),
        completed_toolkit_sequence_outputs=completed,expected_toolkit_sequence_outputs=len(sequences)*len(cfg['toolkits']),
        all_extractions_complete=bool(quality.status.eq('complete').all()),
        invalid_outputs=int(quality.status.eq('invalid').sum()),pair_exceptions=len(exceptions),
        openface3_mapping_verified=cfg['openface3_au_order_verified'],
        openface3_demo_mapping_accepted=cfg.get('openface3_demo_mapping_accepted',False))
    (HERE/'audit_summary.json').write_text(json.dumps(summary,indent=2))
    return sequences,manifest,quality,cache,summary


def features(cfg,sequences,manifest,cache,output_directory=None):
    HERE=Path(output_directory) if output_directory is not None else globals()['HERE']
    HERE.mkdir(parents=True,exist_ok=True)
    rows=[];exclusions=[]
    paired=manifest.set_index('relative_folder').matched_pair_available.to_dict()
    for modality in ['occurrence','intensity']:
        tools=cfg['toolkits'] if modality=='occurrence' else cfg['intensity_toolkits']
        if modality=='occurrence' and not of3_mapping_usable(cfg):continue
        aus=cfg[modality+'_aus']
        for seq in sequences:
            rel=seq['relative_folder']
            masks={t:cache[(rel,t)][modality+'_valid'].to_numpy(bool) for t in tools}
            common=np.logical_and.reduce(list(masks.values()))
            eligible=paired[rel] and all(v.mean()>=cfg['minimum_valid_frame_coverage'] for v in masks.values())
            for scenario,thr,intersection in ([('primary',.5,False),('common_frames',.5,True)]+[(f'threshold_{t:.2f}',t,False) for t in [.3,.7]] if modality=='occurrence' else [('primary',.5,False),('common_frames',.5,True)]):
                for tool in tools:
                    d=cache[(rel,tool)];valid=common if intersection else masks[tool]
                    bins=bin_labels(len(valid))
                    bins_ok=all((valid&(bins==b)).any() for b in ['early','middle','late'])
                    for au in aus:
                        values=d[f'{modality}_{au}'].to_numpy(float)
                        if modality=='occurrence' and tool in ['openface_3.0','py-feat']:
                            values=np.where(np.isfinite(values),(values>=thr).astype(float),np.nan)
                        means={b:np.mean(values[valid&(bins==b)]) if (valid&(bins==b)).any() else np.nan for b in ['early','middle','late']}
                        measurements={'aggregate':np.mean(values[valid]) if valid.any() else np.nan,
                            **means,'middle_prominence':means['middle']-(means['early']+means['late'])/2,
                            'early_to_late':means['late']-means['early']}
                        if modality=='intensity':measurements['p90']=np.quantile(values[valid],.9) if valid.any() else np.nan
                        for feature,value in measurements.items():
                            rows.append(dict(**{k:seq[k] for k in ID},toolkit=tool,modality=modality,scenario=scenario,
                                threshold=thr if modality=='occurrence' and tool in ['openface_3.0','py-feat'] else np.nan,
                                au=au,feature=feature,value=value,coverage=float(valid.mean()),
                                eligible=bool(eligible and (bins_ok or feature in ['aggregate','p90']))))
                    if not eligible or not bins_ok:
                        exclusions.append(dict(**{k:seq[k] for k in ID},toolkit=tool,modality=modality,scenario=scenario,
                            reason='coverage_below_80_percent_or_unmatched_pair' if not eligible else 'empty_original_position_bin',
                            affects='all_features' if not eligible else 'progression_only'))
    f=pd.DataFrame(rows)
    # Pair exclusion is common across compared tools, preserving fair comparisons.
    pair_exclusions=[]
    for keys,idx in f.groupby(['modality','scenario','subject','emotion','feature']).groups.items():
        block=f.loc[idx]
        need=(len(cfg['toolkits']) if keys[0]=='occurrence' else len(cfg['intensity_toolkits']))*2
        keep=block.eligible.all() and len(block[['toolkit','authenticity']].drop_duplicates())==need
        f.loc[idx,'eligible']=bool(keep)
        if not keep:
            pair_exclusions.append(dict(zip(['modality','scenario','subject','emotion','feature'],keys),
                reason='incomplete_pair_or_inadequate_coverage_or_empty_bin_in_a_compared_toolkit'))
    pd.DataFrame(pair_exclusions).to_csv(HERE/'pair_exclusions.csv',index=False)
    pd.DataFrame(exclusions).to_csv(HERE/'sequence_exclusions.csv',index=False)
    f[f.modality.eq('occurrence')&f.feature.eq('aggregate')].to_csv(HERE/'occurrence_sequence_features.csv',index=False)
    f[f.modality.eq('intensity')&f.feature.isin(['aggregate','p90'])].to_csv(HERE/'intensity_sequence_features.csv',index=False)
    f[~f.feature.isin(['aggregate','p90'])].to_csv(HERE/'ordered_frame_progression_features.csv',index=False)
    return f
