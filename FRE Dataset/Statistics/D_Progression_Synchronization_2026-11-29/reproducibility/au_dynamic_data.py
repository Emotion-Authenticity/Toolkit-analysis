"""Read-only native-AU loader and relative-position/synchronization summaries."""
from pathlib import Path
from itertools import combinations
import hashlib,json,gzip,csv
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from au_data import valid_mask,natural
from au_emotion_correlations import au_mapping

ROOT=Path(__file__).resolve().parents[1]
HOME=Path(r'C:\Users\nadai\Desktop\Four Toolkits Analysis')
BASE=Path(r'C:\Users\nadai\Desktop\Four Toolkit Tests\supplementary_submission')
TAG='D_Progression_Synchronization_2026-11-29'
TOOLS=['openface_2.2','openface_3.0','py-feat','libreface']
LABEL=dict(zip(TOOLS,['OpenFace 2.2','OpenFace 3.0','Py-Feat','LibreFace']))
EMOTIONS=['happy','sad','anger','disgust','surprise']
ALIAS={'Happy':'happy','Sad':'sad','Angry':'anger','Anger':'anger','Disgust':'disgust',
       'Surprise':'surprise','Surprised':'surprise','Fear':'fear','Scary (1)':'fear','Scary (2)':'fear'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def dataset_info(dataset):
    name='SASE-FE Dataset' if dataset=='SASE-FE' else 'FRE Dataset'
    folder=HOME/name
    return dict(dataset=dataset,folder=folder,output=folder/'Statistics'/TAG,
        extract=folder/'Toolkit Extractions',emotions=EMOTIONS+(['contempt'] if dataset=='SASE-FE' else ['fear']))


def sequences(dataset):
    if dataset=='SASE-FE':
        d=pd.read_csv(ROOT/'au_sequence_manifest.csv',dtype={'subject':str}).rename(columns={'subject':'participant','source_directory':'relative_folder','frame_count':'n_frames'})
        cohort=pd.read_csv(BASE/'AU_Emotion_Correlations'/'Participant_Cohort.csv',dtype={'subject':str})
        people=cohort.loc[cohort.in_balanced_cohort,'subject'].tolist()
    else:
        d=pd.read_csv(Path(r'C:\Users\nadai\Desktop\Four toolkits - FRE')/'sequence_manifest.csv',dtype={'participant':str})
        d['emotion']=d.emotion.map(ALIAS)
        cohort=pd.read_csv(BASE/'FRE_Replication'/'FRE_Participant_Cohort.csv',dtype={'participant':str})
        people=cohort.loc[cohort.included,'participant'].tolist()
    d=d[d.participant.isin(people)].copy()
    d['condition']=d.condition.map({'real':'genuine','fake':'posed'})
    assert d.condition.notna().all() and d.emotion.notna().all()
    assert not d.duplicated(['participant','emotion','condition']).any()
    assert len(d)==len(people)*12
    return d,sorted(people)


def columns_for(measure,aus):
    records=[]
    for a,b in combinations(range(len(aus)),2):
        metrics=[('cooccurrence','cooccurrence'),('conditional_B_given_A','conditional_occurrence'),
            ('conditional_A_given_B','conditional_occurrence'),('jaccard','jaccard'),
            ('first_observed_B_minus_A','activation_order')] if measure=='occurrence' else [
            ('intensity_pearson','intensity_pearson'),('intensity_spearman','intensity_spearman')]
        for metric,family in metrics:
            records.append(dict(AU_A=aus[a],AU_B=aus[b],metric=metric,family=family,index_a=a,index_b=b))
    return records


def pearson(x):
    if len(x)<2:return np.full((x.shape[1],x.shape[1]),np.nan)
    centered=x-x.mean(axis=0);norm=np.sqrt((centered**2).sum(axis=0))
    variable=np.ptp(x,axis=0)>0
    denom=norm[:,None]*norm[None,:]
    result=np.divide(centered.T@centered,denom,out=np.full_like(denom,np.nan),where=(denom>0)&variable[:,None]&variable[None,:])
    return np.clip(result,-1,1)


def sync_values(values,base_valid,measure,meta):
    """No invalid frame is collapsed out of the activation-order position axis."""
    n=len(values);m=len(meta)
    output=np.full(m,np.nan);valid_counts=np.zeros(m,int);eligible=np.zeros(m,bool)
    common=base_valid&np.isfinite(values).all(axis=1)
    fast=not np.any(base_valid&~np.isfinite(values).all(axis=1))
    if measure=='intensity' and fast:
        x=values[common];cor=pearson(x);spearman=pearson(rankdata(x,axis=0)) if len(x) else cor
    else:cor=spearman=None
    cache={}
    for j,c in enumerate(meta):
        a,b=c['index_a'],c['index_b'];pair=(a,b)
        if pair not in cache:
            valid=base_valid&np.isfinite(values[:,a])&np.isfinite(values[:,b]);count=int(valid.sum())
            results={}
            if count and count/n>=.8:
                x=values[valid][:,[a,b]]
                if measure=='occurrence':
                    aa=x[:,0]>0;bb=x[:,1]>0
                    joint=int((aa&bb).sum());na=int(aa.sum());nb=int(bb.sum());union=int((aa|bb).sum())
                    results=dict(cooccurrence=joint/count,conditional_B_given_A=joint/na if na else np.nan,
                        conditional_A_given_B=joint/nb if nb else np.nan,jaccard=joint/union if union else np.nan,
                        first_observed_B_minus_A=np.nan)
                    if na and nb:
                        positions=np.flatnonzero(valid)
                        results['first_observed_B_minus_A']=float((positions[np.flatnonzero(bb)[0]]-positions[np.flatnonzero(aa)[0]])/(n-1)) if n>1 else np.nan
                else:
                    if cor is not None:
                        results=dict(intensity_pearson=cor[a,b],intensity_spearman=spearman[a,b])
                    else:
                        results=dict(intensity_pearson=pearson(x)[0,1],intensity_spearman=pearson(rankdata(x,axis=0))[0,1])
            cache[pair]=(results,count,count>0 and count/n>=.8)
        results,count,ok=cache[pair]
        output[j]=results.get(c['metric'],np.nan);valid_counts[j]=count;eligible[j]=ok
    return output,valid_counts,eligible


def load_group(info,tool,emotion,manifest,people,mapping):
    maps=mapping[mapping.toolkit.eq(tool)]
    modes=maps.modality.unique().tolist()
    spec={}
    for mode in modes:
        mm=maps[maps.modality.eq(mode)].sort_values('au')
        aus=mm.au.tolist();meta=columns_for(mode,aus)
        for window in ['whole','final_half']:
            spec[(window,mode)]=dict(aus=aus,raw_columns=mm.raw_column.tolist(),meta=meta,
                profiles=np.full((len(people),2,10,len(aus)),np.nan),segment_counts=np.zeros((len(people),2,10,len(aus)),int),
                eligible=np.zeros((len(people),2,len(aus)),bool),sync=np.full((len(people),2,len(meta)),np.nan),
                sync_counts=np.zeros((len(people),2,len(meta)),int),sync_eligible=np.zeros((len(people),2,len(meta)),bool),
                nframes=np.zeros((len(people),2),int))
    quality=[];provenance=[];segments=[]
    shared={'occurrence':['AU01','AU02','AU04','AU06','AU12'],
        'intensity':['AU01','AU02','AU04','AU05','AU06','AU09','AU12','AU15','AU17','AU20','AU25','AU26']}
    index={(r.participant,r.condition):r for r in manifest[manifest.emotion.eq(emotion)].itertuples()}
    for pi,person in enumerate(people):
        for ci,condition in enumerate(['genuine','posed']):
            seq=index[(person,condition)]
            path=info['extract']/tool/seq.relative_folder/'aus.csv'
            cols=['success','frame_index','image_filename','source_relative_path']+maps.raw_column.tolist()
            d=pd.read_csv(path,usecols=cols,dtype={'image_filename':str})
            if len(d)!=seq.n_frames or d.frame_index.tolist()!=list(range(1,len(d)+1)):
                raise ValueError('Frame counts/order mismatch: '+str(path))
            names=d.image_filename.tolist()
            if len(set(names))!=len(names) or names!=sorted(names,key=natural):raise ValueError('Invalid frame keys: '+str(path))
            if d.source_relative_path.tolist()!=[seq.relative_folder+'/'+name for name in names]:raise ValueError('Source-key mismatch')
            provenance.append(dict(dataset=info['dataset'],toolkit=tool,participant=person,emotion=emotion,condition=condition,path=str(path),sha256=sha(path),frames=len(d)))
            for mode in modes:
                mm=maps[maps.modality.eq(mode)].sort_values('au');aus=mm.au.tolist()
                required=mm[mm.au.isin(shared[mode])].raw_column.tolist()
                base_valid=valid_mask(d,required)
                values=d[mm.raw_column].to_numpy(float)
                if mode=='occurrence' and tool in ['openface_3.0','py-feat']:
                    values=np.where(np.isfinite(values),(values>=.5).astype(float),np.nan)
                for window,start in [('whole',0),('final_half',len(d)//2)]:
                    block=spec[(window,mode)];x=values[start:];mask=base_valid[start:]
                    finite=mask[:,None]&np.isfinite(x);coverage=finite.mean(axis=0)
                    eligible=coverage>=.8
                    block['nframes'][pi,ci]=len(x);block['eligible'][pi,ci]=eligible
                    bins=np.array_split(np.arange(len(x)),10)
                    if not np.array_equal(np.concatenate(bins),np.arange(len(x))):raise ValueError('Bin positions not exhaustive')
                    for b,positions in enumerate(bins):
                        counts=finite[positions].sum(axis=0)
                        means=np.divide(np.where(finite[positions],x[positions],0.).sum(axis=0),counts,
                            out=np.full(len(aus),np.nan),where=counts>0)
                        block['profiles'][pi,ci,b]=means;block['segment_counts'][pi,ci,b]=counts
                        for j,au in enumerate(aus):
                            segments.append(dict(dataset=info['dataset'],toolkit=tool,emotion=emotion,participant=person,condition=condition,
                                measure=mode,window=window,AU=au,segment=b+1,relative_center_percent=5+10*b,
                                original_start_position=start+int(positions[0]) if len(positions) else np.nan,
                                original_end_position=start+int(positions[-1]) if len(positions) else np.nan,
                                total_frames=len(positions),valid_frames=int(counts[j]),value=means[j],window_eligible=bool(eligible[j])))
                    outputs,counts,ok=sync_values(x,mask,mode,block['meta'])
                    block['sync'][pi,ci]=outputs;block['sync_counts'][pi,ci]=counts;block['sync_eligible'][pi,ci]=ok
                    quality.append(dict(dataset=info['dataset'],toolkit=tool,participant=person,emotion=emotion,condition=condition,
                        measure=mode,window=window,source_frames=len(d),window_start_position=start,window_frames=len(x),
                        modality_valid_frames=int(mask.sum()),window_modality_coverage=float(mask.mean()),eligible_modality=bool(mask.mean()>=.8)))
    return spec,pd.DataFrame(segments),pd.DataFrame(quality),pd.DataFrame(provenance)
