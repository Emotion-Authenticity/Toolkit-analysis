"""Participant-level trajectory/synchronization inference from saved AU outputs.

No examples or synthetic observations. New global test complements the existing
signed-rank procedure. Whole difference profiles receive one sign per person.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'2')
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from au_statistics import rng_for
from genuine_vs_posed import rbc,bh_fixed

SEED=20261116
B=2000
P=10000


def trajectory(g,p,*key):
    """g,p: participants by ten bins, already paired complete profiles."""
    n=len(g);delta=g-p
    base=dict(n_pairs=n,profile_statistic='mean_squared_mean_difference_across_10_segments')
    if not n:
        return dict(base,global_p=np.nan,rms_difference=np.nan,signed_mean_difference=np.nan,
            max_absolute_segment_difference=np.nan,mean_profile_dz=np.nan,rms_segment_dz=np.nan,
            rms_ci_low=np.nan,rms_ci_high=np.nan,status='no_complete_paired_profiles'),None
    mean=delta.mean(axis=0)
    sd=delta.std(axis=0,ddof=1) if n>1 else np.full(10,np.nan)
    dz=np.divide(mean,sd,out=np.full(10,np.nan),where=sd>0)
    average=delta.mean(axis=1);av_sd=average.std(ddof=1) if n>1 else np.nan
    base.update(rms_difference=float(np.sqrt(np.mean(mean**2))),
        signed_mean_difference=float(mean.mean()),max_absolute_segment_difference=float(abs(mean).max()),
        mean_profile_dz=float(average.mean()/av_sd) if av_sd>0 else np.nan,
        rms_segment_dz=float(np.sqrt(np.mean(dz**2))) if np.isfinite(dz).all() else np.nan)
    gm,pm=g.mean(axis=0),p.mean(axis=0)
    if n<2:
        arrays=dict(genuine_mean=gm,posed_mean=pm,difference=mean,
            **{k:np.full(10,np.nan) for k in ['genuine_low','genuine_high','posed_low','posed_high','difference_low','difference_high']})
        return dict(base,global_p=np.nan,rms_ci_low=np.nan,rms_ci_high=np.nan,status='fewer_than_two_complete_pairs'),arrays
    rng=rng_for(SEED,'ten_segment_profile_permutation',*key);exceed=0
    observed=float(np.mean(mean**2))
    for start in range(0,P,1000):
        signs=rng.choice([-1.,1.],size=(min(1000,P-start),n))
        null=signs@delta/n
        exceed+=int((np.mean(null**2,axis=1)>=observed-1e-14).sum())
    rng=rng_for(SEED,'ten_segment_cluster_bootstrap',*key)
    index=rng.integers(0,n,size=(B,n))
    gb=g[index].mean(axis=1);pb=p[index].mean(axis=1);db=gb-pb
    gl,gh=np.quantile(gb,[.025,.975],axis=0)
    pl,ph=np.quantile(pb,[.025,.975],axis=0)
    dl,dh=np.quantile(db,[.025,.975],axis=0)
    rl,rh=np.quantile(np.sqrt(np.mean(db**2,axis=1)),[.025,.975])
    arrays=dict(genuine_mean=gm,posed_mean=pm,difference=mean,genuine_low=gl,genuine_high=gh,
        posed_low=pl,posed_high=ph,difference_low=dl,difference_high=dh)
    return dict(base,global_p=(exceed+1)/(P+1),rms_ci_low=rl,rms_ci_high=rh,
        status='all_zero_paired_profiles' if not np.any(delta) else 'ok'),arrays


def signed_rank_batch(g,p,columns,*key):
    """Original signed-rank statistic, batched over AU pairs/metrics.

    One sign per participant per draw; missing/zero differences have zero rank
    contribution. Shared draws across hypotheses do not change marginal tests.
    Bootstrap CIs use each hypothesis's paired complete participants.
    """
    finite=np.isfinite(g)&np.isfinite(p)
    difference=np.where(finite,g-p,0.)
    n=finite.sum(axis=0);nonzero=(difference!=0).sum(axis=0)
    ranks=rankdata(abs(difference),axis=0,method='average')-(difference==0).sum(axis=0)[None,:]
    ranks=np.where(difference==0,0,ranks)
    signed=ranks*np.sign(difference);denom=ranks.sum(axis=0);observed=signed.sum(axis=0)
    effects=np.divide(observed,denom,out=np.full(len(columns),np.nan),where=denom>0)
    w=(denom-abs(observed))/2
    rng=rng_for(SEED,'synchronization_rank_sign_flips',*key);exceed=np.zeros(len(columns),int)
    for start in range(0,P,500):
        signs=rng.choice([-1.,1.],size=(min(500,P-start),len(g)))
        null=signs@signed
        exceed+=(abs(null)>=abs(observed)[None,:]-1e-14).sum(axis=0)
    prob=(exceed+1)/(P+1)
    rows=[]
    for j,meta in enumerate(columns):
        valid=finite[:,j];d=difference[valid,j];nn=len(d)
        row=dict(**meta,n_pairs=nn,n_nonzero_pairs=int(nonzero[j]),
            genuine_mean=float(g[valid,j].mean()) if nn else np.nan,
            posed_mean=float(p[valid,j].mean()) if nn else np.nan,
            mean_difference=float(d.mean()) if nn else np.nan,
            median_difference=float(np.median(d)) if nn else np.nan,
            rank_biserial_r=float(effects[j]),W=float(w[j]) if nonzero[j] else np.nan,
            p_value=float(prob[j]) if nn>=2 and nonzero[j] else np.nan)
        if nn<2:
            row.update(status='fewer_than_two_defined_pairs',mean_ci_low=np.nan,mean_ci_high=np.nan,
                r_ci_low=np.nan,r_ci_high=np.nan,defined_rank_bootstrap_resamples=0)
        elif not nonzero[j]:
            row.update(status='untestable_all_zero_differences',mean_ci_low=0.,mean_ci_high=0.,
                r_ci_low=np.nan,r_ci_high=np.nan,defined_rank_bootstrap_resamples=0)
        else:
            rng=rng_for(SEED,'synchronization_paired_cluster_bootstrap',*key,meta['AU_A'],meta['AU_B'],meta['metric'])
            bootstrap=d[rng.integers(0,nn,size=(B,nn))]
            ml,mh=np.quantile(bootstrap.mean(axis=1),[.025,.975])
            rb=rbc(bootstrap);good=np.isfinite(rb)
            rl,rh=np.quantile(rb,[.025,.975]) if good.all() else [np.nan,np.nan]
            row.update(mean_ci_low=ml,mean_ci_high=mh,r_ci_low=rl,r_ci_high=rh,
                defined_rank_bootstrap_resamples=int(good.sum()),
                status='ok' if good.all() else 'rank_CI_unavailable_due_to_undefined_bootstrap_draw')
            # Real-data verification against the inherited rbc implementation.
            if not np.isclose(rbc(d),effects[j],rtol=1e-12,atol=1e-12):
                raise ValueError('Batch rank-biserial effect differs from original function')
        rows.append(row)
    return pd.DataFrame(rows)


def correct_families(trajectories,sync):
    trajectories=trajectories.copy();sync=sync.copy();families=[]
    for (window,measure),idx in trajectories.groupby(['window','measure']).groups.items():
        trajectories.loc[idx,'q_value']=bh_fixed(trajectories.loc[idx,'global_p'])
        families.append(dict(analysis='global_trajectory',window=window,measure=measure,family=measure,
            planned=len(idx),testable=int(trajectories.loc[idx,'global_p'].notna().sum()),
            significant=int(trajectories.loc[idx,'q_value'].lt(.05).sum())))
    for (window,measure,family),idx in sync.groupby(['window','measure','family']).groups.items():
        sync.loc[idx,'q_value']=bh_fixed(sync.loc[idx,'p_value'])
        families.append(dict(analysis='synchronization',window=window,measure=measure,family=family,
            planned=len(idx),testable=int(sync.loc[idx,'p_value'].notna().sum()),
            significant=int(sync.loc[idx,'q_value'].lt(.05).sum())))
    trajectories['significant_FDR']=trajectories.q_value.lt(.05)
    sync['significant_FDR']=sync.q_value.lt(.05)
    sync['direction']=np.where(sync.rank_biserial_r.isna(),'Untestable',np.where(sync.rank_biserial_r>0,'Genuine > posed',np.where(sync.rank_biserial_r<0,'Posed > genuine','Zero signed-rank effect')))
    for d,p in [(trajectories,'global_p'),(sync,'p_value')]:
        d['exploratory_unadjusted_only']=d[p].lt(.05)&~d.significant_FDR
    return trajectories,sync,pd.DataFrame(families)
