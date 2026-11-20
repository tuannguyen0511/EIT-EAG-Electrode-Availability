#!/usr/bin/env python3
"""REV1-A E1/M4/M6. Post hoc frozen-table analysis; no sealed raw access."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import mixedlm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '04_runs/EAG_REV_A_stats'
SCRIPT = '03_scripts/26_rev_stats.py'
SEEDS = (42, 43, 44)
FAMILIES = ('C', 'R', 'D', 'P')
N_PERM = 10000
N_BOOT = 2000
N_HBOOT = 10000
F5 = '07_paper/W0b/F5_sim_vs_real_mask_KTC_plot_data.csv'
MASKS = '04_runs/EAG_G4P/masks_per_seed_scores.csv'
LEVELS = '04_runs/EAG_G4P/levels_per_seed_scores.csv'
PAIRS = '04_runs/EAG_G4P/paired_differences.csv'
OED = '04_runs/EAG_S04_oed/oed_battery_v1.parquet'
H2 = '04_runs/EAG_S_eval/h2_mask_level.csv'
SIM = [f'04_runs/EAG_S_eval/sim_scores_S-CA_s{s}.parquet' for s in SEEDS]
INPUTS = [F5, MASKS, LEVELS, PAIRS, OED, H2, *SIM]
ANALYSIS = 'post hoc (REV1), no model selection on sealed data'
INPUT_HASHES = {}


def hard(condition, detail):
    if not bool(condition):
        raise RuntimeError('REV1_HARD_STOP ' + str(detail))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def source(rel):
    hard('evaluationdata' not in rel.lower(), 'Sealed raw path prohibited: ' + rel)
    p = (ROOT / rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()) and p.is_file(), 'Missing/unsafe input: ' + rel)
    d = sha(p)
    hard(rel not in INPUT_HASHES or INPUT_HASHES[rel] == d, 'Input modified: ' + rel)
    INPUT_HASHES[rel] = d
    return p


def columns(d, required, name):
    missing = set(required)-set(d.columns)
    hard(not missing, f'{name} missing {sorted(missing)}; actual={list(d.columns)}')
    return d


def csv(rel, required):
    return columns(pd.read_csv(source(rel), low_memory=False), required, rel)


def parquet(rel, required):
    return columns(pd.read_parquet(source(rel)), required, rel)


def write(name, obj):
    p = OUT / name
    hard(not p.exists(), 'Output already exists: ' + name)
    tmp = p.with_name(p.name+'.pending')
    hard(not tmp.exists(), 'Pending output exists: ' + name)
    body = (obj.to_csv(index=False, float_format='%.16g') if isinstance(obj, pd.DataFrame)
            else json.dumps(obj, indent=2, allow_nan=False, sort_keys=True)+'\n')
    tmp.write_text(body, encoding='utf-8', newline='\n')
    os.replace(tmp, p)


def registry():
    path = ROOT / 'RUN_REGISTRY.md'
    hard(path.is_file(), 'RUN_REGISTRY.md missing')
    text = path.read_text('utf-8')
    lines = text.splitlines()
    found = [(i, [v.strip() for v in line.strip().strip('|').split('|')])
             for i, line in enumerate(lines) if line.lstrip().startswith('|')]
    header = next(((i, cells) for i, cells in found if any('RUN_NAME' in x.upper() for x in cells)), None)
    hard(header is not None, 'RUN_REGISTRY must contain RUN_NAME table header')
    i, heads = header
    hard(not any('EAG_REV_A_stats' in x for x in lines), 'Registry row already exists')
    parts = []
    for h in heads:
        key = h.lower().replace(' ', '_')
        val = ('EAG_REV_A_stats' if 'run_name' in key or key in ('run','name') else
               'REV1-A E1/M4/M6' if 'chỉ_thị' in key or 'task' in key or 'prompt' in key else
               sha(ROOT / SCRIPT)[:8] if 'sha' in key else
               'CPU; seed 42' if 'config' in key else
               '04_runs/EAG_REV_A_stats' if 'folder' in key or 'thư_mục' in key or 'output' in key or 'path' in key else
               datetime.now(timezone.utc).strftime('%Y-%m-%d') if 'ngày' in key or 'date' in key else
               'post hoc; frozen tables; no sealed raw access')
        parts.append(val)
    row = '| ' + ' | '.join(parts) + ' |'
    # Add after the last consecutive row belonging to this table.
    j = i+2
    while j < len(lines) and lines[j].lstrip().startswith('|'):
        j += 1
    lines.insert(j, row)
    tmp = path.with_name(path.name+'.rev1.pending')
    hard(not tmp.exists(), 'Registry update temp exists')
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    os.replace(tmp, path)
    print('REV1_REGISTRY_PASS EAG_REV_A_stats', flush=True)


def score_key(frame, name, need_seed=True):
    columns(frame, ['arm','level','phantom','official_ktc_score'], name)
    t = frame.copy()
    t['arm'] = t.arm.astype(str).str.strip()
    t['level'] = pd.to_numeric(t.level.astype(str).str.replace(r'^[Ll]', '', regex=True), errors='coerce')
    t['phantom'] = t.phantom.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    t['case'] = 'L'+t.level.astype('Int64').astype(str)+'_P'+t.phantom
    t['score'] = pd.to_numeric(t.official_ktc_score, errors='coerce')
    hard(t.level.isin(range(1,8)).all() and np.isfinite(t.score).all(), name+' invalid level or score')
    if 'key' in t.columns:
        hard(t.key.astype(str).eq(t.case).all(), name+' key mismatches (level,phantom)')
    if need_seed:
        columns(t, ['seed'], name)
        t['seed'] = pd.to_numeric(t.seed, errors='coerce')
        active = t.arm.isin(['S-CA','S-B','S-T'])
        hard(t.loc[active, 'seed'].isin(SEEDS).all(), name+' invalid S-arm seed')
    return t


def case_grid(t, labels, group_key, name):
    subset = t[t.arm.isin(labels)]
    hard(subset.case.nunique()==21, name+' must have 21 distinct sealed cases')
    hard(subset[['level','phantom']].drop_duplicates().groupby('level').size().eq(3).all(),
         name+' must have 3 phantoms per level')
    hard(not subset.duplicated(group_key).any(), name+' duplicate case/mask/seed')
    return subset


def align_masks(f, masks, oed):
    columns(f, ['mask_id','mean_sim_KTC','mean_real_KTC','family','k'], F5)
    x = f.copy()
    x.mask_id = x.mask_id.astype(str)
    hard(len(x)==167 and x.mask_id.is_unique and 'M121' not in set(x.mask_id), 'F5 must contain 167 masks without M121')
    columns(oed, ['id','family','k','N_valid','OED_A','OED_D'], OED)
    o = oed.set_index('id')
    hard(o.index.is_unique and len(o)==196 and x.mask_id.isin(o.index).all(), 'OED canonical IDs unavailable')
    for key in ('k','family'):
        hard(np.array_equal(x[key].astype(str).to_numpy(),x.mask_id.map(o[key]).astype(str).to_numpy()),
             'F5/OED '+key+' mismatch')
    for key in ('N_valid','OED_A','OED_D'):
        x[key] = x.mask_id.map(o[key]).astype(float)
    hard(np.isfinite(x[['mean_sim_KTC','mean_real_KTC','OED_A','OED_D']].to_numpy(float)).all()
         and (x.N_valid>0).all(), 'Nonfinite F5/OED data')
    x = x.sort_values('mask_id').reset_index(drop=True)
    sample = masks[masks.arm.eq('S-CA') & masks.mask_id.isin(x.mask_id)].copy()
    hard(len(sample)==167*21*3 and set(sample.seed.astype(int))==set(SEEDS),
         'S-CA sealed mask coverage must be 167*21*3')
    hard(not sample.duplicated(['case','seed','mask_id']).any(), 'Duplicate sealed mask observations')
    hard(sample.groupby(['case','mask_id']).size().eq(3).all(), 'Missing per-case seed')
    t = sample.groupby(['case','mask_id']).score.mean().unstack('case').reindex(index=x.mask_id)
    hard(t.shape==(167,21) and np.isfinite(t.to_numpy(float)).all(), '167x21 real-case grid invalid')
    # The frozen F5 score must match the mean over cases and seeds.
    drift = float(np.max(np.abs(t.mean(axis=1).to_numpy(float)-x.mean_real_KTC.to_numpy(float))))
    hard(drift<1e-8, f'F5/real per-case score mismatch {drift:.12g}')
    print('REV1_E1_GRID_PASS masks=167 cases=21 seeds=3', flush=True)
    return x, t


def grouped_center(a, k):
    a=np.asarray(a,float)
    s=pd.Series(a)
    centered = a-s.groupby(np.asarray(k)).transform('mean').to_numpy(float)
    assert np.allclose(pd.DataFrame({'k':k,'v':centered}).groupby('k').v.mean(),0,atol=1e-12)
    return centered


def corr(x,y):
    r=float(stats.spearmanr(x,y).statistic)
    hard(np.isfinite(r),'Undefined Spearman coefficient')
    return r


def partial_spearman(x,y,k,nvalid):
    # Rank-residualization (partial Spearman), not residual Spearman.
    rank=lambda a:stats.rankdata(np.asarray(a,float),method='average')
    z=np.column_stack([np.ones(len(x)),rank(k),rank(nvalid)])
    rx=rank(x)-z@np.linalg.lstsq(z,rank(x),rcond=None)[0]
    ry=rank(y)-z@np.linalg.lstsq(z,rank(y),rcond=None)[0]
    out=float(stats.pearsonr(rx,ry).statistic)
    hard(np.isfinite(out),'Partial Spearman undefined')
    assert abs(out-np.corrcoef(rx,ry)[0,1])<1e-12
    return out


def base_design(frame):
    # Exact Phase S H2 baseline: C(k), not a linear k slope.
    k=frame.k.to_numpy(int)
    X=np.column_stack([np.ones(len(k)),*[(k==j).astype(float) for j in (2,4,6,8,10,12)],
                       frame.N_valid.to_numpy(float)])
    hard(np.linalg.matrix_rank(X)==8,'H2 baseline C(k)+N_valid is rank-deficient')
    return X


def r2(y,pred):
    sst=float(np.sum((y-y.mean())**2))
    hard(sst>1e-18,'Zero-variance regression score')
    return float(1-np.sum((y-pred)**2)/sst)


def lofo(X,y,frame):
    fam=frame.family.to_numpy(str)
    pred=np.empty(len(y),float)
    for g in FAMILIES:
        tr=fam!=g;te=fam==g
        hard(tr.any() and te.any(), 'LOFO missing family '+g)
        pred[te]=X[te]@np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
    return r2(y,pred)


def perm_delta(X,y,d,k,nperm=N_PERM):
    # Phase S FWL ΔR², descriptor shuffled within each k stratum.
    pinv=np.linalg.pinv(X)
    ry=y-X@(pinv@y)
    sst=float(np.sum((y-y.mean())**2))
    obs=d-X@(pinv@d)
    den=float(obs@obs)
    hard(den>1e-24 and sst>1e-18,'Unidentifiable descriptor/score')
    observed=float((ry@obs)**2/den/sst)
    strata=[np.flatnonzero(k==j) for j in sorted(np.unique(k))]
    rng=np.random.default_rng(42)
    count=0
    for first in range(0,nperm,128):
        size=min(128,nperm-first)
        batch=np.broadcast_to(d,(size,len(d))).copy()
        for row in batch:
            for ids in strata:
                row[ids]=d[rng.permutation(ids)]
        residual=batch-(batch@pinv.T)@X.T
        norms=np.einsum('ij,ij->i',residual,residual)
        vals=np.divide((residual@ry)**2,norms*sst,out=np.zeros(size),where=norms>1e-24)
        count+=int(np.count_nonzero(vals>=observed-1e-14))
    return observed,float((count+1)/(nperm+1))


def h2_fit(frame, y, names, nperm=N_PERM):
    X=base_design(frame)
    base=r2(y,X@np.linalg.lstsq(X,y,rcond=None)[0]);base_cv=lofo(X,y,frame)
    rows=[]
    for feature in names:
        d=frame[feature].to_numpy(float)
        XX=np.column_stack([X,d]);pred=XX@np.linalg.lstsq(XX,y,rcond=None)[0]
        delta=r2(y,pred)-base
        fwl,p=perm_delta(X,y,d,frame.k.to_numpy(int),nperm)
        assert abs(delta-fwl)<1e-7, 'FWL/OLS mismatch: '+feature
        rows.append(dict(descriptor=feature,n_masks=len(frame),base_R2=base,delta_R2=delta,
                         permutation_p=p,LOFO_R2_base=base_cv,
                         LOFO_R2_extended=lofo(XX,y,frame),
                         LOFO_R2_gain=lofo(XX,y,frame)-base_cv))
    return rows


def holm(ps):
    values=np.asarray(ps,float);order=np.argsort(values,kind='stable');res=np.empty(len(values),float)
    previous=0.0
    for rank,i in enumerate(order):
        previous=max(previous,min(1.0,(len(values)-rank)*values[i]))
        res[i]=previous
    return res


def bootstrap_agreement(x, case_scores):
    k=x.k.to_numpy(int);n=x.N_valid.to_numpy(float)
    sim=x.mean_sim_KTC.to_numpy(float);real=x.mean_real_KTC.to_numpy(float)
    rng=np.random.default_rng(42)
    array=case_scores.to_numpy(float) # 167 masks x 21 composite cases
    picks=rng.integers(0,array.shape[1],(N_BOOT,array.shape[1]))
    within=np.empty(N_BOOT);partial=np.empty(N_BOOT)
    csim=grouped_center(sim,k)
    for i,case_ix in enumerate(picks):
        yy=array[:,case_ix].mean(axis=1)
        within[i]=corr(csim,grouped_center(yy,k))
        partial[i]=partial_spearman(sim,yy,k,n)
    point_within=corr(csim,grouped_center(real,k))
    point_partial=partial_spearman(sim,real,k,n)
    assert abs(array.mean(axis=1).mean()-real.mean())<1e-8
    lo,hi=np.percentile(within,[2.5,97.5])
    plo,phi=np.percentile(partial,[2.5,97.5])
    summary={'within_k_rho':point_within,'within_k_ci_low':float(lo),'within_k_ci_high':float(hi),
             'partial_rho':point_partial,'partial_ci_low':float(plo),'partial_ci_high':float(phi),
             'rho_negative_k_real':corr(-k,real),'rho_negative_k_sim':corr(-k,sim),
             'resamples':N_BOOT,'bootstrap_seed':42,'cluster_unit':'sealed (level,phantom)'}
    table=pd.DataFrame([summary])
    per=[]
    for value in (2,4,6,8,10,12):
        sub=x[x.k.eq(value)]
        hard(len(sub)>=3,'Within-k Spearman needs >=3 masks for k='+str(value))
        per.append(dict(k=value,n_masks=len(sub),spearman_rho=corr(sub.mean_sim_KTC,sub.mean_real_KTC)))
    plot=x[['mask_id','k','family']].copy()
    plot['sim_centred']=csim;plot['real_centred']=grouped_center(real,k)
    return table,pd.DataFrame(per),plot,summary


def mixed_model(frame, cases):
    long=cases.stack(future_stack=True).rename('score').reset_index().rename(columns={'level_1':'case'})
    long=long.merge(frame[['mask_id','k','N_valid','OED_D']],on='mask_id',validate='many_to_one')
    hard(len(long)==167*21 and long.case.nunique()==21,'MixedLM crossed grid invalid')
    # Crossed random intercepts: 21 composite sealed cases and 167 physical masks.
    # Constant grouping makes vc_formula factors global rather than nested.
    long['crossed_group']=1
    for name in ('N_valid','OED_D'):
        s=float(long[name].std(ddof=0));hard(s>0,'MixedLM zero SD '+name)
        long[name+'_z']=(long[name]-long[name].mean())/s
    # Use_sparse limits the 3507 x 188 random-effect design memory.
    model=mixedlm('score ~ C(k) + N_valid_z + OED_D_z',data=long,
                  groups='crossed_group', re_formula='0',
                  vc_formula={'phantom':'0+C(case)','mask_id':'0+C(mask_id)'},
                  use_sparse=True)
    result=model.fit(reml=False,method='lbfgs',maxiter=250,disp=False)
    hard(result.converged,'MixedLM did not converge; no unsupported p value reported')
    beta=float(result.fe_params['OED_D_z']);ci=result.conf_int().loc['OED_D_z'];p=float(result.pvalues['OED_D_z'])
    hard(np.isfinite([beta,ci.iloc[0],ci.iloc[1],p]).all(),'MixedLM invalid CI/p')
    return pd.DataFrame([dict(effect='OED_D_z',coefficient=beta,CI95_low=float(ci.iloc[0]),
                              CI95_high=float(ci.iloc[1]),p_value=p,
                              converged=True,n_obs=len(long),n_phantoms=21,n_masks=167,
                              random_effects='crossed case and mask_id')])


def load_sim(o, nperm=N_PERM):
    rows=[]
    for seed,rel in zip(SEEDS,SIM):
        d=parquet(rel,['seed','sample_id','canonical_mask_id','score_ktc'])
        sub=d[d.canonical_mask_id.astype(str).isin(o.mask_id)].copy()
        hard(len(sub)==600*167 and sub.sample_id.nunique()==600 and
             sub.canonical_mask_id.nunique()==167 and sub.seed.eq(seed).all(),
             'M4 sim seed coverage invalid '+str(seed))
        hard(not sub.duplicated(['sample_id','canonical_mask_id']).any(), 'M4 duplicate sim sample/mask')
        t=sub.groupby('canonical_mask_id').score_ktc.mean().reindex(o.mask_id)
        hard(np.isfinite(t).all(),'M4 nonfinite sim means')
        rows.append((seed,t.to_numpy(float)))
    all_scores=np.mean([arr for _,arr in rows],axis=0)
    output=[]
    for seed,values in [*rows,('seed_mean',all_scores)]:
        h=h2_fit(o,values,['OED_D'],nperm)[0]
        output.append({'seed':seed,**h})
    published=csv(H2,['target','scenario','descriptor','delta_R2'])
    query=published[(published.target=='S-CA') & (published.scenario=='without_M121') &
                    (published.descriptor=='OED_D')]
    hard(len(query)==1,'Cannot identify preregistered S-CA H2')
    target=float(query.delta_R2.iloc[0])
    delta=float(output[-1]['delta_R2']);err=abs(delta-target)
    if err>0.002:print(f'WARNING M4_SIM_H2_DELTA_R2 published={target:.6f} obtained={delta:.6f}',flush=True)
    return pd.DataFrame(output),dict(reference=target,obtained=delta,difference=err)


def hierarchical(levels):
    t=case_grid(levels,['S-CA','S-B','S-T','classical'],['arm','case','seed'],'M6 levels')
    rows=[];arr={}
    ordered=sorted(t.case.unique())
    hard(len(ordered)==21,'M6 expected 21 cases')
    for arm in ('S-CA','S-B','S-T'):
        m=t[t.arm.eq(arm)].pivot(index='case',columns='seed',values='score').reindex(index=ordered,columns=SEEDS)
        hard(m.shape==(21,3) and m.notna().all().all(),'M6 missing arm seed/case '+arm)
        a=m.to_numpy(float);arr[arm]=a
        seed_means=a.mean(axis=0)
        for seed,mean in zip(SEEDS,seed_means):
            rows.append(dict(arm=arm,seed=seed,mean_ktc=mean,arm_seed_mean=float(seed_means.mean()),
                             sd_across_seeds=float(seed_means.std(ddof=1))))
    c=t[t.arm.eq('classical')]
    hard(len(c)==21 and not c.duplicated(['case']).any(),'M6 classical must be one row per case')
    classical=c.set_index('case').reindex(ordered).score.to_numpy(float)
    hard(np.isfinite(classical).all(),'M6 classical score invalid')
    rows.append(dict(arm='classical',seed='NA',mean_ktc=float(classical.mean()),
                     arm_seed_mean=float(classical.mean()),sd_across_seeds=np.nan))
    rg=np.random.default_rng(42)
    boot_cases=rg.integers(0,21,size=(N_HBOOT,21))
    boot_seeds=rg.integers(0,3,size=(N_HBOOT,3))
    results={}
    for key,b in [('S-CA_minus_classical',None),('S-CA_minus_S-B','S-B')]:
        d=(arr['S-CA']-arr[b] if b else arr['S-CA']-classical[:,None])
        observed=float(d.mean())
        vals=np.empty(N_HBOOT,float)
        for j in range(N_HBOOT):
            vals[j]=float(d[np.ix_(boot_cases[j],boot_seeds[j])].mean())
        low,high=np.percentile(vals,[2.5,97.5]);assert low<=high
        results[key]=dict(mean_difference=observed,ci95_low=float(low),ci95_high=float(high),
                          noninferior_lower_gt_minus_0p05=bool(low>-.05),resamples=N_HBOOT,
                          seed=42,unit='21 sealed (level,phantom) cases x 3 shared seeds')
    return pd.DataFrame(rows),results


def prepare():
    for name in INPUTS:source(name)
    f=csv(F5,['mask_id','mean_sim_KTC','mean_real_KTC','family','k'])
    masks=score_key(csv(MASKS,['arm','level','phantom','mask_id','seed','N_valid','official_ktc_score']),MASKS)
    masks['mask_id']=masks.mask_id.astype(str)
    levels=score_key(csv(LEVELS,['arm','level','phantom','seed','official_ktc_score']),LEVELS)
    pairs=csv(PAIRS,['contrast','mean_difference','bootstrap_CI95_low','bootstrap_CI95_high'])
    hard(len(pairs)==2, 'Expected two frozen paired comparisons')
    oed=parquet(OED,['id','family','k','N_valid','OED_A','OED_D'])
    x,case=align_masks(f,masks,oed)
    # Validate all S-arm level/seed grids and the classical one-shot comparator.
    for arm in ('S-CA','S-B','S-T'):
        q=levels[levels.arm.eq(arm)]
        hard(len(q)==21*3 and not q.duplicated(['case','seed']).any() and
             set(q.seed.astype(int))==set(SEEDS) and q.case.nunique()==21,
             'Level/seed grid incomplete for '+arm)
    classical=levels[levels.arm.eq('classical')]
    hard(len(classical)==21 and classical.case.nunique()==21 and
         not classical.duplicated('case').any(),'Classical sealed grid incomplete')
    for seed,rel in zip(SEEDS,SIM):
        d=parquet(rel,['seed','sample_id','canonical_mask_id','score_ktc'])
        hard(len(d)==600*168 and d.sample_id.nunique()==600 and
             d.canonical_mask_id.nunique()==168 and d.seed.eq(seed).all(),
             'Simulation input grid invalid '+rel)
    print('REV1_STATS_GRID_PREFLIGHT_PASS masked=167x21x3 levels=21x3 classical=21 sim=3x600x168',flush=True)
    return x,case,levels


def self_test():
    k=np.tile(np.array([0,2,4,6,8,10,12]),12)
    f=pd.DataFrame({'k':k,'N_valid':np.repeat(np.arange(12),7),'family':np.repeat(FAMILIES,21)})
    X=base_design(f)
    rng=np.random.default_rng(42);d=rng.normal(size=len(f));y=.3+.02*k+.003*f.N_valid.to_numpy()+.04*d
    observed,p=perm_delta(X,y,d,k,nperm=64)
    aug=np.column_stack([X,d]);diff=r2(y,aug@np.linalg.lstsq(aug,y,rcond=None)[0])-r2(y,X@np.linalg.lstsq(X,y,rcond=None)[0])
    assert abs(diff-observed)<1e-10 and 0<p<=1
    assert np.allclose(holm([.01,.03,.02]),[.03,.04,.04])
    assert abs(partial_spearman(d,d,k,f.N_valid)-1)<1e-12
    assert abs(corr(grouped_center(d,k),grouped_center(d,k))-1)<1e-12
    print('REV1_STATS_SELF_TEST_PASS FWL=True Holm=True within_k=True partial_rank=True no_frozen_inputs=True',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');parser.add_argument('--self-test',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    hard(Path(__file__).resolve()==(ROOT/SCRIPT).resolve(), 'Install as '+SCRIPT)
    hard(sum([args.preflight,args.self_test])<=1,'Mutually exclusive modes')
    np.random.seed(42)
    if args.self_test:self_test();return
    hard(not OUT.exists() or args.resume,'Run exists; use --resume only after reviewing its contents')
    x,cases,levels=prepare()
    if args.preflight:
        hard(not OUT.exists() or args.resume, 'Output already exists')
        print(f'REV1_STATS_PREFLIGHT_PASS inputs={len(INPUT_HASHES)} masks=167 phantoms=21 seeds=3 output_absent={not OUT.exists()}',flush=True)
        return
    if args.resume:
        hard(OUT.is_dir(),'--resume requires existing output')
        hard(not (OUT/'provenance.json').exists(),'Completed output must not be overwritten')
    else:OUT.mkdir(parents=True,exist_ok=False)
    started=utc()
    e1,per,plot,agreement=bootstrap_agreement(x,cases)
    h2=h2_fit(x,x.mean_real_KTC.to_numpy(float),['OED_D','OED_A'])
    for row,p in zip(h2,holm([v['permutation_p'] for v in h2])):row['p_Holm']=float(p);row['analysis_type']=ANALYSIS
    measured=pd.DataFrame(h2)
    observed=float(measured.loc[measured.descriptor.eq('OED_D'),'delta_R2'].iloc[0])
    if abs(observed-.049)>.002:print(f'WARNING E1C_OED_D_DELTA_R2 expected_approx=0.049000 actual={observed:.6f}',flush=True)
    mixed=mixed_model(x,cases)
    sim,reference=load_sim(x)
    sealed,boot=hierarchical(levels)
    all_files={'e1_within_k.csv':e1,'e1_per_k.csv':per,'e1_h2_measured.csv':measured,
               'e1_mixed.csv':mixed,'m4_h2_per_seed.csv':sim,'m6_sealed_seed.csv':sealed,
               'F5b_within_k_plot_data.csv':plot}
    for name,value in all_files.items():
        if args.resume and (OUT/name).exists():
            old=pd.read_csv(OUT/name)
            hard(old.shape==value.shape and old.columns.tolist()==value.columns.tolist() and
                 np.allclose(old.select_dtypes('number'),value.select_dtypes('number'),equal_nan=True,rtol=1e-8,atol=1e-10),
                 'Resume existing output mismatch '+name)
        else:write(name,value)
    result={'analysis_type':ANALYSIS,'e1':agreement,'e1_per_k':per.to_dict('records'),
            'e1_h2':h2,'e1_mixed':mixed.to_dict('records'),'m4_seed_h2':sim.to_dict('records'),
            'm4_frozen_comparison':reference,'m6_seeds':sealed.astype(object).where(pd.notna(sealed),None).to_dict('records'),
            'm6_hierarchical':boot}
    if not (OUT/'summary.json').exists():write('summary.json',result)
    elif args.resume:hard(json.loads((OUT/'summary.json').read_text('utf-8'))==result,'Resume summary mismatch')
    for name,digest in INPUT_HASHES.items():hard(sha(source(name))==digest,'Frozen input changed '+name)
    outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='provenance.json'}
    provenance={'status':'COMPLETE','analysis_type':ANALYSIS,'script_sha256':sha(ROOT/SCRIPT),
                'input_sha256':dict(sorted(INPUT_HASHES.items())),'output_sha256':outputs,
                'start_utc':started,'end_utc':utc(),'sealed_raw_access':False,'training':False,'seed':42}
    write('provenance.json',provenance)
    registry()
    print('=== REV1 SUMMARY EAG_REV_A_stats ===')
    print(f'E1_WITHIN_K_RHO={agreement["within_k_rho"]:.4f} CI95=[{agreement["within_k_ci_low"]:.4f},{agreement["within_k_ci_high"]:.4f}]')
    for r in per.itertuples():print(f'E1_K{r.k}_RHO={r.spearman_rho:.4f}')
    print(f'E1_RHO_NEG_K_REAL={agreement["rho_negative_k_real"]:.4f} SIM={agreement["rho_negative_k_sim"]:.4f}')
    print(f'E1_PARTIAL_RHO={agreement["partial_rho"]:.4f} CI95=[{agreement["partial_ci_low"]:.4f},{agreement["partial_ci_high"]:.4f}]')
    for r in measured.itertuples():print(f'E1_H2_{r.descriptor} DELTA_R2={r.delta_R2:.4f} P={r.permutation_p:.4f} P_HOLM={r.p_Holm:.4f} LOFO_GAIN={r.LOFO_R2_gain:.4f}')
    r=mixed.iloc[0];print(f'E1_MIXED_OED_D BETA={r.coefficient:.4f} CI95=[{r.CI95_low:.4f},{r.CI95_high:.4f}] P={r.p_value:.4f}')
    for r in sim.itertuples():print(f'M4_SEED_{r.seed} DELTA_R2={r.delta_R2:.4f} P={r.permutation_p:.4f}')
    for arm in ('S-CA','S-B','S-T','classical'):
        s=sealed[sealed.arm.eq(arm)].iloc[0]
        if arm=='classical':
            print(f'M6_classical MEAN={s.arm_seed_mean:.4f} SEED_SD=NA')
        else:
            per=sealed[sealed.arm.eq(arm)].sort_values('seed')
            means=' '.join(f'SEED{int(q.seed)}={q.mean_ktc:.4f}' for q in per.itertuples())
            print(f'M6_{arm} {means} MEAN={s.arm_seed_mean:.4f} SEED_SD={s.sd_across_seeds:.4f}')
    for key,val in boot.items():print(f'M6_{key} DELTA={val["mean_difference"]:.4f} CI95=[{val["ci95_low"]:.4f},{val["ci95_high"]:.4f}] NONINFERIOR={val["noninferior_lower_gt_minus_0p05"]}')
    print('REV1_STATS_PASS outputs=9')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('REV1_STATS_FAILED '+str(exc),file=sys.stderr,flush=True)
        raise
