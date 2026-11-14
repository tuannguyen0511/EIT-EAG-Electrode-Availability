#!/usr/bin/env python3
"""EIT_EAG X2 preregistered evaluation, fixed 600 test IDs, 203 canonical masks.
Never trains/tunes; does not access EvaluationData or REAL01 cases 23-35.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,csv,hashlib,importlib.util,json,math,tempfile,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
import h5py
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).with_name('21_x2_common.py')
spec=importlib.util.spec_from_file_location('eit_x2_common',p)
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
OUT=c.ROOT/'04_runs/EAG_X2_eval'
REPORT=c.ROOT/'05_reports/X2_16EL_RESULTS.md'
BS=12
PERMS=10000


def read_csv(path):
    with c.safe(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def validate_eval_inputs():
    c.hard(Path(__file__).resolve()==(c.ROOT/'03_scripts/21c_x2_evaluate.py').resolve(),'Wrong evaluator install path')
    c.hard(not OUT.exists() and not REPORT.exists(),'Evaluation already exists, no overwrite')
    c.verify(prereq_real=True,test=False)
    c.split();info,masks,seen=c.battery()
    oed=read_csv(c.X1/'oed16.csv');c.hard(len(oed)==203,'OED mask count')
    for a,b in zip(info,oed):c.hard(a['mask_id']==b['mask_id'],'OED order mismatch')
    reg=json.loads((c.X1/'registration.json').read_text('utf-8'))
    c.hard(reg.get('status')=='REGISTERED','X1 registration not frozen')
    # D2 identity is immutable; exact transform storage may use numeric or text.
    for domain in ('REAL01','REAL02'):
        section=reg.get(domain)
        c.hard(section is not None,f'Registration lacks {domain}; keys={list(reg)}')
    states={}
    for arm in c.ARMS:
        for seed in c.SEEDS:
            run=c.ROOT/f'04_runs/EAG_X2_{arm}_s{seed}'
            path=run/'status.json';c.hard(path.is_file(),f'Missing training run {arm} {seed}')
            status=json.loads(path.read_text('utf-8'))
            c.hard(status['status'] in ('X2T_PASS','X2T_FAIL_VAL_LT_065') and int(status['epochs'])==60,
                   f'Training unfinished {arm} {seed}')
            c.hard(status['best_sha256']==c.sha(run/'best.pt'),f'Checkpoint SHA mismatch {arm} {seed}')
            c.hard(status['script_sha256']==c.sha('03_scripts/21_x2_train.py'),f'Training script SHA mismatch {arm} {seed}')
            man=json.loads((run/'manifest.json').read_text('utf-8'))
            c.hard(man['x1_provenance_sha256']==c.EXPECTED_PROVENANCE and
                man['common_sha256']==c.sha('03_scripts/21_x2_common.py') and
                man['prereg_sha256']==c.EXPECTED_PREREG,'Training provenance mismatch')
            states[(arm,seed)]=status
    classical=c.ROOT/'04_runs/EAG_X2_classical'
    prov_path=classical/'provenance.json'
    c.hard(prov_path.is_file(),'Classical provenance absent')
    cp=json.loads(prov_path.read_text('utf-8'))
    c.hard(cp['status']=='X2C_COMPLETE' and cp['classical_sha256']==c.sha(classical/'classical_x64.mat'),
        'Classical reconstruction SHA mismatch')
    with h5py.File(c.safe(classical/'classical_x64.mat'),'r') as f:
        c.hard('X' in f and f['X'].shape==(64,64,204,101),f'Classical HDF5 schema invalid {list(f)}')
    # Selective MAT5 table assertion, never load the full 208x35 matrix.
    table=c.mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    for j in range(1,23):
        _,_,_,d=c.real01_case(j)
        err=np.linalg.norm(d-table[:,j-1])/max(np.linalg.norm(table[:,j-1]),1e-30)
        c.hard(err<=1e-6,f'REAL01 case {j} voltage difference consistency err={err}')
    c.ktc_equivalence()
    print('X2E_PREFLIGHT_PASS no_test_opened=True',flush=True)
    return info,masks,seen,oed,states,reg


def load_model(arm,seed):
    run=c.ROOT/f'04_runs/EAG_X2_{arm}_s{seed}'
    cp=torch.load(c.safe(run/'best.pt'),map_location='cpu',weights_only=False)
    c.hard(cp['arm']==arm and int(cp['seed'])==seed,'Checkpoint owner mismatch')
    model=c.FCUNet().cuda().eval()
    model.load_state_dict(cp['model'],strict=True)
    return model


@torch.inference_mode()
def predict_batch(model, normalized, mask, resolution=256):
    outputs=[]
    for start in range(0,len(normalized),BS):
        end=min(start+BS,len(normalized))
        m=np.broadcast_to(mask.astype(np.float32),(end-start,208))
        x=np.concatenate([normalized[start:end]*m,m],axis=1).astype(np.float32)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(torch.from_numpy(x).cuda())
        c.hard(bool(torch.isfinite(logits).all().item()),'Nonfinite network prediction')
        if resolution==64:
            logits=F.avg_pool2d(logits.float(),kernel_size=4,stride=4)
        outputs.append(logits.argmax(1).byte().cpu().numpy())
    return np.concatenate(outputs,axis=0)


def save_fig(fig,name):
    for suffix in ('png','svg'):
        target=OUT/f'{name}.{suffix}'
        c.hard(not target.exists(),'Existing figure: '+str(target))
        fd,tmp=tempfile.mkstemp(prefix=name+'.',suffix='.'+suffix,dir=OUT)
        os.close(fd)
        try:
            fig.savefig(tmp,format=suffix,dpi=600,bbox_inches='tight')
            os.replace(tmp,target)
        finally:
            if Path(tmp).exists():Path(tmp).unlink()
    plt.close(fig)


def spearman(x,y):
    result=stats.spearmanr(x,y)
    c.hard(np.isfinite(result.statistic),'Undefined Spearman correlation')
    return float(result.statistic)


def sim_eval(info,masks):
    # The test chunk is not accessed until complete preflight of all X1/real/model inputs.
    ids,u,gt=c.partition600('test')
    c.hard(np.array_equal(ids,np.arange(51001,51601)),'Test first 600 IDs mismatch')
    normalized=c.norm(u,c.read_ref()).astype(np.float32)
    engine=c.FastKTC((256,256))
    # Cache immutable GT statistics once (about 1.9 GB RAM for 600 labels).
    truth_cache=[engine.truth(g) for g in gt]
    all_means={};sim_rows=[];gate_rows=[]
    for arm in c.ARMS:
        for seed in c.SEEDS:
            model=load_model(arm,seed)
            for m,(mask,rec) in enumerate(zip(masks,info)):
                total=0.;num=0
                # Cache truth only per batch to avoid 600 full-resolution FFT arrays in RAM.
                for start in range(0,600,BS):
                    end=min(start+BS,600)
                    pred=predict_batch(model,normalized[start:end],mask,resolution=256)
                    for i,yhat in enumerate(pred):
                        total+=engine.score(yhat,truth_cache[start+i]);num+=1
                c.hard(num==600,'Incomplete simulation scoring')
                score=total/600
                sim_rows.append({'arm':arm,'seed':seed,'mask_id':rec['mask_id'],
                  'k':int(rec['k']),'N_valid':int(rec['N_valid']),'score_ktc':score})
                all_means[(arm,seed,rec['mask_id'])]=score
                if (m+1)%25==0 or m==202:
                    print(f'X2E_SIM_PROGRESS arm={arm} seed={seed} masks={m+1}/203',flush=True)
            values=np.array([all_means[(arm,seed,r['mask_id'])] for r in info])
            full=float(values[next(i for i,q in enumerate(info) if q['k']==0)])
            rho=spearman([int(q['k']) for q in info],values)
            # G2 full-data mean = 600-sample average for canonical full mask.
            gate_rows.append({'arm':arm,'seed':seed,'full_ktc':full,'spearman_score_k':rho,
                              'G2_pass':bool(full>=0.70 and rho<0)})
            print(f'X2E_G2 arm={arm} seed={seed} full={full:.7f} rho={rho:.7f}',flush=True)
            del model;torch.cuda.empty_cache()
    c.atomic_csv(OUT/'sim_mask_scores.csv',sim_rows)
    c.atomic_csv(OUT/'g2.csv',gate_rows)
    return all_means,gate_rows


def orbit_analysis(info,means,arm):
    grouped=defaultdict(list)
    orbitmeans=defaultdict(list)
    for r in info:
        grouped[(int(r['k']),r['orbit_id'])].append(np.mean([means[(arm,seed,r['mask_id'])] for seed in c.SEEDS]))
    within=[]
    for (k,orbit),values in grouped.items():
        orbitmeans[k].append(float(np.mean(values)))
        if len(values)>=2:within.append(float(max(values)-min(values)))
    between=[float(max(v)-min(v)) for k,v in orbitmeans.items() if len(v)>=2]
    c.hard(len(within)>0 and len(between)>0,'Orbit comparisons undefined')
    w=float(np.median(within));b=float(np.median(between))
    return {'arm':arm,'n_orbits_with_multiple_members':len(within),'median_within_orbit_range':w,
      'median_between_orbit_range_same_k':b,'P_X1_supported':bool(w<=0.01 and w<=0.2*b)}, within,between


def design(k,nvalid):
    v=sorted(set(k))
    X=np.column_stack([np.ones(len(k))]+[(k==j).astype(float) for j in v[1:]]+[nvalid.astype(float)])
    c.hard(np.linalg.matrix_rank(X)==X.shape[1],'P-X3 OLS baseline rank deficient')
    return X


def ols_r2(X,y):
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    sst=np.sum((y-y.mean())**2)
    c.hard(sst>1e-20,'P-X3 score outcome has no variance')
    return 1-float(np.sum((y-X@beta)**2)/sst)


def permuted_delta(X,y,desc,k):
    # Frisch-Waugh-Lovell, identical nested OLS ΔR² to 1e-8 tolerance.
    pinv=np.linalg.pinv(X);ry=y-X@(pinv@y)
    residual=lambda D:D-(D@pinv.T)@X.T
    rd=residual(desc.reshape(1,-1))[0]
    sst=float(np.sum((y-y.mean())**2));den=float(rd@rd)
    c.hard(den>1e-24,'P-X3 descriptor collinear with baseline')
    observed=float((ry@rd)**2/den/sst)
    strata=[np.flatnonzero(k==j) for j in np.unique(k)]
    rng=np.random.default_rng(0);count=0
    for s in range(0,PERMS,128):
        n=min(128,PERMS-s);draw=np.tile(desc,(n,1))
        for row in draw:
            for ix in strata:row[ix]=desc[rng.permutation(ix)]
        R=residual(draw)
        lens=np.einsum('ij,ij->i',R,R)
        vals=np.zeros(n);ok=lens>1e-24
        vals[ok]=(R[ok]@ry)**2/lens[ok]/sst
        count+=int(np.count_nonzero(vals>=observed-1e-14))
    return observed,(count+1)/(PERMS+1)


def px3(info,oed,means,arm):
    rows=[]
    valid=[(i,r) for i,r in enumerate(info) if int(r['N_valid'])>0]
    ids=[i for i,_ in valid]
    k=np.array([int(info[i]['k']) for i in ids],int)
    nv=np.array([int(info[i]['N_valid']) for i in ids],float)
    y=np.array([np.mean([means[(arm,seed,info[i]['mask_id'])] for seed in c.SEEDS]) for i in ids])
    X=design(k,nv);base=ols_r2(X,y)
    for key in ('OED_D','log_OED_A','inj_rank'):
        desc=np.array([float(oed[i][key]) for i in ids],float)
        delta=ols_r2(np.column_stack([X,desc]),y)-base
        fwl,p=permuted_delta(X,y,desc,k)
        c.hard(abs(delta-fwl)<1e-7,f'OLS/FWL mismatch {key}')
        rows.append({'arm':arm,'descriptor':key,'n_masks':len(ids),'baseline_R2':base,
                     'delta_R2':delta,'permutation_p':p,'Holm_p':None})
    pvals=sorted([(r['permutation_p'],i) for i,r in enumerate(rows)])
    previous=0.
    for rank,(pvalue,i) in enumerate(pvals):
        previous=max(previous,(3-rank)*pvalue)
        rows[i]['Holm_p']=min(1.,previous)
        rows[i]['P_X3_supported']=(bool(rows[i]['delta_R2']>=.05 and rows[i]['Holm_p']<.05)
                                    if rows[i]['descriptor']=='OED_D' else None)
    return rows


def load_reals():
    t=c.mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    datasets={}
    for domain,count in [('REAL01',22),('REAL02',79)]:
        all_norm=[];all_gt=[];all_material=[];all_counts=[]
        for case in range(1,count+1):
            if domain=='REAL01':
                u,ref,gt,diff=c.real01_case(case)
                rel=np.linalg.norm(diff-t[:,case-1])/max(np.linalg.norm(t[:,case-1]),1e-30)
                c.hard(rel<=1e-6,f'REAL01 case {case} table mismatch')
                mat='';n=0
            else:u,ref,gt,mat,n=c.real02_case(case)
            all_norm.append(c.norm(u,ref));all_gt.append(gt);all_material.append(mat);all_counts.append(n)
        datasets[domain]={'x':np.stack(all_norm),'gt':np.stack(all_gt),
                          'mat':all_material,'nobj':all_counts,'ids':list(range(1,count+1))}
    return datasets


def corrected_inputs(x,mu,sigma,mask):
    # a,b from other real cases only, among the valid channels for this mask.
    valid=np.flatnonzero(mask)
    if len(valid)==0:return np.zeros_like(x,dtype=np.float32)
    z=(x-mu)/sigma
    sub=z[:,valid];count=len(sub);nvalid=len(valid)
    s=sub.sum();ss=(sub*sub).sum()
    a=(s-sub.sum(axis=1))/((count-1)*nvalid)
    second=(ss-(sub*sub).sum(axis=1))/((count-1)*nvalid)
    b=np.sqrt(np.maximum(second-a*a,0))
    c.hard((b>0).all() and np.isfinite(b).all(),'R1 leave-one-case-out std zero/nonfinite')
    zprime=np.clip((z-a[:,None])/b[:,None],-8.,8.)
    return (mu+sigma*zprime).astype(np.float32)


def real_eval(info,masks,states):
    real=load_reals();mu,sigma=c.sim_moments()
    c.hard(mu.shape==sigma.shape==(208,),'SIM train moments mismatch')
    classical_path=c.ROOT/'04_runs/EAG_X2_classical/classical_x64.mat'
    disk=c.disk_mask();rows=[];gallery={}
    models={(arm,seed):load_model(arm,seed) for arm in c.ARMS for seed in c.SEEDS}
    conditions=np.concatenate([np.ones((1,208),dtype=np.uint8),masks],axis=0)
    # Real GT and preprocessing are independent of model and seed.
    with h5py.File(c.safe(classical_path),'r') as cm:
        ds=cm['X']
        for dom,data in real.items():
            offset=0 if dom=='REAL01' else 22
            ncases=len(data['ids']);z=data['x']
            for ci,mask in enumerate(conditions):
                adjusted=corrected_inputs(z,mu,sigma,mask)
                frame=np.asarray(ds[:,:,ci,offset:offset+ncases]).transpose(2,1,0)
                c.hard(frame.shape==(ncases,64,64),'Classical case ordering mismatch')
                if ci==0 or ci%25==0:print(f'X2E_REAL_PREP domain={dom} condition={ci}/203',flush=True)
                for case in range(ncases):
                    pred=c.otsu_binary(frame[case],disk)
                    d,j=c.binary_metrics(pred,data['gt'][case],disk)
                    rows.append({'dataset':dom,'case':case+1,'arm':'CLASSICAL','seed':0,
                       'condition':ci,'mask_id':('FULL' if ci==0 else info[ci-1]['mask_id']),
                       'k':(0 if ci==0 else int(info[ci-1]['k'])),
                       'dice':d,'iou':j,'class_correct_dice':''})
                    if (dom=='REAL01' and case<6) or (dom=='REAL02' and case<8):
                        if ci in (0,next((j+1 for j,r in enumerate(info) if r['family']=='C' and r['k']==4 and r['E_off']==[1,2,3,4]),-1)):
                            gallery[(dom,case+1,'CLASSICAL',ci)]=pred.copy()
                for arm in c.ARMS:
                    for seed in c.SEEDS:
                        # Reuse the six immutable best checkpoints; never reload per mask.
                        model=models[(arm,seed)]
                        labels=predict_batch(model,adjusted,mask,resolution=64)
                        for case in range(ncases):
                            labels_case=labels[case]
                            d,j=c.binary_metrics(labels_case!=0,data['gt'][case],disk)
                            correct=''
                            if dom=='REAL02' and data['nobj'][case]==1:
                                target_cls=(1 if 'acrylic' in data['mat'][case] else
                                            2 if 'metal' in data['mat'][case] else None)
                                if target_cls is not None:
                                    correct=c.binary_metrics(labels_case==target_cls,data['gt'][case],disk)[0]
                            rows.append({'dataset':dom,'case':case+1,'arm':arm,'seed':seed,
                               'condition':ci,'mask_id':('FULL' if ci==0 else info[ci-1]['mask_id']),
                               'k':(0 if ci==0 else int(info[ci-1]['k'])),
                               'dice':d,'iou':j,'class_correct_dice':correct})
                            if seed==42 and ((dom=='REAL01' and case<6) or (dom=='REAL02' and case<8)):
                                if ci in (0,next((j+1 for j,r in enumerate(info) if r['family']=='C' and r['k']==4 and r['E_off']==[1,2,3,4]),-1)):
                                    gallery[(dom,case+1,arm,ci)]=labels_case.copy()
            print(f'X2E_REAL_COMPLETE domain={dom} cases={ncases} conditions=204',flush=True)
    del models;torch.cuda.empty_cache()
    c.atomic_csv(OUT/'real_scores.csv',rows)
    return rows,real,gallery


def paired_ci(values,rep=10000):
    values=np.asarray(values,float);c.hard(len(values)>1 and np.isfinite(values).all(),'Bootstrap invalid')
    rng=np.random.default_rng(0);bs=np.empty(rep,float)
    for i in range(rep):bs[i]=values[rng.integers(0,len(values),len(values))].mean()
    return float(values.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))


def summaries(rows):
    # Compute per case across 203 canonical masks, then paired case-level CIs.
    aggregates=defaultdict(list)
    for r in rows:
        if r['condition']==0:continue
        aggregates[(r['dataset'],r['case'],r['arm'])].append((r['seed'],float(r['dice']),float(r['iou'])))
    per={}
    for (dom,case,arm),values in aggregates.items():
        expected=203 if arm=='CLASSICAL' else 3*203
        c.hard(len(values)==expected,f'Missing real mask scores {dom} {case} {arm}')
        per[(dom,case,arm)]=(float(np.mean([v[1] for v in values])),float(np.mean([v[2] for v in values])))
    results=[]
    for domain in ('REAL01','REAL02','POOLED'):
        cases=([(d,i) for d in ('REAL01','REAL02') for i in range(1,23 if d=='REAL01' else 80)]
               if domain=='POOLED' else [(domain,i) for i in range(1,23 if domain=='REAL01' else 80)])
        for left,right in [('CA16','B16'),('B16','CLASSICAL'),('CA16','CLASSICAL')]:
            delta=np.array([per[(d,i,left)][0]-per[(d,i,right)][0] for d,i in cases])
            mean,low,high=paired_ci(delta)
            results.append({'dataset':domain,'contrast':left+'-'+right,'n_cases':len(cases),
                            'mean_delta_dice':mean,'ci95_low':low,'ci95_high':high,
                            'P_X2_supported':bool(low<=0<=high or mean<.01) if left=='CA16' and right=='B16' else ''})
    c.atomic_csv(OUT/'real_case_bootstrap.csv',results)
    detail=[]
    for domain in ('REAL01','REAL02'):
        domain_rows=[r for r in rows if r['dataset']==domain]
        for arm in ('B16','CA16','CLASSICAL'):
            samples=[r for r in domain_rows if r['arm']==arm]
            for title,predicate in [('all_203',lambda r:r['condition']>0),
                                     ('explicit_full',lambda r:r['condition']==0)]:
                subset=[r for r in samples if predicate(r)]
                detail.append({'dataset':domain,'arm':arm,'condition':title,'n':len(subset),
                    'mean_dice':float(np.mean([float(r['dice']) for r in subset])),
                    'mean_iou':float(np.mean([float(r['iou']) for r in subset]))})
    c.atomic_csv(OUT/'real_summary.csv',detail)
    return results,detail


def detailed_real(rows,info,seen,oed):
    seenbyid={r['mask_id']:bool(seen[i]) for i,r in enumerate(info)}
    groups=[]
    for dom in ('REAL01','REAL02'):
        for arm in ('B16','CA16','CLASSICAL'):
            source=[r for r in rows if r['dataset']==dom and r['arm']==arm]
            filters=[('full',lambda r:r['condition']==0),
               ('all_canonical',lambda r:r['condition']>0),
               ('seen_family',lambda r:r['condition']>0 and seenbyid[r['mask_id']]),
               ('unseen_family',lambda r:r['condition']>0 and not seenbyid[r['mask_id']])]
            for k in range(7):
                filters.append((f'k_{k}',lambda r,k=k:r['condition']>0 and int(r['k'])==k))
            for label,fn in filters:
                sub=[r for r in source if fn(r)]
                if not sub:continue
                cor=[float(r['class_correct_dice']) for r in sub if r['class_correct_dice']!='']
                groups.append({'dataset':dom,'arm':arm,'group':label,'N_predictions':len(sub),
                   'mean_dice':float(np.mean([float(r['dice']) for r in sub])),
                   'mean_iou':float(np.mean([float(r['iou']) for r in sub])),
                   'n_class_correct':len(cor),'mean_class_correct_dice':float(np.mean(cor)) if cor else ''})
    c.atomic_csv(OUT/'real_detailed_summary.csv',groups)
    # Exploratory association only: mask-level mean over all cases and seeds.
    descriptions=[]
    for dom in ('REAL01','REAL02'):
        for arm in ('B16','CA16','CLASSICAL'):
            source=[r for r in rows if r['dataset']==dom and r['arm']==arm and r['condition']>0]
            aggregates=defaultdict(list)
            for r in source:aggregates[r['mask_id']].append(float(r['dice']))
            valid=[i for i,r in enumerate(info) if int(r['N_valid'])>0]
            k=np.array([int(info[i]['k']) for i in valid])
            nv=np.array([int(info[i]['N_valid']) for i in valid],float)
            y=np.array([np.mean(aggregates[info[i]['mask_id']]) for i in valid])
            oed_d=np.array([float(oed[i]['OED_D']) for i in valid])
            X=design(k,nv)
            descriptions.append({'dataset':dom,'arm':arm,'n_masks':len(valid),
              'OED_D_spearman_rho':spearman(y,oed_d),
              'OED_D_delta_R2_adjusted_for_k_Nvalid':ols_r2(np.column_stack((X,oed_d)),y)-ols_r2(X,y),
              'confirmatory':False})
    c.atomic_csv(OUT/'real_oed_descriptive.csv',descriptions)
    return groups,descriptions


def fig_sim(info,means):
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    for arm in c.ARMS:
        y=[np.mean([means[(arm,s,r['mask_id'])] for s in c.SEEDS]) for r in info]
        for k in range(7):
            z=[v for v,r in zip(y,info) if int(r['k'])==k]
            ax.errorbar(k,np.mean(z),yerr=np.std(z,ddof=0),fmt='o',capsize=2)
        ax.plot(range(7),[np.mean([v for v,r in zip(y,info) if int(r['k'])==k]) for k in range(7)],label=arm)
    ax.set(xlabel='Number of lost electrodes, k',ylabel='Mean KTC score',title='Simulation, 600 test samples × 203 masks')
    ax.legend();ax.grid(alpha=.2);save_fig(fig,'fig_x2_sim_k')


def fig_real(rows,info,seen):
    indexed={r['mask_id']:bool(seen[i]) for i,r in enumerate(info)}
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for ax,dom in zip(axes,('REAL01','REAL02')):
        for arm in ('B16','CA16','CLASSICAL'):
            for typ in ('seen','unseen'):
                sub=[r for r in rows if r['dataset']==dom and r['arm']==arm and r['condition']>0 and
                    ('seen' if indexed[r['mask_id']] else 'unseen')==typ]
                ks=sorted(set(int(r['k']) for r in sub))
                means=[float(np.mean([float(r['dice']) for r in sub if int(r['k'])==k])) for k in ks]
                ax.plot(ks,means,marker='o',label=f'{arm}, {typ}')
        ax.set(xlabel='Lost electrodes, k',title=dom);ax.grid(alpha=.2)
    axes[0].set_ylabel('Object Dice');axes[1].legend(fontsize=7,loc='best')
    save_fig(fig,'fig_x2_real_k')


def fig_orbits(b16,ca16):
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    for arm,res in [('B16',b16),('CA16',ca16)]:
        w,b=res[1],res[2]
        ax.boxplot([w,b],positions=([1,2] if arm=='B16' else [4,5]),widths=.6)
    ax.set_xticks([1,2,4,5],['B16 within','B16 between','CA16 within','CA16 between'])
    ax.set(ylabel='Range of mask-level KTC means',title='Within vs between symmetry orbits')
    ax.grid(alpha=.2);save_fig(fig,'fig_x2_orbits')


def fig_gallery(real,gallery,info):
    k4=next((j+1 for j,r in enumerate(info) if r['family']=='C' and r['k']==4 and r['E_off']==[1,2,3,4]),None)
    c.hard(k4 is not None,'Gallery C k4 canonical mask not found')
    entries=[('REAL01',i) for i in range(1,7)]+[('REAL02',i) for i in range(1,9)]
    columns=['GT','B16 full','CA16 full','GN full','B16 C4','CA16 C4','GN C4']
    fig,axs=plt.subplots(len(entries),7,figsize=(12,18))
    for j,title in enumerate(columns):axs[0,j].set_title(title,fontsize=9)
    for i,(dom,case) in enumerate(entries):
        gt=real[dom]['gt'][case-1]
        panels=[gt,gallery[(dom,case,'B16',0)],gallery[(dom,case,'CA16',0)],
                gallery[(dom,case,'CLASSICAL',0)],gallery[(dom,case,'B16',k4)],
                gallery[(dom,case,'CA16',k4)],gallery[(dom,case,'CLASSICAL',k4)]]
        for j,a in enumerate(panels):
            axs[i,j].imshow(a,cmap='gray',vmin=0,vmax=2 if j in (1,2,4,5) else 1,interpolation='nearest')
            axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
        axs[i,0].set_ylabel(f'{dom} {case:02d}',fontsize=8)
    fig.tight_layout();save_fig(fig,'fig_x2_gallery')


def report(gates,orbit,px3,ci,details,real_detail,real_oed,states,inputs,outputs):
    lines=['# EIT_EAG X2 16-electrode preregistered results','',
       'Preregistration: X2_PREREG_V1.md. All analyses use locked X1 sources.',
       'REAL01 01–22 only; REAL02 79 cases; simulation first 600 test IDs.',
       'Registration: fixed identity, label-assisted orientation check disclosed.',
       'Seen-family: any C/R canonical alias, including the 19 overlaps; unseen-family means pattern family not targeted by sampler.','',
       '## Training and simulation gate G2','',
       '| Arm | Seed | Full KTC | Spearman(score,k) | G2 |','|---|---:|---:|---:|---|']
    for r in gates:lines.append(f"| {r['arm']} | {r['seed']} | {r['full_ktc']:.6f} | {r['spearman_score_k']:.6f} | {r['G2_pass']} |")
    lines+=['','## P-X1 rotational orbit test','']
    for r in orbit:
        lines.append(f"- {r['arm']}: median within={r['median_within_orbit_range']:.6f}, between={r['median_between_orbit_range_same_k']:.6f}, supported={r['P_X1_supported']}.")
    lines+=['','## P-X3 mask-level OED regression and Holm correction','',
            '| Arm | Descriptor | ΔR² | permutation p | Holm p | supported |','|---|---|---:|---:|---:|---|']
    for r in px3:lines.append(f"| {r['arm']} | {r['descriptor']} | {r['delta_R2']:.6f} | {r['permutation_p']:.6f} | {r['Holm_p']:.6f} | {r['P_X3_supported']} |")
    lines+=['','## Real case-level paired bootstrap (10,000 resamples, seed 0)','',
            '| Dataset | Contrast | N | ΔDice | CI95 | P-X2 |','|---|---|---:|---:|---|---|']
    for r in ci:lines.append(f"| {r['dataset']} | {r['contrast']} | {r['n_cases']} | {r['mean_delta_dice']:.6f} | [{r['ci95_low']:.6f}, {r['ci95_high']:.6f}] | {r['P_X2_supported']} |")
    lines+=['','## Real descriptive scores','',
            '| Dataset | Method | Condition | Dice | IoU |','|---|---|---|---:|---:|']
    for r in details:lines.append(f"| {r['dataset']} | {r['arm']} | {r['condition']} | {r['mean_dice']:.6f} | {r['mean_iou']:.6f} |")
    lines+=['','## Training validation status','']
    for (arm,seed),s in sorted(states.items()):
        lines.append(f"- {arm}, seed {seed}: {s['status']}; best validation={s['best_val_ktc']:.6f}; best epoch={s['best_epoch']}.")
    lines+=['','## Real subset-level descriptive scores','',
            '| Dataset | Method | Subset | N predictions | Dice | IoU | Class-correct Dice |',
            '|---|---|---|---:|---:|---:|---:|']
    for r in real_detail:
        correct=r['mean_class_correct_dice']
        correct=f'{correct:.6f}' if correct!='' else 'NA'
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['group']} | {r['N_predictions']} | {r['mean_dice']:.6f} | {r['mean_iou']:.6f} | {correct} |")
    lines+=['','## Descriptive real-domain OED_D association (not confirmatory)','',
            '| Dataset | Method | Spearman rho | Adjusted ΔR² |',
            '|---|---|---:|---:|']
    for r in real_oed:
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['OED_D_spearman_rho']:.6f} | {r['OED_D_delta_R2_adjusted_for_k_Nvalid']:.6f} |")
    lines+=['','## Scope','', 
      '- OED_D confirmatory: mask-level 3-seed B16 mean; masks N_valid=0 excluded.',
      '- Classical: restricted-channel one-step GN j2c2, Gaussian HPF, fixed setting, Otsu on |image|.',
      '- R1 uses sim-training moments and leave-one-case-out real-domain a,b; no GT tuning.',
      '- Figures are descriptive, 600 dpi PNG and SVG. Gallery uses REAL01 01–06 and REAL02 01–08; B16/CA16 displayed from seed 42; no patient photographs.',
      '- Training failure below 0.65 is reported, never replaced.',
      '', 'Preregistered X2; no tuning on REAL01/REAL02; Director decides.','']
    c.atomic_bytes(REPORT,'\n'.join(lines).encode('utf-8'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');args=ap.parse_args()
    hard=c.hard
    hard(torch.cuda.is_available(),'CUDA unavailable')
    info,masks,seen,oed,states,reg=validate_eval_inputs()
    if args.preflight:
        print('X2E_PREFLIGHT_COMPLETE no_test_access=True no_outputs=True',flush=True);return
    # All external dependencies pass BEFORE opening chunk_051.mat.
    OUT.mkdir(exist_ok=False)
    print('X2E_TEST_OPENING_AFTER_PREFLIGHT',flush=True)
    mean,gates=sim_eval(info,masks)
    orbital=[];forplot=[]
    for arm in c.ARMS:
        o,w,b=orbit_analysis(info,mean,arm);orbital.append(o);forplot.append((o,w,b))
    c.atomic_csv(OUT/'orbit_results.csv',orbital)
    px3=[]
    for arm in c.ARMS:px3+=px3_analysis(info,oed,mean,arm)
    c.atomic_csv(OUT/'px3_permutation.csv',px3)
    rows,real,gallery=real_eval(info,masks,states)
    cis,detail=summaries(rows)
    detail_groups,real_oed=detailed_real(rows,info,seen,oed)
    fig_sim(info,mean);fig_real(rows,info,seen);fig_orbits(*forplot);fig_gallery(real,gallery,info)
    outputs={p.name:c.sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    report(gates,orbital,px3,cis,detail,detail_groups,real_oed,states,{},outputs)
    outputs['X2_16EL_RESULTS.md']=c.sha(REPORT)
    c.atomic_json(OUT/'provenance.json',{'status':'X2E_COMPLETE','prereg_sha256':c.EXPECTED_PREREG,
       'x1_provenance_sha256':c.EXPECTED_PROVENANCE,'evaluator_sha256':c.sha(__file__),
       'common_sha256':c.sha('03_scripts/21_x2_common.py'),'files_sha256':outputs,
       'test_first_600_ids':[51001,51600],
       'real01_cases_23_35_loaded':False,'evaluationdata_accessed':False})
    print(f'X2E_REPORT_SHA256={c.sha(REPORT)}',flush=True)
    print('X2E_EXECUTION_COMPLETE',flush=True)

# Alias ensures "px3" output variable does not shadow the analysis function.
px3_analysis=px3
if __name__=='__main__':main()
