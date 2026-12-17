"""W9 E5 evaluation: full E3 source (65) with frozen scale, output guards and requested supplementary tables."""
# E5 fixed protocol and integrity helpers (identical in scripts 69 and 70).
import sys, json, hashlib, datetime, importlib.util, os, csv
from pathlib import Path
import numpy as np
import torch

H = Path(__file__).resolve()
ROOT = H.parents[1]
RUN = ROOT / '04_runs'
DATA = ROOT / '02_data_sim/SIM_16EL_W9'
SCALE = RUN / 'EAG_W9_net16_vs_scale'
PLAN = ROOT / '06_prereg/W9_EXTRA_PLAN.md'
REGISTRY = ROOT / 'RUN_REGISTRY.md'
NTR, NVA, C, CLIP, DDOF = 50000, 1000, 208, 8, 0
SEEDS = (42, 43, 44)
SOURCE_SHA = {
    '52_w9_own_tank.py': '0a0711682d452ef4a96f982417820326a9cb4a1c42c5dd14b0b1c4ae48969916',
    '61_w9_real02.py': '31b8d9484d89ff8c630f24db8410b5a8768321f5a82f1944543418bb1a62bf3f',
    '64_w9_net16_train.py': '5a39521e61a21e270a382b0679d8146f5ea62cfebd68519e7cfcb710440d2ed6',
    '65_w9_net16_eval.py': 'db6a004fa856b5a2aeaee2e54ed4bc2aa356a8ca73a6f40991a51685273aaaf5',
}
DATA_SHA = 'fc0366632d2fc58878da2343ff70e976f70c027b6bc6f3ba8592669ae5867d3e'
PLAN_TEXT = ('E5. Voltage scale for the 16-electrode networks (scripts 69, 70). Per-channel mean and SD of the clean simulated training inputs, ddof 0, clip 8, applied unchanged to the three tanks; networks retrained with seeds 42-44, all else as in E3. Known beforehand: the E3 results on the same tanks. Decided before any E5 result: the E5 networks are the ones reported in the paper, whatever the direction of the change, and the E3 networks are mentioned as the version without this step. PRIMARY quantities as in E3. SECONDARY: E5 minus E3, paired over cases.')

def hard(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def write_json(p, d):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write('\n')

def verify_sources():
    for name, expected in SOURCE_SHA.items():
        hard(sha(ROOT/'03_scripts'/name) == expected, 'Frozen source SHA mismatch: '+name)

def verify_data():
    meta = read_json(DATA/'meta.json')
    hard(meta['n_train'] == NTR and meta['n_val'] == NVA, 'Simulation split mismatch')
    hard(meta['script_sha256'] == SOURCE_SHA['64_w9_net16_train.py'], 'Simulation generator SHA mismatch')
    actual = sha(DATA/'data.npz')
    hard(actual == meta['npz_sha256'] == DATA_SHA, 'Simulation data SHA mismatch')
    return actual

def load_d():
    with np.load(DATA/'data.npz', allow_pickle=False) as a:
        d = a['d']
    hard(d.shape == (NTR+NVA, C) and d.dtype == np.float32, 'Simulation d shape/dtype')
    return d

def import_train():
    old = sys.argv[:]
    try:
        sys.argv = ['x']
        spec = importlib.util.spec_from_file_location('w9_e3_train', ROOT/'03_scripts/64_w9_net16_train.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old
    hard((mod.NTR, mod.NVA) == (NTR,NVA) and mod.DATA.resolve() == DATA.resolve(), 'Training interface mismatch')
    return mod

def plan_ok():
    hard(PLAN.read_text(encoding='utf-8').count(PLAN_TEXT) == 1, 'E5 preregistration absent or duplicate')

def append_plan():
    old = PLAN.read_bytes()
    text = old.decode('utf-8')
    if PLAN_TEXT not in text:
        hard('E5.' not in text, 'Different E5 plan already exists')
        with PLAN.open('ab') as f:
            f.write(('\n\n'+PLAN_TEXT+'\n').encode('utf-8'))
        hard(PLAN.read_bytes().startswith(old), 'Preregistration prefix changed')
    plan_ok()
    print('W9_E5_PREREG_PASS sha256='+sha(PLAN), flush=True)

def registry_count(run):
    return sum(line.split('|')[1].strip() == run for line in REGISTRY.read_text(encoding='utf-8').splitlines() if line.startswith('|') and len(line.split('|'))>1)

def registry_ready(run):
    hard(REGISTRY.is_file() and registry_count(run) == 0, 'Registry collision: '+run)

def append_registry(run, desc, config, seed, script):
    registry_ready(run)
    fields = (run,desc, f'03_scripts/{script.name}@{sha(script)}',config,str(seed),f'04_runs/{run}/','COMPLETE',datetime.date.today().isoformat())
    hard(len(fields)==8 and all('|' not in x and '\n' not in x for x in fields), 'Invalid registry fields')
    # One append write, preserve all existing bytes; no rewrite of existing rows.
    prefix = '' if REGISTRY.read_bytes().endswith(b'\n') else '\n'
    with REGISTRY.open('ab') as f:
        f.write((prefix+'| '+' | '.join(fields)+' |\n').encode('utf-8'))
    hard(registry_count(run)==1, 'Registry entry not unique')

def lower_center_full(d):
    d = np.asarray(d, dtype=np.float64)
    hard(d.ndim==2 and d.shape[1]==C and np.isfinite(d).all(), 'Invalid full-mask inputs')
    md = np.partition(d, (C-1)//2, axis=1)[:, (C-1)//2]
    return d-md[:,None]

def numpy_reference(d,k,mean,std):
    d = np.asarray(d,dtype=np.float64); k=np.asarray(k)
    vals=[]
    for row, mask in zip(d,k):
        valid = row[mask>0]
        md = np.sort(valid)[(len(valid)-1)//2] if len(valid) else 0.
        vals.append(np.clip((row-md-mean)/std,-CLIP,CLIP)*mask)
    return np.concatenate((np.asarray(vals),k),axis=1)

def make_features(mean,std,device):
    MEAN=torch.tensor(mean,dtype=torch.float32,device=device)
    STD=torch.tensor(std,dtype=torch.float32,device=device)
    hard(bool(torch.isfinite(MEAN).all() and torch.isfinite(STD).all() and (STD>0).all()), 'Invalid float32 scale')
    def features(d,k):
        t = torch.where(k > 0, d, torch.nan)
        md = torch.nanmedian(t, 1, keepdim=True).values.nan_to_num(0.)
        z = ((d - md - MEAN) / STD).clamp(-8, 8) * k
        return torch.cat((z, k), 1)
    return features

def fit_values(d):
    v=lower_center_full(d)
    mean=v.mean(axis=0,dtype=np.float64)
    std=v.std(axis=0,ddof=0,dtype=np.float64)
    hard(mean.shape==std.shape==(C,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(), 'Invalid fitted scale')
    return mean,std

def scale_checks(train,mean,std,device):
    v=lower_center_full(train)
    z=(v-mean)/std
    em=float(np.max(np.abs(z.mean(0)))); es=float(np.max(np.abs(z.std(0,ddof=0)-1)))
    hard(em<=1e-6 and es<=1e-6,'TRAIN centering/scaling check failed')
    print(f'W9_E5_CHECK2_PASS max_abs_mean={em:.12g} max_abs_sd_minus_1={es:.12g}',flush=True)
    f=make_features(mean,std,device)
    x=np.asarray(train[:5],np.float32); k=np.ones_like(x)
    t=torch.tensor(x,device=device); m=torch.tensor(k,device=device)
    actual=f(t,m).cpu().numpy(); ref=numpy_reference(x,k,mean,std)
    err=float(np.max(np.abs(actual-ref))); hard(err<=1e-4,'NumPy/Torch feature parity failed')
    print(f'W9_E5_CHECK3_PASS rows=5 max_abs={err:.12g}',flush=True)
    # A partial mask with an even valid count; test removed-value independence and NumPy parity.
    k[:,[0,5,17,79]]=0.; m=torch.tensor(k,device=device)
    changed=x.copy(); changed[k==0]=12345.
    before=f(t,m); after=f(torch.tensor(changed,device=device),m)
    hard(torch.equal(before,after), 'Masked channel changes features')
    partial=float(np.max(np.abs(before.cpu().numpy()-numpy_reference(x,k,mean,std))))
    hard(partial<=1e-4, 'Masked NumPy/Torch feature parity failed')
    print(f'W9_E5_CHECK4_PASS removed_value_max_abs=0 partial_mask_max_abs={partial:.12g}',flush=True)
    return {'train_mean_max_abs':em,'train_sd_max_abs_error':es,'numpy_full_mask_max_abs':err,'removed_channel_max_abs':0.,'numpy_partial_mask_max_abs':partial,'device':str(device)}

def load_scale(data_sha):
    plan_ok()
    meta=read_json(SCALE/'scale.json'); scale_sha=sha(SCALE/'voltage_scale.npz')
    hard(meta['status']=='COMPLETE' and meta['scale_sha256']==scale_sha and meta['data_sha256']==data_sha, 'Scale identity mismatch')
    hard(meta['script_sha256']==sha(ROOT/'03_scripts/69_w9_net16_vs_train.py'), 'Scale fitter script changed')
    hard(meta['frozen_sources']==SOURCE_SHA, 'Scale source identity mismatch')
    with np.load(SCALE/'voltage_scale.npz',allow_pickle=False) as a:
        hard(set(a.files)=={'mean','std','ddof','clip','n_train'}, 'Scale keys mismatch')
        mean,std=a['mean'],a['std']
        hard(int(a['ddof'])==DDOF and float(a['clip'])==CLIP and int(a['n_train'])==NTR, 'Scale config mismatch')
    hard(mean.shape==std.shape==(C,) and mean.dtype==std.dtype==np.float64 and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),'Invalid scale arrays')
    print(f'W9_E5_CHECK1_PASS C={C} ddof={DDOF} clip={CLIP} scale_sha256={scale_sha}',flush=True)
    return mean,std,scale_sha

def self_test():
    rng=np.random.default_rng(921)
    d=rng.normal(size=(30,C)).astype(np.float32)
    # Verify LOWER median, not the arithmetic mean of the central two values.
    a=np.arange(C,dtype=np.float32)[None,:]
    hard(lower_center_full(a)[0,0]==-103.,'Lower median regression')
    mean,std=fit_values(d)
    scale_checks(d,mean,std,'cpu')
    print('W9_E5_SCALE_SELF_TEST_PASS (synthetic CPU only)',flush=True)

# Additional E5 diagnostics; these do not alter the E3 reconstruction or primary bootstrap.
import pandas as pd
from scipy.stats import spearmanr
from scipy.ndimage import map_coordinates

OLD_RUNS=('EAG_W9_real02','EAG_W9_open16_final','EAG_W9_own_tank','EAG_W9_net16_eval')

def snapshot_old():
    files={}
    for name in OLD_RUNS:
        folder=RUN/name
        hard(folder.is_dir(),'Missing frozen run: '+name)
        for p in sorted(folder.rglob('*')):
            hard(not p.is_symlink(),'Unexpected symlink: '+str(p))
            if p.is_file(): files[p.relative_to(ROOT).as_posix()]=sha(p)
    hard(files,'Empty old-run snapshot')
    return files

def input_stats(label,d,k,mean,std,scale_sha):
    # Match actual runtime float32 feature precision, with the same frozen scale.
    d=np.asarray(d,dtype=np.float32); k=np.asarray(k,dtype=bool)
    mean=np.asarray(mean,dtype=np.float32); std=np.asarray(std,dtype=np.float32)
    hard(d.shape==k.shape and d.ndim==2 and d.shape[1]==C,'Input diagnostic shape')
    hard(k.any(1).all() and np.isfinite(d[k]).all(),'Invalid valid channels in '+label)
    vals=[]
    for row,mask in zip(d,k):
        valid=np.sort(row[mask]); md=valid[(len(valid)-1)//2]
        vals.append((row[mask]-md-mean[mask])/std[mask])
    raw=np.concatenate(vals); hard(np.isfinite(raw).all(),'Nonfinite diagnostic')
    out={'tank':label,'n_frames':len(d),'n_valid_channels':int(k.sum()),'mean_abs_z':float(np.abs(np.clip(raw,-CLIP,CLIP)).mean(dtype=np.float64)),'mean_abs_z_before_clipping':float(np.abs(raw).mean(dtype=np.float64)),'max_abs_z_before_clipping':float(np.abs(raw).max()),'clipped_fraction':float((np.abs(raw)>CLIP).mean()),'scale_sha256':scale_sha}
    print('W9_E5_INPUT_CHECK '+json.dumps(out),flush=True)
    return out

def load_network_records(scale_sha,data_sha):
    records={}; statuses={}
    for s in SEEDS:
        folder=RUN/f'EAG_W9_net16_vs_s{s}'; st=read_json(folder/'status.json'); rec=read_json(folder/'scale_used.json')
        hard(st['status']==rec['status']=='COMPLETE' and st['seed']==rec['seed']==s and st['epochs']==rec['epochs']==60,'Network incomplete: '+str(s))
        hard(st['script_sha256']==rec['training_source_sha256']==SOURCE_SHA['64_w9_net16_train.py'],'Network source identity')
        hard(rec['script_sha256']==sha(ROOT/'03_scripts/69_w9_net16_vs_train.py') and rec['scale_sha256']==scale_sha and rec['data_sha256']==data_sha,'Network scale identity')
        hard(sha(folder/'best.pt')==st['best_sha256']==rec['best_sha256'] and sha(folder/'history.csv')==rec['history_sha256'] and sha(folder/'status.json')==rec['status_sha256'],'Network file SHA')
        hard(registry_count(folder.name)==1,'Network registry missing or duplicate')
        records[s]=rec; statuses[s]=st
    hard(len(records)==3,'Require all three networks before measured access')
    print('W9_E5_ALL_NETWORKS_COMPLETE seeds=42,43,44 one_scale_sha256='+scale_sha,flush=True)
    return records,statuses

def one_step_spearman(z,tank):
    # Existing one-step rows, original per-object rank correlation and case aggregation.
    # Own tank: source 52 uses nan_policy=omit and np.mean over objects.
    # Deng: source 61 uses default nan policy and np.nanmean over objects.
    # KIT4: same per-object/case estimator as the open-tank analysis in 61.
    b=z[z.family=='block']; out={}
    for k in (1,2,3,4):
        q=b[b.k==k]
        per_obj=q.groupby(['case','object']).apply(lambda t:spearmanr(t.var_ratio,t.delta_mm,nan_policy='omit' if tank=='own' else 'propagate')[0],include_groups=False)
        out[f'k={k} Spearman']=per_obj.groupby('case').agg(lambda a:np.mean(a.to_numpy()) if tank=='own' else np.nanmean(a.to_numpy()))
    return out

def paired_metrics(z):
    # Same pooling over masks, objects and seeds per case as E3 stats().
    f=z[z.family=='full'].groupby('case').error_mm.mean(); q={'full error mm':f}
    b=z[z.family=='block']
    for k in (1,2,3,4):
        u=b[b.k==k]; q[f'k={k} near minus far']=u[u.steps<=1].groupby('case').delta_mm.mean()-u[u.steps>=4].groupby('case').delta_mm.mean()
    return q

def compare_old(new,old,tanks):
    # Match complete row coverage, including repeated mask rows in original order.
    # The E3 CSV has no lost-electrode ID; steps and variance ratio preserve the original row ordering.
    keys=['tank','case','seed','object','family','k']
    hard(len(new)==len(old),'E5/E3 row count mismatch')
    hard(new[keys].reset_index(drop=True).equals(old[keys].reset_index(drop=True)),'E5/E3 row identity or order mismatch')
    for key in ('steps','var_ratio'):
        hard(np.allclose(new[key],old[key],rtol=1e-12,atol=1e-12,equal_nan=True),'E5/E3 mask metadata mismatch: '+key)
    hard(set(new.tank)==set(old.tank)==set(tanks),'Tank coverage mismatch')
    rng_pair=np.random.default_rng(20261214); rows=[]; details=[]
    for tk,ids0 in tanks.items():
        ids=list(map(str,ids0)); a=new[new.tank==tk]; b=old[old.tank==tk]
        hard(set(a.case)==set(b.case)==set(ids),'Case coverage mismatch: '+tk)
        hard(set(a.seed)==set(b.seed)==set(SEEDS),'Seed coverage mismatch: '+tk)
        for s in SEEDS:
            hard(set(a[a.seed==s].case)==set(ids),'Missing per-seed case: '+tk)
        x,y=paired_metrics(a),paired_metrics(b)
        # Each bootstrap index represents a case, never an object or a seed.
        B=rng_pair.integers(0,len(ids),(10000,len(ids)))
        for nm in x:
            xv=x[nm].reindex(ids).to_numpy(float); yv=y[nm].reindex(ids).to_numpy(float)
            v=xv-yv; good=np.isfinite(v)
            hard(good.any(),'No paired finite cases: '+tk+' '+nm)
            boot=np.nanmean(np.where(good,v,np.nan)[B],axis=1)
            hard(np.isfinite(boot).all(),'Empty bootstrap replicate: '+tk+' '+nm)
            lo,hi=np.percentile(boot,[2.5,97.5]); row={'tank':tk,'quantity':nm,'E5_mean_paired':float(xv[good].mean()),'E3_mean_paired':float(yv[good].mean()),'new_minus_old':float(v[good].mean()),'lo95':float(lo),'hi95':float(hi),'n_cases':len(ids),'n_paired_finite':int(good.sum()),'n_bootstrap':10000,'bootstrap_seed':20261214}
            rows.append(row); print('W9_E5_PAIRED '+json.dumps(row),flush=True)
            details.extend({'tank':tk,'case':c,'quantity':nm,'E5':float(xi),'E3':float(yi),'new_minus_old':float(vi)} for c,xi,yi,vi in zip(ids,xv,yv,v))
    return pd.DataFrame(rows),pd.DataFrame(details)

def eval_self_test():
    self_test()
    rows=[]
    for c in ['01','02']:
        for s in SEEDS:
            rows.append(('toy',c,s,0,'full',0,np.nan,1.,1.,0.,False))
            for k in (1,2,3,4):
                rows.extend([('toy',c,s,0,'block',k,0.,2.,2.,1.,False),('toy',c,s,0,'block',k,5.,1.1,1.,0.,False)])
    old=pd.DataFrame(rows,columns='tank,case,seed,object,family,k,steps,var_ratio,error_mm,delta_mm,missed'.split(',')); new=old.copy()
    new['error_mm']+=.25; new.loc[new.steps==0,'delta_mm']+=.5
    table,_=compare_old(new,old,{'toy':['01','02']})
    hard(np.allclose(table.new_minus_old,[.25,.5,.5,.5,.5]),'Paired regression failure')
    a=np.arange(C,dtype=float)[None,:]; z=input_stats('toy',a,np.ones_like(a,bool),np.zeros(C),np.ones(C),'synthetic')
    hard(z['max_abs_z_before_clipping']==104. and z['n_valid_channels']==208,'Input diagnostic regression')
    print('W9_E5_EVAL_SELF_TEST_PASS (synthetic CPU only)',flush=True)

if __name__!='__main__':
    raise RuntimeError('Run script 70 as a command')
if sys.argv[1:]==['--self-test']:
    eval_self_test(); raise SystemExit(0)
hard(sys.argv[1:]==[], 'Usage: 70_w9_net16_vs_eval.py [--self-test]')
verify_sources(); data_sha=verify_data(); hard(torch.cuda.is_available(),'CUDA required')
E5_OUT=RUN/'EAG_W9_net16_vs_eval'; hard(not E5_OUT.exists(),'Output exists: '+str(E5_OUT)); registry_ready(E5_OUT.name)
mean,std,scale_sha=load_scale(data_sha)
records,st8=load_network_records(scale_sha,data_sha)
n=import_train(); n.features=make_features(mean,std,'cuda')
d=load_d(); checks=scale_checks(d[:NTR],mean,std,'cuda')
input_rows=[input_stats('validation',d[NTR:],np.ones((NVA,C),bool),mean,std,scale_sha)]; del d
# No measured file has been opened above. Hash old outputs only after all three networks pass.
old_before=snapshot_old(); print(f'W9_E5_OLD_RUNS_BEFORE files={len(old_before)}',flush=True)
E5_OUT.mkdir(); OUT=E5_OUT
write_json(E5_OUT/'old_runs_before_sha256.json',old_before)
try:
    exec(compile(H.with_name('61_w9_real02.py').read_text(encoding='utf-8').split("SETS={")[0],'61_head','exec'))   # loader, Obj, masks, variance, noref, D0
    OUT=ROOT/'04_runs/EAG_W9_net16_vs_eval'; hard(OUT==E5_OUT and OUT.name=='EAG_W9_net16_vs_eval','OUT reset failed'); assert OUT.name=='EAG_W9_net16_vs_eval'   # the executed head of script 61 sets its own OUT
    n.features=make_features(mean,std,'cuda')
    print('W9_E5_OUT_RESET_PASS '+str(OUT),flush=True)
    own=np.load(RUN/'EAG_W9_own_tank/images.npz'); one=pd.read_csv(RUN/'EAG_W9_own_tank/errors.csv')
    TK={}
    D={str(a):(d,o) for a,d,o in zip(own['names'],own['data'],own['ok'])}; objs={a:[(np.array([x,y]),(PX[:,0]<0)==(x<0) if len(z)>1 else np.ones(len(PX),bool),-1. if mt=='PK' else 1.) for x,y,mt in z] for a in D for z in [m.meta(a)[1]]}; TK['own']=(80.,D,objs)
    def open_tank(C,rad,reg):
        dat={}; ob={}
        for c,a,b,gt,mt in C: a,b=a[order],b[order]; good=(np.abs(a)>0)&(b/a>0); dat[c]=(np.where(good,np.log(np.where(good,b/a,1.)),0.),good); O=Obj([T(p,*reg) for p in comps(gt)],im.image(*dat[c])); ob[c]=[(c0,nr,sg) for c0,nr,sg,_ in O.o]
        return rad,dat,ob
    r1=json.load(open(RUN/'EAG_W9_open16_final/info.json'))['info']['REAL01']['registration_best3_mm'][0][1:]; r2=json.load(open(RUN/'EAG_W9_real02/info.json'))['info']['B without vh']['registration_best3_mm'][0][1:]
    TK['KIT4']=open_tank([(c,vi,vh,gt,mt) for c,vh,vi,gt,mt in load('REAL01')],140.,r1); TK['Deng']=open_tank(noref(D0),105.,r2)
    hard(set(TK)=={'own','KIT4','Deng'} and len(TK['own'][1])==56 and set(TK['KIT4'][1])==set(range(1,23)) and set(TK['Deng'][1])==set(range(1,80)),'Unexpected tank/case coverage')
    for tank,(rad,dat,ob) in TK.items():
        input_rows.append(input_stats(tank,np.stack([d for d,ok in dat.values()]),np.stack([ok for d,ok in dat.values()]),mean,std,scale_sha))
    hard(len(input_rows)==4 and {r['scale_sha256'] for r in input_rows}=={scale_sha},'Diagnostic scale mismatch')
    pd.DataFrame(input_rows).to_csv(OUT/'input_check.csv',index=False)
    nets=[]
    for s in SEEDS: w=n.Net().cuda().eval(); w.load_state_dict(torch.load(RUN/f'EAG_W9_net16_vs_s{s}/best.pt',weights_only=True)['model']); nets.append(w)
    XI=((PX[:,1]+R)/(2*R)*64-.5,(PX[:,0]+R)/(2*R)*64-.5); KP=np.array([full]+[q[3] for q in MK])
    def loc(img,o):
        c,reg,sg=o; v=np.where(reg,sg*img,-np.inf); pk=v.max(); miss=pk<=0; q=reg if miss else v>=.5*pk; w=np.ones(q.sum()) if miss else v[q]; return np.hypot(*((PX[q]*w[:,None]).sum(0)/w.sum()-c)),miss
    rows=[]; gal={}
    for tk,(rad,dat,ob) in TK.items():
        mm=rad/R
        for c,(d,ok) in dat.items():
            K=KP&ok; x=n.features(torch.tensor(np.where(np.isfinite(d),d,0.)*K,dtype=torch.float32).cuda(),torch.tensor(K,dtype=torch.float32).cuda())
            for s,w in zip(SEEDS,nets):
                with torch.inference_mode(): p=torch.softmax(w(x),1).cpu().numpy().astype(float)
                A=np.array([map_coordinates(z,XI,order=1,mode='nearest') for z in p[:,1]-p[:,2]]); gal[f'{tk}|{c}|{s}']=A[0].astype(np.float32)
                for j,o in enumerate(ob[c]):
                    e0,m0=loc(A[0],o); rows.append((tk,c,s,j,'full',0,np.nan,1.,e0*mm,0.,m0))
                    for a,(fa,k,e,_) in enumerate(MK): e1,m1=loc(A[a+1],o); rows.append((tk,c,s,j,fa,k,m.steps(e,*o[0]),VM[a][np.hypot(*(PX-o[0]).T)<=1].mean()/vf[np.hypot(*(PX-o[0]).T)<=1].mean(),e1*mm,(e1-e0)*mm,m1))
    A=pd.DataFrame(rows,columns='tank,case,seed,object,family,k,steps,var_ratio,error_mm,delta_mm,missed'.split(',')); A['case']=A.case.astype(str); A.to_csv(OUT/'errors.csv',index=False); np.savez_compressed(OUT/'images_full.npz',px=PX,**gal)
    # one-step results already on file
    o1=one.rename(columns={'sheet':'case','steps_to_lost':'steps','delta_error_mm':'delta_mm','local_variance_ratio':'var_ratio'}).assign(tank='own'); o2=pd.read_csv(RUN/'EAG_W9_open16_final/errors.csv').assign(tank='KIT4'); o3=pd.read_csv(RUN/'EAG_W9_real02/errors.csv').query("dataset=='B without vh'").assign(tank='Deng'); O_with_var=pd.concat([o1,o2,o3])[['tank','case','object','family','k','steps','var_ratio','error_mm','delta_mm']]; O_with_var['case']=O_with_var.case.astype(str); O=O_with_var.drop(columns='var_ratio')
    res=[]; rng=np.random.default_rng(20261214)
    def stats(Z,by):
        """case-level values of every quantity"""
        f=Z[Z.family=='full'].groupby(by).error_mm.mean(); q={'full error mm':f}; b=Z[Z.family=='block'].copy(); b['steps']=b.steps.astype(float)
        for k in (1,2,3,4):
            u=b[b.k==k]; a=u[u.steps<=1].groupby(by).delta_mm.mean(); z=u[u.steps>=4].groupby(by).delta_mm.mean(); q[f'k={k} near']=a; q[f'k={k} far']=z; q[f'k={k} near minus far']=a-z
            if 'var_ratio' in u: q[f'k={k} Spearman']=u.groupby(['case','seed','object']).apply(lambda t:spearmanr(t.var_ratio,t.delta_mm)[0],include_groups=False).groupby('case').mean()
        q['k=4 block minus spread']=b[b.k==4].groupby(by).delta_mm.mean()-Z[(Z.family=='spread')&(Z.k==4)].groupby(by).delta_mm.mean(); return q
    for tk in TK:
        ids=list(map(str,TK[tk][1])); B=rng.integers(0,len(ids),(10000,len(ids))); N_=stats(A[A.tank==tk],'case'); S_=stats(O[O.tank==tk],'case'); P_={s:stats(A[(A.tank==tk)&(A.seed==s)],'case') for s in SEEDS}
        S_.update(one_step_spearman(O_with_var[O_with_var.tank==tk],tk))
        def add(kind,nm,v):
            # E3 case bootstrap unchanged. One-step seed columns repeat the deterministic comparator.
            v=v.reindex(ids).values.astype(float); bs=np.nanmean(v[B],1); lo,hi=np.percentile(bs,[2.5,97.5])
            if kind=='network': sd=[np.nanmean(P_[s][nm]) for s in SEEDS]
            elif kind=='one-step': sd=[np.nanmean(v)]*3
            else: sd=[np.nanmean((P_[s][nm]-S_[nm]).reindex(ids)) for s in SEEDS]
            res.append((tk,kind,nm,np.nanmean(v),lo,hi,len(ids),*sd)); return f'{np.nanmean(v):7.2f} [{lo:.2f}, {hi:.2f}]'
        for nm in N_: print(f'{tk:5s}{nm:24s} net',add('network',nm,N_[nm]),*(('| one-step',add('one-step',nm,S_[nm]),'| net-one',add('network minus one-step',nm,N_[nm]-S_[nm])) if nm in S_ else ()))
        z=A[A.tank==tk]; print(tk,'missed (no signal of the expected sign): full',z[z.family=='full'].missed.mean().round(3),'loss',z[z.family!='full'].missed.mean().round(3))
    pd.DataFrame(res,columns='tank,method,quantity,mean,lo95,hi95,n_cases,s42,s43,s44'.split(',')).to_csv(OUT/'summary.csv',index=False)

    hard(len(res)==3*3*18,'Primary table coverage mismatch')
    hard(all(np.isfinite(row[3:6]).all() for row in res),'Nonfinite primary aggregate or CI')
    paired,detail=compare_old(A,pd.read_csv(RUN/'EAG_W9_net16_eval/errors.csv',dtype={'case':str}),{tk:list(TK[tk][1]) for tk in TK})
    hard(len(paired)==15,'Paired table coverage')
    paired.to_csv(E5_OUT/'new_minus_old.csv',index=False); detail.to_csv(E5_OUT/'new_minus_old_per_case.csv',index=False)
    pd.DataFrame([records[s] for s in SEEDS]).to_csv(E5_OUT/'training_summary.csv',index=False)
    print(pd.DataFrame([records[s] for s in SEEDS])[['seed','best_epoch','best_val_loss','dice_conductive','dice_resistive']].to_string(index=False),flush=True)
    hard(load_scale(verify_data())[2]==scale_sha,'Scale/data changed during evaluation'); verify_sources()
    hard(load_network_records(scale_sha,data_sha)[0]==records,'Network records changed')
finally:
    old_after=snapshot_old()
    write_json(E5_OUT/'old_runs_after_sha256.json',old_after)
    diffs=sorted(k for k in set(old_before)|set(old_after) if old_before.get(k)!=old_after.get(k))
    print(f'W9_E5_CHECK5_{"FAIL" if diffs else "PASS"} files={len(old_after)} mismatches={len(diffs)}',flush=True)
    hard(not diffs,'Frozen output changed: '+str(diffs[:20]))

output_hashes={p.name:sha(p) for p in E5_OUT.iterdir() if p.is_file()}
write_json(E5_OUT/'provenance.json',{'status':'COMPLETE','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':sha(H),'frozen_sources':SOURCE_SHA,'data_sha256':data_sha,'scale_sha256':scale_sha,'networks':st8,'scale_used':records,'checks':checks,'old_runs_unchanged':True,'old_runs_files':len(old_before),'REAL01_cases':list(range(1,23)),'paired_bootstrap_seed':20261214,'paired_bootstrap_replicates':10000,'one_step_seed_columns':'Repeated deterministic comparator, not independent seeds','one_step_spearman':'Per-object Spearman then case aggregation; own source 52; open tanks source 61 estimator','input_diagnostics':'mean_abs_z after clip; mean and max before clip also reported; valid channels only','output_sha256':output_hashes})
append_registry(E5_OUT.name,'W9 E5 voltage-scaled networks on three tanks (post hoc)','provenance.json','42, 43, 44; bootstrap 20261214',H)
print('W9_E5_EVAL_COMPLETE tanks=3 paired_rows=15 old_runs_unchanged=YES scale_sha256='+scale_sha,flush=True)
