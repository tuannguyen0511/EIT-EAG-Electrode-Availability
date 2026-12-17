"""W9 E5: train-only voltage scale and original E3 training with replaced features."""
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

def fit():
    verify_sources(); data_sha=verify_data()
    hard(not SCALE.exists(),'Output exists: '+str(SCALE))
    for seed in SEEDS:
        hard(not (RUN/f'EAG_W9_net16_vs_s{seed}').exists(),'Training output already exists')
    hard(not (RUN/'EAG_W9_net16_vs_eval').exists(),'Evaluation output already exists')
    registry_ready(SCALE.name)
    hard(torch.cuda.is_available(),'CUDA required')
    append_plan()
    d=load_d()[:NTR]
    mean,std=fit_values(d)
    checks=scale_checks(d,mean,std,'cuda')
    SCALE.mkdir()
    np.savez(SCALE/'voltage_scale.npz',mean=mean,std=std,ddof=np.int64(DDOF),clip=np.float64(CLIP),n_train=np.int64(NTR))
    scale_sha=sha(SCALE/'voltage_scale.npz')
    hard(verify_data()==data_sha,'Simulation data changed during fit'); verify_sources(); plan_ok()
    write_json(SCALE/'scale.json',{'status':'COMPLETE','scale_sha256':scale_sha,'data_sha256':data_sha,'script_sha256':sha(H),'frozen_sources':SOURCE_SHA,'C':C,'ddof':DDOF,'clip':CLIP,'n_train':NTR,'fit_rows':'0:50000 (exclusive upper bound)','prereg_sha256':sha(PLAN),'checks':checks})
    load_scale(data_sha)
    append_registry(SCALE.name,'W9 E5 train-only voltage scale (post hoc)','scale.json','N/A',H)
    print('W9_E5_FIT_COMPLETE scale_sha256='+scale_sha,flush=True)

def train(seed):
    hard(seed in SEEDS,'Only seeds 42,43,44 authorized')
    verify_sources(); data_sha=verify_data()
    out=RUN/f'EAG_W9_net16_vs_s{seed}'
    hard(not out.exists(),'Output exists: '+str(out)); registry_ready(out.name)
    hard(torch.cuda.is_available(),'CUDA required')
    mean,std,scale_sha=load_scale(data_sha)
    hard(registry_count(SCALE.name)==1,'Scale run registry missing or duplicate')
    mod=import_train(); mod.features=make_features(mean,std,'cuda')
    # E3 training code creates the new directory exclusively and uses mod.features at runtime.
    mod.train(seed,60,f'vs_s{seed}')
    st=read_json(out/'status.json')
    hard(st['status']=='COMPLETE' and st['seed']==seed and st['epochs']==60 and st['script_sha256']==SOURCE_SHA['64_w9_net16_train.py'],'Training status mismatch')
    hard(sha(out/'best.pt')==st['best_sha256'],'Best checkpoint SHA mismatch')
    h=np.genfromtxt(out/'history.csv',delimiter=',',names=True)
    hard(h.shape==(60,) and np.array_equal(h['epoch'],np.arange(1,61)) and np.isfinite(h['val_loss']).all(),'Training history incomplete')
    b=h[int(np.argmin(h['val_loss']))]
    hard(float(b['val_loss'])==float(st['best_val']),'Best validation loss mismatch')
    hard(np.isfinite([b['dice_conductive'],b['dice_resistive']]).all(),'Nonfinite best-epoch Dice')
    hard(load_scale(verify_data())[2]==scale_sha,'Scale/data changed during training'); verify_sources()
    rec={'status':'COMPLETE','seed':seed,'epochs':60,'scale_sha256':scale_sha,'data_sha256':data_sha,'script_sha256':sha(H),'training_source_sha256':SOURCE_SHA['64_w9_net16_train.py'],'best_sha256':st['best_sha256'],'history_sha256':sha(out/'history.csv'),'status_sha256':sha(out/'status.json'),'best_epoch':int(b['epoch']),'best_val_loss':float(b['val_loss']),'dice_conductive':float(b['dice_conductive']),'dice_resistive':float(b['dice_resistive'])}
    write_json(out/'scale_used.json',rec)
    append_registry(out.name,'W9 E5 16-electrode network voltage-scaled (post hoc)','scale_used.json',seed,H)
    print('W9_E5_TRAIN_COMPLETE '+json.dumps(rec),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: self_test()
    elif sys.argv[1:]==['fit']: fit()
    elif len(sys.argv)==3 and sys.argv[1]=='train': train(int(sys.argv[2]))
    else: raise SystemExit('Usage: 69_w9_net16_vs_train.py fit | train <42|43|44> | --self-test')
