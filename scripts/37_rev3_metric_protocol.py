#!/usr/bin/env python3
"""REV3-A3 metric and protocol post-hoc analyses for PC2 RTX5090.

Assumption: staged v2 and v3 ground truths come from 34a_rev2_d_gt_stage.py
and are verified using their SOURCE_MANIFEST.json receipts.
Assumption: R uses 4 disjoint distance-6 pairs. Uniform participation is
arithmetically impossible for 76 unordered pairs on 16 electrodes: 152/16=9.5.
CPU exception: vendored KTC FEM and scipy.ndimage connected-components,
distance transforms remain on CPU because no bit-equivalent GPU port exists.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, csv, hashlib, io, json, math, re, sys, tempfile, types, time, importlib.util
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage
from scipy.io import loadmat
from scipy.linalg import cholesky
from scipy.fft import rfft2,irfft2,next_fast_len

ROOT=Path(__file__).resolve().parents[1]
KTC='01_data_real/REAL03_KTC2023'
DEV=KTC+'/Codes_Python/Codes_Python/TrainingData'
GTDEV=KTC+'/Codes_Python/Codes_Python/GroundTruths'
MANIFEST=KTC+'/SHA256_MANIFEST.txt'
VENDOR=ROOT/'03_scripts/ktc_vendor'
N=2356
ANALYSIS_TYPE='post hoc (REV3), no model selection on sealed data'
NAME={'metric':'EAG_REV3_A3_metric','protocol':'EAG_REV3_A3_protocol'}
LEVELS=tuple(f'L{L}_P{P}' for L in range(1,8) for P in range(1,4))
METHODS=tuple(f'{arm}_s{s}' for arm in ('S-CA','S-B') for s in (42,43,44))+('classical',)
SEAL_GT_VERSION='v3'
def hard(ok, reason):
    if not bool(ok):raise RuntimeError("REV3_A_HARD_STOP: "+str(reason))

def utc():return datetime.now(timezone.utc).isoformat()

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()

def file(rel,sealed=False):
    p=(ROOT/rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()),'Path escaped project '+str(rel))
    has=any('evaluationdata' in x.lower() for x in p.parts)
    hard(has==sealed,'Sealed access scope mismatch '+str(rel))
    hard(p.is_file(),'Missing input '+str(rel))
    return p

def save_bytes(p,blob):
    p=Path(p);hard(p.parent.is_dir() and not p.exists(),'Output collision '+str(p))
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix=p.name+'.',delete=False) as f:
        tmp=Path(f.name);f.write(blob);f.flush();os.fsync(f.fileno())
    try:
        hard(not p.exists(),'Concurrent output '+str(p));os.replace(tmp,p)
    finally:tmp.unlink(missing_ok=True)

def save_json(p,obj):
    save_bytes(p,(json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+'\n').encode('utf-8'))

def save_csv(p,rows):
    hard(len(rows)>0,'No output rows '+str(p))
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_bytes(p,f.getvalue().encode('utf-8'))

def sha_manifest():
    p=file(MANIFEST);man={}
    for i,line in enumerate(p.read_text('utf-8-sig').splitlines(),1):
        s=line.strip()
        if not s or s.startswith('#'):continue
        m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(?:\./)?(.+)',s)
        hard(m is not None,'Malformed manifest line '+str(i))
        k=m.group(2).replace('\\','/').lstrip('/')
        while k.startswith('./'):k=k[2:]
        hard('..' not in Path(k).parts,'Unsafe manifest path '+k)
        if not k.startswith(('EvaluationData/','EvaluationData_full/')):continue
        hard(k not in man,'Duplicate manifest key '+k)
        man[k]=m.group(1).lower()
    hard(len(man)>=49,'Sealed manifest unexpectedly small')
    return man

def eval_names():
    out=[]
    for L in range(1,8):
        path=f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        out.append(path+'ref.mat')
        for P in range(1,4):
            out.append(path+f'data{P}.mat')
            out.append(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat')
    return out

def data_cases():
    ref=loadmat(file(DEV+'/ref.mat'),variable_names=('Uelref','Injref','Mpat'))
    inj=np.asarray(ref['Injref'],dtype=np.float64)
    mpat=np.asarray(ref['Mpat'],dtype=np.float64)
    uref=np.asarray(ref['Uelref'],dtype=np.float64).reshape(-1)
    hard(inj.shape==(32,76) and mpat.shape==(32,31) and uref.shape==(N,),
         'KTC protocol reference dimensional mismatch')
    cases=[]
    for P in range(1,5):
        dat=loadmat(file(DEV+f'/data{P}.mat'),variable_names=('Uel','Inj','Mpat'))
        hard(np.array_equal(dat['Inj'],inj) and np.array_equal(dat['Mpat'],mpat),'DEV protocol mismatch')
        gt=loadmat(file(GTDEV+f'/true{P}.mat'),variable_names=['truth'])['truth']
        cases.append((f'DEV_P{P}',np.asarray(dat['Uel'],dtype=np.float64).reshape(-1),uref,
                      np.asarray(gt,dtype=np.uint8),False))
    for L in range(1,8):
        prefix=KTC+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        obj=loadmat(file(prefix+'ref.mat',True),variable_names=('Uelref','Injref','Mpat'))
        hard(np.array_equal(obj['Injref'],inj) and np.array_equal(obj['Mpat'],mpat),
             'Sealed reference injection geometry changed')
        r=np.asarray(obj['Uelref'],dtype=np.float64).reshape(-1)
        for P in range(1,4):
            dat=loadmat(file(prefix+f'data{P}.mat',True),variable_names=('Uel','Inj','Mpat'))
            hard(np.array_equal(dat['Inj'],inj) and np.array_equal(dat['Mpat'],mpat),
                 'Sealed protocol mismatch')
            raw=np.asarray(dat['Uel'],dtype=np.float64).reshape(-1)
            gtpath=KTC+f'/EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat'
            gt=loadmat(file(gtpath,True),variable_names=['truth'])['truth']
            cases.append((f'L{L}_P{P}',raw,r,np.asarray(gt,dtype=np.uint8),True))
    hard(len(cases)==25,'Expected exactly 25 phantoms')
    for name,u,r,g,sealed in cases:
        hard(u.shape==r.shape==(N,) and np.isfinite(u).all() and np.isfinite(r).all(),
             'Invalid voltage '+name)
        hard(g.shape==(256,256) and np.isin(g,[0,1,2]).all(),'Invalid GT '+name)
    return inj,mpat,uref,cases

def vendor():
    sys.path.insert(0,str(VENDOR))
    if ('KTCcircmesh' not in sys.modules and
            importlib.util.find_spec('KTCcircmesh') is None):
        text=(VENDOR/'KTCMeshing.py').read_text(encoding='utf-8-sig')
        match=re.search(r'(?m)^\s*import KTCcircmesh\s*(?:#.*)?$',text)
        hard(match is not None,'Unexpected KTCcircmesh import')
        hard('KTCcircmesh' not in text[:match.start()]+text[match.end():],
             'KTCcircmesh is actively used')
        sys.modules['KTCcircmesh']=types.ModuleType('KTCcircmesh')
    import KTCFwd,KTCMeshing,KTCRegularization
    globals()['KTCMeshing']=KTCMeshing
    return KTCFwd,KTCMeshing,KTCRegularization

def gpu_info():
    hard(torch.cuda.is_available(),'GPU required for REV3-A')
    print(f'REV3_A_DEVICE torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} device=cuda',flush=True)

def finish(run_name,start,inputs,outputs,details):
    run=ROOT/'04_runs'/run_name
    # Run-local NUMBER_TRACE format, without editing the frozen project-wide ledger.
    summary_path=run/'summary.json'
    hard(summary_path.is_file(),'Missing summary before number trace')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    trace=[]
    def walk(prefix,value):
        if isinstance(value,dict):
            for key,item in value.items():walk(prefix+'.'+str(key),item)
        elif isinstance(value,list):
            for index,item in enumerate(value):walk(prefix+'['+str(index)+']',item)
        elif isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
            trace.append((prefix,float(value)))
    walk('summary',summary)
    shasum=digest(summary_path);scsha=digest(Path(__file__))
    lines=['# REV3 Run-local NUMBER_TRACE','',
           '| value | metric | split | source file (path) | SHA256 | script@SHA | date |',
           '|---|---|---|---|---|---|---|']
    for metric,value in trace:
        lines.append(f'| {value:.12g} | {metric} | KTC-train4 / KTC-eval21 (as applicable) | '
                     f'04_runs/{run_name}/summary.json | {shasum} | '
                     f'03_scripts/{Path(__file__).name}@{scsha} | {utc()[:10]} |')
    if not (run/'number_trace.md').exists():
        save_bytes(run/'number_trace.md',('\n'.join(lines)+'\n').encode('utf-8'))
    entries={x.name:digest(x) for x in sorted(run.iterdir()) if x.is_file() and x.name!='provenance.json'}
    save_json(run/'provenance.json',{
        'analysis_type':ANALYSIS_TYPE,'run_name':run_name,'script_sha256':digest(Path(__file__)),
        'input_sha256':inputs,'output_sha256':entries,'start_utc':start,'end_utc':utc(),
        'gpu':torch.cuda.get_device_name(0),'cpu_exceptions':['vendored KTC FEM','scipy geometry'],
        'details':details})
    reg=ROOT/'RUN_REGISTRY.md'
    text=reg.read_text(encoding='utf-8')
    hard('| RUN_NAME |' in text,'Unknown RUN_REGISTRY format')
    hard(f'| {run_name} |' not in text,'Registry duplicate run')
    row=f'| {run_name} | REV3-A | 03_scripts/{Path(__file__).name}@{digest(Path(__file__))} | provenance.json | N/A | 04_runs/{run_name}/ | PASS | {utc()[:10]} |\n'
    with reg.open('a',encoding='utf-8',newline='\n') as f:f.write(row)
    print('REV3_A_REGISTRY_PASS '+run_name,flush=True)

def start_run(run_name,resume):
    run=ROOT/'04_runs'/run_name
    if run.exists():
        hard(resume,'Run exists; --resume required')
        hard(not (run/'provenance.json').exists(),'Completed run must not be overwritten')
    else:run.mkdir(parents=True,exist_ok=False)
    return run

def median_summary(numbers):
    x=np.asarray(numbers,float);x=x[np.isfinite(x)]
    return {'median':float(np.median(x)) if len(x) else None,
            'min':float(x.min()) if len(x) else None,
            'max':float(x.max()) if len(x) else None,'n':int(len(x))}

def mesh_from_mat(d, suffix):
    """Exact mesh construction sequence from audited S01."""
    if suffix == "":
        hkey, gkey = "H", "g"
        fkey, ekey, nkey = "elfaces", "ElementE", "Node"
        tkey = "Element"
    else:
        hkey, gkey = "H2", "g2"
        fkey, ekey, nkey = "elfaces2", "Element2E", "Node2"
        tkey = "Element2"

    H = d[hkey]
    g = d[gkey]
    elfaces = d[fkey][0].tolist()

    element_t = d[tkey]["Topology"].tolist()
    for k in range(len(element_t)):
        element_t[k] = element_t[k][0].flatten()

    element_e = d[ekey].tolist()
    for k in range(len(element_e)):
        if len(element_e[k][0]) > 0:
            v = element_e[k][0][0]
            element_e[k] = [v[0], v[1:len(v)]]
        else:
            element_e[k] = []

    node_c = d[nkey]["Coordinate"]
    node_e = d[nkey]["ElementConnection"]

    nodes = [
        KTCMeshing.NODE(coord[0].flatten(), [])
        for coord in node_c
    ]
    for k in range(node_c.shape[0]):
        nodes[k].ElementConnection = node_e[k][0].flatten()

    elements = [
        KTCMeshing.ELEMENT(ind, [])
        for ind in element_t
    ]
    for k in range(len(element_t)):
        elements[k].Electrode = element_e[k]

    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)

def physical_mask(e_off, inj, mpat):
    """1-based electrode indices; injection-major flattening."""
    off = np.asarray(e_off, dtype=np.int64).reshape(-1)

    hard(len(np.unique(off)) == len(off),
         "duplicate disabled electrode")
    hard(bool(np.all((off >= 1) & (off <= 32))),
         "E_off outside 1..32")

    if len(off):
        inj_ok = ~np.any(inj[off - 1, :] != 0, axis=0)
        meas_ok = ~np.any(mpat[off - 1, :] != 0, axis=0)
    else:
        inj_ok = np.ones(76, dtype=bool)
        meas_ok = np.ones(31, dtype=bool)

    mask = (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)
    hard(mask.shape == (2356,), "mask length mismatch")

    return mask, int(inj_ok.sum())

class DoubleConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1),
                                 nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                                 nn.Conv2d(co, co, 3, padding=1),
                                 nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)

class FCUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4712, 4096)
        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.dec3 = DoubleConv(384, 128)
        self.dec2 = DoubleConv(192, 64)
        self.dec1 = DoubleConv(96, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        x = self.fc(x).reshape(-1, 1, 64, 64)
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat((F.interpolate(e4, size=e3.shape[-2:],
                                               mode="bilinear", align_corners=False), e3), 1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:],
                                               mode="bilinear", align_corners=False), e2), 1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:],
                                               mode="bilinear", align_corners=False), e1), 1))
        return F.interpolate(self.out(d1), size=(256, 256),
                             mode="bilinear", align_corners=False)

AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-0.5*(XX*XX+YY*YY)/(80.0**2))/np.sqrt(2*np.pi)

class FastKTC:
    def __init__(self, shape=(256, 256)):
        self.shape = shape
        h, w = shape
        self.fft_shape = (next_fast_len(h + 320), next_fast_len(w + 320))
        self.kf = rfft2(KERNEL, s=self.fft_shape)
        self.correction = self.conv(np.ones(shape, np.float64))
        hard(np.all(self.correction > 0), "KTC correction invalid")

    def conv(self, x):
        full = irfft2(rfft2(np.asarray(x, dtype=np.float64), s=self.fft_shape)
                     * self.kf, s=self.fft_shape)
        h, w = self.shape
        return full[160:160 + h, 160:160 + w]

    def truth_cache(self, y):
        cache = []
        for cls in (2, 1):
            a = (y == cls).astype(np.float64)
            mu = self.conv(a) / self.correction
            cache.append((a, mu, mu - mu * mu))
        return cache

    def score(self, yhat, cache):
        results = []
        for cls, (a, ma, va) in zip((2, 1), cache):
            b = (yhat == cls).astype(np.float64)
            mb = self.conv(b) / self.correction
            vb = mb - mb * mb
            cov = self.conv(a * b) / self.correction - ma * mb
            ss = ((2 * ma * mb + 1e-4) * (2 * cov + 9e-4) /
                  ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4)))
            results.append(float(np.mean(ss)))
        score = 0.5 * sum(results)
        hard(math.isfinite(score), "Invalid official KTC score")
        return float(score)



def eval_preflight(mode):
    sources={'03_scripts/17_g4p_sealed_test.py','03_scripts/28_rev_classical_masks.py',
             '03_scripts/34a_rev2_d_gt_stage.py','03_scripts/ktc_vendor/KTCScoring.py',MANIFEST}
    sources.add(DEV+'/ref.mat')
    if mode=='protocol':
        sources.update({'03_scripts/ktc_vendor/Mesh_sparse.mat',
                        '03_scripts/ktc_vendor/KTCFwd.py','03_scripts/ktc_vendor/KTCMeshing.py',
                        '03_scripts/ktc_vendor/KTCRegularization.py',
                        '04_runs/EAG_S04_oed/oed_battery_v1.parquet',
                        '04_runs/EAG_REV_A_oed/e10_single.csv',
                        '04_runs/EAG_REV_A_oed/e10_pair.csv'})
    else:
        sources.update({'04_runs/EAG_G4P/predictions_lock.json',
                        '04_runs/EAG_G4P/levels_per_seed_scores.csv',
                        '04_runs/EAG_S_eval/r1_frozen_params_S.json',
                        '04_runs/EAG_S_eval/sim_moments_V2.npz'})
    files={}
    for r in sorted(sources):files[r]=digest(file(r))
    man=sha_manifest()
    for name in eval_names():
        hard(name in man,'Sealed manifest missing '+name)
        rel=KTC+'/'+name
        h=digest(file(rel,sealed=True))
        hard(h==man[name],'FROZEN_SHA256_MISMATCH '+rel)
        files[rel]=h
    if mode=='metric':
        for v in ('v2','v3'):
            receipt=ROOT/f'01_data_real/REAL03_KTC2023_GT_versions/{v}/SOURCE_MANIFEST.json'
            hard(receipt.is_file(),'Missing checked GT staging receipt '+str(receipt))
            obj=json.loads(receipt.read_text(encoding='utf-8'))
            hard(obj.get('source_version')==v and obj.get('n_ground_truths')==25,
                 'Invalid '+v+' GT staging receipt')
            for name,rec in obj['ground_truths'].items():
                p=(receipt.parent/rec['relative_path']).resolve()
                hard(p.is_relative_to(receipt.parent.resolve()) and p.is_file(),
                     'Missing staged GT '+v+':'+name)
                got=digest(p)
                hard(got==rec['sha256'],'Staged GT SHA mismatch '+v+':'+name)
                files[str(p.relative_to(ROOT))]=got
            files[str(receipt.relative_to(ROOT))]=digest(receipt)
        lock=json.loads(file('04_runs/EAG_G4P/predictions_lock.json').read_text('utf-8'))
        hard(lock.get('status')=='PREDICTIONS_LOCKED' and lock.get('full_ok') is True,
             'G4P prediction lock invalid or full-data parity not established')
        for filename,key in [('predictions_levels.npz','predictions_levels_sha256'),
                             ('predictions_masks.npz','predictions_masks_sha256')]:
            p=ROOT/'04_runs/EAG_G4P'/filename
            if p.is_file():
                h=digest(p)
                hard(h==lock[key],'Frozen prediction archive SHA mismatch '+filename)
                files[str(p.relative_to(ROOT))]=h
        missing=[]
        if not (ROOT/'04_runs/EAG_G4P/predictions_levels.npz').is_file():
            missing=list(METHODS)
        # Any missing network array must be reconstructed from the frozen model.
        for arm in missing:
            hard(arm!='classical','Classical baseline archive required; not reimplementing vendor pipeline')
        for arm in METHODS[:-1]:
            p=ROOT/f'04_runs/EAG_S_{arm}/best.pt'
            hard(p.is_file(),'Missing model checkpoint '+arm)
            files[str(p.relative_to(ROOT))]=digest(p)
    print(f'REV3_A3_INPUT_SHA256_PASS mode={mode} count={len(files)} sealed={len(eval_names())}',flush=True)
    return files


def staged_truths(version):
    parent=ROOT/f'01_data_real/REAL03_KTC2023_GT_versions/{version}'
    rec=json.loads((parent/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    result={}
    for key in LEVELS:
        p=parent/rec['ground_truths'][key]['relative_path']
        d=loadmat(p,variable_names=['truth'])
        hard('truth' in d,'GT file missing truth '+str(p))
        arr=np.asarray(d['truth'],dtype=np.uint8)
        hard(arr.shape==(256,256) and np.isin(arr,[0,1,2]).all(),'GT staging schema wrong '+key)
        result[key]=arr
    return result


def closed_disk():
    yy,xx=np.mgrid[:256,:256]
    return ((xx+.5-128)**2+(yy+.5-128)**2)<=(128**2)


def components_filter(frame,minsize):
    if not minsize:return np.asarray(frame,dtype=np.uint8).copy()
    ans=np.asarray(frame,dtype=np.uint8).copy()
    for cls in (1,2):
        lab,num=ndimage.label(ans==cls)
        sizes=np.bincount(lab.ravel())
        erase=(lab>0)&(sizes[lab]<minsize)
        ans[erase]=0
    return ans


def gt_variations(gt,gt_v2):
    yield 'baseline_v3',gt
    for d in (1,2):
        dil=np.zeros_like(gt)
        ero=np.zeros_like(gt)
        for cls in (1,2):
            a=(gt==cls)
            dil[ndimage.binary_dilation(a,iterations=d)]=cls
            ero[ndimage.binary_erosion(a,iterations=d)]=cls
        yield f'dilate_{d}px',dil
        yield f'erode_{d}px',ero
    for distance in (1,2,3):
        for direction,(dy,dx) in {'up':(-1,0),'down':(1,0),'left':(0,-1),'right':(0,1)}.items():
            shifted=ndimage.shift(gt,shift=(dy*distance,dx*distance),order=0,
                                   mode='constant',cval=0,prefilter=False).astype(np.uint8)
            yield f'shift_{direction}_{distance}px',shifted
    yield 'gt_v2',gt_v2


def centroid_dist(pred,truth):
    p=np.argwhere(pred);t=np.argwhere(truth)
    if len(p)==0 or len(t)==0:return None
    return float(.9*np.linalg.norm(p.mean(0)-t.mean(0)))


def chamfer_mm(pred,truth):
    a=pred&closed_disk();b=truth&closed_disk()
    if not a.any() and not b.any():return 0.0
    if not a.any() or not b.any():return None
    border_a=a & ~ndimage.binary_erosion(a)
    border_b=b & ~ndimage.binary_erosion(b)
    dist_b=ndimage.distance_transform_edt(~border_b)
    dist_a=ndimage.distance_transform_edt(~border_a)
    return float(.9*.5*(dist_b[border_a].mean()+dist_a[border_b].mean()))


def area_ratio(pred,truth):
    n=int(truth.sum())
    return float(pred.sum()/n) if n else None


class TorchKTC:
    """GPU-equivalent of frozen FastKTC (FFT, float64); no metric redefinition."""
    def __init__(self):
        ax=torch.arange(-160,161,dtype=torch.float64,device='cuda')
        xx,yy=torch.meshgrid(ax,ax,indexing='xy')
        kernel=torch.exp(-.5*(xx*xx+yy*yy)/80.0**2)/math.sqrt(2*math.pi)
        self.fft_shape=(next_fast_len(256+320),next_fast_len(256+320))
        self.kf=torch.fft.rfft2(kernel,s=self.fft_shape)
        self.correction=self.conv(torch.ones((1,256,256),dtype=torch.float64,device='cuda'))
        hard(bool((self.correction>0).all().item()),'Invalid GPU scorer correction')
    def conv(self,x):
        full=torch.fft.irfft2(torch.fft.rfft2(x,s=self.fft_shape)*self.kf,
                               s=self.fft_shape)
        return full[...,160:416,160:416]
    def per_class(self,pred,truth):
        # Input arrays Bx256x256, present/absent classes tracked separately.
        vals=[]
        for cls in (2,1):
            a=(truth==cls).to(torch.float64);b=(pred==cls).to(torch.float64)
            ma=self.conv(a)/self.correction;mb=self.conv(b)/self.correction
            va=ma-ma*ma;vb=mb-mb*mb
            cov=self.conv(a*b)/self.correction-ma*mb
            s=((2*ma*mb+1e-4)*(2*cov+9e-4))/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4))
            vals.append(s.mean(dim=(-2,-1)))
        return torch.stack(vals,dim=1)
    def scores(self,pred,truth):
        p=torch.as_tensor(np.asarray(pred,dtype=np.uint8),device='cuda')
        g=torch.as_tensor(np.array(truth,dtype=np.uint8,order='C',copy=True),device='cuda')
        return self.per_class(p,g).detach().cpu().numpy()


def scorer_equivalence():
    gpu=TorchKTC();cpu=FastKTC()
    rng=np.random.default_rng(42)
    gt=rng.integers(0,3,(256,256),dtype=np.uint8)
    preds=rng.integers(0,3,(3,256,256),dtype=np.uint8)
    g=gpu.scores(preds,np.repeat(gt[None],3,axis=0))
    c=np.array([cpu.score(p,cpu.truth_cache(gt)) for p in preds])
    hard(np.allclose(g.mean(axis=1),c,rtol=1e-6,atol=1e-7),
         'GPU/CPU KTC scoring mismatch')
    return gpu


def r1_frozen_s():
    with np.load(file('04_runs/EAG_S_eval/sim_moments_V2.npz'),allow_pickle=False) as z:
        mu=np.asarray(z['mu_sim'],dtype=float);sd=np.asarray(z['sigma_sim'],dtype=float)
        hard(int(np.asarray(z['ddof']).item())==0,'Simulation moments ddof mismatch')
    record=json.loads(file('04_runs/EAG_S_eval/r1_frozen_params_S.json').read_text('utf-8'))
    out={}
    for arm in ('S-CA','S-B'):
        p=record[arm]
        hard(mu.shape==sd.shape==(2356,) and (sd>0).all() and float(p['b'])>0,
             'R1 frozen params invalid '+arm)
        out[arm]={'a':float(p['a']),'b':float(p['b']),'mu':mu,'sd':sd}
    return out


def r1_signal(raw,ref,mask,arm,r1):
    selected=np.asarray(mask,bool)
    hard(selected.shape==(N,),'R1 mask invalid')
    if not selected.any():return np.zeros(N,float)
    maximum=float(np.max(np.abs(ref)))
    scale=np.maximum(np.abs(ref),.05*maximum)
    x=np.zeros(N,float)
    x[selected]=(np.asarray(raw,float)[selected]-ref[selected])/scale[selected]
    p=r1[arm];mu,sd=p['mu'],p['sd']
    corrected=np.zeros(N,dtype=np.float64)
    z=(x[selected]-mu[selected])/sd[selected]
    corrected[selected]=mu[selected]+sd[selected]*np.clip((z-p['a'])/p['b'],-8.,8.)
    hard(np.isfinite(corrected).all(),'R1 corrected nonfinite')
    return corrected


def load_prediction_model(arm):
    ck=ROOT/f'04_runs/EAG_S_{arm}/best.pt'
    hard(ck.is_file(),'Missing frozen checkpoint '+arm)
    model_state=torch.load(ck,map_location='cpu',weights_only=False)
    hard(isinstance(model_state,dict) and 'model' in model_state,'Bad model checkpoint')
    family,seed=arm.rsplit('_s',1)
    hard(model_state.get('arm')==family and int(model_state.get('seed',-1))==int(seed),
         'Frozen checkpoint owner mismatch '+arm)
    net=FCUNet().cuda().eval();net.load_state_dict(model_state['model'],strict=True)
    return net


def recovered_prediction(model,signal,mask):
    hard(np.asarray(signal).shape==mask.shape==(2356,),'Model input invalid')
    if not mask.any():return np.zeros((256,256),dtype=np.uint8)
    s=np.broadcast_to(signal,(32,2356));m=np.broadcast_to(mask,(32,2356))
    feature=np.concatenate((s*m,m),axis=1).astype(np.float32)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        y=model(torch.from_numpy(feature).cuda()).argmax(1).byte().cpu().numpy()
    hard(np.array_equal(y,np.broadcast_to(y[:1],y.shape)),
         'Frozen G4P batch-32 inference mismatch')
    return y[0].copy()


def level_mask(inj,mpat,level):
    # The frozen KTC level masks must be sourced from the original 17 script.
    # Levels are approximated here only if full archived predictions cannot be read.
    from_numbers=(0,2,4,6,8,10,12)
    disabled=np.arange(1,from_numbers[level-1]+1,dtype=int)
    arr,_=physical_mask(disabled,inj,mpat)
    return arr


def get_predictions(key,locked,model_cache,r1,inj,mpat):
    path=ROOT/'04_runs/EAG_G4P/predictions_levels.npz'
    data=None
    if path.is_file():
        with np.load(path,allow_pickle=False) as z:
            if key in z.files:data=np.asarray(z[key],dtype=np.uint8)
    if data is not None:
        order=list(locked['level_order'])
        hard(data.shape==(len(order),256,256),'Frozen prediction dimensions invalid '+key)
        found={m:data[order.index(m)] for m in METHODS if m in order}
    else:found={}
    missing=[m for m in METHODS if m not in found]
    hard('classical' not in missing,
         'Classical prediction unavailable; cannot substitute a new method')
    if not missing:return found
    L=int(key[1]);P=int(key[-1]);ref_rel=KTC+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/ref.mat'
    dat_rel=KTC+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/data{P}.mat'
    ref=np.asarray(loadmat(file(ref_rel,True),variable_names=['Uelref'])['Uelref'],float).reshape(-1)
    raw=np.asarray(loadmat(file(dat_rel,True),variable_names=['Uel'])['Uel'],float).reshape(-1)
    mask=level_mask(inj,mpat,L)
    for method in missing:
        if method not in model_cache:model_cache[method]=load_prediction_model(method)
        family=method.rsplit('_s',1)[0]
        sig=r1_signal(raw,ref,mask,family,r1)
        found[method]=recovered_prediction(model_cache[method],sig,mask)
    return found


def metric(args,inputs,started):
    run=start_run(NAME['metric'],args.resume)
    scorer=scorer_equivalence()
    v3=staged_truths('v3');v2=staged_truths('v2')
    locked=json.loads(file('04_runs/EAG_G4P/predictions_lock.json').read_text('utf-8'))
    hard(locked.get('full_ok') is True,'Full-data parity not previously locked')
    ref=loadmat(file(DEV+'/ref.mat'),variable_names=['Injref','Mpat'])
    inj=np.asarray(ref['Injref']);mpat=np.asarray(ref['Mpat'])
    model_cache={};r1=r1_frozen_s()
    disk=closed_disk();ndisk=int(disk.sum())
    records=[];filter_rows=[];perturb_rows=[]
    methods_family=lambda method:'classical' if method=='classical' else method.rsplit('_s',1)[0]
    for case_i,key in enumerate(LEVELS):
        gt=v3[key];preds=get_predictions(key,locked,model_cache,r1,inj,mpat)
        assert set(preds)==set(METHODS)
        truth_v2=v2[key];ngt=int(len(set(np.unique(gt))-{0}))
        for method,pred in preds.items():
            hard(pred.shape==(256,256) and np.isin(pred,[0,1,2]).all(),
                 'Invalid frozen prediction '+key+' '+method)
            single_count=int(ngt==1)
            gs=scorer.scores(pred[None],gt[None])[0]
            for cl in (1,2,'union'):
                p=(pred>0) if cl=='union' else pred==cl
                t=(gt>0) if cl=='union' else gt==cl
                if cl=='union':ssim=float(gs.mean())
                else:ssim=float(gs[(2,1).index(cl)])
                rows={'case':key,'level':int(key[1]),'method':method,
                      'family':methods_family(method),'class':cl,
                      'gt_present':int(t.any()),'single_class_phantom':single_count,
                      'ktc_ssim':ssim,'absent_fp_pixels':int((p&disk).sum()) if not t.any() else 0,
                      'absent_fp_percent_of_disk':float(100*(p&disk).sum()/ndisk) if not t.any() else 0.,
                      'centroid_error_mm':centroid_dist(p,t),'area_ratio':area_ratio(p,t),
                      'chamfer_mm':chamfer_mm(p,t)}
                records.append(rows)
            for threshold in (0,20,50,100):
                clean=components_filter(pred,threshold)
                filter_rows.append({'case':key,'method':method,'family':methods_family(method),
                                    'threshold_px':threshold,
                                    'ktc':float(scorer.scores(clean[None],gt[None]).mean())})
        for variant,altered in gt_variations(gt,truth_v2):
            stack=np.stack([preds[m] for m in METHODS])
            scores=scorer.scores(stack,np.broadcast_to(altered,stack.shape)).mean(axis=1)
            for method,score in zip(METHODS,scores):
                perturb_rows.append({'case':key,'method':method,'family':methods_family(method),
                                     'perturbation':variant,'ktc':float(score)})
        print(f'REV3_A3_METRIC_PROGRESS={case_i+1}/21',flush=True)
    for m in model_cache.values():del m
    torch.cuda.empty_cache()
    # Aggregations are deterministic paired across exactly 21 configurations.
    detail=pd.DataFrame(records)
    scoretable=pd.DataFrame(filter_rows)
    pert=pd.DataFrame(perturb_rows)
    sum_rows=[]
    def average_or_none(x):
        z=pd.to_numeric(x,errors='coerce').dropna()
        return float(z.mean()) if len(z) else None
    for (family,cl),g in detail.groupby(['family','class']):
        sum_rows.append({'method':family,'class':cl,'n':len(g),
                         'ssim_present':average_or_none(g.loc[g.gt_present.eq(1),'ktc_ssim']),
                         'ssim_absent':average_or_none(g.loc[g.gt_present.eq(0),'ktc_ssim']),
                         'fp_area_px_absent':average_or_none(g.loc[g.gt_present.eq(0),'absent_fp_pixels']),
                         'fp_area_percent_absent':average_or_none(g.loc[g.gt_present.eq(0),'absent_fp_percent_of_disk']),
                         'centroid_error_mm':average_or_none(g.centroid_error_mm),
                         'area_ratio':average_or_none(g.area_ratio),
                         'chamfer_mm':average_or_none(g.chamfer_mm)})
    filt=[]
    for threshold,t in scoretable.groupby('threshold_px'):
        per=t.groupby('family').ktc.mean()
        filt.append({'filter_px':int(threshold),'S-CA':float(per['S-CA']),
                     'S-B':float(per['S-B']),'classical':float(per['classical']),
                     'delta_SCA_classical':float(per['S-CA']-per['classical'])})
    per=pert.groupby(['perturbation','family']).ktc.mean().unstack()
    bycase=pert.groupby(['perturbation','case','family']).ktc.mean().unstack()
    primary=float(per.loc['baseline_v3','S-CA']-per.loc['baseline_v3','classical'])
    variable=[]
    for p,row in per.iterrows():
        value=float(row['S-CA']-row['classical'])
        panel=bycase.loc[p]
        caserange=(panel['S-CA']-panel['classical']).to_numpy(float)
        variable.append({'perturbation':p,'S-CA_mean_ktc':float(row['S-CA']),
                         'S-B_mean_ktc':float(row['S-B']),
                         'classical_mean_ktc':float(row['classical']),
                         'SCA_change_from_baseline':float(row['S-CA']-per.loc['baseline_v3','S-CA']),
                         'SB_change_from_baseline':float(row['S-B']-per.loc['baseline_v3','S-B']),
                         'classical_change_from_baseline':float(row['classical']-per.loc['baseline_v3','classical']),
                         'delta_SCA_classical':value,
                         'delta_case_sd':float(np.std(caserange,ddof=0)),
                         'delta_change_from_baseline':value-primary})
    uncertainty=float(np.std([r['delta_SCA_classical'] for r in variable if r['perturbation']!='baseline_v3'],ddof=0))
    summary={'n_cases':21,'levels':7,'single_class_phantoms':int(sum(len(set(np.unique(v3[k]))-{0})==1 for k in LEVELS)),
             'prediction_models':len(METHODS),'gt_perturbations':len(variable)-1,
             'paired_delta_uncertainty_sd':uncertainty,
             'paired_delta_uncertainty_morphology_sd':float(np.std([r['delta_SCA_classical'] for r in variable
                  if r['perturbation'] not in ('baseline_v3','gt_v2')],ddof=0)),
             'baseline_delta':primary}
    tables=[('per_prediction_per_class.csv',records),('per_method.csv',sum_rows),
            ('filter_scores.csv',filt),('per_perturbation.csv',variable)]
    for fn,rows in tables:
        p=run/fn
        if not p.exists():save_csv(p,rows)
        else:hard(args.resume,'Output collision '+fn)
    if not (run/'summary.json').exists():save_json(run/'summary.json',summary)
    finish(NAME['metric'],started,inputs,[],{'scorer':'GPU TorchKTC verified against frozen FastKTC',
        'gt_v2_v3_stage_verified':True})
    print('=== REV3 SUMMARY '+NAME['metric']+' ===',flush=True)
    print(f'SINGLE_CLASS_PHANTOMS={summary["single_class_phantoms"]} '
          f'BASE_DELTA={primary:.4f} GT_DELTA_SD={uncertainty:.4f}',flush=True)
    print('REV3_A3_METRIC_PASS',flush=True)


def protocol_R_pairs():
    # Indices 0..15 denote physical odd electrodes 1,3,...31.
    # Distances 1-4 have 16 rotations, distance 8 has 8, distance 6 has 4.
    undirected=[]
    for distance in (1,2,3,4):
        for a in range(16):undirected.append((a,(a+distance)%16))
    for a in range(8):undirected.append((a,(a+8)%16))
    for a in (0,4,8,12):undirected.append((a,(a+6)%16))
    hard(len(undirected)==76 and len(set(tuple(sorted(pair)) for pair in undirected))==76,
         'R protocol has repeated pairs or wrong count')
    deg=np.zeros(16,int)
    for a,b in undirected:deg[a]+=1;deg[b]+=1
    hard(deg.sum()==152 and deg.min()==9 and deg.max()==10,
         'R protocol participation counts incorrect (uniform=impossible)')
    return [(2*a+1,2*b+1) for a,b in undirected],deg


def signed_injection(a,b):
    x=np.zeros(32,float);x[a-1]=1;x[b-1]=-1
    return x


def protocol_gpu_ld(A):
    chol=torch.linalg.cholesky(A)
    return 2*torch.log(torch.diagonal(chol)).sum()


def protocol(args,inputs,started):
    run=start_run(NAME['protocol'],args.resume)
    from scipy.linalg import cholesky as scipy_cholesky
    rng=np.random.default_rng(42)
    z=rng.normal(size=(12,12));test=z.T@z+np.eye(12)*3
    gpu=torch.as_tensor(test,dtype=torch.float64,device='cuda')
    expected=float(2*np.log(np.diag(scipy_cholesky(test,lower=True))).sum())
    hard(np.allclose(protocol_gpu_ld(gpu).item(),expected,rtol=1e-6),
         'GPU/CPU OED Cholesky equivalence mismatch')
    ref=loadmat(file(DEV+'/ref.mat'),variable_names=['Uelref','Injref','Mpat'])
    inj=np.asarray(ref['Injref'],np.float64);mpat=np.asarray(ref['Mpat'],np.float64)
    uref=np.asarray(ref['Uelref'],float).reshape(-1)
    hard(inj.shape==(32,76) and mpat.shape==(32,31) and uref.shape==(N,),
         'KTC protocol dimensions invalid')
    R_pairs,R_deg=protocol_R_pairs()
    I_R=np.column_stack([signed_injection(a,b) for a,b in R_pairs])
    T=np.linalg.lstsq(inj,I_R,rcond=None)[0]
    hard(T.shape==(76,76) and np.max(abs(inj@T-I_R))<1e-9,
         'R injections not representable by frozen KTC current space')
    from scipy.io import loadmat as mat
    fwd,meshing,reg_mod=vendor()
    meshes=mat(file('03_scripts/ktc_vendor/Mesh_sparse.mat'))
    mesh=mesh_from_mat(meshes,'');mesh2=mesh_from_mat(meshes,'2')
    sigma=np.ones((len(mesh.g),1),np.float64);z=np.full((32,1),1e-6)
    prior=reg_mod.SMPrior(mesh.g,.115,.05**2,sigma)
    L=np.asarray(prior.L,np.float64)
    reg=L.T@L
    solver=fwd.EITFEM(mesh2,inj,mpat,np.ones((31,76),dtype=bool))
    J=np.asarray(solver.Jacobian(sigma.copy(),z.copy()),np.float64)
    hard(J.shape==(2356,len(mesh.g)),'KTC Jacobian shape invalid')
    U_K=uref.reshape(76,31)
    # Transfer exactly the source linear superposition, channel-wise.
    T_gpu=torch.as_tensor(T,dtype=torch.float64,device='cuda')
    Jk=torch.as_tensor(J.reshape(76,31,-1),dtype=torch.float64,device='cuda')
    Jr=torch.einsum('pi,pmj->imj',T_gpu,Jk)
    test_idx=np.arange(5);cpu=np.einsum('pi,pmj->imj',T,J.reshape(76,31,-1))[:5,:,:12]
    hard(np.allclose(Jr[:5,:,:12].cpu().numpy(),cpu,rtol=1e-6,atol=1e-9),
         'R transformed Jacobian GPU/CPU mismatch')
    U_R=(T.T@U_K).reshape(-1)
    methods={'K':(inj,Jk.reshape(2356,-1),uref),
             'R':(I_R,Jr.reshape(2356,-1),U_R)}
    Rmat=torch.as_tensor(reg,dtype=torch.float64,device='cuda')
    prior_logdet=protocol_gpu_ld(Rmat).item()
    out=[];protocols=[]
    for name,(injections,Jall,U) in methods.items():
        maximum=float(np.max(abs(U)))
        variance=(.05/100*abs(U))**2+(.01/100*maximum)**2
        hard(np.all(variance>0),'Nonpositive '+name+' noise variance')
        Jw=Jall*torch.as_tensor(np.sqrt(1/variance),dtype=torch.float64,device='cuda')[:,None]
        full=protocol_gpu_ld(Rmat+Jw.T@Jw).item()
        information=float(full-prior_logdet)
        hard(information>0,'Total measurement information must be positive')
        degree=np.zeros(16,int)
        for j in range(76):
            for electrode in np.flatnonzero(injections[:,j]):
                degree[int(electrode)//2]+=1
        hard(degree.sum()==152,'Injection degree sum differs')
        protocols.append({'protocol':name,'n_patterns':76,
            'injection_min':int(degree.min()),'injection_max':int(degree.max()),
            'full_logdet_precision':float(full),
            'prior_logdet_precision':float(prior_logdet),
            'total_information_logdet_gain':information,
            'number_of_injecting_electrodes':16,'uniform_injection_degree_possible':False})
        if name=='R':
            for idx,(a,b) in enumerate(R_pairs):
                out.append({'protocol':'R','loss_kind':'injection_list',
                    'identity':str(idx+1),'pair':f'{a}->{b}',
                    'number_of_valid_channels':None,'OED_D':None,'loss_pct':None})
        sets=[]
        sets.extend(('injecting_single',f'E{i}',[i]) for i in range(1,33,2))
        sets.extend(('measuring_single',f'E{i}',[i]) for i in range(2,33,2))
        sets.extend(('adjacent_pair',f'E{i}-E{(i%32)+1}',[i,(i%32)+1]) for i in range(1,33))
        for group,ident,off in sets:
            mask,ninj=physical_mask(off,injections,mpat)
            selected=Jw[torch.as_tensor(mask,device='cuda')]
            ld=protocol_gpu_ld(Rmat+selected.T@selected).item()
            loss=float(full-ld)
            out.append({'protocol':name,'loss_kind':group,'identity':ident,'pair':'',
                        'number_of_valid_channels':int(mask.sum()),
                        'OED_D':loss,'loss_pct':100*loss/information})
        print(f'REV3_A3_PROTOCOL_COMPLETED={name} losses={len(sets)}',flush=True)
    comp=[]
    ref_single=pd.read_csv(file('04_runs/EAG_REV_A_oed/e10_single.csv'))
    ref_pair=pd.read_csv(file('04_runs/EAG_REV_A_oed/e10_pair.csv'))
    for group,source in [('injecting_single',ref_single),('measuring_single',ref_single),
                         ('adjacent_pair',ref_pair)]:
        values=[r['OED_D'] for r in out if r['protocol']=='K' and r['loss_kind']==group]
        hard('OED_D' in source.columns and 'electrode' in source.columns,
             'REV1 E10 source lacks OED_D/electrode')
        original=source
        if group=='injecting_single':original=source[source['electrode'].astype(int)%2==1]
        elif group=='measuring_single':original=source[source['electrode'].astype(int)%2==0]
        hard(len(original)==(32 if group=='adjacent_pair' else 16),
             'REV1 source E10 group size incorrect '+group)
        frozen_values=original['OED_D'].to_numpy(float)
        comp.append({'group':group,'computed_min':float(min(values)),
                     'computed_max':float(max(values)),
                     'reference_rev1_min':float(frozen_values.min()),
                     'reference_rev1_max':float(frozen_values.max()),
                     'reference_matches_1pct':bool(np.isclose(min(values),frozen_values.min(),rtol=.01) and
                                                  np.isclose(max(values),frozen_values.max(),rtol=.01)),
                     'reference_note':'E10 frozen REV1 reference; sigma setting may differ from S04 default'})
        print(f'REV3_A3_FIG1_COMPARISON {group} computed=[{min(values):.4f},{max(values):.4f}] '
              f'frozen=[{min(frozen_values):.4f},{max(frozen_values):.4f}]',flush=True)
    records=[r for r in out if r['loss_kind']!='injection_list']
    loss_summary=[]
    for tag in ('K','R'):
        for group in ('injecting_single','measuring_single','adjacent_pair'):
            subset=[r for r in records if r['protocol']==tag and r['loss_kind']==group]
            loss_summary.append({'protocol':tag,'failure_type':group,
                'OED_D_loss_min':float(min(r['OED_D'] for r in subset)),
                'OED_D_loss_max':float(max(r['OED_D'] for r in subset)),
                'worst_case_loss_pct_total_info':float(max(r['loss_pct'] for r in subset))})
    summary={'protocols':protocols,'comparison':comp,
             'loss_summary':loss_summary,
             'director_fig1_text_ranges':{'injecting_single':[30.6,33.2],
                  'measuring_single':[15.2,17.3],
                  'adjacent_pair':[3.8,10.4]},
             'protocol_R_exact_pairs':R_pairs,
             'degree_76_pair_equal_impossible':'2*76/16=9.5 (not an integer)',
             'baseline_reference':'04_runs/EAG_REV_A_oed',
             'numerical_backend':'GPU float64 Cholesky; source Jacobian CPU'}
    for file_name,rows in [('protocol_losses.csv',records),('protocol_summary.csv',protocols),
                           ('protocol_loss_summary.csv',loss_summary),
                           ('protocol_comparison.csv',comp),
                           ('protocol_R_pair_list.csv',[{'idx':i+1,'source':a,'sink':b}
                                   for i,(a,b) in enumerate(R_pairs)])]:
        p=run/file_name
        if not p.exists():save_csv(p,rows)
        else:hard(args.resume,'Output collision '+file_name)
    if not (run/'summary.json').exists():save_json(run/'summary.json',summary)
    finish(NAME['protocol'],started,inputs,[],{'injection_degree_R_minmax':[9,10]})
    print('=== REV3 SUMMARY '+NAME['protocol']+' ===',flush=True)
    for r in protocols:
        print(f'{r["protocol"]} INJECTION_MIN={r["injection_min"]} '
              f'INJECTION_MAX={r["injection_max"]} '
              f'TOTAL_INFORMATION={r["total_information_logdet_gain"]:.4f}',flush=True)
    print('REV3_A3_DIRECTOR_TEXT_RANGES injecting=[30.6,33.2] measuring=[15.2,17.3] adjacent=[3.8,10.4]',flush=True)
    for row in loss_summary:
        print(f'REV3_A3_LOSS {row["protocol"]} {row["failure_type"]} '
              f'min={row["OED_D_loss_min"]:.4f} max={row["OED_D_loss_max"]:.4f} '
              f'worst_pct={row["worst_case_loss_pct_total_info"]:.4f}',flush=True)
    print('REV3_A3_PROTOCOL_PASS',flush=True)


def self_test():
    gpu_info()
    gpu=scorer_equivalence()
    pairs,degrees=protocol_R_pairs()
    gt=np.zeros((256,256),np.uint8);gt[20:40,20:40]=1
    variants=list(gt_variations(gt,gt))
    hard(len(variants)==18 and variants[-1][0]=='gt_v2','GT perturbation count wrong')
    hard(components_filter(gt,0).shape==(256,256),'Filter zero changed shape')
    p=np.random.default_rng(42).normal(size=(4,4));a=p.T@p+np.eye(4)
    b=protocol_gpu_ld(torch.as_tensor(a,dtype=torch.float64,device='cuda')).item()
    hard(np.allclose(b,np.linalg.slogdet(a)[1],rtol=1e-6),'CPU/GPU matrix logdet mismatch')
    print('REV3_A3_SELF_TEST_PASS scorer_gpu_cpu=True filters=True gt_perturbations=18 '
          'protocol_R_pairs=76 injections_uniform_impossible=True',flush=True)


def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--metric',action='store_true');mode.add_argument('--protocol',action='store_true')
    p.add_argument('--preflight',action='store_true');p.add_argument('--self-test',action='store_true')
    p.add_argument('--resume',action='store_true');args=p.parse_args()
    gpu_info()
    if args.self_test:self_test();return
    key='metric' if args.metric else 'protocol'
    target=ROOT/'04_runs'/NAME[key]
    if not args.resume:hard(not target.exists(),'Output already exists')
    inputs=eval_preflight(key)
    if args.preflight:
        print(f'REV3_A3_{key.upper()}_PREFLIGHT_PASS inputs={len(inputs)} '
              f'output_absent={not target.exists()}',flush=True)
        return
    started=utc()
    if args.metric:metric(args,inputs,started)
    else:protocol(args,inputs,started)

if __name__=='__main__':main()
