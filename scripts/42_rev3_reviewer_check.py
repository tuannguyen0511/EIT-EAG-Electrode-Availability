#!/usr/bin/env python3
"""REV3-R, independent reviewer check; no model selection on sealed data.
Assumption: main cohort is eval21; train4 is a separate audit (explicit train4 example).
Assumption: q uses n1 scenario A, alpha uses saturated and training-middle (n5).
Assumption: raw ratios use the training reference and non-circular distances as in
reviewer definitions; R1 is not applied to raw diagnostic ratios, and frozen R1
scores are reused without inference or refitting. Project circular classes are
also checked for differences. Gain/alpha FEM is the exact REV3-A2 dense model.
CPU exception: vendored KTCFwd, sparse solves, SMPrior, and verified FastKTC FFT
stay on CPU to preserve project numerical methods. OED products/logdet and
bootstrap means/quantiles run in CUDA float64 with CPU equivalence assertions.
Scores: EAG_G4P/levels_config_scores.csv and levels_per_seed_scores.csv;
EAG_REV_C_classical/classical_mask_scores.csv (challenge-mask sensitivity);
EAG_S_eval/dev_levels_scores.csv (development-only audit, not pooled).
Reviewer logs: attached bundle expected/logs/{n1,n5,f2,n9}.txt, not reviewer code.
BCa: project's existing midrank convention; n9 uses strict less-than; ties logged.
Relative differences are absolute percent of reviewer magnitude; zero reference
is compared by exact zero, otherwise undefined and disagreement. Worst row
sets each table verdict, excluding supplemental comparators (not the primary comparison).
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, os, random, re, sys, tempfile, types, importlib.util
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.io import loadmat
from scipy.linalg import cholesky
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.signal import fftconvolve
from scipy.special import ndtri, ndtr
ROOT=Path(__file__).resolve().parents[1]
RUN_NAME='EAG_REV3_R_check'
OUT=ROOT/'04_runs'/RUN_NAME
KTC='01_data_real/REAL03_KTC2023'
KTC_REL=KTC
DEV=KTC+'/Codes_Python/Codes_Python/TrainingData'
GTDEV=KTC+'/Codes_Python/Codes_Python/GroundTruths'
MANIFEST=KTC+'/SHA256_MANIFEST.txt'
SEALED_MANIFEST_REL=MANIFEST
VENDOR=ROOT/'03_scripts/ktc_vendor'
N=2356
IMAGE_SHAPE=(256,256)
BOOTS=200000
SEED=2026
MARGIN=.05
SEEDS=(42,43,44)
S_ARMS=('S-CA','S-B','S-T')
LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
HUBS={1,9,17,25}
ANALYSIS_TYPE='post hoc (REV3), no model selection on sealed data'
REVIEW='04_runs/EAG_REV3_R_reviewer_checks/KTC2023_reviewer_checks_v2/expected/logs/'
G4='04_runs/EAG_G4P/'
CL='04_runs/EAG_REV_C_classical/classical_mask_scores.csv'
SDEV='04_runs/EAG_S_eval/dev_levels_scores.csv'
MESH=KTC+'/Codes_Python/Codes_Python/Mesh_sparse.mat'
BATTERY='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
SAMPLE='02_data_sim/SIM_KTC32_V1/sample_000742.mat'
DIRECTIVE='D-REV3: Tuan 2026-12-02 requests seeds 43 and 44 for the post hoc models (GA, GACA, LC, PA) and seeds 42-44 for the new arms NM and AMP; overrides Rule 14 for REV3 only.'
AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)

def hard(ok,message):
    if not bool(ok): raise RuntimeError('REV3_R_HARD_STOP: '+str(message))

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

def channel_classes(inj,mpat):
    hard(inj.shape==(32,76) and mpat.shape==(32,31),'Invalid protocol for channel classes')
    names=[]
    for k in range(76):
        cur=np.flatnonzero(inj[:,k])
        hard(len(cur)==2 and np.all(cur%2==0),'Injection parity invalid')
        for j in range(31):
            measured=np.flatnonzero(mpat[:,j])
            hard(len(measured)==2,'Voltage pair invalid')
            gap=min(min((int(e)-int(c))%32,(int(c)-int(e))%32) for e in measured for c in cur)
            names.append('on_current' if gap==0 else 'neighbour_1' if gap==1 else
                         'neighbour_2' if gap==2 else 'far')
    a=np.asarray(names)
    hard(int((a=='on_current').sum())==284,'Oncurrent must be 284')
    return a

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

def quadratic_element_centroid_area(g,tris):
    """Exact REV2-A quadratic FEM centroid and polygon area."""
    g=np.asarray(g,dtype=np.float64);tris=np.asarray(tris,dtype=np.int64)
    hard(g.ndim==2 and g.shape[1]==2 and np.isfinite(g).all() and
         tris.ndim==2 and tris.shape[1] in (3,6) and len(tris)>0 and
         tris.min()>=0 and tris.max()<len(g),'Invalid FEM triangle topology')
    hard(np.all(np.apply_along_axis(lambda x: len(set(x))==len(x),1,tris)),
         'Repeated node within a physical triangle')
    pts=g[tris];center=pts.mean(axis=1);offset=pts-center[:,None,:]
    order=np.argsort(np.arctan2(offset[:,:,1],offset[:,:,0]),axis=1)
    ring=np.take_along_axis(pts,order[:,:,None],axis=1);edge=np.roll(ring,-1,axis=1)
    area=.5*np.abs(np.sum(ring[:,:,0]*edge[:,:,1]-ring[:,:,1]*edge[:,:,0],axis=1))
    hard((np.isfinite(area)&(area>0)).all(),'Degenerate FEM triangle')
    hard(np.isfinite(center).all(),'Nonfinite element center')
    return center,area

def gt_to_mesh_centroid_vote(gt,mesh):
    g=np.asarray(mesh.g,dtype=np.float64)
    hard(g.ndim==2 and g.shape[1]==2 and len(g)==14868,'Expected dense FEM g2')
    hard(gt.shape==(256,256) and np.isin(gt,[0,1,2]).all(),'Invalid GT')
    tris=np.asarray([np.asarray(e.Topology).reshape(-1) for e in mesh.Element])
    center,area=quadratic_element_centroid_area(g,tris)
    spacing=0.23/256
    col=np.clip(np.rint((center[:,0]+0.115)/spacing-0.5).astype(int),0,255)
    row=np.clip(np.rint((0.115-center[:,1])/spacing-0.5).astype(int),0,255)
    label=gt[row,col].astype(int)
    votes=np.zeros((len(g),3),float)
    for i in range(tris.shape[1]):np.add.at(votes,(tris[:,i],label),area)
    hard((votes.sum(axis=1)>0).all(),'Orphan FEM node')
    nodal=np.argmax(votes,axis=1)
    return nodal

def build_fem(inj,mpat):
    FWD,MESH,REG=vendor()
    mat=loadmat(file('03_scripts/ktc_vendor/Mesh_dense.mat'))
    mesh=mesh_from_mat(mat,'2')
    # Align solver coordinates to S03a: MATLAB Node.Coordinate in electrode geometry.
    import copy
    p=np.asarray(mesh.g,float)
    nodes=np.vstack([np.asarray(v.Coordinate,float).reshape(2) for v in mesh.Node])
    hard(p.shape==nodes.shape,'Dense node coordinate shapes differ')
    scale=np.sum(p*nodes)/np.sum(p*p)
    fit=np.linalg.norm(nodes-scale*p)/np.linalg.norm(nodes)
    hard(scale>0 and fit<1e-10,'S03a dense geometry parity mismatch')
    matlab=loadmat(file('03_scripts/ktc_vendor_matlab/Mesh_dense.mat'),
                   variable_names=['Mesh2'],struct_as_record=False,squeeze_me=True)
    hard('Mesh2' in matlab,'Missing frozen MATLAB Mesh2')
    original=np.asarray(matlab['Mesh2'].g,dtype=float)
    hard(original.shape==p.shape and np.max(np.abs(original-p))<1e-12,
         'Python/vendor nodal order differs from frozen MATLAB mesh')
    aligned=copy.copy(mesh);aligned.g=nodes.copy()
    solver=FWD.EITFEM(aligned,inj,mpat,np.ones((31,76),bool))
    return solver,mesh

def forward(solver,nodal):
    x=np.asarray(nodal,np.float64).reshape(-1,1)
    z=np.full((32,1),1e-6,np.float64)
    y=np.asarray(solver.SolveForward(x,z),np.float64).reshape(-1)
    hard(y.shape==(N,) and np.isfinite(y).all(),'KTC FEM forward invalid')
    return y

def gain_alpha(signal,reference,sim,hom,valid):
    # Fixed regression: U/Uref = a + b*(Usim/Uhom-1).
    x=sim[valid]/hom[valid]-1.0;y=signal[valid]/reference[valid]
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    hard(np.isfinite(coef).all() and abs(coef[0])>1e-10,'Alpha regression undefined')
    return float(coef[1]/coef[0]),float(coef[0]),float(coef[1])

def rpath(relative, sealed=False):
    name = Path(relative)
    hard(not name.is_absolute(), f'Absolute input path prohibited: {relative}')
    path = (ROOT / name).resolve()
    hard(path.is_relative_to(ROOT.resolve()), f'Input escaped project: {relative}')
    contains = any('evaluationdata' in x.casefold() for x in path.parts)
    hard(contains == sealed, f'Invalid sealed/non-sealed path: {relative}')
    return path

def parse_manifest():
    path=rpath(SEALED_MANIFEST_REL)
    hard(path.is_file(),'Sealed SHA256_MANIFEST.txt missing')
    data={}
    for j,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        s=line.strip()
        if not s or s.startswith('#'):
            continue
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(?:\./)?(.+)',s)
        hard(m is not None,f'Malformed SHA256_MANIFEST row {j}')
        name=m.group(2).replace('\\','/').lstrip('/')
        while name.startswith('./'):
            name=name[2:]
        hard('..' not in Path(name).parts,
             f'Unsafe manifest path: {name}')
        if not name.startswith(('EvaluationData/','EvaluationData_full/')):
            # This manifest may also list KTC auxiliary non-sealed files.
            continue
        hard(name not in data,f'Duplicate sealed manifest path: {name}')
        data[name]=m.group(1).lower()
    hard(len(data)>=49,'Sealed manifest unexpectedly small')
    return data,digest(path)

def sealed_names():
    primary=[]
    truth=[]
    full=[]
    for L in range(1,8):
        stem=f'EvaluationData/EvaluationData/evaluation_datasets/level{L}/'
        fstem=f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        primary.append(stem+'ref.mat')
        full.append(fstem+'ref.mat')
        for i in range(1,4):
            primary.append(stem+f'data{i}.mat')
            truth.append(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{i}_true.mat')
            full.append(fstem+f'data{i}.mat')
    return primary,truth,full

class FastKTC:
    """FFT-equivalent of the official KTCScoring.scoringFunction (S evaluator)."""
    def __init__(self, shape=IMAGE_SHAPE):
        self.shape = tuple(shape)
        h, w = self.shape
        self.fft_shape = (next_fast_len(h+320), next_fast_len(w+320))
        self.kernel_fft = rfft2(KERNEL, s=self.fft_shape)
        self.correction = self.conv(np.ones(self.shape, np.float64))
        hard(np.all(self.correction > 0), 'KTC SSIM correction is zero')

    def conv(self, x):
        full = irfft2(rfft2(np.asarray(x, dtype=np.float64), s=self.fft_shape)
                      * self.kernel_fft, s=self.fft_shape)
        h, w = self.shape
        return full[160:160+h, 160:160+w]

    def truth_cache(self, gt):
        record = []
        for cls in (2, 1):
            v = (gt == cls).astype(np.float64)
            mu = self.conv(v)/self.correction
            record.append((v, mu, mu-mu*mu))
        return record

    def score(self, prediction, cache):
        scores = []
        for cls, (truth, mt, vt) in zip((2, 1), cache):
            reco = (prediction == cls).astype(np.float64)
            mr = self.conv(reco)/self.correction
            vr = mr-mr*mr
            cov = self.conv(truth*reco)/self.correction-mt*mr
            ss = ((2*mt*mr+1e-4)*(2*cov+9e-4) /
                  ((mt*mt+mr*mr+1e-4)*(vt+vr+9e-4)))
            scores.append(float(np.mean(ss)))
        val = float(np.mean(scores))
        hard(math.isfinite(val), 'Official-equivalent KTC score nonfinite')
        return val

def scorer_preflight(scorer):
    rng = np.random.default_rng(2026)
    for _ in range(3):
        y = rng.integers(0, 3, (12, 12))
        p = rng.integers(0, 3, (12, 12))
        official = .5*(scorer.ssim(y == 2, p == 2) + scorer.ssim(y == 1, p == 1))
        f = FastKTC(y.shape)
        diff = abs(f.score(p, f.truth_cache(y))-official)
        hard(diff < 1e-10, f'Official KTC SSIM equivalence invalid: {diff}')
    gt = rng.integers(0, 3, IMAGE_SHAPE)
    reco = gt.copy()
    reco[::19, ::13] = (reco[::19, ::13]+1)%3
    def conv(x):
        return fftconvolve(np.asarray(x, float), KERNEL, mode='same')
    corr = conv(np.ones(IMAGE_SHAPE))
    def cls_score(c):
        a, b = (gt == c).astype(float), (reco == c).astype(float)
        ma, mb = conv(a)/corr, conv(b)/corr
        va, vb = conv(a*a)/corr-ma*ma, conv(b*b)/corr-mb*mb
        cov = conv(a*b)/corr-ma*mb
        return np.mean(((2*ma*mb+1e-4)*(2*cov+9e-4)) /
                       ((ma*ma+mb*mb+1e-4)*(va+vb+9e-4)))
    expected = .5*(cls_score(2)+cls_score(1))
    engine = FastKTC()
    hard(abs(expected-engine.score(reco,engine.truth_cache(gt))) < 1e-10,
         '256x256 FFT/reference SSIM disagreement')
    print('G4P_OFFICIAL_KTC_EQUIVALENCE_PASS', flush=True)

def config_score(df):
    """Fixed mean of 3 seed SCORES per phantom, never prediction ensemble."""
    out=[]
    for (L,i,arm),sub in df.groupby(['level','phantom','arm']):
        if arm in S_ARMS:
            hard(len(sub)==3 and set(sub.seed.astype(int))==set(SEEDS),
                 f'All 3 seeds required: {L}/{i}/{arm}')
        else:
            hard(len(sub)==1,'Single-reference configuration score invalid')
        out.append({'level':int(L),'phantom':int(i),'arm':str(arm),
                    'official_ktc_score':float(sub.official_ktc_score.mean())})
    frame=pd.DataFrame(out)
    hard(frame.groupby('arm').size().eq(21).all() and frame.arm.nunique()==6,
         'Per-phantom configuration coverage incorrect')
    return frame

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

def compute_single_masks(refsigma,inj,mpat):
    singles=[];pairs=[]
    for e in range(1,33):
        for group,off in ((singles,(e,)),(pairs,(e,1 if e==32 else e+1))):
            m,ninj=physical_mask(off,inj,mpat)
            role=('injecting_sink' if e in HUBS else
                  'injecting_other' if e%2 else 'measuring_only') if len(off)==1 else (
                  'pair_contains_sink' if set(off)&HUBS else 'pair_odd_even')
            label='E'+str(e) if len(off)==1 else 'E'+str(e)+'_E'+str(off[1])
            group.append(dict(id=label,mask_id=label, family='single' if len(off)==1 else 'adjacent_pair',
                              electrode=e,other_electrode=off[1] if len(off)==2 else None,
                              E_off=','.join(map(str,off)),role=role,k=len(off),
                              N_valid=int(m.sum()),N_inj=ninj,mask=m))
    assert len(singles)==len(pairs)==32 and all(x['N_valid']<2356 for x in singles+pairs)
    return singles,pairs

def bca_boot(point,boot,jack):
    boot=np.asarray(boot,float);jack=np.asarray(jack,float)
    hard(len(boot)==BOOTS and len(jack)==21 and np.isfinite(boot).all() and
         np.isfinite(jack).all(),'BCa invalid bootstrap/jackknife')
    p=np.clip((np.count_nonzero(boot<point)+.5*np.count_nonzero(boot==point))/len(boot),1/(2*len(boot)),1-1/(2*len(boot)))
    z0=float(ndtri(p))
    u=jack.mean()-jack
    acc=float((u**3).sum()/(6*((u*u).sum()**1.5))) if (u*u).sum()>1e-25 else 0.0
    def adjust(alpha):
        a=z0+float(ndtri(alpha));den=1-acc*a
        hard(abs(den)>1e-9,'BCa denominator near zero')
        return float(np.clip(ndtr(z0+a/den),0,1))
    return float(np.quantile(boot,adjust(.025))),float(np.quantile(boot,adjust(.975))),z0,acc

FROZEN_INPUTS = {'04_runs/EAG_REV3_R_reviewer_checks/KTC2023_reviewer_checks_v2/expected/logs/n1.txt': 'a5557370226700d32bd1f679a10edb2e0005d874c3597722ce93f17707480022', '04_runs/EAG_REV3_R_reviewer_checks/KTC2023_reviewer_checks_v2/expected/logs/n5.txt': '6b1e97c035dd98935eb8d381ae68db0e735b7f4da9e0d70b6aac153f36852260', '04_runs/EAG_REV3_R_reviewer_checks/KTC2023_reviewer_checks_v2/expected/logs/f2.txt': '4506ff743038e12339ae4bc108c9a98e0fbc715d1f7c814150163e648a558e6c', '04_runs/EAG_REV3_R_reviewer_checks/KTC2023_reviewer_checks_v2/expected/logs/n9.txt': '1b193feb8124d3972d9262617ad8f374482771a396c94f2ba0cd5fe61f64ab9b', '04_runs/EAG_G4P/levels_config_scores.csv': '0a7b56a8bb1017b3865bde39a79e8621247338c59c0e0eec4bc2e33881cf8105', '04_runs/EAG_G4P/levels_per_seed_scores.csv': '1f05d8a4d79ca7e564f64ed5f69086ca5e346e9254fdf4b3b6ecc4362ba7be90', '04_runs/EAG_G4P/primary_result.json': '1e013f56f84e595cc730b1bb4272e61a7e3a0080f58a2e85643c8c02cce75928', '04_runs/EAG_G4P/sealed_inputs_lock.json': 'a6b95a5f53c8b173eca92541bb45f9d8c01f0b0794e747809d518bddd1264466', '04_runs/EAG_REV_C_classical/classical_mask_scores.csv': '422b686660db5dedd995deebf75273ee1f25957f06b2a71c0c3a16754c76f6b1', '04_runs/EAG_S_eval/dev_levels_scores.csv': '5523e680a9f7e90e035b3824f126bde1d3bdd73b13209a8940947ae50b2ad924', '03_scripts/36_rev3_chain_gain.py': 'e54b672e245686356aa1fa36cbeb8e35b3c21de00a42e2f7c0d25a84e1cc92d5', '03_scripts/17_g4p_sealed_test.py': '28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa', '03_scripts/27_rev_oed.py': '860d96079cb9df22d689e68d7a2d6f5cd8e38fb9645376be3c442e10a537d659', '03_scripts/04_oed_descriptors.py': '285faeefec92e63550d2b5d4e2c1f4f9e96d7b9e9a509568e723d3863282c797', '03_scripts/28_rev_classical_masks.py': '0d2585c5d19d6a3aaa683c16251cc6fac43163b993283f20cf640f4c32e3bad2', '03_scripts/34b_rev2_stats_hf2.py': '9122a67ca4c6341b1b7205343b0eb44c5d52705e9bda0c37d908f87d027a45a5', '03_scripts/ktc_vendor/KTCFwd.py': 'e9946ccac383fe533eb78d536ee97010faa324dac7918c88c2e9c0c0b09d24e0', '03_scripts/ktc_vendor/KTCMeshing.py': 'bb77f35caf4fe9f7e98b0af2fafc536f2adbfd3e6901131684163ea5bbe66a6d', '03_scripts/ktc_vendor/KTCRegularization.py': '4ed7d9eff3729fd3111a28c2fb150882baf83dcf40b8ac010dcea459f9bc35cf', '03_scripts/ktc_vendor/KTCScoring.py': 'b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a'}


FROZEN_INPUTS['04_runs/EAG_S_eval/r1_frozen_params_S.json'] = 'd669f2af71f7f78600e16c48be3121590fb8c072fa73a54d386a52122f358a3c'

LOCKED_LOCAL_INPUTS = {'04_runs/EAG_S02_masks_A1/mask_battery_v1.json': 'bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7', '04_runs/EAG_S06_eval_seed42/mask_unique_map.csv': 'e297a9bf3b9bef6fe7893662b9f4e6814786bd24f94370ede5ce41b74e3e3182', '01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/ref.mat': '105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8', '01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/data1.mat': '40b4c9f86fd19d43c92c15beaa7f9ce6ba27b05000154824d1901ac936b5e9fa', '01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/data2.mat': '8148ca2664e37e909b8d028547f7c870f06b03952697d336f10a37cc9142f42f', '01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/data3.mat': '6da48eaaff9078446ae2d76a46b74b723d7872eca8dccccfc74edad43a24fec0', '01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/data4.mat': 'eea6cec72f448e39c0c0b3794a7f297b70d473b930547c8cb0562461814a1058'}

def preflight():
    hashes={}
    for rel, expected in FROZEN_INPUTS.items():
        got=digest(file(rel)); hard(got==expected,'Uploaded input SHA mismatch '+rel); hashes[rel]=got
    extras=[DEV+'/ref.mat']+[DEV+f'/data{i}.mat' for i in range(1,5)]+[GTDEV+f'/true{i}.mat' for i in range(1,5)]
    extras += [MESH,'03_scripts/ktc_vendor/Mesh_dense.mat','03_scripts/ktc_vendor_matlab/Mesh_dense.mat',SAMPLE,BATTERY,MAP,MANIFEST]
    for rel in extras: hashes[rel]=digest(file(rel))
    for rel,expected in LOCKED_LOCAL_INPUTS.items():
        hard(hashes[rel]==expected,'Frozen local input SHA mismatch '+rel)
    manifest,msha=parse_manifest()
    lock=json.loads(file(G4+'sealed_inputs_lock.json').read_text('utf-8'))
    hard(msha==lock['manifest_sha256'],'Frozen manifest SHA changed')
    for name in sum((list(x) for x in sealed_names()),[]):
        hard(name in manifest and name in lock['sealed_file_sha256'],'Missing locked sealed file '+name)
        rel=KTC+'/'+name; got=digest(file(rel,True))
        hard(got==manifest[name]==lock['sealed_file_sha256'][name],'Sealed SHA mismatch '+name)
        hashes[rel]=got
    hard((ROOT/'RUN_REGISTRY.md').is_file(),'Missing RUN_REGISTRY')
    hard((ROOT/'NUMBER_TRACE.md').is_file(),'Missing NUMBER_TRACE')
    print('REV3_R_INPUT_SHA256_PASS files='+str(len(hashes))+' sealed=77',flush=True)
    return hashes


def reference_logs():
    return {k:file(REVIEW+k+'.txt').read_text('utf-8-sig') for k in ('n1','n5','f2','n9')}


def numbers(s):
    return [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',s)]


def parse_references(logs):
    q={}; alpha={}; oed={}; boot={}
    # Parsing only, never execute reviewer scripts.
    section=False
    for line in logs['n1'].splitlines():
        if line.startswith('=== contrast scenario'): section='scenario A (' in line
        m=re.match(r'^\s*(train[1-4]|L[1-7]P[1-3])\s*\|',line)
        if section and m:
            fields=line.split('|'); vals=numbers(fields[2]); gains=numbers(fields[3]); name=m[1]
            if len(vals)==5 and len(gains)==3:
                q[name]=dict(zip(('q_on_current_pct','q_neighbour_1_pct','q_neighbour_2_pct','q_far_big_pct','q_far_all_pct','gain_median_big','gain_ls_abs','gain_mean_relative_big'),vals+gains))
    for line in logs['n5'].splitlines():
        m=re.match(r'^\s*(train[1-4]|L[1-7]P[1-3])\s*\([^)]*\)\s*\|',line)
        if m:
            val=numbers(line.split('||')[0].split('|',1)[1]); tail=numbers(line.split('||')[1])
            if len(val)==4 and len(tail)==3:
                alpha[m[1]]={'alpha_saturated':val[0],'alpha_middle':val[2],'a_saturated':tail[0], 'R2_saturated':tail[1],'R2_middle':tail[2]}
    f=logs['f2']
    m=re.search(r'empty mask\):\s*([\d.]+)',f)
    if m: oed['full_information']=float(m[1])
    for pattern,prefix in [(r'(?m)^\s*all 32:\s*(.+)$','E'),(r'(?m)^\s*all 32 pairs .*?:\s*(.+)$','pair')]:
        m=re.search(pattern,f)
        if m:
            v=numbers(m[1]);
            if len(v)==32:
                for e,x in enumerate(v,1): oed['E'+str(e) if prefix=='E' else f'E{e}_E{e%32+1}']=x
    for L,n,d in re.findall(r'L([1-7]): N_valid=(\d+), OED_D=([\d.]+)',f):
        oed['L'+L]=float(d); oed['L'+L+'_N_valid']=int(n)
    for name,pattern in {
      'comparator_mean':r'reference reconstruction: mean ([\d.]+)', 'background_mean':r'all-background prediction: mean ([\d.]+)',
      'difference_mean':r'difference d: mean ([\d.]+)', 'difference_sd':r's\.d\. ([\d.]+), n =',
      'margin_over_mean_pct':r'of the mean ([\d.]+)%', 'between_level_share':r'between-level share of the total sum of squares ([\d.]+)'}.items():
        m=re.search(pattern,logs['n9']);
        if m: boot[name]=float(m[1])
    for name,pattern in {'percentile':r'percentile bootstrap over phantoms\s*:', 'bca':r'BCa bootstrap over phantoms\s*:', 't':r'Student t\s*:', 'stratified':r'percentile, stratified by level\s*:'}.items():
        m=re.search(pattern+r'\s*([-\d.]+) to ([-\d.]+)',logs['n9'])
        if m: boot[name+'_lo']=float(m[1]); boot[name+'_hi']=float(m[2])
    for name,pattern in {'margin_over_lower':r'of the lower limit: percentile ([\d.]+)%, BCa ([\d.]+)%, stratified ([\d.]+)%', 'half_lower':r'half of the lower limit: percentile ([\d.]+), BCa ([\d.]+), stratified ([\d.]+)'}.items():
        m=re.search(pattern,logs['n9']);
        if m:
            for k,v in zip(('percentile','bca','stratified'),m.groups()): boot[name+'_'+k+('_pct' if name=='margin_over_lower' else '')]=float(v)
    m=re.search(r'width of the 95% percentile interval of the mean: ([\d.]+) unstratified, ([\d.]+) stratified by level \(([\d.]+)% narrower\)',logs['n9'])
    if m:
        for k,v in zip(('comparator_width_unstratified','comparator_width_stratified','comparator_width_reduction_pct'),m.groups()): boot[k]=float(v)
    return q,alpha,oed,boot


def comparison(cohort,case,metric,project,reviewer,source):
    p=float(project); hard(np.isfinite(p),'Nonfinite project metric '+metric)
    if reviewer is None:
        if cohort!='supplemental': print(f'REVIEW_REFERENCE_NOT_PARSED {source} {case} {metric}',flush=True)
        r=None; d=None; verdict='not available' if cohort!='supplemental' else 'not applicable'
    else:
        r=float(reviewer); hard(np.isfinite(r),'Nonfinite reviewer metric')
        d=(100*abs(p-r)/abs(r)) if r!=0 else (0.0 if abs(p)<1e-10 else None)
        verdict='agree within 5 %' if d is not None and d<=5 else ('agree within 20 %' if d is not None and d<=20 else 'disagree')
    return dict(cohort=cohort,case=case,metric=metric,project_value=p,reviewer_value=r,relative_difference_pct=d,absolute_difference=None if r is None else abs(p-r),verdict=verdict,reviewer_source=source)


def compare_dict(rows,cohort,case,values,refs,source):
    for k,v in values.items(): rows.append(comparison(cohort,case,k,v,refs.get(k),source))


def linear_classes(inj,mpat):
    # Measurement channel distance along the non-circular chain (reviewer n1 definition).
    i=[np.flatnonzero(inj[:,k]) for k in range(76)]; m=[np.flatnonzero(mpat[:,k]) for k in range(31)]
    gap=np.array([np.min(np.abs(a[:,None]-b[None,:])) for a in i for b in m])
    labels=np.array(['on_current','neighbour_1','neighbour_2','far'])[np.minimum(gap,3)]
    assert [int((labels==x).sum()) for x in ('on_current','neighbour_1','neighbour_2','far')]==[284,234,216,1622]
    return labels


def raw_quantities(u,ref,sim,hom,cls,big):
    hard(np.all(ref!=0) and np.all(hom!=0) and np.all(sim!=0),'Zero raw-ratio denominator; cannot reproduce n1')
    s=sim/hom; q=(u/ref)/s-1; pred=ref*s
    vals={}
    for k in ('on_current','neighbour_1','neighbour_2'):
        vals['q_'+k+'_pct']=100*np.median(q[cls==k])
    vals['q_far_big_pct']=100*np.median(q[(cls=='far')&big]); vals['q_far_all_pct']=100*np.median(q[cls=='far'])
    vals['gain_median_big']=1+np.median(q[big]); vals['gain_ls_abs']=u@pred/(pred@pred); vals['gain_mean_relative_big']=1+np.mean(q[big])
    return vals


def alpha_quantities(u,ref,sim,hom,big,tag):
    alpha,a,b=gain_alpha(u,ref,sim,hom,big)
    x=sim[big]/hom[big]-1; y=u[big]/ref[big]; fit=a+b*x
    r2=1-np.sum((y-fit)**2)/np.sum((y-y.mean())**2)
    v={'alpha_'+tag:alpha,'R2_'+tag:r2}
    if tag=='saturated': v['a_saturated']=a
    return v


def stage_gain(inj,mpat,ref,cases,qr,ar):
    solver,mesh=build_fem(inj,mpat); hom=forward(solver,np.full(len(mesh.g),.745))
    sample=np.asarray(loadmat(file(SAMPLE),variable_names=['Uref'])['Uref'],float).reshape(-1)
    hard(sample.shape==(N,),'S03 reference shape mismatch')
    parity=np.max(abs(hom-sample))/np.max(abs(sample)); hard(parity<1e-9,'S03 reference parity mismatch '+str(parity))
    print(f'REV3_R_FEM_REFERENCE_PARITY_PASS={parity:.12g}',flush=True)
    cls=linear_classes(inj,mpat); cyc=channel_classes(inj,mpat); big=abs(ref)>=.05*max(abs(ref))
    assert int(((cls=='far')&big).sum())==659
    qrows=[]; arows=[]; diagnostics=[]
    for name,u,local_ref,gt,is_eval in cases:
        case=name.replace('DEV_P','train').replace('_',''); cohort='eval21' if is_eval else 'train4'
        hard(np.isfinite(u).all(),'Nonfinite voltage')
        nodal=gt_to_mesh_centroid_vote(gt,mesh)
        vs={}; av={}
        for tag,low,high in [('saturated',.00745,74.5),('middle',.075,5.5)]:
            # Per-phantom forward checkpoints are deterministic and input-locked by run_state.json.
            cache=OUT/'forward_cache'/f'{case}_{tag}.npy'
            seal=cache.with_suffix('.sha256')
            if cache.exists() and seal.exists():
                sim=np.load(cache,allow_pickle=False); hard(sim.shape==(N,) and np.isfinite(sim).all(),'Bad forward checkpoint '+case)
                hard(seal.read_text('utf-8').strip()==digest(cache),'Forward checkpoint hash mismatch '+case)
            else:
                sim=forward(solver,np.where(nodal==1,low,np.where(nodal==2,high,.745)))
                b=io.BytesIO(); np.save(b,sim,allow_pickle=False); atomic(cache,b.getvalue()); atomic(cache.with_suffix('.sha256'),(digest(cache)+'\n').encode())
            av.update(alpha_quantities(u,ref,sim,hom,big,tag))
            if tag=='saturated':
                vs=raw_quantities(u,ref,sim,hom,cls,big)
                cv=raw_quantities(u,ref,sim,hom,cyc,big)
                diagnostics.append(dict(case=case,cohort=cohort,local_reference_max_abs_delta=float(max(abs(local_ref-ref))),class_assignment_difference_count=int(np.sum(cls!=cyc)),**{'cyclic_'+k:float(v) for k,v in cv.items()}))
        compare_dict(qrows,cohort,case,vs,qr.get(case,{}),'n1 scenario A')
        compare_dict(arows,cohort,case,av,ar.get(case,{}),'n5 saturated/middle')
        print('REV3_R_FORWARD_CASE='+case,flush=True)
    for cohort in ('eval21','train4'):
        group=[r for r in qrows if r['cohort']==cohort and r['metric']=='gain_median_big']
        vals=[r['project_value'] for r in group]; refs=[r['reviewer_value'] for r in group]
        for label,fn in [('gain_min',min),('gain_max',max)]:
            qrows.append(comparison(cohort,'cohort',label,fn(vals),fn(refs) if all(x is not None for x in refs) else None,'n1 per-case rounded gains'))
    return qrows,arows,diagnostics,float(parity)


def gpu_logdet(a):
    l=torch.linalg.cholesky(a); return float((2*torch.log(torch.diagonal(l)).sum()).item())


def cpu_logdet(a):
    return float(2*np.log(np.diag(cholesky(a,lower=True,check_finite=False))).sum())


def stage_oed(inj,mpat,ref,refs):
    FWD,_,REG=vendor(); md=loadmat(file(MESH)); mesh=mesh_from_mat(md,''); mesh2=mesh_from_mat(md,'2')
    n=len(mesh.g); sigma=np.ones((n,1),np.float64); z=np.full((32,1),1e-6,np.float64)
    # Locked S04 / REV1-27 prior, noise, Jacobian and posterior precision formula.
    prior=REG.SMPrior(mesh.g,.115,.05**2,sigma); L=np.asarray(prior.L,np.float64)
    solver=FWD.EITFEM(mesh2,inj,mpat,np.ones((31,76),bool)); J=np.asarray(solver.Jacobian(sigma.copy(),z.copy()),np.float64)
    hard(J.shape==(N,n) and L.shape==(n,n) and np.isfinite(J).all() and np.isfinite(L).all(),'Bad OED matrices')
    variance=(.0005*abs(ref))**2+(.0001*max(abs(ref)))**2
    W=J*np.sqrt(1/variance)[:,None]
    lt=torch.as_tensor(L,device='cuda',dtype=torch.float64); wt=torch.as_tensor(W,device='cuda',dtype=torch.float64)
    reg=lt.T@lt
    # Same project precision evaluated on an actual 64-column, 128-row subset.
    w=W[:128,:64]; l=L[:,:64]; c=l.T@l+w.T@w
    cg=lt[:,:64].T@lt[:,:64]+wt[:128,:64].T@wt[:128,:64]
    assert np.allclose(cg.cpu().numpy(),c,rtol=1e-6,atol=1e-8)
    assert np.allclose(gpu_logdet(cg),cpu_logdet(c),rtol=1e-6,atol=1e-8)
    # Also verify on the full actual prior and full protocol to detect cancellation.
    full= gpu_logdet(reg+wt.T@wt); prior_ld=gpu_logdet(reg)
    cpu_reg=L.T@L; cpu_full=cpu_logdet(cpu_reg+W.T@W); cpu_prior=cpu_logdet(cpu_reg)
    assert np.allclose([full,prior_ld,full-prior_ld],[cpu_full,cpu_prior,cpu_full-cpu_prior],rtol=1e-6,atol=1e-8)
    print('REV3_R_OED_GPU_EQUIVALENCE_PASS',flush=True)
    rows=[comparison('protocol','full','full_information',full-prior_ld,refs.get('full_information'),'f2')]
    singles,pairs=compute_single_masks(sigma,inj,mpat)
    values={};
    for item in singles+pairs:
        mask=item['mask']; w=wt[torch.as_tensor(mask,device='cuda')]; value=full-gpu_logdet(reg+w.T@w)
        hard(value>=-1e-7,'Negative information loss'); values[item['id']]=value
        rows.append(comparison('protocol',item['id'],'OED_D',value,refs.get(item['id']),'f2'))
    for Lvl in range(1,8):
        mask,ninj=physical_mask(list(range(1,2*(Lvl-1)+1)),inj,mpat)
        assert mask.sum()==LEVEL_NVALID[Lvl-1]
        w=wt[torch.as_tensor(mask,device='cuda')]; value=full-gpu_logdet(reg+w.T@w)
        name=f'L{Lvl}'; rows.append(comparison('protocol',name,'OED_D',value,refs.get(name),'f2'))
        rows.append(comparison('protocol',name,'N_valid',mask.sum(),refs.get(name+'_N_valid'),'f2'))
    for group,items in [('sinks',[x for x in singles if x['role']=='injecting_sink']),('other_injecting',[x for x in singles if x['role']=='injecting_other']),('measuring_only',[x for x in singles if x['role']=='measuring_only']),('pairs_with_sink',[x for x in pairs if x['role']=='pair_contains_sink']),('pairs_without_sink',[x for x in pairs if x['role']=='pair_odd_even'])]:
        p=[values[x['id']] for x in items]; r=[refs.get(x['id']) for x in items]
        for label,fn in [('min',min),('max',max),('median',np.median)]:
            rows.append(comparison('protocol',group,label,fn(p),fn(r) if all(x is not None for x in r) else None,'f2 per-electrode rounded values'))
    return rows


def bootstrap_means(x,rng,stratified=False,B=BOOTS):
    # Use NumPy's seeded integer draws, then move the unchanged resampling computation to CUDA.
    x=np.asarray(x,np.float64); t=torch.as_tensor(x,device='cuda',dtype=torch.float64)
    if stratified:
        ids=rng.integers(0,3,(B,7,3)); offsets=np.arange(7)[None,:,None]*3; ids=(ids+offsets).reshape(B,21)
    else: ids=rng.integers(0,21,(B,21))
    y=t[torch.as_tensor(ids,device='cuda')].mean(dim=1)
    expected=x[ids[:64]].mean(axis=1)
    assert np.allclose(y[:64].cpu().numpy(),expected,rtol=1e-6,atol=1e-12)
    return y


def gpu_quantile(y,p):
    p=np.asarray(p,dtype=np.float64); z=torch.quantile(y,torch.as_tensor(p,device='cuda',dtype=torch.float64)).cpu().numpy()
    a=y[:64].cpu().numpy(); zg=torch.quantile(y[:64],torch.as_tensor(p,device='cuda',dtype=torch.float64)).cpu().numpy()
    assert np.allclose(zg,np.quantile(a,p),rtol=1e-6,atol=1e-12)
    return z


def bootstrap_stats(cl,bg):
    cl=np.asarray(cl,float); bg=np.asarray(bg,float); d=cl-bg
    hard(cl.shape==bg.shape==(21,) and np.isfinite(d).all(),'Bootstrap needs 21 paired phantoms')
    rng=np.random.default_rng(SEED); bm=bootstrap_means(d,rng); bs=bootstrap_means(d,rng,True)
    plo,phi=gpu_quantile(bm,[.025,.975]); slo,shi=gpu_quantile(bs,[.025,.975])
    # Exact project BCa copied above; only the small BCa adjustment remains CPU.
    # Move final quantiles to GPU, cross-check with the copied CPU routine.
    boot=bm.cpu().numpy(); jack=np.array([np.delete(d,i).mean() for i in range(21)])
    blo,bhi,z0,acc=bca_boot(float(d.mean()),boot,jack)
    prob=[]
    for a in (.025,.975):
        z=z0+float(ndtri(a)); prob.append(float(np.clip(ndtr(z0+z/(1-acc*z)),0,1)))
    bgpu=gpu_quantile(bm,prob); assert np.allclose(bgpu,[blo,bhi],rtol=1e-6,atol=1e-12); blo,bhi=bgpu
    half=stats.t.ppf(.975,20)*d.std(ddof=1)/np.sqrt(21)
    cm=bootstrap_means(cl,rng); cs=bootstrap_means(cl,rng,True)
    wu=float(np.diff(gpu_quantile(cm,[.025,.975]))[0]); ws=float(np.diff(gpu_quantile(cs,[.025,.975]))[0])
    v=dict(comparator_mean=cl.mean(),background_mean=bg.mean(),difference_mean=d.mean(),difference_sd=d.std(ddof=1),percentile_lo=plo,percentile_hi=phi,bca_lo=blo,bca_hi=bhi,t_lo=d.mean()-half,t_hi=d.mean()+half,stratified_lo=slo,stratified_hi=shi,margin_over_mean_pct=100*MARGIN/d.mean(),between_level_share=3*np.sum((cl.reshape(7,3).mean(1)-cl.mean())**2)/np.sum((cl-cl.mean())**2),comparator_width_unstratified=wu,comparator_width_stratified=ws,comparator_width_reduction_pct=100*(1-ws/wu))
    for label,lower in [('percentile',plo),('bca',blo),('stratified',slo)]:
        hard(lower!=0,'Zero margin denominator'); v['margin_over_lower_'+label+'_pct']=100*MARGIN/lower; v['half_lower_'+label]=lower/2
    return v,int(np.count_nonzero(boot==d.mean()))


def stage_bootstrap(inj,mpat,cases,refs):
    config=pd.read_csv(file(G4+'levels_config_scores.csv')); seeds=pd.read_csv(file(G4+'levels_per_seed_scores.csv'))
    computed=config_score(seeds); keys=['level','phantom','arm']
    check=config.merge(computed,on=keys,validate='one_to_one',suffixes=('_frozen','_recomputed'))
    hard(len(check)==126 and np.allclose(check.official_ktc_score_frozen,check.official_ktc_score_recomputed,rtol=0,atol=1e-12),'Frozen G4P seed aggregation mismatch')
    wide=config.pivot(index=['level','phantom'],columns='arm',values='official_ktc_score').sort_index(); hard(len(wide)==21,'G4P cohort mismatch')
    expected=json.loads(file(G4+'primary_result.json').read_text('utf-8'))['primary_mean21']
    for k in ('classical','S-CA'): assert abs(wide[k].mean()-expected[k])<1e-12
    battery=json.loads(file(BATTERY).read_text('utf-8')); mapping=pd.read_csv(file(MAP),dtype=str).set_index('mask_id').canonical_mask_id
    classic=pd.read_csv(file(CL)); level_ids={}
    for L in range(1,8):
        off=list(range(1,2*(L-1)+1)); m,_=physical_mask(off,inj,mpat)
        hit=[str(r['id']) for r in battery['masks'] if np.array_equal(physical_mask(r['E_off'],inj,mpat)[0],m)]
        ids=set(mapping.loc[hit]); hard(len(ids)==1,'Challenge mask map mismatch'); level_ids[L]=ids.pop()
    rev_classical=[]
    for (L,P),r in wide.iterrows():
        s=classic[(classic.level==L)&(classic.phantom==P)&(classic.mask_id==level_ids[L])].official_ktc_score
        hard(len(s)==1 and np.isfinite(float(s.iloc[0])),'REV-C classical row missing '+str((L,P)))
        rev_classical.append(float(s.iloc[0]))
    rev_classical=np.asarray(rev_classical,float)
    rev_delta=float(np.max(abs(rev_classical-wide['classical'].to_numpy())))
    print(f'REV3_R_REV_C_VS_G4P_CLASSICAL_MAX_ABS_DELTA={rev_delta:.12g}',flush=True)
    dev=pd.read_csv(file(SDEV)); sd=dev[dev.arm=='S-CA']; hard(len(sd)==84 and set(sd.seed)=={42,43,44} and sd[['seed','phantom','level']].drop_duplicates().shape[0]==84,'S-CA development audit mismatch')
    print('REV3_R_G4P_SEED_AGGREGATION_AND_REV_C_MASK_MAPPING_PASS',flush=True)
    import KTCScoring
    scorer_preflight(KTCScoring); engine=FastKTC(); bg=[]
    for name,u,r,gt,is_eval in cases:
        if is_eval: bg.append(engine.score(np.zeros(IMAGE_SHAPE,np.uint8),engine.truth_cache(gt)))
    bg=np.asarray(bg,float); rows=[]; diagnostics={}
    for arm,values in [('classical',wide['classical'].to_numpy()),('S-CA',wide['S-CA'].to_numpy()),('REV-C_classical',rev_classical)]:
        v,ties=bootstrap_stats(values,bg); diagnostics[arm]={'bca_exact_ties':ties}
        compare_dict(rows,'eval21' if arm=='classical' else 'supplemental',arm,v,refs if arm=='classical' else {},'n9' if arm=='classical' else 'none: supplemental comparator')
    diagnostics['REV_C_vs_G4P_max_abs_delta']=rev_delta
    score_rows=[dict(level=int(L),phantom=int(P),classical=float(r['classical']),S_CA=float(r['S-CA']),REV_C_classical=float(c),REV_C_minus_G4P=float(c-r['classical']),all_background=float(b)) for ((L,P),r),b,c in zip(wide.iterrows(),bg,rev_classical)]
    return rows,score_rows,diagnostics


def atomic(path,blob):
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',delete=False) as f:
        temp=Path(f.name); f.write(blob); f.flush(); os.fsync(f.fileno())
    try: os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def jsonwrite(path,obj):
    atomic(path,(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())


def csvwrite(path,rows):
    atomic(path,pd.DataFrame(rows).to_csv(index=False,float_format='%.16g').encode('utf-8'))


def fmt(v):
    return 'N/A' if v is None else f'{v:.4f}' if isinstance(v,(float,int)) else str(v)


def table_markdown(rows):
    fields=list(rows[0]); lines=['| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']
    lines += ['| '+' | '.join(fmt(r[k]).replace('|','/') for k in fields)+' |' for r in rows]
    return '\n'.join(lines)+'\n'


def verdict(rows):
    r=[x for x in rows if x['cohort']!='supplemental']; v={x['verdict'] for x in r}
    if 'disagree' in v: return 'disagree'
    if 'not available' in v: return 'not available'
    return 'agree within 20 %' if 'agree within 20 %' in v else 'agree within 5 %'


def ranking_audit(q,a,o):
    rows=[]
    def assess(label,rr):
        p=np.array([r['project_value'] for r in rr]); v=[r['reviewer_value'] for r in rr]
        if len(rr)<2 or any(x is None for x in v): return
        v=np.array(v,float); ii,jj=np.triu_indices(len(p),1); x=np.sign(p[ii]-p[jj]); y=np.sign(v[ii]-v[jj]); use=y!=0
        agree=float(np.mean(x[use]==y[use])) if use.any() else None
        t=stats.kendalltau(p,v).statistic; tau=float(t) if np.isfinite(t) else None
        rows.append(dict(metric=label,non_tied_reviewer_pairs=int(use.sum()),pairwise_order_agreement=agree,kendall_tau=tau,order_status='agree' if agree==1 else 'disagree' if agree is not None else 'not available'))
    for rr,prefix in [(q,'q'),(a,'alpha')]:
        for cohort in ('eval21','train4'):
            subset=[r for r in rr if r['cohort']==cohort and r['case']!='cohort']
            for m in sorted({r['metric'] for r in subset}): assess(prefix+'_'+cohort+'_'+m,[r for r in subset if r['metric']==m])
            if prefix=='q':
                for case in sorted({r['case'] for r in subset}): assess('q_class_order_'+case,[r for r in subset if r['case']==case and r['metric'] in ('q_on_current_pct','q_neighbour_1_pct','q_neighbour_2_pct','q_far_big_pct')])
    for name,pat in [('OED_single',r'E\d+'),('OED_pair',r'E\d+_E\d+'),('OED_challenge',r'L[1-7]')]:
        assess(name,[r for r in o if r['metric']=='OED_D' and re.fullmatch(pat,r['case'])])
    assess('OED_role_median',[r for r in o if r['case'] in ('sinks','other_injecting','measuring_only') and r['metric']=='median'])
    return rows


def self_test(logs):
    q,a,o,b=parse_references(logs)
    assert len(q)==len(a)==25 and len(o)==79 and len(b)==23,(len(q),len(a),len(o),len(b))
    assert q['train4']['q_on_current_pct']==-7.75 and q['L7P1']['q_on_current_pct']==-7.98
    assert a['L2P2']['alpha_saturated']==1.24 and a['L2P2']['alpha_middle']==1.85
    assert o['full_information']==423.9 and o['E32_E1']==34.9 and o['L7']==176.6
    assert b['difference_mean']==.1705 and b['bca_lo']==.061
    # Synthetic ratio with known scalar gain and regression slope.
    x=np.linspace(-.2,.2,N); hom=np.ones(N); sim=1+x; ref=np.ones(N); u=.95*sim
    cls=np.resize(np.array(['on_current','neighbour_1','neighbour_2','far']),N); big=np.ones(N,bool)
    v=raw_quantities(u,ref,sim,hom,cls,big); assert np.allclose([v[k] for k in v if k.startswith('q_')],-5,rtol=1e-12)
    assert abs(v['gain_median_big']-.95)<1e-12
    v=alpha_quantities(u,ref,sim,hom,big,'saturated'); assert np.allclose([v['alpha_saturated'],v['R2_saturated'],v['a_saturated']],[1,1,.95])
    # All bootstrap branches and CPU/GPU parity on synthetic data.
    z=np.linspace(.3,.9,21); bb=np.full(21,.2); v,_=bootstrap_stats(z,bb)
    assert abs(v['difference_mean']-.4)<1e-12 and v['percentile_lo']<.4<v['percentile_hi']
    r=np.random.default_rng(42).normal(size=(20,8)); p=np.eye(8)+r.T@r
    assert np.allclose(gpu_logdet(torch.as_tensor(p,device='cuda')),cpu_logdet(p),rtol=1e-6)
    assert comparison('eval21','x','x',1.1,1,'synthetic')['verdict']=='agree within 20 %'
    assert comparison('eval21','x','x',0,0,'synthetic')['verdict']=='agree within 5 %'
    print('REV3_R_SELF_TEST_PASS',flush=True)


def checkpoint(stage,fn):
    path=OUT/(stage+'_checkpoint.json'); seal=path.with_suffix('.sha256')
    if path.exists() and seal.exists():
        hard(seal.read_text('utf-8').strip()==digest(path),'Stage checkpoint SHA mismatch '+stage)
        print('REV3_R_STAGE_REUSED='+stage,flush=True); return json.loads(path.read_text('utf-8'))
    # Incomplete stage metadata can be regenerated, never reuse an unsealed result.
    result=fn(); jsonwrite(path,result); atomic(seal,(digest(path)+'\n').encode()); return result


def trace_outputs(files):
    lines=['# REV3-R run-local NUMBER_TRACE','', '| value | metric | split (sim-val / sim-test / KTC-train4 / KTC-eval21) | source file (path) | SHA256 | script@SHA | date |','|---|---|---|---|---|---|---|']
    sc=digest(Path(__file__)); date=utc()[:10]
    for filename,rows in files.items():
        path=OUT/filename; h=digest(path)
        for idx,r in enumerate(rows,1):
            for k,v in r.items():
                if isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v):
                    metric=f'{filename}[{idx}].{k}'; cohort=r.get('cohort','KTC-eval21 / protocol as applicable')
                    lines.append(f'| {v:.16g} | {metric} | {cohort} | {path.relative_to(ROOT).as_posix()} | {h} | 03_scripts/{Path(__file__).name}@{sc} | {date} |')
    atomic(OUT/'NUMBER_TRACE.md',('\n'.join(lines)+'\n').encode())


def registry(manifest_sha):
    path=ROOT/'RUN_REGISTRY.md'; s=path.read_text('utf-8')
    if f'| {RUN_NAME} |' in s: return
    line=f'| {RUN_NAME} | D-REV3-R (post hoc) | 03_scripts/{Path(__file__).name}@{digest(Path(__file__))} | SEALED_SHA256_MANIFEST@{manifest_sha} | 2026 (bootstrap) | 04_runs/{RUN_NAME}/ | COMPLETE | {utc()[:10]} |'
    with path.open('a',encoding='utf-8',newline='\n') as f:
        if not s.endswith('\n'): f.write('\n')
        if DIRECTIVE not in s: f.write(DIRECTIVE+'\n')
        f.write(line+'\n')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--preflight',action='store_true'); parser.add_argument('--resume',action='store_true'); args=parser.parse_args()
    hard(sum([args.self_test,args.preflight,args.resume])<=1,'Choose one mode')
    hard(Path(__file__).resolve()==(ROOT/'03_scripts/42_rev3_reviewer_check.py').resolve(),'Install under 03_scripts')
    hard(torch.cuda.is_available(),'CUDA required')
    print(f'torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} device=cuda',flush=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    logs=reference_logs()
    if args.self_test: self_test(logs); return
    hashes=preflight(); refs=parse_references(logs)
    if args.preflight:
        hard(not OUT.exists(),'Run directory exists; use --resume for an incomplete run')
        print('REV3_R_PREFLIGHT_PASS sealed_hash_only=True no_output_written=True',flush=True); return
    statepath=OUT/'run_state.json'; sc=digest(Path(__file__))
    if OUT.exists():
        hard(args.resume and statepath.is_file() and not (OUT/'provenance.json').exists(),'Output exists; resume only incomplete run')
        state=json.loads(statepath.read_text('utf-8')); hard(state['input_sha256']==hashes and state['script_sha256']==sc,'Resume input/script changed')
    else:
        hard(not args.resume,'Cannot resume absent run'); OUT.mkdir(parents=True,exist_ok=False)
        state={'start_utc':utc(),'input_sha256':hashes,'script_sha256':sc}; jsonwrite(statepath,state)
    (OUT/'forward_cache').mkdir(exist_ok=True)
    inj,mpat,ref,cases=data_cases()
    q,a,gd,parity=checkpoint('gain_alpha',lambda:stage_gain(inj,mpat,ref,cases,refs[0],refs[1]))
    o=checkpoint('oed',lambda:stage_oed(inj,mpat,ref,refs[2]))
    # Import vendor again even when both prior stages were resumed from checkpoints.
    vendor()
    b,scores,bd=checkpoint('bootstrap',lambda:stage_bootstrap(inj,mpat,cases,refs[3]))
    rank=ranking_audit(q,a,o)
    tables={'residual_gain.csv':q,'alpha.csv':a,'oed.csv':o,'margin_bootstrap.csv':b,'raw_diagnostics.csv':gd,'phantom_scores.csv':scores,'ranking_audit.csv':rank}
    for k,v in tables.items(): csvwrite(OUT/k,v)
    lines=['# REV3-R independent comparison','',ANALYSIS_TYPE,'',
           'Main cohort: KTC-eval21. Training phantoms are separate. Relative differences use rounded reviewer log values; very small reviewer values can inflate the percentage. Raw ratios are intentionally not R1 normalized. No model was refitted. Reviewer reference logs are the attached expected logs. G4P classical is the primary comparator; REV-C classical and S-CA are reported separately, with no pooling or substitution.','',
           'Potential differences: dense quadratic versus reviewer linear-triangle FEM, nodal GT vote versus element labels, sparse S04 OED versus reviewer dense OED, reviewer reconstruction versus project comparator. Rankings are reported separately; these methodological differences are candidates, not proven causal explanations.','']
    for name,rr in [('residual_gain',q),('alpha',a),('oed',o),('margin_bootstrap',b)]:
        lines += ['## '+name, '',table_markdown(rr),'Verdict (all matched rows, worst row): **'+verdict(rr)+'**','']
        if name in ('residual_gain','alpha'):
            for cohort in ('eval21','train4'):
                lines += [cohort+' verdict: **'+verdict([r for r in rr if r['cohort']==cohort])+'**','']
    lines += ['## Ranking audit','',table_markdown(rank),'## Additional diagnostics','',table_markdown(gd),'## Bootstrap inputs','',table_markdown(scores)]
    atomic(OUT/'comparison.md',('\n'.join(lines)+'\n').encode())
    summary={'reference_parity':parity,'bootstrap_B':BOOTS,'bootstrap_seed':SEED,'margin':MARGIN,'bootstrap_diagnostics':bd,'verdicts':{k:verdict(v) for k,v in [('residual_gain',q),('alpha',a),('oed',o),('margin_bootstrap',b)]}}
    jsonwrite(OUT/'summary.json',summary)
    extra=[{'metric':'reference_parity','value':parity},{'metric':'bootstrap_B','value':BOOTS},{'metric':'bootstrap_seed','value':SEED},{'metric':'margin','value':MARGIN}]
    for key,value in bd.items():
        extra.append({'metric':key+'.bca_exact_ties' if isinstance(value,dict) else key,'value':value['bca_exact_ties'] if isinstance(value,dict) else value})
    csvwrite(OUT/'summary_numeric.csv',extra); trace_outputs({**tables,'summary_numeric.csv':extra})
    # Verify all source inputs remain unchanged after computation, without reading GT through an alternate loader.
    for rel,h in hashes.items(): hard(digest(ROOT/rel)==h,'Input modified during run '+rel)
    registry(hashes[MANIFEST]); jsonwrite(OUT/'provenance.json',{**state,'end_utc':utc(),'analysis_type':ANALYSIS_TYPE,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'device':'cuda','bootstrap_seed':SEED,'output_sha256':{p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='provenance.json'},'notes':'Read-only sealed files; raw gain diagnostic; frozen score reuse; reviewer code not executed.'})
    print('=== REV3-R SUMMARY ===',flush=True)
    print('=== REV3 SUMMARY EAG_REV3_R_check ===',flush=True)
    print(f'B={BOOTS:.4f} seed={SEED:.4f} margin={MARGIN:.4f} FEM_reference_parity={parity:.4f}',flush=True)
    for k in ('residual_gain.csv','alpha.csv','oed.csv','margin_bootstrap.csv'):
        print(k,flush=True)
        for r in tables[k]:
            print(' | '.join(fmt(r[z]) for z in ('cohort','case','metric','project_value','reviewer_value','relative_difference_pct','verdict')),flush=True)
        print('VERDICT='+verdict(tables[k]),flush=True)
        if k in ('residual_gain.csv','alpha.csv'):
            for cohort in ('eval21','train4'):
                print(cohort+'_VERDICT='+verdict([r for r in tables[k] if r['cohort']==cohort]),flush=True)
    for r in rank: print('RANKING | '+' | '.join(fmt(v) for v in r.values()),flush=True)
    for r in extra: print('SUMMARY_NUMERIC | '+r['metric']+' | '+fmt(r['value']),flush=True)
    print('REV3_R_RUN_COMPLETE (completion is not scientific agreement)',flush=True)


if __name__=='__main__':
    main()
