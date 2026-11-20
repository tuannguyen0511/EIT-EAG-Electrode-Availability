#!/usr/bin/env python3
"""EIT_EAG / REV2-D. CPU-only post-hoc frozen-prediction analysis.
No learning, no sealed-data model selection, no modification of frozen inputs.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for _env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(_env,'4')
import argparse, csv, hashlib, json, math, re, shutil, sys, time, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat
from scipy.fft import rfft2,irfft2,next_fast_len
from scipy.signal import fftconvolve
from scipy.special import ndtr,ndtri
from scipy.linalg import solve
from patsy import dmatrix

ROOT=Path(__file__).resolve().parents[1]
SCRIPT='03_scripts/34b_rev2_stats_hf2.py'
OUT=ROOT/'04_runs/EAG_REV2_D_stats'
KTC_REL='01_data_real/REAL03_KTC2023'
GT_REL='01_data_real/REAL03_KTC2023_GT_versions'
GT_ORIGINAL_ROOT=KTC_REL
VENDOR_REL='03_scripts/ktc_vendor'
TRAIN_REL=KTC_REL+'/Codes_Python/Codes_Python/TrainingData'
SEALED_MANIFEST_REL=KTC_REL+'/SHA256_MANIFEST.txt'
BATTERY_REL='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP_REL='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
G4P='04_runs/EAG_G4P'
CLASSICAL='04_runs/EAG_REV_C_classical'
SCORES='04_runs/EAG_S_eval'
E3='04_runs/EAG_REV_D_eval/e3'
OED='04_runs/EAG_S04_oed/oed_battery_v1.parquet'
FAMILIES=('C','D','P','R')
SEEDS=(42,43,44)
S_ARMS=('S-CA','S-B','S-T')
N=2356
IMAGE_SHAPE=(256,256)
LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
RADIUS=.115
PERMS=10000
BOOTS=10000
ANALYSIS_TYPE='post hoc (REV2), no model selection on sealed data'
SOURCE_SHA={'03_scripts/26_rev_stats.py':'44c712d0a2a91c60f6a83a3e5f04c3bebd6cf4d4d5ecc20809d17769f2377546',
            '03_scripts/28_rev_classical_masks.py':'0d2585c5d19d6a3aaa683c16251cc6fac43163b993283f20cf640f4c32e3bad2',
            '03_scripts/16b_s_evaluate.py':'d961818e41a40418e7a14f283eb38b36c6dcdec12b75b58c24c1e72572c8185a',
            '03_scripts/17_g4p_sealed_test.py':'28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa'}
INPUT_SHA={}
GT_SHA={}
NOT_AVAILABLE=[]

def hard(ok,msg):
    if not bool(ok):raise RuntimeError('REV2_D_HARD_STOP: '+str(msg))

def utc():return datetime.now(timezone.utc).isoformat()

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def rpath(relative,sealed=False):
    hard(not Path(relative).is_absolute(),'Absolute relative input path')
    p=(ROOT/relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()),'Path escaped project')
    contains=any('evaluationdata' in x.lower() for x in p.parts)
    hard(contains==sealed,'Invalid sealed/nonsealed input: '+relative)
    return p

def read(rel,expected=None):
    p=(ROOT/rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()) and p.is_file(),'Missing/unsafe input: '+rel)
    sha=digest(p)
    hard(expected is None or sha==expected,'Input SHA mismatch: '+rel)
    prev=INPUT_SHA.get(rel)
    hard(prev is None or prev==sha,'Input changed during execution: '+rel)
    INPUT_SHA[rel]=sha
    return p

def atomic(path,data):
    path=Path(path)
    hard(path.parent.is_dir(),'Output folder not created: '+str(path))
    hard(not path.exists(),'Refuse overwrite: '+str(path))
    temp=path.with_name(path.name+'.pending')
    hard(not temp.exists(),'Stale pending output: '+str(temp))
    try:
        with temp.open('xb') as f:
            f.write(data)
            f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)

def emit(name,value):
    p=OUT/name
    if isinstance(value,pd.DataFrame):body=value.to_csv(index=False,float_format='%.16g').encode('utf-8')
    else:body=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')
    atomic(p,body)
    atomic(p.with_name(p.name+'.sha256'),(digest(p)+'\n').encode('ascii'))
    print('REV2_D_OUTPUT='+name+' SHA='+digest(p)[:16],flush=True)

def case_keys():return [f'L{L}_P{p}' for L in range(1,8) for p in range(1,4)]

def keys25():return [f'DEV_P{p}' for p in range(1,5)]+case_keys()

def gt_rel(key):
    if key.startswith('DEV_P'):
        return f'Codes_Python/Codes_Python/GroundTruths/true{int(key[-1])}.mat'
    L,p=map(int,re.fullmatch(r'L([1-7])_P([1-3])',key).groups())
    return f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{p}_true.mat'

# SOURCE_COPY_BLOCK: verbatim KTC scorer and source helpers are inserted below by the packaging builder.

import importlib.util,types
from collections import OrderedDict
AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)

# G4P_LOCKED_COPY label_image
def label_image(x, name):
    img = np.asarray(x)
    hard(img.shape == IMAGE_SHAPE and np.isfinite(img).all() and
         np.isin(img, (0, 1, 2)).all(), f'Invalid 256x256 GT: {name}')
    return img.astype(np.uint8)


# G4P_LOCKED_COPY parse_manifest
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


# G4P_LOCKED_COPY sealed_names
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


# G4P_LOCKED_COPY v2356
def v2356(x, label, used=None):
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    hard(arr.shape == (N,), f'{label} must have exactly {N} channels')
    check = arr if used is None else arr[np.asarray(used, dtype=bool)]
    hard(np.all(np.isfinite(check)), f'{label} has nonfinite retained channels')
    return arr


# G4P_LOCKED_COPY oncurrent
def oncurrent(inj, mpat):
    current = [set(np.flatnonzero(inj[:, i]).tolist()) for i in range(76)]
    measures = [set(np.flatnonzero(mpat[:, j]).tolist()) for j in range(31)]
    hard(all(len(s) == 2 and all(e % 2 == 0 for e in s) for s in current),
         'Injection protocol expected two odd-index electrodes')
    hard(all(len(s) == 2 for s in measures), 'Measurement protocol expected two electrodes')
    result = np.array([bool(a & b) for a in current for b in measures], bool)
    hard(result.shape == (N,) and int(result.sum()) == 284, 'On-current count is not 284')
    return result


# G4P_LOCKED_COPY physical_mask
def physical_mask(inj, mpat, electrodes_off):
    off = np.asarray(electrodes_off, dtype=int).reshape(-1)
    hard(len(np.unique(off)) == len(off) and
         np.all((off >= 1) & (off <= 32)), 'Invalid one-based E_off')
    inj_ok = np.ones(76, bool)
    meas_ok = np.ones(31, bool)
    for e in off:
        inj_ok &= ~(inj[e-1] != 0)
        meas_ok &= ~(mpat[e-1] != 0)
    return (inj_ok[:, None] & meas_ok[None, :]).reshape(N)


# G4P_LOCKED_COPY fixed_masks
def fixed_masks(inj, mpat):
    result = {}
    for level in range(1, 8):
        m = physical_mask(inj, mpat, list(range(1, 2*(level-1)+1)))
        hard(m.sum() == LEVEL_NVALID[level-1], f'Physical level {level} N_valid mismatch')
        result[level] = m
    return result


# G4P_LOCKED_COPY canonical_masks
def canonical_masks(inj, mpat):
    battery = json.loads(rpath(BATTERY_REL).read_text('utf-8'))
    hard(len(battery['masks']) == 196 and battery['n_masks'] == 196,
         'Battery must have 196 masks')
    mapping = pd.read_csv(rpath(MAP_REL), dtype=str)
    hard(list(mapping.columns) == ['mask_id', 'mask_hash', 'canonical_mask_id'] and
         len(mapping) == 196, 'Frozen canonical mapping malformed')
    idx = {r.mask_id: (r.mask_hash, r.canonical_mask_id)
           for r in mapping.itertuples(index=False)}
    hard(len(idx) == 196, 'Duplicate mapping entries')
    unique = OrderedDict()
    for item in battery['masks']:
        mid = str(item['id'])
        off = list(map(int, item['E_off']))
        m = physical_mask(inj, mpat, off)
        expected_hash = hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest()
        hard(m.sum() == int(item['N_valid']) and len(off) == int(item['k']) and
             item['family'] in FAMILIES, f'Mask metadata mismatch: {mid}')
        if expected_hash not in unique:
            unique[expected_hash] = {'mask_id': mid, 'family': str(item['family']),
                                     'k': int(item['k']), 'N_valid': int(m.sum()),
                                     'mask_hash': expected_hash, 'mask': m}
        hard(idx.get(mid) == (expected_hash, unique[expected_hash]['mask_id']),
             f'Frozen mask map mismatch: {mid}')
    items = list(unique.values())
    hard(len(items) == 168 and
         sum(i['mask_id'] == 'M121' and i['N_valid'] == 0 for i in items) == 1,
         '168 unique masks with one all-zero M121 required')
    print('G4P_MASK_IDENTITY_196_168_PASS', flush=True)
    return items


# G4P_LOCKED_COPY load_vendor
def load_vendor():
    vendor = rpath(VENDOR_REL)
    sys.path.insert(0, str(vendor))
    if ('KTCcircmesh' not in sys.modules and
            importlib.util.find_spec('KTCcircmesh') is None):
        text = (vendor / 'KTCMeshing.py').read_text(encoding='utf-8-sig')
        match = re.search(r'(?m)^\s*import KTCcircmesh\s*(?:#.*)?$', text)
        hard(match is not None and
             'KTCcircmesh' not in text[:match.start()] + text[match.end():],
             'KTCcircmesh is a required vendor dependency; refusing shim')
        sys.modules['KTCcircmesh'] = types.ModuleType('KTCcircmesh')
        print('G4P_UNUSED_CIRCMESH_SHIM_PASS', flush=True)
    import KTCFwd
    import KTCMeshing
    import KTCRegularization
    import KTCScoring
    import KTCAux
    return KTCFwd, KTCMeshing, KTCRegularization, KTCScoring, KTCAux


# G4P_LOCKED_COPY mesh_from_mat
def mesh_from_mat(data, suffix, KTCMeshing):
    if suffix == '':
        hkey, gkey, fkey = 'H', 'g', 'elfaces'
        ekey, nkey, tkey = 'ElementE', 'Node', 'Element'
    else:
        hkey, gkey, fkey = 'H2', 'g2', 'elfaces2'
        ekey, nkey, tkey = 'Element2E', 'Node2', 'Element2'
    H = data[hkey]
    g = data[gkey]
    elfaces = data[fkey][0].tolist()
    element_t = data[tkey]['Topology'].tolist()
    for k in range(len(element_t)):
        element_t[k] = element_t[k][0].flatten()
    element_e = data[ekey].tolist()
    for k in range(len(element_e)):
        if len(element_e[k][0]) > 0:
            v = element_e[k][0][0]
            element_e[k] = [v[0], v[1:len(v)]]
        else:
            element_e[k] = []
    node_c, node_e = data[nkey]['Coordinate'], data[nkey]['ElementConnection']
    nodes = [KTCMeshing.NODE(x[0].flatten(), []) for x in node_c]
    for k in range(len(node_c)):
        nodes[k].ElementConnection = node_e[k][0].flatten()
    elements = [KTCMeshing.ELEMENT(k, []) for k in element_t]
    for k in range(len(element_t)):
        elements[k].Electrode = element_e[k]
    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)


# G4P_LOCKED_COPY otsu2_official
def otsu2_official(image, scorer):
    level, x = scorer.Otsu2(image.flatten(), 256, 7)
    result = np.zeros_like(image)
    ind0 = image < x[level[0]]
    ind1 = np.logical_and(image >= x[level[0]], image <= x[level[1]])
    ind2 = image > x[level[1]]
    counts = [np.count_nonzero(ind0), np.count_nonzero(ind1), np.count_nonzero(ind2)]
    bgclass = counts.index(max(counts))
    if bgclass == 0:
        result[ind1] = 2
        result[ind2] = 2
    elif bgclass == 1:
        result[ind0] = 1
        result[ind2] = 2
    elif bgclass == 2:
        result[ind0] = 1
        result[ind1] = 1
    return label_image(result, 'classical Otsu2')


# G4P_LOCKED_COPY Classical
class Classical:
    """Exact S01/S08 linearized KTC normal equations with fixed mesh/priors."""
    def __init__(self, inj, mpat, KTCFwd, KTCMeshing,
                 KTCRegularization, scorer, KTCAux):
        data = loadmat(rpath(VENDOR_REL + '/Mesh_sparse.mat'))
        self.mesh = mesh_from_mat(data, '', KTCMeshing)
        mesh2 = mesh_from_mat(data, '2', KTCMeshing)
        hard(len(mesh2.elfaces) == 32, 'KTC mesh electrode count incorrect')
        self.sigma0 = np.ones((len(self.mesh.g), 1))
        self.z = np.full((32, 1), 1e-6)
        self.solver = KTCFwd.EITFEM(mesh2, inj, mpat,
                                    np.ones((31, 76), dtype=bool))
        prior = KTCRegularization.SMPrior(self.mesh.g, 0.115, 0.05**2,
                                          self.sigma0)
        self.reg = prior.L.T @ prior.L
        # Vendor EITFEM.Jacobian uses the forward-state fields initialized by
        # SolveForward. Official main.py and S01 perform this call first.
        baseline = np.asarray(self.solver.SolveForward(self.sigma0.copy(), self.z.copy()))
        hard(baseline.size == N and np.isfinite(baseline).all(),
             'Official FEM forward-state initialization failed')
        self.jac = np.asarray(self.solver.Jacobian(self.sigma0.copy(), self.z.copy()))
        hard(self.jac.shape == (N, len(self.mesh.g)), 'Official Jacobian invalid')
        self.scorer = scorer
        self.aux = KTCAux

    def weights(self, ref):
        self.solver.SetInvGamma(0.05, 0.01, ref.reshape(-1, 1))
        w = np.asarray(self.solver.InvGamma_n.diagonal()).reshape(-1)
        hard(w.shape == (N,) and np.isfinite(w).all() and np.all(w > 0),
             'Official inverse noise weights invalid')
        return w

    def predict_many(self, ref, voltages, mask, weights=None):
        hard(mask.shape == (N,), 'Classical mask shape invalid')
        if not mask.any():
            return [np.zeros(IMAGE_SHAPE, np.uint8) for _ in voltages]
        w = self.weights(ref) if weights is None else weights
        Jm = self.jac[mask, :]
        wm = w[mask]
        A = Jm.T @ (wm[:, None] * Jm) + self.reg
        rhs = np.column_stack([Jm.T @ (wm * (v[mask] - ref[mask]))
                                for v in voltages])
        # The official S01 uses np.linalg.solve with the same matrix equation.
        reconstructed = np.linalg.solve(A, rhs)
        output = []
        for i in range(len(voltages)):
            img = self.aux.interpolateRecoToPixGrid(reconstructed[:, i:i+1], self.mesh)
            output.append(otsu2_official(img, self.scorer))
        return output


# G4P_LOCKED_COPY FastKTC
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


# G4P_LOCKED_COPY scorer_preflight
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


N_PERM=PERMS

# REV1_LOCKED_COPY grouped_center
def grouped_center(a, k):
    a=np.asarray(a,float)
    s=pd.Series(a)
    centered = a-s.groupby(np.asarray(k)).transform('mean').to_numpy(float)
    assert np.allclose(pd.DataFrame({'k':k,'v':centered}).groupby('k').v.mean(),0,atol=1e-12)
    return centered


# REV1_LOCKED_COPY corr
def corr(x,y):
    r=float(stats.spearmanr(x,y).statistic)
    hard(np.isfinite(r),'Undefined Spearman coefficient')
    return r


# REV1_LOCKED_COPY partial_spearman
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


# REV1_LOCKED_COPY perm_delta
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


# REV1_LOCKED_COPY holm
def holm(ps):
    values=np.asarray(ps,float);order=np.argsort(values,kind='stable');res=np.empty(len(values),float)
    previous=0.0
    for rank,i in enumerate(order):
        previous=max(previous,min(1.0,(len(values)-rank)*values[i]))
        res[i]=previous
    return res



def gt_image(version,key):
    rel=f'{GT_REL}/{version}/{gt_rel(key)}'
    d=loadmat(read(rel,GT_SHA.get(rel)),variable_names=('truth',))
    hard('truth' in d, 'Missing GT truth: '+rel)
    return label_image(d['truth'],rel)

def original_image(key):
    rel=f'{KTC_REL}/{gt_rel(key)}'
    d=loadmat(read(rel,GT_SHA.get(rel)),variable_names=('truth',))
    hard('truth' in d,'Missing original GT truth '+rel)
    return label_image(d['truth'],rel)

def class_components(engine,pred,cache):
    results=[]
    for cls,(truth,mt,vt) in zip((2,1),cache):
        reco=(pred==cls).astype(np.float64)
        mr=engine.conv(reco)/engine.correction
        vr=mr-mr*mr
        cov=engine.conv(truth*reco)/engine.correction-mt*mr
        ss=(2*mt*mr+1e-4)*(2*cov+9e-4)/((mt*mt+mr*mr+1e-4)*(vt+vr+9e-4))
        results.append(float(np.mean(ss)))
    hard(np.isfinite(results).all(),'Nonfinite KTC class components')
    return results

def exact_level_models(lock):
    order=lock.get('level_order')
    hard(isinstance(order,list) and len(order)==12 and order[-1]=='classical','Unexpected G4P level model order')
    return order

def exact_mask_models(lock):
    order=lock.get('model_order')
    hard(isinstance(order,list) and len(order)==11,'Unexpected G4P mask model order')
    return order

def sealed_preflight():
    hard(ROOT.name=='EIT_EAG' and (ROOT/'03_scripts').is_dir() and
         (ROOT/'04_runs/EAG_G4P/predictions_lock.json').is_file(),
         'PROJECT_CONTEXT_MISMATCH EIT_EAG / REV2-D')
    for rel,h in SOURCE_SHA.items():read(rel,h)
    man,man_sha=parse_manifest()
    INPUT_SHA[SEALED_MANIFEST_REL]=man_sha
    primary,truth,full=sealed_names()
    for rel in primary+truth+full:
        if rel in full and not (ROOT/KTC_REL/rel).is_file():
            hard(False,'Full sealed file missing: '+rel)
        hard(rel in man,'Missing manifest entry '+rel)
        read(KTC_REL+'/'+rel,man[rel])
    hard(len(primary)+len(truth)+len(full)==77,'Sealed input count differs from 77')
    for version,record in [('v2',10418802),('v3',10986692)]:
        mrel=f'{GT_REL}/{version}/SOURCE_MANIFEST.json'
        manifest=json.loads(read(mrel).read_text('utf-8'))
        hard(manifest['project_id']=='EIT_EAG' and manifest['source_record_id']==record and
             manifest['source_version']==version,'GT source manifest identity mismatch '+version)
        rec=manifest.get('ground_truths',{})
        hard(set(rec)==set(keys25()),'GT receipt does not contain 25 cases '+version)
        for key in keys25():
            rr=rec[key]['relative_path'];hard(rr==gt_rel(key),'GT path mismatch '+key)
            rel=f'{GT_REL}/{version}/{rr}'
            GT_SHA[rel]=rec[key]['sha256']
            read(rel,GT_SHA[rel])
    # Hash the original development GTs as well as the 21 sealed evaluation GTs.
    # The sealed loop above read evaluation GTs only; development GTs were absent
    # from INPUT_SHA and caused KeyError at the identity gate.
    for key in keys25():
        read(f'{KTC_REL}/{gt_rel(key)}')
    hard(all(f'{KTC_REL}/{gt_rel(key)}' in INPUT_SHA for key in keys25()),
         'Original GT SHA coverage not 25/25')
    print('REV2_D_HF1_ORIGINAL_GT_SHA_PASS=25/25', flush=True)
    # Identity of original GT is v3, established for all 25 in the staging audit.
    for key in keys25():
        orig=f'{KTC_REL}/{gt_rel(key)}'
        v2=f'{GT_REL}/v2/{gt_rel(key)}'
        v3=f'{GT_REL}/v3/{gt_rel(key)}'
        hard(INPUT_SHA[orig]==INPUT_SHA[v3], 'Original GT not matching v3 '+key)
        hard(INPUT_SHA[orig]!=INPUT_SHA[v2], 'v2/v3 GT not distinct '+key)
    lock=json.loads(read(G4P+'/predictions_lock.json').read_text('utf-8'))
    hard(lock.get('status')=='PREDICTIONS_LOCKED' and lock.get('full_ok') is True,
         'Frozen G4P prediction lock not full/locked')
    lv=exact_level_models(lock);mm=exact_mask_models(lock)
    for rel,key in [('predictions_levels.npz','predictions_levels_sha256'),
                    ('predictions_masks.npz','predictions_masks_sha256')]:
        read(G4P+'/'+rel,lock[key])
    hard(len(lock['mask_ids'])==168 and len(lock['arbitrary_scope'])==21 and
         len(lock['level_archive_members'])==21,'G4P locked scope invalid')
    mandatory=[CLASSICAL+'/classical_predictions_masks.npz',
               CLASSICAL+'/classical_mask_scores.csv',
               G4P+'/levels_per_seed_scores.csv',G4P+'/masks_per_seed_scores.csv',
               OED,MAP_REL,BATTERY_REL]
    mandatory+= [f'{SCORES}/sim_scores_S-CA_s{s}.parquet' for s in SEEDS]
    for rel in mandatory:read(rel)
    with zipfile.ZipFile(ROOT/CLASSICAL/'classical_predictions_masks.npz') as z:
        hard(set(z.namelist())=={f'CLASSICAL_{x}.npy' for x in case_keys()},
             'Classical archive names mismatch')
        hard(z.testzip() is None,'Classical NPZ CRC failure')
    if (ROOT/E3).is_dir():
        for p in sorted((ROOT/E3).glob('*')):
            if p.is_file():read(str(p.relative_to(ROOT)))
    print('REV2_D_PREFLIGHT_PASS sealed=77 gt=50 originals_match_v3=25 models_level=12 models_mask=11',flush=True)
    return lock

def partition_mask_score_table(masks, lock):
    """Partition frozen G4P masks: 11 models for 21 cases + L1 classical addendum.

    The official G4P score stage writes a classical recovery for only three
    level-1 cases into masks_per_seed_scores.csv, while REV_C separately writes
    all 21 classical cases. Do not double-count these historical L1 rows.
    """
    model_order=exact_mask_models(lock)
    mask_ids=list(lock['mask_ids'])
    hard(len(mask_ids)==168 and len(set(mask_ids))==168,
         'Frozen G4P canonical mask identity invalid')
    needed={'level','phantom','model','mask_id','official_ktc_score'}
    hard(needed.issubset(masks.columns),'G4P masks source schema missing')
    hard(masks[sorted(needed)].notna().all().all(), 'Missing G4P mask source fields')
    hard(np.isfinite(masks.official_ktc_score.to_numpy(float)).all(),
         'Nonfinite G4P mask score')
    # The +504 L1 classical rows are explicitly required by locked G4P 17 stage2.
    expected_models=21*168*len(model_order)
    expected_legacy=3*168
    hard(len(masks)==expected_models+expected_legacy,
         f'G4P masks score total invalid: {len(masks)}; expected {expected_models}+{expected_legacy}')
    primary=masks.loc[masks.model.isin(model_order)].copy()
    legacy=masks.loc[~masks.model.isin(model_order)].copy()
    hard(len(primary)==expected_models and len(legacy)==expected_legacy,
         'G4P model vs L1-classical partition count mismatch')
    hard(set(primary.model)==set(model_order), 'Frozen G4P model identities mismatch')
    hard(set(primary.mask_id)==set(mask_ids) and set(legacy.mask_id)==set(mask_ids),
         'Mask ID mapping mismatch in G4P score table')
    hard(set(zip(primary.level.astype(int),primary.phantom.astype(int)))==
         {(L,P) for L in range(1,8) for P in range(1,4)},
         'G4P mask scores do not cover all 21 phantom cases')
    g=primary.groupby(['level','phantom','model'],dropna=False)
    hard(len(g)==21*len(model_order) and g.size().eq(168).all(),
         'Incomplete G4P mask scores per phantom/model')
    hard(not primary.duplicated(['level','phantom','model','mask_id']).any(),
         'Duplicate G4P model/phantom/mask score')
    hard(legacy.model.eq('classical').all() and legacy.level.eq(1).all() and
         set(legacy.phantom.astype(int))=={1,2,3} and
         len(legacy.groupby(['phantom','model']))==3 and
         legacy.groupby('phantom').size().eq(168).all() and
         not legacy.duplicated(['level','phantom','model','mask_id']).any(),
         'G4P historical classical rows not exactly three complete L1 cases')
    print(f'REV2_D_HF2_G4P_MASK_PARTITION_PASS primary={len(primary)} '
          f'legacy_classical_L1={len(legacy)} total={len(masks)}',flush=True)
    return primary,legacy


def table_inputs(lock):
    lv=pd.read_csv(read(G4P+'/levels_per_seed_scores.csv'))
    raw_masks=pd.read_csv(read(G4P+'/masks_per_seed_scores.csv'))
    classical=pd.read_csv(read(CLASSICAL+'/classical_mask_scores.csv'))
    for name,t,keys in [('levels',lv,['level','phantom','model','official_ktc_score']),
                        ('masks',raw_masks,['level','phantom','model','mask_id','official_ktc_score']),
                        ('classical',classical,['level','phantom','mask_id','official_ktc_score'])]:
        hard(set(keys).issubset(t.columns),name+' expected columns missing '+str(t.columns.tolist()))
    # Validate the full locked G4P table before excluding the historical L1 rows.
    masks,legacy=partition_mask_score_table(raw_masks,lock)
    hard(len(lv)==21*len(exact_level_models(lock)) and
         not lv.duplicated(['level','phantom','model']).any() and
         set(lv.model)==set(exact_level_models(lock)),
         'G4P level-score coverage invalid')
    if 'model' not in classical.columns:classical['model']='classical'
    if 'arm' not in classical.columns:classical['arm']='classical'
    if 'seed' not in classical.columns:classical['seed']=np.nan
    for t in (lv,masks,legacy,classical):
        t['key']='L'+t.level.astype(int).astype(str)+'_P'+t.phantom.astype(int).astype(str)
        hard(t.key.isin(case_keys()).all(),'Invalid score table cases')
    hard(lv.key.nunique()==21, 'G4P level case coverage invalid')
    hard(classical.key.nunique()==21 and len(classical)==21*168 and
         classical.mask_id.nunique()==168 and
         set(classical.mask_id)==set(lock['mask_ids']) and
         not classical.duplicated(['key','mask_id']).any(),
         'REV_C classical mask score coverage invalid')
    print('REV2_D_HF2_CANONICAL_CLASSICAL_PASS source=REV_C cases=21 masks=168 '
          'g4p_L1_history=EXCLUDED_FROM_COMBINED',flush=True)
    return lv,masks,classical

def provenance_gt():
    rows=[]
    for key in keys25():
        original=f'{KTC_REL}/{gt_rel(key)}'
        v2=f'{GT_REL}/v2/{gt_rel(key)}';v3=f'{GT_REL}/v3/{gt_rel(key)}'
        rows.append({'case':key,'original_sha256':INPUT_SHA[original],
                     'v2_sha256':INPUT_SHA[v2],'v3_sha256':INPUT_SHA[v3],
                     'original_matches':'v3','source_version_v2':'10418802',
                     'source_version_v3':'10986692'})
    return pd.DataFrame(rows)

def score_one_case(key,version,lock,engine,with_class):
    truth=gt_image(version,key)
    cache=engine.truth_cache(truth)
    levelorder=exact_level_models(lock)
    maskorder=exact_mask_models(lock)
    L,p=map(int,re.fullmatch(r'L(\d+)_P(\d+)',key).groups())
    lv=[];ms=[];classes=[]
    blank=np.zeros(IMAGE_SHAPE,dtype=np.uint8)
    a,b=class_components(engine,blank,cache)
    bg=(a+b)/2
    if with_class:classes.append({'key':key,'level':L,'phantom':p,'model':'all_background',
                                   'class2_ssim':a,'class1_ssim':b,'score':bg})
    with np.load(ROOT/G4P/'predictions_levels.npz',allow_pickle=False) as arc:
        block=np.asarray(arc[key])
    hard(block.shape==(len(levelorder),*IMAGE_SHAPE) and block.dtype==np.uint8 and np.all(block<=2),
         'Unexpected G4P level prediction '+key)
    for j,model in enumerate(levelorder):
        pred=block[j]
        if with_class:
            c2,c1=class_components(engine,pred,cache);s=(c2+c1)/2
            classes.append({'key':key,'level':L,'phantom':p,'model':model,
                            'class2_ssim':c2,'class1_ssim':c1,'score':s})
        else:s=engine.score(pred,cache)
        lv.append({'key':key,'level':L,'phantom':p,'model':model,'score':s,'gt_version':version})
    del block
    if version=='v3':return lv,ms,classes,bg,(a,b)
    with np.load(ROOT/G4P/'predictions_masks.npz',allow_pickle=False) as arc:
        block=np.asarray(arc[key])
    hard(block.shape==(len(maskorder),168,*IMAGE_SHAPE) and block.dtype==np.uint8 and np.all(block<=2),
         'Unexpected G4P mask prediction '+key)
    for j,model in enumerate(maskorder):
        for k,mid in enumerate(lock['mask_ids']):
            s=engine.score(block[j,k],cache)
            ms.append({'key':key,'level':L,'phantom':p,'model':model,
                       'mask_id':mid,'score':s,'gt_version':'v2'})
    del block
    with np.load(ROOT/CLASSICAL/'classical_predictions_masks.npz',allow_pickle=False) as arc:
        image=np.asarray(arc['CLASSICAL_'+key])
    hard(image.shape==(168,*IMAGE_SHAPE) and image.dtype==np.uint8 and np.all(image<=2),
         'Unexpected Classical mask prediction '+key)
    for k,mid in enumerate(lock['mask_ids']):
        ms.append({'key':key,'level':L,'phantom':p,'model':'classical',
                   'mask_id':mid,'score':engine.score(image[k],cache),'gt_version':'v2'})
    return lv,ms,classes,bg,(a,b)

def unit_checkpoint(key,lock,engine):
    folder=OUT/'checkpoints'
    # Preserve one self-contained case checkpoint. Each is atomic; resume never rescored.
    path=folder/f'v2_{key}.json'
    if path.is_file():
        receipt=path.with_suffix('.sha256')
        hard(receipt.is_file() and receipt.read_text('ascii').strip()==digest(path),
             'Checkpoint SHA receipt missing/mismatched: '+key)
        data=json.loads(path.read_text('utf-8'))
        hard(data.get('key')==key and data.get('version')=='v2' and
             data.get('input_lock_sha256')==INPUT_SHA[G4P+'/predictions_lock.json'] and
             len(data.get('level',[]))==12 and len(data.get('mask',[]))==168*12,
             'Existing checkpoint invalid '+key)
        return data,True
    lv,ms,_,bg,_=score_one_case(key,'v2',lock,engine,False)
    data={'key':key,'version':'v2','input_lock_sha256':INPUT_SHA[G4P+'/predictions_lock.json'],
          'level':lv,'mask':ms,'background':bg}
    atomic(path,(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode())
    atomic(path.with_suffix('.sha256'),(digest(path)+'\n').encode('ascii'))
    return data,False

def l2config(frame):
    x=frame.copy()
    x['arm']=x.model.astype(str).str.replace(r'_s(42|43|44)$','',regex=True)
    keys=['key','level','phantom','arm']
    grouped=x.groupby(keys,as_index=False).score.mean()
    hard(grouped.groupby('arm').key.nunique().eq(21).all(), 'Missing 21 cases in version config')
    return grouped

def paired_ci(d,seed=42):
    d=np.asarray(d,float).reshape(-1)
    hard(len(d)==21 and np.isfinite(d).all(),'Expected 21 paired observations')
    ids=np.random.default_rng(seed).integers(0,21,size=(BOOTS,21))
    z=d[ids].mean(axis=1)
    return float(z.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))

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

def agreement_case_matrix(v3mask):
    # 167 nonzero masks x 21 phantoms; three frozen seeds per phantom/mask.
    x=v3mask[(v3mask.arm=='S-CA') & v3mask.mask_id.ne('M121')]
    hard(len(x)==21*167*3,'Missing S-CA measured mask rows')
    a=x.groupby(['mask_id','key']).official_ktc_score.mean().unstack('key')
    hard(a.shape==(167,21) and a.notna().all().all(),'Measured case grid malformed')
    return a

def margintable(config3,bg):
    wide=config3.pivot(index='key',columns='arm',values='score').loc[case_keys()]
    hard({'S-CA','S-B','classical'}.issubset(wide.columns),'Missing S-CA/S-B/classical level configs')
    bgv=bg.set_index('key').loc[case_keys()].score
    delta=(wide['S-CA']-wide['classical']).to_numpy(float)
    _,lo,hi=paired_ci(delta)
    ref=float((wide['classical'].to_numpy()-bgv.to_numpy()).mean())
    rows=[]
    for margin in (.03,.05,.08):
        rows.append({'margin':margin,'contrast':'S-CA minus classical',
                     'mean_difference':float(delta.mean()),'paired_boot_low':lo,
                     'paired_boot_high':hi,'n_phantoms':21,'noninferior':bool(lo>-margin),
                     'classical_minus_background':ref,
                     'margin_fraction_of_classical_improvement':None if ref<=0 else float(margin/ref)})
    return pd.DataFrame(rows)

def version_paired(v2lv,v2ms,v3lv,v3ms):
    result=[]
    for scope,old,new in [('level',v2lv,v3lv),('mask',v2ms,v3ms)]:
        def prepare(t):
            x=t.copy()
            if 'arm' not in x.columns:
                x['arm']=x.model.astype(str).str.replace(r'_s(42|43|44)$','',regex=True)
            return x.groupby(['key','arm']).score.mean().unstack('arm').reindex(case_keys())
        a=prepare(old);b=prepare(new)
        for arm in sorted(set(a.columns)&set(b.columns)):
            d=(a[arm]-b[arm]).to_numpy(float)
            hard(len(d)==21 and np.isfinite(d).all(),'Version paired cells missing '+arm)
            _,lo,hi=paired_ci(d)
            result.append({'scope':scope,'arm':arm,'n_phantoms':21,
                           'mean_v2':float(a[arm].mean()),'mean_v3':float(b[arm].mean()),
                           'paired_delta_v2_minus_v3':float(d.mean()),
                           'paired_ci95_low':lo,'paired_ci95_high':hi})
    return pd.DataFrame(result)

def pilot_table(config):
    w=config.pivot(index='key',columns='arm',values='score').loc[case_keys()]
    hard({'pilot_B0','pilot_M1','S-B','S-CA'}.issubset(w.columns),'Pilot 2x2 incomplete')
    names={'pilot_B0':('pilot','no_aug'),'pilot_M1':('pilot','aug'),
           'S-B':('final','no_aug'),'S-CA':('final','aug')}
    rows=[]
    for arm,(stage,aug) in names.items():
        vals=w[arm].to_numpy(float)
        rows.append({'configuration':arm,'stage':stage,'augmentation':aug,
                     'mean':float(vals.mean()),'sum':float(vals.sum()),'n':21,
                     'contrast':'', 'delta':None,'paired_low':None,'paired_high':None})
    contrasts={'pilot_augmentation':'pilot_M1|pilot_B0',
               'final_augmentation':'S-CA|S-B',
               'no_aug_final_minus_pilot':'S-B|pilot_B0',
               'aug_final_minus_pilot':'S-CA|pilot_M1'}
    for label,contr in contrasts.items():
        a,b=contr.split('|');v=(w[a]-w[b]).to_numpy(float)
        _,lo,hi=paired_ci(v)
        rows.append({'configuration':'paired_contrast','stage':'contrast','augmentation':'',
                     'mean':None,'sum':None,'n':21,'contrast':label,
                     'delta':float(v.mean()),'paired_low':lo,'paired_high':hi})
    did=((w['S-CA']-w['S-B'])-(w['pilot_M1']-w['pilot_B0'])).to_numpy(float)
    _,lo,hi=paired_ci(did)
    rows.append({'configuration':'interaction','stage':'contrast','augmentation':'',
                 'mean':None,'sum':None,'n':21,'contrast':'difference_in_differences',
                 'delta':float(did.mean()),'paired_low':lo,'paired_high':hi})
    return pd.DataFrame(rows)

def rank_design(frame,design):
    # Natural cubic regression spline (4 df), fitted on the same mask rows only.
    nval=np.asarray(frame.N_valid,float)
    k=frame.k.to_numpy(int)
    levels=sorted(set(map(int,k)))
    X=np.column_stack([np.ones(len(frame)),*[(k==v).astype(float) for v in levels[1:]]])
    if design=='linear':
        X=np.column_stack([X,nval])
    else:
        sp=np.asarray(dmatrix('cr(x, df=4)-1',{'x':nval},return_type='dataframe'))
        # cr basis sums to one: remove one col because the design has an intercept.
        X=np.column_stack([X,sp[:,1:]])
        if design=='extended':
            X=np.column_stack([X,np.log1p(nval),frame.N_inj.to_numpy(float),
                               frame.injection_rank.to_numpy(float)])
    hard(np.isfinite(X).all() and np.linalg.matrix_rank(X)==X.shape[1],
         'H2 design singular: '+design)
    return X

def model_r2(X,y):
    return 1-float(np.sum((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2))/float(np.sum((y-y.mean())**2))

def lofo_r2(X,y,family):
    z=np.empty(len(y),float)
    for fam in FAMILIES:
        test=family==fam;train=~test
        hard(test.any() and train.any(),'LOFO incomplete family '+fam)
        z[test]=X[test]@np.linalg.lstsq(X[train],y[train],rcond=None)[0]
    return 1-float(np.sum((y-z)**2))/float(np.sum((y-y.mean())**2))

def perm_freedman_lane(X,y,d,nperm=PERMS):
    # Reduced model y0=Xb. Shuffle reduced residuals; refit extended model.
    # FWL equivalent: full-model t^2 statistic for one descriptor.
    d=np.asarray(d,float);y=np.asarray(y,float)
    RX=d-X@np.linalg.lstsq(X,d,rcond=None)[0]
    den=float(RX@RX);hard(den>1e-22,'Descriptor not identifiable in H2')
    pinv=np.linalg.pinv(X)
    pred=X@(pinv@y);res=y-pred
    ss=float(res@res);delta=(float(RX@res)**2)/den
    hard(ss>delta+1e-14,'No full-model residual for Freedman-Lane')
    observed=delta/(ss-delta)
    rng=np.random.default_rng(42)
    count=0
    for _ in range(nperm):
        yp=pred+res[rng.permutation(len(res))]
        rp=yp-X@(pinv@yp)
        dss=(float(RX@rp)**2)/den
        stat=dss/max(float(rp@rp)-dss,1e-25)
        count+=stat>=observed-1e-12
    return float((count+1)/(nperm+1))

def matches_table(frame,y):
    k=frame.k.to_numpy(int);v=frame.N_valid.to_numpy(float)
    d=frame.OED_D.to_numpy(float)
    rows=[]
    # Every unordered pair matched exactly on k and N_valid within 5 % of the pair mean.
    for i in range(len(frame)):
        for j in range(i+1,len(frame)):
            if k[i]!=k[j] or abs(v[i]-v[j])>.05*max((v[i]+v[j])/2,1):continue
            rows.append({'mask_i':str(frame.mask_id.iloc[i]),'mask_j':str(frame.mask_id.iloc[j]),
                         'k':int(k[i]),'delta_N_valid':float(v[i]-v[j]),
                         'delta_OED_D':float(d[i]-d[j]),'delta_KTC':float(y[i]-y[j])})
    out=pd.DataFrame(rows)
    if len(out)>2 and out.delta_OED_D.nunique()>1 and out.delta_KTC.nunique()>1:
        rho,p=stats.spearmanr(out.delta_OED_D,out.delta_KTC)
        return out,{'n_pairs':len(out),'rho':float(rho),'p_descriptive':float(p)}
    return out,{'n_pairs':len(out),'rho':None,'p_descriptive':None}

def descriptors(lock):
    # Identity comes solely from the preregistered 196->168 mapping and OED tables.
    oed=pd.read_parquet(read(OED)).set_index('id')
    battery=json.loads(read(BATTERY_REL).read_text('utf-8'))
    raw={str(q['id']):q for q in battery['masks']}
    tr=loadmat(read(TRAIN_REL+'/ref.mat'),variable_names=('Injref','Mpat'))
    inj=np.asarray(tr['Injref']);mpat=np.asarray(tr['Mpat'])
    hard(inj.shape==(32,76) and mpat.shape==(32,31),'Training stimulus invalid')
    masks=canonical_masks(inj,mpat)
    hard([i['mask_id'] for i in masks]==lock['mask_ids'], 'Canonical mask order not locked')
    rows=[]
    for item in masks:
        mid=item['mask_id'];o=oed.loc[mid]
        hard(mid in raw and int(o.N_valid)==item['N_valid'] and int(o.k)==item['k'] and
             str(o.family)==item['family'],'OED descriptor mismatch '+mid)
        active=np.ones(76,bool)
        for el in raw[mid]['E_off']:
            active &= ~(inj[int(el)-1,:]!=0)
        kept=inj[:,active]
        n_inj=int(np.count_nonzero(active))
        rank=int(np.linalg.matrix_rank(kept)) if n_inj else 0
        hard('N_inj' in o.index and int(o.N_inj)==n_inj,'N_inj discrepancy '+mid)
        rows.append({'mask_id':mid,'family':item['family'],'k':int(item['k']),
                     'N_valid':int(item['N_valid']),'OED_D':float(o.OED_D),
                     'OED_A':float(o.OED_A),'N_inj':n_inj,'injection_rank':rank})
    return pd.DataFrame(rows),masks,inj,mpat

def h2_statistics(desc,measured):
    sim={}
    for s in SEEDS:
        t=pd.read_parquet(read(f'{SCORES}/sim_scores_S-CA_s{s}.parquet'))
        hard(set(['seed','sample_id','mask_id','score_ktc']).issubset(t.columns),
             'SIM score schema missing')
        hard(len(t)==600*168 and set(map(str,t.mask_id.unique()))==set(desc.mask_id) and
             t.sample_id.nunique()==600 and t.seed.eq(s).all(),
             'SIM seed coverage invalid '+str(s))
        sim[s]=t.groupby('mask_id').score_ktc.mean()
    real=(measured.loc[measured.arm.eq('S-CA')].groupby('mask_id').official_ktc_score.mean())
    hard(len(real)==168,'Measured S-CA mask coverage invalid')
    outcomes={f'sim_S-CA_s{s}':sim[s] for s in SEEDS}
    outcomes['sim_S-CA_3seed']=pd.concat(sim.values(),axis=1).mean(axis=1)
    outcomes['measured_S-CA_3seed']=real
    rows=[];matching=[]
    for target,outcome in outcomes.items():
        for omit_zero in (True,False):
            f=desc.loc[desc.mask_id.ne('M121') if omit_zero else np.ones(len(desc),bool)].copy()
            if not omit_zero:
                # published C(k) model used in the original Phase S table includes k=32.
                hard(f.loc[f.mask_id.eq('M121'),'N_valid'].item()==0,'M121 identity invalid')
            f=f.sort_values('mask_id').reset_index(drop=True)
            hard(f.mask_id.isin(outcome.index).all(),'H2 response missing masks')
            y=outcome.reindex(f.mask_id).to_numpy(float)
            hard(np.isfinite(y).all() and np.var(y)>1e-18,'H2 response invalid')
            for design in ('linear','natural_spline_df4','extended'):
                X=rank_design(f,'linear' if design=='linear' else 'spline' if design=='natural_spline_df4' else 'extended')
                base=model_r2(X,y);lofo=lofo_r2(X,y,f.family.to_numpy(str))
                for feature in ('OED_D','OED_A'):
                    d=f[feature].to_numpy(float)
                    XX=np.column_stack((X,d))
                    delta=model_r2(XX,y)-base
                    hard(delta>=-1e-10,'Negative nested model delta')
                    # Published within-k permutation, FWL, and independent Freedman-Lane.
                    pinv=np.linalg.pinv(X)
                    r_y=y-X@(pinv@y);r_d=d-X@(pinv@d)
                    den=float(r_d@r_d)
                    if den<=1e-23:
                        p_within=1.;p_fl=1.;delta_calc=0.
                    else:
                        delta_calc=float((r_y@r_d)**2/den/np.sum((y-y.mean())**2))
                        hard(abs(delta_calc-delta)<1e-7,'FWL/OLS mismatch')
                        # exact published routine with original permutation seed and k-strata
                        _,p_within=perm_delta(X,y,d,f.k.to_numpy(int),nperm=PERMS)
                        p_fl=perm_freedman_lane(X,y,d,PERMS)
                    rows.append({'target':target,'zero_mask':'excluded' if omit_zero else 'included',
                                 'n_masks':len(f),'design':design,'descriptor':feature,
                                 'base_R2':float(base),'delta_R2':float(delta),
                                 'within_k_p':float(p_within),'freedman_lane_p':float(p_fl),
                                 'lofo_base':float(lofo),'lofo_extended':float(lofo_r2(XX,y,f.family.to_numpy(str))),
                                 'lofo_gain':float(lofo_r2(XX,y,f.family.to_numpy(str))-lofo)})
                print(f'REV2_D_H2_DONE target={target} design={design} omit_zero={omit_zero}',flush=True)
            if target=='measured_S-CA_3seed' and omit_zero:
                pairs,stat=matches_table(f,y)
                matching=pairs
                print(f'REV2_D_MATCHED_PAIRS={stat}',flush=True)
    # Correct paired families/descriptors as separate multiple-testing families per design/target.
    table=pd.DataFrame(rows)
    for _,indexes in table.groupby(['target','zero_mask','design']).groups.items():
        ids=list(indexes)
        table.loc[ids,'within_k_p_Holm']=holm(table.loc[ids,'within_k_p'].to_numpy(float))
        table.loc[ids,'freedman_lane_p_Holm']=holm(table.loc[ids,'freedman_lane_p'].to_numpy(float))
    return table,pd.DataFrame(matching)

def g3_statistics(desc):
    result=[]
    for arm in ('S-CA','S-B','S-T'):
        for seed in SEEDS:
            rel=f'{SCORES}/sim_scores_{arm}_s{seed}.parquet'
            if not (ROOT/rel).is_file():
                NOT_AVAILABLE.append('G3 simulation scores '+rel)
                continue
            data=pd.read_parquet(read(rel))
            hard(set(['sample_id','family','k','mask_id','score_ktc']).issubset(data.columns),
                 'G3 sim score columns missing')
            hard(len(data)==600*168,'G3 simulation coverage not 600x168 '+rel)
            for omit in (False,True):
                df=data.loc[data.mask_id.ne('M121')] if omit else data
                for k in (6,8,10):
                    x=(df.loc[df.k.eq(k)].groupby(['sample_id','family']).score_ktc.mean().unstack('family').reindex(columns=FAMILIES))
                    hard(x.shape==(600,4) and x.notna().all().all(),'G3 Friedman family grid invalid')
                    stat,p=stats.friedmanchisquare(*(x[c].to_numpy(float) for c in FAMILIES))
                    result.append({'arm':arm,'seed':seed,'k':k,'M121':'excluded' if omit else 'included',
                                   'n_sim_samples':len(x),'friedman_chisquare':float(stat),
                                   'p_raw':float(p),'family_mean_range':float(np.ptp(x.mean(axis=0)))})
            print(f'REV2_D_G3_DONE arm={arm} seed={seed}',flush=True)
    r=pd.DataFrame(result)
    if len(r):
        for _,ids in r.groupby(['arm','seed','M121']).groups.items():
            idx=list(ids);r.loc[idx,'p_Holm']=holm(r.loc[idx,'p_raw'].to_numpy(float))
    return r

def bca_table(config,desc,measured):
    wide=config.pivot(index='key',columns='arm',values='score').reindex(case_keys())
    hard(wide.notna().all().all(),'BCa 21 cases missing')
    rows=[];rng=np.random.default_rng(42)
    for contrast,d in [('sealed_primary_SCA_minus_classical',(wide['S-CA']-wide['classical']).to_numpy(float)),
                       ('augmentation_SCA_minus_SB',(wide['S-CA']-wide['S-B']).to_numpy(float))]:
        idx=rng.integers(0,21,(BOOTS,21));bs=d[idx].mean(axis=1)
        jk=np.array([np.delete(d,i).mean() for i in range(21)])
        lo,hi,z0,acc=bca_boot(float(d.mean()),bs,jk)
        rows.append({'contrast':contrast,'point':float(d.mean()),'bca_low':lo,'bca_high':hi,
                     'z0':z0,'acceleration':acc,'n_phantoms':21,'bootstrap_n':BOOTS})
    f=desc.loc[desc.mask_id.ne('M121')].sort_values('mask_id')
    a=agreement_case_matrix(measured).reindex(index=f.mask_id,columns=case_keys())
    hard(a.shape==(167,21) and a.notna().all().all(),'BCa matched-case matrix invalid')
    case_arr=a.to_numpy(float)
    sim=[]
    for seed in SEEDS:
        t=pd.read_parquet(read(f'{SCORES}/sim_scores_S-CA_s{seed}.parquet'))
        sim.append(t.groupby('mask_id').score_ktc.mean().reindex(f.mask_id).to_numpy(float))
    sim=np.mean(sim,axis=0)
    k=f.k.to_numpy(int);nvalid=f.N_valid.to_numpy(float)
    def metrics(y):
        return (corr(grouped_center(sim,k),grouped_center(y,k)),
                partial_spearman(sim,y,k,nvalid))
    base=metrics(case_arr.mean(axis=1))
    boots=np.empty((BOOTS,2),float)
    for i in range(BOOTS):
        ix=rng.integers(0,21,21);boots[i]=metrics(case_arr[:,ix].mean(axis=1))
    jack=np.empty((21,2),float)
    for i in range(21):jack[i]=metrics(np.delete(case_arr,i,axis=1).mean(axis=1))
    for j,label in enumerate(('within_k_spearman','partial_spearman')):
        lo,hi,z0,acc=bca_boot(base[j],boots[:,j],jack[:,j])
        rows.append({'contrast':label,'point':base[j],'bca_low':lo,'bca_high':hi,
                     'z0':z0,'acceleration':acc,'n_phantoms':21,'bootstrap_n':BOOTS})
    return pd.DataFrame(rows)

def timing_benchmark(infos,inj,mpat):
    # 100 operations each. Reference is exact S01 normal-equation solve.
    # Precomputed path uses P=(J'WJ+R)^-1 J'W, fixed for a chosen mask.
    vendor=load_vendor()
    scorer_preflight(vendor[3]);op=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    item=next(i for i in infos if i['N_valid']>0 and int(i['k'])==6)
    mask=item['mask']
    relref=f'{KTC_REL}/EvaluationData/EvaluationData/evaluation_datasets/level1/ref.mat'
    relsig=f'{KTC_REL}/EvaluationData/EvaluationData/evaluation_datasets/level1/data3.mat'
    dr=loadmat(read(relref),variable_names=('Uelref',))
    ds=loadmat(read(relsig),variable_names=('Uel',))
    ref=v2356(dr['Uelref'],'timer_ref');u=v2356(ds['Uel'],'timer_signal')
    weight=op.weights(ref)
    Jm=op.jac[mask,:];wm=weight[mask]
    A=Jm.T@(wm[:,None]*Jm)+op.reg
    B=Jm.T*wm[None,:]
    # Precomputation is excluded from the per-image timing and separately reported.
    t0=time.perf_counter()
    P=np.linalg.solve(A,B)
    setup=time.perf_counter()-t0
    delta=(u-ref)[mask]
    reference=op.predict_many(ref,[u],mask,weights=weight)[0]
    direct=op.aux.interpolateRecoToPixGrid((P@delta)[:,None],op.mesh)
    replacement=otsu2_official(direct,op.scorer)
    hard(np.array_equal(reference,replacement),'Precomputed reconstruction parity mismatch')
    times0=[];times1=[]
    for rep in range(100):
        start=time.perf_counter()
        img=op.predict_many(ref,[u],mask,weights=weight)[0]
        times0.append(time.perf_counter()-start)
        start=time.perf_counter()
        delta_reco=P@delta
        interp=op.aux.interpolateRecoToPixGrid(delta_reco[:,None],op.mesh)
        pre=otsu2_official(interp,op.scorer)
        times1.append(time.perf_counter()-start)
        hard(np.array_equal(img,pre),'Timing parity changed rep '+str(rep))
        if rep%10==9:print(f'REV2_D_CLASSICAL_TIMING_PROGRESS={rep+1}/100',flush=True)
    return pd.DataFrame([{'method':'solve','mask_id':item['mask_id'],'n_repetitions':100,
                          'median_seconds':float(np.median(times0)),'setup_seconds':0.,'prediction_parity':True},
                         {'method':'precomputed_matrix','mask_id':item['mask_id'],'n_repetitions':100,
                          'median_seconds':float(np.median(times1)),'setup_seconds':float(setup),'prediction_parity':True}])

def summarize_versions(v2lv,v2ms,v3lv,v3ms):
    frame=[]
    for version,lv,ms in [('v2',v2lv,v2ms),('v3',v3lv,v3ms)]:
        for scope,t in [('level',lv),('mask',ms)]:
            group=t.groupby('arm').score.mean() if 'arm' in t else t.groupby('model').score.mean()
            for arm,mean in group.items():
                frame.append({'version':version,'scope':scope,'configuration':arm,'mean':float(mean),
                              'sum21':float(mean*21),'n_cases':21})
    out=pd.DataFrame(frame)
    pivot=out.pivot(index=['scope','configuration'],columns='version',values='mean').dropna()
    hard(not pivot.empty,'v2/v3 version summary empty')
    out=out.merge((pivot.v2-pivot.v3).rename('paired_v2_minus_v3').reset_index(),
                  left_on=['scope','configuration'],right_on=['scope','configuration'],how='left')
    return out

def source_registry(manifest_sha):
    candidates=[ROOT/x for x in ('RUN_REGISTRY.md','06_prereg/RUN_REGISTRY.md','records/RUN_REGISTRY.md')]
    present=[x for x in candidates if x.is_file()]
    hard(len(present)==1,'RUN_REGISTRY path not uniquely identified')
    path=present[0];old=path.read_text('utf-8');name='EAG_REV2_D_stats'
    rows=[line for line in old.splitlines() if line.startswith('| '+name+' |')]
    hard(len(rows)<=1,'Duplicate REV2-D registry')
    if rows:return
    expected='| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |'
    hard(expected in old,'Unexpected RUN_REGISTRY table format')
    row=(f'| {name} | REV2-D post hoc | {SCRIPT}@{digest(ROOT/SCRIPT)} | '
         f'SEALED_SHA256_MANIFEST@{manifest_sha} | 42 | 04_runs/{name}/ | '
         f'PARTIAL | {datetime.now(timezone.utc).date().isoformat()} |')
    with path.open('a',encoding='utf-8',newline='\n') as f:
        if not old.endswith('\n'):f.write('\n')
        f.write(row+'\n')

def self_test():
    rng=np.random.default_rng(42)
    s=FastKTC()
    truth=rng.integers(0,3,IMAGE_SHAPE,dtype=np.uint8)
    pred=rng.integers(0,3,IMAGE_SHAPE,dtype=np.uint8)
    cache=s.truth_cache(truth)
    x,y=class_components(s,pred,cache)
    hard(abs(.5*(x+y)-s.score(pred,cache))<1e-12,'Classwise/official mismatch')
    d=rng.normal(size=21)
    idx=rng.integers(0,21,(BOOTS,21));b=d[idx].mean(axis=1)
    jack=np.array([np.delete(d,i).mean() for i in range(21)])
    lo,hi,*_=bca_boot(d.mean(),b,jack)
    hard(lo<=hi and np.isfinite([lo,hi]).all(),'BCa sanity failure')
    r=pd.DataFrame({'k':[0,2,4,6,8,10,12]*8,'N_valid':np.arange(56),
                    'family':np.repeat(FAMILIES,14)})
    y=rng.normal(size=len(r));f=rank_design(r,'linear')
    d=rng.normal(size=len(r));X=np.column_stack([f,d])
    assert model_r2(X,y)>=model_r2(f,y)-1e-10
    a=pd.DataFrame({'mask_id':['m1','m2','m3'],'k':[4,4,6],
                    'N_valid':[100,104,70],'OED_D':[.5,.8,.1]})
    pairs,stat=matches_table(a,np.array([.1,.2,.3]))
    hard(len(pairs)==1 and stat['n_pairs']==1,'Matched 5% pair check')
    # Locked G4P source 17 adds a classical L1-only 504-row history.
    model_ids=[f'S-{a}_s{s}' for a in ('CA','B','T') for s in SEEDS]+['pilot_B0','pilot_M1']
    mids=[f'M{k:03d}' for k in range(1,169)]
    main=pd.MultiIndex.from_product([range(1,8),range(1,4),model_ids,mids],
                names=['level','phantom','model','mask_id']).to_frame(index=False)
    old=pd.MultiIndex.from_product([[1],range(1,4),['classical'],mids],
                names=['level','phantom','model','mask_id']).to_frame(index=False)
    main['official_ktc_score']=.5;old['official_ktc_score']=.5
    full=pd.concat((main,old),ignore_index=True)
    a,b=partition_mask_score_table(full,{'model_order':model_ids,'mask_ids':mids})
    hard(len(a)==38808 and len(b)==504,'Historical mask partition self-test failure')
    duplicate=full.copy();duplicate.loc[0,'mask_id']=duplicate.loc[1,'mask_id']
    try:
        partition_mask_score_table(duplicate,{'model_order':model_ids,'mask_ids':mids})
    except RuntimeError as e:
        hard('Duplicate G4P model/phantom/mask score' in str(e),
             'Malformed source rejected for unexpected reason')
    else:hard(False,'Duplicate mask source was accepted')
    print('REV2_D_HF2_MASK_SCORE_SELF_TEST_PASS rows=39312 canonical=38808 '
          'legacy_L1=504 duplicate_rejected=YES',flush=True)
    print('REV2_D_SELF_TEST_PASS scorer_class=True BCa=True H2_OLS=True matched_pairs=True no_writes=True',flush=True)

def main():
    arg=argparse.ArgumentParser()
    modes=arg.add_mutually_exclusive_group()
    modes.add_argument('--self-test',action='store_true')
    modes.add_argument('--preflight',action='store_true')
    arg.add_argument('--resume',action='store_true')
    a=arg.parse_args()
    hard((ROOT/SCRIPT).resolve()==Path(__file__).resolve(),'Installed source path incorrect')
    if a.self_test:self_test();return
    started=utc();lock=sealed_preflight()
    if a.preflight:
        hard(not OUT.exists() or a.resume,'Existing REV2-D output; pass --resume')
        print('REV2_D_READ_ONLY_PREFLIGHT_PASS gt=50 sealed=77 prediction_lock=YES',flush=True)
        return
    if OUT.exists():
        hard(a.resume and OUT.is_dir(),'Existing run; --resume required')
        hard(not (OUT/'DONE.json').is_file(),'REV2-D already finalized; refuse rerun')
    else:
        hard(not a.resume,'Cannot --resume nonexistent run')
        OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'checkpoints').mkdir(exist_ok=True)
    lv3,mask3,cl3=table_inputs(lock)
    metadata,infos,inj,mpat=descriptors(lock)
    if not (OUT/'gt_provenance.csv').exists():emit('gt_provenance.csv',provenance_gt())
    engine=FastKTC()
    v2lv=[];v2mask=[];classwise=[];background=[];reused=0
    for idx,key in enumerate(case_keys(),1):
        record,is_reused=unit_checkpoint(key,lock,engine)
        v2lv.extend(record['level']);v2mask.extend(record['mask'])
        if is_reused:reused+=1
        _,_,cls,bg,(c2,c1)=score_one_case(key,'v3',lock,engine,True)
        classwise.extend(cls)
        L,P=map(int,re.fullmatch(r'L(\d+)_P(\d+)',key).groups())
        background.append({'key':key,'level':L,'phantom':P,'score':bg,
                           'class2_ssim':c2,'class1_ssim':c1})
        print(f'REV2_D_GT_VERSION_CASE={idx}/21 {key} reused_v2={is_reused}',flush=True)
    v2lv=pd.DataFrame(v2lv);v2mask=pd.DataFrame(v2mask)
    bg=pd.DataFrame(background);cls=pd.DataFrame(classwise)
    ref3=lv3[['key','model','official_ktc_score']].copy().rename(columns={'official_ktc_score':'frozen'})
    check=cls[cls.model.ne('all_background')][['key','model','score']].merge(ref3,on=['key','model'],validate='one_to_one')
    hard(len(check)==21*12 and float(np.max(np.abs(check.score-check.frozen)))<1e-8,
         'Frozen v3 level score parity disagreement')
    print('REV2_D_V3_LEVEL_FROZEN_PARITY_PASS max='+str(float(np.max(np.abs(check.score-check.frozen)))),flush=True)
    lv3=lv3.rename(columns={'official_ktc_score':'score'})
    mask3=mask3.rename(columns={'official_ktc_score':'score'})
    cl3=cl3.rename(columns={'official_ktc_score':'score'})
    both3=pd.concat([mask3,cl3],ignore_index=True)
    for f in (lv3,both3):
        if 'arm' not in f.columns:f['arm']=f.model.str.replace(r'_s(42|43|44)$','',regex=True)
    both2=v2mask.copy();both2['arm']=both2.model.str.replace(r'_s(42|43|44)$','',regex=True)
    v2lv['arm']=v2lv.model.str.replace(r'_s(42|43|44)$','',regex=True)
    def save_once(name,value):
        p=OUT/name
        if p.exists():
            hard(p.is_file() and p.stat().st_size>0 and
                 p.with_name(p.name+'.sha256').is_file() and
                 p.with_name(p.name+'.sha256').read_text('ascii').strip()==digest(p),
                 'Existing output checksum mismatch '+name)
            return
        emit(name,value)
    save_once('v2_level_scores.csv',v2lv)
    save_once('v2_mask_scores.csv',v2mask)
    save_once('classwise_levels_v3.csv',cls)
    save_once('classwise_gallery_L1_P3.csv',cls[cls.key.eq('L1_P3')])
    save_once('all_background_levels.csv',bg)
    # Identical zero prediction for each of the 168 canonical masks.
    save_once('all_background_masks.csv',pd.DataFrame([{'key':b.key,'mask_id':mid,'score':b.score,
             'class2_ssim':b.class2_ssim,'class1_ssim':b.class1_ssim} for b in bg.itertuples(index=False)
             for mid in lock['mask_ids']]))
    version=summarize_versions(v2lv,both2,lv3,both3)
    save_once('gt_version_means.csv',version)
    save_once('gt_version_paired.csv',version_paired(v2lv,both2,lv3,both3))
    config3=l2config(lv3)
    margin=margintable(config3,bg)
    save_once('noninferiority_margins.csv',margin)
    save_once('pilot_2x2.csv',pilot_table(config3))
    save_once('per_phantom_seed_levels.csv',lv3)
    save_once('per_phantom_seed_masks.csv',both3)
    measured_original=mask3.rename(columns={'score':'official_ktc_score'}).copy()
    h2,pairs=h2_statistics(metadata,measured_original)
    save_once('h2_sensitivity.csv',h2);save_once('h2_matched_pairs.csv',pairs)
    g3=g3_statistics(metadata)
    if len(g3):save_once('g3_sensitivity.csv',g3)
    bca=bca_table(config3,metadata,measured_original)
    save_once('bca_intervals.csv',bca)
    flags=[{'gate':'noninferiority_margin_sensitivity','decision_changes':bool(margin.noninferior.nunique()>1),
            'notes':'Descriptive threshold crossing only; Director interprets scientific conclusion'}]
    for target,rows in h2.groupby('target'):
        f=rows.loc[rows.zero_mask.eq('excluded') & rows.descriptor.eq('OED_D')]
        if len(f)>1:
            decisions=((f.delta_R2>=.05)&(f.freedman_lane_p_Holm<.05))
            flags.append({'gate':'H2_OED_D_'+target,'decision_changes':bool(decisions.nunique()>1),
                          'notes':'Post hoc model-form threshold crossing only'})
    save_once('conclusion_change_flags.csv',pd.DataFrame(flags))
    # E3 LC/PA/IMP are post-inference scores, not stored per-image predictions.
    for model in ('LC','PA','IMP'):
        if not any((ROOT/E3).glob(model+'*predictions*.npz')):
            NOT_AVAILABLE.append('v2 rescoring for '+model+': only E3 score tables, no stored prediction images')
    timing=timing_benchmark(infos,inj,mpat)
    save_once('classical_timing.csv',timing)
    # Frozen output checks are recorded explicitly; no scientific gate decisions here.
    result={'project_id':'EIT_EAG','task_id':'REV2-D','run_name':'EAG_REV2_D_stats',
            'ground_truth_files':50,'sealed_hashed_files':77,'n_phantoms':21,'masks':168,
            'rescore_v2_level_rows':len(v2lv),'rescore_v2_mask_rows':len(v2mask),
            'level_v3_parity_max_abs':float(np.max(np.abs(check.score-check.frozen))),
            'h2_rows':len(h2),'g3_rows':len(g3),'bca_rows':len(bca),
            'not_available':sorted(set(NOT_AVAILABLE)),
            'analysis_type':ANALYSIS_TYPE,'no_model_selection':True,
            'gt_original_matches':'v3','completed_utc':utc()}
    save_once('summary.json',result)
    report={'project_id':'EIT_EAG','task_id':'REV2-D','analysis_type':ANALYSIS_TYPE,
            'script_sha256':digest(ROOT/SCRIPT),'input_sha256':dict(sorted(INPUT_SHA.items())),
            'output_sha256':{p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name not in ('provenance.json','DONE.json')} ,
            'checkpoint_sha256':{p.name:digest(p) for p in (OUT/'checkpoints').glob('*.json')},
            'started_utc':started,'ended_utc':utc(),'n_reused_cases':reused,
            'data_version':'original=v3; comparison=v2','frozen_outputs_modified':False}
    save_once('provenance.json',report)
    source_registry(INPUT_SHA[SEALED_MANIFEST_REL])
    save_once('DONE.json',{'run':'EAG_REV2_D_stats','complete':True,'n_units':21,
                           'pending_scientific_coverage':result['not_available'],
                           'summary_sha256':digest(OUT/'summary.json'),
                           'provenance_sha256':digest(OUT/'provenance.json')})
    print('=== REV2 SUMMARY EAG_REV2_D_stats ===',flush=True)
    print(f'GT_VERSIONS=50/50 ORIGINAL_MATCHES_V3=25/25 SEALED_SHA=77',flush=True)
    print(f'V2_RESCORE_LEVELS={len(v2lv)} V2_RESCORE_MASKS={len(v2mask)}',flush=True)
    print(f'CLASSICAL_TIMING_SOLVE_MEDIAN_S={timing.loc[timing.method.eq("solve"),"median_seconds"].item():.4f}',flush=True)
    print(f'CLASSICAL_TIMING_PRECOMPUTED_MEDIAN_S={timing.loc[timing.method.eq("precomputed_matrix"),"median_seconds"].item():.4f}',flush=True)
    print(f'REV2_D_STATISTICS_COMPLETE with_E3_v2_rescore_unavailable={len(NOT_AVAILABLE)}>0',flush=True)
    print(f'TASK_PARTIAL EXIT_CODE=0 COMPLETED_UNITS=21/21 REUSED={reused} REPORT_PATH={OUT/"summary.json"} NEXT_ACTION=SEND_REV2_D_TO_DIRECTOR_FOR_E3_COVERAGE',flush=True)

if __name__=='__main__':main()
