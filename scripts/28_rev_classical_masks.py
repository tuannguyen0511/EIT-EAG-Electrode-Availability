#!/usr/bin/env python3
"""REV1-C: post hoc classical 168x21 sealed mask battery, measured mechanism,
and simulation-only OED-gated hybrid. CPU only; no neural inference.
Functions below are verbatim copies from frozen G4P/A1 sources.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'6')

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
import tempfile
import time
import types
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_REL = '03_scripts/17_g4p_sealed_test.py'
OUT = ROOT / '04_runs/EAG_G4P'
REPORT = ROOT / '05_reports/G4P_SEALED_TEST.md'
KTC_REL = '01_data_real/REAL03_KTC2023'
TRAIN_REL = KTC_REL + '/Codes_Python/Codes_Python/TrainingData'
SIM_REL = '02_data_sim/SIM_KTC32_V1'
VENDOR_REL = '03_scripts/ktc_vendor'
BATTERY_REL = '04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP_REL = '04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
SEALED_MANIFEST_REL = KTC_REL + '/SHA256_MANIFEST.txt'
S_R1_REL = '04_runs/EAG_S_eval/r1_frozen_params_S.json'
S_MOMENTS_REL = '04_runs/EAG_S_eval/sim_moments_V2.npz'
D2_R1_REL = '04_runs/EAG_D2_eval/r1_frozen_params.json'
S_PROVENANCE_REL = '04_runs/EAG_S_eval/provenance.json'
PREREG_REL = '06_prereg/G4P_PREREG_V1.md'
AMENDMENT_REL = '06_prereg/G4P_AMENDMENT_1.md'
N = 2356
BATCH = 32
SEEDS = (42, 43, 44)
S_ARMS = ('S-CA', 'S-B', 'S-T')
FAMILIES = ('C', 'D', 'P', 'R')
LEVEL_NVALID = (2356, 1624, 1404, 1200, 1012, 630, 513)
SOURCE_SHAS = {
    PREREG_REL: '4b3ac7ba778a5e1e641bb0f905117dadf43c56e03852c649f2a5807edc7c481d',
    AMENDMENT_REL: '02ba3b7429081b5d2bf1cbc465a3feaf190fdb49d655f58e458b3dbdd6e7c9a1',
    S_R1_REL: 'd669f2af71f7f78600e16c48be3121590fb8c072fa73a54d386a52122f358a3c',
    S_MOMENTS_REL: 'f4461f2e57c3f99bd11eb20e3e7abfc09df3fa656e56d6bbd830610bbb0c0886',
    D2_R1_REL: '8bfe8e5418090291fe530c4a473fae5edd025938eec5bd6c0270b60003e978b4',
    BATTERY_REL: 'bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7',
    MAP_REL: 'e297a9bf3b9bef6fe7893662b9f4e6814786bd24f94370ede5ce41b74e3e3182',
    VENDOR_REL + '/KTCScoring.py': 'b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a',
    VENDOR_REL + '/Mesh_sparse.mat': '9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0',
    SIM_REL + '/split.csv': 'aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f',
    '04_runs/EAG_S05_B0_seed42/best.pt': 'e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1',
    '04_runs/EAG_M_M1_seed42/best.pt': 'a838649e399dbe0f596899a32aae997d8460b725aeba566bc29215556dee5319',
}
MODEL_IDS = tuple(f'{a}_s{s}' for a in S_ARMS for s in SEEDS) + ('pilot_B0', 'pilot_M1')
LEVEL_IDS = MODEL_IDS + ('classical',)
RADIUS = 0.115
IMAGE_SHAPE = (256, 256)

def hard(ok, message):
    if not bool(ok):
        raise RuntimeError('HARD_STOP: ' + str(message))

def utc():
    return datetime.now(timezone.utc).isoformat()

def rpath(relative, sealed=False):
    name = Path(relative)
    hard(not name.is_absolute(), f'Absolute input path prohibited: {relative}')
    path = (ROOT / name).resolve()
    hard(path.is_relative_to(ROOT.resolve()), f'Input escaped project: {relative}')
    contains = any('evaluationdata' in x.casefold() for x in path.parts)
    hard(contains == sealed, f'Invalid sealed/non-sealed path: {relative}')
    return path

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda: f.read(4 << 20), b''):
            h.update(piece)
    return h.hexdigest()

def atomic_bytes(path, data):
    path = Path(path)
    hard(path.parent.is_dir() and not path.exists(), f'Output occupied/missing parent: {path}')
    tmp = path.with_name(path.name + '.pending')
    hard(not tmp.exists(), f'Pending artifact occupied: {tmp}')
    try:
        with tmp.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        hard(not path.exists(), f'Output appeared concurrently: {path}')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def dump_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, ensure_ascii=False,
                                   allow_nan=False) + '\n').encode('utf-8'))

def dump_csv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    atomic_bytes(path, frame.to_csv(index=False, float_format='%.16g').encode('utf-8'))

def v2356(x, label, used=None):
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    hard(arr.shape == (N,), f'{label} must have exactly {N} channels')
    check = arr if used is None else arr[np.asarray(used, dtype=bool)]
    hard(np.all(np.isfinite(check)), f'{label} has nonfinite retained channels')
    return arr

def label_image(x, name):
    img = np.asarray(x)
    hard(img.shape == IMAGE_SHAPE and np.isfinite(img).all() and
         np.isin(img, (0, 1, 2)).all(), f'Invalid 256x256 GT: {name}')
    return img.astype(np.uint8)

def norm_p1(u, ref, active=None):
    ref = v2356(ref, 'Uelref')
    active = np.ones(N, dtype=bool) if active is None else np.asarray(active, bool)
    hard(active.shape == (N,), 'P1 activity mask shape invalid')
    u = v2356(u, 'Uel', active)
    maximum = float(np.max(np.abs(ref)))
    hard(maximum > 0, 'P1 zero reference')
    scale = np.maximum(np.abs(ref), .05 * maximum)
    result = np.zeros(N, dtype=np.float64)
    result[active] = (u[active] - ref[active]) / scale[active]
    hard(np.isfinite(result).all(), 'P1 output nonfinite')
    return result

def oncurrent(inj, mpat):
    current = [set(np.flatnonzero(inj[:, i]).tolist()) for i in range(76)]
    measures = [set(np.flatnonzero(mpat[:, j]).tolist()) for j in range(31)]
    hard(all(len(s) == 2 and all(e % 2 == 0 for e in s) for s in current),
         'Injection protocol expected two odd-index electrodes')
    hard(all(len(s) == 2 for s in measures), 'Measurement protocol expected two electrodes')
    result = np.array([bool(a & b) for a in current for b in measures], bool)
    hard(result.shape == (N,) and int(result.sum()) == 284, 'On-current count is not 284')
    return result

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

def fixed_masks(inj, mpat):
    result = {}
    for level in range(1, 8):
        m = physical_mask(inj, mpat, list(range(1, 2*(level-1)+1)))
        hard(m.sum() == LEVEL_NVALID[level-1], f'Physical level {level} N_valid mismatch')
        result[level] = m
    return result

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

AXIS = np.arange(-160, 161, dtype=np.float64)

XX, YY = np.meshgrid(AXIS, AXIS)

KERNEL = np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)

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

def train_inputs():
    ref_mat = loadmat(rpath(TRAIN_REL+'/ref.mat'),
                      variable_names=('Uelref','Injref','Mpat'))
    ref = v2356(ref_mat['Uelref'], 'development reference')
    inj = np.asarray(ref_mat['Injref'])
    mpat = np.asarray(ref_mat['Mpat'])
    hard(inj.shape==(32,76) and mpat.shape==(32,31), 'KTC protocol dimensions invalid')
    original = {}
    for p in range(1,5):
        obj = loadmat(rpath(TRAIN_REL+f'/data{p}.mat'),
                      variable_names=('Uel','Inj','Mpat'))
        hard(np.array_equal(obj['Inj'],inj) and np.array_equal(obj['Mpat'],mpat),
             f'Development P{p} protocol mismatch')
        original[p] = norm_p1(obj['Uel'],ref)
    return inj,mpat,original

def r1_frozen():
    with np.load(rpath(S_MOMENTS_REL),allow_pickle=False) as f:
        hard({'mu_sim','sigma_sim','Uref','ddof'}.issubset(f.files),
             'S moments V2 fields incomplete')
        mu2=np.asarray(f['mu_sim'],dtype=float)
        sd2=np.asarray(f['sigma_sim'],dtype=float)
        hard(int(np.asarray(f['ddof']).item())==0,'S moments ddof invalid')
    hard(mu2.shape==sd2.shape==(N,) and np.isfinite(mu2).all() and
         np.all(np.isfinite(sd2)) and np.all(sd2>0), 'S moments array invalid')
    records=json.loads(rpath(S_R1_REL).read_text('utf-8'))
    d2=json.loads(rpath(D2_R1_REL).read_text('utf-8'))
    values={}
    for arm in S_ARMS:
        rec=records[arm]
        a,b=float(rec['a']),float(rec['b'])
        hard(np.isfinite([a,b]).all() and b>1e-12 and
             int(rec['channels']) == (N-284 if arm=='S-T' else N),
             f'S R1 parameter invalid {arm}')
        values[arm]={'a':a,'b':b,'mu':mu2,'sd':sd2}
    ba,bb=float(d2['B0']['a']),float(d2['B0']['b'])
    hard(np.isfinite([ba,bb]).all() and bb>1e-12, 'Pilot B0 R1 invalid')
    return values,{'a':ba,'b':bb}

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

def sealed_mat(name, fieldnames):
    rel=KTC_REL+'/'+name
    p=rpath(rel,sealed=True)
    data=loadmat(p,variable_names=tuple(fieldnames))
    hard(all(field in data for field in fieldnames),f'Sealed MAT required fields missing: {name}')
    return data

def released_data(inj,mpat,level_masks):
    """Read measurements only. No ground truth paths are opened or parsed."""
    released={}
    refs={}
    for L in range(1,8):
        stem=f'EvaluationData/EvaluationData/evaluation_datasets/level{L}/'
        r=sealed_mat(stem+'ref.mat',('Uelref','Injref','Mpat'))
        hard(np.array_equal(r['Injref'],inj) and np.array_equal(r['Mpat'],mpat),
             f'Released level {L} reference protocol mismatch')
        refs[L]=v2356(r['Uelref'],f'Released L{L} Uelref')
        m=level_masks[L]
        for i in range(1,4):
            d=sealed_mat(stem+f'data{i}.mat',('Uel','Inj','Mpat'))
            hard(np.array_equal(d['Inj'],inj) and np.array_equal(d['Mpat'],mpat),
                 f'Released level {L} P{i} protocol mismatch')
            released[(L,i)] = v2356(d['Uel'],f'Released L{L}P{i} Uel',m)
        print(f'G4P_RELEASED_MEASUREMENTS_L{L}=3/3',flush=True)
    return released,refs

def full_data_check(inj,mpat,masks,released,refs,files_complete):
    """Full data may broaden secondary mask tests; never changes primary inputs."""
    if not files_complete:
        print('G4P_FULL_OK=False (incomplete full-data file inventory)',flush=True)
        return False,{},{}
    data, ref_full={},{}
    for L in range(1,8):
        prefix=f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        ref=sealed_mat(prefix+'ref.mat',('Uelref','Injref','Mpat'))
        if not (np.array_equal(ref['Injref'],inj) and
                np.array_equal(ref['Mpat'],mpat)):
            print(f'G4P_FULL_CHECK_L{L}=PROTOCOL_MISMATCH',flush=True)
            return False,{},{}
        raw=v2356(ref['Uelref'],f'Full L{L} reference')
        if np.max(np.abs(raw[masks[L]]-refs[L][masks[L]]))>1e-12:
            print(f'G4P_FULL_CHECK_L{L}=REF_MISMATCH',flush=True)
            return False,{},{}
        ref_full[L]=raw
        for i in range(1,4):
            obj=sealed_mat(prefix+f'data{i}.mat',('Uel','Inj','Mpat'))
            if not (np.array_equal(obj['Inj'],inj) and
                    np.array_equal(obj['Mpat'],mpat)):
                print(f'G4P_FULL_CHECK_L{L}P{i}=PROTOCOL_MISMATCH',flush=True)
                return False,{},{}
            volts=v2356(obj['Uel'],f'Full L{L}P{i}')
            delta=float(np.max(np.abs(volts[masks[L]]-released[(L,i)][masks[L]])))
            if delta>1e-12:
                print(f'G4P_FULL_CHECK_L{L}P{i}=RETAINED_MISMATCH:{delta:.4g}',flush=True)
                return False,{},{}
            data[(L,i)]=volts
    print('G4P_FULL_OK=True (21/21 phantoms, tolerance 1e-12)',flush=True)
    return True,data,ref_full

def r1_signal(raw,ref,mask,arm,r1_params):
    selected=np.asarray(mask,bool)
    hard(selected.shape==(N,), 'R1 effective mask invalid')
    if not selected.any():
        return np.zeros(N,dtype=float)
    x=norm_p1(raw,ref,selected)
    p=r1_params[arm]
    mu,sd=p['mu'],p['sd']
    corrected=np.zeros(N,dtype=np.float64)
    z=(x[selected]-mu[selected])/sd[selected]
    corrected[selected]=mu[selected]+sd[selected]*np.clip(
        (z-p['a'])/p['b'],-8.,8.)
    hard(np.isfinite(corrected).all(), 'R1 corrected voltage nonfinite')
    return corrected

def channel_roles(inj, mpat):
    """Channel c = 31*i+j shares a current and a measuring electrode."""
    share = np.zeros((76, 31), dtype=bool)
    A = np.zeros((NC, 32), dtype=np.float64)
    for i in range(76):
        current = np.flatnonzero(inj[:, i])
        hard(len(current) == 2 and np.all(current % 2 == 0),
             "Unexpected injection pattern at " + str(i))
        for j in range(31):
            measured = np.flatnonzero(mpat[:, j])
            hard(len(measured) == 2, "Unexpected measurement pair")
            for e in set(current) & set(measured):
                share[i, j] = True
                A[31 * i + j, e] = mpat[e, j] * inj[e, i]
    hard(int(share.sum()) == 284, "on-current channels != 284")
    return share.ravel(), A

def lost_geometry(off):
    off_set = set(off)
    if not off_set:
        return (0, 0)
    if len(off_set) == 32:
        return (32, 1)
    starts = [i for i in range(1, 33)
              if i in off_set and ((i - 2) % 32 + 1) not in off_set]
    lengths = []
    for start in starts:
        length = 0
        while ((start - 1 + length) % 32 + 1) in off_set:
            length += 1
        lengths.append(length)
    hard(sum(lengths) == len(off_set), "Circular gap accounting invalid")
    return max(lengths), len(starts)

def spectral_descriptors(Jm, smax, Jfull_cols, sector_masks):
    n = Jm.shape[1]
    if Jm.shape[0] == 0:
        return (0, 0, 0.0, 0.0, 0.0)
    gram = Jm.T @ Jm
    eig = linalg.eigh(gram, eigvals_only=True, check_finite=False,
                      driver="evr", overwrite_a=True)
    sv = np.sqrt(np.maximum(eig, 0))
    e2 = int(np.count_nonzero(sv > 1e-2 * smax))
    e3 = int(np.count_nonzero(sv > 1e-3 * smax))
    # Eigendecomposition of J^T J can create tiny positive eigenvalues
    # for mathematically zero singular values. Exclude numerical null space.
    nonzero = sv[sv > 1e-8 * smax]
    if len(nonzero):
        p = nonzero / nonzero.sum()
        entropy = float(np.exp(-np.sum(p * np.log(p))))
    else:
        entropy = 0.0
    col_power = np.einsum("ij,ij->j", Jm, Jm)
    positive = Jfull_cols > 0
    ratio = np.zeros(n, dtype=float)
    ratio[positive] = np.sqrt(np.maximum(col_power[positive], 0) / Jfull_cols[positive])
    medians = []
    for sector in sector_masks:
        chosen = sector & positive
        hard(chosen.any(), "No positive full sensitivity in a ring sector")
        medians.append(float(np.median(ratio[chosen])))
    return e2, e3, entropy, float(min(medians)), float(np.mean(medians))

def design_base(frame):
    k = frame.k.to_numpy(dtype=int)
    cols = [np.ones(len(frame))] + [(k == v).astype(float) for v in (2, 4, 6, 8, 10, 12)]
    cols += [frame.N_valid.to_numpy(dtype=float)]
    X = np.column_stack(cols)
    hard(np.linalg.matrix_rank(X) == X.shape[1], "Base design singular")
    return X

def r2(y, yhat):
    sst = float(np.sum((y-y.mean())**2))
    hard(sst > 0, "Constant mask-level outcome")
    return float(1.0 - np.sum((y-yhat)**2) / sst)

def fit_predict(X, y, train, test):
    beta, *_ = np.linalg.lstsq(X[train, :], y[train], rcond=None)
    return X[test, :] @ beta

def cv_scores(X, y, frame):
    n = len(y)
    # Leverage/PRESS gives exact ordinary-least-squares leave-one-mask-out
    # predictions for any mask with full-rank deletion design.
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    h = np.einsum("ij,ji->i", X, np.linalg.pinv(X))
    predictions = np.empty(n, dtype=float)
    stable = h < 1 - 1e-8
    predictions[stable] = y[stable] - (y[stable]-fitted[stable])/(1-h[stable])
    # At near-unit leverage (notably a unique all-zero mask), PRESS is
    # numerically unstable: use the exact delete-one refit instead.
    for index in np.flatnonzero(~stable):
        keep = np.arange(n) != index
        predictions[index] = fit_predict(X, y, keep, ~keep)[0]
    lomo = r2(y, predictions)
    fam = frame.family.to_numpy()
    lofo_pred = np.empty(n, dtype=float)
    for f in FAMILIES:
        train = fam != f
        test = fam == f
        hard(np.any(train) and np.any(test), "Incomplete family CV")
        lofo_pred[test] = fit_predict(X, y, train, test)
    return lomo, r2(y, lofo_pred)

def permuted_delta(X, residualizer, yres, sst, descriptor, strata, rng):
    """10k within-k permutation tests using batched FWL matrix algebra."""
    pinv = np.linalg.pinv(X)
    def residualize(mat):
        return mat - (mat @ pinv.T) @ X.T
    observed_d = residualize(descriptor[None, :])[0]
    denom = float(observed_d @ observed_d)
    if denom <= 1e-24:
        return 0.0, 1.0
    observed = float((yres @ observed_d)**2 / denom / sst)
    count = 0
    for start in range(0, PERMS, 128):
        count_batch = min(128, PERMS-start)
        samples = np.broadcast_to(descriptor[None, :],
                                  (count_batch, len(descriptor))).copy()
        for row in samples:
            for ids in strata:
                row[ids] = descriptor[rng.permutation(ids)]
        dp = residualize(samples)
        ss = np.einsum("ij,ij->i", dp, dp)
        dot = dp @ yres
        delta = np.zeros(count_batch, dtype=float)
        good = ss > 1e-24
        delta[good] = dot[good]**2/ss[good]/sst
        count += int(np.count_nonzero(delta >= observed - 1e-14))
    return observed, float((count+1)/(PERMS+1))

# REV1-C analysis implementation. Base functions above copied verbatim at installation.
from statsmodels.stats.multitest import multipletests

REV_RUN_NAME = 'EAG_REV_C_classical'
REV_RUN = ROOT / '04_runs' / REV_RUN_NAME
REV_NET_REL = '04_runs/EAG_G4P/masks_per_seed_scores.csv'
REV_OED_REL = '04_runs/EAG_S04_oed/oed_battery_v1.parquet'
REV_SIM_CL_REL = '04_runs/EAG_S08_classical/scores_long.parquet'
REV_SIM_NET_REL = '04_runs/EAG_S_eval/sim_scores_S-CA_s42.parquet'
REV_A1_REL = '04_runs/EAG_A1_mechanism/univariate.csv'
REV_B = 10000
PERMS = 10000
REV_DESCRIPTORS = ('max_gap', 'OED_A', 'OED_D', 'N_inj')
REV_SOURCE_SHA = {'17_g4p_sealed_test.py': '28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa', '13_a1_protocol_mechanism.py': '62be5977f25809ef8536f167e8125b7e2a464e35b761df425edb4f96c6c4a65f'}  # installed by exact-source assembly; documented in provenance


def rev_commit_csv(path, frame):
    """Resume-safe exact-content write; never replace a committed artifact."""
    content = frame.to_csv(index=False,float_format='%.16g').encode('utf-8')
    if Path(path).exists():
        hard(Path(path).read_bytes() == content,
             f'Committed CSV changed across resume: {path}')
        return
    atomic_bytes(path,content)


def rev_commit_json(path, value):
    """Resume-safe exact-content write with the frozen G4P JSON encoding."""
    content=(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
    if Path(path).exists():
        hard(Path(path).read_bytes() == content,
             f'Committed JSON changed across resume: {path}')
        return
    atomic_bytes(path,content)


def rev_atomic_npy(path, data):
    path = Path(path)
    hard(not path.exists(), f'Checkpoint already exists: {path}')
    pending = path.with_name(path.name + '.pending')
    hard(not pending.exists(), f'Unresolved pending checkpoint: {pending}')
    try:
        with pending.open('xb') as stream:
            np.save(stream, data, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def rev_verified_sealed():
    """Hash all released/full/GT MAT files before permitting any MAT parsing."""
    manifest, manifest_sha = parse_manifest()
    primary, truths, full = sealed_names()
    verified = {'SHA256_MANIFEST.txt': manifest_sha}
    for name in primary + truths + full:
        hard(name in manifest, f'Missing sealed manifest entry: {name}')
        path = rpath(KTC_REL + '/' + name, sealed=True)
        hard(path.is_file(), f'Sealed file absent: {name}')
        sha = digest(path)
        hard(sha == manifest[name], f'SEALED SHA-256 FAIL: {name}')
        verified[name] = sha
    hard(len(verified) == 78, 'Expected 28 released + 21 GT + 28 full + manifest')
    return verified


def rev_input_hashes():
    sources = (BATTERY_REL, MAP_REL, S_R1_REL, S_MOMENTS_REL,
               D2_R1_REL, TRAIN_REL + '/ref.mat',
               *(TRAIN_REL + f'/data{p}.mat' for p in range(1,5)), REV_NET_REL,
               REV_OED_REL, REV_SIM_CL_REL, REV_SIM_NET_REL,
               VENDOR_REL + '/KTCScoring.py', VENDOR_REL + '/Mesh_sparse.mat',
               VENDOR_REL + '/KTCFwd.py', VENDOR_REL + '/KTCMeshing.py',
               VENDOR_REL + '/KTCRegularization.py', VENDOR_REL + '/KTCAux.py')
    hashes = {}
    for rel in sources:
        p = rpath(rel)
        hard(p.is_file(), f'Required non-sealed file missing: {rel}')
        sha = digest(p)
        if rel in SOURCE_SHAS:
            hard(sha == SOURCE_SHAS[rel], f'Frozen source SHA mismatch: {rel}')
        hashes[rel] = sha
    # A1 is optional and never recomputed.
    if rpath(REV_A1_REL).exists():
        hashes[REV_A1_REL] = digest(rpath(REV_A1_REL))
    return hashes


def rev_mask_descriptors(infos):
    battery = json.loads(rpath(BATTERY_REL).read_text('utf-8'))
    raw = {str(row['id']): row for row in battery['masks']}
    oed = pd.read_parquet(rpath(REV_OED_REL))
    hard('id' in oed.columns, 'OED parquet id field not found')
    hard(oed['id'].is_unique, 'OED IDs not unique')
    oed = oed.set_index('id')
    rows = []
    for item in infos:
        mid = item['mask_id']
        hard(mid in raw and mid in oed.index, f'Missing canonical descriptor {mid}')
        observed = oed.loc[mid]
        hard(int(observed['N_valid']) == item['N_valid'] and
             int(observed['k']) == item['k'] and
             observed['family'] == item['family'], f'OED mismatch {mid}')
        maxgap, _ = lost_geometry(list(map(int, raw[mid]['E_off'])))
        rows.append(dict(mask_id=mid, family=item['family'], k=item['k'],
                         N_valid=item['N_valid'], max_gap=int(maxgap),
                         OED_A=float(observed['OED_A']),
                         OED_D=float(observed['OED_D']),
                         N_inj=int(observed['N_inj'])))
    df = pd.DataFrame(rows)
    hard(len(df) == 168 and df.mask_id.is_unique and
         df.loc[df.mask_id.eq('M121'), 'N_valid'].item() == 0,
         'Canonical/OED descriptor identity invalid')
    hard(np.isfinite(df[list(REV_DESCRIPTORS)].to_numpy(dtype=float)).all(),
         'Nonfinite descriptors')
    return df


def rev_network_raw(infos):
    df = pd.read_csv(rpath(REV_NET_REL))
    required = {'level', 'phantom', 'mask_id', 'model', 'seed', 'family',
                'k', 'N_valid', 'official_ktc_score'}
    hard(required.issubset(df.columns), f'G4P CSV missing {required-set(df.columns)}')
    known = [f'S-CA_s{i}' for i in SEEDS]
    sub = df[df.model.isin(known)].copy()
    hard(len(sub) == 21*168*3, 'S-CA measured seed-mask rows not 21*168*3')
    hard(not sub.duplicated(['level', 'phantom', 'mask_id', 'model']).any(),
         'S-CA duplicate level/phantom/mask/seed row')
    hard(set(sub.model) == set(known) and set(sub.mask_id) == {i['mask_id'] for i in infos},
         'S-CA seed or mask coverage mismatch')
    for seed in SEEDS:
        matched = sub.model.eq(f'S-CA_s{seed}')
        hard(sub.loc[matched,'seed'].astype(int).eq(seed).all(),
             f'S-CA model/seed mismatch {seed}')
    hard((sub.groupby(['level', 'phantom', 'mask_id']).size() == 3).all() and
         len(sub.groupby(['level', 'phantom', 'mask_id'])) == 21*168,
         'S-CA measured seed coverage mismatch')
    sub['key'] = sub.apply(lambda x: f'L{int(x.level)}_P{int(x.phantom)}', axis=1)
    hard(set(sub.key) == {f'L{L}_P{p}' for L in range(1,8) for p in range(1,4)},
         'S-CA phantom count mismatch')
    hard(np.isfinite(sub.official_ktc_score.to_numpy(float)).all(),
         'S-CA scores nonfinite')
    for item in infos:
        x = sub[sub.mask_id.eq(item['mask_id'])]
        hard((x.family == item['family']).all() and
             (x.k == item['k']).all() and (x.N_valid == item['N_valid']).all(),
             f'S-CA mask metadata mismatch {item["mask_id"]}')
    group = sub.groupby(['level', 'phantom', 'key', 'mask_id'], as_index=False,
                        sort=False).official_ktc_score.mean()
    hard(len(group) == 21*168, 'Seed-averaged S-CA scores incomplete')
    return df, group


def rev_sim_scores(descriptors):
    classical = pd.read_parquet(rpath(REV_SIM_CL_REL))
    network = pd.read_parquet(rpath(REV_SIM_NET_REL))
    hard({'sample_id', 'score_ktc'}.issubset(classical.columns) and
         {'sample_id', 'score_ktc'}.issubset(network.columns),
         'Simulation score columns missing')
    # Only the frozen canonical map may resolve a legacy per-battery mask_id.
    # Never infer identity from row order or electrode count.
    mapping = pd.read_csv(rpath(MAP_REL),dtype=str)
    hard(mapping.mask_id.is_unique, 'Frozen canonical map IDs are not unique')
    for label, frame in [('classical', classical), ('network', network)]:
        if 'canonical_mask_id' not in frame.columns:
            hard('mask_id' in frame.columns,
                 f'{label}: canonical_mask_id and mask_id both absent')
            mapped = frame.merge(mapping[['mask_id','canonical_mask_id']],
                                 on='mask_id',how='left',validate='many_to_one')
            hard(mapped.canonical_mask_id.notna().all(),
                 f'{label}: mask IDs absent from the frozen mapping')
            if label=='classical': classical=mapped
            else: network=mapped
    if 'model' in classical.columns:
        vals = classical.model.astype(str).str.lower()
        hard('classical' in set(vals), 'S08 does not contain classical model')
        classical = classical.loc[vals.eq('classical')].copy()
    if 'arm' in classical.columns and 'model' not in classical.columns:
        vals = classical.arm.astype(str).str.lower()
        if 'classical' in set(vals):
            classical = classical.loc[vals.eq('classical')].copy()
    if 'arm' in network.columns:
        hard('S-CA' in set(network.arm), 'Simulation network arm S-CA absent')
        network = network.loc[network.arm.eq('S-CA')].copy()
    if 'seed' in network.columns:
        network = network.loc[network.seed.astype(int).eq(42)].copy()
    columns = ['sample_id', 'canonical_mask_id', 'score_ktc']
    a = classical[columns].rename(columns={'score_ktc': 'classical'})
    b = network[columns].rename(columns={'score_ktc': 'network'})
    for label, frame, value in [('classical',a,'classical'),('network',b,'network')]:
        if frame.duplicated(columns[:2]).any():
            spans=frame.groupby(columns[:2])[value].agg(lambda x: x.max()-x.min())
            hard(np.isfinite(spans.to_numpy(float)).all() and
                 float(spans.max()) <= 1e-9,
                 f'{label}: duplicate canonical mask predictions disagree')
            frame=frame.drop_duplicates(columns[:2],keep='first')
            if label=='classical': a=frame
            else: b=frame
    hard(not a.duplicated(columns[:2]).any() and
         not b.duplicated(columns[:2]).any(),
         'Simulation sample/canonical-mask scores not unique after deduplication')
    mids = set(descriptors.mask_id)
    a = a[a.canonical_mask_id.isin(mids)]
    b = b[b.canonical_mask_id.isin(mids)]
    paired = a.merge(b, on=columns[:2], how='inner', validate='one_to_one')
    hard(len(paired) > 0, 'No classical/S-CA simulation sample join')
    shared = set(paired.sample_id.unique())
    hard(len(shared) >= 150, f'Insufficient common simulation samples: {len(shared)}')
    # Select samples observed for all 168 masks in both methods, so every mask
    # is weighted equally in simulation-only optimization.
    masks_per_sample = paired.groupby('sample_id').canonical_mask_id.nunique()
    complete_ids = set(masks_per_sample[masks_per_sample.eq(168)].index)
    hard(len(complete_ids) >= 150,
         f'Fewer than 150 simulation samples shared by ALL 168 masks: {len(complete_ids)}')
    paired = paired[paired.sample_id.isin(complete_ids)]
    hard(len(paired) == len(complete_ids)*168 and
         paired.canonical_mask_id.nunique() == 168,
         'Simulation complete-mask intersection invalid')
    hard(np.isfinite(paired[['classical','network']].to_numpy(float)).all(),
         'Simulation scores nonfinite')
    means = paired.groupby('canonical_mask_id', as_index=False)[['classical','network']].mean()
    means = descriptors.merge(means, left_on='mask_id',right_on='canonical_mask_id',
                              how='inner', validate='one_to_one')
    hard(len(means) == 168, 'Simulation mean alignment incorrect')
    return means, len(complete_ids)


def rev_gate(means):
    best = None
    for descriptor in ('max_gap', 'OED_D'):
        x = means[descriptor].to_numpy(float)
        classical = means.classical.to_numpy(float)
        network = means.network.to_numpy(float)
        for t in np.unique(x):
            score = float(np.where(x >= t, classical, network).mean())
            candidate = {'descriptor': descriptor, 'threshold': float(t),
                         'simulation_mean_ktc': score}
            if best is None or score > best['simulation_mean_ktc'] + 1e-14:
                best = candidate
    hard(best is not None, 'Hybrid simulation gate search empty')
    chosen = means[best['descriptor']].to_numpy(float) >= best['threshold']
    hard(abs(np.where(chosen, means.classical, means.network).mean() -
             best['simulation_mean_ktc']) < 1e-12,
         'Hybrid gate objective self-check failed')
    best['n_classical_masks'] = int(chosen.sum())
    best['n_network_masks'] = int((~chosen).sum())
    best['selection_source'] = 'simulation only (no sealed-data selection)'
    best['tie_break'] = 'max first; descriptor max_gap before OED_D; ascending threshold'
    return best


def rev_score_matrices(classical_frame, net_frame, infos):
    keys = [f'L{L}_P{p}' for L in range(1,8) for p in range(1,4)]
    masks = [item['mask_id'] for item in infos]
    for label, frame in [('classical', classical_frame), ('S-CA', net_frame)]:
        hard(len(frame) == 21*168 and
             not frame.duplicated(['key','mask_id']).any(),
             f'{label} measured score pairing malformed')
    def matrix(frame):
        a = frame.pivot(index='key',columns='mask_id',values='official_ktc_score')
        a = a.reindex(index=keys,columns=masks)
        hard(a.notna().all().all(), 'Measured score pivot contains missing values')
        return a.to_numpy(dtype=float)
    cl = matrix(classical_frame)
    nw = matrix(net_frame)
    hard(cl.shape == nw.shape == (21,168), 'Measured scores shape != 21x168')
    return keys, masks, cl, nw


def rev_boot_delta(a, b, rng):
    """Cluster bootstrap by phantom (resample 21 row indices, not masks)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    hard(a.shape == b.shape and a.shape[0] == 21 and a.ndim == 2,
         'Bootstrap requires paired 21-phantom matrices')
    obs = float((a-b).mean())
    per_phantom = (a-b).mean(axis=1)
    indices = rng.integers(0, 21, size=(REV_B,21))
    draws = per_phantom[indices].mean(axis=1)
    ci = np.quantile(draws, [0.025, 0.975]).astype(float)
    hard(np.isfinite(ci).all() and ci[0] <= ci[1], 'Bootstrap CI invalid')
    return {'mean': obs, 'ci95_low': float(ci[0]), 'ci95_high': float(ci[1])}


def rev_mechanism(descriptors, masks, cl, nw):
    table = descriptors.set_index('mask_id').loc[masks].reset_index()
    outcomes = {'classical': cl.mean(axis=0), 'S-CA': nw.mean(axis=0)}
    Xbase = design_base(table)
    M = np.eye(168) - Xbase @ np.linalg.pinv(Xbase)
    ks = table.k.to_numpy(dtype=int)
    strata = [np.flatnonzero(ks == k) for k in np.unique(ks)]
    rows=[]
    for method, y in outcomes.items():
        hard(np.isfinite(y).all(), f'Measured {method} y nonfinite')
        fit = Xbase @ np.linalg.lstsq(Xbase,y,rcond=None)[0]
        base_r2 = r2(y,fit)
        lo_base, lf_base = cv_scores(Xbase,y,table)
        sst = float(np.sum((y-y.mean())**2))
        yres = M @ y
        method_rows=[]
        for desc in REV_DESCRIPTORS:
            x=table[desc].to_numpy(float)
            augmented=np.column_stack((Xbase,x))
            fitted=augmented @ np.linalg.lstsq(augmented,y,rcond=None)[0]
            delta=float(r2(y,fitted) - base_r2)
            perm_delta, pval = permuted_delta(Xbase,M,yres,sst,x,strata,
                                               np.random.default_rng(42))
            hard(abs(delta-perm_delta) < 1e-7,
                 f'FWL/OLS delta R2 disagreement: {method}/{desc}')
            lo,lf=cv_scores(augmented,y,table)
            method_rows.append(dict(dataset='measured',scenario='with_M121',
                                    method=method,descriptor=desc,n_masks=168,
                                    base_R2=float(base_r2),delta_R2=delta,
                                    LOMO_R2_gain=float(lo-lo_base),
                                    LOFO_R2_gain=float(lf-lf_base),
                                    permutation_p=float(pval),permutations=PERMS))
        p_adj=multipletests([r['permutation_p'] for r in method_rows],method='holm')[1]
        for row,p in zip(method_rows,p_adj):
            row['p_Holm']=float(p)
        rows += method_rows
    a1 = rpath(REV_A1_REL)
    if a1.exists():
        prior = pd.read_csv(a1)
        hard({'scenario','target','descriptor','delta_R2','permutation_p',
              'LOFO_R2_gain'}.issubset(prior.columns),
             'A1 existing simulation univariate schema incompatible')
        sub=prior[prior.target.isin(['B0','classical'])].copy()
        for _,item in sub.iterrows():
            if item['descriptor'] not in REV_DESCRIPTORS:
                continue
            rows.append(dict(dataset='simulation_existing_A1',scenario=item.scenario,
                             method=('pilot_B0' if item.target=='B0' else 'classical'),
                             descriptor=item.descriptor,n_masks=int(item.n_masks),
                             base_R2=float('nan'),delta_R2=float(item.delta_R2),
                             LOMO_R2_gain=float(item.LOMO_R2_gain),
                             LOFO_R2_gain=float(item.LOFO_R2_gain),
                             permutation_p=float(item.permutation_p),
                             permutations=int(item.permutations),
                             p_Holm=float(item.p_Holm)))
    out=pd.DataFrame(rows)
    hard(len(out.query("dataset == 'measured'")) == 8,
         'Expected 2 methods x 4 descriptors on measured data')
    return out


def rev_F2(descriptors, masks, cl, nw):
    m = descriptors.set_index('mask_id').loc[masks]
    records=[]
    rng=np.random.default_rng(42)
    for group,families in [('seen_C_R',('C','R')),('unseen_D_P',('D','P'))]:
        for k in sorted(set(m.k)):
            selected=np.flatnonzero((m.k.to_numpy()==k) & m.family.isin(families).to_numpy())
            if not len(selected):
                continue
            for method, data in [('classical',cl),('S-CA',nw)]:
                a=data[:,selected]
                means=a.mean(axis=1)
                idx=rng.integers(0,21,size=(REV_B,21))
                boot=means[idx].mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                records.append(dict(k=int(k),family_group=group,method=method,
                                    n_masks=int(len(selected)),n_phantoms=21,
                                    mean_ktc=float(a.mean()),ci95_low=float(lo),
                                    ci95_high=float(hi),bootstrap_draws=REV_B))
    hard(records and set(r['method'] for r in records)=={'classical','S-CA'},
         'F2 grouping failed')
    return pd.DataFrame(records)


def rev_hybrid(descriptors, keys, masks, cl, nw, rule):
    d=descriptors.set_index('mask_id').loc[masks]
    selection=d[rule['descriptor']].to_numpy(float) >= rule['threshold']
    hy=np.where(selection[None,:],cl,nw)
    oracle=np.maximum(cl.mean(axis=0),nw.mean(axis=0)).mean()
    hard(hy.shape==(21,168) and np.allclose(hy[:,selection],cl[:,selection]) and
         np.allclose(hy[:,~selection],nw[:,~selection]),
         'Frozen simulation-gate application failed')
    rng=np.random.default_rng(42)
    gap_hn=rev_boot_delta(hy,nw,rng)
    gap_hc=rev_boot_delta(hy,cl,rng)
    gap_nc=rev_boot_delta(nw,cl,rng)
    records=[]
    for j,key in enumerate(keys):
        L,P=map(int,re.fullmatch(r'L(\d+)_P(\d+)',key).groups())
        for q,mid in enumerate(masks):
            records.append(dict(level=L,phantom=P,key=key,mask_id=mid,
                                family=str(d.iloc[q].family),k=int(d.iloc[q].k),
                                N_valid=int(d.iloc[q].N_valid),
                                selected_method=('classical' if selection[q] else 'S-CA'),
                                classical_ktc=float(cl[j,q]),
                                S_CA_ktc=float(nw[j,q]),
                                hybrid_ktc=float(hy[j,q])))
    assert len(records) == 21*168
    result={'n_phantoms':21,'n_masks':168,'measured_network_mean_ktc':float(nw.mean()),
            'measured_classical_mean_ktc':float(cl.mean()),
            'measured_hybrid_mean_ktc':float(hy.mean()),
            'oracle_per_mask_mean_ktc_descriptive_upper_bound':float(oracle),
            'hybrid_minus_network':gap_hn,'hybrid_minus_classical':gap_hc,
            'S_CA_minus_classical':gap_nc}
    hard(result['measured_hybrid_mean_ktc'] <= oracle+1e-12,
         'Hybrid measured result exceeds per-mask oracle')
    return pd.DataFrame(records),result


def rev_classical_l1_check(frame, old):
    prior = old[old.model.eq('classical')].copy()
    prior = prior.loc[prior.level.astype(int).eq(1)]
    hard(len(prior)==3*168 and
         not prior.duplicated(['level','phantom','mask_id']).any(),
         'Original G4P L1 classical baseline coverage incorrect')
    new=frame.loc[frame.level.eq(1), ['level','phantom','mask_id','official_ktc_score']]
    both=new.merge(prior[['level','phantom','mask_id','official_ktc_score']],
                   on=['level','phantom','mask_id'],suffixes=('_new','_old'),
                   validate='one_to_one')
    hard(len(both)==504, 'L1 classical G4P reproduction join incomplete')
    maximum=float(np.abs(both.official_ktc_score_new -
                         both.official_ktc_score_old).max())
    hard(maximum <= 1e-9,
         f'Level-1 Classical/G4P mismatch {maximum:.12g} > 1e-9')
    print(f'REV_C_CLASSICAL_L1_REPRO_PASS max_abs_diff={maximum:.12g}',flush=True)
    return maximum


def rev_prediction_checkpoint(path):
    hard(path.is_file(), f'Missing checkpoint: {path}')
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    hard(a.shape==(168,*IMAGE_SHAPE) and a.dtype==np.uint8 and np.all(a<=2),
         f'Invalid classical prediction checkpoint {path.name}')
    return a


def rev_score_predictions(keys, infos):
    engine=FastKTC()
    rows=[]
    for key in keys:
        L,P=map(int,re.fullmatch(r'L(\d+)_P(\d+)',key).groups())
        path=REV_RUN/'classical_partials'/f'CLASSICAL_{key}.npy'
        values=rev_prediction_checkpoint(path)
        mat=sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat',
                       ('truth',))
        truth=label_image(mat['truth'],key+' truth')
        truth_cache=engine.truth_cache(truth)
        for j,item in enumerate(infos):
            score=engine.score(values[j],truth_cache)
            rows.append(dict(level=L,phantom=P,key=key,mask_id=item['mask_id'],
                             family=item['family'],k=item['k'],
                             N_valid=item['N_valid'],official_ktc_score=score))
        print(f'REV_C_CLASSICAL_SCORED={key}:168/168',flush=True)
    return pd.DataFrame(rows)


def rev_compute_classical(infos, old):
    keys = [f'L{L}_P{P}' for L in range(1,8) for P in range(1,4)]
    partial=REV_RUN/'classical_partials'
    partial.mkdir(exist_ok=True)
    inj,mpat,_=train_inputs()
    levels=fixed_masks(inj,mpat)
    hard(len(infos)==168,'Classical 168 masks required')
    released,refs=released_data(inj,mpat,levels)
    full_ok,full,full_refs=full_data_check(inj,mpat,levels,released,refs,True)
    hard(full_ok and len(full)==21, 'All 21 full sealed measurements required')
    vendor=load_vendor()
    scorer_preflight(vendor[3])
    operator=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    for L in range(1,8):
        files=[partial/f'CLASSICAL_L{L}_P{P}.npy' for P in range(1,4)]
        present=[p.exists() for p in files]
        if all(present):
            for p in files: rev_prediction_checkpoint(p)
            print(f'REV_C_L{L}_CHECKPOINT_REUSED=3/3',flush=True)
        else:
            for p in files:
                pending=p.with_name(p.name+'.pending')
                if pending.exists():
                    pending.unlink()  # recover only incomplete, uncommitted checkpoint
                    print(f'REV_C_INCOMPLETE_PARTIAL_REMOVED={pending.name}',flush=True)
            w=operator.weights(refs[L])  # one fixed weight vector per reference
            stack=np.zeros((3,168,*IMAGE_SHAPE),np.uint8)
            voltages=[full[(L,P)] for P in range(1,4)]
            for j,item in enumerate(infos):
                preds=operator.predict_many(refs[L],voltages,item['mask'],weights=w)
                for p in range(3): stack[p,j]=preds[p]
                if (j+1)%24==0 or j==167:
                    print(f'REV_C_CLASSICAL_L{L}_MASKS={j+1}/168',flush=True)
            for p,f in enumerate(files):
                if f.exists():
                    hard(np.array_equal(rev_prediction_checkpoint(f),stack[p]),
                         f'Partial checkpoint content differs on resume: {f}')
                else:
                    rev_atomic_npy(f,stack[p])
            del stack
        if L==1:
            test=rev_score_predictions(keys[:3],infos)
            rev_classical_l1_check(test,old)  # HARD STOP before L2..L7
    del operator
    frames=rev_score_predictions(keys,infos)
    hard(len(frames)==21*168,'Classical measured mask score coverage incomplete')
    return frames


def rev_archive_predictions(keys):
    out=REV_RUN/'classical_predictions_masks.npz'
    if out.exists():
        with zipfile.ZipFile(out,'r') as z:
            expected={f'CLASSICAL_{key}.npy' for key in keys}
            hard(set(z.namelist())==expected and z.testzip() is None,
                 'Existing prediction NPZ invalid on resume')
        return
    pending=out.with_name(out.name+'.pending')
    if pending.exists():
        pending.unlink()  # an incomplete ZIP is never a valid completed archive
        print('REV_C_INCOMPLETE_NPZ_PENDING_REMOVED',flush=True)
    with pending.open('xb') as raw:
        with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED,
                             compresslevel=3,allowZip64=True) as archive:
            for key in keys:
                src=REV_RUN/'classical_partials'/f'CLASSICAL_{key}.npy'
                rev_prediction_checkpoint(src)
                archive.write(src,arcname=f'CLASSICAL_{key}.npy')
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(pending,out)
    with zipfile.ZipFile(out,'r') as z:
        hard(len(z.namelist())==21 and z.testzip() is None,
             'Classical NPZ failed ZIP64 CRC validation')
    print('REV_C_CLASSICAL_PREDICTIONS_NPZ_PASS',flush=True)


def rev_registry_entry(script_sha, manifest_sha):
    candidates=(ROOT/'RUN_REGISTRY.md',ROOT/'06_prereg/RUN_REGISTRY.md',
                ROOT/'records/RUN_REGISTRY.md')
    existing=[p for p in candidates if p.is_file()]
    hard(len(existing)==1, 'Cannot identify a unique existing RUN_REGISTRY.md')
    path=existing[0]
    old=path.read_text('utf-8')
    ident='| '+REV_RUN_NAME+' |'
    if any(line.startswith(ident) for line in old.splitlines()):
        hard(sum(line.startswith(ident) for line in old.splitlines())==1,
             'Duplicate REV1-C registry entries')
        return str(path.relative_to(ROOT))
    hard('| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |' in old,
         'Existing RUN_REGISTRY table header differs from G4P')
    date=datetime.now(timezone.utc).date().isoformat()
    row=(f'| {REV_RUN_NAME} | REV1-C (E2/E11) | '
         f'03_scripts/28_rev_classical_masks.py@{script_sha} | '
         f'SEALED_SHA256_MANIFEST@{manifest_sha} | 42 | '
         f'04_runs/{REV_RUN_NAME}/ | PASS | {date} |')
    # Append a row to the existing registry only, without modifying its prior records.
    with path.open('a',encoding='utf-8',newline='\n') as stream:
        if not old.endswith('\n'):stream.write('\n')
        stream.write(row+'\n')
    return str(path.relative_to(ROOT))


def rev_preflight(verify_sealed=True):
    hard(Path(__file__).resolve()==(ROOT/'03_scripts/28_rev_classical_masks.py').resolve(),
         'REV1-C script must be installed under 03_scripts')
    torch.manual_seed(42)
    hashes=rev_input_hashes()
    inj,mpat,_=train_inputs()
    levels=fixed_masks(inj,mpat)
    infos=canonical_masks(inj,mpat)
    r1_frozen()  # verify locked calibration; no refitting or network inference
    descriptors=rev_mask_descriptors(infos)
    old,network=rev_network_raw(infos)
    sim,n_samples=rev_sim_scores(descriptors)
    hard(n_samples>=150, 'Simulation pairing gate under 150 samples')
    if verify_sealed:
        sealed=rev_verified_sealed()
    else:
        manifest,manifest_sha=parse_manifest()
        primary,truths,full=sealed_names()
        hard(all(name in manifest for name in primary+truths+full),
             'Sealed manifest incomplete')
        sealed={'SHA256_MANIFEST.txt':manifest_sha}
    hard(len(infos)==168 and len(network)==21*168 and len(sim)==168,
         'REV1-C preflight population counts disagree')
    print('REV_C_PREFLIGHT_PASS masks=168 phantoms=21 seeds=3 '\
          f'sim_common_samples={n_samples} sealed_SHA_verified={verify_sealed}',flush=True)
    return hashes,sealed,infos,old,network,descriptors,sim,n_samples


def rev_selftest():
    torch.manual_seed(42)
    assert lost_geometry([])==(0,0)
    assert lost_geometry([31,32,1,2])[0]==4
    assert len(np.unique(np.random.default_rng(42).integers(0, 21, size=100)))>1
    x=np.tile(np.arange(168,dtype=float), (21,1))/168
    a=x+0.1
    b=x
    interval=rev_boot_delta(a,b,np.random.default_rng(42))
    assert abs(interval['mean']-.1)<1e-12
    assert abs(interval['ci95_low']-.1)<1e-12
    frame=pd.DataFrame({'max_gap':[0,1,2],'OED_D':[1,2,3],
                        'classical':[0.1,0.8,0.9],
                        'network':[0.9,0.5,0.1]})
    rule=rev_gate(frame)
    assert rule['descriptor']=='max_gap' and rule['threshold']==1.0
    assert abs(rule['simulation_mean_ktc']-(.9+.8+.9)/3)<1e-12
    print('REV_C_SELF_TEST_PASS seed=42 bootstrap=10000 gate=simulation_only',flush=True)


def rev_start_or_resume(input_hashes, sealed_hashes, resume):
    input_bundle=dict(input_hashes)
    input_bundle.update({'sealed/'+key:val for key,val in sealed_hashes.items()})
    if REV_RUN.exists():
        hard(resume, f'Run folder exists; --resume required: {REV_RUN}')
        checkpoint=REV_RUN/'inputs_lock.json'
        hard(checkpoint.is_file(), 'Cannot resume without existing inputs_lock.json')
        previous=json.loads(checkpoint.read_text('utf-8'))
        hard(previous.get('input_sha256')==input_bundle and
             previous.get('script_sha256')==digest(Path(__file__)),
             'Resume refused: input/script SHA changed')
        hard(not (REV_RUN/'provenance.json').exists(),
             'Completed run already has provenance.json; cannot resume')
        return previous
    hard(not resume, '--resume requires an existing run folder')
    hard(REV_RUN.parent.is_dir(),'04_runs directory missing')
    REV_RUN.mkdir(exist_ok=False)
    record={'run_name':REV_RUN_NAME,'start_utc':utc(),
            'script_sha256':digest(Path(__file__)),
            'input_sha256':input_bundle,
            'analysis_type':'post hoc (REV1), no model selection on sealed data',
            'original_sources_sha256':REV_SOURCE_SHA,
            'data_access':'read-only, all sealed SHA-256 verified before MAT parsing',
            'network_retrained':False}
    dump_json(REV_RUN/'inputs_lock.json',record)
    return record


def rev_vendor_smoke():
    """Non-sealed preflight of the unchanged official Classical and KTC scorer."""
    inj,mpat,_=train_inputs()
    vendor=load_vendor()
    scorer_preflight(vendor[3])
    operator=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    reference=loadmat(rpath(TRAIN_REL+'/ref.mat'),variable_names=('Uelref',))
    measured=loadmat(rpath(TRAIN_REL+'/data1.mat'),variable_names=('Uel',))
    ref=v2356(reference['Uelref'],'Classical development ref')
    voltage=v2356(measured['Uel'],'Classical development example')
    output=operator.predict_many(ref,[voltage],physical_mask(inj,mpat,[]))
    hard(len(output)==1 and output[0].shape==IMAGE_SHAPE and
         np.isin(output[0],(0,1,2)).all(), 'Classical development smoke failed')
    print('REV_C_KTC_SCORER_AND_CLASSICAL_SMOKE_PASS',flush=True)


def rev_main():
    parser=argparse.ArgumentParser(description='REV1-C classical masks/mechanism/hybrid; CPU only')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--self-test',action='store_true')
    modes.add_argument('--preflight',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    hard(not (args.resume and (args.preflight or args.self_test)),
         '--resume is for the full run only')
    if args.self_test:
        rev_selftest()
        return
    hashes,sealed,infos,old,net,descriptors,sim,nsamples=rev_preflight(True)
    if args.preflight:
        rev_vendor_smoke()
        hard(not REV_RUN.exists(), 'Run folder already exists, preflight run would overlap')
        print('REV_C_PREFLIGHT_NO_WRITES_PASS',flush=True)
        return
    start=rev_start_or_resume(hashes,sealed,args.resume)
    classical_path=REV_RUN/'classical_mask_scores.csv'
    if classical_path.is_file():
        classical=pd.read_csv(classical_path)
        hard(len(classical)==21*168,'Existing scored file incomplete')
        rev_classical_l1_check(classical,old)
        hard((REV_RUN/'classical_predictions_masks.npz').exists(),
             'Existing classical scores lack prediction NPZ')
    else:
        classical=rev_compute_classical(infos,old)
        rev_classical_l1_check(classical,old)
        rev_archive_predictions([f'L{L}_P{p}' for L in range(1,8) for p in range(1,4)])
        rev_commit_csv(classical_path,classical)
    keys,masks,cl,nw=rev_score_matrices(classical,net,infos)
    measured=rev_mechanism(descriptors,masks,cl,nw)
    rev_commit_csv(REV_RUN/'mechanism_measured.csv',measured)
    rule=rev_gate(sim)
    rule['n_common_simulation_samples']=int(nsamples)
    rev_commit_json(REV_RUN/'hybrid_rule.json',rule)
    hybrid,hybrid_stats=rev_hybrid(descriptors,keys,masks,cl,nw,rule)
    rev_commit_csv(REV_RUN/'hybrid_measured.csv',hybrid)
    f2=rev_F2(descriptors,masks,cl,nw)
    rev_commit_csv(REV_RUN/'F2_classical_by_k_plot_data.csv',f2)
    by_k=[{'k':int(k),'classical_mean':float(cl[:,descriptors.set_index('mask_id').loc[masks].k.to_numpy()==k].mean()),
           'n_masks':int(np.sum(descriptors.set_index('mask_id').loc[masks].k.to_numpy()==k))}
          for k in sorted(descriptors.k.unique())]
    summary={'run_name':REV_RUN_NAME,'n_masks':168,'n_phantoms':21,
             'classical_overall_mean':float(cl.mean()),'classical_by_k':by_k,
             'hybrid_sim_rule':rule,'hybrid_measured':hybrid_stats,
             'mechanism_measured':measured.query("dataset == 'measured'").to_dict('records'),
             'mechanism_simulation_appended':bool('simulation_existing_A1' in set(measured.dataset)),
             'analysis_type':'post hoc (REV1), no model selection on sealed data'}
    rev_commit_json(REV_RUN/'summary.json',summary)
    # All substantive artifacts exist before the registry/provenance COMPLETE gate.
    artifact_names=['classical_mask_scores.csv','classical_predictions_masks.npz',
                    'mechanism_measured.csv','hybrid_rule.json','hybrid_measured.csv',
                    'F2_classical_by_k_plot_data.csv','summary.json']
    output_sha={name:digest(REV_RUN/name) for name in artifact_names}
    registry=rev_registry_entry(start['script_sha256'],sealed['SHA256_MANIFEST.txt'])
    provenance=dict(start)
    provenance.update(status='COMPLETE',end_utc=utc(),output_sha256=output_sha,
                      registry_path=registry)
    dump_json(REV_RUN/'provenance.json',provenance)
    print(f'=== REV1 SUMMARY {REV_RUN_NAME} ===',flush=True)
    print(f'CLASSICAL_MEAN={cl.mean():.4f} masks=168 phantoms=21',flush=True)
    for row in by_k:
        print(f'CLASSICAL_K{row["k"]}={row["classical_mean"]:.4f} N_MASKS={row["n_masks"]}',flush=True)
    ci=hybrid_stats['S_CA_minus_classical']
    print(f'S_CA_MINUS_CLASSICAL={ci["mean"]:.4f} CI95=[{ci["ci95_low"]:.4f},{ci["ci95_high"]:.4f}]',flush=True)
    for record in summary['mechanism_measured']:
        print(f'MECHANISM_{record["method"]}_{record["descriptor"]} '
              f'delta_R2={record["delta_R2"]:.4f} p={record["permutation_p"]:.4f} '
              f'Holm={record["p_Holm"]:.4f} LOFO_GAIN={record["LOFO_R2_gain"]:.4f}',flush=True)
    print(f'GATE_DESCRIPTOR={rule["descriptor"]} THRESHOLD={rule["threshold"]:.4f} '
          f'SIM_N={nsamples} N_CLASSICAL_MASKS={rule["n_classical_masks"]}',flush=True)
    for name in ('measured_network_mean_ktc','measured_classical_mean_ktc',
                 'measured_hybrid_mean_ktc','oracle_per_mask_mean_ktc_descriptive_upper_bound'):
        print(f'{name.upper()}={hybrid_stats[name]:.4f}',flush=True)
    for name in ('hybrid_minus_network','hybrid_minus_classical'):
        val=hybrid_stats[name]
        print(f'{name.upper()}={val["mean"]:.4f} CI95=[{val["ci95_low"]:.4f},{val["ci95_high"]:.4f}]',flush=True)
    print('REV_C_RUN_PASS provenance=COMPLETE',flush=True)


if __name__=='__main__':
    rev_main()
