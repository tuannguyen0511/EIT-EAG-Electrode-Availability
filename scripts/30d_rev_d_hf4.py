#!/usr/bin/env python3
"""EIT_EAG G4': preregistered, one-shot KTC2023 sealed test.

Three stages: pre-sealed freezing; prediction-only sealed inputs; score only
AFTER immutable prediction archives are hashed and locked. No model tuning.
Never import a previous experiment script. The sole permitted re-entry is
--score-only after an intact predictions_lock.json has been committed.
"""
from __future__ import annotations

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





# Exact G4P source blocks, line-for-line unchanged.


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


def model_info():
    sources = OrderedDict()
    for arm in S_ARMS:
        for seed in SEEDS:
            sources[f'{arm}_s{seed}'] = f'04_runs/EAG_S_{arm}_s{seed}/best.pt'
    sources['pilot_B0'] = '04_runs/EAG_S05_B0_seed42/best.pt'
    sources['pilot_M1'] = '04_runs/EAG_M_M1_seed42/best.pt'
    return sources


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
                                                mode='bilinear', align_corners=False), e3), 1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:],
                                                mode='bilinear', align_corners=False), e2), 1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:],
                                                mode='bilinear', align_corners=False), e1), 1))
        return F.interpolate(self.out(d1), size=IMAGE_SHAPE, mode='bilinear',
                             align_corners=False)


def infer32(model, signal, mask):
    hard(bool(mask.any()), 'Zero-channel inference must produce background without model')
    hard(np.asarray(signal).shape == (N,) and mask.shape == (N,), 'Model input invalid')
    signals = np.repeat(np.asarray(signal, dtype=np.float64)[None], BATCH, axis=0)
    m = np.broadcast_to(mask, (BATCH, N))
    features = np.concatenate((signals*m, m), axis=1).astype(np.float32)
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(torch.from_numpy(features).cuda(non_blocking=False))
    hard(torch.isfinite(logits).all().item(), 'Nonfinite sealed inference logits')
    pred = logits.argmax(1).byte().cpu().numpy()
    hard(pred.shape == (BATCH, *IMAGE_SHAPE) and
         np.array_equal(pred, np.broadcast_to(pred[:1], pred.shape)),
         'Frozen batch-32 inference mismatch')
    return pred[0].copy()


AXIS = np.arange(-160, 161, dtype=np.float64)


XX, YY = np.meshgrid(AXIS, AXIS)


KERNEL = np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)



# Exact 16b simulation split function.


def split_ids():
    path = safe_input(f"{SIM}/split.csv")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    hard(len(rows) == 6000, "Split total != 6000")
    ids = [int(r["id"]) for r in rows]
    hard(len(set(ids)) == 6000 and set(ids) == set(range(1, 6001)),
         "Invalid sample IDs")
    out = {k: sorted(int(r["id"]) for r in rows if r["split"] == k)
           for k in ("train", "val", "test")}
    hard(tuple(map(len, out.values())) == (4800, 600, 600),
         "Incorrect split sizes")
    return out



# Exact 14c FEM forward function.


def forward(solver, sigma, z):
    con = np.asarray(sigma, dtype=np.float64).reshape(-1, 1).copy()
    z = np.asarray(z, dtype=np.float64).reshape(32, 1).copy()
    hard(np.isfinite(con).all() and (con > 0).all() and
         np.isfinite(z).all() and (z >= Z0).all(), "Invalid FEM parameters")
    result = np.asarray(solver.SolveForward(con, z), dtype=np.float64).reshape(-1)
    hard(result.shape == (CHANNELS,) and np.isfinite(result).all(),
         "Invalid FEM output")
    return result



# Exact REV1-B level encoder.


def level_for_mask(mask):
    """Nearest N_valid KTC level; ties always select the lower level."""
    hard(LEVEL_NVALID is not None and len(LEVEL_NVALID) == 7,
         "KTC level reference uninitialized")
    n_valid = int(np.count_nonzero(mask))
    hard(0 <= n_valid <= 2356, "invalid mask N_valid")
    level = min(range(1, 8), key=lambda l: (abs(LEVEL_NVALID[l - 1] - n_valid), l))
    hard(1 <= level <= 7, "nearest KTC level outside 1..7")
    return level



# REV1-D additions. Original G4P, S and M0b functions above are copied verbatim.
from scipy.linalg import cho_factor, cho_solve
import gc

RUN_NAME = 'EAG_REV_D_eval'
RUN = ROOT / '04_runs' / RUN_NAME
SIM = SIM_REL
CHANNELS = N
Z0 = 1e-6
V2_REL = '02_data_sim/SIM_KTC32_V2'
B_RELS = {'LC': '04_runs/EAG_REV_B_LC_s42/best.pt',
          'PA': '04_runs/EAG_REV_B_PA_s42/best.pt',
          'S-CA': '04_runs/EAG_S_S-CA_s42/best.pt',
          'S-B': '04_runs/EAG_S_S-B_s42/best.pt'}
MODELS = ('S-CA', 'S-B', 'LC', 'PA', 'IMP')
PARTS = ('e3', 'e4', 'e7', 'e8')
REV_B_SHA = 'eb70a85bfe1cee47934587a7df9877cec0f53fc46f63a9f3fca1bd70e4cc5693'
REV_G4P_SHA = '28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa'
REV_LOCK = ROOT / '04_runs/EAG_G4P/predictions_lock.json'
REV_G4P = ROOT / '04_runs/EAG_G4P'
REV_16B = ROOT / '03_scripts/16b_s_evaluate.py'
REV_14C = ROOT / '03_scripts/14c_m0b_physical_library.py'
REV_29 = ROOT / '03_scripts/29_rev_train.py'
REV_17 = ROOT / '03_scripts/17_g4p_sealed_test.py'
REV_BOOT = 10000


def rev_sha(path):
    return digest(path)


def rev_write(path, data):
    path = Path(path)
    hard(path.parent.is_dir() and not path.exists(), f'Output occupied: {path}')
    pending = path.with_suffix(path.suffix+'.pending')
    hard(not pending.exists(), f'Pending output occupied: {pending}')
    try:
        with pending.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        hard(not path.exists(), 'Concurrent output appeared: '+str(path))
        os.replace(pending,path)
    finally:
        pending.unlink(missing_ok=True)


def rev_json(path,data):
    rev_write(path,(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode('utf8'))


def rev_csv(path,data):
    f = data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    rev_write(path,f.to_csv(index=False,float_format='%.16g').encode('utf8'))


def rev_parquet(path,frame):
    path=Path(path)
    hard(path.parent.is_dir() and not path.exists(),'Parquet output occupied')
    tmp=path.with_suffix('.parquet.pending')
    hard(not tmp.exists(),'Parquet pending exists')
    try:
        frame.to_parquet(tmp,index=False)
        hard(not path.exists(),'Concurrent parquet output')
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def rev_npz(path,**values):
    path=Path(path)
    hard(not path.exists(),'NPZ output occupied')
    tmp=path.with_suffix('.npz.pending')
    hard(not tmp.exists(),'NPZ pending exists')
    try:
        with tmp.open('xb') as f:
            np.savez_compressed(f,**values)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def rev_atomic_figure(fig,path):
    path=Path(path);tmp=path.with_name(path.name+'.pending.png')
    hard(not path.exists() and not tmp.exists(),'Figure output occupied')
    try:
        fig.savefig(tmp,format='png',dpi=250,bbox_inches='tight')
        os.replace(tmp,path)
    finally:
        plt.close(fig)
        tmp.unlink(missing_ok=True)


def rev_safe(rel, sealed=False):
    return rpath(rel,sealed=sealed)


def safe_input(rel):
    return rev_safe(rel)


def rev_frozen():
    """Read G4P locks; all source data remains read-only."""
    hard(REV_LOCK.is_file(),'G4P predictions_lock.json absent')
    lock=json.loads(REV_LOCK.read_text('utf8'))
    archive=REV_G4P/'predictions_masks.npz'
    hard(lock.get('status')=='PREDICTIONS_LOCKED' and
         lock.get('predictions_masks_sha256')==rev_sha(archive),
         'G4P masks archive SHA lock mismatch')
    levels=REV_G4P/'predictions_levels.npz'
    hard(lock.get('predictions_levels_sha256')==rev_sha(levels),
         'G4P levels archive SHA lock mismatch')
    hard(len(lock['mask_ids'])==168 and len(lock['arbitrary_scope'])==21,
         'G4P archive not full-mask 21 phantom scope')
    print('REV_D_G4P_FROZEN_ARCHIVES_SHA256_PASS',flush=True)
    return lock


def rev_hash_sealed():
    manifest,sha=parse_manifest()
    released,truths,full=sealed_names()
    out={'sha256_manifest':sha}
    for name in released+truths+full:
        hard(name in manifest, 'Sealed manifest item missing: '+name)
        path=rpath(KTC_REL+'/'+name,sealed=True)
        hard(path.is_file() and rev_sha(path)==manifest[name],
             'Sealed SHA256 mismatch: '+name)
        out[name]=manifest[name]
    hard(len(out)==78,'Sealed manifest coverage count invalid')
    print('REV_D_SEALED_SHA256_PASS=77',flush=True)
    return out


def rev_input_hashes(include_sealed=False):
    files=[REV_16B,REV_14C,REV_29,REV_17,
           REV_G4P/'predictions_masks.npz',REV_G4P/'predictions_levels.npz',
           REV_G4P/'masks_per_seed_scores.csv',REV_G4P/'levels_per_seed_scores.csv',
           REV_LOCK,ROOT/BATTERY_REL,ROOT/MAP_REL,ROOT/S_R1_REL,ROOT/S_MOMENTS_REL,
           ROOT/'04_runs/EAG_S_eval/sim_scores_S-CA_s42.parquet',
           ROOT/'04_runs/EAG_S_eval/sim_scores_S-B_s42.parquet',
           ROOT/'04_runs/EAG_S08_classical/test_ids_200.txt',
           ROOT/'03_scripts/ktc_vendor/Mesh_sparse.mat',
           ROOT/'03_scripts/ktc_vendor/Mesh_dense.mat',
           ROOT/'03_scripts/ktc_vendor/KTCFwd.py',
           ROOT/'03_scripts/ktc_vendor/KTCMeshing.py',
           ROOT/'03_scripts/ktc_vendor/KTCRegularization.py',
           ROOT/'03_scripts/ktc_vendor/KTCAux.py',
           ROOT/'03_scripts/ktc_vendor/KTCScoring.py',
           ROOT/'02_data_sim/SIM_KTC32_V1/split.csv',
           ROOT/(TRAIN_REL+'/ref.mat'),
           *(ROOT/rel for rel in B_RELS.values())]
    for p in range(1,5):files.append(ROOT/(TRAIN_REL+f'/data{p}.mat'))
    out={}
    for f in files:
        hard(f.is_file(),'Required input missing: '+str(f))
        out[str(f.relative_to(ROOT)).replace('\\','/')]=rev_sha(f)
    hard(out['03_scripts/17_g4p_sealed_test.py']==REV_G4P_SHA,
         'Original G4P script SHA mismatch')
    hard(out['03_scripts/29_rev_train.py']==REV_B_SHA,
         'Original REV1-B script SHA mismatch; use the frozen B source')
    out['03_scripts/30_rev_evaluate.py']=rev_sha(ROOT/'03_scripts/30_rev_evaluate.py')
    if include_sealed:
        out.update({'sealed/'+k:v for k,v in rev_hash_sealed().items()})
    return out


def rev_split():
    split=split_ids()  # original 16b function copied unchanged
    hard(len(split['test'])==600,'Simulation test must be 600 sample IDs')
    return split


def rev_v2_path(sid):
    hard(1<=int(sid)<=100000,'Invalid V2 ID')
    return rpath(f'{V2_REL}/sample_{int(sid):06d}.mat')


def rev_sim_path(sid):
    return rpath(f'{SIM_REL}/sample_{int(sid):06d}.mat')


def rev_read_sim(sid, family='V1',gt=True, sigma=False):
    p=rev_sim_path(sid) if family=='V1' else rev_v2_path(sid)
    fields=['U','Uref']+(['gt'] if gt else [])+(['sigma_nodal'] if sigma else [])
    d=loadmat(p,variable_names=tuple(fields))
    hard(set(fields).issubset(d),'SIM fields incomplete: '+str(p))
    U=v2356(d['U'],f'{family} U{sid}')
    ref=v2356(d['Uref'],f'{family} ref{sid}')
    truth=label_image(d['gt'],f'{family} gt{sid}') if gt else None
    cond=None if not sigma else np.asarray(d['sigma_nodal'],dtype=np.float64).reshape(-1)
    return U,ref,truth,cond


def rev_r1(raw,ref,mask,cal):
    return r1_signal(raw,ref,mask,'S-CA',cal)


def rev_network(arm):
    ck=torch.load(rpath(B_RELS[arm]),map_location='cpu',weights_only=False)
    hard(isinstance(ck,dict) and 'model' in ck,'Invalid model checkpoint '+arm)
    hard(int(ck.get('seed',-1))==42,'Seed mismatch '+arm)
    if arm in ('S-CA','S-B'):
        hard(ck.get('arm')==arm,'Frozen S model arm mismatch '+arm)
    else:
        hard(str(ck.get('arm','')).upper().replace('_','-') in
             (arm,arm+'-S42'),f'REV-B arm mismatch: {arm}, actual={ck.get("arm")}')
    net=FCUNet()
    if arm=='LC':
        net.fc=nn.Linear(2356+7,4096)
    try:
        net.load_state_dict(ck['model'],strict=True)
    except RuntimeError as e:
        raise RuntimeError('HARD_STOP: REV-B architecture differs from expected '+arm+
                           '; upload 29_rev_train.py for exact class reconstruction: '+str(e)) from e
    net=net.cuda().eval()
    return net


def rev_lc_level(mask, true_level=None):
    if true_level is not None:
        lev=int(true_level)
    else:
        lev=int(level_for_mask(mask))  # 29_rev_train original, copied verbatim
    hard(1<=lev<=7,'LC level_for_mask outside 1..7')
    return lev


def rev_features(signals,mask,arm,level=None):
    signals=np.asarray(signals,dtype=np.float64)
    hard(signals.ndim==2 and signals.shape[1]==N,'Batch signal shape invalid')
    m=np.asarray(mask,dtype=bool)
    hard(m.shape==(N,),'Batch physical mask shape invalid')
    if arm=='LC':
        lev=rev_lc_level(m,level)
        indicator=np.zeros((len(signals),7),np.float32)
        indicator[:,lev-1]=1.0
        feature=np.concatenate(((signals*m).astype(np.float32),indicator),axis=1)
        hard(feature.shape[1]==2363 and np.all(indicator.sum(1)==1),
             'LC feature construction invalid')
    else:
        feature=np.concatenate(((signals*m).astype(np.float32),
                                np.broadcast_to(m,signals.shape).astype(np.float32)),axis=1)
        hard(feature.shape[1]==4712,'FCUNet feature construction invalid')
    return feature


@torch.inference_mode()
def rev_predict_batch(model,signals,mask,arm,level=None):
    features=rev_features(signals,mask,arm,level)
    with torch.autocast('cuda',dtype=torch.float16):
        logits=model(torch.from_numpy(features).cuda())
    hard(bool(torch.isfinite(logits).all()),'Nonfinite neural logits')
    pred=logits.argmax(1).byte().cpu().numpy()
    hard(pred.shape==(len(signals),*IMAGE_SHAPE),'Neural output shape invalid')
    return pred


def rev_predict_one(model,signal,mask,arm,level=None):
    # Frozen 17/G4P inference duplicates batch 32 to reproduce its CUDA path.
    if arm in ('S-CA','S-B'):
        return infer32(model,signal,mask)
    signals=np.broadcast_to(np.asarray(signal,dtype=float)[None],(BATCH,N))
    out=rev_predict_batch(model,signals,mask,arm,level)
    hard(np.array_equal(out,np.broadcast_to(out[:1],out.shape)),
         'Frozen batch32 consistency failed for '+arm)
    return out[0].copy()


def rev_bootstrap(a,b,seed=42):
    a,b=np.asarray(a,float),np.asarray(b,float)
    hard(a.shape==b.shape and a.ndim==2,'Paired bootstrap shape invalid')
    dif=(a-b).mean(axis=1)
    inds=np.random.default_rng(seed).integers(0,len(dif),size=(REV_BOOT,len(dif)))
    boot=dif[inds].mean(axis=1)
    low,high=np.quantile(boot,[.025,.975])
    return {'delta_ktc':float(dif.mean()),'ci95_low':float(low),
            'ci95_high':float(high),'resamples':REV_BOOT,'resample_unit':'phantom'}


def rev_preflight():
    hard(Path(__file__).resolve()==(ROOT/'03_scripts/30d_rev_d_hf4.py').resolve(),
         'HF4 evaluator must be installed under 03_scripts/30d_rev_d_hf4.py')
    torch.manual_seed(42)
    hashes=rev_input_hashes(include_sealed=True)
    inj,mpat,_=train_inputs()
    levels=fixed_masks(inj,mpat)
    infos=canonical_masks(inj,mpat)
    hard(len(infos)==168 and len(levels)==7,'Mask identity fail')
    _=r1_frozen()
    lock=rev_frozen()
    hard(lock['mask_ids']==[x['mask_id'] for x in infos],
         'G4P canonical mask order mismatch')
    test=rev_split()
    hard(rev_v2_path(1).is_file() and rev_v2_path(20000).is_file(),
         '20,000 V2 raw train MAT files unavailable')
    with torch.no_grad():
        for arm in ('LC','PA','S-CA','S-B'):
            ck=torch.load(rpath(B_RELS[arm]),map_location='cpu',weights_only=False)
            hard(isinstance(ck,dict) and 'model' in ck,'Checkpoint structure invalid: '+arm)
            k=ck['model']
            hard('fc.weight' in k and k['fc.weight'].shape[1]==
                 (2363 if arm=='LC' else 4712), 'Feature dimensions invalid '+arm)
    # Fail early if the exact, extracted B-level mapping is not callable.
    hard(1<=rev_lc_level(infos[1]['mask'])<=7,'REV-B LC mapper invalid')
    vendor=load_vendor();scorer_preflight(vendor[3])
    print('REV_D_PREFLIGHT_PASS masks=168 phantoms=21 sim_test=600 v2_train=20000',flush=True)
    print('REV_D_SOURCE_SHA256='+hashes['03_scripts/30_rev_evaluate.py'],flush=True)
    print('REV_D_PREFLIGHT_NO_WRITES_PASS',flush=True)
    return hashes


def rev_init(resume):
    hard(RUN.parent.is_dir(),'04_runs directory missing')
    if RUN.exists():
        hard(resume,'Run folder exists, use --resume')
        lockfile=RUN/'inputs_lock.json'
        hard(lockfile.is_file(),'Cannot resume: inputs_lock.json missing')
        saved=json.loads(lockfile.read_text('utf8'))
        hard(saved['script_sha256']==rev_sha(ROOT/'03_scripts/30_rev_evaluate.py') and
             saved['input_sha256'].get('03_scripts/30_rev_evaluate.py') == saved['script_sha256'],
             'Original D source differs from the locked first execution')
        for rel,sha in saved['input_sha256'].items():
            if rel.startswith('sealed/') or rel=='03_scripts/30_rev_evaluate.py':continue
            hard(rev_sha(ROOT/rel)==sha, 'Frozen input changed on resume: '+rel)
        return saved
    hard(not resume,'--resume requires existing D run')
    inputs=rev_input_hashes(include_sealed=True)
    RUN.mkdir(exist_ok=False)
    start={'run_name':RUN_NAME,'script_sha256':rev_sha(Path(__file__)),
           'input_sha256':inputs,'start_utc':utc(),'seed':42,
           'analysis_type':'post hoc (REV1), no model selection on sealed data',
           'sealed_readonly':True,'existing_runs_readonly':True}
    rev_json(RUN/'inputs_lock.json',start)
    return start


def rev_part_dir(part):
    target=RUN/part
    if not target.exists():target.mkdir(exist_ok=False)
    return target


def rev_part_complete(folder):
    p=folder/'provenance.json'
    if not p.is_file():return False
    data=json.loads(p.read_text('utf8'))
    hard(data.get('status')=='COMPLETE','Part provenance not COMPLETE')
    for name,sha in data['output_sha256'].items():
        hard(rev_sha(folder/name)==sha,'Part output SHA mismatch: '+str(folder/name))
    return True


def rev_commit_part(part,inputs,report):
    folder=RUN/part
    hard(not (folder/'provenance.json').exists(),'Part already completed')
    files=[p for p in folder.iterdir() if p.is_file() and p.name!='provenance.json']
    hard(files,'No part files available for commit')
    out={p.name:rev_sha(p) for p in files}
    rev_json(folder/'provenance.json',{'run_name':RUN_NAME,'part':part,'status':'COMPLETE',
        'script_sha256':rev_sha(Path(__file__)),
        'original_script_sha256':rev_sha(ROOT/'03_scripts/30_rev_evaluate.py'),
        'hf2_patch_manifest_sha256':rev_sha(RUN/'hf2_patch_manifest.json'),
        'hf3_patch_manifest_sha256':rev_sha(RUN/'hf3_patch_manifest.json'),
        'hf4_patch_manifest_sha256':rev_sha(RUN/'hf4_patch_manifest.json'),
        'output_sha256':out,
        'analysis_type':'post hoc (REV1), no model selection on sealed data',
        'results':report,'end_utc':utc()})
    print('REV_D_PART_'+part.upper()+'_PASS files='+str(len(out)),flush=True)


def rev_registry(scriptsha):
    candidates=[ROOT/'RUN_REGISTRY.md',ROOT/'06_prereg/RUN_REGISTRY.md',ROOT/'records/RUN_REGISTRY.md']
    found=[p for p in candidates if p.is_file()]
    hard(len(found)==1,'Unique RUN_REGISTRY.md not found')
    p=found[0]
    with p.open('r',encoding='utf8') as f:rows=f.read()
    key='| '+RUN_NAME+' |'
    hard(sum(line.startswith(key) for line in rows.splitlines())<=1,
         'Registry duplicate REV-D row')
    if any(line.startswith(key) for line in rows.splitlines()):return str(p.relative_to(ROOT))
    hard('| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |' in rows,
         'Registry header mismatch')
    date=datetime.now(timezone.utc).date().isoformat()
    line=(f'| {RUN_NAME} | REV1-D (E3/E4/E7/E8 HF2) | 03_scripts/30d_rev_d_hf4.py@{scriptsha} | '
          f'SEALED_SHA256_MANIFEST@{digest(rpath(SEALED_MANIFEST_REL))} | 42 | '
          f'04_runs/{RUN_NAME}/ | PASS | {date} |')
    with p.open('a',encoding='utf8',newline='\n') as f:
        if not rows.endswith('\n'):f.write('\n')
        f.write(line+'\n')
    return str(p.relative_to(ROOT))


def rev_console_summary(payload):
    if 'e3' in payload:
        f=RUN/'e3'
        for kind in ('sim','levels','masks'):
            frame=pd.read_csv(f/f'summary_{kind}.csv')
            for r in frame.itertuples(index=False):
                k='' if str(r.k)=='all' else ('_K'+str(r.k))
                print(f'E3_{kind.upper()}_{r.model}_{r.slice}{k}='
                      f'{r.mean_ktc:.4f} N={r.n}' +
                      (f' SUM={r.sum_ktc:.4f}' if hasattr(r,'sum_ktc') and
                       pd.notna(r.sum_ktc) else ''),flush=True)
        paired=pd.read_csv(f/'paired_bootstrap.csv')
        for r in paired.itertuples(index=False):
            print(f'E3_BOOT_{r.dataset}_{r.contrast.replace(" ","_")}='
                  f'{r.delta_ktc:.4f} CI95=[{r.ci95_low:.4f},{r.ci95_high:.4f}]',flush=True)
    if 'e4' in payload:
        for r in payload['e4']['mean_ktc']:
            print(f'E4_{r["model"]}_Z{r["severity"]}_CONDITION_{r["condition"]}='
                  f'{r["score_ktc"]:.4f}',flush=True)
        for r in payload['e4']['paired_differences']:
            print(f'E4_DELTA_{r["model"]}_Z{r["severity"]}_{r["contrast"]}='
                  f'{r["delta_ktc"]:.4f} CI95=[{r["ci95_low"]:.4f},{r["ci95_high"]:.4f}]',flush=True)
        for r in payload['e4']['detection']:
            print(f'E4_DETECT_Z{r["severity"]}='
                  f'{r["detection_rate"]:.4f} CORRECT={r["correct_detection_rate"]:.4f} '
                  f'FALSE_ALARM={r["clean_false_alarm_rate"]:.4f}',flush=True)
    if 'e7' in payload:
        c=payload['e7']['compute']
        print(f'E7_PARAMETERS={c["parameters"]} MACS={c["MACs"]}',flush=True)
        for label in ('CPU_1thread','CPU_default','GPU'):
            if 'median_ms' in c[label]:
                print(f'E7_LATENCY_{label}={c[label]["median_ms"]:.4f}ms',flush=True)
            else:print(f'E7_LATENCY_{label}=NOT_AVAILABLE',flush=True)
        print(f'E7_CLASSICAL_CACHED={c["classical"]["cached_weights_predict_many_median_ms"]:.4f}ms '
              f'WEIGHTS={c["classical"]["weights_per_reference_median_ms"]:.4f}ms',flush=True)
        for r in payload['e7']['snr']:
            print(f'E7_SNR_{r["model"]}_{r["snr_db"]}={r["mean_ktc"]:.4f} '
                  f'CI95=[{r["ci95_low"]:.4f},{r["ci95_high"]:.4f}]',flush=True)
    if 'e8' in payload:
        r=payload['e8']
        print(f'E8_GALLERY_ROWS={r["gallery_rows"]} LOWEST_CLASSICAL={r["worst_classical_level5to7"]} '
              f'D_K6={r["D_k6_mask"]} P_K6={r["P_k6_mask"]}',flush=True)


def rev_finish(inputs):
    if not all(rev_part_complete(RUN/p) for p in PARTS if (RUN/p).exists()):
        return
    if not all((RUN/p/'provenance.json').is_file() for p in PARTS):
        return
    if (RUN/'provenance.json').exists():
        hard(json.loads((RUN/'provenance.json').read_text('utf8')).get('status')=='COMPLETE',
             'Final provenance inconsistent')
        return
    payload={p:json.loads((RUN/p/'provenance.json').read_text('utf8'))['results'] for p in PARTS}
    rev_json(RUN/'summary.json',payload)
    registry=rev_registry(rev_sha(Path(__file__)))
    prov=dict(inputs)
    prov.update(status='COMPLETE',end_utc=utc(),registry_path=registry,
                completion_script_sha256=rev_sha(Path(__file__)),
                hf2_patch_manifest_sha256=rev_sha(RUN/'hf2_patch_manifest.json'),
                hf3_patch_manifest_sha256=rev_sha(RUN/'hf3_patch_manifest.json'),
                hf4_patch_manifest_sha256=rev_sha(RUN/'hf4_patch_manifest.json'),
                output_sha256={'summary.json':rev_sha(RUN/'summary.json'),
                    'hf2_patch_manifest.json':rev_sha(RUN/'hf2_patch_manifest.json'),
                    'hf3_patch_manifest.json':rev_sha(RUN/'hf3_patch_manifest.json'),
                    'hf4_patch_manifest.json':rev_sha(RUN/'hf4_patch_manifest.json'),
                    **{p+'/provenance.json':rev_sha(RUN/p/'provenance.json') for p in PARTS}})
    rev_json(RUN/'provenance.json',prov)
    print('=== REV1 SUMMARY '+RUN_NAME+' ===',flush=True)
    rev_console_summary(payload)
    print('REV_D_RUN_PASS provenance=COMPLETE existing_runs=READ_ONLY',flush=True)


def rev_selftest():
    rng=np.random.default_rng(42)
    a=rng.random((21,5))
    d=rev_bootstrap(a+.1,a)
    hard(abs(d['delta_ktc']-.1)<1e-12 and abs(d['ci95_low']-.1)<1e-12,
         'Bootstrap identity failed')
    m=np.arange(N)<1200
    s=np.arange(N,dtype=float)[None]/N
    f=rev_features(s,m,'LC',level=3)
    hard(f.shape==(1,2363) and f[0,-5]==1,'LC one-hot self-test failed')
    p=rev_features(s,m,'S-CA')
    hard(p.shape==(1,4712) and np.all(p[0,1200:2356]==0),
         'S-CA physical mask self-test failed')
    print('REV_D_SELF_TEST_PASS bootstrap=10000 lc_onehot=7 original_functions_verbatim=YES',flush=True)

# E3: new LC/PA/IMP baselines with exact frozen reference replay.
def rev_hf3_phase_s_test_ids():
    """Replicate Phase S s_test_ids: frozen split.csv FILE order, not sorted IDs."""
    with rpath(f'{SIM_REL}/split.csv').open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    hard(len(rows)==6000,'HF3 V1 split count != 6000')
    ids=[int(r['id']) for r in rows if r['split']=='test']
    hard(len(ids)==600 and len(set(ids))==600 and
         set(ids)==set(rev_split()['test']),
         'HF3 Phase S ordered test population differs from frozen split')
    return ids


def rev_e3_sim_data():
    ids=rev_hf3_phase_s_test_ids()
    xs=np.empty((len(ids),N),np.float64)
    truths=np.empty((len(ids),*IMAGE_SHAPE),np.uint8)
    records=[]
    for i,sid in enumerate(ids):
        U,ref,gt,_=rev_read_sim(sid)
        xs[i]=norm_p1(U,ref)
        truths[i]=gt
        records.append({'sample_id':sid,'sha256':rev_sha(rev_sim_path(sid))})
    hard(xs.shape==(600,N) and truths.shape==(600,*IMAGE_SHAPE) and
         np.isfinite(xs).all(),'600 sim samples invalid')
    return ids,xs,truths,pd.DataFrame(records)


def rev_e3_real_data():
    inj,mpat,_=train_inputs()
    levels=fixed_masks(inj,mpat)
    released,refs=released_data(inj,mpat,levels)
    good,full,full_refs=full_data_check(inj,mpat,levels,released,refs,True)
    hard(good and len(full)==21,'E3 full sealed data unavailable')
    truths={}
    for L in range(1,8):
        for P in range(1,4):
            d=sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat',('truth',))
            truths[(L,P)]=label_image(d['truth'],f'L{L}_P{P}')
    return inj,mpat,levels,released,refs,full,truths


def rev_e3_covariance(folder):
    path=folder/'imputation_moments.npz'
    hashes=folder/'imputation_train_sha256.csv'
    if path.is_file():
        hard(hashes.is_file() and len(pd.read_csv(hashes))==20000,
             'Imputation training SHA manifest absent/incomplete')
        with np.load(path,allow_pickle=False) as z:
            mu=z['mu']; cov=z['cov'];ridge=float(z['ridge'])
        hard(mu.shape==(N,) and cov.shape==(N,N) and np.isfinite(cov).all() and
             ridge>0,'Imputation cached moments invalid')
        return mu,cov,ridge
    hard(not hashes.exists(),'Orphan imputation input manifest')
    X=np.empty((20000,N),np.float64)
    manifest=[]
    for i in range(20000):
        sid=i+1
        U,ref,_,_=rev_read_sim(sid,'V2',gt=False)
        X[i]=norm_p1(U,ref)
        manifest.append({'sample_id':sid,'sha256':rev_sha(rev_v2_path(sid))})
        if sid%2000==0:print('REV_D_E3_V2_COV_SAMPLES='+str(sid)+'/20000',flush=True)
    mu=X.mean(0)
    X-=mu
    cov=(X.T @ X)/len(X)
    del X;gc.collect()
    ridge=1e-6*float(np.trace(cov))/N
    hard(ridge>0 and np.isfinite(cov).all(), 'Imputation covariance invalid')
    cov.flat[::N+1]+=ridge
    hard(np.allclose(cov,cov.T,rtol=1e-10,atol=1e-12),'Covariance not symmetric')
    rev_npz(path,mu=mu,cov=cov,ridge=np.array(ridge),n_train=np.array(20000))
    rev_csv(hashes,manifest)
    print(f'REV_D_E3_IMPUTATION_COV_PASS samples=20000 ridge={ridge:.12g}',flush=True)
    return mu,cov,ridge


class RevImputer:
    def __init__(self,mu,cov):
        self.mu,self.cov=mu,cov
        self.mask_key=None
        self.observed=None
        self.missing=None
        self.factor=None
        self.cross=None

    def fit_mask(self,mask):
        mask=np.asarray(mask,bool)
        key=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
        if self.mask_key==key:return
        self.mask_key=key
        self.observed=np.flatnonzero(mask)
        self.missing=np.flatnonzero(~mask)
        if len(self.observed) and len(self.missing):
            oo=self.cov[np.ix_(self.observed,self.observed)].copy()
            self.factor=cho_factor(oo,lower=True,overwrite_a=True,check_finite=False)
            self.cross=self.cov[np.ix_(self.missing,self.observed)].copy()
        else:
            self.factor=self.cross=None

    def fill(self,signals):
        src=np.asarray(signals,dtype=np.float64)
        hard(src.ndim==2 and src.shape[1]==N,'Imputer signal dimensions invalid')
        result=src.copy()
        m,o=self.missing,self.observed
        if len(m)==0:return result
        if len(o)==0:
            result[:,m]=self.mu[m]
            return result
        delta=(src[:,o]-self.mu[o]).T
        solved=cho_solve(self.factor,delta,check_finite=False)
        result[:,m]=self.mu[m][None,:]+(self.cross @ solved).T
        hard(np.allclose(result[:,o],src[:,o],rtol=0,atol=0) and
             np.isfinite(result).all(),'Conditional mean failed to preserve observations')
        return result


def rev_e3_compare_reference(df,arm,kind):
    """HARD STOP when the same frozen baseline was re-evaluated inconsistently."""
    if kind=='sim':
        frozen=pd.read_parquet(ROOT/f'04_runs/EAG_S_eval/sim_scores_{arm}_s42.parquet')
        names=['sample_id','canonical_mask_id']
        hard({'sample_id','score_ktc'}.issubset(frozen.columns),'S_eval schema invalid')
        if 'canonical_mask_id' not in frozen.columns:
            mp=pd.read_csv(rpath(MAP_REL),dtype=str)[['mask_id','canonical_mask_id']]
            frozen=frozen.merge(mp,on='mask_id',how='left',validate='many_to_one')
        if 'seed' in frozen.columns:frozen=frozen[frozen.seed.astype(int)==42]
        if 'arm' in frozen.columns:frozen=frozen[frozen.arm.eq(arm)]
        frame=df.rename(columns={'mask_id':'canonical_mask_id'})
        combined=frame.merge(frozen[names+['score_ktc']],on=names,
                              suffixes=('_new','_old'),validate='one_to_one')
        hard(len(combined)>=200*168,'Missing frozen S_eval overlap for '+arm)
    elif kind=='levels':
        frozen=pd.read_csv(REV_G4P/'levels_per_seed_scores.csv')
        frozen=frozen[frozen.model.eq(arm+'_s42')]
        combined=df.merge(frozen[['level','phantom','official_ktc_score']],
                          on=['level','phantom'],suffixes=('_new','_old'),
                          validate='one_to_one')
        hard(len(combined)==21,'G4P level baseline join incorrect')
    else:
        frozen=pd.read_csv(REV_G4P/'masks_per_seed_scores.csv')
        frozen=frozen[frozen.model.eq(arm+'_s42')]
        combined=df.merge(frozen[['level','phantom','mask_id','official_ktc_score']],
                          on=['level','phantom','mask_id'],suffixes=('_new','_old'),
                          validate='one_to_one')
        hard(len(combined)==21*168,'G4P mask baseline join incorrect')
    score='score_ktc' if kind=='sim' else 'official_ktc_score'
    diff=float((combined[score+'_new']-combined[score+'_old']).abs().max())
    hard(diff<=1e-6,f'Frozen {arm} {kind} replay mismatch {diff:.12g} > 1e-6')
    print(f'REV_D_E3_FROZEN_REPLAY_PASS {arm}/{kind} max_abs_diff={diff:.12g}',flush=True)
    return diff


def rev_e3_scores_sim(model,arm,ids,x,truths,infos,imputer=None):
    engine=FastKTC()
    rows=[]
    fullmask=np.ones(N,bool)
    for j,item in enumerate(infos):
        mask=item['mask']
        if imputer is not None:imputer.fit_mask(mask)
        for start in range(0,600,BATCH):
            end=min(600,start+BATCH)
            cache=[engine.truth_cache(truths[i]) for i in range(start,end)]
            # Frozen Phase S returns background for an all-zero physical mask.
            # Do not infer a zero-observation mask (M121).
            data=x[start:end]
            if imputer is not None:data=imputer.fill(data)
            actual=fullmask if arm=='IMP' else mask
            if not mask.any() and arm!='IMP':
                pred=np.zeros((end-start,*IMAGE_SHAPE),dtype=np.uint8)
            else:
                pred=rev_predict_batch(model,data,actual,'S-CA' if arm=='IMP' else arm)
            for i in range(start,end):
                rows.append({'model':arm,'sample_id':int(ids[i]),
                             'mask_id':item['mask_id'],'family':item['family'],
                             'k':item['k'],'N_valid':item['N_valid'],
                             'score_ktc':engine.score(pred[i-start],cache[i-start])})
        if (j+1)%24==0 or j+1==168:
            print(f'REV_D_E3_SIM_{arm}={j+1}/168',flush=True)
    frame=pd.DataFrame(rows)
    hard(len(frame)==600*168 and not frame.duplicated(['sample_id','mask_id']).any(),
         'E3 sim score battery coverage invalid')
    return frame


def rev_e3_scores_real(model,arm,infos,real,imputer=None,level_mode=False):
    inj,mpat,levels,released,refs,full,truths=real
    cal=r1_frozen()[0]
    engine=FastKTC()
    cache={(L,P):engine.truth_cache(truths[(L,P)])
           for L in range(1,8) for P in range(1,4)}
    keys=[(L,P) for L in range(1,8) for P in range(1,4)]
    fullmask=np.ones(N,bool)
    results=[]
    selected=[{'mask_id':f'LEVEL{L}','mask':levels[L],
               'family':'physical','k':2*(L-1),'N_valid':int(levels[L].sum()),
               'level':L} for L in range(1,8)] if level_mode else infos
    for j,item in enumerate(selected):
        mask=item['mask']
        if imputer is not None:imputer.fit_mask(mask)
        for L,P in keys:
            if level_mode and L!=item['level']:continue
            raw=released[(L,P)] if level_mode else full[(L,P)]
            if not mask.any() and arm!='IMP':
                pred=np.zeros(IMAGE_SHAPE,np.uint8)
            else:
                signal=rev_r1(raw,refs[L],mask,cal)
                if arm=='S-B':
                    # S-B frozen replay requires its own frozen R1, unlike new E3 arms.
                    signal=r1_signal(raw,refs[L],mask,'S-B',cal)
                if imputer is not None:signal=imputer.fill(signal[None])[0]
                pred=rev_predict_one(model,signal,fullmask if arm=='IMP' else mask,
                                     'S-CA' if arm=='IMP' else arm,
                                     level=L if (arm=='LC' and level_mode) else None)
            score=engine.score(pred,cache[(L,P)])
            results.append({'model':arm,'level':L,'phantom':P,
                            'mask_id':item['mask_id'],'family':item['family'],
                            'k':item['k'],'N_valid':item['N_valid'],
                            'official_ktc_score':score})
        if (j+1)%24==0 or j+1==len(selected):
            print(f'REV_D_E3_{"LEVEL" if level_mode else "MASK"}_{arm}={j+1}/{len(selected)}',
                  flush=True)
    frame=pd.DataFrame(results)
    hard(len(frame)==(21 if level_mode else 21*168),'E3 real score coverage invalid')
    return frame


def rev_e3_summaries(frames,kind):
    rows=[]
    col='score_ktc' if kind=='sim' else 'official_ktc_score'
    for arm,frame in frames.items():
        for typ,subset in [('all',frame),('seen_C_R',frame[frame.family.isin(('C','R'))]),
                           ('unseen_D_P',frame[frame.family.isin(('D','P'))])]:
            if len(subset):rows.append({'model':arm,'slice':typ,'k':'all',
                        'n':len(subset),'mean_ktc':float(subset[col].mean())})
        for k,g in frame.groupby('k'):
            rows.append({'model':arm,'slice':'by_k','k':int(k),
                         'n':len(g),'mean_ktc':float(g[col].mean())})
        if kind=='levels':
            for L,g in frame.groupby('level'):
                rows.append({'model':arm,'slice':'by_level','k':int(L),'n':len(g),
                             'mean_ktc':float(g[col].mean()),
                             'sum_ktc':float(g[col].sum())})
    return pd.DataFrame(rows)


def rev_e3_paired(frames,kind):
    key=['level','phantom'] if kind=='levels' else ['level','phantom','mask_id']
    nw=frames['S-CA']
    expected=21 if kind=='levels' else 21*168
    nmask=1 if kind=='levels' else 168
    rows=[]
    for model in ('LC','PA','IMP'):
        both=nw.merge(frames[model],on=key,suffixes=('_sca','_com'),
                      validate='one_to_one')
        hard(len(both)==expected,'E3 paired sealed coverage invalid')
        score='official_ktc_score'
        paired=both.groupby(['level','phantom'])[[score+'_sca',score+'_com']].mean()
        hard(len(paired)==21,'E3 paired phantom aggregation invalid')
        a=paired[score+'_sca'].to_numpy()[:,None]
        b=paired[score+'_com'].to_numpy()[:,None]
        res=rev_bootstrap(a,b)
        rows.append({'dataset':kind,'contrast':'S-CA minus '+model,
                     'n_phantoms':21,'n_masks':nmask,**res})
    return pd.DataFrame(rows)


def rev_e3(folder):
    infos=canonical_masks(*train_inputs()[:2])
    ids,simx,simtruth,simmanifest=rev_e3_sim_data()
    real=rev_e3_real_data()
    legacy=folder/'sim_test_manifest.csv'
    ordered=folder/'sim_test_manifest_phase_s_order.csv'
    if legacy.is_file():
        old=pd.read_csv(legacy,dtype={'sample_id':int,'sha256':str})
        hard(len(old)==600 and old.sample_id.is_unique and
             old.set_index('sample_id').sha256.to_dict() ==
             simmanifest.set_index('sample_id').sha256.to_dict(),
             'HF3 existing legacy manifest differs by sample ID or SHA')
        if not old.sample_id.astype(int).tolist()==ids:
            hard(old.sample_id.astype(int).tolist()==sorted(ids),
                 'HF3 unexpected legacy manifest order')
            print('REV_D_HF3_LEGACY_SORTED_MANIFEST_PRESERVED',flush=True)
    else:
        rev_csv(legacy,simmanifest)
    if ordered.is_file():
        old=pd.read_csv(ordered,dtype={'sample_id':int,'sha256':str})
        hard(old.to_dict('records')==simmanifest.to_dict('records'),
             'HF3 existing Phase-S-order manifest differs')
    else:
        rev_csv(ordered,simmanifest)
    print('REV_D_HF3_PHASE_S_TEST_ORDER_PASS n=600',flush=True)
    mu,cov,ridge=rev_e3_covariance(folder)
    frames={kind:{} for kind in ('sim','levels','masks')}
    replay=[]
    for arm in MODELS:
        names={'sim':folder/f'{arm}_sim_scores.parquet',
               'levels':folder/f'{arm}_sealed_levels.csv',
               'masks':folder/f'{arm}_sealed_masks.parquet'}
        if all(p.is_file() for p in names.values()):
            frames['sim'][arm]=pd.read_parquet(names['sim'])
            frames['levels'][arm]=pd.read_csv(names['levels'])
            frames['masks'][arm]=pd.read_parquet(names['masks'])
        else:
            net=rev_network('S-CA' if arm=='IMP' else arm)
            imp=RevImputer(mu,cov) if arm=='IMP' else None
            for kind in ('sim','levels','masks'):
                file=names[kind]
                if file.is_file():
                    frame=(pd.read_csv(file) if kind=='levels' else pd.read_parquet(file))
                else:
                    if kind=='sim':
                        frame=rev_e3_scores_sim(net,arm,ids,simx,simtruth,infos,imp)
                    else:
                        frame=rev_e3_scores_real(net,arm,infos,real,imp,kind=='levels')
                    if arm in ('S-CA','S-B'):
                        rev_e3_compare_reference(frame,arm,kind)  # HARD STOP before commit
                    if kind=='levels':rev_csv(file,frame)
                    else:rev_parquet(file,frame)
                frames[kind][arm]=frame
            del net,imp;gc.collect();torch.cuda.empty_cache()
    # Replay again for resume, no trusted aggregate from a partial model.
    for arm in ('S-CA','S-B'):
        for kind in ('sim','levels','masks'):
            diff=rev_e3_compare_reference(frames[kind][arm],arm,kind)
            replay.append({'arm':arm,'dataset':kind,'max_abs_diff':diff})
    for kind in frames:
        table=rev_e3_summaries(frames[kind],kind)
        rev_csv(folder/f'summary_{kind}.csv',table)
    paired=pd.concat([rev_e3_paired(frames,'levels') for frames in [frames['levels']]]+
                     [rev_e3_paired(frames['masks'],'masks')],ignore_index=True)
    rev_csv(folder/'paired_bootstrap.csv',paired)
    rev_csv(folder/'frozen_replay_checks.csv',replay)
    result={'models':list(MODELS),'sim_test_samples':600,'sealed_phantoms':21,
            'canonical_masks':168,'imputation_train_samples':20000,
            'imputation_ridge':ridge,'replay_max_diff':max(x['max_abs_diff'] for x in replay),
            'summary':{kind:{arm:float(frames[kind][arm]['score_ktc' if kind=='sim' else 'official_ktc_score'].mean())
                      for arm in MODELS} for kind in ('sim','levels','masks')},
            'paired_bootstrap':paired.to_dict('records'),
            'note':'S-B frozen replay uses original S-B R1; new E3 arms use S-CA R1'}
    rev_commit_part('e3',None,result)
    return result

# E4: actual EITFEM contact-fault simulation and detection, simulation only.
def rev_e4_dense_forward(inj,mpat):
    vendor=load_vendor()
    dense=loadmat(rpath('03_scripts/ktc_vendor/Mesh_dense.mat'))
    mesh=mesh_from_mat(dense,'2',vendor[1])
    hard(len(mesh.g)==14868,'E4 dense quadratic mesh expected 14868 conductivity nodes')
    hard(len(mesh.elfaces)==32,'Dense mesh must have 32 electrodes')
    # Exact S03a formal revalidation convention, 03e_parity_gt_final.py:
    # MATLAB uses Node.Coordinate in electrode geometry; Python uses mesh.g.
    # Align SOLVER mesh only; sigma_nodal remains indexed by the original g2.
    import copy as _copy
    physical=np.asarray(mesh.g,dtype=np.float64)
    node_coords=np.vstack([np.asarray(n.Coordinate,dtype=np.float64).reshape(2)
                           for n in mesh.Node])
    hard(node_coords.shape==physical.shape and np.isfinite(node_coords).all(),
         'HF4 Node.Coordinate shape/nonfinite')
    scale=float(np.sum(physical*node_coords)/np.sum(physical*physical))
    fit=float(np.linalg.norm(node_coords-scale*physical)/np.linalg.norm(node_coords))
    hard(np.isfinite(scale) and scale>0 and abs(scale-1)>1e-6 and fit<1e-10,
         f'HF4 S03a coordinate-convention fit invalid scale={scale} fit={fit}')
    aligned=_copy.copy(mesh)
    aligned.g=node_coords.copy()
    hard(np.array_equal(mesh.g,physical),'HF4 physical mesh mutated')
    solver=vendor[0].EITFEM(aligned,inj,mpat,np.ones((31,76),dtype=bool))
    print(f'REV_D_HF4_COORDINATES_S03A_PASS scale={scale:.12g} fit={fit:.12g} nodes={len(physical)}',flush=True)
    return solver,mesh


def rev_e4_sample(sid):
    p=rev_sim_path(sid)
    fields=('U','Uref','gt','params','seed','sigma_nodal')
    d=loadmat(p,variable_names=fields)
    hard(set(fields).issubset(d),'E4 sample fields missing '+str(sid))
    U=v2356(d['U'],f'E4 U{sid}')
    ref=v2356(d['Uref'],f'E4 ref{sid}')
    gt=label_image(d['gt'],f'E4 GT{sid}')
    sig=np.asarray(d['sigma_nodal'],dtype=np.float64).reshape(-1)
    hard(np.isfinite(sig).all() and np.all(sig>0),'Nonpositive FEM sigma')
    return U,ref,gt,sig


def rev_e4_ids():
    p=rpath('04_runs/EAG_S08_classical/test_ids_200.txt')
    raw=p.read_text('utf-8-sig')
    ids=[int(x) for x in re.findall(r'(?<!\d)\d{1,6}(?!\d)',raw)]
    hard(len(ids)==200 and len(set(ids))==200,'S08 200 test IDs malformed')
    hard(set(ids).issubset(set(rev_split()['test'])),'E4 non-test sample ID')
    return ids


def rev_e4_train_detector(inj,mpat,folder):
    path=folder/'detector_frozen.json'
    if path.is_file():
        record=json.loads(path.read_text('utf8'))
        hard(len(record['median_baselines'])==32 and record['n_train']==500,
             'E4 detector baseline malformed')
        return record
    masks=np.stack([~physical_mask(inj,mpat,[e]) for e in range(1,33)])
    hard(masks.shape==(32,N) and np.all(masks.sum(axis=1)>0),
         'E4 touched-channel matrix invalid')
    scores=np.empty((500,32),dtype=float)
    train=np.empty((500,N),dtype=np.float64)
    manifest=[]
    for i in range(500):
        sid=i+1
        U,ref,_,_=rev_read_sim(sid,'V2',gt=False)
        train[i]=norm_p1(U,ref)
        manifest.append({'sample_id':sid,'sha256':rev_sha(rev_v2_path(sid))})
    med=np.array([np.median(np.abs(train[:,mask])) for mask in masks],float)
    hard(np.isfinite(med).all() and (med>0).all(),'E4 detector denominators zero/nonfinite')
    for i in range(500):
        scores[i]=[np.median(np.abs(train[i,mask]))/med[e]
                   for e,mask in enumerate(masks)]
    maxima=scores.max(axis=1)
    threshold=float(np.quantile(maxima,.99))
    hard(threshold>0 and np.isfinite(threshold),'E4 detector threshold invalid')
    record={'n_train':500,'sample_ids':'V2:1..500','median_baselines':med.tolist(),
            'threshold_p99_max_clean':threshold,'reference_distribution':'clean V2 full data',
            'feature_definition':'per-electrode median abs(normalized signal) on touched channels / train median',
            'selection':'argmax if max > frozen 99th percentile',
            'noise_protocol':'16b simulation_battery evaluates stored noiseless U without injection'}
    rev_csv(folder/'detector_train_sha256.csv',manifest)
    rev_json(path,record)
    return record


def rev_e4_detect(x,affected,baselines,threshold):
    median=np.array([np.median(np.abs(x[m])) for m in affected])
    score=median/np.asarray(baselines)
    hard(np.isfinite(score).all(),'E4 nonfinite detection scores')
    best=int(np.argmax(score))+1
    hit=bool(np.max(score)>threshold)
    return {'flag':hit,'electrode':best if hit else 0,'maximum':float(score.max())}


def rev_e4_bootstrap(rows):
    frame=pd.DataFrame(rows)
    reports=[]
    for (arm,sev),grp in frame.groupby(['model','severity']):
        wide=grp.pivot(index='sample_id',columns='condition',values='score_ktc')
        hard(wide.shape==(200,5) and all(k in wide for k in ('A','B','C','D','F')),
             'E4 score conditions missing')
        for comp,left,right in [('C-D','C','D'),('B-C','B','C')]:
            stats=rev_bootstrap(wide[left].to_numpy()[:,None],wide[right].to_numpy()[:,None])
            reports.append({'model':arm,'severity':sev,'contrast':comp,**stats})
    return pd.DataFrame(reports)


def rev_e4(folder):
    inj,mpat,_=train_inputs()
    ids=rev_e4_ids()
    solver,mesh=rev_e4_dense_forward(inj,mpat)
    clean_check=[]
    for sid in ids[:5]:
        U,ref,truth,sigma=rev_e4_sample(sid)
        hard(len(sigma)==len(mesh.g),f'E4 sigma mesh dimensions mismatch sid={sid}')
        predicted=forward(solver,sigma,np.full((32,1),1e-6))
        rel=float(np.max(np.abs(predicted-U))/max(np.max(np.abs(U)),1e-30))
        clean_check.append({'sample_id':sid,'relative_max_error':rel})
        hard(rel<1e-6,f'E4 clean FEM forward does not reproduce stored U: {sid}, {rel:.12g}')
    if not (folder/'clean_forward_5.csv').is_file():
        rev_csv(folder/'clean_forward_5.csv',clean_check)
    print('REV_D_E4_CLEAN_FORWARD_5_PASS max_relative_error='+
          f'{max(x["relative_max_error"] for x in clean_check):.12g}',flush=True)
    det=rev_e4_train_detector(inj,mpat,folder)
    touched=np.stack([~physical_mask(inj,mpat,[e]) for e in range(1,33)])
    threshold=det['threshold_p99_max_clean']
    baselines=det['median_baselines']
    vendor=load_vendor()
    cl=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    net=rev_network('S-CA')
    engine=FastKTC()
    rng=np.random.default_rng(42)
    fullmask=np.ones(N,bool)
    rows=[];detrows=[]
    # Ten-sample immutable checkpoints support resume without repeating finished samples.
    for block in range(0,200,10):
        sp=folder/f'scores_{block//10:02d}.csv'
        dp=folder/f'detector_{block//10:02d}.csv'
        if sp.is_file() and dp.is_file():
            rows.extend(pd.read_csv(sp).to_dict('records'))
            detrows.extend(pd.read_csv(dp).to_dict('records'))
            # Advance RNG exactly as in a fresh run.
            for _ in range(10):
                e=int(rng.integers(1,33));_e2=int(rng.choice([k for k in range(1,33) if k!=e]))
            continue
        hard(not sp.exists() and not dp.exists(),'Incomplete E4 block pair needs audit')
        local=[];dlocal=[]
        for idx in range(block,min(block+10,200)):
            sid=ids[idx]
            U,ref,gt,sigma=rev_e4_sample(sid)
            hard(len(sigma)==len(mesh.g),'Dense mesh sigma dimension mismatch')
            e=int(rng.integers(1,33))
            e2=int(rng.choice([k for k in range(1,33) if k!=e]))
            mask_e=physical_mask(inj,mpat,[e])
            mask_e2=physical_mask(inj,mpat,[e2])
            w=cl.weights(ref)
            cache=engine.truth_cache(gt)
            # 16b sim evaluator uses the raw stored U, without artificial noise.
            clean_det=rev_e4_detect(norm_p1(U,ref),touched,baselines,threshold)
            for sev,z_fault in [('1e-2',1e-2),('1',1.0)]:
                z=np.full(32,1e-6)
                z[e-1]=z_fault
                faulty=forward(solver,sigma,z)
                bad_det=rev_e4_detect(norm_p1(faulty,ref),touched,baselines,threshold)
                dlocal.append({'sample_id':sid,'severity':sev,'fault_e':e,
                    'healthy_e2':e2,'fault_flag':int(bad_det['flag']),
                    'correctly_localized':int(bad_det['flag'] and bad_det['electrode']==e),
                    'predicted_e':bad_det['electrode'],'max_stat_faulty':bad_det['maximum'],
                    'clean_false_alarm':int(clean_det['flag']),
                    'max_stat_clean':clean_det['maximum']})
                conditions={'A':(U,fullmask),'B':(faulty,fullmask),
                            'C':(faulty,mask_e),'D':(U,mask_e),'F':(U,mask_e2)}
                for cond,(meas,mask) in conditions.items():
                    normal=norm_p1(meas,ref,mask)
                    pred=rev_predict_one(net,normal,mask,'S-CA')
                    local.append({'sample_id':sid,'model':'S-CA','severity':sev,
                                  'condition':cond,'fault_e':e,'healthy_e2':e2,
                                  'score_ktc':engine.score(pred,cache)})
                    cimg=cl.predict_many(ref,[meas],mask,weights=w)[0]
                    local.append({'sample_id':sid,'model':'classical','severity':sev,
                                  'condition':cond,'fault_e':e,'healthy_e2':e2,
                                  'score_ktc':engine.score(cimg,cache)})
        rev_csv(sp,local);rev_csv(dp,dlocal)
        rows.extend(local);detrows.extend(dlocal)
        print('REV_D_E4_SIM_SAMPLES='+str(min(block+10,200))+'/200',flush=True)
    data=pd.DataFrame(rows);detframe=pd.DataFrame(detrows)
    hard(len(data)==200*2*5*2 and len(detframe)==200*2,
         'E4 sample severity/condition coverage invalid')
    hard(not data.duplicated(['sample_id','model','severity','condition']).any(),
         'E4 duplicate score rows')
    summary=data.groupby(['model','severity','condition'],as_index=False).score_ktc.mean()
    ci=rev_e4_bootstrap(rows)
    detection=detframe.groupby('severity').agg(
        n_samples=('sample_id','size'),detection_rate=('fault_flag','mean'),
        correct_detection_rate=('correctly_localized','mean'),
        clean_false_alarm_rate=('clean_false_alarm','mean')).reset_index()
    rev_csv(folder/'scores_all.csv',data)
    rev_csv(folder/'mean_ktc_by_condition.csv',summary)
    rev_csv(folder/'paired_bootstrap.csv',ci)
    rev_csv(folder/'detection_metrics.csv',detection)
    result={'sim_samples':200,'fem_clean_max_rel_error':max(x['relative_max_error'] for x in clean_check),
            'severities_ohm_m2':[.01,1.0],'noise_protocol':'as 16b: no additive noise',
            'mean_ktc':summary.to_dict('records'),
            'paired_differences':ci.to_dict('records'),
            'detection':detection.to_dict('records')}
    rev_commit_part('e4',None,result)
    return result

# E7: architecture cost, inference latency, and sealed-data SNR sensitivity.
def rev_e7_macs(model,features,device):
    counts=[]
    def hook(module, inp, output):
        if isinstance(module,nn.Linear):
            mac=int(np.prod(output.shape))*module.in_features
        elif isinstance(module,nn.Conv2d):
            mac=int(np.prod(output.shape))*int(module.weight.shape[1])*\
                int(module.kernel_size[0])*int(module.kernel_size[1])
        else:return
        counts.append((type(module).__name__,int(mac)))
    handlers=[m.register_forward_hook(hook) for m in model.modules()
              if isinstance(m,(nn.Conv2d,nn.Linear))]
    try:
        with torch.inference_mode():
            _=model(features.to(device))
    finally:
        for h in handlers:h.remove()
    result=sum(v for _,v in counts)
    hard(result>0 and any(n=='Linear' for n,_ in counts) and
         any(n=='Conv2d' for n,_ in counts),'MAC hook instrumentation failed')
    return int(result),counts


def rev_e7_time(model,features,device,nwarm=10,ntime=100):
    model.eval().to(device)
    features=features.to(device)
    timings=[]
    with torch.inference_mode():
        for _ in range(nwarm):
            with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
                _=model(features)
            if device=='cuda':torch.cuda.synchronize()
        for _ in range(ntime):
            if device=='cuda':torch.cuda.synchronize()
            start=time.perf_counter_ns()
            with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
                _=model(features)
            if device=='cuda':torch.cuda.synchronize()
            timings.append((time.perf_counter_ns()-start)*1e-6)
    hard(len(timings)==ntime and np.isfinite(timings).all(),'Timing nonfinite')
    return {'median_ms':float(np.median(timings)),
            'mean_ms':float(np.mean(timings)),
            'p95_ms':float(np.quantile(timings,.95)),
            'warmup':nwarm,'timed_runs':ntime,'batch_size':1}


def rev_e7_system(folder):
    inj,mpat,_=train_inputs()
    U,ref,gt,_=rev_read_sim(rev_split()['test'][0])
    signal=norm_p1(U,ref)
    mask=np.ones(N,bool)
    features=torch.from_numpy(rev_features(signal[None],mask,'S-CA'))
    net=FCUNet()
    ck=torch.load(rpath(B_RELS['S-CA']),map_location='cpu',weights_only=False)
    net.load_state_dict(ck['model'],strict=True)
    net.eval()
    macs,macrows=rev_e7_macs(net,features,'cpu')
    param=int(sum(p.numel() for p in net.parameters()))
    hard(param>0 and macs>0,'Model complexity zero')
    rows=[{'metric':'parameters','value':param,'unit':'parameters'},
          {'metric':'MACs','value':macs,'unit':'MACs'}]
    orig=int(torch.get_num_threads())
    torch.set_num_threads(1)
    cpu1=rev_e7_time(net,features,'cpu')
    rows.append({'metric':'CPU_1thread_median','value':cpu1['median_ms'],'unit':'ms'})
    torch.set_num_threads(orig)
    cpud=rev_e7_time(net,features,'cpu')
    rows.append({'metric':'CPU_default_median','value':cpud['median_ms'],'unit':'ms'})
    if torch.cuda.is_available():
        gpu=rev_e7_time(net,features,'cuda')
        rows.append({'metric':'GPU_median','value':gpu['median_ms'],'unit':'ms'})
    else:
        gpu={'status':'NOT_AVAILABLE','reason':'CUDA device unavailable'}
    del net;torch.cuda.empty_cache()
    vendor=load_vendor()
    cl=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    # Timing measures the unchanged default BLAS configuration, as in frozen G4P.
    wtimes=[]
    for _ in range(10):
        t0=time.perf_counter_ns();w=cl.weights(ref)
        wtimes.append((time.perf_counter_ns()-t0)*1e-6)
    ctimes=[]
    for _ in range(10):
        t0=time.perf_counter_ns()
        _=cl.predict_many(ref,[U],mask,weights=w)
        ctimes.append((time.perf_counter_ns()-t0)*1e-6)
    cinfo={'cached_weights_predict_many_median_ms':float(np.median(ctimes)),
           'weights_per_reference_median_ms':float(np.median(wtimes)),
           'timed_runs':10,'batch_size':1}
    rows +=[{'metric':'classical_predict_cached_median','value':cinfo['cached_weights_predict_many_median_ms'],'unit':'ms'},
            {'metric':'classical_weights_median','value':cinfo['weights_per_reference_median_ms'],'unit':'ms'}]
    rev_csv(folder/'compute_metrics.csv',rows)
    result={'parameters':param,'MACs':macs,'CPU_1thread':cpu1,
            'CPU_default':cpud,'GPU':gpu,'classical':cinfo,
            'torch_default_threads':orig,'MACs_definition':'Linear and Conv2d multiply-accumulates, batch1'}
    rev_json(folder/'compute_detail.json',result)
    return result


def rev_e7_snr(folder):
    real=rev_e3_real_data()
    inj,mpat,levels,released,refs,full,truths=real
    scorer=FastKTC()
    cache={(L,P):scorer.truth_cache(truths[(L,P)])
           for L in range(1,8) for P in range(1,4)}
    vendor=load_vendor()
    cl=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    net=rev_network('S-CA')
    cal=r1_frozen()[0]
    weight={L:cl.weights(refs[L]) for L in range(1,8)}
    rng=np.random.default_rng(42)
    scores=[]
    # Levels are processed in deterministic order. One checkpoint per SNR.
    for snr in (None,60,50,40,30):
        name='clean' if snr is None else f'{snr}dB'
        path=folder/f'snr_{name}.csv'
        repeats=1 if snr is None else 5
        if path.is_file():
            scores.extend(pd.read_csv(path).to_dict('records'))
            if snr is not None:
                # Consume the same random variates to preserve reproducibility on --resume.
                for L in range(1,8):
                    mask=levels[L]
                    for P in range(1,4):
                        for _ in range(repeats):
                            _=rng.standard_normal(int(mask.sum()))
            continue
        local=[]
        for L in range(1,8):
            mask=levels[L]
            for P in range(1,4):
                baseline=released[(L,P)]
                rms=float(np.sqrt(np.mean(baseline[mask]**2)))
                hard(rms>0 and np.isfinite(rms),'SNR RMS invalid')
                std=0 if snr is None else rms/(10**(snr/20))
                for repeat in range(repeats):
                    noisy=baseline.copy()
                    if std:
                        noisy[mask]+=rng.standard_normal(int(mask.sum()))*std
                    r1=rev_r1(noisy,refs[L],mask,cal)
                    nw=rev_predict_one(net,r1,mask,'S-CA')
                    cp=cl.predict_many(refs[L],[noisy],mask,weights=weight[L])[0]
                    for arm,pred in [('S-CA',nw),('classical',cp)]:
                        local.append({'level':L,'phantom':P,'model':arm,
                            'snr_db':('clean' if snr is None else int(snr)),
                            'repeat':repeat,'std_volts':std,
                            'official_ktc_score':scorer.score(pred,cache[(L,P)])})
        hard(len(local)==21*2*repeats,'E7 SNR score count invalid')
        if snr is None:
            frozen=pd.read_csv(REV_G4P/'levels_per_seed_scores.csv')
            for arm in ('S-CA','classical'):
                modelname='S-CA_s42' if arm=='S-CA' else 'classical'
                merged=pd.DataFrame(local).query('model == @arm').merge(
                    frozen[frozen.model.eq(modelname)][['level','phantom','official_ktc_score']],
                    on=['level','phantom'],suffixes=('_new','_old'),validate='one_to_one')
                hard(len(merged)==21,'E7 frozen clean level pairing invalid')
                diff=float(abs(merged.official_ktc_score_new-
                               merged.official_ktc_score_old).max())
                hard(diff<=1e-6,f'E7 clean baseline not reproducible {arm}: {diff:.12g}')
        rev_csv(path,local)
        scores.extend(local)
        print(f'REV_D_E7_SNR_{name}_PASS n={len(local)}',flush=True)
    df=pd.DataFrame(scores)
    summary=[]
    for (arm,snr),grp in df.groupby(['model','snr_db']):
        per=grp.groupby(['level','phantom']).official_ktc_score.mean().to_numpy()
        hard(len(per)==21,'SNR phantom bootstrap coverage invalid')
        draws=np.random.default_rng(42).integers(0,21,size=(REV_BOOT,21))
        vals=per[draws].mean(1)
        lo,hi=np.quantile(vals,[.025,.975])
        summary.append({'model':arm,'snr_db':snr,'n_phantoms':21,
            'repeats_per_phantom':int(grp.repeat.nunique()),
            'mean_ktc':float(grp.official_ktc_score.mean()),
            'ci95_low':float(lo),'ci95_high':float(hi),
            'bootstrap_resamples':REV_BOOT})
    out=pd.DataFrame(summary)
    hard(len(out)==2*5,'SNR sweep summary coverage invalid')
    rev_csv(folder/'snr_all_scores.csv',df)
    rev_csv(folder/'snr_summary_ci.csv',out)
    del net;torch.cuda.empty_cache()
    return out.to_dict('records')


def rev_e7(folder):
    # Preserve the G4P-default BLAS state for numerical SNR parity. Timing can
    # change PyTorch CPU thread settings; perform that only AFTER sealed SNR.
    snr=rev_e7_snr(folder)
    system_path=folder/'compute_detail.json'
    if system_path.is_file():
        compute=json.loads(system_path.read_text('utf8'))
        hard((folder/'compute_metrics.csv').is_file(),'Compute metrics partial outputs missing')
    else:compute=rev_e7_system(folder)
    result={'compute':compute,'snr':snr}
    rev_commit_part('e7',None,result)
    return result


# E8: locked predictions only, no inference.
def rev_e8(folder):
    lock=rev_frozen()
    maskids=lock['mask_ids']
    infos=canonical_masks(*train_inputs()[:2])
    hard(maskids==[x['mask_id'] for x in infos],'E8 locked mask order mismatch')
    candidates=[x for x in infos if x['family'] in ('D','P') and x['k']==6]
    chosen={fam:next(x for x in candidates if x['family']==fam)
            for fam in ('D','P')}
    orig=pd.read_csv(REV_G4P/'levels_per_seed_scores.csv')
    scores=orig[orig.model.eq('classical') & orig.level.astype(int).between(5,7)]
    hard(len(scores)==9,'E8 candidate classical score coverage invalid')
    lowest=scores.sort_values(['official_ktc_score','level','phantom']).iloc[0]
    lowkey=f'L{int(lowest.level)}_P{int(lowest.phantom)}'
    keys=[f'L{L}_P1' for L in range(1,8)]+['L1_P3',lowkey]
    keys+=[f'L1_P1_{fam}_k6_{chosen[fam]["mask_id"]}' for fam in ('D','P')]
    hard(len(keys)==11,'Expected 11 gallery rows')
    scorer=FastKTC()
    truths=[];classical=[];s_b=[];s_ca=[]
    selection=[]
    with np.load(REV_G4P/'predictions_levels.npz',allow_pickle=False) as lev_archive:
        with np.load(REV_G4P/'predictions_masks.npz',allow_pickle=False) as mask_archive:
            mask_block=np.asarray(mask_archive['L1_P1'])
            cl_mask=np.asarray(mask_archive['CLASSICAL_L1_P1'])
            hard(mask_block.shape==(len(MODEL_IDS),168,*IMAGE_SHAPE) and
                 cl_mask.shape==(168,*IMAGE_SHAPE),'E8 mask archive shape invalid')
            for index,key in enumerate(keys):
                ismask='_k6_' in key
                m=re.match(r'L(\d+)_P(\d+)',key)
                L,P=map(int,m.groups())
                true=sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat',('truth',))
                gt=label_image(true['truth'],key+' GT')
                if ismask:
                    mid=key.rsplit('_',1)[1]
                    j=maskids.index(mid)
                    images=[cl_mask[j],mask_block[MODEL_IDS.index('S-B_s42'),j],
                            mask_block[MODEL_IDS.index('S-CA_s42'),j]]
                else:
                    block=np.asarray(lev_archive[f'L{L}_P{P}'])
                    hard(block.shape==(len(LEVEL_IDS),*IMAGE_SHAPE),
                         'E8 level archive shape invalid')
                    images=[block[LEVEL_IDS.index('classical')],
                            block[LEVEL_IDS.index('S-B_s42')],
                            block[LEVEL_IDS.index('S-CA_s42')]]
                cache=scorer.truth_cache(gt)
                truths.append(gt)
                classical.append(images[0]);s_b.append(images[1]);s_ca.append(images[2])
                selection.append({'row':index+1,'case':key,'level':L,'phantom':P,
                    'mask_id':mid if ismask else '',
                    'classical_score':scorer.score(images[0],cache),
                    'S_B_s42_score':scorer.score(images[1],cache),
                    'S_CA_s42_score':scorer.score(images[2],cache),
                    'selection_rule':('first canonical D/P k6' if ismask else
                                      'lowest classical L5..7' if key==lowkey else
                                      'fixed level P1 or L1 P3')})
    images=np.stack([np.stack(truths),np.stack(classical),np.stack(s_b),np.stack(s_ca)],axis=1)
    hard(images.shape==(11,4,*IMAGE_SHAPE) and images.dtype==np.uint8,
         'Gallery images shape invalid')
    rev_npz(folder/'gallery_data.npz',
            keys=np.asarray(keys,dtype='U60'),
            GT=images[:,0],classical=images[:,1],
            S_B_s42=images[:,2],S_CA_s42=images[:,3])
    rev_csv(folder/'gallery_selection.csv',selection)
    colors=ListedColormap(['#f1f1f1','#d95f02','#1b9e77'])
    fig,axs=plt.subplots(11,4,figsize=(12,25),squeeze=False)
    for row in range(11):
        for col in range(4):
            ax=axs[row,col]
            ax.imshow(images[row,col],cmap=colors,vmin=0,vmax=2,interpolation='nearest')
            ax.set_axis_off()
            if row==0:
                ax.set_title(['Ground truth','Classical','No augmentation: S-B',
                              'Contact-drift augmentation: S-CA'][col],fontsize=10)
            if col==0:ax.text(-.06,.5,keys[row],transform=ax.transAxes,
                               ha='right',va='center',fontsize=9)
    fig.tight_layout(rect=(.16,0,1,1))
    rev_atomic_figure(fig,folder/'gallery.png')
    result={'gallery_rows':11,'columns':['GT','classical','S-B_s42','S-CA_s42'],
            'keys':keys,'worst_classical_level5to7':lowkey,
            'D_k6_mask':chosen['D']['mask_id'],'P_k6_mask':chosen['P']['mask_id'],
            'new_inference':False}
    rev_commit_part('e8',None,result)
    return result


def rev_hf2_manifest(inputs):
    """Record original and actual execution SHA, without touching existing outputs."""
    path=RUN/'hf2_patch_manifest.json'
    record={'patch':'REV_D_HF2_M121_AND_DENSE_G2',
            'original_script':'03_scripts/30_rev_evaluate.py',
            'original_script_sha256':inputs['script_sha256'],
            'executed_script':'03_scripts/30b_rev_d_hf2.py',
            'executed_script_sha256':rev_sha(ROOT/'03_scripts/30b_rev_d_hf2.py'),
            'repairs':['E3 M121 all-background simulation replay',
                       'E4 Mesh_dense g2 quadratic conductivity mesh, 14868 nodes'],
            'preserved_parts':['e7'],
            'sealed_inputs_read_only':True,
            'original_script_unchanged':True,
            'clean_forward_hard_stop_tolerance':1e-6}
    if path.is_file():
        hard(json.loads(path.read_text('utf8'))==record,
             'Existing HF2 patch manifest differs from current execution')
    else:rev_json(path,record)
    print('REV_D_HF2_ORIGINAL_SCRIPT_SHA256_PASS='+inputs['script_sha256'],flush=True)
    print('REV_D_HF2_EXECUTION_SHA256='+record['executed_script_sha256'],flush=True)
    print('REV_D_HF2_PRESERVED_E7_PASS',flush=True)


def rev_hf3_torch_protocol():
    # Match frozen Phase S main() BEFORE CUDA convolution inference.
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print('REV_D_HF3_PHASE_S_TORCH_FLAGS_PASS deterministic=True benchmark=False threads=1 interop=1',flush=True)


def rev_hf3_manifest(inputs):
    """Append new manifest; do not replace HF2 manifest, original lock or E7."""
    path=RUN/'hf3_patch_manifest.json'
    hard((RUN/'hf2_patch_manifest.json').is_file(), 'HF2 manifest missing')
    hard(rev_sha(ROOT/'03_scripts/30_rev_evaluate.py')==
         'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6',
         'Original D source differs')
    hard(rev_sha(ROOT/'03_scripts/30b_rev_d_hf2.py')==
         '93c357370ea9782ed8b9468a29e7acead7c68aa0f7328f44eb82f37822db377b',
         'Frozen HF2 source differs')
    hard(not (RUN/'e3/provenance.json').exists(), 'E3 already complete; cannot re-run')
    hard((RUN/'e7/provenance.json').is_file(), 'Frozen E7 provenance missing')
    record={
        'patch':'REV_D_HF3_E3_PHASE_S_ORDER_AND_INFERENCE_PARITY',
        'original_source_sha256':inputs['script_sha256'],
        'hf2_source_sha256':rev_sha(ROOT/'03_scripts/30b_rev_d_hf2.py'),
        'hf2_manifest_sha256':rev_sha(RUN/'hf2_patch_manifest.json'),
        'executed_script':'03_scripts/30c_rev_d_hf3.py',
        'executed_script_sha256':rev_sha(Path(__file__)),
        'e3_repairs':['Phase S split.csv file-order instead of sorted sample ID order',
                      'Phase S cudnn deterministic=True, benchmark=False, torch threads=1',
                      'Preserve legacy manifest; add Phase S ordered manifest'],
        'other_parts_preserved':['e7','e8'],
        'e4_status':'BLOCKED: clean FEM voltage replay exceeded 1e-6',
        'frozen_replay_tolerance':1e-6}
    if path.is_file():
        hard(json.loads(path.read_text('utf8'))==record,
             'HF3 manifest differs from locked execution source')
    else: rev_json(path,record)
    print('REV_D_HF3_MANIFEST_SHA256_PASS='+rev_sha(path),flush=True)


def rev_hf3_audit_e3():
    """Read-only 600-sample Phase S replay on a representative 20-mask subset."""
    hard(rev_sha(ROOT/'03_scripts/30_rev_evaluate.py')==
         'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6',
         'HF3 audit original source mismatch')
    hard(rev_sha(ROOT/'03_scripts/30b_rev_d_hf2.py')==
         '93c357370ea9782ed8b9468a29e7acead7c68aa0f7328f44eb82f37822db377b',
         'HF3 audit HF2 source mismatch')
    hard((RUN/'inputs_lock.json').is_file() and (RUN/'e7/provenance.json').is_file(),
         'HF3 audit partial REV-D run/E7 required')
    audit_lock=json.loads((RUN/'inputs_lock.json').read_text('utf8'))
    for relative in ('03_scripts/16b_s_evaluate.py',
                     '04_runs/EAG_S_eval/sim_scores_S-CA_s42.parquet',
                     '04_runs/EAG_S_S-CA_s42/best.pt',
                     '02_data_sim/SIM_KTC32_V1/split.csv'):
        expected=audit_lock['input_sha256'].get(relative)
        hard(expected is not None and rev_sha(ROOT/relative)==expected,
             'HF3 audit source/input SHA mismatch: '+relative)
    hard(torch.cuda.is_available(),'HF3 audit requires the same CUDA inference path as Phase S')
    infos=canonical_masks(*train_inputs()[:2])
    ids,signals,truths,_=rev_e3_sim_data()
    frozen=pd.read_parquet(ROOT/'04_runs/EAG_S_eval/sim_scores_S-CA_s42.parquet')
    if 'arm' in frozen.columns:frozen=frozen.loc[frozen.arm.eq('S-CA')]
    if 'seed' in frozen.columns:frozen=frozen.loc[frozen.seed.astype(int).eq(42)]
    if 'canonical_mask_id' not in frozen.columns:
        hard('mask_id' in frozen.columns,'HF3 audit canonical ID and mask ID missing')
        mp=pd.read_csv(rpath(MAP_REL),dtype=str)[['mask_id','canonical_mask_id']]
        frozen=frozen.merge(mp,on='mask_id',how='left',validate='many_to_one')
    hard(len(frozen)==600*168 and
         not frozen.duplicated(['sample_id','canonical_mask_id']).any(),
         'HF3 audit frozen S-CA simulation scores incomplete')
    lookup=frozen.set_index(['canonical_mask_id','sample_id'])['score_ktc']
    masks=[]
    for fam in FAMILIES:
        for k in (2,6,10,12):
            cases=[i for i in infos if i['family']==fam and i['k']==k and i['mask'].any()]
            if cases:masks.append(cases[0])
    for special in ('M121',):
        matches=[i for i in infos if i['mask_id']==special]
        hard(len(matches)==1,'HF3 audit missing '+special)
        masks.append(matches[0])
    full=[i for i in infos if i['k']==0]
    hard(len(full)==1,'HF3 audit full mask not unique')
    masks.insert(0,full[0])
    # Extra deterministic masks selected by canonical index to diversify families.
    masks += [infos[i] for i in (9,45,91,153)]
    masks=list({m['mask_id']:m for m in masks}.values())
    engine=FastKTC()
    model=rev_network('S-CA')
    mismatch=0; maxerr=0.; worst=None
    for t,item in enumerate(masks,1):
        ref=lookup.loc[item['mask_id']].reindex(ids)
        hard(len(ref)==600 and ref.notna().all(),
             'HF3 frozen subset missing sample IDs '+item['mask_id'])
        reference=ref.to_numpy(float)
        actual=np.empty(600,dtype=float)
        for a in range(0,600,BATCH):
            b=min(a+BATCH,600)
            predictions=(np.zeros((b-a,*IMAGE_SHAPE),np.uint8)
                         if not item['mask'].any() else
                         rev_predict_batch(model,signals[a:b],item['mask'],'S-CA'))
            for j in range(a,b):
                cache=engine.truth_cache(truths[j])
                actual[j]=engine.score(predictions[j-a],cache)
        delta=np.abs(actual-reference)
        mismatch+=int(np.count_nonzero(delta>1e-6))
        j=int(delta.argmax())
        if float(delta[j])>maxerr:
            maxerr=float(delta[j]);worst={'mask_id':item['mask_id'],
                'sample_id':int(ids[j]),'new':float(actual[j]),'frozen':float(reference[j])}
        print(f'REV_D_HF3_E3_SUBSET mask={item["mask_id"]} max_diff={delta.max():.12g} '
              f'mismatch_gt_1e-6={int((delta>1e-6).sum())}/600',flush=True)
    del model
    torch.cuda.empty_cache()
    print(f'REV_D_HF3_E3_AUDIT_TOTAL={len(masks)*600} MAX_DIFF={maxerr:.12g} '
          f'N_MISMATCH={mismatch} WORST={worst}',flush=True)
    hard(maxerr<=1e-6,'HF3 E3 subset frozen parity still fails; stop BEFORE full 168-mask replay')
    print('REV_D_HF3_E3_SUBSET_REPLAY_PASS tolerance=1e-6 no_writes=True',flush=True)


def rev_hf4_verify_prior_parts():
    for name in ('e3','e7','e8'):
        folder=RUN/name
        hard((folder/'provenance.json').is_file(), 'HF4 prior part incomplete: '+name)
        hard(rev_part_complete(folder), 'HF4 prior part SHA mismatch: '+name)
    hard(not (RUN/'e4/provenance.json').exists(), 'HF4 must not alter completed E4')
    print('REV_D_HF4_E3_E7_E8_PRESERVED_PASS',flush=True)


def rev_hf4_verify_s03a():
    script=ROOT/'03_scripts/03e_parity_gt_final.py'
    hard(script.is_file() and rev_sha(script)==
         '5050c93fbd72fc02ad7c2b9971fd69b2a6ac05bf514d1d203cd53837cd201b3a',
         'HF4 requires S03a formal parity validator SHA from registry')
    results=ROOT/'04_runs/EAG_S03a_formal_revalidation/checks.json'
    hard(results.is_file(),'S03a formal parity checks.json missing')
    record=json.loads(results.read_text('utf8'))
    hard(record.get('status')=='PASS' and record.get('parity_pass') is True and
         float(record.get('parity_max_relative_error',float('inf')))<1e-6,
         'S03a formal parity record does not PASS')
    matlab=ROOT/'03_scripts/ktc_vendor_matlab/Mesh_dense.mat'
    hard(matlab.is_file() and rev_sha(matlab)==record.get('mesh_sha256'),
         'HF4 MATLAB generator mesh differs from S03a frozen parity mesh')
    print('REV_D_HF4_HISTORICAL_S03A_PARITY_PASS',flush=True)
    return rev_sha(results)


def rev_hf4_manifest(inputs):
    rev_hf4_verify_prior_parts()
    s03a_sha=rev_hf4_verify_s03a()
    prev=RUN/'hf3_patch_manifest.json'
    old=json.loads(prev.read_text('utf8'))
    hard(old.get('executed_script_sha256')==rev_sha(ROOT/'03_scripts/30c_rev_d_hf3.py'),
         'HF3 execution source hash differs from frozen prior manifest')
    path=RUN/'hf4_patch_manifest.json'
    record={
        'patch':'REV_D_HF4_S03A_NODE_COORDINATE_FEM',
        'original_script_sha256':inputs['script_sha256'],
        'hf2_script_sha256':rev_sha(ROOT/'03_scripts/30b_rev_d_hf2.py'),
        'hf3_script_sha256':rev_sha(ROOT/'03_scripts/30c_rev_d_hf3.py'),
        'hf3_patch_manifest_sha256':rev_sha(prev),
        's03a_formal_validator_sha256':rev_sha(ROOT/'03_scripts/03e_parity_gt_final.py'),
        's03a_formal_checks_sha256':s03a_sha,
        'executed_script':'03_scripts/30d_rev_d_hf4.py',
        'executed_script_sha256':rev_sha(Path(__file__)),
        'repair':'Align Python FEM solver mesh.g to Node.Coordinate following frozen S03a; physical sigma_nodal and dataset unchanged',
        'clean_forward_tolerance':1e-6,
        'preserved_complete_parts':['e3','e7','e8'],
        'existing_runs_read_only':True}
    if path.is_file():
        hard(json.loads(path.read_text('utf8'))==record,'HF4 existing manifest differs')
    else:rev_json(path,record)
    print('REV_D_HF4_PATCH_MANIFEST_SHA256='+rev_sha(path),flush=True)


def rev_hf4_audit_e4():
    # No files created. Test true solver parity BEFORE E4 detector or KTC scoring.
    hard((RUN/'inputs_lock.json').is_file() and not (RUN/'provenance.json').exists(),
         'HF4 audit requires incomplete REV-D run')
    rev_hf4_verify_prior_parts()
    rev_hf4_verify_s03a()
    locked=json.loads((RUN/'inputs_lock.json').read_text('utf8'))
    hard(locked['script_sha256']==
         'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6',
         'Original REV-D script lock altered')
    for path in ('03_scripts/ktc_vendor/Mesh_dense.mat',
                 '03_scripts/ktc_vendor/KTCFwd.py',
                 '03_scripts/ktc_vendor/KTCMeshing.py'):
        hard(locked['input_sha256'].get(path)==rev_sha(ROOT/path),
             'HF4 audit source mesh/vendor lock changed: '+path)
    inj,mpat,_=train_inputs()
    solver,mesh=rev_e4_dense_forward(inj,mpat)
    # Verify that V1 MATLAB generator Mesh2.g and Python source g2 share the
    # same nodal ordering; never interpolate sigma_nodal to make it match.
    mat=loadmat(ROOT/'03_scripts/ktc_vendor_matlab/Mesh_dense.mat',
                variable_names=['Mesh2'],struct_as_record=False,squeeze_me=True)
    hard('Mesh2' in mat,'HF4 MATLAB mesh Mesh2 struct missing')
    gmat=np.asarray(mat['Mesh2'].g,dtype=np.float64)
    hard(gmat.shape==mesh.g.shape and np.max(np.abs(gmat-mesh.g))<1e-12,
         'HF4 generator/Python g2 nodal ordering mismatch')
    print('REV_D_HF4_GENERATOR_NODE_ORDER_PASS',flush=True)
    ids=rev_e4_ids()[:5]
    threshold=1e-6
    max_error=0.
    refs=[]
    for sid in ids:
        U,ref,truth,sigma=rev_e4_sample(sid)
        hard(len(sigma)==len(mesh.g),'HF4 sigma/g2 length mismatch')
        pred=forward(solver,sigma,np.full((32,1),1e-6))
        err=float(np.max(np.abs(pred-U))/np.max(np.abs(U)))
        refs.append(ref)
        max_error=max(max_error,err)
        print(f'REV_D_HF4_AUDIT_SAMPLE sid={sid} REL_MAX={err:.12g} PASS={err<threshold}',flush=True)
    hard(all(np.array_equal(refs[0],r) for r in refs[1:]),
         'HF4 V1 Uref differs across five frozen samples')
    bg=forward(solver,np.full(len(mesh.g),0.745),np.full((32,1),1e-6))
    referr=float(np.max(np.abs(bg-refs[0]))/np.max(np.abs(refs[0])))
    max_error=max(max_error,referr)
    print(f'REV_D_HF4_AUDIT_REFERENCE REL_MAX={referr:.12g} PASS={referr<threshold}',flush=True)
    print(f'REV_D_HF4_AUDIT_MAX_REL={max_error:.12g} THRESHOLD={threshold} NO_WRITES=True',flush=True)
    hard(max_error<threshold,'HF4 clean forward alignment still fails; preserve HARD STOP')
    print('REV_D_HF4_CLEAN_FORWARD_5_PASS no_writes=True',flush=True)


def rev_main():
    ap=argparse.ArgumentParser(description='REV1-D E3/E4/E7/E8; sealed inputs read only')
    ap.add_argument('--part',choices=(*PARTS,'all'),default='all')
    choices=ap.add_mutually_exclusive_group()
    choices.add_argument('--preflight',action='store_true')
    choices.add_argument('--self-test',action='store_true')
    choices.add_argument('--audit-e3',action='store_true')
    choices.add_argument('--audit-e4',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    hard(not (args.resume and (args.preflight or args.self_test)),
         '--resume only permits execution')
    torch.manual_seed(42)
    rev_hf3_torch_protocol()
    if args.self_test:
        rev_selftest();return
    if args.preflight:
        rev_preflight();return
    if args.audit_e3:
        hard(not args.resume,'--audit-e3 does not use --resume')
        rev_hf3_audit_e3();return
    if args.audit_e4:
        hard(not args.resume, '--audit-e4 is read-only and must not use --resume')
        rev_hf4_audit_e4()
        return
    hard(args.part=='e4',
         'HF4 is scoped to E4. E3/E7/E8 are already frozen; run --audit-e4 first')
    hard(torch.cuda.is_available(),
         'REV1-D E3/E4/E7 require RTX GPU; E8 can run CPU-only') if args.part!='e8' else None
    # All sealed-file byte hashes are checked before sealed MAT parsing.
    hard(args.resume and RUN.is_dir(),
         'HF2 only resumes an existing partial REV-D run; use --resume')
    inputs=rev_init(args.resume)
    _=rev_hash_sealed()
    rev_hf2_manifest(inputs)
    rev_hf4_manifest(inputs)
    info=canonical_masks(*train_inputs()[:2])
    lock=rev_frozen()
    hard(lock['mask_ids']==[x['mask_id'] for x in info],'D mask identity mismatch')
    tasks=PARTS if args.part=='all' else (args.part,)
    for part in tasks:
        folder=rev_part_dir(part)
        if rev_part_complete(folder):
            hard(args.resume,'Completed part exists, use --resume')
            print('REV_D_PART_REUSED='+part,flush=True)
            continue
        if part=='e3':rev_e3(folder)
        elif part=='e4':rev_e4(folder)
        elif part=='e7':rev_e7(folder)
        elif part=='e8':rev_e8(folder)
    rev_finish(inputs)
    if not (RUN/'provenance.json').exists():
        print('REV_D_PARTIAL_PASS parts='+','.join(tasks)+
              ' remaining='+','.join(p for p in PARTS if not
                  (RUN/p/'provenance.json').is_file()),flush=True)


if __name__=='__main__':
    rev_main()
