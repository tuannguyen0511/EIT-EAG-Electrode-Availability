#!/usr/bin/env python3
"""REV1-C2: read-only sealed Level-1 Classical parity under BLAS thread settings.

Original runs are read-only. No model inference, fit, or threshold optimization.
The G4P Classical/scorer and A1 statistical functions are copied unchanged from
28_rev_classical_masks.py. Results go only to 04_runs/EAG_REV_C2_parity/.
"""
from __future__ import annotations
import os
import sys

# This bootstrap executes before numpy/scipy/torch or their BLAS libraries load.
# A --threads default worker clears variables inherited from its parent.
for _i, _arg in enumerate(sys.argv[:-1]):
    if _arg == '--threads':
        _setting = sys.argv[_i + 1]
        if _setting not in ('1', '6', 'default'):
            raise SystemExit('HARD_STOP: --threads must be 1, 6, or default')
        for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            if _setting == 'default':
                os.environ.pop(_name, None)
            else:
                os.environ[_name] = _setting
        break
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import subprocess
import tempfile
import time
import types
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.io import loadmat
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.signal import fftconvolve
from scipy.linalg import solve
from statsmodels.stats.multitest import multipletests
import torch

torch.manual_seed(42)

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = 'EAG_REV_C2_parity'
RUN = ROOT / '04_runs' / RUN_NAME
N = 2356
IMAGE_SHAPE = (256, 256)
LEVEL_NVALID = (2356, 1624, 1404, 1200, 1012, 630, 513)
FAMILIES = ('C', 'D', 'P', 'R')
SEEDS = (42, 43, 44)
PERMS = 10000
REV_DESCRIPTORS = ('max_gap', 'OED_A', 'OED_D', 'N_inj')
REV_NET_REL = '04_runs/EAG_G4P/masks_per_seed_scores.csv'
REV_OED_REL = '04_runs/EAG_S04_oed/oed_battery_v1.parquet'
REV_RUN = ROOT / '04_runs/EAG_REV_C_classical'
KTC_REL = '01_data_real/REAL03_KTC2023'
TRAIN_REL = KTC_REL + '/Codes_Python/Codes_Python/TrainingData'
VENDOR_REL = '03_scripts/ktc_vendor'
BATTERY_REL = '04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP_REL = '04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
SEALED_MANIFEST_REL = KTC_REL + '/SHA256_MANIFEST.txt'
SOURCE_SHA_28 = '0d2585c5d19d6a3aaa683c16251cc6fac43163b993283f20cf640f4c32e3bad2'
SOURCE_SHA_17 = '28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa'
SOURCE_SHAS = {
    BATTERY_REL: 'bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7',
    MAP_REL: 'e297a9bf3b9bef6fe7893662b9f4e6814786bd24f94370ede5ce41b74e3e3182',
    VENDOR_REL + '/KTCScoring.py': 'b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a',
    VENDOR_REL + '/Mesh_sparse.mat': '9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0',
    TRAIN_REL + '/ref.mat': '105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8',
}
AXIS = np.arange(-160, 161, dtype=np.float64)
XX, YY = np.meshgrid(AXIS, AXIS)
KERNEL = np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)

# BEGIN VERBATIM COPIES of selected REV1-C/G4P/A1 functions.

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

# END VERBATIM COPIES.


def c2_input_hashes():
    """Read-only SHA gates, including all 77 sealed files before MAT access."""
    assert Path(__file__).resolve() == (ROOT / '03_scripts/28b_rev_classical_parity.py').resolve()
    inputs = {
        '03_scripts/28_rev_classical_masks.py': SOURCE_SHA_28,
        '03_scripts/17_g4p_sealed_test.py': SOURCE_SHA_17,
    }
    for name, expected in list(inputs.items()) + list(SOURCE_SHAS.items()):
        path = ROOT / name
        hard(path.is_file(), 'Missing source: ' + name)
        value = digest(path)
        hard(value == expected, f'Frozen SHA mismatch {name}: {value} != {expected}')
        inputs[name] = value
    for name in (REV_NET_REL, REV_OED_REL, '04_runs/EAG_G4P/predictions_lock.json',
                 '04_runs/EAG_G4P/predictions_masks.npz',
                 '04_runs/EAG_G4P/provenance.json',
                 '04_runs/EAG_REV_C_classical/classical_mask_scores.csv',
                 '04_runs/EAG_REV_C_classical/provenance.json'):
        path = rpath(name)
        hard(path.is_file(), 'Missing frozen run input: ' + name)
        inputs[name] = digest(path)
    g4p_lock = json.loads((ROOT/'04_runs/EAG_G4P/predictions_lock.json').read_text('utf-8'))
    hard(g4p_lock.get('status') == 'PREDICTIONS_LOCKED' and
         g4p_lock.get('full_ok') is True and len(g4p_lock.get('mask_ids', [])) == 168,
         'G4P prediction lock invalid')
    hard(inputs['04_runs/EAG_G4P/predictions_masks.npz'] ==
         g4p_lock['predictions_masks_sha256'], 'G4P frozen prediction archive SHA mismatch')
    g4p_prov = json.loads((ROOT/'04_runs/EAG_G4P/provenance.json').read_text('utf-8'))
    hard(g4p_prov.get('status') == 'COMPLETE' and
         g4p_prov.get('predictions_lock_sha256') == inputs['04_runs/EAG_G4P/predictions_lock.json'],
         'G4P provenance/prediction-lock mismatch')
    rev_prov = json.loads((ROOT/'04_runs/EAG_REV_C_classical/provenance.json').read_text('utf-8'))
    hard(rev_prov.get('status') == 'COMPLETE' and
         rev_prov.get('script_sha256') == SOURCE_SHA_28 and
         rev_prov.get('output_sha256', {}).get('classical_mask_scores.csv') ==
            inputs['04_runs/EAG_REV_C_classical/classical_mask_scores.csv'],
         'REV-C completed provenance/source/score SHA mismatch')
    for p in range(1,4):
        rel = f'04_runs/EAG_REV_C_classical/l1_recovery/L1_P{p}_computed_original.npy'
        path = rpath(rel)
        hard(path.is_file(), 'Missing original independent checkpoint: ' + rel)
        inputs[rel] = digest(path)
    manifest, manifest_sha = parse_manifest()
    g4p_sealed = json.loads((ROOT/'04_runs/EAG_G4P/sealed_inputs_lock.json').read_text('utf-8'))
    hard(g4p_sealed.get('manifest_sha256') == manifest_sha and
         g4p_prov.get('sealed_inputs_lock_sha256') ==
             digest(ROOT/'04_runs/EAG_G4P/sealed_inputs_lock.json'),
         'G4P sealed input lock/manifest mismatch')
    prim, truths, full = sealed_names()
    hard(len(prim + truths + full) == 77, 'Sealed file count !=77')
    for name in prim + truths + full:
        hard(name in manifest, 'Unlisted sealed file: ' + name)
        path = rpath(KTC_REL + '/' + name, sealed=True)
        hard(path.is_file(), 'Missing sealed file: ' + name)
        got = digest(path)
        hard(got == manifest[name] and
             g4p_sealed.get('sealed_file_sha256', {}).get(name) == got,
             'Sealed SHA mismatch vs manifest/G4P: ' + name)
        inputs['sealed/' + name] = got
    inputs[SEALED_MANIFEST_REL] = manifest_sha
    inputs['04_runs/EAG_G4P/sealed_inputs_lock.json'] = digest(ROOT/'04_runs/EAG_G4P/sealed_inputs_lock.json')
    return inputs, g4p_lock


def c2_commit_csv(path, frame):
    data=frame.to_csv(index=False,float_format='%.16g').encode('utf-8')
    if Path(path).exists():
        hard(Path(path).read_bytes()==data, 'Existing C2 CSV differs: '+str(path))
        return
    atomic_bytes(path,data)


def c2_commit_json(path, value):
    data=(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
    if Path(path).exists():
        hard(Path(path).read_bytes()==data, 'Existing C2 JSON differs: '+str(path))
        return
    atomic_bytes(path,data)


def c2_prepare(inputs, resume):
    record = {'run_name': RUN_NAME,
              'script_sha256': digest(Path(__file__)),
              'input_sha256': inputs,
              'start_utc': utc(),
              'analysis_type': 'post hoc (REV1-C2), no model selection on sealed data',
              'existing_run_access': 'read-only',
              'seeds': [42], 'permutations': PERMS,
              'thread_settings': ['1', '6', 'default']}
    lock = RUN/'inputs_lock.json'
    if RUN.exists():
        hard(resume, 'Run directory exists. Specify --resume, or do not touch it: ' + str(RUN))
        hard(lock.is_file(), 'Missing C2 run lock on resume')
        old = json.loads(lock.read_text('utf-8'))
        hard(old.get('script_sha256') == record['script_sha256'] and
             old.get('input_sha256') == inputs, 'C2 source or input SHA changed on resume')
        hard(not (RUN/'provenance.json').exists(),
             'C2 run already completed; no post-completion writes')
        return old
    hard(not resume, '--resume specified but C2 run does not exist')
    hard(RUN.parent.is_dir(), '04_runs folder missing')
    RUN.mkdir(exist_ok=False)
    dump_json(lock, record)
    return record


def c2_load_reference(g4p_lock, infos):
    """Read only original L1 label images and saved independent L1 checkpoints."""
    mids = [x['mask_id'] for x in infos]
    hard(g4p_lock['mask_ids'] == mids, 'Canonical mask order differs from G4P frozen lock')
    frozen, previous, caches = {}, {}, {}
    engine = FastKTC()
    archive_path = ROOT/'04_runs/EAG_G4P/predictions_masks.npz'
    with np.load(archive_path, allow_pickle=False) as z:
        for p in range(1,4):
            key = f'L1_P{p}'
            frozen[key] = np.asarray(z[f'CLASSICAL_{key}']).copy()
            old_path = REV_RUN/'l1_recovery'/f'{key}_computed_original.npy'
            previous[key] = np.load(old_path, allow_pickle=False)
            for label, value in [('G4P', frozen[key]), ('computed_original', previous[key])]:
                hard(value.shape == (168, *IMAGE_SHAPE) and value.dtype == np.uint8 and
                     np.isin(value, [0,1,2]).all(), f'Invalid {label} checkpoint {key}')
            gt = sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_1/{p}_true.mat',
                            ('truth',))
            truth = label_image(gt['truth'], key+' truth')
            caches[key] = engine.truth_cache(truth)
    assert len(frozen) == len(previous) == len(caches) == 3
    for p in range(1,4):
        key=f'L1_P{p}'
        pix=int(np.count_nonzero(frozen[key] != previous[key]))
        masks=int(np.count_nonzero(np.any(frozen[key] != previous[key],axis=(1,2))))
        print(f'REV_C2_ORIGINAL_VS_FROZEN={key} DIFF_MASKS={masks}/168 DIFF_PIXELS={pix}',flush=True)
    return frozen, previous, caches, engine


def c2_thread_runtime(setting):
    capture = io.StringIO()
    if hasattr(np, 'show_runtime'):
        with contextlib.redirect_stdout(capture):
            np.show_runtime()
    return {'setting': setting,
            'environment': {x: os.environ.get(x) for x in
                             ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
            'torch_version': torch.__version__,
            'numpy_runtime': capture.getvalue(), 'utc':utc()}


def c2_m001_norm(operator, info, voltages, reference, weights):
    """Same G4P normal equation; raw 3-column solution before Otsu2."""
    mask = info['mask']
    hard(mask.any(), 'M001 has zero channels unexpectedly')
    Jm = operator.jac[mask, :]
    wm = weights[mask]
    A = Jm.T @ (wm[:, None] * Jm) + operator.reg
    rhs = np.column_stack([Jm.T @ (wm * (v[mask] - reference[mask]))
                           for v in voltages])
    reconstructed = np.linalg.solve(A, rhs)
    hard(reconstructed.shape[1] == 3 and np.isfinite(reconstructed).all(),
         'Nonfinite M001 solution vector')
    rel_res = np.linalg.norm(A @ reconstructed-rhs,axis=0) / np.maximum(
        np.linalg.norm(rhs,axis=0), 1e-30)
    hard(np.isfinite(rel_res).all(),'M001 residuals nonfinite')
    rows = []
    for i in range(3):
        column = np.ascontiguousarray(reconstructed[:,i])
        rows.append({'phantom':i+1,'mask_id':'M001','N_valid':info['N_valid'],
                     'raw_solution_l2_norm':float(np.linalg.norm(column)),
                     'raw_solution_sha256':hashlib.sha256(column.tobytes()).hexdigest(),
                     'linear_system_rel_residual':float(rel_res[i]),
                     'solution_size':int(column.size)})
    assert len(rows) == 3
    return pd.DataFrame(rows)


def c2_thread_worker(setting, inputs, g4p_lock, resume):
    c2_prepare(inputs, resume)
    sub = RUN/('threads_'+setting)
    complete = sub/'thread_complete.json'
    if sub.exists():
        hard(resume and complete.is_file(),
             'Thread setting has incomplete output. Stop instead of replacing files: '+str(sub))
        done = json.loads(complete.read_text('utf-8'))
        for rel, sha in done['output_sha256'].items():
            hard(digest(sub/rel) == sha, 'Completed C2 thread artifact changed: '+rel)
        print(f'REV_C2_THREAD_REUSED={setting}', flush=True)
        return
    # Original/GT files are loaded only after c2_input_hashes SHA verification.
    inj,mpat,_ = train_inputs()
    masks = fixed_masks(inj,mpat)
    infos = canonical_masks(inj,mpat)
    frozen, prior, caches, engine = c2_load_reference(g4p_lock, infos)
    released,refs = released_data(inj,mpat,masks)
    ok,full,full_refs = full_data_check(inj,mpat,masks,released,refs,True)
    hard(ok and len(full) == 21, 'G4P full-data consistency failed in C2')
    diffs = [float(np.max(np.abs(full[1,p] - released[1,p]))) for p in range(1,4)]
    hard(max(diffs) <= 1e-12, f'L1 full/released max difference {max(diffs)}')
    vendor = load_vendor()
    scorer_preflight(vendor[3])
    classical = Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    # Match the G4P Stage-1 initial 7 level-prediction calls, including their
    # weights/solver state, before its 168-mask Classical loop.
    for level in range(1,8):
        classical.predict_many(refs[level],
            [released[level,p] for p in range(1,4)],masks[level])
    weights = classical.weights(refs[1])
    voltages = [released[1,p] for p in range(1,4)]
    chosen = next((v for v in infos if v['mask_id']=='M001'),None)
    hard(chosen is not None,'Missing canonical M001')
    solution = c2_m001_norm(classical, chosen, voltages, refs[1], weights)
    arrays = {f'L1_P{p}':np.zeros((168,*IMAGE_SHAPE),np.uint8) for p in range(1,4)}
    for j,item in enumerate(infos):
        predicted = classical.predict_many(refs[1],voltages,item['mask'],weights=weights)
        for p in range(1,4):
            arrays[f'L1_P{p}'][j] = predicted[p-1]
        if (j+1) % 24 == 0 or j == 167:
            print(f'REV_C2_THREADS={setting} MASKS={j+1}/168',flush=True)
    del classical
    rows=[]
    for p in range(1,4):
        key=f'L1_P{p}'
        for j,item in enumerate(infos):
            val = arrays[key][j]
            f = frozen[key][j]
            o = prior[key][j]
            s = engine.score(val,caches[key])
            sf = engine.score(f,caches[key])
            so = engine.score(o,caches[key])
            rows.append({'thread_setting':setting,'phantom':key,
                         'mask_id':item['mask_id'],'family':item['family'],
                         'k':item['k'],'N_valid':item['N_valid'],
                         'pixels_vs_frozen':int(np.count_nonzero(val != f)),
                         'pixels_vs_computed_original':int(np.count_nonzero(val != o)),
                         'ktc_new':float(s),'ktc_frozen':float(sf),
                         'ktc_computed_original':float(so),
                         'abs_score_diff_vs_frozen':float(abs(s-sf)),
                         'abs_score_diff_vs_computed_original':float(abs(s-so))})
        print(f'REV_C2_SCORED={setting}:{key}:168/168', flush=True)
    detail=pd.DataFrame(rows)
    hard(len(detail) == 3*168 and
         not detail.duplicated(['phantom','mask_id']).any(),
         'C2 504 mask/phantom comparisons invalid')
    old_g4p=pd.read_csv(rpath(REV_NET_REL))
    expected=old_g4p[old_g4p.model.eq('classical') &
                     old_g4p.level.astype(int).eq(1)].copy()
    hard(len(expected)==504 and
         not expected.duplicated(['phantom','mask_id']).any(),
         'G4P frozen Classical CSV contains duplicate/incomplete L1 results')
    expected['phantom']='L1_P'+expected.phantom.astype(int).astype(str)
    joined=detail.merge(expected[['phantom','mask_id','official_ktc_score']],
        on=['phantom','mask_id'],how='inner',validate='one_to_one')
    hard(len(joined)==504, 'G4P score-to-archive identity join incomplete')
    archived_score_delta=float(np.max(np.abs(joined.ktc_frozen -
                                                   joined.official_ktc_score)))
    hard(archived_score_delta<=1e-9,
         f'G4P frozen archive/score CSV disagreement: {archived_score_delta}')
    print(f'REV_C2_FROZEN_ARCHIVE_SCORE_CSV_PASS={setting} max_abs={archived_score_delta:.12g}',flush=True)
    summary = c2_summarize_thread(detail, setting)
    sub.mkdir(exist_ok=False)
    dump_csv(sub/'per_mask_comparison.csv', detail)
    dump_csv(sub/'comparison_summary.csv', summary)
    dump_csv(sub/'M001_solution_norm.csv', solution)
    dump_json(sub/'thread_runtime.json',
              {**c2_thread_runtime(setting),'l1_full_released_max_abs_diff':diffs,
               'g4p_level_prelude':True})
    # Three small uint8 arrays, with the same mask/phantom identity as G4P.
    with (sub/'predictions_L1.npz').open('xb') as output:
        np.savez_compressed(output,**arrays)
    sha={p.name:digest(p) for p in sub.iterdir() if p.is_file()}
    dump_json(complete,{'setting':setting,'status':'COMPLETE','output_sha256':sha,
                        'end_utc':utc()})
    print(f'REV_C2_THREAD_PASS={setting} exact_frozen='+
          str(bool((detail.pixels_vs_frozen==0).all())), flush=True)


def c2_summarize_thread(detail, setting):
    """Count differences and score discrepancies per phantom and overall."""
    records=[]
    for phantom in [f'L1_P{i}' for i in range(1,4)]+['ALL']:
        d=detail if phantom=='ALL' else detail[detail.phantom.eq(phantom)]
        for comp,pix,metric in [
            ('frozen_G4P','pixels_vs_frozen','abs_score_diff_vs_frozen'),
            ('computed_original','pixels_vs_computed_original',
             'abs_score_diff_vs_computed_original')]:
            records.append({'thread_setting':setting,'phantom':phantom,
                            'comparator':comp,'n_masks':len(d)//(3 if phantom=='ALL' else 1),
                            'n_phantom_masks':len(d),
                            'differing_masks':int((d[pix]>0).sum()),
                            'differing_pixels':int(d[pix].sum()),
                            'mean_abs_score_diff':float(d[metric].mean()),
                            'max_abs_score_diff':float(d[metric].max()),
                            'exact_pixel_match':bool((d[pix]==0).all())})
    assert len(records)==8
    return pd.DataFrame(records)


def c2_mechanism_167(infos):
    """Same measured design/perm/FWL/Holm/LOFO as 28, excluding only M121."""
    desc = rev_mask_descriptors(infos)
    _, network = rev_network_raw(infos)
    classical = pd.read_csv(REV_RUN/'classical_mask_scores.csv')
    hard(set(['key','mask_id','official_ktc_score']).issubset(classical.columns),
         'REV-C classical score columns missing')
    keys,mids,cl,nw = rev_score_matrices(classical,network,infos)
    keep = np.array([mid!='M121' for mid in mids],bool)
    hard(int(keep.sum())==167, 'M121 exclusion must retain exactly 167 masks')
    mids167=np.asarray(mids)[keep].tolist()
    frame=desc.set_index('mask_id').loc[mids167].reset_index()
    Xbase=design_base(frame)
    M=np.eye(len(frame))-Xbase@np.linalg.pinv(Xbase)
    assert M.shape==(167,167) and len(keys)==21
    ks=frame.k.to_numpy(dtype=int)
    strata=[np.flatnonzero(ks==v) for v in np.unique(ks)]
    rows=[]
    for method,y in [('classical',cl[:,keep].mean(axis=0)),
                     ('S-CA',nw[:,keep].mean(axis=0))]:
        hard(np.isfinite(y).all(),'Nonfinite measured mechanism outcome')
        ybase=Xbase@np.linalg.lstsq(Xbase,y,rcond=None)[0]
        br2=r2(y,ybase)
        lo0,lf0=cv_scores(Xbase,y,frame)
        yres=M@y
        sst=float(np.sum((y-y.mean())**2))
        method_rows=[]
        for descriptor in REV_DESCRIPTORS:
            x=frame[descriptor].to_numpy(float)
            X=np.column_stack((Xbase,x))
            fit=X@np.linalg.lstsq(X,y,rcond=None)[0]
            delta=float(r2(y,fit)-br2)
            pdiff,pval=permuted_delta(Xbase,M,yres,sst,x,strata,
                                      np.random.default_rng(42))
            hard(abs(delta-pdiff)<1e-7,
                 f'C2 FWL/OLS delta R2 disagreement {method}/{descriptor}')
            lo,lf=cv_scores(X,y,frame)
            method_rows.append({'dataset':'measured','scenario':'without_M121',
                'method':method,'descriptor':descriptor,'n_masks':167,
                'base_R2':float(br2),'delta_R2':delta,
                'LOMO_R2_gain':float(lo-lo0),'LOFO_R2_gain':float(lf-lf0),
                'permutation_p':float(pval),'permutations':PERMS})
        for entry,padj in zip(method_rows,multipletests(
            [r['permutation_p'] for r in method_rows],method='holm')[1]):
            entry['p_Holm']=float(padj)
        rows.extend(method_rows)
        print(f'REV_C2_MECHANISM_{method}=4/4',flush=True)
    result=pd.DataFrame(rows)
    assert len(result)==8 and set(result.n_masks)=={167}
    return result


def c2_registry(script_hash, manifest_sha):
    candidates=[ROOT/'RUN_REGISTRY.md',ROOT/'06_prereg/RUN_REGISTRY.md',
                ROOT/'records/RUN_REGISTRY.md']
    present=[p for p in candidates if p.is_file()]
    hard(len(present)==1, 'Could not uniquely identify RUN_REGISTRY.md')
    path=present[0]
    content=path.read_text('utf-8')
    header='| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |'
    hard(header in content,'RUN_REGISTRY table header mismatch')
    previous=[line for line in content.splitlines()
              if line.startswith('| '+RUN_NAME+' |')]
    if previous:
        hard(len(previous)==1 and f'03_scripts/28b_rev_classical_parity.py@{script_hash}' in previous[0],
             'Inconsistent existing C2 registry entry')
        return str(path.relative_to(ROOT))
    line=(f'| {RUN_NAME} | REV1-C2 parity audit | '
          f'03_scripts/28b_rev_classical_parity.py@{script_hash} | '
          f'SEALED_SHA256_MANIFEST@{manifest_sha} | 42 | '
          f'04_runs/{RUN_NAME}/ | PASS | {datetime.now(timezone.utc).date()} |')
    with path.open('a',encoding='utf-8',newline='\n') as f:
        if not content.endswith('\n'):
            f.write('\n')
        f.write(line+'\n')
    return str(path.relative_to(ROOT))


def c2_finish(inputs,start):
    if (RUN/'provenance.json').exists():
        hard(False,'Completed run already locked')
    reports=[]
    norms=[]
    for setting in ('1','6','default'):
        folder=RUN/('threads_'+setting)
        done=json.loads((folder/'thread_complete.json').read_text('utf-8'))
        hard(done['status']=='COMPLETE','Incomplete C2 thread '+setting)
        for name,sha in done['output_sha256'].items():
            hard(digest(folder/name)==sha,'Worker artifact checksum drift '+setting+'/'+name)
        reports.append(pd.read_csv(folder/'comparison_summary.csv'))
        frame=pd.read_csv(folder/'M001_solution_norm.csv')
        frame.insert(0,'thread_setting',setting)
        norms.append(frame)
    summaries=pd.concat(reports,ignore_index=True)
    hard(len(summaries)==24,'Expected 3 settings x 8 summary rows')
    norm=pd.concat(norms,ignore_index=True)
    hard(len(norm)==9,'Expected 3 settings x 3 M001 norms')
    inj,mpat,_ = train_inputs()
    infos=canonical_masks(inj,mpat)
    mechanism=c2_mechanism_167(infos)
    c2_commit_csv(RUN/'parity_thread_summary.csv',summaries)
    c2_commit_csv(RUN/'M001_norms_by_thread.csv',norm)
    c2_commit_csv(RUN/'mechanism_measured_167.csv',mechanism)
    exact = [s for s in ('1','6','default') if bool(summaries[
       summaries.thread_setting.eq(s)&summaries.phantom.eq('ALL')&
       summaries.comparator.eq('frozen_G4P')].exact_pixel_match.iloc[0])]
    report={'status':'COMPLETE','thread_settings':['1','6','default'],
            'frozen_exact_match_thread_settings':exact,
            'hypothesis_resolved':bool(len(exact)>0),
            'note':'An exact-match thread setting is an association, not proof of BLAS causality.',
            'one_mask_solution':'M001','n_phantoms':3,'n_masks':168,
            'mechanism_167':mechanism.to_dict('records')}
    c2_commit_json(RUN/'summary.json',report)
    outputs={str(p.relative_to(RUN)).replace('\\','/'):digest(p)
             for p in RUN.rglob('*') if p.is_file() and
             p.name!='provenance.json'}
    registry=c2_registry(start['script_sha256'],inputs[SEALED_MANIFEST_REL])
    prov={**start,'status':'COMPLETE','end_utc':utc(),
          'output_sha256':outputs,'registry_path':registry}
    dump_json(RUN/'provenance.json',prov)
    print(f'=== REV1 SUMMARY {RUN_NAME} ===',flush=True)
    for setting in ('1','6','default'):
        for source in ('frozen_G4P','computed_original'):
            row=summaries[(summaries.thread_setting==setting)&
                          (summaries.phantom=='ALL')&
                          (summaries.comparator==source)].iloc[0]
            print(f'THREADS={setting} COMPARE={source} '
                  f'DIFF_MASK_CASES={int(row.differing_masks)}/504 '
                  f'DIFF_PIXELS={int(row.differing_pixels)} '
                  f'MEAN_ABS_SCORE_DIFF={row.mean_abs_score_diff:.4f} '
                  f'MAX_ABS_SCORE_DIFF={row.max_abs_score_diff:.4f}',flush=True)
    print('FROZEN_EXACT_MATCH_THREADS='+(','.join(exact) if exact else 'NONE'),flush=True)
    for row in mechanism.itertuples(index=False):
        print(f'MECHANISM167_{row.method}_{row.descriptor} '
              f'DELTA_R2={row.delta_R2:.4f} P={row.permutation_p:.4f} '
              f'HOLM={row.p_Holm:.4f} LOFO_GAIN={row.LOFO_R2_gain:.4f}',flush=True)
    print('REV_C2_RUN_PASS provenance=COMPLETE existing_runs=READ_ONLY',flush=True)


def c2_selftest():
    assert lost_geometry([]) == (0,0)
    assert lost_geometry([31,32,1,2])[0] == 4
    a=np.zeros((3,IMAGE_SHAPE[0],IMAGE_SHAPE[1]),np.uint8)
    b=a.copy()
    b[1,0,0]=1
    assert np.count_nonzero(a!=b)==1
    x=pd.DataFrame([{'thread_setting':'1','phantom':'L1_P1','mask_id':'M001',
        'pixels_vs_frozen':1,'pixels_vs_computed_original':0,
        'abs_score_diff_vs_frozen':0.01,'abs_score_diff_vs_computed_original':0},
        {'thread_setting':'1','phantom':'L1_P1','mask_id':'M002',
        'pixels_vs_frozen':0,'pixels_vs_computed_original':1,
        'abs_score_diff_vs_frozen':0,'abs_score_diff_vs_computed_original':0.01}])
    summary = c2_summarize_thread(x,'1')
    assert len(summary)==8 and summary.query("phantom == 'L1_P1' and comparator == 'frozen_G4P'").differing_pixels.item()==1
    rng=np.random.default_rng(42)
    assert rng.permutation(12).shape==(12,)
    print('REV_C2_SELF_TEST_PASS offline_no_sealed_access',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--threads',choices=('1','6','default'))
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--self-test',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        hard(not args.resume,'Cannot resume self-test')
        c2_selftest()
        return
    inputs,g4p_lock=c2_input_hashes()
    print('REV_C2_INPUT_AND_SEALED_SHA256_PASS count='+str(len(inputs)),flush=True)
    if args.preflight:
        hard(not args.resume,'--preflight does not use --resume')
        inj,mpat,_ = train_inputs()
        infos=canonical_masks(inj,mpat)
        assert len(infos)==168 and g4p_lock['mask_ids']==[v['mask_id'] for v in infos]
        vendor=load_vendor()
        scorer_preflight(vendor[3])
        print('REV_C2_PREFLIGHT_NO_WRITES_PASS',flush=True)
        return
    if args.threads:
        c2_thread_worker(args.threads,inputs,g4p_lock,args.resume)
        return
    start=c2_prepare(inputs,args.resume)
    for setting in ('1','6','default'):
        argv=[sys.executable,str(Path(__file__).resolve()),'--threads',setting,'--resume']
        env=os.environ.copy()
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
            if setting=='default': env.pop(name,None)
            else: env[name]=setting
        print(f'REV_C2_START_SUBPROCESS_THREADS={setting}',flush=True)
        subprocess.run(argv,env=env,cwd=str(ROOT),check=True)
    c2_finish(inputs,start)


if __name__=='__main__':
    main()
