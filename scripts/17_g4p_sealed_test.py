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


def save_figure(fig, path):
    path = Path(path)
    hard(not path.exists(), f'Figure already exists: {path}')
    tmp = path.with_name(path.name + '.pending.png')
    hard(not tmp.exists(), f'Figure pending already exists: {tmp}')
    try:
        fig.savefig(tmp, format='png', dpi=300, bbox_inches='tight')
        hard(not path.exists(), 'Figure output appeared concurrently')
        os.replace(tmp, path)
    finally:
        plt.close(fig)
        tmp.unlink(missing_ok=True)


def zip_predictions(path, items, compress=False):
    """Stream uint8 npy members into ZIP64 NPZ; no 2.5 GiB RAM buffer."""
    path = Path(path)
    hard(not path.exists(), f'Prediction archive already exists: {path}')
    tmp = path.with_name(path.name + '.pending')
    hard(not tmp.exists(), f'Pending prediction archive exists: {tmp}')
    method = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    try:
        with tmp.open('xb') as raw:
            with zipfile.ZipFile(raw, 'w', compression=method,
                                 compresslevel=3 if compress else None,
                                 allowZip64=True) as archive:
                for name, array in items:
                    x = np.asarray(array)
                    hard(re.fullmatch(r'[A-Za-z0-9_]+', name) is not None,
                         f'Unsafe prediction member: {name}')
                    hard(x.dtype == np.uint8 and x.shape[-2:] == IMAGE_SHAPE,
                         f'Invalid prediction dtype/shape for {name}: {x.shape}')
                    hard(np.all(x <= 2), f'Prediction class out of range: {name}')
                    with archive.open(name + '.npy', 'w', force_zip64=True) as f:
                        np.lib.format.write_array(f, x, allow_pickle=False)
            raw.flush()
            os.fsync(raw.fileno())
        hard(not path.exists(), 'Prediction archive appeared concurrently')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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


@torch.inference_mode()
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


def model_info():
    sources = OrderedDict()
    for arm in S_ARMS:
        for seed in SEEDS:
            sources[f'{arm}_s{seed}'] = f'04_runs/EAG_S_{arm}_s{seed}/best.pt'
    sources['pilot_B0'] = '04_runs/EAG_S05_B0_seed42/best.pt'
    sources['pilot_M1'] = '04_runs/EAG_M_M1_seed42/best.pt'
    return sources


def load_model(label, relative):
    ck = torch.load(rpath(relative), map_location='cpu', weights_only=False)
    hard(isinstance(ck, dict) and 'model' in ck, f'Invalid checkpoint: {label}')
    if label.startswith('S-'):
        arm, seed_txt = label.rsplit('_s', 1)
        hard(ck.get('arm') == arm and int(ck.get('seed', -1)) == int(seed_txt),
             f'Model arm/seed mismatch: {label}')
    elif label == 'pilot_B0':
        hard(int(ck.get('seed', -1)) == 42 and int(ck.get('best_epoch', -1)) == 136,
             'Frozen pilot B0 identity invalid')
    else:
        hard(ck.get('arm') == 'M1' and int(ck.get('seed', -1)) == 42,
             'Frozen pilot M1 identity invalid')
    model = FCUNet()
    model.load_state_dict(ck['model'], strict=True)
    del ck
    return model.cuda().eval()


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


def fp_areas(truth, pred):
    pixel = -RADIUS+(np.arange(256)+.5)*(2*RADIUS/256)
    yy, xx = np.meshgrid(-pixel, pixel, indexing='ij')
    inside = np.hypot(xx, yy) <= RADIUS
    return (int(((pred==1)&(truth!=1)&inside).sum()),
            int(((pred==2)&(truth!=2)&inside).sum()))


def verify_nonsealed():
    hashes = {}
    expected = dict(SOURCE_SHAS)
    expected[TRAIN_REL + '/ref.mat'] = '105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8'
    for rel, fixed in expected.items():
        p = rpath(rel)
        hard(p.is_file(), f'Missing frozen input: {rel}')
        got = digest(p)
        hard(got == fixed, f'Frozen SHA256 mismatch: {rel}; got {got}')
        hashes[rel] = got
    additional = [S_PROVENANCE_REL, VENDOR_REL+'/KTCFwd.py',
                  VENDOR_REL+'/KTCMeshing.py',
                  VENDOR_REL+'/KTCRegularization.py', VENDOR_REL+'/KTCAux.py']
    additional += [TRAIN_REL+f'/data{i}.mat' for i in range(1,5)]
    additional += [f'04_runs/EAG_S_{arm}_s{seed}/best.pt'
                   for arm in S_ARMS for seed in SEEDS]
    additional += [f'04_runs/EAG_S_{arm}_s{seed}/status.json'
                   for arm in S_ARMS for seed in SEEDS]
    additional += ['04_runs/EAG_M_M1_seed42/status.json',
                   '04_runs/EAG_S05_B0_seed42/status.json']
    for rel in additional:
        p = rpath(rel)
        hard(p.is_file(), f'Missing required input: {rel}')
        hashes[rel] = digest(p)
    prov = json.loads(rpath(S_PROVENANCE_REL).read_text('utf-8'))
    hard(prov.get('status')=='COMPLETE' and
         prov.get('sealed_test_performed') is False and
         prov.get('output_sha256',{}).get('r1_frozen_params_S.json') ==
         hashes[S_R1_REL] and
         prov.get('output_sha256',{}).get('sim_moments_V2.npz') ==
         hashes[S_MOMENTS_REL], 'Phase S source provenance invalid')
    for arm in S_ARMS:
        for seed in SEEDS:
            rel = f'04_runs/EAG_S_{arm}_s{seed}'
            state = json.loads(rpath(rel+'/status.json').read_text('utf-8'))
            hard(state.get('status') == 'ST_HARD_PASS' and
                 int(state.get('seed',-1)) == seed and state.get('arm') == arm and
                 int(state.get('epochs_completed',-1)) == 40 and
                 float(state['best_val_mean_ktc']) >= 0.65 and
                 state.get('test_split_evaluated') is False and
                 state.get('best_checkpoint_sha256') == hashes[rel+'/best.pt'],
                 f'Phase S training checkpoint incomplete: {arm} {seed}')
    pilot = json.loads(rpath('04_runs/EAG_M_M1_seed42/status.json').read_text('utf-8'))
    hard(pilot.get('status')=='MT_HARD_PASS' and
         pilot.get('best_checkpoint_sha256') ==
         hashes['04_runs/EAG_M_M1_seed42/best.pt'], 'Pilot M1 frozen status mismatch')
    d2 = json.loads(rpath(D2_R1_REL).read_text('utf-8'))
    hard('B0' in d2 and all(k in d2['B0'] for k in ('a','b')),
         'Pilot B0 frozen R1 structure invalid')
    print('G4P_NONSEALED_INPUT_SHA256_PASS', flush=True)
    return hashes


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


def v1_train_moments():
    with rpath(SIM_REL+'/split.csv').open('r',encoding='utf-8-sig',newline='') as f:
        entries = list(csv.DictReader(f))
    hard(len(entries)==6000, 'V1 split count invalid')
    ids = sorted(int(row['id']) for row in entries if row['split']=='train')
    hard(len(ids)==4800 and len(set(ids))==4800,'V1 training split count invalid')
    x = np.empty((4800,N),np.float64)
    input_hashes=[]
    first_ref=None
    for j,sid in enumerate(ids):
        rel = f'{SIM_REL}/sample_{sid:06d}.mat'
        path = rpath(rel)
        hard(path.is_file(),f'Missing V1 training MAT {sid}')
        input_hashes.append({'sample_id':sid,'sha256':digest(path)})
        d=loadmat(path,variable_names=('U','Uref'))
        ref=v2356(d['Uref'],f'V1 sample {sid} reference')
        if first_ref is None:
            first_ref=ref.copy()
        else:
            hard(np.array_equal(ref,first_ref),'V1 Uref changed across train')
        x[j]=norm_p1(d['U'],ref)
        if (j+1)%400==0:
            print(f'G4P_STAGE0_V1_MOMENTS={j+1}/4800',flush=True)
    mu=x.mean(0)
    sd=x.std(0,ddof=0)
    hard(np.isfinite(mu).all() and np.isfinite(sd).all() and
         np.all(sd>max(1e-15,1e-12*sd.max())), 'V1 simulation moments invalid')
    return mu,sd,input_hashes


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


def pilot_m1_freeze(original, v1mu, v1sd, pilot_b0):
    z=np.stack([(original[p]-v1mu)/v1sd for p in range(1,5)])
    hard(np.isfinite(z).all(), 'Pilot M1 R1 development z invalid')
    a,b=float(z.mean()),float(z.std(ddof=0))
    hard(math.isfinite(a) and math.isfinite(b) and b>1e-12,
         'Pilot M1 R1 invalid')
    # Pilot B0 and M1 use the same 2356 channels and same all-four-dev fit.
    hard(abs(a-pilot_b0['a'])<1e-9 and abs(b-pilot_b0['b'])<1e-9,
         'Pilot B0 frozen R1 mismatch with independently recomputed V1 moments')
    rec={'a':a,'b':b,'channels':N,'source':'all four development phantoms',
         'simulation':'SIM_KTC32_V1 train 4800, ddof=0',
         'clip':[-8,8], 'same_rule_as_D2':True,
         'sealed_test_accessed':False}
    dump_json(OUT/'r1_pilot_M1.json',rec)
    return rec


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


def sealed_hash_stage(manifest, manifest_sha):
    primary,truth,full=sealed_names()
    checked={}
    for name in primary+truth:
        hard(name in manifest,f'Required sealed file absent in SHA manifest: {name}')
        rel=KTC_REL+'/'+name
        p=rpath(rel,sealed=True)
        hard(p.is_file(),f'Required sealed file missing: {rel}')
        got=digest(p)  # Raw-byte hashing only. GT MAT content is not parsed here.
        hard(got==manifest[name],f'SEALED SHA mismatch: {name}')
        checked[name]=got
    full_present=[]
    for name in full:
        rel=KTC_REL+'/'+name
        p=rpath(rel,sealed=True)
        if not p.is_file():
            full_present.append(False)
            continue
        hard(name in manifest,f'Full-data file missing from SHA manifest: {name}')
        got=digest(p)
        hard(got==manifest[name],f'FULL SEALED SHA mismatch: {name}')
        checked[name]=got
        full_present.append(True)
    hard(len(checked)>=49,'Expected 28 released measurements and 21 truths')
    state={'manifest_sha256':manifest_sha,'entries_checked':len(checked),
           'sealed_file_sha256':checked,'raw_sha_only_for_ground_truth':True,
           'full_data_files_present':int(sum(full_present)),
           'full_data_files_expected':28,
           'full_data_complete':all(full_present)}
    dump_json(OUT/'sealed_inputs_lock.json',state)
    print(f'G4P_SEALED_SHA256_PASS={len(checked)}',flush=True)
    return state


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


def stage0(hashes):
    inj,mpat,original=train_inputs()
    oncur=oncurrent(inj,mpat)
    masks=fixed_masks(inj,mpat)
    canonical=canonical_masks(inj,mpat)
    r1_values,pilot_b0=r1_frozen()
    v1mu,v1sd,samples=v1_train_moments()
    dump_csv(OUT/'v1_train_sha256.csv',samples)
    hashes['V1_train_4800_digest_csv']=digest(OUT/'v1_train_sha256.csv')
    pilot_m1=pilot_m1_freeze(original,v1mu,v1sd,pilot_b0)
    hashes['r1_pilot_M1.json']=digest(OUT/'r1_pilot_M1.json')
    r1_values['pilot_B0']={'a':pilot_b0['a'],'b':pilot_b0['b'],
                            'mu':v1mu,'sd':v1sd}
    r1_values['pilot_M1']={'a':pilot_m1['a'],'b':pilot_m1['b'],
                            'mu':v1mu,'sd':v1sd}
    # Preregistered lock is committed BEFORE opening any sealed file bytes.
    lock={'status':'LOCKED_BEFORE_SEALED_ACCESS',
          'created_utc':utc(),'script_sha256':digest(Path(__file__)),
          'prereg_sha256':hashes[PREREG_REL],
          'amendment_sha256':hashes[AMENDMENT_REL],
          'nonsealed_sha256':hashes,
          'models_sha256':{mid:hashes[rel] for mid,rel in model_info().items()},
          'r1_files_sha256':{rel:hashes[rel] for rel in
                              (S_R1_REL,S_MOMENTS_REL,D2_R1_REL)},
          'pilot_m1_r1_sha256':hashes['r1_pilot_M1.json'],
          'candidate':'S-CA','seed_policy':'score mean of 3 fixed seeds',
          'success_rule':'S-CA mean21 >= classical mean21 - 0.05',
          'stage1_no_ground_truth':True}
    dump_json(OUT/'prereg_lock.json',lock)
    print('G4P_PREREG_LOCK_SHA256='+digest(OUT/'prereg_lock.json'),flush=True)
    print('G4P_STAGE0_NONSEALED_LOCKED',flush=True)
    return inj,mpat,oncur,masks,canonical,r1_values


def verify_archive_names(path,expected):
    with zipfile.ZipFile(path,'r') as z:
        names=z.namelist()
        hard(len(names)==len(expected) and set(names)=={s+'.npy' for s in expected},
             f'Prediction NPZ names mismatch: {path.name}')
        hard(z.testzip() is None,f'Prediction ZIP CRC invalid: {path.name}')


def stage1_prediction(inj,mpat,oncur,levels,infos,r1,seal):
    hard(torch.cuda.is_available(),'CUDA unavailable for preregistered sealed inference')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    vendor=load_vendor()
    scorer_preflight(vendor[3])
    released,refs=released_data(inj,mpat,levels)
    full_ok,full,full_refs=full_data_check(inj,mpat,levels,released,refs,
                                         seal['full_data_complete'])
    scope=[(L,i) for L in range(1,8) for i in range(1,4)] if full_ok else [(1,i) for i in range(1,4)]
    stage_meta={'full_ok':full_ok,'arbitrary_scope':[[L,i] for L,i in scope],
                'arbitrary_n_phantoms':len(scope),
                'primary_levels_as_released':True,
                'full_tolerance':1e-12,'M121_background':True,
                'sealed_GT_parsed_during_stage1':False}
    dump_json(OUT/'stage1_scope.json',stage_meta)
    classical=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    level_results={}
    for L in range(1,8):
        mask=levels[L]
        vals=[released[(L,i)] for i in range(1,4)]
        classical_predictions=classical.predict_many(refs[L],vals,mask)
        for i in range(1,4):
            key=f'L{L}_P{i}'
            level_results[key]=np.zeros((len(LEVEL_IDS),*IMAGE_SHAPE),np.uint8)
            level_results[key][len(LEVEL_IDS)-1]=classical_predictions[i-1]
        print(f'G4P_CLASSICAL_LEVEL_L{L}=3/3',flush=True)
    model_paths=model_info()
    for mid,rel in model_paths.items():
        model=load_model(mid,rel)
        model_index=MODEL_IDS.index(mid)
        arm=mid.rsplit('_s',1)[0] if mid.startswith('S-') else mid
        for L in range(1,8):
            for i in range(1,4):
                mask=levels[L] & ((~oncur) if arm=='S-T' else np.ones(N,bool))
                pred=(infer32(model,r1_signal(released[(L,i)],refs[L],mask,arm,r1),mask)
                      if mask.any() else np.zeros(IMAGE_SHAPE,np.uint8))
                level_results[f'L{L}_P{i}'][model_index]=pred
            print(f'G4P_LEVEL_PREDICTIONS={mid}:L{L}:3/3',flush=True)
        del model
        torch.cuda.empty_cache()
    level_names=list(level_results)
    zip_predictions(OUT/'predictions_levels.npz',
                    ((key,level_results[key]) for key in level_names),compress=True)
    print('G4P_LEVEL_PREDICTIONS_SHA256='+digest(OUT/'predictions_levels.npz'),flush=True)
    del level_results

    # Classical arbitrary-mask reconstruction is restricted to 3 L1 phantoms.
    l1_classical=np.zeros((3,len(infos),*IMAGE_SHAPE),dtype=np.uint8)
    w1=classical.weights(refs[1])
    for j,maskinfo in enumerate(infos):
        out=classical.predict_many(refs[1],
                                   [released[(1,i)] for i in range(1,4)],
                                   maskinfo['mask'],weights=w1)
        for i in range(3):
            l1_classical[i,j]=out[i]
        if (j+1)%24==0 or j+1==168:
            print(f'G4P_CLASSICAL_MASKS={j+1}/168',flush=True)
    del classical

    # Save each phantom independently into a streaming ZIP archive. Each
    # phantom buffer is about 121 MiB, avoiding a >2.5 GiB in-memory tensor.
    mask_path=OUT/'predictions_masks.npz'
    pending=mask_path.with_name(mask_path.name+'.pending')
    hard(not mask_path.exists() and not pending.exists(),
         'Mask prediction output already exists')
    mask_names=[]
    try:
        with pending.open('xb') as raw:
            with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=3,allowZip64=True) as z:
                for L,i in scope:
                    key=f'L{L}_P{i}'
                    mask_names.append(key)
                    data=full[(L,i)] if full_ok else released[(L,i)]
                    ref=refs[L]  # Amendment: always this level's Uelref.
                    predictions=np.zeros((len(MODEL_IDS),len(infos),*IMAGE_SHAPE),
                                         dtype=np.uint8)
                    for model_index,(mid,rel) in enumerate(model_paths.items()):
                        model=load_model(mid,rel)
                        arm=mid.rsplit('_s',1)[0] if mid.startswith('S-') else mid
                        for j,item in enumerate(infos):
                            mask=item['mask'] & ((~oncur) if arm=='S-T' else np.ones(N,bool))
                            if mask.any():
                                signal=r1_signal(data,ref,mask,arm,r1)
                                predictions[model_index,j]=infer32(model,signal,mask)
                            else:
                                hard(item['mask_id']=='M121' or
                                     (arm=='S-T' and mask.sum()==0),
                                     'Unexpected zero-measurement mask')
                        del model
                        torch.cuda.empty_cache()
                        print(f'G4P_MASK_PREDICTIONS={key}:{mid}:{len(infos)}/168',
                              flush=True)
                    hard(np.all(predictions<=2),'Invalid mask prediction labels')
                    with z.open(key+'.npy','w',force_zip64=True) as member:
                        np.lib.format.write_array(member,predictions,allow_pickle=False)
                    if L==1:
                        ckey=f'CLASSICAL_L1_P{i}'
                        mask_names.append(ckey)
                        with z.open(ckey+'.npy','w',force_zip64=True) as member:
                            np.lib.format.write_array(member,l1_classical[i-1],allow_pickle=False)
                    print(f'G4P_MASK_PHANTOM_ARCHIVED={key}',flush=True)
                    del predictions
            raw.flush()
            os.fsync(raw.fileno())
        hard(not mask_path.exists(),'Mask prediction output appeared concurrently')
        os.replace(pending,mask_path)
    finally:
        pending.unlink(missing_ok=True)
    del l1_classical
    locks={'status':'PREDICTIONS_LOCKED',
           'created_utc':utc(),
           'prereg_lock_sha256':digest(OUT/'prereg_lock.json'),
           'sealed_inputs_lock_sha256':digest(OUT/'sealed_inputs_lock.json'),
           'stage1_scope_sha256':digest(OUT/'stage1_scope.json'),
           'predictions_levels_sha256':digest(OUT/'predictions_levels.npz'),
           'predictions_masks_sha256':digest(OUT/'predictions_masks.npz'),
           'model_order':list(MODEL_IDS),
           'level_order':list(LEVEL_IDS),
           'level_archive_members':level_names,
           'mask_archive_members':mask_names,
           'mask_ids':[entry['mask_id'] for entry in infos],
           'full_ok':full_ok, 'arbitrary_scope':stage_meta['arbitrary_scope'],
           'ground_truth_loaded':False,'score_computed':False}
    dump_json(OUT/'predictions_lock.json',locks)
    print('G4P_PREDICTIONS_LOCKED',flush=True)
    print('G4P_PREDICTIONS_LOCK_SHA256='+digest(OUT/'predictions_lock.json'),flush=True)
    return locks


def verify_locks(hashes,verified_sealed):
    lockpath=OUT/'predictions_lock.json'
    hard(lockpath.is_file(),'--score-only requires predictions_lock.json')
    lock=json.loads(lockpath.read_text('utf-8'))
    hard(lock.get('status')=='PREDICTIONS_LOCKED' and
         lock.get('ground_truth_loaded') is False and
         lock.get('score_computed') is False and
         lock.get('level_order')==list(LEVEL_IDS) and
         lock.get('model_order')==list(MODEL_IDS),
         'Prediction lock metadata invalid')
    prereg=json.loads((OUT/'prereg_lock.json').read_text('utf-8'))
    # The initial run also locked the newly created V1 sample digest file and
    # pilot-M1 R1 file. Rehash them on score-only rather than recomputing fits.
    for k,rel in [('V1_train_4800_digest_csv','v1_train_sha256.csv'),
                  ('r1_pilot_M1.json','r1_pilot_M1.json')]:
        file=OUT/rel
        hard(file.is_file(),f'Missing Stage0 frozen input: {rel}')
        hashes[k]=digest(file)
    # Each of the 4800 V1 MAT files must still match the frozen Stage0 manifest.
    with (OUT/'v1_train_sha256.csv').open('r',encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    hard(len(rows)==4800 and len({int(r['sample_id']) for r in rows})==4800,
         'Frozen V1 train SHA manifest incomplete')
    for r in rows:
        sid=int(r['sample_id'])
        hard(digest(rpath(f'{SIM_REL}/sample_{sid:06d}.mat'))==r['sha256'],
             f'V1 train MAT changed after prediction lock: {sid}')
    hard(prereg.get('script_sha256')==digest(Path(__file__)) and
         prereg.get('nonsealed_sha256')==hashes,
         'Pre-sealed source/input lock mismatch')
    sealed=json.loads((OUT/'sealed_inputs_lock.json').read_text('utf-8'))
    hard(sealed==verified_sealed,'Sealed-file SHA inputs changed after lock')
    for name,field in [('prereg_lock.json','prereg_lock_sha256'),
                       ('sealed_inputs_lock.json','sealed_inputs_lock_sha256'),
                       ('stage1_scope.json','stage1_scope_sha256'),
                       ('predictions_levels.npz','predictions_levels_sha256'),
                       ('predictions_masks.npz','predictions_masks_sha256')]:
        p=OUT/name
        hard(p.is_file() and digest(p)==lock[field],f'Prediction lock SHA mismatch: {name}')
    verify_archive_names(OUT/'predictions_levels.npz',lock['level_archive_members'])
    verify_archive_names(OUT/'predictions_masks.npz',lock['mask_archive_members'])
    hard(len(lock['level_archive_members'])==21 and
         len(lock['mask_ids'])==168 and
         len(lock['arbitrary_scope'])==(21 if lock['full_ok'] else 3),
         'Prediction-lock coverage inconsistent')
    print('G4P_LOCK_REVERIFICATION_PASS',flush=True)
    return lock


def score_level_predictions(lock,scorer):
    engine=FastKTC()
    output=[]
    truth_by_key={}
    with np.load(OUT/'predictions_levels.npz',allow_pickle=False) as z:
        for L in range(1,8):
            for i in range(1,4):
                key=f'L{L}_P{i}'
                # This is the FIRST parsing/access of any ground-truth MAT.
                gt_mat=sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{i}_true.mat',
                                  ('truth',))
                truth=label_image(gt_mat['truth'],f'{key} truth')
                truth_by_key[key]=truth
                predicted=np.asarray(z[key])
                hard(predicted.shape==(len(LEVEL_IDS),*IMAGE_SHAPE) and
                     predicted.dtype==np.uint8 and np.all(predicted<=2),
                     f'Locked level prediction invalid: {key}')
                cache=engine.truth_cache(truth)
                for j,model in enumerate(LEVEL_IDS):
                    pred=predicted[j]
                    score=engine.score(pred,cache)
                    fp1,fp2=fp_areas(truth,pred)
                    seed=int(model.rsplit('_s',1)[1]) if model.startswith('S-') else None
                    arm=model.rsplit('_s',1)[0] if model.startswith('S-') else model
                    output.append({'level':L,'phantom':i,'key':key,'model':model,
                                   'arm':arm,'seed':seed,
                                   'official_ktc_score':score,
                                   'fp_class1_area_px':fp1,
                                   'fp_class2_area_px':fp2})
            print(f'G4P_LEVEL_SCORED_L{L}=3/3',flush=True)
    hard(len(output)==21*len(LEVEL_IDS),'Level scored coverage invalid')
    return pd.DataFrame(output),truth_by_key


def score_mask_predictions(lock,truths,infos):
    engine=FastKTC()
    frames=[]
    mask_ids=lock['mask_ids']
    mask_lookup={item['mask_id']:item for item in infos}
    hard(mask_ids==[v['mask_id'] for v in infos],
         'Mask ordering differs from preregistered canonical masks')
    with np.load(OUT/'predictions_masks.npz',allow_pickle=False) as z:
        for L,i in lock['arbitrary_scope']:
            key=f'L{L}_P{i}'
            block=np.asarray(z[key])
            hard(block.shape==(len(MODEL_IDS),168,*IMAGE_SHAPE) and
                 block.dtype==np.uint8 and np.all(block<=2),
                 f'Locked arbitrary prediction shape invalid: {key}')
            gt=truths[key]
            cache=engine.truth_cache(gt)
            rows=[]
            for j,model in enumerate(MODEL_IDS):
                arm=model.rsplit('_s',1)[0] if model.startswith('S-') else model
                seed=int(model.rsplit('_s',1)[1]) if model.startswith('S-') else None
                for k,mid in enumerate(mask_ids):
                    mask=mask_lookup[mid]
                    score=engine.score(block[j,k],cache)
                    fp1,fp2=fp_areas(gt,block[j,k])
                    rows.append({'level':L,'phantom':i,'key':key,'model':model,
                                 'arm':arm,'seed':seed,'mask_id':mid,
                                 'family':mask['family'],'k':mask['k'],
                                 'N_valid':mask['N_valid'],
                                 'official_ktc_score':score,
                                 'fp_class1_area_px':fp1,
                                 'fp_class2_area_px':fp2})
            if L==1:
                ck=f'CLASSICAL_L1_P{i}'
                cl=np.asarray(z[ck])
                hard(cl.shape==(168,*IMAGE_SHAPE) and cl.dtype==np.uint8 and
                     np.all(cl<=2),'Classical level1 mask predictions invalid')
                for j,mid in enumerate(mask_ids):
                    m=mask_lookup[mid]
                    score=engine.score(cl[j],cache)
                    fp1,fp2=fp_areas(gt,cl[j])
                    rows.append({'level':L,'phantom':i,'key':key,
                                 'model':'classical','arm':'classical','seed':None,
                                 'mask_id':mid,'family':m['family'],'k':m['k'],
                                 'N_valid':m['N_valid'],'official_ktc_score':score,
                                 'fp_class1_area_px':fp1,'fp_class2_area_px':fp2})
            frames.extend(rows)
            print(f'G4P_MASK_SCORED={key}:{len(rows)}',flush=True)
            del block
    expected=len(lock['arbitrary_scope'])*168*len(MODEL_IDS)+3*168
    hard(len(frames)==expected, 'Arbitrary mask scoring count incorrect')
    return pd.DataFrame(frames)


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


def paired_stats(frame):
    wide=frame.pivot(index=['level','phantom'],columns='arm',values='official_ktc_score')
    hard(len(wide)==21 and wide.notna().all().all(),'Primary paired matrix incomplete')
    result=[]
    for comparator in ('classical','S-B'):
        x=(wide['S-CA']-wide[comparator]).to_numpy(float)
        rng=np.random.default_rng(0)
        indices=rng.integers(0,len(x),size=(10000,len(x)))
        boot=x[indices].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        if np.all(x==0):
            p=1.0
            w=0.0
        else:
            test=stats.wilcoxon(x,zero_method='wilcox',alternative='two-sided',
                                method='auto')
            p,w=float(test.pvalue),float(test.statistic)
        result.append({'contrast':f'S-CA minus {comparator}',
                       'mean_difference':float(x.mean()),
                       'bootstrap_CI95_low':float(lo),
                       'bootstrap_CI95_high':float(hi),
                       'bootstrap_resamples':10000,'bootstrap_seed':0,
                       'wilcoxon_statistic':w,'wilcoxon_p_descriptive':p,
                       'n_paired_phantoms':21})
    return pd.DataFrame(result)


def aggregate_masks(mask_scores):
    # First average the 3 seeds at each phantom-mask, without seed selection.
    group_cols=['level','phantom','mask_id','family','k','N_valid','arm']
    frames=[]
    for _,group in mask_scores.groupby(group_cols,dropna=False):
        arm=str(group.arm.iloc[0])
        if arm in S_ARMS:
            hard(len(group)==3 and set(group.seed.astype(int))==set(SEEDS),
                 'Incomplete mask triplet across S seeds')
        else:
            hard(len(group)==1,'Pilot/classical mask group is not singleton')
        row={k:group[k].iloc[0] for k in group_cols}
        row['official_ktc_score']=float(group.official_ktc_score.mean())
        frames.append(row)
    pooled=pd.DataFrame(frames)
    summary=[]
    for arm,df in pooled.groupby('arm'):
        for label,families in [('overall',None),('seen_C_R',('C','R')),
                               ('unseen_D_P',('D','P'))]:
            subset=df if families is None else df[df.family.isin(families)]
            summary.append({'arm':arm,'slice':label,'k':'all',
                            'n_phantom_masks':len(subset),
                            'mean_ktc':float(subset.official_ktc_score.mean())})
        for k,sub in df.groupby('k'):
            summary.append({'arm':arm,'slice':'by_k','k':int(k),
                            'n_phantom_masks':len(sub),
                            'mean_ktc':float(sub.official_ktc_score.mean())})
    return pooled,pd.DataFrame(summary)


def fig_levels(frame):
    fig,ax=plt.subplots(figsize=(11,5))
    for arm in ('S-CA','S-B','S-T','pilot_B0','pilot_M1','classical'):
        df=frame[frame.arm.eq(arm)].groupby('level').official_ktc_score.mean()
        ax.plot(df.index,df.values,marker='o',label=arm)
    ax.set(xlabel='KTC2023 released difficulty level',
           ylabel='Official KTC score (mean of 3 phantoms)',
           title='G4\' one-shot sealed test (21 phantoms)')
    ax.set_xticks(range(1,8))
    ax.grid(alpha=.2)
    ax.legend(ncol=3)
    fig.tight_layout()
    save_figure(fig,OUT/'fig_levels.png')


def fig_gallery(truths):
    # One 300 dpi image containing all 21 phantoms and 4 columns as specified.
    fig,axes=plt.subplots(21,4,figsize=(10,42),squeeze=False)
    cmap=ListedColormap(['#f1f1f1','#d95f02','#1b9e77'])
    with np.load(OUT/'predictions_levels.npz',allow_pickle=False) as z:
        for row,(L,i) in enumerate((L,i) for L in range(1,8) for i in range(1,4)):
            key=f'L{L}_P{i}'
            data=np.asarray(z[key])
            imgs=[truths[key],data[MODEL_IDS.index('S-CA_s42')],
                  data[MODEL_IDS.index('S-B_s42')],data[LEVEL_IDS.index('classical')]]
            for j,(ax,img) in enumerate(zip(axes[row],imgs)):
                ax.imshow(img,cmap=cmap,vmin=0,vmax=2,interpolation='nearest')
                ax.set_axis_off()
                if row==0:
                    ax.set_title(('Ground truth','S-CA seed42','S-B seed42','Classical')[j],
                                 fontsize=10)
                if j==0:
                    ax.text(-.10,.5,f'L{L} P{i}',transform=ax.transAxes,
                            va='center',ha='right',fontsize=8)
    fig.suptitle('G4\' sealed evaluation: fixed predictions vs ground truth',y=.998)
    fig.subplots_adjust(wspace=.05,hspace=.16,left=.10,right=.99,top=.985,bottom=.005)
    save_figure(fig,OUT/'fig_gallery.png')


def mk_table(headers,rows):
    return ('| '+' | '.join(headers)+' |\n'+
            '| '+' | '.join(['---']*len(headers))+' |\n'+
            '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows))


def report_text(lock,summary,levels,paired,mask_summary,level_means):
    f=lambda x:f'{float(x):.6f}'
    per_arm=summary['primary_mean21']
    lines=['# G4\' one-shot sealed test: 21 KTC2023 evaluation phantoms','',
           '## 1. Preregistered design and integrity','',
           f"- Candidate: **S-CA**, 3 seeds {list(SEEDS)}; mean of seed scores, no ensemble or seed selection.",
           '- Primary measurements: EvaluationData as released at each level, with physical removal of electrodes 1..2(L-1).',
           '- Frozen R1 parameters, simulation moments and all 11 neural checkpoints verified before sealed access.',
           '- Input .mat SHA256 verified against KTC2023 SHA256_MANIFEST.txt before content was read.',
           '- No ground truth was parsed until predictions_levels.npz and predictions_masks.npz were hashed and predictions_lock.json committed.',
           f"- Prereg SHA256: `{SOURCE_SHAS[PREREG_REL]}`.",
           f"- Amendment SHA256: `{SOURCE_SHAS[AMENDMENT_REL]}`.",
           f"- Prereg lock SHA256: `{lock['prereg_lock_sha256']}`.",
           f"- Sealed inputs lock SHA256: `{lock['sealed_inputs_lock_sha256']}`.",
           f"- Predictions (levels) SHA256: `{lock['predictions_levels_sha256']}`.",
           f"- Predictions (masks) SHA256: `{lock['predictions_masks_sha256']}`.",
           '', '## 2. Primary endpoint: 21-phatom official KTC mean','',
           'Success is S-CA >= classical - 0.05; strong success is S-CA >= classical.',
           mk_table(['Configuration','Mean KTC'],
                    [[arm,f(per_arm[arm])] for arm in
                     ('S-CA','classical','S-B','S-T','pilot_B0','pilot_M1')]),
           '',f"- Primary score S-CA: **{f(per_arm['S-CA'])}**.",
           f"- Classical score: **{f(per_arm['classical'])}**.",
           f"- Allowed lower bound: **{f(per_arm['classical']-.05)}**.",
           f"- Primary decision: **{'PASS' if summary['primary_pass'] else 'FAIL'}**.",
           f"- Strong success: **{summary['strong_success']}**.",
           '', '## 3. Secondary: per-level and challenge-style sums','',
           'Challenge-style sums are the sum of 3 phantom scores per level; total is the sum over all 21. They are not external published results.',
           mk_table(['Arm']+[f'L{L}' for L in range(1,8)]+['Sum21'],
                    [[arm]+[f(level_means[(arm,L)]['sum']) for L in range(1,8)]+[f(per_arm[arm]*21)]
                     for arm in ('S-CA','S-B','S-T','classical','pilot_B0','pilot_M1')]),
           '', '## 4. Paired differences (21 phantoms; descriptive)','',
           'Bootstrap: 10,000 paired-phantom resamples, seed 0. Wilcoxon two-sided, descriptive only.',
           mk_table(['Comparison','Mean ΔKTC','95% CI lower','95% CI upper','Wilcoxon p'],
                    [[r.contrast,f(r.mean_difference),f(r.bootstrap_CI95_low),
                      f(r.bootstrap_CI95_high),f(r.wilcoxon_p_descriptive)]
                     for r in paired.itertuples(index=False)]),
           '', '## 5. Arbitrary mask battery: 168 unique masks','',
           f"- Full acquisition consistency check: **{lock['full_ok']}**.",
           f"- Mask phantoms in scope: **{len(lock['arbitrary_scope'])}**.",
           '- C/R mask families are training-seen; D/P are unseen.',
           '- Classical arbitrary-mask results are reported for the three level-1 phantoms only.',
           mk_table(['Configuration','Slice','k','Mean KTC','N phantom-mask'],
                    [[r.arm,r.slice,r.k,f(r.mean_ktc),r.n_phantom_masks]
                     for r in mask_summary.itertuples(index=False)]),
           '', '## 6. Descriptive pilot-to-scale comparison','',
           'Pilot B0 and pilot M1 have a single seed. Phase S arms average three seeds.',
           'These contrasts are descriptive; they were not part of the primary G4\' success decision.',
           f"- Scale-up S-B - pilot B0: {f(per_arm['S-B']-per_arm['pilot_B0'])} KTC.",
           f"- Scale-up S-CA - pilot M1: {f(per_arm['S-CA']-per_arm['pilot_M1'])} KTC.",
           '', '## 7. Frozen protocol and interpretation','',
           '- No changes to thresholds, seed inclusion, models, R1 parameters or mask definitions following sealed-data access.',
           '- Failure of the primary endpoint is recorded as a failure and is not followed by another sealed attempt.',
           '- Prior M0b contact-augmentation amplitude deviation (6.78% vs 5% target) remains a limitation.',
           '', 'One-shot sealed test; no tuning after access; Director decides.', '']
    return '\n'.join(lines)


def archive_partial_stage2():
    """Score-only recovery archives incomplete scores; never touches predictions."""
    score_names={
        'levels_per_seed_scores.csv','levels_config_scores.csv',
        'paired_differences.csv','masks_per_seed_scores.csv',
        'masks_config_scores.csv','masks_summary.csv','primary_result.json',
        'fig_levels.png','fig_gallery.png'
    }
    pending_names={name+'.pending' for name in score_names}
    pending_names.update({name+'.pending.png' for name in
                          ('fig_levels.png','fig_gallery.png')})
    pending_names.add('provenance.json.pending')
    remaining=[p for p in OUT.iterdir() if p.is_file() and
               (p.name in score_names or p.name in pending_names)]
    if REPORT.is_file():
        remaining.append(REPORT)
    if REPORT.with_name(REPORT.name+'.pending').is_file():
        remaining.append(REPORT.with_name(REPORT.name+'.pending'))
    if not remaining:
        return
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    destination=OUT/('stage2_interrupted_'+stamp)
    hard(not destination.exists(),'Stage2 interrupted archive target already exists')
    destination.mkdir(exist_ok=False)
    archive={}
    for file in remaining:
        old_hash=digest(file)
        target=destination/file.name
        hard(not target.exists(),'Stage2 recovery archive collision')
        os.replace(file,target)
        hard(digest(target)==old_hash,'Stage2 recovery hash mismatch')
        archive[file.name]=old_hash
    dump_json(destination/'archived_sha256.json',archive)
    print('G4P_SCORE_ONLY_ARCHIVED_PARTIAL_STAGE2='+destination.name,flush=True)


def score_stage(lock):
    hard(lock['status']=='PREDICTIONS_LOCKED','Scoring requires frozen prediction lock')
    vendor=load_vendor()
    scorer_preflight(vendor[3])
    print('G4P_GROUND_TRUTH_ACCESS_AUTHORIZED_AFTER_PREDICTION_LOCK',flush=True)
    level_scores,truths=score_level_predictions(lock,vendor[3])
    level_config=config_score(level_scores)
    pivot=level_config.groupby('arm').official_ktc_score.mean().to_dict()
    hard(set(pivot)==set(('S-CA','S-B','S-T','pilot_B0','pilot_M1','classical')),
         'Primary configuration means incomplete')
    threshold=pivot['classical']-.05
    primary_pass=bool(pivot['S-CA']>=threshold)
    strong=bool(pivot['S-CA']>=pivot['classical'])
    primary={'status':'COMPLETE','candidate':'S-CA','primary_mean21':pivot,
             'threshold':float(threshold),'primary_pass':primary_pass,
             'strong_success':strong,'n_phantoms':21,
             'scoring':'KTCScoring.scoringFunction FFT-equivalent validated against official',
             'seed_aggregation':'mean of 3 separate seed scores',
             'repeated_sealed_predictions':False}
    print(f"G4P_PRIMARY_SCA={pivot['S-CA']:.10f}",flush=True)
    print(f"G4P_PRIMARY_CLASSICAL={pivot['classical']:.10f}",flush=True)
    print(f'G4P_PRIMARY_PASS={primary_pass}',flush=True)
    print(f'G4P_STRONG_SUCCESS={strong}',flush=True)
    paired=paired_stats(level_config)
    inj,mpat,_=train_inputs()  # Development data only; no changes to frozen params.
    infos=canonical_masks(inj,mpat)
    mask_scores=score_mask_predictions(lock,truths,infos)
    mask_config,mask_summary=aggregate_masks(mask_scores)
    level_means={}
    for (arm,L),g in level_config.groupby(['arm','level']):
        hard(len(g)==3,'Challenge-style level has !=3 phantoms')
        level_means[(arm,int(L))]={'mean':float(g.official_ktc_score.mean()),
                                   'sum':float(g.official_ktc_score.sum())}
    dump_csv(OUT/'levels_per_seed_scores.csv',level_scores)
    dump_csv(OUT/'levels_config_scores.csv',level_config)
    dump_csv(OUT/'paired_differences.csv',paired)
    dump_csv(OUT/'masks_per_seed_scores.csv',mask_scores)
    dump_csv(OUT/'masks_config_scores.csv',mask_config)
    dump_csv(OUT/'masks_summary.csv',mask_summary)
    dump_json(OUT/'primary_result.json',primary)
    fig_levels(level_config)
    fig_gallery(truths)
    text=report_text(lock,primary,level_config,paired,mask_summary,level_means)
    atomic_bytes(REPORT,text.encode('utf-8'))
    output_files={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and
                  p.name!='provenance.json'}
    provenance={'status':'COMPLETE','script':SCRIPT_REL,
                'script_sha256':digest(Path(__file__)),
                'prereg_lock_sha256':digest(OUT/'prereg_lock.json'),
                'predictions_lock_sha256':digest(OUT/'predictions_lock.json'),
                'sealed_inputs_lock_sha256':digest(OUT/'sealed_inputs_lock.json'),
                'input_sha256':json.loads((OUT/'prereg_lock.json').read_text('utf-8'))['nonsealed_sha256'],
                'sealed_file_sha256':json.loads((OUT/'sealed_inputs_lock.json').read_text('utf-8'))['sealed_file_sha256'],
                'output_sha256':output_files,
                'report_sha256':digest(REPORT),
                'scoring_ground_truth_after_predictions_lock':True,
                'no_tuning_after_access':True,'one_shot':True,
                'primary':primary,'end_utc':utc()}
    dump_json(OUT/'provenance.json',provenance)
    print('G4P_REPORT_SHA256='+digest(REPORT),flush=True)
    print('G4P_PROVENANCE_SHA256='+digest(OUT/'provenance.json'),flush=True)
    print('G4P_EXECUTION_COMPLETE',flush=True)


def run_preflight():
    hard(not OUT.exists() and not REPORT.exists(),
         'G4P run/report already exists; cannot execute new one-shot test')
    hard(Path(__file__).resolve()==(ROOT/SCRIPT_REL).resolve(),
         'Script must be at 03_scripts/17_g4p_sealed_test.py')
    hashes=verify_nonsealed()
    inj,mpat,_=train_inputs()
    oncurrent(inj,mpat)
    fixed_masks(inj,mpat)
    canonical_masks(inj,mpat)
    r1_frozen()
    manifest,sha=parse_manifest()
    primary,truth,full=sealed_names()
    hard(all(name in manifest for name in primary+truth),
         'Sealed manifest lacks required released files or truth labels')
    # Verify the vendor pipeline and a representative GPU inference before
    # the one-shot directory is created or any sealed file is opened.
    vendor=load_vendor()
    scorer_preflight(vendor[3])
    baseline=Classical(inj,mpat,*vendor[:3],vendor[3],vendor[4])
    raw_ref=loadmat(rpath(TRAIN_REL+'/ref.mat'),variable_names=('Uelref',))
    dev_ref=v2356(raw_ref['Uelref'],'Preflight development ref')
    example=loadmat(rpath(TRAIN_REL+'/data1.mat'),variable_names=('Uel',))
    test_pred=baseline.predict_many(dev_ref,
                                    [v2356(example['Uel'],'Preflight development Uel')],
                                    physical_mask(inj,mpat,[]))[0]
    hard(test_pred.shape==IMAGE_SHAPE and np.isin(test_pred,(0,1,2)).all(),
         'Official classical preflight reconstruction invalid')
    del baseline
    print('G4P_CLASSICAL_PREFLIGHT_PASS',flush=True)
    hard(torch.cuda.is_available(),'CUDA unavailable for one-shot sealed inference')
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    model=load_model('S-CA_s42',model_info()['S-CA_s42'])
    with torch.inference_mode():
        pred=infer32(model,np.zeros(N,np.float64),np.ones(N,bool))
    hard(pred.shape==IMAGE_SHAPE,'Frozen model preflight output invalid')
    del model
    torch.cuda.empty_cache()
    print('G4P_FROZEN_BATCH32_GPU_PREFLIGHT_PASS',flush=True)
    print('G4P_PREFLIGHT_READY_NO_SEALED_ACCESS',flush=True)
    print('G4P_PREREG_SHA256='+hashes[PREREG_REL],flush=True)
    print('G4P_AMENDMENT_SHA256='+hashes[AMENDMENT_REL],flush=True)
    print('G4P_MANIFEST_SHA256='+sha,flush=True)
    print('G4P_NO_FILES_MODIFIED',flush=True)


def main():
    parser=argparse.ArgumentParser(description='G4\' preregistered one-shot sealed evaluator')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--preflight',action='store_true',
                       help='Read/hash non-sealed inputs only, no sealed access, no writes')
    modes.add_argument('--score-only',action='store_true',
                       help='Only permitted restart: verify prediction locks and score')
    args=parser.parse_args()
    if args.preflight:
        run_preflight()
        return
    hard(REPORT.parent.is_dir(),'Required 05_reports directory missing')
    hard(Path(__file__).resolve()==(ROOT/SCRIPT_REL).resolve(),
         'G4P script installation path incorrect')
    if args.score_only:
        hard(OUT.is_dir(),'Cannot score-only without existing G4P run')
        hard(not (OUT/'provenance.json').exists(),
             'G4P provenance exists: completed or failed run cannot be repeated')
        # A report without COMPLETE provenance is an interrupted Stage 2.
        # Its contents will be archived (never overwritten) after lock checks.
        # Frozen check re-hashes every named input, including sealed raw bytes.
        hashes=verify_nonsealed()
        manifest,manifest_sha=parse_manifest()
        primary,truth,full=sealed_names()
        checked={}
        for name in primary+truth+full:
            path=rpath(KTC_REL+'/'+name,sealed=True)
            if path.is_file():
                hard(name in manifest,'Sealed manifest entry disappeared: '+name)
                got=digest(path)
                hard(got==manifest[name],f'Sealed SHA mismatch on recovery: {name}')
                checked[name]=got
        seal=json.loads((OUT/'sealed_inputs_lock.json').read_text('utf-8'))
        hard(seal['sealed_file_sha256']==checked and
             seal['manifest_sha256']==manifest_sha,
             'Sealed file identity differs from first one-shot access')
        lock=verify_locks(hashes,seal)
        archive_partial_stage2()
        print('G4P_SCORE_ONLY_VERIFIED_NO_PREDICTIONS_RECOMPUTED',flush=True)
        score_stage(lock)
        return
    hard(not OUT.exists() and not REPORT.exists(),
         'G4P one-shot run already exists; only --score-only after prediction lock')
    # Assert all non-sealed preconditions BEFORE creation of irreversible run.
    hashes=verify_nonsealed()
    manifest,manifest_sha=parse_manifest()
    primary,truth,full=sealed_names()
    hard(all(name in manifest for name in primary+truth),
         'Required sealed manifest entries missing')
    OUT.mkdir(parents=True,exist_ok=False)
    print('G4P_ONE_SHOT_RUN_CREATED',flush=True)
    inj,mpat,oncur,level_masks,infos,r1=stage0(hashes)
    seal=sealed_hash_stage(manifest,manifest_sha)
    lock=stage1_prediction(inj,mpat,oncur,level_masks,infos,r1,seal)
    # Guard the transition: archives and their metadata must match immutable lock.
    verify_locks(hashes,seal)
    score_stage(lock)


if __name__=='__main__':
    main()
