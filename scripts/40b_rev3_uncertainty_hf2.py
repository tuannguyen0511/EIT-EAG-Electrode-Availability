#!/usr/bin/env python3
"""REV3-D HF1: targeted uncertainty replay; original D outputs remain immutable."""
# HF1 assumption: reproduce C's grouped three-phantom level solve and thread defaults before raw perturbations. Keep D's original uncertainty definitions and random draws. Require C score parity at 0.001; never tune against sealed data. Perturbation calls also include an unperturbed control. Output is a separate uncertainty-only run, not a replacement of D statistics.
# Assumptions: paired config means use each arm's available seeds, SD uses common seeds (ddof=1); uncertainty population SD (ddof=0); mask CIs cluster by phantom; angular_gap is frozen circular lost-run length; repeatability perturbs target frame, holds reference fixed; A2 bias scenarios divide each retained target frame by (1+bias), same for both methods; independent centered empirical MC; CPU official scoring/vendor FEM/MixedLM and CPU-only timing.
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _thread_var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(_thread_var,'4')
import argparse, csv, hashlib, importlib.util, json, math, re, sys, time, types, platform, warnings, random
from collections import OrderedDict
from contextlib import contextmanager
import tempfile, scipy
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri, ndtr
from scipy.io import loadmat
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.signal import fftconvolve
from statsmodels.stats.proportion import proportion_confint
import statsmodels.formula.api as smf
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
RUN_NAME='EAG_REV3_D_uncertainty_HF2'
RUN=ROOT/'04_runs'/RUN_NAME
ANALYSIS_TYPE='post hoc (REV3), no model selection on sealed data'
KTC_REL='01_data_real/REAL03_KTC2023'
TRAIN_REL=KTC_REL+'/Codes_Python/Codes_Python/TrainingData'
VENDOR_REL='03_scripts/ktc_vendor'
BATTERY_REL='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP_REL='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
SEALED_MANIFEST_REL=KTC_REL+'/SHA256_MANIFEST.txt'
S_R1_REL='04_runs/EAG_S_eval/r1_frozen_params_S.json'
S_MOMENTS_REL='04_runs/EAG_S_eval/sim_moments_V2.npz'
D2_R1_REL='04_runs/EAG_D2_eval/r1_frozen_params.json'
N=2356; BATCH=32; BOOTS=10000; SEEDS=(42,43,44); IMAGE_SHAPE=(256,256)
S_ARMS=('S-CA','S-B','S-T'); FAMILIES=('C','D','P','R')
LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
CASES=[f'L{l}_P{p}' for l in range(1,8) for p in range(1,4)]
ARMS=('S-CA','S-B','S-T','GA','GACA','LC','PA','NM','AMP','IMP','classical')
CONTRASTS=[('S-CA','classical'),('GA','S-B'),('GACA','GA'),('GA','S-CA'),('GACA','S-CA'),('NM','S-CA'),('AMP','GA'),('S-CA','LC'),('S-CA','PA'),('S-CA','IMP')]
INPUTS={}; MISSING=[]; TABLES={}; SOURCE_SHA={}
AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)

# Verbatim source: 17_g4p_sealed_test.py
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


SOURCE_SHA['03_scripts/17_g4p_sealed_test.py']='28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa'

# Verbatim source: 34b_rev2_stats_hf2.py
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


SOURCE_SHA['03_scripts/34b_rev2_stats_hf2.py']='9122a67ca4c6341b1b7205343b0eb44c5d52705e9bda0c37d908f87d027a45a5'

# Verbatim source: 16b_s_evaluate.py
def r1_parameters(z_all, p, used):
    other = [q for q in range(1, 5) if q != p]
    stacked = np.stack([z_all[q][used] for q in other])
    a, b = float(stacked.mean()), float(stacked.std(ddof=0))
    hard(np.isfinite([a, b]).all() and b > 1e-12,
         "LOO R1 scale is degenerate")
    return a, b


SOURCE_SHA['03_scripts/16b_s_evaluate.py']='d961818e41a40418e7a14f283eb38b36c6dcdec12b75b58c24c1e72572c8185a'

# Verbatim source: 28_rev_classical_masks.py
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


SOURCE_SHA['03_scripts/28_rev_classical_masks.py']='0d2585c5d19d6a3aaa683c16251cc6fac43163b993283f20cf640f4c32e3bad2'

# New REV3-D orchestration and GPU statistical kernels.
def note(section, reason):
    row={'section':section,'reason':str(reason)}
    if row not in MISSING: MISSING.append(row)
    print('NOT_AVAILABLE',section,reason,flush=True)


def track(p, expected=None):
    p=Path(p).resolve(); hard(p.is_relative_to(ROOT.resolve()),'Input escapes root')
    hard(p.is_file(),'Missing input '+str(p)); rel=p.relative_to(ROOT).as_posix()
    h=digest(p)
    if expected is not None: hard(h==expected,'Input SHA mismatch '+rel)
    if rel in INPUTS: hard(INPUTS[rel]==h,'Input changed '+rel)
    INPUTS[rel]=h
    return p


def read_run(rel):
    p=ROOT/rel
    if not p.is_file(): return None
    prov=p.parent/'provenance.json'
    expected=None
    if prov.is_file():
        obj=json.loads(track(prov).read_text('utf-8'))
        expected=obj.get('output_sha256',{}).get(p.name)
    if expected is None:
        note('provenance',f'No recorded output hash for {rel}; current SHA recorded')
    return track(p,expected)


def table(name,rows):
    TABLES[name]=rows.copy() if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)


def gpu(a,dtype=torch.float64):
    return torch.as_tensor(np.array(a,copy=True),device='cuda',dtype=dtype)


def bootstrap(d):
    d=np.asarray(d,float); hard(d.shape==(21,) and np.isfinite(d).all(),'Expected 21 phantom means')
    rng=np.random.default_rng(42)
    idx=rng.integers(0,21,(BOOTS,21)); t=gpu(d)
    b=t[gpu(idx,torch.long)].mean(1)
    si=np.concatenate([rng.integers(3*l,3*l+3,(BOOTS,3)) for l in range(7)],axis=1)
    sb=t[gpu(si,torch.long)].mean(1)
    hard(np.allclose(b[:16].cpu().numpy(),d[idx[:16]].mean(1),rtol=1e-6,atol=1e-12),'GPU bootstrap')
    hard(np.allclose(sb[:16].cpu().numpy(),d[si[:16]].mean(1),rtol=1e-6,atol=1e-12),'GPU stratified bootstrap')
    point=float(d.mean()); jack=(d.sum()-d)/20
    bc=bca_boot(point,b.cpu().numpy(),jack)
    # BCa scalar bias/acceleration from verbatim source; verify GPU quantiles at identical probabilities.
    z0,acc=bc[2:]; probs=[]
    for alpha in (.025,.975):
        z=z0+ndtri(alpha);probs.append(float(np.clip(ndtr(z0+z/(1-acc*z)),0,1)))
    gb=torch.quantile(b,gpu(probs)).cpu().numpy()
    hard(np.allclose(gb,bc[:2],rtol=1e-6,atol=1e-12),'GPU BCa quantiles')
    pi=torch.quantile(b,gpu([.025,.975])).cpu().numpy()
    st=torch.quantile(sb,gpu([.025,.975])).cpu().numpy()
    hard(np.allclose(pi,np.quantile(b.cpu().numpy(),[.025,.975]),rtol=1e-6,atol=1e-12),'GPU percentile')
    return {'mean':point,'percentile_lo':float(pi[0]),'percentile_hi':float(pi[1]),'bca_lo':float(gb[0]),'bca_hi':float(gb[1]),'stratified_lo':float(st[0]),'stratified_hi':float(st[1]),'stratified_sd':float(sb.std(unbiased=False).item())},sb.cpu().numpy()


def sign_flip(d):
    d=np.asarray(d,float); hard(d.shape==(21,),'Sign-flip unit must be 21 phantoms')
    a=gpu(d); bit=torch.arange(21,device='cuda',dtype=torch.long)
    obs=abs(float(d.sum())); n=2**21; exceed=0
    for i in range(0,n,65536):
        ids=torch.arange(i,min(i+65536,n),device='cuda',dtype=torch.long)
        signs=1-2*((ids[:,None]>>bit)&1)
        vals=(signs*a).sum(1).abs()
        if i==0:
            ref=np.abs((signs[:32].cpu().numpy()*d).sum(1))
            hard(np.allclose(vals[:32].cpu().numpy(),ref,rtol=1e-6,atol=1e-12),'GPU sign flip')
        exceed+=int((vals>=obs-1e-12).sum().item())
    return exceed/n


def rank_rows(a):
    # Average tied ranks, torch float64, including duplicated masks in cluster resamples.
    vals,ix=torch.sort(a,dim=1,stable=True)
    n=a.shape[1]; p=torch.arange(1,n+1,device=a.device,dtype=torch.long).expand_as(ix)
    first=torch.ones_like(vals,dtype=torch.bool); first[:,1:]=vals[:,1:]!=vals[:,:-1]
    last=torch.ones_like(first);last[:,:-1]=first[:,1:]
    lo=torch.cummax(torch.where(first,p,0),dim=1).values
    hi=torch.flip(torch.cummin(torch.flip(torch.where(last,p,n+1),[1]),dim=1).values,[1])
    ranks=torch.empty_like(a);ranks.scatter_(1,ix,(lo+hi).to(a.dtype)/2)
    return ranks


def spearman_gpu(x,y):
    rx=rank_rows(x); ry=rank_rows(y)
    rx-=rx.mean(1,keepdim=True);ry-=ry.mean(1,keepdim=True)
    den=(rx.square().sum(1)*ry.square().sum(1)).sqrt()
    return torch.where(den>0,(rx*ry).sum(1)/den,torch.nan)


def cluster(x,y):
    # x: mask means in sim; y: 21 measured phantoms x same masks.
    m=len(x);hard(y.shape==(21,m),'Cluster alignment')
    rng=np.random.default_rng(42);p=rng.integers(0,21,(BOOTS,21));q=rng.integers(0,m,(BOOTS,m))
    a,b=gpu(x),gpu(y);out=[]
    for i in range(0,BOOTS,256):
        pp=gpu(p[i:i+256],torch.long);qq=gpu(q[i:i+256],torch.long)
        yy=b[pp].mean(1).gather(1,qq);xx=a[qq];r=spearman_gpu(xx,yy)
        if i==0:
            cpu=np.array([stats.spearmanr(x[q[j]],y[p[j]].mean(0)[q[j]]).statistic for j in range(8)])
            hard(np.allclose(r[:8].cpu().numpy(),cpu,rtol=1e-6,atol=1e-12,equal_nan=True),'GPU clustered rank bootstrap')
        out.append(r)
    z=torch.cat(out);z=z[torch.isfinite(z)]
    if not len(z): return None,None,0
    ci=torch.quantile(z,gpu([.025,.975])).cpu().numpy()
    return float(ci[0]),float(ci[1]),len(z)


def selftest():
    d=np.arange(21,dtype=float)/30-.2; ci,_=bootstrap(d)
    hard(abs(ci['mean']-d.mean())<1e-12,'Bootstrap point')
    hard(sign_flip(np.ones(21))==2/2**21,'Exact sign test')
    a=np.array([[1.,1.,4.,3.],[4.,2.,2.,1.]])
    hard(np.allclose(rank_rows(gpu(a)).cpu().numpy(),stats.rankdata(a,axis=1)),'Tie ranks')
    x=np.arange(8,dtype=float); y=np.tile(x,(21,1));lo,hi,n=cluster(x,y)
    hard(abs(lo-1)<1e-12 and abs(hi-1)<1e-12 and n>0,'Cluster identity')
    hard(lost_geometry([32,1,2])==(3,1),'Angular gap')
    print('REV3_D_SELF_TEST_PASS',flush=True)


def score_tables():
    # No fallback to G4P or other historical score tables for REV3-C.
    base=ROOT/'04_runs/EAG_REV3_C_eval'; data={'level':[],'mask':[],'sim':[]}
    if not base.is_dir(): note('REV3-C','run directory missing');return {}
    # Accept explicit per-seed long format only; no aggregate reconstruction.
    for path in sorted(base.rglob('*')):
        if path.suffix.lower() not in ('.csv','.parquet') or not path.is_file():continue
        if any(k in path.stem.lower() for k in ('summary','aggregate','comparison','trace','validation','provenance','checkpoint')): continue
        try:
            df=pd.read_csv(path) if path.suffix.lower()=='.csv' else pd.read_parquet(path)
        except pd.errors.EmptyDataError:
            continue
        def alias(*names): return next((n for n in names if n in df.columns),None)
        sc=alias('official_ktc_score','score_ktc','ktc_score','score','ktc')
        model=alias('model','arm','method'); var=alias('variant','input_variant'); key=alias('key','case','case_id','phantom_key'); mid=alias('mask_id','canonical_mask_id')
        sample=alias('sample_id','sim_id'); seed=alias('seed','training_seed')
        if not (sc and model and var): continue
        f=pd.DataFrame({'model':df[model].astype(str),'variant':df[var].astype(str),'score':pd.to_numeric(df[sc],errors='coerce')})
        f['seed']=pd.to_numeric(df[seed],errors='coerce') if seed else np.nan
        extracted=f.model.str.extract(r'_s(42|43|44)$')[0]
        f['seed']=f.seed.fillna(pd.to_numeric(extracted,errors='coerce'))
        f['arm']=f.model.str.replace(r'_s(42|43|44)$','',regex=True)
        # Prefer explicit arm only if present; do not infer input variants from legacy REF.
        if 'arm' in df: f['arm']=df.arm.astype(str).str.replace(r'_s(42|43|44)$','',regex=True)
        f.loc[f.arm.str.lower().eq('classical'),'arm']='classical'
        f.loc[f.arm.eq('classical'),'seed']=0
        f=f.assign(key=df[key].astype(str) if key else '',mask_id=df[mid].astype(str) if mid else '',sample_id=df[sample].astype(str) if sample else '')
        if not key and {'level','phantom'}.issubset(df.columns):
            f['key']='L'+df.level.astype(str)+'_P'+df.phantom.astype(str)
        f['key']=f.key.str.replace(r'^L([1-7])P([1-3])$',r'L\1_P\2',regex=True)
        scope=alias('scope','split','evaluation')
        if scope:
            ss=df[scope].astype(str).str.lower()
            scopev=np.where(ss.str.contains('sim'),'sim',np.where(ss.str.contains('mask'),'mask',np.where(ss.str.contains('level'),'level','other')))
        else:
            scopev=np.full(len(f),'sim' if sample and mid else 'mask' if mid and (key or {'level','phantom'}.issubset(df.columns)) else 'level' if key or {'level','phantom'}.issubset(df.columns) else 'other')
        f['scope']=scopev
        f=f[f.arm.isin(ARMS)&f.variant.isin(('N0','N1'))&f.seed.isin((0,42,43,44))]
        f=f[f.scope.eq('sim')|f.key.isin(CASES)]
        if f.empty: continue
        read_run(path.relative_to(ROOT).as_posix())
        for scope in data:
            a=f[f.scope.eq(scope)]
            if len(a):data[scope].append(a)
    result={}
    for scope,frames in data.items():
        if not frames: note('REV3-C',f'No explicit per-seed N0/N1 {scope} rows');continue
        a=pd.concat(frames,ignore_index=True); keys=['arm','variant','seed','key']+(['mask_id'] if scope=='mask' else ['sample_id','mask_id'] if scope=='sim' else [])
        hard(np.isfinite(a.score).all(),f'Nonfinite scores: {scope}')
        # Identical duplicates from multiple C exports can be deduplicated; contradictory rows cannot.
        hard(a.groupby(keys,dropna=False).score.agg(lambda x:x.max()-x.min()).le(1e-10).all(),f'Conflicting duplicate C {scope} rows')
        result[scope]=a.drop_duplicates(keys).copy()
        print(f'REV3_D_C_ROWS {scope}={len(result[scope])}',flush=True)
    return result


def descriptors():
    paths=[BATTERY_REL,MAP_REL,'04_runs/EAG_S04_oed/oed_battery_v1.parquet']
    if not all((ROOT/p).is_file() for p in paths):note('descriptors','Frozen battery/mapping/OED missing');return None
    battery=json.loads(track(ROOT/paths[0]).read_text('utf-8'))
    mapping=pd.read_csv(track(ROOT/paths[1])); oed=pd.read_parquet(track(ROOT/paths[2]))
    ids=mapping.canonical_mask_id.drop_duplicates().astype(str).tolist();hard(len(ids)==168,'Canonical masks not 168')
    desc=pd.DataFrame([{'mask_id':str(x['id']),'k':int(x['k']),'N_valid':int(x['N_valid']),'angular_gap':lost_geometry(list(map(int,x['E_off'])))[0]} for x in battery['masks']])
    desc=desc[desc.mask_id.isin(ids)].merge(oed[['id','k','N_valid','OED_D']].rename(columns={'id':'mask_id','k':'k_oed','N_valid':'N_valid_oed'}),on='mask_id',validate='one_to_one')
    hard(len(desc)==168 and (desc.k==desc.k_oed).all() and (desc.N_valid==desc.N_valid_oed).all(),'Descriptor identity')
    hard(np.isfinite(desc.OED_D).all(),'Nonfinite OED_D')
    return desc[['mask_id','k','N_valid','angular_gap','OED_D']].sort_values('mask_id')


def grid(frame,arm,variant,scope,mask_ids):
    z=frame[(frame.arm==arm)&(frame.variant==variant)]
    if z.empty:return {},[]
    keys=CASES if scope=='level' else pd.MultiIndex.from_product([CASES,mask_ids],names=['key','mask_id'])
    result={}
    for seed,g in z.groupby('seed'):
        v=g.set_index(['key','mask_id'] if scope=='mask' else 'key').score.reindex(keys)
        if len(v)!=len(keys) or v.isna().any():note('coverage',f'{scope} {arm} {variant} s{int(seed)} incomplete; skipped');continue
        result[int(seed)]=v.to_numpy(float).reshape(21,-1)
    return result,sorted(result)


def contrast_tables(data,desc):
    results=[]; config=[]; masks=[]; primary=[]; skill=[]; ni=[]; distributions={}; score_grid={}
    for scope in ('level','mask'):
        if scope not in data:
            for variant in ('N0','N1'):
                for left,right in CONTRASTS: results.append(dict(scope=scope,variant=variant,left=left,right=right,n_seeds_left=0,n_seeds_right=0,status='missing'))
            continue
        mask_ids=[] if scope=='level' else (desc.mask_id.tolist() if desc is not None else sorted(data[scope].mask_id.unique()))
        if scope=='mask' and len(mask_ids)!=168:note('mask coverage',f'{len(mask_ids)} unique masks, expected 168');continue
        for variant in ('N0','N1'):
            for arm in ARMS:
                score_grid[scope,variant,arm]=grid(data[scope],arm,variant,scope,mask_ids)[0]
            for left,right in CONTRASTS:
                A=score_grid[scope,variant,left];B=score_grid[scope,variant,right]
                base={'scope':scope,'variant':variant,'left':left,'right':right,'n_seeds_left':len(A) if left!='classical' else 0,'n_seeds_right':len(B) if right!='classical' else 0}
                if not A or not B:
                    note('contrast',f'{scope} {variant} {left} - {right}: unavailable arm');results.append(dict(base,status='missing'));continue
                if len(A)<3 or (right!='classical' and len(B)<3):note('seed coverage',f'{scope} {variant} {left} - {right}: {len(A)} vs {len(B)} actual entries')
                aa=np.mean(list(A.values()),axis=0);bb=np.mean(list(B.values()),axis=0);delta=aa-bb
                d=delta.mean(1); ci,bs=bootstrap(d)
                common=sorted(set(A)&set(B)) if right!='classical' else sorted(A)
                paired=np.stack([A[s]-B[s if right!='classical' else 0] for s in common]) if common else None
                sd=float(paired.mean((1,2)).std(ddof=1)) if len(common)>1 else None
                conf_sd=paired.std(0,ddof=1) if len(common)>1 else None
                row=dict(base,**ci,n_seeds=len(common),n_phantoms=21,n_masks=len(mask_ids),seed_SD=sd,status='complete' if len(A)==3 and (len(B)==3 or right=='classical') else 'partial',resolution='not available' if sd is None else 'not resolved' if abs(ci['mean'])<2*sd else 'resolved')
                results.append(row)
                for i,case in enumerate(CASES):
                    for j in range(delta.shape[1]):
                        ss=float(conf_sd[i,j]) if conf_sd is not None else None
                        config.append(dict(base,key=case,mask_id=mask_ids[j] if mask_ids else '',n_seeds=len(common),difference=float(delta[i,j]),seed_SD=ss,resolution='not available' if ss is None else 'not resolved' if abs(delta[i,j])<2*ss else 'resolved'))
                if (left,right)==('S-CA','classical'):
                    row=dict(row,sign_flip_p_two_sided=sign_flip(d));primary.append(row)
                    distributions[scope,variant]=(d,bs,paired)
                    for method,arr in ((left,aa),(right,bb)):
                        score=float(arr.mean());skill.append(dict(scope=scope,variant=variant,method=method,n_seeds=len(A) if method==left else 0,score=score,skill=(score-.319)/.681))
                    for margin in (.03,.034,.05,.08):
                        for typ in ('percentile','bca','stratified'):
                            ni.append(dict(scope=scope,variant=variant,n_seeds=len(A),margin=margin,interval=typ,lower=ci[typ+'_lo'],upper=ci[typ+'_hi'],noninferiority=bool(ci[typ+'_lo']>-margin),prespecified_point_estimate_at_005=bool(ci['mean']>=-.05)))
                    if scope=='mask':
                        for j,mid in enumerate(mask_ids):
                            mci,_=bootstrap(delta[:,j]);masks.append(dict(scope=scope,variant=variant,mask_id=mid,n_seeds=len(A),**mci))
    table('paired_contrasts',results);table('per_config_seed_sd',config);table('primary_contrasts',primary);table('primary_per_mask',masks);table('skill_scores',skill);table('interval_noninferiority',ni)
    return distributions,score_grid


def associations(data,desc,grids):
    if desc is None or 'sim' not in data or 'mask' not in data:note('association','Missing C simulation/mask scores or descriptors');return
    ids=desc.mask_id.tolist(); res=[]; ph=[]; partial=[]; mixed=[]
    sim=data['sim']
    for variant in ('N0','N1'):
        for arm in ('S-CA','classical'):
            g=grids.get(('mask',variant,arm),{})
            z=sim[(sim.arm==arm)&(sim.variant==variant)]
            if not g or z.empty:note('association',f'{arm} {variant} missing sim or measured');continue
            vals=[]; simseeds=[]
            for seed,q in z.groupby('seed'):
                v=q.pivot(index='sample_id',columns='mask_id',values='score').reindex(columns=ids)
                if len(v)!=600 or v.isna().any().any():note('association',f'{arm} {variant} seed {seed}: not complete 600x168');continue
                vals.append(v.mean(0).to_numpy(float));simseeds.append(int(seed))
            common=sorted(set(g)&set(simseeds))
            if not common:note('association','No matched seeds '+arm+' '+variant);continue
            x=np.mean([vals[simseeds.index(s)] for s in common],0);y=np.mean([g[s] for s in common],0)
            for k in sorted(desc.k.unique()):
                idx=desc.k.to_numpy()==k; m=int(idx.sum())
                if m<3:note('association',f'k={k} has {m} masks; undefined within-k association');continue
                xx=x[idx]; yy=y[:,idx];rho=float(stats.spearmanr(xx,yy.mean(0)).statistic)
                lo,hi,n=cluster(xx,yy)
                rr=[]
                for i in range(21):
                    v=float(stats.spearmanr(xx,yy[i]).statistic);rr.append(v);ph.append(dict(variant=variant,method=arm,k=int(k),key=CASES[i],rho=v,n_seeds=len(common) if arm!='classical' else 0))
                finite=np.array(rr)[np.isfinite(rr)]; wp=float(stats.wilcoxon(finite).pvalue) if len(finite) and np.any(finite!=0) else None
                res.append(dict(variant=variant,method=arm,k=int(k),n_masks=m,n_phantoms=21,n_seeds=len(common) if arm!='classical' else 0,rho=rho,cluster_lo=lo,cluster_hi=hi,valid_resamples=n,wilcoxon_p=wp,wilcoxon_n=len(finite)))
            use=desc.N_valid.to_numpy()>0
            for incl in (True,False):
                ix=np.ones(len(ids),bool) if incl else use
                try:r=partial_spearman(x[ix],y.mean(0)[ix],desc.k.to_numpy()[ix],desc.N_valid.to_numpy()[ix])
                except RuntimeError: r=None
                partial.append(dict(variant=variant,method=arm,n_seeds=len(common) if arm!='classical' else 0,method_stat='partial Spearman (rank residualization)',includes_zero_mask=incl,rho=r,n_masks=int(ix.sum())))
        A=grids.get(('mask',variant,'S-CA'),{});B=grids.get(('mask',variant,'classical'),{})
        if A and B:
            rows=[]
            for label,arr in [('network',np.mean(list(A.values()),0)),('classical',np.mean(list(B.values()),0))]:
                for i,case in enumerate(CASES):
                    for j,mid in enumerate(ids): rows.append(dict(key=case,mask_id=mid,method=label,score=arr[i,j]))
            f=pd.DataFrame(rows).merge(desc,on='mask_id',validate='many_to_one')
            try:
                # Scaling improves optimizer conditioning; transform coefficients/CIs to raw units.
                scales={k:float(f[k].std(ddof=0)) for k in ('N_valid','angular_gap','OED_D')}
                ff=f.copy()
                for k,s in scales.items(): hard(s>0,'Constant descriptor');ff[k]/=s
                formula='score ~ C(k) + N_valid + angular_gap + OED_D + method + method:angular_gap + method:OED_D'
                fit=smf.mixedlm(formula,ff,groups=ff['key']).fit(reml=True,method='lbfgs')
                if not fit.converged:note('MixedLM',variant+' optimizer did not converge')
                ci=fit.conf_int()
                for name,val in fit.fe_params.items():
                    scale=next((v for k,v in scales.items() if k in name),1.)
                    mixed.append(dict(variant=variant,term=name,coefficient=val/scale,ci_low=ci.loc[name].iloc[0]/scale,ci_high=ci.loc[name].iloc[1]/scale,p_value=fit.pvalues[name],converged=bool(fit.converged),n_observations=len(f),n_phantoms=21,n_seeds=len(A),angular_gap_unit='electrode steps',random_intercept_variance=float(fit.cov_re.iloc[0,0])))
            except (ValueError,np.linalg.LinAlgError,RuntimeError) as exc:note('MixedLM',variant+' '+str(exc))
    table('mask_association',res);table('mask_association_per_phantom',ph);table('partial_spearman',partial);table('mixed_model',mixed)

# Verbatim GPU scorer from REV3-A3.
SOURCE_SHA['03_scripts/37_rev3_metric_protocol.py']='6e22319e1dc5fcddc1ea8d69a6b87858e922ecaac6e614ce074f0eedac49271a'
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



def auxiliary():
    # These inputs can be used even if REV3-C is absent.
    paths={'A1':'04_runs/EAG_REV3_A1_chain/summary.json','A2':'04_runs/EAG_REV3_A2_gain/estimator_bias.csv','A3':'04_runs/EAG_REV3_A3_metric/per_perturbation.csv'}
    sigmas={};bias=None;gt=None
    for tag,rel in paths.items():
        p=read_run(rel)
        if p is None:note(tag,rel+' missing');continue
        if tag=='A1':
            j=json.loads(p.read_text('utf-8'))
            for k,s in [('primary','sigma_absolute'),('sensitivity','sigma_difference')]:
                hard(s in j and 'median' in j[s],'A1 sigma schema')
                sigmas[k]=float(j[s]['median']);hard(np.isfinite(sigmas[k]) and sigmas[k]>0,'Invalid sigma')
            table('repeatability_sigmas',[dict(setting=k,sigma_V=v,source=rel) for k,v in sigmas.items()])
        elif tag=='A2':
            f=pd.read_csv(p);hard({'bias','g_hat'}.issubset(f.columns),'A2 bias schema')
            bias=f.bias.to_numpy(float);hard(len(bias)>1 and np.isfinite(bias).all() and np.all(bias>-1),'A2 bias invalid')
            hard(np.allclose(bias,f.g_hat.to_numpy(float)-1,rtol=1e-9,atol=1e-12),'A2 bias definition')
            table('gain_bias_inputs',f)
            table('gain_bias_summary',[dict(n=len(bias),min_bias=bias.min(),max_bias=bias.max(),mean_bias=bias.mean(),sd_bias=bias.std(ddof=0),unit='dimensionless voltage gain, NOT KTC uncertainty')])
        else:
            f=pd.read_csv(p);hard({'perturbation','delta_SCA_classical'}.issubset(f.columns),'A3 perturbation schema')
            hard(f.perturbation.is_unique and {'baseline_v3','gt_v2'}.issubset(f.perturbation),'A3 perturbation identities')
            f=f.copy(); f['relation_to_0p05']=np.where(f.delta_SCA_classical>.05,'above',np.where(f.delta_SCA_classical<.05,'below','equal'))
            table('gt_perturbations',f)
            a=f[f.perturbation!='baseline_v3'];hard(len(a)==17 and np.isfinite(a.delta_SCA_classical).all(),'Expected 17 GT perturbations')
            gt=a.delta_SCA_classical.to_numpy(float)
            table('gt_summary',[dict(n=17,u_GT=gt.std(ddof=0),min_delta=gt.min(),max_delta=gt.max(),baseline_delta=float(f.loc[f.perturbation=='baseline_v3','delta_SCA_classical'].iloc[0]),gt_v2_delta=float(f.loc[f.perturbation=='gt_v2','delta_SCA_classical'].iloc[0]),min_relation='above' if gt.min()>.05 else 'below' if gt.min()<.05 else 'equal',max_relation='above' if gt.max()>.05 else 'below' if gt.max()<.05 else 'equal',baseline_relation=f.loc[f.perturbation=='baseline_v3','relation_to_0p05'].iloc[0],gt_v2_relation=f.loc[f.perturbation=='gt_v2','relation_to_0p05'].iloc[0])])
    return sigmas,bias,gt


def detector():
    specified=[]
    for success in (91,75):
        lo,hi=proportion_confint(success,95,alpha=.05,method='wilson')
        specified.append(dict(n_success=success,denominator=95,rate=success/95,ci95_low=float(lo),ci95_high=float(hi),source='Director-stated counts; observed identity separately verified'))
    table('detector_director_counts',specified)
    rel='04_runs/EAG_REV_D2_detector/detection_all.csv';p=read_run(rel)
    if p is None:note('detector','No detection_all.csv; do not substitute fixed counts or denominator');return
    f=pd.read_csv(p);hard({'sample_id','severity','role','flag','correct_localisation','false_alarm_A'}.issubset(f.columns),'Detector schema')
    hard(not f.duplicated(['sample_id','severity']).any(),'Duplicate detector sample/severity')
    hard(f[['flag','correct_localisation','false_alarm_A']].isin((0,1)).all().all(),'Nonbinary detector outcomes')
    rows=[]
    def wilson(label,success,n,sev='all',role='all'):
        hard(n>0 and 0<=success<=n,'Wilson count')
        lo,hi=proportion_confint(success,n,alpha=.05,method='wilson')
        rows.append(dict(metric=label,severity=sev,role=role,n_success=int(success),denominator=int(n),rate=success/n,ci95_low=float(lo),ci95_high=float(hi),source=rel))
    for (sev,role),g in f.groupby(['severity','role']):
        wilson('flag',g.flag.sum(),len(g),sev,role);wilson('correct_localisation',g.correct_localisation.sum(),len(g),sev,role)
        if g.flag.sum()>0:wilson('correct_given_flag',g.correct_localisation.sum(),g.flag.sum(),sev,role)
    # Clean A is same sample at both severities; count once, verify equality.
    hard(f.groupby('sample_id').false_alarm_A.nunique().eq(1).all(),'Clean A flags disagree across severity')
    a=f.drop_duplicates('sample_id');wilson('clean_false_alarm',a.false_alarm_A.sum(),len(a))
    if not any(r['n_success']==91 and r['denominator']==95 for r in rows):note('detector','91/95 not found among observed strata')
    if not any(r['n_success']==75 and r['denominator']==95 for r in rows):note('detector','75/95 not found among observed strata')
    table('detector_wilson',rows)


def model_files():
    models={}
    for seed in SEEDS:
        folder=ROOT/f'04_runs/EAG_S_S-CA_s{seed}'
        st=folder/'status.json';ck=folder/'best.pt'
        if not st.is_file() or not ck.is_file():note('model',f'S-CA s{seed} missing status/checkpoint');continue
        j=json.loads(track(st).read_text('utf-8'))
        if j.get('status')!='ST_HARD_PASS' or int(j.get('epochs_completed',0))!=40:note('model',f'S-CA s{seed} incomplete');continue
        hard(j.get('arm')=='S-CA' and int(j.get('seed',-1))==seed,'Training checkpoint identity')
        hard(bool(j.get('best_checkpoint_sha256')),'Checkpoint hash absent')
        track(ck,j['best_checkpoint_sha256']);models[seed]=ck.relative_to(ROOT).as_posix()
    return models


def base_inputs():
    required=[TRAIN_REL+'/ref.mat']+[TRAIN_REL+f'/data{p}.mat' for p in range(1,5)]+[S_R1_REL,S_MOMENTS_REL,D2_R1_REL]+[VENDOR_REL+'/'+x for x in ('Mesh_sparse.mat','KTCFwd.py','KTCMeshing.py','KTCRegularization.py','KTCScoring.py','KTCAux.py')]
    absent=[x for x in required if not (ROOT/x).is_file()]
    if absent:note('raw inference/timing','Missing '+', '.join(absent));return None
    # Frozen R1 hashes copied from G4P source.
    locked={S_R1_REL:'d669f2af71f7f78600e16c48be3121590fb8c072fa73a54d386a52122f358a3c',S_MOMENTS_REL:'f4461f2e57c3f99bd11eb20e3e7abfc09df3fa656e56d6bbd830610bbb0c0886',D2_R1_REL:'8bfe8e5418090291fe530c4a473fae5edd025938eec5bd6c0270b60003e978b4',VENDOR_REL+'/KTCScoring.py':'b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a',VENDOR_REL+'/Mesh_sparse.mat':'9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0'}
    for x in required:track(ROOT/x,locked.get(x))
    inj,mpat,original=train_inputs();r1,_=r1_frozen()
    z={p:(a-r1['S-CA']['mu'])/r1['S-CA']['sd'] for p,a in original.items()}
    pool=np.stack(list(z.values()));hard(abs(pool.mean()-r1['S-CA']['a'])<1e-9 and abs(pool.std(ddof=0)-r1['S-CA']['b'])<1e-9,'R1 development parity')
    vendor=load_vendor();scorer_preflight(vendor[3]);cl=Classical(inj,mpat,*vendor)
    return inj,mpat,z,r1,cl


def cpu_name():
    if os.name=='nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
                return str(winreg.QueryValueEx(k,'ProcessorNameString')[0]).strip()
        except OSError: pass
    return platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER') or platform.machine()


def timing(base,files):
    if base is None or 42 not in files:note('timing','CPU timing inputs missing');return
    inj,mpat,z,r1,cl=base
    ref=v2356(loadmat(ROOT/(TRAIN_REL+'/ref.mat'),variable_names=('Uelref',))['Uelref'],'timer ref')
    raw=v2356(loadmat(ROOT/(TRAIN_REL+'/data1.mat'),variable_names=('Uel',))['Uel'],'timer target')
    mask=fixed_masks(inj,mpat)[1]
    signal=r1_signal(raw,ref,mask,'S-CA',r1)
    model=FCUNet();ck=torch.load(ROOT/files[42],map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);model.eval();del ck
    # CPU fp32 batch 1 vs same-CPU classical reconstruction; no claim about GPU timing or accuracy equivalence.
    torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
    x=torch.from_numpy(np.concatenate([signal*mask,mask])[None].astype(np.float32))
    def nw():
        with torch.inference_mode():return model(x).argmax(1).byte().numpy()[0]
    def ca():return cl.predict_many(ref,[raw],mask)[0]
    a,b=nw(),ca();hard(a.shape==b.shape==IMAGE_SHAPE,'Timing output dimensions')
    rows=[]; hw=dict(hardware='PC2',cpu_model=cpu_name(),gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,batch_size=1,torch_cpu_threads=torch.get_num_threads(),case='DEV_P1',n_repetitions=20)
    for method,func,expected in [('network_CPU_FP32',nw,a),('classical_CPU_solve',ca,b)]:
        values=[]
        for i in range(20):
            t=time.perf_counter();pred=func();values.append(time.perf_counter()-t)
            hard(np.array_equal(pred,expected),'Timing repeat prediction changed')
        rows.append(dict(hw,method=method,median_seconds=np.median(values),mean_seconds=np.mean(values),min_seconds=np.min(values),max_seconds=np.max(values),scope='inference/reconstruction only; R1 preprocessing and model/FEM setup excluded'))
    table('pc2_cpu_timing',rows)
    del model


def verified_sealed():
    # Copy the manifest parser and loader verbatim; do not call G4P writer.
    if not (ROOT/SEALED_MANIFEST_REL).is_file():note('raw uncertainty','Sealed manifest missing');return False
    manifest,ms= parse_manifest();track(ROOT/SEALED_MANIFEST_REL,ms)
    primary,truth,full=sealed_names()
    for name in primary+truth:
        p=ROOT/KTC_REL/name
        if not p.is_file():note('raw uncertainty','Missing '+name);return False
        hard(name in manifest,'Sealed file absent in manifest '+name);track(p,manifest[name])
    for name in full:
        p=ROOT/KTC_REL/name
        if p.is_file():hard(name in manifest,'Full sealed file absent in manifest');track(p,manifest[name])
    return True



# HF2: only persistence/orchestration changes relative to verified 40a.
HF1_SHA='1e0b1f5b85cfff384d3bd4a202c532a73a44e56048e9b8ad17ad6a45aaf90104'
CHECKPOINTS=ROOT/'04_runs'/(RUN_NAME+'_checkpoints')
RESUME=False
CACHE=None

@contextmanager
def checkpoint_lock(folder):
    # OS-managed advisory lock: released automatically when the process dies.
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'ACTIVE.lock').open('a+b') as f:
        if f.seek(0,2)==0:
            f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise RuntimeError('HARD_STOP: checkpoint lock held by another process') from e
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def canonical_json(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')

class Checkpoints:
    def __init__(self,folder,identity,resume):
        self.folder=folder; self.identity=hashlib.sha256(canonical_json(identity)).hexdigest()
        self.reused=0;self.created=0;self.used=[]
        manifest=folder/'identity.json'
        if manifest.exists():
            hard(resume,'Checkpoint exists; use --resume')
            hard(json.loads(manifest.read_text('utf-8'))==identity,'Checkpoint identity mismatch (inputs, code or runtime)')
        else:
            hard(not any(folder.glob('*.unit.json')),'Checkpoint units without manifest')
            self._write(manifest,identity)
        self.used.append(manifest)
    def _write(self,path,obj):
        hard(not path.exists(),'Checkpoint overwrite prohibited: '+path.name)
        fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.pending',dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f:
                f.write(canonical_json(obj));f.flush();os.fsync(f.fileno())
            # Single writer under OS lock. Atomic publish, no pre-existing target.
            hard(not path.exists(),'Checkpoint collision: '+path.name)
            os.replace(name,path)
        finally:
            if os.path.exists(name):os.unlink(name)
    def get(self,key,condition):
        path=self.folder/(key+'.unit.json')
        if not path.exists():return None
        env=json.loads(path.read_text('utf-8'));payload=env['payload']
        hard(hashlib.sha256(canonical_json(payload)).hexdigest()==env['sha256'],'Checkpoint checksum mismatch '+key)
        hard(payload['identity']==self.identity and payload['key']==key and payload['condition']==condition,'Checkpoint condition mismatch '+key)
        self.reused+=1;self.used.append(path)
        print('REV3_D_HF2_UNIT_REUSED',key,flush=True)
        return payload['result']
    def put(self,key,condition,result):
        path=self.folder/(key+'.unit.json')
        payload=dict(identity=self.identity,key=key,condition=condition,result=clean(result))
        self._write(path,dict(payload=payload,sha256=hashlib.sha256(canonical_json(payload)).hexdigest()))
        self.created+=1;self.used.append(path)
        print('REV3_D_HF2_UNIT_SAVED',key,flush=True)


def cache_identity():
    return dict(schema=1,script_sha256=digest(Path(__file__)),hf1_sha256=HF1_SHA,inputs=dict(INPUTS),
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
                torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),
                cpu=cpu_name(),platform=platform.platform(),torch_threads=torch.get_num_threads(),
                threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')},
                batch=BATCH,seeds=list(SEEDS),rng_seed=42,tolerance=.001)


def checkpoint_selftest():
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);identity={'test':1};cond={'raw':'x'}
        with checkpoint_lock(folder):
            c=Checkpoints(folder,identity,False)
            assert c.get('case',cond) is None
            c.put('case',cond,{'D':[0.125,-0.25]})
        with checkpoint_lock(folder):
            c=Checkpoints(folder,identity,True)
            assert c.get('case',cond)=={'D':[0.125,-0.25]}
            try:c.put('case',cond,{'D':[1.]})
            except RuntimeError:pass
            else:raise AssertionError('overwrite not blocked')
            try:c.get('case',{'raw':'different'})
            except RuntimeError:pass
            else:raise AssertionError('condition mismatch not blocked')
            path=folder/'case.unit.json';env=json.loads(path.read_text());env['payload']['result']['D'][0]=1.;path.write_text(json.dumps(env))
            try:c.get('case',cond)
            except RuntimeError:pass
            else:raise AssertionError('corruption not blocked')
    # Cache hit occurs after generation, so skipped computation cannot shift RNG.
    a=np.random.default_rng(42);b=np.random.default_rng(42)
    x=[a.normal(0,1,(5,7)) for _ in range(3)]
    for i in range(3):
        y=b.normal(0,1,(5,7));assert np.array_equal(x[i],y)
    print('REV3_D_HF2_CHECKPOINT_SELF_TEST_PASS',flush=True)


def raw_uncertainties(base,files,grids,sigmas,bias,parity_only=False):
    # Raw replays require matching C baseline, never use historical scores as a stand-in.
    A=grids.get(('level','N0','S-CA'),{}); B=grids.get(('level','N0','classical'),{})
    if base is None or set(A)!=set(SEEDS) or set(files)!=set(SEEDS) or set(B)!={0}:
        note('raw uncertainty','Need three complete C N0 S-CA seeds, classical levels, frozen raw inputs and matching checkpoints');return {}
    if not verified_sealed():return {}
    inj,mpat,z,r1,cl=base; masks=fixed_masks(inj,mpat); raw,refs=released_data(inj,mpat,masks)
    truths={}
    for l in range(1,8):
        for p in range(1,4):
            truths[l,p]=label_image(sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{l}/{p}_true.mat',('truth',))['truth'],f'L{l}_P{p}')
    models={s:load_model(f'S-CA_s{s}',files[s]) for s in SEEDS};engine=FastKTC(); ge=TorchKTC()
    # Exact official-equivalent CPU scorer vs GPU FFT on real subset later.
    def scores(pred,gt):
        pred=np.asarray(pred,np.uint8);g=np.broadcast_to(gt,pred.shape)
        vals=ge.scores(pred,g).mean(1)
        cache=engine.truth_cache(gt)
        hard(np.allclose(vals[:1],[engine.score(pred[0],cache)],rtol=1e-6,atol=1e-9),'GPU official KTC score parity')
        return vals
    def predict_batch(model,signals,mask):
        pred=[];m=np.broadcast_to(mask,(len(signals),N))
        feat=np.concatenate([np.asarray(signals)*m,m],axis=1).astype(np.float32)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for i in range(0,len(feat),BATCH):
                block=feat[i:i+BATCH];n=len(block)
                if n<BATCH:block=np.concatenate([block,np.repeat(block[-1:],BATCH-n,axis=0)],axis=0)
                out=model(torch.from_numpy(block).cuda()).argmax(1).byte().cpu().numpy()[:n];pred.extend(out)
        ans=np.stack(pred);hard(np.array_equal(ans[0],infer32(model,signals[0],mask)),'Distinct-batch versus frozen duplicate-batch parity')
        return ans
    # Evaluate baseline and verify actual C scores case-by-case at director tolerance.
    baseline_cl={}; replay=[]; grouped={}; diag=[]
    # Exact REV3-C classical_unit N0 branch for one level: shared reference,
    # explicit inverse weights and matrix RHS with three columns in P1/P2/P3 order.
    for l in range(1,8):
        r=refs[l];m=masks[l]
        predictions=grouped_level(cl,r,[raw[l,p] for p in range(1,4)],m)
        frozen=FROZEN_CLASSICAL[l]
        for p,pred in enumerate(predictions,1):
            grouped[l,p]=pred
            cache=engine.truth_cache(truths[l,p])
            old_pred=frozen[p-1]
            stored_score=engine.score(old_pred,cache)
            reference=float(B[0][(l-1)*3+p-1,0])
            hard(abs(stored_score-reference)<=1e-10,'Frozen C prediction/score inconsistency')
            grouped_score=engine.score(pred,cache)
            diag.append(dict(key=f'L{l}_P{p}',frozen_score=reference,stored_prediction_score=stored_score,grouped_score=grouped_score,abs_error=abs(grouped_score-reference),changed_pixels=int(np.count_nonzero(pred!=old_pred)),exact_image=bool(np.array_equal(pred,old_pred))))
            print('REV3_D_HF1_GROUPED',diag[-1],flush=True)
    table('grouped_classical_diagnostic',diag)
    for i,(l,p) in enumerate((l,p) for l in range(1,8) for p in range(1,4)):
        u,r,m,gt=raw[l,p],refs[l],masks[l],truths[l,p]; cache=engine.truth_cache(gt)
        c=engine.score(grouped[l,p],cache);baseline_cl[l,p]=c
        replay.append(dict(key=CASES[i],seed=0,arm='classical',reference=float(B[0][i,0]),replay=c,abs_error=abs(c-B[0][i,0])))
        for s,model in models.items():
            v=engine.score(infer32(model,r1_signal(u,r,m,'S-CA',r1),m),cache)
            replay.append(dict(key=CASES[i],seed=s,arm='S-CA',reference=float(A[s][i,0]),replay=v,abs_error=abs(v-A[s][i,0])))
    table('raw_baseline_parity',replay)
    failures=[x for x in replay if x['abs_error']>.001]
    print(f'REV3_D_HF1_RAW_PARITY rows={len(replay)} failed={len(failures)} max_abs={max(x["abs_error"] for x in replay):.12g}',flush=True)
    if failures:
        for x in failures:print('REV3_D_HF1_PARITY_FAILURE',x,flush=True)
        note('raw uncertainty','Grouped C baseline replay exceeds 0.001; no raw perturbation uncertainty estimated');return {}
    print('REV3_D_HF1_RAW_PARITY_PASS rows=84',flush=True)
    if parity_only:return {'parity_pass':True}
    global CACHE
    CACHE=Checkpoints(CHECKPOINTS,cache_identity(),RESUME)
    loo=[]
    for omitted in range(1,5):
        a,b=r1_parameters(z,omitted,np.ones(N,bool));params={'S-CA':dict(r1['S-CA'],a=a,b=b)}
        key=f'calibration_{omitted}';condition=dict(omitted=omitted,a=float(a),b=float(b))
        cached=CACHE.get(key,condition)
        if cached is not None:
            hard(cached['omitted_dev']==omitted and cached['a']==a and cached['b']==b and cached['n_seeds']==3 and np.isfinite(cached['D']),'Invalid calibration unit '+key)
            loo.append(cached);continue
        total=0.
        for l,p in baseline_cl:
            u,r,m,gt=raw[l,p],refs[l],masks[l],truths[l,p];sig=r1_signal(u,r,m,'S-CA',params)
            cache=engine.truth_cache(gt);total+=np.mean([engine.score(infer32(model,sig,m),cache) for model in models.values()])-baseline_cl[l,p]
        loo.append(dict(omitted_dev=omitted,a=a,b=b,D=total/21,n_seeds=3))
        CACHE.put(key,condition,loo[-1])
    table('calibration_loo',loo);out={'calibration':np.array([x['D'] for x in loo])}
    # All perturbations apply to the target voltage vector; reference and masks fixed.
    scenarios={}
    if bias is not None:scenarios['gain_bias']=np.asarray(bias,float)
    for k,v in sigmas.items():scenarios['repeatability_'+k]=np.full(200,float(v))
    controls=[]
    for kind,vals in scenarios.items():
        rng=np.random.default_rng(42);total=np.zeros(len(vals));details=[]
        for l,p in baseline_cl:
            u,r,m,gt=raw[l,p],refs[l],masks[l],truths[l,p]
            if kind=='gain_bias':uall=u[None,:]/(1+vals[:,None])
            else:
                noise=rng.normal(0,1,(len(vals),N))*vals[:,None];uall=u[None,:]+noise
            # Generate all original draws even on cache hits; bind to exact perturbation bytes.
            key=f'{kind}_L{l}_P{p}'
            condition=dict(n=len(vals),values_sha256=hashlib.sha256(np.ascontiguousarray(vals).tobytes()).hexdigest(),
                           perturbation_sha256=hashlib.sha256(np.ascontiguousarray(uall).tobytes()).hexdigest(),
                           reference=float(B[0][(l-1)*3+p-1,0]))
            cached=CACHE.get(key,condition)
            if cached is None:
                # Classical solves once per case and all RHS (fixed reference/weights).
                cps=cl.predict_many(r,[u]+list(uall),m)
                control_score=engine.score(cps[0],engine.truth_cache(gt))
                reference=float(B[0][(l-1)*3+p-1,0]);err=abs(control_score-reference)
                control=dict(scenario=kind,key=f'L{l}_P{p}',reference=reference,control=control_score,abs_error=err)
                controls.append(control)
                table('perturbation_baseline_controls',controls)
                print(f'REV3_D_HF1_CONTROL {kind} L{l}_P{p} abs_error={err:.12g}',flush=True)
                hard(err<=.001,'Perturbation matrix RHS baseline control exceeds C tolerance; no combined uncertainty')
                cps=cps[1:];cv=np.concatenate([scores(np.stack(cps[i:i+BATCH]),gt) for i in range(0,len(cps),BATCH)]);del cps
                signals=np.stack([r1_signal(v,r,m,'S-CA',r1) for v in uall]);nv=np.zeros(len(vals))
                # Keep GPU scorer batches small to limit FFT workspace.
                for model in models.values():
                    for i in range(0,len(vals),BATCH):
                        pred=predict_batch(model,signals[i:i+BATCH],m);nv[i:i+len(pred)]+=scores(pred,gt)/3
                dd=nv-cv
                hard(dd.shape==(len(vals),) and np.isfinite(dd).all(),'Invalid propagation result '+key)
                CACHE.put(key,condition,dict(control=control,D=dd.tolist()))
            else:
                control=cached['control'];dd=np.asarray(cached['D'],float)
                hard(control['scenario']==kind and control['key']==f'L{l}_P{p}' and control['reference']==condition['reference'] and
                     abs(control['control']-control['reference'])==control['abs_error'] and control['abs_error']<=.001 and
                     dd.shape==(len(vals),) and np.isfinite(dd).all(),'Invalid cached propagation '+key)
                controls.append(control);table('perturbation_baseline_controls',controls)
            total+=dd
            details.extend(dict(key=f'L{l}_P{p}',replicate=i+1,parameter=float(vals[i]),D=float(dd[i]),n_seeds=3) for i in range(len(vals)))
            print('REV3_D_PROPAGATION',kind,f'L{l}_P{p}',flush=True)
        total/=21;out[kind]=total
        table(kind+'_per_phantom',details);table(kind+'_replicates',[dict(replicate=i+1,parameter=float(vals[i]),D=float(total[i]),n_seeds=3) for i in range(len(vals))])
    return out


def uncertainty(distributions,gt,raw):
    components={}; primary=distributions.get(('level','N0'))
    if primary is not None:
        d,bs,paired=primary;components['phantom_sampling']=bs
        if paired is not None and len(paired)==3:components['training_seeds']=paired.mean((1,2))
    if gt is not None:components['ground_truth']=gt
    n1=distributions.get(('level','N1'))
    if primary is not None and n1 is not None and primary[2] is not None and n1[2] is not None and len(primary[2])==len(n1[2])==3:components['gain_N0_N1']=np.array([primary[0].mean(),n1[0].mean()])
    components.update(raw)
    info=[('phantom_sampling','A','C N0, stratified bootstrap'),('training_seeds','A','C N0, 3 seed means'),('ground_truth','B','A3 17 GT perturbations'),('gain_N0_N1','B','C paired N0/N1 (3 seeds)'),('gain_bias','B','A2 bias propagated to score'),('calibration','A','4 development R1 leave-one-out'),('repeatability_primary','A','A1 sigma_absolute, 200 target-frame perturbations')]
    rows=[]
    for name,typ,source in info:
        x=components.get(name);u=float(np.std(x,ddof=0)) if x is not None else None
        sens=float(np.std(components['repeatability_sensitivity'],ddof=0)) if name=='repeatability_primary' and 'repeatability_sensitivity' in components else None
        rows.append(dict(component=name,type=typ,u=u,u_sensitivity=sens,n=len(x) if x is not None else 0,source=source,status='available' if x is not None else 'missing'))
        if x is None:note('uncertainty',name+' unavailable')
    rows.append(dict(component='mask_knowledge',type='N/A',u=None,u_sensitivity=None,n=0,source='levels',status='not applicable'))
    table('uncertainty_budget',rows)
    available=[r for r in rows if r['u'] is not None];complete=len(available)==len(info)
    if not available:return
    u=float(np.sqrt(sum(r['u']**2 for r in available)))
    rng=np.random.default_rng(42);cols=[]
    for r in available:
        x=np.asarray(components[r['component']],float);cols.append(x[rng.integers(0,len(x),200)]-x.mean())
    a=np.stack(cols,1);mc=gpu(a).sum(1).cpu().numpy();hard(np.allclose(mc,a.sum(1),rtol=1e-6,atol=1e-12),'MC GPU equivalence')
    table('uncertainty_combined',[dict(status='complete' if complete else 'partial RSS only; NOT full combined uncertainty',n_available=len(available),n_required=len(info),u_c=u if complete else None,U_2uc=2*u if complete else None,partial_RSS=u,mc_sd=float(mc.std(ddof=0)),mc_lo=float(np.quantile(mc,.025)),mc_hi=float(np.quantile(mc,.975)),n_MC=200,independence_assumed=True)])
    table('uncertainty_mc',[dict(replicate=i+1,centered_error=float(v),complete=complete) for i,v in enumerate(mc)])


SOURCE_SHA['03_scripts/26_rev_stats.py']='44c712d0a2a91c60f6a83a3e5f04c3bebd6cf4d4d5ecc20809d17769f2377546'

SOURCE_SHA['03_scripts/30d_rev_d2_hybrid.py']='682d68cd218cab75bc518b15c0f9fb3860802d32dde8f3561469ee01d627cffd'

def preflight():
    for rel,sha in SOURCE_SHA.items():track(ROOT/rel,sha)
    # No sealed MAT data access at preflight. Verify paths and inventory only.
    for name in ('EAG_REV3_C_eval','EAG_REV3_A1_chain','EAG_REV3_A2_gain','EAG_REV3_A3_metric','EAG_REV_D2_detector'):
        p=ROOT/'04_runs'/name; print('INPUT_RUN',name,'PRESENT' if p.is_dir() else 'MISSING',flush=True)
    model_files()
    reg=ROOT/'RUN_REGISTRY.md';hard(reg.is_file(),'Registry missing')
    hard('| RUN_NAME |' in reg.read_text('utf-8'),'Registry format')
    print('REV3_D_PREFLIGHT_PASS (missing optional inputs are reported)',flush=True)


def clean(obj):
    if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [clean(v) for v in obj]
    if isinstance(obj,(np.integer,)):return int(obj)
    if isinstance(obj,(float,np.floating)):return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,np.bool_):return bool(obj)
    if obj is pd.NA:return None
    return obj


def finish(out,start):
    # Immutable output snapshot; never alter earlier snapshots on resume.
    table('missing_inputs',MISSING)
    for rel,h in INPUTS.items():hard(digest(ROOT/rel)==h,'Input changed during analysis '+rel)
    summary={'run_name':RUN_NAME,'analysis_type':ANALYSIS_TYPE,'status':'PARTIAL' if MISSING else 'COMPLETE','tables':{}}
    trace=['# REV3-D run-local NUMBER_TRACE','','| value | metric | split | source file (path) | SHA256 | script@SHA | date |','|---|---|---|---|---|---|---|']
    script_sha=digest(Path(__file__));date=utc()[:10]
    # Every numeric CSV cell gets a trace; summary includes all analytical result tables.
    detailed={'per_config_seed_sd','primary_per_mask','mask_association_per_phantom','gain_bias_inputs','gain_bias_per_phantom','repeatability_primary_per_phantom','repeatability_sensitivity_per_phantom','repeatability_primary_replicates','repeatability_sensitivity_replicates','uncertainty_mc','raw_baseline_parity','gain_bias_replicates'}
    for name,frame in TABLES.items():
        path=out/(name+'.csv');hard(not path.exists(),'Output collision')
        if len(frame.columns)==0:frame=pd.DataFrame(columns=['status'])
        frame.to_csv(path,index=False,encoding='utf-8');h=digest(path)
        for i,row in enumerate(frame.to_dict('records')):
            for key,val in row.items():
                if isinstance(val,(int,float,np.integer,np.floating)) and not isinstance(val,(bool,np.bool_)) and np.isfinite(val):
                    trace.append(f'| {val:.12g} | {name}[{i+1}].{key} | {row.get("scope","post hoc")} | {path.relative_to(ROOT).as_posix()} | {h} | 03_scripts/{Path(__file__).name}@{script_sha} | {date} |')
        summary['tables'][name]={'n_rows':len(frame),'file':path.name,'sha256':h}
        if name not in detailed:summary['tables'][name]['rows']=clean(frame.to_dict('records'))
    (out/'NUMBER_TRACE.md').write_text('\n'.join(trace)+'\n',encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    prov={'run_name':RUN_NAME,'analysis_type':ANALYSIS_TYPE,'status':summary['status'],'script_path':str(Path(__file__).relative_to(ROOT).as_posix()),'script_sha256':script_sha,'start_utc':start,'end_utc':utc(),'gpu':torch.cuda.get_device_name(0),'torch_version':torch.__version__,'device':'cuda','resume_policy':'uncertainty-only HF2; atomic per-phantom and calibration checkpoints; original D statistics immutable','supersedes_only':'EAG_REV3_D_stats/resume_001 uncertainty tables if complete','baseline_replay':'grouped C level solve; fixed 0.001 gate; perturbation RHS includes unperturbed control','hf1_parent_sha256':HF1_SHA,'checkpoint_reused':CACHE.reused,'checkpoint_created':CACHE.created,'input_sha256':INPUTS,'output_sha256':{p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out/'provenance.json').write_text(json.dumps(prov,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    reg=ROOT/'RUN_REGISTRY.md';text=reg.read_text('utf-8')
    if f'| {RUN_NAME} |' not in text:
        decision='D-REV3: Tuan 2026-12-02 requests seeds 43 and 44 for the post hoc models (GA, GACA, LC, PA) and seeds 42-44 for the new arms NM and AMP; overrides Rule 14 for REV3 only.'
        with reg.open('a',encoding='utf-8',newline='\n') as f:
            if decision not in text:f.write('\n'+decision+'\n')
            f.write(f'| {RUN_NAME} | REV3-D | 03_scripts/{Path(__file__).name}@{script_sha} | provenance.json | 42 | 04_runs/{RUN_NAME}/ | {summary["status"]} | {date} |\n')
    print('=== REV3 SUMMARY '+RUN_NAME+' ===',flush=True)
    for name,frame in TABLES.items():
        if name in detailed:print(name,'ROWS',len(frame),'CSV',flush=True);continue
        print(name,flush=True)
        for row in frame.to_dict('records'):
            print(' | '.join(f'{k}={v:.4f}' if isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,(bool,np.bool_)) and np.isfinite(v) else f'{k}={"N/A" if v is None or (isinstance(v,float) and not np.isfinite(v)) else v}' for k,v in row.items()),flush=True)
    print('REV3_D_RUN_COMPLETE status='+summary['status']+' output='+str(out),flush=True)



# HF1-only orchestration. Original D routines above are copied, not imported.
C_RUN=ROOT/'04_runs/EAG_REV3_C_eval'
D_PRIOR=ROOT/'04_runs/EAG_REV3_D_stats/resume_001'
C_SHA='78676111e3425316a27109e81c71aec6d18ceed8ef4626c39754f816dd40cf84'
D_SHA='f34c56fe59a6712d58e6a53b42b15ad1aedf74fa30374c94fb861f96d45fd563'
FROZEN_CLASSICAL={}

def grouped_level(cl,ref,raws,mask):
    hard(len(raws)==3,'Grouped C level requires P1/P2/P3')
    return cl.predict_many(ref,np.stack(raws),mask,weights=cl.weights(ref))

def group_selftest():
    class Mock:
        def weights(self,r):return 'locked'
        def predict_many(self,r,vs,m,weights=None):
            hard(weights=='locked' and vs.shape==(3,2),'Grouped RHS self-check')
            return [x.copy() for x in vs]
    a=np.arange(6).reshape(3,2)
    hard(np.array_equal(np.stack(grouped_level(Mock(),np.zeros(2),list(a),np.ones(2,bool))),a),'Grouped order self-check')
    print('REV3_D_HF1_GROUP_SELF_TEST_PASS',flush=True)

def frozen_inputs():
    hard(not (C_RUN/'ACTIVE_EVALUATION.lock').exists(),'C evaluation still active')
    track(ROOT/'03_scripts/39a_rev3_evaluate.py',C_SHA)
    track(ROOT/'03_scripts/40_rev3_stats.py',D_SHA)
    lock=json.loads(track(C_RUN/'base_lock.json').read_text('utf-8'))
    hard(lock['script_sha256']==C_SHA,'C base script identity')
    candidates=[C_RUN]+sorted(p for p in C_RUN.glob('resume_*') if p.is_dir())
    candidates=[p for p in candidates if (p/'summary.json').is_file() and (p/'provenance.json').is_file()]
    hard(bool(candidates),'Missing final C snapshot')
    cp=candidates[-1];cprov=json.loads(track(cp/'provenance.json').read_text('utf-8'))
    hard(cprov['script_sha256']==C_SHA and cprov['base_identity']==lock['identity'],'C snapshot identity')
    csum=cp/'summary.json';track(csum,cprov['output_sha256'][csum.relative_to(C_RUN).as_posix()]);cs=json.loads(csum.read_text('utf-8'))
    hard(cs['evaluated_model_seed_count']==30 and cs['classical_evaluated'] and not cs['missing'],'C configuration coverage')
    checks=[r for r in cs['reference_checks'] if r['mandatory']];hard(len(checks)==4 and all(r['status']=='PASS' for r in checks),'C mandatory references')
    dp=json.loads(track(D_PRIOR/'provenance.json').read_text('utf-8'));hard(dp['script_sha256']==D_SHA,'D prior script identity')
    for name,h in dp['output_sha256'].items():track(D_PRIOR/name,h)
    # Preserve all existing D snapshot artifacts and verify current used inputs match recorded hashes.
    prior=pd.read_csv(D_PRIOR/'raw_baseline_parity.csv',float_precision='round_trip')
    hard(len(prior)==84 and int((prior.abs_error>.001).sum())==8 and set(prior.loc[prior.abs_error>.001,'arm'])=={'classical'},'Unexpected D baseline failure pattern')
    grids={}
    for arm,seed in [('classical',0)]+[('S-CA',s) for s in SEEDS]:
        mid=arm if seed==0 else f'{arm}_s{seed}';folder=C_RUN/'scores'/mid
        p=folder/'provenance.json';track(p,cprov['output_sha256'][p.relative_to(C_RUN).as_posix()]);mp=json.loads(p.read_text('utf-8'))
        hard(mp['status']=='COMPLETE_EVALUATION' and mp['model']==arm and mp['seed']==seed,'C model identity')
        p=folder/'level_scores.csv';track(p,mp['output_sha256'][p.name]);track(p,cprov['output_sha256'][p.relative_to(C_RUN).as_posix()])
        f=pd.read_csv(p,float_precision='round_trip');hard(len(f)==42 and not f.duplicated(['variant','key']).any(),'C level score coverage')
        hard(set(f.variant)=={'N0','N1'} and set(f.key)==set(CASES),'C variant/case coverage')
        for v in ('N0','N1'):
            a=f[f.variant==v].set_index('key').official_ktc_score.reindex(CASES).to_numpy(float).reshape(21,1)
            hard(np.isfinite(a).all(),'C level scores nonfinite')
            grids.setdefault(('level',v,arm),{})[seed]=a
        if seed==0:
            for l in range(1,8):
                p=C_RUN/'units/classical'/f'level_LEVEL{l}.npz';side=p.with_suffix('.sha256')
                for q in (p,side):track(q,cprov['output_sha256'][q.relative_to(C_RUN).as_posix()])
                hard(digest(p)==side.read_text('utf-8').strip(),'C unit SHA mismatch')
                with np.load(p,allow_pickle=False) as z:
                    a=z['predictions'];sc=z['scores'];hard(a.shape==(2,3,256,256) and sc.shape==(2,3) and np.isin(a,(0,1,2)).all(),'C unit shape')
                    for i,v in enumerate(('N0','N1')):hard(np.allclose(sc[i],grids['level',v,arm][0][3*(l-1):3*l,0],rtol=0,atol=1e-12),'C unit/CSV disagreement')
                    FROZEN_CLASSICAL[l]=a[0].copy()
    print('REV3_D_HF1_FROZEN_INPUTS_PASS',flush=True)
    return grids,lock,dp,cprov

def check_used_inputs(lock,dp,cprov):
    for rel,h in INPUTS.items():
        for records in (lock['inputs'],dp['input_sha256'],cprov['input_sha256']):
            if rel in records:hard(records[rel]==h,'Frozen input identity changed '+rel)

def primary_distributions(grids):
    result={}
    prior=pd.read_csv(D_PRIOR/'primary_contrasts.csv')
    for variant in ('N0','N1'):
        A=grids['level',variant,'S-CA'];B=grids['level',variant,'classical'];paired=np.stack([A[s]-B[0] for s in SEEDS]);d=(np.mean(list(A.values()),axis=0)-np.mean(list(B.values()),axis=0)).mean(1)
        ci,bs=bootstrap(d);r=prior[(prior.scope=='level')&(prior.variant==variant)]
        hard(len(r)==1 and all(abs(float(r.iloc[0][k])-v)<=1e-10 for k,v in ci.items()),'Primary bootstrap differs from original D')
        result['level',variant]=(d,bs,paired)
    return result

def main():
    global RESUME
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group();g.add_argument('--self-test',action='store_true');g.add_argument('--preflight',action='store_true');g.add_argument('--resume',action='store_true');a=ap.parse_args();RESUME=a.resume
    hard(torch.cuda.is_available(),'CUDA required');print('torch='+torch.__version__+' gpu='+torch.cuda.get_device_name(0)+' device=cuda',flush=True)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    print('REV3_D_HF1_THREADS', {k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},flush=True)
    selftest();group_selftest();checkpoint_selftest()
    if a.self_test:return
    hard(not RUN.exists(),'HF2 final output exists; preserve it and audit before rerun')
    hard(not (ROOT/'04_runs/EAG_REV3_D_uncertainty_HF1').exists(),'HF1 output exists; audit before running HF2')
    track(ROOT/'03_scripts/40a_rev3_uncertainty_hf1.py',HF1_SHA)
    if not a.preflight:
        hard(a.resume or not (CHECKPOINTS/'identity.json').exists(),'Checkpoint exists; use --resume')
        hard(not a.resume or (CHECKPOINTS/'identity.json').is_file(),'No HF2 checkpoint manifest; use normal run')
    start=utc();grids,lock,dp,cp=frozen_inputs();sigmas,bias,gt=auxiliary();files=model_files();base=base_inputs() if files else None
    hard(base is not None and set(files)==set(SEEDS) and set(sigmas)=={'primary','sensitivity'} and bias is not None and gt is not None,'Required uncertainty inputs unavailable')
    # All sealed inputs are verified in raw_uncertainties before reading. Verify again against locked source identities after the read.
    dis=primary_distributions(grids);check_used_inputs(lock,dp,cp)
    raw=raw_uncertainties(base,files,grids,sigmas,bias,parity_only=a.preflight);check_used_inputs(lock,dp,cp)
    if a.preflight:
        hard(raw.get('parity_pass') is True,'Preflight raw parity did not pass')
        print('REV3_D_HF1_PREFLIGHT_PASS',flush=True);return
    hard(set(raw)=={'calibration','gain_bias','repeatability_primary','repeatability_sensitivity'},'Incomplete raw uncertainty: preserve original D; do not publish combined result')
    uncertainty(dis,gt,raw)
    old=pd.read_csv(D_PRIOR/'uncertainty_budget.csv').set_index('component');new=TABLES['uncertainty_budget'].set_index('component')
    for k in ('phantom_sampling','training_seeds','ground_truth','gain_N0_N1'):
        hard(abs(float(old.loc[k,'u'])-float(new.loc[k,'u']))<=1e-10,'Existing uncertainty component changed '+k)
    hard(TABLES['uncertainty_combined'].iloc[0]['status']=='complete','Combined uncertainty incomplete')
    hard(not MISSING,'Unexpected missing HF1 inputs '+str(MISSING))
    check_used_inputs(lock,dp,cp)
    hard(CACHE.reused+CACHE.created==67,'Checkpoint count must be 4 LOO + 63 propagation units')
    for path in CACHE.used:track(path)
    print(f'REV3_D_HF2_CHECKPOINTS reused={CACHE.reused} created={CACHE.created} total=67',flush=True)
    RUN.mkdir(parents=True,exist_ok=False);finish(RUN,start)
    print('REV3_D_HF2_UNCERTAINTY_COMPLETE components=7/7 original_D_unchanged=YES',flush=True)

if __name__=='__main__':
    if '--self-test' in sys.argv or '--preflight' in sys.argv:main()
    else:
        with checkpoint_lock(CHECKPOINTS):main()
