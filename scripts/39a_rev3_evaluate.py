#!/usr/bin/env python3
# REV3-C: post hoc evaluation, no selection on sealed data.
# Assumption: N0 simulation is frozen P1; N1 network simulation applies the explicitly requested gain + dev-only refitted R1; classical N1 corrects raw voltages by gain (no R1 in its voltage-domain solver).
# Assumption: S-T N1 fits R1 and estimates gain using only effective off-current channels. No fallback if near-channel gain is undefined; mark unavailable. IMP zero-observation uses unconditional mean as corrected E3.
# Assumption: seen=C/R, unseen=D/P, for all arms (common historical slices). Historical 0.557/0.491 are three-seed N0 means; exact frozen seed42 also checked at 0.001.
# NM follows the REV3-B Director definition: masked signal only (2356 features); other checkpoint encodings are not guessed.
# HF1: PC2 original GPU conditional-imputation parity failed before evaluation. Use the unchanged frozen E3 SciPy RevImputer for ALL IMP inputs and seeds; CUDA imputation is diagnostic only, never used for evaluation.
# Assumption: Preserve the original E3 CPU conditional-mean implementation after the failed GPU equivalence gate; keep the original covariance, ridge, mask, zero-observation rule, and network inference.
# CPU: vendor FEM/sparse solver, classical reconstruction, official-equivalent KTC scoring and frozen E3 conditional imputation (factor reused within each mask); GPU: FP16 network inference, batch <=32, allocator cap 7 GiB.
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _thread_var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(_thread_var,'4')
import argparse,csv,hashlib,importlib.util,io,json,math,re,sys,time,types,gc,random
from pathlib import Path
from datetime import datetime,timezone
from collections import OrderedDict
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.linalg import cho_factor,cho_solve
from scipy.fft import rfft2,irfft2,next_fast_len
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
RUN_NAME='EAG_REV3_C_eval'
OUT=ROOT/'04_runs'/RUN_NAME
SCRIPT_REL='03_scripts/39a_rev3_evaluate.py'
IMPUTATION_BACKEND='frozen E3 SciPy cho_factor/cho_solve CPU (float64)'
IMPUTATION_DIAGNOSTIC={}
KTC_REL='01_data_real/REAL03_KTC2023'
TRAIN_REL=KTC_REL+'/Codes_Python/Codes_Python/TrainingData'
SIM_REL='02_data_sim/SIM_KTC32_V1'
VENDOR_REL='03_scripts/ktc_vendor'
BATTERY_REL='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP_REL='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
SEALED_MANIFEST_REL=KTC_REL+'/SHA256_MANIFEST.txt'
S_R1_REL='04_runs/EAG_S_eval/r1_frozen_params_S.json'
S_MOMENTS_REL='04_runs/EAG_S_eval/sim_moments_V2.npz'
D2_R1_REL='04_runs/EAG_D2_eval/r1_frozen_params.json'
CLASSES_REL='04_runs/EAG_REV2_A_gain/classes.csv'
N=2356; BATCH=32; IMAGE_SHAPE=(256,256)
SEEDS=(42,43,44); S_ARMS=('S-CA','S-B','S-T')
ARMS=S_ARMS+('GA','GACA','LC','PA','NM','AMP','IMP','classical')
FAMILIES=('C','D','P','R'); VARIANTS=('N0','N1')
LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)
ASSUMPTIONS=[line[2:] for line in Path(__file__).read_text(encoding='utf-8').splitlines() if line.startswith('# Assumption:')]
PREREG_REL="06_prereg/G4P_PREREG_V1.md"
AMENDMENT_REL="06_prereg/G4P_AMENDMENT_1.md"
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

def reconstruction_operator(ctx, mask):
    Jm = ctx["J"][mask, :]
    wm = ctx["w"][mask]
    A = Jm.T @ (wm[:, None] * Jm) + ctx["reg"]
    B = Jm.T * wm
    R = np.linalg.solve(A, B)
    hard(
        R.shape == (ctx["J"].shape[1], int(mask.sum())),
        "reconstruction operator shape mismatch",
    )
    hard(np.isfinite(R).all(), "operator nonfinite")
    return R

def load_class_flags(inj,mpat):
    frame=pd.read_csv(rpath(CLASSES_REL))
    hard(len(frame)==N and set(('channel','class','inj_index','meas_index')).issubset(frame.columns),
         'A classes schema invalid')
    frame=frame.sort_values('channel').reset_index(drop=True)
    hard(np.array_equal(frame.channel.to_numpy(),np.arange(N)),'A channel order invalid')
    # Independently verify every class label from injection/measurement geometry.
    expected=[]
    for i in range(76):
        cur=np.flatnonzero(inj[:,i]);hard(len(cur)==2,'Injection count changed')
        for j in range(31):
            measured=np.flatnonzero(mpat[:,j]);hard(len(measured)==2,'Measurement changed')
            gap=min(min((int(e)-int(c))%32,(int(c)-int(e))%32)
                    for e in measured for c in cur)
            expected.append('on_current' if gap==0 else 'neighbour_1' if gap==1
                            else 'neighbour_2' if gap==2 else 'far')
    hard(frame['class'].tolist()==expected,'A channel class disagrees with raw protocol')
    main=frame['class'].isin(('on_current','neighbour_1')).to_numpy(bool)
    hard(main.sum()==536 and int((frame['class']=='on_current').sum())==284,
         'Gain estimator channel class count invalid')
    return main

def gain(raw,ref,mask,eligible):
    use=np.asarray(mask,bool)&np.asarray(eligible,bool)&(ref!=0)
    hard(use.shape==(N,) and use.any(), 'Gain estimation has no valid measurement channels')
    ratio=np.asarray(raw,dtype=float)[use]/np.asarray(ref,dtype=float)[use]
    hard(np.isfinite(ratio).all(),'Gain estimator nonfinite ratio')
    value=float(np.median(ratio))
    hard(np.isfinite(value) and value>0,'Nonpositive gain estimate')
    return value,int(use.sum())

def fit_n1(dev,ref,near,original):
    # Frozen Phase S R1 applies scalar mean/std to standardized residuals.
    # Refit exactly the same a,b estimator on the four development phantoms,
    # but using gain-normalized measurements; never sealed data.
    n1={}
    for arm in ('S-CA','S-B'):
        p=original[arm]
        mu,sd=p['mu'],p['sd']
        zraw=np.stack([(norm_p1(dev[i],ref)-mu)/sd for i in range(1,5)])
        aa,bb=float(zraw.mean()),float(zraw.std(ddof=0))
        hard(abs(aa-p['a'])<1e-9 and abs(bb-p['b'])<1e-9,
             'Frozen baseline R1 does not match four-development R1 formula '+arm)
        z=np.stack([(norm_p1(dev[i]/gain(dev[i],ref,np.ones(N,bool),near)[0],ref)-mu)/sd
                    for i in range(1,5)])
        a,b=float(z.mean()),float(z.std(ddof=0))
        hard(np.isfinite([a,b]).all() and b>1e-12,'N1 dev-only R1 fit invalid')
        n1[arm]={'a':a,'b':b,'mu':mu,'sd':sd}
    hard(abs(n1['S-CA']['a']-n1['S-B']['a'])<1e-9 and
         abs(n1['S-CA']['b']-n1['S-B']['b'])<1e-9,
         'S arms use identical valid dev channel sets')
    return n1

def level_for_mask(mask):
    """Nearest N_valid KTC level; ties always select the lower level."""
    hard(LEVEL_NVALID is not None and len(LEVEL_NVALID) == 7,
         "KTC level reference uninitialized")
    n_valid = int(np.count_nonzero(mask))
    hard(0 <= n_valid <= 2356, "invalid mask N_valid")
    level = min(range(1, 8), key=lambda l: (abs(LEVEL_NVALID[l - 1] - n_valid), l))
    hard(1 <= level <= 7, "nearest KTC level outside 1..7")
    return level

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

# REV3-C orchestration. Frozen sources above are copied verbatim.
INPUTS={}

def track(rel,expected=None,sealed=False):
    p=rpath(str(rel),sealed=sealed)
    hard(p.is_file(),'Missing input '+str(rel))
    sha=digest(p)
    hard(expected is None or sha==expected,'Input SHA mismatch '+str(rel))
    old=INPUTS.setdefault(str(rel),sha)
    hard(old==sha,'Input changed during run '+str(rel))
    return p


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def stable_json(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)


def identity(x):
    return hashlib.sha256(stable_json(x).encode()).hexdigest()


def track_reference(folder,name,required=True):
    base=ROOT/folder
    if not (base/name).is_file() or not (base/'provenance.json').is_file():
        hard(not required,'Missing frozen reference '+folder+'/'+name)
        return None
    prov=json_read(track(folder+'/provenance.json'))
    expected=prov.get('output_sha256',{}).get(name)
    if expected is None and (base/'DONE.json').is_file():
        done=json_read(track(folder+'/DONE.json'));hard(done.get('status')=='COMPLETE','Reference DONE incomplete '+folder)
        expected=done.get('output_sha256',{}).get(name)
        if 'provenance.json' in done.get('output_sha256',{}):
            hard(INPUTS[folder+'/provenance.json']==done['output_sha256']['provenance.json'],'Reference provenance SHA mismatch')
    p=track(folder+'/'+name,expected)
    print('REFERENCE_SOURCE',folder+'/'+name,'hash_verified='+str(expected is not None),flush=True)
    return pd.read_csv(p)


def references():
    g=track_reference('04_runs/EAG_G4P','levels_per_seed_scores.csv')
    expected={}
    for arm in S_ARMS:
        for s in SEEDS:
            q=g[g.model.eq(f'{arm}_s{s}')]
            hard(len(q)==21 and q.key.nunique()==21,'G4P reference coverage')
            expected[(arm,s,'N0')]=float(q.official_ktc_score.mean())
    q=g[g.model.eq('classical')]
    if len(q)==21: expected[('classical',0,'N0')]=float(q.official_ktc_score.mean())
    rev2=track_reference('04_runs/EAG_REV2_C_eval','model_summary.csv',False)
    if rev2 is not None:
        for a in ('GA','GACA'):
            for old,new in (('REF','N0'),('N1','N1')):
                q=rev2[(rev2.scope=='level')&(rev2.model==a)&(rev2.variant==old)&(rev2['slice']=='all')]
                if len(q)==1: expected[(a,42,new)]=float(q.mean_ktc.iloc[0])
    e3=track_reference('04_runs/EAG_REV_D_eval/e3','summary_levels.csv',False)
    if e3 is not None:
        for a in ('LC','PA','IMP'):
            q=e3[(e3.model==a)&(e3['slice']=='all')]
            if len(q)==1: expected[(a,42,'N0')]=float(q.mean_ktc.iloc[0])
    return expected


def training_rel(arm,seed):
    if arm=='IMP': arm='S-CA'
    if arm in S_ARMS: return f'04_runs/EAG_S_{arm}_s{seed}'
    if seed==42 and arm in ('GA','GACA'): return f'04_runs/EAG_REV2_C_{arm}_s42'
    if seed==42 and arm in ('LC','PA'): return f'04_runs/EAG_REV_B_{arm}_s42'
    return f'04_runs/EAG_REV3_B_{arm}_s{seed}'


def inventory():
    found={};missing=[]
    for arm in ARMS:
        if arm=='classical': continue
        for seed in SEEDS:
            rel=training_rel(arm,seed); p=ROOT/rel
            if not all((p/n).is_file() for n in ('status.json','best.pt','manifest.json','history.csv')):
                reason='missing'
            else:
                state=json_read(p/'status.json')
                if state.get('status')!='ST_HARD_PASS' or int(state.get('epochs_completed',-1))!=40:
                    reason='training_not_complete'
                else:
                    actual='S-CA' if arm=='IMP' else arm
                    hard(str(state.get('arm','')).upper().replace('_','-')==actual and int(state.get('seed',-1))==seed,'Training identity mismatch '+rel)
                    for n in ('status.json','manifest.json','history.csv'):
                        track(rel+'/'+n)
                    meta=json_read(p/'manifest.json')
                    hist=pd.read_csv(p/'history.csv')
                    hard(len(hist)==40 and np.array_equal(hist.epoch.to_numpy(int),np.arange(1,41)),'Training history incomplete '+rel)
                    hard(str(meta.get('arm','')).upper().replace('_','-')==actual and int(meta.get('seed',-1))==seed,'Training manifest identity '+rel)
                    hard(meta.get('script_sha256')==state.get('script_sha256') and isinstance(meta.get('script_sha256'),str),'Training source identity mismatch '+rel)
                    sha=state.get('best_checkpoint_sha256')
                    hard(isinstance(sha,str) and len(sha)==64,'Training checkpoint hash missing '+rel)
                    ckpath=track(rel+'/best.pt',sha)
                    found[(arm,seed)]={'rel':rel,'sha':sha,'path':ckpath,'meta':meta}
                    print(f'AVAILABLE {arm}_s{seed} sha={sha}',flush=True)
                    continue
            missing.append(dict(model=arm,seed=seed,status='missing',reason=reason,run=rel))
            print(f'MISSING {arm}_s{seed} {reason}',flush=True)
    return found,missing


def model_load(arm,seed,info):
    ck=torch.load(info['path'],map_location='cpu',weights_only=False)
    actual='S-CA' if arm=='IMP' else arm
    hard(str(ck.get('arm','')).upper().replace('_','-')==actual and int(ck.get('seed',-1))==seed,'Checkpoint identity mismatch '+actual)
    state=ck['model']; n_in=int(state['fc.weight'].shape[1]); net=FCUNet()
    expected=2363 if arm=='LC' else 2356 if arm=='NM' else 4712
    hard(n_in==expected,f'Unsupported checkpoint input encoding {arm}_s{seed}: {n_in}, expected {expected}; verify training source before evaluation')
    if n_in!=4712: net.fc=nn.Linear(n_in,4096)
    net.load_state_dict(state,strict=True)
    del ck,state
    return net.cuda().eval()


def dev_inputs():
    d=loadmat(track(TRAIN_REL+'/ref.mat'),variable_names=('Uelref','Injref','Mpat'))
    ref=v2356(d['Uelref'],'dev ref'); inj=d['Injref'];mpat=d['Mpat']
    hard(inj.shape==(32,76) and mpat.shape==(32,31),'Protocol shape')
    dev={}
    for i in range(1,5):
        d=loadmat(track(TRAIN_REL+f'/data{i}.mat'),variable_names=('Uel','Inj','Mpat'))
        hard(np.array_equal(d['Inj'],inj) and np.array_equal(d['Mpat'],mpat),'Development protocol mismatch')
        dev[i]=v2356(d['Uel'],'dev')
    return inj,mpat,ref,dev


def fit_n1_t(dev,ref,near,cal,active):
    p=cal['S-T'];mu,sd=p['mu'],p['sd']
    z=np.stack([(norm_p1(dev[i],ref)-mu)/sd for i in range(1,5)])[:,active]
    hard(abs(z.mean()-p['a'])<1e-9 and abs(z.std()-p['b'])<1e-9,'S-T baseline R1 dev parity')
    z=np.stack([(norm_p1(dev[i]/gain(dev[i],ref,active,near)[0],ref)-mu)/sd for i in range(1,5)])[:,active]
    a,b=float(z.mean()),float(z.std())
    hard(np.isfinite([a,b]).all() and b>1e-12,'S-T N1 fit invalid')
    return dict(a=a,b=b,mu=mu,sd=sd)


def calibration_arm(arm):
    return arm if arm in S_ARMS else 'S-CA'


def gain_if_defined(raw,ref,mask,near):
    if not mask.any(): return 1.0
    use=mask&near&(ref!=0)
    if not use.any():return None
    ratio=raw[use]/ref[use]
    if not np.isfinite(ratio).all() or np.median(ratio)<=0:return None
    return gain(raw,ref,mask,near)[0]


def signals_for(raws,refs,mask,arm,scope,variant,cal,n1,near):
    out=np.zeros((len(raws),N),np.float64);valid=np.ones(len(raws),bool)
    if not mask.any():return out,valid
    for i,(raw,ref) in enumerate(zip(raws,refs)):
        if variant=='N1':
            g=gain_if_defined(raw,ref,mask,near)
            if g is None:valid[i]=False;continue
            raw=raw/g
            out[i]=r1_signal(raw,ref,mask,calibration_arm(arm),n1)
        elif scope=='sim':out[i]=norm_p1(raw,ref,mask)
        else:out[i]=r1_signal(raw,ref,mask,calibration_arm(arm),cal)
    return out,valid


@torch.inference_mode()
def predict_batch(net,x,mask,arm,level=None):
    if arm!='NM':return rev_predict_batch(net,x,mask,arm,level)
    with torch.autocast('cuda',dtype=torch.float16):
        z=net(torch.from_numpy((x*mask).astype(np.float32)).cuda())
    hard(torch.isfinite(z).all().item(),'Nonfinite NM logits')
    return z.argmax(1).byte().cpu().numpy()


def predict(net,x,mask,arm,imputer,scope,level=None):
    if arm=='IMP':
        imputer.fit_mask(mask);x=imputer.fill(x);mask=np.ones(N,bool);arm='S-CA'
    if not mask.any(): return np.zeros((len(x),*IMAGE_SHAPE),np.uint8)
    result=[]
    for j in range(0,len(x),BATCH):
        data=x[j:j+BATCH];n=len(data)
        if scope!='sim':
            # Preserve original sealed batch-32 path per example, including LC.
            for signal in data:
                if arm=='NM':
                    z=predict_batch(net,np.broadcast_to(signal,(BATCH,N)),mask,arm,level)
                    hard(np.array_equal(z,np.broadcast_to(z[:1],z.shape)),'NM duplicate inference mismatch')
                    result.append(z[:1].copy())
                else: result.append(rev_predict_one(net,signal,mask,arm,level)[None])
        else:result.append(predict_batch(net,data,mask,arm,level))
    return np.concatenate(result)


def prepare_base(load_sealed=False):
    # Only the hashes of inputs used by this script, not unrelated pilots.
    for rel in (S_R1_REL,S_MOMENTS_REL,D2_R1_REL,BATTERY_REL,MAP_REL,VENDOR_REL+'/KTCScoring.py',VENDOR_REL+'/Mesh_sparse.mat',SIM_REL+'/split.csv'):
        track(rel,SOURCE_SHAS[rel])
    for name in ('KTCFwd.py','KTCMeshing.py','KTCRegularization.py','KTCAux.py'):
        track(VENDOR_REL+'/'+name)
    done=json_read(track('04_runs/EAG_REV2_A_gain/DONE.json'))
    hard(done.get('status')=='COMPLETE','Frozen gain classes run incomplete')
    track(CLASSES_REL,done['output_sha256']['classes.csv'])
    inj,mpat,devref,dev=dev_inputs(); oncur=oncurrent(inj,mpat)
    levels=fixed_masks(inj,mpat);infos=canonical_masks(inj,mpat)
    near=load_class_flags(inj,mpat);cal=r1_frozen()[0]
    n1=fit_n1(dev,devref,near,cal);n1['S-T']=fit_n1_t(dev,devref,near,cal,~oncur)
    manifest,msha=parse_manifest();track(SEALED_MANIFEST_REL,msha)
    names=sum(sealed_names(),[]);hard(len(names)==77,'Sealed manifest inventory')
    for name in names:
        hard(name in manifest,'Sealed manifest missing '+name)
        track(KTC_REL+'/'+name,manifest[name],sealed=True)
    print('REV3_C_SEALED_SHA256_PASS=77',flush=True)
    with (ROOT/SIM_REL/'split.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ids=[int(r['id']) for r in rows if r['split']=='test']
    hard(len(rows)==6000 and len(ids)==len(set(ids))==600 and not set(ids)&{int(r['id']) for r in rows if r['split']!='test'},'Frozen sim split coverage')
    # Reuse locked E3 covariance, never refit on evaluation data.
    impfolder='04_runs/EAG_REV_D_eval/e3'
    imp_prov=json_read(track(impfolder+'/provenance.json'))
    ip=track(impfolder+'/imputation_moments.npz',imp_prov['output_sha256']['imputation_moments.npz'])
    track(impfolder+'/imputation_train_sha256.csv',imp_prov['output_sha256']['imputation_train_sha256.csv'])
    with np.load(ip,allow_pickle=False) as z:
        mu,cov=z['mu'],z['cov']; ridge=float(z['ridge'])
    hard(mu.shape==(N,) and cov.shape==(N,N) and np.isfinite(cov).all() and ridge>0,'E3 imputation cache invalid')
    base=dict(inj=inj,mpat=mpat,devref=devref,dev=dev,oncur=oncur,levels=levels,infos=infos,near=near,cal=cal,n1=n1,ids=ids,mu=mu,cov=cov)
    if load_sealed:
        released,refs=released_data(inj,mpat,levels)
        ok,full,_=full_data_check(inj,mpat,levels,released,refs,True)
        hard(ok,'Sealed full-data parity failed')
        keys=[(l,p) for l in range(1,8) for p in range(1,4)]
        truths=[label_image(sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{l}/{p}_true.mat',('truth',))['truth'],f'L{l}_P{p}') for l,p in keys]
        simraw=[];simref=[];simgt=[]
        for j,sid in enumerate(ids):
            path=track(f'{SIM_REL}/sample_{sid:06d}.mat')
            d=loadmat(path,variable_names=('U','Uref','gt'))
            simraw.append(v2356(d['U'],'sim U'));simref.append(v2356(d['Uref'],'sim ref'));simgt.append(label_image(d['gt'],'sim gt'))
            if (j+1)%100==0:print(f'SIM_INPUTS {j+1}/600',flush=True)
        base.update(keys=keys,released=released,refs=refs,full=full,truths=truths,simraw=np.stack(simraw),simref=np.stack(simref),simgt=np.stack(simgt))
    return base


def atomic_npz(path,**kw):
    b=io.BytesIO();np.savez_compressed(b,**kw);atomic_bytes(path,b.getvalue())


def checkpoint(path,ident,compute,expected_n,need_pred):
    # One immutable, atomically committed NPZ per mask or level and model/seed.
    side=path.with_suffix('.sha256')
    if path.is_file():
        if side.is_file():hard(digest(path)==side.read_text('utf-8').strip(),'Checkpoint SHA mismatch '+str(path))
        with np.load(path,allow_pickle=False) as z:
            hard(str(z['identity'].item())==ident,'Checkpoint input identity mismatch '+str(path))
            scores=z['scores'];pred=z['predictions'] if need_pred else None
        hard(scores.shape==(2,expected_n) and not np.isinf(scores).any(),'Checkpoint score dimensions invalid')
        if need_pred:hard(pred.shape==(2,expected_n,*IMAGE_SHAPE) and np.isin(pred,(0,1,2)).all(),'Checkpoint prediction shape invalid')
        if not side.is_file():atomic_bytes(side,(digest(path)+'\n').encode())
        return scores,pred
    hard(not side.exists(),'Orphan checkpoint digest '+str(side))
    scores,pred=compute()
    hard(scores.shape==(2,expected_n) and not np.isinf(scores).any(),'Invalid computed scores')
    kw={'identity':np.array(ident),'scores':scores}
    if need_pred:
        hard(pred.shape==(2,expected_n,*IMAGE_SHAPE) and np.isin(pred,(0,1,2)).all(),'Invalid predictions')
        kw['predictions']=pred
    atomic_npz(path,**kw);atomic_bytes(side,(digest(path)+'\n').encode())
    return scores,pred


def score_predictions(engine,preds,valid,cache,previous=None):
    scores=np.full(len(valid),np.nan)
    for i in np.flatnonzero(valid):
        if previous is not None and np.isfinite(previous[1][i]) and np.array_equal(preds[i],previous[0][i]):
            scores[i]=previous[1][i]
        elif not preds[i].any():
            if not hasattr(engine,'background_cache'):engine.background_cache={}
            key=id(cache[i])
            if key not in engine.background_cache:engine.background_cache[key]=engine.score(preds[i],cache[i])
            scores[i]=engine.background_cache[key]
        else:scores[i]=engine.score(preds[i],cache[i])
    return scores


class CudaImputer:
    """Diagnostic-only float64 CUDA implementation from script 39; never used for scoring."""
    def __init__(self,mu,cov):
        self.mu=np.asarray(mu);self.cov=torch.as_tensor(cov,device='cuda',dtype=torch.float64)
        self.mask_key=None
    def fit_mask(self,mask):
        key=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
        if key==self.mask_key:return
        self.mask_key=key;self.observed=np.flatnonzero(mask);self.missing=np.flatnonzero(~mask)
        o=torch.as_tensor(self.observed,device='cuda');m=torch.as_tensor(self.missing,device='cuda')
        if len(o) and len(m):
            self.factor=torch.linalg.cholesky(self.cov[o[:,None],o[None,:]])
            self.cross=self.cov[m[:,None],o[None,:]]
        else:self.factor=self.cross=None
    def fill(self,signals):
        src=np.asarray(signals,dtype=np.float64);result=src.copy();m,o=self.missing,self.observed
        if not len(m):return result
        if not len(o):result[:,m]=self.mu[m];return result
        delta=torch.as_tensor((src[:,o]-self.mu[o]).T,device='cuda',dtype=torch.float64)
        solved=torch.cholesky_solve(delta,self.factor)
        result[:,m]=self.mu[m]+(self.cross@solved).T.cpu().numpy()
        hard(np.isfinite(result).all() and np.array_equal(result[:,o],src[:,o]),'GPU imputation invalid')
        return result


def imputation_equivalence(base):
    # Same development-only probe and unchanged tolerances as script 39.
    # Do not select a backend using scores or sealed data. CPU is fixed for HF1.
    item=next(i for i in base['infos'] if 0<int(i['N_valid'])<N)
    mask=item['mask'];x=np.stack([norm_p1(base['dev'][i],base['devref'],mask) for i in (1,2)])
    cpu=RevImputer(base['mu'],base['cov']);gpu=CudaImputer(base['mu'],base['cov'])
    cpu.fit_mask(mask);gpu.fit_mask(mask)
    a=cpu.fill(x);b=gpu.fill(x)
    hard(np.isfinite(a).all() and np.array_equal(a[:,mask],x[:,mask]),'Frozen CPU imputation invalid')
    hard(np.array_equal(a,cpu.fill(x)),'Frozen CPU imputation repeat mismatch')
    err=np.abs(b-a);tol=1e-9+1e-6*np.abs(a);ratio=err/tol
    idx=np.unravel_index(int(np.argmax(ratio)),ratio.shape)
    ok=bool(np.allclose(b,a,rtol=1e-6,atol=1e-9))
    IMPUTATION_DIAGNOSTIC.update(mask_id=str(item['mask_id']),n_observed=int(mask.sum()),cov_dtype=str(base['cov'].dtype),rtol=1e-6,atol=1e-9,allclose=ok,n_outside_tolerance=int(np.count_nonzero(err>tol)),max_abs=float(err.max()),max_tolerance_ratio=float(ratio.max()),worst_sample=int(idx[0]),worst_channel_zero_based=int(idx[1]),cpu_value=float(a[idx]),gpu_value=float(b[idx]),gpu_used_for_evaluation=False)
    print('REV3_C_GPU_IMPUTATION_DIAGNOSTIC '+json.dumps(IMPUTATION_DIAGNOSTIC,sort_keys=True),flush=True)
    print('REV3_C_IMPUTATION_BACKEND=FROZEN_E3_CPU GPU_IMPUTATION_USED=NO',flush=True)
    del cpu,gpu;torch.cuda.empty_cache()


def net_unit(net,arm,scope,raws,refs,mask,lev,base,engine,cache,imputer):
    effective=mask&(~base['oncur'] if arm=='S-T' else np.ones(N,bool))
    ps=[];ss=[]
    for variant in VARIANTS:
        x,valid=signals_for(raws,refs,effective,arm,scope,variant,base['cal'],base['n1'],base['near'])
        pred=np.zeros((len(raws),*IMAGE_SHAPE),np.uint8)
        if valid.any():pred[valid]=predict(net,x[valid],effective,arm,imputer,scope,lev)
        scores=score_predictions(engine,pred,valid,cache,(ps[0],ss[0]) if ps else None)
        ps.append(pred);ss.append(scores)
    return np.stack(ss),np.stack(ps) if scope!='sim' else None


def classical_unit(cl,scope,raws,refs,mask,base,engine,cache):
    # S08 sim weighting uses the real development reference; sealed uses its own level reference.
    count=len(raws);ps=np.zeros((2,count,*IMAGE_SHAPE),np.uint8);ss=np.full((2,count),np.nan)
    valid=np.ones((2,count),bool);corrected=[]
    for i,(raw,ref) in enumerate(zip(raws,refs)):
        g=gain_if_defined(raw,ref,mask,base['near'])
        valid[1,i]=g is not None
        corrected.append(raw/g if g is not None else raw)
    corrected=np.stack(corrected)
    if mask.any():
        if scope=='sim':
            # Exact S08 fixed-reference operator applied to the sample-specific raw deltas.
            w=cl.weights(base['devref']);R=reconstruction_operator({'J':cl.jac,'w':w,'reg':cl.reg},mask)
            for v,delta in enumerate((raws-refs,corrected-refs)):
                js=np.flatnonzero(valid[v]);reco=R@delta[js][:,mask].T
                for col,i in enumerate(js):
                    ps[v,i]=otsu2_official(cl.aux.interpolateRecoToPixGrid(reco[:,col:col+1],cl.mesh),cl.scorer)
        else:
            # Group by identical reference; preserve the frozen N0 RHS solve path, cache both variants.
            groups={}
            for i,ref in enumerate(refs):groups.setdefault(ref.tobytes(),[]).append(i)
            for idx in groups.values():
                r=refs[idx[0]];js=[i for i in idx if valid[1,i]]
                w=cl.weights(r)
                ps[0,idx]=np.asarray(cl.predict_many(r,raws[idx],mask,weights=w))
                if js:ps[1,js]=np.asarray(cl.predict_many(r,corrected[js],mask,weights=w))
    ss[0]=score_predictions(engine,ps[0],valid[0],cache)
    ss[1]=score_predictions(engine,ps[1],valid[1],cache,(ps[0],ss[0]))
    return ss,ps if scope!='sim' else None


def emit_rows(arm,seed,scope,info,scores,keys,rows):
    for v,variant in enumerate(VARIANTS):
        for i,key in enumerate(keys):
            val=scores[v,i]
            row=dict(scope=scope,model=arm,arm=arm,seed=seed,variant=variant,mask_id=info['mask_id'],family=info['family'],k=info['k'],N_valid=info['N_valid'],official_ktc_score=float(val) if np.isfinite(val) else None,status='available' if np.isfinite(val) else 'missing_gain')
            if scope=='sim':row['sample_id']=key
            else:row.update(level=key[0],phantom=key[1],key=f'L{key[0]}_P{key[1]}')
            rows.append(row)


def write_if_new_csv(path,rows):
    # Completed exports are immutable. On resume, verify the new materialization against exact existing bytes.
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    data=frame.to_csv(index=False,float_format='%.16g').encode('utf-8')
    if path.exists():hard(path.read_bytes()==data,'Existing export differs '+str(path))
    else:atomic_bytes(path,data)


def evaluate_model(arm,seed,net,cl,base,engine,simcache,realcache,ident):
    mid=f'{arm}_s{seed}' if arm!='classical' else 'classical'
    unit=OUT/'units'/mid;unit.mkdir(parents=True,exist_ok=True)
    imputer=RevImputer(base['mu'],base['cov']) if arm=='IMP' else None
    rows={'sim':[],'level':[],'mask':[]};cases=base['keys'];pred_dir=OUT/'predictions'/mid;pred_dir.mkdir(parents=True,exist_ok=True)
    scores_dir=OUT/'scores'/mid;scores_dir.mkdir(parents=True,exist_ok=True)
    # 2 x 21 x 168 x 256 x 256 uint8 (~441 MiB CPU), no GPU storage of predictions.
    mask_pred=np.zeros((2,len(cases),len(base['infos']),*IMAGE_SHAPE),np.uint8)
    mask_available=np.zeros((2,len(cases),len(base['infos'])),bool)
    level_pred=np.zeros((2,len(cases),*IMAGE_SHAPE),np.uint8);level_available=np.zeros((2,len(cases)),bool)
    for scope in ('level','mask','sim'):
        infos=([dict(mask_id=f'LEVEL{l}',family='LEVEL',k=2*(l-1),N_valid=int(base['levels'][l].sum()),mask=base['levels'][l],level=l) for l in range(1,8)] if scope=='level' else base['infos'])
        for j,info in enumerate(infos):
            if scope=='sim':
                keys=base['ids'];raws=base['simraw'];refs=base['simref'];cache=simcache
            else:
                keys=[x for x in cases if scope!='level' or x[0]==info['level']]
                rawdict=base['released'] if scope=='level' else base['full']
                raws=np.stack([rawdict[k] for k in keys]);refs=np.stack([base['refs'][k[0]] for k in keys]);cache=[realcache[cases.index(k)] for k in keys]
            path=unit/f'{scope}_{info["mask_id"]}.npz'
            def compute():
                if arm=='classical':return classical_unit(cl,scope,raws,refs,info['mask'],base,engine,cache)
                return net_unit(net,arm,scope,raws,refs,info['mask'],info.get('level'),base,engine,cache,imputer)
            scores,pred=checkpoint(path,identity([ident,scope,info['mask_id']]),compute,len(keys),scope!='sim')
            emit_rows(arm,seed,scope,info,scores,keys,rows[scope])
            if scope=='level':
                ix=[cases.index(k) for k in keys];level_pred[:,ix]=pred;level_available[:,ix]=np.isfinite(scores)
            elif scope=='mask':mask_pred[:,:,j]=pred;mask_available[:,:,j]=np.isfinite(scores)
            if (j+1)%12==0 or j+1==len(infos):print(f'REV3_C_PROGRESS {mid} {scope}={j+1}/{len(infos)}',flush=True)
        # Exports are per model, seed and scope; D consumes explicit finite long rows.
        # Missing rows are in a separate file without score column, never represented as a zero score.
        frame=pd.DataFrame(rows[scope]);ok=frame.status.eq('available')
        write_if_new_csv(scores_dir/f'{scope}_scores.csv',frame.loc[ok])
        if (~ok).any():write_if_new_csv(scores_dir/f'{scope}_missing.csv',frame.loc[~ok].drop(columns='official_ktc_score'))
        if scope=='mask':
            for i,(l,p) in enumerate(cases):
                path=pred_dir/f'L{l}_P{p}.npz'
                data=dict(model=np.array(arm),seed=np.array(seed),key=np.array(f'L{l}_P{p}'),variants=np.array(VARIANTS),mask_ids=np.array([x['mask_id'] for x in base['infos']]),level_predictions=level_pred[:,i],mask_predictions=mask_pred[:,i],level_available=level_available[:,i],mask_available=mask_available[:,i],identity=np.array(ident))
                if path.exists():
                    with np.load(path,allow_pickle=False) as old:
                        hard(set(old.files)==set(data) and all(np.array_equal(old[k],v) for k,v in data.items()),'Sealed predictions changed '+str(path))
                else:atomic_npz(path,**data)
    model_prov=dict(status='COMPLETE_EVALUATION',identity=ident,model=arm,seed=seed,output_sha256={p.name:digest(p) for p in scores_dir.glob('*.csv')},prediction_sha256={p.relative_to(OUT).as_posix():digest(p) for p in pred_dir.glob('*.npz')})
    hard(len(model_prov['prediction_sha256'])==21,'Sealed NPZ coverage')
    dump_json(scores_dir/'provenance.json',model_prov)
    return {k:pd.DataFrame(v) for k,v in rows.items()}


def read_completed_model(arm,seed,ident):
    mid=f'{arm}_s{seed}' if arm!='classical' else 'classical';folder=OUT/'scores'/mid
    path=folder/'provenance.json'
    if not path.is_file():return None
    d=json_read(path);hard(d['identity']==ident and d['status']=='COMPLETE_EVALUATION','Completed model identity mismatch '+mid)
    for name,h in d['output_sha256'].items():hard(digest(folder/name)==h,'Completed score SHA mismatch '+name)
    hard(len(d['prediction_sha256'])==21,'Completed prediction coverage '+mid)
    for name,h in d['prediction_sha256'].items():hard(digest(OUT/name)==h,'Completed prediction SHA mismatch '+name)
    frames={}
    for scope,n in [('level',42),('mask',7056),('sim',201600)]:
        f=pd.read_csv(folder/f'{scope}_scores.csv',float_precision='round_trip')
        m=folder/f'{scope}_missing.csv'
        if m.is_file():
            q=pd.read_csv(m);q['official_ktc_score']=np.nan;f=pd.concat([f,q],ignore_index=True)
        hard(len(f)==n,'Completed score count '+mid+' '+scope)
        frames[scope]=f
    print('REV3_C_MODEL_CACHE_REUSED '+mid,flush=True)
    return frames


def summarize_frames(frames):
    per=[]
    for (arm,seed),parts in frames.items():
        for scope,frame in parts.items():
            for v in VARIANTS:
                sub=frame[frame.variant.eq(v)]
                slices={'all':sub}
                if scope=='sim':slices.update(seen_C_R=sub[sub.family.isin(('C','R'))],unseen_D_P=sub[sub.family.isin(('D','P'))])
                for sl,df in slices.items():
                    val=pd.to_numeric(df.official_ktc_score,errors='coerce');n=int(val.notna().sum());expected=len(df)
                    per.append(dict(model=arm,seed=seed,variant=v,scope=scope,slice=sl,n=n,n_expected=expected,status='complete' if n==expected else 'partial',mean_ktc=float(val.mean()) if n==expected and n else None,sum_ktc=float(val.sum()) if n==expected and n else None))
    per=pd.DataFrame(per);agg=[]
    for arm in ARMS:
        for v in VARIANTS:
            for scope,sl in [('sim','all'),('sim','seen_C_R'),('sim','unseen_D_P'),('level','all'),('mask','all')]:
                q=per[(per.model==arm)&(per.variant==v)&(per.scope==scope)&(per['slice']==sl)] if len(per) else per
                q=q[q.status.eq('complete')] if len(q) else q
                n=len(q); expected=1 if arm=='classical' else 3
                agg.append(dict(model=arm,variant=v,scope=scope,slice=sl,n_seeds=0 if arm=='classical' else n,n_runs=n,status='complete' if n==expected else 'partial' if n else 'missing',mean_ktc=float(q.mean_ktc.mean()) if n else None,sum_ktc=float(q.sum_ktc.mean()) if n else None,sd_across_seeds=float(q.mean_ktc.std(ddof=1)) if n>1 else None))
    return per,pd.DataFrame(agg)


def reference_checks(per,expected):
    rows=[]
    for r in per.itertuples(index=False):
        if r.scope!='level' or r.slice!='all' or pd.isna(r.mean_ktc):continue
        ref=expected.get((r.model,r.seed,r.variant));err=abs(r.mean_ktc-ref) if ref is not None else None
        status='REFERENCE NOT AVAILABLE TO SCRIPT' if ref is None else 'PASS' if err<=.001 else 'MISMATCH'
        mandatory=r.model in ('S-CA','S-B') and r.variant=='N0' and r.seed==42
        rows.append(dict(model=r.model,seed=r.seed,variant=r.variant,actual=r.mean_ktc,reference=ref,abs_error=err,tolerance=.001,mandatory=mandatory,status=status))
    for arm,ref in [('S-CA',.557),('S-B',.491)]:
        q=per[(per.model==arm)&(per.scope=='level')&(per.variant=='N0')&(per['slice']=='all')&per.status.eq('complete')]
        n=len(q);actual=float(q.mean_ktc.mean()) if n==3 else None;err=abs(actual-ref) if actual is not None else None
        rows.append(dict(model=arm,seed='mean3',variant='N0',actual=actual,reference=ref,abs_error=err,tolerance=.001,mandatory=True,status='missing' if n!=3 else 'PASS' if err<=.001 else 'MISMATCH'))
    return pd.DataFrame(rows)


def aggregate_tables(frames,out):
    for scope,keys in [('level',['model','seed','variant','level']),('mask',['model','seed','variant','mask_id','family','k','N_valid']),('sim',['model','seed','variant','mask_id','family','k','N_valid'])]:
        if not frames:continue
        allrows=pd.concat([p[scope] for p in frames.values()],ignore_index=True)
        allrows['official_ktc_score']=pd.to_numeric(allrows.official_ktc_score,errors='coerce')
        q=allrows.groupby(keys,dropna=False).official_ktc_score.agg(n='count',n_expected='size',mean_ktc='mean',sum_ktc='sum').reset_index()
        q.loc[q.n.ne(q.n_expected),['mean_ktc','sum_ktc']]=np.nan
        write_if_new_csv(out/f'{scope}_aggregate.csv',q)
    if frames:
        a=pd.concat([p['mask'] for p in frames.values()],ignore_index=True)
        a['official_ktc_score']=pd.to_numeric(a.official_ktc_score,errors='coerce')
        q=a.groupby(['model','seed','variant','key','level','phantom']).official_ktc_score.agg(n='count',n_expected='size',mean_ktc='mean',sum_ktc='sum').reset_index()
        q.loc[q.n.ne(q.n_expected),['mean_ktc','sum_ktc']]=np.nan
        write_if_new_csv(out/'per_phantom_mask_aggregate.csv',q)


def format_rows(df):
    for r in df.to_dict('records'):
        print(' | '.join(f'{k}={v:.4f}' if isinstance(v,(float,np.floating)) and np.isfinite(v) else f'{k}=N/A' if v is None or (isinstance(v,(float,np.floating)) and not np.isfinite(v)) else f'{k}={v}' for k,v in r.items()),flush=True)


def selftest():
    # New N1 extension and gain/zero-observation handling, independent of sealed data.
    ref=np.ones(N);raw=ref*1.25;m=np.ones(N,bool);near=m.copy()
    assert gain_if_defined(raw,ref,m,near)==1.25
    assert gain_if_defined(raw,ref,m,np.zeros(N,bool)) is None
    assert gain_if_defined(raw,ref,np.zeros(N,bool),near)==1.
    p=dict(mu=np.zeros(N),sd=np.ones(N),a=0.,b=1.)
    x,valid=signals_for(raw[None],ref[None],m,'S-CA','sim','N1',{'S-CA':p},{'S-CA':p},near)
    assert valid.all() and np.allclose(x,0)
    a=RevImputer(np.arange(N,dtype=float),np.eye(N));a.fit_mask(np.zeros(N,bool))
    assert np.array_equal(a.fill(np.zeros((1,N)))[0],a.mu)
    # Analytic conditional mean: C00=2, C10=0.5; observe x0=4 at mu0=0.
    # Expected missing x1 = mu1 + 0.5/2 * 4 = 2; all other means unchanged.
    cov=np.eye(N);cov[0,0]=2.;cov[0,1]=cov[1,0]=.5
    a=RevImputer(np.arange(N,dtype=float),cov)
    obs=np.zeros(N,bool);obs[0]=True;signal=np.zeros((2,N));signal[:,0]=[4.,-4.]
    a.fit_mask(obs);filled=a.fill(signal);expected=np.broadcast_to(a.mu,(2,N)).copy();expected[:,0]=signal[:,0];expected[:,1]=[2.,0.]
    assert np.allclose(filled,expected,rtol=0,atol=1e-12)
    a.fit_mask(np.ones(N,bool));assert np.array_equal(a.fill(signal),signal)
    del a,cov
    # FCUNet CUDA batch-32 vs duplicate batch-32 on synthetic input.
    # Source already uses FP16 CUDA, not a newly migrated float64 computation.
    torch.manual_seed(42);net=FCUNet().cuda().eval();x=np.zeros((BATCH,N),np.float64)
    pred=rev_predict_batch(net,x,m,'S-CA');single=infer32(net,x[0],m)
    assert pred.shape==(BATCH,*IMAGE_SHAPE) and np.array_equal(pred[0],pred[1])
    assert np.array_equal(single,pred[0]),'Batch vs duplicate batch prediction mismatch'
    del net;torch.cuda.empty_cache()
    print('REV3_C_SELF_TEST_PASS',flush=True)


def preflight():
    hard(ROOT.joinpath('RUN_REGISTRY.md').is_file(),'Registry missing')
    hard('D-REV3: Tuan 2026-12-02 requests seeds 43 and 44' in (ROOT/'RUN_REGISTRY.md').read_text('utf-8'),'REV3 seed override absent from registry')
    base=prepare_base(False);expected=references();found,missing=inventory()
    # Check architectures using CPU loading, no inference, no sealed MAT parsing.
    unsupported=[]
    for (arm,seed),info in found.items():
        ck=torch.load(info['path'],map_location='cpu',weights_only=False)
        actual='S-CA' if arm=='IMP' else arm
        hard(str(ck.get('arm','')).upper().replace('_','-')==actual and int(ck.get('seed',-1))==seed,'Checkpoint identity mismatch')
        n_in=int(ck['model']['fc.weight'].shape[1]);expected_in=2363 if arm=='LC' else 2356 if arm=='NM' else 4712
        if n_in!=expected_in:
            unsupported.append((arm,seed))
            missing.append(dict(model=arm,seed=seed,status='missing',reason=f'unsupported input encoding {n_in}, expected {expected_in}; training source required',run=info['rel']))
            print(f'MISSING {arm}_s{seed} unsupported_input_encoding={n_in} expected={expected_in}',flush=True)
        else:
            probe=FCUNet()
            if n_in!=4712:probe.fc=nn.Linear(n_in,4096)
            probe.load_state_dict(ck['model'],strict=True);del probe
        del ck
    for k in unsupported:del found[k]
    scorer_preflight(load_vendor()[3]);imputation_equivalence(base);print(f'REV3_C_PREFLIGHT_PASS available={len(found)} missing={len(missing)}',flush=True)
    return base,expected,found,missing


def clean_records(df):
    return json.loads(df.to_json(orient='records',double_precision=15))


def registry(status):
    p=ROOT/'RUN_REGISTRY.md';old=p.read_text('utf-8')
    if f'| {RUN_NAME} |' in old:
        with p.open('a',encoding='utf-8') as f:f.write(f'\n- {RUN_NAME} resume snapshot: {status}, {utc()}. Prior registry row preserved.\n');f.flush();os.fsync(f.fileno())
        return
    header='| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |'
    hard(header in old,'Registry header mismatch')
    line=f'| {RUN_NAME} | REV3-C post hoc evaluation | {SCRIPT_REL}@{digest(Path(__file__))} | {INPUTS[SIM_REL+"/split.csv"]} | 42,43,44 | 04_runs/{RUN_NAME}/ | {status} | {utc()[:10]} |\n'
    # Append once, never rewrite registry (training processes may also append).
    with p.open('a',encoding='utf-8') as f:f.write(('' if old.endswith('\n') else '\n')+line);f.flush();os.fsync(f.fileno())


def early_reference_guard(base,found,expected,engine,realcache,base_id):
    means={}
    for arm in ('S-CA','S-B'):
        for seed in SEEDS:
            if (arm,seed) not in found:continue
            info=found[(arm,seed)];ident=identity([base_id,arm,seed,info['sha']]);mid=f'{arm}_s{seed}'
            unit=OUT/'units'/mid;unit.mkdir(parents=True,exist_ok=True)
            net=None;values=[]
            for l in range(1,8):
                path=unit/f'level_LEVEL{l}.npz';keys=[(l,i) for i in range(1,4)]
                if not path.exists() and net is None:net=model_load(arm,seed,info)
                raws=np.stack([base['released'][k] for k in keys]);refs=np.stack([base['refs'][l]]*3)
                caches=[realcache[base['keys'].index(k)] for k in keys]
                def compute():return net_unit(net,arm,'level',raws,refs,base['levels'][l],l,base,engine,caches,None)
                scores,_=checkpoint(path,identity([ident,'level',f'LEVEL{l}']),compute,3,True)
                values.extend(scores[0])
            mean=float(np.mean(values));means[arm,seed]=mean;ref=expected[arm,seed,'N0'];err=abs(mean-ref)
            print(f'EARLY_REFERENCE {mid} actual={mean:.10f} frozen={ref:.10f} abs_error={err:.10f}',flush=True)
            if seed==42:hard(err<=.001,'Mandatory exact seed-42 parity failure '+mid)
            if net is not None:del net;torch.cuda.empty_cache()
        if all((arm,s) in means for s in SEEDS):
            mean=float(np.mean([means[arm,s] for s in SEEDS]));ref=.557 if arm=='S-CA' else .491
            print(f'EARLY_REFERENCE {arm} mean3={mean:.10f} rounded_reference={ref:.3f} abs_error={abs(mean-ref):.10f}',flush=True)
            hard(abs(mean-ref)<=.001,'Mandatory three-seed parity failure '+arm)


def run(resume):
    started=utc();tic=time.perf_counter()
    hard(not OUT.exists() or resume,'Run already exists; use --resume')
    hard(not resume or OUT.is_dir(),'Resume requires existing run')
    if not OUT.exists():OUT.mkdir(parents=True)
    guard=OUT/'ACTIVE_EVALUATION.lock'
    try:fd=os.open(guard,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('Evaluation lock present: do not launch concurrent evaluation; verify process before recovery')
    with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(str(os.getpid())+' '+utc()+'\n')
    try:
        # Snapshot complete training runs at start only; later completions are included on --resume.
        _,expected,found,missing=preflight();selftest()
        base=prepare_base(True)
        # The base lock excludes changing training inventory, but includes immutable historical references.
        static={k:v for k,v in INPUTS.items() if not re.match(r'04_runs/EAG_(?:S_(?:S-CA|S-B|S-T)_s|REV2_C_(?:GA|GACA)_s|REV_B_(?:LC|PA)_s|REV3_B_)',k)}
        base_id=identity({'inputs':static,'script_sha256':digest(Path(__file__)),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'assumptions':ASSUMPTIONS})
        lock=OUT/'base_lock.json';lockvalue=dict(identity=base_id,inputs=static,script_sha256=digest(Path(__file__)))
        if lock.exists():hard(json_read(lock)==lockvalue,'Resume base lock mismatch')
        else:dump_json(lock,lockvalue)
        out=OUT if not any((OUT/n).exists() for n in ('provenance.json','summary.json','per_seed_summary.csv','model_summary.csv','reference_validation.csv','NUMBER_TRACE.md')) else OUT/('resume_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        if out!=OUT:out.mkdir()
        engine=FastKTC()
        # Cache all GT statistics once across all networks/variants, CPU (~1.9 GB RAM).
        simcache=[engine.truth_cache(t) for t in base['simgt']];realcache=[engine.truth_cache(t) for t in base['truths']]
        early_reference_guard(base,found,expected,engine,realcache,base_id)
        # Classical is computed once and reused from checkpoint on future invocations.
        frames={};vendor=load_vendor();cid=identity([base_id,'classical'])
        cached=read_completed_model('classical',0,cid)
        if cached is None:
            cl=Classical(base['inj'],base['mpat'],*vendor[:3],vendor[3],vendor[4])
            cached=evaluate_model('classical',0,None,cl,base,engine,simcache,realcache,cid)
            del cl;gc.collect()
        frames[('classical',0)]=cached
        for (arm,seed),info in found.items():
            random.seed(seed);np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            ident=identity([base_id,arm,seed,info['sha']])
            cached=read_completed_model(arm,seed,ident)
            if cached is None:
                net=model_load(arm,seed,info)
                cached=evaluate_model(arm,seed,net,None,base,engine,simcache,realcache,ident)
                del net;torch.cuda.empty_cache();gc.collect()
            frames[(arm,seed)]=cached
        per,agg=summarize_frames(frames);checks=reference_checks(per,expected)
        write_if_new_csv(out/'per_seed_summary.csv',per);write_if_new_csv(out/'model_summary.csv',agg)
        write_if_new_csv(out/'reference_validation.csv',checks)
        write_if_new_csv(out/'missing_models.csv',pd.DataFrame(missing,columns=['model','seed','status','reason','run']))
        aggregate_tables(frames,out)
        prediction_index=[]
        for arm,seed in frames:
            mid=f'{arm}_s{seed}' if arm!='classical' else 'classical'
            for l,p in base['keys']:
                rel=f'predictions/{mid}/L{l}_P{p}.npz'
                hard((OUT/rel).is_file(),'Missing prediction export '+rel)
                prediction_index.append(dict(model=arm,seed=seed,key=f'L{l}_P{p}',level=l,phantom=p,relative_path=rel,variants='N0,N1',mask_count=168))
        write_if_new_csv(out/'prediction_index.csv',prediction_index)
        bad=checks.mandatory.eq(True)&checks.status.eq('MISMATCH')
        incomplete=bool(missing) or not agg.status.eq('complete').all()
        status='PARITY_FAIL' if bad.any() else 'PARTIAL' if incomplete else 'COMPLETE'
        # Recheck all input hashes before recording result. Never write to an input run.
        for rel,sha in INPUTS.items():
            hard(digest(ROOT/rel)==sha,'Input mutated '+rel)
        elapsed=time.perf_counter()-tic
        summary=dict(run_name=RUN_NAME,status=status,evaluated_model_seed_count=len(frames)-1,classical_evaluated=True,missing=missing,per_seed=clean_records(per),aggregate=clean_records(agg),reference_checks=clean_records(checks),elapsed_seconds=elapsed,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),imputation_backend=IMPUTATION_BACKEND,imputation_gpu_diagnostic=IMPUTATION_DIAGNOSTIC,assumptions=ASSUMPTIONS)
        dump_json(out/'summary.json',summary)
        trace=['# NUMBER_TRACE — REV3-C','All numbers trace to model/seed/scope long CSVs and immutable units; per_seed_summary.csv, model_summary.csv, reference_validation.csv and aggregate CSVs derive from those rows.','']
        for name,df in [('per_seed_summary.csv',per),('model_summary.csv',agg),('reference_validation.csv',checks)]:
            trace.append('## '+name)
            for i,row in enumerate(df.to_dict('records'),2):trace.append(f'- CSV row {i}: '+str(row))
        trace.append(f'- Actual elapsed seconds: {elapsed:.8f}; source perf_counter, this invocation.')
        atomic_bytes(out/'NUMBER_TRACE.md',('\n'.join(trace)+'\n').encode('utf-8'))
        # Record output checksums (including all checkpoint files and sealed per-phantom NPZs).
        outputs={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file() and p!=guard and p!=out/'provenance.json'}
        prov=dict(run_name=RUN_NAME,status=status,analysis_type='post hoc (REV3), no model selection on sealed data',script_sha256=digest(Path(__file__)),script_path=SCRIPT_REL,start_utc=started,end_utc=utc(),input_sha256=INPUTS,output_sha256=outputs,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,batch=BATCH,allocator_limit_bytes=7*1024**3,elapsed_seconds=elapsed,training=False,assumptions=ASSUMPTIONS,base_identity=base_id,frozen_inputs_modified=False,imputation_backend=IMPUTATION_BACKEND,imputation_gpu_diagnostic=IMPUTATION_DIAGNOSTIC,original_script_sha256='e61d16b1c19965ab9fe8fb3fe849f94c56bb5adc32393b523d1bc1aee50e6a8e')
        dump_json(out/'provenance.json',prov)
        registry('FAIL' if bad.any() else 'PARTIAL' if incomplete else 'PASS')
        print('=== REV3 SUMMARY EAG_REV3_C_eval ===',flush=True)
        print(f'evaluated_model_seed_count={len(frames)-1} classical=1 missing={len(missing)}',flush=True)
        for r in missing:print('MISSING',r,flush=True)
        print('PER_SEED');format_rows(per);print('AGGREGATE');format_rows(agg);print('REFERENCE_VALIDATION');format_rows(checks)
        print(f'elapsed_seconds={time.perf_counter()-tic:.4f} evaluation_and_export_seconds={elapsed:.4f} peak_cuda_allocated_GiB={torch.cuda.max_memory_allocated()/1024**3:.4f} peak_cuda_reserved_GiB={torch.cuda.max_memory_reserved()/1024**3:.4f}',flush=True)
        hard(not bad.any(),'Mandatory reference parity failed; results preserved, no tolerance changes')
        print(f'REV3_C_RUN_COMPLETE status={status} output={out}',flush=True)
    finally:guard.unlink(missing_ok=True)


def main():
    ap=argparse.ArgumentParser();group=ap.add_mutually_exclusive_group();group.add_argument('--self-test',action='store_true');group.add_argument('--preflight',action='store_true');group.add_argument('--resume',action='store_true');a=ap.parse_args()
    hard(torch.cuda.is_available(),'CUDA required; no CPU fallback')
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,7*1024**3/total),0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    print(f'torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} device=cuda batch={BATCH} allocator_cap_GiB=7',flush=True)
    print('REV3_C_HF1 imputation_backend=FROZEN_E3_CPU',flush=True)
    if a.self_test:selftest()
    elif a.preflight:preflight()
    else:run(a.resume)


if __name__=='__main__':main()
