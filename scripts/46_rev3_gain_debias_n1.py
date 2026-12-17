#!/usr/bin/env python3
# REV3-D separate post hoc gain-debias sensitivity, no model training or selection.
# Assumption: A2 uses full measured reference and near channels with nonzero reference; b_incl uses the identical channels with nonzero FEM reference required. N1 gain uses actual level mask, and training uses all channels. No old run or published uncertainty is changed.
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
from scipy.special import ndtr,ndtri
import tempfile
sys.dont_write_bytecode=True
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
RUN_NAME='EAG_REV3_D_gain_debias_N1'
OUT=ROOT/'04_runs'/RUN_NAME
SCRIPT_REL='03_scripts/46_rev3_gain_debias_n1.py'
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



INPUTS={}
BOOTS=10000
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

def training_rel(arm,seed):
    if arm=='IMP': arm='S-CA'
    if arm in S_ARMS: return f'04_runs/EAG_S_{arm}_s{seed}'
    if seed==42 and arm in ('GA','GACA'): return f'04_runs/EAG_REV2_C_{arm}_s42'
    if seed==42 and arm in ('LC','PA'): return f'04_runs/EAG_REV_B_{arm}_s42'
    return f'04_runs/EAG_REV3_B_{arm}_s{seed}'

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

C='04_runs/EAG_REV3_C_eval'
D='04_runs/EAG_REV3_D_stats/resume_001'
A='04_runs/EAG_REV3_A2_gain'
H='04_runs/EAG_REV3_D_uncertainty_HF2'
C_SHA='78676111e3425316a27109e81c71aec6d18ceed8ef4626c39754f816dd40cf84'
D_SHA='f34c56fe59a6712d58e6a53b42b15ad1aedf74fa30374c94fb861f96d45fd563'
A_SHA='e54b672e245686356aa1fa36cbeb8e35b3c21de00a42e2f7c0d25a84e1cc92d5'
H_SHA='9fe5df5617b62948f91838bf833ae309af64ccb5a08210c3fb0f3b4436297f26'
KEYS=[(l,p) for l in range(1,8) for p in range(1,4)]
CASES=[f'L{l}_P{p}' for l,p in KEYS]
DEV_KEYS=[f'DEV_P{p}' for p in range(1,5)]
SCENARIOS={'baseline_N1':'frozen C N1; b=0 control', 'S1':'oracle inclusion-only correction; refit development R1', 'S2':'oracle inclusion-only correction; frozen N1 R1', 'S3':'contains FEM reference-scale offset; oracle A2 correction; refit development R1'}
TOL=.001

def frozen_csv(folder, name, prov, root_folder=None):
    rel=folder+'/'+name
    key=Path(rel).relative_to(root_folder or folder).as_posix()
    return pd.read_csv(track(rel,prov['output_sha256'][key]),float_precision='round_trip')

def preflight():
    hard(Path(__file__).resolve()==(ROOT/SCRIPT_REL).resolve(),'Install exact script path')
    hard(not OUT.exists(),'Output exists; never overwrite')
    hard(not (ROOT/C/'ACTIVE_EVALUATION.lock').exists(),'C active lock')
    oldreg=(ROOT/'RUN_REGISTRY.md').read_bytes()
    hard(b'| RUN_NAME |' in oldreg and f'| {RUN_NAME} |'.encode() not in oldreg,'Registry collision or invalid schema')
    for rel,h in [('03_scripts/39a_rev3_evaluate.py',C_SHA),('03_scripts/40_rev3_stats.py',D_SHA),('03_scripts/36_rev3_chain_gain.py',A_SHA),('03_scripts/40b_rev3_uncertainty_hf2.py',H_SHA)]:track(rel,h)
    lock=json_read(track(C+'/base_lock.json'));hard(lock['script_sha256']==C_SHA,'C base script')
    candidates=[ROOT/C]+sorted(p for p in (ROOT/C).glob('resume_*') if p.is_dir())
    candidates=[p for p in candidates if (p/'provenance.json').is_file() and (p/'summary.json').is_file()]
    hard(bool(candidates),'C final snapshot missing');cbase=candidates[-1].relative_to(ROOT).as_posix()
    cp=json_read(track(cbase+'/provenance.json'));hard(cp['script_sha256']==C_SHA and cp['base_identity']==lock['identity'] and cp['status'] in ('COMPLETE','PARTIAL'),'C provenance identity')
    csum=json_read(track(cbase+'/summary.json',cp['output_sha256'][Path(cbase+'/summary.json').relative_to(C).as_posix()]))
    hard(csum['evaluated_model_seed_count']==30 and csum['classical_evaluated'] and not csum['missing'],'C model coverage')
    checks=[r for r in csum['reference_checks'] if r['mandatory']];hard(len(checks)==4 and all(r['status']=='PASS' for r in checks),'C mandatory references')
    dp=json_read(track(D+'/provenance.json'));hard(dp['script_sha256']==D_SHA and dp['status'] in ('PARTIAL','COMPLETE'),'D provenance')
    contrasts=frozen_csv(D,'primary_contrasts.csv',dp)
    hp=json_read(track(H+'/provenance.json'));hard(hp['script_sha256']==H_SHA and hp['status']=='COMPLETE','HF2 completion')
    hc=frozen_csv(H,'uncertainty_combined.csv',hp);hard(len(hc)==1 and hc.iloc[0].status=='complete' and float(hc.iloc[0].n_available)==7 and f'{float(hc.iloc[0].u_c):.4f}'=='0.0596','Published uncertainty identity')
    ap=json_read(track(A+'/provenance.json'));hard(ap['script_sha256']==A_SHA,'A2 source identity')
    bias=frozen_csv(A,'estimator_bias.csv',ap);hard(len(bias)==21 and set(bias.phantom)==set(CASES) and not bias.phantom.duplicated().any(),'A2 21 phantom coverage')
    bias=bias.set_index('phantom').reindex(CASES)
    for rel in (S_R1_REL,S_MOMENTS_REL,D2_R1_REL,VENDOR_REL+'/KTCScoring.py',VENDOR_REL+'/Mesh_sparse.mat'):
        track(rel,SOURCE_SHAS[rel])
    for n in ('KTCFwd.py','KTCMeshing.py','KTCRegularization.py','KTCAux.py'):track(VENDOR_REL+'/'+n)
    done=json_read(track('04_runs/EAG_REV2_A_gain/DONE.json'));hard(done['status']=='COMPLETE','Classes run status')
    track(CLASSES_REL,done['output_sha256']['classes.csv'])
    inj,mpat,devref,dev=dev_inputs();near=load_class_flags(inj,mpat);levels=fixed_masks(inj,mpat)
    cal=r1_frozen()[0];n1=fit_n1(dev,devref,near,cal)
    manifest,msha=parse_manifest();track(SEALED_MANIFEST_REL,msha)
    primary,truth,full=sealed_names()
    # Full references are needed to reproduce A2 (not full targets for N1).
    names=primary+truth+[x for x in full if x.endswith('/ref.mat')]
    for name in names:
        hard(name in manifest,'Missing sealed manifest record '+name);track(KTC_REL+'/'+name,manifest[name],sealed=True)
    released,refs=released_data(inj,mpat,levels)
    fullrefs={}
    for l in range(1,8):
        f=sealed_mat(f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{l}/ref.mat',('Uelref','Injref','Mpat'))
        hard(np.array_equal(f['Injref'],inj) and np.array_equal(f['Mpat'],mpat),'A2 full ref protocol mismatch')
        fullrefs[l]=v2356(f['Uelref'],'A2 full reference')
    hom=v2356(np.load(track(A+'/sim_cache/Uhom.npy'),allow_pickle=False),'A2 Uhom')
    sample=loadmat(track(SIM_REL+'/sample_000742.mat'),variable_names=('Uref',))
    sr=v2356(sample['Uref'],'S03 Uref');hard(np.max(np.abs(hom-sr))/max(np.max(abs(sr)),1e-30)<1e-9,'A2 homogeneous FEM parity')
    bs={};biasrows=[]
    for name in DEV_KEYS+CASES:
        ref=devref if name.startswith('DEV_') else fullrefs[int(name[1])]
        sim=v2356(np.load(track(A+'/sim_cache/'+name+'_T1.npy'),allow_pickle=False),'A2 '+name)
        use=near&(ref!=0);hard(use.any() and np.all(hom[use]!=0),'A2 denominator invalid '+name)
        b0=float(np.median(sim[use]/hom[use])-1);b1=float(np.median(sim[use]/ref[use])-1);scale=float(np.median(hom[use]/ref[use]))
        hard(np.isfinite([b0,b1,scale]).all() and min(1+b0,1+b1)>0,'Invalid bias '+name)
        if name in CASES:hard(abs(b1-float(bias.loc[name,'bias']))<=1e-9 and abs(1+b1-float(bias.loc[name,'g_hat']))<=1e-9,'A2 bias CSV parity '+name)
        bs[name]=(b0,b1);biasrows.append(dict(key=name,cohort='development' if name in DEV_KEYS else 'evaluation',b_incl=b0,b_A2=b1,median_Uhom_over_measured_ref=scale,n_near=int(use.sum())))
    vals=np.array([bs[k] for k in CASES]);s=vals[:,0];a=vals[:,1]
    stats=dict(b_incl_mean=float(s.mean()),b_incl_min=float(s.min()),b_incl_max=float(s.max()),b_incl_sd=float(s.std(ddof=0)),b_A2_mean=float(a.mean()),b_A2_min=float(a.min()),b_A2_max=float(a.max()),b_A2_sd=float(a.std(ddof=0)),reference_scale_median=float(np.median([r['median_Uhom_over_measured_ref'] for r in biasrows if r['cohort']=='evaluation'])))
    for k,target in [('b_incl_mean',.0025),('b_incl_min',-.018),('b_incl_max',.043),('b_incl_sd',.0112),('b_A2_mean',.0717),('b_A2_min',.040),('b_A2_max',.113),('reference_scale_median',1.0557)]:hard(abs(stats[k]-target)<=.001,f'Director bias summary mismatch {k}: {stats[k]:.12g} vs {target}')
    print('REV3_D_DEBIAS_A2_PARITY_PASS rows=21 tolerance=1e-9',flush=True);print('REV3_D_DEBIAS_BIAS_SUMMARY',stats,flush=True)
    frozen={};models={};pred={}
    for seed in (0,*SEEDS):
        arm='classical' if seed==0 else 'S-CA';mid=arm if seed==0 else f'{arm}_s{seed}';folder=C+'/scores/'+mid
        rel=folder+'/provenance.json';mp=json_read(track(rel,cp['output_sha256'][Path(rel).relative_to(C).as_posix()]))
        hard(mp['status']=='COMPLETE_EVALUATION' and mp['model']==arm and mp['seed']==seed,'C model provenance '+mid)
        rel=folder+'/level_scores.csv';frame=pd.read_csv(track(rel,mp['output_sha256']['level_scores.csv']),float_precision='round_trip');hard(INPUTS[rel]==cp['output_sha256'][Path(rel).relative_to(C).as_posix()],'C score SHA')
        hard(len(frame)==42 and not frame.duplicated(['variant','key']).any() and set(frame.variant)=={'N0','N1'} and set(frame.key)==set(CASES),'C score coverage '+mid)
        for v in VARIANTS:
            z=frame[frame.variant==v].set_index('key').reindex(CASES).official_ktc_score.to_numpy(float);hard(np.isfinite(z).all(),'C nonfinite score');frozen[seed,v]=z
        pred[seed]=[]
        for name in CASES:
            rel=C+'/predictions/'+mid+'/'+name+'.npz';key=Path(rel).relative_to(C).as_posix();path=track(rel,mp['prediction_sha256'][key]);hard(INPUTS[rel]==cp['output_sha256'][key],'C prediction SHA')
            with np.load(path,allow_pickle=False) as z:
                hard(z['model'].item()==arm and z['seed'].item()==seed and z['key'].item()==name and z['identity'].item()==mp['identity'] and z['variants'].tolist()==list(VARIANTS) and z['level_available'].tolist()==[True,True],'C prediction identity '+name)
                img=label_image(z['level_predictions'][1],name);pred[seed].append(img.copy())
        if seed:
            folder=training_rel(arm,seed);state=json_read(track(folder+'/status.json'));hard(state['status']=='ST_HARD_PASS' and int(state['epochs_completed'])==40 and int(state['seed'])==seed and str(state['arm']).upper().replace('_','-')==arm,'Checkpoint training status')
            rel=folder+'/best.pt';path=track(rel,state['best_checkpoint_sha256']);hard(cp['input_sha256'][rel]==INPUTS[rel],'C checkpoint SHA');models[seed]={'path':path}
    def means(v):
        x=np.mean([frozen[s,v] for s in SEEDS],axis=0);y=frozen[0,v];return float(x.mean()),float(y.mean()),float((x-y).mean())
    n0=means('N0');n1m=means('N1')
    for got,want in zip(n1m,(.532767,.491264,.041503)):hard(abs(got-want)<=1e-6,'Director N1 baseline mismatch')
    hard(abs(n0[2]-.066096)<=1e-6,'Director N0 baseline mismatch')
    for v,m in [('N0',n0),('N1',n1m)]:
        q=contrasts[(contrasts.scope=='level')&(contrasts.variant==v)&(contrasts.left=='S-CA')&(contrasts.right=='classical')];hard(len(q)==1 and abs(float(q.iloc[0]['mean'])-m[2])<1e-10,'C/D contrast parity')
    for rel,h in INPUTS.items():
        for src in (lock['inputs'],cp['input_sha256'],dp['input_sha256'],ap['input_sha256']):
            if rel in src:hard(src[rel]==h,'Frozen shared input SHA mismatch '+rel)
    print('REV3_D_DEBIAS_PREFLIGHT_PASS A2=21/21 bias_cache=25 baseline_scores=84 published_uc_unchanged=YES',flush=True)
    return dict(inj=inj,mpat=mpat,devref=devref,dev=dev,near=near,levels=levels,cal=cal,n1=n1,released=released,refs=refs,bs=bs,biasrows=biasrows,stats=stats,frozen=frozen,models=models,pred=pred,n0=n0,n1m=n1m,contrasts=contrasts,manifest=manifest,oldreg=oldreg)


def corrected_raw(raw,ref,mask,near,b):
    g=gain_if_defined(raw,ref,mask,near);hard(g is not None,'Undefined actual N1 gain')
    u=(raw/g)*(1+b)
    hard(np.isfinite(u[mask]).all(),'Debiased retained voltages nonfinite')
    return u,float(g)


def refit_debiased(base,index):
    # Same standardized residual mean and population SD as fit_n1; only input voltages changed.
    p=base['cal']['S-CA'];mu,sd=p['mu'],p['sd'];ref=base['devref'];mask=np.ones(N,bool)
    z=np.stack([(norm_p1(corrected_raw(base['dev'][i],ref,mask,base['near'],base['bs'][f'DEV_P{i}'][index])[0],ref)-mu)/sd for i in range(1,5)])
    a,b=float(z.mean()),float(z.std(ddof=0));hard(np.isfinite([a,b]).all() and b>1e-12,'Debiased dev fit invalid')
    return {'S-CA':dict(a=a,b=b,mu=mu,sd=sd)}


def run(base):
    start=utc();tic=time.perf_counter();vendor=load_vendor();scorer_preflight(vendor[3]);engine=FastKTC()
    caches=[]
    for l,p in KEYS:
        truth=label_image(sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{l}/{p}_true.mat',('truth',))['truth'],f'L{l}_P{p}')
        caches.append(engine.truth_cache(truth))
    for seed in (0,*SEEDS):
        scored=score_predictions(engine,np.stack(base['pred'][seed]),np.ones(21,bool),caches)
        hard(np.max(abs(scored-base['frozen'][seed,'N1']))<=1e-10,'Frozen N1 prediction re-score mismatch')
    pars={'baseline_N1':base['n1'],'S1':refit_debiased(base,0),'S2':base['n1'],'S3':refit_debiased(base,1)}
    calibrated=[]
    for scen,p in pars.items():calibrated.append(dict(scenario=scen,a=p['S-CA']['a'],b=p['S-CA']['b'],n_dev=4,refit=scen in ('S1','S3')))
    corrected={s:[] for s in SCENARIOS};gains=[]
    for name,(l,p) in zip(CASES,KEYS):
        raw,ref,mask=base['released'][l,p],base['refs'][l],base['levels'][l]
        bi,ba=base['bs'][name]
        for scen,b in [('baseline_N1',0.),('S1',bi),('S2',bi),('S3',ba)]:
            u,g=corrected_raw(raw,ref,mask,base['near'],b);corrected[scen].append(u)
            if scen=='baseline_N1':gains.append(g)
    for s in corrected:corrected[s]=np.stack(corrected[s])
    # b=0 must pass all 84 cases before any S1-S3 inference or reconstruction.
    cl=Classical(base['inj'],base['mpat'],*vendor[:3],vendor[3],vendor[4]);scores={s:{} for s in SCENARIOS};parity=[]
    def check_control(seed,arr,images):
        want=base['frozen'][seed,'N1'];err=np.abs(arr-want)
        for i,name in enumerate(CASES):parity.append(dict(seed=seed,model='classical' if seed==0 else 'S-CA',key=name,frozen_score=want[i],replay_score=arr[i],abs_error=err[i],changed_pixels=int(np.count_nonzero(images[i]!=base['pred'][seed][i]))))
        hard(np.isfinite(err).all() and np.max(err)<=TOL,f'N1 b=0 control failed seed={seed} max_abs={np.max(err)}')
    clpred=[]
    for l in range(1,8):
        ix=slice(3*(l-1),3*l);mask=base['levels'][l];ref=base['refs'][l];raws=np.stack([base['released'][l,p] for p in range(1,4)]);refs=np.stack([ref]*3)
        ss,ps=classical_unit(cl,'level',raws,refs,mask,base,engine,caches[ix]);clpred.extend(ps[1]);
    clpred=np.stack(clpred);cs=score_predictions(engine,clpred,np.ones(21,bool),caches);check_control(0,cs,clpred);scores['baseline_N1'][0]=cs
    def network(seed,scen):
        random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        net=model_load('S-CA',seed,base['models'][seed]);preds=[]
        for l in range(1,8):
            ix=slice(3*(l-1),3*l);mask=base['levels'][l];ref=base['refs'][l]
            if scen=='baseline_N1':
                raws=np.stack([base['released'][l,p] for p in range(1,4)]);refs=np.stack([ref]*3)
                x,valid=signals_for(raws,refs,mask,'S-CA','level','N1',base['cal'],base['n1'],base['near']);hard(valid.all(),'Baseline N1 undefined')
            else:x=np.stack([r1_signal(u,ref,mask,'S-CA',pars[scen]) for u in corrected[scen][ix]])
            preds.extend(infer32(net,signal,mask) for signal in x)
        del net;gc.collect();torch.cuda.empty_cache()
        imgs=np.stack(preds);arr=score_predictions(engine,imgs,np.ones(21,bool),caches);return arr,imgs
    for seed in SEEDS:
        arr,imgs=network(seed,'baseline_N1');check_control(seed,arr,imgs);scores['baseline_N1'][seed]=arr
    hard(len(parity)==84,'Baseline control coverage')
    print(f'REV3_D_DEBIAS_BASELINE_PASS rows=84 max_abs={max(r["abs_error"] for r in parity):.12g}',flush=True)
    for scen in ('S1','S2','S3'):
        # S1 and S2 use identical corrected raw classical voltages, no R1.
        if scen=='S2':scores[scen][0]=scores['S1'][0].copy()
        else:
            imgs=[]
            for l in range(1,8):
                ix=slice(3*(l-1),3*l);ref=base['refs'][l];mask=base['levels'][l]
                imgs.extend(cl.predict_many(ref,corrected[scen][ix],mask,weights=cl.weights(ref)))
            scores[scen][0]=score_predictions(engine,np.stack(imgs),np.ones(21,bool),caches)
        for seed in SEEDS:
            scores[scen][seed],_=network(seed,scen)
            print(f'REV3_D_DEBIAS_PROGRESS scenario={scen} seed={seed} cases=21/21',flush=True)
    # Report baseline from frozen C, not a rounded or replayed substitute.
    scores['baseline_N1']={s:base['frozen'][s,'N1'] for s in (0,*SEEDS)}
    rows=[];per=[];seedrows=[]
    for scen in SCENARIOS:
        sa=np.mean([scores[scen][s] for s in SEEDS],axis=0);cb=scores[scen][0];delta=sa-cb;ci,_=bootstrap(delta)
        if scen=='baseline_N1':
            r=base['contrasts'];r=r[(r.scope=='level')&(r.variant=='N1')&(r.left=='S-CA')&(r.right=='classical')].iloc[0]
            for k in ('mean','percentile_lo','percentile_hi','bca_lo','bca_hi','stratified_lo','stratified_hi','stratified_sd'):hard(abs(ci[k]-float(r[k]))<=1e-10,'Frozen D CI parity '+k)
        rows.append(dict(scenario=scen,label=SCENARIOS[scen],SCA_mean=float(sa.mean()),classical_mean=float(cb.mean()),D=ci.pop('mean'),**ci,relation_to_0p05='above' if delta.mean()>.05 else 'below' if delta.mean()<.05 else 'equal',n_phantoms=21,n_seeds=3,n_bootstrap=BOOTS))
        for i,name in enumerate(CASES):
            bi,ba=base['bs'][name];per.append(dict(scenario=scen,key=name,b_incl=bi,b_A2=ba,g_hat=gains[i],SCA_mean=sa[i],classical=cb[i],D=delta[i]))
            for s in (0,*SEEDS):seedrows.append(dict(scenario=scen,key=name,seed=s,model='classical' if s==0 else 'S-CA',score=scores[scen][s][i]))
    for rel,h in INPUTS.items():hard(digest(ROOT/rel)==h,'Input changed '+rel)
    hard(not OUT.exists(),'Output collision');reg=ROOT/'RUN_REGISTRY.md';hard(reg.read_bytes()==base['oldreg'],'Registry changed')
    with tempfile.TemporaryDirectory(prefix='.'+RUN_NAME+'_',dir=OUT.parent) as tmp:
        o=Path(tmp)/'run';o.mkdir()
        tables={'bias_by_phantom':base['biasrows'],'bias_summary':[base['stats']],'calibration_parameters':calibrated,'baseline_parity':parity,'scenario_summary':rows,'per_phantom':per,'per_seed_scores':seedrows,'N0_reference':[dict(SCA_mean=base['n0'][0],classical_mean=base['n0'][1],D=base['n0'][2],relation_to_0p05='above' if base['n0'][2]>.05 else 'below')]}
        for name,table in tables.items():dump_csv(o/(name+'.csv'),table)
        summary=dict(run_name=RUN_NAME,status='COMPLETE',analysis_type='post hoc oracle sensitivity; not deployable; no model selection',published_uc=.0596,published_uncertainty_changed=False,bias_summary=base['stats'],N0_reference=tables['N0_reference'][0],scenarios=rows,calibration=calibrated,baseline_control_count=84,max_control_error=max(r['abs_error'] for r in parity),elapsed_seconds=time.perf_counter()-tic)
        dump_json(o/'summary.json',summary)
        md=['# REV3-D N1 gain-debias sensitivity','','Post hoc oracle correction, not deployable. No model selection or change to published uncertainty (u_c = 0.0596). S3 contains FEM reference-scale offset.','',f'Frozen N0 D = {base["n0"][2]:.12g}. No preference between N0 and N1 is selected.','','| Scenario | S-CA | Classical | D | Percentile 95% CI | BCa 95% CI | Stratified 95% CI | Relation to 0.05 |','|---|---:|---:|---:|---|---|---|---|']
        for r in rows:md.append(f'| {r["scenario"]} | {r["SCA_mean"]:.12g} | {r["classical_mean"]:.12g} | {r["D"]:.12g} | [{r["percentile_lo"]:.12g}, {r["percentile_hi"]:.12g}] | [{r["bca_lo"]:.12g}, {r["bca_hi"]:.12g}] | [{r["stratified_lo"]:.12g}, {r["stratified_hi"]:.12g}] | {r["relation_to_0p05"]} |')
        md+=['','Per-phantom and per-seed data: `per_phantom.csv`, `per_seed_scores.csv`. Calibration coefficients: `calibration_parameters.csv`. No superiority claim.']
        atomic_bytes(o/'REPORT.md',('\n'.join(md)+'\n').encode('utf-8'))
        trace=['# NUMBER_TRACE','','| Value | Metric | Source file | SHA-256 | Script SHA-256 |','|---|---|---|---|---|'];sh=digest(Path(__file__))
        for name,table in tables.items():
            path=o/(name+'.csv');h=digest(path)
            for i,row in enumerate(table,2):
                for k,v in row.items():
                    if isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,bool):trace.append(f'| {v:.12g} | {name}[{i}].{k} | {name}.csv | {h} | {sh} |')
        trace+=['','Frozen source hashes and copied source identities are in provenance.json.']
        atomic_bytes(o/'NUMBER_TRACE.md',('\n'.join(trace)+'\n').encode('utf-8'))
        prov=dict(run_name=RUN_NAME,status='COMPLETE',script_path=SCRIPT_REL,script_sha256=sh,start_utc=start,end_utc=utc(),input_sha256=INPUTS,output_sha256={p.name:digest(p) for p in o.iterdir() if p.is_file()},analysis_type=summary['analysis_type'],source_sha256={'39a':C_SHA,'40':D_SHA,'36':A_SHA},A2_cache_hash_policy='Current cache hashes recorded; A2 original provenance hashes top-level outputs only; verify A2 bias and homogeneous reference parity',assumptions=ASSUMPTIONS,bootstrap_seed=42,bootstrap_n=BOOTS,training=False,old_runs_modified=False,published_uc_unchanged=True,gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
        dump_json(o/'provenance.json',prov);hard(not OUT.exists() and reg.read_bytes()==base['oldreg'],'Concurrent output or registry change');o.rename(OUT)
    line=f'| {RUN_NAME} | REV3-D gain debias N1 | {SCRIPT_REL}@{sh} | provenance.json | 42,43,44 | 04_runs/{RUN_NAME}/ | COMPLETE | {utc()[:10]} |\n'
    old=base['oldreg'];hard(reg.read_bytes()==old,'Registry changed before append')
    addition=(b'' if old.endswith(b'\n') else b'\n')+line.encode('utf-8')
    with reg.open('ab') as f:f.write(addition);f.flush();os.fsync(f.fileno())
    hard(reg.read_bytes()==old+addition,'Registry append mismatch')
    for name,h in prov['output_sha256'].items():hard(digest(OUT/name)==h,'Output hash mismatch '+name)
    print('=== REV3 SUMMARY '+RUN_NAME+' ===',flush=True)
    print((OUT/'REPORT.md').read_text('utf-8'),flush=True)
    print('REV3_D_DEBIAS_COMPLETE scenarios=4 baseline=84/84 old_runs_unchanged=YES published_uc_unchanged=YES',flush=True)


def self_test():
    ref=np.ones(N);raw=ref*2.;mask=np.ones(N,bool);near=np.zeros(N,bool);near[:536]=True
    u,g=corrected_raw(raw,ref,mask,near,.03);hard(g==2 and np.allclose(u,1.03),'Correction formula test')
    hard(np.allclose(corrected_raw(raw,ref,mask,near,0)[0],ref),'Zero-bias control test')
    mu=np.zeros(N);sd=np.ones(N);dev={i:raw.copy() for i in range(1,5)};bs={f'DEV_P{i}':(.01*i,.02*i) for i in range(1,5)}
    b=dict(cal={'S-CA':dict(mu=mu,sd=sd)},devref=ref,dev=dev,near=near,bs=bs)
    p=refit_debiased(b,0)['S-CA'];hard(abs(p['a']-.025)<1e-12 and abs(p['b']-np.std([.01,.02,.03,.04]))<1e-12,'R1 refit formula')
    print('REV3_D_DEBIAS_SELF_TEST_PASS',flush=True)


def main():
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group();g.add_argument('--preflight',action='store_true');g.add_argument('--self-test',action='store_true');a=ap.parse_args()
    self_test()
    if a.self_test:return
    hard(torch.cuda.is_available(),'CUDA required')
    total=torch.cuda.get_device_properties(0).total_memory;torch.cuda.set_per_process_memory_fraction(min(1.,7*1024**3/total),0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.set_num_threads(2);torch.set_num_interop_threads(1)
    print(f'torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} device=cuda',flush=True)
    base=preflight()
    if not a.preflight:run(base)

if __name__=='__main__':main()
