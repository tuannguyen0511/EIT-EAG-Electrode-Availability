#!/usr/bin/env python3
"""REV2-B: post-hoc gain normalization, sealed evaluation, 6 frozen networks.

Source routines from 17_g4p_sealed_test.py copied verbatim. CPU statistics,
CUDA AMP FP16 batch32 inference; zero writes to frozen inputs.
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse,csv,hashlib,importlib.util,json,math,re,sys,time,types,zipfile,io,gc
from pathlib import Path
from datetime import datetime, timezone
from collections import OrderedDict
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.fft import rfft2,irfft2,next_fast_len
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
N=2356; BATCH=32; IMAGE_SHAPE=(256,256)
KTC_REL='01_data_real/REAL03_KTC2023'
TRAIN_REL=KTC_REL+'/Codes_Python/Codes_Python/TrainingData'
VENDOR_REL='03_scripts/ktc_vendor'
BATTERY_REL='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP_REL='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
SEALED_MANIFEST_REL=KTC_REL+'/SHA256_MANIFEST.txt'
S_R1_REL='04_runs/EAG_S_eval/r1_frozen_params_S.json'
S_MOMENTS_REL='04_runs/EAG_S_eval/sim_moments_V2.npz'
D2_R1_REL='04_runs/EAG_D2_eval/r1_frozen_params.json'
S_ARMS=('S-CA','S-B','S-T'); SEEDS=(42,43,44)
FAMILIES=('C','D','P','R')
LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
MODEL_IDS=tuple(f'{a}_s{s}' for a in S_ARMS for s in SEEDS)+('pilot_B0','pilot_M1')
LEVEL_IDS=MODEL_IDS+('classical',)
AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)
RUN_NAME='EAG_REV2_B_gainnorm'
RUN=ROOT/'04_runs'/RUN_NAME
SOURCE_REL='03_scripts/32_rev2_gain_norm.py'
CLASSES_REL='04_runs/EAG_REV2_A_gain/classes.csv'
A_DONE_REL='04_runs/EAG_REV2_A_gain/DONE.json'
G4P_REL='04_runs/EAG_G4P'
VARIANTS=('REF','N0','N1','N2')
ESTIMATORS=('near','all')
ANALYSIS_TYPE='post hoc (REV2), no model selection on sealed data'
BOOT=10000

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

def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    data=(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    hard(path.parent.is_dir() and not path.exists(),f'Output occupied: {path}')
    tmp=path.with_name(path.name+'.pending')
    hard(not tmp.exists(),f'Pending output occupied: {tmp}')
    try:
        with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        hard(not path.exists(),f'Concurrent output at {path}')
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def atomic_csv(path, frame):
    data=frame.to_csv(index=False,float_format='%.16g').encode()
    hard(path.parent.is_dir() and not path.exists(),f'Output occupied: {path}')
    tmp=path.with_name(path.name+'.pending')
    hard(not tmp.exists(),f'Pending output: {tmp}')
    try:
        with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        hard(not path.exists(),f'Concurrent output at {path}')
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def verify_inputs():
    hard(ROOT.is_dir() and (ROOT/'03_scripts/17_g4p_sealed_test.py').is_file(),
         'PROJECT_CONTEXT_UNVERIFIED: EIT_EAG/G4P root absent')
    hard((ROOT/'04_runs/EAG_REV2_A_gain/DONE.json').is_file(),
         'REV2-A not complete; must not start B')
    adone=json.loads((ROOT/A_DONE_REL).read_text('utf-8'))
    hard(adone.get('status')=='COMPLETE','REV2-A DONE status not COMPLETE')
    for rel,fixed in [('03_scripts/17_g4p_sealed_test.py','28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa'),
                      ('03_scripts/31c_rev2_gain_analysis_hf3.py','ccbc867bbddd3ae431563cd831ced4c175aa2611fc2c617b4ed7a3020c21398c')]:
        hard(digest(ROOT/rel)==fixed,'Frozen source mismatch '+rel)
    classes=ROOT/CLASSES_REL
    hard(classes.is_file(),'REV2-A channel classification missing')
    provenance=json.loads((ROOT/'04_runs/EAG_REV2_A_gain/provenance.json').read_text('utf-8'))
    hard(provenance.get('analysis_type')==ANALYSIS_TYPE and provenance.get('frozen_runs_read_only') is True,
         'REV2-A provenance invalid')
    known=adone.get('output_sha256',{})
    hard(known.get('classes.csv')==digest(classes),'REV2-A classes SHA mismatch')
    lock_path=ROOT/G4P_REL/'predictions_lock.json'
    lock=json.loads(lock_path.read_text('utf-8'))
    hard(lock.get('status')=='PREDICTIONS_LOCKED' and
         len(lock.get('mask_ids',[]))==168 and len(lock.get('arbitrary_scope',[]))==21,
         'G4P lock invalid / insufficient mask scope')
    hard(lock['predictions_levels_sha256']==digest(ROOT/G4P_REL/'predictions_levels.npz') and
         lock['predictions_masks_sha256']==digest(ROOT/G4P_REL/'predictions_masks.npz'),
         'Frozen G4P prediction SHA mismatch')
    manifest,manifestsha=parse_manifest()
    primary,truth,full=sealed_names()
    hard(len(primary)==28 and len(truth)==21 and len(full)==28,'Sealed inventory invalid')
    inputs={}
    for name in primary+truth+full:
        hard(name in manifest,'No sealed manifest entry: '+name)
        p=rpath(KTC_REL+'/'+name,sealed=True)
        hard(p.is_file() and digest(p)==manifest[name], 'Sealed SHA mismatch: '+name)
        inputs[KTC_REL+'/'+name]=manifest[name]
    nonsealed=[VENDOR_REL+'/KTCScoring.py',VENDOR_REL+'/KTCFwd.py',VENDOR_REL+'/KTCMeshing.py',
               VENDOR_REL+'/KTCRegularization.py',VENDOR_REL+'/KTCAux.py',
               CLASSES_REL,A_DONE_REL,
               '04_runs/EAG_REV2_A_gain/provenance.json',
               G4P_REL+'/predictions_lock.json',
               G4P_REL+'/levels_per_seed_scores.csv',
               G4P_REL+'/masks_per_seed_scores.csv',
               S_R1_REL,S_MOMENTS_REL,D2_R1_REL,BATTERY_REL,MAP_REL,
               TRAIN_REL+'/ref.mat']
    nonsealed += [TRAIN_REL+f'/data{i}.mat' for i in range(1,5)]
    nonsealed += [KTC_REL+f'/Codes_Python/Codes_Python/GroundTruths/true{i}.mat' for i in range(1,5)]
    models={k:v for k,v in model_info().items() if k.rsplit('_s',1)[0] in ('S-CA','S-B')}
    hard(len(models)==6,'Expect six frozen S models')
    nonsealed+=list(models.values())
    for name in nonsealed:
        p=rpath(name)
        hard(p.is_file(),'Missing required input: '+name)
        inputs[name]=digest(p)
    inputs[SEALED_MANIFEST_REL]=manifestsha
    hard((ROOT/'RUN_REGISTRY.md').is_file(),'RUN_REGISTRY.md missing')
    print(f'REV2_B_INPUT_SHA_PASS sealed={len(primary+truth+full)} models=6 total={len(inputs)}',flush=True)
    return inputs,lock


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


def signal_variant(raw,ref,mask,arm,variant,gval,r1,n1):
    hard(variant in VARIANTS,'Unknown variant')
    if variant=='REF': return r1_signal(raw,ref,mask,arm,r1)
    corrected=np.asarray(raw,dtype=np.float64)/gval
    if variant=='N2':return norm_p1(corrected,ref,mask)
    return r1_signal(corrected,ref,mask,arm,r1 if variant=='N0' else n1)


def paired_ci(a,b,seed=42):
    x=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    hard(x.ndim==1 and len(x)>1 and np.isfinite(x).all(),'Bad bootstrap population')
    rng=np.random.default_rng(seed)
    vals=np.empty(BOOT)
    for j in range(BOOT):vals[j]=x[rng.integers(0,len(x),len(x))].mean()
    return float(x.mean()),[float(v) for v in np.percentile(vals,[2.5,97.5])]


def score_ref_lookup():
    a=pd.read_csv(rpath(G4P_REL+'/levels_per_seed_scores.csv'))
    b=pd.read_csv(rpath(G4P_REL+'/masks_per_seed_scores.csv'))
    needed={'key','model','official_ktc_score'}
    hard(needed.issubset(a.columns) and (needed|{'mask_id'}).issubset(b.columns),
         'G4P reference CSV schema mismatch')
    levels={(str(row.key),str(row.model)):float(row.official_ktc_score)
            for row in a.itertuples(index=False)}
    masks={(str(row.key),str(row.mask_id),str(row.model)):float(row.official_ktc_score)
           for row in b.itertuples(index=False)}
    hard(len(levels)==len(a) and len(masks)==len(b),'Duplicate original G4P reference keys')
    return levels,masks


def state_key(scope,key,model):
    return f'{scope}__{key}__{model}'.replace('/','_')


def store_unit(scope,key,model,rows,input_shas,allow_existing):
    name=state_key(scope,key,model)
    path=RUN/'checkpoints'/f'{name}.json'
    raw=json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    checkpoint={'scope':scope,'key':key,'model':model,'rows':rows,
                'rows_sha256':sha(raw),'source_sha256':digest(ROOT/SOURCE_REL),
                'input_identity_sha256':sha(json.dumps(input_shas,sort_keys=True).encode())}
    if path.exists():
        hard(allow_existing, 'Checkpoint already exists without --resume: '+name)
        existing=json.loads(path.read_text('utf8'))
        hard(existing==checkpoint,'Checkpoint changed on resume: '+name)
        return
    atomic_json(path,checkpoint)


def reuse_unit(scope,key,model,input_shas):
    path=RUN/'checkpoints'/(state_key(scope,key,model)+'.json')
    if not path.is_file():return None
    record=json.loads(path.read_text('utf8'))
    hard(record.get('scope')==scope and record.get('key')==key and
         record.get('model')==model and record.get('source_sha256')==digest(ROOT/SOURCE_REL)
         and record.get('input_identity_sha256')==sha(json.dumps(input_shas,sort_keys=True).encode()),
         'Checkpoint provenance mismatch '+str(path))
    rows=record['rows']
    hard(record['rows_sha256']==sha(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
         'Checkpoint score data corrupt '+str(path))
    n_expected=4 if scope=='dev' else 4 if scope=='level' else 4*168
    hard(len(rows)==n_expected,'Incomplete checkpoint '+str(path))
    hard({r['variant'] for r in rows}==set(VARIANTS),'Missing variant checkpoint')
    return rows


def load_gt_dev(p):
    rel=KTC_REL+f'/Codes_Python/Codes_Python/GroundTruths/true{p}.mat'
    q=rpath(rel)
    hard(q.is_file(),'Development GT absent '+rel)
    d=loadmat(q,variable_names=('truth',))
    return label_image(d['truth'],f'DEV_P{p}')


def make_rows(model,network,scope,key,raw,ref,valid,infos,scorer,gt,near,r1,n1,
              refs_level,refs_masks):
    arm=model.rsplit('_s',1)[0]
    gnear,nnear=gain(raw,ref,valid,near)
    gall,nall=gain(raw,ref,valid,np.ones(N,bool))
    records=[]
    # The level uses a fixed physical mask; mask battery uses each mask separately.
    for mid,mask,info in infos:
        if not mask.any():
            output={v:np.zeros(IMAGE_SHAPE,np.uint8) for v in VARIANTS}
            gm=1.0;ga=1.0;nm=0;na=0
        else:
            gm,nm=gain(raw,ref,mask,near)
            ga,na=gain(raw,ref,mask,np.ones(N,bool))
            output={}
            for variant in VARIANTS:
                sig=signal_variant(raw,ref,mask,arm,variant,gm,r1,n1)
                output[variant]=infer32(network,sig,mask)
        for variant in VARIANTS:
            value=scorer.score(output[variant],gt)
            if variant=='REF' and scope!='dev':
                expected=(refs_level[(key,model)] if scope=='level'
                          else refs_masks[(key,mid,model)])
                hard(abs(value-expected)<1e-6,
                     f'G4P reference replay FAIL {scope} {key} {mid} {model}: '
                     f'{value} vs {expected}')
            records.append({'scope':scope,'key':key,'level':int(key[1:key.index('_')])
                            if key.startswith('L') else 0,
                            'model':model,'arm':arm,'seed':int(model.rsplit('_s',1)[1]),
                            'mask_id':mid,'variant':variant,'official_ktc_score':value,
                            'gain_main':gm,'gain_secondary_all':ga,
                            'gain_n_main':nm,'gain_n_all':na,
                            'phantom_gain_full_main':gnear,'phantom_gain_full_all':gall,
                            'phantom_gain_full_n_main':nnear,'phantom_gain_full_n_all':nall,
                            **info})
    return records


def summarize(rows,n1,inputhash,started_utc):
    df=pd.DataFrame(rows)
    hard(len(df)==(6*4*4+6*21*4+6*21*168*4),'Expected dev + sealed level + mask coverage')
    hard(df.official_ktc_score.notna().all() and np.isfinite(df.official_ktc_score).all(),
         'Nonfinite KTC')
    atomic_csv(RUN/'per_phantom_model_mask_variant.csv',df)
    dev=(df[df.scope=='dev'].groupby(['arm','seed','variant'],sort=True)
         .official_ktc_score.agg(['mean','sum','count']).reset_index())
    hard(set(dev['count'])=={4},'Development control coverage incomplete')
    atomic_csv(RUN/'development_model_variant_means.csv',dev)
    per_seed=(df[df.scope.isin(('level','mask'))]
              .groupby(['scope','arm','seed','variant'],sort=True).official_ktc_score
              .agg(['mean','sum','count']).reset_index())
    hard(set(per_seed['count'])=={21,21*168},'Per-seed scope missing samples')
    atomic_csv(RUN/'model_variant_per_seed.csv',per_seed)
    pooled=(df[df.scope.isin(('level','mask'))]
            .groupby(['scope','key','arm','variant'],sort=True).official_ktc_score.mean().reset_index())
    atomic_csv(RUN/'per_phantom_3seed_means.csv',pooled)
    summary=(pooled.groupby(['scope','arm','variant'],sort=True).official_ktc_score
             .agg(['mean','sum','count']).reset_index())
    hard(set(summary['count'])=={21},'Pooled phantom coverage invalid')
    atomic_csv(RUN/'model_variant_means.csv',summary)
    boot=[]
    for scope in ('level','mask'):
        main=pooled[pooled.scope==scope]
        for variant in VARIANTS:
            p=main[main.variant==variant].pivot(index='key',columns='arm',values='official_ktc_score').sort_index()
            hard(len(p)==21 and not p.isna().any().any(),'Bootstrap paired S arms missing')
            delta,ci=paired_ci(p['S-CA'],p['S-B'])
            boot.append({'scope':scope,'contrast':f'S-CA_minus_S-B_{variant}',
                         'delta':delta,'ci_low':ci[0],'ci_high':ci[1],'n':21})
        for arm in ('S-B','S-CA'):
            p=main[main.arm==arm].pivot(index='key',columns='variant',values='official_ktc_score')
            for variant in ('N0','N1','N2'):
                delta,ci=paired_ci(p[variant],p['REF'])
                boot.append({'scope':scope,'contrast':f'{arm}_{variant}_minus_REF',
                             'delta':delta,'ci_low':ci[0],'ci_high':ci[1],'n':21})
    atomic_csv(RUN/'paired_bootstrap_95.csv',pd.DataFrame(boot))
    # Per-phantom gain for both estimators on all retained channels, no averaging across masks.
    gain_df=(df[(df.scope=='level')&(df.variant=='REF')&(df.model=='S-B_s42')]
             [['key','phantom_gain_full_main','phantom_gain_full_all',
               'phantom_gain_full_n_main','phantom_gain_full_n_all']].copy())
    gain_df=gain_df.drop_duplicates(subset='key')
    hard(len(gain_df)==21,'Sealed per-phantom gain count invalid')
    dev_gain=(df[(df.scope=='dev')&(df.variant=='REF')&(df.model=='S-B_s42')]
              [['key','phantom_gain_full_main','phantom_gain_full_all',
                'phantom_gain_full_n_main','phantom_gain_full_n_all']].drop_duplicates('key'))
    hard(len(dev_gain)==4,'Development gain count invalid')
    gain_df=pd.concat([dev_gain,gain_df],ignore_index=True)
    hard(len(gain_df)==25,'Full per-phantom gain count invalid')
    atomic_csv(RUN/'gain_estimators_by_phantom.csv',gain_df)
    atomic_json(RUN/'n1_dev_only_params.json',
                {a:{'a':n1[a]['a'],'b':n1[a]['b'],'n_phantoms':4,'fit_scope':'development'}
                 for a in ('S-B','S-CA')})
    records={'status':'COMPLETE','run_name':RUN_NAME,
             'start_utc':started_utc,'end_utc':utc(),
             'analysis_type':ANALYSIS_TYPE,'n_dev':4,'n_sealed':21,
             'n_masks':168,'models':6,'variants':list(VARIANTS),'seed_list':[42,43,44],
             'estimator_main':'median U/Uref valid (on-current or neighbour-1)',
             'estimator_secondary':'median U/Uref all valid (reported, not evaluated)',
             'reference_parity_atol':1e-6,
             'bootstrap':{'unit':'phantom','resamples':BOOT,'seed':42},
             'script_sha256':digest(ROOT/SOURCE_REL),
             'input_sha256':inputhash,'frozen_runs_read_only':True,
             'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
             'precision':'CUDA AMP FP16','batch':32,'completed_units':6*(4+21+21)}
    atomic_json(RUN/'provenance.json',records)
    output_files=['development_model_variant_means.csv',
                  'per_phantom_model_mask_variant.csv','model_variant_per_seed.csv',
                  'per_phantom_3seed_means.csv','model_variant_means.csv',
                  'paired_bootstrap_95.csv','gain_estimators_by_phantom.csv',
                  'n1_dev_only_params.json','provenance.json']
    all_hash={name:digest(RUN/name) for name in output_files}
    atomic_json(RUN/'DONE.json',{'status':'COMPLETE','output_sha256':all_hash,
                                'completed_units':records['completed_units']})
    print('=== REV2 SUMMARY '+RUN_NAME+' ===',flush=True)
    for r in summary.itertuples():
        print(f'MEAN scope={r.scope} arm={r.arm} variant={r.variant} mean={r.mean:.4f} sum={r.sum:.4f} n={r.count}',flush=True)
    for r in boot:print(f'CI scope={r["scope"]} contrast={r["contrast"]} delta={r["delta"]:.4f} CI95=[{r["ci_low"]:.4f},{r["ci_high"]:.4f}] n=21',flush=True)
    print(f'REV2_B_RUN_PASS units={records["completed_units"]} provenance=COMPLETE',flush=True)


def append_registry():
    registry=ROOT/'RUN_REGISTRY.md'
    old=registry.read_text('utf8')
    header='| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |'
    hard(header in old,'RUN_REGISTRY format differs')
    hard(old.count(f'| {RUN_NAME} |')==0,'Registry already includes REV2-B')
    row=(f'| {RUN_NAME} | REV2-B post hoc gain normalization | '
         f'{SOURCE_REL}@{digest(ROOT/SOURCE_REL)} | KTC2023 manifest | 42,43,44 | '
         f'04_runs/{RUN_NAME}/ | PASS | {utc()[:10]} |')
    with registry.open('a',encoding='utf8') as f:
        f.write(('' if old.endswith('\n') else '\n')+row+'\n');f.flush();os.fsync(f.fileno())


class _Tee:
    def __init__(self,outer,log):self.outer=outer;self.log=log
    def write(self,t):self.outer.write(t);self.log.write(t)
    def flush(self):self.outer.flush();self.log.flush()


def self_test():
    ref=np.array([1.,2.,3.,4.]);u=0.924*ref
    mask=np.ones(4,bool)
    g=float(np.median((u/ref)[mask]))
    hard(abs(g-.924)<1e-12,'Gain toy test failed')
    x=np.arange(10,dtype=float);y=x+.25
    delta,ci=paired_ci(y,x)
    hard(abs(delta-.25)<1e-12 and all(abs(t-.25)<1e-12 for t in ci),
         'Paired CI synthetic test failed')
    ids=set([k for k in VARIANTS]);hard(len(ids)==4,'Variant enumeration failure')
    print('REV2_B_SYNTHETIC_SELF_TEST_PASS no_writes=True',flush=True)


def preflight():
    hard(Path(__file__).resolve()==(ROOT/SOURCE_REL).resolve(),'REV2-B script path incorrect')
    inputhash,lock=verify_inputs()
    vendor=load_vendor()
    scorer_preflight(vendor[3])
    print('REV2_B_OFFICIAL_KTC_EQUIVALENCE_PASS',flush=True)
    inj,mpat,dev=train_inputs()
    near=load_class_flags(inj,mpat)
    infos=canonical_masks(inj,mpat)
    hard(lock['mask_ids']==[x['mask_id'] for x in infos],
         'Mask IDs/order differ from G4P frozen reference')
    r1,_=r1_frozen()
    dref=loadmat(rpath(TRAIN_REL+'/ref.mat'),variable_names=('Uelref',))
    dref=v2356(dref['Uelref'],'dev Uref')
    udev={}
    for i in range(1,5):
        d=loadmat(rpath(TRAIN_REL+f'/data{i}.mat'),variable_names=('Uel',))
        udev[i]=v2356(d['Uel'],f'dev P{i} U')
    n1=fit_n1(udev,dref,near,r1)
    g4,_=gain(udev[4],dref,np.ones(N,bool),near)
    hard(abs(g4-(1-.076))<.005, f'P4 gain check failed: {g4}')
    print(f'REV2_B_P4_GAIN_CHECK_PASS g={g4:.9g}',flush=True)
    levels=fixed_masks(inj,mpat)
    print('REV2_B_PREFLIGHT_PASS models=6 variants=4 seals=77 masks=168',flush=True)
    return inputhash,lock,inj,mpat,near,infos,r1,n1,dref,udev,levels


def main():
    ap=argparse.ArgumentParser(description='REV2-B gain normalization post-hoc on KTC2023')
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if args.self_test:self_test();return
    inputhash,lock,inj,mpat,near,infos,r1,n1,dref,udev,levels=preflight()
    if args.preflight:
        print('REV2_B_READ_ONLY_PREFLIGHT_PASS',flush=True)
        return
    hard(torch.cuda.is_available(),'CUDA GPU is required for frozen B inference')
    started_utc=utc()
    if args.resume:
        hard(RUN.is_dir() and (RUN/'checkpoints').is_dir() and not (RUN/'DONE.json').exists(),
             'Cannot resume missing/completed/noncheckpoint run')
    else:
        hard(not RUN.exists(),'REV2-B run exists: use --resume only if incomplete')
        RUN.mkdir(parents=True,exist_ok=False)
        (RUN/'checkpoints').mkdir(exist_ok=False)
    logging=RUN/'execution.log'
    with logging.open('a',encoding='utf8',buffering=1) as logfile:
        sys.stdout=_Tee(sys.stdout,logfile)
        torch.set_num_threads(1)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.manual_seed(42)
        # Hashes rechecked before any sealed GT parsing; no model selection uses GT.
        from_global={}
        refs_level,refs_mask=score_ref_lookup()
        released,refs=released_data(inj,mpat,levels)
        full_ok,full,full_refs=full_data_check(inj,mpat,levels,released,refs,True)
        hard(full_ok and len(full)==21,'Complete sealed mask voltage data not available')
        engine=FastKTC()
        inputsha=sha(json.dumps(inputhash,sort_keys=True).encode())
        models={k:v for k,v in model_info().items() if k.rsplit('_s',1)[0] in ('S-CA','S-B')}
        total_rows=[];completed=0;reused=0
        for model_name,ckpt in models.items():
            model=load_model(model_name,ckpt)
            for i in range(1,5):
                key=f'DEV_P{i}'
                old=reuse_unit('dev',key,model_name,inputhash) if args.resume else None
                if old is None:
                    truth=load_gt_dev(i)
                    cache=engine.truth_cache(truth)
                    old=make_rows(model_name,model,'dev',key,udev[i],dref,np.ones(N,bool),
                                  [('full',np.ones(N,bool),{'family':'DEV','k':0,'N_valid':N})],
                                  engine,cache,near,r1,n1,refs_level,refs_mask)
                    store_unit('dev',key,model_name,old,inputhash,args.resume)
                else:reused+=1
                total_rows.extend(old);completed+=1
                print(f'REV2_B_UNIT_DONE={completed}/276 scope=dev key={key} model={model_name}',flush=True)
            for L in range(1,8):
                for i in range(1,4):
                    key=f'L{L}_P{i}'
                    for scope in ('level','mask'):
                        old=reuse_unit(scope,key,model_name,inputhash) if args.resume else None
                        if old is None:
                            truth=label_image(sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{i}_true.mat',
                                                         ('truth',))['truth'],key)
                            cache=engine.truth_cache(truth)
                            raw=full[(L,i)] if scope=='mask' else released[(L,i)]
                            ids=[('level',levels[L],{'family':'LEVEL','k':2*(L-1),'N_valid':int(levels[L].sum())})] if scope=='level' else \
                                [(a['mask_id'],a['mask'],{'family':a['family'],'k':a['k'],
                                                         'N_valid':a['N_valid']}) for a in infos]
                            old=make_rows(model_name,model,scope,key,raw,refs[L],levels[L] if scope=='level' else np.ones(N,bool),
                                          ids,engine,cache,near,r1,n1,refs_level,refs_mask)
                            store_unit(scope,key,model_name,old,inputhash,args.resume)
                        else:reused+=1
                        total_rows.extend(old);completed+=1
                        print(f'REV2_B_UNIT_DONE={completed}/276 scope={scope} key={key} model={model_name}',flush=True)
            del model;torch.cuda.empty_cache();gc.collect()
        hard(completed==276 and len(total_rows)==6*(4*4+21*4+21*168*4),
             'REV2-B expected coverage incomplete')
        # Before finalizing, verify critical locked inputs again after inference.
        for rel in (CLASSES_REL,A_DONE_REL,G4P_REL+'/predictions_lock.json',
                    G4P_REL+'/levels_per_seed_scores.csv',
                    G4P_REL+'/masks_per_seed_scores.csv',
                    S_R1_REL,S_MOMENTS_REL):
            hard(digest(ROOT/rel)==inputhash[rel],
                 'Locked input modified during REV2-B run: '+rel)
        for ck in models.values():
            hard(digest(ROOT/ck)==inputhash[ck],
                 'Frozen model checkpoint modified during run: '+ck)
        summarize(total_rows,n1,inputhash,started_utc)
        append_registry()
        print(f'TASK_PASS EXIT_CODE=0 COMPLETED_UNITS=276/276 REUSED={reused} '
              f'LOG_PATH={logging} REPORT_PATH={RUN/"model_variant_means.csv"} '
              'NEXT_ACTION=REV2-C',flush=True)


if __name__=='__main__':main()
