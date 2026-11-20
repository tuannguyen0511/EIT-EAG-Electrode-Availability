#!/usr/bin/env python3
"""REV1-D2: clean-calibrated detector on current-carrying electrodes.

Simulation only; CPU only. Never opens EvaluationData. Reuses immutable
REV1-D E4 A/B/C score records; rejects B replay disagreement > 1e-9.
No training, model selection, or detector threshold tuning on test data.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True  # read-only vendor imports must not create pycache files

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.linalg import solve
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
N = CHANNELS = 2356
IMAGE_SHAPE = (256, 256)
BATCH = 32
Z0 = 1e-6
RUN_NAME = 'EAG_REV_D2_detector'
RUN = ROOT / '04_runs' / RUN_NAME
OLD_RUN = ROOT / '04_runs/EAG_REV_D_eval'
SIM_REL = '02_data_sim/SIM_KTC32_V1'
V2_REL = '02_data_sim/SIM_KTC32_V2'
VENDOR_REL = '03_scripts/ktc_vendor'
TRAIN_REL = ('01_data_real/REAL03_KTC2023/'
             'Codes_Python/Codes_Python/TrainingData')
SCA_REL = '04_runs/EAG_S_S-CA_s42/best.pt'
SCRIPT_REL = '03_scripts/30c_rev_d2_cpu_precision_audit.py'
ORIG_D_SHA = 'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6'
REV_BOOT = 10000
AXIS = np.arange(-160, 161, dtype=np.float64)
XX, YY = np.meshgrid(AXIS, AXIS)
KERNEL = np.exp(-.5*(XX*XX+YY*YY)/80.0**2)/np.sqrt(2*np.pi)

# Unmodified source blocks copied from the attached 30_rev_evaluate.py.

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


def forward(solver, sigma, z):
    con = np.asarray(sigma, dtype=np.float64).reshape(-1, 1).copy()
    z = np.asarray(z, dtype=np.float64).reshape(32, 1).copy()
    hard(np.isfinite(con).all() and (con > 0).all() and
         np.isfinite(z).all() and (z >= Z0).all(), "Invalid FEM parameters")
    result = np.asarray(solver.SolveForward(con, z), dtype=np.float64).reshape(-1)
    hard(result.shape == (CHANNELS,) and np.isfinite(result).all(),
         "Invalid FEM output")
    return result



# D2 implementation starts below; the original blocks above are unmodified.

def d2_safe(path):
    p = Path(path).resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Input outside project root: ' + str(p))
    hard(not any('evaluationdata' in part.casefold() for part in p.parts),
         'D2 must never read sealed EvaluationData')
    return p


def d2_path(rel):
    return d2_safe(ROOT / rel)


def d2_write(path, data):
    p=Path(path)
    hard(p.parent.is_dir() and not p.exists(), 'Existing output: '+str(p))
    tmp=p.with_name(p.name+'.pending')
    hard(not tmp.exists(), 'Pending output exists: '+str(tmp))
    try:
        with tmp.open('xb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        hard(not p.exists(), 'Concurrent output: '+str(p))
        os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)


def d2_json(path, obj):
    def scrub(x):
        if isinstance(x,dict):return {str(k):scrub(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [scrub(v) for v in x]
        if isinstance(x,(np.integer,)):return int(x)
        if isinstance(x,(np.floating,)):x=float(x)
        if isinstance(x,float) and not math.isfinite(x):return None
        return x
    d2_write(path,(json.dumps(scrub(obj),indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))


def d2_csv(path, rows):
    f=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d2_write(path,f.to_csv(index=False,float_format='%.16g').encode('utf-8'))


def d2_protocol():
    d=loadmat(d2_path(TRAIN_REL+'/ref.mat'),variable_names=('Injref','Mpat'))
    hard('Injref' in d and 'Mpat' in d, 'TrainingData/ref.mat lacks protocol')
    inj=np.asarray(d['Injref'],dtype=np.float64)
    mpat=np.asarray(d['Mpat'],dtype=np.float64)
    hard(inj.shape==(32,76) and mpat.shape==(32,31), 'Invalid protocol dimensions')
    # Preserve exact one-based odd current-carrying electrode convention.
    hard(np.all(np.count_nonzero(inj,axis=0)==2) and
         np.all(inj[1::2]==0) and np.all(np.count_nonzero(mpat,axis=0)==2),
         'Original injector/electrode parity assumption invalid')
    return inj,mpat


def d2_ids():
    src=d2_path('04_runs/EAG_S08_classical/test_ids_200.txt')
    ids=[int(s) for s in re.findall(r'(?<!\d)\d{1,6}(?!\d)',src.read_text('utf-8-sig'))]
    hard(len(ids)==200 and len(set(ids))==200 and all(1<=s<=6000 for s in ids),
         'Invalid original 200 test IDs')
    return ids


def d2_sample(sid,full=True):
    p=d2_path(f'{SIM_REL}/sample_{sid:06d}.mat')
    fields=['U','Uref','gt','sigma_nodal'] if full else ['U','Uref']
    d=loadmat(p,variable_names=tuple(fields))
    hard(all(name in d for name in fields), 'Missing V1 sample fields '+str(sid))
    U=v2356(d['U'],'sim U');ref=v2356(d['Uref'],'sim Uref')
    if not full:return U,ref,None,None
    gt=label_image(d['gt'],'V1 GT')
    sigma=np.asarray(d['sigma_nodal'],dtype=np.float64).reshape(-1)
    hard(sigma.shape==(14868,) and np.isfinite(sigma).all() and (sigma>0).all(),
         'Invalid 14868-node conductivity V1 '+str(sid))
    return U,ref,gt,sigma


def d2_v2(sid):
    p=d2_path(f'{V2_REL}/sample_{sid:06d}.mat')
    d=loadmat(p,variable_names=('U','Uref'))
    hard('U' in d and 'Uref' in d,'Incomplete V2 sample '+str(sid))
    return norm_p1(d['U'],d['Uref'])


def d2_channels(inj,mpat):
    """Ch(e): injection at e AND measurement at e AND globally on-current."""
    on=oncurrent(inj,mpat).reshape(76,31)
    hard(int(on.sum())==284,'Global on-current channel count must be 284')
    candidates=np.arange(1,33,2,dtype=int)
    sets=[]
    for e in candidates:
        a=(inj[e-1]!=0)[:,None]
        b=(mpat[e-1]!=0)[None,:]
        m=(a & b & on).reshape(-1)
        hard(0<int(m.sum())<284,'Empty or excessively large Ch(e): '+str(e))
        hard(not np.any(m & ~on.reshape(-1)),'Ch(e) contains off-current channel')
        sets.append(m)
    hard(len(sets)==16 and all(e%2 for e in candidates),
         'D2 only supports 16 odd current-carrying electrodes')
    return candidates,np.stack(sets)


def d2_raw_features(x,channels):
    xx=np.asarray(x,dtype=np.float64)
    hard(xx.ndim==2 and xx.shape[1]==N, 'Detector input shape invalid')
    hard(channels.shape==(16,N),'Detector channel mapping invalid')
    raw=np.stack([np.median(np.abs(xx[:,m]),axis=1) for m in channels],axis=1)
    hard(raw.shape==(len(xx),16) and np.isfinite(raw).all() and (raw>=0).all(),
         'Detector raw features invalid')
    return raw


def d2_fit(train,channels):
    hard(train.shape==(500,N),'Detector must fit on exactly 500 clean V2 signals')
    raw=d2_raw_features(train,channels)
    med=np.median(raw,axis=0)  # Median OF 500 sample-level median features.
    hard(med.shape==(16,) and np.isfinite(med).all() and (med>0).all(),
         'Detector training medians invalid')
    ratios=raw/med[None,:]
    maxes=ratios.max(axis=1)
    T=float(np.quantile(maxes,0.99,method='linear'))
    hard(np.isfinite(T) and T>0 and len(maxes)==500,'Detector threshold invalid')
    return med,T,ratios


def d2_detect(x,channels,candidates,median,T):
    f=d2_raw_features(np.asarray(x,dtype=float).reshape(1,-1),channels)[0]/median
    hard(f.shape==(16,) and np.isfinite(f).all(), 'Detector test feature invalid')
    idx=int(np.argmax(f))
    score=float(f[idx]);flag=score>T  # Strict > frozen clean percentile.
    return {'flag':bool(flag),'predicted_e':int(candidates[idx]) if flag else 0,
            'argmax_e':int(candidates[idx]),'maximum':score}


def d2_orig_scores():
    old=OLD_RUN/'e4'
    prov=d2_safe(old/'provenance.json')
    hard(prov.is_file(),'REV-D E4 completed provenance absent')
    p=json.loads(prov.read_text('utf-8'))
    hard(p.get('status')=='COMPLETE' and p.get('part')=='e4',
         'REV-D E4 is not COMPLETE')
    output=p.get('output_sha256',{})
    hard(len(output)>=40,'REV-D E4 output hash list incomplete')
    for name,sha in output.items():
        hard('/' not in name and '\\' not in name and name not in ('.','..'),
             'Unsafe E4 output filename')
        file=d2_safe(old/name)
        hard(file.is_file() and digest(file)==sha,'REV-D E4 artifact SHA mismatch '+name)
    frame=pd.read_csv(old/'scores_all.csv',dtype={'severity':str})
    hard(len(frame)==200*2*5*2,'E4 original score count wrong')
    expected=['sample_id','model','severity','condition','fault_e','healthy_e2','score_ktc']
    hard(set(expected).issubset(frame),'E4 original score columns missing')
    hard(set(frame.model)=={'S-CA','classical'} and
         set(frame.condition)=={'A','B','C','D','F'} and
         set(frame.severity.astype(str))=={'1e-2','1'},
         'Original E4 score model/severity/conditions changed')
    hard(not frame.duplicated(['sample_id','model','severity','condition']).any(),
         'Duplicated frozen E4 score key')
    blocks=[]
    for k in range(20):
        piece=pd.read_csv(old/f'scores_{k:02d}.csv',dtype={'severity':str})
        hard(len(piece)==10*2*5*2,'Frozen E4 block incomplete')
        blocks.append(piece)
    b=pd.concat(blocks,ignore_index=True)
    keys=['sample_id','model','severity','condition']
    chk=frame.merge(b,on=keys,suffixes=('_all','_block'),validate='one_to_one')
    hard(len(chk)==4000,'Frozen blocks versus all mismatch')
    hard(np.max(np.abs(chk.score_ktc_all-chk.score_ktc_block))<1e-14,
         'Frozen E4 block scores mismatch scores_all')
    hard(np.array_equal(chk.fault_e_all,chk.fault_e_block) and
         np.array_equal(chk.healthy_e2_all,chk.healthy_e2_block),
         'Frozen E4 electrode assignments differ across files')
    hf4=d2_path('03_scripts/30d_rev_d_hf4.py')
    hard(hf4.is_file() and p.get('script_sha256')==digest(hf4),
         'REV-D E4 provenance does not identify frozen HF4 completion script')
    return frame,output


def d2_validate_old_assignments(frame,ids):
    rng=np.random.default_rng(42)
    for sid in ids:
        e=int(rng.integers(1,33))
        e2=int(rng.choice([k for k in range(1,33) if k!=e]))
        subset=frame[frame.sample_id==sid]
        hard(len(subset)==20 and set(subset.fault_e)=={e} and
             set(subset.healthy_e2)=={e2},
             'REV-D RNG 42 assignment mismatch sid='+str(sid))
    hard(set(frame.sample_id)==set(ids),'REV-D 200 sample set mismatch')
    print('REV_D2_ORIGINAL_ASSIGNMENTS_PASS n=200 seed=42',flush=True)


def d2_hf4_solver(inj,mpat):
    KTCFwd,KTCMeshing,_,_,_=load_vendor()
    dense=loadmat(d2_path('03_scripts/ktc_vendor/Mesh_dense.mat'))
    mesh=mesh_from_mat(dense,'2',KTCMeshing)
    hard(len(mesh.g)==14868 and len(mesh.elfaces)==32,
         'HF4 quadratic dense mesh and electrodes invalid')
    physical=np.asarray(mesh.g,dtype=np.float64)
    coords=np.vstack([np.asarray(n.Coordinate,dtype=np.float64).reshape(2)
                      for n in mesh.Node])
    hard(coords.shape==physical.shape and np.isfinite(coords).all(),
         'HF4 Node.Coordinate shape invalid')
    scale=float(np.sum(physical*coords)/np.sum(physical*physical))
    fit=float(np.linalg.norm(coords-scale*physical)/np.linalg.norm(coords))
    hard(np.isfinite(scale) and scale>0 and abs(scale-1)>1e-6 and fit<1e-10,
         'HF4 S03a solver-coordinate convention mismatch')
    solvermesh=copy.copy(mesh)
    solvermesh.g=coords.copy()
    hard(np.array_equal(mesh.g,physical),'HF4 physical geometry unexpectedly mutated')
    solver=KTCFwd.EITFEM(solvermesh,inj,mpat,np.ones((31,76),dtype=bool))
    print('REV_D2_HF4_COORDINATES_PASS scale=%.12g fit=%.12g nodes=%d' %
          (scale,fit,len(physical)),flush=True)
    return solver,mesh


def d2_model():
    ck=torch.load(d2_path(SCA_REL),map_location='cpu',weights_only=False)
    hard(isinstance(ck,dict) and ck.get('arm')=='S-CA' and int(ck.get('seed',-1))==42,
         'S-CA_s42 checkpoint identity mismatch')
    model=FCUNet().cpu().eval()
    model.load_state_dict(ck['model'],strict=True)
    return model


@torch.inference_mode()
def d2_predict_cpu(model,signal,mask):
    """Frozen S-CA features and weights, CPU FP32 inference (batch size 1).

    CPU FP32 may not reproduce CUDA AMP FP16 pixel decisions. Exact B-score
    replay is compulsory; no tolerance adjustment or silent score substitution.
    """
    mask=np.asarray(mask,dtype=bool)
    hard(mask.shape==(N,) and mask.any(),'D2 inference requires positive observed channels')
    x=v2356(signal,'D2 S-CA input')
    features=np.concatenate((x*mask,mask),axis=0).astype(np.float32)[None]
    hard(features.shape==(1,4712),'Frozen S-CA features malformed')
    out=model(torch.from_numpy(features))
    hard(bool(torch.isfinite(out).all()),'Nonfinite CPU inference logits')
    preds=out.argmax(1).byte().numpy()
    hard(preds.shape==(1,*IMAGE_SHAPE),'D2 CPU inference output invalid')
    return preds[0].copy()


def d2_ref_ids():
    return {'1e-2':1e-2,'1':1.0}


def d2_baseline_at(frame,sid,sev,model,cond):
    q=frame[(frame.sample_id==sid)&(frame.severity.astype(str)==sev)&
            (frame.model==model)&(frame.condition==cond)]
    hard(len(q)==1,'Missing frozen E4 score '+str((sid,sev,model,cond)))
    return float(q.score_ktc.iloc[0])


def d2_reproduce_b(sid,sev,fault_e,sigma,ref,gt,solver,model,scorer,original):
    z=np.full(32,Z0,dtype=float)
    z[fault_e-1]=d2_ref_ids()[sev]
    faulty=forward(solver,sigma,z)
    x=norm_p1(faulty,ref)
    p=d2_predict_cpu(model,x,np.ones(N,dtype=bool))
    got=scorer.score(p,scorer.truth_cache(gt))
    expected=d2_baseline_at(original,sid,sev,'S-CA','B')
    delta=float(abs(got-expected))
    hard(delta<1e-9,
         f'D2 CPU/GPU frozen-B score parity failed sid={sid} severity={sev}: '
         f'CPU={got:.16g} frozen={expected:.16g} diff={delta:.12g} >= 1e-9. '
         'Do not bypass parity or retune detector. CPU FP32 may differ from frozen CUDA FP16.')
    return faulty,delta


def d2_inputs():
    # Restricted to nonsealed project sources, 200 V1 test cases and clean V2 train.
    ids=d2_ids()
    common=[SCRIPT_REL,'03_scripts/30_rev_evaluate.py',
            '03_scripts/30d_rev_d_hf4.py',SCA_REL,
            '04_runs/EAG_S08_classical/test_ids_200.txt',TRAIN_REL+'/ref.mat',
            '03_scripts/ktc_vendor/Mesh_dense.mat',
            '03_scripts/ktc_vendor/Mesh_sparse.mat',
            *(f'03_scripts/ktc_vendor/{p}' for p in
              ('KTCFwd.py','KTCMeshing.py','KTCRegularization.py','KTCAux.py','KTCScoring.py')),
            '04_runs/EAG_REV_D_eval/e4/provenance.json',
            '04_runs/EAG_REV_D_eval/provenance.json']
    files=[*(d2_path(p) for p in common),
           *(d2_path(f'{SIM_REL}/sample_{sid:06d}.mat') for sid in ids),
           *(d2_path(f'{V2_REL}/sample_{sid:06d}.mat') for sid in range(1,501))]
    hard(len(files)==len(set(files)), 'D2 duplicate input hash paths')
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in files}
    hard(hashes['03_scripts/30_rev_evaluate.py']==ORIG_D_SHA,
         'Frozen original REV-D source SHA changed')
    return hashes


def d2_preflight(require_data=True):
    hard(Path(__file__).resolve()==(ROOT/SCRIPT_REL).resolve(),
         'D2 script must be installed at 03_scripts/30b_rev_detector.py')
    hard(not torch.cuda.is_initialized(),'D2 must not initialize CUDA')
    hard(digest(d2_path('03_scripts/30_rev_evaluate.py'))==ORIG_D_SHA,
         'Frozen REV-D script SHA changed')
    root=json.loads(d2_path('04_runs/EAG_REV_D_eval/provenance.json').read_text('utf-8'))
    hard(root.get('status')=='COMPLETE','REV-D root provenance not COMPLETE')
    results=root.get('output_sha256',{})
    hard(results.get('e4/provenance.json')==digest(d2_path('04_runs/EAG_REV_D_eval/e4/provenance.json')),
         'REV-D root provenance does not lock E4 provenance')
    old,sha=d2_orig_scores()
    ids=d2_ids()
    d2_validate_old_assignments(old,ids)
    inj,mpat=d2_protocol()
    e,ch=d2_channels(inj,mpat)
    hard(len(e)==16 and np.all(e%2==1) and ch.sum()>0,'D2 candidate set invalid')
    if require_data:
        for sid in ids:
            hard(d2_path(f'{SIM_REL}/sample_{sid:06d}.mat').is_file(),'Missing test sample')
        for i in range(1,501):
            hard(d2_path(f'{V2_REL}/sample_{i:06d}.mat').is_file(),'Missing clean train sample')
    print('REV_D2_PREFLIGHT_PASS n_test=200 n_clean_train=500 candidates=16 oncurrent=284',flush=True)
    print('REV_D2_ORIGINAL_E4_SHA256_PASS files='+str(len(sha)),flush=True)
    print('REV_D2_PREFLIGHT_NO_WRITES_PASS',flush=True)
    return old,ids,inj,mpat,e,ch


def d2_selftest():
    # Feature denominator is per-sample median, not pooled-channel median.
    c=np.zeros((16,N),bool)
    for i in range(16):c[i,2*i:2*i+2]=True
    s=np.zeros((500,N),float)
    for k in range(500):
        for i in range(16):s[k,2*i:2*i+2]=[k+1,3*(k+1)]
    med,T,f=d2_fit(s,c)
    hard(np.allclose(med,2*np.median(np.arange(1,501))) and
         np.isfinite(T) and abs(np.median(f[:,0])-1)<1e-12,
         '500 per-sample medians/quantile not reproduced')
    ff=d2_detect(s[-1],c,np.arange(1,33,2),med,T)
    hard(ff['flag'] and ff['predicted_e']==1 and ff['maximum']>T,
         'Detector strict threshold / argmax tie rule wrong')
    inj=np.zeros((32,76));mpat=np.zeros((32,31))
    # Synthetic protocol: two odd current electrodes, one even-only measurement
    inj[0,:]=1;inj[2,:]=-1
    mpat[0,:]=1;mpat[1,:]=-1
    hard(not np.any(inj[1::2]),'Synthetic odd-electrode convention broken')
    base=np.arange(5,dtype=float)
    rng=np.random.default_rng(42)
    draws=rng.integers(0,5,size=(10000,5))
    hard(abs(np.mean(base[draws].mean(1))-2)<.1,'Bootstrap draw invariant')
    print('REV_D2_SELF_TEST_PASS clean_only=500 candidates=16 strict_p99=True bootstrap=10000 CPU_only=True',flush=True)


def d2_train(folder,channels,candidates):
    record=folder/'detector_frozen.json'
    manifest=folder/'detector_train_sha256.csv'
    if record.is_file():
        hard(manifest.is_file(),'Orphan detector model frozen file')
        d=json.loads(record.read_text('utf-8'))
        ids=pd.read_csv(manifest)
        hard(len(ids)==500 and list(ids.sample_id)==list(range(1,501)),
             'Frozen detector training manifest not 500 clean V2 files')
        for r in ids.itertuples(index=False):
            path=d2_path(f'{V2_REL}/sample_{int(r.sample_id):06d}.mat')
            hard(digest(path)==r.sha256,'Frozen D2 clean train input changed')
        hard(d['n_train']==500 and d['candidates']==candidates.tolist() and
             len(d['medians'])==16,'Frozen detector schema invalid')
        checked=np.stack([d2_v2(i) for i in range(1,501)])
        fresh,Tfresh,_=d2_fit(checked,channels)
        stored=np.asarray(d['medians'],dtype=float)
        oldT=float(d['threshold_p99_max_clean'])
        hard(np.array_equal(fresh,stored) and Tfresh==oldT,
             'D2 clean-only detector freeze changed after resume')
        return stored,oldT
    hard(not manifest.exists(),'Detector manifest exists without model')
    signals=np.empty((500,N),float)
    records=[]
    for i in range(1,501):
        signals[i-1]=d2_v2(i)
        records.append({'sample_id':i,
                        'sha256':digest(d2_path(f'{V2_REL}/sample_{i:06d}.mat'))})
    med,T,rat=d2_fit(signals,channels)
    payload={'n_train':500,'clean_train_ids':'V2:1..500',
             'candidates':candidates.tolist(),
             'channel_counts':[int(x.sum()) for x in channels],
             'medians':med.tolist(),'threshold_p99_max_clean':T,
             'threshold_quantile_method':'numpy.quantile linear',
             'feature':'median_{Ch(e)} abs(norm_p1(U,Uref)) / median_{500 clean samples} per-sample median',
             'Ch(e)':'oncurrent & injection_at_e & measurement_at_e',
             'threshold_rule':'max_e f_e > T, argmax ties to lowest e',
             'noise_protocol':'REV1-D E4: stored U, no additive noise',
             'fit_data':'500 clean full-data V2 TRAIN samples only, no faulty/test data'}
    d2_csv(manifest,records)
    d2_json(record,payload)
    print('REV_D2_DETECTOR_FROZEN_PASS T=%.12g N=500 candidates=16' % T,flush=True)
    return med,T


def d2_boot_ci(delta):
    values=np.asarray(delta,dtype=np.float64)
    hard(values.ndim==1 and values.size>1 and np.isfinite(values).all(),
         'Paired bootstrap requires at least 2 samples')
    draw=np.random.default_rng(42).integers(0,len(values),size=(REV_BOOT,len(values)))
    means=values[draw].mean(1)
    lo,hi=np.quantile(means,[.025,.975])
    return {'delta_ktc':float(values.mean()),'ci95_low':float(lo),
            'ci95_high':float(hi),'n_samples':int(len(values)),
            'resamples':REV_BOOT,'resample_unit':'paired_sim_sample'}


def d2_audit_b(pre):
    old,ids,inj,mpat,_,_=pre
    solver,mesh=d2_hf4_solver(inj,mpat)
    model=d2_model()
    score=FastKTC()
    errs=[]
    for sid in ids[:5]:
        U,ref,gt,sigma=d2_sample(sid)
        error=float(np.max(np.abs(forward(solver,sigma,np.full((32,1),Z0))-U)) / max(np.max(np.abs(U)),1e-30))
        hard(error<1e-6,'D2 clean-forward parity failed for '+str(sid))
        e=int(old[old.sample_id==sid].fault_e.iloc[0])
        for sev in d2_ref_ids():
            _,diff=d2_reproduce_b(sid,sev,e,sigma,ref,gt,solver,model,score,old)
            errs.append(diff)
            print('REV_D2_B_AUDIT sid=%d sev=%s max_abs_diff=%.12g' % (sid,sev,diff),flush=True)
    print('REV_D2_B_AUDIT_PASS comparisons=%d max_abs_diff=%.12g no_writes=True' %
          (len(errs),max(errs)),flush=True)


def d2_sample_block(ids,old,inj,mpat,candidates,channels,med,T,solver,mesh,model,cl,scorer):
    nresults=[];detections=[];parities=[]
    full=np.ones(N,bool)
    for sid in ids:
        U,ref,gt,sigma=d2_sample(sid)
        hard(len(sigma)==len(mesh.g),'D2 sigma mesh mismatch')
        e=int(old[old.sample_id==sid].fault_e.iloc[0])
        e2=int(old[old.sample_id==sid].healthy_e2.iloc[0])
        role='current' if e%2 else 'measuring_only'
        onA=d2_detect(norm_p1(U,ref),channels,candidates,med,T)
        cache=scorer.truth_cache(gt)
        for sev,impedance in d2_ref_ids().items():
            faulty,diff=d2_reproduce_b(sid,sev,e,sigma,ref,gt,solver,model,scorer,old)
            parities.append({'sample_id':sid,'severity':sev,'fault_e':e,
                             'max_abs_diff':diff})
            bad=d2_detect(norm_p1(faulty,ref),channels,candidates,med,T)
            # Condition E is B unless detector triggers. Do not recompute B.
            if bad['flag']:
                mask=physical_mask(inj,mpat,[bad['predicted_e']])
                x=norm_p1(faulty,ref,mask)
                pred=d2_predict_cpu(model,x,mask)
                val_sca=scorer.score(pred,cache)
                w=cl.weights(ref)
                cp=cl.predict_many(ref,[faulty],mask,weights=w)[0]
                val_classical=scorer.score(cp,cache)
            else:
                val_sca=d2_baseline_at(old,sid,sev,'S-CA','B')
                val_classical=d2_baseline_at(old,sid,sev,'classical','B')
            detections.append({'sample_id':sid,'severity':sev,'fault_e':e,'healthy_e2':e2,
                               'role':role,'flag':int(bad['flag']),
                               'correct_localisation':int(bad['flag'] and bad['predicted_e']==e),
                               'predicted_e':bad['predicted_e'],'argmax_e':bad['argmax_e'],
                               'maximum_faulty':bad['maximum'],
                               'false_alarm_A':int(onA['flag']),
                               'maximum_A':onA['maximum']})
            for arm,E in (('S-CA',val_sca),('classical',val_classical)):
                for condition in ('A','B','C'):
                    nresults.append({'sample_id':sid,'severity':sev,'role':role,
                                     'model':arm,'condition':condition,'fault_e':e,
                                     'healthy_e2':e2,'score_ktc':d2_baseline_at(old,sid,sev,arm,condition)})
                nresults.append({'sample_id':sid,'severity':sev,'role':role,
                                 'model':arm,'condition':'E','fault_e':e,
                                 'healthy_e2':e2,'score_ktc':E})
    hard(len(nresults)==len(ids)*2*2*4 and len(detections)==len(ids)*2 and
         len(parities)==len(ids)*2,'D2 checkpoint record count invalid')
    return pd.DataFrame(nresults),pd.DataFrame(detections),pd.DataFrame(parities)


def d2_summarize(scores,det):
    hard(len(scores)==200*2*2*4 and len(det)==200*2,'D2 full coverage invalid')
    hard(set(scores.condition)=={'A','B','C','E'} and
         not scores.duplicated(['sample_id','severity','model','condition']).any(),
         'D2 condition key duplicate or absent')
    role_counts=det[det.severity=='1'].groupby('role').sample_id.nunique()
    hard(int(role_counts.sum())==200 and len(role_counts)==2,
         'D2 missing fault roles')
    detection=[]
    for (sev,role),g in det.groupby(['severity','role'],sort=True):
        flagged=int(g.flag.sum())
        detection.append({'severity':sev,'role':role,'n_samples':len(g),
                          'flag_rate':float(g.flag.mean()),
                          'correct_localisation_rate':float(g.correct_localisation.mean()),
                          'correct_given_flag_rate':float(g.correct_localisation.sum()/flagged) if flagged else None,
                          'n_flagged':flagged,'n_correct':int(g.correct_localisation.sum()),
                          'clean_false_alarm_rate':float(g.false_alarm_A.mean())})
    detection=pd.DataFrame(detection)
    means=scores.groupby(['model','severity','role','condition'],as_index=False,
                         sort=True).agg(mean_ktc=('score_ktc','mean'),n_samples=('sample_id','size'))
    hard(len(means)==2*2*2*4,'D2 all group/role means absent')
    ci=[]
    for (arm,sev,role),g in scores.groupby(['model','severity','role'],sort=True):
        wide=g.pivot(index='sample_id',columns='condition',values='score_ktc')
        hard(set(wide.columns)=={'A','B','C','E'} and len(wide)>=2,
             'D2 paired group missing conditions')
        for right in ('B','C'):
            ci.append({'model':arm,'severity':sev,'role':role,
                       'contrast':'E-B' if right=='B' else 'E-C',
                       **d2_boot_ci(wide['E'].to_numpy()-wide[right].to_numpy())})
    return detection,means,pd.DataFrame(ci)


def d2_verify_checkpoints(folder,idx):
    names=[folder/f'{prefix}_{idx:02d}.csv' for prefix in ('scores','detector','parity')]
    digest_file=folder/f'block_{idx:02d}_sha256.json'
    if not any(p.exists() for p in names+[digest_file]):return None
    hard(all(p.is_file() for p in names+[digest_file]),
         'D2 incomplete checkpoint block '+str(idx))
    record=json.loads(digest_file.read_text('utf-8'))
    hard(all(record.get(p.name)==digest(p) for p in names),
         'D2 checkpoint digest mismatch block '+str(idx))
    s=pd.read_csv(names[0],dtype={'severity':str})
    d=pd.read_csv(names[1],dtype={'severity':str})
    p=pd.read_csv(names[2],dtype={'severity':str})
    hard(len(s)==80 and len(d)==20 and len(p)==20,
         'D2 checkpoint coverage mismatch '+str(idx))
    hard(float(p.max_abs_diff.max())<1e-9,
         'D2 resumed B parity previously failed '+str(idx))
    return s,d,p


def d2_md_table(frame):
    cols=list(frame.columns)
    def fmt(x):
        if x is None or (isinstance(x,(float,np.floating)) and not np.isfinite(x)):
            return 'NA'
        if isinstance(x,(float,np.floating)):return f'{float(x):.4f}'
        return str(x)
    rows=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for rec in frame.itertuples(index=False,name=None):
        rows.append('| '+' | '.join(fmt(x) for x in rec)+' |')
    return '\n'.join(rows)


def d2_report(T,det,means,ci,parities):
    out=['# REV1-D2: current-electrode contact fault detector', '',
         '## Scope and provenance',
         '- Simulation-only, post hoc REV1 analysis; no sealed data accessed.',
         '- Input data, fault-electrode assignment, severities, FEM geometry, model and Classical scorer match frozen REV1-D E4.',
         '- A/B/C are reused from SHA-verified E4 score archives; E is an end-to-end prediction.',
         '- All detection hyperparameters fixed a priori. Threshold estimated from clean V2 samples 1–500 only.',
         '- D2 candidates are current-carrying odd electrodes only. Measuring-only even faults cannot be correctly localized by this detector.',
         '- CPU FP32 batch-1 S-CA inference passed exact frozen B-score replay (<1e-9) in the completed run.',
         '', '## Detector',
         f'- Frozen threshold T (99th percentile, clean train): **{T:.12g}**.',
         '- f_e = median_{Ch(e)} |norm_p1(U,Uref)| / median_{500 clean} (median_{Ch(e)} |norm_p1(U,Uref)|).',
         '- Ch(e) includes globally on-current channels where e is both injector and measurement electrode.',
         '- Flag argmax_e f_e only when max_e f_e > T.',
         '', '## Rates by severity and true fault role',
         d2_md_table(det),'',
         '## KTC by condition, model, severity and role',
         d2_md_table(means),'',
         '## Paired sample bootstrap (10,000 draws, seed 42)',
         d2_md_table(ci),'',
         '## B-replay gate',
         f'- {len(parities)} recomputations; maximum score difference {parities.max_abs_diff.max():.12g}; required <1e-9.',
         '- S-CA clean-fault simulation predictions computed on CPU. No algorithmic adjustment based on test performance.',
         '', '## Interpretation caveats',
         '- C is oracle removal; E uses automatically predicted electrode only when flagged.',
         '- Measuring-only electrodes are not localizable by this 16-candidate detector. Report correct localization unconditionally (per true fault) and conditional on flags separately.',
         '- Multiple KTC observations on the same simulated sample are paired; bootstrap unit is sample ID.',
         '- This exploratory run does not alter preregistration, frozen REV1-D outputs, or confirmatory sealed analysis.', '']
    return '\n'.join(out)


def d2_registry():
    names=[ROOT/'RUN_REGISTRY.md',ROOT/'06_prereg/RUN_REGISTRY.md',ROOT/'records/RUN_REGISTRY.md']
    found=[p for p in names if p.is_file()]
    hard(len(found)==1,'RUN_REGISTRY.md not uniquely located')
    p=found[0]
    content=p.read_text('utf-8')
    marker='| '+RUN_NAME+' |'
    occurrences=sum(s.startswith(marker) for s in content.splitlines())
    hard(occurrences<=1,'Duplicate D2 registry row')
    if occurrences:return str(p.relative_to(ROOT))
    hard('| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |' in content,
         'RUN_REGISTRY.md schema unexpected')
    when=datetime.now(timezone.utc).date().isoformat()
    row=(f'| {RUN_NAME} | REV1-D2 (simulation contact detector) | {SCRIPT_REL}@{digest(ROOT/SCRIPT_REL)} | '
         f'{SIM_REL}/test_ids_200; V2:1..500 | 42 | 04_runs/{RUN_NAME}/ | PASS | {when} |')
    with p.open('a',encoding='utf-8',newline='\n') as f:
        if not content.endswith('\n'):f.write('\n')
        f.write(row+'\n')
        f.flush();os.fsync(f.fileno())
    return str(p.relative_to(ROOT))


def d2_initialize(resume):
    hard((ROOT/'04_runs').is_dir(),'Project 04_runs absent')
    if RUN.exists():
        hard(resume,'D2 folder exists; --resume required')
        lock=RUN/'inputs_lock.json'
        hard(lock.is_file(),'D2 input lock missing')
        src=json.loads(lock.read_text('utf-8'))
        hard(src['script_sha256']==digest(ROOT/SCRIPT_REL),
             'D2 script changed after run start')
        for rel,sha in src['input_sha256'].items():
            hard(digest(d2_path(rel))==sha,'D2 frozen input changed '+rel)
        print('REV_D2_INPUT_LOCK_REUSED_PASS count='+str(len(src['input_sha256'])),flush=True)
        return src
    hard(not resume,'--resume requires existing D2 folder')
    inp=d2_inputs()
    RUN.mkdir(exist_ok=False)
    obj={'run_name':RUN_NAME,'script_sha256':digest(ROOT/SCRIPT_REL),
         'input_sha256':inp,'start_utc':utc(),'seed':42,
         'analysis_type':'post hoc (REV1), no model selection on sealed data',
         'simulation_only':True,'cpu_only':True,'sealed_access':False,
         'prior_runs_readonly':True,'fault_assignment':'REV1-D e4 original RNG=42',
         'frozen_source':'REV1-D/HF4 e4 scores & FEM convention'}
    d2_json(RUN/'inputs_lock.json',obj)
    print('REV_D2_INPUT_LOCK_CREATED_PASS count='+str(len(inp)),flush=True)
    return obj


def d2_main():
    p=argparse.ArgumentParser(description='REV1-D2 CPU simulation-only detector')
    x=p.add_mutually_exclusive_group()
    x.add_argument('--self-test',action='store_true')
    x.add_argument('--preflight',action='store_true')
    x.add_argument('--audit-b',action='store_true',help='Read-only 5-sample B parity gate')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    hard(not (a.resume and (a.self_test or a.preflight or a.audit_b)),
         '--resume is valid only for complete execution')
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=True
    if a.self_test:
        d2_selftest();return
    pre=d2_preflight()
    if a.preflight:return
    if a.audit_b:
        d2_audit_b(pre);return
    old,ids,inj,mpat,candidates,channels=pre
    lock=d2_initialize(a.resume)
    if (RUN/'provenance.json').exists():
        final=json.loads((RUN/'provenance.json').read_text('utf-8'))
        hard(final.get('status')=='COMPLETE', 'D2 final provenance malformed')
        for name,sha in final['output_sha256'].items():
            hard(digest(RUN/name)==sha,'D2 finalized output modified '+name)
        print('REV_D2_RUN_REUSED_PASS provenance=COMPLETE existing_runs=READ_ONLY',flush=True)
        return
    solver,mesh=d2_hf4_solver(inj,mpat)
    clean_errors=[]
    for sid in ids[:5]:
        stored,_,_,sigma=d2_sample(sid)
        calc=forward(solver,sigma,np.full((32,1),Z0))
        error=float(np.max(np.abs(calc-stored))/max(np.max(np.abs(stored)),1e-30))
        hard(error<1e-6,f'D2 HF4 clean FEM parity FAIL sid={sid} err={error:.12g}')
        clean_errors.append(error)
    print('REV_D2_CLEAN_FORWARD_5_PASS max_relative_error=%.12g' % max(clean_errors),flush=True)
    med,T=d2_train(RUN,channels,candidates)
    KTCFwd,KTCMeshing,KTCRegularization,KTCScoring,KTCAux=load_vendor()
    cl=Classical(inj,mpat,KTCFwd,KTCMeshing,KTCRegularization,KTCScoring,KTCAux)
    model=d2_model()
    scorer=FastKTC()
    allscore=[];alldet=[];allpar=[]
    for block in range(20):
        checkpoint=d2_verify_checkpoints(RUN,block)
        if checkpoint is not None:
            s,d,pr=checkpoint
        else:
            subset=ids[10*block:10*(block+1)]
            s,d,pr=d2_sample_block(subset,old,inj,mpat,candidates,channels,med,T,
                                   solver,mesh,model,cl,scorer)
            paths=[RUN/f'{name}_{block:02d}.csv' for name in ('scores','detector','parity')]
            for file,frame in zip(paths,(s,d,pr)):d2_csv(file,frame)
            d2_json(RUN/f'block_{block:02d}_sha256.json',
                    {file.name:digest(file) for file in paths})
        allscore.append(s);alldet.append(d);allpar.append(pr)
        print('REV_D2_E4_SIM_SAMPLES=%d/200' % (10*(block+1)),flush=True)
    scores=pd.concat(allscore,ignore_index=True)
    det=pd.concat(alldet,ignore_index=True)
    par=pd.concat(allpar,ignore_index=True)
    hard(len(par)==400 and float(par.max_abs_diff.max())<1e-9,
         'D2 all-sample B replay parity not exact')
    detection,means,ci=d2_summarize(scores,det)
    summary={'threshold_T':T,
             'training_samples':500,'test_samples':200,'severities':[.01,1],
             'candidate_electrodes':candidates.tolist(),
             'n_oncurrent_channels':int(oncurrent(inj,mpat).sum()),
             'n_condition_E_model_scores':400*2,
             'b_replay_max_abs_diff':float(par.max_abs_diff.max()),
             'detection':detection.to_dict('records'),
             'mean_ktc':means.to_dict('records'),
             'paired_sample_bootstrap':ci.to_dict('records'),
             'detector_training_from':'V2 clean full data 1..500',
             'analysis_type':'post hoc (REV1), no model selection on sealed data',
             'model_inference':'CPU float32, batch1; B replay strict < 1e-9',
             'noise_protocol':'REV1-D E4: no additive noise'}
    for name,obj in [('scores_all.csv',scores),('detection_all.csv',det),
                     ('b_replay_all.csv',par),('detection_metrics.csv',detection),
                     ('mean_ktc_by_condition_role.csv',means),
                     ('paired_bootstrap.csv',ci)]:
        path=RUN/name
        if path.exists():
            raw=obj.to_csv(index=False,float_format='%.16g').encode('utf-8')
            hard(path.read_bytes()==raw,'D2 existing summary CSV differs from checkpoints '+name)
        else:d2_csv(path,obj)
    if (RUN/'summary.json').exists():
        saved=json.loads((RUN/'summary.json').read_text('utf-8'))
        hard(saved['threshold_T']==T and
             saved['b_replay_max_abs_diff']==float(par.max_abs_diff.max()),
             'D2 existing summary JSON inconsistent')
    else:d2_json(RUN/'summary.json',summary)
    if not (RUN/'report.md').exists():
        d2_write(RUN/'report.md',d2_report(T,detection,means,ci,par).encode('utf-8'))
    registry=d2_registry()
    files=[p for p in RUN.iterdir() if p.is_file() and p.name!='provenance.json']
    prov=dict(lock)
    prov.update(status='COMPLETE',end_utc=utc(),registry_path=registry,
                summary=summary,output_sha256={p.name:digest(p) for p in files})
    d2_json(RUN/'provenance.json',prov)
    print('=== REV1 SUMMARY '+RUN_NAME+' ===',flush=True)
    print('D2_THRESHOLD_T=%.4f' % T,flush=True)
    print('D2_B_REPLAY_MAX_ABS_DIFF=%.12g' % par.max_abs_diff.max(),flush=True)
    for r in detection.itertuples(index=False):
        prefix='D2_DETECT_Z%s_%s' % (r.severity,r.role)
        conditional=('NA' if pd.isna(r.correct_given_flag_rate)
                     else f'{r.correct_given_flag_rate:.4f}')
        print(f'{prefix} N={r.n_samples} FLAG={r.flag_rate:.4f} '
              f'CORRECT={r.correct_localisation_rate:.4f} '
              f'CORRECT_GIVEN_FLAG={conditional} '
              f'FALSE_ALARM={r.clean_false_alarm_rate:.4f}',flush=True)
    for r in means.itertuples(index=False):
        print('D2_KTC_%s_Z%s_%s_%s=%.4f N=%d' %
              (r.model,r.severity,r.role,r.condition,r.mean_ktc,r.n_samples),flush=True)
    for r in ci.itertuples(index=False):
        print('D2_BOOT_%s_Z%s_%s_%s=%.4f CI95=[%.4f,%.4f] N=%d' %
              (r.model,r.severity,r.role,r.contrast,r.delta_ktc,
               r.ci95_low,r.ci95_high,r.n_samples),flush=True)
    print('REV_D2_RUN_PASS provenance=COMPLETE previous_runs=READ_ONLY',flush=True)



# ---------------------------------------------------------------------
# REV-D2 CPU numerical parity audit. STRICTLY READ-ONLY.
# All original D2 functions above remain unchanged except SCRIPT_REL.
# This does not authorize a D2 run or substitute for the full 400-case gate.
# ---------------------------------------------------------------------

D2_ORIGINAL_SCRIPT_SHA256 = "ed971a161b404d7986c77022095d4a396cf13ec7f8de0eec1ff0d296a6c7f022"


@torch.inference_mode()
def d2_numeric_predict(model, signal, mode):
    mask=np.ones(N,bool)
    data=v2356(signal,'D2 numerical parity input')
    features=np.concatenate((data*mask,mask),axis=0).astype(np.float32)[None]
    n=1 if mode=='fp32_batch1' else BATCH
    t=torch.from_numpy(np.repeat(features,n,axis=0))
    if mode=='fp32_batch1' or mode=='fp32_batch32':
        output=model(t)
    elif mode=='cpu_amp_fp16_batch32':
        with torch.autocast('cpu',dtype=torch.float16):
            output=model(t)
    elif mode=='cpu_weights_fp16_batch32':
        output=model(t.half())
    else:
        raise AssertionError('Unsupported numerical mode '+mode)
    hard(bool(torch.isfinite(output).all()), 'Nonfinite CPU logits in mode '+mode)
    labels=output.argmax(1).byte().cpu().numpy()
    hard(labels.shape==(n,*IMAGE_SHAPE),'CPU mode output shape mismatch '+mode)
    if n==BATCH:
        hard(np.array_equal(labels,np.broadcast_to(labels[:1],labels.shape)),
             'CPU mode batch32 duplicate predictions differ: '+mode)
    return labels[0].copy()


def d2_precision_main():
    hard(digest(d2_path('03_scripts/30b_rev_detector.py'))==D2_ORIGINAL_SCRIPT_SHA256,
         'Previously installed D2 script SHA changed; do not proceed')
    hard(not torch.cuda.is_initialized(),'CPU precision audit unexpectedly initialized CUDA')
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=True
    original,ids,inj,mpat,_,_=d2_preflight()
    hard(ids[0]==742,'Audit first sample changed: expected 742')
    solver,_=d2_hf4_solver(inj,mpat)
    model=d2_model()
    altmodel=copy.deepcopy(model).half().eval()
    scorer=FastKTC()
    sid=ids[0]
    U,ref,gt,sigma=d2_sample(sid)
    error=float(np.max(np.abs(forward(solver,sigma,np.full((32,1),Z0))-U)) / max(np.max(np.abs(U)),1e-30))
    hard(error<1e-6,'Clean forward FEM parity lost')
    print(f'REV_D2_PRECISION_CLEAN_FEM_PASS sid={sid} relative_max={error:.12g}',flush=True)
    fault_e=int(original[original.sample_id==sid].fault_e.iloc[0])
    gtcache=scorer.truth_cache(gt)
    modes=('fp32_batch1','fp32_batch32','cpu_amp_fp16_batch32','cpu_weights_fp16_batch32')
    differences={mode:[] for mode in modes}
    for sev,impedance in d2_ref_ids().items():
        z=np.full(32,Z0);z[fault_e-1]=impedance
        faulty=forward(solver,sigma,z)
        signal=norm_p1(faulty,ref)
        reference=d2_baseline_at(original,sid,sev,'S-CA','B')
        print(f'REV_D2_PRECISION_REFERENCE sid={sid} severity={sev} '
              f'e={fault_e} frozen_ktc={reference:.16g}',flush=True)
        for mode in modes:
            candidate=altmodel if mode=='cpu_weights_fp16_batch32' else model
            try:
                start=time.perf_counter()
                pred=d2_numeric_predict(candidate,signal,mode)
                score=scorer.score(pred,gtcache)
                diff=abs(score-reference)
                differences[mode].append(diff)
                print(f'REV_D2_PRECISION_CASE mode={mode} sid={sid} sev={sev} '
                      f'ktc={score:.16g} abs_diff={diff:.12g} '
                      f'pass_1e-9={bool(diff<1e-9)} cpu_s={time.perf_counter()-start:.3f}',
                      flush=True)
            except (RuntimeError,ValueError,TypeError) as exc:
                differences[mode].append(float('inf'))
                print(f'REV_D2_PRECISION_UNSUPPORTED mode={mode} sid={sid} '
                      f'sev={sev} exception={type(exc).__name__}: {str(exc)[:240]}',
                      flush=True)
    candidates=[]
    for mode in modes:
        vals=differences[mode]
        peak=max(vals)
        passed=(len(vals)==2 and peak<1e-9)
        if passed:candidates.append(mode)
        print(f'REV_D2_PRECISION_SUMMARY mode={mode} comparisons={len(vals)} '
              f'max_abs_diff={peak:.12g} candidate_only={passed}',flush=True)
    if candidates:
        print('REV_D2_PRECISION_CANDIDATES_ON_2_CASES='+','.join(candidates),flush=True)
        print('REV_D2_PRECISION_FULL_400_CASE_PARITY=NOT_TESTED',flush=True)
    else:
        print('REV_D2_PRECISION_NO_CPU_MATCH_ON_2_CASES',flush=True)
        print('REV_D2_DIRECTOR_PROTOCOL_AMENDMENT_REQUIRED=YES',flush=True)
    print('REV_D2_PRECISION_NO_WRITES_PASS prior_runs=READ_ONLY '
          'original_D2=UNCHANGED run_D2=NOT_STARTED',flush=True)


if __name__=='__main__':
    d2_precision_main()
