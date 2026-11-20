#!/usr/bin/env python3
"""REV2-A: post-hoc gain/contact-residual analysis of 25 KTC2023 phantoms.

Source G4P/HF4 functions copied verbatim from frozen supplied scripts.
Does not train models, modify sealed inputs, or change prior runs.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv, hashlib, importlib.util, io, json, math, re, sys, tempfile, time, types
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
N=2356
CHANNELS=2356
Z0=1e-6
SIGMA_BG=0.745
TRAIN_REL='01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData'
DEV_GT_REL='01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/GroundTruths'
KTC_REL='01_data_real/REAL03_KTC2023'
SEALED_MANIFEST_REL=KTC_REL+'/SHA256_MANIFEST.txt'
VENDOR_REL='03_scripts/ktc_vendor'
RUN_NAME='EAG_REV2_A_gain'
RUN=ROOT/'04_runs'/RUN_NAME
REV_HF4_SCRIPT_SHA='20817a228e3fcd0c578125b64d05dde1796191520a653ab250df173086fddb07'
REV_S03A_SHA='5050c93fbd72fc02ad7c2b9971fd69b2a6ac05bf514d1d203cd53837cd201b3a'
FROZEN_SCALE=0.020421070332066277
BOOT=10000
IMAGE_SHAPE=(256,256)
ANALYSIS_TYPE='post hoc (REV2), no model selection on sealed data'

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


def forward(solver, sigma, z):
    con = np.asarray(sigma, dtype=np.float64).reshape(-1, 1).copy()
    z = np.asarray(z, dtype=np.float64).reshape(32, 1).copy()
    hard(np.isfinite(con).all() and (con > 0).all() and
         np.isfinite(z).all() and (z >= Z0).all(), "Invalid FEM parameters")
    result = np.asarray(solver.SolveForward(con, z), dtype=np.float64).reshape(-1)
    hard(result.shape == (CHANNELS,) and np.isfinite(result).all(),
         "Invalid FEM output")
    return result



def filehash(rel, expected=None, sealed=False):
    p=rpath(rel,sealed=sealed)
    hard(p.is_file(),f'Missing required input: {rel}')
    got=digest(p)
    if expected is not None:
        hard(got==expected,f'Frozen SHA-256 mismatch {rel}: {got}')
    return got


def verified_inputs():
    hard(ROOT.is_dir() and (ROOT/'03_scripts/17_g4p_sealed_test.py').is_file(),
         'PROJECT_CONTEXT_UNVERIFIED EIT_EAG root missing frozen G4P script')
    manifest, manifest_sha=parse_manifest()
    released, truths, full=sealed_names()
    inputs={KTC_REL+'/SHA256_MANIFEST.txt':manifest_sha}
    for name in released+truths+full:
        hard(name in manifest,'Sealed manifest missing '+name)
        rel=KTC_REL+'/'+name
        inputs[rel]=filehash(rel,manifest[name],sealed=True)
    hard(len(inputs)==78,'Expected 77 sealed files + manifest')
    prerequisites=['03_scripts/17_g4p_sealed_test.py',
        '03_scripts/30_rev_evaluate.py','03_scripts/30d_rev_d_hf4.py',
        '03_scripts/14c_m0b_physical_library.py',
        '03_scripts/ktc_vendor/Mesh_dense.mat',
        '03_scripts/ktc_vendor_matlab/Mesh_dense.mat',
        '03_scripts/ktc_vendor/KTCFwd.py','03_scripts/ktc_vendor/KTCMeshing.py',
        '03_scripts/03e_parity_gt_final.py',
        '04_runs/EAG_S03a_formal_revalidation/checks.json',
        '04_runs/EAG_G4P/levels_per_seed_scores.csv',
        '04_runs/EAG_G4P/predictions_lock.json',
        '04_runs/EAG_M0_contact/range_rule.json',
        '04_runs/EAG_S08_classical/test_ids_200.txt',
        '02_data_sim/SIM_KTC32_V1/sample_000742.mat',
        TRAIN_REL+'/ref.mat']
    prerequisites += [TRAIN_REL+f'/data{i}.mat' for i in range(1,5)]
    prerequisites += [DEV_GT_REL+f'/true{i}.mat' for i in range(1,5)]
    for rel in prerequisites:
        fixed={'03_scripts/30d_rev_d_hf4.py':REV_HF4_SCRIPT_SHA,
               '03_scripts/03e_parity_gt_final.py':REV_S03A_SHA,
               '03_scripts/17_g4p_sealed_test.py':'28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa',
               '03_scripts/30_rev_evaluate.py':'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6',
               '03_scripts/14c_m0b_physical_library.py':'4ebd63e2fca8e61f534c15ff949ccb4704b3d3212b74378ee610a4f57f8e5756'}
        lock=fixed.get(rel)
        inputs[rel]=filehash(rel,lock)
    record=json.loads((ROOT/'04_runs/EAG_S03a_formal_revalidation/checks.json').read_text())
    hard(record.get('status')=='PASS' and record.get('parity_pass') is True and
         float(record.get('parity_max_relative_error',float('inf')))<1e-6,
         'Frozen S03a parity record not PASS')
    hard(record.get('mesh_sha256')==inputs['03_scripts/ktc_vendor_matlab/Mesh_dense.mat'],
         'Generator mesh differs from frozen S03a source')
    registry=ROOT/'RUN_REGISTRY.md'
    hard(registry.is_file() and
         '| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |' in registry.read_text('utf-8'),
         'RUN_REGISTRY.md missing or unknown schema')
    rule=json.loads((ROOT/'04_runs/EAG_M0_contact/range_rule.json').read_text())
    hard(float(rule['scale_s'])==FROZEN_SCALE,
         'M0 frozen contact scale changed')
    lock=json.loads((ROOT/'04_runs/EAG_G4P/predictions_lock.json').read_text())
    hard(lock.get('status')=='PREDICTIONS_LOCKED',
         'Sealed G4P prediction archive not frozen')
    print(f'REV2_A_PREFLIGHT_PASS sealed={len(released)+len(truths)+len(full)} '+
          'development_gt=4 frozen_s03a=YES',flush=True)
    return inputs,rule


def channel_classes(inj,mpat):
    hard(np.asarray(inj).shape==(32,76) and np.asarray(mpat).shape==(32,31),
         'Invalid KTC protocol shapes')
    classes=[]
    for i in range(76):
        current=np.flatnonzero(inj[:,i])
        hard(len(current)==2 and np.all(current%2==0),'Current electrodes not 16 odd')
        for j in range(31):
            measured=np.flatnonzero(mpat[:,j])
            hard(len(measured)==2,'KTC measurement not electrode pair')
            distances=[min((int(e)-int(c))%32,(int(c)-int(e))%32)
                       for e in measured for c in current]
            nearest=min(distances)
            classes.append({'channel':31*i+j,'inj_index':i,'meas_index':j,
                            'class':('on_current' if nearest==0 else
                                     'neighbour_1' if nearest==1 else
                                     'neighbour_2' if nearest==2 else 'far'),
                            'nearest_ring_distance':nearest})
    out=pd.DataFrame(classes)
    counts=out['class'].value_counts().to_dict()
    hard(len(out)==N and counts.get('on_current')==284 and
         sum(counts.values())==N, 'On-current 284 classification failure')
    return out,counts


def quadratic_element_centroid_area(g, tris):
    """Order-agnostic centroid and area of three-/six-node FEM triangles.

    Six-node triangles need not list their 3 corner nodes first. Calculate
    the element centroid from every local node and polygon area from their
    physical coordinates sorted around that centroid. No element is discarded.
    """
    g=np.asarray(g,dtype=np.float64)
    tris=np.asarray(tris,dtype=np.int64)
    hard(g.ndim==2 and g.shape[1]==2 and np.isfinite(g).all() and
         tris.ndim==2 and tris.shape[1] in (3,6) and len(tris)>0 and
         tris.min()>=0 and tris.max()<len(g),
         'Invalid physical triangular FEM topology')
    hard(np.all(np.apply_along_axis(lambda x: len(set(x))==len(x),1,tris)),
         'Repeated node within a physical triangle')
    pts=g[tris]
    center=pts.mean(axis=1)
    offset=pts-center[:,None,:]
    order=np.argsort(np.arctan2(offset[:,:,1],offset[:,:,0]),axis=1)
    ring=np.take_along_axis(pts,order[:,:,None],axis=1)
    edge=np.roll(ring,-1,axis=1)
    area=.5*np.abs(np.sum(ring[:,:,0]*edge[:,:,1]-ring[:,:,1]*edge[:,:,0],axis=1))
    bad=np.flatnonzero(~np.isfinite(area)|(area<=0))
    hard(len(bad)==0,
         f'Degenerate FEM element outline n_bad={len(bad)} first={bad[:8].tolist()}')
    hard(np.isfinite(center).all(), 'Invalid quadratic element centroid')
    return center,area


def gt_to_mesh_centroid_vote(gt, mesh):
    """Classify element centroids; area-weighted majority projects labels to nodes.

    The FEM vendor accepts a nodal conductivity vector, not cellwise fields.
    Projection type and ambiguity are explicitly recorded in provenance.
    """
    g=np.asarray(mesh.g,dtype=np.float64)
    hard(g.ndim==2 and g.shape[1]==2 and len(g)==14868,
         'Expected physical g2 conductivity nodes, not aligned solver coordinates')
    hard(gt.shape==(256,256) and np.isin(gt,(0,1,2)).all(),
         'Invalid GT label image')
    tris=np.asarray([np.asarray(element.Topology).reshape(-1) for element in mesh.Element])
    hard(tris.ndim==2 and tris.shape[1]>=3 and np.issubdtype(tris.dtype,np.integer),
         'Invalid triangular FEM topology')
    hard(tris.min()>=0 and tris.max()<len(g),'Quadratic element node index invalid')
    # A quadratic triangle can interleave corner and mid-edge nodes; its first
    # three topology nodes are NOT necessarily the three geometric corners.
    # All six nodes lie on the curved triangle outline. Their mean equals the
    # corner centroid for straight-sided triangles, independently of local order.
    center,area=quadratic_element_centroid_area(g,tris)
    spacing=0.23/256
    col=np.clip(np.rint((center[:,0]+0.115)/spacing-0.5).astype(int),0,255)
    row=np.clip(np.rint((0.115-center[:,1])/spacing-0.5).astype(int),0,255)
    label=gt[row,col].astype(int)
    vote=np.zeros((len(g),3),float)
    for v in range(tris.shape[1]):
        np.add.at(vote,(tris[:,v],label),area)
    hard((vote.sum(axis=1)>0).all(),'Orphan FEM node without element centroid vote')
    nodal=np.argmax(vote,axis=1)
    hard(np.isin(nodal,(0,1,2)).all(),'Nodal projection invalid')
    return nodal,dict(n_elements=len(tris),n_nodes=len(g),
                      ambiguous_nodes=int((np.sort(vote,axis=1)[:,-1] <=
                                            np.sort(vote,axis=1)[:,-2]+1e-18).sum()))


def gt_conductivity(nodal,low,high):
    sigma=np.full((len(nodal),1),SIGMA_BG,float)
    sigma[nodal==1]=low
    sigma[nodal==2]=high
    hard(np.isfinite(sigma).all() and (sigma>0).all(),
         'Invalid conductivity interpolation')
    return sigma


def class_medians(raw,ref,classes,phantom,method,setting='raw'):
    hard(len(raw)==len(ref)==N,'Invalid residual vector length')
    valid=(np.abs(ref)>=.05*np.max(np.abs(ref))) & np.isfinite(raw)
    records=[]
    for name in ('on_current','neighbour_1','neighbour_2','far'):
        chosen=valid & (classes==name)
        hard(int(chosen.sum())>=5,f'No robust {name} valid channel subset')
        records.append({'phantom':phantom,'setting':setting,'source':method,
                        'class':name,'median':float(np.median(raw[chosen])),
                        'n_valid':int(chosen.sum())})
    return records,valid


def pearson_safe(x,y):
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:
        return float('nan')
    return float(pearsonr(x,y).statistic)


def fit_components(q,p):
    hard(len(q)==len(p) and len(q)>16 and np.isfinite(q).all() and
         np.isfinite(p).all(), 'Invalid joint fit data')
    ssq=float(np.sum(q*q))
    sst=float(np.sum((q-q.mean())**2))
    hard(ssq>1e-25, 'Degenerate joint response, zero-reference R2 undefined')
    beta0=float((p@q)/(p@p)) if p@p>1e-30 else 0.
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(p)),p]),q,rcond=None)[0]
    # Explained squared response relative to the physical null q=0, rather
    # than a centred R2 in which the constant-g model is always zero.
    def r2(a):return float(1-np.sum((q-a)**2)/ssq)
    return {'g':float(1+coef[0]),'beta':float(coef[1]),
            'r2_g':r2(np.full(len(q),q.mean())),
            'r2_beta':r2(beta0*p),
            'r2_both':r2(coef[0]+coef[1]*p),
            'r2_both_centered':float(1-np.sum((q-coef[0]-coef[1]*p)**2)/sst) if sst>0 else 1.0,
            'beta_only':beta0,'increment_contact_over_gain':r2(coef[0]+coef[1]*p)-r2(np.full(len(q),q.mean()))}


def extract_augmentation_gain():
    source=ROOT/'04_runs/EAG_G4P/levels_per_seed_scores.csv'
    df=pd.read_csv(source)
    hard({'level','phantom','model','official_ktc_score'}.issubset(df.columns),
         'G4P level CSV schema differs from frozen source')
    rows=[]
    for L in range(1,8):
        for p in range(1,4):
            d=df[(df.level==L)&(df.phantom==p)]
            a=d[d.model.isin([f'S-CA_s{s}' for s in (42,43,44)])]
            b=d[d.model.isin([f'S-B_s{s}' for s in (42,43,44)])]
            hard(len(a)==len(b)==3 and a.model.nunique()==b.model.nunique()==3,
                 f'G4P 3-seed level input incomplete L{L}_P{p}')
            rows.append({'phantom':f'L{L}_P{p}',
                         'gain_score':float(a.official_ktc_score.mean()-b.official_ktc_score.mean())})
    return pd.DataFrame(rows)


def boot_rho(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    hard(len(x)==len(y)==21,'Bootstrap requires 21 independent phantom units')
    hard(np.std(x)>0 and np.std(y)>0,'Dose-response Spearman undefined')
    rng=np.random.default_rng(42)
    results=[]
    for _ in range(BOOT):
        idx=rng.integers(0,len(x),len(x))
        if np.std(x[idx])>0 and np.std(y[idx])>0:
            v=spearmanr(x[idx],y[idx]).statistic
            if np.isfinite(v):results.append(v)
    hard(len(results)>=BOOT*0.95,'Bootstrap degeneracy >5%')
    return {'spearman_rho':float(spearmanr(x,y).statistic),
            'ci95':[float(a) for a in np.percentile(results,[2.5,97.5])],
            'n_bootstrap_valid':len(results)}


def save_bytes(path,payload,resume=False):
    path=Path(path)
    if path.exists():
        hard(resume and path.read_bytes()==payload,
             f'Existing output differs or missing --resume: {path}')
        return
    pending=path.with_name(path.name+'.pending')
    hard(path.parent.is_dir() and not pending.exists(),
         f'Output directory/pending conflict: {path}')
    try:
        with pending.open('xb') as f:
            f.write(payload);f.flush();os.fsync(f.fileno())
        hard(not path.exists(),'Concurrent write detected')
        os.replace(pending,path)
    finally:pending.unlink(missing_ok=True)


def save_json(path,value,resume=False):
    save_bytes(path,(json.dumps(value,ensure_ascii=False,allow_nan=False,
                               indent=2,sort_keys=True)+'\n').encode(),resume)


def save_csv(path,rows,resume=False):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    save_bytes(path,df.to_csv(index=False,float_format='%.16g').encode('utf-8'),resume)


def plot_q(frame,path,resume):
    if path.exists():
        hard(resume,'Existing figure without --resume');return
    fig,ax=plt.subplots(figsize=(13,5))
    for cl in ('on_current','neighbour_1','neighbour_2','far'):
        x=frame[(frame.setting=='highcontrast')&(frame['class']==cl)]
        ax.plot(np.arange(len(x)),100*x['median'].to_numpy(),label=cl,marker='.',linewidth=.7)
    ax.axhline(0,color='gray',linewidth=.5)
    ax.set(xlabel='Phantom index (dev 1–4, then 21 evaluation phantoms)',
           ylabel='Residual relative change (%)',title='REV2-A: residual by measurement-channel class')
    ax.legend();fig.tight_layout()
    temp=path.with_name(path.stem+'.pending.png')
    hard(not temp.exists(),'Pending figure conflict')
    try:fig.savefig(temp,dpi=180);os.replace(temp,path)
    finally:plt.close(fig);temp.unlink(missing_ok=True)


def plot_dose(frame,path,resume):
    if path.exists():
        hard(resume,'Existing figure without --resume');return
    fig,ax=plt.subplots(figsize=(6,5))
    ax.scatter(100*np.abs(frame.g-1),frame.gain_score)
    for r in frame.itertuples():ax.annotate(r.phantom,(100*abs(r.g-1),r.gain_score),fontsize=6)
    ax.set(xlabel='|g - 1| (%)',ylabel='S-CA minus S-B, mean KTC',
           title='REV2-A: post-hoc gain versus measured multiplicative residual')
    fig.tight_layout()
    temp=path.with_name(path.stem+'.pending.png')
    hard(not temp.exists(),'Pending figure conflict')
    try:fig.savefig(temp,dpi=180);os.replace(temp,path)
    finally:plt.close(fig);temp.unlink(missing_ok=True)


def registry_row(sha):
    path=ROOT/'RUN_REGISTRY.md'
    hard(path.is_file(),'RUN_REGISTRY.md missing; cannot use registry without project state')
    txt=path.read_text('utf-8')
    header='| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |'
    hard(header in txt,'Frozen RUN_REGISTRY table format differs')
    row=(f'| {RUN_NAME} | REV2-A post hoc gain analysis | '
         f'03_scripts/31c_rev2_gain_analysis_hf3.py@{sha} | KTC2023 manifest | 42 | '
         f'04_runs/{RUN_NAME}/ | PASS | {utc()[:10]} |')
    hard(f'| {RUN_NAME} |' not in txt,'Registry entry already exists, do not duplicate')
    # Registry is a Director-authorized append-only exception to run-only output.
    with path.open('a',encoding='utf-8') as f:
        f.write(('' if txt.endswith('\n') else '\n')+row+'\n')
        f.flush();os.fsync(f.fileno())




class _Tee:
    def __init__(self, original, sink):
        self.original=original;self.sink=sink
    def write(self, message):
        self.original.write(message);self.sink.write(message)
    def flush(self):
        self.original.flush();self.sink.flush()
    def isatty(self):return False

def preflight():
    inputs,rule=verified_inputs()
    inj,mpat,_=train_inputs()
    channels,counts=channel_classes(inj,mpat)
    hard(counts.get('on_current')==284,'Incorrect injection/measurement geometry')
    # Cross-check independent, verbatim G4P oncurrent criterion.
    truth=sum(bool(set(np.flatnonzero(inj[:,i])) & set(np.flatnonzero(mpat[:,j])))
              for i in range(76) for j in range(31))
    hard(truth==284,'On-current definition differs from G4P')
    return inputs,rule,inj,mpat,channels,counts


def self_test():
    gt=np.zeros((256,256),dtype=np.uint8);gt[128,128]=1
    class Fake:pass
    f=Fake();f.g=np.array([[-0.0003,-0.0003],[0.0005,-0.0003],[0.0,0.0005]])
    # Test projection independently on miniature topology, full production
    # function has strict 14868-node mesh check.
    # Six-node quadratic ordering: corner, mid-edge, corner, mid-edge,
    # corner, mid-edge. The first 3 are collinear, so HF2 returned area 0.
    tri=np.array([[0.,0.],[1.,0.],[2.,0.],[1.,1.],[0.,2.],[0.,1.]])
    order=np.array([[0,1,2,3,4,5],[3,4,5,0,1,2]],dtype=np.int64)
    cen,area=quadratic_element_centroid_area(tri,order)
    hard(np.allclose(cen,[[2/3,2/3],[2/3,2/3]],rtol=0,atol=1e-14)
         and np.allclose(area,[2.,2.],rtol=0,atol=1e-14),
         'Quadratic centroid/area permutation self-test failed')
    print('REV2_A_QUADRATIC_TRIANGLE_AREA_SELF_TEST_PASS',flush=True)
    p=np.arange(1.,21.);q=0.2+0.3*p
    fit=fit_components(q,p)
    hard(abs(fit['g']-1.2)<1e-12 and abs(fit['beta']-.3)<1e-12 and
         abs(fit['r2_both']-1)<1e-12,'Joint least-squares synthetic self-check invalid')
    a=np.arange(20,dtype=float);b=2*a+3
    hard(abs(pearson_safe(a,b)-1)<1e-12,'Correlation self-check invalid')
    print('REV2_A_SELF_TEST_PASS no_writes=True',flush=True)


def main():
    ap=argparse.ArgumentParser(description='REV2-A CPU, 25-phantom post-hoc gain/contact audit')
    g=ap.add_mutually_exclusive_group()
    g.add_argument('--self-test',action='store_true')
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if args.self_test:self_test();return
    started=utc();tic=time.perf_counter()
    inputs,rule,inj,mpat,channels,counts=preflight()
    if args.preflight:
        print('REV2_A_READ_ONLY_PREFLIGHT_PASS counts='+json.dumps(counts,sort_keys=True),flush=True)
        return
    if args.resume:
        hard(RUN.is_dir() and (RUN/'checkpoints').is_dir(),
             'RESUME requires existing REV2-A run and checkpoints')
        hard(not (RUN/'DONE.json').exists(), 'Completed REV2-A cannot be overwritten')
    else:
        hard(not RUN.exists() and not (ROOT/'RUN_REGISTRY.md').read_text('utf-8').find(
            f'| {RUN_NAME} |')>=0,'Existing run or registry entry: no overwrite')
        RUN.mkdir(parents=True,exist_ok=False)
        (RUN/'checkpoints').mkdir(exist_ok=False)
    # Run-scoped logs, never logs in sealed data or frozen runs.
    _execution_log=(RUN/'execution.log').open('a',encoding='utf-8',buffering=1)
    sys.stdout=_Tee(sys.stdout,_execution_log)
    sys.stderr=_Tee(sys.stderr,_execution_log)
    # The source mesh g2 is physical; solve on HF4 aligned mesh.g.
    solver,mesh=rev_e4_dense_forward(inj,mpat)
    source_mat=loadmat(rpath('03_scripts/ktc_vendor_matlab/Mesh_dense.mat'),
                      variable_names=['Mesh2'],struct_as_record=False,squeeze_me=True)
    hard('Mesh2' in source_mat,'MATLAB source generator mesh missing Mesh2')
    mg=np.asarray(source_mat['Mesh2'].g,dtype=float)
    hard(mg.shape==mesh.g.shape and np.max(np.abs(mg-mesh.g))<1e-12,
         'Python/vendor nodal ordering differs from MATLAB generator')
    sigma0=np.full((len(mesh.g),1),SIGMA_BG)
    z0=np.full(32,Z0)
    Uhom=forward(solver,sigma0,z0)
    sid=742
    sample=loadmat(ROOT/f'02_data_sim/SIM_KTC32_V1/sample_{sid:06d}.mat',
                   variable_names=('Uref',))
    sim_ref=v2356(sample['Uref'],'V1 homogeneous Uref')
    e=float(np.max(np.abs(Uhom-sim_ref))/max(np.max(np.abs(sim_ref)),1e-30))
    hard(e<1e-9,f'Required HF4 homogeneous clean FEM mismatch e={e}')
    print(f'REV2_A_HF4_CLEAN_FORWARD_PASS rel_max={e:.12g}',flush=True)
    # Uniform incremental contact resistance uses s*ones(32), not a response
    # calibrated on the measured evaluation phantoms.
    Ucontact=forward(solver,sigma0,z0+FROZEN_SCALE*np.ones(32))
    D=Ucontact-Uhom
    # Source 14c definition: D=U(sigma_bg,z0+s*dz)-U(sigma_bg,z0).
    hard(np.isfinite(D).all() and np.linalg.norm(D)>0,'Common-contact response invalid')
    class_array=channels['class'].to_numpy()
    trainref=loadmat(rpath(TRAIN_REL+'/ref.mat'),variable_names=('Uelref',))
    dev_ref=v2356(trainref['Uelref'],'Development reference')
    cases=[]
    for p in range(1,5):
        rel=TRAIN_REL+f'/data{p}.mat'
        u=loadmat(rpath(rel),variable_names=('Uel',))['Uel']
        gt=loadmat(rpath(DEV_GT_REL+f'/true{p}.mat'),
                   variable_names=('truth',))['truth']
        cases.append((f'DEV_P{p}',v2356(u,'Dev U'),dev_ref,label_image(gt,'Dev GT')))
    for level in range(1,8):
        prefix=KTC_REL+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{level}/'
        r=v2356(loadmat(rpath(prefix+'ref.mat',sealed=True),
                           variable_names=('Uelref',))['Uelref'],'Full sealed reference')
        for p in range(1,4):
            u=loadmat(rpath(prefix+f'data{p}.mat',sealed=True),
                      variable_names=('Uel',))['Uel']
            gt=loadmat(rpath(KTC_REL+f'/EvaluationData/EvaluationData/GroundTruths/level_{level}/{p}_true.mat',sealed=True),
                       variable_names=('truth',))['truth']
            cases.append((f'L{level}_P{p}',v2356(u,'Sealed U'),r,label_image(gt,'Sealed GT')))
    hard(len(cases)==25,'Expected 4+21 phantoms')
    rawrows=[];qrows=[];fitrows=[];projrows=[];farcorr=[]
    for idx,(key,U,Uref,gt) in enumerate(cases,1):
        ck=RUN/'checkpoints'/f'{key}.json'
        if ck.is_file():
            hard(args.resume,'Existing case checkpoint requires --resume')
            part=json.loads(ck.read_text('utf-8'))
            hard(part['case']==key and part['source_SHA']==inputs[
                (TRAIN_REL+f'/data{int(key[-1])}.mat') if key.startswith('DEV_') else
                 KTC_REL+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{key[1]}/data{key[-1]}.mat'],
                 'Resumed checkpoint input SHA differs')
            print(f'REV2_A_REUSE_CHECKPOINT={key}',flush=True)
        else:
            valid=(np.abs(Uref)>=.05*np.max(np.abs(Uref)))
            rel=np.full(N,np.nan,float);rel[valid]=(U[valid]-Uref[valid])/Uref[valid]
            rr,_=class_medians(rel,Uref,class_array,key,'measured')
            if key=='DEV_P4':
                measured=next(v['median'] for v in rr if v['class']=='on_current')
                hard(abs(100*measured+7.60)<=.05,
                     f'P4 on-current check vs Director reference -7.60 % FAIL: {100*measured}')
                print(f'REV2_A_P4_ONCURRENT_CHECK_PASS value_percent={100*measured:.5f}',flush=True)
            nodal,pr=gt_to_mesh_centroid_vote(gt,mesh)
            inside=np.hypot(*np.meshgrid(-.115+(.5+np.arange(256))*.23/256,
                                                -.115+(.5+np.arange(256))*.23/256))<=.115
            frac=float(np.mean(gt[inside]!=0))
            qres=[]; fits=[]; modelcorr=[]
            for name,low,high in [('highcontrast',.00745,74.5),
                                  ('generator_midpoints',.075,5.5)]:
                predicted=forward(solver,gt_conductivity(nodal,low,high),z0)
                # q=(U/Uref)/(Uobj/Uhom)-1; limit to reliable reference channels.
                good=valid & (np.abs(Uhom)>.05*np.max(np.abs(Uhom))) & (np.abs(predicted)>1e-20)
                hard(good.sum()>=50,'Insufficient reliable FEM/reference channels')
                q=np.full(N,np.nan,float)
                q[good]=(U[good]/Uref[good])/(predicted[good]/Uhom[good])-1
                qres.extend(class_medians(q,Uref,class_array,key,'FEM-residual',name)[0])
                pvec=np.zeros(N,float);pvec[good]=D[good]/Uhom[good]
                f=fit_components(q[good],pvec[good])
                f.update(phantom=key,setting=name,n_valid=int(good.sum()),
                         gt_inclusion_area_fraction=frac)
                fits.append(f)
                far=good & (class_array=='far')
                obs=(U[far]-Uref[far])/Uref[far]
                sim=(predicted[far]-Uhom[far])/Uhom[far]
                pc=pearson_safe(obs,sim)
                modelcorr.append(dict(phantom=key,setting=name,
                                      far_model_data_pearson=pc if np.isfinite(pc) else None,
                                      far_channels=int(far.sum())))
            source=(TRAIN_REL+f'/data{int(key[-1])}.mat') if key.startswith('DEV_') else (
                KTC_REL+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{key[1]}/data{key[-1]}.mat')
            part={'case':key,'source_SHA':inputs[source],'raw':rr,'residual':qres,
                  'fits':fits,'projection':dict(phantom=key,**pr),
                  'far_corr':modelcorr}
            save_json(ck,part)
            print(f'REV2_A_CASE_DONE={idx}/25 {key}',flush=True)
        rawrows.extend(part['raw']);qrows.extend(part['residual'])
        fitrows.extend(part['fits']);projrows.append(part['projection'])
        farcorr.extend(part['far_corr'])
    raw=pd.DataFrame(rawrows);q=pd.DataFrame(qrows)
    fit=pd.DataFrame(fitrows);far_df=pd.DataFrame(farcorr)
    hard(len(raw)==100 and len(q)==200 and len(fit)==50,
         'A25 expected row counts differ')
    main=q[q.setting=='highcontrast'].pivot(index='phantom',columns='class',values='median')
    main=main.reindex([c[0] for c in cases])
    on=main['on_current'].to_numpy();n1=main['neighbour_1'].to_numpy()
    r_pearson=pearson_safe(on,n1)
    r_spearman=float(spearmanr(on,n1).statistic)
    slope=float(np.polyfit(on,n1,1)[0])
    selected=fit[fit.setting=='highcontrast'].set_index('phantom').reindex(main.index)
    area_spearman=float(spearmanr(selected.g,selected.gt_inclusion_area_fraction).statistic)
    gain=extract_augmentation_gain()
    combined=gain.merge(selected[['g']].reset_index(),on='phantom',validate='one_to_one')
    hard(np.isfinite([r_pearson,r_spearman,slope,area_spearman]).all(),
         '25-phantom correlations undefined; do not fabricate statistics')
    boot=boot_rho(np.abs(combined.g.to_numpy()-1),combined.gain_score.to_numpy())
    summary={'run_name':RUN_NAME,'n_phantoms':25,'n_dev':4,'n_sealed':21,
             'oncurrent_channels':counts['on_current'],'classes':counts,
             'joint_fit_definition':'q=(g-1)+beta*p; p=(U(z0+s)-U(z0))/Uhom, s=frozen M0 scale',
             'component_r2_definition':'zero-reference R2 = 1 - SSE / sum(q^2); ordinary centred R2 for joint fit separately',
             'gt_mesh_mapping':'element centroid labels; area-weighted majority vote to nodal sigma',
             'sim_conductivity_settings':{'highcontrast':[.00745,74.5],
                                          'generator_midpoints':[.075,5.5]},
             'hf4_clean_forward_relative_max':e,
             'q_on_neighbour_pearson':r_pearson,
             'q_on_neighbour_spearman':r_spearman,
             'q_on_neighbour_slope':slope,
             'g_vs_gt_area_spearman':area_spearman,
             'joint_fit_r2_mean':{x:{k:float(fit[fit.setting==x][k].mean())
                                     for k in ('r2_g','r2_beta','r2_both','increment_contact_over_gain')}
                                  for x in ('highcontrast','generator_midpoints')},
             'dose_response':boot,
             'far_model_data_pearson_median':{x:float(far_df[far_df.setting==x].far_model_data_pearson.median())
                                             for x in ('highcontrast','generator_midpoints')},
             'projection_ambiguity':projrows}
    save_csv(RUN/'classes.csv',channels,args.resume)
    save_csv(RUN/'raw_r_by_class.csv',raw,args.resume)
    save_csv(RUN/'residual_q_by_class.csv',q,args.resume)
    save_csv(RUN/'joint_fit.csv',fit,args.resume)
    save_csv(RUN/'far_model_data_correlation.csv',far_df,args.resume)
    save_csv(RUN/'dose_response.csv',combined,args.resume)
    save_json(RUN/'summary.json',summary,args.resume)
    plot_q(q,RUN/'fig_q_by_channel_class.png',args.resume)
    plot_dose(combined,RUN/'fig_gain_dose_response.png',args.resume)
    outputs=[p for p in sorted(RUN.iterdir()) if p.is_file() and p.name!='execution.log']
    prov={'analysis_type':ANALYSIS_TYPE,'run_name':RUN_NAME,
          'script_sha256':digest(Path(__file__)),
          'start_utc':started,'end_utc':utc(),
          'elapsed_seconds':time.perf_counter()-tic,
          'inputs_sha256':inputs,'outputs_sha256':{p.name:digest(p) for p in outputs},
          'seed':42,'cpu_only':True,'frozen_runs_read_only':True,
          'gt_mesh_projection':summary['gt_mesh_mapping']}
    save_json(RUN/'provenance.json',prov,args.resume)
    registry_row(prov['script_sha256'])
    save_json(RUN/'DONE.json',{'status':'COMPLETE','output_sha256':
                              {p.name:digest(p) for p in RUN.iterdir() if p.is_file() and p.name!='execution.log'}},args.resume)
    print('=== REV2 SUMMARY '+RUN_NAME+' ===',flush=True)
    print('N_PHANTOMS=25 N_DEV=4 N_SEALED=21',flush=True)
    print('CHANNEL_COUNTS='+json.dumps(counts,sort_keys=True),flush=True)
    print('HF4_REL_MAX='+f'{e:.4f}',flush=True)
    for name,d in [('RAW_R',raw),('RESIDUAL_Q',q)]:
        for row in d.to_dict('records'):
            print(f'{name} phantom={row["phantom"]} setting={row["setting"]} class={row["class"]} '
                  f'median={row["median"]:.4f} n={row["n_valid"]}',flush=True)
    for row in fit.itertuples():
        print(f'JOINT phantom={row.phantom} setting={row.setting} g={row.g:.4f} beta={row.beta:.4f} '
              f'R2_G={row.r2_g:.4f} R2_CONTACT={row.r2_beta:.4f} R2_BOTH={row.r2_both:.4f}',flush=True)
    print(f'CORR_25_PEARSON={r_pearson:.4f} SPEARMAN={r_spearman:.4f} SLOPE={slope:.4f}',flush=True)
    print(f'DOSE_RHO={boot["spearman_rho"]:.4f} CI95=[{boot["ci95"][0]:.4f},{boot["ci95"][1]:.4f}]',flush=True)
    print('INPUT_FILES_SHA256='+str(len(inputs))+' SOURCE_SHA256='+prov['script_sha256'],flush=True)
    print('REV2_A_RUN_PASS provenance=COMPLETE frozen_runs=READ_ONLY',flush=True)

if __name__=='__main__':
    main()
