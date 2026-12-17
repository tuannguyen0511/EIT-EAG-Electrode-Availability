#!/usr/bin/env python3
"""REV3-A3b R2: read-only numerical audit of S04/REV1 E10/REV3-A3 OED_D.

Assumption: the existing original 43-run directory is EMPTY from the verified
full-logdet HARD STOP; this new version may complete that SAME run only with
explicit --resume and must never overwrite existing or frozen output files.
S04 numeric reproduction uses its original strict absolute 1e-4 threshold.
A failed S04 equality is recorded, not relabeled PASS or used for calibration.
The E10 0.745 S/m Jacobian is compared explicitly with A3 1.0 S/m.
Missing frozen S04 single-electrode values are recorded as unavailable.
Source routines copied from 04_oed_descriptors.py and 27_rev_oed.py; no
imports from other project scripts, read-only source runs.
"""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['BLIS_NUM_THREADS']='1'
import argparse, csv, hashlib, importlib.util, io, json, math, re, sys, tempfile, types
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.linalg import cholesky, solve_triangular

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'03_scripts/ktc_vendor'
NAME='EAG_REV3_A3_oed_audit'
RUN=ROOT/'04_runs'/NAME
S04='04_runs/EAG_S04_oed'
REV1='04_runs/EAG_REV_A_oed'
A3='04_runs/EAG_REV3_A3_protocol'
REAL='01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python'
MESH=f'{REAL}/Mesh_sparse.mat'
REFERENCE=f'{REAL}/TrainingData/ref.mat'
BATTERY='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
BATT_SHA='bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7'
S04_PARQUET_SHA='856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2'
A3_SCRIPT_SHA='6e22319e1dc5fcddc1ea8d69a6b87858e922ecaac6e614ce074f0eedac49271a'
ORIGINAL_43_SHA='ade0716394100bc20ed7d3f9643661a798191ef24a2cbed492af9ab759e616be'
S04_LOGDET_ABS_TOL=1e-4
CHANNELS=2356
REPLAY_ELECTRODES=(1,2,3,9,32)
ANALYSIS_TYPE='post hoc (REV3), no model selection on sealed data'
RESUME=False
INPUT_SHA={}

def hard(cond,why):
    if not bool(cond):
        raise RuntimeError('REV3_A3B_HARD_STOP: '+str(why))

def utc():return datetime.now(timezone.utc).isoformat()

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as inp:
        for chunk in iter(lambda:inp.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()

def path(rel):
    hard('evaluationdata' not in str(rel).lower(),'Sealed inputs forbidden')
    p=(ROOT/rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()) and p.is_file(),'Missing/outside input: '+str(rel))
    digest=sha256(p)
    hard(rel not in INPUT_SHA or INPUT_SHA[rel]==digest,'Input changed: '+str(rel))
    INPUT_SHA[rel]=digest
    return p

def require(frame,keys,name):
    missing=set(keys)-set(frame.columns)
    hard(not missing,f'{name} missing columns {sorted(missing)}')
    return frame

def mesh_from_mat(d, suffix):
    """Exact mesh construction sequence from audited S01."""
    if suffix == "":
        hkey, gkey = "H", "g"
        fkey, ekey, nkey = "elfaces", "ElementE", "Node"
        tkey = "Element"
    else:
        hkey, gkey = "H2", "g2"
        fkey, ekey, nkey = "elfaces2", "Element2E", "Node2"
        tkey = "Element2"

    H = d[hkey]
    g = d[gkey]
    elfaces = d[fkey][0].tolist()

    element_t = d[tkey]["Topology"].tolist()
    for k in range(len(element_t)):
        element_t[k] = element_t[k][0].flatten()

    element_e = d[ekey].tolist()
    for k in range(len(element_e)):
        if len(element_e[k][0]) > 0:
            v = element_e[k][0][0]
            element_e[k] = [v[0], v[1:len(v)]]
        else:
            element_e[k] = []

    node_c = d[nkey]["Coordinate"]
    node_e = d[nkey]["ElementConnection"]

    nodes = [
        KTCMeshing.NODE(coord[0].flatten(), [])
        for coord in node_c
    ]
    for k in range(node_c.shape[0]):
        nodes[k].ElementConnection = node_e[k][0].flatten()

    elements = [
        KTCMeshing.ELEMENT(ind, [])
        for ind in element_t
    ]
    for k in range(len(element_t)):
        elements[k].Electrode = element_e[k]

    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)

def physical_mask(e_off, inj, mpat):
    """1-based electrode indices; injection-major flattening."""
    off = np.asarray(e_off, dtype=np.int64).reshape(-1)

    hard(len(np.unique(off)) == len(off),
         "duplicate disabled electrode")
    hard(bool(np.all((off >= 1) & (off <= 32))),
         "E_off outside 1..32")

    if len(off):
        inj_ok = ~np.any(inj[off - 1, :] != 0, axis=0)
        meas_ok = ~np.any(mpat[off - 1, :] != 0, axis=0)
    else:
        inj_ok = np.ones(76, dtype=bool)
        meas_ok = np.ones(31, dtype=bool)

    mask = (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)
    hard(mask.shape == (2356,), "mask length mismatch")

    return mask, int(inj_ok.sum())

def posterior_stats(precision, block_size=128):
    """
    Exact trace(A^-1) and logdet(A) from Cholesky.
    Block triangular solves bound temporary memory.
    No explicit inverse of posterior precision.
    """
    hard(np.isfinite(precision).all(),
         "nonfinite posterior precision")

    C = cholesky(
        precision,
        lower=True,
        check_finite=False
    )

    diagonal = np.diag(C)
    hard(bool(np.all(diagonal > 0)),
         "nonpositive Cholesky diagonal")

    logdet_precision = float(
        2.0 * np.log(diagonal).sum()
    )

    n = precision.shape[0]
    trace_inverse = 0.0

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        width = stop - start

        rhs = np.zeros((n, width), dtype=np.float64)
        rhs[start + np.arange(width), np.arange(width)] = 1.0

        # C * Y = I_block.
        # trace(A^-1) = ||C^-1||_F^2.
        Y = solve_triangular(
            C, rhs,
            lower=True,
            check_finite=False
        )

        trace_inverse += float(np.sum(Y * Y))

    hard(np.isfinite(trace_inverse) and trace_inverse > 0,
         "invalid posterior covariance trace")
    hard(np.isfinite(logdet_precision),
         "invalid precision log determinant")

    return trace_inverse, logdet_precision

def build_battery(inj,mpat):
    bat=json.loads(path(BATTERY).read_text('utf-8'))
    hard(int(bat.get('n_masks',-1))==196 and len(bat.get('masks',[]))==196,'Mask battery !=196')
    hard('injection-major' in bat.get('ordering','').lower(),'Mask ordering mismatch')
    mapdf=require(pd.read_csv(path(MAP)),['mask_id','mask_hash','canonical_mask_id'],MAP)
    hard(len(mapdf)==196 and mapdf.mask_id.is_unique,'Canonical map must contain 196 entries')
    canonical={}
    for record in bat['masks']:
        mid=str(record['id']);off=tuple(map(int,record['E_off']))
        hard(len(off)==int(record['k']) and len(set(off))==len(off),'Invalid battery mask '+mid)
        valid,ninj=physical_mask(off,inj,mpat)
        digest=hashlib.sha256(np.ascontiguousarray(valid).tobytes()).hexdigest()
        mr=mapdf.loc[mapdf.mask_id.eq(mid)]
        hard(len(mr)==1,'Missing mask-map '+mid)
        hard(str(mr.iloc[0].mask_hash)==digest and int(valid.sum())==int(record['N_valid']) and
             ninj==int(record['N_inj']),'Mask physics/hash mismatch '+mid)
        if digest not in canonical:
            canonical[digest]={'id':mid,'off':off,'family':str(record['family']),
                               'k':int(record['k']),'mask':valid,'N_valid':int(valid.sum()),'N_inj':ninj}
        hard(str(mr.iloc[0].canonical_mask_id)==canonical[digest]['id'],'Canonical ordering mismatch '+mid)
    c=list(canonical.values())
    hard(len(c)==168 and len([x for x in c if x['id']=='M121' and x['N_valid']==0])==1,
         'Expected 168 unique masks and M121 with zero valid channels')
    return c,bat

def evaluate_oed(reg,weighted_j,masks,full_stats=None):
    hard(weighted_j.ndim==2 and np.isfinite(weighted_j).all(),'Weighted Jacobian invalid')
    hard(reg.shape==(weighted_j.shape[1],weighted_j.shape[1]),'Prior/Jacobian dimension mismatch')
    full=reg+weighted_j.T@weighted_j
    trace_full,logdet_full=posterior_stats(full) if full_stats is None else full_stats
    rows=[]
    for i,m in enumerate(masks,1):
        if m['k']==0:
            tr,ld=trace_full,logdet_full
        else:
            j=weighted_j[m['mask']]
            tr,ld=posterior_stats(reg+j.T@j)
        a=float(tr/trace_full);d=float(logdet_full-ld)
        hard(np.isfinite([a,d]).all() and a>=1-1e-5 and d>=-1e-5,
             f'Invalid OED for {m["id"]}: {a}, {d}')
        rows.append(dict(mask_id=m['id'],family=m['family'],k=m['k'],N_valid=m['N_valid'],
                         N_inj=m['N_inj'],OED_A=a,OED_D=d))
        if i%24==0 or i==len(masks):
            print(f'REV1_OED_PROGRESS={i}/{len(masks)}',flush=True)
    return pd.DataFrame(rows)

def load_vendor():
    sys.path.insert(0,str(VENDOR))
    if ('KTCcircmesh' not in sys.modules and
            importlib.util.find_spec('KTCcircmesh') is None):
        content=(VENDOR/'KTCMeshing.py').read_text(encoding='utf-8-sig')
        match=re.search(r'(?m)^\s*import KTCcircmesh\s*(?:#.*)?$',content)
        hard(match is not None and 'KTCcircmesh' not in
             content[:match.start()]+content[match.end():],
             'Unverified vendored KTCcircmesh dependency')
        sys.modules['KTCcircmesh']=types.ModuleType('KTCcircmesh')
    import KTCFwd, KTCMeshing, KTCRegularization
    globals()['KTCMeshing']=KTCMeshing
    return KTCFwd,KTCRegularization


def cpu_logdet(precision):
    # Identical double-precision Cholesky/log-diagonal calculation to S04.
    C=cholesky(precision,lower=True,check_finite=False)
    return float(2.0*np.log(np.diag(C)).sum())


def gpu_logdet(matrix):
    C=torch.linalg.cholesky(matrix)
    return float((2*torch.log(torch.diagonal(C)).sum()).item())


def gpu_cpu_test():
    a=np.array([[8.,2.,1.],[2.,6.,1.],[1.,1.,5.]],np.float64)
    cpu=cpu_logdet(a)
    gpu=gpu_logdet(torch.as_tensor(a,dtype=torch.float64,device='cuda'))
    assert np.allclose(cpu,gpu,rtol=1e-6,atol=1e-12)


def source_inputs(resume):
    hard(ROOT.name=='EIT_EAG' and (ROOT/'03_scripts').is_dir(),
         'Incorrect PC2 root')
    hard(not RUN.exists() or resume,'Existing run; use --resume')
    if resume:
        hard(RUN.is_dir(), '--resume requires a run directory')
        existing=list(RUN.iterdir())
        hard(not existing,
             'The original failed run is not empty; refusing to overwrite or mix run versions: '+
             ','.join(q.name for q in existing))
    hard(not ((RUN/'provenance.json').exists()),'Completed run cannot be modified')
    names=[MESH,REFERENCE,BATTERY,MAP,
           '03_scripts/43_rev3_oed_audit.py',
           S04+'/status.json',S04+'/oed_battery_v1.parquet',
           REV1+'/e10_single.csv',REV1+'/e10_pair.csv',
           A3+'/protocol_losses.csv',A3+'/provenance.json',
           '03_scripts/04_oed_descriptors.py','03_scripts/27_rev_oed.py',
           '03_scripts/37_rev3_metric_protocol.py',
           '03_scripts/ktc_vendor/KTCFwd.py',
           '03_scripts/ktc_vendor/KTCMeshing.py',
           '03_scripts/ktc_vendor/KTCRegularization.py',
           '03_scripts/ktc_vendor/Mesh_sparse.mat']
    for rel in names:path(rel)
    hard(INPUT_SHA['03_scripts/43_rev3_oed_audit.py']==ORIGINAL_43_SHA,
         'Original failed audit script SHA differs')
    hard(INPUT_SHA[BATTERY]==BATT_SHA,'Frozen S02 battery SHA differs')
    hard(INPUT_SHA[S04+'/oed_battery_v1.parquet']==S04_PARQUET_SHA,
         'Frozen S04 parquet SHA differs')
    hard(INPUT_SHA['03_scripts/37_rev3_metric_protocol.py']==A3_SCRIPT_SHA,
         'Frozen A3 protocol script differs')
    status=json.loads(path(S04+'/status.json').read_text(encoding='utf-8'))
    hard(status.get('status')=='S04_HARD_PASS' and
         status.get('battery_sha256')==INPUT_SHA[BATTERY] and
         status.get('mesh_sha256')==INPUT_SHA[MESH] and
         status.get('reference_sha256')==INPUT_SHA[REFERENCE] and
         status.get('output_sha256')==INPUT_SHA[S04+'/oed_battery_v1.parquet'],
         'S04 source/status frozen identity mismatch')
    hard(status.get('script_sha256')==INPUT_SHA['03_scripts/04_oed_descriptors.py'],
         'S04 script provenance mismatch')
    hard(int(status.get('sparse_mesh_nodes',-1))==1602,
         'Frozen S04 node count differs')
    hard(float(status.get('sigma0',0))==1.0 and
         float(status.get('contact_impedance',0))==1e-6,
         'Frozen S04 physical settings differ')
    battery=json.loads(path(BATTERY).read_text(encoding='utf-8'))
    hard(len(battery['masks'])==196 and battery['n_masks']==196,
         'Frozen mask inventory invalid')
    ref=loadmat(path(REFERENCE),variable_names=('Uelref','Injref','Mpat'))
    inj=np.asarray(ref['Injref'],np.float64)
    mpat=np.asarray(ref['Mpat'],np.float64)
    uref=np.asarray(ref['Uelref'],np.float64).reshape(-1)
    hard(inj.shape==(32,76) and mpat.shape==(32,31) and
         uref.shape==(CHANNELS,) and np.isfinite(uref).all(),
         'Reference voltage/protocol dimensions invalid')
    canonical,_=build_battery(inj,mpat)
    hard(len(canonical)==168,'Frozen canonical battery invalid')
    s04=require(pd.read_parquet(path(S04+'/oed_battery_v1.parquet')),
                ('id','k','N_valid','OED_D'),'S04 parquet')
    hard(len(s04)==196 and s04.id.is_unique,'Frozen S04 parquet count/ID invalid')
    # S04 single rows exist only if E_off=[e] occurs in the stored battery.
    byoff={}
    for rec in battery['masks']:
        t=tuple(sorted(int(e) for e in rec['E_off']))
        byoff.setdefault(t,[]).append(str(rec['id']))
    a3=require(pd.read_csv(path(A3+'/protocol_losses.csv')),
               ('protocol','loss_kind','identity','OED_D',
                'number_of_valid_channels'),'A3 losses')
    a3=a3[(a3.protocol=='K') & a3.identity.isin([f'E{i}' for i in range(1,33)])]
    hard(len(a3)==32 and a3.identity.is_unique,'A3 K single masks incomplete')
    e10=require(pd.read_csv(path(REV1+'/e10_single.csv')),
                ('electrode','OED_D','N_valid'),'REV1 E10 singles')
    hard(len(e10)==32 and set(e10.electrode.astype(int))==set(range(1,33)),
         'REV1 E10 singles incomplete')
    ep=require(pd.read_csv(path(REV1+'/e10_pair.csv')),
               ('electrode','OED_D'),'REV1 E10 pair file')
    hard(len(ep)==32,'REV1 E10 pair file incomplete')
    print(f'REV3_A3B_INPUT_SHA256_PASS files={len(INPUT_SHA)} '
          'sealed_access=False frozen_runs_read_only=True',flush=True)
    return status,battery,byoff,s04.set_index('id'),a3.set_index('identity'),e10.set_index('electrode'),inj,mpat,uref


def atomic_bytes(target,content):
    target=Path(target)
    hard(target.parent==RUN and RUN.is_dir(),'Output must stay inside run')
    if target.exists():
        hard(RESUME and target.read_bytes()==content,
             'Existing output differs: '+target.name)
        return
    with tempfile.NamedTemporaryFile(dir=RUN,prefix=target.name+'.',
                                     suffix='.pending',delete=False) as f:
        tmp=Path(f.name)
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    try:
        hard(not target.exists(),'Concurrent output: '+target.name)
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)


def out_json(name,value):
    atomic_bytes(RUN/name,(json.dumps(value,sort_keys=True,indent=2,
                      allow_nan=False,ensure_ascii=False)+'\n').encode('utf-8'))


def out_csv(name,rows):
    hard(bool(rows),'Empty output '+name)
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(RUN/name,f.getvalue().encode('utf-8'))


def val(v):
    if v is None:return 'NA'
    return f'{v:.8f}' if isinstance(v,(float,np.floating)) else str(v)


def row_details(off,mask1,mask2,inj,mpat):
    different=np.flatnonzero(mask1!=mask2)
    records=[]
    for i in different:
        p,j=divmod(int(i),31)
        src=np.flatnonzero(inj[:,p]>0)+1
        sink=np.flatnonzero(inj[:,p]<0)+1
        mp=np.flatnonzero(mpat[:,j]>0)+1
        mn=np.flatnonzero(mpat[:,j]<0)+1
        records.append({'electrode':off,'row_0based':int(i),
           'injection_1based':p+1,'measurement_1based':j+1,
           'injection_source_electrodes':','.join(map(str,src)),
           'injection_sink_electrodes':','.join(map(str,sink)),
           'measurement_positive_electrodes':','.join(map(str,mp)),
           'measurement_negative_electrodes':','.join(map(str,mn)),
           'A3_physical_mask':int(mask1[i]),'S04_battery_mask':int(mask2[i])})
    return records


def relative(a,b):
    return abs(float(a)-float(b))/max(abs(float(b)),1e-12)


def metric_trace(tables,summary):
    script=sha256(Path(__file__))
    lines=['# REV3-A3b NUMBER_TRACE','',
       '| value | metric | split | source file (path) | SHA256 | script@SHA | date |',
       '|---|---|---|---|---|---|---|']
    for name,rows in tables.items():
        src=RUN/name
        dig=sha256(src)
        for j,record in enumerate(rows):
            for key,v in record.items():
                if isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,bool) and math.isfinite(float(v)):
                    lines.append(f'| {float(v):.12g} | row{j+1}.{key} | '
                       f'KTC-train4 / frozen numerical audit | 04_runs/{NAME}/{name} | '
                       f'{dig} | 03_scripts/{Path(__file__).name}@{script} | {utc()[:10]} |')
    dig=sha256(RUN/'summary.json')
    for key,v in summary.items():
        if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(float(v)):
            lines.append(f'| {float(v):.12g} | {key} | '
                f'KTC-train4 / frozen numerical audit | 04_runs/{NAME}/summary.json | '
                f'{dig} | 03_scripts/{Path(__file__).name}@{script} | {utc()[:10]} |')
    atomic_bytes(RUN/'number_trace.md',('\n'.join(lines)+'\n').encode('utf-8'))


def registry():
    p=ROOT/'RUN_REGISTRY.md'
    hard(p.is_file(),'RUN_REGISTRY missing')
    contents=p.read_text(encoding='utf-8')
    hard('| RUN_NAME |' in contents,'RUN_REGISTRY format mismatch')
    hard(f'| {NAME} |' not in contents,'Duplicate audit registry entry')
    line=(f'| {NAME} | REV3-A3b | 03_scripts/{Path(__file__).name}@'
          f'{sha256(Path(__file__))} | provenance.json | N/A | '
          f'04_runs/{NAME}/ | PASS | {utc()[:10]} |\n')
    with p.open('a',encoding='utf-8',newline='\n') as out:out.write(line)
    print('REV3_A3B_REGISTRY_PASS '+NAME,flush=True)
def execute(resume):
    started=utc()
    (status,battery,byoff,s04,a3,e10,inj,mpat,uref)=source_inputs(resume)
    if resume:
        hard(RUN.is_dir(),'--resume requires an incomplete run')
    else:
        RUN.mkdir(parents=True,exist_ok=False)
    FWD,REG=load_vendor()
    raw_s04=loadmat(path(MESH))
    mesh=mesh_from_mat(raw_s04,'')
    mesh2=mesh_from_mat(raw_s04,'2')
    raw_a3=loadmat(path('03_scripts/ktc_vendor/Mesh_sparse.mat'))
    mesh_a3=mesh_from_mat(raw_a3,'')
    mesh2_a3=mesh_from_mat(raw_a3,'2')
    hard(len(mesh.g)==len(mesh_a3.g)==1602,'Source mesh node count differs')
    sigma=np.ones((len(mesh.g),1),dtype=np.float64)
    z=np.full((32,1),1e-6,dtype=np.float64)
    prior=REG.SMPrior(mesh.g,0.115,0.05**2,sigma)
    L=np.asarray(prior.L,dtype=np.float64)
    reg=L.T@L
    prior3=REG.SMPrior(mesh_a3.g,0.115,0.05**2,sigma)
    L3=np.asarray(prior3.L,dtype=np.float64)
    reg3=L3.T@L3
    hard(reg.shape==reg3.shape==(1602,1602),'Prior shape mismatch')
    print('REV3_A3B_BUILD_JACOBIANS sigma_s04=1.0 sigma_rev1_e10=0.745',flush=True)
    solver=FWD.EITFEM(mesh2,inj,mpat,np.ones((31,76),dtype=bool))
    J=np.asarray(solver.Jacobian(sigma.copy(),z.copy()),dtype=np.float64)
    if INPUT_SHA[MESH]==INPUT_SHA['03_scripts/ktc_vendor/Mesh_sparse.mat']:
        J3=J
    else:
        solver3=FWD.EITFEM(mesh2_a3,inj,mpat,np.ones((31,76),dtype=bool))
        J3=np.asarray(solver3.Jacobian(sigma.copy(),z.copy()),dtype=np.float64)
    J_nom=np.asarray(solver.Jacobian(np.full_like(sigma,.745),z.copy()),dtype=np.float64)
    hard(J.shape==J3.shape==J_nom.shape==(CHANNELS,1602),'Jacobian shape mismatch')
    hard(np.isfinite(J).all() and np.isfinite(J3).all() and np.isfinite(J_nom).all(),
         'Nonfinite Jacobian')
    maximum=float(np.max(np.abs(uref)))
    variance=((0.05/100.0*np.abs(uref))**2 +
              (0.01/100.0*maximum)**2)
    # Same arithmetic order as 04_oed_descriptors.py.
    w=1.0/variance
    # Independent A3 expression, not an alias of the S04 variance array.
    variance3=(.05/100*abs(uref))**2+(.01/100*float(np.max(abs(uref))))**2
    hard(np.isfinite(variance3).all() and np.all(variance3>0),'A3 variance invalid')
    W=J*np.sqrt(w)[:,None]
    W3=J3*np.sqrt(1.0/variance3)[:,None]
    Wnom=J_nom*np.sqrt(w)[:,None]
    hard(np.isfinite(W).all() and np.isfinite(Wnom).all() and np.all(variance>0),
         'Weighted source invalid')
    A_full=reg+W.T@W
    full_trace_cpu,ldfull=posterior_stats(A_full)
    frozen_ld=float(status['logdet_precision_full'])
    logdet_error=abs(ldfull-frozen_ld)
    print(f'REV3_A3B_S04_FULL logdet_cpu={ldfull:.10f} '
          f'logdet_frozen={frozen_ld:.10f} abs_diff={logdet_error:.10g}',flush=True)
    # Preserve original absolute acceptance gate, but this is a FORENSIC AUDIT:
    # a failed replay is recorded and measured, not suppressed or calibrated.
    s04_frozen_identity_pass=(logdet_error<S04_LOGDET_ABS_TOL)
    print('REV3_A3B_S04_FULL_REPLAY_'+('PASS' if s04_frozen_identity_pass else 'FAIL')+
          f' abs_tol={S04_LOGDET_ABS_TOL:.8g} numerical_gap_not_hidden=True',flush=True)
    prior_trace_cpu,prior_logdet_cpu=posterior_stats(reg)
    frozen_full_trace=float(status['trace_full'])
    s04_frozen_table=s04
    hard('M121' in s04_frozen_table.index and
         int(s04_frozen_table.loc['M121','N_valid'])==0,
         'Frozen prior-only fingerprint M121 unavailable')
    frozen_prior_trace=(frozen_full_trace*float(s04_frozen_table.loc['M121','OED_A']))
    frozen_prior_logdet=(frozen_ld-float(s04_frozen_table.loc['M121','OED_D']))
    numerical_fingerprint={
        's04_full_logdet_abs_tol':S04_LOGDET_ABS_TOL,
        's04_full_logdet_identity_pass':s04_frozen_identity_pass,
        'full_trace_cpu':full_trace_cpu,
        'full_trace_frozen':frozen_full_trace,
        'full_trace_abs_difference':abs(full_trace_cpu-frozen_full_trace),
        'full_logdet_cpu':ldfull,
        'full_logdet_frozen':frozen_ld,
        'full_logdet_abs_difference':logdet_error,
        'prior_only_trace_cpu':prior_trace_cpu,
        'prior_only_trace_frozen':frozen_prior_trace,
        'prior_only_trace_abs_difference':abs(prior_trace_cpu-frozen_prior_trace),
        'prior_only_logdet_cpu':prior_logdet_cpu,
        'prior_only_logdet_frozen':frozen_prior_logdet,
        'prior_only_logdet_abs_difference':abs(prior_logdet_cpu-frozen_prior_logdet),
    }
    print('REV3_A3B_S04_NUMERICAL_FINGERPRINT '+json.dumps(numerical_fingerprint,
          allow_nan=False,sort_keys=True),flush=True)
    ldnom=cpu_logdet(reg+Wnom.T@Wnom)
    gpu_cpu_test()
    device='cuda'
    W3_gpu=torch.as_tensor(W3,dtype=torch.float64,device=device)
    R3_gpu=torch.as_tensor(reg3,dtype=torch.float64,device=device)
    gpu_full=gpu_logdet(R3_gpu+W3_gpu.T@W3_gpu)
    a3summary=require(pd.read_csv(path(A3+'/protocol_summary.csv')),
         ('protocol','full_logdet_precision'),'A3 protocol summary')
    sf=a3summary.loc[a3summary.protocol.eq('K'),'full_logdet_precision'].to_numpy(float)
    hard(len(sf)==1,'Frozen A3 K protocol summary missing')
    a3_full_abs_difference=abs(gpu_full-float(sf[0]))
    a3_full_identity_pass=a3_full_abs_difference<S04_LOGDET_ABS_TOL
    print('REV3_A3B_A3_FULL_REPLAY_'+
          ('PASS' if a3_full_identity_pass else 'FAIL')+
          f' cpu_built_gpu_logdet={gpu_full:.12g} '+
          f'frozen_a3_logdet={float(sf[0]):.12g} '+
          f'abs_diff={a3_full_abs_difference:.12g} '+
          f'abs_tol={S04_LOGDET_ABS_TOL:.8g}',flush=True)
    s04lookups={}
    for e in range(1,33):
        mids=byoff.get((e,),[])
        if mids:
            vals=[float(s04.loc[mid,'OED_D']) for mid in mids]
            hard(max(vals)-min(vals)<1e-7,'Frozen S04 duplicate single not equal')
            s04lookups[e]=(mids[0],vals[0])
    # S04's 196 battery rows may not include E_off=[e]. Validate the frozen
    # parquet using explicitly stored, nonempty S04 battery masks instead.
    sample=[]
    checked_ids=set()
    for q in battery['masks']:
        if int(q['k'])==0 or str(q['id']) in checked_ids:continue
        sample.append(q)
        checked_ids.add(str(q['id']))
        if len(sample)==3:break
    hard(len(sample)==3,'S04 battery has no non-full validation examples')
    frozen_validation=[]
    for q in sample:
        mask,_=physical_mask(q['E_off'],inj,mpat)
        Jm=W[mask]
        v=ldfull-cpu_logdet(reg+Jm.T@Jm)
        expected=float(s04.loc[str(q['id']),'OED_D'])
        frozen_validation.append({'battery_id':str(q['id']),
            'k':int(q['k']),'N_valid':int(mask.sum()),
            'cpu_OED_D':v,'frozen_S04_OED_D':expected,
            'relative_difference':relative(v,expected)})
        print(f'REV3_A3B_S04_STORED_CHECK id={q["id"]} '
              f'cpu={v:.8f} frozen={expected:.8f} '
              f'rel={relative(v,expected):.6g}',flush=True)
    # S04 and A3 physical_mask implementations are copied from frozen source.
    # A3 masks are reconstructed independently from the 32 single E_off sets.
    records=[]
    stages=[]
    row_diffs=[]
    for e in range(1,33):
        off=[e]
        mask_a,ninj_a=physical_mask(off,inj,mpat)
        battery_ids=byoff.get((e,),[])
        if battery_ids:
            mask_b,ninj_b=physical_mask(
                next(q['E_off'] for q in battery['masks'] if q['id']==battery_ids[0]),
                inj,mpat)
            b_source='stored_S04_battery_E_off'
        else:
            # S04 stores only E_off metadata, not a literal single mask.
            # Independently reconstruct the hypothetical S04 single mask.
            mask_b,ninj_b=physical_mask([e],inj,mpat)
            b_source='S04_mask_rule_only_single_not_stored'
        hard(ninj_a==ninj_b,'Injection count mismatch')
        differences=row_details(e,mask_a,mask_b,inj,mpat)
        row_diffs.extend(differences)
        selected=W[mask_a]
        selected_b=W[mask_b]
        cpu_a=float(ldfull-cpu_logdet(reg+selected.T@selected))
        cpu_b=(cpu_a if np.array_equal(mask_a,mask_b)
               else float(ldfull-cpu_logdet(reg+selected_b.T@selected_b)))
        nominal_sel=Wnom[mask_a]
        cpu_nom=float(ldnom-cpu_logdet(reg+nominal_sel.T@nominal_sel))
        a3row=a3.loc[f'E{e}']
        gpu_frozen=float(a3row['OED_D'])
        rev1=float(e10.loc[e,'OED_D'])
        n3=int(a3row['number_of_valid_channels'])
        nrev1=int(e10.loc[e,'N_valid'])
        hard(n3==int(mask_a.sum())==nrev1,'Stored single channel cardinality mismatch')
        entry={'electrode':e,'role':('injecting' if e%2 else 'measuring_only'),
               'mask_a_sha256':hashlib.sha256(np.ascontiguousarray(mask_a).tobytes()).hexdigest(),
               'mask_b_sha256':hashlib.sha256(np.ascontiguousarray(mask_b).tobytes()).hexdigest(),
               'battery_mask_source':b_source,
               's04_single_id':s04lookups[e][0] if e in s04lookups else '',
               'N_valid_a':int(mask_a.sum()),'N_valid_b':int(mask_b.sum()),
               'mismatched_mask_rows':len(differences),
               'a_cpu_sigma_1':cpu_a,'b_cpu_s04_mask_sigma_1':cpu_b,
               'c_frozen_a3_gpu_sigma_1':gpu_frozen,
               'd_frozen_s04_single':s04lookups[e][1] if e in s04lookups else None,
               'frozen_rev1_e10':rev1,'cpu_rev1_sigma_0p745':cpu_nom,
               'relative_a_b':relative(cpu_a,cpu_b),
               'relative_b_a3':relative(cpu_b,gpu_frozen),
               'relative_nominal_rev1':relative(cpu_nom,rev1),
               'relative_b_s04':(relative(cpu_b,s04lookups[e][1])
                                 if e in s04lookups else None),
               'relative_b_rev1':relative(cpu_b,rev1)}
        records.append(entry)
        print(f'REV3_A3B_E{e} a={cpu_a:.8f} b={cpu_b:.8f} '
              f'c_A3={gpu_frozen:.8f} d_S04={val(entry["d_frozen_s04_single"])} '
              f'REV1={rev1:.8f} nominal_0745={cpu_nom:.8f} '
              f'mask_diffs={len(differences)}',flush=True)
        if e in REPLAY_ELECTRODES:
            mask3,_=physical_mask([e],inj,mpat)
            rows_a=np.flatnonzero(mask_a)
            rows3=np.flatnonzero(mask3)
            # Stage-by-stage comparison of the exact K protocol A3 GPU route
            # with the original S04 CPU route.
            wg=W3_gpu[torch.as_tensor(mask3,device='cuda')]
            mat_cpu=reg+selected.T@selected
            mat_gpu=R3_gpu+wg.T@wg
            cpu_ld=cpu_logdet(mat_cpu)
            same_mat_gpu_ld=gpu_logdet(torch.as_tensor(mat_cpu,dtype=torch.float64,device='cuda'))
            a3_gpu_ld=gpu_logdet(mat_gpu)
            prec_diff=float(np.max(abs(mat_cpu-mat_gpu.cpu().numpy())))
            Mnom=reg+nominal_sel.T@nominal_sel
            stage={'electrode':e,
                'selected_rows_a_count':len(rows_a),
                'selected_rows_b_count':int(mask_b.sum()),
                'selected_rows_a3_count':len(rows3),
                'selected_index_symmetric_difference':int(len(np.setxor1d(rows_a,rows3))),
                'selected_rows_sha256':hashlib.sha256(rows_a.astype('<i8').tobytes()).hexdigest(),
                'selected_rows_a_indices_0based':','.join(map(str,rows_a)),
                'selected_rows_a3_indices_0based':','.join(map(str,rows3)),
                'variance_max_abs_diff_s04_vs_a3':float(np.max(abs(variance-variance3))),
                'J_max_abs_diff_s04_vs_a3':float(np.max(abs(J-J3))),
                'weighted_J_max_abs_diff_s04_vs_a3':float(np.max(abs(W-W3))),
                'reg_max_abs_diff_s04_vs_a3':float(np.max(abs(reg-reg3))),
                'precision_max_abs_diff_s04_cpu_vs_a3_gpu':prec_diff,
                'logdet_s04_cpu':cpu_ld,
                'logdet_gpu_same_cpu_matrix':same_mat_gpu_ld,
                'logdet_a3_gpu_matrix':a3_gpu_ld,
                'logdet_abs_diff_scipy_vs_torch_same_matrix':abs(cpu_ld-same_mat_gpu_ld),
                'logdet_abs_diff_s04_vs_a3_gpu_matrix':abs(cpu_ld-a3_gpu_ld),
                'J_max_abs_diff_sigma_1_vs_0p745':float(np.max(abs(J-J_nom))),
                'weighted_J_max_abs_diff_sigma_1_vs_0p745':float(np.max(abs(W-Wnom))),
                'prior_max_abs_diff_sigma_1_vs_0p745':0.0,
                'variance_max_abs_diff_sigma_1_vs_0p745':0.0,
                'precision_max_abs_diff_sigma_1_vs_0p745':float(np.max(abs(mat_cpu-Mnom))),
                'logdet_nominal_sigma_0p745':cpu_logdet(Mnom)}
            stages.append(stage)
            print(f'REV3_A3B_STAGE E{e} row_diff={stage["selected_index_symmetric_difference"]} '
                  f'J_s04_a3={stage["J_max_abs_diff_s04_vs_a3"]:.6g} '
                  f'J_sigma1_nom={stage["J_max_abs_diff_sigma_1_vs_0p745"]:.6g} '
                  f'precision_s04_a3={prec_diff:.6g} '
                  f'chol_same_matrix={stage["logdet_abs_diff_scipy_vs_torch_same_matrix"]:.6g}',flush=True)
        if e==32:
            tol=1e-6
            pairs=[('a_b',relative(cpu_a,cpu_b)),('a_c',relative(cpu_a,gpu_frozen)),
                   ('b_c',relative(cpu_b,gpu_frozen))]
            for name,err in pairs:
                print(f'REV3_A3B_E32_CPU_GPU_COMPARE {name} rel={err:.12g} '
                      f'within_1e-6={err<=tol}',flush=True)
    max_ab=max(q['relative_a_b'] for q in records)
    known=[q['relative_b_s04'] for q in records if q['relative_b_s04'] is not None]
    max_bd=max(known) if known else None
    max_brev=max(q['relative_b_rev1'] for q in records)
    max_ac=max(relative(q['a_cpu_sigma_1'],q['c_frozen_a3_gpu_sigma_1']) for q in records)
    max_nom=max(q['relative_nominal_rev1'] for q in records)
    valmax=max(q['relative_difference'] for q in frozen_validation)
    mask_diff_n=sum(q['mismatched_mask_rows'] for q in records)
    # Classify the *REV1 E10 versus REV3 A3* discrepancy separately from the
    # S04 historical numerical replay status. A small E10 error is a method-
    # provenance finding, never a claim of strict S04 frozen identity.
    same_matrix_cholesky=max(
        x['logdet_abs_diff_scipy_vs_torch_same_matrix'] for x in stages)
    correction_factor=(max_brev/max(max_nom,1e-300))
    sigma1_vs_sigma0745_inferred=(
        max_nom<2e-4 and max_brev>1e-2 and correction_factor>100.0)
    if mask_diff_n: cause='mask_rows'
    elif any(x['J_max_abs_diff_s04_vs_a3']>1e-7 for x in stages):cause='Jacobian'
    elif any(x['reg_max_abs_diff_s04_vs_a3']>1e-7 for x in stages):cause='prior'
    elif any(x['variance_max_abs_diff_s04_vs_a3']>1e-12 for x in stages):cause='variance'
    elif same_matrix_cholesky>1e-4: cause='gpu_cholesky'
    elif sigma1_vs_sigma0745_inferred:
        cause='Jacobian'
        print('REV3_A3B_DIFFERENCE_LOCATED sigma0_S04_A3=1.0 '
              'sigma0_REV1_E10=0.745: Jacobian linearization differs',flush=True)
    elif known and max_bd>1e-6 or valmax>1e-6:
        cause='frozen_values_not_reproducible'
    else:cause='NOT_FOUND'
    if not s04_frozen_identity_pass:
        print('REV3_A3B_UNRESOLVED_HISTORICAL_S04_NUMERICAL_DRIFT '
              'frozen_full_parity=FAIL current_prior_only_diff='+
              f'{abs(prior_logdet_cpu-frozen_prior_logdet):.12g} '
              'current_full_diff='+f'{logdet_error:.12g}',flush=True)
    summary={'run_name':NAME,'cause':cause,'n_electrodes':32,
        'n_s04_stored_singles':len(known),
        'n_s04_frozen_validation_masks':len(frozen_validation),
        's04_full_logdet_cpu':ldfull,
        's04_full_logdet_stored':frozen_ld,
        's04_full_logdet_abs_diff':logdet_error,
        's04_frozen_full_identity_pass':s04_frozen_identity_pass,
        's04_identity_absolute_tolerance':S04_LOGDET_ABS_TOL,
        's04_frozen_numerical_status':('PASS' if s04_frozen_identity_pass else 'FAIL'),
        's04_historical_numeric_root_cause':'NOT_FOUND' if not s04_frozen_identity_pass else 'NONE',
        'sigma_0745_correction_factor':correction_factor,
        'sigma_linearization_effect_supported':sigma1_vs_sigma0745_inferred,
        'same_matrix_scipy_cuda_logdet_max_abs_diff':same_matrix_cholesky,
        'a3_full_logdet_rebuilt_gpu':gpu_full,
        'a3_full_logdet_frozen':float(sf[0]),
        'a3_full_logdet_abs_diff':a3_full_abs_difference,
        'a3_full_identity_pass':a3_full_identity_pass,
        'a3_historical_numeric_root_cause':'NOT_FOUND' if not a3_full_identity_pass else 'NONE',
        'e10_nominal_full_logdet_cpu':ldnom,
        'max_relative_a_vs_b':max_ab,
        'max_relative_b_vs_d_s04':max_bd,
        'max_relative_b_vs_rev1':max_brev,
        'max_relative_a_vs_a3_gpu':max_ac,
        'max_relative_nominal_vs_rev1':max_nom,
        'max_relative_reproduced_s04_battery':valmax,
        'number_of_mask_differing_rows':mask_diff_n,
        'sigma_s04_a3_S_per_m':1.0,
        'sigma_rev1_e10_S_per_m':0.745,
        's04_single_stored_availability':('available' if known else 'not_stored'),
        'conclusion_scope':'Source-configuration audit, not a choice of preferred conductivity',
        'full_protocol_a3_gpu_vs_s04_cpu_logdet_diff':abs(gpu_full-ldfull)}
    out_csv('comparison_32.csv',records)
    out_json('s04_numerical_fingerprint.json',numerical_fingerprint)
    out_csv('stage_comparison.csv',stages)
    out_csv('s04_frozen_validation.csv',frozen_validation)
    if row_diffs:out_csv('mask_row_differences.csv',row_diffs)
    else:out_csv('mask_row_differences.csv',[{'electrode':'NONE',
         'row_0based':'NONE','reason':'All 32 masks agree row-by-row'}])
    table=['# REV3-A3b OED_D source discrepancy audit','',
       'All values are post hoc; no frozen file has been modified.','',
       '| Electrode | N_valid(a,b) | Mask row differences | CPU S04 A | CPU battery B | '
       'A3 GPU C | S04 frozen D | REV1 E10 | CPU E10 (0.745 S/m) |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in records:
        table.append(f'| E{q["electrode"]} | {q["N_valid_a"]}, {q["N_valid_b"]} | '
          f'{q["mismatched_mask_rows"]} | {val(q["a_cpu_sigma_1"])} | '
          f'{val(q["b_cpu_s04_mask_sigma_1"])} | {val(q["c_frozen_a3_gpu_sigma_1"])} | '
          f'{val(q["d_frozen_s04_single"])} | {val(q["frozen_rev1_e10"])} | '
          f'{val(q["cpu_rev1_sigma_0p745"])} |')
    unreproduced_rev1=[q['electrode'] for q in records if q['relative_nominal_rev1']>1e-6]
    unreproduced_s04=[q['electrode'] for q in records if q['relative_b_s04'] is not None
                      and q['relative_b_s04']>1e-6]
    table+=['',f'**CAUSE = {cause}**','',
       'S04 full-posterior frozen identity: '+('PASS' if s04_frozen_identity_pass else 'FAIL')+
           f' (absolute threshold {S04_LOGDET_ABS_TOL:.9g}; '+
           f'observed absolute difference {logdet_error:.12g}).',
       'A failure of the historical S04 numerical replay is NOT corrected by '+
           'using the E10 0.745 S/m Jacobian.',
       'The historical S04 prior matrix was not stored; its exact difference '+
           'from the PC2-generated prior is unverified.',
       f'Frozen E10 error improvement factor when using 0.745 S/m: {correction_factor:.12g}.',
       '',
       'REV1 E10 singles not reproduced by sigma 0.745 (E numbers): '+
         (','.join(map(str,unreproduced_rev1)) if unreproduced_rev1 else 'none'),
       'S04 stored singles not reproduced (E numbers): '+
         (','.join(map(str,unreproduced_s04)) if unreproduced_s04 else 'none or not stored'),
       f'Max relative (a,b): {max_ab:.12g}',
       'Max relative (b,d S04): '+('NOT_AVAILABLE (no stored S04 singles)' if max_bd is None else f'{max_bd:.12g}'),
       f'Max relative (b,REV1 E10): {max_brev:.12g}',
       f'Max relative (CPU 0.745,REV1 E10): {max_nom:.12g}',
       f'S04 frozen battery validation max relative: {valmax:.12g}',
       '', '## Source definitions',
       'S04 and A3 K: homogeneous Jacobian conductivity 1.0 S/m.',
       'REV1 E10: homogeneous Jacobian conductivity 0.745 S/m, with the S04 prior and noise model.',
       'Historical S04 full/prior frozen parity failures are quantified in '+
       's04_numerical_fingerprint.json; no tolerance was relaxed.',
       'S04 battery does not necessarily contain any single-electrode mask. '
       'No frozen S04 single values are imputed.',
       'Masks (a,b) are computed using the frozen injection-major S04 physical-mask rule. '
       'If E_off=[e] is not stored, b is a derived comparison, not an observed frozen mask.',
       '', '## Stage diagnostics',
       'See stage_comparison.csv for E1, E2, E3, E9, E32. '
       'The GPU-to-CPU Cholesky comparison uses an identical CPU-built matrix.',
       'mask_row_differences.csv records all differing rows and electrode roles.']
    atomic_bytes(RUN/'comparison_32.md',('\n'.join(table)+'\n').encode('utf-8'))
    out_json('summary.json',summary)
    metric_trace({'comparison_32.csv':records,'stage_comparison.csv':stages,
                  's04_frozen_validation.csv':frozen_validation},summary)
    output_hashes={p.name:sha256(p) for p in sorted(RUN.iterdir())
                   if p.is_file() and p.name!='provenance.json'}
    out_json('provenance.json',{'analysis_type':ANALYSIS_TYPE,'run_name':NAME,
         'script_sha256':sha256(Path(__file__)),
         'input_sha256':dict(sorted(INPUT_SHA.items())),
         'output_sha256':output_hashes,'start_utc':started,'end_utc':utc(),
         'gpu':torch.cuda.get_device_name(0),
         'device':'CPU scipy float64; GPU torch float64 for A3 comparison',
         'source_assumptions':{'S04':1.0,'A3_K':1.0,'REV1_E10':0.745},
         'read_only_existing_runs':True,'no_model_selection':True,
         's04_strict_frozen_identity_pass':s04_frozen_identity_pass,
         'a3_strict_frozen_identity_pass':a3_full_identity_pass,
         's04_baseline_discrepancy_preserved':not s04_frozen_identity_pass,
         'runtime':{'numpy':np.__version__,'torch':torch.__version__,
                    'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS'),
                    'MKL_NUM_THREADS':os.environ.get('MKL_NUM_THREADS'),
                    'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS')}})
    registry()
    print('=== REV3 SUMMARY '+NAME+' ===',flush=True)
    print('REV3_A3B_HISTORICAL_S04_IDENTITY='+
          ('PASS' if s04_frozen_identity_pass else 'FAIL'),flush=True)
    print(f'S04_LOGDET_ABS_DIFF={logdet_error:.4f} '
          f'MAX_REL_A_B={max_ab:.4f} MAX_REL_B_S04={val(max_bd)} '
          f'MAX_REL_B_REV1={max_brev:.4f} '
          f'MAX_REL_NOMINAL_REV1={max_nom:.4f}',flush=True)
    print(f'CAUSE = {cause}',flush=True)
    print('REV3_A3B_AUDIT_COMPLETE historical_S04_identity='+
          ('PASS' if s04_frozen_identity_pass else 'FAIL')+
          ' no_frozen_outputs_modified=True',flush=True)
    print('REV3_A3B_EXECUTION_PASS',flush=True)


def self_test():
    inj=np.zeros((32,76),np.float64)
    mpat=np.zeros((32,31),np.float64)
    for p in range(76):
        inj[0,p]=1;inj[2*(1+p%15),p]=-1
    for j in range(31):
        mpat[j,j]=1;mpat[j+1,j]=-1
    a,_=physical_mask([1],inj,mpat)
    b,_=physical_mask([1],inj,mpat)
    assert np.array_equal(a,b) and len(a)==2356
    assert len(row_details(1,a,b,inj,mpat))==0
    T=np.diag([3.,4.,5.]);r=cpu_logdet(T)
    assert abs(r-math.log(60))<1e-12
    assert abs(posterior_stats(T)[1]-r)<1e-12
    testmask=np.array([True,False,True])
    testreg=np.eye(2)*2
    W=np.array([[1.,2.],[3.,4.],[5.,6.]])
    data=[{'id':'T','k':1,'family':'single','N_valid':2,'N_inj':1,
           'mask':testmask}]
    result=evaluate_oed(testreg,W,data)
    assert len(result)==1 and result.OED_D.iloc[0]>0
    if torch.cuda.is_available():gpu_cpu_test()
    print('REV3_A3B_SELF_TEST_PASS physical_mask=True scipy=True '
          'oed=True gpu_cpu='+str(torch.cuda.is_available()),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    hard(not (args.self_test and (args.preflight or args.resume)),
         'Incompatible commands')
    print('REV3_A3B_DEVICE torch='+torch.__version__+
          ' gpu='+(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')+
          ' device='+('cuda+cpu' if torch.cuda.is_available() else 'cpu'),flush=True)
    if args.self_test:self_test();return
    hard(torch.cuda.is_available(),'CUDA RTX5090 unavailable')
    if args.preflight:
        source_inputs(args.resume)
        print('REV3_A3B_R2_PREFLIGHT_PASS output_empty=True '+
              'no_frozen_mutation=True same_run_resume='+str(args.resume),flush=True)
        return
    global RESUME
    RESUME=args.resume
    execute(args.resume)


if __name__=='__main__':main()
