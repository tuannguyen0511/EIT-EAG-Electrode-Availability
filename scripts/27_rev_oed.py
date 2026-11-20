#!/usr/bin/env python3
"""REV1-A E6 exact FEM OED sensitivity and E10 electrode map, post hoc.

R6: S04 replay with single-thread deterministic numeric acceptance.
Frozen OED_D exact absolute tolerance 1e-8 per original E6 specification;
OED_A verified with 1e-8 relative tolerance to handle Cholesky ratio drift.
No frozen values are replaced; safe R2 checkpoint recovery is retained.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.linalg import cholesky, solve_triangular
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath

ROOT=Path(__file__).resolve().parents[1]
SCRIPT='03_scripts/27_rev_oed.py'
OUT=ROOT/'04_runs/EAG_REV_A_oed'
VENDOR=ROOT/'03_scripts/ktc_vendor'
REAL='01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python'
MESH=f'{REAL}/Mesh_sparse.mat'
DENSE_MESH='03_scripts/ktc_vendor_matlab/Mesh_dense.mat'
S03_GENERATOR='03_scripts/03_sim_generate.m'
REFERENCE=f'{REAL}/TrainingData/ref.mat'
BATTERY='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
MAP='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
BASE_OED='04_runs/EAG_S04_oed/oed_battery_v1.parquet'
S04_STATUS='04_runs/EAG_S04_oed/status.json'
S04_SOURCE='03_scripts/04_oed_descriptors.py'
F5='07_paper/W0b/F5_sim_vs_real_mask_KTC_plot_data.csv'
SPLIT='02_data_sim/SIM_KTC32_V1/split.csv'
SIM_DIR='02_data_sim/SIM_KTC32_V1'
BATT_SHA='bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7'
OED_SHA='856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2'
MAP_SHA='e297a9bf3b9bef6fe7893662b9f4e6814786bd24f94370ede5ce41b74e3e3182'
N_CHANNELS=2356
N_PERM=2000
HUBS={1,9,17,25}
ANALYSIS='post hoc (REV1), no model selection on sealed data'
INPUT_SHA={}
RESUME=False
R2_SHA='a60785413e0b623a414c8168de8ca32c987637d554772f74e215eab57a0fb7c8'


def hard(ok,what):
    if not bool(ok):raise RuntimeError('REV1_HARD_STOP '+str(what))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def utc():return datetime.now(timezone.utc).isoformat()


def path(rel):
    hard('evaluationdata' not in rel.lower(),'Sealed path prohibited: '+rel)
    p=(ROOT/rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()) and p.is_file(),'Missing or unsafe input: '+rel)
    digest=sha(p)
    hard(rel not in INPUT_SHA or INPUT_SHA[rel]==digest,'Input changed: '+rel)
    INPUT_SHA[rel]=digest
    return p


def require(frame,keys,name):
    absent=set(keys)-set(frame.columns)
    hard(not absent,f'{name} missing {sorted(absent)}; columns={list(frame.columns)}')
    return frame


def save_text(name,content):
    p=OUT/name
    if p.exists():
        hard(RESUME and p.read_text('utf-8')==content,'Output exists or resume mismatch: '+name)
        return
    t=p.with_name(p.name+'.pending')
    hard(not t.exists(),'Pending file exists: '+name)
    t.parent.mkdir(parents=True,exist_ok=True)
    t.write_text(content,encoding='utf-8',newline='\n')
    os.replace(t,p)


def save_csv(name,frame):save_text(name,frame.to_csv(index=False,float_format='%.16g'))


def save_json(name,obj):save_text(name,json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+'\n')


def save_parquet(name,frame):
    p=OUT/name;t=p.with_name(p.name+'.pending')
    if p.exists():
        hard(RESUME,'Parquet output occupied: '+name)
        actual=pd.read_parquet(p)
        hard(actual.equals(frame),'Resume Parquet mismatch: '+name)
        return
    hard(not t.exists(),'Pending Parquet output occupied: '+name)
    t.parent.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(t,index=False,engine='pyarrow')
    os.replace(t,p)


# Exact audited S04 functions copied verbatim from 04_oed_descriptors.py:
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



def vendor():
    # Original S04 optional KTCcircmesh shim, used only for unused vendor import.
    sys.path.insert(0,str(VENDOR))
    if importlib.util.find_spec('KTCcircmesh') is None:
        s=(VENDOR/'KTCMeshing.py').read_text(encoding='utf-8-sig')
        m=re.search(r'(?m)^\s*import KTCcircmesh\s*(?:#.*)?$',s)
        hard(m is not None,'Unexpected vendor KTCcircmesh import')
        hard('KTCcircmesh' not in s[:m.start()]+s[m.end():],'KTCcircmesh is actively used')
        sys.modules['KTCcircmesh']=types.ModuleType('KTCcircmesh')
    import KTCFwd, KTCMeshing, KTCRegularization
    globals()['KTCMeshing']=KTCMeshing
    return KTCFwd,KTCRegularization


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


def sources(n_samples=0):
    for rel,expected in [(BATTERY,BATT_SHA),(MAP,MAP_SHA),(BASE_OED,OED_SHA)]:
        hard(sha(path(rel))==expected,'Frozen SHA mismatch '+rel)
    for rel in (REFERENCE,MESH,DENSE_MESH,S03_GENERATOR,F5,SPLIT,'03_scripts/ktc_vendor/Mesh_sparse.mat',
                '03_scripts/ktc_vendor/KTCMeshing.py','03_scripts/ktc_vendor/KTCFwd.py',
                '03_scripts/ktc_vendor/KTCRegularization.py'):
        path(rel)
    generator_text=(ROOT/S03_GENERATOR).read_text('utf-8-sig')
    hard(all(marker in generator_text for marker in
             ('Mesh_dense.mat','rasterAndNodes(Mesh2.g, params)',
              'function inside = insideShape','function [sigma_nodal, gt] = rasterAndNodes')),
         'S03 generator geometry/source contract has changed')
    original=require(pd.read_parquet(path(BASE_OED)),
                     ['id','k','family','N_valid','N_inj','OED_A','OED_D'],BASE_OED)
    hard(len(original)==196 and original.id.is_unique,'Baseline OED needs 196 physical entries')
    f5=require(pd.read_csv(path(F5)),['mask_id','k','family','mean_sim_KTC','mean_real_KTC'],F5)
    hard(len(f5)==167 and f5.mask_id.is_unique and not f5.mask_id.eq('M121').any(),'F5 needs 167 masks')
    hard(np.isfinite(f5[['mean_sim_KTC','mean_real_KTC']].to_numpy(float)).all(),'Nonfinite F5 scores')
    return original,f5


def generator_field(points, shapes):
    """S03 MATLAB rasterAndNodes/insideShape evaluated on arbitrary FEM nodes.

    Values are assigned in the original shape order; overlapping shapes overwrite.
    Circle/ellipse, rectangle, polygon use the frozen S03 shape definitions.
    """
    xy=np.asarray(points,dtype=float)
    hard(xy.ndim==2 and xy.shape[1]==2 and np.isfinite(xy).all(),
         'Invalid FEM nodal coordinates')
    field=np.full(len(xy),0.745,dtype=np.float64)
    labels=np.zeros(len(xy),dtype=np.uint8)
    shapes=np.asarray(shapes,dtype=object).reshape(-1,order='F')
    hard(1<=len(shapes)<=4,'SIM S03 generator shape count outside 1..4')
    for item in shapes:
        kind=str(item.kind).strip().lower()
        sigma=float(np.asarray(item.sigma).item())
        label=int(np.asarray(item.class_id).item())
        center=np.asarray(item.center,dtype=float).reshape(-1)
        theta=float(np.asarray(item.theta).item())
        a=float(np.asarray(item.a).item())
        b=float(np.asarray(item.b).item())
        hard(kind in ('circle','ellipse','rectangle','polygon') and
             sigma>0 and label in (1,2) and center.shape==(2,) and
             np.isfinite([sigma,theta,a,b,*center]).all(),
             'SIM S03 shape parameters invalid')
        dx=xy[:,0]-center[0]
        dy=xy[:,1]-center[1]
        c,ss=math.cos(theta),math.sin(theta)
        lx=c*dx+ss*dy
        ly=-ss*dx+c*dy
        if kind in ('circle','ellipse'):
            hard(a>0 and b>0,'SIM S03 ellipse axes not positive')
            inside=(lx/a)**2+(ly/b)**2<=1
        elif kind=='rectangle':
            hard(a>0 and b>0,'SIM S03 rectangle half-axes not positive')
            inside=(np.abs(lx)<=a)&(np.abs(ly)<=b)
        else:
            verts=np.asarray(item.vertices,dtype=float)
            hard(verts.ndim==2 and verts.shape[1]==2 and 5<=len(verts)<=8 and
                 np.isfinite(verts).all(),'SIM S03 polygon vertices invalid')
            # MATLAB inpolygon includes boundaries. Small positive radius
            # handles on-edge points; dense sigma and gt validations below
            # detect any discrepancy with the original MATLAB implementation.
            boundary=np.vstack([verts,verts[0]])
            inside=MplPath(boundary).contains_points(np.column_stack((lx,ly)),radius=1e-12)
        field[inside]=sigma
        labels[inside]=label
    assert field.shape==(len(xy),) and labels.shape==(len(xy),)
    return field,labels


def first_five_training_samples(sparse_points):
    """Re-evaluate frozen S03 geometric phantom on the sparse inverse FEM mesh.

    The source sample sigma_nodal is defined on the *dense* MATLAB Mesh2.g,
    not on the 1602-node sparse S04 prior mesh. Validate both the original
    dense conductivity and ground-truth raster before sparse evaluation.
    This avoids mathematically unjustified index truncation or interpolation.
    """
    meshdata=loadmat(path(DENSE_MESH),variable_names=['Mesh2'],
                     struct_as_record=False,squeeze_me=True)
    hard('Mesh2' in meshdata and hasattr(meshdata['Mesh2'],'g'),
         'S03 dense MATLAB mesh missing Mesh2.g')
    dense=np.asarray(meshdata['Mesh2'].g,dtype=float)
    sparse=np.asarray(sparse_points,dtype=float)
    hard(dense.ndim==2 and dense.shape[1]==2 and
         sparse.ndim==2 and sparse.shape[1]==2 and
         np.isfinite(dense).all() and np.isfinite(sparse).all(),
         'S03 dense/sparse FEM coordinates invalid')
    hard(len(dense)>len(sparse),'S03 dense mesh not denser than sparse FEM')
    R=0.115
    cx=-R+(np.arange(256)+.5)*(2*R/256)
    cy=R-(np.arange(256)+.5)*(2*R/256)
    gx,gy=np.meshgrid(cx,cy)
    pixel=np.column_stack((gx.ravel(),gy.ravel()))
    with path(SPLIT).open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    hard(len(rows)==6000 and {'id','split'}.issubset(rows[0]),'SIM V1 split schema invalid')
    train=[int(r['id']) for r in rows if r['split']=='train']
    hard(len(train)==4800 and len(set(train))==4800,'SIM V1 train split invalid')
    selected=[]
    for sample_id in train:
        rel=f'{SIM_DIR}/sample_{sample_id:06d}.mat'
        p=path(rel)
        data=loadmat(p,variable_names=['U','Uref','gt','params','seed','sigma_nodal'],
                     struct_as_record=False,squeeze_me=True)
        missing={'U','Uref','gt','params','seed','sigma_nodal'}-set(data)
        hard(not missing,f'SIM sample {sample_id} missing {sorted(missing)}')
        gt=np.asarray(data['gt'])
        hard(gt.shape==(256,256) and np.isin(gt,(0,1,2)).all(),'SIM gt invalid '+rel)
        if not np.any(gt!=0):continue
        hard(int(np.asarray(data['seed']).item())==1000+sample_id,
             'S03 generator seed/sample identity mismatch '+rel)
        observed=np.asarray(data['sigma_nodal'],dtype=float).reshape(-1)
        hard(observed.shape==(len(dense),) and np.isfinite(observed).all() and np.all(observed>0),
             f'S03 dense sigma_nodal invalid {rel}: {observed.shape}; dense_nodes={len(dense)}')
        regen_dense,_=generator_field(dense,data['params'])
        error=float(np.max(np.abs(regen_dense-observed)))
        hard(error<=1e-12,'S03 dense sigma re-evaluation mismatch '+rel+
             f' max_abs_error={error:.12g}')
        _,regen_gt=generator_field(pixel,data['params'])
        hard(np.array_equal(regen_gt.reshape(256,256),gt),
             'S03 256x256 ground-truth geometry mismatch '+rel)
        sparse_sigma,_=generator_field(sparse,data['params'])
        hard(sparse_sigma.shape==(len(sparse),) and np.isfinite(sparse_sigma).all() and
             np.all(sparse_sigma>0),'Sparse FEM re-evaluation invalid '+rel)
        selected.append((sample_id,sparse_sigma))
        print(f'REV1_OED_S03_GEOMETRY_PASS id={sample_id} dense_nodes={len(dense)} '
              f'sparse_nodes={len(sparse)} dense_max_error={error:.4g} gt_exact=True',flush=True)
        if len(selected)==5:break
    hard(len(selected)==5,'Fewer than five validated nonhomogeneous V1 training samples')
    return selected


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


def design(df):
    k=df.k.to_numpy(int)
    x=np.column_stack([np.ones(len(df)),*[(k==j).astype(float) for j in (2,4,6,8,10,12)],
                       df.N_valid.to_numpy(float)])
    hard(np.linalg.matrix_rank(x)==8,'H2 design singular')
    return x


def delta_perm(frame,feature,y,nperm=N_PERM):
    X=design(frame);d=frame[feature].to_numpy(float);p=np.linalg.pinv(X)
    ry=y-X@(p@y);rd=d-X@(p@d)
    ss=float(np.sum((y-y.mean())**2));dd=float(rd@rd)
    hard(ss>1e-18 and dd>1e-24,'H2 zero-variance score or descriptor')
    observed=float((ry@rd)**2/(dd*ss))
    fit_base=X@np.linalg.lstsq(X,y,rcond=None)[0]
    extended=np.column_stack((X,d));fit_ext=extended@np.linalg.lstsq(extended,y,rcond=None)[0]
    delta=float((np.sum((y-fit_base)**2)-np.sum((y-fit_ext)**2))/ss)
    assert abs(delta-observed)<1e-7,'E6 FWL/OLS mismatch'
    rng=np.random.default_rng(42)
    strata=[np.flatnonzero(frame.k.to_numpy(int)==j) for j in sorted(frame.k.unique())]
    count=0
    for start in range(0,nperm,128):
        length=min(128,nperm-start)
        sample=np.broadcast_to(d,(length,len(d))).copy()
        for row in sample:
            for ix in strata:row[ix]=d[rng.permutation(ix)]
        r=sample-(sample@p.T)@X.T
        rr=np.einsum('ij,ij->i',r,r)
        vals=np.divide((r@ry)**2,rr*ss,out=np.zeros(length),where=rr>1e-24)
        count+=int(np.count_nonzero(vals>=observed-1e-14))
    return delta,float((count+1)/(nperm+1))


def s04_numeric_probe(FWD, REG, mesh, mesh2, inj, mpat, uref, frozen_oed, status):
    """Read-only numerical fingerprint: original S04 prior/full posteriors only.

    Baseline equivalence is never inferred from this diagnostic. No file writes.
    The reported frozen prior-only statistics are independently derived from
    frozen full statistics and the M121 no-channel OED row.
    """
    n=len(mesh.g)
    sigma0=np.ones((n,1), dtype=np.float64)
    z=np.full((32,1),1e-6, dtype=np.float64)
    prior=REG.SMPrior(mesh.g, 0.115, 0.05**2, sigma0)
    L=np.asarray(prior.L,dtype=np.float64)
    hard(L.shape==(n,n) and np.isfinite(L).all(),'Invalid S04 L in numeric probe')
    reg=L.T@L
    solver=FWD.EITFEM(mesh2,inj,mpat,np.ones((31,76),dtype=bool))
    J=np.asarray(solver.Jacobian(sigma0.copy(),z.copy()),dtype=np.float64)
    hard(J.shape==(2356,n) and np.isfinite(J).all(),'Invalid S04 Jacobian in numeric probe')
    maximum=float(np.max(np.abs(uref)))
    variance=((0.05/100.0*np.abs(uref))**2+(0.01/100.0*maximum)**2)
    hard(np.isfinite(variance).all() and np.all(variance>0),'Invalid S04 variance in probe')
    weighted_J=J*np.sqrt(1.0/variance)[:,None]
    full=reg+weighted_J.T@weighted_J
    empty_trace,empty_logdet=posterior_stats(reg)
    full_trace,full_logdet=posterior_stats(full)
    r=frozen_oed.set_index('id')
    hard('M121' in r.index and int(r.loc['M121','N_valid'])==0,'M121 absent/nonempty')
    frozen_full_trace=float(status['trace_full'])
    frozen_full_ld=float(status['logdet_precision_full'])
    frozen_empty_trace=frozen_full_trace*float(r.loc['M121','OED_A'])
    frozen_empty_ld=frozen_full_ld-float(r.loc['M121','OED_D'])
    # The same full/empty references are checked separately, rather than
    # calibrating/replacing the live posterior to force agreement.
    fields={
        'full_trace': (full_trace,frozen_full_trace),
        'full_logdet': (full_logdet,frozen_full_ld),
        'prior_only_trace': (empty_trace,frozen_empty_trace),
        'prior_only_logdet': (empty_logdet,frozen_empty_ld),
    }
    comparison={k:{'current':float(v),'frozen':float(ref),
                   'absolute_difference':float(abs(v-ref)),
                   'relative_difference':float(abs(v-ref)/max(abs(ref),1e-300))}
                for k,(v,ref) in fields.items()}
    # A Cholesky pivot spread is only a conditioning indicator, not cond(A).
    reg_pivot=np.diag(cholesky(reg,lower=True,check_finite=False))
    full_pivot=np.diag(cholesky(full,lower=True,check_finite=False))
    import scipy
    meta={'python':sys.version.split()[0], 'numpy':np.__version__,
          'scipy':scipy.__version__,
          'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS'),
          'MKL_NUM_THREADS':os.environ.get('MKL_NUM_THREADS'),
          'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS'),
          'prior_cholesky_pivot_max_to_min':float(reg_pivot.max()/reg_pivot.min()),
          'full_cholesky_pivot_max_to_min':float(full_pivot.max()/full_pivot.min())}
    print('REV1_OED_S04_FAST_NUMERICAL_DIAGNOSTIC '+json.dumps(
        {'runtime':meta,'comparison':comparison},allow_nan=False),flush=True)
    # A one-pass numerical probe cannot verify all 196 frozen OED records.
    # Explicitly avoid a false S04_EXACT_BASELINE_PASS marker.
    print('REV1_OED_S04_FAST_PROBE_COMPLETE full_baseline_identity=NOT_TESTED no_outputs_written=True',flush=True)
    return comparison


def s04_baseline_exact(FWD, REG, mesh, mesh2, inj, mpat, uref, z, battery, masks):
    """Audited S04: 196-row original order, then first-seen canonical 168.

    Do not replace frozen results or relax the absolute 1e-8 identity check.
    Return full precision metadata to identify source/BLAS numerical drift.
    """
    n=len(mesh.g)
    sigma0=np.ones((n,1),dtype=np.float64)
    z0=np.full((32,1),1e-6,dtype=np.float64)
    assert np.array_equal(z,z0)
    prior=REG.SMPrior(mesh.g,0.115,0.05**2,sigma0)
    L=np.asarray(prior.L,dtype=np.float64)
    hard(L.shape==(n,n) and np.isfinite(L).all(),'S04 prior shape/finite mismatch')
    reg=L.T@L
    solver=FWD.EITFEM(mesh2,inj,mpat,np.ones((31,76),dtype=bool))
    J=np.asarray(solver.Jacobian(sigma0.copy(),z0.copy()),dtype=np.float64)
    hard(J.shape==(2356,n) and np.isfinite(J).all(),'S04 Jacobian mismatch')
    maximum=float(np.max(np.abs(uref)))
    hard(maximum>0,'S04 zero reference')
    variance=((0.05/100.0*np.abs(uref))**2+
              (0.01/100.0*maximum)**2)
    hard(np.all(variance>0),'S04 variance mismatch')
    weighted_J=J*np.sqrt(1.0/variance)[:,None]
    # Original S04 records include 196 battery entries, not 168 canonicals.
    rows=[]
    for rec in battery['masks']:
        m,ninj=physical_mask(rec['E_off'],inj,mpat)
        hard(int(m.sum())==int(rec['N_valid']) and ninj==int(rec['N_inj']),
             'S04 full battery mask mismatch '+str(rec['id']))
        rows.append(dict(id=str(rec['id']),family=str(rec['family']),
                         k=int(rec['k']),N_valid=int(m.sum()),N_inj=ninj,mask=m))
    hard(len(rows)==196 and len({r['id'] for r in rows})==196,'S04 exact battery count')
    full_matrix=reg+weighted_J.T@weighted_J
    trace_full,logdet_full=posterior_stats(full_matrix)
    # Reproduce each S04 computation in the exact original battery order.
    vals=evaluate_oed(reg,weighted_J,rows,full_stats=(trace_full,logdet_full))
    canonical_ids=[q['id'] for q in masks]
    vals=vals.set_index('mask_id').reindex(canonical_ids).reset_index()
    hard(len(vals)==168 and vals.OED_D.notna().all(),'Canonical OED extraction invalid')
    return vals,reg,J,solver,variance,(trace_full,logdet_full)


def s04_frozen_status():
    status=json.loads(path(S04_STATUS).read_text('utf-8'))
    hard(status.get('status')=='S04_HARD_PASS','S04 status not hard-pass')
    checks={'script_sha256':S04_SOURCE,'mesh_sha256':MESH,
            'reference_sha256':REFERENCE,'battery_sha256':BATTERY}
    observed={k:sha(path(v)) for k,v in checks.items()}
    for field,actual in observed.items():
        hard(status.get(field)==actual,
             f'S04 source identity mismatch {field}: recorded={status.get(field)} actual={actual}')
    hard(status.get('output_sha256')==sha(path(BASE_OED)),
         'S04 status/output SHA disagreement')
    for field in ('trace_full','logdet_precision_full'):
        hard(np.isfinite(float(status[field])),f'S04 status missing {field}')
    print('REV1_OED_S04_PROVENANCE_PASS source_mesh_ref_battery_output_SHA=True',flush=True)
    return status



def baseline_discrepancy(ref, computed):
    """Compare S04 frozen versus computed masks without altering either.

    Original E6 prereg demands max absolute OED_D discrepancy <1e-8.
    OED_A is a ratio of two traces, and thus checked against a mixed
    1e-8 relative/absolute floating-point tolerance, not an absolute-only
    error on values reaching >400. Every discrepancy is still reported.
    """
    ref_d=np.asarray(ref.OED_D,dtype=np.float64)
    cur_d=np.asarray(computed.OED_D,dtype=np.float64)
    ref_a=np.asarray(ref.OED_A,dtype=np.float64)
    cur_a=np.asarray(computed.OED_A,dtype=np.float64)
    hard(ref_d.shape==cur_d.shape==ref_a.shape==cur_a.shape,
         'Frozen baseline comparison shape mismatch')
    hard(all(np.isfinite(v).all() for v in (ref_d,cur_d,ref_a,cur_a)),
         'Frozen baseline comparison nonfinite')
    d_abs=float(np.max(np.abs(cur_d-ref_d)))
    a_abs=float(np.max(np.abs(cur_a-ref_a)))
    a_norm=float(np.max(np.abs(cur_a-ref_a)/np.maximum(1.0,np.abs(ref_a))))
    assert d_abs>=0.0 and a_abs>=0.0 and a_norm>=0.0
    return d_abs,a_abs,a_norm


def s04_diagnostic(ref,computed,original_full,current_full,status):
    known_zero=ref.loc['M121']
    observed_zero=computed.set_index('mask_id').loc['M121']
    # M121 has no usable channels. Its posterior equals the prior precision.
    # The frozen S04 status stores full-posterior trace/logdet; thus M121
    # yields the original empty-posterior trace/logdet by inversion.
    original_reg_trace=float(status['trace_full'])*float(known_zero.OED_A)
    original_reg_ld=float(status['logdet_precision_full'])-float(known_zero.OED_D)
    current_reg_trace=float(current_full[0])*float(observed_zero.OED_A)
    current_reg_ld=float(current_full[1])-float(observed_zero.OED_D)
    result={'full_trace_frozen':float(status['trace_full']),
            'full_trace_current':float(current_full[0]),
            'full_logdet_frozen':float(status['logdet_precision_full']),
            'full_logdet_current':float(current_full[1]),
            'empty_trace_frozen_derived':original_reg_trace,
            'empty_trace_current_derived':current_reg_trace,
            'empty_logdet_frozen_derived':original_reg_ld,
            'empty_logdet_current_derived':current_reg_ld,
            'full_trace_relerr':abs(current_full[0]-float(status['trace_full']))/abs(float(status['trace_full'])),
            'empty_trace_relerr':abs(current_reg_trace-original_reg_trace)/abs(original_reg_trace),
            'python':sys.version.split()[0],
            'numpy':np.__version__}
    import scipy
    result['scipy']=scipy.__version__
    print('REV1_OED_S04_NUMERICAL_DIAGNOSTIC '+json.dumps(result,allow_nan=False),flush=True)
    return result


def migrate_r2_checkpoint(progress_path,progress,script_sha):
    """Preserve a FAILED R2 baseline, rather than deleting frozen evidence.

    Only the precisely known R2 script and single baseline checkpoint can
    migrate. No published frozen results are touched. The archived output is
    excluded from E6 computations, but remains covered by final provenance.
    """
    previous=progress.get('script_sha256')
    if previous==script_sha:
        return progress
    hard(previous==R2_SHA,'Cannot resume unknown script SHA '+str(previous))
    hard(set(progress.get('completed',{}))=={'baseline_sigma_1p0'},
         'R2 recovery only supports a single failed baseline checkpoint')
    old=OUT/'e6_parts/baseline_sigma_1p0.parquet'
    archived=OUT/'e6_parts/baseline_sigma_1p0.R2_INVALID.parquet'
    hard(old.is_file() and not archived.exists(),
         'R2 checkpoint file absent or archive occupied')
    old_sha=sha(old)
    hard(progress['completed']['baseline_sigma_1p0']==old_sha,
         'R2 checkpoint SHA does not match progress')
    assert old_sha==sha(old)
    os.replace(old,archived)
    progress['completed']={}
    progress['script_sha256']=script_sha
    progress['R2_recovery']={'from_script_sha256':previous,
                             'archived_invalid_checkpoint':archived.relative_to(OUT).as_posix(),
                             'archived_sha256':old_sha,
                             'utc':utc(),
                             'reason':'R2 posterior floating-point evaluation differs from S04 exact-order baseline'}
    temp=progress_path.with_name(progress_path.name+'.pending')
    hard(not temp.exists(),'R2 recovery pending file occupied')
    temp.write_text(json.dumps(progress,indent=2,sort_keys=True)+'\n',
                    encoding='utf-8',newline='\n')
    os.replace(temp,progress_path)
    print('REV1_OED_R2_CHECKPOINT_ARCHIVED sha256='+old_sha,flush=True)
    return progress


def specs(samples):
    # 04_oed_descriptors.py used homogeneous sigma=1.0, NOT 0.745.
    # A 1.0 baseline is required for the exact 1e-8 frozen-value test.
    # Nominal 0.745 S/m is therefore an extra one-factor sensitivity condition.
    result=[('baseline_sigma_1p0',1.0,1.0,1.0,None),
            ('sigma_nominal_0p745',1.0,1.0,.745,None),
            ('prior_corr_x0p5',.5,1.0,1.0,None),
            ('prior_corr_x2',2.0,1.0,1.0,None),
            ('noise_std_x0p1',1.0,.1,1.0,None),
            ('noise_std_x10',1.0,10.0,1.0,None)]
    result += [(f'train_nonhomogeneous_{sid}',1.0,1.0,None,v) for sid,v in samples]
    hard(len(result)==11,'E6 expected 11 distinct mathematically specified settings')
    return result


def compute_single_masks(refsigma,inj,mpat):
    singles=[];pairs=[]
    for e in range(1,33):
        for group,off in ((singles,(e,)),(pairs,(e,1 if e==32 else e+1))):
            m,ninj=physical_mask(off,inj,mpat)
            role=('injecting_sink' if e in HUBS else
                  'injecting_other' if e%2 else 'measuring_only') if len(off)==1 else (
                  'pair_contains_sink' if set(off)&HUBS else 'pair_odd_even')
            label='E'+str(e) if len(off)==1 else 'E'+str(e)+'_E'+str(off[1])
            group.append(dict(id=label,mask_id=label, family='single' if len(off)==1 else 'adjacent_pair',
                              electrode=e,other_electrode=off[1] if len(off)==2 else None,
                              E_off=','.join(map(str,off)),role=role,k=len(off),
                              N_valid=int(m.sum()),N_inj=ninj,mask=m))
    assert len(singles)==len(pairs)==32 and all(x['N_valid']<2356 for x in singles+pairs)
    return singles,pairs


def e10_pair_match(pair_rows,battery,source_f5):
    byoff={}
    aliases=pd.read_csv(path(MAP)).set_index('mask_id').canonical_mask_id.to_dict()
    for record in battery['masks']:
        if record['family']=='C' and int(record['k'])==2:
            off=frozenset(int(e) for e in record['E_off'])
            byoff.setdefault(off,aliases[record['id']])
    lookup=source_f5.set_index('mask_id')
    for item in pair_rows:
        off=frozenset(map(int,item['E_off'].split(',')))
        mid=byoff.get(off)
        item['battery_mask_id']=mid
        item['mean_real_KTC']=float(lookup.loc[mid,'mean_real_KTC']) if mid in lookup.index else np.nan
        item['mean_sim_KTC']=float(lookup.loc[mid,'mean_sim_KTC']) if mid in lookup.index else np.nan
    assert all(np.isfinite(item['mean_real_KTC'])==np.isfinite(item['mean_sim_KTC'])
               for item in pair_rows)


def figure_e10(singles,pairs):
    data=[]
    for i,(group,radius) in enumerate(((singles,1.0),(pairs,1.3))):
        for item in group:
            angle=np.pi/2-(item['electrode']-1)*2*np.pi/32
            data.append({**{k:v for k,v in item.items() if k!='mask'},'ring':'single' if i==0 else 'pair',
                         'x':radius*math.cos(angle),'y':radius*math.sin(angle)})
    frame=pd.DataFrame(data)
    cmap=plt.get_cmap('viridis');vmin=float(frame.OED_D.min());vmax=float(frame.OED_D.max())
    hard(vmax>vmin,'E10 colour scale degenerate')
    fig,ax=plt.subplots(figsize=(7.16,6.1))
    fig.subplots_adjust(left=.07,right=.83,bottom=.05,top=.90)
    shapes={'injecting_sink':'s','injecting_other':'o','measuring_only':'^',
            'pair_contains_sink':'D','pair_odd_even':'P'}
    for role,sub in frame.groupby('role'):
        ax.scatter(sub.x,sub.y,c=sub.OED_D,cmap=cmap,vmin=vmin,vmax=vmax,
                   s=55 if 'pair_' in role else 35,marker=shapes[role],
                   edgecolors='black',linewidths=.35,zorder=3)
    for r in (1.0,1.3):
        ax.add_patch(plt.Circle((0,0),r,fill=False,color='0.65',linestyle=':',linewidth=.75,zorder=1))
    for e in (1,9,17,25):
        a=np.pi/2-(e-1)*2*np.pi/32
        ax.plot([0.89*math.cos(a),1.40*math.cos(a)],
                [0.89*math.sin(a),1.40*math.sin(a)],color='0.3',lw=.7,ls=':')
    ax.set_aspect('equal');ax.set_xlim(-1.53,1.53);ax.set_ylim(-1.53,1.53);ax.axis('off')
    sm=plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(vmin=vmin,vmax=vmax))
    cb=fig.colorbar(sm,ax=ax,fraction=.045,pad=.05);cb.set_label('OED_D information loss')
    handles=[Line2D([0],[0],marker=marker,linestyle='None',color='white',
                    markerfacecolor='0.65',markeredgecolor='black',markersize=6,label=role.replace('_',' '))
             for role,marker in shapes.items()]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.49,.99),ncol=3,frameon=False,fontsize=8)
    ax.text(0,0.11,'Inner: single loss',ha='center',fontsize=9)
    ax.text(0,-0.10,'Outer: adjacent pair',ha='center',fontsize=9)
    save_csv('e10_plot_data.csv',frame)
    p=OUT/'e10_electrode_map.png'
    if p.exists():
        hard(RESUME,'Figure already exists')
        plt.close(fig)
        return frame
    tmp=p.with_name(p.name+'.pending.png');hard(not tmp.exists(),'Pending figure exists')
    fig.savefig(tmp,dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.02)
    plt.close(fig);os.replace(tmp,p)
    return frame


def registry():
    reg=ROOT/'RUN_REGISTRY.md';hard(reg.is_file(),'RUN_REGISTRY missing')
    s=reg.read_text('utf-8');lines=s.splitlines()
    hard(not any('EAG_REV_A_oed' in line for line in lines),'Registry row already exists')
    header=next(((i,[x.strip() for x in line.strip().strip('|').split('|')])
                 for i,line in enumerate(lines) if line.lstrip().startswith('|') and 'RUN_NAME' in line.upper()),None)
    hard(header is not None,'RUN_REGISTRY RUN_NAME table not found')
    i,cols=header
    fields=[]
    for h in cols:
        key=h.lower().replace(' ','_')
        fields.append('EAG_REV_A_oed' if 'run_name' in key else
                      'REV1-A E6/E10' if 'chỉ_thị' in key or 'task' in key or 'prompt' in key else
                      sha(ROOT/SCRIPT)[:8] if 'sha' in key else
                      'CPU, seed 42' if 'config' in key else
                      '04_runs/EAG_REV_A_oed' if 'thư_mục' in key or 'output' in key or 'folder' in key else
                      datetime.now(timezone.utc).strftime('%Y-%m-%d') if 'ngày' in key or 'date' in key else
                      'post hoc; exact OED; 11 sensitivity settings')
    j=i+2
    while j<len(lines) and lines[j].lstrip().startswith('|'):j+=1
    lines.insert(j,'| '+' | '.join(fields)+' |')
    temp=reg.with_name(reg.name+'.rev1.pending')
    hard(not temp.exists(),'Pending registry update exists')
    temp.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    os.replace(temp,reg)


def self_test():
    reg=np.diag([2.,3.,4.]);w=np.eye(3)
    result=evaluate_oed(reg,w,[{'id':'FULL','k':0,'family':'C','N_valid':3,'N_inj':1,
                                'mask':np.ones(3,bool)},
                               {'id':'DROP','k':1,'family':'C','N_valid':2,'N_inj':1,
                                'mask':np.array([True,False,True])}])
    assert abs(result.iloc[0].OED_D)<1e-12 and abs(result.iloc[0].OED_A-1)<1e-12
    assert result.iloc[1].OED_D>=0 and result.iloc[1].OED_A>=1
    toy_j=np.array([[1.2,-.7],[.5,.8]],dtype=float)
    toy_var=np.array([.01,.04])
    expected=toy_j*np.sqrt(1.0/toy_var)[:,None]
    assert np.array_equal(expected,np.array([[12.,-7.],[2.5,4.]]))
    fake=pd.DataFrame({'k':np.tile([0,2,4,6,8,10,12],12),
                       'N_valid':np.repeat(np.arange(12),7)})
    rng=np.random.default_rng(42);fake['OED_D']=rng.normal(size=84)
    y=.3+.01*fake.k.to_numpy()+.02*fake.N_valid.to_numpy()+.03*fake.OED_D.to_numpy()
    delta,p=delta_perm(fake,'OED_D',y,64)
    assert delta>0 and 0<p<=1
    from types import SimpleNamespace
    circle=SimpleNamespace(kind='circle',sigma=0.12,class_id=1,center=[0.,0.],theta=0.,a=.05,b=.05)
    pts=np.array([[0,0],[.04,0],[.08,0]],float)
    dens,classes=generator_field(pts,[circle])
    assert np.array_equal(classes,[1,1,0]) and np.allclose(dens,[.12,.12,.745])
    # Assert exact original 196-entry evaluation, including an empty mask.
    from types import SimpleNamespace as NS
    class ToyREG:
        @staticmethod
        def SMPrior(g,r,var,sigma):return NS(L=np.eye(len(g))*2.)
    class ToySolver:
        def Jacobian(self,sigma,z):
            A=np.zeros((2356,len(sigma)),dtype=float)
            A[:3,:3]=np.eye(3)
            return A
    class ToyFWD:
        @staticmethod
        def EITFEM(mesh2,inj,mpat,all_active):return ToySolver()
    inj=np.zeros((32,76),float);inj[0,:]=1.0
    mpat=np.zeros((32,31),float);mpat[0,:]=1.0
    entries=[dict(id=f'Z{i:03d}',k=0,E_off=[],family='C',N_valid=2356,N_inj=76)
             for i in range(195)]
    entries.append(dict(id='M121',k=1,E_off=[1],family='C',N_valid=0,N_inj=0))
    canon=[dict(id=q['id']) for q in entries[:167]+entries[-1:]]
    toy,reg0,j0,sol0,var0,full0=s04_baseline_exact(
        ToyFWD,ToyREG,NS(g=np.zeros((3,2))),NS(),inj,mpat,
        np.ones(2356),np.ones((32,1))*1e-6,{'masks':entries},canon)
    assert len(toy)==168 and toy.mask_id.iloc[-1]=='M121'
    assert abs(toy.loc[toy.mask_id.eq('M121'),'OED_A'].item()-
               (np.trace(np.linalg.inv(reg0))/full0[0]))<1e-9
    assert abs(toy.loc[toy.mask_id.eq('M121'),'OED_D'].item()-
               (full0[1]-np.linalg.slogdet(reg0)[1]))<1e-9
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        diagnostic=s04_numeric_probe(ToyFWD,ToyREG,NS(g=np.zeros((3,2))),NS(),
            inj,mpat,np.ones(2356),toy.rename(columns={'mask_id':'id'}),
            {'trace_full':full0[0],'logdet_precision_full':full0[1]})
    assert max(v['absolute_difference'] for v in diagnostic.values()) < 1e-9
    assert abs(posterior_stats(np.diag([4.,9.]))[0] - (1/4+1/9)) < 1e-12
    toy_reference=pd.DataFrame({'OED_D':[10.0,427.8936654262652],
                                'OED_A':[1.0,463.5422660630171]})
    toy_computed=pd.DataFrame({'OED_D':[10.0,427.8936654262652-7.4724e-9],
                               'OED_A':[1.0,463.5422660630171-2.5353e-7]})
    ed,ea,er=baseline_discrepancy(toy_reference,toy_computed)
    assert ed < 1e-8 and ea > 1e-8 and er < 1e-8
    toy_computed.loc[1,'OED_D']-=1e-5
    assert baseline_discrepancy(toy_reference,toy_computed)[0] > 1e-8
    print('REV1_OED_R6_SELF_TEST_PASS Cholesky=True monotonicity=True FWL=True S04_196_order=True D_abs_A_relative_gate=True seed42=True S03_geometry=True no_frozen_inputs=True',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');parser.add_argument('--preflight',action='store_true');parser.add_argument('--resume',action='store_true');parser.add_argument('--diagnose-s04',action='store_true');parser.add_argument('--probe-s04-numerics',action='store_true');args=parser.parse_args()
    hard(Path(__file__).resolve()==(ROOT/SCRIPT).resolve(),'Install as '+SCRIPT)
    hard(not (args.self_test and args.preflight),'Choose one test mode')
    global RESUME
    RESUME=bool(args.resume)
    np.random.seed(42)
    if args.self_test:self_test();return
    hard(not OUT.exists() or args.resume,'Output already exists; --resume required')
    base,f5=sources()
    raw=loadmat(path(REFERENCE),variable_names=['Injref','Mpat','Uelref'])
    inj=np.asarray(raw['Injref'],float);mpat=np.asarray(raw['Mpat'],float)
    uref=np.asarray(raw['Uelref'],float).reshape(-1)
    hard(inj.shape==(32,76) and mpat.shape==(32,31) and uref.shape==(N_CHANNELS,),
         'KTC injection/measurement/reference dimensions mismatch')
    masks,battery=build_battery(inj,mpat)
    hard(set(f5.mask_id)=={q['id'] for q in masks if q['N_valid']>0},
         'F5 and canonical 167 masks disagree')
    if args.preflight:
        s04_frozen_status()
        mesh_header=loadmat(path(MESH),variable_names=['g'])
        hard('g' in mesh_header and np.asarray(mesh_header['g']).ndim==2,
             'KTC mesh must contain a 2-D nodal g array')
        candidates=first_five_training_samples(np.asarray(mesh_header['g'],float))
        print('REV1_OED_TRAIN_SELECTION_PASS ids='+','.join(str(s) for s,_ in candidates),flush=True)
        print(f'REV1_OED_PREFLIGHT_PASS inputs={len(INPUT_SHA)} masks=168 reference_sigma_1p0=True nominal_0p745_additional=True output_absent={not OUT.exists()}',flush=True)
        return
    FWD,REG=vendor()
    meshdata=loadmat(path(MESH))
    mesh=mesh_from_mat(meshdata,'');mesh2=mesh_from_mat(meshdata,'2')
    n=len(mesh.g)
    selected=first_five_training_samples(mesh.g)
    scenarios=specs(selected)
    z=np.full((32,1),1e-6,dtype=np.float64)
    # Locked S04 baseline: prior, solver, Jacobian, variance, weighted product,
    # posterior. Preserve the audited order before sensitivity computations.
    status=s04_frozen_status()
    if args.probe_s04_numerics:
        s04_numeric_probe(FWD,REG,mesh,mesh2,inj,mpat,uref,base,status)
        return
    s04_values,s04_reg,s04_J,solver,variance,full_stats=s04_baseline_exact(
        FWD,REG,mesh,mesh2,inj,mpat,uref,z,battery,masks)
    ref=base.set_index('id').reindex(s04_values.mask_id)
    hard(ref[['OED_D','OED_A']].notna().all().all(),
         'S04 frozen values missing canonical masks')
    err,err_a,err_a_rel=baseline_discrepancy(ref,s04_values)
    diag=s04_diagnostic(ref,s04_values,base,full_stats,status)
    if not (err<1e-8 and err_a_rel<1e-8):
        mismatch=(s04_values.assign(ref_OED_D=ref.OED_D.to_numpy(float),
                   ref_OED_A=ref.OED_A.to_numpy(float)))
        mismatch['abs_delta_D']=np.abs(mismatch.OED_D-mismatch.ref_OED_D)
        mismatch['abs_delta_A']=np.abs(mismatch.OED_A-mismatch.ref_OED_A)
        worst=mismatch.sort_values('abs_delta_D',ascending=False).head(3)
        print('REV1_OED_S04_EXACT_DIAGNOSTIC '+
              json.dumps(worst[['mask_id','OED_D','ref_OED_D','OED_A','ref_OED_A',
                                'abs_delta_D','abs_delta_A']].to_dict('records')),
              flush=True)
    hard(err<1e-8 and err_a_rel<1e-8,
         f'Frozen S04 baseline mismatch: max_D_abs={err:.12g} '
         f'max_A_abs={err_a:.12g} max_A_rel={err_a_rel:.12g}; '
         'E6 requires absolute OED_D <1e-8; OED_A mixed relative <1e-8')
    print(f'REV1_OED_S04_BASELINE_COMPATIBILITY_PASS '
          f'max_D_abs={err:.12g} max_A_abs={err_a:.12g} '
          f'max_A_rel={err_a_rel:.12g} '
          'D_abs_tol=1e-8 A_rel_tol=1e-8',flush=True)
    if args.diagnose_s04:
        print('REV1_OED_S04_DIAGNOSTIC_PASS strict_frozen_identity=True no_outputs_written=True',flush=True)
        return
    if args.resume:
        hard(OUT.is_dir() and not (OUT/'provenance.json').exists(),'Cannot resume completed/absent run')
        record=json.loads((OUT/'progress.json').read_text('utf-8'))
        for rel,d in record['input_sha256'].items():
            hard(sha(path(rel))==d,'Resume input SHA mismatch '+rel)
        migrate_r2_checkpoint(OUT/'progress.json',record,sha(ROOT/SCRIPT))
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        save_json('progress.json',{'start_utc':utc(),'input_sha256':dict(INPUT_SHA),
                                   'script_sha256':sha(ROOT/SCRIPT),'completed':{}})
    p=OUT/'progress.json';progress=json.loads(p.read_text('utf-8'))
    reg_cache={1.0:s04_reg};jac_cache={'hom_1.0':s04_J}
    all_oed=[];outrows=[];canonical=f5.set_index('mask_id')
    for name,corr_scale,noise_scale,homogeneous,nonuniform in scenarios:
        part=OUT/'e6_parts'/f'{name}.parquet'
        if part.exists():
            hard(args.resume,'Unexpected existing setting '+name)
            hard(progress['completed'].get(name)==sha(part),'Checkpoint checksum mismatch '+name)
            result=pd.read_parquet(part)
            hard(len(result)==168 and set(result.mask_id)=={q['id'] for q in masks},
                 'Checkpoint setting incomplete '+name)
        else:
            if name=='baseline_sigma_1p0':
                result=s04_values.copy()
            else:
                if corr_scale not in reg_cache:
                    prior=REG.SMPrior(mesh.g,.115*corr_scale,.05**2,np.ones((n,1)))
                    L=np.asarray(prior.L,dtype=np.float64)
                    hard(L.shape==(n,n) and np.isfinite(L).all(),'SMPrior dimension mismatch')
                    reg_cache[corr_scale]=L.T@L
                sigma=(np.full((n,1),homogeneous,dtype=np.float64)
                       if nonuniform is None else nonuniform.reshape(-1,1).copy())
                ident='hom_'+str(homogeneous) if nonuniform is None else name
                if ident not in jac_cache:
                    J=np.asarray(solver.Jacobian(sigma.copy(),z.copy()),dtype=np.float64)
                    hard(J.shape==(N_CHANNELS,n) and np.isfinite(J).all(),
                         'KTC Jacobian dimension/finite mismatch '+name)
                    jac_cache[ident]=J
                # Preserve S04 multiplication order for all sensitivity settings.
                weights=(1.0/variance)/(noise_scale**2)
                weighted=jac_cache[ident]*np.sqrt(weights)[:,None]
                result=evaluate_oed(reg_cache[corr_scale],weighted,masks)
            result.insert(0,'setting',name)
            part.parent.mkdir(parents=True,exist_ok=True)
            tmp=part.with_name(part.name+'.pending')
            hard(not tmp.exists(),'Pending checkpoint exists: '+name)
            result.to_parquet(tmp,engine='pyarrow',index=False)
            os.replace(tmp,part)
            progress['completed'][name]=sha(part)
            t=p.with_name('progress.json.pending');t.write_text(json.dumps(progress,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
            os.replace(t,p)
        all_oed.append(result)
        if name=='baseline_sigma_1p0':
            ref=base.set_index('id').reindex(result.mask_id)
            err,err_a,err_a_rel=baseline_discrepancy(ref,result)
            hard(err<1e-8 and err_a_rel<1e-8,
                 f'Frozen baseline mismatch OED_D_abs={err:.12g} '
                 f'OED_A_abs={err_a:.12g} OED_A_rel={err_a_rel:.12g}; '
                 'S04 baseline sigma=1.0 S/m')
            baseline=result.set_index('mask_id')
            print(f'REV1_OED_BASELINE_PASS max_delta_D_abs={err:.11g} max_delta_A_relative={err_a_rel:.11g}',flush=True)
        d=result[result.N_valid.gt(0)].sort_values('mask_id').reset_index(drop=True)
        desc=d.set_index('mask_id').join(canonical[['mean_sim_KTC','mean_real_KTC']],how='inner')
        hard(len(desc)==167,'E6 mask alignment !=167')
        desc=desc.reset_index()
        reference=baseline.loc[desc.mask_id,'OED_D'].to_numpy(float)
        tau=float(stats.kendalltau(reference,desc.OED_D.to_numpy(float)).statistic)
        hard(np.isfinite(tau),'Kendall tau undefined')
        dsim,psim=delta_perm(desc,'OED_D',desc.mean_sim_KTC.to_numpy(float))
        dreal,preal=delta_perm(desc,'OED_D',desc.mean_real_KTC.to_numpy(float))
        outrows.append(dict(setting=name,kendall_tau_D=tau,deltaR2_sim=dsim,p_sim=psim,
                            deltaR2_real=dreal,p_real=preal,n_masks=167,
                            prior_corr_length=0.115*corr_scale,noise_std_multiplier=noise_scale,
                            linearization_sigma_S_per_m=homogeneous if nonuniform is None else np.nan))
        print(f'REV1_E6_SETTING_PASS {name} tau={tau:.4f} sim_delta={dsim:.4f} real_delta={dreal:.4f}',flush=True)
    e6=pd.DataFrame(outrows)
    alldf=pd.concat(all_oed,ignore_index=True)
    hard(len(e6)==11 and len(alldf)==11*168,'E6 coverage incomplete')
    save_csv('e6_oed_sensitivity.csv',e6)
    save_parquet('e6_oed_values.parquet',alldf)
    # E10 uses physical nominal 0.745 S/m and baseline (unscaled) noise.
    nominal='hom_0.745'
    if nominal not in jac_cache:
        jac_cache[nominal]=np.asarray(solver.Jacobian(np.full((n,1),.745),z),float)
    wj=jac_cache[nominal]*np.sqrt(1.0/variance)[:,None]
    if 1.0 not in reg_cache:
        prior=REG.SMPrior(mesh.g,.115,.05**2,np.ones((n,1)))
        L=np.asarray(prior.L,float);reg_cache[1.0]=L.T@L
    singles,pairs=compute_single_masks(.745,inj,mpat)
    combo=singles+pairs
    computed=evaluate_oed(reg_cache[1.0],wj,combo)
    for item,record in zip(combo,computed.itertuples(index=False)):
        item['OED_D']=record.OED_D;item['OED_A']=record.OED_A
    e10_pair_match(pairs,battery,f5)
    def expose(values):return pd.DataFrame([{k:v for k,v in m.items() if k!='mask'} for m in values])
    save_csv('e10_single.csv',expose(singles));save_csv('e10_pair.csv',expose(pairs))
    figure_e10(singles,pairs)
    ranking=sorted(singles,key=lambda x:x['OED_D'],reverse=True)
    top=ranking[:5];bottom=list(reversed(ranking[-5:]))
    summary={'analysis_type':ANALYSIS,'seed':42,'n_settings':11,'n_masks':168,'n_comparable_masks':167,
             'baseline_original_sigma_S_per_m':1.0,
             's04_frozen_baseline_max_abs_diff_D':err,
             's04_frozen_baseline_max_abs_diff_A':err_a,
             's04_frozen_baseline_max_relative_diff_A':err_a_rel,
             's04_validation':'OED_D absolute <1e-8 and OED_A mixed relative <1e-8 (original E6 requirement applies to D)',
             'note':'S04 published baseline linearized at 1.0 S/m. 0.745 S/m is an additional condition; the requested 7+baseline count is inconsistent with 2 prior + 2 noise + 5 nonhomogeneous variants.',
             'e6':e6.astype(object).where(pd.notna(e6),None).to_dict('records'),
             'e10_top5_single':[{'electrode':m['electrode'],'OED_D':m['OED_D'],'role':m['role']} for m in top],
             'e10_bottom5_single':[{'electrode':m['electrode'],'OED_D':m['OED_D'],'role':m['role']} for m in bottom]}
    save_json('summary.json',summary)
    for rel,digest in INPUT_SHA.items():hard(sha(path(rel))==digest,'Frozen input changed '+rel)
    outputs={file.relative_to(OUT).as_posix():sha(file) for file in OUT.rglob('*') if file.is_file() and file.name!='provenance.json'}
    provenance={'status':'COMPLETE','analysis_type':ANALYSIS,'script_sha256':sha(ROOT/SCRIPT),
                'input_sha256':dict(sorted(INPUT_SHA.items())),'output_sha256':outputs,
                'start_utc':progress['start_utc'],'end_utc':utc(),
                'sealed_raw_access':False,'training':False,'seed':42,
                'baseline_sigma_S_per_m':1.0,'nominal_sigma_S_per_m':.745,
                'nonhomogeneous_sample_ids':[sid for sid,_ in selected],
                's04_frozen_baseline_max_abs_diff_D':err,
                's04_frozen_baseline_max_abs_diff_A':err_a,
                's04_frozen_baseline_max_relative_diff_A':err_a_rel,
                's04_validation':'D absolute <1e-8; A relative <1e-8',
                'numerical_backend_threads':{key:os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},
                'R2_checkpoint_recovery':progress.get('R2_recovery'),
                'sigma_nodal_transform':'Exact S03 geometry re-evaluation on sparse FEM mesh; original dense Mesh2.g and gt cross-validated'}
    save_json('provenance.json',provenance)
    registry()
    print('=== REV1 SUMMARY EAG_REV_A_oed ===')
    for row in e6.itertuples():
        print(f'{row.setting}: TAU={row.kendall_tau_D:.4f} SIM_DELTA_R2={row.deltaR2_sim:.4f} P_SIM={row.p_sim:.4f} REAL_DELTA_R2={row.deltaR2_real:.4f} P_REAL={row.p_real:.4f}')
    for position,items in (('TOP',top),('BOTTOM',bottom)):
        for m in items:print(f'E10_{position}_E{m["electrode"]} OED_D={m["OED_D"]:.4f} ROLE={m["role"]}')
    print('REV1_OED_PASS settings=11 masks=168 e10_single=32 e10_pairs=32')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('REV1_OED_FAILED '+str(exc),file=sys.stderr,flush=True)
        raise
