#!/usr/bin/env python3
"""X1/C R3: verify frozen masks/OED and complete 16-electrode dataset QA.

R3 is recovery-only. It must not generate or overwrite Stage A, Stage B,
the five frozen Stage C mask/OED artifacts, or the 52 simulation chunks.
The accompanying x1_C_R3_install.py must install and lock this exact script.
"""
from __future__ import annotations
import collections
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / '04_runs/EAG_X1'
SIM = ROOT / '02_data_sim/SIM_16EL_V1'
REAL01 = ROOT / '01_data_real/REAL01_TBD'
REAL02 = ROOT / '01_data_real/REAL02_Deng_79'
REPORT = ROOT / '05_reports/X1_16EL_PREP.md'
EXEC_REPORT = ROOT / '05_reports/X1_FINAL_EXECUTOR_REPORT.md'
FAMILIES = ('C','D','P','R')
KS = range(7)
SEED = 2026


def hard(c, message):
    if not c:
        raise RuntimeError('HARD_STOP: '+str(message))


def safe(p):
    p = Path(p).resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Path outside repository')
    hard('evaluationdata' not in str(p).lower(), 'Sealed path forbidden')
    if p.is_relative_to(REAL01.resolve()):
        for part in p.relative_to(REAL01.resolve()).parts:
            if part.endswith('.mat') and part[:2].isdigit():
                hard(int(part[:2]) <= 22, 'REAL01 case 23..35 prohibited')
    return p


def sha(p):
    h = hashlib.sha256()
    with safe(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    hard(path.parent.is_dir() and not path.exists(), 'Output exists: '+str(path))
    fd,tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.pending')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data)
            f.flush();os.fsync(f.fileno())
        hard(not path.exists(), 'Concurrent output exists: '+str(path))
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def jwrite(path, value):
    atomic(path,(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())


def cwrite(path, rows, headers):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=headers)
    w.writeheader();w.writerows(rows)
    atomic(path,f.getvalue().encode())


def npwrite(path, **arrays):
    b=io.BytesIO()
    np.savez_compressed(b,**arrays)
    atomic(path,b.getvalue())


def hfield(path,name):
    with h5py.File(safe(path),'r') as f:
        hard(name in f, f'MAT missing field {name}: {path}')
        return np.asarray(f[name]).T.copy() if f[name].ndim==2 else np.asarray(f[name]).copy()


def load_protocol():
    p=RUN/'protocol16.mat'
    with h5py.File(safe(p),'r') as f:
        inj=np.asarray(f['inj_pairs']).T.astype(int)
        meas=np.asarray(f['meas_pairs']).transpose(2,1,0).astype(int)
        near=np.asarray(f['near_curr']).reshape(-1).astype(bool)
    hard(inj.shape==(16,2) and meas.shape==(16,13,2) and near.shape==(208,),
         f'Protocol shapes invalid {inj.shape} {meas.shape}')
    hard(np.all((inj>=1)&(inj<=16)) and np.all((meas>=1)&(meas<=16)),
         'Electrode labels out of bounds')
    hard(not np.any(inj[:,0]==inj[:,1]) and not np.any(meas[:,:,0]==meas[:,:,1]),
         'Degenerate electrode pair')
    for i in range(16):
        hard(all(not (set(meas[i,j]) & set(inj[i])) for j in range(13)),
             f'Protocol includes measurement on injected electrode: {i+1}')
    return inj,meas,near


def make_mask(off, inj, meas):
    gone=set(map(int,off))
    hard(len(gone)==len(off) and all(1<=e<=16 for e in gone),'Invalid E_off')
    inj_ok=np.array([not any(e in gone for e in pair) for pair in inj],dtype=bool)
    meas_ok=np.array([[not any(e in gone for e in pair) for pair in row] for row in meas],dtype=bool)
    keep=(inj_ok[:,None]&meas_ok).reshape(-1)
    return keep,int(inj_ok.sum())


def rotated(off,r):
    return tuple(sorted(((e-1+r)%16)+1 for e in off))


def dispersed(k,r):
    if k==0:return ()
    # Rounded regular angular spacing, followed by unique rotations.
    return tuple(sorted(((int(np.floor(16*j/k+0.5))+r)%16)+1 for j in range(k)))


def raw_masks():
    rng=np.random.default_rng(SEED)
    rows=[]
    for k in KS:
        for r in range(16):
            rows.append(('C',k,r,rotated(tuple(range(1,k+1)),r)))
        if k==0:
            rows.append(('D',k,0,()))
        else:
            used=set()
            for r in range(16):
                off=dispersed(k,r)
                if off not in used:
                    used.add(off)
                    rows.append(('D',k,r,off))
        if k>0 and k%2==0:
            for sep in (8,4):
                for r in range(4):
                    base=tuple(range(1,k//2+1))+tuple(((j+sep-1)%16)+1 for j in range(1,k//2+1))
                    off=rotated(base,r)
                    hard(len(off)==k,'Paired blocks overlap')
                    rows.append(('P',k,r,off))
        for r in range(8):
            off=tuple(sorted(rng.choice(np.arange(1,17),k,replace=False).tolist()))
            rows.append(('R',k,r,off))
    hard(all(len(off)==k for _,k,_,off in rows),'Battery wrong k')
    return rows


def angular_features(off):
    if not off:return 0,0
    a=sorted(int(z) for z in off)
    gaps=np.diff(a+[a[0]+16]).tolist()
    runs=sum((e-2)%16+1 not in off for e in a)
    return max(gaps),runs


def injrank(keep,inj):
    inj_active=np.flatnonzero(keep.reshape(16,13).any(axis=1))
    B=np.zeros((len(inj_active),16))
    for k,i in enumerate(inj_active):
        a,b=inj[i]
        B[k,a-1]+=1
        B[k,b-1]-=1
    return int(np.linalg.matrix_rank(B)) if len(B) else 0


def group_actions(inj,meas):
    """Find D16 channel permutations preserving the binary physical protocol."""
    pair_map={}
    for i in range(16):
        key=frozenset(inj[i].tolist())
        hard(key not in pair_map,'Duplicated injection pair')
        pair_map[key]=i
    perms=[]
    for reflection in (False,True):
        for r in range(16):
            def trans(x):
                return ((-(x-1) if reflection else (x-1)) + r)%16+1
            idx=np.empty(208,dtype=int)
            possible=True
            for i in range(16):
                t=frozenset(trans(e) for e in inj[i])
                if t not in pair_map:
                    possible=False;break
                ii=pair_map[t]
                for j in range(13):
                    target=frozenset(trans(e) for e in meas[i,j])
                    jj=next((z for z in range(13) if frozenset(meas[ii,z])==target),None)
                    if jj is None:
                        possible=False;break
                    idx[i*13+j]=ii*13+jj
                if not possible:break
            if possible:
                hard(len(set(idx.tolist()))==208,'Symmetry mapping not bijective')
                perms.append(dict(reflection=reflection,rotation=r,indices=idx))
    hard(sum(not x['reflection'] for x in perms)==16,'Not all 16 rotations valid')
    return perms


def battery(inj,meas):
    rows=raw_masks();unique=collections.OrderedDict();raw=[]
    for family,k,r,off in rows:
        mask,ninj=make_mask(off,inj,meas)
        digest=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
        rec={'family':family,'k':k,'rotation':r,'E_off':list(off),'mask_hash':digest,
             'N_valid':int(mask.sum()),'N_inj':ninj}
        if digest not in unique:
            gap,runs=angular_features(off)
            unique[digest]=dict(mask_id=f'M16_{len(unique):04d}',**rec,max_gap=gap,
                                lost_runs=runs,inj_rank=injrank(mask,inj),
                                training_family=family in ('C','R'),
                                aliases=[],mask=mask)
        unique[digest]['aliases'].append(dict(family=family,k=k,rotation=r))
        raw.append(dict(**rec,canonical_mask_id=unique[digest]['mask_id']))
    info=list(unique.values())
    hard(sum(q['k']==0 for q in info)==1,'Must have exactly one full mask')
    perms=group_actions(inj,meas)
    # Verify every symmetry transforms channel masks consistently with
    # electrode transformations, then compute orbit by transformed hash.
    hashes={q['mask_hash'] for q in info}
    for q in info:
        orbit=set()
        for p in perms:
            transformed=np.empty_like(q['mask'])
            transformed[p['indices']]=q['mask']
            off=tuple((((-(e-1) if p['reflection'] else e-1)+p['rotation'])%16)+1
                      for e in q['E_off'])
            independent=make_mask(off,inj,meas)[0]
            hard(np.array_equal(transformed,independent),'Mask symmetry inconsistency')
            orbit.add(hashlib.sha256(independent.tobytes()).hexdigest())
        q['orbit_id']=min(orbit)
        q['orbit_size_in_battery']=sum(k in hashes for k in orbit)
    print(f'X1_BATTERY_RAW={len(raw)} UNIQUE={len(info)} ROTATIONS=16 REFLECTIONS={sum(p["reflection"] for p in perms)}',flush=True)
    return raw,info,perms


def read_jacobian():
    p=RUN/'J16.mat'
    with h5py.File(safe(p),'r') as f:
        J=np.asarray(f['J16']).T.astype(np.float64)
        areas=np.asarray(f['element_areas']).reshape(-1).astype(np.float64)
        elems=np.asarray(f['elements']).T.astype(int)
        nodes=np.asarray(f['nodes']).T.astype(np.float64)
    hard(J.shape[0]==208 and J.shape[1]==len(areas),'J16 shape mismatch')
    hard(elems.shape==(len(areas),3) and nodes.shape[1]==2,'Mesh geometry mismatch')
    hard(np.isfinite(J).all() and np.all(areas>0),'Invalid Jacobian or areas')
    return J,areas,elems,nodes


def make_prior(areas,elems):
    """Fixed area-weighted Gaussian/Laplacian surrogate for SMPrior.

    Unlike KTC's Mesh_sparse SMPrior, EIDORS uses an element conductivity
    parameterization. This is a preregistered-style adaptation, not an
    identical covariance matrix: P=L.T@L with spatial edge smoothing,
    sigma0 = 1 and sigma_prior = 0.05, length in unit-radius coordinates.
    """
    n=len(areas)
    edges=set()
    neighboring=collections.defaultdict(list)
    for i,tri in enumerate(elems):
        for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[0],tri[2])):
            neighboring[tuple(sorted((int(a),int(b))))].append(i)
    for ids in neighboring.values():
        if len(ids)==2 and ids[0]!=ids[1]:edges.add(tuple(sorted(ids)))
    hard(len(edges)>=n//2,'Unexpected element adjacency topology')
    ia=np.fromiter((x for x,y in edges),dtype=int)
    ib=np.fromiter((y for x,y in edges),dtype=int)
    rows=np.concatenate([ia,ib,ia,ib])
    cols=np.concatenate([ia,ib,ib,ia])
    vals=np.concatenate([np.ones(len(ia))*2,np.ones(len(ib))*2,
                         -np.ones(len(ia))*2,-np.ones(len(ib))*2])
    graph=coo_matrix((vals,(rows,cols)),shape=(n,n)).tocsr()
    mass=diags(areas/areas.mean(),format='csr')
    # Unit-radius analogue of 0.115 m correlation length in KTC radius 0.115 m.
    P=((mass + graph)/(0.05**2)).tocsc()
    return P,{'prior':'area-weighted graph Laplacian + diagonal mass',
              'sigma0':1.0,'prior_variance':0.05**2,
              'correlation_length_unit_disk':1.0,
              'n_neighbor_edges':len(edges),'identity_with_ktc_smprior':False}


def oed_exact(info,J,areas,elems,uref):
    """Exact (within float64) trace and logdet using Woodbury on 208 channels.

    Posterior precision Q=P+Jm.T Wm Jm. Compute one sparse P factorization.
    For each mask, use 208x208 covariance identity to avoid O(n_elem^3)
    per mask. An exact trace(P^-1) is accumulated by blocked sparse solves.
    """
    P,prior_metadata=make_prior(areas,elems)
    lu=splu(P)
    n=P.shape[0]
    baseline_trace=0.0
    for start in range(0,n,64):
        stop=min(start+64,n)
        E=np.zeros((n,stop-start))
        E[np.arange(start,stop),np.arange(stop-start)]=1
        ans=lu.solve(E)
        baseline_trace+=float(ans[np.arange(start,stop),np.arange(stop-start)].sum())
        if start%512==0:
            print(f'X1_OED_PRIOR_TRACE={stop}/{n}',flush=True)
    hard(baseline_trace>0 and np.isfinite(baseline_trace),'Invalid prior trace')
    maxref=float(np.max(np.abs(uref)))
    hard(maxref>0,'Uref zero')
    variance=((.05/100*np.abs(uref))**2+(.01/100*maxref)**2)
    hard((variance>0).all() and len(variance)==208,'Noise variance invalid')
    jw=J/np.sqrt(variance)[:,None]
    PinvJ=lu.solve(jw.T)
    G=jw@PinvJ
    G=(G+G.T)/2
    K=PinvJ.T@PinvJ
    K=(K+K.T)/2
    def metrics(mask):
        ii=np.flatnonzero(mask)
        if len(ii)==0:
            return baseline_trace, 0.0
        A=np.eye(len(ii))+G[np.ix_(ii,ii)]
        cf=cho_factor(A,lower=True,check_finite=False)
        logdet=float(2*np.log(np.diag(cf[0])).sum())
        delta=float(np.trace(cho_solve(cf,K[np.ix_(ii,ii)],check_finite=False)))
        trace=baseline_trace-delta
        hard(trace>0 and np.isfinite(trace) and np.isfinite(logdet),
             'Nonpositive posterior trace or logdet')
        return trace,logdet
    full=next(x for x in info if x['k']==0)
    t_full,log_full=metrics(full['mask'])
    rows=[]
    for j,q in enumerate(info,1):
        t,d=metrics(q['mask'])
        oedA=t/t_full
        oedD=log_full-d
        hard(oedA>=1-1e-6 and oedD>=-1e-6,'OED monotonicity violated')
        rows.append(dict(mask_id=q['mask_id'],family=q['family'],k=q['k'],
                         N_valid=q['N_valid'],N_inj=q['N_inj'],
                         max_gap=q['max_gap'],lost_runs=q['lost_runs'],
                         inj_rank=q['inj_rank'],OED_A=oedA,OED_D=oedD,
                         log_OED_A=math.log(oedA),orbit_id=q['orbit_id'],
                         orbit_size_in_battery=q['orbit_size_in_battery']))
        if j%25==0 or j==len(info):
            print(f'X1_OED_PROGRESS={j}/{len(info)}',flush=True)
    hard(abs(rows[0]['OED_A']-1)<1e-9 and abs(rows[0]['OED_D'])<1e-9,
         'OED full baseline mismatch')
    prior_metadata['noise_relative_percent']=.05
    prior_metadata['noise_max_percent']=.01
    prior_metadata['posterior_method']='exact Woodbury trace and logdet'
    prior_metadata['posterior_precision']='J.T Gamma_n^-1 J + L.T L'
    prior_metadata['trace_prior_covariance']=baseline_trace
    prior_metadata['trace_full_posterior']=t_full
    return rows,prior_metadata


def get_object_counts(f, chunk_name):
    """Recover each sample's actual number of generated objects from params.

    The frozen R4 MAT v7.3 chunks omitted ``object_counts`` but retained
    ``params`` (one MATLAB struct array per sample). MATLAB's HDF5 storage of
    a character-valued struct field, e.g. ``kind='rectangle'``, can contain
    many UTF-16 code units for ONE object. Thus ``kind.size`` is not an
    object count and must not be compared with ``class_id.size``. Instead,
    count and validate the numeric ``class_id`` entries in each struct array.
    This never modifies the chunk and never estimates counts from GT images.
    """
    if 'object_counts' in f:
        nobj = np.asarray(f['object_counts']).reshape(-1).astype(np.int64)
        hard(nobj.shape == (1000,) and np.isin(nobj, (1, 2, 3, 4)).all(),
             'Invalid explicit object_counts in ' + chunk_name)
        return nobj

    hard('params' in f, 'Chunk lacks object_counts and params: ' + chunk_name)
    cells = f['params']
    hard(isinstance(cells, h5py.Dataset) and cells.size == 1000,
         'params cell count != 1000: ' + chunk_name)
    hard(h5py.check_dtype(ref=cells.dtype) is not None,
         'params cell does not hold HDF5 object references: ' + chunk_name)

    result = np.empty(1000, dtype=np.int64)
    for i, ref in enumerate(np.asarray(cells).reshape(-1, order='F')):
        where = f'{chunk_name}, sample {i+1}'
        hard(bool(ref), 'Null params reference: ' + where)
        shape_struct = f[ref]
        hard(isinstance(shape_struct, h5py.Group) and
             'class_id' in shape_struct and 'kind' in shape_struct,
             'params cell is not a shape-struct group: ' + where)
        field = shape_struct['class_id']
        kind = shape_struct['kind']
        hard(isinstance(field, h5py.Dataset) and
             isinstance(kind, h5py.Dataset) and kind.size > 0,
             'Shape struct fields invalid: ' + where)

        # MATLAB v7.3 can store fields inline or as one HDF5 reference per
        # struct-array member. A single string field may occupy N characters.
        values = np.asarray(field).reshape(-1, order='F')
        if h5py.check_dtype(ref=field.dtype) is not None:
            classes = []
            for j, value_ref in enumerate(values):
                hard(bool(value_ref),
                     f'Null class_id reference: {where}, object {j+1}')
                obj = f[value_ref]
                hard(isinstance(obj, h5py.Dataset) and obj.size == 1,
                     f'Non-scalar class_id object: {where}, object {j+1}')
                classes.append(float(np.asarray(obj).reshape(-1)[0]))
            classes = np.asarray(classes, dtype=np.float64)
        else:
            hard(np.issubdtype(values.dtype, np.number),
                 f'Non-numeric class_id field: {where}, dtype={values.dtype}')
            classes = values.astype(np.float64)

        n = int(classes.size)
        hard(n in (1, 2, 3, 4),
             f'Invalid object count: {where}, class_id.shape={field.shape}, '
             f'kind.shape={kind.shape}')
        hard(np.isfinite(classes).all() and np.isin(classes, (1.0, 2.0)).all(),
             f'Invalid object class IDs: {where}, values={classes.tolist()}')
        result[i] = n
    return result


def qa_sim(manifest,uref,inputs):
    counts=collections.Counter(); class_counts=collections.Counter()
    norms={'train':[],'val':[],'test':[]}
    duplicates=set();n_dupes=0
    denom=np.maximum(np.abs(uref),.05*np.max(np.abs(uref)))
    expected_id=1
    for ci in range(52):
        entry=manifest[ci]
        path=safe(SIM/entry['file'])
        hard(sha(path)==entry['sha256'],'Chunk SHA mismatch: '+entry['file'])
        with h5py.File(path,'r') as f:
            for field in ('id','seed','U','gt64','gt256','params'):
                hard(field in f, f'Missing {field} in {entry["file"]}')
            # MATLAB -v7.3 data appear in HDF5 sample-first order. Both
            # chunk_000 and chunk_051 were independently inspected before R3.
            hard(f['U'].shape==(1000,208) and
                 f['gt64'].shape==(1000,64,64) and
                 f['gt256'].shape==(1000,256,256),
                 f'Raw HDF5 shape invalid: {entry["file"]}')
            hard(f['U'].dtype==np.dtype('float32') and
                 f['gt64'].dtype==np.dtype('uint8') and
                 f['gt256'].dtype==np.dtype('uint8'),
                 f'Raw HDF5 dtype invalid: {entry["file"]}')
            ids=np.asarray(f['id']).reshape(-1).astype(int)
            seed=np.asarray(f['seed']).reshape(-1).astype(int)
            U=np.asarray(f['U'],dtype=np.float64)
            gt64=np.asarray(f['gt64'])  # MATLAB H5 stored (1000,64,64)
            gt256_shape=f['gt256'].shape
            nobj=get_object_counts(f,entry['file'])
        hard(U.shape==(1000,208) and gt64.shape==(1000,64,64) and
             gt256_shape==(1000,256,256),'Simulation chunk shapes invalid')
        hard(np.array_equal(ids,np.arange(expected_id,expected_id+1000)) and
             np.array_equal(seed,200000+ids),'Simulation sample ids/seeds invalid')
        hard(np.all(np.isfinite(U)) and np.isin(gt64,[0,1,2]).all(),
             'Nonfinite U / GT classes')
        for i in range(1000):
            label='train' if ids[i]<=50000 else ('val' if ids[i]<=51000 else 'test')
            counts[(label,int(nobj[i]))]+=1
            class_counts[(label,0)]+=int((gt64[i]==0).sum())
            class_counts[(label,1)]+=int((gt64[i]==1).sum())
            class_counts[(label,2)]+=int((gt64[i]==2).sum())
            digest=hashlib.blake2b(np.ascontiguousarray(U[i]).tobytes(),digest_size=16).digest()
            n_dupes+=digest in duplicates
            duplicates.add(digest)
        inputs[f'02_data_sim/SIM_16EL_V1/{entry["file"]}']=entry['sha256']
        vals=np.linalg.norm((U-uref[None,:])/denom[None,:],axis=1)
        if expected_id<=50000: key='train'
        elif expected_id<=51000: key='val'
        else:key='test'
        norms[key].extend(vals.tolist())
        expected_id+=1000
        print(f'X1_QA_SIM_PROGRESS={ci+1}/52',flush=True)
    hard(expected_id==52001 and sum(counts.values())==52000,'SIM QA total invalid')
    hard(n_dupes==0,f'Duplicate simulated voltage samples: {n_dupes}')
    rows=[]
    for split in ('train','val','test'):
        total=sum(counts[(split,k)] for k in range(1,5))
        hard(total=={'train':50000,'val':1000,'test':1000}[split],f'{split} size mismatch')
        row={'split':split,'samples':total,
             'norm_mean':float(np.mean(norms[split])),
             'norm_median':float(np.median(norms[split])),
             'norm_q05':float(np.quantile(norms[split],.05)),
             'norm_q95':float(np.quantile(norms[split],.95))}
        row.update({f'objects_{k}':counts[(split,k)] for k in range(1,5)})
        row.update({f'class_{c}_fraction':class_counts[(split,c)]/(total*64*64) for c in (0,1,2)})
        rows.append(row)
    return rows,n_dupes


def qa_real(uref,inputs):
    # REAL01 has difference-only voltage; use simulated homogeneous Uref as
    # an unmatched denominator and label this explicitly as a proxy.
    d01=loadmat(safe(RUN/'real01_diff_22.mat'),variable_names=['V_diff_22'])['V_diff_22']
    hard(d01.shape==(208,22),'REAL01 partial diff invalid')
    den_sim=np.maximum(np.abs(uref),.05*np.max(np.abs(uref)))
    n01=np.linalg.norm(d01.T/den_sim[None,:],axis=1)
    n02=[]
    for case in range(1,80):
        p=safe(REAL02/f'eit_real_{case:02d}.mat')
        d=loadmat(p,variable_names=['vh_clean','vi_clean'])
        vh=np.asarray(d['vh_clean']).reshape(-1)
        vi=np.asarray(d['vi_clean']).reshape(-1)
        den=np.maximum(np.abs(vh),.05*np.max(np.abs(vh)))
        hard(vh.shape==(208,) and vi.shape==(208,) and np.all(den>0),
             'REAL02 normalized voltage invalid')
        n02.append(float(np.linalg.norm((vi-vh)/den)))
    return [dict(dataset='REAL01',n=22,mean=float(n01.mean()),median=float(np.median(n01)),
                 q05=float(np.quantile(n01,.05)),q95=float(np.quantile(n01,.95)),
                 normalization='unmatched SIM homogeneous Uref proxy; not calibrated'),
            dict(dataset='REAL02',n=79,mean=float(np.mean(n02)),median=float(np.median(n02)),
                 q05=float(np.quantile(n02,.05)),q95=float(np.quantile(n02,.95)),
                 normalization='matched per-case vh_clean')]


# Five artifacts created before the original QA failure.  An installer
# commits their hashes in an amendment before replacing the evaluator.
STAGE_C_FROZEN = (
    'mask_battery_16.json', 'masks16.npz', 'symmetry16.json',
    'oed16.csv', 'oed_prior_spec.json',
)
STAGE_C_AMEND = 'stage_c_recovery_2.json'
STAGE_C_AMEND_R3 = 'stage_c_recovery_3.json'
STAGE_C_ORIGINAL_SHA = '078766ecc142734d22114e077756de3b8f7b4ad9ba758e16b685081557462fee'
STAGE_C_R2_SHA = '87d191086be70e09498374f88746f2af52ba360efa255d79b8812653af231ab4'
STAGE_C_R2_AMEND_SHA = 'be6a2b689bb73303278c63c84062f1709555e7fd5d28eed206411b50f69bde9e'
STAGE_C_AUDIT_SHA = '2b9074e9165572c4212235382c8bfb6df02c781b36d047454e128c8cd84926b2'
STAGE_C_SIM_SHA = 'f6803bdf932334bcaea9e4493a2a3e0536c7c1df685894a532f1e7a786657a56'
STAGE_C_MANIFEST_SHA = '7fa51d3ef2b29b7dbdd9f3aeaadbd4a0f48165cb1ff3c410ceb6cc665192c9d3'
STAGE_C_SPLIT_SHA = 'a801149f918377472bcd3579db328a4a2b7d4e05af8841f41e3eed1a8a4a2d4b'


def verify_recovery_state():
    present = [(RUN / n).is_file() for n in STAGE_C_FROZEN]
    hard(all(present), 'R3 requires all five frozen Stage C outputs')
    a = RUN / STAGE_C_AMEND
    hard(a.is_file(), 'Recovery amendment missing for existing Stage C outputs')
    hard(sha(a)==STAGE_C_R2_AMEND_SHA, 'R2 recovery amendment SHA256 changed')
    rec = json.loads(a.read_text(encoding='utf-8'))
    hard(rec.get('status') == 'RECOVERY_LOCKED' and
         rec.get('previous_script_sha256') == STAGE_C_ORIGINAL_SHA and
         rec.get('patched_script_sha256') == STAGE_C_R2_SHA and
         set(rec.get('frozen_output_sha256', {})) == set(STAGE_C_FROZEN),
         'Invalid Stage C recovery amendment')
    for name, expected in rec['frozen_output_sha256'].items():
        hard(sha(RUN / name) == expected, 'Stage C output changed: ' + name)
    amendment_path = RUN / STAGE_C_AMEND_R3
    hard(amendment_path.is_file(), 'R3 installer amendment missing')
    amendment = json.loads(amendment_path.read_text(encoding='utf-8'))
    hard(amendment.get('status')=='RECOVERY_LOCKED_R3' and
         amendment.get('reason')=='Correct redundant U transpose in sample-first MATLAB v7.3 HDF5' and
         amendment.get('previous_script_sha256')==STAGE_C_R2_SHA and
         amendment.get('patched_script_sha256')==sha(Path(__file__)) and
         amendment.get('previous_amendment_sha256')==STAGE_C_R2_AMEND_SHA and
         amendment.get('frozen_output_sha256')==rec['frozen_output_sha256'] and
         amendment.get('upstream_audit_stage_sha256')==STAGE_C_AUDIT_SHA and
         amendment.get('upstream_simulation_stage_sha256')==STAGE_C_SIM_SHA and
         amendment.get('sim_manifest_sha256')==STAGE_C_MANIFEST_SHA and
         amendment.get('sim_split_sha256')==STAGE_C_SPLIT_SHA and
         amendment.get('r2_backup')=='03_scripts/20c_x1_masks_oed_R2_backup.py' and
         amendment.get('r2_backup_sha256')==STAGE_C_R2_SHA and
         amendment.get('no_oed_recomputation') is True and
         amendment.get('no_simulation_or_real_data_modified') is True,
         'Invalid R3 recovery amendment')
    hard(sha(ROOT/'03_scripts/20c_x1_masks_oed_R2_backup.py')==STAGE_C_R2_SHA,
         'R2 script backup missing or changed')
    hard(sha(RUN/'audit_stage.json')==STAGE_C_AUDIT_SHA and
         sha(RUN/'simulation_stage.json')==STAGE_C_SIM_SHA and
         sha(SIM/'manifest.csv')==STAGE_C_MANIFEST_SHA and
         sha(SIM/'split.csv')==STAGE_C_SPLIT_SHA,
         'R3 upstream lock SHA256 conflict')
    print('X1_STAGE_C_RECOVERY_LOCK_PASS', flush=True)
    print('X1_R3_AMENDMENT_SHA256='+sha(amendment_path),flush=True)
    return True


def recover_frozen_masks_and_oed(info, raw, perms):
    b = json.loads((RUN / 'mask_battery_16.json').read_text('utf-8'))
    hard(b.get('status') == 'FROZEN' and b.get('seed') == SEED and
         b.get('n_raw') == len(raw) and b.get('n_unique') == len(info),
         'Existing battery metadata incorrect')
    expected_info = [{k: v for k, v in q.items() if k != 'mask'} for q in info]
    hard(b.get('unique_masks') == expected_info and
         b.get('raw_to_canonical') == raw,
         'Frozen battery differs from regeneration')
    with np.load(RUN / 'masks16.npz', allow_pickle=False) as z:
        hard(set(z.files) == {'masks', 'ids', 'k'}, 'Frozen masks npz keys')
        hard(np.array_equal(z['masks'],np.stack([q['mask'] for q in info]).astype('uint8')) and
             np.array_equal(z['ids'],np.array([q['mask_id'] for q in info],dtype='U16')) and
             np.array_equal(z['k'],np.array([q['k'] for q in info],dtype='uint8')),
             'Frozen masks npz content mismatch')
    symmetry = json.loads((RUN/'symmetry16.json').read_text('utf-8'))
    hard(symmetry.get('n_rotations') == sum(not p['reflection'] for p in perms) and
         symmetry.get('n_reflections') == sum(p['reflection'] for p in perms) and
         symmetry.get('orbits') == {q['mask_id']:q['orbit_id'] for q in info},
         'Frozen mask symmetries differ')
    with (RUN / 'oed16.csv').open('r',newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    hard(len(rows)==len(info)==203,'Frozen OED row count incorrect')
    oed=[]
    for rec,q in zip(rows,info):
        for field in ('mask_id','family','orbit_id'):
            hard(str(rec[field]) == str(q[field]),
                 f'Frozen OED mask identity mismatch: {field}')
        for field in ('k','N_valid','N_inj','max_gap','lost_runs','inj_rank',
                      'orbit_size_in_battery'):
            hard(int(rec[field]) == int(q[field]),
                 f'Frozen OED physical field mismatch: {field}')
        for field in ('OED_A','OED_D','log_OED_A'):
            hard(math.isfinite(float(rec[field])), 'Frozen OED nonfinite: '+field)
        hard(float(rec['OED_A']) >= 1-1e-6 and float(rec['OED_D'])>=-1e-6,
             'Frozen OED outside full precision baseline')
        hard(abs(float(rec['log_OED_A'])-math.log(float(rec['OED_A'])))<1e-8,
             'Frozen OED log_A discrepancy')
        values={k:float(v) if k in ('OED_A','OED_D','log_OED_A') else
                   int(v) if k in ('k','N_valid','N_inj','max_gap','lost_runs',
                                  'inj_rank','orbit_size_in_battery') else v
                for k,v in rec.items()}
        oed.append(values)
    for r in oed:
        if r['k']==0:
            hard(abs(r['OED_A']-1)<1e-9 and abs(r['OED_D'])<1e-9,
                 'Frozen OED full-data reference mismatch')
    prior=json.loads((RUN/'oed_prior_spec.json').read_text('utf-8'))
    hard(prior.get('identity_with_ktc_smprior') is False and
         prior.get('posterior_method')=='exact Woodbury trace and logdet',
         'Frozen OED prior metadata invalid')
    for name in STAGE_C_FROZEN:
        print(f'X1_RECOVERED_SHA256_PASS={name}:{sha(RUN/name)}',flush=True)
    print('X1_OED_RECOVERED=203/203',flush=True)
    return oed,prior


def main():
    hard(Path(__file__).resolve()==ROOT/'03_scripts/20c_x1_masks_oed.py',
         'Install script at designated repository path')
    hard(RUN.is_dir() and not (RUN/'provenance.json').exists() and
         not REPORT.exists() and not EXEC_REPORT.exists() and
         all(not (RUN/n).exists() for n in (
             'dataset_qa.csv','real_norm_qa.csv','mask_family_k_counts.csv')),
         'X1/C already exists/completed or X1/A absent')
    recovered=verify_recovery_state()
    hard(recovered,'R3 refuses to regenerate masks or OED')
    for name in ('audit_stage.json','simulation_stage.json','registration.json','protocol16.mat',
                 'J16.mat','Uref16.mat','contact_library_16.mat'):
        hard((RUN/name).is_file(),'Required X1 stage missing: '+name)
    audit=json.loads((RUN/'audit_stage.json').read_text())
    stage=json.loads((RUN/'simulation_stage.json').read_text())
    hard(audit['status']=='AUDIT_COMPLETE' and stage['status']=='SIM_COMPLETE',
         'Upstream stages incomplete')
    inputs={'03_scripts/20c_x1_masks_oed.py':sha(Path(__file__))}
    if recovered:
        inputs['04_runs/EAG_X1/'+STAGE_C_AMEND]=sha(RUN/STAGE_C_AMEND)
        inputs['04_runs/EAG_X1/'+STAGE_C_AMEND_R3]=sha(RUN/STAGE_C_AMEND_R3)
        inputs['03_scripts/20c_x1_masks_oed_R2_backup.py']=sha(
            ROOT/'03_scripts/20c_x1_masks_oed_R2_backup.py')
        original=ROOT/'03_scripts/20c_x1_masks_oed_R0_backup.py'
        hard(original.is_file() and sha(original)==STAGE_C_ORIGINAL_SHA,
             'Original Stage C script backup missing or changed')
        inputs['03_scripts/20c_x1_masks_oed_R0_backup.py']=sha(original)
    # Recheck all real inputs audited before registration; reject post-audit edits.
    for rel,digest in audit['input_sha256'].items():
        path=safe(ROOT/rel)
        hard(path.is_file() and sha(path)==digest, 'Stage A source changed: '+rel)
        inputs[rel]=digest
    for name,digest in audit['output_sha256'].items():
        path=RUN/name
        hard(sha(path)==digest, 'Stage A output changed: '+name)
        inputs[f'04_runs/EAG_X1/{name}']=digest
    for name in ('audit_stage.json','simulation_stage.json','registration.json','protocol16.mat',
                 'J16.mat','Uref16.mat','contact_library_16.mat','matlab_script_lock.json'):
        inputs[f'04_runs/EAG_X1/{name}']=sha(RUN/name)
    for f in ('manifest.csv','split.csv'):
        inputs[f'02_data_sim/SIM_16EL_V1/{f}']=sha(SIM/f)
    hard(inputs['04_runs/EAG_X1/registration.json']==stage['registration_sha256'] and
         inputs['04_runs/EAG_X1/J16.mat']==stage['jacobian_sha256'] and
         inputs['04_runs/EAG_X1/contact_library_16.mat']==stage['contact_sha256'],
         'Upstream Stage B SHA256 conflict')
    with (SIM/'manifest.csv').open(newline='',encoding='utf-8') as f:
        manifest=list(csv.DictReader(f))
    hard(len(manifest)==52 and all(row['file']==f'chunk_{i:03d}.mat' and
         int(row['n_samples'])==1000 for i,row in enumerate(manifest)),
         'Simulation manifest incomplete')
    with (SIM/'split.csv').open(newline='',encoding='utf-8') as f:
        splits=list(csv.DictReader(f))
    hard(len(splits)==52000 and all(
         int(row['id'])==i and row['split']==('train' if i<=50000 else ('val' if i<=51000 else 'test'))
         for i,row in enumerate(splits,1)), 'SIM split.csv changed/invalid')
    inj,meas,near=load_protocol()
    raw,info,perms=battery(inj,meas)
    ambiguous=sum(bool({'C','R'} & {a['family'] for a in q['aliases']}) and
                  bool({'D','P'} & {a['family'] for a in q['aliases']}) for q in info)
    hard(ambiguous==19,'Frozen seen/unseen alias-overlap count changed')
    print(f'X1_TRAIN_UNSEEN_ALIAS_OVERLAP={ambiguous}',flush=True)
    mask_bytes=np.stack([r['mask'] for r in info]).astype(np.uint8)
    hard(mask_bytes.shape==(len(info),208),'Mask matrix shape invalid')
    oed,prior_metadata=recover_frozen_masks_and_oed(info,raw,perms)
    # Read the unchanged homogeneous reference for simulation QA.
    uref=hfield(RUN/'Uref16.mat','Uref').reshape(-1)
    hard(uref.shape==(208,) and np.isfinite(uref).all(),'Uref16 invalid')
    sim_qa,dupes=qa_sim(manifest,uref,inputs)
    r2_lock=json.loads((RUN/STAGE_C_AMEND).read_text(encoding='utf-8'))
    observed_counts={str(k):sum(row[f'objects_{k}'] for row in sim_qa)
                     for k in range(1,5)}
    hard(observed_counts==r2_lock.get('object_count_distribution'),
         'X1 SIM object counts differ from locked R2 recovery metadata')
    real_qa=qa_real(uref,inputs)
    cwrite(RUN/'dataset_qa.csv',sim_qa,list(sim_qa[0]))
    cwrite(RUN/'real_norm_qa.csv',real_qa,list(real_qa[0]))
    print('X1_DATASET_QA_PASS',flush=True)
    reg=json.loads((RUN/'registration.json').read_text())
    with h5py.File(RUN/'contact_library_16.mat','r') as f:
        adj=float(np.asarray(f['fraction_adjacent_median']).reshape(-1)[0])
        other=float(np.asarray(f['fraction_other_median']).reshape(-1)[0])
    counts=collections.Counter((q['family'],q['k']) for q in info)
    summary_rows=[dict(family=f,k=k,unique_masks=counts[(f,k)]) for f in FAMILIES for k in KS]
    cwrite(RUN/'mask_family_k_counts.csv',summary_rows,list(summary_rows[0]))
    report=['# EIT_EAG X1: 16-electrode preparation','',
            '## 1. Input audit','',
            f'- REAL01: {audit["real01_cases"]} permitted cases, 01–22 only.',
            f'- REAL02: {audit["real02_cases"]} cases.',
            f'- REAL01 reference field absent in {sum(x=="none" for x in audit["real01_references"])} of 22 case files.',
            '- REAL01 voltage table was sliced to columns 1–22, not 23–35.',
            '', '## 2. Registration (test-domain GT used only for geometric registration)', '',
            '| Dataset | Dihedral T | Best minus second-best mean Dice | All 8 mean Dice |',
            '|---|---:|---:|---|']
    for d in ('REAL01','REAL02'):
        r=reg[d]
        report.append(f'| {d} | {r["T"]} | {r["margin"]:.6f} | '+
                      ', '.join(f'{x:.4f}' for x in r['mean_dice'])+' |')
    report+=['','**Registration caveat:** GT-based transform selection uses real test-domain labels. '+
             'It must be treated as a fixed alignment calibration, not as an independent test of registration.',
             '', '## 3. Simulation', '',
             '- EIDORS unit disk, 16 electrodes, adjacent drive/measurement, no_meas_current, no_rotate_meas.',
             '- 16 injections × 13 measurements = 208 channels.',
             '- 52,000 samples: 50,000 train, 1,000 validation, 1,000 test.',
             '- 52 immutable committed chunks, each 1,000 samples.',
             '- Original KTC generator shapes and conductivity ranges retained: class 1 0.025–0.125 S/m; class 2 5.0–6.0 S/m; background 0.745 S/m.',
             '- Geometric shape coordinates rescaled from radius 0.115 m to unit disk.',
             '', '| Split | N | Object count 1/2/3/4 | Class fractions 0/1/2 | Mean normalized voltage norm |',
             '|---|---:|---|---|---:|']
    for r in sim_qa:
        report.append(f'| {r["split"]} | {r["samples"]} | '+
                      '/'.join(str(r[f'objects_{i}']) for i in range(1,5))+' | '+
                      '/'.join(f'{r[f"class_{i}_fraction"]:.4f}' for i in range(3))+
                      f' | {r["norm_mean"]:.4g} |')
    report+=['',f'- Exact duplicate 208-channel voltage vectors: {dupes}.',
             '', '## 4. Contact library', '',
             '- 4,000 baseline contact perturbation response vectors.',
             f'- Median response-energy fraction near injection electrodes: {adj:.6f}.',
             f'- Median fraction on other channels: {other:.6f}.',
             '', '## 5. Physical mask battery and symmetry', '',
             f'- Raw mask entries: {len(raw)}; unique channel masks: {len(info)}.',
             f'- Protocol rotations: {sum(not q["reflection"] for q in perms)}/16.',
             f'- Protocol reflections: {sum(q["reflection"] for q in perms)}/16.',
             '- Training families C/R; D/P designated unseen. Overlaps across aliases are explicitly recorded.',
             f'- Masks with both seen-family and unseen-family aliases: {ambiguous}.',
             '- **Director gate:** canonical mask aliases overlap across seen/unseen families; '
             'X2 family assignments require a Director-approved disjoint definition. '
             'This is a geometry/split-definition issue, not evidence of model performance.',
             '', '| Family | '+ ' | '.join(f'k={k}' for k in KS)+' |',
             '|---|'+'---:|'*len(list(KS))]
    for fam in FAMILIES:
        report.append('| '+fam+' | '+' | '.join(str(counts[(fam,k)]) for k in KS)+' |')
    report+=['','## 6. OED', '',
             '- Posterior: Γpost = (Jᵀ Γn⁻¹ J + LᵀL)⁻¹.',
             '- Adapted area-weighted element graph-Laplacian prior; NOT identical to the KTC node-based SMPrior.',
             '- Noise variance: (0.05% |Uref|)² + (0.01% max|Uref|)².',
             '- OED_A = tr(Γpost,mask)/tr(Γpost,full).',
             '- OED_D = log det(Qfull) − log det(Qmask).',
             '- Exact Woodbury evaluation, sparse prior factorization; full OED table in oed16.csv.',
             '', '| k | Mean OED_A | Mean OED_D | N unique masks |',
             '|---:|---:|---:|---:|']
    for k in KS:
        vals=[r for r in oed if r['k']==k]
        report.append(f'| {k} | {np.mean([r["OED_A"] for r in vals]):.6g} | '+
                      f'{np.mean([r["OED_D"] for r in vals]):.6g} | {len(vals)} |')
    report+=['','## 7. Real-data normalized voltage descriptive QA', '',
             '| Dataset | N | Median norm | Q05 | Q95 | Denominator |',
             '|---|---:|---:|---:|---:|---|']
    for r in real_qa:
        report.append(f'| {r["dataset"]} | {r["n"]} | {r["median"]:.5g} | '+
                      f'{r["q05"]:.5g} | {r["q95"]:.5g} | {r["normalization"]} |')
    report+=['','REAL01 and REAL02 norms are not directly comparable because REAL01 lacks an independently verified homogeneous reference.',
             '', '## 8. Integrity and scope', '',
             f'- MATLAB Stage B SHA256: `{sha(RUN/"simulation_stage.json")}`.',
             f'- Python Stage A SHA256: `{sha(RUN/"audit_stage.json")}`.',
             '- Full input/output SHA256 recorded in provenance.json.',
             f'- R3 recovery amendment SHA256: `{sha(RUN/STAGE_C_AMEND_R3)}`.',
             '- R3 corrected one erroneous U transpose; no original simulation chunk was modified.',
             '- The five frozen mask/OED artefacts were verified and reused unchanged.',
             '- No model training or evaluation was performed.',
             '- REAL01 cases 23–35 were never loaded.',
             '', 'No model trained; REAL01 cases 23–35 not loaded; Director decides.','']
    atomic(REPORT,'\n'.join(report).encode())
    director_report=[
        '# EIT_EAG Phase X1: Final Executor Report', '',
        '**Status:** X1 data preparation QA PASS; scientific release decision reserved for Director.',
        '', '## Objective', '',
        'Audit the 16-electrode AD/AD, 208-channel domain and its frozen '
        'physical mask/OED preparation before any neural-network training.',
        '', '## Method and recovery provenance', '',
        '- Phase X1-A independently audited 22 permitted REAL01 cases and 79 REAL02 cases.',
        '- Phase X1-B generated 52,000 samples using the frozen MATLAB R4 forward model.',
        '- X1-C R3 reads MAT v7.3 simulation U arrays directly in HDF5 '
        'sample-first order (1000, 208); R2 incorrectly transposed these arrays.',
        '- Five pre-existing mask/OED files were SHA256-verified and reused; '
        'no OED or FEM recomputation occurred.',
        f'- Prior R2 script SHA256: `{STAGE_C_R2_SHA}`.',
        f'- R3 script SHA256: `{sha(Path(__file__))}`.',
        f'- R2 recovery lock SHA256: `{STAGE_C_R2_AMEND_SHA}`.',
        f'- R3 recovery amendment SHA256: `{sha(RUN/STAGE_C_AMEND_R3)}`.',
        f'- Stage A metadata SHA256: `{STAGE_C_AUDIT_SHA}`.',
        f'- Stage B metadata SHA256: `{STAGE_C_SIM_SHA}`.',
        '', '## Verified simulation QA results', '',
        '| Split | N | Objects 1 | Objects 2 | Objects 3 | Objects 4 | '
        'Norm mean | Norm median | Norm Q05 | Norm Q95 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in sim_qa:
        director_report.append(
            f'| {r["split"]} | {r["samples"]} | '
            + ' | '.join(str(r[f'objects_{k}']) for k in range(1,5))
            + f' | {r["norm_mean"]:.6g} | {r["norm_median"]:.6g} | '
              f'{r["norm_q05"]:.6g} | {r["norm_q95"]:.6g} |'
        )
    director_report += [
        '', f'- Exact duplicate simulated voltage vectors: **{dupes}**.',
        '- Voltage vectors are finite, IDs and seeds are ordered, '
        'and 64×64 ground-truth labels belong to {0, 1, 2}.',
        '- Each of the 52 immutable simulation chunks matched its recorded SHA256.',
        '', '## Real-data descriptive QA', '',
        '| Dataset | N | Mean norm | Median norm | Q05 | Q95 | Normalization |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for r in real_qa:
        director_report.append(
            f'| {r["dataset"]} | {r["n"]} | {r["mean"]:.6g} | '
            f'{r["median"]:.6g} | {r["q05"]:.6g} | {r["q95"]:.6g} | '
            f'{r["normalization"]} |'
        )
    director_report += [
        '', 'The REAL01 norm uses an unmatched simulated homogeneous voltage '
        'reference and is a proxy, not a calibrated cross-domain measure. '
        'REAL02 uses matched per-case references. Do not interpret these '
        'descriptive values as model generalization performance.',
        '', '## Mask/OED and unresolved scientific gate', '',
        f'- Physical mask battery: {len(raw)} raw entries, {len(info)} unique masks.',
        f'- Protocol symmetry: {sum(not x["reflection"] for x in perms)} rotations '
        f'and {sum(x["reflection"] for x in perms)} reflections.',
        f'- Frozen OED descriptors verified: {len(oed)}/{len(info)}.',
        f'- Canonical masks with both seen (C/R) and unseen (D/P) aliases: '
        f'**{ambiguous}**.',
        '- The 19 alias overlaps require Director approval of a disjoint '
        'seen/unseen assignment before X2. They do not constitute a measured '
        'generalization result.',
        '', '## Scope and decision requested', '',
        '- No neural network was trained or evaluated.',
        '- REAL01 cases 23–35 and all EvaluationData paths remained excluded.',
        '- X1-A, X1-B, original simulation files, masks, OED, and locks '
        'were not modified.',
        '- Request: Director reviews the X1 preparation QA and resolves '
        'the family-alias overlap before authorizing any X2 activity.',
        '', '**Executor recommendation:** HOLD X2 pending explicit Director approval.',
        '', f'Full methods and QA tables: `05_reports/{REPORT.name}`.', ''
    ]
    atomic(EXEC_REPORT,'\n'.join(director_report).encode())
    output={p.name:sha(p) for p in RUN.iterdir() if p.is_file() and p.name!='provenance.json'}
    provenance={'status':'COMPLETE','created_utc':datetime.now(timezone.utc).isoformat(),
                'script':'03_scripts/20c_x1_masks_oed.py','input_sha256':inputs,
                'output_sha256':output,'report_sha256':sha(REPORT),
                'executor_report_sha256':sha(EXEC_REPORT),
                'recovery_amendment_r3_sha256':sha(RUN/STAGE_C_AMEND_R3),
                'n_sim_samples':52000,'n_masks_unique':len(info),
                'training_performed':False,'real01_cases_23_35_loaded':False,
                'sealed_evaluation_accessed':False}
    jwrite(RUN/'provenance.json',provenance)
    print('X1_REPORT_SHA256='+sha(REPORT),flush=True)
    print('X1_EXECUTOR_REPORT_SHA256='+sha(EXEC_REPORT),flush=True)
    print('X1_PROVENANCE_SHA256='+sha(RUN/'provenance.json'),flush=True)
    print('X1_EXECUTION_COMPLETE',flush=True)

if __name__=='__main__':
    main()
