#!/usr/bin/env python3
"""REV3-A3c matched-linearization K-versus-R OED_D protocol comparison.

Read-only inputs and frozen runs; new run: EAG_REV3_A3_protocol_matched.
"""
# Assumption: REV1 E10 S0745 uses sigma=0.745 S/m ONLY in Jacobian(sigma,z); SMPrior receives a 1.000 S/m vector in BOTH S0745/S1000, with contact z=1e-6 and fixed original reference noise.
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import tempfile
import types
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.linalg import cholesky as scipy_cholesky

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = '03_scripts/44_rev3_protocol_matched.py'
RUN_NAME = 'EAG_REV3_A3_protocol_matched'
OUT = ROOT / '04_runs' / RUN_NAME
VENDOR = ROOT / '03_scripts/ktc_vendor'
DEVREF = '01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/ref.mat'
REV1_SINGLE = '04_runs/EAG_REV_A_oed/e10_single.csv'
REV1_PAIR = '04_runs/EAG_REV_A_oed/e10_pair.csv'
A3_LOSSES = '04_runs/EAG_REV3_A3_protocol/protocol_losses.csv'
A3_PROVENANCE = '04_runs/EAG_REV3_A3_protocol/provenance.json'
REV1_PROVENANCE = '04_runs/EAG_REV_A_oed/provenance.json'
ALLOW_RESUME = False
SOURCE37_SHA = '6e22319e1dc5fcddc1ea8d69a6b87858e922ecaac6e614ce074f0eedac49271a'
SOURCE27_SHA = '860d96079cb9df22d689e68d7a2d6f5cd8e38fb9645376be3c442e10a537d659'
HUBS = (1, 9, 17, 25)
GROUPS = ('injecting_single','injecting_sink','injecting_other','measuring_single','adjacent_pair')
SETTINGS = (('S0745', .745), ('S1000', 1.0))
NOISE_DESCRIPTION = '(.05/100*abs(U))**2 + (.01/100*max(abs(U)))**2'


def hard(ok, reason):
    if not bool(ok):
        raise RuntimeError('REV3_A3C_HARD_STOP: '+str(reason))


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def verified_file(rel):
    p=(ROOT/rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()),'Input path escaped project: '+rel)
    hard('evaluationdata' not in rel.lower(),'Sealed data access prohibited: '+rel)
    hard(p.is_file(),'Missing input '+rel)
    return p


def write_new(path, payload):
    path=Path(path)
    hard(path.parent == OUT and OUT.is_dir(), 'Output escaped run directory: '+str(path))
    if path.exists():
        hard(ALLOW_RESUME and digest(path)==hashlib.sha256(payload).hexdigest(),
             'Output collision or mismatched existing resume file '+str(path))
        return
    with tempfile.NamedTemporaryFile(dir=OUT,prefix=path.name+'.',delete=False) as f:
        temp=Path(f.name)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        hard(not path.exists(), 'Concurrent output '+str(path))
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(name,obj):
    write_new(OUT/name,(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8'))


def write_csv(name, rows):
    hard(len(rows)>0,'No output rows for '+name)
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_new(OUT/name,out.getvalue().encode('utf-8'))


def table_md(headers,rows):
    def cell(v):
        if v is None: return 'NA'
        if isinstance(v, (float,np.floating)):
            if not math.isfinite(float(v)): return 'NA'
            return f'{float(v):.6f}'
        return str(v).replace('|','\\|').replace('\n',' ')
    return ('| '+' | '.join(headers)+' |\n' +
            '| '+' | '.join(['---']*len(headers))+' |\n' +
            ''.join('| '+' | '.join(cell(v) for v in row)+' |\n' for row in rows))


def gpu_info():
    hard(torch.cuda.is_available(), 'CUDA GPU required for matched OED_D')
    hard(torch.cuda.get_device_properties(0).total_memory > 4*1024**3, 'GPU RAM unexpectedly small')
    print(f'REV3_A3C_DEVICE python={sys.version.split()[0]} torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}',flush=True)


def source_preflight(allow_resume):
    hard(Path(__file__).resolve()==(ROOT/SCRIPT).resolve(), 'Install script at '+SCRIPT)
    hard(not OUT.exists() or (allow_resume and not (OUT/'provenance.json').exists()),
         'Run exists or already finished; never overwrite existing runs')
    names=[
      '03_scripts/37_rev3_metric_protocol.py',
      '03_scripts/27_rev_oed.py',
      '03_scripts/ktc_vendor/Mesh_sparse.mat',
      '03_scripts/ktc_vendor/KTCFwd.py',
      '03_scripts/ktc_vendor/KTCMeshing.py',
      '03_scripts/ktc_vendor/KTCRegularization.py',
      DEVREF, REV1_SINGLE, REV1_PAIR, REV1_PROVENANCE, A3_LOSSES, A3_PROVENANCE,
    ]
    hashes={rel:digest(verified_file(rel)) for rel in names}
    hard(hashes['03_scripts/37_rev3_metric_protocol.py']==SOURCE37_SHA,
         'Frozen script 37 SHA mismatch')
    hard(hashes['03_scripts/27_rev_oed.py']==SOURCE27_SHA,
         'Frozen script 27 SHA mismatch')
    rev1prov=json.loads(verified_file(REV1_PROVENANCE).read_text('utf-8'))
    hard(rev1prov.get('script_sha256')==SOURCE27_SHA, 'REV1 run script SHA is not script 27')
    for rel in (REV1_SINGLE,REV1_PAIR):
        if Path(rel).name in rev1prov.get('output_sha256',{}):
            hard(hashes[rel]==rev1prov['output_sha256'][Path(rel).name],
                 'REV1 frozen output SHA mismatch '+rel)
    prov=json.loads(verified_file(A3_PROVENANCE).read_text('utf-8'))
    hard(prov.get('script_sha256')==SOURCE37_SHA, 'A3 run script SHA is not script 37')
    recorded=prov.get('output_sha256',{})
    if 'protocol_losses.csv' in recorded:
        hard(hashes[A3_LOSSES]==recorded['protocol_losses.csv'], 'A3 frozen losses SHA mismatch')
    old_rev1=pd.read_csv(verified_file(REV1_SINGLE))
    old_pairs=pd.read_csv(verified_file(REV1_PAIR))
    old_a3=pd.read_csv(verified_file(A3_LOSSES))
    hard(len(old_rev1)==32 and len(old_pairs)==32, 'REV1 E10 expects 32 singles and pairs')
    hard(set(('electrode','OED_D')).issubset(old_rev1.columns), 'REV1 single format changed')
    hard(set(('electrode','OED_D')).issubset(old_pairs.columns), 'REV1 pair format changed')
    hard(set(('protocol','loss_kind','identity','OED_D')).issubset(old_a3.columns), 'A3 loss format changed')
    hard(len(old_a3.loc[old_a3.protocol.eq('K')])==64, 'A3 K must have 64 electrode losses')
    reg=(ROOT/'RUN_REGISTRY.md')
    hard(reg.is_file() and '| RUN_NAME |' in reg.read_text('utf-8'), 'Missing/unknown RUN_REGISTRY')
    hard(f'| {RUN_NAME} |' not in reg.read_text('utf-8'), 'Run already registered')
    r=loadmat(verified_file(DEVREF),variable_names=['Injref','Mpat','Uelref'])
    hard(np.asarray(r['Injref']).shape==(32,76) and np.asarray(r['Mpat']).shape==(32,31)
         and np.asarray(r['Uelref']).size==2356, 'KTC reference dimensions wrong')
    print(f'REV3_A3C_INPUT_SHA256_PASS files={len(hashes)} sealed_access=False frozen_runs_read_only=True',flush=True)
    return hashes,old_rev1,old_pairs,old_a3

def vendor():
    sys.path.insert(0,str(VENDOR))
    if ('KTCcircmesh' not in sys.modules and
            importlib.util.find_spec('KTCcircmesh') is None):
        text=(VENDOR/'KTCMeshing.py').read_text(encoding='utf-8-sig')
        match=re.search(r'(?m)^\s*import KTCcircmesh\s*(?:#.*)?$',text)
        hard(match is not None,'Unexpected KTCcircmesh import')
        hard('KTCcircmesh' not in text[:match.start()]+text[match.end():],
             'KTCcircmesh is actively used')
        sys.modules['KTCcircmesh']=types.ModuleType('KTCcircmesh')
    import KTCFwd,KTCMeshing,KTCRegularization
    globals()['KTCMeshing']=KTCMeshing
    return KTCFwd,KTCMeshing,KTCRegularization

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

def protocol_R_pairs():
    # Indices 0..15 denote physical odd electrodes 1,3,...31.
    # Distances 1-4 have 16 rotations, distance 8 has 8, distance 6 has 4.
    undirected=[]
    for distance in (1,2,3,4):
        for a in range(16):undirected.append((a,(a+distance)%16))
    for a in range(8):undirected.append((a,(a+8)%16))
    for a in (0,4,8,12):undirected.append((a,(a+6)%16))
    hard(len(undirected)==76 and len(set(tuple(sorted(pair)) for pair in undirected))==76,
         'R protocol has repeated pairs or wrong count')
    deg=np.zeros(16,int)
    for a,b in undirected:deg[a]+=1;deg[b]+=1
    hard(deg.sum()==152 and deg.min()==9 and deg.max()==10,
         'R protocol participation counts incorrect (uniform=impossible)')
    return [(2*a+1,2*b+1) for a,b in undirected],deg

def signed_injection(a,b):
    x=np.zeros(32,float);x[a-1]=1;x[b-1]=-1
    return x

def protocol_gpu_ld(A):
    chol=torch.linalg.cholesky(A)
    return 2*torch.log(torch.diagonal(chol)).sum()

def group_for(loss_kind, electrode):
    if loss_kind=='injecting_single':
        return 'injecting_sink' if electrode in HUBS else 'injecting_other'
    return loss_kind


def compute_loss_groups(loss_rows):
    result=[]
    for (setting,tag), group_rows in pd.DataFrame(loss_rows).groupby(['setting','protocol'],sort=False):
        for group in GROUPS:
            if group=='injecting_sink': subset=group_rows.loc[(group_rows.loss_kind=='injecting_single') & (group_rows.electrode.isin(HUBS))]
            elif group=='injecting_other': subset=group_rows.loc[(group_rows.loss_kind=='injecting_single') & (~group_rows.electrode.isin(HUBS))]
            else:subset=group_rows.loc[group_rows.loss_kind.eq(group)]
            hard(len(subset)==(4 if group=='injecting_sink' else 12 if group=='injecting_other' else 16 if group!='adjacent_pair' else 32),
                 f'Unexpected group size {setting} {tag} {group}: {len(subset)}')
            result.append({'setting':setting,'protocol':tag,'failure_type':group,
                'n_failures':int(len(subset)),'OED_D_loss_min':float(subset.OED_D.min()),
                'OED_D_loss_max':float(subset.OED_D.max()),
                'worst_case_loss_pct_total_info':float(subset.loss_pct.max())})
    return result


def strict_reference_check(loss_rows,rev1,rev1pair,a3):
    index={(r['setting'],r['protocol'],r['loss_kind'],r['identity']):r for r in loss_rows}
    frozen=[]; maxima={}
    def compare(setting,protocol,kind,identity,elec,expected,source,rtol):
        key=(setting,protocol,kind,identity)
        hard(key in index,'Missing computed channel '+str(key))
        actual=float(index[key]['OED_D'])
        assert math.isfinite(actual) and math.isfinite(expected) and expected>0
        delta=abs(actual-expected)
        relative=delta/abs(expected)
        frozen.append({'setting':setting,'protocol':protocol,'loss_kind':kind,'identity':identity,
            'electrode':elec,'source':source,'OED_D_current':actual,'OED_D_frozen':expected,
            'abs_diff':delta,'relative_diff':relative,'relative_tolerance':rtol,
            'within_tolerance':bool(relative<rtol)})
        maxima[source]=max(maxima.get(source,0.0),relative)
    hard(set(rev1['electrode'].astype(int))==set(range(1,33)), 'REV1 single electrode IDs wrong')
    hard(set(rev1pair['electrode'].astype(int))==set(range(1,33)), 'REV1 pair electrode IDs wrong')
    for e in range(1,33):
        s=rev1.loc[rev1.electrode.astype(int).eq(e)]
        p=rev1pair.loc[rev1pair.electrode.astype(int).eq(e)]
        hard(len(s)==len(p)==1,'REV1 E10 electrode not unique '+str(e))
        if 'other_electrode' in p.columns:
            hard(int(p.iloc[0]['other_electrode'])==(e%32)+1,
                 'REV1 E10 pair endpoint mismatch E'+str(e))
        kind='injecting_single' if e%2 else 'measuring_single'
        compare('S0745','K',kind,'E'+str(e),e,float(s.iloc[0]['OED_D']),
                'REV1_E10_single',1e-4)
        compare('S0745','K','adjacent_pair',f'E{e}-E{(e%32)+1}',e,
                float(p.iloc[0]['OED_D']),'REV1_E10_pair',1e-4)
    a3k=a3.loc[a3.protocol.eq('K')]
    seen=set()
    for v in a3k.to_dict('records'):
        kind=str(v['loss_kind']);ident=str(v['identity'])
        hard(kind in ('injecting_single','measuring_single','adjacent_pair'), 'Unexpected A3 kind '+kind)
        hard((kind,ident) not in seen,'Duplicate A3 K entry')
        seen.add((kind,ident))
        e=int(re.match(r'E(\d+)',ident).group(1))
        compare('S1000','K',kind,ident,e,float(v['OED_D']),
                'A3_protocol_K',1e-5)
    hard(len(frozen)==128,'Expected 128 frozen comparisons, received '+str(len(frozen)))
    failures=[r for r in frozen if not r['within_tolerance']]
    for src in ('REV1_E10_single','REV1_E10_pair','A3_protocol_K'):
        print(f'REV3_A3C_FROZEN_CHECK source={src} n={sum(r["source"]==src for r in frozen)} '
              f'max_rel={maxima[src]:.12g} threshold={1e-5 if src=="A3_protocol_K" else 1e-4}',flush=True)
    if failures:
        for row in sorted(failures,key=lambda r:r['relative_diff'],reverse=True)[:12]:
            print(f'REV3_A3C_REFERENCE_MISMATCH {row["setting"]} {row["identity"]} '
                  f'kind={row["loss_kind"]} current={row["OED_D_current"]:.10f} '
                  f'frozen={row["OED_D_frozen"]:.10f} rel={row["relative_diff"]:.12g}',flush=True)
    hard(not failures, f'Frozen validation failed {len(failures)}/128 entries; no results committed')
    print('REV3_A3C_FROZEN_VALIDATION_PASS rows=128 max_rel_S0745=' 
          f'{max(maxima["REV1_E10_single"],maxima["REV1_E10_pair"]):.10g} '
          f'max_rel_S1000={maxima["A3_protocol_K"]:.10g}',flush=True)
    return frozen,maxima


def evaluate_matched(rev1,rev1pair,a3):
    ref=loadmat(verified_file(DEVREF),variable_names=['Uelref','Injref','Mpat'])
    inj=np.asarray(ref['Injref'],np.float64);mpat=np.asarray(ref['Mpat'],np.float64)
    uref=np.asarray(ref['Uelref'],float).reshape(-1)
    hard(inj.shape==(32,76) and mpat.shape==(32,31) and uref.shape==(2356,),
         'KTC protocol dimensions invalid')
    R_pairs,R_deg=protocol_R_pairs()
    I_R=np.column_stack([signed_injection(a,b) for a,b in R_pairs])
    T=np.linalg.lstsq(inj,I_R,rcond=None)[0]
    transfer_error=float(np.max(abs(inj@T-I_R)))
    hard(T.shape==(76,76) and transfer_error<1e-9,
         'R injections not representable by frozen KTC current space')
    fwd,meshing,reg_mod=vendor()
    meshes=loadmat(verified_file('03_scripts/ktc_vendor/Mesh_sparse.mat'))
    mesh=mesh_from_mat(meshes,'');mesh2=mesh_from_mat(meshes,'2')
    sigma_prior=np.ones((len(mesh.g),1),np.float64)
    z=np.full((32,1),1e-6)
    prior=reg_mod.SMPrior(mesh.g,.115,.05**2,sigma_prior)
    L=np.asarray(prior.L,np.float64)
    reg=L.T@L
    solver=fwd.EITFEM(mesh2,inj,mpat,np.ones((31,76),dtype=bool))
    U_K=uref.reshape(76,31)
    T_gpu=torch.as_tensor(T,dtype=torch.float64,device='cuda')
    U_R=(T.T@U_K).reshape(-1)
    Rmat=torch.as_tensor(reg,dtype=torch.float64,device='cuda')
    prior_logdet=protocol_gpu_ld(Rmat).item()
    rows=[];protocols=[];pairs_out=[];jacobian_hashes={}
    for tag,sigma0 in SETTINGS:
        sigma=np.full((len(mesh.g),1),sigma0,dtype=np.float64)
        J=np.asarray(solver.Jacobian(sigma.copy(),z.copy()),np.float64)
        hard(J.shape==(2356,len(mesh.g)) and np.isfinite(J).all(), 'KTC Jacobian shape invalid')
        jacobian_hashes[tag]=hashlib.sha256(np.ascontiguousarray(J).tobytes()).hexdigest()
        Jk=torch.as_tensor(J.reshape(76,31,-1),dtype=torch.float64,device='cuda')
        Jr=torch.einsum('pi,pmj->imj',T_gpu,Jk)
        test_cpu=np.einsum('pi,pmj->imj',T,J.reshape(76,31,-1))[:5,:,:12]
        hard(np.allclose(Jr[:5,:,:12].cpu().numpy(),test_cpu,rtol=1e-6,atol=1e-9),
             'R transformed Jacobian GPU/CPU mismatch')
        methods={'K':(inj,Jk.reshape(2356,-1),uref),
                 'R':(I_R,Jr.reshape(2356,-1),U_R)}
        print(f'REV3_A3C_R_TRANSFER_PASS {tag} max_error={transfer_error:.12g}',flush=True)
        print(f'REV3_A3C_JACOBIAN_CACHE_PASS {tag} sigma0={sigma0:.3f} '
              f'sha256={jacobian_hashes[tag]}',flush=True)
        for name,(injections,Jall,U) in methods.items():
            err=float(np.max(abs(inj@T-I_R)))
            hard(err<1e-9,'R transfer check failed '+tag+' '+name)
            maximum=float(np.max(abs(U)))
            variance=(.05/100*abs(U))**2+(.01/100*maximum)**2
            hard(np.all(variance>0),'Nonpositive '+name+' noise variance')
            Jw=Jall*torch.as_tensor(np.sqrt(1/variance),dtype=torch.float64,device='cuda')[:,None]
            full=protocol_gpu_ld(Rmat+Jw.T@Jw).item()
            information=float(full-prior_logdet)
            hard(information>0,'Total measurement information must be positive')
            degree=np.zeros(16,int)
            for j in range(76):
                for electrode in np.flatnonzero(injections[:,j]):
                    degree[int(electrode)//2]+=1
            hard(degree.sum()==152,'Injection degree sum differs')
            protocols.append({'setting':tag,'jacobian_sigma_S_per_m':sigma0,
                'prior_sigma_S_per_m':1.0,'protocol':name,'n_patterns':76,
                'injection_min':int(degree.min()),'injection_max':int(degree.max()),
                'full_logdet_precision':float(full),
                'prior_logdet_precision':float(prior_logdet),
                'total_information_logdet_gain':information,
                'number_of_injecting_electrodes':16,
                'uniform_injection_degree_possible':False,
                'transfer_max_absolute_error':err})
            if name=='R':
                for idx,(a,b) in enumerate(R_pairs):
                    pairs_out.append({'setting':tag,'idx':idx+1,'source':a,'sink':b})
            sets=[]
            sets.extend(('injecting_single',f'E{i}',[i]) for i in range(1,33,2))
            sets.extend(('measuring_single',f'E{i}',[i]) for i in range(2,33,2))
            sets.extend(('adjacent_pair',f'E{i}-E{(i%32)+1}',[i,(i%32)+1]) for i in range(1,33))
            for group,ident,off in sets:
                mask,ninj=physical_mask(off,injections,mpat)
                selected=Jw[torch.as_tensor(mask,device='cuda')]
                ld=protocol_gpu_ld(Rmat+selected.T@selected).item()
                loss=float(full-ld)
                rows.append({'setting':tag,'jacobian_sigma_S_per_m':sigma0,
                   'protocol':name,'loss_kind':group,'identity':ident,
                   'electrode':int(off[0]),'other_electrode':int(off[1]) if len(off)==2 else None,
                   'role':group_for(group,int(off[0])),'number_of_valid_channels':int(mask.sum()),
                   'number_of_injections_valid':int(ninj),
                   'OED_D':loss,'loss_pct':100*loss/information})
            print(f'REV3_A3C_PROTOCOL_COMPLETED setting={tag} protocol={name} losses={len(sets)} '
                  f'injection_min={degree.min()} injection_max={degree.max()} '
                  f'total_information={information:.9f}',flush=True)
    hard(len(rows)==256 and len(protocols)==4,'Expected 256 rows and 4 protocol settings')
    refs,maxima=strict_reference_check(rows,rev1,rev1pair,a3)
    summary=compute_loss_groups(rows)
    idx={(r['setting'],r['protocol'],r['failure_type']):r for r in summary}
    pidx={(r['setting'],r['protocol']):r for r in protocols}
    ratio=[]
    for tag,sigma in SETTINGS:
        for typ in GROUPS:
            k=idx[(tag,'K',typ)];r=idx[(tag,'R',typ)]
            hard(k['OED_D_loss_max']>0 and k['worst_case_loss_pct_total_info']>0,'Invalid K loss')
            ratio.append({'setting':tag,'failure_type':typ,
                'K_worst_OED_D':k['OED_D_loss_max'],'R_worst_OED_D':r['OED_D_loss_max'],
                'R_over_K_worst_OED_D':r['OED_D_loss_max']/k['OED_D_loss_max'],
                'K_worst_pct':k['worst_case_loss_pct_total_info'],
                'R_worst_pct':r['worst_case_loss_pct_total_info'],
                'R_over_K_worst_pct':r['worst_case_loss_pct_total_info']/k['worst_case_loss_pct_total_info']})
    wide=[]
    for tag,sigma in SETTINGS:
        k=pidx[tag,'K'];r=pidx[tag,'R']
        w={'setting':tag,'jacobian_sigma_S_per_m':sigma,
            'K_total_information':k['total_information_logdet_gain'],
            'R_total_information':r['total_information_logdet_gain'],
            'R_over_K_total_information':r['total_information_logdet_gain']/k['total_information_logdet_gain'],
            'K_injection_min':k['injection_min'],'K_injection_max':k['injection_max'],
            'R_injection_min':r['injection_min'],'R_injection_max':r['injection_max']}
        for group in GROUPS:
            for protocol in ('K','R'):
                row=idx[tag,protocol,group]
                stem=protocol+'_'+group
                w[stem+'_min']=row['OED_D_loss_min']
                w[stem+'_max']=row['OED_D_loss_max']
                w[stem+'_worst_pct']=row['worst_case_loss_pct_total_info']
            item=next(it for it in ratio if it['setting']==tag and it['failure_type']==group)
            w[group+'_R_over_K_worst_OED_D']=item['R_over_K_worst_OED_D']
            w[group+'_R_over_K_worst_pct']=item['R_over_K_worst_pct']
        wide.append(w)
    return {'losses':rows,'protocols':protocols,'loss_summary':summary,'ratio':ratio,
            'wide':wide,'reference_validation':refs,'reference_maxima':maxima,
            'R_pairs':pairs_out,'transfer_max_abs':transfer_error,
            'jacobian_sha256':jacobian_hashes}


def build_md(results):
    protoc={(r['setting'],r['protocol']):r for r in results['protocols']}
    loss={(r['setting'],r['protocol'],r['failure_type']):r for r in results['loss_summary']}
    metrics=[('Total information',lambda tag,p:protoc[tag,p]['total_information_logdet_gain']),
             ('Injection minimum',lambda tag,p:protoc[tag,p]['injection_min']),
             ('Injection maximum',lambda tag,p:protoc[tag,p]['injection_max'])]
    for g in GROUPS:
        metrics.extend([(g+' OED_D minimum',lambda tag,p,g=g:loss[tag,p,g]['OED_D_loss_min']),
                        (g+' OED_D maximum',lambda tag,p,g=g:loss[tag,p,g]['OED_D_loss_max']),
                        (g+' worst loss (%)',lambda tag,p,g=g:loss[tag,p,g]['worst_case_loss_pct_total_info'])])
    wide=[]
    for metric,getter in metrics:
        wide.append([metric]+[getter(tag,p) for tag in ('S0745','S1000') for p in ('K','R')])
    text='# REV3-A3c matched-linearization K/R OED_D comparison\n\n'
    text+='Prior is SMPrior at sigma=1.000 S/m for both settings. Jacobian sigma values are 0.745 and 1.000 S/m. No frozen values were modified.\n\n'
    text+=table_md(['Metric','S0745 K','S0745 R','S1000 K','S1000 R'],wide)
    text+='\n## R/K worst-case ratios\n\n'
    text+=table_md(['Setting','Failure type','R/K max OED_D','R/K worst %'],[
        [row['setting'],row['failure_type'],row['R_over_K_worst_OED_D'],row['R_over_K_worst_pct']]
        for row in results['ratio']])
    text+='\n## Frozen-reference acceptance\n\n'
    text+=table_md(['Reference','Maximum relative difference','Tolerance'],[
        [k,v,1e-5 if k=='A3_protocol_K' else 1e-4] for k,v in results['reference_maxima'].items()])
    text+='\nHistorical S04 full/prior logdet differences and A3 E32 frozen numerical drift remain an open cross-machine tolerance issue and are not re-investigated in this run.\n'
    return text


def safe_floatify(val):
    if isinstance(val,np.generic):return val.item()
    return val


def flatten_numeric(prefix,thing):
    if isinstance(thing,dict):
        for k,v in thing.items():yield from flatten_numeric(prefix+'.'+str(k),v)
    elif isinstance(thing,list):
        for idx,v in enumerate(thing):yield from flatten_numeric(prefix+'['+str(idx)+']',v)
    elif isinstance(thing,(int,float)) and not isinstance(thing,bool) and math.isfinite(thing):
        yield prefix,float(thing)


def commit_results(results, inputs, resume):
    if OUT.exists():
        hard(resume and not (OUT/'provenance.json').exists(),
             'Run directory exists; no completed-run overwrite')
    # All scientific assertions have completed before this point.
    for key,old_hash in inputs.items():
        hard(digest(verified_file(key))==old_hash, 'Input mutated during computation '+key)
    hard(f'| {RUN_NAME} |' not in (ROOT/'RUN_REGISTRY.md').read_text('utf-8'),
         'Run was registered concurrently')
    if not OUT.exists():OUT.mkdir(parents=True,exist_ok=False)
    mapping=[('protocol_losses.csv','losses'),
             ('protocol_summary.csv','protocols'),
             ('protocol_loss_summary.csv','loss_summary'),
             ('protocol_R_over_K_ratios.csv','ratio'),
             ('protocol_comparison_side_by_side.csv','wide'),
             ('frozen_reference_validation.csv','reference_validation'),
             ('protocol_R_pair_list.csv','R_pairs')]
    for filename,key in mapping:write_csv(filename,results[key])
    write_new(OUT/'protocol_comparison_side_by_side.md',build_md(results).encode('utf-8'))
    write_new(OUT/'protocol_loss_summary.md',table_md(
        ['Setting','Protocol','Failure','N','OED_D min','OED_D max','Worst loss (%)'],[
        [r['setting'],r['protocol'],r['failure_type'],r['n_failures'],
         r['OED_D_loss_min'],r['OED_D_loss_max'],r['worst_case_loss_pct_total_info']]
        for r in results['loss_summary']]).encode('utf-8'))
    write_new(OUT/'frozen_reference_validation.md',table_md(
        ['Setting','Protocol','Failure','Electrode','Computed','Frozen','Relative difference','PASS'],[
        [r['setting'],r['protocol'],r['loss_kind'],r['identity'],r['OED_D_current'],
         r['OED_D_frozen'],r['relative_diff'],r['within_tolerance']]
        for r in results['reference_validation']]).encode('utf-8'))
    protocols=results['protocols'];summary_rows=results['loss_summary']
    summary={'run_name':RUN_NAME,'analysis_type':'post hoc, matched-linearization (no sealed access)',
       'primary_setting':'S0745','sensitivity_setting':'S1000',
       'prior_sigma_S_per_m':1.0,'jacobian_sigma_by_setting':{'S0745':.745,'S1000':1.0},
       'contact_impedance_ohm':1e-6,
       'noise_variance_formula':NOISE_DESCRIPTION,
       'loss_summaries':summary_rows,'protocol_summaries':protocols,
       'ratios_R_over_K':results['ratio'],
       'validation':{'REV1_E10_single_max_relative':results['reference_maxima']['REV1_E10_single'],
                     'REV1_E10_pair_max_relative':results['reference_maxima']['REV1_E10_pair'],
                     'A3_protocol_K_max_relative':results['reference_maxima']['A3_protocol_K'],
                     'REV1_E10_relative_limit':1e-4,'A3_protocol_K_relative_limit':1e-5,
                     'validated_electrode_rows':128,
                     'R_transfer_max_abs':results['transfer_max_abs']},
       'historical_S04_numeric_reproducibility':'OPEN: absolute full/prior and E32 cross-machine numerical tolerance differences; not investigated',
       'frozen_inputs_modified':False}
    write_json('summary.json',summary)
    sum_sha=digest(OUT/'summary.json')
    script_sha=digest(ROOT/SCRIPT)
    lines=['# REV3 Run-local NUMBER_TRACE','',
       '| value | metric | split | source file (path) | SHA256 | script@SHA | date |',
       '|---|---|---|---|---|---|---|']
    for metric,value in flatten_numeric('summary',summary):
        split='KTC2023 protocol full/reference; post hoc, S0745/S1000'
        lines.append(f'| {value:.12g} | {metric} | {split} | 04_runs/{RUN_NAME}/summary.json | '
                     f'{sum_sha} | {SCRIPT}@{script_sha} | {utc()[:10]} |')
    write_new(OUT/'number_trace.md', ('\n'.join(lines)+'\n').encode('utf-8'))
    outputs={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    write_json('provenance.json',{
        'status':'COMPLETE','run_name':RUN_NAME,
        'analysis_type':'post hoc, matched-linearization, no model selection',
        'script_path':SCRIPT,'script_sha256':script_sha,
        'source_script_sha256':{'03_scripts/37_rev3_metric_protocol.py':SOURCE37_SHA,
            '03_scripts/27_rev_oed.py':SOURCE27_SHA},
        'input_sha256':inputs,'output_sha256':outputs,
        'jacobian_sha256':results['jacobian_sha256'],
        'source_Jacobian_fem':'vendored KTC CPU; one Jacobian cache per sigma0',
        'posterior_numeric_backend':'torch.cuda float64 Cholesky',
        'prior_sigma_S_per_m':1.0,'jacobian_sigma_by_setting':{'S0745':.745,'S1000':1.0},
        'contact_impedance_ohm':1e-6,'noise_variance_formula':NOISE_DESCRIPTION,
        'frozen_modified':False,'sealed_data_accessed':False,'training':False,
        'historical_numerical_tolerance_open':True,'utc':utc()})
    registry=ROOT/'RUN_REGISTRY.md'
    row=(f'| {RUN_NAME} | REV3-A3c | {SCRIPT}@{script_sha} | provenance.json | N/A | '
         f'04_runs/{RUN_NAME}/ | PASS | {utc()[:10]} |\n')
    with registry.open('a',encoding='utf-8',newline='\n') as f:f.write(row)
    print('REV3_A3C_REGISTRY_PASS '+RUN_NAME,flush=True)
    print('=== REV3 SUMMARY '+RUN_NAME+' ===',flush=True)
    lp={(row['setting'],row['protocol'],row['failure_type']):row for row in summary_rows}
    rr={(row['setting'],row['failure_type']):row for row in results['ratio']}
    for setting,sigma in SETTINGS:
        for p in ('K','R'):
            row=next(k for k in protocols if k['setting']==setting and k['protocol']==p)
            print(f'{setting} {p} SIGMA_J={sigma:.4f} PRIOR_SIGMA={1.0:.4f} '
                  f'TOTAL_INFORMATION={row["total_information_logdet_gain"]:.4f} '
                  f'INJECTION_MIN={row["injection_min"]} INJECTION_MAX={row["injection_max"]}',flush=True)
            for group in GROUPS:
                r=lp[setting,p,group]
                print(f'{setting} {p} {group} min={r["OED_D_loss_min"]:.4f} '
                      f'max={r["OED_D_loss_max"]:.4f} '
                      f'worst_pct={r["worst_case_loss_pct_total_info"]:.4f}',flush=True)
        for group in GROUPS:
            r=rr[setting,group]
            print(f'{setting} R_OVER_K {group} worst_abs_ratio={r["R_over_K_worst_OED_D"]:.4f} '
                  f'worst_pct_ratio={r["R_over_K_worst_pct"]:.4f}',flush=True)
    print('REV3_A3C_PASS frozen_validation=True S0745_primary=True S1000_sensitivity=True',flush=True)


def self_test():
    gpu_info()
    pairs,degree=protocol_R_pairs()
    hard(len(pairs)==76 and int(degree.min())==9 and int(degree.max())==10,
         'Rotationally symmetric protocol dimension error')
    for a,b in pairs:
        p=signed_injection(a,b)
        hard(p.shape==(32,) and p.sum()==0 and np.count_nonzero(p)==2,
             'Invalid signed injection')
    rng=np.random.default_rng(42)
    x=rng.normal(size=(12,12));A=x.T@x+np.eye(12)*3
    c=float(2*np.log(np.diag(scipy_cholesky(A,lower=True))).sum())
    t=protocol_gpu_ld(torch.as_tensor(A,dtype=torch.float64,device='cuda')).item()
    hard(abs(c-t)<1e-8, 'GPU CPU float64 logdet test failed')
    inj=np.zeros((32,76),float);mpat=np.zeros((32,31),float)
    inj[0,0]=1;inj[2,0]=-1;mpat[0,0]=1;mpat[1,0]=-1
    mask,ninj=physical_mask([1],inj,mpat)
    hard(mask.shape==(2356,) and int(mask.sum())==75*30 and ninj==75,
         'Physical-mask synthetic test failed')
    print('REV3_A3C_SELF_TEST_PASS protocol_R_76=True degree_9_10=True '
          'GPU_CPU_Cholesky=True physical_mask=True no_real_inputs_opened=True',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    hard(not (args.self_test and args.preflight),'Select only one test mode')
    if args.self_test:self_test();return
    gpu_info()
    inputs,rev1,rev1pair,a3=source_preflight(args.resume)
    if args.preflight:
        print('REV3_A3C_PREFLIGHT_PASS inputs='+str(len(inputs))+
              ' output_absent='+str(not OUT.exists())+' expected_pairs=76 '+
              'settings=S0745,S1000 no_sealed_access=True',flush=True)
        return
    hard(not OUT.exists() or args.resume, 'Run directory exists; --resume required')
    global ALLOW_RESUME
    ALLOW_RESUME=bool(args.resume)
    results=evaluate_matched(rev1,rev1pair,a3)
    commit_results(results,inputs,args.resume)


if __name__=='__main__':main()
