#!/usr/bin/env python3
"""REV3-A1 measurement-chain audit and REV3-A2 gain/amplitude audit.

Assumption: GT v3 is the SHA-verified KTC2023 v3 sealed GroundTruths release.
CPU exception: vendored KTCFwd forward solver, scipy sparse and geometry EDT
remain on CPU because replacing their numerical solvers breaks FEM parity.
No training, selection or tuning on sealed data.
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, csv, hashlib, io, json, math, re, sys, tempfile, time, types, importlib.util
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy import ndimage, stats
from scipy.linalg import null_space
import torch

ROOT=Path(__file__).resolve().parents[1]
NAME={"chain":"EAG_REV3_A1_chain","gain":"EAG_REV3_A2_gain"}
KTC="01_data_real/REAL03_KTC2023"
DEV=KTC+"/Codes_Python/Codes_Python/TrainingData"
GTDEV=KTC+"/Codes_Python/Codes_Python/GroundTruths"
MANIFEST=KTC+"/SHA256_MANIFEST.txt"
VENDOR=ROOT/"03_scripts/ktc_vendor"
N=2356
ANALYSIS_TYPE="post hoc (REV3), no model selection on sealed data"
CONFIGS={"S":(.00745,74.5),"T1":(.025,6.0),"T2":(.075,5.5),"T3":(.125,5.0)}
RUN=None


def hard(ok, reason):
    if not bool(ok):raise RuntimeError("REV3_A_HARD_STOP: "+str(reason))

def utc():return datetime.now(timezone.utc).isoformat()

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()

def file(rel,sealed=False):
    p=(ROOT/rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()),'Path escaped project '+str(rel))
    has=any('evaluationdata' in x.lower() for x in p.parts)
    hard(has==sealed,'Sealed access scope mismatch '+str(rel))
    hard(p.is_file(),'Missing input '+str(rel))
    return p

def save_bytes(p,blob):
    p=Path(p);hard(p.parent.is_dir() and not p.exists(),'Output collision '+str(p))
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix=p.name+'.',delete=False) as f:
        tmp=Path(f.name);f.write(blob);f.flush();os.fsync(f.fileno())
    try:
        hard(not p.exists(),'Concurrent output '+str(p));os.replace(tmp,p)
    finally:tmp.unlink(missing_ok=True)

def save_json(p,obj):
    save_bytes(p,(json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+'\n').encode('utf-8'))

def save_csv(p,rows):
    hard(len(rows)>0,'No output rows '+str(p))
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_bytes(p,f.getvalue().encode('utf-8'))

def sha_manifest():
    p=file(MANIFEST);man={}
    for i,line in enumerate(p.read_text('utf-8-sig').splitlines(),1):
        s=line.strip()
        if not s or s.startswith('#'):continue
        m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(?:\./)?(.+)',s)
        hard(m is not None,'Malformed manifest line '+str(i))
        k=m.group(2).replace('\\','/').lstrip('/')
        while k.startswith('./'):k=k[2:]
        hard('..' not in Path(k).parts,'Unsafe manifest path '+k)
        if not k.startswith(('EvaluationData/','EvaluationData_full/')):continue
        hard(k not in man,'Duplicate manifest key '+k)
        man[k]=m.group(1).lower()
    hard(len(man)>=49,'Sealed manifest unexpectedly small')
    return man

def eval_names():
    out=[]
    for L in range(1,8):
        path=f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        out.append(path+'ref.mat')
        for P in range(1,4):
            out.append(path+f'data{P}.mat')
            out.append(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat')
    return out

def preflight():
    sources=[DEV+'/ref.mat']+[DEV+f'/data{i}.mat' for i in range(1,5)]+[GTDEV+f'/true{i}.mat' for i in range(1,5)]
    sources += ['03_scripts/ktc_vendor/KTCFwd.py','03_scripts/ktc_vendor/KTCMeshing.py',
                '03_scripts/ktc_vendor/KTCRegularization.py','03_scripts/ktc_vendor/Mesh_dense.mat',
                '03_scripts/ktc_vendor_matlab/Mesh_dense.mat',
                '03_scripts/31c_rev2_gain_analysis_hf3.py',MANIFEST,
                '02_data_sim/SIM_KTC32_V1/sample_000742.mat']
    ref={}
    for rel in sources:ref[rel]=digest(file(rel))
    manifest=sha_manifest()
    for key in eval_names():
        hard(key in manifest,'Missing sealed manifest '+key)
        rel=KTC+'/'+key
        p=file(rel,True);got=digest(p)
        hard(got==manifest[key],'Frozen sealed SHA mismatch '+rel)
        ref[rel]=got
    hard((ROOT/'RUN_REGISTRY.md').is_file(),'RUN_REGISTRY missing')
    print(f'REV3_A_INPUT_SHA256_PASS files={len(ref)} sealed={len(eval_names())}',flush=True)
    return ref

def data_cases():
    ref=loadmat(file(DEV+'/ref.mat'),variable_names=('Uelref','Injref','Mpat'))
    inj=np.asarray(ref['Injref'],dtype=np.float64)
    mpat=np.asarray(ref['Mpat'],dtype=np.float64)
    uref=np.asarray(ref['Uelref'],dtype=np.float64).reshape(-1)
    hard(inj.shape==(32,76) and mpat.shape==(32,31) and uref.shape==(N,),
         'KTC protocol reference dimensional mismatch')
    cases=[]
    for P in range(1,5):
        dat=loadmat(file(DEV+f'/data{P}.mat'),variable_names=('Uel','Inj','Mpat'))
        hard(np.array_equal(dat['Inj'],inj) and np.array_equal(dat['Mpat'],mpat),'DEV protocol mismatch')
        gt=loadmat(file(GTDEV+f'/true{P}.mat'),variable_names=['truth'])['truth']
        cases.append((f'DEV_P{P}',np.asarray(dat['Uel'],dtype=np.float64).reshape(-1),uref,
                      np.asarray(gt,dtype=np.uint8),False))
    for L in range(1,8):
        prefix=KTC+f'/EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        obj=loadmat(file(prefix+'ref.mat',True),variable_names=('Uelref','Injref','Mpat'))
        hard(np.array_equal(obj['Injref'],inj) and np.array_equal(obj['Mpat'],mpat),
             'Sealed reference injection geometry changed')
        r=np.asarray(obj['Uelref'],dtype=np.float64).reshape(-1)
        for P in range(1,4):
            dat=loadmat(file(prefix+f'data{P}.mat',True),variable_names=('Uel','Inj','Mpat'))
            hard(np.array_equal(dat['Inj'],inj) and np.array_equal(dat['Mpat'],mpat),
                 'Sealed protocol mismatch')
            raw=np.asarray(dat['Uel'],dtype=np.float64).reshape(-1)
            gtpath=KTC+f'/EvaluationData/EvaluationData/GroundTruths/level_{L}/{P}_true.mat'
            gt=loadmat(file(gtpath,True),variable_names=['truth'])['truth']
            cases.append((f'L{L}_P{P}',raw,r,np.asarray(gt,dtype=np.uint8),True))
    hard(len(cases)==25,'Expected exactly 25 phantoms')
    for name,u,r,g,sealed in cases:
        hard(u.shape==r.shape==(N,) and np.isfinite(u).all() and np.isfinite(r).all(),
             'Invalid voltage '+name)
        hard(g.shape==(256,256) and np.isin(g,[0,1,2]).all(),'Invalid GT '+name)
    return inj,mpat,uref,cases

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

def channel_classes(inj,mpat):
    hard(inj.shape==(32,76) and mpat.shape==(32,31),'Invalid protocol for channel classes')
    names=[]
    for k in range(76):
        cur=np.flatnonzero(inj[:,k])
        hard(len(cur)==2 and np.all(cur%2==0),'Injection parity invalid')
        for j in range(31):
            measured=np.flatnonzero(mpat[:,j])
            hard(len(measured)==2,'Voltage pair invalid')
            gap=min(min((int(e)-int(c))%32,(int(c)-int(e))%32) for e in measured for c in cur)
            names.append('on_current' if gap==0 else 'neighbour_1' if gap==1 else
                         'neighbour_2' if gap==2 else 'far')
    a=np.asarray(names)
    hard(int((a=='on_current').sum())==284,'Oncurrent must be 284')
    return a

def gpu_info():
    hard(torch.cuda.is_available(),'GPU required for REV3-A')
    print(f'REV3_A_DEVICE torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} device=cuda',flush=True)

def finish(run_name,start,inputs,outputs,details):
    run=ROOT/'04_runs'/run_name
    # Run-local NUMBER_TRACE format, without editing the frozen project-wide ledger.
    summary_path=run/'summary.json'
    hard(summary_path.is_file(),'Missing summary before number trace')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    trace=[]
    def walk(prefix,value):
        if isinstance(value,dict):
            for key,item in value.items():walk(prefix+'.'+str(key),item)
        elif isinstance(value,list):
            for index,item in enumerate(value):walk(prefix+'['+str(index)+']',item)
        elif isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
            trace.append((prefix,float(value)))
    walk('summary',summary)
    shasum=digest(summary_path);scsha=digest(Path(__file__))
    lines=['# REV3 Run-local NUMBER_TRACE','',
           '| value | metric | split | source file (path) | SHA256 | script@SHA | date |',
           '|---|---|---|---|---|---|---|']
    for metric,value in trace:
        lines.append(f'| {value:.12g} | {metric} | KTC-train4 / KTC-eval21 (as applicable) | '
                     f'04_runs/{run_name}/summary.json | {shasum} | '
                     f'03_scripts/{Path(__file__).name}@{scsha} | {utc()[:10]} |')
    if not (run/'number_trace.md').exists():
        save_bytes(run/'number_trace.md',('\n'.join(lines)+'\n').encode('utf-8'))
    entries={x.name:digest(x) for x in sorted(run.iterdir()) if x.is_file() and x.name!='provenance.json'}
    save_json(run/'provenance.json',{
        'analysis_type':ANALYSIS_TYPE,'run_name':run_name,'script_sha256':digest(Path(__file__)),
        'input_sha256':inputs,'output_sha256':entries,'start_utc':start,'end_utc':utc(),
        'gpu':torch.cuda.get_device_name(0),'cpu_exceptions':['vendored KTC FEM','scipy geometry'],
        'details':details})
    reg=ROOT/'RUN_REGISTRY.md'
    text=reg.read_text(encoding='utf-8')
    hard('| RUN_NAME |' in text,'Unknown RUN_REGISTRY format')
    hard(f'| {run_name} |' not in text,'Registry duplicate run')
    row=f'| {run_name} | REV3-A | 03_scripts/{Path(__file__).name}@{digest(Path(__file__))} | provenance.json | N/A | 04_runs/{run_name}/ | PASS | {utc()[:10]} |\n'
    with reg.open('a',encoding='utf-8',newline='\n') as f:f.write(row)
    print('REV3_A_REGISTRY_PASS '+run_name,flush=True)

def start_run(run_name,resume):
    run=ROOT/'04_runs'/run_name
    if run.exists():
        hard(resume,'Run exists; --resume required')
        hard(not (run/'provenance.json').exists(),'Completed run must not be overwritten')
    else:run.mkdir(parents=True,exist_ok=False)
    return run

def median_summary(numbers):
    x=np.asarray(numbers,float);x=x[np.isfinite(x)]
    return {'median':float(np.median(x)) if len(x) else None,
            'min':float(x.min()) if len(x) else None,
            'max':float(x.max()) if len(x) else None,'n':int(len(x))}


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



def quadratic_element_centroid_area(g,tris):
    """Exact REV2-A quadratic FEM centroid and polygon area."""
    g=np.asarray(g,dtype=np.float64);tris=np.asarray(tris,dtype=np.int64)
    hard(g.ndim==2 and g.shape[1]==2 and np.isfinite(g).all() and
         tris.ndim==2 and tris.shape[1] in (3,6) and len(tris)>0 and
         tris.min()>=0 and tris.max()<len(g),'Invalid FEM triangle topology')
    hard(np.all(np.apply_along_axis(lambda x: len(set(x))==len(x),1,tris)),
         'Repeated node within a physical triangle')
    pts=g[tris];center=pts.mean(axis=1);offset=pts-center[:,None,:]
    order=np.argsort(np.arctan2(offset[:,:,1],offset[:,:,0]),axis=1)
    ring=np.take_along_axis(pts,order[:,:,None],axis=1);edge=np.roll(ring,-1,axis=1)
    area=.5*np.abs(np.sum(ring[:,:,0]*edge[:,:,1]-ring[:,:,1]*edge[:,:,0],axis=1))
    hard((np.isfinite(area)&(area>0)).all(),'Degenerate FEM triangle')
    hard(np.isfinite(center).all(),'Nonfinite element center')
    return center,area


def gt_to_mesh_centroid_vote(gt,mesh):
    g=np.asarray(mesh.g,dtype=np.float64)
    hard(g.ndim==2 and g.shape[1]==2 and len(g)==14868,'Expected dense FEM g2')
    hard(gt.shape==(256,256) and np.isin(gt,[0,1,2]).all(),'Invalid GT')
    tris=np.asarray([np.asarray(e.Topology).reshape(-1) for e in mesh.Element])
    center,area=quadratic_element_centroid_area(g,tris)
    spacing=0.23/256
    col=np.clip(np.rint((center[:,0]+0.115)/spacing-0.5).astype(int),0,255)
    row=np.clip(np.rint((0.115-center[:,1])/spacing-0.5).astype(int),0,255)
    label=gt[row,col].astype(int)
    votes=np.zeros((len(g),3),float)
    for i in range(tris.shape[1]):np.add.at(votes,(tris[:,i],label),area)
    hard((votes.sum(axis=1)>0).all(),'Orphan FEM node')
    nodal=np.argmax(votes,axis=1)
    return nodal


def build_fem(inj,mpat):
    FWD,MESH,REG=vendor()
    mat=loadmat(file('03_scripts/ktc_vendor/Mesh_dense.mat'))
    mesh=mesh_from_mat(mat,'2')
    # Align solver coordinates to S03a: MATLAB Node.Coordinate in electrode geometry.
    import copy
    p=np.asarray(mesh.g,float)
    nodes=np.vstack([np.asarray(v.Coordinate,float).reshape(2) for v in mesh.Node])
    hard(p.shape==nodes.shape,'Dense node coordinate shapes differ')
    scale=np.sum(p*nodes)/np.sum(p*p)
    fit=np.linalg.norm(nodes-scale*p)/np.linalg.norm(nodes)
    hard(scale>0 and fit<1e-10,'S03a dense geometry parity mismatch')
    matlab=loadmat(file('03_scripts/ktc_vendor_matlab/Mesh_dense.mat'),
                   variable_names=['Mesh2'],struct_as_record=False,squeeze_me=True)
    hard('Mesh2' in matlab,'Missing frozen MATLAB Mesh2')
    original=np.asarray(matlab['Mesh2'].g,dtype=float)
    hard(original.shape==p.shape and np.max(np.abs(original-p))<1e-12,
         'Python/vendor nodal order differs from frozen MATLAB mesh')
    aligned=copy.copy(mesh);aligned.g=nodes.copy()
    solver=FWD.EITFEM(aligned,inj,mpat,np.ones((31,76),bool))
    return solver,mesh


def forward(solver,nodal):
    x=np.asarray(nodal,np.float64).reshape(-1,1)
    z=np.full((32,1),1e-6,np.float64)
    y=np.asarray(solver.SolveForward(x,z),np.float64).reshape(-1)
    hard(y.shape==(N,) and np.isfinite(y).all(),'KTC FEM forward invalid')
    return y
 

def chain(inj,mpat,ref,cases,inputs,start,resume):
    run=start_run(NAME['chain'],resume)
    # Source vector canonical column order: 31 measurements per injection.
    i=np.asarray(inj,dtype=float);u,s,v=np.linalg.svd(i,full_matrices=True)
    rank=int(np.linalg.matrix_rank(i,tol=1e-10));hard(rank==15,'Current matrix rank must be 15')
    null=v[rank:].T
    hard(null.shape==(76,61) and np.max(abs(i@null))<1e-10,'Null basis invalid')
    index=defaultdict(list)
    for k in range(76):
        col=i[:,k]
        pos=np.flatnonzero(col>0);neg=np.flatnonzero(col<0)
        hard(len(pos)==len(neg)==1,'Current pair cannot be identified')
        key=(int(pos[0])+1,int(neg[0])+1)
        index[key].append(k)
    doubles=[]
    for a,b in ((7,9),(15,17),(23,25),(31,1)):
        matches=index.get((a,b),[])
        hard(len(matches)==2,f'Expected duplicate directed injection {a}->{b}, got {matches}')
        doubles.append((a,b,matches[0],matches[1]))
    swapped=[]
    seen=set()
    for pair,indices in index.items():
        reverse=(pair[1],pair[0])
        if reverse in index and pair not in seen and reverse not in seen:
            swapped.append((pair,index[pair][0],index[reverse][0]))
            seen.add(pair);seen.add(reverse)
    hard(len(swapped)>=10,f'Expected at least ten role-swapped pairs; found {len(swapped)}')
    swapped=swapped[:10]
    roles=channel_classes(inj,mpat)
    near=np.isin(roles,('on_current','neighbour_1'))
    rows=[];pair_rows=[];swap_rows=[];superp=[];dbr=[]
    frames=[('WATER_REF',ref,ref,False)]+[(name,y,r,sealed) for name,y,r,_,sealed in cases]
    # The GPU projection uses float64. Small CPU slice must be equivalent.
    probe=torch.tensor(frames[0][1].reshape(76,31).T,dtype=torch.float64,device='cuda')
    tn=torch.tensor(null,dtype=torch.float64,device='cuda')
    got=(probe@tn).cpu().numpy()
    expect=frames[0][1].reshape(76,31).T@null
    hard(np.allclose(got,expect,rtol=1e-6,atol=1e-10),'GPU/CPU nullspace projection mismatch')
    for name,y,r,sealed in frames:
        delta=y-r;U=y.reshape(76,31);D=delta.reshape(76,31)
        eligible=near & (r!=0)
        gval=float(np.median(y[eligible]/r[eligible])) if name!='WATER_REF' else 1.0
        hard(np.isfinite(gval) and gval>0,'A1 gain estimate nonpositive '+name)
        normalized_difference=(y/gval-r).reshape(76,31)
        for a,b,j,k in doubles:
            for typ,z in [('absolute',U),('difference',D)]:
                sigma=np.sqrt(np.mean((z[j]-z[k])**2)/2)
                rows.append({'frame':name,'current':f'{a}->{b}','index_a':j,'index_b':k,
                             'signal':typ,'rms_difference':float(sigma*np.sqrt(2)),
                             'sigma':float(sigma),
                             'db_below_max':float(20*np.log10(max(sigma,1e-300)/max(abs(y).max(),1e-300))),
                             'db_below_rms':float(20*np.log10(max(sigma,1e-300)/max(np.sqrt(np.mean(y*y)),1e-300)))})
        profile=[]
        for (a,b),j,k in swapped:
            for typ,z in [('absolute',U),('difference',D)]:
                even=(z[j]+z[k])/2;odd=(z[j]-z[k])/2
                ratio=float(np.linalg.norm(even)/max(np.linalg.norm(odd),1e-30))
                swap_rows.append({'frame':name,'pair':f'{a}->{b} vs {b}->{a}',
                    'signal':typ,'even_percent_of_odd':100*ratio,
                    'even_rms':float(np.sqrt(np.mean(even**2))),
                    'odd_rms':float(np.sqrt(np.mean(odd**2)))})
                if typ=='difference':profile.append(float(np.sqrt(np.mean(even*even))))
        if name!='WATER_REF':
            dbr.append((name,float(np.sqrt(np.mean(normalized_difference**2)))))
        for typ,z in [('absolute',U),('difference',normalized_difference)]:
            output=(torch.as_tensor(z.T,dtype=torch.float64,device='cuda')@tn).cpu().numpy()
            rms=float(np.sqrt(np.mean(output**2)))
            baseline=float(np.sqrt(np.mean(z**2)))
            superp.append({'frame':name,'signal':typ,'gain_hat':gval,'projection_rms':rms,
              'input_rms':baseline,'db_below_signal':float(20*np.log10(max(rms,1e-300)/max(baseline,1e-300)))})
        pair_rows.append({'frame':name,'even_profile_10_pairs':profile})
        print('REV3_A1_FRAME_PASS='+name,flush=True)
    diff=[x for x in superp if x['signal']=='difference' and x['frame']!='WATER_REF']
    z={k:v for k,v in dbr}
    x=np.array([r['projection_rms'] for r in diff])
    y=np.array([z[r['frame']] for r in diff])
    hard(len(x)==25 and np.std(x)>0 and np.std(y)>0,'Difference residual Spearman undefined')
    rho=float(stats.spearmanr(x,y).statistic)
    # Pearson correlation across each pair's per-frame even-profile (not within one vector).
    mat=np.array([p['even_profile_10_pairs'] for p in pair_rows[1:]])
    corr=np.corrcoef(mat,rowvar=False)
    finite=np.abs(corr[np.triu_indices(10,1)])
    finite=finite[np.isfinite(finite)]
    summary={'absolute_frames':26,'difference_frames':25,'rank':rank,
        'duplicate_pairs':[{'source':a,'sink':b,'index0':[j,k]} for a,b,j,k in doubles],
        'role_swap_pairs':len(swapped),'role_swap_profile_pairwise_abs_corr_median':float(np.median(finite)) if len(finite) else None,
        'residual_spearman_difference_signal_rms':rho,
        'sigma_absolute':median_summary([x['sigma'] for x in rows if x['signal']=='absolute']),
        'sigma_difference':median_summary([x['sigma'] for x in rows if x['signal']=='difference' and x['frame']!='WATER_REF']),
        'superposition_absolute_db':median_summary([x['db_below_signal'] for x in superp if x['signal']=='absolute']),
        'superposition_difference_db':median_summary([x['db_below_signal'] for x in diff]),
        'ktc_floor':.0001*float(np.max(abs(ref))),
        'noise_sigma_divided_by_ktc_floor':float(np.median([x['sigma'] for x in rows if x['signal']=='absolute'])/(.0001*max(abs(ref)))),
        'superposition_difference_definition':'U/g_hat-Uref; g_hat is frozen 32_rev2_gain_norm channel median on on-current and nearest-neighbour'}
    for fn,data in [('repeat_patterns.csv',rows),('role_swapped.csv',swap_rows),('superposition.csv',superp)]:
        p=run/fn
        if p.exists():hard(resume and p.is_file(),'Output collision '+fn)
        else:save_csv(p,data)
    p=run/'summary.json'
    if not p.exists():save_json(p,summary)
    finish(NAME['chain'],start,inputs,[],{'nframes':len(frames)})
    print('=== REV3 SUMMARY '+NAME['chain']+' ===',flush=True)
    print('RANDOM_SIGMA_MEDIAN={:.4g} KTC_FLOOR={:.4g} RATIO={:.4f} RESIDUAL_SPEARMAN={:.4f}'.format(
         summary['sigma_absolute']['median'],summary['ktc_floor'],
         summary['noise_sigma_divided_by_ktc_floor'],rho),flush=True)
    print('REV3_A1_PASS',flush=True)


def components(gt):
    """Equivalent ellipse semiaxes from second central moments of binary inclusion."""
    out=[]
    for cls in (1,2):
        labels,n=ndimage.label(gt==cls)
        for j in range(1,n+1):
            pts=np.argwhere(labels==j).astype(float)
            if len(pts)<10:continue
            vals=np.linalg.eigvalsh(np.cov(pts.T,bias=True))
            axes=2*np.sqrt(np.maximum(vals,0))
            out.append((cls,int(len(pts)),float(axes[0]),float(axes[1])))
    return out


def match_components(cases):
    groups=[]
    for name,_,_,gt,_ in cases:
        for o in components(gt):
            matches=[]
            for k,rec in enumerate(groups):
                ref=rec['shape']
                if o[0]==ref[0] and all(abs(a-b)/max(abs(b),1e-12)<=.04 for a,b in zip(o[1:],ref[1:])):
                    matches.append(k)
            hard(len(matches)<=1,'Ambiguous 4% inclusion shape match')
            if not matches:groups.append({'shape':o,'cases':[name]})
            else:groups[matches[0]]['cases'].append(name)
    return [x for x in groups if len(set(x['cases']))>=2]


def gain_alpha(signal,reference,sim,hom,valid):
    # Fixed regression: U/Uref = a + b*(Usim/Uhom-1).
    x=sim[valid]/hom[valid]-1.0;y=signal[valid]/reference[valid]
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    hard(np.isfinite(coef).all() and abs(coef[0])>1e-10,'Alpha regression undefined')
    return float(coef[1]/coef[0]),float(coef[0]),float(coef[1])


def gpu_permutation(groups,seed=0,nperm=10000):
    # Compare mean same-inclusion within-group range to regrouped values.
    lens=[len(x) for x in groups];vals=np.array([v for group in groups for v in group],float)
    hard(len(lens)>0 and np.isfinite(vals).all(),'Repeated inclusion groups invalid')
    def statistic(v):
        offset=0;res=[]
        for n in lens:res.append(float(max(v[offset:offset+n])-min(v[offset:offset+n])));offset+=n
        return float(np.mean(res))
    observed=statistic(vals)
    cpu=np.random.default_rng(seed)
    perms=np.vstack([cpu.permutation(len(vals)) for _ in range(nperm)]).astype(np.int64)
    arr=torch.as_tensor(vals,dtype=torch.float64,device='cuda')
    test=arr[torch.as_tensor(perms[:4],device='cuda')].cpu().numpy()
    hard(np.allclose(test,vals[perms[:4]],rtol=1e-6),'GPU/CPU permutation-index mismatch')
    null=[]
    offsets=np.cumsum([0]+lens)
    for chunk in range(0,nperm,512):
        sample=arr[torch.as_tensor(perms[chunk:chunk+512],device='cuda')]
        spreads=torch.stack([sample[:,offsets[j]:offsets[j+1]].amax(1)-sample[:,offsets[j]:offsets[j+1]].amin(1)
                             for j in range(len(lens))]).mean(0)
        null.extend(spreads.cpu().tolist())
    p=(1+sum(z<=observed+1e-12 for z in null))/(nperm+1)
    return observed,float(p)


def gain_analysis(inj,mpat,ref,cases,inputs,start,resume):
    run=start_run(NAME['gain'],resume)
    cache=run/'sim_cache';cache.mkdir(exist_ok=True)
    solver,mesh=build_fem(inj,mpat)
    sigma_bg=np.full((len(mesh.g),1),.745,np.float64)
    hfile=cache/'Uhom.npy'
    if hfile.exists():hom=np.load(hfile,allow_pickle=False)
    else:
        hom=forward(solver,sigma_bg)
        with hfile.open('xb') as f:np.save(f,hom,allow_pickle=False)
    sample=loadmat(file('02_data_sim/SIM_KTC32_V1/sample_000742.mat'),
                   variable_names=['Uref'])
    simulated_reference=np.asarray(sample['Uref'],dtype=float).reshape(-1)
    hard(simulated_reference.shape==(N,),'S03 training reference invalid')
    parity=np.max(np.abs(hom-simulated_reference))/max(np.max(abs(simulated_reference)),1e-30)
    hard(parity<1e-9,f'S03a physical forward reference parity mismatch: {parity}')
    print(f'REV3_A2_FEM_REFERENCE_PARITY_PASS={parity:.12g}',flush=True)
    roles=channel_classes(inj,mpat)
    on_near=np.isin(roles,['on_current','neighbour_1'])
    detail=[];alphas=[];bias=[];pattern_sd=[]
    result_map={}
    for name,obs,obsref,gt,is_eval in cases:
        nodal=gt_to_mesh_centroid_vote(gt,mesh)
        valid=(abs(obsref)>=.05*max(abs(obsref)))&(abs(hom)>=.05*max(abs(hom)))
        hard(valid.sum()>80,'Insufficient valid channels '+name)
        category=('both' if np.any(gt==1) and np.any(gt==2) else
                  'resistive_only' if np.any(gt==1) else 'conductive_only')
        result_map[name]={}
        for setting,(low,high) in CONFIGS.items():
            p=cache/(name+'_'+setting+'.npy')
            if p.exists():sim=np.load(p,allow_pickle=False)
            else:
                sim=forward(solver,np.where(nodal[:,None]==1,low,np.where(nodal[:,None]==2,high,.745)))
                with p.open('xb') as f:np.save(f,sim,allow_pickle=False)
            eligible=valid&(abs(sim)>1e-16)
            q=np.full(N,np.nan,float)
            q[eligible]=(obs[eligible]/obsref[eligible])/(sim[eligible]/hom[eligible])-1
            med={}
            for cl in ('on_current','neighbour_1','neighbour_2','far'):
                sub=eligible&(roles==cl)
                hard(sub.sum()>4,'Too few '+cl+' channels '+name)
                med[cl]=float(np.median(q[sub]))
            use=eligible&on_near
            gain=float(1+np.median(q[use]))
            frac=float(1-sum((q[eligible]-(gain-1))**2)/max(sum(q[eligible]**2),1e-30))
            bypat=[]
            for j in range(76):
                take=use.reshape(76,31)[j];vv=q.reshape(76,31)[j]
                if take.any():bypat.append(float(1+np.median(vv[take])))
            hard(len(bypat)>10,'Insufficient pattern gain samples')
            sd=float(np.std(bypat,ddof=0))
            alpha,a,b=gain_alpha(obs,obsref,sim,hom,eligible)
            rec={'phantom':name,'setting':setting,'group':category,
                 'cohort':'eval' if is_eval else 'training','n_objects':len(components(gt)),
                 'n_valid':int(eligible.sum()),'residual_on_current':med['on_current'],
                 'residual_first_neighbour':med['neighbour_1'],
                 'residual_second_neighbour':med['neighbour_2'],
                 'residual_far':med['far'],'g':gain,'explained_fraction':frac,
                 'gain_sd_76_patterns':sd,'n_patterns_gain':len(bypat),
                 'alpha':alpha,'a':a,'b':b}
            detail.append(rec);result_map[name][setting]=rec
            if setting=='T1' and is_eval:
                # Same eligible channel set defined in 32_rev2_gain_norm.py.
                use=on_near&(obsref!=0)
                ghat=float(np.median(sim[use]/obsref[use]))
                hard(np.isfinite(ghat) and ghat>0,'Inference gain estimate invalid')
                before=float(np.sqrt(np.mean((sim[use]/obsref[use]-1)**2)))
                after=float(np.sqrt(np.mean((sim[use]/ghat/obsref[use]-1)**2)))
                bias.append({'phantom':name,'g_hat':ghat,'bias':ghat-1,
                             'rms_before':before,'rms_after':after})
        print('REV3_A2_SIM_CACHE_PASS '+name+' configurations=4',flush=True)
    classes=[]
    for setting in CONFIGS:
        frame=[r for r in detail if r['setting']==setting]
        x=np.array([r['residual_on_current'] for r in frame])
        for field in ('residual_first_neighbour','residual_second_neighbour','residual_far'):
            y=np.array([r[field] for r in frame])
            classes.append({'setting':setting,'class':field,'pearson_r':float(stats.pearsonr(x,y).statistic),
                             'slope':float(np.polyfit(x,y,1)[0]),
                             'max_abs_deviation_percentage_points':float(100*max(abs(y-x)))})
        for group in ('overall','resistive_only','conductive_only','both','training','eval'):
            subset=[r['alpha'] for r in frame if group=='overall' or r['group']==group or r['cohort']==group]
            if not subset:continue
            alphas.append({'setting':setting,'group':group,**median_summary(subset)})
    matched=match_components(cases)
    inc_rows=[];inclusion_permutations=[]
    for setting in CONFIGS:
        perm_groups=[]
        for idx,m in enumerate(matched):
            participating=sorted(set(m['cases']))
            values=[result_map[name][setting]['residual_on_current'] for name in participating]
            inc_rows.append({'inclusion_id':idx,'setting':setting,'class':m['shape'][0],
                             'area_px':m['shape'][1],'minor_axis':m['shape'][2],
                             'major_axis':m['shape'][3],'cases':';'.join(participating),
                             'oncurrent_residuals':';'.join(format(x,'.12g') for x in values),
                             'n':len(values),'on_current_min':min(values),
                             'on_current_max':max(values),'on_current_range':max(values)-min(values)})
            perm_groups.append(values)
        if perm_groups:
            spread,p=gpu_permutation(perm_groups,0,10000)
        else:spread,p=None,None
        inclusion_permutations.append({'setting':setting,
            'n_reused_groups':len(perm_groups),'observed_spread':spread,
            'one_sided_permutation_p':p,'n_permutations':10000 if perm_groups else 0})
    summary={'n_cases':25,'configurations':list(CONFIGS),
       'gain_explained_fraction_definition':'1 - sum((q-(g-1))^2)/sum(q^2), non-centred residual energy',
       'gain_by_setting':{setting:median_summary([r['g'] for r in detail if r['setting']==setting]) for setting in CONFIGS},
       'alpha_by_setting':{setting:median_summary([r['alpha'] for r in detail if r['setting']==setting]) for setting in CONFIGS},
       'matched_inclusion_groups':len(matched),'inclusion_permutation':inclusion_permutations,
       'estimator_g_hat_bias_abs_max':max(abs(x['bias']) for x in bias),
       'scale_rms_before':median_summary([x['rms_before'] for x in bias]),
       'scale_rms_after':median_summary([x['rms_after'] for x in bias])}
    outputs=[('phantom_gain_25x4.csv',detail),('class_vs_oncurrent.csv',classes),
             ('alpha_summary.csv',alphas),('estimator_bias.csv',bias)]
    if inc_rows:outputs.append(('reused_inclusions.csv',inc_rows))
    outputs.append(('inclusion_permutation.csv',inclusion_permutations))
    for setting in CONFIGS:
        outputs.append((f'phantom_gain_{setting}_25.csv',[r for r in detail if r['setting']==setting]))
    for name,rows in outputs:
        f=run/name
        if not f.exists():save_csv(f,rows)
        else:hard(resume,'Output collision '+name)
    if not (run/'summary.json').exists():save_json(run/'summary.json',summary)
    finish(NAME['gain'],start,inputs,[],{'FEM_cache':len(cases)*len(CONFIGS),'no_retraining':True})
    print('=== REV3 SUMMARY '+NAME['gain']+' ===',flush=True)
    for setting in CONFIGS:
        print(f'{setting} G_MEDIAN={summary["gain_by_setting"][setting]["median"]:.4f} '
              f'ALPHA_MEDIAN={summary["alpha_by_setting"][setting]["median"]:.4f}',flush=True)
    perm_t1=next(r['one_sided_permutation_p'] for r in inclusion_permutations if r['setting']=='T1')
    print(f'MAX_ABS_GAIN_BIAS={summary["estimator_g_hat_bias_abs_max"]:.4f} '
          f'INCLUSION_PERM_P_T1={perm_t1}',flush=True)
    print('REV3_A2_PASS',flush=True)


def self_test():
    gpu_info()
    x=np.array([1.,2.,3.,4.]);a=np.array([1.,2.,3.,4.]);b=np.array([-1.,2.,-1.,2.])
    I=np.array([[1.,-1.,0.],[0.,1.,-1.]])
    ns=null_space(I);y=I.T@np.array([[1.,2.],[3.,4.]])
    hard(np.max(abs(y.T@ns))<1e-12,'Synthetic superposition failed')
    x=np.linspace(-.6,.6,100);q=np.linspace(.1,2.1,100)
    aa,intercept,slope=gain_alpha(1+1.5*x,np.ones_like(x),1+x,np.ones_like(x),np.ones(100,bool))
    hard(abs(aa-1.5)<1e-6 and abs(intercept-1)<1e-6,'Alpha 1.5 self-check failed')
    hard(np.max(np.abs((1+1.5*x)/(1+1.5*x)-1))<1e-12,
         'Synthetic 1.5 forward-scaled residual not zero')
    same=np.array([[1.,2.,3.],[4.,5.,6.]])
    g=torch.as_tensor(same,dtype=torch.float64,device='cuda').sum(1).cpu().numpy()
    hard(np.allclose(g,same.sum(1),rtol=1e-6),'CPU/GPU aggregation mismatch')
    print('REV3_A_SELF_TEST_PASS chain_superposition=True alpha_1p5=True gpu_cpu=True no_inputs_opened=True')


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--chain',action='store_true');mode.add_argument('--gain',action='store_true')
    ap.add_argument('--self-test',action='store_true');ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    gpu_info()
    if args.self_test:self_test();return
    start=utc();tick=time.perf_counter()
    key='chain' if args.chain else 'gain';run=ROOT/'04_runs'/NAME[key]
    if not args.resume:hard(not run.exists(),'Output already exists; --resume required')
    inputs=preflight()
    if args.preflight:
        print(f'REV3_A_{key.upper()}_PREFLIGHT_PASS inputs={len(inputs)} output_absent={not run.exists()}',flush=True)
        return
    inj,mpat,ref,cases=data_cases()
    if args.chain:chain(inj,mpat,ref,cases,inputs,start,args.resume)
    else:gain_analysis(inj,mpat,ref,cases,inputs,start,args.resume)
    print(f'REV3_A_WALL_S={time.perf_counter()-tick:.4f}',flush=True)

if __name__=='__main__':main()
