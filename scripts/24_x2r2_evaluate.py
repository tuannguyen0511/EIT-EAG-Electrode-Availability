#!/usr/bin/env python3
"""EIT_EAG X2-R2: final exploratory one-seed, T6 + per-channel real voltage LOO.

Standalone: source functions copied from immutable 21_x2_common.py and
21c_x2_evaluate_s42.py, never imported from them. No training. The 203-mask
simulation table is SHA-verified and reused; the 600 test cases are not
re-inferred. Frozen X2 classical score rows are copied verbatim.

R1-global + T6 is reproduced against frozen corrected X2D real_scores before
per-channel calibrated predictions are evaluated. Outputs are exclusive-new.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, csv, hashlib, io, json, math, struct, zlib, tempfile
from pathlib import Path
from collections import defaultdict, Counter
import h5py, numpy as np, torch
from scipy import stats
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
X1 = ROOT/'04_runs/EAG_X1'
SIM = ROOT/'02_data_sim/SIM_16EL_V1'
PREREG = ROOT/'06_prereg/X2_PREREG_V1.md'
AMENDMENT = ROOT/'06_prereg/X2_AMENDMENT_1.md'
EXPECTED_PREREG = '8bd25afa4fd13f443f51d41afd945fa3712b78d23214795ddc9ac14ebbe96ea5'
EXPECTED_PROVENANCE = '6d6715a607fa8d264f8216dcf9d408184c7c5258c6e05dce8141801ebbe844e8'
N = 208
SEEDS=(42,)
ARMS=('B16','CA16')
BS=12
PERMS=10000
OUT=ROOT/'04_runs/EAG_X2R2_eval'
REPORT=ROOT/'05_reports/X2R2_16EL_FINAL.md'
BASE=ROOT/'04_runs/EAG_X2_eval_s42_exploratory'
T6RUN=ROOT/'04_runs/EAG_X2D/corrected'
LAYOUT=ROOT/'04_runs/EAG_X2D_LAYOUT_AUDIT'
DATASETS=(('REAL01',22),('REAL02',79))
KNOWN={
 '03_scripts/21_x2_common.py':'a414841d8dd52b3706500652503784d7b3bdfd16a0933782e3b3d3c28f13b8ef',
 '03_scripts/21c_x2_evaluate_s42.py':'22fd1a2781de14f31470e503a8b519f782b81f46aed2afadfc765d2c34607e4f',
 '03_scripts/21_x2_train.py':'ef2669b2dae942c5267cb97f85a427d7d60664b9aac0bbc47e695bcd82391729',
 '03_scripts/22e_x2d_T6_corrected_eval.py':'6af4879ba0a8ff583b916f337d5460ee4486b2d1df83df8ff17c666f20144f32',
 '04_runs/EAG_X2_classical/classical_x64.mat':'91d40a376648cb6c40b53a31e61aba0016eadf97f5dcb64ff013fb5a07fa1fc1',
 '04_runs/EAG_X2_classical/provenance.json':'d6c968e244ed5648c71b5a97173ad50546aa8d09333a25e7fa25442867d628b0',
 '04_runs/EAG_X2_eval_s42_exploratory/provenance.json':'5c4ca2e97a6551d47dd034605bdda1cc47b810d09006cedd89360194b2a30c38',
 '06_prereg/X2_PREREG_V1.md':EXPECTED_PREREG,
 '04_runs/EAG_X1/provenance.json':EXPECTED_PROVENANCE,
}
CKPT_SHA={'B16':'d43b7ceb4b602fd912fbcfc12ffe27d9563b0aa68ccb9a1dfeaec9608512dbfa',
'CA16':'69152a69619e2aff031ea826310b04cbd44ea295f2b4432c032f1c92c839d6b0'}
INPUTS={}

def hard(cond,why):
    if not bool(cond): raise RuntimeError('X2R2_HARD_STOP: '+str(why))

def safe(relative):
    p=Path(relative)
    if not p.is_absolute():p=ROOT/p
    p=p.resolve()
    hard(p.is_relative_to(ROOT.resolve()),'Out-of-project path: '+str(p))
    hard(not any('evaluationdata' in part.lower() for part in p.parts),'Forbidden EvaluationData path')
    if p.is_relative_to((ROOT/'01_data_real/REAL01_TBD').resolve()):
        for part in p.relative_to((ROOT/'01_data_real/REAL01_TBD').resolve()).parts:
            part=part.lower()
            if part.endswith('.mat') and part[:2].isdigit():
                hard(int(part[:2])<=22,'REAL01 cases 23-35 forbidden')
            if part.startswith('case_') and part[5:7].isdigit():
                hard(int(part[5:7])<=22,'REAL01 GT case 23-35 forbidden')
    return p

def sha(path):
    h=hashlib.sha256()
    with safe(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def record(path, expected=None):
    p=safe(path);hard(p.is_file(),'Missing input: '+str(p))
    rel=p.relative_to(ROOT).as_posix();actual=sha(p)
    hard(expected is None or actual==expected,'SHA256 mismatch: '+rel)
    hard(rel not in INPUTS or INPUTS[rel]==actual,'Input mutated during run: '+rel)
    INPUTS[rel]=actual
    return p

def read_json(path,expected=None):
    return json.loads(record(path,expected).read_text('utf-8'))

def read_csv(path,expected=None):
    with record(path,expected).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def atomic_bytes(path,data):
    path=safe(path)
    hard(path.parent.is_dir() and not path.exists(),'Output occupied or missing parent: '+str(path))
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.pending',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        hard(not path.exists(),'Output appeared concurrently')
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def atomic_csv(path,rows):
    hard(len(rows)>0,'Cannot write empty CSV')
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic_bytes(path,s.getvalue().encode('utf-8'))

def atomic_json(path,value):
    atomic_bytes(path,(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())

def save_fig(fig,name):
    for ext in ('png','svg'):
        p=OUT/f'{name}.{ext}'
        hard(not p.exists(),'Figure exists '+str(p))
        fd,tmp=tempfile.mkstemp(prefix='x2r2_',suffix='.'+ext,dir=OUT);os.close(fd)
        try:
            fig.savefig(tmp,format=ext,dpi=600,bbox_inches='tight')
            hard(not p.exists(),'Figure appeared concurrently')
            os.replace(tmp,p)
        finally:Path(tmp).unlink(missing_ok=True)
    plt.close(fig)

def provenance_input_index(provenance):
    """Normalize X1 provenance *keys* across Windows/POSIX, never hashes.

    X1-A stored REAL01 and REAL02 paths with backslashes. Later stages
    stored slash-separated keys. All keys refer to repository-relative files.
    Reject ambiguous normalized keys rather than choosing an arbitrary hash.
    """
    raw=provenance.get('input_sha256')
    hard(isinstance(raw,dict), 'X1 provenance input_sha256 must be an object')
    indexed={}
    for original,digest in raw.items():
        hard(isinstance(original,str) and isinstance(digest,str),
             'Invalid X1 input provenance record')
        rel=original.replace('\\','/')
        parts=rel.split('/')
        hard(bool(parts) and all(s not in ('','.','..') for s in parts)
             and ':' not in parts[0],f'Invalid X1 relative provenance key: {original}')
        hard(rel not in indexed,
             f'Ambiguous normalized X1 provenance key: {rel}')
        hard(len(digest)==64 and all(ch in '0123456789abcdef' for ch in digest),
             f'Invalid SHA256 in X1 provenance: {original}')
        indexed[rel]=digest
    hard(len(indexed)==len(raw),'X1 provenance key collision')
    return indexed


def manifest(test=False,verify_hashes=True):
    with safe(SIM/'manifest.csv').open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    hard(len(rows)==52, 'Manifest chunk count must equal 52')
    for n,row in enumerate(rows):
        hard(row['file']==f'chunk_{n:03d}.mat' and int(row['n_samples'])==1000,'Unexpected chunk order/count')
        if n==51 and not test: continue
        if verify_hashes: hard(sha(SIM/row['file'])==row['sha256'],f'Chunk SHA mismatch: {row["file"]}')
    return rows


def split():
    with safe(SIM/'split.csv').open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    hard(len(rows)==52000, 'Split cardinality mismatch')
    for n,row in enumerate(rows,1):
        expect='train' if n<=50000 else ('val' if n<=51000 else 'test')
        hard(int(row['id'])==n and row['split']==expect, 'Split order/label mismatch')
    return rows


def read_ref():
    with h5py.File(safe(X1/'Uref16.mat'),'r') as f:
        hard('Uref' in f,f'Missing Uref; keys={list(f.keys())}')
        u=np.asarray(f['Uref'],np.float64).reshape(-1)
    hard(u.shape==(N,) and np.isfinite(u).all() and np.max(abs(u))>0,'Invalid Uref')
    return u


def read_protocol():
    with h5py.File(safe(X1/'protocol16.mat'),'r') as f:
        for name in ('inj_pairs','meas_pairs'):
            hard(name in f,f'Missing {name}; keys={list(f.keys())}')
        inj=np.asarray(f['inj_pairs']).T.astype(int)
        meas=np.asarray(f['meas_pairs']).transpose(2,1,0).astype(int)
    hard(inj.shape==(16,2) and meas.shape==(16,13,2),'Protocol mismatch')
    hard(np.all((inj>=1)&(inj<=16)) and np.all((meas>=1)&(meas<=16)), 'Protocol electrodes out of range')
    return inj,meas


def physical_mask(e_off, inj,meas):
    off=np.asarray(e_off,dtype=int).reshape(-1)
    hard(len(off)==len(np.unique(off)) and np.all((off>=1)&(off<=16)), 'Invalid off electrodes')
    good_i=~np.isin(inj,off).any(axis=1)
    good_m=~np.isin(meas,off).any(axis=2)
    return (good_i[:,None] & good_m).reshape(-1).astype(np.uint8)


def battery():
    inj,meas=read_protocol()
    b=json.loads(safe(X1/'mask_battery_16.json').read_text('utf-8'))
    hard(b.get('status')=='FROZEN' and b.get('n_unique')==203 and b.get('n_raw')==261,'Mask battery invalid')
    info=b['unique_masks']
    with np.load(safe(X1/'masks16.npz'),allow_pickle=False) as z:
        hard(set(z.files)=={'masks','ids','k'},f'Unexpected masks keys={z.files}')
        masks=np.asarray(z['masks'],np.uint8)
        ids=[str(v) for v in z['ids']]
        kval=np.asarray(z['k'],int)
    hard(masks.shape==(203,208) and len(info)==203,'Battery shape wrong')
    seen=[]
    for i,rec in enumerate(info):
        hard(str(rec['mask_id'])==ids[i] and int(rec['k'])==kval[i],f'Mask identity mismatch {i}')
        hard(np.array_equal(physical_mask(rec['E_off'],inj,meas),masks[i]),f'Mask channel mismatch {i}')
        hard(int(masks[i].sum())==int(rec['N_valid']),'Mask N_valid mismatch')
        aliases={a['family'] for a in rec['aliases']}
        seen.append(bool(aliases.intersection({'C','R'})))
    hard(sum(bool(set(a['family'] for a in x['aliases'])&{'C','R'}) and bool(set(a['family'] for a in x['aliases'])&{'D','P'}) for x in info)==19,'Seen/unseen 19 alias rule mismatch')
    hard(int((kval==0).sum())==1 and np.all(masks[kval==0]==1),'Full mask missing')
    return info,masks,np.asarray(seen,bool)


def norm(u,ref):
    ref=np.asarray(ref,np.float64).reshape(-1)
    hard(ref.shape==(208,) and np.isfinite(ref).all(),'Reference invalid')
    return (np.asarray(u,np.float64)-ref)/np.maximum(abs(ref),0.05*max(abs(ref)))


def sim_moments():
    # All 50k train samples, componentwise ddof=0. Validation/test never used.
    ref=read_ref(); ss=np.zeros(208,np.float64); sq=np.zeros(208,np.float64)
    rows=manifest(test=False,verify_hashes=True)
    for ci in range(50):
        with h5py.File(safe(SIM/rows[ci]['file']),'r') as f:
            u=np.asarray(f['U'],np.float64)
        z=norm(u,ref)
        ss+=z.sum(axis=0);sq+=(z*z).sum(axis=0)
    mu=ss/50000; sig=np.sqrt(np.maximum(0,sq/50000-mu*mu))
    hard(np.isfinite(mu).all() and np.isfinite(sig).all() and (sig>0).all(),'Sim train sigma zero/nonfinite')
    return mu,sig


def disk_mask(hw=64):
    yy,xx=np.mgrid[:hw,:hw];return ((xx+0.5-hw/2)**2+(yy+0.5-hw/2)**2)<=(hw/2)**2


def binary_metrics(pred,gt,disk):
    p=np.asarray(pred,bool)&disk;t=np.asarray(gt,bool)&disk
    inter=int((p&t).sum());psum=int(p.sum());tsum=int(t.sum())
    dice=2*inter/(psum+tsum) if psum+tsum else 1.0
    iou=inter/(psum+tsum-inter) if psum+tsum-inter else 1.0
    return float(dice),float(iou)


def otsu_binary(x,disk):
    data=np.abs(np.asarray(x,np.float64))[disk]
    hard(data.size>0 and np.isfinite(data).all(),'Invalid classical inside-disk values')
    if float(data.max())==float(data.min()):
        return np.zeros_like(disk,bool)
    hist,edges=np.histogram(data,bins=256,range=(float(data.min()),float(data.max())))
    prob=hist/hist.sum();omega=np.cumsum(prob);means=np.cumsum(prob*np.arange(256))
    sigma=(means[-1]*omega-means)**2/np.maximum(omega*(1-omega),1e-30)
    sigma[-1]=-1;idx=int(np.argmax(sigma));threshold=0.5*(edges[idx]+edges[idx+1])
    return (np.abs(x)>threshold)&disk


def real01_case(case):
    hard(1<=case<=22,'Prohibited REAL01 case')
    with h5py.File(safe(f'01_data_real/REAL01_TBD/{case:02d}.mat'),'r') as f:
        for key in ('vh','v_diff_clean'):
            hard(key in f,f'REAL01 {case} missing {key}; keys={list(f.keys())}')
        vh=np.asarray(f['vh'],np.float64).reshape(-1)
        diff=np.asarray(f['v_diff_clean'],np.float64).reshape(-1)
    hard(vh.shape==diff.shape==(208,) and np.isfinite(vh).all() and np.isfinite(diff).all(),f'REAL01 {case} nonfinite')
    gt_path=f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{case:02d}/gt_mask_64.csv'
    gt=np.loadtxt(safe(gt_path),delimiter=',')
    hard(gt.shape==(64,64) and np.isfinite(gt).all(),'REAL01 GT shape invalid')
    return vh+diff,vh,(gt!=0),diff


def real02_case(case):
    hard(1<=case<=79,'Invalid REAL02 case')
    rel=f'01_data_real/REAL02_Deng_79/eit_real_{case:02d}.mat'
    d=loadmat(safe(rel),variable_names=['vh_clean','vi_clean','gt_mask_64','material_group','object_count'])
    for k in ('vh_clean','vi_clean','gt_mask_64','material_group','object_count'):
        hard(k in d,f'Missing {k} in {rel}; available={list(d)}')
    vh=np.asarray(d['vh_clean'],np.float64).reshape(-1)
    vi=np.asarray(d['vi_clean'],np.float64).reshape(-1)
    gt=np.asarray(d['gt_mask_64'])
    material=''.join(np.asarray(d['material_group']).reshape(-1).astype(str).tolist()).strip().lower()
    count=int(np.asarray(d['object_count']).reshape(-1)[0])
    hard(vh.shape==vi.shape==(208,) and gt.shape==(64,64) and np.isfinite(vh).all() and np.isfinite(vi).all() and np.isfinite(gt).all(),'REAL02 invalid')
    return vi,vh,(gt!=0),material,count


def mat5_first_22_columns(path):
    """Read the permitted 208x22 prefix of one MAT v5 numeric matrix.

    Supports uncompressed miMATRIX and zlib miCOMPRESSED, and never
    materializes bytes encoding columns 23..35 (even when compressed).
    """
    path=safe(path)
    with path.open('rb') as fh:
        header=fh.read(128)
        hard(len(header)==128 and header[126:128]==b'IM', 'Expected little-endian MAT5')
        raw=fh.read(8)
        hard(len(raw)==8,'MAT5 top tag absent')
        top,n=struct.unpack('<II',raw)
        hard(top in (14,15), f'Unknown MAT5 top tag {top}')
        if top==14:
            start=fh.tell()
            def getprefix(want):
                hard(want<=n,'Selective access exceeds matrix element')
                fh.seek(start);return fh.read(want)
        else:
            compressed_start=fh.tell()
            def getprefix(want):
                fh.seek(compressed_start)
                d=zlib.decompressobj();out=bytearray();processed=0;remaining=b''
                while len(out)<want:
                    if not remaining:
                        count=min(256,n-processed)
                        hard(count>0,'Truncated MAT5 compressed data')
                        remaining=fh.read(count);hard(len(remaining)==count,'MAT5 compressed short read')
                        processed+=count
                    value=d.decompress(remaining,want-len(out))
                    out.extend(value);remaining=d.unconsumed_tail
                    hard(not d.eof or len(out)>=want,'MAT5 output ends before permitted prefix')
                return bytes(out)
        prefix=getprefix(1024)
        pos=0
        if top==15:
            ty,size=struct.unpack_from('<II',prefix,0)
            hard(ty==14,'Compressed container lacks miMATRIX')
            pos=8
        def tag_at(at):
            word=struct.unpack_from('<I',prefix,at)[0]
            if word>>16:
                typ=word&0xffff;sz=word>>16;dat=at+4;nextpos=at+8
            else:
                typ=word;sz=struct.unpack_from('<I',prefix,at+4)[0]
                dat=at+8;nextpos=at+8+((sz+7)//8)*8
            return typ,sz,dat,nextpos
        typ,sz,dat,pos=tag_at(pos);hard(typ==6,'Array flags must be miUINT32')
        typ,sz,dat,pos=tag_at(pos);hard(typ==5 and sz==8,'Expected 2D MAT5 dimensions')
        dims=struct.unpack_from('<ii',prefix,dat)
        hard(dims==(208,35),f'Forbidden/unexpected MAT5 table dimensions {dims}')
        typ,sz,dat,pos=tag_at(pos)
        hard(typ in (1,2),'MAT5 variable name type invalid')
        name=prefix[dat:dat+sz].decode('ascii')
        hard(name=='V_diff_Practical_208',f'Unexpected table variable {name}')
        typ,sz,dat,pos=tag_at(pos)
        hard(typ==9 and sz==208*35*8,'Expected MAT5 double precision real matrix')
        prefix_22=getprefix(dat+208*22*8)
        values=np.frombuffer(prefix_22[dat:dat+208*22*8],dtype='<f8').reshape((208,22),order='F').copy()
        hard(np.isfinite(values).all(),'Nonfinite REAL01 permitted voltage table columns')
        return values


class DoubleConv(nn.Module):
    def __init__(self,ci,co):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.BatchNorm2d(co),nn.ReLU(inplace=True),nn.Conv2d(co,co,3,padding=1),nn.BatchNorm2d(co),nn.ReLU(inplace=True))
    def forward(self,x):return self.net(x)


class FCUNet(nn.Module):
    def __init__(self):
        super().__init__();self.fc=nn.Linear(416,4096)
        self.enc1=DoubleConv(1,32);self.enc2=DoubleConv(32,64);self.enc3=DoubleConv(64,128);self.enc4=DoubleConv(128,256)
        self.dec3=DoubleConv(384,128);self.dec2=DoubleConv(192,64);self.dec1=DoubleConv(96,32)
        self.out=nn.Conv2d(32,3,1)
    def forward(self,x):
        e1=self.enc1(self.fc(x).reshape(-1,1,64,64))
        e2=self.enc2(F.max_pool2d(e1,2));e3=self.enc3(F.max_pool2d(e2,2));e4=self.enc4(F.max_pool2d(e3,2))
        d3=self.dec3(torch.cat((F.interpolate(e4,size=e3.shape[-2:],mode='bilinear',align_corners=False),e3),dim=1))
        d2=self.dec2(torch.cat((F.interpolate(d3,size=e2.shape[-2:],mode='bilinear',align_corners=False),e2),dim=1))
        d1=self.dec1(torch.cat((F.interpolate(d2,size=e1.shape[-2:],mode='bilinear',align_corners=False),e1),dim=1))
        return F.interpolate(self.out(d1),size=(256,256),mode='bilinear',align_corners=False)
def load_model(arm,seed):
    run=ROOT/f'04_runs/EAG_X2_{arm}_s{seed}'
    cp=torch.load(safe(run/'best.pt'),map_location='cpu',weights_only=False)
    hard(cp['arm']==arm and int(cp['seed'])==seed,'Checkpoint owner mismatch')
    model=FCUNet().cuda().eval()
    model.load_state_dict(cp['model'],strict=True)
    return model


def predict_batch(model, normalized, mask, resolution=256):
    outputs=[]
    for start in range(0,len(normalized),BS):
        end=min(start+BS,len(normalized))
        m=np.broadcast_to(mask.astype(np.float32),(end-start,208))
        x=np.concatenate([normalized[start:end]*m,m],axis=1).astype(np.float32)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(torch.from_numpy(x).cuda())
        hard(bool(torch.isfinite(logits).all().item()),'Nonfinite network prediction')
        if resolution==64:
            logits=F.avg_pool2d(logits.float(),kernel_size=4,stride=4)
        outputs.append(logits.argmax(1).byte().cpu().numpy())
    return np.concatenate(outputs,axis=0)


def spearman(x,y):
    result=stats.spearmanr(x,y)
    hard(np.isfinite(result.statistic),'Undefined Spearman correlation')
    return float(result.statistic)


def orbit_analysis(info,means,arm):
    grouped=defaultdict(list)
    orbitmeans=defaultdict(list)
    for r in info:
        grouped[(int(r['k']),r['orbit_id'])].append(np.mean([means[(arm,seed,r['mask_id'])] for seed in SEEDS]))
    within=[]
    for (k,orbit),values in grouped.items():
        orbitmeans[k].append(float(np.mean(values)))
        if len(values)>=2:within.append(float(max(values)-min(values)))
    between=[float(max(v)-min(v)) for k,v in orbitmeans.items() if len(v)>=2]
    hard(len(within)>0 and len(between)>0,'Orbit comparisons undefined')
    w=float(np.median(within));b=float(np.median(between))
    return {'arm':arm,'n_orbits_with_multiple_members':len(within),'median_within_orbit_range':w,
      'median_between_orbit_range_same_k':b,'P_X1_supported':bool(w<=0.01 and w<=0.2*b)}, within,between


def design(k,nvalid):
    v=sorted(set(k))
    X=np.column_stack([np.ones(len(k))]+[(k==j).astype(float) for j in v[1:]]+[nvalid.astype(float)])
    hard(np.linalg.matrix_rank(X)==X.shape[1],'P-X3 OLS baseline rank deficient')
    return X


def ols_r2(X,y):
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    sst=np.sum((y-y.mean())**2)
    hard(sst>1e-20,'P-X3 score outcome has no variance')
    return 1-float(np.sum((y-X@beta)**2)/sst)


def permuted_delta(X,y,desc,k):
    # Frisch-Waugh-Lovell, identical nested OLS ΔR² to 1e-8 tolerance.
    pinv=np.linalg.pinv(X);ry=y-X@(pinv@y)
    residual=lambda D:D-(D@pinv.T)@X.T
    rd=residual(desc.reshape(1,-1))[0]
    sst=float(np.sum((y-y.mean())**2));den=float(rd@rd)
    hard(den>1e-24,'P-X3 descriptor collinear with baseline')
    observed=float((ry@rd)**2/den/sst)
    strata=[np.flatnonzero(k==j) for j in np.unique(k)]
    rng=np.random.default_rng(0);count=0
    for s in range(0,PERMS,128):
        n=min(128,PERMS-s);draw=np.tile(desc,(n,1))
        for row in draw:
            for ix in strata:row[ix]=desc[rng.permutation(ix)]
        R=residual(draw)
        lens=np.einsum('ij,ij->i',R,R)
        vals=np.zeros(n);ok=lens>1e-24
        vals[ok]=(R[ok]@ry)**2/lens[ok]/sst
        count+=int(np.count_nonzero(vals>=observed-1e-14))
    return observed,(count+1)/(PERMS+1)


def px3(info,oed,means,arm):
    rows=[]
    valid=[(i,r) for i,r in enumerate(info) if int(r['N_valid'])>0]
    ids=[i for i,_ in valid]
    k=np.array([int(info[i]['k']) for i in ids],int)
    nv=np.array([int(info[i]['N_valid']) for i in ids],float)
    y=np.array([np.mean([means[(arm,seed,info[i]['mask_id'])] for seed in SEEDS]) for i in ids])
    X=design(k,nv);base=ols_r2(X,y)
    for key in ('OED_D','log_OED_A','inj_rank'):
        desc=np.array([float(oed[i][key]) for i in ids],float)
        delta=ols_r2(np.column_stack([X,desc]),y)-base
        fwl,p=permuted_delta(X,y,desc,k)
        hard(abs(delta-fwl)<1e-7,f'OLS/FWL mismatch {key}')
        rows.append({'arm':arm,'descriptor':key,'n_masks':len(ids),'baseline_R2':base,
                     'delta_R2':delta,'permutation_p':p,'Holm_p':None})
    pvals=sorted([(r['permutation_p'],i) for i,r in enumerate(rows)])
    previous=0.
    for rank,(pvalue,i) in enumerate(pvals):
        previous=max(previous,(3-rank)*pvalue)
        rows[i]['Holm_p']=min(1.,previous)
        rows[i]['P_X3_supported']=(bool(rows[i]['delta_R2']>=.05 and rows[i]['Holm_p']<.05)
                                    if rows[i]['descriptor']=='OED_D' else None)
    return rows


def corrected_inputs(x,mu,sigma,mask):
    # a,b from other real cases only, among the valid channels for this mask.
    valid=np.flatnonzero(mask)
    if len(valid)==0:return np.zeros_like(x,dtype=np.float32)
    z=(x-mu)/sigma
    sub=z[:,valid];count=len(sub);nvalid=len(valid)
    s=sub.sum();ss=(sub*sub).sum()
    a=(s-sub.sum(axis=1))/((count-1)*nvalid)
    second=(ss-(sub*sub).sum(axis=1))/((count-1)*nvalid)
    b=np.sqrt(np.maximum(second-a*a,0))
    hard((b>0).all() and np.isfinite(b).all(),'R1 leave-one-case-out std zero/nonfinite')
    zprime=np.clip((z-a[:,None])/b[:,None],-8.,8.)
    return (mu+sigma*zprime).astype(np.float32)


def paired_ci(values,rep=10000):
    values=np.asarray(values,float);hard(len(values)>1 and np.isfinite(values).all(),'Bootstrap invalid')
    rng=np.random.default_rng(0);bs=np.empty(rep,float)
    for i in range(rep):bs[i]=values[rng.integers(0,len(values),len(values))].mean()
    return float(values.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))

# --- X2-R2 orchestration; no dynamic imports of project source files. ---

def read_fixed_evidence():
    hard(Path(__file__).resolve()==safe('03_scripts/24_x2r2_evaluate.py'),
         'Install script in 03_scripts/24_x2r2_evaluate.py')
    hard(not OUT.exists() and not REPORT.exists(),'X2R2 output directory/report already exists; no overwrite')
    for name,expected in KNOWN.items():record(name,expected)
    hard(AMENDMENT.is_file(),
         'Binding 06_prereg/X2_AMENDMENT_1.md is missing; supply the original Director file, never synthesize')
    amend_text=record(AMENDMENT).read_text('utf-8')
    hard(len(amend_text.strip())>0,'Empty amendment')
    print('X2R2_AMENDMENT_SHA256='+sha(AMENDMENT),flush=True)
    hard(sha(PREREG)==EXPECTED_PREREG and sha(X1/'provenance.json')==EXPECTED_PROVENANCE,
         'Preregistration/X1 changed')
    x1=json.loads((X1/'provenance.json').read_text('utf-8'))
    hard(x1.get('status')=='COMPLETE' and x1.get('n_masks_unique')==203,'X1 incomplete')
    idx=provenance_input_index(x1)
    base=read_json(BASE/'provenance.json',KNOWN['04_runs/EAG_X2_eval_s42_exploratory/provenance.json'])
    hard(base['status']=='X2E_EXPLORATORY_S42_COMPLETE','Baseline X2 evaluation status')
    hard({(x['arm'],int(x['seed'])) for x in base['models']}=={('B16',42),('CA16',42)},
         'Baseline model identity')
    t6p=read_json(T6RUN/'provenance.json')
    hard(t6p.get('status')=='X2D_T6_CORRECTED_EXPLORATORY_COMPLETE'
         and t6p.get('transform')=='T6_TRANSPOSE' and t6p.get('classical_unchanged') is True,
         'Frozen T6 evidence invalid')
    lay=read_json(LAYOUT/'provenance.json')
    hard(lay.get('verdict')=='SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED' and lay.get('real_labels_accessed') is False,
         'T6 correction not established solely on simulation')
    for res in ('64','256'):
        hard(int(lay['resolutions'][res]['T6_exact_count'])==200 and
             int(lay['resolutions'][res]['sample_count'])==200,'Layout proof incomplete')
    for arm in ARMS:
        st=read_json(f'04_runs/EAG_X2_{arm}_s42/status.json')
        hard(st['status']=='X2T_PASS' and st.get('test_accessed') is False and
             st['arm']==arm and int(st['seed'])==42 and int(st['epochs'])==60,
             'Checkpoint state invalid: '+arm)
        record(f'04_runs/EAG_X2_{arm}_s42/best.pt',CKPT_SHA[arm])
        hard(st['best_sha256']==CKPT_SHA[arm],'Checkpoint digest status mismatch')
        man=read_json(f'04_runs/EAG_X2_{arm}_s42/manifest.json')
        hard(man['x1_provenance_sha256']==EXPECTED_PROVENANCE and
             man['prereg_sha256']==EXPECTED_PREREG,'Checkpoint provenance')
    for rel in ('04_runs/EAG_X1/Uref16.mat','04_runs/EAG_X1/protocol16.mat',
          '04_runs/EAG_X1/masks16.npz','04_runs/EAG_X1/mask_battery_16.json',
          '04_runs/EAG_X1/oed16.csv','04_runs/EAG_X1/symmetry16.json',
          '04_runs/EAG_X1/registration.json','02_data_sim/SIM_16EL_V1/split.csv',
          '02_data_sim/SIM_16EL_V1/manifest.csv'):
        expected=idx.get(rel) or x1.get('output_sha256',{}).get(Path(rel).name)
        hard(expected is not None,'Missing X1 frozen reference: '+rel)
        record(rel,expected)
    for real in [f'01_data_real/REAL01_TBD/{i:02d}.mat' for i in range(1,23)]+[
                  f'01_data_real/REAL02_Deng_79/eit_real_{i:02d}.mat' for i in range(1,80)]+[
                  '01_data_real/REAL01_TBD/V_diff_Practical_208.mat']+[
                  f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{i:02d}/gt_mask_64.csv'
                  for i in range(1,23)]:
        hard(real in idx, 'Real source lacks frozen X1 provenance: '+real)
        record(real,idx[real]) # hash bytes only; never deserialize 35-column REAL01 table
    manifest_rows=manifest(test=True,verify_hashes=False)
    for r in manifest_rows:
        record(SIM/r['file'],r['sha256'])
    assert_split=split()
    hard([int(v['id']) for v in assert_split[51000:51600]]==list(range(51001,51601)),
         'Frozen simulation test IDs incorrect')
    # Frozen source results: all checked against their own final provenance.
    for key,digest in base['files_sha256'].items():
        p=(ROOT/'05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md') if key=='X2_16EL_RESULTS.md' else BASE/key
        record(p,digest)
    for key,digest in t6p['output_sha256'].items():record(key,digest)
    for key,digest in lay['output_sha256'].items():record(key,digest)
    cp=read_json('04_runs/EAG_X2_classical/provenance.json')
    hard(cp['status']=='X2C_COMPLETE' and int(cp['case_count'])==101 and int(cp['conditions'])==204,
         'Classical source integrity')
    hard(cp['classical_sha256']==sha(ROOT/'04_runs/EAG_X2_classical/classical_x64.mat'),
         'Classical volume hash changed')
    info,masks,seen=battery()
    return info,masks,seen,base,t6p,idx


def real_inputs():
    # Never use the MAT5 full-table loader. Only 208x22 permitted prefix.
    tab=mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    real={}
    for dom,n in DATASETS:
        x=[]; gt=[];materials=[];counts=[]
        for case in range(1,n+1):
            if dom=='REAL01':
                u,ref,mask,delta=real01_case(case)
                hard(np.linalg.norm(delta-tab[:,case-1])/max(np.linalg.norm(tab[:,case-1]),1e-30)<=1e-6,
                     f'REAL01 permitted table identity case={case}')
                mat='';num=0
            else:
                u,ref,mask,mat,num=real02_case(case)
            # P1 is ALWAYS per-case measured vh, never the homogeneous SIM reference.
            x.append(norm(u,ref));gt.append(mask);materials.append(mat);counts.append(num)
        real[dom]={'x':np.stack(x).astype(np.float64),'gt':np.stack(gt).astype(bool),
                   'mat':materials,'nobj':counts}
        hard(real[dom]['x'].shape==(n,208),'P1 real data shape')
        print(f'X2R2_REAL_INPUT_PASS dataset={dom} cases={n} channels=208',flush=True)
    return real


def loo_channel_calibration(x,mu_sim,sigma_sim):
    """Per-channel, dataset-specific, leave-one-case-out moments, ddof=0.

    Full 208 channel moments are fit on OTHER cases only; mask is applied
    after the calibrated x' is constructed. This differs from R1-global.
    """
    n,channels=x.shape
    hard(channels==208 and n>2,'Invalid real calibration cohort')
    mu=np.empty_like(x,dtype=np.float64)
    sd=np.empty_like(x,dtype=np.float64)
    for i in range(n):
        other=np.concatenate((x[:i],x[i+1:]),axis=0)
        mu[i]=np.mean(other,axis=0)
        sd[i]=np.std(other,axis=0,ddof=0)
    hard(np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd>1e-12),
         'Real leave-one-case-out per-channel sigma<=1e-12 or nonfinite')
    raw_z=(x-mu_sim)/sigma_sim
    z0=(x-mu)/sd
    hard(np.isfinite(raw_z).all() and np.isfinite(z0).all(),'Nonfinite z before clip')
    z=np.clip(z0,-8.0,8.0)
    calibrated=(mu_sim+sigma_sim*z).astype(np.float32)
    hard(np.isfinite(calibrated).all(),'Calibrated input contains NaN/Inf')
    return calibrated,mu,sd,raw_z,z0,z


def stat_rows(dom,x,mu,sd,raw_z,z0,z):
    rows=[]
    for typ,a in (('sim_train_moments_before',raw_z),('real_LOO_before_clip',z0),
                  ('real_LOO_after_clip',z)):
        rows.append({'dataset':dom,'variant':typ,'n_cases':len(x),'channels':208,'ddof':0,
            'mean_abs_z':float(np.mean(np.abs(a))),
            'max_abs_z':float(np.max(np.abs(a))),
            'clip_fraction_gt8':float(np.mean(np.abs(a)>8.0)),
            'fraction_at_boundary_8':float(np.mean(np.abs(a)>=8.0))})
    return rows


def build_keyed(rows,name):
    out={}
    for r in rows:
        key=(r['dataset'],r['arm'],int(r['case']),int(r['condition']))
        hard(key not in out,'Duplicate '+name+' identity: '+str(key))
        out[key]=r
    return out


def t6(a):
    return np.swapaxes(a,-2,-1).copy()


def target_class(dom,material,num):
    if dom!='REAL02' or num!=1:return None
    return 1 if 'acrylic' in material else 2 if 'metal' in material else None


def score_row(pred,gt,disk,base_row,material,num):
    dice,iou=binary_metrics(pred!=0,gt,disk)
    new=dict(base_row);new['dice']=dice;new['iou']=iou
    cls=target_class(base_row['dataset'],material,num)
    new['class_correct_dice']=(binary_metrics(pred==cls,gt,disk)[0] if cls is not None else '')
    return new


def compare_baseline(pred,raw_case,gt,refrow,disk,material,num,dom,arm,case,ci):
    # Identity required on EACH of 41,208 frozen R1-global/T6 predictions.
    fixed=t6(pred)
    d,i=binary_metrics(fixed!=0,gt,disk)
    hard(abs(d-float(refrow['dice']))<=1e-9 and abs(i-float(refrow['iou']))<=1e-9,
         f'R1-global T6 identity fail {dom} {arm} case={case} condition={ci}')
    cls=target_class(dom,material,num)
    if cls is not None and refrow['class_correct_dice']!='':
        c_d=binary_metrics(fixed==cls,gt,disk)[0]
        hard(abs(c_d-float(refrow['class_correct_dice']))<=1e-9,
             f'R1-global class-correct identity fail {dom} {arm} case={case} condition={ci}')


def frozen_sim_metrics(info,base):
    # Reuse the frozen 600x203 SIM KTC scores ONLY after source SHA checks.
    scores=read_csv(BASE/'sim_mask_scores.csv',base['files_sha256']['sim_mask_scores.csv'])
    hard(len(scores)==406,'Frozen sim table != 2*203 rows')
    expected={(arm,record['mask_id']) for arm in ARMS for record in info}
    actual={(r['arm'],r['mask_id']) for r in scores}
    hard(actual==expected and len(actual)==406,'Sim model/mask IDs mismatch')
    means={(r['arm'],42,r['mask_id']):float(r['score_ktc']) for r in scores}
    gates=[];orbits=[];px3_rows=[]
    oed=read_csv(X1/'oed16.csv')
    hard(len(oed)==203 and all(a['mask_id']==b['mask_id'] for a,b in zip(info,oed)),
         'SIM OED order mismatch')
    for arm in ARMS:
        vals=np.array([means[(arm,42,r['mask_id'])] for r in info],float)
        full=float(vals[next(i for i,r in enumerate(info) if int(r['k'])==0)])
        rho=spearman(np.array([int(r['k']) for r in info]),vals)
        gates.append({'arm':arm,'seed':42,'full_ktc':full,
                 'spearman_score_k':rho,'G2_pass':bool(full>=0.70 and rho<0)})
        orbit,_,_=orbit_analysis(info,means,arm)
        orbits.append(orbit)
        px3_rows+=px3(info,oed,means,arm)
        print(f'X2R2_G2 arm={arm} full_KTC={full:.9f} Spearman={rho:.9f} PASS={full>=.7 and rho<0}',flush=True)
    # Match frozen G2 / orbit / permutation tables to avoid a silent semantic change.
    oldg=read_csv(BASE/'g2.csv',base['files_sha256']['g2.csv'])
    oldorb=read_csv(BASE/'orbit_results.csv',base['files_sha256']['orbit_results.csv'])
    oldpx=read_csv(BASE/'px3_permutation.csv',base['files_sha256']['px3_permutation.csv'])
    for got in gates:
        old=next(r for r in oldg if r['arm']==got['arm'])
        hard(abs(float(old['full_ktc'])-got['full_ktc'])<1e-12 and
             abs(float(old['spearman_score_k'])-got['spearman_score_k'])<1e-12,'Frozen G2 discrepancy')
    for got in orbits:
        old=next(r for r in oldorb if r['arm']==got['arm'])
        for key in ('median_within_orbit_range','median_between_orbit_range_same_k'):
            hard(abs(float(old[key])-got[key])<1e-12,'Frozen orbit discrepancy '+key)
    for got in px3_rows:
        old=next(r for r in oldpx if r['arm']==got['arm'] and r['descriptor']==got['descriptor'])
        for key in ('delta_R2','permutation_p','Holm_p'):
            hard(abs(float(old[key])-float(got[key]))<1e-10,'Frozen PX3 discrepancy '+key)
    print('X2R2_FROZEN_SIM_STATISTICAL_IDENTITY_PASS masks=203 samples=600',flush=True)
    return gates,orbits,px3_rows,scores


def bootstrap_rows(rows):
    keyed=build_keyed(rows,'bootstrap')
    final=[]
    for domain in ('REAL01','REAL02','POOLED'):
        cases=([(d,j) for d,n in DATASETS for j in range(1,n+1)] if domain=='POOLED'
               else [(domain,j) for j in range(1,dict(DATASETS)[domain]+1)])
        for condition_name in ('all_203','explicit_full'):
            for left,right in (('B16','CLASSICAL'),('CA16','CLASSICAL'),('CA16','B16')):
                diffs=[]
                for dom,case in cases:
                    def get(arm):
                        if condition_name=='explicit_full':
                            return float(keyed[(dom,arm,case,0)]['dice'])
                        v=[float(keyed[(dom,arm,case,k)]['dice']) for k in range(1,204)]
                        return float(np.mean(v))
                    diffs.append(get(left)-get(right))
                mean,lo,hi=paired_ci(diffs,rep=10000)
                final.append({'dataset':domain,'condition':condition_name,'contrast':left+'-'+right,
                         'n_cases':len(cases),'mean_delta_dice':mean,'ci95_low':lo,'ci95_high':hi,
                         'P_X2_supported':(bool(lo<=0<=hi or mean<0.01) if left=='CA16' else '')})
    hard(len(final)==18,'Bootstrap cardinality')
    return final


def summaries(rows,info,seen):
    groups=[];detail=[]
    for dom,n in DATASETS:
        for arm in ('B16','CA16','CLASSICAL'):
            sub=[r for r in rows if r['dataset']==dom and r['arm']==arm]
            hard(len(sub)==n*204,f'Real condition count mismatch {dom} {arm}')
            for cond,pred in (('all_203',lambda r:int(r['condition'])>0),
                              ('explicit_full',lambda r:int(r['condition'])==0)):
                a=[r for r in sub if pred(r)]
                groups.append({'dataset':dom,'arm':arm,'condition':cond,'n':len(a),
                               'mean_dice':float(np.mean([float(r['dice']) for r in a])),
                               'mean_iou':float(np.mean([float(r['iou']) for r in a]))})
            for title in ('full','all_canonical','seen_family','unseen_family')+tuple(f'k_{k}' for k in range(7)):
                def chosen(r):
                    ci=int(r['condition'])
                    if title=='full':return ci==0
                    if ci==0:return False
                    if title=='all_canonical':return True
                    if title=='seen_family':return bool(seen[ci-1])
                    if title=='unseen_family':return not bool(seen[ci-1])
                    return int(r['k'])==int(title[2:])
                a=[r for r in sub if chosen(r)]
                if not a:continue
                cc=[float(r['class_correct_dice']) for r in a if r['class_correct_dice']!='']
                detail.append({'dataset':dom,'arm':arm,'group':title,'N_predictions':len(a),
                               'mean_dice':float(np.mean([float(r['dice']) for r in a])),
                               'mean_iou':float(np.mean([float(r['iou']) for r in a])),
                               'n_class_correct':len(cc),
                               'mean_class_correct_dice':float(np.mean(cc)) if cc else ''})
    hard(len(groups)==12,'Summary row count')
    return groups,detail


def compare_reference(new,old):
    idx={(r['dataset'],r['arm'],r['condition']):r for r in old}
    out=[]
    for r in new:
        ref=idx[(r['dataset'],r['arm'],r['condition'])]
        out.append({'dataset':r['dataset'],'arm':r['arm'],'condition':r['condition'],
          'r1_T6_dice':float(ref['mean_dice']),'per_channel_T6_dice':r['mean_dice'],
          'delta_dice':r['mean_dice']-float(ref['mean_dice']),
          'r1_T6_iou':float(ref['mean_iou']),'per_channel_T6_iou':r['mean_iou'],
          'delta_iou':r['mean_iou']-float(ref['mean_iou'])})
        if r['arm']=='CLASSICAL':
            hard(abs(out[-1]['delta_dice'])<1e-12 and abs(out[-1]['delta_iou'])<1e-12,
                 'Classical summary changed')
    return out


def figure_k(rows,info):
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,dom in zip(axs,('REAL01','REAL02')):
        for arm in ('B16','CA16','CLASSICAL'):
            sub=[r for r in rows if r['dataset']==dom and r['arm']==arm and int(r['condition'])>0]
            xs=list(range(7));ys=[]
            for k in xs:
                a=[float(r['dice']) for r in sub if int(r['k'])==k]
                hard(bool(a),f'Missing k={k} {dom} {arm}')
                ys.append(float(np.mean(a)))
            ax.plot(xs,ys,marker='o',label=arm)
        ax.set(xlabel='Lost electrodes, k',title=dom,xticks=list(range(7)),ylim=(0,1))
        ax.grid(alpha=.25)
    axs[0].set_ylabel('Binary object Dice');axs[1].legend(loc='best')
    fig.tight_layout();save_fig(fig,'fig_x2r2_real_k')


def figure_gallery(real,gallery,info):
    key=next((j+1 for j,r in enumerate(info) if r['family']=='C' and
              int(r['k'])==4 and r['E_off']==[1,2,3,4]),None)
    hard(key is not None,'Contiguous k4 mask missing')
    entries=[('REAL01',i) for i in range(1,7)]+[('REAL02',i) for i in range(1,9)]
    fig,axs=plt.subplots(14,7,figsize=(12,19))
    titles=['GT','B16 full','CA16 full','Classical full','B16 C-k4','CA16 C-k4','Classical C-k4']
    for j,title in enumerate(titles):axs[0,j].set_title(title,fontsize=9)
    for ix,(dom,case) in enumerate(entries):
        truth=real[dom]['gt'][case-1]
        panels=[truth,gallery[(dom,case,'B16',0)],gallery[(dom,case,'CA16',0)],
            gallery[(dom,case,'CLASSICAL',0)],gallery[(dom,case,'B16',key)],
            gallery[(dom,case,'CA16',key)],gallery[(dom,case,'CLASSICAL',key)]]
        for j,im in enumerate(panels):
            axs[ix,j].imshow(im,cmap='gray',vmin=0,vmax=(2 if j in (1,2,4,5) else 1),
                             interpolation='nearest')
            axs[ix,j].set_xticks([]);axs[ix,j].set_yticks([])
        axs[ix,0].set_ylabel(f'{dom} {case:02d}',fontsize=8)
    fig.tight_layout();save_fig(fig,'fig_x2r2_gallery')


def make_report(gates,orbits,px3rows,statsrows,compare,summary,bootstrap,ref_boot,detail):
    s=['# EIT_EAG X2-R2: 16-electrode final evaluation (single seed 42)','',
       '**Scientific classification:** post hoc exploratory, not confirmatory under X2_PREREG_V1.','',
       '## Method and integrity','',
       '- B16 and CA16 seed 42 checkpoints are immutable; no training.',
       '- Measured per-case reference P1: REAL01 `vh`; REAL02 `vh_clean`.',
       '- Each 208-channel real input uses channelwise leave-one-case-out mean/std (ddof=0) within its own dataset,',
       '  clipped z-score [-8,8], transformed to simulation train moments, then the frozen physical mask.',
       '- 256-to-64 average pooling is applied to logits BEFORE argmax; T6 is the output transpose.',
       '- The R1-global+T6 implementation is reproduced against every frozen X2D T6 real Dice/IoU result.',
       '- Simulation scores reuse original verified first 600 test IDs and all 203 masks.',
       '- All classical rows are copied verbatim from the frozen X2 evaluation; no classical recomputation.',
       '- Calibration uses other real cases only and never uses real ground-truth labels.',
       '- Two distinct normalization methods are compared; the channelwise method is not the unmodified source-only VOLTAGE_SCALE_METHOD_V1.','',
       '## Simulation gate G2 / orbit P-X1 / OED P-X3','',
       '| Arm | Full KTC | Spearman(score,k) | G2 | Orbit within | Orbit between | P-X1 |',
       '|---|---:|---:|---|---:|---:|---|']
    for a,b in zip(gates,orbits):
        s.append(f"| {a['arm']} | {a['full_ktc']:.6f} | {a['spearman_score_k']:.6f} | {a['G2_pass']} | "
                 f"{b['median_within_orbit_range']:.6f} | {b['median_between_orbit_range_same_k']:.6f} | {b['P_X1_supported']} |")
    s+=['','| Arm | Descriptor | ΔR² | permutation p | Holm p | P-X3 |',
        '|---|---|---:|---:|---:|---|']
    for r in px3rows:
        s.append(f"| {r['arm']} | {r['descriptor']} | {r['delta_R2']:.6f} | "
                 f"{r['permutation_p']:.6f} | {r['Holm_p']:.6f} | {r['P_X3_supported']} |")
    s+=['','## Voltage statistics (208 channels, ddof=0)','',
        '| Dataset | Variant | Mean abs(z) | Max abs(z) | Fraction abs(z)>8 |',
        '|---|---|---:|---:|---:|']
    for r in statsrows:
        s.append(f"| {r['dataset']} | {r['variant']} | {r['mean_abs_z']:.6g} | "
                 f"{r['max_abs_z']:.6g} | {r['clip_fraction_gt8']:.6g} |")
    s+=['','## R1-global + T6 versus per-channel LOO + T6','',
        '| Dataset | Arm | Condition | R1 Dice | Channel LOO Dice | ΔDice | R1 IoU | Channel LOO IoU | ΔIoU |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in compare:
        s.append(f"| {r['dataset']} | {r['arm']} | {r['condition']} | "
                 f"{r['r1_T6_dice']:.6f} | {r['per_channel_T6_dice']:.6f} | {r['delta_dice']:+.6f} | "
                 f"{r['r1_T6_iou']:.6f} | {r['per_channel_T6_iou']:.6f} | {r['delta_iou']:+.6f} |")
    s+=['','## Real descriptive subsets','',
        '| Dataset | Arm | Subset | n predictions | Dice | IoU | Class-correct Dice |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in detail:
        v=r['mean_class_correct_dice'];ct=f'{v:.6f}' if v!='' else 'NA'
        s.append(f"| {r['dataset']} | {r['arm']} | {r['group']} | {r['N_predictions']} | "
                 f"{r['mean_dice']:.6f} | {r['mean_iou']:.6f} | {ct} |")
    s+=['','## Paired case bootstrap: 10,000, seed 0, 203-mask mean or explicit full','',
        '| Dataset | Condition | Contrast | n cases | ΔDice | CI95 | P-X2 |',
        '|---|---|---|---:|---:|---|---|']
    for r in bootstrap:
        s.append(f"| {r['dataset']} | {r['condition']} | {r['contrast']} | {r['n_cases']} | "
                 f"{r['mean_delta_dice']:.6f} | [{r['ci95_low']:.6f}, {r['ci95_high']:.6f}] | {r['P_X2_supported']} |")
    s+=['','## R1-global + T6 reference bootstrap','',
        '| Dataset | Condition | Contrast | ΔDice | CI95 | P-X2 |','|---|---|---|---:|---|---|']
    for r in ref_boot:
        s.append(f"| {r['dataset']} | {r['condition']} | {r['contrast']} | "
                 f"{r['mean_delta_dice']:.6f} | [{r['ci95_low']:.6f}, {r['ci95_high']:.6f}] | {r['P_X2_supported']} |")
    s+=['','**Interpretation:** case bootstrap reflects real-case variation, not training-seed uncertainty.',
        'P-X2 rule: 95% CI includes zero OR mean CA16 minus B16 Dice < 0.01.',
        'The three-seed original preregistration is not complete.','',
        'Seed 42 only; T6 correction disclosed; Director decides.','']
    atomic_bytes(REPORT,'\n'.join(s).encode('utf-8'))


def identity_gate(info,masks,ref_rows,real,mu_sim,sigma_sim):
    """Check all frozen R1-global + T6 case/mask predictions before outputs."""
    disk=disk_mask()
    conditions=np.concatenate((np.ones((1,208),np.uint8),masks),axis=0)
    ref_index=build_keyed(ref_rows,'frozen T6')
    hard(len(ref_index)==101*204*3,'Frozen reference cardinality')
    grand=0
    for dom,n in DATASETS:
        data=real[dom];x=data['x']
        for arm in ARMS:
            model=load_model(arm,42)
            identity=0
            for ci,mask in enumerate(conditions):
                r1=corrected_inputs(x,mu_sim,sigma_sim,mask)
                pred=predict_batch(model,r1,mask,resolution=64)
                for i in range(n):
                    ref=ref_index[(dom,arm,i+1,ci)]
                    compare_baseline(pred[i],None,data['gt'][i],ref,disk,
                                     data['mat'][i],data['nobj'][i],dom,arm,i+1,ci)
                    identity+=1
                if ci and ci%51==0:
                    print(f'X2R2_R1_IDENTITY_PROGRESS dataset={dom} arm={arm} conditions={ci+1}/204',flush=True)
            hard(identity==n*204,'Frozen R1 identity incomplete')
            grand+=identity
            print(f'X2R2_R1_FROZEN_IDENTITY_PASS dataset={dom} arm={arm} predictions={identity}',flush=True)
            del model;torch.cuda.empty_cache()
    hard(grand==41208,'Not all frozen T6 outputs reproduced')
    print('X2R2_STAGE1_IDENTITY_COMPLETE predictions=41208 no_outputs=True',flush=True)


def run_real(info,masks,seen,ref_rows,real,mu_sim,sigma_sim):
    disk=disk_mask()
    conditions=np.concatenate((np.ones((1,208),dtype=np.uint8),masks),axis=0)
    hard(conditions.shape==(204,208),'Condition count invalid')
    ref_index=build_keyed(ref_rows,'frozen T6')
    hard(len(ref_index)==101*204*3,'Frozen corrected row cardinality invalid')
    classical=[r for r in ref_rows if r['arm']=='CLASSICAL']
    hard(len(classical)==101*204,'Frozen classical count mismatch')
    # Preserve the original field order and values for every classical row.
    rows=list(classical)
    gallery={};statsrows=[];loo_rows=[]
    for dom,n in DATASETS:
        x=real[dom]['x'];data=real[dom]
        adjusted,mean_re,sd_re,zsim,zunclipped,zclip=loo_channel_calibration(x,mu_sim,sigma_sim)
        statsrows+=stat_rows(dom,x,mean_re,sd_re,zsim,zunclipped,zclip)
        for i in range(n):
            for ch in range(208):
                loo_rows.append({'dataset':dom,'case':i+1,'channel':ch+1,
                                 'real_LOO_mu':mean_re[i,ch],'real_LOO_sigma':sd_re[i,ch]})
        for arm in ARMS:
            model=load_model(arm,42)
            # Stage 3: independent calibrated channel LOO + same inference and T6.
            for ci,mask in enumerate(conditions):
                pred=predict_batch(model,adjusted,mask,resolution=64)
                fixed=t6(pred)
                for i in range(n):
                    ref=ref_index[(dom,arm,i+1,ci)]
                    new=score_row(fixed[i],data['gt'][i],disk,ref,
                                  data['mat'][i],data['nobj'][i])
                    rows.append(new)
                    if i< (6 if dom=='REAL01' else 8) and ci in (0,CONTIG_K4):
                        gallery[(dom,i+1,arm,ci)]=fixed[i].copy()
                if ci and ci%51==0:
                    print(f'X2R2_CAL_PROGRESS dataset={dom} arm={arm} conditions={ci+1}/204',flush=True)
            del model;torch.cuda.empty_cache()
        print(f'X2R2_REAL_COMPLETE dataset={dom} cases={n} conditions=204',flush=True)
    # Obtain images for gallery only; retain frozen classical score rows unchanged.
    with h5py.File(safe('04_runs/EAG_X2_classical/classical_x64.mat'),'r') as f:
        ds=f['X'];hard(ds.shape==(64,64,204,101),'Classical HDF5 schema changed')
        for dom,n in DATASETS:
            offset=0 if dom=='REAL01' else 22
            for ci in (0,CONTIG_K4):
                raw=np.asarray(ds[:,:,ci,offset:offset+(6 if dom=='REAL01' else 8)]).transpose(2,1,0)
                for i,mat in enumerate(raw):
                    gallery[(dom,i+1,'CLASSICAL',ci)]=otsu_binary(mat,disk)
    hard(len(rows)==101*204*3,'Corrected real row count')
    original_classical=[r for r in rows if r['arm']=='CLASSICAL']
    hard(original_classical==classical,'Classical rows changed')
    print('X2R2_REAL_FROZEN_IDENTITY_PASS predictions=41208 classical_unchanged=20604',flush=True)
    return rows,statsrows,loo_rows,gallery


def audit_outputs():
    hard(OUT.is_dir() and REPORT.is_file(),'X2R2 output/report missing')
    p=json.loads((OUT/'provenance.json').read_text('utf-8'))
    hard(p.get('status')=='X2R2_FINAL_EXPLORATORY_COMPLETE'
         and p.get('seed')==42 and p.get('classical_unchanged') is True
         and p.get('training_performed') is False,'X2R2 provenance incomplete')
    for name,digest in p['input_sha256'].items():
        hard(sha(name)==digest,'X2R2 frozen input changed: '+name)
    for name,digest in p['output_sha256'].items():
        hard(sha(name)==digest,'X2R2 output changed: '+name)
    with (OUT/'real_scores.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    hard(len(rows)==61812,'Output real row count')
    print(f'X2R2_AUDIT_HASH_PASS inputs={len(p["input_sha256"])} outputs={len(p["output_sha256"])} rows={len(rows)}',flush=True)
    print('X2R2_FINAL_AUDIT_PASS',flush=True)


def self_test():
    hard(np.array_equal(t6(np.arange(16).reshape(4,4)),np.arange(16).reshape(4,4).T),
         'T6 self-test failed')
    test=np.array([[1.0,2.0,3.0],[2,3,6],[4,5,9],[3,4,7]],float)
    mu0=np.array([0.1,0.2,0.3]);sig0=np.array([2.,3.,4.])
    # Explicitly test the same algorithm at 208 channels.
    x=np.tile(test[:,:1],(1,208))+np.arange(208)[None,:]*0.01
    m=np.zeros(208);s=np.ones(208)
    _,a,b,before,unc,clip=loo_channel_calibration(x,m,s)
    hard(np.all(b>1e-12) and np.isfinite(clip).all(),'LOO test invalid')
    hard(abs(a[0,0]-np.mean(x[1:,0]))<1e-12,'LOO train excludes case itself')
    hard(np.array_equal(clip,np.clip(unc,-8,8)),'Clip test invalid')
    k=np.array([0,0,1,1,2,2]);nv=np.array([208,207,100,90,30,25],float)
    hard(design(k,nv).shape==(6,4),'P-X3 design smoke test')
    p=paired_ci([-.1,.2,.3],rep=100)
    hard(np.isfinite(p).all(),'Bootstrap smoke test')
    print('X2R2_SELF_TEST_PASS layout=T6 channel_LOO=True bootstrap=True no_files_accessed=True',flush=True)


def main():
    global CONTIG_K4
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    if args.self_test:self_test();return
    if args.audit:audit_outputs();return
    info,masks,seen,base,t6prov,x1idx=read_fixed_evidence()
    CONTIG_K4=next((j+1 for j,r in enumerate(info) if r['family']=='C'
                  and int(r['k'])==4 and r['E_off']==[1,2,3,4]),None)
    hard(CONTIG_K4 is not None,'Contiguous k=4 mask missing')
    if args.preflight:
        print('X2R2_PREFLIGHT_PASS seed=42 no_outputs=True GT_not_deserialized=True',flush=True)
        return
    hard(torch.cuda.is_available(),'Frozen checkpoint inference requires CUDA')
    # All X1/X2 source hashes pass before reading real labels.
    reference=read_csv(T6RUN/'real_scores_corrected.csv')
    baseline=read_csv(BASE/'real_scores.csv',base['files_sha256']['real_scores.csv'])
    hard(len(reference)==61812 and len(baseline)==61812,'Frozen reference row count')
    original=[r for r in baseline if r['arm']=='CLASSICAL']
    hard([r for r in reference if r['arm']=='CLASSICAL']==original,
         'Classical row content changed in frozen corrected reference')
    info_oed=read_csv(X1/'oed16.csv')
    gates,orbits,px3rows,sim_rows=frozen_sim_metrics(info,base)
    real=real_inputs()
    mu_sim,sg_sim=sim_moments()
    # Source SIM moments are train-only; 50 chunks already SHA-verified above.
    print('X2R2_SIM_MOMENTS_PASS train=50000 ddof=0 channels=208',flush=True)
    # The exclusive-new run directory is allocated after all gates/preparation.
    hard(not OUT.exists() and not REPORT.exists(),'Concurrent output appeared')
    identity_gate(info,masks,reference,real,mu_sim,sg_sim)
    hard(not OUT.exists() and not REPORT.exists(),'Output created during identity gate')
    OUT.mkdir(exist_ok=False)
    rows,statsrows,loo_rows,gallery=run_real(info,masks,seen,reference,real,mu_sim,sg_sim)
    masked_summary,detail=summaries(rows,info,seen)
    ref_summary,_=summaries(reference,info,seen)
    compared=compare_reference(masked_summary,ref_summary)
    boot=bootstrap_rows(rows)
    oldboot=bootstrap_rows(reference)
    # Frozen prior R1 result, same case-level bootstrap for 203 masks.
    prior_boot=read_csv(T6RUN/'real_case_bootstrap.csv')
    for old in prior_boot:
        refrow=next(q for q in oldboot if q['dataset']==old['dataset']
                    and q['condition']=='all_203' and q['contrast']==old['contrast'])
        for key in ('mean_delta_dice','ci95_low','ci95_high'):
            hard(abs(float(old[key])-float(refrow[key]))<1e-12,
                 'R1 T6 frozen bootstrap identity failed: '+key)
    atomic_csv(OUT/'real_scores.csv',rows)
    atomic_csv(OUT/'input_voltage_statistics.csv',statsrows)
    atomic_csv(OUT/'real_LOO_per_channel_parameters.csv',loo_rows)
    atomic_csv(OUT/'real_summary.csv',masked_summary)
    atomic_csv(OUT/'real_detailed_summary.csv',detail)
    atomic_csv(OUT/'paired_case_bootstrap.csv',boot)
    atomic_csv(OUT/'r1_T6_reference_bootstrap.csv',oldboot)
    atomic_csv(OUT/'r1_T6_vs_channel_T6.csv',compared)
    atomic_csv(OUT/'sim_mask_scores_frozen.csv',sim_rows)
    atomic_csv(OUT/'sim_g2.csv',gates)
    atomic_csv(OUT/'sim_orbits.csv',orbits)
    atomic_csv(OUT/'sim_px3.csv',px3rows)
    figure_k(rows,info)
    figure_gallery(real,gallery,info)
    make_report(gates,orbits,px3rows,statsrows,compared,masked_summary,boot,oldboot,detail)
    outputs={p.relative_to(ROOT).as_posix():sha(p) for p in OUT.iterdir() if p.is_file()}
    outputs[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
    record(__file__)
    provenance={'status':'X2R2_FINAL_EXPLORATORY_COMPLETE',
        'scientific_status':'EXPLORATORY_POST_HOC_SINGLE_SEED',
        'seed':42,'arms':list(ARMS),'n_real_cases':101,'conditions':204,'masks':203,
        'simulation_scoring':'REUSED_SHA_VERIFIED_FROZEN_X2_FIRST_600_TEST_IDS_203_MASKS',
        'simulation_test_ids':[51001,51600],
        'normalization':'P1_MEASURED_VH_PLUS_REAL_LOO_PER_CHANNEL_DDOF0_CLIP8_SIM_TRAIN_MOMENTS',
        'calibration_fit':'OTHER_CASES_SAME_DATASET_FULL_208_CHANNELS',
        'r1_T6_frozen_identity_predictions':41208,
        'classical_unchanged':True,'classical_rows':20604,
        't6_simulation_proof':'200_OF_200_EXACT_BOTH_64_256',
        'full_data_and_canonical_conditions':204,
        'training_performed':False,'checkpoint_changed':False,
        'real01_cases_23_35_loaded':False,'evaluationdata_accessed':False,
        'prereg_sha256':EXPECTED_PREREG,'amendment_sha256':sha(AMENDMENT),
        'input_sha256':dict(sorted(INPUTS.items())),
        'output_sha256':dict(sorted(outputs.items()))}
    atomic_json(OUT/'provenance.json',provenance)
    print('X2R2_REPORT_SHA256='+sha(REPORT),flush=True)
    print('X2R2_PROVENANCE_SHA256='+sha(OUT/'provenance.json'),flush=True)
    print('X2R2_EXECUTION_COMPLETE seed=42 cases=101 masks=203 conditions=204 classical_unchanged=20604',flush=True)

if __name__=='__main__':main()
