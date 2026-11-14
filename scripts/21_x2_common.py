#!/usr/bin/env python3
"""EIT_EAG X2 immutable-input utilities, FC-UNet and preregistered scoring.
This module never creates files in X1 and never accesses prohibited real cases.
"""
from __future__ import annotations
import csv, hashlib, io, json, math, os, tempfile, struct, zlib
from pathlib import Path
import h5py
import numpy as np
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
X1 = ROOT / '04_runs/EAG_X1'
SIM = ROOT / '02_data_sim/SIM_16EL_V1'
PREREG = ROOT / '06_prereg/X2_PREREG_V1.md'
EXPECTED_PREREG = '8bd25afa4fd13f443f51d41afd945fa3712b78d23214795ddc9ac14ebbe96ea5'
EXPECTED_PROVENANCE = '6d6715a607fa8d264f8216dcf9d408184c7c5258c6e05dce8141801ebbe844e8'
N=208
SEEDS=(42,43,44)
ARMS=('B16','CA16')


def hard(cond, why):
    if not bool(cond):
        raise RuntimeError('HARD_STOP: '+str(why))


def safe(relative):
    p=Path(relative)
    if not p.is_absolute(): p=ROOT/p
    p=p.resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Out-of-project input: '+str(p))
    hard(not any('evaluationdata' in s.lower() for s in p.parts), 'Forbidden EvaluationData input')
    if p.is_relative_to((ROOT/'01_data_real/REAL01_TBD').resolve()):
        sub=p.relative_to((ROOT/'01_data_real/REAL01_TBD').resolve()).parts
        for s in sub:
            if s.lower().endswith('.mat') and s[:2].isdigit():
                hard(int(s[:2])<=22, 'REAL01 case 23-35 prohibited')
            if s.startswith('case_') and len(s)>=7 and s[5:7].isdigit():
                hard(int(s[5:7])<=22, 'REAL01 GT case 23-35 prohibited')
    return p


def sha(p):
    h=hashlib.sha256()
    with safe(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()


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


def verify(prereq_real=False, test=False):
    hard(sha(PREREG)==EXPECTED_PREREG, 'X2 preregistration hash mismatch')
    provpath = X1/'provenance.json'
    hard(sha(provpath)==EXPECTED_PROVENANCE,'X1 provenance SHA256 mismatch')
    p=json.loads(provpath.read_text('utf-8'))
    hard(p.get('status')=='COMPLETE' and p.get('n_sim_samples')==52000 and p.get('n_masks_unique')==203,'X1 incomplete')
    input_index=provenance_input_index(p)
    # Verify each input used in the current stage, against immutable X1 provenance.
    required = ['04_runs/EAG_X1/Uref16.mat','04_runs/EAG_X1/protocol16.mat',
      '04_runs/EAG_X1/masks16.npz','04_runs/EAG_X1/mask_battery_16.json',
      '04_runs/EAG_X1/oed16.csv','04_runs/EAG_X1/symmetry16.json',
      '04_runs/EAG_X1/registration.json','02_data_sim/SIM_16EL_V1/split.csv',
      '02_data_sim/SIM_16EL_V1/manifest.csv']
    if prereq_real:
        required += ['04_runs/EAG_X1/real01_index.csv','04_runs/EAG_X1/real02_index.csv',
          '01_data_real/REAL01_TBD/V_diff_Practical_208.mat']
        required += [f'01_data_real/REAL01_TBD/{i:02d}.mat' for i in range(1,23)]
        required += [f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{i:02d}/gt_mask_64.csv' for i in range(1,23)]
        required += [f'01_data_real/REAL02_Deng_79/eit_real_{i:02d}.mat' for i in range(1,80)]
    for rel in required:
        # Canonical input keys differ in separators only. Do not synthesize a
        # hash and never use a basename fallback for raw REAL or SIM inputs.
        expected=input_index.get(rel)
        if expected is None and rel.startswith('04_runs/EAG_X1/'):
            expected=p.get('output_sha256',{}).get(Path(rel).name)
        hard(expected is not None,f'Input not in frozen X1 provenance: {rel}')
        hard(sha(rel)==expected, f'Input SHA mismatch: {rel}')
    manifests=manifest(test=test, verify_hashes=True)
    print(f'X2_INPUT_SHA256_PASS stages={"real" if prereq_real else "simulation"} chunks={len(manifests)}',flush=True)
    return p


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


def val_masks():
    inj,meas=read_protocol()
    masks=[physical_mask([],inj,meas)]
    for k in range(1,7): masks.append(physical_mask(range(1,k+1),inj,meas))
    sample=np.random.default_rng(7).choice(np.arange(1,17),size=4,replace=False)
    masks.append(physical_mask(sample,inj,meas))
    return np.stack(masks).astype(np.float32)


def norm(u,ref):
    ref=np.asarray(ref,np.float64).reshape(-1)
    hard(ref.shape==(208,) and np.isfinite(ref).all(),'Reference invalid')
    return (np.asarray(u,np.float64)-ref)/np.maximum(abs(ref),0.05*max(abs(ref)))


def train_arrays():
    U=np.empty((50000,208),dtype=np.float32)
    GT=np.empty((50000,256,256),dtype=np.uint8)
    rows=manifest(test=False,verify_hashes=True)
    for c in range(50):
        with h5py.File(safe(SIM/rows[c]['file']),'r') as f:
            hard(all(k in f for k in ('U','gt256','id')),f'Chunk missing fields {list(f.keys())}')
            hard(f['U'].shape==(1000,208) and f['gt256'].shape==(1000,256,256),'Chunk shape invalid')
            ids=np.asarray(f['id']).reshape(-1)
            hard(np.array_equal(ids,np.arange(c*1000+1,(c+1)*1000+1)),'Train ID mismatch')
            U[c*1000:(c+1)*1000]=np.asarray(f['U'])
            GT[c*1000:(c+1)*1000]=np.asarray(f['gt256'])
        if c%10==9: print(f'X2T_TRAIN_LOAD={c+1}/50',flush=True)
    hard(np.isfinite(U).all() and np.isin(GT,[0,1,2]).all(),'Train nonfinite or invalid labels')
    return U,GT


def partition600(kind):
    hard(kind in ('val','test'),'Invalid split selector')
    c=50 if kind=='val' else 51
    if kind=='test': manifest(test=True,verify_hashes=True)
    path=SIM/f'chunk_{c:03d}.mat'
    with h5py.File(safe(path),'r') as f:
        hard(f['U'].shape==(1000,208) and f['gt256'].shape==(1000,256,256),'Partition shape invalid')
        ids=np.asarray(f['id'][:600]).reshape(-1)
        hard(np.array_equal(ids,np.arange(c*1000+1,c*1000+601)),'Partition IDs wrong')
        u=np.asarray(f['U'][:600],np.float32)
        gt=np.asarray(f['gt256'][:600],np.uint8)
    hard(np.isfinite(u).all() and np.isin(gt,[0,1,2]).all(),'Partition invalid')
    return ids,u,gt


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


def atomic_bytes(path,blob):
    path=Path(path)
    hard(path.parent.is_dir() and not path.exists(),f'Output already exists/missing parent {path}')
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.pending',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(blob);f.flush();os.fsync(f.fileno())
        hard(not path.exists(),'Concurrent output appeared')
        os.replace(tmp,path)
    finally: Path(tmp).unlink(missing_ok=True)


def atomic_json(path,obj):
    atomic_bytes(path,(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode('utf-8'))


def atomic_csv(path,rows):
    hard(len(rows)>0,'Empty CSV')
    f=io.StringIO(newline=''); writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_bytes(path,f.getvalue().encode('utf-8'))


# Exact B0 FC-UNet architecture, input width adapted to 2*208.
import torch
from torch import nn
from torch.nn import functional as F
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

AXIS=np.arange(-160,161,dtype=np.float64)
XX,YY=np.meshgrid(AXIS,AXIS)
KERNEL=np.exp(-0.5*(XX*XX+YY*YY)/80**2)/np.sqrt(2*np.pi)
class FastKTC:
    def __init__(self, shape=(256,256)):
        self.shape=shape;h,w=shape
        self.fft_shape=(next_fast_len(h+320),next_fast_len(w+320))
        self.kfft=rfft2(KERNEL,s=self.fft_shape)
        self.correction=self.conv(np.ones(shape,np.float64))
        hard((self.correction>0).all(),'KTC correction zero')
    def conv(self,a):
        full=irfft2(rfft2(np.asarray(a,np.float64),s=self.fft_shape)*self.kfft,s=self.fft_shape)
        h,w=self.shape;return full[160:160+h,160:160+w]
    def truth(self,y):
        out=[]
        for cls in (2,1):
            a=(y==cls).astype(np.float64);mu=self.conv(a)/self.correction
            out.append((a,mu,mu-mu*mu))
        return out
    def score(self,yhat,cache):
        result=[]
        for cls,(a,ma,va) in zip((2,1),cache):
            b=(yhat==cls).astype(np.float64)
            mb=self.conv(b)/self.correction;vb=mb-mb*mb
            cov=self.conv(a*b)/self.correction-ma*mb
            ss=((2*ma*mb+1e-4)*(2*cov+9e-4))/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4))
            result.append(float(np.mean(ss)))
        v=0.5*sum(result);hard(np.isfinite(v),'Nonfinite KTC score');return v


def ktc_equivalence():
    # Independent FFT comparison; official scorer used only when vendor file is present.
    from scipy.signal import fftconvolve
    rng=np.random.default_rng(2026)
    for hw in (12,256):
        gt=rng.integers(0,3,(hw,hw));pred=rng.integers(0,3,(hw,hw));fast=FastKTC(gt.shape).score(pred,FastKTC(gt.shape).truth(gt))
        def ref(a,b):
            a=a.astype(float);b=b.astype(float)
            conv=lambda x:fftconvolve(x,KERNEL,mode='same')
            c=conv(np.ones_like(a));ma=conv(a)/c;mb=conv(b)/c
            va=conv(a*a)/c-ma*ma;vb=conv(b*b)/c-mb*mb
            co=conv(a*b)/c-ma*mb
            return float(np.mean((2*ma*mb+1e-4)*(2*co+9e-4)/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4))))
        expected=0.5*(ref(gt==2,pred==2)+ref(gt==1,pred==1))
        hard(abs(fast-expected)<1e-9,'KTC FFT equivalence mismatch')
    print('X2_KTC_FFT_EQUIVALENCE_PASS',flush=True)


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

# MAT Level-5 selective reader: only decompressed REAL01 columns 1..22.
# In particular scipy.io.loadmat(full_file) is NOT used on the 35-column table.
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

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight-classical',action='store_true')
    ap.add_argument('--preflight-evaluation',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        sample={'input_sha256':{
            '01_data_real\\REAL01_TBD\\01.mat':'a'*64,
            '02_data_sim/SIM_16EL_V1/split.csv':'b'*64}}
        idx=provenance_input_index(sample)
        hard(idx['01_data_real/REAL01_TBD/01.mat']=='a'*64 and
             idx['02_data_sim/SIM_16EL_V1/split.csv']=='b'*64,
             'Windows/POSIX provenance key normalization self-test failed')
        print('X2_PROVENANCE_KEY_NORMALIZATION_PASS',flush=True)
        ktc_equivalence();print('X2_COMMON_SELF_TEST_PASS')
    if args.preflight_classical or args.preflight_evaluation:
        verify(prereq_real=True,test=False)
        split();battery()
        table=mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
        for i in range(1,23):
            U,ref,gt,diff=real01_case(i)
            err=np.linalg.norm(diff-table[:,i-1])/max(np.linalg.norm(table[:,i-1]),1e-30)
            hard(err<=1e-6,f'REAL01 case {i} voltage vs legacy table relative difference {err}')
        for i in range(1,80):real02_case(i)
        if args.preflight_evaluation:
            for arm in ARMS:
                for seed in SEEDS:
                    p=ROOT/f'04_runs/EAG_X2_{arm}_s{seed}/status.json'
                    hard(p.is_file(),f'Missing training status {arm} {seed}')
                    state=json.loads(p.read_text('utf-8'))
                    hard(state['status'] in ('X2T_PASS','X2T_FAIL_VAL_LT_065'),'Training status missing')
        print('X2_REAL_SOURCE_PREFLIGHT_PASS real01=22 real02=79 no_test_access=True',flush=True)
