#!/usr/bin/env python3
"""X2/B16 CA16: preregistered 16-electrode FC-UNet training.
Run only after read-only preflight. Test chunk_051 is never accessed here.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,csv,json,random,tempfile,time
from datetime import datetime,timezone
import numpy as np
import h5py
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
import importlib.util
from pathlib import Path
_module_path=Path(__file__).with_name('21_x2_common.py')
_spec=importlib.util.spec_from_file_location('eit_x2_common',_module_path)
common=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(common)
ROOT=common.ROOT;X1=common.X1;SIM=common.SIM;PREREG=common.PREREG
sha=common.sha;safe=common.safe;hard=common.hard;verify=common.verify
read_ref=common.read_ref;read_protocol=common.read_protocol
physical_mask=common.physical_mask;battery=common.battery;val_masks=common.val_masks
train_arrays=common.train_arrays;partition600=common.partition600;norm=common.norm
atomic_json=common.atomic_json;FastKTC=common.FastKTC;FCUNet=common.FCUNet
ktc_equivalence=common.ktc_equivalence

EPOCHS=60;BATCH=32;VAL_BATCH=16
WEIGHTS_HASH='ccfeca4a1bc91a0b0a5347dbb96f6b2d8cd855a923468a97d39f0583d55fe921'

class TrainingDataset(Dataset):
    def __init__(self,U,gt,ref,inj,meas,arm,seed,library):
        self.U=U;self.gt=gt;self.ref=ref;self.inj=inj;self.meas=meas
        self.arm=arm;self.rng=np.random.default_rng(seed)
        self.contact_rng=np.random.default_rng(3000+seed) if arm=='CA16' else None
        self.D=library;self.full=physical_mask([],inj,meas).astype(np.float32)
    def __len__(self):return len(self.U)
    def __getitem__(self,i):
        # Same RNG sequence for mask and noise across arms; contact has independent RNG.
        if self.rng.random()<0.2:mask=self.full
        else:
            k=int(self.rng.choice([1,2,3,4,5,6]))
            if self.rng.random()<0.5:
                start=int(self.rng.integers(0,16));off=((start+np.arange(k))%16)+1
            else:off=self.rng.choice(np.arange(1,17),size=k,replace=False)
            mask=physical_mask(off,self.inj,self.meas).astype(np.float32)
        u=np.asarray(self.U[i],np.float64)
        if self.contact_rng is not None and self.contact_rng.random()<0.5:
            n=int(self.contact_rng.integers(0,4000))
            sign=1.0 if int(self.contact_rng.integers(0,2)) else -1.0
            u=u+sign*self.D[n].astype(np.float64)
        a=float(self.rng.uniform(0.0002,0.002))
        sigma=a*abs(self.ref)+0.0001*max(abs(self.ref))
        signal=norm(u+self.rng.normal(0,sigma),self.ref)
        x=np.concatenate((signal*mask,mask)).astype(np.float32)
        hard(x.shape==(416,) and np.isfinite(x).all(),'Invalid training vector')
        return torch.from_numpy(x),torch.from_numpy(self.gt[i].astype(np.int64))


def checkpoint(path,payload):
    # Atomic replacement allowed only inside this new run directory.
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.pending',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(payload,f);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def atomic_history(path,rows):
    fd,name=tempfile.mkstemp(prefix='history.',suffix='.pending',dir=path.parent)
    try:
        with os.fdopen(fd,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['epoch','loss','val_ktc','train_seconds','validation_seconds','gpu_peak_mib'])
            w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

@torch.inference_mode()
def validation(model,vu,vg,ref,masks,engine):
    model.eval();scores=0.0;total=0
    prepared=norm(vu,ref)
    for lo in range(0,len(vu),VAL_BATCH):
        hi=min(len(vu),lo+VAL_BATCH)
        caches=[engine.truth(g) for g in vg[lo:hi]]
        for mask in masks:
            mm=np.broadcast_to(mask,(hi-lo,208))
            x=np.concatenate((prepared[lo:hi]*mm,mm),axis=1).astype(np.float32)
            with torch.autocast('cuda',dtype=torch.float16): logit=model(torch.from_numpy(x).cuda())
            hard(bool(torch.isfinite(logit).all().item()),'Nonfinite validation logits')
            pred=logit.argmax(1).byte().cpu().numpy()
            for i in range(len(pred)):
                scores+=engine.score(pred[i],caches[i]);total+=1
        if hi%160==0 or hi==len(vu):print(f'X2T_VAL_PROGRESS={hi}/{len(vu)}',flush=True)
    hard(total==600*8,'Validation coverage not 4800 predictions')
    return scores/total


def preflight(arm,seed,run):
    hard(Path(__file__).resolve()==(ROOT/'03_scripts/21_x2_train.py').resolve(),'Training source installed in incorrect folder')
    hard(not run.exists(),'Training run directory exists; use --resume only for partial run')
    verify(prereq_real=False,test=False)
    common.split();info,masks,seen=battery();hard(len(info)==203 and len(val_masks())==8,'Mask count')
    hard(sha('02_data_sim/SIM_KTC32_V1/class_weights_v1.json')==WEIGHTS_HASH,'Class weights file SHA mismatch')
    hard(torch.cuda.is_available(),'CUDA is unavailable')
    ktc_equivalence();model=FCUNet().cuda().eval()
    with torch.inference_mode():
        with torch.autocast('cuda',dtype=torch.float16):out=model(torch.zeros((1,416),device='cuda'))
    hard(out.shape==(1,3,256,256) and bool(torch.isfinite(out).all().item()),'GPU forward test failed')
    print(f'X2T_PREFLIGHT_PASS arm={arm} seed={seed} test_chunk_not_accessed=True',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',required=True,choices=['B16','CA16'])
    ap.add_argument('--seed',required=True,type=int,choices=[42,43,44])
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    arm=args.arm;seed=args.seed
    run=ROOT/f'04_runs/EAG_X2_{arm}_s{seed}'
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    hard(sha(PREREG)==common.EXPECTED_PREREG,'Preregistration modified')
    if args.preflight:
        preflight(arm,seed,run);return
    hard(Path(__file__).resolve()==(ROOT/'03_scripts/21_x2_train.py').resolve(),'Wrong script path')
    hard(torch.cuda.is_available(),'CUDA required')
    hard((run.is_dir() and (run/'last.pt').is_file() and not (run/'status.json').exists() and not (run/'resume_attempt.json').exists()) if args.resume else not run.exists(),
         'Run already exists / resume ineligible')
    verify(prereq_real=False,test=False);common.split()
    weights_path='02_data_sim/SIM_KTC32_V1/class_weights_v1.json'
    hard(sha(weights_path)==WEIGHTS_HASH,'Class weights SHA mismatch')
    weight_data=json.loads(safe(weights_path).read_text('utf-8'))
    hard(weight_data.get('source_split')=='train' and len(weight_data['weights'])==3,'Weight schema')
    weights=np.asarray(weight_data['weights'],float)
    hard((weights>0).all() and np.isfinite(weights).all(),'Invalid weights')
    inj,meas=read_protocol();ref=read_ref();masks=val_masks()
    # All train/validation arrays read before creating the run directory.
    train_u,train_gt=train_arrays()
    val_ids,vu,vg=partition600('val')
    hard(np.array_equal(val_ids,np.arange(50001,50601)),'Fixed val sample selection invalid')
    library=None
    if arm=='CA16':
        expected='bbe352f0fa514a6cc6e72c0f8cd67fd59e1635271bb5d1ecfb93d30c661fb4c1'
        hard(sha(X1/'contact_library_16.mat')==expected,'Contact library SHA mismatch')
        with h5py.File(safe(X1/'contact_library_16.mat'),'r') as f:
            hard('D' in f,f'Contact library missing D: {list(f.keys())}')
            library=np.asarray(f['D'],np.float32)
        hard(library.shape==(4000,208) and np.isfinite(library).all(),'Contact library invalid')
    ktc_equivalence()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    ds=TrainingDataset(train_u,train_gt,ref,inj,meas,arm,seed,library)
    loader_gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True,num_workers=0,pin_memory=True,generator=loader_gen)
    model=FCUNet().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    scaler=torch.amp.GradScaler('cuda')
    criterion=nn.CrossEntropyLoss(weight=torch.as_tensor(weights,dtype=torch.float32,device='cuda'))
    engine=FastKTC((256,256));hist=[];best=-np.inf;bestepoch=0;start=0
    manifest_record={'arm':arm,'seed':seed,'script_sha256':sha(__file__),
       'common_sha256':sha(common.__file__),'prereg_sha256':common.EXPECTED_PREREG,
       'x1_provenance_sha256':common.EXPECTED_PROVENANCE,
       'contact_sha256':('bbe352f0fa514a6cc6e72c0f8cd67fd59e1635271bb5d1ecfb93d30c661fb4c1' if arm=='CA16' else None),
       'class_weights_sha256':WEIGHTS_HASH,'train':50000,'validation':600,'validation_masks':8,
       'epochs':60,'batch':32,'test_opened':False}
    if args.resume:
        hard(json.loads((run/'manifest.json').read_text('utf-8'))==manifest_record,'Resume manifest/source changed')
        cp=torch.load(safe(run/'last.pt'),map_location='cpu',weights_only=False)
        hard(cp['arm']==arm and cp['seed']==seed and cp['source_sha']==manifest_record['script_sha256'],'Checkpoint owner mismatch')
        model.load_state_dict(cp['model']);optimizer.load_state_dict(cp['optimizer'])
        scheduler.load_state_dict(cp['scheduler']);scaler.load_state_dict(cp['scaler'])
        ds.rng.bit_generator.state=cp['rng']
        if arm=='CA16':ds.contact_rng.bit_generator.state=cp['contact_rng']
        loader_gen.set_state(cp['loader_rng']);torch.set_rng_state(cp['torch_rng'])
        torch.cuda.set_rng_state_all(cp['cuda_rng']);random.setstate(cp['python_rng'])
        start=int(cp['epoch']);best=float(cp['best']);bestepoch=int(cp['best_epoch']);hist=cp['history']
        hard(start>=1 and start<60 and len(hist)==start,'Invalid resume epoch/history')
        best_path=run/'best.pt'
        if bestepoch==start:
            # Crash may happen after atomic last.pt but before replacing best.pt.
            repair=not best_path.is_file()
            if not repair:
                old_best=torch.load(safe(best_path),map_location='cpu',weights_only=False)
                repair=int(old_best['epoch'])!=bestepoch
                del old_best
            if repair:
                checkpoint(best_path,cp)
                print('X2T_RESUME_REPAIRED_BEST_FROM_LAST',flush=True)
        else:
            hard(best_path.is_file(),'Missing best checkpoint for resume')
            old_best=torch.load(safe(best_path),map_location='cpu',weights_only=False)
            hard(int(old_best['epoch'])==bestepoch,'Best checkpoint epoch inconsistent')
            del old_best
        atomic_json(run/'resume_attempt.json',{'time_utc':datetime.now(timezone.utc).isoformat(),'start_epoch':start,'attempt':1})
    else:
        run.mkdir(parents=False,exist_ok=False)
        atomic_json(run/'manifest.json',manifest_record)
    print(f'X2T_START arm={arm} seed={seed} from_epoch={start+1}',flush=True)
    for epoch in range(start+1,61):
        t0=time.perf_counter();model.train();loss_sum=0.0;ns=0
        torch.cuda.reset_peak_memory_stats()
        for step,(x,y) in enumerate(loader,1):
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):logits=model(x);loss=criterion(logits.float(),y)
            hard(bool(torch.isfinite(loss).item()),f'Nonfinite loss epoch={epoch} batch={step}')
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            loss_sum+=float(loss.item())*len(x);ns+=len(x)
            if step%200==0:print(f'X2T_BATCH arm={arm} seed={seed} epoch={epoch} batch={step}/{len(loader)}',flush=True)
        hard(ns==50000,'Training sample coverage invalid')
        t1=time.perf_counter()
        val=validation(model,vu,vg,ref,masks,engine)
        hard(np.isfinite(val),'Nonfinite val score')
        improved=val>best
        if improved:best=float(val);bestepoch=epoch
        scheduler.step()
        hist.append({'epoch':epoch,'loss':loss_sum/ns,'val_ktc':val,
           'train_seconds':t1-t0,'validation_seconds':time.perf_counter()-t1,
           'gpu_peak_mib':torch.cuda.max_memory_allocated()/1048576})
        cp={'epoch':epoch,'arm':arm,'seed':seed,'source_sha':manifest_record['script_sha256'],
            'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'scaler':scaler.state_dict(),'rng':ds.rng.bit_generator.state,
            'contact_rng':ds.contact_rng.bit_generator.state if ds.contact_rng else None,
            'loader_rng':loader_gen.get_state(),'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),
            'history':hist,'best':best,'best_epoch':bestepoch}
        checkpoint(run/'last.pt',cp)
        if improved:checkpoint(run/'best.pt',cp)
        atomic_history(run/'history.csv',hist)
        print(f'X2T_EPOCH_PASS arm={arm} seed={seed} epoch={epoch}/60 loss={loss_sum/ns:.6f} val={val:.9f} best={best:.9f}',flush=True)
    hard(len(hist)==60 and (run/'best.pt').is_file(),'Training incomplete')
    status='X2T_PASS' if best>=0.65 else 'X2T_FAIL_VAL_LT_065'
    atomic_json(run/'status.json',{'status':status,'arm':arm,'seed':seed,'best_epoch':bestepoch,
      'best_val_ktc':best,'epochs':60,'best_sha256':sha(run/'best.pt'),
      'last_sha256':sha(run/'last.pt'),'test_accessed':False,
      'script_sha256':manifest_record['script_sha256']})
    print(f'X2T_EXECUTION_COMPLETE status={status} arm={arm} seed={seed} val={best:.10f}',flush=True)

if __name__=='__main__':main()
