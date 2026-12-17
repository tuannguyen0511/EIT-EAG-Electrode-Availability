"""E4 of W9_EXTRA_PLAN.md: fine-tune S-CA and GA on the four measured training phantoms (Denker et al. recipe: 1000 steps, lr 1e-6).
python 66_w9_finetune4.py train | eval"""
import sys, json, hashlib, datetime, importlib.util, numpy as np, pandas as pd, torch; from pathlib import Path; from scipy.io import loadmat; from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve(); ROOT=H.parents[1]; OUT=ROOT/'04_runs/EAG_W9_ft4'; s_=importlib.util.spec_from_file_location('ev',H.with_name('39a_rev3_evaluate.py')); ev=importlib.util.module_from_spec(s_); s_.loader.exec_module(ev)
STEPS,LR,BS=1000,1e-6,32; ARMS=('S-CA','GA'); SEEDS=(42,43,44); RUNS=[(a,s,v) for a in ARMS for s in SEEDS for v in ('N0','N1')]
def sample_mask(rng,inj,mpat):   # same sampler as 38_rev3_train.py
    if rng.random()<.2: return np.ones(2356,bool)
    k=int(rng.choice([2,4,6,8,10,12])); off=((int(rng.integers(0,32))+np.arange(k))%32)+1 if rng.random()<.5 else rng.choice(np.arange(1,33),size=k,replace=False); return np.asarray(ev.physical_mask(inj,mpat,[int(x) for x in off]),bool)
def train():
    OUT.mkdir(); inj,mpat,ref,dev=ev.dev_inputs(); near=ev.load_class_flags(inj,mpat); cal=ev.r1_frozen()[0]; n1=ev.fit_n1(dev,ref,near,cal); gd=ROOT/ev.TRAIN_REL.replace('TrainingData','GroundTruths'); Y=torch.tensor(np.stack([ev.label_image(loadmat(gd/f'true{i}.mat')['truth'],'dev') for i in range(1,5)]).astype(np.int64)).cuda()
    w=torch.tensor(json.load(open(ROOT/ev.SIM_REL/'class_weights_v1.json'))['weights'],dtype=torch.float32).cuda(); raws=np.stack([dev[i] for i in range(1,5)]); refs=np.stack([ref]*4); found,_=ev.inventory(); log=[]
    for arm,seed,va in RUNS:
        rng=np.random.default_rng([seed,66]); torch.manual_seed(seed); net=ev.model_load(arm,seed,found[(arm,seed)])   # eval(): batch-norm statistics stay frozen
        opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=1e-4); sc=torch.amp.GradScaler('cuda'); L=[]
        for st in range(STEPS):
            X=np.empty((BS,4712),np.float32); ix=rng.integers(0,4,BS)
            for q in range(BS):
                while True:
                    k=sample_mask(rng,inj,mpat); x,ok=ev.signals_for(raws[ix[q]:ix[q]+1],refs[:1],k,arm,'level',va,cal,n1,near)
                    if ok.all(): break
                X[q]=np.r_[x[0]*k,k]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16): l=torch.nn.functional.cross_entropy(net(torch.from_numpy(X).cuda()),Y[ix],weight=w)
            sc.scale(l).backward(); sc.step(opt); sc.update(); L.append(l.item())
        f=OUT/f'{arm}_s{seed}_{va}.pt'; torch.save({'model':net.state_dict(),'arm':arm,'seed':seed,'variant':va},f); log.append((arm,seed,va,np.mean(L[:50]),np.mean(L[-50:]),hashlib.sha256(f.read_bytes()).hexdigest())); print(log[-1][:5],flush=True)
    pd.DataFrame(log,columns='arm,seed,variant,loss_first50,loss_last50,sha256'.split(',')).to_csv(OUT/'training.csv',index=False)
def bca(d,n=10000):
    from scipy.stats import bootstrap; r=np.random.default_rng(42); return (d.mean(),*np.percentile(d[r.integers(0,len(d),(n,len(d)))].mean(1),[2.5,97.5]),*bootstrap((d,),np.mean,n_resamples=n,method='BCa',random_state=42).confidence_interval)
def evaluate():
    log=pd.read_csv(OUT/'training.csv'); assert len(log)==12 and not (OUT/'scores.csv').exists(); base=ev.prepare_base(load_sealed=True); eng=ev.FastKTC(); keys=base['keys']; tc=[eng.truth_cache(t) for t in base['truths']]; bg=[eng.score(np.zeros((256,256),np.uint8),c) for c in tc]; rows=[]
    for arm,seed,va in RUNS:
        f=OUT/f'{arm}_s{seed}_{va}.pt'; assert hashlib.sha256(f.read_bytes()).hexdigest()==log[(log.arm==arm)&(log.seed==seed)&(log.variant==va)].sha256.item(); net=ev.FCUNet(); net.load_state_dict(torch.load(f,weights_only=True)['model']); net=net.cuda().eval(); jobs=[]
        for scope in ('level','mask'):
            for info in ([dict(mask_id=f'LEVEL{l}',family='LEVEL',k=2*(l-1),mask=base['levels'][l],level=l) for l in range(1,8)] if scope=='level' else base['infos']):
                ks=[q for q in keys if scope=='mask' or q[0]==info['level']]; src=base['released'] if scope=='level' else base['full']; raws=np.stack([src[q] for q in ks]); refs=np.stack([base['refs'][q[0]] for q in ks]); x,ok=ev.signals_for(raws,refs,info['mask'],arm,scope,va,base['cal'],base['n1'],base['near']); P=np.zeros((len(ks),256,256),np.uint8)
                if info['mask'].any(): P[ok]=ev.rev_predict_batch(net,x[ok],info['mask'],arm)
                jobs+=[(scope,info['mask_id'],info['family'],info['k'],q,p) if o else None for q,p,o in zip(ks,P,ok)]
        jobs=[j for j in jobs if j]
        with ThreadPoolExecutor(8) as ex: S=list(ex.map(lambda j:eng.score(j[5],tc[keys.index(j[4])]) if j[5].any() else bg[keys.index(j[4])],jobs))
        rows+=[(arm,seed,va,*j[:4],f'L{j[4][0]}_P{j[4][1]}',s) for j,s in zip(jobs,S)]; print(arm,seed,va,'levels',round(np.mean([r[-1] for r in rows if r[:4]==(arm,seed,va,'level')]),4),'masks',round(np.mean([r[-1] for r in rows if r[:4]==(arm,seed,va,'mask')]),4),flush=True)
    A=pd.DataFrame(rows,columns='arm,seed,variant,scope,mask_id,family,k,key,score'.split(',')); A.to_csv(OUT/'scores.csv',index=False); res=[]; C=ROOT/'04_runs/EAG_REV3_C_eval/scores'
    def old(m,sc,va): d=pd.read_csv(C/m/f'{sc}_scores.csv'); return d[d.variant==va].groupby(['key','mask_id']).official_ktc_score.mean()
    for arm in ARMS:
        for sc in ('level','mask'):
            for va in ('N0','N1'):
                new=A[(A.arm==arm)&(A.scope==sc)&(A.variant==va)].groupby(['key','mask_id']).score.mean(); o=pd.concat([old(f'{arm}_s{s}',sc,va) for s in SEEDS]).groupby(level=[0,1]).mean(); c=old('classical',sc,va); sd=A[(A.arm==arm)&(A.scope==sc)&(A.variant==va)].groupby('seed').score.mean().std()
                for nm,z in (('original',o),('classical',c)):
                    j=pd.concat([new,z],axis=1,join='inner'); d=(j.iloc[:,0]-j.iloc[:,1]).groupby('key').mean().values; res.append((arm,sc,va,nm,j.iloc[:,0].mean(),sd,j.iloc[:,1].mean(),len(d),len(j),*bca(d)))
    R=pd.DataFrame(res,columns='arm,scope,variant,compared_with,fine_tuned,sd_seeds,other,n_phantoms,n_cases,difference,lo95,hi95,bca_lo,bca_hi'.split(',')); R.to_csv(OUT/'summary.csv',index=False); print(R.round(4).to_string())
    json.dump({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'recipe':{'steps':STEPS,'lr':LR,'batch':BS,'batch_norm':'frozen statistics'},'status':'COMPLETE'},open(OUT/'provenance.json','w'),indent=1)
{'train':train,'eval':evaluate}[sys.argv[1]]()
