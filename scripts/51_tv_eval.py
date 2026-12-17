"""E2 stage 51.  python 51_tv_eval.py lock | run <lock sha256> <part> <parts> | score <lock sha256>"""
import sys, json, hashlib, datetime, importlib.util, time, numpy as np, pandas as pd; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve(); s_=importlib.util.spec_from_file_location('tv',H.with_name('50_tv_dev.py')); tv=importlib.util.module_from_spec(s_); s_.loader.exec_module(tv); ev,ROOT=tv.ev,tv.ROOT; DEV=tv.OUT; OUT=ROOT/'04_runs/EAG_W9_TV_eval'; LOCK=DEV/'LOCK.json'
def lock():
    assert not LOCK.exists(); g=pd.concat(map(pd.read_csv,sorted(DEV.glob('grid_*.csv')))); assert len(g)==12*56; m=g[g.variant=='N0'].groupby(['lam','beta']).score.mean(); best=max(m.items(),key=lambda t:(round(t[1],6),t[0][0])); g.groupby(['lam','beta','variant']).score.agg(['mean','std']).to_csv(DEV/'grid_summary.csv')
    inj,mpat,ref,raw,lv=tv.dev(); T=tv.TV(inj,mpat); e=ev.FastKTC(); gd=ROOT/ev.TRAIN_REL.replace('TrainingData','GroundTruths'); c=np.mean([e.score(T.cl.predict_many(ref,[raw[i]],lv[l])[0],e.truth_cache(ev.label_image(tv.loadmat(gd/f'true{i}.mat')['truth'],'dev'))) for i in range(1,5) for l in range(1,8)])
    json.dump({'lam':best[0][0],'beta':best[0][1],'max_iterations':20,'tolerance':1e-3,'dev_score_N0':best[1],'dev_score_linearized_reference':float(c),'selection':'highest mean N0 KTC score, 4 training phantoms x 7 level masks; used for N0, N1, all levels and masks','changes_to_prompt':['TV acts on log conductivity, so conductive and resistive contrasts are treated alike','segmentation of log(sigma/sigma0)','7 weights instead of 5 so that the optimum is inside the grid','sparse direct forward solution on the CPU, Jacobian and normal equations on the GPU'],'sha256_50':tv.sha(H.with_name('50_tv_dev.py')),'sha256_51':tv.sha(H),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},open(LOCK,'w'),indent=1); print(LOCK.read_text(),tv.sha(LOCK))
def check(h): assert tv.sha(LOCK)==h,'lock hash'; L=json.load(open(LOCK)); assert L['sha256_50']==tv.sha(H.with_name('50_tv_dev.py')) and L['sha256_51']==tv.sha(H),'script changed after the lock'; return L
def inputs():
    inj,mpat,devref,_=ev.dev_inputs(); lv=ev.fixed_masks(inj,mpat); info=ev.canonical_masks(inj,mpat); man,_=ev.parse_manifest(); a,_,f=ev.sealed_names()
    for n in a+f: assert ev.digest(ev.rpath(ev.KTC_REL+'/'+n,sealed=True))==man[n]
    rel,refs=ev.released_data(inj,mpat,lv); ok,full,_=ev.full_data_check(inj,mpat,lv,rel,refs,True); assert ok; return inj,mpat,lv,info,rel,refs,full,ev.load_class_flags(inj,mpat)
def run(h,part,parts):   # measurements only, no ground truth
    L=check(h); inj,mpat,lv,info,rel,refs,full,near=inputs(); T=tv.TV(inj,mpat); (OUT/'units').mkdir(parents=True,exist_ok=True)
    for q,(l,p) in enumerate([(l,p) for l in range(1,8) for p in range(1,4)]):
        if q%parts!=part: continue
        f=OUT/f'units/L{l}_P{p}.npz'
        if f.exists(): continue
        c=T.setup(refs[l]); P=np.zeros((2,169,256,256),np.uint8); it=np.zeros((2,169),int); ok=np.ones((2,169),bool); t=time.time()
        for v in (0,1):
            for j,(mask,raw) in enumerate([(lv[l],rel[(l,p)])]+[(i['mask'],full[(l,p)]) for i in info]):
                if not mask.any(): continue
                g=ev.gain_if_defined(raw,refs[l],mask,near) if v else 1.
                if g is None: ok[v,j]=False; continue
                try: x,it[v,j],_=T.solve(c,raw/g,mask,L['lam'],L['beta'],L['max_iterations'],L['tolerance']); P[v,j]=T.segment(x)
                except Exception as e: it[v,j]=-1; print('FAILED',l,p,v,j,repr(e)[:150],flush=True)
        np.savez_compressed(f,pred=P,iterations=it,defined=ok,lock=h); print(f.name,round(time.time()-t),'s',flush=True)
def score(h):
    from scipy.stats import bootstrap
    check(h); inj,mpat,_,_=ev.dev_inputs(); info=ev.canonical_masks(inj,mpat); e=ev.FastKTC(); rows=[]; assert len(list((OUT/'units').glob('*.npz')))==21
    s_=importlib.util.spec_from_file_location('mt',H.with_name('37_rev3_metric_protocol.py')); mt=importlib.util.module_from_spec(s_); s_.loader.exec_module(mt)
    for l in range(1,8):
        for p in range(1,4):
            gt=ev.label_image(ev.sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{l}/{p}_true.mat',('truth',))['truth'],'gt'); tc=e.truth_cache(gt); z=np.load(OUT/f'units/L{l}_P{p}.npz'); assert str(z['lock'])==h
            with ThreadPoolExecutor(12) as ex: S=list(ex.map(lambda q:e.score(z['pred'][q],tc),[(v,j) for v in (0,1) for j in range(169)]))
            for (v,j),s in zip([(v,j) for v in (0,1) for j in range(169)],S):
                i=info[j-1]; 
                if z['defined'][v,j]: rows.append((('level' if j==0 else 'mask'),f'N{v}',f'LEVEL{l}' if j==0 else i['mask_id'],'LEVEL' if j==0 else i['family'],2*(l-1) if j==0 else i['k'],f'L{l}_P{p}',s,int(z['iterations'][v,j])))
    A=pd.DataFrame(rows,columns='scope,variant,mask_id,family,k,key,score,iterations'.split(',')); A.to_csv(OUT/'scores.csv',index=False); print('failed solutions',int((A.iterations<0).sum()),'at iteration limit',int((A.iterations==20).sum()),'of',len(A))
    C=ROOT/'04_runs/EAG_REV3_C_eval/scores'; res=[]
    def old(ms,sc,va): return pd.concat([pd.read_csv(C/m/f'{sc}_scores.csv').query('variant==@va').set_index(['key','mask_id']).official_ktc_score for m in ms]).groupby(level=[0,1]).mean()
    for sc in ('level','mask'):
        for va in ('N0','N1'):
            a=A[(A.scope==sc)&(A.variant==va)]
            for sub,u in [('all',a)]+([('seen C,R',a[a.family.isin(['C','R'])]),('unseen D,P',a[a.family.isin(['D','P'])])]+[(f'k={k}',a[a.k==k]) for k in sorted(a.k.unique())] if sc=='mask' else []):
                t=u.set_index(['key','mask_id']).score
                for nm,ms in (('linearized',['classical']),('augmented network',[f'S-CA_s{s}' for s in (42,43,44)]),('gain perturbation',[f'GA_s{s}' for s in (42,43,44)])):
                    j=pd.concat([t,old(ms,sc,va)],axis=1,join='inner'); d=(j.iloc[:,1]-j.iloc[:,0]).groupby('key').mean().values; r=np.random.default_rng(42); pc=np.percentile(d[r.integers(0,len(d),(10000,len(d)))].mean(1),[2.5,97.5]); bc=bootstrap((d,),np.mean,n_resamples=10000,method='BCa',random_state=42).confidence_interval; res.append((sc,va,sub,nm,j.iloc[:,0].mean(),j.iloc[:,1].mean(),len(j),d.mean(),*pc,*bc))
    R=pd.DataFrame(res,columns='scope,variant,subset,other,tv,other_score,n_cases,other_minus_tv,lo95,hi95,bca_lo,bca_hi'.split(',')); R.to_csv(OUT/'summary.csv',index=False); print(R[R.subset.isin(['all','seen C,R','unseen D,P'])].round(4).to_string())
    json.dump({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'lock_sha256':h,'script_sha256':tv.sha(H),'status':'COMPLETE'},open(OUT/'provenance.json','w'),indent=1)
if __name__=='__main__': {'lock':lock,'run':lambda:run(sys.argv[2],int(sys.argv[3]),int(sys.argv[4])),'score':lambda:score(sys.argv[2])}[sys.argv[1]]()
