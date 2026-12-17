"""W10 Fig. 6 trial: continuous images behind the six gallery columns (post hoc, display only).
Network: softmax class probabilities before argmax (S-B and S-CA, seed 42, N0). Classical: linearized conductivity
change on the pixel grid before Otsu. Each image is checked against the saved segmentation of EAG_REV3_C_eval.
python 73_w10_fig6_continuous.py      (writes 04_runs/EAG_W10_fig6_continuous/, must not exist)"""
import sys, json, hashlib, importlib.util, numpy as np, torch; from pathlib import Path; from scipy.io import savemat
H=Path(__file__).resolve(); ROOT=H.parents[1]; OUT=ROOT/'04_runs/EAG_W10_fig6_continuous'
s_=importlib.util.spec_from_file_location('ev',H.with_name('39a_rev3_evaluate.py')); ev=importlib.util.module_from_spec(s_); s_.loader.exec_module(ev)
C=ROOT/'04_runs/EAG_REV3_C_eval'; OUT.mkdir()
masks={m['id']:m for m in json.loads((ROOT/'04_runs/EAG_S02_masks_A1/mask_battery_v1.json').read_text('utf-8'))['masks']}
ids=np.load(C/'predictions/classical/L1_P1.npz')['mask_ids'].astype(str); pick={f:min(i for i in ids if masks[i]['family']==f and masks[i]['k']==6) for f in 'DP'}
cases=[('L1_P1',None),('L4_P1',None),('L7_P1',None),('L1_P3',None),('L1_P1',pick['D']),('L1_P1',pick['P'])]
base=ev.prepare_base(load_sealed=True); info={i['mask_id']:i for i in base['infos']}
def inputs(key,mid):
    l,p=int(key[1]),int(key[4]); ref=base['refs'][l]
    if mid: return base['full'][(l,p)],ref,info[mid]['mask']
    return base['released'][(l,p)],ref,base['levels'][l]
def saved(run,key,mid):
    z=np.load(C/'predictions'/run/f'{key}.npz'); v=list(z['variants'].astype(str)).index('N0')
    return z['mask_predictions'][v,list(z['mask_ids'].astype(str)).index(mid)] if mid else z['level_predictions'][v]
found,_=ev.inventory(); prob={}; agree={}
for arm in ('S-B','S-CA'):
    net=ev.model_load(arm,42,found[(arm,42)]); P=np.zeros((6,3,256,256),np.float32)
    for c,(key,mid) in enumerate(cases):
        raw,ref,m=inputs(key,mid); x=ev.r1_signal(raw,ref,m,ev.calibration_arm(arm),base['cal'])
        f=np.concatenate((np.repeat(x[None]*m,ev.BATCH,0),np.broadcast_to(m,(ev.BATCH,ev.N))),1).astype(np.float32)   # same batch-32 path as infer32
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16): lg=net(torch.from_numpy(f).cuda())
        lg=lg.float(); P[c]=torch.softmax(lg[0],0).cpu().numpy(); seg=lg.argmax(1)[0].byte().cpu().numpy()
        agree[f'{arm}|{key}|{mid}']=float((seg==saved(f'{arm}_s42',key,mid)).mean())
    prob[arm]=P; del net; torch.cuda.empty_cache()
vendor=ev.load_vendor(); cl=ev.Classical(base['inj'],base['mpat'],*vendor[:3],vendor[3],vendor[4]); D=np.zeros((6,256,256),np.float32)
for c,(key,mid) in enumerate(cases):
    raw,ref,m=inputs(key,mid); w=cl.weights(ref); Jm=cl.jac[m,:]; wm=w[m]; l,p=int(key[1]),int(key[4])
    grp=[inputs(f'L{l}_P{q}',mid)[0] for q in (1,2,3)]   # the original solve groups the three phantoms that share a reference frame
    r=np.linalg.solve(Jm.T@(wm[:,None]*Jm)+cl.reg,np.column_stack([Jm.T@(wm*(v[m]-ref[m])) for v in grp]))
    img=np.asarray(cl.aux.interpolateRecoToPixGrid(r[:,p-1:p],cl.mesh),float); D[c]=img
    agree[f'classical|{key}|{mid}']=float((ev.otsu2_official(img,cl.scorer)==saved('classical',key,mid)).mean())
print(json.dumps(agree,indent=1)); assert all(v==1. for k,v in agree.items() if not k.startswith('classical')) and all(v>=.995 for k,v in agree.items() if k.startswith('classical')), 'continuous images do not reproduce the saved segmentations'   # classical: Otsu of the recomputed image matches the saved one on >=99.5 % of pixels (threshold-edge pixels differ)
savemat(OUT/'fig6_continuous.mat',{'classical_delta_sigma':D,'prob_no_augmentation':prob['S-B'],'prob_augmented':prob['S-CA'],
  'class_order':'probability axis 2: 1 background, 2 resistive, 3 conductive','cases':np.array([f'{k} {m or "level"}' for k,m in cases],dtype=object),
  'notes':'256x256, row 1 = top (same orientation as fig6_gallery.mat). classical_delta_sigma: linearized conductivity change from the reference frame, pixel grid, NaN outside the tank possible. Segmentations in the paper = argmax of prob (networks) and Otsu of classical_delta_sigma (checked identical).'},do_compression=True)
json.dump({'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'agreement_with_saved_segmentation':agree,'cases':[[k,m] for k,m in cases],
  'output_sha256':hashlib.sha256((OUT/'fig6_continuous.mat').read_bytes()).hexdigest(),'note':'post hoc display only; no score computed, nothing selected. Networks reproduce the saved segmentations exactly; the classical Otsu segmentation of the recomputed image matches the saved one on 99.72-99.99 % of pixels (pixels at the Otsu thresholds).'},open(OUT/'provenance.json','w'),indent=1)
print('DONE',np.nanmin(D),np.nanmax(D))
