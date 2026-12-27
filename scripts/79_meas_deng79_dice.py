"""Dice of the B16 network (seed 42, global calibration + label-layout fix, as in EAG_X2R2_eval/r1_T6) and of the EIDORS one-step reconstruction on the Deng data.
python 79_meas_deng79_dice.py <eidors.mat> <moments.npz>        measured voltages -> 04_runs/EAG_MEAS_deng79_dice/
python 79_meas_deng79_dice.py <eidors.mat> <moments.npz> --old  regression check on the simulated files (printed only)
eidors.mat: J, RtR, W, hp and the pixel-to-element map exported by 79a (same model as 21b). moments.npz: mean and SD of the 50 000 training inputs (21_x2_common.sim_moments)."""
import sys, time, json, hashlib, importlib.util, numpy as np, pandas as pd, h5py, torch; from pathlib import Path; from scipy.io import loadmat; from scipy.linalg import cho_factor, cho_solve; from scipy.signal import convolve2d
H=Path(__file__).resolve(); ROOT=H.parents[1]; RUN=ROOT/'04_runs'; old='--old' in sys.argv; O=RUN/'EAG_MEAS_deng79_dice'
sp=importlib.util.spec_from_file_location('c',H.with_name('21_x2_common.py')); c=importlib.util.module_from_spec(sp); sp.loader.exec_module(c)
t=H.with_name('21c_x2_evaluate_s42.py').read_text(encoding='utf-8'); q={'np':np,'c':c}; exec(t[t.index('def corrected_inputs'):t.index('def real_eval')],q); exec(t[t.index('def paired_ci'):t.index('def summaries')],q)
u=H.with_name('24_x2r2_evaluate.py').read_text(encoding='utf-8'); q2={'torch':torch,'nn':torch.nn,'F':torch.nn.functional}; exec(u[u.index('class DoubleConv'):u.index('def load_model')],q2); F=torch.nn.functional
E=loadmat(sys.argv[1]); mo=np.load(sys.argv[2]); J,hp,ix=E['J'],float(E['hp'][0,0]),E['ix']; assert np.array_equal(E['W'],np.eye(208)); G=hp**2*E['RtR']; JtJ=J.T@J
info=json.loads((RUN/'EAG_X1/mask_battery_16.json').read_text())['unique_masks']; masks=np.load(RUN/'EAG_X1/masks16.npz')['masks'].astype(bool); cond=np.vstack([np.ones(208,bool),masks])
def data(vh,vi,folder): D=[loadmat(ROOT/f'01_data_real/{folder}/eit_real_{i:02d}.mat') for i in range(1,80)]; return np.array([d[vh].ravel() for d in D],float),np.array([d[vi].ravel() for d in D],float),np.array([d['gt_mask_64']!=0 for d in D])
VH,VI,GT=data('vh_clean','vi_clean','REAL02_Deng_79') if old else data('vh_raw','vi_raw','REAL02_Deng_79_MEASURED'); X=np.array([c.norm(a,b) for a,b in zip(VI,VH)]); dv=(VI-VH).T; disk=c.disk_mask()
nan=~np.isfinite(ix); el=np.where(nan,1,ix).astype(int)-1; K3=np.ones((3,3))/9
def frame(e): return np.where(nan,0.,convolve2d(np.where(nan,0.,e[el]),K3,'same'))   # as filter_image in EIDORS calc_slices
dev='cuda' if torch.cuda.is_available() else 'cpu'; net=q2['FCUNet']().to(dev).eval(); net.load_state_dict(torch.load(RUN/'EAG_X2_B16_s42/best.pt',map_location=dev,weights_only=False)['model'])
rows=[]; T0=time.time()
for ci in range(204):
    k=cond[ci]; 
    if k.any(): Jk=J[k]; EL=cho_solve(cho_factor(Jk.T@Jk+G,overwrite_a=True,check_finite=False),Jk.T@dv[k],check_finite=False)
    else: EL=np.zeros((6400,79))
    xin=q['corrected_inputs'](X,mo['mu'],mo['sigma'],k.astype(np.uint8)); inp=np.concatenate([xin*k,np.broadcast_to(k.astype(np.float32),(79,208))],1).astype(np.float32)
    with torch.inference_mode(): lab=F.avg_pool2d(net(torch.tensor(inp,device=dev)),4,4).argmax(1).cpu().numpy()
    for i in range(79):
        f=frame(EL[:,i])
        if old and ci==0 and i==0:
            with h5py.File(RUN/'EAG_X2_classical/classical_x64.mat') as z: g=z['X'][:,:,0,22].T; print('stored MATLAB image vs this one: max abs difference',np.abs(f-g).max(),'of',np.abs(g).max(),flush=True)
        for arm,p in (('CLASSICAL',c.otsu_binary(f,disk)),('B16',lab[i].T!=0)): rows.append((i+1,arm,ci,0 if ci==0 else int(info[ci-1]['k']),*c.binary_metrics(p,GT[i],disk)))
    if ci%20==0: print(ci,round(time.time()-T0),flush=True)
A=pd.DataFrame(rows,columns='case,arm,condition,k,dice,iou'.split(',')); P=A[A.condition>0].groupby(['case','arm']).dice.mean().unstack(); Q=A[A.condition==0].pivot(index='case',columns='arm',values='dice'); res=[]
for nm,z in (('all_203',P),('full',Q)): res.append((nm,z.B16.mean(),z.CLASSICAL.mean(),*q['paired_ci'](list(z.B16-z.CLASSICAL),rep=10000)))
S=pd.DataFrame(res,columns='condition,B16_dice,linearized_dice,difference,lo95,hi95'.split(',')); print(S.round(6).to_string())
if old:
    r=pd.read_csv(RUN/'EAG_X2R2_eval/r1_T6_reference_bootstrap.csv'); print(r[(r.dataset=='REAL02')&(r.contrast=='B16-CLASSICAL')].to_string())
else:
    O.mkdir(); A.to_csv(O/'scores.csv',index=False); S.to_csv(O/'summary.csv',index=False); sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    json.dump({'script_sha256':sha(H),'export_sha256':sha(H.with_name('79a_meas_deng79_eidors_export.m')),'eidors_mat_sha256':sha(sys.argv[1]),'moments_sha256':sha(sys.argv[2]),'weights_sha256':sha(RUN/'EAG_X2_B16_s42/best.pt'),'output_sha256':{p.name:sha(p) for p in O.iterdir()}},open(O/'provenance.json','w'),indent=1)
