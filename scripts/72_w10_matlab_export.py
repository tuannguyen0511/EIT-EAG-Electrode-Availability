"""W10: export the plotted data of the result figures (Figs. 2-7 of W10) for a MATLAB redraw. Reads saved runs only.
python 72_w10_matlab_export.py      (writes 04_runs/EAG_W10_matlab_data/, must not exist)"""
import sys, json, shutil, hashlib, importlib.util, numpy as np, pandas as pd; from pathlib import Path; from scipy.io import loadmat, savemat
H=Path(__file__).resolve(); ROOT=H.parents[1]; RUN=ROOT/'04_runs'; OUT=RUN/'EAG_W10_matlab_data'; OUT.mkdir()
F=RUN/'EAG_W9_figures'; C=RUN/'EAG_REV3_C_eval'
names={'fig03_sealed_levels_w9.csv':'fig2_levels.csv','fig04a_residuals.csv':'fig3a_residuals.csv','fig04b_contrasts.csv':'fig3b_contrasts.csv',
       'fig06_sealed_masks_by_k_w9.csv':'fig4_masks_by_k.csv','fig05_sim_vs_measured_masks_w9.csv':'fig5_sim_vs_measured.csv','fig07_gallery_w9.csv':'fig6_gallery_scores.csv'}
for a,b in names.items(): shutil.copy2(F/a,OUT/b)
shutil.copy2(RUN/'EAG_W10_fig8/fig08_panel_d.csv',OUT/'fig7d_distance.csv')
# ---- Fig. 6 gallery: same cases and masks as script 48
masks={m['id']:m for m in json.loads((RUN/'EAG_S02_masks_A1/mask_battery_v1.json').read_text('utf-8'))['masks']}
ids=np.load(C/'predictions/classical/L1_P1.npz')['mask_ids'].astype(str); pick={f:min(i for i in ids if masks[i]['family']==f and masks[i]['k']==6) for f in 'DP'}
cases=[('L1_P1',None),('L4_P1',None),('L7_P1',None),('L1_P3',None),('L1_P1',pick['D']),('L1_P1',pick['P'])]
runs=('classical','S-B_s42','S-CA_s42'); img=np.zeros((4,6,256,256),np.int8); lost=np.zeros((6,32),np.int8); sc=pd.read_csv(OUT/'fig6_gallery_scores.csv',keep_default_na=False)
for c,(key,mid) in enumerate(cases):
    img[0,c]=loadmat(ROOT/'01_data_real/REAL03_KTC2023/EvaluationData/EvaluationData/GroundTruths'/f'level_{key[1]}'/f'{key[4]}_true.mat')['truth']
    for e in (masks[mid]['E_off'] if mid else range(1,2*(int(key[1])-1)+1)): lost[c,e-1]=1
    for r,run in enumerate(runs,1):
        z=np.load(C/'predictions'/run/f'{key}.npz'); v=list(z['variants'].astype(str)).index('N0')
        img[r,c]=z['mask_predictions'][v,list(z['mask_ids'].astype(str)).index(mid)] if mid else z['level_predictions'][v]
score=np.array([[float(sc[(sc.key==k)&(sc.mask_id==(m or ''))&(sc.run==r)].ktc.iloc[0]) for k,m in cases] for r in runs])
savemat(OUT/'fig6_gallery.mat',{'images':img,'lost_electrodes':lost,'ktc_score':score,'rows':np.array(['ground truth','classical','no augmentation','augmented network'],dtype=object),
  'columns':np.array(['L1 P1','L4 P1','L7 P1','L1 P3*','D, k = 6','P, k = 6'],dtype=object),'class_codes':'0 background, 1 resistive, 2 conductive',
  'electrode_convention':'electrode 1 at the top, numbered counterclockwise, 32 electrodes equally spaced','image_orientation':'row 1 = top; extent -1..1 in both axes (as imshow, origin upper)'},do_compression=True)
# ---- Fig. 7 panels (a)-(c): same images as script 71
sys.argv=['52']; s_=importlib.util.spec_from_file_location('m52',H.with_name('52_w9_own_tank.py')); m=importlib.util.module_from_spec(s_); s_.loader.exec_module(m)
Z=np.load(m.OUT/'images.npz'); nm=list(Z['names']); im=m.Imager(Z['jp'],float(Z['length']),float(Z['sd'])); full=np.ones(208,bool)
A=[('Two metals','d42kl5.5'),('Two acrylic','D42PK5.5'),('Acrylic + metal','D4MIX5.5')]; L=[(),(11,12,13),(15,0,1)]
vals=np.zeros((3,3,len(Z['px']))); est=np.full((3,3,2,2),np.nan); obj=np.zeros((3,2,3)); vmax=np.zeros(3)
for i,(t,n) in enumerate(A):
    k0=nm.index(n); M=m.meta(n)[1]; vmax[i]=np.abs(Z['full'][k0]).max()
    for j,(x,y,c) in enumerate(M): obj[i,j]=(x,y,1. if c=='PK' else 0.)
    for j,l in enumerate(L):
        v=im.image(Z['data'][k0],Z['ok'][k0]&(m.keep(l) if l else full)); vals[i,j]=v
        for q,p in enumerate(m.locate(v,M)): est[i,j,q]=p[:2]
lostT=np.zeros((3,16),np.int8)
for j,l in enumerate(L): lostT[j,list(l)]=1
savemat(OUT/'fig7abc_tank.mat',{'px_cm':Z['px'],'values':vals,'vmax_per_row':vmax,'objects_xy_cm_isacrylic':obj,'estimated_centers_cm':est,'lost_electrodes':lostT,
  'rows':np.array([a[0] for a in A],dtype=object),'columns':np.array(['All electrodes','3 lost, near left','3 lost, top'],dtype=object),
  'notes':'pixel centers on a 0.25 cm grid inside an 8 cm radius disk; values: conductivity change, red positive (more conductive), blue negative, symmetric color limits +-vmax_per_row; cylinder radius 1 cm; electrode e (0-based) at angle pi/2 - 2*pi*e/16'},do_compression=True)
for p in ('fig03_sealed_levels_w9','fig04_gain_mechanism_w9','fig06_sealed_masks_by_k_w9','fig05_sim_vs_measured_masks_w9','fig07_gallery_w9'): shutil.copy2(F/f'{p}.png',OUT/f'current_{p}.png')
shutil.copy2(RUN/'EAG_W10_fig8/fig08_second_tank_w10.png',OUT/'current_fig08_second_tank_w10.png')
json.dump({'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir())}},open(OUT/'provenance.json','w'),indent=1)
print(sorted(p.name for p in OUT.iterdir()))
