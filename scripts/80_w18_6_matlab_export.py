"""Plotted data of Figs. 1-5 of W18_6 for the MATLAB script fig_all_matlab.m. Reads saved runs only; no value is changed.
python 03_scripts/80_w18_6_matlab_export.py  ->  04_runs/EAG_W18_6_matlab/figdata.mat (folder must not exist)"""
import sys, json, hashlib, importlib.util, numpy as np, pandas as pd; from pathlib import Path; from scipy.io import loadmat, savemat
R=Path(__file__).resolve().parents[1]; RUN=R/'04_runs'; O=RUN/'EAG_W18_6_matlab'; O.mkdir(); USED={}
def use(p): f=RUN/p; USED[p]=hashlib.sha256(f.read_bytes()).hexdigest(); return f
cell=lambda L:np.array(L+[None],dtype=object)[:-1]
# Fig. 1
s=pd.read_csv(use('EAG_REV_A_oed/e10_single.csv')); p=pd.read_csv(use('EAG_REV_A_oed/e10_pair.csv')); role=s.role.map({'injecting_sink':1,'injecting_other':2,'measuring_only':3}); assert len(s)==32==len(p) and role.notna().all()
f1=dict(electrode=s.electrode.values*1.,role=role.values*1.,oed=s.OED_D.values,pair=p.electrode.values*1.,pair_oed=p.OED_D.values)
# Fig. 2
sys.argv=['52']; sp=importlib.util.spec_from_file_location('m52',R/'03_scripts/52_w9_own_tank.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); Z=np.load(use('EAG_W9_own_tank/images.npz')); nm=list(Z['names']); im=m.Imager(Z['jp'],float(Z['length']),float(Z['sd'])); val=np.zeros((3,3,len(Z['px']))); est=np.zeros((3,3,2,2)); tru=np.zeros((3,2,2)); pk=np.zeros((3,2)); vm=np.zeros(3); lost=((),(11,12,13),(15,0,1)); LM=np.zeros((3,16))
for i,n in enumerate(('d42kl5.5','D42PK5.5','D4MIX5.5')):
    q=nm.index(n); M=m.meta(n)[1]; vm[i]=np.abs(Z['full'][q]).max(); tru[i]=[[x,y] for x,y,_ in M]; pk[i]=[c=='PK' for *_,c in M]
    for j,l in enumerate(lost): v=im.image(Z['data'][q],Z['ok'][q]&(m.keep(l) if l else np.ones(208,bool))); val[i,j]=v; est[i,j]=[[z[0],z[1]] for z in m.locate(v,M)]; LM[j,list(l)]=1
d=pd.read_csv(use('EAG_W18_6_fig02/fig02de.csv')); f2=dict(px=Z['px'],val=val,vmax=vm,true_xy=tru,is_acrylic=pk,est_xy=est,lost=LM,series=cell([f'{a}|{b}' for a,b in zip(d.series,d.n_lost)]),bin=d['bin'].values*1.,mean=d.mean_mm.values,lo=d.lo95.values,hi=d.hi95.values)
# Fig. 3
d=pd.read_csv(use('EAG_W18_fig01_03/fig04.csv')); f3=dict(model=cell(list(d.model)),families=cell(list(d.families)),n_lost=d.n_lost.values*1.,mean=d['mean'].values,lo=d.lo.values,hi=d.hi.values); assert len(d)==72
# Fig. 4
A=loadmat(use('EAG_W10_fig6_continuous/fig6_continuous.mat')); G=loadmat(use('EAG_W10_matlab_data/fig6_gallery.mat')); x=-1+(np.arange(256)+.5)/128; X,Y=np.meshgrid(x,-x); disk=X**2+Y**2<=1; I=np.zeros((4,6,256,256),np.float32)
for c in range(6):
    g=G['images'][0,c]; v=A['classical_delta_sigma'][c].astype(float); I[0,c]=(g==2)*1.-(g==1); I[1,c]=v/np.abs(v[disk]).max(); I[2,c]=A['prob_no_augmentation'][c][2]-A['prob_no_augmentation'][c][1]; I[3,c]=A['prob_augmented'][c][2]-A['prob_augmented'][c][1]
f4=dict(images=np.where(disk,I,0),score=G['ktc_score'],lost=(G['lost_electrodes']>0)*1.)
# Fig. 5
d=pd.read_csv(use('EAG_REV3_A2_gain/phantom_gain_S_25.csv')); p=pd.read_csv(use('EAG_REV3_D_stats/resume_001/paired_contrasts.csv')); p=p[p.variant=='N0'].set_index(['scope','left','right']); Q=(('S-CA','classical'),('GA','S-B'),('GA','S-CA'),('GACA','GA'),('AMP','GA'),('NM','S-CA'))
C=np.array([[[p.loc[(s,a,b)][k] for k in ('mean','percentile_lo','percentile_hi')] for a,b in Q] for s in ('level','mask')]); f5=dict(x=100*d.residual_on_current.values,first=100*d.residual_first_neighbour.values,second=100*d.residual_second_neighbour.values,far=100*d.residual_far.values,contrast=C)
savemat(O/'figdata.mat',dict(f1=f1,f2=f2,f3=f3,f4=f4,f5=f5),do_compression=True); sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest(); json.dump({'script_sha256':sha(__file__),'inputs':USED,'figdata_sha256':sha(O/'figdata.mat')},open(O/'provenance.json','w'),indent=1); print('DONE',(O/'figdata.mat').stat().st_size)
