"""Reciprocity of the own-tank recordings, 40-60 kHz.  python 54_w9_own_tank_reciprocity.py <data folder>"""
import sys, importlib.util, numpy as np, csv; from pathlib import Path
src=Path(sys.argv[1]); sys.argv=['52']; sp=importlib.util.spec_from_file_location('m',Path(__file__).with_name('52_w9_own_tank.py')); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
D={}; [D.update(m.read(src/q)) for q in('Contrast_final.xlsx','Contrast_final_1VAT.xlsx')]
Z=np.load(m.OUT/'images.npz'); nm=list(Z['names']); V0=m.FEM(.25).V(); R=[]
for n in D:
    Y=D[n][m.BAND].mean(0); raw=np.median(np.abs(Y-Y.T)[m.CH]/(.5*(Y+Y.T))[m.CH]); L=np.full((16,16),np.nan); L[m.ci,m.cj]=Z['data'][nm.index(n)]; cor=np.median(np.abs(L-L.T)[m.CH]); R.append((n,raw,cor))
csv.writer(open(m.OUT/'reciprocity.csv','w',newline='')).writerows([('sheet','median_rel_diff_raw','median_rel_diff_after_channel_factor')]+R)
A=np.array([r[1:] for r in R]); print('raw median',np.median(A[:,0]),A[:,0].min(),A[:,0].max(),'| corrected',np.median(A[:,1]),A[:,1].min(),A[:,1].max())
