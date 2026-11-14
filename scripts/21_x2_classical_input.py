#!/usr/bin/env python3
"""Prepare/verify X2 classical I/O in a NEW X2 run only; no X1 modifications."""
from __future__ import annotations
import argparse,importlib.util,json,os,tempfile
from pathlib import Path
import numpy as np
import h5py
from scipy.io import savemat
p=Path(__file__).with_name('21_x2_common.py')
spec=importlib.util.spec_from_file_location('eit_x2_common',p)
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
OUT=c.ROOT/'04_runs/EAG_X2_classical'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--finalize',action='store_true');args=ap.parse_args()
    c.hard(OUT.is_dir(),'Classical run folder absent')
    if args.finalize:
        mat=OUT/'classical_x64.mat'
        with h5py.File(c.safe(mat),'r') as f:
            c.hard('X' in f,f'Missing X; keys={list(f)}')
            # MATLAB v7.3 HDF5 axes reversed by h5py.
            c.hard(f['X'].shape==(64,64,204,101) and f['X'].dtype==np.float32,
                   f'Unexpected classical MAT shape/dtype: {f["X"].shape} {f["X"].dtype}')
        src=OUT/'classical_input.mat'
        c.hard(src.is_file(),'Frozen classical inputs missing')
        c.atomic_json(OUT/'provenance.json',{'status':'X2C_COMPLETE','classical_sha256':c.sha(mat),
             'input_sha256':c.sha(src),'script_sha256':c.sha('03_scripts/21b_x2_classical.m'),
             'classical_input_script_sha256':c.sha(__file__),
             'x1_provenance_sha256':c.EXPECTED_PROVENANCE,
             'shape_matlab':[101,204,64,64],'case_count':101,'conditions':204})
        print('X2C_SHA256='+c.sha(mat),flush=True)
        print('X2C_PROVENANCE_SHA256='+c.sha(OUT/'provenance.json'),flush=True)
        return
    c.verify(prereq_real=True,test=False)
    _,masks,_=c.battery();table=c.mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    diff=[];vh_all=[];vi_all=[]
    for case in range(1,23):
        u,r,gt,d=c.real01_case(case)
        err=np.linalg.norm(d-table[:,case-1])/max(np.linalg.norm(table[:,case-1]),1e-30)
        c.hard(err<=1e-6,f'REAL01 case {case} source table mismatch ({err})')
        diff.append(d);vh_all.append(r);vi_all.append(u)
    for case in range(1,80):
        vi,vh,gt,mat,count=c.real02_case(case)
        diff.append(vi-vh);vh_all.append(vh);vi_all.append(vi)
    a=np.asarray(diff,np.float64)
    c.hard(a.shape==(101,208) and np.isfinite(a).all(),'Classical 101x208 diff invalid')
    inputfile=OUT/'classical_input.mat'
    c.hard(not inputfile.exists(),'Existing X2 classical input: no replacement')
    # Atomic MAT5 creation, generated from frozen real cases and physical masks.
    fd,tmp=tempfile.mkstemp(dir=OUT,prefix='classical_input.',suffix='.pending.mat')
    try:
        with os.fdopen(fd,'wb') as f:
            savemat(f,{'diff':a,'vh':np.stack(vh_all),'vi':np.stack(vi_all),'masks':masks.astype(np.uint8),
                       'case_ids':np.arange(1,102,dtype=np.int32),
                       'mask_ids':np.arange(0,203,dtype=np.int32)},
                       do_compression=True)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,inputfile)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    print('X2C_INPUT_SHA256='+c.sha(inputfile),flush=True)
    print('X2C_INPUT_PASS cases=101 masks=203',flush=True)

if __name__=='__main__':main()
