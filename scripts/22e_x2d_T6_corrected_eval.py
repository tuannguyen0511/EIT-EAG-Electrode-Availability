#!/usr/bin/env python3
"""EIT_EAG X2D: single-fix post hoc T6 layout-corrected real evaluation.

The transform was established solely by 200 SIM samples in the X2DL
MATLAB-v7.3/HDF5 comparison. It was NOT selected using REAL labels.
The frozen FC-UNet checkpoints, X1/X2 files, voltage P1/R1, masks and
classical EIDORS reconstruction are unchanged. No training occurs.

Outputs: 04_runs/EAG_X2D/corrected/ (exclusive new directory),
         05_reports/X2D_T6_LAYOUT_CORRECTED_EXPLORATORY.md (exclusive).
Scientific classification: exploratory, post hoc, one training seed (42).
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / '03_scripts'
RUN = ROOT / '04_runs/EAG_X2D/corrected'
REPORT = ROOT / '05_reports/X2D_T6_LAYOUT_CORRECTED_EXPLORATORY.md'
BASE = ROOT / '04_runs/EAG_X2_eval_s42_exploratory'
X2D = ROOT / '04_runs/EAG_X2D'
LAYOUT = ROOT / '04_runs/EAG_X2D_LAYOUT_AUDIT'
STATES = {'B16': 'd43b7ceb4b602fd912fbcfc12ffe27d9563b0aa68ccb9a1dfeaec9608512dbfa',
          'CA16': '69152a69619e2aff031ea826310b04cbd44ea295f2b4432c032f1c92c839d6b0'}
KNOWN = {
    '03_scripts/21_x2_common.py': 'a414841d8dd52b3706500652503784d7b3bdfd16a0933782e3b3d3c28f13b8ef',
    '03_scripts/21c_x2_evaluate_s42.py': '22fd1a2781de14f31470e503a8b519f782b81f46aed2afadfc765d2c34607e4f',
    '03_scripts/21_x2_train.py': 'ef2669b2dae942c5267cb97f85a427d7d60664b9aac0bbc47e695bcd82391729',
    '03_scripts/21b_x2_classical.m': '71ce42735837d8269a743f89868a198648bb11c0818fb8bc2d5aff8a9b77a47a',
    '03_scripts/22b_x2d_diagnose.py': '75e367a087a2ac2ac111dc7e92e2d5402ec17e5ef5bc9e4ae861702e951d2ac6',
    '03_scripts/22d_x2d_label_layout.py': '184273ff9e05259958af60177d69ab970636691ca71529380721a00c5ac83d17',
    '05_reports/X2D_T6_CORRECTION_AMENDMENT.md': '1fb7b6af762cf1df2e555811846183525be7e4fff35b4f57face018500f56e9b',
    '06_prereg/X2_PREREG_V1.md': '8bd25afa4fd13f443f51d41afd945fa3712b78d23214795ddc9ac14ebbe96ea5',
    '04_runs/EAG_X1/provenance.json': '6d6715a607fa8d264f8216dcf9d408184c7c5258c6e05dce8141801ebbe844e8',
    '04_runs/EAG_X2_eval_s42_exploratory/provenance.json': '5c4ca2e97a6551d47dd034605bdda1cc47b810d09006cedd89360194b2a30c38',
    '05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md': '4b26825d41703a23cf1e18085fda99d7d8786f98747382cd04f571f287c70444',
    '04_runs/EAG_X2D/frame_stage.json': '2a6202ae6fb730c7453235a7b7dcd9603ff70e601fbd5d6bcc60574f53cacc3b',
    '04_runs/EAG_X2D/provenance.json': 'fed0d33a69a8817b3b5d344e977f8e98685a89b4fcf16fcbe926c928353d4505',
    '05_reports/X2D_DIAGNOSTIC.md': 'e1ac4655861cd7fdca11bddeed4a5ce6463acd21f56bcf7492d66e026682a8ca',
    '04_runs/EAG_X2D_LAYOUT_AUDIT/provenance.json': 'c048f018c3b13a92734bb31749d08a52957ef4c573066f78bfab56396b09a0be',
    '05_reports/X2D_LABEL_LAYOUT_AUDIT.md': '3d57c747ccdcaf0a7a9bd6eee9429c2a8fe5f39985788c66801ebb8b4b949346',
    '04_runs/EAG_X2_classical/classical_x64.mat': '91d40a376648cb6c40b53a31e61aba0016eadf97f5dcb64ff013fb5a07fa1fc1',
    '04_runs/EAG_X2_classical/provenance.json': 'd6c968e244ed5648c71b5a97173ad50546aa8d09333a25e7fa25442867d628b0',
}
DATASETS = (('REAL01',22),('REAL02',79))
INP: dict[str,str] = {}


def hard(check, message):
    if not bool(check):
        raise RuntimeError('X2D_T6_HARD_STOP: '+str(message))


def safe(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    hard(p.is_relative_to(ROOT.resolve()), f'Out-of-project path: {p}')
    hard(all('evaluationdata' not in segment.lower() for segment in p.parts),
         'Forbidden EvaluationData path')
    real01 = (ROOT/'01_data_real/REAL01_TBD').resolve()
    if p.is_relative_to(real01):
        for part in p.relative_to(real01).parts:
            lower = part.lower()
            if lower.endswith('.mat') and len(lower)>=2 and lower[:2].isdigit():
                hard(int(lower[:2])<=22, 'Forbidden REAL01 case 23-35')
            if lower.startswith('case_') and len(lower)>6 and lower[5:7].isdigit():
                hard(int(lower[5:7])<=22, 'Forbidden REAL01 GT case 23-35')
    return p


def sha(path):
    p=safe(path)
    hard(p.is_file(),f'Missing input/output file: {p}')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def record(path, expected=None):
    p=safe(path)
    rel=p.relative_to(ROOT).as_posix()
    actual=sha(p)
    hard(expected is None or actual==expected,
         f'SHA256 mismatch {rel}: {actual} != {expected}')
    previous=INP.get(rel)
    hard(previous is None or previous==actual, 'Input changed during run: '+rel)
    INP[rel]=actual
    return p


def json_read(path):
    with record(path).open(encoding='utf-8') as f:
        return json.load(f)


def csv_read(path):
    with record(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def import_frozen(rel, name):
    p=record(rel,KNOWN[rel])
    spec=importlib.util.spec_from_file_location(name,p)
    hard(spec is not None and spec.loader is not None, 'Import spec invalid: '+rel)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def t6(a):
    """Simulation-confirmed MATLAB-v7.3 HDF5 layout repair: T6=A.T."""
    return np.swapaxes(a,-2,-1).copy()


def as_float(row,key):
    return float(row[key])


def verify_evidence():
    hard(not RUN.exists(), 'Corrected run already exists; never overwrite or resume')
    hard(not REPORT.exists(), 'Corrected report already exists; never overwrite')
    hard((ROOT/'04_runs/EAG_X2D').is_dir(), 'Original X2D folder missing')
    for rel,digest in KNOWN.items():
        if digest is not None:
            record(rel,digest)
    xp=json_read(X2D/'provenance.json')
    hard(xp.get('status')=='X2D_DIAGNOSTIC_COMPLETE' and
         xp.get('stage1_frame_verdict')=='FRAME_OK' and
         xp.get('stage4')=='SKIPPED_NO_LABEL_FREE_BUG' and
         xp.get('frozen_files_modified') is False and
         xp.get('training_performed') is False,
         'Prior X2D diagnostic / Stage4 state changed')
    frame=json_read(X2D/'frame_stage.json')
    hard(frame.get('verdict')=='FRAME_OK' and frame.get('best_transform')==1,
         'Simulation EIDORS frame no longer FRAME_OK/T1')
    record(X2D/'frame_test.csv',frame['frame_test_csv_sha256'])
    lp=json_read(LAYOUT/'provenance.json')
    hard(lp.get('status')=='X2DL_COMPLETE' and
         lp.get('verdict')=='SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED' and
         lp.get('n_samples')==200 and lp.get('real_labels_accessed') is False and
         lp.get('training_performed') is False and
         lp.get('frozen_files_modified') is False and
         lp.get('posthoc_corrected_evaluation_performed') is False and
         lp.get('transformation')=='T6_TRANSPOSE',
         'Independent 200-sample SIM label-layout audit not confirmed')
    for res in ('64','256'):
        summary=lp['resolutions'][res]
        hard(int(summary['sample_count'])==200 and
             int(summary['identity_exact_count'])==0 and
             int(summary['T6_exact_count'])==200 and
             abs(float(summary['T6_mean_object_dice'])-1)<1e-12,
             'T6 label-layout mapping not byte-exact for '+res)
    for key,digest in lp['output_sha256'].items():
        record(key,digest)
    record(LAYOUT/'matlab_export.json')
    record(LAYOUT/'layout_results.csv',lp['output_sha256'].get('04_runs/EAG_X2D_LAYOUT_AUDIT/layout_results.csv'))
    for res in ('64','256'):
        record(LAYOUT/f'matlab_gt{res}_rowmajor.bin')
    baseprov=json_read(BASE/'provenance.json')
    hard(baseprov['status']=='X2E_EXPLORATORY_S42_COMPLETE' and
         baseprov['scientific_status']=='EXPLORATORY_POST_PREREG_SINGLE_SEED' and
         {(r['arm'],int(r['seed'])) for r in baseprov['models']}=={('B16',42),('CA16',42)},
         'Frozen X2 provenance invalid')
    for arm in STATES:
        st=json_read(ROOT/f'04_runs/EAG_X2_{arm}_s42/status.json')
        record(ROOT/f'04_runs/EAG_X2_{arm}_s42/manifest.json')
        hard(st.get('status')=='X2T_PASS' and st.get('test_accessed') is False and
             int(st['epochs'])==60 and int(st['seed'])==42 and st['arm']==arm and
             st['best_sha256']==STATES[arm], 'Wrong training state '+arm)
        record(ROOT/f'04_runs/EAG_X2_{arm}_s42/best.pt',STATES[arm])
    record(BASE/'real_scores.csv',baseprov['files_sha256']['real_scores.csv'])
    record(X2D/'real_dihedral_descriptive.csv',xp['output_sha256']['real_dihedral_descriptive.csv'])
    record(X2D/'real_dihedral_summary.csv',xp['output_sha256']['real_dihedral_summary.csv'])
    record(ROOT/'04_runs/EAG_X1/masks16.npz')
    record(ROOT/'04_runs/EAG_X1/mask_battery_16.json')
    record(ROOT/'04_runs/EAG_X1/oed16.csv')
    record(ROOT/'04_runs/EAG_X1/Uref16.mat')
    record(ROOT/'04_runs/EAG_X1/protocol16.mat')
    record(ROOT/'02_data_sim/SIM_16EL_V1/manifest.csv')
    record(ROOT/'02_data_sim/SIM_16EL_V1/split.csv')
    # No REAL label source or SIM test chunk is touched in preflight.
    print('X2D_T6_SYNTHETIC_PROOF_PASS T6=transpose n=200 res=64,256 GT_REAL_NOT_USED', flush=True)
    return baseprov,lp,xp


def baseline_rows():
    rows=csv_read(BASE/'real_scores.csv')
    hard(len(rows)==101*204*3, 'Frozen X2 real rows cardinality changed')
    idx={}
    classics=[]
    for row in rows:
        dom=row['dataset'];arm=row['arm'];case=int(row['case']);ci=int(row['condition'])
        hard(dom in dict(DATASETS) and 1<=case<=dict(DATASETS)[dom] and
             arm in ('CLASSICAL','B16','CA16') and 0<=ci<=203,
             'Unexpected baseline row identifier')
        key=(dom,arm,case,ci)
        hard(key not in idx, 'Duplicate frozen baseline row '+str(key))
        idx[key]=row
        if arm=='CLASSICAL':
            classics.append(dict(row))
    hard(len(idx)==101*204*3 and len(classics)==101*204,
         'Frozen baseline coverage invalid')
    return idx,classics


def stage3_scores():
    rows=csv_read(X2D/'real_dihedral_descriptive.csv')
    t6_rows={}
    for r in rows:
        if r['transform']=='T6':
            key=(r['dataset'],r['arm'],int(r['case']))
            hard(key not in t6_rows,'Duplicate X2D T6 description')
            t6_rows[key]=r
    hard(len(t6_rows)==101*2, 'Frozen X2D T6 single-condition coverage invalid')
    return t6_rows


def real_inputs(c):
    # Real labels become accessible ONLY after independent synthetic proof.
    c.verify(prereq_real=True,test=False)
    allowed=c.mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    record('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    result={}
    for dom,count in DATASETS:
        x=[]; gt=[]; materials=[];counts=[]
        for case in range(1,count+1):
            if dom=='REAL01':
                u,vh,label,diff=c.real01_case(case)
                err=np.linalg.norm(diff-allowed[:,case-1])/max(np.linalg.norm(allowed[:,case-1]),1e-30)
                hard(err<=1e-6, f'REAL01 permitted table disagreement case {case}')
                record(f'01_data_real/REAL01_TBD/{case:02d}.mat')
                record(f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{case:02d}/gt_mask_64.csv')
                materials.append('');counts.append(0)
            else:
                u,vh,label,material,nobj=c.real02_case(case)
                record(f'01_data_real/REAL02_Deng_79/eit_real_{case:02d}.mat')
                materials.append(material);counts.append(nobj)
            x.append(c.norm(u,vh))
            gt.append(label)
        result[dom]={'x':np.asarray(x,np.float64),'gt':np.asarray(gt,bool),
                     'material':materials,'nobj':counts}
        hard(result[dom]['x'].shape==(count,208) and
             result[dom]['gt'].shape==(count,64,64) and
             np.isfinite(result[dom]['x']).all(), 'REAL input invalid '+dom)
        print(f'X2D_T6_REAL_INPUT_PASS domain={dom} n={count}',flush=True)
    return result


def calc_bootstrap(c,rows):
    groups=defaultdict(list)
    for r in rows:
        if int(r['condition'])>0:
            groups[(r['dataset'],int(r['case']),r['arm'])].append(float(r['dice']))
    for dom,n in DATASETS:
        for arm in ('B16','CA16','CLASSICAL'):
            for case in range(1,n+1):
                hard(len(groups[(dom,case,arm)])==203,'Incomplete mask scores for bootstrap')
    result=[]
    for dom in ('REAL01','REAL02','POOLED'):
        cases=([(d,i) for d,n in DATASETS for i in range(1,n+1)] if dom=='POOLED'
               else [(dom,i) for i in range(1,dict(DATASETS)[dom]+1)])
        for left,right in (('CA16','B16'),('B16','CLASSICAL'),('CA16','CLASSICAL')):
            delta=np.asarray([np.mean(groups[(d,i,left)]) - np.mean(groups[(d,i,right)])
                              for d,i in cases],np.float64)
            rng=np.random.default_rng(0)
            bs=np.empty(10000,np.float64)
            for iteration in range(10000):
                bs[iteration]=delta[rng.integers(0,len(delta),size=len(delta))].mean()
            low,high=np.quantile(bs,[0.025,0.975])
            mean=float(delta.mean())
            result.append({'dataset':dom,'contrast':left+'-'+right,'n_cases':len(cases),
                           'mean_delta_dice':mean,'ci95_low':float(low),'ci95_high':float(high),
                           'P_X2_supported':bool(low<=0<=high or mean<.01)
                                  if left=='CA16' and right=='B16' else ''})
    return result


def make_summaries(c,e,rows,info,seen,oed):
    summary=[];groups=[];oedrows=[]
    for dom,n in DATASETS:
        domain=[r for r in rows if r['dataset']==dom]
        for arm in ('B16','CA16','CLASSICAL'):
            arr=[r for r in domain if r['arm']==arm]
            hard(len(arr)==n*204,'Missing real conditions for '+dom+' '+arm)
            for label,keep in (('all_203',lambda r:int(r['condition'])>0),
                               ('explicit_full',lambda r:int(r['condition'])==0)):
                chosen=[r for r in arr if keep(r)]
                summary.append({'dataset':dom,'arm':arm,'condition':label,'n':len(chosen),
                        'mean_dice':float(np.mean([float(r['dice']) for r in chosen])),
                        'mean_iou':float(np.mean([float(r['iou']) for r in chosen]))})
            for group in ('full','all_canonical','seen_family','unseen_family') + tuple(f'k_{k}' for k in range(7)):
                if group=='full': chosen=[r for r in arr if int(r['condition'])==0]
                elif group=='all_canonical': chosen=[r for r in arr if int(r['condition'])>0]
                elif group=='seen_family':
                    chosen=[r for r in arr if int(r['condition'])>0 and seen[int(r['condition'])-1]]
                elif group=='unseen_family':
                    chosen=[r for r in arr if int(r['condition'])>0 and not seen[int(r['condition'])-1]]
                else:
                    k=int(group[2:]);chosen=[r for r in arr if int(r['condition'])>0 and int(r['k'])==k]
                if not chosen:continue
                cor=[float(r['class_correct_dice']) for r in chosen if r['class_correct_dice']!='']
                groups.append({'dataset':dom,'arm':arm,'group':group,'N_predictions':len(chosen),
                               'mean_dice':float(np.mean([float(r['dice']) for r in chosen])),
                               'mean_iou':float(np.mean([float(r['iou']) for r in chosen])),
                               'n_class_correct':len(cor),
                               'mean_class_correct_dice':float(np.mean(cor)) if cor else ''})
    for dom,n in DATASETS:
        for arm in ('B16','CA16','CLASSICAL'):
            samples=[r for r in rows if r['dataset']==dom and r['arm']==arm and int(r['condition'])>0]
            bymask=defaultdict(list)
            for r in samples:bymask[r['mask_id']].append(float(r['dice']))
            valid=[i for i,v in enumerate(info) if int(v['N_valid'])>0]
            k=np.asarray([int(info[i]['k']) for i in valid],int)
            nvalid=np.asarray([int(info[i]['N_valid']) for i in valid],float)
            y=np.asarray([np.mean(bymask[info[i]['mask_id']]) for i in valid],float)
            oed_d=np.asarray([float(oed[i]['OED_D']) for i in valid],float)
            X=e.design(k,nvalid)
            oedrows.append({'dataset':dom,'arm':arm,'n_masks':len(valid),
                           'OED_D_spearman_rho':e.spearman(y,oed_d),
                           'OED_D_delta_R2_adjusted_for_k_Nvalid':
                               e.ols_r2(np.column_stack((X,oed_d)),y)-e.ols_r2(X,y),
                           'confirmatory':False})
    return summary,groups,oedrows


def regression_tests(c,e,baseidx,rawpred,fixpred,rawrow,fixrow):
    # All 41,208 frozen-score identities are checked before creating output CSVs.
    hard(np.array_equal(fixpred,t6(rawpred)),'Only allowed change is T6 on predictions')
    # Original predictions must reproduce frozen X2 Dice/IoU per condition.
    hard(abs(float(rawrow['dice'])-float(baseidx['dice']))<=1e-12 and
         abs(float(rawrow['iou'])-float(baseidx['iou']))<=1e-12,
         'Uncorrected reconstruction failed frozen score identity')
    hard(fixrow['arm']==rawrow['arm'] and fixrow['condition']==rawrow['condition'],
         'Changed evaluation identity keys')


def evaluate(c,e,baseidx,classics,t6full):
    print('X2D_T6_CORRECTED_START fixed_transform=T6 single_seed=42',flush=True)
    data=real_inputs(c)
    mu,sig=c.sim_moments()
    # Hash the 50 training chunks used by R1 plus the validated val chunk (no test chunk).
    simmanifest=c.manifest(test=False,verify_hashes=True)
    for ix in range(51):
        record(ROOT/'02_data_sim/SIM_16EL_V1'/simmanifest[ix]['file'],simmanifest[ix]['sha256'])
    info,masks,seen=c.battery()
    oed=csv_read(ROOT/'04_runs/EAG_X1/oed16.csv')
    hard(len(oed)==203 and all(x['mask_id']==y['mask_id'] for x,y in zip(info,oed)),
         'Canonical OED/mask order changed')
    conditions=np.concatenate((np.ones((1,208),np.uint8),masks),axis=0)
    disk=c.disk_mask()
    rows=list(classics)
    identity_count=0
    full_t6_count=0
    unchanged_classical_count=len(classics)
    baseline_file_rows=csv_read(BASE/'real_scores.csv')
    # Frozen classical entries are included verbatim, not recomputed.
    hard([r for r in baseline_file_rows if r['arm']=='CLASSICAL']==classics,
         'Classical rows differ from immutable X2')
    for dom,n in DATASETS:
        x=data[dom]['x'];gt=data[dom]['gt']
        for arm in ('B16','CA16'):
            model=e.load_model(arm,42)
            for ci,mask in enumerate(conditions):
                adjusted=e.corrected_inputs(x,mu,sig,mask)
                pred=e.predict_batch(model,adjusted,mask,resolution=64)
                hard(pred.shape==(n,64,64),f'Invalid model output {dom} {arm} {ci}')
                for j in range(n):
                    baseline=baseidx[(dom,arm,j+1,ci)]
                    raw=pred[j]
                    corrected=t6(raw)
                    rawdice,rawiou=c.binary_metrics(raw!=0,gt[j],disk)
                    dice,iou=c.binary_metrics(corrected!=0,gt[j],disk)
                    # Preserve all original fields and transform only the prediction.
                    row=dict(baseline)
                    row['dice']=dice;row['iou']=iou
                    correct=''
                    if dom=='REAL02' and data[dom]['nobj'][j]==1:
                        material=data[dom]['material'][j]
                        target_cls=1 if 'acrylic' in material else 2 if 'metal' in material else None
                        if target_cls is not None:
                            correct=c.binary_metrics(corrected==target_cls,gt[j],disk)[0]
                    row['class_correct_dice']=correct
                    rawrow={'arm':arm,'condition':str(ci),'dice':rawdice,'iou':rawiou}
                    regression_tests(c,e,baseline,raw,corrected,rawrow,row)
                    if baseline['class_correct_dice']!='':
                        # Original class-correct object score is also an identity test.
                        if dom=='REAL02' and data[dom]['nobj'][j]==1:
                            target_cls=(1 if 'acrylic' in data[dom]['material'][j] else
                                        2 if 'metal' in data[dom]['material'][j] else None)
                            if target_cls is not None:
                                raw_class=c.binary_metrics(raw==target_cls,gt[j],disk)[0]
                                hard(abs(raw_class-float(baseline['class_correct_dice']))<1e-12,
                                     f'Frozen class-correct identity fail {dom} case {j+1}')
                    if ci==0:
                        reference=t6full[(dom,arm,j+1)]
                        hard(abs(dice-float(reference['dice']))<=1e-12 and
                             abs(iou-float(reference['iou']))<=1e-12,
                             'Corrected full-data score differs from independently recorded X2D T6 description')
                        full_t6_count+=1
                    rows.append(row)
                    identity_count+=1
                if (ci+1)%25==0 or ci==203:
                    print(f'X2D_T6_PROGRESS domain={dom} arm={arm} conditions={ci+1}/204',flush=True)
            del model
            torch.cuda.empty_cache()
    hard(identity_count==101*204*2 and full_t6_count==101*2 and
         len(rows)==101*204*3, 'Incomplete corrected evaluation')
    print(f'X2D_T6_FROZEN_IDENTITY_PASS predictions={identity_count} full_T6={full_t6_count} classical_unchanged={unchanged_classical_count}',flush=True)
    boots=calc_bootstrap(c,rows)
    summaries,details,oedrows=make_summaries(c,e,rows,info,seen,oed)
    c.atomic_csv(RUN/'real_scores_corrected.csv',rows)
    c.atomic_csv(RUN/'real_summary.csv',summaries)
    c.atomic_csv(RUN/'real_detailed_summary.csv',details)
    c.atomic_csv(RUN/'real_oed_descriptive.csv',oedrows)
    c.atomic_csv(RUN/'real_case_bootstrap.csv',boots)
    old_summary=csv_read(BASE/'real_summary.csv')
    old_by={(r['dataset'],r['arm'],r['condition']):r for r in old_summary}
    comparisons=[]
    for new in summaries:
        old=old_by[(new['dataset'],new['arm'],new['condition'])]
        old_dice=float(old['mean_dice']);new_dice=float(new['mean_dice'])
        comparisons.append({'dataset':new['dataset'],'arm':new['arm'],
            'condition':new['condition'],'baseline_dice':old_dice,
            'T6_corrected_dice':new_dice,'delta_corrected_minus_baseline':new_dice-old_dice,
            'baseline_iou':float(old['mean_iou']),
            'T6_corrected_iou':float(new['mean_iou'])})
        if new['arm']=='CLASSICAL':
            hard(abs(new_dice-old_dice)<1e-12 and
                 abs(float(new['mean_iou'])-float(old['mean_iou']))<1e-12,
                 'Classical descriptive metric changed')
    c.atomic_csv(RUN/'baseline_vs_corrected.csv',comparisons)
    return rows,boots,summaries,details,oedrows,comparisons,identity_count


def render_report(bootstrap,summaries,comparisons,identity_count,layout):
    lines=['# EIT_EAG X2D: T6 image-layout corrected real evaluation','',
       '**Label: X2-R1 corrected after label-free bug finding.**',
       '**Clarification:** The only correction is a T6 transpose of network predictions;',
       'R1 voltage input normalization, models, all 204 masks/conditions, real labels,',
       'classical one-step EIDORS results, bootstrap, and P-X2 decision rule are unchanged.','',
       '**Scientific status: EXPLORATORY, single seed 42, post hoc.**',
       'The original preregistered 3-seed study is not completed; original X1, X2 and X2D outputs remain frozen.','',
       '## Independent simulation-only basis for the correction','',
       '- X2D Stage 1: FRAME_OK T1; canonical MATLAB `renderGT` agrees with EIDORS `calc_slices`.','- X2DL: on 200 SIM test samples, original MATLAB `gt64` and `gt256`',
       '  match the arrays loaded by Python only after T6 (`A.T`), 200/200 exact for each resolution.','',
       '| Resolution | Exact identity | Exact T6 |', '|---|---:|---:|']
    for res in ('64','256'):
        s=layout['resolutions'][res]
        lines.append(f'| {res}×{res} | {s["identity_exact_count"]}/200 | {s["T6_exact_count"]}/200 |')
    lines+=['',
      'Correction selected from simulation labels and data-loading code, not from real Dice.','',
      '## Frozen inference identity gate','',
      f'- Uncorrected per-case/per-mask Dice and IoU reproduced exactly against frozen X2: {identity_count} network predictions.',
      '- T6 full-data Dice and IoU also reproduced independently against the earlier X2D Stage 3 descriptive audit for all 202 network/case pairs.',
      '- All 20,604 classical rows copied unchanged from frozen X2 `real_scores.csv`.','',
      '## Real metrics: baseline versus T6 corrected','',
      '| Dataset | Arm | Condition | Baseline Dice | T6 Dice | Δ Dice | T6 IoU |',
      '|---|---|---|---:|---:|---:|---:|']
    for row in comparisons:
        lines.append(f"| {row['dataset']} | {row['arm']} | {row['condition']} | "
            f"{row['baseline_dice']:.6f} | {row['T6_corrected_dice']:.6f} | "
            f"{row['delta_corrected_minus_baseline']:+.6f} | {row['T6_corrected_iou']:.6f} |")
    lines+=['','## Paired case-level bootstrap, 203 canonical masks, 10,000 replicates, seed 0','',
            '| Dataset | Contrast | N cases | ΔDice | 95% CI | P-X2 rule |',
            '|---|---|---:|---:|---|---|']
    for row in bootstrap:
        value=row['P_X2_supported']
        lines.append(f"| {row['dataset']} | {row['contrast']} | {row['n_cases']} | "
           f"{row['mean_delta_dice']:.6f} | [{row['ci95_low']:.6f}, {row['ci95_high']:.6f}] | {value} |")
    lines+=['',
      'P-X2 rule preserved: bootstrap 95% CI includes zero OR the mean CA16-B16 Dice difference < 0.01.',
      'The bootstrap reflects variation over the 101 real cases, not uncertainty across training seeds.','',
      '## Secondary descriptive outputs','',
      '- `real_scores_corrected.csv`: 101 × 204 × 3 rows including class-correct Dice for REAL02 when defined.',
      '- `real_detailed_summary.csv`: full, seen, unseen and k=0..6 subsets.',
      '- `real_oed_descriptive.csv`: descriptive mask-level OED_D statistics without confirmatory interpretation.',
      '- `baseline_vs_corrected.csv`: frozen-to-corrected Dice/IoU differences.',
      '- Simulation G2, P-X1, P-X3, preregistration, classical output and checkpoints were NOT rerun or changed.','',
      '## Constraints and reporting','',
      '- Only REAL01 cases 01–22 and REAL02 01–79 were accessed.',
      '- No EvaluationData access, no training or inference-time adjustment based on real GT.',
      '- The fix is a fixed canonical transpose of predicted class labels after 256→64 logit pooling and argmax.',
      '- The original real scores remain intact for replication and historical comparison.',
      '- The post hoc correction and single-seed design prevent confirmatory claims.',
      '- SHA256 for all recorded inputs and generated outputs are stored in the new provenance JSON.','']
    c.atomic_bytes(REPORT,'\n'.join(lines).encode('utf-8'))


def self_test():
    x=np.arange(3*5,dtype=np.uint8).reshape(3,5)
    hard(np.array_equal(t6(x),x.T) and np.array_equal(t6(t6(x)),x),
         'T6 transform self-test')
    y=np.arange(2*3*5).reshape(2,3,5)
    hard(np.array_equal(t6(y),np.swapaxes(y,-2,-1)),'Batched T6 self-test')
    d=np.array([-.2,.4,-.1],float)
    rng=np.random.default_rng(0)
    draws=np.array([d[rng.integers(0,3,3)].mean() for _ in range(30)])
    hard(np.isfinite(draws).all(),'Bootstrap generator self-test')
    print('X2D_T6_SELF_TEST_PASS transform=T6 correction=prediction_only',flush=True)


def audit_completed():
    p=safe(RUN/'provenance.json')
    hard(p.is_file() and REPORT.is_file(),'Corrected results not complete')
    prov=json.loads(p.read_text('utf-8'))
    hard(prov.get('status')=='X2D_T6_CORRECTED_EXPLORATORY_COMPLETE' and
         prov.get('scientific_status')=='EXPLORATORY_POST_HOC_SINGLE_SEED' and
         prov.get('transform')=='T6_TRANSPOSE' and prov.get('n_cases')==101 and
         prov.get('n_conditions')==204 and prov.get('classical_unchanged') is True and
         prov.get('training_performed') is False,'Corrected provenance invalid')
    for key,digest in prov['input_sha256'].items():
        hard(sha(key)==digest,'Input hash changed: '+key)
    for key,digest in prov['output_sha256'].items():
        hard(sha(key)==digest,'Output hash changed: '+key)
    with (RUN/'real_scores_corrected.csv').open(newline='',encoding='utf-8') as f:
        n=sum(1 for _ in csv.DictReader(f))
    hard(n==101*204*3,'Output real score cardinality wrong')
    print(f'X2D_T6_AUDIT_HASH_PASS inputs={len(prov["input_sha256"])} outputs={len(prov["output_sha256"])} rows={n}',flush=True)
    print('X2D_T6_FINAL_AUDIT_PASS',flush=True)


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--audit',action='store_true')
    opt=ap.parse_args()
    hard(Path(__file__).resolve()==safe('03_scripts/22e_x2d_T6_corrected_eval.py'),
         'Script must run from installed canonical source')
    if opt.self_test:
        self_test();return
    if opt.audit:
        audit_completed();return
    base,layout,prior=verify_evidence()
    record('03_scripts/22e_x2d_T6_corrected_eval.py')
    record('05_reports/X2D_T6_CORRECTION_AMENDMENT.md')
    c=import_frozen('03_scripts/21_x2_common.py','eit_x2d_t6_common')
    e=import_frozen('03_scripts/21c_x2_evaluate_s42.py','eit_x2d_t6_eval')
    c.verify(prereq_real=False,test=False)  # no GT or SIM test chunk
    _,masks,_=c.battery()
    hard(masks.shape==(203,208),'Canonical mask count invalid')
    hard((BASE/'real_scores.csv').is_file(),'Baseline real scores missing')
    if opt.preflight:
        print('X2D_T6_PREFLIGHT_PASS sim_only_proof=True no_GT_read=True no_outputs=True',flush=True)
        return
    hard(torch.cuda.is_available(),'Frozen X2 inference requires CUDA')
    baseidx,classics=baseline_rows()
    t6full=stage3_scores()
    hard(not RUN.exists() and not REPORT.exists(),'Concurrent corrected evaluator')
    RUN.mkdir(exist_ok=False)
    rows,boots,summaries,details,oed,comparisons,identity=evaluate(c,e,baseidx,classics,t6full)
    render_report(boots,summaries,comparisons,identity,layout)
    # All output hashes except self-referential provenance; report is separate.
    outs={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(RUN.iterdir()) if p.is_file()}
    outs[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
    prov={
       'status':'X2D_T6_CORRECTED_EXPLORATORY_COMPLETE',
       'scientific_status':'EXPLORATORY_POST_HOC_SINGLE_SEED',
       'label':'X2-R1 corrected after label-free bug finding',
       'single_fix':'T6_TRANSPOSE_OF_NETWORK_CLASS_PREDICTIONS_ONLY',
       'trigger':'SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED_200_OF_200_BOTH_RESOLUTIONS',
       'transform':'T6_TRANSPOSE',
       'baseline_frame_verdict':'FRAME_OK_T1',
       'no_transform_chosen_using_real_labels':True,
       'n_cases':101, 'n_conditions':204, 'masks':203, 'seed':42,
       'models':['B16','CA16'],'network_frozen_identity_rows':identity,
       'full_T6_X2D_identity_rows':202, 'classical_frozen_rows':20604,
       'classical_unchanged':True, 'training_performed':False,
       'checkpoint_changed':False,'r1_changed':False,
       'original_evaluation_changed':False,'frozen_files_modified':False,
       'real01_cases_23_35_loaded':False,'evaluationdata_accessed':False,
       'input_sha256':dict(sorted(INP.items())),
       'output_sha256':dict(sorted(outs.items()))
    }
    c.atomic_json(RUN/'provenance.json',prov)
    print('X2D_T6_REPORT_SHA256='+sha(REPORT),flush=True)
    print('X2D_T6_PROVENANCE_SHA256='+sha(RUN/'provenance.json'),flush=True)
    print(f'X2D_T6_EXECUTION_COMPLETE models=2 seed=42 cases=101 conditions=204 network_identity={identity} stage4=T6_ONLY',flush=True)

if __name__=='__main__':
    main()
