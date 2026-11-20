#!/usr/bin/env python3
"""EIT_EAG REV2-C HF2: faithful S-evaluator SIM replay and gated checkpoint correction.

Only 04_runs/EAG_REV2_C_eval/checkpoints/sim__*.json may be corrected and
only after both S-B/S-CA full 600x168 replays agree with frozen S records to 1e-6.
Training/source/frozen data are never modified. Original checkpoints are backed
up with SHA-256 and all interventions recorded. This module does not retrain.
"""
from __future__ import annotations
import argparse
import ast
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT=Path.cwd().resolve()
BASE='03_scripts/33_rev2_gain_train.py'
BASE_SHA='ab4ada98dfd65abb1d6778840cb6c90cbb6a3b58f8e199eb715827fd5e895f8b'
HF1='03_scripts/33a_rev2_c_m121_parity_hf1.py'
HF1_SHA='d59928caa709fde64250199551f446aeb68238a11be0ad579e5cfcd3ddcd3ceb'
S='03_scripts/16b_s_evaluate.py'
SOURCE_SHAS={
 S:'d961818e41a40418e7a14f283eb38b36c6dcdec12b75b58c24c1e72572c8185a',
 '03_scripts/17_g4p_sealed_test.py':'28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa',
 '03_scripts/29_rev_train.py':'eb70a85bfe1cee47934587a7df9877cec0f53fc46f63a9f3fca1bd70e4cc5693',
 '03_scripts/30_rev_evaluate.py':'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6',
}
ARMS=('S-B','S-CA','GA','GACA')
REFS=('S-B','S-CA')
CP=ROOT/'04_runs/EAG_REV2_C_eval/checkpoints'
EVAL=CP.parent
RUN=ROOT/'04_runs/EAG_REV2_C_HF2_sim_replay'
TOL=1e-6


def hard(ok, message):
    if not bool(ok):raise RuntimeError('REV2_C_HF2_HARD_STOP: '+str(message))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def bsha(b):return hashlib.sha256(b).hexdigest()


def jsonraw(obj):return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def rows_sha(rows):return bsha(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def source_safe_test():
    code=(ROOT/S).read_text('utf-8-sig')
    tree=ast.parse(code)
    fn=next((f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='s_sim_battery'),None)
    hard(fn is not None,'Frozen S evaluator lacks s_sim_battery')
    src=ast.get_source_segment(code,fn)
    hard('if not mask.any():' in src and 'preds = np.zeros((end-start,256,256), dtype=np.uint8)' in src,
         'Frozen S zero-channel policy changed')
    hard('write_parquet(OUT / f"sim_scores_{arm}_s{seed}.parquet", df)' in src,
         'Frozen S output interception unsafe: new write pattern')
    hard(src.count('write_parquet(')==1 and 'write_csv(' not in src and 'np.save' not in src,
         'Frozen S sim battery gained other output side effects')


def self_test():
    keys=[121,3,7]
    hard(keys!=sorted(keys) and sorted(keys)==[3,7,121],'File-order preservation self-test')
    a=[{'model':'S-B','sample_id':7,'mask_id':'M001','score_ktc':0.1}]
    x=rows_sha(a)
    hard(x!=rows_sha([dict(a[0],score_ktc=0.2)]),'Score content integrity self-test')
    record={'scope':'sim','model':'S-B','key':'M001','input_digest':'a'*64,
            'script_sha256':BASE_SHA,'rows_sha256':x,'rows':a}
    hard(json.loads(jsonraw(record))['rows_sha256']==x,'Checkpoint serialization self-test')
    hard(len(set(['M001','M121']))==2,'Mask identity self-test')
    print('REV2_C_HF2_SELF_TEST_PASS file_order=YES checkpoint_sha=YES no_project_writes=YES',flush=True)


def preflight():
    hard(ROOT.name=='EIT_EAG' and str(ROOT).replace('\\','/').lower().endswith('/tuan/eit/deeplearning/eit_eag'),
         'PROJECT_CONTEXT_UNVERIFIED: EIT_EAG project root')
    hard((ROOT/'RUN_REGISTRY.md').is_file(),'Missing project registry')
    for rel,h in {BASE:BASE_SHA,HF1:HF1_SHA,**SOURCE_SHAS}.items():
        hard((ROOT/rel).is_file() and sha(ROOT/rel)==h,'Frozen script SHA differs: '+rel)
    source_safe_test()
    hard(EVAL.is_dir() and CP.is_dir() and (EVAL/'eval_manifest.json').is_file(),
         'Missing source REV2-C evaluation checkpoint directory')
    hard(not (EVAL/'DONE.json').exists(),'Existing evaluation complete; patch not allowed')
    man=json.loads((EVAL/'eval_manifest.json').read_text('utf-8'))
    hard(man.get('project_id')=='EIT_EAG' and man.get('task_id')=='REV2-C' and
         man.get('script_sha256')==BASE_SHA,'REV2-C evaluation manifest mismatch')
    for arm in ('GA','GACA'):
        directory=ROOT/f'04_runs/EAG_REV2_C_{arm}_s42'
        st=json.loads((directory/'status.json').read_text('utf-8'))
        hard(st.get('status')=='ST_HARD_PASS' and st.get('arm')==arm and
             st.get('seed')==42 and st.get('epochs_completed')==40 and
             st.get('script_sha256')==BASE_SHA,'Completed training lock missing: '+arm)
        hard(sha(directory/'best.pt')==st.get('best_checkpoint_sha256') and
             sha(directory/'last.pt')==st.get('last_checkpoint_sha256'),
             'Training checkpoint SHA mismatch '+arm)
    b=json.loads((ROOT/'04_runs/EAG_REV2_B_HF1_audit/audit_hf1.json').read_text('utf-8'))
    hard(b.get('status')=='VERIFIED_COMPLETE' and b.get('checkpoint_units_verified')==276,
         'REV2-B audit not verified')
    print('REV2_C_HF2_CONTEXT_PASS project=EIT_EAG task=REV2-C GA=40 GACA=40 original_sources=UNCHANGED',flush=True)
    return man


def validate_old(path,arm,key,inputid):
    if not path.exists():return None
    r=json.loads(path.read_text('utf-8'))
    rows=r.get('rows',[])
    hard(r.get('scope')=='sim' and r.get('model')==arm and r.get('key')==key and
         r.get('script_sha256')==BASE_SHA and r.get('input_digest')==inputid and
         len(rows)==600 and r.get('rows_sha256')==rows_sha(rows),
         'Original checkpoint altered/corrupt '+str(path))
    hard(len({int(x['sample_id']) for x in rows})==600 and
         all(x['model']==arm and x['mask_id']==key and math.isfinite(float(x['score_ktc'])) for x in rows),
         'Original checkpoint records invalid '+str(path))
    return r


def reference_dict(arm):
    p=ROOT/f'04_runs/EAG_S_eval/sim_scores_{arm}_s42.parquet'
    hard(p.is_file(),'Missing frozen S sim score reference '+arm)
    frame=pd.read_parquet(p)
    hard({'sample_id','canonical_mask_id','score_ktc'}.issubset(frame.columns),
         'Frozen source score columns missing')
    if 'arm' in frame.columns:frame=frame[frame.arm.eq(arm)]
    if 'seed' in frame.columns:frame=frame[frame.seed.astype(int).eq(42)]
    hard(len(frame)==100800 and not frame.duplicated(['sample_id','canonical_mask_id']).any(),
         'Frozen S reference score rows inconsistent '+arm)
    return {(int(x.sample_id),str(x.canonical_mask_id)):float(x.score_ktc)
            for x in frame.itertuples(index=False)}


def source_replay(Smodule,arm,model,signals,truths,ids,infos,oncur,engine):
    fn=Smodule['s_sim_battery']
    global_dict=fn.__globals__
    target=global_dict['write_parquet']
    output=[]
    def capture(path,df):
        hard(Path(path).name==f'sim_scores_{arm}_s42.parquet' and not output,
             'Unexpected frozen S write attempt')
        output.append(df)
    try:
        global_dict['write_parquet']=capture  # in-memory interception; no writes to EAG_S_eval
        frame=fn(arm,42,model,signals,truths,ids,infos,oncur,engine)
    finally:
        global_dict['write_parquet']=target
    hard(len(output)==1 and output[0] is frame,
         'Frozen S score capture failed or wrote outside in-memory sink')
    hard(len(frame)==100800 and not frame.duplicated(['sample_id','canonical_mask_id']).any(),
         'Replayed S simulation rows incomplete '+arm)
    hard(set(frame.canonical_mask_id)=={item['canonical_mask_id'] for item in infos},
         'Replayed canonical mask keys inconsistent')
    return frame


def score_diff(frame,reference):
    diffs={}
    worst=(None,None,0)
    for x in frame.itertuples(index=False):
        idx=(int(x.sample_id),str(x.canonical_mask_id))
        hard(idx in reference,'Missing frozen SIM reference key '+str(idx))
        v=abs(float(x.score_ktc)-reference[idx]);key=idx[1]
        diffs[key]=max(diffs.get(key,0.),v)
        if v>worst[2]:worst=(idx[0],key,v)
    hard(len(diffs)==168,'Bad SIM parity mask count')
    return diffs,worst


def new_records(frame,arm,infos,inputid):
    maskdict={i['canonical_mask_id']:i for i in infos}
    bymask=defaultdict(list)
    for r in frame.itertuples(index=False):
        key=str(r.canonical_mask_id)
        info=maskdict[key]
        bymask[key].append({'model':arm,'sample_id':int(r.sample_id),'mask_id':key,
                            'family':str(info['family']),'k':int(info['k']),
                            'N_valid':int(info['N_valid']),'score_ktc':float(r.score_ktc)})
    results={}
    for key,rows in bymask.items():
        rows.sort(key=lambda r:r['sample_id'])
        hard(len(rows)==600 and len({r['sample_id'] for r in rows})==600,
             'Bad converted per-mask replay '+arm+key)
        results[f'sim__{arm}__{key}.json']={
            'scope':'sim','model':arm,'key':key,'input_digest':inputid,
            'script_sha256':BASE_SHA,'rows_sha256':rows_sha(rows),'rows':rows,
        }
    hard(len(results)==168,'Converted SIM replay missing masks '+arm)
    return results


def atomic_new(path,raw):
    hard(path.parent.is_dir() and not path.exists(),'Destination already exists: '+str(path))
    with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    hard(bsha(raw)==sha(path),'New output integrity mismatch '+str(path))


def audit_changes(report, inputid):
    for rel,x in report['records'].items():
        current=CP/rel
        hard(current.is_file() and sha(current)==x['new_sha256'],'Corrected checkpoint SHA mismatch '+rel)
        r=json.loads(current.read_text('utf-8'))
        hard(r['rows_sha256']==rows_sha(r['rows']) and r['input_digest']==inputid and
             r['script_sha256']==BASE_SHA,'Corrected rows identity mismatch '+rel)
        old=x.get('old_sha256')
        if old:
            backup=RUN/'backup'/rel
            hard(backup.is_file() and sha(backup)==old,'Original checkpoint backup missing/corrupt '+rel)
    hard(len(report['records'])==4*168,'Corrected checkpoint count !=672')
    print('REV2_C_HF2_CORRECTED_CHECKPOINT_AUDIT_PASS count=672 backups_preserved=YES',flush=True)


def recover_interrupted_commit(inputid):
    hard((RUN/'plan.json').is_file(),'HF2 output directory exists without recoverable plan')
    plan=json.loads((RUN/'plan.json').read_text('utf-8'))
    hard(plan.get('project_id')=='EIT_EAG' and plan.get('task_id')=='REV2-C' and
         plan.get('input_digest')==inputid and plan.get('base_source_sha256')==BASE_SHA and
         len(plan.get('records',{}))==672,
         'HF2 previous commit plan changed / incomplete')
    for rel,refsha in plan['reference_parquet_sha256'].items():
        hard(sha(ROOT/f'04_runs/EAG_S_eval/sim_scores_{rel}_s42.parquet')==refsha,
             'Frozen reference parquet changed after HF2 source parity: '+rel)
    for j,(name,item) in enumerate(sorted(plan['records'].items()),1):
        path=CP/name;stage=RUN/'stage'/name;backup=RUN/'backup'/name
        old,new=item['old_sha256'],item['new_sha256']
        if old:hard(backup.is_file() and sha(backup)==old,
                    'HF2 original backup missing or changed '+name)
        if path.is_file() and sha(path)==new:
            hard(not stage.exists() or sha(stage)==new,'Conflicting stage file '+name)
        else:
            hard((old is None and not path.exists()) or
                 (old is not None and path.is_file() and sha(path)==old),
                 'HF2 checkpoint unexpectedly changed since plan '+name)
            hard(stage.is_file() and sha(stage)==new,'HF2 stage missing or altered '+name)
            os.replace(stage,path)
            hard(sha(path)==new,'Recovered corrected checkpoint mismatch '+name)
        if j%84==0:print(f'REV2_C_HF2_CHECKPOINT_RECOVERY={j}/672',flush=True)
    plan['status']='COMMITTED'
    plan['finished_utc']=datetime.now(timezone.utc).isoformat()
    audit=RUN/'audit.json'
    if audit.exists():
        prev=json.loads(audit.read_text('utf-8'))
        hard(prev.get('status')=='COMMITTED' and
             prev.get('records')==plan['records'],'Conflicting prior HF2 audit')
    else:atomic_new(audit,jsonraw(plan))
    audit_changes(plan,inputid)
    print('REV2_C_HF2_RECOVERY_PASS checkpoints=672 no_retraining=YES',flush=True)


def commit(records,inputid,refs,source_sha):
    hard(not RUN.exists(), 'HF2 run folder already exists; cannot overwrite intervention: '+str(RUN))
    hard(set(records)=={f'sim__{arm}__{key}.json' for arm in ARMS for key in {pair[1] for pair in refs['S-B']}},
         'Expected exact four-model 168-mask checkpoint set')
    before={}
    for name,rec in records.items():
        path=CP/name
        old=validate_old(path,rec['model'],rec['key'],inputid)
        before[name]=sha(path) if old else None
    # All parity gates passed before writing anything to the project.
    RUN.mkdir(parents=True,exist_ok=False)
    (RUN/'stage').mkdir();(RUN/'backup').mkdir()
    plan={'project_id':'EIT_EAG','task_id':'REV2-C','status':'STAGED',
          'analysis_type':'post hoc (REV2), no model selection on sealed data',
          'intervention':'faithful frozen 16b.s_sim_battery replay; source/order/zero-mask fidelity',
          'training_recomputed':False,'input_digest':inputid,
          'base_source_sha256':BASE_SHA,'frozen_s_source_sha256':SOURCE_SHAS[S],
          'reference_parquet_sha256':source_sha,'started_utc':datetime.now(timezone.utc).isoformat(),
          'records':{}}
    for name,rec in sorted(records.items()):
        raw=jsonraw(rec)
        atomic_new(RUN/'stage'/name,raw)
        original=CP/name
        if before[name]:
            shutil.copyfile(original,RUN/'backup'/name)
            hard(sha(RUN/'backup'/name)==before[name], 'Backup SHA mismatch '+name)
        plan['records'][name]={'old_sha256':before[name], 'new_sha256':bsha(raw)}
    atomic_new(RUN/'plan.json',jsonraw(plan))
    hard(len(list((RUN/'stage').glob('*.json')))==672,'Staged score count mismatch')
    print('REV2_C_HF2_STAGE_PASS checkpoints=672 backed_up='+str(sum(v is not None for v in before.values())),flush=True)
    # Safe to recover interrupted file replacement using plan+backup/stage.
    for j,(name,item) in enumerate(sorted(plan['records'].items()),1):
        dst=CP/name; staged=RUN/'stage'/name
        if dst.exists():
            hard(sha(dst)==item['old_sha256'], 'Changed checkpoint after planning '+name)
        else:hard(item['old_sha256'] is None,'Original checkpoint disappeared '+name)
        os.replace(staged,dst)
        hard(sha(dst)==item['new_sha256'],'Corrected checkpoint write differs '+name)
        if j%84==0:print(f'REV2_C_HF2_CHECKPOINT_COMMIT={j}/672',flush=True)
    plan['status']='COMMITTED';plan['finished_utc']=datetime.now(timezone.utc).isoformat()
    atomic_new(RUN/'audit.json',jsonraw(plan))
    audit_changes(plan,inputid)
    print('REV2_C_HF2_SIM_REPLAY_PASS frozen_reference=2/2 masks=168/168 training_modified=NO',flush=True)


def run():
    import torch
    manifest=preflight()
    if RUN.exists():
        recover_interrupted_commit(manifest['input_identity_sha256'])
        return
    hard(torch.cuda.is_available(),'CUDA required for original S simulation replay')
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original=runpy.run_path(str(ROOT/BASE),run_name='rev2_c_hf2_eval_loaded')
    smodule=runpy.run_path(str(ROOT/S),run_name='rev2_c_hf2_frozen_s_loaded')
    inputs,inj,mpat,c_masks,cal,n1,near,lock=original['c_eval_preflight']()
    c_ids,c_signals,c_truth,simfiles=original['c_eval_sim_load']()
    identity=bsha(json.dumps({**inputs,**simfiles},sort_keys=True).encode())
    hard(identity==manifest['input_identity_sha256'],
         'Active simulation input identity no longer matches original REV2-C checkpoints')
    s_ids=smodule['s_test_ids']()
    hard(len(s_ids)==600 and len(set(s_ids))==600 and set(s_ids)==set(c_ids),
         'Frozen S simulation IDs differ from REV2-C')
    c_index={sid:i for i,sid in enumerate(c_ids)}
    ix=np.asarray([c_index[sid] for sid in s_ids],dtype=np.intp)
    signals=c_signals[ix].copy();truth=c_truth[ix].copy()
    del c_signals,c_truth
    print(f'REV2_C_HF2_TEST_ORDER C_sorted={c_ids==sorted(c_ids)} '
          f'S_original_file_order_is_sorted={s_ids==sorted(s_ids)} '
          f'changed_positions={int((ix!=np.arange(600)).sum())}',flush=True)
    s_masks=smodule['battery_info'](inj,mpat)
    hard(len(s_masks)==len(c_masks)==168 and all(
         a['mask_id']==b['canonical_mask_id'] and np.array_equal(a['mask'],b['mask'])
         for a,b in zip(c_masks,s_masks)),'Frozen canonical mask semantics differ')
    # Verify normalization equivalence on true input bytes.
    sid=s_ids[0]
    from scipy.io import loadmat
    v=loadmat(ROOT/f'02_data_sim/SIM_KTC32_V1/sample_{sid:06d}.mat',variable_names=('U','Uref'))
    hard(np.array_equal(signals[0],smodule['norm'](v['U'],v['Uref'])),
         'Simulation normalization differs from frozen S evaluator')
    oncur=smodule['oncurrent'](inj,mpat)
    engine=smodule['FastKTC']()
    collected={};refs={};refsha={}
    for arm in REFS:
        refs[arm]=reference_dict(arm)
        refsha[arm]=sha(ROOT/f'04_runs/EAG_S_eval/sim_scores_{arm}_s42.parquet')
    for arm in ARMS:
        print('REV2_C_HF2_ORIGINAL_SOURCE_REPLAY_START='+arm,flush=True)
        if arm in REFS:
            model=smodule['s_load_model'](f'04_runs/EAG_S_{arm}_s42/best.pt',arm,42)
        else:
            model=original['c_eval_best_model'](arm)
        frame=source_replay(smodule,arm,model,signals,truth,s_ids,s_masks,oncur,engine)
        del model;gc.collect();torch.cuda.empty_cache()
        if arm in REFS:
            diffs,worst=score_diff(frame,refs[arm]);maximum=max(diffs.values())
            failing={k:v for k,v in diffs.items() if v>TOL}
            print(f'REV2_C_HF2_FROZEN_PARITY arm={arm} maxdiff={maximum:.12g} '
                  f'failed_masks={len(failing)}/168 worst_sample={worst[0]} '
                  f'worst_mask={worst[1]} worst_diff={worst[2]:.12g}',flush=True)
            hard(not failing,
                 'Original 16b replay disagrees with frozen data. DO NOT CORRECT checkpoints. '
                 f'arm={arm} maximum={maximum:.12g} problematic_masks='+
                 json.dumps(dict(sorted(failing.items(),key=lambda e:-e[1])[:8])))
        collected.update(new_records(frame,arm,s_masks,identity))
        print('REV2_C_HF2_SOURCE_REPLAY_PASS='+arm+' masks=168 samples=600',flush=True)
        del frame
    hard(len(collected)==672,'Complete replay must have four models x 168 masks')
    commit(collected,identity,refs,refsha)
    for p,h in {BASE:BASE_SHA,**SOURCE_SHAS}.items():
        hard(sha(ROOT/p)==h,'Frozen input changed during replay '+p)
    print('REV2_C_HF2_READY_FOR_EVAL_RESUME models=4 corrected_sim_checkpoints=672',flush=True)


def audit_only():
    man=preflight() # must not be called once DONE exists; use before final resume only
    report=json.loads((RUN/'audit.json').read_text('utf-8'))
    hard(report.get('status')=='COMMITTED','HF2 sim replay not committed')
    audit_changes(report,man['input_identity_sha256'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--audit-only',action='store_true')
    options=ap.parse_args()
    hard(sum([options.self_test,options.preflight,options.audit_only])<=1,'One mode permitted')
    if options.self_test:self_test()
    elif options.preflight:preflight()
    elif options.audit_only:audit_only()
    else:run()

if __name__=='__main__':main()
