#!/usr/bin/env python3
"""EIT_EAG REV2-C HF1: authenticated M121 zero-mask repair, no retraining.

Original 16b_s_evaluate.py applies background output to all-zero M121 mask.
33_rev2_gain_train.py evaluated the model instead, breaking parity. This
helper does not modify that source (training/checkpoint SHA must remain frozen).
It audits 167 nonzero masks, independently computes M121 KTC scores from GT,
then quarantines incorrect own REV2-C simulation checkpoints and installs
corrected checkpoints with a manifest recording the intervention.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys

PROJECT = 'EIT_EAG'
TASK = 'REV2-C'
BASE_SCRIPT = '03_scripts/33_rev2_gain_train.py'
BASE_SHA = 'ab4ada98dfd65abb1d6778840cb6c90cbb6a3b58f8e199eb715827fd5e895f8b'
S_SOURCE_SHA = 'd961818e41a40418e7a14f283eb38b36c6dcdec12b75b58c24c1e72572c8185a'
SOURCE_SHA = {
 '03_scripts/16b_s_evaluate.py':S_SOURCE_SHA,
 '03_scripts/17_g4p_sealed_test.py':'28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa',
 '03_scripts/29_rev_train.py':'eb70a85bfe1cee47934587a7df9877cec0f53fc46f63a9f3fca1bd70e4cc5693',
 '03_scripts/30_rev_evaluate.py':'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6',
}
ZERO = 'M121'
ARMS = ('S-B','S-CA','GA','GACA')
ROOT = Path.cwd().resolve()
EVAL = ROOT/'04_runs/EAG_REV2_C_eval'
CP = EVAL/'checkpoints'
FIX = ROOT/'04_runs/EAG_REV2_C_operator/hf1_m121_repair'


def hard(ok, why):
    if not bool(ok): raise RuntimeError('REV2_C_HF1_HARD_STOP: '+str(why))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()


def bytes_sha(buf): return hashlib.sha256(buf).hexdigest()


def json_bytes(obj): return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')


def rows_digest(rows):return bytes_sha(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8'))


def original_source_rule(src):
    import ast
    module = ast.parse(src)
    fn = next((f for f in module.body if isinstance(f,ast.FunctionDef) and f.name=='s_sim_battery'),None)
    hard(fn is not None,'Frozen S evaluator lacks s_sim_battery')
    s=ast.get_source_segment(src,fn)
    hard('if not mask.any():' in s and 'preds = np.zeros((end-start,256,256), dtype=np.uint8)' in s,
         'Frozen S evaluator M121 zero-background rule changed')
    return True


def self_test():
    row={'model':'S-B','sample_id':1,'mask_id':ZERO,'family':'C','k':12,'N_valid':0,'score_ktc':0.5}
    r=[row]
    rec={'scope':'sim','model':'S-B','key':ZERO,'input_digest':'a'*64,
         'script_sha256':'b'*64,'rows_sha256':rows_digest(r),'rows':r}
    hard(rec['rows_sha256']==rows_digest(json.loads(json_bytes(rec))['rows']), 'Rows JSON round-trip')
    changed=[dict(row,score_ktc=0.25)]
    hard(rows_digest(r)!=rows_digest(changed),'Wrong zero-mask score must change checkpoint SHA')
    src=Path(__file__).read_text('utf-8')
    hard('M121' in src and all(n in src for n in ARMS),'Self-test marker missing')
    print('REV2_C_HF1_SELF_TEST_PASS checkpoint_sha=True zero_mask_identity=True no_project_writes=YES',flush=True)


def preflight():
    hard(ROOT.name=='EIT_EAG' and str(ROOT).replace('\\','/').lower().endswith('/tuan/eit/deeplearning/eit_eag'),
         'PROJECT_CONTEXT_UNVERIFIED: EIT_EAG project root')
    hard((ROOT/'RUN_REGISTRY.md').is_file(),'Project registry absent')
    for rel,sha in {**SOURCE_SHA,BASE_SCRIPT:BASE_SHA}.items():
        p=ROOT/rel
        hard(p.is_file() and digest(p)==sha,'Source missing or SHA mismatch: '+rel)
    original_source_rule((ROOT/'03_scripts/16b_s_evaluate.py').read_text('utf-8-sig'))
    hard(CP.is_dir() and (EVAL/'eval_manifest.json').is_file(),'Missing REV2-C evaluation checkpoint directory/manifest')
    hard(not (EVAL/'DONE.json').is_file(),'Evaluation already complete; no repair permitted')
    manifest=json.loads((EVAL/'eval_manifest.json').read_text('utf-8'))
    hard(manifest.get('project_id')==PROJECT and manifest.get('task_id')==TASK and
         manifest.get('script_sha256')==BASE_SHA and
         isinstance(manifest.get('input_identity_sha256'),str) and len(manifest['input_identity_sha256'])==64,
         'REV2-C evaluation identity mismatch')
    hard((ROOT/'04_runs/EAG_REV2_B_HF1_audit/audit_hf1.json').is_file(),'Missing REV2-B audit')
    for arm in ('GA','GACA'):
        run=ROOT/f'04_runs/EAG_REV2_C_{arm}_s42'
        p=run/'status.json'
        hard(p.is_file(),'No frozen completed training for '+arm)
        status=json.loads(p.read_text('utf-8'))
        hard(status.get('status')=='ST_HARD_PASS' and status.get('script_sha256')==BASE_SHA and
             status.get('arm')==arm and int(status.get('seed',-1))==42 and
             int(status.get('epochs_completed',-1))==40 and
             digest(run/'best.pt')==status.get('best_checkpoint_sha256') and
             digest(run/'last.pt')==status.get('last_checkpoint_sha256'),
             'Training is not complete/verified: '+arm)
    print('REV2_C_HF1_PREFLIGHT_PASS source=5/5 GA=40 GACA=40 training_modified=NO',flush=True)
    return manifest


def inspect_existing_checkpoint(path,model,key,identity):
    ck=json.loads(path.read_text('utf-8'))
    rows=ck.get('rows',[])
    hard(ck.get('scope')=='sim' and ck.get('model')==model and
         ck.get('key')==key and ck.get('input_digest')==identity and
         ck.get('script_sha256')==BASE_SHA and len(rows)==600 and
         ck.get('rows_sha256')==rows_digest(rows), 'Checkpoint corrupted: '+str(path))
    hard(all(r.get('model')==model and r.get('mask_id')==key and
             isinstance(r.get('score_ktc'),(int,float)) and math.isfinite(r['score_ktc']) for r in rows),
         'Checkpoint row fields corrupted: '+str(path))
    ids=[int(r['sample_id']) for r in rows]
    hard(len(set(ids))==600,'Checkpoint duplicated sample IDs: '+str(path))
    return ck


def ref_frame(root,arm):
    import pandas as pd
    p=root/f'04_runs/EAG_S_eval/sim_scores_{arm}_s42.parquet'
    hard(p.is_file(),'Frozen simulation reference missing: '+str(p))
    frame=pd.read_parquet(p)
    if 'canonical_mask_id' not in frame:
        mp=pd.read_csv(root/'04_runs/EAG_S06_mask_battery/canonical_mask_map.csv',dtype=str)
        hard({'mask_id','canonical_mask_id'}.issubset(mp.columns),'canonical map fields missing')
        frame=frame.merge(mp[['mask_id','canonical_mask_id']],on='mask_id',validate='many_to_one')
    if 'seed' in frame: frame=frame[frame['seed'].astype(int).eq(42)]
    if 'arm' in frame:frame=frame[frame['arm'].eq(arm)]
    hard({'sample_id','canonical_mask_id','score_ktc'}.issubset(frame.columns),'Frozen sim fields missing')
    hard(len(frame)==600*168 and not frame.duplicated(['sample_id','canonical_mask_id']).any(),
         'Frozen sim reference coverage incomplete: '+arm)
    data={(int(r.sample_id),str(r.canonical_mask_id)):float(r.score_ktc) for r in frame.itertuples(index=False)}
    hard(len(data)==600*168 and all(math.isfinite(v) for v in data.values()),'Frozen reference values invalid')
    return data


def checkpoint_record(model,rows,identity):
    hard(len(rows)==600 and all(r['mask_id']==ZERO for r in rows),'Invalid new M121 checkpoint')
    return {'scope':'sim','model':model,'key':ZERO,'input_digest':identity,
            'script_sha256':BASE_SHA,'rows_sha256':rows_digest(rows),'rows':rows}


def store_checked(path,record):
    hard(not path.exists(),'Checkpoint target occupied: '+str(path))
    pending=path.with_name(path.name+'.hf1.pending')
    hard(not pending.exists(),'Pending HF1 checkpoint occupied')
    with pending.open('xb') as f:
        f.write(json_bytes(record));f.flush();os.fsync(f.fileno())
    os.replace(pending,path)
    hard(digest(path)==bytes_sha(json_bytes(record)),'Checkpoint SHA round trip mismatch: '+str(path))


def run():
    import numpy as np
    self_test()
    manifest=preflight()
    identity=manifest['input_identity_sha256']
    # Validate every preserved S-B checkpoint, not only a global difference.
    frozen=ref_frame(ROOT,'S-B')
    chk=[];per_mask={};known=set()
    for path in sorted(CP.glob('sim__S-B__*.json')):
        key=path.stem[len('sim__S-B__'):]
        hard(key not in known,'Duplicate checkpoint mask')
        known.add(key)
        ck=inspect_existing_checkpoint(path,'S-B',key,identity)
        diffs=[abs(float(r['score_ktc'])-frozen[(int(r['sample_id']),key)]) for r in ck['rows']]
        per_mask[key]=max(diffs)
        chk.append(path)
    hard(len(chk)==168 and ZERO in known,'Expected 168 completed S-B simulation checkpoints before repair')
    failing={k:v for k,v in per_mask.items() if v>1e-6}
    nonzero_max=max(v for k,v in per_mask.items() if k!=ZERO)
    print(f'REV2_C_HF1_MASK_PARITY_DIAGNOSTIC total=168 nonzero_maxdiff={nonzero_max:.12g} '
          f'M121_diff={per_mask[ZERO]:.12g} failed_masks={len(failing)}',flush=True)
    hard(not (set(failing)-{ZERO}),
         'Frozen SIM parity fails for nonzero masks: '+json.dumps({k:failing[k] for k in sorted(failing) if k!=ZERO},sort_keys=True))
    # Independent ground-truth scoring. Never copy scores from frozen tables.
    original=runpy.run_path(str(ROOT/BASE_SCRIPT),run_name='rev2_c_hf1_loaded')
    c_pre=original['c_eval_preflight']
    _,inj,mpat,masks,_,_,_,_=c_pre()
    zero=[x for x in masks if x['mask_id']==ZERO]
    hard(len(zero)==1 and int(zero[0]['N_valid'])==0 and not zero[0]['mask'].any(),
         'M121 all-zero physical mask not identified')
    ids,_,truths,files=original['c_eval_sim_load']()
    hard(len(ids)==600 and len(files)==600,'SIM test coverage lost')
    score_engine=original['c_FastKTC']()
    background=np.zeros((256,256),dtype=np.uint8)
    values={int(sid):float(score_engine.score(background,score_engine.truth_cache(truth)))
            for sid,truth in zip(ids,truths)}
    for arm in ('S-B','S-CA'):
        expected=ref_frame(ROOT,arm)
        err=max(abs(values[sid]-expected[(sid,ZERO)]) for sid in ids)
        hard(err<=1e-6,f'Independent zero-mask KTC scoring does not match frozen {arm}: maxdiff={err:.12g}')
        print(f'REV2_C_HF1_ZERO_GT_SCORE_PARITY_PASS arm={arm} maxdiff={err:.12g}',flush=True)
    # Fresh consistency audit immediately before writes.
    for key,diff in per_mask.items():
        if key!=ZERO:hard(diff<=1e-6,'Nonzero parity changed unexpectedly')
    FIX.mkdir(parents=True,exist_ok=True)
    repairs=[]
    for arm in ARMS:
        path=CP/f'sim__{arm}__{ZERO}.json'
        if path.exists():
            old=inspect_existing_checkpoint(path,arm,ZERO,identity)
            rows=[dict(r,score_ktc=values[int(r['sample_id'])]) for r in old['rows']]
        else:
            rows=[{'model':arm,'sample_id':int(sid),'mask_id':ZERO,
                   'family':zero[0]['family'],'k':int(zero[0]['k']),
                   'N_valid':0,'score_ktc':values[int(sid)]} for sid in ids]
            old=None
        hard(set(int(r['sample_id']) for r in rows)==set(ids),'M121 sample ID mismatch '+arm)
        repaired=checkpoint_record(arm,rows,identity)
        if old is not None and old['rows_sha256']==repaired['rows_sha256']:
            print(f'REV2_C_HF1_ZERO_CHECKPOINT_ALREADY_CORRECT={arm}',flush=True)
            repairs.append({'arm':arm,'action':'already_correct','sha256':digest(path)})
            continue
        archived=None
        if old is not None:
            archived=FIX/f'original_sim__{arm}__{ZERO}.json'
            hard(not archived.exists(),f'Quarantine checkpoint occupied unexpectedly: {archived}')
            old_sha=digest(path)
            os.rename(path,archived)
            hard(digest(archived)==old_sha,'Quarantine write not faithful '+arm)
        store_checked(path,repaired)
        repairs.append({'arm':arm,'action':'replaced' if old else 'created',
                        'before_sha256':digest(archived) if archived else None,
                        'after_sha256':digest(path),'archived_path':str(archived.relative_to(ROOT)) if archived else None})
        print(f'REV2_C_HF1_ZERO_CHECKPOINT_REPAIRED={arm} source=GT background=ZERO n=600',flush=True)
    record={'project_id':PROJECT,'task_id':TASK,'source_sha256':BASE_SHA,
            'eval_input_identity_sha256':identity,'rule':'S_eval M121 non-observation returns background label 0',
            'nonzero_mask_count':167,'nonzero_max_diff':nonzero_max,
            'repair_mask':ZERO,'samples':600,'source_of_scores':'independent FFT-equivalent KTC scorer and original GT',
            'repairs':repairs}
    path=FIX/'repair_hf1.json'
    if path.exists():
        prev=json.loads(path.read_text('utf-8'))
        hard(prev.get('source_sha256')==BASE_SHA and prev.get('repair_mask')==ZERO,
             'Preexisting HF1 record contradicts verified source')
        print('REV2_C_HF1_REPAIR_RECORD_REUSED',flush=True)
    else:store_checked(path,record)
    hard(digest(ROOT/BASE_SCRIPT)==BASE_SHA,'Frozen REV2-C code modified during HF1')
    print(f'REV2_C_HF1_REPAIR_PASS M121=4/4 nonempty_parity=167/167 '
          f'no_retraining=YES report={path}',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:run()


if __name__=='__main__':main()
