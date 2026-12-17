#!/usr/bin/env python3
"""REV3 archive HF1: distinguish B lock infrastructure from model runs.
No model execution, deletion, or modification of source files.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

ROOT = Path(r'C:\Users\tuan\EIT\Deeplearning\EIT_EAG')
OUT = Path(r'C:\Users\tuan\EIT_EAG_transfer_PC2\RETURN_to_PC1')
RESULTS = 'REV3_results.zip'
CHECKPOINTS = 'REV3_B_checkpoints.zip'
B_LOCK_DIR = 'EAG_REV3_B_locks'
SCRIPT = '47a_rev3_archive_hf1.py'
MANIFEST = 'MANIFEST_SHA256.csv'
FIELDS = ['zip_name', 'relative_path', 'bytes', 'sha256', 'entry_type', 'review_status', 'checkpoint_hash_source']
CHUNK = 8 * 1024 * 1024
EXPECTED_B = {f'EAG_REV3_B_{arm}_s{s}' for arm in ('GA','GACA','LC','PA','NM','AMP') for s in (42,43,44) if s != 42 or arm in ('NM','AMP')}


def hard(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def fingerprint(p):
    s = p.stat()
    return (s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino)


def regular(p):
    s = p.lstat()
    hard(not p.is_symlink() and not (getattr(s, 'st_file_attributes', 0) & 0x400), f'Link/reparse point prohibited: {p}')
    hard(stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode), f'Special file prohibited: {p}')
    return s


def digest_stream(f, dest=None):
    h = hashlib.sha256(); n = 0
    while True:
        b = f.read(CHUNK)
        if not b:
            break
        h.update(b); n += len(b)
        if dest is not None:
            dest.write(b)
    return n, h.hexdigest()


def digest_file(p):
    with p.open('rb') as f:
        return digest_stream(f)


def tree(p):
    regular(p); hard(p.is_dir(), f'Not a directory: {p}')
    for child in sorted(p.iterdir(), key=lambda x: x.name):
        s = regular(child)
        if stat.S_ISDIR(s.st_mode):
            yield from tree(child)
        else:
            yield child


def inventory(root):
    for base in (root, root/'03_scripts', root/'04_runs'):
        regular(base); hard(base.is_dir(), f'Missing directory: {base}')
    scripts = root/'03_scripts'; runs = root/'04_runs'
    selected = set()
    for pattern in ('3[6-9]*_rev3_*.py', '4[0-7]*_rev3_*.py'):
        found = list(scripts.glob(pattern)); hard(found, f'No scripts for {pattern}')
        selected.update(found)
    hard(scripts/'47_rev3_archive.py' in selected, 'Original archive script missing')
    hard(scripts/SCRIPT in selected, 'Archive HF1 script missing')
    for name in ('run_rev3_queue.sh','run_rev3_queue_worker_3w.sh'):
        found = [p for p in (root/name, scripts/name) if p.exists()]
        hard(found, f'Missing queue script: {name}'); selected.update(found)
    selected.update(root/n for n in ('RUN_REGISTRY.md','NUMBER_TRACE.md'))
    rev = sorted(runs.glob('EAG_REV3_*'))
    dirs = [p for p in rev if p.is_dir()]
    for p in dirs: regular(p)
    b = {p.name for p in dirs if p.name.startswith('EAG_REV3_B_') and p.name != B_LOCK_DIR}
    hard(b == EXPECTED_B, f'B run identity mismatch: missing={sorted(EXPECTED_B-b)} extra={sorted(b-EXPECTED_B)}')
    required = {'EAG_REV3_C_eval','EAG_REV3_D_stats','EAG_REV3_D_uncertainty_HF2','EAG_REV3_D_uncertainty_HF2_checkpoints','EAG_REV3_D_supplement','EAG_REV3_D_gain_debias_N1','EAG_REV3_R_reviewer_checks'}
    hard(required <= {p.name for p in dirs}, f'Missing required runs: {sorted(required-{p.name for p in dirs})}')
    hard((runs/'EAG_REV3_D_stats/resume_001').is_dir(), 'D resume_001 missing')
    checkpoints = set()
    for folder in dirs:
        files = list(tree(folder))
        if folder.name == B_LOCK_DIR:
            hard(not any(p.suffix.lower() in ('.pt','.pth') for p in files), 'Unexpected model checkpoint in B lock directory')
            print(f'REV3_ARCHIVE_B_LOCK_DIR files={len(files)} classification=auxiliary preserved=YES',flush=True)
        else:
            hard(files, f'Empty run directory: {folder}')
        for p in files:
            if folder.name in b and p.suffix.lower() in ('.pt','.pth'):
                checkpoints.add(p)
            else:
                selected.add(p)
    result = {RESULTS: {}, CHECKPOINTS: {}}
    seen = set()
    for zipname, paths in ((RESULTS, selected), (CHECKPOINTS, checkpoints)):
        for p in sorted(paths):
            s = regular(p); hard(stat.S_ISREG(s.st_mode), f'Not a file: {p}')
            rel = p.relative_to(root).as_posix()
            hard(rel.split('/')[0] not in ('02_data_real','02_data_sim'), 'Data exclusion violated')
            hard(rel.casefold() not in seen, f'Duplicate archive path: {rel}')
            seen.add(rel.casefold()); result[zipname][rel] = fingerprint(p)
    return result


def read_json(p):
    regular(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))


def checkpoint_expectations(root, paths):
    """Known status schema from 39a; also reconcile provenance hashes when present."""
    expected = {}
    for name in sorted(EXPECTED_B):
        folder = root/'04_runs'/name
        prefix = f'04_runs/{name}/'
        members = [p for p in paths if p.startswith(prefix)]
        hard(prefix+'best.pt' in members and prefix+'last.pt' in members, f'Missing best/last checkpoint: {name}')
        status = read_json(folder/'status.json')
        arm, seed = name.removeprefix('EAG_REV3_B_').rsplit('_s',1)
        hard(status.get('status') == 'ST_HARD_PASS' and int(status.get('epochs_completed',-1)) == 40, f'B training not complete: {name}')
        hard(str(status.get('arm','')).upper().replace('_','-') == arm and int(status.get('seed',-1)) == int(seed), f'B status identity mismatch: {name}')
        docs = [('status.json', status)]
        if (folder/'provenance.json').exists():
            prov = read_json(folder/'provenance.json')
            hard(prov.get('status') in ('COMPLETE','ST_HARD_PASS'), f'B provenance not complete: {name}')
            for key in ('arm','seed','script_sha256'):
                if key in prov and key in status:
                    hard(str(prov[key]) == str(status[key]), f'B provenance/status {key} mismatch: {name}')
            docs.append(('provenance.json', prov))
        for rel in members:
            sub = rel[len(prefix):]; stem = Path(sub).stem
            claims = []
            for label, doc in docs:
                if sub in ('best.pt','last.pt'):
                    key = stem+'_checkpoint_sha256'
                    if key in doc: claims.append((label+':'+key, doc[key]))
                for key in ('output_sha256','checkpoint_sha256','checkpoints_sha256'):
                    mapping = doc.get(key)
                    if isinstance(mapping,dict):
                        for path in (sub, rel):
                            if path in mapping: claims.append((label+':'+key+':'+path,mapping[path]))
            hard(claims, f'No existing checkpoint digest: {rel}')
            hard(all(isinstance(v,str) and re.fullmatch('[0-9a-fA-F]{64}',v) for _,v in claims), f'Invalid recorded SHA256: {rel}')
            hashes = {v.lower() for _,v in claims}
            hard(len(hashes)==1, f'Checkpoint digest conflict: {rel}')
            expected[rel] = (hashes.pop(), '; '.join(k for k,_ in claims))
        print(f'REV3_B_METADATA_PASS {name} checkpoints={len(members)} provenance_present={len(docs)==2}',flush=True)
    hard(set(expected)==set(paths), 'Checkpoint metadata coverage mismatch')
    return expected


def review(rel):
    parts = rel.split('/')
    if len(parts)>1 and parts[0]=='04_runs' and parts[1]=='EAG_REV3_R_reviewer_checks':
        return 'not reviewed by Director'
    return ''


def archive(root, out):
    hard(not out.resolve().is_relative_to(root.resolve()), 'Archive output must be outside project')
    for name in (RESULTS,CHECKPOINTS,MANIFEST):
        hard(not (out/name).exists() and not (out/name).is_symlink(), f'OUTPUT_ALREADY_EXISTS: {out/name}')
    items = inventory(root)
    expected = checkpoint_expectations(root, items[CHECKPOINTS])
    # Ensure metadata and all other files remain unchanged across the read-only archive.
    hard(inventory(root)==items, 'Source inventory changed during preflight')
    out.mkdir(parents=True, exist_ok=True)
    regular(out)
    total_bytes = sum(fp[0] for group in items.values() for fp in group.values())
    # Conservative bound, including ZIP headers and possible deflate expansion.
    required = total_bytes + total_bytes//100 + 8192*sum(map(len,items.values())) + 64*1024*1024
    free = shutil.disk_usage(out).free
    hard(free>=required, f'Insufficient free disk: free={free} conservative_required={required}')
    print(f'REV3_ARCHIVE_PREFLIGHT_PASS B_runs={len(EXPECTED_B)} checkpoints={len(expected)} results_files={len(items[RESULTS])} source_bytes={total_bytes} free_bytes={free}',flush=True)
    rows=[]
    for zipname, compression in ((RESULTS,zipfile.ZIP_DEFLATED),(CHECKPOINTS,zipfile.ZIP_STORED)):
        dest=out/zipname; group=items[zipname]
        # Exclusive creation: never overwrite or remove existing/partial archives.
        with zipfile.ZipFile(dest,'x',compression=compression,compresslevel=1 if compression==zipfile.ZIP_DEFLATED else None,allowZip64=True) as z:
            for i,(rel,fp) in enumerate(group.items(),1):
                p=root/rel
                hard(fingerprint(p)==fp,f'Source changed before read: {rel}')
                zi=zipfile.ZipInfo.from_file(p,arcname=rel,strict_timestamps=False)
                zi.compress_type=compression
                if compression==zipfile.ZIP_DEFLATED: zi._compresslevel=1
                with p.open('rb') as f, z.open(zi,'w',force_zip64=fp[0]>=2**31-1) as w:
                    n,sha=digest_stream(f,w)
                hard(n==fp[0] and fingerprint(p)==fp,f'Source changed while archiving: {rel}')
                source=''
                if rel in expected:
                    target,source=expected[rel]; hard(sha==target,f'B CHECKPOINT SHA MISMATCH: {rel}')
                rows.append(dict(zip_name=zipname,relative_path=rel,bytes=n,sha256=sha,entry_type='member',review_status=review(rel),checkpoint_hash_source=source))
                if i%500==0 or i==len(group) or zipname==CHECKPOINTS:
                    print(f'REV3_ARCHIVE_WRITTEN {zipname} {i}/{len(group)}',flush=True)
    # Manifest is published only after full verification, including actual ZIP byte digests.
    verified=0
    for zipname in (RESULTS,CHECKPOINTS):
        dest=out/zipname; before=fingerprint(dest)
        group={r['relative_path']:r for r in rows if r['zip_name']==zipname}
        with zipfile.ZipFile(dest,'r') as z:
            names=z.namelist()
            hard(len(names)==len(set(names)) and set(names)==set(group),f'ZIP member mismatch: {zipname}')
            for i,info in enumerate(z.infolist(),1):
                r=group[info.filename]
                if zipname==CHECKPOINTS: hard(info.compress_type==zipfile.ZIP_STORED,'B checkpoint compression mismatch')
                with z.open(info,'r') as f: n,sha=digest_stream(f)
                hard(n==r['bytes']==info.file_size and sha==r['sha256'], f'ZIP member SHA mismatch: {info.filename}')
                if info.filename in expected: hard(sha==expected[info.filename][0],f'B archived SHA mismatch: {info.filename}')
                verified+=1
                if i%500==0 or i==len(group) or zipname==CHECKPOINTS:
                    print(f'REV3_ARCHIVE_RECHECKED {zipname} {i}/{len(group)}',flush=True)
        n,sha=digest_file(dest)
        hard(fingerprint(dest)==before and n==before[0],f'ZIP changed during verification: {zipname}')
        rows.append(dict(zip_name=zipname,relative_path=zipname,bytes=n,sha256=sha,entry_type='zip',review_status='',checkpoint_hash_source=''))
    hard(inventory(root)==items,'Source inventory changed; no verified manifest published')
    hard(verified==sum(map(len,items.values())), 'Verified file count mismatch')
    # No existing project files are modified. Manifest is exclusive-create as well.
    with (out/MANIFEST).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    with (out/MANIFEST).open(newline='',encoding='utf-8') as f:
        back=list(csv.DictReader(f))
    hard(back==[{k:str(r[k]) for k in FIELDS} for r in rows],'Manifest readback mismatch')
    print(f'REV3_B_CHECKPOINT_HASH_PASS runs={len(EXPECTED_B)} files={len(expected)}',flush=True)
    print(f'REV3_ARCHIVE_VERIFIED files={verified} mismatches=0',flush=True)
    print(f'REV3_ARCHIVE_COMPLETE output={out} source_files_modified=NO',flush=True)


def self_test():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)/'project'; out=Path(t)/'transfer'; root.mkdir()
        def put(rel,data=b'test'):
            p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        for name in ('03_scripts/36_rev3_test.py','03_scripts/47_rev3_archive.py','03_scripts/'+SCRIPT,'03_scripts/run_rev3_queue.sh','run_rev3_queue_worker_3w.sh','RUN_REGISTRY.md','NUMBER_TRACE.md','02_data_real/NEVER_INCLUDE','02_data_sim/NEVER_INCLUDE'):
            put(name)
        for name in EXPECTED_B:
            pre=f'04_runs/{name}/'; arm,seed=name.removeprefix('EAG_REV3_B_').rsplit('_s',1)
            put(pre+'best.pt',b'best');put(pre+'last.pt',b'last')
            d=dict(status='ST_HARD_PASS',arm=arm,seed=int(seed),epochs_completed=40,best_checkpoint_sha256=hashlib.sha256(b'best').hexdigest(),last_checkpoint_sha256=hashlib.sha256(b'last').hexdigest())
            put(pre+'status.json',json.dumps(d).encode());put(pre+'provenance.json',json.dumps(dict(d,status='COMPLETE')).encode())
        for name in ('C_eval','D_stats/resume_001','D_uncertainty_HF2','D_uncertainty_HF2_checkpoints','D_supplement','D_gain_debias_N1','R_reviewer_checks'):
            put(f'04_runs/EAG_REV3_{name}/summary.json')
        # Regression for the actual PC2 extra directory: empty and populated.
        lock=root/'04_runs'/B_LOCK_DIR; lock.mkdir()
        empty=inventory(root)
        hard(not any('/'+B_LOCK_DIR+'/' in r for r in empty[RESULTS]),'Empty lock directory must have no file rows')
        put('04_runs/'+B_LOCK_DIR+'/retained.lock',b'lock metadata')
        before=inventory(root)
        hard(set(before[RESULTS])-set(empty[RESULTS])=={'04_runs/'+B_LOCK_DIR+'/retained.lock'},'Lock content missing from results')
        hard(before[CHECKPOINTS]==empty[CHECKPOINTS],'Lock changed B checkpoints')
        extra=root/'04_runs/EAG_REV3_B_UNEXPECTED_s42'; extra.mkdir()
        try: inventory(root)
        except RuntimeError as e: hard('B run identity mismatch' in str(e),'Wrong unexpected B error')
        else: raise RuntimeError('Unexpected B run not rejected')
        extra.rmdir()  # synthetic fixture only
        hard(before==inventory(root),'Unexpected source state')
        archive(root,out);hard(before==inventory(root),'Self-test source modified')
        with (out/MANIFEST).open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        hard(sum(r['entry_type']=='zip' for r in rows)==2,'Self-test ZIP rows')
        hard(any(r['review_status']=='not reviewed by Director' for r in rows),'Self-test reviewer label')
        hard(any(r['zip_name']==RESULTS and r['relative_path']=='04_runs/'+B_LOCK_DIR+'/retained.lock' and r['sha256']==hashlib.sha256(b'lock metadata').hexdigest() for r in rows),'Lock file manifest verification failed')
        hard(not any('02_data_' in r['relative_path'] for r in rows),'Self-test data exclusion')
        try: archive(root,out)
        except RuntimeError as e: hard('OUTPUT_ALREADY_EXISTS' in str(e),'Wrong collision error')
        else: raise RuntimeError('Collision test failed')
        # Contradict one recorded hash: must fail, not silently prefer one source.
        name=sorted(EXPECTED_B)[0]; p=root/'04_runs'/name/'provenance.json'
        d=read_json(p);d['best_checkpoint_sha256']='0'*64;p.write_text(json.dumps(d),encoding='utf-8')
        try: checkpoint_expectations(root, before[CHECKPOINTS])
        except RuntimeError as e: hard('digest conflict' in str(e),'Wrong conflict error')
        else: raise RuntimeError('Checkpoint conflict test failed')
    print('REV3_ARCHIVE_HF1_LOCK_REGRESSION_PASS',flush=True)
    print('REV3_ARCHIVE_SELF_TEST_PASS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');a=parser.parse_args()
    if a.self_test: self_test()
    else:
        hard(Path(__file__).resolve()==(ROOT/'03_scripts'/SCRIPT).resolve(),'Install script at requested project path')
        archive(ROOT,OUT)
