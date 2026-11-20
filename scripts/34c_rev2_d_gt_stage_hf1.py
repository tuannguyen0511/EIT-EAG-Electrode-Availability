#!/usr/bin/env python3
"""EIT_EAG REV2-D HF1 input-only staging of original Zenodo v2/v3 GT.

Does not execute REV2-D statistics and does not alter frozen inputs/outputs.
Uses only archive links/checksums supplied by Zenodo's record metadata.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile

PROJECT_ID='EIT_EAG'
TARGET='01_data_real/REAL03_KTC2023_GT_versions'
RECORDS={'v2':10418802,'v3':10986692}
# v2 MD5 reported in the official record; prevents an API/file identification regression.
V2_MD5={'Codes_Python.zip':'920a41ae5dce5a4b6509726608bbc697',
        'EvaluationData.zip':'4ebd20e889252404fefd30f25936e37d'}
LIMIT_ARCHIVE=64*1024*1024
LIMIT_MEMBER=32*1024*1024
USER_AGENT='EIT-EAG-REV2-D-GT-Provenance/1.0 (research reproducibility)'


def hard(condition, message):
    if not condition: raise RuntimeError('REV2_D_GT_HARD_STOP: '+str(message))


def hexdigest(data, algo):
    h=hashlib.new(algo); h.update(data); return h.hexdigest()


def expected():
    return {f'DEV_P{i}' for i in range(1,5)}|{f'L{L}_P{i}' for L in range(1,8) for i in range(1,4)}


def identity(member):
    p=member.replace('\\','/')
    parts=p.split('/')
    hard(not p.startswith('/') and not any(x in ('..','') for x in parts) and not re.match(r'^[a-zA-Z]:',p),
         'Unsafe ZIP path: '+member)
    a=re.search(r'(?i)(?:^|/)GroundTruths/true([1-4])\.mat$',p)
    if a:
        n=int(a.group(1));return (f'DEV_P{n}', f'Codes_Python/Codes_Python/GroundTruths/true{n}.mat')
    a=re.search(r'(?i)(?:^|/)GroundTruths/level_([1-7])/([1-3])_true\.mat$',p)
    if a:
        L,i=map(int,a.groups());return (f'L{L}_P{i}', f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{i}_true.mat')
    return None


def read_url(url,limit, retries=4):
    p=urlparse(url)
    hard(p.scheme=='https' and p.netloc and (p.hostname=='zenodo.org' or p.hostname.endswith('.zenodo.org')),
         'Only official Zenodo HTTPS download URLs allowed: '+str(url))
    for j in range(retries):
        try:
            req=Request(url,headers={'User-Agent':USER_AGENT,'Accept':'application/json, application/octet-stream'})
            with urlopen(req,timeout=90) as response:
                out=io.BytesIO()
                while True:
                    piece=response.read(1024*1024)
                    if not piece: break
                    hard(out.tell()+len(piece)<=limit,'Downloaded file exceeds size limit')
                    out.write(piece)
                return out.getvalue()
        except (HTTPError,URLError,TimeoutError,OSError) as error:
            print(f'REV2_D_GT_NETWORK_RETRY={j+1}/{retries} error={type(error).__name__}: {error}',flush=True)
            if j==retries-1: raise RuntimeError(f'Official Zenodo download failed for {url}: {error}') from error
            time.sleep(min(2**j,8))


def record_identity(data, version):
    """Accept omitted optional version only with immutable record ID + DOI lock."""
    rid=RECORDS[version]
    hard(isinstance(data, dict), 'Invalid Zenodo record object')
    hard(int(data.get('id',-1))==rid, 'Zenodo record ID mismatch '+version)
    doi='10.5281/zenodo.'+str(rid)
    declared_doi=str(data.get('doi','')).strip().lower()
    hard(declared_doi==doi, f'{version} DOI mismatch: {declared_doi!r} != {doi!r}')
    metadata=data.get('metadata',{})
    hard(isinstance(metadata,dict), 'Zenodo metadata is not a mapping')
    title=str(metadata.get('title','')).strip().lower()
    hard('kuopio tomography challenge 2023' in title and
         'electrical impedance' in title, f'Unexpected Zenodo dataset title: {title!r}')
    declared=str(metadata.get('version') or '').strip().lower()
    if declared:
        hard(declared in (version,version[1:]),
             f'Zenodo record {rid} version unexpected: {declared!r}')
        print(f'REV2_D_GT_VERSION_LABEL_VERIFIED={version} label={declared}',flush=True)
    else:
        # Zenodo's version string is optional; the immutable record DOI, numeric
        # record ID and archive checksums, NOT this label, identify the release.
        print(f'REV2_D_GT_VERSION_LABEL_UNREPORTED={version} DOI_RECORD_LOCK_PASS={doi}',flush=True)
    return declared


def fetch_record(version):
    rid=RECORDS[version]
    source=f'https://zenodo.org/api/records/{rid}'
    data=json.loads(read_url(source,2*1024*1024).decode('utf-8'))
    record_identity(data,version)
    files={f.get('key'):f for f in data.get('files',[])}
    hard(all(n in files for n in ('Codes_Python.zip','EvaluationData.zip')),
         f'Expected two archives unavailable in Zenodo {version}: {list(files)}')
    return data, files


def verify_blob(blob,entry,version,filename):
    size=int(entry.get('size',-1))
    hard(0<size<=LIMIT_ARCHIVE and len(blob)==size,f'{version}/{filename} size mismatch')
    c=str(entry.get('checksum','')).lower().strip()
    mm=re.fullmatch(r'(md5|sha256):([0-9a-f]+)',c)
    hard(mm is not None,f'{version}/{filename} missing supported provider checksum')
    hard(hexdigest(blob,mm.group(1))==mm.group(2),f'{version}/{filename} checksum mismatch')
    if version=='v2':
        hard(hexdigest(blob,'md5')==V2_MD5[filename],f'v2 official archive MD5 mismatch: {filename}')
    return {'filename':filename,'source_checksum':c, 'size':size,
            'sha256':hexdigest(blob,'sha256')}


def extract_gt(blob,version,filename,staging,found):
    with zipfile.ZipFile(io.BytesIO(blob),'r') as z:
        hard(z.testzip() is None,f'{version} corrupt ZIP {filename}')
        for info in z.infolist():
            if info.is_dir(): continue
            record=identity(info.filename)
            if record is None: continue
            key,rel=record
            hard(info.file_size>0 and info.file_size<=LIMIT_MEMBER, 'GT file size invalid: '+info.filename)
            hard(key not in found,f'Duplicate ground truth {version} {key} in {filename}')
            # .mat data are copied as bytes without transformations or label interpretation.
            raw=z.read(info)
            hard(len(raw)==info.file_size,'GT uncompressed length inconsistent')
            target=staging/rel
            hard(target.resolve().is_relative_to(staging.resolve()),'Unsafe normalized destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:f.write(raw)
            found[key]={'relative_path':rel,'sha256':hexdigest(raw,'sha256'),
                        'size':len(raw),'archive':filename,'member':info.filename}
    print(f'REV2_D_GT_{version.upper()}_ARCHIVE={filename} keys_so_far={len(found)}/25',flush=True)


def existing_verified(dest,version):
    receipt=dest/'SOURCE_MANIFEST.json'
    hard(receipt.is_file(),f'Existing {version} directory has no receipt: {dest}; refusing overwrite')
    manifest=json.loads(receipt.read_text('utf-8'))
    hard(manifest.get('source_record_id')==RECORDS[version] and
         manifest.get('source_version')==version,'Existing version receipt mismatch')
    records=manifest.get('ground_truths',{})
    hard(set(records)==expected(),f'Existing {version} receipt GT inventory invalid')
    for name,row in records.items():
        p=(dest/row['relative_path']).resolve()
        hard(p.is_relative_to(dest.resolve()) and p.is_file(),'Existing GT missing/unsafe '+name)
        hard(hexdigest(p.read_bytes(),'sha256')==row['sha256'],f'Existing {version} GT modified: {name}')
    print(f'REV2_D_GT_{version.upper()}_EXISTING_VERIFIED_PASS=25/25',flush=True)


def run():
    root=Path.cwd().resolve()
    hard(root.name==PROJECT_ID and (root/'03_scripts').is_dir() and
         (root/'04_runs/EAG_G4P/predictions_lock.json').is_file(),
         'Not the verified EIT_EAG project root')
    hard((root/'03_scripts/26_rev_stats.py').is_file() and
         (root/'03_scripts/16b_s_evaluate.py').is_file(), 'Missing original REV2-D analysis sources')
    hard(not (root/'04_runs/EAG_REV2_D_stats').exists(),'REV2-D run already exists; input staging is not permitted')
    base=root/TARGET
    hard(base.parent.is_dir(),'Missing 01_data_real source directory')
    base.mkdir(exist_ok=True)
    print('REV2_D_GT_PROJECT_CHECK_PASS root='+str(root),flush=True)
    for version in ('v2','v3'):
        target=base/version
        if target.exists():
            existing_verified(target,version)
            continue
        print('REV2_D_GT_STAGE_START='+version,flush=True)
        rec,files=fetch_record(version)
        with tempfile.TemporaryDirectory(prefix=f'.rev2_d_{version}_',dir=base) as work:
            staging=Path(work)/version
            staging.mkdir()
            found={}; archives={}
            for name in ('Codes_Python.zip','EvaluationData.zip'):
                entry=files[name]
                link=entry.get('links',{}).get('content') or entry.get('links',{}).get('self')
                hard(isinstance(link,str),'Zenodo archive lacks downloadable link '+name)
                blob=read_url(link,LIMIT_ARCHIVE)
                archives[name]=verify_blob(blob,entry,version,name)
                extract_gt(blob,version,name,staging,found)
            hard(set(found)==expected(),f'{version} GT expected 25, actual keys {sorted(found)}; missing {sorted(expected()-set(found))}')
            receipt={'project_id':PROJECT_ID,'task_id':'REV2-D','purpose':'input-only GroundTruth version provenance',
                     'source_version':version,'source_record_id':RECORDS[version],
                     'source_doi':'10.5281/zenodo.'+str(RECORDS[version]),
                     'source_page':'https://zenodo.org/records/'+str(RECORDS[version]),
                     'metadata_version':str(rec.get('metadata',{}).get('version') or ''),
                     'acquired_utc':datetime.now(timezone.utc).isoformat(),
                     'archives':archives,'ground_truths':dict(sorted(found.items())),
                     'n_ground_truths':25,'frozen_sources_modified':False,
                     'analysis_performed':False}
            (staging/'SOURCE_MANIFEST.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            hard(not target.exists(),'Concurrent target created: '+str(target))
            os.replace(staging,target)
        existing_verified(target,version)
        print('REV2_D_GT_STAGE_COMMITTED='+version,flush=True)
    print('REV2_D_GT_STAGING_PASS=50/50',flush=True)
    print('REV2_D_GT_FROZEN_RUNS_MODIFIED=NO CUDA_USED=NO',flush=True)


def self_test():
    assert len(expected())==25
    assert identity('Codes_Python/Codes_Python/GroundTruths/true1.mat')[0]=='DEV_P1'
    assert identity('EvaluationData/EvaluationData/GroundTruths/level_7/3_true.mat')[0]=='L7_P3'
    assert identity('EvaluationData_full/GroundTruths/level_7/3_true.mat')[0]=='L7_P3'
    for bad in ('../GroundTruths/true1.mat','C:/GroundTruths/true1.mat','/GroundTruths/true1.mat'):
        try:identity(bad)
        except RuntimeError:pass
        else:raise AssertionError('Unsafe path accepted '+bad)
    with tempfile.TemporaryDirectory() as w:
        scratch=Path(w); found={}
        for archive in ('Codes_Python.zip','EvaluationData.zip'):
            b=io.BytesIO()
            with zipfile.ZipFile(b,'w') as z:
                if archive=='Codes_Python.zip':
                    for i in range(1,5):z.writestr(f'Codes_Python/GroundTruths/true{i}.mat',b'MAT-'+bytes([i]))
                else:
                    for L in range(1,8):
                        for i in range(1,4):z.writestr(f'EvaluationData/GroundTruths/level_{L}/{i}_true.mat',b'MAT-'+bytes([L,i]))
            extract_gt(b.getvalue(),'test',archive,scratch,found)
        assert set(found)==expected()
        assert all((scratch/row['relative_path']).is_file() for row in found.values())
    print('REV2_D_GT_SYNTHETIC_SELF_TEST_PASS extracted=25/25 path_security=PASS',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    try:
        if a.self_test:self_test()
        else:run()
    except Exception as e:
        print(f'REV2_D_GT_STAGING_FAIL={type(e).__name__}: {e}',flush=True)
        print('TASK_BLOCKED PHASE=GT_ACQUISITION EXIT_CODE=2 NEXT_ACTION=CHECK_OFFICIAL_ZENODO_DOWNLOAD_OR_SUPPLY_ARCHIVES',flush=True)
        sys.exit(2)
