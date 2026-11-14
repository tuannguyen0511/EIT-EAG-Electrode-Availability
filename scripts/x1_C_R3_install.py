#!/usr/bin/env python3
"""Guarded, independently auditable EIT_EAG X1-C R2 -> R3 installer.

Usage, from the repository root on the user's Windows PC:
  python -B 03_scripts/x1_C_R3_install.py --preflight
  python -B 03_scripts/x1_C_R3_install.py --install

The preflight is read-only. The install operation creates only a new R2
source backup and a new R3 amendment before replacing the designated
evaluator. It never writes to real data, simulation chunks, masks, OED,
existing locks or earlier recovery amendments. It refuses all mismatches.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / '03_scripts'
RUN = ROOT / '04_runs/EAG_X1'
SIM = ROOT / '02_data_sim/SIM_16EL_V1'
REPORT_DIR = ROOT / '05_reports'
R2_SOURCE = SCRIPT_DIR / '20c_x1_masks_oed.py'
R3_CANDIDATE = SCRIPT_DIR / '20c_x1_masks_oed_R3.py'
R2_BACKUP = SCRIPT_DIR / '20c_x1_masks_oed_R2_backup.py'
R0_BACKUP = SCRIPT_DIR / '20c_x1_masks_oed_R0_backup.py'
AMEND_R2 = RUN / 'stage_c_recovery_2.json'
AMEND_R3 = RUN / 'stage_c_recovery_3.json'

R2_SHA = '87d191086be70e09498374f88746f2af52ba360efa255d79b8812653af231ab4'
R3_SHA = '88fe79362d8c91c7e5653591f639bc0a26d7a6e062577da678f31a0d7db574a3'
R0_SHA = '078766ecc142734d22114e077756de3b8f7b4ad9ba758e16b685081557462fee'
AMEND_R2_SHA = 'be6a2b689bb73303278c63c84062f1709555e7fd5d28eed206411b50f69bde9e'
AUDIT_SHA = '2b9074e9165572c4212235382c8bfb6df02c781b36d047454e128c8cd84926b2'
SIM_STAGE_SHA = 'f6803bdf932334bcaea9e4493a2a3e0536c7c1df685894a532f1e7a786657a56'
MANIFEST_SHA = '7fa51d3ef2b29b7dbdd9f3aeaadbd4a0f48165cb1ff3c410ceb6cc665192c9d3'
SPLIT_SHA = 'a801149f918377472bcd3579db328a4a2b7d4e05af8841f41e3eed1a8a4a2d4b'

FROZEN_SHA = {
    'mask_battery_16.json': 'f16f9fbda534cd4f9f8e04998bdf4f1242a8b1340255664a8c41d612f276cf01',
    'masks16.npz': '01a2c973f6f9b419ab0a2797b2f3f648544f85fe4aab54c5e656b3c54a5e6de9',
    'symmetry16.json': 'eeb58849ba277db9cd540cbaab13978e3f301e6c7f179b1b7303aacf043f6a1c',
    'oed16.csv': '39cebb72f4cec687224cbfe3afd10204c988305120440988798edebbbd3653d6',
    'oed_prior_spec.json': '3ddce10dac1fd44770a12fd21a78d565ce60b19bcb9db046cbdb9a74a3bb2999',
}


def hard(condition, reason):
    if not condition:
        raise RuntimeError('HARD_STOP: ' + str(reason))


def digest(path):
    hard(path.is_file(), 'Required file missing: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_sha(path, expected):
    actual = digest(path)
    hard(actual == expected,
         f'SHA256 mismatch: {path} expected={expected} actual={actual}')
    return actual


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def expected_amendment_fields():
    return {
        'status': 'RECOVERY_LOCKED_R3',
        'reason': 'Correct redundant U transpose in sample-first MATLAB v7.3 HDF5',
        'previous_script_sha256': R2_SHA,
        'patched_script_sha256': R3_SHA,
        'previous_amendment_sha256': AMEND_R2_SHA,
        'frozen_output_sha256': FROZEN_SHA,
        'upstream_audit_stage_sha256': AUDIT_SHA,
        'upstream_simulation_stage_sha256': SIM_STAGE_SHA,
        'sim_manifest_sha256': MANIFEST_SHA,
        'sim_split_sha256': SPLIT_SHA,
        'r2_backup': '03_scripts/20c_x1_masks_oed_R2_backup.py',
        'r2_backup_sha256': R2_SHA,
        'no_oed_recomputation': True,
        'no_simulation_or_real_data_modified': True,
    }


def verify_existing_amendment():
    hard(AMEND_R3.is_file(), 'R3 amendment missing')
    rec = read_json(AMEND_R3)
    for key, value in expected_amendment_fields().items():
        hard(rec.get(key) == value, 'R3 amendment mismatch: ' + key)
    return digest(AMEND_R3)


def parse_manifest_and_check_chunks():
    with (SIM / 'manifest.csv').open('r', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    hard(len(rows) == 52, 'Manifest must contain exactly 52 chunks')
    for i, row in enumerate(rows):
        name = f'chunk_{i:03d}.mat'
        hard(row.get('file') == name and int(row.get('n_samples', '0')) == 1000,
             f'Unexpected manifest row {i}')
        stored_sha = row.get('sha256', '')
        hard(len(stored_sha) == 64, 'Missing chunk SHA256: ' + name)
        check_sha(SIM / name, stored_sha)
        if (i + 1) % 10 == 0 or i == 51:
            print(f'X1_R3_CHUNK_SHA_PASS={i+1}/52', flush=True)


def preflight():
    hard(Path(__file__).resolve() == SCRIPT_DIR / 'x1_C_R3_install.py',
         'Installer must be placed in the designated 03_scripts directory')
    hard(SCRIPT_DIR.is_dir() and RUN.is_dir() and SIM.is_dir() and REPORT_DIR.is_dir(),
         'Repository structure incomplete')
    hard(not (RUN / 'provenance.json').exists(),
         'Completed provenance already exists: refuse to restart')
    for path in (REPORT_DIR / 'X1_16EL_PREP.md',
                 REPORT_DIR / 'X1_FINAL_EXECUTOR_REPORT.md',
                 *(RUN / name for name in (
                     'dataset_qa.csv', 'real_norm_qa.csv',
                     'mask_family_k_counts.csv'))):
        hard(not path.exists(), 'Uncommitted R3 output already exists: ' + str(path))

    check_sha(R3_CANDIDATE, R3_SHA)
    check_sha(R0_BACKUP, R0_SHA)
    current = digest(R2_SOURCE)
    hard(current in (R2_SHA, R3_SHA),
         'Current evaluator is neither locked R2 nor verified R3')
    if R2_BACKUP.exists():
        check_sha(R2_BACKUP, R2_SHA)
    if current == R3_SHA:
        hard(R2_BACKUP.is_file(), 'Installed R3 without R2 source backup')
        print('X1_R3_ALREADY_INSTALLED=TRUE', flush=True)

    check_sha(AMEND_R2, AMEND_R2_SHA)
    rec2 = read_json(AMEND_R2)
    hard(rec2.get('status') == 'RECOVERY_LOCKED' and
         rec2.get('previous_script_sha256') == R0_SHA and
         rec2.get('patched_script_sha256') == R2_SHA and
         rec2.get('frozen_output_sha256') == FROZEN_SHA,
         'Existing R2 recovery lock invalid')
    for name, expected in FROZEN_SHA.items():
        check_sha(RUN / name, expected)
        print(f'X1_R3_FROZEN_SHA_PASS={name}', flush=True)

    check_sha(RUN / 'audit_stage.json', AUDIT_SHA)
    check_sha(RUN / 'simulation_stage.json', SIM_STAGE_SHA)
    check_sha(SIM / 'manifest.csv', MANIFEST_SHA)
    check_sha(SIM / 'split.csv', SPLIT_SHA)
    audit, sim_stage = read_json(RUN / 'audit_stage.json'), read_json(RUN / 'simulation_stage.json')
    hard(audit.get('status') == 'AUDIT_COMPLETE' and
         sim_stage.get('status') == 'SIM_COMPLETE' and
         sim_stage.get('n_chunks') == 52 and
         sim_stage.get('n_measurements') == 208,
         'Upstream stage metadata invalid')
    hard(sim_stage.get('manifest_sha256') == MANIFEST_SHA and
         sim_stage.get('split_sha256') == SPLIT_SHA,
         'Stage B manifest or split reference mismatch')
    hard(rec2.get('upstream_audit_stage_sha256') == AUDIT_SHA and
         rec2.get('upstream_simulation_stage_sha256') == SIM_STAGE_SHA and
         rec2.get('sim_manifest_sha256') == MANIFEST_SHA and
         rec2.get('all_52_chunk_sha256_verified') is True,
         'Prior recovery attestation inconsistent')
    parse_manifest_and_check_chunks()

    if AMEND_R3.exists():
        amendment_digest = verify_existing_amendment()
        hard(R2_BACKUP.is_file(), 'R3 amendment exists without R2 backup')
        print('X1_R3_EXISTING_AMENDMENT_SHA256=' + amendment_digest, flush=True)
    else:
        hard(current == R2_SHA,
             'R3 installed without amendment; manual inspection required')
    print('X1_R3_PREFLIGHT_PASS', flush=True)
    return current


def exclusive_write(path, payload):
    """Create a brand-new backup/amendment; never overwrite an existing file."""
    hard(path.parent.is_dir(), 'Output parent directory missing: ' + str(path))
    with path.open('xb') as file:
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())


def replace_source_atomically(source_bytes):
    """Replace only the evaluator, after an independent full backup and lock."""
    hard(digest(R2_SOURCE) == R2_SHA, 'R2 evaluator changed before replacement')
    fd, tmp_name = tempfile.mkstemp(prefix='.20c_x1_R3_', suffix='.pending', dir=SCRIPT_DIR)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as file:
            file.write(source_bytes)
            file.flush()
            os.fsync(file.fileno())
        check_sha(tmp, R3_SHA)
        check_sha(R2_BACKUP, R2_SHA)
        verify_existing_amendment()
        hard(digest(R2_SOURCE) == R2_SHA,
             'Evaluator changed during guarded replacement')
        os.replace(tmp, R2_SOURCE)
    finally:
        if tmp.exists():
            tmp.unlink()
    check_sha(R2_SOURCE, R3_SHA)


def install(current):
    if current == R3_SHA:
        verify_existing_amendment()
        check_sha(R2_BACKUP, R2_SHA)
        print('X1_R3_INSTALL=ALREADY_COMPLETE', flush=True)
        return

    r2_bytes = R2_SOURCE.read_bytes()
    hard(hashlib.sha256(r2_bytes).hexdigest() == R2_SHA,
         'R2 source changed after preflight')
    if not R2_BACKUP.exists():
        exclusive_write(R2_BACKUP, r2_bytes)
    check_sha(R2_BACKUP, R2_SHA)
    print('X1_R3_R2_BACKUP_SHA256=' + R2_SHA, flush=True)

    if not AMEND_R3.exists():
        amendment = {
            **expected_amendment_fields(),
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'preflight': '52/52 chunk SHA256 PASS; upstream and five frozen hashes PASS',
            'stage': 'X1-C QA recovery only; no X2 authorization',
        }
        payload = (json.dumps(amendment, indent=2, ensure_ascii=False,
                              allow_nan=False) + '\n').encode('utf-8')
        exclusive_write(AMEND_R3, payload)
    amendment_sha = verify_existing_amendment()
    print('X1_R3_AMENDMENT_SHA256=' + amendment_sha, flush=True)

    candidate_bytes = R3_CANDIDATE.read_bytes()
    hard(hashlib.sha256(candidate_bytes).hexdigest() == R3_SHA,
         'R3 candidate changed after preflight')
    replace_source_atomically(candidate_bytes)
    print('X1_R3_INSTALLED_SOURCE_SHA256=' + R3_SHA, flush=True)
    print('X1_R3_INSTALL=PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    exclusive = parser.add_mutually_exclusive_group(required=True)
    exclusive.add_argument('--preflight', action='store_true',
                           help='Read-only verification, including all 52 chunk SHA256')
    exclusive.add_argument('--install', action='store_true',
                           help='Verify, backup R2, lock R3 amendment, install R3')
    args = parser.parse_args()
    current = preflight()
    if args.install:
        install(current)


if __name__ == '__main__':
    main()
