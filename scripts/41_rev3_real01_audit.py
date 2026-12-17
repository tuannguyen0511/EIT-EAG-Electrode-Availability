#!/usr/bin/env python3
"""REV3-E: read-only audit of 16-electrode REAL01 (01..22) and REAL02 (01..79).

No training, GT use, scoring, sealed EvaluationData, or access to REAL01 23..35.
The only output is 04_runs/EAG_REV3_E_real01_audit, plus the required
RUN_REGISTRY.md append. Source X1/X2 helpers are copied, not imported.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import re
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
X1 = ROOT / '04_runs/EAG_X1'
N = 208
SCRIPT = Path(__file__).resolve()
RUN_NAME = 'EAG_REV3_E_real01_audit'
OUT = ROOT / '04_runs' / RUN_NAME
EXPECTED_X1_PROVENANCE = '6d6715a607fa8d264f8216dcf9d408184c7c5258c6e05dce8141801ebbe844e8'
ANALYSIS_TYPE = 'post hoc (REV3), no model selection on sealed data'
D_REV3 = ('D-REV3: Tuan 2026-12-02 requests seeds 43 and 44 for the post hoc '
          'models (GA, GACA, LC, PA) and seeds 42-44 for the new arms NM and '
          'AMP; overrides Rule 14 for REV3 only.')


def hard(cond, why):
    if not bool(cond):
        raise RuntimeError('REV3_E_HARD_STOP ' + str(why))


# Adapted directly from 21_x2_common.py; identical access restrictions.
def safe(relative):
    p = Path(relative)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Out-of-project input: ' + str(p))
    hard(not any('evaluationdata' in s.lower() for s in p.parts),
         'Forbidden EvaluationData input')
    if p.is_relative_to((ROOT / '01_data_real/REAL01_TBD').resolve()):
        sub = p.relative_to((ROOT / '01_data_real/REAL01_TBD').resolve()).parts
        for s in sub:
            if s.lower().endswith('.mat') and s[:2].isdigit():
                hard(int(s[:2]) <= 22, 'REAL01 case 23-35 prohibited')
            if s.startswith('case_') and len(s) >= 7 and s[5:7].isdigit():
                hard(int(s[5:7]) <= 22, 'REAL01 GT case 23-35 prohibited')
    return p


def sha(p):
    h = hashlib.sha256()
    with safe(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def provenance_input_index(provenance):
    """Copied from 21_x2_common.py, except error helper prefix."""
    raw = provenance.get('input_sha256')
    hard(isinstance(raw, dict), 'X1 provenance input_sha256 must be an object')
    indexed = {}
    for original, digest in raw.items():
        hard(isinstance(original, str) and isinstance(digest, str),
             'Invalid X1 input provenance record')
        rel = original.replace('\\', '/')
        parts = rel.split('/')
        hard(bool(parts) and all(s not in ('', '.', '..') for s in parts)
             and ':' not in parts[0], f'Invalid X1 relative provenance key: {original}')
        hard(rel not in indexed,
             f'Ambiguous normalized X1 provenance key: {rel}')
        hard(len(digest) == 64 and all(ch in '0123456789abcdef' for ch in digest),
             f'Invalid SHA256 in X1 provenance: {original}')
        indexed[rel] = digest
    hard(len(indexed) == len(raw), 'X1 provenance key collision')
    return indexed


def read_protocol():
    # Copied verbatim from 21_x2_common.py (apart from spacing).
    with h5py.File(safe(X1 / 'protocol16.mat'), 'r') as f:
        for name in ('inj_pairs', 'meas_pairs'):
            hard(name in f, f'Missing {name}; keys={list(f.keys())}')
        inj = np.asarray(f['inj_pairs']).T.astype(int)
        meas = np.asarray(f['meas_pairs']).transpose(2, 1, 0).astype(int)
    hard(inj.shape == (16, 2) and meas.shape == (16, 13, 2), 'Protocol mismatch')
    hard(np.all((inj >= 1) & (inj <= 16)) and np.all((meas >= 1) & (meas <= 16)),
         'Protocol electrodes out of range')
    return inj, meas


# This function is copied verbatim from 21_x2_common.py except hard()/safe()
# being local functions; it MUST NOT decode REAL01 table columns 23..35.
def mat5_first_22_columns(path):
    """Read the permitted 208x22 prefix of one MAT v5 numeric matrix.

    Supports uncompressed miMATRIX and zlib miCOMPRESSED, and never
    materializes bytes encoding columns 23..35 (even when compressed).
    """
    path=safe(path)
    with path.open('rb') as fh:
        header=fh.read(128)
        hard(len(header)==128 and header[126:128]==b'IM', 'Expected little-endian MAT5')
        raw=fh.read(8)
        hard(len(raw)==8,'MAT5 top tag absent')
        top,n=struct.unpack('<II',raw)
        hard(top in (14,15), f'Unknown MAT5 top tag {top}')
        if top==14:
            start=fh.tell()
            def getprefix(want):
                hard(want<=n,'Selective access exceeds matrix element')
                fh.seek(start);return fh.read(want)
        else:
            compressed_start=fh.tell()
            def getprefix(want):
                fh.seek(compressed_start)
                d=zlib.decompressobj();out=bytearray();processed=0;remaining=b''
                while len(out)<want:
                    if not remaining:
                        count=min(256,n-processed)
                        hard(count>0,'Truncated MAT5 compressed data')
                        remaining=fh.read(count);hard(len(remaining)==count,'MAT5 compressed short read')
                        processed+=count
                    value=d.decompress(remaining,want-len(out))
                    out.extend(value);remaining=d.unconsumed_tail
                    hard(not d.eof or len(out)>=want,'MAT5 output ends before permitted prefix')
                return bytes(out)
        prefix=getprefix(1024)
        pos=0
        if top==15:
            ty,size=struct.unpack_from('<II',prefix,0)
            hard(ty==14,'Compressed container lacks miMATRIX')
            pos=8
        def tag_at(at):
            word=struct.unpack_from('<I',prefix,at)[0]
            if word>>16:
                typ=word&0xffff;sz=word>>16;dat=at+4;nextpos=at+8
            else:
                typ=word;sz=struct.unpack_from('<I',prefix,at+4)[0]
                dat=at+8;nextpos=at+8+((sz+7)//8)*8
            return typ,sz,dat,nextpos
        typ,sz,dat,pos=tag_at(pos);hard(typ==6,'Array flags must be miUINT32')
        typ,sz,dat,pos=tag_at(pos);hard(typ==5 and sz==8,'Expected 2D MAT5 dimensions')
        dims=struct.unpack_from('<ii',prefix,dat)
        hard(dims==(208,35),f'Forbidden/unexpected MAT5 table dimensions {dims}')
        typ,sz,dat,pos=tag_at(pos)
        hard(typ in (1,2),'MAT5 variable name type invalid')
        name=prefix[dat:dat+sz].decode('ascii')
        hard(name=='V_diff_Practical_208',f'Unexpected table variable {name}')
        typ,sz,dat,pos=tag_at(pos)
        hard(typ==9 and sz==208*35*8,'Expected MAT5 double precision real matrix')
        prefix_22=getprefix(dat+208*22*8)
        values=np.frombuffer(prefix_22[dat:dat+208*22*8],dtype='<f8').reshape((208,22),order='F').copy()
        hard(np.isfinite(values).all(),'Nonfinite REAL01 permitted voltage table columns')
        return values


def expected_inputs():
    files = [
        '04_runs/EAG_X1/provenance.json',
        '04_runs/EAG_X1/protocol16.mat',
        '01_data_real/REAL01_TBD/V_diff_Practical_208.mat',
    ]
    files += [f'01_data_real/REAL01_TBD/{i:02d}.mat' for i in range(1, 23)]
    files += [f'01_data_real/REAL02_Deng_79/eit_real_{i:02d}.mat'
              for i in range(1, 80)]
    files += ['00_docs/handoff_REV3/attach_E/21_x2_common.py',
              '00_docs/handoff_REV3/attach_E/21c_x2_evaluate_s42.py',
              '00_docs/handoff_REV3/00_PROMPT_REV3_E_real01_audit.md',
              '00_docs/handoff_REV3/00_COMMON_RULES.md']
    return files


def verify_inputs():
    hard(SCRIPT.name == '41_rev3_real01_audit.py' and
         SCRIPT.parent == (ROOT / '03_scripts').resolve(), 'Incorrect script installation path')
    hard(sha('04_runs/EAG_X1/provenance.json') == EXPECTED_X1_PROVENANCE,
         'Frozen X1 provenance SHA mismatch')
    prov = json.loads(safe('04_runs/EAG_X1/provenance.json').read_text('utf-8'))
    index = provenance_input_index(prov)
    outputs = prov.get('output_sha256', {})
    digest = {}
    for rel in expected_inputs():
        hard(safe(rel).is_file(), 'Missing input ' + rel)
        observed = sha(rel)
        if rel.startswith('01_data_real/'):
            expected = index.get(rel)
            hard(expected is not None, 'REAL input absent from frozen X1 manifest: ' + rel)
            hard(observed == expected, 'REAL input SHA mismatch: ' + rel)
        if rel == '04_runs/EAG_X1/protocol16.mat':
            expected = outputs.get('protocol16.mat', index.get(rel))
            hard(expected is not None and observed == expected,
                 'Frozen X1 protocol16.mat SHA mismatch')
        digest[rel] = observed
    # No access to EvaluationData or REAL01 cases 23-35.
    print(f'REV3_E_INPUT_SHA256_PASS files={len(digest)} real01=22 real02=79 '
          'real01_forbidden_access=False sealed_access=False', flush=True)
    return digest


def describe_h5(path, dataset, case, rel):
    """Enumerate every HDF5 field by metadata; load only protocol/voltage fields."""
    entries = []
    candidates = {}
    textvalues = {}
    voltages = {}
    with h5py.File(safe(path), 'r') as f:
        def visit(name, node):
            if name.startswith('#refs#/') or name == '#refs#':
                return  # MATLAB internal object store, not a top-level data field
            if isinstance(node, h5py.Dataset):
                entries.append(dict(dataset=dataset, case=case, file=rel,
                    field=name, shape=json.dumps(list(node.shape)),
                    dtype=str(node.dtype), mat_format='HDF5', matlab_class=decode_attr(node.attrs.get('MATLAB_class'))))
                if candidate_name(name) and node.size <= 16 * 4096 and node.dtype.kind in 'ifu':
                    candidates[name] = np.asarray(node)
                label = name.rsplit('/', 1)[-1]
                if is_voltage_name(label) and node.size <= 8192 and node.dtype.kind in 'ifu':
                    if label in ('vh', 'v_diff_clean'):
                        hard(node.size == N, f'Unexpected REAL01 voltage length {rel}:{name}={node.shape}')
                    a = np.asarray(node, np.float64)
                    voltages[name] = a.reshape(-1) if label in ('vh', 'v_diff_clean', 'vi', 'vi_clean', 'vh_clean') else a

                if text_name(name) and node.size <= 4096 and node.dtype.kind in 'SUiu':
                    value = text_decode(np.asarray(node))
                    if value: textvalues[name] = value
            else:
                entries.append(dict(dataset=dataset, case=case, file=rel,
                    field=name, shape='group', dtype='group', mat_format='HDF5', matlab_class='struct'))
        f.visititems(visit)
        # Fail rather than quietly proceed without required REAL01 X2 voltages.
        hard('vh' in f and 'v_diff_clean' in f, f'REAL01 fields absent {rel}')
        hard('vh' in voltages and 'v_diff_clean' in voltages, f'REAL01 voltage parse failed {rel}')
    return entries, candidates, textvalues, voltages


def decode_attr(value):
    if value is None: return ''
    if isinstance(value, bytes): return value.decode('utf-8', errors='replace')
    return str(value)


def text_decode(value):
    a = np.asarray(value)
    if a.dtype.kind == 'U': return ''.join(a.reshape(-1).tolist()).strip()
    if a.dtype.kind == 'S': return ''.join(x.decode('utf-8', errors='replace') for x in a.reshape(-1)).strip()
    if a.dtype.kind in 'iu' and a.size <= 4096:
        ints = a.reshape(-1).astype(int)
        if len(ints) and np.all((ints >= 0) & (ints < 65536)):
            return ''.join(chr(x) for x in ints if x).strip()
    return ''


def candidate_name(name):
    return bool(re.search(r'inj|stim|current|electrod|source|sink|meas.?pair|pattern|order',
                          name.lower()))


def text_name(name):
    return bool(re.search(r'protocol|voltage_order|pattern_order|inj_order|stim_order',
                          name.lower()))


def is_voltage_name(name):
    lower = name.lower()
    return bool(re.search(r'(^v(?:h|i|_))|(^|_)v($|_)|volt|(^u(?:$|_))|meas_data|meas_vector', lower))


def aligned_voltage_fields(pairs, voltages):
    """Return candidate voltage fields with 15-pattern alignment, not proof of provenance."""
    if len(pairs) != 15:
        return []
    fields = []
    for name, v in voltages.items():
        a = np.asarray(v)
        if a.size and (15 in a.shape or (a.ndim <= 2 and a.size % 15 == 0)) and a.size != N:
            fields.append(name)
    return sorted(set(fields))


def describe_mat5(path, dataset, case, rel):
    """MAT v5 field table includes every top-level field with exact NumPy dtype."""
    # read per file, discard before opening the next one (REAL02 only).
    data = loadmat(safe(path), struct_as_record=True, squeeze_me=False)
    entries = []
    candidates = {}
    texts = {}
    voltages = {}
    for name, value in data.items():
        if name.startswith('__'): continue
        a = np.asarray(value)
        entries.append(dict(dataset=dataset, case=case, file=rel,
            field=name, shape=json.dumps(list(a.shape)), dtype=str(a.dtype),
            mat_format='MAT5', matlab_class=''))
        if candidate_name(name) and a.size <= 16 * 4096 and a.dtype.kind in 'iuf':
            candidates[name] = a
        if text_name(name):
            t = text_decode(a)
            if t: texts[name] = t
        if is_voltage_name(name) and a.size <= 8192 and a.dtype.kind in 'iuf':
            v = a.astype(np.float64)
            voltages[name] = v.reshape(-1) if name in ('vh', 'v_diff_clean', 'vi', 'vi_clean', 'vh_clean') else v

    hard('vi_clean' in voltages and 'vh_clean' in voltages,
         'REAL02 missing expected 208-channel voltages: ' + rel)
    return entries, candidates, texts, voltages


def valid_pairs(a):
    """Check explicit ordered source/sink index table, not geometry vertices."""
    v = np.asarray(a)
    if v.ndim != 2: return None
    if v.shape[1] == 2 and 2 <= v.shape[0] <= 4096: p = v
    elif v.shape[0] == 2 and 2 <= v.shape[1] <= 4096: p = v.T
    else: return None
    if not np.all(np.isfinite(p)) or not np.allclose(p, np.rint(p), rtol=0, atol=1e-10): return None
    p = np.rint(p).astype(int)
    if not (np.all((p >= 1) & (p <= 16)) and np.all(p[:, 0] != p[:, 1])): return None
    return p


def pairs_from_signed_matrix(a):
    """Recognize injection current matrices; refuse ambiguous axis orientation."""
    v = np.asarray(a)
    if v.ndim != 2 or 16 not in v.shape or not np.issubdtype(v.dtype, np.number): return None
    options = []
    for w in (v, v.T):
        if w.shape[0] != 16: continue
        pairs = []
        for col in w.T:
            if not np.isfinite(col).all(): break
            threshold = max(float(np.max(np.abs(col))) * 1e-8, 1e-12)
            pos = np.flatnonzero(col > threshold)
            neg = np.flatnonzero(col < -threshold)
            if len(pos) != 1 or len(neg) != 1: break
            if np.count_nonzero(np.abs(col) > threshold) != 2: break
            pairs.append((int(pos[0] + 1), int(neg[0] + 1)))
        else:
            options.append(np.asarray(pairs, dtype=int))
    if len(options) == 1: return options[0]
    if len(options) == 2 and np.array_equal(options[0], options[1]): return options[0]
    return None


def interpret_candidates(dataset, case, rel, arrays):
    rows = []
    found = []
    for field, value in arrays.items():
        arr = np.asarray(value)
        name = field.lower()
        pairs = None
        kind = 'metadata_only'
        if re.search(r'inj.?pair|stim.?pair|source.?sink|drive.?pair|current.?pair', name):
            pairs = valid_pairs(arr)
            if pairs is not None: kind = 'ordered_pairs_source_sink_assumed'
        if pairs is None and re.search(r'inj|stim|current.?pattern|drive.?pattern', name):
            pairs = pairs_from_signed_matrix(arr)
            if pairs is not None: kind = 'signed_current_matrix'
        if pairs is not None:
            # Confirm at least 2 unique electrode pairs and no duplicate stim index.
            hard(len(set(map(tuple, pairs.tolist()))) == len(pairs),
                 f'Duplicate protocol injection pairs in {rel}:{field}')
            sources = set(int(x) for x in pairs[:, 0] if int(x) != 1)
            sink1 = sorted({int(src) for src, sink in pairs if int(sink) == 1})
            # 15 distinct source electrodes against one common sink is required.
            complete = len(sink1) == 15 and set(sink1) == set(range(2, 17))
            found.append({'field': field, 'kind': kind, 'pairs': pairs.tolist(),
                          'sink1_count': len(sink1), 'common_sink1_complete': complete})
            rows.append(dict(dataset=dataset, case=case, file=rel, field=field,
                detection=kind, shape=json.dumps(list(arr.shape)),
                n_injections=len(pairs), sink1_count=len(sink1),
                common_sink1_complete=complete, injection_pairs=json.dumps(pairs.tolist())))
        else:
            rows.append(dict(dataset=dataset, case=case, file=rel, field=field,
                detection=kind, shape=json.dumps(list(arr.shape)), n_injections='',
                sink1_count='', common_sink1_complete='', injection_pairs=''))
    return rows, found


def check_real01(voltages, table_col, case):
    diff = voltages['v_diff_clean']
    vh = voltages['vh']
    hard(diff.shape == vh.shape == (N,) and np.isfinite(diff).all() and np.isfinite(vh).all(),
         f'REAL01 {case} voltage invalid')
    rel = float(np.linalg.norm(diff - table_col) / max(np.linalg.norm(table_col), 1e-30))
    hard(rel <= 1e-6, f'REAL01 {case} V_diff table mismatch rel={rel:.9g}')
    result = dict(dataset='REAL01', case=case,
        voltage_relation='v_diff_clean equals permitted V_diff_Practical_208 column; vi=vh+v_diff_clean (X2 construction)',
        table_relative_error=rel, vi_minus_vh_relative_error='not separately stored')
    if 'vi' in voltages and np.asarray(voltages['vi']).size == N:
        err = np.linalg.norm(np.asarray(voltages['vi']).reshape(-1) - vh - diff) / max(np.linalg.norm(diff), 1e-30)
        result['vi_minus_vh_relative_error'] = float(err)
    return result


def check_real02(voltages, case):
    vi, vh = voltages['vi_clean'], voltages['vh_clean']
    hard(vi.shape == vh.shape == (N,) and np.isfinite(vi).all() and np.isfinite(vh).all(),
         f'REAL02 {case} voltage invalid')
    vdiff = vi - vh
    result = dict(dataset='REAL02', case=case,
        voltage_relation='vi_clean-vh_clean (208); no independent REAL01 table column for this dataset',
        table_relative_error='not_applicable', vi_minus_vh_relative_error='not_applicable')
    if 'v_diff_clean' in voltages:
        rel = float(np.linalg.norm(voltages['v_diff_clean'] - vdiff) / max(np.linalg.norm(vdiff), 1e-30))
        result['vi_minus_vh_relative_error'] = rel
        hard(rel <= 1e-5, f'REAL02 {case} v_diff inconsistent with vi-vh: {rel:.9g}')
    return result


def write_new(path, blob):
    hard(path.parent.is_dir() and not path.exists(), f'Output exists/missing dir: {path}')
    with path.open('xb') as f: f.write(blob)


def write_csv(path, rows):
    hard(bool(rows), f'CSV must not be empty: {path.name}')
    buffer = io.StringIO(newline='')
    w = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
    write_new(path, buffer.getvalue().encode('utf-8'))


def write_json(path, obj):
    write_new(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def ensure_rev3_directive():
    path = safe('RUN_REGISTRY.md')
    content = path.read_text('utf-8')
    hard('| RUN_NAME |' in content and '|---' in content,
         'Unexpected registry table format')
    if D_REV3 not in content:
        with path.open('a', encoding='utf-8', newline='\n') as f:
            f.write('\n' + D_REV3 + '\n')
        print('REV3_E_DREV3_DIRECTIVE_APPENDED', flush=True)
    else:
        print('REV3_E_DREV3_DIRECTIVE_PRESENT', flush=True)


def append_registry(start, script_sha):
    path = safe('RUN_REGISTRY.md')
    text = path.read_text('utf-8')
    hard('| RUN_NAME |' in text and '|---' in text, 'Unexpected registry table format')
    hard(f'| {RUN_NAME} |' not in text, 'Run already registered')
    # This append is the sole permitted operation outside 04_runs/<RUN_NAME>.
    hard(D_REV3 in text, 'Missing D-REV3 directive before run')
    row = (f'| {RUN_NAME} | REV3-E | 03_scripts/41_rev3_real01_audit.py@{script_sha} | '
           f'04_runs/EAG_X1/provenance.json@{EXPECTED_X1_PROVENANCE} | N/A (audit) | '
           f'04_runs/{RUN_NAME}/ | PASS | {start[:10]} |\n')
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(row)
    print(f'REV3_E_REGISTRY_PASS {RUN_NAME}', flush=True)


def audit_protocol(inj, meas):
    # X1/X2 read_protocol() is authoritative for evaluated 208-channel ordering.
    hard(inj.shape == (16, 2) and meas.shape == (16, 13, 2), '16EL protocol dimensions')
    hard(len({tuple(x) for x in inj.tolist()}) == 16, 'Duplicate X1 injections')
    hard(np.all(meas[:, :, 0] != meas[:, :, 1]), 'Invalid X1 measuring pair')
    hard(not np.any((meas == inj[:, None, :]).all(axis=2)), 'Unexpected same-direction measurement pair')
    sinks = sorted({int(src) for src, sink in inj if int(sink) == 1})
    return {'n_electrodes': 16, 'n_injections': 16, 'n_measurements_per_pattern': 13,
            'total_channels': N, 'injection_pairs': inj.tolist(),
            'sink1_count': len(sinks), 'common_sink1_complete': len(sinks) == 15,
            'voltage_order': 'injection-major: 16 x 13; no_meas_current; no_rotate_meas'}


def make_report(summary, fields, candidate_rows, voltage_rows, texts):
    pr = summary['x1_protocol']
    def filesum(name):
        s = summary['datasets'][name]
        return (f'| {name} | {s["cases"]} | {s["n_voltage_208_cases"]} | '
                f'{s["n_cases_with_explicit_injection_pairs"]} | '
                f'{s["n_complete_sink1_cases"]} | '
                f'{s["n_cases_with_dimcompatible_sink1_voltage"]} |')
    md = [
        '# REV3-E | 16-electrode second-protocol audit', '',
        '**Analysis:** Read-only. REAL01 cases 01–22 only; REAL02 cases 01–79.',
        '**No training, scoring, sealed EvaluationData, or prohibited REAL01 cases were accessed.**', '',
        '## Protocol comparison', '',
        '| Dataset | Cases audited | Cases with 208-channel voltage | Cases with explicit decoded injections | Cases with complete E2–E16 → E1 sink family | Cases with dimension-compatible candidate voltage |',
        '|---|---:|---:|---:|---:|---:|',
        filesum('REAL01'), filesum('REAL02'), '',
        '| Source | Electrode count | Injection patterns | Voltage measurements/pattern | Total channels | E1 sink-family patterns | Complete common-sink family |',
        '|---|---:|---:|---:|---:|---:|---|',
        f'| X1/X2 `protocol16.mat` | 16 | {pr["n_injections"]} | {pr["n_measurements_per_pattern"]} | {pr["total_channels"]} | {pr["sink1_count"]} | {pr["common_sink1_complete"]} |', '',
        'X1/X2 injection pairs (ordered source, sink): `' + ', '.join(f'E{a}→E{b}' for a, b in pr['injection_pairs']) + '`.',
        'The X1/X2 protocol stores `inj_pairs` (16×2) and `meas_pairs` (16×13×2). '
        'The voltage ordering is injection-major with 13 measurements for each of 16 injections.', '',
        '## Interpretation', '',
        summary['conclusion'], '',
        'A stored 208-element vector does **not**, by itself, prove an independent common-sink acquisition. '
        'A complete common-sink family requires 15 distinct source electrodes (E2–E16), '
        'each paired with sink E1 and an identifiable corresponding voltage channel mapping.', '',
        '## Voltage vectors', '',
        '- REAL01: each permitted `v_diff_clean` matches the corresponding first-22 column '
        'of `V_diff_Practical_208` (208 rows × 35 total columns). '
        'Only columns 1–22 were decoded. X2 constructs `vi = vh + v_diff_clean`.',
        '- REAL02: `vh_clean` and `vi_clean` contain 208 values. The difference is `vi_clean − vh_clean`. '
        'Any stored `v_diff_clean` is checked against that difference.', '',
        '## Stored protocol field metadata', '',
        'The machine-readable `fields.csv` contains **every enumerated field** with file, '
        'field name, stored shape, dtype and format for all 101 case files, plus X1 protocol and the table. '
        '`protocol_candidates.csv` records every identified current/measurement-pattern candidate '
        'and decoded injection pair when possible.', '',
    ]
    evidence = [(domain, row) for domain in ('REAL01', 'REAL02')
                for row in summary['datasets'][domain]['common_sink_evidence']]
    md += ['## Common-sink candidate fields', '']
    if evidence:
        md += ['| Dataset | Case | Injection pattern field | Detection basis | Dimension-compatible voltage field(s) | Voltage mapping independently verified |',
               '|---|---:|---|---|---|---|']
        for domain, row in evidence:
            voltage_names = ', '.join('`' + name + '` (' + str(row['candidate_channels'][name]) + ' values)'
                                      for name in row['candidate_voltage_fields']) or 'Not identified'
            md.append(f'| {domain} | {row["case"]:02d} | `{row["injection_field"]}` | '
                      f'{row["pair_decode_basis"]} | {voltage_names} | No |')
            md.append('  - Injection pairs: `' + ', '.join(
                f'E{a}→E{b}' for a, b in row['injection_pairs']) + '`.')
            for field in row['candidate_voltage_fields']:
                count = row['candidate_channels'][field]
                if count % 15 == 0:
                    md.append('  - `' + field + '`: ' + str(count) +
                              ' values, dimensionally compatible with 15 × ' + str(count // 15) +
                              ' measurements per injection; the acquisition mapping is unverified.')

    else:
        md.append('No complete E1 common-sink pattern family was identified in the audited case files.')
    md += ['', 'A matrix of ordered pairs without signed currents assumes the first column is the '
           'source and the second is the sink. Dimension-compatible voltage fields do not '
           'establish a current-to-voltage acquisition mapping.', '']
    patterns = {}
    for (dataset, field, value), count in sorted(texts.items()):
        patterns[(dataset, field, value)] = count
    if patterns:
        md += ['| Dataset | Text field | Recorded value | Case count |', '|---|---|---|---:|']
        for (domain, field, text), count in patterns.items():
            md.append(f'| {domain} | `{field}` | `{text.replace("|", "/")}` | {count} |')
    else:
        md += ['No text protocol descriptors were decoded from case files.']
    md += ['', '## Provenance and limitations', '',
           '- Frozen X1 provenance and all 101 real input hashes were verified before the audit.',
           '- X1/X2 protocol attribution follows `read_protocol()`, `real01_case()`, '
           '`real02_case()` and the selective MAT5 reader in the attached `21_x2_common.py`.',
           '- Named protocol metadata, matrix-derived injection pairs and individual voltage vectors '
           'are reported separately. Without direct current-pattern metadata, the acquisition '
           'protocol cannot be independently established from voltage dimensionality alone.',
           '- `fields.csv` is exhaustive for top-level MAT5 variables and visible HDF5 fields. '
           'Internal `#refs#` MATLAB HDF5 object storage is excluded.', '',
           f'- Field records: {len(fields)}. Candidate records: {len(candidate_rows)}. '
           f'Voltage comparisons: {len(voltage_rows)}.', '',
           '**Scientific status:** descriptive protocol audit, not a reconstruction test.', '']
    return '\n'.join(md)


def selftest():
    # Tests are memory-only. No project file or run directory is written.
    p = np.array([[2, 1], [3, 1], [4, 1]])
    hard(np.array_equal(valid_pairs(p), p), 'Pair table decode')
    current = np.zeros((16, 3))
    for j, src in enumerate((2, 3, 4)):
        current[src - 1, j] = 1
        current[0, j] = -1
    hard(np.array_equal(pairs_from_signed_matrix(current), p), 'Signed stim decode')
    signed_rows, detected = interpret_candidates('TEST', 1, 'TEST.mat', {'stim_pattern': current})
    hard(len(signed_rows) == len(detected) == 1 and detected[0]['sink1_count'] == 3 and
         not detected[0]['common_sink1_complete'], 'Partial sink must not be classified complete')
    full = np.array([[i, 1] for i in range(2, 17)])
    _, found = interpret_candidates('TEST', 1, 'TEST.mat', {'inj_pairs': full})
    hard(found[0]['common_sink1_complete'] and found[0]['sink1_count'] == 15,
         'Full common-sink classification')
    ad = np.array([[i, i % 16 + 1] for i in range(1, 17)])
    _, found_ad = interpret_candidates('TEST', 1, 'TEST.mat', {'inj_pairs': ad})
    hard(not found_ad[0]['common_sink1_complete'], 'AD false common-sink')
    try:
        safe('01_data_real/REAL01_TBD/23.mat')
    except RuntimeError as exc:
        hard('prohibited' in str(exc).lower(), 'REAL01 forbidden path guard')
    else:
        hard(False, 'REAL01 forbidden case unexpectedly accepted')
    table = np.arange(208 * 22, dtype=np.float64).reshape(208, 22)
    row = check_real01({'vh': np.ones(208), 'v_diff_clean': table[:, 0]}, table[:, 0], 1)
    hard(row['table_relative_error'] == 0, 'REAL01 voltage matching self-test')
    vi = np.arange(208, dtype=np.float64)
    row = check_real02({'vh_clean': vi, 'vi_clean': vi + 2.,
                        'v_diff_clean': np.full(208, 2.)}, 1)
    hard(row['vi_minus_vh_relative_error'] == 0, 'REAL02 difference matching self-test')
    with h5py.File('in_memory.mat', 'w', driver='core', backing_store=False) as mem:
        mem.create_dataset('vh', data=np.ones((208, 1)))
        mem.create_dataset('v_diff_clean', data=np.ones((208, 1)))
        hard(list(mem) == ['v_diff_clean', 'vh'], 'HDF5 metadata smoke test')
    print('REV3_E_SELF_TEST_PASS pairs=True signed_matrix=True common_sink_15=True '
          'adjacent_exclusion=True real01_22_only=True voltages=True '
          'no_files_written=True', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        selftest(); return
    hard(not (args.preflight and args.resume), '--preflight and --resume may not be combined')
    if OUT.exists():
        hard(args.resume, 'Run output exists; never overwrite; use --resume only for completed run')
        status = OUT / 'summary.json'
        provfile = OUT / 'provenance.json'
        hard(status.is_file() and provfile.is_file(),
             'Existing incomplete output: manual audit required, no overwrite')
        result = json.loads(status.read_text('utf-8'))
        provenance = json.loads(provfile.read_text('utf-8'))
        hard(provenance['status'] == 'REV3_E_PASS', 'Existing run not complete')
        hard(provenance['script_sha256'] == sha(SCRIPT), 'Resume script SHA mismatch')
        for name, expected in provenance['output_sha256'].items():
            hard(sha(OUT / name) == expected, 'Resume output mismatch: ' + name)
        print(f'REV3_E_RESUME_VERIFIED {RUN_NAME}', flush=True)
        print(f'=== REV3 SUMMARY {RUN_NAME} ===')
        print('REAL01_CASES=22 REAL02_CASES=79')
        print('COMMON_SINK1_CASES_REAL01=' + str(result['datasets']['REAL01']['n_complete_sink1_cases']))
        print('COMMON_SINK1_CASES_REAL02=' + str(result['datasets']['REAL02']['n_complete_sink1_cases']))
        print('REV3_E_PASS'); return
    start = datetime.now(timezone.utc).isoformat()
    digests = verify_inputs()
    inj, meas = read_protocol()
    x1 = audit_protocol(inj, meas)
    hard(x1['n_injections'] * x1['n_measurements_per_pattern'] == N,
         '208 = 16 x 13 identity invalid')
    if args.preflight:
        print('REV3_E_PREFLIGHT_PASS real01=22 real02=79 output_absent=True '
              'no_training=True no_scoring=True', flush=True)
        return
    tab = mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    fields = [dict(dataset='REAL01', case='1-22 only',
                   file='01_data_real/REAL01_TBD/V_diff_Practical_208.mat',
                   field='V_diff_Practical_208',
                   shape='[208,35]; only columns 1-22 read', dtype='float64',
                   mat_format='MAT5', matlab_class='double')]
    # Enumerate actual stored X1 fields and dtypes; do not assume their dtype.
    with h5py.File(safe('04_runs/EAG_X1/protocol16.mat'), 'r') as f:
        def add_x1(name, node):
            fields.append(dict(dataset='X1', case='', file='04_runs/EAG_X1/protocol16.mat',
                field=name, shape=json.dumps(list(node.shape)) if isinstance(node, h5py.Dataset) else 'group',
                dtype=str(node.dtype) if isinstance(node, h5py.Dataset) else 'group',
                mat_format='HDF5', matlab_class=decode_attr(node.attrs.get('MATLAB_class'))))
        f.visititems(add_x1)
    candidates = []
    volts = []
    text_counts = {}
    by_domain = {}
    for dataset, count in (('REAL01', 22), ('REAL02', 79)):
        explicit = 0
        complete = 0
        aligned = 0
        voltage_count = 0
        examples = []
        common_evidence = []
        for case in range(1, count + 1):
            rel = (f'01_data_real/REAL01_TBD/{case:02d}.mat' if dataset == 'REAL01'
                   else f'01_data_real/REAL02_Deng_79/eit_real_{case:02d}.mat')
            if dataset == 'REAL01':
                field_rows, arrays, txt, v = describe_h5(rel, dataset, case, rel)
                check = check_real01(v, tab[:, case-1], case)
            else:
                field_rows, arrays, txt, v = describe_mat5(rel, dataset, case, rel)
                check = check_real02(v, case)
            fields.extend(field_rows)
            row, found = interpret_candidates(dataset, case, rel, arrays)
            candidates.extend(row)
            for name, content in txt.items():
                key = dataset, name, content
                text_counts[key] = text_counts.get(key, 0) + 1
            volts.append(check)
            voltage_count += 1
            if found:
                explicit += 1
                for p in found:
                    if len(examples) < 12:
                        examples.append({'case': case, 'field': p['field'],
                            'kind': p['kind'], 'pairs': p['pairs']})
            if any(p['common_sink1_complete'] for p in found):
                complete += 1
                possible_fields = sorted(set(field for p in found
                    if p['common_sink1_complete']
                    for field in aligned_voltage_fields(p['pairs'], v)))
                if possible_fields:
                    aligned += 1
                for p in found:
                    if p['common_sink1_complete']:
                        common_evidence.append({'case': case, 'injection_field': p['field'],
                            'injection_pairs': p['pairs'],
                            'pair_decode_basis': p['kind'],
                            'candidate_voltage_fields': possible_fields,
                            'candidate_channels': {field: int(np.asarray(v[field]).size)
                                for field in possible_fields},
                            'current_voltage_mapping_verified': False})

            if case == 1 or case % 20 == 0 or case == count:
                print(f'REV3_E_AUDIT_PROGRESS dataset={dataset} cases={case}/{count}', flush=True)
        by_domain[dataset] = dict(cases=count, n_voltage_208_cases=voltage_count,
             n_cases_with_explicit_injection_pairs=explicit, n_complete_sink1_cases=complete,
             n_cases_with_dimcompatible_sink1_voltage=aligned, decoded_examples=examples,
             common_sink_evidence=common_evidence)
    # Conservative interpretation: not observing patterns is not proof that
    # another, unexamined raw acquisition never occurred.
    nfound = sum(v['n_complete_sink1_cases'] for v in by_domain.values())
    if nfound == 0:
        conclusion = ('No complete E2–E16 → E1 common-sink injection family was identified '
                      'in the audited REAL01/REAL02 case fields. The only explicitly '
                      'verified X1/X2 protocol is 16 adjacent current patterns × '
                      '13 adjacent voltage measurements (208 channels), not a common-sink protocol. '
                      'Therefore a second-protocol common-sink test is not supported '
                      'by the audited stored evidence. This does not exclude additional, '
                      'unprovided acquisition files.')
    else:
        conclusion = (f'{nfound} audited case file(s) contain a decoded complete E1 sink-family '
                      'pattern. See `protocol_candidates.csv` to identify the fields. '
                      'The existence of corresponding raw common-sink voltages must be '
                      'established from an explicit 15-pattern channel mapping; a dimension-compatible voltage '
                      'candidate is not sufficient to establish the mapping.')
    summary = {'status': 'REV3_E_PASS', 'analysis_type': ANALYSIS_TYPE,
               'x1_protocol': x1, 'datasets': by_domain,
               'n_field_rows': len(fields), 'n_candidate_rows': len(candidates),
               'n_voltage_checks': len(volts), 'conclusion': conclusion,
               'real01_cases_23_35_accessed': False, 'sealed_accessed': False,
               'training': False, 'scoring': False}
    report = make_report(summary, fields, candidates, volts, text_counts)
    # Append the mandated D-REV3 note before the first REV3 run.
    # All real inputs and numerical audit checks have passed at this point.
    ensure_rev3_directive()
    OUT.mkdir(exist_ok=False)
    write_csv(OUT / 'fields.csv', fields)
    if candidates:
        write_csv(OUT / 'protocol_candidates.csv', candidates)
    else:
        write_csv(OUT / 'protocol_candidates.csv', [dict(dataset='NONE', case='', file='',
            field='', detection='no_pattern_candidates', shape='', n_injections='',
            sink1_count='', common_sink1_complete='', injection_pairs='')])
    write_csv(OUT / 'voltage_consistency.csv', volts)
    write_json(OUT / 'summary.json', summary)
    write_new(OUT / 'protocol_audit.md', report.encode('utf-8'))
    end = datetime.now(timezone.utc).isoformat()
    provenance = {'status': 'REV3_E_PASS', 'analysis_type': ANALYSIS_TYPE,
        'run_name': RUN_NAME, 'start_utc': start, 'end_utc': end,
        'script_sha256': sha(SCRIPT), 'input_sha256': digests,
        'output_sha256': {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},
        'git_free': True, 'real01_cases_23_35_accessed': False,
        'sealed_accessed': False}
    write_json(OUT / 'provenance.json', provenance)
    append_registry(start, provenance['script_sha256'])
    print(f'=== REV3 SUMMARY {RUN_NAME} ===', flush=True)
    print('REAL01_CASES=22 REAL02_CASES=79', flush=True)
    print(f'X1_INJECTIONS={x1["n_injections"]} X1_MEAS_PER_INJECTION={x1["n_measurements_per_pattern"]} X1_CHANNELS={N}', flush=True)
    print(f'X1_COMMON_SINK_E1_COUNT={x1["sink1_count"]} FULL_COMMON_SINK={x1["common_sink1_complete"]}', flush=True)
    for dataset in ('REAL01','REAL02'):
        info = by_domain[dataset]
        print(f'{dataset}_EXPLICIT_PAIR_CASES={info["n_cases_with_explicit_injection_pairs"]} '
              f'COMMON_SINK1_CASES={info["n_complete_sink1_cases"]} '
              f'DIMCOMPAT_VOLTAGE_CASES={info["n_cases_with_dimcompatible_sink1_voltage"]}', flush=True)
    print(f'FIELD_RECORDS={len(fields)} VOLTAGE_CHECKS={len(volts)}', flush=True)
    print('REV3_E_PASS', flush=True)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        print(f'REV3_E_FAILED {exc}', file=sys.stderr, flush=True)
        raise
