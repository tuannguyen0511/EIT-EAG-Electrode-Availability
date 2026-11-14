#!/usr/bin/env python3
"""X1/A: read-only 16-electrode real-data audit. Does NOT read REAL01 23..35."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat, savemat, whosmat
import struct
import zlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '04_runs/EAG_X1'
REAL01 = ROOT / '01_data_real/REAL01_TBD'
REAL02 = ROOT / '01_data_real/REAL02_Deng_79'
SIM = ROOT / '02_data_sim/SIM_16EL_V1'
N = 208


def hard(cond, msg):
    if not cond:
        raise RuntimeError('HARD_STOP: ' + str(msg))


def allowed(p):
    p = Path(p).resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Path outside project: '+str(p))
    hard('evaluationdata' not in str(p).casefold(), 'Sealed file prohibited')
    if p.is_relative_to(REAL01.resolve()):
        for part in p.relative_to(REAL01.resolve()).parts:
            if part.lower().endswith('.mat') and part[:2].isdigit():
                hard(int(part[:2]) <= 22, 'REAL01 restricted case 23..35')
            if part.startswith('case_') and part[5:7].isdigit():
                hard(int(part[5:7]) <= 22, 'REAL01 restricted GT')
    return p


def sha256(p):
    h = hashlib.sha256()
    with allowed(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atom(path, data):
    path = Path(path)
    hard(path.parent.is_dir() and not path.exists(), 'Output occupied '+str(path))
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        hard(not path.exists(), 'Concurrent output '+str(path))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, x):
    atom(path, (json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8'))


def write_csv(path, rows, fields):
    o = io.StringIO(newline='')
    writer = csv.DictWriter(o, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atom(path, o.getvalue().encode('utf-8'))


def matstr(v):
    a = np.asarray(v)
    if a.dtype.kind in 'US':
        return ''.join(str(z) for z in a.ravel(order='F')).strip()
    if a.dtype == object and a.size == 1:
        return matstr(a.item())
    if a.dtype.kind in 'iu' and a.size > 1 and np.max(a) < 65536:
        return ''.join(chr(int(z)) for z in a.ravel(order='F') if int(z)).strip()
    return str(a.squeeze().item()) if a.size == 1 else str(a)


def mat_format(p):
    """Detect MATLAB v5/v7 versus v7.3 without reading sample values."""
    p = allowed(p)
    if h5py.is_hdf5(str(p)):
        return 'HDF5_v7.3'
    with p.open('rb') as f:
        signature = f.read(128)
    hard(signature.startswith(b'MATLAB 5.0 MAT-file'),
         'Unsupported/non-MAT file signature: ' + str(p))
    hard(signature[126:128] in (b'IM', b'MI'),
         'MAT-v5 endian indicator invalid: ' + str(p))
    return 'MAT_v5_v7'


def audit_h5(p):
    """Metadata only: supports both MATLAB v5/v7 and v7.3."""
    kind = mat_format(p)
    if kind == 'MAT_v5_v7':
        return [dict(name=name, shape=list(shape), dtype=str(dtype),
                     mat_format=kind)
                for name, shape, dtype in whosmat(allowed(p))]
    fields = []
    with h5py.File(allowed(p), 'r') as f:
        for name, item in f.items():
            if isinstance(item, h5py.Dataset):
                fields.append(dict(name=name, shape=list(item.shape),
                                   dtype=str(item.dtype), mat_format=kind))
            else:
                fields.append(dict(name=name, shape=None,
                                   dtype='HDF5_GROUP', mat_format=kind))
    return fields

def csv_mask(p):
    a = np.loadtxt(allowed(p), delimiter=',')
    hard(a.shape == (64,64) and np.isfinite(a).all() and np.isin(a, [0,1]).all(), 'Invalid GT: '+str(p))
    return np.asarray(a, dtype=np.uint8)


# MAT v5 numeric data type identifiers. Variables must be real, dense,
# numeric and column-major. Never materialize columns 23..35.
_MAT_NUMERIC = {
    1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2',
    5: 'i4', 6: 'u4', 7: 'f4', 9: 'f8',
    12: 'i8', 13: 'u8',
}


def _mat5_tag(stream, byteorder):
    """Return MATLAB element type, length and optional inline small payload."""
    raw = stream.read(8)
    hard(len(raw) == 8, 'Truncated MATLAB v5 element tag')
    dtype16, size16 = struct.unpack(byteorder + 'HH', raw[:4])
    if 1 <= size16 <= 4 and 1 <= dtype16 <= 18:
        return int(dtype16), int(size16), raw[4:4+size16]
    kind, length = struct.unpack(byteorder + 'II', raw)
    hard(1 <= kind <= 18 and length < (1 << 36),
         'Malformed MATLAB v5 element type/length')
    return int(kind), int(length), None


def _mat5_sub_element(stream, byteorder, max_bytes=4096):
    kind, length, inline = _mat5_tag(stream, byteorder)
    hard(length <= max_bytes, 'Unexpectedly large MATLAB v5 metadata')
    if inline is not None:
        return kind, inline
    content = stream.read(length)
    hard(len(content) == length, 'Truncated MATLAB metadata')
    padding = (-length) % 8
    if padding:
        hard(len(stream.read(padding)) == padding, 'MAT padding truncated')
    return kind, content


class _ZlibPrefix:
    """Incremental zlib decoder with bounded output, no trailing data array."""
    def __init__(self, raw, compressed_bytes):
        self.raw = raw
        self.bytes_left = compressed_bytes
        self.decoder = zlib.decompressobj()
        self.pending = b''

    def read(self, n):
        hard(n >= 0, 'Invalid MAT compressed read')
        output = bytearray()
        while len(output) < n:
            if not self.pending:
                hard(self.bytes_left > 0, 'Compressed MAT v5 stream truncated')
                chunk = self.raw.read(min(self.bytes_left, 4096))
                hard(bool(chunk), 'Compressed MAT v5 source truncated')
                self.bytes_left -= len(chunk)
                self.pending = chunk
            old_n = len(self.pending)
            part = self.decoder.decompress(self.pending, n-len(output))
            self.pending = self.decoder.unconsumed_tail
            output.extend(part)
            hard(bool(part) or len(self.pending) < old_n,
                 'Compressed MAT v5 decompression stalled')
        return bytes(output)


def _mat5_matrix_prefix(stream, byteorder, key):
    """Parse one miMATRIX and read only the first 22 of 35 columns."""
    kind, flags = _mat5_sub_element(stream, byteorder)
    hard(kind == 6 and len(flags) >= 8, 'MAT array flags invalid')
    flags_value = struct.unpack(byteorder + 'I', flags[:4])[0]
    hard(not (flags_value & 0x0800), 'Complex REAL01 voltages unsupported')
    hard((flags_value & 0xff) != 5, 'Sparse REAL01 voltages unsupported')
    kind, rawdims = _mat5_sub_element(stream, byteorder)
    hard(kind == 5 and len(rawdims) % 4 == 0, 'MAT dimensions invalid')
    dims = struct.unpack(byteorder + 'i' * (len(rawdims)//4), rawdims)
    kind, rawname = _mat5_sub_element(stream, byteorder)
    hard(kind in (1, 2, 16), 'MAT variable name encoding unsupported')
    name = rawname.decode('utf-8', errors='replace').strip('\x00')
    if name != key:
        return None
    hard(tuple(dims) == (208, 35),
         f'REAL01 MAT-v5 matrix must be (208,35), got {dims}')
    dtypekind, nbytes, inline = _mat5_tag(stream, byteorder)
    hard(inline is None and dtypekind in _MAT_NUMERIC,
         'REAL01 MAT-v5 real numeric array expected')
    code = _MAT_NUMERIC[dtypekind]
    numpy_dtype = np.dtype(code) if code.endswith('1') else np.dtype(byteorder + code)
    hard(nbytes == 208 * 35 * numpy_dtype.itemsize,
         'REAL01 MAT-v5 data byte count mismatch')
    requested_bytes = 208 * 22 * numpy_dtype.itemsize
    head = stream.read(requested_bytes)
    hard(len(head) == requested_bytes, 'REAL01 first 22 columns truncated')
    values = np.frombuffer(head, dtype=numpy_dtype)
    return values.reshape((208,22), order='F').astype(np.float64, copy=True)


def read_mat5_slice(p, key):
    """Select 22 columns at the byte-stream level; never load cases 23-35."""
    path = allowed(p)
    with path.open('rb') as f:
        header = f.read(128)
        hard(header.startswith(b'MATLAB 5.0 MAT-file'),
             'MAT-v5 signature invalid')
        bo = '<' if header[126:128] == b'IM' else '>'
        while True:
            marker = f.read(1)
            if not marker:
                break
            f.seek(-1, 1)
            element_start = f.tell()
            kind, nbytes, inline = _mat5_tag(f, bo)
            hard(inline is None and kind in (14,15),
                 'Unsupported top-level MATLAB v5 element')
            data_start = f.tell()
            if kind == 14:  # miMATRIX uncompressed
                result = _mat5_matrix_prefix(f, bo, key)
            else:  # miCOMPRESSED, inflate only required output prefix
                reader = _ZlibPrefix(f, nbytes)
                inner_kind, inner_length, inline2 = _mat5_tag(reader, bo)
                hard(inner_kind == 14 and inline2 is None,
                     'Compressed MAT record is not miMATRIX')
                result = _mat5_matrix_prefix(reader, bo, key)
            if result is not None:
                return result
            # Skip unrelated variables without loading their data.
            f.seek(data_start + nbytes + (((-nbytes) % 8) if kind == 14 else 0))
        raise RuntimeError('HARD_STOP: REAL01 variable missing: ' + key)


def read_h5_slice(p, key):
    kind = mat_format(p)
    if kind == 'MAT_v5_v7':
        a = read_mat5_slice(p, key)
    else:
        with h5py.File(allowed(p), 'r') as f:
            hard(key in f, 'Missing REAL01 matrix '+key)
            ds = f[key]
            hard(isinstance(ds, h5py.Dataset) and ds.ndim == 2,
                 'REAL01 matrix not 2D')
            if ds.shape == (208,35):
                a = np.asarray(ds[:, :22], np.float64)
            elif ds.shape == (35,208):
                a = np.asarray(ds[:22, :], np.float64).T
            else:
                raise RuntimeError('HARD_STOP: REAL01 matrix expected 208x35, got '+str(ds.shape))
    hard(a.shape == (208,22) and np.isfinite(a).all(),
         'REAL01 first-22 voltages invalid')
    return a

def inspect_real01(index, inputs):
    matrixpath = allowed(REAL01 / 'V_diff_Practical_208.mat')
    hard(matrixpath.is_file(), 'REAL01 voltage matrix missing')
    voltage = read_h5_slice(matrixpath, 'V_diff_Practical_208')
    inputs[str(matrixpath.relative_to(ROOT))] = sha256(matrixpath)
    metadata = []
    refs = []
    rows = []
    for case in range(1,23):
        mat = allowed(REAL01 / f'{case:02d}.mat')
        gtpath = allowed(REAL01 / '_debug_manual_gt' / f'case_{case:02d}' / 'gt_mask_64.csv')
        hard(mat.is_file() and gtpath.is_file(), f'REAL01 case {case} files missing')
        fields = audit_h5(mat)
        names = {f['name'] for f in fields}
        candidates = ('Uref','Uelref','vh','vh_clean','reference','background','V_ref')
        refname = next((f for f in candidates if f in names), 'none')
        gt = csv_mask(gtpath)
        rows.append(dict(case=case, voltage_source_field='V_diff_Practical_208[:,case]',
                         ref_field=refname, gt_path=str(gtpath.relative_to(ROOT)),
                         gt_object_pixels=int(gt.sum())))
        metadata.append(dict(case=case, fields=fields))
        refs.append(refname)
        inputs[str(mat.relative_to(ROOT))] = sha256(mat)
        inputs[str(gtpath.relative_to(ROOT))] = sha256(gtpath)
        print(f'X1_REAL01_AUDIT={case}/22 GT_PIX={int(gt.sum())} REF={refname}', flush=True)
    index.extend(rows)
    return voltage, metadata, refs


def inspect_real02(index, inputs):
    meta = allowed(REAL02 / 'case_metadata_compact.csv')
    hard(meta.is_file(), 'REAL02 compact metadata missing')
    inputs[str(meta.relative_to(ROOT))] = sha256(meta)
    rows = []
    for case in range(1,80):
        matpath = allowed(REAL02 / f'eit_real_{case:02d}.mat')
        hard(matpath.is_file(), f'REAL02 missing case {case}')
        names = ('vh_clean','vi_clean','v_diff_clean','gt_mask_64','x_img',
                 'object_material','material_group','I_real_mA','voltage_order','object_count')
        d = loadmat(matpath, variable_names=list(names))
        hard(all(k in d for k in names), f'REAL02 {case} missing fields {set(names)-set(d)}')
        vh, vi, diff = (np.asarray(d[k], dtype=np.float64).reshape(-1) for k in names[:3])
        hard(all(a.shape == (N,) and np.isfinite(a).all() for a in (vh,vi,diff)),
             f'REAL02 {case} voltage shape/nonfinite')
        err = float(np.linalg.norm(diff-(vi-vh))/max(np.linalg.norm(vi-vh),1e-12))
        hard(err <= 1e-5, f'REAL02 {case} diff mismatch rel={err}')
        gt = np.asarray(d['gt_mask_64'])
        hard(gt.shape == (64,64) and np.isfinite(gt).all() and np.isin(gt, [0,1]).all(),
             f'REAL02 {case} GT invalid')
        x = np.asarray(d['x_img'])
        hard(x.shape == (64,64) and np.isfinite(x).any(), f'REAL02 {case} x_img invalid')
        voltage_order = matstr(d['voltage_order'])
        hard('AD/AD 208' in voltage_order and 'no_meas_current' in voltage_order and
             'no_rotate_meas' in voltage_order, f'REAL02 {case} protocol mismatch {voltage_order}')
        material_group = matstr(d['material_group'])
        rows.append(dict(case=case, material_group=material_group,
                         object_count=int(np.asarray(d['object_count']).squeeze()),
                         gt_object_pixels=int(np.count_nonzero(gt)),
                         diff_relative_error=err))
        inputs[str(matpath.relative_to(ROOT))] = sha256(matpath)
        if case % 10 == 0 or case == 79:
            print(f'X1_REAL02_AUDIT={case}/79', flush=True)
    index.extend(rows)
    return rows


def main():
    hard(Path(__file__).resolve() == ROOT / '03_scripts/20a_x1_audit.py',
         'Script must be installed at its designated path')
    if OUT.exists():
        hard(OUT.is_dir() and not any(OUT.iterdir()),
             'X1 run directory contains output; never overwrite or restart')
        print('X1_EMPTY_INTERRUPTED_AUDIT_DIRECTORY_RECOVERED', flush=True)
    else:
        OUT.mkdir(parents=True, exist_ok=False)
    hard(not (ROOT/'05_reports/X1_16EL_PREP.md').exists(), 'X1 report already exists')
    hard(REAL01.is_dir() and REAL02.is_dir(), 'Real dataset directory missing')
    hard((ROOT/'05_reports').is_dir(), 'Reports directory missing')
    prereg = allowed(ROOT/'06_prereg/X_PLAN_16EL_V1.md')
    hard(prereg.is_file(), 'X1 preregistration missing')
    inputs = {str(prereg.relative_to(ROOT)): sha256(prereg),
              '03_scripts/20a_x1_audit.py': sha256(Path(__file__))}
    rows1, rows2 = [], []
    try:
        v, metadata, refs = inspect_real01(rows1, inputs)
        inspect_real02(rows2, inputs)
        write_csv(OUT/'real01_index.csv', rows1,
                  ['case','voltage_source_field','ref_field','gt_path','gt_object_pixels'])
        write_json(OUT/'real01_hdf5_inventory.json', metadata)
        write_csv(OUT/'real02_index.csv', rows2,
                  ['case','material_group','object_count','gt_object_pixels','diff_relative_error'])
        buf = io.BytesIO()
        savemat(buf, {'V_diff_22':v}, do_compression=True)
        atom(OUT/'real01_diff_22.mat', buf.getvalue())
        produced = ('real01_index.csv','real01_hdf5_inventory.json',
                    'real02_index.csv','real01_diff_22.mat')
        record = {'status':'AUDIT_COMPLETE','datetime_utc':datetime.now(timezone.utc).isoformat(),
                  'real01_cases':22,'real02_cases':79,'real01_references':refs,
                  'real01_non_sealed_only':True,'real01_cases_23_35_read':False,
                  'input_sha256':inputs,
                  'output_sha256':{s:sha256(OUT/s) for s in produced}}
        write_json(OUT/'audit_stage.json', record)
        print('X1_AUDIT_PASS', flush=True)
        print('X1_REAL01_CASES=22 X1_REAL02_CASES=79', flush=True)
        print('X1_AUDIT_SHA256='+sha256(OUT/'audit_stage.json'), flush=True)
    except BaseException as e:
        print('X1_AUDIT_HARD_STOP='+repr(e), flush=True)
        raise

if __name__ == '__main__':
    main()
