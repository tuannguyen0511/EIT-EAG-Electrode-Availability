from __future__ import annotations

"""Phase S V2 cache: SHA-verified, 10k-chunk resumable, atomic final arrays.

Authorised SIM_KTC32_V2 by S_PREREG_V1. No EvaluationData access.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "03_scripts/16a_s_cache_v2.py"
V2 = "02_data_sim/SIM_KTC32_V2"
V1 = "02_data_sim/SIM_KTC32_V1"
OUT = ROOT / "02_data_sim/SIM_KTC32_V2_cache"
MANIFEST = "04_runs/EAG_A2_SIM_V2_GEN/manifest_v2.csv"
MANIFEST_SHA = "5844570285c7ecd8a0cea7a1d5ca0270a58dda55396912688aa07c40d853f6d0"
PREREG = "06_prereg/S_PREREG_V1.md"
PREREG_SHA = "542f45256f25ba71cbd04e0cc8c014d1bbb35bc17d6f9bca38dfe993969c47f7"
ORIGINAL_CACHE_SCRIPT_SHA = "8bf8ed6aecda4d117ded9409d118be73efe3567df5911dd76ccc40eb09186f8c"
N_SAMPLES, CHUNK, CHANNELS, RES = 100000, 10000, 2356, 256


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def safe(rel):
    p = (ROOT / rel).resolve()
    hard(p.is_relative_to(ROOT.resolve()), "Outside repository: " + str(rel))
    hard(not any("evaluationdata" in s.lower() for s in p.parts),
         "Forbidden sealed path: " + str(rel))
    return p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json_exclusive(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def manifest_rows():
    p = safe(MANIFEST)
    hard(p.is_file() and sha256(p) == MANIFEST_SHA, "V2 manifest SHA mismatch")
    hard(sha256(safe(PREREG)) == PREREG_SHA, "S prereg SHA mismatch")
    rows = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        hard(reader.fieldnames == ["path", "size_bytes", "sha256"],
             "V2 manifest columns invalid")
        for i, r in enumerate(reader, 1):
            hard(i <= N_SAMPLES, "V2 manifest too long")
            rel = r["path"].replace("\\", "/")
            hard(rel == f"{V2}/sample_{i:06d}.mat",
                 f"V2 manifest id/order/path mismatch at {i}: {rel}")
            size = int(r["size_bytes"])
            digest = str(r["sha256"]).lower()
            hard(size > 0 and bool(re.fullmatch(r"[0-9a-f]{64}", digest)),
                 f"Invalid manifest size/SHA at id {i}")
            rows.append((rel, size, digest))
    hard(len(rows) == N_SAMPLES, "V2 manifest must contain 100000 entries")
    return rows


def v1_uref():
    path = safe(f"{V1}/sample_000001.mat")
    hard(path.is_file(), "V1 reference sample absent")
    d = loadmat(path, variable_names=("Uref",))
    hard("Uref" in d, "Missing V1 Uref")
    ref = np.asarray(d["Uref"])
    hard(ref.size == CHANNELS and ref.dtype == np.float64,
         "Unexpected V1 reference shape/dtype")
    ref = ref.reshape(-1)
    hard(np.isfinite(ref).all() and np.max(np.abs(ref)) > 0,
         "Nonfinite or zero V1 reference")
    return ref, sha256(path)


def preserve_uncommitted(path, prefix):
    """Archive partial output under a collision-free name without overwriting."""
    path = Path(path)
    if not path.exists():
        return
    base = path.with_name(path.name + ".interrupted")
    candidate = base
    counter = 0
    while candidate.exists():
        counter += 1
        hard(counter <= 9999, "Too many interrupted archives: " + str(path))
        candidate = path.with_name(path.name + f".interrupted.{counter:03d}")
    os.replace(path, candidate)
    print(f"{prefix}={candidate.name}", flush=True)


def chunk_paths(ci):
    base = OUT / "partial" / f"chunk_{ci:02d}"
    return {name: base.with_name(base.name + f"_{name}.npy")
            for name in ("U", "gt", "ids")}, base.with_name(base.name + ".json")


def verify_existing_chunk(ci):
    paths, record_file = chunk_paths(ci)
    if not record_file.is_file():
        # A crash between per-array atomic promotions and JSON promotion
        # may leave one or more uncommitted chunk arrays. Preserve them,
        # then deterministically regenerate the chunk from verified MATs.
        for p in paths.values():
            preserve_uncommitted(p, "SC_UNCOMMITTED_CHUNK_ARCHIVED")
        return False
    record = json.loads(record_file.read_text("utf-8"))
    hard(record.get("chunk") == ci and record.get("manifest_sha256") == MANIFEST_SHA,
         f"Chunk {ci} provenance mismatch")
    for key, p in paths.items():
        hard(p.is_file() and sha256(p) == record.get("sha256", {}).get(key),
             f"Existing chunk {ci} {key} hash mismatch")
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        expected_shape = ((CHUNK, CHANNELS) if key == "U" else
                          (CHUNK, RES, RES) if key == "gt" else (CHUNK,))
        expected_dtype = (np.float64 if key == "U" else np.uint8 if key == "gt" else np.int32)
        hard(a.shape == expected_shape and a.dtype == expected_dtype,
             f"Chunk {ci} {key} shape/dtype mismatch")
        del a
    print(f"SC_CACHE_CHUNK_RESUME_VERIFIED={ci+1}/10", flush=True)
    return True


def make_chunk(ci, rows, ref):
    paths, record_file = chunk_paths(ci)
    hard(not record_file.exists() and all(not p.exists() for p in paths.values()),
         f"Chunk {ci} output exists")
    tmp = {k: p.with_suffix(".npy.pending") for k, p in paths.items()}
    # Preserve interrupted uncommitted chunks. Never use partially written
    # memory-mapped data as validated source; regenerate the entire chunk.
    for p in tmp.values():
        preserve_uncommitted(p, "SC_INTERRUPTED_CHUNK_ARCHIVED")
    arrays = {
        "U": open_memmap(tmp["U"], mode="w+", dtype=np.float64,
                         shape=(CHUNK, CHANNELS)),
        "gt": open_memmap(tmp["gt"], mode="w+", dtype=np.uint8,
                          shape=(CHUNK, RES, RES)),
        "ids": open_memmap(tmp["ids"], mode="w+", dtype=np.int32, shape=(CHUNK,)),
    }
    start = ci * CHUNK
    for j in range(CHUNK):
        sid = start + j + 1
        rel, expect_size, expect_hash = rows[start+j]
        path = safe(rel)
        hard(path.is_file() and path.stat().st_size == expect_size,
             f"V2 sample size/missing id {sid}")
        hard(sha256(path) == expect_hash, f"V2 sample SHA mismatch id {sid}")
        data = loadmat(path, variable_names=("U", "Uref", "gt"))
        hard(set(("U", "Uref", "gt")).issubset(data),
             f"V2 sample MAT fields invalid id {sid}")
        u, uref, gt = (np.asarray(data[k]) for k in ("U", "Uref", "gt"))
        hard(u.shape == (CHANNELS, 1) and u.dtype == np.float64 and
             np.isfinite(u).all(), f"V2 U invalid id {sid}")
        hard(uref.shape == (CHANNELS, 1) and uref.dtype == np.float64 and
             np.array_equal(uref.reshape(-1), ref),
             f"V2 Uref differs from V1 id {sid}")
        hard(gt.shape == (RES, RES) and gt.dtype == np.uint8 and
             np.isin(gt, (0, 1, 2)).all(), f"V2 GT invalid id {sid}")
        arrays["U"][j] = u.reshape(-1)
        arrays["gt"][j] = gt
        arrays["ids"][j] = sid
        if sid % 5000 == 0:
            print(f"SC_CACHE_PROGRESS={sid}/{N_SAMPLES}", flush=True)
    for a in arrays.values():
        a.flush()
        hard(isinstance(a, np.memmap) and a._mmap is not None,
             "Expected an open NumPy memory mapping")
        a._mmap.close()  # Windows: release file handle before os.replace().
    del a, arrays
    for k, p in paths.items():
        hard(not p.exists(), "Chunk output unexpectedly appeared")
        os.replace(tmp[k], p)
    hashes = {k: sha256(p) for k, p in paths.items()}
    write_json_exclusive(record_file, {"chunk": ci,
                                       "manifest_sha256": MANIFEST_SHA,
                                       "sha256": hashes})
    print(f"SC_CACHE_CHUNK_PASS={ci+1}/10", flush=True)


def assemble(ref, ref_source_sha):
    finished = OUT / "cache_manifest.json"
    hard(not finished.exists(), "Cache already COMPLETE")
    target_specs = {
        "U": ((N_SAMPLES, CHANNELS), np.float64),
        "gt": ((N_SAMPLES, RES, RES), np.uint8),
        "ids": ((N_SAMPLES,), np.int32),
        "Uref": ((CHANNELS,), np.float64),
    }
    tmp = {k: OUT / (k + ".npy.pending") for k in target_specs}
    for p in tmp.values():
        preserve_uncommitted(p, "SC_UNCOMMITTED_ASSEMBLY_ARCHIVED")
    for k in target_specs:
        final = OUT / (k + ".npy")
        preserve_uncommitted(final, "SC_UNCOMMITTED_FINAL_ARCHIVED")
    arrays = {k: open_memmap(tmp[k], mode="w+", dtype=dtype, shape=shape)
              for k, (shape, dtype) in target_specs.items()}
    arrays["Uref"][:] = ref
    for ci in range(N_SAMPLES // CHUNK):
        hard(verify_existing_chunk(ci), f"Missing chunk {ci}")
        paths, _ = chunk_paths(ci)
        start, end = ci * CHUNK, (ci+1)*CHUNK
        for k in ("U", "gt", "ids"):
            chunk = np.load(paths[k], mmap_mode="r", allow_pickle=False)
            arrays[k][start:end] = chunk
            hard(isinstance(chunk, np.memmap) and chunk._mmap is not None,
                 "Expected mapped chunk input")
            chunk._mmap.close()
            del chunk
        print(f"SC_CACHE_ASSEMBLE={end}/{N_SAMPLES}", flush=True)
    for a in arrays.values():
        a.flush()
        hard(isinstance(a, np.memmap) and a._mmap is not None,
             "Expected an open NumPy memory mapping")
        a._mmap.close()  # Windows: release file handle before os.replace().
    del a, arrays
    for k in target_specs:
        os.replace(tmp[k], OUT / f"{k}.npy")
    hashes = {f"{k}.npy": sha256(OUT / f"{k}.npy") for k in target_specs}
    metadata = {
        "status": "COMPLETE", "dataset": "SIM_KTC32_V2",
        "samples": N_SAMPLES, "chunk_size": CHUNK,
        "ordering": "row = sample_id - 1", "manifest": MANIFEST,
        "manifest_sha256": MANIFEST_SHA, "prereg_sha256": PREREG_SHA,
        "source_v1_sample_000001_sha256": ref_source_sha,
        "script": SCRIPT, "script_sha256": sha256(safe(SCRIPT)),
        "arrays": {f"{k}.npy": {"shape": list(shape), "dtype": str(np.dtype(dtype)),
                               "sha256": hashes[f"{k}.npy"]}
                   for k, (shape, dtype) in target_specs.items()},
        "sealed_test_accessed": False,
    }
    write_json_exclusive(finished, metadata)
    print("SC_CACHE_MANIFEST_SHA256=" + sha256(finished), flush=True)
    print("SC_CACHE_EXECUTION_COMPLETE", flush=True)
    # Preserve chunk files to support an independent audit of original data.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    hard(Path(__file__).resolve() == safe(SCRIPT), "Wrong source location")
    start = time.monotonic()
    rows = manifest_rows()
    ref, ref_source_sha = v1_uref()
    if args.preflight:
        hard(not (OUT / "cache_manifest.json").exists(), "Cache already complete")
        print("SC_CACHE_PREFLIGHT_PASS")
        print("SC_CACHE_N=100000")
        print("SC_CACHE_NO_FILES_MODIFIED")
        return
    if OUT.exists():
        hard((OUT / "partial").is_dir() and
             not (OUT / "cache_manifest.json").exists(),
             "Existing cache directory is not a resumable partial run")
        hard((OUT / "started.json").is_file(), "Partial cache has no provenance")
        owner = json.loads((OUT / "started.json").read_text("utf-8"))
        current_sha = sha256(safe(SCRIPT))
        recorded_sha = owner.get("script_sha256")
        hard(owner.get("manifest_sha256") == MANIFEST_SHA and
             owner.get("prereg_sha256") == PREREG_SHA and
             recorded_sha in (current_sha, ORIGINAL_CACHE_SCRIPT_SHA),
             "Resumable cache source identity mismatch")
        if recorded_sha != current_sha:
            # R1 only fixes Windows mmap handles and collision-free archival.
            # Preserve started.json verbatim and register the exact code transition.
            recovery = OUT / "recovery_win32_memmap_fix.json"
            record = {"status": "SOURCE_REPAIR",
                      "reason": "WinError 32 on open_memmap rename",
                      "original_script_sha256": recorded_sha,
                      "repaired_script_sha256": current_sha,
                      "manifest_sha256": MANIFEST_SHA,
                      "prereg_sha256": PREREG_SHA,
                      "started_json_unchanged": True}
            if recovery.exists():
                hard(json.loads(recovery.read_text("utf-8")) == record,
                     "Recovery provenance mismatch")
            else:
                write_json_exclusive(recovery, record)
            print("SC_CACHE_SOURCE_REPAIR_PROVENANCE_PASS", flush=True)
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        (OUT / "partial").mkdir()
        write_json_exclusive(OUT / "started.json", {
            "manifest_sha256": MANIFEST_SHA, "prereg_sha256": PREREG_SHA,
            "script_sha256": sha256(safe(SCRIPT)), "status": "IN_PROGRESS"})
    for ci in range(N_SAMPLES // CHUNK):
        if not verify_existing_chunk(ci):
            make_chunk(ci, rows, ref)
    assemble(ref, ref_source_sha)
    print(f"SC_CACHE_WALL_SECONDS={time.monotonic()-start:.2f}", flush=True)


if __name__ == "__main__":
    main()
