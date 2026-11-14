
from __future__ import annotations

"""M0b: exact CEM contact library at the M0-frozen physical scale.

CPU only. No training, torch, sealed EvaluationData or SIM_KTC32_V2.
Only M0b output paths may be created. Checkpoints commit each 500 FEM rows.
"""

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "6")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import re
import sys
import tempfile
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "03_scripts/14c_m0b_physical_library.py"
RUN = ROOT / "04_runs/EAG_M0b_contact_phys"
REPORT = ROOT / "05_reports/M0b_CONTACT_PHYS.md"
VENDOR = ROOT / "03_scripts/ktc_vendor"
REAL = "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData"
SIM = "02_data_sim/SIM_KTC32_V1"
M0 = "04_runs/EAG_M0_contact"
N = 4000
CHANNELS = 2356
Z0 = 1e-6
SIGMA_BG = 0.745
CHECKPOINT_INTERVAL = 500
ADD_INDICES = (0, 800, 1600, 2400, 3200)
FIXED = {
    f"{M0}/library.npz":
        "5fab6074613f3ab3f7af3181dbfb252e11a181ee60b339e4d4d2c34993e7b70b",
    "03_scripts/ktc_vendor/Mesh_sparse.mat":
        "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
    f"{SIM}/split.csv":
        "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
}
S_EXPECTED = 0.020421070332066277
TARGET_EXPECTED = 0.08404686353191829
DEFINITION = "U(sigma_bg, z0 + s*dz) - U(sigma_bg, z0)"


def hard(ok, reason):
    if not ok:
        raise RuntimeError("M0b_HARD_STOP: " + str(reason))


def safe(rel):
    p = Path(rel)
    hard(not p.is_absolute(), "Absolute input path prohibited: " + str(rel))
    resolved = (ROOT / p).resolve()
    hard(resolved.is_relative_to(ROOT.resolve()), "Input escapes repository")
    hard(not any("evaluationdata" in name.lower() or name.lower() == "sim_ktc32_v2"
                 for name in resolved.parts), "Sealed/V2 input prohibited")
    return resolved


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        x = float(value)
        return x if math.isfinite(x) else None
    return value


def atomic_bytes(path, data, replace=False):
    path = Path(path)
    hard(path.parent.is_dir(), "Missing output directory: " + str(path.parent))
    hard(replace or not path.exists(), "Existing output: " + str(path))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        hard(replace or not path.exists(), "Concurrent output: " + str(path))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def put_text(path, content, resume=False):
    data = content.encode("utf-8")
    if resume and path.is_file():
        hard(path.read_bytes() == data, "Resume output content differs: " + str(path))
        return
    atomic_bytes(path, data)


def put_json(path, data, resume=False):
    put_text(path, json.dumps(json_safe(data), indent=2, ensure_ascii=False,
                              allow_nan=False) + "\n", resume=resume)


def put_csv(path, rows, resume=False):
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    put_text(path, table.to_csv(index=False, float_format="%.15g"), resume=resume)


def put_npz(path, resume=False, **arrays):
    if path.exists():
        hard(resume, "Existing final archive: " + str(path))
        with np.load(path, allow_pickle=False) as old:
            hard(set(old.files) == set(arrays), "Final archive keys mismatch")
            for key, value in arrays.items():
                hard(np.array_equal(old[key], value), "Final archive differs: " + key)
        print("M0b_EXISTING_FINAL_LIBRARY_VERIFIED", flush=True)
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        hard(not path.exists(), "Concurrent final library created")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def put_figure(fig, path, resume=False):
    if path.exists():
        hard(resume, "Figure already exists: " + str(path))
        plt.close(fig)
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png",
                                         delete=False) as handle:
            temp = Path(handle.name)
        fig.savefig(temp, format="png", dpi=300, bbox_inches="tight")
        hard(not path.exists(), "Concurrent figure output")
        os.replace(temp, path)
    finally:
        plt.close(fig)
        if temp is not None:
            temp.unlink(missing_ok=True)


def test_ids():
    with safe(f"{SIM}/split.csv").open("r", encoding="utf-8-sig", newline="") as h:
        reader = csv.DictReader(h)
        hard(reader.fieldnames == ["id", "seed", "split"], "Split header mismatch")
        rows = list(reader)
    hard(len(rows) == 6000, "Split count mismatch")
    ids = [int(row["id"]) for row in rows]
    hard(len(set(ids)) == 6000 and all(0 <= x <= 999999 for x in ids),
         "Split IDs duplicated/invalid")
    labels = [row["split"].strip().lower() for row in rows]
    hard(labels.count("train") == 4800 and labels.count("val") == 600 and
         labels.count("test") == 600, "Split partition sizes incorrect")
    return sorted(int(row["id"]) for row in rows if row["split"].strip().lower() == "test")


def sample_path(sid):
    return safe(f"{SIM}/sample_{sid:06d}.mat")


def read_sample(sid, gt=False):
    fields = ("U", "Uref", "gt") if gt else ("U", "Uref")
    d = loadmat(sample_path(sid), variable_names=fields)
    hard(all(name in d for name in fields), f"Missing SIM fields {sid}")
    u = np.asarray(d["U"], dtype=np.float64).reshape(-1)
    r = np.asarray(d["Uref"], dtype=np.float64).reshape(-1)
    hard(u.shape == r.shape == (CHANNELS,) and np.isfinite(u).all() and
         np.isfinite(r).all(), "Invalid SIM voltage: " + str(sid))
    if not gt:
        return u, r, None
    label = np.asarray(d["gt"])
    hard(label.shape == (256, 256) and np.isin(label, (0, 1, 2)).all(),
         "Invalid SIM segmentation: " + str(sid))
    return u, r, label.astype(np.uint8)


def ref_scale(ref):
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    hard(ref.shape == (CHANNELS,) and np.isfinite(ref).all(), "Invalid reference")
    peak = float(np.max(np.abs(ref)))
    hard(peak > 0, "Zero reference")
    return np.maximum(np.abs(ref), 0.05 * peak)


def real_protocol():
    d = loadmat(safe(f"{REAL}/ref.mat"), variable_names=("Injref", "Mpat", "Uelref"))
    inj = np.asarray(d["Injref"], dtype=np.float64)
    mpat = np.asarray(d["Mpat"], dtype=np.float64)
    ref = np.asarray(d["Uelref"], dtype=np.float64).reshape(-1)
    hard(inj.shape == (32, 76) and mpat.shape == (32, 31) and
         ref.shape == (CHANNELS,), "Invalid real protocol shape")
    real = {}
    for phantom in range(1, 5):
        data = loadmat(safe(f"{REAL}/data{phantom}.mat"),
                       variable_names=("Uel", "Inj", "Mpat"))
        hard(np.array_equal(data["Inj"], inj) and
             np.array_equal(data["Mpat"], mpat), "Real protocol mismatch")
        real[phantom] = np.asarray(data["Uel"], dtype=np.float64).reshape(-1)
        hard(real[phantom].shape == (CHANNELS,) and np.isfinite(real[phantom]).all(),
             "Invalid real voltage")
    return inj, mpat, ref, real


def offset_design(inj, mpat):
    on = np.zeros(CHANNELS, dtype=bool)
    matrix = np.zeros((CHANNELS, 32), dtype=np.float64)
    for i in range(76):
        current = np.flatnonzero(inj[:, i])
        hard(len(current) == 2 and np.all(current % 2 == 0), "Non-odd injectors")
        for j in range(31):
            meas = np.flatnonzero(mpat[:, j])
            hard(len(meas) == 2, "Measurement not pair")
            for e in set(current) & set(meas):
                c = 31 * i + j
                on[c] = True
                matrix[c, e] = inj[e, i] * mpat[e, j]
    H = matrix[on][:, ::2]
    hard(int(on.sum()) == 284 and H.shape == (284, 16),
         "On-current channel count mismatch")
    hard(np.linalg.matrix_rank(H, tol=1e-12) == 16 and not np.any(matrix[:, 1::2]),
         "Offset design rank/injector convention mismatch")
    return on, H


def offsets_batch(data, scale, on, H):
    x = np.asarray(data, dtype=np.float64)
    hard(x.ndim == 2 and x.shape[1] == CHANNELS, "Offset batch shape invalid")
    coeff = np.linalg.lstsq(H, (x[:, on] / scale[on]).T, rcond=None)[0].T
    hard(coeff.shape == (len(x), 16) and np.isfinite(coeff).all(),
         "Invalid normalized offset fit")
    return coeff


def r2_offset(x, on, H):
    y = np.asarray(x, dtype=np.float64)[on]
    co = np.linalg.lstsq(H, y, rcond=None)[0]
    predicted = H @ co
    sst = float(np.sum((y-y.mean())**2))
    hard(sst > 1e-28, "Offset R2 undefined")
    return float(1.0 - np.sum((y-predicted)**2) / sst)


def gt_to_mesh(gt, g):
    g = np.asarray(g, dtype=np.float64)
    hard(g.ndim == 2 and g.shape[1] == 2, "Invalid mesh nodes")
    spacing = 0.23 / 256.0
    col = np.rint((g[:, 0] + 0.115) / spacing - 0.5).astype(np.int64)
    row = np.rint((0.115 - g[:, 1]) / spacing - 0.5).astype(np.int64)
    hard(np.all((col >= -1) & (col <= 256) & (row >= -1) & (row <= 256)),
         "Mesh/image coordinate mismatch")
    classes = gt[np.clip(row, 0, 255), np.clip(col, 0, 255)]
    sigma = np.full(len(classes), SIGMA_BG, dtype=np.float64)
    sigma[classes == 1] = 0.075
    sigma[classes == 2] = 5.0
    return sigma.reshape(-1, 1)


def load_vendor():
    sys.path.insert(0, str(VENDOR))
    if importlib.util.find_spec("KTCcircmesh") is None:
        source = (VENDOR / "KTCMeshing.py").read_text(encoding="utf-8-sig")
        match = re.search(r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$", source)
        hard(match is not None, "Unexpected vendor optional import")
        hard("KTCcircmesh" not in source[:match.start()] + source[match.end():],
             "Cannot shim an actively used module")
        sys.modules["KTCcircmesh"] = types.ModuleType("KTCcircmesh")
        print("M0b_UNUSED_CIRCMESH_SHIM_PASS", flush=True)
    import KTCFwd
    import KTCMeshing
    return KTCFwd, KTCMeshing


def mesh_from_mat(d, suffix, KTCMeshing):
    if suffix:
        hkey, gkey, fkey = "H2", "g2", "elfaces2"
        ekey, nkey, tkey = "Element2E", "Node2", "Element2"
    else:
        hkey, gkey, fkey = "H", "g", "elfaces"
        ekey, nkey, tkey = "ElementE", "Node", "Element"
    H, g = d[hkey], d[gkey]
    elfaces = d[fkey][0].tolist()
    topology = d[tkey]["Topology"].tolist()
    for k in range(len(topology)):
        topology[k] = topology[k][0].flatten()
    electrode = d[ekey].tolist()
    for k in range(len(electrode)):
        if len(electrode[k][0]) > 0:
            val = electrode[k][0][0]
            electrode[k] = [val[0], val[1:len(val)]]
        else:
            electrode[k] = []
    coords = d[nkey]["Coordinate"]
    connections = d[nkey]["ElementConnection"]
    nodes = [KTCMeshing.NODE(c[0].flatten(), []) for c in coords]
    for k in range(coords.shape[0]):
        nodes[k].ElementConnection = connections[k][0].flatten()
    elements = [KTCMeshing.ELEMENT(t, []) for t in topology]
    for k, elem in enumerate(elements):
        elem.Electrode = electrode[k]
    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)


def forward(solver, sigma, z):
    con = np.asarray(sigma, dtype=np.float64).reshape(-1, 1).copy()
    z = np.asarray(z, dtype=np.float64).reshape(32, 1).copy()
    hard(np.isfinite(con).all() and (con > 0).all() and
         np.isfinite(z).all() and (z >= Z0).all(), "Invalid FEM parameters")
    result = np.asarray(solver.SolveForward(con, z), dtype=np.float64).reshape(-1)
    hard(result.shape == (CHANNELS,) and np.isfinite(result).all(),
         "Invalid FEM output")
    return result


def source_data(resuming):
    hard(Path(__file__).resolve() == (ROOT / SCRIPT).resolve(),
         "Script location must match repository path")
    hard(REPORT.parent.is_dir(), "Missing report directory")
    if resuming:
        hard(RUN.is_dir(), "--resume requires existing M0b run folder")
        hard(not (RUN / "provenance.json").exists(), "M0b run already complete")
    else:
        hard(not RUN.exists() and not REPORT.exists(),
             "M0b output exists; use --resume only for an incomplete checkpoint")
    rels = [f"{M0}/library.npz", f"{M0}/range_rule.json",
            f"{M0}/offset_null.csv", f"{M0}/offset_null_summary.json",
            f"{M0}/sim_test_manifest.csv", f"{M0}/provenance.json",
            "03_scripts/14_m0_contact_library.py",
            "03_scripts/ktc_vendor/Mesh_sparse.mat", f"{SIM}/split.csv",
            f"{REAL}/ref.mat"]
    rels += [f"{REAL}/data{p}.mat" for p in range(1, 5)]
    rels += [f"03_scripts/ktc_vendor/{x}" for x in
             ("KTCFwd.py", "KTCMeshing.py", "KTCAux.py")]
    hashes = {}
    for rel in rels:
        p = safe(rel)
        hard(p.is_file(), "Missing input " + rel)
        sha = digest(p)
        if rel in FIXED:
            hard(sha == FIXED[rel], "Frozen input SHA mismatch " + rel)
        hashes[rel] = sha
    old_prov = json.loads(safe(f"{M0}/provenance.json").read_text(encoding="utf-8"))
    hard(old_prov.get("status") == "COMPLETE" and
         old_prov.get("output_sha256", {}).get("library.npz") ==
         hashes[f"{M0}/library.npz"], "M0 provenance/library identity mismatch")
    hard(old_prov.get("script_sha256") == hashes["03_scripts/14_m0_contact_library.py"],
         "M0 script differs from executed M0 source")
    rule = json.loads(safe(f"{M0}/range_rule.json").read_text(encoding="utf-8"))
    s, target = float(rule["scale_s"]), float(rule["target_p95"])
    hard(s == S_EXPECTED and target == TARGET_EXPECTED and s > 0,
         "Fixed M0 range rule differs from Director decision")
    indices = np.asarray(rule["calibration_indices"], dtype=np.int64)
    hard(indices.shape == (200,) and len(np.unique(indices)) == 200 and
         np.all((indices >= 0) & (indices < N)), "M0 calibration indices invalid")
    rng = np.random.default_rng(2027)
    hard(np.array_equal(indices, np.sort(rng.choice(N, size=200, replace=False))),
         "M0 calibration indices/seed mismatch")
    with np.load(safe(f"{M0}/library.npz"), allow_pickle=False) as old:
        hard(set(old.files) == {"dz", "D", "sign_convention"},
             "Unexpected M0 library keys")
        dz = old["dz"]
        base_D = old["D"]
        hard(dz.shape == (N, 32) and dz.dtype == np.float64 and
             base_D.shape == (N, CHANNELS) and base_D.dtype == np.float64 and
             np.isfinite(dz).all() and (dz >= 0).all() and
             np.isfinite(base_D).all(), "Invalid M0 library arrays")
    m0_null = pd.read_csv(safe(f"{M0}/offset_null.csv"))
    columns = {"sample_id", "r2_object", "r2_object_plus_contact", "library_index", "sign"}
    hard(len(m0_null) == 600 and columns.issubset(m0_null.columns),
         "Invalid M0 offset-null schema")
    manifest = pd.read_csv(safe(f"{M0}/sim_test_manifest.csv"))
    hard(len(manifest) == 600 and {"sample_id", "sha256", "path"}.issubset(manifest),
         "M0 sample manifest malformed")
    ids = test_ids()
    hard(manifest.sample_id.astype(int).tolist() == ids and
         m0_null.sample_id.astype(int).tolist() == ids,
         "M0 sample identity/order mismatch")
    random7 = np.random.default_rng(7)
    lib_indices = random7.integers(0, N, size=600)
    signs = random7.choice([-1, 1], size=600)
    hard(np.array_equal(m0_null.library_index.to_numpy(dtype=int), lib_indices) and
         np.array_equal(m0_null.sign.to_numpy(dtype=int), signs),
         "M0 fixed null draws differ")
    sim_hashes = {}
    for row in manifest.itertuples(index=False):
        sid = int(row.sample_id)
        rel = f"{SIM}/sample_{sid:06d}.mat"
        hard(str(row.path).replace("\\", "/") == rel,
             "Manifest sample path mismatch")
        actual = digest(sample_path(sid))
        hard(actual == str(row.sha256), "M0 test MAT changed: " + str(sid))
        sim_hashes[rel] = actual
    hashes.update(sim_hashes)
    inj, mpat, real_ref, real = real_protocol()
    on, H = offset_design(inj, mpat)
    print("M0b_PREFLIGHT_SHA256_PASS", flush=True)
    print("M0b_FIXED_SCALE_PASS", flush=True)
    print("M0b_600_TEST_MANIFEST_PASS", flush=True)
    return hashes, dz, s, target, indices, ids, m0_null, inj, mpat, real_ref, real, on, H, rule


def save_state(state):
    atomic_bytes(RUN / "checkpoint_state.json",
                 (json.dumps(json_safe(state), indent=2, allow_nan=False) + "\n").encode(),
                 replace=(RUN / "checkpoint_state.json").exists())


def prefix_hash(array, completed):
    h = hashlib.sha256()
    for start in range(0, completed, CHECKPOINT_INTERVAL):
        stop = min(start + CHECKPOINT_INTERVAL, completed)
        h.update(np.ascontiguousarray(array[start:stop], dtype=np.float64).tobytes())
    return h.hexdigest()


def prepare_checkpoint(dz, scale, hashes, resume):
    path = RUN / "partial_D.npy"
    state_path = RUN / "checkpoint_state.json"
    if not resume:
        hard(not path.exists() and not state_path.exists(), "Checkpoint already exists")
        mmap = np.lib.format.open_memmap(path, mode="w+", dtype="float64",
                                          shape=(N, CHANNELS))
        mmap.flush()
        state = {"status": "RUNNING", "completed": 0, "n": N,
                 "source_m0_library_sha256": hashes[f"{M0}/library.npz"],
                 "scale_s": scale, "partial_prefix_sha256": prefix_hash(mmap, 0),
                 "definition": DEFINITION, "initial_utc": utc(),
                 "resumed": False, "resume_count": 0}
        save_state(state)
        return mmap, state
    hard(path.is_file() and state_path.is_file(), "Incomplete checkpoint pair")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    hard(state["n"] == N and state["scale_s"] == scale and
         state["definition"] == DEFINITION and
         state["source_m0_library_sha256"] == hashes[f"{M0}/library.npz"],
         "Checkpoint input identity mismatch")
    mmap = np.load(path, mmap_mode="r+")
    hard(mmap.shape == (N, CHANNELS) and mmap.dtype == np.float64,
         "Checkpoint dimensions/type mismatch")
    complete = int(state["completed"])
    hard(0 <= complete <= N and complete % CHECKPOINT_INTERVAL == 0,
         "Invalid committed checkpoint position")
    hard(prefix_hash(mmap, complete) == state["partial_prefix_sha256"],
         "Committed partial data SHA256 mismatch")
    state["resumed"] = True
    state["resume_count"] = int(state.get("resume_count", 0)) + 1
    save_state(state)
    print(f"M0b_RESUME_FROM={complete}/{N}", flush=True)
    return mmap, state


def build_library(solver, homogeneous, baseline, dz, scale, hashes, resume):
    mmap, state = prepare_checkpoint(dz, scale, hashes, resume)
    start = int(state["completed"])
    for i in range(start, N):
        mmap[i] = forward(solver, homogeneous, Z0 + scale * dz[i]) - baseline
        if (i + 1) % 100 == 0:
            print(f"M0b_LIBRARY_PROGRESS={i+1}/{N}", flush=True)
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            mmap.flush()
            state["completed"] = i + 1
            state["partial_prefix_sha256"] = prefix_hash(mmap, i + 1)
            state["last_checkpoint_utc"] = utc()
            save_state(state)
            print(f"M0b_CHECKPOINT_COMMITTED={i+1}/{N}", flush=True)
    hard(state["completed"] == N and np.isfinite(mmap).all(),
         "Physical library incomplete/nonfinite")
    dz_phys = np.asarray(dz * scale, dtype=np.float64)
    final_path = RUN / "library_phys.npz"
    put_npz(final_path, resume=resume, dz_phys=dz_phys, D=np.asarray(mmap),
            scale_s=np.array(scale, dtype=np.float64),
            definition=np.array(DEFINITION))
    hard(final_path.is_file(), "Final physical archive missing")
    print("M0b_LIBRARY_PHYS_SHA256=" + digest(final_path), flush=True)
    print("M0b_PART_1_COMPLETE", flush=True)
    return mmap, state


def distribution(data):
    x = np.asarray(data, dtype=np.float64)
    hard(x.ndim == 1 and len(x) > 0 and np.isfinite(x).all(), "Bad distribution")
    return {"n": int(len(x)), "mean": float(x.mean()),
            "median": float(np.median(x)), "p05": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)), "min": float(x.min()),
            "max": float(x.max())}


def amplitude_energy(D, scale_ref, on, H, indices, target, rule, resume):
    coeff = offsets_batch(D, scale_ref, on, H)
    amp = np.max(np.abs(coeff), axis=1)
    p95 = float(np.percentile(amp, 95))
    error = abs(p95 / target - 1.0)
    power = np.einsum("ij,ij->i", D, D)
    on_power = np.einsum("ij,ij->i", D[:, on], D[:, on])
    hard((power > 0).all(), "Physical library includes zero FEM response")
    energy = on_power / power
    # M0 recorded a scalar p95 from exact FEM on 200 indices, not a vector
    # of individual per-entry coefficients. Compare aggregate as a diagnostic.
    subset = float(np.percentile(amp[indices], 95))
    earlier = float(rule["exact_recomputed_p95_200"])
    subset_error = abs(subset / earlier - 1)
    result = {"scale_source": f"{M0}/range_rule.json", "definition": DEFINITION,
              "n": N, "target_p95": target, "physical_p95_all_4000": p95,
              "relative_error_all_4000": error,
              "amplitude_pass_within_5_percent": bool(error <= 0.05),
              "calibration_subset_n": 200,
              "calibration_subset_p95_recomputed": subset,
              "m0_exact_subset_p95_recorded": earlier,
              "calibration_subset_relative_difference": subset_error,
              "subset_agrees_with_M0_rtol_1e_6": bool(subset_error <= 1e-6),
              "individual_M0_calibration_amplitudes_available": False,
              "energy_oncurrent": distribution(energy),
              "contact_offset_amplitude": distribution(amp),
              "zero_energy_count": int(np.count_nonzero(power == 0))}
    put_json(RUN / "amplitude_energy.json", result, resume)
    put_csv(RUN / "physical_offset_amplitudes.csv",
            [{"index": i, "offset_max_abs": float(amp[i]),
              "oncurrent_energy_fraction": float(energy[i])} for i in range(N)], resume)
    print(f"M0b_AMPLITUDE_P95={p95:.12g} TARGET={target:.12g} "
          f"RELATIVE_ERROR={error:.9g} PASS={error<=0.05}", flush=True)
    print(f"M0b_CALIBRATION_SUBSET_P95={subset:.12g} "
          f"RELATIVE_M0={subset_error:.9g}", flush=True)
    print("M0b_PART_2_3_4_COMPLETE", flush=True)
    return result


def additivity(solver, mesh, ids, dz, scale, D, on, first_ref, resume):
    rows = []
    for count, sid in enumerate(ids[:50], 1):
        _, ref, gt = read_sample(sid, gt=True)
        hard(np.array_equal(ref, first_ref), "SIM Uref changed sample " + str(sid))
        sigma = gt_to_mesh(gt, mesh.g)
        base = forward(solver, sigma, np.full(32, Z0))
        for j in ADD_INDICES:
            obj = forward(solver, sigma, Z0 + scale * dz[j]) - base
            norm = float(np.linalg.norm(obj))
            on_norm = float(np.linalg.norm(obj[on]))
            hard(norm > 1e-20 and on_norm > 1e-20, "Zero additivity denominator")
            rows.append({"sample_id": sid, "library_index": j,
                         "relative_error": float(np.linalg.norm(obj-D[j]) / norm),
                         "relative_error_oncurrent": float(
                             np.linalg.norm(obj[on]-D[j, on]) / on_norm)})
        if count % 10 == 0:
            print(f"M0b_ADDITIVITY_PROGRESS={count}/50", flush=True)
    hard(len(rows) == 250, "250 object/FEM comparisons required")
    frame = pd.DataFrame(rows)
    result = {"n_samples": 50, "n_library_indices": 5, "n_pairs": 250,
              "indices": list(ADD_INDICES),
              "full": distribution(frame.relative_error.to_numpy()),
              "oncurrent": distribution(frame.relative_error_oncurrent.to_numpy()),
              "additivity_pass_median_lt_0p1": bool(frame.relative_error.median() < 0.1),
              "oncurrent_pass_median_lt_0p1": bool(
                  frame.relative_error_oncurrent.median() < 0.1)}
    put_csv(RUN / "additivity_phys.csv", frame, resume)
    put_json(RUN / "additivity_phys_summary.json", result, resume)
    print(f"M0b_ADDITIVITY_MEDIAN={result['full']['median']:.12g} "
          f"PASS={result['additivity_pass_median_lt_0p1']}", flush=True)
    print("M0b_PART_5_COMPLETE", flush=True)
    return result


def null_test(D, ids, old, real_ref, real, on, H, sim_ref, resume):
    scale = ref_scale(sim_ref)
    real_norm = ref_scale(real_ref)
    rng = np.random.default_rng(7)
    entries = rng.integers(0, N, size=600)
    signs = rng.choice([-1, 1], size=600)
    hard(np.array_equal(entries, old.library_index.to_numpy(dtype=int)) and
         np.array_equal(signs, old.sign.to_numpy(dtype=int)), "Null draws mismatch")
    object_r2, physical_r2 = [], []
    rows = []
    for i, sid in enumerate(ids):
        u, ref, _ = read_sample(sid, gt=False)
        hard(np.array_equal(ref, sim_ref), "SIM reference mismatch")
        x = (u-ref) / scale
        x_phys = x + signs[i] * D[entries[i]] / scale
        r0 = r2_offset(x, on, H)
        r1 = r2_offset(x_phys, on, H)
        hard(abs(r0 - float(old.r2_object.iloc[i])) < 1e-10,
             f"M0 object-only null identity failed at test {sid}")
        object_r2.append(r0)
        physical_r2.append(r1)
        rows.append({"sample_id": sid, "library_index": int(entries[i]),
                     "sign": int(signs[i]), "r2_object": r0,
                     "r2_object_plus_physical_contact": r1})
        if (i + 1) % 100 == 0:
            print(f"M0b_NULL_PROGRESS={i+1}/600", flush=True)
    object_r2 = np.asarray(object_r2)
    physical_r2 = np.asarray(physical_r2)
    original = json.loads(safe(f"{M0}/offset_null_summary.json").read_text(encoding="utf-8"))
    real_results = {}
    for p in range(1, 5):
        r = r2_offset((real[p]-real_ref) / real_norm, on, H)
        stored = float(original["real_phantoms"][f"P{p}"]["r2"])
        hard(abs(r-stored) < 1e-10, "M0 real phantom null identity mismatch")
        real_results[f"P{p}"] = {"r2": r, "percentile_object_only":
                                  100 * float(np.mean(object_r2 <= r))}
    summary = {"n": 600, "rng_seed": 7, "definition":
               "x_object + random_sign*D_phys/s_ref_sim (no additional scale)",
               "object_only": distribution(object_r2),
               "object_plus_physical_contact": distribution(physical_r2),
               "real_dev_phantoms": real_results,
               "object_only_identical_to_M0": True,
               "real_R2_identical_to_M0": True}
    put_csv(RUN / "offset_null_phys.csv", rows, resume)
    put_json(RUN / "offset_null_phys_summary.json", summary, resume)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(object_r2, bins=35, alpha=0.5, density=True, label="SIM objects only (M0 identical)")
    ax.hist(physical_r2, bins=35, alpha=0.5, density=True,
            label="SIM objects + physical contact D'")
    for name, val in real_results.items():
        ax.axvline(val["r2"], linewidth=1.3,
                   label=f"{name}: R²={val['r2']:.3f}")
    ax.set(xlabel="In-sample offset-model R² (16 injectors)", ylabel="Density",
           title="M0b: physical contact FEM augmentation versus object-only null")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    put_figure(fig, RUN / "fig_offset_null_phys.png", resume)
    print("M0b_PART_6_COMPLETE", flush=True)
    return summary


def report_text(s, target, amplitude, add, null, resume_count, hashes):
    def f(x):
        return f"{float(x):.9g}"
    return "\n".join([
        "# M0b: Physical FEM Contact-Drift Library", "",
        "## Definition and frozen inputs", "",
        f"- Definition: `{DEFINITION}`.",
        f"- Fixed M0 scale s = {s:.17g}; z0 = 1e-6 Ω m²; sigma_bg = 0.745 S/m.",
        "- 4000 independently generated physical FEM responses, 2356 channels each, float64.",
        "- `library_phys.npz` contains `dz_phys`, `D`, `scale_s`, `definition`.",
        "- No bisection, rescaling or selection performed in M0b.",
        f"- Resume count: {resume_count}.", "",
        "## Amplitude and on-current energy", "",
        f"- Target p95: {f(target)}.",
        f"- Full physical library p95: {f(amplitude['physical_p95_all_4000'])}.",
        f"- Relative amplitude difference: {f(amplitude['relative_error_all_4000'])}.",
        f"- Amplitude within 5%: **{amplitude['amplitude_pass_within_5_percent']}**.",
        f"- M0 200-entry exact FEM p95: {f(amplitude['m0_exact_subset_p95_recorded'])}.",
        f"- M0b same 200-entry p95: {f(amplitude['calibration_subset_p95_recomputed'])}.",
        f"- Relative comparison of 200-entry summaries: {f(amplitude['calibration_subset_relative_difference'])}.",
        "- M0 did not store 200 individual calibration amplitudes; only aggregate p95 is verifiable.",
        f"- On-current energy median: {f(amplitude['energy_oncurrent']['median'])}.",
        f"- On-current energy p05: {f(amplitude['energy_oncurrent']['p05'])}.", "",
        "## Object additivity (50 test objects × 5 fixed drifts)", "",
        "| Domain | Median relative error | p95 | Maximum | median < 0.1 |",
        "|---|---:|---:|---:|---|",
        f"| All channels | {f(add['full']['median'])} | {f(add['full']['p95'])} | "
        f"{f(add['full']['max'])} | {add['additivity_pass_median_lt_0p1']} |",
        f"| On-current | {f(add['oncurrent']['median'])} | "
        f"{f(add['oncurrent']['p95'])} | {f(add['oncurrent']['max'])} | "
        f"{add['oncurrent_pass_median_lt_0p1']} |", "",
        "## Offset-model null: 600 simulation test samples", "",
        "| Population | Median R² | p95 R² | Maximum |",
        "|---|---:|---:|---:|",
        f"| SIM objects only | {f(null['object_only']['median'])} | "
        f"{f(null['object_only']['p95'])} | {f(null['object_only']['max'])} |",
        f"| SIM objects + physical contact | "
        f"{f(null['object_plus_physical_contact']['median'])} | "
        f"{f(null['object_plus_physical_contact']['p95'])} | "
        f"{f(null['object_plus_physical_contact']['max'])} |", "",
        "| Real development phantom | Offset R² | Object-only percentile |",
        "|---|---:|---:|",
        *[f"| {p} | {f(a['r2'])} | {f(a['percentile_object_only'])}% |"
          for p, a in null["real_dev_phantoms"].items()], "",
        "Amplitude range calibrated on dev phantoms P1–P4; dev results using "
        "this augmentation are developmental.",
        "Real phantom scores are not independent validation data.",
        "No EvaluationData* or SIM_KTC32_V2 was accessed. No frozen run changed.",
        f"Input files independently SHA256 verified: {len(hashes)}.", "",
        "No model trained; Director decides.", "",
    ])


def self_test():
    rng = np.random.default_rng(17)
    H = rng.normal(size=(284, 16))
    on = np.zeros(CHANNELS, dtype=bool)
    on[:284] = True
    coeff = np.arange(16, dtype=float)
    x = np.zeros((2, CHANNELS), dtype=float)
    x[:, on] = (H @ coeff)[None, :]
    c = offsets_batch(x, np.ones(CHANNELS), on, H)
    hard(np.allclose(c, coeff[None, :]), "Offset LS self-test failed")
    hard(abs(r2_offset(x[0], on, H)-1) < 1e-12, "Offset R² self-test failed")
    gt = np.zeros((256, 256), dtype=np.uint8)
    gt[128, 128] = 1
    g = np.array([[-0.115+(128.5)*0.23/256, 0.115-(128.5)*0.23/256]])
    hard(float(gt_to_mesh(gt, g)[0, 0]) == 0.075, "Image geometry self-test failed")
    print("M0b_SYNTHETIC_SELF_TEST_PASS", flush=True)
    print("M0b_NO_FILES_MODIFIED", flush=True)


def main():
    ap = argparse.ArgumentParser(description="M0b physical contact FEM library")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    start_clock = time.perf_counter()
    started = utc()
    (hashes, dz, scale, target, cal_indices, ids, old_null, inj, mpat,
     real_ref, real, on, H, rule) = source_data(args.resume)
    if args.preflight:
        print("M0b_READ_ONLY_PREFLIGHT_PASS", flush=True)
        print("M0b_NO_FILES_MODIFIED", flush=True)
        return
    if not args.resume:
        RUN.mkdir(parents=True, exist_ok=False)
    status = "HARD_STOP"
    error = None
    state = None
    try:
        vendor_fwd, vendor_mesh = load_vendor()
        data = loadmat(safe("03_scripts/ktc_vendor/Mesh_sparse.mat"))
        mesh = mesh_from_mat(data, "", vendor_mesh)
        mesh2 = mesh_from_mat(data, "2", vendor_mesh)
        solver = vendor_fwd.EITFEM(mesh2, inj, mpat, np.ones((31, 76), bool))
        homogeneous = np.full((len(mesh.g), 1), SIGMA_BG, dtype=np.float64)
        baseline = forward(solver, homogeneous, np.full(32, Z0))
        _, sim_ref, _ = read_sample(ids[0])
        sim_scale = ref_scale(sim_ref)
        discrepancy = float(np.linalg.norm(baseline-sim_ref) /
                            max(float(np.linalg.norm(sim_ref)), 1e-20))
        print(f"M0b_FEM_VS_SIM_UREF_RELATIVE={discrepancy:.12g}", flush=True)
        D, state = build_library(solver, homogeneous, baseline, dz, scale, hashes,
                                 args.resume)
        amplitude = amplitude_energy(D, sim_scale, on, H, cal_indices, target,
                                     rule, args.resume)
        add = additivity(solver, mesh, ids, dz, scale, D, on, sim_ref, args.resume)
        null = null_test(D, ids, old_null, real_ref, real, on, H, sim_ref,
                         args.resume)
        result = {"status": "COMPLETE", "scale_s": scale,
                  "definition": DEFINITION, "n": N, "amplitude": amplitude,
                  "additivity": add, "offset_null": null,
                  "fem_vs_sim_uref_relative": discrepancy,
                  "resumed": bool(state["resumed"]),
                  "resume_count": int(state["resume_count"]),
                  "model_trained": False, "sealed_data_accessed": False,
                  "frozen_gates_modified": False}
        put_json(RUN / "m0b_result.json", result, args.resume)
        put_text(REPORT, report_text(scale, target, amplitude, add, null,
                                     int(state["resume_count"]), hashes), args.resume)
        status = "COMPLETE"
        print("M0b_ALL_PARTS_COMPLETE", flush=True)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print("M0b_HARD_STOP=" + error, flush=True)
        raise
    finally:
        if status == "COMPLETE":
            # Cleanup only after complete, verified final NPZ and report exist.
            hard((RUN / "library_phys.npz").is_file() and REPORT.is_file(),
                 "Cannot finalize without physical library and report")
            if state is not None:
                # Windows refuses to delete an open numpy memory-map.
                D.flush()
                D._mmap.close()
                del D
                gc.collect()
                (RUN / "partial_D.npy").unlink()
                (RUN / "checkpoint_state.json").unlink()
            outputs = {p.name: digest(p) for p in sorted(RUN.iterdir())
                       if p.is_file() and p.name != "provenance.json"}
            put_json(RUN / "provenance.json", {
                "status": status, "error": None, "script": SCRIPT,
                "script_sha256": digest(__file__), "input_sha256": hashes,
                "output_sha256": outputs,
                "report": str(REPORT.relative_to(ROOT)),
                "report_sha256": digest(REPORT),
                "library_phys_sha256": digest(RUN / "library_phys.npz"),
                "resume_occurred": bool(state["resumed"]),
                "resume_count": int(state["resume_count"]),
                "checkpoints_completed": N // CHECKPOINT_INTERVAL,
                "checkpoints_removed_after_success": True,
                "CPU_only": True, "torch_imported": False,
                "model_trained": False, "sealed_data_accessed": False,
                "frozen_gates_modified": False,
                "start_utc": started, "end_utc": utc(),
                "wall_seconds": time.perf_counter()-start_clock})
        else:
            # Preserve checkpoint + state. Never replace a successful provenance.
            if not (RUN / "failure.json").exists():
                put_json(RUN / "failure.json", {
                    "status": "HARD_STOP", "error": error,
                    "completed_rows": (state or {}).get("completed"),
                    "resume_supported": (RUN / "checkpoint_state.json").is_file(),
                    "time_utc": utc()})
    print("M0b_REPORT_SHA256=" + digest(REPORT), flush=True)
    print("M0b_PROVENANCE_SHA256=" + digest(RUN / "provenance.json"), flush=True)
    print("M0b_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
