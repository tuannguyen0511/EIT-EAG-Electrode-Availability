
from __future__ import annotations

"""M0: KTC FEM contact-drift library and prespecified validity checks.

CPU only. No training, torch, GPU, sealed EvaluationData or SIM_KTC32_V2.
The library stores unscaled finite-difference FEM responses at sigma=0.745 S/m.
Calibration independently recomputes exact FEM responses for 200 fixed entries.
"""

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "6")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
import tempfile
import time
import types
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "03_scripts/14_m0_contact_library.py"
RUN = ROOT / "04_runs/EAG_M0_contact"
REPORT = ROOT / "05_reports/M0_CONTACT_LIBRARY.md"
VENDOR = ROOT / "03_scripts/ktc_vendor"
REAL = "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData"
SIM = "02_data_sim/SIM_KTC32_V1"
N_LIBRARY = 4000
N_CHANNELS = 2356
N_ELECTRODES = 32
N_TEST = 600
Z0 = 1e-6
SIGMA_BG = 0.745
Z_LEVELS = (0.075, 5.0)
ON_CURRENT_COUNT = 284
FIXED_ADD_INDICES = (0, 800, 1600, 2400, 3200)
N_CALIBRATION = 200
TOL_RANGE = 0.02
CALIBRATION_TARGET_FACTOR = 1.5
EXPECTED_SHA = {
    "03_scripts/ktc_vendor/Mesh_sparse.mat":
        "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
    f"{SIM}/split.csv":
        "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
}
VENDOR_FILES = ("KTCFwd.py", "KTCMeshing.py", "KTCAux.py")


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def safe_path(relative):
    part = Path(relative)
    hard(not part.is_absolute(), f"Absolute input path prohibited: {relative}")
    path = (ROOT / part).resolve()
    hard(path.is_relative_to(ROOT.resolve()), f"Path escapes root: {relative}")
    hard(not any("evaluationdata" in x.lower() or x.lower() == "sim_ktc32_v2"
                 for x in path.parts), f"Forbidden sealed/V2 path: {relative}")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else None
    return value


def atomic_text(path, content):
    path = Path(path)
    hard(path.parent.is_dir() and not path.exists(), f"Output path unavailable: {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        hard(not path.exists(), f"Output appeared concurrently: {path}")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_text(path, json.dumps(clean(payload), ensure_ascii=False,
                                 indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    atomic_text(path, frame.to_csv(index=False, float_format="%.15g"))


def atomic_library(path, dz, responses):
    hard(not path.exists(), "Library already exists")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, dz=dz, D=responses,
                sign_convention=np.array(
                    "D=U(sigma=0.745,z0+dz)-U(sigma=0.745,z0); "
                    "dz stored unscaled; train-time sign is random +/-1; "
                    "channel order injection-major i*31+j"))
            handle.flush()
            os.fsync(handle.fileno())
        hard(not path.exists(), "Library appeared concurrently")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_figure(fig, path):
    hard(not path.exists(), f"Existing figure: {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png",
                                         delete=False) as handle:
            temporary = Path(handle.name)
        fig.savefig(temporary, format="png", dpi=300, bbox_inches="tight")
        hard(not path.exists(), f"Figure appeared concurrently: {path}")
        os.replace(temporary, path)
    finally:
        plt.close(fig)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def split_test_ids():
    path = safe_path(f"{SIM}/split.csv")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        hard(reader.fieldnames == ["id", "seed", "split"], "Split header mismatch")
        records = list(reader)
    hard(len(records) == 6000, "Split must contain 6000 samples")
    ids = [int(item["id"]) for item in records]
    hard(len(set(ids)) == 6000 and all(0 <= i <= 999999 for i in ids),
         "Split IDs invalid/duplicated")
    test_ids = sorted(int(item["id"]) for item in records
                      if item["split"].strip().lower() == "test")
    hard(len(test_ids) == N_TEST, "Exactly 600 test samples required")
    hard(sum(item["split"].strip().lower() == "train" for item in records) == 4800
         and sum(item["split"].strip().lower() == "val" for item in records) == 600,
         "Train/val partition mismatch")
    return test_ids


def sample_path(sid):
    return safe_path(f"{SIM}/sample_{int(sid):06d}.mat")


def read_sample(sid, include_gt):
    path = sample_path(sid)
    names = ("U", "Uref", "gt") if include_gt else ("U", "Uref")
    data = loadmat(path, variable_names=names)
    hard(all(k in data for k in names), f"Missing sample field {sid}")
    u = np.asarray(data["U"], dtype=np.float64).reshape(-1)
    ref = np.asarray(data["Uref"], dtype=np.float64).reshape(-1)
    hard(u.shape == ref.shape == (N_CHANNELS,) and
         np.isfinite(u).all() and np.isfinite(ref).all(),
         f"SIM sample voltage invalid: {sid}")
    if not include_gt:
        return u, ref, None
    gt = np.asarray(data["gt"])
    hard(gt.shape == (256, 256) and np.isfinite(gt).all() and
         np.isin(gt, (0, 1, 2)).all(), f"SIM gt invalid: {sid}")
    return u, ref, gt.astype(np.uint8)


def scale_reference(reference):
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    hard(ref.shape == (N_CHANNELS,) and np.isfinite(ref).all(), "Invalid Uref")
    maximum = float(np.max(np.abs(ref)))
    hard(maximum > 0, "Zero reference")
    return np.maximum(np.abs(ref), 0.05 * maximum)


def load_protocol_and_real():
    data = loadmat(safe_path(f"{REAL}/ref.mat"),
                   variable_names=("Injref", "Mpat", "Uelref"))
    inj = np.asarray(data["Injref"], dtype=np.float64)
    mpat = np.asarray(data["Mpat"], dtype=np.float64)
    reference = np.asarray(data["Uelref"], dtype=np.float64).reshape(-1)
    hard(inj.shape == (32, 76) and mpat.shape == (32, 31) and
         reference.shape == (N_CHANNELS,), "Real KTC protocol dimensions mismatch")
    hard(np.isfinite(inj).all() and np.isfinite(mpat).all() and
         np.isfinite(reference).all(), "Nonfinite real reference/protocol")
    real = {}
    for p in range(1, 5):
        r = loadmat(safe_path(f"{REAL}/data{p}.mat"),
                    variable_names=("Uel", "Inj", "Mpat"))
        hard(np.array_equal(r["Inj"], inj) and np.array_equal(r["Mpat"], mpat),
             f"Phantom {p}: unexpected measurement protocol")
        val = np.asarray(r["Uel"], dtype=np.float64).reshape(-1)
        hard(val.shape == (N_CHANNELS,) and np.isfinite(val).all(),
             f"Phantom {p}: invalid voltages")
        real[p] = val
    return inj, mpat, reference, real


def design_current(inj, mpat):
    overlap = np.zeros(N_CHANNELS, dtype=bool)
    A = np.zeros((N_CHANNELS, 32), dtype=np.float64)
    for i in range(76):
        current = np.flatnonzero(inj[:, i])
        hard(len(current) == 2 and np.all(current % 2 == 0),
             f"Injection {i}: must involve two odd electrodes")
        for j in range(31):
            measured = np.flatnonzero(mpat[:, j])
            hard(len(measured) == 2, f"Measurement {j}: not a pair")
            for e in set(current) & set(measured):
                index = i * 31 + j
                overlap[index] = True
                A[index, e] = mpat[e, j] * inj[e, i]
    injectors = np.arange(0, 32, 2)
    H = A[overlap][:, injectors]
    hard(int(overlap.sum()) == ON_CURRENT_COUNT, "On-current count not 284")
    hard(H.shape == (284, 16) and
         np.linalg.matrix_rank(H, tol=1e-12) == 16,
         "Injecting-electrode offset model rank is not 16")
    hard(not np.any(A[:, 1::2]), "Even electrode injection columns not zero")
    hard(np.isfinite(H).all(), "Nonfinite offset model")
    return overlap, H


def project_offsets(H, signal, on_current):
    signal = np.asarray(signal, dtype=np.float64)
    y = signal[on_current]
    coefficients, *_ = np.linalg.lstsq(H, y, rcond=None)
    predicted = H @ coefficients
    hard(coefficients.shape == (16,) and np.isfinite(coefficients).all(),
         "Offset coefficient fit invalid")
    return coefficients, predicted


def offset_r2(H, signal, on_current):
    y = np.asarray(signal, dtype=np.float64)[on_current]
    _, pred = project_offsets(H, signal, on_current)
    sst = float(np.sum((y-y.mean())**2))
    hard(sst > 1e-28, "Undefined R2: negligible response variance")
    return float(1 - np.sum((y-pred)**2)/sst)


def load_offsets():
    path = safe_path("04_runs/EAG_A1_mechanism/contact_offsets.csv")
    table = pd.read_csv(path)
    hard(len(table) == 32 and set(table.columns) >=
         {"electrode", "is_hub", "P1_delta", "P2_delta", "P3_delta", "P4_delta"},
         "A1 offset table schema mismatch")
    hard(table.electrode.astype(int).tolist() == list(range(1, 33)),
         "A1 offset electrode ordering invalid")
    for p in range(1, 5):
        hard(np.isfinite(table[f"P{p}_delta"].to_numpy(dtype=float)).all(),
             "Nonfinite A1 offsets")
    return table


def preflight():
    hard(Path(__file__).resolve() == (ROOT / SCRIPT).resolve(),
         "Run from designated 03_scripts location")
    hard(not RUN.exists() and not REPORT.exists(), "M0 run/report already exists")
    hard(REPORT.parent.is_dir(), "05_reports is missing")
    tracked = {}
    required = ["03_scripts/13_a1_protocol_mechanism.py",
                "04_runs/EAG_A1_mechanism/contact_offsets.csv",
                "03_scripts/ktc_vendor/Mesh_sparse.mat", f"{SIM}/split.csv",
                f"{REAL}/ref.mat"] + [f"{REAL}/data{p}.mat" for p in range(1, 5)]
    required += [f"03_scripts/ktc_vendor/{name}" for name in VENDOR_FILES]
    for rel in required:
        path = safe_path(rel)
        hard(path.is_file(), f"Required input missing: {rel}")
        digest = sha256(path)
        if rel in EXPECTED_SHA:
            hard(digest == EXPECTED_SHA[rel], f"Frozen input SHA mismatch: {rel}")
        tracked[rel] = digest
    test_ids = split_test_ids()
    missing = [sid for sid in test_ids if not sample_path(sid).is_file()]
    hard(not missing, f"Missing test MAT files, first IDs: {missing[:10]}")
    offsets = load_offsets()
    inj, mpat, reference, real = load_protocol_and_real()
    on_current, H = design_current(inj, mpat)
    # Reconstruct A1 unnormalised coefficients before choosing the M0 range.
    for p in range(1, 5):
        fitted, _ = project_offsets(H, real[p]-reference, on_current)
        recorded = offsets[f"P{p}_delta"].to_numpy(dtype=float)[::2]
        error = float(np.max(np.abs(fitted-recorded)))
        hard(np.allclose(fitted, recorded, rtol=1e-8, atol=1e-12),
             f"A1 raw offset agreement failed P{p}: {error}")
    print("M0_PREFLIGHT_SHA256_PASS", flush=True)
    print("M0_OFFSET_DESIGN_RANK_16_PASS", flush=True)
    print("M0_A1_RAW_OFFSET_EQUIVALENCE_PASS", flush=True)
    print("M0_TEST_METADATA_600_PASS", flush=True)
    return tracked, test_ids, inj, mpat, reference, real, on_current, H


def load_vendor():
    """Audited A1/S04 workaround for the unused optional KTCcircmesh import."""
    sys.path.insert(0, str(VENDOR))
    if importlib.util.find_spec("KTCcircmesh") is None:
        source = (VENDOR / "KTCMeshing.py").read_text(encoding="utf-8-sig")
        match = re.search(r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$", source)
        hard(match is not None, "Unexpected KTCMeshing optional import")
        hard("KTCcircmesh" not in source[:match.start()]+source[match.end():],
             "Optional KTCcircmesh actually used")
        sys.modules["KTCcircmesh"] = types.ModuleType("KTCcircmesh")
        print("M0_UNUSED_CIRCMESH_SHIM_PASS", flush=True)
    import KTCFwd
    import KTCMeshing
    return KTCFwd, KTCMeshing


def mesh_from_mat(data, suffix, KTCMeshing):
    """Exact mesh structure conversion used by audited S04 and A1."""
    if suffix:
        hkey, gkey, fkey = "H2", "g2", "elfaces2"
        ekey, nkey, tkey = "Element2E", "Node2", "Element2"
    else:
        hkey, gkey, fkey = "H", "g", "elfaces"
        ekey, nkey, tkey = "ElementE", "Node", "Element"
    H = data[hkey]
    g = data[gkey]
    elfaces = data[fkey][0].tolist()
    element_t = data[tkey]["Topology"].tolist()
    for k in range(len(element_t)):
        element_t[k] = element_t[k][0].flatten()
    element_e = data[ekey].tolist()
    for k in range(len(element_e)):
        if len(element_e[k][0]) > 0:
            v = element_e[k][0][0]
            element_e[k] = [v[0], v[1:len(v)]]
        else:
            element_e[k] = []
    node_c = data[nkey]["Coordinate"]
    node_e = data[nkey]["ElementConnection"]
    nodes = [KTCMeshing.NODE(coord[0].flatten(), []) for coord in node_c]
    for k in range(node_c.shape[0]):
        nodes[k].ElementConnection = node_e[k][0].flatten()
    elements = [KTCMeshing.ELEMENT(ind, []) for ind in element_t]
    for k in range(len(element_t)):
        elements[k].Electrode = element_e[k]
    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)


def forward(solver, sigma, z):
    """Full CEM FEM forward solve without changing caller inputs."""
    conductivity = np.asarray(sigma, dtype=np.float64).reshape(-1, 1).copy()
    contact = np.asarray(z, dtype=np.float64).reshape(32, 1).copy()
    hard(np.isfinite(conductivity).all() and (conductivity > 0).all(),
         "Invalid conductivity")
    hard(np.isfinite(contact).all() and (contact >= Z0).all(),
         "Contact z cannot fall below z0")
    output = np.asarray(solver.SolveForward(conductivity, contact),
                        dtype=np.float64).reshape(-1)
    hard(output.shape == (N_CHANNELS,) and np.isfinite(output).all(),
         "Full FEM solution invalid")
    return output


def boundary_segments(mesh2, solver):
    """Second-order boundary quadrature matching the vendor CEM solve."""
    segment = defaultdict(list)
    lengths = np.zeros(32, dtype=np.float64)
    g = np.asarray(mesh2.g, dtype=np.float64)
    for element in mesh2.Element:
        if len(element.Electrode) == 0:
            continue
        e = int(element.Electrode[0])
        ind = np.asarray(element.Electrode[1], dtype=int).reshape(-1)
        hard(0 <= e < 32 and ind.shape == (3,), "Electrode segment metadata invalid")
        a, b, c = g[ind]
        quad = np.asarray(solver.bound_quad2(np.vstack((a,b,c))), dtype=float)
        length = float(solver.electrlen(np.vstack((a,c))))
        hard(quad.shape == (3,3) and length > 0 and
             abs(float(quad.sum())-length) <= max(1e-10, 1e-5*length),
             "Electrode boundary integral inconsistent")
        segment[e].append((ind, quad))
        lengths[e] += length
    hard(len(segment) == 32 and (lengths > 0).all(),
         "All 32 electrode segments required")
    return segment


def contact_jacobian(solver, segments, z):
    """A1 analytic CEM dU/dz, useful for independent finite-difference QA."""
    lu = splu(solver.A.tocsc())
    Q = np.asarray(solver.QC, dtype=float)
    theta = np.asarray(solver.theta, dtype=float)
    n = int(solver.ng2)
    hard(Q.shape == (31, n+31) and theta.shape == (n+31, 76),
         "KTC adjoint dimensions invalid")
    psi = lu.solve(Q.T, trans="T")
    C = np.asarray(solver.C, dtype=float)
    e_theta = C @ theta[n:, :]
    e_psi = C @ psi[n:, :]
    Jz = np.zeros((76,31,32), dtype=np.float64)
    for e, pieces in segments.items():
        derivative = np.zeros((31,76), dtype=float)
        for indices, quad in pieces:
            td = theta[indices, :] - e_theta[e][None, :]
            pd = psi[indices, :] - e_psi[e][None, :]
            derivative += pd.T @ quad @ td
        Jz[:,:,e] = derivative.T / (float(z[e])**2)
    result = Jz.reshape(N_CHANNELS,32)
    hard(np.isfinite(result).all(), "Contact Jacobian nonfinite")
    return result


def jacobian_check(solver, sigma, baseline, mesh2):
    segments = boundary_segments(mesh2, solver)
    Jz = contact_jacobian(solver, segments, np.full(32, Z0))
    step = 1e-8
    perturb = np.full(32, Z0)
    perturb[0] += step
    actual = forward(solver, sigma, perturb) - baseline
    pred = Jz[:,0] * step
    relative_error = float(np.linalg.norm(actual-pred)/
                           max(float(np.linalg.norm(actual)),1e-20))
    hard(relative_error < 0.15, f"Contact Jacobian finite-difference QA failed: {relative_error}")
    print(f"M0_CONTACT_JACOBIAN_FD_ERROR={relative_error:.12g}", flush=True)
    return relative_error


def sample_drift(n=N_LIBRARY):
    rng = np.random.default_rng(2027)
    common_on = rng.random(n) < 0.7
    common = np.where(common_on, 10.0**rng.uniform(-5,-1.5,size=n), 0.)
    individual_on = rng.random((n,32)) < 0.3
    individual = np.where(individual_on,
                          10.0**rng.uniform(-5,-1.5,size=(n,32)), 0.)
    dz = common[:,None] + individual
    hard(dz.shape == (n,32) and np.isfinite(dz).all() and (dz >= 0).all(),
         "Drift sampling invalid")
    return dz, common, individual_on


def library_responses(solver, homogeneous, baseline, dz, on_current):
    D = np.empty((N_LIBRARY,N_CHANNELS), dtype=np.float64)
    fractions = np.empty(N_LIBRARY, dtype=float)
    for i in range(N_LIBRARY):
        D[i] = forward(solver, homogeneous, Z0+dz[i]) - baseline
        energy = float(D[i] @ D[i])
        fractions[i] = (float(D[i,on_current] @ D[i,on_current])/energy
                        if energy > 0 else 0.)
        if (i+1)%100 == 0 or i+1 == N_LIBRARY:
            print(f"M0_LIBRARY_PROGRESS={i+1}/{N_LIBRARY}", flush=True)
    hard(np.isfinite(D).all() and np.isfinite(fractions).all(),
         "Nonfinite library responses")
    hard(D.shape == (4000,2356), "Library shape mismatch")
    atomic_library(RUN/"library.npz", dz, D)
    summary = {
        "n": N_LIBRARY, "rng_seed": 2027, "dz_unit": "ohm*m^2",
        "common_drift_probability": 0.7, "individual_drift_probability": 0.3,
        "common_drift_applied_fraction": float(np.mean(common > 0)),
        "individual_drift_applied_fraction": float(np.mean(individual_on)),
        "dz_min": float(np.min(dz)), "dz_median": float(np.median(dz)),
        "dz_p95": float(np.percentile(dz,95)), "dz_max": float(np.max(dz)),
        "energy_on_current_median": float(np.median(fractions)),
        "energy_on_current_p05": float(np.percentile(fractions,5)),
        "energy_on_current_p95": float(np.percentile(fractions,95)),
        "zero_response_count": int(np.count_nonzero(~np.any(D != 0,axis=1))),
        "library_sha256": sha256(RUN/"library.npz"),
    }
    write_json(RUN/"library_summary.json",summary)
    print("M0_PART_1_COMPLETE",flush=True)
    return D,summary


def gt_to_mesh(gt, nodes):
    """Nearest-pixel lookup with the exact pixel-center convention in M0."""
    g = np.asarray(nodes,dtype=float)
    hard(g.ndim == 2 and g.shape[1] == 2, "Mesh node coordinates invalid")
    pitch = 0.23/256.
    col = np.rint((g[:,0]+0.115)/pitch - 0.5).astype(np.int64)
    row = np.rint((0.115-g[:,1])/pitch - 0.5).astype(np.int64)
    hard(np.all((col >= -1)&(col <= 256)&(row >= -1)&(row <= 256)),
         "Unexpected mesh nodes outside image coordinates")
    col = np.clip(col,0,255)
    row = np.clip(row,0,255)
    labels = gt[row,col]
    conductivity = np.full(len(labels), SIGMA_BG,dtype=np.float64)
    conductivity[labels == 1] = Z_LEVELS[0]
    conductivity[labels == 2] = Z_LEVELS[1]
    return conductivity.reshape(-1,1)


def additivity(solver, mesh_nodes, test_ids, dz, D, on_current,
               first_ref, manifest):
    records = []
    for ii,sid in enumerate(test_ids[:50],1):
        u, ref, gt = read_sample(sid, include_gt=True)
        manifest[sid] = sha256(sample_path(sid))
        hard(np.array_equal(ref,first_ref), f"SIM Uref differs sample {sid}")
        conductivity = gt_to_mesh(gt,mesh_nodes)
        baseline = forward(solver,conductivity,np.full(32,Z0))
        for index in FIXED_ADD_INDICES:
            obj = forward(solver,conductivity,Z0+dz[index]) - baseline
            denominator = float(np.linalg.norm(obj))
            denominator_on = float(np.linalg.norm(obj[on_current]))
            hard(denominator > 1e-20 and denominator_on > 1e-20,
                 f"Undefined additivity response for sample {sid}, library {index}")
            error = float(np.linalg.norm(obj-D[index])/denominator)
            error_on = float(np.linalg.norm(obj[on_current]-D[index,on_current])/
                             denominator_on)
            records.append({"sample_id":sid,"library_index":index,
                            "relative_error":error,"relative_error_oncurrent":error_on})
        if ii%10==0:
            print(f"M0_ADDITIVITY_PROGRESS={ii}/50",flush=True)
    hard(len(records)==250,"Expected 250 additivity comparisons")
    write_csv(RUN/"additivity.csv",records)
    frame = pd.DataFrame(records)
    result = {"n_samples":50,"n_library_indices":5,"n_pairs":250,
              "indices":list(FIXED_ADD_INDICES),
              "median":float(frame.relative_error.median()),
              "p95":float(frame.relative_error.quantile(0.95)),
              "max":float(frame.relative_error.max()),
              "median_oncurrent":float(frame.relative_error_oncurrent.median()),
              "p95_oncurrent":float(frame.relative_error_oncurrent.quantile(0.95)),
              "max_oncurrent":float(frame.relative_error_oncurrent.max()),
              "additivity_pass_median_lt_0p1":bool(frame.relative_error.median()<0.1),
              "additivity_oncurrent_pass_median_lt_0p1":
                  bool(frame.relative_error_oncurrent.median()<0.1)}
    write_json(RUN/"additivity_summary.json",result)
    print(f"M0_ADDITIVITY_MEDIAN={result['median']:.12g}",flush=True)
    print("M0_PART_2_COMPLETE",flush=True)
    return result


def offset_amplitudes(signals, H, on_current):
    """Vectorised 16-parameter least squares, one row per 2356-voltage vector."""
    X = np.asarray(signals,dtype=np.float64)
    hard(X.ndim == 2 and X.shape[1] == N_CHANNELS,"Offset vector shape invalid")
    coefficients = np.linalg.lstsq(H,X[:,on_current].T,rcond=None)[0].T
    hard(coefficients.shape == (len(X),16) and np.isfinite(coefficients).all(),
         "Offset batch fit invalid")
    return np.max(np.abs(coefficients),axis=1)


def real_scale(reference,real,H,on_current):
    scale = scale_reference(reference)
    records = []
    for p in range(1,5):
        raw = real[p]-reference
        raw_delta,_=project_offsets(H,raw,on_current)
        norm = raw/scale
        norm_delta,_=project_offsets(H,norm,on_current)
        for idx,e in enumerate(range(1,33,2)):
            records.append({"phantom":p,"injecting_electrode":e,
                            "offset_raw":float(raw_delta[idx]),
                            "offset_normalized":float(norm_delta[idx])})
    table=pd.DataFrame(records)
    write_csv(RUN/"real_offset_refit.csv",table)
    a_real=float(table.offset_normalized.abs().max())
    hard(a_real>0 and math.isfinite(a_real),"A_real invalid")
    return a_real,table


def calibrate_range(solver,homogeneous,baseline,dz,D,sim_ref,
                    real_ref,real,H,on_current):
    a_real,real_table=real_scale(real_ref,real,H,on_current)
    sim_scale=scale_reference(sim_ref)
    raw_amplitudes=offset_amplitudes(D/sim_scale[None,:],H,on_current)
    raw_p95=float(np.percentile(raw_amplitudes,95))
    hard(raw_p95>0,"Unscaled library amplitude is zero")
    target=CALIBRATION_TARGET_FACTOR*a_real
    rng=np.random.default_rng(2027)
    indices=np.sort(rng.choice(N_LIBRARY,size=N_CALIBRATION,replace=False))
    calibration_dz=dz[indices]
    evaluations=[]

    def exact_p95(scale):
        amps=np.empty(N_CALIBRATION,dtype=float)
        for i in range(N_CALIBRATION):
            response=(forward(solver,homogeneous,Z0+scale*calibration_dz[i])
                      -baseline)
            coefficients,_=project_offsets(H,response/sim_scale,on_current)
            amps[i]=float(np.max(np.abs(coefficients)))
        value=float(np.percentile(amps,95))
        evaluations.append({"evaluation":len(evaluations)+1,
                            "scale":float(scale),"p95":value,
                            "relative_to_target":float(value/target-1)})
        print(f"M0_RANGE_EVALUATION={len(evaluations)} "
              f"s={scale:.12g} p95={value:.12g} "
              f"relative_error={abs(value/target-1):.5g}",flush=True)
        return value

    low=0.
    high=max(target/raw_p95,1e-10)
    high_value=exact_p95(high)
    for _ in range(20):
        if high_value>=target:
            break
        low=high
        high*=2
        high_value=exact_p95(high)
    hard(high_value>=target,"Could not bracket scale on exact FEM responses")
    best_scale=high
    best_value=high_value
    for _ in range(25):
        if abs(best_value/target-1)<=TOL_RANGE:
            break
        mid=0.5*(low+high)
        hard(mid>0,"Degenerate range interval")
        value=exact_p95(mid)
        if abs(value/target-1)<abs(best_value/target-1):
            best_scale,best_value=mid,value
        if value<target:
            low=mid
        else:
            high=mid
    hard(abs(best_value/target-1)<=TOL_RANGE,
         f"Bisection failed 2% exact FEM tolerance: {best_value/target-1}")
    # Avoid hidden substitution of the original unscaled library by the
    # nonlinearly recomputed calibration responses. Part 4 explicitly uses s*D.
    scaled_linear_p95=float(np.percentile(best_scale*raw_amplitudes,95))
    result={"scale_s":float(best_scale),"A_real":a_real,
            "target_factor":CALIBRATION_TARGET_FACTOR,
            "target_p95":target,"exact_recomputed_p95_200":best_value,
            "relative_range_error":abs(best_value/target-1),
            "tolerance":TOL_RANGE,"calibration_indices":indices.tolist(),
            "calibration_seed":2027,"calibration_size":N_CALIBRATION,
            "bisection_evaluations":len(evaluations),
            "unscaled_library_p95":raw_p95,
            "linear_sD_library_p95":scaled_linear_p95,
            "unscaled_library_percentiles":{
                str(q):float(np.percentile(raw_amplitudes,q))
                for q in (0,5,25,50,75,95,99,100)},
            "note":"s calibrated from recomputed FEM for 200 fixed entries. "
                   "Part 4 uses s*D as explicitly prescribed; it is a linear "
                   "amplitude scaling of stored unscaled FEM responses, not "
                   "the full FEM response at z0+s*dz."}
    write_json(RUN/"range_rule.json",result)
    write_csv(RUN/"range_bisection.csv",evaluations)
    write_csv(RUN/"library_offset_amplitudes.csv",[
        {"library_index":i,"raw_a":float(v),
         "scaled_linear_a":float(best_scale*v)}
        for i,v in enumerate(raw_amplitudes)])
    print(f"M0_RANGE_S={best_scale:.12g}",flush=True)
    print("M0_PART_3_COMPLETE",flush=True)
    return result


def null_evaluation(test_ids,D,range_rule,sim_ref,real_ref,real,H,
                    on_current,manifest):
    # Reuse fixed seeded, object-only test samples; no model inference or GT.
    sim_scale=scale_reference(sim_ref)
    real_scale_values=scale_reference(real_ref)
    rng=np.random.default_rng(7)
    indices=rng.integers(0,N_LIBRARY,size=N_TEST)
    signs=rng.choice([-1,1],size=N_TEST)
    result=[]
    object_scores=np.empty(N_TEST,dtype=float)
    augmented_scores=np.empty(N_TEST,dtype=float)
    for j,sid in enumerate(test_ids):
        u,ref,_=read_sample(sid,include_gt=False)
        hard(np.array_equal(ref,sim_ref),f"SIM Uref differs sample {sid}")
        manifest[sid]=sha256(sample_path(sid))
        x=(u-ref)/sim_scale
        aug=x+signs[j]*range_rule["scale_s"]*D[indices[j]]/sim_scale
        object_scores[j]=offset_r2(H,x,on_current)
        augmented_scores[j]=offset_r2(H,aug,on_current)
        result.append({"sample_id":sid,"r2_object":object_scores[j],
                       "r2_object_plus_contact":augmented_scores[j],
                       "library_index":int(indices[j]),"sign":int(signs[j])})
        if (j+1)%100==0:
            print(f"M0_NULL_PROGRESS={j+1}/600",flush=True)
    write_csv(RUN/"offset_null.csv",result)
    percentiles={}
    for p in range(1,5):
        real_x=(real[p]-real_ref)/real_scale_values
        score=offset_r2(H,real_x,on_current)
        percentile=100*float(np.mean(object_scores<=score))
        percentiles[f"P{p}"]={"r2":score,
            "percentile_in_sim_object_null_weak":percentile,
            "fraction_sim_object_greater_equal":float(np.mean(object_scores>=score))}
    summary={"n_sim_test":N_TEST,"rng_seed":7,
             "augmentation":"object normalized voltage + random sign*s*D/s_ref_sim",
             "scale_source":"range_rule.json",
             "object_only":distribution(object_scores),
             "object_plus_contact":distribution(augmented_scores),
             "real_phantoms":percentiles,
             "percentile_definition":"100*mean(R2_object_sim <= R2_real)",
             "design_rank":16}
    write_json(RUN/"offset_null_summary.json",summary)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.hist(object_scores,bins=35,alpha=0.50,density=True,label="SIM objects only")
    ax.hist(augmented_scores,bins=35,alpha=0.50,density=True,
            label="SIM objects + random sign × sD")
    for name,data in percentiles.items():
        ax.axvline(data["r2"],lw=1.6,label=f"{name} R²={data['r2']:.3f}")
    ax.set(xlabel="In-sample R² of 16-parameter injecting-electrode offsets",
           ylabel="Density",title="M0: object-only offset null and contact augmentation")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8,ncol=2)
    fig.tight_layout()
    save_figure(fig,RUN/"fig_offset_null.png")
    print("M0_PART_4_COMPLETE",flush=True)
    return summary


def distribution(values):
    x=np.asarray(values,dtype=float)
    hard(x.ndim==1 and np.isfinite(x).all() and len(x)>0,
         "Invalid distribution")
    return {"n":len(x),"mean":float(np.mean(x)),"median":float(np.median(x)),
            "p05":float(np.percentile(x,5)),"p95":float(np.percentile(x,95)),
            "min":float(np.min(x)),"max":float(np.max(x))}


def markdown_report(library,add,range_rule,null,baseline_mismatch,qa,manifest):
    def fmt(x):
        return f"{float(x):.7g}"
    lines=["# M0: FEM contact-drift library and validity checks","",
           "**Scope:** CPU only. Exploratory physics augmentation; no network trained.",
           "KTC2023 protocol: 32 electrodes, 76 injections × 31 measurements; "
           "284 on-current channels. All inputs are read-only.","",
           "## 1. Homogeneous FEM contact response library","",
           "- 4000 independent drift draws, seed 2027; baseline conductivity 0.745 S/m; "
           "z0=1e-6 ohm m² on all electrodes.",
           "- Each common drift active with probability 0.7; each per-electrode drift "
           "active independently with probability 0.3; active amplitudes are "
           "10^Uniform(-5,-1.5) ohm m².",
           "- `library.npz` stores **unscaled** dz and exact homogeneous FEM "
           "D=U(z0+dz)-U(z0), float64, injection-major. ± sign drawn at training time.",
           f"- dz median={fmt(library['dz_median'])}, p95={fmt(library['dz_p95'])}, "
           f"max={fmt(library['dz_max'])} ohm m².",
           f"- On-current energy fraction median={fmt(library['energy_on_current_median'])}, "
           f"p05={fmt(library['energy_on_current_p05'])}, "
           f"p95={fmt(library['energy_on_current_p95'])}.",
           f"- Unscaled homogeneous reference vs SIM Uref relative discrepancy: "
           f"{fmt(baseline_mismatch)} (descriptive, no assumed threshold).",
           f"- Contact-Jacobian finite-difference QA relative error: {fmt(qa)}.","",
           "## 2. Object additivity check (50 samples × 5 fixed library entries)","",
           "| Domain | Median relative error | p95 | Maximum | Criterion |","|---|---:|---:|---:|---|",
           f"| All channels | {fmt(add['median'])} | {fmt(add['p95'])} | "
           f"{fmt(add['max'])} | median < 0.1: {add['additivity_pass_median_lt_0p1']} |",
           f"| On-current | {fmt(add['median_oncurrent'])} | {fmt(add['p95_oncurrent'])} | "
           f"{fmt(add['max_oncurrent'])} | median < 0.1: {add['additivity_oncurrent_pass_median_lt_0p1']} |",
           "", "Object FEM conductivity maps use nearest-pixel gt labels "
           "0→0.745, 1→0.075 and 2→5 S/m. Additivity flags are diagnostics; "
           "failure is not silently treated as success.","",
           "## 3. Fixed amplitude range rule","",
           "- Network input normalization uses max(abs(Uref), 0.05 max(abs(Uref))) "
           "channelwise, with SIM Uref for library/SIM and real Uelref for real.",
           "- Real offset coefficients were refit after normalization on the "
           "284 on-current channels, using 16 injecting-electrode columns; "
           "see `real_offset_refit.csv`.",
           f"- A_real={fmt(range_rule['A_real'])}; target 1.5 A_real="
           f"{fmt(range_rule['target_p95'])}.",
           f"- Selected s={fmt(range_rule['scale_s'])}; exact 200-FEM-recomputed "
           f"p95={fmt(range_rule['exact_recomputed_p95_200'])}; "
           f"relative error={fmt(range_rule['relative_range_error'])} (≤2%).",
           f"- Stored linear sD library p95={fmt(range_rule['linear_sD_library_p95'])}; "
           "this differs from exact FEM at z0+s dz if response is nonlinear.","",
           "## 4. Offset-fit null and real phantoms","",
           "| Cohort | n | Mean R² | Median R² | 95th percentile |","|---|---:|---:|---:|---:|",
           *[f"| {label} | {null[key]['n']} | {fmt(null[key]['mean'])} | "
             f"{fmt(null[key]['median'])} | {fmt(null[key]['p95'])} |"
             for label,key in (("SIM objects", "object_only"),
                               ("SIM objects + random sign sD", "object_plus_contact"))],
           "", "| Real | R² | Percentile in object-only SIM null |","|---|---:|---:|",
           *[f"| {key} | {fmt(v['r2'])} | "
             f"{fmt(v['percentile_in_sim_object_null_weak'])}% |"
             for key,v in null["real_phantoms"].items()],"",
           "The empirical percentile is 100 × fraction of the 600 object-only "
           "SIM R² scores no greater than the real R². All R² values are "
           "in-sample descriptive fits; they do not establish causality.","",
           "## Provenance and restrictions","",
           f"- Test sample MAT files hashed individually: {len(manifest)}; all "
           "600 used only for M0 validity/null checks, never training.",
           "- Bisection was the sole rule used to choose scale s, "
           "with 200 fixed random library entries and 2% tolerance.",
           "- No EvaluationData* or SIM_KTC32_V2 access; GPU disabled and torch not imported.",
           "- No frozen gate/model was modified.","",
           "No model trained; range rule fixed before any training; Director decides.",""]
    return "\n".join(lines)


def self_test():
    # No repository data required and no output written.
    rng=np.random.default_rng(123)
    H=rng.normal(size=(284,16))
    on=np.zeros(N_CHANNELS,dtype=bool)
    on[:284]=True
    y=H@np.arange(16,dtype=float)
    signal=np.zeros(N_CHANNELS,dtype=float)
    signal[on]=y
    b,pred=project_offsets(H,signal,on)
    hard(np.allclose(b,np.arange(16)) and np.allclose(pred,y),
         "Synthetic 16-channel offsets failed")
    hard(abs(offset_r2(H,signal,on)-1)<1e-12,"Synthetic R2 failed")
    gt=np.zeros((256,256),dtype=np.uint8)
    gt[128,128]=1
    x=-0.115+(128+0.5)*0.23/256
    y=+0.115-(128+0.5)*0.23/256
    sig=gt_to_mesh(gt,np.array([[x,y]]))
    hard(sig.shape==(1,1) and sig[0,0]==0.075,"Pixel mapping failed")
    dz,common,individual=sample_drift(10)
    hard(dz.shape==(10,32) and np.all(dz>=0),"Drift shape failed")
    hard(np.array_equal(dz, sample_drift(10)[0]),
         "Drift seed reproducibility failed")
    print("M0_SYNTHETIC_SELF_TEST_PASS",flush=True)
    print("M0_NO_FILES_MODIFIED",flush=True)


def main():
    parser=argparse.ArgumentParser(description="M0 CPU FEM contact library")
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    started=now_utc()
    clock=time.perf_counter()
    hashes,test_ids,inj,mpat,real_ref,real,on_current,H=preflight()
    if args.preflight:
        print("M0_READ_ONLY_PREFLIGHT_PASS",flush=True)
        print("M0_NO_FILES_MODIFIED",flush=True)
        return
    RUN.mkdir(parents=True,exist_ok=False)
    status="HARD_STOP"
    error=None
    manifest={}
    diagnostics={}
    try:
        KTCFwd,KTCMeshing=load_vendor()
        mesh_data=loadmat(safe_path("03_scripts/ktc_vendor/Mesh_sparse.mat"))
        mesh=mesh_from_mat(mesh_data,"",KTCMeshing)
        mesh2=mesh_from_mat(mesh_data,"2",KTCMeshing)
        n=len(mesh.g)
        hard(n>0 and len(mesh2.elfaces)==32,"Unexpected FEM geometry")
        solver=KTCFwd.EITFEM(mesh2,inj,mpat,np.ones((31,76),bool))
        homogeneous=np.full((n,1),SIGMA_BG,dtype=np.float64)
        base=forward(solver,homogeneous,np.full(32,Z0))
        qa=jacobian_check(solver,homogeneous,base,mesh2)
        # Verify the simulation Uref identity at the start, then on each read.
        first_u,first_ref,_=read_sample(test_ids[0],include_gt=False)
        hard(first_u.shape==(2356,),"Invalid first SIM voltage")
        manifest[test_ids[0]]=sha256(sample_path(test_ids[0]))
        mismatch=float(np.linalg.norm(base-first_ref)/
                       max(np.linalg.norm(first_ref),1e-20))
        print(f"M0_FEM_VS_SIM_UREF_RELATIVE={mismatch:.12g}",flush=True)
        dz,common,individual=sample_drift()
        D,library=library_responses(solver,homogeneous,base,dz,on_current)
        add=additivity(solver,mesh.g,test_ids,dz,D,on_current,first_ref,manifest)
        rule=calibrate_range(solver,homogeneous,base,dz,D,first_ref,
                             real_ref,real,H,on_current)
        null=null_evaluation(test_ids,D,rule,first_ref,real_ref,real,
                             H,on_current,manifest)
        hard(len(manifest)==600,"All 600 test MAT inputs must be recorded")
        manifest_rows=[{"sample_id":int(sid),"path":f"{SIM}/sample_{sid:06d}.mat",
                        "sha256":digest}
                       for sid,digest in sorted(manifest.items())]
        write_csv(RUN/"sim_test_manifest.csv",manifest_rows)
        report=markdown_report(library,add,rule,null,mismatch,qa,manifest)
        atomic_text(REPORT,report)
        diagnostics={"library":library,"additivity":add,"range":rule,
                     "offset_null":null,"jacobian_FD_relative_error":qa,
                     "fem_vs_sim_uref_relative":mismatch,
                     "sim_test_manifest_sha256":sha256(RUN/"sim_test_manifest.csv"),
                     "model_trained":False,"frozen_gates_modified":False,
                     "sealed_data_accessed":False}
        write_json(RUN/"m0_result.json",diagnostics)
        status="COMPLETE"
        print("M0_ALL_PARTS_COMPLETE",flush=True)
    except Exception as exc:
        error=f"{type(exc).__name__}: {exc}"
        print("M0_HARD_STOP="+error,flush=True)
        raise
    finally:
        hashes.update({f"{SIM}/sample_{sid:06d}.mat":digest
                       for sid,digest in sorted(manifest.items())})
        outputs={p.name:sha256(p) for p in sorted(RUN.iterdir())
                 if p.is_file() and p.name!="provenance.json"}
        write_json(RUN/"provenance.json",{
            "status":status,"error":error,"script":SCRIPT,
            "script_sha256":sha256(__file__),"input_sha256":hashes,
            "output_sha256":outputs,"report":str(REPORT.relative_to(ROOT)),
            "report_sha256":sha256(REPORT) if REPORT.is_file() else None,
            "CPU_only":True,"torch_imported":False,"training_performed":False,
            "frozen_gates_modified":False,"sealed_data_accessed":False,
            "start_utc":started,"end_utc":now_utc(),
            "wall_seconds":time.perf_counter()-clock,
            "versions":{"python":sys.version,"numpy":np.__version__,
                        "scipy":scipy.__version__,"pandas":pd.__version__,
                        "matplotlib":matplotlib.__version__}})
    print("M0_REPORT_SHA256="+sha256(REPORT),flush=True)
    print("M0_PROVENANCE_SHA256="+sha256(RUN/"provenance.json"),flush=True)
    print("M0_EXECUTION_COMPLETE",flush=True)


if __name__=="__main__":
    main()
