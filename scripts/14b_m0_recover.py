
from __future__ import annotations

"""Resume M0 after the verified post-library NameError, without rebuilding FEM D.

The failed provenance is archived byte-for-byte. Recovery is append-only except
for an atomic replacement of provenance.json after all sections complete.
"""

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "6")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REL = "03_scripts/14_m0_contact_library.py"
RECOVERY_REL = "03_scripts/14b_m0_recover.py"
RUN = ROOT / "04_runs/EAG_M0_contact"
REPORT = ROOT / "05_reports/M0_CONTACT_LIBRARY.md"
FAILED_COPY = RUN / "provenance_initial_HARD_STOP.json"
SOURCE_CANONICAL_SHA = (
    "6b3c4f4b0c47586e77337f3ef031a4b8313bde347ebc492bca35f98caf8f2a4f"
)


def hard(condition, message):
    if not condition:
        raise RuntimeError("M0_RECOVERY_HARD_STOP: " + str(message))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_module():
    path = ROOT / SOURCE_REL
    hard(path.is_file(), "Original M0 source missing")
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    if canonical.startswith(b"\n"):
        canonical = canonical[1:]
    actual = hashlib.sha256(canonical).hexdigest()
    evidence = json.loads(
        (RUN / "provenance.json").read_text(encoding="utf-8")
    )
    hard(
        sha256(path) == evidence.get("script_sha256"),
        "Original M0 source differs from the executed failed run"
    )
    print("M0_RECOVERY_EXECUTED_SOURCE_SHA256_PASS", flush=True)
    spec = importlib.util.spec_from_file_location("m0_original_read_only", path)
    hard(spec is not None and spec.loader is not None, "Cannot load M0 source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hard("torch" not in sys.modules, "Torch unexpectedly imported")
    return module


def validate_previous(m0):
    hard(Path(__file__).resolve() == (ROOT / RECOVERY_REL).resolve(),
         "Recovery script must be saved in designated path")
    original = RUN / "provenance.json"
    library = RUN / "library.npz"
    hard(original.is_file() and library.is_file(),
         "Original failed provenance or completed library.npz missing")
    hard(not REPORT.exists(), "Report already exists; no overwrite")
    hard(not FAILED_COPY.exists(), "Failed provenance archive already exists")
    hard({p.name for p in RUN.iterdir() if p.is_file()} ==
         {"provenance.json", "library.npz"},
         "Unexpected files in failed run; stop rather than overwrite")
    previous = json.loads(original.read_text(encoding="utf-8"))
    hard(previous.get("status") == "HARD_STOP", "Previous run is not HARD_STOP")
    hard("name 'common' is not defined" in str(previous.get("error")),
         "Previous failure is not the expected NameError")
    hard(previous.get("script_sha256") == sha256(ROOT / SOURCE_REL),
         "Original executed M0 source SHA mismatch")
    recorded = previous.get("output_sha256", {})
    hard(set(recorded) == {"library.npz"},
         "Expected only completed library.npz before NameError")
    hard(recorded["library.npz"] == sha256(library),
         "Original library SHA256 does not match provenance")
    for rel, expected in previous.get("input_sha256", {}).items():
        path = m0.safe_path(rel)
        hard(path.is_file() and sha256(path) == expected,
             "Frozen input changed: " + rel)
    test_ids = m0.split_test_ids()
    hard(len(test_ids) == 600 and
         all(m0.sample_path(sid).is_file() for sid in test_ids),
         "Split or required sample files changed")
    with np.load(library, allow_pickle=False) as data:
        hard(set(data.files) == {"dz", "D", "sign_convention"},
             "library.npz has unexpected keys")
        dz = data["dz"]
        D = data["D"]
        sign = str(data["sign_convention"].item())
    hard(dz.shape == (4000, 32) and D.shape == (4000, 2356),
         "Unexpected library dimensions")
    hard(dz.dtype == np.float64 and D.dtype == np.float64 and
         np.isfinite(dz).all() and np.isfinite(D).all() and (dz >= 0).all(),
         "Invalid library array types or values")
    hard("unscaled" in sign and "injection-major" in sign,
         "Missing sign/scale convention")
    regenerated, common, individual = m0.sample_drift()
    hard(np.array_equal(dz, regenerated),
         "Stored dz does not reproduce seed-2027 draws exactly")
    print("M0_RECOVERY_LIBRARY_SHA256_PASS=" + sha256(library), flush=True)
    print("M0_RECOVERY_DZ_SEED_2027_IDENTITY_PASS", flush=True)
    return previous, original, test_ids, dz, D, common, individual


def archive_failed_provenance(path):
    """Create an immutable copy before replacing the original status."""
    raw = path.read_bytes()
    with FAILED_COPY.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    hard(FAILED_COPY.read_bytes() == raw, "Failed provenance copy mismatch")
    return hashlib.sha256(raw).hexdigest()


def atomic_replace_provenance(path, payload, original_hash):
    """Only existing file replaced; caller first archives its original bytes."""
    hard(sha256(path) == original_hash, "Prior provenance changed while recovering")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix="provenance_recovered.", suffix=".tmp", delete=False,
        ) as handle:
            temp = Path(handle.name)
            json.dump(m0_clean(payload), handle, ensure_ascii=False,
                      indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        hard(sha256(path) == original_hash, "Prior provenance changed before replace")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def m0_clean(value):
    if isinstance(value, dict):
        return {str(k): m0_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [m0_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return m0_clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else None
    return value


def summarize_existing_library(m0, dz, D, common, individual, on_current):
    energy = np.einsum("ij,ij->i", D, D)
    energy_on = np.einsum("ij,ij->i", D[:, on_current], D[:, on_current])
    fractions = np.divide(energy_on, energy, out=np.zeros_like(energy), where=energy > 0)
    summary = {
        "n": m0.N_LIBRARY,
        "rng_seed": 2027,
        "dz_unit": "ohm*m^2",
        "common_drift_probability": 0.7,
        "individual_drift_probability": 0.3,
        "common_drift_applied_fraction": float(np.mean(common > 0)),
        "individual_drift_applied_fraction": float(np.mean(individual)),
        "dz_min": float(np.min(dz)),
        "dz_median": float(np.median(dz)),
        "dz_p95": float(np.percentile(dz, 95)),
        "dz_max": float(np.max(dz)),
        "energy_on_current_median": float(np.median(fractions)),
        "energy_on_current_p05": float(np.percentile(fractions, 5)),
        "energy_on_current_p95": float(np.percentile(fractions, 95)),
        "zero_response_count": int(np.count_nonzero(energy == 0)),
        "library_sha256": sha256(RUN / "library.npz"),
    }
    m0.write_json(RUN / "library_summary.json", summary)
    print("M0_PART_1_RECOVERED_FROM_EXISTING_LIBRARY", flush=True)
    return summary


def resume(m0, previous, original, test_ids, dz, D, common, individual):
    started = utc()
    clock = time.perf_counter()
    original_hash = sha256(original)
    archive_hash = archive_failed_provenance(original)
    hard(archive_hash == original_hash, "Archived provenance hash mismatch")
    print("M0_FAILED_PROVENANCE_ARCHIVED_SHA256=" + archive_hash, flush=True)
    try:
        inj, mpat, real_ref, real = m0.load_protocol_and_real()
        on_current, H = m0.design_current(inj, mpat)
        offsets = m0.load_offsets()
        for p in range(1, 5):
            fitted, _ = m0.project_offsets(H, real[p]-real_ref, on_current)
            recorded = offsets[f"P{p}_delta"].to_numpy(dtype=float)[::2]
            hard(np.allclose(fitted, recorded, rtol=1e-8, atol=1e-12),
                 f"A1 raw offset coefficients changed: P{p}")
        KTCFwd, KTCMeshing = m0.load_vendor()
        mat = loadmat(m0.safe_path("03_scripts/ktc_vendor/Mesh_sparse.mat"))
        mesh = m0.mesh_from_mat(mat, "", KTCMeshing)
        mesh2 = m0.mesh_from_mat(mat, "2", KTCMeshing)
        n = len(mesh.g)
        solver = KTCFwd.EITFEM(mesh2, inj, mpat, np.ones((31, 76), bool))
        homogeneous = np.full((n, 1), m0.SIGMA_BG, dtype=np.float64)
        baseline = m0.forward(solver, homogeneous, np.full(32, m0.Z0))
        qa = m0.jacobian_check(solver, homogeneous, baseline, mesh2)
        for i in (0, 800, 3999):
            recalculated = m0.forward(solver, homogeneous, m0.Z0 + dz[i]) - baseline
            relative = float(np.linalg.norm(recalculated-D[i]) /
                             max(np.linalg.norm(D[i]), 1e-20))
            hard(relative < 1e-7, f"FEM library identity mismatch index={i}: {relative}")
            print(f"M0_LIBRARY_FEM_IDENTITY_{i}_PASS RELERR={relative:.4g}", flush=True)
        _, sim_ref, _ = m0.read_sample(test_ids[0], include_gt=False)
        manifest = {test_ids[0]: sha256(m0.sample_path(test_ids[0]))}
        mismatch = float(np.linalg.norm(baseline-sim_ref) /
                         max(np.linalg.norm(sim_ref), 1e-20))
        print(f"M0_FEM_VS_SIM_UREF_RELATIVE={mismatch:.12g}", flush=True)
        library = summarize_existing_library(m0, dz, D, common, individual, on_current)
        add = m0.additivity(solver, mesh.g, test_ids, dz, D,
                            on_current, sim_ref, manifest)
        rule = m0.calibrate_range(solver, homogeneous, baseline, dz, D,
                                  sim_ref, real_ref, real, H, on_current)
        null = m0.null_evaluation(test_ids, D, rule, sim_ref, real_ref,
                                  real, H, on_current, manifest)
        hard(len(manifest) == 600, "Expected all 600 SIM test sample SHA256 records")
        manifest_rows = [{"sample_id": int(sid),
                          "path": f"{m0.SIM}/sample_{sid:06d}.mat", "sha256": digest}
                         for sid, digest in sorted(manifest.items())]
        m0.write_csv(RUN / "sim_test_manifest.csv", manifest_rows)
        report = m0.markdown_report(library, add, rule, null, mismatch, qa, manifest)
        m0.atomic_text(REPORT, report)
        diagnostics = {"library": library, "additivity": add, "range": rule,
                       "offset_null": null, "jacobian_FD_relative_error": qa,
                       "fem_vs_sim_uref_relative": mismatch,
                       "sim_test_manifest_sha256": sha256(RUN / "sim_test_manifest.csv"),
                       "model_trained": False, "frozen_gates_modified": False,
                       "sealed_data_accessed": False,
                       "recovery": "Recovered original 4000-response library after NameError"}
        m0.write_json(RUN / "m0_result.json", diagnostics)
        input_hashes = dict(previous["input_sha256"])
        input_hashes.update({f"{m0.SIM}/sample_{sid:06d}.mat": digest
                             for sid, digest in sorted(manifest.items())})
        outputs = {p.name: sha256(p) for p in RUN.iterdir()
                   if p.is_file() and p.name != "provenance.json"}
        provenance = {
            "status": "COMPLETE", "error": None, "script": SOURCE_REL,
            "script_sha256": sha256(ROOT / SOURCE_REL),
            "recovery_script": RECOVERY_REL,
            "recovery_script_sha256": sha256(__file__),
            "recovered_library_without_regeneration": True,
            "original_failed_provenance_sha256": original_hash,
            "failed_provenance_archive": FAILED_COPY.name,
            "input_sha256": input_hashes, "output_sha256": outputs,
            "report": str(REPORT.relative_to(ROOT)), "report_sha256": sha256(REPORT),
            "CPU_only": True, "torch_imported": False,
            "training_performed": False, "frozen_gates_modified": False,
            "sealed_data_accessed": False,
            "original_run_start_utc": previous.get("start_utc"),
            "recovery_start_utc": started, "end_utc": utc(),
            "recovery_wall_seconds": time.perf_counter()-clock,
            "versions": {"python": sys.version, "numpy": np.__version__},
        }
        atomic_replace_provenance(original, provenance, original_hash)
        print("M0_REPORT_SHA256=" + sha256(REPORT), flush=True)
        print("M0_PROVENANCE_SHA256=" + sha256(original), flush=True)
        print("M0_RECOVERY_COMPLETE", flush=True)
        print("M0_EXECUTION_COMPLETE", flush=True)
    except Exception as exc:
        print("M0_RECOVERY_HARD_STOP=" + repr(exc), flush=True)
        print("M0_ORIGINAL_LIBRARY_AND_FAILED_PROVENANCE_PRESERVED", flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description="M0 continuation after post-library NameError")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    m0 = load_module()
    previous, original, test_ids, dz, D, common, individual = validate_previous(m0)
    if args.preflight:
        print("M0_RECOVERY_READ_ONLY_PREFLIGHT_PASS", flush=True)
        print("M0_NO_FILES_MODIFIED", flush=True)
        return
    resume(m0, previous, original, test_ids, dz, D, common, individual)


if __name__ == "__main__":
    main()
