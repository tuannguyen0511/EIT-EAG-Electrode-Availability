"""S03b immutable data finalization. Never modifies simulation MAT files."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import os
import re

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "02_data_sim/SIM_KTC32_V1"
RUN = ROOT / "04_runs/EAG_S03b_finalization"
REPORT = ROOT / "05_reports/S03b_full_validation.md"

GEN = ROOT / "03_scripts/03_sim_generate.m"
ENTRY = ROOT / "03_scripts/eit_eag_sim_generate.m"
PROTOCOL = ROOT / "06_prereg/PILOT_PROTOCOL_V1.md"
A3 = ROOT / "04_runs/EAG_S03a_formal_revalidation/checks.json"
REF = ROOT / (
    "01_data_real/REAL03_KTC2023/"
    "Codes_Python/Codes_Python/TrainingData/ref.mat"
)
LOG = ROOT / "05_reports/S03b_matlab_console.log"
EXIT = ROOT / "05_reports/S03b_matlab_exit_code.txt"
TIMES = DATA / "generation_times.csv"

TARGETS = {
    name: DATA / name
    for name in (
        "split.csv",
        "val_masks_v1.json",
        "class_weights_v1.json",
        "meta.json",
    )
}

GEN_SHA = (
    "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae"
)
PROTOCOL_SHA = (
    "af8f10d212dc05f72c0f3818b314786e690076eafac6cf412c8039fb250da59d"
)


def require(ok, message):
    if not ok:
        raise RuntimeError("HARD STOP: " + message)


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def json_bytes(value):
    return (
        json.dumps(
            value, ensure_ascii=False, indent=2,
            sort_keys=True, allow_nan=False
        ) + "\n"
    ).encode("utf-8")


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def recount(inj, mpat, e_off):
    disabled = np.zeros(32, dtype=bool)
    disabled[np.asarray(e_off, dtype=int) - 1] = True
    ni = int(
        (~np.any(np.abs(inj[disabled, :]) > 1e-12, axis=0)).sum()
    )
    nm = int(
        (~np.any(np.abs(mpat[disabled, :]) > 1e-12, axis=0)).sum()
    )
    return ni, ni * nm


def make_validation_masks(inj, mpat):
    rng = np.random.default_rng(7)
    masks = []

    for family in ("full", "C", "R"):
        ks = (0,) if family == "full" else (4, 8, 12)
        for k in ks:
            reps = (1,) if family == "full" else (1, 2)
            for rep in reps:
                rotation = None
                if family == "full":
                    off = []
                elif family == "C":
                    rotation = int(rng.integers(0, 32))
                    off = sorted(
                        ((rotation + j) % 32) + 1
                        for j in range(k)
                    )
                else:
                    off = sorted(
                        rng.choice(
                            np.arange(1, 33),
                            size=k,
                            replace=False,
                        ).tolist()
                    )

                ni, nv = recount(inj, mpat, off)
                masks.append({
                    "id": f"V{len(masks)+1:03d}",
                    "family": family,
                    "k": k,
                    "replicate": rep,
                    "rotation": rotation,
                    "E_off": off,
                    "N_inj": ni,
                    "N_valid": nv,
                })

    expected_off = [
        [],
        [1, 2, 31, 32],
        [21, 22, 23, 24],
        [22, 23, 24, 25, 26, 27, 28, 29],
        [1, 2, 3, 4, 29, 30, 31, 32],
        [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
        [1, 2, 3, 4, 25, 26, 27, 28, 29, 30, 31, 32],
        [2, 7, 10, 25],
        [1, 5, 15, 26],
        [8, 10, 15, 21, 28, 29, 30, 31],
        [7, 10, 14, 17, 19, 20, 28, 29],
        [3, 9, 12, 13, 16, 18, 21, 23, 24, 26, 27, 32],
        [1, 5, 6, 8, 11, 15, 18, 21, 28, 29, 30, 31],
    ]
    expected_nv = [
        2356, 1404, 1690, 968, 1012, 648, 513,
        1173, 1104, 954, 714, 352, 336,
    ]

    require(len(masks) == 13, "P7 mask count")
    for mask, off, nv in zip(masks, expected_off, expected_nv):
        require(
            mask["E_off"] == off and mask["N_valid"] == nv,
            f"P7 reproducibility mismatch: {mask['id']}"
        )

    return {
        "name": "val_masks_v1",
        "version": 1,
        "seed": 7,
        "electrode_indexing": "1-based",
        "ordering": "full, C k=4/8/12, R k=4/8/12",
        "n_masks": 13,
        "masks": masks,
    }


def finite_recursive(value):
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            for name in value.dtype.names:
                finite_recursive(value[name])
        elif value.dtype.kind == "O":
            for item in value.flat:
                finite_recursive(item)
        elif value.dtype.kind in "biufc":
            require(np.isfinite(value).all(), "NaN/Inf in MAT data")


def main():
    for p in (GEN, ENTRY, PROTOCOL, A3, REF, LOG, EXIT, TIMES):
        require(p.is_file(), f"Missing input: {p}")

    require(DATA.is_dir(), "Full dataset missing")
    require(not RUN.exists(), "Finalization run already exists")
    require(not REPORT.exists(), "S03b report already exists")

    for p in TARGETS.values():
        require(not p.exists(), f"Artifact already exists: {p}")

    require(sha_file(GEN) == GEN_SHA, "Generator SHA mismatch")
    require(sha_file(ENTRY) == GEN_SHA, "Entrypoint SHA mismatch")
    require(
        sha_file(PROTOCOL) == PROTOCOL_SHA,
        "Frozen protocol SHA mismatch"
    )
    require(EXIT.read_text().strip() == "0", "MATLAB exit code")

    a3 = json.loads(A3.read_text(encoding="utf-8"))
    require(
        a3["status"] == "PASS"
        and a3["pilot_samples"] == 50
        and a3["parity_max_relative_error"] < 1e-6
        and a3["gt_min_accuracy"] >= 0.98
        and a3["gt_max_orientation_improvement"] <= 0,
        "A3 formal gates not PASS"
    )

    log_text = LOG.read_text(encoding="utf-8", errors="replace")
    require(
        "GENERATION COMPLETE: mode=full count=6000" in log_text,
        "Full generation completion missing"
    )
    matlab_match = re.search(r"^MATLAB=(.+)$", log_text, re.M)
    wall_match = re.search(
        r"GENERATION COMPLETE: mode=full count=6000 wall_s=([\d.]+)",
        log_text,
    )
    require(matlab_match is not None, "MATLAB version missing")
    require(wall_match is not None, "Wall time missing")
    wall_s = float(wall_match.group(1))
    require(0 < wall_s < 86400, "24-hour SOFT gate")

    with TIMES.open(newline="", encoding="utf-8-sig") as f:
        times_rows = list(csv.reader(f))
    require(
        len(times_rows) == 6001,
        f"generation_times.csv row count: {len(times_rows)}"
    )

    ref = loadmat(REF, variable_names=["Injref", "Mpat"])
    inj = np.asarray(ref["Injref"], dtype=float)
    mpat = np.asarray(ref["Mpat"], dtype=float)
    require(inj.shape == (32, 76), "Injref shape")
    require(mpat.shape == (32, 31), "Mpat shape")

    validation = make_validation_masks(inj, mpat)
    print("P7 VALIDATION MASKS: 13/13 PASS", flush=True)

    files = sorted(DATA.glob("sample_*.mat"))
    require(len(files) == 6000, "MAT sample count")

    pix = 0.23 / 256
    x = -0.115 + (np.arange(256) + 0.5) * pix
    y = 0.115 - (np.arange(256) + 0.5) * pix
    X, Y = np.meshgrid(x, y)
    inside = X**2 + Y**2 <= 0.115**2

    full_counts = np.zeros((6000, 3), dtype=np.int64)
    disk_counts = np.zeros((6000, 3), dtype=np.int64)
    reference = None

    required = {
        "U", "Uref", "gt", "params",
        "seed", "sigma_nodal", "elapsed_s",
    }

    for i, path in enumerate(files, 1):
        require(
            path.name == f"sample_{i:06d}.mat",
            f"Filename mismatch: {path.name}"
        )
        d = loadmat(path)
        require(
            required.issubset(d.keys()),
            f"Required fields missing: {path.name}"
        )

        for key, value in d.items():
            if not key.startswith("__"):
                finite_recursive(value)

        U = np.asarray(d["U"]).reshape(-1)
        Uref = np.asarray(d["Uref"]).reshape(-1)
        gt = np.asarray(d["gt"])
        sigma = np.asarray(d["sigma_nodal"]).reshape(-1)
        seed = int(np.asarray(d["seed"]).item())
        elapsed = np.asarray(d["elapsed_s"]).reshape(-1)

        require(seed == 1000 + i, f"Seed mismatch: {i}")
        require(U.shape == (2356,), f"U shape: {i}")
        require(Uref.shape == (2356,), f"Uref shape: {i}")
        require(sigma.shape == (14868,), f"Sigma shape: {i}")
        require(gt.shape == (256, 256), f"GT shape: {i}")
        require(
            gt.dtype.kind in "iu"
            and gt.min() >= 0
            and gt.max() <= 2,
            f"GT labels: {i}"
        )
        require(np.all(sigma > 0), f"Sigma positivity: {i}")
        require(
            elapsed.size == 1 and float(elapsed[0]) > 0,
            f"Elapsed time: {i}"
        )
        require(
            d["params"].size > 0
            and d["params"].dtype.names is not None,
            f"MATLAB params struct: {i}"
        )

        if reference is None:
            reference = Uref.copy()
        else:
            require(
                np.array_equal(reference, Uref),
                f"Uref mismatch: {i}"
            )

        full_counts[i-1] = np.bincount(
            gt.ravel(), minlength=3
        )
        disk_counts[i-1] = np.bincount(
            gt[inside], minlength=3
        )

        if i % 1000 == 0:
            print(f"FULL VALIDATION: {i}/6000 PASS", flush=True)

    permutation = np.random.default_rng(2026).permutation(6000)
    groups = {
        "train": permutation[:4800],
        "val": permutation[4800:5400],
        "test": permutation[5400:],
    }

    require(
        len(np.unique(permutation)) == 6000,
        "Split permutation not bijective"
    )

    summary = {}
    for domain, counts in (
        ("full", full_counts),
        ("disk", disk_counts),
    ):
        summary[domain] = {}
        fractions = []

        for split_name, indices in groups.items():
            totals = counts[indices].sum(axis=0)
            frac = totals / totals.sum()
            fractions.append(frac)
            summary[domain][split_name] = {
                "n_samples": len(indices),
                "class_pixel_counts": totals.tolist(),
                "class_fractions": frac.tolist(),
            }

        spread = np.max(fractions, axis=0) - np.min(
            fractions, axis=0
        )
        summary[domain]["spread_percentage_points"] = (
            spread * 100
        ).tolist()
        require(
            np.all(spread <= 0.02),
            f"Class balance HARD FAIL: {domain}"
        )

    train_counts = full_counts[groups["train"]].sum(axis=0)
    frequencies = train_counts / train_counts.sum()
    require(np.all(frequencies > 0), "Empty training class")
    weights = 1.0 / frequencies

    split_rows = [["id", "seed", "split"]]
    for position, idx in enumerate(permutation):
        split_name = (
            "train" if position < 4800
            else "val" if position < 5400
            else "test"
        )
        split_rows.append([
            int(idx) + 1,
            int(idx) + 1001,
            split_name,
        ])

    artifacts = {
        "split.csv": csv_bytes(split_rows),
        "val_masks_v1.json": json_bytes(validation),
        "class_weights_v1.json": json_bytes({
            "name": "class_weights_v1",
            "version": 1,
            "source_split": "train",
            "source_split_seed": 2026,
            "pixel_domain": "full_256x256",
            "class_ids": [0, 1, 2],
            "class_pixel_counts": train_counts.tolist(),
            "class_frequencies": frequencies.tolist(),
            "formula": "weight[c] = 1 / frequency[c]",
            "normalization": "none",
            "weights": weights.tolist(),
        }),
    }

    vendor_paths = [
        ROOT / "03_scripts/ktc_vendor_matlab/EITFEM.m",
        ROOT / "03_scripts/ktc_vendor_matlab/Mesh_dense.mat",
        ROOT / "03_scripts/ktc_vendor/KTCFwd.py",
        ROOT / "03_scripts/ktc_vendor/KTCAux.py",
        ROOT / "03_scripts/ktc_vendor/KTCScoring.py",
        ROOT / "03_scripts/ktc_vendor/KTCMeshing.py",
        ROOT / "03_scripts/ktc_vendor/Mesh_sparse.mat",
        REF,
    ]
    for p in vendor_paths:
        require(p.is_file(), f"Vendor input missing: {p}")

    protocol_text = PROTOCOL.read_text(encoding="utf-8")
    p_snapshot = {
        match.group(1): line
        for line in protocol_text.splitlines()
        if (match := re.match(r"^(P\d+)\.\s", line))
    }

    meta = {
        "dataset": "SIM_KTC32_V1",
        "version": 1,
        "sample_count": 6000,
        "sample_id_range": [1, 6000],
        "seed_range": [1001, 7000],
        "sample_file_pattern": "sample_%06d.mat",
        "matlab_version": matlab_match.group(1),
        "matlab_wall_seconds": wall_s,
        "generator_version": f"sha256:{GEN_SHA}",
        "generator_file": relative(GEN),
        "generator_entrypoint": relative(ENTRY),
        "generation_mode": "full",
        "simulation_specification": {
            "mesh_nodes": 14868,
            "measurement_count": 2356,
            "gt_shape": [256, 256],
            "background_conductivity_S_per_m": 0.745,
            "object_count_range": [1, 4],
            "object_shapes": [
                "circle", "ellipse", "rectangle", "polygon"
            ],
            "insulator_conductivity_S_per_m": [0.025, 0.125],
            "conductor_conductivity_S_per_m": [5.0, 6.0],
        },
        "frozen_protocol_sha256": PROTOCOL_SHA,
        "frozen_protocol_P_parameters": p_snapshot,
        "vendor_input_sha256": {
            relative(p): sha_file(p) for p in vendor_paths
        },
        "A3_formal_revalidation_sha256": sha_file(A3),
        "split_rng": "numpy.random.default_rng(2026)",
        "split_counts": {
            name: len(indices)
            for name, indices in groups.items()
        },
        "split_order": "permutation order, train then val then test",
        "first_200_test_rule": (
            "first 200 test rows in split.csv order"
        ),
        "class_fractions": summary,
        "artifact_sha256": {
            name: sha_bytes(value)
            for name, value in artifacts.items()
        },
        "generation_times_csv_sha256": sha_file(TIMES),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifacts["meta.json"] = json_bytes(meta)

    print("CLASS WEIGHTS:", weights.tolist(), flush=True)
    print("CLASS BALANCE: PASS", flush=True)
    print("HASHING 6000 IMMUTABLE SAMPLES...", flush=True)

    manifest_rows = [["path", "size_bytes", "sha256"]]
    for i, path in enumerate(files, 1):
        manifest_rows.append([
            relative(path),
            path.stat().st_size,
            sha_file(path),
        ])
        if i % 1000 == 0:
            print(f"SHA256: {i}/6000", flush=True)

    manifest_rows.append([
        relative(TIMES),
        TIMES.stat().st_size,
        sha_file(TIMES),
    ])
    for name, content in artifacts.items():
        manifest_rows.append([
            relative(TARGETS[name]),
            len(content),
            sha_bytes(content),
        ])

    manifest = csv_bytes(manifest_rows)
    manifest_sha = sha_bytes(manifest)

    report_text = f"""# S03b — Full Simulation Validation

Status: **PASS — HARD and SOFT**

- MATLAB: {matlab_match.group(1)}
- Generation mode: full
- Samples: 6000
- Seeds: 1001–7000
- MATLAB wall time: {wall_s:.3f} seconds
- SciPy-loadable files: 6000/6000
- Required fields: U, Uref, gt, params, seed, sigma_nodal, elapsed_s
- Finite values, shape, labels, seed and reference consistency: PASS
- Split: 4800 train / 600 val / 600 test
- Split RNG: numpy.random.default_rng(2026)
- Split ordering: permutation order, train then val then test
- P6 class weights: inverse frequency on train-only full 256×256 GT
- P6 weights: {weights.tolist()}
- P7 fixed validation masks: 13, seed 7
- A2 mask recount: 196/196 PASS in preceding preflight
- Class balance HARD threshold: <= 2 percentage points
- Full-image maximum spread: {max(summary["full"]["spread_percentage_points"]):.6f} pp
- EIT-disk maximum spread: {max(summary["disk"]["spread_percentage_points"]):.6f} pp
- SHA256 manifest: 04_runs/EAG_S03b_finalization/sha256_manifest.csv
- Manifest SHA256: `{manifest_sha}`
- Generator SHA256: `{GEN_SHA}`
- Protocol SHA256: `{PROTOCOL_SHA}`

All source MAT files were treated as immutable.
No sealed evaluation data were accessed.

Block A final report and Director review: **pending**.
"""

    # No output is created until all HARD checks and hashes pass.
    RUN.mkdir(parents=True, exist_ok=False)
    stage = RUN / "staged_artifacts"
    stage.mkdir(exist_ok=False)

    for name, content in artifacts.items():
        (stage / name).write_bytes(content)

    (RUN / "sha256_manifest.csv").write_bytes(manifest)
    (RUN / "audit_summary.json").write_bytes(
        json_bytes({
            "status": "PASS",
            "sample_count": 6000,
            "split_counts": meta["split_counts"],
            "class_fractions": summary,
            "class_weights": weights.tolist(),
            "validation_mask_count": 13,
            "manifest_sha256": manifest_sha,
        })
    )
    stage_report = stage / "S03b_full_validation.md"
    stage_report.write_text(report_text, encoding="utf-8")

    # NTFS hard links: fail if destination exists; no overwriting.
    # Staged files remain as immutable recovery copies.
    for name in (
        "split.csv",
        "val_masks_v1.json",
        "class_weights_v1.json",
        "meta.json",
    ):
        os.link(stage / name, TARGETS[name])

    os.link(stage_report, REPORT)

    for name, content in artifacts.items():
        require(
            sha_file(TARGETS[name]) == sha_bytes(content),
            f"Post-commit SHA mismatch: {name}"
        )

    print("\nS03b FINALIZATION: PASS")
    print("SPLIT SHA256:", sha_file(TARGETS["split.csv"]))
    print("VAL MASKS SHA256:", sha_file(TARGETS["val_masks_v1.json"]))
    print("CLASS WEIGHTS SHA256:",
          sha_file(TARGETS["class_weights_v1.json"]))
    print("META SHA256:", sha_file(TARGETS["meta.json"]))
    print("MANIFEST SHA256:", manifest_sha)
    print("REPORT:", relative(REPORT))
    print("BLOCK A DIRECTOR REVIEW: PENDING")
    print("SOURCE MAT FILES: UNMODIFIED")


if __name__ == "__main__":
    main()
