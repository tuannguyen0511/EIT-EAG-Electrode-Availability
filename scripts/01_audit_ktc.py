#!/usr/bin/env python3
"""EIT_EAG S01: KTC training audit and official-baseline reproduction."""

# Mandatory sealed-data guard, installed before scientific imports.
import builtins
import io
import os
from pathlib import Path

def _guard(path):
    if isinstance(path, (str, bytes, os.PathLike)):
        if "evaluationdata" in os.fsdecode(path).casefold():
            raise PermissionError("SEALED DATA ACCESS FORBIDDEN")

_builtin_open = builtins.open
_io_open = io.open

def _safe_open(file, *args, **kwargs):
    _guard(file)
    return _builtin_open(file, *args, **kwargs)

def _safe_io_open(file, *args, **kwargs):
    _guard(file)
    return _io_open(file, *args, **kwargs)

builtins.open = _safe_open
io.open = _safe_io_open

import csv
import hashlib
import json
import re
import sys
import traceback
from datetime import date

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data_real/REAL03_KTC2023"
TRAIN_CANDIDATES = [
    DATA / "TrainingData",
    DATA / "TrainingData/TrainingData",
    DATA / "TrainingData/TrainingData/TrainingData",
    DATA / "Codes_Python/TrainingData",
]
TRAIN = next(
    (p for p in TRAIN_CANDIDATES if (p / "ref.mat").is_file()),
    TRAIN_CANDIDATES[0],
)
VENDOR = ROOT / "03_scripts/ktc_vendor"
RUN = ROOT / "04_runs/EAG_S01_audit"
REPORT = ROOT / "05_reports/S01_audit.md"
REGISTRY = ROOT / "RUN_REGISTRY.md"
TRACE = ROOT / "NUMBER_TRACE.md"
SCRIPT = Path(__file__).resolve()
RUN_NAME = "EAG_S01_audit"

sys.path.insert(0, str(VENDOR))

# KTCcircmesh is an optional dependency of the vendor mesh generator.
# S01 loads a precomputed mesh; it does not generate a new mesh.
# Only shim the missing import after confirming no other references.
import importlib.util
import types

if importlib.util.find_spec("KTCcircmesh") is None:
    meshing_source = (VENDOR / "KTCMeshing.py").read_text(
        encoding="utf-8-sig"
    )
    import_line = re.search(
        r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$",
        meshing_source,
    )
    if import_line is None:
        raise RuntimeError("Unexpected KTCMeshing import")
    remaining = (
        meshing_source[:import_line.start()]
        + meshing_source[import_line.end():]
    )
    if "KTCcircmesh" in remaining:
        raise RuntimeError(
            "KTCcircmesh is actively used; cannot safely shim"
        )
    sys.modules["KTCcircmesh"] = types.ModuleType("KTCcircmesh")
    print("S01: unused KTCcircmesh import safely shimmed", flush=True)

import KTCFwd
import KTCMeshing
import KTCRegularization
import KTCScoring
import KTCAux


def require(condition, message):
    if not condition:
        raise RuntimeError("BLOCKED: " + message)


def sha(path):
    _guard(path)
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    _guard(path)
    return sio.loadmat(str(path))


def save_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pick_file(candidates, label):
    found = [p for p in candidates if p.is_file()]
    require(found, f"{label} missing")
    hashes = {sha(p) for p in found}
    require(len(hashes) == 1, f"Conflicting copies of {label}")
    return found[0]


def inventory(path, mat):
    rows = []
    for key, obj in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(obj)
        entry = {
            "file": str(path.relative_to(ROOT)),
            "key": key,
            "shape": str(arr.shape),
            "dtype": str(arr.dtype),
            "min": "N/A",
            "max": "N/A",
            "mean": "N/A",
            "nan_count": "N/A",
        }
        if np.issubdtype(arr.dtype, np.number):
            if np.iscomplexobj(arr):
                vals = np.abs(arr)
                entry["min"] = float(np.min(vals))
                entry["max"] = float(np.max(vals))
                entry["mean"] = str(np.mean(arr))
            else:
                vals = arr.astype(np.float64)
                entry["min"] = float(np.min(vals))
                entry["max"] = float(np.max(vals))
                entry["mean"] = float(np.mean(vals))
            entry["nan_count"] = int(np.count_nonzero(np.isnan(arr)))
        rows.append(entry)
    return rows


def check_main(path):
    """Read source only. Never import or execute the original main.py."""
    source = path.read_text(encoding="utf-8-sig")
    tokens = (
        "KTCFwd.EITFEM",
        "KTCRegularization.SMPrior",
        "KTCScoring.Otsu2",
        "KTCAux.interpolateRecoToPixGrid",
        "SetInvGamma",
        "vincl.T.flatten()",
        "bgclass",
    )
    for token in tokens:
        require(token in source, f"Official main.py missing {token}")

    loop = re.search(
        r"for\s+ii\s+in\s+range\s*\(\s*0\s*,\s*(75|76)\s*\)",
        source,
    )
    require(loop is not None, "Cannot verify official mask loop")

    compact = re.sub(r"\s+", "", source)
    for token in (
        "ifInjref[jj,ii]:",
        "vincl[:,ii]=0",
        "vincl[jj,:]=0",
        "noise_std1=0.05",
        "noise_std2=0.01",
        "var_sigma=0.05**2",
    ):
        require(token in compact, f"Official main.py differs: {token}")

    return int(loop.group(1))


def mesh_from_mat(d, suffix):
    """Reimplement the mesh loading sequence in official main.py."""
    if suffix == "":
        hkey, gkey = "H", "g"
        fkey, ekey, nkey = "elfaces", "ElementE", "Node"
        tkey = "Element"
    else:
        hkey, gkey = "H2", "g2"
        fkey, ekey, nkey = "elfaces2", "Element2E", "Node2"
        tkey = "Element2"

    H = d[hkey]
    g = d[gkey]
    elfaces = d[fkey][0].tolist()

    element_t = d[tkey]["Topology"].tolist()
    for k in range(len(element_t)):
        element_t[k] = element_t[k][0].flatten()

    element_e = d[ekey].tolist()
    for k in range(len(element_e)):
        if len(element_e[k][0]) > 0:
            v = element_e[k][0][0]
            element_e[k] = [v[0], v[1:len(v)]]
        else:
            element_e[k] = []

    node_c = d[nkey]["Coordinate"]
    node_e = d[nkey]["ElementConnection"]

    nodes = [
        KTCMeshing.NODE(coord[0].flatten(), [])
        for coord in node_c
    ]
    for k in range(node_c.shape[0]):
        nodes[k].ElementConnection = node_e[k][0].flatten()

    elements = [
        KTCMeshing.ELEMENT(ind, [])
        for ind in element_t
    ]
    for k in range(len(element_t)):
        elements[k].Electrode = element_e[k]

    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)


def official_mask(level, inj, loop_stop):
    vincl = np.ones((31, 76), dtype=bool)
    rmind = np.arange(0, 2 * (level - 1), 1)

    # Deliberately preserve the original main.py loop bounds.
    for ii in range(0, loop_stop):
        for jj in rmind:
            if inj[jj, ii]:
                vincl[:, ii] = False
            vincl[jj, :] = False

    return vincl, vincl.T.flatten()


def pearson(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    require(np.std(a) > 0 and np.std(b) > 0,
            "Cannot correlate constant voltage block")
    return float(np.corrcoef(a, b)[0, 1])


def order_metrics(pred, ref, mode):
    # Vendor forward output is injection-major by construction.
    p = pred.reshape(76, 31)
    if mode == "injection-major":
        r = ref.reshape(76, 31)
    else:
        r = ref.reshape(31, 76).T

    block_corr = [pearson(p[i], r[i]) for i in range(76)]
    return {
        "mode": mode,
        "global_correlation": pearson(p, r),
        "median_block_correlation": float(np.median(block_corr)),
        "min_block_correlation": float(np.min(block_corr)),
        "block_correlations": block_corr,
    }


def segment_official(image):
    """The three-class Otsu remapping in official main.py."""
    level, x = KTCScoring.Otsu2(image.flatten(), 256, 7)
    result = np.zeros_like(image)

    ind0 = image < x[level[0]]
    ind1 = np.logical_and(
        image >= x[level[0]],
        image <= x[level[1]],
    )
    ind2 = image > x[level[1]]

    counts = [
        np.count_nonzero(ind0),
        np.count_nonzero(ind1),
        np.count_nonzero(ind2),
    ]
    bgclass = counts.index(max(counts))

    if bgclass == 0:
        result[ind1] = 2
        result[ind2] = 2
    elif bgclass == 1:
        result[ind0] = 1
        result[ind2] = 2
    elif bgclass == 2:
        result[ind0] = 1
        result[ind1] = 1

    return result


def make_gt_figure(truths):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for i, ax in enumerate(axes):
        ax.imshow(truths[i], vmin=0, vmax=2, cmap="viridis")
        ax.set_title(f"Phantom {i + 1}")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(RUN / "gt_all4.png", dpi=180)
    plt.close(fig)

    for i, gt in enumerate(truths, 1):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(gt, vmin=0, vmax=2, cmap="viridis")
        ax.set_title(f"Ground truth {i}")
        ax.set_axis_off()
        fig.savefig(RUN / f"gt_phantom{i}.png", dpi=180)
        plt.close(fig)


def make_level1_figure(truths, linear, segmented):
    fig, axes = plt.subplots(4, 3, figsize=(11, 13))
    for i in range(4):
        axes[i, 0].imshow(truths[i], vmin=0, vmax=2)
        axes[i, 1].imshow(linear[i], cmap="coolwarm")
        axes[i, 2].imshow(segmented[i], vmin=0, vmax=2)
        for ax in axes[i]:
            ax.set_axis_off()
        axes[i, 0].set_ylabel(f"P{i+1}")
    for ax, name in zip(
        axes[0],
        ["GT", "Linear reconstruction", "Segmented reconstruction"],
    ):
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(RUN / "level1_orientation_grid.png", dpi=180)
    plt.close(fig)


def number_trace_header():
    require(TRACE.is_file(), "NUMBER_TRACE.md missing")
    return ["ID", "Metric", "Value", "Unit", "Source", "Method", "Script SHA256"]


def trace_cells(header, record, script_sha):
    result = []
    for column in header:
        c = re.sub(
            r"[^a-z0-9]+", "_", column.lower()
        ).strip("_")
        if c in ("id", "number_id", "trace_id", "row_id"):
            value = record["id"]
        elif c in ("number", "value", "reported_number",
                   "numeric_value"):
            value = record["value"]
        elif "metric" in c or "quantity" in c or "claim" in c:
            value = record["metric"]
        elif "unit" in c:
            value = record.get("unit", "dimensionless")
        elif "run" in c:
            value = RUN_NAME
        elif "source" in c or "file" in c or "artifact" in c:
            value = record["source"]
        elif "sha" in c:
            value = script_sha
        elif "method" in c:
            value = record.get("method", "S01 audit")
        elif "date" in c:
            value = date.today().isoformat()
        elif "note" in c:
            value = record["metric"]
        else:
            value = "N/A"
        result.append(str(value).replace("|", "/").replace("\n", " "))
    return "| " + " | ".join(result) + " |"



def discover_training_files():
    found = {}

    for directory, subdirs, filenames in os.walk(
        DATA, followlinks=False
    ):
        subdirs[:] = [
            name for name in subdirs
            if "evaluationdata" not in name.casefold()
        ]
        if "evaluationdata" in str(directory).casefold():
            raise PermissionError("Sealed directory traversal forbidden")

        for name in filenames:
            if "evaluationdata" in name.casefold():
                continue
            key = name.casefold()
            if key in {
                "ref.mat", "data1.mat", "data2.mat",
                "data3.mat", "data4.mat",
                "true1.mat", "true2.mat",
                "true3.mat", "true4.mat",
            }:
                found.setdefault(key, []).append(
                    Path(directory) / name
                )

    refs = [
        path for path in found.get("ref.mat", [])
        if all(
            (path.parent / f"data{i}.mat").is_file()
            for i in range(1, 5)
        )
    ]

    print("S01 permitted training discovery:", flush=True)
    for key in sorted(found):
        for path in found[key]:
            print(" ", key, path.relative_to(ROOT), flush=True)

    require(
        bool(refs),
        "No complete training set found within REAL03_KTC2023",
    )

    ref_path = pick_file(refs, "training ref.mat")
    data_paths = [
        ref_path.parent / f"data{i}.mat"
        for i in range(1, 5)
    ]
    gt_paths = [
        pick_file(found.get(f"true{i}.mat", []), f"true{i}.mat")
        for i in range(1, 5)
    ]
    return ref_path, data_paths, gt_paths


def main():
    # Read-only preflight before creating the run directory.
    require(not RUN.exists(), f"Run already exists: {RUN}")
    require(not REPORT.exists(), f"Report already exists: {REPORT}")
    require(REGISTRY.is_file(), "RUN_REGISTRY.md missing")
    require(
        RUN_NAME not in REGISTRY.read_text(encoding="utf-8"),
        f"RUN_NAME already registered: {RUN_NAME}",
    )
    trace_header = number_trace_header()

    main_path = DATA / "Codes_Python/Codes_Python/main.py"
    if not main_path.is_file():
        main_path = VENDOR / "main.py"
    require(main_path.is_file(), "Official main.py missing")
    loop_stop = check_main(main_path)

    mesh_path = pick_file([
        main_path.parent / "Mesh_sparse.mat",
        VENDOR / "Mesh_sparse.mat",
        DATA / "Codes_Python/Mesh_sparse.mat",
        DATA / "Mesh_sparse.mat",
    ], "Mesh_sparse.mat")

    ref_path, data_paths, gt_paths = discover_training_files()

    input_paths = [ref_path] + data_paths + gt_paths
    for p in input_paths:
        require(p.is_file(), f"Missing input: {p}")

    # No data files are written. All outputs are outside 01_data_real.
    RUN.mkdir(parents=True, exist_ok=False)
    print(f"RUN CREATED: {RUN}", flush=True)

    try:
        inventory_rows = []
        all_mat = {}
        for path in input_paths:
            d = load(path)
            all_mat[str(path)] = d
            inventory_rows.extend(inventory(path, d))

        save_csv(
            RUN / "mat_inventory.csv",
            inventory_rows,
            ["file", "key", "shape", "dtype", "min",
             "max", "mean", "nan_count"],
        )

        ref = all_mat[str(ref_path)]
        inj = np.asarray(ref["Injref"], dtype=float)
        mpat = np.asarray(ref["Mpat"], dtype=float)
        uref = np.asarray(ref["Uelref"], dtype=float).reshape(-1)

        require(inj.shape == (32, 76), f"Injref shape: {inj.shape}")
        require(mpat.shape == (32, 31), f"Mpat shape: {mpat.shape}")
        require(uref.size == 2356, f"Uelref size: {uref.size}")
        require(np.all(np.isfinite(uref)), "Uelref not finite")

        injections = []
        for col in range(76):
            v = inj[:, col]
            plus = np.flatnonzero(v > 0)
            minus = np.flatnonzero(v < 0)
            require(
                len(plus) == 1 and len(minus) == 1,
                f"Injection {col+1}: unexpected electrodes",
            )
            source, sink = int(plus[0]), int(minus[0])
            amp = float(v[source])
            require(np.isclose(amp, -v[sink]),
                    f"Injection {col+1}: unbalanced current")
            separation = min((sink-source) % 32, (source-sink) % 32)
            kind = (
                "adjacent" if separation == 1
                else "opposite" if separation == 16
                else f"skip-{separation-1}"
            )
            injections.append({
                "column": col+1,
                "source_electrode": source+1,
                "sink_electrode": sink+1,
                "amplitude": amp,
                "circular_separation": separation,
                "pattern": kind,
            })

        save_csv(
            RUN / "injection_protocol.csv",
            injections,
            ["column", "source_electrode", "sink_electrode",
             "amplitude", "circular_separation", "pattern"],
        )

        measurements = []
        for col in range(31):
            v = mpat[:, col]
            plus = np.flatnonzero(v > 0)
            minus = np.flatnonzero(v < 0)
            require(
                len(plus) == 1 and len(minus) == 1,
                f"Mpat column {col+1}: unexpected electrodes",
            )
            require(np.isclose(v[plus[0]], -v[minus[0]]),
                    f"Mpat column {col+1}: unbalanced")
            measurements.append({
                "column": col+1,
                "positive_electrode": int(plus[0])+1,
                "negative_electrode": int(minus[0])+1,
            })

        save_csv(
            RUN / "measurement_protocol.csv",
            measurements,
            ["column", "positive_electrode", "negative_electrode"],
        )

        truths = []
        delta_columns = []
        signal_rows = []
        gt_rows = []

        for i in range(1, 5):
            d = all_mat[str(data_paths[i-1])]
            require(
                np.array_equal(d["Inj"], inj),
                f"Phantom {i}: Inj differs from Injref",
            )
            require(
                np.array_equal(d["Mpat"], mpat),
                f"Phantom {i}: Mpat differs from reference",
            )

            u = np.asarray(d["Uel"], dtype=float).reshape(-1)
            require(u.size == 2356, f"Phantom {i}: invalid Uel")
            du = u - uref
            delta_columns.append(du)

            ratio = float(np.linalg.norm(du) / np.linalg.norm(uref))
            signal_rows.append({
                "phantom": i,
                "delta_u_over_uref": ratio,
                "trace_id": f"S01_SIGNAL_P{i}",
            })

            gt_data = all_mat[str(gt_paths[i-1])]
            require("truth" in gt_data,
                    f"Phantom {i}: GT key 'truth' missing")
            gt = np.asarray(gt_data["truth"])
            require(gt.shape == (256, 256),
                    f"Phantom {i}: GT shape {gt.shape}")
            require(np.all(np.isin(gt, [0, 1, 2])),
                    f"Phantom {i}: unexpected GT classes")
            truths.append(gt)

            for cls in (0, 1, 2):
                gt_rows.append({
                    "phantom": i,
                    "class": cls,
                    "fraction": float(np.mean(gt == cls)),
                    "trace_id": f"S01_GT_P{i}_C{cls}",
                })

        save_csv(
            RUN / "signal.csv", signal_rows,
            ["phantom", "delta_u_over_uref", "trace_id"],
        )
        save_csv(
            RUN / "gt_fractions.csv", gt_rows,
            ["phantom", "class", "fraction", "trace_id"],
        )
        make_gt_figure(truths)

        mesh_data = load(mesh_path)
        mesh = mesh_from_mat(mesh_data, "")
        mesh2 = mesh_from_mat(mesh_data, "2")
        require(len(mesh2.elfaces) == 32, "Mesh electrode count != 32")

        vincl_all = np.ones((31, 76), dtype=bool)
        solver = KTCFwd.EITFEM(mesh2, inj, mpat, vincl_all)
        sigma0 = np.ones((len(mesh.g), 1))
        z = 1e-6 * np.ones((32, 1))

        print("Computing FEM forward for ordering test...", flush=True)
        predicted = np.asarray(
            solver.SolveForward(sigma0.copy(), z.copy())
        ).reshape(-1)
        require(predicted.size == 2356, "FEM output length != 2356")

        candidates = [
            order_metrics(predicted, uref, "injection-major"),
            order_metrics(predicted, uref, "measurement-major"),
        ]
        best = max(
            candidates, key=lambda d: d["global_correlation"]
        )
        second = min(
            candidates, key=lambda d: d["global_correlation"]
        )

        ordering = {
            "candidates": candidates,
            "selected": best["mode"],
            "correlation_gap": (
                best["global_correlation"]
                - second["global_correlation"]
            ),
        }
        (RUN / "ordering.json").write_text(
            json.dumps(ordering, indent=2), encoding="utf-8"
        )

        require(
            best["mode"] == "injection-major"
            and best["global_correlation"] > 0.70
            and ordering["correlation_gap"] > 0.05,
            "FEM ordering inconclusive or inconsistent",
        )
        print("ORDERING: injection-major", flush=True)

        mask_rows = []
        masks = {}
        for level in range(1, 8):
            matrix, mask = official_mask(level, inj, loop_stop)
            masks[level] = mask
            mask_rows.append({
                "level": level,
                "N_valid": int(mask.sum()),
                "N_inj": int(matrix.any(axis=0).sum()),
            })
        save_csv(
            RUN / "official_mask_counts.csv",
            mask_rows, ["level", "N_valid", "N_inj"],
        )

        require(mask_rows[0]["N_valid"] == 2356,
                "Level 1 valid count != 2356")
        require(mask_rows[-1]["N_valid"] == 513,
                "Level 7 valid count != 513")

        print("Computing official prior and Jacobian...", flush=True)
        prior = KTCRegularization.SMPrior(
            mesh.g, 1 * 0.115, 0.05**2, sigma0
        )

        solver.SetInvGamma(0.05, 0.01, uref.reshape(-1, 1))
        jacobian = np.asarray(
            solver.Jacobian(sigma0.copy(), z.copy())
        )
        require(jacobian.shape[0] == 2356,
                f"Jacobian shape {jacobian.shape}")
        require(jacobian.shape[1] == len(mesh.g),
                "Jacobian parameter count mismatch")

        weights = np.asarray(
            solver.InvGamma_n.diagonal()
        ).reshape(-1)
        require(weights.size == 2356, "Noise weights mismatch")
        reg = prior.L.T @ prior.L
        delta_all = np.column_stack(delta_columns)

        scores = []
        linear_l1 = []
        segmented_l1 = []

        for level in range(1, 8):
            mask = masks[level]
            Jm = jacobian[mask, :]
            w = weights[mask]

            # Algebraically identical to the normal equations in main.py.
            # All four phantoms share A; solving four RHS together avoids
            # recomputing the same matrix factorization.
            A = Jm.T @ (w[:, None] * Jm) + reg
            rhs = Jm.T @ (w[:, None] * delta_all[mask, :])
            reco_nodes = np.linalg.solve(A, rhs)

            for i in range(4):
                linear = KTCAux.interpolateRecoToPixGrid(
                    reco_nodes[:, i:i+1], mesh
                )
                segmented = segment_official(linear)
                score = float(
                    KTCScoring.scoringFunction(
                        truths[i], segmented
                    )
                )
                require(np.isfinite(score), "Non-finite KTC score")

                scores.append({
                    "phantom": i+1,
                    "level": level,
                    "N_valid": int(mask.sum()),
                    "score": score,
                    "trace_id": f"S01_SCORE_P{i+1}_L{level}",
                })
                print(
                    f"Score P{i+1} L{level}: {score:.8f}",
                    flush=True,
                )

                if level == 1:
                    linear_l1.append(linear)
                    segmented_l1.append(segmented)

            if level == 1:
                make_level1_figure(
                    truths, linear_l1, segmented_l1
                )

        save_csv(
            RUN / "scores.csv",
            scores,
            ["phantom", "level", "N_valid", "score", "trace_id"],
        )

        mean_l1 = float(np.mean([
            r["score"] for r in scores if r["level"] == 1
        ]))
        require(mean_l1 > 0,
                "Level-1 score mean is non-positive: check frame")

        input_hashes = {
            str(p.relative_to(ROOT)): sha(p)
            for p in input_paths + [mesh_path, main_path]
        }
        (RUN / "input_sha256.json").write_text(
            json.dumps(input_hashes, indent=2),
            encoding="utf-8",
        )

        trace_rows = []
        for r in scores:
            trace_rows.append({
                "id": r["trace_id"],
                "value": r["score"],
                "metric": f"KTC score phantom {r['phantom']} level {r['level']}",
                "source": "04_runs/EAG_S01_audit/scores.csv",
                "method": "KTCScoring.scoringFunction",
            })
        for r in signal_rows:
            trace_rows.append({
                "id": r["trace_id"],
                "value": r["delta_u_over_uref"],
                "metric": f"Relative voltage change phantom {r['phantom']}",
                "source": "04_runs/EAG_S01_audit/signal.csv",
            })
        for r in gt_rows:
            trace_rows.append({
                "id": r["trace_id"],
                "value": r["fraction"],
                "metric": f"GT class {r['class']} fraction phantom {r['phantom']}",
                "source": "04_runs/EAG_S01_audit/gt_fractions.csv",
            })
        for candidate in candidates:
            mode = candidate["mode"].replace("-", "_").upper()
            trace_rows.append({
                "id": f"S01_ORDER_{mode}",
                "value": candidate["global_correlation"],
                "metric": f"FEM ordering correlation {candidate['mode']}",
                "source": "04_runs/EAG_S01_audit/ordering.json",
            })

        save_csv(
            RUN / "number_trace_rows.csv",
            trace_rows,
            ["id", "value", "metric", "source", "method"],
        )

        score_lines = [
            "| Phantom | " + " | ".join(
                f"L{level}" for level in range(1, 8)
            ) + " |",
            "|---|" + "---:|" * 7,
        ]
        for i in range(1, 5):
            cells = [
                f"{next(r['score'] for r in scores if r['phantom'] == i and r['level'] == level):.6f}"
                for level in range(1, 8)
            ]
            score_lines.append(
                f"| P{i} | " + " | ".join(cells) + " |"
            )

        score_table = "\n".join(score_lines)
        signal_table = "\n".join(
            f"| P{r['phantom']} | {r['delta_u_over_uref']:.8g} | `{r['trace_id']}` |"
            for r in signal_rows
        )
        mask_table = "\n".join(
            f"| {r['level']} | {r['N_valid']} | {r['N_inj']} |"
            for r in mask_rows
        )

        checks = [
            ("Inj equality", "4/4 exact", "4/4 exact", "PASS"),
            ("Mpat equality", "4/4 exact", "4/4 exact", "PASS"),
            ("Vector length", "2356", "2356", "PASS"),
            ("Level 1 valid", "2356", str(mask_rows[0]["N_valid"]), "PASS"),
            ("Level 7 valid", "513", str(mask_rows[-1]["N_valid"]), "PASS"),
            ("FEM ordering", "Conclusive", best["mode"], "PASS"),
            ("Level 1 mean score", "> 0", f"{mean_l1:.6f}", "PASS"),
        ]
        check_table = "\n".join(
            f"| {a} | {b} | {c} | {d} |"
            for a, b, c, d in checks
        )

        script_sha = sha(SCRIPT)
        report = f"""# S01 report — KTC training audit and orientation

## 1. Status
**PASS**, subject to director's visual review of the level-1 grid.

## 2. What was run
- Script: `03_scripts/01_audit_ktc.py@{script_sha}`
- Command: `python 03_scripts/01_audit_ktc.py`
- Official `main.py`: read only, SHA256 `{sha(main_path)}`.
- Vendor Python modules imported only from `03_scripts/ktc_vendor/`.
- Data: four KTC training phantoms and reference only.
- Official mask loop upper bound: `{loop_stop}`.

## 3. Outputs
- `04_runs/EAG_S01_audit/mat_inventory.csv`
- `04_runs/EAG_S01_audit/injection_protocol.csv`
- `04_runs/EAG_S01_audit/measurement_protocol.csv`
- `04_runs/EAG_S01_audit/signal.csv`
- `04_runs/EAG_S01_audit/gt_fractions.csv`
- `04_runs/EAG_S01_audit/official_mask_counts.csv`
- `04_runs/EAG_S01_audit/ordering.json`
- `04_runs/EAG_S01_audit/scores.csv`
- `04_runs/EAG_S01_audit/number_trace_rows.csv`
- `04_runs/EAG_S01_audit/input_sha256.json`
- `04_runs/EAG_S01_audit/gt_all4.png`
- `04_runs/EAG_S01_audit/gt_phantom1.png` through `gt_phantom4.png`
- `04_runs/EAG_S01_audit/level1_orientation_grid.png`

Input SHA256 values are recorded in `input_sha256.json`.

## 4. Checks

| Check | Expected | Observed | Pass? |
|---|---|---|---|
{check_table}

### Official mask counts

| Level | N_valid | N_inj |
|---|---:|---:|
{mask_table}

### Ordering test

- Selected: **{best['mode']}**
- Global correlation: **{best['global_correlation']:.8f}**
- Median block correlation: **{best['median_block_correlation']:.8f}**
- Alternative global correlation: **{second['global_correlation']:.8f}**
- Correlation gap: **{ordering['correlation_gap']:.8f}**
- Detailed 76-block correlations: `ordering.json`.

## 5. Numbers

### Official KTC scores (phantom × level)

{score_table}

Each score has a stable trace ID `S01_SCORE_P{{phantom}}_L{{level}}`
in `scores.csv` and `NUMBER_TRACE.md`.

### Relative voltage changes

| Phantom | norm(deltaU)/norm(Uelref) | Trace ID |
|---|---:|---|
{signal_table}

GT class fractions are recorded in `gt_fractions.csv`
with `S01_GT_P{{phantom}}_C{{class}}` trace IDs.

### Frame convention

Vendor `KTCAux.interpolateRecoToPixGrid` uses a 256×256 grid
over [-0.115, 0.115] m in both axes and applies `np.flipud`.

For zero-based GT/reconstruction pixel `(row, col)`:

- `x = -0.115 + (col + 0.5) * (0.23 / 256)` m.
- `y = +0.115 - (row + 0.5) * (0.23 / 256)` m.

Thus image row 0 is physical +y (top), column 0 is physical
-x (left). This is the vendor reconstruction convention;
GT alignment is assessed with the untransformed official scores
and `level1_orientation_grid.png`.

## 6. Deviations from prompt

- One all-valid FEM Jacobian was computed and subset by each
  official level mask. The forward linearization is independent
  of mask selection; this is algebraically equivalent to
  recomputing the Jacobian for each level.
- Four right-hand sides were solved together per level using
  the same official normal equations.
- No image flips or rotations were introduced to improve scores.
- No data were read from any sealed EvaluationData directory.

## 7. Open questions for director

- Review `level1_orientation_grid.png` for GT/reconstruction
  frame agreement before adding the convention to RULES.md.
- Confirm acceptance of algebraically equivalent Jacobian/RHS
  reuse as a reproduction of the official baseline.
"""
        REPORT.write_text(report, encoding="utf-8")

        # Append trace rows using the existing Markdown table schema.
        with TRACE.open("a", encoding="utf-8") as f:
            f.write("\n\n## S01 numerical trace\n\n")
            f.write("| " + " | ".join(trace_header) + " |\n")
            f.write("|" + "|".join(["---"] * len(trace_header)) + "|\n")
            for record in trace_rows:
                f.write(
                    trace_cells(trace_header, record, script_sha)
                    + "\n"
                )

        registry_row = (
            f"| {RUN_NAME} | S01 | "
            f"03_scripts/01_audit_ktc.py@{script_sha} | "
            f"04_runs/EAG_S01_audit/input_sha256.json | "
            f"N/A | 04_runs/EAG_S01_audit/ | PASS | "
            f"{date.today().isoformat()} |\n"
        )
        with REGISTRY.open("a", encoding="utf-8") as f:
            f.write(registry_row)

        print("S01 STATUS: PASS", flush=True)
        print(f"SCRIPT SHA256: {script_sha}", flush=True)
        print(f"REPORT SHA256: {sha(REPORT)}", flush=True)
        print(f"RUN DIRECTORY: {RUN}", flush=True)
        print("STOP: Send S01 report to director before S02", flush=True)

    except Exception:
        details = traceback.format_exc()
        (RUN / "failure.txt").write_text(
            details, encoding="utf-8"
        )
        if not REPORT.exists():
            REPORT.write_text(
                "# S01 report\n\n"
                "**Status: BLOCKED**\n\n"
                "Execution stopped; see "
                "`04_runs/EAG_S01_audit/failure.txt`.\n\n"
                "No S01 result is certified.\n",
                encoding="utf-8",
            )
        if RUN_NAME not in REGISTRY.read_text(encoding="utf-8"):
            with REGISTRY.open("a", encoding="utf-8") as f:
                f.write(
                    f"| {RUN_NAME} | S01 | "
                    f"03_scripts/01_audit_ktc.py@{sha(SCRIPT)} | "
                    f"N/A | N/A | 04_runs/EAG_S01_audit/ | "
                    f"BLOCKED | {date.today().isoformat()} |\n"
                )
        raise


if __name__ == "__main__":
    main()
