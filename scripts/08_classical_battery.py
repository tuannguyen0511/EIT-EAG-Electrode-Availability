#!/usr/bin/env python3
"""EIT_EAG S08: official KTC classical battery, Director 2026-10-24."""

# Sealed-data guard, before scientific imports.
import builtins
import io
import os

def guard(path):
    if isinstance(path, (str, bytes, os.PathLike)):
        if "evaluationdata" in os.fsdecode(path).casefold():
            raise PermissionError("SEALED EvaluationData ACCESS FORBIDDEN")

_original_open = builtins.open
_original_io_open = io.open

def safe_open(path, *args, **kwargs):
    guard(path)
    return _original_open(path, *args, **kwargs)

def safe_io_open(path, *args, **kwargs):
    guard(path)
    return _original_io_open(path, *args, **kwargs)

builtins.open = safe_open
io.open = safe_io_open

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import types
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
VENDOR = ROOT / "03_scripts/ktc_vendor"
REAL = ROOT / "01_data_real/REAL03_KTC2023"
TRAIN = REAL / "Codes_Python/Codes_Python/TrainingData"
V1 = ROOT / "02_data_sim/SIM_KTC32_V1"
RUN = ROOT / "04_runs/EAG_S08_classical"
BATTERY = ROOT / "04_runs/EAG_S02_masks_A1/mask_battery_v1.json"
MAP06 = ROOT / "04_runs/EAG_S06_eval_seed42/mask_unique_map.csv"
S01_SCORES = ROOT / "04_runs/EAG_S01_audit/scores.csv"
MESH_PATH = VENDOR / "Mesh_sparse.mat"
HANDOFF = ROOT / "00_docs/handoff_S08"

EXPECTED = {
    "split": "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    "battery": "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7",
    "map06": "e297a9bf3b9bef6fe7893662b9f4e6814786bd24f94370ede5ce41b74e3e3182",
    "s01_scores": "02c5ee838760b753de76b92660de94814fa556862691ffd7536e3352904f650c",
    "mesh": "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
    "d5": "75b5482789264c40cd1b20745dd6f7e07d1c2aa902819e26106bfa66672190ae",
}

SHARD_COLUMNS = [
    "seed", "sample_id", "mask_id", "mask_hash",
    "canonical_mask_id", "family", "k", "rotation",
    "N_valid", "N_inj", "score_ktc", "dice_1", "dice_2",
    "dice_1_empty", "dice_2_empty",
]

LOG_COLUMNS = [
    "utc", "mask_id", "sha256", "prediction_sha256",
    "rows", "action", "reason",
]

def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + message)

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    guard(path)
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def pinned(path, expected, label):
    hard(path.is_file(), f"missing {label}: {path}")
    actual = sha256(path)
    hard(actual == expected, f"{label} SHA mismatch: {actual}")
    print(f"{label}_SHA_PASS", flush=True)

def atomic_text(path, content):
    tmp = path.with_name(path.name + ".tmp")
    hard(not tmp.exists(), f"existing temp file: {tmp}")
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

def atomic_json(path, data):
    atomic_text(path, json.dumps(
        data, indent=2, ensure_ascii=False
    ) + "\n")

def atomic_parquet(frame, path):
    tmp = path.with_name(path.name + ".tmp")
    hard(not tmp.exists(), f"existing temp file: {tmp}")
    try:
        frame.to_parquet(tmp, index=False, engine="pyarrow")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

def atomic_npz(path, ids, predictions):
    tmp = path.with_name(path.name + ".tmp")
    hard(not tmp.exists(), f"existing temp file: {tmp}")
    try:
        with tmp.open("xb") as f:
            np.savez_compressed(
                f,
                sample_ids=np.asarray(ids, dtype=np.int32),
                prediction=np.asarray(predictions, dtype=np.uint8),
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

def append_log(path, record):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(record)
        f.flush()
        os.fsync(f.fileno())

def verify_handoff():
    sums = HANDOFF / "SHA256SUMS.txt"
    hard(sums.is_file(), "missing handoff SHA256SUMS")
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, filename = line.split(None, 1)
        filename = filename.strip().lstrip("*")
        path = HANDOFF / filename
        hard(path.is_file(), f"handoff file missing: {filename}")
        hard(sha256(path) == expected,
             f"handoff SHA mismatch: {filename}")

    for name in (
        "KTCFwd.py", "KTCMeshing.py", "KTCRegularization.py",
        "KTCScoring.py", "KTCAux.py",
    ):
        hard(
            sha256(VENDOR / name) == sha256(HANDOFF / name),
            f"vendor differs from handoff: {name}",
        )
    print("HANDOFF_AND_VENDOR_SHA_PASS", flush=True)

def admin_preflight():
    pinned(
        ROOT / "06_prereg/PILOT_GATES_AMENDMENT_D5.md",
        EXPECTED["d5"], "D5",
    )
    pinned(V1 / "split.csv", EXPECTED["split"], "SPLIT")
    pinned(BATTERY, EXPECTED["battery"], "BATTERY")
    pinned(MAP06, EXPECTED["map06"], "S06_MASK_MAP")
    pinned(S01_SCORES, EXPECTED["s01_scores"], "S01_SCORES")
    pinned(MESH_PATH, EXPECTED["mesh"], "MESH")

    rules = (ROOT / "RULES.md").read_text(encoding="utf-8-sig")
    hard(
        re.search(r"(?m)^\s*12\.\s+Never run Deep Research", rules)
        is not None,
        "Rule 12 missing",
    )

    registry = (
        ROOT / "RUN_REGISTRY.md"
    ).read_text(encoding="utf-8-sig")
    hard(
        "seeds 43/44 CANCELLED for the pilot" in registry,
        "D-4 cancellation not recorded",
    )
    hard(
        "D-5 = 06_prereg/PILOT_GATES_AMENDMENT_D5.md"
        in registry,
        "D-5 not recorded",
    )

    verify_handoff()
    print("S08_ADMIN_PASS", flush=True)

# Identical to the S01 mesh loader.
def mesh_from_mat(d, suffix):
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

# Identical to S01, preserving main.py loop_stop=75.
def official_mask(level, inj, loop_stop):
    vincl = np.ones((31, 76), dtype=bool)
    rmind = np.arange(0, 2 * (level - 1), 1)
    for ii in range(0, loop_stop):
        for jj in rmind:
            if inj[jj, ii]:
                vincl[:, ii] = False
            vincl[jj, :] = False
    return vincl, vincl.T.flatten()

# Identical to the official three-level Otsu mapping in S01.
def segment_official(image):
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

def dice_score(gt, pred, cls):
    a = gt == cls
    b = pred == cls
    na = int(a.sum())
    nb = int(b.sum())
    empty = na == 0 and nb == 0
    value = (
        1.0 if empty
        else 2.0 * float(np.logical_and(a, b).sum()) / (na + nb)
    )
    return value, empty

def discover_training():
    hard((TRAIN / "ref.mat").is_file(),
         "Python KTC TrainingData/ref.mat missing")
    for i in range(1, 5):
        hard((TRAIN / f"data{i}.mat").is_file(),
             f"training data{i}.mat missing")

    found = {i: [] for i in range(1, 5)}
    for directory, dirs, files in os.walk(REAL, followlinks=False):
        dirs[:] = [
            d for d in dirs
            if "evaluationdata" not in d.casefold()
        ]
        for i in range(1, 5):
            name = f"true{i}.mat"
            if name in files:
                found[i].append(Path(directory) / name)

    gt_paths = []
    for i in range(1, 5):
        paths = found[i]
        hard(bool(paths), f"true{i}.mat missing")
        hard(len({sha256(p) for p in paths}) == 1,
             f"conflicting true{i}.mat copies")
        gt_paths.append(paths[0])
    return gt_paths

def setup_official():
    print("S08_SETUP: loading official KTC mesh/reference", flush=True)

    # Only the real KTC reference defines the noise model.
    ref_path = TRAIN / "ref.mat"
    dref = loadmat(ref_path)
    inj = np.asarray(dref["Injref"], dtype=np.float64)
    mpat = np.asarray(dref["Mpat"], dtype=np.float64)
    uelref = np.asarray(
        dref["Uelref"], dtype=np.float64
    ).reshape(-1)

    hard(inj.shape == (32, 76), "Injref shape mismatch")
    hard(mpat.shape == (32, 31), "Mpat shape mismatch")
    hard(uelref.shape == (2356,), "Uelref shape mismatch")
    hard(np.isfinite(uelref).all(), "Uelref not finite")

    mesh_data = loadmat(MESH_PATH)
    mesh = mesh_from_mat(mesh_data, "")
    mesh2 = mesh_from_mat(mesh_data, "2")
    hard(len(mesh2.elfaces) == 32, "mesh2 electrode count")

    sigma0 = np.ones((len(mesh.g), 1))
    z = 1e-6 * np.ones((32, 1))

    solver = KTCFwd.EITFEM(
        mesh2, inj, mpat, np.ones((31, 76), dtype=bool)
    )
    prior = KTCRegularization.SMPrior(
        mesh.g, 0.115, 0.05**2, sigma0
    )
    reg = prior.L.T @ prior.L

    solver.SetInvGamma(
        0.05, 0.01, uelref.reshape(-1, 1)
    )
    weights = np.asarray(
        solver.InvGamma_n.diagonal()
    ).reshape(-1)

    jacobian = np.asarray(
        solver.Jacobian(sigma0.copy(), z.copy())
    )

    hard(
        jacobian.shape == (2356, len(mesh.g)),
        f"Jacobian shape mismatch: {jacobian.shape}",
    )
    hard(weights.shape == (2356,), "noise weight shape")
    hard(np.isfinite(jacobian).all(), "Jacobian nonfinite")
    hard(np.isfinite(weights).all(), "noise weights nonfinite")

    print(
        f"S08_SETUP_PASS nodes={len(mesh.g)} "
        f"measurements=2356",
        flush=True,
    )

    return {
        "mesh": mesh,
        "inj": inj,
        "mpat": mpat,
        "uelref": uelref,
        "J": jacobian,
        "w": weights,
        "reg": reg,
        "ref_path": ref_path,
    }

def reconstruction_operator(ctx, mask):
    Jm = ctx["J"][mask, :]
    wm = ctx["w"][mask]
    A = Jm.T @ (wm[:, None] * Jm) + ctx["reg"]
    B = Jm.T * wm
    R = np.linalg.solve(A, B)
    hard(
        R.shape == (ctx["J"].shape[1], int(mask.sum())),
        "reconstruction operator shape mismatch",
    )
    hard(np.isfinite(R).all(), "operator nonfinite")
    return R

def official_score(gt, pred):
    score = float(KTCScoring.scoringFunction(gt, pred))
    hard(np.isfinite(score), "official KTC score nonfinite")
    return score

def hard_precheck(ctx):
    print("=== S08 HARD PRECHECK: 8 S01 SCORES ===", flush=True)
    gt_paths = discover_training()

    expected_table = pd.read_csv(S01_SCORES)
    expected = {
        (int(row.phantom), int(row.level)): float(row.score)
        for row in expected_table.itertuples(index=False)
    }

    locked = {
        (1, 1): 0.6973853498331757,
        (1, 7): 0.3867057514110655,
        (2, 1): 0.766453725094399,
        (2, 7): 0.44786014086575165,
        (3, 1): 0.8535950652045055,
        (3, 7): 0.7133799742137749,
        (4, 1): 0.6685261209418513,
        (4, 7): 0.21671879121753165,
    }

    for key, value in locked.items():
        hard(key in expected, f"S01 reference missing: {key}")
        hard(abs(expected[key] - value) <= 1e-12,
             f"S01 locked score mismatch: {key}")

    deltas = []
    truths = []
    input_paths = [ctx["ref_path"], MESH_PATH, S01_SCORES]

    for i in range(1, 5):
        data_path = TRAIN / f"data{i}.mat"
        data = loadmat(data_path)
        hard(np.array_equal(data["Inj"], ctx["inj"]),
             f"P{i} Inj mismatch")
        hard(np.array_equal(data["Mpat"], ctx["mpat"]),
             f"P{i} Mpat mismatch")

        uel = np.asarray(
            data["Uel"], dtype=np.float64
        ).reshape(-1)
        hard(uel.shape == (2356,), f"P{i} Uel shape")
        deltas.append(uel - ctx["uelref"])

        gt_data = loadmat(gt_paths[i - 1])
        gt = np.asarray(gt_data["truth"])
        hard(gt.shape == (256, 256), f"P{i} GT shape")
        hard(np.isin(gt, (0, 1, 2)).all(),
             f"P{i} GT classes")
        truths.append(gt)
        input_paths.extend([data_path, gt_paths[i - 1]])

    delta_matrix = np.column_stack(deltas)
    results = []

    for level in (1, 7):
        _, mask = official_mask(level, ctx["inj"], 75)
        expected_n = 2356 if level == 1 else 513
        hard(int(mask.sum()) == expected_n,
             f"L{level} official mask count")

        print(
            f"S08_PRECHECK_OPERATOR L{level} "
            f"N_valid={int(mask.sum())}",
            flush=True,
        )
        R = reconstruction_operator(ctx, mask)
        reco = R @ delta_matrix[mask, :]

        for i in range(4):
            image = KTCAux.interpolateRecoToPixGrid(
                reco[:, i:i+1], ctx["mesh"]
            )
            hard(image.shape == (256, 256),
                 f"P{i+1} L{level} image shape")
            segmented = segment_official(image)
            score = official_score(truths[i], segmented)
            target = expected[(i + 1, level)]
            diff = abs(score - target)

            result = {
                "phantom": i + 1,
                "level": level,
                "observed": score,
                "reference": target,
                "abs_delta": diff,
                "pass": bool(diff <= 1e-9),
            }
            results.append(result)

            print(
                f"PRECHECK P{i+1} L{level}: "
                f"observed={score:.16g} "
                f"reference={target:.16g} "
                f"delta={diff:.3g} "
                f"{'PASS' if result['pass'] else 'FAIL'}",
                flush=True,
            )

            hard(
                result["pass"],
                f"S01 score mismatch P{i+1} L{level}: "
                f"abs_delta={diff}",
            )

    hard(len(results) == 8, "precheck coverage")
    print("S08_HARD_PRECHECK_PASS: 8/8", flush=True)

    return results, {
        str(p.relative_to(ROOT)): sha256(p)
        for p in input_paths
    }

def battery_info(ctx):
    data = json.loads(BATTERY.read_text(encoding="utf-8-sig"))
    masks = data["masks"]
    hard(len(masks) == 196, "battery must contain 196 masks")

    infos = []
    canonical = {}
    seen_ids = set()

    for item in masks:
        mid = str(item["id"])
        hard(mid not in seen_ids, f"duplicate mask ID {mid}")
        seen_ids.add(mid)

        off = np.asarray(item["E_off"], dtype=np.int64) - 1
        hard(np.all((off >= 0) & (off < 32)),
             f"invalid electrodes {mid}")
        hard(len(np.unique(off)) == len(off),
             f"duplicate electrodes {mid}")

        inj_ok = np.all(ctx["inj"][off, :] == 0, axis=0)
        meas_ok = np.all(ctx["mpat"][off, :] == 0, axis=0)
        valid = np.ascontiguousarray(
            (inj_ok[:, None] & meas_ok[None, :])
            .reshape(-1)
            .astype(np.bool_)
        )
        n_valid = int(valid.sum())
        n_inj = int(
            valid.reshape(76, 31).any(axis=1).sum()
        )

        hard(n_valid == int(item["N_valid"]),
             f"N_valid mismatch {mid}")
        hard(n_inj == int(item["N_inj"]),
             f"N_inj mismatch {mid}")
        hard(len(off) == int(item["k"]),
             f"k mismatch {mid}")

        digest = hashlib.sha256(
            valid.tobytes(order="C")
        ).hexdigest()
        if digest not in canonical:
            canonical[digest] = mid

        infos.append({
            "mask_id": mid,
            "mask_hash": digest,
            "canonical_mask_id": canonical[digest],
            "family": str(item["family"]),
            "k": int(item["k"]),
            "rotation": str(item["rotation"]),
            "N_valid": n_valid,
            "N_inj": n_inj,
            "mask": valid,
        })

    hard(len(canonical) == 168,
         f"expected 168 unique masks, got {len(canonical)}")

    mapping = pd.DataFrame([
        {
            "mask_id": x["mask_id"],
            "mask_hash": x["mask_hash"],
            "canonical_mask_id": x["canonical_mask_id"],
        }
        for x in infos
    ])
    frozen = pd.read_csv(MAP06, dtype=str)
    hard(
        set(mapping.columns).issubset(frozen.columns),
        "S06 mask map schema",
    )
    frozen = frozen[mapping.columns.tolist()]
    hard(
        mapping.equals(frozen),
        "S08 physical mask map differs from frozen S06 map",
    )

    print(
        "S08_MASK_MAP_PASS: 196 IDs / 168 unique hashes",
        flush=True,
    )
    return infos

def first_200_test_ids():
    with (V1 / "split.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    test_ids = [
        int(row["id"])
        for row in rows
        if row["split"] == "test"
    ]
    hard(len(test_ids) == 600, "test split != 600")
    hard(len(set(test_ids)) == 600, "duplicate test IDs")
    ids = test_ids[:200]
    hard(len(ids) == 200, "first-200 coverage")
    return ids

def read_sample(sid):
    path = V1 / f"sample_{sid:06d}.mat"
    hard(path.is_file(), f"missing sample {sid}")

    data = loadmat(
        path, variable_names=["U", "Uref", "gt"]
    )
    u = np.asarray(data["U"], dtype=np.float64).reshape(-1)
    ref = np.asarray(
        data["Uref"], dtype=np.float64
    ).reshape(-1)
    gt = np.asarray(data["gt"])

    hard(u.shape == ref.shape == (2356,),
         f"voltage shape sample {sid}")
    hard(gt.shape == (256, 256),
         f"GT shape sample {sid}")
    hard(np.isfinite(u).all() and np.isfinite(ref).all(),
         f"nonfinite voltages sample {sid}")
    hard(np.isin(gt, (0, 1, 2)).all(),
         f"GT classes sample {sid}")

    return u - ref, gt.astype(np.uint8)

def read_200_samples(ids):
    records = [read_sample(sid) for sid in ids]
    du = np.stack([r[0] for r in records])
    gt = np.stack([r[1] for r in records])
    print("S08_TEST_200_LOADED_AFTER_HARD_PRECHECK", flush=True)
    return du, gt

def logged_hashes(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {
            (
                row["mask_id"],
                row["sha256"],
                row["prediction_sha256"],
            )
            for row in csv.DictReader(f)
        }

def verified_shard(info, ids, log_entries):
    mid = info["mask_id"]
    shard = RUN / "shards" / f"mask_{mid}.parquet"
    pred_path = RUN / "predictions" / f"mask_{mid}_first20.npz"

    if not shard.is_file() or not pred_path.is_file():
        return False

    try:
        shard_hash = sha256(shard)
        pred_hash = sha256(pred_path)
        if (mid, shard_hash, pred_hash) not in log_entries:
            return False

        frame = pd.read_parquet(shard)
        if list(frame.columns) != SHARD_COLUMNS:
            return False
        if len(frame) != 200:
            return False
        if frame["sample_id"].astype(int).tolist() != ids:
            return False

        for key in (
            "mask_id", "mask_hash", "canonical_mask_id",
            "family", "k", "rotation", "N_valid", "N_inj",
        ):
            if not bool((frame[key].astype(str) ==
                         str(info[key])).all()):
                return False

        if not bool((frame["seed"] == "classical").all()):
            return False
        for key in ("score_ktc", "dice_1", "dice_2"):
            if not np.isfinite(
                frame[key].to_numpy(dtype=np.float64)
            ).all():
                return False

        with np.load(pred_path, allow_pickle=False) as npz:
            if set(npz.files) != {"sample_ids", "prediction"}:
                return False
            saved_ids = npz["sample_ids"]
            prediction = npz["prediction"]

        if not np.array_equal(
            saved_ids, np.asarray(ids[:20], dtype=np.int32)
        ):
            return False
        if prediction.shape != (20, 256, 256):
            return False
        if prediction.dtype != np.uint8:
            return False
        if not np.isin(prediction, (0, 1, 2)).all():
            return False

        return True
    except Exception:
        return False

def compute_shard(info, ids, reco, gt, mesh):
    mid = info["mask_id"]
    rows = []
    predictions = []

    for i, sid in enumerate(ids):
        image = KTCAux.interpolateRecoToPixGrid(
            reco[:, i:i+1], mesh
        )
        hard(image.shape == (256, 256),
             f"image shape {mid} sample {sid}")

        pred = segment_official(image)
        hard(np.isin(pred, (0, 1, 2)).all(),
             f"invalid prediction {mid} sample {sid}")

        score = official_score(gt[i], pred)
        d1, e1 = dice_score(gt[i], pred, 1)
        d2, e2 = dice_score(gt[i], pred, 2)

        rows.append({
            "seed": "classical",
            "sample_id": sid,
            "mask_id": mid,
            "mask_hash": info["mask_hash"],
            "canonical_mask_id": info["canonical_mask_id"],
            "family": info["family"],
            "k": info["k"],
            "rotation": info["rotation"],
            "N_valid": info["N_valid"],
            "N_inj": info["N_inj"],
            "score_ktc": score,
            "dice_1": d1,
            "dice_2": d2,
            "dice_1_empty": e1,
            "dice_2_empty": e2,
        })
        if i < 20:
            predictions.append(pred.astype(np.uint8))

    hard(len(rows) == 200, f"shard rows {mid}")
    frame = pd.DataFrame(rows, columns=SHARD_COLUMNS)
    frame["rotation"] = frame["rotation"].astype("string")
    frame["seed"] = frame["seed"].astype("string")

    shard = RUN / "shards" / f"mask_{mid}.parquet"
    pred_path = RUN / "predictions" / f"mask_{mid}_first20.npz"

    atomic_parquet(frame, shard)
    atomic_npz(pred_path, ids[:20], predictions)

    return shard, pred_path

def input_hashes(training_hashes):
    paths = [
        V1 / "split.csv",
        BATTERY,
        MAP06,
        S01_SCORES,
        MESH_PATH,
        ROOT / "06_prereg/PILOT_GATES_AMENDMENT_D5.md",
        ROOT / "00_docs/plan/S08_HANDOFF.md",
        HANDOFF / "SHA256SUMS.txt",
    ]
    paths.extend(
        VENDOR / name
        for name in (
            "KTCFwd.py", "KTCMeshing.py",
            "KTCRegularization.py",
            "KTCScoring.py", "KTCAux.py",
        )
    )
    result = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in paths
    }
    result.update(training_hashes)
    return result

def aggregate(infos, ids):
    print("S08_AGGREGATION_START", flush=True)
    logs = logged_hashes(RUN / "shard_log.csv")
    frames = []

    for info in infos:
        hard(
            verified_shard(info, ids, logs),
            f"aggregate unverified shard {info['mask_id']}",
        )
        path = (
            RUN / "shards" /
            f"mask_{info['mask_id']}.parquet"
        )
        frames.append(pd.read_parquet(path))

    long = pd.concat(frames, ignore_index=True)
    hard(len(long) == 39200, "scores_long rows != 39200")
    hard(
        not long.duplicated(["sample_id", "mask_id"]).any(),
        "duplicate sample/mask pairs",
    )

    unique = long.loc[
        long["mask_id"] == long["canonical_mask_id"]
    ].copy()

    hard(len(unique) == 33600,
         "scores_unique rows != 33600")
    hard(
        not unique.duplicated(["sample_id", "mask_hash"]).any(),
        "duplicate unique sample/mask_hash pairs",
    )
    hard(
        unique.groupby("sample_id")["mask_hash"].nunique()
        .eq(168).all(),
        "unique mask coverage",
    )

    # Duplicated physical masks must produce identical scores.
    consistency = long.groupby(
        ["sample_id", "mask_hash"]
    )["score_ktc"].nunique()
    hard(
        bool(consistency.eq(1).all()),
        "duplicate physical masks disagree in KTC scores",
    )

    full_hashes = {
        info["mask_hash"]
        for info in infos if info["k"] == 0
    }
    hard(len(full_hashes) == 1,
         "full-data mask not unique")
    full_hash = next(iter(full_hashes))
    full = unique.loc[unique["mask_hash"] == full_hash]
    hard(len(full) == 200, "full-data coverage")

    per_k = (
        unique.groupby("k")["score_ktc"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    hard(
        set(per_k["k"]) == {0, 2, 4, 6, 8, 10, 12},
        "per-k coverage",
    )

    atomic_parquet(long, RUN / "scores_long.parquet")
    atomic_parquet(unique, RUN / "scores_unique.parquet")

    summary = {
        "status": "S08_COMPLETE_NO_SCORE_GATE",
        "n_samples": 200,
        "n_mask_ids": 196,
        "n_unique_masks": 168,
        "scores_long_rows": len(long),
        "scores_unique_rows": len(unique),
        "full_data_mean_score_ktc": float(
            full["score_ktc"].mean()
        ),
        "full_data_std_score_ktc": float(
            full["score_ktc"].std()
        ),
        "per_k_unique": per_k.to_dict(orient="records"),
        "scores_long_sha256": sha256(
            RUN / "scores_long.parquet"
        ),
        "scores_unique_sha256": sha256(
            RUN / "scores_unique.parquet"
        ),
    }
    atomic_json(RUN / "summary.json", summary)
    print("S08_AGGREGATION_PASS: 39200 / 33600", flush=True)
    print(
        "S08_FULL_DATA_MEAN:",
        summary["full_data_mean_score_ktc"],
        flush=True,
    )
    return summary

def evaluate(ctx, precheck, training_hashes, resume):
    start = perf_counter()
    ids = first_200_test_ids()
    infos = battery_info(ctx)

    ids_text = "".join(f"{sid}\n" for sid in ids)
    ids_sha = hashlib.sha256(
        ids_text.encode("utf-8")
    ).hexdigest()

    provenance_path = RUN / "provenance.json"
    hashes = input_hashes(training_hashes)

    current = {
        "status": "IN_PROGRESS",
        "seed": "classical",
        "script_sha256": sha256(SCRIPT),
        "input_sha256": hashes,
        "test_ids_200_sha256": ids_sha,
        "precheck": precheck,
        "precheck_status": "8_OF_8_PASS",
        "S1_operator_per_unique_mask_hash": True,
        "S2_interpolation_matrix": False,
        "noise_reference": str(
            ctx["ref_path"].relative_to(ROOT)
        ),
        "noise_reference_field": "Uelref",
        "sample_delta": "U - Uref",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "pyarrow_version": __import__("pyarrow").__version__,
        "started_utc": utc(),
        "ended_utc": None,
    }

    if resume:
        hard(RUN.is_dir(), "--resume requires existing run")
        hard(provenance_path.is_file(),
             "resume provenance missing")
        prior = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )
        for key in (
            "seed", "script_sha256", "input_sha256",
            "test_ids_200_sha256", "precheck_status",
            "S1_operator_per_unique_mask_hash",
            "S2_interpolation_matrix",
            "noise_reference", "noise_reference_field",
            "sample_delta",
        ):
            hard(prior.get(key) == current[key],
                 f"resume provenance mismatch: {key}")
        current["started_utc"] = prior["started_utc"]
        hard(
            (RUN / "test_ids_200.txt").is_file(),
            "resume test IDs file missing",
        )
        hard(
            sha256(RUN / "test_ids_200.txt") == ids_sha,
            "resume test IDs SHA mismatch",
        )
    else:
        hard(not RUN.exists(),
             "run folder exists; use --resume")
        RUN.mkdir(parents=True, exist_ok=False)
        (RUN / "shards").mkdir()
        (RUN / "predictions").mkdir()
        atomic_text(RUN / "test_ids_200.txt", ids_text)
        atomic_json(provenance_path, current)

    # FIRST sim-test MAT read occurs here, after HARD pre-check.
    du, gt = read_200_samples(ids)

    groups = OrderedDict()
    for info in infos:
        groups.setdefault(info["mask_hash"], []).append(info)

    log_path = RUN / "shard_log.csv"
    log_entries = logged_hashes(log_path)
    processed = 0
    skipped = 0

    for group_index, (digest, members) in enumerate(
        groups.items(), 1
    ):
        pending = [
            info for info in members
            if not verified_shard(info, ids, log_entries)
        ]

        if not pending:
            skipped += len(members)
            print(
                f"S08_GROUP_SKIP_VERIFIED "
                f"{group_index}/168 {members[0]['mask_id']}",
                flush=True,
            )
            continue

        print(
            f"S08_OPERATOR {group_index}/168 "
            f"canonical={members[0]['mask_id']} "
            f"N_valid={members[0]['N_valid']}",
            flush=True,
        )

        # One reconstruction operator for this unique mask hash.
        R = reconstruction_operator(ctx, members[0]["mask"])
        reco = R @ du[:, members[0]["mask"]].T
        hard(
            np.isfinite(reco).all(),
            f"nonfinite reconstruction {digest}",
        )

        for info in pending:
            mid = info["mask_id"]
            shard_path = (
                RUN / "shards" / f"mask_{mid}.parquet"
            )
            action = (
                "rerun" if shard_path.exists()
                else "computed"
            )

            shard, pred_path = compute_shard(
                info, ids, reco, gt, ctx["mesh"]
            )
            digest_shard = sha256(shard)
            digest_pred = sha256(pred_path)

            append_log(log_path, {
                "utc": utc(),
                "mask_id": mid,
                "sha256": digest_shard,
                "prediction_sha256": digest_pred,
                "rows": 200,
                "action": action,
                "reason": (
                    "first_run" if action == "computed"
                    else "invalid_or_unverified_previous_shard"
                ),
            })
            log_entries.add((
                mid, digest_shard, digest_pred
            ))
            processed += 1
            print(
                f"S08_SHARD_DONE {mid} "
                f"rows=200 action={action}",
                flush=True,
            )

        del R, reco

    summary = aggregate(infos, ids)
    current["status"] = "S08_COMPLETE_NO_SCORE_GATE"
    current["ended_utc"] = utc()
    current["wall_seconds_this_invocation"] = (
        perf_counter() - start
    )
    current["shards_computed_this_invocation"] = processed
    current["shards_skipped_verified"] = skipped
    current["outputs_sha256"] = {
        "scores_long.parquet": summary[
            "scores_long_sha256"
        ],
        "scores_unique.parquet": summary[
            "scores_unique_sha256"
        ],
        "summary.json": sha256(RUN / "summary.json"),
        "shard_log.csv": sha256(log_path),
        "test_ids_200.txt": sha256(
            RUN / "test_ids_200.txt"
        ),
    }
    atomic_json(provenance_path, current)

    print("S08_COMPLETE_NO_SCORE_GATE", flush=True)
    print(
        "S08_PROVENANCE_SHA256:",
        sha256(provenance_path),
        flush=True,
    )
    print(
        "S08_SUMMARY_SHA256:",
        sha256(RUN / "summary.json"),
        flush=True,
    )

def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--precheck", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    hard(
        not args.resume or args.evaluate,
        "--resume requires --evaluate",
    )

    if args.evaluate:
        if args.resume:
            hard(RUN.is_dir(), "resume run folder missing")
        else:
            hard(not RUN.exists(),
                 "fresh run folder already exists")

    admin_preflight()

    ctx = setup_official()
    precheck, training_hashes = hard_precheck(ctx)

    if args.precheck:
        print("S08_PRECHECK_ONLY_COMPLETE", flush=True)
        print("NO_SIM_TEST_MAT_READ", flush=True)
        print("NO_RUN_FOLDER_CREATED", flush=True)
        return

    evaluate(
        ctx, precheck, training_hashes, args.resume
    )

if __name__ == "__main__":
    # S01-safe shim for the unused vendor KTCcircmesh import.
    sys.path.insert(0, str(VENDOR))

    if importlib.util.find_spec("KTCcircmesh") is None:
        source = (
            VENDOR / "KTCMeshing.py"
        ).read_text(encoding="utf-8-sig")
        match = re.search(
            r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$",
            source,
        )
        hard(match is not None,
             "unexpected KTCMeshing import structure")
        remaining = (
            source[:match.start()] + source[match.end():]
        )
        hard(
            "KTCcircmesh" not in remaining,
            "KTCcircmesh actively used; shim forbidden",
        )
        sys.modules["KTCcircmesh"] = types.ModuleType(
            "KTCcircmesh"
        )

    import KTCFwd
    import KTCMeshing
    import KTCRegularization
    import KTCScoring
    import KTCAux

    main()
