from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "02_data_sim/SIM_KTC32_V1"
S05 = ROOT / "03_scripts/05_train_b0_seed42.py"
RUN05 = ROOT / "04_runs/EAG_S05_B0_seed42"
S04 = ROOT / "04_runs/EAG_S04_oed/status.json"
BATTERY = ROOT / "04_runs/EAG_S02_masks_A1/mask_battery_v1.json"
BATTERY_SHA = BATTERY.with_suffix(".sha256")

EXPECTED_S05 = (
    "2c8a27b1e663cc0c2212bee24569e7d332576aca2eea8c82450a211bb27b76bd"
)
EXPECTED_BATTERY = (
    "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7"
)
EXPECTED_SPLIT = (
    "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f"
)


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_s05():
    spec = importlib.util.spec_from_file_location(
        "eag_s05_seed42_verified", S05
    )
    hard(spec is not None and spec.loader is not None,
         "cannot import verified S05")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preflight():
    print("=== S06 SEED42 PREFLIGHT ===", flush=True)

    hard(S05.is_file(), "S05 source missing")
    hard(sha256(S05) == EXPECTED_S05, "S05 source SHA mismatch")
    print("S05_SOURCE_SHA_PASS", flush=True)

    hard(BATTERY.is_file(), "mask battery missing")
    hard(BATTERY_SHA.is_file(), "mask battery checksum missing")
    hard(sha256(BATTERY) == EXPECTED_BATTERY,
         "mask battery SHA mismatch")

    recorded = BATTERY_SHA.read_text(
        encoding="utf-8-sig"
    ).strip().split()[0]

    hard(recorded == EXPECTED_BATTERY,
         "recorded battery checksum mismatch")
    print("BATTERY_SHA_PASS", flush=True)

    hard(S04.is_file(), "S04 status missing")
    s04 = json.loads(S04.read_text(encoding="utf-8"))
    hard(s04.get("status") == "S04_HARD_PASS",
         "S04 not HARD_PASS")
    hard(s04.get("battery_sha256") == EXPECTED_BATTERY,
         "S04 battery SHA mismatch")
    hard(s04.get("n_masks") == 196,
         "S04 mask count mismatch")
    print("S04_HARD_PASS_CONFIRMED", flush=True)

    split = V1 / "split.csv"
    hard(split.is_file(), "V1 split missing")
    hard(sha256(split) == EXPECTED_SPLIT,
         "V1 split SHA mismatch")

    with split.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    test_ids = [
        int(row["id"]) for row in rows
        if row["split"] == "test"
    ]

    hard(len(rows) == 6000, "V1 split row count mismatch")
    hard(len(test_ids) == 600, "test split count mismatch")
    hard(len(set(test_ids)) == 600, "duplicate test IDs")
    print("TEST_SPLIT_METADATA_PASS: 600", flush=True)

    s05 = load_s05()

    # Frozen validation only; no test MAT is opened.
    _, _, _, physical_mask, _ = s05.frozen_preflight()
    s05.metric_preflight()

    data = json.loads(BATTERY.read_text(encoding="utf-8-sig"))
    masks = data.get("masks")

    hard(isinstance(masks, list), "invalid battery schema")
    hard(len(masks) == 196, "battery must have 196 masks")
    hard(int(data.get("n_masks", -1)) == 196,
         "battery metadata count mismatch")

    ids = set()
    families = set()
    k_values = set()

    for item in masks:
        mid = item["id"]
        hard(mid not in ids, "duplicate mask ID")
        ids.add(mid)

        family = item["family"]
        k = int(item["k"])
        off = item["E_off"]

        hard(family in {"C", "D", "P", "R"},
             f"invalid family: {mid}")
        hard(k in {0, 2, 4, 6, 8, 10, 12},
             f"invalid k: {mid}")
        hard(len(off) == k, f"k/E_off mismatch: {mid}")

        mask, n_inj = physical_mask(off)

        hard(int(mask.sum()) == int(item["N_valid"]),
             f"N_valid mismatch: {mid}")
        hard(n_inj == int(item["N_inj"]),
             f"N_inj mismatch: {mid}")

        families.add(family)
        k_values.add(k)

    hard(families == {"C", "D", "P", "R"},
         "incomplete mask families")
    hard(k_values == {0, 2, 4, 6, 8, 10, 12},
         "incomplete k values")

    print("MASK_PHYSICS_PASS: 196", flush=True)

    status_path = RUN05 / "status.json"
    checkpoint = RUN05 / "best.pt"

    hard(status_path.is_file(), "S05 status missing")
    hard(checkpoint.is_file(), "best.pt missing")

    status = json.loads(status_path.read_text(encoding="utf-8"))

    hard(status.get("status") == "S05_HARD_PASS",
         "S05 status invalid")
    hard(int(status.get("seed", -1)) == 42,
         "S05 seed mismatch")
    hard(int(status.get("best_epoch", -1)) == 136,
         "best epoch mismatch")
    hard(int(status.get("epochs_completed", -1)) == 150,
         "S05 epochs incomplete")
    hard(status.get("test_split_evaluated") is False,
         "S05 test status unexpected")
    hard(
        sha256(checkpoint) == status["best_checkpoint_sha256"],
        "best.pt SHA mismatch"
    )

    print("BEST_CHECKPOINT_SHA_PASS", flush=True)
    print("BEST_EPOCH: 136", flush=True)

    hard(torch.cuda.is_available(), "CUDA unavailable")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    print("S06_SEED42_PREFLIGHT_PASS", flush=True)
    print("NO_TEST_MAT_READ", flush=True)
    print("NO_CHECKPOINT_LOADED", flush=True)
    print("NO_EVALUATION_EXECUTED", flush=True)
    print("NO_DATA_MODIFIED", flush=True)



# S06 seed-42 evaluator — Director authorization 2026-10-23 14:30.
# Test MAT access is prohibited until H1–H4 pass.
from datetime import datetime, timezone
from time import perf_counter
from scipy.io import loadmat
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

RUN06 = ROOT / "04_runs/EAG_S06_eval_seed42"
CHECKPOINT = RUN05 / "best.pt"
EXPECTED_CHECKPOINT = (
    "e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1"
)
TARGET_VAL = 0.7098539306264502
BOOTSTRAPS = 10000
SEED = 42


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path, content):
    tmp = path.with_name(path.name + ".tmp")
    hard(not tmp.exists(), f"temporary file exists: {tmp}")
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def atomic_parquet(df, path):
    tmp = path.with_name(path.name + ".tmp")
    hard(not tmp.exists(), f"temporary file exists: {tmp}")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_npz(path, sample_ids, preds):
    tmp = path.with_name(path.name + ".tmp")
    hard(not tmp.exists(), f"temporary file exists: {tmp}")
    try:
        with tmp.open("xb") as f:
            np.savez_compressed(
                f,
                sample_ids=np.asarray(sample_ids, dtype=np.int32),
                prediction=np.asarray(preds, dtype=np.uint8),
            )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class DoubleConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FCUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4712, 4096)
        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.dec3 = DoubleConv(384, 128)
        self.dec2 = DoubleConv(192, 64)
        self.dec1 = DoubleConv(96, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        x = self.fc(x).reshape(-1, 1, 64, 64)
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))

        d3 = F.interpolate(
            e4, size=e3.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        d3 = self.dec3(torch.cat((d3, e3), dim=1))

        d2 = F.interpolate(
            d3, size=e2.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        d2 = self.dec2(torch.cat((d2, e2), dim=1))

        d1 = F.interpolate(
            d2, size=e1.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        d1 = self.dec1(torch.cat((d1, e1), dim=1))

        return F.interpolate(
            self.out(d1), size=(256, 256),
            mode="bilinear", align_corners=False,
        )


def read_sample(sid):
    path = V1 / f"sample_{sid:06d}.mat"
    hard(path.is_file(), f"missing sample {sid}")
    data = loadmat(path, variable_names=["U", "Uref", "gt"])
    u = np.asarray(data["U"], dtype=np.float64).reshape(-1)
    ref = np.asarray(data["Uref"], dtype=np.float64).reshape(-1)
    gt = np.asarray(data["gt"])
    hard(u.shape == ref.shape == (2356,), f"voltage shape {sid}")
    hard(gt.shape == (256, 256), f"GT shape {sid}")
    hard(np.isfinite(u).all() and np.isfinite(ref).all(),
         f"nonfinite voltage {sid}")
    hard(np.isin(gt, [0, 1, 2]).all(), f"invalid GT {sid}")
    return u, ref, gt.astype(np.uint8)


def read_partition(ids):
    records = [read_sample(sid) for sid in ids]
    return (
        np.stack([r[0] for r in records]),
        np.stack([r[1] for r in records]),
        np.stack([r[2] for r in records]),
    )


def infer_batch(model, u, ref, mask):
    max_ref = np.max(np.abs(ref), axis=1, keepdims=True)
    hard(bool(np.all(max_ref > 0)), "zero Uref")
    scale = np.maximum(np.abs(ref), 0.05 * max_ref)
    normalized = (u - ref) / scale
    m = np.broadcast_to(mask, normalized.shape)
    x = np.concatenate((normalized * m, m), axis=1).astype(np.float32)
    hard(x.shape[1] == 4712, "input shape")
    hard(np.isfinite(x).all(), "nonfinite input")
    hard(bool(np.all(x[:, :2356][m == 0] == 0)), "masking mismatch")

    with torch.no_grad():
        xt = torch.from_numpy(x).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xt)
        hard(bool(torch.isfinite(logits).all().item()), "nonfinite logits")
        pred = logits.argmax(dim=1).byte().cpu().numpy()
    return pred


def dice_score(gt, pred, cls):
    a = gt == cls
    b = pred == cls
    na = int(a.sum())
    nb = int(b.sum())
    empty = na == 0 and nb == 0
    score = 1.0 if empty else 2.0 * float(np.logical_and(a, b).sum()) / (na + nb)
    return score, empty


def load_model():
    hard(sha256(CHECKPOINT) == EXPECTED_CHECKPOINT,
         "best checkpoint SHA mismatch")
    checkpoint = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )
    hard(int(checkpoint["seed"]) == 42, "checkpoint seed")
    hard(int(checkpoint["best_epoch"]) == 136, "checkpoint epoch")
    hard(checkpoint["script_sha256"] == EXPECTED_S05,
         "checkpoint S05 script identity")
    hard(abs(float(checkpoint["best_score"]) - TARGET_VAL) < 1e-12,
         "checkpoint best score mismatch")

    model = FCUNet()
    expected = model.state_dict()
    saved = checkpoint["model"]
    hard(set(expected) == set(saved), "H2 state keys mismatch")
    hard(all(tuple(expected[k].shape) == tuple(saved[k].shape)
             for k in expected), "H2 tensor shape mismatch")
    result = model.load_state_dict(saved, strict=True)
    hard(not result.missing_keys and not result.unexpected_keys,
         "H2 strict loading mismatch")

    model = model.cuda()
    model.eval()
    print("H2_SELF_CONTAINED_MODEL_PASS: 102 tensors", flush=True)
    return model


def setup_determinism():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # H3: reproduce the exact S05 validation execution mode.
    # cuDNN remains deterministic; global deterministic-algorithm
    # enforcement was not enabled in the frozen S05 run.
    torch.use_deterministic_algorithms(False)
    hard(
        torch.backends.cudnn.deterministic
        and not torch.backends.cudnn.benchmark
        and not torch.are_deterministic_algorithms_enabled(),
        'S05 validation execution-mode mismatch',
    )
    hard(torch.cuda.is_available(), "CUDA unavailable")
    print("H4_NOISE_NONE", flush=True)
    print("H4_DETERMINISTIC_FLAGS_PASS", flush=True)



# S06 performance-only implementation of the official KTC metric.
# S05 metric_preflight verifies FFT/direct-convolution equivalence.
# The definition of the metric and the G2 thresholds are unchanged.
_S06_FAST_ENGINE = None
_S06_TRUTH_CACHE = None


def fast_ktc_scorer(groundtruth, reconstruction):
    global _S06_FAST_ENGINE, _S06_TRUTH_CACHE

    from collections import OrderedDict

    truth = np.asarray(groundtruth)
    pred = np.asarray(reconstruction)

    hard(truth.shape == (256, 256),
         "FFT scorer: invalid truth shape")
    hard(pred.shape == (256, 256),
         "FFT scorer: invalid prediction shape")
    hard(bool(np.isin(truth, (0, 1, 2)).all()),
         "FFT scorer: truth labels must be 0,1,2")
    hard(bool(np.isin(pred, (0, 1, 2)).all()),
         "FFT scorer: prediction labels must be 0,1,2")

    if _S06_FAST_ENGINE is None:
        s05 = load_s05()
        _S06_FAST_ENGINE = s05.FastKTC((256, 256))
        _S06_TRUTH_CACHE = OrderedDict()
        print(
            "S06_SCORER: FastKTC FFT-equivalent to official KTC",
            flush=True,
        )

    # H3 evaluates multiple masks per validation sample.
    # Cache at most 32 truth preparations (~100 MB).
    key = hashlib.sha256(
        np.ascontiguousarray(truth).tobytes()
    ).digest()

    if key in _S06_TRUTH_CACHE:
        prepared = _S06_TRUTH_CACHE.pop(key)
        _S06_TRUTH_CACHE[key] = prepared
    else:
        prepared = _S06_FAST_ENGINE.prepare_truth(truth)
        _S06_TRUTH_CACHE[key] = prepared

        if len(_S06_TRUTH_CACHE) > 32:
            _S06_TRUTH_CACHE.popitem(last=False)

    score = float(_S06_FAST_ENGINE.score(pred, prepared))
    hard(np.isfinite(score),
         "FFT scorer: nonfinite KTC score")
    return score


def scorer():
    sys.path.insert(0, str(ROOT / "03_scripts/ktc_vendor"))
    from KTCScoring import scoringFunction
    return fast_ktc_scorer


def score_official(fn, gt, pred):
    value = float(fn(gt, pred))
    hard(np.isfinite(value), "nonfinite official KTC")
    return value


def validation_reproduction(model, val_ids, val_masks, score_fn):
    print("=== H3 VALIDATION REPRODUCTION ===", flush=True)
    start_time = perf_counter()
    u, ref, gt = read_partition(val_ids)
    total = 0.0
    count = 0

    for start in range(0, len(val_ids), 32):
        end = min(start + 32, len(val_ids))
        for mask in val_masks:
            preds = infer_batch(model, u[start:end], ref[start:end], mask)
            for truth, pred in zip(gt[start:end], preds):
                total += score_official(score_fn, truth, pred)
                count += 1
        if end % 160 == 0 or end == 600:
            print(f"H3_PROGRESS {end}/600 scores={count}", flush=True)

    hard(count == 7800, "H3 coverage mismatch")
    mean = total / count
    delta = abs(mean - TARGET_VAL)
    print(f"H3_MEAN_KTC: {mean:.15f}", flush=True)
    print(f"H3_DELTA: {delta:.15g}", flush=True)
    hard(delta <= 1e-6, "H3 validation reproduction failed")
    elapsed = perf_counter() - start_time
    print(f"H3_PASS wall_seconds={elapsed:.1f}", flush=True)
    return mean, delta, elapsed


def battery_info(physical_mask):
    battery = json.loads(BATTERY.read_text(encoding="utf-8-sig"))
    infos = []
    canonical = {}
    for item in battery["masks"]:
        mask, n_inj = physical_mask(item["E_off"])
        boolean = np.ascontiguousarray(mask.astype(np.bool_))
        digest = hashlib.sha256(boolean.tobytes(order="C")).hexdigest()
        mid = item["id"]
        if digest not in canonical:
            canonical[digest] = mid
        hard(int(mask.sum()) == int(item["N_valid"]), "N_valid mismatch")
        hard(int(n_inj) == int(item["N_inj"]), "N_inj mismatch")
        infos.append({
            "mask_id": mid,
            "mask_hash": digest,
            "canonical_mask_id": canonical[digest],
            "family": item["family"],
            "k": int(item["k"]),
            "rotation": item["rotation"],
            "N_valid": int(item["N_valid"]),
            "N_inj": int(item["N_inj"]),
            "mask": mask,
        })
    hard(len(infos) == 196, "mask count")
    print(
        f"UNIQUE_PHYSICAL_MASKS: {len(canonical)} "
        f"DUPLICATE_IDS: {196 - len(canonical)}",
        flush=True,
    )
    return infos


def h5_determinism(model, test_ids, infos, score_fn):
    print("=== H5 FIRST TEST ACCESS ===", flush=True)
    hard(len(test_ids) == 600, "test count")
    sid = test_ids[0]
    u, ref, gt = read_sample(sid)
    selected = []
    for k in (0, 6, 12):
        item = next((i for i in infos if i["k"] == k), None)
        hard(item is not None, f"H5 mask k={k} missing")
        selected.append(item)

    hard(len({i["mask_hash"] for i in selected}) == 3,
         "H5 physical masks not distinct")

    for item in selected:
        p1 = infer_batch(model, u[None], ref[None], item["mask"])[0]
        p2 = infer_batch(model, u[None], ref[None], item["mask"])[0]
        hard(np.array_equal(p1, p2), f"H5 prediction mismatch {item['mask_id']}")
        s1 = score_official(score_fn, gt, p1)
        s2 = score_official(score_fn, gt, p2)
        hard(s1 == s2, f"H5 score mismatch {item['mask_id']}")
    print(f"H5_PASS sample_id={sid} masks=3 repeats=2", flush=True)


def append_log(path, row, fields):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def verified_shard(path, log_entries, mask_id, test_ids, pred_path):
    if not path.is_file() or not pred_path.is_file():
        return False

    try:
        import pandas as pd

        shard_digest = sha256(path)
        prediction_digest = sha256(pred_path)

        if (mask_id, shard_digest, prediction_digest) not in log_entries:
            return False

        frame = pd.read_parquet(path)
        if len(frame) != 600:
            return False
        if frame["sample_id"].astype(int).tolist() != test_ids:
            return False
        if not bool((frame["mask_id"] == mask_id).all()):
            return False
        if not bool(np.isfinite(
            frame["score_ktc"].to_numpy(dtype=np.float64)
        ).all()):
            return False

        with np.load(pred_path, allow_pickle=False) as archive:
            if set(archive.files) != {"sample_ids", "prediction"}:
                return False
            ids = archive["sample_ids"]
            preds = archive["prediction"]

        if not np.array_equal(
            ids, np.asarray(test_ids[:20], dtype=np.int32)
        ):
            return False
        if preds.shape != (20, 256, 256):
            return False
        if preds.dtype != np.uint8:
            return False
        if int(preds.max()) > 2:
            return False

        return True
    except Exception:
        return False


def compute_shard(model, info, test_ids, u, ref, gt, score_fn,
                  shard_path, pred_path):
    import pandas as pd

    rows = []
    first_preds = []
    for start in range(0, 600, 32):
        end = min(start + 32, 600)
        preds = infer_batch(
            model, u[start:end], ref[start:end], info["mask"]
        )
        for j, pred in enumerate(preds):
            index = start + j
            truth = gt[index]
            ktc = score_official(score_fn, truth, pred)
            d1, e1 = dice_score(truth, pred, 1)
            d2, e2 = dice_score(truth, pred, 2)
            rows.append({
                "seed": 42,
                "sample_id": test_ids[index],
                "mask_id": info["mask_id"],
                "mask_hash": info["mask_hash"],
                "canonical_mask_id": info["canonical_mask_id"],
                "family": info["family"],
                "k": info["k"],
                "rotation": info["rotation"],
                "N_valid": info["N_valid"],
                "N_inj": info["N_inj"],
                "score_ktc": ktc,
                "dice_1": d1,
                "dice_2": d2,
                "dice_1_empty": e1,
                "dice_2_empty": e2,
            })
            if index < 20:
                first_preds.append(pred)

    hard(len(rows) == 600, "shard row count")
    hard(len(first_preds) == 20, "figure prediction count")
    atomic_parquet(pd.DataFrame(rows), shard_path)
    atomic_npz(pred_path, test_ids[:20], first_preds)


def bootstrap_and_g2(unique, infos, test_ids):
    import pandas as pd

    hard(BOOTSTRAPS == 10000, "G2 bootstrap count mismatch")

    full_hashes = {i["mask_hash"] for i in infos if i["k"] == 0}
    hard(len(full_hashes) == 1, "full-data masks not identical")
    full_hash = next(iter(full_hashes))
    full = unique[unique["mask_hash"] == full_hash]
    hard(len(full) == 600, "full-data sample coverage")

    full = full.set_index("sample_id").loc[test_ids]
    values = full["score_ktc"].to_numpy(dtype=np.float64)
    mean = float(values.mean())

    rng = np.random.default_rng(20261023)
    indices = rng.integers(0, 600, size=(BOOTSTRAPS, 600))
    means = values[indices].mean(axis=1)
    ci = np.quantile(means, [0.025, 0.975])

    rho_result = spearmanr(
        unique["score_ktc"].to_numpy(),
        unique["k"].to_numpy(),
    )
    rho = float(rho_result.statistic)
    pvalue = float(rho_result.pvalue)
    hard(np.isfinite(rho) and np.isfinite(pvalue),
         "G2 Spearman invalid")

    canonical = [
        i for i in infos
        if i["mask_id"] == i["canonical_mask_id"]
    ]
    hashes = [i["mask_hash"] for i in canonical]
    ks = np.array([i["k"] for i in canonical], dtype=np.int32)

    matrix = unique.pivot(
        index="sample_id", columns="mask_hash", values="score_ktc"
    ).reindex(index=test_ids, columns=hashes).to_numpy()
    hard(matrix.shape == (600, len(hashes)), "bootstrap matrix shape")
    hard(np.isfinite(matrix).all(), "bootstrap matrix nonfinite")

    repeated_k = np.tile(ks, 600)
    rhos = np.empty(BOOTSTRAPS, dtype=np.float64)
    for b in range(BOOTSTRAPS):
        sampled = rng.integers(0, 600, size=600)
        rhos[b] = spearmanr(
            matrix[sampled].reshape(-1), repeated_k
        ).statistic
        if (b + 1) % 2000 == 0:
            print(f"G2_CLUSTER_BOOTSTRAP {b + 1}/{BOOTSTRAPS}",
                  flush=True)
    hard(np.isfinite(rhos).all(), "bootstrap rho nonfinite")
    rho_ci = np.quantile(rhos, [0.025, 0.975])

    passed = mean >= 0.70 and rho < 0 and pvalue < 0.01
    line = (
        "G2 (single-seed, 1 of 3 preregistered; D-4): "
        f"mean = {mean:.9f}, ρ = {rho:.9f}, p = {pvalue:.9g} "
        f"→ {'PASS' if passed else 'FAIL'} on seed 42. "
        "Not a final gate result until seeds 43/44 are evaluated."
    )
    return {
        "mean": mean,
        "mean_ci_95": ci.tolist(),
        "rho": rho,
        "pvalue": pvalue,
        "rho_cluster_ci_95": rho_ci.tolist(),
        "pass_seed42": bool(passed),
        "line": line,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": 20261023,
    }


def g2_prereg_excerpt():
    path = ROOT / "06_prereg/PILOT_GATES_V1.md"
    hard(path.is_file(), "G2 prereg file missing")
    lines = path.read_text(encoding="utf-8").splitlines()
    hits = [i for i, line in enumerate(lines) if "G2" in line]
    hard(bool(hits), "G2 prereg text not found")
    i = hits[0]
    lo = max(0, i - 2)
    hi = min(len(lines), i + 12)
    return "\n".join(
        f"L{j + 1}: {lines[j]}" for j in range(lo, hi)
    )


def evaluate(args):
    import pandas as pd

    start_wall = perf_counter()
    print("=== S06 SEED42 DIRECTOR EVALUATOR ===", flush=True)

    if args.evaluate:
        if RUN06.exists() and not args.resume:
            hard(False, "fresh run folder exists; use --resume or inspect it")
        if args.resume:
            hard(RUN06.is_dir(), "--resume requires existing run folder")

    # H1 — no test MAT reads.
    preflight()
    s05 = load_s05()
    _, val_ids, val_masks, physical_mask, frozen_hashes = (
        s05.frozen_preflight()
    )
    hard(sha256(CHECKPOINT) == EXPECTED_CHECKPOINT,
         "H1 checkpoint pinned SHA mismatch")
    hard(len(val_ids) == 600 and len(val_masks) == 13,
         "H1 validation contract")
    print("H1_FULL_PASS", flush=True)

    setup_determinism()

    # H2 — independent FCUNet definition and strict state loading.
    model = load_model()
    score_fn = scorer()

    # H3 — complete 600 × 13 validation reproduction.
    h3_mean, h3_delta, h3_seconds = validation_reproduction(
        model, val_ids, val_masks, score_fn
    )

    # H4 — S05 validation used no noise.
    print("H4_PASS: no noise in validation or test", flush=True)

    if args.validate_only:
        print("H1_H2_H3_H4_PASS", flush=True)
        print("NO_TEST_MAT_READ", flush=True)
        return

    with (V1 / "split.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        split_rows = list(csv.DictReader(f))
    test_ids = [
        int(row["id"]) for row in split_rows
        if row["split"] == "test"
    ]
    hard(len(test_ids) == 600, "test metadata count")

    infos = battery_info(physical_mask)

    # H5 is the first test MAT access.
    h5_determinism(model, test_ids, infos, score_fn)

    if not args.resume:
        RUN06.mkdir(parents=True, exist_ok=False)
        (RUN06 / "shards").mkdir()
        (RUN06 / "predictions").mkdir()

    provenance_path = RUN06 / "provenance.json"
    provenance = {
        "seed": 42,
        "scope": "single-seed (1 of 3 preregistered); D-4",
        "script_sha256": sha256(Path(__file__)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "split_sha256": sha256(V1 / "split.csv"),
        "battery_sha256": sha256(BATTERY),
        "s04_status_sha256": sha256(S04),
        "frozen_input_sha256": frozen_hashes,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "torch_deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "autocast": "cuda float16",
        "h3_mean": h3_mean,
        "h3_delta": h3_delta,
        "h3_seconds": h3_seconds,
        "h4_noise": "none",
        "h5": "PASS",
        "started_utc": utc_now(),
        "ended_utc": None,
    }

    if args.resume:
        hard(provenance_path.is_file(), "resume provenance missing")
        prior = json.loads(provenance_path.read_text(encoding="utf-8"))
        for key in (
            "seed", "scope",
            "script_sha256", "checkpoint_sha256",
            "split_sha256", "battery_sha256",
            "s04_status_sha256", "frozen_input_sha256",
            "torch", "cuda", "gpu",
            "cudnn_deterministic", "cudnn_benchmark",
            "torch_deterministic_algorithms",
            "autocast", "h3_mean", "h3_delta",
            "h4_noise", "h5",
        ):
            hard(prior.get(key) == provenance[key],
                 f"resume provenance mismatch: {key}")
        provenance["started_utc"] = prior["started_utc"]
    else:
        atomic_json(provenance_path, provenance)

    mapping = pd.DataFrame([
        {
            "mask_id": i["mask_id"],
            "mask_hash": i["mask_hash"],
            "canonical_mask_id": i["canonical_mask_id"],
        }
        for i in infos
    ])
    map_path = RUN06 / "mask_unique_map.csv"
    if args.resume:
        hard(map_path.is_file(), "resume mask map missing")
        hard(pd.read_csv(map_path).equals(mapping),
             "resume mask map mismatch")
    else:
        atomic_text(map_path, mapping.to_csv(index=False))

    unique_count = mapping["mask_hash"].nunique()
    print(f"MASK_UNIQUE_MAP_PASS: {unique_count}/196", flush=True)

    # Bulk test access only after H1–H5.
    u, ref, gt = read_partition(test_ids)
    print("TEST_600_LOADED_AFTER_H5", flush=True)

    log_path = RUN06 / "shard_log.csv"
    log_fields = [
        "utc", "mask_id", "sha256", "prediction_sha256",
        "rows", "action", "reason"
    ]
    log_entries = set()
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                log_entries.add((row["mask_id"], row["sha256"], row["prediction_sha256"]))

    eval_start = perf_counter()
    for index, info in enumerate(infos, 1):
        mid = info["mask_id"]
        shard = RUN06 / "shards" / f"mask_{mid}.parquet"
        pred_file = (
            RUN06 / "predictions" / f"mask_{mid}_first20.npz"
        )
        if verified_shard(
            shard, log_entries, mid, test_ids, pred_file
        ):
            print(f"SHARD_SKIP_VERIFIED {index}/196 {mid}", flush=True)
            continue

        action = "rerun" if shard.exists() else "computed"
        reason = (
            "missing_or_invalid_shard_or_checksum_or_prediction"
            if action == "rerun" else "first_run"
        )
        compute_shard(
            model, info, test_ids, u, ref, gt,
            score_fn, shard, pred_file
        )
        digest = sha256(shard)
        pred_digest = sha256(pred_file)
        append_log(log_path, {
            "utc": utc_now(),
            "mask_id": mid,
            "sha256": digest,
            "prediction_sha256": pred_digest,
            "rows": 600,
            "action": action,
            "reason": reason,
        }, log_fields)
        log_entries.add((mid, digest, pred_digest))
        print(f"SHARD_DONE {index}/196 {mid}", flush=True)

    eval_seconds = perf_counter() - eval_start

    long = pd.concat([
        pd.read_parquet(
            RUN06 / "shards" / f"mask_{i['mask_id']}.parquet"
        )
        for i in infos
    ], ignore_index=True)
    hard(len(long) == 117600, "raw score coverage")

    for _, group in long.groupby(
        ["sample_id", "mask_hash"], sort=False
    ):
        for column in ("score_ktc", "dice_1", "dice_2"):
            hard(
                bool((group[column] == group[column].iloc[0]).all()),
                f"duplicate-mask score mismatch: {column}"
            )

    unique = long.drop_duplicates(
        ["sample_id", "mask_hash"], keep="first"
    ).copy()
    hard(len(unique) == 600 * unique_count,
         "unique score coverage")

    long_path = RUN06 / "scores_long.parquet"
    unique_path = RUN06 / "scores_unique.parquet"
    atomic_parquet(long, long_path)
    atomic_parquet(unique, unique_path)
    long_sha = sha256(long_path)
    unique_sha = sha256(unique_path)
    atomic_text(
        RUN06 / "scores_long.sha256",
        long_sha + "  scores_long.parquet\n"
    )
    atomic_text(
        RUN06 / "scores_unique.sha256",
        unique_sha + "  scores_unique.parquet\n"
    )

    g2_start = perf_counter()
    g2 = bootstrap_and_g2(unique, infos, test_ids)
    g2_seconds = perf_counter() - g2_start
    print(g2["line"], flush=True)

    excerpt = g2_prereg_excerpt()
    duplicates = mapping[
        mapping["mask_id"] != mapping["canonical_mask_id"]
    ]
    empty1 = int(long["dice_1_empty"].sum())
    empty2 = int(long["dice_2_empty"].sum())

    g2_report = (
        "# S06 G2 — seed 42\n\n"
        "## Preregistered G2 text (line-numbered)\n\n"
        "```\n" + excerpt + "\n```\n\n"
        "## Gate result\n\n" + g2["line"] + "\n\n"
        f"Full-data mean 95% sample bootstrap CI: {g2['mean_ci_95']}\n\n"
        f"Spearman cluster-bootstrap 95% CI: {g2['rho_cluster_ci_95']}\n\n"
        f"Unique physical masks: {unique_count}; "
        f"duplicate IDs: {len(duplicates)}.\n\n"
        "All 196 mask IDs remain in scores_long.parquet. "
        "G2 uses scores_unique.parquet.\n\n"
        f"Dice class-1 both-empty count: {empty1}; "
        f"class-2 both-empty count: {empty2}.\n\n"
        "Seeds 43/44: PENDING. G3/G4 not computed.\n"
    )
    atomic_text(RUN06 / "G2_report.md", g2_report)

    wall_total = perf_counter() - start_wall
    trace = (
        "# S06 NUMBER TRACE\n\n"
        f"- Seed: 42; checkpoint epoch: 136\n"
        f"- H3 reference: {TARGET_VAL:.16f}\n"
        f"- H3 reproduced mean: {h3_mean:.16f}\n"
        f"- H3 absolute delta: {h3_delta:.16g}\n"
        f"- Validation coverage: 600 × 13 = 7800\n"
        f"- Test coverage: 600 × 196 = {len(long)}\n"
        f"- Unique physical masks: {unique_count}\n"
        f"- Unique rows: {len(unique)}\n"
        f"- Duplicate IDs: {len(duplicates)}\n"
        f"- G2 mean: {g2['mean']:.16g}\n"
        f"- G2 mean CI: {g2['mean_ci_95']}\n"
        f"- G2 rho: {g2['rho']:.16g}\n"
        f"- G2 p: {g2['pvalue']:.16g}\n"
        f"- G2 rho cluster CI: {g2['rho_cluster_ci_95']}\n"
        f"- Bootstrap: {BOOTSTRAPS}; seed: 20261023\n"
        f"- Dice-1 both-empty rows: {empty1}\n"
        f"- Dice-2 both-empty rows: {empty2}\n"
        f"- scores_long SHA256: {long_sha}\n"
        f"- scores_unique SHA256: {unique_sha}\n"
        f"- H3 wall seconds: {h3_seconds:.3f}\n"
        f"- Shard evaluation wall seconds: {eval_seconds:.3f}\n"
        f"- G2 computation wall seconds: {g2_seconds:.3f}\n"
        f"- Total wall seconds: {wall_total:.3f}\n"
        "- D-4: seeds 43/44 PENDING; single-seed gate only\n"
        "- Crashes/reruns: inspect shard_log.csv and failures.log\n"
    )
    atomic_text(RUN06 / "NUMBER_TRACE.md", trace)

    provenance["ended_utc"] = utc_now()
    provenance["evaluation_wall_seconds"] = eval_seconds
    provenance["g2_wall_seconds"] = g2_seconds
    provenance["total_wall_seconds"] = wall_total
    provenance["scores_long_sha256"] = long_sha
    provenance["scores_unique_sha256"] = unique_sha
    provenance["g2"] = g2
    atomic_json(provenance_path, provenance)

    print("S06_ALL_SHARDS_AND_G2_COMPLETE", flush=True)
    if g2["pass_seed42"]:
        print("G2_SEED42_PASS_S08_NEXT", flush=True)
    else:
        print("G2_SEED42_FAIL_STOP_DEBUG_NO_S08", flush=True)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    hard(not args.resume or args.evaluate,
         "--resume requires --evaluate")

    if args.preflight:
        preflight()
        return

    try:
        evaluate(args)
    except Exception as exc:
        if RUN06.is_dir():
            with (RUN06 / "failures.log").open(
                "a", encoding="utf-8"
            ) as f:
                f.write(f"{utc_now()} {type(exc).__name__}: {exc}\n")
        raise


if __name__ == "__main__":
    main()
