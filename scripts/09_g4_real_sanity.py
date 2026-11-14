
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import math
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_runs/EAG_S09_G4"
REAL = (
    "01_data_real/REAL03_KTC2023/"
    "Codes_Python/Codes_Python"
)

EXPECTED = {
    "06_prereg/PILOT_GATES_V1.md":
        "ff6811f050c5c927bf1d39a5bdfee8549f2f5aa9a76178dde76fc3b73cf75153",
    "06_prereg/PILOT_GATES_AMENDMENT_D5.md":
        "75b5482789264c40cd1b20745dd6f7e07d1c2aa902819e26106bfa66672190ae",
    "06_prereg/PILOT_GATES_AMENDMENT_D9.md":
        "26bd9a9dca8f7cbd9e11bff63c6829a71227f3efed2adf7a2efa8687dfafb21d",
    "04_runs/EAG_S06_eval_seed42/scores_unique.parquet":
        "b8614c09ce0a5ef058ad75a988f49884ac6e04a232c7c0173137c981ff8b67cb",
    "04_runs/EAG_S06_eval_seed42/scores_long.parquet":
        "102fa1ab009d85de227a60428a3a9561a0f73999878c195f9214090843b5fee7",
    "04_runs/EAG_S08_classical/scores_unique.parquet":
        "c36cdca8a5617136a2df4961bb4f363603048c5f3912a9ad22bd1d26779d5f6f",
    "04_runs/EAG_S04_oed/oed_battery_v1.parquet":
        "856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2",
    "04_runs/EAG_S02_masks_A1/mask_battery_v1.json":
        "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7",
    "04_runs/EAG_S01_audit/scores.csv":
        "02c5ee838760b753de76b92660de94814fa556862691ffd7536e3352904f650c",
    "02_data_sim/SIM_KTC32_V1/split.csv":
        "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    "04_runs/EAG_S05_B0_seed42/best.pt":
        "e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1",
    "03_scripts/ktc_vendor/KTCScoring.py":
        "b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a",
}

GO_SHA = "269d28bf2babc9e2b3ebdf7723258d3147c7a60f4ed577d0199d825f2a7b4040"
BLOCK_B_SHA = "93af95d37e8a2eb01f05f6bcad3340d211a79e687aed39c586a6816937221bc2"
LEVEL_NVALID = [2356, 1624, 1404, 1200, 1012, 630, 513]
IDENTITY = {
    742: {
        "M001": 0.9407075849870501,
        "M061": 0.9387951736460738,
        "M121": 0.07963915377741417,
    },
    3321: {
        "M001": 0.9361341332914923,
        "M061": 0.9438790862521954,
        "M121": 0.015875731938970895,
    },
    1484: {
        "M001": 0.7284159844129792,
        "M061": 0.6348095587257949,
        "M121": -0.021985318486082865,
    },
}


def hard(cond, msg):
    if not cond:
        raise RuntimeError("HARD_STOP: " + str(msg))


def safe_path(relative):
    p = (ROOT / relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()), f"Outside repository: {relative}")
    hard(
        not any(
            part.lower().startswith("evaluationdata") or
            part.lower() == "sim_ktc32_v2"
            for part in p.parts
        ),
        f"Forbidden path: {relative}",
    )
    return p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(relative, expected):
    p = safe_path(relative)
    hard(p.is_file(), f"Missing input: {relative}")
    actual = sha256(p)
    hard(actual == expected, f"SHA256 mismatch: {relative}: {actual}")
    return actual


def preflight():
    hashes = {p: verify(p, digest) for p, digest in EXPECTED.items()}
    hashes["05_reports/BLOCK_B_report.md"] = verify(
        "05_reports/BLOCK_B_report.md", BLOCK_B_SHA
    )
    hashes["00_docs/plan/DIRECTOR_BLOCK_C_GO_2026-10-30.md"] = verify(
        "00_docs/plan/DIRECTOR_BLOCK_C_GO_2026-10-30.md", GO_SHA
    )

    closure = safe_path("05_reports/BLOCK_B_closure_addendum.md")
    hard(closure.is_file(), "Block B closure addendum missing")
    lines = closure.read_text(encoding="utf-8").splitlines()
    hard(
        bool(lines) and lines[-1].strip() == "DOCUMENTATION CLOSURE COMPLETE",
        "Block B documentation closure incomplete",
    )
    hashes["05_reports/BLOCK_B_closure_addendum.md"] = sha256(closure)

    registry = safe_path("RUN_REGISTRY.md")
    hard(registry.is_file(), "RUN_REGISTRY.md missing")
    text = registry.read_text(encoding="utf-8")
    d9_sha = EXPECTED["06_prereg/PILOT_GATES_AMENDMENT_D9.md"]
    hard(
        any(
            d9_sha in text[m.start():m.start() + 1600]
            for m in re.finditer(r"\bD-9\b", text)
        ),
        "D-9 not registered",
    )
    hashes["RUN_REGISTRY.md"] = sha256(registry)
    return hashes


def utc_now():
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
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else str(v)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="",
            dir=path.parent, prefix=path.name + ".",
            suffix=".tmp", delete=False
        ) as f:
            temp = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_text(
        path,
        json.dumps(clean(data), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n",
    )


def write_csv(path, frame):
    atomic_text(path, frame.to_csv(index=False))


def save_figure(fig, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.stem + ".",
        suffix=".png", delete=False
    ) as f:
        temp = Path(f.name)
    try:
        fig.savefig(temp, format="png", dpi=300, bbox_inches="tight")
        os.replace(temp, path)
    finally:
        plt.close(fig)
        temp.unlink(missing_ok=True)


def save_npz(path, arrays):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=path.stem + ".",
        suffix=".tmp", delete=False
    ) as f:
        temp = Path(f.name)
        try:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_mat(relative, variables):
    p = safe_path(relative)
    hard(p.is_file(), f"Missing MAT file: {relative}")
    data = loadmat(p, variable_names=list(variables))
    for name in variables:
        hard(name in data, f"{relative}: missing MATLAB field {name}")
    return data


def vector2356(value, name):
    x = np.asarray(value, dtype=np.float64).reshape(-1)
    hard(x.shape == (2356,), f"{name}: expected 2356 elements")
    hard(np.isfinite(x).all(), f"{name}: nonfinite values")
    return x


def label_image(value, name):
    x = np.asarray(value)
    hard(x.shape == (256, 256), f"{name}: expected 256x256")
    hard(np.isfinite(x).all(), f"{name}: nonfinite labels")
    hard(np.isin(x, [0, 1, 2]).all(), f"{name}: invalid labels")
    return x.astype(np.uint8)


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
        d3 = self.dec3(torch.cat((
            F.interpolate(
                e4, size=e3.shape[-2:],
                mode="bilinear", align_corners=False
            ), e3
        ), 1))
        d2 = self.dec2(torch.cat((
            F.interpolate(
                d3, size=e2.shape[-2:],
                mode="bilinear", align_corners=False
            ), e2
        ), 1))
        d1 = self.dec1(torch.cat((
            F.interpolate(
                d2, size=e1.shape[-2:],
                mode="bilinear", align_corners=False
            ), e1
        ), 1))
        return F.interpolate(
            self.out(d1), size=(256, 256),
            mode="bilinear", align_corners=False
        )


def infer_batch(model, u, ref, mask):
    max_ref = np.max(np.abs(ref), axis=1, keepdims=True)
    scale = np.maximum(np.abs(ref), 0.05 * max_ref)
    normalized = (u - ref) / scale
    m = np.broadcast_to(mask, normalized.shape)
    x = np.concatenate(
        (normalized * m, m), axis=1
    ).astype(np.float32)

    with torch.no_grad():
        xt = torch.from_numpy(x).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xt)
        return logits.argmax(dim=1).byte().cpu().numpy()


def mask_from_eoff(Injref, Mpat, e_off_1based):
    inj_ok = np.ones(76, bool)
    meas_ok = np.ones(31, bool)
    for e in e_off_1based:
        hard(1 <= int(e) <= 32, f"Invalid electrode ID: {e}")
        inj_ok &= ~(np.asarray(Injref)[e - 1, :] != 0)
        meas_ok &= ~(np.asarray(Mpat)[e - 1, :] != 0)
    return (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)


def load_model():
    hard(torch.cuda.is_available(), "CUDA GPU unavailable")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    checkpoint = torch.load(
        safe_path("04_runs/EAG_S05_B0_seed42/best.pt"),
        map_location="cpu",
        weights_only=False,
    )
    hard(isinstance(checkpoint, dict), "Invalid checkpoint")
    hard(
        {"model", "seed", "best_epoch"}.issubset(checkpoint),
        "Checkpoint missing required keys",
    )
    hard(int(checkpoint["seed"]) == 42, "Checkpoint seed mismatch")
    hard(int(checkpoint["best_epoch"]) == 136,
         "Checkpoint best_epoch mismatch")

    model = FCUNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.cuda().eval()
    return model


def load_protocol_matrices(input_hashes):
    # Only injection/measurement geometry is read before identity checks.
    # No real voltage, phantom, or ground-truth data is read here.
    relative = f"{REAL}/TrainingData/ref.mat"
    p = safe_path(relative)
    hard(p.is_file(), "Missing training reference metadata")
    input_hashes[relative] = sha256(p)

    data = read_mat(relative, ["Injref", "Mpat"])
    inj = np.asarray(data["Injref"])
    mpat = np.asarray(data["Mpat"])
    hard(inj.shape == (32, 76), "Invalid Injref shape")
    hard(mpat.shape == (32, 31), "Invalid Mpat shape")
    return inj, mpat


def load_battery():
    path = safe_path(
        "04_runs/EAG_S02_masks_A1/mask_battery_v1.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    masks = {m["id"]: m for m in data["masks"]}
    hard(len(data["masks"]) == 196 and len(masks) == 196,
         "Invalid mask battery")
    expected = {
        "M001": [],
        "M061": [17, 18, 19, 20],
        "M121": [1, 5, 9, 13, 17, 21, 25, 29],
    }
    for mid, eoff in expected.items():
        hard(mid in masks, f"Missing identity mask {mid}")
        hard(
            list(masks[mid]["E_off"]) == eoff,
            f"Identity mask definition mismatch: {mid}",
        )
    return masks


def check_split():
    split = pd.read_csv(
        safe_path("02_data_sim/SIM_KTC32_V1/split.csv")
    )
    names = {str(c).lower(): c for c in split.columns}
    if "sample_id" in names and "split" in names:
        sample_col = names["sample_id"]
        split_col = names["split"]
        ids = pd.to_numeric(split[sample_col], errors="coerce")
        for sid in IDENTITY:
            matched = split.loc[ids.eq(sid), split_col]
            hard(len(matched) == 1, f"Split missing sample {sid}")
            hard(
                str(matched.iloc[0]).strip().lower() == "test",
                f"Identity sample {sid} is not in test split",
            )


def score_prediction(scorer, gt, prediction):
    hard(
        prediction.shape == (256, 256) and
        np.isin(prediction, [0, 1, 2]).all(),
        "Invalid prediction",
    )
    value = float(scorer(gt, prediction))
    hard(math.isfinite(value), "Nonfinite KTC score")
    return value


def identity_check(model, scorer, inj, mpat, masks, input_hashes):
    results = []
    for sample_id, targets in IDENTITY.items():
        relative = (
            "02_data_sim/SIM_KTC32_V1/"
            f"sample_{sample_id:06d}.mat"
        )
        path = safe_path(relative)
        hard(path.is_file(), f"Missing SIM identity sample {sample_id}")
        input_hashes[relative] = sha256(path)

        data = read_mat(relative, ["U", "Uref", "gt"])
        u = vector2356(data["U"], "SIM U")[None, :]
        ref = vector2356(data["Uref"], "SIM Uref")[None, :]
        gt = label_image(data["gt"], "SIM gt")

        for mid, expected_score in targets.items():
            mask = mask_from_eoff(inj, mpat, masks[mid]["E_off"])
            hard(
                int(mask.sum()) == int(masks[mid]["N_valid"]),
                f"Identity mask N_valid mismatch: {mid}",
            )
            prediction = infer_batch(model, u, ref, mask)[0]
            observed = score_prediction(scorer, gt, prediction)
            delta = abs(observed - expected_score)
            hard(
                delta <= 1e-9,
                f"Identity failure sample={sample_id} "
                f"mask={mid} delta={delta:.17g}",
            )
            results.append({
                "sample_id": sample_id,
                "mask_id": mid,
                "expected": expected_score,
                "observed": observed,
                "abs_delta": delta,
            })
            print(
                f"G4_IDENTITY_SAMPLE={sample_id} "
                f"MASK={mid} DELTA={delta:.12g} PASS",
                flush=True,
            )

    hard(len(results) == 9, "Expected nine identity checks")
    return results


def normalized_number(value, prefix):
    text = str(value).strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return int(float(text))
    match = re.search(r"([1-7])$", text)
    hard(match is not None, f"Cannot parse {prefix}: {value}")
    return int(match.group(1))


def load_classical():
    df = pd.read_csv(safe_path("04_runs/EAG_S01_audit/scores.csv"))
    required = {"phantom", "level", "N_valid", "score", "trace_id"}
    hard(required.issubset(df.columns), "S01 CSV schema mismatch")

    df = df.copy()
    df["phantom"] = df["phantom"].map(
        lambda v: normalized_number(v, "phantom")
    )
    df["level"] = df["level"].map(
        lambda v: normalized_number(v, "level")
    )
    hard(len(df) == 28, "Expected 28 classical comparator rows")
    hard(
        set(df["phantom"]) == {1, 2, 3, 4} and
        set(df["level"]) == set(range(1, 8)),
        "Classical phantom/level coverage mismatch",
    )
    hard(
        not df.duplicated(["phantom", "level"]).any(),
        "Duplicate classical phantom/level",
    )
    hard(np.isfinite(df["score"].to_numpy(dtype=float)).all(),
         "Nonfinite classical scores")
    for row in df.itertuples(index=False):
        hard(
            int(row.N_valid) == LEVEL_NVALID[int(row.level) - 1],
            f"Classical N_valid mismatch: phantom={row.phantom} "
            f"level={row.level}",
        )
    return df


def real_training_data(input_hashes):
    ref_relative = f"{REAL}/TrainingData/ref.mat"
    ref_data = read_mat(ref_relative, ["Uelref"])
    uref = vector2356(ref_data["Uelref"], "real Uelref")
    return uref


def create_g4_figure(ground_truths, predictions):
    cmap = ListedColormap(["#f2f2f2", "#d95f02", "#1b9e77"])
    fig, axes = plt.subplots(4, 3, figsize=(9, 12))
    for i in range(1, 5):
        arrays = [
            ground_truths[i],
            predictions[f"phantom{i}_level1"],
            predictions[f"phantom{i}_level7"],
        ]
        for j, arr in enumerate(arrays):
            axes[i - 1, j].imshow(
                arr, cmap=cmap, vmin=-0.5, vmax=2.5,
                interpolation="nearest",
            )
            axes[i - 1, j].set_title(
                ["Ground truth", "B0 L1", "B0 L7"][j]
                + f" | phantom {i}"
            )
            axes[i - 1, j].axis("off")
    fig.suptitle("KTC training phantoms: no spatial transformations")
    save_figure(fig, OUT / "fig_g4.png")


def main():
    start_utc = utc_now()
    clock = time.perf_counter()
    input_hashes = preflight()

    hard(not OUT.exists(), f"Run folder already exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=False)

    status = "HARD_STOP"
    error = None

    try:
        model = load_model()

        vendor = safe_path("03_scripts/ktc_vendor")
        sys.path.insert(0, str(vendor))
        from KTCScoring import scoringFunction

        masks = load_battery()
        check_split()

        inj, mpat = load_protocol_matrices(input_hashes)

        # HARD identity checks precede all real voltage and phantom reads.
        identity = identity_check(
            model, scoringFunction, inj, mpat, masks, input_hashes
        )
        print("G4_IDENTITY_9_OF_9_PASS", flush=True)

        classical = load_classical()
        ref = real_training_data(input_hashes)

        level_masks = {}
        for level in range(1, 8):
            eoff = list(range(1, 2 * (level - 1) + 1))
            mask = mask_from_eoff(inj, mpat, eoff)
            hard(
                int(mask.sum()) == LEVEL_NVALID[level - 1],
                f"Official KTC level {level}: N_valid mismatch",
            )
            level_masks[level] = mask

        scores = []
        predictions = {}
        ground_truths = {}

        for phantom in range(1, 5):
            data_relative = f"{REAL}/TrainingData/data{phantom}.mat"
            truth_relative = f"{REAL}/GroundTruths/true{phantom}.mat"

            for relative in [data_relative, truth_relative]:
                path = safe_path(relative)
                hard(path.is_file(), f"Missing real training file: {relative}")
                input_hashes[relative] = sha256(path)

            data = read_mat(data_relative, ["Inj", "Mpat", "Uel"])
            truth_data = read_mat(truth_relative, ["truth"])

            hard(
                np.array_equal(np.asarray(data["Inj"]), inj),
                f"Phantom {phantom}: injection pattern mismatch",
            )
            hard(
                np.array_equal(np.asarray(data["Mpat"]), mpat),
                f"Phantom {phantom}: measurement pattern mismatch",
            )

            u = vector2356(
                data["Uel"], f"phantom {phantom} Uel"
            )[None, :]
            uref = ref[None, :]
            gt = label_image(
                truth_data["truth"], f"phantom {phantom} truth"
            )
            ground_truths[phantom] = gt
            predictions[f"phantom{phantom}_truth"] = gt

            for level in range(1, 8):
                mask = level_masks[level]
                pred = infer_batch(model, u, uref, mask)[0]
                score = score_prediction(scoringFunction, gt, pred)
                predictions[f"phantom{phantom}_level{level}"] = pred

                comparison = classical[
                    (classical["phantom"] == phantom) &
                    (classical["level"] == level)
                ]
                hard(len(comparison) == 1, "Missing S01 comparator")
                classical_score = float(comparison["score"].iloc[0])

                scores.append({
                    "phantom": phantom,
                    "level": level,
                    "N_valid": int(mask.sum()),
                    "b0_score": score,
                    "classical_score": classical_score,
                    "difference_b0_minus_classical":
                        score - classical_score,
                    "classical_trace_id":
                        str(comparison["trace_id"].iloc[0]),
                })
                print(
                    f"G4_PHANTOM={phantom} LEVEL={level} "
                    f"B0={score:.12g} CLASSICAL={classical_score:.12g}",
                    flush=True,
                )

        table = pd.DataFrame(scores)
        hard(len(table) == 28, "Expected 28 G4 rows")
        write_csv(OUT / "g4_scores.csv", table)
        save_npz(OUT / "predictions.npz", predictions)
        create_g4_figure(ground_truths, predictions)

        full = table[table["level"] == 1]
        hard(len(full) == 4, "Expected four full-data scores")

        b0_full = float(full["b0_score"].mean())
        classical_full = float(full["classical_score"].mean())
        hard(
            abs(classical_full - 0.74647508) <= 1e-7,
            f"Classical full mean mismatch: {classical_full}",
        )

        threshold = classical_full - 0.05
        g4_pass = bool(b0_full >= threshold)

        result = {
            "analysis": "CONFIRMATORY",
            "identity": identity,
            "identity_pass": True,
            "n_phantoms": 4,
            "n_levels": 7,
            "n_rows": 28,
            "level_nvalid": LEVEL_NVALID,
            "b0_full_mean": b0_full,
            "classical_full_mean": classical_full,
            "margin": 0.05,
            "threshold": threshold,
            "g4_pass": g4_pass,
            "rule": "B0_full >= Classical_full - 0.05",
            "no_p_values": True,
            "scores": scores,
        }
        write_json(OUT / "g4_result.json", result)

        print(f"G4_B0_FULL={b0_full:.12g}", flush=True)
        print(f"G4_CLASSICAL_FULL={classical_full:.12g}", flush=True)
        print(f"G4_THRESHOLD={threshold:.12g}", flush=True)
        print(f"G4_PASS={g4_pass}", flush=True)
        status = "COMPLETE"

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if str(exc).startswith("HARD_STOP:"):
            raise
        raise RuntimeError("HARD_STOP: " + error) from exc

    finally:
        output_hashes = {
            p.name: sha256(p)
            for p in OUT.iterdir()
            if p.is_file() and p.name != "provenance.json"
        }
        write_json(OUT / "provenance.json", {
            "status": status,
            "error": error,
            "script": str(Path(__file__).relative_to(ROOT)),
            "script_sha256": sha256(__file__),
            "input_sha256": input_hashes,
            "output_sha256": output_hashes,
            "versions": {
                "python": sys.version,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "gpu": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None
                ),
                "matplotlib": matplotlib.__version__,
            },
            "start_utc": start_utc,
            "end_utc": utc_now(),
            "wall_seconds": time.perf_counter() - clock,
        })

    print(f"G4_PROVENANCE_SHA256={sha256(OUT / 'provenance.json')}")
    print("G4_EXECUTION_COMPLETE")


if __name__ == "__main__":
    main()
