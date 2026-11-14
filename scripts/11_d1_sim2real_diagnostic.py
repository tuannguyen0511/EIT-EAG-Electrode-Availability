
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import math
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
from scipy import ndimage, stats

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_REL = "03_scripts/11_d1_sim2real_diagnostic.py"
OUT_REL = "04_runs/EAG_D1_diag"
REPORT_REL = "05_reports/D1_SIM2REAL_DIAGNOSTIC.md"
OUT = ROOT / OUT_REL
REPORT = ROOT / REPORT_REL

SIM = "02_data_sim/SIM_KTC32_V1"
REAL = (
    "01_data_real/REAL03_KTC2023/"
    "Codes_Python/Codes_Python"
)
R2 = "04_runs/EAG_S09_G4_R2"
R1 = "04_runs/EAG_S09_G4_R1"

N_CHANNELS = 2356
N_PIXELS = 256
RADIUS = 0.115
BATCH = 32
NOISE_DRAWS = 20
NOISE_SEED = 0

LEVEL_NVALID = [2356, 1624, 1404, 1200, 1012, 630, 513]
HUBS = {1, 9, 17, 25}

EXPECTED = {
    "04_runs/EAG_S05_B0_seed42/best.pt":
        "e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1",
    f"{R2}/predictions.npz":
        "9702786c3122b92569e045232507c9eb25625bf802c2012e6162b69e90088d2d",
    f"{R2}/g4_result.json":
        "bf7144a1916950c980a9a2f49afab53941291e961baba2269ab8e6ea84175df6",
    f"{R2}/provenance.json":
        "5ac7a2083cb98ee5c38f261e07ba6fb2cfe58f295295105985cbde000fcf6ce7",
    f"{R1}/provenance.json":
        "d20eeaf3b129b829633b48637a47798f6051e51dae931c68e1a793bf4f5903ce",
    f"{SIM}/split.csv":
        "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    "03_scripts/ktc_vendor/Mesh_sparse.mat":
        "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
    "03_scripts/ktc_vendor/KTCScoring.py":
        "b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a",
    "03_scripts/09_g4_real_sanity.py":
        "8bc64bbee14426074364479602aa8c65e637be1c41fcba647aaafb6ad410978c",
    "03_scripts/09c_g4_finalize_r2.py":
        "e802d31467cb2ee75652d3a493a3c1ad63b0314672263d481bc1c7eb2027ce18",
    f"{REAL}/TrainingData/ref.mat":
        "105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8",
}


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def safe_path(relative):
    relative = Path(relative)
    hard(not relative.is_absolute(), "Absolute input path forbidden")

    path = (ROOT / relative).resolve()
    hard(
        path.is_relative_to(ROOT.resolve()),
        f"Path outside repository: {relative}",
    )
    hard(
        not any(
            part.lower().startswith("evaluationdata")
            or part.lower() == "sim_ktc32_v2"
            for part in path.parts
        ),
        f"Forbidden input: {relative}",
    )
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def verify(relative, expected):
    path = safe_path(relative)
    hard(path.is_file(), f"Missing input: {relative}")
    observed = sha256(path)
    hard(
        observed == expected,
        f"SHA256 mismatch: {relative}; observed={observed}",
    )
    return observed


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def atomic_text(path, content):
    path = Path(path)
    hard(path.parent.is_dir(), f"Missing directory: {path.parent}")
    hard(not path.exists(), f"Output already exists: {path}")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        hard(not path.exists(), f"Output appeared: {path}")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_text(
        path,
        json.dumps(
            clean(payload),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
    )


def write_csv(path, frame):
    atomic_text(path, frame.to_csv(index=False))


def save_npz(path, arrays):
    path = Path(path)
    hard(not path.exists(), f"Output already exists: {path}")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=path.stem + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())

        hard(not path.exists(), f"Output appeared: {path}")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_figure(fig, path):
    path = Path(path)
    hard(not path.exists(), f"Output already exists: {path}")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.stem + ".",
            suffix=".png",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)

        fig.savefig(
            temporary,
            format="png",
            dpi=300,
            bbox_inches="tight",
        )
        hard(not path.exists(), f"Output appeared: {path}")
        os.replace(temporary, path)
    finally:
        plt.close(fig)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_mat(relative, fields):
    path = safe_path(relative)
    hard(path.is_file(), f"Missing MAT file: {relative}")
    result = loadmat(path, variable_names=list(fields))
    for field in fields:
        hard(field in result, f"{relative}: missing {field}")
    return result


def vector2356(value, name):
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    hard(value.shape == (N_CHANNELS,), f"{name}: invalid shape")
    hard(np.isfinite(value).all(), f"{name}: nonfinite")
    return value


def label_image(value, name):
    value = np.asarray(value)
    hard(value.shape == (256, 256), f"{name}: invalid shape")
    hard(np.isfinite(value).all(), f"{name}: nonfinite")
    hard(np.isin(value, [0, 1, 2]).all(), f"{name}: invalid labels")
    return value.astype(np.uint8)


def scale_reference(reference):
    reference = vector2356(reference, "reference")
    maximum = float(np.max(np.abs(reference)))
    hard(maximum > 0, "Zero reference vector")
    return np.maximum(np.abs(reference), 0.05 * maximum)


def preflight():
    hard(not OUT.exists(), f"Run already exists: {OUT_REL}")
    hard(not REPORT.exists(), f"Report already exists: {REPORT_REL}")
    hard(REPORT.parent.is_dir(), "05_reports directory missing")

    hashes = {
        relative: verify(relative, digest)
        for relative, digest in EXPECTED.items()
    }

    r2_prov = json.loads(
        safe_path(f"{R2}/provenance.json").read_text(
            encoding="utf-8"
        )
    )
    r1_prov = json.loads(
        safe_path(f"{R1}/provenance.json").read_text(
            encoding="utf-8"
        )
    )

    hard(r2_prov.get("status") == "COMPLETE", "R2 incomplete")
    hard(r2_prov.get("gate_status") == "FAIL", "R2 gate mismatch")
    hard(
        r2_prov.get("real_inference_rerun") is False,
        "R2 inference provenance mismatch",
    )
    hard(
        r2_prov.get("source_run_provenance_sha256")
        == EXPECTED[f"{R1}/provenance.json"],
        "R1/R2 provenance chain mismatch",
    )
    hard(
        r1_prov.get("status") == "HARD_STOP",
        "R1 status mismatch",
    )

    for name in ("predictions.npz", "g4_result.json"):
        hard(
            r2_prov.get("output_sha256", {}).get(name)
            == EXPECTED[f"{R2}/{name}"],
            f"R2 output provenance mismatch: {name}",
        )

    for phantom in range(1, 5):
        for relative in (
            f"{REAL}/TrainingData/data{phantom}.mat",
            f"{REAL}/GroundTruths/true{phantom}.mat",
        ):
            path = safe_path(relative)
            hard(path.is_file(), f"Missing real file: {relative}")
            digest = sha256(path)
            historical = r1_prov.get("input_sha256", {}).get(relative)
            hard(
                historical == digest,
                f"Real file differs from G4 R1: {relative}",
            )
            hashes[relative] = digest

    s06 = (
        "04_runs/EAG_S06_eval_seed42/"
        "predictions/mask_M001_first20.npz"
    )
    path = safe_path(s06)
    hard(path.is_file(), "Missing S06 M001 reference predictions")
    hashes[s06] = sha256(path)

    s06_prov = "04_runs/EAG_S06_eval_seed42/provenance.json"
    path = safe_path(s06_prov)
    hard(path.is_file(), "Missing S06 provenance")
    hashes[s06_prov] = sha256(path)

    print("D1_PREFLIGHT_HASHES_PASS", flush=True)
    return hashes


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
            self.out(d1),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )


def load_model():
    hard(torch.cuda.is_available(), "CUDA unavailable")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)

    checkpoint = torch.load(
        safe_path("04_runs/EAG_S05_B0_seed42/best.pt"),
        map_location="cpu",
        weights_only=False,
    )

    hard(isinstance(checkpoint, dict), "Invalid checkpoint")
    hard(
        {"model", "seed", "best_epoch"}.issubset(checkpoint),
        "Checkpoint keys missing",
    )
    hard(int(checkpoint["seed"]) == 42, "Seed mismatch")
    hard(int(checkpoint["best_epoch"]) == 136, "Epoch mismatch")

    model = FCUNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.cuda().eval()


def infer_batch(model, u, ref, mask):
    # Frozen G4 normalization and inference.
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


def infer_batch32(model, u, ref, mask):
    u = np.asarray(u, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    mask = np.asarray(mask)

    hard(u.shape == (1, N_CHANNELS), "Invalid U shape")
    hard(ref.shape == (1, N_CHANNELS), "Invalid Uref shape")
    hard(mask.shape == (N_CHANNELS,), "Invalid mask shape")
    hard(np.isfinite(u).all(), "Nonfinite U")
    hard(np.isfinite(ref).all(), "Nonfinite Uref")

    u32 = np.repeat(u, BATCH, axis=0)
    ref32 = np.repeat(ref, BATCH, axis=0)
    predictions = infer_batch(model, u32, ref32, mask)

    hard(
        predictions.shape == (BATCH, 256, 256),
        "Invalid batch32 output",
    )
    hard(
        np.array_equal(
            predictions,
            np.broadcast_to(predictions[:1], predictions.shape),
        ),
        "Batch32 predictions differ",
    )
    return predictions[0].copy()


def infer_normalized32(model, normalized, mask):
    # Diagnostic probes enter at the frozen normalized-input boundary.
    normalized = vector2356(normalized, "normalized probe")
    mask = np.asarray(mask, dtype=bool)
    hard(mask.shape == (N_CHANNELS,), "Invalid probe mask")

    x32 = np.repeat(normalized[None, :], BATCH, axis=0)
    m32 = np.broadcast_to(mask, x32.shape)

    features = np.concatenate(
        (x32 * m32, m32), axis=1
    ).astype(np.float32)

    with torch.no_grad():
        xt = torch.from_numpy(features).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xt)
        predictions = logits.argmax(dim=1).byte().cpu().numpy()

    hard(
        predictions.shape == (BATCH, 256, 256),
        "Invalid normalized batch32 output",
    )
    hard(
        np.array_equal(
            predictions,
            np.broadcast_to(predictions[:1], predictions.shape),
        ),
        "Normalized batch32 predictions differ",
    )
    return predictions[0].copy()


def mask_from_eoff(inj, mpat, e_off_1based):
    inj_ok = np.ones(76, bool)
    meas_ok = np.ones(31, bool)

    for electrode in e_off_1based:
        hard(1 <= int(electrode) <= 32, "Invalid electrode")
        inj_ok &= ~(np.asarray(inj)[electrode - 1, :] != 0)
        meas_ok &= ~(np.asarray(mpat)[electrode - 1, :] != 0)

    return (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)


def load_real():
    ref = read_mat(
        f"{REAL}/TrainingData/ref.mat",
        ["Uelref", "Injref", "Mpat"],
    )

    uref = vector2356(ref["Uelref"], "real Uelref")
    inj = np.asarray(ref["Injref"])
    mpat = np.asarray(ref["Mpat"])

    hard(inj.shape == (32, 76), "Invalid Injref")
    hard(mpat.shape == (32, 31), "Invalid Mpat")

    voltages = {}
    truths = {}

    for phantom in range(1, 5):
        data = read_mat(
            f"{REAL}/TrainingData/data{phantom}.mat",
            ["Uel", "Inj", "Mpat"],
        )
        truth = read_mat(
            f"{REAL}/GroundTruths/true{phantom}.mat",
            ["truth"],
        )

        hard(
            np.array_equal(np.asarray(data["Inj"]), inj),
            f"P{phantom}: injection mismatch",
        )
        hard(
            np.array_equal(np.asarray(data["Mpat"]), mpat),
            f"P{phantom}: measurement mismatch",
        )

        voltages[phantom] = vector2356(
            data["Uel"], f"P{phantom} Uel"
        )
        truths[phantom] = label_image(
            truth["truth"], f"P{phantom} truth"
        )

    return uref, inj, mpat, voltages, truths


def load_r2_predictions():
    path = safe_path(f"{R2}/predictions.npz")
    expected = {
        f"phantom{p}_truth"
        for p in range(1, 5)
    } | {
        f"phantom{p}_level{level}"
        for p in range(1, 5)
        for level in range(1, 8)
    }

    with np.load(path, allow_pickle=False) as archive:
        hard(set(archive.files) == expected, "R2 NPZ keys mismatch")
        arrays = {
            name: label_image(archive[name], name)
            for name in archive.files
        }
    return arrays


def step0_identity(model, real_ref, inj, mpat,
                   voltages, truths, r2_predictions):
    masks = {}

    for level in range(1, 8):
        eoff = list(range(1, 2 * (level - 1) + 1))
        mask = mask_from_eoff(inj, mpat, eoff)
        hard(
            int(mask.sum()) == LEVEL_NVALID[level - 1],
            f"Level {level} mask mismatch",
        )
        masks[level] = mask

    for phantom in range(1, 5):
        hard(
            np.array_equal(
                truths[phantom],
                r2_predictions[f"phantom{phantom}_truth"],
            ),
            f"P{phantom} GT differs from R2",
        )

    cases = [(4, 1), (4, 7), (1, 1)]
    results = []

    for phantom, level in cases:
        prediction = infer_batch32(
            model,
            voltages[phantom][None, :],
            real_ref[None, :],
            masks[level],
        )
        expected = r2_predictions[
            f"phantom{phantom}_level{level}"
        ]

        hard(
            np.array_equal(prediction, expected),
            f"Identity mismatch P{phantom} L{level}",
        )

        results.append({
            "phantom": phantom,
            "level": level,
            "pixel_identical": True,
        })

        print(
            f"D1_IDENTITY_P{phantom}_L{level}_PASS",
            flush=True,
        )

    # Verify that direct normalized-input probes preserve
    # the frozen full-data inference path.
    for phantom in (1, 4):
        normalized = (
            voltages[phantom] - real_ref
        ) / scale_reference(real_ref)

        prediction = infer_normalized32(
            model, normalized, masks[1]
        )
        hard(
            np.array_equal(
                prediction,
                r2_predictions[f"phantom{phantom}_level1"],
            ),
            f"Normalized inference mismatch P{phantom}",
        )

    print("D1_IDENTITY_3_OF_3_PASS", flush=True)
    print("D1_NORMALIZED_INFERENCE_PASS", flush=True)
    return masks, results


def mesh_geometry():
    mesh = read_mat(
        "03_scripts/ktc_vendor/Mesh_sparse.mat",
        ["g", "elfaces"],
    )

    g = np.asarray(mesh["g"], dtype=np.float64)
    hard(g.ndim == 2, "Mesh g must be two-dimensional")

    if g.shape[0] in (2, 3) and g.shape[1] > 32:
        nodes = g.T[:, :2]
    elif g.shape[1] in (2, 3) and g.shape[0] > 32:
        nodes = g[:, :2]
    else:
        hard(False, f"Unsupported mesh g shape: {g.shape}")

    hard(np.isfinite(nodes).all(), "Nonfinite mesh nodes")

    cells = np.asarray(
        mesh["elfaces"], dtype=object
    ).reshape(-1, order="F")

    hard(len(cells) == 32, "Expected 32 electrode cells")

    centres = np.zeros((32, 2), dtype=np.float64)

    for index, cell in enumerate(cells):
        raw = np.asarray(cell, dtype=np.float64).reshape(-1)
        hard(raw.size > 0, f"Empty electrode {index + 1}")
        hard(np.isfinite(raw).all(), "Nonfinite electrode indices")
        hard(
            np.all(raw == np.rint(raw)),
            "Noninteger electrode node index",
        )

        ids = np.unique(raw.astype(np.int64))
        hard(
            ids.min() >= 1 and ids.max() <= len(nodes),
            f"Electrode {index + 1} node index out of range",
        )

        centres[index] = nodes[ids - 1].mean(axis=0)

    angles = np.arctan2(centres[:, 1], centres[:, 0])

    hard(
        np.isfinite(centres).all(),
        "Invalid electrode centres",
    )

    return centres, angles


def channel_roles(inj, mpat):
    injection_pairs = []
    measurement_pairs = []

    for i in range(76):
        pair = tuple(
            int(x) + 1
            for x in np.flatnonzero(inj[:, i])
        )
        hard(len(pair) == 2, f"Injection {i}: not two electrodes")
        hard(
            all(e % 2 == 1 for e in pair),
            f"Injection {i}: unexpected even electrode",
        )
        injection_pairs.append(pair)

    for j in range(31):
        pair = tuple(
            int(x) + 1
            for x in np.flatnonzero(mpat[:, j])
        )
        hard(len(pair) == 2, f"Measurement {j}: invalid pair")
        measurement_pairs.append(pair)

    on_current = np.zeros(N_CHANNELS, dtype=bool)
    touches_hub = np.zeros(N_CHANNELS, dtype=bool)
    rows = []

    for i, current in enumerate(injection_pairs):
        for j, measuring in enumerate(measurement_pairs):
            channel = i * 31 + j
            electrodes = set(current) | set(measuring)

            on_current[channel] = bool(
                set(current) & set(measuring)
            )
            touches_hub[channel] = bool(electrodes & HUBS)

            rows.append({
                "channel": channel,
                "injection_index": i,
                "measurement_index": j,
                "current_electrodes":
                    ",".join(map(str, current)),
                "measurement_electrodes":
                    ",".join(map(str, measuring)),
                "meas_on_current": bool(on_current[channel]),
                "touches_hub": bool(touches_hub[channel]),
            })

    hard(len(rows) == N_CHANNELS, "Channel count mismatch")
    return on_current, touches_hub, pd.DataFrame(rows)


def pixel_geometry():
    coordinate = (
        -RADIUS
        + (np.arange(N_PIXELS) + 0.5)
        * (2 * RADIUS / N_PIXELS)
    )

    x = coordinate[None, :]
    y = (-coordinate)[:, None]

    xx = np.broadcast_to(x, (256, 256))
    yy = np.broadcast_to(y, (256, 256))
    radial = np.hypot(xx, yy) / RADIUS
    disk = radial <= 1.0
    boundary = disk & (radial > 0.8)

    return xx, yy, radial, disk, boundary


def electrode_role(electrode):
    if electrode in HUBS:
        return "hub"
    if electrode % 2 == 1:
        return "odd"
    return "even"


def fp_analysis(gt, prediction, electrode_angles, geometry,
                dataset, phantom=None, level=None, sample_id=None):
    xx, yy, radial, disk, boundary = geometry
    structure = np.ones((3, 3), dtype=np.uint8)

    components = []
    summaries = []

    for cls in (1, 2):
        fp = (prediction == cls) & (gt != cls) & disk
        labels, n_components = ndimage.label(
            fp, structure=structure
        )

        for component_id in range(1, n_components + 1):
            rr, cc = np.where(labels == component_id)
            area = int(len(rr))
            hard(area > 0, "Empty FP component")

            cx = float(np.mean(xx[rr, cc]))
            cy = float(np.mean(yy[rr, cc]))
            angle = math.atan2(cy, cx)

            distance = np.abs(
                np.angle(
                    np.exp(1j * (electrode_angles - angle))
                )
            )
            nearest = int(np.argmin(distance)) + 1

            components.append({
                "dataset": dataset,
                "phantom": phantom,
                "level": level,
                "sample_id": sample_id,
                "class": cls,
                "component": component_id,
                "area_px": area,
                "centroid_x_m": cx,
                "centroid_y_m": cy,
                "centroid_r_over_R":
                    float(math.hypot(cx, cy) / RADIUS),
                "nearest_electrode": nearest,
                "electrode_role": electrode_role(nearest),
                "angular_distance_deg":
                    float(np.degrees(distance[nearest - 1])),
                "boundary_area_px":
                    int(np.count_nonzero(boundary[rr, cc])),
            })

        fp_area = int(np.count_nonzero(fp))
        boundary_area = int(np.count_nonzero(fp & boundary))

        summaries.append({
            "dataset": dataset,
            "phantom": phantom,
            "level": level,
            "sample_id": sample_id,
            "class": cls,
            "fp_area_px": fp_area,
            "boundary_fp_area_px": boundary_area,
            "boundary_fraction":
                boundary_area / fp_area if fp_area else 0.0,
            "n_components": int(n_components),
        })

    return components, summaries


def plot_artifacts(predictions, centres, geometry):
    xx, yy, _, disk, _ = geometry
    gt = predictions["phantom4_truth"]

    cmap = ListedColormap(["#f3f3f3", "#d95f02", "#1b9e77"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    arrays = [
        gt,
        predictions["phantom4_level1"],
        predictions["phantom4_level7"],
    ]
    titles = ["P4 ground truth", "P4 L1", "P4 L7"]

    for index, (ax, arr, title) in enumerate(
        zip(axes, arrays, titles)
    ):
        ax.imshow(
            arr,
            cmap=cmap,
            vmin=-0.5,
            vmax=2.5,
            extent=(-RADIUS, RADIUS, -RADIUS, RADIUS),
            origin="upper",
            interpolation="nearest",
        )

        ax.add_patch(
            plt.Circle(
                (0, 0), RADIUS,
                fill=False, color="black", linewidth=0.8
            )
        )

        if index > 0:
            for cls, color in ((1, "#e41a1c"), (2, "#377eb8")):
                fp = (arr == cls) & (gt != cls) & disk
                if np.any(fp):
                    ax.contour(
                        xx, yy, fp.astype(float),
                        levels=[0.5],
                        colors=[color],
                        linewidths=0.75,
                    )

        ax.scatter(
            centres[:, 0], centres[:, 1],
            s=10, color="black", zorder=5
        )
        hub_indices = np.array(sorted(HUBS)) - 1
        ax.scatter(
            centres[hub_indices, 0],
            centres[hub_indices, 1],
            s=42,
            facecolors="yellow",
            edgecolors="black",
            linewidths=0.7,
            zorder=6,
        )

        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")

    fig.suptitle(
        "False positives: class 1 red, class 2 blue; hubs yellow"
    )
    fig.tight_layout()
    save_figure(fig, OUT / "fig_artifacts.png")


def step1_artifacts(predictions, centres, angles, geometry,
                    input_hashes):
    components = []
    summaries = []

    for phantom in range(1, 5):
        gt = predictions[f"phantom{phantom}_truth"]

        for level in range(1, 8):
            pred = predictions[f"phantom{phantom}_level{level}"]

            c, s = fp_analysis(
                gt, pred, angles, geometry,
                "real", phantom=phantom, level=level,
            )
            components.extend(c)
            summaries.extend(s)

    s06_relative = (
        "04_runs/EAG_S06_eval_seed42/"
        "predictions/mask_M001_first20.npz"
    )

    with np.load(
        safe_path(s06_relative), allow_pickle=False
    ) as archive:
        hard(
            {"sample_ids", "prediction"}.issubset(archive.files),
            "S06 NPZ schema mismatch",
        )
        sample_ids = np.asarray(archive["sample_ids"]).reshape(-1)
        sim_predictions = np.asarray(archive["prediction"])

    hard(sample_ids.shape == (20,), "Expected 20 S06 IDs")
    hard(
        sim_predictions.shape == (20, 256, 256),
        "Expected 20 S06 images",
    )
    hard(
        np.isin(sim_predictions, [0, 1, 2]).all(),
        "Invalid S06 prediction labels",
    )
    hard(
        len(set(map(int, sample_ids))) == 20,
        "Duplicate S06 sample IDs",
    )

    manifest = []

    for index, raw_id in enumerate(sample_ids):
        sid = int(raw_id)
        hard(sid == raw_id, "Noninteger S06 sample ID")

        relative = f"{SIM}/sample_{sid:06d}.mat"
        path = safe_path(relative)
        hard(path.is_file(), f"Missing S06 sample {sid}")

        manifest.append({
            "sample_id": sid,
            "path": relative,
            "sha256": sha256(path),
        })

        gt = label_image(
            read_mat(relative, ["gt"])["gt"],
            f"SIM {sid} GT",
        )
        prediction = label_image(
            sim_predictions[index], f"SIM {sid} prediction"
        )

        c, s = fp_analysis(
            gt, prediction, angles, geometry,
            "sim", sample_id=sid,
        )
        components.extend(c)
        summaries.extend(s)

    write_csv(
        OUT / "fp_components.csv",
        pd.DataFrame(components),
    )
    write_csv(
        OUT / "fp_summary.csv",
        pd.DataFrame(summaries),
    )
    write_csv(
        OUT / "sim_reference_manifest.csv",
        pd.DataFrame(manifest),
    )

    plot_artifacts(predictions, centres, geometry)

    print("D1_ARTIFACTS_REAL_28_SIM_20_PASS", flush=True)
    return pd.DataFrame(summaries)


def load_train_ids():
    split = pd.read_csv(safe_path(f"{SIM}/split.csv"))
    names = {str(c).lower(): c for c in split.columns}

    hard(
        "sample_id" in names and "split" in names,
        "Split columns missing",
    )

    ids = pd.to_numeric(
        split[names["sample_id"]], errors="coerce"
    )
    hard(ids.notna().all(), "Noninteger split IDs")
    hard(
        np.all(ids.to_numpy() == np.rint(ids.to_numpy())),
        "Noninteger split sample ID",
    )

    hard(not ids.duplicated().any(), "Duplicate split IDs")

    training = split[names["split"]].astype(str).str.strip().str.lower()
    train_ids = ids.loc[training.eq("train")].astype(int).to_numpy()

    hard(len(train_ids) == 4800, "Expected 4800 train samples")
    return np.sort(train_ids)


def step2_input_shift(real_ref, voltages, on_current,
                      touches_hub, input_hashes):
    train_ids = load_train_ids()
    matrix = np.empty((4800, N_CHANNELS), dtype=np.float64)
    manifest = []
    sim_ref = None

    for index, sid in enumerate(train_ids):
        relative = f"{SIM}/sample_{int(sid):06d}.mat"
        path = safe_path(relative)
        hard(path.is_file(), f"Missing train sample {sid}")

        data = read_mat(relative, ["U", "Uref"])
        u = vector2356(data["U"], f"SIM {sid} U")
        ref = vector2356(data["Uref"], f"SIM {sid} Uref")

        if sim_ref is None:
            sim_ref = ref.copy()
        else:
            hard(
                np.array_equal(ref, sim_ref),
                f"SIM Uref differs at sample {sid}",
            )

        matrix[index] = (u - ref) / scale_reference(ref)
        manifest.append({
            "sample_id": int(sid),
            "path": relative,
            "sha256": sha256(path),
        })

        if (index + 1) % 400 == 0:
            print(
                f"D1_SIM_TRAIN_LOADED={index + 1}/4800",
                flush=True,
            )

    hard(np.isfinite(matrix).all(), "Nonfinite SIM normalization")

    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=1)
    p1, p99 = np.percentile(matrix, [1, 99], axis=0)

    threshold = max(
        1e-15, 1e-12 * float(np.max(std))
    )
    valid_std = std > threshold

    real_x = {}
    real_z = {}
    outside = {}

    for phantom in range(1, 5):
        x = (
            voltages[phantom] - real_ref
        ) / scale_reference(real_ref)

        z = np.full(N_CHANNELS, np.nan)
        z[valid_std] = (
            x[valid_std] - mean[valid_std]
        ) / std[valid_std]

        real_x[phantom] = x
        real_z[phantom] = z
        outside[phantom] = (x < p1) | (x > p99)

    channel_table = pd.DataFrame({
        "channel": np.arange(N_CHANNELS),
        "sim_mean": mean,
        "sim_std": std,
        "sim_p1": p1,
        "sim_p99": p99,
        "valid_std": valid_std,
        "meas_on_current": on_current,
        "touches_hub": touches_hub,
    })

    for phantom in range(1, 5):
        channel_table[f"real_x_p{phantom}"] = real_x[phantom]
        channel_table[f"real_z_p{phantom}"] = real_z[phantom]
        channel_table[f"outside_p{phantom}"] = outside[phantom]

    write_csv(OUT / "input_shift_channels.csv", channel_table)
    write_csv(
        OUT / "sim_train_manifest.csv",
        pd.DataFrame(manifest),
    )

    groups = []
    tests = []

    for phantom in range(1, 5):
        z = np.abs(real_z[phantom])
        out = outside[phantom]

        definitions = {
            "meas_on_current": on_current,
            "touches_hub": touches_hub,
        }

        for name, flag in definitions.items():
            for state in (False, True):
                selected = flag == state
                values = z[selected]
                values = values[np.isfinite(values)]

                groups.append({
                    "phantom": phantom,
                    "group": name,
                    "value": state,
                    "n_channels": int(selected.sum()),
                    "n_valid_z": len(values),
                    "mean_abs_z":
                        float(values.mean()) if len(values) else None,
                    "median_abs_z":
                        float(np.median(values)) if len(values) else None,
                    "outside_fraction": float(out[selected].mean())
                        if selected.any() else None,
                })

            a = z[flag & np.isfinite(z)]
            b = z[~flag & np.isfinite(z)]

            pvalue = None
            uvalue = None

            if len(a) and len(b):
                test = stats.mannwhitneyu(
                    a, b,
                    alternative="two-sided",
                    method="asymptotic",
                )
                uvalue = float(test.statistic)
                pvalue = float(test.pvalue)

            tests.append({
                "phantom": phantom,
                "group": name,
                "n_yes": len(a),
                "n_no": len(b),
                "mean_abs_z_yes":
                    float(a.mean()) if len(a) else None,
                "mean_abs_z_no":
                    float(b.mean()) if len(b) else None,
                "mann_whitney_u": uvalue,
                "mann_whitney_p": pvalue,
            })

        for current in (False, True):
            for hub in (False, True):
                selected = (
                    (on_current == current)
                    & (touches_hub == hub)
                )
                values = z[selected]
                values = values[np.isfinite(values)]

                groups.append({
                    "phantom": phantom,
                    "group": "joint_current_hub",
                    "value": f"{int(current)}_{int(hub)}",
                    "n_channels": int(selected.sum()),
                    "n_valid_z": len(values),
                    "mean_abs_z":
                        float(values.mean()) if len(values) else None,
                    "median_abs_z":
                        float(np.median(values)) if len(values) else None,
                    "outside_fraction": float(out[selected].mean())
                        if selected.any() else None,
                })

    group_table = pd.DataFrame(groups)
    test_table = pd.DataFrame(tests)

    write_csv(OUT / "input_shift_groups.csv", group_table)
    write_csv(OUT / "input_shift_mannwhitney.csv", test_table)

    z4 = np.abs(real_z[4])
    channel = np.arange(N_CHANNELS)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for state, color, label in (
        (False, "#64748b", "Other channels"),
        (True, "#dc2626", "Measurement on current"),
    ):
        selected = (on_current == state) & np.isfinite(z4)
        ax.scatter(
            channel[selected],
            z4[selected],
            s=5,
            alpha=0.65,
            c=color,
            label=label,
        )

    ax.axhline(3, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Channel index (injection-major)")
    ax.set_ylabel("Absolute standardized shift |z|")
    ax.set_title("P4: real versus 4800 simulation training samples")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, OUT / "fig_input_shift.png")

    print(
        f"D1_INPUT_SHIFT_VALID_CHANNELS={int(valid_std.sum())}",
        flush=True,
    )
    print("D1_INPUT_SHIFT_COMPLETE", flush=True)

    return {
        "sim_ref": sim_ref,
        "real_x": real_x,
        "real_z": real_z,
        "outside": outside,
        "valid_std": valid_std,
        "groups": group_table,
        "tests": test_table,
        "mean": mean,
        "std": std,
        "p1": p1,
        "p99": p99,
    }


def step3_reference_shift(real_ref, shift, on_current, touches_hub):
    sim_ref = shift["sim_ref"]
    cutoff = 0.05 * float(np.max(np.abs(real_ref)))

    valid_real = np.abs(real_ref) >= cutoff
    valid_sim = np.abs(sim_ref) > (
        1e-15 * float(np.max(np.abs(sim_ref)))
    )
    valid = valid_real & valid_sim

    hard(valid.any(), "No valid reference ratio channels")

    rho = np.full(N_CHANNELS, np.nan)
    rho[valid] = real_ref[valid] / sim_ref[valid]

    median = float(np.median(rho[valid]))
    deviation = np.abs(rho - median)

    z_stack = np.stack(
        [np.abs(shift["real_z"][p]) for p in range(1, 5)]
    )
    z_count = np.isfinite(z_stack).sum(axis=0)
    mean_abs_z = np.full(N_CHANNELS, np.nan)
    usable = z_count > 0
    mean_abs_z[usable] = (
        np.nansum(z_stack[:, usable], axis=0)
        / z_count[usable]
    )

    correlation_valid = valid & np.isfinite(mean_abs_z)
    hard(
        int(correlation_valid.sum()) >= 3,
        "Insufficient channels for Spearman",
    )

    correlation = stats.spearmanr(
        deviation[correlation_valid],
        mean_abs_z[correlation_valid],
    )

    spearman_rho = float(correlation.statistic)
    spearman_p = float(correlation.pvalue)

    rows = []
    for group, flag in (
        ("meas_on_current", on_current),
        ("touches_hub", touches_hub),
    ):
        for state in (False, True):
            selected = valid & (flag == state)
            values = rho[selected]

            rows.append({
                "group": group,
                "value": state,
                "n": int(selected.sum()),
                "rho_median":
                    float(np.median(values)) if len(values) else None,
                "rho_mean":
                    float(values.mean()) if len(values) else None,
                "rho_p25":
                    float(np.percentile(values, 25))
                    if len(values) else None,
                "rho_p75":
                    float(np.percentile(values, 75))
                    if len(values) else None,
            })

    for current in (False, True):
        for hub in (False, True):
            selected = (
                valid
                & (on_current == current)
                & (touches_hub == hub)
            )
            values = rho[selected]
            rows.append({
                "group": "joint_current_hub",
                "value": f"{int(current)}_{int(hub)}",
                "n": int(selected.sum()),
                "rho_median":
                    float(np.median(values)) if len(values) else None,
                "rho_mean":
                    float(values.mean()) if len(values) else None,
                "rho_p25":
                    float(np.percentile(values, 25))
                    if len(values) else None,
                "rho_p75":
                    float(np.percentile(values, 75))
                    if len(values) else None,
            })

    write_csv(
        OUT / "reference_shift_groups.csv",
        pd.DataFrame(rows),
    )

    write_csv(
        OUT / "reference_shift_channels.csv",
        pd.DataFrame({
            "channel": np.arange(N_CHANNELS),
            "valid_real_threshold": valid_real,
            "valid_sim_denominator": valid_sim,
            "valid_ratio": valid,
            "rho_real_over_sim": rho,
            "rho_deviation_from_median": deviation,
            "mean_real_abs_z": mean_abs_z,
            "meas_on_current": on_current,
            "touches_hub": touches_hub,
        }),
    )

    result = {
        "real_reference_threshold": cutoff,
        "n_excluded_real_threshold":
            int((~valid_real).sum()),
        "n_excluded_sim_denominator":
            int((valid_real & ~valid_sim).sum()),
        "n_valid": int(valid.sum()),
        "rho_median": median,
        "rho_mean": float(np.mean(rho[valid])),
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
        "spearman_n": int(correlation_valid.sum()),
    }

    print(
        f"D1_REFERENCE_RATIO_VALID={result['n_valid']}",
        flush=True,
    )
    print(
        f"D1_REFERENCE_SPEARMAN={spearman_rho:.12g}",
        flush=True,
    )

    return valid, rho, result


def score_prediction(scorer, truth, prediction):
    hard(
        prediction.shape == (256, 256)
        and np.isin(prediction, [0, 1, 2]).all(),
        "Invalid probe prediction",
    )
    value = float(scorer(truth, prediction))
    hard(math.isfinite(value), "Nonfinite official KTC score")
    return value


def fp2_area(truth, prediction, disk):
    return int(np.count_nonzero(
        (prediction == 2)
        & (truth != 2)
        & disk
    ))


def step4_probes(model, scorer, real_ref, voltages, truths,
                 predictions, shift, ratio_valid, on_current,
                 geometry, r2_result):
    _, _, _, disk, _ = geometry
    sim_ref = shift["sim_ref"]
    sim_scale = scale_reference(sim_ref)
    real_scale = scale_reference(real_ref)

    gain = np.ones(N_CHANNELS, dtype=np.float64)
    gain[ratio_valid] = (
        sim_ref[ratio_valid] / real_ref[ratio_valid]
    )

    mean_z = np.stack([
        np.abs(shift["real_z"][p])
        for p in range(1, 5)
    ])
    counts = np.isfinite(mean_z).sum(axis=0)
    mean_abs_z = np.full(N_CHANNELS, -np.inf)
    usable = counts > 0
    mean_abs_z[usable] = (
        np.nansum(mean_z[:, usable], axis=0) / counts[usable]
    )

    n_remove = int(math.ceil(0.20 * N_CHANNELS))
    hard(
        int(usable.sum()) >= n_remove,
        "Insufficient channels for P-c",
    )

    selected = np.argsort(
        -mean_abs_z, kind="stable"
    )[:n_remove]

    full_mask = np.ones(N_CHANNELS, dtype=bool)
    mask_b = full_mask.copy()
    mask_b[on_current] = False

    mask_c = full_mask.copy()
    mask_c[selected] = False

    baseline_scores = {
        int(row["phantom"]): float(row["b0_score"])
        for row in r2_result["scores"]
        if int(row["level"]) == 1
    }
    hard(len(baseline_scores) == 4, "R2 baseline rows missing")

    probe_rows = []
    draw_rows = []
    saved_predictions = {}
    rng = np.random.default_rng(NOISE_SEED)

    for phantom in range(1, 5):
        truth = truths[phantom]
        baseline = predictions[f"phantom{phantom}_level1"]
        baseline_score = baseline_scores[phantom]
        baseline_fp2 = fp2_area(truth, baseline, disk)

        saved_predictions[f"p{phantom}_baseline"] = baseline

        probe_rows.append({
            "phantom": phantom,
            "probe": "baseline_R2",
            "score_mean": baseline_score,
            "score_sd": 0.0,
            "delta_vs_R2": 0.0,
            "fp2_area_mean": float(baseline_fp2),
            "fp2_area_sd": 0.0,
            "n_draws": 1,
        })

        delta_u = voltages[phantom] - real_ref
        x_real = shift["real_x"][phantom]

        cases = {
            "P-a_reference": (
                delta_u * gain / sim_scale,
                full_mask,
            ),
            "P-b_current_mask": (
                x_real,
                mask_b,
            ),
            "P-c_top20_shift_mask": (
                x_real,
                mask_c,
            ),
        }

        for probe, (normalized, mask) in cases.items():
            prediction = infer_normalized32(
                model, normalized, mask
            )
            score = score_prediction(
                scorer, truth, prediction
            )
            area = fp2_area(truth, prediction, disk)

            saved_predictions[
                f"p{phantom}_{probe}"
            ] = prediction

            probe_rows.append({
                "phantom": phantom,
                "probe": probe,
                "score_mean": score,
                "score_sd": 0.0,
                "delta_vs_R2": score - baseline_score,
                "fp2_area_mean": float(area),
                "fp2_area_sd": 0.0,
                "n_draws": 1,
            })

            print(
                f"D1_PROBE_P{phantom}_{probe}="
                f"{score:.12g} "
                f"DELTA={score - baseline_score:.12g}",
                flush=True,
            )

        noise_scores = []
        noise_areas = []
        sigma = 0.002 * np.abs(real_ref)

        for draw in range(NOISE_DRAWS):
            noise = rng.normal(
                loc=0.0,
                scale=sigma,
                size=N_CHANNELS,
            )
            normalized = (delta_u + noise) / real_scale

            prediction = infer_normalized32(
                model, normalized, full_mask
            )
            score = score_prediction(
                scorer, truth, prediction
            )
            area = fp2_area(truth, prediction, disk)

            noise_scores.append(score)
            noise_areas.append(area)

            saved_predictions[
                f"p{phantom}_P-d_noise_draw{draw:02d}"
            ] = prediction

            draw_rows.append({
                "phantom": phantom,
                "draw": draw,
                "seed": NOISE_SEED,
                "score": score,
                "delta_vs_R2": score - baseline_score,
                "fp2_area": area,
            })

            print(
                f"D1_NOISE_P{phantom}_DRAW={draw + 1}/20 "
                f"SCORE={score:.12g}",
                flush=True,
            )

        noise_scores = np.asarray(noise_scores)
        noise_areas = np.asarray(noise_areas, dtype=float)

        probe_rows.append({
            "phantom": phantom,
            "probe": "P-d_noise",
            "score_mean": float(noise_scores.mean()),
            "score_sd": float(noise_scores.std(ddof=1)),
            "delta_vs_R2":
                float(noise_scores.mean() - baseline_score),
            "fp2_area_mean": float(noise_areas.mean()),
            "fp2_area_sd": float(noise_areas.std(ddof=1)),
            "n_draws": NOISE_DRAWS,
        })

        print(
            f"D1_NOISE_P{phantom}_MEAN="
            f"{noise_scores.mean():.12g} "
            f"SD={noise_scores.std(ddof=1):.12g}",
            flush=True,
        )

    probe_table = pd.DataFrame(probe_rows)
    write_csv(OUT / "probe_scores.csv", probe_table)
    write_csv(
        OUT / "probe_noise_draws.csv",
        pd.DataFrame(draw_rows),
    )
    save_npz(
        OUT / "probe_predictions.npz",
        saved_predictions,
    )

    p4_gt = truths[4]
    p4_baseline = predictions["phantom4_level1"]

    shape_result = {
        "phantom": 4,
        "gt_class1_area": int(np.count_nonzero(
            (p4_gt == 1) & disk
        )),
        "pred_class1_area": int(np.count_nonzero(
            (p4_baseline == 1) & disk
        )),
    }
    shape_result["pred_exceeds_gt"] = (
        shape_result["pred_class1_area"]
        > shape_result["gt_class1_area"]
    )

    probe_info = {
        "probe_a": "delta_U_real * (Uref_sim/Uelref) / scale_sim; "
                   "gain=1 on excluded channels",
        "probe_b_masked_channels": int(on_current.sum()),
        "probe_c_masked_channels": n_remove,
        "probe_c_selected_indices": selected.tolist(),
        "probe_c_selection": "largest mean real |z|; data-chosen",
        "probe_d_noise_seed": NOISE_SEED,
        "probe_d_noise_draws": NOISE_DRAWS,
        "probe_d_sigma": "0.002 * abs(Uelref)",
        "shape": shape_result,
    }

    write_json(OUT / "probe_metadata.json", probe_info)
    print("D1_PROBES_COMPLETE", flush=True)

    return probe_table, probe_info


def fmt(value, digits=6):
    if value is None:
        return "NA"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return "NA"
    return f"{value:.{digits}g}"


def md_table(headers, rows):
    result = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        result.append(
            "| " + " | ".join(map(str, row)) + " |"
        )
    return "\n".join(result)


def classify_probe(probe_table, probe):
    values = probe_table.loc[
        probe_table["probe"].eq(probe),
        "delta_vs_R2",
    ].to_numpy(dtype=float)

    hard(len(values) == 4, f"Probe {probe}: expected four phantoms")

    positive = int(np.sum(values > 0))
    negative = int(np.sum(values < 0))

    if positive >= 3:
        status = "supported"
    elif negative >= 3:
        status = "not supported"
    else:
        status = "inconclusive"

    return status, positive, negative, values


def evidence_table(probes, shift, reference, probe_info):
    ref_status, ref_pos, ref_neg, ref_values = classify_probe(
        probes, "P-a_reference"
    )
    z_probe_status, z_pos, z_neg, z_values = classify_probe(
        probes, "P-b_current_mask"
    )
    noise_status, noise_pos, noise_neg, noise_values = classify_probe(
        probes, "P-d_noise"
    )

    tests = shift["tests"]
    elevated = 0
    evaluable = 0

    for phantom in range(1, 5):
        row = tests.loc[
            tests["phantom"].eq(phantom)
            & tests["group"].eq("meas_on_current")
        ]
        hard(len(row) == 1, "Missing current-channel comparison")
        yes = row["mean_abs_z_yes"].iloc[0]
        no = row["mean_abs_z_no"].iloc[0]

        if pd.notna(yes) and pd.notna(no):
            evaluable += 1
            elevated += int(float(yes) > float(no))

    # H-z requires consistent probe improvement and a
    # consistent shift localized to current-contact channels.
    if z_pos >= 3 and elevated >= 3:
        z_status = "supported"
    elif z_neg >= 3 and elevated <= 1 and evaluable == 4:
        z_status = "not supported"
    else:
        z_status = "inconclusive"

    rows = [
        {
            "hypothesis": "H-ref",
            "status": ref_status,
            "consistent_improvement": ref_pos,
            "consistent_deterioration": ref_neg,
            "evidence":
                f"P-a improves {ref_pos}/4, worsens {ref_neg}/4; "
                f"Spearman rho={fmt(reference['spearman_rho'])}",
            "limitation":
                "Reference rescaling is a diagnostic perturbation, "
                "not proof of reference causality.",
        },
        {
            "hypothesis": "H-z",
            "status": z_status,
            "consistent_improvement": z_pos,
            "consistent_deterioration": z_neg,
            "evidence":
                f"P-b improves {z_pos}/4, worsens {z_neg}/4; "
                f"on-current |z| elevated in {elevated}/"
                f"{evaluable} evaluable phantoms",
            "limitation":
                "Channel masking also removes measurement information; "
                "no contact-impedance parameter was estimated.",
        },
        {
            "hypothesis": "H-noise",
            "status": noise_status,
            "consistent_improvement": noise_pos,
            "consistent_deterioration": noise_neg,
            "evidence":
                f"P-d mean improves {noise_pos}/4, "
                f"worsens {noise_neg}/4 over 20 draws per phantom",
            "limitation":
                "Injected noise measures perturbation response; "
                "it does not estimate real acquisition noise.",
        },
        {
            "hypothesis": "H-shape",
            "status": "inconclusive",
            "consistent_improvement": None,
            "consistent_deterioration": None,
            "evidence":
                f"P4 class-1 predicted area="
                f"{probe_info['shape']['pred_class1_area']} px; "
                f"GT area={probe_info['shape']['gt_class1_area']} px",
            "limitation":
                "Qualitative single-phantom observation; "
                "cannot satisfy the 3-of-4 consistency rule.",
        },
    ]

    write_csv(
        OUT / "hypothesis_evidence.csv",
        pd.DataFrame(rows),
    )
    return rows


def build_report(identity, fp_summary, shift, reference,
                 probe_table, probe_info, evidence, input_hashes):
    lines = [
        "# D1: SIM-TO-REAL DIAGNOSTIC",
        "",
        "**Scope:** inference-only, exploratory diagnostic.",
        "",
        "**Model:** frozen B0, seed 42, epoch 136.",
        "",
        "**Population:** four KTC training phantoms and "
        "4800 simulation training samples.",
        "",
        "**No model selection, tuning, or retraining.**",
        "",
        "## 1. Identity and integrity",
        "",
        md_table(
            ["Phantom", "Level", "Exact pixel identity"],
            [
                [r["phantom"], r["level"], "PASS"]
                for r in identity
            ],
        ),
        "",
        "All three comparisons use `np.array_equal` against "
        "the SHA256-verified G4 R2 prediction archive.",
        "",
        "The normalized-input implementation also reproduces "
        "the P1 and P4 full-data predictions exactly.",
        "",
        "## 2. Artefact map: real versus simulation",
        "",
    ]

    summary_rows = []
    for dataset in ("real", "sim"):
        for cls in (1, 2):
            subset = fp_summary.loc[
                fp_summary["dataset"].eq(dataset)
                & fp_summary["class"].eq(cls)
            ]
            total = int(subset["fp_area_px"].sum())
            boundary = int(subset["boundary_fp_area_px"].sum())

            summary_rows.append([
                dataset,
                cls,
                len(subset),
                fmt(subset["fp_area_px"].mean()),
                total,
                fmt(boundary / total if total else 0.0),
                int(subset["n_components"].sum()),
            ])

    lines.extend([
        md_table(
            [
                "Dataset", "Class", "Images", "Mean FP area (px)",
                "Total FP (px)", "Boundary FP fraction",
                "Components",
            ],
            summary_rows,
        ),
        "",
        "False positives are computed inside the physical disk. "
        "Boundary means pixel radius r/R > 0.8. "
        "Components use 8-connectivity.",
        "",
        "The real reference contains 28 phantom-level images. "
        "The simulation reference contains 20 M001 images.",
        "",
        "![FP component map](../04_runs/EAG_D1_diag/fig_artifacts.png)",
        "",
        "## 3. Input distribution shift",
        "",
        f"Channels with nonzero usable simulation standard "
        f"deviation: **{int(shift['valid_std'].sum())}/2356**.",
        "",
    ])

    overall_rows = []
    for phantom in range(1, 5):
        z = np.abs(shift["real_z"][phantom])
        valid = z[np.isfinite(z)]
        overall_rows.append([
            phantom,
            fmt(valid.mean() if len(valid) else None),
            fmt(shift["outside"][phantom].mean()),
        ])

    lines.extend([
        md_table(
            ["Phantom", "Mean |z|", "Outside sim [p1, p99]"],
            overall_rows,
        ),
        "",
        "### Electrode-role group comparisons",
        "",
    ])

    group_rows = []
    for row in shift["groups"].itertuples(index=False):
        group_rows.append([
            row.phantom,
            row.group,
            row.value,
            row.n_channels,
            row.n_valid_z,
            fmt(row.mean_abs_z),
            fmt(row.outside_fraction),
        ])

    lines.extend([
        md_table(
            [
                "P", "Group", "Value", "N channels",
                "N valid z", "Mean |z|", "Outside fraction",
            ],
            group_rows,
        ),
        "",
        "### Mann–Whitney U comparisons",
        "",
        md_table(
            [
                "P", "Group", "Mean |z| yes",
                "Mean |z| no", "U", "p",
            ],
            [
                [
                    r.phantom, r.group,
                    fmt(r.mean_abs_z_yes),
                    fmt(r.mean_abs_z_no),
                    fmt(r.mann_whitney_u),
                    fmt(r.mann_whitney_p),
                ]
                for r in shift["tests"].itertuples(index=False)
            ],
        ),
        "",
        "Mann–Whitney tests are descriptive. Channels are not "
        "independent experimental replicates. No causal "
        "interpretation or multiplicity-adjusted claim is made.",
        "",
        "![Input shift](../04_runs/EAG_D1_diag/fig_input_shift.png)",
        "",
        "## 4. Reference shift",
        "",
        f"- Valid ratio channels: **{reference['n_valid']}**.",
        f"- Excluded by real reference threshold: "
        f"**{reference['n_excluded_real_threshold']}**.",
        f"- Additional excluded zero/near-zero sim denominators: "
        f"**{reference['n_excluded_sim_denominator']}**.",
        f"- Median Uelref/Uref_sim: **{fmt(reference['rho_median'])}**.",
        f"- Spearman correlation of reference-ratio deviation "
        f"with mean real |z|: **{fmt(reference['spearman_rho'])}**, "
        f"p = **{fmt(reference['spearman_p'])}**, "
        f"N = {reference['spearman_n']}.",
        "",
        "Group statistics are available in "
        "`reference_shift_groups.csv` and "
        "`reference_shift_channels.csv`.",
        "",
        "## 5. Frozen-model diagnostic probes",
        "",
        "P-a: reference correction using the simulation "
        "reference scale. P-b: mask channels measuring on "
        "current electrodes. P-c: mask the 20% largest "
        "real-shift channels. P-d: 20 Gaussian-noise draws "
        "with seed 0.",
        "",
        "P-c is explicitly data-chosen and provides weaker evidence.",
        "",
    ])

    probe_rows = []
    for row in probe_table.itertuples(index=False):
        probe_rows.append([
            row.phantom,
            row.probe,
            fmt(row.score_mean),
            fmt(row.score_sd),
            fmt(row.delta_vs_R2),
            fmt(row.fp2_area_mean),
            fmt(row.fp2_area_sd),
        ])

    lines.extend([
        md_table(
            [
                "P", "Probe", "Score mean", "Score SD",
                "Delta vs R2", "FP2 area mean (px)",
                "FP2 area SD",
            ],
            probe_rows,
        ),
        "",
        f"P-b masked **{probe_info['probe_b_masked_channels']}** "
        "channels.",
        "",
        f"P-c masked **{probe_info['probe_c_masked_channels']}** "
        "channels.",
        "",
        "All scores use the unmodified official "
        "`KTCScoring.scoringFunction`.",
        "",
        "The FP class-2 area for P4 appears in the probe table. "
        "For P-d, the table reports the mean and sample SD "
        "across 20 draws.",
        "",
        "### H-shape observation",
        "",
        f"P4 class-1 GT area: "
        f"**{probe_info['shape']['gt_class1_area']} px**.",
        "",
        f"P4 baseline class-1 prediction area: "
        f"**{probe_info['shape']['pred_class1_area']} px**.",
        "",
        f"Predicted class-1 area exceeds GT: "
        f"**{probe_info['shape']['pred_exceeds_gt']}**.",
        "",
        "This is a descriptive observation of the thin-cross "
        "phantom, not a controlled shape intervention.",
        "",
        "## 6. Evidence by hypothesis",
        "",
        md_table(
            [
                "Hypothesis", "Classification",
                "Quantitative evidence", "Limitation",
            ],
            [
                [
                    row["hypothesis"],
                    row["status"],
                    row["evidence"],
                    row["limitation"],
                ]
                for row in evidence
            ],
        ),
        "",
        "A hypothesis is classified as supported only when "
        "the defined probe effect, and for H-z the associated "
        "electrode-role shift, is consistent across at least "
        "three of four phantoms. A classification of "
        "'not supported' concerns this diagnostic criterion; "
        "it does not prove absence of the mechanism.",
        "",
        "The probes are not independent causal interventions. "
        "A supported diagnostic pattern does not establish "
        "the dominant physical cause of the G4 failure.",
        "",
        "## 7. Reproducibility and restrictions",
        "",
        f"- Script: `{SCRIPT_REL}`.",
        f"- Script SHA256: `{sha256(__file__)}`.",
        f"- Frozen B0 SHA256: "
        f"`{input_hashes['04_runs/EAG_S05_B0_seed42/best.pt']}`.",
        f"- G4 R2 predictions SHA256: "
        f"`{input_hashes[f'{R2}/predictions.npz']}`.",
        f"- Simulation split SHA256: "
        f"`{input_hashes[f'{SIM}/split.csv']}`.",
        f"- Simulation training manifest: "
        f"`{OUT_REL}/sim_train_manifest.csv`.",
        f"- Simulation reference manifest: "
        f"`{OUT_REL}/sim_reference_manifest.csv`.",
        "",
        "Only SIM_KTC32_V1 and the four authorized KTC "
        "TrainingData phantoms were used. "
        "No evaluation data were accessed. "
        "No checkpoint, frozen input, preregistration, "
        "or Block C artifact was modified.",
        "",
        "Director decides; nothing selected from these results.",
        "",
    ])

    return "\n".join(lines)


def main():
    start = utc_now()
    clock = time.perf_counter()
    input_hashes = preflight()

    OUT.mkdir(parents=True, exist_ok=False)
    status = "HARD_STOP"
    error = None
    identity = []
    summary = {}

    try:
        model = load_model()

        vendor = safe_path("03_scripts/ktc_vendor")
        sys.path.insert(0, str(vendor))
        from KTCScoring import scoringFunction

        real_ref, inj, mpat, voltages, truths = load_real()
        r2_predictions = load_r2_predictions()

        r2_result = json.loads(
            safe_path(f"{R2}/g4_result.json").read_text(
                encoding="utf-8"
            )
        )
        hard(
            r2_result.get("g4_pass") is False,
            "Expected frozen G4 FAIL",
        )

        masks, identity = step0_identity(
            model, real_ref, inj, mpat,
            voltages, truths, r2_predictions,
        )

        centres, angles = mesh_geometry()
        on_current, touches_hub, channels = channel_roles(
            inj, mpat
        )
        write_csv(OUT / "channel_roles.csv", channels)

        geometry = pixel_geometry()

        fp_summary = step1_artifacts(
            r2_predictions, centres, angles,
            geometry, input_hashes,
        )

        shift = step2_input_shift(
            real_ref, voltages,
            on_current, touches_hub, input_hashes,
        )

        ratio_valid, rho, reference = step3_reference_shift(
            real_ref, shift, on_current, touches_hub,
        )

        probe_table, probe_info = step4_probes(
            model,
            scoringFunction,
            real_ref,
            voltages,
            truths,
            r2_predictions,
            shift,
            ratio_valid,
            on_current,
            geometry,
            r2_result,
        )

        evidence = evidence_table(
            probe_table, shift, reference, probe_info
        )

        report = build_report(
            identity,
            fp_summary,
            shift,
            reference,
            probe_table,
            probe_info,
            evidence,
            input_hashes,
        )

        summary = {
            "analysis": "EXPLORATORY_INFERENCE_ONLY",
            "identity": identity,
            "sim_train_n": 4800,
            "sim_reference_n": 20,
            "real_phantom_n": 4,
            "real_levels_n": 7,
            "reference_shift": reference,
            "probe_metadata": probe_info,
            "hypothesis_evidence": evidence,
            "g4_original_gate": "FAIL",
            "no_training": True,
            "no_selection": True,
        }

        write_json(OUT / "d1_result.json", summary)
        atomic_text(REPORT, report)
        status = "COMPLETE"

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"D1_HARD_STOP={error}", flush=True)
        if str(exc).startswith("HARD_STOP:"):
            raise
        raise RuntimeError("HARD_STOP: " + error) from exc

    finally:
        output_hashes = {
            path.name: sha256(path)
            for path in OUT.iterdir()
            if path.is_file()
            and path.name != "provenance.json"
        }

        report_hash = sha256(REPORT) if REPORT.is_file() else None

        write_json(
            OUT / "provenance.json",
            {
                "status": status,
                "error": error,
                "analysis": "EXPLORATORY_INFERENCE_ONLY",
                "script": SCRIPT_REL,
                "script_sha256": sha256(__file__),
                "input_sha256": input_hashes,
                "output_sha256": output_hashes,
                "report": REPORT_REL,
                "report_sha256": report_hash,
                "sim_train_manifest_sha256":
                    output_hashes.get("sim_train_manifest.csv"),
                "sim_reference_manifest_sha256":
                    output_hashes.get("sim_reference_manifest.csv"),
                "identity": identity,
                "summary": summary,
                "model_frozen": True,
                "training_performed": False,
                "parameter_selection_performed": False,
                "effective_inference_batch": BATCH,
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
                "start_utc": start,
                "end_utc": utc_now(),
                "wall_seconds": time.perf_counter() - clock,
            },
        )

    print(
        f"D1_REPORT_SHA256={sha256(REPORT)}",
        flush=True,
    )
    print(
        f"D1_PROVENANCE_SHA256="
        f"{sha256(OUT / 'provenance.json')}",
        flush=True,
    )
    print("D1_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
