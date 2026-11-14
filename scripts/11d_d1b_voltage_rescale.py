from __future__ import annotations

"""D1b: exploratory test-time voltage rescaling for frozen KTC FC-UNet.

Six fixed arms (R0--R5); no training, tuning, model selection or G4 edits.
Self-contained: does not import D1, D1 R1, D1 R2, G4, or S05 scripts.
The official KTC scoring equations are evaluated using a validated FFT
convolution equivalent, as in the frozen S05 training code.
"""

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
from scipy import ndimage
from scipy.fft import next_fast_len, rfft2, irfft2
from scipy.io import loadmat
from scipy.signal import fftconvolve
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_REL = "03_scripts/11d_d1b_voltage_rescale.py"
OUT_REL = "04_runs/EAG_D1b_rescale"
REPORT_REL = "05_reports/D1b_VOLTAGE_RESCALE.md"
OUT = ROOT / OUT_REL
REPORT = ROOT / REPORT_REL
SIM = "02_data_sim/SIM_KTC32_V1"
REAL = "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python"
G4 = "04_runs/EAG_S09_G4_R2"
G4_R1 = "04_runs/EAG_S09_G4_R1"
N_CHANNELS = 2356
N_PIXELS = 256
RADIUS = 0.115
BATCH = 32
HUBS = {1, 9, 17, 25}
LEVEL_NVALID = (2356, 1624, 1404, 1200, 1012, 630, 513)
ARMS = ("R0", "R1", "R2", "R3", "R4", "R5")
LABELS = {
    "R0": "R0 (original)",
    "R1": "R1 (LOO global)",
    "R2": "R2 (LOO group)",
    "R3": "R3 (LOO channel)",
    "R4": "R4 (in-sample channel)",
    "R5": "R5 (in-sample group)",
}
EXPECTED = {
    "04_runs/EAG_S05_B0_seed42/best.pt":
        "e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1",
    f"{G4}/predictions.npz":
        "9702786c3122b92569e045232507c9eb25625bf802c2012e6162b69e90088d2d",
    f"{G4}/g4_result.json":
        "bf7144a1916950c980a9a2f49afab53941291e961baba2269ab8e6ea84175df6",
    f"{G4}/provenance.json":
        "5ac7a2083cb98ee5c38f261e07ba6fb2cfe58f295295105985cbde000fcf6ce7",
    f"{G4_R1}/provenance.json":
        "d20eeaf3b129b829633b48637a47798f6051e51dae931c68e1a793bf4f5903ce",
    f"{SIM}/split.csv":
        "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    "03_scripts/11c_d1_sim2real_diagnostic_r2.py":
        "7894818d43845e35edc3e1bcfed757c357639a8c91ff9a231a73231d1a9aceee",
    "03_scripts/ktc_vendor/KTCScoring.py":
        "b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a",
    "03_scripts/ktc_vendor/Mesh_sparse.mat":
        "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
    f"{REAL}/TrainingData/ref.mat":
        "105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8",
}


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def safe_path(relative):
    relative = Path(relative)
    hard(not relative.is_absolute(), f"Absolute input path forbidden: {relative}")
    path = (ROOT / relative).resolve()
    hard(path.is_relative_to(ROOT.resolve()), f"Outside repository: {relative}")
    hard(not any(part.lower().startswith("evaluationdata") or
                 part.lower() == "sim_ktc32_v2" for part in path.parts),
         f"Forbidden path: {relative}")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(relative, expected):
    path = safe_path(relative)
    hard(path.is_file(), f"Missing input: {relative}")
    observed = sha256(path)
    hard(observed == expected,
         f"SHA256 mismatch: {relative}; observed={observed}")
    return observed


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def atomic_text(path, content):
    path = Path(path)
    hard(path.parent.is_dir(), f"Output parent missing: {path.parent}")
    hard(not path.exists(), f"Output exists: {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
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


def write_csv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    atomic_text(path, frame.to_csv(index=False, float_format="%.15g"))


def write_json(path, data):
    atomic_text(path, json.dumps(clean(data), ensure_ascii=False,
                                 indent=2, allow_nan=False) + "\n")


def save_figure(fig, path):
    path = Path(path)
    hard(path.parent.is_dir(), f"Output parent missing: {path.parent}")
    hard(not path.exists(), f"Output exists: {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.stem + ".", suffix=".png",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        fig.savefig(temporary, format="png", dpi=300,
                    bbox_inches="tight")
        hard(not path.exists(), f"Output appeared: {path}")
        os.replace(temporary, path)
    finally:
        plt.close(fig)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_mat(relative, names):
    path = safe_path(relative)
    hard(path.is_file(), f"Missing MAT file: {relative}")
    mat = loadmat(path, variable_names=list(names))
    for name in names:
        hard(name in mat, f"{relative}: missing field {name}")
    return mat


def vector2356(data, name):
    x = np.asarray(data, dtype=np.float64).reshape(-1)
    hard(x.shape == (N_CHANNELS,), f"{name}: wrong shape {x.shape}")
    hard(np.isfinite(x).all(), f"{name}: nonfinite")
    return x


def label_image(data, name):
    x = np.asarray(data)
    hard(x.shape == (N_PIXELS, N_PIXELS), f"{name}: wrong shape")
    hard(np.isfinite(x).all() and np.isin(x, (0, 1, 2)).all(),
         f"{name}: invalid labels")
    return x.astype(np.uint8)


def scale_reference(reference):
    reference = vector2356(reference, "reference")
    maximum = float(np.max(np.abs(reference)))
    hard(maximum > 0, "Zero reference")
    return np.maximum(np.abs(reference), 0.05 * maximum)


def preflight():
    hard(not OUT.exists(), f"Run already exists: {OUT_REL}")
    hard(not REPORT.exists(), f"Report already exists: {REPORT_REL}")
    hard(REPORT.parent.is_dir(), "05_reports directory missing")
    hard(Path(__file__).resolve() == (ROOT / SCRIPT_REL).resolve(),
         "Script must be at designated repository path")
    hashes = {rel: verify(rel, expected) for rel, expected in EXPECTED.items()}
    g4 = json.loads(safe_path(f"{G4}/provenance.json").read_text(
        encoding="utf-8"))
    r1 = json.loads(safe_path(f"{G4_R1}/provenance.json").read_text(
        encoding="utf-8"))
    hard(g4.get("status") == "COMPLETE" and g4.get("gate_status") == "FAIL",
         "Unexpected G4 R2 provenance status")
    hard(g4.get("real_inference_rerun") is False,
         "Expected G4 R2 frozen recovered inference")
    hard(g4.get("source_run_provenance_sha256") ==
         EXPECTED[f"{G4_R1}/provenance.json"], "G4 R1/R2 chain mismatch")
    hard(r1.get("status") == "HARD_STOP", "G4 R1 status mismatch")
    g4_result = json.loads(safe_path(f"{G4}/g4_result.json").read_text(encoding="utf-8"))
    hard(g4_result.get("g4_pass") is False, "Expected frozen G4 gate FAIL")
    for name in ("predictions.npz", "g4_result.json"):
        hard(g4.get("output_sha256", {}).get(name) ==
             EXPECTED[f"{G4}/{name}"], f"G4 output chain mismatch: {name}")
    for p in range(1, 5):
        for rel in (f"{REAL}/TrainingData/data{p}.mat",
                    f"{REAL}/GroundTruths/true{p}.mat"):
            path = safe_path(rel)
            hard(path.is_file(), f"Missing real input: {rel}")
            digest = sha256(path)
            hard(r1.get("input_sha256", {}).get(rel) == digest,
                 f"Real input differs from frozen G4: {rel}")
            hashes[rel] = digest
    print("D1b_PREFLIGHT_SHA256_PASS", flush=True)
    return hashes


class DoubleConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co),
            nn.ReLU(inplace=True), nn.Conv2d(co, co, 3, padding=1),
            nn.BatchNorm2d(co), nn.ReLU(inplace=True),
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
        d3 = self.dec3(torch.cat((F.interpolate(
            e4, size=e3.shape[-2:], mode="bilinear", align_corners=False),
            e3), 1))
        d2 = self.dec2(torch.cat((F.interpolate(
            d3, size=e2.shape[-2:], mode="bilinear", align_corners=False),
            e2), 1))
        d1 = self.dec1(torch.cat((F.interpolate(
            d2, size=e1.shape[-2:], mode="bilinear", align_corners=False),
            e1), 1))
        return F.interpolate(self.out(d1), size=(256, 256),
                             mode="bilinear", align_corners=False)


def load_model():
    hard(torch.cuda.is_available(), "CUDA unavailable")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    checkpoint = torch.load(
        safe_path("04_runs/EAG_S05_B0_seed42/best.pt"),
        map_location="cpu", weights_only=False,
    )
    hard(isinstance(checkpoint, dict) and
         {"model", "seed", "best_epoch"}.issubset(checkpoint),
         "Checkpoint structure mismatch")
    hard(int(checkpoint["seed"]) == 42 and
         int(checkpoint["best_epoch"]) == 136,
         "Frozen checkpoint seed or epoch mismatch")
    model = FCUNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.cuda().eval()


def infer_normalized32(model, normalized, mask):
    normalized = vector2356(normalized, "normalized")
    mask = np.asarray(mask, dtype=bool)
    hard(mask.shape == (N_CHANNELS,), "Invalid mask")
    x32 = np.repeat(normalized[None, :], BATCH, axis=0)
    m32 = np.broadcast_to(mask, x32.shape)
    features = np.concatenate((x32 * m32, m32), axis=1).astype(np.float32)
    with torch.no_grad():
        xt = torch.from_numpy(features).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xt)
        output = logits.argmax(dim=1).byte().cpu().numpy()
    hard(output.shape == (BATCH, 256, 256), "Batch32 shape mismatch")
    hard(np.array_equal(output, np.broadcast_to(output[0:1], output.shape)),
         "Batch32 predictions differ")
    return output[0].copy()


def mask_from_eoff(inj, mpat, e_off_1based):
    inj_ok = np.ones(76, dtype=bool)
    meas_ok = np.ones(31, dtype=bool)
    for e in e_off_1based:
        hard(1 <= int(e) <= 32, "Invalid electrode")
        inj_ok &= ~(np.asarray(inj)[e - 1, :] != 0)
        meas_ok &= ~(np.asarray(mpat)[e - 1, :] != 0)
    return (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)


def load_real():
    ref = read_mat(f"{REAL}/TrainingData/ref.mat", ("Uelref", "Injref", "Mpat"))
    uref = vector2356(ref["Uelref"], "real Uelref")
    inj = np.asarray(ref["Injref"])
    mpat = np.asarray(ref["Mpat"])
    hard(inj.shape == (32, 76) and mpat.shape == (32, 31),
         "Real protocol shape mismatch")
    voltages, truths = {}, {}
    for p in range(1, 5):
        data = read_mat(f"{REAL}/TrainingData/data{p}.mat",
                        ("Uel", "Inj", "Mpat"))
        gt = read_mat(f"{REAL}/GroundTruths/true{p}.mat", ("truth",))
        hard(np.array_equal(data["Inj"], inj) and
             np.array_equal(data["Mpat"], mpat),
             f"P{p}: protocol differs")
        voltages[p] = vector2356(data["Uel"], f"P{p} Uel")
        truths[p] = label_image(gt["truth"], f"P{p} truth")
    return uref, inj, mpat, voltages, truths


def load_g4_predictions():
    expected = ({f"phantom{p}_truth" for p in range(1, 5)} |
                {f"phantom{p}_level{l}" for p in range(1, 5)
                 for l in range(1, 8)})
    with np.load(safe_path(f"{G4}/predictions.npz"),
                 allow_pickle=False) as archive:
        hard(set(archive.files) == expected, "G4 NPZ keys mismatch")
        return {key: label_image(archive[key], key) for key in archive.files}


def build_masks(inj, mpat):
    result = {}
    for level in range(1, 8):
        off = list(range(1, 2 * (level - 1) + 1))
        mask = mask_from_eoff(inj, mpat, off)
        hard(mask.shape == (N_CHANNELS,) and
             int(mask.sum()) == LEVEL_NVALID[level - 1],
             f"L{level}: mask mismatch")
        result[level] = mask
    return result


def identity_all28(model, real_ref, voltages, truths, masks, frozen):
    scale = scale_reference(real_ref)
    originals = {}
    for p in range(1, 5):
        hard(np.array_equal(truths[p], frozen[f"phantom{p}_truth"]),
             f"P{p}: truth differs from G4")
        x = (voltages[p] - real_ref) / scale
        originals[p] = x
        for level in range(1, 8):
            prediction = infer_normalized32(model, x, masks[level])
            hard(np.array_equal(prediction,
                                frozen[f"phantom{p}_level{level}"]),
                 f"R0 identity mismatch P{p} L{level}")
            print(f"D1b_IDENTITY_P{p}_L{level}_PASS", flush=True)
    print("D1b_IDENTITY_28_OF_28_PASS", flush=True)
    return originals


def channel_roles(inj, mpat):
    current_pairs, measuring_pairs = [], []
    for i in range(76):
        pair = tuple(int(x) + 1 for x in np.flatnonzero(inj[:, i]))
        hard(len(pair) == 2 and all(x % 2 for x in pair),
             f"Injection {i}: invalid electrodes")
        current_pairs.append(pair)
    for j in range(31):
        pair = tuple(int(x) + 1 for x in np.flatnonzero(mpat[:, j]))
        hard(len(pair) == 2, f"Measurement {j}: invalid electrodes")
        measuring_pairs.append(pair)
    on_current = np.zeros(N_CHANNELS, bool)
    touches_hub = np.zeros(N_CHANNELS, bool)
    for i, current in enumerate(current_pairs):
        for j, measuring in enumerate(measuring_pairs):
            c = i * 31 + j
            on_current[c] = bool(set(current) & set(measuring))
            touches_hub[c] = bool((set(current) | set(measuring)) & HUBS)
    hard(int(on_current.sum()) == 284,
         f"Unexpected on-current count: {int(on_current.sum())}")
    for a in (False, True):
        for b in (False, True):
            hard(np.any((on_current == a) & (touches_hub == b)),
                 f"Empty role group: {a},{b}")
    return on_current, touches_hub


def mesh_geometry():
    mesh = read_mat("03_scripts/ktc_vendor/Mesh_sparse.mat", ("g", "elfaces"))
    g = np.asarray(mesh["g"], dtype=np.float64)
    hard(g.ndim == 2, "Mesh g must be 2D")
    if g.shape[0] in (2, 3) and g.shape[1] > 32:
        nodes = g.T[:, :2]
    elif g.shape[1] in (2, 3) and g.shape[0] > 32:
        nodes = g[:, :2]
    else:
        hard(False, f"Unexpected mesh shape: {g.shape}")
    hard(np.isfinite(nodes).all(), "Nonfinite mesh nodes")
    cells = np.asarray(mesh["elfaces"], dtype=object).reshape(-1, order="F")
    hard(len(cells) == 32, "Expected 32 electrode groups")
    centres = np.zeros((32, 2), np.float64)
    for i, cell in enumerate(cells):
        values = np.asarray(cell, dtype=np.float64).reshape(-1)
        hard(len(values) > 0 and np.isfinite(values).all() and
             np.all(values == np.rint(values)),
             f"Electrode {i + 1}: invalid indices")
        ids = np.unique(values.astype(np.int64))
        hard(ids.min() >= 0 and ids.max() < len(nodes),
             f"Electrode {i + 1}: 0-based index out of range")
        hard(np.all(np.abs(np.linalg.norm(nodes[ids], axis=1) - RADIUS)
                    <= 1e-6),
             f"Electrode {i + 1}: node off circle")
        centres[i] = nodes[ids].mean(axis=0)
    angles = np.arctan2(centres[:, 1], centres[:, 0])
    first_error = abs(float(np.degrees(np.angle(
        np.exp(1j * (angles[0] - np.pi / 2))))))
    spacing = np.degrees(np.mod(angles[1:] - angles[:-1], 2 * np.pi))
    wrap = np.degrees(np.mod(angles[0] - angles[-1], 2 * np.pi))
    # Electrode indices in this mesh progress clockwise in the image frame.
    errors_ccw = np.abs(np.concatenate((spacing, [wrap])) - 11.25)
    errors_cw = np.abs(np.concatenate((spacing, [wrap])) - 348.75)
    max_error = min(float(np.max(errors_ccw)), float(np.max(errors_cw)))
    hard(first_error <= 0.01 and max_error <= 0.01,
         f"Electrode angle/spacing mismatch: {first_error}, {max_error}")
    print(f"D1b_GEOMETRY_FIRST_DEG={np.degrees(angles[0]):.12g}", flush=True)
    print(f"D1b_GEOMETRY_MAX_SPACING_ERROR_DEG={max_error:.12g}", flush=True)
    print("D1b_GEOMETRY_32_OF_32_PASS", flush=True)
    return centres, angles


def pixel_disk():
    coord = -RADIUS + (np.arange(N_PIXELS) + 0.5) * (2 * RADIUS / N_PIXELS)
    x = np.broadcast_to(coord[None, :], (256, 256))
    y = np.broadcast_to((-coord)[:, None], (256, 256))
    disk = np.hypot(x, y) <= RADIUS
    return x, y, disk


def fp_metrics(truth, pred, geom):
    x, y, disk = geom
    fp1 = (pred == 1) & (truth != 1) & disk
    fp2 = (pred == 2) & (truth != 2) & disk
    labels, n = ndimage.label(fp2, structure=np.ones((3, 3), np.uint8))
    outside_half = 0
    for k in range(1, n + 1):
        rows, cols = np.where(labels == k)
        hard(len(rows) > 0, "Empty FP2 component")
        cx = float(x[rows, cols].mean())
        cy = float(y[rows, cols].mean())
        if math.hypot(cx, cy) / RADIUS > 0.5:
            outside_half += 1
    return (int(fp1.sum()), int(fp2.sum()), int(outside_half))


# Same Gaussian, SSIM constants, and convolution boundaries as KTCScoring.py.
AXIS = np.arange(-160, 161, dtype=np.float64)
KX, KY = np.meshgrid(AXIS, AXIS)
KERNEL = np.exp(-0.5 * (KX * KX + KY * KY) / (80.0 ** 2)) / np.sqrt(2 * np.pi)


class FastKTC:
    def __init__(self, shape=(256, 256)):
        self.shape = tuple(shape)
        h, w = shape
        self.fft_shape = (next_fast_len(h + 320), next_fast_len(w + 320))
        self.kernel_fft = rfft2(KERNEL, s=self.fft_shape)
        self.correction = self.conv(np.ones(shape, np.float64))
        hard(np.all(self.correction > 0), "Invalid KTC convolution correction")

    def conv(self, array):
        spectral = rfft2(np.asarray(array, dtype=np.float64), s=self.fft_shape)
        full = irfft2(spectral * self.kernel_fft, s=self.fft_shape)
        h, w = self.shape
        return full[160:160 + h, 160:160 + w]

    def prepare_truth(self, truth):
        result = []
        for cls in (2, 1):
            mask = (truth == cls).astype(np.float64)
            mean = self.conv(mask) / self.correction
            result.append((mask, mean, mean - mean * mean))
        return result

    def score(self, prediction, cached_truth):
        hard(prediction.shape == self.shape and
             np.isin(prediction, (0, 1, 2)).all(),
             "Invalid official KTC scoring input")
        scores = []
        for cls, (truth, mt, vt) in zip((2, 1), cached_truth):
            mask = (prediction == cls).astype(np.float64)
            mr = self.conv(mask) / self.correction
            vr = mr - mr * mr
            cov = self.conv(truth * mask) / self.correction - mt * mr
            numerator = (2 * mt * mr + 1e-4) * (2 * cov + 9e-4)
            denominator = ((mt * mt + mr * mr + 1e-4) *
                           (vt + vr + 9e-4))
            scores.append(float(np.mean(numerator / denominator)))
        value = 0.5 * sum(scores)
        hard(math.isfinite(value), "Nonfinite KTC score")
        return float(value)


def scoring_equivalence_preflight():
    vendor = safe_path("03_scripts/ktc_vendor")
    sys.path.insert(0, str(vendor))
    from KTCScoring import ssim as official_ssim
    rng = np.random.default_rng(2026)
    for _ in range(3):
        a = rng.integers(0, 3, (12, 12))
        b = rng.integers(0, 3, (12, 12))
        official = 0.5 * (official_ssim(a == 2, b == 2) +
                          official_ssim(a == 1, b == 1))
        engine = FastKTC(a.shape)
        fast = engine.score(b, engine.prepare_truth(a))
        hard(abs(float(official) - fast) < 1e-10,
             "Official KTC scoring equivalence failed")
    a = rng.integers(0, 3, (256, 256))
    b = a.copy()
    b[::19, ::13] = (b[::19, ::13] + 1) % 3

    def fft_ref_ssim(truth, pred):
        t = np.asarray(truth, dtype=np.float64)
        r = np.asarray(pred, dtype=np.float64)
        def conv(z):
            return fftconvolve(z, KERNEL, mode="same")
        correction = conv(np.ones_like(t))
        mt, mr = conv(t) / correction, conv(r) / correction
        vt, vr = conv(t * t) / correction - mt * mt, conv(r * r) / correction - mr * mr
        cov = conv(t * r) / correction - mt * mr
        return float(np.mean(((2 * mt * mr + 1e-4) * (2 * cov + 9e-4)) /
                             ((mt * mt + mr * mr + 1e-4) * (vt + vr + 9e-4))))

    reference = 0.5 * (fft_ref_ssim(a == 2, b == 2) +
                       fft_ref_ssim(a == 1, b == 1))
    engine = FastKTC()
    fast = engine.score(b, engine.prepare_truth(a))
    hard(abs(reference - fast) < 1e-10,
         "Full-image KTC FFT scoring equivalence failed")
    print("D1b_OFFICIAL_KTC_SCORING_EQUIVALENCE_PASS", flush=True)


def train_ids_from_split():
    split = pd.read_csv(safe_path(f"{SIM}/split.csv"))
    hard(list(split.columns) == ["id", "seed", "split"] and len(split) == 6000,
         "Expected split.csv header id,seed,split and 6000 rows")
    ids = pd.to_numeric(split["id"], errors="coerce")
    hard(ids.notna().all() and np.all(np.isfinite(ids)) and
         np.all(ids.to_numpy() == np.rint(ids.to_numpy())) and
         ids.between(0, 999999).all() and not ids.duplicated().any(),
         "Invalid split sample IDs")
    labels = split["split"].astype(str).str.strip().str.lower()
    counts = labels.value_counts()
    hard(set(counts.index) == {"train", "val", "test"} and
         int(counts["train"]) == 4800 and
         int(counts["val"]) == 600 and int(counts["test"]) == 600,
         "Unexpected split partition sizes")
    return np.sort(ids[labels.eq("train")].astype(np.int64).to_numpy())


def simulation_moments():
    ids = train_ids_from_split()
    matrix = np.empty((4800, N_CHANNELS), dtype=np.float64)
    manifest = []
    first_ref = None
    for i, sid in enumerate(ids):
        relative = f"{SIM}/sample_{int(sid):06d}.mat"
        path = safe_path(relative)
        hard(path.is_file(), f"Missing train sample: {sid}")
        sample = read_mat(relative, ("U", "Uref"))
        u = vector2356(sample["U"], f"SIM {sid} U")
        ref = vector2356(sample["Uref"], f"SIM {sid} Uref")
        if first_ref is None:
            first_ref = ref.copy()
        else:
            hard(np.array_equal(first_ref, ref),
                 f"SIM Uref differs at sample {sid}")
        matrix[i, :] = (u - ref) / scale_reference(ref)
        manifest.append({"sample_id": int(sid), "path": relative,
                         "sha256": sha256(path)})
        if (i + 1) % 400 == 0:
            print(f"D1b_SIM_TRAIN_LOADED={i + 1}/4800", flush=True)
    hard(np.isfinite(matrix).all(), "Nonfinite simulation input")
    mu = matrix.mean(axis=0)
    sigma = matrix.std(axis=0, ddof=0)
    p1, p99 = np.percentile(matrix, [1, 99], axis=0)
    threshold = max(1e-15, 1e-12 * float(np.max(sigma)))
    valid = sigma > threshold
    hard(int(valid.sum()) == N_CHANNELS,
         f"Expected 2356 valid SIM channels, found {int(valid.sum())}")
    hard(np.isfinite(mu).all() and np.isfinite(sigma).all(),
         "Nonfinite SIM moments")
    hard(np.all(p1 <= p99), "Invalid SIM percentiles")
    write_csv(OUT / "sim_train_manifest.csv", manifest)
    print("D1b_SIM_MOMENTS_DDOF0_PASS", flush=True)
    return mu, sigma, (p1 - mu) / sigma, (p99 - mu) / sigma


def role_groups(on_current, touches_hub):
    return {(bool(c), bool(h)): (on_current == c) & (touches_hub == h)
            for c in (False, True) for h in (False, True)}


def estimate_arm(arm, phantom, z_all, groups):
    hard(arm in ARMS and phantom in (1, 2, 3, 4),
         "Unknown arm or phantom")
    a = np.zeros(N_CHANNELS, dtype=np.float64)
    b = np.ones(N_CHANNELS, dtype=np.float64)
    rows = []
    label = LABELS[arm]
    status = ("in-sample" if arm in ("R4", "R5") else
              "LOO" if arm in ("R1", "R2", "R3") else "none")
    sources = ([] if arm == "R0" else
               [1, 2, 3, 4] if arm in ("R4", "R5") else
               [p for p in range(1, 5) if p != phantom])
    hard((len(sources) == 0 if arm == "R0" else
          len(sources) == 4 if arm in ("R4", "R5") else
          len(sources) == 3), "Invalid source phantom count")
    stack = (np.stack([z_all[p] for p in sources], axis=0)
             if sources else None)

    def add(group, count, aa, bb, summary=False, current=None, hub=None):
        if summary:
            rows.append({
                "phantom": phantom, "arm": arm, "arm_label": label,
                "independence": status, "source_phantoms": ",".join(map(str, sources)),
                "scope": group, "meas_on_current": current, "touches_hub": hub,
                "n_channels": count, "a": np.nan, "b": np.nan,
                "a_median": float(np.median(aa)),
                "a_p05": float(np.percentile(aa, 5)),
                "a_p95": float(np.percentile(aa, 95)),
                "b_median": float(np.median(bb)),
                "b_p05": float(np.percentile(bb, 5)),
                "b_p95": float(np.percentile(bb, 95)),
            })
        else:
            rows.append({
                "phantom": phantom, "arm": arm, "arm_label": label,
                "independence": status, "source_phantoms": ",".join(map(str, sources)),
                "scope": group, "meas_on_current": current, "touches_hub": hub,
                "n_channels": count, "a": float(aa), "b": float(bb),
                "a_median": np.nan, "a_p05": np.nan, "a_p95": np.nan,
                "b_median": np.nan, "b_p05": np.nan, "b_p95": np.nan,
            })

    if arm == "R0":
        add("identity", N_CHANNELS, 0.0, 1.0)
    elif arm == "R1":
        aa, bb = float(stack.mean()), float(stack.std(ddof=0))
        hard(bb > 1e-12, "R1 pooled scale degenerate")
        a[:] = aa
        b[:] = bb
        add("global", N_CHANNELS, aa, bb)
    elif arm in ("R2", "R5"):
        for (current, hub), selected in groups.items():
            values = stack[:, selected].reshape(-1)
            aa, bb = float(values.mean()), float(values.std(ddof=0))
            hard(bb > 1e-12 and np.isfinite(bb),
                 f"{arm}: degenerate group {current},{hub}")
            a[selected], b[selected] = aa, bb
            add(f"group_{int(current)}_{int(hub)}", int(selected.sum()),
                aa, bb, current=current, hub=hub)
    else:
        a[:] = stack.mean(axis=0)
        b[:] = np.maximum(stack.std(axis=0, ddof=0), 0.25)
        add("per_channel_summary", N_CHANNELS, a, b, summary=True)
    hard(np.isfinite(a).all() and np.isfinite(b).all() and np.all(b > 0),
         f"{arm}: invalid learned moments")
    return a, b, rows


def rescale_input(arm, phantom, z_all, mu, sigma, groups):
    a, b, moment_rows = estimate_arm(arm, phantom, z_all, groups)
    if arm == "R0":
        # R0 must be the untouched frozen G4 input; no clipping at baseline.
        z_effective = z_all[phantom].copy()
    else:
        z_prime = (z_all[phantom] - a) / b
        z_effective = np.clip(z_prime, -8.0, 8.0)
    x_prime = mu + sigma * z_effective
    hard(np.isfinite(x_prime).all(), f"{arm} P{phantom}: nonfinite rescale")
    return x_prime, z_effective, moment_rows


def compute_shift_rows(p, arm, z_eff, on_current, z_p1, z_p99):
    rows = []
    outside = (z_eff < z_p1) | (z_eff > z_p99)
    for flag in (False, True):
        chosen = (on_current == flag)
        rows.append({
            "phantom": p, "arm": arm, "arm_label": LABELS[arm],
            "independence": "in-sample" if arm in ("R4", "R5") else
                            "LOO" if arm in ("R1", "R2", "R3") else "none",
            "meas_on_current": bool(flag),
            "n_channels": int(chosen.sum()),
            "mean_abs_z_after": float(np.abs(z_eff[chosen]).mean()),
            "outside_sim_p1_p99_fraction": float(outside[chosen].mean()),
        })
    return rows


def make_p4_figure(truth, pred_map, centres, geom):
    cmap = ListedColormap(["#f3f3f3", "#d95f02", "#1b9e77"])
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    images = [("P4 ground truth", truth)] + [
        (LABELS[arm] + " | L1", pred_map[arm]) for arm in ARMS]
    hub_ids = np.array(sorted(HUBS), dtype=np.int64) - 1
    for ax, (title, image) in zip(axes.flat, images):
        ax.imshow(image, cmap=cmap, vmin=-0.5, vmax=2.5,
                  extent=(-RADIUS, RADIUS, -RADIUS, RADIUS),
                  origin="upper", interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), RADIUS, fill=False,
                                color="black", linewidth=0.8))
        ax.scatter(centres[:, 0], centres[:, 1], s=10, color="black", zorder=5)
        ax.scatter(centres[hub_ids, 0], centres[hub_ids, 1], s=43,
                   facecolors="yellow", edgecolors="black", linewidths=0.7,
                   zorder=6)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    axes.flat[-1].axis("off")
    fig.suptitle("P4: fixed frozen model; electrode hubs in yellow")
    fig.tight_layout()
    save_figure(fig, OUT / "fig_p4_arms.png")


def make_score_figure(scores):
    frame = pd.DataFrame(scores)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for p, ax in zip(range(1, 5), axes.flat):
        part = frame.loc[frame["phantom"].eq(p)]
        for arm in ARMS:
            sub = part.loc[part["arm"].eq(arm)].sort_values("level")
            hard(len(sub) == 7, f"P{p} {arm}: expected seven scores")
            ax.plot(sub["level"], sub["official_ktc_score"],
                    marker="o", markersize=3, linewidth=1.2, label=LABELS[arm])
        ax.set_title(f"Phantom {p}")
        ax.set_xlabel("Electrode-off level")
        ax.set_ylabel("Official KTC score")
        ax.set_xticks(range(1, 8))
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("D1b exploratory rescale (not a G4 re-evaluation)")
    fig.tight_layout()
    save_figure(fig, OUT / "fig_scores.png")


def fmt(value, precision=5):
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{precision}f}"


def markdown_table(headers, rows):
    text = ["| " + " | ".join(map(str, headers)) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |"]
    text += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join(text)


def generate_report(score_rows, shift_rows, moment_rows, inputs, identity_n):
    frame = pd.DataFrame(score_rows)
    shift = pd.DataFrame(shift_rows)
    moments = pd.DataFrame(moment_rows)
    level1 = frame[frame.level.eq(1)]
    baselines = level1[level1.arm.eq("R0")].set_index("phantom")
    score_table = []
    for p in range(1, 5):
        score_table.append([f"P{p}"] + [fmt(level1.loc[
            level1.phantom.eq(p) & level1.arm.eq(a),
            "official_ktc_score"].iloc[0]) for a in ARMS])
    means = []
    for arm in ARMS:
        sub = frame[frame.arm.eq(arm)]
        hard(len(sub) == 28, f"{arm}: expected 28 scores")
        means.append([LABELS[arm], fmt(sub.official_ktc_score.mean()),
                      fmt(sub.delta_vs_R0.mean())])
    fp2 = []
    for arm in ARMS:
        sub = level1[level1.phantom.eq(4) & level1.arm.eq(arm)].iloc[0]
        fp2.append([LABELS[arm], int(sub.fp_class2_area_px),
                    int(sub.fp_class2_components_r_over_R_gt_0p5)])
    criteria = []
    base = float(baselines.loc[4, "official_ktc_score"])
    for arm in ("R1", "R2", "R3"):
        a = level1[level1.arm.eq(arm)].set_index("phantom")
        gain = float(a.loc[4, "official_ktc_score"]) - base
        declines = [p for p in (1, 2, 3) if float(
            a.loc[p, "official_ktc_score"] -
            baselines.loc[p, "official_ktc_score"]) < -0.03]
        criteria.append([LABELS[arm], fmt(gain),
                         "YES" if gain >= 0.10 else "NO",
                         "YES: " + ",".join(f"P{p}" for p in declines)
                         if declines else "NO"])
    shift_table = []
    for p in range(1, 5):
        for arm in ARMS:
            sub = shift[shift.phantom.eq(p) & shift.arm.eq(arm)]
            hard(len(sub) == 2, "Input shift row mismatch")
            no = sub[sub.meas_on_current.eq(False)].iloc[0]
            yes = sub[sub.meas_on_current.eq(True)].iloc[0]
            shift_table.append([f"P{p}", LABELS[arm],
                                fmt(no.mean_abs_z_after, 3),
                                fmt(no.outside_sim_p1_p99_fraction, 3),
                                fmt(yes.mean_abs_z_after, 3),
                                fmt(yes.outside_sim_p1_p99_fraction, 3)])
    m4 = moments[moments.phantom.eq(4)]
    moment_table = []
    for _, row in m4.iterrows():
        if row.scope == "per_channel_summary":
            values = [f"a median {fmt(row.a_median, 3)} "
                      f"[p05 {fmt(row.a_p05, 3)}, p95 {fmt(row.a_p95, 3)}]",
                      f"b median {fmt(row.b_median, 3)} "
                      f"[p05 {fmt(row.b_p05, 3)}, p95 {fmt(row.b_p95, 3)}]"]
        else:
            values = [fmt(row.a, 4), fmt(row.b, 4)]
        moment_table.append([row.arm_label, row.scope] + values)
    lines = [
        "# D1b: Test-time voltage rescaling to simulation moments",
        "", "## 1. Scope and frozen identity", "",
        "Exploratory inference only. Frozen B0 FC-UNet (seed 42, best epoch 136). "
        "No retraining, tuning, model selection, or Block C modification.", "",
        f"- R0 pixel-identical to G4 R2 predictions: **{identity_n}/28 PASS** "
        "(4 phantoms × 7 levels, `np.array_equal`).",
        "- Frozen batch size: 32; normalization and level masks match G4.",
        "- Input data: four KTC TrainingData phantoms and 4,800 SIM_KTC32_V1 training samples.",
        "- G4 R2 input SHA256: `" + inputs[f"{G4}/predictions.npz"] + "`.",
        "- `elcenterangles` not used: offset π/2 relative to the image frame.",
        "", "## 2. Arms and formulas", "",
        "For channel c, x=(U-Uelref)/max(|Uelref|, 0.05 max|Uelref|), "
        "z=(x-μ_c)/σ_c. μ_c and σ_c use 4,800 full-data simulation training "
        "samples (ddof=0). Moments are fitted before masks; masks are applied "
        "after rescaling. No noise is added.", "",
        "- **R0 (original):** unchanged x; identity baseline, **no clipping**.",
        "- **R1 (LOO global):** z'=(z-a)/b with pooled 3-other-phantom mean/std.",
        "- **R2 (LOO group):** four (meas_on_current × touches_hub) pooled "
        "mean/std groups from 3 other phantoms.",
        "- **R3 (LOO channel):** per-channel mean/std from 3 other phantoms; "
        "b_c=max(std_c,0.25).",
        "- **R4 (in-sample channel):** per-channel all-4-phantom moments, "
        "b_c=max(std_c,0.25). This is **not independent**.",
        "- **R5 (in-sample group):** group pooled all-4-phantom moments. "
        "This is **not independent**.",
        "- R1–R5 apply x'=μ_c+σ_c clip(z',−8,8) before frozen level masks.",
        "- R4/R5 are in-sample upper-bound diagnostics, not independent tests.",
        "", "## 3. Official KTC scores at level 1", "",
        markdown_table(["Phantom"] + [LABELS[a] for a in ARMS], score_table),
        "", "## 4. Descriptive mean across 28 phantom × level images", "",
        "**Not a G4 re-evaluation.** These 28-image means describe each arm only.",
        "", markdown_table(["Arm", "Mean score", "Mean Δ vs R0"], means),
        "", "## 5. P4 level-1 false-positive class-2 area", "",
        "Areas count pixels strictly inside the EIT disk; components use "
        "8-connectivity and centroid r/R > 0.5.", "",
        markdown_table(["Arm", "FP class-2 area (px)",
                        "FP class-2 components r/R > 0.5"], fp2),
        "", "## 6. Input shift after rescaling", "",
        "Mean |z_after| and outside-simulation [p1,p99] channel fraction "
        "use the same simulation percentiles as D1. 'Current' means "
        "meas_on_current=True. In R1–R5, z_after includes the ±8 clip. "
        "R0 is left unchanged.", "",
        markdown_table(["Phantom", "Arm", "Other |z|", "Other outside",
                        "Current |z|", "Current outside"], shift_table),
        "", "## 7. Fitted affine moments", "",
        "P4 coefficients below. `moments.csv` contains all phantoms. "
        "R3/R4 report median and 5th–95th percentile ranges over channels.", "",
        markdown_table(["Arm", "Scope", "a / a summary", "b / b summary"], moment_table),
        "", "## 8. Prespecified LOO diagnostic thresholds", "",
        "P4 improvement uses Δscore ≥ 0.10 at L1. A P1–P3 degradation "
        "is a drop strictly greater than 0.03 at L1.", "",
        markdown_table(["LOO arm", "P4 ΔL1", "P4 improves ≥ 0.10?",
                        "Any P1–P3 drops > 0.03?"], criteria),
        "", "## 9. Scope restrictions", "",
        "R0 is a strict 28/28 identity check. R1–R3 are leave-one-phantom-out "
        "with only three other phantoms supplying moments. R4 and R5 use "
        "the target phantom and are in-sample, not independent; their scores "
        "must not support generalization or model selection claims. "
        "No EvaluationData* or SIM_KTC32_V2 was accessed. "
        "Existing G4, Block C and checkpoint files were read-only.",
        "", "Exploratory, model frozen, LOO arms are the only independent ones; "
        "Director decides; nothing selected from these results.", "",
    ]
    return "\n".join(lines)


def main():
    started = now_utc()
    tick = time.perf_counter()
    inputs = preflight()
    OUT.mkdir(parents=True, exist_ok=False)
    status = "HARD_STOP"
    error = None
    summary = {"analysis": "EXPLORATORY_INFERENCE_ONLY", "identity_pass_count": 0}
    try:
        scoring_equivalence_preflight()
        model = load_model()
        ref, inj, mpat, voltages, truths = load_real()
        g4_predictions = load_g4_predictions()
        masks = build_masks(inj, mpat)
        originals = identity_all28(model, ref, voltages, truths,
                                   masks, g4_predictions)
        summary["identity_pass_count"] = 28
        centres, _ = mesh_geometry()
        geom = pixel_disk()
        on_current, touches_hub = channel_roles(inj, mpat)
        groups = role_groups(on_current, touches_hub)
        mu, sigma, z_p1, z_p99 = simulation_moments()
        z_all = {p: (originals[p] - mu) / sigma for p in range(1, 5)}
        hard(all(np.isfinite(z).all() for z in z_all.values()),
             "Nonfinite standardized real input")
        engine = FastKTC()
        truths_cached = {p: engine.prepare_truth(truths[p])
                         for p in range(1, 5)}
        score_rows, moment_rows, shift_rows = [], [], []
        p4_images = {}
        baseline_scores = {}
        for p in range(1, 5):
            for arm in ARMS:
                x_prime, z_effective, moments = rescale_input(
                    arm, p, z_all, mu, sigma, groups)
                moment_rows.extend(moments)
                shift_rows.extend(compute_shift_rows(
                    p, arm, z_effective, on_current, z_p1, z_p99))
                for level in range(1, 8):
                    # Identity checked already for all R0 cases; reuse exact
                    # frozen G4 arrays, so no second inference is necessary.
                    if arm == "R0":
                        pred = g4_predictions[f"phantom{p}_level{level}"]
                    else:
                        pred = infer_normalized32(model, x_prime, masks[level])
                    score = engine.score(pred, truths_cached[p])
                    fp1, fp2, far2 = fp_metrics(truths[p], pred, geom)
                    if arm == "R0":
                        baseline_scores[(p, level)] = score
                    hard((p, level) in baseline_scores,
                         "Missing R0 baseline score")
                    delta = score - baseline_scores[(p, level)]
                    score_rows.append({
                        "phantom": p, "level": level,
                        "arm": arm, "arm_label": LABELS[arm],
                        "independence": "in-sample" if arm in ("R4", "R5") else
                                        "LOO" if arm in ("R1", "R2", "R3") else "none",
                        "official_ktc_score": score, "delta_vs_R0": delta,
                        "fp_class1_area_px": fp1, "fp_class2_area_px": fp2,
                        "fp_class2_components_r_over_R_gt_0p5": far2,
                    })
                    if p == 4 and level == 1:
                        p4_images[arm] = pred.copy()
                    print(f"D1b_SCORE_P{p}_L{level}_{arm}={score:.12g} "
                          f"DELTA={delta:.12g}", flush=True)
        hard(len(score_rows) == 168 and len(shift_rows) == 48 and
             len(p4_images) == 6, "Incomplete 6-arm experiment")
        write_csv(OUT / "scores.csv", score_rows)
        write_csv(OUT / "moments.csv", moment_rows)
        write_csv(OUT / "input_shift_after.csv", shift_rows)
        make_p4_figure(truths[4], p4_images, centres, geom)
        make_score_figure(score_rows)
        report = generate_report(score_rows, shift_rows, moment_rows,
                                 inputs, summary["identity_pass_count"])
        atomic_text(REPORT, report)
        score_frame = pd.DataFrame(score_rows)
        summary.update({
            "n_phantoms": 4, "n_levels": 7, "n_arms": 6,
            "n_scores": len(score_rows), "n_sim_training": 4800,
            "arm_mean_scores": {arm: float(score_frame.loc[
                score_frame.arm.eq(arm), "official_ktc_score"].mean())
                for arm in ARMS},
            "data_leakage_policy": "LOO R1-R3; in-sample R4-R5",
            "clipping": "R0 untouched; R1-R5 z_prime clipped to [-8,8]",
            "model_frozen": True, "training_performed": False,
            "parameter_selection_performed": False,
            "g4_re_evaluation": False,
        })
        write_json(OUT / "d1b_result.json", summary)
        status = "COMPLETE"
        print("D1b_ALL_SIX_ARMS_COMPLETE", flush=True)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"D1b_HARD_STOP={error}", flush=True)
        if str(exc).startswith("HARD_STOP:"):
            raise
        raise RuntimeError("HARD_STOP: " + error) from exc
    finally:
        outputs = {f.name: sha256(f) for f in OUT.iterdir()
                   if f.is_file() and f.name != "provenance.json"}
        write_json(OUT / "provenance.json", {
            "status": status, "error": error,
            "analysis": "EXPLORATORY_INFERENCE_ONLY",
            "script": SCRIPT_REL, "script_sha256": sha256(__file__),
            "input_sha256": inputs, "output_sha256": outputs,
            "report": REPORT_REL,
            "report_sha256": sha256(REPORT) if REPORT.is_file() else None,
            "sim_train_manifest_sha256": outputs.get("sim_train_manifest.csv"),
            "summary": summary, "frozen_checkpoint":
                "04_runs/EAG_S05_B0_seed42/best.pt",
            "model_frozen": True, "training_performed": False,
            "parameter_selection_performed": False,
            "arm_independence": {a: "in-sample" if a in ("R4", "R5") else
                                 "LOO" if a in ("R1", "R2", "R3") else "none"
                                 for a in ARMS},
            "score_method": "FFT-equivalent official KTCScoring.py SSIM, preflight verified",
            "simulation_std_ddof": 0,
            "effective_inference_batch": BATCH,
            "versions": {"python": sys.version, "numpy": np.__version__,
                         "pandas": pd.__version__, "scipy": scipy.__version__,
                         "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(0)
                                if torch.cuda.is_available() else None,
                         "matplotlib": matplotlib.__version__},
            "start_utc": started, "end_utc": now_utc(),
            "wall_seconds": time.perf_counter() - tick,
        })
    if status == "COMPLETE":
        print(f"D1b_REPORT_SHA256={sha256(REPORT)}", flush=True)
        print(f"D1b_PROVENANCE_SHA256={sha256(OUT / 'provenance.json')}", flush=True)
        print("D1b_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
