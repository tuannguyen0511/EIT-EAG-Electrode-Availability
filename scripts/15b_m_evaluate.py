from __future__ import annotations

"""D2 fixed evaluator: sim-to-real repair, preregistration V1.

Independent implementation. No imports from S05/S06/G3/D1b scripts.
B0 and Block C are read-only. Sealed EvaluationData and SIM_KTC32_V2
are prohibited. No training or model selection outside the fixed rule.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
import warnings
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.io import loadmat
from scipy.signal import fftconvolve
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "03_scripts/15b_m_evaluate.py"
OUT = ROOT / "04_runs/EAG_M_eval"
REPORT = ROOT / "05_reports/M_COMPONENTS.md"
SIM = "02_data_sim/SIM_KTC32_V1"
REAL = "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python"
G4 = "04_runs/EAG_S09_G4_R2"
D1B = "04_runs/EAG_D1b_rescale"
B0RUN = "04_runs/EAG_S05_B0_seed42"
BATTERY = "04_runs/EAG_S02_masks_A1/mask_battery_v1.json"
CLASSICAL_SIM = "04_runs/EAG_S08_classical/scores_unique.parquet"
OED = "04_runs/EAG_S04_oed/oed_battery_v1.parquet"
BASE_UNIQUE = "04_runs/EAG_S06_eval_seed42/scores_unique.parquet"
BASE_G3A = "04_runs/EAG_S07_G3/g3a.csv"
N = 2356
BATCH = 32
RADIUS = 0.115
LEVEL_NVALID = (2356, 1624, 1404, 1200, 1012, 630, 513)
ARMS = ("B0", "T1", "M1", "M2", "M3")
VARIANTS = ("R1",)
FAMILIES = ("C", "D", "P", "R")
HUBS = {1, 9, 17, 25}
BEST_B0 = 0.7098539306264502
CLASSICAL_EXPECTED = 0.74649006526848283
DEV_THRESHOLD = 0.69649006526848278
PREREG_SHA = "31e4fdf0821749c0ae45b7e6ce01ca4bf7eb832c3c408fbd4f88fb7fd7bb8c58"
EXPECTED = {
    "06_prereg/D2_PREREG_V1.md": PREREG_SHA,
    "03_scripts/05_train_b0_seed42.py": "2c8a27b1e663cc0c2212bee24569e7d332576aca2eea8c82450a211bb27b76bd",
    "03_scripts/06_eval_sim_battery.py": "74ae3c09d38bb1ed3aaa36a6eeaa649fcbc500e2e2c55e1be3af059e08991f05",
    "03_scripts/07_h2_analysis.py": "60d51ce468d77d7b45f95699206d1371b88a5af1828ca8d70f803ebb0011befc",
    "03_scripts/11d_d1b_voltage_rescale.py": "a1e2881b9b64e7301160da18abb503f65b232733cb19ba862d2011e46d1854d8",
    f"{B0RUN}/best.pt": "e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1",
    f"{G4}/predictions.npz": "9702786c3122b92569e045232507c9eb25625bf802c2012e6162b69e90088d2d",
    f"{G4}/g4_scores.csv": "cc920f65c86bfb9537c8d669bf843ce733d1f11acfd75da77c83f264389f5d44",
    f"{D1B}/provenance.json": "385f931ed0c5d35a6e25d612ef6b5f2a6e921acb4f50eb836b9bb6ec78ae7550",
    f"{SIM}/split.csv": "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    BATTERY: "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7",
    "04_runs/EAG_S06_eval_seed42/mask_unique_map.csv": "e297a9bf3b9bef6fe7893662b9f4e6814786bd24f94370ede5ce41b74e3e3182",
    CLASSICAL_SIM: "c36cdca8a5617136a2df4961bb4f363603048c5f3912a9ad22bd1d26779d5f6f",
    OED: "856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2",
    BASE_UNIQUE: "b8614c09ce0a5ef058ad75a988f49884ac6e04a232c7c0173137c981ff8b67cb",
    "03_scripts/ktc_vendor/KTCScoring.py": "b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a",
    "03_scripts/ktc_vendor/Mesh_sparse.mat": "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
    f"{REAL}/TrainingData/ref.mat": "105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8",
}


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def safe_input(relative):
    p = (ROOT / relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()), "Input outside repository")
    hard(not any(part.lower().startswith("evaluationdata") or
                 part.lower() == "sim_ktc32_v2" for part in p.parts),
         f"Forbidden input: {relative}")
    return p


def sha256(path):
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def now():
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
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def atomic_text(path, content):
    p = Path(path)
    hard(p.parent.is_dir() and not p.exists(), f"Output exists or parent missing: {p}")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=p.parent, prefix=p.name + ".",
                                         suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        hard(not p.exists(), f"Output appeared: {p}")
        os.replace(tmp, p)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_json(path, obj):
    atomic_text(path, json.dumps(clean(obj), indent=2, ensure_ascii=False,
                                 allow_nan=False) + "\n")


def write_csv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    atomic_text(path, frame.to_csv(index=False, float_format="%.16g"))


def write_parquet(path, frame):
    p = Path(path)
    hard(not p.exists(), f"Output already exists: {p}")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=p.parent, prefix=p.name + ".",
                                         suffix=".parquet", delete=False) as f:
            tmp = Path(f.name)
        frame.to_parquet(tmp, index=False)
        hard(not p.exists(), f"Output appeared: {p}")
        os.replace(tmp, p)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def save_fig(fig, path):
    p = Path(path)
    hard(not p.exists(), f"Figure already exists: {p}")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=p.parent, prefix=p.stem + ".",
                                         suffix=".png", delete=False) as f:
            tmp = Path(f.name)
        fig.savefig(tmp, dpi=300, format="png", bbox_inches="tight")
        hard(not p.exists(), f"Figure appeared: {p}")
        os.replace(tmp, p)
    finally:
        plt.close(fig)
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def preflight():
    hard(not OUT.exists(), "D2 evaluation run already exists")
    hard(not REPORT.exists(), "D2 report already exists")
    hard(REPORT.parent.is_dir(), "05_reports directory missing")
    hard(Path(__file__).resolve() == (ROOT / SCRIPT).resolve(),
         "Evaluator must reside at designated script path")
    hashes = {}
    for rel, expected in EXPECTED.items():
        path = safe_input(rel)
        hard(path.is_file(), f"Missing input: {rel}")
        digest = sha256(path)
        hard(digest == expected, f"SHA mismatch: {rel}; {digest}")
        hashes[rel] = digest
    d1prov = json.loads(safe_input(f"{D1B}/provenance.json").read_text("utf-8"))
    hard(d1prov.get("status") == "COMPLETE", "D1b provenance not COMPLETE")
    rel = f"{D1B}/scores.csv"
    hashes[rel] = sha256(safe_input(rel))
    hard(hashes[rel] == d1prov.get("output_sha256", {}).get("scores.csv"),
         "D1b scores SHA not equal to provenance")
    for p in range(1, 5):
        for rel in (f"{REAL}/TrainingData/data{p}.mat",
                    f"{REAL}/GroundTruths/true{p}.mat"):
            hard(safe_input(rel).is_file(), f"Missing real input: {rel}")
            hashes[rel] = sha256(safe_input(rel))
            hard(hashes[rel] == d1prov.get("input_sha256", {}).get(rel),
                 f"Real-data identity differs from D1b: {rel}")
    for rel in (BASE_G3A,
                "04_runs/EAG_S06_eval_seed42/provenance.json"):
        hard(safe_input(rel).is_file(), f"Missing input: {rel}")
        hashes[rel] = sha256(safe_input(rel))
    g3prov = safe_input("04_runs/EAG_S07_G3/provenance.json")
    hard(g3prov.is_file(), "Missing frozen G3 provenance")
    hashes["04_runs/EAG_S07_G3/provenance.json"] = sha256(g3prov)
    g3 = json.loads(g3prov.read_text("utf-8"))
    hard(g3.get("status") == "COMPLETE", "Frozen G3 incomplete")
    hard(g3.get("output_sha256", {}).get("g3a.csv") == hashes[BASE_G3A],
         "Frozen G3a CSV SHA mismatch")
    print("ME_PREFLIGHT_SHA256_PASS", flush=True)
    return hashes


class DoubleConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1),
                                 nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                                 nn.Conv2d(co, co, 3, padding=1),
                                 nn.BatchNorm2d(co), nn.ReLU(inplace=True))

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
        d3 = self.dec3(torch.cat((F.interpolate(e4, size=e3.shape[-2:],
                                               mode="bilinear", align_corners=False), e3), 1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:],
                                               mode="bilinear", align_corners=False), e2), 1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:],
                                               mode="bilinear", align_corners=False), e1), 1))
        return F.interpolate(self.out(d1), size=(256, 256),
                             mode="bilinear", align_corners=False)


AXIS = np.arange(-160, 161, dtype=np.float64)
XX, YY = np.meshgrid(AXIS, AXIS)
KERNEL = np.exp(-0.5 * (XX * XX + YY * YY) / (80.0 ** 2)) / np.sqrt(2 * np.pi)


class FastKTC:
    def __init__(self, shape=(256, 256)):
        self.shape = shape
        h, w = shape
        self.fft_shape = (next_fast_len(h + 320), next_fast_len(w + 320))
        self.kf = rfft2(KERNEL, s=self.fft_shape)
        self.correction = self.conv(np.ones(shape, np.float64))
        hard(np.all(self.correction > 0), "KTC correction invalid")

    def conv(self, x):
        full = irfft2(rfft2(np.asarray(x, dtype=np.float64), s=self.fft_shape)
                     * self.kf, s=self.fft_shape)
        h, w = self.shape
        return full[160:160 + h, 160:160 + w]

    def truth_cache(self, y):
        cache = []
        for cls in (2, 1):
            a = (y == cls).astype(np.float64)
            mu = self.conv(a) / self.correction
            cache.append((a, mu, mu - mu * mu))
        return cache

    def score(self, yhat, cache):
        results = []
        for cls, (a, ma, va) in zip((2, 1), cache):
            b = (yhat == cls).astype(np.float64)
            mb = self.conv(b) / self.correction
            vb = mb - mb * mb
            cov = self.conv(a * b) / self.correction - ma * mb
            ss = ((2 * ma * mb + 1e-4) * (2 * cov + 9e-4) /
                  ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4)))
            results.append(float(np.mean(ss)))
        score = 0.5 * sum(results)
        hard(math.isfinite(score), "Invalid official KTC score")
        return float(score)


def ktc_preflight():
    sys.path.insert(0, str(safe_input("03_scripts/ktc_vendor")))
    from KTCScoring import ssim
    rng = np.random.default_rng(2026)
    for _ in range(3):
        a = rng.integers(0, 3, (12, 12))
        b = rng.integers(0, 3, (12, 12))
        official = 0.5 * (ssim(a == 2, b == 2) + ssim(a == 1, b == 1))
        fast = FastKTC(a.shape).score(b, FastKTC(a.shape).truth_cache(a))
        hard(abs(float(official) - fast) < 1e-10,
             "KTC official scorer equivalence failed")
    a = rng.integers(0, 3, (256, 256))
    b = a.copy()
    b[::19, ::13] = (b[::19, ::13] + 1) % 3
    from scipy.signal import fftconvolve
    def reference(z, r):
        z, r = np.asarray(z, float), np.asarray(r, float)
        conv = lambda x: fftconvolve(x, KERNEL, mode="same")
        corr = conv(np.ones_like(z))
        mz, mr = conv(z) / corr, conv(r) / corr
        vz, vr = conv(z * z) / corr - mz * mz, conv(r * r) / corr - mr * mr
        cov = conv(z * r) / corr - mz * mr
        return np.mean(((2 * mz * mr + 1e-4) * (2 * cov + 9e-4)) /
                       ((mz * mz + mr * mr + 1e-4) * (vz + vr + 9e-4)))
    official = 0.5 * (reference(a == 2, b == 2) + reference(a == 1, b == 1))
    eng = FastKTC()
    hard(abs(official - eng.score(b, eng.truth_cache(a))) < 1e-10,
         "Full-image FFT scorer equivalence failed")
    print("ME_KTC_EQUIVALENCE_PASS", flush=True)


def read_mat(relative, names):
    path = safe_input(relative)
    hard(path.is_file(), f"Missing MAT: {relative}")
    data = loadmat(path, variable_names=list(names))
    for name in names:
        hard(name in data, f"MAT field missing: {relative} {name}")
    return data


def v2356(x, name):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    hard(x.shape == (N,) and np.isfinite(x).all(), f"Invalid vector: {name}")
    return x


def label(x, name):
    a = np.asarray(x)
    hard(a.shape == (256, 256) and np.isfinite(a).all() and
         np.isin(a, (0, 1, 2)).all(), f"Invalid label image: {name}")
    return a.astype(np.uint8)


def norm(u, ref):
    u, ref = v2356(u, "U"), v2356(ref, "Uref")
    mx = float(np.max(np.abs(ref)))
    hard(mx > 0, "Reference is zero")
    return (u - ref) / np.maximum(np.abs(ref), 0.05 * mx)


def load_real():
    d = read_mat(f"{REAL}/TrainingData/ref.mat", ("Uelref", "Injref", "Mpat"))
    ref = v2356(d["Uelref"], "Uelref")
    inj, mpat = np.asarray(d["Injref"]), np.asarray(d["Mpat"])
    hard(inj.shape == (32, 76) and mpat.shape == (32, 31), "Real protocol")
    signals, truths = {}, {}
    for p in range(1, 5):
        d = read_mat(f"{REAL}/TrainingData/data{p}.mat", ("Uel", "Inj", "Mpat"))
        y = read_mat(f"{REAL}/GroundTruths/true{p}.mat", ("truth",))
        hard(np.array_equal(d["Inj"], inj) and np.array_equal(d["Mpat"], mpat),
             f"P{p} protocol mismatch")
        signals[p] = norm(d["Uel"], ref)
        truths[p] = label(y["truth"], f"P{p} truth")
    return inj, mpat, signals, truths


def oncurrent(inj, mpat):
    current = [set((np.flatnonzero(inj[:, i]) + 1).tolist()) for i in range(76)]
    measuring = [set((np.flatnonzero(mpat[:, j]) + 1).tolist()) for j in range(31)]
    hard(all(len(c) == 2 and all(e % 2 for e in c) for c in current),
         "Injection pattern invalid")
    hard(all(len(m) == 2 for m in measuring), "Measurement pattern invalid")
    result = np.array([bool(c & m) for c in current for m in measuring], dtype=bool)
    hard(result.shape == (N,) and int(result.sum()) == 284,
         "On-current channel count mismatch")
    return result


def physical_mask(inj, mpat, off):
    inj_ok = np.ones(76, bool)
    meas_ok = np.ones(31, bool)
    for e in off:
        hard(1 <= int(e) <= 32, "Electrode off out of range")
        inj_ok &= ~(inj[e - 1, :] != 0)
        meas_ok &= ~(mpat[e - 1, :] != 0)
    return (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)


def dev_masks(inj, mpat):
    result = {}
    for level in range(1, 8):
        m = physical_mask(inj, mpat, list(range(1, 2 * (level - 1) + 1)))
        hard(int(m.sum()) == LEVEL_NVALID[level - 1],
             f"Dev mask level {level} mismatch")
        result[level] = m
    return result


def geometry():
    mesh = read_mat("03_scripts/ktc_vendor/Mesh_sparse.mat", ("g", "elfaces"))
    g = np.asarray(mesh["g"], dtype=np.float64)
    nodes = g.T[:, :2] if g.shape[0] in (2, 3) and g.shape[1] > 32 else g[:, :2]
    hard(nodes.ndim == 2 and nodes.shape[1] == 2 and np.isfinite(nodes).all(),
         "Mesh node coordinates invalid")
    cells = np.asarray(mesh["elfaces"], dtype=object).reshape(-1, order="F")
    hard(len(cells) == 32, "Expected 32 electrode sets")
    centers = np.empty((32, 2), dtype=float)
    for i, cell in enumerate(cells):
        ix = np.unique(np.asarray(cell, dtype=np.int64).reshape(-1))
        hard(len(ix) > 0 and ix.min() >= 0 and ix.max() < len(nodes),
             f"Mesh electrode {i+1} zero-based indexes invalid")
        hard(np.all(abs(np.linalg.norm(nodes[ix], axis=1) - RADIUS) <= 1e-6),
             f"Mesh electrode {i+1} radius invalid")
        centers[i] = nodes[ix].mean(axis=0)
    angles = np.arctan2(centers[:, 1], centers[:, 0])
    first = abs(np.degrees(np.angle(np.exp(1j * (angles[0] - np.pi / 2)))))
    diffs = np.degrees(np.mod(np.diff(np.r_[angles, angles[0]]), 2 * np.pi))
    err = min(max(abs(diffs - 11.25)), max(abs(diffs - 348.75)))
    hard(first <= .01 and err <= .01, "Mesh angle spacing mismatch")
    return centers


def load_frozen_predictions():
    with np.load(safe_input(f"{G4}/predictions.npz"), allow_pickle=False) as f:
        expected = ({f"phantom{p}_truth" for p in range(1, 5)} |
                    {f"phantom{p}_level{l}" for p in range(1, 5)
                     for l in range(1, 8)})
        hard(set(f.files) == expected, "G4 prediction keys mismatch")
        return {key: label(f[key], key) for key in f.files}


def load_model(path, arm):
    checkpoint = torch.load(safe_input(path), map_location="cpu", weights_only=False)
    hard(isinstance(checkpoint, dict) and "model" in checkpoint,
         f"{arm} checkpoint structure invalid")
    hard(int(checkpoint.get("seed", -1)) == 42, f"{arm} seed mismatch")
    if arm == "B0":
        hard(int(checkpoint.get("best_epoch", -1)) == 136,
             "B0 checkpoint epoch mismatch")
    else:
        hard(checkpoint.get("arm") == arm, f"{arm} checkpoint arm mismatch")
    model = FCUNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.cuda().eval()


def infer32(model, signal, mask):
    x = v2356(signal, "inference signal")
    m = np.asarray(mask, dtype=bool)
    hard(m.shape == (N,), "Inference mask shape")
    x32 = np.repeat(x[None], BATCH, axis=0)
    m32 = np.broadcast_to(m, x32.shape)
    features = np.concatenate((x32 * m32, m32), axis=1).astype(np.float32)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(torch.from_numpy(features).cuda())
        hard(torch.isfinite(logits).all().item(), "Nonfinite dev logits")
        result = logits.argmax(1).byte().cpu().numpy()
    hard(result.shape == (BATCH, 256, 256), "Frozen batch-32 shape mismatch")
    hard(np.array_equal(result, np.broadcast_to(result[:1], result.shape)),
         "Frozen batch-32 mismatch")
    return result[0].copy()


def infer_sim_batch(model, signals, mask):
    m = np.broadcast_to(np.asarray(mask, dtype=bool), signals.shape)
    features = np.concatenate((signals * m, m), axis=1).astype(np.float32)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(torch.from_numpy(features).cuda())
        hard(torch.isfinite(logits).all().item(), "Nonfinite sim logits")
        return logits.argmax(1).byte().cpu().numpy()


def fp_areas(truth, pred):
    pixel = -RADIUS + (np.arange(256) + .5) * (2 * RADIUS / 256)
    yy, xx = np.meshgrid(-pixel, pixel, indexing="ij")
    disk = np.hypot(xx, yy) <= RADIUS
    return (int(((pred == 1) & (truth != 1) & disk).sum()),
            int(((pred == 2) & (truth != 2) & disk).sum()))


def simulation_train(ids):
    matrix = np.empty((4800, N), dtype=np.float64)
    classes, manifest = [], []
    first_ref = None
    for i, sid in enumerate(ids):
        rel = f"{SIM}/sample_{int(sid):06d}.mat"
        data = read_mat(rel, ("U", "Uref", "gt"))
        ref = v2356(data["Uref"], f"SIM{sid} Uref")
        if first_ref is not None:
            hard(np.array_equal(first_ref, ref), "SIM train reference mismatch")
        else:
            first_ref = ref.copy()
        matrix[i] = norm(data["U"], ref)
        gt = label(data["gt"], f"SIM{sid} gt")
        classes.append(object_strata(gt))
        manifest.append({"sample_id": sid, "sha256": sha256(safe_input(rel))})
        if (i + 1) % 400 == 0:
            print(f"ME_SIM_TRAIN={i+1}/4800", flush=True)
    mu = matrix.mean(0)
    sigma = matrix.std(0, ddof=0)
    hard(np.isfinite(sigma).all() and np.all(sigma > max(1e-15, 1e-12 * sigma.max())),
         "Invalid simulation train std")
    write_csv(OUT / "sim_train_manifest.csv", manifest)
    return matrix, mu, sigma, classes


def object_strata(gt):
    counts = [ndimage.label(gt == cls, structure=np.ones((3, 3), dtype=np.uint8))[1]
              for cls in (1, 2)]
    count = int(sum(counts))
    hard(count >= 1, f"No connected components in ground truth: {count}")
    return count, bool(counts[1] > 0)


def split_ids():
    path = safe_input(f"{SIM}/split.csv")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    hard(len(rows) == 6000, "Split total != 6000")
    ids = [int(r["id"]) for r in rows]
    hard(len(set(ids)) == 6000 and set(ids) == set(range(1, 6001)),
         "Invalid sample IDs")
    out = {k: sorted(int(r["id"]) for r in rows if r["split"] == k)
           for k in ("train", "val", "test")}
    hard(tuple(map(len, out.values())) == (4800, 600, 600),
         "Incorrect split sizes")
    return out


def sim_test_ids(split):
    # Frozen S08 protocol: first 200 test IDs in split.csv file order.
    with safe_input(f"{SIM}/split.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        test_in_file_order = [int(r["id"]) for r in csv.DictReader(f)
                              if r["split"] == "test"]
    ids = test_in_file_order[:200]
    hard(len(test_in_file_order) == 600 and len(ids) == 200 and
         len(set(ids)) == 200 and set(ids).issubset(set(split["test"])),
         "First 200 test IDs invalid")
    classical = pd.read_parquet(safe_input(CLASSICAL_SIM),
                                columns=["sample_id"])
    classical_ids = set(classical.sample_id.astype(int).unique().tolist())
    hard(len(classical_ids) == 200 and set(ids) == classical_ids,
         "D2 sim test IDs differ from frozen S08 first200")
    print("ME_SIM_200_TEST_IDS_FROZEN_S08_PASS", flush=True)
    return ids




def battery_info(inj, mpat):
    data = json.loads(safe_input(BATTERY).read_text("utf-8"))
    all_masks = data.get("masks", [])
    hard(len(all_masks) == 196 and int(data.get("n_masks", -1)) == 196,
         "Battery !=196")
    map_df = pd.read_csv(safe_input(
        "04_runs/EAG_S06_eval_seed42/mask_unique_map.csv"), dtype=str)
    hard(list(map_df.columns) == ["mask_id", "mask_hash", "canonical_mask_id"]
         and len(map_df) == 196, "Frozen unique mask map invalid")
    recorded = {row.mask_id: (row.mask_hash, row.canonical_mask_id)
                for row in map_df.itertuples(index=False)}
    hard(len(recorded) == 196, "Frozen mapping mask IDs not unique")
    unique = OrderedDict()
    phys_count = {}
    all_ids = set()
    for item in all_masks:
        mid = str(item["id"])
        hard(mid not in all_ids, "Duplicate battery mask ID")
        all_ids.add(mid)
        off = list(map(int, item["E_off"]))
        hard(len(off) == len(set(off)) and all(1 <= v <= 32 for v in off),
             f"Battery invalid electrodes: {mid}")
        m = physical_mask(inj, mpat, off)
        inject_ok = (~np.any(inj[np.asarray(off) - 1, :] != 0, axis=0)
                     if len(off) else np.ones(76, bool))
        hard(int(m.sum()) == int(item["N_valid"]) and
             int(inject_ok.sum()) == int(item["N_inj"]),
             f"Battery physics mismatch: {mid}")
        hard(len(off) == int(item["k"]) and
             item["family"] in FAMILIES and
             int(item["k"]) in (0, 2, 4, 6, 8, 10, 12),
             f"Battery family/k mismatch: {mid}")
        digest = hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest()
        phys_count[digest] = phys_count.get(digest, 0) + 1
        if digest not in unique:
            unique[digest] = {"mask_id": mid, "mask_hash": digest,
                              "canonical_mask_id": mid, "family": item["family"],
                              "k": int(item["k"]), "rotation": str(item.get("rotation")),
                              "N_valid": int(item["N_valid"]),
                              "N_inj": int(item["N_inj"]), "mask": m}
        hard(recorded.get(mid) == (digest, unique[digest]["canonical_mask_id"]),
             f"Frozen S06 mask identity mismatch: {mid}")
    hard(len(unique) == 168 and sum(phys_count.values()) == 196,
         "Physical unique mask count mismatch")
    print("ME_BATTERY_IDENTITY_196_168_PASS", flush=True)
    return list(unique.values())


def simulation_battery(arm, model, ids, infos, oncur, inp_hashes):
    print(f"ME_SIM_START_{arm}=200x168", flush=True)
    inputs, truths, manifest = [], [], []
    for sid in ids:
        rel = f"{SIM}/sample_{sid:06d}.mat"
        d = read_mat(rel, ("U", "Uref", "gt"))
        inputs.append(norm(d["U"], d["Uref"]))
        truths.append(label(d["gt"], f"test{sid} gt"))
        digest = sha256(safe_input(rel))
        manifest.append({"sample_id": sid, "sha256": digest})
    x = np.stack(inputs)
    gt = np.stack(truths)
    engine = FastKTC()
    scores = []
    # The S06 batch-first order avoids recomputing FFT ground-truth caches
    # for each of the 168 masks. Each sample/mask pair is evaluated once.
    for start in range(0, len(ids), BATCH):
        end = min(start + BATCH, len(ids))
        truth_cache = [engine.truth_cache(gt[j]) for j in range(start, end)]
        for item in infos:
            mask = (item["mask"] & (~oncur)
                    if arm == "T1" else item["mask"])
            mask_sha = hashlib.sha256(
                np.ascontiguousarray(mask).tobytes()).hexdigest()
            predictions = infer_sim_batch(model, x[start:end], mask)
            for j, pred in enumerate(predictions):
                score = engine.score(pred, truth_cache[j])
                scores.append({"arm": arm, "seed": 42,
                               "sample_id": ids[start + j],
                               "mask_id": item["mask_id"],
                               "canonical_mask_id": item["canonical_mask_id"],
                               "mask_hash": item["mask_hash"],
                               "effective_mask_hash": mask_sha,
                               "family": item["family"], "k": item["k"],
                               "rotation": item["rotation"],
                               "N_valid": item["N_valid"],
                               "N_inj": item["N_inj"],
                               "score_ktc": score})
        print(f"ME_SIM_PROGRESS_{arm}={end}/{len(ids)}", flush=True)
    frame = pd.DataFrame(scores)
    hard(len(frame) == 200 * 168 and frame.sample_id.nunique() == 200,
         "Simulation battery coverage incomplete")
    hard(not frame.duplicated(["sample_id", "canonical_mask_id"]).any(),
         "Duplicate sim scores")
    hard(frame.score_ktc.notna().all(), "Nonfinite simulation scores")
    write_parquet(OUT / f"sim_scores_{arm}.parquet", frame)
    write_csv(OUT / f"sim_test_manifest_{arm}.csv", manifest)
    return frame


def g2_g3a(frame, arm):
    full = frame.loc[frame.k == 0]
    hard(len(full) == 200, f"{arm} full-data coverage wrong")
    mean = float(full.score_ktc.mean())
    rho = float(stats.spearmanr(frame.score_ktc, frame.k).statistic)
    hard(np.isfinite(mean) and np.isfinite(rho), "G2 invalid statistic")
    g2pass = mean >= .70 and rho < 0
    g3rows, raw_p = [], []
    for k in (6, 8, 10):
        wide = (frame.loc[frame.k == k]
                .groupby(["sample_id", "family"]).score_ktc.mean()
                .unstack("family").reindex(columns=FAMILIES))
        hard(wide.shape == (200, 4) and wide.notna().all().all(),
             f"{arm} k={k} incomplete family coverage")
        arr = wide.to_numpy(float)
        stat, p = stats.friedmanchisquare(*(arr[:, i] for i in range(4)))
        hard(np.isfinite(stat) and np.isfinite(p), f"Friedman invalid k={k}")
        g3rows.append({"k": k, "range": float(np.ptp(arr.mean(axis=0))),
                       "friedman_stat": float(stat), "p": float(p),
                       **{f"mean_{fam}": float(arr[:, i].mean())
                          for i, fam in enumerate(FAMILIES)}})
        raw_p.append(float(p))
    adjusted = multipletests(raw_p, method="holm")[1]
    for row, adj in zip(g3rows, adjusted):
        row["p_Holm"] = float(adj)
        row["pass_k"] = bool(adj < .01 and row["range"] >= .02)
    g3pass = sum(r["pass_k"] for r in g3rows) >= 2
    summary = {"arm": arm, "full_data_mean": mean, "spearman_rho": rho,
               "G2_pass": bool(g2pass), "G3a_pass": bool(g3pass)}
    for row in g3rows:
        k = row["k"]
        summary.update({f"k{k}_range": row["range"],
                        f"k{k}_p_Holm": row["p_Holm"],
                        f"k{k}_pass": row["pass_k"]})
    print(f"ME_SIM_GATES_{arm}:G2={g2pass},G3a={g3pass}", flush=True)
    return summary, g3rows


def g3b_descriptive(frame, arm):
    # G3(b) is descriptive only. This matches G3's baseline, A, D models.
    try:
        oed = pd.read_parquet(safe_input(OED))
        require = {"id", "OED_A", "OED_D", "N_valid"}
        hard(require.issubset(oed.columns), "G3b OED columns missing")
        joined = frame.merge(oed[["id", "OED_A", "OED_D"]],
                             left_on="canonical_mask_id", right_on="id",
                             how="left", validate="many_to_one")
        hard(joined[["OED_A", "OED_D"]].notna().all().all() and
             (joined["OED_A"] > 0).all(), "G3b OED join invalid")
        joined["N_valid_z"] = (joined.N_valid - joined.N_valid.mean()) / joined.N_valid.std(ddof=0)
        joined["logA_z"] = (np.log(joined.OED_A) - np.log(joined.OED_A).mean()) / np.log(joined.OED_A).std(ddof=0)
        joined["D_z"] = (joined.OED_D - joined.OED_D.mean()) / joined.OED_D.std(ddof=0)
        results = []
        for name, formula in (("BASE", "score_ktc ~ C(k) + N_valid_z"),
                              ("A", "score_ktc ~ C(k) + N_valid_z + logA_z"),
                              ("D", "score_ktc ~ C(k) + N_valid_z + D_z")):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = smf.mixedlm(formula, joined,
                                  groups=joined.sample_id).fit(reml=False,
                                                                method="lbfgs",
                                                                disp=False)
            results.append({"model": name, "formula": formula,
                            "converged": bool(fit.converged),
                            "llf": float(fit.llf) if np.isfinite(fit.llf) else None,
                            "params": {k: float(v) for k, v in fit.params.items()},
                            "warnings": [str(w.message) for w in caught]})
        status = "COMPLETE" if all(r["converged"] for r in results) else "NONCONVERGED"
        record = {"arm": arm, "status": status, "descriptive_only": True,
                  "models": results}
    except Exception as exc:
        # MixedLM is not an eligibility gate: preserve failure details.
        record = {"arm": arm, "status": "NOT_AVAILABLE",
                  "descriptive_only": True,
                  "error": f"{type(exc).__name__}: {exc}"}
    write_json(OUT / f"g3b_descriptive_{arm}.json", record)
    return record


def classical_l1(csv_path):
    df = pd.read_csv(csv_path)
    name = {c.lower().strip(): c for c in df.columns}
    levels = next((name[k] for k in ("level", "loss_level", "l",
                                      "level_id", "electrode_loss_level") if k in name), None)
    hard(levels is not None, "g4_scores.csv missing level column")
    level_num = pd.to_numeric(df[levels].astype(str).str.replace(
        r"^[Ll]", "", regex=True), errors="coerce")
    l1 = df.loc[level_num == 1]
    hard(len(l1) > 0, "g4_scores.csv has no L1 rows")
    # The G4 scores file can store wide classical_score or long method/score.
    wide_col = next((name[k] for k in ("classical_score", "score_classical",
                                        "classical_ktc", "classical") if k in name), None)
    if wide_col:
        vals = pd.to_numeric(l1[wide_col], errors="coerce").dropna()
    else:
        kind = next((name[k] for k in ("method", "model", "arm", "system",
                                         "algorithm", "method_name", "source") if k in name), None)
        score_col = next((name[k] for k in ("score", "score_ktc",
                                              "official_ktc_score", "ktc_score") if k in name), None)
        hard(kind is not None and score_col is not None,
             f"Cannot identify classical values in g4_scores.csv columns={list(df.columns)}")
        subset = l1[l1[kind].astype(str).str.lower().str.contains("classical")]
        vals = pd.to_numeric(subset[score_col], errors="coerce").dropna()
    hard(len(vals) >= 4 and np.isfinite(vals).all(), "Classical L1 scores unavailable")
    mean = float(vals.mean())
    hard(abs(mean - CLASSICAL_EXPECTED) <= 1e-7,
         f"Classical L1 mean unexpected: {mean}")
    return mean






def r1_parameters(z_all, p, used):
    other = [q for q in range(1, 5) if q != p]
    stacked = np.stack([z_all[q][used] for q in other])
    a, b = float(stacked.mean()), float(stacked.std(ddof=0))
    hard(np.isfinite([a, b]).all() and b > 1e-12,
         "LOO R1 scale is degenerate")
    return a, b








def make_p4_figure(truth, images, centers):
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    cases = [("P4 ground truth", truth)] + [
        (f"{arm}-{variant}" + (" (unavailable)" if (arm, variant) not in images else ""),
         images.get((arm, variant))) for arm in ARMS for variant in VARIANTS]
    cmap = ListedColormap(["#efefef", "#d95f02", "#1b9e77"])
    for ax, (title, img) in zip(axes.flat, cases):
        if img is not None:
            ax.imshow(img, cmap=cmap, vmin=-.5, vmax=2.5,
                      extent=(-RADIUS, RADIUS, -RADIUS, RADIUS),
                      origin="upper", interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), RADIUS, fill=False, color="black"))
        ax.scatter(centers[:, 0], centers[:, 1], s=8, color="black")
        hubs = np.asarray(sorted(HUBS)) - 1
        ax.scatter(centers[hubs, 0], centers[hubs, 1], s=34,
                   c="yellow", edgecolors="black", linewidths=.6)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.suptitle("P4 L1: preregistered D2 configurations")
    fig.tight_layout()
    save_fig(fig, OUT / "fig_p4.png")




def markdown_table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "| " + " | ".join(["---"] * len(headers)) + " |\n" +
            "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows))


def fmt(x):
    return "NA" if x is None or pd.isna(x) else f"{float(x):.5f}"




# Phase M fixed evaluation. All functions above are adapted directly from D2.
M_PREREG_SHA = "5920e891c02ada73ad2536df3190cf53fa8b3292e2812edd9c2bf7dedbcca950"
M_LIBRARY_SHA = "7b030819cd2630fcc7cb0ca730cb9cd3f93221e284dc4f36e89ad96874a61f87"
M_T1_SHA = "b856cf509513e07777155c4e1b2e55437dcfc044e2fc3ca0f9ed95746d6ec5fd"
D2_PROVENANCE_SHA = "182406a21c40cfdb3bcf89744db0d2f574b0151861b7c93a1e9b8eaae1f03f64"
M_SIMPLICITY = {"B0": 0, "T1": 1, "M2": 2, "M1": 3, "M3": 4}
M_ARMS = ("B0", "T1", "M1", "M2", "M3")
M_VAL_FROZEN = {"B0": 0.7098539306264502, "T1": 0.7023856343433417}
M_DEV_THRESHOLD = 0.6964901


def m_frozen_inputs_preflight(hashes):
    extra = {
        "06_prereg/M_PREREG_V1.md": M_PREREG_SHA,
        "04_runs/EAG_M0b_contact_phys/library_phys.npz": M_LIBRARY_SHA,
        "04_runs/EAG_D2_T1_seed42/best.pt": M_T1_SHA,
        "04_runs/EAG_D2_eval/provenance.json": D2_PROVENANCE_SHA,
    }
    for rel, expected in extra.items():
        path = safe_input(rel)
        hard(path.is_file() and sha256(path) == expected,
             f"Phase M frozen input SHA mismatch: {rel}")
        hashes[rel] = expected
    d2 = json.loads(safe_input("04_runs/EAG_D2_eval/provenance.json")
                    .read_text(encoding="utf-8"))
    hard(d2.get("status") == "COMPLETE" and
         d2.get("sealed_test_performed") is False,
         "D2 provenance incomplete or sealed test performed")
    for name in ("dev_scores.csv", "sim_gates.csv", "sim_scores_T1.parquet"):
        rel = "04_runs/EAG_D2_eval/" + name
        actual = sha256(safe_input(rel))
        hard(actual == d2.get("output_sha256", {}).get(name),
             f"D2 output SHA mismatch: {name}")
        hashes[rel] = actual
    # D2 script itself must still be exactly the final source audited by D2.
    script_rel = d2.get("script", "03_scripts/12b_d2_evaluate.py")
    hard(script_rel == "03_scripts/12b_d2_evaluate.py", "D2 script path mismatch")
    hard(sha256(safe_input(script_rel)) == d2["script_sha256"],
         "Frozen D2 source changed")
    hashes[script_rel] = d2["script_sha256"]
    t1 = json.loads(safe_input("04_runs/EAG_D2_T1_seed42/status.json")
                    .read_text(encoding="utf-8"))
    hard(t1.get("status") == "D2T_HARD_PASS" and t1.get("arm") == "T1" and
         int(t1.get("epochs_completed", -1)) == 150 and
         t1.get("best_checkpoint_sha256") == M_T1_SHA,
         "Frozen T1 training status mismatch")
    # Verify original T1 train source and the source fingerprint recorded in the manifest.
    manifest = json.loads(safe_input("04_runs/EAG_D2_T1_seed42/manifest.json")
                          .read_text(encoding="utf-8"))
    hard(manifest.get("arm") == "T1" and
         manifest.get("prereg_sha256") == PREREG_SHA,
         "Frozen T1 training manifest mismatch")
    hard(sha256(safe_input("03_scripts/12_d2_train_arm.py")) ==
         manifest.get("script_sha256"), "Frozen T1 source SHA mismatch")
    for filename in ("status.json", "manifest.json", "history.csv"):
        path = f"04_runs/EAG_D2_T1_seed42/{filename}"
        hashes[path] = sha256(safe_input(path))
    print("ME_FROZEN_INPUT_SHA256_PASS", flush=True)
    return d2


def m_eligible_checkpoint_inputs(hashes, oncur_sha):
    selected = {}
    statuses = {}
    for arm in ("M1", "M2", "M3"):
        directory = f"04_runs/EAG_M_{arm}_seed42"
        run = safe_input(directory)
        status_path = run / "status.json"
        manifest_path = run / "manifest.json"
        best_path = run / "best.pt"
        last_path = run / "last.pt"
        history_path = run / "history.csv"
        if not all(p.is_file() for p in (status_path, manifest_path, best_path,
                                         last_path, history_path)):
            statuses[arm] = {"status": "MISSING_OR_INCOMPLETE", "val_best": None}
            print(f"ME_ARM_{arm}=MISSING_OR_INCOMPLETE", flush=True)
            continue
        s = json.loads(status_path.read_text(encoding="utf-8"))
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        hard(s.get("arm") == arm and m.get("arm") == arm and
             s.get("status") == "MT_HARD_PASS" and
             int(s.get("epochs_completed", -1)) == 150,
             f"{arm}: completed training metadata inconsistent")
        hard(m.get("prereg_sha256") == M_PREREG_SHA and
             m.get("physical_library_sha256") == M_LIBRARY_SHA and
             m.get("oncur_sha256") == oncur_sha and
             s.get("oncur_sha256") == oncur_sha,
             f"{arm}: input or protocol metadata mismatch")
        hard(m.get("rng_seeds", {}).get("B0_mask_noise") == 42 and
             m.get("rng_seeds", {}).get("loader") == 42 and
             int(m.get("epochs", -1)) == 150 and
             int(m.get("batch_size", -1)) == 32,
             f"{arm}: training recipe metadata mismatch")
        hard(sha256(safe_input("03_scripts/15_m_train_arm.py")) ==
             m.get("script_sha256"), f"{arm}: training script SHA mismatch")
        hard(sha256(best_path) == s.get("best_checkpoint_sha256") and
             sha256(last_path) == s.get("last_checkpoint_sha256"),
             f"{arm}: checkpoint SHA mismatch")
        with torch.no_grad():
            cp = torch.load(best_path, map_location="cpu", weights_only=False)
        val = float(s["best_val_mean_ktc"])
        hard(math.isfinite(val) and cp.get("arm") == arm and
             int(cp["best_epoch"]) == int(s["best_epoch"]) and
             int(cp["epoch"]) == int(s["best_epoch"]) and
             cp.get("script_sha256") == m.get("script_sha256") and
             abs(float(cp["best_score"]) - val) < 1e-12,
             f"{arm}: checkpoint content inconsistent")
        del cp
        h = pd.read_csv(history_path)
        hard(len(h) == 150 and
             np.array_equal(h.epoch.to_numpy(int), np.arange(1, 151)) and
             np.isfinite(h[["train_loss", "val_mean_ktc"]].to_numpy(float)).all() and
             abs(float(h.val_mean_ktc.max()) - val) < 1e-12,
             f"{arm}: history inconsistent")
        for name, fpath in (("status.json", status_path),
                            ("manifest.json", manifest_path),
                            ("best.pt", best_path),
                            ("last.pt", last_path),
                            ("history.csv", history_path)):
            hashes[f"{directory}/{name}"] = sha256(fpath)
        statuses[arm] = {"status": "COMPLETE", "val_best": val,
                         "best_epoch": int(s["best_epoch"]),
                         "history_wall_s": float(h.epoch_s.sum())}
        selected[arm] = str(best_path)
        print(f"ME_ARM_{arm}=COMPLETE,val={val:.8f}", flush=True)
    return selected, statuses


def m_b0_t1_frozen_sim(ids, infos, hashes):
    # No new B0 or T1 inference: evaluate summaries of frozen predictions only.
    frozen = pd.read_csv(safe_input("04_runs/EAG_D2_eval/sim_gates.csv"))
    hard({"B0", "T1"}.issubset(set(frozen.arm)),
         "Frozen D2 B0/T1 gates missing")
    rows = {}
    matched = {}
    for arm, rel in (("B0", BASE_UNIQUE),
                     ("T1", "04_runs/EAG_D2_eval/sim_scores_T1.parquet")):
        frame = pd.read_parquet(safe_input(rel))
        hard("sample_id" in frame.columns and
             "score_ktc" in frame.columns and
             "mask_id" in frame.columns,
             f"{arm}: frozen simulation score columns invalid")
        frame = frame[frame.sample_id.astype(int).isin(set(ids))].copy()
        allowed_ids = {str(v["mask_id"]) for v in infos}
        frame["mask_id"] = frame["mask_id"].astype(str)
        frame = frame[frame.mask_id.isin(allowed_ids)].copy()
        hard(len(frame) == 200 * 168 and
             not frame.duplicated(["sample_id", "mask_id"]).any() and
             set(frame.sample_id.astype(int)) == set(ids) and
             set(frame.mask_id) == allowed_ids,
             f"{arm}: frozen matched-200 score coverage mismatch")
        hard(np.isfinite(frame.score_ktc.to_numpy(float)).all(),
             f"{arm}: frozen scores not finite")
        if "k" not in frame.columns or "family" not in frame.columns:
            meta = pd.DataFrame([{"mask_id": str(v["mask_id"]), "k": v["k"],
                                  "family": v["family"]} for v in infos])
            frame = frame.merge(meta, on="mask_id", how="left",
                                validate="many_to_one")
        hard(frame[["k", "family"]].notna().all().all(),
             f"{arm}: matched mask metadata unavailable")
        stats_row, _ = g2_g3a(frame, arm)
        row = frozen.loc[frozen.arm.eq(arm)]
        hard(len(row) == 1, f"{arm}: frozen simulation gate row missing")
        record = row.iloc[0].to_dict()
        for key in ("G2_pass", "G3a_pass"):
            record[key] = str(record[key]).lower() in ("true", "1")
        hard(record["G2_pass"] and record["G3a_pass"],
             f"{arm}: previously frozen simulation gate failed")
        hard(abs(float(record["val_best"]) - M_VAL_FROZEN[arm]) < 1e-10,
             f"{arm}: frozen validation best changed")
        if arm == "T1":
            for key in ("full_data_mean", "spearman_rho", "k6_range",
                        "k8_range", "k10_range"):
                hard(abs(float(record[key]) - stats_row[key]) <= 1e-9,
                     f"T1 matched-200 sim statistic differs from D2: {key}")
        rows[arm] = record
        matched[arm] = stats_row
        print(f"ME_FROZEN_SIM_{arm}_200x168_PASS", flush=True)
    write_json(OUT / "frozen_sim_matched_200.json", matched)
    return rows, matched


def m_corrected_signals(originals, z_all, mu, sigma, oncur):
    prepared = {}
    for arm in M_ARMS:
        used = ~oncur if arm == "T1" else np.ones(N, dtype=bool)
        for phantom in range(1, 5):
            a, b = r1_parameters(z_all, phantom, used)
            transformed = mu + sigma * np.clip((z_all[phantom] - a) / b, -8, 8)
            hard(np.isfinite(transformed).all(), "R1 nonfinite signal")
            prepared[(arm, phantom)] = transformed
    return prepared


def m_predict(model, corrected, mask):
    effective = np.asarray(mask, dtype=bool)
    hard(effective.shape == (N,), "Effective mask invalid")
    if not effective.any():
        # Registered explicit zero-measurement rule (M121).
        return np.zeros((256, 256), dtype=np.uint8)
    return infer32(model, corrected, effective)


def m_dev_level_identity(model, arm, signals, truths, masks, oncur, expected, engine):
    rows, p4 = [], None
    used = ~oncur if arm == "T1" else np.ones(N, dtype=bool)
    for phantom in range(1, 5):
        cache = engine.truth_cache(truths[phantom])
        for level in range(1, 8):
            pred = m_predict(model, signals[(arm, phantom)], masks[level] & used)
            score = engine.score(pred, cache)
            fp1, fp2 = fp_areas(truths[phantom], pred)
            if arm in ("B0", "T1"):
                target = expected[(arm, phantom, level)]
                hard(abs(score - target) <= 1e-9,
                     f"{arm} R1 identity mismatch P{phantom} L{level}: {score} vs {target}")
            rows.append({"arm": arm, "variant": "R1", "phantom": phantom,
                         "level": level, "official_ktc_score": score,
                         "fp_class1_area_px": fp1,
                         "fp_class2_area_px": fp2})
            if phantom == 4 and level == 1:
                p4 = pred.copy()
        print(f"ME_DEV_LEVELS_{arm}_P{phantom}=7/7", flush=True)
    if arm in ("B0", "T1"):
        print(f"ME_STAGE0_{arm}_R1_IDENTITY_28_OF_28_PASS", flush=True)
    return rows, p4


def m_arbitrary_masks(model, arm, signals, truths, infos, oncur, engine):
    rows = []
    used = ~oncur if arm == "T1" else np.ones(N, dtype=bool)
    for phantom in range(1, 5):
        cache = engine.truth_cache(truths[phantom])
        for item in infos:
            mask = item["mask"] & used
            pred = m_predict(model, signals[(arm, phantom)], mask)
            score = engine.score(pred, cache)
            rows.append({"arm": arm, "phantom": phantom,
                         "mask_id": item["canonical_mask_id"],
                         "family": item["family"],
                         "k": int(item["k"]),
                         "N_valid": int(item["N_valid"]),
                         "score": score})
        print(f"ME_DEV_MASKS_{arm}_P{phantom}={len(infos)}/{len(infos)}", flush=True)
    hard(len(rows) == 4 * 168, f"{arm}: incomplete arbitrary-mask scores")
    return rows


def m_dev_masks_plot(mask_frame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (title, families) in zip(axes,
                                    (("Seen families C/R", ["C", "R"]),
                                     ("Unseen families D/P", ["D", "P"]))):
        for arm in M_ARMS:
            df = mask_frame[(mask_frame.arm == arm) &
                            mask_frame.family.isin(families)]
            if df.empty:
                continue
            means = df.groupby("k").score.mean().sort_index()
            ax.plot(means.index, means.values, marker="o", label=arm)
        ax.set(title=title, xlabel="Failed electrodes k", ylabel="Mean official KTC")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Development arbitrary masks: mean by k and mask family")
    fig.tight_layout()
    save_fig(fig, OUT / "fig_dev_masks.png")


def m_decide(gates, train_states, levels, masks):
    gate_by_arm = {v["arm"]: v for v in gates}
    level_frame = pd.DataFrame(levels)
    masks_frame = pd.DataFrame(masks)
    rows = []
    for arm in M_ARMS:
        arm_levels = level_frame[level_frame.arm == arm]
        arm_masks = masks_frame[masks_frame.arm == arm]
        val = (M_VAL_FROZEN[arm] if arm in M_VAL_FROZEN
               else train_states.get(arm, {}).get("val_best"))
        g = gate_by_arm.get(arm)
        if g is None or val is None or len(arm_levels) != 28 or len(arm_masks) != 672:
            rows.append({"arm": arm, "available": False, "eligible": False,
                         "val_best": val, "l1_mean": None,
                         "mean28": None, "dev_masks_mean": None})
            continue
        l1 = arm_levels[arm_levels.level == 1]
        hard(len(l1) == 4, f"{arm} dev L1 sample count invalid")
        l1_mean = float(l1.official_ktc_score.mean())
        mean28 = float(arm_levels.official_ktc_score.mean())
        overall = float(arm_masks.score.mean())
        hard(math.isfinite(l1_mean) and math.isfinite(mean28) and
             math.isfinite(overall), f"{arm} nonfinite dev metric")
        eligible = bool(float(val) >= .65 and
                        g["G2_pass"] and g["G3a_pass"] and
                        l1_mean >= M_DEV_THRESHOLD)
        rows.append({"arm": arm, "available": True, "eligible": eligible,
                     "val_best": float(val), "G2_pass": bool(g["G2_pass"]),
                     "G3a_pass": bool(g["G3a_pass"]),
                     "dev_l1_pass": l1_mean >= M_DEV_THRESHOLD,
                     "l1_mean": l1_mean, "mean28": mean28,
                     "dev_masks_mean": overall})
    qualified = sorted((r for r in rows if r["eligible"]),
                       key=lambda r: -r["dev_masks_mean"])
    selected = None
    reason = "No eligible arm"
    if qualified:
        selected = qualified[0]
        reason = "Highest arbitrary-mask overall mean"
        if len(qualified) > 1:
            gap = qualified[0]["dev_masks_mean"] - qualified[1]["dev_masks_mean"]
            if gap <= .01:
                selected = min(qualified[:2], key=lambda r: M_SIMPLICITY[r["arm"]])
                reason = "Top two within 0.01: preregistered simplicity rule"
    decision = {"status": "RECIPE_FIXED" if selected else "NO_ELIGIBLE_RECIPE",
                "candidate": selected["arm"] if selected else None,
                "threshold": M_DEV_THRESHOLD,
                "tie_threshold": .01,
                "simplicity_order": ["B0", "T1", "M2", "M1", "M3"],
                "ranked_qualified": qualified,
                "arms": rows, "selection_reason": reason,
                "sealed_test_performed": False,
                "director_approval_required": True}
    write_json(OUT / "decision.json", decision)
    print(f"ME_OUTCOME_{decision['status']}", flush=True)
    print(f"ME_RECIPE={decision['candidate']}", flush=True)
    return decision


def m_report(train_states, gate_rows, matched_stats, levels, masks, decision):
    lf, mf = pd.DataFrame(levels), pd.DataFrame(masks)
    gs = {g["arm"]: g for g in gate_rows}
    def render(headers, data):
        return markdown_table(headers, data)
    def f(value):
        return "NA" if value is None or pd.isna(value) else f"{float(value):.6f}"
    lines = ["# Phase M: Contact-drift augmentation and mask curriculum", "",
             "## 1. Identity, scope, and safeguards", "",
             "Preregistration: M_PREREG_V1, SHA256 `" + M_PREREG_SHA + "`.",
             "B0/T1 Stage-0 R1 identity checks: 28/28 scores each, tolerance 1e-9.",
             "SIM_KTC32_V1 only. Sealed EvaluationData and SIM_KTC32_V2 not used.",
             "No retraining of B0/T1, Block C, or D2 results.", "",
             "## 2. Training", ""]
    train_table = []
    for arm in M_ARMS:
        s = train_states.get(arm, {})
        train_table.append([arm, s.get("status", "FROZEN"),
                            s.get("best_epoch", "FROZEN"),
                            f(M_VAL_FROZEN[arm]) if arm in M_VAL_FROZEN
                            else f(s.get("val_best"))])
    lines += [render(["Arm", "Status", "Best epoch", "Validation KTC"], train_table),
              "", "## 3. Simulation: frozen matched first-200 test IDs", ""]
    gates_table = []
    for arm in M_ARMS:
        g = gs.get(arm)
        if g is None:
            gates_table.append([arm, "NA", "NA", "NA", "NA"])
        else:
            gates_table.append([arm, f(g.get("full_data_mean")),
                                f(g.get("spearman_rho")),
                                str(g.get("G2_pass")), str(g.get("G3a_pass"))])
    lines += [render(["Arm", "Full-data KTC", "Spearman rho", "G2", "G3(a')"], gates_table),
              "", "B0 and T1 G2/G3(a') eligibility flags are read from frozen D2 gates.",
              "B0 matched-first-200 descriptive values and T1 matched-first-200 values are",
              "recorded separately in `frozen_sim_matched_200.json`.",
              "G3(b) for new arms is descriptive only.",
              "", "## 4. Development KTC-level scores (R1 LOO)", "",
              "The preregistered L1 threshold is 0.6964901.", ""]
    level_table=[]
    for arm in M_ARMS:
        df=lf[lf.arm == arm]
        if len(df) != 28:
            level_table.append([arm, "NA", "NA", "NA", "NA", "NA", "NA", "NA"])
            continue
        one=df[df.level == 1].set_index("phantom")
        level_table.append([arm, *(f(one.loc[p, "official_ktc_score"]) for p in (1,2,3,4)),
                            f(one.official_ktc_score.mean()),
                            f(df.official_ktc_score.mean()),
                            str(int(one.loc[4,"fp_class2_area_px"]))])
    lines += [render(["Arm", "P1 L1", "P2 L1", "P3 L1", "P4 L1", "L1 mean",
                      "28-image mean", "P4 FP2 px"], level_table),
              "", "## 5. Development arbitrary-mask scores: 168 unique masks", ""]
    arbitrary_table=[]
    for arm in M_ARMS:
        df=mf[mf.arm == arm]
        if len(df) != 672:
            arbitrary_table.append([arm, "NA", "NA", "NA"])
        else:
            seen=df[df.family.isin(("C","R"))].score.mean()
            unseen=df[df.family.isin(("D","P"))].score.mean()
            arbitrary_table.append([arm, f(df.score.mean()), f(seen), f(unseen)])
    lines += [render(["Arm", "Overall mean", "Seen C/R mean", "Unseen D/P mean"],
                     arbitrary_table), ""]
    for k in (0,2,4,6,8,10,12):
        subset=mf[mf.k == k]
        if subset.empty: continue
        by_k=[[arm, f(subset[subset.arm==arm].score.mean())
               if not subset[subset.arm==arm].empty else "NA"] for arm in M_ARMS]
        lines += [f"### k = {k}", "", render(["Arm", "Mean KTC"],by_k), ""]
    lines += ["![Development arbitrary-mask scores](../04_runs/EAG_M_eval/fig_dev_masks.png)", "",
              "## 6. P4 robustness and FP areas", ""]
    p4_rows=[]
    for arm in M_ARMS:
        df=lf[(lf.arm == arm)&(lf.phantom==4)&(lf.level==1)]
        if len(df)==1:
            row=df.iloc[0]
            p4_rows.append([arm,f(row.official_ktc_score),
                            str(int(row.fp_class1_area_px)),
                            str(int(row.fp_class2_area_px))])
        else: p4_rows.append([arm,"NA","NA","NA"])
    lines += [render(["Arm", "P4 L1 KTC", "FP class 1 px", "FP class 2 px"],p4_rows),
              "", "## 7. Fixed decision", "",
              "Eligibility: validation >=0.65, G2 and G3(a') PASS, dev L1 >=0.6964901.",
              "Select the highest dev arbitrary-mask mean among qualified arms.",
              "If the top two means differ by <=0.01, select the simpler arm:",
              "B0 < T1 < M2 < M1 < M3.", ""]
    final_table=[]
    for row in decision["arms"]:
        final_table.append([row["arm"],str(row["eligible"]),
                            f(row.get("l1_mean")),f(row.get("dev_masks_mean"))])
    lines += [render(["Arm", "Eligible", "L1 mean", "Mask mean"],final_table),
              "", f"Selection: **{decision['candidate']}**",
              f"Reason: {decision['selection_reason']}",
              f"Status: {decision['status']}", "",
              "## 8. Limitations", "",
              "Four dev phantoms have been used in earlier development; n = 4.",
              "No inferential generalization claim is supported by these measurements.",
              "M0b library was used exactly as locked, including its reported 6.78%",
              "amplitude deviation from the original 5% target. No rescaling occurred.",
              "", "Dev phantoms are developmental; sealed test not performed; Director decides.", ""]
    return "\n".join(lines)


def main():
    started, t0 = now(), time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    hashes = preflight()
    m_frozen_inputs_preflight(hashes)
    classical = classical_l1(safe_input(f"{G4}/g4_scores.csv"))
    print(f"ME_CLASSICAL_L1_VERIFIED={classical:.12g}", flush=True)
    hard(abs((classical - .05) - M_DEV_THRESHOLD) < 1e-7,
         "M preregistered dev threshold inconsistent")
    if args.preflight:
        print("ME_PREFLIGHT_READY", flush=True)
        print("NO_FILES_MODIFIED", flush=True)
        return
    hard(torch.cuda.is_available(), "CUDA unavailable")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=False)
    status, error = "HARD_STOP", None
    result = {}
    try:
        ktc_preflight()
        inj, mpat, originals, truths = load_real()
        oncur = oncurrent(inj, mpat)
        oncur_sha = hashlib.sha256(np.ascontiguousarray(oncur).tobytes()).hexdigest()
        fixed_masks = dev_masks(inj, mpat)
        frozen_truth = load_frozen_predictions()
        for phantom in range(1, 5):
            hard(np.array_equal(truths[phantom],
                                frozen_truth[f"phantom{phantom}_truth"]),
                 f"Real phantom P{phantom} truth mismatch")
        info = battery_info(inj, mpat)
        m121 = [item for item in info if item["mask_id"] == "M121"]
        hard(len(m121) == 1 and m121[0]["N_valid"] == 0 and
             not m121[0]["mask"].any(), "Registered M121 mask identity mismatch")
        split = split_ids()
        test_ids = sim_test_ids(split)
        matrix, mu, sigma, _ = simulation_train(split["train"])
        del matrix
        z_all = {p: (originals[p] - mu) / sigma for p in range(1, 5)}
        hard(all(np.isfinite(a).all() for a in z_all.values()),
             "Nonfinite real R1 source signal")
        corrected = m_corrected_signals(originals, z_all, mu, sigma, oncur)
        d2_scores = pd.read_csv(safe_input("04_runs/EAG_D2_eval/dev_scores.csv"))
        expected = {}
        for arm in ("B0", "T1"):
            rows = d2_scores[d2_scores.arm.eq(arm) & d2_scores.variant.eq("R1")]
            hard(len(rows) == 28, f"Frozen D2 {arm} R1 row count mismatch")
            for r in rows.itertuples(index=False):
                key = (arm, int(r.phantom), int(r.level))
                hard(key not in expected, "Duplicate frozen R1 dev key")
                expected[key] = float(r.official_ktc_score)
        engine = FastKTC()
        # HARD Stage 0, before M checkpoint inference or any new-arm metrics.
        models = {}
        level_rows = []
        p4images = {}
        for arm, rel in (("B0", f"{B0RUN}/best.pt"),
                         ("T1", "04_runs/EAG_D2_T1_seed42/best.pt")):
            models[arm] = load_model(rel, arm)
            rows, p4 = m_dev_level_identity(models[arm], arm, corrected,
                                             truths, fixed_masks, oncur,
                                             expected, engine)
            level_rows.extend(rows)
            p4images[(arm, "R1")] = p4
        print("ME_STAGE0_B0_T1_R1_56_OF_56_PASS", flush=True)
        selected, train_states = m_eligible_checkpoint_inputs(hashes, oncur_sha)
        frozen_gates, matched = m_b0_t1_frozen_sim(test_ids, info, hashes)
        gate_rows = [frozen_gates[arm] for arm in ("B0", "T1")]
        for arm in ("M1", "M2", "M3"):
            if arm not in selected:
                continue
            model = load_model(selected[arm], arm)
            models[arm] = model
            scores = simulation_battery(arm, model, test_ids, info, oncur, hashes)
            gates, g3rows = g2_g3a(scores, arm)
            gates.update({"val_best": train_states[arm]["val_best"],
                          "status": "COMPLETE"})
            gate_rows.append(gates)
            write_csv(OUT / f"g3a_{arm}.csv", g3rows)
            g3b_descriptive(scores, arm)
            del scores
            print(f"ME_SIM_GATES_{arm}=G2:{gates['G2_pass']},G3a:{gates['G3a_pass']}",
                  flush=True)
        write_csv(OUT / "sim_gates.csv", gate_rows)
        for arm in ("M1", "M2", "M3"):
            if arm in models:
                rows, p4 = m_dev_level_identity(models[arm], arm, corrected,
                                                 truths, fixed_masks, oncur,
                                                 expected, engine)
                level_rows.extend(rows)
                p4images[(arm, "R1")] = p4
        write_csv(OUT / "dev_levels_scores.csv", level_rows)
        hard(len(level_rows) == 28 * len(models), "Dev level coverage mismatch")
        print("ME_DEV_LEVELS_COMPLETE", flush=True)
        arbitrary_rows = []
        for arm in M_ARMS:
            if arm not in models:
                continue
            arbitrary_rows.extend(m_arbitrary_masks(models[arm], arm,
                                                     corrected, truths,
                                                     info, oncur, engine))
        hard(len(arbitrary_rows) == 4 * 168 * len(models),
             "Arbitrary mask coverage mismatch")
        write_csv(OUT / "dev_masks_scores.csv", arbitrary_rows)
        m_dev_masks_plot(pd.DataFrame(arbitrary_rows))
        make_p4_figure(truths[4], p4images, geometry())
        print("ME_DEV_MASKS_COMPLETE", flush=True)
        decision = m_decide(gate_rows, train_states, level_rows, arbitrary_rows)
        report = m_report(train_states, gate_rows, matched,
                          level_rows, arbitrary_rows, decision)
        atomic_text(REPORT, report)
        result = {"status": "COMPLETE", "recipe": decision["candidate"],
                  "decision_status": decision["status"],
                  "stage0_identity": {"B0_R1": 28, "T1_R1": 28},
                  "dev_level_rows": len(level_rows),
                  "dev_arbitrary_mask_rows": len(arbitrary_rows),
                  "sim_samples": 200, "unique_masks": len(info),
                  "no_training": True, "no_sealed_test": True}
        write_json(OUT / "m_result.json", result)
        status = "COMPLETE"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"ME_HARD_STOP={error}", flush=True)
        raise
    finally:
        hashes_out = {p.name: sha256(p) for p in OUT.iterdir()
                      if p.is_file() and p.name != "provenance.json"}
        write_json(OUT / "provenance.json", {
            "status": status, "error": error,
            "prereg_sha256": M_PREREG_SHA,
            "script": SCRIPT, "script_sha256": sha256(__file__),
            "input_sha256": hashes,
            "output_sha256": hashes_out,
            "report": "05_reports/M_COMPONENTS.md",
            "report_sha256": sha256(REPORT) if REPORT.is_file() else None,
            "summary": result,
            "model_frozen_during_evaluation": True,
            "sealed_test_performed": False,
            "start_utc": started, "end_utc": now(),
            "wall_seconds": time.perf_counter()-t0,
        })
    print(f"ME_REPORT_SHA256={sha256(REPORT)}", flush=True)
    print(f"ME_PROVENANCE_SHA256={sha256(OUT/'provenance.json')}", flush=True)
    print("ME_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
