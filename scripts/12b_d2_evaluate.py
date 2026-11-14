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
SCRIPT = "03_scripts/12b_d2_evaluate.py"
OUT = ROOT / "04_runs/EAG_D2_eval"
REPORT = ROOT / "05_reports/D2_REPAIR.md"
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
ARMS = ("B0", "T1", "T2", "T3")
VARIANTS = ("R0", "R1")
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
    print("D2E_PREFLIGHT_SHA256_PASS", flush=True)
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
    print("D2E_KTC_EQUIVALENCE_PASS", flush=True)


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
            print(f"D2E_SIM_TRAIN={i+1}/4800", flush=True)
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
    print("D2E_SIM_200_TEST_IDS_FROZEN_S08_PASS", flush=True)
    return ids


def amplitude_report(matrix, strata, signals):
    norms = np.linalg.norm(matrix, axis=1)
    rows = []
    for p in range(1, 5):
        real = float(np.linalg.norm(signals[p]))
        if not np.isfinite(real):
            hard(False, "Nonfinite real input norm")
        # Percentile is empirical fraction of simulation train below/equal.
        rows.append({"phantom": p, "real_norm": real,
                     "sim_percentile": float(100 * np.mean(norms <= real)),
                     "stratum": "all", "sim_n": len(norms)})
        for count in sorted({item[0] for item in strata}):
            chosen = np.array([v[0] == count for v in strata], bool)
            rows.append({"phantom": p, "real_norm": real,
                         "sim_percentile": float(100 * np.mean(norms[chosen] <= real))
                         if np.any(chosen) else np.nan,
                         "stratum": f"objects_{count}", "sim_n": int(chosen.sum())})
        for has2 in (False, True):
            chosen = np.array([v[1] == has2 for v in strata], bool)
            rows.append({"phantom": p, "real_norm": real,
                         "sim_percentile": float(100 * np.mean(norms[chosen] <= real))
                         if np.any(chosen) else np.nan,
                         "stratum": f"class2_{int(has2)}", "sim_n": int(chosen.sum())})
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(norms, bins=60, alpha=.7, label="SIM train (4800)")
    for p in range(1, 5):
        ax.axvline(float(np.linalg.norm(signals[p])), ls="--", lw=1.3,
                   label=f"P{p} real")
    ax.set(xlabel="Full-data normalized voltage L2 norm", ylabel="Count",
           title="D2a: simulation and real input amplitude")
    ax.legend()
    ax.grid(alpha=.2)
    save_fig(fig, OUT / "fig_amp.png")
    write_csv(OUT / "amplitude.csv", rows)
    print("D2E_AMPLITUDE_COMPLETE", flush=True)
    return rows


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
    print("D2E_BATTERY_IDENTITY_196_168_PASS", flush=True)
    return list(unique.values())


def simulation_battery(arm, model, ids, infos, oncur, inp_hashes):
    print(f"D2E_SIM_START_{arm}=200x168", flush=True)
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
                    if arm in ("T1", "T3") else item["mask"])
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
        print(f"D2E_SIM_PROGRESS_{arm}={end}/{len(ids)}", flush=True)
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
    print(f"D2E_SIM_GATES_{arm}:G2={g2pass},G3a={g3pass}", flush=True)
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


def b0_sim_gates():
    prov = json.loads(safe_input("04_runs/EAG_S06_eval_seed42/provenance.json").read_text("utf-8"))
    g2 = prov.get("g2", {})
    hard(g2.get("pass_seed42") is True,
         "B0 frozen G2 not PASS")
    full_mean = float(g2["mean"])
    rho = float(g2["rho"])
    hard(full_mean >= .70 and rho < 0, "B0 frozen G2 numbers invalid")
    g3a = pd.read_csv(safe_input(BASE_G3A))
    hard(set(g3a.k.astype(int)) == {6, 8, 10}, "Frozen G3a k values invalid")
    hard(int(g3a.pass_k.astype(str).str.lower().isin(["true", "1"]).sum()) >= 2,
         "B0 frozen G3a not PASS")
    row = {"arm": "B0", "val_best": BEST_B0, "full_data_mean": full_mean,
           "spearman_rho": rho, "G2_pass": True, "G3a_pass": True,
           "status": "FROZEN_BLOCK_C"}
    for _, r in g3a.iterrows():
        k = int(r.k)
        row.update({f"k{k}_range": float(r["range"]),
                    f"k{k}_p_Holm": float(r.p_Holm),
                    f"k{k}_pass": bool(str(r.pass_k).lower() in ("true", "1"))})
    return row


def eligible_arm_inputs(hashes, oncur_sha):
    available, status = {}, {}
    for arm in ("T1", "T2", "T3"):
        rel = f"04_runs/EAG_D2_{arm}_seed42"
        run = safe_input(rel)
        status_file, manifest_file, checkpoint_file = (run / "status.json",
                                                       run / "manifest.json",
                                                       run / "best.pt")
        if not (status_file.is_file() and manifest_file.is_file() and
                checkpoint_file.is_file()):
            status[arm] = {"status": "MISSING_OR_INCOMPLETE", "eligible": False}
            print(f"D2E_ARM_{arm}=MISSING_OR_INCOMPLETE", flush=True)
            continue
        info = json.loads(status_file.read_text("utf-8"))
        manifest = json.loads(manifest_file.read_text("utf-8"))
        if info.get("status") != "D2T_HARD_PASS" or info.get("epochs_completed") != 150:
            status[arm] = {"status": "FAILED_OR_INCOMPLETE", "eligible": False}
            print(f"D2E_ARM_{arm}=FAILED_OR_INCOMPLETE", flush=True)
            continue
        hard(info.get("arm") == arm and manifest.get("arm") == arm,
             f"{arm} training arm identity mismatch")
        hard(manifest.get("oncur_sha256") == oncur_sha and
             info.get("oncur_sha256") == oncur_sha,
             f"{arm} oncur SHA mismatch")
        hard(manifest.get("prereg_sha256") == PREREG_SHA,
             f"{arm} prereg mismatch")
        dig = sha256(checkpoint_file)
        hard(dig == info.get("best_checkpoint_sha256"),
             f"{arm} best checkpoint SHA mismatch")
        train_script = safe_input("03_scripts/12_d2_train_arm.py")
        hard(train_script.is_file() and
             sha256(train_script) == manifest.get("script_sha256"),
             f"{arm} training source SHA mismatch")
        ck = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        hard(int(info["best_epoch"]) == int(ck["best_epoch"]) and
             int(info["best_epoch"]) == int(ck["epoch"]),
             f"{arm} best checkpoint epoch mismatch")
        hard(ck.get("arm") == arm and ck.get("oncur_sha256") == oncur_sha
             and ck.get("script_sha256") == manifest.get("script_sha256") and
             abs(float(ck["best_score"]) - float(info["best_val_mean_ktc"])) < 1e-12,
             f"{arm} checkpoint metadata mismatch")
        del ck
        last = run / "last.pt"
        history = run / "history.csv"
        hard(last.is_file() and history.is_file(),
             f"{arm} completed checkpoint/history missing")
        hard(sha256(last) == info["last_checkpoint_sha256"],
             f"{arm} last checkpoint SHA mismatch")
        val = float(info["best_val_mean_ktc"])
        hard(np.isfinite(val), f"{arm} invalid validation best")
        for name, path in (("status.json", status_file),
                           ("manifest.json", manifest_file),
                           ("best.pt", checkpoint_file),
                           ("last.pt", last), ("history.csv", history)):
            hashes[f"{rel}/{name}"] = sha256(path)
        hist = pd.read_csv(history)
        hard(len(hist) == 150 and np.isfinite(hist.epoch_s).all(),
             f"{arm} training history invalid")
        status[arm] = {"status": "COMPLETE", "val_best": val, "eligible": None,
                       "best_epoch": int(info["best_epoch"]),
                       "wall_s": float(hist.epoch_s.sum())}
        available[arm] = f"{rel}/best.pt"
    return available, status


def r1_parameters(z_all, p, used):
    other = [q for q in range(1, 5) if q != p]
    stacked = np.stack([z_all[q][used] for q in other])
    a, b = float(stacked.mean()), float(stacked.std(ddof=0))
    hard(np.isfinite([a, b]).all() and b > 1e-12,
         "LOO R1 scale is degenerate")
    return a, b


def dev_evaluate(model, arm, originals, truths, masks, oncur, frozen,
                 mu, sigma, z_all, d1b_r1, engine):
    rows, p4 = [], {}
    for variant in VARIANTS:
        used = (~oncur) if arm in ("T1", "T3") else np.ones(N, bool)
        for p in range(1, 5):
            if variant == "R0":
                signal = originals[p]
            else:
                a, b = r1_parameters(z_all, p, used)
                z = np.clip((z_all[p] - a) / b, -8., 8.)
                signal = mu + sigma * z
            for level in range(1, 8):
                mask = masks[level] & used
                pred = infer32(model, signal, mask)
                if arm == "B0" and variant == "R0":
                    hard(np.array_equal(pred, frozen[f"phantom{p}_level{level}"]),
                         f"B0 R0 identity mismatch P{p}L{level}")
                score = engine.score(pred, engine.truth_cache(truths[p]))
                if arm == "B0" and variant == "R1":
                    target = float(d1b_r1[(p, level)])
                    hard(abs(score - target) <= 1e-9,
                         f"B0 R1 score identity mismatch P{p}L{level}: {score} vs {target}")
                fp1, fp2 = fp_areas(truths[p], pred)
                rows.append({"arm": arm, "variant": variant, "phantom": p,
                             "level": level, "official_ktc_score": score,
                             "fp_class1_area_px": fp1, "fp_class2_area_px": fp2})
                if p == 4 and level == 1:
                    p4[variant] = pred.copy()
            print(f"D2E_DEV_{arm}_{variant}_P{p}=7/7", flush=True)
        if arm == "B0":
            print(f"D2E_IDENTITY_B0_{variant}_28_OF_28_PASS", flush=True)
    return rows, p4


def frozen_r1(z_all, oncur):
    record = {}
    for arm in ARMS:
        used = (~oncur) if arm in ("T1", "T3") else np.ones(N, bool)
        arr = np.stack([z_all[p][used] for p in range(1, 5)])
        a, b = float(arr.mean()), float(arr.std(ddof=0))
        hard(np.isfinite([a, b]).all() and b > 1e-12, "Frozen R1 moments invalid")
        record[arm] = {"a": a, "b": b, "channels": int(used.sum()),
                       "source": "all four developmental phantoms",
                       "used_in_D2": False}
    write_json(OUT / "r1_frozen_params.json", record)
    return record


def make_dev_figure(dev, reference):
    data = pd.DataFrame(dev)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (arm, variant) in enumerate([(a, v) for a in ARMS for v in VARIANTS]):
        v = data[(data.arm == arm) & (data.variant == variant) &
                 (data.level == 1)]
        if len(v) == 4:
            ax.plot(v.phantom, v.official_ktc_score, marker="o",
                    label=f"{arm}-{variant}")
    ax.axhline(reference, ls="--", color="black", lw=1,
               label="Classical L1 mean")
    ax.set(xlabel="Development phantom", ylabel="Official KTC score",
           title="D2 L1 development scores (not confirmatory)")
    ax.set_xticks([1, 2, 3, 4])
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=.2)
    save_fig(fig, OUT / "fig_dev.png")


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


def decide(dev, gate_rows, arm_status, reference):
    df = pd.DataFrame(dev)
    gates = {r["arm"]: r for r in gate_rows}
    configs = []
    for arm in ARMS:
        g = gates.get(arm, {})
        status = arm_status.get(arm, {})
        val = BEST_B0 if arm == "B0" else status.get("val_best", np.nan)
        eligible = bool(float(val) >= .65 and g.get("G2_pass") is True and
                        g.get("G3a_pass") is True) if np.isfinite(val) else False
        for variant in VARIANTS:
            subset = df[(df.arm == arm) & (df.variant == variant)] if len(df) else pd.DataFrame()
            if len(subset) != 28:
                configs.append({"arm": arm, "variant": variant,
                                "available": False, "eligible": False,
                                "dev_pass": False, "val_best": clean(val),
                                "l1_mean": None, "mean28": None,
                                "P4_FP2_area": None, "L1_P1": None, "L1_P2": None,
                                "L1_P3": None, "L1_P4": None})
                continue
            l1 = subset[subset.level == 1].set_index("phantom")
            hard(set(l1.index) == {1, 2, 3, 4}, "Dev coverage incomplete")
            primary = float(l1.official_ktc_score.mean())
            secondary = float(subset.official_ktc_score.mean())
            configs.append({"arm": arm, "variant": variant,
                            "available": True, "eligible": eligible,
                            "dev_pass": primary >= reference - .05,
                            "val_best": clean(val),
                            "l1_mean": primary, "mean28": secondary,
                            "P4_FP2_area": int(l1.loc[4, "fp_class2_area_px"]),
                            **{f"L1_P{p}": float(l1.loc[p, "official_ktc_score"])
                               for p in range(1, 5)}})
    qualified = [v for v in configs if v["eligible"] and v["dev_pass"]]
    qualified.sort(key=lambda r: -r["mean28"])
    candidate = None
    rule = "No eligible configuration meets the developmental threshold"
    if qualified:
        candidate = qualified[0]
        if len(qualified) > 1 and qualified[0]["mean28"] - qualified[1]["mean28"] <= .01:
            pair = qualified[:2]
            candidate = min(pair, key=lambda r: (ARMS.index(r["arm"]),
                                                  VARIANTS.index(r["variant"])))
            rule = "Top two within 0.01: select the simpler one"
        else:
            rule = "Highest 28-image mean among qualified configurations"
    decision = {"outcome": "A" if candidate else "B",
                "classical_L1_mean": reference,
                "threshold": reference - .05,
                "pre_registered_threshold": DEV_THRESHOLD,
                "configurations": configs,
                "qualified": [{"arm": r["arm"], "variant": r["variant"]}
                              for r in qualified],
                "candidate": {"arm": candidate["arm"],
                              "variant": candidate["variant"]} if candidate else None,
                "tie_break_rule": rule, "sealed_test_performed": False,
                "director_approval_required": True}
    hard(abs((reference - .05) - DEV_THRESHOLD) < 1e-7,
         "Preregistered developmental threshold mismatch")
    write_json(OUT / "decision.json", decision)
    print(f"D2E_OUTCOME_{decision['outcome']}", flush=True)
    return decision


def markdown_table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "| " + " | ".join(["---"] * len(headers)) + " |\n" +
            "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows))


def fmt(x):
    return "NA" if x is None or pd.isna(x) else f"{float(x):.5f}"


def generate_report(hashes, amp, train_status, gates, decision, id_count):
    lines = ["# D2: Sim-to-real repair (preregistered)", "",
             "## 1. Identity and scope", "",
             f"B0 R0 identity: {id_count['R0']}/28 pixel-identical. "
             f"B0 R1: {id_count['R1']}/28 official scores agree with D1b (1e-9).",
             "No training of B0; no Block C or G4 change. "
             "SIM_KTC32_V2 and EvaluationData were not accessed.", "",
             "## 2. D2a amplitude (L2 norm)", "",
             markdown_table(["Phantom", "Real norm", "Sim percentile (%)"],
                            [[f"P{r['phantom']}", fmt(r["real_norm"]),
                              fmt(r["sim_percentile"])] for r in amp
                             if r["stratum"] == "all"]),
             "", "See `amplitude.csv` for object-count (1,2,3) and class-2 strata.", "",
             "![D2a amplitude](../04_runs/EAG_D2_eval/fig_amp.png)", "",
             "## 3. Training summary", "",
             markdown_table(["Arm", "Status", "Best epoch", "Val best", "Wall time (s)"],
                            [[a, train_status.get(a, {}).get("status", "NA"),
                              train_status.get(a, {}).get("best_epoch", "NA"),
                              fmt(train_status.get(a, {}).get("val_best")),
                              fmt(train_status.get(a, {}).get("wall_s"))]
                             for a in ("T1", "T2", "T3")]), "",
             "## 4. Simulation gates (R0 only)", "",
             ]
    # Construct table without fragile markdown generation shortcuts.
    gate_rows = []
    for r in gates:
        gate_rows.append([r["arm"], fmt(r.get("full_data_mean")),
                          fmt(r.get("spearman_rho")), str(r.get("G2_pass")),
                          str(r.get("G3a_pass"))] +
                         [f"{fmt(r.get(f'k{k}_range'))}/{fmt(r.get(f'k{k}_p_Holm'))}"
                          for k in (6, 8, 10)])
    lines += [markdown_table(["Arm", "Full mean", "rho", "G2", "G3(a')",
                              "k6 range/pHolm", "k8 range/pHolm", "k10 range/pHolm"], gate_rows),
              "", "G3(b) MixedLM fits are descriptive only; see G3b JSON artefacts.", "",
              "## 5. Development scores (not confirmatory)", "",
              f"Classical L1 mean reference: {decision['classical_L1_mean']:.9f}. "
              f"Development criterion: L1 mean >= {decision['threshold']:.9f}.", ""]
    table_rows = []
    for r in decision["configurations"]:
        table_rows.append([r["arm"], r["variant"], str(r["eligible"]),
                           *[fmt(r.get(f"L1_P{p}")) for p in range(1, 5)],
                           fmt(r["l1_mean"]), fmt(r["mean28"]),
                           r["P4_FP2_area"] if r["P4_FP2_area"] is not None else "NA"])
    lines += [markdown_table(["Arm", "Variant", "Eligible", "P1", "P2", "P3",
                              "P4", "L1 mean", "28-image mean", "P4 FP2 (px)"], table_rows),
              "", "![Development L1](../04_runs/EAG_D2_eval/fig_dev.png)", "",
              "![P4 predictions](../04_runs/EAG_D2_eval/fig_p4.png)", "",
              "## 6. Fixed decision rule", "",
              "Eligibility: val >= 0.65, G2 PASS, G3(a') PASS. "
              "Development criterion: L1 mean >= classical - 0.05. "
              "Rank qualified configurations by mean over 28 images. "
              "If top two means differ by <= 0.01, use fixed simplicity order "
              "B0<T1<T2<T3, R0<R1.", "",
              f"Qualified: {decision['qualified']}", "",
              f"Tie decision: {decision['tie_break_rule']}", "",
              f"**Outcome {decision['outcome']}**. Candidate: {decision['candidate']}", "",
              "## 7. Restrictions", "",
              "R1 LOO estimates use three other dev phantoms. "
              "Frozen all-four-phantom R1 parameters were recorded but not used. "
              "B0 sim results are read from Block C, not recomputed. "
              "No statistical inference about generalization follows from n=4.", "",
              "Dev phantoms were used in D1/D1b; dev results are developmental, not confirmatory. "
              "Sealed test not performed. Director decides.", ""]
    return "\n".join(lines)


def main():
    started, t0 = now(), time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    hashes = preflight()
    classical = classical_l1(safe_input(f"{G4}/g4_scores.csv"))
    print(f"D2E_CLASSICAL_L1_VERIFIED={classical:.12g}", flush=True)
    if args.preflight:
        print("D2E_PREFLIGHT_READY", flush=True)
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
    id_count = {"R0": 0, "R1": 0}
    summary = {}
    try:
        ktc_preflight()
        inj, mpat, signals, truths = load_real()
        masks = dev_masks(inj, mpat)
        oncur = oncurrent(inj, mpat)
        oncur_sha = hashlib.sha256(np.ascontiguousarray(oncur).tobytes()).hexdigest()
        centers = geometry()
        frozen = load_frozen_predictions()
        for p in range(1, 5):
            hard(np.array_equal(frozen[f"phantom{p}_truth"], truths[p]),
                 f"P{p} frozen truth mismatch")
        d1 = pd.read_csv(safe_input(f"{D1B}/scores.csv"))
        s1 = d1.loc[d1.arm.eq("R1")]
        hard(len(s1) == 28, "D1b R1 score count mismatch")
        d1b_r1 = {(int(r.phantom), int(r.level)): float(r.official_ktc_score)
                  for r in s1.itertuples(index=False)}
        hard(len(d1b_r1) == 28, "D1b R1 pair keys invalid")
        b0 = load_model(f"{B0RUN}/best.pt", "B0")
        for p in range(1, 5):
            for level in range(1, 8):
                pred = infer32(b0, signals[p], masks[level])
                hard(np.array_equal(pred, frozen[f"phantom{p}_level{level}"]),
                     f"Stage 0 B0 R0 identity fail P{p} L{level}")
                id_count["R0"] += 1
        print("D2E_IDENTITY_B0_R0_28_OF_28_PASS", flush=True)
        split = split_ids()
        matrix, mu, sigma, strata = simulation_train(split["train"])
        z_all = {p: (signals[p] - mu) / sigma for p in range(1, 5)}
        hard(all(np.isfinite(v).all() for v in z_all.values()), "Nonfinite real z")
        # Identity R1 is verified before any new-arm sim or dev evaluation.
        engine = FastKTC()
        for p in range(1, 5):
            a, b = r1_parameters(z_all, p, np.ones(N, bool))
            corrected = mu + sigma * np.clip((z_all[p] - a) / b, -8, 8)
            cache = engine.truth_cache(truths[p])
            for level in range(1, 8):
                pred = infer32(b0, corrected, masks[level])
                score = engine.score(pred, cache)
                hard(abs(score - d1b_r1[(p, level)]) <= 1e-9,
                     f"Stage 0 B0 R1 identity fail P{p} L{level}")
                id_count["R1"] += 1
        print("D2E_IDENTITY_B0_R1_28_OF_28_PASS", flush=True)
        amp = amplitude_report(matrix, strata, signals)
        del matrix
        infos = battery_info(inj, mpat)
        test_ids = sim_test_ids(split)
        available, train_status = eligible_arm_inputs(hashes, oncur_sha)
        gate_rows = [b0_sim_gates()]
        for arm in ("T1", "T2", "T3"):
            if arm not in available:
                gate_rows.append({"arm": arm, "status": train_status[arm]["status"],
                                  "G2_pass": False, "G3a_pass": False})
                continue
            model = load_model(available[arm], arm)
            df = simulation_battery(arm, model, test_ids, infos, oncur, hashes)
            gate, g3rows = g2_g3a(df, arm)
            gate.update({"val_best": train_status[arm]["val_best"],
                         "status": "COMPLETE"})
            gate_rows.append(gate)
            write_csv(OUT / f"g3a_{arm}.csv", g3rows)
            g3b_descriptive(df, arm)
            del df, model
            torch.cuda.empty_cache()
        write_csv(OUT / "sim_gates.csv", gate_rows)
        print("D2E_SIM_CHECKS_COMPLETE", flush=True)
        all_dev = []
        p4images = {}
        for arm in ARMS:
            if arm != "B0" and arm not in available:
                continue
            model = b0 if arm == "B0" else load_model(available[arm], arm)
            rows, p4 = dev_evaluate(model, arm, signals, truths, masks, oncur,
                                    frozen, mu, sigma, z_all, d1b_r1, engine)
            all_dev.extend(rows)
            for variant, image in p4.items():
                p4images[(arm, variant)] = image
            if arm != "B0":
                del model
                torch.cuda.empty_cache()
        hard(len(all_dev) >= 56, "Missing baseline dev scores")
        write_csv(OUT / "dev_scores.csv", all_dev)
        frozen_r1(z_all, oncur)
        make_dev_figure(all_dev, classical)
        make_p4_figure(truths[4], p4images, centers)
        decision = decide(all_dev, gate_rows, train_status, classical)
        report = generate_report(hashes, amp, train_status, gate_rows,
                                 decision, id_count)
        atomic_text(REPORT, report)
        summary = {"status": "COMPLETE", "outcome": decision["outcome"],
                   "candidate": decision["candidate"],
                   "n_dev_scores": len(all_dev), "identity": id_count,
                   "n_sim_train": 4800, "n_sim_battery_samples": 200,
                   "n_sim_unique_masks": len(infos),
                   "no_sealed_test": True, "no_training": True}
        write_json(OUT / "d2_result.json", summary)
        status = "COMPLETE"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"D2E_HARD_STOP={error}", flush=True)
        raise
    finally:
        outputs = {p.name: sha256(p) for p in OUT.iterdir()
                   if p.is_file() and p.name != "provenance.json"}
        write_json(OUT / "provenance.json", {
            "status": status, "error": error, "prereg_sha256": PREREG_SHA,
            "script": SCRIPT, "script_sha256": sha256(__file__),
            "input_sha256": hashes, "output_sha256": outputs,
            "report": "05_reports/D2_REPAIR.md",
            "report_sha256": sha256(REPORT) if REPORT.is_file() else None,
            "identity": id_count, "summary": summary,
            "model_frozen_during_evaluation": True,
            "sealed_test_performed": False,
            "start_utc": started, "end_utc": now(),
            "wall_seconds": time.perf_counter() - t0,
        })
    print(f"D2E_REPORT_SHA256={sha256(REPORT)}", flush=True)
    print(f"D2E_PROVENANCE_SHA256={sha256(OUT / 'provenance.json')}", flush=True)
    print("D2E_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
