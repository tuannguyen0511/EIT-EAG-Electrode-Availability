from __future__ import annotations

"""Phase S: preregistered scale-up, simulation gates, H2 mechanism and dev.

S_PREREG_V1 permits V2 TRAINING data. Sealed EvaluationData are forbidden.
No imports from previous project scripts or retraining in this evaluator.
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
SCRIPT = "03_scripts/16b_s_evaluate.py"
OUT = ROOT / "04_runs/EAG_S_eval"
REPORT = ROOT / "05_reports/S_SCALEUP.md"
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
ARMS = ("S-CA", "S-B", "S-T")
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
    hard(not any("evaluationdata" in part.lower() for part in p.parts),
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
    print("SE_PREFLIGHT_SHA256_PASS", flush=True)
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
    print("SE_KTC_EQUIVALENCE_PASS", flush=True)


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
            print(f"SE_SIM_TRAIN={i+1}/4800", flush=True)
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
    print("SE_SIM_200_TEST_IDS_FROZEN_S08_PASS", flush=True)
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
    print("SE_BATTERY_IDENTITY_196_168_PASS", flush=True)
    return list(unique.values())


def simulation_battery(arm, model, ids, infos, oncur, inp_hashes):
    print(f"SE_SIM_START_{arm}=200x168", flush=True)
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
        print(f"SE_SIM_PROGRESS_{arm}={end}/{len(ids)}", flush=True)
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
    print(f"SE_SIM_GATES_{arm}:G2={g2pass},G3a={g3pass}", flush=True)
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




# ----- PHASE S implementation. Independent of previous project script imports -----
S_PREREG_SHA = "542f45256f25ba71cbd04e0cc8c014d1bbb35bc17d6f9bca38dfe993969c47f7"
V2_MANIFEST_SHA = "5844570285c7ecd8a0cea7a1d5ca0270a58dda55396912688aa07c40d853f6d0"
LIBRARY_SHA = "7b030819cd2630fcc7cb0ca730cb9cd3f93221e284dc4f36e89ad96874a61f87"
CACHE = "02_data_sim/SIM_KTC32_V2_cache"
DESC = "04_runs/EAG_A1_mechanism/descriptors.csv"
SEEDS = (42, 43, 44)
S_ARMS = ("S-CA", "S-B", "S-T")
PERMS = 10000


def s_cache_preflight(hashes):
    rel = "06_prereg/S_PREREG_V1.md"
    hard(sha256(safe_input(rel)) == S_PREREG_SHA, "Phase S prereg SHA mismatch")
    hashes[rel] = S_PREREG_SHA
    path = safe_input(f"{CACHE}/cache_manifest.json")
    hard(path.is_file(), "V2 cache manifest missing")
    record = json.loads(path.read_text("utf-8"))
    hard(record.get("status") == "COMPLETE" and
         record.get("dataset") == "SIM_KTC32_V2" and
         record.get("samples") == 100000 and
         record.get("manifest_sha256") == V2_MANIFEST_SHA and
         record.get("prereg_sha256") == S_PREREG_SHA and
         record.get("sealed_test_accessed") is False,
         "V2 cache provenance invalid")
    specs = {"U.npy": ((100000, N), np.float64),
             "gt.npy": ((100000, 256, 256), np.uint8),
             "ids.npy": ((100000,), np.int32),
             "Uref.npy": ((N,), np.float64)}
    for name, (shape, dtype) in specs.items():
        rel = f"{CACHE}/{name}"
        p = safe_input(rel)
        val = record.get("arrays", {}).get(name, {})
        hard(p.is_file() and sha256(p) == val.get("sha256"),
             f"V2 cache SHA mismatch {name}")
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        hard(a.shape == shape and a.dtype == dtype,
             f"V2 cache shape/dtype invalid {name}")
        del a
        hashes[rel] = val["sha256"]
    hashes[f"{CACHE}/cache_manifest.json"] = sha256(path)
    rel = "04_runs/EAG_A2_SIM_V2_GEN/manifest_v2.csv"
    hard(sha256(safe_input(rel)) == V2_MANIFEST_SHA,
         "V2 generation manifest SHA mismatch")
    hashes[rel] = V2_MANIFEST_SHA
    rel = "04_runs/EAG_M0b_contact_phys/library_phys.npz"
    hard(sha256(safe_input(rel)) == LIBRARY_SHA,
         "M0b library SHA mismatch")
    hashes[rel] = LIBRARY_SHA
    mdecision = safe_input("04_runs/EAG_M_eval/decision.json")
    hard(mdecision.is_file(), "Phase M frozen decision missing")
    mdec = json.loads(mdecision.read_text("utf-8"))
    hard(mdec.get("status") == "RECIPE_FIXED" and
         mdec.get("candidate") == "M1" and
         mdec.get("sealed_test_performed") is False,
         "Phase M did not freeze recipe M1")
    hashes["04_runs/EAG_M_eval/decision.json"] = sha256(mdecision)
    mprov = safe_input("04_runs/EAG_M_eval/provenance.json")
    hard(mprov.is_file(), "Phase M provenance missing")
    mp = json.loads(mprov.read_text("utf-8"))
    hard(mp.get("status") == "COMPLETE" and
         mp.get("sealed_test_performed") is False and
         mp.get("output_sha256", {}).get("decision.json") == sha256(mdecision),
         "Phase M provenance/decision inconsistent")
    hashes["04_runs/EAG_M_eval/provenance.json"] = sha256(mprov)
    desc = safe_input(DESC)
    hard(desc.is_file(), "A1 descriptors.csv missing")
    a1provpath = safe_input("04_runs/EAG_A1_mechanism/provenance.json")
    hard(a1provpath.is_file(), "A1 provenance missing")
    a1p = json.loads(a1provpath.read_text("utf-8"))
    hard(a1p.get("status") == "COMPLETE", "A1 provenance incomplete")
    actual = sha256(desc)
    hard(actual == a1p.get("output_sha256", {}).get("descriptors.csv"),
         "A1 descriptor SHA/provenance mismatch")
    hashes[DESC], hashes["04_runs/EAG_A1_mechanism/provenance.json"] = actual, sha256(a1provpath)
    print("SE_FROZEN_INPUT_SHA256_PASS", flush=True)
    return record


def s_preflight():
    hashes = preflight()
    s_cache_preflight(hashes)
    classical = classical_l1(safe_input(f"{G4}/g4_scores.csv"))
    print(f"SE_CLASSICAL_L1_VERIFIED={classical:.12g}", flush=True)
    return hashes


def s_test_ids():
    with safe_input(f"{SIM}/split.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    hard(len(rows) == 6000, "V1 split length invalid")
    test = [int(r["id"]) for r in rows if r["split"] == "test"]
    hard(len(test) == 600 and len(set(test)) == 600 and
         set(test).isdisjoint({int(r["id"]) for r in rows if r["split"] != "test"}),
         "V1 test split invalid")
    # Use exactly the 600 held-out IDs, in their frozen file order.
    return test


def s_descriptors(infos):
    frame = pd.read_csv(safe_input(DESC))
    required = {"canonical_mask_id", "mask_hash", "family", "k", "N_valid",
                "OED_D", "log_OED_A", "inj_rank"}
    hard(required.issubset(frame), "A1 descriptor columns missing")
    hard(len(frame) == 168 and frame.canonical_mask_id.is_unique,
         "A1 descriptor mask count/identity invalid")
    keyed = frame.set_index("canonical_mask_id", drop=False)
    for item in infos:
        mid = item["canonical_mask_id"]
        hard(mid in keyed.index, "Missing A1 descriptor " + mid)
        row = keyed.loc[mid]
        hard(str(row["mask_hash"]) == item["mask_hash"] and
             str(row["family"]) == item["family"] and
             int(row["k"]) == item["k"] and
             int(row["N_valid"]) == item["N_valid"],
             "A1 descriptor physics/metadata mismatch: " + mid)
    hard(np.isfinite(frame[["OED_D", "log_OED_A", "inj_rank"]]
                       .to_numpy(float)).all(), "Nonfinite H2 descriptors")
    print("SE_DESCRIPTORS_168_VERIFIED", flush=True)
    return frame


def s_eligible_runs(hashes):
    found, status = {}, {}
    for arm in S_ARMS:
        for seed in SEEDS:
            rel = f"04_runs/EAG_S_{arm}_s{seed}"
            directory = safe_input(rel)
            filenames = ("manifest.json", "status.json", "best.pt", "last.pt", "history.csv")
            if not all((directory / name).is_file() for name in filenames):
                status[(arm, seed)] = {"arm": arm, "seed": seed,
                                       "status": "MISSING_OR_FAILED", "eligible": False}
                print(f"SE_RUN_{arm}_s{seed}=MISSING_OR_FAILED", flush=True)
                continue
            meta = json.loads((directory / "manifest.json").read_text("utf-8"))
            state = json.loads((directory / "status.json").read_text("utf-8"))
            if state.get("status") != "ST_HARD_PASS" or int(state.get("epochs_completed", -1)) != 40:
                status[(arm, seed)] = {"arm": arm, "seed": seed,
                                       "status": "FAILED_TRAINING", "eligible": False}
                print(f"SE_RUN_{arm}_s{seed}=FAILED_TRAINING", flush=True)
                continue
            hard(meta.get("arm") == arm and state.get("arm") == arm and
                 int(meta.get("seed", -1)) == seed and int(state.get("seed", -1)) == seed and
                 meta.get("dataset") == "SIM_KTC32_V2" and
                 meta.get("prereg_sha256") == S_PREREG_SHA and
                 meta.get("cache_manifest_sha256") == hashes[f"{CACHE}/cache_manifest.json"],
                 f"S run identity mismatch {arm} seed {seed}")
            hard(meta.get("epochs") == 40 and meta.get("batch_size") == 32 and
                 meta.get("v2_generator_manifest_sha256") == V2_MANIFEST_SHA and
                 meta.get("physical_library_sha256") == LIBRARY_SHA and
                 meta.get("rng_seeds", {}).get("mask_noise") == seed and
                 meta.get("rng_seeds", {}).get("contact") ==
                   ((3000+seed) if arm == "S-CA" else None),
                 f"S run recipe mismatch {arm} seed {seed}")
            script = safe_input("03_scripts/16_s_train.py")
            hard(sha256(script) == meta.get("script_sha256"),
                 f"Training source changed for {arm} seed {seed}")
            for name in filenames:
                path = directory / name
                digest = sha256(path)
                hashes[f"{rel}/{name}"] = digest
                if name in ("best.pt", "last.pt"):
                    hard(digest == state.get(f"{'best' if name=='best.pt' else 'last'}_checkpoint_sha256"),
                         f"Checkpoint SHA mismatch {arm} seed {seed}")
            h = pd.read_csv(directory / "history.csv")
            val = float(state["best_val_mean_ktc"])
            hard(len(h) == 40 and np.array_equal(h.epoch.astype(int), np.arange(1,41)) and
                 np.isfinite(h[["train_loss", "val_mean_ktc"]].to_numpy(float)).all() and
                 abs(float(h.val_mean_ktc.max())-val) < 1e-12,
                 f"S run history inconsistent {arm} seed {seed}")
            ck = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
            hard(ck.get("arm") == arm and int(ck.get("seed", -1)) == seed and
                 int(ck["epoch"]) == state["best_epoch"] == int(ck["best_epoch"]) and
                 ck["script_sha256"] == meta["script_sha256"] and
                 abs(float(ck["best_score"])-val) < 1e-12,
                 f"S best checkpoint content inconsistent {arm} seed {seed}")
            del ck
            eligible = val >= .65
            status[(arm, seed)] = {"arm": arm, "seed": seed,
                                   "status": "COMPLETE" if eligible else "VAL_BELOW_0.65",
                                   "val_best": val, "eligible": eligible,
                                   "best_epoch": int(state["best_epoch"])}
            if eligible:
                found[(arm, seed)] = f"{rel}/best.pt"
            print(f"SE_RUN_{arm}_s{seed}=val:{val:.8f},eligible:{eligible}", flush=True)
    return found, status


def s_load_model(relative, arm, seed):
    ck = torch.load(safe_input(relative), map_location="cpu", weights_only=False)
    hard(ck.get("arm") == arm and int(ck.get("seed", -1)) == seed,
         "S checkpoint arm/seed mismatch")
    model = FCUNet()
    model.load_state_dict(ck["model"], strict=True)
    return model.cuda().eval()


def s_moments_v2():
    ref = np.load(safe_input(f"{CACHE}/Uref.npy"), allow_pickle=False)
    u = np.load(safe_input(f"{CACHE}/U.npy"), mmap_mode="r", allow_pickle=False)
    ids = np.load(safe_input(f"{CACHE}/ids.npy"), mmap_mode="r", allow_pickle=False)
    hard(np.array_equal(ids, np.arange(1, 100001)), "V2 cache sample ordering invalid")
    scale = np.maximum(np.abs(ref), 0.05*float(np.max(np.abs(ref))))
    hard(np.all(scale > 0) and np.isfinite(scale).all(), "V2 reference scale invalid")
    running_mean = np.zeros(N, dtype=np.float64)
    running_m2 = np.zeros(N, dtype=np.float64)
    n = 0
    for start in range(0, len(u), 2500):
        chunk = (np.asarray(u[start:start+2500]) - ref) / scale
        hard(np.isfinite(chunk).all(), "V2 cached voltage nonfinite")
        size = len(chunk)
        cm, cv = chunk.mean(0), chunk.var(0, ddof=0)
        delta = cm-running_mean
        total = n + size
        running_mean += delta*(size/total)
        running_m2 += cv*size + delta*delta*n*size/total
        n = total
        if n % 10000 == 0:
            print(f"SE_SIM_MOMENTS={n}/100000", flush=True)
    hard(n == 100000, "V2 moment coverage incomplete")
    sigma = np.sqrt(running_m2 / n)
    hard(np.all(np.isfinite(running_mean)) and np.all(np.isfinite(sigma)) and
         np.all(sigma > max(1e-15, 1e-12*np.max(sigma))),
         "V2 train moments degenerate")
    tmp = OUT / "sim_moments_V2.npz.pending"
    final = OUT / "sim_moments_V2.npz"
    hard(not tmp.exists() and not final.exists(), "V2 moments output occupied")
    with tmp.open("xb") as f:
        np.savez(f, mu_sim=running_mean, sigma_sim=sigma,
                 Uref=ref, ddof=np.asarray(0, dtype=np.int32))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    print(f"SE_SIM_MOMENTS_SHA256={sha256(final)}", flush=True)
    return running_mean, sigma


def s_sim_data(ids):
    signals, truth, manifest = [], [], []
    for j, sid in enumerate(ids, 1):
        rel = f"{SIM}/sample_{sid:06d}.mat"
        data = read_mat(rel, ("U", "Uref", "gt"))
        signals.append(norm(data["U"], data["Uref"]))
        truth.append(label(data["gt"], f"SIM_TEST_{sid}"))
        manifest.append({"sample_id": sid, "sha256": sha256(safe_input(rel))})
        if j % 100 == 0:
            print(f"SE_SIM_INPUTS={j}/600", flush=True)
    hard(len(signals) == 600, "S sim test input coverage mismatch")
    write_csv(OUT / "sim_test_input_manifest.csv", manifest)
    return np.stack(signals), np.stack(truth)


def s_sim_battery(arm, seed, model, signals, gt, ids, infos, oncur, engine):
    print(f"SE_SIM_START={arm}_s{seed}:600x168", flush=True)
    rows = []
    zero_mask = next(i for i in infos if i["canonical_mask_id"] == "M121")
    hard(zero_mask["N_valid"] == 0, "M121 zero-input identity mismatch")
    active = ~oncur if arm == "S-T" else np.ones(N, dtype=bool)
    for start in range(0, len(ids), BATCH):
        end = min(start+BATCH, len(ids))
        truth_cache = [engine.truth_cache(gt[j]) for j in range(start, end)]
        for item in infos:
            mask = item["mask"] & active
            # Explicit zero-observation rule, shared with M development.
            if not mask.any():
                preds = np.zeros((end-start,256,256), dtype=np.uint8)
            else:
                preds = infer_sim_batch(model, signals[start:end], mask)
            for j, pred in enumerate(preds):
                rows.append({"arm": arm, "seed": seed,
                             "sample_id": ids[start+j],
                             "mask_id": item["canonical_mask_id"],
                             "canonical_mask_id": item["canonical_mask_id"],
                             "family": item["family"], "k": item["k"],
                             "N_valid": item["N_valid"],
                             "score_ktc": engine.score(pred, truth_cache[j])})
        print(f"SE_SIM_PROGRESS={arm}_s{seed}:{end}/600", flush=True)
    df = pd.DataFrame(rows)
    hard(len(df) == 600*168 and df.sample_id.nunique() == 600 and
         not df.duplicated(["sample_id", "mask_id"]).any() and
         np.isfinite(df.score_ktc.to_numpy()).all(),
         f"Simulation scores invalid for {arm} seed {seed}")
    write_parquet(OUT / f"sim_scores_{arm}_s{seed}.parquet", df)
    return df


def s_gates(df, arm, seed):
    full = df.loc[df.k.eq(0)]
    hard(len(full) == 600, "S full mask coverage invalid")
    full_mean = float(full.score_ktc.mean())
    rho = float(stats.spearmanr(df.score_ktc, df.k).statistic)
    hard(math.isfinite(full_mean) and math.isfinite(rho), "S G2 statistic nonfinite")
    g2 = full_mean >= .70 and rho < 0
    series = []
    for k in (6,8,10):
        wide = (df.loc[df.k.eq(k)]
                .groupby(["sample_id", "family"]).score_ktc.mean()
                .unstack("family").reindex(columns=FAMILIES))
        hard(wide.shape == (600,4) and wide.notna().all().all(),
             "S G3a per-family coverage missing")
        x = wide.to_numpy(float)
        stat, p = stats.friedmanchisquare(*(x[:,i] for i in range(4)))
        hard(np.isfinite(stat) and np.isfinite(p), "S G3a Friedman invalid")
        series.append({"k": k, "range": float(np.ptp(x.mean(axis=0))),
                       "p_raw": float(p), "friedman_stat": float(stat)})
    adjusted = multipletests([r["p_raw"] for r in series], method="holm")[1]
    for r, p in zip(series, adjusted):
        r["p_Holm"] = float(p)
        r["pass"] = bool(p < .01 and r["range"] >= .02)
    g3 = sum(r["pass"] for r in series) >= 2
    print(f"SE_SIM_GATES={arm}_s{seed}:G2={g2},G3a={g3}", flush=True)
    return {"arm": arm, "seed": seed, "full_data_mean": full_mean,
            "spearman_rho": rho, "G2_pass": bool(g2), "G3a_pass": bool(g3),
            **{f"k{r['k']}_{name}": r[name]
               for r in series for name in ("range", "p_Holm", "pass")}}


def s_load_classical(ids200, infos):
    frame = pd.read_parquet(safe_input(CLASSICAL_SIM))
    need = {"sample_id", "score_ktc", "mask_id"}
    hard(need.issubset(frame.columns), "Classical SIM score columns invalid")
    mids = {str(i["canonical_mask_id"]) for i in infos}
    frame = frame.loc[frame.sample_id.astype(int).isin(ids200)].copy()
    frame["mask_id"] = frame["mask_id"].astype(str)
    frame = frame.loc[frame.mask_id.isin(mids)].copy()
    hard(len(frame) == 200*168 and
         frame.sample_id.nunique() == 200 and
         not frame.duplicated(["sample_id", "mask_id"]).any() and
         set(frame.mask_id) == mids and
         np.isfinite(frame.score_ktc.to_numpy(float)).all(),
         "S08 classical matched-200 mask/sample coverage invalid")
    return frame


def s_design_base(frame):
    k = frame.k.to_numpy(dtype=int)
    cols = [np.ones(len(frame))] + [(k==v).astype(float)
                                    for v in (2,4,6,8,10,12)]
    cols.append(frame.N_valid.to_numpy(float))
    X = np.column_stack(cols)
    hard(np.linalg.matrix_rank(X) == X.shape[1],
         "H2 OLS baseline singular")
    return X


def s_r2(y, fitted):
    sst = float(np.sum((y-y.mean())**2))
    hard(sst > 1e-18, "H2 zero-variance mask outcome")
    return 1.0 - float(np.sum((y-fitted)**2))/sst


def s_lofo(X, y, frame):
    families = frame.family.to_numpy()
    pred = np.empty(len(y), dtype=float)
    for fam in FAMILIES:
        train, test = families != fam, families == fam
        hard(train.any() and test.any(), "H2 LOFO family missing")
        coef, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
        pred[test] = X[test] @ coef
    return float(s_r2(y, pred))


def s_perm(X, y, descriptor, frame):
    # Frisch-Waugh-Lovell equivalence of nested OLS with within-k permutations.
    pinv = np.linalg.pinv(X)
    ry = y-X@(pinv@y)
    sst = float(np.sum((y-y.mean())**2))
    hard(sst > 1e-18, "H2 response degenerate")
    def residual(mat):
        return mat-(mat@pinv.T)@X.T
    obs = residual(descriptor[None])[0]
    denom = float(obs@obs)
    if denom <= 1e-24:
        return 0.0, 1.0
    observed = float((ry@obs)**2/denom/sst)
    rng = np.random.default_rng(0)
    k = frame.k.to_numpy(int)
    strata = [np.flatnonzero(k==j) for j in sorted(np.unique(k))]
    count = 0
    for first in range(0, PERMS, 128):
        size = min(128, PERMS-first)
        draws = np.repeat(descriptor[None], size, axis=0)
        for row in draws:
            for ix in strata:
                row[ix] = descriptor[rng.permutation(ix)]
        r = residual(draws)
        ss = np.einsum("ij,ij->i",r,r)
        dot = r@ry
        values = np.zeros(size)
        valid = ss>1e-24
        values[valid] = (dot[valid]**2)/ss[valid]/sst
        count += int(np.count_nonzero(values >= observed-1e-14))
    return observed, float((count+1)/(PERMS+1))


def s_h2_table(descriptors, outcomes, primary):
    all_rows = []
    for label, result in outcomes.items():
        for scenario in ("without_M121", "with_M121"):
            f = descriptors.copy()
            if scenario == "without_M121":
                f = f.loc[f.canonical_mask_id.ne("M121")].copy()
            f = f.sort_values("canonical_mask_id").reset_index(drop=True)
            hard(f.canonical_mask_id.isin(result).all(),
                 f"H2 score missing mask in {label}")
            y = np.array([result[mid] for mid in f.canonical_mask_id], float)
            hard(np.isfinite(y).all(), "H2 nonfinite score")
            X = s_design_base(f)
            coef, *_ = np.linalg.lstsq(X,y,rcond=None)
            bpred = X@coef
            baseline = s_r2(y,bpred)
            base_lofo = s_lofo(X,y,f)
            current = []
            for name in ("OED_D", "log_OED_A", "inj_rank"):
                d = f[name].to_numpy(float)
                Xa = np.column_stack([X,d])
                co, *_ = np.linalg.lstsq(Xa,y,rcond=None)
                delta = s_r2(y,Xa@co)-baseline
                by_fwl, p = s_perm(X,y,d,f)
                hard(abs(delta-by_fwl)<1e-7,
                     "H2 FWL/OLS ΔR2 disagreement: "+name)
                current.append({"target": label, "scenario": scenario,
                                "descriptor": name, "n_masks": len(f),
                                "base_R2": float(baseline),
                                "delta_R2": float(delta),
                                "permutation_p": p,
                                "permutations": PERMS,
                                "base_LOFO_R2": float(base_lofo),
                                "extended_LOFO_R2": float(s_lofo(Xa,y,f)),
                                "LOFO_R2_gain": float(s_lofo(Xa,y,f)-base_lofo)})
            adj = multipletests([r["permutation_p"] for r in current],
                                 method="holm")[1]
            for r, p in zip(current, adj):
                r["p_Holm"] = float(p)
                r["H2b_pass"] = (bool(r["delta_R2"]>=.05 and p<.05)
                                 if r["descriptor"]=="OED_D" and
                                    scenario=="without_M121" and label==primary
                                 else None)
                all_rows.append(r)
            print(f"SE_H2={label}_{scenario}_COMPLETE", flush=True)
    return pd.DataFrame(all_rows)


def s_h2_results(sim_scores, classical, desc, ids200, gates):
    outcomes = {}
    for arm in S_ARMS:
        records = [sim_scores[(arm,s)] for s in SEEDS if (arm,s) in sim_scores]
        if len(records) != 3:
            print(f"SE_H2_{arm}=NOT_AVAILABLE_INCOMPLETE_SEEDS", flush=True)
            continue
        combined = pd.concat(records, ignore_index=True)
        hard(len(combined) == 3*600*168, "H2 seed/sample/mask coverage invalid")
        mean = combined.groupby("mask_id").score_ktc.mean().to_dict()
        hard(len(mean)==168, "H2 mask mean count mismatch")
        outcomes[arm] = mean
    if "S-CA" in outcomes:
        classical_mean = classical.groupby("mask_id").score_ktc.mean().to_dict()
        hard(len(classical_mean)==168, "Classical mask mean coverage invalid")
        outcomes["classical_200"] = classical_mean
        sca200 = pd.concat([
            sim_scores[("S-CA",seed)]
            .loc[lambda x: x.sample_id.isin(ids200)]
            for seed in SEEDS], ignore_index=True)
        hard(len(sca200)==3*200*168 and
             sca200.groupby(["sample_id","mask_id"]).size().eq(3).all(),
             "H2c shared 200-id alignment invalid")
        ca_mean = sca200.groupby("mask_id").score_ktc.mean().to_dict()
        outcomes["S-CA_minus_classical_200"] = {
            k: ca_mean[k]-classical_mean[k] for k in classical_mean}
    if not outcomes:
        print("SE_H2=NOT_AVAILABLE",flush=True)
        return None, {"H2a_pass":False,"H2b_pass":False,"reason":"Missing 3-seed arms"}
    table = s_h2_table(desc, outcomes, "S-CA")
    write_csv(OUT / "h2_mask_level.csv", table)
    ca_gates = [gates.get(("S-CA",seed)) for seed in SEEDS]
    h2a = all(g is not None and g["G3a_pass"] for g in ca_gates)
    prime = table.loc[table.target.eq("S-CA") &
                      table.scenario.eq("without_M121") &
                      table.descriptor.eq("OED_D")]
    h2b = bool(len(prime)==1 and prime.iloc[0].delta_R2>=.05 and
               prime.iloc[0].p_Holm<.05)
    result={"H2a_pass":h2a, "H2b_pass":h2b,
            "H2_confirmed":bool(h2a and h2b),
            "primary_arm":"S-CA","primary_descriptor":"OED_D",
            "primary_excludes":"M121","permutations":PERMS,
            "Holm_m":3,"required_seeds":list(SEEDS),
            "available_arms":[a for a in S_ARMS if a in outcomes],
            "sealed_test_performed":False}
    write_json(OUT / "h2_decision.json", result)
    print(f"SE_H2A_PASS={h2a} SE_H2B_PASS={h2b}",flush=True)
    return table, result


def s_corrected(originals, mu, sigma, oncur):
    z_all = {p:(originals[p]-mu)/sigma for p in range(1,5)}
    hard(all(np.isfinite(x).all() for x in z_all.values()),
         "Nonfinite V2-based dev z")
    prepared={}
    for arm in S_ARMS:
        used = (~oncur) if arm=="S-T" else np.ones(N,bool)
        for p in range(1,5):
            a,b=r1_parameters(z_all,p,used)
            prepared[(arm,p)] = mu+sigma*np.clip((z_all[p]-a)/b,-8.,8.)
            hard(np.isfinite(prepared[(arm,p)]).all(),
                 "Nonfinite development R1")
    return z_all,prepared


def s_dev_one(model, arm, seed, signals, truths, fixed, infos, oncur, engine):
    levels, masks = [], []
    used=(~oncur) if arm=="S-T" else np.ones(N,bool)
    for phantom in range(1,5):
        corrected = signals[(arm,phantom)]
        cache=engine.truth_cache(truths[phantom])
        for level in range(1,8):
            m=fixed[level]&used
            pred = (infer32(model, corrected, m) if m.any()
                    else np.zeros((256,256),np.uint8))
            fp1,fp2=fp_areas(truths[phantom],pred)
            levels.append({"arm":arm,"seed":seed,"phantom":phantom,"level":level,
                           "official_ktc_score":engine.score(pred,cache),
                           "fp_class1_area_px":fp1,"fp_class2_area_px":fp2})
        print(f"SE_DEV_LEVELS={arm}_s{seed}_P{phantom}:7/7",flush=True)
        for item in infos:
            mask=item["mask"]&used
            pred=(infer32(model,corrected,mask) if mask.any()
                  else np.zeros((256,256),np.uint8))
            score=engine.score(pred,cache)
            fp1,fp2=fp_areas(truths[phantom],pred)
            masks.append({"arm":arm,"seed":seed,"phantom":phantom,
                          "mask_id":item["canonical_mask_id"],
                          "family":item["family"],"k":item["k"],
                          "N_valid":item["N_valid"],"score":score,
                          "fp_class1_area_px":fp1,"fp_class2_area_px":fp2})
        print(f"SE_DEV_MASKS={arm}_s{seed}_P{phantom}:168/168",flush=True)
    hard(len(levels)==28 and len(masks)==672,"S development coverage invalid")
    return levels,masks


def s_freeze_r1(z_all,oncur, mu, sigma):
    record={}
    for arm in S_ARMS:
        used=(~oncur) if arm=="S-T" else np.ones(N,bool)
        pool=np.stack([z_all[p][used] for p in range(1,5)])
        a,b=float(pool.mean()),float(pool.std(ddof=0))
        hard(math.isfinite(a) and math.isfinite(b) and b>1e-12,
             "Frozen S R1 moments invalid")
        record[arm]={"a":a,"b":b,"channels":int(used.sum()),
                     "source":"all four dev phantoms / V2 train moments",
                     "used_in_phase_S_dev":False,
                     "checkpoint_seeds":list(SEEDS)}
    name=OUT/"r1_frozen_params_S.json"
    write_json(name, record)
    print(f"SE_R1_FROZEN_SHA256={sha256(name)}",flush=True)
    return record


def s_dev_summary(levels,masks):
    lf=pd.DataFrame(levels)
    mf=pd.DataFrame(masks)
    summary=[]
    for (arm,seed), group in lf.groupby(["arm","seed"]):
        l1=group.loc[group.level.eq(1)]
        m=mf.loc[mf.arm.eq(arm)&mf.seed.eq(seed)]
        hard(len(group)==28 and len(l1)==4 and len(m)==672,
             "Dev summary model coverage mismatch")
        p4=l1.loc[l1.phantom.eq(4)]
        summary.append({"arm":arm,"seed":int(seed),
                        "L1_mean":float(l1.official_ktc_score.mean()),
                        "mean28":float(group.official_ktc_score.mean()),
                        "arbitrary_mean":float(m.score.mean()),
                        "seen_C_R_mean":float(m.loc[m.family.isin(["C","R"])].score.mean()),
                        "unseen_D_P_mean":float(m.loc[m.family.isin(["D","P"])].score.mean()),
                        "P4_L1":float(p4.official_ktc_score.iloc[0]),
                        "P4_FP1":int(p4.fp_class1_area_px.iloc[0]),
                        "P4_FP2":int(p4.fp_class2_area_px.iloc[0])})
    if not lf.empty:
        write_csv(OUT/"dev_levels_scores.csv",lf)
        write_csv(OUT/"dev_masks_scores.csv",mf)
        write_csv(OUT/"dev_per_seed.csv",summary)
        by_arm=pd.DataFrame(summary).groupby("arm").agg(
            n_seeds=("seed","size"),
            L1_mean=("L1_mean","mean"),L1_seed_sd=("L1_mean","std"),
            mean28=("mean28","mean"),arbitrary_mean=("arbitrary_mean","mean"),
            arbitrary_seed_sd=("arbitrary_mean","std"),
            seen_C_R_mean=("seen_C_R_mean","mean"),
            unseen_D_P_mean=("unseen_D_P_mean","mean"),
            P4_L1=("P4_L1","mean"),P4_FP2=("P4_FP2","mean")).reset_index()
        write_csv(OUT/"dev_by_arm.csv",by_arm)
        aggregate=(mf.groupby(["arm","phantom","k","family"])
                   .score.agg(["mean","std","count"]).reset_index())
        write_csv(OUT/"dev_by_phantom_k_family.csv",aggregate)
        plt.figure(figsize=(11,5))
        for arm in S_ARMS:
            q=mf[mf.arm.eq(arm)].groupby("k").score.mean()
            if len(q):
                plt.plot(q.index,q.to_numpy(),"o-",label=arm)
        plt.xlabel("Lost electrodes k")
        plt.ylabel("Mean official development KTC")
        plt.title("Phase S R1 arbitrary masks (development, not confirmatory)")
        plt.legend()
        plt.grid(alpha=.2)
        fig=plt.gcf()
        save_fig(fig,OUT/"fig_dev_masks.png")
    return summary


def s_report(train_states,gate_rows,h2,h2table,dev_summary, outputs):
    def mk_table(head, rows):
        return ("| "+" | ".join(head)+" |\n|"+"|".join(["---"]*len(head))+"|\n"+
                "\n".join("| "+" | ".join(map(str,r))+" |" for r in rows))
    def fmt(v):
        return "NA" if v is None or not np.isfinite(float(v)) else f"{float(v):.6f}"
    lines=["# Phase S: scale-up, H2 confirmation, real development", "",
           "## 1. Preregistration and restricted data", "",
           f"S_PREREG_V1 SHA256 `{S_PREREG_SHA}`. V2 training 100000. V1 validation 600 and test 600.",
           "Training arms S-CA (M1), S-B (B0), S-T (T1), seeds 42,43,44. 40 epochs.",
           "EvaluationData* was not accessed. Previous checkpoints/results remain frozen.", "",
           "## 2. Training completion", ""]
    lines += [mk_table(["Arm","Seed","Status","Val best","Best epoch"],
                       [[a,s,train_states[(a,s)]["status"],
                         fmt(train_states[(a,s)].get("val_best")),
                         train_states[(a,s)].get("best_epoch","NA")]
                        for a in S_ARMS for s in SEEDS]),"",
              "## 3. Simulation gates (V1 test, 600 samples × 168 masks)",""]
    lines += [mk_table(["Arm","Seed","Full KTC","rho","G2","G3a"],
                       [[r["arm"],r["seed"],fmt(r["full_data_mean"]),
                         fmt(r["spearman_rho"]),r["G2_pass"],r["G3a_pass"]]
                        for r in gate_rows]),""]
    for arm in S_ARMS:
        g=[r for r in gate_rows if r["arm"]==arm]
        if len(g):
            v=np.array([r["full_data_mean"] for r in g])
            lines.append(f"- {arm}: mean ± seed SD full-data KTC = "
                         f"{v.mean():.6f} ± {v.std(ddof=1):.6f}" if len(v)>1
                         else f"- {arm}: one available seed, full KTC {v.mean():.6f}; SD not available")
    lines += ["", "## 4. H2 confirmatory and descriptive analyses", "",
              f"S-CA H2a (G3a all 3 seeds): {h2.get('H2a_pass',False)}.",
              f"S-CA H2b (OED_D ΔR²≥0.05, pHolm<0.05): {h2.get('H2b_pass',False)}.",
              f"H2 confirmed (H2a AND H2b): {h2.get('H2_confirmed',False)}.",
              "OLS base: score ~ C(k) + N_valid; 10000 within-k descriptor permutations, seed 0.",
              "Holm m=3 (OED_D, log OED_A, inj_rank), LOFO CV gain.",
              "Primary excludes M121; with-M121 sensitivity, classical and S-CA−classical are descriptive.",""]
    if h2table is not None:
        sub=h2table[(h2table.target=="S-CA") &
                    (h2table.scenario=="without_M121")]
        lines += [mk_table(["Descriptor","ΔR²","pHolm","LOFO R² gain"],
                           [[r.descriptor,fmt(r.delta_R2),fmt(r.p_Holm),
                             fmt(r.LOFO_R2_gain)] for r in sub.itertuples(index=False)]),""]
    lines += ["## 5. R1 development (n=4 phantoms; NOT confirmatory)", ""]
    lines += [mk_table(["Arm","Seed","L1","Mean28","Arbitrary mean","Seen C/R","Unseen D/P","P4 L1","P4 FP2"],
                      [[r["arm"],r["seed"],fmt(r["L1_mean"]),fmt(r["mean28"]),
                        fmt(r["arbitrary_mean"]),fmt(r["seen_C_R_mean"]),
                        fmt(r["unseen_D_P_mean"]),fmt(r["P4_L1"]),r["P4_FP2"]]
                       for r in dev_summary]), ""]
    if dev_summary:
        lines += ["Dev per-phantom, per-k, per-family summary: `dev_by_phantom_k_family.csv`.",
                  "![S development mask mean](../04_runs/EAG_S_eval/fig_dev_masks.png)",""]
    lines += ["## 6. R1 parameter freeze", "",
              "V2 training means µ, σ (ddof 0) stored in `sim_moments_V2.npz`.",
              "All-four-phantom (not LOO) R1 parameters frozen in `r1_frozen_params_S.json`.",
              "S-CA remains the preregistered G4′ candidate; no post hoc selection.", "",
              "## 7. Scope", "",
              "M0b library used as preregistered. Prior amplitude validation limitation remains (6.78% vs 5% target).", "",
              "Sealed test not performed; G4′ preregistered separately; Director decides.", ""]
    return "\n".join(lines)


def main():
    started, t0=now(), time.perf_counter()
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args=parser.parse_args()
    hashes=s_preflight()
    if args.preflight:
        print("SE_PREFLIGHT_READY",flush=True)
        print("NO_FILES_MODIFIED",flush=True)
        return
    hard(torch.cuda.is_available(), "CUDA unavailable")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=False)
    result,err,status={},None,"HARD_STOP"
    try:
        ktc_preflight()
        inj,mpat,originals,truths=load_real()
        oncur=oncurrent(inj,mpat)
        infos=battery_info(inj,mpat)
        hard(len(infos)==168 and
             len([i for i in infos if i["canonical_mask_id"]=="M121" and i["N_valid"]==0])==1,
             "Battery M121 zero-channel mask missing")
        desc=s_descriptors(infos)
        ids=s_test_ids()
        found,train_states=s_eligible_runs(hashes)
        sim_inputs,sim_truths=s_sim_data(ids)
        engine=FastKTC()
        sim_scores={}
        gate_rows=[]
        gate_mapping={}
        for arm in S_ARMS:
            for seed in SEEDS:
                key=(arm,seed)
                if key not in found:
                    continue
                model=s_load_model(found[key],arm,seed)
                df=s_sim_battery(arm,seed,model,sim_inputs,sim_truths,
                                 ids,infos,oncur,engine)
                sim_scores[key]=df
                g=s_gates(df,arm,seed)
                gate_rows.append(g)
                gate_mapping[key]=g
                del model
                torch.cuda.empty_cache()
        if gate_rows:
            write_csv(OUT/"sim_gates.csv",gate_rows)
            gate_frame=pd.DataFrame(gate_rows)
            gate_aggregate=[]
            for arm, group in gate_frame.groupby("arm"):
                vals=group.full_data_mean.to_numpy(float)
                rho=group.spearman_rho.to_numpy(float)
                gate_aggregate.append({
                    "arm":arm, "n_seeds":len(vals),
                    "full_mean":float(vals.mean()),
                    "full_seed_sd":float(vals.std(ddof=1)) if len(vals)>1 else None,
                    "rho_mean":float(rho.mean()),
                    "rho_seed_sd":float(rho.std(ddof=1)) if len(rho)>1 else None,
                    "G2_pass_n":int(group.G2_pass.sum()),
                    "G3a_pass_n":int(group.G3a_pass.sum())})
            write_csv(OUT/"sim_gates_arm_summary.csv",gate_aggregate)
        print("SE_SIM_GATES_COMPLETE",flush=True)
        ids200=ids[:200]
        classical=s_load_classical(ids200,infos)
        h2table,h2=s_h2_results(sim_scores,classical,desc,ids200,gate_mapping)
        del classical,sim_truths,sim_inputs
        mu,sigma=s_moments_v2()
        z_all,prepared=s_corrected(originals,mu,sigma,oncur)
        fixed=dev_masks(inj,mpat)
        # Freeze from all four dev phantoms, regardless of arm completeness.
        frozen=s_freeze_r1(z_all,oncur,mu,sigma)
        levels,masks=[],[]
        for arm in S_ARMS:
            for seed in SEEDS:
                key=(arm,seed)
                if key not in found:
                    continue
                model=s_load_model(found[key],arm,seed)
                ls,ms=s_dev_one(model,arm,seed,prepared,truths,
                                fixed,infos,oncur,engine)
                levels.extend(ls)
                masks.extend(ms)
                del model
                torch.cuda.empty_cache()
        dev_summary=s_dev_summary(levels,masks) if levels else []
        if dev_summary:
            write_csv(OUT/"dev_summary.csv",dev_summary)
        print("SE_DEV_COMPLETE",flush=True)
        report=s_report(train_states,gate_rows,h2,h2table,dev_summary,{})
        atomic_text(REPORT,report)
        result={"status":"COMPLETE","primary_arm":"S-CA",
                "phase_M_recipe":"M1",
                "train_runs_evaluated":len(found),
                "sim_runs_scored":len(sim_scores),
                "sim_test_samples":600,"unique_masks":len(infos),
                "dev_level_rows":len(levels),"dev_arbitrary_mask_rows":len(masks),
                "h2":h2,"r1_frozen_sha256":sha256(OUT/"r1_frozen_params_S.json"),
                "sim_moments_sha256":sha256(OUT/"sim_moments_V2.npz"),
                "no_training":True,"sealed_test_performed":False}
        write_json(OUT/"s_result.json",result)
        status="COMPLETE"
    except Exception as e:
        err=f"{type(e).__name__}: {e}"
        print("SE_HARD_STOP="+err,flush=True)
        raise
    finally:
        output={p.name:sha256(p) for p in OUT.iterdir()
                if p.is_file() and p.name!="provenance.json"}
        write_json(OUT/"provenance.json",{
            "status":status,"error":err,"script":SCRIPT,
            "script_sha256":sha256(__file__),
            "prereg_sha256":S_PREREG_SHA,
            "input_sha256":hashes,"output_sha256":output,
            "report":"05_reports/S_SCALEUP.md",
            "report_sha256":sha256(REPORT) if REPORT.is_file() else None,
            "summary":result,"model_frozen_during_evaluation":True,
            "sealed_test_performed":False,"start_utc":started,
            "end_utc":now(),"wall_seconds":time.perf_counter()-t0})
    print(f"SE_REPORT_SHA256={sha256(REPORT)}",flush=True)
    print(f"SE_PROVENANCE_SHA256={sha256(OUT/'provenance.json')}",flush=True)
    print("SE_EXECUTION_COMPLETE",flush=True)


if __name__=="__main__":
    main()
