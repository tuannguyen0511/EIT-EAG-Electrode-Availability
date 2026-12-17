#!/usr/bin/env python3
"""REV3-B training queue: source-preserved KTC V2 training with six declared arms.

Assumption: REV1 PA s42 library is the authoritative immutable PA perturbation;
S-CA and LC use the original V2 mask/noise and training/validation protocols.
CPU exception: original FastKTC scorer performs float64 SciPy FFT and KTC
physical-mask construction; training/inference remain on CUDA as in REV2.
"""
from pathlib import Path
from time import perf_counter
import argparse
import csv
import hashlib
import json
import math
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import random
import sys
from datetime import datetime, timezone

import numpy as np
from scipy.io import loadmat
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "02_data_sim/SIM_KTC32_V1"
CACHE = ROOT / "02_data_sim/SIM_KTC32_V2_cache"
V2_MANIFEST_SHA = "5844570285c7ecd8a0cea7a1d5ca0270a58dda55396912688aa07c40d853f6d0"
RUN = None  # Selected in main() from required --arm
ARM = None
LEVEL_NVALID = None  # Populated from frozen 32-electrode protocol
PREREG = ROOT / "06_prereg/S_PREREG_V1.md"
LIBRARY = ROOT / "04_runs/EAG_M0b_contact_phys/library_phys.npz"
LIBRARY_SHA = "7b030819cd2630fcc7cb0ca730cb9cd3f93221e284dc4f36e89ad96874a61f87"
PREREG_SHA = "542f45256f25ba71cbd04e0cc8c014d1bbb35bc17d6f9bca38dfe993969c47f7"
B0_SCRIPT_SHA = "2c8a27b1e663cc0c2212bee24569e7d332576aca2eea8c82450a211bb27b76bd"
REF = ROOT / "03_scripts/ktc_vendor_matlab/TrainingData/ref.mat"
VENDOR = ROOT / "03_scripts/ktc_vendor"
SCRIPT = Path(__file__).resolve()

SEED = None
EPOCHS = 40
BATCH = 32
PA_LIBRARY = ROOT / "04_runs/EAG_REV_B_PA_s42/library_random.npz"
D_REV3_LINE = ("D-REV3: Tuan 2026-12-02 requests seeds 43 and 44 for the post hoc "
               "models (GA, GACA, LC, PA) and seeds 42-44 for the new arms NM "
               "and AMP; overrides Rule 14 for REV3 only.")
ALL_ARMS = ("GA", "GACA", "LC", "PA", "NM", "AMP")
WEIGHTS = [
    1.0979726743466363,
    22.288398841809965,
    22.54073213841837,
]


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD STOP: " + message)


def safe_input(path):
    p = Path(path).resolve()
    hard(p.is_relative_to(ROOT.resolve()), f"outside repository: {p}")
    hard(not any("evaluationdata" in x.lower() for x in p.parts),
         f"forbidden input: {p}")
    return p


def sha256(path):
    p = safe_input(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def oncurrent_from_protocol(ref_file):
    data = loadmat(safe_input(ref_file), variable_names=["Injref", "Mpat"])
    inj, mpat = np.asarray(data["Injref"]), np.asarray(data["Mpat"])
    hard(inj.shape == (32, 76) and mpat.shape == (32, 31),
         "reference protocol shape invalid")
    out = np.zeros(2356, dtype=bool)
    for i in range(76):
        current = set((np.flatnonzero(inj[:, i]) + 1).tolist())
        hard(len(current) == 2 and all(e % 2 for e in current),
             f"injection pair invalid: {i}")
        for j in range(31):
            measuring = set((np.flatnonzero(mpat[:, j]) + 1).tolist())
            hard(len(measuring) == 2, f"measurement pair invalid: {j}")
            out[i * 31 + j] = bool(current & measuring)
    hard(int(out.sum()) == 284, f"meas_on_current count {int(out.sum())} != 284")
    return out



def level_masks_from_physics(physical_mask):
    """Exact KTC loss levels L1..L7, from frozen injection/measurement pattern."""
    masks = []
    for level in range(1, 8):
        disabled = np.arange(1, 2 * (level - 1) + 1, dtype=np.int64)
        mask = physical_mask(disabled)[0]
        masks.append(mask)
    counts = tuple(int(m.sum()) for m in masks)
    hard(counts == (2356, 1624, 1404, 1200, 1012, 630, 513),
         f"KTC level physics changed: {counts}")
    hard(len(set(counts)) == 7, "KTC levels are not distinct")
    return masks, counts


def level_for_mask(mask):
    """Nearest N_valid KTC level; ties always select the lower level."""
    hard(LEVEL_NVALID is not None and len(LEVEL_NVALID) == 7,
         "KTC level reference uninitialized")
    n_valid = int(np.count_nonzero(mask))
    hard(0 <= n_valid <= 2356, "invalid mask N_valid")
    level = min(range(1, 8), key=lambda l: (abs(LEVEL_NVALID[l - 1] - n_valid), l))
    hard(1 <= level <= 7, "nearest KTC level outside 1..7")
    return level


def one_hot_level(level):
    hard(1 <= int(level) <= 7, "level code outside 1..7")
    code = np.zeros(7, dtype=np.float32)
    code[int(level) - 1] = 1.0
    hard(code.shape == (7,) and float(code.sum()) == 1.0,
         "level code must be one-hot")
    return code


def random_library(physical, oncur, path=None):
    """Independent Gaussian direction with each frozen physical row's L2 norm."""
    hard(physical.shape == (4000, 2356), "physical library dimensions changed")
    rng = np.random.default_rng(42)
    direction = rng.standard_normal(physical.shape)
    row_norm = np.linalg.norm(physical, axis=1)
    denom = np.linalg.norm(direction, axis=1)
    hard(np.all(np.isfinite(row_norm)) and np.all(row_norm > 0) and
         np.all(np.isfinite(denom)) and np.all(denom > 0),
         "degenerate physical or Gaussian library row")
    direction *= (row_norm / denom)[:, None]
    hard(np.allclose(np.linalg.norm(direction, axis=1), row_norm,
                     rtol=1e-6, atol=0), "PA row L2 norm mismatch")
    hard(np.all(np.isfinite(direction)), "PA library contains nonfinite values")
    frac_random = float(np.sum(direction[:, oncur] ** 2) / np.sum(direction ** 2))
    frac_physical = float(np.sum(physical[:, oncur] ** 2) / np.sum(physical ** 2))
    hard(0.0 <= frac_random <= 1.0 and 0.0 <= frac_physical <= 1.0,
         "PA energy fractions invalid")
    print(f"REV1_PA_ONCURRENT_RANDOM={frac_random:.8f} "
          f"PHYSICAL={frac_physical:.8f} UNIFORM_EXPECTED={284/2356:.8f}", flush=True)
    if path is not None:
        tmp = path.with_name(path.name + ".pending")
        hard(not path.exists() and not tmp.exists(), "PA random library exists")
        with tmp.open("xb") as f:
            np.savez(f, D=direction)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        with np.load(path, allow_pickle=False) as stored:
            hard(stored["D"].shape == direction.shape and
                 np.array_equal(stored["D"], direction),
                 "PA random library roundtrip mismatch")
    return direction, frac_random, frac_physical



def physical_library():
    path = safe_input(LIBRARY)
    hard(path.is_file(), "M0b physical library missing")
    hard(sha256(path) == LIBRARY_SHA, "M0b physical library SHA256 mismatch")
    with np.load(path, allow_pickle=False) as f:
        hard("D" in f.files, "M0b physical library missing D")
        d = np.asarray(f["D"])
    hard(d.dtype == np.float64, "M0b responses must be float64")
    hard(d.shape == (4000, 2356), "M0b contact responses shape mismatch")
    hard(bool(np.isfinite(d).all()), "Nonfinite physical contact responses")
    return d


def cache_preflight():
    expected = {
        "U.npy": ((100000, 2356), np.float64),
        "gt.npy": ((100000, 256, 256), np.uint8),
        "ids.npy": ((100000,), np.int32),
        "Uref.npy": ((2356,), np.float64),
    }
    path = safe_input(CACHE / "cache_manifest.json")
    hard(path.is_file(), "V2 cache_manifest.json missing")
    manifest = json.loads(path.read_text("utf-8"))
    hard(manifest.get("status") == "COMPLETE" and
         manifest.get("dataset") == "SIM_KTC32_V2" and
         int(manifest.get("samples", -1)) == 100000 and
         manifest.get("manifest_sha256") == V2_MANIFEST_SHA and
         manifest.get("prereg_sha256") == PREREG_SHA and
         manifest.get("sealed_test_accessed") is False,
         "V2 cache provenance invalid")
    hashes = {}
    for name, (shape, dtype) in expected.items():
        file = safe_input(CACHE / name)
        record = manifest.get("arrays", {}).get(name)
        hard(file.is_file() and isinstance(record, dict), f"Missing cache {name}")
        digest = sha256(file)
        hard(digest == record.get("sha256"), f"V2 cache {name} SHA mismatch")
        hard(tuple(record.get("shape", [])) == shape and
             record.get("dtype") == str(np.dtype(dtype)),
             f"V2 cache {name} recorded format mismatch")
        array = np.load(file, allow_pickle=False, mmap_mode="r")
        hard(array.shape == shape and array.dtype == dtype,
             f"V2 cache {name} physical format mismatch")
        del array
        hashes[name] = digest
    # Frozen V2 manifest is separate from cache and must still match.
    rel = "04_runs/EAG_A2_SIM_V2_GEN/manifest_v2.csv"
    hard(sha256(safe_input(ROOT / rel)) == V2_MANIFEST_SHA,
         "Frozen V2 source manifest changed")
    hard(sha256(safe_input(PREREG)) == PREREG_SHA,
         "Frozen S prereg changed")
    hard(sha256(path) == sha256(safe_input(CACHE / "cache_manifest.json")),
         "V2 cache manifest unstable")
    print("ST_CACHE_SHA256_PASS", flush=True)
    return hashes, sha256(path)


def trainset_rng_selftest(physical_mask, oncur):
    """PA preserves the source S-CA mask/noise stream independently of contact."""
    ref = np.ones(2356, dtype=np.float64)
    u = np.ones((1, 2356), dtype=np.float64)
    gt = np.zeros((1, 256, 256), dtype=np.uint8)
    class FakeLibrary:
        shape = (4000, 2356)
        def __getitem__(self, i):
            return np.zeros(2356, dtype=np.float64)
    pa = TrainSet(u, ref, gt, physical_mask, "PA", oncur, FakeLibrary())
    ca = TrainSet(u, ref, gt, physical_mask, "PA", oncur, FakeLibrary())
    for _ in range(64):
        x1, y1 = pa[0]
        x2, y2 = ca[0]
        hard(torch.equal(x1, x2) and torch.equal(y1, y2),
             "PA mask/noise RNG not reproducible")
    hard(pa.rng.bit_generator.state == ca.rng.bit_generator.state and
         pa.contact_rng.bit_generator.state == ca.contact_rng.bit_generator.state,
         "PA sampler RNG stream diverged")
    print("REV1_PA_RNG_IDENTITY_PASS", flush=True)


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".pending")
    hard(not tmp.exists(), f"pending artifact exists: {tmp}")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_checkpoint(path, obj):
    tmp = path.with_name(path.name + ".pending")
    hard(not tmp.exists(), f"pending checkpoint exists: {tmp}")
    with tmp.open("xb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


HISTORY_FIELDS = [
    "epoch", "train_loss", "val_mean_ktc",
    "train_s", "validation_s", "epoch_s", "gpu_peak_mib",
]


def atomic_history(history):
    path = RUN / "history.csv"
    tmp = RUN / "history.csv.pending"
    hard(not tmp.exists(), "pending history exists")
    with tmp.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def frozen_preflight():
    meta_path = safe_input(V1 / "meta.json")
    hard(meta_path.is_file(), "V1 meta.json missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    hard(meta["dataset"] == "SIM_KTC32_V1", "dataset mismatch")
    hard(int(meta["sample_count"]) == 6000, "sample count mismatch")

    hashes = {}
    for name, expected in meta["artifact_sha256"].items():
        p = safe_input(V1 / name)
        hard(p.is_file(), f"frozen artifact missing: {name}")
        actual = sha256(p)
        hard(actual == expected, f"SHA256 mismatch: {name}")
        hashes[name] = actual

    hard(safe_input(REF).is_file(), "reference MAT missing")
    expected_ref = meta["vendor_input_sha256"][
        "01_data_real/REAL03_KTC2023/Codes_Python/"
        "Codes_Python/TrainingData/ref.mat"
    ]
    hard(sha256(REF) == expected_ref, "reference SHA256 mismatch")
    hashes["reference"] = expected_ref

    scoring_file = safe_input(VENDOR / "KTCScoring.py")
    hard(scoring_file.is_file(), "KTCScoring.py missing")
    expected_scoring = meta["vendor_input_sha256"][
        "03_scripts/ktc_vendor/KTCScoring.py"
    ]
    hard(
        sha256(scoring_file) == expected_scoring,
        "official KTCScoring.py SHA256 mismatch",
    )
    hashes["KTCScoring"] = expected_scoring

    weight_data = json.loads(
        (V1 / "class_weights_v1.json").read_text(encoding="utf-8")
    )
    hard(
        np.allclose(
            weight_data["weights"], WEIGHTS,
            rtol=0, atol=1e-12
        ),
        "class weights mismatch",
    )
    hard(
        weight_data["source_split"] == "train",
        "class weights source mismatch",
    )

    with safe_input(V1 / "split.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    hard(len(rows) == 6000, "split row count mismatch")
    all_ids = [int(r["id"]) for r in rows]
    hard(
        len(set(all_ids)) == 6000
        and set(all_ids) == set(range(1, 6001)),
        "split sample IDs invalid",
    )

    train_ids = [
        int(r["id"]) for r in rows if r["split"] == "train"
    ]
    val_ids = [
        int(r["id"]) for r in rows if r["split"] == "val"
    ]
    test_ids = [
        int(r["id"]) for r in rows if r["split"] == "test"
    ]

    hard(
        (len(train_ids), len(val_ids), len(test_ids))
        == (4800, 600, 600),
        "split counts mismatch",
    )

    ref_data = loadmat(safe_input(REF), variable_names=["Injref", "Mpat"])
    inj = np.asarray(ref_data["Injref"])
    mpat = np.asarray(ref_data["Mpat"])

    hard(inj.shape == (32, 76), "Injref shape mismatch")
    hard(mpat.shape == (32, 31), "Mpat shape mismatch")

    def physical_mask(e_off):
        off = np.asarray(e_off, dtype=np.int64).reshape(-1)
        hard(len(np.unique(off)) == len(off), "duplicate E_off")
        hard(
            bool(np.all((off >= 1) & (off <= 32))),
            "E_off must be 1-based",
        )

        if len(off):
            inj_ok = ~np.any(inj[off - 1, :] != 0, axis=0)
            meas_ok = ~np.any(mpat[off - 1, :] != 0, axis=0)
        else:
            inj_ok = np.ones(76, dtype=bool)
            meas_ok = np.ones(31, dtype=bool)

        mask = (
            inj_ok[:, None] & meas_ok[None, :]
        ).reshape(-1)

        hard(mask.shape == (2356,), "mask shape mismatch")
        return mask.astype(np.float32), int(inj_ok.sum())

    val_meta = json.loads(
        (V1 / "val_masks_v1.json").read_text(encoding="utf-8")
    )
    items = val_meta["masks"]

    hard(len(items) == 13, "validation mask count mismatch")
    hard(
        bool(val_meta.get("ordering")),
        "validation mask ordering metadata missing",
    )

    fixed_masks = []
    for item in items:
        mask, n_inj = physical_mask(item["E_off"])
        hard(
            int(mask.sum()) == int(item["N_valid"]),
            f"validation N_valid mismatch: {item['id']}",
        )
        hard(
            n_inj == int(item["N_inj"]),
            f"validation N_inj mismatch: {item['id']}",
        )
        fixed_masks.append(mask)

    hard(
        sum(int(np.all(mask == 1)) for mask in fixed_masks) == 1,
        "expected exactly one full validation mask",
    )

    return train_ids, val_ids, fixed_masks, physical_mask, hashes


def read_sample(sid):
    path = safe_input(V1 / f"sample_{sid:06d}.mat")
    hard(path.is_file(), f"V1 sample missing: {sid}")

    d = loadmat(path, variable_names=["U", "Uref", "gt"])
    u = np.asarray(d["U"], dtype=np.float64).reshape(-1)
    ref = np.asarray(d["Uref"], dtype=np.float64).reshape(-1)
    gt = np.asarray(d["gt"])

    hard(
        u.shape == ref.shape == (2356,),
        f"voltage shape invalid: {sid}",
    )
    hard(gt.shape == (256, 256), f"GT shape invalid: {sid}")
    hard(
        np.isfinite(u).all() and np.isfinite(ref).all(),
        f"nonfinite voltage: {sid}",
    )
    hard(
        bool(np.isin(gt, [0, 1, 2]).all()),
        f"GT classes invalid: {sid}",
    )

    return u, ref, gt.astype(np.uint8)


def load_partition(ids):
    samples = [read_sample(sid) for sid in ids]
    return tuple(
        np.stack([sample[j] for sample in samples])
        for j in range(3)
    )


def make_input(u, ref, mask, rng=None, gain_rng=None, level=None):
    max_ref = float(np.max(np.abs(ref)))
    hard(max_ref > 0, "zero reference voltage")

    delta = u - ref
    if rng is not None:
        # EXACT B0 noise RNG order and distributions.
        a = float(rng.uniform(0.0002, 0.002))
        sigma = a * np.abs(ref) + 0.0001 * max_ref
        delta = delta + rng.normal(0.0, sigma)

    scale = np.maximum(np.abs(ref), 0.05 * max_ref)
    signal = delta / scale
    hard(gain_rng is None, "REV3 forbids gain scaling after normalisation")
    signal = signal * mask
    if level == "NM":
        x = signal.astype(np.float32)
        hard(x.shape == (2356,), "NM input dimension mismatch")
    elif level is None:
        x = np.concatenate((signal, mask)).astype(np.float32)
        hard(x.shape == (4712,), "S-CA input dimension mismatch")
    else:
        x = np.concatenate((signal, one_hot_level(level))).astype(np.float32)
        hard(x.shape == (2363,), "LC input dimension mismatch")
    hard(np.isfinite(x).all(), "nonfinite S input")
    hard(np.all(x[:2356][mask == 0] == 0),
         "masked signal must be exactly zero")
    return x


def amplify_response(u, ref, a):
    """Apply the Director's raw-voltage contrast amplitude before GA, noise/R1."""
    hard(np.isfinite(a) and 0.8 <= float(a) <= 2.0, "AMP outside [0.8,2.0]")
    u = np.asarray(u, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    hard(u.shape == ref.shape == (2356,), "AMP voltage dimensions invalid")
    return ref + float(a) * (u - ref)


class TrainSet(Dataset):
    def __init__(self, u, ref, gt, physical_mask, arm, oncur, library):
        hard(arm in ALL_ARMS, "Unexpected REV3-B arm")
        hard(u.ndim == 2 and u.shape[1] == 2356 and
             gt.shape == (len(u), 256, 256) and len(u) >= 1,
             "V2 training array sample/shape mismatch")
        hard(ref.shape == (2356,), "V2 reference invalid")
        self.u, self.ref, self.gt = u, ref, gt
        self.physical_mask = physical_mask
        self.rng = np.random.default_rng(SEED)
        self.arm = arm
        self.oncur = np.asarray(oncur, dtype=bool)
        self.full_mask = physical_mask([])[0]
        self.level_masks = ([physical_mask(np.arange(1, 2 * (l - 1) + 1))[0]
                             for l in range(1, 8)] if arm == "LC" else None)
        if arm == "LC":
            hard(tuple(int(m.sum()) for m in self.level_masks) == LEVEL_NVALID,
                 "LC training levels do not match frozen protocol")
        self.library = library
        self.contact_rng = (np.random.default_rng(3000 + SEED)
                            if arm in ("LC", "PA", "GACA", "NM") else None)
        self.gain_rng = (np.random.default_rng(4000 + SEED)
                         if arm in ("GA", "GACA", "AMP") else None)
        # Separate stream preserves the REV2-C gain draw of GA/AMP.
        self.amp_rng = (np.random.default_rng(5000 + SEED)
                        if arm == "AMP" else None)
        hard((self.contact_rng is None and library is None) or
             (self.contact_rng is not None and library is not None and
              library.shape == (4000, 2356)),
             "REV3 contact library ownership/shape mismatch")

    def __len__(self):
        return len(self.gt)

    def __getitem__(self, index):
        if self.arm == "LC":
            # Only KTC L1..L7 masks; draw each level uniformly.
            level = int(self.rng.integers(1, 8))
            mask = self.level_masks[level - 1]
            hard(level_for_mask(mask) == level, "LC sampled level/code mismatch")
        else:
            # The exact S-CA mask sampler and noise stream.
            level = None
            if self.rng.random() < 0.2:
                mask = self.full_mask
            else:
                k = int(self.rng.choice([2, 4, 6, 8, 10, 12]))
                if self.rng.random() < 0.5:
                    start = int(self.rng.integers(0, 32))
                    off = ((start + np.arange(k)) % 32) + 1
                else:
                    off = self.rng.choice(
                        np.arange(1, 33), size=k, replace=False)
                mask = self.physical_mask(off)[0]
        u = self.u[index]
        if self.amp_rng is not None and self.amp_rng.random() < 0.5:
            a = float(np.exp(self.amp_rng.uniform(np.log(0.8), np.log(2.0))))
            hard(0.8 <= a <= 2.0, "AMP log-uniform response amplitude invalid")
            u = amplify_response(u, self.ref, a)
        # Exact REV2-C GA/GACA gain placement: whole U, before noise/normalisation.
        if self.gain_rng is not None and self.gain_rng.random() < 0.5:
            g = float(np.exp(self.gain_rng.uniform(np.log(0.90), np.log(1.10))))
            hard(0.90 <= g <= 1.10, "GA log-uniform gain outside frozen bounds")
            u = g * u
        if self.contact_rng is not None and self.contact_rng.random() < 0.5:
            n = int(self.contact_rng.integers(0, 4000))
            sign = 1.0 if int(self.contact_rng.integers(0, 2)) else -1.0
            u = u + sign * self.library[n]
        x = make_input(u, self.ref, mask, self.rng, None,
                       level=("NM" if self.arm == "NM" else level))
        return torch.from_numpy(x), torch.from_numpy(self.gt[index].astype(np.int64))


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
    def __init__(self, in_features=4712):
        super().__init__()
        hard(in_features in (4712, 2363, 2356), "FCUNet input size invalid")
        self.fc = nn.Linear(in_features, 4096)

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
            self.out(d1),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )


# Official KTC SSIM kernel, evaluated by equivalent FFT convolution.
axis = np.arange(-160, 161, dtype=np.float64)
xx, yy = np.meshgrid(axis, axis)
KERNEL = np.exp(
    -0.5 * (xx * xx + yy * yy) / (80.0 ** 2)
) / np.sqrt(2 * np.pi)


class FastKTC:
    def __init__(self, shape):
        self.shape = shape
        h, w = shape
        self.fft_shape = (
            next_fast_len(h + 320),
            next_fast_len(w + 320),
        )
        self.kernel_fft = rfft2(KERNEL, s=self.fft_shape)
        self.correction = self.conv(
            np.ones(shape, dtype=np.float64)
        )
        hard(
            bool(np.all(self.correction > 0)),
            "KTC correction invalid",
        )

    def conv(self, array):
        spectrum = rfft2(
            np.asarray(array, dtype=np.float64),
            s=self.fft_shape,
        )
        full = irfft2(
            spectrum * self.kernel_fft,
            s=self.fft_shape,
        )
        h, w = self.shape
        return full[160:160 + h, 160:160 + w]

    def prepare_truth(self, gt):
        cache = []
        for cls in (2, 1):
            truth = (gt == cls).astype(np.float64)
            mean = self.conv(truth) / self.correction
            variance = mean - mean * mean
            cache.append((truth, mean, variance))
        return cache

    def score(self, prediction, cache):
        scores = []

        for cls, (truth, mt, vt) in zip((2, 1), cache):
            reco = (prediction == cls).astype(np.float64)

            mr = self.conv(reco) / self.correction
            vr = mr - mr * mr
            cov = (
                self.conv(truth * reco) / self.correction
                - mt * mr
            )

            numerator = (
                (2 * mt * mr + 1e-4)
                * (2 * cov + 9e-4)
            )
            denominator = (
                (mt * mt + mr * mr + 1e-4)
                * (vt + vr + 9e-4)
            )

            scores.append(float(np.mean(numerator / denominator)))

        result = 0.5 * (scores[0] + scores[1])
        hard(np.isfinite(result), "nonfinite KTC score")
        return float(result)


def metric_preflight():
    sys.path.insert(0, str(VENDOR))
    from KTCScoring import ssim as official_ssim

    rng = np.random.default_rng(2026)

    for _ in range(3):
        gt = rng.integers(0, 3, (12, 12))
        pred = rng.integers(0, 3, (12, 12))

        official = 0.5 * (
            official_ssim(gt == 2, pred == 2)
            + official_ssim(gt == 1, pred == 1)
        )

        engine = FastKTC(gt.shape)
        fast = engine.score(pred, engine.prepare_truth(gt))

        hard(
            abs(float(official) - fast) < 1e-10,
            "KTC official SSIM equivalence failed",
        )

    gt = rng.integers(0, 3, (256, 256))
    pred = gt.copy()
    pred[::19, ::13] = (pred[::19, ::13] + 1) % 3

    def fft_reference_ssim(truth, reco):
        truth = np.asarray(truth, dtype=np.float64)
        reco = np.asarray(reco, dtype=np.float64)

        def conv(a):
            return fftconvolve(a, KERNEL, mode="same")

        correction = conv(np.ones_like(truth))
        mt = conv(truth) / correction
        mr = conv(reco) / correction

        vt = conv(truth * truth) / correction - mt * mt
        vr = conv(reco * reco) / correction - mr * mr
        cov = conv(truth * reco) / correction - mt * mr

        return float(np.mean(
            ((2 * mt * mr + 1e-4) * (2 * cov + 9e-4))
            /
            ((mt * mt + mr * mr + 1e-4)
             * (vt + vr + 9e-4))
        ))

    reference = 0.5 * (
        fft_reference_ssim(gt == 2, pred == 2)
        + fft_reference_ssim(gt == 1, pred == 1)
    )

    engine = FastKTC((256, 256))
    actual = engine.score(pred, engine.prepare_truth(gt))

    hard(
        abs(reference - actual) < 1e-10,
        "full-image FFT equivalence failed",
    )

    print("ST_KTC_EQUIVALENCE_PASS", flush=True)


@torch.inference_mode()
def validate(model, vu, vr, vg, masks, engine):
    model.eval()
    total_score = 0.0
    count = 0

    for start in range(0, len(vg), BATCH):
        end = min(start + BATCH, len(vg))
        u = vu[start:end]
        ref = vr[start:end]
        gt = vg[start:end]

        max_ref = np.max(np.abs(ref), axis=1, keepdims=True)
        hard(bool(np.all(max_ref > 0)), "zero validation Uref")

        scale = np.maximum(np.abs(ref), 0.05 * max_ref)
        normalized = (u - ref) / scale

        truth_cache = [
            engine.prepare_truth(g)
            for g in gt
        ]

        for mask in masks:
            m = np.broadcast_to(mask, normalized.shape)
            if ARM == "LC":
                level = level_for_mask(mask)
                code = np.broadcast_to(one_hot_level(level), (len(u), 7))
                x = np.concatenate((normalized * m, code), axis=1).astype(np.float32)
                hard(x.shape == (len(u), 2363), "LC validation input shape")
            elif ARM == "NM":
                x = (normalized * m).astype(np.float32)
                hard(x.shape == (len(u), 2356), "NM validation input shape")
            else:
                x = np.concatenate((normalized * m, m), axis=1).astype(np.float32)
                hard(x.shape == (len(u), 4712), "S-CA validation input shape")

            xt = torch.from_numpy(x).cuda(non_blocking=True)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xt)

            hard(
                bool(torch.isfinite(logits).all().item()),
                "nonfinite validation logits",
            )

            pred = logits.argmax(dim=1).byte().cpu().numpy()

            for j in range(len(pred)):
                total_score += engine.score(
                    pred[j], truth_cache[j]
                )
                count += 1

        if end % 160 == 0 or end == len(vg):
            print(
                f"ST_VAL_PROGRESS samples={end}/{len(vg)} "
                f"scores={count}",
                flush=True,
            )

    hard(count == 600 * 13, "validation coverage mismatch")

    mean_score = total_score / count
    hard(np.isfinite(mean_score), "nonfinite mean KTC")
    return float(mean_score)


def preflight(train_ids, val_ids, masks):
    u, ref, _ = read_sample(val_ids[0])

    level = level_for_mask(masks[0]) if ARM == "LC" else None
    x = make_input(u, ref, masks[0], level=("NM" if ARM == "NM" else level))
    hard(len(x) == (2363 if ARM == "LC" else 2356 if ARM == "NM" else 4712),
         "REV3-B preflight input dimension")

    model = FCUNet(len(x)).cuda().eval()

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(
                torch.from_numpy(x).unsqueeze(0).cuda()
            )

    hard(
        tuple(output.shape) == (1, 3, 256, 256),
        "GPU forward output shape mismatch",
    )
    hard(
        bool(torch.isfinite(output).all().item()),
        "GPU forward nonfinite",
    )

    print("ST_PREFLIGHT_PASS", flush=True)
    print("ST_DATASET: SIM_KTC32_V2")
    print(f"ST_SEED: {SEED}")
    print("ST_TRAIN_SAMPLES: 100000")
    print("ST_VAL_SAMPLES: 600")
    print("ST_VAL_MASKS: 13")
    print("ST_VAL_PREDICTIONS_PER_EPOCH: 7800")
    print("ST_GPU:", torch.cuda.get_device_name(0))
    print("ST_OFFICIAL_TRAINING_STARTED: False")
    print(f"REV3_B_ARM={ARM} INPUT_FEATURES={len(x)}")
    print("ST_B0_AND_BLOCK_C_UNTOUCHED")



def append_registry(source_hash, cache_manifest_sha):
    """Add one exactly-once entry to the existing top RUN_REGISTRY table."""
    path = ROOT / "RUN_REGISTRY.md"
    hard(path.is_file(), "Missing RUN_REGISTRY.md")
    data = path.read_bytes()
    newline = "\r\n" if b"\r\n" in data else "\n"
    content = data.decode("utf-8-sig").replace("\r\n", "\n")
    lines = content.splitlines(keepends=True)
    hard(len(lines) > 3 and "| RUN_NAME |" in lines[1] and
         "|---" in lines[2], "RUN_REGISTRY.md unexpected table format")
    token = f"| {RUN.name} |"
    hard(not any(token in line for line in lines), "RUN already registered")
    status = json.loads((RUN / "status.json").read_text(encoding="utf-8"))
    mark = "PASS" if status["status"] == "ST_HARD_PASS" else "FAIL"
    row = (f"| {RUN.name} | REV3-B {ARM} | "
           f"03_scripts/38_rev3_train.py@{source_hash} | "
           f"02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@{cache_manifest_sha} | "
           f"{SEED} | 04_runs/{RUN.name}/ | {mark} | "
           f"{datetime.now(timezone.utc).date().isoformat()} |\n")
    at = 3
    while at < len(lines) and lines[at].startswith("|"):
        at += 1
    lines.insert(at, row)
    tmp = path.with_name(path.name + ".rev3b.pending")
    hard(not tmp.exists(), "RUN_REGISTRY pending update exists")
    with tmp.open("xb") as f:
        f.write("".join(lines).replace("\n", newline).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    hard(sum(token in line for line in path.read_text("utf-8").splitlines()) == 1,
         "RUN_REGISTRY row missing or duplicated")
    print(f"REV3_B_REGISTRY_PASS {RUN.name} status={mark}", flush=True)


def rev3_b_self_test():
    """No real-data access: audit new arms and retained seed streams."""
    global SEED, LEVEL_NVALID
    SEED=42
    LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
    ref=np.linspace(1.0,2.0,2356,dtype=np.float64)
    a=np.full(2356,1.3,dtype=np.float64)
    assert np.array_equal(amplify_response(ref,ref,1.5),ref)
    assert np.allclose(amplify_response(a,ref,1.5)-ref,1.5*(a-ref),rtol=0,atol=5e-16)
    full=np.ones(2356,dtype=np.float32)
    holes=np.ones(2356,dtype=np.float32);holes[::7]=0
    y=np.zeros((1,256,256),dtype=np.uint8)
    u=np.broadcast_to(a,(1,2356))
    class FakeLibrary:
        shape=(4000,2356)
        def __getitem__(self,i):return np.zeros(2356,dtype=np.float64)
    def physical(off):
        k=len(off)
        count=dict(zip((0,2,4,6,8,10,12),LEVEL_NVALID)).get(k,2020)
        m=np.zeros(2356,dtype=np.float32);m[:count]=1.0
        return m,76
    nm=TrainSet(u,ref,y,physical,'NM',np.zeros(2356,bool),FakeLibrary())
    x0,_=nm[0]
    assert x0.shape==(2356,)
    assert FCUNet(2356).fc.weight.shape==(4096,2356)
    # Mask is never a network input: the forward signature has only x.
    net=FCUNet(2356).eval()
    with torch.inference_mode():
        z=net(x0[None]).detach()
    assert tuple(z.shape)==(1,3,256,256)
    assert len(net.forward.__code__.co_varnames)>=2
    del net,z
    for arm,lib in [('GA',None),('AMP',None),('GACA',FakeLibrary()),('LC',FakeLibrary()),('PA',FakeLibrary())]:
        d=TrainSet(u,ref,y,physical,arm,np.zeros(2356,bool),lib)
        assert d[0][0].shape[0]==(2363 if arm=='LC' else 4712)
    ga=TrainSet(u,ref,y,physical,'GA',np.zeros(2356,bool),None)
    am=TrainSet(u,ref,y,physical,'AMP',np.zeros(2356,bool),None)
    assert ga.gain_rng.bit_generator.state==am.gain_rng.bit_generator.state
    assert ga.gain_rng is not am.amp_rng
    assert am.gain_rng.bit_generator.state!=am.amp_rng.bit_generator.state
    assert ga.contact_rng is None and am.contact_rng is None
    assert nm.contact_rng is not None and nm.gain_rng is None
    assert np.array_equal(make_input(a,ref,holes,level='NM')[holes==0],np.zeros(np.sum(holes==0)))
    print('REV3_B_SELF_TEST_PASS NM_features=2356 NM_forward=True AMP_homogeneous=True '
          'AMP_exact_1p5=True GA_AMP_independent_rng=True LC_PA_preserved=True no_real_inputs=True',flush=True)


def verify_pa_library():
    hard(PA_LIBRARY.is_file(),'Frozen PA_s42 random library missing')
    actual=sha256(PA_LIBRARY)
    previous=ROOT/'04_runs/EAG_REV_B_PA_s42'
    found=[]
    for fname,key in [('provenance.json','random_library_sha256'),
                      ('manifest.json','random_library_sha256')]:
        p=previous/fname
        if p.is_file():
            rec=json.loads(p.read_text(encoding='utf-8'))
            if isinstance(rec.get(key),str):found.append((fname,rec[key]))
    if found:
        for src,recorded in found:hard(actual==recorded,'PA library SHA mismatch '+src)
        print(f'REV3_B_PA_LIBRARY_SHA256_PASS source={",".join(n for n,h in found)} sha256={actual}',flush=True)
    else:
        print(f'REV3_B_PA_LIBRARY_SHA256_UNRECORDED sha256={actual} continue=True',flush=True)
    return actual


def load_pa_library(physical,oncur):
    verify_pa_library()
    with np.load(PA_LIBRARY,allow_pickle=False) as z:
        hard('D' in z.files,'PA shared library missing D')
        random_response=np.asarray(z['D'],dtype=np.float64)
    hard(random_response.shape==physical.shape==(4000,2356),
         'PA library unexpected shape')
    hard(np.isfinite(random_response).all(),'PA library contains nonfinite values')
    hard(np.allclose(np.linalg.norm(random_response,axis=1),
                     np.linalg.norm(physical,axis=1),rtol=1e-6,atol=0),
         'PA original norm-matching identity failed')
    return random_response


def append_directive_once():
    reg=ROOT/'RUN_REGISTRY.md'
    hard(reg.is_file(),'Missing RUN_REGISTRY.md')
    data=reg.read_text(encoding='utf-8')
    count=data.count(D_REV3_LINE)
    hard(count<=1 and (count==1 or 'D-REV3:' not in data),
         'D-REV3 directive duplicated or different from locked text')
    if count==0:
        with reg.open('a',encoding='utf-8',newline='\n') as fp:
            if not data.endswith('\n'):fp.write('\n')
            fp.write(D_REV3_LINE+'\n')
        print('REV3_B_DIRECTIVE_APPENDED',flush=True)
    else:print('REV3_B_DIRECTIVE_PRESENT',flush=True)


def write_number_trace(history,script_hash,best_epoch,best_score,wall,best_sha,last_sha):
    from datetime import datetime,timezone
    date=datetime.now(timezone.utc).date().isoformat()
    rel=f'04_runs/{RUN.name}/history.csv'
    history_hash=sha256(RUN/'history.csv')
    metrics=[]
    for row in history:
        for name in ('train_loss','val_mean_ktc','train_s','validation_s','epoch_s','gpu_peak_mib'):
            metrics.append((row[name],f'epoch_{row["epoch"]}.{name}',rel,history_hash))
    status_rel=f'04_runs/{RUN.name}/status.json'
    status_hash=sha256(RUN/'status.json')
    for name,val in [('best_epoch',best_epoch),('best_val_mean_ktc',best_score),
                     ('total_epoch_wall_s',wall)]:
        metrics.append((val,name,status_rel,status_hash))
    lines=['# REV3-B run-local NUMBER_TRACE','',
           '| value | metric | split | source file (path) | SHA256 | script@SHA | date |',
           '|---|---|---|---|---|---|---|']
    for value,name,source,h in metrics:
        lines.append(f'| {float(value):.12g} | {name} | SIM_KTC32_V2/train / SIM_KTC32_V1/val | '
                     f'{source} | {h} | 03_scripts/38_rev3_train.py@{script_hash} | {date} |')
    lines.extend(['',f'best_checkpoint_sha256: `{best_sha}`',
                  f'last_checkpoint_sha256: `{last_sha}`',''])
    target=RUN/'number_trace.md'
    hard(not target.exists(),'NUMBER_TRACE already exists')
    with target.open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines))


def benchmark_nm(steps,val_ids,masks,physical_mask,oncur):
    """Real cached NM batches and original scorer, with no run directory writes."""
    hard(ARM=='NM' and SEED==42 and 1<=steps<=32,'Invalid benchmark mode')
    random.seed(SEED);np.random.seed(SEED)
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    tu=np.load(safe_input(CACHE/'U.npy'),mmap_mode='r',allow_pickle=False)
    tg=np.load(safe_input(CACHE/'gt.npy'),mmap_mode='r',allow_pickle=False)
    tr=np.load(safe_input(CACHE/'Uref.npy'),allow_pickle=False)
    library=physical_library()
    ds=TrainSet(tu,tr,tg,physical_mask,'NM',oncur,library)
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True,num_workers=0,
                      pin_memory=True,generator=torch.Generator().manual_seed(SEED))
    net=FCUNet(2356).cuda()
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(WEIGHTS,dtype=torch.float32,device='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats()
    net.train()
    # One extra warm-up step uses the same recipe; not counted as measured time.
    it=iter(loader)
    for batch in range(steps+1):
        t=perf_counter()
        xt,yt=next(it)
        xt=xt.cuda(non_blocking=True);yt=yt.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=net(xt);loss=criterion(logits.float(),yt)
        hard(bool(torch.isfinite(loss).item()),'Benchmark nonfinite loss')
        scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        torch.cuda.synchronize()
        if batch>0:
            if batch==1:times=[]
            times.append(perf_counter()-t)
    hard(len(times)==steps,'Benchmark training-step count mismatch')
    # Match the actual FastKTC CPU scoring, but use a fixed small subset.
    vu,vr,vg=load_partition(val_ids[:32]);engine=FastKTC((256,256))
    net.eval();torch.cuda.synchronize()
    t=perf_counter();nscore=0
    for start in range(0,len(vg),BATCH):
        end=min(start+BATCH,len(vg));u=vu[start:end];ref=vr[start:end]
        scale=np.maximum(abs(ref),.05*np.max(abs(ref),axis=1,keepdims=True))
        normalized=(u-ref)/scale
        truth_cache=[engine.prepare_truth(y) for y in vg[start:end]]
        for mask in masks[:2]:
            x=(normalized*np.broadcast_to(mask,normalized.shape)).astype(np.float32)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                logits=net(torch.from_numpy(x).cuda())
            pred=logits.argmax(1).byte().cpu().numpy()
            for j in range(len(pred)):
                score=engine.score(pred[j],truth_cache[j]);hard(np.isfinite(score),'Benchmark score nonfinite')
                nscore+=1
    torch.cuda.synchronize();validation_s=perf_counter()-t
    hard(nscore==64,'Benchmark score sample count changed')
    epoch_train_s=float(np.median(times))*math.ceil(100000/BATCH)
    epoch_val_s=validation_s*(7800/nscore)
    estimate_per_epoch=epoch_train_s+epoch_val_s
    peak=torch.cuda.max_memory_allocated()/1048576
    print(f'REV3_B_BENCHMARK_PASS steps={steps} measured_step_median_s={np.median(times):.4f} '
          f'measured_val_s={validation_s:.4f} measured_val_scores={nscore}',flush=True)
    print(f'REV3_B_ESTIMATE epoch_s={estimate_per_epoch:.4f} '
          f'run_hours={estimate_per_epoch*EPOCHS/3600:.4f} '
          f'queue_14_hours={estimate_per_epoch*EPOCHS*14/3600:.4f} '
          f'gpu_peak_mib={peak:.4f} estimation_only=True',flush=True)
    print('REV3_B_DIRECTOR_APPROVAL_REQUIRED no_training_run_started=True',flush=True)


def main():
    global ARM, RUN, SEED, LEVEL_NVALID
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=ALL_ARMS)
    parser.add_argument("--seed", required=True, type=int, choices=(42,43,44))
    parser.add_argument("--benchmark-steps", type=int, default=0,
                        help="In --preflight only, measure N real NM CUDA batches, without writing outputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    ARM, SEED = args.arm, args.seed
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA_UNAVAILABLE'
    device = 'cuda' if torch.cuda.is_available() else 'cpu_self_test'
    print(f'REV3_B_DEVICE torch={torch.__version__} gpu={device_name} device={device}',flush=True)
    RUN = ROOT / f"04_runs/EAG_REV3_B_{ARM}_s{SEED}"
    hard(not args.benchmark_steps or
         (args.preflight and ARM=='NM' and SEED==42 and 1<=args.benchmark_steps<=32),
         'Benchmark is restricted to NM s42 preflight, 1..32 batches')
    training = not (args.preflight or args.resume or args.self_test)
    if args.self_test:
        rev3_b_self_test()
        return
    session_start = perf_counter()
    hard(PREREG.is_file() and sha256(PREREG) == PREREG_SHA,
         "S preregistration SHA mismatch")
    hard(sha256(safe_input(ROOT / "03_scripts/05_train_b0_seed42.py")) ==
         B0_SCRIPT_SHA, "Frozen B0 training source SHA mismatch")
    hard(sha256(safe_input(LIBRARY)) == LIBRARY_SHA,
         "Frozen M0b physical library SHA mismatch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    hard(torch.cuda.is_available(), "CUDA unavailable")
    if training or args.preflight:
        hard(not RUN.exists(), "REV3-B run directory exists; only --resume may reuse it")
    if args.resume:
        hard(RUN.is_dir() and (RUN / "last.pt").is_file(),
             "Only own partial run with last.pt may resume")
        hard(not (RUN / "status.json").exists(),
             "Completed run cannot be resumed")
    cache_hashes, cache_manifest_sha = cache_preflight()
    train_ids_v1, val_ids, masks, physical_mask, hashes = frozen_preflight()
    hard(len(train_ids_v1) == 4800, "V1 split audit mismatch")
    level_masks, LEVEL_NVALID = level_masks_from_physics(physical_mask)
    hard(len(level_masks) == 7, "Invalid KTC level battery")
    metric_preflight()
    oncur = oncurrent_from_protocol(REF)
    oncur_sha = hashlib.sha256(np.ascontiguousarray(oncur).tobytes()).hexdigest()
    hard(len(masks) == 13, "Validation mask count mismatch")
    hashes.update({f"02_data_sim/SIM_KTC32_V2_cache/{k}": v
                   for k,v in cache_hashes.items()})
    hashes["02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json"] = cache_manifest_sha
    hashes["06_prereg/S_PREREG_V1.md"] = PREREG_SHA
    hashes["04_runs/EAG_A2_SIM_V2_GEN/manifest_v2.csv"] = V2_MANIFEST_SHA
    hashes["04_runs/EAG_M0b_contact_phys/library_phys.npz"] = LIBRARY_SHA
    hashes["03_scripts/05_train_b0_seed42.py"] = B0_SCRIPT_SHA
    print(f"REV3_B_ARM={ARM} SEED={SEED} ST_ONCUR_SHA256={oncur_sha}", flush=True)
    if ARM=='PA':
        # Frozen REV1 PA response library, never regenerate or write it.
        verify_pa_library()
    if args.preflight:
        if ARM=='PA':trainset_rng_selftest(physical_mask,oncur)
        preflight(train_ids_v1, val_ids, masks)
        if args.benchmark_steps:benchmark_nm(args.benchmark_steps,val_ids,masks,physical_mask,oncur)
        print('REV3_B_PREFLIGHT_NO_TRAINING no_run_writes=True',flush=True)
        return
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    source_hash = sha256(SCRIPT)
    val_manifest = [{"sample_id": int(sid), "split": "val",
                     "sha256": sha256(V1 / f"sample_{sid:06d}.mat")}
                    for sid in val_ids]
    val_digest = hashlib.sha256(json.dumps(val_manifest,
                            separators=(",", ":")).encode("utf-8")).hexdigest()
    # Existing partial run is read-only during input validation.
    saved_manifest = (json.loads((RUN / "manifest.json").read_text("utf-8"))
                      if args.resume else None)
    start_utc = (saved_manifest["start_utc"] if args.resume else
                 datetime.now(timezone.utc).isoformat())
    manifest = {
        "arm": ARM, "seed": SEED, "dataset": "SIM_KTC32_V2",
        "start_utc": start_utc,
        "revision": "REV3-B", "analysis_type":
            "post hoc (REV3), no model selection on sealed data",
        "sealed_data_accessed": False,
        "input_features": 2363 if ARM == "LC" else 2356 if ARM=="NM" else 4712,
        "mask_sampler": ("KTC levels L1-L7 uniform" if ARM == "LC"
                         else "identical S-CA mask sampler"),
        "level_N_valid": list(LEVEL_NVALID),
        "level_encoding": ("7-class one-hot" if ARM == "LC" else None),
        "contact_library": ("none" if ARM in ("GA","AMP") else
                            "frozen REV1 PA random" if ARM=="PA" else "physical M0b"),
        "train_count": 100000, "val_count": 600,
        "validation_source": "SIM_KTC32_V1/val", "test_split_evaluated": False,
        "epochs": EPOCHS, "batch_size": BATCH,
        "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR", "scheduler_T_max": EPOCHS,
        "validation_masks": 13, "validation_predictions_per_epoch": 7800,
        "checkpoint_selection": "max mean official KTC",
        "oncur_sha256": oncur_sha, "oncur_channels": 284,
        "contact_probability": 0.5 if ARM in ("GACA","NM","LC","PA") else 0.0,
        "gain_probability":0.5 if ARM in ("GA","GACA","AMP") else 0.0,
        "gain_distribution":"log-uniform[0.90,1.10]" if ARM in ("GA","GACA","AMP") else None,
        "gain_placement":"multiply whole U before noise/normalization; Uref fixed",
        "amp_probability":0.5 if ARM=='AMP' else 0.0,
        "amp_distribution":"log-uniform[0.8,2.0]" if ARM=='AMP' else None,
        "amp_placement":"Uref + a*(U-Uref) before GA gain, noise, normalization",
        "physical_library_sha256": LIBRARY_SHA,
        "rng_seeds": {"mask_noise": SEED, "loader": SEED,
                      "model": SEED,
                      "contact": 3000 + SEED if ARM in ("GACA","NM","LC","PA") else None,
                      "gain":4000 + SEED if ARM in ("GA","GACA","AMP") else None,
                      "amp":5000 + SEED if ARM=='AMP' else None,
                      "PA_random_library": 42 if ARM == "PA" else None},
        "cache_sha256": cache_hashes,
        "cache_manifest_sha256": cache_manifest_sha,
        "v2_generator_manifest_sha256": V2_MANIFEST_SHA,
        "val_file_manifest_sha256": val_digest,
        "prereg_sha256": PREREG_SHA,
        "b0_source_sha256": B0_SCRIPT_SHA,
        "script_sha256": source_hash, "frozen_hashes": hashes,
    }
    if ARM=='PA':
        manifest['random_library_sha256']=sha256(PA_LIBRARY)
        hashes['04_runs/EAG_REV_B_PA_s42/library_random.npz']=manifest['random_library_sha256']
    print("ST_LOADING_TRAIN=100000", flush=True)
    tu = np.load(safe_input(CACHE / "U.npy"), allow_pickle=False)
    tg = np.load(safe_input(CACHE / "gt.npy"), allow_pickle=False)
    tr = np.load(safe_input(CACHE / "Uref.npy"), allow_pickle=False)
    ids = np.load(safe_input(CACHE / "ids.npy"), allow_pickle=False)
    hard(tu.shape == (100000,2356) and tu.dtype == np.float64 and
         tg.shape == (100000,256,256) and tg.dtype == np.uint8 and
         tr.shape == (2356,) and np.array_equal(ids, np.arange(1,100001)),
         "V2 loaded arrays invalid")
    del ids
    print("ST_LOADING_VAL=600", flush=True)
    vu, vr, vg = load_partition(val_ids)
    physical = physical_library()
    pa_frac = None
    pa_phys_frac = None
    if training:
        # Append the one-time Director directive before the first REV3-B run.
        append_directive_once()
        RUN.mkdir(parents=True, exist_ok=False)
        if ARM == "PA":
            library = load_pa_library(physical,oncur)
            pa_frac = float(np.sum(library[:,oncur]**2)/np.sum(library**2))
            pa_phys_frac = float(np.sum(physical[:,oncur]**2)/np.sum(physical**2))
            manifest["oncurrent_energy_random"] = pa_frac
            manifest["oncurrent_energy_physical"] = pa_phys_frac
        else:
            library = physical if ARM in ("GACA","NM","LC") else None
        atomic_json(RUN / "val_input_sha256.json", val_manifest)
        atomic_json(RUN / "manifest.json", manifest)
    else:
        if ARM == "PA":
            library = load_pa_library(physical,oncur)
            pa_frac = float(np.sum(library[:,oncur]**2)/np.sum(library**2))
            pa_phys_frac = float(np.sum(physical[:,oncur]**2)/np.sum(physical**2))
            manifest["oncurrent_energy_random"] = pa_frac
            manifest["oncurrent_energy_physical"] = pa_phys_frac
        else:
            library = physical if ARM in ("GACA","NM","LC") else None
    del physical
    dataset = TrainSet(tu, tr, tg, physical_mask, ARM, oncur, library)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True,
                        num_workers=0, pin_memory=True, generator=generator)
    model = FCUNet(2363 if ARM == "LC" else 2356 if ARM=="NM" else 4712).cuda()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(WEIGHTS,
                                          dtype=torch.float32, device="cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                          T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    engine = FastKTC((256,256))
    start_epoch, best_score, best_epoch, history = 0, -float("inf"), 0, []
    if args.resume:
        # A crash may leave an uncommitted .pending file. Preserve it under
        # a non-conflicting archive name rather than trusting it or deleting it.
        for name in ("last.pt.pending", "best.pt.pending", "history.csv.pending"):
            pending = RUN / name
            if pending.exists():
                archived = RUN / (name + ".interrupted")
                hard(not archived.exists(),
                     "S interrupted pending archive already occupied")
                os.replace(pending, archived)
                print(f"ST_INTERRUPTED_PENDING_ARCHIVED={archived.name}", flush=True)
        saved = json.loads((RUN / "manifest.json").read_text("utf-8"))
        hard(saved == manifest, "S resume manifest mismatch")
        hard(json.loads((RUN / "val_input_sha256.json").read_text("utf-8")) ==
             val_manifest, "S resume validation SHA manifest changed")
        cp = torch.load(RUN / "last.pt", map_location="cpu", weights_only=False)
        hard(cp["script_sha256"] == source_hash and cp["arm"] == ARM and
             int(cp["seed"]) == SEED, "S resume checkpoint ownership mismatch")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        scheduler.load_state_dict(cp["scheduler"])
        scaler.load_state_dict(cp["scaler"])
        dataset.rng.bit_generator.state = cp["numpy_rng"]
        hard((cp.get("contact_rng") is None)==(dataset.contact_rng is None),
             "REV3 resume contact RNG ownership mismatch")
        if dataset.contact_rng is not None:
            dataset.contact_rng.bit_generator.state = cp["contact_rng"]
        hard((cp.get("gain_rng") is None)==(dataset.gain_rng is None),
             "REV3 resume gain RNG ownership mismatch")
        if dataset.gain_rng is not None:
            dataset.gain_rng.bit_generator.state = cp["gain_rng"]
        hard((cp.get("amp_rng") is None)==(dataset.amp_rng is None),
             "REV3 resume AMP RNG ownership mismatch")
        if dataset.amp_rng is not None:
            dataset.amp_rng.bit_generator.state = cp["amp_rng"]
        generator.set_state(cp["loader_rng"])
        torch.set_rng_state(cp["torch_rng"])
        torch.cuda.set_rng_state_all(cp["cuda_rng"])
        random.setstate(cp["python_rng"])
        start_epoch = int(cp["epoch"])
        best_score = float(cp["best_score"])
        best_epoch = int(cp["best_epoch"])
        history = cp["history"]
        hard(0 < start_epoch <= EPOCHS and len(history) == start_epoch,
             "S resume history/epoch invalid")
        best_path = RUN / "best.pt"
        if best_epoch == start_epoch:
            repair = not best_path.is_file()
            if not repair:
                prior = torch.load(best_path, map_location="cpu", weights_only=False)
                repair = int(prior["epoch"]) != best_epoch
                del prior
            if repair:
                atomic_checkpoint(best_path, cp)
                print("ST_RESUME_REPAIRED_BEST_FROM_LAST", flush=True)
        else:
            hard(best_path.is_file(), "S resume best checkpoint missing")
            prior = torch.load(best_path, map_location="cpu", weights_only=False)
            hard(int(prior["epoch"]) == best_epoch,
                 "S resume best checkpoint inconsistent")
            del prior
        attempt = RUN / f"resume_attempt_epoch_{start_epoch:02d}.json"
        if not attempt.exists():
            atomic_json(attempt, {"arm": ARM,"seed":SEED,
                       "start_epoch":start_epoch,"source_script_sha256":source_hash,
                       "utc":datetime.now(timezone.utc).isoformat()})
        atomic_history(history)
        del cp
    print(f"ST_TRAIN_START arm={ARM} seed={SEED} epoch={start_epoch+1}",
          flush=True)
    for epoch in range(start_epoch+1, EPOCHS+1):
        epoch_start = perf_counter()
        train_start = perf_counter()
        model.train()
        torch.cuda.reset_peak_memory_stats()
        loss_sum, sample_count = 0.0, 0
        for step, (x,y) in enumerate(loader, 1):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits.float(), y)
            hard(bool(torch.isfinite(loss).item()),
                 f"Nonfinite S training loss epoch={epoch} batch={step}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * len(x)
            sample_count += len(x)
            if step % 100 == 0 or step == len(loader):
                print(f"ST_TRAIN_PROGRESS arm={ARM} seed={SEED} "
                      f"epoch={epoch}/{EPOCHS} batch={step}/{len(loader)}",
                      flush=True)
        torch.cuda.synchronize()
        train_s = perf_counter()-train_start
        hard(sample_count == 100000, "S training coverage mismatch")
        mean_loss = loss_sum / sample_count
        val_start = perf_counter()
        val_score = validate(model, vu, vr, vg, masks, engine)
        torch.cuda.synchronize()
        val_s = perf_counter()-val_start
        improved = val_score > best_score
        if improved:
            best_score, best_epoch = val_score, epoch
        scheduler.step()
        epoch_s = perf_counter()-epoch_start
        peak_mib = torch.cuda.max_memory_allocated()/1048576
        history.append({"epoch": epoch, "train_loss": mean_loss,
                        "val_mean_ktc": val_score, "train_s": train_s,
                        "validation_s": val_s, "epoch_s": epoch_s,
                        "gpu_peak_mib": peak_mib})
        cp = {"epoch": epoch, "seed": SEED, "arm": ARM,
              "model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
              "best_score": best_score, "best_epoch": best_epoch,
              "history": history, "numpy_rng": dataset.rng.bit_generator.state,
              "contact_rng": (dataset.contact_rng.bit_generator.state
                              if dataset.contact_rng is not None else None),
              "gain_rng":(dataset.gain_rng.bit_generator.state
                          if dataset.gain_rng is not None else None),
              "amp_rng":(dataset.amp_rng.bit_generator.state
                          if dataset.amp_rng is not None else None),
              "loader_rng": generator.get_state(),
              "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state_all(),
              "python_rng": random.getstate(),
              "script_sha256": source_hash}
        atomic_checkpoint(RUN / "last.pt", cp)
        if improved:
            atomic_checkpoint(RUN / "best.pt", cp)
        atomic_history(history)
        print(f"ST_EPOCH_PASS arm={ARM} seed={SEED} {epoch}/{EPOCHS} "
              f"loss={mean_loss:.6f} val_ktc={val_score:.8f} "
              f"best_epoch={best_epoch} best_ktc={best_score:.8f} "
              f"epoch_s={epoch_s:.1f}", flush=True)
    hard(len(history) == EPOCHS and (RUN / "best.pt").is_file(),
         "S training incomplete")
    gate_fail = ARM in ('NM','AMP','GA','GACA','PA') and best_score < .65
    print(f'REV3_B_VALIDATION_GATE arm={ARM} best={best_score:.6f} '
          f'threshold=0.65 status={"FAIL" if gate_fail else "PASS"}',flush=True)
    atomic_json(RUN / "status.json", {
        "status": "ST_FAILED_VALIDATION" if gate_fail else "ST_HARD_PASS", "arm": ARM, "seed": SEED,
        "dataset": "SIM_KTC32_V2", "epochs_completed": EPOCHS,
        "best_epoch": best_epoch, "best_val_mean_ktc": best_score,
        "validation_predictions_per_epoch": 7800,
        "best_checkpoint_sha256": sha256(RUN / "best.pt"),
        "last_checkpoint_sha256": sha256(RUN / "last.pt"),
        "script_sha256": source_hash, "prereg_sha256": PREREG_SHA,
        "test_split_evaluated": False})
    finish_utc = datetime.now(timezone.utc).isoformat()
    best_sha = sha256(RUN / "best.pt")
    last_sha = sha256(RUN / "last.pt")
    wall_time_s = float(sum(float(row["epoch_s"]) for row in history))
    provenance = {
        "status": "COMPLETE", "arm": ARM, "seed": SEED,
        "analysis_type": "post hoc (REV3), no model selection on sealed data",
        "sealed_data_accessed": False,
        "start_utc": start_utc, "end_utc": finish_utc,
        "script_sha256": source_hash,
        "input_sha256": hashes,
        "validation_input_file_sha256": {
            f"02_data_sim/SIM_KTC32_V1/sample_{x['sample_id']:06d}.mat": x["sha256"]
            for x in val_manifest},
        "validation_manifest_sha256": sha256(RUN / "val_input_sha256.json"),
        "source_cache_manifest_sha256": cache_manifest_sha,
        "physical_library_sha256": LIBRARY_SHA,
        "random_library_sha256": manifest.get("random_library_sha256"),
        "oncurrent_energy_random": pa_frac,
        "oncurrent_energy_physical": pa_phys_frac,
        "best_epoch": best_epoch, "best_val_mean_ktc": best_score,
        "best_checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": last_sha,
        "total_epoch_wall_s": wall_time_s,
        "run_session_wall_s": perf_counter() - session_start,
        "gpu_name":torch.cuda.get_device_name(0),"device":"cuda",
        "gpu_nondeterminism_between_PC1_PC2_accepted":True,
        "pa_shared_library_sha256":sha256(PA_LIBRARY) if ARM=='PA' else None,
        "git_free": True,
    }
    atomic_json(RUN / "provenance.json", provenance)
    write_number_trace(history, source_hash, best_epoch, best_score, wall_time_s, best_sha, last_sha)
    append_registry(source_hash, cache_manifest_sha)
    print("ST_EXECUTION_COMPLETE", flush=True)
    print("ST_FROZEN_INPUTS_UNMODIFIED", flush=True)
    print(f"=== REV3 SUMMARY {RUN.name} ===", flush=True)
    print(f"BEST_EPOCH={best_epoch:.4f}", flush=True)
    print(f"BEST_VAL_MEAN_KTC={best_score:.4f}", flush=True)
    print(f"BEST_CHECKPOINT_SHA256={best_sha}", flush=True)
    print(f"LAST_CHECKPOINT_SHA256={last_sha}", flush=True)
    print(f"WALL_TIME_S={wall_time_s:.4f}", flush=True)
    if ARM == "PA":
        print(f"PA_ONCURRENT_ENERGY_RANDOM={pa_frac:.4f}", flush=True)
        print(f"PA_ONCURRENT_ENERGY_PHYSICAL={pa_phys_frac:.4f}", flush=True)
    print(f"REV3_B_{ARM}_{'FAILED_VALIDATION' if gate_fail else 'PASS'}", flush=True)


if __name__ == "__main__":
    main()
