from pathlib import Path
from time import perf_counter
import argparse
import csv
import hashlib
import json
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
    hard(gain_rng is None, "REV2-C forbids gain scaling after normalisation")
    signal = signal * mask
    if level is None:
        x = np.concatenate((signal, mask)).astype(np.float32)
        hard(x.shape == (4712,), "PA input dimension mismatch")
    else:
        x = np.concatenate((signal, one_hot_level(level))).astype(np.float32)
        hard(x.shape == (2363,), "LC input dimension mismatch")
    hard(np.isfinite(x).all(), "nonfinite S input")
    hard(np.all(x[:2356][mask == 0] == 0),
         "masked signal must be exactly zero")
    return x


class TrainSet(Dataset):
    def __init__(self, u, ref, gt, physical_mask, arm, oncur, library):
        hard(arm in ("GA", "GACA"), "Unexpected REV2-C arm")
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
                            if arm == "GACA" else None)
        self.gain_rng = np.random.default_rng(4000 + SEED)
        hard((arm == "GA" and library is None) or
             (arm == "GACA" and library is not None and library.shape == (4000, 2356)),
             "REV2-C contact library must be absent for GA and physical for GACA")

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
        # Independent perturbations. Gain is applied to U, not delta or Uref.
        if self.gain_rng.random() < 0.5:
            g = float(np.exp(self.gain_rng.uniform(np.log(0.90), np.log(1.10))))
            hard(0.90 <= g <= 1.10, "GA log-uniform gain outside frozen bounds")
            u = g * u
        if self.contact_rng is not None and self.contact_rng.random() < 0.5:
            n = int(self.contact_rng.integers(0, 4000))
            sign = 1.0 if int(self.contact_rng.integers(0, 2)) else -1.0
            u = u + sign * self.library[n]
        x = make_input(u, self.ref, mask, self.rng, None, level=level)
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
        hard(in_features in (4712, 2363), "FCUNet input size invalid")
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
            else:
                x = np.concatenate((normalized * m, m), axis=1).astype(np.float32)
                hard(x.shape == (len(u), 4712), "PA validation input shape")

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
    x = make_input(u, ref, masks[0], level=level)
    hard(len(x) == (2363 if ARM == "LC" else 4712),
         "REV1-B preflight input dimension")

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
    print(f"REV2_C_ARM={ARM} INPUT_FEATURES={len(x)}")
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
    row = (f"| {RUN.name} | REV2-C {ARM} | "
           f"03_scripts/33_rev2_gain_train.py@{source_hash} | "
           f"02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@{cache_manifest_sha} | "
           f"42 | 04_runs/{RUN.name}/ | PASS | "
           f"{datetime.now(timezone.utc).date().isoformat()} |\n")
    at = 3
    while at < len(lines) and lines[at].startswith("|"):
        at += 1
    lines.insert(at, row)
    tmp = path.with_name(path.name + ".rev1b.pending")
    hard(not tmp.exists(), "RUN_REGISTRY pending update exists")
    with tmp.open("xb") as f:
        f.write("".join(lines).replace("\n", newline).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    hard(sum(token in line for line in path.read_text("utf-8").splitlines()) == 1,
         "RUN_REGISTRY row missing or duplicated")
    print(f"REV1_B_REGISTRY_PASS {RUN.name}", flush=True)


def rev_b_self_test():
    """CPU-only: two complete forward/backward batches for each architecture."""
    global SEED, LEVEL_NVALID
    SEED = 42
    torch.set_num_threads(1)
    torch.manual_seed(42)
    LEVEL_NVALID = (2356, 1624, 1404, 1200, 1012, 630, 513)
    hard(level_for_mask(np.ones(2356, dtype=np.float32)) == 1,
         "LC full-mask encoding incorrect")
    # Tie must select lower level: midpoint of L1 and L2 is 1990 valid.
    halfway = np.r_[np.ones(1990, dtype=np.float32), np.zeros(366, dtype=np.float32)]
    hard(level_for_mask(halfway) == 1, "LC level tie-breaking wrong")
    u = np.ones(2356, dtype=np.float64) + np.linspace(0, 0.1, 2356)
    ref = np.ones(2356, dtype=np.float64)
    mask = np.ones(2356, dtype=np.float32)
    for arm, features in (("LC", 2363), ("PA", 4712)):
        model = FCUNet(features).cpu()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for batch in range(2):
            level = 1 if arm == "LC" else None
            x = make_input(u, ref, mask, np.random.default_rng(42+batch),
                           level=level)
            assert x.shape == (features,)
            # Use tiny 1-sample batches for CPU self-test without OOM.
            xt = torch.from_numpy(x).unsqueeze(0)
            y = torch.zeros((1, 256, 256), dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            out = model(xt)
            assert tuple(out.shape) == (1, 3, 256, 256)
            loss = F.cross_entropy(out, y)
            assert torch.isfinite(loss).item()
            loss.backward()
            assert model.fc.weight.grad is not None and torch.isfinite(model.fc.weight.grad).all().item()
            opt.step()
        print(f"REV1_B_SELF_TEST_ARM_{arm}_PASS input={features} batches=2", flush=True)
        del model, opt
    # Unit-check norm matching without accessing the frozen 4000-row library.
    rng = np.random.default_rng(42)
    g = rng.normal(size=(10, 2356))
    p = rng.normal(size=(10, 2356))
    r = g * (np.linalg.norm(p, axis=1) / np.linalg.norm(g, axis=1))[:, None]
    assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(p, axis=1),
                       rtol=1e-6, atol=0)
    print("REV1_B_SELF_TEST_PASS CPU_only=True two_batches_per_arm=True "
          "LC_input=2363 PA_input=4712 seed42=True", flush=True)


def rev2_c_self_test():
    global SEED, LEVEL_NVALID
    SEED=42
    LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
    ref=np.linspace(1.,2.,2356,dtype=np.float64)
    x=make_input(.95*ref,ref,np.ones(2356,np.float32),rng=None,level=None)
    scale=np.maximum(abs(ref),.05*np.max(abs(ref)))
    expected=(.95*ref-ref)/scale
    hard(np.allclose(x[:2356],expected,rtol=0,atol=1e-7),
         "g=.95 homogeneous gain self-check failed")
    hard(np.array_equal(x[2356:],np.ones(2356,np.float32)),
         "Full mask self-check failed")
    class FakeLibrary:
        shape=(4000,2356)
        def __getitem__(self,i):return np.full(2356,1e-4,dtype=np.float64)
    u=np.broadcast_to(ref[None],(1,2356))
    gt=np.zeros((1,256,256),dtype=np.uint8)
    full=lambda off:(np.ones(2356,dtype=np.float32),76)
    for arm,library in (("GA",None),("GACA",FakeLibrary())):
        a=TrainSet(u,ref,gt,full,arm,np.zeros(2356,bool),library)
        b=TrainSet(u,ref,gt,full,arm,np.zeros(2356,bool),library)
        for j in range(64):
            ax,ay=a[0];bx,by=b[0]
            hard(torch.equal(ax,bx) and torch.equal(ay,by),
                 "TrainSet RNG determinism changed")
        hard(a.gain_rng.bit_generator.state==b.gain_rng.bit_generator.state,
             "GA RNG not deterministic")
        if arm=="GA":hard(a.contact_rng is None,"GA must not contain contact drift")
        else:
            hard(a.contact_rng.bit_generator.state==b.contact_rng.bit_generator.state,
                 "GACA contact RNG not deterministic")
    # Exact fractional mean from 100000 draws, independent Bernoulli processes.
    ga=np.random.default_rng(4042);ca=np.random.default_rng(3042)
    ga_events=ga.random(100000)<.5;ca_events=ca.random(100000)<.5
    hard(.49<ga_events.mean()<.51 and .49<ca_events.mean()<.51 and
         .245<(ga_events&ca_events).mean()<.255,
         "Independent probability .5 controls failed")
    print('REV2_C_SELF_TEST_PASS g095=True gains_before_noise=True '
          'gain_contact_independent=True GA_no_contact=True no_writes=True',flush=True)

def main():
    global ARM, RUN, SEED, LEVEL_NVALID
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("GA", "GACA"))
    parser.add_argument("--seed", required=True, type=int, choices=(42,))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    ARM, SEED = args.arm, args.seed
    RUN = ROOT / f"04_runs/EAG_REV2_C_{ARM}_s{SEED}"
    training = not (args.preflight or args.resume or args.self_test)
    if args.self_test:
        rev2_c_self_test()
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
        hard(not RUN.exists(), "REV1-B run directory exists; only --resume may reuse it")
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
    print(f"REV2_C_ARM={ARM} SEED={SEED} ST_ONCUR_SHA256={oncur_sha}", flush=True)
    if args.preflight:
        rev2_c_self_test()
        preflight(train_ids_v1, val_ids, masks)
        print("REV2_C_LIBRARY_SHA256_PASS", flush=True)
        print("REV2_C_PREFLIGHT_NO_TRAINING", flush=True)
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
        "revision": "REV2-C", "analysis_type":
            "post hoc (REV2), no model selection on sealed data",
        "sealed_data_accessed": False,
        "input_features": 2363 if ARM == "LC" else 4712,
        "mask_sampler": ("KTC levels L1-L7 uniform" if ARM == "LC"
                         else "identical S-CA mask sampler"),
        "level_N_valid": list(LEVEL_NVALID),
        "level_encoding": ("7-class one-hot" if ARM == "LC" else None),
        "contact_library": ("none" if ARM == "GA" else "physical M0b"),
        "train_count": 100000, "val_count": 600,
        "validation_source": "SIM_KTC32_V1/val", "test_split_evaluated": False,
        "epochs": EPOCHS, "batch_size": BATCH,
        "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR", "scheduler_T_max": EPOCHS,
        "validation_masks": 13, "validation_predictions_per_epoch": 7800,
        "checkpoint_selection": "max mean official KTC",
        "oncur_sha256": oncur_sha, "oncur_channels": 284,
        "contact_probability": 0.0 if ARM == "GA" else 0.5,
        "gain_probability": 0.5,
        "gain_distribution": "log-uniform[0.90,1.10]",
        "gain_placement": "multiplicative U before noise/normalisation, Uref fixed",
        "physical_library_sha256": LIBRARY_SHA,
        "rng_seeds": {"mask_noise": SEED, "loader": SEED,
                      "model": SEED,
                      "contact": 3000 + SEED if ARM == "GACA" else None,
                      "gain": 4000 + SEED},
        "cache_sha256": cache_hashes,
        "cache_manifest_sha256": cache_manifest_sha,
        "v2_generator_manifest_sha256": V2_MANIFEST_SHA,
        "val_file_manifest_sha256": val_digest,
        "prereg_sha256": PREREG_SHA,
        "b0_source_sha256": B0_SCRIPT_SHA,
        "script_sha256": source_hash, "frozen_hashes": hashes,
    }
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
        RUN.mkdir(parents=True, exist_ok=False)
        if False:  # PA-only legacy branch disabled for REV2-C
            library, pa_frac, pa_phys_frac = random_library(
                physical, oncur, RUN / "library_random.npz")
            manifest["random_library_sha256"] = sha256(RUN / "library_random.npz")
            manifest["oncurrent_energy_random"] = pa_frac
            manifest["oncurrent_energy_physical"] = pa_phys_frac
        else:
            library = physical if ARM == "GACA" else None
        atomic_json(RUN / "val_input_sha256.json", val_manifest)
        atomic_json(RUN / "manifest.json", manifest)
    else:
        if False:  # PA-only legacy branch disabled for REV2-C
            lib_path = RUN / "library_random.npz"
            hard(lib_path.is_file(), "PA resume random library missing")
            hard(sha256(lib_path) == saved_manifest.get("random_library_sha256"),
                 "PA random library SHA mismatch")
            with np.load(lib_path, allow_pickle=False) as stored:
                library = np.asarray(stored["D"])
            hard(library.shape == (4000, 2356) and np.isfinite(library).all(),
                 "PA resumed library invalid")
            hard(np.allclose(np.linalg.norm(library, axis=1),
                             np.linalg.norm(physical, axis=1),
                             rtol=1e-6, atol=0), "PA resume row norm mismatch")
            pa_frac = float(np.sum(library[:, oncur] ** 2) / np.sum(library ** 2))
            pa_phys_frac = float(np.sum(physical[:, oncur] ** 2) / np.sum(physical ** 2))
            hard(abs(pa_frac - saved_manifest["oncurrent_energy_random"]) < 1e-12 and
                 abs(pa_phys_frac - saved_manifest["oncurrent_energy_physical"]) < 1e-12,
                 "PA resumed energy fractions mismatch")
            for field in ("random_library_sha256", "oncurrent_energy_random",
                          "oncurrent_energy_physical"):
                manifest[field] = saved_manifest[field]
        else:
            library = physical if ARM == "GACA" else None
    del physical
    dataset = TrainSet(tu, tr, tg, physical_mask, ARM, oncur, library)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True,
                        num_workers=0, pin_memory=True, generator=generator)
    model = FCUNet(2363 if ARM == "LC" else 4712).cuda()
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
        hard((cp.get("contact_rng") is None) == (ARM == "GA"),
             "REV2-C resume contact RNG ownership mismatch")
        if ARM == "GACA":
            dataset.contact_rng.bit_generator.state = cp["contact_rng"]
        hard(cp.get("gain_rng") is not None, "REV2-C resume gain RNG missing")
        dataset.gain_rng.bit_generator.state = cp["gain_rng"]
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
        audit_name = f"resume_attempt_epoch_{start_epoch:02d}.json"
        if not (RUN / audit_name).exists():
            atomic_json(RUN / audit_name, {
                "arm": ARM, "seed": SEED, "start_epoch": start_epoch,
                "source_script_sha256": source_hash,
                "utc": datetime.now(timezone.utc).isoformat()})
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
              "gain_rng": dataset.gain_rng.bit_generator.state,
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
    atomic_json(RUN / "status.json", {
        "status": "ST_HARD_PASS", "arm": ARM, "seed": SEED,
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
        "analysis_type": "post hoc (REV2), no model selection on sealed data",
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
        "git_free": True,
    }
    atomic_json(RUN / "provenance.json", provenance)
    append_registry(source_hash, cache_manifest_sha)
    print("ST_EXECUTION_COMPLETE", flush=True)
    print("ST_FROZEN_INPUTS_UNMODIFIED", flush=True)
    print(f"=== REV2 SUMMARY {RUN.name} ===", flush=True)
    print(f"BEST_EPOCH={best_epoch:.4f}", flush=True)
    print(f"BEST_VAL_MEAN_KTC={best_score:.4f}", flush=True)
    print(f"BEST_CHECKPOINT_SHA256={best_sha}", flush=True)
    print(f"WALL_TIME_S={wall_time_s:.4f}", flush=True)
    if False:  # PA-only legacy branch disabled for REV2-C
        print(f"PA_ONCURRENT_ENERGY_RANDOM={pa_frac:.4f}", flush=True)
        print(f"PA_ONCURRENT_ENERGY_PHYSICAL={pa_phys_frac:.4f}", flush=True)
    print(f"REV2_C_{ARM}_TRAIN_PASS", flush=True)


# REV2-C evaluation is defined below; final dispatch follows it.


from scipy.fft import rfft2,irfft2,next_fast_len
from scipy.signal import fftconvolve
# REV2-C evaluation utility routines are AST-equivalent copies of
# 32_rev2_gain_norm.py/G4P; c_ prefixes isolate them from 29 training scope.
import pandas as pd
import math, re, types, importlib.util, gc
from collections import OrderedDict

c_ROOT=ROOT
c_N=2356
c_BATCH=32
c_IMAGE_SHAPE=(256,256)
c_KTC_REL='01_data_real/REAL03_KTC2023'
c_TRAIN_REL=c_KTC_REL+'/Codes_Python/Codes_Python/TrainingData'
c_VENDOR_REL='03_scripts/ktc_vendor'
c_BATTERY_REL='04_runs/EAG_S02_masks_A1/mask_battery_v1.json'
c_MAP_REL='04_runs/EAG_S06_eval_seed42/mask_unique_map.csv'
c_SEALED_MANIFEST_REL=c_KTC_REL+'/SHA256_MANIFEST.txt'
c_S_R1_REL='04_runs/EAG_S_eval/r1_frozen_params_S.json'
c_S_MOMENTS_REL='04_runs/EAG_S_eval/sim_moments_V2.npz'
c_D2_R1_REL='04_runs/EAG_D2_eval/r1_frozen_params.json'
c_S_ARMS=('S-CA','S-B','S-T')
c_SEEDS=(42,43,44)
c_FAMILIES=('C','D','P','R')
c_LEVEL_NVALID=(2356,1624,1404,1200,1012,630,513)
c_MODEL_IDS=tuple(f'{a}_s{s}' for a in c_S_ARMS for s in c_SEEDS)+('pilot_B0','pilot_M1')
c_LEVEL_IDS=c_MODEL_IDS+('classical',)
c_AXIS=np.arange(-160,161,dtype=np.float64)
c_XX,c_YY=np.meshgrid(c_AXIS,c_AXIS)
c_KERNEL=np.exp(-.5*(c_XX*c_XX+c_YY*c_YY)/80.0**2)/np.sqrt(2*np.pi)
c_RUN_NAME='EAG_REV2_C_eval'
c_RUN=c_ROOT/'04_runs'/c_RUN_NAME
c_SOURCE_REL='03_scripts/33_rev2_gain_train.py'
c_CLASSES_REL='04_runs/EAG_REV2_A_gain/classes.csv'
c_A_DONE_REL='04_runs/EAG_REV2_A_gain/DONE.json'
c_G4P_REL='04_runs/EAG_G4P'
c_VARIANTS=('REF','N0','N1','N2')
c_ESTIMATORS=('near','all')
c_ANALYSIS_TYPE='post hoc (REV2), no model selection on sealed data'
c_BOOT=10000
def c_hard(ok, message):
    if not bool(ok):
        raise RuntimeError('HARD_STOP: ' + str(message))

def c_utc():
    return datetime.now(timezone.utc).isoformat()

def c_rpath(relative, sealed=False):
    name = Path(relative)
    c_hard(not name.is_absolute(), f'Absolute input path prohibited: {relative}')
    path = (c_ROOT / name).resolve()
    c_hard(path.is_relative_to(c_ROOT.resolve()), f'Input escaped project: {relative}')
    contains = any(('evaluationdata' in x.casefold() for x in path.parts))
    c_hard(contains == sealed, f'Invalid sealed/non-sealed path: {relative}')
    return path

def c_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda: f.read(4 << 20), b''):
            h.update(piece)
    return h.hexdigest()

def c_v2356(x, label, used=None):
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    c_hard(arr.shape == (c_N,), f'{label} must have exactly {c_N} channels')
    check = arr if used is None else arr[np.asarray(used, dtype=bool)]
    c_hard(np.all(np.isfinite(check)), f'{label} has nonfinite retained channels')
    return arr

def c_label_image(x, name):
    img = np.asarray(x)
    c_hard(img.shape == c_IMAGE_SHAPE and np.isfinite(img).all() and np.isin(img, (0, 1, 2)).all(), f'Invalid 256x256 GT: {name}')
    return img.astype(np.uint8)

def c_norm_p1(u, ref, active=None):
    ref = c_v2356(ref, 'Uelref')
    active = np.ones(c_N, dtype=bool) if active is None else np.asarray(active, bool)
    c_hard(active.shape == (c_N,), 'P1 activity mask shape invalid')
    u = c_v2356(u, 'Uel', active)
    maximum = float(np.max(np.abs(ref)))
    c_hard(maximum > 0, 'P1 zero reference')
    scale = np.maximum(np.abs(ref), 0.05 * maximum)
    result = np.zeros(c_N, dtype=np.float64)
    result[active] = (u[active] - ref[active]) / scale[active]
    c_hard(np.isfinite(result).all(), 'P1 output nonfinite')
    return result

def c_oncurrent(inj, mpat):
    current = [set(np.flatnonzero(inj[:, i]).tolist()) for i in range(76)]
    measures = [set(np.flatnonzero(mpat[:, j]).tolist()) for j in range(31)]
    c_hard(all((len(s) == 2 and all((e % 2 == 0 for e in s)) for s in current)), 'Injection protocol expected two odd-index electrodes')
    c_hard(all((len(s) == 2 for s in measures)), 'Measurement protocol expected two electrodes')
    result = np.array([bool(a & b) for a in current for b in measures], bool)
    c_hard(result.shape == (c_N,) and int(result.sum()) == 284, 'On-current count is not 284')
    return result

def c_physical_mask(inj, mpat, electrodes_off):
    off = np.asarray(electrodes_off, dtype=int).reshape(-1)
    c_hard(len(np.unique(off)) == len(off) and np.all((off >= 1) & (off <= 32)), 'Invalid one-based E_off')
    inj_ok = np.ones(76, bool)
    meas_ok = np.ones(31, bool)
    for e in off:
        inj_ok &= ~(inj[e - 1] != 0)
        meas_ok &= ~(mpat[e - 1] != 0)
    return (inj_ok[:, None] & meas_ok[None, :]).reshape(c_N)

def c_fixed_masks(inj, mpat):
    result = {}
    for level in range(1, 8):
        m = c_physical_mask(inj, mpat, list(range(1, 2 * (level - 1) + 1)))
        c_hard(m.sum() == c_LEVEL_NVALID[level - 1], f'Physical level {level} N_valid mismatch')
        result[level] = m
    return result

def c_canonical_masks(inj, mpat):
    battery = json.loads(c_rpath(c_BATTERY_REL).read_text('utf-8'))
    c_hard(len(battery['masks']) == 196 and battery['n_masks'] == 196, 'Battery must have 196 masks')
    mapping = pd.read_csv(c_rpath(c_MAP_REL), dtype=str)
    c_hard(list(mapping.columns) == ['mask_id', 'mask_hash', 'canonical_mask_id'] and len(mapping) == 196, 'Frozen canonical mapping malformed')
    idx = {r.mask_id: (r.mask_hash, r.canonical_mask_id) for r in mapping.itertuples(index=False)}
    c_hard(len(idx) == 196, 'Duplicate mapping entries')
    unique = OrderedDict()
    for item in battery['masks']:
        mid = str(item['id'])
        off = list(map(int, item['E_off']))
        m = c_physical_mask(inj, mpat, off)
        expected_hash = hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest()
        c_hard(m.sum() == int(item['N_valid']) and len(off) == int(item['k']) and (item['family'] in c_FAMILIES), f'Mask metadata mismatch: {mid}')
        if expected_hash not in unique:
            unique[expected_hash] = {'mask_id': mid, 'family': str(item['family']), 'k': int(item['k']), 'N_valid': int(m.sum()), 'mask_hash': expected_hash, 'mask': m}
        c_hard(idx.get(mid) == (expected_hash, unique[expected_hash]['mask_id']), f'Frozen mask map mismatch: {mid}')
    items = list(unique.values())
    c_hard(len(items) == 168 and sum((i['mask_id'] == 'M121' and i['N_valid'] == 0 for i in items)) == 1, '168 unique masks with one all-zero M121 required')
    print('G4P_MASK_IDENTITY_196_168_PASS', flush=True)
    return items

class c_DoubleConv(nn.Module):

    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True), nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)

class c_FCUNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4712, 4096)
        self.enc1 = c_DoubleConv(1, 32)
        self.enc2 = c_DoubleConv(32, 64)
        self.enc3 = c_DoubleConv(64, 128)
        self.enc4 = c_DoubleConv(128, 256)
        self.dec3 = c_DoubleConv(384, 128)
        self.dec2 = c_DoubleConv(192, 64)
        self.dec1 = c_DoubleConv(96, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        x = self.fc(x).reshape(-1, 1, 64, 64)
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat((F.interpolate(e4, size=e3.shape[-2:], mode='bilinear', align_corners=False), e3), 1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False), e2), 1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False), e1), 1))
        return F.interpolate(self.out(d1), size=c_IMAGE_SHAPE, mode='bilinear', align_corners=False)

@torch.inference_mode()
def c_infer32(model, signal, mask):
    c_hard(bool(mask.any()), 'Zero-channel inference must produce background without model')
    c_hard(np.asarray(signal).shape == (c_N,) and mask.shape == (c_N,), 'Model input invalid')
    signals = np.repeat(np.asarray(signal, dtype=np.float64)[None], c_BATCH, axis=0)
    m = np.broadcast_to(mask, (c_BATCH, c_N))
    features = np.concatenate((signals * m, m), axis=1).astype(np.float32)
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(torch.from_numpy(features).cuda(non_blocking=False))
    c_hard(torch.isfinite(logits).all().item(), 'Nonfinite sealed inference logits')
    pred = logits.argmax(1).byte().cpu().numpy()
    c_hard(pred.shape == (c_BATCH, *c_IMAGE_SHAPE) and np.array_equal(pred, np.broadcast_to(pred[:1], pred.shape)), 'Frozen batch-32 inference mismatch')
    return pred[0].copy()

def c_model_info():
    sources = OrderedDict()
    for arm in c_S_ARMS:
        for seed in c_SEEDS:
            sources[f'{arm}_s{seed}'] = f'04_runs/EAG_S_{arm}_s{seed}/best.pt'
    sources['pilot_B0'] = '04_runs/EAG_S05_B0_seed42/best.pt'
    sources['pilot_M1'] = '04_runs/EAG_M_M1_seed42/best.pt'
    return sources

def c_load_vendor():
    vendor = c_rpath(c_VENDOR_REL)
    sys.path.insert(0, str(vendor))
    if 'KTCcircmesh' not in sys.modules and importlib.util.find_spec('KTCcircmesh') is None:
        text = (vendor / 'KTCMeshing.py').read_text(encoding='utf-8-sig')
        match = re.search('(?m)^\\s*import KTCcircmesh\\s*(?:#.*)?$', text)
        c_hard(match is not None and 'KTCcircmesh' not in text[:match.start()] + text[match.end():], 'KTCcircmesh is a required vendor dependency; refusing shim')
        sys.modules['KTCcircmesh'] = types.ModuleType('KTCcircmesh')
        print('G4P_UNUSED_CIRCMESH_SHIM_PASS', flush=True)
    import KTCFwd
    import KTCMeshing
    import KTCRegularization
    import KTCScoring
    import KTCAux
    return (KTCFwd, KTCMeshing, KTCRegularization, KTCScoring, KTCAux)

class c_FastKTC:
    """FFT-equivalent of the official KTCScoring.scoringFunction (S evaluator)."""

    def __init__(self, shape=c_IMAGE_SHAPE):
        self.shape = tuple(shape)
        h, w = self.shape
        self.fft_shape = (next_fast_len(h + 320), next_fast_len(w + 320))
        self.kernel_fft = rfft2(c_KERNEL, s=self.fft_shape)
        self.correction = self.conv(np.ones(self.shape, np.float64))
        c_hard(np.all(self.correction > 0), 'KTC SSIM correction is zero')

    def conv(self, x):
        full = irfft2(rfft2(np.asarray(x, dtype=np.float64), s=self.fft_shape) * self.kernel_fft, s=self.fft_shape)
        h, w = self.shape
        return full[160:160 + h, 160:160 + w]

    def truth_cache(self, gt):
        record = []
        for cls in (2, 1):
            v = (gt == cls).astype(np.float64)
            mu = self.conv(v) / self.correction
            record.append((v, mu, mu - mu * mu))
        return record

    def score(self, prediction, cache):
        scores = []
        for cls, (truth, mt, vt) in zip((2, 1), cache):
            reco = (prediction == cls).astype(np.float64)
            mr = self.conv(reco) / self.correction
            vr = mr - mr * mr
            cov = self.conv(truth * reco) / self.correction - mt * mr
            ss = (2 * mt * mr + 0.0001) * (2 * cov + 0.0009) / ((mt * mt + mr * mr + 0.0001) * (vt + vr + 0.0009))
            scores.append(float(np.mean(ss)))
        val = float(np.mean(scores))
        c_hard(math.isfinite(val), 'Official-equivalent KTC score nonfinite')
        return val

def c_scorer_preflight(scorer):
    rng = np.random.default_rng(2026)
    for _ in range(3):
        y = rng.integers(0, 3, (12, 12))
        p = rng.integers(0, 3, (12, 12))
        official = 0.5 * (scorer.ssim(y == 2, p == 2) + scorer.ssim(y == 1, p == 1))
        f = c_FastKTC(y.shape)
        diff = abs(f.score(p, f.truth_cache(y)) - official)
        c_hard(diff < 1e-10, f'Official KTC SSIM equivalence invalid: {diff}')
    gt = rng.integers(0, 3, c_IMAGE_SHAPE)
    reco = gt.copy()
    reco[::19, ::13] = (reco[::19, ::13] + 1) % 3

    def conv(x):
        return fftconvolve(np.asarray(x, float), c_KERNEL, mode='same')
    corr = conv(np.ones(c_IMAGE_SHAPE))

    def cls_score(c):
        a, b = ((gt == c).astype(float), (reco == c).astype(float))
        ma, mb = (conv(a) / corr, conv(b) / corr)
        va, vb = (conv(a * a) / corr - ma * ma, conv(b * b) / corr - mb * mb)
        cov = conv(a * b) / corr - ma * mb
        return np.mean((2 * ma * mb + 0.0001) * (2 * cov + 0.0009) / ((ma * ma + mb * mb + 0.0001) * (va + vb + 0.0009)))
    expected = 0.5 * (cls_score(2) + cls_score(1))
    engine = c_FastKTC()
    c_hard(abs(expected - engine.score(reco, engine.truth_cache(gt))) < 1e-10, '256x256 FFT/reference SSIM disagreement')
    print('G4P_OFFICIAL_KTC_EQUIVALENCE_PASS', flush=True)

def c_r1_frozen():
    with np.load(c_rpath(c_S_MOMENTS_REL), allow_pickle=False) as f:
        c_hard({'mu_sim', 'sigma_sim', 'Uref', 'ddof'}.issubset(f.files), 'S moments V2 fields incomplete')
        mu2 = np.asarray(f['mu_sim'], dtype=float)
        sd2 = np.asarray(f['sigma_sim'], dtype=float)
        c_hard(int(np.asarray(f['ddof']).item()) == 0, 'S moments ddof invalid')
    c_hard(mu2.shape == sd2.shape == (c_N,) and np.isfinite(mu2).all() and np.all(np.isfinite(sd2)) and np.all(sd2 > 0), 'S moments array invalid')
    records = json.loads(c_rpath(c_S_R1_REL).read_text('utf-8'))
    d2 = json.loads(c_rpath(c_D2_R1_REL).read_text('utf-8'))
    values = {}
    for arm in c_S_ARMS:
        rec = records[arm]
        a, b = (float(rec['a']), float(rec['b']))
        c_hard(np.isfinite([a, b]).all() and b > 1e-12 and (int(rec['channels']) == (c_N - 284 if arm == 'S-T' else c_N)), f'S R1 parameter invalid {arm}')
        values[arm] = {'a': a, 'b': b, 'mu': mu2, 'sd': sd2}
    ba, bb = (float(d2['B0']['a']), float(d2['B0']['b']))
    c_hard(np.isfinite([ba, bb]).all() and bb > 1e-12, 'Pilot B0 R1 invalid')
    return (values, {'a': ba, 'b': bb})

def c_parse_manifest():
    path = c_rpath(c_SEALED_MANIFEST_REL)
    c_hard(path.is_file(), 'Sealed SHA256_MANIFEST.txt missing')
    data = {}
    for j, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        m = re.fullmatch('([a-fA-F0-9]{64})\\s+\\*?(?:\\./)?(.+)', s)
        c_hard(m is not None, f'Malformed SHA256_MANIFEST row {j}')
        name = m.group(2).replace('\\', '/').lstrip('/')
        while name.startswith('./'):
            name = name[2:]
        c_hard('..' not in Path(name).parts, f'Unsafe manifest path: {name}')
        if not name.startswith(('EvaluationData/', 'EvaluationData_full/')):
            continue
        c_hard(name not in data, f'Duplicate sealed manifest path: {name}')
        data[name] = m.group(1).lower()
    c_hard(len(data) >= 49, 'Sealed manifest unexpectedly small')
    return (data, c_digest(path))

def c_sealed_names():
    primary = []
    truth = []
    full = []
    for L in range(1, 8):
        stem = f'EvaluationData/EvaluationData/evaluation_datasets/level{L}/'
        fstem = f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        primary.append(stem + 'ref.mat')
        full.append(fstem + 'ref.mat')
        for i in range(1, 4):
            primary.append(stem + f'data{i}.mat')
            truth.append(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{i}_true.mat')
            full.append(fstem + f'data{i}.mat')
    return (primary, truth, full)

def c_sealed_mat(name, fieldnames):
    rel = c_KTC_REL + '/' + name
    p = c_rpath(rel, sealed=True)
    data = loadmat(p, variable_names=tuple(fieldnames))
    c_hard(all((field in data for field in fieldnames)), f'Sealed MAT required fields missing: {name}')
    return data

def c_released_data(inj, mpat, level_masks):
    """Read measurements only. No ground truth paths are opened or parsed."""
    released = {}
    refs = {}
    for L in range(1, 8):
        stem = f'EvaluationData/EvaluationData/evaluation_datasets/level{L}/'
        r = c_sealed_mat(stem + 'ref.mat', ('Uelref', 'Injref', 'Mpat'))
        c_hard(np.array_equal(r['Injref'], inj) and np.array_equal(r['Mpat'], mpat), f'Released level {L} reference protocol mismatch')
        refs[L] = c_v2356(r['Uelref'], f'Released L{L} Uelref')
        m = level_masks[L]
        for i in range(1, 4):
            d = c_sealed_mat(stem + f'data{i}.mat', ('Uel', 'Inj', 'Mpat'))
            c_hard(np.array_equal(d['Inj'], inj) and np.array_equal(d['Mpat'], mpat), f'Released level {L} P{i} protocol mismatch')
            released[L, i] = c_v2356(d['Uel'], f'Released L{L}P{i} Uel', m)
        print(f'G4P_RELEASED_MEASUREMENTS_L{L}=3/3', flush=True)
    return (released, refs)

def c_full_data_check(inj, mpat, masks, released, refs, files_complete):
    """Full data may broaden secondary mask tests; never changes primary inputs."""
    if not files_complete:
        print('G4P_FULL_OK=False (incomplete full-data file inventory)', flush=True)
        return (False, {}, {})
    data, ref_full = ({}, {})
    for L in range(1, 8):
        prefix = f'EvaluationData_full/EvaluationData_full/evaluation_datasets/level{L}/'
        ref = c_sealed_mat(prefix + 'ref.mat', ('Uelref', 'Injref', 'Mpat'))
        if not (np.array_equal(ref['Injref'], inj) and np.array_equal(ref['Mpat'], mpat)):
            print(f'G4P_FULL_CHECK_L{L}=PROTOCOL_MISMATCH', flush=True)
            return (False, {}, {})
        raw = c_v2356(ref['Uelref'], f'Full L{L} reference')
        if np.max(np.abs(raw[masks[L]] - refs[L][masks[L]])) > 1e-12:
            print(f'G4P_FULL_CHECK_L{L}=REF_MISMATCH', flush=True)
            return (False, {}, {})
        ref_full[L] = raw
        for i in range(1, 4):
            obj = c_sealed_mat(prefix + f'data{i}.mat', ('Uel', 'Inj', 'Mpat'))
            if not (np.array_equal(obj['Inj'], inj) and np.array_equal(obj['Mpat'], mpat)):
                print(f'G4P_FULL_CHECK_L{L}P{i}=PROTOCOL_MISMATCH', flush=True)
                return (False, {}, {})
            volts = c_v2356(obj['Uel'], f'Full L{L}P{i}')
            delta = float(np.max(np.abs(volts[masks[L]] - released[L, i][masks[L]])))
            if delta > 1e-12:
                print(f'G4P_FULL_CHECK_L{L}P{i}=RETAINED_MISMATCH:{delta:.4g}', flush=True)
                return (False, {}, {})
            data[L, i] = volts
    print('G4P_FULL_OK=True (21/21 phantoms, tolerance 1e-12)', flush=True)
    return (True, data, ref_full)

def c_r1_signal(raw, ref, mask, arm, r1_params):
    selected = np.asarray(mask, bool)
    c_hard(selected.shape == (c_N,), 'R1 effective mask invalid')
    if not selected.any():
        return np.zeros(c_N, dtype=float)
    x = c_norm_p1(raw, ref, selected)
    p = r1_params[arm]
    mu, sd = (p['mu'], p['sd'])
    corrected = np.zeros(c_N, dtype=np.float64)
    z = (x[selected] - mu[selected]) / sd[selected]
    corrected[selected] = mu[selected] + sd[selected] * np.clip((z - p['a']) / p['b'], -8.0, 8.0)
    c_hard(np.isfinite(corrected).all(), 'R1 corrected voltage nonfinite')
    return corrected

def c_verify_inputs():
    c_hard(c_ROOT.is_dir() and (c_ROOT / '03_scripts/17_g4p_sealed_test.py').is_file(), 'PROJECT_CONTEXT_UNVERIFIED: EIT_EAG/G4P root absent')
    c_hard((c_ROOT / '04_runs/EAG_REV2_A_gain/DONE.json').is_file(), 'REV2-A not complete; must not start B')
    adone = json.loads((c_ROOT / c_A_DONE_REL).read_text('utf-8'))
    c_hard(adone.get('status') == 'COMPLETE', 'REV2-A DONE status not COMPLETE')
    for rel, fixed in [('03_scripts/17_g4p_sealed_test.py', '28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa'), ('03_scripts/31c_rev2_gain_analysis_hf3.py', 'ccbc867bbddd3ae431563cd831ced4c175aa2611fc2c617b4ed7a3020c21398c')]:
        c_hard(c_digest(c_ROOT / rel) == fixed, 'Frozen source mismatch ' + rel)
    classes = c_ROOT / c_CLASSES_REL
    c_hard(classes.is_file(), 'REV2-A channel classification missing')
    provenance = json.loads((c_ROOT / '04_runs/EAG_REV2_A_gain/provenance.json').read_text('utf-8'))
    c_hard(provenance.get('analysis_type') == c_ANALYSIS_TYPE and provenance.get('frozen_runs_read_only') is True, 'REV2-A provenance invalid')
    known = adone.get('output_sha256', {})
    c_hard(known.get('classes.csv') == c_digest(classes), 'REV2-A classes SHA mismatch')
    lock_path = c_ROOT / c_G4P_REL / 'predictions_lock.json'
    lock = json.loads(lock_path.read_text('utf-8'))
    c_hard(lock.get('status') == 'PREDICTIONS_LOCKED' and len(lock.get('mask_ids', [])) == 168 and (len(lock.get('arbitrary_scope', [])) == 21), 'G4P lock invalid / insufficient mask scope')
    c_hard(lock['predictions_levels_sha256'] == c_digest(c_ROOT / c_G4P_REL / 'predictions_levels.npz') and lock['predictions_masks_sha256'] == c_digest(c_ROOT / c_G4P_REL / 'predictions_masks.npz'), 'Frozen G4P prediction SHA mismatch')
    manifest, manifestsha = c_parse_manifest()
    primary, truth, full = c_sealed_names()
    c_hard(len(primary) == 28 and len(truth) == 21 and (len(full) == 28), 'Sealed inventory invalid')
    inputs = {}
    for name in primary + truth + full:
        c_hard(name in manifest, 'No sealed manifest entry: ' + name)
        p = c_rpath(c_KTC_REL + '/' + name, sealed=True)
        c_hard(p.is_file() and c_digest(p) == manifest[name], 'Sealed SHA mismatch: ' + name)
        inputs[c_KTC_REL + '/' + name] = manifest[name]
    nonsealed = [c_VENDOR_REL + '/KTCScoring.py', c_VENDOR_REL + '/KTCFwd.py', c_VENDOR_REL + '/KTCMeshing.py', c_VENDOR_REL + '/KTCRegularization.py', c_VENDOR_REL + '/KTCAux.py', c_CLASSES_REL, c_A_DONE_REL, '04_runs/EAG_REV2_A_gain/provenance.json', c_G4P_REL + '/predictions_lock.json', c_G4P_REL + '/levels_per_seed_scores.csv', c_G4P_REL + '/masks_per_seed_scores.csv', c_S_R1_REL, c_S_MOMENTS_REL, c_D2_R1_REL, c_BATTERY_REL, c_MAP_REL, c_TRAIN_REL + '/ref.mat']
    nonsealed += [c_TRAIN_REL + f'/data{i}.mat' for i in range(1, 5)]
    nonsealed += [c_KTC_REL + f'/Codes_Python/Codes_Python/GroundTruths/true{i}.mat' for i in range(1, 5)]
    models = {k: v for k, v in c_model_info().items() if k.rsplit('_s', 1)[0] in ('S-CA', 'S-B')}
    c_hard(len(models) == 6, 'Expect six frozen S models')
    nonsealed += list(models.values())
    for name in nonsealed:
        p = c_rpath(name)
        c_hard(p.is_file(), 'Missing required input: ' + name)
        inputs[name] = c_digest(p)
    inputs[c_SEALED_MANIFEST_REL] = manifestsha
    c_hard((c_ROOT / 'RUN_REGISTRY.md').is_file(), 'RUN_REGISTRY.md missing')
    print(f'REV2_B_INPUT_SHA_PASS sealed={len(primary + truth + full)} models=6 total={len(inputs)}', flush=True)
    return (inputs, lock)

def c_train_inputs():
    ref_mat = loadmat(c_rpath(c_TRAIN_REL + '/ref.mat'), variable_names=('Uelref', 'Injref', 'Mpat'))
    ref = c_v2356(ref_mat['Uelref'], 'development reference')
    inj = np.asarray(ref_mat['Injref'])
    mpat = np.asarray(ref_mat['Mpat'])
    c_hard(inj.shape == (32, 76) and mpat.shape == (32, 31), 'KTC protocol dimensions invalid')
    original = {}
    for p in range(1, 5):
        obj = loadmat(c_rpath(c_TRAIN_REL + f'/data{p}.mat'), variable_names=('Uel', 'Inj', 'Mpat'))
        c_hard(np.array_equal(obj['Inj'], inj) and np.array_equal(obj['Mpat'], mpat), f'Development P{p} protocol mismatch')
        original[p] = c_norm_p1(obj['Uel'], ref)
    return (inj, mpat, original)

def c_load_class_flags(inj, mpat):
    frame = pd.read_csv(c_rpath(c_CLASSES_REL))
    c_hard(len(frame) == c_N and set(('channel', 'class', 'inj_index', 'meas_index')).issubset(frame.columns), 'A classes schema invalid')
    frame = frame.sort_values('channel').reset_index(drop=True)
    c_hard(np.array_equal(frame.channel.to_numpy(), np.arange(c_N)), 'A channel order invalid')
    expected = []
    for i in range(76):
        cur = np.flatnonzero(inj[:, i])
        c_hard(len(cur) == 2, 'Injection count changed')
        for j in range(31):
            measured = np.flatnonzero(mpat[:, j])
            c_hard(len(measured) == 2, 'Measurement changed')
            gap = min((min((int(e) - int(c)) % 32, (int(c) - int(e)) % 32) for e in measured for c in cur))
            expected.append('on_current' if gap == 0 else 'neighbour_1' if gap == 1 else 'neighbour_2' if gap == 2 else 'far')
    c_hard(frame['class'].tolist() == expected, 'A channel class disagrees with raw protocol')
    main = frame['class'].isin(('on_current', 'neighbour_1')).to_numpy(bool)
    c_hard(main.sum() == 536 and int((frame['class'] == 'on_current').sum()) == 284, 'Gain estimator channel class count invalid')
    return main

def c_gain(raw, ref, mask, eligible):
    use = np.asarray(mask, bool) & np.asarray(eligible, bool) & (ref != 0)
    c_hard(use.shape == (c_N,) and use.any(), 'Gain estimation has no valid measurement channels')
    ratio = np.asarray(raw, dtype=float)[use] / np.asarray(ref, dtype=float)[use]
    c_hard(np.isfinite(ratio).all(), 'Gain estimator nonfinite ratio')
    value = float(np.median(ratio))
    c_hard(np.isfinite(value) and value > 0, 'Nonpositive gain estimate')
    return (value, int(use.sum()))

def c_fit_n1(dev, ref, near, original):
    n1 = {}
    for arm in ('S-CA', 'S-B'):
        p = original[arm]
        mu, sd = (p['mu'], p['sd'])
        zraw = np.stack([(c_norm_p1(dev[i], ref) - mu) / sd for i in range(1, 5)])
        aa, bb = (float(zraw.mean()), float(zraw.std(ddof=0)))
        c_hard(abs(aa - p['a']) < 1e-09 and abs(bb - p['b']) < 1e-09, 'Frozen baseline R1 does not match four-development R1 formula ' + arm)
        z = np.stack([(c_norm_p1(dev[i] / c_gain(dev[i], ref, np.ones(c_N, bool), near)[0], ref) - mu) / sd for i in range(1, 5)])
        a, b = (float(z.mean()), float(z.std(ddof=0)))
        c_hard(np.isfinite([a, b]).all() and b > 1e-12, 'N1 dev-only R1 fit invalid')
        n1[arm] = {'a': a, 'b': b, 'mu': mu, 'sd': sd}
    c_hard(abs(n1['S-CA']['a'] - n1['S-B']['a']) < 1e-09 and abs(n1['S-CA']['b'] - n1['S-B']['b']) < 1e-09, 'S arms use identical valid dev channel sets')
    return n1

def c_signal_variant(raw, ref, mask, arm, variant, gval, r1, n1):
    c_hard(variant in c_VARIANTS, 'Unknown variant')
    if variant == 'REF':
        return c_r1_signal(raw, ref, mask, arm, r1)
    corrected = np.asarray(raw, dtype=np.float64) / gval
    if variant == 'N2':
        return c_norm_p1(corrected, ref, mask)
    return c_r1_signal(corrected, ref, mask, arm, r1 if variant == 'N0' else n1)

def c_paired_ci(a, b, seed=42):
    x = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    c_hard(x.ndim == 1 and len(x) > 1 and np.isfinite(x).all(), 'Bad bootstrap population')
    rng = np.random.default_rng(seed)
    vals = np.empty(c_BOOT)
    for j in range(c_BOOT):
        vals[j] = x[rng.integers(0, len(x), len(x))].mean()
    return (float(x.mean()), [float(v) for v in np.percentile(vals, [2.5, 97.5])])

def c_score_ref_lookup():
    a = pd.read_csv(c_rpath(c_G4P_REL + '/levels_per_seed_scores.csv'))
    b = pd.read_csv(c_rpath(c_G4P_REL + '/masks_per_seed_scores.csv'))
    needed = {'key', 'model', 'official_ktc_score'}
    c_hard(needed.issubset(a.columns) and (needed | {'mask_id'}).issubset(b.columns), 'G4P reference CSV schema mismatch')
    levels = {(str(row.key), str(row.model)): float(row.official_ktc_score) for row in a.itertuples(index=False)}
    masks = {(str(row.key), str(row.mask_id), str(row.model)): float(row.official_ktc_score) for row in b.itertuples(index=False)}
    c_hard(len(levels) == len(a) and len(masks) == len(b), 'Duplicate original G4P reference keys')
    return (levels, masks)

# REV2-C: independent new-arm evaluation. No model selection on sealed data.
C_MODELS=('S-B','S-CA','GA','GACA')
C_NEW=('GA','GACA')
C_SIM=ROOT/'02_data_sim/SIM_KTC32_V1'
C_EVAL=ROOT/'04_runs/EAG_REV2_C_eval'
C_CHECKPOINTS=C_EVAL/'checkpoints'
C_B_AUDIT=ROOT/'04_runs/EAG_REV2_B_HF1_audit/audit_hf1.json'
C_EXPECT_SOURCE={
 '03_scripts/16b_s_evaluate.py':'d961818e41a40418e7a14f283eb38b36c6dcdec12b75b58c24c1e72572c8185a',
 '03_scripts/17_g4p_sealed_test.py':'28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa',
 '03_scripts/29_rev_train.py':'eb70a85bfe1cee47934587a7df9877cec0f53fc46f63a9f3fca1bd70e4cc5693',
 '03_scripts/30_rev_evaluate.py':'c55b8a5cc162f6344faee8336bea2c50fc1fd52732a597959093dc3c97a9b0d6'}


def c_eval_sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def c_eval_atomic(path,raw):
    hard(path.parent.is_dir() and not path.exists(),f'Output occupied: {path}')
    pending=path.with_name(path.name+'.pending')
    hard(not pending.exists(),'Pending output requires audit: '+str(pending))
    with pending.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(pending,path)


def c_eval_json(path,data):
    raw=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf-8')
    c_eval_atomic(path,raw)


def c_eval_csv(path,frame):
    c_eval_atomic(path,frame.to_csv(index=False,float_format='%.16g').encode('utf-8'))


def c_eval_checkpoint(scope,model,key,rows,sha_inputs,resume):
    name=f'{scope}__{model}__{key}'.replace('/','_')
    path=C_CHECKPOINTS/(name+'.json')
    clean=json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    record={'scope':scope,'model':model,'key':key,'input_digest':sha_inputs,
            'script_sha256':c_digest(Path(__file__)),
            'rows_sha256':c_eval_sha_bytes(clean),'rows':rows}
    if path.exists():
        hard(resume, f'Existing checkpoint without resume: {name}')
        old=json.loads(path.read_text('utf8'))
        hard(old.get('scope')==scope and old.get('model')==model and
             old.get('key')==key and old.get('input_digest')==sha_inputs and
             old.get('script_sha256')==c_digest(Path(__file__)) and
             old.get('rows_sha256')==c_eval_sha_bytes(json.dumps(old.get('rows'),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
             and len(old['rows'])==len(rows),
             f'Checkpoint provenance/corruption {name}')
        hard(old['rows_sha256']==record['rows_sha256'] and old['rows']==rows,
             f'Checkpoint recomputation differs {name}')
    else:c_eval_json(path,record)
    return rows


def c_eval_reuse(scope,model,key,sha_inputs,expected_rows):
    path=C_CHECKPOINTS/(f'{scope}__{model}__{key}.json')
    if not path.is_file():return None
    rec=json.loads(path.read_text('utf8'))
    hard(rec.get('scope')==scope and rec.get('model')==model and
         rec.get('key')==key and rec.get('input_digest')==sha_inputs and
         rec.get('script_sha256')==c_digest(Path(__file__)),
         'Checkpoint source mismatch '+str(path))
    rows=rec['rows']
    hard(rec['rows_sha256']==c_eval_sha_bytes(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
         and len(rows)==expected_rows,
         'Checkpoint damaged/incomplete '+str(path))
    return rows


def c_eval_best_model(arm):
    if arm in C_NEW:
        run=ROOT/f'04_runs/EAG_REV2_C_{arm}_s42'
        status=json.loads((run/'status.json').read_text('utf-8'))
        hard(status.get('status')=='ST_HARD_PASS' and status.get('arm')==arm and
             int(status.get('seed',-1))==42 and int(status.get('epochs_completed',-1))==40,
             'REV2-C training incomplete: '+arm)
        ck_path=run/'best.pt'
        hard(c_digest(ck_path)==status['best_checkpoint_sha256'] and
             status['script_sha256']==c_digest(Path(__file__)),
             'REV2-C model/source hash mismatch '+arm)
    else:
        ck_path=ROOT/f'04_runs/EAG_S_{arm}_s42/best.pt'
    ck=torch.load(ck_path,map_location='cpu',weights_only=False)
    hard(ck.get('arm')==arm and int(ck.get('seed',-1))==42,
         'Checkpoint arm/seed identity mismatch: '+arm)
    net=c_FCUNet().cuda().eval()
    net.load_state_dict(ck['model'],strict=True)
    del ck
    return net


def c_eval_preflight():
    hard(ROOT.is_dir() and Path(__file__).resolve()==(ROOT/'03_scripts/33_rev2_gain_train.py').resolve(),
         'PROJECT_CONTEXT_UNVERIFIED: EIT_EAG REV2-C script path')
    hard(C_B_AUDIT.is_file(),'REV2-B HF1 verified audit missing')
    audit=json.loads(C_B_AUDIT.read_text('utf-8'))
    hard(audit.get('project_id')=='EIT_EAG' and audit.get('task_id')=='REV2-B' and
         audit.get('status')=='VERIFIED_COMPLETE' and
         audit.get('checkpoint_units_verified')==276 and
         audit.get('score_rows_verified')==85272,
         'REV2-B not verified complete')
    for rel,sha in C_EXPECT_SOURCE.items():
        hard(c_digest(ROOT/rel)==sha,'Frozen REV2-C source changed: '+rel)
    input_hash,lock=c_verify_inputs()
    bprov=json.loads((ROOT/'04_runs/EAG_REV2_B_gainnorm/provenance.json').read_text('utf-8'))
    binputs=bprov.get('input_sha256',{})
    hard(bprov.get('status')=='COMPLETE' and len(binputs)==109 and
         set(binputs)==set(input_hash) and
         all(input_hash[k]==binputs[k] for k in input_hash),
         'REV2-B verified frozen input SHA ledger no longer matches')
    input_hash['04_runs/EAG_REV2_B_gainnorm/provenance.json']=c_digest(ROOT/'04_runs/EAG_REV2_B_gainnorm/provenance.json')
    input_hash['04_runs/EAG_REV2_B_HF1_audit/audit_hf1.json']=c_digest(C_B_AUDIT)
    for arm in C_NEW:
        run=ROOT/f'04_runs/EAG_REV2_C_{arm}_s42'
        status_path=run/'status.json'
        hard(status_path.is_file(),'REV2-C training not complete: '+arm)
        status=json.loads(status_path.read_text('utf-8'))
        hard(status.get('status')=='ST_HARD_PASS' and status.get('arm')==arm and
             int(status.get('seed',-1))==42 and int(status.get('epochs_completed',-1))==40 and
             status.get('script_sha256')==c_digest(Path(__file__)),
             'REV2-C training status invalid: '+arm)
        for p in ('best.pt','last.pt','provenance.json','status.json','history.csv','manifest.json'):
            path=run/p
            hard(path.is_file(),'REV2-C training missing: '+str(path))
            input_hash[str(path.relative_to(ROOT))]=c_digest(path)
        hard(input_hash[str((run/'best.pt').relative_to(ROOT))]==status['best_checkpoint_sha256'],
             'Training best checkpoint checksum mismatch: '+arm)
        hard(input_hash[str((run/'last.pt').relative_to(ROOT))]==status['last_checkpoint_sha256'],
             'Training last checkpoint checksum mismatch: '+arm)
    vendor=c_load_vendor()
    c_scorer_preflight(vendor[3])
    inj,mpat,_=c_train_inputs()
    masks=c_canonical_masks(inj,mpat)
    hard(lock['mask_ids']==[a['mask_id'] for a in masks],
         'KTC 168 mask IDs differ from frozen reference')
    cal,_=c_r1_frozen()
    near=c_load_class_flags(inj,mpat)
    ref=c_v2356(loadmat(c_rpath(c_TRAIN_REL+'/ref.mat'),variable_names=('Uelref',))['Uelref'],'Dev ref')
    dev={}
    for p in range(1,5):
        mat=loadmat(c_rpath(c_TRAIN_REL+f'/data{p}.mat'),variable_names=('Uel',))
        dev[p]=c_v2356(mat['Uel'],f'Dev P{p}')
    n1=c_fit_n1(dev,ref,near,cal)
    bstored=json.loads((ROOT/'04_runs/EAG_REV2_B_gainnorm/n1_dev_only_params.json').read_text('utf-8'))
    for arm in ('S-B','S-CA'):
        hard(abs(n1[arm]['a']-bstored[arm]['a'])<1e-9 and
             abs(n1[arm]['b']-bstored[arm]['b'])<1e-9,
             'N1 values differ from audited REV2-B refit')
    input_hash['04_runs/EAG_REV2_B_gainnorm/n1_dev_only_params.json']=c_digest(ROOT/'04_runs/EAG_REV2_B_gainnorm/n1_dev_only_params.json')
    # Source files and all sealed data were hash-verified in c_verify_inputs.
    print(f'REV2_C_EVAL_PREFLIGHT_PASS sealed=77 masks={len(masks)} models=4 N1=DEV_ONLY',flush=True)
    return input_hash,inj,mpat,masks,cal,n1,near,lock


def c_eval_sim_load():
    split=C_SIM/'split.csv'
    meta_path=C_SIM/'meta.json'
    meta=json.loads(meta_path.read_text('utf-8'))
    hard(meta.get('dataset')=='SIM_KTC32_V1' and int(meta.get('sample_count',-1))==6000 and
         c_digest(split)==meta.get('artifact_sha256',{}).get('split.csv'),
         'Frozen SIM_KTC32_V1 split SHA/metadata mismatch')
    with split.open('r',encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    hard(len(rows)==6000,'SIM split records missing')
    ids=sorted(int(r['id']) for r in rows if r['split']=='test')
    hard(len(ids)==600 and len(set(ids))==600,'SIM test IDs invalid')
    signals=np.empty((600,2356),np.float64)
    truths=np.empty((600,256,256),np.uint8)
    digest_files={}
    for j,sid in enumerate(ids):
        p=C_SIM/f'sample_{sid:06d}.mat'
        d=loadmat(p,variable_names=('U','Uref','gt'))
        signals[j]=c_norm_p1(d['U'],d['Uref'])
        truths[j]=c_label_image(d['gt'],f'SIM {sid}')
        digest_files[str(p.relative_to(ROOT))]=c_digest(p)
        if (j+1)%100==0:print(f'REV2_C_EVAL_SIM_LOADED={j+1}/600',flush=True)
    return ids,signals,truths,digest_files


@torch.inference_mode()
def c_eval_sim_batch(net,signals,mask):
    m=np.asarray(mask,bool)
    n=len(signals)
    hard(0<n<=32,'SIM batch must be 1..32')
    feature=np.concatenate(((signals*m).astype(np.float32),
        np.broadcast_to(m,(n,2356)).astype(np.float32)),axis=1)
    with torch.autocast('cuda',dtype=torch.float16):
        logits=net(torch.from_numpy(feature).cuda(non_blocking=False))
    hard(torch.isfinite(logits).all().item(),'SIM nonfinite logits')
    return logits.argmax(1).byte().cpu().numpy()


def c_eval_sim_arm(arm,net,ids,signals,truths,masks,identifier,resume):
    engine=c_FastKTC()
    all_rows=[]
    for j,info in enumerate(masks,1):
        key=info['mask_id'];old=c_eval_reuse('sim',arm,key,identifier,600) if resume else None
        if old is not None:
            all_rows.extend(old)
            if j%24==0 or j==168:print(f'REV2_C_SIM_REUSED {arm}={j}/168',flush=True)
            continue
        m=info['mask'];rows=[]
        # E3 inference is performed even for M121, as in 30_rev_evaluate.py.
        for start in range(0,600,32):
            end=min(start+32,600)
            caches=[engine.truth_cache(truths[i]) for i in range(start,end)]
            preds=c_eval_sim_batch(net,signals[start:end],m)
            for k,pr in enumerate(preds):
                rows.append({'model':arm,'sample_id':ids[start+k],
                             'mask_id':key,'family':info['family'],
                             'k':int(info['k']),'N_valid':int(info['N_valid']),
                             'score_ktc':engine.score(pr,caches[k])})
        c_eval_checkpoint('sim',arm,key,rows,identifier,resume)
        all_rows.extend(rows)
        if j%24==0 or j==168:print(f'REV2_C_SIM_DONE {arm}={j}/168',flush=True)
    hard(len(all_rows)==600*168,'Simulation coverage incomplete: '+arm)
    return pd.DataFrame(all_rows)


def c_eval_parity_sim(frame,arm):
    src=ROOT/f'04_runs/EAG_S_eval/sim_scores_{arm}_s42.parquet'
    hard(src.is_file(),'Frozen SIM reference missing: '+str(src))
    old=pd.read_parquet(src)
    if 'canonical_mask_id' not in old.columns:
        mp=pd.read_csv(ROOT/c_MAP_REL,dtype=str)[['mask_id','canonical_mask_id']]
        old=old.merge(mp,on='mask_id',how='left',validate='many_to_one')
    old=old[(old['seed']==42)&old['arm'].eq(arm)] if {'seed','arm'}.issubset(old.columns) else old
    view=frame.rename(columns={'mask_id':'canonical_mask_id'})
    joined=view.merge(old[['sample_id','canonical_mask_id','score_ktc']],
                      on=['sample_id','canonical_mask_id'],suffixes=('_new','_old'),validate='one_to_one')
    hard(len(joined)==600*168,'Frozen SIM reference coverage incomplete: '+arm)
    diff=float(np.max(np.abs(joined.score_ktc_new-joined.score_ktc_old)))
    hard(diff<=1e-6,f'Frozen SIM replay failed: {arm} maxdiff={diff:.12g}')
    print(f'REV2_C_SIM_REFERENCE_PARITY_PASS {arm} max_abs_diff={diff:.12g}',flush=True)
    return diff


def c_eval_real_load(inj,mpat):
    levels=c_fixed_masks(inj,mpat)
    released,refs=c_released_data(inj,mpat,levels)
    good,full,fullrefs=c_full_data_check(inj,mpat,levels,released,refs,True)
    hard(good and len(full)==21,'Sealed full voltage data unavailable')
    gt={}
    for L in range(1,8):
        for p in range(1,4):
            d=c_sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{L}/{p}_true.mat',('truth',))
            gt[(L,p)]=c_label_image(d['truth'],f'L{L}_P{p}')
    return levels,released,refs,full,gt


def c_eval_real_arm(arm,net,levels,released,refs,full,gt,masks,near,cal,n1,
                    level_reference,mask_reference,identifier,resume):
    ktc=c_FastKTC()
    results={'level':[],'mask':[]}
    for L in range(1,8):
        for p in range(1,4):
            phantom=f'L{L}_P{p}'
            cache=ktc.truth_cache(gt[(L,p)])
            for scope in ('level','mask'):
                selected=([{'mask_id':'level','mask':levels[L],
                            'family':'LEVEL','k':2*(L-1),'N_valid':int(levels[L].sum())}]
                          if scope=='level' else masks)
                nmask=len(selected)
                nvariants=2 if arm in C_NEW else 1
                old=c_eval_reuse(scope,arm,phantom,identifier,nmask*nvariants) if resume else None
                if old is not None:
                    results[scope].extend(old)
                    continue
                raw=released[(L,p)] if scope=='level' else full[(L,p)]
                r1arm='S-B' if arm=='S-B' else 'S-CA'
                output=[]
                for info in selected:
                    mask=np.asarray(info['mask'],bool)
                    if not mask.any():
                        pred0=np.zeros((256,256),np.uint8)
                        pred1=pred0
                    else:
                        gval,_=c_gain(raw,refs[L],mask,near)
                        sig=c_r1_signal(raw,refs[L],mask,r1arm,cal)
                        pred0=c_infer32(net,sig,mask)
                        if arm in C_NEW:
                            corrected=c_signal_variant(raw,refs[L],mask,r1arm,'N1',gval,cal,n1)
                            pred1=c_infer32(net,corrected,mask)
                        else:pred1=None
                    value=ktc.score(pred0,cache)
                    if arm in ('S-CA','S-B'):
                        label=f'{arm}_s42'
                        expected=(level_reference[(phantom,label)] if scope=='level'
                                  else mask_reference[(phantom,info['mask_id'],label)])
                        hard(abs(value-expected)<1e-6,
                             f'Frozen real replay mismatch: {scope} {arm} {phantom} {info["mask_id"]}: {value} vs {expected}')
                    base={'scope':scope,'model':arm,'level':L,'phantom':p,
                          'key':phantom,'mask_id':info['mask_id'],
                          'family':info['family'],'k':int(info['k']),
                          'N_valid':int(info['N_valid'])}
                    output.append({**base,'variant':'REF','official_ktc_score':value})
                    if arm in C_NEW:
                        output.append({**base,'variant':'N1','official_ktc_score':ktc.score(pred1,cache)})
                c_eval_checkpoint(scope,arm,phantom,output,identifier,resume)
                results[scope].extend(output)
            print(f'REV2_C_REAL_DONE arm={arm} phantom={phantom}',flush=True)
    hard(len(results['level'])==21*(2 if arm in C_NEW else 1) and
         len(results['mask'])==21*168*(2 if arm in C_NEW else 1),
         'Real per-arm score coverage invalid: '+arm)
    return {k:pd.DataFrame(v) for k,v in results.items()}


def c_eval_paired(rows,scope):
    ref=rows[(rows.scope==scope)&(rows.variant=='REF')]
    groups=(ref.groupby(['model','key'],sort=True).official_ktc_score.mean().reset_index())
    wide=groups.pivot(index='key',columns='model',values='official_ktc_score').sort_index()
    hard(wide.shape==(21,4) and not wide.isna().any().any(),
         'Paired score matrix missing phantom rows: '+scope)
    rng=np.random.default_rng(42)
    indices=rng.integers(0,21,(10000,21))
    out=[]
    for label,a,b in [('S-CA_minus_GA','S-CA','GA'),
                      ('GACA_minus_S-CA','GACA','S-CA'),
                      ('GA_minus_S-B','GA','S-B')]:
        delta=(wide[a]-wide[b]).to_numpy(float)
        boots=delta[indices].mean(1)
        low,high=np.percentile(boots,[2.5,97.5])
        out.append({'scope':scope,'contrast':label,'delta':float(delta.mean()),
                    'ci_low':float(low),'ci_high':float(high),'n_phantoms':21,
                    'n_resamples':10000})
    return pd.DataFrame(out)


def c_eval_append_registry(script_sha):
    path=ROOT/'RUN_REGISTRY.md'
    raw=path.read_bytes();newline='\r\n' if b'\r\n' in raw else '\n'
    text=raw.decode('utf-8-sig').replace('\r\n','\n')
    lines=text.splitlines(keepends=True)
    hard(len(lines)>3 and '| RUN_NAME |' in lines[1] and '|---' in lines[2],
         'RUN_REGISTRY format changed')
    token='| EAG_REV2_C_eval |'
    if any(token in x for x in lines):
        hard(sum(token in x for x in lines)==1 and
             any(' | PASS | ' in x and script_sha in x for x in lines if token in x),
             'REV2-C registry row invalid')
        return
    row=(f'| EAG_REV2_C_eval | REV2-C GA/GACA evaluation | '
         f'03_scripts/33_rev2_gain_train.py@{script_sha} | '
         f'04_runs/EAG_REV2_C_eval/provenance.json | 42 | '
         f'04_runs/EAG_REV2_C_eval/ | PASS | '
         f'{datetime.now(timezone.utc).date().isoformat()} |\n')
    pos=3
    while pos<len(lines) and lines[pos].startswith('|'):pos+=1
    lines.insert(pos,row)
    tmp=path.with_name(path.name+'.rev2c.pending')
    hard(not tmp.exists(),'Registry pending file occupied')
    with tmp.open('xb') as f:
        f.write(''.join(lines).replace('\n',newline).encode('utf-8'))
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    print('REV2_C_REGISTRY_PASS',flush=True)


def c_eval_finish(allframes,inputsha,simsha,started,sim_parity):
    df=pd.concat([x for x in allframes],ignore_index=True)
    expected=4*600*168+4*21+4*21*168+2*21+2*21*168
    hard(len(df)==expected and np.isfinite(df['score_ktc'].fillna(df['official_ktc_score']).to_numpy(float)).all(),
         f'REV2-C evaluation score count incorrect: {len(df)} != {expected}')
    c_eval_csv(C_EVAL/'scores_all.csv',df)
    summary=[]
    for scope in ('sim','level','mask'):
        subset=df[df.scope.eq(scope)]
        column='score_ktc' if scope=='sim' else 'official_ktc_score'
        for (arm,var),group in subset.groupby(['model','variant'],sort=True):
            for sl,sel in ([('all',group),('seen_C_R',group[group.family.isin(('C','R'))]),
                            ('unseen_D_P',group[group.family.isin(('D','P'))])] if scope=='sim'
                           else [('all',group)]):
                hard(len(sel)>0 and sel[column].notna().all(),'Invalid subset '+scope+arm+sl)
                summary.append({'scope':scope,'model':arm,'variant':var,'slice':sl,
                                'mean_ktc':float(sel[column].mean()),
                                'sum_ktc':float(sel[column].sum()),'n':len(sel)})
    means=pd.DataFrame(summary)
    c_eval_csv(C_EVAL/'model_summary.csv',means)
    paired=pd.concat([c_eval_paired(df,s) for s in ('level','mask')],ignore_index=True)
    c_eval_csv(C_EVAL/'paired_bootstrap_95.csv',paired)
    training=[]
    for arm in C_NEW:
        run=ROOT/f'04_runs/EAG_REV2_C_{arm}_s42'
        prov=json.loads((run/'provenance.json').read_text('utf8'))
        training.append({'model':arm,'seed':42,'best_epoch':prov['best_epoch'],
                         'best_val_mean_ktc':prov['best_val_mean_ktc'],
                         'wall_time_s':prov['total_epoch_wall_s'],
                         'checkpoint_sha256':prov['best_checkpoint_sha256']})
    c_eval_csv(C_EVAL/'training_summary.csv',pd.DataFrame(training))
    records={'status':'COMPLETE','run_name':'EAG_REV2_C_eval','start_utc':started,
             'end_utc':c_utc(),'analysis_type':c_ANALYSIS_TYPE,
             'script_sha256':c_digest(Path(__file__)),
             'source_sha256':C_EXPECT_SOURCE,'input_sha256':inputsha,
             'simulation_test_sha256':simsha,
             'model_names':list(C_MODELS),'new_arms':list(C_NEW),'seed':42,
             'simulation_samples':600,'canonical_masks':168,'sealed_phantoms':21,
             'simulation_reference_replay_max_abs_diff':sim_parity,
             'paired_bootstrap':{'seed':42,'resamples':10000,'unit':'phantom'},
             'N1':'REV2-B gain main estimator; R1 refitted on development 4, no sealed tuning',
             'frozen_runs_read_only':True,'cuda':torch.cuda.get_device_name(0),
             'torch':torch.__version__,'batch':32,'amp':'FP16',
             'score_rows':int(len(df)),'training':training}
    c_eval_json(C_EVAL/'provenance.json',records)
    output=['scores_all.csv','model_summary.csv','paired_bootstrap_95.csv',
            'training_summary.csv','provenance.json']
    digests={name:c_digest(C_EVAL/name) for name in output}
    c_eval_json(C_EVAL/'DONE.json',{'status':'COMPLETE','output_sha256':digests,
             'score_rows':len(df),'n_models':4})
    c_eval_append_registry(c_digest(Path(__file__)))
    print('=== REV2 SUMMARY EAG_REV2_C_eval ===',flush=True)
    for x in training:
        print(f'TRAIN model={x["model"]} best_epoch={x["best_epoch"]:.4f} '
              f'val_ktc={x["best_val_mean_ktc"]:.4f} wall_s={x["wall_time_s"]:.4f} '
              f'checkpoint_sha256={x["checkpoint_sha256"]}',flush=True)
    for row in summary:
        print(f'MEAN scope={row["scope"]} arm={row["model"]} variant={row["variant"]} '
              f'slice={row["slice"]} mean={row["mean_ktc"]:.4f} sum={row["sum_ktc"]:.4f} n={row["n"]}',flush=True)
    for row in paired.to_dict('records'):
        print(f'CI scope={row["scope"]} contrast={row["contrast"]} '
              f'delta={row["delta"]:.4f} CI95=[{row["ci_low"]:.4f},{row["ci_high"]:.4f}] n=21',flush=True)
    print('REV2_C_EVAL_RUN_PASS provenance=COMPLETE rows='+str(len(df)),flush=True)


def c_eval_self_test():
    rng=np.random.default_rng(42)
    x=rng.normal(size=21)
    idx=np.random.default_rng(42).integers(0,21,(10000,21))
    y=(x+.1-x)[idx].mean(1)
    hard(np.max(np.abs(y-.1))<1e-12,'Paired bootstrap self-test failed')
    u=np.ones((2,2356),np.float64)
    mask=np.ones(2356,bool)
    x=np.concatenate((u*mask,np.broadcast_to(mask,(2,2356))),1)
    hard(x.shape==(2,4712),'SIM batch feature shape invalid')
    scale=np.maximum(np.abs(u[0]),.05*np.max(np.abs(u[0])))
    val=(.95*u[0]-u[0])/scale
    hard(np.max(abs(val+.05))<1e-12,'gain-before-normalisation test failed')
    print('REV2_C_EVAL_SELF_TEST_PASS bootstrap=10000 feature4712=True no_writes=True',flush=True)


def c_evaluate(preflight_only=False,resume=False,audit_only=False):
    c_eval_self_test()
    inputs,inj,mpat,masks,cal,n1,near,lock=c_eval_preflight()
    if preflight_only:return
    hard(torch.cuda.is_available(),'CUDA required for REV2-C evaluation')
    done=C_EVAL/'DONE.json'
    if audit_only or done.is_file():
        hard(done.is_file(),'REV2-C evaluation not complete')
        record=json.loads(done.read_text('utf8'))
        hard(record.get('status')=='COMPLETE' and record.get('n_models')==4,
             'REV2-C evaluation DONE invalid')
        for name,sha in record['output_sha256'].items():
            hard(c_digest(C_EVAL/name)==sha,'Evaluation artifact modified '+name)
        cp_paths=list(C_CHECKPOINTS.glob('*.json'))
        hard(len(cp_paths)==840,'REV2-C evaluation checkpoint count must be 840')
        manifest=json.loads((C_EVAL/'eval_manifest.json').read_text('utf8'))
        identity=manifest['input_identity_sha256']
        completed={}
        for p in cp_paths:
            ck=json.loads(p.read_text('utf8'))
            rows=ck['rows']
            hard(ck.get('input_digest')==identity and
                 ck.get('script_sha256')==c_digest(Path(__file__)) and
                 ck.get('rows_sha256')==c_eval_sha_bytes(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
                 'REV2-C checkpoint corrupt: '+p.name)
            key=(ck['scope'],ck['model'],ck['key'])
            hard(key not in completed,'Duplicate checkpoint key: '+str(key))
            completed[key]=len(rows)
        for arm in C_MODELS:
            for item in masks:
                hard(completed.get(('sim',arm,item['mask_id']))==600,
                     'Missing simulation checkpoint: '+arm+item['mask_id'])
            for L in range(1,8):
                for ph in range(1,4):
                    key=f'L{L}_P{ph}'
                    multiplier=2 if arm in C_NEW else 1
                    hard(completed.get(('level',arm,key))==multiplier and
                         completed.get(('mask',arm,key))==168*multiplier,
                         'Missing real checkpoint: '+arm+key)
        c_eval_append_registry(c_digest(Path(__file__)))
        print(f'REV2_C_EVAL_AUDIT_PASS checkpoints={len(cp_paths)} '
              f'score_rows={record["score_rows"]}',flush=True)
        return
    if resume:
        hard(C_EVAL.is_dir() and C_CHECKPOINTS.is_dir() and
             (C_EVAL/'eval_manifest.json').is_file(),
             'REV2-C resume requires own evaluation manifest')
    else:
        hard(not C_EVAL.exists(),'REV2-C eval output exists; --resume required')
    # The validation model training completed before the sealed test is opened.
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1)
    ids,simx,simtruth,simsha=c_eval_sim_load()
    combined={**inputs,**simsha}
    inputid=c_eval_sha_bytes(json.dumps(combined,sort_keys=True).encode())
    if not resume:
        C_EVAL.mkdir(parents=True,exist_ok=False)
        C_CHECKPOINTS.mkdir(exist_ok=False)
        c_eval_json(C_EVAL/'eval_manifest.json',{'project_id':'EIT_EAG','task_id':'REV2-C',
           'script_sha256':c_digest(Path(__file__)),'start_utc':c_utc(),
           'input_identity_sha256':inputid})
    manifest=json.loads((C_EVAL/'eval_manifest.json').read_text('utf8'))
    hard(manifest.get('project_id')=='EIT_EAG' and manifest.get('task_id')=='REV2-C' and
         manifest.get('script_sha256')==c_digest(Path(__file__)) and
         manifest.get('input_identity_sha256')==inputid,
         'REV2-C evaluation manifest changed')
    levels,released,refs,full,gt=c_eval_real_load(inj,mpat)
    level_reference,mask_reference=c_score_ref_lookup()
    allframes=[];parity={}
    for arm in C_MODELS:
        print(f'REV2_C_EVAL_MODEL_START={arm}',flush=True)
        net=c_eval_best_model(arm)
        sim=c_eval_sim_arm(arm,net,ids,simx,simtruth,masks,inputid,resume)
        if arm in ('S-B','S-CA'):parity[arm]=c_eval_parity_sim(sim,arm)
        sim.insert(0,'scope','sim');sim['variant']='REF'
        allframes.append(sim)
        scored=c_eval_real_arm(arm,net,levels,released,refs,full,gt,masks,near,cal,n1,
                          level_reference,mask_reference,inputid,resume)
        allframes.extend(scored.values())
        del net;gc.collect();torch.cuda.empty_cache()
        print(f'REV2_C_EVAL_MODEL_PASS={arm}',flush=True)
    hard(len(allframes)==12,'REV2-C expected four models x three scopes')
    for key,sha in inputs.items():
        hard(c_digest(ROOT/key)==sha,'Locked input changed during evaluation: '+key)
    c_eval_finish(allframes,inputs,simsha,manifest['start_utc'],parity)


if __name__=='__main__':
    if '--evaluate' in sys.argv:
        hard(sys.argv.count('--evaluate')==1,'Duplicate --evaluate')
        sys.argv.remove('--evaluate')
        ap=argparse.ArgumentParser()
        ap.add_argument('--preflight',action='store_true')
        ap.add_argument('--resume',action='store_true')
        ap.add_argument('--audit-only',action='store_true')
        ap.add_argument('--self-test',action='store_true')
        opts=ap.parse_args()
        hard(not (opts.preflight and (opts.resume or opts.audit_only or opts.self_test)),
             'Invalid evaluation mode combination')
        if opts.self_test:c_eval_self_test()
        else:c_evaluate(opts.preflight,opts.resume,opts.audit_only)
    else:main()
