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
RUN = None  # Selected in main() from required --arm
ARM = None
PREREG = ROOT / "06_prereg/M_PREREG_V1.md"
LIBRARY = ROOT / "04_runs/EAG_M0b_contact_phys/library_phys.npz"
LIBRARY_SHA = "7b030819cd2630fcc7cb0ca730cb9cd3f93221e284dc4f36e89ad96874a61f87"
PREREG_SHA = "5920e891c02ada73ad2536df3190cf53fa8b3292e2812edd9c2bf7dedbcca950"
B0_SCRIPT_SHA = "2c8a27b1e663cc0c2212bee24569e7d332576aca2eea8c82450a211bb27b76bd"
REF = ROOT / "03_scripts/ktc_vendor_matlab/TrainingData/ref.mat"
VENDOR = ROOT / "03_scripts/ktc_vendor"
SCRIPT = Path(__file__).resolve()

SEED = 42
EPOCHS = 150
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
    hard(not any(x.lower().startswith("evaluationdata") or
                 x.lower() == "sim_ktc32_v2" for x in p.parts),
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


def trainset_rng_selftest(physical_mask):
    # Verify the base mask/noise stream is untouched by M2 and independent RNGs.
    ref = np.ones((1, 2356), dtype=np.float64)
    u = ref.copy()
    gt = np.zeros((1, 256, 256), dtype=np.uint8)
    oncur = np.zeros(2356, bool)
    b0 = TrainSet(u, ref, gt, physical_mask, "B0", oncur, None)
    m2 = TrainSet(u, ref, gt, physical_mask, "M2", oncur, None)
    for _ in range(128):
        b0.__getitem__(0)
        m2.__getitem__(0)
    hard(b0.rng.bit_generator.state == m2.rng.bit_generator.state,
         "M2 consumed the B0 RNG stream differently")
    print("MT_BASE_RNG_IDENTITY_PASS", flush=True)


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


def make_input(u, ref, mask, rng=None, gain_rng=None):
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
    if gain_rng is not None:
        g = float(np.exp(gain_rng.uniform(np.log(0.67), np.log(1.5))))
        hard(np.isfinite(g) and 0.67 <= g <= 1.5,
             "invalid augmentation gain")
        signal = signal * g
    signal = signal * mask
    x = np.concatenate((signal, mask)).astype(np.float32)
    hard(x.shape == (4712,), "D2 input dimension mismatch")
    hard(np.isfinite(x).all(), "nonfinite D2 input")
    hard(np.all(x[:2356][mask == 0] == 0),
         "masked signal must be exactly zero")
    return x


class TrainSet(Dataset):
    def __init__(self, u, ref, gt, physical_mask, arm, oncur, library):
        self.u = u
        self.ref = ref
        self.gt = gt
        self.physical_mask = physical_mask
        self.rng = np.random.default_rng(SEED)
        self.arm = arm
        self.oncur = np.asarray(oncur, dtype=bool)
        self.full_mask = physical_mask([])[0]
        self.library = library
        self.contact_rng = (np.random.default_rng(3042)
                            if arm in ("M1", "M3") else None)
        self.curriculum_rng = (np.random.default_rng(2042)
                               if arm in ("M2", "M3") else None)
        hard(arm in ("B0", "M1", "M2", "M3"), "Unexpected M training arm")
        if self.contact_rng is not None:
            hard(library is not None and library.shape == (4000, 2356),
                 "Contact augmentation requires verified library")

    def __len__(self):
        return len(self.gt)

    def __getitem__(self, index):
        # Preserve exactly the B0 random draws from self.rng.
        if self.rng.random() < 0.2:
            mask = self.full_mask
        else:
            k = int(self.rng.choice([2, 4, 6, 8, 10, 12]))
            if self.rng.random() < 0.5:
                start = int(self.rng.integers(0, 32))
                off = ((start + np.arange(k)) % 32) + 1
                mask = self.physical_mask(off)[0]
            else:
                off = self.rng.choice(
                    np.arange(1, 33), size=k, replace=False,
                )
                # Only the random-set branch permits curriculum replacement.
                # The 4 alternatives and probability draw use a separate RNG.
                if self.curriculum_rng is not None and self.curriculum_rng.random() < .5:
                    candidates = []
                    for _ in range(4):
                        candidate_off = self.curriculum_rng.choice(
                            np.arange(1, 33), size=k, replace=False,
                        )
                        candidate_mask, n_inj = self.physical_mask(candidate_off)
                        candidates.append((n_inj, candidate_mask))
                    # Stable first-candidate tie break.
                    mask = min(candidates, key=lambda item: item[0])[1]
                else:
                    mask = self.physical_mask(off)[0]

        u = self.u[index]
        if self.contact_rng is not None and self.contact_rng.random() < .5:
            n = int(self.contact_rng.integers(0, 4000))
            sign = 1.0 if int(self.contact_rng.integers(0, 2)) else -1.0
            # Apply physical contact perturbation to raw U before B0 noise,
            # normalisation and masking; do not modify reference voltage.
            u = u + sign * self.library[n]
        x = make_input(u, self.ref[index], mask, self.rng, None)
        y = self.gt[index].astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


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

    print("MT_KTC_EQUIVALENCE_PASS", flush=True)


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
            x = np.concatenate(
                (normalized * m, m), axis=1
            ).astype(np.float32)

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
                f"MT_VAL_PROGRESS samples={end}/{len(vg)} "
                f"scores={count}",
                flush=True,
            )

    hard(count == 600 * 13, "validation coverage mismatch")

    mean_score = total_score / count
    hard(np.isfinite(mean_score), "nonfinite mean KTC")
    return float(mean_score)


def preflight(train_ids, val_ids, masks):
    u, ref, _ = read_sample(train_ids[0])
    read_sample(val_ids[0])

    x = make_input(u, ref, masks[0])

    model = FCUNet().cuda().eval()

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

    print("MT_PREFLIGHT_PASS", flush=True)
    print("MT_DATASET: SIM_KTC32_V1")
    print("MT_SEED: 42")
    print("MT_TRAIN_SAMPLES: 4800")
    print("MT_VAL_SAMPLES: 600")
    print("MT_VAL_MASKS: 13")
    print("MT_VAL_PREDICTIONS_PER_EPOCH: 7800")
    print("MT_GPU:", torch.cuda.get_device_name(0))
    print("MT_OFFICIAL_TRAINING_STARTED: False")
    print("MT_B0_AND_BLOCK_C_UNTOUCHED")


def main():
    global ARM, RUN
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("M1", "M2", "M3"), required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    ARM = args.arm
    RUN = ROOT / f"04_runs/EAG_M_{ARM}_seed42"
    training = not (args.preflight or args.resume or args.self_test)
    hard(PREREG.is_file(), "M preregistration missing at 06_prereg/M_PREREG_V1.md")
    hard(sha256(PREREG) == PREREG_SHA, "M preregistration SHA mismatch")
    base_script = safe_input(ROOT / "03_scripts/05_train_b0_seed42.py")
    hard(base_script.is_file() and sha256(base_script) == B0_SCRIPT_SHA,
         "Frozen B0 training source SHA mismatch")

    hard(LIBRARY.is_file() and sha256(LIBRARY) == LIBRARY_SHA,
         "M0b library missing or SHA256 mismatch")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    hard(torch.cuda.is_available(), "CUDA unavailable")

    if training:
        hard(not RUN.exists(), "D2T run directory already exists")

    if args.resume:
        hard(RUN.is_dir(), "D2T run directory missing")
        hard((RUN / "last.pt").is_file(), "last.pt missing")
        hard(not (RUN / "status.json").exists(),
             "Completed arm cannot resume")
        hard(not (RUN / "resume_attempt.json").exists(),
             "Only one documented resume is permitted")

    train_ids, val_ids, masks, physical_mask, hashes = frozen_preflight()
    hashes["04_runs/EAG_M0b_contact_phys/library_phys.npz"] = LIBRARY_SHA
    metric_preflight()
    oncur = oncurrent_from_protocol(REF)
    oncur_sha = hashlib.sha256(np.ascontiguousarray(oncur).tobytes()).hexdigest()
    hashes["03_scripts/05_train_b0_seed42.py"] = B0_SCRIPT_SHA
    hashes["06_prereg/M_PREREG_V1.md"] = PREREG_SHA
    hard(len(masks) == 13, "validation masks mismatch")
    print(f"MT_ARM={ARM} MT_ONCUR_SHA256={oncur_sha}", flush=True)

    if args.preflight or args.self_test:
        trainset_rng_selftest(physical_mask)
        preflight(train_ids, val_ids, masks)
        print("MT_LIBRARY_SHA256_PASS", flush=True)
        return

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    source_hash = sha256(SCRIPT)

    # Track hashes for every training/validation MAT read. On resume require
    # exactly the same ordered per-file hashes before loading checkpoints.
    sample_manifest = [{"sample_id": int(sid),
                        "split": "train" if i < 4800 else "val",
                        "sha256": sha256(V1 / f"sample_{sid:06d}.mat")}
                       for i, sid in enumerate(train_ids + val_ids)]
    sample_digest = hashlib.sha256(
        json.dumps(sample_manifest, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    print(f"MT_SAMPLE_INPUTS_SHA256={sample_digest}", flush=True)
    manifest = {
        "arm": ARM,
        "oncur_sha256": oncur_sha,
        "oncur_channels": 284,
        "physical_library_sha256": LIBRARY_SHA,
        "contact_probability": 0.5 if ARM in ("M1", "M3") else 0.0,
        "curriculum_probability": 0.5 if ARM in ("M2", "M3") else 0.0,
        "curriculum_candidates": 4 if ARM in ("M2", "M3") else 0,
        "rng_seeds": {"B0_mask_noise": 42, "loader": 42,
                      "contact": 3042 if ARM in ("M1", "M3") else None,
                      "curriculum": 2042 if ARM in ("M2", "M3") else None},
        "prereg_sha256": PREREG_SHA,
        "b0_source_sha256": B0_SCRIPT_SHA,
        "dataset": "SIM_KTC32_V1",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "validation_samples": 600,
        "validation_masks": 13,
        "checkpoint_selection": "max mean official KTC",
        "script_sha256": source_hash,
        "frozen_hashes": hashes,
        "sample_sha256_manifest": sample_digest,
        "sample_count_hashed": 5400,
        "test_split_evaluated": False,
    }

    print("MT_LOADING_TRAIN=4800", flush=True)
    tu, tr, tg = load_partition(train_ids)

    print("MT_LOADING_VAL=600", flush=True)
    vu, vr, vg = load_partition(val_ids)

    library = physical_library() if ARM in ("M1", "M3") else None
    dataset = TrainSet(tu, tr, tg, physical_mask, ARM, oncur, library)
    generator = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=generator,
    )

    model = FCUNet().cuda()

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            WEIGHTS, dtype=torch.float32, device="cuda"
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )
    scaler = torch.amp.GradScaler("cuda")
    engine = FastKTC((256, 256))

    start_epoch = 0
    best_score = -float("inf")
    best_epoch = 0
    history = []

    if training:
        RUN.mkdir(parents=True, exist_ok=False)
        atomic_json(RUN / "sample_input_sha256.json", sample_manifest)
        atomic_json(RUN / "manifest.json", manifest)

    if args.resume:
        saved_manifest = json.loads(
            (RUN / "manifest.json").read_text(encoding="utf-8")
        )
        hard(saved_manifest == manifest, "resume manifest mismatch")
        sample_snapshot = RUN / "sample_input_sha256.json"
        hard(sample_snapshot.is_file(), "sample SHA manifest missing")
        hard(json.loads(sample_snapshot.read_text(encoding="utf-8")) ==
             sample_manifest, "sample SHA manifest changed")

        checkpoint = torch.load(
            RUN / "last.pt",
            map_location="cpu",
            weights_only=False,
        )

        hard(
            checkpoint["script_sha256"] == source_hash,
            "resume script SHA256 mismatch",
        )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])

        dataset.rng.bit_generator.state = checkpoint["numpy_rng"]
        if dataset.contact_rng is not None:
            hard(checkpoint.get("contact_rng") is not None, "Contact RNG missing")
            dataset.contact_rng.bit_generator.state = checkpoint["contact_rng"]
        if dataset.curriculum_rng is not None:
            hard(checkpoint.get("curriculum_rng") is not None, "Curriculum RNG missing")
            dataset.curriculum_rng.bit_generator.state = checkpoint["curriculum_rng"]
        generator.set_state(checkpoint["loader_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])

        start_epoch = int(checkpoint["epoch"])
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        history = checkpoint["history"]

        hard(
            len(history) == start_epoch,
            "resume history mismatch",
        )
        hard(
            0 <= start_epoch <= EPOCHS,
            "resume epoch invalid",
        )

        best_path = RUN / "best.pt"

        if best_epoch == start_epoch:
            repair = not best_path.is_file()

            if not repair:
                existing_best = torch.load(
                    best_path,
                    map_location="cpu",
                    weights_only=False,
                )
                repair = (
                    int(existing_best["epoch"]) != best_epoch
                )
                del existing_best

            if repair:
                atomic_checkpoint(best_path, checkpoint)
        else:
            hard(best_path.is_file(), "best.pt missing")
            existing_best = torch.load(
                best_path,
                map_location="cpu",
                weights_only=False,
            )
            hard(
                int(existing_best["epoch"]) == best_epoch,
                "best.pt epoch inconsistent with last.pt",
            )
            del existing_best

        atomic_json(RUN / "resume_attempt.json", {
            "arm": ARM, "start_epoch": start_epoch,
            "source_script_sha256": source_hash,
            "utc": datetime.now(timezone.utc).isoformat(),
            "allowed_resume_attempts": 1,
        })
        atomic_history(history)
        del checkpoint

    print(
        f"MT_TRAIN_START epoch={start_epoch + 1} "
        f"seed={SEED} workers=0",
        flush=True,
    )

    for epoch in range(start_epoch + 1, EPOCHS + 1):
        epoch_start = perf_counter()
        train_start = perf_counter()

        model.train()
        torch.cuda.reset_peak_memory_stats()

        loss_sum = 0.0
        sample_count = 0

        for step, (x, y) in enumerate(loader, 1):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits.float(), y)

            hard(
                bool(torch.isfinite(loss).item()),
                f"nonfinite loss at epoch {epoch}",
            )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item()) * len(x)
            sample_count += len(x)

            if step % 50 == 0 or step == len(loader):
                print(
                    f"MT_TRAIN_PROGRESS epoch={epoch}/{EPOCHS} "
                    f"batch={step}/{len(loader)}",
                    flush=True,
                )

        torch.cuda.synchronize()
        train_s = perf_counter() - train_start

        hard(sample_count == 4800, "train coverage mismatch")
        mean_loss = loss_sum / sample_count

        val_start = perf_counter()
        val_score = validate(
            model, vu, vr, vg, masks, engine
        )
        torch.cuda.synchronize()
        val_s = perf_counter() - val_start

        improved = val_score > best_score
        if improved:
            best_score = val_score
            best_epoch = epoch

        scheduler.step()

        epoch_s = perf_counter() - epoch_start
        peak_mib = (
            torch.cuda.max_memory_allocated() / 1048576
        )

        history.append({
            "epoch": epoch,
            "train_loss": mean_loss,
            "val_mean_ktc": val_score,
            "train_s": train_s,
            "validation_s": val_s,
            "epoch_s": epoch_s,
            "gpu_peak_mib": peak_mib,
        })

        checkpoint = {
            "epoch": epoch,
            "seed": SEED,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "history": history,
            "numpy_rng": dataset.rng.bit_generator.state,
            "contact_rng": (dataset.contact_rng.bit_generator.state
                            if dataset.contact_rng is not None else None),
            "curriculum_rng": (dataset.curriculum_rng.bit_generator.state
                               if dataset.curriculum_rng is not None else None),
            "arm": ARM, "oncur_sha256": oncur_sha,
            "loader_rng": generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "script_sha256": source_hash,
        }

        atomic_checkpoint(RUN / "last.pt", checkpoint)

        if improved:
            atomic_checkpoint(RUN / "best.pt", checkpoint)

        atomic_history(history)

        print(
            f"MT_EPOCH_PASS {epoch}/{EPOCHS} "
            f"loss={mean_loss:.6f} "
            f"val_ktc={val_score:.8f} "
            f"best_epoch={best_epoch} "
            f"best_ktc={best_score:.8f} "
            f"epoch_s={epoch_s:.1f}",
            flush=True,
        )

    hard(len(history) == EPOCHS, "history incomplete")
    hard((RUN / "best.pt").is_file(), "best checkpoint missing")

    atomic_json(RUN / "status.json", {
        "status": "MT_HARD_PASS",
        "arm": ARM, "oncur_sha256": oncur_sha,
        "dataset": "SIM_KTC32_V1",
        "seed": SEED,
        "epochs_completed": EPOCHS,
        "best_epoch": best_epoch,
        "best_val_mean_ktc": best_score,
        "validation_predictions_per_epoch": 7800,
        "best_checkpoint_sha256": sha256(RUN / "best.pt"),
        "last_checkpoint_sha256": sha256(RUN / "last.pt"),
        "test_split_evaluated": False,
    })

    print("MT_EXECUTION_COMPLETE", flush=True)
    print("MT_BEST_EPOCH:", best_epoch, flush=True)
    print("MT_BEST_VAL_MEAN_KTC:", best_score, flush=True)
    print("MT_B0_AND_BLOCK_C_UNTOUCHED", flush=True)


if __name__ == "__main__":
    main()
