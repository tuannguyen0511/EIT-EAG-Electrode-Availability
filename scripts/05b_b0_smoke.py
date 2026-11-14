from pathlib import Path
from time import perf_counter
import csv
import hashlib
import inspect
import json
import os
import random
import sys

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "02_data_sim/SIM_KTC32_V1"
RUN = ROOT / "04_runs/EAG_B0_smoke_official"
REF = ROOT / "03_scripts/ktc_vendor_matlab/TrainingData/ref.mat"
SPLIT = V1 / "split.csv"

SEED = 42
BATCH = 32
N_TRAIN = 64
N_VAL = 8
WEIGHTS = [1.0979726743466363,
           22.288398841809965,
           22.54073213841837]


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD STOP: " + message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_val_masks():
    candidates = [V1 / "val_masks_v1.json"]
    candidates += list(
        (ROOT / "04_runs").glob("*/val_masks_v1.json")
    )
    found = [p for p in candidates if p.is_file()]
    hard(bool(found), "frozen val_masks_v1.json missing")
    hard(len({sha256(p) for p in found}) == 1,
         "conflicting frozen validation mask files")
    return found[0]


hard(not RUN.exists(), "run directory already exists")
hard(V1.is_dir(), "V1 missing")
hard(REF.is_file(), "reference MAT missing")
hard(SPLIT.is_file(), "frozen split.csv missing")
hard(torch.cuda.is_available(), "CUDA unavailable")

VAL_MASKS_PATH = find_val_masks()

with SPLIT.open(newline="", encoding="utf-8-sig") as f:
    split_rows = list(csv.DictReader(f))

hard(len(split_rows) == 6000, "split must contain 6000 rows")

train_ids = [int(r["id"]) for r in split_rows
             if r["split"] == "train"]
val_ids = [int(r["id"]) for r in split_rows
           if r["split"] == "val"]
test_ids = [int(r["id"]) for r in split_rows
            if r["split"] == "test"]

hard((len(train_ids), len(val_ids), len(test_ids))
     == (4800, 600, 600), "frozen split counts mismatch")
hard(len(set(train_ids + val_ids + test_ids)) == 6000,
     "duplicate sample IDs in split")

ref_data = loadmat(REF, variable_names=["Injref", "Mpat"])
inj = np.asarray(ref_data["Injref"])
mpat = np.asarray(ref_data["Mpat"])

hard(inj.shape == (32, 76), "Injref shape mismatch")
hard(mpat.shape == (32, 31), "Mpat shape mismatch")

val_meta = json.loads(
    VAL_MASKS_PATH.read_text(encoding="utf-8")
)
val_masks = val_meta["masks"]
hard(len(val_masks) == 13, "expected 13 frozen val masks")

ordering = str(val_meta.get("ordering", "")).lower()
hard(bool(ordering), "missing validation mask ordering metadata")
# This JSON field describes the sequence of validation masks.
# It does NOT describe the 2356-channel voltage vector ordering.


def physical_mask(e_off):
    off = np.asarray(e_off, dtype=np.int64).reshape(-1)
    hard(len(np.unique(off)) == len(off),
         "duplicate E_off")
    hard(bool(np.all((off >= 1) & (off <= 32))),
         "E_off outside 1..32")

    if len(off):
        inj_ok = ~np.any(inj[off - 1, :] != 0, axis=0)
        meas_ok = ~np.any(mpat[off - 1, :] != 0, axis=0)
    else:
        inj_ok = np.ones(76, dtype=bool)
        meas_ok = np.ones(31, dtype=bool)

    mask = np.logical_and(
        inj_ok[:, None], meas_ok[None, :]
    ).reshape(-1)

    hard(mask.size == 2356, "mask dimension mismatch")
    return mask.astype(np.float32), int(inj_ok.sum())


fixed_masks = []
for item in val_masks:
    mask, n_inj = physical_mask(item["E_off"])
    hard(int(mask.sum()) == int(item["N_valid"]),
         f"N_valid mismatch for {item['id']}")
    hard(n_inj == int(item["N_inj"]),
         f"N_inj mismatch for {item['id']}")
    fixed_masks.append(mask)


def read_sample(sid):
    path = V1 / f"sample_{sid:06d}.mat"
    hard(path.is_file(), f"missing V1 sample {sid}")
    d = loadmat(path, variable_names=["U", "Uref", "gt"])

    u = np.asarray(d["U"], dtype=np.float64).reshape(-1)
    ref = np.asarray(d["Uref"], dtype=np.float64).reshape(-1)
    gt = np.asarray(d["gt"])

    hard(u.shape == ref.shape == (2356,),
         f"voltage shape invalid: {sid}")
    hard(gt.shape == (256, 256),
         f"GT shape invalid: {sid}")
    hard(np.isfinite(u).all() and np.isfinite(ref).all(),
         f"nonfinite voltage: {sid}")
    hard(bool(np.isin(gt, [0, 1, 2]).all()),
         f"GT classes invalid: {sid}")

    return u, ref, gt.astype(np.int64)


rng = np.random.default_rng(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(1)


def random_train_mask():
    if rng.random() < 0.2:
        return physical_mask([])[0]

    k = int(rng.choice([2, 4, 6, 8, 10, 12]))

    if rng.random() < 0.5:
        start = int(rng.integers(0, 32))
        off = ((start + np.arange(k)) % 32) + 1
    else:
        off = rng.choice(
            np.arange(1, 33), size=k, replace=False
        )

    return physical_mask(off)[0]


def make_input(u, ref, mask, training):
    delta = u - ref
    max_ref = float(np.max(np.abs(ref)))
    hard(max_ref > 0, "zero reference voltage")

    if training:
        a = float(rng.uniform(0.0002, 0.002))
        sigma = a * np.abs(ref) + 0.0001 * max_ref
        delta = delta + rng.normal(0.0, sigma)

    scale = np.maximum(np.abs(ref), 0.05 * max_ref)
    normalized = delta / scale

    signal = normalized.astype(np.float32) * mask
    x = np.concatenate([signal, mask]).astype(np.float32)

    hard(x.shape == (4712,), "B0 input dimension mismatch")
    hard(np.isfinite(x).all(), "nonfinite B0 input")
    hard(np.all(x[:2356][mask == 0] == 0),
         "masked voltage must be exactly zero")

    return x


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FCUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4712, 64 * 64)

        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)

        self.dec3 = DoubleConv(256 + 128, 128)
        self.dec2 = DoubleConv(128 + 64, 64)
        self.dec1 = DoubleConv(64 + 32, 32)

        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        x = self.fc(x).reshape(-1, 1, 64, 64)

        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))

        d3 = F.interpolate(
            e4, size=e3.shape[-2:], mode="bilinear",
            align_corners=False
        )
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(
            d3, size=e2.shape[-2:], mode="bilinear",
            align_corners=False
        )
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(
            d2, size=e1.shape[-2:], mode="bilinear",
            align_corners=False
        )
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        logits = self.out(d1)
        return F.interpolate(
            logits, size=(256, 256), mode="bilinear",
            align_corners=False
        )


print("=== OFFICIAL B0 SMOKE ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Source: frozen V1 only", flush=True)
print("DataLoader workers: 0 / maximum 5", flush=True)
print("Validation mask ordering:", ordering, flush=True)

# Load only a small, split-safe subset.
t_io = perf_counter()
train_data = [read_sample(i) for i in train_ids[:N_TRAIN]]
val_data = [read_sample(i) for i in val_ids[:N_VAL]]
io_seconds = perf_counter() - t_io

train_x = np.stack([
    make_input(u, ref, random_train_mask(), True)
    for u, ref, gt in train_data
])
train_y = np.stack([gt for u, ref, gt in train_data])

dataset = TensorDataset(
    torch.from_numpy(train_x),
    torch.from_numpy(train_y)
)
loader = DataLoader(
    dataset,
    batch_size=BATCH,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)

model = FCUNet().cuda()
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        WEIGHTS, dtype=torch.float32, device="cuda"
    )
)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-3, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=150
)
scaler = torch.amp.GradScaler("cuda")

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t_train = perf_counter()

model.train()
losses = []

for step, (x, y) in enumerate(loader, 1):
    x = x.cuda()
    y = y.cuda()

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x)
        hard(tuple(logits.shape) ==
             (len(x), 3, 256, 256),
             "B0 output shape mismatch")
        loss = criterion(logits.float(), y)

    hard(bool(torch.isfinite(loss).item()),
         "nonfinite B0 training loss")

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    losses.append(float(loss.item()))
    print(
        f"TRAIN step={step}/{len(loader)} "
        f"loss={losses[-1]:.6f}",
        flush=True
    )

scheduler.step()
torch.cuda.synchronize()
train_seconds = perf_counter() - t_train

# Exercise all 13 fixed validation masks, without
# selecting a checkpoint or evaluating the test split.
model.eval()
torch.cuda.synchronize()
t_val = perf_counter()
val_predictions = 0

with torch.inference_mode():
    for mask in fixed_masks:
        for u, ref, gt in val_data:
            x = make_input(u, ref, mask, False)
            xt = torch.from_numpy(x).unsqueeze(0).cuda()

            with torch.autocast("cuda", dtype=torch.float16):
                pred_logits = model(xt)

            hard(bool(torch.isfinite(pred_logits).all().item()),
                 "nonfinite validation logits")
            hard(tuple(pred_logits.shape) == (1, 3, 256, 256),
                 "validation output shape mismatch")
            val_predictions += 1

torch.cuda.synchronize()
val_seconds = perf_counter() - t_val

sys.path.insert(0, str(ROOT / "03_scripts/ktc_vendor"))
from KTCScoring import scoringFunction

# Metric import/interface smoke only. Actual KTC scores
# and best-checkpoint selection belong to S05.
score_signature = str(inspect.signature(scoringFunction))

hard(val_predictions == N_VAL * 13,
     "validation mask coverage mismatch")

epoch_estimate = (
    train_seconds * 4800 / N_TRAIN
    + val_seconds * 600 / N_VAL
    + io_seconds * 5400 / (N_TRAIN + N_VAL)
)

record = {
    "status": "B0_ARCHITECTURE_SMOKE_PASS",
    "dataset": "SIM_KTC32_V1",
    "seed": SEED,
    "gpu": torch.cuda.get_device_name(0),
    "physical_cores": 8,
    "dataloader_workers": 0,
    "batch_size": BATCH,
    "train_samples": N_TRAIN,
    "validation_samples": N_VAL,
    "validation_masks": 13,
    "validation_forward_passes": val_predictions,
    "train_losses": losses,
    "io_wall_s": io_seconds,
    "train_wall_s": train_seconds,
    "validation_wall_s": val_seconds,
    "epoch_estimate_lower_bound_s": epoch_estimate,
    "estimate_limitation":
        "Extrapolation excludes full KTC scoring overhead.",
    "scoring_function_signature": score_signature,
    "max_allocated_gpu_mib":
        torch.cuda.max_memory_allocated() / 1048576,
    "frozen_split_sha256": sha256(SPLIT),
    "frozen_val_masks_sha256": sha256(VAL_MASKS_PATH),
    "reference_sha256": sha256(REF),
    "official_training_started": False,
    "checkpoint_selected": False,
    "test_split_evaluated": False,
}

RUN.mkdir(parents=True, exist_ok=False)
with (RUN / "smoke.json").open("x", encoding="utf-8") as f:
    json.dump(record, f, indent=2)

print("B0_ARCHITECTURE_SMOKE_PASS", flush=True)
print(
    f"TRAIN_SECONDS={train_seconds:.3f} "
    f"VAL_SECONDS={val_seconds:.3f} "
    f"EST_EPOCH_LOWER_BOUND_S={epoch_estimate:.3f}",
    flush=True
)
print("KTC_SCORING_SIGNATURE:", score_signature, flush=True)
print("EVIDENCE:", RUN / "smoke.json", flush=True)
print("A2_WORKERS_UNTOUCHED", flush=True)
