from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import importlib.util
import csv
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "03_scripts/06_eval_sim_battery.py"

sys.path.insert(
    0, str(ROOT / "03_scripts/ktc_vendor")
)

spec = importlib.util.spec_from_file_location(
    "s06_rotation_recovery", SOURCE
)
if spec is None or spec.loader is None:
    raise RuntimeError("HARD_STOP: cannot import S06")

s06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s06)

RUN = s06.RUN06

def require(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + message)

print("=== S06 ROTATION SERIALIZATION RECOVERY ===", flush=True)

require(RUN.is_dir(), "existing S06 run missing")

provenance_path = RUN / "provenance.json"
require(provenance_path.is_file(), "provenance missing")

prior = json.loads(
    provenance_path.read_text(encoding="utf-8")
)

source_sha = s06.sha256(SOURCE)

require(
    prior.get("script_sha256") == source_sha,
    "original S06 source SHA mismatch"
)
require(prior.get("h5") == "PASS", "H5 not recorded PASS")
require(
    prior.get("h3_delta", float("inf")) <= 1e-6,
    "H3 not recorded PASS"
)
require(
    prior.get("ended_utc") is None,
    "run already finalized"
)
require(
    s06.BOOTSTRAPS == 10000,
    "bootstrap count mismatch"
)

for filename in (
    "scores_long.parquet",
    "scores_unique.parquet",
    "rotation_serialization_amendment.json",
):
    require(
        not (RUN / filename).exists(),
        f"output already exists: {filename}"
    )

# Read metadata only; no test MAT is opened here.
s05 = s06.load_s05()
_, _, _, physical_mask, _ = s05.frozen_preflight()
infos = s06.battery_info(physical_mask)

require(len(infos) == 196, "mask count mismatch")

with (s06.V1 / "split.csv").open(
    newline="", encoding="utf-8-sig"
) as f:
    test_ids = [
        int(row["id"])
        for row in csv.DictReader(f)
        if row["split"] == "test"
    ]

require(
    len(test_ids) == 600
    and len(set(test_ids)) == 600,
    "test metadata mismatch"
)

log_path = RUN / "shard_log.csv"
require(log_path.is_file(), "shard log missing")

with log_path.open(
    newline="", encoding="utf-8"
) as f:
    log_entries = {
        (
            row["mask_id"],
            row["sha256"],
            row["prediction_sha256"],
        )
        for row in csv.DictReader(f)
    }

# Fail closed unless every shard and prediction is verified.
original_digests = {}

for info in infos:
    mid = info["mask_id"]

    shard = RUN / "shards" / f"mask_{mid}.parquet"
    pred = (
        RUN / "predictions"
        / f"mask_{mid}_first20.npz"
    )

    require(
        s06.verified_shard(
            shard, log_entries, mid, test_ids, pred
        ),
        f"invalid shard or prediction: {mid}"
    )

    original_digests[mid] = (
        s06.sha256(shard),
        s06.sha256(pred),
    )

print(
    "RECOVERY_PRECHECK_PASS: 196/196 verified shards",
    flush=True,
)
print("NO_TEST_MAT_READ_DURING_PRECHECK", flush=True)

# Never recompute test scores during this recovery.
def prohibit_shard_recompute(*args, **kwargs):
    raise RuntimeError(
        "HARD_STOP: shard recomputation prohibited"
    )

s06.compute_shard = prohibit_shard_recompute

original_atomic_parquet = s06.atomic_parquet
aggregate_outputs = []

def aggregate_only_parquet(df, path):
    path = Path(path)

    require(
        path.parent.resolve() == RUN.resolve(),
        "unexpected Parquet destination"
    )
    require(
        path.name in {
            "scores_long.parquet",
            "scores_unique.parquet",
        },
        "attempt to write a test shard"
    )
    require(
        not path.exists(),
        f"aggregate already exists: {path.name}"
    )
    require(
        "rotation" in df.columns,
        "rotation column missing"
    )

    normalized = df.copy()

    # Preserve missing values; represent both numeric and
    # textual rotation identifiers as Parquet strings.
    normalized["rotation"] = (
        normalized["rotation"].astype("string")
    )

    print(
        f"ROTATION_STRING_NORMALIZED: {path.name} "
        f"rows={len(normalized)}",
        flush=True,
    )

    original_atomic_parquet(normalized, path)
    aggregate_outputs.append(path.name)

s06.atomic_parquet = aggregate_only_parquet

# Re-run the original evaluator in resume mode.
# H3/H5 are repeated, but verified test shards are skipped.
args = SimpleNamespace(
    evaluate=True,
    validate_only=False,
    resume=True,
)

s06.evaluate(args)

require(
    aggregate_outputs == [
        "scores_long.parquet",
        "scores_unique.parquet",
    ],
    "aggregate output sequence mismatch"
)

# Verify original shards and predictions remain unchanged.
for info in infos:
    mid = info["mask_id"]

    shard = RUN / "shards" / f"mask_{mid}.parquet"
    pred = (
        RUN / "predictions"
        / f"mask_{mid}_first20.npz"
    )

    require(
        (
            s06.sha256(shard),
            s06.sha256(pred),
        ) == original_digests[mid],
        f"original shard modified: {mid}"
    )

final = json.loads(
    provenance_path.read_text(encoding="utf-8")
)

require(
    final.get("ended_utc") is not None,
    "run not finalized"
)

for name in (
    "scores_long.parquet",
    "scores_unique.parquet",
):
    key = name.replace(".parquet", "_sha256")
    require(
        final.get(key) == s06.sha256(RUN / name),
        f"final SHA mismatch: {name}"
    )

amendment = {
    "kind": "aggregate_rotation_serialization_recovery",
    "utc": datetime.now(timezone.utc).isoformat(),
    "original_evaluator_sha256": source_sha,
    "recovery_script_sha256": s06.sha256(
        Path(__file__)
    ),
    "cause": "mixed integer/string rotation values",
    "correction": (
        "Convert rotation to pandas nullable string "
        "dtype for aggregate Parquet serialization only"
    ),
    "verified_shards": 196,
    "shard_scores_recomputed": False,
    "original_shards_and_predictions_unchanged": True,
    "h3_and_h5_repeated_during_resume": True,
    "aggregate_sha256": {
        name: s06.sha256(RUN / name)
        for name in (
            "scores_long.parquet",
            "scores_unique.parquet",
        )
    },
}

s06.atomic_json(
    RUN / "rotation_serialization_amendment.json",
    amendment,
)

print("RECOVERY_COMPLETE", flush=True)
print("ORIGINAL_196_SHARDS_UNCHANGED", flush=True)
print("AGGREGATE_SHA256_VERIFIED", flush=True)
print("PROVENANCE_AMENDMENT_WRITTEN", flush=True)
