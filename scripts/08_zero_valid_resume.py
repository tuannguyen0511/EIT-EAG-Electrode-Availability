from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import runpy
import sys

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
FAST_PATH = ROOT / "03_scripts/08_fast_resume.py"
S08_PATH = ROOT / "03_scripts/08_classical_battery.py"
RUN = ROOT / "04_runs/EAG_S08_classical"

AUDIT_PATH = RUN / "zero_valid_fallback_preflight.json"
MAX_FALLBACKS = 200


def hard(ok, message):
    if not ok:
        raise RuntimeError("HARD_STOP: " + message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def load_fast_launcher():
    spec = importlib.util.spec_from_file_location(
        "s08_fast_unchanged", FAST_PATH
    )
    hard(spec is not None and spec.loader is not None,
         "Cannot load existing FFT launcher")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def committed_manifest():
    shards = sorted(
        (RUN / "shards").glob("mask_*.parquet")
    )
    predictions = sorted(
        (RUN / "predictions").glob(
            "mask_*_first20.npz"
        )
    )

    for i in range(1, 121):
        mid = f"M{i:03d}"
        hard(
            (RUN / "shards" /
             f"mask_{mid}.parquet").is_file(),
            f"Missing committed shard {mid}",
        )
        hard(
            (RUN / "predictions" /
             f"mask_{mid}_first20.npz").is_file(),
            f"Missing committed prediction {mid}",
        )

    hard(
        len(shards) == len(predictions),
        "Shard/prediction count mismatch",
    )
    hard(
        not list(RUN.rglob("*.tmp")),
        "Temporary artifacts exist",
    )

    return {
        str(path.relative_to(ROOT)).replace("\\", "/"):
            sha(path)
        for path in shards + predictions
    }


def main():
    hard(RUN.is_dir(), "S08 run directory missing")
    hard(SELF != FAST_PATH and SELF != S08_PATH,
         "Launcher path collision")

    fast = load_fast_launcher()

    # Reuse the previously validated FFT implementation.
    fast.convolution_selftest()
    ktc = fast.activate_fast_scoring()

    # Validate the existing FFT attestation/provenance.
    fast.check_marker()
    fast.check_provenance()

    hard(fast.AUDIT.is_file(),
         "Existing FFT validation audit missing")

    fft_audit = json.loads(
        fast.AUDIT.read_text(encoding="utf-8")
    )
    fast.check_metadata(fft_audit)

    hard(
        fft_audit.get("status") ==
        "FFT_SCORER_VALIDATED",
        "FFT scoring not validated",
    )
    hard(
        fft_audit.get("official_scores_compared") == 40,
        "FFT official score comparisons incomplete",
    )
    hard(
        fft_audit.get(
            "maximum_score_abs_delta", 1.0
        ) <= 1e-9,
        "FFT official score mismatch",
    )

    original_otsu2 = ktc.Otsu2
    counter = {"n": 0}

    def guarded_otsu2(image, nvals, figno):
        arr = np.asarray(image)

        hard(
            np.isfinite(arr).all(),
            "Nonfinite image passed to Otsu2",
        )

        # Strictly limited to an exactly zero image.
        # This is NOT a replacement for normal Otsu2.
        if arr.size == 256 * 256 and np.all(arr == 0):
            hard(
                nvals == 256,
                "Unexpected histogram bins for zero image",
            )

            counter["n"] += 1

            hard(
                counter["n"] <= MAX_FALLBACKS,
                "More than 200 zero-image fallbacks; "
                "another mask may need separate review",
            )

            _, edges = np.histogram(
                arr.ravel(), nvals
            )
            centers = (
                edges[:-1] + edges[1:]
            ) / 2

            if counter["n"] == 1 or \
               counter["n"] % 50 == 0:
                print(
                    "S08_ZERO_IMAGE_FALLBACK",
                    f"count={counter['n']}",
                    flush=True,
                )

            # Both thresholds below the zero-valued
            # pixels: segment_official must return
            # the background class everywhere.
            return [0, 0], centers

        # All nonzero images use original KTC Otsu2.
        return original_otsu2(image, nvals, figno)

    ktc.Otsu2 = guarded_otsu2

    # First verify that the patched runtime still
    # reproduces all 8 locked S01 scores.
    print(
        "=== ZERO-FALLBACK S01 HARD PRECHECK ===",
        flush=True,
    )
    fast.run_original("--precheck")

    hard(
        counter["n"] == 0,
        "Zero fallback triggered during S01 precheck",
    )

    # Test the actual original S08 segmentation
    # function against a zero reconstruction image.
    namespace = runpy.run_path(
        str(S08_PATH),
        init_globals={"KTCScoring": ktc},
        run_name="s08_zero_probe",
    )

    zero_image = np.zeros(
        (256, 256), dtype=np.float64
    )
    prediction = namespace[
        "segment_official"
    ](zero_image)

    hard(
        prediction.shape == (256, 256),
        "Zero segmentation shape mismatch",
    )
    hard(
        np.count_nonzero(prediction) == 0,
        "Zero image did not produce background-only "
        "segmentation",
    )

    print(
        "S08_ZERO_SEGMENTATION_TEST_PASS",
        "prediction_all_background=True",
        flush=True,
    )

    # The dry-run fallback must not count toward
    # the 200 real samples in M121.
    counter["n"] = 0

    # Verify the official scorer accepts a
    # background-only prediction and gives a
    # finite score. The S01 precheck has passed
    # before this sim-test read.
    pred_file = (
        RUN / "predictions/mask_M001_first20.npz"
    )

    with np.load(
        pred_file, allow_pickle=False
    ) as saved:
        sample_id = int(saved["sample_ids"][0])

    gt_path = (
        ROOT / "02_data_sim/SIM_KTC32_V1"
        / f"sample_{sample_id:06d}.mat"
    )

    gt = loadmat(
        gt_path, variable_names=["gt"]
    )["gt"]

    score = float(
        ktc.scoringFunction(gt, prediction)
    )

    hard(
        np.isfinite(score),
        "Official KTC score nonfinite for zero prediction",
    )

    print(
        "S08_ZERO_PREDICTION_OFFICIAL_SCORE_PASS",
        f"sample={sample_id}",
        f"score={score:.12g}",
        flush=True,
    )

    manifest = committed_manifest()

    record = {
        **fast.metadata(),
        "fallback_launcher_sha256": sha(SELF),
        "fft_audit_sha256": sha(fast.AUDIT),
        "status": "ZERO_IMAGE_FALLBACK_PREFLIGHT_PASS",
        "timestamp_utc": now(),
        "observed_failure_mask": "M121",
        "observed_N_valid": 0,
        "fallback_condition":
            "256x256 reconstruction image exactly zero",
        "fallback_prediction":
            "256x256 background-only, class 0",
        "official_otsu_deviation":
            "Official Otsu2 is undefined for "
            "a one-class histogram",
        "fallback_limit_per_execution": MAX_FALLBACKS,
        "official_scorer":
            "KTCScoring.scoringFunction unchanged",
        "director_signoff_required": True,
        "baseline_artifacts": manifest,
    }

    if AUDIT_PATH.exists():
        previous = json.loads(
            AUDIT_PATH.read_text(encoding="utf-8")
        )

        for key in (
            "fallback_launcher_sha256",
            "script_sha256",
            "launcher_sha256",
            "vendor_scoring_sha256",
            "fft_audit_sha256",
        ):
            hard(
                previous.get(key) == record.get(key),
                f"Existing fallback audit SHA mismatch: {key}",
            )

        for relative, expected in previous[
            "baseline_artifacts"
        ].items():
            path = ROOT / relative
            hard(
                path.is_file() and sha(path) == expected,
                "Previously audited artifact changed: "
                + relative,
            )

        print(
            "S08_ZERO_FALLBACK_EXISTING_AUDIT_PASS",
            flush=True,
        )
    else:
        with AUDIT_PATH.open(
            "x", encoding="utf-8"
        ) as f:
            json.dump(
                record, f, indent=2, sort_keys=True
            )

    print(
        "S08_ZERO_FALLBACK_PREFLIGHT_PASS",
        f"existing_shards={len(manifest) // 2}",
        flush=True,
    )

    status = "FAILED"

    try:
        print(
            "=== S08 RESUME WITH AUDITED "
            "ZERO-IMAGE FALLBACK ===",
            flush=True,
        )
        fast.resume()
        status = "FINISHED"
    finally:
        execution = {
            "status": status,
            "timestamp_utc": now(),
            "fallback_launcher_sha256": sha(SELF),
            "zero_image_fallback_count": counter["n"],
            "fallback_rule":
                "all-background only for exactly "
                "zero 256x256 reconstruction images",
            "director_signoff_required": True,
        }

        stamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S%fZ")

        path = RUN / (
            f"zero_valid_execution_{stamp}.json"
        )

        with path.open("x", encoding="utf-8") as f:
            json.dump(
                execution, f, indent=2, sort_keys=True
            )

        print(
            "S08_ZERO_FALLBACK_EXECUTION",
            f"status={status}",
            f"count={counter['n']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
