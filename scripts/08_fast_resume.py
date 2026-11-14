from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import argparse
import hashlib
import json
import runpy
import sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "03_scripts/08_classical_battery.py"
LAUNCHER = Path(__file__).resolve()
VENDOR = ROOT / "03_scripts/ktc_vendor/KTCScoring.py"
RUN = ROOT / "04_runs/EAG_S08_classical"
MARKER = ROOT / "S08_fast_precheck_attestation.json"
AUDIT = RUN / "fast_scorer_audit.json"

ORIGINAL_CONVOLVE2D = signal.convolve2d
CALL_COUNT = 0


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def metadata():
    return {
        "launcher_sha256": sha(LAUNCHER),
        "script_sha256": sha(SCRIPT),
        "vendor_scoring_sha256": sha(VENDOR),
    }


def fast_convolve2d(a, b, mode="full",
                    boundary="fill", fillvalue=0):
    global CALL_COUNT

    a = np.asarray(a)
    b = np.asarray(b)

    hard(a.ndim == 2 and b.ndim == 2,
         "FFT convolution expects 2D arrays")
    hard(mode in ("full", "same", "valid"),
         f"Unsupported convolution mode: {mode}")
    hard(boundary in ("fill", "symm", "wrap"),
         f"Unsupported boundary: {boundary}")
    hard(
        np.issubdtype(
            np.result_type(a.dtype, b.dtype),
            np.floating,
        ),
        "Non-floating convolution: equivalence not established",
    )
    hard(np.isfinite(a).all() and np.isfinite(b).all(),
         "Non-finite convolution input")

    CALL_COUNT += 1

    if CALL_COUNT == 1:
        print(
            "FFT_FIRST_CALL",
            f"a={a.shape}",
            f"b={b.shape}",
            f"mode={mode}",
            f"boundary={boundary}",
            flush=True,
        )

    # Zero-filled convolution: direct FFT replacement.
    if boundary == "fill" and fillvalue == 0:
        return signal.fftconvolve(a, b, mode=mode)

    # Preserve the original convolve2d boundary convention.
    if mode == "valid":
        return signal.fftconvolve(a, b, mode="valid")

    kh, kw = b.shape

    if mode == "same":
        pads = (
            (kh // 2, (kh - 1) // 2),
            (kw // 2, (kw - 1) // 2),
        )
    else:
        pads = (
            (kh - 1, kh - 1),
            (kw - 1, kw - 1),
        )

    if boundary == "fill":
        padded = np.pad(
            a, pads, mode="constant",
            constant_values=fillvalue,
        )
    elif boundary == "symm":
        padded = np.pad(a, pads, mode="symmetric")
    else:
        padded = np.pad(a, pads, mode="wrap")

    return signal.fftconvolve(padded, b, mode="valid")


def convolution_selftest():
    global CALL_COUNT

    rng = np.random.default_rng(20261025)

    shapes = [
        ((5, 6), (1, 1)),
        ((5, 6), (2, 2)),
        ((5, 6), (3, 3)),
        ((5, 6), (4, 2)),
        ((3, 4), (5, 6)),
    ]

    count = 0
    maximum = 0.0

    for ashape, bshape in shapes:
        a = rng.normal(size=ashape)
        b = rng.normal(size=bshape)

        for boundary in ("fill", "symm", "wrap"):
            for mode in ("full", "same", "valid"):
                if mode == "valid":
                    comparable = (
                        (
                            ashape[0] >= bshape[0]
                            and ashape[1] >= bshape[1]
                        )
                        or
                        (
                            ashape[0] <= bshape[0]
                            and ashape[1] <= bshape[1]
                        )
                    )
                    if not comparable:
                        continue

                ref = ORIGINAL_CONVOLVE2D(
                    a, b, mode=mode, boundary=boundary
                )
                got = fast_convolve2d(
                    a, b, mode=mode, boundary=boundary
                )

                hard(ref.shape == got.shape,
                     "Convolution shape mismatch")

                delta = float(
                    np.max(np.abs(ref - got))
                )
                maximum = max(maximum, delta)

                hard(
                    np.allclose(
                        ref, got, rtol=1e-11, atol=1e-11
                    ),
                    "Convolution selftest mismatch: "
                    f"{ashape} {bshape} {boundary} "
                    f"{mode} delta={delta}",
                )
                count += 1

    CALL_COUNT = 0

    print(
        f"FFT_CONVOLUTION_SELFTEST_PASS "
        f"cases={count} max_delta={maximum:.3g}",
        flush=True,
    )


def activate_fast_scoring():
    # Patch before KTCScoring is imported.
    signal.convolve2d = fast_convolve2d

    vendor_dir = str(VENDOR.parent)
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)

    import KTCScoring

    # Covers "from scipy.signal import convolve2d"
    # if an alias was created during import.
    for name, value in vars(KTCScoring).items():
        if value is ORIGINAL_CONVOLVE2D:
            setattr(KTCScoring, name, fast_convolve2d)

    print("S08_FAST_SCORING_ACTIVATED", flush=True)
    return KTCScoring


def run_original(*arguments):
    old_argv = sys.argv[:]

    try:
        sys.argv = [str(SCRIPT), *arguments]
        runpy.run_path(
            str(SCRIPT), run_name="__main__"
        )
    finally:
        sys.argv = old_argv


def check_metadata(record):
    for key, expected in metadata().items():
        hard(
            record.get(key) == expected,
            f"SHA mismatch: {key}",
        )


def precheck():
    print("=== FAST S08 OFFICIAL PRECHECK ===", flush=True)

    # Original script enforces all eight S01 scores.
    run_original("--precheck")

    record = {
        **metadata(),
        "status": "FAST_PRECHECK_8_OF_8_PASS",
        "timestamp_utc": utc(),
    }

    MARKER.write_text(
        json.dumps(record, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("S08_FAST_PRECHECK_ATTESTED", flush=True)


def check_marker():
    hard(MARKER.is_file(), "Fast precheck marker missing")

    marker = json.loads(
        MARKER.read_text(encoding="utf-8")
    )

    check_metadata(marker)
    hard(
        marker.get("status")
        == "FAST_PRECHECK_8_OF_8_PASS",
        "Fast precheck has not passed",
    )


def check_provenance():
    path = RUN / "provenance.json"

    hard(path.is_file(), "S08 provenance missing")

    prov = json.loads(
        path.read_text(encoding="utf-8")
    )

    hard(
        prov.get("script_sha256") == sha(SCRIPT),
        "Original script SHA differs from provenance",
    )
    hard(
        prov.get("precheck_status") == "8_OF_8_PASS",
        "Original S08 precheck not PASS",
    )
    hard(
        prov.get("status") == "IN_PROGRESS",
        "S08 run is not IN_PROGRESS",
    )


def artifact_manifest():
    files = sorted(
        list((RUN / "shards").glob("mask_*.parquet"))
        +
        list((RUN / "predictions").glob(
            "mask_*_first20.npz"
        ))
    )

    hard(
        len(list((RUN / "shards").glob(
            "mask_*.parquet"
        ))) >= 28,
        "Expected at least 28 completed shards",
    )

    return {
        str(p.relative_to(ROOT)).replace("\\", "/"):
            sha(p)
        for p in files
    }


def verify():
    check_marker()
    check_provenance()

    hard(
        not AUDIT.exists(),
        "Fast scorer audit already exists; "
        "do not overwrite it",
    )

    scorer = sys.modules["KTCScoring"]

    maximum = 0.0
    durations = []
    checked = 0

    print(
        "=== VERIFY AGAINST COMMITTED OFFICIAL SCORES ===",
        flush=True,
    )

    for mask_id in ("M001", "M028"):
        pred_path = (
            RUN / "predictions"
            / f"mask_{mask_id}_first20.npz"
        )
        shard_path = (
            RUN / "shards"
            / f"mask_{mask_id}.parquet"
        )

        hard(
            pred_path.is_file() and shard_path.is_file(),
            f"Missing committed artifact: {mask_id}",
        )

        frame = pd.read_parquet(shard_path)
        scores = frame.set_index(
            "sample_id"
        )["score_ktc"]

        with np.load(
            pred_path, allow_pickle=False
        ) as z:
            sample_ids = z["sample_ids"].copy()
            predictions = z["prediction"].copy()

        hard(
            len(sample_ids) == 20
            and len(predictions) == 20,
            f"Expected 20 predictions for {mask_id}",
        )

        for i, sample_id in enumerate(sample_ids):
            sample_id = int(sample_id)

            path = (
                ROOT
                / "02_data_sim/SIM_KTC32_V1"
                / f"sample_{sample_id:06d}.mat"
            )

            gt = loadmat(
                path, variable_names=["gt"]
            )["gt"]

            expected = float(scores.loc[sample_id])

            t0 = perf_counter()
            observed = float(
                scorer.scoringFunction(
                    gt, predictions[i]
                )
            )
            duration = perf_counter() - t0

            delta = abs(observed - expected)

            hard(
                np.isfinite(observed),
                "Non-finite FFT score",
            )
            hard(
                delta <= 1e-9,
                f"Official score mismatch "
                f"{mask_id}/{sample_id}: "
                f"delta={delta}",
            )

            # Prevent accidentally running 40 slow
            # original convolutions.
            hard(
                duration < 10.0,
                "FFT scorer is not sufficiently fast",
            )

            maximum = max(maximum, delta)
            durations.append(duration)
            checked += 1

        print(
            f"FFT_SCORE_CHECK_PASS {mask_id} "
            f"samples=20",
            flush=True,
        )

    hard(checked == 40, "Expected 40 score checks")

    manifest = artifact_manifest()

    record = {
        **metadata(),
        "status": "FFT_SCORER_VALIDATED",
        "timestamp_utc": utc(),
        "precheck_attestation_sha256": sha(MARKER),
        "scoring_method":
            "Unmodified official KTC scoringFunction "
            "with scipy.signal.convolve2d replaced "
            "by FFT convolution",
        "convolution_boundary_handling":
            "fill/symm/wrap; full/same/valid",
        "official_score_tolerance": 1e-9,
        "official_scores_compared": checked,
        "maximum_score_abs_delta": maximum,
        "median_fast_scoring_seconds":
            float(np.median(durations)),
        "preserved_artifacts": manifest,
    }

    with AUDIT.open("x", encoding="utf-8") as f:
        json.dump(
            record, f, indent=2, sort_keys=True
        )

    print(
        "S08_FAST_SCORER_VALIDATION_PASS",
        f"checks={checked}",
        f"max_delta={maximum:.3g}",
        f"median_seconds="
        f"{np.median(durations):.4f}",
        flush=True,
    )
    print(
        "PRESERVED_ARTIFACTS:",
        len(manifest),
        flush=True,
    )


def resume():
    check_marker()
    check_provenance()

    hard(AUDIT.is_file(), "Fast scorer audit missing")

    audit = json.loads(
        AUDIT.read_text(encoding="utf-8")
    )

    check_metadata(audit)

    hard(
        audit.get("status")
        == "FFT_SCORER_VALIDATED",
        "Fast scorer not validated",
    )
    hard(
        audit.get("precheck_attestation_sha256")
        == sha(MARKER),
        "Fast precheck attestation changed",
    )
    hard(
        audit.get("official_scores_compared") == 40,
        "Insufficient official score comparisons",
    )
    hard(
        audit.get("maximum_score_abs_delta", 1.0)
        <= 1e-9,
        "Official score tolerance exceeded",
    )

    for relative_path, expected in (
        audit["preserved_artifacts"].items()
    ):
        path = ROOT / relative_path

        hard(
            path.is_file() and sha(path) == expected,
            "Previously committed artifact changed: "
            + relative_path,
        )

    print(
        "S08_EXISTING_SHARDS_SHA_PASS",
        flush=True,
    )
    print(
        "S08_FAST_RESUME_START",
        flush=True,
    )

    # The original S08 script and its SHA remain
    # unchanged. It performs its own precheck and
    # existing-shard validation again.
    run_original("--evaluate", "--resume")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=("precheck", "verify", "resume"),
    )
    args = parser.parse_args()

    convolution_selftest()
    activate_fast_scoring()

    if args.mode == "precheck":
        precheck()
    elif args.mode == "verify":
        verify()
    else:
        resume()


if __name__ == "__main__":
    main()
