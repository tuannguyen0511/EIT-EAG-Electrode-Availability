
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
BASE_REL = "03_scripts/09_g4_real_sanity.py"
R1_REL = "04_runs/EAG_S09_G4_R1"
R2_REL = "04_runs/EAG_S09_G4_R2"

BASE = ROOT / BASE_REL
R1 = ROOT / R1_REL
R2 = ROOT / R2_REL

BASE_SHA = (
    "8bc64bbee14426074364479602aa8c65e637be1c41fcba647aaafb6ad410978c"
)

ARTIFACTS = {
    "g4_scores.csv",
    "predictions.npz",
    "fig_g4.png",
}


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_hash(path, expected, label):
    hard(Path(path).is_file(), f"Missing {label}")
    actual = sha256(path)
    hard(actual == expected, f"SHA256 mismatch: {label}")
    return actual


def close(a, b, tolerance=1e-12):
    return (
        math.isfinite(float(a))
        and math.isfinite(float(b))
        and abs(float(a) - float(b)) <= tolerance
    )


def load_base():
    verify_hash(BASE, BASE_SHA, BASE_REL)

    spec = importlib.util.spec_from_file_location(
        "eag_g4_r2_verified_base", BASE
    )
    hard(
        spec is not None and spec.loader is not None,
        "Cannot import G4 base",
    )

    g4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g4)

    hard(g4.ROOT.resolve() == ROOT.resolve(), "Root mismatch")
    return g4


def verify_r1(g4):
    path = R1 / "provenance.json"
    hard(path.is_file(), "R1 provenance missing")

    provenance = json.loads(path.read_text(encoding="utf-8"))

    hard(
        provenance.get("status") == "HARD_STOP",
        "R1 must retain HARD_STOP status",
    )
    hard(
        "Classical full mean mismatch" in str(provenance.get("error")),
        "Unexpected R1 failure reason",
    )
    hard(
        provenance.get("script_sha256") == BASE_SHA,
        "R1 base script mismatch",
    )

    recovery = provenance.get("recovery", {})
    hard(
        recovery.get("effective_inference_batch") == 32,
        "R1 effective batch is not 32",
    )
    hard(
        recovery.get("base_script_sha256") == BASE_SHA,
        "R1 recovery base hash mismatch",
    )

    r1_script = g4.safe_path(
        recovery.get("entrypoint", "")
    )
    verify_hash(
        r1_script,
        recovery.get("entrypoint_sha256"),
        "R1 recovery script",
    )

    inputs = provenance.get("input_sha256", {})
    hard(isinstance(inputs, dict) and inputs, "R1 inputs missing")

    for relative, expected in inputs.items():
        verify_hash(
            g4.safe_path(relative),
            expected,
            f"R1 input {relative}",
        )

    outputs = provenance.get("output_sha256", {})
    hard(
        set(outputs) == ARTIFACTS,
        "R1 output artifact set mismatch",
    )

    for name, expected in outputs.items():
        verify_hash(R1 / name, expected, f"R1 {name}")

    print("R1_INPUT_HASHES_PASS", flush=True)
    print("R1_OUTPUT_HASHES_PASS", flush=True)

    return provenance


def install_batch32(g4):
    original = g4.infer_batch

    def infer_batch32(model, u, ref, mask):
        u = np.asarray(u)
        ref = np.asarray(ref)
        mask = np.asarray(mask)

        hard(u.shape == (1, 2356), "Unexpected U shape")
        hard(ref.shape == (1, 2356), "Unexpected Uref shape")
        hard(mask.shape == (2356,), "Unexpected mask shape")

        u32 = np.repeat(u, 32, axis=0)
        ref32 = np.repeat(ref, 32, axis=0)

        predictions = original(model, u32, ref32, mask)

        hard(
            predictions.shape == (32, 256, 256),
            "Unexpected prediction shape",
        )
        hard(
            np.array_equal(
                predictions,
                np.broadcast_to(
                    predictions[:1],
                    predictions.shape,
                ),
            ),
            "Batch32 predictions differ",
        )

        return predictions[:1].copy()

    g4.infer_batch = infer_batch32


def verify_identity(g4, input_hashes):
    torch.use_deterministic_algorithms(False)
    install_batch32(g4)

    vendor = g4.safe_path("03_scripts/ktc_vendor")
    sys.path.insert(0, str(vendor))
    from KTCScoring import scoringFunction

    model = g4.load_model()
    masks = g4.load_battery()
    g4.check_split()

    inj, mpat = g4.load_protocol_matrices(input_hashes)

    identity = g4.identity_check(
        model,
        scoringFunction,
        inj,
        mpat,
        masks,
        input_hashes,
    )

    hard(len(identity) == 9, "Identity count mismatch")
    hard(
        all(float(x["abs_delta"]) <= 1e-9 for x in identity),
        "Identity tolerance failure",
    )

    print("G4_R2_IDENTITY_9_OF_9_PASS", flush=True)

    del model

    return identity, scoringFunction, inj, mpat


def verify_scores(g4, scorer, inj, mpat):
    table = pd.read_csv(
        R1 / "g4_scores.csv",
        dtype={"classical_trace_id": str},
    )

    required = {
        "phantom", "level", "N_valid",
        "b0_score", "classical_score",
        "difference_b0_minus_classical",
        "classical_trace_id",
    }

    hard(required.issubset(table.columns), "R1 score schema mismatch")
    hard(len(table) == 28, "Expected 28 rows")
    hard(
        not table.duplicated(["phantom", "level"]).any(),
        "Duplicate phantom/level",
    )

    expected_keys = {
        (phantom, level)
        for phantom in range(1, 5)
        for level in range(1, 8)
    }

    observed_keys = {
        (int(row.phantom), int(row.level))
        for row in table.itertuples(index=False)
    }

    hard(
        observed_keys == expected_keys,
        "Phantom/level coverage mismatch",
    )

    classical = g4.load_classical()

    level_nvalid = {}

    for level in range(1, 8):
        eoff = list(range(1, 2 * (level - 1) + 1))
        mask = g4.mask_from_eoff(inj, mpat, eoff)
        count = int(mask.sum())

        hard(
            count == g4.LEVEL_NVALID[level - 1],
            f"Level {level} N_valid mismatch",
        )
        level_nvalid[level] = count

    with np.load(
        R1 / "predictions.npz",
        allow_pickle=False,
    ) as predictions:

        expected_arrays = {
            f"phantom{phantom}_truth"
            for phantom in range(1, 5)
        } | {
            f"phantom{phantom}_level{level}"
            for phantom in range(1, 5)
            for level in range(1, 8)
        }

        hard(
            set(predictions.files) == expected_arrays,
            "Prediction archive keys mismatch",
        )

        truths = {}

        for phantom in range(1, 5):
            relative = (
                f"{g4.REAL}/GroundTruths/"
                f"true{phantom}.mat"
            )

            data = g4.read_mat(relative, ["truth"])
            gt = g4.label_image(
                data["truth"], f"phantom {phantom} truth"
            )

            hard(
                np.array_equal(
                    predictions[f"phantom{phantom}_truth"],
                    gt,
                ),
                f"Phantom {phantom} ground-truth mismatch",
            )

            truths[phantom] = gt

        for row in table.itertuples(index=False):
            phantom = int(row.phantom)
            level = int(row.level)

            hard(
                int(row.N_valid) == level_nvalid[level],
                "N_valid mismatch",
            )

            comparison = classical.loc[
                classical["phantom"].eq(phantom)
                & classical["level"].eq(level)
            ]

            hard(len(comparison) == 1, "S01 comparator missing")

            s01_score = float(comparison["score"].iloc[0])

            hard(
                close(row.classical_score, s01_score),
                "Classical score differs from S01",
            )

            hard(
                str(row.classical_trace_id)
                == str(comparison["trace_id"].iloc[0]),
                "Classical trace ID mismatch",
            )

            prediction = predictions[
                f"phantom{phantom}_level{level}"
            ]

            observed_score = g4.score_prediction(
                scorer, truths[phantom], prediction
            )

            hard(
                close(observed_score, row.b0_score),
                f"B0 rescore mismatch P{phantom} L{level}",
            )

            hard(
                close(
                    row.difference_b0_minus_classical,
                    observed_score - s01_score,
                ),
                f"Difference mismatch P{phantom} L{level}",
            )

    print("G4_R2_RESCORE_28_OF_28_PASS", flush=True)

    full = table.loc[table["level"].eq(1)]

    hard(len(full) == 4, "Full-data row count mismatch")

    b0_full = float(full["b0_score"].mean())
    classical_full = float(full["classical_score"].mean())

    source_full = float(
        classical.loc[classical["level"].eq(1), "score"].mean()
    )

    hard(
        close(classical_full, source_full),
        "Classical full mean differs from S01",
    )

    threshold = source_full - 0.05
    g4_pass = bool(b0_full >= threshold)

    return {
        "analysis": "CONFIRMATORY",
        "identity_pass": True,
        "n_phantoms": 4,
        "n_levels": 7,
        "n_rows": 28,
        "level_nvalid": g4.LEVEL_NVALID,
        "b0_full_mean": b0_full,
        "classical_full_mean": source_full,
        "margin": 0.05,
        "threshold": threshold,
        "g4_pass": g4_pass,
        "rule": "B0_full >= Classical_full - 0.05",
        "no_p_values": True,
        "scores": table.to_dict(orient="records"),
        "recovery": {
            "source_run": R1_REL,
            "method": "Revalidated R1 artifacts without real inference rerun",
            "source_of_classical_full_mean":
                "04_runs/EAG_S01_audit/scores.csv, level 1",
            "original_hardcoded_mean": 0.74647508,
            "original_hardcoded_mean_error":
                source_full - 0.74647508,
        },
    }


def main():
    start = time.perf_counter()

    hard(
        not R2.exists(),
        "R2 already exists; never overwrite a run",
    )

    g4 = load_base()
    r1_provenance = verify_r1(g4)

    # Recheck preregistration, Block B closure,
    # D-9 registration, checkpoint and frozen inputs.
    input_hashes = g4.preflight()

    identity, scorer, inj, mpat = verify_identity(
        g4, input_hashes
    )

    result = verify_scores(g4, scorer, inj, mpat)
    result["identity"] = identity

    input_hashes[f"{R1_REL}/provenance.json"] = sha256(
        R1 / "provenance.json"
    )

    for name in sorted(ARTIFACTS):
        input_hashes[f"{R1_REL}/{name}"] = sha256(R1 / name)

    input_hashes[BASE_REL] = BASE_SHA

    print(
        f"G4_B0_FULL={result['b0_full_mean']:.17g}",
        flush=True,
    )
    print(
        f"G4_CLASSICAL_FULL={result['classical_full_mean']:.17g}",
        flush=True,
    )
    print(
        f"G4_THRESHOLD={result['threshold']:.17g}",
        flush=True,
    )
    print(
        f"G4_PASS={result['g4_pass']}",
        flush=True,
    )

    # Create the R2 directory only after every audit passes.
    R2.mkdir(parents=True, exist_ok=False)

    status = "HARD_STOP"
    error = None

    try:
        for name in sorted(ARTIFACTS):
            shutil.copy2(R1 / name, R2 / name)
            verify_hash(
                R2 / name,
                r1_provenance["output_sha256"][name],
                f"R2 copied {name}",
            )

        g4.write_json(R2 / "g4_result.json", result)

        status = "COMPLETE"

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise

    finally:
        output_hashes = {
            p.name: sha256(p)
            for p in R2.iterdir()
            if p.is_file() and p.name != "provenance.json"
        }

        g4.write_json(
            R2 / "provenance.json",
            {
                "status": status,
                "error": error,
                "gate_status": (
                    "PASS" if result["g4_pass"] else "FAIL"
                ) if status == "COMPLETE" else None,
                "analysis": "CONFIRMATORY",
                "script": str(Path(__file__).relative_to(ROOT)),
                "script_sha256": sha256(__file__),
                "base_script": BASE_REL,
                "base_script_sha256": BASE_SHA,
                "source_run": R1_REL,
                "source_run_provenance_sha256":
                    sha256(R1 / "provenance.json"),
                "source_run_status": "HARD_STOP",
                "recovery_method":
                    "Identity revalidation and independent rescoring",
                "real_inference_rerun": False,
                "input_sha256": input_hashes,
                "output_sha256": output_hashes,
                "versions": {
                    "python": sys.version,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "torch": torch.__version__,
                    "cuda_runtime": torch.version.cuda,
                },
                "end_utc": g4.utc_now(),
                "wall_seconds": time.perf_counter() - start,
            },
        )

    print(
        f"G4_R2_PROVENANCE_SHA256={sha256(R2 / 'provenance.json')}",
        flush=True,
    )
    print("G4_R2_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
