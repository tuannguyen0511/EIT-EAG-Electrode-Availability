
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

BASE_REL = "03_scripts/09_g4_real_sanity.py"
RUNNER_REL = "03_scripts/09b_g4_recovery.py"

FAILED_REL = "04_runs/EAG_S09_G4"
RECOVERY_REL = "04_runs/EAG_S09_G4_R1"

BASE_PATH = ROOT / BASE_REL
FAILED_PATH = ROOT / FAILED_REL
RECOVERY_PATH = ROOT / RECOVERY_REL

EXPECTED_BASE_SHA256 = (
    "8bc64bbee14426074364479602aa8c65e637be1c41fcba647aaafb6ad410978c"
)

EFFECTIVE_BATCH = 32
IDENTITY_TOLERANCE = 1e-9


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def main():
    print("===== G4 RECOVERY R1 =====", flush=True)

    # Verify that the original implementation is unchanged.
    hard(BASE_PATH.is_file(), "Original G4 script missing")

    base_hash = sha256(BASE_PATH)

    hard(
        base_hash == EXPECTED_BASE_SHA256,
        "Original G4 script SHA256 mismatch",
    )

    hard(
        not RECOVERY_PATH.exists(),
        "Recovery output already exists; never overwrite a run",
    )

    # Preserve and anchor the original HARD_STOP evidence.
    failed_provenance = FAILED_PATH / "provenance.json"

    hard(
        failed_provenance.is_file(),
        "Original HARD_STOP provenance missing",
    )

    previous = json.loads(
        failed_provenance.read_text(encoding="utf-8")
    )

    hard(
        previous.get("status") == "HARD_STOP",
        "Original run is not recorded as HARD_STOP",
    )

    hard(
        previous.get("script_sha256") == base_hash,
        "Original failure script identity mismatch",
    )

    failed_provenance_hash = sha256(failed_provenance)

    # Import the original, SHA256-verified implementation.
    spec = importlib.util.spec_from_file_location(
        "eag_g4_verified_base",
        BASE_PATH,
    )

    hard(
        spec is not None and spec.loader is not None,
        "Cannot import original G4 implementation",
    )

    g4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g4)

    hard(
        g4.ROOT.resolve() == ROOT.resolve(),
        "Repository root mismatch",
    )

    hard(
        g4.OUT.resolve() == FAILED_PATH.resolve(),
        "Unexpected original G4 output path",
    )

    hard(
        sum(len(v) for v in g4.IDENTITY.values()) == 9,
        "Expected exactly nine identity checks",
    )

    # Use a separate output directory.
    # The failed G4 directory remains untouched.
    g4.OUT = RECOVERY_PATH

    original_infer = g4.infer_batch
    original_preflight = g4.preflight
    original_write_json = g4.write_json

    def infer_batch32(model, u, ref, mask):
        """
        Reproduce the validated CUDA FP16 inference shape.

        Input: one sample with 2356 voltage measurements.
        Execution: repeat that sample 32 times.
        Output: prediction for the original sample only.
        """
        u = np.asarray(u)
        ref = np.asarray(ref)
        mask = np.asarray(mask)

        hard(
            u.shape == (1, 2356),
            f"Unexpected voltage shape: {u.shape}",
        )

        hard(
            ref.shape == (1, 2356),
            f"Unexpected reference shape: {ref.shape}",
        )

        hard(
            mask.shape == (2356,),
            f"Unexpected mask shape: {mask.shape}",
        )

        hard(
            np.isfinite(u).all() and np.isfinite(ref).all(),
            "Nonfinite inference voltage",
        )

        u32 = np.repeat(
            u, EFFECTIVE_BATCH, axis=0
        )

        ref32 = np.repeat(
            ref, EFFECTIVE_BATCH, axis=0
        )

        predictions = original_infer(
            model, u32, ref32, mask
        )

        hard(
            predictions.shape == (
                EFFECTIVE_BATCH, 256, 256
            ),
            "Unexpected batch32 prediction shape",
        )

        hard(
            np.array_equal(
                predictions,
                np.broadcast_to(
                    predictions[0],
                    predictions.shape,
                ),
            ),
            "Repeated inputs produced different predictions",
        )

        return predictions[:1].copy()

    def audited_preflight():
        hashes = original_preflight()

        hashes[BASE_REL] = base_hash
        hashes[RUNNER_REL] = sha256(__file__)
        hashes[
            f"{FAILED_REL}/provenance.json"
        ] = failed_provenance_hash

        return hashes

    def audited_write_json(path, payload):
        path = Path(path)

        if path.resolve() == (
            RECOVERY_PATH / "provenance.json"
        ).resolve():

            payload = dict(payload)

            payload["recovery"] = {
                "entrypoint": RUNNER_REL,
                "entrypoint_sha256": sha256(__file__),
                "base_script": BASE_REL,
                "base_script_sha256": base_hash,
                "original_failed_run": FAILED_REL,
                "original_failed_provenance_sha256":
                    failed_provenance_hash,
                "new_output_directory": RECOVERY_REL,
                "effective_inference_batch": EFFECTIVE_BATCH,
                "batch_construction":
                    "repeat one sample 32 times; select index 0",
                "identity_tolerance": IDENTITY_TOLERANCE,
                "prior_diagnostic":
                    "9 of 9 S06 identities matched at batch32",
                "scope":
                    "identity and four real training phantoms",
            }

        return original_write_json(path, payload)

    # Apply only the documented recovery adaptations.
    g4.infer_batch = infer_batch32
    g4.preflight = audited_preflight
    g4.write_json = audited_write_json

    # Match the deterministic-algorithm mode reported by S06.
    torch.use_deterministic_algorithms(False)

    print(
        f"G4_BASE_SCRIPT_SHA256={base_hash}",
        flush=True,
    )

    print(
        f"G4_RECOVERY_SCRIPT_SHA256={sha256(__file__)}",
        flush=True,
    )

    print(
        f"G4_ORIGINAL_HARD_STOP_SHA256={failed_provenance_hash}",
        flush=True,
    )

    print(
        f"G4_EFFECTIVE_BATCH={EFFECTIVE_BATCH}",
        flush=True,
    )

    print(
        f"G4_RECOVERY_OUTPUT={RECOVERY_REL}",
        flush=True,
    )

    # Original main retains all input-hash checks,
    # nine identity gates, scoring and provenance writing.
    g4.main()

    print(
        "G4_RECOVERY_R1_EXECUTION_COMPLETE",
        flush=True,
    )


if __name__ == "__main__":
    main()
