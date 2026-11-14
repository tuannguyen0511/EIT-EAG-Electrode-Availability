
from __future__ import annotations

"""
EIT_EAG D1 R2: sim-to-real diagnostic recovery.

Recovery history:
    D1:  electrode mesh indexing HARD_STOP.
    R1:  0-based electrode geometry corrected and verified.
         Input split schema HARD_STOP.
    R2:  use split.csv column 'id', not 'sample_id'.

Scientific scope:
    Frozen B0 model.
    Inference only.
    No training, tuning, or model selection.

All scientific functions from the SHA256-verified R1
implementation remain unchanged except load_train_ids().
R2 writes to isolated output paths.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_REL = (
    "03_scripts/11_d1_sim2real_diagnostic.py"
)

R1_SCRIPT_REL = (
    "03_scripts/11b_d1_sim2real_diagnostic_r1.py"
)

SCRIPT_REL = (
    "03_scripts/11c_d1_sim2real_diagnostic_r2.py"
)

OUT_REL = "04_runs/EAG_D1_diag_R2"

REPORT_REL = (
    "05_reports/D1_SIM2REAL_DIAGNOSTIC_R2.md"
)

R1_PROVENANCE_REL = (
    "04_runs/EAG_D1_diag_R1/provenance.json"
)

SPLIT_REL = "02_data_sim/SIM_KTC32_V1/split.csv"

ORIGINAL_SHA256 = (
    "87ddd22e2314754969a13b58d98f87b3e03742833b3ca10d5472d89d884bf967"
)

R1_SCRIPT_SHA256 = (
    "6be5a1ba2c8c129dfa1e158ca816cc92435a2147a3b5fdc8c17076d112cb99b6"
)

SPLIT_SHA256 = (
    "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f"
)

RECOVERY_R1 = (
    "recovery of EAG_D1_diag: elfaces 0-based indexing"
)

RECOVERY_R2 = (
    "recovery of EAG_D1_diag_R1: "
    "split.csv uses id as sample identifier"
)

ANGLE_NOTE = (
    "elcenterangles not used: "
    "offset π/2 relative to the image frame"
)

OUT = ROOT / OUT_REL
REPORT = ROOT / REPORT_REL


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def verify_recovery_chain():
    original = ROOT / ORIGINAL_REL
    r1_script = ROOT / R1_SCRIPT_REL
    r1_provenance = ROOT / R1_PROVENANCE_REL
    split_path = ROOT / SPLIT_REL

    for path in (
        original,
        r1_script,
        r1_provenance,
        split_path,
    ):
        hard(
            path.is_file(),
            f"Missing recovery input: {path}",
        )

    hard(
        sha256(original) == ORIGINAL_SHA256,
        "Original D1 script SHA256 mismatch",
    )

    hard(
        sha256(r1_script) == R1_SCRIPT_SHA256,
        "D1 R1 script SHA256 mismatch",
    )

    hard(
        sha256(split_path) == SPLIT_SHA256,
        "Simulation split SHA256 mismatch",
    )

    provenance = read_json(r1_provenance)

    hard(
        provenance.get("status") == "HARD_STOP",
        "Expected D1 R1 HARD_STOP provenance",
    )

    hard(
        "Split columns missing"
        in str(provenance.get("error", "")),
        "D1 R1 failure reason differs from expected",
    )

    hard(
        Path(__file__).resolve() != original.resolve(),
        "Recovery cannot overwrite original D1",
    )

    hard(
        Path(__file__).resolve() != r1_script.resolve(),
        "Recovery cannot overwrite D1 R1",
    )

    print("D1_R2_ORIGINAL_SHA256_PASS", flush=True)
    print("D1_R2_R1_SCRIPT_SHA256_PASS", flush=True)
    print("D1_R2_SPLIT_SHA256_PASS", flush=True)
    print("D1_R2_RECOVERY_CHAIN_PASS", flush=True)

    return sha256(r1_provenance)


R1_PROVENANCE_SHA256 = verify_recovery_chain()


def load_r1_module():
    path = ROOT / R1_SCRIPT_REL

    spec = importlib.util.spec_from_file_location(
        "_d1_r1_frozen",
        path,
    )

    hard(
        spec is not None and spec.loader is not None,
        "Cannot load D1 R1 source",
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hard(
        module.ROOT.resolve() == ROOT.resolve(),
        "D1 R1 repository root mismatch",
    )

    hard(
        module.SCRIPT_REL == R1_SCRIPT_REL,
        "D1 R1 script path mismatch",
    )

    hard(
        module.OUT_REL == "04_runs/EAG_D1_diag_R1",
        "D1 R1 output path mismatch",
    )

    hard(
        module.REPORT_REL
        == "05_reports/D1_SIM2REAL_DIAGNOSTIC_R1.md",
        "D1 R1 report path mismatch",
    )

    hard(
        hasattr(module, "_d1"),
        "D1 R1 original module missing",
    )

    return module


_r1 = load_r1_module()
_d1 = _r1._d1


# ---------------------------------------------------------
# Isolate R2 outputs.
# The D1 and D1 R1 files remain unchanged.
# ---------------------------------------------------------

_d1.SCRIPT_REL = SCRIPT_REL
_d1.OUT_REL = OUT_REL
_d1.REPORT_REL = REPORT_REL

_d1.OUT = OUT
_d1.REPORT = REPORT

# Original D1 report/provenance functions use the global
# __file__ to record the executing script's SHA256.
_d1.__file__ = str(Path(__file__).resolve())


# ---------------------------------------------------------
# R2 scientific correction:
# split.csv schema = id, seed, split.
# The 'id' column identifies sample files.
# ---------------------------------------------------------

def load_train_ids_r2():
    split = pd.read_csv(
        _d1.safe_path(SPLIT_REL)
    )

    hard(
        list(split.columns) == [
            "id",
            "seed",
            "split",
        ],
        (
            "Unexpected split.csv schema; "
            "expected id,seed,split"
        ),
    )

    hard(
        len(split) == 6000,
        "Expected 6000 split records",
    )

    ids = pd.to_numeric(
        split["id"],
        errors="coerce",
    )

    hard(
        ids.notna().all(),
        "Missing or nonnumeric sample IDs",
    )

    numeric_ids = ids.to_numpy(
        dtype=np.float64
    )

    hard(
        np.isfinite(numeric_ids).all(),
        "Nonfinite sample IDs",
    )

    hard(
        np.all(
            numeric_ids == np.rint(numeric_ids)
        ),
        "Noninteger sample IDs",
    )

    hard(
        np.all(numeric_ids >= 0),
        "Negative sample IDs",
    )

    hard(
        np.all(numeric_ids <= 999999),
        "Sample IDs exceed six-digit file convention",
    )

    hard(
        not ids.duplicated().any(),
        "Duplicate sample IDs",
    )

    labels = (
        split["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    hard(
        set(labels.unique()) == {
            "train",
            "val",
            "test",
        },
        "Unexpected split labels",
    )

    counts = labels.value_counts()

    hard(
        int(counts.get("train", 0)) == 4800,
        "Expected 4800 training samples",
    )

    hard(
        int(counts.get("val", 0)) == 600,
        "Expected 600 validation samples",
    )

    hard(
        int(counts.get("test", 0)) == 600,
        "Expected 600 test samples",
    )

    train_ids = ids.loc[
        labels.eq("train")
    ].astype(np.int64).to_numpy()

    hard(
        train_ids.shape == (4800,),
        "Invalid train ID shape",
    )

    hard(
        len(np.unique(train_ids)) == 4800,
        "Duplicate train sample IDs",
    )

    train_ids = np.sort(train_ids)

    print(
        "D1_R2_SPLIT_SCHEMA_PASS",
        flush=True,
    )

    print(
        "D1_R2_TRAIN_IDS=4800",
        flush=True,
    )

    print(
        "D1_R2_VAL_IDS=600",
        flush=True,
    )

    print(
        "D1_R2_TEST_IDS=600",
        flush=True,
    )

    print(
        "D1_R2_SAMPLE_ID_COLUMN=id",
        flush=True,
    )

    return train_ids


# The original step2_input_shift() resolves this function
# from its module's global namespace.
# No other step-2 calculations are changed.
_d1.load_train_ids = load_train_ids_r2


# ---------------------------------------------------------
# Preserve R1 geometry correction.
# ---------------------------------------------------------

hard(
    _d1.mesh_geometry is _r1.mesh_geometry,
    "R1 corrected geometry function not installed",
)

hard(
    _d1.BATCH == 32,
    "Frozen inference batch size mismatch",
)

hard(
    _d1.NOISE_DRAWS == 20,
    "Frozen noise-draw count mismatch",
)

print(
    "D1_R2_R1_GEOMETRY_PRESERVED_PASS",
    flush=True,
)


# ---------------------------------------------------------
# Preserve R1 report generation.
# Only update figure links for the isolated R2 folder
# and record the verified CSV column convention.
# ---------------------------------------------------------

_r1_build_report = _d1.build_report


def build_report_r2(*args, **kwargs):
    report = _r1_build_report(
        *args,
        **kwargs,
    )

    hard(
        report.count(ANGLE_NOTE) == 1,
        "R1 electrode-angle note missing",
    )

    old_figures = (
        "../04_runs/EAG_D1_diag_R1/"
    )

    new_figures = (
        "../04_runs/EAG_D1_diag_R2/"
    )

    hard(
        report.count(old_figures) == 2,
        "Unexpected R1 report figure links",
    )

    report = report.replace(
        old_figures,
        new_figures,
    )

    section = (
        "## 3. Input distribution shift\n\n"
    )

    hard(
        report.count(section) == 1,
        "Input-shift report section missing",
    )

    report = report.replace(
        section,
        section
        + (
            "Simulation sample files use the `id` column "
            "of `split.csv`. The `seed` column is not used "
            "as the sample identifier.\n\n"
        ),
        1,
    )

    hard(
        "Director decides; nothing selected from these results."
        in report,
        "Required Director decision statement missing",
    )

    return report


_d1.build_report = build_report_r2


# ---------------------------------------------------------
# Preserve original JSON output logic.
# Add the two-stage recovery chain to R2 provenance only.
# ---------------------------------------------------------

_r1_write_json = _d1.write_json


def write_json_r2(path, payload):
    path = Path(path)

    if path.resolve() == (
        OUT / "provenance.json"
    ).resolve():
        payload = dict(payload)

        hard(
            "recovery" not in payload,
            "Unexpected existing recovery metadata",
        )

        payload["recovery"] = RECOVERY_R1
        payload["recovery_r2"] = RECOVERY_R2

        payload["recovery_chain"] = [
            {
                "run": "EAG_D1_diag",
                "status": "HARD_STOP",
                "correction": (
                    "elfaces uses 0-based node indices"
                ),
            },
            {
                "run": "EAG_D1_diag_R1",
                "status": "HARD_STOP",
                "correction": (
                    "split.csv uses id as sample identifier"
                ),
            },
            {
                "run": "EAG_D1_diag_R2",
                "status": payload.get("status"),
                "scope": (
                    "exploratory inference only"
                ),
            },
        ]

        payload["source_script"] = R1_SCRIPT_REL

        payload["source_script_sha256"] = (
            R1_SCRIPT_SHA256
        )

        payload["source_run_provenance"] = (
            R1_PROVENANCE_REL
        )

        payload["source_run_provenance_sha256"] = (
            R1_PROVENANCE_SHA256
        )

        payload["split_sample_id_column"] = "id"

    return _r1_write_json(
        path,
        payload,
    )


_d1.write_json = write_json_r2


# ---------------------------------------------------------
# Recovery execution.
# ---------------------------------------------------------

def main():
    verify_recovery_chain()

    hard(
        not OUT.exists(),
        (
            "Recovery output already exists: "
            f"{OUT_REL}"
        ),
    )

    hard(
        not REPORT.exists(),
        (
            "Recovery report already exists: "
            f"{REPORT_REL}"
        ),
    )

    print(
        f"D1_R2_SCRIPT_SHA256={sha256(__file__)}",
        flush=True,
    )

    print(
        f"D1_R2_SOURCE_R1_SHA256={R1_SCRIPT_SHA256}",
        flush=True,
    )

    print(
        f"D1_R2_SOURCE_PROVENANCE_SHA256="
        f"{R1_PROVENANCE_SHA256}",
        flush=True,
    )

    print(
        f"D1_R2_RECOVERY={RECOVERY_R2}",
        flush=True,
    )

    # Execute the original D1 pipeline:
    # identity -> geometry -> artifacts -> input shift
    # -> reference shift -> frozen inference probes
    # -> scientific report -> provenance.
    #
    # Only load_train_ids() has changed relative to R1.
    _d1.main()


if __name__ == "__main__":
    main()
