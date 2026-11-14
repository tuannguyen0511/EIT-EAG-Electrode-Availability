
from __future__ import annotations

"""
D1 R1: SIM-TO-REAL DIAGNOSTIC RECOVERY

Recovery source:
    03_scripts/11_d1_sim2real_diagnostic.py

Scientific change:
    mesh_geometry() uses 0-based elfaces indices.

Other changes:
    - Isolated R1 output and report paths.
    - Required electrode-angle note in the report.
    - Recovery declaration in provenance.

The original D1 source is loaded without modification.
All other original functions execute unchanged.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_REL = "03_scripts/11_d1_sim2real_diagnostic.py"
ORIGINAL_PATH = ROOT / ORIGINAL_REL

ORIGINAL_SHA256 = (
    "87ddd22e2314754969a13b58d98f87b3e03742833b3ca10d5472d89d884bf967"
)

SCRIPT_REL = "03_scripts/11b_d1_sim2real_diagnostic_r1.py"
OUT_REL = "04_runs/EAG_D1_diag_R1"
REPORT_REL = "05_reports/D1_SIM2REAL_DIAGNOSTIC_R1.md"

RECOVERY_NOTE = (
    "recovery of EAG_D1_diag: elfaces 0-based indexing"
)

ANGLE_NOTE = (
    "elcenterangles not used: offset π/2 relative to the image frame"
)

OUT = ROOT / OUT_REL
REPORT = ROOT / REPORT_REL


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def verify_recovery_source():
    hard(
        ORIGINAL_PATH.is_file(),
        f"Missing original D1 script: {ORIGINAL_REL}",
    )

    observed = sha256(ORIGINAL_PATH)

    hard(
        observed == ORIGINAL_SHA256,
        (
            "Original D1 script SHA256 mismatch: "
            f"observed={observed}"
        ),
    )

    failed_provenance = (
        ROOT / "04_runs/EAG_D1_diag/provenance.json"
    )

    hard(
        failed_provenance.is_file(),
        "Original D1 HARD_STOP provenance missing",
    )

    with failed_provenance.open(
        "r",
        encoding="utf-8",
    ) as handle:
        original_status = json.load(handle)

    hard(
        original_status.get("status") == "HARD_STOP",
        "Original D1 run is not marked HARD_STOP",
    )

    hard(
        Path(__file__).resolve() != ORIGINAL_PATH.resolve(),
        "Recovery script cannot overwrite original script",
    )

    print("D1_R1_ORIGINAL_SHA256_PASS", flush=True)
    print("D1_R1_RECOVERY_CHAIN_PASS", flush=True)


verify_recovery_source()


def load_original_module():
    spec = importlib.util.spec_from_file_location(
        "_d1_original_frozen",
        ORIGINAL_PATH,
    )

    hard(
        spec is not None and spec.loader is not None,
        "Cannot load original D1 module",
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hard(
        module.ROOT.resolve() == ROOT.resolve(),
        "Original D1 repository root mismatch",
    )

    hard(
        module.SCRIPT_REL == ORIGINAL_REL,
        "Original D1 script path mismatch",
    )

    hard(
        module.OUT_REL == "04_runs/EAG_D1_diag",
        "Original D1 output path mismatch",
    )

    hard(
        module.REPORT_REL
        == "05_reports/D1_SIM2REAL_DIAGNOSTIC.md",
        "Original D1 report path mismatch",
    )

    return module


_d1 = load_original_module()


# Configure isolated R1 outputs.
# Do not modify the original source file.

_d1.SCRIPT_REL = SCRIPT_REL
_d1.OUT_REL = OUT_REL
_d1.REPORT_REL = REPORT_REL
_d1.OUT = OUT
_d1.REPORT = REPORT

# The original main() and build_report() calculate
# the script hash using their module's __file__.
# Point this metadata at the actual recovery script.
_d1.__file__ = str(Path(__file__).resolve())


def mesh_geometry():
    """
    Extract electrode centres in the image coordinate frame.

    Mesh_sparse.mat:
        g       : mesh node coordinates
        elfaces : 32 electrode node-index arrays

    elfaces uses 0-based indexing.

    Required geometry checks:
        1. Every electrode node lies at r = 0.115 m,
           within 1e-6 m.
        2. Electrode 1 is at +90 degrees,
           within 0.01 degrees.
        3. Consecutive electrodes are separated
           by +11.25 degrees counterclockwise,
           within 0.01 degrees, including wraparound.

    elcenterangles is deliberately not used.
    """

    mesh = _d1.read_mat(
        "03_scripts/ktc_vendor/Mesh_sparse.mat",
        ["g", "elfaces"],
    )

    g = np.asarray(
        mesh["g"],
        dtype=np.float64,
    )

    _d1.hard(
        g.ndim == 2,
        "Mesh g must be two-dimensional",
    )

    if g.shape[0] in (2, 3) and g.shape[1] > 32:
        g = g.T[:, :2]

    elif g.shape[1] in (2, 3) and g.shape[0] > 32:
        g = g[:, :2]

    else:
        _d1.hard(
            False,
            f"Unsupported mesh g shape: {g.shape}",
        )

    _d1.hard(
        np.isfinite(g).all(),
        "Nonfinite mesh nodes",
    )

    cells = np.asarray(
        mesh["elfaces"],
        dtype=object,
    ).reshape(-1, order="F")

    _d1.hard(
        len(cells) == 32,
        "Expected 32 electrode cells",
    )

    centres = np.zeros(
        (32, 2),
        dtype=np.float64,
    )

    for index, e in enumerate(cells):
        raw = np.asarray(
            e,
            dtype=np.float64,
        ).reshape(-1)

        _d1.hard(
            raw.size > 0,
            f"Empty electrode {index + 1}",
        )

        _d1.hard(
            np.isfinite(raw).all(),
            f"Electrode {index + 1}: nonfinite indices",
        )

        _d1.hard(
            np.all(raw == np.rint(raw)),
            f"Electrode {index + 1}: noninteger node index",
        )

        # Corrected 0-based node indexing.
        ids = np.unique(
            np.asarray(
                e,
                dtype=np.int64,
            ).ravel()
        )

        _d1.hard(
            ids.min() >= 0 and ids.max() < len(g),
            (
                f"Electrode {index + 1} "
                "node index out of range"
            ),
        )

        # Check every electrode node, not only its centre.
        radii = np.linalg.norm(
            g[ids],
            axis=1,
        )

        _d1.hard(
            np.all(
                np.abs(radii - 0.115) <= 1e-6
            ),
            (
                f"Electrode {index + 1}: "
                "boundary radius mismatch"
            ),
        )

        centres[index] = g[ids].mean(axis=0)

    _d1.hard(
        np.isfinite(centres).all(),
        "Invalid electrode centres",
    )

    angles = np.arctan2(
        centres[:, 1],
        centres[:, 0],
    )

    _d1.hard(
        np.isfinite(angles).all(),
        "Invalid electrode angles",
    )

    # Circular angular error avoids branch-cut artifacts.
    first_error_deg = abs(
        np.degrees(
            np.angle(
                np.exp(
                    1j * (angles[0] - np.pi / 2.0)
                )
            )
        )
    )

    _d1.hard(
        first_error_deg <= 0.01,
        (
            "Electrode 1 is not at "
            "90 degrees +/- 0.01 degrees"
        ),
    )

    # Positive CCW steps, including electrode 32 -> 1.
    ccw_steps = np.mod(
        np.roll(angles, -1) - angles,
        2.0 * np.pi,
    )

    ccw_steps_deg = np.degrees(ccw_steps)

    _d1.hard(
        np.all(
            np.abs(ccw_steps_deg - 11.25) <= 0.01
        ),
        (
            "Electrode CCW spacing is not "
            "11.25 degrees +/- 0.01 degrees"
        ),
    )

    print(
        "D1_R1_GEOMETRY_32_OF_32_PASS",
        flush=True,
    )

    print(
        f"D1_R1_ELECTRODE1_ANGLE_DEG="
        f"{np.degrees(angles[0]):.12g}",
        flush=True,
    )

    print(
        f"D1_R1_MAX_SPACING_ERROR_DEG="
        f"{np.max(np.abs(ccw_steps_deg - 11.25)):.12g}",
        flush=True,
    )

    return centres, angles


# Replace only the geometry algorithm.
_d1.mesh_geometry = mesh_geometry


# Preserve the original report generator.
# Add only the Director-required note and R1 figure paths.

_original_build_report = _d1.build_report


def build_report_r1(*args, **kwargs):
    report = _original_build_report(
        *args,
        **kwargs,
    )

    anchor = (
        "## 2. Artefact map: real versus simulation\n\n"
    )

    _d1.hard(
        report.count(anchor) == 1,
        "Unexpected original report section structure",
    )

    _d1.hard(
        report.count(
            "../04_runs/EAG_D1_diag/"
        ) == 2,
        "Unexpected original report figure paths",
    )

    report = report.replace(
        anchor,
        anchor + ANGLE_NOTE + "\n\n",
        1,
    )

    report = report.replace(
        "../04_runs/EAG_D1_diag/",
        "../04_runs/EAG_D1_diag_R1/",
    )

    _d1.hard(
        report.count(ANGLE_NOTE) == 1,
        "Recovery angle note missing or duplicated",
    )

    return report


_d1.build_report = build_report_r1


# Preserve the original JSON writer.
# Add only the required provenance recovery field.

_original_write_json = _d1.write_json


def write_json_r1(path, payload):
    path = Path(path)

    if path.resolve() == (
        OUT / "provenance.json"
    ).resolve():
        payload = dict(payload)

        _d1.hard(
            "recovery" not in payload,
            "Duplicate provenance recovery field",
        )

        payload["recovery"] = RECOVERY_NOTE

    return _original_write_json(
        path,
        payload,
    )


_d1.write_json = write_json_r1


def main():
    # Recheck integrity immediately before execution.
    verify_recovery_source()

    _d1.hard(
        not OUT.exists(),
        f"Recovery run already exists: {OUT_REL}",
    )

    _d1.hard(
        not REPORT.exists(),
        f"Recovery report already exists: {REPORT_REL}",
    )

    print(
        f"D1_R1_SCRIPT_SHA256={sha256(__file__)}",
        flush=True,
    )

    print(
        f"D1_R1_SOURCE_SHA256={ORIGINAL_SHA256}",
        flush=True,
    )

    print(
        f"D1_R1_RECOVERY={RECOVERY_NOTE}",
        flush=True,
    )

    # Execute the original D1 pipeline with the corrected
    # geometry function and isolated recovery outputs.
    _d1.main()


if __name__ == "__main__":
    main()
