"""Block A closeout: verify frozen artifacts, update reports, stop at Director gate."""
from pathlib import Path
import csv
import hashlib
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "02_data_sim/SIM_KTC32_V1"
RUN = ROOT / "04_runs/EAG_BLOCK_A_closeout_20261021"
REPORT = ROOT / "05_reports/BLOCK_A_report.md"
A4_REPORT = ROOT / "05_reports/S03b_full_validation.md"
A3_CHECKS = ROOT / "04_runs/EAG_S03a_formal_revalidation/checks.json"
A2_RESULT = ROOT / "04_runs/EAG_S02_masks_A1/T4prime_result.json"
MANIFEST = ROOT / "04_runs/EAG_S03b_finalization/sha256_manifest.csv"
AUDIT = ROOT / "04_runs/EAG_S03b_finalization/audit_summary.json"
PROTOCOL = ROOT / "06_prereg/PILOT_PROTOCOL_V1.md"
GENERATOR = ROOT / "03_scripts/03_sim_generate.m"
EXIT = ROOT / "05_reports/S03b_matlab_exit_code.txt"

EXPECTED = {
    "split.csv": "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    "val_masks_v1.json": "f9a4b2b0bde8eb57773ed64af39dc1861827992bee40a9dfd4632551d0238da0",
    "class_weights_v1.json": "ccfeca4a1bc91a0b0a5347dbb96f6b2d8cd855a923468a97d39f0583d55fe921",
    "meta.json": "b29f2c4f4613c3b66ea25f4af50b989e54448d3b7ab81476f320e4ee85d4241c",
}
MANIFEST_SHA = "47ba80d00d7caa3c8eb5f7800d02d02812fc27d0bae218b732e1fb5c75ed6b8b"
PROTOCOL_SHA = "af8f10d212dc05f72c0f3818b314786e690076eafac6cf412c8039fb250da59d"
GENERATOR_SHA = "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae"
MARKER = "<!-- EIT_EAG_BLOCK_A_S03B_CLOSEOUT_20261021 -->"


def require(condition, message):
    if not condition:
        raise RuntimeError("HARD STOP: " + message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def find_document(filename):
    found = []
    candidate = ROOT / filename
    if candidate.is_file():
        found.append(candidate)

    for dirname in ("00_docs", "03_scripts", "04_runs",
                    "05_reports", "06_prereg"):
        directory = ROOT / dirname
        if directory.is_dir():
            found.extend(directory.rglob(filename))

    found = sorted(set(found))
    require(
        len(found) == 1,
        f"Expected one {filename}; found {len(found)}: {found}"
    )
    return found[0]


def rel(path):
    return path.relative_to(ROOT).as_posix()


def main():
    require(not RUN.exists(), "Closeout run already exists")

    for path in (
        REPORT, A4_REPORT, A3_CHECKS, A2_RESULT,
        MANIFEST, AUDIT, PROTOCOL, GENERATOR, EXIT,
    ):
        require(path.is_file(), f"Missing: {path}")

    registry = find_document("RUN_REGISTRY.md")
    trace = find_document("NUMBER_TRACE.md")
    documents = [REPORT, registry, trace]
    require(len(set(documents)) == 3, "Document paths overlap")

    for path in documents:
        require(
            MARKER not in path.read_text(encoding="utf-8"),
            f"Already closed out: {path}"
        )
        require(
            not path.with_name(path.name + ".s03b_pending").exists(),
            f"Pending edit exists: {path}"
        )

    require(sha(PROTOCOL) == PROTOCOL_SHA, "Protocol SHA")
    require(sha(GENERATOR) == GENERATOR_SHA, "Generator SHA")
    require(sha(MANIFEST) == MANIFEST_SHA, "Manifest SHA")
    require(EXIT.read_text().strip() == "0", "MATLAB exit code")

    for name, expected in EXPECTED.items():
        require(sha(DATA / name) == expected, f"SHA mismatch: {name}")

    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    a3 = json.loads(A3_CHECKS.read_text(encoding="utf-8"))
    masks = json.loads(
        (DATA / "val_masks_v1.json").read_text(encoding="utf-8")
    )
    cw = json.loads(
        (DATA / "class_weights_v1.json").read_text(encoding="utf-8")
    )

    require(a3["status"] == "PASS", "A3 not PASS")
    require(audit["status"] == "PASS", "A4 audit not PASS")
    require(meta["sample_count"] == 6000, "Sample count")
    require(meta["seed_range"] == [1001, 7000], "Seed range")
    require(
        meta["split_counts"] == {
            "train": 4800, "val": 600, "test": 600
        },
        "Split counts"
    )
    require(
        masks["seed"] == 7
        and masks["n_masks"] == 13
        and len(masks["masks"]) == 13,
        "Validation mask configuration"
    )

    weights = np.asarray(cw["weights"], dtype=float)
    train_counts = np.asarray(
        meta["class_fractions"]["full"]["train"]["class_pixel_counts"],
        dtype=float,
    )
    calculated = train_counts.sum() / train_counts
    require(
        np.allclose(weights, calculated, rtol=1e-12, atol=0),
        "Class weights differ from inverse train frequency"
    )

    with (DATA / "split.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        require(
            reader.fieldnames == ["id", "seed", "split"],
            "Split CSV columns"
        )
        split_rows = list(reader)

    require(len(split_rows) == 6000, "Split CSV row count")
    permutation = np.random.default_rng(2026).permutation(6000)

    for position, (row, index) in enumerate(
        zip(split_rows, permutation)
    ):
        expected_split = (
            "train" if position < 4800
            else "val" if position < 5400
            else "test"
        )
        require(
            row == {
                "id": str(int(index) + 1),
                "seed": str(int(index) + 1001),
                "split": expected_split,
            },
            f"Split reproducibility mismatch at row {position+1}"
        )

    full_spread = max(
        meta["class_fractions"]["full"]["spread_percentage_points"]
    )
    disk_spread = max(
        meta["class_fractions"]["disk"]["spread_percentage_points"]
    )
    require(
        full_spread <= 2 and disk_spread <= 2,
        "Class balance threshold"
    )

    # Manifest includes 6000 MAT files, generation_times.csv,
    # and four immutable data artifacts.
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            reader.fieldnames == ["path", "size_bytes", "sha256"],
            "Manifest columns"
        )
        manifest_rows = list(reader)

    prefix = "02_data_sim/SIM_KTC32_V1/"
    expected_paths = {
        prefix + f"sample_{i:06d}.mat"
        for i in range(1, 6001)
    }
    expected_paths.add(prefix + "generation_times.csv")
    expected_paths.update(prefix + name for name in EXPECTED)

    actual_paths = [row["path"] for row in manifest_rows]
    require(
        len(actual_paths) == 6005
        and len(set(actual_paths)) == 6005
        and set(actual_paths) == expected_paths,
        "Manifest coverage or uniqueness"
    )

    print("VERIFYING IMMUTABLE MANIFEST: 6005 entries", flush=True)
    for position, row in enumerate(manifest_rows, 1):
        path = ROOT / row["path"]
        require(path.is_file(), f"Missing manifest file: {row['path']}")
        require(
            path.stat().st_size == int(row["size_bytes"]),
            f"File size mismatch: {row['path']}"
        )
        require(
            sha(path) == row["sha256"],
            f"SHA mismatch: {row['path']}"
        )
        if position % 1000 == 0:
            print(f"MANIFEST VERIFIED: {position}/6005", flush=True)

    wall = float(meta["matlab_wall_seconds"])
    parity = float(a3["parity_max_relative_error"])
    gt_accuracy = float(a3["gt_min_accuracy"])

    block_addition = f"""
{MARKER}

## A4 — S03b Full Simulation and Finalization (2026-10-21)

**Technical status: PASS. Director review: PENDING.**

| Block A step | Status |
|---|---|
| A0 — Frozen protocol and gates | PASS |
| A1 — S01 KTC reference and scoring | PASS |
| A2 — S02 mask battery, Amendment A-1 T4′ | PASS |
| A3 — S03a MATLAB/Python parity and GT validation | PASS |
| A4 — S03b generation, validation and finalization | PASS |

### A4 evidence

- 6000 immutable MATLAB v7 samples, IDs 1–6000, seeds 1001–7000
- MATLAB generation wall time: {wall:.3f} seconds (<24 h)
- 6000/6000 SciPy-loadable; required fields, dimensions, finite values and Uref consistency: PASS
- Deterministic split: 4800 train, 600 val, 600 test; RNG 2026
- Maximum class fraction spread, full image: {full_spread:.6f} percentage points
- Maximum class fraction spread, EIT disk: {disk_spread:.6f} percentage points
- P6 train-only inverse-frequency weights: {weights.tolist()}
- P7 validation: 13 fixed masks, RNG seed 7
- A3 maximum voltage parity relative error: {parity:.12g}
- A3 minimum GT accuracy: {gt_accuracy:.6%}
- Manifest: `{rel(MANIFEST)}`
- Manifest SHA256: `{MANIFEST_SHA}`
- Split SHA256: `{EXPECTED["split.csv"]}`
- Validation mask SHA256: `{EXPECTED["val_masks_v1.json"]}`
- Class weights SHA256: `{EXPECTED["class_weights_v1.json"]}`
- Metadata SHA256: `{EXPECTED["meta.json"]}`
- A4 validation report: `{rel(A4_REPORT)}`

### Director review gate

**STOP after Block A.** Do not start Block B until explicit Director approval.

The 6000 MAT files, frozen preregistration documents, vendor code,
split and fixed validation masks must not be modified.
"""

    registry_addition = f"""
{MARKER}

## Block A closeout — S03b (2026-10-21)

Status: **A0–A4 TECHNICAL PASS; DIRECTOR REVIEW PENDING**.

- Run: `04_runs/EAG_S03b_finalization/`
- Samples: 6000; seeds 1001–7000
- Dataset: `02_data_sim/SIM_KTC32_V1/`
- Report: `{rel(A4_REPORT)}`
- Final report: `{rel(REPORT)}`
- Manifest SHA256: `{MANIFEST_SHA}`
- Split SHA256: `{EXPECTED["split.csv"]}`
- MATLAB wall time: {wall:.3f} s
- Next action: Director review; Block B not authorized.
"""

    trace_addition = f"""
{MARKER}

## Block A / S03b number trace — 2026-10-21

| Quantity | Recorded value | Source |
|---|---|---|
| Generated samples | 6000 | `S03b_matlab_console.log` |
| Seed range | 1001–7000 | `meta.json` |
| MATLAB wall time | {wall:.3f} s | `meta.json` |
| Train / val / test | 4800 / 600 / 600 | `split.csv` |
| Full-image maximum class spread | {full_spread:.6f} pp | `meta.json` |
| EIT-disk maximum class spread | {disk_spread:.6f} pp | `meta.json` |
| P6 class weights | {weights.tolist()} | `class_weights_v1.json` |
| P7 fixed masks | 13; seed 7 | `val_masks_v1.json` |
| A3 parity max relative error | {parity:.12g} | `EAG_S03a_formal_revalidation/checks.json` |
| A3 GT minimum accuracy | {gt_accuracy:.6%} | `EAG_S03a_formal_revalidation/checks.json` |
| SHA manifest entries | 6005 | `sha256_manifest.csv` |

Manifest SHA256: `{MANIFEST_SHA}`.

Split ordering is frozen: permutation order, train then val then test.
The classical baseline uses the first 200 test rows in `split.csv` order.
"""

    additions = [
        block_addition, registry_addition, trace_addition
    ]

    # All preflight checks are complete. Back up the three original
    # documents before modifying any of them.
    RUN.mkdir(parents=True, exist_ok=False)
    backup = RUN / "backups"
    staged = RUN / "staged"
    backup.mkdir()
    staged.mkdir()

    originals = {}
    for path, addition in zip(documents, additions):
        original = path.read_bytes()
        originals[rel(path)] = sha(path)

        with (backup / path.name).open("xb") as f:
            f.write(original)

        separator = b"" if original.endswith(b"\n") else b"\n"
        updated = (
            original + separator + addition.encode("utf-8")
        )
        with (staged / path.name).open("xb") as f:
            f.write(updated)

    for path in documents:
        pending = path.with_name(path.name + ".s03b_pending")
        with pending.open("xb") as f:
            f.write((staged / path.name).read_bytes())
        os.replace(pending, path)

    after = {rel(path): sha(path) for path in documents}
    record = {
        "status": "PASS",
        "director_review": "PENDING",
        "dataset_manifest_sha256": MANIFEST_SHA,
        "document_sha256_before": originals,
        "document_sha256_after": after,
        "backup_directory": rel(backup),
        "updated_documents": [rel(path) for path in documents],
    }
    with (RUN / "closeout_checks.json").open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(record, f, indent=2)
        f.write("\n")

    print("\nBLOCK A CLOSEOUT: PASS")
    for path in documents:
        print("UPDATED:", rel(path))
    print("BACKUPS:", rel(backup))
    print("MANIFEST SHA256:", MANIFEST_SHA)
    print("DIRECTOR REVIEW: PENDING")
    print("BLOCK B: NOT AUTHORIZED")
    print("SIMULATION MAT FILES: UNMODIFIED")


if __name__ == "__main__":
    main()
