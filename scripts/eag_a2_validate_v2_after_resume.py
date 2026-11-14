from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import hashlib
import json
import re
import sys
import time

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "04_runs/EAG_A2_SIM_V2_GEN"
V1 = ROOT / "02_data_sim/SIM_KTC32_V1"
V2 = ROOT / "02_data_sim/SIM_KTC32_V2"
REPORT = ROOT / "05_reports/A2_SIM_V2_full_validation_resume.md"

GENERATOR = ROOT / "03_scripts/03_sim_generate.m"
GENERATOR_ALIAS = ROOT / "03_scripts/eit_eag_sim_generate.m"
RUNNER = ROOT / "03_scripts/eag_a2_v2_runner.m"
META = V1 / "meta.json"
V1_MANIFEST = ROOT / "04_runs/EAG_S03b_finalization/sha256_manifest.csv"

EXPECTED_GENERATOR = (
    "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae"
)
EXPECTED_META = (
    "b29f2c4f4613c3b66ea25f4af50b989e54448d3b7ab81476f320e4ee85d4241c"
)
EXPECTED_V1_MANIFEST = (
    "47ba80d00d7caa3c8eb5f7800d02d02812fc27d0bae218b732e1fb5c75ed6b8b"
)

N_V1 = 6000
N_V2 = 100000
FIELDS = (
    "U", "Uref", "gt", "params",
    "seed", "sigma_nodal", "elapsed_s"
)

MANIFEST = RUN / "manifest_v2.csv"
MANIFEST_TEMP = RUN / "manifest_v2.csv.tmp"
MANIFEST_SHA = RUN / "manifest_v2.sha256"
VALIDATION_LOG = RUN / "validation_progress.log"

started = time.monotonic()

def hard(condition, reason):
    if not condition:
        raise RuntimeError("HARD: " + reason)

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(4 * 1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def log(message):
    line = (
        f"[{datetime.now().isoformat(timespec='seconds')}] "
        + message
    )
    print(line, flush=True)
    with VALIDATION_LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")

def finite_nested(value):
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            return all(
                finite_nested(value[name])
                for name in value.dtype.names
            )
        if value.dtype.kind == "O":
            return all(finite_nested(x) for x in value.flat)
        if value.dtype.kind in "biufc":
            return bool(np.isfinite(value).all())
        return True
    if isinstance(value, np.void):
        return all(
            finite_nested(value[name])
            for name in value.dtype.names or ()
        )
    if isinstance(value, (int, float, complex, np.number)):
        return bool(np.isfinite(value))
    return True

def read_sample(path, fields=FIELDS):
    hard(path.is_file(), f"Missing: {path}")
    data = loadmat(
        path,
        variable_names=list(fields),
        verify_compressed_data_integrity=True,
    )
    for field in fields:
        hard(field in data, f"{path.name}: missing {field}")
    return data

def voltage_sha(U):
    hard(U.shape == (2356, 1), "Voltage shape != 2356x1")
    hard(U.dtype == np.float64, "Voltage dtype != float64")
    return hashlib.sha256(
        np.ascontiguousarray(U).tobytes()
    ).hexdigest()

def gt_counts(gt, disk):
    hard(gt.shape == (256, 256), "GT shape != 256x256")
    hard(np.issubdtype(gt.dtype, np.integer), "GT is not integer")
    hard(bool(np.isin(gt, [0, 1, 2]).all()), "Invalid GT class")
    full = np.bincount(gt.ravel(), minlength=3)
    inside = np.bincount(gt[disk], minlength=3)
    return full.astype(np.int64), inside.astype(np.int64)

def preflight():
    hard(RUN.is_dir(), "A2 run folder missing")
    hard(V1.is_dir() and V2.is_dir(), "V1/V2 dataset folder missing")

    for path in (GENERATOR, GENERATOR_ALIAS):
        hard(
            sha_file(path) == EXPECTED_GENERATOR,
            f"Frozen generator SHA changed: {path.name}"
        )

    hard(sha_file(META) == EXPECTED_META, "V1 meta changed")
    hard(
        sha_file(V1_MANIFEST) == EXPECTED_V1_MANIFEST,
        "V1 manifest changed"
    )

    owner_path = RUN / "a2_owner.json"
    hard(owner_path.is_file(), "A2 ownership evidence missing")
    owner = json.loads(owner_path.read_text(encoding="utf-8"))

    hard(
        sha_file(RUNNER) == owner["active_runner_sha256"],
        "Active runner SHA changed"
    )

    identity_path = RUN / "function_identity_default.csv"
    hard(identity_path.is_file(), "C-a function identity table missing")
    with identity_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hard(
        len(rows) == 5 and all(x["status"] == "PASS" for x in rows),
        "C-a function identity evidence incomplete"
    )
    for row in rows:
        hard(
            row["original_sha256"] == row["active_runner_sha256"],
            "C-a function SHA mismatch"
        )

    for name in (
        "C_b_V1_REGRESSION_AFFINITY_0.log",
        "C_b_V1_REGRESSION_AFFINITY_1.log",
        "V2_PARALLEL_SERIAL.log",
    ):
        path = RUN / name
        hard(path.is_file(), f"Missing HARD gate log: {name}")
        text = path.read_text(
            encoding="utf-8", errors="replace"
        )
        hard(
            "FIVE_SAMPLE_DETERMINISTIC_PASS" in text,
            f"HARD gate not PASS: {name}"
        )

    progress = RUN / "progress.log"
    hard(progress.is_file(), "progress.log missing")
    content = progress.read_text(
        encoding="utf-8", errors="replace"
    )
    if "100000 FILES PRESENT" not in content:
        resume_workers = (
            ("matlab_resume_20261022_165533_w0.log", 31866),
            ("matlab_resume_20261022_165533_w1.log", 31761),
        )
        for filename, expected_count in resume_workers:
            path = RUN / filename
            hard(
                path.is_file(),
                f"Missing resume completion log: {filename}"
            )
            text = path.read_text(
                encoding="utf-8", errors="replace"
            )
            marker = (
                "GENERATION COMPLETE: mode=A2_full "
                f"count={expected_count} "
            )
            hard(
                marker in text,
                f"Resume completion not proven: {filename}"
            )

    # Combined timing CSV is optional.
    # Every MAT must contain a valid elapsed_s value.

    # Exact filenames only: reject temporary or unexpected sample files.
    paths = list(V2.glob("sample_*.mat"))
    pattern = re.compile(r"sample_(\d{6})\.mat")
    ids = []

    for path in paths:
        match = pattern.fullmatch(path.name)
        hard(match is not None, f"Unexpected sample file: {path.name}")
        ids.append(int(match.group(1)))

    hard(
        len(paths) == N_V2,
        f"Expected {N_V2} MAT files; found {len(paths)}"
    )
    hard(
        set(ids) == set(range(1, N_V2 + 1)),
        "V2 IDs missing or duplicated"
    )

    for p in V2.iterdir():
        hard(
            ".part_" not in p.name,
            f"Unfinished temporary file: {p.name}"
        )

    hard(not MANIFEST.exists(), "Final V2 manifest already exists")
    hard(not MANIFEST_TEMP.exists(), "Partial manifest exists")
    hard(not MANIFEST_SHA.exists(), "Manifest SHA already exists")
    hard(not VALIDATION_LOG.exists(), "Validation log already exists")
    hard(not REPORT.exists(), "Resume validation report exists")
    return rows, owner

def check_generation_log():
    path = RUN / "generation_times.csv"
    if not path.is_file():
        return "not present; per-MAT elapsed_s verified"
    return (
        f"present ({path.stat().st_size} bytes); "
        "schema not assumed"
    )


def main():
    rows, owner = preflight()
    log("FULL_VALIDATION_START: 100000 samples")

    x = -.115 + (np.arange(256) + .5) * (.23 / 256)
    y = +.115 - (np.arange(256) + .5) * (.23 / 256)
    xx, yy = np.meshgrid(x, y)
    disk = xx * xx + yy * yy <= (.115 * .115)

    v1_full = np.zeros(3, dtype=np.int64)
    v1_disk = np.zeros(3, dtype=np.int64)
    v2_full = np.zeros(3, dtype=np.int64)
    v2_disk = np.zeros(3, dtype=np.int64)

    v1_voltage_hashes = {}
    v2_voltage_hashes = {}
    n_objects = Counter()

    v1_reference = read_sample(
        V1 / "sample_000001.mat", ("Uref",)
    )["Uref"]

    hard(v1_reference.size == 2356, "V1 Uref length mismatch")
    hard(np.isfinite(v1_reference).all(), "V1 Uref non-finite")

    # V1 is read-only. Establish its full and disk class fractions
    # and all 6000 voltage hashes for cross-dataset uniqueness.
    for sid in range(1, N_V1 + 1):
        path = V1 / f"sample_{sid:06d}.mat"
        data = read_sample(path, ("U", "gt"))

        hard(np.isfinite(data["U"]).all(), "V1 voltage non-finite")
        digest = voltage_sha(data["U"])
        v1_voltage_hashes.setdefault(digest, sid)

        a, b = gt_counts(data["gt"], disk)
        v1_full += a
        v1_disk += b

        if sid % 1000 == 0:
            log(f"V1_BASELINE {sid}/{N_V1}")

    total_bytes = 0
    elapsed_sum = 0.0
    elapsed_min = float("inf")
    elapsed_max = 0.0

    # The temporary manifest is promoted only after all checks PASS.
    with MANIFEST_TEMP.open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "size_bytes", "sha256"])

        for sid in range(1, N_V2 + 1):
            path = V2 / f"sample_{sid:06d}.mat"
            data = read_sample(path)

            seed = np.asarray(data["seed"])
            hard(seed.size == 1, f"ID {sid}: seed not scalar")
            hard(
                float(seed.item()) == float(100000 + sid),
                f"ID {sid}: incorrect seed"
            )

            U = data["U"]
            Uref = data["Uref"]
            gt = data["gt"]
            sigma = data["sigma_nodal"]
            params = data["params"]
            elapsed = data["elapsed_s"]

            hard(
                U.shape == (2356, 1),
                f"ID {sid}: U shape mismatch"
            )
            hard(
                Uref.shape == v1_reference.shape
                and np.array_equal(Uref, v1_reference),
                f"ID {sid}: Uref differs from V1"
            )
            hard(
                sigma.size == 14868,
                f"ID {sid}: sigma_nodal length mismatch"
            )
            hard(
                1 <= params.size <= 4,
                f"ID {sid}: object count outside 1..4"
            )
            hard(
                elapsed.size == 1
                and np.isfinite(elapsed).all()
                and float(elapsed.item()) >= 0,
                f"ID {sid}: elapsed_s invalid"
            )

            for field in FIELDS:
                hard(
                    finite_nested(data[field]),
                    f"ID {sid}: non-finite field {field}"
                )

            elapsed_value = float(elapsed.item())
            elapsed_sum += elapsed_value
            elapsed_min = min(elapsed_min, elapsed_value)
            elapsed_max = max(elapsed_max, elapsed_value)

            voltage_digest = voltage_sha(U)

            hard(
                voltage_digest not in v1_voltage_hashes,
                f"ID {sid}: duplicate U vs V1 "
                f"ID {v1_voltage_hashes.get(voltage_digest)}"
            )
            hard(
                voltage_digest not in v2_voltage_hashes,
                f"ID {sid}: duplicate U vs V2 "
                f"ID {v2_voltage_hashes.get(voltage_digest)}"
            )
            v2_voltage_hashes[voltage_digest] = sid

            a, b = gt_counts(gt, disk)
            v2_full += a
            v2_disk += b
            n_objects[int(params.size)] += 1

            size = path.stat().st_size
            total_bytes += size
            writer.writerow([
                path.relative_to(ROOT).as_posix(),
                size,
                sha_file(path)
            ])

            if sid % 1000 == 0:
                log(f"V2_VALIDATED {sid}/{N_V2}")

    n_generation_rows = check_generation_log()

    # Reconfirm frozen inputs after the complete validation.
    hard(
        sha_file(GENERATOR) == EXPECTED_GENERATOR,
        "Frozen generator changed during validation"
    )
    hard(
        sha_file(GENERATOR_ALIAS) == EXPECTED_GENERATOR,
        "Generator alias changed during validation"
    )
    hard(sha_file(META) == EXPECTED_META, "V1 meta changed")
    hard(
        sha_file(V1_MANIFEST) == EXPECTED_V1_MANIFEST,
        "V1 manifest changed"
    )
    hard(
        sha_file(RUNNER) == owner["active_runner_sha256"],
        "Active runner changed"
    )

    manifest_digest = sha_file(MANIFEST_TEMP)

    v1_full_frac = v1_full / v1_full.sum()
    v1_disk_frac = v1_disk / v1_disk.sum()
    v2_full_frac = v2_full / v2_full.sum()
    v2_disk_frac = v2_disk / v2_disk.sum()

    full_delta = np.abs(v2_full_frac - v1_full_frac)
    disk_delta = np.abs(v2_disk_frac - v1_disk_frac)
    fractions_within_2pp = bool(
        np.all(full_delta <= .02)
        and np.all(disk_delta <= .02)
    )

    hard(
        fractions_within_2pp,
        "V1/V2 class fractions differ by more than 2pp; "
        "scientific review required"
    )

    hard(
        not MANIFEST.exists() and not MANIFEST_SHA.exists(),
        "Final manifest collision during validation"
    )

    MANIFEST_TEMP.rename(MANIFEST)

    with MANIFEST_SHA.open("x", encoding="utf-8") as stream:
        stream.write(f"{manifest_digest}  manifest_v2.csv\n")

    elapsed_s = time.monotonic() - started
    fraction_status = (
        "WITHIN_2PP" if fractions_within_2pp
        else "OUTSIDE_2PP — REVIEW REQUIRED"
    )

    lines = [
        "# Amendment A-2 — SIM_KTC32_V2 generation",
        "",
        "**Status: V2_GENERATION_COMPLETE — generation and full validation PASS.**",
        "",
        "## Provenance",
        "",
        f"- Frozen S03b generator SHA256: `{EXPECTED_GENERATOR}`",
        f"- V2 runner SHA256: `{sha_file(RUNNER)}`",
        f"- V1 meta SHA256: `{EXPECTED_META}`",
        f"- V1 manifest SHA256: `{EXPECTED_V1_MANIFEST}`",
        "- C-a: all five copied physics/sampling functions byte-identical.",
        "- C-b: five V1 samples exactly equal under both production CPU affinities.",
        "- V2 serial/parallel reproducibility: IDs 1–5 exact equality.",
        "- Original V1 and generator remained read-only.",
        "",
        "## Function identity C-a",
        "",
        "| Function | Original SHA256 | Runner SHA256 | Status |",
        "|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| `{row['function']}` | "
            f"`{row['original_sha256']}` | "
            f"`{row['active_runner_sha256']}` | PASS |"
        )

    lines += [
        "",
        "## Full validation",
        "",
        f"- V2 MAT files: {N_V2}/{N_V2}, all SciPy-loadable.",
        "- IDs: 1–100000, contiguous.",
        "- Seeds: 100000 + ID, all verified.",
        "- U: 2356×1; Uref: exactly equal to V1.",
        "- GT: 256×256, classes {0,1,2}.",
        "- sigma_nodal: 14868 nodes; all required fields finite.",
        "- Phantom count: 1–4 objects.",
        "- Duplicate U SHA256 within V2: 0.",
        "- Duplicate U SHA256 against all 6000 V1 samples: 0.",
        f"- Combined generation_times.csv: {n_generation_rows}.",
        f"- Per-MAT elapsed_s minimum: {elapsed_min:.6f} s.",
        f"- Per-MAT elapsed_s mean: {elapsed_sum/N_V2:.6f} s.",
        f"- Per-MAT elapsed_s maximum: {elapsed_max:.6f} s.",
        f"- Verified IDs and seeds directly from {N_V2} MAT files.",
        f"- V2 MAT bytes: {total_bytes}.",
        f"- Validation wall seconds: {elapsed_s:.3f}.",
        f"- Manifest SHA256: `{manifest_digest}`.",
        "- Manifest includes MAT files only, not its own SHA256.",
        "",
        "## Class fractions",
        "",
        "| Region | Class | V1 | V2 | Absolute difference (pp) |",
        "|---|---|---:|---:|---:|",
    ]

    for region, aa, bb in (
        ("Full 256×256", v1_full_frac, v2_full_frac),
        ("Disk", v1_disk_frac, v2_disk_frac),
    ):
        for cls in range(3):
            lines.append(
                f"| {region} | {cls} | {aa[cls]:.8f} | "
                f"{bb[cls]:.8f} | "
                f"{abs(aa[cls]-bb[cls])*100:.5f} |"
            )

    lines += [
        "",
        f"- Fraction comparison: **{fraction_status}**.",
        f"- Disk mask pixels: {int(disk.sum())}.",
        f"- Object count distribution: {dict(sorted(n_objects.items()))}.",
        "",
        "## Scope restrictions",
        "",
        "- No V2 split.",
        "- No V2 validation masks or class weights.",
        "- No V2 training or evaluation.",
        "- V2 cannot be used for model development without further Director authorization.",
        "",
        "V2_GENERATION_COMPLETE",
        "",
    ]

    with REPORT.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))

    with (ROOT / "RUN_REGISTRY.md").open(
        "a", encoding="utf-8"
    ) as stream:
        stream.write(
            "\n- A-2 SIM_KTC32_V2: generation and full validation "
            f"COMPLETE, {N_V2} MAT files, "
            f"manifest SHA256 `{manifest_digest}`. "
            "See `05_reports/A2_SIM_V2_full_validation_resume.md`.\n"
        )

    with (ROOT / "NUMBER_TRACE.md").open(
        "a", encoding="utf-8"
    ) as stream:
        stream.write(
            "\n## A-2 V2 full validation\n"
            f"- Samples: {N_V2}/{N_V2}; source: manifest_v2.csv.\n"
            f"- Total bytes: {total_bytes}; source: manifest_v2.csv.\n"
            f"- V1 full class fractions: {v1_full_frac.tolist()}.\n"
            f"- V2 full class fractions: {v2_full_frac.tolist()}.\n"
            f"- V1 disk class fractions: {v1_disk_frac.tolist()}.\n"
            f"- V2 disk class fractions: {v2_disk_frac.tolist()}.\n"
            "- Duplicate voltage SHA256 within V2 and vs V1: 0.\n"
            f"- Manifest SHA256: {manifest_digest}.\n"
            "- Source: 05_reports/A2_SIM_V2_full_validation_resume.md.\n"
        )

    log(
        f"FULL_VALIDATION_PASS manifest_sha256={manifest_digest}"
    )
    print("V2_GENERATION_COMPLETE")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        reason = str(exc)
        print(f"VALIDATION HARD STOP: {reason}", flush=True)
        if RUN.is_dir():
            with (RUN / "validation_failure.log").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(
                    f"{datetime.now().isoformat()} "
                    f"{type(exc).__name__}: {reason}\n"
                )
        print(f"V2_GENERATION_INCOMPLETE — {reason}")
        sys.exit(2)
