"""EIT_EAG S02: physical and official KTC masks. Training data only."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "EAG_S02_masks"
RUN = ROOT / "04_runs" / RUN_NAME
REPORT = ROOT / "05_reports/S02_masks.md"
BLOCK_REPORT = ROOT / "05_reports/BLOCK_A_report.md"
REGISTRY = ROOT / "RUN_REGISTRY.md"
TRACE = ROOT / "NUMBER_TRACE.md"
REF = (
    ROOT / "01_data_real/REAL03_KTC2023/"
    "Codes_Python/Codes_Python/TrainingData/ref.mat"
)
PROTOCOL = ROOT / "06_prereg/PILOT_PROTOCOL_V1.md"
EXPECTED_PROTOCOL_SHA = (
    "af8f10d212dc05f72c0f3818b314786e690076eafac6cf412c8039fb250da59d"
)
K_VALUES = (0, 2, 4, 6, 8, 10, 12)
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def write_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Preflight: never overwrite existing run or frozen artifacts.
    for path in (RUN, REPORT, BLOCK_REPORT):
        if path.exists():
            raise RuntimeError(f"Existing output preserved: {rel(path)}")
    for path in (REF, PROTOCOL, REGISTRY, TRACE):
        if not path.is_file():
            raise RuntimeError(f"Missing prerequisite: {rel(path)}")
    if sha256(PROTOCOL) != EXPECTED_PROTOCOL_SHA:
        raise RuntimeError("HARD: frozen protocol SHA mismatch")
    if RUN_NAME in REGISTRY.read_text(encoding="utf-8"):
        raise RuntimeError("HARD: RUN_NAME already registered")

    ref = loadmat(REF)
    inj = np.asarray(ref["Injref"])
    mpat = np.asarray(ref["Mpat"])

    if inj.shape != (32, 76) or mpat.shape != (32, 31):
        raise RuntimeError(
            f"HARD: Unexpected Injref/Mpat shapes: "
            f"{inj.shape}, {mpat.shape}"
        )

    RUN.mkdir(parents=True, exist_ok=False)
    print("S02 RUN CREATED:", rel(RUN), flush=True)

    def mask_ktc_official(level):
        """Literal level-mask logic from vendor main.py."""
        if level not in range(1, 8):
            raise ValueError("Official level must be 1..7")
        vincl = np.ones((31, 76), dtype=bool)
        rmind = np.arange(0, 2 * (level - 1), 1)
        for ii in range(0, 75):
            for jj in rmind:
                if inj[jj, ii]:
                    vincl[:, ii] = False
                vincl[jj, :] = False
        return vincl.T.flatten()

    def mask_physical(e_off):
        """Drop all injections and measurements touching unavailable electrodes."""
        off = np.asarray(sorted(set(int(e) for e in e_off)), dtype=int)
        if np.any((off < 0) | (off >= 32)):
            raise ValueError("Electrode indices must be 0..31")

        injection_valid = np.ones(76, dtype=bool)
        measurement_valid = np.ones(31, dtype=bool)
        if len(off):
            injection_valid = ~np.any(inj[off, :] != 0, axis=0)
            measurement_valid = ~np.any(mpat[off, :] != 0, axis=0)

        # The S01-verified ordering is injection-major:
        # 31 measurement rows for each of 76 injections.
        mask = np.outer(injection_valid, measurement_valid).reshape(-1)
        return mask, int(mask.sum()), int(injection_valid.sum())

    def contiguous(k, start):
        return [(start + j) % 32 for j in range(k)]

    def dispersed(k, offset):
        if k == 0:
            return []
        return sorted({
            (int(np.floor(j * 32 / k + 0.5)) + offset) % 32
            for j in range(k)
        })

    def paired(k, start, separation):
        h = k // 2
        return sorted(set(
            contiguous(h, start)
            + contiguous(h, (start + separation) % 32)
        ))

    failures = []
    checks = []
    official_rows = []
    rotation_rows = []

    def check(name, ok, detail):
        checks.append({
            "check": name,
            "pass": bool(ok),
            "detail": detail,
        })
        print(
            f"{'PASS' if ok else 'HARD FAIL'}: {name}: {detail}",
            flush=True,
        )
        if not ok:
            failures.append(f"{name}: {detail}")

    # HARD 1: official endpoint counts.
    for level in range(1, 8):
        official = mask_ktc_official(level)
        off = list(range(2 * (level - 1)))
        physical, n_valid, n_inj = mask_physical(off)
        mismatch = np.flatnonzero(official != physical)
        official_rows.append({
            "level": level,
            "k": len(off),
            "N_valid_official": int(official.sum()),
            "N_valid_physical": n_valid,
            "N_inj_physical": n_inj,
            "different_entries": int(mismatch.size),
            "first_differing_indices_0based": " ".join(
                str(int(i)) for i in mismatch[:30]
            ),
        })

    check(
        "T1_official_endpoints",
        official_rows[0]["N_valid_official"] == 2356
        and official_rows[-1]["N_valid_official"] == 513,
        f"L1={official_rows[0]['N_valid_official']}; "
        f"L7={official_rows[-1]['N_valid_official']}",
    )

    # HARD 2: element-wise equality for all seven levels.
    unequal = [
        row for row in official_rows
        if row["different_entries"] != 0
    ]
    check(
        "T2_physical_equals_official_L1_L7",
        len(unequal) == 0,
        "all 7 levels equal" if not unequal else
        "; ".join(
            f"L{r['level']}: {r['different_entries']} differences, "
            f"first 0-based indices [{r['first_differing_indices_0based']}]"
            for r in unequal
        ),
    )

    # HARD 3: k=0 and monotonicity under electrode additions.
    full, n_full, n_inj_full = mask_physical([])
    check(
        "T3_full_data",
        n_full == 2356 and n_inj_full == 76
        and bool(np.all(full)),
        f"N_valid={n_full}, N_inj={n_inj_full}",
    )
    monotone = True
    monotone_detail = []
    for start in range(32):
        last_mask = None
        for k in range(13):
            mask, n_valid, _ = mask_physical(contiguous(k, start))
            if last_mask is not None and np.any(mask & ~last_mask):
                monotone = False
                monotone_detail.append(f"start={start}, k={k}")
            last_mask = mask
    check(
        "T3_monotonicity",
        monotone,
        "all 32 starts × k=0..12" if monotone else
        "; ".join(monotone_detail[:12]),
    )

    # HARD 4: all 32 contiguous-arc rotations, each required k.
    rotation_failures = []
    for k in K_VALUES:
        counts = []
        for start in range(32):
            _, n_valid, n_inj = mask_physical(contiguous(k, start))
            counts.append(n_valid)
            rotation_rows.append({
                "family": "C",
                "k": k,
                "start_0based": start,
                "N_valid": n_valid,
                "N_inj": n_inj,
            })
        if len(set(counts)) != 1:
            rotation_failures.append(
                f"k={k}: min={min(counts)}, max={max(counts)}; "
                f"counts={counts}"
            )
    check(
        "T4_C_rotation_invariance",
        len(rotation_failures) == 0,
        "all 32 rotations at each k" if not rotation_failures
        else " | ".join(rotation_failures),
    )

    write_csv(
        RUN / "official_vs_physical.csv",
        list(official_rows[0]),
        official_rows,
    )
    write_csv(
        RUN / "C_all32_rotation_counts.csv",
        list(rotation_rows[0]),
        rotation_rows,
    )
    write_new(
        RUN / "hard_checks.json",
        json.dumps(checks, indent=2, ensure_ascii=False) + "\n",
    )

    # Stop immediately at the HARD gate. Do not generate a battery
    # that fails its own preregistered physical-mask checks.
    if failures:
        details = "\n".join(f"- {item}" for item in failures)
        s02 = (
            "# S02 — Mask library\n\n"
            "**Status: BLOCKED (HARD checks failed).**\n\n"
            f"Script: `{rel(Path(__file__))}@{SCRIPT_SHA}`\n\n"
            f"Reference: `{rel(REF)}@{sha256(REF)}`\n\n"
            "## HARD failures\n\n"
            f"{details}\n\n"
            "## Diagnostic artifacts\n\n"
            f"- `{rel(RUN / 'official_vs_physical.csv')}`\n"
            f"- `{rel(RUN / 'C_all32_rotation_counts.csv')}`\n"
            f"- `{rel(RUN / 'hard_checks.json')}`\n\n"
            "No physical-mask definition or vendor logic was changed "
            "to force agreement. Battery generation was not attempted.\n"
        )
        write_new(REPORT, s02)
        block = (
            "# BLOCK A — Data foundation\n\n"
            "**Status: BLOCKED at A2 (S02).**\n\n"
            "## A0 — PASS\n\n"
            f"Frozen protocol SHA256: `{sha256(PROTOCOL)}`.\n\n"
            "## A1 — PASS\n\n"
            "S01 approved by director on 2026-10-21 16:20.\n\n"
            "## A2 — BLOCKED\n\n"
            f"{details}\n\n"
            f"See `{rel(REPORT)}` and diagnostic CSVs.\n\n"
            "## A3 — NOT RUN\n\n"
            "Stopped at A2 HARD gate.\n\n"
            "## A4 — NOT RUN\n\n"
            "Stopped at A2 HARD gate.\n"
        )
        write_new(BLOCK_REPORT, block)
        status = "BLOCKED"
    else:
        rng = np.random.default_rng(2026)
        records = []

        def add(family, k, rotation, electrodes):
            off = sorted(set(electrodes))
            if len(off) != k:
                raise RuntimeError(
                    f"HARD: {family} k={k} produced "
                    f"{len(off)} unique electrodes"
                )
            _, n_valid, n_inj = mask_physical(off)
            records.append({
                "id": f"M{len(records) + 1:03d}",
                "family": family,
                "k": k,
                "rotation": rotation,
                "E_off": [int(e) + 1 for e in off],
                "N_valid": n_valid,
                "N_inj": n_inj,
            })

        for k in K_VALUES:
            for start in range(0, 32, 4):
                add("C", k, start, contiguous(k, start))

            for offset in range(4):
                add("D", k, offset, dispersed(k, offset))

            for separation in (16, 8):
                for start in (0, 4, 8, 12):
                    add(
                        "P", k,
                        f"start{start}_sep{separation}",
                        paired(k, start, separation),
                    )

            for draw in range(8):
                electrodes = rng.choice(
                    32, size=k, replace=False
                ).tolist()
                add("R", k, draw, electrodes)

        if len(records) != 196:
            raise RuntimeError(
                f"HARD: expected 196 battery masks, got {len(records)}"
            )

        battery = {
            "name": "mask_battery_v1",
            "version": 1,
            "seed_random": 2026,
            "ordering": "injection-major; 31 measurements per injection",
            "electrode_indexing": "E_off uses 1-based indices",
            "training_families": ["C", "R"],
            "test_only_families": ["D", "P"],
            "k_values": list(K_VALUES),
            "n_masks": len(records),
            "masks": records,
        }
        battery_path = RUN / "mask_battery_v1.json"
        write_new(
            battery_path,
            json.dumps(battery, indent=2, ensure_ascii=False) + "\n",
        )
        battery_sha = sha256(battery_path)
        write_new(
            RUN / "mask_battery_v1.sha256",
            f"{battery_sha}  mask_battery_v1.json\n",
        )
        os.chmod(battery_path, 0o444)

        groups = defaultdict(list)
        for item in records:
            groups[(item["family"], item["k"])].append(item)

        summary = []
        for (family, k), items in sorted(groups.items()):
            summary.append({
                "family": family,
                "k": k,
                "n_masks": len(items),
                "mean_N_valid": float(np.mean([
                    r["N_valid"] for r in items
                ])),
                "mean_N_inj": float(np.mean([
                    r["N_inj"] for r in items
                ])),
            })

        write_csv(
            RUN / "battery_summary.csv",
            list(summary[0]),
            summary,
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        for family in ("C", "D", "P", "R"):
            subset = [
                r for r in summary if r["family"] == family
            ]
            ax.plot(
                [r["k"] for r in subset],
                [r["mean_N_valid"] for r in subset],
                marker="o",
                label=family,
            )
        ax.set(
            xlabel="Unavailable electrodes (k)",
            ylabel="Mean N_valid",
            title="KTC32 physical-mask measurement count",
        )
        ax.grid(alpha=0.3)
        ax.legend(title="Mask family")
        fig.tight_layout()
        fig.savefig(RUN / "N_valid_vs_k.png", dpi=300)
        plt.close(fig)

        write_new(
            REPORT,
            "# S02 — Mask library and fixed battery\n\n"
            "**Status: PASS (all four HARD tests).**\n\n"
            f"- Script: `{rel(Path(__file__))}@{SCRIPT_SHA}`\n"
            f"- Reference: `{rel(REF)}@{sha256(REF)}`\n"
            f"- Battery: `{rel(battery_path)}@{battery_sha}`\n"
            f"- Number of battery masks: {len(records)}\n"
            "- Vector ordering: injection-major, 31 × 76.\n"
            "- Electrode indices: code 0–31; JSON 1–32.\n"
            "- Training families: C, R; test-only: D, P.\n"
            "- All official/physical level masks agree element-wise.\n"
            "- C count invariance checked over all 32 starts.\n\n"
            "## HARD checks\n\n"
            + "\n".join(
                f"- **PASS** {r['check']}: {r['detail']}"
                for r in checks
            )
            + "\n\n## Outputs\n\n"
            f"- `{rel(RUN / 'battery_summary.csv')}`\n"
            f"- `{rel(RUN / 'N_valid_vs_k.png')}`\n"
            f"- `{rel(RUN / 'official_vs_physical.csv')}`\n"
            f"- `{rel(RUN / 'C_all32_rotation_counts.csv')}`\n",
        )

        # Append numerical provenance without altering earlier tables.
        with TRACE.open("a", encoding="utf-8") as f:
            f.write(
                "\n\n## S02 numerical trace\n\n"
                "| ID | Metric | Value | Unit | Source | "
                "Method | Script SHA256 |\n"
                "|---|---|---|---|---|---|---|\n"
            )
            for r in summary:
                for metric, unit in (
                    ("mean_N_valid", "measurements"),
                    ("mean_N_inj", "injections"),
                ):
                    f.write(
                        f"| S02_{r['family']}_K{r['k']}_{metric} "
                        f"| {metric}, {r['family']}, k={r['k']} "
                        f"| {r[metric]} | {unit} "
                        f"| {rel(RUN / 'battery_summary.csv')} "
                        f"| mean over fixed battery rotations "
                        f"| {SCRIPT_SHA} |\n"
                    )

        write_new(
            BLOCK_REPORT,
            "# BLOCK A — Data foundation\n\n"
            "**Status: IN PROGRESS.**\n\n"
            "## A0 — PASS\n\n"
            f"Frozen protocol SHA256: `{sha256(PROTOCOL)}`.\n\n"
            "## A1 — PASS\n\n"
            "Director approved S01 on 2026-10-21 16:20.\n\n"
            "## A2 — PASS\n\n"
            f"All four HARD tests passed. Battery SHA256: "
            f"`{battery_sha}`.\n\n"
            "## A3 — PENDING\n\n"
            "## A4 — PENDING\n",
        )
        status = "PASS"

    with REGISTRY.open("a", encoding="utf-8") as f:
        f.write(
            f"\n| {RUN_NAME} | S02 | "
            f"03_scripts/02_masks.py@{SCRIPT_SHA} | "
            f"{rel(REF)}@{sha256(REF)} | N/A | "
            f"{rel(RUN)}/ | {status} | {date.today().isoformat()} |\n"
        )

    print("S02 STATUS:", status, flush=True)
    print("S02 SCRIPT SHA256:", SCRIPT_SHA, flush=True)
    print("S02 REPORT:", rel(REPORT), flush=True)
    print("BLOCK A REPORT:", rel(BLOCK_REPORT), flush=True)

    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
