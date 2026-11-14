"""Resume S02 under director Amendment A-1. No sealed data access."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "00_docs/plan/EIT_EAG_EXEC_BLOCKS_W1_V1.md"
SOURCE = ROOT / "03_scripts/02_masks.py"
SCRIPT = Path(__file__).resolve()
OLD_RUN = ROOT / "04_runs/EAG_S02_masks"
RUN = ROOT / "04_runs/EAG_S02_masks_A1"
REPORT = ROOT / "05_reports/S02_masks_A1.md"
BLOCK = ROOT / "05_reports/BLOCK_A_report.md"
BACKUP = ROOT / "05_reports/BLOCK_A_report_pre_A1.md"
REGISTRY = ROOT / "RUN_REGISTRY.md"
TRACE = ROOT / "NUMBER_TRACE.md"
PROTOCOL = ROOT / "06_prereg/PILOT_PROTOCOL_V1.md"
GATES = ROOT / "06_prereg/PILOT_GATES_V1.md"
REF = (
    ROOT / "01_data_real/REAL03_KTC2023/"
    "Codes_Python/Codes_Python/TrainingData/ref.mat"
)

EXPECTED_PLAN = (
    "a3d46e2d30844973c1dd26f7d6a2225507d41c74f47b37a0bac0427bbb4b8864"
)
EXPECTED_SOURCE = (
    "967a9238d2028ec3e902f7ef81689d4f8542520f0104d1ebeb4cc924290b7d4c"
)
EXPECTED_PROTOCOL = (
    "af8f10d212dc05f72c0f3818b314786e690076eafac6cf412c8039fb250da59d"
)
K_VALUES = (0, 2, 4, 6, 8, 10, 12)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD BLOCK: " + message)


def create_text(path, content):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Immutable preflight: do not alter frozen files or the original run.
    for p in (
        PLAN, SOURCE, PROTOCOL, GATES, REF, REGISTRY, TRACE,
        BLOCK, OLD_RUN / "hard_checks.json",
        OLD_RUN / "official_vs_physical.csv",
        OLD_RUN / "C_all32_rotation_counts.csv",
    ):
        hard(p.exists(), f"Missing {relative(p)}")

    hard(sha(PLAN) == EXPECTED_PLAN, "V1.2 plan SHA256 mismatch")
    hard(sha(SOURCE) == EXPECTED_SOURCE, "Original S02 script SHA mismatch")
    hard(sha(PROTOCOL) == EXPECTED_PROTOCOL, "Frozen protocol changed")

    plan_text = PLAN.read_text(encoding="utf-8")
    hard("Amendment A-1" in plan_text, "Amendment A-1 not found")

    old_checks = json.loads(
        (OLD_RUN / "hard_checks.json").read_text(encoding="utf-8")
    )
    check_by_name = {c["check"]: c["pass"] for c in old_checks}
    for name in (
        "T1_official_endpoints",
        "T2_physical_equals_official_L1_L7",
        "T3_full_data",
        "T3_monotonicity",
    ):
        hard(check_by_name.get(name) is True, f"Original {name} not PASS")
    hard(
        check_by_name.get("T4_C_rotation_invariance") is False,
        "Original T4 failure not found",
    )

    for p in (RUN, REPORT, BACKUP):
        hard(not p.exists(), f"Refusing overwrite: {relative(p)}")
    hard(
        "EAG_S02_masks_A1" not in REGISTRY.read_text(encoding="utf-8"),
        "Amendment run already registered",
    )

    ref = loadmat(REF)
    inj = np.asarray(ref["Injref"])
    mpat = np.asarray(ref["Mpat"])
    hard(inj.shape == (32, 76), f"Injref shape {inj.shape}")
    hard(mpat.shape == (32, 31), f"Mpat shape {mpat.shape}")

    # Primary physical-mask implementation, unchanged from S02.
    def mask_physical(e_off):
        off = np.asarray(sorted(set(int(e) for e in e_off)), dtype=int)
        if np.any((off < 0) | (off >= 32)):
            raise ValueError("Electrode indices must be 0..31")
        injection_valid = np.ones(76, dtype=bool)
        measurement_valid = np.ones(31, dtype=bool)
        if len(off):
            injection_valid = ~np.any(inj[off, :] != 0, axis=0)
            measurement_valid = ~np.any(mpat[off, :] != 0, axis=0)
        mask = np.outer(
            injection_valid, measurement_valid
        ).reshape(-1)
        return mask, int(mask.sum()), int(injection_valid.sum())

    # T4': independent recount, deliberately not using mask_physical,
    # vectorized any(), outer(), or the primary valid-index arrays.
    def recount_independent(e_off):
        off = [int(e) for e in e_off]
        injection_ok = []
        measurement_ok = []
        for j in range(76):
            valid = True
            for e in off:
                if inj[e, j] != 0:
                    valid = False
                    break
            injection_ok.append(valid)
        for m in range(31):
            valid = True
            for e in off:
                if mpat[e, m] != 0:
                    valid = False
                    break
            measurement_ok.append(valid)

        flat = []
        n_valid = 0
        for j in range(76):
            for m in range(31):
                keep = injection_ok[j] and measurement_ok[m]
                flat.append(keep)
                if keep:
                    n_valid += 1
        return (
            np.asarray(flat, dtype=bool),
            n_valid,
            sum(injection_ok),
        )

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

    rng = np.random.default_rng(2026)
    records = []
    recount_rows = []
    failures = []

    def add(family, k, rotation, electrodes):
        off = sorted(set(electrodes))
        hard(
            len(off) == k,
            f"Battery {family}, k={k}: incorrect electrode count",
        )

        primary_mask, n_valid, n_inj = mask_physical(off)
        independent_mask, independent_valid, independent_inj = (
            recount_independent(off)
        )

        mask_id = f"M{len(records) + 1:03d}"
        equal = (
            n_valid == independent_valid
            and n_inj == independent_inj
            and np.array_equal(primary_mask, independent_mask)
        )
        if not equal:
            failures.append(
                f"{mask_id} {family} k={k}: "
                f"primary=({n_valid},{n_inj}), "
                f"independent=({independent_valid},{independent_inj}), "
                f"mask_equal={np.array_equal(primary_mask, independent_mask)}"
            )

        records.append({
            "id": mask_id,
            "family": family,
            "k": k,
            "rotation": rotation,
            "E_off": [int(e) + 1 for e in off],
            "N_valid": n_valid,
            "N_inj": n_inj,
        })
        recount_rows.append({
            "id": mask_id,
            "family": family,
            "k": k,
            "N_valid_primary": n_valid,
            "N_valid_independent": independent_valid,
            "N_inj_primary": n_inj,
            "N_inj_independent": independent_inj,
            "mask_elementwise_equal": equal,
        })

    # Exact S02 battery algorithm, ordering, RNG and metadata.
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

    hard(len(records) == 196, f"Battery size {len(records)}")

    # Additional A-1 diagnostic: all 32 rotations for each C/k.
    rotation_rows = []
    for k in K_VALUES:
        for start in range(32):
            _, n_valid, n_inj = mask_physical(contiguous(k, start))
            rotation_rows.append({
                "family": "C",
                "k": k,
                "start_electrode_1based": start + 1,
                "N_valid": n_valid,
                "N_inj": n_inj,
            })

    # Additional A-1 diagnostic: loss caused by each electrode alone.
    single_rows = []
    for e in range(32):
        _, n_valid, n_inj = mask_physical([e])
        single_rows.append({
            "electrode_1based": e + 1,
            "injections_lost": 76 - n_inj,
            "injections_remaining": n_inj,
            "measurements_lost": int(np.count_nonzero(mpat[e, :])),
            "N_valid": n_valid,
        })

    RUN.mkdir(parents=True, exist_ok=False)
    save_csv(RUN / "T4prime_independent_recount.csv", recount_rows)
    save_csv(RUN / "C_all32_rotation_counts.csv", rotation_rows)
    save_csv(RUN / "single_electrode_injection_loss.csv", single_rows)

    if failures:
        result = "BLOCKED"
        details = "\n".join("- " + x for x in failures)
    else:
        result = "PASS"
        details = (
            f"All {len(records)} battery masks: exact N_valid, "
            "N_inj and element-wise mask agreement."
        )

    create_text(
        RUN / "T4prime_result.json",
        json.dumps({
            "status": result,
            "tested_masks": len(records),
            "failed_masks": len(failures),
            "failures": failures,
        }, indent=2) + "\n",
    )

    battery_sha = None
    if not failures:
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
        create_text(
            battery_path,
            json.dumps(
                battery, indent=2, ensure_ascii=False
            ) + "\n",
        )
        battery_sha = sha(battery_path)
        create_text(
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
                    x["N_valid"] for x in items
                ])),
                "mean_N_inj": float(np.mean([
                    x["N_inj"] for x in items
                ])),
            })
        save_csv(RUN / "battery_summary.csv", summary)

        fig, ax = plt.subplots(figsize=(8, 5))
        for family in ("C", "D", "P", "R"):
            subset = [
                x for x in summary if x["family"] == family
            ]
            ax.plot(
                [x["k"] for x in subset],
                [x["mean_N_valid"] for x in subset],
                marker="o",
                label=family,
            )
        ax.set(
            xlabel="Unavailable electrodes (k)",
            ylabel="Mean N_valid",
            title="KTC32 mask battery: N_valid vs k",
        )
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RUN / "N_valid_vs_k.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        for k in K_VALUES:
            subset = [x for x in rotation_rows if x["k"] == k]
            ax.plot(
                [x["start_electrode_1based"] for x in subset],
                [x["N_valid"] for x in subset],
                marker=".",
                linewidth=1.5,
                label=f"k={k}",
            )
        ax.set(
            xlabel="First unavailable electrode (1-based)",
            ylabel="N_valid",
            title="Family C: N_valid across all 32 rotations",
        )
        ax.set_xticks(range(1, 33, 2))
        ax.legend(ncol=2)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RUN / "C_N_valid_vs_rotation.png", dpi=300)
        plt.close(fig)

    script_sha = sha(SCRIPT)
    inputs = {
        relative(p): sha(p)
        for p in (
            PLAN, SOURCE, PROTOCOL, GATES, REF,
            OLD_RUN / "hard_checks.json",
            OLD_RUN / "official_vs_physical.csv",
            OLD_RUN / "C_all32_rotation_counts.csv",
        )
    }
    create_text(
        RUN / "input_sha256.json",
        json.dumps(inputs, indent=2) + "\n",
    )

    table = (
        "| Electrode | Injections lost | Injections remaining "
        "| Measurements lost | N_valid |\n"
        "|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {r['electrode_1based']} "
            f"| {r['injections_lost']} "
            f"| {r['injections_remaining']} "
            f"| {r['measurements_lost']} "
            f"| {r['N_valid']} |"
            for r in single_rows
        )
    )

    report_text = (
        "# S02 — Director Amendment A-1\n\n"
        f"**Status: {result}.**\n\n"
        f"- Plan V1.2 SHA256: `{sha(PLAN)}`\n"
        f"- Original S02 script SHA256: `{sha(SOURCE)}`\n"
        f"- Amendment script SHA256: `{script_sha}`\n"
        f"- Frozen protocol SHA256: `{sha(PROTOCOL)}`\n"
        f"- PILOT_GATES_V1 SHA256 (read only): `{sha(GATES)}`\n"
        f"- T1–T3: PASS in original run, preserved.\n"
        f"- Original T4: withdrawn by Director; no longer HARD.\n"
        f"- T4′: **{result}** — {details}\n"
        f"- Battery masks: {len(records)}.\n"
        + (
            f"- Battery SHA256: `{battery_sha}`.\n"
            if battery_sha else ""
        )
        + "\n## Injections lost per single electrode\n\n"
        + table
        + "\n\n## Outputs\n\n"
        + f"- `{relative(RUN / 'T4prime_independent_recount.csv')}`\n"
        + f"- `{relative(RUN / 'C_all32_rotation_counts.csv')}`\n"
        + f"- `{relative(RUN / 'single_electrode_injection_loss.csv')}`\n"
        + (
            f"- `{relative(RUN / 'C_N_valid_vs_rotation.png')}`\n"
            f"- `{relative(RUN / 'N_valid_vs_k.png')}`\n"
            f"- `{relative(RUN / 'mask_battery_v1.json')}`\n"
            if not failures else ""
        )
    )
    create_text(REPORT, report_text)

    # Preserve the old BLOCKED report byte-for-byte as evidence.
    shutil.copyfile(BLOCK, BACKUP)
    new_block = (
        "# BLOCK A — Data foundation\n\n"
        f"**Current status: {'IN PROGRESS' if not failures else 'BLOCKED at A2'}.**\n\n"
        "## A0 — PASS\n\n"
        f"Frozen PILOT_PROTOCOL_V1 SHA256: `{sha(PROTOCOL)}`. "
        "Not modified.\n\n"
        "## A1 — PASS\n\n"
        "S01 approved by Director, 2026-10-21 16:20.\n\n"
        "## A2 — "
        + result
        + "\n\n"
        "Director Amendment A-1, 2026-10-21 16:35, "
        "withdraws original T4 and replaces it with T4′.\n\n"
        "Original T1–T3: PASS. Original T4 failure retained in "
        f"`{relative(BACKUP)}`.\n\n"
        f"T4′: {details}\n\n"
        f"Amendment report: `{relative(REPORT)}`.\n\n"
        + (
            f"Battery SHA256: `{battery_sha}`.\n\n"
            f"Rotation figure: `{relative(RUN / 'C_N_valid_vs_rotation.png')}`.\n\n"
            if not failures else ""
        )
        + "### Single-electrode injection-loss table\n\n"
        + table
        + "\n\n## A3 — NOT YET EXECUTED\n\n"
        "## A4 — NOT YET EXECUTED\n\n"
        "## Provenance\n\n"
        f"- V1.2 plan SHA256: `{sha(PLAN)}`\n"
        f"- Amendment script SHA256: `{script_sha}`\n"
        f"- Protocol SHA256: `{sha(PROTOCOL)}`\n"
        f"- Gates SHA256: `{sha(GATES)}`\n"
    )
    BLOCK.write_text(new_block, encoding="utf-8")

    with REGISTRY.open("a", encoding="utf-8") as f:
        f.write(
            f"\n| EAG_S02_masks_A1 | S02 Amendment A-1 | "
            f"{relative(SCRIPT)}@{script_sha} | "
            f"{relative(RUN / 'input_sha256.json')} | N/A | "
            f"{relative(RUN)}/ | {result} | "
            f"{date.today().isoformat()} |\n"
        )

    with TRACE.open("a", encoding="utf-8") as f:
        f.write(
            "\n\n## S02 Amendment A-1 — independent recount\n\n"
            f"- Script SHA256: `{script_sha}`\n"
            f"- Plan SHA256: `{sha(PLAN)}`\n"
            f"- T4′ tested masks: {len(records)}\n"
            f"- T4′ failed masks: {len(failures)}\n"
            f"- Source: `{relative(RUN / 'T4prime_independent_recount.csv')}`\n"
            f"- Single-electrode source: "
            f"`{relative(RUN / 'single_electrode_injection_loss.csv')}`\n"
        )

    print("V1.2 PLAN SHA256:", sha(PLAN))
    print("ORIGINAL S02 T1-T3: PASS")
    print("ORIGINAL T4: WITHDRAWN")
    print("T4' TESTED:", len(records))
    print("T4' FAILURES:", len(failures))
    print("A2 AMENDMENT STATUS:", result)
    if battery_sha:
        print("BATTERY SHA256:", battery_sha)
    print("BLOCK REPORT:", relative(BLOCK))

    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
