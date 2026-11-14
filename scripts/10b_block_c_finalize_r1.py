
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

C3_REL = "03_scripts/10_block_c_report.py"
C3_RECOVERY_REL = "03_scripts/10b_block_c_finalize_r1.py"
G4_BASE_REL = "03_scripts/09_g4_real_sanity.py"
G4_R2_SCRIPT_REL = "03_scripts/09c_g4_finalize_r2.py"

G3_REL = "04_runs/EAG_S07_G3"
G4_R0_REL = "04_runs/EAG_S09_G4"
G4_R1_REL = "04_runs/EAG_S09_G4_R1"
G4_R2_REL = "04_runs/EAG_S09_G4_R2"

G3_DIR = ROOT / G3_REL
G4_R0 = ROOT / G4_R0_REL
G4_R1 = ROOT / G4_R1_REL
G4_R2 = ROOT / G4_R2_REL

REPORT = ROOT / "05_reports/BLOCK_C_GO_NOGO.md"
PROVENANCE = ROOT / "05_reports/BLOCK_C_report_provenance.json"

REGISTRY = ROOT / "RUN_REGISTRY.md"
NUMBER_TRACE = ROOT / "NUMBER_TRACE.md"

C3_SHA = (
    "4d644e5b90fb7a38c3aba3de2d1a8453825ee79c97ec21652c3dbc5282bba3b1"
)
G4_BASE_SHA = (
    "8bc64bbee14426074364479602aa8c65e637be1c41fcba647aaafb6ad410978c"
)
G3_RESULT_SHA = (
    "d6600985595d5541465855a657803c55989e54625e2cb9cf9190dfe67b7fff73"
)
G4_R2_PROVENANCE_SHA = (
    "5ac7a2083cb98ee5c38f261e07ba6fb2cfe58f295295105985cbde000fcf6ce7"
)

REGISTRY_MARKER = "<!-- BLOCK_C_R2_REGISTRY_2026-10-31 -->"
TRACE_MARKER = "<!-- BLOCK_C_R2_NUMBER_TRACE_2026-10-31 -->"


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + str(message))


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(path, expected, label):
    path = Path(path)
    hard(path.is_file(), f"Missing: {label}")
    hard(
        isinstance(expected, str) and len(expected) == 64,
        f"Invalid expected SHA256: {label}",
    )
    actual = sha256(path)
    hard(actual == expected, f"SHA256 mismatch: {label}")
    return actual


def read_json(path):
    path = Path(path)
    hard(path.is_file(), f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b, tolerance=1e-12):
    return (
        math.isfinite(float(a))
        and math.isfinite(float(b))
        and abs(float(a) - float(b)) <= tolerance
    )


def normalized_number(value):
    s = str(value).strip()
    if re.fullmatch(r"\d+(?:\.0+)?", s):
        return int(float(s))
    match = re.search(r"([1-7])$", s)
    hard(match is not None, f"Unrecognized ID: {value}")
    return int(match.group(1))


def load_original_c3():
    verify_hash(ROOT / C3_REL, C3_SHA, C3_REL)
    verify_hash(ROOT / G4_BASE_REL, G4_BASE_SHA, G4_BASE_REL)

    spec = importlib.util.spec_from_file_location(
        "eag_c3_verified_original",
        ROOT / C3_REL,
    )
    hard(
        spec is not None and spec.loader is not None,
        "Cannot import original C3",
    )

    c3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c3)

    hard(c3.ROOT.resolve() == ROOT.resolve(), "Root mismatch")
    hard(c3.REPORT.resolve() == REPORT.resolve(), "Report mismatch")
    hard(
        c3.REPORT_PROVENANCE.resolve() == PROVENANCE.resolve(),
        "Provenance path mismatch",
    )
    return c3


def verify_recovery_chain():
    r0_path = G4_R0 / "provenance.json"
    r1_path = G4_R1 / "provenance.json"
    r2_path = G4_R2 / "provenance.json"

    verify_hash(
        r2_path,
        G4_R2_PROVENANCE_SHA,
        "G4 R2 provenance",
    )

    r0 = read_json(r0_path)
    r1 = read_json(r1_path)
    r2 = read_json(r2_path)

    hard(r0.get("status") == "HARD_STOP", "R0 status mismatch")
    hard(r1.get("status") == "HARD_STOP", "R1 status mismatch")
    hard(r2.get("status") == "COMPLETE", "R2 not complete")
    hard(r2.get("gate_status") == "FAIL", "R2 gate not FAIL")

    hard(
        r0.get("script_sha256") == G4_BASE_SHA,
        "R0 base script mismatch",
    )
    hard(
        r1.get("script_sha256") == G4_BASE_SHA,
        "R1 base script mismatch",
    )
    hard(
        r2.get("base_script_sha256") == G4_BASE_SHA,
        "R2 base script mismatch",
    )

    recovery = r1.get("recovery", {})
    hard(
        recovery.get("effective_inference_batch") == 32,
        "R1 inference batch mismatch",
    )
    hard(
        recovery.get("original_failed_provenance_sha256")
        == sha256(r0_path),
        "R1 to R0 provenance link mismatch",
    )
    hard(
        r2.get("source_run") == G4_R1_REL,
        "R2 source run mismatch",
    )
    hard(
        r2.get("source_run_provenance_sha256")
        == sha256(r1_path),
        "R2 to R1 provenance link mismatch",
    )
    hard(
        r2.get("real_inference_rerun") is False,
        "R2 must not rerun real inference",
    )

    verify_hash(
        ROOT / G4_R2_SCRIPT_REL,
        r2.get("script_sha256"),
        "G4 R2 finalization script",
    )

    for name in ("g4_scores.csv", "predictions.npz", "fig_g4.png"):
        r1_hash = r1.get("output_sha256", {}).get(name)
        r2_hash = r2.get("output_sha256", {}).get(name)

        hard(
            r1_hash == r2_hash,
            f"R1/R2 artifact hash differs: {name}",
        )
        verify_hash(G4_R1 / name, r1_hash, f"R1 {name}")
        verify_hash(G4_R2 / name, r2_hash, f"R2 {name}")

    print("G4_RECOVERY_CHAIN_PASS", flush=True)
    return r0, r1, r2


def audit_g4(g4, g4_provenance):
    hard(g4.get("analysis") == "CONFIRMATORY", "G4 scope mismatch")
    hard(g4.get("identity_pass") is True, "G4 identity failed")
    hard(g4.get("g4_pass") is False, "Expected G4 FAIL")
    hard(g4_provenance.get("gate_status") == "FAIL", "G4 gate mismatch")

    identities = g4.get("identity", [])
    expected_identities = {
        (sample, mask)
        for sample in (742, 3321, 1484)
        for mask in ("M001", "M061", "M121")
    }

    hard(len(identities) == 9, "Identity count mismatch")
    hard(
        {
            (int(x["sample_id"]), x["mask_id"])
            for x in identities
        } == expected_identities,
        "Identity coverage mismatch",
    )
    hard(
        all(float(x["abs_delta"]) <= 1e-9 for x in identities),
        "Identity tolerance mismatch",
    )

    table = pd.read_csv(G4_R2 / "g4_scores.csv")
    s01 = pd.read_csv(ROOT / "04_runs/EAG_S01_audit/scores.csv")

    required = {
        "phantom", "level", "N_valid",
        "b0_score", "classical_score",
        "difference_b0_minus_classical",
    }
    hard(required.issubset(table.columns), "G4 table schema mismatch")
    hard(len(table) == 28, "Expected 28 G4 rows")
    hard(len(s01) == 28, "Expected 28 S01 rows")

    s01 = s01.copy()
    s01["phantom"] = s01["phantom"].map(normalized_number)
    s01["level"] = s01["level"].map(normalized_number)

    hard(
        not table.duplicated(["phantom", "level"]).any(),
        "Duplicate G4 rows",
    )
    hard(
        not s01.duplicated(["phantom", "level"]).any(),
        "Duplicate S01 rows",
    )

    expected_pairs = {
        (phantom, level)
        for phantom in range(1, 5)
        for level in range(1, 8)
    }

    actual_pairs = {
        (int(row.phantom), int(row.level))
        for row in table.itertuples(index=False)
    }
    hard(actual_pairs == expected_pairs, "G4 coverage mismatch")

    merged = table.merge(
        s01,
        on=["phantom", "level"],
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_g4", "_s01"),
    )

    hard(len(merged) == 28, "S01/G4 merge count mismatch")
    hard(merged["_merge"].eq("both").all(), "S01/G4 keys mismatch")

    hard(
        np.allclose(
            merged["classical_score"].to_numpy(dtype=float),
            merged["score"].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        ),
        "G4 classical scores differ from S01",
    )
    hard(
        np.array_equal(
            merged["N_valid_g4"].to_numpy(dtype=int),
            merged["N_valid_s01"].to_numpy(dtype=int),
        ),
        "G4/S01 N_valid mismatch",
    )

    result_rows = g4.get("scores", [])
    hard(len(result_rows) == 28, "G4 JSON row count mismatch")

    by_pair = {
        (int(r["phantom"]), int(r["level"])): r
        for r in result_rows
    }
    hard(set(by_pair) == expected_pairs, "G4 JSON coverage mismatch")

    for row in table.itertuples(index=False):
        record = by_pair[(int(row.phantom), int(row.level))]
        for field in (
            "b0_score",
            "classical_score",
            "difference_b0_minus_classical",
        ):
            hard(
                close(record[field], getattr(row, field)),
                f"G4 JSON/CSV mismatch: {field}",
            )

    full = merged.loc[merged["level"].eq(1)]
    hard(len(full) == 4, "Expected four full-data rows")

    b0_mean = float(full["b0_score"].mean())
    classical_mean = float(full["score"].mean())
    threshold = classical_mean - 0.05

    hard(
        close(g4["b0_full_mean"], b0_mean),
        "G4 B0 mean mismatch",
    )
    hard(
        close(g4["classical_full_mean"], classical_mean),
        "G4 classical mean mismatch",
    )
    hard(
        close(g4["threshold"], threshold),
        "G4 threshold mismatch",
    )
    hard(b0_mean < threshold, "G4 decision mismatch")

    print("G4_28_OF_28_S01_AUDIT_PASS", flush=True)
    print(f"G4_B0_FULL={b0_mean:.17g}", flush=True)
    print(f"G4_CLASSICAL_FULL={classical_mean:.17g}", flush=True)
    print(f"G4_THRESHOLD={threshold:.17g}", flush=True)

    return b0_mean, classical_mean, threshold


def plan_append(path, marker, section):
    hard(path.is_file(), f"Missing append-only document: {path}")
    old = path.read_bytes()

    hard(
        marker.encode("utf-8") not in old,
        f"Block C marker already present: {path.name}",
    )

    separator = b"\n" if old.endswith(b"\n") else b"\n\n"
    new = old + separator + section.encode("utf-8")

    hard(new.startswith(old), "Append-only prefix mismatch")
    return old, new


def atomic_bytes(path, content):
    path = Path(path)
    temp = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temp, path)

    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def make_registry_section(c3, g3, g4, r0, r1, r2):
    records = [
        (
            "EAG_S07_G3",
            "COMPLETE",
            "PASS",
            f"{G3_REL}/g3_result.json",
            f"{G3_REL}/provenance.json",
        ),
        (
            "EAG_S09_G4",
            "HARD_STOP",
            "NOT ESTABLISHED",
            f"{G4_R0_REL}/provenance.json",
            f"{G4_R0_REL}/provenance.json",
        ),
        (
            "EAG_S09_G4_R1",
            "HARD_STOP",
            "NOT ESTABLISHED",
            f"{G4_R1_REL}/provenance.json",
            f"{G4_R1_REL}/provenance.json",
        ),
        (
            "EAG_S09_G4_R2",
            "COMPLETE",
            "FAIL",
            f"{G4_R2_REL}/g4_result.json",
            f"{G4_R2_REL}/provenance.json",
        ),
    ]

    lines = [
        REGISTRY_MARKER,
        "## Block C confirmatory finalization (2026-10-31)",
        "",
        "Recovery-aware registry entries. Previous entries remain unchanged.",
        "",
    ]

    for run_id, execution, gate, evidence, provenance in records:
        evidence_sha = sha256(c3.safe_path(evidence))
        provenance_sha = sha256(c3.safe_path(provenance))

        lines.append(
            f"- **{run_id}** | execution: {execution} | "
            f"gate: {gate} | evidence: `{evidence}` | "
            f"evidence SHA256: `{evidence_sha}` | "
            f"provenance: `{provenance}` | "
            f"provenance SHA256: `{provenance_sha}`"
        )

    lines.extend([
        "",
        "Block C suggested decision: **STOP-DEBUG**.",
        "Director retains final decision authority.",
        "",
    ])

    return "\n".join(lines)


def make_trace_section(c3):
    sources = [
        ("G3(a') statistics", f"{G3_REL}/g3a.csv"),
        ("G3(b) mixed models", f"{G3_REL}/g3b.csv"),
        ("G3 combined decision", f"{G3_REL}/g3_result.json"),
        ("Exploratory E1-E6", f"{G3_REL}/exploratory.json"),
        ("G3 provenance", f"{G3_REL}/provenance.json"),
        ("G4 28 scores", f"{G4_R2_REL}/g4_scores.csv"),
        ("G4 final gate", f"{G4_R2_REL}/g4_result.json"),
        ("G4 R2 provenance", f"{G4_R2_REL}/provenance.json"),
        ("G4 R1 failure", f"{G4_R1_REL}/provenance.json"),
        ("G4 original failure", f"{G4_R0_REL}/provenance.json"),
        ("G2 source", "04_runs/EAG_S06_eval_seed42/G2_report.md"),
        ("Block A closure", "05_reports/BLOCK_A_closure_addendum.md"),
        ("Block B closure", "05_reports/BLOCK_B_closure_addendum.md"),
        ("C3 original script", C3_REL),
        ("C3 finalization script", C3_RECOVERY_REL),
    ]

    rows = []

    for label, relative in sources:
        path = c3.safe_path(relative)
        hard(path.is_file(), f"Trace source missing: {relative}")
        rows.append([
            label,
            f"`{relative}`",
            f"`{sha256(path)}`",
        ])

    return "\n".join([
        TRACE_MARKER,
        "## Block C number trace (2026-10-31)",
        "",
        c3.md_table(["Metric/evidence", "Source", "SHA256"], rows),
        "",
        "G1/G2 source documents are carried forward. "
        "Their PASS determinations are not independently "
        "revalidated by this C3 finalization.",
        "",
    ])


def render_report(c3, g3, g4, exploratory,
                  g3_prov, g4_prov, hashes,
                  registry_sha, trace_sha, decisions,
                  r0, r1, r2):

    # The original report builder contains literal legacy G4 paths.
    # Redirect reads to the SHA256-verified R2 files.
    original_safe_path = c3.safe_path

    legacy_prefix = f"{G4_R0_REL}/"
    recovery_prefix = f"{G4_R2_REL}/"

    def recovery_safe_path(relative):
        if str(relative).startswith(legacy_prefix):
            relative = recovery_prefix + str(relative)[len(legacy_prefix):]
        return original_safe_path(relative)

    c3.safe_path = recovery_safe_path
    c3.G4_DIR = G4_R2

    report, suggested = c3.build_report(
        g3, g4, exploratory,
        g3_prov, g4_prov,
        hashes, registry_sha, trace_sha, decisions,
    )

    hard(suggested == "STOP-DEBUG", "Unexpected decision mapping")

    # Correct the paths printed by the original report builder.
    report = report.replace(legacy_prefix, recovery_prefix)

    hard(
        legacy_prefix not in report,
        "Legacy G4 evidence path remains in report",
    )

    # The original C3 hardcodes G1/G2 PASS. Do not present these
    # as independently verified gate decisions.
    lines = report.splitlines()
    g1_count = 0
    g2_count = 0

    for i, line in enumerate(lines):
        if line.startswith("| G1 |"):
            lines[i] = (
                "| G1 | Block A approval | "
                "Block A closure evidence carried forward | "
                "CARRIED FORWARD |"
            )
            g1_count += 1

        elif line.startswith("| G2 |"):
            lines[i] = (
                "| G2 | Single-seed gate (D-4) | "
                "S06 G2 evidence carried forward; "
                "not independently revalidated | "
                "CARRIED FORWARD |"
            )
            g2_count += 1

    hard(
        g1_count == 1 and g2_count == 1,
        "G1/G2 report-row replacement mismatch",
    )

    report = "\n".join(lines) + "\n"
    report = report.replace(
        "- G4 wall time:",
        "- G4 R2 finalization wall time:",
    )

    recovery_section = "\n".join([
        "### G4 recovery and C3 audit scope",
        "",
        f"- Original G4: `{G4_R0_REL}`, execution HARD_STOP.",
        f"- R1: `{G4_R1_REL}`, execution HARD_STOP "
        "after the classical-mean hardcode mismatch.",
        f"- R2: `{G4_R2_REL}`, execution COMPLETE, gate FAIL.",
        "- R1 used effective CUDA FP16 batch size 32.",
        "- R2 independently rechecked 9 identity cases and "
        "rescored 28 predictions without rerunning real inference.",
        "- R2 classical full mean was derived from the "
        "SHA256-verified S01 comparator.",
        "- G4 scientific FAIL does not constitute an execution HARD_STOP.",
        f"- R0 provenance SHA256: "
        f"`{sha256(G4_R0 / 'provenance.json')}`.",
        f"- R1 provenance SHA256: "
        f"`{sha256(G4_R1 / 'provenance.json')}`.",
        f"- R2 provenance SHA256: "
        f"`{sha256(G4_R2 / 'provenance.json')}`.",
        f"- G4 R2 script SHA256: "
        f"`{sha256(ROOT / G4_R2_SCRIPT_REL)}`.",
        f"- C3 original script SHA256: `{C3_SHA}`.",
        f"- C3 finalization script SHA256: "
        f"`{sha256(__file__)}`.",
        "",
        "G1 and G2 evidence files were checked for existence and "
        "hashed, but their PASS determinations were not independently "
        "revalidated by this C3 execution. Their statuses are "
        "reported as CARRIED FORWARD, not newly established.",
        "",
        "The original C3 decision mapping is preserved: "
        "**G4 FAIL implies STOP-DEBUG**, subject to Director review.",
        "",
    ])

    anchor = "## 10. Evidence limitations"
    hard(
        report.count(anchor) == 1,
        "Report limitations section mismatch",
    )

    report = report.replace(
        anchor,
        recovery_section + anchor,
        1,
    )

    hard(
        "**FINAL SUGGESTED DECISION: STOP-DEBUG**" in report,
        "Final decision missing",
    )

    return report, suggested


def main():
    start = time.perf_counter()
    c3 = load_original_c3()

    # This preflight also rejects existing C3 report outputs.
    input_hashes = c3.preflight()

    r0, r1, r2 = verify_recovery_chain()

    g3_required = [
        "g3_result.json",
        "g3a.csv",
        "g3b.csv",
        "g3b_models.txt",
        "exploratory.json",
        "exploratory_e1_g3a.csv",
        "exploratory_e1_g3b.csv",
        "exploratory_e2_g3b.csv",
        "exploratory_e3_g3b.csv",
        "exploratory_e4_g3b.csv",
        "exploratory_e5_paired.csv",
        "fig_score_vs_k_by_family.png",
        "fig_score_vs_Nvalid.png",
        "fig_partial_logOEDA.png",
    ]

    g4_required = [
        "g4_result.json",
        "g4_scores.csv",
        "predictions.npz",
        "fig_g4.png",
    ]

    g3_prov = c3.verify_run(
        G3_DIR,
        g3_required,
        "03_scripts/07_h2_analysis.py",
    )

    g4_prov = c3.verify_run(
        G4_R2,
        g4_required,
        G4_R2_SCRIPT_REL,
    )

    verify_hash(
        G3_DIR / "g3_result.json",
        G3_RESULT_SHA,
        "G3 result",
    )

    g3 = c3.load_json(f"{G3_REL}/g3_result.json")
    g4 = c3.load_json(f"{G4_R2_REL}/g4_result.json")
    exploratory = c3.load_json(f"{G3_REL}/exploratory.json")

    decisions = c3.validate_results(g3, g4, exploratory)

    hard(
        decisions[2] is True,
        "G3 result differs from audited PASS",
    )
    hard(
        decisions[3] is False,
        "G4 result differs from audited FAIL",
    )

    audit_g4(g4, g4_prov)

    print("C3_G3_VALIDATION_PASS", flush=True)
    print("C3_G4_VALIDATION_PASS", flush=True)

    # Plan append-only changes without modifying files.
    registry_section = make_registry_section(
        c3, g3, g4, r0, r1, r2
    )
    trace_section = make_trace_section(c3)

    registry_old, registry_new = plan_append(
        REGISTRY, REGISTRY_MARKER, registry_section
    )
    trace_old, trace_new = plan_append(
        NUMBER_TRACE, TRACE_MARKER, trace_section
    )

    registry_sha = digest_bytes(registry_new)
    trace_sha = digest_bytes(trace_new)

    input_hashes[C3_REL] = C3_SHA
    input_hashes[C3_RECOVERY_REL] = sha256(__file__)
    input_hashes[G4_BASE_REL] = G4_BASE_SHA
    input_hashes[G4_R2_SCRIPT_REL] = sha256(
        ROOT / G4_R2_SCRIPT_REL
    )
    input_hashes[f"{G3_REL}/g3_result.json"] = G3_RESULT_SHA
    input_hashes[f"{G3_REL}/provenance.json"] = sha256(
        G3_DIR / "provenance.json"
    )
    input_hashes[f"{G4_R2_REL}/provenance.json"] = (
        G4_R2_PROVENANCE_SHA
    )

    input_hashes["RUN_REGISTRY.md"] = registry_sha
    input_hashes["NUMBER_TRACE.md"] = trace_sha

    report, suggested = render_report(
        c3, g3, g4, exploratory,
        g3_prov, g4_prov,
        input_hashes, registry_sha, trace_sha,
        decisions, r0, r1, r2,
    )

    report_sha = digest_bytes(report.encode("utf-8"))

    # No repository modification occurs before this point.
    hard(not REPORT.exists(), "Block C report already exists")
    hard(not PROVENANCE.exists(), "Block C provenance already exists")
    hard(
        REGISTRY.read_bytes() == registry_old,
        "Registry changed during audit",
    )
    hard(
        NUMBER_TRACE.read_bytes() == trace_old,
        "Number trace changed during audit",
    )

    print("C3_ALL_PREFLIGHT_CHECKS_PASS", flush=True)

    # Append-only updates preserve every original byte.
    # Provenance is written last, after all outputs exist.
    atomic_bytes(REGISTRY, registry_new)
    atomic_bytes(NUMBER_TRACE, trace_new)

    hard(
        sha256(REGISTRY) == registry_sha,
        "Registry post-write hash mismatch",
    )
    hard(
        sha256(NUMBER_TRACE) == trace_sha,
        "Number trace post-write hash mismatch",
    )

    c3.atomic_text(REPORT, report)

    hard(
        sha256(REPORT) == report_sha,
        "Report post-write hash mismatch",
    )

    c3.write_json(
        PROVENANCE,
        {
            "status": "COMPLETE",
            "analysis": "CONFIRMATORY_BLOCK_C_REPORT",
            "script": C3_RECOVERY_REL,
            "script_sha256": sha256(__file__),
            "original_c3_script": C3_REL,
            "original_c3_script_sha256": C3_SHA,
            "g3_provenance_sha256": sha256(
                G3_DIR / "provenance.json"
            ),
            "g4_r2_provenance_sha256":
                G4_R2_PROVENANCE_SHA,
            "g4_recovery_chain": [
                {
                    "run": G4_R0_REL,
                    "status": "HARD_STOP",
                    "provenance_sha256": sha256(
                        G4_R0 / "provenance.json"
                    ),
                },
                {
                    "run": G4_R1_REL,
                    "status": "HARD_STOP",
                    "provenance_sha256": sha256(
                        G4_R1 / "provenance.json"
                    ),
                },
                {
                    "run": G4_R2_REL,
                    "status": "COMPLETE",
                    "gate": "FAIL",
                    "provenance_sha256":
                        G4_R2_PROVENANCE_SHA,
                },
            ],
            "g1_g2_status":
                "CARRIED_FORWARD_NOT_INDEPENDENTLY_REVALIDATED",
            "g3_pass": True,
            "g4_pass": False,
            "suggested_decision": suggested,
            "decision_authority": "DIRECTOR",
            "input_sha256": input_hashes,
            "registry_before_sha256":
                digest_bytes(registry_old),
            "registry_after_sha256": registry_sha,
            "number_trace_before_sha256":
                digest_bytes(trace_old),
            "number_trace_after_sha256": trace_sha,
            "report_sha256": report_sha,
            "end_utc": c3.utc_now(),
            "wall_seconds": time.perf_counter() - start,
        },
    )

    print("C3_G3_PASS=True", flush=True)
    print("C3_G4_PASS=False", flush=True)
    print("C3_SUGGESTED_DECISION=STOP-DEBUG", flush=True)
    print(
        f"C3_REPORT_SHA256={report_sha}",
        flush=True,
    )
    print(
        f"C3_REPORT_PROVENANCE_SHA256={sha256(PROVENANCE)}",
        flush=True,
    )
    print(
        f"C3_REGISTRY_SHA256={registry_sha}",
        flush=True,
    )
    print(
        f"C3_NUMBER_TRACE_SHA256={trace_sha}",
        flush=True,
    )
    print("BLOCK_C_COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if str(exc).startswith("HARD_STOP:"):
            raise
        raise RuntimeError(
            f"HARD_STOP: {type(exc).__name__}: {exc}"
        ) from exc
