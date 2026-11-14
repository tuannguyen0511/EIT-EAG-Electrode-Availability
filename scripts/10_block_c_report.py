
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "05_reports/BLOCK_C_GO_NOGO.md"
REPORT_PROVENANCE = ROOT / "05_reports/BLOCK_C_report_provenance.json"
G3_DIR = ROOT / "04_runs/EAG_S07_G3"
G4_DIR = ROOT / "04_runs/EAG_S09_G4"

EXPECTED = {
    "06_prereg/PILOT_GATES_V1.md":
        "ff6811f050c5c927bf1d39a5bdfee8549f2f5aa9a76178dde76fc3b73cf75153",
    "06_prereg/PILOT_GATES_AMENDMENT_D5.md":
        "75b5482789264c40cd1b20745dd6f7e07d1c2aa902819e26106bfa66672190ae",
    "06_prereg/PILOT_GATES_AMENDMENT_D9.md":
        "26bd9a9dca8f7cbd9e11bff63c6829a71227f3efed2adf7a2efa8687dfafb21d",
    "04_runs/EAG_S06_eval_seed42/scores_unique.parquet":
        "b8614c09ce0a5ef058ad75a988f49884ac6e04a232c7c0173137c981ff8b67cb",
    "04_runs/EAG_S06_eval_seed42/scores_long.parquet":
        "102fa1ab009d85de227a60428a3a9561a0f73999878c195f9214090843b5fee7",
    "04_runs/EAG_S08_classical/scores_unique.parquet":
        "c36cdca8a5617136a2df4961bb4f363603048c5f3912a9ad22bd1d26779d5f6f",
    "04_runs/EAG_S04_oed/oed_battery_v1.parquet":
        "856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2",
    "04_runs/EAG_S02_masks_A1/mask_battery_v1.json":
        "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7",
    "04_runs/EAG_S01_audit/scores.csv":
        "02c5ee838760b753de76b92660de94814fa556862691ffd7536e3352904f650c",
    "02_data_sim/SIM_KTC32_V1/split.csv":
        "aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f",
    "04_runs/EAG_S05_B0_seed42/best.pt":
        "e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1",
    "03_scripts/ktc_vendor/KTCScoring.py":
        "b7229ae8638834672da67e6d10773d8c5d0e07840b9ecdbf93f226205224495a",
}

GO_SHA = "269d28bf2babc9e2b3ebdf7723258d3147c7a60f4ed577d0199d825f2a7b4040"
BLOCK_B_SHA = "93af95d37e8a2eb01f05f6bcad3340d211a79e687aed39c586a6816937221bc2"


def hard(cond, msg):
    if not cond:
        raise RuntimeError("HARD_STOP: " + str(msg))


def safe_path(relative):
    p = (ROOT / relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()), f"Outside repository: {relative}")
    hard(
        not any(
            part.lower().startswith("evaluationdata") or
            part.lower() == "sim_ktc32_v2"
            for part in p.parts
        ),
        f"Forbidden path: {relative}",
    )
    return p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(relative, expected):
    p = safe_path(relative)
    hard(p.is_file(), f"Missing input: {relative}")
    actual = sha256(p)
    hard(actual == expected, f"SHA256 mismatch: {relative}: {actual}")
    return actual


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else str(v)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="",
            dir=path.parent, prefix=path.name + ".",
            suffix=".tmp", delete=False
        ) as f:
            temp = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_text(
        path,
        json.dumps(clean(data), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n",
    )


def load_json(relative):
    path = safe_path(relative)
    hard(path.is_file(), f"Missing JSON: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def preflight():
    hashes = {
        relative: verify(relative, expected)
        for relative, expected in EXPECTED.items()
    }
    hashes["05_reports/BLOCK_B_report.md"] = verify(
        "05_reports/BLOCK_B_report.md", BLOCK_B_SHA
    )
    hashes["00_docs/plan/DIRECTOR_BLOCK_C_GO_2026-10-30.md"] = verify(
        "00_docs/plan/DIRECTOR_BLOCK_C_GO_2026-10-30.md", GO_SHA
    )

    closure = safe_path("05_reports/BLOCK_B_closure_addendum.md")
    hard(closure.is_file(), "Block B closure addendum missing")
    lines = closure.read_text(encoding="utf-8").splitlines()
    hard(
        bool(lines) and lines[-1].strip() == "DOCUMENTATION CLOSURE COMPLETE",
        "Block B documentation closure incomplete",
    )
    hashes["05_reports/BLOCK_B_closure_addendum.md"] = sha256(closure)

    registry = safe_path("RUN_REGISTRY.md")
    hard(registry.is_file(), "RUN_REGISTRY.md missing")
    registry_text = registry.read_text(encoding="utf-8")
    d9_sha = EXPECTED["06_prereg/PILOT_GATES_AMENDMENT_D9.md"]
    hard(
        any(
            d9_sha in registry_text[m.start():m.start() + 1600]
            for m in re.finditer(r"\bD-9\b", registry_text)
        ),
        "D-9 not verifiably recorded",
    )
    hashes["RUN_REGISTRY.md"] = sha256(registry)

    for relative in [
        "05_reports/BLOCK_A_closure_addendum.md",
        "04_runs/EAG_S06_eval_seed42/G2_report.md",
        "04_runs/EAG_S06_eval_seed42/provenance.json",
    ]:
        path = safe_path(relative)
        hard(path.is_file(), f"Missing gate evidence: {relative}")
        hashes[relative] = sha256(path)

    hard(not REPORT.exists(), "Block C report already exists")
    hard(not REPORT_PROVENANCE.exists(),
         "Block C report provenance already exists")
    return hashes


def verify_run(run_dir, required_outputs, expected_script):
    hard(run_dir.is_dir(), f"Missing run folder: {run_dir}")
    provenance_path = run_dir / "provenance.json"
    hard(provenance_path.is_file(), "Missing run provenance")

    provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )
    hard(provenance.get("status") == "COMPLETE",
         f"Incomplete run: {run_dir.name}")

    script = safe_path(expected_script)
    hard(script.is_file(), f"Missing script: {expected_script}")
    hard(
        provenance.get("script_sha256") == sha256(script),
        f"Script changed after run: {expected_script}",
    )

    outputs = provenance.get("output_sha256", {})
    for filename in required_outputs:
        path = run_dir / filename
        hard(path.is_file(), f"Missing output: {path}")
        hard(filename in outputs, f"Untracked output: {path}")
        hard(
            sha256(path) == outputs[filename],
            f"Output SHA256 mismatch: {path}",
        )

    # Check all other files that the run recorded as outputs.
    for filename, digest in outputs.items():
        path = run_dir / filename
        hard(
            path.is_file() and sha256(path) == digest,
            f"Recorded output mismatch: {path}",
        )

    return provenance


def validate_results(g3, g4, exploratory):
    hard(g3.get("analysis") == "CONFIRMATORY",
         "G3 result not confirmatory")
    hard(g4.get("analysis") == "CONFIRMATORY",
         "G4 result not confirmatory")
    hard(exploratory.get("label") == "EXPLORATORY",
         "Exploratory label missing")
    hard(
        exploratory.get("used_for_gate_decision") is False,
        "Exploratory results marked for gate decision",
    )
    hard(
        set(f"E{i}" for i in range(1, 7)).issubset(exploratory),
        "Missing exploratory E1–E6",
    )

    rows_a = g3["g3a"]["rows"]
    rows_b = g3["g3b"]["rows"]
    hard(len(rows_a) == 3, "G3(a') must contain three k tests")
    hard({int(r["k"]) for r in rows_a} == {6, 8, 10},
         "G3(a') k values mismatch")
    hard(len(rows_b) == 2, "G3(b) must contain two descriptors")
    hard({r["descriptor"] for r in rows_b} == {"A", "D"},
         "G3(b) descriptor mismatch")
    hard(
        next(r for r in rows_b if r["descriptor"] == "A")["term"]
        == "logA_z",
        "D-9 log(OED_A) not applied",
    )

    pass_a = sum(
        float(r["p_Holm"]) < 0.01 and float(r["range"]) >= 0.02
        for r in rows_a
    ) >= 2
    pass_b = any(
        float(r["p_Holm"]) < 0.01 and
        float(r["delta_r2_m"]) >= 0.05
        for r in rows_b
    )
    pass_g3 = bool(pass_a and pass_b)

    hard(bool(g3["g3a_pass"]) == pass_a, "G3(a') decision mismatch")
    hard(bool(g3["g3b_pass"]) == pass_b, "G3(b) decision mismatch")
    hard(bool(g3["g3_pass"]) == pass_g3, "Combined G3 mismatch")

    hard(g4.get("identity_pass") is True, "G4 identity not passed")
    hard(len(g4.get("identity", [])) == 9,
         "Missing G4 identity checks")
    hard(int(g4["n_phantoms"]) == 4, "G4 phantom count mismatch")
    hard(int(g4["n_rows"]) == 28, "G4 row count mismatch")

    threshold = float(g4["classical_full_mean"]) - 0.05
    hard(
        abs(threshold - float(g4["threshold"])) <= 1e-12,
        "G4 threshold mismatch",
    )
    pass_g4 = float(g4["b0_full_mean"]) >= threshold
    hard(bool(g4["g4_pass"]) == pass_g4, "G4 decision mismatch")

    return pass_a, pass_b, pass_g3, pass_g4


def gate_source_excerpts():
    sources = {
        "06_prereg/PILOT_GATES_V1.md": [
            ("G1", r"\bG1\b"),
            ("G2", r"\bG2\b"),
            ("G3", r"\bG3\b"),
            ("G4", r"\bG4\b"),
        ],
        "06_prereg/PILOT_GATES_AMENDMENT_D5.md": [
            ("G3(a')", r"G3\s*\(\s*a"),
        ],
        "06_prereg/PILOT_GATES_AMENDMENT_D9.md": [
            ("G3(b), D-9", r"log\s*\(\s*OED_A\s*\)|G3\s*\(\s*b"),
        ],
    }

    result = []
    for relative, patterns in sources.items():
        lines = safe_path(relative).read_text(
            encoding="utf-8"
        ).splitlines()
        for label, pattern in patterns:
            matches = [
                (i, line.strip())
                for i, line in enumerate(lines, 1)
                if re.search(pattern, line, re.IGNORECASE)
                and line.strip()
            ]
            if matches:
                result.append(f"**{label}**, `{relative}`:")
                for number, line in matches[:5]:
                    result.append(
                        f"> L{number}: {line.replace(chr(10), ' ')}"
                    )
            else:
                result.append(
                    f"**{label}**, `{relative}`: "
                    "NOT VERIFIED (matching source line not identified)."
                )
            result.append("")
    return "\n".join(result)


def fmt(value):
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if value is None:
        return "NOT REPORTED"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    return str(value)


def status(value):
    return "PASS" if bool(value) else "FAIL"


def md_table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    output = [
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(map(cell, row)) + " |")
    return "\n".join(output)


def determine_decision(g3_pass, g4_pass):
    if not g4_pass:
        return "STOP-DEBUG"
    if not g3_pass:
        return "PIVOT"
    return "GO"


def append_registry(g3_prov, g4_prov):
    path = safe_path("RUN_REGISTRY.md")
    text = path.read_text(encoding="utf-8")

    entries = [
        (
            "EAG_S07_G3",
            "04_runs/EAG_S07_G3/g3_result.json",
            g3_prov,
        ),
        (
            "EAG_S09_G4",
            "04_runs/EAG_S09_G4/g4_result.json",
            g4_prov,
        ),
    ]

    additions = []
    for run_id, relative, provenance in entries:
        if re.search(rf"\b{re.escape(run_id)}\b", text):
            continue
        digest = sha256(safe_path(relative))
        additions.append(
            f"- **{run_id}** | status: COMPLETE | "
            f"scope: Block C confirmatory | "
            f"evidence: `{relative}` | "
            f"SHA256: `{digest}` | "
            f"script SHA256: `{provenance['script_sha256']}`"
        )

    if additions:
        new_text = (
            text.rstrip() + "\n\n"
            + "## Block C execution entries (2026-10-30)\n\n"
            + "\n".join(additions) + "\n"
        )
        atomic_text(path, new_text)
    return sha256(path)


def append_number_trace():
    path = safe_path("NUMBER_TRACE.md")
    hard(path.is_file(), "Root NUMBER_TRACE.md missing")
    text = path.read_text(encoding="utf-8")

    marker = "<!-- BLOCK_C_NUMBER_TRACE_2026-10-30 -->"
    if marker in text:
        return sha256(path)

    items = [
        (
            "G3(a') Friedman tests, means, ranges, CI, Holm p",
            "04_runs/EAG_S07_G3/g3a.csv",
        ),
        (
            "G3(b) LRT, Holm p, delta R2, beta, SE, VIF",
            "04_runs/EAG_S07_G3/g3b.csv",
        ),
        (
            "G3 combined decisions",
            "04_runs/EAG_S07_G3/g3_result.json",
        ),
        (
            "Exploratory E1–E6",
            "04_runs/EAG_S07_G3/exploratory.json",
        ),
        (
            "G4 phantom × level scores",
            "04_runs/EAG_S09_G4/g4_scores.csv",
        ),
        (
            "G4 identity, full-data means, threshold, decision",
            "04_runs/EAG_S09_G4/g4_result.json",
        ),
        (
            "G2 seed-42 evidence",
            "04_runs/EAG_S06_eval_seed42/G2_report.md",
        ),
        (
            "Block B closure",
            "05_reports/BLOCK_B_closure_addendum.md",
        ),
    ]

    rows = []
    for metric, relative in items:
        p = safe_path(relative)
        hard(p.is_file(), f"Missing number-trace source: {relative}")
        rows.append([
            metric,
            f"`{relative}`",
            f"`{sha256(p)}`",
            "Pointer to source; exact values and definitions in file",
        ])

    section = (
        "\n\n" + marker + "\n"
        + "## Block C number trace (2026-10-30)\n\n"
        + md_table(
            ["Metric", "Source", "SHA256", "Trace method"], rows
        )
        + "\n"
    )
    atomic_text(path, text.rstrip() + section)
    return sha256(path)


def build_report(g3, g4, exploratory, g3_prov, g4_prov,
                 hashes, registry_sha, trace_sha, decisions):
    pass_a, pass_b, pass_g3, pass_g4 = decisions
    suggested = determine_decision(pass_g3, pass_g4)

    lines = [
        "# BLOCK C GO/NO-GO — EIT_EAG",
        "",
        f"Generated UTC: {utc_now()}",
        "",
        "**Decision authority:** suggested; Director decides.",
        "",
        "## 1. Preconditions and preregistration",
        "",
        "- Block B documentation closure: COMPLETE.",
        "- Block B closure source: "
        "`05_reports/BLOCK_B_closure_addendum.md`.",
        "- Block B closure SHA256: "
        f"`{hashes['05_reports/BLOCK_B_closure_addendum.md']}`.",
        "- D-9: `log(OED_A)` in G3(b), registered before G3.",
        "- D-9 amendment SHA256: "
        f"`{EXPECTED['06_prereg/PILOT_GATES_AMENDMENT_D9.md']}`.",
        "- D-4: seeds 43/44 cancelled; G2 is single-seed.",
        "- D-5: G3(a') uses the authorized single-seed amendment.",
        "- No V2, EvaluationData, or S08 recomputation.",
        "",
        "## 2. Confirmatory gate table",
        "",
    ]

    a_details = "; ".join(
        f"k={r['k']}: p_Holm={fmt(r['p_Holm'])}, "
        f"range={fmt(r['range'])}"
        for r in g3["g3a"]["rows"]
    )
    b_details = "; ".join(
        f"{r['descriptor']}: p_Holm={fmt(r['p_Holm'])}, "
        f"delta_R2m={fmt(r['delta_r2_m'])}"
        for r in g3["g3b"]["rows"]
    )

    gate_rows = [
        [
            "G1",
            "Block A approval",
            "Approved Block A",
            "PASS",
        ],
        [
            "G2",
            "Authorized single-seed gate (D-4)",
            "mean=0.840855966; rho=-0.487337873; seed=42",
            "PASS",
        ],
        [
            "G3(a')",
            "At least 2 of 3 k: Holm p < 0.01 "
            "and range >= 0.02",
            a_details,
            status(pass_a),
        ],
        [
            "G3(b)",
            "At least one OED descriptor: Holm p < 0.01 "
            "and delta R2m >= 0.05",
            b_details,
            status(pass_b),
        ],
        [
            "G3",
            "G3(a') AND G3(b)",
            f"{status(pass_a)} AND {status(pass_b)}",
            status(pass_g3),
        ],
        [
            "G4",
            "B0_full >= Classical_full - 0.05",
            f"B0={fmt(g4['b0_full_mean'])}; "
            f"classical={fmt(g4['classical_full_mean'])}; "
            f"threshold={fmt(g4['threshold'])}",
            status(pass_g4),
        ],
    ]
    lines += [
        md_table(
            ["Gate", "Preregistered rule", "Measured", "Status"],
            gate_rows,
        ),
        "",
        "G1 and G2 statuses are carried forward from the "
        "authorized Block A and S06 records. "
        "G2 does not represent a three-seed evaluation.",
        "",
        "### Frozen source excerpts",
        "",
        "The following excerpts are copied from the verified "
        "preregistration files with source line numbers. "
        "The gate table above summarizes the operational rules.",
        "",
        gate_source_excerpts(),
        "",
        "## 3. G3(a') Friedman and cluster-bootstrap results",
        "",
    ]

    a_rows = []
    for r in g3["g3a"]["rows"]:
        a_rows.append([
            r["k"],
            fmt(r["mean_C"]),
            fmt(r["mean_D"]),
            fmt(r["mean_P"]),
            fmt(r["mean_R"]),
            fmt(r["range"]),
            f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]",
            fmt(r["friedman_stat"]),
            fmt(r["p"]),
            fmt(r["p_Holm"]),
            status(r["pass_k"]),
        ])
    lines += [
        md_table(
            [
                "k", "C", "D", "P", "R", "Range",
                "95% bootstrap CI", "Friedman statistic",
                "p", "Holm p", "Result",
            ],
            a_rows,
        ),
        "",
        f"**G3(a') = {status(pass_a)}.**",
        "",
        "Bootstrap: 10,000 sample-cluster resamples; "
        "seed 20261024.",
        "",
        "## 4. G3(b) mixed-effects models",
        "",
    ]

    b_rows = []
    for r in g3["g3b"]["rows"]:
        b_rows.append([
            r["descriptor"],
            r["term"],
            fmt(r["lr"]),
            fmt(r["p"]),
            fmt(r["p_Holm"]),
            fmt(r["r2_baseline"]),
            fmt(r["r2_extended"]),
            fmt(r["delta_r2_m"]),
            fmt(r["beta_descriptor"]),
            fmt(r["se_descriptor"]),
            fmt(r["beta_N_valid_z"]),
            fmt(r["se_N_valid_z"]),
            r["optimizer"],
            status(r["pass_descriptor"]),
        ])
    lines += [
        md_table(
            [
                "Descriptor", "Term", "LRT chi2", "p",
                "Holm p", "R2m baseline", "R2m extended",
                "Delta R2m", "Beta OED", "SE OED",
                "Beta N_valid", "SE N_valid",
                "Optimizer", "Result",
            ],
            b_rows,
        ),
        "",
        "VIF values and optimizer attempts:",
        "",
    ]

    for r in g3["g3b"]["rows"]:
        lines.append(f"**Descriptor {r['descriptor']}**")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(
            clean({
                "vif": r["vif"],
                "optimizer_attempts": r["optimizer_attempts"],
                "baseline_optimizer": r["baseline_optimizer"],
            }),
            indent=2, ensure_ascii=False,
        ))
        lines.append("```")
        lines.append("")

    lines += [
        f"**G3(b) = {status(pass_b)}.**",
        "",
        f"**Combined G3 = {status(pass_g3)}.**",
        "",
        "## 5. G4: KTC training phantoms",
        "",
        f"- Identity checks: {len(g4['identity'])}/9 PASS, "
        "tolerance 1e-9.",
        f"- B0 full-data mean: {fmt(g4['b0_full_mean'])}.",
        f"- Classical full-data mean: "
        f"{fmt(g4['classical_full_mean'])}.",
        f"- G4 threshold: {fmt(g4['threshold'])}.",
        f"- G4: **{status(pass_g4)}**.",
        "- Four phantoms; descriptive comparison only; "
        "no p-values.",
        "",
    ]

    g4_rows = []
    for row in g4["scores"]:
        g4_rows.append([
            row["phantom"],
            row["level"],
            row["N_valid"],
            fmt(row["b0_score"]),
            fmt(row["classical_score"]),
            fmt(row["difference_b0_minus_classical"]),
        ])
    lines += [
        md_table(
            [
                "Phantom", "Level", "N_valid",
                "B0 score", "Classical score", "B0 - classical",
            ],
            g4_rows,
        ),
        "",
        "## 6. Suggested decision",
        "",
        f"**{suggested}**",
        "",
        "**Status: suggested; Director decides.**",
        "",
        "Decision mapping: GO if G3 and G4 PASS; "
        "PIVOT if G3 FAIL while G4 PASS; "
        "STOP-DEBUG if G4 FAIL.",
        "",
        "No exploratory result contributes to this decision.",
        "",
        "## 7. EXPLORATORY (not used for the decision)",
        "",
        "**All E1–E6 results are EXPLORATORY.**",
        "",
    ]

    e1 = exploratory["E1"]
    lines += [
        "### E1: Exclude M121",
        "",
        f"- G3(a') sensitivity result: "
        f"{status(e1['g3a']['pass'])}.",
        f"- G3(b) sensitivity result: "
        f"{status(e1['g3b']['pass'])}.",
        "- Source: `04_runs/EAG_S07_G3/exploratory.json` "
        "and `exploratory_e1_*.csv`.",
        "",
    ]

    for name, title in [
        ("E2", "Raw OED_A sensitivity"),
        ("E3", "N_inj and hub-loss adjustment"),
        ("E4", "Classical-score mixed models"),
    ]:
        e = exploratory[name]
        lines += [
            f"### {name}: {title}",
            "",
            f"- Sensitivity gate-like result: "
            f"{status(e['g3b']['pass'])}, EXPLORATORY ONLY.",
            "",
        ]
        for r in e["g3b"]["rows"]:
            lines.append(
                f"- {r['descriptor']}: "
                f"Holm p={fmt(r['p_Holm'])}, "
                f"delta R2m={fmt(r['delta_r2_m'])}, "
                f"beta={fmt(r['beta_descriptor'])}, "
                f"SE={fmt(r['se_descriptor'])}."
            )
        lines.append("")

    e5 = exploratory["E5"]
    e6 = exploratory["E6"]["M121"]
    lines += [
        "### E5: Paired B0 versus classical",
        "",
        f"- Number of (k, family) groups: "
        f"{len(e5['paired_groups'])}.",
        "- Comparison uses the same 200 sample IDs.",
        "- Cluster bootstrap: 10,000 resamples, seed 20261025.",
        "- Complete per-group means and CIs: "
        "`04_runs/EAG_S07_G3/exploratory_e5_paired.csv`.",
        "",
        "### E6: M121 KTC score floor",
        "",
        f"- n={e6['n']}.",
        f"- Mean={fmt(e6['mean'])}.",
        f"- Median={fmt(e6['median'])}.",
        f"- Minimum={fmt(e6['min'])}.",
        f"- Maximum={fmt(e6['max'])}.",
        "",
        "These exploratory results do not alter G3, G4, "
        "or the suggested decision.",
        "",
        "## 8. Figures",
        "",
    ]

    figures = [
        "04_runs/EAG_S07_G3/fig_score_vs_k_by_family.png",
        "04_runs/EAG_S07_G3/fig_score_vs_Nvalid.png",
        "04_runs/EAG_S07_G3/fig_partial_logOEDA.png",
        "04_runs/EAG_S09_G4/fig_g4.png",
    ]
    for relative in figures:
        lines.append(f"- `{relative}`; SHA256 `{sha256(safe_path(relative))}`.")
    lines += [
        "",
        "Figures were generated as PNG at 300 dpi.",
        "",
        "## 9. Provenance and execution integrity",
        "",
    ]

    provenance_rows = []
    for relative in [
        "03_scripts/07_h2_analysis.py",
        "03_scripts/09_g4_real_sanity.py",
        "03_scripts/10_block_c_report.py",
        "04_runs/EAG_S07_G3/g3_result.json",
        "04_runs/EAG_S07_G3/g3a.csv",
        "04_runs/EAG_S07_G3/g3b.csv",
        "04_runs/EAG_S07_G3/exploratory.json",
        "04_runs/EAG_S07_G3/provenance.json",
        "04_runs/EAG_S09_G4/g4_result.json",
        "04_runs/EAG_S09_G4/g4_scores.csv",
        "04_runs/EAG_S09_G4/provenance.json",
        "05_reports/BLOCK_B_closure_addendum.md",
    ]:
        provenance_rows.append([
            f"`{relative}`",
            f"`{sha256(safe_path(relative))}`",
        ])

    lines += [
        md_table(["File", "SHA256"], provenance_rows),
        "",
        f"- G3 wall time: {fmt(g3_prov['wall_seconds'])} s.",
        f"- G4 wall time: {fmt(g4_prov['wall_seconds'])} s.",
        f"- RUN_REGISTRY SHA256: `{registry_sha}`.",
        f"- NUMBER_TRACE SHA256: `{trace_sha}`.",
        "",
        "### Deviations and recovery",
        "",
        "- D-4: single-seed scope; seeds 43/44 cancelled.",
        "- D-5: single-seed G3(a') amendment.",
        "- D-9: log(OED_A) confirmatory G3(b) scale.",
        "- Mixed-model optimizer attempts and fallbacks "
        "are recorded in G3 provenance outputs and "
        "`g3b_models.txt`.",
        "- G3/G4 statistical FAIL is not an execution HARD_STOP.",
        "- No S08 rerun was requested or performed by these scripts.",
        "",
        "## 10. Evidence limitations",
        "",
        "- The four real phantoms are training phantoms only.",
        "- G4 has n=4 and no confirmatory p-value.",
        "- G2 is a single-seed gate under D-4.",
        "- No direct B0/classical comparison across unequal "
        "simulation populations was used for the decision.",
        "- This report provides a suggested decision; "
        "final approval remains with the Director.",
        "",
        f"**FINAL SUGGESTED DECISION: {suggested}**",
        "",
    ]
    return "\n".join(lines), suggested


def main():
    start_utc = utc_now()
    clock = time.perf_counter()
    input_hashes = preflight()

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

    g3_prov = verify_run(
        G3_DIR, g3_required, "03_scripts/07_h2_analysis.py"
    )
    g4_prov = verify_run(
        G4_DIR, g4_required, "03_scripts/09_g4_real_sanity.py"
    )

    g3 = load_json("04_runs/EAG_S07_G3/g3_result.json")
    g4 = load_json("04_runs/EAG_S09_G4/g4_result.json")
    exploratory = load_json(
        "04_runs/EAG_S07_G3/exploratory.json"
    )
    decisions = validate_results(g3, g4, exploratory)

    # Append-only documentation updates; do not edit frozen artifacts.
    registry_sha = append_registry(g3_prov, g4_prov)
    trace_sha = append_number_trace()

    input_hashes["RUN_REGISTRY.md"] = registry_sha
    input_hashes["NUMBER_TRACE.md"] = trace_sha

    report_text, suggested = build_report(
        g3, g4, exploratory, g3_prov, g4_prov,
        input_hashes, registry_sha, trace_sha, decisions
    )
    atomic_text(REPORT, report_text)

    report_sha = sha256(REPORT)
    write_json(REPORT_PROVENANCE, {
        "status": "COMPLETE",
        "script": "03_scripts/10_block_c_report.py",
        "script_sha256": sha256(__file__),
        "input_sha256": input_hashes,
        "g3_provenance_sha256": sha256(
            G3_DIR / "provenance.json"
        ),
        "g4_provenance_sha256": sha256(
            G4_DIR / "provenance.json"
        ),
        "report_sha256": report_sha,
        "suggested_decision": suggested,
        "g3_pass": decisions[2],
        "g4_pass": decisions[3],
        "start_utc": start_utc,
        "end_utc": utc_now(),
        "wall_seconds": time.perf_counter() - clock,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    })

    print(f"C3_G3_PASS={decisions[2]}", flush=True)
    print(f"C3_G4_PASS={decisions[3]}", flush=True)
    print(f"C3_SUGGESTED_DECISION={suggested}", flush=True)
    print(f"C3_REPORT_SHA256={report_sha}", flush=True)
    print(f"C3_REPORT_PROVENANCE_SHA256={sha256(REPORT_PROVENANCE)}")
    print("BLOCK_C_COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if str(exc).startswith("HARD_STOP:"):
            raise
        raise RuntimeError(
            f"HARD_STOP: {type(exc).__name__}: {exc}"
        ) from exc
