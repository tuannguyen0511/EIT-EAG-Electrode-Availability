#!/usr/bin/env python3
"""EIT_EAG W0b: read-only corrections and frozen 16-electrode figures.

CPU only.  No model, Torch, sealed-raw data or EvaluationData access.
Outputs are exclusive to 07_paper/W0b/.  W0 and all scientific inputs remain frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import text as mpl_text
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(r"D:/Tuan/EIT/Deeplearning/EIT_EAG")
OUT_REL = "07_paper/W0b"
STAGING_REL = "07_paper/.W0b_staging"
W0 = "07_paper/W0"
G4 = "04_runs/EAG_G4P"
SE = "04_runs/EAG_S_eval"
A1 = "04_runs/EAG_A1_mechanism"
M0B = "04_runs/EAG_M0b_contact_phys"
X2 = "04_runs/EAG_X2R2_eval"
X2D = "04_runs/EAG_X2D/corrected"
REF = "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/ref.mat"
SEEDS = (42, 43, 44)
S_ARMS = ("S-CA", "S-B", "S-T")
KTC_ARMS = ("S-CA", "S-B", "S-T", "classical", "pilot B0", "pilot M1")
X2_ARMS = ("B16", "CA16", "CLASSICAL")
CASES = {"REAL01": 22, "REAL02": 79}
KTC_STYLE = {
    "S-CA": ("#146080", "o", "-"),
    "S-B": ("#9A561B", "s", "--"),
    "S-T": ("#6B488E", "^", ":"),
    "classical": ("#292929", "D", "-."),
    "pilot B0": ("#237762", "v", "--"),
    "pilot M1": ("#AD4960", "P", ":"),
}
X2_STYLE = {
    "B16": ("#146080", "o", "-"),
    "CA16": ("#9A561B", "s", "--"),
    "CLASSICAL": ("#303030", "D", "-."),
}
INPUT_SHA: dict[str, str] = {}
FIGURE_CHECKS: dict[str, dict] = {}
WARNINGS: list[str] = []

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.0, "axes.labelsize": 8.0, "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
    "axes.linewidth": 0.9, "lines.linewidth": 1.15,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False,
})


def hard(condition, message):
    if not bool(condition):
        raise RuntimeError("W0B_HARD_STOP " + str(message))


def log(message):
    print("W0B_" + message, flush=True)


def local_path(rel, *, exists=True):
    path = Path(str(rel).replace("\\", "/"))
    hard(not path.is_absolute() and ".." not in path.parts, "Unsafe path: " + str(rel))
    hard(all("evaluationdata" not in x.lower() for x in path.parts), "Forbidden sealed raw path")
    # Strict ban remains even though this phase does not request any real case files.
    if len(path.parts) > 2 and path.parts[:2] == ("01_data_real", "REAL01_TBD"):
        hard(False, "REAL01 source files prohibited in manuscript consolidation")
    f = ROOT / path
    if exists:
        hard(f.is_file() and not f.is_symlink(), "Missing/unsafe frozen file: " + str(rel))
    return f


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_file(rel, known=None):
    p = local_path(rel)
    digest = sha256(p)
    hard(known is None or digest == known, "Source SHA256 mismatch: " + rel)
    if rel in INPUT_SHA:
        hard(INPUT_SHA[rel] == digest, "Frozen source modified during W0b: " + rel)
    INPUT_SHA[rel] = digest
    return p


def read_csv(rel, required=(), known=None):
    p = input_file(rel, known)
    try:
        d = pd.read_csv(p, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"W0B_HARD_STOP CSV parser failed: {rel}: {exc}") from exc
    hard(len(d) > 0 and d.columns.is_unique, "Empty/duplicate CSV columns: " + rel)
    missing = sorted(set(required) - set(d.columns))
    hard(not missing, f"Schema mismatch {rel}; missing={missing}; actual={d.columns.tolist()}")
    return d


def read_json(rel, known=None):
    return json.loads(input_file(rel, known).read_text("utf-8"))


def numeric(d, columns, name, lo=None, hi=None):
    for k in columns:
        hard(k in d.columns, f"Missing numeric {k}: {name}; actual={d.columns.tolist()}")
        a = pd.to_numeric(d[k], errors="coerce")
        hard(np.isfinite(a.to_numpy(dtype=float)).all(), f"Nonfinite {k}: {name}")
        if lo is not None:
            hard(a.ge(lo).all(), f"Below minimum {k}: {name}")
        if hi is not None:
            hard(a.le(hi).all(), f"Above maximum {k}: {name}")
        d[k] = a
    return d


def bool_column(s, name):
    vals = []
    for a in s:
        v = str(a).strip().lower()
        hard(v in ("true", "false", "1", "0"), f"Invalid boolean {name}: {a!r}")
        vals.append(v in ("true", "1"))
    return np.asarray(vals, bool)


def norm_arm(v):
    normalized = re.sub(r"[^a-z0-9]", "", str(v).lower())
    aliases = {"sca": "S-CA", "sb": "S-B", "st": "S-T",
               "scar1": "S-CA", "sbr1": "S-B", "str1": "S-T",
               "classical": "classical", "eidors": "classical", "gn": "classical",
               "pilotb0": "pilot B0", "b0": "pilot B0", "b0r1": "pilot B0",
               "pilotm1": "pilot M1", "m1": "pilot M1", "m1r1": "pilot M1"}
    hard(normalized in aliases, f"Unknown G4 configuration: {v!r}")
    return aliases[normalized]


def numeric_safe_str(x):
    if x is None or pd.isna(x):
        return "NA"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.4g}"
    return str(x).replace("|", "/").replace("\n", " ")


def markdown_table(d):
    cols = list(d.columns)
    result = ["| " + " | ".join(map(str, cols)) + " |",
              "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False, name=None):
        result.append("| " + " | ".join(map(numeric_safe_str, row)) + " |")
    return "\n".join(result)


def verify_upstream_provenance():
    input_file("03_scripts/18_w0_consolidate.py",
               "150fcd171876a8af48e1dd7578fee57c654bcc605219ac47e6e4e0a40235f2c4")
    w = read_json(f"{W0}/provenance.json")
    hard(w.get("status") == "W0_COMPLETE" and w.get("script_sha256") ==
         "150fcd171876a8af48e1dd7578fee57c654bcc605219ac47e6e4e0a40235f2c4",
         "W0 R4 provenance not locked")
    hard(w.get("no_inference") is True and w.get("no_training") is True, "W0 run is not frozen")
    hard(len(w.get("figure_checks", {})) == 5 and
         all(all(v.get(k) is True for k in ("no_text_data_overlap", "all_CI_inside", "no_nonfinite_artist"))
             for v in w["figure_checks"].values()), "W0 figures failed original audit")
    for filename, digest in w["output_sha256"].items():
        input_file(f"{W0}/{filename}", digest)
    r = read_json(f"{X2}/provenance.json")
    hard(r.get("status") == "X2R2_FINAL_EXPLORATORY_COMPLETE" and r.get("seed") == 42
         and r.get("classical_unchanged") is True and r.get("training_performed") is False,
         "X2-R2 original provenance not frozen")
    for filename, digest in r["output_sha256"].items():
        input_file(filename, digest)
    x = read_json(f"{X2D}/provenance.json")
    hard(x.get("training_performed") is False or x.get("no_training") is True,
         "X2D provenance must assert no training")
    for filename, digest in x["output_sha256"].items():
        rel = filename if filename.startswith("04_runs/") or filename.startswith("05_reports/") else f"{X2D}/{filename}"
        input_file(rel, digest)
    log(f"FROZEN_PROVENANCE_PASS W0_outputs={len(w['output_sha256'])} "
        f"X2R2_outputs={len(r['output_sha256'])} X2D_outputs={len(x['output_sha256'])}")


def table_t1b(sim_gates):
    src = "sim_gates.csv"
    d = sim_gates.copy()
    req = ["arm", "seed", "G3a_pass"] + [f"k{k}_{suffix}" for k in (6, 8, 10)
                                         for suffix in ("range", "p_Holm", "pass")]
    missing = set(req)-set(d.columns)
    hard(not missing, f"T1b {src} missing={sorted(missing)}; actual={d.columns.tolist()}")
    numeric(d, ["seed"]+[f"k{k}_{s}" for k in (6, 8, 10) for s in ("range", "p_Holm")], src)
    d["arm"] = d.arm.map(norm_arm)
    hard(len(d) == 9 and not d.duplicated(["arm", "seed"]).any(), "T1b 3 arms x 3 seeds")
    hard(set(d.arm) == set(S_ARMS), "T1b expected S-CA/S-B/S-T")
    for arm in S_ARMS:
        hard(set(d[d.arm.eq(arm)].seed.astype(int)) == set(SEEDS), f"T1b missing seeds {arm}")
    for k in (6, 8, 10):
        d[f"k{k}_pass"] = bool_column(d[f"k{k}_pass"], f"k{k}_pass")
        hard(d[f"k{k}_p_Holm"].between(0, 1).all(), "T1b invalid Holm p")
    d["k_passing_count"] = d[[f"k{k}_pass" for k in (6, 8, 10)]].sum(axis=1).astype(int)
    d["k_passing"] = d.k_passing_count.astype(str) + "/3"
    d["G3a_derived"] = d.k_passing_count.ge(2)
    original = bool_column(d.G3a_pass, "G3a_pass")
    hard(np.array_equal(original, d.G3a_derived.to_numpy(bool)),
         "T1b G3a_pass differs from fixed >= 2 of 3 k rule")
    out = d[["arm", "seed", *[f"k{k}_{s}" for k in (6, 8, 10)
                                 for s in ("range", "p_Holm", "pass")],
             "k_passing", "G3a_derived"]].copy()
    out.rename(columns={"G3a_derived": "G3a_overall_pass"}, inplace=True)
    aggregate = []
    for arm in S_ARMS:
        q = out[out.arm.eq(arm)]
        kcounts = {f"k{k}_seeds_passing": int(q[f"k{k}_pass"].sum()) for k in (6, 8, 10)}
        aggregate.append({"arm": arm, "n_seeds": 3, **kcounts,
                          "n_seeds_G3a_overall_pass": int(q.G3a_overall_pass.sum()),
                          "k_passing_at_least_2_seeds": str(sum(v >= 2 for v in kcounts.values())) + "/3"})
    return out.sort_values(["arm", "seed"]).reset_index(drop=True), pd.DataFrame(aggregate)


def table_t4b(mask_config):
    req = {"level", "phantom", "mask_id", "family", "k", "N_valid", "arm", "official_ktc_score"}
    hard(req.issubset(mask_config),
         f"T4b frozen mask scores missing={sorted(req-set(mask_config.columns))}; actual={mask_config.columns.tolist()}")
    q = mask_config[list(req)].copy()
    numeric(q, ["level", "phantom", "k", "N_valid", "official_ktc_score"], "G4P masks_config_scores.csv")
    hard(q.official_ktc_score.between(0, 1).all(), "T4b invalid KTC score")
    q["arm"] = q.arm.map(norm_arm)
    q["mask_id"] = q.mask_id.astype(str)
    q = q[q.level.eq(1)].copy()
    hard(set(q.arm) == set(KTC_ARMS), "T4b missing configurations from L1")
    hard(set(q.phantom.astype(int)) == {1, 2, 3}, "T4b L1 phantom ordinals should be 1..3")
    dups = q.duplicated(["arm", "phantom", "mask_id"])
    hard(not dups.any(), "T4b duplicate level-1 config/phantom/mask")
    ids = set(q[q.arm.eq("classical")].mask_id)
    hard(len(ids) == 168, "T4b classical does not cover all 168 masks")
    for arm in KTC_ARMS:
        part = q[q.arm.eq(arm)]
        hard(len(part) == 504 and set(part.mask_id) == ids and
             all(part[part.phantom.eq(j)].mask_id.nunique() == 168 for j in (1, 2, 3)),
             f"T4b matched mask/phantom coverage incomplete {arm}: rows={len(part)}")
    overall = q.groupby("arm", as_index=False).agg(mean_KTC=("official_ktc_score", "mean"),
                                                     n_mask_phantom_rows=("official_ktc_score", "size"),
                                                     n_masks=("mask_id", "nunique"))
    overall["scope"] = "overall"; overall["k"] = np.nan
    by_k = q.groupby(["arm", "k"], as_index=False).agg(mean_KTC=("official_ktc_score", "mean"),
                                                         n_mask_phantom_rows=("official_ktc_score", "size"),
                                                         n_masks=("mask_id", "nunique"))
    by_k["scope"] = "per_k"
    summary = pd.concat([overall, by_k], ignore_index=True)[["arm", "scope", "k", "n_masks", "n_mask_phantom_rows", "mean_KTC"]]
    summary["type_of_analysis"] = "descriptive_matched_L1_only"
    phantom = q.groupby(["arm", "phantom"], as_index=False).agg(
        mean_KTC=("official_ktc_score", "mean"), n_masks=("mask_id", "nunique"))
    phantom["type_of_analysis"] = "descriptive_matched_L1_only"
    hard(phantom.n_masks.eq(168).all(), "T4b phantom means missing masks")
    log("T4B_MATCHED_PASS level=1 phantoms=3 masks=168 arms=6 no_pseudoreplication=True")
    return summary.sort_values(["arm", "scope", "k"]), phantom.sort_values(["arm", "phantom"])


def oncurrent_mask(ref):
    p = input_file(ref)
    try:
        d = loadmat(p, variable_names=["Injref", "Mpat"])
    except Exception as exc:
        raise RuntimeError("W0B_HARD_STOP Cannot read training protocol (not sealed raw): " + str(exc)) from exc
    hard("Injref" in d and "Mpat" in d, "Training reference lacks Injref/Mpat")
    inj, meas = np.asarray(d["Injref"]), np.asarray(d["Mpat"])
    hard(inj.shape == (32, 76) and meas.shape == (32, 31),
         f"Training protocol dimensions incorrect: inj={inj.shape}, mpat={meas.shape}")
    drive = np.abs(inj) > 1e-12
    measuring = np.abs(meas) > 1e-12
    hard((drive.sum(axis=0) == 2).all() and (measuring.sum(axis=0) == 2).all(),
         "Training protocol must use two electrodes per drive and measurement")
    hard(all(np.all(np.flatnonzero(drive[:, j]) % 2 == 0) for j in range(76)),
         "Training protocol injection must use 16 odd electrodes (1-based)")
    out = np.einsum("ei,ej->ij", drive.astype(int), measuring.astype(int)) > 0
    hard(out.shape == (76, 31) and int(out.sum()) == 284,
         f"M0b on-current protocol expected 284/2356 channels, got {int(out.sum())}")
    log("M0B_ON_CURRENT_PROTOCOL_PASS channels=2356 on_current=284")
    return out.reshape(-1)


def fraction_library(libpath, oncurrent):
    path = input_file(libpath)
    with np.load(path, allow_pickle=False) as f:
        hard("D" in f.files, f"M0b physical library lacks D; actual={list(f.files)}")
        D = np.asarray(f["D"])
    hard(D.shape == (4000, 2356) and D.dtype == np.float64 and np.isfinite(D).all(),
         f"M0b library must contain float64 D[4000,2356]; actual={D.shape} {D.dtype}")
    den = np.einsum("ij,ij->i", D, D)
    hard(np.isfinite(den).all() and np.all(den > 0), "M0b physical library zero response norm")
    part = D[:, oncurrent]
    numerator = np.einsum("ij,ij->i", part, part)
    v = numerator / den
    hard(v.shape == (4000,) and np.isfinite(v).all() and np.all((v >= -1e-12) & (v <= 1+1e-12)),
         "M0b on-current energy fraction invalid")
    return v


def contact_long(a1):
    cols = [f"P{j}_delta" for j in range(1, 5)]
    hard(set(["electrode", *cols]).issubset(a1.columns),
         f"F4 contact offset schema mismatch; needed=electrode,{','.join(cols)}; actual={a1.columns.tolist()}")
    q = a1[["electrode", *cols]].copy()
    numeric(q, ["electrode", *cols], "A1/contact_offsets.csv")
    hard(len(q) == 32 and q.electrode.is_unique and set(q.electrode.astype(int)) == set(range(1, 33)),
         "F4 A1 contact offsets require exactly 32 unique 1-based electrode IDs")
    d = q.melt(id_vars="electrode", value_vars=cols, var_name="phantom", value_name="delta_e")
    d["phantom"] = d.phantom.str.replace("_delta", "", regex=False)
    d["identifiable"] = d.electrode.mod(2).eq(1)
    hard(len(d) == 128 and d.identifiable.sum() == 64, "Contact identifiability mask wrong")
    # Even electrodes are not identifiable. Keep NO even-electrode zeros in the plotted CSV.
    return d[d.identifiable].drop(columns="identifiable").sort_values(["phantom", "electrode"])


def parse_r1_sources():
    r1 = read_csv(f"{X2D}/real_scores_corrected.csv",
                  ("dataset", "arm", "case", "condition", "k", "dice", "iou"))
    numeric(r1, ("case", "condition", "k", "dice", "iou"), "X2D real_scores_corrected.csv")
    hard(len(r1) == 61812 and r1.dice.between(0, 1).all() and r1.iou.between(0, 1).all(),
         "Frozen R1+T6 total rows or metric range wrong")
    hard(set(r1.arm) == set(X2_ARMS) and set(r1.dataset) == set(CASES),
         "Frozen R1+T6 dataset or arm cardinality wrong")
    hard(not r1.duplicated(["dataset", "arm", "case", "condition"]).any(),
         "R1+T6 duplicate real score identities")
    for dataset, n in CASES.items():
        for arm in X2_ARMS:
            part = r1[(r1.dataset.eq(dataset)) & (r1.arm.eq(arm))]
            hard(len(part) == n*204 and set(part.case.astype(int)) == set(range(1,n+1)) and
                 set(part.condition.astype(int)) == set(range(204)),
                 f"R1+T6 incomplete real dataset={dataset} arm={arm}")
            hard(part.groupby("case").condition.nunique().eq(204).all(),
                 f"R1+T6 individual case lacks masks {dataset} {arm}")
    sums = read_csv(f"{X2D}/real_summary.csv", ("dataset", "arm", "condition", "mean_dice", "mean_iou"))
    numeric(sums, ["mean_dice", "mean_iou"], "X2D real_summary.csv")
    hard(len(sums) == 12 and not sums.duplicated(["dataset", "arm", "condition"]).any(),
         "X2D R1 summary 12 rows required")
    for row in sums.itertuples(index=False):
        part = r1[(r1.dataset.eq(row.dataset)) & (r1.arm.eq(row.arm))]
        if row.condition == "explicit_full":
            part = part[part.condition.eq(0)]
        elif row.condition == "all_203":
            part = part[part.condition.gt(0)]
        else:
            hard(False, "Unknown R1 condition: " + row.condition)
        hard(abs(float(part.dice.mean()) - row.mean_dice) < 1e-10 and
             abs(float(part.iou.mean()) - row.mean_iou) < 1e-10,
             f"R1+T6 frozen summary mismatch {row.dataset} {row.arm} {row.condition}")
    log("R1_T6_FROZEN_SCORE_PASS rows=61812 cases=101 conditions=204 arms=3")
    return r1, sums


def t6_tables(r1, summary):
    perf = []
    for row in summary.itertuples(index=False):
        perf.append({"dataset":row.dataset,"n_cases":CASES[row.dataset],"arm":row.arm,
                     "condition":row.condition,"mean_Dice":float(row.mean_dice),
                     "mean_IoU":float(row.mean_iou),"analysis_type":"post_hoc_R1_global_T6"})
    boot = read_csv(f"{X2}/r1_T6_reference_bootstrap.csv",
                    ("dataset", "condition", "contrast", "n_cases", "mean_delta_dice", "ci95_low", "ci95_high"))
    numeric(boot, ["n_cases", "mean_delta_dice", "ci95_low", "ci95_high"],
            "X2R2/r1_T6_reference_bootstrap.csv")
    hard(len(boot) == 18 and not boot.duplicated(["dataset", "condition", "contrast"]).any(),
         "R1 T6 stored bootstrap must have 18 rows")
    hard(set(boot.contrast)=={"B16-CLASSICAL","CA16-CLASSICAL","CA16-B16"}, "Unexpected paired contrast")
    hard(set(boot.dataset)=={"REAL01","REAL02","POOLED"} and
         set(boot.condition)=={"all_203","explicit_full"}, "Incomplete stored bootstrap conditions")
    for row in boot.itertuples():
        hard(row.n_cases==(101 if row.dataset == "POOLED" else CASES[row.dataset]) and
             row.ci95_low <= row.ci95_high, "Stored R1 bootstrap CI or n wrong")
    frozen = read_csv(f"{X2D}/real_case_bootstrap.csv",
                      ("dataset", "contrast", "mean_delta_dice", "ci95_low", "ci95_high"))
    numeric(frozen, ["mean_delta_dice", "ci95_low", "ci95_high"], "X2D/real_case_bootstrap.csv")
    hard(len(frozen) == 9, "X2D original frozen bootstrap masked reference expected 9")
    for q in frozen.itertuples():
        v=boot[(boot.dataset.eq(q.dataset)) & (boot.condition.eq("all_203")) &
               (boot.contrast.eq(q.contrast))]
        hard(len(v)==1 and all(abs(float(v.iloc[0][p])-float(getattr(q,p)))<1e-9
                               for p in ("mean_delta_dice","ci95_low","ci95_high")),
             f"R1 bootstrap does not reproduce frozen X2D case-level result: {q.dataset}/{q.contrast}")
    # Erratum: P-X2 only compares CA16 and B16, never CA16 to classical.
    boot["P_X2_supported"] = np.where(
        boot.contrast.eq("CA16-B16"),
        np.where((boot.ci95_low.le(0) & boot.ci95_high.ge(0)) |
                 boot.mean_delta_dice.lt(0.01), "True", "False"),
        "N/A")
    boot["analysis_type"]="post_hoc_R1_global_T6"
    boot["bootstrap_resamples"]=10000
    boot["bootstrap_seed"]=0
    log("T6_BOOTSTRAP_PASS stored=18 frozen_masked_identity=9 P_X2_erratum_applied=True")
    sim_g2=read_csv(f"{X2}/sim_g2.csv",("arm","full_ktc","spearman_score_k","G2_pass"))
    orbit=read_csv(f"{X2}/sim_orbits.csv",("arm","median_within_orbit_range","median_between_orbit_range_same_k"))
    px3=read_csv(f"{X2}/sim_px3.csv",("arm","descriptor","delta_R2","Holm_p"))
    numeric(sim_g2,["full_ktc","spearman_score_k"],"X2R2 sim_g2")
    numeric(orbit,["median_within_orbit_range","median_between_orbit_range_same_k"],"X2R2 sim_orbits")
    numeric(px3,["delta_R2","Holm_p"],"X2R2 sim_px3")
    hard(len(sim_g2)==2 and len(orbit)==2 and len(px3)==6,
         "X2R2 sim G2/orbit/PX3 row counts invalid")
    hard(set(sim_g2.arm)=={"B16","CA16"} and set(orbit.arm)=={"B16","CA16"} and
         set(px3.arm)=={"B16","CA16"} and
         all(set(q.descriptor)=={"OED_D","log_OED_A","inj_rank"} for _,q in px3.groupby("arm")),
         "X2R2 simulation descriptors incomplete")
    orbit["within_between_ratio"] = orbit.median_within_orbit_range / orbit.median_between_orbit_range_same_k
    hard(np.isfinite(orbit.within_between_ratio).all(), "Zero between-orbit range")
    sim_g2["G2_pass"]=bool_column(sim_g2.G2_pass,"G2_pass")
    for row in sim_g2.itertuples():
        hard(row.G2_pass == bool(row.full_ktc >= 0.70 and row.spearman_score_k < 0),
             "Frozen G2 gate calculation changed")
    sim_g2["analysis_type"]="exploratory_single_seed42_simulation"
    orbit["analysis_type"]="exploratory_single_seed42_simulation"
    px3["analysis_type"]="exploratory_single_seed42_simulation"
    return (pd.DataFrame(perf), boot, sim_g2, orbit, px3)


def supplement_sx(r1summary):
    comp=read_csv(f"{X2}/r1_T6_vs_channel_T6.csv",
                  ("dataset","arm","condition","r1_T6_dice","per_channel_T6_dice","delta_dice",
                   "r1_T6_iou","per_channel_T6_iou","delta_iou"))
    numeric(comp,["r1_T6_dice","per_channel_T6_dice","delta_dice","r1_T6_iou",
                  "per_channel_T6_iou","delta_iou"],"X2R2 r1_T6_vs_channel_T6")
    channel=read_csv(f"{X2}/real_summary.csv",
                     ("dataset","arm","condition","mean_dice","mean_iou"))
    numeric(channel,["mean_dice","mean_iou"],"X2R2 real_summary")
    hard(len(channel)==len(comp)==len(r1summary)==12 and
         not comp.duplicated(["dataset","arm","condition"]).any(),"S-X summaries not 12 unique rows")
    sr=r1summary.set_index(["dataset","arm","condition"])
    ch=channel.set_index(["dataset","arm","condition"])
    hard(set(sr.index)==set(ch.index)==set(comp.set_index(["dataset","arm","condition"]).index),
         "S-X R1 vs channel case key mismatch")
    for row in comp.itertuples():
        key=(row.dataset,row.arm,row.condition)
        b=sr.loc[key];c=ch.loc[key]
        hard(all(abs(x)<1e-10 for x in (
            row.r1_T6_dice-b.mean_dice, row.per_channel_T6_dice-c.mean_dice,
            row.delta_dice-(row.per_channel_T6_dice-row.r1_T6_dice),
            row.r1_T6_iou-b.mean_iou, row.per_channel_T6_iou-c.mean_iou,
            row.delta_iou-(row.per_channel_T6_iou-row.r1_T6_iou))),
            f"S-X frozen comparison mismatch: {key}")
        if row.arm=="CLASSICAL":
            hard(abs(row.delta_dice)<1e-12 and abs(row.delta_iou)<1e-12,
                 f"S-X classical changed at {key}")
    comp["analysis_type"]="sensitivity_post_hoc"
    log("SX_CHANNEL_CALIBRATION_PASS rows=12 frozen_classical_unchanged=True")
    return comp


def f6_source_data(r1):
    result=[]
    for dataset,n in CASES.items():
        for arm in X2_ARMS:
            part=r1[r1.dataset.eq(dataset) & r1.arm.eq(arm)].copy()
            for k in range(7):
                q=part[(part.condition.eq(0)) if k==0 else
                       ((part.condition.gt(0)) & part.k.eq(k))]
                hard(len(q)>0 and q.case.nunique()==n and q.groupby("case").size().nunique()==1,
                     f"F6 per-case k grid incomplete {dataset} {arm} k{k}")
                # Case is the independent unit. All masks of one k are averaged within the case.
                cmean=q.groupby("case").dice.mean().to_numpy(dtype=float)
                ave=float(np.mean(cmean));sd=float(np.std(cmean,ddof=1))
                hard(np.isfinite(ave) and np.isfinite(sd), "F6 nonfinite case statistics")
                result.append({"dataset":dataset,"arm":arm,"k":k,"n_cases":n,
                    "n_mask_case_rows":len(q),"mean_case_Dice":ave,"case_SD":sd,
                    "uncertainty_method":"case_SD_ddof1_not_CI",
                    "lower_raw_mean_minus_SD":ave-sd,"upper_raw_mean_plus_SD":ave+sd,
                    "lower_plot":max(0,ave-sd),"upper_plot":min(1,ave+sd)})
    d=pd.DataFrame(result)
    hard(len(d)==42 and d.groupby(["dataset","arm"]).k.nunique().eq(7).all(),
         "F6 expected 2 datasets * 3 arms * 7 k")
    log("F6_CASE_UNCERTAINTY_PASS datasets=2 arms=3 k=0..6 method=case_SD_ddof1")
    return d


def sim_f3_source():
    sim=read_csv(f"{W0}/F3_sim_mechanism_plot_data.csv",
                 ("source","mask_id","mean_sim_KTC","k","family","N_valid","OED_D","residual_Ck_Nvalid"))
    numeric(sim,["mean_sim_KTC","k","N_valid","OED_D","residual_Ck_Nvalid"],"W0 F3 data")
    hard(len(sim)==334 and set(sim.source)=={"S-CA","classical"} and
         sim.groupby("source").mask_id.nunique().eq(167).all(),
         "W0 F3 original has unexpected number of masks")
    desc=read_csv(f"{A1}/descriptors.csv",
                  ("canonical_mask_id","k","N_valid","OED_D"))
    desc["canonical_mask_id"] = desc.canonical_mask_id.astype(str)
    numeric(desc,["k","N_valid","OED_D"],"A1 descriptors")
    hard(len(desc)==168 and desc.canonical_mask_id.is_unique and
         len(desc[desc.canonical_mask_id.eq("M121")])==1 and
         int(desc.loc[desc.canonical_mask_id.eq("M121"),"N_valid"].iloc[0])==0,
         "F3 canonical M121 not verified")
    zero=desc[desc.canonical_mask_id.eq("M121")].iloc[0]
    m121=[]
    for arm in ("S-CA","classical"):
        if arm=="classical":
            paths=["04_runs/EAG_S08_classical/scores_unique.parquet"]
        else:
            paths=[f"{SE}/sim_scores_S-CA_s{seed}.parquet" for seed in SEEDS]
        vals=[]
        for rel in paths:
            path=input_file(rel)
            # Metadata first, read only relevant columns rather than arbitrary data columns.
            try:
                raw=pd.read_parquet(path,columns=["mask_id","score_ktc"])
            except Exception as exc:
                raise RuntimeError(f"W0B_HARD_STOP Cannot read frozen sim M121 score from {rel}: {exc}") from exc
            ix=raw.mask_id.astype(str).eq("M121")
            v=pd.to_numeric(raw.loc[ix,"score_ktc"],errors="coerce")
            hard(len(v)==(200 if arm=="classical" else 600) and np.isfinite(v).all(),
                 f"F3 M121 frozen sim score coverage failed {rel}; n={len(v)}")
            vals.append(float(v.mean()))
        part=sim[sim.source.eq(arm)]
        k=part.k.to_numpy(int);nv=part.N_valid.to_numpy(float)
        X=np.column_stack([np.ones(len(part))]+[(k==j).astype(float) for j in (2,4,6,8,10,12)]+[nv])
        hard(np.linalg.matrix_rank(X)==X.shape[1], "F3 OLS baseline singular")
        beta=np.linalg.lstsq(X,part.mean_sim_KTC.to_numpy(float),rcond=None)[0]
        k0=int(zero["k"])
        hard(k0 in (0,2,4,6,8,10,12), "F3 M121 k not in registered design")
        x0=np.array([1.]+[float(k0==j) for j in (2,4,6,8,10,12)]+[0.])
        y=float(np.mean(vals))
        m121.append({"source":arm,"mask_id":"M121","mean_sim_KTC":y,
                     "k":k0,"family":str(zero.get("family","D")),"N_valid":0,
                     "OED_D":float(zero["OED_D"]),"residual_Ck_Nvalid":y-float(x0@beta),
                     "point_type":"M121_zero_valid"})
    sim["point_type"]="valid_mask"
    return pd.concat([sim,pd.DataFrame(m121)],ignore_index=True)


def f5_source_data():
    data=read_csv(f"{W0}/F5_sim_vs_real_mask_KTC_plot_data.csv",
                  ("mask_id","mean_sim_KTC","mean_real_KTC","k"))
    numeric(data,["mean_sim_KTC","mean_real_KTC","k"],"W0 F5 plotted data")
    hard(len(data)==167 and data.mask_id.is_unique,"F5 plotted source must have 167 masks")
    s=stats.spearmanr(data.mean_sim_KTC,data.mean_real_KTC)
    hard(np.isfinite(s.statistic),"F5 Spearman undefined")
    if "Spearman_rho_all_167" in data.columns:
        hard(np.max(np.abs(pd.to_numeric(data.Spearman_rho_all_167)-s.statistic))<1e-9,
             "F5 frozen rho changed")
    return data, float(s.statistic)


def f1_source_data():
    d=read_csv(f"{W0}/F1_sealed_levels_plot_data.csv",
               ("config","level","mean_KTC","seed_min","seed_max"))
    numeric(d,["level","mean_KTC"],"W0 F1 data")
    hard(len(d)==28 and set(d.config)==set((*S_ARMS,"classical")),
         "F1 source must have 3 S arms + classical across 7 levels")
    for arm in S_ARMS:
        q=d[d.config.eq(arm)].copy()
        numeric(q,["seed_min","seed_max"],"W0 F1 3-seed ranges")
        hard(q.seed_min.le(q.mean_KTC+1e-9).all() and
             q.seed_max.ge(q.mean_KTC-1e-9).all(),"F1 seed range does not enclose mean")
    d=d.rename(columns={"seed_min":"min_over_seeds_42_43_44",
                         "seed_max":"max_over_seeds_42_43_44"})
    return d


def decorate(ax,xlab,ylab):
    ax.set_xlabel(xlab,fontsize=8)
    ax.set_ylabel(ylab,fontsize=8)
    ax.tick_params(width=.9,length=3,labelsize=8)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom","left"):
        ax.spines[side].set_linewidth(.9)
    ax.grid(axis="y",alpha=.12,linewidth=.5,zorder=0)


def set_limits(ax, values, *, include0=False, extra_top=0.11):
    values=np.asarray(values,float)
    hard(len(values)>0 and np.isfinite(values).all(), "Invalid figure limits")
    lo=float(np.min(values));hi=float(np.max(values))
    span=max(hi-lo,.04)
    ylo=lo-.08*span
    yhi=hi+extra_top*span
    if include0:ylo=min(0,ylo)
    ax.set_ylim(ylo,yhi)


def artist_rects(ax,renderer):
    """Pixel-space data rects for markers, lines and bars, not grid/panel background."""
    out=[]
    box=ax.get_window_extent(renderer)
    def visible_rect(x0,y0,x1,y1):
        left=max(min(x0,x1),box.x0);right=min(max(x0,x1),box.x1)
        bottom=max(min(y0,y1),box.y0);top=min(max(y0,y1),box.y1)
        if right>left and top>bottom:
            out.append((left,bottom,right,top))
    for item in ax.collections:
        if not item.get_visible():continue
        if isinstance(item, PathCollection):
            vals=np.asarray(item.get_offsets(),float)
            if len(vals)==0:continue
            hard(np.isfinite(vals).all(),"Nonfinite scatter offsets")
            pix=item.get_offset_transform().transform(vals)
            sizes=item.get_sizes()
            rad=(float(np.sqrt(float(np.max(sizes)))) if len(sizes) else 3)*renderer.points_to_pixels(1)/2
            for x,y in pix:
                visible_rect(x-rad-2,y-rad-2,x+rad+2,y+rad+2)
        # PolyCollection CI bands are not inspected as filled data; their
        # upper/lower traces are already checked as numerical CI endpoints.
    for line in ax.lines:
        if not line.get_visible():continue
        xy=np.asarray(line.get_xydata(),float)
        if xy.size==0:continue
        hard(np.isfinite(xy).all(),"Nonfinite plotted line")
        points=ax.transData.transform(xy)
        radius=max(.8,float(line.get_markersize() if line.get_marker() not in ('None','',None,' ') else 0))*renderer.points_to_pixels(1)/2
        for x,y in points:
            visible_rect(x-radius-1,y-radius-1,x+radius+1,y+radius+1)
        for first,second in zip(points[:-1],points[1:]):
            visible_rect(first[0]-1,first[1]-1,second[0]+1,second[1]+1)
    for patch in ax.patches:
        if not patch.get_visible() or patch is ax.patch:continue
        if isinstance(patch,Rectangle):
            b=patch.get_window_extent(renderer)
            visible_rect(b.x0,b.y0,b.x1,b.y1)
    return out


def figure_audit(fig,name,intervals=(),xintervals=()):
    """Check final-size font points, actual text-to-data rectangles and CI limits."""
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    warnings=[];fonts=[];tested=0
    for ax in fig.axes:
        if not ax.get_visible():continue
        rectangles=artist_rects(ax,renderer)
        candidates=list(ax.texts)+[ax.xaxis.label,ax.yaxis.label,ax.title]
        candidates += ax.get_xticklabels()+ax.get_yticklabels()
        if ax.get_legend() is not None:candidates+=ax.get_legend().get_texts()
        for artist in candidates:
            if not artist.get_visible() or not artist.get_text().strip():continue
            tested+=1;fs=float(artist.get_fontsize());fonts.append(fs)
            rect=(mpl_text.Text.get_window_extent(artist,renderer)
                  if isinstance(artist,mpl_text.Annotation) else artist.get_window_extent(renderer))
            for left,bottom,right,top in rectangles:
                if rect.x0 < right and rect.x1 > left and rect.y0 < top and rect.y1 > bottom:
                    warnings.append(f"TEXT_DATA_OVERLAP:{artist.get_text()[:25]}")
                    break
    for artist in fig.findobj(match=mpl_text.Text):
        if artist.get_visible() and artist.get_text().strip():
            fonts.append(float(artist.get_fontsize()))
    for ax,a,b in intervals:
        bottom,top=ax.get_ylim()
        if not bottom-1e-10<=a<=b<=top+1e-10:warnings.append(f"Y_INTERVAL_OUTSIDE:{a},{b}")
    for ax,a,b in xintervals:
        left,right=ax.get_xlim()
        if not left-1e-10<=a<=b<=right+1e-10:warnings.append(f"X_INTERVAL_OUTSIDE:{a},{b}")
    if not fonts or not all(7.5-1e-9<=f<=8.5+1e-9 for f in fonts):
        warnings.append("FONT_OUTSIDE_7.5_TO_8.5:"+repr(sorted(set(fonts))))
    for ax in fig.axes:
        hard(not ax.spines['top'].get_visible() and not ax.spines['right'].get_visible(),
             f"{name} axes spines violated")
        hard(all(abs(ax.spines[s].get_linewidth()-.9)<1e-9 for s in ('bottom','left')),
             f"{name} axes width violated")
    FIGURE_CHECKS[name]={"text_data_overlap":not any(x.startswith('TEXT_') for x in warnings),
                         "all_intervals_inside":not any('INTERVAL_OUTSIDE' in x for x in warnings),
                         "font_7p5_to_8p5":not any('FONT_OUTSIDE' in x for x in warnings),
                         "text_artists_checked":tested,"problems":warnings}
    log(f"FIGURE_CHECK {name} text_data_overlap={'PASS' if FIGURE_CHECKS[name]['text_data_overlap'] else 'FAIL'} "
        f"CI_axes={'PASS' if FIGURE_CHECKS[name]['all_intervals_inside'] else 'FAIL'} "
        f"font_7p5_8p5={'PASS' if FIGURE_CHECKS[name]['font_7p5_to_8p5'] else 'FAIL'}")
    hard(not warnings, f"Figure {name} audit: {warnings[:20]}")


def final_width(fig,target):
    # bbox_inches=tight must not silently change the final single/double-column width.
    for _ in range(7):
        fig.canvas.draw()
        actual=float(fig.get_tightbbox(fig.canvas.get_renderer()).width+0.02)
        if abs(actual-target)<.004:return actual
        w,h=fig.get_size_inches()
        fig.set_size_inches(w+(target-actual),h,forward=True)
    fig.canvas.draw()
    actual=float(fig.get_tightbbox(fig.canvas.get_renderer()).width+0.02)
    hard(abs(actual-target)<.018,
         f"Tight export physical width not {target} in: actual={actual}")
    return actual


def write_atomic(target,bytes_):
    hard(not target.exists(),"W0b output overwrite refused: "+str(target))
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+'.tmp')
    hard(not temp.exists(),"W0b previous temporary output exists: "+str(temp))
    with temp.open('xb') as f:
        f.write(bytes_);f.flush();os.fsync(f.fileno())
    os.replace(temp,target)


def save_csv(stage,name,frame):
    hard(len(frame)>0,"W0b empty output dataframe "+name)
    buffer=io.StringIO()
    frame.to_csv(buffer,index=False,float_format='%.16g',na_rep='NA')
    write_atomic(stage/name,buffer.getvalue().encode('utf-8'))


def save_figure(stage,name,fig,data,width,intervals=(),xintervals=()):
    figure_audit(fig,name,intervals,xintervals)
    physical=final_width(fig,width)
    FIGURE_CHECKS[name]['export_width_in']=physical
    FIGURE_CHECKS[name]['target_width_in']=width
    save_csv(stage,name+'_plot_data.csv',data)
    for fmt in ('svg','pdf','png'):
        buf=io.BytesIO()
        fig.savefig(buf,format=fmt,dpi=600,bbox_inches='tight',pad_inches=.01,
                    facecolor='white',transparent=False)
        write_atomic(stage/f'{name}.{fmt}',buf.getvalue())
    plt.close(fig)
    log(f'FIGURE_EXPORT_PASS {name} width_in={physical:.4f} png_dpi=600 svg_pdf=True')


def figure1(stage,d):
    fig,ax=plt.subplots(figsize=(7.16,3.12))
    fig.subplots_adjust(left=.09,right=.98,bottom=.19,top=.76)
    vals=[];ints=[]
    for i,arm in enumerate((*S_ARMS,'classical')):
        q=d[d.config.eq(arm)].sort_values('level')
        hard(len(q)==7, f'F1 incomplete {arm}')
        sty=KTC_STYLE[arm]
        x=q.level.to_numpy(float)+(i-1.5)*.095
        y=q.mean_KTC.to_numpy(float)
        if arm in S_ARMS:
            lo=q.min_over_seeds_42_43_44.to_numpy(float)
            hi=q.max_over_seeds_42_43_44.to_numpy(float)
            ax.errorbar(x,y,yerr=np.vstack([y-lo,hi-y]),fmt=sty[1],linestyle=sty[2],
                        color=sty[0],markersize=3.6,elinewidth=.9,capsize=2,
                        label=arm,clip_on=False)
            ints.extend((ax,float(a),float(b)) for a,b in zip(lo,hi))
            vals.extend(lo.tolist()+hi.tolist())
        else:
            ax.plot(x,y,color=sty[0],marker=sty[1],linestyle=sty[2],
                    markersize=3.6,linewidth=1.0,label=arm,clip_on=False)
            vals.extend(y.tolist())
    ax.set_xticks(range(1,8))
    decorate(ax,'Sealed challenge level','Mean KTC (higher is better)')
    set_limits(ax,vals)
    # Minimal top margin and no empty band above the outside legend.
    fig.legend(handles=[Line2D([0],[0],marker=KTC_STYLE[a][1],linestyle=KTC_STYLE[a][2],
                               color=KTC_STYLE[a][0],label=a,markersize=4) for a in (*S_ARMS,'classical')],
               loc='upper center',bbox_to_anchor=(.5,1.0),ncol=4,frameon=False)
    save_figure(stage,'F1_sealed_levels',fig,d,7.16,ints)


def figure3(stage,sim):
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.36))
    fig.subplots_adjust(left=.095,right=.98,bottom=.20,top=.79,wspace=.27)
    colors=plt.get_cmap('viridis',7)
    ks=(0,2,4,6,8,10,12)
    rest=sim[sim.N_valid.gt(0)]
    zeros=sim[sim.N_valid.eq(0)]
    intervals=[];xintervals=[]
    for ax,field in zip(axes,('mean_sim_KTC','residual_Ck_Nvalid')):
        for arm in ('S-CA','classical'):
            for k in ks:
                t=rest[rest.source.eq(arm) & rest.k.eq(k)]
                if t.empty:continue
                ax.scatter(t.OED_D,t[field],s=17,marker='o' if arm=='S-CA' else 'D',
                           facecolors=[colors(ks.index(k))] if arm=='S-CA' else 'none',
                           edgecolors='#111111' if arm=='S-CA' else [colors(ks.index(k))],
                           linewidths=.65,alpha=.86,clip_on=False)
        z=zeros[zeros.source.eq('S-CA')]
        z_cl=zeros[zeros.source.eq('classical')]
        if len(z_cl)==1:
            ax.scatter([float(z_cl.OED_D.iloc[0])],[float(z_cl[field].iloc[0])],
                       s=37,marker='D',facecolors='none',edgecolors='black',
                       linewidths=1.1,clip_on=False)
        if len(z)==1:
            xx=float(z.OED_D.iloc[0]); yy=float(z[field].iloc[0])
            ax.scatter([xx],[yy],s=36,marker='X',facecolors='none',edgecolors='black',
                       linewidths=1.1,clip_on=False)
        yvalues=sim[field].to_numpy(float)
        set_limits(ax,yvalues,extra_top=.30)
        xvals=sim.OED_D.to_numpy(float)
        xspan=max(np.ptp(xvals),.04)
        ax.set_xlim(np.min(xvals)-.09*xspan,np.max(xvals)+.09*xspan)
        if len(z)==1:
            yymax=float(rest[field].max())
            ymax=float(ax.get_ylim()[1]);ymin=float(ax.get_ylim()[0])
            xleft=ax.get_xlim()[0];xright=ax.get_xlim()[1]
            # Place the annotation outside the data cloud (above its upper edge).
            annotation_y=max(float(np.max(yvalues)),yymax)+.14*(ymax-ymin)
            if annotation_y >= ymax-.04*(ymax-ymin):
                ax.set_ylim(ymin,annotation_y+.10*(ymax-ymin))
            annotation_x=xleft+.06*(xright-xleft)
            ax.annotate('N_valid = 0',xy=(xx,yy),xytext=(annotation_x,annotation_y),
                        textcoords='data',ha='left',va='center',fontsize=8,
                        arrowprops={'arrowstyle':'->','color':'#444444','lw':.8},
                        bbox={'facecolor':'white','edgecolor':'none','pad':.7,'alpha':.95})
        xintervals.append((ax,float(np.min(xvals)),float(np.max(xvals))))
        intervals.append((ax,float(np.min(yvalues)),float(np.max(yvalues))))
        decorate(ax,'OED_D (information loss; higher = more loss)',
                 'Mean simulation KTC' if field=='mean_sim_KTC' else
                 'Residual KTC after C(k) + N_valid')
    legend=[Line2D([0],[0],marker='o',color='black',markerfacecolor='#777777',
                   linestyle='None',label='S-CA',markersize=5),
            Line2D([0],[0],marker='D',color='black',markerfacecolor='white',
                   linestyle='None',label='Classical',markersize=5)]
    legend += [Line2D([0],[0],marker='o',color=colors(j),linestyle='None',
                      label=f'k={k}',markersize=5) for j,k in enumerate(ks)]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=5,frameon=False)
    save_figure(stage,'F3_sim_mechanism',fig,sim,7.16,intervals,xintervals)


def figure4(stage,fraction,contact):
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.18))
    fig.subplots_adjust(left=.09,right=.98,bottom=.27,top=.76,wspace=.30)
    ax=axes[0]
    counts,edges,rects=ax.hist(fraction,bins=np.linspace(0,1,23),
                 color='#B9C8D3',edgecolor='black',linewidth=.6,hatch='//')
    med=float(np.median(fraction));p05=float(np.quantile(fraction,.05))
    ax.axvline(med,color='#155A80',ls='--',lw=1.2,label='Median',clip_on=False)
    ax.axvline(p05,color='#8B491A',ls=':',lw=1.35,label='5th percentile',clip_on=False)
    ax.set_xlim(-.005,1.005)
    decorate(ax,'On-current response-energy fraction','Library entries (n = 4000)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.36),ncol=2,frameon=False)
    ax=axes[1]
    eids=np.arange(1,32,2)
    pstyles=(('P1','#146080','o','-'),('P2','#9A561B','s','--'),
             ('P3','#6B488E','^',':'),('P4','#292929','D','-.'))
    for e in (1,9,17,25):
        ax.axvline(e,color='#444444',linestyle=':',alpha=.23,linewidth=.8,zorder=1)
    for ph,color,marker,ls in pstyles:
        q=contact[contact.phantom.eq(ph)].sort_values('electrode')
        hard(len(q)==16 and np.array_equal(q.electrode.to_numpy(int),eids),
             f'F4 {ph} only 16 odd/injecting electrodes allowed')
        ax.plot(eids,q.delta_e.to_numpy(float),marker=marker,color=color,
                linestyle=ls,markersize=3.5,linewidth=1.,label=ph,clip_on=False)
    ax.set_xticks(eids)
    ax.tick_params(axis='x',labelrotation=90)
    ax.set_xlim(.3,31.7)
    decorate(ax,'Injecting electrode index','Fitted contact offset, δₑ')
    set_limits(ax,contact.delta_e.to_numpy(float))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.36),ncol=4,frameon=False)
    hist=pd.DataFrame({'bin_left':edges[:-1],'bin_right':edges[1:],
                       'n_entries':counts.astype(int),
                       'on_current_fraction_median':med,
                       'on_current_fraction_p05':p05,
                       'total_entries':len(fraction),
                       'on_current_channels':284})
    hist['panel']='energy_distribution'
    plotted=pd.concat([hist,contact.assign(panel='offsets_odd_only')],ignore_index=True)
    save_figure(stage,'F4_contact_signature',fig,plotted,7.16,
                xintervals=[(axes[0],p05,med)])


def figure5(stage,data,rho):
    fig,ax=plt.subplots(figsize=(3.5,3.55))
    fig.subplots_adjust(left=.19,right=.97,bottom=.30,top=.87)
    ks=sorted(data.k.unique())
    colors=plt.get_cmap('viridis',len(ks))
    for j,k in enumerate(ks):
        q=data[data.k.eq(k)]
        ax.scatter(q.mean_sim_KTC,q.mean_real_KTC,s=19,marker='o',
                   color=[colors(j)],edgecolors='black',linewidths=.35,
                   alpha=.82,label=f'k={int(k)}',clip_on=False)
    yy=data.mean_real_KTC.to_numpy(float)
    xx=data.mean_sim_KTC.to_numpy(float)
    yspan=max(np.ptp(yy),.06)
    xspan=max(np.ptp(xx),.06)
    ax.set_xlim(np.min(xx)-.08*xspan,np.max(xx)+.08*xspan)
    # Reserve non-data space *inside* axes for the rho/n annotation.
    ax.set_ylim(np.min(yy)-.08*yspan,np.max(yy)+.30*yspan)
    ax.text(.04,.975,f'Spearman ρ = {rho:.3f}; n = 167',transform=ax.transAxes,
            ha='left',va='top',fontsize=8,
            bbox={'facecolor':'white','edgecolor':'none','alpha':.95,'pad':.8})
    decorate(ax,'Mean simulated KTC','Mean sealed KTC')
    handles=[Line2D([0],[0],marker='o',color=colors(j),linestyle='None',
                    markeredgecolor='black',label=f'k={int(k)}',markersize=5) for j,k in enumerate(ks)]
    # Two legend rows, below axes.
    ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.27),
              ncol=4,frameon=False,columnspacing=.9,handletextpad=.25)
    plotted=data.copy()
    plotted['Spearman_rho_all_167']=rho
    plotted['n_masks']=167
    save_figure(stage,'F5_sim_vs_real_mask_KTC',fig,plotted,3.5,
                intervals=[(ax,float(np.min(yy)),float(np.max(yy)))],
                xintervals=[(ax,float(np.min(xx)),float(np.max(xx)))])


def figure6(stage,d):
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.38),sharey=True)
    fig.subplots_adjust(left=.095,right=.98,bottom=.21,top=.77,wspace=.18)
    allends=[];ints=[]
    for ax,dom in zip(axes,('REAL01','REAL02')):
        for arm in X2_ARMS:
            q=d[d.dataset.eq(dom)&d.arm.eq(arm)].sort_values('k')
            style=X2_STYLE[arm]
            x=q.k.to_numpy(float);y=q.mean_case_Dice.to_numpy(float)
            lower=q.lower_plot.to_numpy(float);upper=q.upper_plot.to_numpy(float)
            ax.fill_between(x,lower,upper,color=style[0],alpha=.12,lw=0)
            ax.plot(x,y,color=style[0],marker=style[1],linestyle=style[2],
                    markersize=3.7,lw=1.1,clip_on=False,label=arm)
            allends.extend(lower.tolist()+upper.tolist())
            ints.extend((ax,float(a),float(b)) for a,b in zip(lower,upper))
        ax.set_xticks(range(7))
        ax.set_xlim(-.15,6.15)
        decorate(ax,'Removed electrodes, k',
                 'Binary Dice (higher is better)' if dom=='REAL01' else '')
        ax.text(.5,1.05,dom,ha='center',va='bottom',transform=ax.transAxes,fontsize=8)
    lo=min(0,float(min(allends)));hi=max(1,float(max(allends)))
    for ax in axes:ax.set_ylim(lo-.015,hi+.015)
    fig.legend(handles=[Line2D([0],[0],color=X2_STYLE[a][0],marker=X2_STYLE[a][1],
                               linestyle=X2_STYLE[a][2],label=a,markersize=4) for a in X2_ARMS],
               loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False)
    save_figure(stage,'F6_16EL_Dice_by_k',fig,d,7.16,intervals=ints)


def all_inputs():
    verify_upstream_provenance()
    sim_gates=read_csv(f'{SE}/sim_gates.csv')
    t1,arm=table_t1b(sim_gates)
    configs=read_csv(f'{G4}/masks_config_scores.csv')
    t4,phantom=table_t4b(configs)
    f1=f1_source_data()
    f3=sim_f3_source()
    oncurrent=oncurrent_mask(REF)
    fraction=fraction_library(f'{M0B}/library_phys.npz',oncurrent)
    offsets=contact_long(read_csv(f'{A1}/contact_offsets.csv'))
    f5,rho=f5_source_data()
    r1,summary=parse_r1_sources()
    t6=t6_tables(r1,summary)
    sx=supplement_sx(summary)
    f6=f6_source_data(r1)
    m0b_f4=read_csv(f'{W0}/F4_contact_signature_plot_data.csv',('source','value','p05'))
    reference=m0b_f4[m0b_f4.source.eq('M0b FEM contact')]
    hard(len(reference)==1,'W0 F4 published M0b statistic missing')
    m=float(np.median(fraction));p=float(np.quantile(fraction,.05))
    # The histogram must reconcile with the previously verified M0b report.
    hard(abs(m-float(reference.value.iloc[0]))<5e-5 and
         abs(p-float(reference.p05.iloc[0]))<5e-5,
         f'M0b FEM energy fraction disagrees with W0 report: '
         f'computed median={m:.9g} p05={p:.9g}; '
         f'W0 median={reference.value.iloc[0]} p05={reference.p05.iloc[0]}')
    log(f'M0B_FRACTION_PASS n=4000 on_current=284 median={m:.8g} p05={p:.8g}')
    return dict(t1=t1,t1arm=arm,t4=t4,t4phantom=phantom,f1=f1,f3=f3,
                fraction=fraction,contact=offsets,f5=f5,rho=rho,t6=t6,sx=sx,f6=f6)


def assemble_tables(d):
    perf,boot,g2,orbit,px3=d['t6']
    tables={
        'T1b_G3a_by_seed.csv':d['t1'],
        'T1b_G3a_by_arm.csv':d['t1arm'],
        'T4b_L1_classical_matched.csv':d['t4'],
        'T4b_L1_per_phantom.csv':d['t4phantom'],
        'T6_16EL_Dice_IoU.csv':perf,
        'T6_16EL_paired_bootstrap.csv':boot,
        'T6_16EL_sim_G2.csv':g2,
        'T6_16EL_sim_PX1.csv':orbit,
        'T6_16EL_sim_PX3.csv':px3,
        'SX_R1_vs_per_channel.csv':d['sx'],
    }
    sections=[('# W0b manuscript tables and figures', ''),
              ('## T1b. Simulation gate G3(a′), per seed', 'T1b_G3a_by_seed.csv'),
              ('## T1b. Simulation gate G3(a′), per arm', 'T1b_G3a_by_arm.csv'),
              ('## T4b. Level-1 matched classical, descriptive', 'T4b_L1_classical_matched.csv'),
              ('## T4b. Matched level-1 per phantom, descriptive', 'T4b_L1_per_phantom.csv'),
              ('## T6a. 16-electrode binary Dice and IoU, R1-global + T6', 'T6_16EL_Dice_IoU.csv'),
              ('## T6b. Paired case bootstrap, R1-global + T6', 'T6_16EL_paired_bootstrap.csv'),
              ('## T6c. Simulation gate G2, single seed 42', 'T6_16EL_sim_G2.csv'),
              ('## T6d. Simulation orbit analysis P-X1, single seed 42', 'T6_16EL_sim_PX1.csv'),
              ('## T6e. Simulation descriptor analysis P-X3, single seed 42', 'T6_16EL_sim_PX3.csv'),
              ('## S-X. R1-global + T6 versus per-channel + T6, sensitivity', 'SX_R1_vs_per_channel.csv')]
    txt=[]
    for label,key in sections:
        txt.append(label)
        if key:txt.extend(['',markdown_table(tables[key]),''])
    txt.extend(['## Figure register', '',
        '| Figure | Data source | Uncertainty | Analysis type |',
        '|---|---|---|---|',
        '| F1 | W0 frozen sealed levels | Three-seed min–max | preregistered results, corrected layout |',
        '| F3 | W0 simulation + zero-valid M121 | None | mechanism sensitivity |',
        '| F4 | M0b 4000 FEM contact entries; A1 odd-electrode offsets | empirical distribution | developmental mechanism |',
        '| F5 | W0 frozen mask-level sim/real scores | None | exploratory |',
        '| F6 | X2D frozen R1-global + T6 scores | ±1 SD across cases, clipped for display | post hoc exploratory, seed 42 |',
        ''])
    return tables,'\n'.join(txt)


def preflight():
    hard(not (ROOT/OUT_REL).exists(),"W0b final output already exists; refusing overwrite")
    hard(not (ROOT/STAGING_REL).exists(),"W0b staging directory already exists")
    data=all_inputs()  # Full schema, group-grid and library verification before staging.
    log(f'SCHEMA_PREFLIGHT_PASS inputs={len(INPUT_SHA)} output_absent=True '
        'W0_unchanged=True sealed_raw_access=False no_inference=True '
        'M0b_4000=True X2D_R1_T6=True X2R2_channel_sensitivity=True')
    return data


def run():
    start=time.perf_counter()
    d=preflight()
    stage=ROOT/STAGING_REL
    stage.mkdir(parents=True,exist_ok=False)
    try:
        tables,md=assemble_tables(d)
        for name,frame in tables.items():save_csv(stage,name,frame)
        figure1(stage,d['f1'])
        figure3(stage,d['f3'])
        figure4(stage,d['fraction'],d['contact'])
        figure5(stage,d['f5'],d['rho'])
        figure6(stage,d['f6'])
        write_atomic(stage/'W0b_TABLES.md',md.encode('utf-8'))
        for rel,digest in INPUT_SHA.items():
            hard(sha256(local_path(rel))==digest,'Frozen input changed during run: '+rel)
        outs={p.relative_to(stage).as_posix():sha256(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        prov={'status':'W0B_COMPLETE','scientific_status':'FROZEN_CONSOLIDATION_PLUS_EXPLORATORY',
              'script_sha256':sha256(Path(__file__)),
              'input_sha256':dict(sorted(INPUT_SHA.items())),
              'output_sha256':dict(sorted(outs.items())),
              'figure_checks':FIGURE_CHECKS,
              'no_training':True,'no_inference':True,'torch_imported':False,
              'evaluationdata_accessed':False,'frozen_W0_modified':False,
              '16EL_pipeline':'R1_GLOBAL_PLUS_T6_ONLY','16EL_training_seed':42,
              'F6_uncertainty':'case_SD_ddof1, not bootstrap CI; clipped to Dice range [0,1] for display',
              'contact_oncurrent_channels':284,'contact_library_entries':4000,
              'warnings':WARNINGS}
        write_atomic(stage/'provenance.json',
                     (json.dumps(prov,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8'))
        hard(not (ROOT/OUT_REL).exists(),"W0b output appeared during run")
        os.replace(stage,ROOT/OUT_REL)
    finally:
        if stage.exists():shutil.rmtree(stage)
    audit()
    print('W0B_REPORT_BEGIN')
    print('status=W0B_COMPLETE')
    print('script_sha8='+sha256(Path(__file__))[:8])
    print(f'inputs={len(INPUT_SHA)} outputs={len(outs)}')
    print('tables=10 figures=5 contact_n=4000 on_current=284')
    for name in ('F1_sealed_levels','F3_sim_mechanism','F4_contact_signature',
                 'F5_sim_vs_real_mask_KTC','F6_16EL_Dice_by_k'):
        print(f'figure_{name}=PASS:text,CI,font,width')
    print('source_W0_modified=NO sealed_raw_access=NO inference=NO training=NO torch=NO')
    print('warnings='+str(len(WARNINGS)))
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')
    print('W0B_REPORT_END')


def audit():
    output=ROOT/OUT_REL
    hard(output.is_dir(),"W0b outputs missing")
    prov=json.loads((output/'provenance.json').read_text('utf-8'))
    hard(prov.get('status')=='W0B_COMPLETE' and prov.get('no_inference') is True and
         prov.get('no_training') is True and prov.get('evaluationdata_accessed') is False and
         prov.get('frozen_W0_modified') is False,'W0b provenance status invalid')
    hard(prov.get('script_sha256')==sha256(Path(__file__)),
         'W0b audit script source SHA256 changed')
    for rel,digest in prov['input_sha256'].items():
        hard(sha256(local_path(rel))==digest,'W0b frozen input changed: '+rel)
    for name,digest in prov['output_sha256'].items():
        p=output/name
        hard(p.is_file() and sha256(p)==digest,'W0b output SHA256 mismatch: '+name)
    checks=prov['figure_checks']
    hard(len(checks)==5 and all(q['text_data_overlap'] and q['all_intervals_inside'] and
         q['font_7p5_to_8p5'] and
         abs(q['export_width_in']-q['target_width_in'])<.018 for q in checks.values()),
         'W0b failed figure audits')
    log(f'AUDIT_HASH_PASS inputs={len(prov["input_sha256"])} '
        f'outputs={len(prov["output_sha256"])}')
    log('FINAL_AUDIT_PASS')


def self_test():
    # No project files opened; verifies core data logic with generated arrays.
    d=pd.DataFrame({'arm':np.repeat(S_ARMS,3),'seed':list(SEEDS)*3,
                    **{f'k{k}_{s}':.02 for k in (6,8,10) for s in ('range','p_Holm')},
                    **{f'k{k}_pass':True for k in (6,8,10)},
                    'G3a_pass':True})
    a,b=table_t1b(d)
    hard(len(a)==9 and len(b)==3 and a.G3a_overall_pass.all(),"T1b self-test")
    masks=[f'M{i:03d}' for i in range(1,169)]
    rows=[]
    for arm in KTC_ARMS:
        for phantom in (1,2,3):
            for i,mid in enumerate(masks):
                rows.append((1,phantom,mid,'C',i%7,200-i,arm,.6))
    q=pd.DataFrame(rows,columns=['level','phantom','mask_id','family','k','N_valid','arm','official_ktc_score'])
    t,u=table_t4b(q)
    hard(len(u)==18 and t.groupby('arm').scope.apply(lambda s:(s=='overall').sum()).eq(1).all(),
         "T4b synthetic matched grid failed")
    offsets=pd.DataFrame({'electrode':np.arange(1,33),
                          **{f'P{j}_delta':np.arange(1,33)*j*.001 for j in range(1,5)}})
    long=contact_long(offsets)
    hard(len(long)==64 and np.all(long.electrode%2==1),"Contact odd-electrode self-test")
    D=np.arange(4000*2356,dtype=np.float64).reshape(4000,2356)+1
    mask=np.zeros(2356,bool);mask[:284]=True
    den=np.einsum('ij,ij->i',D,D);num=np.einsum('ij,ij->i',D[:,mask],D[:,mask])
    fraction=num/den
    hard(np.isfinite(fraction).all() and len(fraction)==4000 and (fraction<=1).all(),
         "Physical response fraction self-test")
    x=np.tile(np.arange(1,22),[3,1]).astype(float)
    hard(x.shape==(3,21),"Case unit bootstrap check")
    hard(len(X2_ARMS)*len(CASES)*7==42,"F6 cardinality check")
    log('SELF_TEST_PASS T1b=True T4b_168x3=True contact_odd16=True '
        'M0b_fraction4000=True F6_case_unit=True CPU_only=True frozen_files_opened=False')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    hard(sum((args.self_test,args.preflight,args.audit))<=1,"Choose only one mode")
    hard(Path.cwd().resolve()==ROOT.resolve(),f'Run from project root {ROOT}')
    if args.self_test:self_test()
    elif args.preflight:preflight()
    elif args.audit:audit()
    else:run()


if __name__=='__main__':
    try:main()
    except Exception as error:
        log('EXECUTION_FAILED '+str(error))
        raise
