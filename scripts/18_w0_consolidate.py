#!/usr/bin/env python3
"""EIT_EAG W0: read-only scientific tables and publication figures.

One-file CPU-only consolidator. No torch, model, real-input, or sealed data access.
Aborts before publication if a required frozen result or column is absent.
The only new analysis is descriptive real-data mask-level H2.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from matplotlib import use as mpl_use
mpl_use("Agg")
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(r"D:/Tuan/EIT/Deeplearning/EIT_EAG")
OUT_REL = "07_paper/W0"
REPORT_SHA = "351892464d51a9f0b012592beedc26e9d66a09eb7e0f944e41d81c8cc1260cf8"
SEEDS = (42, 43, 44)
ARMS = ("S-CA", "S-B", "S-T")
FAMILIES = ("C", "R", "D", "P")
PERMS = 10000
DESC_NAMES = ("OED_D", "log_OED_A", "inj_rank")
REPORT_TAIL = "All values from frozen artefacts; no model run; real-data H2 is exploratory."

G4 = "04_runs/EAG_G4P"
SE = "04_runs/EAG_S_eval"
A1 = "04_runs/EAG_A1_mechanism"
M0B = "04_runs/EAG_M0b_contact_phys"
STATIC = [
    *(f"{G4}/{n}" for n in (
        "levels_config_scores.csv", "levels_per_seed_scores.csv",
        "masks_config_scores.csv", "masks_per_seed_scores.csv",
        "masks_summary.csv", "paired_differences.csv", "primary_result.json")),
    "05_reports/G4P_SEALED_TEST.md", "05_reports/M0b_CONTACT_PHYS.md",
    *(f"{SE}/{n}" for n in (
        "sim_gates.csv", "sim_gates_arm_summary.csv", "h2_mask_level.csv",
        "h2_decision.json", "dev_summary.csv")),
    *(f"{SE}/sim_scores_{arm}_s{seed}.parquet" for arm in ARMS for seed in SEEDS),
    "04_runs/EAG_S08_classical/scores_unique.parquet",
    f"{A1}/descriptors.csv", f"{A1}/contact_offsets.csv",
    *(f"04_runs/EAG_S_{arm}_s{seed}/status.json" for arm in ARMS for seed in SEEDS),
]

# Publication style: fixed physical widths, readable in grey scale.
STYLE = {
    "S-CA": dict(color="#156082", marker="o", ls="-", hatch="//"),
    "S-B": dict(color="#9A561B", marker="s", ls="--", hatch="xx"),
    "S-T": dict(color="#6B488E", marker="^", ls=":", hatch=".."),
    "classical": dict(color="#333333", marker="D", ls="-.", hatch="\\\\"),
    "pilot B0": dict(color="#227C62", marker="v", ls="--", hatch="++"),
    "pilot M1": dict(color="#AD4960", marker="P", ls=":", hatch="oo"),
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.0, "axes.labelsize": 8.0, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.9, "lines.linewidth": 1.3,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False,
})

INPUT_SHA: dict[str, str] = {}
WARNINGS: list[str] = []
FIGURE_CHECKS: dict[str, dict] = {}


def hard(ok, message):
    if not bool(ok):
        raise RuntimeError(f"W0_HARD_STOP {message}")


def log(message):
    print(f"W0_{message}", flush=True)


def safe(rel):
    rel = str(rel).replace("\\", "/")
    hard("evaluationdata" not in rel.lower(), f"Forbidden path: {rel}")
    p = Path(rel)
    hard(not p.is_absolute() and ".." not in p.parts, f"Unsafe path: {rel}")
    full = ROOT / p
    hard(full.is_file(), f"Missing frozen input: {rel}")
    hard(not full.is_symlink(), f"Symlink input prohibited: {rel}")
    return full


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def input_file(rel):
    p = safe(rel)
    digest = sha256(p)
    if rel in INPUT_SHA:
        hard(INPUT_SHA[rel] == digest, f"Input mutated during run: {rel}")
    INPUT_SHA[rel] = digest
    return p


def read_csv(rel):
    p = input_file(rel)
    try:
        d = pd.read_csv(p, low_memory=False)
    except Exception as e:
        raise RuntimeError(f"W0_HARD_STOP Cannot parse CSV {rel}: {e}") from e
    hard(bool(len(d)) and len(d.columns) == len(set(d.columns)), f"Empty/duplicate headers: {rel}")
    log(f"SCHEMA file={rel} rows={len(d)} columns={','.join(map(str,d.columns))}")
    return d


def read_parquet(rel, cols=None):
    p = input_file(rel)
    try:
        d = pd.read_parquet(p, columns=cols)
    except Exception as e:
        raise RuntimeError(f"W0_HARD_STOP Parquet read failed: {rel}: {e}") from e
    hard(len(d) > 0, f"Empty Parquet: {rel}")
    return d


def read_json(rel):
    p = input_file(rel)
    try:
        return json.loads(p.read_text("utf-8"))
    except Exception as e:
        raise RuntimeError(f"W0_HARD_STOP Invalid JSON {rel}: {e}") from e


def col(df, what, aliases, required=True):
    choices = [c for c in aliases if c in df.columns]
    if not choices:
        hard(not required, f"Missing {what}; expected one of {aliases}; actual columns={df.columns.tolist()}")
        return None
    # Aliases are ordered explicitly, not selected by data values.
    return choices[0]


def rename(df, keys, rel, optional=()):
    d = df.copy()
    for new, names in keys.items():
        found = col(d, f"{rel}.{new}", names, required=new not in optional)
        if found is not None and found != new:
            hard(new not in d, f"Ambiguous {new} in {rel}: {d.columns.tolist()}")
            d.rename(columns={found: new}, inplace=True)
    return d


def numeric(df, keys, name, bounded=False):
    for key in keys:
        hard(key in df.columns, f"Missing numeric {key}: {name}; {df.columns.tolist()}")
        d = pd.to_numeric(df[key], errors="coerce")
        hard(np.isfinite(d.to_numpy(float)).all(), f"Nonfinite {key}: {name}")
        if bounded:
            hard(d.between(-1e-8, 1+1e-8).all(), f"Out-of-range {key} in {name}")
        df[key] = d
    return df


def configs(series):
    def one(s):
        t = str(s).strip().replace("_", "-")
        t0 = re.sub(r"[^a-z0-9]", "", t.lower())
        mapped = {
            "sca": "S-CA", "sb": "S-B", "st": "S-T",
            "scar1": "S-CA", "sbr1": "S-B", "str1": "S-T",
            "classical": "classical", "gn": "classical", "eidors": "classical",
            "b0": "pilot B0", "pilotb0": "pilot B0", "b0r1": "pilot B0",
            "pilotb0r1": "pilot B0", "b0r1pilot":"pilot B0",
            "m1": "pilot M1", "pilotm1": "pilot M1",
            "m1r1": "pilot M1", "pilotm1r1": "pilot M1",
            "m1r1pilot":"pilot M1", "eidorsgn": "classical",
        }
        if t0 not in mapped:
            hard(False, f"Unknown G4P configuration {s!r}; supported S-CA/S-B/S-T/classical/pilot B0/pilot M1")
        return mapped[t0]
    return series.map(one)


def fams(df, descriptors, what):
    # Prefer A1 descriptor family to avoid confounding original family aliases.
    if "mask_id" not in df:
        return df
    lookup = descriptors.set_index("mask_id")[["family", "k", "N_valid"]]
    d = df.copy()
    hard(d.mask_id.astype(str).isin(lookup.index).all(),
         f"{what}: mask ids not in A1 descriptors; missing={sorted(set(d.mask_id.astype(str))-set(lookup.index))[:20]}")
    for k in ("family", "k", "N_valid"):
        if k in d.columns:
            if k in ("k", "N_valid"):
                a = pd.to_numeric(d[k],errors="coerce").to_numpy(float)
                b = d.mask_id.astype(str).map(lookup[k]).to_numpy(float)
                hard(np.isfinite(a).all() and np.array_equal(a,b),
                     f"{what}: A1 descriptor mismatch for {k}")
            else:
                a = d[k].astype(str).str.upper().values
                b = d.mask_id.astype(str).map(lookup[k]).astype(str).str.upper().values
                hard(np.array_equal(a,b), f"{what}: A1 descriptor mismatch for {k}")
            d = d.drop(columns=k)
        d[k] = d.mask_id.astype(str).map(lookup[k]).values
    return d


def load_descriptors():
    rel = f"{A1}/descriptors.csv"
    d = read_csv(rel)
    d = rename(d, {
        "mask_id": ["mask_id", "canonical_mask_id"],
        "family": ["family"], "k": ["k"], "N_valid": ["N_valid"],
        "OED_D": ["OED_D"], "log_OED_A": ["log_OED_A"], "inj_rank": ["inj_rank"],
    }, rel)
    numeric(d, ["k", "N_valid", *DESC_NAMES], rel)
    d["mask_id"] = d["mask_id"].astype(str)
    d["family"] = d["family"].astype(str).str.upper()
    hard(len(d)==168 and d.mask_id.is_unique and set(d.family)==set(FAMILIES),
         f"A1 descriptor coverage mismatch count={len(d)} families={set(d.family)}")
    hard((d.k >= 0).all() and (d.N_valid >= 0).all(), "A1 invalid mask metadata")
    hard(len(d.loc[d.mask_id.eq("M121")])==1 and
         int(d.loc[d.mask_id.eq("M121"),"N_valid"].iloc[0])==0,
         "A1 zero-channel M121 missing")
    return d.sort_values("mask_id").reset_index(drop=True)


def load_all():
    # Every listed artifact is hash-checked, even if only used for provenance cross-checks.
    for rel in STATIC:
        input_file(rel)
    hard(INPUT_SHA["05_reports/G4P_SEALED_TEST.md"] == REPORT_SHA,
         "G4P report fixed SHA256 mismatch")
    raw = {}
    for key in ("levels_config_scores", "levels_per_seed_scores", "masks_config_scores",
                "masks_per_seed_scores", "masks_summary", "paired_differences"):
        raw[key] = read_csv(f"{G4}/{key}.csv")
    for key in ("sim_gates", "sim_gates_arm_summary", "h2_mask_level", "dev_summary"):
        raw[key] = read_csv(f"{SE}/{key}.csv")
    raw["primary_result"] = read_json(f"{G4}/primary_result.json")
    raw["h2_decision"] = read_json(f"{SE}/h2_decision.json")
    raw["descriptor"] = load_descriptors()
    raw["contact_offsets"] = read_csv(f"{A1}/contact_offsets.csv")
    raw["train_status"] = {}
    for arm in ARMS:
        for seed in SEEDS:
            x = read_json(f"04_runs/EAG_S_{arm}_s{seed}/status.json")
            hard(str(x.get("arm")) == arm and int(x.get("seed", -1)) == seed,
                 f"Training status arm/seed mismatch {arm}, {seed}")
            hard(str(x.get("status")) == "ST_HARD_PASS" and int(x.get("epochs_completed",-1)) == 40,
                 f"Training status not frozen-complete {arm}, {seed}")
            hard("best_val_mean_ktc" in x and math.isfinite(float(x["best_val_mean_ktc"])),
                 f"Missing best_val_mean_ktc in {arm} seed {seed}; keys={list(x)}")
            raw["train_status"][(arm,seed)] = x
    raw["m0b"] = load_m0b_numeric_report()
    return raw


def load_m0b_numeric_report():
    """Verify frozen M0b on-current energy-fraction median and p05.

    Source: M0b physical-library specification, Report M0b_CONTACT_PHYS.md.
    No numerical calculation from FEM arrays is performed in W0.
    """
    directory = ROOT / M0B
    hard(directory.is_dir() and not directory.is_symlink(), f"Missing M0b directory {M0B}")
    candidates=["05_reports/M0b_CONTACT_PHYS.md"]
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.is_symlink(): continue
        rel=p.relative_to(ROOT).as_posix()
        hard("evaluationdata" not in rel.lower(),f"Forbidden M0b path {rel}")
        if p.suffix.lower() in (".json",".csv",".md",".txt"):
            candidates.append(rel)
    hard(len(candidates)<=300, f"M0b report set too broad: {len(candidates)}")
    med,low=[],[]
    def put(kind,rel,field,value):
        try: v=float(value)
        except (ValueError,TypeError): return
        hard(math.isfinite(v),f"M0b nonfinite {kind} {rel}.{field}")
        hard(0 <= v <= 1, f"M0b energy fraction outside [0,1]: {v} in {rel}.{field}")
        (med if kind=="median" else low).append((rel,field,v))

    # Named fields carry the meaning of the percentile. A plain value under
    # a generic 'fraction' key is not sufficient to identify the statistic.
    def extract(obj,rel,field=""):
        if isinstance(obj,dict):
            for k,v in obj.items():
                name=f"{field}.{k}" if field else k
                normalized=re.sub(r"[^a-z0-9]","",name.lower())
                if isinstance(v,(float,int)) and ("fraction" in normalized or "energy" in normalized):
                    if "median" in normalized or normalized.endswith("p50"):
                        put("median",rel,name,v)
                    elif "p05" in normalized or "percentile5" in normalized or "fifthpercentile" in normalized:
                        put("p05",rel,name,v)
                extract(v,rel,name)
        elif isinstance(obj,list):
            # No percentile selection from an unordered list of measurements.
            pass

    numeric=r"([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)"
    for rel in candidates:
        p=input_file(rel)
        if p.suffix.lower()==".json":
            extract(json.loads(p.read_text("utf-8")),rel)
        elif p.suffix.lower()==".csv":
            frame=pd.read_csv(p)
            for key in frame.columns:
                nk=re.sub(r"[^a-z0-9]","",key.lower())
                if ("fraction" in nk or "energy" in nk) and ("median" in nk or "p05" in nk):
                    v=pd.to_numeric(frame[key],errors="coerce")
                    if len(v)==1 and v.notna().all():
                        put("median" if "median" in nk else "p05",rel,key,v.iloc[0])
        else:
            content=p.read_text("utf-8",errors="replace")
            context=0
            for line in content.splitlines():
                norm=line.lower().replace("_"," ").replace("-"," ")
                is_context=("energy" in norm and "fraction" in norm and
                            ("on current" in norm or "oncurrent" in norm))
                if is_context:context=14
                elif line.lstrip().startswith("#"):context=0
                else:context=max(0,context-1)
                if context==0:continue
                for label,pattern in (("median",r"\b(?:median|p50)\s*(?:[:=]|\s)\s*"+numeric+r"\s*(%)?"),
                                      ("p05",r"\b(?:p05|5th percentile|percentile\s*5)\s*(?:[:=]|\s)\s*"+numeric+r"\s*(%)?")):
                    match=re.search(pattern,line,flags=re.IGNORECASE)
                    if match:
                        v=float(match.group(1))/(100 if match.group(2) else 1)
                        put(label,rel,"energy_fraction_"+label,v)
                # Explicit median/p05 table rows inside the on-current
                # energy-fraction subsection, e.g. | Median | 0.75 |.
                if line.strip().startswith("|"):
                    cells=[x.strip() for x in line.strip().strip("|").split("|")]
                    for i,field in enumerate(cells[:-1]):
                        nk=field.lower().strip()
                        stat="median" if nk in ("median","p50","energy_fraction_median") else (
                            "p05" if nk in ("p05","5th percentile","percentile 5","energy_fraction_p05") else None)
                        if stat is None:continue
                        value=cells[i+1]
                        match=re.fullmatch(numeric+r"\s*(%)?",value)
                        if match:
                            v=float(match.group(1))/(100 if match.group(2) else 1)
                            put(stat,rel,"energy_fraction_"+stat,v)
    hard(bool(med) and bool(low),
         f"M0b FEM on-current energy median/p05 unavailable. "+
         f"Reports scanned={candidates[:60]}; median_matches={med[:3]}; p05_matches={low[:3]}")
    for name,items in (("median",med),("p05",low)):
        values=np.array([x[2] for x in items])
        hard(float(np.max(values)-np.min(values))<=1e-6,
             f"M0b ambiguous {name} values across report sources: {items}")
    median=float(np.median([x[2] for x in med]))
    p05=float(np.median([x[2] for x in low]))
    hard(p05<=median, "M0b p05 exceeds median")
    return {"fraction":median,"p05":p05,
            "sources":sorted(set(x[0] for x in med+low)),
            "fields":[x[1] for x in med+low]}


def table1(raw):
    rel=f"{SE}/sim_gates.csv"
    g=rename(raw["sim_gates"],{
        "arm":["arm"],"seed":["seed"], "full_data_mean":["full_data_mean"],
        "spearman_rho":["spearman_rho"],
        **{f"k{k}_range":[f"k{k}_range"] for k in (6,8,10)},
    },rel)
    numeric(g,["seed","full_data_mean","spearman_rho",*(f"k{k}_range" for k in (6,8,10))],rel)
    hard(len(g)==9 and not g.duplicated(["arm","seed"]).any(),"T1 simulation gate rows not 3x3")
    rows=[]
    for arm in ARMS:
        sub=g[g.arm.eq(arm)].sort_values("seed")
        hard(tuple(sub.seed.astype(int))==SEEDS, f"T1 incomplete seeds for {arm}")
        val=[float(raw["train_status"][(arm,s)]["best_val_mean_ktc"]) for s in SEEDS]
        def ag(arr):
            arr=np.asarray(arr,float)
            return float(np.mean(arr)),float(np.std(arr,ddof=1))
        out={"arm":arm,"n_seeds":3}
        for key,arr in (("val_best",val),("full_KTC",sub.full_data_mean),
                        ("spearman_rho",sub.spearman_rho),
                        *((f"k{k}_G3_range",sub[f"k{k}_range"]) for k in (6,8,10))):
            out[key+"_mean"],out[key+"_sd"]=ag(arr)
        rows.append(out)
    return pd.DataFrame(rows)


def table2(raw):
    rel=f"{SE}/h2_mask_level.csv"
    d=rename(raw["h2_mask_level"],{
        "target":["target"],"scenario":["scenario"],
        "descriptor":["descriptor"],"n_masks":["n_masks"],
        "delta_R2":["delta_R2"],"p_Holm":["p_Holm"],
        "LOFO_R2_gain":["LOFO_R2_gain"],"permutation_p":["permutation_p"],
    },rel)
    numeric(d,["n_masks","delta_R2","p_Holm","LOFO_R2_gain","permutation_p"],rel)
    d=d[d.target.eq("S-CA") & d.scenario.isin(("with_M121","without_M121")) & d.descriptor.isin(DESC_NAMES)]
    hard(len(d)==6 and not d.duplicated(["scenario","descriptor"]).any(),
         f"T2 expected 6 rows, received {len(d)}")
    hard(set(d.loc[d.scenario.eq("without_M121"),"n_masks"].astype(int))=={167},
         "T2 with M121 excluded requires 167 masks")
    hard(set(d.loc[d.scenario.eq("with_M121"),"n_masks"].astype(int))=={168},
         "T2 with M121 included requires 168 masks")
    dec=raw["h2_decision"]
    hard(dec.get("permutations")==PERMS and dec.get("Holm_m")==3,
         f"H2 prereg analytical settings mismatch, keys={list(dec)}")
    d=d[["target","scenario","descriptor","n_masks","delta_R2","permutation_p","p_Holm","LOFO_R2_gain"]].copy()
    d.insert(0,"type_of_analysis",np.where(d.scenario.eq("without_M121"),"preregistered","sensitivity"))
    return d.sort_values(["scenario","descriptor"]).reset_index(drop=True)


def normal_levels(df, name, seed=False):
    keys={"config":["config","configuration","arm","model","method","name","configuration_name","config_name"],
          "level":["level","L","level_id","challenge_level"],
          "score":["score","official_ktc_score","ktc_score","mean_ktc","mean_score",
                    "score_mean","ktc_mean","KTC","mean_KTC","mean_ktc_score",
                    "mean_official_ktc","official_score","mean_score_ktc"]}
    if seed: keys["seed"]=["seed"]
    d=rename(df,keys,name)
    if d["level"].dtype == object:
        tokens=d["level"].astype(str).str.strip()
        if tokens.str.fullmatch(r"[Ll][1-7]").all():
            d["level"]=tokens.str[1:]
    numeric(d,["level","score"],name)
    d["config"]=configs(d.config)
    hard(d.level.between(1,7).all(), f"Invalid sealed challenge level in {name}")
    if seed:
        # Frozen G4P per-seed table also contains one-shot classical/pilot
        # configurations. Their seed field may legitimately be empty.
        # Only three-seed S arms require a seed in {42,43,44}.
        d["seed"]=pd.to_numeric(d["seed"],errors="coerce")
        needed=d.config.isin(ARMS)
        values=d.loc[needed,"seed"].to_numpy(float)
        hard(np.isfinite(values).all() and
             np.isin(values,np.asarray(SEEDS,float)).all(),
             f"S-arm seed missing/nonfinite/unexpected in {name}; "
             f"S-arm rows={int(needed.sum())}, invalid={int((~np.isin(values,np.asarray(SEEDS,float))).sum())}")
        optional=d.loc[~needed,"seed"].dropna().to_numpy(float)
        hard(np.isfinite(optional).all() and np.equal(optional,np.floor(optional)).all(),
             f"Invalid optional classical/pilot seed in {name}")
    return d


def normal_masks(df,name,desc,seed=False):
    keys={"config":["config","configuration","arm","model","method","name","configuration_name","config_name"],
          "mask_id":["mask_id","canonical_mask_id","canonical_id","mask","maskid"],
          "score":["score","official_ktc_score","ktc_score","mean_ktc","mean_score",
                    "score_mean","ktc_mean","KTC","mean_KTC","mean_ktc_score",
                    "mean_official_ktc","official_score","mean_score_ktc"]}
    if seed: keys["seed"]=["seed"]
    d=rename(df,keys,name)
    numeric(d,["score"],name)
    d["config"]=configs(d.config)
    if seed:
        # Same frozen G4P schema as levels_per_seed_scores: one-shot
        # classical/pilot rows may have no seed; S arms never may.
        d["seed"]=pd.to_numeric(d["seed"],errors="coerce")
        needed=d.config.isin(ARMS)
        values=d.loc[needed,"seed"].to_numpy(float)
        hard(np.isfinite(values).all() and
             np.isin(values,np.asarray(SEEDS,float)).all(),
             f"S-arm seed missing/nonfinite/unexpected in {name}; "
             f"S-arm rows={int(needed.sum())}, invalid={int((~np.isin(values,np.asarray(SEEDS,float))).sum())}")
        optional=d.loc[~needed,"seed"].dropna().to_numpy(float)
        hard(np.isfinite(optional).all() and np.equal(optional,np.floor(optional)).all(),
             f"Invalid optional classical/pilot seed in {name}")
    d["mask_id"]=d.mask_id.astype(str)
    d=fams(d,desc,name)
    hard(d.score.between(-1e-7,1+1e-7).all(), f"KTC outside [0,1] in {name}")
    return d


def table3(raw):
    lc=normal_levels(raw["levels_config_scores"],f"{G4}/levels_config_scores.csv")
    ls=normal_levels(raw["levels_per_seed_scores"],f"{G4}/levels_per_seed_scores.csv",True)
    expected=set(STYLE)
    hard(expected.issubset(set(lc.config)),
         f"Sealed primary configurations missing: {sorted(expected-set(lc.config))}")
    hard(set(ls.loc[ls.config.isin(ARMS),"seed"].astype(int))==set(SEEDS),
         "T3 missing S-arm seed scores")
    lv=[]
    for (config,lev),grp in lc.groupby(["config","level"],sort=True):
        # If the table has a per-phantom row, sum is a genuine challenge sum.
        # If already aggregate, no unsupported reconstruction of a sum.
        available_sum = col(grp,"sealed challenge sum",
                            ("challenge_sum","score_sum","ktc_sum","sum_ktc","total_KTC"),False)
        if available_sum is not None:
            vals=pd.to_numeric(grp[available_sum],errors="coerce").to_numpy(float)
            hard(np.isfinite(vals).all(),f"Nonfinite challenge sum {config} L{lev}")
            # A repeated total within rows is a shared group annotation.
            if len(grp)>1 and np.max(vals)-np.min(vals)<1e-10:
                total=float(vals[0]);kind="explicit_shared_level_total"
            else:
                total=float(np.sum(vals));kind="explicit_level_total"
            n=len(grp)
        elif "phantom" in lc.columns or "phantom_id" in lc.columns:
            n=len(grp);total=float(grp.score.sum())
            kind="sum_of_phantom_KTC"
        else:
            n=len(grp)
            total=float(grp.score.sum()) if len(grp)>1 else np.nan
            kind="sum_of_rows" if len(grp)>1 else "not_reported_in_input"
        lv.append(dict(config=config,level=int(lev),mean_KTC=float(grp.score.mean()),
                       n_rows=n,challenge_sum=total,challenge_sum_type=kind))
    t3levels=pd.DataFrame(lv).sort_values(["config","level"])
    hard(t3levels.groupby("config")["level"].nunique().eq(7).all(),
         "T3 sealed level coverage must include L1..L7 for each configuration")
    hard(np.isfinite(t3levels.challenge_sum.to_numpy(float)).all(),
         "T3 per-level challenge sums not reported or derivable from per-phantom frozen rows; "
         f"source columns={lc.columns.tolist()}")
    sm=lc.groupby("config").score.agg(["mean","size"]).reset_index()
    sm.columns=["config","mean_KTC","n_level_rows"]
    # Report the official-style sum of three phantom scores per level and
    # the aggregate across all 21 phantoms. No alternative weighting.
    total=t3levels.groupby("config",as_index=False).agg(
        challenge_sum=("challenge_sum","sum"),n_rows=("n_rows","sum"))
    total=total.merge(sm[["config","mean_KTC"]],on="config",validate="one_to_one")
    total["level"]="TOTAL"
    total["challenge_sum_type"]="sum_of_seven_level_sums"
    t3levels=pd.concat([t3levels.assign(level=t3levels.level.astype(str)),
                        total[t3levels.columns]],ignore_index=True)
    # Exact contents of primary_result.json are retained verbatim in provenance.
    # A supplied official challenge sum can only be printed when its key is explicit.
    pairs=raw["paired_differences"].copy()
    if not any(key in pairs for key in ("comparison","contrast","pair","pair_name")):
        candidates=(("config_a","config_b"),("arm_a","arm_b"),
                    ("candidate","comparator"),("method_a","method_b"))
        cols=next(((a,b) for a,b in candidates if a in pairs and b in pairs),None)
        hard(cols is not None,
             f"T3 paired comparison missing: columns={pairs.columns.tolist()}")
        pairs["comparison"]=pairs[cols[0]].astype(str)+" − "+pairs[cols[1]].astype(str)
    pairs=rename(pairs,{
        "comparison":["comparison","contrast","pair","pair_name"],
        "delta":["delta","mean_difference","mean_diff","delta_KTC","mean_delta","point_difference"],
        "ci_low":["ci_low","CI_low","lower_ci","ci_lower","lower_95","ci95_low","ci95_lower","lower_bound","bootstrap_CI95_low"],
        "ci_high":["ci_high","CI_high","upper_ci","ci_upper","upper_95","ci95_high","ci95_upper","upper_bound","bootstrap_CI95_high"],
        "p":["p","p_value","p_raw","p_Holm","permutation_p","p_two_sided","p_bootstrap","wilcoxon_p_descriptive"]},
        f"{G4}/paired_differences.csv")
    numeric(pairs,["delta","ci_low","ci_high","p"],f"{G4}/paired_differences.csv")
    hard((pairs.ci_low <= pairs.ci_high+1e-12).all() and pairs.p.between(0,1).all(),
         "T3 paired CI endpoints or p values invalid")
    result=raw["primary_result"]
    hard(isinstance(result,dict),"G4P primary_result JSON must be an object")
    return sm,t3levels,pairs,lc,ls


def table4(raw,desc):
    mc=normal_masks(raw["masks_config_scores"],f"{G4}/masks_config_scores.csv",desc)
    ms=normal_masks(raw["masks_per_seed_scores"],f"{G4}/masks_per_seed_scores.csv",desc,True)
    hard(set(STYLE).issubset(set(mc.config)),
         f"T4 missing sealed configurations: {set(STYLE)-set(mc.config)}")
    hard(set(ARMS).issubset(set(ms.config)), "T4 missing S-arm per-seed sealed scores")
    midset=set(desc.loc[desc.N_valid.gt(0),"mask_id"])
    for arm in ARMS:
        m=ms[ms.config.eq(arm)]
        hard(set(m.seed.astype(int))==set(SEEDS),f"T4 missing seeds {arm}")
        for seed in SEEDS:
            present=set(m.loc[m.seed.eq(seed),"mask_id"])
            hard(midset.issubset(present),f"T4 mask coverage {arm} seed {seed}: {len(present)}")
    # Retain M121 in descriptive sealed arbitrary-mask summaries (T4/F2).
    # Exclusion of M121 is specific to the exploratory H2 and F5 (167 masks).
    rows=[]
    for config,sub in mc.groupby("config"):
        partitions={"overall":sub,
                    "seen_C_R":sub[sub.family.isin(("C","R"))],
                    "unseen_D_P":sub[sub.family.isin(("D","P"))]}
        partitions.update({f"k_{int(k)}":sub[sub.k.eq(k)] for k in sorted(sub.k.unique())})
        for label,f in partitions.items():
            hard(not f.empty,f"T4 empty subset {config}:{label}")
            rows.append({"config":config,"subset":label,"n_rows":len(f),
                         "n_masks":f.mask_id.nunique(),
                         "seal_mask_scope":"L1/3 phantoms" if config=="classical" else "21 phantoms",
                         "mean_KTC":float(f.score.mean()),
                         "sd_rows":float(f.score.std(ddof=1)) if len(f)>1 else np.nan})
    return pd.DataFrame(rows),mc,ms


def sim_mechanism(desc):
    d=desc[desc.N_valid.gt(0)].copy()
    rows=[]
    for arm in ("S-CA",):
        for seed in SEEDS:
            rel=f"{SE}/sim_scores_{arm}_s{seed}.parquet"
            frame=read_parquet(rel)
            frame=rename(frame,{"mask_id":["mask_id","canonical_mask_id"],
                                "score_ktc":["score_ktc"],"sample_id":["sample_id"]},rel)
            numeric(frame,["score_ktc","sample_id"],rel)
            hard(set(d.mask_id).issubset(set(frame.mask_id.astype(str))),
                 f"F3 sim missing mask {arm} seed {seed}")
            hard(frame.sample_id.nunique()==600, f"F3 sim coverage {arm} s{seed} !=600")
            t=frame.groupby("mask_id",as_index=False).score_ktc.mean()
            t["source"]=arm
            t["seed"]=seed
            rows.append(t)
    one=pd.concat(rows,ignore_index=True)
    avg=one.groupby(["source","mask_id"],as_index=False).score_ktc.mean()
    classical=read_parquet("04_runs/EAG_S08_classical/scores_unique.parquet")
    classical=rename(classical,{"mask_id":["mask_id","canonical_mask_id"],
                                  "score_ktc":["score_ktc"],"sample_id":["sample_id"]},
                             "04_runs/EAG_S08_classical/scores_unique.parquet")
    numeric(classical,["score_ktc","sample_id"],"Classical sim")
    hard(classical.sample_id.nunique()==200, "F3 classical 200 simulation IDs missing")
    cl=classical.groupby("mask_id",as_index=False).score_ktc.mean()
    cl["source"]="classical"
    avg=pd.concat([avg,cl],ignore_index=True)
    avg["mask_id"]=avg.mask_id.astype(str)
    avg=avg.merge(d[["mask_id","k","family","N_valid","OED_D","log_OED_A","inj_rank"]],
                  on="mask_id",how="inner",validate="many_to_one")
    hard(len(avg)==2*167 and not avg.duplicated(["source","mask_id"]).any(),
         f"F3 merged rows not 334: {len(avg)}")
    avg.rename(columns={"score_ktc":"mean_sim_KTC"},inplace=True)
    for key,sub in avg.groupby("source"):
        X=design(sub)
        y=sub.mean_sim_KTC.to_numpy(float)
        bh=np.linalg.lstsq(X,y,rcond=None)[0]
        avg.loc[sub.index,"residual_Ck_Nvalid"] = y-X@bh
    return avg.sort_values(["source","mask_id"]).reset_index(drop=True)


def design(df):
    k=df.k.to_numpy(int)
    # From Phase S: baseline intercept, C(k) for k=2,4,6,8,10,12, and N_valid.
    cols=[np.ones(len(df))]+[(k==j).astype(float) for j in (2,4,6,8,10,12)]
    cols.append(df.N_valid.to_numpy(float))
    X=np.column_stack(cols)
    hard(np.linalg.matrix_rank(X)==X.shape[1],
         f"H2 base design singular. k={sorted(set(k))} N={len(df)}")
    return X


def get_r2(y,yhat):
    sst=float(np.sum((y-y.mean())**2))
    hard(sst>1e-18,"H2 zero-variance outcome")
    return float(1-np.sum((y-yhat)**2)/sst)


def lofo(X,y,df):
    fam=df.family.to_numpy(str)
    pred=np.empty(len(y),dtype=float)
    for f in FAMILIES:
        tr=fam!=f; te=fam==f
        hard(tr.any() and te.any(),f"H2 LOFO family missing: {f}")
        beta=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
        pred[te]=X[te]@beta
    return get_r2(y,pred)


def perm_test(X,y,d,k):
    # Reproduces Phase S FWL statistic, 10k permutations within each k.
    pinv=np.linalg.pinv(X)
    ry=y-X@(pinv@y)
    sst=np.sum((y-y.mean())**2)
    hard(sst>1e-18,"H2 variance zero")
    def residual(mat):
        return mat-(mat@pinv.T)@X.T
    obs=residual(d[None,:])[0]
    den=float(obs@obs)
    hard(den>1e-24,"H2 descriptor collinear with baseline")
    val=float((ry@obs)**2/den/sst)
    rng=np.random.default_rng(0)
    strata=[np.flatnonzero(k==j) for j in sorted(np.unique(k))]
    count=0
    for first in range(0,PERMS,128):
        m=min(128,PERMS-first)
        draws=np.repeat(d[None,:],m,axis=0)
        for row in draws:
            for ix in strata:
                row[ix]=d[rng.permutation(ix)]
        r=residual(draws)
        denp=np.einsum("ij,ij->i",r,r)
        num=r@ry
        values=np.zeros(m,float)
        ix=denp>1e-24
        values[ix]=num[ix]**2/denp[ix]/sst
        count+=int(np.sum(values>=val-1e-14))
    return val,(count+1)/(PERMS+1)


def holm(ps):
    order=np.argsort(ps,kind="stable")
    out=np.empty(len(ps),float)
    previous=0.0
    for i,j in enumerate(order):
        previous=max(previous,min(1.0,(len(ps)-i)*ps[j]))
        out[j]=previous
    return out


def validate_real_h2_grid(ms, desc):
    """Verify the immutable 21-case sealed grid: (level, phantom), not phantom alone.

    G4P reuses phantom IDs 1..3 at each of seven challenge levels.
    Treating 'phantom' alone as an ID silently merges distinct sealed cases.
    """
    use=desc.loc[desc.N_valid.gt(0)].sort_values("mask_id").reset_index(drop=True)
    hard(len(use)==167 and use.mask_id.is_unique,
         "T5 needs 167 nonzero canonical masks")
    required={"config","mask_id","seed","level","phantom","N_valid","score"}
    hard(required.issubset(ms.columns),
         f"T5 missing sealed case-key fields {sorted(required-set(ms.columns))}; "
         f"actual={ms.columns.tolist()}")
    out={}
    for arm in ("S-CA","S-B"):
        ss=ms.loc[ms.config.eq(arm) & ms.N_valid.gt(0)].copy()
        hard(len(ss)==21*167*len(SEEDS),
             f"T5 {arm} expected 21*167*3=10521 rows; actual={len(ss)}")
        level=pd.to_numeric(ss.level,errors="coerce").to_numpy(float)
        hard(np.isfinite(level).all() and np.equal(level,np.floor(level)).all() and
             set(level.astype(int))==set(range(1,8)),
             f"T5 {arm} invalid/missing challenge levels; expected L1..L7")
        hard(ss.phantom.notna().all(),f"T5 {arm} missing phantom IDs")
        ss["level"]=level.astype(int)
        ss["phantom"]=ss.phantom.astype(str).str.strip()
        hard(ss.phantom.ne("").all(),f"T5 {arm} blank phantom IDs")
        # Per-level ordinal IDs may repeat. 7 x 3 pairs are unique cases.
        cases=ss[["level","phantom"]].drop_duplicates()
        per_level=cases.groupby("level").phantom.nunique()
        hard(len(cases)==21 and per_level.to_dict()=={lev:3 for lev in range(1,8)},
             f"T5 {arm} incorrect composite (level,phantom) grid; "
             f"cases={len(cases)} per_level={per_level.to_dict()}")
        hard(set(ss.mask_id)==set(use.mask_id) and
             set(ss.seed.astype(int))==set(SEEDS),
             f"T5 {arm} incomplete mask/seed identities")
        group_cols=["mask_id","seed","level","phantom"]
        hard(not ss.duplicated(group_cols).any(),
             f"T5 {arm} duplicate mask/seed/(level,phantom) predictions")
        coverage=ss.groupby(["mask_id","seed"],sort=False).size()
        hard(len(coverage)==167*len(SEEDS) and coverage.eq(21).all(),
             f"T5 {arm} invalid 167 masks * 3 seeds * 21 distinct cases; "
             f"groups={len(coverage)} min={int(coverage.min()) if len(coverage) else 0} "
             f"max={int(coverage.max()) if len(coverage) else 0}")
        out[arm]=ss
        log(f"T5_CASE_GRID_PASS arm={arm} levels=7 phantoms_per_level=3 "
            f"sealed_cases=21 masks=167 seeds=3 rows={len(ss)}")
    return use,out


def table5(ms,desc):
    use,frames=validate_real_h2_grid(ms,desc)
    rows=[]; vectors={}
    for arm in ("S-CA","S-B"):
        ss=frames[arm]
        # Each mask: mean over three seeds and 21 distinct (level,phantom) cases.
        t=ss.groupby("mask_id").score.mean()
        hard(set(use.mask_id)==set(t.index), f"T5 {arm} mask identity mismatch")
        frame=use.copy();frame["score"]=frame.mask_id.map(t)
        y=frame.score.to_numpy(float)
        X=design(frame)
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        baseline=get_r2(y,X@beta)
        cv0=lofo(X,y,frame)
        data=[]
        for feature in DESC_NAMES:
            d=frame[feature].to_numpy(float)
            ext=np.column_stack([X,d])
            pred=ext@np.linalg.lstsq(ext,y,rcond=None)[0]
            delta=get_r2(y,pred)-baseline
            check,p=perm_test(X,y,d,frame.k.to_numpy(int))
            hard(abs(delta-check)<1e-7,
                 f"T5 FWL/OLS mismatch {arm} {feature}: {delta} vs {check}")
            cv=lofo(ext,y,frame)
            data.append({"type_of_analysis":"exploratory", "arm":arm,
                         "descriptor":feature,"n_masks":167,"n_phantoms":21,"n_seeds":3,
                         "baseline_R2":baseline,"delta_R2":delta,
                         "permutation_p":p,"LOFO_R2_base":cv0,
                         "LOFO_R2_extended":cv,"LOFO_R2_gain":cv-cv0})
        ps=holm([q["permutation_p"] for q in data])
        for v,p in zip(data,ps):
            v["p_Holm_descriptive"]=float(p)
        rows.extend(data)
        vectors[arm]=frame[["mask_id","family","k","N_valid","OED_D","score"]].copy()
        log(f"T5_REAL_H2 arm={arm} masks=167 phantoms=21 "
            f"seeds=3 permutations={PERMS}")
    return pd.DataFrame(rows),vectors


def f5_data(sim,real):
    s=sim[sim.source.eq("S-CA")][["mask_id","mean_sim_KTC"]]
    r=real["S-CA"][["mask_id","family","k","score"]]
    d=s.merge(r,on="mask_id",validate="one_to_one",how="inner")
    hard(len(d)==167,"F5 sim/real mask alignment !=167")
    corr=stats.spearmanr(d.mean_sim_KTC.to_numpy(float),d.score.to_numpy(float))
    hard(np.isfinite(corr.statistic),"F5 Spearman undefined")
    d.rename(columns={"score":"mean_real_KTC"},inplace=True)
    return d, float(corr.statistic), float(corr.pvalue)


def contact_data(raw):
    frame=raw["contact_offsets"].copy()
    name=f"{A1}/contact_offsets.csv"
    # A1 D3 canonical frozen schema: 32 electrode rows, P1_delta..P4_delta.
    # Reshape only the in-memory view. Never modify the frozen source CSV.
    wide_cols=[f"P{p}_delta" for p in (1,2,3,4)]
    if set(wide_cols).issubset(frame.columns):
        hard("electrode" in frame.columns,
             f"F4 wide offsets missing electrode index; columns={list(frame.columns)}")
        hard(len(frame)==32, f"F4 wide offsets require 32 electrodes, got {len(frame)}")
        numeric(frame,["electrode",*wide_cols],name)
        original=frame.electrode.to_numpy(float)
        hard(np.equal(np.mod(original,1),0).all(),
             "F4 wide offset electrode indexes must be integers")
        ids=set(frame.electrode.astype(int))
        if ids==set(range(32)):
            frame["electrode"]+=1
            WARNINGS.append("A1 wide contact electrode 0..31 converted to 1..32")
        else:
            hard(ids==set(range(1,33)),
                 f"F4 wide offsets require unique electrodes 1..32; found={sorted(ids)}")
        hard(frame.electrode.is_unique,"F4 wide offsets contain duplicate electrode indices")
        long=frame[["electrode",*wide_cols]].melt(
            id_vars="electrode",value_vars=wide_cols,
            var_name="phantom",value_name="value")
        long["phantom"]=long["phantom"].str.replace("_delta","",regex=False)
        hard(len(long)==128 and
             long.groupby("phantom").electrode.nunique().to_dict()==
             {f"P{i}":32 for i in range(1,5)},
             "F4 wide to long conversion failed (4 phantoms x 32 electrodes)")
        long["quantity"]="fitted_delta_e"
        log("CONTACT_OFFSETS_WIDE_SCHEMA_PASS electrodes=32 phantoms=4 values=128")
        m0b=pd.DataFrame([{
            "source":"M0b FEM contact",
            "metric":"energy fraction on-current median",
            "value":raw["m0b"]["fraction"],
            "p05":raw["m0b"]["p05"]}])
        return m0b,long,"electrode_delta_e"
    ph=col(frame,"contact dev phantom P1–P4",
           ("phantom","phantom_id","dev_phantom","name","case_id"))
    frame["phantom"]=frame[ph].astype(str).str.strip().str.upper().str.replace(
        r"^P?0*([1-4])$",r"P\1",regex=True)
    frame=frame[frame.phantom.isin(("P1","P2","P3","P4"))].copy()
    hard(set(frame.phantom)=={"P1","P2","P3","P4"},
         f"F4 P1-P4 missing, actual={sorted(set(frame.phantom))} columns={list(frame.columns)}")
    # Primary A1 D3 format: 32 fitted per-electrode offsets for each phantom.
    ec=col(frame,"electrode id",("electrode","electrode_id","e","electrode_index"),False)
    dc=col(frame,"fitted delta_e",("delta_e","delta_hat","delta",
                                            "fitted_offset","offset","offset_e",
                                            "delta_fit","fitted_delta","offset_hat"),False)
    if ec is not None and dc is not None:
        long=frame[["phantom",ec,dc]].copy().rename(columns={ec:"electrode",dc:"value"})
        numeric(long,["electrode","value"],name)
        hard(np.equal(np.mod(long.electrode.to_numpy(float),1),0).all(),
             "A1 electrode index nonintegral")
        eids=set(long.electrode.astype(int))
        if eids==set(range(32)):
            long["electrode"]+=1
            WARNINGS.append("A1 electrode index 0..31 converted to 1..32 for plot")
        hard(set(long.electrode.astype(int))==set(range(1,33)),
             f"A1 per-electrode offsets incomplete: electrodes={sorted(eids)}")
        hard(not long.duplicated(["phantom","electrode"]).any(),
             "A1 duplicate per-phantom/electrode offsets")
        hard(len(long)==4*32 and long.groupby("phantom").electrode.nunique().eq(32).all(),
             "A1 offset grid must be 4 phantoms x 32 electrodes")
        long["quantity"]="fitted_delta_e"
        mode="electrode_delta_e"
    else:
        # Compatibility with an explicitly aggregated fit table, never
        # mistake affine coefficients for individual electrode offsets.
        fit=col(frame,"fitted offset",("fitted_offset","fit_offset","offset_fit",
                                         "offset_fitted","estimated_offset","predicted_offset"),False)
        target=col(frame,"observed offset",("observed_offset","actual_offset","measured_offset",
                                               "reference_offset","raw_offset"),False)
        aa=col(frame,"affine a",("a","offset_a","fit_a","a_fit"),False)
        bb=col(frame,"affine b",("b","offset_b","fit_b","b_fit"),False)
        if fit and target:
            mode="observed_vs_fitted"
            small=frame[["phantom",fit,target]].copy().rename(columns={fit:"fit",target:"observed"})
            numeric(small,["fit","observed"],name)
            small=small.groupby("phantom",as_index=False)[["fit","observed"]].mean()
            long=small.melt(id_vars="phantom",value_vars=["observed","fit"],
                            var_name="quantity",value_name="value")
        elif aa and bb:
            mode="affine_parameters_a_b"
            small=frame[["phantom",aa,bb]].copy().rename(columns={aa:"a",bb:"b"})
            numeric(small,["a","b"],name)
            small=small.groupby("phantom",as_index=False)[["a","b"]].mean()
            long=small.melt(id_vars="phantom",value_vars=["a","b"],
                            var_name="quantity",value_name="value")
        else:
            hard(False, f"F4 no verifiable offset schema: {list(frame.columns)}; "
                 "expect phantom+electrode+delta_e (A1 D3), or explicit aggregate fit fields")
    m0b=pd.DataFrame([{"source":"M0b FEM contact","metric":"energy fraction on-current median",
                        "value":raw["m0b"]["fraction"],"p05":raw["m0b"]["p05"]}])
    return m0b,long,mode


# ------- Figure audit and export -------------------------------------------------

def decorate(ax,xlabel,ylabel, ylim=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(width=.9,length=3)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom","left"):
        ax.spines[side].set_linewidth(.9)
    if ylim is not None: ax.set_ylim(*ylim)
    ax.grid(axis="y",alpha=.13,linewidth=.5)


def fig_audit(fig, name, intervals=()):
    """Verify text placement and y-CI containment after a real canvas draw.

    Text/artists check operates on visible, clipped artist geometry. Tick/axis
    labels and outside legends must lie outside all data-artist rectangles.
    Data labels and in-axis annotations are prohibited by design.
    """
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    problems=[]
    checked=0
    for ax in fig.axes:
        if not ax.get_visible(): continue
        bbox=ax.get_window_extent(renderer)
        texts=list(ax.texts)+[ax.xaxis.label,ax.yaxis.label,ax.title]
        texts+=ax.get_xticklabels()+ax.get_yticklabels()
        leg=ax.get_legend()
        if leg is not None: texts.extend(leg.get_texts())
        for a in texts:
            if not a.get_visible() or not a.get_text().strip(): continue
            rect=a.get_window_extent(renderer)
            # Figure has no in-plot labels; text outside axes may not touch data.
            if rect.overlaps(bbox):
                problems.append("text_bbox_intersects_data_area:"+a.get_text()[:25])
            checked+=1
        # Ensure plotting artists stay inside data area; e.g. CI cannot be cut.
        for artist in list(ax.lines)+list(ax.collections)+list(ax.patches):
            if not artist.get_visible() or artist is ax.patch: continue
            if isinstance(artist, PathCollection):
                offsets=artist.get_offsets()
                if len(offsets) and not np.isfinite(np.asarray(offsets,float)).all():
                    problems.append("nonfinite_artist")
            elif isinstance(artist, Line2D):
                xy=artist.get_xydata()
                if len(xy) and not np.isfinite(xy).all():
                    problems.append("nonfinite_line")
    for ax,lower,upper in intervals:
        lo,hi=ax.get_ylim()
        if not (lo-1e-12 <= lower <= upper <= hi+1e-12):
            problems.append(f"CI_OUTSIDE_AXES {lower},{upper} not in {lo},{hi}")
    # Verify figure-level panel labels stay outside axes as well.
    for label in fig.texts:
        if not label.get_visible() or not label.get_text().strip(): continue
        rect=label.get_window_extent(renderer)
        if any(rect.overlaps(ax.get_window_extent(renderer)) for ax in fig.axes):
            problems.append("figure_text_intersects_data_area:"+label.get_text()[:25])
    # Extra direct test: no data-space text in any panel.
    for ax in fig.axes:
        if len(ax.texts):
            problems.append("in_axes_annotations_disallowed")
    FIGURE_CHECKS[name]={"no_text_data_overlap":not any("text" in x or "annotations" in x for x in problems),
                         "all_CI_inside":not any("CI_" in x for x in problems),
                         "no_nonfinite_artist":not any("nonfinite" in x for x in problems),
                         "checked_text_artists":checked,
                         "problems":problems}
    log(f"FIGURE_CHECK {name} text_data_overlap={'FAIL' if not FIGURE_CHECKS[name]['no_text_data_overlap'] else 'PASS'} "+
        f"CI_axis={'FAIL' if not FIGURE_CHECKS[name]['all_CI_inside'] else 'PASS'} "+
        f"finite={'FAIL' if not FIGURE_CHECKS[name]['no_nonfinite_artist'] else 'PASS'}")
    hard(not problems,f"{name}: figure audit failed: {problems}")


def write_atomic(path,blob):
    hard(not path.exists(),f"Output overwrite attempted: {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    hard(not tmp.exists(),f"Tmp output already exists: {tmp}")
    with tmp.open("xb") as f:
        f.write(blob); f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def save_csv(stage,name,df):
    hard(len(df)>0,f"Empty output table {name}")
    buffer=io.StringIO()
    df.to_csv(buffer,index=False,float_format="%.16g",na_rep="NA")
    write_atomic(stage/name,buffer.getvalue().encode("utf-8"))


def save_figure(stage,name,fig,data,ci=()):
    hard(len(data)>0,f"Empty plotted data {name}")
    fig_audit(fig,name,ci)
    save_csv(stage,f"{name}_plot_data.csv",data)
    for extension in ("svg","pdf","png"):
        buffer=io.BytesIO()
        fig.savefig(buffer,format=extension,dpi=600,facecolor="white",
                    transparent=False,bbox_inches=None)
        write_atomic(stage/f"{name}.{extension}",buffer.getvalue())
    plt.close(fig)


def range_ylim(values, lower=None, upper=None):
    arr=np.asarray(values,float)
    hard(np.isfinite(arr).all() and len(arr)>0,"Invalid plot y range")
    lo=min(float(np.min(arr)),float(lower) if lower is not None else float(np.min(arr)))
    hi=max(float(np.max(arr)),float(upper) if upper is not None else float(np.max(arr)))
    margin=max((hi-lo)*.11,.025)
    return lo-margin,hi+margin


def figure1(stage,lc,ls):
    arms=(*ARMS,"classical")
    groups=[]
    for arm in arms:
        agg=lc[lc.config.eq(arm)].groupby("level").score.mean()
        hard(set(agg.index)==set(range(1,8)),f"F1 levels missing {arm}")
        for level in range(1,8):
            ss=ls[ls.config.eq(arm) & ls.level.eq(level)]
            rec={"config":arm,"level":level,"mean_KTC":float(agg.loc[level])}
            if arm in ARMS:
                seeds=ss.groupby("seed").score.mean()
                hard(set(seeds.index.astype(int))==set(SEEDS),f"F1 seed ranges missing {arm} L{level}")
                rec["seed_min"]=float(seeds.min());rec["seed_max"]=float(seeds.max())
            else:
                rec["seed_min"]=np.nan;rec["seed_max"]=np.nan
            groups.append(rec)
    data=pd.DataFrame(groups)
    fig,ax=plt.subplots(figsize=(7.16,3.25))
    fig.subplots_adjust(left=.092,right=.98,bottom=.2,top=.78)
    cis=[];all_ends=[]
    for i,arm in enumerate(arms):
        q=data[data.config.eq(arm)]
        s=STYLE[arm]; x=q.level.to_numpy(float)+(i-1.5)*.09; y=q.mean_KTC.to_numpy(float)
        if arm in ARMS:
            ymin=q.seed_min.to_numpy(float);ymax=q.seed_max.to_numpy(float)
            lo=np.maximum(0,y-ymin); hi=np.maximum(0,ymax-y)
            # Means in configuration table might be aggregated differently;
            # range is around per-seed mean, not necessarily at group mean.
            bad=(y<ymin-1e-8)|(y>ymax+1e-8)
            hard(not bad.any(),f"F1 {arm} mean not contained by seed extrema; inspect sealed schema")
            ax.errorbar(x,y,yerr=np.vstack([lo,hi]),fmt=s['marker'],color=s['color'],
                        elinewidth=.9,capsize=2,markersize=3.9,clip_on=False,
                        label=arm,linestyle=s['ls'],linewidth=1.0)
            all_ends.extend(ymin.tolist()+ymax.tolist())
        else:
            ax.plot(x,y,marker=s['marker'],linestyle=s['ls'],color=s['color'],
                    linewidth=1.35,markersize=3.7,label=arm,clip_on=False)
            all_ends.extend(y.tolist())
    ax.set_xticks(range(1,8));decorate(ax,"Sealed challenge level","Mean KTC (higher is better)",range_ylim(all_ends))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.38),ncol=4,frameon=False)
    for v in all_ends:cis.append((ax,float(v),float(v)))
    save_figure(stage,"F1_sealed_levels",fig,data,cis)


def figure2(stage,ms):
    rows=[]
    for arm in ARMS:
        for subset,ff in (("seen_C_R",("C","R")),("unseen_D_P",("D","P"))):
            s=ms[(ms.config.eq(arm)) & ms.family.isin(ff)]
            for k,grp in s.groupby("k"):
                byseed=grp.groupby("seed").score.mean()
                hard(set(byseed.index.astype(int))==set(SEEDS),f"F2 {arm} {subset} k{k} missing seed")
                rows.append({"config":arm,"subset":subset,"k":int(k),
                             "mean_KTC":float(byseed.mean()),
                             "seed_min":float(byseed.min()),"seed_max":float(byseed.max()),
                             "n_masks":grp.mask_id.nunique()})
    d=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.15),sharey=True)
    fig.subplots_adjust(left=.085,right=.98,bottom=.22,top=.76,wspace=.21)
    ci=[]
    for ax,subset in zip(axes,("seen_C_R","unseen_D_P")):
        for arm in ARMS:
            sub=d[(d.config.eq(arm))&d.subset.eq(subset)].sort_values("k")
            hard(len(sub)>0,f"F2 missing {arm} {subset}")
            sty=STYLE[arm]
            x=sub.k.to_numpy(float); y=sub.mean_KTC.to_numpy(float)
            lo=sub.seed_min.to_numpy(float);hi=sub.seed_max.to_numpy(float)
            ax.fill_between(x,lo,hi,color=sty['color'],alpha=.14,linewidth=0,clip_on=False)
            ax.plot(x,y,marker=sty['marker'],linestyle=sty['ls'],color=sty['color'],
                    linewidth=1.2,markersize=3.7,label=arm,clip_on=False)
            ci.extend((ax,float(a),float(b)) for a,b in zip(lo,hi))
        decorate(ax,"Removed electrodes, k","Mean KTC (higher is better)" if ax==axes[0] else "")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.text(.04,.96,"Seen C/R" if subset=="seen_C_R" else "Unseen D/P",
                transform=ax.transAxes,ha="left",va="top",fontsize=8,
                bbox=dict(facecolor="white",edgecolor="none",alpha=.88,pad=1))
    limits=range_ylim([i for _,a,b in ci for i in (a,b)])
    for ax in axes:ax.set_ylim(*limits)
    fig.legend(handles=[Line2D([0],[0],color=STYLE[a]['color'],marker=STYLE[a]['marker'],
                                 linestyle=STYLE[a]['ls'],label=a) for a in ARMS],
               loc="upper center",bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    # Axes-interior panel text creates a text/data bbox overlap risk. Move tags
    # outside axes as part of final figure check.
    for ax in axes:
        for t in list(ax.texts):
            t.remove()
    fig.text(.296,.785,"Seen C/R",ha="center",va="bottom",fontsize=8)
    fig.text(.760,.785,"Unseen D/P",ha="center",va="bottom",fontsize=8)
    save_figure(stage,"F2_sealed_masks_by_k",fig,d,ci)


def figure3(stage,sim):
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.45))
    fig.subplots_adjust(left=.095,right=.98,bottom=.20,top=.73,wspace=.24)
    ks=sorted(sim.k.unique())
    cmap=plt.get_cmap("viridis",len(ks))
    for ix,arm in enumerate(("S-CA","classical")):
        part=sim[sim.source.eq(arm)]
        sty=STYLE[arm]
        for j,k in enumerate(ks):
            t=part[part.k.eq(k)]
            for ax,ykey in ((axes[0],"mean_sim_KTC"),(axes[1],"residual_Ck_Nvalid")):
                ax.scatter(t.OED_D,t[ykey],s=15,marker=sty["marker"],
                           edgecolors="#111111",linewidths=.28,
                           facecolors=cmap(j),alpha=.78,clip_on=False)
    for ax,lab in zip(axes,("Mean simulation KTC","Residual of KTC after C(k) + N_valid")):
        decorate(ax,"OED_D (higher = descriptor value)",lab)
    # Legend represents independent encodings: shape=arm, fill=k.
    h=[Line2D([0],[0],linestyle="None",marker=STYLE[a]['marker'],color="white",
              markerfacecolor="#888888",markeredgecolor="black",label=a,markersize=5)
       for a in ("S-CA","classical")]
    h += [Line2D([0],[0],linestyle="None",marker="o",color="white",
                 markeredgecolor="black",markerfacecolor=cmap(j),label=f"k={int(k)}",markersize=5)
          for j,k in enumerate(ks)]
    fig.legend(handles=h,loc="upper center",bbox_to_anchor=(.5,.95),ncol=6,frameon=False)
    # No CIs. Check data points fully lie within axes with margin.
    for ax,key in zip(axes,("mean_sim_KTC","residual_Ck_Nvalid")):
        ax.set_ylim(*range_ylim(sim[key].to_numpy(float)))
        xlo,xhi=range_ylim(sim.OED_D.to_numpy(float));ax.set_xlim(xlo,xhi)
    save_figure(stage,"F3_sim_mechanism",fig,sim)


def figure4(stage,m0b,offsets,mode):
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.15))
    fig.subplots_adjust(left=.085,right=.98,bottom=.24,top=.77,wspace=.3)
    frac=float(m0b.value.iloc[0]);p05=float(m0b.p05.iloc[0]);ax=axes[0]
    ax.bar([0],[frac],width=.4,color=STYLE["S-CA"]["color"],
           edgecolor="black",linewidth=.8,hatch=STYLE["S-CA"]["hatch"])
    ax.plot([0,0],[p05,frac],color="black",linewidth=.9,clip_on=False)
    ax.scatter([0],[p05],s=30,marker="v",facecolor="white",edgecolor="black",zorder=5)
    ax.set_xticks([0],["M0b FEM"])
    decorate(ax,"","On-current response-energy fraction",(0,1.05))
    ax=axes[1]
    if mode=="electrode_delta_e":
        phantom_styles={"P1":"S-CA","P2":"S-B","P3":"S-T","P4":"classical"}
        for e in (1,9,17,25):
            ax.axvline(e,color="black",linestyle=":",alpha=.18,linewidth=.65)
        for ph in ("P1","P2","P3","P4"):
            t=offsets[offsets.phantom.eq(ph)].sort_values("electrode")
            hard(len(t)==32,f"F4 missing 32 electrodes {ph}")
            sty=STYLE[phantom_styles[ph]]
            ax.plot(t.electrode,t.value,marker=sty["marker"],color=sty["color"],
                    linestyle=sty["ls"],markersize=2.9,linewidth=1.,clip_on=False,label=ph)
        ax.set_xticks([1,9,17,25,32]);ax.set_xlim(.2,32.8)
        decorate(ax,"Electrode index","Fitted contact offset, δₑ",range_ylim(offsets.value))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.34),frameon=False,ncol=4)
    else:
        qs=sorted(offsets.quantity.unique());x=np.arange(4,dtype=float)
        for i,q in enumerate(qs):
            part=offsets[offsets.quantity.eq(q)].set_index("phantom").reindex(("P1","P2","P3","P4"))
            hard(part.value.notna().all(),f"F4 missing P1-P4 {q}")
            st=STYLE[("S-CA","S-B")[i]]
            ax.plot(x,part.value.to_numpy(float),marker=st["marker"],color=st["color"],
                    linestyle=st["ls"],markersize=4,clip_on=False,label=q)
        ax.set_xticks(x,["P1","P2","P3","P4"])
        decorate(ax,"Development phantom","Offset fit" if mode=="observed_vs_fitted" else "Affine fit coefficient",
                 range_ylim(offsets.value))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.34),frameon=False,ncol=len(qs))
    d=pd.concat([m0b.assign(panel="M0b"),
                 offsets.assign(panel="dev",source="A1",metric=offsets.quantity)],ignore_index=True)
    d["fit_mode"]=mode
    save_figure(stage,"F4_contact_signature",fig,d,[(axes[0],p05,frac)])


def figure5(stage,data,rho,p):
    fig,ax=plt.subplots(figsize=(3.5,3.45))
    fig.subplots_adjust(left=.19,right=.96,bottom=.19,top=.79)
    cmap=plt.get_cmap("viridis",len(sorted(data.k.unique())))
    for j,k in enumerate(sorted(data.k.unique())):
        sub=data[data.k.eq(k)]
        ax.scatter(sub.mean_sim_KTC,sub.mean_real_KTC,s=17,marker="o",
                   c=[cmap(j)],edgecolors="#161616",linewidths=.35,alpha=.83,
                   clip_on=False,label=f"k={int(k)}")
    decorate(ax,"Mean sim KTC (higher is better)","Mean sealed KTC (higher is better)")
    ax.set_xlim(*range_ylim(data.mean_sim_KTC.to_numpy(float)))
    ax.set_ylim(*range_ylim(data.mean_real_KTC.to_numpy(float)))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.38),ncol=4,frameon=False)
    d=data.copy();d["Spearman_rho_all_167"]=rho;d["Spearman_p_all_167"]=p
    save_figure(stage,"F5_sim_vs_real_mask_KTC",fig,d)


def fmt(v):
    if v is None or isinstance(v,float) and not math.isfinite(v):return "NA"
    if isinstance(v,(float,np.floating)):
        return f"{v:.4g}"
    return str(v).replace("|","/").replace("\n"," ")


def mk_table(df):
    cols=list(df.columns)
    text=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for rec in df.itertuples(index=False,name=None):
        text.append("| "+" | ".join(fmt(a) for a in rec)+" |")
    return "\n".join(text)


def make_markdown(t1,t2,t3sum,t3lev,pairs,t4,t5,rho,rhop,contact,figures,primary):
    # Tables and numbers only; no manuscript prose, figure captions, or interpretive claims.
    v=["# W0 manuscript tables", "",
       "## T1. Simulation, three seeds (mean ± SD)","",mk_table(t1),"",
       "## T2. H2 confirmatory and M121 sensitivity", "",mk_table(t2),"",
       "## T3a. Sealed primary: configurations", "",mk_table(t3sum),"",
       "## T3b. Sealed per-level challenge sums", "",mk_table(t3lev),"",
       "## T3c. Frozen paired differences", "",mk_table(pairs),"",
       "## T4. Sealed arbitrary-mask KTC", "",mk_table(t4),"",
       "## T5. Sealed real-mask H2 (exploratory)","",mk_table(t5),"",
       "## F5. S-CA simulation-to-real mask correspondence (exploratory)","",
       mk_table(pd.DataFrame([{"n_masks":167,"Spearman_rho":rho,"Spearman_p":rhop}])),"",
       "## F4. Frozen contact signature", "",mk_table(contact),"",
       "## Figure files (no captions)","",
       mk_table(pd.DataFrame([{"figure":x,"PNG":"600 dpi","PDF":"vector",
                               "SVG":"vector","plot_data":x+"_plot_data.csv"} for x in figures])),
       "",REPORT_TAIL,"" ]
    return "\n".join(v)


def audit():
    output=ROOT/OUT_REL
    hard(output.is_dir(),f"Missing W0 outputs {OUT_REL}")
    manifest=output/"provenance.json"
    hard(manifest.is_file(),"Missing W0 provenance")
    j=json.loads(manifest.read_text("utf-8"))
    hard(j.get("status")=="W0_COMPLETE" and j.get("no_inference") is True and
         j.get("no_training") is True,"W0 provenance status mismatch")
    for kind in ("input_sha256","output_sha256"):
        for rel,expected in j[kind].items():
            p=safe(rel) if kind=="input_sha256" else output/rel
            hard(p.is_file() and sha256(p)==expected,f"W0 audit {kind} SHA mismatch: {rel}")
    hard(len(j["figure_checks"])==5 and all(
        a["no_text_data_overlap"] and a["all_CI_inside"] and a["no_nonfinite_artist"]
        for a in j["figure_checks"].values()),"W0 figure audit not all PASS")
    log(f"AUDIT_HASH_PASS inputs={len(j['input_sha256'])} outputs={len(j['output_sha256'])}")
    log("FINAL_AUDIT_PASS")


def self_test():
    d=pd.DataFrame({"k":np.tile([0,2,4,6,8,10,12],12),
                    "N_valid":np.repeat(np.arange(12),7),
                    "family":np.repeat(list(FAMILIES),21),
                    "OED_D":np.random.default_rng(17).uniform(-1,1,84)})
    X=design(d)
    y=.15+.03*d.k.to_numpy(float)+.002*d.N_valid.to_numpy(float)+.2*d.OED_D.to_numpy(float)
    dy,p=perm_test(X,y,d.OED_D.to_numpy(float),d.k.to_numpy(int))
    hard(dy>=0 and 1/(PERMS+1)<=p<=1,"Self-test H2 failed")
    hard(np.allclose(holm([.01,.03,.02]),[.03,.04,.04]),"Self-test Holm failed")
    hard(all("EvaluationData".lower() not in x.lower() for x in STATIC),"Self-test forbidden inputs")
    test_wide=pd.DataFrame({"electrode":np.arange(1,33),
                           "is_hub":[int(e in (1,9,17,25)) for e in range(1,33)],
                           **{f"P{p}_delta":np.sin(np.arange(1,33)*.13)*p*.01
                              for p in range(1,5)}})
    _,converted,mode=contact_data({"contact_offsets":test_wide,
                                  "m0b":{"fraction":.23,"p05":.10}})
    hard(mode=="electrode_delta_e" and len(converted)==128 and
         converted.groupby("phantom").electrode.nunique().to_dict()==
         {f"P{i}":32 for i in range(1,5)} and
         np.array_equal(converted.loc[converted.phantom.eq("P4")].value.to_numpy(float),
                        test_wide.P4_delta.to_numpy(float)),
         "R3 contact wide-schema self-test failed")
    # A synthetic exact 7 levels x 3 phantom ordinals x 167 masks x 3 seeds
    # catches the original W0-R3 false 3-phantom HARD_STOP.
    keys=pd.MultiIndex.from_product([range(1,8),range(1,4)],
                                    names=["level","phantom"]).to_frame(index=False)
    canonical=pd.DataFrame({"mask_id":[f"M{i:03d}" for i in range(1,168)],
                            "N_valid":1})
    chunks=[]
    for arm in ("S-CA","S-B"):
        for seed in SEEDS:
            t=keys.merge(canonical,how="cross");t["config"]=arm
            t["seed"]=seed;t["score"]=.6
            chunks.append(t)
    test_ms=pd.concat(chunks,ignore_index=True)
    test_desc=pd.concat([canonical,pd.DataFrame([{"mask_id":"M121_ZERO","N_valid":0}])],
                        ignore_index=True)
    _,valid=validate_real_h2_grid(test_ms,test_desc)
    hard(all(len(valid[a])==10521 for a in valid),
         "R4 (level,phantom) 21-case grid self-test failed")
    bad=test_ms.copy()
    bad.loc[bad.index[0],"level"]=2
    rejected=False
    try:
        validate_real_h2_grid(bad,test_desc)
    except RuntimeError:
        rejected=True
    hard(rejected,"R4 duplicate/missing sealed case not detected")
    log("SELF_TEST_PASS H2_FWL=True Holm=True contact_wide_32x4=True "
        "G4P_case_key_level_phantom_21=True CPU_only=True no_frozen_files_opened=True")


def preflight():
    hard(not (ROOT/OUT_REL).exists(),f"Target already exists: {OUT_REL}")
    hard(not (ROOT/"07_paper"/".W0_staging").exists(),"Staging target already exists")
    for rel in STATIC:
        input_file(rel)
    hard(INPUT_SHA["05_reports/G4P_SEALED_TEST.md"]==REPORT_SHA,"G4P report SHA mismatch")
    # Extra M0b report selection checked when loading all inputs.
    log(f"PREFLIGHT_PASS inputs={len(INPUT_SHA)} target_absent=True no_sealed_raw_access=True")


def run():
    start=time.perf_counter()
    preflight()
    raw=load_all()
    t1=table1(raw);t2=table2(raw)
    t3sum,t3lev,pairs,lc,ls=table3(raw)
    t4,mc,ms=table4(raw,raw["descriptor"])
    sim=sim_mechanism(raw["descriptor"])
    t5,real=table5(ms,raw["descriptor"])
    d5,rho,rhop=f5_data(sim,real)
    contact,offsets,fit_mode=contact_data(raw)
    st=ROOT/"07_paper"/".W0_staging"
    hard(not st.exists(),"Staging already exists")
    st.mkdir(parents=True,exist_ok=False)
    try:
        for k,frame in {"T1_sim.csv":t1,"T2_H2.csv":t2,
                        "T3_sealed_config.csv":t3sum,"T3_sealed_levels.csv":t3lev,
                        "T3_sealed_paired_differences.csv":pairs,
                        "T4_sealed_masks.csv":t4,
                        "T5_real_mask_H2_exploratory.csv":t5}.items():
            save_csv(st,k,frame)
        figure1(st,lc,ls)
        figure2(st,ms)
        figure3(st,sim)
        figure4(st,contact,offsets,fit_mode)
        figure5(st,d5,rho,rhop)
        figures=("F1_sealed_levels","F2_sealed_masks_by_k","F3_sim_mechanism",
                 "F4_contact_signature","F5_sim_vs_real_mask_KTC")
        markdown=make_markdown(t1,t2,t3sum,t3lev,pairs,t4,t5,rho,rhop,contact,
                               figures,raw["primary_result"])
        write_atomic(st/"W0_TABLES.md",markdown.encode("utf-8"))
        # Frozen inputs are rehashed before publishing, detecting changes mid-run.
        for rel,old in INPUT_SHA.items():
            hard(sha256(safe(rel))==old,f"Frozen input changed during W0: {rel}")
        script=Path(__file__)
        script_digest=sha256(script)
        output_hashes={p.relative_to(st).as_posix():sha256(p)
                       for p in sorted(st.rglob("*")) if p.is_file()}
        prov={"status":"W0_COMPLETE", "analysis_type":"frozen_consolidation_plus_descriptive_H2",
              "script_sha256":script_digest,"input_sha256":dict(sorted(INPUT_SHA.items())),
              "output_sha256":output_hashes,"figure_checks":FIGURE_CHECKS,
              "no_inference":True,"no_training":True,"torch_imported":False,
              "evaluationdata_accessed":False,"permutations":PERMS,"permutation_seed":0,
              "real_H2_n_masks":167,"real_H2_n_phantoms":21,
              "real_H2_case_key":["level","phantom"],
              "real_H2_levels":7,"real_H2_phantoms_per_level":3,
              "sim_real_spearman_rho":rho,
              "sim_real_spearman_p":rhop,"warnings":WARNINGS,
              "table_names":["T1","T2","T3","T4","T5"]}
        write_atomic(st/"provenance.json",(json.dumps(prov,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf-8"))
        os.replace(st,ROOT/OUT_REL)
    finally:
        if st.exists():shutil.rmtree(st)
    # Direct post-publication audit (input hashes, output hashes, figure checks).
    audit()
    print("W0_REPORT_BEGIN",flush=True)
    print("status=W0_COMPLETE",flush=True)
    print(f"script_sha8={sha256(Path(__file__))[:8]}",flush=True)
    print(f"inputs={len(INPUT_SHA)} outputs={len(output_hashes)}",flush=True)
    print(f"tables=5 figures=5 data_points_F5=167 permutations={PERMS}",flush=True)
    for k in figures:
        print(f"figure_{k}=PASS:overlap,CI,finite",flush=True)
    print("sealed_raw_access=NO inference=NO training=NO torch=NO",flush=True)
    print(f"warnings={len(WARNINGS)}",flush=True)
    print(f"elapsed_seconds={time.perf_counter()-start:.3f}",flush=True)
    print("W0_REPORT_END",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    hard(not (args.self_test + args.preflight + args.audit)>1,"Only one mode")
    hard(Path.cwd().resolve()==ROOT.resolve(),f"Run from project root {ROOT}")
    if args.self_test:self_test()
    elif args.preflight:
        preflight()
        r=load_all()
        table1(r);table2(r);table3(r)
        _,_,sealed_ms=table4(r,r["descriptor"])
        validate_real_h2_grid(sealed_ms,r["descriptor"])
        contact_data(r)
        log(f"SCHEMA_PREFLIGHT_PASS inputs={len(INPUT_SHA)} G4P=True S=True M0b=True A1=True "
            "sealed_case_grid=7x3 no_new_outputs=True")
    elif args.audit:audit()
    else:run()


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        log("EXECUTION_FAILED " + str(error))
        raise
