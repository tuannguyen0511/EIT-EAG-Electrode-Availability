
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_runs/EAG_S07_G3"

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
FAMILIES = ["C", "D", "P", "R"]


def hard(cond, msg):
    if not cond:
        raise RuntimeError("HARD_STOP: " + str(msg))


def safe_path(relative):
    p = (ROOT / relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()), f"Outside repository: {relative}")
    hard(
        not any(
            x.lower().startswith("evaluationdata") or
            x.lower() == "sim_ktc32_v2"
            for x in p.parts
        ),
        f"Forbidden path: {relative}",
    )
    return p


def sha256(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(relative, expected):
    p = safe_path(relative)
    hard(p.is_file(), f"Missing input: {relative}")
    actual = sha256(p)
    hard(actual == expected, f"SHA256 mismatch: {relative}: {actual}")
    return actual


def preflight():
    hashes = {rel: verify(rel, digest) for rel, digest in EXPECTED.items()}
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
    hashes[str(closure.relative_to(ROOT))] = sha256(closure)

    registry = safe_path("RUN_REGISTRY.md")
    hard(registry.is_file(), "RUN_REGISTRY.md missing")
    text = registry.read_text(encoding="utf-8")
    import re
    hard(
        any(
            EXPECTED["06_prereg/PILOT_GATES_AMENDMENT_D9.md"]
            in text[m.start():m.start() + 1600]
            for m in re.finditer(r"\bD-9\b", text)
        ),
        "D-9 is not verifiably recorded in RUN_REGISTRY.md",
    )
    hashes["RUN_REGISTRY.md"] = sha256(registry)
    return hashes


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else str(x)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="",
            dir=path.parent, prefix=path.name + ".", suffix=".tmp",
            delete=False
        ) as f:
            name = f.name
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def write_json(path, data):
    atomic_text(path, json.dumps(
        clean(data), ensure_ascii=False, indent=2, allow_nan=False
    ) + "\n")


def write_csv(path, frame):
    atomic_text(path, frame.to_csv(index=False))


def save_figure(fig, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.stem + ".",
        suffix=".png", delete=False
    ) as f:
        temp = Path(f.name)
    try:
        fig.savefig(temp, format="png", dpi=300, bbox_inches="tight")
        os.replace(temp, path)
    finally:
        plt.close(fig)
        temp.unlink(missing_ok=True)


def read_parquet(relative):
    return pd.read_parquet(safe_path(relative))


def require_columns(df, columns, name):
    missing = set(columns) - set(df.columns)
    hard(not missing, f"{name} missing columns: {sorted(missing)}")


def load_joined(relative, n_samples, n_rows, oed):
    df = read_parquet(relative)
    cols = [
        "sample_id", "canonical_mask_id", "family", "k",
        "N_valid", "N_inj", "score_ktc"
    ]
    require_columns(df, cols, relative)
    hard(len(df) == n_rows, f"{relative}: wrong row count")
    hard(df["sample_id"].nunique() == n_samples, "Wrong sample count")
    hard(df["canonical_mask_id"].nunique() == 168, "Wrong unique mask count")
    hard(
        not df.duplicated(["sample_id", "canonical_mask_id"]).any(),
        "Duplicate sample/canonical mask pairs",
    )
    hard(
        df.groupby("sample_id")["canonical_mask_id"].nunique().eq(168).all(),
        "Incomplete sample × mask grid",
    )
    hard(df["score_ktc"].notna().all(), "Missing KTC scores")
    hard(np.isfinite(df["score_ktc"].to_numpy(dtype=float)).all(),
         "Nonfinite KTC scores")

    od = oed.rename(columns={
        "id": "canonical_mask_id",
        "family": "oed_family",
        "k": "oed_k",
        "N_valid": "oed_N_valid",
        "N_inj": "oed_N_inj",
    })
    df = df.merge(od, on="canonical_mask_id", how="left", validate="many_to_one")
    hard(df[["OED_A", "OED_D"]].notna().all().all(), "Missing OED values")
    hard(
        np.isfinite(df[["OED_A", "OED_D"]].to_numpy(dtype=float)).all(),
        "Nonfinite OED values",
    )
    hard((df["OED_A"] > 0).all(), "Nonpositive OED_A for log transform")
    for a, b in [
        ("family", "oed_family"), ("k", "oed_k"),
        ("N_valid", "oed_N_valid"), ("N_inj", "oed_N_inj")
    ]:
        hard(df[a].eq(df[b]).all(), f"OED identity mismatch: {a}")
    hard(set(df["family"]) == set(FAMILIES), "Unexpected family labels")
    hard(set(df["k"]).issubset({0, 2, 4, 6, 8, 10, 12}),
         "Unexpected electrode-loss k")
    return df.drop(columns=[
        "oed_family", "oed_k", "oed_N_valid", "oed_N_inj"
    ])


def zscore(values, name):
    x = np.asarray(values, dtype=float)
    mu = x.mean()
    sd = x.std(ddof=0)
    hard(np.isfinite(sd) and sd > 0, f"Zero/nonfinite SD: {name}")
    return (x - mu) / sd


def add_covariates(df):
    d = df.copy()
    d["N_valid_z"] = zscore(d["N_valid"], "N_valid")
    d["logA_z"] = zscore(np.log(d["OED_A"]), "log OED_A")
    d["D_z"] = zscore(d["OED_D"], "OED_D")
    d["rawA_z"] = zscore(d["OED_A"], "raw OED_A")
    d["N_inj_z"] = zscore(d["N_inj"], "N_inj")
    return d


def bootstrap_range(values, rng, iterations=10000):
    n = len(values)
    estimates = np.empty(iterations, dtype=float)
    for start in range(0, iterations, 128):
        count = min(128, iterations - start)
        idx = rng.integers(0, n, size=(count, n))
        means = values[idx].mean(axis=1)
        estimates[start:start + count] = np.ptp(means, axis=1)
    return np.percentile(estimates, [2.5, 97.5])


def g3a_analysis(df, label):
    rng = np.random.default_rng(20261024)
    rows = []
    raw_p = []

    for k in [6, 8, 10]:
        t = (
            df.loc[df["k"] == k]
            .groupby(["sample_id", "family"])["score_ktc"]
            .mean()
            .unstack("family")
            .reindex(columns=FAMILIES)
        )
        hard(t.shape == (600, 4), f"{label}: invalid T_{k} shape")
        hard(t.notna().all().all(), f"{label}: incomplete T_{k}")

        values = t.to_numpy(dtype=float)
        means = values.mean(axis=0)
        statistic, p = stats.friedmanchisquare(
            *(values[:, i] for i in range(4))
        )
        hard(np.isfinite(statistic) and np.isfinite(p),
             f"{label}: invalid Friedman test k={k}")
        lo, hi = bootstrap_range(values, rng)
        row = {
            "k": k,
            **{f"mean_{family}": float(means[i])
               for i, family in enumerate(FAMILIES)},
            "range": float(np.ptp(means)),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "friedman_stat": float(statistic),
            "p": float(p),
        }
        rows.append(row)
        raw_p.append(float(p))

    adjusted = multipletests(raw_p, method="holm")[1]
    for row, p_holm in zip(rows, adjusted):
        row["p_Holm"] = float(p_holm)
        row["pass_k"] = bool(p_holm < 0.01 and row["range"] >= 0.02)
        print(
            f"{label}_K={row['k']} "
            f"p_Holm={p_holm:.12g} "
            f"range={row['range']:.12g} "
            f"CI=[{row['ci_low']:.12g},{row['ci_high']:.12g}] "
            f"PASS={row['pass_k']}",
            flush=True,
        )
    return rows, sum(x["pass_k"] for x in rows) >= 2


def fit_mixed(formula, data, label):
    attempts = []
    for method in [None, "lbfgs", "bfgs", "powell"]:
        method_name = "default" if method is None else method
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = smf.mixedlm(
                    formula, data, groups=data["sample_id"]
                )
                kwargs = {"reml": False, "disp": False}
                if method is not None:
                    kwargs["method"] = method
                result = model.fit(**kwargs)

            notes = [str(w.message) for w in caught]
            attempts.append({
                "method": method_name,
                "converged": bool(result.converged),
                "warnings": notes,
            })
            if result.converged and np.isfinite(result.llf):
                return result, {
                    "method": method_name,
                    "attempts": attempts,
                }
        except Exception as exc:
            attempts.append({
                "method": method_name,
                "error": f"{type(exc).__name__}: {exc}",
            })

    hard(False, f"{label}: no converged mixed model: {attempts}")


def marginal_r2(result):
    fixed = result.model.exog @ np.asarray(result.fe_params)
    vf = float(np.var(fixed, ddof=0))
    vr = float(result.cov_re.iloc[0, 0])
    ve = float(result.scale)
    hard(
        np.isfinite([vf, vr, ve]).all() and
        vf >= 0 and vr >= -1e-10 and ve > 0,
        "Invalid mixed-model variance components",
    )
    vr = max(0.0, vr)
    return vf / (vf + vr + ve)


def vif_values(result):
    x = np.asarray(result.model.exog, dtype=float)
    names = list(result.model.exog_names)
    output = {}
    for i, name in enumerate(names):
        if name == "Intercept":
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output[name] = float(variance_inflation_factor(x, i))
        except Exception as exc:
            output[name] = f"NOT AVAILABLE: {exc}"
    return output


def mixed_suite(data, label, raw_a=False, extra=False):
    d = add_covariates(data)
    a_term = "rawA_z" if raw_a else "logA_z"
    adjustment = " + N_inj_z + hub_loss" if extra else ""
    base_formula = "score_ktc ~ C(k) + N_valid_z" + adjustment

    base, base_meta = fit_mixed(base_formula, d, label + "_BASE")
    base_r2 = marginal_r2(base)

    fits = {}
    rows = []
    pvals = []
    summaries = [
        f"## {label} BASE\nFormula: {base_formula}\n"
        f"Optimizer: {base_meta['method']}\n{base.summary()}\n"
    ]

    for descriptor, term in [("A", a_term), ("D", "D_z")]:
        formula = base_formula + " + " + term
        result, meta = fit_mixed(formula, d, label + "_" + descriptor)
        fits[descriptor] = result
        lr_raw = 2.0 * (float(result.llf) - float(base.llf))
        hard(lr_raw >= -1e-6, f"{label}: negative LRT beyond tolerance")
        lr = max(0.0, lr_raw)
        p = float(stats.chi2.sf(lr, 1))
        r2 = marginal_r2(result)
        row = {
            "descriptor": descriptor,
            "term": term,
            "formula": formula,
            "lr": lr,
            "lr_raw": lr_raw,
            "df": 1,
            "p": p,
            "r2_baseline": base_r2,
            "r2_extended": r2,
            "delta_r2_m": r2 - base_r2,
            "beta_N_valid_z": float(result.fe_params["N_valid_z"]),
            "se_N_valid_z": float(result.bse["N_valid_z"]),
            "beta_descriptor": float(result.fe_params[term]),
            "se_descriptor": float(result.bse[term]),
            "vif": vif_values(result),
            "optimizer": meta["method"],
            "optimizer_attempts": meta["attempts"],
            "baseline_optimizer": base_meta["method"],
        }
        rows.append(row)
        pvals.append(p)
        summaries.append(
            f"## {label} EXTENDED {descriptor}\nFormula: {formula}\n"
            f"Optimizer: {meta['method']}\n{result.summary()}\n"
        )

    adjusted = multipletests(pvals, method="holm")[1]
    for row, p_holm in zip(rows, adjusted):
        row["p_Holm"] = float(p_holm)
        row["pass_descriptor"] = bool(
            p_holm < 0.01 and row["delta_r2_m"] >= 0.05
        )
        print(
            f"{label}_{row['descriptor']} "
            f"LRT_p={row['p']:.12g} "
            f"p_Holm={p_holm:.12g} "
            f"delta_R2m={row['delta_r2_m']:.12g} "
            f"PASS={row['pass_descriptor']}",
            flush=True,
        )

    return {
        "rows": rows,
        "pass": any(row["pass_descriptor"] for row in rows),
        "baseline_optimizer": base_meta,
        "summaries": "\n".join(summaries),
        "fits": fits,
        "data": d,
    }


def public_suite(suite):
    return {
        "rows": suite["rows"],
        "pass": suite["pass"],
        "baseline_optimizer": suite["baseline_optimizer"],
    }


def write_suite_csv(path, suite):
    rows = []
    for r in suite["rows"]:
        rows.append({
            k: v for k, v in r.items()
            if k not in {"vif", "optimizer_attempts"}
        } | {
            "vif_json": json.dumps(clean(r["vif"])),
            "optimizer_attempts_json": json.dumps(
                clean(r["optimizer_attempts"])
            ),
        })
    write_csv(path, pd.DataFrame(rows))


def exploratory_e3(data, battery):
    masks = {m["id"]: m for m in battery["masks"]}
    hubs = {1, 9, 17, 25}
    canonical = set(data["canonical_mask_id"])
    hard(canonical.issubset(masks), "E3 canonical mask missing from battery")
    loss = {
        mid: len(hubs.intersection(set(masks[mid]["E_off"])))
        for mid in canonical
    }
    d = data.copy()
    d["hub_loss"] = d["canonical_mask_id"].map(loss).astype(float)
    return mixed_suite(d, "E3_EXPLORATORY", extra=True)


def bootstrap_paired(values, rng):
    n = len(values)
    means = np.empty(10000, dtype=float)
    for start in range(0, 10000, 256):
        count = min(256, 10000 - start)
        idx = rng.integers(0, n, size=(count, n))
        means[start:start + count] = values[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def exploratory_e5(b0, classical):
    ids = set(classical["sample_id"])
    hard(len(ids) == 200, "E5 requires 200 classical samples")
    hard(ids.issubset(set(b0["sample_id"])), "E5 sample ID mismatch")

    keys = ["sample_id", "k", "family"]
    b = (
        b0[b0["sample_id"].isin(ids)]
        .groupby(keys)["score_ktc"].mean()
        .rename("b0")
        .reset_index()
    )
    c = (
        classical.groupby(keys)["score_ktc"].mean()
        .rename("classical")
        .reset_index()
    )
    joined = b.merge(c, on=keys, how="outer",
                     validate="one_to_one", indicator=True)
    hard(joined["_merge"].eq("both").all(), "E5 paired group mismatch")
    joined["difference"] = joined["b0"] - joined["classical"]

    rng = np.random.default_rng(20261025)
    rows = []
    for (k, family), group in joined.groupby(["k", "family"]):
        hard(len(group) == 200, f"E5 incomplete group {k}/{family}")
        lo, hi = bootstrap_paired(
            group["difference"].to_numpy(dtype=float), rng
        )
        rows.append({
            "k": int(k),
            "family": family,
            "n_samples": len(group),
            "b0_mean": float(group["b0"].mean()),
            "classical_mean": float(group["classical"].mean()),
            "paired_difference_mean": float(group["difference"].mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
        })
    return rows


def figure_f1(b0):
    grouped = (
        b0.groupby(["sample_id", "family", "k"])["score_ktc"]
        .mean().reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for family in FAMILIES:
        xs, ys, low, high = [], [], [], []
        for k, group in grouped[grouped["family"] == family].groupby("k"):
            values = group["score_ktc"].to_numpy(dtype=float)
            n = len(values)
            mean = float(values.mean())
            half = (
                float(stats.t.ppf(0.975, n - 1))
                * float(values.std(ddof=1)) / np.sqrt(n)
            ) if n > 1 else 0.0
            xs.append(int(k))
            ys.append(mean)
            low.append(mean - half)
            high.append(mean + half)
        order = np.argsort(xs)
        x = np.asarray(xs)[order]
        y = np.asarray(ys)[order]
        ax.plot(x, y, marker="o", label=family)
        ax.fill_between(
            x, np.asarray(low)[order],
            np.asarray(high)[order], alpha=0.15
        )
    ax.set(xlabel="Lost electrodes, k", ylabel="Mean KTC score",
           title="B0 score by mask family (95% t CI over samples)")
    ax.legend(title="Family")
    ax.grid(alpha=0.2)
    save_figure(fig, OUT / "fig_score_vs_k_by_family.png")


def figure_f2(b0):
    masks = (
        b0.groupby("canonical_mask_id", as_index=False)
        .agg(score=("score_ktc", "mean"),
             N_valid=("N_valid", "first"),
             family=("family", "first"))
    )
    hard(len(masks) == 168, "F2 requires 168 physical masks")
    fig, ax = plt.subplots(figsize=(8, 5))
    for family in FAMILIES:
        d = masks[masks["family"] == family]
        ax.scatter(d["N_valid"], d["score"], s=26,
                   alpha=0.7, label=family)
    m121 = masks[masks["canonical_mask_id"] == "M121"]
    hard(len(m121) == 1, "M121 missing")
    ax.annotate(
        "M121", (float(m121["N_valid"].iloc[0]),
                 float(m121["score"].iloc[0])),
        xytext=(12, 12), textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
    )
    ax.set(xlabel="N_valid", ylabel="Mean B0 KTC score",
           title="B0 mask-level scores (168 unique masks)")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, OUT / "fig_score_vs_Nvalid.png")


def figure_f3(suite):
    result = suite["fits"]["A"]
    data = suite["data"]
    names = list(result.model.exog_names)
    idx = names.index("logA_z")
    xmat = np.asarray(result.model.exog, dtype=float)
    beta = np.asarray(result.fe_params, dtype=float)
    x = xmat[:, idx]
    y = data["score_ktc"].to_numpy(dtype=float)
    other_fixed = xmat @ beta - x * beta[idx]
    partial_y = y - other_fixed

    rng = np.random.default_rng(20261030)
    chosen = rng.choice(len(x), size=min(5000, len(x)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x[chosen], partial_y[chosen], s=4, alpha=0.12)
    grid = np.linspace(float(x.min()), float(x.max()), 200)
    ax.plot(grid, beta[idx] * grid, color="red", lw=2,
            label=f"Extended A fixed slope = {beta[idx]:.5g}")
    ax.set(
        xlabel="log(OED_A), z-score",
        ylabel="Score minus other fixed-effect contributions",
        title="Component-plus-residual plot, Extended A",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, OUT / "fig_partial_logOEDA.png")


def main():
    start_utc = utc_now()
    clock = time.perf_counter()
    hashes = preflight()

    hard(not OUT.exists(), f"Run folder already exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=False)
    status = "HARD_STOP"
    error = None

    try:
        oed = read_parquet("04_runs/EAG_S04_oed/oed_battery_v1.parquet")
        require_columns(
            oed, ["id", "family", "k", "N_valid", "N_inj",
                  "OED_A", "OED_D"], "OED"
        )
        hard(len(oed) == 196 and oed["id"].is_unique,
             "OED table must contain 196 unique IDs")

        b0 = load_joined(
            "04_runs/EAG_S06_eval_seed42/scores_unique.parquet",
            600, 100800, oed
        )
        hard(
            b0["seed"].astype(str).eq("42").all(),
            "B0 seed must equal 42",
        )
        classical = load_joined(
            "04_runs/EAG_S08_classical/scores_unique.parquet",
            200, 33600, oed
        )
        hard(
            classical["seed"].astype(str).eq("classical").all(),
            "Classical seed label mismatch",
        )

        battery = json.loads(
            safe_path(
                "04_runs/EAG_S02_masks_A1/mask_battery_v1.json"
            ).read_text(encoding="utf-8")
        )
        hard(len(battery["masks"]) == 196, "Invalid mask battery")

        # Confirmatory analyses
        g3a_rows, g3a_pass = g3a_analysis(b0, "G3A")
        write_csv(OUT / "g3a.csv", pd.DataFrame(g3a_rows))

        g3b = mixed_suite(b0, "G3B")
        write_suite_csv(OUT / "g3b.csv", g3b)
        atomic_text(OUT / "g3b_models.txt", g3b["summaries"])

        g3b_pass = bool(g3b["pass"])
        g3_pass = bool(g3a_pass and g3b_pass)
        result = {
            "analysis": "CONFIRMATORY",
            "n_rows": 100800,
            "n_samples": 600,
            "n_unique_masks": 168,
            "g3a": {
                "rows": g3a_rows,
                "pass": bool(g3a_pass),
                "required_k_passes": 2,
            },
            "g3b": public_suite(g3b),
            "g3a_pass": bool(g3a_pass),
            "g3b_pass": g3b_pass,
            "g3_pass": g3_pass,
        }
        write_json(OUT / "g3_result.json", result)
        print(f"G3A_PASS={g3a_pass}", flush=True)
        print(f"G3B_PASS={g3b_pass}", flush=True)
        print(f"G3_PASS={g3_pass}", flush=True)

        # Exploratory analyses never change the confirmatory result.
        no_m121 = b0[b0["canonical_mask_id"] != "M121"].copy()
        e1a_rows, e1a_pass = g3a_analysis(no_m121, "E1_EXPLORATORY_G3A")
        e1b = mixed_suite(no_m121, "E1_EXPLORATORY_G3B")
        write_csv(OUT / "exploratory_e1_g3a.csv",
                  pd.DataFrame(e1a_rows))
        write_suite_csv(OUT / "exploratory_e1_g3b.csv", e1b)

        e2 = mixed_suite(b0, "E2_EXPLORATORY", raw_a=True)
        write_suite_csv(OUT / "exploratory_e2_g3b.csv", e2)

        e3 = exploratory_e3(b0, battery)
        write_suite_csv(OUT / "exploratory_e3_g3b.csv", e3)

        e4 = mixed_suite(classical, "E4_EXPLORATORY")
        write_suite_csv(OUT / "exploratory_e4_g3b.csv", e4)

        e5 = exploratory_e5(b0, classical)
        write_csv(OUT / "exploratory_e5_paired.csv", pd.DataFrame(e5))
        print(f"E5_EXPLORATORY_GROUPS={len(e5)}", flush=True)

        m121 = classical[
            classical["canonical_mask_id"] == "M121"
        ]["score_ktc"]
        hard(len(m121) == 200, "E6 requires 200 M121 rows")
        e6 = {
            "n": len(m121),
            "mean": float(m121.mean()),
            "median": float(m121.median()),
            "min": float(m121.min()),
            "max": float(m121.max()),
        }
        print(f"E6_EXPLORATORY_M121_MEAN={e6['mean']:.12g}",
              flush=True)

        exploratory = {
            "label": "EXPLORATORY",
            "used_for_gate_decision": False,
            "E1": {
                "label": "EXPLORATORY",
                "removed_mask": "M121",
                "g3a": {"rows": e1a_rows, "pass": bool(e1a_pass)},
                "g3b": public_suite(e1b),
            },
            "E2": {
                "label": "EXPLORATORY",
                "transformation": "z(OED_A), not log",
                "g3b": public_suite(e2),
            },
            "E3": {
                "label": "EXPLORATORY",
                "covariates": ["N_inj_z", "hub_loss"],
                "g3b": public_suite(e3),
            },
            "E4": {
                "label": "EXPLORATORY",
                "population": "classical, 200 samples",
                "g3b": public_suite(e4),
            },
            "E5": {
                "label": "EXPLORATORY",
                "paired_groups": e5,
                "bootstrap_seed": 20261025,
            },
            "E6": {
                "label": "EXPLORATORY",
                "M121": e6,
            },
        }
        write_json(OUT / "exploratory.json", exploratory)

        figure_f1(b0)
        figure_f2(b0)
        figure_f3(g3b)

        status = "COMPLETE"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if str(exc).startswith("HARD_STOP:"):
            raise
        raise RuntimeError("HARD_STOP: " + error) from exc
    finally:
        outputs = {
            p.name: sha256(p)
            for p in OUT.iterdir()
            if p.is_file() and p.name != "provenance.json"
        }
        provenance = {
            "status": status,
            "error": error,
            "script": str(Path(__file__).relative_to(ROOT)),
            "script_sha256": sha256(__file__),
            "input_sha256": hashes,
            "output_sha256": outputs,
            "versions": {
                "python": __import__("sys").version,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "statsmodels": statsmodels.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "start_utc": start_utc,
            "end_utc": utc_now(),
            "wall_seconds": time.perf_counter() - clock,
        }
        write_json(OUT / "provenance.json", provenance)

    print(f"G3_PROVENANCE_SHA256={sha256(OUT / 'provenance.json')}")
    print("G3_EXECUTION_COMPLETE")


if __name__ == "__main__":
    main()
