"""Figures 2-6 of manuscript W9, from saved REV3 runs only (no training, no inference).

Post hoc, no model selection on sealed data. Usage (project root):
    python 03_scripts/48_w9_figures.py OUT_DIR
OUT_DIR must not exist. Every plotted value is written to a CSV next to the figure.
"""
import hashlib, json, platform, sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from scipy.io import loadmat
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
_g = np.exp(-.5 * (np.subtract.outer(np.arange(256), np.arange(256)) / 80.0) ** 2)
_g[np.abs(np.subtract.outer(np.arange(256), np.arange(256))) > 160] = 0


def scoringFunction(truth, reco):
    """KTC score; the Gaussian window of KTCScoring.ssim is separable, so 1-D products replace convolve2d."""
    norm = _g @ np.ones((256, 256)) @ _g
    f = lambda z: (_g @ z @ _g) / norm

    def ssim(x, y):
        mx, my = f(x), f(y)
        vx, vy, vxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
        return np.mean((2 * mx * my + 1e-4) * (2 * vxy + 9e-4) / ((mx ** 2 + my ** 2 + 1e-4) * (vx + vy + 9e-4)))

    return .5 * sum(ssim((truth == c).astype(float), (reco == c).astype(float)) for c in (1, 2))


OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)
C = ROOT / "04_runs/EAG_REV3_C_eval"
USED, CHECKS = {}, {}
SEEDS = (42, 43, 44)
COL = 3.5


def use(p):
    p = Path(p)
    USED[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def check(name, got, want, tol):
    CHECKS[name] = {"got": float(got), "expected": want, "tol": tol}
    assert abs(got - want) <= tol, f"CHECK FAILED {name}: {got} vs {want}"


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "grid.color": "#D7DEE8",
    "grid.linewidth": 0.55, "axes.axisbelow": True, "svg.fonttype": "none", "pdf.fonttype": 42,
    "lines.linewidth": 1.2, "xtick.major.size": 2.5, "ytick.major.size": 2.5})

ST = {  # label, color, marker, line style
    "S-CA": ("Augmented network", "#0B5CAD", "o", "-"),
    "S-T": ("Channel exclusion", "#7A4B9E", "^", ":"),
    "S-B": ("No augmentation", "#B5781E", "s", "--"),
    "classical": ("Classical", "#B83B3B", "D", "-."),
    "LC": ("Level-conditioned", "#137A63", "v", (0, (4, 1, 1, 1, 1, 1))),
    "IMP": ("Gaussian imputation", "#6B7280", "X", (0, (1, 1))),
    "GA": ("Gain perturbation", "#111827", "h", (0, (6, 1.5)))}


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def scores(model, kind):
    """Per-phantom N0 scores averaged over seeds (networks) for one model."""
    names = ["classical"] if model == "classical" else [f"{model}_s{s}" for s in SEEDS]
    d = []
    for i, n in enumerate(names):
        x = pd.read_csv(use(C / "scores" / n / f"{kind}_scores.csv"), low_memory=False)
        x = x[(x.variant == "N0") & (x.scope == kind)].assign(run=i)
        assert (x.status.astype(str).str.lower() != "failed").all()
        d.append(x)
    d = pd.concat(d)
    assert d.official_ktc_score.notna().all()
    return d


# ---------- Fig. 2: levels ----------
def fig_levels():
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    fig.subplots_adjust(left=.125, right=.99, bottom=.165, top=.85)
    rows = []
    for m, off in (("S-CA", -.24), ("S-T", -.08), ("S-B", .08), ("classical", .24)):
        lab, c, mk, _ = ST[m]
        d = scores(m, "level")
        ph = d.groupby(["level", "phantom"]).official_ktc_score.mean()
        sm = d.groupby(["run", "level"]).official_ktc_score.mean().unstack()
        mean, lo, hi = sm.mean(), sm.min(), sm.max()
        x = np.arange(1, 8) + off
        ax.scatter([l + off for l, _ in ph.index], ph.values, s=5, c=c, alpha=.38, lw=0, zorder=2)
        err = None if m == "classical" else [mean - lo, hi - mean]
        ax.errorbar(x, mean, err, fmt=mk, ms=3.9, color=c, mew=0, elinewidth=1,
                    capsize=2.4, label=lab, zorder=3)
        for L in range(1, 8):
            rows.append([m, L, mean[L], lo[L], hi[L], *[ph[(L, p)] for p in sorted(ph[L].index)]])
    for L in range(1, 7):
        ax.axvline(L + .5, color="#D7DEE8", lw=.55, zorder=0)
    ax.set(xlim=(.5, 7.5), ylim=(0, 1), xticks=range(1, 8), ylabel="KTC score",
           xlabel="Challenge level $L$ (electrodes 1 to 2($L$ − 1) removed)")
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)
    h, l = ax.get_legend_handles_labels()
    fig.legend([x[0] for x in h], l, ncol=2, loc="upper center", bbox_to_anchor=(.55, 1.015),
               handletextpad=.2, columnspacing=1.5, labelspacing=.2)
    t = pd.DataFrame(rows, columns=["model", "level", "mean", "seed_min", "seed_max", "P1", "P2", "P3"])
    t.to_csv(OUT / "fig03_sealed_levels_w9.csv", index=False)
    g = t.set_index(["model", "level"])["mean"]
    check("levels S-CA L1", g["S-CA", 1], .762, .001)
    check("levels S-CA L2", g["S-CA", 2], .847, .001)
    check("levels classical L1", g["classical", 1], .850, .001)
    check("levels S-CA mean", g["S-CA"].mean(), .557, .0006)
    print((g["S-CA"] - g["classical"]).round(3).to_dict())
    save(fig, "fig03_sealed_levels_w9")


# ---------- Fig. 3: gain ----------
def fig_gain():
    fig = plt.figure(figsize=(COL, 3.25))
    a = fig.add_axes([.14, .625, .845, .365])
    b = fig.add_axes([.375, .12, .61, .33])
    d = pd.read_csv(use(ROOT / "04_runs/EAG_REV3_A2_gain/phantom_gain_S_25.csv"))
    assert len(d) == 25
    x = 100 * d.residual_on_current
    sers = (("residual_first_neighbour", "First neighbor", "o", "#0B5CAD", "#0B5CAD"),
            ("residual_second_neighbour", "Second neighbor", "s", "none", "#B5781E"),
            ("residual_far", "Far", "^", "none", "#6B7280"))
    allv = [x.min(), x.max()]
    for col, lab, mk, fc, ec in sers:
        y = 100 * d[col]
        allv += [y.min(), y.max()]
        a.scatter(x, y, s=15 if mk != "o" else 11, marker=mk, facecolors=fc, edgecolors=ec, lw=.85, label=lab, zorder=3)
        check(f"pearson {col}", np.corrcoef(x, y)[0, 1], {"residual_first_neighbour": .997,
              "residual_second_neighbour": .969, "residual_far": .704}[col], .001)
    lim = (np.floor(min(allv)) - .5, np.ceil(max(allv)) + .5)
    a.plot(lim, lim, "--", color="#172033", lw=.9, zorder=2, label="Equal residuals")
    a.set(xlim=(x.min() - .7, x.max() + .7), ylim=lim, xlabel="Residual of on-current channels (%)",
          ylabel="Residual (%)")
    a.grid()
    a.legend(loc="upper left", handletextpad=.3, labelspacing=.2, borderaxespad=.1, handlelength=1.5)
    d[["phantom", "residual_on_current"] + [s[0] for s in sers]].to_csv(OUT / "fig04a_residuals.csv", index=False)

    p = pd.read_csv(use(ROOT / "04_runs/EAG_REV3_D_stats/resume_001/paired_contrasts.csv"))
    p = p[p.variant == "N0"].set_index(["scope", "left", "right"])
    R = (("Augmented − classical", "S-CA", "classical"), ("Gain − no augment.", "GA", "S-B"),
         ("Gain − augmented", "GA", "S-CA"), ("Gain+contact − gain", "GACA", "GA"),
         ("Gain+amplitude − gain", "AMP", "GA"), ("No mask − augmented", "NM", "S-CA"))
    rows = []
    for i, (lab, l, r) in enumerate(R):
        for scope, off, mk, fc, c in (("level", -.17, "o", "#0B5CAD", "#0B5CAD"), ("mask", .17, "s", "white", "#B5781E")):
            q = p.loc[(scope, l, r)]
            b.errorbar(q["mean"], i + off, xerr=[[q["mean"] - q.percentile_lo], [q.percentile_hi - q["mean"]]],
                       fmt=mk, ms=4, color=c, mfc=fc, mew=.9, elinewidth=1.1, capsize=1.8, zorder=3,
                       label=("21 level cases" if scope == "level" else "168 masks") if i == 0 else None)
            rows.append([lab, l, r, scope, q["mean"], q.percentile_lo, q.percentile_hi])
    b.axvline(0, color="#172033", lw=.9, zorder=1)
    b.set(yticks=range(len(R)), ylim=(len(R) - .5, -.5), xlabel="Difference in KTC score")
    b.set_yticklabels([r[0] for r in R])
    b.tick_params(axis="y", length=0)
    b.grid(axis="x")
    b.legend(loc="lower center", bbox_to_anchor=(.5, .97), ncol=2, handletextpad=.2, columnspacing=1.2, borderaxespad=.1)
    t = pd.DataFrame(rows, columns=["row", "left", "right", "scope", "mean", "lo", "hi"])
    t.to_csv(OUT / "fig04b_contrasts.csv", index=False)
    q = t[(t.left == "GA") & (t.right == "S-B") & (t.scope == "level")].iloc[0]
    check("GA-SB mean", q["mean"], .071, .001), check("GA-SB lo", q.lo, .022, .001), check("GA-SB hi", q.hi, .138, .001)
    fig.text(.005, .985, "(a)", weight="bold", va="top")
    fig.text(.005, .50, "(b)", weight="bold", va="top")
    save(fig, "fig04_gain_mechanism_w9")


# ---------- Fig. 4: masks by k ----------
def fig_masks():
    fig, axs = plt.subplots(2, 1, figsize=(COL, 3.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.125, right=.99, bottom=.125, top=.815, hspace=.2)
    rng = np.random.default_rng(42)
    boot = rng.integers(0, 21, (10000, 21))
    rows = []
    for j, m in enumerate(("S-CA", "GA", "S-B", "classical", "LC", "IMP")):
        lab, c, mk, ls = ST[m]
        d = scores(m, "mask")
        d = d[d.k > 0]
        for ax, fam, name in ((axs[0], ("C", "R"), "seen"), (axs[1], ("D", "P"), "unseen")):
            t = d[d.family.isin(fam)].groupby(["key", "k"]).official_ktc_score.mean().unstack()
            assert len(t) == 21 and t.notna().all().all()
            mean = t.mean()
            lo, hi = np.percentile(t.values[boot].mean(1), (2.5, 97.5), axis=0)
            ax.errorbar(np.asarray(t.columns, float) + (j - 2.5) * .17, mean, [mean - lo, hi - mean], color=c, marker=mk,
                        ls=ls, ms=3.8, mec="white", mew=.4, elinewidth=.75, capsize=0, lw=1.1, label=lab, zorder=3 + (m == "S-CA"))
            rows += [[m, name, k, mean[k], lo[i], hi[i]] for i, k in enumerate(t.columns)]
    for ax, title in zip(axs, ("(a) Families used in training (C, R)", "(b) Families not used in training (D, P)")):
        ax.set_title(title, loc="left", pad=2, weight="bold")
        ax.set(ylim=(0, .8), yticks=np.arange(0, .81, .2), ylabel="KTC score", xticks=range(2, 13, 2), xlim=(1.3, 12.7))
        ax.grid(axis="y")
    axs[1].set_xlabel("Number $k$ of lost electrodes")
    h, l = axs[0].get_legend_handles_labels()
    h = [x[0] for x in h]
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(.55, 1.008), columnspacing=1.5, handlelength=2.8,
               handletextpad=.4, labelspacing=.15)
    t = pd.DataFrame(rows, columns=["model", "families", "k", "mean", "lo", "hi"])
    t.to_csv(OUT / "fig06_sealed_masks_by_k_w9.csv", index=False)
    g = t.set_index(["model", "families", "k"])["mean"]
    check("S-CA unseen k12", g["S-CA", "unseen", 12], .453, .001)
    check("classical unseen k12", g["classical", "unseen", 12], .452, .001)
    save(fig, "fig06_sealed_masks_by_k_w9")


# ---------- Fig. 5: simulated vs measured ----------
def fig_simreal():
    key = ["mask_id", "family", "k", "N_valid"]
    f = lambda p: (lambda d: d[(d.model == "S-CA") & (d.variant == "N0")].groupby(key).mean_ktc.mean())(pd.read_csv(use(C / p)))
    d = pd.concat({"sim": f("sim_aggregate.csv"), "real": f("mask_aggregate.csv")}, axis=1, join="inner").reset_index()
    d = d[d.N_valid > 0]
    assert len(d) == 167
    for c in ("sim", "real"):
        d[c + "_c"] = d[c] - d.groupby("k")[c].transform("mean")
    r1, r2 = spearmanr(d.sim, d.real)[0], spearmanr(d.sim_c, d.real_c)[0]
    check("rho pooled", r1, .92, .005), check("rho within k", r2, .37, .005)
    d.to_csv(OUT / "fig05_sim_vs_measured_masks_w9.csv", index=False)
    ks = sorted(d.k.unique())
    cmap = ListedColormap(plt.cm.viridis(np.linspace(0, .93, len(ks))))
    norm = BoundaryNorm(np.arange(len(ks) + 1) - .5, len(ks))
    fig = plt.figure(figsize=(COL, 2.05))
    a, b = fig.add_axes([.115, .185, .365, .60]), fig.add_axes([.62, .185, .365, .60])
    kw = dict(c=d.k.map({k: i for i, k in enumerate(ks)}), cmap=cmap, norm=norm, s=9, lw=.25, edgecolors="white", zorder=3)
    s = a.scatter(d.sim, d.real, **kw)
    b.scatter(d.sim_c, d.real_c, **kw)
    a.plot([0, 1], [0, 1], "--", color="#172033", lw=.9, zorder=2)
    a.set(xlim=(.24, .9), ylim=(.24, .7), xticks=(.4, .6, .8), yticks=(.3, .4, .5, .6, .7), xlabel="Simulated score", ylabel="Measured score")
    print("ranges", d[["sim", "real", "sim_c", "real_c"]].agg(["min", "max"]).round(3).to_dict())
    assert d.sim.between(.24, .9).all() and d.real.between(.24, .7).all()
    assert d.sim_c.between(-.38, .13).all() and d.real_c.between(-.23, .12).all()
    b.set(xlim=(-.38, .13), ylim=(-.23, .12), xticks=(-.3, -.2, -.1, 0, .1), yticks=(-.2, -.1, 0, .1), xlabel="Simulated, centered", ylabel="Measured, centered")
    b.yaxis.labelpad = 1
    b.axhline(0, color="#172033", lw=.6), b.axvline(0, color="#172033", lw=.6)
    for ax, t, r in ((a, "(a)", r1), (b, "(b)", r2)):
        ax.grid()
        ax.text(0, 1.03, t, weight="bold", transform=ax.transAxes, va="bottom")
        ax.text(1, 1.03, rf"$\rho$ = {r:.2f}", transform=ax.transAxes, va="bottom", ha="right")
    cax = fig.add_axes([.30, .925, .50, .045])
    cb = fig.colorbar(s, cax=cax, orientation="horizontal", ticks=range(len(ks)))
    cb.ax.set_xticklabels([str(int(k)) for k in ks])
    cb.ax.tick_params(length=0, pad=1.5)
    cb.outline.set_linewidth(.5)
    fig.text(.285, .947, "Lost electrodes $k$", ha="right", va="center", fontsize=7.5)
    save(fig, "fig05_sim_vs_measured_masks_w9")


# ---------- Fig. 6: gallery ----------
def fig_gallery():
    gt = lambda k: np.asarray(loadmat(use(ROOT / "01_data_real/REAL03_KTC2023/EvaluationData/EvaluationData/GroundTruths"
                                          / f"level_{k[1]}" / f"{k[4]}_true.mat"))["truth"]).astype(int)
    masks = {m["id"]: m for m in json.loads(use(ROOT / "04_runs/EAG_S02_masks_A1/mask_battery_v1.json").read_text("utf-8"))["masks"]}
    meth = (("classical", "classical"), ("S-B", "S-B_s42"), ("S-CA", "S-CA_s42"))
    ids = np.load(use(C / "predictions/classical/L1_P1.npz"))["mask_ids"].astype(str)
    pick = {f: min(i for i in ids if masks[i]["family"] == f and masks[i]["k"] == 6) for f in "DP"}
    print("gallery masks", pick, [masks[i]["E_off"] for i in pick.values()])
    cases = [("L1_P1", None), ("L4_P1", None), ("L7_P1", None), ("L1_P3", None), ("L1_P1", pick["D"]), ("L1_P1", pick["P"])]
    heads = ["L1 P1", "L4 P1", "L7 P1", "L1 P3*", "D, $k$ = 6", "P, $k$ = 6"]
    cm = ListedColormap(["white", "#0B5CAD", "#F2A93B"])
    W, H = COL, 2.57
    fig = plt.figure(figsize=(W, H))
    x0, cell, gap = .345, .505, .02
    tw = np.linspace(0, 2 * np.pi, 200)
    rows = []

    def panel(img, r, c, lost=()):
        y = H - .20 - r * .60 - cell
        ax = fig.add_axes([(x0 + c * (cell + gap)) / W, y / H, cell / W, cell / H])
        ax.imshow(img, cmap=cm, vmin=0, vmax=2, interpolation="nearest", extent=(-1, 1, -1, 1))
        ax.plot(np.cos(tw), np.sin(tw), color="#172033", lw=.6)
        for e in lost:  # electrode 1 at the top, counterclockwise (checked against measured data)
            t = np.pi / 2 + (e - 1) * 2 * np.pi / 32
            ax.plot([1.0 * np.cos(t), 1.15 * np.cos(t)], [1.0 * np.sin(t), 1.15 * np.sin(t)], color="black", lw=1.3, solid_capstyle="butt")
        ax.set(xlim=(-1.17, 1.17), ylim=(-1.17, 1.17))
        ax.axis("off")
        return (x0 + c * (cell + gap) + cell / 2) / W, y / H

    for c, (key, mid) in enumerate(cases):
        L = int(key[1])
        lost = masks[mid]["E_off"] if mid else range(1, 2 * (L - 1) + 1)
        T = gt(key)
        x, _ = panel(T, 0, c, lost)
        fig.text(x, (H - .015) / H, heads[c], ha="center", va="top", fontsize=7.5)
        for r, (m, run) in enumerate(meth, 1):
            z = np.load(use(C / "predictions" / run / f"{key}.npz"))
            v = list(z["variants"].astype(str)).index("N0")
            P = z["mask_predictions"][v, list(z["mask_ids"].astype(str)).index(mid)] if mid else z["level_predictions"][v]
            kind = "mask" if mid else "level"
            s = pd.read_csv(use(C / "scores" / run / f"{kind}_scores.csv"), low_memory=False)
            s = s[(s.variant == "N0") & (s.key == key) & (s.scope == kind)]
            s = s[s.mask_id == mid] if mid else s
            assert len(s) == 1
            val = float(s.official_ktc_score.iloc[0])
            check(f"rescore {run} {key} {mid}", scoringFunction(T, P.astype(int)), val, 1e-6)
            x, y = panel(P, r, c)
            fig.text(x, y + .012, f"{val:.2f}", ha="center", va="top", fontsize=7.5)
            rows.append([key, mid or "", run, val])
    for r, t in enumerate(("Ground\ntruth", "Classical", "No aug-\nmentation", "Augmented\nnetwork")):
        fig.text(.17 / W, (H - .20 - r * .60 - cell / 2) / H, t, rotation=90, ha="center", va="center", fontsize=7.5, linespacing=.95)
    pd.DataFrame(rows, columns=["key", "mask_id", "run", "ktc"]).to_csv(OUT / "fig07_gallery_w9.csv", index=False)
    save(fig, "fig07_gallery_w9")


# ---------- paired intervals, errors in mm ----------
def mm():
    d = pd.read_csv(use(ROOT / "04_runs/EAG_REV3_A3_metric/per_prediction_per_class.csv"))
    d = d[d["class"].astype(str) == "union"]
    boot = np.random.default_rng(42).integers(0, 21, (10000, 21))
    rows = []
    for col in ("centroid_error_mm", "chamfer_mm"):
        t = d.pivot(index="case", columns="method", values=col)
        assert t.shape == (21, 7) and t.notna().all().all()
        n = t[[f"S-CA_s{s}" for s in SEEDS]].mean(axis=1)
        x = (n - t.classical).to_numpy()
        lo, hi = np.percentile(x[boot].mean(1), (2.5, 97.5))
        rows.append([col, n.mean(), t.classical.mean(), x.mean(), lo, hi, int((x < 0).sum()), 21])
    t = pd.DataFrame(rows, columns=["metric", "network", "classical", "difference", "lo", "hi", "n_network_better", "n"])
    t.to_csv(OUT / "mm_contrasts.csv", index=False)
    print(t.round(2).to_string())


for f in (fig_levels, fig_gain, fig_masks, fig_simreal, fig_gallery, mm):
    f()
    print("done", f.__name__, flush=True)
(OUT / "provenance.json").write_text(json.dumps({
    "utc": datetime.now(timezone.utc).isoformat(), "host_os": platform.platform(), "status": "PASS",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "note": "post hoc (REV3), no model selection on sealed data; bootstrap 10000, seed 42", "checks": CHECKS, "inputs": USED,
    "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir())}}, indent=1), encoding="utf-8")
print("PASS", len(CHECKS), "checks")
