"""Post hoc: phantom- and mask-resampled intervals for two W9 association results (CSV only).
1) Spearman rho of mask means (sim vs measured), pooled and centered within k.
2) Slope of the score on the largest angular gap (network, classical, difference), adjusted for
   C(k), N_valid, OED_D, by least squares on mask means.
Usage: python 03_scripts/49_w9_association_ci.py OUT_DIR  (must not exist)"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "04_runs/EAG_REV3_C_eval"; used = {}
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True)
def rd(p):
    used[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest(); return pd.read_csv(p, low_memory=False)
def mat(runs):
    o = []
    for r in runs:
        d = rd(C / "scores" / r / "mask_scores.csv"); d = d[(d.variant == "N0") & (d["scope"] == "mask")]
        o.append(d.pivot(index="key", columns="mask_id", values="official_ktc_score"))
    return sum(o) / len(o)
net, cla = mat([f"S-CA_s{s}" for s in (42, 43, 44)]), mat(["classical"])
s = rd(C / "sim_aggregate.csv"); s = s[(s.model == "S-CA") & (s.variant == "N0")]
info = s.groupby("mask_id").agg(sim=("mean_ktc", "mean"), k=("k", "first"), N=("N_valid", "first"))
de = rd(ROOT / "04_runs/EAG_REV3_D_stats/resume_001/mask_descriptors.csv").drop_duplicates("mask_id").set_index("mask_id")
info = info.join(de[["angular_gap", "OED_D"]]); info = info[info.N > 0].sort_index(); assert len(info) == 167 and info.notna().all().all()
A, B = net[info.index].to_numpy(), cla[info.index].to_numpy(); assert A.shape == (21, 167) and np.isfinite(A).all() and np.isfinite(B).all()
sim, k = info.sim.to_numpy(), info.k.to_numpy(); gap = info.angular_gap.to_numpy(float)
if gap.max() > 32: gap = gap / 11.25
X = np.column_stack([gap, info.OED_D, info.N / 1000.0] + [(k == v).astype(float) for v in np.unique(k)])
def rho(a, b): return np.corrcoef(rankdata(a), rankdata(b))[0, 1]
def cen(v, kk):
    v = v.copy()
    for q in np.unique(kk): v[kk == q] -= v[kk == q].mean()
    return v
def stat(p, m):
    a, b, kk = A[p][:, m].mean(0), B[p][:, m].mean(0), k[m]
    f = np.linalg.lstsq(X[m], np.column_stack([a, b]), rcond=None)[0]
    return [rho(sim[m], a), rho(cen(sim[m], kk), cen(a, kk)), f[0, 0], f[0, 1], f[0, 0] - f[0, 1], f[1, 0], f[1, 1]]
names = ["rho_pooled", "rho_within_k", "gap_network", "gap_classical", "gap_interaction", "oed_network", "oed_classical"]
P, M = np.arange(21), np.arange(167); est = stat(P, M); rng = np.random.default_rng(42); rows = []
strata = [np.where(k == v)[0] for v in np.unique(k)]
for mode in ("phantoms", "phantoms_and_masks"):
    d = np.array([stat(rng.integers(0, 21, 21), M if mode == "phantoms" else np.concatenate([rng.choice(q, len(q)) for q in strata])) for _ in range(5000)])
    lo, hi = np.percentile(d, (2.5, 97.5), axis=0)
    rows += [[n, mode, e, l, h] for n, e, l, h in zip(names, est, lo, hi)]
t = pd.DataFrame(rows, columns=["quantity", "resampled", "estimate", "lo", "hi"]); t.to_csv(OUT / "association_ci.csv", index=False)
wo = ~np.isin(np.arange(167), np.argsort(cen(sim, k))[:3]); r3 = rho(cen(sim, k)[wo], cen(A.mean(0), k)[wo])
(OUT / "provenance.json").write_text(json.dumps({"status": "PASS", "note": "post hoc, no model selection; percentile bootstrap 5000, seed 42; masks resampled within k",
 "rho_within_k_without_3_lowest_sim": r3, "inputs": used, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=1), encoding="utf-8")
print(t.round(4).to_string()); print("rho within k without the 3 lowest simulated masks", round(r3, 3))
