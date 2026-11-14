
from __future__ import annotations

"""A1 protocol/location mechanism and CEM contact drift (CPU only).

Exploratory. Uses only frozen SIM_KTC32_V1 mask/score artifacts and the four
KTC TrainingData development phantoms. Never reads sealed EvaluationData.
No torch, GPU access, training, or updates to frozen runs.
"""

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "6")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
import types
import importlib.util
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat
from scipy import linalg
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_REL = "03_scripts/13_a1_protocol_mechanism.py"
RUN_REL = "04_runs/EAG_A1_mechanism"
REPORT_REL = "05_reports/A1_MECHANISM.md"
RUN = ROOT / RUN_REL
REPORT = ROOT / REPORT_REL
VENDOR = ROOT / "03_scripts/ktc_vendor"
REAL = "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData"
N = 32
NC = 76 * 31
RADIUS = 0.115
HUBS = {1, 9, 17, 25}
FAMILIES = ("C", "D", "P", "R")
DESCRIPTORS = ("N_inj", "n_hubs_lost", "max_gap", "inj_rank",
               "eff_rank_1e-3", "entropy_rank", "min_sector_ratio",
               "log_OED_A", "OED_D")
JOINT = ("N_valid", "N_inj", "max_gap", "min_sector_ratio", "eff_rank_1e-3")
PERMS = 10000
NULL_PERMS = 1000
SOURCE_HASHES = {
    "04_runs/EAG_S02_masks_A1/mask_battery_v1.json":
        "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7",
    "04_runs/EAG_S06_eval_seed42/scores_unique.parquet":
        "b8614c09ce0a5ef058ad75a988f49884ac6e04a232c7c0173137c981ff8b67cb",
    "04_runs/EAG_S08_classical/scores_unique.parquet":
        "c36cdca8a5617136a2df4961bb4f363603048c5f3912a9ad22bd1d26779d5f6f",
    "04_runs/EAG_S04_oed/oed_battery_v1.parquet":
        "856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2",
    "03_scripts/04_oed_descriptors.py":
        "285faeefec92e63550d2b5d4e2c1f4f9e96d7b9e9a509568e723d3863282c797",
    "03_scripts/ktc_vendor/Mesh_sparse.mat":
        "9aeee4942bf418cde1c5610d71e2da98956f237578aad478584a1f34e77299b0",
}
VENDOR_NAMES = ("KTCFwd.py", "KTCMeshing.py", "KTCAux.py")


def hard(cond, message):
    if not cond:
        raise RuntimeError("HARD_STOP: " + str(message))


def safe(relative):
    name = Path(relative)
    hard(not name.is_absolute(), "Absolute path prohibited: " + str(relative))
    p = (ROOT / name).resolve()
    hard(p.is_relative_to(ROOT.resolve()), "Path escapes repository: " + str(relative))
    hard(not any("evaluationdata" in part.lower() or
                 part.lower() == "sim_ktc32_v2" for part in p.parts),
         "Forbidden sealed/V2 path: " + str(relative))
    return p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return native(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        q = float(value)
        return q if np.isfinite(q) else None
    return value


def atomic_text(path, value):
    path = Path(path)
    hard(path.parent.is_dir(), "Missing output parent: " + str(path))
    hard(not path.exists(), "Output already exists: " + str(path))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        hard(not path.exists(), "Output became occupied: " + str(path))
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_csv(path, data):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    atomic_text(path, frame.to_csv(index=False, float_format="%.15g"))


def write_json(path, data):
    atomic_text(path, json.dumps(native(data), indent=2,
                                 ensure_ascii=False, allow_nan=False) + "\n")


def atomic_npy(path, array):
    hard(not Path(path).exists(), "Existing array: " + str(path))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=Path(path).parent,
                                         prefix=Path(path).stem + ".", suffix=".npy.tmp",
                                         delete=False) as h:
            temp = Path(h.name)
            np.save(h, array, allow_pickle=False)
            h.flush()
            os.fsync(h.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save_fig(fig, path):
    hard(not Path(path).exists(), "Existing figure: " + str(path))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=Path(path).parent,
                                         suffix=".png", delete=False) as h:
            temp = Path(h.name)
        fig.savefig(temp, dpi=300, format="png", bbox_inches="tight")
        os.replace(temp, path)
    finally:
        plt.close(fig)
        if temp is not None:
            temp.unlink(missing_ok=True)


def preflight():
    hard(Path(__file__).resolve() == (ROOT / SCRIPT_REL).resolve(),
         "Unexpected script location")
    hard(not RUN.exists() and not REPORT.exists(), "A1 output already exists")
    hard(REPORT.parent.is_dir(), "Missing 05_reports")
    hashes = {}
    for rel, expected in SOURCE_HASHES.items():
        p = safe(rel)
        hard(p.is_file(), "Missing frozen input: " + rel)
        observed = sha256(p)
        hard(observed == expected, "SHA256 mismatch " + rel + " " + observed)
        hashes[rel] = observed
    for rel in [f"{REAL}/ref.mat"] + [f"{REAL}/data{i}.mat" for i in range(1, 5)]:
        p = safe(rel)
        hard(p.is_file(), "Missing KTC TrainingData: " + rel)
        hashes[rel] = sha256(p)
    for name in VENDOR_NAMES:
        rel = f"03_scripts/ktc_vendor/{name}"
        p = safe(rel)
        hard(p.is_file(), "Missing KTC vendor module: " + rel)
        hashes[rel] = sha256(p)
    print("A1_PREFLIGHT_SHA256_PASS", flush=True)
    return hashes


def load_vendor():
    """Same audited, unused KTCcircmesh shim as 04_oed_descriptors.py."""
    sys.path.insert(0, str(VENDOR))
    if importlib.util.find_spec("KTCcircmesh") is None:
        text = (VENDOR / "KTCMeshing.py").read_text(encoding="utf-8-sig")
        match = re.search(r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$", text)
        hard(match is not None, "Unexpected KTCMeshing optional import")
        remaining = text[:match.start()] + text[match.end():]
        hard("KTCcircmesh" not in remaining, "Optional import is used")
        sys.modules["KTCcircmesh"] = types.ModuleType("KTCcircmesh")
        print("A1_UNUSED_CIRCMESH_SHIM_PASS", flush=True)
    import KTCFwd
    import KTCMeshing
    return KTCFwd, KTCMeshing


def mesh_from_mat(data, suffix, KTCMeshing):
    """Exact S04 mesh reconstruction, for first- and second-order KTC meshes."""
    if suffix:
        hkey, gkey, fkey = "H2", "g2", "elfaces2"
        ekey, nkey, tkey = "Element2E", "Node2", "Element2"
    else:
        hkey, gkey, fkey = "H", "g", "elfaces"
        ekey, nkey, tkey = "ElementE", "Node", "Element"
    H = data[hkey]
    g = data[gkey]
    elfaces = data[fkey][0].tolist()
    element_t = data[tkey]["Topology"].tolist()
    for i in range(len(element_t)):
        element_t[i] = element_t[i][0].flatten()
    element_e = data[ekey].tolist()
    for i in range(len(element_e)):
        if len(element_e[i][0]) > 0:
            v = element_e[i][0][0]
            element_e[i] = [v[0], v[1:len(v)]]
        else:
            element_e[i] = []
    node_c = data[nkey]["Coordinate"]
    node_e = data[nkey]["ElementConnection"]
    nodes = [KTCMeshing.NODE(coord[0].flatten(), []) for coord in node_c]
    for i in range(node_c.shape[0]):
        nodes[i].ElementConnection = node_e[i][0].flatten()
    elements = [KTCMeshing.ELEMENT(ind, []) for ind in element_t]
    for i in range(len(element_t)):
        elements[i].Electrode = element_e[i]
    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)


def physical_mask(disabled, inj, mpat):
    """One-based E_off; injection-major, identical to audited S04."""
    off = np.asarray(disabled, dtype=np.int64).reshape(-1)
    hard(len(np.unique(off)) == len(off), "Duplicate lost electrode")
    hard(bool(np.all((off >= 1) & (off <= 32))), "Lost electrode outside 1..32")
    if len(off):
        inj_ok = ~np.any(inj[off - 1, :] != 0, axis=0)
        meas_ok = ~np.any(mpat[off - 1, :] != 0, axis=0)
    else:
        inj_ok = np.ones(76, dtype=bool)
        meas_ok = np.ones(31, dtype=bool)
    valid = (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)
    hard(valid.shape == (NC,), "Mask length mismatch")
    return valid, int(inj_ok.sum()), inj_ok, meas_ok


def channel_roles(inj, mpat):
    """Channel c = 31*i+j shares a current and a measuring electrode."""
    share = np.zeros((76, 31), dtype=bool)
    A = np.zeros((NC, 32), dtype=np.float64)
    for i in range(76):
        current = np.flatnonzero(inj[:, i])
        hard(len(current) == 2 and np.all(current % 2 == 0),
             "Unexpected injection pattern at " + str(i))
        for j in range(31):
            measured = np.flatnonzero(mpat[:, j])
            hard(len(measured) == 2, "Unexpected measurement pair")
            for e in set(current) & set(measured):
                share[i, j] = True
                A[31 * i + j, e] = mpat[e, j] * inj[e, i]
    hard(int(share.sum()) == 284, "on-current channels != 284")
    return share.ravel(), A


def load_inputs():
    battery = json.loads(safe("04_runs/EAG_S02_masks_A1/mask_battery_v1.json").read_text(encoding="utf-8-sig"))
    masks = battery.get("masks")
    hard(isinstance(masks, list) and len(masks) == 196, "Mask battery count !=196")
    hard("injection-major" in battery.get("ordering", "").lower(),
         "Mask battery channel ordering mismatch")
    mat = loadmat(safe(f"{REAL}/ref.mat"), variable_names=("Injref", "Mpat", "Uelref"))
    inj = np.asarray(mat["Injref"], dtype=np.float64)
    mpat = np.asarray(mat["Mpat"], dtype=np.float64)
    uref = np.asarray(mat["Uelref"], dtype=np.float64).reshape(-1)
    hard(inj.shape == (32, 76) and mpat.shape == (32, 31) and
         uref.shape == (NC,), "Real KTC protocol shape mismatch")
    hard(np.isfinite(inj).all() and np.isfinite(mpat).all() and
         np.isfinite(uref).all(), "Real KTC contains nonfinite values")
    real = {}
    for p in range(1, 5):
        data = loadmat(safe(f"{REAL}/data{p}.mat"),
                       variable_names=("Uel", "Inj", "Mpat"))
        hard(np.array_equal(np.asarray(data["Inj"]), inj) and
             np.array_equal(np.asarray(data["Mpat"]), mpat),
             f"P{p} protocol mismatch")
        real[p] = np.asarray(data["Uel"], dtype=np.float64).reshape(-1)
        hard(real[p].shape == (NC,) and np.isfinite(real[p]).all(),
             f"P{p}: invalid real voltages")
    oed = pd.read_parquet(safe("04_runs/EAG_S04_oed/oed_battery_v1.parquet"))
    hard(len(oed) == 196 and oed.id.is_unique, "OED data count/IDs mismatch")
    expected_cols = {"id", "family", "k", "N_valid", "N_inj", "OED_A", "OED_D"}
    hard(expected_cols.issubset(oed.columns), "OED columns missing")
    by_id = oed.set_index("id")
    canonical = {}
    seen = set()
    for item in masks:
        mid = str(item["id"])
        hard(mid not in seen, "Duplicate mask ID")
        seen.add(mid)
        fam, k = str(item["family"]), int(item["k"])
        off = tuple(sorted(int(e) for e in item["E_off"]))
        hard(fam in FAMILIES and k in (0, 2, 4, 6, 8, 10, 12) and
             len(off) == k, "Mask metadata invalid: " + mid)
        valid, n_inj, inj_ok, meas_ok = physical_mask(off, inj, mpat)
        hard(int(valid.sum()) == int(item["N_valid"]) and
             n_inj == int(item["N_inj"]), "Mask physics mismatch: " + mid)
        hard(mid in by_id.index, "Missing OED mask: " + mid)
        od = by_id.loc[mid]
        hard(str(od.family) == fam and int(od.k) == k and
             int(od.N_valid) == int(valid.sum()) and int(od.N_inj) == n_inj,
             "OED metadata mismatch: " + mid)
        key = hashlib.sha256(np.ascontiguousarray(valid).tobytes()).hexdigest()
        if key not in canonical:
            canonical[key] = dict(id=mid, family=fam, k=k, off=off, valid=valid,
                                  inj_ok=inj_ok, meas_ok=meas_ok, n_inj=n_inj,
                                  oed_a=float(od.OED_A), oed_d=float(od.OED_D),
                                  mask_hash=key)
        else:
            # Different E_off sets can legitimately induce the same physical
            # voltage mask. Preserve S06's first-seen canonical representative.
            original = canonical[key]
            hard(int(original["valid"].sum()) == int(valid.sum()),
                 "Same hash but inconsistent physical mask")
    hard(len(canonical) == 168, "Expected 168 unique physical masks")
    hard(sum(v["id"] == "M121" and not v["valid"].any() for v in canonical.values()) == 1,
         "Expected zero-channel M121")
    print("A1_MASK_IDENTITY_196_TO_168_PASS", flush=True)
    return inj, mpat, uref, real, list(canonical.values()), oed


def mask_scores(relative, nrows, nsamples):
    df = pd.read_parquet(safe(relative))
    cols = {"canonical_mask_id", "sample_id", "score_ktc", "family", "k"}
    hard(cols.issubset(df.columns), "Score columns missing " + relative)
    hard(len(df) == nrows and df.sample_id.nunique() == nsamples,
         "Score rows or samples mismatch " + relative)
    hard(df.canonical_mask_id.nunique() == 168, "Not 168 unique masks " + relative)
    hard(not df.duplicated(["canonical_mask_id", "sample_id"]).any(),
         "Duplicate mask/sample score " + relative)
    hard(df.groupby("canonical_mask_id").size().eq(nsamples).all(),
         "Incomplete mask/sample grid " + relative)
    hard(np.isfinite(df.score_ktc.to_numpy(dtype=float)).all(),
         "Nonfinite score " + relative)
    return df.groupby("canonical_mask_id")["score_ktc"].mean().to_dict()


def lost_geometry(off):
    off_set = set(off)
    if not off_set:
        return (0, 0)
    if len(off_set) == 32:
        return (32, 1)
    starts = [i for i in range(1, 33)
              if i in off_set and ((i - 2) % 32 + 1) not in off_set]
    lengths = []
    for start in starts:
        length = 0
        while ((start - 1 + length) % 32 + 1) in off_set:
            length += 1
        lengths.append(length)
    hard(sum(lengths) == len(off_set), "Circular gap accounting invalid")
    return max(lengths), len(starts)


def sectors_of_mesh(g):
    g = np.asarray(g, dtype=float)
    r = np.linalg.norm(g[:, :2], axis=1)
    ring = r / RADIUS > 0.6
    theta = np.mod(np.arctan2(g[:, 1], g[:, 0]) - np.pi / 2, 2 * np.pi)
    sector = np.floor(theta / (np.pi / 4)).astype(int)
    sector = np.minimum(sector, 7)
    hard(all(np.any(ring & (sector == i)) for i in range(8)),
         "Missing outer ring sector")
    return ring, sector


def spectral_descriptors(Jm, smax, Jfull_cols, sector_masks):
    n = Jm.shape[1]
    if Jm.shape[0] == 0:
        return (0, 0, 0.0, 0.0, 0.0)
    gram = Jm.T @ Jm
    eig = linalg.eigh(gram, eigvals_only=True, check_finite=False,
                      driver="evr", overwrite_a=True)
    sv = np.sqrt(np.maximum(eig, 0))
    e2 = int(np.count_nonzero(sv > 1e-2 * smax))
    e3 = int(np.count_nonzero(sv > 1e-3 * smax))
    # Eigendecomposition of J^T J can create tiny positive eigenvalues
    # for mathematically zero singular values. Exclude numerical null space.
    nonzero = sv[sv > 1e-8 * smax]
    if len(nonzero):
        p = nonzero / nonzero.sum()
        entropy = float(np.exp(-np.sum(p * np.log(p))))
    else:
        entropy = 0.0
    col_power = np.einsum("ij,ij->j", Jm, Jm)
    positive = Jfull_cols > 0
    ratio = np.zeros(n, dtype=float)
    ratio[positive] = np.sqrt(np.maximum(col_power[positive], 0) / Jfull_cols[positive])
    medians = []
    for sector in sector_masks:
        chosen = sector & positive
        hard(chosen.any(), "No positive full sensitivity in a ring sector")
        medians.append(float(np.median(ratio[chosen])))
    return e2, e3, entropy, float(min(medians)), float(np.mean(medians))


def calculate_descriptors(unique_masks, inj, mpat, J, g):
    hard(J.shape == (NC, len(g)), "Jacobian channels/nodes mismatch")
    G = J.T @ J
    lam = float(linalg.eigh(G, eigvals_only=True, subset_by_index=[len(g)-1, len(g)-1])[0])
    smax = math.sqrt(max(lam, 0.0))
    hard(smax > 0, "Zero full Jacobian")
    full_power = np.einsum("ij,ij->j", J, J)
    ring, sector = sectors_of_mesh(g)
    sector_masks = [ring & (sector == j) for j in range(8)]
    rows = []
    for pos, item in enumerate(unique_masks, 1):
        off = item["off"]
        maxgap, runs = lost_geometry(off)
        jmask = J[item["valid"], :]
        e2, e3, erank, minratio, meanratio = spectral_descriptors(
            jmask, smax, full_power, sector_masks)
        n_odd = sum(e % 2 == 1 for e in off)
        ranks = (int(np.linalg.matrix_rank(inj[:, item["inj_ok"]], tol=1e-10)),
                 int(np.linalg.matrix_rank(mpat[:, item["meas_ok"]], tol=1e-10)))
        hard(item["oed_a"] > 0 and np.isfinite(item["oed_d"]), "Invalid OED")
        rows.append({
            "canonical_mask_id": item["id"], "mask_hash": item["mask_hash"],
            "family": item["family"], "family_split":
                "train_seen_C_R" if item["family"] in ("C", "R") else "unseen_D_P",
            "k": item["k"], "E_off": ",".join(map(str, off)),
            "N_valid": int(item["valid"].sum()), "N_inj": item["n_inj"],
            "n_hubs_lost": len(set(off) & HUBS), "n_odd_lost": n_odd,
            "n_even_lost": len(off)-n_odd, "max_gap": maxgap,
            "lost_runs": runs, "inj_rank": ranks[0], "mpat_rank": ranks[1],
            "OED_A": item["oed_a"], "log_OED_A": math.log(item["oed_a"]),
            "OED_D": item["oed_d"], "eff_rank_1e-2": e2,
            "eff_rank_1e-3": e3, "entropy_rank": erank,
            "min_sector_ratio": minratio, "mean_sector_ratio": meanratio,
        })
        if pos % 12 == 0 or pos == len(unique_masks):
            print(f"A1_DESCRIPTOR_PROGRESS={pos}/{len(unique_masks)}", flush=True)
    df = pd.DataFrame(rows)
    hard(len(df) == 168 and df.canonical_mask_id.is_unique, "Descriptor identity")
    write_csv(RUN / "descriptors.csv", df)
    write_csv(RUN / "descriptors_without_M121.csv",
              df.loc[df.canonical_mask_id.ne("M121")].copy())
    print("A1_PART_A_COMPLETE", flush=True)
    return df, smax


def signed_pair_set(matrix, mapping, unsigned):
    pairs = set()
    for j in range(matrix.shape[1]):
        nz = np.flatnonzero(matrix[:, j])
        hard(len(nz) == 2, "Protocol column not a signed pair")
        if unsigned:
            signature = tuple(sorted(int(mapping[e]) for e in nz))
        else:
            signature = tuple(sorted((int(mapping[e]), float(matrix[e, j])) for e in nz))
        pairs.add(signature)
    return pairs


def protocol_symmetries(inj, mpat):
    identity = np.arange(32, dtype=int)
    pinj_s = signed_pair_set(inj, identity, False)
    pmeas_s = signed_pair_set(mpat, identity, False)
    pinj_u = signed_pair_set(inj, identity, True)
    pmeas_u = signed_pair_set(mpat, identity, True)
    strict, unsigned = [], []
    for typ in ("rotation", "reflection"):
        for r in range(32):
            mapping = np.array([((e + r) if typ == "rotation" else (r - e)) % 32
                                for e in range(32)], dtype=int)
            name = f"{typ}_r{r:02d}"
            row = {"name": name, "type": typ, "r": r,
                   "electrode_map_1based": (mapping + 1).tolist()}
            if (signed_pair_set(inj, mapping, False) == pinj_s and
                    signed_pair_set(mpat, mapping, False) == pmeas_s):
                strict.append(row)
            if (signed_pair_set(inj, mapping, True) == pinj_u and
                    signed_pair_set(mpat, mapping, True) == pmeas_u):
                unsigned.append(row)
    hard(any(t["name"] == "rotation_r00" for t in strict),
         "Identity is not a protocol symmetry")
    return strict, unsigned


class UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, key):
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def merge(self, a, b):
        self.parent[self.find(b)] = self.find(a)


def analyze_orbits(unique_masks, descriptors, sym, unsigned, b0, classical):
    by_set = {frozenset(item["off"]): item["id"] for item in unique_masks}
    hard(len(by_set) == len(unique_masks), "Duplicate E_off across unique masks")
    uf = UnionFind([item["id"] for item in unique_masks])
    for item in unique_masks:
        for t in sym:
            mapping = t["electrode_map_1based"]
            transformed = frozenset(mapping[e-1] for e in item["off"])
            if transformed in by_set:
                uf.merge(item["id"], by_set[transformed])
    grouped = defaultdict(list)
    for item in unique_masks:
        grouped[uf.find(item["id"])].append(item["id"])
    orbits = sorted((sorted(v) for v in grouped.values()), key=lambda v: v[0])
    orbit_by_id = {mid: f"O{i:03d}" for i, group in enumerate(orbits, 1)
                      for mid in group}
    data = descriptors.copy()
    data["protocol_orbit"] = data.canonical_mask_id.map(orbit_by_id)
    write_csv(RUN / "orbits.csv", data[["canonical_mask_id", "family", "k",
                                      "family_split", "protocol_orbit"]])
    comparison, rotated = [], []
    for k, d in data.groupby("k"):
        mids = d.canonical_mask_id.tolist()
        for index, mid in enumerate(mids):
            for other in mids[index+1:]:
                common = orbit_by_id[mid] == orbit_by_id[other]
                comparison.append({"k": int(k), "mask_a": mid, "mask_b": other,
                                   "same_protocol_orbit": common,
                                   "abs_B0_difference": abs(b0[mid] - b0[other]),
                                   "abs_classical_difference": abs(classical[mid]-classical[other])})
    for i, left in enumerate(unique_masks):
        for right in unique_masks[i+1:]:
            if left["family"] != right["family"] or left["k"] != right["k"]:
                continue
            if orbit_by_id[left["id"]] == orbit_by_id[right["id"]]:
                continue
            loff, roff = set(left["off"]), set(right["off"])
            rotations = [r for r in range(32) if
                         {((e-1+r) % 32)+1 for e in loff} == roff]
            if rotations:
                rotated.append({"family": left["family"], "family_split":
                                "train_seen_C_R" if left["family"] in ("C", "R") else "unseen_D_P",
                                "k": left["k"], "mask_a": left["id"],
                                "mask_b": right["id"], "rotations": ",".join(map(str, rotations)),
                                "protocol_orbit_a": orbit_by_id[left["id"]],
                                "protocol_orbit_b": orbit_by_id[right["id"]],
                                "B0_difference_a_minus_b": b0[left["id"]]-b0[right["id"]],
                                "classical_difference_a_minus_b":
                                classical[left["id"]]-classical[right["id"]]})
    write_csv(RUN / "orbit_pairs.csv", comparison)
    write_csv(RUN / "orbit_pairs_without_M121.csv",
              [r for r in comparison if r["mask_a"] != "M121" and
               r["mask_b"] != "M121"])
    write_csv(RUN / "rotated_nonorbit_pairs.csv", pd.DataFrame(rotated, columns=[
        "family", "family_split", "k", "mask_a", "mask_b", "rotations",
        "protocol_orbit_a", "protocol_orbit_b", "B0_difference_a_minus_b",
        "classical_difference_a_minus_b"]))
    write_csv(RUN / "rotated_nonorbit_pairs_without_M121.csv",
              pd.DataFrame([r for r in rotated if r["mask_a"] != "M121" and
                            r["mask_b"] != "M121"], columns=[
        "family", "family_split", "k", "mask_a", "mask_b", "rotations",
        "protocol_orbit_a", "protocol_orbit_b", "B0_difference_a_minus_b",
        "classical_difference_a_minus_b"]))
    table = []
    for (k, common), g in pd.DataFrame(comparison).groupby(["k", "same_protocol_orbit"]):
        table.append({"k": int(k), "comparison": "within" if common else "between",
                      "n_pairs": len(g), "mean_abs_B0": float(g.abs_B0_difference.mean()),
                      "mean_abs_classical": float(g.abs_classical_difference.mean())})
    write_csv(RUN / "orbit_summary.csv", table)
    comparison_no = [r for r in comparison if r["mask_a"] != "M121" and
                     r["mask_b"] != "M121"]
    table_no = []
    for (k, common), g in pd.DataFrame(comparison_no).groupby(["k", "same_protocol_orbit"]):
        table_no.append({"k": int(k), "comparison": "within" if common else "between",
                         "n_pairs": len(g), "mean_abs_B0": float(g.abs_B0_difference.mean()),
                         "mean_abs_classical": float(g.abs_classical_difference.mean())})
    write_csv(RUN / "orbit_summary_without_M121.csv", table_no)
    result = {"strict_signed": sym, "sign_ignored": unsigned,
              "n_strict": len(sym), "n_sign_ignored": len(unsigned),
              "n_orbits_observed": len(orbits), "orbits": orbits,
              "n_rotated_nonorbit_pairs": len(rotated)}
    write_json(RUN / "symmetry.json", result)
    print("A1_PART_B_COMPLETE", flush=True)
    return result, pd.DataFrame(table), pd.DataFrame(table_no)


def design_base(frame):
    k = frame.k.to_numpy(dtype=int)
    cols = [np.ones(len(frame))] + [(k == v).astype(float) for v in (2, 4, 6, 8, 10, 12)]
    cols += [frame.N_valid.to_numpy(dtype=float)]
    X = np.column_stack(cols)
    hard(np.linalg.matrix_rank(X) == X.shape[1], "Base design singular")
    return X


def r2(y, yhat):
    sst = float(np.sum((y-y.mean())**2))
    hard(sst > 0, "Constant mask-level outcome")
    return float(1.0 - np.sum((y-yhat)**2) / sst)


def fit_predict(X, y, train, test):
    beta, *_ = np.linalg.lstsq(X[train, :], y[train], rcond=None)
    return X[test, :] @ beta


def cv_scores(X, y, frame):
    n = len(y)
    # Leverage/PRESS gives exact ordinary-least-squares leave-one-mask-out
    # predictions for any mask with full-rank deletion design.
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    h = np.einsum("ij,ji->i", X, np.linalg.pinv(X))
    predictions = np.empty(n, dtype=float)
    stable = h < 1 - 1e-8
    predictions[stable] = y[stable] - (y[stable]-fitted[stable])/(1-h[stable])
    # At near-unit leverage (notably a unique all-zero mask), PRESS is
    # numerically unstable: use the exact delete-one refit instead.
    for index in np.flatnonzero(~stable):
        keep = np.arange(n) != index
        predictions[index] = fit_predict(X, y, keep, ~keep)[0]
    lomo = r2(y, predictions)
    fam = frame.family.to_numpy()
    lofo_pred = np.empty(n, dtype=float)
    for f in FAMILIES:
        train = fam != f
        test = fam == f
        hard(np.any(train) and np.any(test), "Incomplete family CV")
        lofo_pred[test] = fit_predict(X, y, train, test)
    return lomo, r2(y, lofo_pred)


def permuted_delta(X, residualizer, yres, sst, descriptor, strata, rng):
    """10k within-k permutation tests using batched FWL matrix algebra."""
    pinv = np.linalg.pinv(X)
    def residualize(mat):
        return mat - (mat @ pinv.T) @ X.T
    observed_d = residualize(descriptor[None, :])[0]
    denom = float(observed_d @ observed_d)
    if denom <= 1e-24:
        return 0.0, 1.0
    observed = float((yres @ observed_d)**2 / denom / sst)
    count = 0
    for start in range(0, PERMS, 128):
        count_batch = min(128, PERMS-start)
        samples = np.broadcast_to(descriptor[None, :],
                                  (count_batch, len(descriptor))).copy()
        for row in samples:
            for ids in strata:
                row[ids] = descriptor[rng.permutation(ids)]
        dp = residualize(samples)
        ss = np.einsum("ij,ij->i", dp, dp)
        dot = dp @ yres
        delta = np.zeros(count_batch, dtype=float)
        good = ss > 1e-24
        delta[good] = dot[good]**2/ss[good]/sst
        count += int(np.count_nonzero(delta >= observed - 1e-14))
    return observed, float((count+1)/(PERMS+1))


def analyze_statistics(descriptors, b0, classical):
    base = descriptors.sort_values("canonical_mask_id").reset_index(drop=True)
    mids = base.canonical_mask_id.tolist()
    base["B0"] = [b0[m] for m in mids]
    base["classical"] = [classical[m] for m in mids]
    base["difference"] = base["B0"] - base["classical"]
    scenarios = (("with_M121", base), ("without_M121", base[base.canonical_mask_id.ne("M121")].reset_index(drop=True)))
    candidate_rows, joint_rows, baseline_rows = [], [], []
    for scenario, frame in scenarios:
        Xbase = design_base(frame)
        M = np.eye(len(frame)) - Xbase @ np.linalg.pinv(Xbase)
        strata = [np.flatnonzero(frame.k.to_numpy(dtype=int) == k) for k in
                  sorted(frame.k.unique())]
        for target in ("B0", "classical", "difference"):
            y = frame[target].to_numpy(dtype=float)
            fit_base = Xbase @ np.linalg.lstsq(Xbase, y, rcond=None)[0]
            rbase = r2(y, fit_base)
            lo_base, lf_base = cv_scores(Xbase, y, frame)
            res_y = M @ y
            sst = float(np.sum((y-y.mean())**2))
            baseline_rows.append({"scenario": scenario, "target": target,
                                  "n_masks": len(frame), "R2": rbase,
                                  "LOMO_R2": lo_base, "LOFO_R2": lf_base})
            rows_for_holm = []
            for descriptor in DESCRIPTORS:
                x = frame[descriptor].to_numpy(dtype=float)
                aug = np.column_stack((Xbase, x))
                fitted = aug @ np.linalg.lstsq(aug, y, rcond=None)[0]
                delta = r2(y, fitted) - rbase
                lo, lf = cv_scores(aug, y, frame)
                rng = np.random.default_rng(0)
                perm_delta, perm_p = permuted_delta(Xbase, M, res_y, sst,
                                                      x, strata, rng)
                hard(abs(delta-perm_delta) < 1e-7,
                     "FWL and OLS ΔR² disagree: " + descriptor)
                rows_for_holm.append({"scenario": scenario, "target": target,
                                      "family_split": "C,R seen; D,P unseen",
                                      "descriptor": descriptor, "n_masks": len(frame),
                                      "delta_R2": float(delta),
                                      "LOMO_R2_gain": float(lo-lo_base),
                                      "LOFO_R2_gain": float(lf-lf_base),
                                      "permutation_p": perm_p,
                                      "permutations": PERMS})
            adjusted = multipletests([row["permutation_p"] for row in rows_for_holm],
                                     method="holm")[1]
            for row, padj in zip(rows_for_holm, adjusted):
                row["p_Holm"] = float(padj)
                candidate_rows.append(row)
            print(f"A1_C_UNIVARIATE_{scenario}_{target}_COMPLETE", flush=True)
            continuous = frame[list(JOINT)].to_numpy(dtype=float)
            means = continuous.mean(axis=0)
            stdev = continuous.std(axis=0, ddof=0)
            hard(np.all(stdev > 0), "Zero joint predictor standard deviation")
            zdata = (continuous-means) / stdev
            # The k categorical terms stay unscaled; all five continuous
            # coefficients refer to one mask-level standard deviation.
            Xjoint = np.column_stack((Xbase[:, :7], zdata))
            fitted = Xjoint @ np.linalg.lstsq(Xjoint, y, rcond=None)[0]
            bc, *_ = np.linalg.lstsq(Xjoint, y, rcond=None)
            lo, lf = cv_scores(Xjoint, y, frame)
            for i, descriptor in enumerate(JOINT):
                j = 7 + i
                other = np.delete(Xjoint, j, axis=1)
                predicted = other @ np.linalg.lstsq(other, Xjoint[:, j], rcond=None)[0]
                rsq = r2(Xjoint[:, j], predicted)
                vif = math.inf if rsq >= 1-1e-12 else 1/(1-rsq)
                joint_rows.append({"scenario": scenario, "target": target,
                                   "descriptor": descriptor,
                                   "standardized_coefficient": float(bc[j]/y.std(ddof=0)),
                                   "VIF": vif, "joint_R2": r2(y, fitted),
                                   "joint_LOMO_R2": lo, "joint_LOFO_R2": lf,
                                   "family_split": "C,R seen; D,P unseen"})
    write_csv(RUN / "univariate.csv", candidate_rows)
    write_csv(RUN / "joint.csv", joint_rows)
    write_csv(RUN / "base_models.csv", baseline_rows)
    write_csv(RUN / "mask_scores.csv", base)
    print("A1_PART_C_COMPLETE", flush=True)
    return pd.DataFrame(candidate_rows), pd.DataFrame(joint_rows), base


def plot_families(frame):
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for row, family in enumerate(("D", "C")):
        subset = frame[frame.family.eq(family)].copy()
        for col, target in enumerate(("B0", "classical")):
            ax = axs[row, col]
            for _, item in subset.iterrows():
                ax.scatter(item.k, item[target], color="#1b4f72", s=20, alpha=0.45)
            grouped = subset.groupby("k").agg(score=(target, "mean"),
                 N_inj=("N_inj", "mean"), n_hubs_lost=("n_hubs_lost", "mean"),
                 eff_rank_1e_3=("eff_rank_1e-3", "mean"))
            ax.plot(grouped.index, grouped.score, color="#1b4f72", lw=2,
                    marker="o", label="Mean KTC score")
            ax.set(xlabel="Lost electrodes, k", ylabel="Mean KTC score",
                   title=f"{family} / {target} ({'unseen' if family=='D' else 'seen'})")
            ax.grid(alpha=0.2)
            twin = ax.twinx()
            for name, key, colour in (("N_inj", "N_inj", "#d35400"),
                                      ("n_hubs_lost", "n_hubs_lost", "#8e44ad"),
                                      ("eff_rank_1e-3", "eff_rank_1e_3", "#1e8449")):
                v = grouped[key].to_numpy(dtype=float)
                std = float(v.std(ddof=0))
                zv = (v-v.mean())/std if std > 0 else np.zeros_like(v)
                twin.plot(grouped.index, zv, ls="--", marker=".", alpha=0.8,
                          label=name + " (z)", color=colour)
            twin.set_ylabel("Descriptor z-score (within displayed family)")
            if row == 0 and col == 0:
                ax.legend(loc="lower left", fontsize=8)
                twin.legend(loc="upper right", fontsize=8)
    fig.suptitle("Location effects: family D and C; mask-level means (M121 included)")
    fig.tight_layout()
    save_fig(fig, RUN / "fig_family_D.png")


def segment_matrices(mesh2, solver):
    """Quadratic CEM boundary element integrals identical to KTCFwd.SolveForward."""
    seg = defaultdict(list)
    lengths = np.zeros(32, dtype=float)
    g = np.asarray(mesh2.g)
    for element in mesh2.Element:
        if len(element.Electrode) == 0:
            continue
        e = int(element.Electrode[0])
        ind = np.asarray(element.Electrode[1], dtype=int).reshape(-1)
        hard(0 <= e < 32 and ind.shape == (3,), "Invalid electrode boundary indices")
        a, b, c = g[ind]
        q = np.asarray(solver.bound_quad2(np.vstack((a, b, c))), dtype=float)
        length = float(solver.electrlen(np.vstack((a, c))))
        hard(q.shape == (3, 3) and length > 0, "Invalid electrode quadrature")
        hard(abs(q.sum()-length) <= max(1e-10, 1e-5*length),
             "Quadrature integral/length mismatch")
        lengths[e] += length
        seg[e].append((ind, q))
    hard(len(seg) == 32 and np.all(lengths > 0), "Missing electrode boundary segments")
    return seg, lengths


def forward(solver, n, sigma, z):
    sig = np.full((n, 1), float(sigma), dtype=np.float64)
    zz = np.asarray(z, dtype=np.float64).reshape(32, 1).copy()
    hard(float(sigma) > 0 and (zz >= 1e-9).all(), "Nonpositive sigma or z")
    volts = np.asarray(solver.SolveForward(sig, zz), dtype=float).reshape(-1)
    hard(volts.shape == (NC,) and np.isfinite(volts).all(),
         "FEM forward voltage invalid")
    return volts


def contact_jacobian(solver, segments, z):
    """Exact CEM dU/dz using A-adjoints and local boundary quadratic forms.

    A_z = -z^-2 * ∫(nodepotential-electrodepotential)^2;
    dU/dz = -Q A^-1 A_z theta, with Q the 31 measurement functionals.
    Returns channel-major (76 injection × 31 measurement) by 32 electrodes.
    """
    A = solver.A.tocsc()
    lu = splu(A)
    Q = np.asarray(solver.QC, dtype=float)
    theta = np.asarray(solver.theta, dtype=float)
    n = int(solver.ng2)
    hard(Q.shape == (31, n+31) and theta.shape == (n+31, 76),
         "Unexpected KTC adjoint dimensions")
    psi = lu.solve(Q.T, trans="T")
    C = np.asarray(solver.C, dtype=float)
    eletheta = C @ theta[n:, :]
    elepsi = C @ psi[n:, :]
    Jz = np.zeros((76, 31, 32), dtype=float)
    for e, pieces in segments.items():
        derivative = np.zeros((31, 76), dtype=float)
        for indices, quad in pieces:
            td = theta[indices, :] - eletheta[e][None, :]
            pd = psi[indices, :] - elepsi[e][None, :]
            derivative += pd.T @ quad @ td
        Jz[:, :, e] = derivative.T / (float(z[e]) ** 2)
    result = Jz.reshape(NC, 32)
    hard(np.isfinite(result).all(), "Nonfinite CEM contact Jacobian")
    return result


def contact_forward_checks(solver, n, segments, lengths, inj, mpat, oncur):
    sigma = 1.0
    current_amplitude = float(np.max(np.abs(inj)))
    hard(current_amplitude > 0, "Zero KTC injection current")
    z0 = np.full(32, 1e-6)
    baseline = forward(solver, n, sigma, z0)
    Jz = contact_jacobian(solver, segments, z0)
    # Validate the adjoint's sign, indexing, and units with a small finite diff.
    dz_small = 1e-8
    zcheck = z0.copy()
    zcheck[0] += dz_small
    check = forward(solver, n, sigma, zcheck)
    adjoint_error = float(np.linalg.norm((check-baseline) - Jz[:, 0]*dz_small) /
                          max(np.linalg.norm(check-baseline), 1e-20))
    hard(adjoint_error < 0.15, f"Contact Jacobian finite-difference disagreement: {adjoint_error}")
    # Homogeneous scale identity: U(sigma,z)=U(1,sigma*z)/sigma.
    sigcheck = 1.001
    test = forward(solver, n, sigcheck, z0)
    dsig = (-baseline + Jz @ z0) / sigma
    sigma_error = float(np.linalg.norm((test-baseline)-dsig*(sigcheck-sigma)) /
                        max(np.linalg.norm(test-baseline), 1e-20))
    hard(sigma_error < 0.15, f"Sigma scaling derivative disagreement: {sigma_error}")
    records = []
    sign_stat = 0.0
    for e in (1, 2, 9, 10):
        signed_shape = (current_amplitude *
                        np.outer(inj[e-1, :]/current_amplitude,
                                 mpat[e-1, :]).reshape(-1))
        sign_stat += float(np.dot(Jz[:, e-1], signed_shape/lengths[e-1]))
        for dz in (1e-4, 1e-3, 1e-2):
            perturbed = z0.copy()
            perturbed[e-1] += dz
            actual = forward(solver, n, sigma, perturbed) - baseline
            predicted = signed_shape * dz / lengths[e-1]
            hard(np.linalg.norm(actual) > 0, "Zero FEM contact change")
            records.append({"electrode": e, "delta_z_ohm_m2": dz,
                            "solver_current_amplitude_stored_units": current_amplitude,
                            "actual_norm": float(np.linalg.norm(actual)),
                            "prediction_norm_unsigned": float(np.linalg.norm(predicted)),
                            "energy_oncurrent_fraction": float(
                                np.dot(actual[oncur], actual[oncur]) / np.dot(actual, actual)),
                            "_actual": actual, "_pred": predicted})
        print(f"A1_D1_ELECTRODE_{e}_COMPLETE", flush=True)
    # One sign for all perturbations, fixed from the infinitesimal CEM
    # Jacobian rather than optimizing the sign separately for each delta_z.
    sign = -1 if sign_stat < 0 else +1
    for rec in records:
        a, p = rec.pop("_actual"), rec.pop("_pred")
        rec["relative_error"] = float(np.linalg.norm(a-sign*p)/np.linalg.norm(a))
        rec["first_order_reproduced_lt_0p1"] = rec["relative_error"] < 0.1
        rec["corrected_formula_sign"] = sign
    write_csv(RUN / "contact_first_order.csv", records)
    print("A1_D1_JACOBIAN_FD_ERROR=%.9g" % adjoint_error, flush=True)
    print("A1_D1_SIGMA_FD_ERROR=%.9g" % sigma_error, flush=True)
    print("A1_PART_D1_COMPLETE", flush=True)
    return pd.DataFrame(records), sign, adjoint_error, sigma_error


def fit_reference_cem(solver, n, segments, reference, oncur):
    """33-variable bounded trust-region Gauss-Newton least squares (50 evaluations)."""
    zscale = 1e-3
    norm_scale = max(float(np.sqrt(np.mean(reference**2))), 1e-12)
    current = {"p": None, "U": None, "J": None}

    def calculate(p):
        if current["p"] is None or not np.array_equal(current["p"], p):
            sigma = float(np.exp(p[0]))
            z = np.asarray(p[1:] * zscale)
            volt = forward(solver, n, sigma, z)
            current.update(p=p.copy(), U=volt, J=None)
        return current["U"]

    def fun(p):
        return (calculate(p)-reference)/norm_scale

    def jac(p):
        volt = calculate(p)
        if current["J"] is None:
            z = np.asarray(p[1:] * zscale)
            jac_z = contact_jacobian(solver, segments, z)
            jac_ln_sigma = -volt + jac_z @ z
            current["J"] = np.column_stack((jac_ln_sigma, jac_z*zscale))/norm_scale
        return current["J"]

    p0 = np.r_[math.log(0.8), np.full(32, 1e-6/zscale)]
    lower = np.r_[math.log(1e-8), np.full(32, 1e-9/zscale)]
    upper = np.r_[math.log(1e8), np.full(32, np.inf)]
    initial = fun(p0).copy()
    result = least_squares(fun, p0, jac=jac, method="trf", bounds=(lower, upper),
                           max_nfev=50, ftol=1e-6, xtol=1e-9, gtol=1e-9,
                           x_scale="jac", verbose=0)
    after = fun(result.x)
    sigma = float(np.exp(result.x[0]))
    z = result.x[1:] * zscale
    norm_ref = max(float(np.linalg.norm(reference)), 1e-12)
    on_norm = max(float(np.linalg.norm(reference[oncur])), 1e-12)
    before_volt = initial*norm_scale+reference
    after_volt = after*norm_scale+reference
    before_misfit = float(np.linalg.norm(before_volt-reference)/norm_ref)
    after_misfit = float(np.linalg.norm(after_volt-reference)/norm_ref)
    before_oncur = float(np.linalg.norm(before_volt[oncur]-reference[oncur])/on_norm)
    after_oncur = float(np.linalg.norm(after_volt[oncur]-reference[oncur])/on_norm)
    hard(np.isfinite(z).all() and np.all(z >= 1e-9*(1-1e-8)),
         "Fitted z violates lower bound")
    hard(np.isfinite([sigma, before_misfit, after_misfit]).all(),
         "Nonfinite contact fit")
    summary = {"method": "TRF Gauss-Newton with analytic CEM adjoint Jacobian",
               "sigma_bg_S_per_m": sigma,
               "iterations_or_nfev": int(result.nfev),
               "njev": int(result.njev) if result.njev is not None else None,
               "fit_status": int(result.status), "fit_message": str(result.message),
               "converged_by_optimizer": bool(result.success),
               "relative_misfit_before": before_misfit,
               "relative_misfit_after": after_misfit,
               "oncurrent_relative_misfit_before": before_oncur,
               "oncurrent_relative_misfit_after": after_oncur,
               "reference_norm_scale": norm_scale, "z_lower_bound_ohm_m2": 1e-9,
               "z_ohm_m2": z.tolist()}
    write_json(RUN / "contact_reference_fit.json", summary)
    write_csv(RUN / "contact_reference_z.csv", [
        {"electrode": i+1, "is_hub": i+1 in HUBS, "z_ohm_m2": float(q)}
        for i, q in enumerate(z)])
    print(f"A1_D2_NFEV={result.nfev} MISFIT_BEFORE={before_misfit:.9g} "
          f"AFTER={after_misfit:.9g}", flush=True)
    print("A1_PART_D2_COMPLETE", flush=True)
    return summary


def r2_from_fit(y, fit):
    sst = np.sum((y-y.mean())**2)
    hard(sst > 0, "Zero-variance real ΔU")
    return float(1 - np.sum((y-fit)**2)/sst)


def fit_offsets(design, oncur, voltages, reference):
    A = design[oncur]
    hard(A.shape == (284, 32), "Contact design shape mismatch")
    rank = int(np.linalg.matrix_rank(A, tol=1e-12))
    rng = np.random.default_rng(0)
    result = []
    vectors = {}
    for p in range(1, 5):
        y = (voltages[p]-reference)[oncur]
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        fitted = A @ beta
        observed = r2_from_fit(y, fitted)
        nulls = np.empty(NULL_PERMS, dtype=float)
        # Sign flips are independent on NONZERO DESIGN ENTRIES. A whole-column
        # sign flip would leave column space unchanged, giving a degenerate null.
        for b in range(NULL_PERMS):
            flips = rng.choice([-1.0, 1.0], size=A.shape)
            randomized = np.where(A != 0, A*flips, 0.0)
            bnull = np.linalg.lstsq(randomized, y, rcond=None)[0]
            nulls[b] = r2_from_fit(y, randomized @ bnull)
        top = np.argsort(np.abs(beta))[::-1][:5]
        vectors[p] = beta
        result.append({"phantom": p, "design_rank": rank,
                       "n_channels": int(oncur.sum()), "R2": observed,
                       "null_mean_R2": float(nulls.mean()),
                       "null_p95_R2": float(np.percentile(nulls, 95)),
                       "null_pvalue": float((1+np.count_nonzero(nulls >= observed))/(NULL_PERMS+1)),
                       "top5_electrodes": ",".join(str(i+1) for i in top),
                       "top5_abs_offsets": ",".join(f"{abs(beta[i]):.9g}" for i in top),
                       "offset_unit": "V per stored Injref/Mpat product"})
        print(f"A1_D3_P{p}_R2={observed:.12g}", flush=True)
    table = pd.DataFrame(result)
    write_csv(RUN / "contact_offsets.csv", [
        {"electrode": e, "is_hub": e in HUBS,
         **{f"P{p}_delta": vectors[p][e-1] for p in range(1, 5)}}
        for e in range(1, 33)])
    write_csv(RUN / "contact_offset_fits.csv", table)
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(1, 33)
    for e in HUBS:
        ax.axvspan(e-0.5, e+0.5, color="#f6e7a2", alpha=0.6)
    for p in range(1, 5):
        ax.plot(x, vectors[p], marker=".", linewidth=1.2, label=f"P{p}")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set(xlabel="Electrode (one-based)",
           ylabel="Fitted offset / Injref·Mpat unit",
           xticks=x, title="Contact-offset regressions; hub electrodes highlighted")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, RUN / "fig_contact_offsets.png")
    print("A1_PART_D3_COMPLETE", flush=True)
    return table


def report_markdown(descriptors, sym, orbit_summary, orbit_summary_no,
                    univariate, joint,
                    base_scores, d1, d2, d3, smax, adjerr, sigerr, sources):
    def table(cols, rows):
        return "\n".join(["| " + " | ".join(cols) + " |",
                         "| " + " | ".join(["---"]*len(cols)) + " |"] +
                        ["| " + " | ".join(map(str, row)) + " |" for row in rows])
    def f(value, decimals=5):
        q = float(value)
        return "inf (collinear)" if math.isinf(q) else (
            "NA" if not np.isfinite(q) else f"{q:.{decimals}g}")
    lines = ["# A1: EIT protocol and location-effect mechanisms", "",
        "**Scope:** exploratory, CPU only, frozen B0/classical scores; development TrainingData only.",
        "No model retraining, no frozen gate updates, no EvaluationData* or SIM_KTC32_V2 access.",
        "B0 training mask families: **C, R (seen)**. **D, P are unseen mask families**.", "",
        "## A. Physical mask descriptors and full FEM Jacobian", "",
        "- KTC 32 electrodes, 76 current injections, 31 differential measurements; 2356 channels.",
        "- 196 battery entries / 168 distinct physical masks; sample averages are at canonical-mask level.",
        "- 0-based mesh node indices; electrode 1 near +y. Full Jacobian stored in `J.npy`.",
        f"- Full Jacobian maximum singular value: {f(smax)}.",
        "- Effective ranks refer to fixed thresholds 1e-2 and 1e-3 of full-J s_max.",
        "- Ring r/R>0.6 divided into eight 45-degree sectors; ratios use per-node sqrt column-power.",
        "- M121 is present (N_valid=0) and is also excluded in sensitivity analyses.",
        "- Per-mask results: `descriptors.csv` (including C/R seen and D/P unseen tags).", "",
        "## B. Protocol symmetry and orbits", "",
        f"- Signed-pair protocol symmetries: {sym['n_strict']} of 64 dihedral maps: " +
        ", ".join(t["name"] for t in sym["strict_signed"]) + ".",
        f"- Sign-ignored symmetries: {sym['n_sign_ignored']} of 64: " +
        ", ".join(t["name"] for t in sym["sign_ignored"]) + ".",
        f"- Distinct observed protocol orbits: {sym['n_orbits_observed']}.",
        f"- Geometrically rotated masks (same family/k) in different protocol orbits: {sym['n_rotated_nonorbit_pairs']} pairs.",
        "- All pairs are in `orbit_pairs.csv`, `orbit_summary.csv`, `rotated_nonorbit_pairs.csv`.", "",
        table(["k", "Comparison", "Pairs", "B0 mean abs score diff", "Classical mean abs score diff"],
              [[r.k, r.comparison, r.n_pairs, f(r.mean_abs_B0), f(r.mean_abs_classical)]
               for r in orbit_summary.itertuples(index=False)]), "",
        "Orbit comparisons with M121 removed:", "",
        table(["k", "Comparison", "Pairs", "B0 mean abs score diff", "Classical mean abs score diff"],
              [[r.k, r.comparison, r.n_pairs, f(r.mean_abs_B0), f(r.mean_abs_classical)]
               for r in orbit_summary_no.itertuples(index=False)]), "",
        "## C. Mask-level explanatory analysis", "",
        "- Unit of analysis: 168 canonical physical masks, not 100800/33600 correlated observations.",
        "- Outcomes: B0 (600 samples/mask), classical (200 samples/mask), B0 − classical.",
        "- Base OLS: score ~ C(k) + N_valid. Candidate descriptors enter one at a time.",
        "- Permutation: 10000 within-k descriptor permutations, seed 0, Holm adjustment across nine descriptors separately per scenario/outcome.",
        "- CV R² gains are out-of-mask and out-of-family predictions; D/P were unseen in B0 training.",
        "- **In-sample** ΔR² and exploratory permutation statistics do not imply causal mechanisms.", ""]
    for scenario in ("with_M121", "without_M121"):
        lines += [f"### {scenario}", "",
                  table(["Target", "Descriptor", "ΔR²", "LOMO gain", "LOFO gain", "Holm p"],
                        [[r.target, r.descriptor, f(r.delta_R2), f(r.LOMO_R2_gain),
                          f(r.LOFO_R2_gain), f(r.p_Holm)]
                         for r in univariate[univariate.scenario.eq(scenario)].itertuples(index=False)]), "",
                  "Joint fully standardised (predictor and outcome) coefficients, with C(k) retained:", "",
                  table(["Target", "Descriptor", "Coefficient", "VIF", "Joint R²", "LOMO R²", "LOFO R²"],
                        [[r.target, r.descriptor, f(r.standardized_coefficient), f(r.VIF),
                          f(r.joint_R2), f(r.joint_LOMO_R2), f(r.joint_LOFO_R2)]
                         for r in joint[joint.scenario.eq(scenario)].itertuples(index=False)]), ""]
    lines += ["Figure: `fig_family_D.png` displays D (unseen) and C (seen), mask means and normalised descriptor trends.", "",
              "## D. Contact-impedance and offset mechanisms", "",
              "### D1. First-order CEM versus full FEM", "",
              "- Homogeneous sigma=1 S/m, baseline z=1e-6 Ω·m²; actual Injref currents retained.",
              f"- Solver current amplitude (stored Injref units): {f(d1.solver_current_amplitude_stored_units.iloc[0])}.",
              "- Electrode lengths sum quadratic-edge endpoints on the second-order FEM mesh.",
              f"- Globally checked first-order sign: {int(d1.corrected_formula_sign.iloc[0]):+d}.",
              f"- Adjoint contact derivative relative FD check: {f(adjerr)}; scalar sigma derivative check: {f(sigerr)}.",
              table(["Electrode", "Δz (Ω m²)", "FEM vs predicted rel. error", "on-current energy fraction", "<0.1"],
                    [[r.electrode, f(r.delta_z_ohm_m2), f(r.relative_error),
                      f(r.energy_oncurrent_fraction), r.first_order_reproduced_lt_0p1]
                     for r in d1.itertuples(index=False)]), "",
              "The 0.1 threshold applies individually; no success is assumed.", "",
              "### D2. Real reference CEM fit", "",
              f"- Fitted sigma_bg: {f(d2['sigma_bg_S_per_m'])} S/m.",
              f"- Fit evaluations: {d2['iterations_or_nfev']}/50; optimiser success: {d2['converged_by_optimizer']}.",
              f"- Whole-reference relative misfit: {f(d2['relative_misfit_before'])} → {f(d2['relative_misfit_after'])}.",
              f"- on-current relative misfit: {f(d2['oncurrent_relative_misfit_before'])} → {f(d2['oncurrent_relative_misfit_after'])}.",
              "- Electrode contact parameters: `contact_reference_z.csv` (Ω·m²).", "",
              "### D3. Phantom-specific on-current offset regression", "",
              "- 32-column signed design on 284 overlapping current/measurement channels.",
              "- Null: 1000 independent nonzero-entry sign flips (seed 0); whole-column sign flips are not a valid null.",
              table(["Phantom", "R²", "Null mean R²", "Null p95 R²", "Null p", "Five strongest electrodes"],
                    [[f"P{r.phantom}", f(r.R2), f(r.null_mean_R2), f(r.null_p95_R2),
                      f(r.null_pvalue), r.top5_electrodes]
                     for r in d3.itertuples(index=False)]), "",
              "- `fig_contact_offsets.png` shows all P1–P4 offsets; hub electrodes highlighted.",
              f"- Design numerical rank: {int(d3.design_rank.iloc[0])}/32; interpret individual offsets cautiously if deficient.",
              f"- P4 R² minus maximum P1–P3 R²: {f(float(d3[d3.phantom.eq(4)].R2.iloc[0]) - float(d3[d3.phantom.isin([1,2,3])].R2.max()))} (descriptive only).",
              "- Distinct P4 offset mechanism is not established without an independent criterion or test.", "",
              "## Provenance and limitations", "",
              f"- Source checksums recorded: {len(sources)} files.",
              "- Contact fit is a first-order CEM-parameter diagnostic, not clinical calibration.",
              "- Any rank deficiency or solver convergence limitation is recorded in the output.", "",
              "Exploratory mechanism analysis; no model, gate or frozen result changed; Director decides.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="A1 CPU-only exploratory mechanism analysis")
    parser.add_argument("--preflight", action="store_true",
                        help="Only verify frozen inputs and protocol; create no files")
    args = parser.parse_args()
    started = utc()
    clock = time.perf_counter()
    inputs = preflight()
    KTCFwd, KTCMeshing = load_vendor()
    inj, mpat, reference, real, unique, oed = load_inputs()
    oncur, design = channel_roles(inj, mpat)
    b0 = mask_scores("04_runs/EAG_S06_eval_seed42/scores_unique.parquet", 100800, 600)
    classical = mask_scores("04_runs/EAG_S08_classical/scores_unique.parquet", 33600, 200)
    mids = {m["id"] for m in unique}
    hard(set(b0) == set(classical) == mids, "Mask IDs disagree across scores")
    if args.preflight:
        print("A1_READ_ONLY_PREFLIGHT_PASS", flush=True)
        print("A1_NO_FILES_MODIFIED", flush=True)
        return
    RUN.mkdir(parents=True, exist_ok=False)
    status, err = "HARD_STOP", None
    try:
        meshd = loadmat(safe("03_scripts/ktc_vendor/Mesh_sparse.mat"))
        mesh = mesh_from_mat(meshd, "", KTCMeshing)
        mesh2 = mesh_from_mat(meshd, "2", KTCMeshing)
        n = len(mesh.g)
        hard(n > 0 and len(mesh2.elfaces) == 32, "Unexpected sparse KTC mesh")
        solver = KTCFwd.EITFEM(mesh2, inj, mpat, np.ones((31, 76), bool))
        # The vendor default clamps at 1e-6; this A1 requirement is >= 1e-9.
        solver.zmin = 1e-9
        J = np.asarray(solver.Jacobian(np.ones((n, 1)),
                                       np.full((32, 1), 1e-6)), dtype=float)
        hard(J.shape == (NC, n) and np.isfinite(J).all(), "Full Jacobian invalid")
        atomic_npy(RUN / "J.npy", J)
        print("A1_J_SHA256=" + sha256(RUN / "J.npy"), flush=True)
        descriptors, smax = calculate_descriptors(unique, inj, mpat, J, mesh.g)
        symmetry, unsigned = protocol_symmetries(inj, mpat)
        sym, orbit_summary, orbit_summary_no = analyze_orbits(
            unique, descriptors, symmetry, unsigned, b0, classical)
        urows, joint, scoretable = analyze_statistics(descriptors, b0, classical)
        plot_families(scoretable)
        segments, lengths = segment_matrices(mesh2, solver)
        d1, sign, adjerr, sigerr = contact_forward_checks(
            solver, n, segments, lengths, inj, mpat, oncur)
        d2 = fit_reference_cem(solver, n, segments, reference, oncur)
        d3 = fit_offsets(design, oncur, real, reference)
        report = report_markdown(descriptors, sym, orbit_summary,
                                 orbit_summary_no, urows, joint,
                                 scoretable, d1, d2, d3, smax, adjerr, sigerr, inputs)
        atomic_text(REPORT, report)
        write_json(RUN / "a1_result.json", {"status": "COMPLETE", "n_masks": 168,
            "n_measurements": NC, "on_current_channels": int(oncur.sum()),
            "training_families_seen": ["C", "R"], "unseen_families": ["D", "P"],
            "jacobian_shape": list(J.shape), "jacobian_sha256": sha256(RUN / "J.npy"),
            "n_protocol_symmetries_signed": sym["n_strict"],
            "n_protocol_symmetries_unsigned": sym["n_sign_ignored"],
            "first_order_tests_lt_0p1": int(d1.first_order_reproduced_lt_0p1.sum()),
            "first_order_tests_total": len(d1), "CEM_reference_fit": d2,
            "contact_offset_R2": {f"P{int(r.phantom)}": float(r.R2)
                                  for r in d3.itertuples(index=False)},
            "frozen_gates_changed": False, "sealed_test_performed": False})
        status = "COMPLETE"
        print("A1_ALL_SECTIONS_COMPLETE", flush=True)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print("A1_HARD_STOP=" + err, flush=True)
        raise
    finally:
        outputs = {p.name: sha256(p) for p in sorted(RUN.iterdir()) if p.is_file()}
        write_json(RUN / "provenance.json", {
            "status": status, "error": err, "script": SCRIPT_REL,
            "script_sha256": sha256(__file__), "input_sha256": inputs,
            "output_sha256": outputs, "report": REPORT_REL,
            "report_sha256": sha256(REPORT) if REPORT.is_file() else None,
            "CPU_only": True, "torch_imported": False,
            "frozen_results_changed": False, "sealed_test_performed": False,
            "start_utc": started, "end_utc": utc(),
            "wall_seconds": time.perf_counter()-clock,
            "versions": {"python": sys.version, "numpy": np.__version__,
                         "pandas": pd.__version__, "scipy": scipy.__version__,
                         "matplotlib": matplotlib.__version__}})
    print("A1_REPORT_SHA256=" + sha256(REPORT), flush=True)
    print("A1_PROVENANCE_SHA256=" + sha256(RUN / "provenance.json"), flush=True)
    print("A1_EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
