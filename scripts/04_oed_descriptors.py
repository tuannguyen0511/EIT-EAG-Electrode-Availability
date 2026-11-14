from pathlib import Path
from time import perf_counter
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.linalg import cholesky, solve_triangular

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "03_scripts/ktc_vendor"
RUN = ROOT / "04_runs/EAG_S04_oed"

DATA = ROOT / "01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python"
MESH_PATH = DATA / "Mesh_sparse.mat"
REF_PATH = DATA / "TrainingData/ref.mat"

BATTERY_PATH = (
    ROOT / "04_runs/EAG_S02_masks_A1/mask_battery_v1.json"
)
BATTERY_SHA = (
    "bf71659b1cf2c87b7e48550cec928dff75d164493710480a15b87547e8dd93f7"
)


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD STOP: " + message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mesh_from_mat(d, suffix):
    """Exact mesh construction sequence from audited S01."""
    if suffix == "":
        hkey, gkey = "H", "g"
        fkey, ekey, nkey = "elfaces", "ElementE", "Node"
        tkey = "Element"
    else:
        hkey, gkey = "H2", "g2"
        fkey, ekey, nkey = "elfaces2", "Element2E", "Node2"
        tkey = "Element2"

    H = d[hkey]
    g = d[gkey]
    elfaces = d[fkey][0].tolist()

    element_t = d[tkey]["Topology"].tolist()
    for k in range(len(element_t)):
        element_t[k] = element_t[k][0].flatten()

    element_e = d[ekey].tolist()
    for k in range(len(element_e)):
        if len(element_e[k][0]) > 0:
            v = element_e[k][0][0]
            element_e[k] = [v[0], v[1:len(v)]]
        else:
            element_e[k] = []

    node_c = d[nkey]["Coordinate"]
    node_e = d[nkey]["ElementConnection"]

    nodes = [
        KTCMeshing.NODE(coord[0].flatten(), [])
        for coord in node_c
    ]
    for k in range(node_c.shape[0]):
        nodes[k].ElementConnection = node_e[k][0].flatten()

    elements = [
        KTCMeshing.ELEMENT(ind, [])
        for ind in element_t
    ]
    for k in range(len(element_t)):
        elements[k].Electrode = element_e[k]

    return KTCMeshing.Mesh(H, g, elfaces, nodes, elements)


def physical_mask(e_off, inj, mpat):
    """1-based electrode indices; injection-major flattening."""
    off = np.asarray(e_off, dtype=np.int64).reshape(-1)

    hard(len(np.unique(off)) == len(off),
         "duplicate disabled electrode")
    hard(bool(np.all((off >= 1) & (off <= 32))),
         "E_off outside 1..32")

    if len(off):
        inj_ok = ~np.any(inj[off - 1, :] != 0, axis=0)
        meas_ok = ~np.any(mpat[off - 1, :] != 0, axis=0)
    else:
        inj_ok = np.ones(76, dtype=bool)
        meas_ok = np.ones(31, dtype=bool)

    mask = (inj_ok[:, None] & meas_ok[None, :]).reshape(-1)
    hard(mask.shape == (2356,), "mask length mismatch")

    return mask, int(inj_ok.sum())


def posterior_stats(precision, block_size=128):
    """
    Exact trace(A^-1) and logdet(A) from Cholesky.
    Block triangular solves bound temporary memory.
    No explicit inverse of posterior precision.
    """
    hard(np.isfinite(precision).all(),
         "nonfinite posterior precision")

    C = cholesky(
        precision,
        lower=True,
        check_finite=False
    )

    diagonal = np.diag(C)
    hard(bool(np.all(diagonal > 0)),
         "nonpositive Cholesky diagonal")

    logdet_precision = float(
        2.0 * np.log(diagonal).sum()
    )

    n = precision.shape[0]
    trace_inverse = 0.0

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        width = stop - start

        rhs = np.zeros((n, width), dtype=np.float64)
        rhs[start + np.arange(width), np.arange(width)] = 1.0

        # C * Y = I_block.
        # trace(A^-1) = ||C^-1||_F^2.
        Y = solve_triangular(
            C, rhs,
            lower=True,
            check_finite=False
        )

        trace_inverse += float(np.sum(Y * Y))

    hard(np.isfinite(trace_inverse) and trace_inverse > 0,
         "invalid posterior covariance trace")
    hard(np.isfinite(logdet_precision),
         "invalid precision log determinant")

    return trace_inverse, logdet_precision


def main():
    import pyarrow  # Required Parquet engine.

    hard(not RUN.exists(), "S04 output already exists")

    for p in (MESH_PATH, REF_PATH, BATTERY_PATH):
        hard(p.is_file(), f"missing required input: {p}")
        hard("evaluationdata" not in str(p).lower(),
             "sealed data path prohibited")

    hard(sha256(BATTERY_PATH) == BATTERY_SHA,
         "frozen battery SHA256 mismatch")

    battery = json.loads(
        BATTERY_PATH.read_text(encoding="utf-8")
    )
    records = battery["masks"]

    hard(len(records) == 196, "battery must contain 196 masks")
    hard(battery.get("n_masks") == 196,
         "battery declared count mismatch")
    hard(
        "injection-major" in battery.get("ordering", "").lower(),
        "unexpected battery measurement ordering"
    )

    ids = [r["id"] for r in records]
    hard(len(set(ids)) == 196, "duplicate mask IDs")

    full_records = [
        r for r in records
        if int(r["k"]) == 0
    ]
    hard(len(full_records) == 28,
         f"expected 28 full masks, got {len(full_records)}")
    for r in full_records:
        hard(
            r["E_off"] == []
            and int(r["N_valid"]) == 2356
            and int(r["N_inj"]) == 76,
            f"invalid full-mask metadata: {r['id']}"
        )

    ref = loadmat(REF_PATH)
    hard(all(k in ref for k in ("Injref", "Mpat", "Uelref")),
         "missing KTC reference fields")

    inj = np.asarray(ref["Injref"], dtype=np.float64)
    mpat = np.asarray(ref["Mpat"], dtype=np.float64)
    uref = np.asarray(
        ref["Uelref"], dtype=np.float64
    ).reshape(-1)

    hard(inj.shape == (32, 76), "Injref shape mismatch")
    hard(mpat.shape == (32, 31), "Mpat shape mismatch")
    hard(uref.shape == (2356,), "Uelref shape mismatch")
    hard(np.isfinite(uref).all(), "nonfinite Uelref")

    masks = []
    for r in records:
        mask, n_inj = physical_mask(
            r["E_off"], inj, mpat
        )

        hard(int(mask.sum()) == int(r["N_valid"]),
             f"N_valid mismatch: {r['id']}")
        hard(n_inj == int(r["N_inj"]),
             f"N_inj mismatch: {r['id']}")

        masks.append(mask)

    hard(
        all(
            np.all(masks[ids.index(r["id"])])
            for r in full_records
        ),
        "one or more full masks are not all valid"
    )

    print("S04 PREFLIGHT PASS", flush=True)
    print("BATTERY_SHA256:", BATTERY_SHA, flush=True)
    print("MASK_COUNT:", len(records), flush=True)

    RUN.mkdir(parents=True, exist_ok=False)
    start_time = perf_counter()

    try:
        mesh_data = loadmat(MESH_PATH)
        mesh = mesh_from_mat(mesh_data, "")
        mesh2 = mesh_from_mat(mesh_data, "2")

        hard(len(mesh2.elfaces) == 32,
             "mesh electrode count mismatch")

        n = len(mesh.g)
        sigma0 = np.ones((n, 1), dtype=np.float64)
        z = np.full((32, 1), 1e-6, dtype=np.float64)

        print("SPARSE_MESH_NODES:", n, flush=True)

        print("Computing KTC smoothness prior...", flush=True)
        prior = KTCRegularization.SMPrior(
            mesh.g, 0.115, 0.05**2, sigma0
        )
        L = np.asarray(prior.L, dtype=np.float64)

        hard(L.shape == (n, n), "prior shape mismatch")
        hard(np.isfinite(L).all(), "nonfinite prior")

        reg = L.T @ L

        print("Computing full-data Jacobian...", flush=True)
        solver = KTCFwd.EITFEM(
            mesh2,
            inj,
            mpat,
            np.ones((31, 76), dtype=bool)
        )

        J = np.asarray(
            solver.Jacobian(sigma0.copy(), z.copy()),
            dtype=np.float64
        )

        hard(J.shape == (2356, n),
             f"Jacobian shape mismatch: {J.shape}")
        hard(np.isfinite(J).all(), "nonfinite Jacobian")

        # Exact diagonal noise model of KTC SetInvGamma:
        # two independent variance contributions, in percent.
        maximum = float(np.max(np.abs(uref)))
        hard(maximum > 0, "zero reference voltage")

        variance = (
            (0.05 / 100.0 * np.abs(uref)) ** 2
            + (0.01 / 100.0 * maximum) ** 2
        )
        hard(bool(np.all(variance > 0)),
             "invalid measurement noise variance")

        weights = 1.0 / variance
        weighted_J = J * np.sqrt(weights)[:, None]

        print("Computing full posterior...", flush=True)
        A_full = reg + weighted_J.T @ weighted_J

        trace_full, logdet_full = posterior_stats(A_full)

        print(
            f"FULL trace={trace_full:.9g} "
            f"logdet_precision={logdet_full:.9g}",
            flush=True
        )

        rows = []

        for index, (r, mask) in enumerate(
            zip(records, masks), start=1
        ):
            if int(r["k"]) == 0:
                trace_m = trace_full
                logdet_m = logdet_full
            else:
                Jm = weighted_J[mask, :]
                A_m = reg + Jm.T @ Jm
                trace_m, logdet_m = posterior_stats(A_m)

            oed_a = float(trace_m / trace_full)
            oed_d = float(logdet_full - logdet_m)

            hard(np.isfinite(oed_a) and np.isfinite(oed_d),
                 f"nonfinite OED: {r['id']}")
            hard(oed_a >= 1.0 - 1e-5,
                 f"OED_A below full reference: {r['id']}")
            hard(oed_d >= -1e-5,
                 f"OED_D below full reference: {r['id']}")

            rows.append({
                "id": r["id"],
                "family": r["family"],
                "k": int(r["k"]),
                "N_valid": int(r["N_valid"]),
                "N_inj": int(r["N_inj"]),
                "OED_A": oed_a,
                "OED_D": oed_d,
            })

            if index % 10 == 0 or index == len(records):
                print(
                    f"OED_PROGRESS {index}/{len(records)} "
                    f"elapsed_s={perf_counter()-start_time:.1f}",
                    flush=True
                )

        df = pd.DataFrame(rows)

        hard(
            df.columns.tolist() == [
                "id", "family", "k", "N_valid",
                "N_inj", "OED_A", "OED_D"
            ],
            "OED output schema mismatch"
        )
        hard(df["id"].tolist() == ids,
             "OED output ID/order mismatch")
        hard(len(df) == 196, "OED output row count mismatch")
        hard(not df.isna().any().any(),
             "missing OED output values")

        full_rows = df.loc[df["k"] == 0]
        hard(len(full_rows) == len(full_records),
             "full-mask output count mismatch")
        hard(
            bool(np.all(
                np.abs(full_rows["OED_A"].to_numpy() - 1.0)
                < 1e-10
            )),
            "full-mask OED_A mismatch"
        )
        hard(
            bool(np.all(
                np.abs(full_rows["OED_D"].to_numpy())
                < 1e-10
            )),
            "full-mask OED_D mismatch"
        )

        c_means = (
            df.loc[df["family"] == "C"]
            .groupby("k")[["OED_A", "OED_D"]]
            .mean()
            .sort_index()
        )

        hard(
            list(c_means.index) == [0, 2, 4, 6, 8, 10, 12],
            "family C k coverage mismatch"
        )

        c_means.to_csv(RUN / "monotonic_C.csv")

        for column in ("OED_A", "OED_D"):
            values = c_means[column].to_numpy()
            diffs = np.diff(values)
            tolerance = 1e-6 * np.maximum(
                1.0, np.abs(values[:-1])
            )

            hard(
                bool(np.all(diffs >= -tolerance)),
                f"family C monotonicity failed: {column}; "
                f"diffs={diffs.tolist()}"
            )

        output = RUN / "oed_battery_v1.parquet"
        df.to_parquet(
            output, engine="pyarrow", index=False
        )

        check = pd.read_parquet(output, engine="pyarrow")
        hard(check.shape == df.shape,
             "Parquet roundtrip shape mismatch")
        hard(check["id"].tolist() == df["id"].tolist(),
             "Parquet mask order mismatch")
        hard(check.columns.tolist() == df.columns.tolist(),
             "Parquet schema mismatch")

        output_sha = sha256(output)
        (RUN / "oed_battery_v1.parquet.sha256").write_text(
            f"{output_sha}  oed_battery_v1.parquet\n",
            encoding="utf-8"
        )

        evidence = {
            "status": "S04_HARD_PASS",
            "battery_sha256": BATTERY_SHA,
            "mesh_sha256": sha256(MESH_PATH),
            "reference_sha256": sha256(REF_PATH),
            "script_sha256": sha256(Path(__file__)),
            "output_sha256": output_sha,
            "n_masks": len(df),
            "sparse_mesh_nodes": n,
            "sigma0": 1.0,
            "contact_impedance": 1e-6,
            "prior_corr_length": 0.115,
            "prior_variance": 0.05**2,
            "noise_percent_relative": 0.05,
            "noise_percent_max": 0.01,
            "trace_full": trace_full,
            "logdet_precision_full": logdet_full,
            "elapsed_s": perf_counter() - start_time,
            "family_C_monotonic": True,
            "posterior_method": "Cholesky exact trace and logdet",
            "V2_accessed": False,
            "sealed_evaluation_accessed": False,
        }

        (RUN / "status.json").write_text(
            json.dumps(evidence, indent=2),
            encoding="utf-8"
        )

        print("S04_HARD_PASS", flush=True)
        print("OUTPUT:", output, flush=True)
        print("SHA256:", output_sha, flush=True)
        print("ELAPSED_S:", evidence["elapsed_s"], flush=True)
        print("A2_UNTOUCHED", flush=True)

    except BaseException as exc:
        failure = {
            "status": "S04_HARD_FAIL",
            "error": repr(exc),
            "elapsed_s": perf_counter() - start_time,
        }
        (RUN / "status.json").write_text(
            json.dumps(failure, indent=2),
            encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    sys.path.insert(0, str(VENDOR))

    # Reuse the S01-audited shim for an unused optional import.
    import importlib.util
    import re
    import types

    if importlib.util.find_spec("KTCcircmesh") is None:
        meshing_source = (VENDOR / "KTCMeshing.py").read_text(
            encoding="utf-8-sig"
        )

        match = re.search(
            r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$",
            meshing_source,
        )
        hard(match is not None, "unexpected KTCMeshing import")

        remaining = (
            meshing_source[:match.start()]
            + meshing_source[match.end():]
        )
        hard(
            "KTCcircmesh" not in remaining,
            "KTCcircmesh actively used; shim prohibited"
        )

        sys.modules["KTCcircmesh"] = types.ModuleType(
            "KTCcircmesh"
        )
        print(
            "S04: unused KTCcircmesh import safely shimmed",
            flush=True
        )

    import KTCFwd
    import KTCMeshing
    import KTCRegularization

    main()
