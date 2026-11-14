"""S03a coordinate convention diagnostic; no vendor modification."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "03_scripts/03b_parity_check.py"
MAT = (
    ROOT / "04_runs/EAG_S03a_FEM_diagnostic/"
    "matlab_reference.mat"
)
OUT = ROOT / "04_runs/EAG_S03a_coordinate_diagnostic"


def require(ok, message):
    if not ok:
        raise RuntimeError("STOP: " + message)


def relative(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    require(a.shape == b.shape, "Comparison shape mismatch")
    require(np.linalg.norm(b) > 0, "Zero reference norm")
    return {
        "rel_L2": float(
            np.linalg.norm(a-b) / np.linalg.norm(b)
        ),
        "rel_Linf": float(
            np.max(np.abs(a-b)) / np.max(np.abs(b))
        ),
    }


def matrix_error(a, b):
    a = a.tocsr()
    b = b.tocsr()
    require(a.shape == b.shape, "Matrix shape mismatch")
    delta = (a-b).tocsr()
    delta.eliminate_zeros()
    return {
        "rel_frobenius": float(
            np.linalg.norm(delta.data) / np.linalg.norm(b.data)
        ),
        "max_abs": float(
            np.max(np.abs(delta.data))
        ) if delta.nnz else 0.0,
        "nnz_difference": int(delta.nnz),
    }


def main():
    require(OLD.is_file(), "Original parity checker missing")
    require(MAT.is_file(), "MATLAB reference export missing")
    require(not OUT.exists(), "Diagnostic output already exists")

    spec = importlib.util.spec_from_file_location(
        "s03a_checker_readonly", OLD
    )
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)

    KTCMeshing, KTCFwd, _ = old.bootstrap_vendor()
    mesh = old.dense_mesh_from_mat(KTCMeshing)

    g = np.asarray(mesh.g, dtype=float)
    node_g = np.vstack([
        np.asarray(node.Coordinate, dtype=float).reshape(2)
        for node in mesh.Node
    ])
    require(g.shape == node_g.shape, "Node coordinate shape")

    alpha = float(np.sum(g*node_g) / np.sum(g*g))
    fit_error = float(
        np.linalg.norm(node_g-alpha*g)
        / np.linalg.norm(node_g)
    )
    r_g = np.linalg.norm(g, axis=1)
    r_node = np.linalg.norm(node_g, axis=1)

    coordinates = {
        "node_coordinate_over_g_scale": alpha,
        "uniform_scale_fit_relative_error": fit_error,
        "g_max_radius": float(r_g.max()),
        "node_max_radius": float(r_node.max()),
        "g_bounds": [
            g.min(axis=0).tolist(),
            g.max(axis=0).tolist(),
        ],
        "node_bounds": [
            node_g.min(axis=0).tolist(),
            node_g.max(axis=0).tolist(),
        ],
    }

    print(
        "COORDINATE CONVENTIONS:",
        json.dumps(coordinates, indent=2),
        flush=True,
    )

    d = loadmat(MAT)
    ref = loadmat(old.REF_DIR / "ref.mat")
    inj = np.asarray(ref["Injref"], dtype=float)
    mpat = np.asarray(ref["Mpat"], dtype=float)
    sigma = np.asarray(d["sigma_mat"], dtype=float)
    z = np.asarray(d["z_mat"], dtype=float)

    require(sigma.shape == (len(g), 1), "Sigma shape")
    require(z.shape == (32, 1), "Contact impedance shape")

    # Read-only matrix exported from the original MATLAB solver.
    A_mat = d["A_mat"].tocsr()
    b_mat = np.asarray(d["b_mat"], dtype=float)
    theta_mat = np.asarray(d["theta_mat"], dtype=float)
    U_mat = np.asarray(d["U_mat"], dtype=float)

    mat_residual = relative(
        A_mat @ theta_mat, b_mat
    )
    print(
        "MATLAB A*THETA VS b:",
        mat_residual,
        flush=True,
    )

    result = {
        "status": "DIAGNOSTIC_ONLY",
        "coordinates": coordinates,
        "matlab_system_residual": mat_residual,
    }

    if not (
        fit_error < 1e-10
        and np.isfinite(alpha)
        and alpha > 0
        and abs(alpha-1.0) > 1e-6
    ):
        print(
            "NO UNIFORM COORDINATE SCALE MISMATCH: "
            "Do not alter mesh. Further diagnosis required.",
            flush=True,
        )
        result["coordinate_alignment_attempted"] = False

    else:
        # Shallow copy: preserve original mesh, vendor and pilot.
        # The candidate coordinates come directly from Mesh_dense.mat.
        aligned = copy.copy(mesh)
        aligned.g = node_g.copy()

        solver = KTCFwd.EITFEM(
            aligned, inj, mpat,
            vincl=np.ones(2356, dtype=bool),
        )

        print(
            "CANDIDATE REFERENCE FORWARD SOLVE...",
            flush=True,
        )
        U_py = np.asarray(
            solver.SolveForward(
                sigma.copy(), z.copy()
            ),
            dtype=float,
        ).reshape(-1, 1)

        A_py = solver.A.tocsr()
        n = len(g)

        blocks = {
            "A_full": matrix_error(A_py, A_mat),
            "A_nodes": matrix_error(
                A_py[:n, :n], A_mat[:n, :n]
            ),
            "A_coupling": matrix_error(
                A_py[:n, n:], A_mat[:n, n:]
            ),
            "A_electrodes": matrix_error(
                A_py[n:, n:], A_mat[n:, n:]
            ),
        }

        for name, metric in blocks.items():
            print(name, json.dumps(metric), flush=True)

        electrode_py = A_py[n:, n:].toarray()
        electrode_mat = A_mat[n:, n:].toarray()
        nonzero = np.abs(electrode_mat) > 1e-12
        ratios = electrode_py[nonzero] / electrode_mat[nonzero]

        print(
            "ELECTRODE ENTRY RATIOS:",
            "min=", float(ratios.min()),
            "median=", float(np.median(ratios)),
            "max=", float(ratios.max()),
            flush=True,
        )

        comparisons = {
            "b": relative(solver.b, b_mat),
            "theta": relative(solver.theta, theta_mat),
            "U_reference": relative(U_py, U_mat),
            "python_system_residual": relative(
                A_py @ solver.theta, solver.b
            ),
        }

        for name, metric in comparisons.items():
            print(name, json.dumps(metric), flush=True)

        result.update({
            "coordinate_alignment_attempted": True,
            "matrix_blocks": blocks,
            "electrode_ratio_min": float(ratios.min()),
            "electrode_ratio_median": float(np.median(ratios)),
            "electrode_ratio_max": float(ratios.max()),
            "comparisons": comparisons,
        })

        reference_pass = (
            max(comparisons["U_reference"].values()) < 1e-6
        )
        result["reference_parity_under_candidate"] = (
            reference_pass
        )

        if reference_pass:
            print(
                "REFERENCE PARITY CANDIDATE PASS. "
                "Testing pilot samples 1-5...",
                flush=True,
            )
            rows = []

            for i in range(1, 6):
                matlab_u, _, sigma_i, _ = old.load_sample(
                    i, n
                )
                python_u = np.asarray(
                    solver.SolveForward(
                        sigma_i.reshape(-1, 1).copy(),
                        z.copy(),
                    )
                ).reshape(-1)

                errors = relative(python_u, matlab_u)
                rows.append({
                    "sample": i,
                    **errors,
                    "pass": max(errors.values()) < 1e-6,
                })
                print(
                    "SAMPLE", i,
                    json.dumps(rows[-1]),
                    flush=True,
                )

            result["five_pilot_samples"] = rows
            result["candidate_all_six_parity_pass"] = all(
                row["pass"] for row in rows
            )
        else:
            print(
                "REFERENCE PARITY STILL FAILS. "
                "Do not test further samples or relax threshold.",
                flush=True,
            )
            result["candidate_all_six_parity_pass"] = False

    OUT.mkdir(parents=True, exist_ok=False)
    output = OUT / "coordinate_parity_diagnostic.json"

    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")

    print("DIAGNOSTIC SAVED:", output, flush=True)
    print("A3 STATUS: BLOCKED pending formal HARD checks")


if __name__ == "__main__":
    main()
