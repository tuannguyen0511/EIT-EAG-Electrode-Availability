"""Independent S03a diagnostic. Never modifies vendor or pilot data."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "04_runs/EAG_S03a_FEM_diagnostic"
MAT = RUN / "matlab_reference.mat"
CHECK = ROOT / "03_scripts/03b_parity_check.py"


def require(condition, message):
    if not condition:
        raise RuntimeError("STOP: " + message)


def load_existing_checker():
    spec = importlib.util.spec_from_file_location(
        "s03a_original_checker", CHECK
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sparse_stats(label, python_matrix, matlab_matrix):
    a = python_matrix.tocsr()
    b = matlab_matrix.tocsr()
    require(a.shape == b.shape, f"{label}: shape mismatch")
    delta = (a-b).tocsr()
    delta.eliminate_zeros()

    norm_b = float(np.linalg.norm(b.data))
    norm_d = float(np.linalg.norm(delta.data))
    max_d = (
        float(np.max(np.abs(delta.data)))
        if delta.nnz else 0.0
    )
    result = {
        "shape": list(a.shape),
        "nnz_python": int(a.nnz),
        "nnz_matlab": int(b.nnz),
        "nnz_difference": int(delta.nnz),
        "relative_frobenius": norm_d / norm_b if norm_b else 0,
        "max_absolute_difference": max_d,
    }
    print(f"{label}:", json.dumps(result), flush=True)
    return result


def dense_stats(label, python_array, matlab_array):
    a = np.asarray(python_array, dtype=float)
    b = np.asarray(matlab_array, dtype=float)
    require(a.shape == b.shape, f"{label}: shape mismatch")
    delta = a-b
    result = {
        "shape": list(a.shape),
        "relative_L2": float(
            np.linalg.norm(delta) / np.linalg.norm(b)
        ),
        "relative_Linf_global": float(
            np.max(np.abs(delta)) / np.max(np.abs(b))
        ),
    }
    print(f"{label}:", json.dumps(result), flush=True)
    return result


def main():
    require(MAT.is_file(), "MATLAB diagnostic export missing")
    require(CHECK.is_file(), "Original checker missing")

    old = load_existing_checker()
    KTCMeshing, KTCFwd, KTCAux = old.bootstrap_vendor()
    mesh = old.dense_mesh_from_mat(KTCMeshing)

    data = loadmat(MAT)
    ref = loadmat(old.REF_DIR / "ref.mat")
    inj = np.asarray(ref["Injref"], dtype=float)
    mpat = np.asarray(ref["Mpat"], dtype=float)

    solver = KTCFwd.EITFEM(
        mesh, inj, mpat,
        vincl=np.ones(2356, dtype=bool),
    )
    sigma = np.asarray(data["sigma_mat"], dtype=float)
    z = np.asarray(data["z_mat"], dtype=float)

    print("PYTHON REFERENCE SOLVE...", flush=True)
    u_py = np.asarray(
        solver.SolveForward(sigma.copy(), z.copy())
    ).reshape(-1, 1)

    n = len(mesh.g)
    A_py = solver.A.tocsr()
    A_mat = data["A_mat"].tocsr()

    results = {
        "A_full": sparse_stats("A_full", A_py, A_mat),
        "A_nodes": sparse_stats(
            "A_nodes", A_py[:n, :n], A_mat[:n, :n]
        ),
        "A_coupling": sparse_stats(
            "A_coupling", A_py[:n, n:], A_mat[:n, n:]
        ),
        "A_electrodes": sparse_stats(
            "A_electrodes", A_py[n:, n:], A_mat[n:, n:]
        ),
        "b": dense_stats(
            "b", solver.b, data["b_mat"]
        ),
        "theta": dense_stats(
            "theta", solver.theta, data["theta_mat"]
        ),
        "U": dense_stats(
            "U", u_py, data["U_mat"]
        ),
    }

    # Validate electrode-node ordering from the imported MATLAB mesh.
    electrode_count = np.zeros(32, dtype=int)
    midpoint_errors = []
    for element in mesh.Element:
        if not element.Electrode:
            continue
        electrode_id, ind = element.Electrode
        electrode_count[electrode_id] += 1
        a, b, c = mesh.g[ind]
        length = np.linalg.norm(c-a)
        require(length > 0, "Zero-length electrode edge")
        midpoint_errors.append(
            float(np.linalg.norm(b - (a+c)/2) / length)
        )

    results["electrode_geometry"] = {
        "elements_per_electrode": electrode_count.tolist(),
        "max_relative_midpoint_error": max(midpoint_errors),
    }
    print(
        "ELECTRODE GEOMETRY:",
        json.dumps(results["electrode_geometry"]),
        flush=True,
    )

    # FIRST-ORDER interpolation mesh: only vertices 0,2,4.
    # This is a smoke test on 1024 pixel centers, not the 10-image gate.
    vertex_ids = np.unique(
        mesh.H[:, [0, 2, 4]].reshape(-1)
    )
    g1 = mesh.g[vertex_ids]
    H1 = np.searchsorted(
        vertex_ids, mesh.H[:, [0, 2, 4]]
    )
    first_mesh = SimpleNamespace(
        g=g1, H=H1, Node=[]
    )

    print(
        "FIRST-ORDER INTERPOLATION:",
        len(g1), "vertices,", len(H1), "triangles",
        flush=True,
    )

    sample = old.load_sample(1, n)
    sigma1 = sample[2][vertex_ids].reshape(-1, 1)
    gt = sample[3]

    rows = np.arange(4, 256, 8)
    cols = np.arange(4, 256, 8)
    x = -0.115 + (cols+0.5)*(0.23/256)
    y = +0.115 - (rows+0.5)*(0.23/256)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack((X.ravel(), Y.ravel()))

    interpolated, _, _ = KTCAux.Interpolate2Newmesh2DNode(
        first_mesh.g,
        first_mesh.H,
        first_mesh.Node,
        sigma1,
        pts,
        [],
    )

    values = np.asarray(interpolated).reshape(-1)
    predicted = np.zeros(values.shape, dtype=np.uint8)
    predicted[values < (0.125+0.745)/2] = 1
    predicted[values > (0.745+5.0)/2] = 2
    predicted[X.ravel()**2 + Y.ravel()**2 > 0.115**2] = 0

    actual = gt[np.ix_(rows, cols)].reshape(-1)
    smoke_accuracy = float(np.mean(predicted == actual))
    results["GT_smoke"] = {
        "n_points": len(pts),
        "first_order_vertices": len(g1),
        "pixel_accuracy_sample1_subsample": smoke_accuracy,
        "status": "DIAGNOSTIC ONLY; NOT A3 HARD GATE",
    }
    print(
        "GT FIRST-ORDER SMOKE:",
        json.dumps(results["GT_smoke"]),
        flush=True,
    )

    output = RUN / "python_matrix_comparison.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    print("DIAGNOSTIC COMPLETE:", output, flush=True)
    print("A3 REMAINS BLOCKED UNTIL FORMAL HARD CHECKS PASS")


if __name__ == "__main__":
    main()
