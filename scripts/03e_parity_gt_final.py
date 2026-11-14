"""EIT_EAG S03a formal revalidation after mesh-coordinate diagnosis."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy import sparse
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "03_scripts/03b_parity_check.py"
GEN = ROOT / "03_scripts/03_sim_generate.m"
PROTOCOL = ROOT / "06_prereg/PILOT_PROTOCOL_V1.md"
PILOT = ROOT / "02_data_sim/SIM_KTC32_PILOT50"
RUN = ROOT / "04_runs/EAG_S03a_formal_revalidation"
REPORT = ROOT / "05_reports/S03a_sim_pilot_revalidation.md"
BLOCK = ROOT / "05_reports/BLOCK_A_report.md"
BLOCK_BACKUP = ROOT / "05_reports/BLOCK_A_report_pre_revalidation.md"
REGISTRY = ROOT / "RUN_REGISTRY.md"
TRACE = ROOT / "NUMBER_TRACE.md"

EXPECTED_GEN = (
    "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae"
)
EXPECTED_PROTOCOL = (
    "af8f10d212dc05f72c0f3818b314786e690076eafac6cf412c8039fb250da59d"
)


def require(ok, msg):
    if not ok:
        raise RuntimeError("HARD STOP: " + msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def save_new(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def csv_new(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_old():
    spec = importlib.util.spec_from_file_location(
        "s03a_previous_validator", OLD
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def relative(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    require(a.shape == b.shape, "Parity vector shape mismatch")
    return (
        float(np.linalg.norm(a-b) / np.linalg.norm(b)),
        float(np.max(np.abs(a-b)) / np.max(np.abs(b))),
    )


def build_vendor_pixel_operator(aux, mesh):
    """Vendor interpolation on first-order mesh, batched for memory."""
    vertices = np.unique(
        mesh.H[:, [0, 2, 4]].reshape(-1)
    )
    g1 = mesh.g[vertices]

    # Exactly the grid used in vendor interpolateRecoToPixGrid.
    pixwidth = 0.23 / 256
    axis = np.linspace(
        -0.115 + pixwidth / 2,
        0.115 - pixwidth / 2 + pixwidth,
        256,
    )
    X, Y = np.meshgrid(axis, axis)
    points = np.column_stack((X.ravel(), Y.ravel()))

    # The vendor routine constructs a dense interpolation matrix.
    # Batch it, preserving its own interpolation kernel.
    batch = 2048
    matrices = []
    probe = np.ones((len(vertices), 1), dtype=float)

    for start in range(0, len(points), batch):
        end = min(start+batch, len(points))
        values, weights, _ = aux.Interpolate2Newmesh2DNode(
            g1,
            np.empty((0, 3), dtype=np.int64),
            [],
            probe,
            points[start:end],
            [],
        )
        csr = sparse.csr_matrix(weights)

        # Verify sparse representation reproduces vendor output.
        reconstructed = np.asarray(csr @ probe)
        require(
            np.allclose(
                reconstructed, values,
                rtol=1e-12, atol=1e-12
            ),
            "Vendor interpolation weights inconsistent",
        )
        matrices.append(csr)

        if end % 16384 == 0 or end == len(points):
            print(
                f"VENDOR PIXEL OPERATOR: {end}/{len(points)}",
                flush=True,
            )

    W = sparse.vstack(matrices, format="csr")
    require(
        W.shape == (65536, len(vertices)),
        "Pixel interpolation operator shape",
    )
    return vertices, W


def interpolate_sigma(W, vertices, sigma):
    # Equivalent to vendor output reshape + flipud.
    vals = W @ sigma[vertices].reshape(-1, 1)
    return np.flipud(
        np.asarray(vals).reshape(256, 256)
    )


def orientation_scores(predicted, gt):
    scores = {}
    for k in range(4):
        rotated = np.rot90(gt, k)
        scores[f"rot{k*90}"] = float(
            np.mean(predicted == rotated)
        )
        reflected = np.rot90(np.fliplr(gt), k)
        scores[f"flipLR_rot{k*90}"] = float(
            np.mean(predicted == reflected)
        )
    return scores


def main():
    require(OLD.is_file(), "Original validator missing")
    require(sha(GEN) == EXPECTED_GEN, "Generator SHA mismatch")
    require(
        sha(PROTOCOL) == EXPECTED_PROTOCOL,
        "Frozen protocol SHA mismatch",
    )
    require(PILOT.is_dir(), "Pilot directory missing")
    require(
        len(list(PILOT.glob("sample_*.mat"))) == 50,
        "Pilot sample count != 50",
    )

    for path in (RUN, REPORT, BLOCK_BACKUP):
        require(not path.exists(), f"Refusing overwrite: {path}")

    for path in (BLOCK, REGISTRY, TRACE):
        require(path.is_file(), f"Missing tracking file: {path}")

    old = load_old()
    KTCMeshing, KTCFwd, KTCAux = old.bootstrap_vendor()
    physical_mesh = old.dense_mesh_from_mat(KTCMeshing)
    n = len(physical_mesh.g)

    # MATLAB uses Node.Coordinate for electrode geometry.
    # Python vendor uses mesh.g for the same geometry.
    node_coords = np.vstack([
        np.asarray(node.Coordinate, dtype=float).reshape(2)
        for node in physical_mesh.Node
    ])
    physical_coords = np.asarray(physical_mesh.g, dtype=float)

    scale = float(
        np.sum(physical_coords*node_coords)
        / np.sum(physical_coords**2)
    )
    scale_error = float(
        np.linalg.norm(node_coords-scale*physical_coords)
        / np.linalg.norm(node_coords)
    )
    require(
        scale_error < 1e-10
        and np.isfinite(scale)
        and scale > 0
        and abs(scale-1) > 1e-6,
        "Coordinate convention not as diagnosed",
    )

    # Only the Python solver mesh is adapted.
    # GT interpolation uses the original physical coordinates.
    solver_mesh = copy.copy(physical_mesh)
    solver_mesh.g = node_coords.copy()

    ref = loadmat(old.REF_DIR / "ref.mat")
    inj = np.asarray(ref["Injref"], dtype=float)
    mpat = np.asarray(ref["Mpat"], dtype=float)
    require(inj.shape == (32, 76), "Injref shape")
    require(mpat.shape == (32, 31), "Mpat shape")

    samples = []
    sim_ratios = []
    first_uref = None

    for i in range(1, 51):
        sample = old.load_sample(i, n)
        u, uref, sigma, gt = sample
        if first_uref is None:
            first_uref = uref
        else:
            require(
                np.array_equal(first_uref, uref),
                f"Uref changed at sample {i}",
            )
        samples.append(sample)
        sim_ratios.append(
            float(
                np.linalg.norm(u-uref)
                / np.linalg.norm(uref)
            )
        )

    print(
        "PILOT VALIDATION: 50/50; identical Uref",
        flush=True,
    )
    print(
        f"COORDINATE SCALE: {scale:.12g}; "
        f"FIT ERROR: {scale_error:.3e}",
        flush=True,
    )

    solver = KTCFwd.EITFEM(
        solver_mesh, inj, mpat,
        vincl=np.ones(2356, dtype=bool),
    )
    z = np.full((32, 1), 1e-6, dtype=float)

    parity_rows = []
    cases = [
        ("reference", np.full(n, 0.745), first_uref),
        *[
            (f"sample_{i:06d}", samples[i-1][2], samples[i-1][0])
            for i in range(1, 6)
        ],
    ]

    for name, sigma, target in cases:
        predicted = np.asarray(
            solver.SolveForward(
                sigma.reshape(-1, 1).copy(),
                z.copy(),
            )
        ).reshape(-1)
        require(predicted.size == 2356, "Forward output size")
        l2, linf = relative(predicted, target)
        parity_rows.append({
            "case": name,
            "relative_L2": l2,
            "relative_Linf_global": linf,
            "pass": max(l2, linf) < 1e-6,
        })
        print(
            f"PARITY {name}: L2={l2:.9e}, "
            f"Linf={linf:.9e}",
            flush=True,
        )

    parity_max = max(
        max(row["relative_L2"], row["relative_Linf_global"])
        for row in parity_rows
    )
    parity_pass = all(row["pass"] for row in parity_rows)

    print(
        "BUILDING VENDOR FIRST-ORDER PIXEL OPERATOR...",
        flush=True,
    )
    vertices, W = build_vendor_pixel_operator(
        KTCAux, physical_mesh
    )

    gt_rows = []
    gallery_predictions = {}

    for i in range(1, 21):
        gt = samples[i-1][3]
        sigma = samples[i-1][2]
        interpolated = interpolate_sigma(W, vertices, sigma)
        predicted = old.classify_pixels(interpolated)
        gallery_predictions[i] = predicted

        if i <= 10:
            scores = orientation_scores(predicted, gt)
            original = scores["rot0"]
            alternative = max(
                value for key, value in scores.items()
                if key != "rot0"
            )
            gt_rows.append({
                "sample": i,
                "pixel_accuracy": original,
                "best_alternative_accuracy": alternative,
                "orientation_improvement": alternative-original,
                "best_orientation": max(
                    scores, key=scores.get
                ),
            })
            print(
                f"GT {i}: accuracy={original:.6f}, "
                f"best_alt={alternative:.6f}",
                flush=True,
            )

    gt_min = min(
        row["pixel_accuracy"] for row in gt_rows
    )
    orientation_gain = max(
        row["orientation_improvement"] for row in gt_rows
    )
    gt_pass = (
        gt_min >= 0.98
        and orientation_gain <= 1e-12
    )

    real_ref = np.asarray(
        ref["Uelref"], dtype=float
    ).reshape(-1)
    real_ratios = []
    for i in range(1, 5):
        real_u = old.real_voltage(
            old.REF_DIR / f"data{i}.mat"
        )
        real_ratios.append(
            float(
                np.linalg.norm(real_u-real_ref)
                / np.linalg.norm(real_ref)
            )
        )

    overlap = (
        min(sim_ratios) <= max(real_ratios)
        and max(sim_ratios) >= min(real_ratios)
    )

    status = "PASS" if parity_pass and gt_pass else "BLOCKED"

    metrics = {
        "status": status,
        "pilot_samples": 50,
        "coordinate_scale": scale,
        "coordinate_scale_fit_error": scale_error,
        "parity_max_relative_error": parity_max,
        "parity_pass": parity_pass,
        "gt_min_accuracy": gt_min,
        "gt_max_orientation_improvement": orientation_gain,
        "gt_pass": gt_pass,
        "real_signal_overlap_soft": overlap,
        "sim_signal_range": [
            min(sim_ratios), max(sim_ratios)
        ],
        "real_signal_range": [
            min(real_ratios), max(real_ratios)
        ],
        "generator_sha256": sha(GEN),
        "protocol_sha256": sha(PROTOCOL),
        "validator_sha256": sha(Path(__file__)),
        "original_validator_sha256": sha(OLD),
        "mesh_sha256": sha(old.MESH_FILE),
        "interpolation": (
            "Unmodified KTCAux.Interpolate2Newmesh2DNode, "
            "first-order vertex mesh, batched exact vendor grid "
            "and vendor flipud orientation"
        ),
    }

    RUN.mkdir(parents=True, exist_ok=False)

    save_new(
        RUN / "checks.json",
        json.dumps(metrics, indent=2) + "\n",
    )
    csv_new(RUN / "parity.csv", parity_rows)
    csv_new(RUN / "gt_accuracy.csv", gt_rows)
    csv_new(
        RUN / "signal_ratios.csv",
        [
            {"source": "sim", "id": i, "ratio": v}
            for i, v in enumerate(sim_ratios, 1)
        ] + [
            {"source": "real_train", "id": i, "ratio": v}
            for i, v in enumerate(real_ratios, 1)
        ],
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        sim_ratios, bins=15, alpha=0.8,
        label="Simulation pilot, n=50"
    )
    for i, value in enumerate(real_ratios, 1):
        ax.axvline(
            value, linestyle="--",
            label=f"Real training P{i}"
        )
    ax.set(
        xlabel="||U-Uref|| / ||Uref||",
        ylabel="Number of simulation samples",
        title="S03a simulation vs real training"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(
        RUN / "signal_distribution.png", dpi=180
    )
    plt.close(fig)

    cmap = ListedColormap([
        "#eeeeee", "#2956a3", "#db6236"
    ])
    fig, axes = plt.subplots(
        5, 8, figsize=(17, 12)
    )
    for i in range(1, 21):
        row = (i-1)//4
        col = 2*((i-1)%4)
        pairs = (
            (samples[i-1][3], f"GT {i}"),
            (gallery_predictions[i], f"Sigma {i}"),
        )
        for offset, (arr, title) in enumerate(pairs):
            ax = axes[row, col+offset]
            ax.imshow(
                arr, cmap=cmap, vmin=0, vmax=2
            )
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(RUN / "gallery20.png", dpi=180)
    plt.close(fig)

    report = (
        "# S03a — Formal revalidation\n\n"
        f"**Status: {status}.**\n\n"
        "## Historical failure and root cause\n\n"
        "- Initial Python mesh used physical `Mesh2.g` "
        "for all FEM terms; MATLAB vendor uses "
        "`Node.Coordinate` for electrode geometry.\n"
        "- Initial parity failed and dense-node "
        "interpolation was singular.\n"
        "- Formal validation uses a separate solver "
        "mesh with aligned coordinates and a first-order "
        "vertex mesh for vendor interpolation.\n"
        "- Original failure report and log remain intact.\n\n"
        "## HARD checks\n\n"
        f"- MATLAB/Python parity maximum relative error: "
        f"`{parity_max:.12e}` "
        f"({'PASS' if parity_pass else 'FAIL'}; required <1e-6).\n"
        f"- GT minimum pixel accuracy, samples 1–10: "
        f"`{gt_min:.6f}` (required >=0.98).\n"
        f"- Maximum flip/rotation improvement: "
        f"`{orientation_gain:.12e}` "
        f"({'PASS' if gt_pass else 'FAIL'} "
        "for combined GT gate).\n"
        "- Orientation not tuned.\n\n"
        "## SOFT checks\n\n"
        f"- Sim signal range: `{min(sim_ratios):.8g}` "
        f"to `{max(sim_ratios):.8g}`.\n"
        f"- Real training signal range: "
        f"`{min(real_ratios):.8g}` "
        f"to `{max(real_ratios):.8g}`.\n"
        f"- Range overlap: `{overlap}`.\n"
        "- MATLAB pilot 50 samples: 39.492 s; "
        "6000 sequential estimate 1.293682 h.\n"
        "- parfor not benchmarked.\n\n"
        "## Provenance\n\n"
        f"- Generator SHA256: `{sha(GEN)}`.\n"
        f"- Protocol SHA256: `{sha(PROTOCOL)}`.\n"
        f"- Formal validator SHA256: `{sha(Path(__file__))}`.\n"
        f"- Mesh SHA256: `{sha(old.MESH_FILE)}`.\n"
        f"- Evidence: `{rel(RUN)}`.\n"
    )
    save_new(REPORT, report)

    block = BLOCK.read_text(encoding="utf-8")
    matches = re.findall(
        r"\*\*Current status: [^\n]+\*\*", block
    )
    require(
        len(matches) == 1,
        "Block A report current-status marker unexpected",
    )
    shutil.copyfile(BLOCK, BLOCK_BACKUP)

    new_status = (
        "**Current status: IN PROGRESS "
        "(A3 revalidated PASS; A4 pending).**"
        if status == "PASS"
        else "**Current status: BLOCKED at A3.**"
    )
    block = block.replace(
        matches[0], new_status, 1
    )
    block += (
        "\n\n## A3 formal revalidation addendum\n\n"
        f"- Status: **{status}**.\n"
        f"- Parity maximum: `{parity_max:.12e}`.\n"
        f"- GT minimum accuracy: `{gt_min:.6f}`.\n"
        f"- Maximum orientation improvement: "
        f"`{orientation_gain:.12e}`.\n"
        f"- Revalidation report: `{rel(REPORT)}`.\n"
        "- Earlier A3 BLOCKED entry retained as "
        "historical failure evidence.\n"
    )
    BLOCK.write_text(block, encoding="utf-8")

    with REGISTRY.open("a", encoding="utf-8") as f:
        f.write(
            f"\n| EAG_S03a_formal_revalidation | S03a | "
            f"{rel(Path(__file__))}@{sha(Path(__file__))} | "
            f"50 pilot samples | {rel(RUN)} | "
            f"{status} | 2026-10-21 |\n"
        )

    with TRACE.open("a", encoding="utf-8") as f:
        f.write(
            "\n\n## S03a formal revalidation trace\n\n"
            f"- Parity maximum: `{parity_max:.12e}`.\n"
            f"- GT minimum: `{gt_min:.6f}`.\n"
            f"- Orientation improvement: "
            f"`{orientation_gain:.12e}`.\n"
            f"- Evidence: `{rel(RUN / 'checks.json')}`.\n"
        )

    print("A3 FORMAL STATUS:", status, flush=True)
    print(
        "A3 PARITY MAX:", f"{parity_max:.12e}",
        flush=True,
    )
    print(
        "A3 GT MIN ACCURACY:", f"{gt_min:.6f}",
        flush=True,
    )
    print(
        "A3 MAX ORIENTATION GAIN:",
        f"{orientation_gain:.12e}",
        flush=True,
    )
    print("A3 SOFT SIGNAL OVERLAP:", overlap, flush=True)
    print("A3 REPORT:", rel(REPORT), flush=True)

    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
