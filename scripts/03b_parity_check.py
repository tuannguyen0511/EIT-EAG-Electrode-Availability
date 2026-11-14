"""S03a: MATLAB/Python dense FEM parity and GT validation."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "03_scripts/ktc_vendor"
MATLAB_VENDOR = ROOT / "03_scripts/ktc_vendor_matlab"
PILOT = ROOT / "02_data_sim/SIM_KTC32_PILOT50"
RUN = ROOT / "04_runs/EAG_S03a_parity"
REPORT = ROOT / "05_reports/S03a_sim_pilot.md"
BLOCK = ROOT / "05_reports/BLOCK_A_report.md"
REGISTRY = ROOT / "RUN_REGISTRY.md"
TRACE = ROOT / "NUMBER_TRACE.md"
REF_DIR = (
    ROOT / "01_data_real/REAL03_KTC2023/"
    "Codes_Python/Codes_Python/TrainingData"
)
MESH_FILE = MATLAB_VENDOR / "Mesh_dense.mat"
PROTOCOL = ROOT / "06_prereg/PILOT_PROTOCOL_V1.md"
GENERATOR = ROOT / "03_scripts/03_sim_generate.m"
GENERATOR_SHA = (
    "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae"
)
PROTOCOL_SHA = (
    "af8f10d212dc05f72c0f3818b314786e690076eafac6cf412c8039fb250da59d"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def require(ok, message):
    if not ok:
        raise RuntimeError("STOP: " + message)


def write_new(path, content):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def objects(value):
    if isinstance(value, np.ndarray):
        return list(value.ravel(order="F"))
    return [value]


def indices(value):
    a = np.asarray(value, dtype=np.int64).reshape(-1)
    if a.size:
        require(np.min(a) >= 1, "MATLAB index below 1")
    return a - 1


def bootstrap_vendor():
    sys.path.insert(0, str(VENDOR))
    # S01-approved shim: unused import, never patch vendor files.
    if importlib.util.find_spec("KTCcircmesh") is None:
        source = (VENDOR / "KTCMeshing.py").read_text(
            encoding="utf-8-sig"
        )
        import_line = re.search(
            r"(?m)^\s*import KTCcircmesh\s*(?:#.*)?$",
            source,
        )
        require(import_line is not None, "Unexpected KTCMeshing import")
        remaining = (
            source[:import_line.start()]
            + source[import_line.end():]
        )
        require(
            "KTCcircmesh" not in remaining,
            "KTCcircmesh actively used; shim forbidden",
        )
        sys.modules["KTCcircmesh"] = types.ModuleType("KTCcircmesh")

    import KTCMeshing
    import KTCFwd
    import KTCAux
    return KTCMeshing, KTCFwd, KTCAux


def dense_mesh_from_mat(KTCMeshing):
    data = loadmat(
        MESH_FILE,
        struct_as_record=False,
        squeeze_me=True,
    )
    require("Mesh2" in data, "Dense mesh has no Mesh2")
    source = data["Mesh2"]

    g = np.asarray(source.g, dtype=np.float64)
    H = np.asarray(source.H, dtype=np.int64) - 1
    require(g.ndim == 2 and g.shape[1] == 2, "Bad dense g")
    require(H.ndim == 2 and H.shape[1] == 6, "Bad dense H")
    require(
        H.min() >= 0 and H.max() < len(g),
        "Bad dense topology indices",
    )

    elfaces = []
    for face in objects(source.elfaces):
        arr = np.asarray(face, dtype=np.int64) - 1
        if arr.size:
            require(arr.min() >= 0, "Bad electrode face index")
        elfaces.append(arr)
    require(len(elfaces) == 32, "Expected 32 electrodes")

    node_sources = objects(source.Node)
    require(
        len(node_sources) == len(g),
        "Node struct count != g count",
    )
    nodes = []
    for item in node_sources:
        coord = np.asarray(
            item.Coordinate, dtype=np.float64
        ).reshape(-1)
        require(coord.size == 2, "Bad Node.Coordinate")
        node = KTCMeshing.NODE(coord, [])
        node.ElementConnection = indices(
            item.ElementConnection
        )
        nodes.append(node)

    element_sources = objects(source.Element)
    require(
        len(element_sources) == len(H),
        "Element struct count != H count",
    )
    elements = []

    for i, item in enumerate(element_sources):
        topo = indices(item.Topology)
        require(topo.size == 6, "Bad Element.Topology")
        require(
            np.array_equal(topo, H[i, :]),
            f"Element.Topology differs from H at element {i}",
        )

        element = KTCMeshing.ELEMENT(topo, [])
        raw = item.Electrode

        if isinstance(raw, np.ndarray) and raw.size == 0:
            element.Electrode = []
        elif raw is None:
            element.Electrode = []
        else:
            parts = objects(raw)
            require(
                len(parts) == 2,
                f"Unexpected Electrode cell at element {i}: "
                f"{len(parts)} entries",
            )
            electrode_id = int(
                np.asarray(parts[0]).reshape(-1)[0]
            ) - 1
            electrode_nodes = indices(parts[1])
            require(
                0 <= electrode_id < 32,
                "Bad electrode identifier",
            )
            require(
                electrode_nodes.size == 3,
                "Expected three electrode-face nodes",
            )
            element.Electrode = [
                electrode_id,
                electrode_nodes,
            ]
        elements.append(element)

    mesh = KTCMeshing.Mesh(
        H, g, elfaces, nodes, elements
    )
    print(
        f"DENSE MESH: nodes={len(g)}, "
        f"elements={len(H)}, electrodes={len(elfaces)}",
        flush=True,
    )
    return mesh


def load_sample(i, n_nodes):
    path = PILOT / f"sample_{i:06d}.mat"
    require(path.is_file(), f"Missing sample {i}")
    d = loadmat(
        path,
        variable_names=[
            "U", "Uref", "gt", "sigma_nodal",
            "seed", "elapsed_s",
        ],
    )
    u = np.asarray(d["U"], dtype=float).reshape(-1)
    uref = np.asarray(d["Uref"], dtype=float).reshape(-1)
    sigma = np.asarray(
        d["sigma_nodal"], dtype=float
    ).reshape(-1)
    gt = np.asarray(d["gt"])
    seed = int(np.asarray(d["seed"]).item())

    require(u.size == 2356, f"Sample {i}: U size")
    require(uref.size == 2356, f"Sample {i}: Uref size")
    require(sigma.size == n_nodes, f"Sample {i}: sigma size")
    require(gt.shape == (256, 256), f"Sample {i}: GT shape")
    require(seed == i, f"Sample {i}: seed mismatch")
    require(
        np.isfinite(u).all()
        and np.isfinite(uref).all()
        and np.isfinite(sigma).all(),
        f"Sample {i}: NaN/Inf",
    )
    require(
        set(np.unique(gt).tolist()) <= {0, 1, 2},
        f"Sample {i}: invalid GT classes",
    )
    return u, uref, sigma, gt


def relative_errors(predicted, reference):
    diff = predicted - reference
    l2 = np.linalg.norm(diff) / np.linalg.norm(reference)
    linf = np.max(np.abs(diff)) / np.max(np.abs(reference))
    return float(l2), float(linf)


def real_voltage(path):
    d = loadmat(path)
    candidates = [
        (key, np.asarray(value, dtype=float).reshape(-1))
        for key, value in d.items()
        if not key.startswith("__")
        and isinstance(value, np.ndarray)
        and np.issubdtype(value.dtype, np.number)
        and value.size == 2356
    ]
    require(
        len(candidates) == 1,
        f"{path.name}: expected one 2356-vector, found "
        f"{[name for name, _ in candidates]}",
    )
    return candidates[0][1]


def classify_pixels(interpolated):
    """Use conductivity-range midpoints, fixed before inspection."""
    a = np.asarray(interpolated, dtype=float)
    require(a.shape == (256, 256), "Interpolated image shape")
    cls = np.zeros(a.shape, dtype=np.uint8)

    # Separate insulator/background and background/conductor.
    cls[(a < (0.125 + 0.745) / 2)] = 1
    cls[(a > (0.745 + 5.0) / 2)] = 2

    R = 0.115
    x = -R + (np.arange(256) + 0.5) * (2*R/256)
    y = R - (np.arange(256) + 0.5) * (2*R/256)
    X, Y = np.meshgrid(x, y)
    outside = X*X + Y*Y > R*R

    # Outside the circular EIT domain, class is background.
    cls[outside] = 0
    cls[~np.isfinite(a)] = 0
    return cls


def orientations(arr):
    variants = {}
    for rotation in range(4):
        variants[f"rot{rotation*90}"] = np.rot90(arr, rotation)
        variants[f"flipLR_rot{rotation*90}"] = np.rot90(
            np.fliplr(arr), rotation
        )
    return variants


def main():
    require(sha(PROTOCOL) == PROTOCOL_SHA, "Protocol SHA mismatch")
    require(sha(GENERATOR) == GENERATOR_SHA, "Generator SHA mismatch")
    require(PILOT.is_dir(), "Pilot directory missing")
    require(BLOCK.is_file(), "Block A report missing")
    require(not RUN.exists(), "Parity run already exists")
    require(not REPORT.exists(), "Parity report already exists")

    sample_paths = sorted(PILOT.glob("sample_*.mat"))
    require(
        len(sample_paths) == 50,
        f"Expected 50 pilot samples; found {len(sample_paths)}",
    )

    KTCMeshing, KTCFwd, KTCAux = bootstrap_vendor()
    mesh = dense_mesh_from_mat(KTCMeshing)
    ref = loadmat(REF_DIR / "ref.mat")
    inj = np.asarray(ref["Injref"], dtype=float)
    mpat = np.asarray(ref["Mpat"], dtype=float)
    require(inj.shape == (32, 76), "Injref shape")
    require(mpat.shape == (32, 31), "Mpat shape")

    n_nodes = mesh.g.shape[0]
    samples = []
    uref_first = None
    sim_signals = []

    for i in range(1, 51):
        sample = load_sample(i, n_nodes)
        u, uref, sigma, gt = sample
        if uref_first is None:
            uref_first = uref
        else:
            require(
                np.array_equal(uref, uref_first),
                f"Sample {i}: Uref changed",
            )
        sim_signals.append(
            float(
                np.linalg.norm(u-uref)
                / np.linalg.norm(uref)
            )
        )
        samples.append(sample)

    print("PILOT LOAD: 50/50 valid, Uref identical", flush=True)

    solver = KTCFwd.EITFEM(
        mesh, inj, mpat,
        vincl=np.ones(2356, dtype=bool),
    )
    z = np.full((32, 1), 1e-6, dtype=float)
    parity = []

    for name, sigma, matlab_u in [
        ("reference", np.full(n_nodes, 0.745), uref_first),
        *[
            (f"sample_{i:06d}", samples[i-1][2], samples[i-1][0])
            for i in range(1, 6)
        ],
    ]:
        print(f"PYTHON FORWARD: {name}", flush=True)
        predicted = np.asarray(
            solver.SolveForward(
                sigma.reshape(-1, 1).copy(),
                z.copy(),
            )
        ).reshape(-1)
        require(predicted.size == 2356, "Python U size")
        l2, linf = relative_errors(predicted, matlab_u)
        parity.append({
            "sample": name,
            "relative_L2": l2,
            "relative_Linf_global": linf,
        })
        print(
            f"  relL2={l2:.9e}, relLinf={linf:.9e}",
            flush=True,
        )

    max_parity = max(
        max(row["relative_L2"], row["relative_Linf_global"])
        for row in parity
    )
    parity_pass = max_parity < 1e-6

    # The four REAL training phantoms only; no evaluation data.
    real_ref = np.asarray(
        ref["Uelref"], dtype=float
    ).reshape(-1)
    real_signals = []
    for i in range(1, 5):
        real_u = real_voltage(REF_DIR / f"data{i}.mat")
        real_signals.append(
            float(
                np.linalg.norm(real_u-real_ref)
                / np.linalg.norm(real_ref)
            )
        )

    signal_overlap = (
        min(sim_signals) <= max(real_signals)
        and max(sim_signals) >= min(real_signals)
    )

    print("GT INTERPOLATION: 10 HARD samples", flush=True)
    gt_rows = []
    rendered = {}
    for i in range(1, 11):
        sigma = samples[i-1][2]
        gt = samples[i-1][3]
        interpolated = KTCAux.interpolateRecoToPixGrid(
            sigma.reshape(-1, 1), mesh
        )
        predicted = classify_pixels(interpolated)
        rendered[i] = predicted

        original = float(np.mean(predicted == gt))
        scores = {
            name: float(np.mean(predicted == variant))
            for name, variant in orientations(gt).items()
        }
        best_alternative = max(
            value for name, value in scores.items()
            if name != "rot0"
        )
        gt_rows.append({
            "sample": i,
            "pixel_accuracy": original,
            "best_alternative_accuracy": best_alternative,
            "best_orientation": max(scores, key=scores.get),
            "orientation_improvement": best_alternative - original,
        })
        print(
            f"  sample={i} accuracy={original:.6f}, "
            f"best_alternative={best_alternative:.6f}",
            flush=True,
        )

    min_gt = min(r["pixel_accuracy"] for r in gt_rows)
    max_orientation_improvement = max(
        r["orientation_improvement"] for r in gt_rows
    )
    gt_pass = (
        min_gt >= 0.98
        and max_orientation_improvement <= 1e-12
    )

    RUN.mkdir(parents=True, exist_ok=False)
    write_csv(RUN / "parity.csv", parity)
    write_csv(RUN / "gt_accuracy.csv", gt_rows)
    write_csv(
        RUN / "signal_ratios.csv",
        [
            {"source": "sim", "id": i, "ratio": value}
            for i, value in enumerate(sim_signals, 1)
        ] + [
            {"source": "real_train", "id": i, "ratio": value}
            for i, value in enumerate(real_signals, 1)
        ],
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        sim_signals, bins=15, alpha=0.75,
        label="Simulation pilot (50)",
    )
    for i, value in enumerate(real_signals, 1):
        ax.axvline(
            value, linestyle="--", alpha=0.8,
            label=f"Real training P{i}",
        )
    ax.set(
        xlabel="||U - Uref|| / ||Uref||",
        ylabel="Number of simulation samples",
        title="Simulation vs real training signal changes",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RUN / "signal_distribution.png", dpi=220)
    plt.close(fig)

    # Gallery: fixed class colors, 20 GT/predicted pairs.
    cmap = ListedColormap(["#eeeeee", "#2956a3", "#db6236"])
    fig, axes = plt.subplots(5, 8, figsize=(17, 12))
    for i in range(1, 21):
        if i not in rendered:
            sigma = samples[i-1][2]
            interpolated = KTCAux.interpolateRecoToPixGrid(
                sigma.reshape(-1, 1), mesh
            )
            rendered[i] = classify_pixels(interpolated)

        row = (i-1)//4
        col = 2*((i-1)%4)
        for offset, arr, title in (
            (0, samples[i-1][3], f"GT {i}"),
            (1, rendered[i], f"Sigma {i}"),
        ):
            ax = axes[row, col+offset]
            ax.imshow(arr, cmap=cmap, vmin=0, vmax=2)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(RUN / "gallery20.png", dpi=180)
    plt.close(fig)

    script_sha = sha(Path(__file__))
    result = "PASS" if parity_pass and gt_pass else "BLOCKED"
    metrics = {
        "status": result,
        "n_samples": 50,
        "parity_max_relative_error": max_parity,
        "parity_pass": parity_pass,
        "gt_min_pixel_accuracy": min_gt,
        "gt_max_orientation_improvement": max_orientation_improvement,
        "gt_pass": gt_pass,
        "sim_signal_min": min(sim_signals),
        "sim_signal_max": max(sim_signals),
        "real_signal_min": min(real_signals),
        "real_signal_max": max(real_signals),
        "signal_overlap_soft": signal_overlap,
        "generator_sha256": sha(GENERATOR),
        "script_sha256": script_sha,
        "mesh_sha256": sha(MESH_FILE),
        "protocol_sha256": sha(PROTOCOL),
    }
    write_new(
        RUN / "checks.json",
        json.dumps(metrics, indent=2) + "\n",
    )

    matlab_log = (
        ROOT / "05_reports/S03a_matlab_console_retry2.log"
    )
    speed = "Unavailable"
    if matlab_log.is_file():
        log = matlab_log.read_text(
            encoding="utf-8", errors="replace"
        )
        match = re.search(
            r"ESTIMATED_6000_SEQUENTIAL_HOURS=([0-9.]+)",
            log,
        )
        if match:
            speed = match.group(1) + " hours (sequential estimate)"

    report = (
        "# S03a — MATLAB simulation pilot and Python parity\n\n"
        f"**Status: {result}.**\n\n"
        "## Inputs\n\n"
        f"- Pilot: `{rel(PILOT)}` (50 samples, seeds 1–50).\n"
        f"- Generator SHA256: `{sha(GENERATOR)}`.\n"
        f"- Parity script SHA256: `{script_sha}`.\n"
        f"- Dense mesh SHA256: `{sha(MESH_FILE)}`.\n"
        f"- Protocol SHA256: `{sha(PROTOCOL)}`.\n\n"
        "## HARD checks\n\n"
        f"- MATLAB/Python max relative difference: "
        f"`{max_parity:.9e}`; "
        f"**{'PASS' if parity_pass else 'FAIL'}**, "
        "required < 1e-6.\n"
        f"- GT minimum pixel accuracy (10 samples): "
        f"`{min_gt:.6f}`; required >= 0.98.\n"
        f"- Maximum improvement by flip/rotation: "
        f"`{max_orientation_improvement:.9e}`; "
        f"**{'PASS' if gt_pass else 'FAIL'}**.\n\n"
        "## SOFT checks\n\n"
        f"- Sim signal ratio range: "
        f"`[{min(sim_signals):.6g}, {max(sim_signals):.6g}]`.\n"
        f"- Real training ratio range: "
        f"`[{min(real_signals):.6g}, {max(real_signals):.6g}]`.\n"
        f"- Distribution range overlap: "
        f"**{'YES' if signal_overlap else 'NO — FLAGGED'}**.\n"
        f"- Extrapolated 6000-sample runtime: {speed}.\n"
        "- MATLAB parfor performance: not measured; "
        "no parallel speedup claimed.\n\n"
        "## Outputs\n\n"
        f"- `{rel(RUN / 'parity.csv')}`\n"
        f"- `{rel(RUN / 'gt_accuracy.csv')}`\n"
        f"- `{rel(RUN / 'signal_ratios.csv')}`\n"
        f"- `{rel(RUN / 'signal_distribution.png')}`\n"
        f"- `{rel(RUN / 'gallery20.png')}`\n"
        f"- `{rel(RUN / 'checks.json')}`\n"
    )
    write_new(REPORT, report)

    old = BLOCK.read_text(encoding="utf-8")
    marker = "## A3 — NOT YET EXECUTED"
    require(marker in old, "Block report A3 marker not found")
    replacement = (
        f"## A3 — {result}\n\n"
        f"- Pilot 50 samples generated.\n"
        f"- Parity max relative error: `{max_parity:.9e}`.\n"
        f"- GT minimum pixel accuracy: `{min_gt:.6f}`.\n"
        f"- Flip/rotation maximum improvement: "
        f"`{max_orientation_improvement:.9e}`.\n"
        f"- Signal distribution overlap (SOFT): "
        f"`{signal_overlap}`.\n"
        f"- Report: `{rel(REPORT)}`.\n"
    )
    updated = old.replace(marker, replacement, 1)
    if result == "BLOCKED":
        updated = updated.replace(
            "**Current status: IN PROGRESS.**",
            "**Current status: BLOCKED at A3.**",
            1,
        )
    BLOCK.write_text(updated, encoding="utf-8")

    with REGISTRY.open("a", encoding="utf-8") as f:
        f.write(
            f"\n| EAG_S03a_parity | S03a | "
            f"{rel(Path(__file__))}@{script_sha} | "
            f"{rel(MESH_FILE)}@{sha(MESH_FILE)} | "
            f"50 pilot samples | {rel(RUN)}/ | "
            f"{result} | 2026-10-21 |\n"
        )

    with TRACE.open("a", encoding="utf-8") as f:
        f.write(
            "\n\n## S03a numerical trace\n\n"
            f"- Max relative FEM parity: `{max_parity:.9e}` "
            f"(source `{rel(RUN / 'parity.csv')}`).\n"
            f"- Minimum GT accuracy: `{min_gt:.6f}` "
            f"(source `{rel(RUN / 'gt_accuracy.csv')}`).\n"
            f"- Script SHA256: `{script_sha}`.\n"
        )

    print("S03a STATUS:", result, flush=True)
    print("PARITY MAX RELATIVE ERROR:", max_parity, flush=True)
    print("GT MIN ACCURACY:", min_gt, flush=True)
    print(
        "GT MAX ORIENTATION IMPROVEMENT:",
        max_orientation_improvement,
        flush=True,
    )
    print("SIGNAL OVERLAP (SOFT):", signal_overlap, flush=True)
    print("REPORT:", rel(REPORT), flush=True)

    if result != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
