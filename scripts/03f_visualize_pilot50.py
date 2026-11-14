"""Visual QC for 50 EIT pilot samples; read-only inputs."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Circle
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "02_data_sim/SIM_KTC32_PILOT50"
MESH = ROOT / "03_scripts/ktc_vendor_matlab/Mesh_dense.mat"
OUT = ROOT / "04_runs/EAG_S03a_visual_review_50"

R = 0.115
GT_COLORS = ["#EEEEEE", "#2956A3", "#DB6236"]
GT_CMAP = ListedColormap(GT_COLORS)
SIGMA_NORM = TwoSlopeNorm(
    vmin=0.025, vcenter=0.745, vmax=6.0
)


def require(condition, message):
    if not condition:
        raise RuntimeError("STOP: " + message)


def main():
    require(PILOT.is_dir(), "Pilot directory missing")
    require(MESH.is_file(), "Dense mesh missing")
    require(not OUT.exists(), "Output already exists; no overwrite")

    paths = sorted(PILOT.glob("sample_*.mat"))
    require(len(paths) == 50, "Expected exactly 50 samples")

    md = loadmat(
        MESH,
        variable_names=["Mesh2"],
        struct_as_record=False,
        squeeze_me=True,
    )["Mesh2"]

    g = np.asarray(md.g, dtype=float)
    H = np.asarray(md.H, dtype=np.int64) - 1

    require(g.shape == (14868, 2), "Unexpected mesh nodes")
    require(H.shape == (7337, 6), "Unexpected mesh topology")

    # Quadratic mesh: vertices at columns 0, 2, 4.
    vertices = np.unique(H[:, [0, 2, 4]].ravel())
    triangles = np.searchsorted(
        vertices, H[:, [0, 2, 4]]
    )
    tri = mtri.Triangulation(
        g[vertices, 0],
        g[vertices, 1],
        triangles=triangles,
    )

    pix = 0.23 / 256
    xs = -R + (np.arange(256) + 0.5) * pix
    ys = R - (np.arange(256) + 0.5) * pix
    X, Y = np.meshgrid(xs, ys)
    inside = X**2 + Y**2 <= R**2

    samples = []
    rows = []
    reference = None

    for i, path in enumerate(paths, start=1):
        require(
            path.name == f"sample_{i:06d}.mat",
            f"Unexpected filename: {path.name}",
        )

        d = loadmat(
            path,
            variable_names=[
                "U", "Uref", "gt", "sigma_nodal", "seed"
            ],
        )
        U = np.asarray(d["U"], dtype=float).reshape(-1)
        Uref = np.asarray(d["Uref"], dtype=float).reshape(-1)
        sigma = np.asarray(
            d["sigma_nodal"], dtype=float
        ).reshape(-1)
        gt = np.asarray(d["gt"])
        seed = int(np.asarray(d["seed"]).item())

        require(seed == i, f"Seed mismatch: {i}")
        require(U.shape == (2356,), f"U shape: {i}")
        require(Uref.shape == (2356,), f"Uref shape: {i}")
        require(
            sigma.shape == (14868,),
            f"Sigma shape: {i}",
        )
        require(gt.shape == (256, 256), f"GT shape: {i}")
        require(
            set(np.unique(gt).tolist()) <= {0, 1, 2},
            f"GT class invalid: {i}",
        )
        require(
            np.isfinite(U).all()
            and np.isfinite(Uref).all()
            and np.isfinite(sigma).all(),
            f"Nonfinite data: {i}",
        )
        require(
            np.all(gt[~inside] == 0),
            f"Nonbackground pixels outside domain: {i}",
        )

        if reference is None:
            reference = Uref
        else:
            require(
                np.array_equal(reference, Uref),
                f"Uref changed at sample {i}",
            )

        gt = gt.astype(np.uint8)
        samples.append((i, gt, sigma, U, Uref))

        counts = [
            int(np.count_nonzero(gt[inside] == cls))
            for cls in range(3)
        ]
        rows.append({
            "sample": i,
            "seed": seed,
            "background_pct_inside": round(
                100 * counts[0] / inside.sum(), 4
            ),
            "insulator_pct_inside": round(
                100 * counts[1] / inside.sum(), 4
            ),
            "conductor_pct_inside": round(
                100 * counts[2] / inside.sum(), 4
            ),
            "sigma_min_S_per_m": float(sigma.min()),
            "sigma_max_S_per_m": float(sigma.max()),
            "relative_voltage_change": float(
                np.linalg.norm(U-Uref)
                / np.linalg.norm(Uref)
            ),
        })

    # All source files validated before creating any output.
    OUT.mkdir(parents=True, exist_ok=False)
    png_dir = OUT / "gt_png"
    png_dir.mkdir()

    for i, gt, _, _, _ in samples:
        plt.imsave(
            png_dir / f"gt_{i:06d}.png",
            gt,
            cmap=GT_CMAP,
            vmin=0,
            vmax=2,
        )

    # Contact sheet of all 50 ground-truth masks.
    fig, axes = plt.subplots(5, 10, figsize=(19, 10))
    for ax, (i, gt, _, _, _) in zip(
        axes.flat, samples
    ):
        ax.imshow(
            gt, cmap=GT_CMAP,
            vmin=0, vmax=2,
            interpolation="nearest",
        )
        ax.set_title(f"Seed {i}", fontsize=9)
        ax.axis("off")

    legend = [
        Patch(facecolor=GT_COLORS[0], label="0: Background"),
        Patch(facecolor=GT_COLORS[1], label="1: Insulator"),
        Patch(facecolor=GT_COLORS[2], label="2: Conductor"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        fontsize=11,
    )
    fig.suptitle(
        "EIT-EAG S03a | 50 pilot ground-truth masks",
        fontsize=16,
    )
    fig.subplots_adjust(
        left=0.01, right=0.99,
        top=0.94, bottom=0.08,
        wspace=0.03, hspace=0.23,
    )
    fig.savefig(
        OUT / "overview_GT_50.png",
        dpi=150,
        facecolor="white",
    )
    plt.close(fig)

    # Four representative detailed views:
    # analytic GT, actual nodal FEM conductivity, delta voltage.
    for i in (1, 10, 25, 50):
        _, gt, sigma, U, Uref = samples[i-1]

        fig, axes = plt.subplots(
            1, 3, figsize=(16, 5)
        )

        axes[0].imshow(
            gt,
            cmap=GT_CMAP,
            vmin=0, vmax=2,
            interpolation="nearest",
            origin="upper",
            extent=[-R, R, -R, R],
        )
        axes[0].set_title(
            f"Sample {i} | GT 256x256"
        )

        im = axes[1].tripcolor(
            tri,
            sigma[vertices],
            shading="gouraud",
            cmap="coolwarm",
            norm=SIGMA_NORM,
        )
        axes[1].set_title(
            "Nodal FEM conductivity (S/m)"
        )
        fig.colorbar(
            im, ax=axes[1],
            fraction=0.046, pad=0.04,
        )

        for ax in axes[:2]:
            ax.add_patch(
                Circle(
                    (0, 0), R,
                    fill=False,
                    edgecolor="black",
                    linewidth=0.8,
                )
            )
            ax.set_xlim(-R, R)
            ax.set_ylim(-R, R)
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")

        delta = U-Uref
        axes[2].plot(
            np.arange(1, 2357),
            delta,
            linewidth=0.7,
        )
        axes[2].axhline(
            0, color="black",
            linewidth=0.5,
        )
        axes[2].set_title(
            "Voltage difference U - Uref"
        )
        axes[2].set_xlabel(
            "Measurement index (1-2356)"
        )
        axes[2].set_ylabel("Voltage difference")
        axes[2].grid(alpha=0.2)

        fig.suptitle(
            f"EIT-EAG pilot | seed {i}",
            fontsize=14,
        )
        fig.tight_layout()
        fig.savefig(
            OUT / f"detail_{i:06d}.png",
            dpi=160,
            facecolor="white",
        )
        plt.close(fig)

    with (OUT / "sample_summary.csv").open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("VISUAL QC: COMPLETE")
    print("VALIDATED PILOT SAMPLES: 50/50")
    print("GT PNG EXPORTED: 50")
    print("CONTACT SHEET:", OUT / "overview_GT_50.png")
    print("DETAILS: seeds 1, 10, 25, 50")
    print("SUMMARY:", OUT / "sample_summary.csv")
    print("MATLAB 6000-SAMPLE GENERATION: NOT TOUCHED")


if __name__ == "__main__":
    main()
