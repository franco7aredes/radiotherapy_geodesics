from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.experiments import (
    compute_geodesic_fan,
    relative_distance_error_pct,
    sweep_margin_lengths,
)
from src.geometry import gaussian_bump_surface, torus_surface
from src.integrator import initial_velocity_from_angle, integrate_geodesic


def run_gaussian_experiment(fig_dir: Path) -> None:
    """
    Simulate a localized tumor/prominence with varying height A.
    """
    print("=" * 72)
    print("EXPERIMENT 1: Localized Anatomical Prominence (Gaussian Bump)")
    print("=" * 72)

    sigma = 10.0  # mm
    heights = [0.0, 5.0, 10.0, 15.0, 20.0]  # mm
    margin_lengths = np.linspace(5.0, 25.0, 9)  # mm

    sym_bump, params = gaussian_bump_surface()
    errors_by_height = {}

    header = (
        f"{'Height A (mm)':>13} | {'K at apex (mm^-2)':>17} | "
        f"{'Err @ L=15mm (%)':>16} | {'Err @ L=25mm (%)':>16} | "
        f"{'Perim Ratio @15mm':>17}"
    )
    print("\n" + header)
    print("-" * len(header))

    # By rotational symmetry at (0, 0), a single radial geodesic suffices
    for A in heights:
        num_bump = sym_bump.compile_numerical(
            {params["A"]: A, params["sigma"]: sigma}
        )
        vel0 = initial_velocity_from_angle(num_bump, 0.0, 0.0, 0.0)
        K_apex = num_bump.gaussian_curvature(0.0, 0.0)

        errs = []
        perim_ratio_15 = 1.0
        for L in margin_lengths:
            res = integrate_geodesic(
                surface=num_bump,
                u0=0.0,
                v0=0.0,
                du0=float(vel0[0]),
                dv0=float(vel0[1]),
                length=float(L),
                n_steps=80,
                normalize=True,
            )
            errs.append(
                relative_distance_error_pct(res.intrinsic_length, res.euclidean_distance)
            )
            if np.isclose(L, 15.0):
                # Exact geodesic circle radius in the xy-plane by symmetry
                r_end = float(np.hypot(res.points_3d[-1, 0], res.points_3d[-1, 1]))
                perim_ratio_15 = r_end / float(L)

        errors_by_height[A] = errs
        print(
            f"{A:13.1f} | {K_apex:17.6f} | "
            f"{errs[4]:16.2f} | {errs[-1]:16.2f} | "
            f"{perim_ratio_15:17.4f}"
        )

    # Single fan only for 3D visualization (A = 15 mm, L = 15 mm)
    A_vis, L_vis = 15.0, 15.0
    num_bump_vis = sym_bump.compile_numerical(
        {params["A"]: A_vis, params["sigma"]: sigma}
    )
    fan_vis = compute_geodesic_fan(
        surface=num_bump_vis,
        u0=0.0,
        v0=0.0,
        margin_length=L_vis,
        n_rays=24,
        n_steps=80,
    )

    # --- Plot Figure 2: 3D Gaussian Bump + Error Curves ---
    fig = plt.figure(figsize=(13, 5.5), dpi=300)

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    grid = np.linspace(-22.0, 22.0, 50)
    U, V = np.meshgrid(grid, grid)
    Z = A_vis * np.exp(-(U**2 + V**2) / (2.0 * sigma**2))

    ax3d.plot_surface(
        U, V, Z, cmap="viridis", alpha=0.55, edgecolor="none", antialiased=True
    )

    for geo in fan_vis.geodesics[::2]:
        pts = geo.points_3d
        ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#111111", linewidth=0.9, alpha=0.8)

    bnd = np.vstack([fan_vis.boundary_3d, fan_vis.boundary_3d[0]])
    ax3d.plot(
        bnd[:, 0], bnd[:, 1], bnd[:, 2],
        color="#d62728", linewidth=2.5, label=f"Geodesic margin ($L={L_vis:.0f}$ mm)"
    )
    ax3d.scatter(
        [fan_vis.origin_3d[0]], [fan_vis.origin_3d[1]], [fan_vis.origin_3d[2]],
        color="#d62728", s=45, label="Source apex"
    )
    ax3d.set_title(f"3D Geodesic Margin ($A={A_vis:.0f}$ mm, $\\sigma={sigma:.0f}$ mm)")
    ax3d.set_xlabel("u (mm)")
    ax3d.set_ylabel("v (mm)")
    ax3d.set_zlabel("z (mm)")
    ax3d.view_init(elev=32, azim=40)
    ax3d.legend(loc="upper right", fontsize=8)

    ax2d = fig.add_subplot(1, 2, 2)
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(heights)))
    for A, color in zip(heights, colors):
        ax2d.plot(
            margin_lengths, errors_by_height[A], "o-", color=color, linewidth=2.0,
            label=f"$A = {A:.0f}$ mm"
        )

    ax2d.set_title("Euclidean Underestimation vs. Lesion Prominence")
    ax2d.set_xlabel("Intrinsic Geodesic Margin $L$ (mm)")
    ax2d.set_ylabel("Relative Underestimation Error (%)")
    ax2d.grid(True, linestyle="--", alpha=0.5)
    ax2d.legend(title="Prominence Height")

    plt.tight_layout()
    out_path = fig_dir / "02_gaussian_prominence.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Figure 2 to: {out_path}\n")


def run_torus_experiment(fig_dir: Path) -> None:
    """
    Compare positive (K > 0) vs. negative (K < 0) curvature regions on a torus.
    """
    print("=" * 72)
    print("EXPERIMENT 2: Curved Cavity Wall (Torus: K > 0 vs. K < 0)")
    print("=" * 72)

    R, r = 40.0, 15.0  # mm
    margin_lengths = np.linspace(5.0, 25.0, 9)  # mm

    sym_torus, params = torus_surface()
    num_torus = sym_torus.compile_numerical({params["R"]: R, params["r"]: r})

    regions = {
        "Outer Convex Wall ($K > 0$)": (0.0, 0.0),
        "Inner Saddle Wall ($K < 0$)": (0.0, np.pi),
    }

    results = {}
    for label, (u0, v0) in regions.items():
        fans = sweep_margin_lengths(
            surface=num_torus,
            u0=u0,
            v0=v0,
            margin_lengths=margin_lengths,
            n_rays=16,
            n_steps=80,
        )
        results[label] = fans

        K_val = fans[0].origin_K
        fan_20 = fans[6]  # L = 20.0 mm
        print(
            f"\n{label} | K = {K_val:+.6f} mm^-2"
            f"\n  At L = 20.0 mm -> Mean Err: {fan_20.mean_error_pct:.2f}% "
            f"(Range: {fan_20.min_error_pct:.2f}% - {fan_20.max_error_pct:.2f}%)"
            f"\n  At L = 20.0 mm -> Perimeter Ratio P_g / (2*pi*L): {fan_20.perimeter_ratio:.4f}"
        )

    # --- Plot Figure 3: Anisotropic Error & Perimeter Ratio ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=300)
    styles = {
        "Outer Convex Wall ($K > 0$)": ("#1f77b4", "o-"),
        "Inner Saddle Wall ($K < 0$)": ("#d62728", "s-"),
    }

    for label, fans in results.items():
        color, fmt = styles[label]
        mean_err = np.array([f.mean_error_pct for f in fans])
        min_err = np.array([f.min_error_pct for f in fans])
        max_err = np.array([f.max_error_pct for f in fans])
        perim_ratio = np.array([f.perimeter_ratio for f in fans])

        axes[0].plot(margin_lengths, mean_err, fmt, color=color, linewidth=2.0, label=label)
        axes[0].fill_between(margin_lengths, min_err, max_err, color=color, alpha=0.18)

        axes[1].plot(margin_lengths, perim_ratio, fmt, color=color, linewidth=2.0, label=label)

    axes[0].set_title(f"Anisotropic Underestimation on Torus ($R={R:.0f}$, $r={r:.0f}$ mm)")
    axes[0].set_xlabel("Intrinsic Geodesic Margin $L$ (mm)")
    axes[0].set_ylabel("Relative Underestimation Error (%)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Flat space ($K = 0$)")
    axes[1].set_title("Safety Margin Perimeter Distortion ($P_g / 2\\pi L$)")
    axes[1].set_xlabel("Intrinsic Geodesic Margin $L$ (mm)")
    axes[1].set_ylabel("Perimeter Ratio $P_{\\mathrm{geodesic}} / (2\\pi L)$")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    out_path = fig_dir / "03_torus_curvature_comparison.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Figure 3 to: {out_path}\n")


def main() -> None:
    fig_dir = Path("report/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_gaussian_experiment(fig_dir)
    run_torus_experiment(fig_dir)


if __name__ == "__main__":
    main()
