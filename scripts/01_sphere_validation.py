from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.experiments import sweep_margin_lengths
from src.geometry import sphere_surface
from src.integrator import initial_velocity_from_angle, integrate_geodesic


def exact_sphere_euclidean(length: np.ndarray, radius: float) -> np.ndarray:
    """
    Exact straight-line chord distance on a sphere of radius R.
    """
    return 2.0 * radius * np.sin(length / (2.0 * radius))


def exact_sphere_error_pct(length: np.ndarray, radius: float) -> np.ndarray:
    """
    Exact percentage underestimation of Euclidean vs. geodesic distance.
    """
    chord = exact_sphere_euclidean(length, radius)
    return 100.0 * (length - chord) / length


def exact_sphere_perimeter(length: float, radius: float) -> float:
    """
    Exact perimeter of a geodesic circle of intrinsic radius L on a sphere.
    """
    return float(2.0 * np.pi * radius * np.sin(length / radius))


def run_convergence_study(
    num_sphere, radius: float, test_length: float = 40.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Verify O(h^4) convergence of the custom RK4 integrator on an oblique geodesic.
    """
    # Start at the equator (theta = pi/2, phi = 0) at an oblique angle (pi/4)
    # so the trajectory is non-trivial in both coordinates.
    theta0, phi0 = np.pi / 2.0, 0.0
    vel0 = initial_velocity_from_angle(num_sphere, theta0, phi0, np.pi / 4.0)

    step_counts = np.array([10, 20, 40, 80, 160, 320])
    step_sizes = test_length / step_counts
    chord_errors = np.zeros_like(step_sizes, dtype=float)
    speed_drifts = np.zeros_like(step_sizes, dtype=float)

    exact_chord = float(exact_sphere_euclidean(test_length, radius))

    for i, n_steps in enumerate(step_counts):
        res = integrate_geodesic(
            surface=num_sphere,
            u0=theta0,
            v0=phi0,
            du0=float(vel0[0]),
            dv0=float(vel0[1]),
            length=test_length,
            n_steps=int(n_steps),
            normalize=True,
        )
        chord_errors[i] = abs(res.euclidean_distance - exact_chord)
        speed_drifts[i] = float(np.max(np.abs(res.speeds - 1.0)))

    return step_sizes, chord_errors, speed_drifts


def main() -> None:
    radius = 50.0  # mm (clinically representative curvature radius)
    margin_lengths = np.linspace(5.0, 60.0, 12)  # mm

    print("Building symbolic sphere and compiling to NumPy...")
    sym_sphere, params = sphere_surface()
    num_sphere = sym_sphere.compile_numerical({params["R"]: radius})

    # 1. Sweep clinical margin lengths from the equator
    print(f"\nRunning geodesic fan sweep on sphere (R = {radius:.1f} mm)...")
    fans = sweep_margin_lengths(
        surface=num_sphere,
        u0=np.pi / 2.0,
        v0=0.0,
        margin_lengths=margin_lengths,
        n_rays=36,
        n_steps=400,
    )

    num_errors_pct = np.array([fan.mean_error_pct for fan in fans])
    ana_errors_pct = exact_sphere_error_pct(margin_lengths, radius)

    # Print validation table
    header = (
        f"{'Margin L (mm)':>14} | {'Num Err (%)':>11} | {'Exact Err (%)':>13} | "
        f"{'Abs Diff (%)':>12} | {'Max Speed Drift':>15}"
    )
    print("\n" + header)
    print("-" * len(header))
    for L, num_e, ana_e, fan in zip(margin_lengths, num_errors_pct, ana_errors_pct, fans):
        print(
            f"{L:14.1f} | {num_e:11.6f} | {ana_e:13.6f} | "
            f"{abs(num_e - ana_e):12.2e} | {fan.max_speed_drift:15.2e}"
        )

    # Check geodesic circle perimeter at L = 30 mm
    sample_fan = fans[5]  # L = 30.0 mm
    exact_perim = exact_sphere_perimeter(sample_fan.margin_length, radius)
    print(
        f"\nPerimeter check at L = {sample_fan.margin_length:.1f} mm: "
        f"Numerical = {sample_fan.geodesic_perimeter:.4f} mm | "
        f"Exact = {exact_perim:.4f} mm | "
        f"Flat (2*pi*L) = {sample_fan.euclidean_perimeter:.4f} mm"
    )

    # 2. RK4 convergence study
    print("\nRunning RK4 O(h^4) convergence study...")
    step_sizes, chord_errors, speed_drifts = run_convergence_study(num_sphere, radius)

    # Fit empirical convergence order on the log-log slope (excluding machine-precision floor)
    valid = chord_errors > 1e-13
    if np.sum(valid) >= 2:
        slope, _ = np.polyfit(np.log(step_sizes[valid]), np.log(chord_errors[valid]), 1)
        print(f"Empirical RK4 convergence order (chord error): {slope:.2f} (theoretical: 4.00)")

    # 3. Generate and save validation figure
    fig_dir = Path("report/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "01_sphere_validation.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # Left panel: Numerical vs. Analytical Relative Error
    L_dense = np.linspace(0.1, 62.0, 200)
    axes[0].plot(
        L_dense,
        exact_sphere_error_pct(L_dense, radius),
        color="#1f77b4",
        linewidth=2.0,
        label="Analytical solution",
    )
    axes[0].scatter(
        margin_lengths,
        num_errors_pct,
        color="#d62728",
        zorder=5,
        s=35,
        label="Custom RK4 solver",
    )
    axes[0].set_title(f"Euclidean Underestimation on Sphere (R = {radius:.0f} mm)")
    axes[0].set_xlabel("Intrinsic Geodesic Margin L (mm)")
    axes[0].set_ylabel("Relative Underestimation Error (%)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    # Right panel: Log-log RK4 Convergence
    axes[1].loglog(
        step_sizes,
        chord_errors,
        "o-",
        color="#d62728",
        linewidth=1.8,
        label="Chord distance error $|d_{\\mathrm{RK4}} - d_{\\mathrm{exact}}|$",
    )
    axes[1].loglog(
        step_sizes,
        speed_drifts,
        "s--",
        color="#2ca02c",
        linewidth=1.5,
        label="Max speed drift $\\max |\\|\\dot{\\alpha}\\|_g - 1|$",
    )

    # Reference O(h^4) line anchored at the first point
    ref_h4 = chord_errors[0] * (step_sizes / step_sizes[0]) ** 4
    axes[1].loglog(
        step_sizes,
        ref_h4,
        ":",
        color="black",
        linewidth=1.5,
        label="$\\mathcal{O}(h^4)$ reference",
    )

    axes[1].set_title("RK4 Numerical Convergence Study")
    axes[1].set_xlabel("Step size $h = L / N$ (mm)")
    axes[1].set_ylabel("Absolute Error")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved validation figure to: {fig_path}")


if __name__ == "__main__":
    main()

