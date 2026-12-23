from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from src.geometry import NumericalSurface
from src.integrator import (
    GeodesicResult,
    initial_velocity_from_angle,
    integrate_geodesic,
)


@dataclass
class GeodesicFanResult:
    """
    Results of shooting a uniform fan of geodesics from a source point.
    """

    origin_coords: np.ndarray           # (u0, v0)
    origin_3d: np.ndarray               # X(u0, v0) in R^3
    origin_K: float                     # Gaussian curvature K at origin
    margin_length: float                # Target geodesic margin L
    angles: np.ndarray                  # Initial angles in [0, 2*pi), shape (M,)
    geodesics: List[GeodesicResult]     # Individual geodesic trajectories
    boundary_3d: np.ndarray             # Endpoints X(L) in R^3, shape (M, 3)
    euclidean_distances: np.ndarray     # d_R3(p, q) for each ray, shape (M,)
    relative_errors_pct: np.ndarray     # 100 * (d_g - d_R3) / d_g, shape (M,)
    geodesic_perimeter: float           # Approximate perimeter of the geodesic circle
    euclidean_perimeter: float          # Flat-space reference perimeter (2 * pi * L)
    max_speed_drift: float              # Max | ||v||_g - 1 | across all rays (QC metric)

    @property
    def mean_error_pct(self) -> float:
        return float(np.mean(self.relative_errors_pct))

    @property
    def max_error_pct(self) -> float:
        return float(np.max(self.relative_errors_pct))

    @property
    def min_error_pct(self) -> float:
        return float(np.min(self.relative_errors_pct))

    @property
    def perimeter_ratio(self) -> float:
        """
        Ratio of geodesic circle perimeter to flat Euclidean perimeter 2*pi*L.
        """
        return self.geodesic_perimeter / self.euclidean_perimeter


def relative_distance_error_pct(
    intrinsic_length: float, euclidean_distance: float
) -> float:
    """
    Compute percentage underestimation of Euclidean vs. geodesic distance.
    """
    if intrinsic_length <= 0.0:
        return 0.0
    return 100.0 * (intrinsic_length - euclidean_distance) / intrinsic_length


def compute_geodesic_fan(
    surface: NumericalSurface,
    u0: float,
    v0: float,
    margin_length: float,
    n_rays: int = 36,
    n_steps: int = 400,
) -> GeodesicFanResult:
    """
    Shoot a uniform fan of unit-speed geodesics of length `margin_length`.

    Args:
        surface: Compiled NumericalSurface instance.
        u0, v0: Source point coordinates on the surface.
        margin_length: Intrinsic clinical safety margin L.
        n_rays: Number of angular directions in [0, 2*pi).
        n_steps: Number of RK4 steps per geodesic.

    Returns:
        GeodesicFanResult with all trajectories, errors, and perimeter metrics.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    geodesics: List[GeodesicResult] = []
    boundary_3d = np.zeros((n_rays, 3), dtype=float)
    euclidean_distances = np.zeros(n_rays, dtype=float)
    relative_errors_pct = np.zeros(n_rays, dtype=float)
    max_speed_drift = 0.0

    for i, angle in enumerate(angles):
        vel0 = initial_velocity_from_angle(surface, u0, v0, float(angle))
        res = integrate_geodesic(
            surface=surface,
            u0=u0,
            v0=v0,
            du0=float(vel0[0]),
            dv0=float(vel0[1]),
            length=margin_length,
            n_steps=n_steps,
            normalize=True,
        )
        geodesics.append(res)
        boundary_3d[i] = res.points_3d[-1]
        euclidean_distances[i] = res.euclidean_distance
        relative_errors_pct[i] = relative_distance_error_pct(
            res.intrinsic_length, res.euclidean_distance
        )
        ray_drift = float(np.max(np.abs(res.speeds - 1.0)))
        if ray_drift > max_speed_drift:
            max_speed_drift = ray_drift

    # Approximate closed perimeter of the geodesic circle in R^3
    rolled = np.roll(boundary_3d, -1, axis=0)
    geodesic_perimeter = float(np.sum(np.linalg.norm(rolled - boundary_3d, axis=1)))
    euclidean_perimeter = float(2.0 * np.pi * margin_length)

    return GeodesicFanResult(
        origin_coords=np.array([u0, v0], dtype=float),
        origin_3d=surface.position(u0, v0),
        origin_K=surface.gaussian_curvature(u0, v0),
        margin_length=margin_length,
        angles=angles,
        geodesics=geodesics,
        boundary_3d=boundary_3d,
        euclidean_distances=euclidean_distances,
        relative_errors_pct=relative_errors_pct,
        geodesic_perimeter=geodesic_perimeter,
        euclidean_perimeter=euclidean_perimeter,
        max_speed_drift=max_speed_drift,
    )


def sweep_margin_lengths(
    surface: NumericalSurface,
    u0: float,
    v0: float,
    margin_lengths: Sequence[float],
    n_rays: int = 24,
    n_steps: int = 400,
) -> List[GeodesicFanResult]:
    """
    Run geodesic fan experiments across multiple clinical margin lengths.
    """
    return [
        compute_geodesic_fan(
            surface=surface,
            u0=u0,
            v0=v0,
            margin_length=float(L),
            n_rays=n_rays,
            n_steps=n_steps,
        )
        for L in margin_lengths
    ]
