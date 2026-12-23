from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.geometry import NumericalSurface


@dataclass
class GeodesicResult:
    """
    Stores the integrated trajectory and geometric measurements.
    """

    s: np.ndarray               # Arc-length parameter values, shape (N+1,)
    coords: np.ndarray          # Surface coordinates (u, v), shape (N+1, 2)
    velocities: np.ndarray      # Coordinate velocities (du, dv), shape (N+1, 2)
    points_3d: np.ndarray       # Embedded curve in R^3, shape (N+1, 3)
    speeds: np.ndarray          # Instantaneous metric speed ||v||_g, shape (N+1,)
    intrinsic_length: float     # Total arc length along the surface
    euclidean_distance: float   # Straight-line distance ||X(L) - X(0)|| in R^3


def metric_norm(surface: NumericalSurface, u: float, v: float, vel: np.ndarray) -> float:
    """
    Compute the intrinsic norm sqrt(g_ij v^i v^j) of a tangent vector.
    """
    g = surface.metric(u, v)
    val = float(vel @ g @ vel)
    return np.sqrt(max(val, 0.0))


def normalize_tangent_vector(
    surface: NumericalSurface, u0: float, v0: float, du0: float, dv0: float
) -> np.ndarray:
    """
    Normalize an initial coordinate velocity so that ||v||_g = 1.
    """
    vel = np.array([du0, dv0], dtype=float)
    norm = metric_norm(surface, u0, v0, vel)
    if norm <= 0.0:
        raise ValueError("Initial tangent vector must be non-zero.")
    return vel / norm


def initial_velocity_from_angle(
    surface: NumericalSurface, u0: float, v0: float, angle: float
) -> np.ndarray:
    """
    Return a unit-speed coordinate velocity at intrinsic angle `angle` in T_p S.

    Uses Gram-Schmidt orthogonalization of the coordinate basis with respect to
    the First Fundamental Form g_ij(u0, v0).
    """
    g = surface.metric(u0, v0)
    E, F, G = g[0, 0], g[0, 1], g[1, 1]
    det_g = E * G - F**2
    if E <= 0.0 or det_g <= 0.0:
        raise ValueError(f"Degenerate metric at ({u0}, {v0}): det(g) = {det_g}.")

    # Orthonormal basis {e1, e2} in coordinate components
    e1 = np.array([1.0 / np.sqrt(E), 0.0])
    e2 = np.array([-F, E]) / np.sqrt(E * det_g)

    return np.cos(angle) * e1 + np.sin(angle) * e2


def geodesic_rhs(state: np.ndarray, surface: NumericalSurface) -> np.ndarray:
    """
    Evaluate the RHS of the first-order geodesic system.

    State vector: y = [u, v, du, dv].
    """
    u, v = state[0], state[1]
    vel = state[2:4]
    gamma = surface.christoffel(u, v)

    # Acceleration: a^k = -Gamma^k_{ij} * vel^i * vel^j
    acc = -np.einsum("kij,i,j->k", gamma, vel, vel)
    return np.array([vel[0], vel[1], acc[0], acc[1]], dtype=float)


def rk4_step(state: np.ndarray, dt: float, surface: NumericalSurface) -> np.ndarray:
    """
    Perform a single classical 4th-order Runge-Kutta (RK4) step.
    """
    k1 = geodesic_rhs(state, surface)
    k2 = geodesic_rhs(state + 0.5 * dt * k1, surface)
    k3 = geodesic_rhs(state + 0.5 * dt * k2, surface)
    k4 = geodesic_rhs(state + dt * k3, surface)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_geodesic(
    surface: NumericalSurface,
    u0: float,
    v0: float,
    du0: float,
    dv0: float,
    length: float,
    n_steps: int = 500,
    normalize: bool = True,
) -> GeodesicResult:
    """
    Integrate a geodesic starting at (u0, v0) with initial velocity (du0, dv0).

    Args:
        surface: Compiled NumericalSurface instance.
        u0, v0: Starting coordinates on the surface.
        du0, dv0: Initial coordinate velocity components.
        length: Total parameter interval (equals arc length if normalize=True).
        n_steps: Number of RK4 integration steps.
        normalize: If True, rescales initial velocity to unit metric speed.

    Returns:
        GeodesicResult containing the trajectory, 3D points, and distances.
    """
    if normalize:
        vel0 = normalize_tangent_vector(surface, u0, v0, du0, dv0)
    else:
        vel0 = np.array([du0, dv0], dtype=float)

    dt = length / n_steps
    s_vals = np.linspace(0.0, length, n_steps + 1)

    coords = np.zeros((n_steps + 1, 2), dtype=float)
    velocities = np.zeros((n_steps + 1, 2), dtype=float)
    points_3d = np.zeros((n_steps + 1, 3), dtype=float)
    speeds = np.zeros(n_steps + 1, dtype=float)

    state = np.array([u0, v0, vel0[0], vel0[1]], dtype=float)

    for idx in range(n_steps + 1):
        u_cur, v_cur = state[0], state[1]
        vel_cur = state[2:4]

        coords[idx] = [u_cur, v_cur]
        velocities[idx] = vel_cur
        points_3d[idx] = surface.position(u_cur, v_cur)
        speeds[idx] = metric_norm(surface, u_cur, v_cur, vel_cur)

        if idx < n_steps:
            state = rk4_step(state, dt, surface)

    # Compute intrinsic length via trapezoidal rule on metric speed (sanity check)
    intrinsic_length = float(np.trapezoid(speeds, s_vals))
    euclidean_distance = float(np.linalg.norm(points_3d[-1] - points_3d[0]))

    return GeodesicResult(
        s=s_vals,
        coords=coords,
        velocities=velocities,
        points_3d=points_3d,
        speeds=speeds,
        intrinsic_length=intrinsic_length,
        euclidean_distance=euclidean_distance,
    )
