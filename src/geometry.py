from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import sympy as sp


@dataclass
class NumericalSurface:
    """
    Container for lambdified NumPy functions of a parametric surface.
    """

    position: Callable[[float, float], np.ndarray]
    metric: Callable[[float, float], np.ndarray]
    christoffel: Callable[[float, float], np.ndarray]
    gaussian_curvature: Callable[[float, float], float]

class ParametricSurface:
    """Represents a regular parametric surface X(u, v) in R^3."""

    def __init__(
        self,
        parametrization: sp.Matrix,
        coords: Tuple[sp.Symbol, sp.Symbol],
        simplify: bool = True,
    ) -> None:
        """Initialize the surface and compute its geometric invariants.

        Args:
            parametrization: 3x1 SymPy Matrix representing X(u, v).
            coords: Tuple of two SymPy symbols (u, v).
            simplify: Whether to apply symbolic simplification (recommended
                for cleaner expressions, though slower for complex surfaces).
        """
        if parametrization.shape != (3, 1):
            raise ValueError("Parametrization must be a 3x1 SymPy Matrix.")

        self.X = parametrization
        self.coords = coords
        self.u, self.v = coords
        self._simp = sp.simplify if simplify else (lambda expr: expr)

        # Tangent vectors
        self.X_u = self.X.diff(self.u)
        self.X_v = self.X.diff(self.v)

        # First Fundamental Form (Metric tensor g_ij)
        E = self._simp(self.X_u.dot(self.X_u))
        F = self._simp(self.X_u.dot(self.X_v))
        G = self._simp(self.X_v.dot(self.X_v))
        self.metric = sp.Matrix([[E, F], [F, G]])
        self.metric_inv = self._simp(self.metric.inv())

        # Christoffel symbols Gamma^k_{ij} stored as a 2x2x2 nested list
        self.christoffel = self._compute_christoffel()

        # Gaussian curvature K
        self.gaussian_curvature = self._compute_gaussian_curvature()


    def _compute_christoffel(self) -> list:
        """
        Compute Christoffel symbols of the second kind: Gamma^k_{ij}.
        """
        g = self.metric
        g_inv = self.metric_inv
        coords = self.coords

        gamma = [[[sp.Integer(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]

        for k in range(2):
            for i in range(2):
                for j in range(2):
                    expr = sp.Integer(0)
                    for m in range(2):
                        term = (
                            g[m, j].diff(coords[i])
                            + g[i, m].diff(coords[j])
                            - g[i, j].diff(coords[m])
                        )
                        expr += sp.Rational(1, 2) * g_inv[k, m] * term
                    gamma[k][i][j] = self._simp(expr)

        return gamma

    def _compute_gaussian_curvature(self) -> sp.Expr:
        """
        Compute Gaussian curvature K = (eg - f^2) / (EG - F^2).
        """
        cross = self.X_u.cross(self.X_v)
        norm_cross = sp.sqrt(self._simp(cross.dot(cross)))
        N = cross / norm_cross

        X_uu = self.X_u.diff(self.u)
        X_uv = self.X_u.diff(self.v)
        X_vv = self.X_v.diff(self.v)

        e = self._simp(X_uu.dot(N))
        f = self._simp(X_uv.dot(N))
        g_coeff = self._simp(X_vv.dot(N))

        det_I = self._simp(self.metric.det())
        det_II = self._simp(e * g_coeff - f**2)

        return self._simp(det_II / det_I)

    def compile_numerical(
        self, param_values: Optional[Dict[sp.Symbol, float]] = None
    ) -> NumericalSurface:
        """
        Substitute parameters and compile symbolic expressions to NumPy.

        Args:
            param_values: Dictionary mapping symbolic parameters (e.g., R, A)
                to numerical floats.

        Returns:
            NumericalSurface with fast callable NumPy functions.
        """
        subs = param_values or {}

        X_sub = self.X.subs(subs)
        g_sub = self.metric.subs(subs)
        K_sub = self.gaussian_curvature.subs(subs)

        # Build a nested list of substituted Christoffel symbols
        gamma_sub = [
            [[self.christoffel[k][i][j].subs(subs) for j in range(2)] for i in range(2)]
            for k in range(2)
        ]

        pos_raw = sp.lambdify((self.u, self.v), X_sub, modules="numpy")
        metric_raw = sp.lambdify((self.u, self.v), g_sub, modules="numpy")
        gamma_raw = sp.lambdify((self.u, self.v), gamma_sub, modules="numpy")
        K_raw = sp.lambdify((self.u, self.v), K_sub, modules="numpy")

        def position_fn(u_val: float, v_val: float) -> np.ndarray:
            return np.asarray(pos_raw(u_val, v_val), dtype=float).reshape(3)

        def metric_fn(u_val: float, v_val: float) -> np.ndarray:
            return np.asarray(metric_raw(u_val, v_val), dtype=float).reshape(2, 2)

        def christoffel_fn(u_val: float, v_val: float) -> np.ndarray:
            return np.asarray(gamma_raw(u_val, v_val), dtype=float).reshape(2, 2, 2)

        def K_fn(u_val: float, v_val: float) -> float:
            return float(K_raw(u_val, v_val))

        return NumericalSurface(
            position=position_fn,
            metric=metric_fn,
            christoffel=christoffel_fn,
            gaussian_curvature=K_fn,
        )


# ---------------------------------------------------------------------------
# Predefined anatomical / validation parametric surfaces
# ---------------------------------------------------------------------------

def sphere_surface() -> Tuple[ParametricSurface, Dict[str, sp.Symbol]]:
    """
    Standard sphere of radius R in spherical coordinates (theta, phi).
    """
    theta, phi = sp.symbols("theta phi", real=True, positive=True)
    R = sp.Symbol("R", real=True, positive=True)
    X = sp.Matrix([
        R * sp.sin(theta) * sp.cos(phi),
        R * sp.sin(theta) * sp.sin(phi),
        R * sp.cos(theta),
    ])
    return ParametricSurface(X, (theta, phi)), {"R": R}


def gaussian_bump_surface() -> Tuple[ParametricSurface, Dict[str, sp.Symbol]]:
    """
    Monge patch modeling a localized tumor or anatomical prominence.

    z(u, v) = A * exp(-(u^2 + v^2) / (2 * sigma^2))
    """
    u, v = sp.symbols("u v", real=True)
    A, sigma = sp.symbols("A sigma", real=True, positive=True)
    z = A * sp.exp(-(u**2 + v**2) / (2 * sigma**2))
    X = sp.Matrix([u, v, z])
    return ParametricSurface(X, (u, v), simplify=False), {"A": A, "sigma": sigma}


def torus_surface() -> Tuple[ParametricSurface, Dict[str, sp.Symbol]]:
    """
    Torus with major radius R and minor radius r (has K > 0 and K < 0).
    """
    u, v = sp.symbols("u v", real=True)
    R, r = sp.symbols("R r", real=True, positive=True)
    X = sp.Matrix([
        (R + r * sp.cos(v)) * sp.cos(u),
        (R + r * sp.cos(v)) * sp.sin(u),
        r * sp.sin(v),
    ])
    return ParametricSurface(X, (u, v)), {"R": R, "r": r}

