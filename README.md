# Differential Geometry in Radiotherapy: Euclidean vs. Geodesic Distance on Curved Surfaces

A mathematical and computational analysis of the error introduced when estimating clinical safety margins (CTV/PTV) and source-to-target distances in superficial or intracavitary brachytherapy using ambient Euclidean distance in $\mathbb{R}^3$ instead of intrinsic geodesic distance.

## Clinical and Mathematical Motivation
On anatomical surfaces with non-zero curvature (such as the chest wall, nasal cavity, scalp, or prominent lesions), the straight-line Euclidean distance $d_{\mathbb{R}^3}(p, q)$ systematically underestimates the true surface distance $d_g(p, q)$.

This project models parametric anatomical surfaces, symbolically computes the First Fundamental Form ($g_{ij}$), Christoffel symbols ($\Gamma_{ij}^k$), and Gaussian curvature ($K$), and numerically integrates the geodesic equations using a custom fourth-order Runge-Kutta (RK4) solver implemented in Python.

## Repository Structure
- `src/geometry.py`: Symbolic computation (`SymPy`) of $g_{ij}$, $g^{ij}$, $\Gamma_{ij}^k$, and $K$.
- `src/integrator.py`: Custom RK4 numerical integrator for the geodesic ODE system.
- `src/experiments.py`: Relative error computation and safety margin area comparisons.
- `scripts/`: Executable Python scripts for analytical validation on the sphere, anatomical surface simulations, and figure generation.
- `report/`: Full technical report (`report.pdf`) and generated figures (`report/figures/`).

## Installation & Usage
```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

