"""
hb_pipe_solver.py
-----------------

Closed-form solution of steady, fully developed, laminar flow of a
Herschel-Bulkley fluid in a horizontal circular pipe, with the
numerical implementation needed to (a) compute Q given Delta P,
(b) invert it to compute Delta P given Q, and (c) reconstruct the
axial velocity profile u(r).

Constitutive law (simple-shear scalar form):

    tau = tau_y + K * gammadot**n            for tau >= tau_y
    gammadot = 0                              for tau < tau_y

Geometry: horizontal pipe, diameter D, length L. The wall shear stress
under steady fully developed flow is

    tau_w = D * dP / (4 * L)

The plug radius (radius of the unyielded core) is

    r_p = r_p / R = phi * R,    phi = tau_y / tau_w in [0, 1).

Closed-form Q (derived by integrating the radial velocity profile;
matches Buckingham-Reiner in the Bingham limit n=1, Hagen-Poiseuille in
the Newtonian limit (tau_y=0, n=1), and the power-law pipe-flow law in
the limit tau_y=0):

    Q = pi * R**3 * (n/(n+1)) * (tau_w/K)**(1/n)
      * (1 - phi)**((n+1)/n)
      * [ 1 - 2*n*(1-phi)**2 / (3n+1) - 2*n*phi*(1-phi) / (2n+1) ]

The velocity profile is

    u(r) = (tau_w/K)**(1/n) * R * (n/(n+1))
         * [ (1-phi)**((n+1)/n) - max(r/R - phi, 0)**((n+1)/n) ]

which is constant (the plug velocity u_p) for r <= r_p.

Author: drafted for the CMM online-rheometer project.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


# -----------------------------------------------------------------------------
# Lightweight 1D bracketed root finder (pure numpy; scipy not required)
# -----------------------------------------------------------------------------

def _bisect(f: Callable[[float], float], a: float, b: float,
            xtol: float = 1.0e-12, rtol: float = 1.0e-10, maxiter: int = 200) -> float:
    """Standard bisection for a continuous, strictly monotone f with f(a)<0<f(b).

    Used in place of scipy.optimize.brentq so the module has no scipy
    dependency.  Because q_from_tauw is strictly monotone increasing in
    tau_w, bisection is sufficient here; convergence is linear but the
    bracket only needs ~40 iterations to reach double precision.
    """
    fa, fb = f(a), f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise ValueError(f"f(a) and f(b) must have opposite signs (got {fa}, {fb})")
    for _ in range(maxiter):
        m = 0.5 * (a + b)
        fm = f(m)
        if fm == 0 or (b - a) < max(xtol, rtol * max(abs(a), abs(b))):
            return m
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


# -----------------------------------------------------------------------------
# Parameter container
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class HBParams:
    """Herschel-Bulkley parameters."""
    tau_y: float   # yield stress [Pa]
    K: float       # consistency index [Pa s^n]
    n: float       # flow index [-], 0 < n <= 1 typical for slurries

    def __post_init__(self) -> None:
        if self.tau_y < 0:
            raise ValueError("tau_y must be non-negative")
        if self.K <= 0:
            raise ValueError("K must be positive")
        if self.n <= 0:
            raise ValueError("n must be positive")


@dataclass(frozen=True)
class PipeGeometry:
    """Horizontal circular pipe geometry."""
    D: float       # diameter [m]
    L: float       # length over which the pressure drop is measured [m]

    @property
    def R(self) -> float:
        return 0.5 * self.D


# -----------------------------------------------------------------------------
# Core closed-form: Q from tau_w
# -----------------------------------------------------------------------------

def q_from_tauw(params: HBParams, tau_w: float, geom: PipeGeometry) -> float:
    """Volumetric flow rate Q given wall shear stress tau_w.

    Returns 0 if tau_w <= tau_y (no yielding, no flow).
    """
    if tau_w <= params.tau_y:
        return 0.0
    R = geom.R
    n = params.n
    K = params.K
    phi = params.tau_y / tau_w               # yield ratio in [0,1)
    one_minus_phi = 1.0 - phi
    prefactor = np.pi * R**3 * (n / (n + 1.0)) * (tau_w / K) ** (1.0 / n)
    main = one_minus_phi ** ((n + 1.0) / n)
    bracket = (
        1.0
        - 2.0 * n * one_minus_phi ** 2 / (3.0 * n + 1.0)
        - 2.0 * n * phi * one_minus_phi / (2.0 * n + 1.0)
    )
    return float(prefactor * main * bracket)


def q_from_dp(params: HBParams, dp: float, geom: PipeGeometry) -> float:
    """Volumetric flow rate Q given pressure drop dp (= Delta P, positive)."""
    tau_w = geom.D * dp / (4.0 * geom.L)
    return q_from_tauw(params, tau_w, geom)


# -----------------------------------------------------------------------------
# Inverse direction: tau_w (hence Delta P) from Q
# -----------------------------------------------------------------------------

def tauw_from_q(
    params: HBParams,
    Q: float,
    geom: PipeGeometry,
    *,
    xtol: float = 1.0e-12,
    rtol: float = 1.0e-10,
) -> float:
    """Wall shear stress tau_w that produces the target volumetric flow rate Q.

    Uses Brent's method with an adaptive upper bracket.  For Q -> 0 the
    answer is tau_y; for Q very large the bracket is grown by doubling
    until Q(tau_w) > Q_target.
    """
    if Q < 0:
        raise ValueError("Q must be non-negative")
    if Q == 0:
        return params.tau_y

    f = lambda tw: q_from_tauw(params, tw, geom) - Q
    # Lower bracket: just above tau_y, so f < 0 (since Q(tau_w=tau_y+) = 0+)
    tau_lo = params.tau_y * (1.0 + 1.0e-9) if params.tau_y > 0 else 1.0e-9
    # Upper bracket: start at max(tau_y * 2, 1 Pa) and double until f > 0
    tau_hi = max(2.0 * params.tau_y, 1.0)
    for _ in range(200):
        if f(tau_hi) > 0:
            break
        tau_hi *= 2.0
    else:
        raise RuntimeError(
            f"Could not bracket tau_w for Q={Q} with HB params {params}"
        )
    return float(_bisect(f, tau_lo, tau_hi, xtol=xtol, rtol=rtol))


def dp_from_q(params: HBParams, Q: float, geom: PipeGeometry) -> float:
    """Pressure drop Delta P that produces volumetric flow rate Q."""
    tau_w = tauw_from_q(params, Q, geom)
    return 4.0 * geom.L * tau_w / geom.D


# -----------------------------------------------------------------------------
# Velocity profile
# -----------------------------------------------------------------------------

def velocity_profile(
    params: HBParams,
    dp: float,
    geom: PipeGeometry,
    r: np.ndarray,
) -> np.ndarray:
    """Axial velocity u(r) for fully developed HB pipe flow at given dp.

    `r` may include negative values; |r| is used by symmetry.
    Returns 0 for |r| > R or when tau_w <= tau_y.
    """
    R = geom.R
    tau_w = geom.D * dp / (4.0 * geom.L)
    r_abs = np.abs(np.asarray(r, dtype=float))

    if tau_w <= params.tau_y:
        return np.zeros_like(r_abs)

    n = params.n
    K = params.K
    phi = params.tau_y / tau_w
    r_p = phi * R

    scale = (tau_w / K) ** (1.0 / n) * R * (n / (n + 1.0))
    u_plug = scale * (1.0 - phi) ** ((n + 1.0) / n)
    arg_shear = np.clip(r_abs / R - phi, 0.0, None)
    u_shear = scale * (
        (1.0 - phi) ** ((n + 1.0) / n) - arg_shear ** ((n + 1.0) / n)
    )

    u = np.where(r_abs <= r_p, u_plug, u_shear)
    u = np.where(r_abs > R, 0.0, u)
    return u


def plug_radius(params: HBParams, dp: float, geom: PipeGeometry) -> float:
    """Radius of the unyielded plug core for the given dp."""
    tau_w = geom.D * dp / (4.0 * geom.L)
    if tau_w <= params.tau_y:
        return geom.R
    return params.tau_y / tau_w * geom.R


# -----------------------------------------------------------------------------
# Synthetic data generation
# -----------------------------------------------------------------------------

def generate_q_sweep_dataset(
    n_samples: int,
    geom: PipeGeometry,
    *,
    tau_y_range: tuple[float, float] = (5.0, 200.0),
    K_range: tuple[float, float] = (0.1, 20.0),
    n_range: tuple[float, float] = (0.2, 1.0),
    q_sweep: np.ndarray | None = None,
    noise_dp_rel: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Draw `n_samples` HB parameter sets and compute the corresponding
    pressure-drop sweep for a fixed flow-rate grid `q_sweep`.

    Useful for training the amortized inverse network described in the
    proposal: input = (q_sweep, dp_sweep, geometry, context); output =
    posterior over (tau_y, K, n).

    Returns a dict with keys
        'theta'   : (n_samples, 3)  rows are (tau_y, K, n)
        'q_sweep' : (S,)             flow rates [m^3/s]
        'dp'      : (n_samples, S)   pressure drops [Pa]
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if q_sweep is None:
        # 8-point logarithmic sweep covering low to moderate shear rates
        q_sweep = np.logspace(-4.0, -2.0, 8)
    S = q_sweep.size

    # Log-uniform on tau_y, K; uniform on n
    tau_y = np.exp(rng.uniform(np.log(tau_y_range[0]), np.log(tau_y_range[1]), n_samples))
    K = np.exp(rng.uniform(np.log(K_range[0]), np.log(K_range[1]), n_samples))
    n = rng.uniform(n_range[0], n_range[1], n_samples)
    theta = np.stack([tau_y, K, n], axis=1)

    dp = np.zeros((n_samples, S))
    for i in range(n_samples):
        p = HBParams(tau_y=tau_y[i], K=K[i], n=n[i])
        for j, q in enumerate(q_sweep):
            dp[i, j] = dp_from_q(p, float(q), geom)

    if noise_dp_rel > 0:
        dp = dp * (1.0 + noise_dp_rel * rng.standard_normal(dp.shape))

    return {"theta": theta, "q_sweep": q_sweep, "dp": dp}


# =============================================================================
# Sanity tests against known closed forms
# =============================================================================

def _hagen_poiseuille_q(mu: float, dp: float, geom: PipeGeometry) -> float:
    """Newtonian closed form: Q = pi R^4 dP / (8 mu L)."""
    return np.pi * geom.R ** 4 * dp / (8.0 * mu * geom.L)


def _buckingham_reiner_q(mu_p: float, tau_y: float, dp: float, geom: PipeGeometry) -> float:
    """Bingham closed form (Buckingham 1921 / Reiner)."""
    tau_w = geom.D * dp / (4.0 * geom.L)
    if tau_w <= tau_y:
        return 0.0
    phi = tau_y / tau_w
    return (
        np.pi * geom.R ** 4 * dp / (8.0 * mu_p * geom.L)
        * (1.0 - 4.0 * phi / 3.0 + phi ** 4 / 3.0)
    )


def _power_law_q(K: float, n: float, dp: float, geom: PipeGeometry) -> float:
    """Power-law closed form (Ostwald-de Waele)."""
    tau_w = geom.D * dp / (4.0 * geom.L)
    return (
        np.pi * geom.R ** 3
        * (n / (3.0 * n + 1.0))
        * (tau_w / K) ** (1.0 / n)
    )


def run_tests(verbose: bool = True) -> bool:
    """Run analytical-limit tests, return True if all pass."""
    geom = PipeGeometry(D=0.05, L=2.0)  # 5 cm pipe, 2 m segment
    dp_grid = np.array([1e3, 5e3, 1e4, 5e4, 1e5])  # Pa
    rng = np.random.default_rng(42)

    ok = True

    # --- Newtonian limit: tau_y = 0, n = 1, K = mu ---
    mu = 0.5  # Pa s
    p_newt = HBParams(tau_y=1e-6, K=mu, n=1.0)
    for dp in dp_grid:
        q_solver = q_from_dp(p_newt, dp, geom)
        q_ref = _hagen_poiseuille_q(mu, dp, geom)
        rel = abs(q_solver - q_ref) / q_ref
        if rel > 5e-4:
            ok = False
            print(f"[NEWT] FAIL dp={dp:.0f} rel_err={rel:.2e}")
        elif verbose:
            print(f"[NEWT] OK dp={dp:.0f} rel_err={rel:.2e}")

    # --- Bingham limit: n = 1 ---
    mu_p, tau_y = 0.3, 30.0
    p_bing = HBParams(tau_y=tau_y, K=mu_p, n=1.0)
    for dp in dp_grid:
        q_solver = q_from_dp(p_bing, dp, geom)
        q_ref = _buckingham_reiner_q(mu_p, tau_y, dp, geom)
        if q_ref == 0:
            if q_solver != 0:
                ok = False
                print(f"[BING] FAIL dp={dp:.0f}: expected 0, got {q_solver}")
            continue
        rel = abs(q_solver - q_ref) / q_ref
        if rel > 1e-6:
            ok = False
            print(f"[BING] FAIL dp={dp:.0f} rel_err={rel:.2e}")
        elif verbose:
            print(f"[BING] OK dp={dp:.0f} rel_err={rel:.2e}")

    # --- Power-law limit: tau_y = 0 ---
    K, n = 2.0, 0.5
    p_pl = HBParams(tau_y=1e-9, K=K, n=n)
    for dp in dp_grid:
        q_solver = q_from_dp(p_pl, dp, geom)
        q_ref = _power_law_q(K, n, dp, geom)
        rel = abs(q_solver - q_ref) / q_ref
        if rel > 5e-4:
            ok = False
            print(f"[PL  ] FAIL dp={dp:.0f} rel_err={rel:.2e}")
        elif verbose:
            print(f"[PL  ] OK dp={dp:.0f} rel_err={rel:.2e}")

    # --- Round trip: dp -> Q -> dp ---
    p_hb = HBParams(tau_y=50.0, K=3.0, n=0.6)
    for _ in range(20):
        dp_in = float(rng.uniform(1e3, 1e5))
        q = q_from_dp(p_hb, dp_in, geom)
        if q <= 0:
            continue
        dp_back = dp_from_q(p_hb, q, geom)
        rel = abs(dp_back - dp_in) / dp_in
        if rel > 1e-6:
            ok = False
            print(f"[RT  ] FAIL dp_in={dp_in:.1f} dp_back={dp_back:.1f} rel_err={rel:.2e}")
    if verbose and ok:
        print("[RT  ] OK 20 random round-trips within 1e-6")

    return ok


# =============================================================================
# Demo: plots and a small synthetic dataset
# =============================================================================

def _demo(outdir: str = "./sessions") -> None:
    import os
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    # Industrial mining scale: D = 600 mm representative slurry pipeline (per JVM)
    geom = PipeGeometry(D=0.6, L=2.0)

    # --- Q-DeltaP curves for a few parameter sets covering the operational
    # envelope of thickened mineral tailings (no water-like Newtonian
    # at this scale -- physically unrealistic) ---
    cases = [
        ("Thin slurry (low solids)",        HBParams(tau_y=10.0,  K=0.5, n=0.7)),
        ("Typical thickened tailings",      HBParams(tau_y=50.0,  K=2.0, n=0.5)),
        ("High-yield thickened tailings",   HBParams(tau_y=150.0, K=5.0, n=0.4)),
        ("Paste-like tailings",             HBParams(tau_y=300.0, K=10.0, n=0.3)),
    ]
    dp_grid = np.logspace(2.0, 5.5, 60)

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, p in cases:
        q = np.array([q_from_dp(p, float(dp), geom) for dp in dp_grid])
        ax.loglog(dp_grid, q, label=label, lw=2)
    ax.set_xlabel(r"$\Delta P$  [Pa]")
    ax.set_ylabel(r"$Q$  [m$^3$/s]")
    ax.set_title("Laminar HB pipe flow:  $Q$ vs $\\Delta P$\n"
                 f"D = {geom.D*1000:.0f} mm (industrial slurry pipeline), L = {geom.L:.1f} m")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "hb_q_vs_dp.png"), dpi=150)
    plt.close(fig)

    # --- Velocity profiles ---
    r = np.linspace(-geom.R, geom.R, 401)
    fig, ax = plt.subplots(figsize=(7, 5))
    dp_demo = 1.0e4  # Pa  (10 kPa, representative for a 600 mm pipe at moderate flow)
    for label, p in cases:
        u = velocity_profile(p, dp_demo, geom, r)
        ax.plot(r * 1000, u, label=label, lw=2)
        rp = plug_radius(p, dp_demo, geom)
        ax.axvspan(-rp * 1000, rp * 1000, color="gray", alpha=0.04)
    ax.set_xlabel("radial position $r$  [mm]")
    ax.set_ylabel("axial velocity $u(r)$  [m/s]")
    ax.set_title(f"Velocity profiles at $\\Delta P$ = {dp_demo/1000:.0f} kPa\n"
                 f"D = {geom.D*1000:.0f} mm (industrial slurry pipeline), L = {geom.L:.1f} m")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "hb_velocity_profiles.png"), dpi=150)
    plt.close(fig)

    # --- Tiny synthetic dataset for the proof of concept ---
    data = generate_q_sweep_dataset(
        n_samples=500,
        geom=geom,
        q_sweep=np.logspace(-3.0, -1.0, 8),  # 1e-3 to 0.1 m^3/s, plausible side-stream rates at D=600 mm
        noise_dp_rel=0.01,
        rng=np.random.default_rng(0),
        n_range = (1.0,1.0),
    )
    np.savez(
        os.path.join(outdir, "hb_synthetic_dataset_demo.npz"),
        theta=data["theta"],
        q_sweep=data["q_sweep"],
        dp=data["dp"],
    )
    print(f"[demo] saved Q-Delta P curves       -> {outdir}/hb_q_vs_dp.png")
    print(f"[demo] saved velocity profiles      -> {outdir}/hb_velocity_profiles.png")
    print(f"[demo] saved 500-sample synth set   -> {outdir}/hb_synthetic_dataset_demo.npz")
    print(f"[demo] dataset shapes: theta={data['theta'].shape}, dp={data['dp'].shape}")


if __name__ == "__main__":
    print("=" * 60)
    print("Herschel-Bulkley 1D pipe-flow solver -- sanity tests")
    print("=" * 60)
    ok = run_tests(verbose=True)
    print("=" * 60)
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    print("=" * 60)
    print("\nGenerating demo plots and synthetic dataset...")
    _demo()
