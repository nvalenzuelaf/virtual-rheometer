"""
paterson_cooke_fit.py
---------------------

Digitize and fit the Bingham rheology correlations reported by Paterson &
Cooke for the underflow tailings of Freeport concentrators C1 (120 ktpd)
and C2 (300 ktpd), from samples M1 (2024), M15 (2025) and M6 (2024).

The standard form used by Paterson & Cooke for thickened mineral slurries
is the exponential

    tau_y(phi)   = A_tau  * exp(B_tau  * phi)
    mu_p(phi)    = A_mu   * exp(B_mu   * phi)

with phi the slurry solids concentration (mass fraction).  We fit these
correlations in log-space (i.e., linear regression on ln tau_y, ln mu_p
versus phi).

Outputs:
  - pc_fits.npz   : the fitted coefficients (A_tau, B_tau, A_mu, B_mu)
                    per concentrator / sample set
  - pc_fit_overview.png : plot of the digitized points and the fitted curves
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# Digitized data points from the Paterson & Cooke charts shared by the partner
# (read off the published plots; uncertainty roughly +/- a few percent in
# tau_y and +/- 10-15% in mu_p at high concentration).
# -----------------------------------------------------------------------------

# Sample M1, Relave C1 (Concentrator 1, 120 ktpd) -- 2024 lab data
M1_phi   = np.array([0.495, 0.572, 0.612, 0.640, 0.660, 0.680])
M1_tau_y = np.array([2.5,   7.0,   19.0,  44.0,  72.0, 118.0])
M1_mu_p  = np.array([0.010, 0.013, 0.027, 0.043, 0.060, 0.118])

# Sample M6, Relave C2 (Concentrator 2, 300 ktpd) -- 2024 lab data
M6_phi   = np.array([0.480, 0.560, 0.610, 0.640, 0.660])
M6_tau_y = np.array([2.0,   6.5,   19.0,  44.0,  73.0])
M6_mu_p  = np.array([0.008, 0.015, 0.027, 0.052, 0.077])

# Sample M15, C1 -- 2025 lab data (Paterson & Cooke correlation plot, dashed)
M15_phi   = np.array([0.450, 0.520, 0.600, 0.640, 0.665, 0.685])
M15_tau_y = np.array([1.0,   5.0,   17.0,  40.0,  73.0, 115.0])
M15_mu_p  = np.array([0.007, 0.013, 0.027, 0.052, 0.090, 0.180])

# Sample M1-2024 (re-reported in the 2024/2025 comparison plot)
M1_2024_phi   = np.array([0.450, 0.520, 0.600, 0.640, 0.665, 0.685])
M1_2024_tau_y = np.array([1.5,   6.0,   20.0,  47.0,  85.0, 155.0])
M1_2024_mu_p  = np.array([0.009, 0.015, 0.030, 0.055, 0.110, 0.230])


def fit_exp(phi: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit y = A * exp(B * phi) via OLS on (phi, ln y).  Returns A, B, R^2."""
    ly = np.log(y)
    A_design = np.vstack([np.ones_like(phi), phi]).T
    coef, *_ = np.linalg.lstsq(A_design, ly, rcond=None)
    lnA, B = coef
    A = float(np.exp(lnA))
    # R^2
    yhat = A * np.exp(B * phi)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return A, float(B), r2


def main() -> None:
    print("=" * 78)
    print("Paterson & Cooke -- Bingham correlation fits")
    print("=" * 78)

    fits = {}
    for name, (phi, tau_y, mu_p) in {
        "M1 (C1, 2024)":      (M1_phi,      M1_tau_y,      M1_mu_p),
        "M6 (C2, 2024)":      (M6_phi,      M6_tau_y,      M6_mu_p),
        "M15 (C1, 2025)":     (M15_phi,     M15_tau_y,     M15_mu_p),
        "M1-2024 (C1, plot)": (M1_2024_phi, M1_2024_tau_y, M1_2024_mu_p),
    }.items():
        A_t, B_t, R2_t = fit_exp(phi, tau_y)
        A_m, B_m, R2_m = fit_exp(phi, mu_p)
        fits[name] = dict(
            A_tau_y=A_t, B_tau_y=B_t, R2_tau_y=R2_t,
            A_mu_p=A_m, B_mu_p=B_m, R2_mu_p=R2_m,
        )
        print(f"\n  {name}")
        print(f"    tau_y(phi) = {A_t:.3e} * exp({B_t:6.3f} * phi),  R^2 = {R2_t:.4f}")
        print(f"    mu_p(phi)  = {A_m:.3e} * exp({B_m:6.3f} * phi),  R^2 = {R2_m:.4f}")

    # ----- Combined C1 fit (all C1 samples: M1, M15, M1-2024) -----
    phi_all_C1   = np.concatenate([M1_phi, M15_phi, M1_2024_phi])
    tau_all_C1   = np.concatenate([M1_tau_y, M15_tau_y, M1_2024_tau_y])
    mu_all_C1    = np.concatenate([M1_mu_p, M15_mu_p, M1_2024_mu_p])
    A_t_C1, B_t_C1, R2_t_C1 = fit_exp(phi_all_C1, tau_all_C1)
    A_m_C1, B_m_C1, R2_m_C1 = fit_exp(phi_all_C1, mu_all_C1)
    print("\n  Combined C1 (M1 + M15 + M1-2024, n=18):")
    print(f"    tau_y(phi) = {A_t_C1:.3e} * exp({B_t_C1:6.3f} * phi),  R^2 = {R2_t_C1:.4f}")
    print(f"    mu_p(phi)  = {A_m_C1:.3e} * exp({B_m_C1:6.3f} * phi),  R^2 = {R2_m_C1:.4f}")
    fits["combined_C1"] = dict(
        A_tau_y=A_t_C1, B_tau_y=B_t_C1, R2_tau_y=R2_t_C1,
        A_mu_p=A_m_C1, B_mu_p=B_m_C1, R2_mu_p=R2_m_C1,
    )

    # Operational range (mass fraction) and laminar bench
    phi_grid = np.linspace(0.45, 0.70, 60)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.5))

    # ---------- Yield stress ----------
    ax = axes[0]
    ax.scatter(M1_phi * 100, M1_tau_y, marker="^", s=70, color="tab:blue",   label="M1, C1 (2024)")
    ax.scatter(M6_phi * 100, M6_tau_y, marker="^", s=70, color="tab:orange", label="M6, C2 (2024)")
    ax.scatter(M15_phi * 100, M15_tau_y, marker="o", s=55, color="tab:cyan", label="M15, C1 (2025)")
    ax.scatter(M1_2024_phi * 100, M1_2024_tau_y, marker="d", s=55,
               color="tab:purple", label="M1, C1 (2024, P\\&C plot)")
    ax.plot(phi_grid * 100, A_t_C1 * np.exp(B_t_C1 * phi_grid), "-",
            color="tab:blue", lw=2,
            label=f"C1 fit: $\\tau_y = {A_t_C1:.2e}\\,e^{{{B_t_C1:.2f}\\phi}}$ ($R^2$={R2_t_C1:.3f})")
    A_t_M6, B_t_M6, R2_t_M6 = fit_exp(M6_phi, M6_tau_y)
    ax.plot(phi_grid * 100, A_t_M6 * np.exp(B_t_M6 * phi_grid), "-",
            color="tab:orange", lw=2,
            label=f"C2 (M6) fit: $\\tau_y = {A_t_M6:.2e}\\,e^{{{B_t_M6:.2f}\\phi}}$ ($R^2$={R2_t_M6:.3f})")
    ax.set_xlabel("Slurry solids concentration  $\\phi$  [\\% mass]")
    ax.set_ylabel(r"Bingham yield stress  $\tau_y$  [Pa]")
    ax.set_title("Bingham yield stress vs.\\ solids concentration\\\n"
                 "(Paterson \\& Cooke data, C1 \\& C2 underflow tailings)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_xlim(44, 70)

    # ---------- Plastic viscosity ----------
    ax = axes[1]
    ax.scatter(M1_phi * 100, M1_mu_p, marker="^", s=70, color="tab:blue", label="M1, C1 (2024)")
    ax.scatter(M6_phi * 100, M6_mu_p, marker="^", s=70, color="tab:orange", label="M6, C2 (2024)")
    ax.scatter(M15_phi * 100, M15_mu_p, marker="o", s=55, color="tab:cyan", label="M15, C1 (2025)")
    ax.scatter(M1_2024_phi * 100, M1_2024_mu_p, marker="d", s=55, color="tab:purple",
               label="M1, C1 (2024, P\\&C plot)")
    ax.plot(phi_grid * 100, A_m_C1 * np.exp(B_m_C1 * phi_grid), "-",
            color="tab:blue", lw=2,
            label=f"C1 fit: $\\mu_p = {A_m_C1:.2e}\\,e^{{{B_m_C1:.2f}\\phi}}$ ($R^2$={R2_m_C1:.3f})")
    A_m_M6, B_m_M6, R2_m_M6 = fit_exp(M6_phi, M6_mu_p)
    ax.plot(phi_grid * 100, A_m_M6 * np.exp(B_m_M6 * phi_grid), "-",
            color="tab:orange", lw=2,
            label=f"C2 (M6) fit: $\\mu_p = {A_m_M6:.2e}\\,e^{{{B_m_M6:.2f}\\phi}}$ ($R^2$={R2_m_M6:.3f})")
    ax.set_xlabel("Slurry solids concentration  $\\phi$  [\\% mass]")
    ax.set_ylabel(r"Bingham plastic viscosity  $\mu_p$  [Pa$\cdot$s]")
    ax.set_title("Bingham plastic viscosity vs.\\ solids concentration\\\n"
                 "(Paterson \\& Cooke data, C1 \\& C2 underflow tailings)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_xlim(44, 70)

    fig.tight_layout()
    out_path = os.path.join(HERE, "pc_fit_overview.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure saved -> {out_path}")

    # Save fit coefficients
    np.savez(
        os.path.join(HERE, "pc_fits.npz"),
        # Combined C1 (recommended operational prior)
        A_tau_y_C1=A_t_C1, B_tau_y_C1=B_t_C1, R2_tau_y_C1=R2_t_C1,
        A_mu_p_C1=A_m_C1, B_mu_p_C1=B_m_C1, R2_mu_p_C1=R2_m_C1,
        # M6 / C2
        A_tau_y_C2=A_t_M6, B_tau_y_C2=B_t_M6, R2_tau_y_C2=R2_t_M6,
        A_mu_p_C2=A_m_M6, B_mu_p_C2=B_m_M6, R2_mu_p_C2=R2_m_M6,
    )
    print(f"Coefficients saved -> {os.path.join(HERE, 'pc_fits.npz')}")

    # Summary table for the documents
    print("\n" + "=" * 78)
    print("Summary for the documents:")
    print(f"  Combined C1: tau_y = {A_t_C1:.3e} * exp({B_t_C1:.3f} * phi)  -- R^2 = {R2_t_C1:.4f}")
    print(f"  Combined C1: mu_p  = {A_m_C1:.3e} * exp({B_m_C1:.3f} * phi)  -- R^2 = {R2_m_C1:.4f}")
    print(f"  C2 (M6):     tau_y = {A_t_M6:.3e} * exp({B_t_M6:.3f} * phi)  -- R^2 = {R2_t_M6:.4f}")
    print(f"  C2 (M6):     mu_p  = {A_m_M6:.3e} * exp({B_m_M6:.3f} * phi)  -- R^2 = {R2_m_M6:.4f}")
    print(f"  Operational concentration envelope (% solids by mass):  [55, 68]")
    print(f"  At phi=55%:  C1 -> tau_y ~ {A_t_C1*np.exp(B_t_C1*0.55):6.2f} Pa,  mu_p ~ {A_m_C1*np.exp(B_m_C1*0.55):.4f} Pa.s")
    print(f"  At phi=65%:  C1 -> tau_y ~ {A_t_C1*np.exp(B_t_C1*0.65):6.2f} Pa,  mu_p ~ {A_m_C1*np.exp(B_m_C1*0.65):.4f} Pa.s")
    print(f"  At phi=68%:  C1 -> tau_y ~ {A_t_C1*np.exp(B_t_C1*0.68):6.2f} Pa,  mu_p ~ {A_m_C1*np.exp(B_m_C1*0.68):.4f} Pa.s")
    print("=" * 78)


if __name__ == "__main__":
    main()
