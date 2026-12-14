"""
hb_v3_main.py
-------------

V3 of the virtual sensor proof of concept: simulator priors are now
empirically anchored to the Paterson & Cooke 2024-2025 Bingham
correlations measured on the underflow tailings of Freeport
concentrators C1 (120 ktpd) and C2 (300 ktpd).

Key methodological changes vs.\\ V2:

  1. Restrict to a Bingham constitutive law (n=1).  The Paterson & Cooke
     laboratory ground truth is reported as Bingham; we therefore infer
     the two-parameter set (tau_y, mu_p) instead of the three-parameter HB
     set (tau_y, K, n).

  2. Replace the synthetic log-uniform priors on (tau_y, mu_p) with the
     empirical exponential correlations
         tau_y(phi_v) = A_tau * exp(B_tau * phi_v)
         mu_p(phi_v)  = A_mu  * exp(B_mu  * phi_v)
     fitted in paterson_cooke_fit.py from real C1/C2 lab samples, with
     lognormal dispersion added to reflect natural variability.

  3. Add the slurry solids mass fraction phi_v as an explicit input
     feature to the network.  In a real plant, phi_v is directly given
     by Coriolis or nucleonic density measurements, so this is an
     immediately available signal that tightens the inverse problem.

  4. Dual-diameter side-stream loop at industrial scale (300 mm + 600 mm).

The result is an in-silico sensor whose accuracy figures, while still
synthetic, are now reported on the *actual* operational envelope of
Freeport's C1 / C2 underflows.
"""

from __future__ import annotations
import os
import sys
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PARENT)

# Reuse the vectorized HB solver and the MLP backbone from V2
from hb_dual_diameter import dp_from_q_vec  # vectorized HB pipe-flow solver
from hb_inverse_network import HeteroMLP, Adam, hetero_nll_grad


# ============================================================================
# Empirical prior from Paterson & Cooke fits
# ============================================================================

def load_pc_coefficients(npz_path: str) -> dict:
    z = np.load(npz_path)
    out = {k: float(z[k]) for k in z.files}
    return out


def sample_theta_from_pc(
    n: int,
    pc: dict,
    rng: np.random.Generator,
    phi_v_range: tuple[float, float] = (0.55, 0.68),
    sigma_tau_log: float = 0.15,
    sigma_mu_log: float = 0.20,
) -> dict:
    """Sample (phi_v, tau_y, mu_p) from the P&C-anchored prior.

    Returns a dict with:
        'phi_v'  : (n,)  solids mass fraction in phi_v_range
        'tau_y'  : (n,)  yield stress [Pa]
        'mu_p'   : (n,)  plastic viscosity [Pa s]
        'theta_HB': (n, 3)  (tau_y, K=mu_p, n=1) for the HB-form solver
    """
    phi_v = rng.uniform(phi_v_range[0], phi_v_range[1], n)
    log_tau = (
        np.log(pc["A_tau_y_C1"])
        + pc["B_tau_y_C1"] * phi_v
        + rng.standard_normal(n) * sigma_tau_log
    )
    log_mu = (
        np.log(pc["A_mu_p_C1"])
        + pc["B_mu_p_C1"] * phi_v
        + rng.standard_normal(n) * sigma_mu_log
    )
    tau_y = np.exp(log_tau)
    mu_p = np.exp(log_mu)
    n_idx = np.ones(n)  # Bingham
    theta_HB = np.stack([tau_y, mu_p, n_idx], axis=1)
    return dict(phi_v=phi_v, tau_y=tau_y, mu_p=mu_p, theta_HB=theta_HB)


def make_dual_pipe_features(
    theta_HB: np.ndarray,
    phi_v: np.ndarray,
    pipe_configs: list[tuple[float, np.ndarray]],
    L: float,
    noise_rel: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate the log(dp) feature vector for each sample, including phi_v
    as an extra feature appended at the end.

    pipe_configs: list of (D, q_sweep) tuples.
    Returns array of shape (N, total_dp + 1).
    """
    dp_list = []
    for D, q_sweep in pipe_configs:
        dp = dp_from_q_vec(theta_HB, q_sweep, D, L)
        dp_list.append(dp)
    dp_all = np.concatenate(dp_list, axis=1)
    if noise_rel > 0:
        dp_all = dp_all * (1.0 + noise_rel * rng.standard_normal(dp_all.shape))
    dp_all = np.maximum(dp_all, 1.0e-6)
    log_dp = np.log(dp_all)
    feats = np.concatenate([log_dp, phi_v[:, None]], axis=1)
    return feats


# ============================================================================
# Train + evaluate Bingham (n=1) virtual sensor
# ============================================================================

def train_bingham_sensor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test_raw: np.ndarray,  # un-normalized for diagnostics
    *,
    hidden: list[int] = [64, 64],
    n_epochs: int = 400,
    batch_size: int = 128,
    seed: int = 42,
    lr: float = 1e-3,
) -> dict:
    n_train, in_dim = X_train.shape
    out_dim = 2 * y_train.shape[1]
    net = HeteroMLP(in_dim, hidden, out_dim, seed=seed)
    opt = Adam(net.layers, lr=lr)

    rng_tr = np.random.default_rng(7)
    losses = []
    for ep in range(n_epochs):
        perm = rng_tr.permutation(n_train)
        epoch_loss = 0.0
        nb = 0
        for s in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            out = net.forward(X_train[idx])
            grads = net.backward(hetero_nll_grad(out, y_train[idx]))
            opt.step(net.layers, grads)
            mu = out[:, : y_train.shape[1]]
            sv = np.clip(out[:, y_train.shape[1] :], -8.0, 8.0)
            epoch_loss += float(0.5 * (np.exp(-sv) * (mu - y_train[idx]) ** 2 + sv).sum(axis=1).mean())
            nb += 1
        losses.append(epoch_loss / nb)

    # Eval
    out_test = net.forward(X_test)
    p = y_train.shape[1]
    mu_n = out_test[:, :p]
    s_n = np.clip(out_test[:, p:], -8.0, 8.0)
    sigma_n = np.exp(0.5 * s_n)
    return dict(net=net, losses=losses, mu_n=mu_n, sigma_n=sigma_n)


# ============================================================================
# Main experiment
# ============================================================================

def main() -> None:
    t0 = time.time()

    # ---- Industrial mining-scale geometry (per JVM review) ----
    D_main = 0.6   # main pipeline diameter [m]
    D_small = 0.3  # parallel small-diameter side-stream pipe [m]
    L = 2.0        # instrumented segment length [m]
    q_sweep = np.logspace(-3.0, -1.0, 8)  # 8 flow rates [m^3/s]
    pipe_configs_dual = [(D_small, q_sweep), (D_main, q_sweep)]
    pipe_configs_single = [(D_main, q_sweep)]

    # ---- Empirical Paterson & Cooke prior ----
    pc = load_pc_coefficients(os.path.join(HERE, "pc_fits.npz"))
    print(f"[{time.time()-t0:5.1f}s] Loaded P&C coefficients:")
    print(f"   C1: tau_y = {pc['A_tau_y_C1']:.3e} exp({pc['B_tau_y_C1']:.3f} phi)")
    print(f"   C1: mu_p  = {pc['A_mu_p_C1']:.3e} exp({pc['B_mu_p_C1']:.3f} phi)")

    # ---- Sample training and test sets ----
    n_train, n_test = 8000, 1500
    NOISE = 0.02
    rng_d = np.random.default_rng(2025)
    train_pc = sample_theta_from_pc(n_train, pc, rng_d)
    rng_te = np.random.default_rng(99)
    test_pc = sample_theta_from_pc(n_test, pc, rng_te)
    print(f"[{time.time()-t0:5.1f}s] Sampled {n_train} train + {n_test} test (phi_v in [0.55, 0.68])")
    print(f"   train tau_y range: [{train_pc['tau_y'].min():.2f}, {train_pc['tau_y'].max():.1f}] Pa")
    print(f"   train mu_p  range: [{train_pc['mu_p'].min():.4f}, {train_pc['mu_p'].max():.4f}] Pa.s")

    # ---- Features (dual-diameter + phi_v) ----
    rng_nt = np.random.default_rng(100)
    rng_ne = np.random.default_rng(200)
    X_train_raw = make_dual_pipe_features(
        train_pc["theta_HB"], train_pc["phi_v"], pipe_configs_dual, L, NOISE, rng_nt
    )
    X_test_raw = make_dual_pipe_features(
        test_pc["theta_HB"], test_pc["phi_v"], pipe_configs_dual, L, NOISE, rng_ne
    )

    # Targets in log-space (Bingham only: tau_y, mu_p)
    y_train_raw = np.stack([np.log(train_pc["tau_y"]), np.log(train_pc["mu_p"])], axis=1)
    y_test_raw = np.stack([np.log(test_pc["tau_y"]), np.log(test_pc["mu_p"])], axis=1)

    # Normalize
    X_mu = X_train_raw.mean(axis=0)
    X_std = X_train_raw.std(axis=0) + 1e-8
    y_mu = y_train_raw.mean(axis=0)
    y_std = y_train_raw.std(axis=0) + 1e-8
    X_train = (X_train_raw - X_mu) / X_std
    X_test = (X_test_raw - X_mu) / X_std
    y_train = (y_train_raw - y_mu) / y_std

    print(f"[{time.time()-t0:5.1f}s] Feature dim: {X_train.shape[1]} (= 16 dp + 1 phi_v)")
    print(f"[{time.time()-t0:5.1f}s] Training dual-diameter Bingham sensor...")

    res_dual = train_bingham_sensor(
        X_train, y_train, X_test, y_test_raw, n_epochs=400, batch_size=128
    )
    print(f"[{time.time()-t0:5.1f}s] Training done. Final NLL = {res_dual['losses'][-1]:.4f}")

    # Convert predictions back to original scale
    mu_log = res_dual["mu_n"] * y_std + y_mu
    sigma_log = res_dual["sigma_n"] * y_std
    pred = dict(
        tau_y=np.exp(mu_log[:, 0]),
        mu_p=np.exp(mu_log[:, 1]),
        tau_y_lo=np.exp(mu_log[:, 0] - 1.96 * sigma_log[:, 0]),
        tau_y_hi=np.exp(mu_log[:, 0] + 1.96 * sigma_log[:, 0]),
        mu_p_lo=np.exp(mu_log[:, 1] - 1.96 * sigma_log[:, 1]),
        mu_p_hi=np.exp(mu_log[:, 1] + 1.96 * sigma_log[:, 1]),
    )
    true_tau = test_pc["tau_y"]
    true_mu = test_pc["mu_p"]

    # Metrics
    err_tau = np.median(np.abs(pred["tau_y"] - true_tau) / true_tau)
    err_mu = np.median(np.abs(pred["mu_p"] - true_mu) / true_mu)
    cov_tau = ((true_tau >= pred["tau_y_lo"]) & (true_tau <= pred["tau_y_hi"])).mean()
    cov_mu = ((true_mu >= pred["mu_p_lo"]) & (true_mu <= pred["mu_p_hi"])).mean()
    print(f"\n=== Dual-diameter Bingham sensor, P&C-anchored prior ===")
    print(f"   tau_y :   median rel. err = {err_tau*100:5.2f}%   95% CI coverage = {cov_tau*100:5.1f}%")
    print(f"   mu_p  :   median rel. err = {err_mu*100:5.2f}%   95% CI coverage = {cov_mu*100:5.1f}%")

    # ---- Repeat for single-pipe baseline ----
    X_train_sp_raw = make_dual_pipe_features(
        train_pc["theta_HB"], train_pc["phi_v"], pipe_configs_single, L, NOISE,
        np.random.default_rng(101),
    )
    X_test_sp_raw = make_dual_pipe_features(
        test_pc["theta_HB"], test_pc["phi_v"], pipe_configs_single, L, NOISE,
        np.random.default_rng(201),
    )
    X_mu_sp = X_train_sp_raw.mean(axis=0)
    X_std_sp = X_train_sp_raw.std(axis=0) + 1e-8
    X_train_sp = (X_train_sp_raw - X_mu_sp) / X_std_sp
    X_test_sp = (X_test_sp_raw - X_mu_sp) / X_std_sp
    print(f"[{time.time()-t0:5.1f}s] Training single-pipe baseline ...")
    res_single = train_bingham_sensor(
        X_train_sp, y_train, X_test_sp, y_test_raw, n_epochs=400, batch_size=128
    )
    mu_log_sp = res_single["mu_n"] * y_std + y_mu
    sigma_log_sp = res_single["sigma_n"] * y_std
    pred_sp = dict(
        tau_y=np.exp(mu_log_sp[:, 0]),
        mu_p=np.exp(mu_log_sp[:, 1]),
        tau_y_lo=np.exp(mu_log_sp[:, 0] - 1.96 * sigma_log_sp[:, 0]),
        tau_y_hi=np.exp(mu_log_sp[:, 0] + 1.96 * sigma_log_sp[:, 0]),
        mu_p_lo=np.exp(mu_log_sp[:, 1] - 1.96 * sigma_log_sp[:, 1]),
        mu_p_hi=np.exp(mu_log_sp[:, 1] + 1.96 * sigma_log_sp[:, 1]),
    )
    err_tau_sp = np.median(np.abs(pred_sp["tau_y"] - true_tau) / true_tau)
    err_mu_sp = np.median(np.abs(pred_sp["mu_p"] - true_mu) / true_mu)
    cov_tau_sp = ((true_tau >= pred_sp["tau_y_lo"]) & (true_tau <= pred_sp["tau_y_hi"])).mean()
    cov_mu_sp = ((true_mu >= pred_sp["mu_p_lo"]) & (true_mu <= pred_sp["mu_p_hi"])).mean()
    print(f"\n=== Single-pipe (D=600 mm) Bingham sensor, P&C-anchored prior ===")
    print(f"   tau_y :   median rel. err = {err_tau_sp*100:5.2f}%   95% CI coverage = {cov_tau_sp*100:5.1f}%")
    print(f"   mu_p  :   median rel. err = {err_mu_sp*100:5.2f}%   95% CI coverage = {cov_mu_sp*100:5.1f}%")

    # =========================================================================
    # Plots
    # =========================================================================

    # ---- Parity plot (dual) ----
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.5))
    titles = [r"Yield stress  $\tau_y$  [Pa]", r"Plastic viscosity  $\mu_p$  [Pa$\cdot$s]"]
    for i, (ax, title, t, m, lo, hi) in enumerate(
        zip(
            axes,
            titles,
            [true_tau, true_mu],
            [pred["tau_y"], pred["mu_p"]],
            [pred["tau_y_lo"], pred["mu_p_lo"]],
            [pred["tau_y_hi"], pred["mu_p_hi"]],
        )
    ):
        yerr = np.clip(np.stack([m - lo, hi - m], axis=0), 0, None)
        ax.errorbar(t, m, yerr=yerr, fmt="o", ms=3, alpha=0.35,
                    color="tab:blue", ecolor="tab:blue", elinewidth=0.5)
        lim_lo = float(min(t.min(), m.min()))
        lim_hi = float(max(t.max(), m.max()))
        pad = (np.log10(lim_hi) - np.log10(lim_lo)) * 0.05
        l_lo = 10 ** (np.log10(lim_lo) - pad)
        l_hi = 10 ** (np.log10(lim_hi) + pad)
        ax.plot([l_lo, l_hi], [l_lo, l_hi], "k--", lw=1.5, alpha=0.85,
                label="ideal (predicted = true)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(l_lo, l_hi); ax.set_ylim(l_lo, l_hi)
        ax.set_xlabel("true value (from P\\&C correlation)")
        ax.set_ylabel("predicted value (mean +/- 95\\% CI)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left", fontsize=10)
    fig.suptitle(
        "V3 virtual sensor: recovery of Bingham parameters on P\\&C-anchored synthetic test set\\\n"
        f"(dual-diameter 300+600 mm, $\\phi_v \\in [55\\%, 68\\%]$ from C1 operational envelope)",
        y=1.05, fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "v3_parity_dual.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[{time.time()-t0:5.1f}s] saved v3_parity_dual.png")

    # ---- Validation against lab "ground truth" (the P&C correlation itself) ----
    # We sample phi_v on a dense grid in the operational range and compare:
    #   (a) the P&C lab correlation (treated as ground truth)
    #   (b) the network's mean prediction
    phi_grid = np.linspace(0.55, 0.68, 14)
    tau_y_lab = pc["A_tau_y_C1"] * np.exp(pc["B_tau_y_C1"] * phi_grid)
    mu_p_lab = pc["A_mu_p_C1"] * np.exp(pc["B_mu_p_C1"] * phi_grid)
    theta_grid = np.stack([tau_y_lab, mu_p_lab, np.ones_like(phi_grid)], axis=1)
    X_grid_raw = make_dual_pipe_features(
        theta_grid, phi_grid, pipe_configs_dual, L, 0.0, np.random.default_rng(0),
    )
    X_grid = (X_grid_raw - X_mu) / X_std
    out_grid = res_dual["net"].forward(X_grid)
    mu_log_grid = out_grid[:, :2] * y_std + y_mu
    pred_tau_grid = np.exp(mu_log_grid[:, 0])
    pred_mu_grid = np.exp(mu_log_grid[:, 1])

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    ax = axes[0]
    phi_dense = np.linspace(0.55, 0.68, 100)
    ax.semilogy(phi_dense * 100,
                pc["A_tau_y_C1"] * np.exp(pc["B_tau_y_C1"] * phi_dense),
                "k-", lw=2, label="Paterson \\& Cooke lab fit (C1, ground truth)")
    ax.semilogy(phi_grid * 100, pred_tau_grid, "o", ms=8, color="tab:red",
                label="V3 virtual-sensor prediction on lab points")
    ax.set_xlabel("Slurry solids concentration  $\\phi_v$  [\\% mass]")
    ax.set_ylabel(r"Bingham yield stress  $\tau_y$  [Pa]")
    ax.set_title("Recovery of the P\\&C $\\tau_y$ correlation by the V3 sensor")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)

    ax = axes[1]
    ax.semilogy(phi_dense * 100,
                pc["A_mu_p_C1"] * np.exp(pc["B_mu_p_C1"] * phi_dense),
                "k-", lw=2, label="Paterson \\& Cooke lab fit (C1, ground truth)")
    ax.semilogy(phi_grid * 100, pred_mu_grid, "o", ms=8, color="tab:red",
                label="V3 virtual-sensor prediction on lab points")
    ax.set_xlabel("Slurry solids concentration  $\\phi_v$  [\\% mass]")
    ax.set_ylabel(r"Bingham plastic viscosity  $\mu_p$  [Pa$\cdot$s]")
    ax.set_title("Recovery of the P\\&C $\\mu_p$ correlation by the V3 sensor")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "v3_validation_against_lab.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{time.time()-t0:5.1f}s] saved v3_validation_against_lab.png")

    # ---- Sensor design comparison: single vs dual ----
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    cats = ["Yield stress $\\tau_y$", "Plastic viscosity $\\mu_p$"]
    x = np.arange(2)
    width = 0.34
    single = [err_tau_sp * 100, err_mu_sp * 100]
    dual = [err_tau * 100, err_mu * 100]
    b1 = ax.bar(x - width / 2, single, width, color="tab:orange", label="Single 600 mm pipe")
    b2 = ax.bar(x + width / 2, dual, width, color="tab:blue", label="Dual 300+600 mm pipes")
    for bs, vals in [(b1, single), (b2, dual)]:
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.04, f"{v:.1f}\\%",
                    ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11)
    ax.set_ylabel("median relative error  [\\%]")
    ax.set_title("Effect of sensor design on Bingham parameter recovery\\\n"
                 "(V3 -- empirically anchored P\\&C prior, $\\phi_v$ as input feature)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 50)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "v3_sensor_design_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{time.time()-t0:5.1f}s] saved v3_sensor_design_comparison.png")

    # ---- Save the final summary ----
    summary = dict(
        err_tau_dual=err_tau * 100, err_mu_dual=err_mu * 100,
        cov_tau_dual=cov_tau * 100, cov_mu_dual=cov_mu * 100,
        err_tau_single=err_tau_sp * 100, err_mu_single=err_mu_sp * 100,
        cov_tau_single=cov_tau_sp * 100, cov_mu_single=cov_mu_sp * 100,
        phi_v_range=(0.55, 0.68),
        n_train=n_train, n_test=n_test,
        D_main=D_main, D_small=D_small, L=L,
        pc_A_tau=pc["A_tau_y_C1"], pc_B_tau=pc["B_tau_y_C1"],
        pc_A_mu=pc["A_mu_p_C1"], pc_B_mu=pc["B_mu_p_C1"],
    )
    np.savez(os.path.join(HERE, "v3_results_summary.npz"), **summary)
    print(f"[{time.time()-t0:5.1f}s] saved v3_results_summary.npz")

    print(f"\nTotal runtime: {time.time()-t0:.1f} s")
    print("\n" + "=" * 78)
    print("V3 HEADLINE NUMBERS (Bingham, P&C-anchored prior, industrial scale)")
    print("=" * 78)
    print(f"  Single-pipe baseline (600 mm):")
    print(f"    tau_y err = {err_tau_sp*100:5.2f}%   coverage = {cov_tau_sp*100:5.1f}%")
    print(f"    mu_p  err = {err_mu_sp*100:5.2f}%   coverage = {cov_mu_sp*100:5.1f}%")
    print(f"  Dual-diameter (300+600 mm):")
    print(f"    tau_y err = {err_tau*100:5.2f}%   coverage = {cov_tau*100:5.1f}%")
    print(f"    mu_p  err = {err_mu*100:5.2f}%   coverage = {cov_mu*100:5.1f}%")


if __name__ == "__main__":
    main()
