"""
hb_dual_diameter.py
-------------------

Compare three side-stream sensor designs for the virtual rheometer and
expose how much the dual-diameter trick of the CSIRO iOR is worth:

  A) single 50 mm pipe with an  8-point Q sweep   (= original baseline)
  B) single 50 mm pipe with a 16-point Q sweep   (= more measurements alone)
  C) dual 25 mm + 50 mm pipes with 8 + 8 points  (= dual-diameter trick;
                                                    same #measurements as B)

A and B share geometry; B and C have the same number of features, so
the difference between B and C isolates the value of using a second
pipe diameter (which lifts the τ_y / K identifiability degeneracy).

All experiments use:
  - the same training and test parameter samples (θ),
  - independent 2% multiplicative noise on each Δp reading,
  - the same MLP architecture and training schedule.

Median relative error per parameter is reported and bar-charted.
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
sys.path.insert(0, HERE)
from hb_inverse_network import (
    Adam,
    HeteroMLP,
    feature_space_to_theta,
    hetero_nll_grad,
    theta_to_feature_space,
)


# =============================================================================
# Vectorized HB pipe-flow solver (numpy-only, no Python loop over samples)
# =============================================================================

def q_from_tauw_vec(tau_y, K, n_idx, tau_w, D):
    """Volumetric flow rate for HB laminar pipe flow, vectorized.

    All inputs broadcastable; D is a scalar.  Returns 0 where
    tau_w <= tau_y (no yielding).
    """
    R = 0.5 * D
    yields = tau_w > tau_y
    safe_tw = np.where(yields, tau_w, tau_y + 1.0)
    phi = np.where(yields, tau_y / safe_tw, 0.0)
    one_minus_phi = np.maximum(1.0 - phi, 0.0)
    prefactor = np.pi * R ** 3 * (n_idx / (n_idx + 1.0)) * (safe_tw / K) ** (1.0 / n_idx)
    main = one_minus_phi ** ((n_idx + 1.0) / n_idx)
    bracket = (
        1.0
        - 2.0 * n_idx * one_minus_phi ** 2 / (3.0 * n_idx + 1.0)
        - 2.0 * n_idx * phi * one_minus_phi / (2.0 * n_idx + 1.0)
    )
    q = prefactor * main * bracket
    return np.where(yields, q, 0.0)


def dp_from_q_vec(theta, Q, D, L, n_iter: int = 80, tau_w_max: float = 1.0e7):
    """Pressure drop for HB laminar pipe flow, vectorized.

    theta: (N, 3) array of (tau_y, K, n).
    Q:     (S,) array of target volumetric flow rates.
    D, L:  scalar diameter and length.

    Returns dp: (N, S) array.  Uses parallel bisection on tau_w.
    """
    N = theta.shape[0]
    S = Q.shape[0]
    Q_ns = np.broadcast_to(Q[None, :], (N, S)).copy()
    tau_y = theta[:, 0:1]
    K = theta[:, 1:2]
    n_idx = theta[:, 2:3]

    tau_lo = np.broadcast_to(tau_y * (1.0 + 1.0e-9), Q_ns.shape).copy()
    tau_hi = np.full_like(Q_ns, tau_w_max)
    for _ in range(n_iter):
        mid = 0.5 * (tau_lo + tau_hi)
        q_mid = q_from_tauw_vec(tau_y, K, n_idx, mid, D)
        too_low = q_mid < Q_ns
        tau_lo = np.where(too_low, mid, tau_lo)
        tau_hi = np.where(too_low, tau_hi, mid)
    tau_w = 0.5 * (tau_lo + tau_hi)
    return 4.0 * L * tau_w / D


# =============================================================================
# Dataset construction (one or more pipes)
# =============================================================================

PARAM_RANGES = {
    "tau_y": (5.0, 200.0),     # Pa,  log-uniform
    "K":     (0.1, 20.0),       # Pa s^n, log-uniform
    "n":     (0.2, 1.0),         # uniform
}


def sample_theta(n: int, rng: np.random.Generator) -> np.ndarray:
    a, b = PARAM_RANGES["tau_y"]
    tau_y = np.exp(rng.uniform(np.log(a), np.log(b), n))
    a, b = PARAM_RANGES["K"]
    K = np.exp(rng.uniform(np.log(a), np.log(b), n))
    a, b = PARAM_RANGES["n"]
    n_idx = rng.uniform(a, b, n)
    return np.stack([tau_y, K, n_idx], axis=1)


def make_features(theta, pipe_configs, L, noise_rel, rng) -> np.ndarray:
    """Generate concatenated log(dp) features across one or more pipes.

    pipe_configs is a list of (D, q_sweep) tuples.  Returns array of
    shape (N, total_sweep_size).
    """
    dp_list = []
    for (D, q_sweep) in pipe_configs:
        dp = dp_from_q_vec(theta, q_sweep, D, L)
        dp_list.append(dp)
    dp_all = np.concatenate(dp_list, axis=1)
    if noise_rel > 0:
        dp_all = dp_all * (1.0 + noise_rel * rng.standard_normal(dp_all.shape))
    # Clip to a tiny positive number to keep the log safe under heavy noise
    dp_all = np.maximum(dp_all, 1.0e-6)
    return np.log(dp_all)


# =============================================================================
# Train + evaluate (reuses HeteroMLP/Adam from hb_inverse_network.py)
# =============================================================================

def train_and_eval(X_train_raw, y_train_raw, X_test_raw, theta_test,
                   n_epochs: int = 200, batch_size: int = 128, seed: int = 42):
    X_mu, X_std = X_train_raw.mean(axis=0), X_train_raw.std(axis=0) + 1.0e-8
    y_mu, y_std = y_train_raw.mean(axis=0), y_train_raw.std(axis=0) + 1.0e-8
    X_train = (X_train_raw - X_mu) / X_std
    X_test = (X_test_raw - X_mu) / X_std
    y_train = (y_train_raw - y_mu) / y_std

    in_dim = X_train.shape[1]
    out_dim = 2 * y_train.shape[1]
    net = HeteroMLP(in_dim, [64, 64], out_dim, seed=seed)
    opt = Adam(net.layers, lr=1e-3)

    rng_tr = np.random.default_rng(7)
    n_train = X_train.shape[0]
    for _ in range(n_epochs):
        perm = rng_tr.permutation(n_train)
        for start in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[start:start + batch_size]
            out = net.forward(X_train[idx])
            grads = net.backward(hetero_nll_grad(out, y_train[idx]))
            opt.step(net.layers, grads)

    out_test = net.forward(X_test)
    mu_log = out_test[:, :3] * y_std + y_mu
    sigma_log = np.exp(0.5 * np.clip(out_test[:, 3:], -8.0, 8.0)) * y_std
    pred_mean = feature_space_to_theta(mu_log)
    lo_log = mu_log - 1.96 * sigma_log
    hi_log = mu_log + 1.96 * sigma_log
    pred_lo = np.stack([np.exp(lo_log[:, 0]), np.exp(lo_log[:, 1]), lo_log[:, 2]], axis=1)
    pred_hi = np.stack([np.exp(hi_log[:, 0]), np.exp(hi_log[:, 1]), hi_log[:, 2]], axis=1)

    rel_err = np.median(np.abs(pred_mean - theta_test) / np.maximum(theta_test, 1e-9), axis=0)
    cov = ((theta_test >= pred_lo) & (theta_test <= pred_hi)).mean(axis=0)
    return rel_err, cov


# =============================================================================
# Main: three experiments, common theta, comparison bar chart
# =============================================================================

def main() -> None:
    t0 = time.time()
    L = 2.0  # pipe length [m]
    NOISE = 0.02
    n_train, n_test = 5000, 1000

    # Sample theta once and re-use across experiments
    theta_train = sample_theta(n_train, np.random.default_rng(2025))
    theta_test = sample_theta(n_test, np.random.default_rng(99))
    y_train_raw = theta_to_feature_space(theta_train)
    print(f"[{time.time()-t0:5.1f}s] Sampled {n_train} train + {n_test} test theta.")

    # Mining-scale pipeline (JVM review): main pipe D=600 mm; dual-diameter
    # design uses a parallel 300 mm + 600 mm side-stream loop.
    q_8 = np.logspace(-3.0, -1.0, 8)
    q_16 = np.logspace(-3.0, -1.0, 16)

    experiments = [
        ("A: single pipe D=600 mm,  8 dp",  [(0.600, q_8)]),
        ("B: single pipe D=600 mm, 16 dp",  [(0.600, q_16)]),
        ("C: dual pipes 300 + 600 mm, 16 dp", [(0.300, q_8), (0.600, q_8)]),
    ]

    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, (label, cfg) in enumerate(experiments):
        rng_tr_noise = np.random.default_rng(100 + k)
        rng_te_noise = np.random.default_rng(200 + k)
        t1 = time.time()
        X_train_raw = make_features(theta_train, cfg, L, NOISE, rng_tr_noise)
        X_test_raw = make_features(theta_test, cfg, L, NOISE, rng_te_noise)
        t_gen = time.time() - t1
        n_feat = X_train_raw.shape[1]
        t2 = time.time()
        rel_err, cov = train_and_eval(X_train_raw, y_train_raw, X_test_raw, theta_test)
        t_tr = time.time() - t2
        print(
            f"\n[{time.time()-t0:5.1f}s] {label}  ({n_feat} features)"
            f"   data {t_gen:4.1f}s   train {t_tr:4.1f}s"
        )
        print(
            f"   tau_y err={rel_err[0]*100:5.2f}%  cov={cov[0]*100:5.1f}%   |   "
            f"K err={rel_err[1]*100:5.2f}%  cov={cov[1]*100:5.1f}%   |   "
            f"n err={rel_err[2]*100:5.2f}%  cov={cov[2]*100:5.1f}%"
        )
        results[label] = (rel_err, cov)

    # -----------------------------------------------------------------------
    # Bar chart: median relative error per parameter, per experiment
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    labels_exp = list(results.keys())
    x = np.arange(len(labels_exp))
    width = 0.26
    colors = ["tab:blue", "tab:orange", "tab:green"]
    pretty = [r"$\tau_y$  (yield stress)", r"$K$  (consistency)", r"$n$  (flow index)"]
    for i, (c, lab) in enumerate(zip(colors, pretty)):
        vals = [results[k][0][i] * 100 for k in labels_exp]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=lab, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.05, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=9, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_exp, fontsize=10)
    ax.set_ylabel("median relative error on 1000 unseen test samples  [%]")
    ax.set_title("Effect of side-stream sensor design on parameter recovery\n"
                 "(same 5000 thetas, same 2% noise on dp, same MLP architecture)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 100.0)
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(title="parameter", loc="upper right", fontsize=10)
    fig.tight_layout()
    out_path = os.path.join(HERE, "dual_diameter_comparison.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[{time.time()-t0:5.1f}s] saved {out_path}")

    # -----------------------------------------------------------------------
    # Summary table to stdout
    # -----------------------------------------------------------------------
    print("\nSummary (median relative error):")
    print("                                              tau_y     K       n")
    for k in labels_exp:
        re_, _ = results[k]
        print(f"  {k:46s}  {re_[0]*100:5.2f}%  {re_[1]*100:6.2f}%  {re_[2]*100:5.2f}%")
    print("\nKey comparison:  B -> C isolates the dual-diameter effect (same #features).")
    print(f"\n[{time.time()-t0:5.1f}s] Done.")


if __name__ == "__main__":
    main()
