"""
hb_inverse_network.py
---------------------

Proof-of-concept training of a small amortized inverse network
("virtual sensor") that maps a Q-DeltaP sweep, as a side-stream rheometer
would record, to the Herschel-Bulkley parameters (tau_y, K, n) with
heteroscedastic Gaussian uncertainty.

Pipeline:
  1. Generate (theta, dp-sweep) pairs by sampling theta from a prior
     and pushing each draw through the analytical 1D HB pipe solver.
  2. Train a small MLP whose head outputs both a mean and a log-variance
     for each parameter, using the Gaussian NLL loss.
  3. Evaluate on a held-out test set: report median relative error and
     empirical coverage of the 95% credible interval, and produce
       (a) a parity plot per parameter, with 95% CI bars,
       (b) a calibration curve (empirical vs nominal coverage).

Implementation: pure NumPy + Adam (no PyTorch / scipy dependency).
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import the solver from the companion module
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from hb_pipe_solver import PipeGeometry, generate_q_sweep_dataset


# =============================================================================
# Minimal MLP with two heads (mean, log-variance) in pure NumPy
# =============================================================================

class HeteroMLP:
    """ReLU MLP whose final linear head emits [means, log-variances]."""

    def __init__(self, in_dim: int, hidden: list[int], out_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.layers: list[list[np.ndarray]] = []
        prev = in_dim
        for h in hidden:
            W = rng.standard_normal((prev, h)) * np.sqrt(2.0 / prev)
            b = np.zeros(h)
            self.layers.append([W, b])
            prev = h
        # Final head with small init so initial log-vars are moderate
        W = rng.standard_normal((prev, out_dim)) * np.sqrt(1.0 / prev) * 0.5
        b = np.zeros(out_dim)
        self.layers.append([W, b])

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._a = [X]
        self._z = []
        a = X
        for i, (W, b) in enumerate(self.layers):
            z = a @ W + b
            self._z.append(z)
            a = np.maximum(z, 0.0) if i < len(self.layers) - 1 else z
            self._a.append(a)
        return a

    def backward(self, dout: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        grads: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(self.layers)
        d = dout
        for i in range(len(self.layers) - 1, -1, -1):
            W, _ = self.layers[i]
            a_prev = self._a[i]
            dW = a_prev.T @ d
            db = d.sum(axis=0)
            grads[i] = (dW, db)
            if i > 0:
                d = d @ W.T
                d = d * (self._z[i - 1] > 0)
        return grads  # type: ignore[return-value]


class Adam:
    """Plain Adam optimizer for a list-of-[W, b] parameter structure."""

    def __init__(self, layers, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self.mW = [np.zeros_like(W) for W, _ in layers]
        self.mb = [np.zeros_like(b) for _, b in layers]
        self.vW = [np.zeros_like(W) for W, _ in layers]
        self.vb = [np.zeros_like(b) for _, b in layers]

    def step(self, layers, grads):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        for i, ((W, b), (dW, db)) in enumerate(zip(layers, grads)):
            self.mW[i] = self.b1 * self.mW[i] + (1 - self.b1) * dW
            self.mb[i] = self.b1 * self.mb[i] + (1 - self.b1) * db
            self.vW[i] = self.b2 * self.vW[i] + (1 - self.b2) * dW * dW
            self.vb[i] = self.b2 * self.vb[i] + (1 - self.b2) * db * db
            W -= self.lr * (self.mW[i] / bc1) / (np.sqrt(self.vW[i] / bc2) + self.eps)
            b -= self.lr * (self.mb[i] / bc1) / (np.sqrt(self.vb[i] / bc2) + self.eps)


# =============================================================================
# Heteroscedastic Gaussian NLL
# =============================================================================

def hetero_nll(out: np.ndarray, y: np.ndarray) -> float:
    p = y.shape[1]
    mu = out[:, :p]
    s = np.clip(out[:, p:], -8.0, 8.0)
    return float(0.5 * (np.exp(-s) * (mu - y) ** 2 + s).sum(axis=1).mean())


def hetero_nll_grad(out: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = y.shape[1]
    n = out.shape[0]
    mu = out[:, :p]
    s = np.clip(out[:, p:], -8.0, 8.0)
    e_neg_s = np.exp(-s)
    dmu = e_neg_s * (mu - y) / n
    ds = 0.5 * (1.0 - e_neg_s * (mu - y) ** 2) / n
    return np.concatenate([dmu, ds], axis=1)


# =============================================================================
# Feature / target transforms
# =============================================================================

def theta_to_feature_space(theta: np.ndarray) -> np.ndarray:
    """(tau_y, K, n) -> (log tau_y, log K, n).  The flow index n is left
    untransformed so the linear-Gaussian output head respects its scale."""
    return np.stack([np.log(theta[:, 0]), np.log(theta[:, 1]), theta[:, 2]], axis=1)


def feature_space_to_theta(z: np.ndarray) -> np.ndarray:
    return np.stack([np.exp(z[:, 0]), np.exp(z[:, 1]), z[:, 2]], axis=1)


# =============================================================================
# Main: train + evaluate + plot
# =============================================================================

def main() -> None:
    t0 = time.time()
    out_dir = _HERE
    rng_data = np.random.default_rng(0)

    # Mining-scale industrial slurry pipeline (per JVM review): D = 600 mm
    geom = PipeGeometry(D=0.6, L=2.0)
    q_sweep = np.logspace(-3.0, -1.0, 8)  # 1e-3 to 0.1 m^3/s, plausible at D=600 mm

    n_train, n_test = 5000, 1000
    print(f"[{time.time()-t0:5.1f}s] Generating {n_train} training and {n_test} test samples...")
    train = generate_q_sweep_dataset(
        n_train, geom, q_sweep=q_sweep, noise_dp_rel=0.02, rng=rng_data
    )
    test = generate_q_sweep_dataset(
        n_test, geom, q_sweep=q_sweep, noise_dp_rel=0.02,
        rng=np.random.default_rng(1),
    )

    # Inputs: log of dp values (8 features per sample)
    X_train_raw = np.log(train["dp"])
    y_train_raw = theta_to_feature_space(train["theta"])
    X_test_raw = np.log(test["dp"])
    y_test_raw = theta_to_feature_space(test["theta"])

    # Z-score normalization (fit on train, applied to both)
    X_mu, X_std = X_train_raw.mean(axis=0), X_train_raw.std(axis=0) + 1e-8
    y_mu, y_std = y_train_raw.mean(axis=0), y_train_raw.std(axis=0) + 1e-8
    X_train = (X_train_raw - X_mu) / X_std
    X_test = (X_test_raw - X_mu) / X_std
    y_train = (y_train_raw - y_mu) / y_std

    # Build network: 8 -> 64 -> 64 -> 6  (3 means + 3 log-vars)
    in_dim = X_train.shape[1]
    out_dim = 2 * y_train.shape[1]
    net = HeteroMLP(in_dim, [64, 64], out_dim, seed=42)
    opt = Adam(net.layers, lr=1e-3)

    n_epochs = 400
    batch_size = 64
    losses = []
    rng_tr = np.random.default_rng(7)
    print(f"[{time.time()-t0:5.1f}s] Training {n_epochs} epochs, batch size {batch_size}...")
    for epoch in range(n_epochs):
        perm = rng_tr.permutation(n_train)
        epoch_loss = 0.0
        nb = 0
        for start in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[start:start + batch_size]
            Xb, yb = X_train[idx], y_train[idx]
            out = net.forward(Xb)
            loss = hetero_nll(out, yb)
            dout = hetero_nll_grad(out, yb)
            grads = net.backward(dout)
            opt.step(net.layers, grads)
            epoch_loss += loss
            nb += 1
        losses.append(epoch_loss / nb)
        if (epoch + 1) % 50 == 0:
            print(f"[{time.time()-t0:5.1f}s]   epoch {epoch+1:4d}   train NLL = {losses[-1]:7.4f}")

    # ---------------- Evaluation ----------------
    print(f"\n[{time.time()-t0:5.1f}s] Evaluating on the held-out test set...")
    out_test = net.forward(X_test)
    mu_n = out_test[:, :3]
    s_n = np.clip(out_test[:, 3:], -8.0, 8.0)
    sigma_n = np.exp(0.5 * s_n)

    # Back to feature space (log tau_y, log K, n)
    mu_log = mu_n * y_std + y_mu
    sigma_log = sigma_n * y_std
    lo_log = mu_log - 1.96 * sigma_log
    hi_log = mu_log + 1.96 * sigma_log

    # Back to original parameter space
    pred_mean = feature_space_to_theta(mu_log)
    pred_lo = np.stack([np.exp(lo_log[:, 0]), np.exp(lo_log[:, 1]), lo_log[:, 2]], axis=1)
    pred_hi = np.stack([np.exp(hi_log[:, 0]), np.exp(hi_log[:, 1]), hi_log[:, 2]], axis=1)
    true = test["theta"]

    names = ["tau_y", "K    ", "n    "]
    print("\nTest-set metrics (over 1000 unseen parameter sets):")
    print("  parameter  median rel.err   95% CI coverage")
    print("  ---------  --------------   ---------------")
    for i, nm in enumerate(names):
        rel_err = float(np.median(np.abs(pred_mean[:, i] - true[:, i]) / np.maximum(true[:, i], 1e-9)))
        cov = float(((true[:, i] >= pred_lo[:, i]) & (true[:, i] <= pred_hi[:, i])).mean())
        print(f"  {nm}      {rel_err*100:6.2f} %         {cov*100:5.1f} %")

    print("\nExample recoveries (5 random test samples):")
    sample_idx = np.random.default_rng(11).choice(len(true), 5, replace=False)
    print("    true tau_y | pred tau_y (95% CI)        | true K | pred K     | true n | pred n")
    print("    " + "-" * 90)
    for idx in sample_idx:
        print(
            f"    {true[idx,0]:8.2f} Pa | {pred_mean[idx,0]:6.2f}  "
            f"[{pred_lo[idx,0]:6.2f}, {pred_hi[idx,0]:6.2f}] Pa | "
            f"{true[idx,1]:5.2f}  | {pred_mean[idx,1]:5.2f}      | "
            f"{true[idx,2]:5.3f}  | {pred_mean[idx,2]:5.3f}"
        )

    # ---------------- Plot 1: Parity ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))
    titles = [
        r"Yield stress  $\tau_y$  [Pa]",
        r"Consistency index  $K$  [Pa$\cdot$s$^n$]",
        r"Flow index  $n$",
    ]
    use_log = [True, True, False]
    for i, (ax, ti, log_axes) in enumerate(zip(axes, titles, use_log)):
        t = true[:, i]
        m = pred_mean[:, i]
        l = pred_lo[:, i]
        h = pred_hi[:, i]
        yerr = np.clip(np.stack([m - l, h - m], axis=0), 0.0, None)
        ax.errorbar(
            t, m, yerr=yerr, fmt="o", ms=2.8, alpha=0.35,
            color="tab:blue", ecolor="tab:blue", elinewidth=0.5, capsize=0,
        )
        lim_lo = float(min(t.min(), m.min()))
        lim_hi = float(max(t.max(), m.max()))
        if log_axes:
            ax.set_xscale("log")
            ax.set_yscale("log")
            pad = (np.log10(lim_hi) - np.log10(lim_lo)) * 0.05
            lim_lo_p = 10 ** (np.log10(lim_lo) - pad)
            lim_hi_p = 10 ** (np.log10(lim_hi) + pad)
        else:
            pad = (lim_hi - lim_lo) * 0.05
            lim_lo_p, lim_hi_p = lim_lo - pad, lim_hi + pad
        ax.plot(
            [lim_lo_p, lim_hi_p], [lim_lo_p, lim_hi_p],
            "k--", lw=1.5, alpha=0.85, label="ideal (predicted = true)",
        )
        ax.set_xlim(lim_lo_p, lim_hi_p)
        ax.set_ylim(lim_lo_p, lim_hi_p)
        ax.set_xlabel("true value")
        ax.set_ylabel("predicted value  (mean +/- 95% CI)")
        ax.set_title(ti)
        ax.grid(True, which="both", alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=10)
    fig.suptitle(
        "Virtual sensor: recovery of Herschel-Bulkley parameters on 1000 unseen test samples",
        y=1.02, fontsize=13,
    )
    fig.tight_layout()
    parity_path = os.path.join(out_dir, "inverse_network_parity.png")
    fig.savefig(parity_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[{time.time()-t0:5.1f}s] Saved parity plot   -> {parity_path}")

    # ---------------- Plot 2: Calibration ----------------
    y_test_norm = (y_test_raw - y_mu) / y_std
    z_resid = (mu_n - y_test_norm) / sigma_n

    levels = np.array([0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99])
    z_scores = np.array([0.6745, 0.8416, 1.0364, 1.2816, 1.6449, 1.96, 2.5758])

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    colors = ["tab:blue", "tab:orange", "tab:green"]
    labels_math = [r"$\tau_y$", r"$K$", r"$n$"]
    for i, (nm, c) in enumerate(zip(labels_math, colors)):
        emp = np.array([(np.abs(z_resid[:, i]) <= z).mean() for z in z_scores])
        ax.plot(levels, emp, marker="o", ms=8, lw=2, label=nm, color=c)
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.7, label="perfect calibration")
    ax.set_xlim(0.4, 1.02)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("nominal credible-interval coverage")
    ax.set_ylabel("empirical coverage on test set")
    ax.set_title(
        "Calibration of predictive uncertainty\n"
        "(line on diagonal = sensor reports its own uncertainty honestly)"
    )
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, alpha=0.3)
    cal_path = os.path.join(out_dir, "inverse_network_calibration.png")
    fig.tight_layout()
    fig.savefig(cal_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{time.time()-t0:5.1f}s] Saved calibration plot -> {cal_path}")

    # ---------------- Plot 3: Training loss (diagnostic) ----------------
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(losses, lw=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training NLL")
    ax.set_title("Training loss curve")
    ax.grid(True, alpha=0.3)
    loss_path = os.path.join(out_dir, "inverse_network_loss.png")
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{time.time()-t0:5.1f}s] Saved loss plot        -> {loss_path}")

    print(f"\n[{time.time()-t0:5.1f}s] Done.")


if __name__ == "__main__":
    main()
