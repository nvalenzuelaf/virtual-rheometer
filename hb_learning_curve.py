"""
hb_learning_curve.py
--------------------
Empirically check the remaining margin of the inverse network by
training at several dataset sizes and measuring the median relative
error on a fixed test set.  Tells us where we are relative to the
measurement-noise floor and how much improvement we can still buy
with more simulated data.
"""

import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hb_pipe_solver import PipeGeometry, generate_q_sweep_dataset
from hb_inverse_network import (
    Adam,
    HeteroMLP,
    feature_space_to_theta,
    hetero_nll_grad,
    theta_to_feature_space,
)


GEOM = PipeGeometry(D=0.6, L=2.0)  # Mining-scale pipeline (JVM review)
Q_SWEEP = np.logspace(-3.0, -1.0, 8)
NOISE = 0.02  # 2% relative noise on dp

# Fixed test set so all sizes are scored on the same problem
TEST = generate_q_sweep_dataset(
    1000, GEOM, q_sweep=Q_SWEEP, noise_dp_rel=NOISE,
    rng=np.random.default_rng(99), n_range=(1.0,1.0),
)
X_TEST_RAW = np.log(TEST["dp"])
TEST_TRUE = TEST["theta"]


def train_and_eval(n_train: int, n_epochs: int = 150, batch_size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(1234 + n_train)
    train = generate_q_sweep_dataset(
        n_train, GEOM, q_sweep=Q_SWEEP, noise_dp_rel=NOISE, rng=rng, n_range=(1.0,1.0),
    )
    X_train_raw = np.log(train["dp"])
    y_train_raw = theta_to_feature_space(train["theta"])

    X_mu, X_std = X_train_raw.mean(axis=0), X_train_raw.std(axis=0) + 1e-8
    y_mu, y_std = y_train_raw.mean(axis=0), y_train_raw.std(axis=0) + 1e-8
    X_train = (X_train_raw - X_mu) / X_std
    X_test = (X_TEST_RAW - X_mu) / X_std
    y_train = (y_train_raw - y_mu) / y_std

    net = HeteroMLP(X_train.shape[1], [64, 64], 6, seed=42)
    opt = Adam(net.layers, lr=1e-3)
    rng_tr = np.random.default_rng(7)
    for _ in range(n_epochs):
        perm = rng_tr.permutation(n_train)
        for start in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[start:start + batch_size]
            out = net.forward(X_train[idx])
            grads = net.backward(hetero_nll_grad(out, y_train[idx]))
            opt.step(net.layers, grads)

    out_test = net.forward(X_test)
    mu_log = out_test[:, :3] * y_std + y_mu
    pred_mean = feature_space_to_theta(mu_log)
    rel = np.median(
        np.abs(pred_mean - TEST_TRUE) / np.maximum(TEST_TRUE, 1e-9), axis=0
    )
    return rel  # (3,)


def main() -> None:
    sizes = [1000, 2000, 5000, 10000, 20000]
    errs = {"tau_y": [], "K": [], "n": []}
    t0 = time.time()
    for s in sizes:
        t = time.time()
        re = train_and_eval(s,n_epochs=50,batch_size=128)
        errs["tau_y"].append(re[0])
        errs["K"].append(re[1])
        errs["n"].append(re[2])
        print(
            f"N={s:6d}:  tau_y={re[0]*100:5.2f}%   K={re[1]*100:5.2f}%   "
            f"n={re[2]*100:5.2f}%   ({time.time()-t:4.1f}s)"
        )
    print(f"total runtime: {time.time()-t0:.1f}s")

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    spec = [
        ("tau_y", "tab:blue",   r"$\tau_y$  (yield stress)"),
        ("K",     "tab:orange", r"$K$  (consistency)"),
        ("n",     "tab:green",  r"$n$  (flow index)"),
    ]
    for nm, c, lab in spec:
        ax.plot(
            sizes, np.array(errs[nm]) * 100,
            marker="o", ms=10, lw=2, label=lab, color=c,
        )
    # Reference: 2% measurement-noise floor
    ax.axhline(NOISE * 100, color="gray", linestyle=":", lw=1.5,
               label=f"measurement-noise floor ({NOISE*100:.0f}%)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training set size  (number of simulated $(\\theta, \\Delta P\\!\\!-\\!\\!\\mathrm{sweep})$ pairs)")
    ax.set_ylabel("median relative error on 1000 unseen test samples  [%]")
    ax.set_title("Learning curve: remaining margin of the virtual sensor\n"
                 "(fixed 2% noise on $\\Delta P$, fixed 8-point $Q$-sweep, same network architecture)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    out_path = os.path.join(HERE, "inverse_network_learning_curve.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
