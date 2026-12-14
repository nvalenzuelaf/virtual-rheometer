# Virtual Rheometer

Virtual Rheometer estimates slurry rheology from the pressure drop measured at a series of flow rates. A pipe-flow solver generates synthetic measurements, and a neural network learns to recover the fluid parameters and estimate their uncertainty.

The solver assumes steady, fully developed laminar flow in a horizontal circular pipe. It supports the Herschel–Bulkley model. The main experiment (V3) uses its Bingham case, with flow index `n = 1`, to estimate **yield stress** (Pa) and **plastic viscosity** (Pa·s).

## Quick start

The scripts use Python, NumPy and Matplotlib. The following commands work on macOS and Linux.

```bash
git clone https://github.com/nvalenzuelaf/virtual-rheometer.git
cd virtual-rheometer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
```

Run the two V3 scripts in order from the repository root.

```bash
python paterson_cooke_fit.py
python hb_v3_main.py
```

[paterson_cooke_fit.py](paterson_cooke_fit.py) fits exponential curves to the digitized Paterson & Cooke data included in the script. It writes `pc_fit_overview.png` and **`pc_fits.npz`**, which [hb_v3_main.py](hb_v3_main.py) reads at startup. You can reuse the coefficients on subsequent runs.

## How the V3 experiment works

The simulator samples solids concentrations from 55% to 68% by mass and uses the combined C1 correlations to generate 8,000 training samples and 1,500 test samples. It adds 2% relative Gaussian noise to the simulated pressure drops.

Both networks receive the solids mass fraction (`phi_v`) and the log pressure drops at eight flow rates per pipe, ranging from 0.001 to 0.1 m³/s. Each measurement section is 2 m long.

| Configuration | Pipe diameter | Pressure readings per sample |
| --- | --- | ---: |
| Single pipe | 600 mm | 8 |
| Dual diameter | 300 mm and 600 mm | 16 |

The script prints the median absolute relative error for each parameter and the fraction of test values inside the predicted 95% intervals. It saves the following files alongside the scripts.

| Output | Contents |
| --- | --- |
| `v3_sensor_design_comparison.png` | Errors for the two pipe configurations |
| `v3_parity_dual.png` | Dual-diameter predictions versus simulated values |
| `v3_validation_against_lab.png` | Predictions on noise-free inputs generated from the fitted C1 curves |
| `v3_results_summary.npz` | Errors, interval coverage, geometry and fit coefficients |

**Scope of the results.** Both training and testing use simulated pressure drops. The C1 curves also supply the reference values in the lab comparison plot. Independent measurements would be needed to assess performance in a plant.

## Try the pipe solver

Run `python hb_pipe_solver.py` to check the Newtonian, Bingham and power-law limits and the pressure–flow round trip. Look for `ALL TESTS PASSED` in the terminal. The demo writes two plots and a 500-sample dataset to `sessions/`.

You can also compute the pressure drop for a given flow rate and recover the flow rate from that pressure drop.

```python
from hb_pipe_solver import HBParams, PipeGeometry, dp_from_q, q_from_dp

pipe = PipeGeometry(D=0.6, L=2.0)  # metres
fluid = HBParams(tau_y=50.0, K=0.05, n=1.0)  # Bingham fluid
dp = dp_from_q(fluid, 0.01, pipe)  # flow rate in m³/s
print(f"Pressure drop: {dp:.2f} Pa")  # 677.04 Pa
print(f"Recovered flow rate: {q_from_dp(fluid, dp, pipe):.4f} m³/s")  # 0.0100 m³/s
```

## Other experiments

These scripts generate their own data and run independently of V3.

| Command | Experiment |
| --- | --- |
| `python hb_inverse_network.py` | Estimate Herschel–Bulkley yield stress, consistency and flow index from one pipe. Plot predictions, interval calibration and training loss. |
| `python hb_dual_diameter.py` | Compare 8 or 16 readings in one pipe with 8 readings in each of two pipes. Compare the two 16-reading designs to isolate the effect of a second diameter. |
| `python hb_learning_curve.py` | Vary the training set from 1,000 to 20,000 samples with a fixed test set and `n = 1`. |
