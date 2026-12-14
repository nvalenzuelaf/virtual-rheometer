# Virtual Rheometer

Virtual Rheometer estimates slurry rheology from the pressure drop measured at a series of flow rates. A pipe-flow solver generates synthetic measurements, and a neural network learns to recover the fluid parameters and estimate their uncertainty.

The solver assumes steady, fully developed laminar flow in a horizontal circular pipe. It supports the Herschel–Bulkley model. The main experiment (V3) uses its Bingham case, with flow index `n = 1`, to estimate **yield stress** (Pa) and **plastic viscosity** (Pa·s).

[View the V3 results](#v3-results) · [Explore the other experiments](#other-experiments)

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

## V3 results

On 1,500 simulated test cases, the dual-diameter sensor reduced the median absolute relative error for **plastic viscosity from 13.68% to 10.67%**. Yield stress error rose slightly, from 0.57% to 0.62%. The dual setup also used twice as many pressure readings. The [Herschel–Bulkley comparison](#other-experiments) holds the reading count fixed.

![Median relative errors for yield stress and plastic viscosity with one and two pipe diameters](figures/v3_sensor_design_comparison.png)

The dashed lines show perfect agreement. Yield stress predictions cluster close to the line, while plastic viscosity predictions show more scatter. The 95% intervals covered 99.8% of simulated yield stresses and 97.7% of simulated plastic viscosities.

![Dual-diameter predictions and 95% intervals plotted against simulated Bingham parameters](figures/v3_parity_dual.png)

<details>
<summary>Paterson &amp; Cooke fits and the noise-free C1 comparison</summary>

The points in the first figure are digitized observations. The curves show the exponential fits for C1 and C2. V3 uses the C1 fit to generate samples.

![Yield stress and plastic viscosity versus solids concentration for C1 and C2](figures/pc_fit_overview.png)

The red points below show predictions from simulated pressure drops at 14 solids concentrations. The black curves show the C1 correlations used to generate those inputs.

![Predictions follow the C1 yield stress curve closely and slightly underestimate viscosity at most concentrations](figures/v3_validation_against_lab.png)

</details>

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

<details>
<summary>Pressure–flow curves and velocity profiles</summary>

The pressure drop needed to start flow increases with yield stress. The flat center of each velocity profile marks the unyielded plug.

![Flow rate versus pressure drop for four simulated slurries in a 600 mm pipe](figures/hb_q_vs_dp.png)

![Axial velocity profiles showing the central plug at a pressure drop of 10 kPa](figures/hb_velocity_profiles.png)

The demo extrapolates the laminar model to extreme flow rates. The large velocities illustrate the equations and lie outside realistic operating conditions.

</details>

## Other experiments

These scripts generate their own data and run independently of V3.

| Command | Experiment |
| --- | --- |
| `python hb_inverse_network.py` | Estimate Herschel–Bulkley yield stress, consistency and flow index from one pipe. Plot predictions, interval calibration and training loss. |
| `python hb_dual_diameter.py` | Compare 8 or 16 readings in one pipe with 8 readings in each of two pipes. Compare the two 16-reading designs to isolate the effect of a second diameter. |
| `python hb_learning_curve.py` | Vary the training set from 1,000 to 20,000 samples with a fixed test set and `n = 1`. |

<details>
<summary>Sensor design with the same number of pressure readings</summary>

Compare designs B and C. With 16 readings in each design, splitting the measurements across two diameters reduced the median relative error for the flow index from 18.5% to 9.0% and for consistency from 31.1% to 22.9%.

![Herschel–Bulkley parameter errors for single-pipe designs with 8 or 16 readings and a dual-pipe design with 16 readings](figures/dual_diameter_comparison.png)

</details>

<details>
<summary>Single-pipe predictions, uncertainty calibration and training loss</summary>

On 1,000 held-out samples, the median relative errors were 2.14% for yield stress, 35.43% for consistency and 20.45% for the flow index.

![Predicted versus simulated yield stress, consistency and flow index with 95% intervals](figures/inverse_network_parity.png)

The calibration plot compares the requested interval coverage with the fraction of test values inside each interval. At 95% nominal coverage, the observed values ranged from 94.2% to 95.8%.

![Coverage curves for the three parameters against the ideal calibration diagonal](figures/inverse_network_calibration.png)

Training loss dropped fastest during the first 50 epochs.

![Negative log-likelihood over 400 training epochs](figures/inverse_network_loss.png)

</details>

<details>
<summary>How training set size affects accuracy</summary>

Increasing the training set from 1,000 to 20,000 samples lowered the median relative error for consistency from 35.48% to 8.63%. The near-zero error for the flow index reflects the fixed value of `n = 1` throughout this experiment.

![Median relative error by training set size for a fixed Bingham test set](figures/inverse_network_learning_curve.png)

</details>
