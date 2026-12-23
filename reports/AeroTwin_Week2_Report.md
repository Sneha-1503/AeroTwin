# AeroTwin - Week 2 Review and Documentation

**Review date: 22 December 2026**

## 1. Review outcome and scope

**AeroTwin | Week 2 | 22 December 2026**

This report reviews the actual training, numerical audit and dashboard export supplied in `week2_review_files.zip`. The implemented problem is transient heat conduction on a synthetic unit cube. Numerical results below refer to the selected 3,000-step checkpoint. [D1-D3]

> **Review outcome:** The synthetic-cube PINN workflow is implemented and numerically evaluated, with documented accuracy limitations. The artifact chain and exported-slice calculations are consistent. No engineering acceptance threshold was supplied.

| Key result | Value | Evidence |
| --- | --- | --- |
| Original test RMSE | 0.715 °C on 500 points | Reported in D2 |
| Uniform PDE residual RMS | 0.0230 on 2,000 points | Reported in D2 |
| Initial-condition RMSE | 2.948 °C on 600 points | Reported in D2 |
| Dashboard slice RMSE | 1.705 °C on 4,225 points | Recomputed from D3 |
| Predictions below 300 °C | 197 / 4,225 (4.663%) | Recomputed from D3 |

### Week 2 deliverables

| Workstream | Evidence and status |
| --- | --- |
| Physics setup and derivatives | Heat-equation definition and derivative controls are recorded. The audit reports its code controls as PASS. |
| Collocation and constraints | 4,000 interior, 600 boundary and 600 initial points are recorded, with 150 supervised synthetic observations. |
| PINN training | Adam training finished at 3,000 steps; the minimum-validation-RMSE checkpoint was selected. |
| Numerical audit | Independent sample groups were evaluated by the audit script. Nonzero PDE and condition errors remain. |
| Rendering | The supplied screenshot shows a rendered cube slice and numerical readouts. Interactive behavior is not independently tested here. |
| Day 7 documentation | This report, editable Markdown, numerical review files and figures are prepared from the supplied evidence. |

The original turbine-blade CAD overlay, calibrated material physics, thermal stress, Navier-Stokes coupling, inverse discovery, GPU scaling and measured CFD speed comparisons have not been demonstrated by these artifacts. The current completion statement applies to the synthetic-cube prototype.

## 2. Mathematics and training method

### Problem definition

Space is (x, y, z) in [0, 1]³. Raw time t is in [0, 10]. These are normalized simulation coordinates; the project does not assign metres or seconds. The synthetic temperature scale is expressed in °C. Thermal diffusivity alpha is fixed at 0.05. [D1, D2]

```text
u = (T - 300) / 100
u_t = alpha (u_xx + u_yy + u_zz),   alpha = 0.05
u = 0 on all six cube faces
u(x,y,z,0) = sin(pi x) sin(pi y) sin(pi z)
```

### Analytical reference

```text
u_ref = exp(-3 pi² alpha t) sin(pi x) sin(pi y) sin(pi z)
T_ref = 300 + 100 u_ref
```

Differentiation gives (u_ref)_t = -3 pi² alpha u_ref and the spatial Laplacian = -3 pi² u_ref. Their PDE residual is zero. On a cube face one sine factor is zero; at t = 0 the exponential is one. Thus the analytical reference satisfies the PDE, boundary and initial conditions. Since the sine factors and exponential are nonnegative here, its temperatures remain in [300, 400] °C. This calculation proves the reference solution, not the learned network.

### Physics-informed loss

```text
L = L_PDE + L_boundary + L_initial + L_data
r_theta = (u_theta)_t - 0.05 [(u_theta)_xx + (u_theta)_yy + (u_theta)_zz]
```

Each term is a mean-squared error: the PDE term measures r_theta at interior points; the other terms compare normalized u against boundary, initial or synthetic observation targets. All four loss weights are 1.0. DeepXDE supports this geometry/PDE/constraint workflow; PyTorch automatic differentiation supplies the derivatives. [D1, R1, R2]

| Training item | Recorded setting |
| --- | --- |
| Network | 4 → 64 → 64 → 64 → 1; tanh activation |
| Inputs / output | Raw (x, y, z, t) / normalized temperature u |
| Input transform | t/10 inside the differentiable graph; PDE derivatives use raw t |
| Optimizer / schedule | Adam; initial learning rate 0.001, halved every 1,000 steps |
| Selection / stopping | Validation RMSE every 100 steps; best step 3,000; no early stop |
| Run / runtime | Seed 42; CPU float32; recorded training time 221.34 s (3 min 41 s) |

Because time scaling occurs inside the graph, automatic differentiation includes its chain rule. The raw-time PDE coefficient remains 0.05. The single training duration is not an inference benchmark or a CFD speed-up measurement.

## 3. Evaluation results

The source dataset contains 5,000 synthetic rows: 4,000 train, 500 validation and 500 test. Training selects only 150 supervised observations from the train split, alongside 4,000 separate interior collocation points and 600 points each for boundary and initial conditions. The combined 5,350 inputs are not real sensor readings. [D1, D2]

### Temperature accuracy

| Sample group | N | MAE °C | RMSE °C | Max error °C |
| --- | --- | --- | --- | --- |
| Selection validation | 500 | 0.500 | 0.815 | 5.924 |
| Original test | 500 | 0.448 | 0.715 | 5.789 |
| Reserved uniform | 2000 | 0.470 | 0.757 | 8.538 |
| Fresh early time | 1000 | 0.903 | 1.359 | 8.634 |
| Fresh initial | 600 | 2.229 | 2.948 | 11.170 |
| Fresh boundary | 600 | 0.813 | 1.298 | 8.207 |

These values are recorded in D1/D2. The three-file upload does not contain their raw per-point arrays, so these group metrics were not independently recalculated in this review. Validation was used for checkpoint selection. The separate dashboard arrays are recalculated on pages 4-5.

The overall test error is lower than the initial-condition and early-time errors. Only **7 of 500 test points** have reference temperature at least 330 °C; their RMSE is **2.757 °C**. The early-time test subgroup has **88 points** and RMSE **1.398 °C**. These counts limit what the overall test result says about the hot and early transient regimes. [D2]

### Heat-equation residual

| Residual group | N | RMS | 95th abs. pct. | Max abs. |
| --- | --- | --- | --- | --- |
| Reserved uniform | 2,000 | 0.0230 | 0.0378 | 0.2761 |
| Early time, t in [0,2] | 1,000 | 0.0491 | 0.1064 | 0.4739 |

Residual units are normalized u per normalized simulation time. A value of 0.0230 is neither a temperature error in °C nor a 2.3% error. Early-time residual RMS is **2.133 times** the uniform residual RMS. The worst sampled residuals occur at raw t approximately 0.03785 and 0.02622. [D2]

### Boundary faces: 100 audit points per face

| Metric | x=0 | x=1 | y=0 | y=1 | z=0 | z=1 |
| --- | --- | --- | --- | --- | --- | --- |
| RMSE °C | 1.218 | 1.381 | 1.263 | 1.431 | 1.265 | 1.218 |
| Max. error °C | 3.715 | 7.719 | 6.313 | 8.207 | 6.881 | 6.921 |

The audit reports float64 derivative controls passing at tolerance 1e-10; the analytical control residual is approximately 2.22e-16. These are checks of derivative code. They do not set an engineering threshold for the learned model. Finite sampled residuals cannot establish global PDE satisfaction. [D2]

## 4. Dashboard slice: independent review

The dashboard contains a 65 × 65 XY grid at z = 0.5 and raw t = 0.5. Every exported reference value was compared with an independently evaluated analytical formula; the largest difference was **5.68 × 10⁻¹⁴ °C**. Every stored absolute error and aggregate slice statistic matched the independent recalculation. [D3, A1]

![Figure 1. Prediction, exact reference, absolute error and location of low predictions. Both temperature panels use a shared 300-350 °C scale for detail; the dashboard uses 300-400 °C. Purple in panel A marks values below 300 °C. The cyan cross marks the largest absolute error. No numeric predictions are clipped. [D3, A1]](figures/slice_diagnostics.png)

Figure 1. Prediction, exact reference, absolute error and location of low predictions. Both temperature panels use a shared 300-350 °C scale for detail; the dashboard uses 300-400 °C. Purple in panel A marks values below 300 °C. The cyan cross marks the largest absolute error. No numeric predictions are clipped. [D3, A1]

| Slice metric | Independently recomputed value |
| --- | --- |
| MAE / RMSE | 1.188757 / 1.705369 °C |
| Largest absolute error | 7.867346 °C |
| Prediction minimum / maximum | 293.661571 / 347.902992 °C |
| Below 300 °C / above 400 °C | 197 / 0 points |

The fixed slice is different from the 500-row original test set, so its RMSE need not equal 0.714945 °C. Day 5 also plotted a separate 81 × 81 grid; its sampled maximum and error are not the same metrics as the 65 × 65 dashboard grid.

## 5. Where the prediction errors occur

> **197 predictions fall below the analytical lower bound of 300 °C.** Of these, 99 are actual XY-perimeter points and 98 are interior points near an edge. Together they are 4.663% of the 4,225 exported samples. [A1]

| Slice region | All points | Below 300 °C | RMSE °C |
| --- | --- | --- | --- |
| XY perimeter | 256 | 99 | 3.438 |
| Interior | 3,969 | 98 | 1.528 |
| Whole slice | 4,225 | 197 | 1.705 |

![Figure 2. Error by distance from the nearest x/y boundary. Below-300 counts are 99 at the perimeter, then 76, 16, 5 and 1 across the next four grid rings. All 197 lie within 0.0625 normalized units of an x/y edge. [A1]](figures/boundary_error_profile.png)

Figure 2. Error by distance from the nearest x/y boundary. Below-300 counts are 99 at the perimeter, then 76, 16, 5 and 1 across the next four grid rings. All 197 lie within 0.0625 normalized units of an x/y edge. [A1]

| Sample (x, y, z, t) | Prediction °C | Reference °C | Abs. error °C |
| --- | --- | --- | --- |
| Coldest: (1, 1, 0.5, 0.5) | 293.661571 | 300.000000 | 6.338429 |
| Worst error: (1, 0.53125, 0.5, 0.5) | 307.867346 | 300.000000 | 7.867346 |
| Centre: (0.5, 0.5, 0.5, 0.5) | 347.767720 | 347.700880 | 0.066839 |

The largest error is an **overprediction at a 300 °C boundary**, not the coldest sample. Both positive and negative boundary errors must therefore be monitored. Good agreement at the centre does not describe the whole slice. [A1]

The exported values already contain these errors, and their arithmetic is correct. This locates the issue in the exported predicted field, rather than in the displayed error calculation. The weights were not supplied, so fresh checkpoint inference was not performed. Keep raw predictions visible; clipping them to 300 °C would hide the undershoot without establishing physics compliance.

## 6. Evidence checks and rendering review

### What this review independently verified

| Check | Finding |
| --- | --- |
| Training report → audit | Actual training JSON byte hash equals the training-report hash recorded in the audit. |
| Audit → dashboard export | Actual audit JSON byte hash equals the audit-report hash recorded in the export. |
| Checkpoint references | All recorded checkpoint identifiers and the selected 3,000 step agree; checkpoint bytes were not supplied. |
| Observation / validation / test IDs | 150 / 500 / 500 unique, in-range row IDs are pairwise disjoint. Source CSV membership was not rechecked. |
| Dashboard metrics | Test, initial, boundary and PDE cards match the audit values. Slice errors and summaries reproduce. |

The seven recorded source-file hashes also agree between training and audit reports. These are record-consistency checks, not a full independent rerun or proof of historical non-use of evaluation data. See analysis/provenance_review.json. [A2]

![Figure 3. User-supplied Day 6 browser screenshot. It shows the rendered cube slice, colour legend, nearest-sample inspector and separate slice metrics. It provides visual evidence of rendering. [D4]](evidence/dashboard_slice.webp)

Figure 3. User-supplied Day 6 browser screenshot. It shows the rendered cube slice, colour legend, nearest-sample inspector and separate slice metrics. It provides visual evidence of rendering. [D4]

### Remaining manual interaction check

On the running dashboard, switch Prediction / Reference / Absolute error, orbit and zoom, click a sample, then use Reset view and Reload snapshot. Check that the centre indices 32 / 32 give 347.768 °C predicted, 347.701 °C reference and 0.067 °C error. These actions are not demonstrated by a static screenshot.

The inspector reads the nearest exported grid sample. The current view is a fixed-time snapshot; it is not live training or a continuous-time playback. The image demonstrates a cube slice, not a validated turbine-blade temperature overlay.

## 7. Completion and next steps

### Submission wording

> AeroTwin Week 2 implemented a physics-informed neural network for a synthetic transient heat-conduction problem on a unit cube. The selected 3,000-step model achieved a recorded original-test RMSE of 0.715 °C and a sampled normalized PDE residual RMS of 0.0230. The dashboard export was independently checked. Initial-condition errors, boundary errors and below-range predictions remain; these are documented as limitations of the current prototype.

### Priorities for the next improvement experiment

**1. Preserve this baseline.** Keep the selected checkpoint and the current reports under their existing run identity. Use separate output folders for subsequent experiments so before/after comparisons remain traceable.

**2. Evaluate the difficult regions during development.** Define a separate development-validation suite covering t near zero, initial conditions, each boundary face and hotter reference values. Track these metrics alongside the overall validation error.

**3. Compare controlled changes.** Test stronger initial/boundary loss weights, additional early-time and condition training samples, and a longer optimization budget if validation warrants it. These are hypotheses suggested by the observed errors; improvement is not guaranteed.

**4. Consider exact condition enforcement.** A differentiable output transform can impose the chosen cube boundary and initial conditions by construction; DeepXDE documents this approach. It does not automatically enforce the heat equation or remove every interior undershoot. Recheck derivatives, normalization and checkpoint-loading behavior if the model definition changes. [R3]

**5. Separate development from final evaluation.** These test and audit results have now been examined. If they guide tuning, treat them as development evidence for the improved model. Reserve a fresh final evaluation suite and run it after the model-selection procedure is fixed; retain the original scores as the baseline.

### What remains outside the demonstrated Week 2 scope

No learned thermal parameter is reported: alpha is fixed. For Week 3, inverse discovery should first estimate a clearly defined diffusion coefficient from synthetic observations. A physical conductivity claim additionally requires material density, heat capacity and a documented mapping from the normalized space/time scales. Time playback requires multiple exported times or a suitable inference service.

The evidence does not establish a globally exact neural solution, engineering acceptance, real-blade geometry accuracy, stress prediction, production readiness or a measured speed-up over CFD. Mentor acceptance should use explicit tolerances for temperature, conditions and residuals appropriate to the intended problem.

### Day 7 hand-in

Include this report, its editable Markdown, the three source JSONs, the recomputed diagnostic files and the two figures. Complete the short manual UI check on page 6. The package README contains the local extraction and viewing commands.

## 8. Evidence and reproducibility

### Project evidence included in the package

**[D1]** `input/training_metrics.json` - actual selected-run training configuration, validation metrics and source records. **[D2]** `input/audit_metrics.json` - recorded numerical audit and test results. **[D3]** `input/thermal_slice.json` - complete exported grid and prediction/reference/error arrays. **[D4]** `evidence/dashboard_overview.webp` and `evidence/dashboard_slice.webp` - user-supplied browser screenshots.

**[A1]** `analysis/slice_review.json`, `analysis/under_temperature_points.csv` and the two figures - independently derived from D3. **[A2]** `analysis/provenance_review.json` - independent consistency review of the three JSON artifacts. `analysis/derive_slice_review.py` reproduces the slice analysis with NumPy and Matplotlib.

### Input byte hashes (SHA256)

**thermal_slice.json**

```text
ab5940722b4cf0c9b97c48a3d0ee29d8a44f772f7cff7e0dd902ac55660cfeff
```

**training_metrics.json**

```text
ad393448445bd56612bf45e27c22988d9a9492366bfd76d3c47f6e92f157269d
```

**audit_metrics.json**

```text
7353ae211f4578e74122a8f2b55c70836aae439c25994c28653ba0c385bc06b4
```

The common recorded checkpoint identifier is shown below. The model file was not included, so this review did not hash its bytes or reproduce its predictions/derivatives.

```text
a2ec3ef65576b960f213f2d845b78ce06bb08ed10bccf79baa23d8fb579b7fc8
```

### Primary method references

**[R1] DeepXDE: Heat equation.** Geometry, PDE residual and initial/boundary constraints for a PINN heat example.
https://deepxde.readthedocs.io/en/stable/demos/pinn_forward/heat.html

**[R2] PyTorch 2.8: torch.autograd.grad.** Gradient computation and graph construction for higher-order derivatives.
https://docs.pytorch.org/docs/2.8/generated/torch.autograd.grad.html

**[R3] DeepXDE: Diffusion equation with hard initial and boundary conditions.** Output transforms that enforce selected conditions.
https://deepxde.readthedocs.io/en/stable/demos/pinn_forward/diffusion.1d.exactBC.html

References accessed 22 December 2026. The 3D analytical solution and all numerical review findings in this report are derived from the project definition and uploaded evidence; R1 is a 1D method example, not the source of the user's 3D data.

Recorded runtime environment: Python 3.13.7, PyTorch 2.8.0+cpu, DeepXDE 1.15.1, NumPy 2.3.3, Windows; model float32 and derivative controls float64. Audit statistics and controls are reported, whereas artifact hashes, row-ID consistency and slice arithmetic are independently checked. No engineering pass/fail threshold was invented.
