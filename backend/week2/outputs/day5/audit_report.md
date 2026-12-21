# AeroTwin - Week 2 / Day 5 frozen-checkpoint audit

Run UTC: 2026-12-21T13:34:03.553438+00:00

**Audit execution finished. This is not a physics-compliance certificate.** No engineering acceptance thresholds were supplied, so model quality has no invented pass/fail label.

## Model and method

The checkpoint selected on Day 4 at validation step **3000** was reconstructed on CPU in float32. Its weights were loaded strictly, frozen, and evaluated without training, an optimizer, prediction clipping, or checkpoint selection. Raw coordinates enter the network; t/10 is computed inside its derivative graph.

The problem is a synthetic unit cube, with x,y,z in [0,1], raw t in [0,10], u=(T-300)/100, and alpha=0.05. Coordinates and time use normalized simulation units, not calibrated SI units.

The independent autograd evaluator computes r = u_t - 0.05*(u_xx+u_yy+u_zz). Residual units are normalized u per simulation time. The equivalent temperature residual is 100*r. Residual size, temperature accuracy, initial conditions, and boundary conditions describe different properties.

## Numerical code controls

**PASS (code controls only).** Float64 analytical-field residual maximum: 2.22045e-16. The deliberately wrong diffusivity beta=0.10 recovered the positive residual 3*pi^2*(beta-0.05)*u, including its magnitude. The raw-time derivative of t/10 was 0.1. Constant and linear fields also passed. The absolute 1e-10 tolerance applies only to these code checks.

## Temperature errors

Test errors use the actual temperature column of all 500 original split=test rows. Other reference temperatures use the known analytical solution. No test rows were resampled or redistributed.

| Group | Count | MAE (C) | RMSE (C) | Max absolute error (C) | Relative L2 of u |
|---|---:|---:|---:|---:|---:|
| Original test split | 500 | 0.44812 | 0.714945 | 5.78937 | 0.111152 |
| Reserved uniform audit | 2000 | 0.469753 | 0.756858 | 8.53821 | 0.112456 |
| Fresh early-time audit | 1000 | 0.902508 | 1.35881 | 8.63354 | 0.0902628 |
| Fresh initial condition | 600 | 2.22915 | 2.94825 | 11.17 | 0.0825679 |
| Fresh boundary condition | 600 | 0.813169 | 1.29839 | 8.20685 | undefined (zero reference norm or empty group) |

Relative L2 is ||u_pred-u_true||_2 / ||u_true||_2; it is undefined when the reference norm is zero. Using u removes the 300 C baseline that can make a relative temperature error look artificially small.

### Test subgroups

| Subgroup | Count | MAE (C) | RMSE (C) | Max absolute error (C) |
|---|---:|---:|---:|---:|
| Actual target >=330 C | 7 | 1.90682 | 2.75735 | 5.78937 |
| Raw t<=2 | 88 | 0.911249 | 1.39771 | 5.78937 |

Subgroups can overlap. Late-time targets approach 300 C, so inspect these subgroup counts and errors alongside the all-test averages. Corresponding subgroup metrics for all scored groups are in audit_metrics.json.

## Physics residuals

The 2,000 original reserved points represent the Day 2 uniform space-time sample. The 1,000 fresh early-time points use a separate random stream and uniform raw time in [0,2]. They are reported separately; there is no pooled score that hides the sampling mixture.

| Group | Mean absolute | RMS | Median absolute | 95th percentile | 99th percentile | Maximum absolute |
|---|---:|---:|---:|---:|---:|---:|
| Reserved uniform | 0.0110505 | 0.0230355 | 0.00491558 | 0.0377878 | 0.102383 | 0.27607 |
| Fresh early-time | 0.0307327 | 0.0491426 | 0.0182147 | 0.10636 | 0.186481 | 0.473922 |

Worst reserved uniform coordinate: `{'x': 0.5151242766756102, 'y': 0.48267305148830897, 'z': 0.4821317661694554, 't': 0.03785020626282577}`; signed residual 0.27607.


Worst fresh early-time coordinate: `{'x': 0.3885069041024801, 'y': 0.447465027328899, 'z': 0.4814555512780231, 't': 0.026220053562215906}`; signed residual 0.473922.

## Fresh initial and boundary conditions

Initial conditions use 600 new spatial points at t=0. Boundary conditions use 100 new points on each of the six faces, with times uniform in [0,10]. These independent streams differ from the training samples.

| Face | Count | MAE (C) | RMSE (C) | Maximum absolute error (C) |
|---|---:|---:|---:|---:|
| x=0 | 100 | 0.937562 | 1.21764 | 3.71489 |
| x=1 | 100 | 0.856114 | 1.38072 | 7.71856 |
| y=0 | 100 | 0.816357 | 1.26294 | 6.31314 |
| y=1 | 100 | 0.767759 | 1.43087 | 8.20685 |
| z=0 | 100 | 0.754879 | 1.26521 | 6.88088 |
| z=1 | 100 | 0.746344 | 1.21768 | 6.92086 |

## Provenance and test consumption

Current dataset, three training CSVs, and Day 1/3/4 source hashes match the Day 4 report. The report and checkpoint agree on the selected step and saved validation metrics; the frozen model also reproduces those validation metrics within 0.0001 C for float32 numerical differences. Saved absolute source paths are recorded for context; the checks use current local paths.

All scored audit groups are unique in float32 and have zero exact-coordinate overlap with each other, all three training CSVs, selected observations, and every row in the original dataset. Original test rows have zero overlap with the training inputs and validation rows. These are local consistency facts; they cannot prove that no person or previous process used these points during model development.

Test history label: **first_recorded_test_evaluation**. Prior records for this dataset: 0; prior records for the same dataset and checkpoint: 0. This run appends a record to `C:\Aero twin\backend\week2\outputs\day5_evaluation_history.jsonl`. A first local record does not prove historical non-use. Reusing test results to choose models, tune settings, or decide when to stop converts the test set into development data. This script performs none of those selection steps.

## Limitations and interpretation

A small PDE residual alone does not establish a correct temperature field: even a constant field can satisfy the homogeneous PDE while violating the initial condition. Finite sampled residuals cannot prove global PDE satisfaction. Derivatives use float32, and numerical errors can affect very small values. The analytical targets and source observations are synthetic. This exercise does not validate turbine-blade geometry, real sensor data, a material diffusivity, or engineering fitness for service.

physics_audit.png shows separate residual distributions, residual versus time, test identity comparison, and test error versus time. temperature_slice.png shows z=0.5 at raw t=0.5. Its reference and prediction panels share a 300-400 C color scale; out-of-range predictions use extension colors and are never clipped. The slice is a visualization, separate from the scored random samples.

## Files

- audit_metrics.json: complete metrics, hashes, settings, controls, row IDs, and overlap counts.
- physics_audit.csv: every uniform/early audit coordinate, prediction, derivative, and residual.
- test_predictions.csv: original test row IDs, actual targets, predictions, and errors.
- condition_audit.csv: fresh initial/boundary points, face labels, references, and errors.
- physics_audit.png and temperature_slice.png: diagnostic plots.
- audit_report.md: this report.
