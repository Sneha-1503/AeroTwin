r"""AeroTwin Week 2 / Day 5: audit one frozen Day 4 PINN checkpoint.

Copy this file into C:\Aero twin\backend\week2 and run:
    python audit_pinn.py

This script evaluates the checkpoint already selected using validation on Day 4.
It does not create an optimizer, train, choose a checkpoint, or clip predictions.
The synthetic unit cube uses raw (x,y,z,t), t in [0,10], and u=(T-300)/100.
"""

import os
os.environ["DDE_BACKEND"] = "pytorch"  # Set this BEFORE importing DeepXDE.

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

try:
    import numpy as np
    import torch
    import deepxde as dde
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing package: {error.name}. Use the Python environment that ran Day 4."
    ) from error


COORDS = ["x", "y", "z", "t"]
ALPHA, T_END, OFFSET, SCALE = 0.05, 10.0, 300.0, 100.0
ARCHITECTURE = [4, 64, 64, 64, 1]
EPS = 1e-6
CONTROL_TOLERANCE = 1e-10  # Code checks only, NEVER a model-quality threshold.
VALIDATION_REPRODUCTION_ATOL_C = 1e-4  # Float32 batching can change last digits.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path, name):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read {name}: {path}\n{error}") from error
    require(isinstance(value, dict), f"{name} must contain a JSON object.")
    return value


def read_numeric_csv(path, columns, exact_columns=False):
    require(Path(path).is_file(), f"Required CSV is missing: {path}")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        require(len(set(header)) == len(header), f"Duplicate column names in {path.name}.")
        require(set(columns) <= set(header), f"{path.name} needs columns: {', '.join(columns)}")
        if exact_columns:
            require(set(header) == set(columns), f"{path.name} must retain its original six columns.")
        rows = list(reader)
    require(bool(rows), f"Empty CSV: {path}")
    require(all(None not in row for row in rows), f"Extra CSV fields in {path.name}.")
    numeric = [name for name in columns if name != "split"]
    try:
        values = np.asarray([[float(row[key]) for key in numeric] for row in rows], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric values in {path.name}.") from error
    require(np.isfinite(values).all(), f"Missing or non-finite values in {path.name}.")
    return values, rows


def coordinate_keys(points):
    """Compare the float32 coordinates actually consumed by the network."""
    return {tuple(row) for row in np.asarray(points, dtype=np.float32)}


def check_coordinates(points, name, interior=False, positive_time=False, time_end=T_END):
    require(points.ndim == 2 and points.shape[1] == 4, f"{name}: expected x,y,z,t.")
    require(np.isfinite(points).all(), f"{name}: non-finite coordinates.")
    # Check both source precision and the effective model input precision.
    for values in (points, points.astype(np.float32)):
        require(np.all((values[:, :3] >= 0) & (values[:, :3] <= 1)), f"{name}: outside the unit cube.")
        require(np.all((values[:, 3] >= 0) & (values[:, 3] <= time_end)),
                f"{name}: expected raw time in [0,{time_end:g}].")
        if interior:
            require(np.all((values[:, :3] > 0) & (values[:, :3] < 1)),
                    f"{name}: points must remain strictly inside the cube in float32.")
        if positive_time:
            require(np.all(values[:, 3] > 0), f"{name}: expected t>0.")
    require(len(coordinate_keys(points)) == len(points), f"{name}: duplicate float32 coordinates.")


def exact_u_numpy(points):
    """Independent analytical reference; no Day 1 residual helper is imported."""
    points = np.asarray(points, dtype=np.float64)
    return (np.prod(np.sin(np.pi * points[:, :3]), axis=1)
            * np.exp(-3.0 * np.pi ** 2 * ALPHA * points[:, 3]))


def exact_u_torch(points):
    return (torch.prod(torch.sin(torch.pi * points[:, :3]), dim=1, keepdim=True)
            * torch.exp(-3.0 * torch.pi ** 2 * ALPHA * points[:, 3:4]))


def inside_graph_transform(raw, time_scale):
    return torch.cat((raw[:, :3], raw[:, 3:4] / time_scale), dim=1)


def raw_derivatives(inputs, values, alpha=ALPHA):
    """Independent pointwise autograd residual, including constant/linear fields.

    Inputs must be raw coordinates with requires_grad=True. Summing outputs in
    autograd is valid here because this FNN evaluates each point independently.
    Network parameters can be frozen while coordinate derivatives stay enabled.
    """
    require(inputs.ndim == 2 and inputs.shape[1] == 4, "Derivative inputs must have shape (N,4).")
    require(inputs.requires_grad, "Coordinate gradients must be enabled for a residual.")
    require(values.shape == inputs[:, :1].shape, "Network output must have shape (N,1).")
    if values.requires_grad:
        first = torch.autograd.grad(values, inputs, torch.ones_like(values),
                                    create_graph=True, retain_graph=True, allow_unused=True)[0]
    else:
        first = None  # A true constant has no autograd graph and zero derivatives.
    if first is None:
        first = torch.zeros_like(inputs)
    seconds = []
    for axis in range(3):
        component = first[:, axis:axis + 1]
        if component.requires_grad:
            second = torch.autograd.grad(component, inputs, torch.ones_like(component),
                                         create_graph=False, retain_graph=True, allow_unused=True)[0]
        else:
            second = None  # A linear field has constant first derivatives.
        seconds.append(torch.zeros_like(values) if second is None else second[:, axis:axis + 1])
    laplacian = seconds[0] + seconds[1] + seconds[2]
    return {"u": values, "u_t": first[:, 3:4], "u_xx": seconds[0],
            "u_yy": seconds[1], "u_zz": seconds[2], "laplacian_u": laplacian,
            "residual": first[:, 3:4] - alpha * laplacian}


def evaluate_derivatives(field, points, batch_size=256, dtype=torch.float32, alpha=ALPHA):
    """Batch coordinate derivatives; never wrap this evaluation in no_grad()."""
    require(batch_size > 0 and len(points) > 0, "Derivative batches must be nonempty.")
    chunks = {}
    with torch.enable_grad():
        for start in range(0, len(points), batch_size):
            raw = torch.tensor(points[start:start + batch_size], dtype=dtype,
                               device="cpu", requires_grad=True)
            result = raw_derivatives(raw, field(raw), alpha)
            for key, value in result.items():
                require(bool(torch.isfinite(value).all()), f"Non-finite {key} during PDE evaluation.")
                chunks.setdefault(key, []).append(value.detach().cpu().numpy().reshape(-1).astype(np.float64))
    return {key: np.concatenate(values) for key, values in chunks.items()}


def predict_u(net, points, batch_size):
    predictions = []
    with torch.no_grad():
        for start in range(0, len(points), batch_size):
            raw = torch.tensor(points[start:start + batch_size], dtype=torch.float32, device="cpu")
            result = net(raw)
            require(result.shape == raw[:, :1].shape, "Unexpected prediction shape.")
            require(bool(torch.isfinite(result).all()), "Non-finite temperature prediction; audit stopped.")
            predictions.append(result.detach().cpu().numpy().reshape(-1).astype(np.float64))
    return np.concatenate(predictions)


def run_derivative_controls():
    points = np.asarray([[0.5, 0.5, 0.5, 0.05], [0.25, 0.35, 0.65, 0.2],
                         [0.4, 0.6, 0.7, 0.8], [0.1, 0.8, 0.3, 1.5]], dtype=np.float64)
    exact = evaluate_derivatives(exact_u_torch, points, dtype=torch.float64)
    correct_error = float(np.max(np.abs(exact["residual"])))
    beta = 0.10
    wrong = evaluate_derivatives(exact_u_torch, points, dtype=torch.float64, alpha=beta)
    expected_wrong = 3.0 * np.pi ** 2 * (beta - ALPHA) * exact_u_numpy(points)
    wrong_error = float(np.max(np.abs(wrong["residual"] - expected_wrong)))
    chain = evaluate_derivatives(lambda raw: inside_graph_transform(raw, T_END)[:, 3:4],
                                 points, dtype=torch.float64)
    chain_error = float(np.max(np.abs(chain["u_t"] - 0.1)))
    constant = evaluate_derivatives(lambda raw: torch.zeros((len(raw), 1), dtype=raw.dtype,
                                                           device=raw.device), points, dtype=torch.float64)
    linear = evaluate_derivatives(lambda raw: raw[:, :1] + 2 * raw[:, 1:2]
                                  - 3 * raw[:, 2:3] + 0.4 * raw[:, 3:4], points, dtype=torch.float64)
    constant_error = float(np.max(np.abs(constant["residual"])))
    linear_error = float(np.max(np.abs(linear["residual"] - 0.4)))
    require(correct_error <= CONTROL_TOLERANCE, "Analytical-field derivative control failed.")
    require(wrong_error <= CONTROL_TOLERANCE and np.all(wrong["residual"] > 0),
            "Wrong-diffusivity control did not recover the expected sign and magnitude.")
    require(chain_error <= CONTROL_TOLERANCE, "Raw-time t/10 chain-rule control failed.")
    require(constant_error <= CONTROL_TOLERANCE and linear_error <= CONTROL_TOLERANCE,
            "Constant/linear derivative control failed.")
    return {"status": "PASS", "dtype": "float64", "absolute_tolerance": CONTROL_TOLERANCE,
            "meaning": "Checks derivative code only; this is not a model-quality threshold.",
            "fixed_raw_coordinates": points.tolist(),
            "analytical_field_max_abs_residual": correct_error,
            "wrong_diffusivity": {"beta": beta, "formula": "3*pi^2*(beta-alpha)*u",
                                  "expected_residuals": expected_wrong.tolist(),
                                  "observed_residuals": wrong["residual"].tolist(),
                                  "max_abs_difference": wrong_error, "positive_sign_matches": True},
            "raw_time_chain_rule": {"expected_derivative": 0.1, "observed": chain["u_t"].tolist(),
                                    "max_abs_difference": chain_error},
            "constant_field_max_abs_residual": constant_error,
            "linear_field_expected_residual": 0.4, "linear_field_max_abs_difference": linear_error}


def basic_temperature_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if not len(actual):
        return {"count": 0, "mae_c": None, "rmse_c": None, "max_abs_error_c": None, "relative_l2_u": None}
    error = predicted - actual
    denominator = float(np.linalg.norm((actual - OFFSET) / SCALE))
    return {"count": int(len(actual)), "mae_c": float(np.mean(np.abs(error))),
            "rmse_c": float(np.sqrt(np.mean(error ** 2))), "max_abs_error_c": float(np.max(np.abs(error))),
            "relative_l2_u": float(np.linalg.norm(error / SCALE) / denominator) if denominator > 0 else None}


def temperature_metrics(actual, predicted, points):
    require(np.isfinite(actual).all() and np.isfinite(predicted).all(), "Non-finite temperature metrics input.")
    result = basic_temperature_metrics(actual, predicted)
    for name, mask in (("high_temperature", actual >= 330.0), ("early_time", points[:, 3] <= 2.0)):
        for key, value in basic_temperature_metrics(actual[mask], predicted[mask]).items():
            result[f"{name}_{key}"] = value
    return result


def residual_metrics(residuals, points):
    absolute = np.abs(residuals)
    worst = int(np.argmax(absolute))
    return {"count": int(len(residuals)), "mean_abs": float(np.mean(absolute)),
            "rms": float(np.sqrt(np.mean(residuals ** 2))), "median_abs": float(np.median(absolute)),
            "p95_abs": float(np.percentile(absolute, 95)), "p99_abs": float(np.percentile(absolute, 99)),
            "max_abs": float(absolute[worst]), "worst_coordinate": dict(zip(COORDS, points[worst].tolist())),
            "worst_sample_row_index": worst, "worst_signed_residual": float(residuals[worst]),
            "units": "normalized u per normalized simulation time",
            "temperature_residual_multiplier": SCALE}


def load_checkpoint_and_report(checkpoint_path):
    report_path = checkpoint_path.parent / "training_metrics.json"
    for path in (checkpoint_path, report_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required Day 4 file is missing: {path}\n"
                "Run python train_pinn.py in your week2 folder first, then run python audit_pinn.py.\n"
                "For an existing run elsewhere, pass --checkpoint with its pinn_model.pth path; "
                "keep its matching training_metrics.json beside it."
            )
    report = read_json(report_path, "Day 4 training report")
    try:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Cannot safely load the Day 4 checkpoint with weights_only=True: {error}") from error
    require(isinstance(saved, dict), "Checkpoint must contain a metadata dictionary and state dictionary.")
    expected = {"format": "aerotwin_pinn_v1", "architecture": ARCHITECTURE, "activation": "tanh",
                "input_order": COORDS, "input_time_scale": T_END,
                "temperature_offset": OFFSET, "temperature_scale": SCALE, "alpha": ALPHA}
    for key, value in expected.items():
        require(saved.get(key) == value, f"Checkpoint metadata mismatch for {key}: expected {value!r}.")
    require(report.get("status") == "TRAINING_FINISHED", "The Day 4 report does not record finished training.")
    require(report.get("audit_points_evaluated") is False and report.get("test_split_evaluated") is False,
            "Day 4 must explicitly record audit_points_evaluated=false and test_split_evaluated=false.")
    configuration = report.get("training_configuration", {})
    require(isinstance(configuration, dict), "Missing Day 4 training configuration.")
    require(configuration.get("audit_file_loaded") is False, "Day 4 configuration must record audit_file_loaded=false.")
    for key, value in (("architecture", ARCHITECTURE), ("activation", "tanh"), ("alpha", ALPHA),
                       ("raw_time_range", [0, 10]), ("geometry", "unit cube"),
                       ("observation_source_split", "train")):
        require(configuration.get(key) == value, f"Day 4 configuration mismatch: {key}.")
    expected_counts = {"physics": 4000, "boundary": 600, "initial": 600, "data": 150, "combined_inputs": 5350}
    require(configuration.get("counts") == expected_counts, "Day 4 training point counts are unexpected.")
    require(type(saved.get("seed")) is int and saved["seed"] >= 0
            and saved["seed"] == configuration.get("seed"), "Checkpoint/report training seeds differ.")
    step = saved.get("best_validation_step")
    require(type(step) is int and step >= 0 and step == report.get("best_validation_step"),
            "Checkpoint and report must identify the same best validation step.")
    require(type(report.get("completed_steps")) is int and report["completed_steps"] >= step,
            "Invalid completed-step count in the Day 4 report.")
    require(isinstance(saved.get("validation_metrics"), dict)
            and saved["validation_metrics"] == report.get("validation"),
            "Checkpoint validation metrics do not match the Day 4 report.")
    state = saved.get("model_state_dict")
    require(isinstance(state, dict) and bool(state), "Checkpoint has no model_state_dict.")
    require(all(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                and bool(torch.isfinite(value).all()) for value in state.values()),
            "Checkpoint parameters must be finite float32 tensors.")
    net = dde.nn.FNN(saved["architecture"], saved["activation"], "Glorot normal")
    net = net.to(device="cpu", dtype=torch.float32)
    net.apply_feature_transform(lambda raw: inside_graph_transform(raw, saved["input_time_scale"]))
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint weights do not match the saved architecture: {error}") from error
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net, saved, report, report_path


def authenticate_sources(base, dataset, report):
    paths = {"dataset": dataset, "heat_physics": base / "heat_physics.py",
             "build_pinn": base / "build_pinn.py", "train_pinn": base / "train_pinn.py"}
    for name in ("collocation_points.csv", "boundary_points.csv", "initial_points.csv"):
        paths[name] = base / "collocation" / name
    recorded = report.get("source_sha256", {})
    require(isinstance(recorded, dict), "Day 4 report has no source_sha256 dictionary.")
    checks = {}
    for name, path in paths.items():
        require(path.is_file(), f"Required Day 4 source is missing: {path}\nKeep the original Week 1-4 files in place.")
        entry = recorded.get(name, {})
        require(isinstance(entry, dict) and isinstance(entry.get("sha256"), str),
                f"Day 4 report has no SHA-256 for {name}.")
        current_hash = file_hash(path)
        require(current_hash == entry["sha256"],
                f"Provenance mismatch for {name}: current file SHA-256 differs from Day 4.\n"
                f"Current file: {path}\nUse the unchanged files belonging to this checkpoint. "
                "Do not edit the Day 4 report to bypass this check.")
        checks[name] = {"current_file": str(path), "sha256": current_hash,
                        "day4_recorded_file": entry.get("file"), "matches_day4": True}
    return checks


def selected_ids(value, name, size, expected_count):
    require(isinstance(value, list) and len(value) == expected_count,
            f"{name}: expected {expected_count} recorded source row IDs.")
    require(all(type(index) is int and 0 <= index < size for index in value), f"{name}: invalid source row ID.")
    require(len(set(value)) == len(value), f"{name}: duplicate source row IDs.")
    return np.asarray(value, dtype=int)


def reproduce_observation_ids(values, splits, seed):
    """Repeat only Day 3's documented row selection; no model builder is called."""
    train_ids = np.flatnonzero(splits == "train")
    require(len(train_ids) >= 150, "Need at least 150 original train rows.")
    early = train_ids[values[train_ids, 3] <= 2]
    later = train_ids[values[train_ids, 3] > 2]
    rng = np.random.default_rng(seed)
    chosen = np.concatenate((rng.choice(early, min(75, len(early)), replace=False),
                             rng.choice(later, min(75, len(later)), replace=False)))
    if len(chosen) < 150:
        chosen = np.concatenate((chosen, rng.choice(np.setdiff1d(train_ids, chosen),
                                                    150 - len(chosen), replace=False)))
    rng.shuffle(chosen)
    return chosen


def load_source_and_training(base, dataset, report):
    values, rows = read_numeric_csv(dataset, COORDS + ["temperature", "split"], exact_columns=True)
    splits = np.asarray([row["split"].strip().lower() if isinstance(row["split"], str) else "" for row in rows])
    require(set(splits) == {"train", "validation", "test"}, "Dataset must retain train, validation and test splits.")
    check_coordinates(values[:, :4], "Original dataset")
    reference = OFFSET + SCALE * exact_u_numpy(values[:, :4])
    source_difference = float(np.max(np.abs(reference - values[:, 4])))
    require(source_difference <= 1e-4, "Dataset temperature targets do not match this synthetic analytical problem.")
    test_ids = np.flatnonzero(splits == "test")
    validation_ids = np.flatnonzero(splits == "validation")
    require(len(test_ids) == 500, f"Expected all 500 original test rows; found {len(test_ids)}.")
    recorded_count = report["validation"].get("count")
    require(type(recorded_count) is int and recorded_count == len(validation_ids) and recorded_count > 0,
            "Day 4 validation count differs from the original validation split.")
    observed_ids = selected_ids(report.get("selected_training_source_row_ids"), "Training observations", len(values), 150)
    recorded_validation = selected_ids(report.get("validation_source_row_ids"), "Validation", len(values), len(validation_ids))
    require(np.all(splits[observed_ids] == "train"), "Day 4 training row IDs include a non-training split.")
    require(np.array_equal(recorded_validation, validation_ids), "Day 4 validation IDs must match ALL original validation rows in order.")
    require(np.array_equal(observed_ids, reproduce_observation_ids(values, splits, report["training_configuration"]["seed"])),
            "Day 4 selected observation IDs differ from the recorded seed and original dataset.")

    interior, _ = read_numeric_csv(base / "collocation" / "collocation_points.csv", COORDS)
    boundary, boundary_rows = read_numeric_csv(base / "collocation" / "boundary_points.csv", COORDS + ["temperature", "u"])
    initial, _ = read_numeric_csv(base / "collocation" / "initial_points.csv", COORDS + ["temperature", "u"])
    for name, array, count in (("Training interior", interior, 4000), ("Training boundary", boundary, 600),
                               ("Training initial", initial, 600)):
        require(len(array) == count, f"{name}: expected {count} rows.")
        check_coordinates(array[:, :4], name, interior=name.endswith("interior"),
                          positive_time=not name.endswith("initial"))
    faces = (boundary[:, :3] == 0) | (boundary[:, :3] == 1)
    require(np.all(faces.sum(axis=1) == 1), "Each training boundary row must lie on exactly one face.")
    for axis, coordinate in enumerate(COORDS[:3]):
        for side in (0, 1):
            mask = boundary[:, axis] == side
            require(int(mask.sum()) == 100, f"Training boundary needs 100 rows on {coordinate}={side}.")
            require(all(row.get("face") == f"{coordinate}={side}" for row, chosen in zip(boundary_rows, mask) if chosen),
                    "Training boundary labels do not match their coordinates.")
    require(np.allclose(boundary[:, 4], OFFSET, rtol=0, atol=1e-6)
            and np.allclose(boundary[:, 5], 0, rtol=0, atol=1e-8), "Incorrect prescribed boundary targets.")
    require(np.all(initial[:, 3] == 0), "Training initial conditions require t=0.")
    initial_u = exact_u_numpy(initial[:, :4])
    require(np.allclose(initial[:, 5], initial_u, rtol=0, atol=1e-6)
            and np.allclose(initial[:, 4], OFFSET + SCALE * initial_u, rtol=0, atol=1e-4),
            "Incorrect prescribed initial-condition targets.")
    training = {"collocation_points.csv": interior[:, :4], "boundary_points.csv": boundary[:, :4],
                "initial_points.csv": initial[:, :4], "selected_observations": values[observed_ids, :4]}
    all_training = np.vstack(list(training.values()))
    require(len(coordinate_keys(all_training)) == len(all_training), "Duplicate float32 points across the current training sets.")
    require(not coordinate_keys(values[validation_ids, :4]) & coordinate_keys(all_training),
            "Validation coordinates overlap current training coordinates.")
    return values, splits, observed_ids, validation_ids, test_ids, training, source_difference


def audit_samples(base, seed):
    audit_path = base / "collocation" / "audit_points.csv"
    require(audit_path.is_file(),
            f"Reserved Day 2 audit file is missing: {audit_path}\n"
            "Restore the original reserved file from your Day 2 output. This audit never regenerates it.")
    reserved, _ = read_numeric_csv(audit_path, COORDS)
    require(reserved.shape == (2000, 4), "The reserved Day 2 audit_points.csv must contain exactly 2,000 rows.")
    check_coordinates(reserved, "Reserved uniform audit", interior=True, positive_time=True)
    streams = np.random.SeedSequence(seed).spawn(3)
    early_rng, initial_rng, boundary_rng = [np.random.default_rng(stream) for stream in streams]
    early = np.column_stack((early_rng.uniform(EPS, 1 - EPS, (1000, 3)), early_rng.uniform(0, 2, 1000)))
    initial = np.column_stack((initial_rng.uniform(EPS, 1 - EPS, (600, 3)), np.zeros(600)))
    boundary, labels = [], []
    for axis, coordinate in enumerate(COORDS[:3]):
        for side in (0, 1):
            xyz = boundary_rng.uniform(EPS, 1 - EPS, (100, 3))
            xyz[:, axis] = side
            boundary.append(np.column_stack((xyz, boundary_rng.uniform(0, T_END, 100))))
            labels.extend([f"{coordinate}={side}"] * 100)
    boundary = np.vstack(boundary)
    check_coordinates(early, "Fresh early-time audit", interior=True, time_end=2)
    check_coordinates(initial, "Fresh initial-condition audit", interior=True)
    check_coordinates(boundary, "Fresh boundary-condition audit")
    return {"reserved_uniform": reserved, "fresh_early_time": early, "fresh_initial": initial,
            "fresh_boundary": boundary}, np.asarray(labels), audit_path


def check_nonoverlap(groups, values, splits, training, test_ids, validation_ids):
    training_keys = {name: coordinate_keys(points) for name, points in training.items()}
    source_keys = coordinate_keys(values[:, :4])
    group_keys = {name: coordinate_keys(points) for name, points in groups.items()}
    checks = {"coordinate_comparison": "Exact equality after conversion to float32; no distance exclusion radius.",
              "audit_vs_training_and_source": {}, "audit_pairs": {}, "test_vs_training_and_validation": {},
              "source_split_pairs": {}, "within_group_duplicates": {name: 0 for name in groups}}
    for name, keys in group_keys.items():
        counts = {training_name: len(keys & other) for training_name, other in training_keys.items()}
        counts["all_original_dataset_rows"] = len(keys & source_keys)
        checks["audit_vs_training_and_source"][name] = counts
        require(not any(counts.values()),
                f"{name} overlaps training or original dataset coordinates after float32 conversion. "
                "Audit stopped; do not resample points to hide an overlap or regenerate the reserved file.")
    for first, second in combinations(groups, 2):
        count = len(group_keys[first] & group_keys[second])
        checks["audit_pairs"][f"{first}__{second}"] = count
        require(count == 0, f"Audit groups {first} and {second} overlap; no resampling is performed.")
    test_keys = coordinate_keys(values[test_ids, :4])
    test_others = dict(training_keys, validation=coordinate_keys(values[validation_ids, :4]))
    for name, keys in test_others.items():
        count = len(test_keys & keys)
        checks["test_vs_training_and_validation"][name] = count
        require(count == 0, f"Original test coordinates overlap {name}.")
    for first, second in combinations(("train", "validation", "test"), 2):
        count = len(coordinate_keys(values[splits == first, :4]) & coordinate_keys(values[splits == second, :4]))
        checks["source_split_pairs"][f"{first}__{second}"] = count
        require(count == 0, f"Original dataset splits {first} and {second} share coordinates.")
    return checks


def check_validation_reproduction(net, values, validation_ids, saved_metrics, batch_size):
    actual, points = values[validation_ids, 4], values[validation_ids, :4]
    predicted = OFFSET + SCALE * predict_u(net, points, batch_size)
    # Day 4 forms its early-time mask after converting coordinates to float32.
    current = temperature_metrics(actual, predicted, points.astype(np.float32))
    required = {"count", "mae_c", "rmse_c", "max_abs_error_c", "high_temperature_count",
                "high_temperature_mae_c", "high_temperature_rmse_c", "early_time_count",
                "early_time_mae_c", "early_time_rmse_c"}
    require(required <= set(saved_metrics), "Checkpoint is missing required Day 4 validation metrics.")
    differences = {}
    for key in required:
        expected, observed = saved_metrics[key], current[key]
        if key.endswith("count"):
            require(type(expected) is int and expected == observed, f"Validation reproduction count differs: {key}.")
        elif expected is None:
            require(observed is None, f"Validation reproduction subgroup differs: {key}.")
        else:
            require(isinstance(expected, (int, float)) and np.isfinite(expected), f"Invalid saved validation metric: {key}.")
            difference = abs(float(expected) - observed)
            differences[key] = difference
            require(difference <= VALIDATION_REPRODUCTION_ATOL_C,
                    f"Checkpoint does not reproduce Day 4 validation metric {key}: "
                    f"saved={expected:.9g}, current={observed:.9g}. Check the matching checkpoint and report.")
    return {"status": "MATCH", "absolute_tolerance_c": VALIDATION_REPRODUCTION_ATOL_C,
            "meaning": "Float32 reproduction check, not an acceptance threshold for prediction accuracy.",
            "recomputed_metrics": current, "absolute_differences_c": differences}


def read_evaluation_history(path, dataset_hash, checkpoint_hash):
    previous = []
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid append-only evaluation history at line {line_number}: {path}") from error
                require(isinstance(record, dict) and isinstance(record.get("dataset_sha256"), str),
                        f"Invalid history record at line {line_number}; history was not altered.")
                if record["dataset_sha256"] == dataset_hash:
                    previous.append(record)
    return {"file": str(path), "prior_matching_dataset_records": len(previous),
            "prior_matching_dataset_and_checkpoint_records": sum(
                record.get("checkpoint_sha256") == checkpoint_hash for record in previous),
            "label": "repeat_recorded_test_evaluation" if previous else "first_recorded_test_evaluation",
            "meaning": "This local append-only file records this script's test evaluations. "
                       "A first record cannot prove historical non-use in other scripts, folders or machines."}


def append_evaluation_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def prediction_rows(points, actual, predicted, row_ids, sample_set):
    for point, target, estimate, row_id in zip(points, actual, predicted, row_ids):
        yield dict(source_row_index=int(row_id), source_split=sample_set, **dict(zip(COORDS, point.tolist())),
                   actual_temperature_c=float(target), predicted_temperature_c=float(estimate),
                   error_c=float(estimate - target), absolute_error_c=float(abs(estimate - target)))


def write_audit_csvs(output, groups, derivatives, test_points, test_actual, test_predicted,
                     test_ids, condition_predictions, faces):
    physics_rows = []
    for name in ("reserved_uniform", "fresh_early_time"):
        points, result = groups[name], derivatives[name]
        true_temperature = OFFSET + SCALE * exact_u_numpy(points)
        predicted = OFFSET + SCALE * result["u"]
        for index, point in enumerate(points):
            row = dict(sample_set=name, sample_row_index=index,
                       reserved_source_row_index=index if name == "reserved_uniform" else "",
                       **dict(zip(COORDS, point.tolist())), reference_temperature_c=float(true_temperature[index]),
                       predicted_temperature_c=float(predicted[index]),
                       temperature_error_c=float(predicted[index] - true_temperature[index]))
            row.update({key: float(values[index]) for key, values in result.items()})
            row["absolute_residual"] = abs(row["residual"])
            row["temperature_residual"] = SCALE * row["residual"]
            physics_rows.append(row)
    write_rows(output / "physics_audit.csv", physics_rows, list(physics_rows[0]))
    test_rows = list(prediction_rows(test_points, test_actual, test_predicted, test_ids, "test"))
    write_rows(output / "test_predictions.csv", test_rows, list(test_rows[0]))
    condition_rows = []
    for name in ("fresh_initial", "fresh_boundary"):
        actual = OFFSET + SCALE * exact_u_numpy(groups[name])
        for index, (point, target, predicted) in enumerate(zip(groups[name], actual, condition_predictions[name])):
            condition_rows.append(dict(condition="IC" if name == "fresh_initial" else "BC",
                                       face="" if name == "fresh_initial" else str(faces[index]),
                                       sample_row_index=index, **dict(zip(COORDS, point.tolist())),
                                       reference_temperature_c=float(target), predicted_temperature_c=float(predicted),
                                       error_c=float(predicted - target), absolute_error_c=float(abs(predicted - target))))
    write_rows(output / "condition_audit.csv", condition_rows, list(condition_rows[0]))


def make_audit_plot(output, groups, derivatives, test_points, test_actual, test_predicted):
    plt.rcParams.update({"font.size": 10})
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    colors = {"reserved_uniform": "#247da5", "fresh_early_time": "#cf6c2b"}
    names = {"reserved_uniform": "Uniform reserved (n=2000)", "fresh_early_time": "Fresh early-time (n=1000)"}
    for name in colors:
        absolute = np.sort(np.abs(derivatives[name]["residual"]))
        axes[0, 0].plot(absolute, np.arange(1, len(absolute) + 1) / len(absolute),
                        color=colors[name], label=names[name])
        axes[0, 1].scatter(groups[name][:, 3], np.abs(derivatives[name]["residual"]),
                           s=7, alpha=0.35, color=colors[name], label=names[name])
    axes[0, 0].set(xlabel="Absolute residual |r| (u / simulation time)", ylabel="Empirical cumulative fraction",
                   title="Residual distributions, reported separately", ylim=(0, 1.02))
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(xlabel="Raw time t", ylabel="Absolute residual |r|", title="Residual versus time", xlim=(0, T_END))
    axes[0, 1].legend(fontsize=8)
    low = float(min(test_actual.min(), test_predicted.min()))
    high = float(max(test_actual.max(), test_predicted.max()))
    margin = max(1.0, (high - low) * 0.03)
    axes[1, 0].scatter(test_actual, test_predicted, s=16, alpha=0.6, color="#247da5")
    axes[1, 0].plot([low - margin, high + margin], [low - margin, high + margin], "k--", label="Identity")
    axes[1, 0].set(xlabel="Original test CSV temperature (C)", ylabel="Predicted temperature (C)",
                   title="All 500 original test rows", xlim=(low - margin, high + margin),
                   ylim=(low - margin, high + margin))
    axes[1, 0].set_aspect("equal", adjustable="box")
    axes[1, 0].legend()
    axes[1, 1].scatter(test_points[:, 3], test_predicted - test_actual, s=16, alpha=0.6, color="#247da5")
    axes[1, 1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1, 1].set(xlabel="Raw time t", ylabel="Prediction minus original target (C)",
                   title="Test temperature error versus time", xlim=(0, T_END))
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.suptitle("AeroTwin | Frozen Day 4 checkpoint audit", fontsize=15)
    figure.savefig(output / "physics_audit.png", dpi=160)
    plt.close(figure)


def make_temperature_slice(output, net, batch_size):
    grid = np.linspace(0, 1, 81)
    xx, yy = np.meshgrid(grid, grid)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.5), np.full(xx.size, 0.5)))
    actual = OFFSET + SCALE * exact_u_numpy(points)
    predicted = OFFSET + SCALE * predict_u(net, points, batch_size)
    error = np.abs(predicted - actual)
    require(np.isfinite(actual).all() and np.isfinite(predicted).all() and np.isfinite(error).all(),
            "Non-finite value in the full temperature slice; no slice plot was saved.")
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_under("#0bbcd6")
    cmap.set_over("#5bd33d")
    images = []
    for axis, field, title in zip(axes[:2], (actual, predicted), ("Analytical reference", "Frozen PINN prediction")):
        images.append(axis.imshow(field.reshape(xx.shape), origin="lower", extent=(0, 1, 0, 1),
                                  cmap=cmap, vmin=300, vmax=400, interpolation="nearest"))
        axis.set(title=title, xlabel="x", ylabel="y")
    below, above = bool(predicted.min() < 300), bool(predicted.max() > 400)
    extension = "both" if below and above else "min" if below else "max" if above else "neither"
    bar = figure.colorbar(images[0], ax=axes[:2], shrink=0.85, extend=extension)
    bar.set_label("Temperature (C); shared 300-400 scale")
    error_image = axes[2].imshow(error.reshape(xx.shape), origin="lower", extent=(0, 1, 0, 1),
                                 cmap="magma", vmin=0, vmax=max(float(error.max()), 1e-12), interpolation="nearest")
    axes[2].set(title="Absolute temperature error", xlabel="x", ylabel="y")
    figure.colorbar(error_image, ax=axes[2], shrink=0.85).set_label("Absolute error (C)")
    figure.suptitle("z=0.5, raw t=0.5 | Unclipped predictions", fontsize=14)
    figure.savefig(output / "temperature_slice.png", dpi=160)
    plt.close(figure)
    return {"z": 0.5, "raw_t": 0.5, "grid_shape": [81, 81], "count": int(len(points)),
            "predicted_min_c": float(predicted.min()), "predicted_max_c": float(predicted.max()),
            "max_abs_error_c": float(error.max()), "shared_temperature_color_range_c": [300, 400],
            "colorbar_extend": extension, "prediction_clipping": False, "finite_values_checked": True,
            "meaning": "Visualization only; this grid is separate from scored random audit groups."}


def format_number(value):
    return "undefined (zero reference norm or empty group)" if value is None else f"{value:.6g}"


def make_report(metrics, output):
    temperature, physics = metrics["temperature"], metrics["physics"]
    history = metrics["evaluation_history"]
    rows = ["# AeroTwin - Week 2 / Day 5 frozen-checkpoint audit", "",
            f"Run UTC: {metrics['run_utc']}", "",
            "**Audit execution finished. This is not a physics-compliance certificate.** "
            "No engineering acceptance thresholds were supplied, so model quality has no invented pass/fail label.", "",
            "## Model and method", "",
            f"The checkpoint selected on Day 4 at validation step **{metrics['checkpoint']['best_validation_step']}** "
            "was reconstructed on CPU in float32. Its weights were loaded strictly, frozen, and evaluated without training, "
            "an optimizer, prediction clipping, or checkpoint selection. Raw coordinates enter the network; t/10 is "
            "computed inside its derivative graph.", "",
            "The problem is a synthetic unit cube, with x,y,z in [0,1], raw t in [0,10], "
            "u=(T-300)/100, and alpha=0.05. Coordinates and time use normalized simulation units, not calibrated SI units.", "",
            "The independent autograd evaluator computes r = u_t - 0.05*(u_xx+u_yy+u_zz). "
            "Residual units are normalized u per simulation time. The equivalent temperature residual is 100*r. "
            "Residual size, temperature accuracy, initial conditions, and boundary conditions describe different properties.", "",
            "## Numerical code controls", "",
            f"**PASS (code controls only).** Float64 analytical-field residual maximum: "
            f"{metrics['controls']['analytical_field_max_abs_residual']:.6g}. "
            "The deliberately wrong diffusivity beta=0.10 recovered the positive residual "
            "3*pi^2*(beta-0.05)*u, including its magnitude. The raw-time derivative of t/10 was 0.1. "
            "Constant and linear fields also passed. The absolute 1e-10 tolerance applies only to these code checks.", "",
            "## Temperature errors", "",
            "Test errors use the actual temperature column of all 500 original split=test rows. "
            "Other reference temperatures use the known analytical solution. No test rows were resampled or redistributed.", "",
            "| Group | Count | MAE (C) | RMSE (C) | Max absolute error (C) | Relative L2 of u |",
            "|---|---:|---:|---:|---:|---:|"]
    for name, label in (("test", "Original test split"), ("reserved_uniform", "Reserved uniform audit"),
                         ("fresh_early_time", "Fresh early-time audit"), ("fresh_initial", "Fresh initial condition"),
                         ("fresh_boundary", "Fresh boundary condition")):
        value = temperature[name]
        rows.append(f"| {label} | {value['count']} | {format_number(value['mae_c'])} | {format_number(value['rmse_c'])} | "
                    f"{format_number(value['max_abs_error_c'])} | {format_number(value['relative_l2_u'])} |")
    rows.extend(["", "Relative L2 is ||u_pred-u_true||_2 / ||u_true||_2; it is undefined when the reference norm is zero. "
                 "Using u removes the 300 C baseline that can make a relative temperature error look artificially small.", "",
                 "### Test subgroups", "",
                 "| Subgroup | Count | MAE (C) | RMSE (C) | Max absolute error (C) |", "|---|---:|---:|---:|---:|"])
    test = temperature["test"]
    for name, label in (("high_temperature", "Actual target >=330 C"), ("early_time", "Raw t<=2")):
        rows.append(f"| {label} | {test[name + '_count']} | {format_number(test[name + '_mae_c'])} | "
                    f"{format_number(test[name + '_rmse_c'])} | {format_number(test[name + '_max_abs_error_c'])} |")
    rows.extend(["", "Subgroups can overlap. Late-time targets approach 300 C, so inspect these subgroup counts and errors "
                 "alongside the all-test averages. Corresponding subgroup metrics for all scored groups are in audit_metrics.json.", "",
                 "## Physics residuals", "",
                 "The 2,000 original reserved points represent the Day 2 uniform space-time sample. "
                 "The 1,000 fresh early-time points use a separate random stream and uniform raw time in [0,2]. "
                 "They are reported separately; there is no pooled score that hides the sampling mixture.", "",
                 "| Group | Mean absolute | RMS | Median absolute | 95th percentile | 99th percentile | Maximum absolute |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for name, label in (("reserved_uniform", "Reserved uniform"), ("fresh_early_time", "Fresh early-time")):
        value = physics[name]
        rows.append(f"| {label} | " + " | ".join(format_number(value[key]) for key in
                    ("mean_abs", "rms", "median_abs", "p95_abs", "p99_abs", "max_abs")) + " |")
    for name, label in (("reserved_uniform", "Reserved uniform"), ("fresh_early_time", "Fresh early-time")):
        value = physics[name]
        rows.extend(["", f"Worst {label.lower()} coordinate: `{value['worst_coordinate']}`; "
                     f"signed residual {value['worst_signed_residual']:.6g}.", ""])
    rows.extend(["## Fresh initial and boundary conditions", "",
                 "Initial conditions use 600 new spatial points at t=0. Boundary conditions use 100 new points on each "
                 "of the six faces, with times uniform in [0,10]. These independent streams differ from the training samples.", "",
                 "| Face | Count | MAE (C) | RMSE (C) | Maximum absolute error (C) |", "|---|---:|---:|---:|---:|"])
    for face, value in temperature["boundary_by_face"].items():
        rows.append(f"| {face} | {value['count']} | {value['mae_c']:.6g} | {value['rmse_c']:.6g} | {value['max_abs_error_c']:.6g} |")
    rows.extend(["", "## Provenance and test consumption", "",
                 "Current dataset, three training CSVs, and Day 1/3/4 source hashes match the Day 4 report. "
                 "The report and checkpoint agree on the selected step and saved validation metrics; the frozen model "
                 "also reproduces those validation metrics within 0.0001 C for float32 numerical differences. "
                 "Saved absolute source paths are recorded for context; the checks use current local paths.", "",
                 "All scored audit groups are unique in float32 and have zero exact-coordinate overlap with each other, "
                 "all three training CSVs, selected observations, and every row in the original dataset. Original test "
                 "rows have zero overlap with the training inputs and validation rows. These are local consistency facts; "
                 "they cannot prove that no person or previous process used these points during model development.", "",
                 f"Test history label: **{history['label']}**. Prior records for this dataset: "
                 f"{history['prior_matching_dataset_records']}; prior records for the same dataset and checkpoint: "
                 f"{history['prior_matching_dataset_and_checkpoint_records']}. This run appends a record to "
                 f"`{history['file']}`. A first local record does not prove historical non-use. Reusing test results "
                 "to choose models, tune settings, or decide when to stop converts the test set into development data. "
                 "This script performs none of those selection steps.", "",
                 "## Limitations and interpretation", "",
                 "A small PDE residual alone does not establish a correct temperature field: even a constant field can "
                 "satisfy the homogeneous PDE while violating the initial condition. Finite sampled residuals cannot "
                 "prove global PDE satisfaction. Derivatives use float32, and numerical errors can affect very small values. "
                 "The analytical targets and source observations are synthetic. This exercise does not validate turbine-blade "
                 "geometry, real sensor data, a material diffusivity, or engineering fitness for service.", "",
                 "physics_audit.png shows separate residual distributions, residual versus time, test identity comparison, "
                 "and test error versus time. temperature_slice.png shows z=0.5 at raw t=0.5. Its reference and prediction "
                 "panels share a 300-400 C color scale; out-of-range predictions use extension colors and are never clipped. "
                 "The slice is a visualization, separate from the scored random samples.", "",
                 "## Files", "",
                 "- audit_metrics.json: complete metrics, hashes, settings, controls, row IDs, and overlap counts.",
                 "- physics_audit.csv: every uniform/early audit coordinate, prediction, derivative, and residual.",
                 "- test_predictions.csv: original test row IDs, actual targets, predictions, and errors.",
                 "- condition_audit.csv: fresh initial/boundary points, face labels, references, and errors.",
                 "- physics_audit.png and temperature_slice.png: diagnostic plots.",
                 "- audit_report.md: this report.", ""])
    (output / "audit_report.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="week2 folder containing the unchanged Day 1-4 files")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Default: BASE/outputs/day4/pinn_model.pth; matching report must be beside it")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="Default: BASE's parent/temperature_data.csv, with the original six columns")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: BASE/outputs/day5")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2027, help="Seed for fresh audit samples only")
    args = parser.parse_args()
    require(args.batch_size > 0 and args.seed >= 0, "Batch size must be positive; seed must be non-negative.")
    base = args.base_dir.resolve()
    checkpoint_path = args.checkpoint.resolve() if args.checkpoint else base / "outputs" / "day4" / "pinn_model.pth"
    dataset = args.dataset.resolve() if args.dataset else base.parent / "temperature_data.csv"
    output = args.output_dir.resolve() if args.output_dir else base / "outputs" / "day5"
    require(dde.backend.backend_name == "pytorch", "DeepXDE must use its PyTorch backend.")
    torch.set_default_device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dde.config.set_default_float("float32")
    torch.manual_seed(args.seed)  # FNN initialization is overwritten by strict checkpoint loading.
    print("AeroTwin - Week 2 / Day 5", flush=True)
    print("Frozen-checkpoint evaluation only. No training, optimizer, or model selection.", flush=True)
    net, saved, report, report_path = load_checkpoint_and_report(checkpoint_path)
    source_hashes = authenticate_sources(base, dataset, report)
    values, splits, observed_ids, validation_ids, test_ids, training, reference_difference = load_source_and_training(
        base, dataset, report)
    groups, faces, reserved_path = audit_samples(base, args.seed)
    overlap = check_nonoverlap(groups, values, splits, training, test_ids, validation_ids)
    controls = run_derivative_controls()
    print("PASS: independent float64 derivative CODE CONTROLS (not model quality).", flush=True)
    validation = check_validation_reproduction(net, values, validation_ids, saved["validation_metrics"], args.batch_size)
    print("Day 4 provenance, row identities, overlap checks and validation reproduction: MATCH.", flush=True)

    checkpoint_hash = file_hash(checkpoint_path)
    dataset_hash = source_hashes["dataset"]["sha256"]
    history_path = base / "outputs" / "day5_evaluation_history.jsonl"
    history = read_evaluation_history(history_path, dataset_hash, checkpoint_hash)
    print("Test-consumption history:", history["label"], flush=True)
    print("The local history cannot prove historical non-use of test data.", flush=True)
    run_utc = datetime.now(timezone.utc).isoformat()

    derivatives, temperatures, physics = {}, {}, {}
    for name in ("reserved_uniform", "fresh_early_time"):
        derivatives[name] = evaluate_derivatives(net, groups[name], args.batch_size)
        predicted = OFFSET + SCALE * derivatives[name]["u"]
        temperatures[name] = temperature_metrics(OFFSET + SCALE * exact_u_numpy(groups[name]), predicted, groups[name])
        physics[name] = residual_metrics(derivatives[name]["residual"], groups[name])
    condition_predictions = {}
    for name in ("fresh_initial", "fresh_boundary"):
        condition_predictions[name] = OFFSET + SCALE * predict_u(net, groups[name], args.batch_size)
        temperatures[name] = temperature_metrics(OFFSET + SCALE * exact_u_numpy(groups[name]),
                                                 condition_predictions[name], groups[name])
    temperatures["boundary_by_face"] = {}
    for face in sorted(set(faces)):
        mask = faces == face
        temperatures["boundary_by_face"][str(face)] = temperature_metrics(
            OFFSET + SCALE * exact_u_numpy(groups["fresh_boundary"][mask]),
            condition_predictions["fresh_boundary"][mask], groups["fresh_boundary"][mask])
    test_points, test_actual = values[test_ids, :4], values[test_ids, 4]
    test_predicted = OFFSET + SCALE * predict_u(net, test_points, args.batch_size)
    temperatures["test"] = temperature_metrics(test_actual, test_predicted, test_points)
    # Record consumption immediately after computing test errors. A later plotting
    # failure must not make a completed test evaluation disappear from history.
    append_evaluation_record(history_path,
                             {"run_utc": run_utc, "dataset_sha256": dataset_hash, "checkpoint_sha256": checkpoint_hash,
                              "test_count": len(test_ids), "test_rmse_c": temperatures["test"]["rmse_c"],
                              "output_directory": str(output), "seed": args.seed,
                              "prior_matching_dataset_records": history["prior_matching_dataset_records"]})
    history["record_appended"] = True
    output.mkdir(parents=True, exist_ok=True)
    write_audit_csvs(output, groups, derivatives, test_points, test_actual, test_predicted,
                     test_ids, condition_predictions, faces)
    make_audit_plot(output, groups, derivatives, test_points, test_actual, test_predicted)
    slice_metrics = make_temperature_slice(output, net, args.batch_size)
    metrics = {"status": "AUDIT_FINISHED", "run_utc": run_utc,
               "scope": "Frozen selected Day 4 checkpoint; synthetic unit-cube evaluation, not a physics certificate.",
               "model_quality_pass_fail": None, "model_quality_thresholds": "No engineering acceptance thresholds supplied.",
               "configuration": {"alpha": ALPHA, "raw_time_range": [0, T_END], "input_order": COORDS,
                                 "temperature_offset": OFFSET, "temperature_scale": SCALE,
                                 "feature_transform": "raw t/10 inside the network graph", "seed": args.seed,
                                 "batch_size": args.batch_size, "optimizer_created": False, "training_called": False,
                                 "weights_frozen": all(not parameter.requires_grad for parameter in net.parameters()),
                                 "network_in_eval_mode": not net.training, "prediction_clipping": False,
                                 "random_stream_spawn_keys": {"fresh_early_time": [0], "fresh_initial": [1], "fresh_boundary": [2]}},
               "checkpoint": {"file": str(checkpoint_path), "sha256": checkpoint_hash,
                              "best_validation_step": saved["best_validation_step"], "architecture": saved["architecture"],
                              "activation": saved["activation"], "format": saved["format"],
                              "day4_validation_metrics": saved["validation_metrics"]},
               "provenance": {"source_sha256": source_hashes,
                              "training_report": {"file": str(report_path), "sha256": file_hash(report_path)},
                              "reserved_audit": {"file": str(reserved_path), "sha256": file_hash(reserved_path),
                                                 "historical_hash_in_day4": False, "modified_by_this_script": False},
                              "audit_script": {"file": str(Path(__file__).resolve()), "sha256": file_hash(Path(__file__))},
                              "day4_reported_audit_points_evaluated": False, "day4_reported_test_split_evaluated": False,
                              "original_dataset_reference_max_abs_difference_c": reference_difference,
                              "original_dataset_reference_tolerance_c": 1e-4,
                              "source_row_index_convention": "Zero-based CSV data row, excluding the header",
                              "selected_training_source_row_ids": observed_ids.tolist(),
                              "validation_source_row_ids": validation_ids.tolist(), "test_source_row_ids": test_ids.tolist(),
                              "validation_reproduction": validation,
                              "limitation": "Hashes, metadata and coordinate checks establish current local consistency, "
                                            "not historical proof that audit/test data were never used."},
               "counts": {"original_dataset": len(values),
                          "original_splits": {split: int(np.count_nonzero(splits == split)) for split in ("train", "validation", "test")},
                          "training_sets": {name: len(points) for name, points in training.items()},
                          "audit_groups": {name: len(points) for name, points in groups.items()},
                          "boundary_per_face": {str(face): int(np.count_nonzero(faces == face)) for face in sorted(set(faces))}},
               "sampling": {"reserved_uniform": "Original 2000 Day 2 reserved coordinates; never regenerated.",
                            "fresh_early_time": "1000 new interior points; uniform raw t in [0,2].",
                            "fresh_initial": "600 new interior spatial points at t=0.",
                            "fresh_boundary": "600 new face points, 100 per face; uniform raw t in [0,10].",
                            "combined_residual_score": None,
                            "coordinate_precision": "CSV coordinates retained; network and overlap comparisons use float32."},
               "overlap_checks": overlap, "controls": controls, "temperature": temperatures, "physics": physics,
               "temperature_slice": slice_metrics, "evaluation_history": history,
               "environment": {"python": platform.python_version(), "system": platform.system(),
                               "numpy": str(np.__version__), "pytorch": str(torch.__version__), "deepxde": str(dde.__version__),
                               "matplotlib": str(matplotlib.__version__), "device": "cpu", "model_dtype": "float32",
                               "control_dtype": "float64", "torch_threads": torch.get_num_threads()},
               "limitations": ["Finite sampled residuals cannot prove global PDE satisfaction.",
                               "A small PDE residual alone does not establish temperature or condition accuracy.",
                               "Synthetic cube targets do not validate real turbine geometry, sensors, material properties or engineering use.",
                               "Exact float32 coordinate disjointness does not establish statistical independence or historical non-use.",
                               "The local append-only test history cannot reveal earlier external or deleted evaluation records.",
                               "Using these test/audit results for later tuning makes them development data."]}
    write_json(output / "audit_metrics.json", metrics)
    make_report(metrics, output)
    test = temperatures["test"]
    print(f"Test temperature (n={test['count']}): MAE={test['mae_c']:.6f} C | "
          f"RMSE={test['rmse_c']:.6f} C | max={test['max_abs_error_c']:.6f} C", flush=True)
    print("Test relative L2 of u:", format_number(test["relative_l2_u"]), flush=True)
    for name, label in (("reserved_uniform", "Uniform reserved"), ("fresh_early_time", "Fresh early-time")):
        value = physics[name]
        print(f"{label} residual: mean abs={value['mean_abs']:.6g} | RMS={value['rms']:.6g} | "
              f"p95={value['p95_abs']:.6g} | max={value['max_abs']:.6g} (u / simulation time)", flush=True)
    for name, label in (("fresh_initial", "Initial condition"), ("fresh_boundary", "Boundary condition")):
        value = temperatures[name]
        print(f"{label}: MAE={value['mae_c']:.6f} C | RMSE={value['rmse_c']:.6f} C | "
              f"max={value['max_abs_error_c']:.6f} C", flush=True)
    print("Saved 7 audit files to:", output, flush=True)
    print("Execution completed; this is not a physics certificate or an engineering pass/fail result.", flush=True)
    print("WEEK 2 - DAY 5 AUDIT FINISHED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"AUDIT ERROR: {error}") from error
