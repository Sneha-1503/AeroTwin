r"""AeroTwin Week 2 / Day 3: connect the four PINN losses and check training.

Place beside heat_physics.py in C:\Aero twin\backend\week2, then run:
    python build_pinn.py

Loads the three named Day 2 training CSVs from ./collocation and 150 synthetic
observations from ../temperature_data.csv with split=train. Audit coordinates
are never opened. Raw time remains in [0,10]; normalization happens inside the
network. The ten optimizer steps check implementation, not prediction accuracy.
No trained-model checkpoint is produced at this stage.
"""

import os
os.environ["DDE_BACKEND"] = "pytorch"

import argparse
import csv
import json
import platform
from pathlib import Path

try:
    import numpy as np
    import torch
    import deepxde as dde
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing package: {error.name}. Select the Python environment that passed "
        "Day 1, then run: python -m pip install -r requirements_week2.txt"
    ) from error

try:
    from heat_physics import (
        ALPHA, T_END, OFFSET, SCALE, normalize_features, pde_residual_torch,
    )
except ModuleNotFoundError as error:
    raise SystemExit("Keep the Day 1 heat_physics.py file beside build_pinn.py.") from error

COORDS = ["x", "y", "z", "t"]
ARCHITECTURE = [4, 64, 64, 64, 1]
LOSS_ORDER = ["physics", "boundary", "initial", "data"]
LOSS_WEIGHTS = [1.0, 1.0, 1.0, 1.0]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path, columns):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Keep the Week 1 dataset in backend and the Day 2 CSVs in week2/collocation."
        )
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns) - set(reader.fieldnames or [])
        require(not missing, f"Missing columns in {path.name}: {sorted(missing)}")
        rows = list(reader)
    require(bool(rows), f"Empty CSV: {path}")
    try:
        values = np.asarray([[float(row[c]) for c in columns] for row in rows], dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid numeric value in {path}") from error
    require(np.isfinite(values).all(), f"Missing or non-finite values in {path}")
    return values, rows


def check_coordinates(points, name):
    require(points.shape[1] == 4, f"{name}: expected x,y,z,t coordinates.")
    require(np.all((points[:, :3] >= 0) & (points[:, :3] <= 1)), f"{name}: coordinates outside cube.")
    require(np.all((points[:, 3] >= 0) & (points[:, 3] <= T_END)), f"{name}: time must be raw t in [0,10].")


def load_training_points(base_dir):
    folder = base_dir / "collocation"
    interior, _ = read_csv(folder / "collocation_points.csv", COORDS)
    boundary, boundary_rows = read_csv(folder / "boundary_points.csv", COORDS + ["temperature", "u"])
    initial, _ = read_csv(folder / "initial_points.csv", COORDS + ["temperature", "u"])
    for name, values, expected in (("interior", interior, 4000), ("boundary", boundary, 600), ("initial", initial, 600)):
        require(len(values) == expected, f"{name}: expected {expected} Day 2 rows, found {len(values)}.")
        check_coordinates(values[:, :4], name)
        require(len(np.unique(values[:, :4], axis=0)) == expected, f"{name}: duplicate coordinates.")
    require(np.all((interior[:, :3] > 0) & (interior[:, :3] < 1)), "Interior points must be strictly inside cube.")
    require(np.all(interior[:, 3] > 0), "Interior points must have t>0.")
    faces = (boundary[:, :3] == 0) | (boundary[:, :3] == 1)
    require(np.all(faces.sum(axis=1) == 1), "Boundary rows must lie on exactly one cube face.")
    for axis, axis_name in enumerate(("x", "y", "z")):
        for value in (0, 1):
            mask = boundary[:, axis] == value
            require(int(mask.sum()) == 100, f"Expected 100 boundary points on {axis_name}={value}.")
            require(all(row.get("face") == f"{axis_name}={value}" for row, flag in zip(boundary_rows, mask) if flag),
                    f"Incorrect boundary face labels for {axis_name}={value}.")
    require(np.all(boundary[:, 3] > 0), "Boundary training times must be after t=0.")
    require(np.allclose(boundary[:, 4], OFFSET, atol=1e-6, rtol=0), "Boundary temperature must be 300.")
    require(np.allclose(boundary[:, 5], 0, atol=1e-8, rtol=0), "Boundary normalized target u must be zero.")
    require(np.all(initial[:, 3] == 0), "Initial-condition points must have t=0.")
    expected_u = np.prod(np.sin(np.pi * initial[:, :3]), axis=1)
    require(np.allclose(initial[:, 5], expected_u, atol=1e-6, rtol=0), "Initial u does not match sine condition.")
    require(np.allclose(initial[:, 4], OFFSET + SCALE * expected_u, atol=1e-4, rtol=0), "Incorrect initial temperature.")
    return interior, boundary, initial


def select_observations(dataset_path, seed):
    values, rows = read_csv(dataset_path, COORDS + ["temperature"])
    require(all("split" in row for row in rows), "The dataset needs its original split column; expected six columns.")
    splits = np.asarray([row["split"].strip().lower() for row in rows])
    require(set(splits) <= {"train", "validation", "test"}, "Unexpected or empty dataset split label.")
    check_coordinates(values[:, :4], "Source dataset")
    train_ids = np.flatnonzero(splits == "train")
    require(len(train_ids) >= 150, "Need at least 150 rows marked split=train.")
    rng = np.random.default_rng(seed)
    early = train_ids[values[train_ids, 3] <= 2.0]
    later = train_ids[values[train_ids, 3] > 2.0]
    chosen = np.concatenate((rng.choice(early, min(75, len(early)), replace=False),
                             rng.choice(later, min(75, len(later)), replace=False)))
    if len(chosen) < 150:
        remaining = np.setdiff1d(train_ids, chosen)
        chosen = np.concatenate((chosen, rng.choice(remaining, 150 - len(chosen), replace=False)))
    rng.shuffle(chosen)
    selected = values[chosen]
    targets = (selected[:, 4:5] - OFFSET) / SCALE
    require(np.all((targets >= -1e-6) & (targets <= 1 + 1e-6)), "Unexpected synthetic temperature range.")
    exported = [dict(source_row_index=int(row_id), **dict(zip(COORDS, point[:4])),
                     temperature=float(point[4]), u=float(u[0]), source_split="train")
                for row_id, point, u in zip(chosen, selected, targets)]
    return selected[:, :4], targets, exported


def build_model(base_dir, dataset_path=None, seed=42):
    """Return (compiled model, configuration, selected observation rows).

    Does not train or write files. Later training scripts can reuse this builder.
    The seed controls observation selection and network initialization.
    """
    base_dir = Path(base_dir).resolve()
    dataset_path = Path(dataset_path).resolve() if dataset_path else base_dir.parent / "temperature_data.csv"
    require(seed >= 0, "Seed must be non-negative.")
    require(dde.backend.backend_name == "pytorch", "DeepXDE must use the PyTorch backend.")
    torch.set_default_device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dde.config.set_default_float("float32")
    dde.config.set_random_seed(seed)
    interior, boundary, initial = load_training_points(base_dir)
    observed_x, observed_u, selected_rows = select_observations(dataset_path, seed)
    domain = dde.geometry.GeometryXTime(
        dde.geometry.Cuboid([0, 0, 0], [1, 1, 1]), dde.geometry.TimeDomain(0, T_END)
    )
    constraints = [
        dde.icbc.PointSetBC(boundary[:, :4].astype("float32"), boundary[:, 5:6].astype("float32")),
        dde.icbc.PointSetBC(initial[:, :4].astype("float32"), initial[:, 5:6].astype("float32")),
        dde.icbc.PointSetBC(observed_x.astype("float32"), observed_u.astype("float32")),
    ]
    data = dde.data.TimePDE(domain, pde_residual_torch, constraints, anchors=interior,
                            num_domain=0, num_boundary=0, num_initial=0, num_test=None)
    require(data.num_bcs == [600, 600, 150], "Unexpected constraint counts in DeepXDE.")
    require(np.array_equal(data.train_x_all, interior.astype("float32")), "Saved PDE anchors were changed.")
    require(data.train_x.shape == (5350, 4), "Unexpected combined training input shape.")
    net = dde.nn.FNN(ARCHITECTURE, "tanh", "Glorot normal")
    net.apply_feature_transform(normalize_features)
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3, loss_weights=LOSS_WEIGHTS)
    details = {
        "architecture": ARCHITECTURE, "activation": "tanh", "optimizer": "Adam", "learning_rate": 0.001,
        "loss_order": LOSS_ORDER, "loss_weights": LOSS_WEIGHTS, "seed": seed,
        "counts": {"physics": 4000, "boundary": 600, "initial": 600, "data": 150, "combined_inputs": 5350},
        "dataset_path": str(dataset_path), "observation_source_split": "train",
        "observation_selection": "75 at t<=2 and 75 at t>2 when available; fill shortages from remaining train rows.",
        "source_row_index_convention": "Zero-based data-row index, excluding the CSV header.",
        "geometry": "unit cube", "alpha": ALPHA, "raw_time_range": [0, T_END],
        "units": "normalized simulation units, not calibrated metres or seconds",
        "network_output": "u=(T-300)/100", "feature_transform": "raw t divided by 10 inside the graph",
        "audit_file_loaded": False,
        "printed_test_loss": "Reuses training points in this setup check; not held-out evaluation.",
    }
    return model, details, selected_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model, details, observations = build_model(args.base_dir, args.dataset, args.seed)
    print("AeroTwin - Week 2 / Day 3")
    for name in LOSS_ORDER:
        print(f"{name.capitalize()} points: {details['counts'][name]}")
    print("Loss order: physics, boundary, initial, data")
    print("Running 10 optimizer steps to check the implementation...")
    before = [parameter.detach().clone() for parameter in model.net.parameters()]
    history, _ = model.train(iterations=10, display_every=10)
    first = np.asarray(history.loss_train[0], dtype=float)
    final = np.asarray(history.loss_train[-1], dtype=float)
    require(first.shape == final.shape == (4,), "Expected four separate losses.")
    require(np.isfinite(first).all() and np.isfinite(final).all(), "Non-finite PINN loss.")
    change = max(float((old - new.detach()).abs().max()) for old, new in zip(before, model.net.parameters()))
    require(np.isfinite(change) and change > 0, "The optimizer must produce a finite weight update.")
    require(all(bool(torch.isfinite(parameter).all()) for parameter in model.net.parameters()),
            "The network contains non-finite parameters.")
    query = np.asarray([[0.5, 0.5, 0.5, 2.0]], dtype=np.float32)
    predicted_u = model.predict(query)
    query_residual = model.predict(query, operator=pde_residual_torch)
    require(predicted_u.shape == query_residual.shape == (1, 1), "Unexpected prediction or residual shape.")
    require(np.isfinite(predicted_u).all() and np.isfinite(query_residual).all(),
            "Prediction or PDE residual is non-finite.")
    report = dict(details, status="PASS", optimizer_steps=10, losses_before=first.tolist(),
                  losses_after=final.tolist(), max_parameter_change=change,
                  diagnostic_query={"x_y_z_t": query[0].tolist(), "predicted_u": float(predicted_u[0, 0]),
                                    "pde_residual": float(query_residual[0, 0]),
                                    "meaning": "Finite-value diagnostic only; not an accuracy or physics-compliance result."},
                  scope="PINN setup check only; full training and independent physics audit are pending.",
                  environment={"python": platform.python_version(), "system": platform.system(),
                               "pytorch": torch.__version__, "deepxde": dde.__version__, "dtype": "float32", "device": "cpu"})
    output = args.base_dir.resolve() / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    (output / "day3_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "day3_loss_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step"] + LOSS_ORDER)
        writer.writerows([step, *losses] for step, losses in zip(history.steps, history.loss_train))
    with (output / "day3_sensor_training_points.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    print("PASS: all four losses are finite and the optimizer updated model weights")
    print("PASS: prediction and PDE residual are finite at a new diagnostic query")
    print("Saved check report, loss history and selected training observations to:", output)
    print(" PINN SETUP PASSED")
    print("Next: full PINN training. This check does not measure final prediction accuracy.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"SETUP ERROR: {error}") from error
