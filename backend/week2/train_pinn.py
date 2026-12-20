r"""AeroTwin Week 2 / Day 4: train and save the temperature PINN.

Place beside build_pinn.py and heat_physics.py in:
    C:\Aero twin\backend\week2
Run in your working Week 2 Python environment:
    python train_pinn.py

Default: up to 3,000 Adam steps, with separate validation every 100 steps.
Selects the best checkpoint by validation RMSE. Audit/test data are not evaluated.
The checkpoint is for inference, not exact optimizer-state training resumption.
"""

import os
os.environ["DDE_BACKEND"] = "pytorch"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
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
        f"Missing package: {error.name}. Use the Python environment that passed Day 3."
    ) from error


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_validation(path, training_x):
    """Select only validation labels; retain original zero-based CSV row IDs."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ["x", "y", "z", "t", "temperature", "split"]
        require(set(fields) <= set(reader.fieldnames or []), "Original six-column dataset is required.")
        selected = [(i, row) for i, row in enumerate(reader)
                    if row["split"].strip().lower() == "validation"]
    require(bool(selected), "No rows with split=validation were found.")
    numbers = np.asarray([[float(row[key]) for key in fields[:5]]
                          for _, row in selected], dtype=np.float64)
    require(np.isfinite(numbers).all(), "Validation data contains invalid numeric values.")
    require(np.all((numbers[:, :3] >= 0) & (numbers[:, :3] <= 1)), "Invalid validation coordinates.")
    require(np.all((numbers[:, 3] >= 0) & (numbers[:, 3] <= 10)), "Validation requires raw time in [0,10].")
    require(np.all((numbers[:, 4] >= 300 - 1e-6) & (numbers[:, 4] <= 400 + 1e-6)), "Unexpected validation temperatures.")
    x = numbers[:, :4].astype(np.float32)
    coordinates = {tuple(row) for row in x}
    require(len(coordinates) == len(x), "Duplicate validation coordinates.")
    require(not coordinates.intersection(tuple(row) for row in training_x.astype(np.float32)),
            "Validation coordinates overlap the current training inputs.")
    return x, numbers[:, 4], [int(index) for index, _ in selected]


def temperature_metrics(actual, predicted, inputs):
    error = predicted - actual
    result = {"count": int(len(actual)), "mae_c": float(np.mean(np.abs(error))),
              "rmse_c": float(np.sqrt(np.mean(error ** 2))),
              "max_abs_error_c": float(np.max(np.abs(error)))}
    for name, mask in (("high_temperature", actual >= 330), ("early_time", inputs[:, 3] <= 2)):
        count = int(np.count_nonzero(mask))
        result[f"{name}_count"] = count
        result[f"{name}_mae_c"] = float(np.mean(np.abs(error[mask]))) if count else None
        result[f"{name}_rmse_c"] = float(np.sqrt(np.mean(error[mask] ** 2))) if count else None
    return result


class ValidationMonitor(dde.callbacks.Callback):
    """Separate validation determines selection; DeepXDE's Test loss does not."""

    def __init__(self, inputs, actual, every, patience, min_steps, offset, scale):
        super().__init__()
        self.inputs, self.actual = inputs, actual
        self.every, self.patience, self.min_steps = every, patience, min_steps
        self.offset, self.scale = offset, scale
        self.rows, self.best_state = [], None
        self.best_rmse, self.best_step, self.last_step = float("inf"), None, None
        self.wait, self.early_stopped = 0, False

    def evaluate(self):
        step = int(self.model.train_state.step)
        if step == self.last_step:
            return
        current_losses = np.asarray(self.model.train_state.loss_train, dtype=float)
        require(current_losses.shape == (4,) and np.isfinite(current_losses).all(),
                "Non-finite PINN loss component; training stopped.")
        prediction = np.asarray(self.model.predict(self.inputs), dtype=np.float64).reshape(-1)
        require(np.isfinite(prediction).all(), "Non-finite validation prediction; training stopped.")
        metrics = temperature_metrics(self.actual, self.offset + self.scale * prediction, self.inputs)
        improved = metrics["rmse_c"] < self.best_rmse
        if improved:
            self.best_rmse, self.best_step = metrics["rmse_c"], step
            self.best_state = {key: value.detach().cpu().clone()
                               for key, value in self.model.net.state_dict().items()}
            self.wait = 0
        elif step > 0:
            self.wait += 1
        self.rows.append(dict(step=step, **metrics, learning_rate=float(self.model.opt.param_groups[0]["lr"]),
                              selected_as_best=bool(improved)))
        self.last_step = step
        print(f"VALIDATION step {step}: MAE={metrics['mae_c']:.4f} C | "
              f"RMSE={metrics['rmse_c']:.4f} C | best step={self.best_step}", flush=True)
        if step >= self.min_steps and self.wait >= self.patience:
            self.model.stop_training = True
            self.early_stopped = True
            print("Early stopping: validation RMSE has stopped improving.", flush=True)

    def on_train_begin(self):
        self.evaluate()

    def on_epoch_end(self):
        if int(self.model.train_state.step) % self.every == 0:
            self.evaluate()

    def on_train_end(self):
        self.evaluate()


def reload_check(path, inputs, expected_u, expected_config, pde_residual):
    """Reload only tensors/primitives and check normalization plus derivatives."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("architecture", "activation", "input_order", "input_time_scale",
                "temperature_offset", "temperature_scale", "alpha"):
        require(saved[key] == expected_config[key], f"Checkpoint metadata mismatch: {key}")
    require(saved["input_time_scale"] > 0 and saved["temperature_scale"] > 0,
            "Checkpoint normalization scales must be positive.")
    net = dde.nn.FNN(saved["architecture"], saved["activation"], "Glorot normal")
    net = net.to(device="cpu", dtype=torch.float32)
    # Reconstruct scaling from saved metadata, rather than a hard-coded helper.
    net.apply_feature_transform(lambda raw: torch.cat(
        (raw[:, :3], raw[:, 3:4] / saved["input_time_scale"]), dim=1
    ))
    net.load_state_dict(saved["model_state_dict"])
    net.eval()
    with torch.no_grad():
        loaded_u = net(torch.tensor(inputs, dtype=torch.float32, device="cpu")).cpu().numpy()
    difference = float(np.max(np.abs(loaded_u - expected_u)))
    require(np.isfinite(difference) and difference <= 1e-6, "Checkpoint reload predictions differ.")
    query = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.3, 0.6, 0.4, 3.0]],
                         dtype=torch.float32, requires_grad=True, device="cpu")
    residual = pde_residual(query, net(query))
    require(bool(torch.isfinite(residual).all()), "Non-finite derivative after checkpoint reload.")
    return {"max_prediction_difference_u": difference, "tolerance_u": 1e-6,
            "diagnostic_residuals": residual.detach().cpu().numpy().reshape(-1).tolist(),
            "meaning": "Reload and finite-derivative checks only; not a physics audit."}


def make_plots(output, loss_rows, validation_rows, actual, predicted, best_step):
    plt.rcParams.update({"font.size": 10})
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    for name in ("physics", "boundary", "initial", "data"):
        axes[0].plot([row["step"] for row in loss_rows],
                     np.maximum([row[name] for row in loss_rows], 1e-15), label=name)
    axes[0].set(xlabel="Optimizer step", ylabel="Normalized loss component", yscale="log",
                title="Training losses")
    axes[0].legend()
    axes[1].plot([row["step"] for row in validation_rows],
                 [row["rmse_c"] for row in validation_rows], color="#1e7d9f", label="Validation RMSE")
    axes[1].axvline(best_step, color="#d46f24", linestyle="--", label=f"Selected step {best_step}")
    axes[1].set(xlabel="Optimizer step", ylabel="RMSE (degrees C)", title="Separate validation")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.savefig(output / "loss_curves.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6.5, 6), layout="constrained")
    low, high = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
    if high - low < 1e-6:
        low, high = low - 0.5, high + 0.5
    axis.scatter(actual, predicted, s=16, alpha=0.5, color="#247da5")
    axis.plot([low, high], [low, high], "k--", label="Identity line")
    axis.set(xlabel="Actual temperature (degrees C)", ylabel="Predicted temperature (degrees C)",
             title=f"Validation predictions | selected step {best_step}", xlim=(low, high), ylim=(low, high))
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(output / "validation_predictions.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10, help="Validation checks without improvement")
    parser.add_argument("--min-steps", type=int, default=1000)
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    require(args.iterations > 0 and args.eval_every > 0 and args.patience > 0,
            "Iterations, evaluation interval and patience must be positive.")
    require(args.min_steps >= 0 and args.seed >= 0, "Minimum steps and seed must be non-negative.")
    base = args.base_dir.resolve()
    sys.path.insert(0, str(base))
    try:
        import build_pinn
        import heat_physics
    except ModuleNotFoundError as error:
        raise ValueError("Keep build_pinn.py and heat_physics.py in the week2 folder.") from error
    model, details, observations = build_pinn.build_model(base, args.dataset, args.seed)
    dataset = Path(details["dataset_path"])
    validation_x, validation_t, row_ids = load_validation(dataset, model.data.train_x)
    # Replace the fresh Day 3 optimizer to add a documented learning-rate schedule.
    model.compile("adam", lr=1e-3, decay=("step", 1000, 0.5), loss_weights=details["loss_weights"])
    output = args.output_dir.resolve() if args.output_dir else base / "outputs" / "day4"
    output.mkdir(parents=True, exist_ok=True)
    source_paths = {"dataset": dataset, "heat_physics": Path(heat_physics.__file__),
                    "build_pinn": Path(build_pinn.__file__), "train_pinn": Path(__file__).resolve()}
    for name in ("collocation_points.csv", "boundary_points.csv", "initial_points.csv"):
        source_paths[name] = base / "collocation" / name
    hashes = {name: {"file": str(path), "sha256": file_hash(path)} for name, path in source_paths.items()}
    monitor = ValidationMonitor(validation_x, validation_t, args.eval_every, args.patience,
                                args.min_steps, heat_physics.OFFSET, heat_physics.SCALE)
    print("AeroTwin - Week 2 / Day 4", flush=True)
    print(f"Training observations: {len(observations)} | Separate validation rows: {len(row_ids)}", flush=True)
    print(f"Maximum steps: {args.iterations} | Validation interval: {args.eval_every}", flush=True)
    print("Use VALIDATION messages for selection; DeepXDE's Test loss reuses training inputs.", flush=True)
    start = time.perf_counter()
    history, _ = model.train(iterations=args.iterations, display_every=args.eval_every, callbacks=[monitor])
    elapsed = time.perf_counter() - start
    completed = int(model.train_state.step)
    require(monitor.best_state is not None, "No valid validation checkpoint was found.")
    require(all(bool(torch.isfinite(value).all()) for value in monitor.best_state.values()),
            "The selected checkpoint contains non-finite parameters.")
    model.net.load_state_dict(monitor.best_state)
    best_u = np.asarray(model.predict(validation_x), dtype=np.float32)
    predicted_t = heat_physics.OFFSET + heat_physics.SCALE * best_u.astype(np.float64).reshape(-1)
    require(np.isfinite(predicted_t).all(), "Non-finite selected-checkpoint prediction.")
    metrics = temperature_metrics(validation_t, predicted_t, validation_x)
    environment = {"python": platform.python_version(), "system": platform.system(),
                   "pytorch": str(torch.__version__), "deepxde": str(dde.__version__),
                   "numpy": str(np.__version__), "dtype": "float32", "device": "cpu"}
    checkpoint = {
        "format": "aerotwin_pinn_v1", "purpose": "inference_only; optimizer state is not included",
        "model_state_dict": monitor.best_state, "architecture": details["architecture"], "activation": "tanh",
        "input_order": ["x", "y", "z", "t"], "feature_transform": "divide raw t by 10 inside network",
        "input_time_scale": float(heat_physics.T_END), "temperature_offset": float(heat_physics.OFFSET),
        "temperature_scale": float(heat_physics.SCALE), "alpha": float(heat_physics.ALPHA),
        "units": details["units"], "seed": args.seed, "best_validation_step": int(monitor.best_step),
        "validation_metrics": metrics, "environment": environment,
    }
    checkpoint_path = output / "pinn_model.pth"
    torch.save(checkpoint, checkpoint_path)
    reloaded = reload_check(checkpoint_path, validation_x, best_u,
                            checkpoint, heat_physics.pde_residual_torch)
    losses = []
    for step, values in zip(history.steps, history.loss_train):
        values = np.asarray(values, dtype=float)
        require(values.shape == (4,) and np.isfinite(values).all(), "Invalid training-loss history.")
        losses.append(dict(step=int(step), **dict(zip(details["loss_order"], values.tolist()))))
    write_rows(output / "training_loss.csv", losses, ["step"] + details["loss_order"])
    write_rows(output / "validation_history.csv", monitor.rows, list(monitor.rows[0]))
    predictions = [dict(source_row_index=index, **dict(zip(["x", "y", "z", "t"], point.tolist())),
                        actual_temperature=float(actual), predicted_temperature=float(predicted),
                        error_c=float(predicted - actual), absolute_error_c=float(abs(predicted - actual)))
                   for index, point, actual, predicted in zip(row_ids, validation_x, validation_t, predicted_t)]
    write_rows(output / "validation_predictions.csv", predictions, list(predictions[0]))
    report = {
        "status": "TRAINING_FINISHED", "model_selection": "Minimum separately measured validation RMSE",
        "best_validation_step": int(monitor.best_step), "completed_steps": completed,
        "maximum_requested_steps": args.iterations,
        "early_stopped": bool(monitor.early_stopped and completed < args.iterations),
        "elapsed_training_seconds": float(elapsed), "validation": metrics,
        "validation_note": "Used for checkpoint selection; not an untouched test result.",
        "training_configuration": details, "learning_rate_schedule": {"initial": 0.001, "step_size": 1000, "gamma": 0.5},
        "evaluation_every_steps": args.eval_every, "patience_checks": args.patience, "minimum_steps": args.min_steps,
        "selected_training_source_row_ids": [int(row["source_row_index"]) for row in observations],
        "validation_source_row_ids": row_ids, "source_row_index_convention": "Zero-based data row, excluding header",
        "source_sha256": hashes, "checkpoint_reload": reloaded, "environment": environment,
        "audit_points_evaluated": False, "test_split_evaluated": False,
        "checkpoint": {"file": "pinn_model.pth", "purpose": "inference_only", "optimizer_state_included": False},
        "limitations": ["Synthetic cube experiment, not real turbine-blade validation.",
                        "Finite diagnostics do not establish physics compliance; Day 5 audit remains pending.",
                        "Validation metrics should not be labeled test accuracy or compared directly to a different test split."],
    }
    write_json(output / "training_metrics.json", report)
    make_plots(output, losses, monitor.rows, validation_t, predicted_t, monitor.best_step)
    print(f"\nSelected step: {monitor.best_step} of {completed} completed steps", flush=True)
    print(f"Selected validation MAE: {metrics['mae_c']:.4f} C", flush=True)
    print(f"Selected validation RMSE: {metrics['rmse_c']:.4f} C", flush=True)
    print("Checkpoint reload: PASS", flush=True)
    print("Saved model, validation results and plots to:", output, flush=True)
    print("WEEK 2 - DAY 4 TRAINING FINISHED", flush=True)
    print("Next: independently evaluate temperature errors and physics residuals.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"TRAINING ERROR: {error}") from error
