r"""AeroTwin Week 2 / Day 6: export one frozen PINN temperature slice.

Put this file beside audit_pinn.py in C:\Aero twin\backend\week2, then run:
    python export_temperature.py

The saved model consumes raw (x,y,z,t); its own feature transform handles t/10.
This script evaluates a display grid only. It neither trains nor reruns the
Day 5 test/physics audit. Temperatures are exported without clipping.
"""

import os
os.environ["DDE_BACKEND"] = "pytorch"  # Before importing audit_pinn / DeepXDE.

import argparse
import json
import math
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def entry(value, *keys):
    """Read a required report field, with a useful error for incomplete reports."""
    for key in keys:
        require(isinstance(value, dict) and key in value,
                f"Missing report field: {'.'.join(keys)}. Keep the original matching reports.")
        value = value[key]
    return value


def metric(report, *keys):
    value = entry(report, *keys)
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            f"Invalid numerical audit metric: {'.'.join(keys)}.")
    return float(value)


def match_audit(audit, report, training, saved, checkpoint_hash, training_path, helper_path):
    """Compare recorded provenance; do not reopen the dataset or audit CSVs."""
    require(report.get("status") == "AUDIT_FINISHED",
            "Day 5 audit is incomplete. Run python audit_pinn.py before exporting.")
    require(entry(report, "checkpoint", "sha256") == checkpoint_hash,
            "Day 5 audited a different checkpoint. Use its matching Day 4 checkpoint and reports.")
    for key in ("best_validation_step", "architecture", "activation", "format"):
        require(entry(report, "checkpoint", key) == saved[key],
                f"Day 5 checkpoint metadata differs from Day 4: {key}.")
    require(entry(report, "checkpoint", "day4_validation_metrics") == saved["validation_metrics"],
            "Day 5 does not identify the same Day 4 validation metrics.")
    require(entry(report, "provenance", "training_report", "sha256") == audit.file_hash(training_path),
            "The Day 4 training report differs from the report used by Day 5.")
    require(entry(report, "provenance", "audit_script", "sha256") == audit.file_hash(helper_path),
            "audit_pinn.py differs from the script recorded by Day 5. Restore its matching copy.")
    source_hashes = {}
    for name in ("dataset", "heat_physics", "build_pinn", "train_pinn",
                 "collocation_points.csv", "boundary_points.csv", "initial_points.csv"):
        original = entry(training, "source_sha256", name, "sha256")
        audited = entry(report, "provenance", "source_sha256", name, "sha256")
        require(isinstance(original, str) and len(original) == 64
                and all(character in "0123456789abcdef" for character in original)
                and original == audited
                and entry(report, "provenance", "source_sha256", name, "matches_day4") is True,
                f"Day 4 / Day 5 recorded source hashes do not match for {name}.")
        source_hashes[name] = original
    expected = {"alpha": 0.05, "raw_time_range": [0, 10], "input_order": ["x", "y", "z", "t"],
                "temperature_offset": 300.0, "temperature_scale": 100.0,
                "optimizer_created": False, "training_called": False, "weights_frozen": True,
                "network_in_eval_mode": True, "prediction_clipping": False}
    for key, value in expected.items():
        require(entry(report, "configuration", key) == value, f"Day 5 configuration mismatch: {key}.")
    measured = {"test_mae_c": metric(report, "temperature", "test", "mae_c"),
                "test_rmse_c": metric(report, "temperature", "test", "rmse_c"),
                "uniform_pde_rms": metric(report, "physics", "reserved_uniform", "rms"),
                "initial_rmse_c": metric(report, "temperature", "fresh_initial", "rmse_c"),
                "boundary_rmse_c": metric(report, "temperature", "fresh_boundary", "rmse_c")}
    require(measured["test_mae_c"] <= measured["test_rmse_c"] + 1e-10,
            "Day 5 test MAE exceeds its RMSE; report is inconsistent.")
    return measured, source_hashes


def write_atomic_json(path, value, arrays=None, np=None):
    """Verify a temporary JSON file before atomically replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        restored = json.loads(temporary.read_text(encoding="utf-8"))
        if arrays is not None:
            for name, expected in arrays.items():
                actual = np.asarray(restored["fields"][name], dtype=np.float64)
                require(actual.shape == expected.shape and np.isfinite(actual).all()
                        and np.array_equal(actual, expected), f"JSON round-trip changed {name}.")
            # Exact equality of all three arrays establishes a maximum difference of zero.
            require(restored["rendering_checks"]["json_roundtrip_max_abs_difference_c"] == 0.0,
                    "Unexpected round-trip check metadata.")
        require(restored == value, "Saved JSON metadata did not round-trip exactly.")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="week2 folder containing audit_pinn.py (default: this script's folder)")
    parser.add_argument("--checkpoint", type=Path, help="default: BASE/outputs/day4/pinn_model.pth")
    parser.add_argument("--audit-report", type=Path, help="default: BASE/outputs/day5/audit_metrics.json")
    parser.add_argument("--output", type=Path, help="default: BASE/outputs/day6/thermal_slice.json")
    parser.add_argument("--resolution", type=int, default=65, help="odd square-grid size, 3..201 (default: 65)")
    parser.add_argument("--time", type=float, default=0.5, help="raw simulation time, 0..10 (default: 0.5)")
    parser.add_argument("--z", type=float, default=0.5, help="slice position, 0..1 (default: 0.5)")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    require(3 <= args.resolution <= 201 and args.resolution % 2 == 1,
            "--resolution must be an odd integer from 3 through 201, so x=y=0.5 is sampled exactly.")
    require(math.isfinite(args.time) and 0 <= args.time <= 10, "--time must be finite and in [0,10].")
    require(math.isfinite(args.z) and 0 <= args.z <= 1, "--z must be finite and in [0,1].")
    require(args.batch_size > 0, "--batch-size must be positive.")
    base = args.base_dir.expanduser().resolve()
    checkpoint = (args.checkpoint or base / "outputs/day4/pinn_model.pth").expanduser().resolve()
    report_path = (args.audit_report or base / "outputs/day5/audit_metrics.json").expanduser().resolve()
    output = (args.output or base / "outputs/day6/thermal_slice.json").expanduser().resolve()
    summary_path = base / "outputs/day6/export_summary.json"
    helper_path = base / "audit_pinn.py"
    training_path = checkpoint.parent / "training_metrics.json"
    for path, day, command in ((checkpoint, 4, "train_pinn.py"), (training_path, 4, "train_pinn.py"),
                               (report_path, 5, "audit_pinn.py"), (helper_path, 5, "audit_pinn.py")):
        if not path.is_file():
            raise FileNotFoundError(f"Required Day {day} file is missing: {path}\n"
                                    f"Keep the Day {day} files in your week2 folder and run python {command}.")
    require(output.suffix.lower() == ".json" and output not in
            {checkpoint, training_path, report_path, helper_path, summary_path},
            "--output must be a separate .json file, not an input or export_summary.json.")
    require(not any(output.is_relative_to(base / f"outputs/day{day}") for day in (4, 5)),
            "Keep the Day 4 and Day 5 folders unchanged; choose a Day 6 or frontend output path.")
    sys.path.insert(0, str(base))
    import audit_pinn as audit
    require(Path(audit.__file__).resolve() == helper_path, "Could not import audit_pinn.py from --base-dir.")
    np, torch, dde = audit.np, audit.torch, audit.dde
    torch.set_default_device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dde.config.set_default_float("float32")
    checkpoint_hash = audit.file_hash(checkpoint)
    net, saved, training, training_path = audit.load_checkpoint_and_report(checkpoint)
    report = audit.read_json(report_path, "Day 5 audit report")
    report_hash = audit.file_hash(report_path)
    measured, source_hashes = match_audit(audit, report, training, saved, checkpoint_hash,
                                        training_path, helper_path)
    require(not net.training and all(not p.requires_grad and p.device.type == "cpu"
                                    and p.dtype == torch.float32 for p in net.parameters()),
            "The loaded model must be frozen, in evaluation mode, on CPU in float32.")

    n = args.resolution
    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
    xx, yy = np.meshgrid(grid, grid, indexing="xy")
    # Row 0 is y=0. x changes fastest: index = iy * nx + ix.
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(n * n, args.z), np.full(n * n, args.time)))
    predicted = audit.OFFSET + audit.SCALE * audit.predict_u(net, points, args.batch_size)
    reference = audit.OFFSET + audit.SCALE * audit.exact_u_numpy(points)
    errors = np.abs(predicted - reference)
    arrays = {"predicted_temperature_c": predicted, "reference_temperature_c": reference,
              "absolute_error_c": errors}
    require(all(values.shape == (n * n,) and np.isfinite(values).all() for values in arrays.values()),
            "Export stopped: each field must contain one finite value per grid point.")
    center = (n // 2) * n + n // 2
    require(np.array_equal(points[center], [0.5, 0.5, args.z, args.time]), "Center coordinate/order check failed.")
    center_formula = 300.0 + 100.0 * math.sin(math.pi * args.z) * math.exp(-3 * math.pi ** 2 * 0.05 * args.time)
    require(abs(float(reference[center]) - center_formula) <= 1e-10,
            "Center analytical-reference check failed (a code check, not a model-quality threshold).")
    stats = {"point_count": n * n, "predicted_min_c": float(predicted.min()),
             "predicted_max_c": float(predicted.max()), "reference_min_c": float(reference.min()),
             "reference_max_c": float(reference.max()), "slice_mae_c": float(errors.mean()),
             "slice_rmse_c": float(np.sqrt(np.mean(errors ** 2))), "slice_max_abs_error_c": float(errors.max()),
             "below_temperature_range_count": int(np.count_nonzero(predicted < 300)),
             "above_temperature_range_count": int(np.count_nonzero(predicted > 400))}
    checks = {"center_index": center, "center_coordinates": points[center].tolist(),
              "center_predicted_c": float(predicted[center]), "center_reference_c": float(reference[center]),
              "center_absolute_error_c": float(errors[center]), "point_order": "index = iy * nx + ix",
              "json_roundtrip_max_abs_difference_c": 0.0}
    timestamp = datetime.now(timezone.utc).isoformat()
    payload = {"schema_version": "aerotwin.thermal-slice.v1", "generated_at_utc": timestamp,
               "problem": {"geometry": "unit_cube", "spatial_unit": "normalized simulation units",
                           "time_unit": "normalized simulation units", "temperature_unit": "degC",
                           "alpha": 0.05, "temperature_offset": 300, "temperature_scale": 100},
               "slice": {"axis": "z", "value": args.z, "time": args.time, "nx": n, "ny": n,
                         "order": "y_major_x_fastest", "x": grid.tolist(), "y": grid.tolist()},
               "fields": {name: values.tolist() for name, values in arrays.items()},
               "color_ranges": {"temperature_c": [300, 400], "absolute_error_c": [0, float(errors.max()) or 1]},
               "summary": stats,
               "model": {"checkpoint_sha256": checkpoint_hash, "best_validation_step": saved["best_validation_step"]},
               "audit": {"status": "AUDIT_FINISHED", "checkpoint_sha256": checkpoint_hash,
                         "report_sha256": report_hash, **measured,
                         "quality_statement": "Numerical audit completed; no engineering acceptance threshold supplied."},
               "rendering_checks": checks}
    require(audit.file_hash(checkpoint) == checkpoint_hash and audit.file_hash(report_path) == report_hash,
            "An input changed during export; rerun with unchanged matching files.")
    write_atomic_json(output, payload, arrays, np)
    summary = {"status": "EXPORT_FINISHED", "generated_at_utc": timestamp, "output_file": str(output),
               "checkpoint_sha256": checkpoint_hash, "audit_report_sha256": report_hash,
               "recorded_source_sha256": source_hashes, "point_count": n * n, "nx": n, "ny": n,
               "raw_time": args.time, "z": args.z, "summary": stats, "rendering_checks": checks,
               "center_reference_formula_c": center_formula, "training_called": False,
               "test_or_audit_evaluated": False, "prediction_clipping": False,
               "environment": {"python": platform.python_version(), "system": platform.system(),
                               "numpy": str(np.__version__), "pytorch": str(torch.__version__),
                               "deepxde": str(dde.__version__), "device": "cpu", "model_dtype": "float32",
                               "torch_threads": torch.get_num_threads()}}
    write_atomic_json(summary_path, summary)
    print(f"Exported {n} x {n} = {n*n} points, z={args.z:g}, raw t={args.time:g}.")
    print("Coordinates/time: normalized simulation units; time is not seconds. Temperature: C.")
    print(f"Slice MAE={stats['slice_mae_c']:.6f} C; RMSE={stats['slice_rmse_c']:.6f} C.")
    print(f"Center reference={reference[center]:.6f} C; PINN={predicted[center]:.6f} C.")
    print("All three field arrays survived JSON reload exactly; predictions were not clipped.")
    print(payload["audit"]["quality_statement"])
    print("Export folder:", output.parent)
    print("Slice file:", output)
    print("Summary:", summary_path)
    print("WEEK 2 - DAY 6 EXPORT FINISHED")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"EXPORT ERROR: {error}") from error
