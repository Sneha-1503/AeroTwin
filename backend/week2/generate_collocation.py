"""AeroTwin - Week 2  generate points for heat-equation training.


The script writes its own `collocation` folder next to this file.
It generates coordinates and known initial/boundary constraints, not sensor data.
The cube and time use normalized simulation units, matching the Week 1 dataset.
"""

import argparse
import csv
import json
from pathlib import Path

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing package: {error.name}. Run in your working Python environment:\n"
        "python -m pip install numpy matplotlib"
    ) from error


N_INTERIOR = 4000
N_PER_FACE = 100
N_INITIAL = 600
N_AUDIT = 2000
T_END = 10.0
T_EARLY = 2.0
EPS = 1e-6
ALPHA = 0.05
OFFSET = 300.0
SCALE = 100.0


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def spatial_points(rng, count):
    """Points strictly inside the cube, so face labels are unambiguous."""
    return rng.uniform(EPS, 1.0 - EPS, size=(count, 3))


def mixed_times(rng, count):
    """Half full-interval samples, half extra early-time samples.

    This intentionally emphasizes early cooling. It is not a uniform time
    distribution. Half of the points span the full interval, so late times
    remain represented too.
    """
    early_count = count // 2
    times = np.concatenate((
        rng.uniform(EPS, T_END, size=count - early_count),
        rng.uniform(EPS, T_EARLY, size=early_count),
    ))
    rng.shuffle(times)
    return times


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def make_plot(interior, boundary, output_path):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    figure = plt.figure(figsize=(11.5, 4.8), layout="constrained")
    spatial = figure.add_subplot(1, 2, 1, projection="3d")
    # Deterministic subsample only for readability; CSV includes every point.
    visible = interior[::5]
    cloud = spatial.scatter(
        visible[:, 0], visible[:, 1], visible[:, 2],
        c=visible[:, 3], cmap="viridis", vmin=0, vmax=T_END,
        s=8, alpha=0.65,
    )
    spatial.scatter(
        boundary[::5, 0], boundary[::5, 1], boundary[::5, 2],
        color="#d86a25", marker="x", s=13, alpha=0.75,
        label="Boundary sample",
    )
    spatial.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1),
                xlabel="x", ylabel="y", zlabel="z")
    spatial.set_title("Cube coordinates (display subset)")
    spatial.set_box_aspect((1, 1, 1))
    spatial.legend(loc="upper left", fontsize=8)
    bar = figure.colorbar(cloud, ax=spatial, shrink=0.68, pad=0.05)
    bar.set_label("Time t (simulation units)")

    time_axis = figure.add_subplot(1, 2, 2)
    time_axis.hist(interior[:, 3], bins=np.linspace(0, T_END, 21),
                   color="#2377a4", edgecolor="white")
    time_axis.axvline(T_EARLY, color="#d86a25", linestyle="--", linewidth=1.6,
                      label="Extra sampling: t < 2")
    time_axis.set(xlabel="Time t (simulation units)", ylabel="Interior point count",
                  title="4,000 interior training points", xlim=(0, T_END))
    time_axis.legend(fontsize=9)
    time_axis.grid(axis="y", alpha=0.2)
    figure.suptitle("AeroTwin | Week 2 - Collocation points", fontsize=15)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026,
                        help="Base random seed (default: 2026)")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "collocation")
    args = parser.parse_args()
    ensure(args.seed >= 0, "Seed must be non-negative.")

    # Separate random streams for training points, constraints, and audit points.
    streams = np.random.SeedSequence(args.seed).spawn(4)
    interior_rng, boundary_rng, initial_rng, audit_rng = [
        np.random.default_rng(stream) for stream in streams
    ]

    interior = np.column_stack((
        spatial_points(interior_rng, N_INTERIOR),
        mixed_times(interior_rng, N_INTERIOR),
    ))

    face_arrays = []
    face_names = []
    for axis, axis_name in enumerate(("x", "y", "z")):
        for face in (0.0, 1.0):
            xyz = spatial_points(boundary_rng, N_PER_FACE)
            xyz[:, axis] = face
            face_arrays.append(np.column_stack((xyz, mixed_times(boundary_rng, N_PER_FACE))))
            face_names.extend([f"{axis_name}={int(face)}"] * N_PER_FACE)
    boundary = np.vstack(face_arrays)

    initial = np.column_stack((
        spatial_points(initial_rng, N_INITIAL),
        np.zeros(N_INITIAL),
    ))
    initial_u = np.prod(np.sin(np.pi * initial[:, :3]), axis=1)
    initial_temperature = OFFSET + SCALE * initial_u

    # Reserve these uniformly sampled coordinates for a future physics audit.
    # Do not feed them to training, checkpoint selection, or tuning.
    audit = np.column_stack((
        spatial_points(audit_rng, N_AUDIT),
        audit_rng.uniform(EPS, T_END, size=N_AUDIT),
    ))

    ensure(interior.shape == (4000, 4), "Wrong interior shape.")
    ensure(boundary.shape == (600, 4), "Wrong boundary shape.")
    ensure(initial.shape == (600, 4), "Wrong initial shape.")
    ensure(audit.shape == (2000, 4), "Wrong audit shape.")
    for name, points in (("interior", interior), ("boundary", boundary),
                         ("initial", initial), ("audit", audit)):
        ensure(np.isfinite(points).all(), f"Non-finite {name} points.")
        ensure(np.all((points[:, :3] >= 0) & (points[:, :3] <= 1)),
               f"Spatial coordinates outside the cube: {name}")
        ensure(np.all((points[:, 3] >= 0) & (points[:, 3] <= T_END)),
               f"Time outside the interval: {name}")
        ensure(len(np.unique(points, axis=0)) == len(points), f"Duplicate {name} rows.")
    ensure(np.all((interior[:, :3] > 0) & (interior[:, :3] < 1)),
           "Interior points must be inside the cube.")
    ensure(np.all(interior[:, 3] > 0), "Interior points must be after t=0.")
    on_face = (boundary[:, :3] == 0) | (boundary[:, :3] == 1)
    ensure(np.all(on_face.sum(axis=1) == 1), "Each boundary point must belong to one face.")
    ensure(np.all(initial[:, 3] == 0), "Initial points must have t=0.")
    ensure(np.all((initial_u >= 0) & (initial_u <= 1)), "Invalid initial target.")
    train_rows = {tuple(row) for row in np.vstack((interior, boundary, initial))}
    ensure(not any(tuple(row) in train_rows for row in audit), "Audit/training overlap.")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    coords = ["x", "y", "z", "t"]
    write_csv(output / "collocation_points.csv", coords, interior)
    write_csv(output / "boundary_points.csv", coords + ["temperature", "u", "face"],
              ((*point, OFFSET, 0.0, face) for point, face in zip(boundary, face_names)))
    write_csv(output / "initial_points.csv", coords + ["temperature", "u"],
              ((*point, temp, u) for point, temp, u in
               zip(initial, initial_temperature, initial_u)))
    write_csv(output / "audit_points.csv", coords, audit)
    make_plot(interior, boundary, output / "collocation_points.png")

    summary = {
        "status": "PASS",
        "seed": args.seed,
        "numpy_version": np.__version__,
        "geometry": "unit cube; not blade geometry",
        "coordinate_order": coords,
        "coordinate_units": "normalized synthetic simulation units; not calibrated SI units",
        "spatial_range": [0, 1],
        "time_range": [0, T_END],
        "alpha": ALPHA,
        "temperature_normalization": "u = (temperature - 300) / 100",
        "counts": {"interior": len(interior), "boundary": len(boundary),
                   "initial": len(initial), "training_total": len(train_rows),
                   "reserved_audit": len(audit)},
        "boundary_per_face": {name: face_names.count(name) for name in sorted(set(face_names))},
        "interior_and_boundary_time_sampling": {
            "full_interval_fraction": 0.5, "full_interval": [0, T_END],
            "extra_early_fraction": 0.5, "extra_early_interval": [0, T_EARLY],
            "meaning": "Nonuniform sampling intentionally emphasizes early cooling.",
        },
        "interior_count_t_less_than_2": int(np.sum(interior[:, 3] < T_EARLY)),
        "audit_sampling": "Separate random stream, uniform over the space-time domain.",
        "audit_overlap_with_generated_training_rows": 0,
        "labels": {
            "collocation_points.csv": "Coordinates only; PDE loss needs no temperature labels.",
            "boundary_points.csv": "Prescribed boundary condition T=300, u=0.",
            "initial_points.csv": "Prescribed initial condition u=sin(pi*x)*sin(pi*y)*sin(pi*z).",
            "audit_points.csv": "Reserved coordinates only; not for training or model selection.",
        },
        "limitations": [
            "Generated coordinates and prescribed conditions are not measured sensor observations.",
            "No trained model or model accuracy is produced by this script.",
            "Zero audit overlap is checked against this generation's training rows only.",
            "Finite-point physics audits cannot establish exact global PDE satisfaction.",
        ],
    }
    (output / "collocation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("AeroTwin -")
    print(f"Interior collocation points: {len(interior)}")
    print(f"Boundary points: {len(boundary)} (100 per cube face)")
    print(f"Initial-condition points: {len(initial)}")
    print(f"Reserved audit points: {len(audit)}")
    print("PASS: coordinate ranges, initial conditions, face counts and duplicate checks")
    print("PASS: reserved audit points have no exact overlap with generated training rows")
    print("Saved CSVs, sampling plot and summary to:", output)
    print("POINT GENERATION PASSED")
    print("Next: connect these points to the PINN losses and train the model.")


if __name__ == "__main__":
    main()
