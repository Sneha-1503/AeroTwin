"""AeroTwin Week 2 / Day 1: setup, derivatives, and tiny training check.

Run: python check_week2.py
This checks the implementation; it does not train a usable temperature model.
"""

import os

# Select the backend BEFORE importing DeepXDE.
os.environ["DDE_BACKEND"] = "pytorch"

import json
import platform
from pathlib import Path

try:
    import numpy as np
    import torch
    import deepxde as dde
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing package: {error.name}. In your Week 1 Python environment, run:\n"
        "python -m pip install -r requirements_week2.txt"
    ) from error

from heat_physics import (
    ALPHA,
    OFFSET,
    SCALE,
    T_END,
    exact_u_numpy,
    exact_u_torch,
    initial_u_numpy,
    normalize_features,
    pde_residual_deepxde,
    pde_residual_torch,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_reference_operator():
    """Verify derivatives against a known solution and a wrong solution."""
    rng = np.random.default_rng(42)
    raw_points = rng.uniform(0.0, 1.0, size=(512, 4))
    raw_points[:, 3] *= T_END
    inputs = torch.tensor(raw_points, dtype=torch.float64, requires_grad=True)

    residual = pde_residual_torch(inputs, exact_u_torch(inputs))
    require(bool(torch.isfinite(residual).all()), "Non-finite reference residual.")
    max_residual = float(residual.detach().abs().max())
    rms_residual = float(residual.detach().square().mean().sqrt())
    require(max_residual < 1e-10, "The analytical heat-equation check failed.")

    # Cross-check explicit PyTorch derivatives against DeepXDE's helpers.
    dde_inputs = torch.tensor(raw_points, dtype=torch.float64, requires_grad=True)
    dde_residual = pde_residual_deepxde(dde_inputs, exact_u_torch(dde_inputs))
    difference = float((dde_residual.detach() - residual.detach()).abs().max())
    require(difference < 1e-10, "PyTorch and DeepXDE residuals disagree.")
    dde.grad.clear()

    # Negative control: adding 0.01*t must produce residual 0.01, not zero.
    wrong_inputs = torch.tensor(raw_points, dtype=torch.float64, requires_grad=True)
    wrong_u = exact_u_torch(wrong_inputs) + 0.01 * wrong_inputs[:, 3:4]
    wrong_residual = pde_residual_torch(wrong_inputs, wrong_u)
    control_error = float((wrong_residual.detach() - 0.01).abs().max())
    require(control_error < 1e-10, "The deliberately wrong field was not detected.")

    initial_points = raw_points[:64].copy()
    initial_points[:, 3] = 0.0
    initial_error = float(np.max(np.abs(
        exact_u_numpy(initial_points) - initial_u_numpy(initial_points)
    )))

    faces = []
    for axis in range(3):
        for face in (0.0, 1.0):
            points = raw_points[:32].copy()
            points[:, axis] = face
            faces.append(points)
    boundary_error = float(np.max(np.abs(exact_u_numpy(np.vstack(faces)))))
    require(initial_error < 1e-10, "Initial-condition check failed.")
    require(boundary_error < 1e-10, "Boundary-condition check failed.")

    print("PASS: analytical heat-equation residual")
    print(f"      maximum absolute residual = {max_residual:.3e}")
    print("PASS: PyTorch and DeepXDE derivatives agree")
    print("PASS: deliberately incorrect field produces a nonzero residual")
    print("PASS: analytical initial and boundary conditions")

    return {
        "points": len(raw_points),
        "max_abs_residual": max_residual,
        "rms_residual": rms_residual,
        "torch_vs_deepxde_max_abs_difference": difference,
        "negative_control_expected_residual": 0.01,
        "negative_control_max_abs_error": control_error,
        "initial_max_abs_error_u": initial_error,
        "boundary_max_abs_error_u": boundary_error,
        "tolerance": 1e-10,
        "meaning": "Tests the analytical reference and derivative implementation, not a trained PINN.",
    }


def check_tiny_training_run():
    """Take ten optimizer steps to test the complete DeepXDE/PyTorch path."""
    space = dde.geometry.Cuboid([0, 0, 0], [1, 1, 1])
    time = dde.geometry.TimeDomain(0, T_END)
    domain = dde.geometry.GeometryXTime(space, time)

    boundary = dde.icbc.DirichletBC(
        domain,
        lambda points: np.zeros((len(points), 1)),
        lambda _, on_boundary: on_boundary,
    )
    initial = dde.icbc.IC(
        domain,
        initial_u_numpy,
        lambda _, on_initial: on_initial,
    )

    # A deliberately tiny dataset for a CPU setup check, not full training.
    data = dde.data.TimePDE(
        domain,
        pde_residual_torch,
        [boundary, initial],
        num_domain=32,
        num_boundary=12,
        num_initial=16,
        train_distribution="pseudo",
    )
    net = dde.nn.FNN([4, 16, 16, 1], "tanh", "Glorot normal")
    # Raw time enters the PDE. Time scaling happens inside the network.
    net.apply_feature_transform(normalize_features)
    starting_parameters = [parameter.detach().clone() for parameter in net.parameters()]

    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)
    history, _ = model.train(iterations=10, display_every=10)
    losses = np.asarray(history.loss_train[-1], dtype=float)
    require(np.isfinite(losses).all(), "Non-finite loss in the training check.")
    parameter_change = max(
        float((old - new.detach()).abs().max())
        for old, new in zip(starting_parameters, net.parameters())
    )
    require(parameter_change > 0, "The optimizer did not update the parameters.")

    sample = np.array([[0.5, 0.5, 0.5, 2.0]], dtype=np.float64)
    sample_u = model.predict(sample)
    sample_residual = model.predict(sample, operator=pde_residual_torch)
    require(sample_u.shape == (1, 1), "Unexpected prediction shape.")
    require(sample_residual.shape == (1, 1), "Unexpected PDE residual shape.")
    require(np.isfinite(sample_u).all(), "Non-finite prediction.")
    require(np.isfinite(sample_residual).all(), "Non-finite learned residual.")

    print("PASS: 10-step DeepXDE/PyTorch training check")
    return {
        "iterations": 10,
        "architecture": [4, 16, 16, 1],
        "requested_interior_points": 32,
        "requested_boundary_points": 12,
        "requested_initial_points": 16,
        "final_training_losses_pde_boundary_initial": losses.tolist(),
        "max_parameter_change": parameter_change,
        "meaning": "Finite optimization and derivative checks only; no independent accuracy evaluation.",
    }


def main():
    require(dde.backend.backend_name == "pytorch", "DeepXDE must use the PyTorch backend.")

    # Small, repeatable CPU check; no GPU is required for this lesson.
    torch.set_default_device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dde.config.set_default_float("float64")
    dde.config.set_random_seed(42)

    print("AeroTwin - Week 2 / Day 1")
    print("Python:", platform.python_version())
    print("PyTorch:", torch.__version__)
    print("DeepXDE:", dde.__version__)
    print("Backend:", dde.backend.backend_name)
    print("Device: CPU")
    print("\nChecking the physics implementation...")
    reference = check_reference_operator()
    print("\nChecking a tiny optimization run...")
    training = check_tiny_training_run()

    report = {
        "status": "PASS",
        "scope": "Week 2 / Day 1 setup and implementation check only",
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "pytorch": torch.__version__,
            "deepxde": dde.__version__,
            "backend": dde.backend.backend_name,
            "device": "cpu",
            "dtype": "float64",
        },
        "problem": {
            "geometry": "unit cube",
            "input_order": ["x", "y", "z", "t"],
            "raw_time_range": [0.0, T_END],
            "coordinate_units": "normalized synthetic simulation units, not calibrated SI units",
            "alpha": ALPHA,
            "output": "u = (temperature - offset) / scale",
            "temperature_offset": OFFSET,
            "temperature_scale": SCALE,
        },
        "reference_operator": reference,
        "tiny_training": training,
    }
    output = Path(__file__).resolve().parent / "outputs"
    output.mkdir(exist_ok=True)
    report_path = output / "day1_check.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\nWEEK 2 - DAY 1 CHECK PASSED")
    print("Saved:", report_path)
    print("This is a setup check. Full PINN training and evaluation come next.")


if __name__ == "__main__":
    main()
