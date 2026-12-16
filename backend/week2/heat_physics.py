"""Heat equation shared by the AeroTwin Week 2 exercises.

Inputs are raw coordinates ``(x, y, z, t)``: spatial coordinates lie in
``[0, 1]`` and time lies in ``[0, 10]``. These are normalized simulation
units, not measured metres/seconds or verified turbine material properties.

The network predicts ``u = (temperature - 300) / 100``. Consequently the
raw-time PDE is ``u_t - 0.05 * (u_xx + u_yy + u_zz) = 0``. All six cube
faces have ``u = 0``; the initial condition is a product of three sine waves.

Only NumPy and PyTorch are imported at module load. DeepXDE is imported
inside its optional adapter, after the caller has selected its backend.
"""

import numpy as np
import torch


ALPHA = 0.05
T_END = 10.0
OFFSET = 300.0
SCALE = 100.0


def exact_u_numpy(inputs):
    """Return the analytical normalized temperature as an ``(N, 1)`` array.

    ``inputs`` must contain four columns in the order ``x, y, z, t``.
    This reference describes a unit cube, not the turbine-blade geometry.
    """
    points = np.asarray(inputs)
    spatial = np.prod(np.sin(np.pi * points[:, :3]), axis=1, keepdims=True)
    decay = np.exp(-3.0 * np.pi**2 * ALPHA * points[:, 3:4])
    return decay * spatial


def exact_u_torch(inputs):
    """Return analytical ``u`` while preserving PyTorch's derivative graph."""
    spatial = torch.prod(
        torch.sin(torch.pi * inputs[:, :3]), dim=1, keepdim=True
    )
    decay = torch.exp(-3.0 * torch.pi**2 * ALPHA * inputs[:, 3:4])
    return decay * spatial


def initial_u_numpy(inputs):
    """Return ``u(x, y, z, 0)``; only the first three columns are used.

    The training-data initial-condition selector must enforce ``t = 0``.
    """
    points = np.asarray(inputs)
    return np.prod(np.sin(np.pi * points[:, :3]), axis=1, keepdims=True)


def normalize_features(inputs):
    """Scale time inside the network without breaking automatic derivatives.

    Pass raw coordinates into the PDE and network. Use this function as the
    network's differentiable feature transform. Autograd then includes the
    ``1 / T_END`` chain-rule factor, so the raw-time PDE still uses ALPHA.

    Do not normalize the input time externally as well: that would scale
    time twice. If the PDE itself differentiates with respect to ``t / 10``,
    its diffusivity coefficient would instead be ``10 * ALPHA``.
    """
    return torch.cat((inputs[:, :3], inputs[:, 3:4] / T_END), dim=1)


def pde_residual_torch(inputs, u):
    """Return ``u_t - ALPHA * Laplacian(u)`` with shape ``(N, 1)``.

    ``inputs`` must be a floating-point ``(N, 4)`` tensor with
    ``requires_grad=True``. ``u`` must be computed from that same tensor,
    using differentiable, pointwise operations (for example a Tanh MLP).
    Do not call this function inside ``torch.no_grad()``.

    ``create_graph=True`` permits both second spatial derivatives and later
    backpropagation of the residual loss into the neural-network weights.
    Truly constant first derivatives are handled as zero second derivatives.
    """
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError("inputs must have shape (N, 4): x, y, z, t")
    if u.ndim != 2 or u.shape != inputs[:, :1].shape:
        raise ValueError("u must have shape (N, 1)")
    if not inputs.requires_grad:
        raise ValueError("inputs.requires_grad must be True for the PDE")
    if not u.requires_grad:
        raise ValueError("u must retain its derivative graph from inputs")

    first = torch.autograd.grad(
        u,
        inputs,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )[0]

    laplacian = inputs[:, :1] * 0.0

    for axis in range(3):
        spatial_first = first[:, axis : axis + 1]

        if not spatial_first.requires_grad:
            # A linear field has constant first derivatives and zero curvature.
            spatial_second = inputs[:, axis : axis + 1] * 0.0
        else:
            second = torch.autograd.grad(
                spatial_first,
                inputs,
                grad_outputs=torch.ones_like(spatial_first),
                create_graph=True,
                allow_unused=True,
            )[0]
            # A derivative can depend on model parameters but not on inputs.
            spatial_second = (
                inputs[:, axis : axis + 1] * 0.0
                if second is None
                else second[:, axis : axis + 1]
            )

        laplacian = laplacian + spatial_second

    return first[:, 3:4] - ALPHA * laplacian


def pde_residual_deepxde(inputs, u):
    """DeepXDE adapter for the same raw-time, normalized-temperature PDE.

    Select ``DDE_BACKEND=pytorch`` before importing DeepXDE in the caller.
    ``inputs`` must still contain raw time, even if a feature transform scales
    time inside the network. DeepXDE's reverse derivatives use that raw input.
    """
    import deepxde as dde

    u_t = dde.grad.jacobian(u, inputs, i=0, j=3)
    u_xx = dde.grad.hessian(u, inputs, component=0, i=0, j=0)
    u_yy = dde.grad.hessian(u, inputs, component=0, i=1, j=1)
    u_zz = dde.grad.hessian(u, inputs, component=0, i=2, j=2)

    return u_t - ALPHA * (u_xx + u_yy + u_zz)
