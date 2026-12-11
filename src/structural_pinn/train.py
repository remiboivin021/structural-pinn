from dataclasses import dataclass

import torch
from torch import nn

from structural_pinn.geometry import Beam
from structural_pinn.physics import (
    Material,
    constitutive_residual,
    equilibrium_residual,
    load_residual,
    traction,
)

FREE_FACES = ("y0", "yW", "z0", "zH")


@dataclass(frozen=True)
class Batch:
    """Collocation points for one training step.

    Each input row is ``(x, y, z, H, F)`` and tracks gradients, so the
    residuals can differentiate the network with respect to xyz. The clamped
    end has no points: the model enforces it exactly.

    Attributes:
        interior: Points inside the beam, shape ``(n_interior, 5)``.
        loaded: Points on the loaded end x = L, shape ``(n_face, 5)``.
        loaded_normal: Outward normal of each loaded point, shape
            ``(n_face, 3)``.
        free: Points on the four traction-free faces, shape
            ``(4 * n_face, 5)``.
        free_normal: Outward normal of each free point, shape
            ``(4 * n_face, 3)``.
    """

    interior: torch.Tensor
    loaded: torch.Tensor
    loaded_normal: torch.Tensor
    free: torch.Tensor
    free_normal: torch.Tensor


def _with_load(xyz: torch.Tensor, h: torch.Tensor, f_max: float) -> torch.Tensor:
    """Append H and a load F drawn in [0, f_max], and track gradients."""
    f = f_max * torch.rand_like(h)
    return torch.cat([xyz, h, f], dim=1).requires_grad_()


def sample_batch(beam: Beam, f_max: float, n_interior: int, n_face: int) -> Batch:
    """Draw a new set of collocation points.

    Each point draws its own thickness H in [h_min, h_max] and its own load
    F in [0, f_max], so one network learns the whole family of beams and
    loads.

    Args:
        beam: Beam family to sample.
        f_max: Largest total load, in the same units as the model scaling.
        n_interior: Number of interior points.
        n_face: Number of points on each sampled face.

    Returns:
        The batch of interior, loaded-end and free-face points.
    """

    interior = _with_load(*beam.sample_interior(n_interior), f_max)
    xyz, h, loaded_normal = beam.sample_face("xL", n_face)
    loaded = _with_load(xyz, h, f_max)
    faces = [beam.sample_face(face, n_face) for face in FREE_FACES]
    free = _with_load(
        torch.cat([xyz for xyz, _, _ in faces]), torch.cat([h for _, h, _ in faces]), f_max
    )
    free_normal = torch.cat([normal for _, _, normal in faces])
    return Batch(
        interior=interior,
        loaded=loaded,
        loaded_normal=loaded_normal,
        free=free,
        free_normal=free_normal,
    )


def physics_loss(
    model: nn.Module, batch: Batch, beam: Beam, material: Material
) -> dict[str, torch.Tensor]:
    """Compute the four nondimensional loss terms.

    Each term is the mean square of a residual divided by its reference
    scale from ``model.scaling``, so all terms are of order one and none
    needs a hand-tuned weight.

    Args:
        model: Network mapping ``(x, y, z, H, F)`` to physical ``(u, sigma)``.
            Must expose a ``scaling`` attribute.
        batch: Collocation points of this step.
        beam: Beam family; its width sets the prescribed traction.
        material: Linear elastic material.

    Returns:
        The terms ``equilibrium``, ``constitutive``, ``load`` and ``free``,
        each a scalar tensor.
    """

    scaling = model.scaling
    u, sigma = model(batch.interior)
    _, sigma_loaded = model(batch.loaded)
    _, sigma_free = model(batch.free)

    equilibrium = equilibrium_residual(sigma, batch.interior) / scaling.equilibrium_scale
    constitutive = constitutive_residual(u, sigma, batch.interior, material) / scaling.stress
    load = (
        load_residual(sigma_loaded, batch.loaded, batch.loaded_normal, beam.width) / scaling.stress
    )
    free = traction(sigma_free, batch.free_normal) / scaling.stress
    return {
        "equilibrium": equilibrium.square().mean(),
        "constitutive": constitutive.square().mean(),
        "load": load.square().mean(),
        "free": free.square().mean(),
    }


def train(
    model: nn.Module,
    beam: Beam,
    material: Material,
    f_max: float,
    *,
    steps: int,
    lr: float,
    n_interior: int,
    n_face: int,
) -> list[float]:
    """Train the model on the physics loss with Adam.

    Each step draws a new batch, so the network never sees the same points
    twice and cannot overfit a fixed set.

    Args:
        model: Network to train in place. Its ``scaling`` must come from the
            same beam, material and ``f_max``.
        beam: Beam family to sample.
        material: Linear elastic material.
        f_max: Largest total load.
        steps: Number of optimizer steps.
        lr: Adam learning rate.
        n_interior: Interior points per step.
        n_face: Points per face per step.

    Returns:
        The total loss before each step, one value per step.
    """

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(steps):
        batch = sample_batch(beam, f_max, n_interior, n_face)
        loss = sum(physics_loss(model, batch, beam, material).values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return history
