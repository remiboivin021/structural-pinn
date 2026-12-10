import re

import pytest
import torch

from structural_pinn.geometry import Beam
from structural_pinn.model import MixedMLP
from structural_pinn.physics import Material, constitutive_residual, equilibrium_residual
from structural_pinn.scaling import Scaling

STEEL = Material(young=210e9, poisson=0.3)
F_MAX = 1000.0


@pytest.fixture
def beam():
    """Beam with L != 1, so a product by L tells apart from a division."""
    return Beam(length=2.0, width=0.1, h_min=0.05, h_max=0.2)


@pytest.fixture
def scaling(beam):
    return Scaling.from_problem(beam, STEEL, F_MAX)


def _physical_inputs(beam, n):
    """Interior points with H and F drawn in their training ranges."""
    xyz, h = beam.sample_interior(n)
    f = F_MAX * torch.rand(n, 1)
    return torch.cat([xyz, h, f], dim=1)


# Reference scales


@pytest.mark.parametrize("f_max", [0.0, -1.0])
def test_scaling_rejects_non_positive_load(beam, f_max):
    with pytest.raises(ValueError, match=re.escape(f"f_max must be > 0, got {f_max}")):
        Scaling.from_problem(beam, STEEL, f_max)


def test_scaling_accepts_small_positive_load(beam):
    assert Scaling.from_problem(beam, STEEL, 0.5).stress > 0


def test_scaling_reference_scales(beam, scaling):
    stress = F_MAX / (beam.width * beam.h_min)
    assert scaling.length == pytest.approx(beam.length)
    assert scaling.stress == pytest.approx(stress)
    assert scaling.displacement == pytest.approx(stress * beam.length / STEEL.young)


def test_scaling_residual_scales(scaling):
    assert scaling.equilibrium_scale == pytest.approx(scaling.stress / scaling.length)


def test_scaling_identity_has_unit_scales():
    identity = Scaling.identity()
    assert (identity.length, identity.stress, identity.displacement) == (1.0, 1.0, 1.0)


# Input normalization


def test_normalize_inputs_maps_bounds_to_minus_one_and_one(beam, scaling):
    low = torch.tensor([[0.0, 0.0, 0.0, beam.h_min, 0.0]])
    high = torch.tensor([[beam.length, beam.width, beam.h_max, beam.h_max, F_MAX]])
    assert torch.allclose(scaling.normalize_inputs(low), -torch.ones(1, 5))
    assert torch.allclose(scaling.normalize_inputs(high), torch.ones(1, 5))


def test_normalize_inputs_maps_midpoint_to_zero(beam, scaling):
    mid = torch.tensor(
        [[beam.length / 2, beam.width / 2, beam.h_max / 2, (beam.h_min + beam.h_max) / 2, 500.0]]
    )
    assert torch.allclose(scaling.normalize_inputs(mid), torch.zeros(1, 5), atol=1e-6)


def test_normalize_inputs_handles_fixed_thickness():
    fixed = Beam(length=1.0, width=0.1, h_min=0.1, h_max=0.1)
    scaling = Scaling.from_problem(fixed, STEEL, F_MAX)
    inputs = torch.tensor([[0.5, 0.05, 0.05, 0.1, 500.0]])
    normalized = scaling.normalize_inputs(inputs)
    assert torch.isfinite(normalized).all()
    assert normalized[0, 3] == 0.0


def test_normalize_inputs_gradient_is_finite_for_fixed_thickness():
    fixed = Beam(length=1.0, width=0.1, h_min=0.1, h_max=0.1)
    scaling = Scaling.from_problem(fixed, STEEL, F_MAX)
    inputs = torch.tensor([[0.5, 0.05, 0.05, 0.1, 500.0]], requires_grad=True)
    scaling.normalize_inputs(inputs).sum().backward()
    assert torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normalize_inputs_keeps_dtype(scaling, dtype):
    inputs = torch.rand(4, 5, dtype=dtype)
    assert scaling.normalize_inputs(inputs).dtype == dtype


def test_identity_does_not_change_inputs():
    inputs = torch.rand(10, 5)
    assert torch.allclose(Scaling.identity().normalize_inputs(inputs), inputs, atol=1e-6)


# Scaled model


def test_scaled_model_clamped_end_stays_exactly_zero(beam, scaling):
    torch.manual_seed(0)
    model = MixedMLP(scaling=scaling)
    inputs = _physical_inputs(beam, 10)
    inputs[:, 0] = 0.0
    u, _ = model(inputs)
    assert torch.equal(u, torch.zeros_like(u))


def test_scaled_model_outputs_follow_reference_scales(beam, scaling):
    # Dimensionless outputs of an untrained tanh network are of order one.
    torch.manual_seed(0)
    model = MixedMLP(scaling=scaling)
    u, sigma = model(_physical_inputs(beam, 256))
    u_star = (u / scaling.displacement).abs().mean()
    sigma_star = (sigma / scaling.stress).abs().mean()
    for value in (u_star, sigma_star):
        assert 1e-3 < value < 10


def test_scaled_residuals_are_comparable(beam, scaling):
    torch.manual_seed(0)
    model = MixedMLP(scaling=scaling)
    inputs = _physical_inputs(beam, 256).requires_grad_(True)
    u, sigma = model(inputs)
    r_eq = equilibrium_residual(sigma, inputs) / scaling.equilibrium_scale
    r_c = constitutive_residual(u, sigma, inputs, STEEL) / scaling.stress
    ratio = r_c.abs().mean() / r_eq.abs().mean()
    assert 1e-2 < ratio < 1e2


def test_default_model_uses_identity_scaling():
    torch.manual_seed(0)
    default = MixedMLP()
    torch.manual_seed(0)
    identity = MixedMLP(scaling=Scaling.identity())
    inputs = torch.rand(10, 5)
    for a, b in zip(default(inputs), identity(inputs), strict=True):
        assert torch.equal(a, b)


def test_scaled_model_rescales_raw_outputs(beam, scaling):
    # forward must return u_ref (x / L) u_raw and sigma_ref sigma_raw, where
    # the raw values are the network outputs on the normalized inputs.
    torch.manual_seed(0)
    model = MixedMLP(scaling=scaling)
    inputs = _physical_inputs(beam, 10)
    raw = model.net(scaling.normalize_inputs(inputs))
    u, sigma = model(inputs)
    clamp = inputs[:, 0:1] / beam.length
    assert torch.allclose(u, scaling.displacement * clamp * raw[:, :3])
    assert torch.allclose(sigma, scaling.stress * raw[:, 3:])
