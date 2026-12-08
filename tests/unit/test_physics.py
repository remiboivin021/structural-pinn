import re

import pytest
import torch

from structural_pinn.physics import (
    Material,
    constitutive_residual,
    equilibrium_residual,
    spatial_gradient,
)

N_INPUTS = 5


def _columns(inputs):
    """Split points into (n, 1) columns x, y, z, H, F."""
    return [inputs[:, i : i + 1] for i in range(N_INPUTS)]


def _stress(inputs, **components):
    """Build an (n, 6) Voigt stress; missing components are zero."""
    zero = torch.zeros(inputs.shape[0], 1)
    order = ("s_xx", "s_yy", "s_zz", "s_xy", "s_yz", "s_xz")
    return torch.cat([components.get(name, zero) for name in order], dim=1)


def _displacement(inputs, **components):
    """Build an (n, 3) displacement; missing components are zero."""
    zero = torch.zeros(inputs.shape[0], 1)
    return torch.cat([components.get(name, zero) for name in ("u_x", "u_y", "u_z")], dim=1)


@pytest.fixture
def unit_material():
    """Material with lambda = mu = 1, which keeps expected values simple."""
    return Material(young=2.5, poisson=0.25)


@pytest.fixture
def material():
    """Material with lambda = mu = 2.

    A modulus other than 1 tells a product by mu from a division by mu.
    """
    return Material(young=5.0, poisson=0.25)


LAMBDA = MU = 2.0


# Material


@pytest.mark.parametrize("young", [0.0, -1.0])
def test_material_rejects_non_positive_young(young):
    with pytest.raises(ValueError, match=re.escape(f"Young's modulus must be > 0, got {young}")):
        Material(young=young, poisson=0.3)


@pytest.mark.parametrize("poisson", [-1.5, -1.0, 0.5, 0.6])
def test_material_rejects_poisson_out_of_range(poisson):
    message = f"Poisson's ratio must be in (-1, 0.5), got {poisson}"
    with pytest.raises(ValueError, match=re.escape(message)):
        Material(young=1.0, poisson=poisson)


@pytest.mark.parametrize("poisson", [-0.99, 0.0, 0.3, 0.49])
def test_material_accepts_valid_constants(poisson):
    material = Material(young=1.0, poisson=poisson)
    assert material.poisson == poisson


def test_material_lame_coefficients(unit_material):
    assert unit_material.lame_lambda == pytest.approx(1.0)
    assert unit_material.lame_mu == pytest.approx(1.0)


def test_material_lame_coefficients_for_steel():
    steel = Material(young=210e9, poisson=0.3)
    assert steel.lame_lambda == pytest.approx(210e9 * 0.3 / (1.3 * 0.4))
    assert steel.lame_mu == pytest.approx(210e9 / 2.6)


# spatial_gradient


@pytest.mark.parametrize("n", [1, 10])
def test_spatial_gradient_shape(n):
    inputs = torch.rand(n, N_INPUTS, requires_grad=True)
    x, y, z, _, _ = _columns(inputs)
    assert spatial_gradient(x * y * z, inputs).shape == (n, 3)


@pytest.mark.parametrize("n", [1, 10])
def test_spatial_gradient_matches_analytic(n):
    inputs = torch.rand(n, N_INPUTS, requires_grad=True)
    x, y, z, _, _ = _columns(inputs)
    grad = spatial_gradient(x**2 + 3 * y - z, inputs)
    expected = torch.cat([2 * x, torch.full_like(y, 3.0), torch.full_like(z, -1.0)], dim=1)
    assert torch.allclose(grad, expected)


@pytest.mark.parametrize("n", [1, 10])
def test_spatial_gradient_ignores_design_variables(n):
    inputs = torch.rand(n, N_INPUTS, requires_grad=True)
    x, _, _, h, f = _columns(inputs)
    grad = spatial_gradient(h * f + x, inputs)
    expected = torch.zeros(n, 3)
    expected[:, 0] = 1.0
    assert torch.allclose(grad, expected)


def test_spatial_gradient_supports_second_derivatives():
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    x, _, _, _, _ = _columns(inputs)
    grad = spatial_gradient(x**3, inputs)
    second = spatial_gradient(grad[:, 0:1], inputs)
    assert torch.allclose(second[:, 0:1], 6 * x)


# equilibrium_residual


@pytest.mark.parametrize("n", [1, 10])
def test_equilibrium_residual_shape(n):
    inputs = torch.rand(n, N_INPUTS, requires_grad=True)
    x, _, _, _, _ = _columns(inputs)
    assert equilibrium_residual(_stress(inputs, s_xx=x), inputs).shape == (n, 3)


def test_equilibrium_residual_is_zero_for_constant_stress():
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    x, _, _, _, _ = _columns(inputs)
    # 0 * x keeps sigma connected to inputs, as a network output would be.
    sigma = _stress(inputs, s_xx=0 * x + 2.0, s_xy=0 * x - 1.0, s_yz=0 * x + 3.0)
    assert torch.allclose(equilibrium_residual(sigma, inputs), torch.zeros(10, 3))


def test_equilibrium_residual_normal_components():
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    x, y, z, _, _ = _columns(inputs)
    sigma = _stress(inputs, s_xx=x**2, s_yy=y**2, s_zz=z**2)
    expected = torch.cat([2 * x, 2 * y, 2 * z], dim=1)
    assert torch.allclose(equilibrium_residual(sigma, inputs), expected)


@pytest.mark.parametrize(
    ("component", "axes", "expected_axes"),
    [
        # s_xy = x y: r_x = d(s_xy)/dy = x, r_y = d(s_xy)/dx = y, r_z = 0
        ("s_xy", (0, 1), (0, 1, None)),
        # s_yz = y z: r_x = 0, r_y = d(s_yz)/dz = y, r_z = d(s_yz)/dy = z
        ("s_yz", (1, 2), (None, 1, 2)),
        # s_xz = x z: r_x = d(s_xz)/dz = x, r_y = 0, r_z = d(s_xz)/dx = z
        ("s_xz", (0, 2), (0, None, 2)),
    ],
)
def test_equilibrium_residual_shear_components(component, axes, expected_axes):
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    cols = _columns(inputs)
    sigma = _stress(inputs, **{component: cols[axes[0]] * cols[axes[1]]})
    zero = torch.zeros(10, 1)
    expected = torch.cat([zero if a is None else cols[a] for a in expected_axes], dim=1)
    assert torch.allclose(equilibrium_residual(sigma, inputs), expected)


# constitutive_residual


@pytest.mark.parametrize("n", [1, 10])
def test_constitutive_residual_shape(n, material):
    inputs = torch.rand(n, N_INPUTS, requires_grad=True)
    x, _, _, _, _ = _columns(inputs)
    u = _displacement(inputs, u_x=x)
    residual = constitutive_residual(u, torch.zeros(n, 6), inputs, material)
    assert residual.shape == (n, 6)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_constitutive_residual_uniaxial_strain(axis, material):
    # u_i = x_i: eps_ii = 1, s_ii = lambda + 2 mu, other normals = lambda, no shear
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    cols = _columns(inputs)
    u = _displacement(inputs, **{("u_x", "u_y", "u_z")[axis]: cols[axis]})
    sigma = torch.zeros(10, 6)
    sigma[:, :3] = LAMBDA
    sigma[:, axis] = LAMBDA + 2 * MU
    residual = constitutive_residual(u, sigma, inputs, material)
    assert torch.allclose(residual, torch.zeros(10, 6), atol=1e-6)


@pytest.mark.parametrize(
    ("first", "second", "shear_column"),
    [
        # u_x = y and u_y = x: du_x/dy + du_y/dx = 2, s_xy = 2 mu
        (("u_x", 1), ("u_y", 0), 3),
        # u_y = z and u_z = y: du_y/dz + du_z/dy = 2, s_yz = 2 mu
        (("u_y", 2), ("u_z", 1), 4),
        # u_x = z and u_z = x: du_x/dz + du_z/dx = 2, s_xz = 2 mu
        (("u_x", 2), ("u_z", 0), 5),
    ],
)
def test_constitutive_residual_pure_shear(first, second, shear_column, material):
    # Both terms of the shear strain are non-zero, so each one is checked.
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    cols = _columns(inputs)
    u = _displacement(inputs, **{name: cols[axis] for name, axis in (first, second)})
    sigma = torch.zeros(10, 6)
    sigma[:, shear_column] = 2 * MU
    residual = constitutive_residual(u, sigma, inputs, material)
    assert torch.allclose(residual, torch.zeros(10, 6), atol=1e-6)


def test_constitutive_residual_is_sigma_minus_hooke(unit_material):
    inputs = torch.rand(10, N_INPUTS, requires_grad=True)
    x, _, _, _, _ = _columns(inputs)
    u = _displacement(inputs, u_x=x)
    residual = constitutive_residual(u, torch.zeros(10, 6), inputs, unit_material)
    expected = -torch.tensor([3.0, 1.0, 1.0, 0.0, 0.0, 0.0]).expand(10, 6)
    assert torch.allclose(residual, expected, atol=1e-6)
