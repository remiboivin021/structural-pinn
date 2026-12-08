import re

import pytest
import torch

from structural_pinn.model import MixedMLP


@pytest.mark.parametrize("n", [1, 10])
def test_model_output_shapes(model, n):
    inputs = torch.rand(n, model.N_INPUTS)
    u, sigma = model(inputs)

    assert u.shape == (n, model.N_U)
    assert sigma.shape == (n, model.N_SIGMA)


@pytest.mark.parametrize("n", [1, 10])
@pytest.mark.parametrize("width", [4, 6])
def test_model_rejects_wrong_input_width(model, n, width):
    inputs = torch.rand(n, width)

    with pytest.raises(
        ValueError,
        match=re.escape(f"Expected {model.N_INPUTS} input columns (x, y, z, H, F), got {width}"),
    ):
        model(inputs)


@pytest.mark.parametrize("n", [1, 10])
def test_model_is_differentiable_wrt_inputs(model, n):
    inputs = torch.rand(n, model.N_INPUTS, requires_grad=True)
    u, sigma = model(inputs)
    (grad_u,) = torch.autograd.grad(u, inputs, grad_outputs=torch.ones_like(u), retain_graph=True)
    (grad_sigma,) = torch.autograd.grad(sigma, inputs, grad_outputs=torch.ones_like(sigma))

    for grad in (grad_u, grad_sigma):
        assert grad.shape == (n, model.N_INPUTS)
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


@pytest.mark.parametrize("n", [1, 10])
def test_model_activation_is_smooth(model, n):
    inputs = torch.rand(n, model.N_INPUTS, requires_grad=True)
    u, _ = model(inputs)
    (grad_u,) = torch.autograd.grad(u, inputs, grad_outputs=torch.ones_like(u), create_graph=True)
    (grad2_u,) = torch.autograd.grad(grad_u, inputs, grad_outputs=torch.ones_like(grad_u))

    for grad in (grad_u, grad2_u):
        assert grad.shape == (n, model.N_INPUTS)
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


def test_model_is_deterministic_with_seed():
    torch.manual_seed(0)
    m1 = MixedMLP()
    torch.manual_seed(0)
    m2 = MixedMLP()
    inputs = torch.rand(10, MixedMLP.N_INPUTS)
    u1, sigma1 = m1(inputs)
    u2, sigma2 = m2(inputs)

    assert torch.equal(u1, u2)
    assert torch.equal(sigma1, sigma2)


@pytest.mark.parametrize("n", [1, 10])
def test_model_clamped_end_has_zero_displacement(model, n):
    inputs = torch.rand(n, MixedMLP.N_INPUTS)
    inputs[:, 0] = 0
    u, _ = model(inputs)

    assert torch.equal(u, torch.zeros_like(u))


@pytest.mark.parametrize("n", [1, 10])
def test_model_clamped_end_keeps_stress(model, n):
    inputs = torch.rand(n, MixedMLP.N_INPUTS)
    inputs[:, 0] = 0
    _, sigma = model(inputs)
    assert sigma.abs().sum() > 0


@pytest.mark.parametrize("n", [1, 10])
def test_model_displacement_nonzero_away_from_clamp(model, n):
    inputs = torch.rand(n, MixedMLP.N_INPUTS)
    inputs[:, 0] = 0.5
    u, _ = model(inputs)
    assert u.abs().sum() > 0
