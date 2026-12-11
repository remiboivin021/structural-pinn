import pytest
import torch
from torch import nn

from structural_pinn.geometry import Beam
from structural_pinn.model import MixedMLP
from structural_pinn.physics import Material
from structural_pinn.scaling import Scaling
from structural_pinn.train import physics_loss, sample_batch, train

STEEL = Material(young=210e9, poisson=0.3)
F_MAX = 1000.0
N = 64
FREE_NORMALS = {(0.0, -1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)}


@pytest.fixture
def beam():
    """Beam with L != 1, so a product by L tells apart from a division."""
    return Beam(length=2.0, width=0.1, h_min=0.05, h_max=0.2)


@pytest.fixture
def scaling(beam):
    return Scaling.from_problem(beam, STEEL, F_MAX)


@pytest.fixture
def batch(beam):
    torch.manual_seed(0)
    return sample_batch(beam, F_MAX, n_interior=N, n_face=N)


class StubModel(nn.Module):
    """Returns analytic fields, so each loss term has a hand-computed value."""

    def __init__(self, scaling, field):
        super().__init__()
        self.scaling = scaling
        self.field = field

    def forward(self, inputs):
        u, sigma = self.field(inputs)
        # Ties constant fields to the graph, so autograd can differentiate them.
        anchor = 0 * inputs[:, :1]
        return u + anchor, sigma + anchor


def _zeros(inputs):
    return torch.zeros(len(inputs), 3), torch.zeros(len(inputs), 6)


def _stress_only(inputs, column, values):
    """Zero displacement, one stress column set to ``values``."""
    u, _ = _zeros(inputs)
    sigma = torch.cat(
        [values if k == column else torch.zeros_like(values) for k in range(6)], dim=1
    )
    return u, sigma


# Collocation batch


def test_batch_shapes(batch):
    assert batch.interior.shape == (N, 5)
    assert batch.loaded.shape == (N, 5)
    assert batch.free.shape == (4 * N, 5)
    assert batch.free_normal.shape == (4 * N, 3)


@pytest.mark.parametrize("name", ["interior", "loaded", "free"])
def test_batch_inputs_track_gradients(batch, name):
    assert getattr(batch, name).requires_grad


@pytest.mark.parametrize("name", ["interior", "loaded", "free"])
def test_batch_draws_load_in_range(batch, name):
    f = getattr(batch, name)[:, 4]
    assert (f >= 0).all() and (f <= F_MAX).all()
    assert f.std() > 0


def test_loaded_points_lie_on_far_end(batch, beam):
    assert torch.all(batch.loaded[:, 0] == beam.length)
    assert torch.equal(batch.loaded_normal, torch.tensor([[1.0, 0.0, 0.0]]).expand(N, 3))


def test_free_faces_cover_the_four_lateral_faces(batch):
    normals = {tuple(row) for row in batch.free_normal.tolist()}
    assert normals == FREE_NORMALS


def test_free_points_lie_on_their_face(batch, beam):
    xyz, h = batch.free[:, :3], batch.free[:, 3]
    upper = torch.stack([torch.full_like(h, beam.width), h], dim=1)
    for axis in (1, 2):
        n = batch.free_normal[:, axis]
        coord = xyz[:, axis]
        assert torch.all(coord[n < 0] == 0)
        assert torch.equal(coord[n > 0], upper[n > 0, axis - 1])


# Loss terms


def test_zero_field_leaves_only_the_load_term(batch, scaling, beam):
    terms = physics_loss(StubModel(scaling, _zeros), batch, beam, STEEL)
    h, f = batch.loaded[:, 3], batch.loaded[:, 4]
    expected = ((f / (beam.width * h)) / scaling.stress) ** 2 / 3
    assert terms["equilibrium"].item() == 0
    assert terms["constitutive"].item() == 0
    assert terms["free"].item() == 0
    assert terms["load"].item() == pytest.approx(expected.mean().item(), rel=1e-5)


def test_equilibrium_term_is_scaled_by_its_reference(batch, scaling, beam):
    slope = 3 * scaling.equilibrium_scale

    def field(inputs):
        return _stress_only(inputs, 0, slope * inputs[:, 0:1])

    terms = physics_loss(StubModel(scaling, field), batch, beam, STEEL)
    # div sigma = (slope, 0, 0): mean over 3 components of 3**2.
    assert terms["equilibrium"].item() == pytest.approx(3.0, rel=1e-5)


def test_constitutive_term_is_scaled_by_stress(batch, scaling, beam):
    strain = scaling.stress / STEEL.young
    lam, mu = STEEL.lame_lambda, STEEL.lame_mu

    def field(inputs):
        u = torch.cat([strain * inputs[:, 0:1], torch.zeros(len(inputs), 2)], dim=1)
        return u, torch.zeros(len(inputs), 6)

    terms = physics_loss(StubModel(scaling, field), batch, beam, STEEL)
    hooke = torch.tensor([lam + 2 * mu, lam, lam]) * strain / scaling.stress
    assert terms["constitutive"].item() == pytest.approx((hooke**2).sum().item() / 6, rel=1e-5)


def test_free_term_is_scaled_by_stress(batch, scaling, beam):
    s_zz = 2 * scaling.stress

    def field(inputs):
        return _stress_only(inputs, 2, torch.full((len(inputs), 1), s_zz))

    terms = physics_loss(StubModel(scaling, field), batch, beam, STEEL)
    # Only the two z faces, half of the free points, see one component 2**2.
    assert terms["free"].item() == pytest.approx(4 / 6, rel=1e-5)


def test_load_term_compares_end_traction_with_prescribed_load(batch, scaling, beam):
    def field(inputs):
        _, _, _, h, f = inputs.split(1, dim=1)
        return _stress_only(inputs, 5, -f / (beam.width * h))

    terms = physics_loss(StubModel(scaling, field), batch, beam, STEEL)
    assert terms["load"].item() == pytest.approx(0.0, abs=1e-12)


# Training loop


@pytest.fixture
def small_model(scaling):
    torch.manual_seed(0)
    return MixedMLP(hidden=16, depth=2, scaling=scaling)


def _train(model, beam, steps):
    return train(model, beam, STEEL, F_MAX, steps=steps, lr=1e-2, n_interior=N, n_face=N)


def test_train_records_one_loss_per_step(small_model, beam):
    assert len(_train(small_model, beam, steps=3)) == 3


def test_train_steps_with_given_learning_rate(small_model, beam):
    before = [p.detach().clone() for p in small_model.parameters()]
    train(small_model, beam, STEEL, F_MAX, steps=1, lr=0.05, n_interior=N, n_face=N)
    # Adam's first step moves each weight by about lr, whatever its gradient.
    after = small_model.parameters()
    moved = max((p - b).abs().max().item() for p, b in zip(after, before, strict=True))
    assert moved == pytest.approx(0.05, rel=1e-3)


def test_first_recorded_loss_sums_all_terms(small_model, beam):
    torch.manual_seed(1)
    batch = sample_batch(beam, F_MAX, n_interior=N, n_face=N)
    expected = sum(physics_loss(small_model, batch, beam, STEEL).values()).item()
    torch.manual_seed(1)
    assert _train(small_model, beam, steps=1)[0] == pytest.approx(expected, rel=1e-6)


def test_train_lowers_the_loss(small_model, beam):
    torch.manual_seed(2)
    history = _train(small_model, beam, steps=50)
    assert sum(history[-5:]) < sum(history[:5])
