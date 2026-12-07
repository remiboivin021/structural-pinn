import pytest
from torch import manual_seed

from structural_pinn.geometry import Beam
from structural_pinn.model import MixedMLP


@pytest.fixture
def beam():
    return Beam(length=1.0, width=0.1, h_min=0.05, h_max=0.2)


@pytest.fixture
def model():
    manual_seed(0)
    return MixedMLP()
