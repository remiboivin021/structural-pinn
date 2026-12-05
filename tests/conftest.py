import pytest

from structural_pinn.geometry import Beam


@pytest.fixture
def beam():
    return Beam(length=1.0, width=0.1, h_min=0.05, h_max=0.2)
