import re

import pytest
import torch

from structural_pinn.geometry import Beam

FACES = ["x0", "xL", "y0", "yW", "z0", "zH"]


def test_beam_rejects_non_positive_length():
    length, width, h_min, h_max = (0, 0.1, 0.1, 0.2)

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Dimensions must be > 0, got length={length}, width={width}, h_min={h_min}"
        ),
    ):
        Beam(length, width, h_min, h_max)


def test_beam_rejects_non_positive_width():
    length, width, h_min, h_max = (1, 0, 0.1, 0.2)

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Dimensions must be > 0, got length={length}, width={width}, h_min={h_min}"
        ),
    ):
        Beam(length, width, h_min, h_max)


def test_beam_rejects_non_positive_h_min():
    length, width, h_min, h_max = (1, 0.1, 0, 0.2)

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Dimensions must be > 0, got length={length}, width={width}, h_min={h_min}"
        ),
    ):
        Beam(length, width, h_min, h_max)


def test_beam_rejects_h_min_greater_than_h_max():
    length, width, h_min, h_max = (1, 0.1, 10, 0.2)

    with pytest.raises(
        ValueError, match=re.escape(f"h_min must be <= h_max, got h_min={h_min}, h_max={h_max}")
    ):
        Beam(length, width, h_min, h_max)


def test_sample_interior_shapes(beam):
    torch.manual_seed(0)
    xyz, h = beam.sample_interior(100)
    assert xyz.shape == (100, 3)
    assert h.shape == (100, 1)


def test_sample_interior_x_within_length(beam):
    torch.manual_seed(0)
    xyz, _ = beam.sample_interior(100)
    assert ((xyz[:, 0] >= 0) & (xyz[:, 0] <= beam.length)).all()


def test_sample_interior_y_within_width(beam):
    torch.manual_seed(0)
    xyz, _ = beam.sample_interior(100)
    assert ((xyz[:, 1] >= 0) & (xyz[:, 1] <= beam.width)).all()


def test_sample_interior_z_below_own_thickness(beam):
    torch.manual_seed(0)
    xyz, h = beam.sample_interior(100)
    assert ((xyz[:, 2:3] <= h) & (xyz[:, 2:3] >= 0)).all()


def test_sample_interior_h_within_range(beam):
    torch.manual_seed(0)
    _, h = beam.sample_interior(100)
    assert ((h >= beam.h_min) & (h <= beam.h_max)).all()


def test_sample_interior_coordinates_are_independent(beam):
    torch.manual_seed(0)
    xyz, h = beam.sample_interior(1000)
    z_rel = xyz[:, 2:3] / h
    samples = torch.cat([xyz[:, 0:2], z_rel, h], dim=1)  # x, y, z/H, H
    corr = torch.corrcoef(samples.T)
    off_diagonal = corr - torch.eye(4)
    assert off_diagonal.abs().max() < 0.1


def test_beam_accepts_h_min_equal_to_h_max():
    Beam(length=1.0, width=0.1, h_min=0.1, h_max=0.1)


def test_sample_face_rejects_unknown_face(beam):
    face = "top"

    with pytest.raises(
        ValueError,
        match=f"Unknown face {face}, expected one of x0, xL, y0, yW, z0, zH",
    ):
        beam.sample_face(face, 10)


@pytest.mark.parametrize("face", FACES)
def test_sample_face_shapes(beam, face):
    n = 4
    xyz, h, normal = beam.sample_face(face, n)

    assert xyz.shape == (n, 3)
    assert h.shape == (n, 1)
    assert normal.shape == (n, 3)


@pytest.mark.parametrize(
    ("face", "axis", "attr"),
    [
        ("x0", 0, None),
        ("xL", 0, "length"),
        ("y0", 1, None),
        ("yW", 1, "width"),
        ("z0", 2, None),
    ],
)
def test_sample_face_points_lie_on_their_plane(beam, face, axis, attr):
    n = 1000
    xyz, _, _ = beam.sample_face(face, n)

    expected = 0.0 if attr is None else getattr(beam, attr)
    col = xyz[:, axis]
    assert torch.allclose(col, torch.full_like(col, expected))


@pytest.mark.parametrize("face", FACES)
def test_sample_face_points_within_face_bounds(beam, face):
    n = 1000
    xyz, h, _ = beam.sample_face(face, n)
    x = xyz[:, 0:1]
    y = xyz[:, 1:2]
    z = xyz[:, 2:3]

    assert torch.all((x >= 0) & (x <= beam.length))
    assert torch.all((y >= 0) & (y <= beam.width))
    assert torch.all((z >= 0) & (z <= h))


@pytest.mark.parametrize(
    ("face", "expected"),
    [
        ("x0", (-1.0, 0.0, 0.0)),
        ("xL", (1.0, 0.0, 0.0)),
        ("y0", (0.0, -1.0, 0.0)),
        ("yW", (0.0, 1.0, 0.0)),
        ("z0", (0.0, 0.0, -1.0)),
        ("zH", (0.0, 0.0, 1.0)),
    ],
)
def test_sample_face_normals_are_unit_and_outward(beam, face, expected):
    n = 10
    _, _, normal = beam.sample_face(face, n)

    assert torch.allclose(normal.norm(dim=1), torch.ones(n))
    expected_normal = torch.tensor(expected).expand(n, 3)
    assert torch.allclose(normal, expected_normal)


def test_sample_face_top_face_follows_own_thickness(beam):
    n = 1000
    xyz, h, _ = beam.sample_face("zH", n)
    z = xyz[:, 2:3]

    assert torch.allclose(z, h)
    assert h.min() < h.max()
