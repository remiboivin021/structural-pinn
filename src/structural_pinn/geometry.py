from dataclasses import dataclass

import torch

_FACES = {
    "x0": (0, (-1.0, 0.0, 0.0)),
    "xL": (0, (1.0, 0.0, 0.0)),
    "y0": (1, (0.0, -1.0, 0.0)),
    "yW": (1, (0.0, 1.0, 0.0)),
    "z0": (2, (0.0, 0.0, -1.0)),
    "zH": (2, (0.0, 0.0, 1.0)),
}


@dataclass(frozen=True)
class Beam:
    """Cantilever beam domain whose thickness is a design variable.

    The beam occupies the box [0, length] x [0, width] x [0, H]. It is clamped
    at x = 0 and loaded at x = length. The thickness H is not fixed: each
    collocation point draws its own H in [h_min, h_max], so one trained
    network covers a whole family of beams.

    All lengths must use the same unit system as the material properties
    and loads (SI: metres).

    Attributes:
        length: Beam length L along x. Must be > 0.
        width: Beam width W along y. Must be > 0.
        h_min: Smallest thickness H along z. Must be > 0.
        h_max: Largest thickness H along z. Must be >= h_min. Use
            h_max == h_min for a single beam of fixed thickness.
    """

    length: float
    width: float
    h_min: float
    h_max: float

    def __post_init__(self):
        """Validate the beam dimensions.

        Called automatically by the dataclass right after ``__init__``. An
        invalid geometry does not crash training: it silently produces wrong
        collocation points. Rejecting it here makes the error visible at once.

        ``h_min == h_max`` is allowed: it describes a single beam of fixed
        thickness instead of a family of beams.

        Raises:
            ValueError: If ``length``, ``width`` or ``h_min`` is not strictly
                positive, or if ``h_min`` is greater than ``h_max``.
        """

        if not all(x > 0 for x in (self.length, self.width, self.h_min)):
            raise ValueError(
                f"Dimensions must be > 0, got length={self.length}, width={self.width}, h_min={self.h_min}"  # noqa: E501
            )
        if self.h_min > self.h_max:
            raise ValueError(f"h_min must be <= h_max, got h_min={self.h_min}, h_max={self.h_max}")

    def sample_interior(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw uniform collocation points inside the beam.

        Each point first draws its own thickness H in [h_min, h_max], then its
        coordinates in [0, length] x [0, width] x [0, H]. Scaling z by the
        point's own H keeps every point inside its beam and gives thin and
        thick beams the same number of points.

        The tensors do not track gradients: the training loop enables
        ``requires_grad`` when it needs derivatives with respect to xyz.

        Args:
            n: Number of points to draw.

        Returns:
            A tuple ``(xyz, h)``:

            - ``xyz``: coordinates, shape ``(n, 3)``, columns ``x, y, z``.
            - ``h``: thickness of each point's beam, shape ``(n, 1)``.
        """

        u = torch.rand(n, 4)  # pragma: no mutate
        h = self.h_min + (self.h_max - self.h_min) * u[:, 0:1]
        x = self.length * u[:, 1:2]
        y = self.width * u[:, 2:3]
        z = h * u[:, 3:4]  # pragma: no mutate
        xyz = torch.cat([x, y, z], dim=1)
        return xyz, h

    def sample_face(self, face: str, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw uniform collocation points on one face of the beam.

        Faces are named after the plane they lie on. This module only knows
        the geometry: the physics module decides which face is clamped,
        loaded or free.

        ======  ==========  ===============
        face    plane       outward normal
        ======  ==========  ===============
        "x0"    x = 0       (-1, 0, 0)
        "xL"    x = length  (1, 0, 0)
        "y0"    y = 0       (0, -1, 0)
        "yW"    y = width   (0, 1, 0)
        "z0"    z = 0       (0, 0, -1)
        "zH"    z = H       (0, 0, 1)
        ======  ==========  ===============

        As in ``sample_interior``, each point draws its own H. On the "zH"
        face, z therefore differs from one point to the next.

        Args:
            face: Name of the face, one of the keys in the table above.
            n: Number of points to draw on this face.

        Returns:
            A tuple ``(xyz, h, normal)``:

            - ``xyz``: coordinates on the face, shape ``(n, 3)``.
            - ``h``: thickness of each point's beam, shape ``(n, 1)``.
            - ``normal``: unit outward normal, shape ``(n, 3)``, the same
              for every point of a face.

        Raises:
            ValueError: If ``face`` is not one of the six names above.
        """

        if face not in _FACES:
            raise ValueError(f"Unknown face {face}, expected one of x0, xL, y0, yW, z0, zH")

        xyz, h = self.sample_interior(n)
        axis, direction = _FACES[face]
        value = {
            "x0": 0.0,
            "xL": self.length,
            "y0": 0.0,
            "yW": self.width,
            "z0": 0.0,
            "zH": h,
        }[face]
        xyz[:, axis : axis + 1] = value
        normal = torch.tensor(direction).expand(n, 3)
        return xyz, h, normal
