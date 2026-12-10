from dataclasses import dataclass

import torch

from structural_pinn.geometry import Beam
from structural_pinn.physics import Material


@dataclass(frozen=True)
class Scaling:
    """Reference scales that make the network and the residuals order one.

    A tanh network with standard initialization takes inputs and produces
    outputs of order one. The physical problem does not: with steel, the
    stress is of order 1e6 to 1e8 Pa and the displacement of order 1e-4 m.
    The scales below map between the two worlds, and divide each physics
    residual by its natural size so that no term of the loss dominates.

    The scales are fixed for a whole training run. They come from the
    largest load and the thinnest beam, so a zero load at one point does
    not make them vanish.

    Attributes:
        input_low: Lower bound of each input column x, y, z, H, F.
        input_high: Upper bound of each input column.
        length: Reference length L_ref, the beam length.
        stress: Reference stress sigma_ref, the mean traction of the
            largest load on the thinnest end face, f_max / (W h_min).
        displacement: Reference displacement u_ref, sigma_ref L / E.
    """

    input_low: tuple[float, ...]
    input_high: tuple[float, ...]
    length: float
    stress: float
    displacement: float

    @classmethod
    def from_problem(cls, beam: Beam, material: Material, f_max: float) -> "Scaling":
        """Derive the scales from the beam family, the material and the load range.

        Args:
            beam: Beam family; its bounds give the input ranges.
            material: Elastic constants; E links stress and displacement.
            f_max: Largest load F of the training range. F is drawn in
                [0, f_max].

        Raises:
            ValueError: If f_max <= 0.
        """
        if f_max <= 0:
            raise ValueError(f"f_max must be > 0, got {f_max}")
        stress = f_max / (beam.width * beam.h_min)
        return cls(
            input_low=(0.0, 0.0, 0.0, beam.h_min, 0.0),
            input_high=(beam.length, beam.width, beam.h_max, beam.h_max, f_max),
            length=beam.length,
            stress=stress,
            displacement=stress * beam.length / material.young,
        )

    @classmethod
    def identity(cls) -> "Scaling":
        """Scaling that changes nothing: inputs in [-1, 1], unit scales."""
        return cls(
            input_low=(-1.0,) * 5,
            input_high=(1.0,) * 5,
            length=1.0,
            stress=1.0,
            displacement=1.0,
        )

    @property
    def equilibrium_scale(self) -> float:
        """Natural size of div(sigma): a stress over a length."""
        return self.stress / self.length

    def normalize_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map each input column from [low, high] to [-1, 1].

        A column whose range is empty, such as H for a beam of fixed
        thickness, is mapped to 0 instead of dividing by zero. The
        division itself must also avoid a zero span: torch.where still
        backpropagates through the branch it discards, and 0 / 0 there
        would make the gradient NaN.

        Args:
            inputs: Physical inputs, shape ``(n, 5)``.

        Returns:
            Normalized inputs, shape ``(n, 5)``.
        """
        low = inputs.new_tensor(self.input_low)
        high = inputs.new_tensor(self.input_high)
        span = high - low
        safe_span = torch.where(span > 0, span, torch.ones_like(span))
        normalized = 2 * (inputs - low) / safe_span - 1
        return torch.where(span > 0, normalized, torch.zeros_like(normalized))
