import torch
from torch import nn

from structural_pinn.scaling import Scaling


class MixedMLP(nn.Module):
    """Mixed-formulation network that predicts displacement and stress.

    The network maps a collocation point and its design variables to the
    displacement u and the stress sigma at that point. Predicting sigma
    directly, instead of deriving it from u, keeps the physics residuals
    at first-order derivatives, which trains more stably than the
    second-order derivatives of a displacement-only network.

    The physics loss differentiates the outputs with respect to the
    inputs, so every activation must be smooth: tanh is used, not ReLU,
    whose second derivative is zero everywhere.

    The clamped end at x = 0 is a hard constraint: the raw displacement
    is multiplied by x / L_ref, so u is exactly zero there for any
    weights and the loss needs no clamp term. sigma is left free, since
    the stress is largest at the clamp.

    The layers work on dimensionless values of order one. A ``Scaling``
    maps the physical inputs to [-1, 1] before the first layer and turns
    the raw outputs back into physical units: u_ref for u, sigma_ref for
    sigma. The clamp factor uses the physical x, which is exactly zero on
    the clamped face, not the normalized x, which is -1 there.

    ======  =====  ==================================
    tensor  width  columns
    ======  =====  ==================================
    input   5      x, y, z, H, F
    u       3      u_x, u_y, u_z
    sigma   6      s_xx, s_yy, s_zz, s_xy, s_yz, s_xz
    ======  =====  ==================================

    sigma holds the six independent components of the symmetric stress
    tensor, in Voigt order. All quantities use the same unit system as
    the geometry (SI: metres, newtons, pascals).

    Attributes:
        N_INPUTS: Number of input columns.
        N_U: Number of displacement components.
        N_SIGMA: Number of independent stress components.
        DEFAULT_HIDDEN: Default number of neurons per hidden layer.
        DEFAULT_DEPTH: Default number of hidden layers.
        net: Fully connected layers, from N_INPUTS to N_U + N_SIGMA.
        scaling: Input bounds and output scales.
    """

    N_INPUTS = 5  # x, y, z, H, F
    N_U = 3  # ux, uy, uz
    N_SIGMA = 6  # sxx, syy, szz, sxy, syz, sxz

    # Tuning values, expected to change: no test pins them.
    DEFAULT_HIDDEN = 64
    DEFAULT_DEPTH = 4

    def __init__(
        self,
        hidden: int = DEFAULT_HIDDEN,
        depth: int = DEFAULT_DEPTH,
        scaling: Scaling | None = None,
    ):
        """Build the fully connected layers.

        Args:
            hidden: Number of neurons in each hidden layer.
            depth: Number of hidden layers.
            scaling: Input bounds and output scales. Defaults to
                ``Scaling.identity()``, which changes nothing.
        """
        super().__init__()
        self.scaling = Scaling.identity() if scaling is None else scaling
        in_features = self.N_INPUTS
        layers = []

        for _ in range(depth):
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.Tanh())
            in_features = hidden
        layers.append(nn.Linear(in_features, self.N_U + self.N_SIGMA))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict displacement and stress at each input point.

        Call it as ``model(inputs)``, not ``model.forward(inputs)``:
        ``nn.Module.__call__`` runs the registered hooks, then this method.

        Args:
            inputs: One row per point, shape ``(n, 5)``, columns
                ``x, y, z, H, F``. Set ``requires_grad`` on it to
                differentiate the outputs with respect to the inputs.

        Returns:
            A tuple ``(u, sigma)``:

            - ``u``: displacement, shape ``(n, 3)``, exactly zero where
              ``x = 0``.
            - ``sigma``: stress in Voigt order, shape ``(n, 6)``.

        Raises:
            ValueError: If ``inputs`` does not have 5 columns.
        """
        if inputs.shape[1] != self.N_INPUTS:
            raise ValueError(
                f"Expected {self.N_INPUTS} input columns (x, y, z, H, F), got {inputs.shape[1]}"
            )
        scaling = self.scaling
        out = self.net(scaling.normalize_inputs(inputs))
        u_raw = out[:, : self.N_U]
        clamp = inputs[:, 0:1] / scaling.length
        u = scaling.displacement * clamp * u_raw
        sigma = scaling.stress * out[:, self.N_U :]

        return (u, sigma)
