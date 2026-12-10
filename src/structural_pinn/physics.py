from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Material:
    """Linear isotropic elastic material.

    The material is described by its Young's modulus E and its Poisson's
    ratio nu. The constitutive law uses the equivalent Lamé coefficients
    lambda and mu, derived from them.

    The modulus must use the same unit system as the geometry and loads
    (SI: pascals).

    Attributes:
        young: Young's modulus E. Must be > 0.
        poisson: Poisson's ratio nu. Must satisfy -1 < nu < 0.5. At 0.5
            the material is incompressible and lambda is infinite.
    """

    young: float
    poisson: float

    def __post_init__(self):
        """Validate the elastic constants.

        Raises:
            ValueError: If young <= 0, or if poisson is not in (-1, 0.5).
        """
        if self.young <= 0:
            raise ValueError(f"Young's modulus must be > 0, got {self.young}")
        if not -1 < self.poisson < 0.5:
            raise ValueError(f"Poisson's ratio must be in (-1, 0.5), got {self.poisson}")

    @property
    def lame_lambda(self) -> float:
        """First Lamé coefficient, E nu / ((1 + nu) (1 - 2 nu))."""
        nu = self.poisson
        return self.young * nu / ((1 + nu) * (1 - 2 * nu))

    @property
    def lame_mu(self) -> float:
        """Shear modulus, E / (2 (1 + nu))."""
        return self.young / (2 * (1 + self.poisson))


def spatial_gradient(f: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Differentiate a scalar field with respect to x, y and z.

    The gradient keeps its own graph (``create_graph=True``), so a loss
    built from it can still be backpropagated to the network weights.
    Only the spatial columns are returned: H and F are design variables,
    not coordinates.

    Each row of ``f`` must depend only on the same row of ``inputs``, as
    for a pointwise network. Summing ``f`` over the rows then gives every
    point its own gradient in one call.

    Args:
        f: Scalar field, shape ``(n, 1)``, computed from ``inputs``.
        inputs: Points, shape ``(n, 5)``, columns ``x, y, z, H, F``,
            with ``requires_grad`` set.

    Returns:
        The gradient ``(df/dx, df/dy, df/dz)``, shape ``(n, 3)``.
    """
    (grad,) = torch.autograd.grad(f, inputs, grad_outputs=torch.ones_like(f), create_graph=True)
    return grad[:, :3]


def equilibrium_residual(sigma: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Residual of the static equilibrium, div(sigma) = 0.

    No body force is applied. Component i of the residual is the sum
    over j of d(sigma_ij)/d(x_j), with sigma rebuilt as a symmetric
    tensor from its Voigt components.

    Args:
        sigma: Stress in Voigt order, shape ``(n, 6)``, columns
            ``s_xx, s_yy, s_zz, s_xy, s_yz, s_xz``, computed from
            ``inputs``.
        inputs: Points, shape ``(n, 5)``, with ``requires_grad`` set.

    Returns:
        The residual ``(r_x, r_y, r_z)``, shape ``(n, 3)``. It is zero
        where sigma is in equilibrium.
    """
    # grad_s[k][:, j] = d(sigma_k)/dx_j, one (n, 3) gradient per Voigt component.
    grad_s = [spatial_gradient(s, inputs) for s in sigma.split(1, dim=1)]

    def d(k, j):
        return grad_s[k][:, j : j + 1]

    s_xx, s_yy, s_zz, s_xy, s_yz, s_xz = range(6)
    x, y, z = range(3)
    return torch.cat(
        [
            d(s_xx, x) + d(s_xy, y) + d(s_xz, z),
            d(s_xy, x) + d(s_yy, y) + d(s_yz, z),
            d(s_xz, x) + d(s_yz, y) + d(s_zz, z),
        ],
        dim=1,
    )


def constitutive_residual(
    u: torch.Tensor,
    sigma: torch.Tensor,
    inputs: torch.Tensor,
    material: Material,
) -> torch.Tensor:
    """Residual of Hooke's law, sigma - C : epsilon(u).

    The strain is the symmetric part of the displacement gradient,
    epsilon = (grad u + grad u^T) / 2. The stress it implies is
    lambda tr(epsilon) I + 2 mu epsilon. For a shear component this
    gives, for example, s_xy = mu (du_x/dy + du_y/dx).

    Args:
        u: Displacement, shape ``(n, 3)``, computed from ``inputs``.
        sigma: Stress in Voigt order, shape ``(n, 6)``.
        inputs: Points, shape ``(n, 5)``, with ``requires_grad`` set.
        material: Elastic constants.

    Returns:
        The residual in Voigt order, shape ``(n, 6)``. It is zero where
        sigma matches the stress implied by u.
    """
    # grad_u[i][:, j] = du_i/dx_j, one (n, 3) gradient per displacement component.
    grad_u = [spatial_gradient(u_i, inputs) for u_i in u.split(1, dim=1)]

    def d(i, j):
        return grad_u[i][:, j : j + 1]

    u_x, u_y, u_z = range(3)
    x, y, z = range(3)
    lam, mu = material.lame_lambda, material.lame_mu
    trace = d(u_x, x) + d(u_y, y) + d(u_z, z)
    hooke = torch.cat(
        [
            lam * trace + 2 * mu * d(u_x, x),
            lam * trace + 2 * mu * d(u_y, y),
            lam * trace + 2 * mu * d(u_z, z),
            mu * (d(u_x, y) + d(u_y, x)),
            mu * (d(u_y, z) + d(u_z, y)),
            mu * (d(u_x, z) + d(u_z, x)),
        ],
        dim=1,
    )
    return sigma - hooke


def traction(sigma: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Traction vector sigma . n on a surface.

    Each point uses its own stress and its own unit normal, for example
    the outward normals returned by ``Beam.sample_face``. On a free face
    the traction must be zero, so this vector is the residual there.

    Args:
        sigma: Stress in Voigt order, shape ``(n, 6)``, columns
            ``s_xx, s_yy, s_zz, s_xy, s_yz, s_xz``.
        normal: Unit outward normal, shape ``(n, 3)``.

    Returns:
        The traction ``(t_x, t_y, t_z)``, shape ``(n, 3)``.
    """
    s_xx, s_yy, s_zz, s_xy, s_yz, s_xz = sigma.split(1, dim=1)
    n_x, n_y, n_z = normal.split(1, dim=1)
    return torch.cat(
        [
            s_xx * n_x + s_xy * n_y + s_xz * n_z,
            s_xy * n_x + s_yy * n_y + s_yz * n_z,
            s_xz * n_x + s_yz * n_y + s_zz * n_z,
        ],
        dim=1,
    )


def load_residual(
    sigma: torch.Tensor,
    inputs: torch.Tensor,
    normal: torch.Tensor,
    width: float,
) -> torch.Tensor:
    """Residual of the traction condition on the loaded end, x = L.

    The load F of each point is a total force pointing down, along -z.
    It is spread uniformly over the end face of that point's beam, whose
    area is W x H, so the prescribed traction is (0, 0, -F / (W H)). A
    positive F therefore bends the beam downwards.

    Args:
        sigma: Stress in Voigt order, shape ``(n, 6)``.
        inputs: Points on the loaded face, shape ``(n, 5)``, columns
            ``x, y, z, H, F``. H and F are read per point.
        normal: Unit outward normal of the loaded face, shape ``(n, 3)``.
        width: Beam width W, the same for every point.

    Returns:
        The residual ``sigma . n - t_prescribed``, shape ``(n, 3)``. It
        is zero where the stress carries the applied load.
    """
    _, _, _, h, f = inputs.split(1, dim=1)
    zero = torch.zeros_like(f)
    prescribed = torch.cat([zero, zero, -f / (width * h)], dim=1)
    return traction(sigma, normal) - prescribed


def von_mises(sigma: torch.Tensor) -> torch.Tensor:
    """Von Mises equivalent stress.

    The yield criterion compares this scalar with the yield strength of
    the material. It depends only on the deviatoric part of the stress,
    so a hydrostatic pressure leaves it unchanged:

        sqrt(((s_xx - s_yy)^2 + (s_yy - s_zz)^2 + (s_zz - s_xx)^2) / 2
             + 3 (s_xy^2 + s_yz^2 + s_xz^2))

    The square root has an infinite derivative at zero, so the gradient
    is not finite at a stress-free point. Use it to evaluate a design,
    not inside a training loss.

    Args:
        sigma: Stress in Voigt order, shape ``(n, 6)``, columns
            ``s_xx, s_yy, s_zz, s_xy, s_yz, s_xz``.

    Returns:
        The equivalent stress, shape ``(n, 1)``, always >= 0.
    """
    s_xx, s_yy, s_zz, s_xy, s_yz, s_xz = sigma.split(1, dim=1)
    normal = ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2) / 2
    shear = 3 * (s_xy**2 + s_yz**2 + s_xz**2)
    return torch.sqrt(normal + shear)
