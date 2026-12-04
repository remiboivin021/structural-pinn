# structural-pinn

**Real-time 3D structural mechanics surrogate built with Physics-Informed Neural Networks (PyTorch) and interactive PyVista visualization.**

`structural-pinn` is a modular Python package for **Computational Design** and **Scientific Machine Learning (SciML)** workflows. It shows how Physics-Informed Neural Networks (PINNs) can speed up traditional Finite Element Analysis (FEA). The model predicts 3D structural deformations and Von Mises stress distributions in milliseconds.

!!! warning "Project status"
    The project is in **alpha** (`0.1.0`). APIs and documentation can change without notice.

## Why a PINN surrogate?

A classic FEA run solves one geometry and one load case at a time. Each design change means a new mesh and a new solve. A parametric PINN learns the solution over a continuous design space, so one trained network answers many "what if" questions instantly.

| | Classic FEA | `structural-pinn` |
|---|---|---|
| Training data | Not applicable | None: physics drives the loss |
| Mesh | Required for each solve | Mesh-free collocation points |
| Design change | New solve | New forward pass |
| Response time | Seconds to hours | Target below 50 ms to 1 minute |

## How it works

The network does not learn from pre-computed simulation datasets. Instead, the loss embeds the governing physics directly, through PyTorch automatic differentiation (`autograd`):

- **Static equilibrium**: $\nabla \cdot \boldsymbol{\sigma} = \mathbf{0}$ in the 3D domain.
- **Constitutive law**: linear elastic Hooke's law links strain and stress.
- **Mixed formulation**: the network predicts both displacement $\mathbf{u}$ and stress $\boldsymbol{\sigma}$.
- **Hard boundary conditions**: the output layer enforces supports exactly, so the optimizer does not have to.

The network takes design variables as extra inputs, for example beam thickness $H$ and applied load $F$. One trained model therefore covers a family of geometries and load cases.

## Key features

- **Mesh-free physics engine**: solves 3D static equilibrium and constitutive laws without a pre-built FEA mesh.
- **Parametric surrogate**: generalizes across continuous geometry and load variations, with sub-50 ms inference as the target.
- **Decoupled package architecture**: a `src/` layout keeps geometry, model, training and inference apart from the web UI.
- **Interactive 3D web app**: train the PINN live in the browser with **Streamlit**, then inspect deformed meshes colored by Von Mises stress with **PyVista**.


## Built with

- [Python](https://python.org/)
- [PyTorch](https://pytorch.org/)

## Project links

- Source code: [structural-pinn](https://github.com/remiboivin021/structural-pinn)
- Documentation: [remiboivin021.github.io/structural-pinn](https://remiboivin021.github.io/structural-pinn/)
- Issue tracker: [GitHub issues](https://github.com/remiboivin021/structural-pinn/issues)
