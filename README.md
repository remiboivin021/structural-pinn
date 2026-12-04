<a id="readme-top"></a>
<br />
<div align="center">
  <a href="https://github.com/remiboivin021/structural-pinn">
    <img src="docs/assets/pictures/logo.png" alt="Logo" width="80" height="80">
  </a>

<h3 align="center">structural-pinn</h3>

  <p align="center">
    Real-time 3D structural mechanics surrogate model built with Physics-Informed Neural Networks (PyTorch) and interactive PyVista visualization.
    <br />
    <a href="https://remiboivin021.github.io/structural-pinn/"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="https://github.com/remiboivin021/structural-pinn/issues">Report Bug</a>
  </p>
</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#development-setup">Development Setup</a></li>
      </ul>
    </li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>


## About The Project

**`structural-pinn`** is a modular Python package designed for **Computational Design** and **Scientific Machine Learning (SciML)** workflows. It demonstrates how Physics-Informed Neural Networks (PINNs) can accelerate traditional Finite Element Analysis (FEA) by predicting 3D structural deformations and Von Mises stress distributions in milliseconds.

Instead of relying on pre-computed simulation datasets, the model embeds **3D linear elasticity equations** (static equilibrium and Hooke's law) and **hard boundary conditions** directly into a PyTorch neural network via automatic differentiation (`autograd`). Parameterized by design variables such as beam thickness ($H$) and applied load ($F$), it enables product designers and engineers to explore mechanical trade-offs interactively in 3D through a live web interface powered by **Streamlit** and **PyVista**.

### Key Highlights
- **Mesh-free Physics Engine**: Solves 3D static equilibrium ($\nabla \cdot \boldsymbol{\sigma} = \mathbf{0}$) and constitutive laws using a mixed displacement-stress formulation.
- **Parametric Surrogate**: Generalizes across continuous design spaces (geometry & load variations) for sub-50 ms inference.
- **Decoupled Package Architecture**: Clean `src/` layout separating physics, training streams, and 3D mesh inference from the web UI.
- **Interactive 3D Web App**: Train the PINN live in the browser and inspect deformed 3D meshes colored by Von Mises stress in real time.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* [![Python][Python]][Python-url]
* [![Pytorch][Pytorch]][Pytorch-url]
* [![Docker][Hugging-Face]][Hugging-Face-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## Getting Started

Follow these steps to set up a local copy of the project.

### Prerequisites

- **Python** `>= 3.10`
- **PyTorch** `>= 2.1.0` (CPU, CUDA, or Apple Silicon MPS)
- *(Linux headless servers only)* `xvfb` and `libgl1` for off-screen PyVista 3D rendering

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/remiboivin021/structural-pinn.git
   cd structural-pinn
   ```

2. **Create a virtual environment and install the package**
   ```bash
   python -m venv .venv
   source .venv/bin/activate

   # Install core package
   pip install -e .
   ```

### Development Setup

1. **Install the development and documentation extras**
   ```bash
   pip install -e ".[dev,docs]"
   ```

2. **Install the Git hooks**

   The hooks run ruff, codespell and the test suite before each commit. They also check that commit messages follow the gitmoji convention.
   ```bash
   pre-commit install --hook-type pre-commit --hook-type commit-msg
   ```

3. **Run the checks manually**
   ```bash
   pre-commit run --all-files
   pytest
   mkdocs serve
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## Contact

Rémi Boivin - remiboivin021@gmail.com

Project Link: [structural-pinn](https://github.com/remiboivin021/structural-pinn)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[Python]: https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54
[Python-url]: https://python.org/
[Pytorch]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[Pytorch-url]: https://pytorch.org/
[Hugging-Face]: https://img.shields.io/badge/-HuggingFace-3B4252?style=for-the-badge&logo=huggingface
[Hugging-Face-url]: https://huggingface.co/
