# ghgf

A modular **generalized Hierarchical Gaussian Filter** in pure Python and NumPy, following

> Weber, L. A., Waade, P. T., Legrand, N., Møller, A. H., Stephan, K. E., & Mathys, C. (2026).
> The generalized hierarchical Gaussian filter. *eLife, 15*, Article RP110174. https://doi.org/10.7554/eLife.110174.1

You build belief-updating models from small nodes. Parents predict either the **value** or the
**volatility** of their children, through linear or nonlinear coupling functions. The network
works out the update order itself.

## Install

```bash
pip install ghgf
```

Needs Python 3.9+ and NumPy (installed automatically). Add `[examples]` to also get Matplotlib and
SciPy, which the demo and tutorials use:

```bash
pip install "ghgf[examples]"
```

In Colab or Jupyter, run `%pip install ghgf` in a cell. For the latest unreleased code, install
from GitHub instead: `pip install "git+https://github.com/AndrewSolberg/ghgf"`.
Full documentation, including an in-browser playground, is in `docs/index.html`.

## Quick start

```python
import numpy as np
from ghgf import binary_hgf

u = np.array([1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0])      # binary outcomes
net = binary_hgf(n_levels=3, omega=[-3.0, -6.0], kappa=1.0)
traj = net.fit(u)

traj["x2"]["mu"]     # belief about the log-odds that u = 1
traj["x3"]["mu"]     # belief about volatility
net.surprise()       # total surprise (negative log-likelihood), in nats
```

Or build a network yourself:

```python
from ghgf import Network, ContinuousInputNode, ContinuousStateNode, coupling

net = Network()
net.add_nodes(
    ContinuousInputNode("u", eps=-2.0),
    ContinuousStateNode("x1", omega=-3.0),
    ContinuousStateNode("x2", omega=-5.0),
    ContinuousStateNode("drift", omega=-6.0),
)
net.value_coupling("x1", "u")
net.volatility_coupling("x2", "x1", strength=1.0)
net.value_coupling("drift", "x1", strength=0.5, coupling=coupling.tanh())
traj = net.fit({"u": data})
print(net.summary())
```

Run many models at once by giving a parameter as an array, one value per model:

```python
omega2 = np.linspace(-6, -1, 200)
net = binary_hgf(3, omega=[omega2, -6.0], on_negative_precision="nan")
net.fit(u)                                   # all 200 models in one pass
best = omega2[np.argmin(net.surprise())]     # net.surprise() has one total per model
```

Inputs can also have one column per model, for example one subject per column. Each model gives the same
results as when it runs on its own; batches of a few hundred to a few thousand models are typically 20 to 80
times faster than a loop.

## Features

- Node types: continuous state, continuous input (with optional noise parent), binary state, binary input
- Value and volatility coupling, any number of parents and children per node
- Nonlinear value coupling: linear, ReLU, saturation, tanh, sigmoid, softplus, square, or your own
- Missing data (NaN), irregular time steps, trial-by-trial `step()` for online use
- Batches: any parameter or input can be an array, to fit grids, groups of subjects, or recovery studies in one pass
- Checked against the classic HGF equations (TAPAS) to 1e-10, and batches against single models to 1e-12

## Repository contents

The source repository also has a demo (`demo.py`), tests (`test_ghgf.py`), an HTML reference with an
interactive playground (`docs/index.html`), and five Google Colab tutorials (`tutorials/`).

## License

MIT. See `LICENSE`.
