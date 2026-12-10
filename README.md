# ghgf

A modular **generalized Hierarchical Gaussian Filter** in pure Python and NumPy, following

> Weber, L. A., Waade, P. T., Legrand, N., Mølgaard, A. M., & Mathys, C. (2026).
> *The generalized Hierarchical Gaussian Filter.* [arXiv:2305.10937](https://arxiv.org/abs/2305.10937)

You build belief-updating models from small nodes. Parents predict either the **value** or the
**volatility** of their children, through linear or nonlinear coupling functions. The network
works out the update order itself.

## Install

```bash
pip install "git+https://github.com/AndrewSolberg/ghgf"
```

Needs Python 3.9+ and NumPy (installed automatically). Add `[examples]` to also get Matplotlib and
SciPy, which the demo and tutorials use:

```bash
pip install "ghgf[examples] @ git+https://github.com/AndrewSolberg/ghgf"
```

In Colab or Jupyter, run `%pip install "git+https://github.com/AndrewSolberg/ghgf"` in a cell.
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

## Features

- Node types: continuous state, continuous input (with optional noise parent), binary state, binary input
- Value and volatility coupling, any number of parents and children per node
- Nonlinear value coupling: linear, ReLU, saturation, tanh, sigmoid, softplus, square, or your own
- Missing data (NaN), irregular time steps, trial-by-trial `step()` for online use
- Checked against the classic HGF equations (TAPAS) to 1e-10

## Repository contents

The source repository also has a demo (`demo.py`), tests (`test_ghgf.py`), an HTML reference with an
interactive playground (`docs/index.html`), and five Google Colab tutorials (`tutorials/`).

## License

MIT. See `LICENSE`.
