"""Build the ghgf tutorial notebooks (Google Colab friendly).

Usage (from anywhere):

    python build_notebooks.py                 # (re)generate tutorials/*.ipynb
    python build_notebooks.py --check         # regenerate, then run every notebook
    python build_notebooks.py --check --figures DIR   # ... and save each figure as PNG in DIR
    python build_notebooks.py --check --verbose       # ... and print each notebook's output

The notebooks are written as plain nbformat-v4 JSON with the standard library
only. The first code cell of every notebook embeds the *current* source of
``../ghgf/*.py`` (read at build time), so re-run this script after changing
the package to keep the notebooks in sync.

``--check`` concatenates the code cells of each notebook into a script and
runs it in a fresh Python subprocess (MPLBACKEND=Agg) inside an empty
temporary directory, with ``generalized_HGF`` *not* on ``sys.path``. The only
way to get ``ghgf`` there is the embedded copy in the setup cell, so that path
is exercised too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_DIR = HERE.parent / "ghgf"

PAPER = (
    "Weber, L. A., Waade, P. T., Legrand, N., Møller, A. H., Stephan, K. E., & Mathys, C. (2026). "
    "The generalized hierarchical Gaussian filter. *eLife, 15*, Article RP110174. https://doi.org/10.7554/eLife.110174.1"
)


# =============================================================================
# notebook JSON helpers
# =============================================================================
def _lines(text: str) -> list[str]:
    text = text.strip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str, **metadata) -> dict:
    return {"cell_type": "code", "metadata": dict(metadata), "source": _lines(text),
            "outputs": [], "execution_count": None}


def notebook(stem: str, cells: list[dict]) -> dict:
    for i, c in enumerate(cells):
        c["id"] = f"{stem[:2]}-cell-{i:02d}"
        # keep a stable key order: id, cell_type, metadata, source, (outputs, execution_count)
        cells[i] = {"id": c.pop("id"), **c}
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {
                "name": "python",
                "version": "3.10",
                "mimetype": "text/x-python",
                "file_extension": ".py",
                "pygments_lexer": "ipython3",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "nbconvert_exporter": "python",
            },
        },
        "cells": cells,
    }


# =============================================================================
# the Colab setup cell (embeds ghgf/*.py)
# =============================================================================
def read_package() -> dict[str, str]:
    files = sorted(PKG_DIR.glob("*.py"))
    if not files:
        raise SystemExit(f"No package sources found in {PKG_DIR}")
    return {f.name: f.read_text(encoding="utf-8") for f in files}


def setup_cell(sources: dict[str, str]) -> dict:
    digest = hashlib.sha256("".join(k + v for k, v in sources.items()).encode("utf-8")).hexdigest()[:12]
    embedded = []
    for name, text in sources.items():
        embedded.append(f"    {name!r}: (")
        for line in text.splitlines(keepends=True) or [""]:
            embedded.append(f"        {line!r}")
        embedded.append("    ),")
    body = "\n".join(embedded)
    src = f'''#@title Setup — run this cell first {{ display-mode: "form" }}
#@markdown Makes the `ghgf` package importable. In Colab it writes the package
#@markdown files embedded below to `./ghgf/`; on your own machine it just imports it.
import importlib
import os
import sys

# ghgf source files, embedded by tutorials/build_notebooks.py (sha256 {digest})
_GHGF_FILES = {{
{body}
}}


def _load_ghgf():
    try:
        import ghgf  # already importable (installed, uploaded, or on the path)
        return ghgf
    except ImportError:
        pass
    parent = os.path.abspath("..")
    if os.path.isfile(os.path.join(parent, "ghgf", "__init__.py")):
        sys.path.insert(0, parent)  # running from generalized_HGF/tutorials/ on your machine
    else:  # e.g. Google Colab: write the embedded copy to ./ghgf/
        os.makedirs("ghgf", exist_ok=True)
        for fname, text in _GHGF_FILES.items():
            with open(os.path.join("ghgf", fname), "w", encoding="utf-8") as fh:
                fh.write(text)
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
    importlib.invalidate_caches()
    import ghgf
    return ghgf


ghgf = _load_ghgf()
print("ghgf is ready, loaded from", os.path.dirname(os.path.abspath(ghgf.__file__)))'''
    return code(src, cellView="form")


SETUP_MD = md("""
## 0 · Setup

Run the next cell first. On **Google Colab** it writes a copy of the `ghgf` package (embedded in the
cell, hidden behind the form) to `./ghgf/` and imports it. On your own machine, if the notebook sits
in `generalized_HGF/tutorials/`, it simply imports the package from the folder above.

*Alternative:* upload the package yourself — in Colab's **Files** panel (folder icon on the left)
create a folder `ghgf` and upload the `.py` files from `generalized_HGF/ghgf/` into it (`__init__.py`,
`nodes.py`, `coupling.py`, `network.py`, `builders.py`). The setup cell then uses your uploaded copy.
""")


def header(number: str, title: str, learn: list[str], intro: str = "") -> dict:
    items = "\n".join(f"- {x}" for x in learn)
    extra = f"\n{intro.strip()}\n" if intro else ""
    return md(f"""
# {number} · {title}

A hands-on tutorial for **`ghgf`**, a small pure-Python implementation of the *generalized
Hierarchical Gaussian Filter* (gHGF):

> {PAPER}

Equation numbers such as "eq. 35" refer to that paper, as in the comments of the package source.
{extra}
**What you'll learn**
{items}
""")


# =============================================================================
# 01 · Getting started
# =============================================================================
def nb01() -> list[dict]:
    return [
        header("01", "Getting started with the generalized HGF", [
            "what the HGF does, in plain words",
            "how to build a 3-level **binary HGF** with the `binary_hgf` template",
            "how to run it on a sequence of outcomes (`net.fit`) and plot the beliefs",
            "how to read the results (`Trajectories`, surprise) and inspect a network (`net.summary()`)",
            "how the parameter $\\omega_2$ sets the learning rate",
        ]),
        SETUP_MD,
        "SETUP",
        md(r"""
## 1 · What does the HGF do?

Imagine a game where, on every trial, a light is either **on (1)** or **off (0)**. For a while it is
mostly on, then mostly off, and every now and then the rule secretly flips. How should you learn?

The HGF answers this with a **hierarchy of beliefs**:

| level | hidden quantity | in plain words |
|---|---|---|
| $x_1$ | the outcome on this trial (0 or 1) | "will the light be on?" |
| $x_2$ | the *tendency* towards 1, in log-odds: $p(x_1 = 1) = s(x_2)$ | "how likely is *on* right now?" |
| $x_3$ | the log-*volatility* of $x_2$ | "how fast is that likelihood changing?" |

Here $s(x) = 1/(1+e^{-x})$ is the logistic sigmoid. For every hidden quantity the HGF keeps a Gaussian
belief with a **mean** $\mu$ and a **precision** $\pi$ (precision = 1/variance, i.e. how confident it is).
On every trial each node

1. **predicts** (top-down) what it expects before seeing the data: $\hat\mu$ and $\hat\pi$,
2. receives a **prediction error** from below once the outcome is observed,
3. **updates** (bottom-up): roughly
   $\mu \leftarrow \hat\mu + \dfrac{\text{precision of the evidence}}{\pi} \times \text{prediction error}$.

Learning is therefore *precision-weighted*: when you are uncertain (small $\pi$) you update a lot; when you
are confident you update a little. The top level $x_3$ controls how quickly beliefs about $x_2$ lose
precision between trials, so in a volatile world learning speeds up.

The generative model ("how the world works" according to the agent) is (eqs. 8 and 15)

$$x_3^{(k)} \sim \mathcal N\big(x_3^{(k-1)},\, e^{\omega_3}\big), \qquad
x_2^{(k)} \sim \mathcal N\big(x_2^{(k-1)},\, e^{\kappa x_3^{(k-1)} + \omega_2}\big), \qquad
x_1^{(k)} \sim \mathrm{Bernoulli}\big(s(x_2^{(k)})\big).$$

The **generalized** HGF turns this into a modular toolbox: networks of nodes connected by two kinds of edges,
**value coupling** (a parent shifts a child's mean) and **volatility coupling** (a parent sets a child's step
size), with optional nonlinear value couplings. The classic binary and continuous HGFs are two ready-made
networks (`binary_hgf`, `continuous_hgf`); notebook 03 shows how to build your own.
"""),
        code(r"""
import numpy as np
import matplotlib.pyplot as plt
from ghgf import binary_hgf

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
"""),
        md(r"""
## 2 · A simulated reversal-learning task

We simulate 280 trials. The probability that the light is on switches between blocks (0.8 → 0.2 → …),
and the last block is pure chance (0.5). `np.random.default_rng(seed)` makes the simulation reproducible.
"""),
        code(r"""
rng = np.random.default_rng(seed=7)
p_true = np.repeat([0.8, 0.2, 0.8, 0.2, 0.9, 0.1, 0.5], [60, 40, 40, 30, 30, 30, 50])
u = (rng.random(p_true.size) < p_true).astype(float)   # 1 = light on, 0 = off
trials = np.arange(u.size)
print(f"{u.size} trials; first 20 outcomes: {u[:20].astype(int)}")

fig, ax = plt.subplots(figsize=(10, 2.8))
ax.plot(trials, p_true, color="0.35", lw=2, label="true p(u = 1)")
ax.scatter(trials, u, s=8, color="0.45", alpha=0.5, label="outcome u")
ax.set(xlabel="trial", ylabel="probability / outcome", title="Simulated reversal-learning task")
ax.legend(loc="center right", frameon=False)
plt.show()
"""),
        md(r"""
## 3 · Build a binary HGF

`binary_hgf` returns an ordinary `Network` with an input node `u`, a binary state `x1`, and continuous
states `x2`, `x3`. The per-level parameters (`mu`, `pi`, `omega`, …) are given for the **continuous** levels
$x_2, x_3$, so they are lists of length `n_levels - 1`.

| argument | meaning |
|---|---|
| `mu`, `pi` | initial belief (mean, precision) of $x_2$, $x_3$ |
| `omega` | tonic log-volatility $\omega_2, \omega_3$: how much each level is expected to drift per trial |
| `kappa` | strength of the volatility coupling $x_3 \to x_2$ |

`net.summary()` lists the nodes, their parameters, the couplings and the order in which nodes are processed.
"""),
        code(r"""
net = binary_hgf(
    n_levels=3,
    mu=[0.0, 1.0],       # initial means of x2, x3
    pi=[1.0, 1.0],       # initial precisions of x2, x3
    omega=[-3.0, -6.0],  # tonic volatilities omega_2, omega_3
    kappa=1.0,           # volatility coupling x3 -> x2
)
print(net.summary())
"""),
        md(r"""
Reading the summary:

* `x2 -[value, alpha=1]-> x1`: $x_2$ predicts the *value* of $x_1$ (through the sigmoid);
  `x3 -[volatility, kappa=1]-> x2`: $x_3$ predicts the *volatility* of $x_2$.
* **prediction order** runs top-down (parents before children), **update order** runs bottom-up
  (children before parents). The network works these orders out for you.

## 4 · Run the filter

`net.fit(u)` resets the network, runs it over all trials and returns a `Trajectories` object.
"""),
        code(r"""
traj = net.fit(u)
print(traj)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax1.plot(trials, p_true, color="0.45", lw=1.5, label="true p(u = 1)")
ax1.scatter(trials, u, s=8, color="0.45", alpha=0.45, label="outcome u")
ax1.plot(trials, sigmoid(traj["x2"]["mu"]), color="C0", lw=2, label=r"belief $s(\mu_2)$")
ax1.set(ylabel="p(u = 1)", title="Binary HGF: belief after each trial")
ax1.legend(loc="lower left", frameon=False, fontsize=9)
ax2.plot(trials, traj["x3"]["mu"], color="C1", lw=2, label=r"$\mu_3$ (log-volatility)")
ax2.set(xlabel="trial", ylabel=r"$\mu_3$")
ax2.legend(frameon=False, fontsize=9)
plt.show()
"""),
        md(r"""
The belief $s(\mu_2)$ follows the true probability with a short lag after every reversal. $\mu_3$ rises
when the reversals start to pile up: the model learns that the world is volatile and becomes more willing
to change its mind.

## 5 · Reading `Trajectories`

`Trajectories` is a dictionary `{node name: {field: array over trials}}` plus a per-trial array
`traj.surprise`. Which fields exist depends on the node type:

| field | meaning |
|---|---|
| `mu`, `pi` | posterior mean and precision **after** the trial |
| `mu_hat`, `pi_hat` | prediction **before** the trial |
| `vape` | value prediction error $\delta = \mu - \hat\mu$ (eq. 41) |
| `vope` | volatility prediction error $\Delta$ (eq. 42) |
| `gamma` | volatility weighting $\gamma = \Omega\,\hat\pi$ (eq. 43) |
| `value`, `surprise_value` | (input nodes) the observation and its surprise |

For the binary node `x1`, `mu_hat` is the predicted probability $\hat\mu_1 = s(\hat\mu_2)$ (eq. 80).
"""),
        code(r"""
for name, fields in traj.items():
    print(f"{name:>3}: {', '.join(fields)}")

print()
print("posterior mean of x2, trials 0-4:", np.round(traj["x2"]["mu"][:5], 3))
print("predicted p(u=1),     trials 0-4:", np.round(traj["x1"]["mu_hat"][:5], 3))
print("surprise,             trials 0-4:", np.round(traj.surprise[:5], 3))
print(f"total surprise: {traj.total_surprise():.2f} nats (net.surprise() gives the same: {net.surprise():.2f})")
"""),
        md(r"""
### Surprise

The **surprise** of an outcome is its negative log-probability under the model's prediction
(eq. 79 for binary inputs):

$$S^{(k)} = -\log p\big(u^{(k)}\big) = \begin{cases} -\log \hat\mu_1^{(k)} & u^{(k)} = 1 \\ -\log\big(1 - \hat\mu_1^{(k)}\big) & u^{(k)} = 0 \end{cases}$$

Summed over trials this is a negative log-likelihood, which is what we minimise to fit parameters in
notebook 04. Let's check the formula by hand and look at when the model is surprised.
"""),
        code(r"""
p_hat = traj["x1"]["mu_hat"]
by_hand = -np.log(np.where(u == 1, p_hat, 1 - p_hat))
print("matches traj.surprise:", np.allclose(by_hand, traj.surprise))

reversals = np.flatnonzero(np.diff(p_true)) + 1
fig, ax = plt.subplots(figsize=(10, 2.8))
ax.plot(trials, traj.surprise, color="C3", lw=1, label="surprise per trial")
for r in reversals:
    ax.axvline(r, color="0.6", ls="--", lw=1)
ax.set(xlabel="trial", ylabel="surprise (nats)", title="Surprise is high right after reversals (dashed lines)")
ax.legend(frameon=False, loc="upper left")
plt.show()
"""),
        md(r"""
## 6 · Trial by trial with `step`

`fit` is a loop over `net.step(observations)`. You can call `step` yourself, e.g. to run the model online.
It returns the trial's surprise; the nodes keep their current beliefs as attributes. `net.reset()` restores
the initial beliefs (`fit` does this for you).
"""),
        code(r"""
net.reset()
for k in range(5):
    s = net.step({"u": u[k]})
    x2 = net["x2"]
    print(f"trial {k}: u={int(u[k])}  predicted p={net['x1'].mu_hat:.3f}  surprise={s:.3f}"
          f"  ->  mu2={x2.mu:+.3f}, pi2={x2.pi:.3f}")
"""),
        md(r"""
## 7 · How $\omega_2$ sets the learning rate

For this network the update of $x_2$ is (eqs. 35, 37 and 85–86):

$$\hat\pi_2 = \frac{1}{1/\pi_2^{(k-1)} + e^{\kappa\mu_3^{(k-1)} + \omega_2}}, \qquad
\pi_2 = \hat\pi_2 + \hat\mu_1(1 - \hat\mu_1), \qquad
\mu_2 = \hat\mu_2 + \frac{1}{\pi_2}\,\big(u - \hat\mu_1\big).$$

The prediction error $u - \hat\mu_1$ is scaled by $1/\pi_2$, which acts as a **learning rate**. A larger
$\omega_2$ means more expected change between trials, hence a smaller $\hat\pi_2$, a larger $1/\pi_2$, and
faster (but noisier) learning.
"""),
        code(r"""
omegas = [-6.0, -4.0, -2.5, -1.5]
colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(omegas)))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout="constrained")
ax1.plot(trials, p_true, color="0.45", lw=1.5, label="true p(u = 1)")
for om, col in zip(omegas, colors):
    tr = binary_hgf(3, mu=[0.0, 1.0], pi=[1.0, 1.0], omega=[om, -6.0], kappa=1.0).fit(u)
    ax1.plot(trials, sigmoid(tr["x2"]["mu"]), color=col, lw=1.6,
             label=rf"$\omega_2$ = {om:g}  (total surprise {tr.total_surprise():.1f})")
    ax2.plot(trials, 1 / tr["x2"]["pi"], color=col, lw=1.6, label=rf"$\omega_2$ = {om:g}")
ax1.set(ylabel=r"belief $s(\mu_2)$", title=r"Larger $\omega_2$ = faster but noisier learning")
ax1.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax2.set(xlabel="trial", ylabel=r"learning rate $1/\pi_2$", yscale="log")
ax2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.show()
"""),
        md(r"""
Very small $\omega_2$ makes the model sluggish (it barely follows the reversals); very large $\omega_2$
makes it jumpy (it chases every single outcome). Something in between gives the lowest total surprise —
notebook 04 shows how to find that value automatically.

## Try it

1. Make the reversals more frequent (e.g. blocks of 15 trials). Which $\omega_2$ now gives the lowest surprise?
2. Use `binary_hgf(n_levels=2, ...)` (no volatility level). What changes in the belief after the reversals?
3. Change $\omega_3$ (e.g. −4 or −8) or `kappa`. How does $\mu_3$ react, and how does that change $1/\pi_2$?
4. Feed the model a missing trial: `net.step({"u": None})` (or `np.nan` inside `fit`). What happens to $\pi_2$?
5. Push $\omega_2$ to 0. The filter breaks down with a `NegativePrecisionError`: the parameters are outside a
   sensible range for these data. Notebook 04 shows how to handle this when fitting.
"""),
    ]


# =============================================================================
# 02 · Continuous inputs
# =============================================================================
def nb02() -> list[dict]:
    return [
        header("02", "Continuous inputs", [
            "how to track a noisy continuous signal with the `continuous_hgf` template",
            "how a volatility level speeds up learning when the signal starts to move faster",
            "how to draw uncertainty bands from the precisions $\\pi$",
            "how to handle irregular sampling (`time_steps`) and missing data (`NaN`)",
            "how to add a **noise parent** to the input to learn a changing observation noise",
        ]),
        SETUP_MD,
        "SETUP",
        code(r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from ghgf import ContinuousStateNode, continuous_hgf

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
"""),
        md(r"""
## 1 · The continuous HGF

The 2-level continuous HGF assumes the input $u$ is a noisy reading of a hidden random walk $x_1$, whose
step size is controlled by a log-volatility $x_2$ (eqs. 8 and 65):

$$x_2^{(k)} \sim \mathcal N\big(x_2^{(k-1)},\; t\,e^{\omega_2}\big), \qquad
x_1^{(k)} \sim \mathcal N\big(x_1^{(k-1)},\; t\,e^{\kappa x_2^{(k-1)} + \omega_1}\big), \qquad
u^{(k)} \sim \mathcal N\big(x_1^{(k)},\; e^{\varepsilon_u}\big).$$

* $\omega_1$, $\omega_2$: tonic log-volatilities (how much each level moves per unit of time $t$)
* $\kappa$: how strongly $x_2$ scales the step size of $x_1$
* $\varepsilon_u$ (`eps_u`): log-variance of the observation noise

We simulate a random walk that alternates between calm (step sd 0.05) and volatile (step sd 0.6) phases,
observed with noise of sd 0.2.
"""),
        code(r"""
rng = np.random.default_rng(seed=3)
T = 400
step_sd = np.repeat([0.05, 0.6, 0.05, 0.6], T // 4)   # calm, volatile, calm, volatile
x_true = np.cumsum(rng.normal(0.0, step_sd))
noise_sd = 0.2
u = x_true + rng.normal(0.0, noise_sd, T)
k = np.arange(T)

net = continuous_hgf(
    n_levels=2,
    mu=[u[0], 0.0],        # start x1 at the first observation
    pi=[1.0, 1.0],
    omega=[-4.0, -5.0],    # omega_1, omega_2
    kappa=1.0,
    eps_u=math.log(noise_sd ** 2),
)
print(net.summary())
traj = net.fit(u)
"""),
        code(r"""
mu1, sd1 = traj["x1"]["mu"], 1 / np.sqrt(traj["x1"]["pi"])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax1.scatter(k, u, s=5, color="0.55", alpha=0.6, label="input u")
ax1.plot(k, x_true, color="k", lw=0.8, alpha=0.7, label="true x")
ax1.plot(k, mu1, color="C0", lw=1.5, label=r"$\mu_1$")
ax1.fill_between(k, mu1 - 2 * sd1, mu1 + 2 * sd1, color="C0", alpha=0.25, lw=0, label=r"$\mu_1 \pm 2/\sqrt{\pi_1}$")
ax1.set(ylabel="value", title="Continuous HGF tracking a random walk")
ax1.legend(frameon=False, fontsize=8, loc="upper left")
log_var = 2 * np.log(step_sd)
ax2.plot(k, traj["x2"]["mu"], color="C1", lw=2, label=r"$\mu_2$ (log-volatility)")
ax2.plot(k, log_var - log_var.mean(), color="0.4", ls="--", lw=1, label="true log step-variance (centred)")
ax2.set(xlabel="trial", ylabel=r"$\mu_2$")
ax2.legend(frameon=False, fontsize=8, loc="upper left")
plt.show()
"""),
        md(r"""
$\mu_2$ rises in the volatile phases and falls again in the calm ones, so the model adapts how fast it
follows the data.

## 2 · Uncertainty bands and the learning rate

Every node stores precisions, so error bars come for free:

| quantity | standard deviation |
|---|---|
| posterior belief about $x_1$ (after seeing $u^{(k)}$) | $1/\sqrt{\pi_1}$ |
| prediction of $x_1$ (before seeing $u^{(k)}$) | $1/\sqrt{\hat\pi_1}$ |
| prediction of the next **input** | $\sqrt{1/\hat\pi_1 + e^{\varepsilon_u}}$ |

The update of $x_1$ (eqs. 69–70) is a precision-weighted prediction error, i.e. a Kalman-filter update:

$$\pi_1 = \hat\pi_1 + \hat\pi_u, \qquad \mu_1 = \hat\mu_1 + \frac{\hat\pi_u}{\pi_1}\,\big(u - \hat\mu_1\big), \qquad \hat\pi_u = e^{-\varepsilon_u}.$$

The fraction $\hat\pi_u/\pi_1$ is the learning rate. If the model is well calibrated, about 95 % of the inputs
should fall inside the 95 % predictive band.
"""),
        code(r"""
mu_hat, pi_hat = traj["x1"]["mu_hat"], traj["x1"]["pi_hat"]
pred_sd = np.sqrt(1 / pi_hat + math.exp(net["u"].eps))
inside = np.abs(u - mu_hat) < 1.96 * pred_sd
print(f"{inside.mean():.1%} of the inputs fall inside the 95% predictive band")

learning_rate = math.exp(-net["u"].eps) / traj["x1"]["pi"]
zoom = slice(60, 160)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
ax1.scatter(k[zoom], u[zoom], s=10, color="0.45", label="input u")
ax1.plot(k[zoom], mu_hat[zoom], color="C2", lw=1.5, label=r"prediction $\hat\mu_1$")
ax1.fill_between(k[zoom], (mu_hat - 1.96 * pred_sd)[zoom], (mu_hat + 1.96 * pred_sd)[zoom],
                 color="C2", alpha=0.25, lw=0, label="95% predictive band for u")
ax1.axvline(100, color="0.6", ls="--", lw=1)
ax1.set(ylabel="value", title="Zoom on the switch from calm to volatile (dashed line)")
ax1.legend(frameon=False, fontsize=8, loc="upper left")
ax2.plot(k[zoom], learning_rate[zoom], color="C3", lw=2)
ax2.axvline(100, color="0.6", ls="--", lw=1)
ax2.set(xlabel="trial", ylabel=r"learning rate $\hat\pi_u / \pi_1$")
plt.show()
"""),
        md(r"""
After the switch the inputs first fall outside the band (the model is surprised), $\mu_2$ goes up, the
predictive band widens and the learning rate increases.

## 3 · Irregular time steps

The variance of a random-walk step grows with the time $t$ that has passed (eq. 37: $\Omega = t\,e^{\ldots}$;
a drift $\rho$ is scaled by $t$ as well, eq. 36). If your samples are unevenly spaced, pass the gaps as
`time_steps`. With a single level the HGF is exactly a Kalman filter, which makes the effect easy to see.
"""),
        code(r"""
rng = np.random.default_rng(seed=11)
T_irr = 150
dt = rng.exponential(1.0, T_irr)
dt[[40, 90]] = [12.0, 20.0]                  # two long pauses
times = np.cumsum(dt)
q = 0.25                                     # true random-walk variance per unit of time
x_irr = np.cumsum(rng.normal(0.0, np.sqrt(q * dt)))
u_irr = x_irr + rng.normal(0.0, 0.3, T_irr)


def one_level(time_steps):
    net = continuous_hgf(1, mu=u_irr[0], pi=1.0, omega=math.log(q), eps_u=math.log(0.3 ** 2))
    return net.fit(u_irr, time_steps=time_steps)


tr_dt = one_level(dt)       # tells the model how much time has passed
tr_one = one_level(None)    # pretends every gap was 1
print(f"total surprise with time_steps: {tr_dt.total_surprise():.1f}  |  ignoring them: {tr_one.total_surprise():.1f}")

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.scatter(times, u_irr, s=10, color="0.45", label="input u (irregular times)", zorder=3)
for tr, col, lab in [(tr_dt, "C0", "with time_steps"), (tr_one, "C3", "all steps = 1")]:
    m, s = tr["x1"]["mu_hat"], 1 / np.sqrt(tr["x1"]["pi_hat"])
    ax.plot(times, m, color=col, lw=1.4, label=f"prediction, {lab}")
    ax.fill_between(times, m - 2 * s, m + 2 * s, color=col, alpha=0.18, lw=0)
ax.set(xlabel="time", ylabel="value", title="Long pauses: with time_steps the prediction becomes appropriately uncertain")
ax.legend(frameon=False, fontsize=8, loc="best")
plt.show()
"""),
        md(r"""
With `time_steps` the predictions right after the two long pauses are wide (the walk could have gone anywhere),
so the model updates strongly to the next input. Ignoring the gaps makes the model overconfident there.

## 4 · Missing data

Put `NaN` (or `None` with `step`) wherever an input is missing. On a missing trial no prediction error
is sent, so every node keeps its prediction as its posterior: the belief keeps drifting according to the
model and its uncertainty grows. Missing trials contribute zero surprise.
"""),
        code(r"""
rng = np.random.default_rng(seed=0)
u_missing = u.copy()
u_missing[150:200] = np.nan                   # a 50-trial gap
u_missing[rng.random(T) < 0.10] = np.nan      # plus about 10% randomly missing trials

tr_m = net.fit(u_missing)                     # same network as in section 1 (fit resets it)
missing = np.isnan(u_missing)
print(f"{missing.sum()} of {T} trials missing; surprise on all of them is 0: {np.all(tr_m.surprise[missing] == 0)}")

m, s = tr_m["x1"]["mu"], 1 / np.sqrt(tr_m["x1"]["pi"])
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.scatter(k, u_missing, s=5, color="0.45", label="observed input")
ax.plot(k, x_true, color="k", lw=0.8, alpha=0.6, label="true x")
ax.plot(k, m, color="C0", lw=1.5, label=r"$\mu_1$")
ax.fill_between(k, m - 2 * s, m + 2 * s, color="C0", alpha=0.25, lw=0, label=r"$\pm 2/\sqrt{\pi_1}$")
ax.axvspan(150, 200, color="C1", alpha=0.08, label="gap")
ax.set(xlabel="trial", ylabel="value", title="Missing data: uncertainty grows until data come back")
ax.legend(frameon=False, fontsize=8, loc="upper left")
plt.show()
"""),
        md(r"""
> **A caveat you may run into.** The volatility update (eq. 44) adds
> $\kappa^2\big[\tfrac12\gamma^2 + \gamma\,\Delta\,(\gamma - \tfrac12)\big]$ to the parent's precision. Right after a
> missing trial $x_1$ is uncertain, so $\gamma = \Omega\hat\pi_1$ is small; if a very surprising input arrives then
> (large $\Delta$), this term can be negative enough to make $\pi_2 < 0$. The network then raises
> `NegativePrecisionError`. This is a property of the HGF update, not of your code — e.g. change the seed of the
> missing-data mask above to `12`: a missing trial lands right at the start of the volatile phase. Remedies: a
> smaller $\omega_2$ or $\kappa$, or `Network(on_negative_precision="nan")` / `continuous_hgf(..., on_negative_precision="nan")`
> to get `NaN`s (and an infinite total surprise) instead of an exception.

## 5 · A noise parent: learning a changing observation noise

So far the observation noise $e^{\varepsilon_u}$ was fixed. What if the sensor gets noisier halfway through?
A plain HGF can only explain the bigger jumps by raising the volatility $\mu_2$ — the wrong explanation.

In the gHGF you can give the **input node** a volatility parent $q$, a *noise parent*. It predicts the log
noise variance (eq. 66):

$$\hat\pi_u = \exp\!\big(-(\varepsilon_u + \kappa_q\,\mu_q)\big),$$

and receives a *noise prediction error* (eq. 72)
$\;\epsilon_u = \hat\pi_u/\pi_1 + \hat\pi_u\,(u - \mu_1)^2 - 1$, which is positive when the input is further
from the belief than expected. It is passed up like a volatility PE (eqs. 73–78).

Because `continuous_hgf` returns a normal `Network`, we can add the noise parent with two lines:
`net.add(...)` and `net.volatility_coupling(parent, "u")`.
"""),
        code(r"""
rng = np.random.default_rng(seed=5)
T_n = 400
x_n = np.cumsum(rng.normal(0.0, 0.1, T_n))               # steady latent process
obs_sd = np.where(np.arange(T_n) < 200, 0.2, 1.0)        # the sensor gets noisy halfway
u_n = x_n + rng.normal(0.0, obs_sd)


def make_hgf():
    return continuous_hgf(2, mu=[u_n[0], 0.0], omega=[-4.6, -7.0], eps_u=math.log(0.2 ** 2))


plain = make_hgf()
with_noise = make_hgf()
with_noise.add(ContinuousStateNode("noise", mu=0.0, pi=1.0, omega=-3.0))
with_noise.volatility_coupling("noise", "u", strength=1.0)   # volatility coupling onto an INPUT = noise parent
print(with_noise.summary())

tr_plain, tr_noise = plain.fit(u_n), with_noise.fit(u_n)
print(f"\ntotal surprise  plain: {tr_plain.total_surprise():.0f}   with noise parent: {tr_noise.total_surprise():.0f}")
"""),
        code(r"""
kn = np.arange(T_n)
fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
axes[0].scatter(kn, u_n, s=5, color="0.55", alpha=0.6, label="input u")
axes[0].plot(kn, x_n, color="k", lw=1, label="true x")
axes[0].plot(kn, tr_plain["x1"]["mu"], color="C3", lw=1.2, label=r"$\mu_1$ plain HGF")
axes[0].plot(kn, tr_noise["x1"]["mu"], color="C0", lw=1.2, label=r"$\mu_1$ with noise parent")
axes[0].set(ylabel="value", title="Observation noise jumps from sd 0.2 to sd 1.0 at trial 200")
axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")

axes[1].plot(kn, tr_noise["noise"]["mu"], color="C4", lw=2, label=r"noise parent $\mu_q$")
axes[1].plot(kn, 2 * np.log(obs_sd / 0.2), color="0.4", ls="--", lw=1, label="true change in log noise variance")
axes[1].set(ylabel=r"$\mu_q$")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")

axes[2].plot(kn, tr_plain["x2"]["mu"], color="C3", lw=2, label=r"$\mu_2$ plain HGF")
axes[2].plot(kn, tr_noise["x2"]["mu"], color="C0", lw=2, label=r"$\mu_2$ with noise parent")
axes[2].set(xlabel="trial", ylabel=r"$\mu_2$ (log-volatility)")
axes[2].legend(frameon=False, fontsize=8, loc="upper left")
plt.show()
"""),
        md(r"""
With the noise parent the model attributes most of the change to the sensor: $\mu_q$ rises towards the true
change, the belief $\mu_1$ stays smoother, and the total surprise drops a lot. The volatility $\mu_2$ still
rises a little, because both explanations compete for the same prediction errors.

## Try it

1. Fit the section-1 data with a wrong noise level (e.g. `eps_u=math.log(1.0)`). What happens to $\mu_1$ and to the coverage of the predictive band?
2. Try `continuous_hgf(n_levels=3, ...)`: a third level tracks the volatility of the volatility.
3. In section 3, make the pauses longer or `q` larger. When does ignoring `time_steps` hurt most?
4. Give the noise parent a larger `omega` (e.g. −1). Does it react faster? Does it also react to things that are not noise?
"""),
    ]


# =============================================================================
# 03 · Custom networks
# =============================================================================
def nb03() -> list[dict]:
    return [
        header("03", "Building custom networks", [
            "how to build a network from individual nodes with `Network`, `add`, `value_coupling` and `volatility_coupling`",
            "the difference between **value** and **volatility** coupling",
            "how one volatility parent can be shared by two input streams",
            "how a value parent can drive a drift, and how nonlinear couplings (`tanh`, `softplus`, `relu`) work",
            "the **dead ReLU** pitfall",
            "`autoconnection` (mean reversion), the prediction/update order, and the wiring rules",
        ]),
        SETUP_MD,
        "SETUP",
        code(r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from ghgf import (BinaryInputNode, BinaryStateNode, ContinuousInputNode, ContinuousStateNode,
                  Network, continuous_hgf, coupling)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
"""),
        md(r"""
## 1 · Building blocks

| node | role | can be a parent? |
|---|---|---|
| `ContinuousInputNode(name, eps)` | a continuous observation with noise log-variance `eps` | no |
| `ContinuousStateNode(name, mu, pi, omega, rho, autoconnection)` | a hidden Gaussian random walk | yes |
| `BinaryStateNode(name)` | a hidden Bernoulli variable $s(\cdot)$ of its value parents | only of a `BinaryInputNode` |
| `BinaryInputNode(name)` | an observed 0/1 outcome | no |

Edges are added with `net.value_coupling(parent, child, strength=alpha, coupling=g)` and
`net.volatility_coupling(parent, child, strength=kappa)`. Nodes can be referred to by object or by name.
Let's rebuild the 2-level continuous HGF by hand and check it matches the template.
"""),
        code(r"""
net = Network()
u = net.add(ContinuousInputNode("u", eps=math.log(0.04)))
x1 = net.add(ContinuousStateNode("x1", mu=0.0, pi=1.0, omega=-4.0))
x2 = net.add(ContinuousStateNode("x2", mu=0.0, pi=1.0, omega=-5.0))
net.value_coupling(x1, u)                       # x1 predicts the value of u
net.volatility_coupling("x2", "x1", strength=1.0)  # x2 predicts the log-volatility of x1 (names work too)
print(net.summary())

rng = np.random.default_rng(0)
data = np.cumsum(rng.normal(0, np.repeat([0.05, 0.5], 100))) + rng.normal(0, 0.2, 200)
template = continuous_hgf(2, omega=[-4.0, -5.0], eps_u=math.log(0.04))
print("\nidentical to the template:", np.allclose(net.fit(data)["x2"]["mu"], template.fit(data)["x2"]["mu"]))
"""),
        md(r"""
## 2 · Value coupling vs volatility coupling

The general continuous state node (eq. 8) is

$$x_a^{(k)} \sim \mathcal N\Big(\lambda_a\, x_a^{(k-1)} + t\big(\rho_a + \textstyle\sum_i \alpha_i\, g_i(x_{b_i}^{(k-1)})\big),\;
t\,\exp\big(\omega_a + \textstyle\sum_j \kappa_j\, x_{\check a_j}^{(k-1)}\big)\Big).$$

* A **value parent** $x_b$ enters the *mean*: it pushes the child in a direction (a drift, with strength $\alpha$ and coupling function $g$).
* A **volatility parent** $x_{\check a}$ enters the *variance*: it makes the child's steps larger or smaller (strength $\kappa$).

Let's simulate both from the generative model: a parent that switches from 0 to 1 at trial 100.
"""),
        code(r"""
rng = np.random.default_rng(1)
T = 200
parent = np.where(np.arange(T) < 100, 0.0, 1.0)
omega, alpha, kappa = math.log(0.05 ** 2), 0.3, 3.0
value_child = np.cumsum(alpha * parent + rng.normal(0.0, math.exp(omega / 2), T))
volatility_child = np.cumsum(rng.normal(0.0, np.sqrt(np.exp(omega + kappa * parent))))

fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
axes[0].step(np.arange(T), parent, color="C1", where="post")
axes[0].set(ylabel="parent", title="Same parent, two kinds of coupling")
axes[1].plot(value_child, color="C0")
axes[1].set(ylabel="value child", title=r"value coupling: the parent adds a drift $\alpha\, g(x_b)$", )
axes[2].plot(volatility_child, color="C2")
axes[2].set(xlabel="trial", ylabel="volatility child", title=r"volatility coupling: the parent scales the step variance by $e^{\kappa x}$")
fig.tight_layout()
plt.show()
"""),
        md(r"""
## 3 · One volatility parent shared by two streams

If two signals live in the same environment, their volatility may change together. A single volatility
parent can have several children; each child sends its own volatility prediction error and the parent simply
adds them up:

$$\pi = \hat\pi + \sum_{\text{children}} \text{precision}_c, \qquad \mu = \hat\mu + \frac{1}{\pi}\sum_{\text{children}} \text{mean}_c .$$

Pooling evidence from two streams makes the shared parent more precise than two separate parents.
"""),
        code(r"""
rng = np.random.default_rng(2)
T = 300
sd = np.repeat([0.05, 0.4, 0.05], T // 3)          # both streams share the same regime
xa, xb = np.cumsum(rng.normal(0, sd)), np.cumsum(rng.normal(0, sd))
ua, ub = xa + rng.normal(0, 0.1, T), xb + rng.normal(0, 0.1, T)


def two_streams(shared):
    net = Network()
    net.add_nodes(
        ContinuousInputNode("uA", eps=math.log(0.01)), ContinuousInputNode("uB", eps=math.log(0.01)),
        ContinuousStateNode("xA", mu=ua[0], omega=-4.0), ContinuousStateNode("xB", mu=ub[0], omega=-4.0),
    )
    net.value_coupling("xA", "uA")
    net.value_coupling("xB", "uB")
    if shared:
        net.add(ContinuousStateNode("vol", omega=-5.0))
        net.volatility_coupling("vol", "xA")
        net.volatility_coupling("vol", "xB")
    else:
        net.add_nodes(ContinuousStateNode("volA", omega=-5.0), ContinuousStateNode("volB", omega=-5.0))
        net.volatility_coupling("volA", "xA")
        net.volatility_coupling("volB", "xB")
    return net


shared_net, separate_net = two_streams(True), two_streams(False)
print(shared_net.summary())
tr_sh = shared_net.fit({"uA": ua, "uB": ub})        # several inputs -> pass a dict
tr_sep = separate_net.fit({"uA": ua, "uB": ub})
print(f"\ntotal surprise  shared: {tr_sh.total_surprise():.1f}   separate: {tr_sep.total_surprise():.1f}")

kk = np.arange(T)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for tr, name, col in [(tr_sh, "vol", "C1"), (tr_sep, "volA", "C0"), (tr_sep, "volB", "C2")]:
    m, s = tr[name]["mu"], 1 / np.sqrt(tr[name]["pi"])
    ax1.plot(kk, m, color=col, lw=1.8, label=name + (" (shared)" if name == "vol" else " (separate)"))
    ax1.fill_between(kk, m - s, m + s, color=col, alpha=0.15, lw=0)
    ax2.plot(kk, tr[name]["pi"], color=col, lw=1.8, label=name)
for ax in (ax1, ax2):
    for b in (100, 200):
        ax.axvline(b, color="0.6", ls="--", lw=1)
ax1.set(ylabel=r"$\mu$ (log-volatility) $\pm$ sd", title="A shared volatility parent pools both streams")
ax1.legend(frameon=False, fontsize=8, loc="upper left")
ax2.set(xlabel="trial", ylabel=r"precision $\pi$")
ax2.legend(frameon=False, fontsize=8, loc="upper left")
plt.show()
"""),
        md(r"""
## 4 · A value parent that drives a drift

Here a hidden drift pushes the signal up, then down. We give $x$ a value parent `drift` with linear coupling.
Its prediction enters the mean of $x$ (eq. 36: $P = t\,(\rho + \alpha\,\mu_\text{drift})$), and it learns from
the value prediction errors of $x$ (eqs. 38–39):

$$\pi_b = \hat\pi_b + \alpha^2\,\hat\pi_a, \qquad \mu_b = \hat\mu_b + \frac{\alpha\,\hat\pi_a\,\delta_a}{\pi_b}.$$
"""),
        code(r"""
rng = np.random.default_rng(3)
T = 300
true_drift = np.repeat([0.0, 0.15, -0.1], T // 3)
x_d = np.cumsum(true_drift + rng.normal(0, 0.1, T))
u_d = x_d + rng.normal(0, 0.2, T)

drift_net = Network()
drift_net.add_nodes(
    ContinuousInputNode("u", eps=math.log(0.04)),
    ContinuousStateNode("x", mu=u_d[0], omega=math.log(0.1 ** 2)),
    ContinuousStateNode("drift", mu=0.0, pi=10.0, omega=-6.0),
)
drift_net.value_coupling("x", "u")
drift_net.value_coupling("drift", "x", strength=1.0)
tr_d = drift_net.fit(u_d)

kk = np.arange(T)
m, s = tr_d["drift"]["mu"], 1 / np.sqrt(tr_d["drift"]["pi"])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
ax1.scatter(kk, u_d, s=5, color="0.55", alpha=0.6, label="input u")
ax1.plot(kk, tr_d["x"]["mu"], color="C0", lw=1.5, label=r"$\mu_x$")
ax1.set(ylabel="value", title="A drifting signal")
ax1.legend(frameon=False, fontsize=8, loc="upper left")
ax2.plot(kk, m, color="C1", lw=2, label=r"inferred drift $\mu_\mathrm{drift} \pm$ sd")
ax2.fill_between(kk, m - s, m + s, color="C1", alpha=0.2, lw=0)
ax2.step(kk, true_drift, color="0.4", ls="--", lw=1, where="post", label="true drift")
ax2.set(xlabel="trial", ylabel="drift per trial")
ax2.legend(frameon=False, fontsize=8, loc="lower left")
plt.show()
"""),
        md(r"""
## 5 · Nonlinear value couplings

Value coupling can pass the parent through a function $g$: the child's drift is $\alpha\, g(\mu_b)$. The parent's
update is a quadratic (Newton-like) approximation that needs $g'$ and $g''$ (eqs. 50–51):

$$\pi_b = \hat\pi_b + \hat\pi_a\big(\alpha^2 g'(\mu_b)^2 - \alpha\, g''(\mu_b)\,\delta_a\big), \qquad
\mu_b = \hat\mu_b + \frac{\alpha\, g'(\mu_b)\,\hat\pi_a\,\delta_a}{\pi_b}.$$

Here $g'$ and $g''$ are evaluated at the parent's previous posterior mean (eq. 57). `ghgf.coupling` provides
`linear`, `tanh`, `sigmoid`, `softplus`, `relu`, `saturation` and `square`. Note the factor $g'(\mu_b)$ in both
lines: **where $g' = 0$ the parent gets no prediction error at all.**
"""),
        code(r"""
xs = np.linspace(-3, 3, 301)
gs = {"linear": coupling.linear(), "tanh": coupling.tanh(), "softplus": coupling.softplus(), "relu": coupling.relu()}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
for name, g in gs.items():
    for ax, f in zip(axes, (g.g, g.dg, g.d2g)):
        ax.plot(xs, [f(x) for x in xs], lw=1.8, label=name)
for ax, title in zip(axes, ("g(x)", "g'(x)", "g''(x)")):
    ax.set(title=title, xlabel="x")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()
"""),
        md(r"""
Now a signal that is pushed **upwards only**, between trials 100 and 200. We fit a parent `p` coupled through
`tanh`, `softplus` and `relu` (strength $\alpha = 0.3$) and plot the inferred push $\alpha\,g(\mu_p)$.
"""),
        code(r"""
rng = np.random.default_rng(5)
T = 300
kk = np.arange(T)
true_push = np.where((kk >= 100) & (kk < 200), 0.15, 0.0)
x_p = np.cumsum(true_push + rng.normal(0, 0.1, T))
u_p = x_p + rng.normal(0, 0.2, T)
ALPHA = 0.3


def push_net(g, mu0):
    net = Network()
    net.add_nodes(
        ContinuousInputNode("u", eps=math.log(0.04)),
        ContinuousStateNode("x", mu=u_p[0], omega=math.log(0.1 ** 2)),
        ContinuousStateNode("p", mu=mu0, pi=1.0, omega=-6.0),
    )
    net.value_coupling("x", "u")
    net.value_coupling("p", "x", strength=ALPHA, coupling=g)
    return net


runs = {
    "tanh (start 0)": (coupling.tanh(), 0.0),
    "softplus (start -3)": (coupling.softplus(), -3.0),
    "relu (start 0.1)": (coupling.relu(), 0.1),
}
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for (label, (g, mu0)), col in zip(runs.items(), ("C0", "C2", "C3")):
    tr = push_net(g, mu0).fit(u_p)
    ax1.plot(kk, [ALPHA * g(m) for m in tr["p"]["mu"]], color=col, lw=1.8,
             label=f"{label}: surprise {tr.total_surprise():.0f}")
    ax2.plot(kk, tr["p"]["mu"], color=col, lw=1.8, label=label)
ax1.step(kk, true_push, color="0.4", ls="--", lw=1, where="post", label="true push")
ax1.set(ylabel=r"inferred push $\alpha\, g(\mu_p)$", title="Nonlinear value couplings")
ax1.legend(frameon=False, fontsize=8, loc="upper right")
ax2.axhline(0, color="0.7", lw=0.8)
ax2.set(xlabel="trial", ylabel=r"parent mean $\mu_p$")
ax2.legend(frameon=False, fontsize=8, loc="upper right")
plt.show()
"""),
        md(r"""
### The dead-ReLU pitfall

`tanh` and `softplus` pick up the push. The **ReLU parent never does**: during the quiet first 100 trials small
negative prediction errors pushed $\mu_p$ just below 0. There $g'(\mu_p) = 0$, so the messages above carry zero
precision and zero mean — the parent receives no prediction error ever again. It is stuck, exactly like a
"dead" ReLU unit in a neural network, and its uncertainty just keeps growing:
"""),
        code(r"""
for mu0 in (-1.0, 0.0):
    tr = push_net(coupling.relu(), mu0).fit(u_p)
    print(f"ReLU parent started at mu={mu0:+.1f}:  mu at trials 0/150/299 = {np.round(tr['p']['mu'][[0, 150, 299]], 3)},"
          f"  pi = {np.round(tr['p']['pi'][[0, 150, 299]], 3)}")
"""),
        md(r"""
Note that a ReLU parent started at exactly the default `mu=0.0` is dead from the very first trial, because
`relu` uses $g'(0) = 0$. Remedies: use a smooth coupling (`softplus`), start the parent well inside the active
region, or write a *leaky* ReLU yourself (notebook 05).

## 6 · `autoconnection`: mean reversion

With `autoconnection` $\lambda < 1$ the prediction of a node is pulled back towards an equilibrium (eq. 34):

$$\hat\mu^{(k)} = \lambda\,\mu^{(k-1)} + t\,\rho \quad\Longrightarrow\quad \text{equilibrium } \mu^* = \frac{t\rho}{1-\lambda}.$$

(With value parents, the equilibrium follows the parents' drive.) We simulate an AR(1) process around 2 that
gets a kick just before a gap in the data, and compare a random-walk node ($\lambda=1$) with a mean-reverting
one ($\lambda = 0.9$, $\rho = 0.2$).
"""),
        code(r"""
rng = np.random.default_rng(4)
T = 250
lam, level = 0.9, 2.0
x_ar = np.empty(T)
x_ar[0] = level
for i in range(1, T):
    kick = 3.0 if i == 115 else 0.0
    x_ar[i] = level + lam * (x_ar[i - 1] - level) + kick + rng.normal(0, 0.3)
u_ar = x_ar + rng.normal(0, 0.2, T)
u_ar[120:180] = np.nan                      # no data while the process relaxes


def ar_net(autoconnection, rho):
    net = Network()
    net.add_nodes(ContinuousInputNode("u", eps=math.log(0.04)),
                  ContinuousStateNode("x", mu=level, omega=math.log(0.3 ** 2), rho=rho, autoconnection=autoconnection))
    net.value_coupling("x", "u")
    return net


kk = np.arange(T)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(kk, x_ar, color="k", lw=0.8, alpha=0.6, label="true x")
ax.scatter(kk, u_ar, s=5, color="0.45", label="input u")
for (lam_, rho_), col, lab in [((1.0, 0.0), "C3", r"random walk ($\lambda$ = 1)"),
                               ((lam, (1 - lam) * level), "C0", r"mean-reverting ($\lambda$ = 0.9, $\rho$ = 0.2)")]:
    tr = ar_net(lam_, rho_).fit(u_ar)
    m, s = tr["x"]["mu"], 1 / np.sqrt(tr["x"]["pi"])
    ax.plot(kk, m, color=col, lw=1.6, label=lab)
    ax.fill_between(kk, m - 2 * s, m + 2 * s, color=col, alpha=0.15, lw=0)
ax.axvspan(120, 180, color="C1", alpha=0.08, label="no data")
ax.set(xlabel="trial", ylabel="value", ylim=(-3, 8), title="During the gap, a mean-reverting node relaxes back to equilibrium")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
plt.show()
"""),
        md(r"""
In the gap the random-walk belief stays where it was and its uncertainty grows without bound; the
mean-reverting belief relaxes towards 2 and its uncertainty levels off at the stationary variance.

## 7 · Prediction order and update order

Every trial, nodes **predict top-down** (each node after its parents) and **update bottom-up** (each node after
all children that send it a prediction error). The network finds both orders by topological sorting.
A subtle case: an input's *noise* PE (eq. 72) needs the posterior of the input's value parent, so a noise
parent must update after that value parent. Nodes declare this through `volatility_message_dependencies()`.
"""),
        code(r"""
net = continuous_hgf(2)
net.add(ContinuousStateNode("noise", omega=-3.0))
net.volatility_coupling("noise", "u")

print("prediction order:", [n.name for n in net.prediction_order])
print("update order:    ", [n.name for n in net.update_order])
print("the noise PE of u needs:", net["u"].volatility_message_dependencies())
"""),
        md(r"""
## 8 · What the wiring rules reject

Wiring errors are caught when you add the edge, not later when you fit. A failing edge is not added
(a cycle is rolled back).
"""),
        code(r"""
def attempt(description, action):
    try:
        action()
    except (TypeError, ValueError) as err:
        print(f"REJECTED  {description}\n          {type(err).__name__}: {err}")
    else:
        print(f"accepted  {description}")


net = Network()
net.add_nodes(ContinuousInputNode("u"), ContinuousStateNode("x"), ContinuousStateNode("y"),
              BinaryStateNode("b"), BinaryInputNode("bu"))
net.value_coupling("x", "u")
net.value_coupling("x", "y")        # x drives the drift of y

attempt("an input node as a parent (u -> x)", lambda: net.value_coupling("u", "x"))
attempt("a cycle (y -vol-> x while x -> y)", lambda: net.volatility_coupling("y", "x"))
attempt("a binary node with a volatility parent", lambda: net.volatility_coupling("x", "b"))
attempt("a binary state node driving a continuous node", lambda: net.value_coupling("b", "y"))
attempt("a node as its own parent", lambda: net.value_coupling("x", "x"))
attempt("the same coupling twice", lambda: net.value_coupling("x", "u"))
attempt("a node that was never added", lambda: net.value_coupling(ContinuousStateNode("z"), "u"))
attempt("binary state -> binary input", lambda: net.value_coupling("b", "bu"))
attempt("continuous state -> binary state", lambda: net.value_coupling("x", "b"))
print(f"\n{len(net.edges)} edges in the network (the rejected ones were not added):")
for e in net.edges:
    print("  ", e)
"""),
        md(r"""
## Try it

1. In section 3, give stream B its own regime (e.g. `sd[::-1]`). Is a shared volatility parent still a good idea? Compare the total surprise.
2. In section 4, replace the linear drift coupling by `coupling.tanh()` with `strength=0.2`. What is the largest drift the model can now express?
3. Revive the dead ReLU: start the ReLU parent at `mu=2.0`. Does it survive the quiet phase? Try a larger `omega` for the parent too.
4. Build a network with **two inputs that share one hidden state** (`x` value parent of both `uA` and `uB`, with different `eps`). Which input does the belief follow more closely?
"""),
    ]


# =============================================================================
# 04 · Fitting parameters
# =============================================================================
def nb04() -> list[dict]:
    return [
        header("04", "Fitting parameters", [
            "why the total surprise is a negative log-likelihood",
            "how to fit $\\omega$ (and $\\kappa$) by minimising it with `scipy.optimize.minimize`",
            "how to make the objective robust (`on_negative_precision=\"nan\"`, penalties)",
            "how to look at the surprise landscape, computing a whole grid at once with **batches**",
            "how to run a small **parameter-recovery** study",
        ]),
        SETUP_MD,
        "SETUP",
        code(r"""
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from ghgf import binary_hgf

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


t_start = time.perf_counter()
"""),
        md(r"""
## 1 · Surprise = negative log-likelihood

Before each trial the HGF makes a prediction $p\big(u^{(k)} \mid u^{(1:k-1)}, \theta\big)$ for the next input,
given everything seen so far and its parameters $\theta$ (the $\omega$'s, $\kappa$'s, …). The surprise of a
trial is $-\log$ of that probability (eq. 79 for binary inputs, eq. 71 for continuous ones). Summing over
trials gives, by the chain rule of probability,

$$S(\theta) = \sum_k -\log p\big(u^{(k)} \mid u^{(1:k-1)}, \theta\big) = -\log p\big(u^{(1:K)} \mid \theta\big).$$

So `traj.total_surprise()` is the **negative log-likelihood** of the whole input sequence, and the parameters
that minimise it are maximum-likelihood estimates: the settings under which this sequence was least surprising.

> Here we fit the model to the *inputs* themselves ("which learner would have predicted these data best?").
> In an experiment you usually fit to a participant's *responses* instead, by adding a response model on top of
> the beliefs — see the last exercise.

We reuse the reversal-learning task from notebook 01.
"""),
        code(r"""
rng = np.random.default_rng(seed=7)
p_true = np.repeat([0.8, 0.2, 0.8, 0.2, 0.9, 0.1, 0.5], [60, 40, 40, 30, 30, 30, 50])
u = (rng.random(p_true.size) < p_true).astype(float)
print(f"{u.size} binary inputs, mean {u.mean():.2f}")
"""),
        md(r"""
## 2 · A robust objective function

An optimizer will try strange parameter values, and two things can go wrong inside the filter:

* a posterior precision can become negative or non-finite (`NegativePrecisionError`);
* for extreme values `math.exp` can overflow inside a prediction (`OverflowError`).

By default the network raises these errors. With `Network(on_negative_precision="nan")` (the templates pass
this keyword through), the failing node becomes `NaN` and `total_surprise()` returns `inf` instead. We turn
that into a large finite penalty, which Nelder–Mead handles well. (In a batch of models, see below, only the
models that break down get `inf`; the others are unaffected.)
"""),
        code(r"""
PENALTY = 1e6


def binary_surprise(omega2, omega3=-6.0, kappa=1.0, data=u):
    net = binary_hgf(3, mu=[0.0, 1.0], pi=[1.0, 1.0], omega=[omega2, omega3], kappa=kappa,
                     on_negative_precision="nan")
    s = net.fit(data).total_surprise()
    return s if math.isfinite(s) else PENALTY


print("omega2=-3, omega3=-6 :", round(binary_surprise(-3.0, -6.0), 2))
print("omega2=-3, omega3= 0 :", binary_surprise(-3.0, 0.0), " <- the filter broke down, penalty returned")
"""),
        md(r"""
## 3 · The surprise landscape for $\omega_2$

With $\omega_3$ and $\kappa$ fixed, $S$ is a function of one number. A grid gives a quick picture.

A grid means fitting the same model many times with different parameters. Instead of a loop, pass the grid
itself as the parameter: `omega=[grid, -6.0]` builds a **batch** of 41 models that differ only in
$\omega_2$. One `fit` then runs all of them together, and `net.surprise()` returns one total per model.
Each model's numbers are the same as when it runs on its own, just computed much faster.
"""),
        code(r"""
def batch_surprise(omega2, omega3=-6.0, kappa=1.0, data=u):
    # parameters may be arrays: one model per value, all fitted at once
    net = binary_hgf(3, mu=[0.0, 1.0], pi=[1.0, 1.0], omega=[omega2, omega3], kappa=kappa,
                     on_negative_precision="nan")
    net.fit(data)
    s = net.surprise()                           # array: one total surprise per model
    return np.where(np.isfinite(s), s, PENALTY)


grid = np.linspace(-7, 1, 41)
t0 = time.perf_counter()
landscape_loop = np.array([binary_surprise(om) for om in grid])
t_loop = time.perf_counter() - t0
t0 = time.perf_counter()
landscape = batch_surprise(grid)
t_batch = time.perf_counter() - t0
assert np.allclose(landscape, landscape_loop, rtol=1e-10)
print(f"41 models one by one: {t_loop * 1e3:.0f} ms;  as one batch: {t_batch * 1e3:.0f} ms (same results)")
best_grid = grid[np.argmin(landscape)]

res1 = minimize(lambda p: binary_surprise(p[0]), x0=[-4.0], method="Nelder-Mead",
                options={"xatol": 1e-3, "fatol": 1e-4})
print(f"grid minimum:      omega2 = {best_grid:.2f}")
print(f"Nelder-Mead:       omega2 = {res1.x[0]:.3f}  (surprise {res1.fun:.2f}, {res1.nfev} evaluations)")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(grid, landscape, color="C0", lw=2, label="total surprise")
ax.axvline(res1.x[0], color="C3", ls="--", lw=1.2, label=rf"Nelder-Mead optimum $\omega_2$ = {res1.x[0]:.2f}")
ax.set(xlabel=r"$\omega_2$", ylabel="total surprise (nats)", title=r"Surprise landscape over $\omega_2$ ($\omega_3$ = -6)")
ax.legend(frameon=False, fontsize=8)
plt.show()
"""),
        md(r"""
## 4 · Fitting several parameters

Now fit $\omega_2$ and $\omega_3$ together (with $\kappa = 1$), and draw the 2-D landscape to see what the
optimizer is up against. The landscape is again one batch: a row vector of $\omega_2$ values and a column
vector of $\omega_3$ values broadcast to a grid of 255 models. We give Nelder–Mead **bounds** (SciPy supports them for this method): without them,
parameters the data do not pin down can wander off to absurd values such as $\omega_3 = -7000$.
"""),
        code(r"""
om2_grid = np.linspace(-6, 0, 17)
om3_grid = np.linspace(-12, -1, 15)
# a 2-D batch: parameter arrays broadcast like NumPy arrays, (1, 17) x (15, 1) -> 15 x 17 models
surface = batch_surprise(om2_grid[None, :], om3_grid[:, None])
surface_plot = np.where(surface >= PENALTY, np.nan, surface)       # hide the penalty region

bounds2 = [(-8.0, 2.0), (-12.0, -1.0)]                              # omega2, omega3
res2 = minimize(lambda p: binary_surprise(p[0], p[1]), x0=[-4.0, -6.0], method="Nelder-Mead",
                bounds=bounds2, options={"xatol": 1e-2, "fatol": 1e-2, "maxfev": 300})
print(f"omega2 = {res2.x[0]:.2f}, omega3 = {res2.x[1]:.2f}  ->  surprise {res2.fun:.2f}  ({res2.nfev} evaluations)")

fig, ax = plt.subplots(figsize=(7, 4.5))
best = np.nanmin(surface_plot)
mesh = ax.pcolormesh(om2_grid, om3_grid, surface_plot, shading="auto", cmap="viridis_r", vmin=best, vmax=best + 25)
fig.colorbar(mesh, ax=ax, label="total surprise (nats, clipped at min + 25)")
ax.plot(res2.x[0], res2.x[1], marker="*", ms=16, color="C3", ls="none", label="Nelder-Mead fit")
ax.set(xlabel=r"$\omega_2$", ylabel=r"$\omega_3$", title=r"2-D surprise landscape, $\kappa$ = 1 (white = filter broke down)")
ax.legend(frameon=True, loc="upper left", fontsize=8)
plt.show()
"""),
        md(r"""
The valley runs almost parallel to the $\omega_3$ axis: a few hundred binary trials carry little information
about the volatility of the volatility.

Adding $\kappa$ makes this even clearer. $\kappa$ must be positive, so we optimise $\log\kappa$ (a common trick
to turn a constrained parameter into an unconstrained one).
"""),
        code(r"""
def objective(params):
    omega2, omega3, log_kappa = params
    return binary_surprise(omega2, omega3, math.exp(log_kappa))


bounds3 = [(-8.0, 2.0), (-12.0, -1.0), (math.log(0.1), math.log(4.0))]   # omega2, omega3, log(kappa)
res3 = minimize(objective, x0=[-4.0, -6.0, 0.0], method="Nelder-Mead", bounds=bounds3,
                options={"xatol": 1e-2, "fatol": 1e-2, "maxfev": 400})
print(f"omega2 = {res3.x[0]:.2f}, omega3 = {res3.x[1]:.2f}, kappa = {math.exp(res3.x[2]):.2f}"
      f"  ->  surprise {res3.fun:.2f}  ({res3.nfev} evaluations)")
for name, value, (lo, hi) in zip(("omega2", "omega3", "log kappa"), res3.x, bounds3):
    if min(value - lo, hi - value) < 0.05:
        print(f"  note: {name} ended at a bound ({value:.2f}); the data do not constrain it")
print(f"surprise of the 1-parameter fit for comparison: {res1.fun:.2f}")
"""),
        md(r"""
The 3-parameter fit is barely better than fitting $\omega_2$ alone, and it pushes $\omega_3$ and $\kappa$ to
their bounds, i.e. "switch the volatility level off". That is typical for the HGF and is why studies often fix
some parameters or put priors on them.

## 5 · Parameter recovery

A good habit before fitting real data: **simulate data with known parameters, fit them, and check you get them
back.** We use the generative model of a 2-level binary HGF,

$$x_2^{(k)} \sim \mathcal N\big(x_2^{(k-1)}, e^{\omega_2}\big), \qquad u^{(k)} \sim \mathrm{Bernoulli}\big(s(x_2^{(k)})\big),$$

simulate 300 inputs for several true values of $\omega_2$, and fit $\omega_2$ of `binary_hgf(2)` both on a grid
and with Nelder–Mead.
"""),
        code(r"""
def simulate_inputs(omega2, n_trials, rng):
    x2 = np.cumsum(rng.normal(0.0, math.exp(omega2 / 2), n_trials))
    return (rng.random(n_trials) < sigmoid(x2)).astype(float)


def surprise_2level(omega2, data):
    net = binary_hgf(2, mu=0.0, pi=1.0, omega=float(omega2), on_negative_precision="nan")
    s = net.fit(data).total_surprise()
    return s if math.isfinite(s) else PENALTY


def fit_omega2(data, start=-3.0):
    res = minimize(lambda p: surprise_2level(p[0], data), x0=[start], method="Nelder-Mead",
                   bounds=[(-10.0, 3.0)], options={"xatol": 1e-2, "fatol": 1e-3})
    return res.x[0]


rng = np.random.default_rng(seed=2026)
true_values = np.array([-6.0, -5.0, -4.0, -3.0, -2.0, -1.0])
n_reps, n_trials = 3, 300
datasets = {(w, r): simulate_inputs(w, n_trials, rng) for w in true_values for r in range(n_reps)}
recovered = {key: fit_omega2(data) for key, data in datasets.items()}

for w in true_values:
    fits = [recovered[(w, r)] for r in range(n_reps)]
    print(f"true omega2 = {w:+.1f}  ->  recovered {np.round(fits, 2)}")
"""),
        code(r"""
grid2 = np.linspace(-9, 2, 34)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

def surprise_2level_batch(omega2, data):
    net = binary_hgf(2, mu=0.0, pi=1.0, omega=omega2, on_negative_precision="nan")
    net.fit(data)
    s = net.surprise()
    return np.where(np.isfinite(s), s, PENALTY)


for w, col in zip((-5.0, -3.0, -1.0), ("C0", "C2", "C3")):
    data = datasets[(w, 0)]
    s = surprise_2level_batch(grid2, data)
    ax1.plot(grid2, s - s.min(), color=col, lw=1.8, label=rf"true $\omega_2$ = {w:g}")
    ax1.axvline(w, color=col, ls=":", lw=1)
ax1.set(xlabel=r"$\omega_2$", ylabel="surprise - minimum (nats)", ylim=(0, 30),
        title="Surprise landscapes (dotted = true value)")
ax1.legend(frameon=False, fontsize=8)

xs = np.repeat(true_values, n_reps) + rng.uniform(-0.1, 0.1, true_values.size * n_reps)
ys = [recovered[(w, r)] for w in true_values for r in range(n_reps)]
ax2.plot([-7, 0], [-7, 0], color="0.6", ls="--", lw=1, label="perfect recovery")
ax2.scatter(xs, ys, color="C0", s=30, zorder=3, label="Nelder-Mead estimate")
ax2.set(xlabel=r"true $\omega_2$", ylabel=r"recovered $\omega_2$", title=f"Parameter recovery ({n_trials} trials each)")
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()

print(f"notebook runtime so far: {time.perf_counter() - t_start:.1f} s")
"""),
        md(r"""
Recovery is good in the middle of the range and unreliable at both ends:

* when $x_2$ barely moves (small $\omega_2$), a few hundred binary outcomes hardly distinguish $\omega_2 = -6$
  from $-5$; the landscape is nearly flat on the left, and some estimates run to the lower bound (−10), meaning
  the data cannot rule out "no change at all";
* when $x_2$ moves a lot (large $\omega_2$), it soon wanders to values where $s(x_2)$ is close to 0 or 1, and long
  runs of identical outcomes say little about *how fast* it moves.

Knowing this *before* you interpret fitted parameters is the point of a recovery study.

### Every dataset and every grid value in one batch

Batches also work across **datasets**. Give the input as a matrix with one column per dataset, and each column
becomes its own model. Combined with a column vector of $\omega_2$ values, NumPy broadcasting gives one model
per (grid value, dataset) pair, here $200 	imes 18 = 3600$ models in a single `fit`. The grid minimum
of each column is a grid-search estimate, which we can compare with the Nelder–Mead fits above.
"""),
        code(r"""
keys = [(w, r) for w in true_values for r in range(n_reps)]
data_matrix = np.column_stack([datasets[key] for key in keys])       # (300 trials, 18 datasets)
fine_grid = np.linspace(-10.0, 3.0, 200)

t0 = time.perf_counter()
net = binary_hgf(2, mu=0.0, pi=1.0, omega=fine_grid[:, None], on_negative_precision="nan")
net.fit(data_matrix)
S = net.surprise()                                                  # (200 grid values, 18 datasets)
grid_estimates = fine_grid[np.argmin(np.where(np.isfinite(S), S, np.inf), axis=0)]
print(f"{S.size} models in {time.perf_counter() - t0:.2f} s")

for key, est in zip(keys, grid_estimates):
    print(f"true {key[0]:+.1f}  grid {est:+.2f}  Nelder-Mead {recovered[key]:+.2f}")
"""),
        md(r"""
The grid estimates match the Nelder–Mead fits to within the grid spacing, including the runs to the lower
bound (−10). That is a useful cross-check: a local optimizer can stop in the wrong place, while a grid sees the
whole landscape. With batches, a fine grid over every dataset costs less than a few optimizer runs.

## Try it

1. Rerun the recovery with `n_trials = 1000` and 20 datasets per true value, using the single-batch grid search. Which true values become recoverable?
2. **Priors / MAP estimation:** add a Gaussian penalty $\frac{(\omega_2 - m)^2}{2 s^2}$ to the objective (e.g. $m=-4$, $s=2$). How do the estimates for the small $\omega_2$ values change?
3. Fit $\omega_2$ of the **3-level** model to the recovery datasets. Is $\omega_2$ still recovered when $\omega_3$ is fitted too?
4. **Response model:** simulate an agent who chooses $y^{(k)}=1$ with probability $s\big(\zeta\,\hat\mu_2^{(k)}\big)$, using the model's predictions `traj["x2"]["mu_hat"]`. Write an objective that returns the negative log-likelihood of the *choices* $y$ and fit $\omega_2$ and $\zeta$ together.
"""),
    ]


# =============================================================================
# 05 · Extending ghgf
# =============================================================================
def nb05() -> list[dict]:
    return [
        header("05", "Extending ghgf", [
            "how to write your own `CouplingFunction` and check its derivatives by finite differences",
            "the contract every node type follows (`predict`, `update`, messages, wiring hooks, …)",
            "how to write a new node type — a **Poisson input node** for count data — and check its update",
            "how to wire a custom node into a `Network` and run it",
            "how to make custom couplings and nodes work with **batches** of models",
        ]),
        SETUP_MD,
        "SETUP",
        code(r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from ghgf import ContinuousInputNode, ContinuousStateNode, CouplingFunction, Network, Node, coupling, ops

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
"""),
        md(r"""
## 1 · A custom coupling function

A value coupling needs $g$, $g'$ and $g''$, because the parent's update is a second-order expansion
(eqs. 50–51). A `CouplingFunction` is just a name and three scalar functions:

```python
CouplingFunction(name, g, dg, d2g)
```

Two examples:

* a **leaky ReLU**, $g(x) = x$ for $x > 0$ and $g(x) = a\,x$ otherwise — it never has $g' = 0$, so it cannot "die" (see notebook 03);
* a smooth **algebraic sigmoid**, $g(x) = x/\sqrt{1+x^2}$, with $g'(x) = (1+x^2)^{-3/2}$ and $g''(x) = -3x\,(1+x^2)^{-5/2}$.

Hand-written derivatives are easy to get wrong, so always compare them with central finite differences.
(Avoid the name `"linear"`: the package uses it to recognise the identity coupling.)

The functions are written with `ghgf.ops` (`ops.where`, `ops.sqrt`), which use fast `math` for single
numbers and NumPy for arrays. That way the couplings also work when a network runs a **batch** of models at
once (notebook 04). With `x if x > 0 else ...` or `math.sqrt` they would work for single models only.
"""),
        code(r"""
def leaky_relu(slope=0.1):
    return CouplingFunction(
        f"leaky_relu({slope})",
        g=lambda x: ops.where(x > 0, x, slope * x),
        dg=lambda x: ops.where(x > 0, 1.0, slope),
        d2g=lambda x: 0.0,
    )


def algebraic_sigmoid():
    return CouplingFunction(
        "algebraic_sigmoid",
        g=lambda x: x / ops.sqrt(1.0 + x * x),
        dg=lambda x: (1.0 + x * x) ** -1.5,
        d2g=lambda x: -3.0 * x * (1.0 + x * x) ** -2.5,
    )


def check_derivatives(cf, xs, h=1e-5):
    # largest |analytic - finite difference| error for g' and g''
    err1 = max(abs(cf.dg(x) - (cf.g(x + h) - cf.g(x - h)) / (2 * h)) for x in xs)
    err2 = max(abs(cf.d2g(x) - (cf.dg(x + h) - cf.dg(x - h)) / (2 * h)) for x in xs)
    print(f"{cf.name:<20} max error g': {err1:.1e}   g'': {err2:.1e}")
    return err1 < 1e-6 and err2 < 1e-5


test_points = [-2.3, -0.7, -0.1, 0.3, 1.1, 2.9]     # away from the kink of the leaky ReLU at 0
for cf in (leaky_relu(0.1), algebraic_sigmoid(), coupling.tanh()):
    assert check_derivatives(cf, test_points)
"""),
        md(r"""
Let's plug the new couplings into the "push" network from notebook 03. The ReLU and leaky-ReLU parents start
at $\mu = -1$, where a plain ReLU parent is dead; the algebraic sigmoid starts at 0 (see below why).
"""),
        code(r"""
rng = np.random.default_rng(5)
T = 300
kk = np.arange(T)
true_push = np.where((kk >= 100) & (kk < 200), 0.15, 0.0)
u_p = np.cumsum(true_push + rng.normal(0, 0.1, T)) + rng.normal(0, 0.2, T)
ALPHA = 0.3


def push_net(g, mu0=-1.0):
    net = Network()
    net.add_nodes(ContinuousInputNode("u", eps=math.log(0.04)),
                  ContinuousStateNode("x", mu=u_p[0], omega=math.log(0.1 ** 2)),
                  ContinuousStateNode("p", mu=mu0, pi=1.0, omega=-6.0))
    net.value_coupling("x", "u")
    net.value_coupling("p", "x", strength=ALPHA, coupling=g)
    return net


fig, ax = plt.subplots(figsize=(10, 3.6))
for g, mu0, col in [(coupling.relu(), -1.0, "C3"), (leaky_relu(0.1), -1.0, "C0"), (algebraic_sigmoid(), 0.0, "C2")]:
    tr = push_net(g, mu0).fit(u_p)
    ax.plot(kk, [ALPHA * g(m) for m in tr["p"]["mu"]], color=col, lw=1.8,
            label=f"{g.name}, start {mu0:g}: surprise {tr.total_surprise():.0f}")
ax.step(kk, true_push, color="0.4", ls="--", lw=1, where="post", label="true push")
ax.set(xlabel="trial", ylabel=r"inferred push $\alpha\, g(\mu_p)$", title="Custom couplings in action")
ax.legend(frameon=False, fontsize=8, loc="upper right")
plt.show()
"""),
        md(r"""
The plain ReLU stays dead; the leaky ReLU and the algebraic sigmoid both pick up the push.

**Why not start the algebraic sigmoid at −1 too?** The parent's precision gets the term
$-\alpha\, g''(\mu_p)\,\hat\pi_a\,\delta_a$ (eq. 50). For a curved $g$ this can be negative, and if it outweighs
the rest the posterior precision becomes negative — the quadratic approximation has broken down. The package
refuses to continue and raises `NegativePrecisionError` (or returns `NaN`s with
`Network(on_negative_precision="nan")`). Piecewise-linear couplings ($g'' = 0$) never have this problem.
"""),
        code(r"""
from ghgf import NegativePrecisionError

try:
    push_net(algebraic_sigmoid(), mu0=-1.0).fit(u_p)
except NegativePrecisionError as err:
    print("NegativePrecisionError:", err)
else:
    print("no breakdown with these data")
"""),
        md(r"""

## 2 · The node contract

Every node is a subclass of `ghgf.Node`. The `Network` only talks to nodes through this interface:

| member | who calls it | what it must do |
|---|---|---|
| `TRACKED` (class attribute) | `Network.fit` via `record()` | names of the attributes recorded every trial |
| `CAN_BE_PARENT`, `is_input` | `Network` | whether the node may be a parent; whether it receives data |
| `__init__` | you | call `super().__init__(name)`, store parameters, call `self.reset()` |
| `reset()` | `Network.reset` / `fit` | restore the initial state |
| `check_value_parent(p)`, `check_volatility_parent(p)` | when an edge is added (on the **child**) | raise `TypeError` to reject a parent; the base class rejects all |
| `check_value_child(c)`, `check_volatility_child(c)` | when an edge is added (on the **parent**) | raise `TypeError` to reject a child; the base class accepts all |
| `predict(t)` | top-down, after all parents | set `mu_hat`, `pi_hat` from the parents (`parent.mu_hat` is the parent's current prediction, `parent.mu_prev` its previous posterior); reset per-trial state |
| `observe(value)` | input nodes only, before the updates | store the datum; `None`/`NaN` means missing |
| `update()` | bottom-up, after all children | compute the posterior; state nodes call `self._gather_and_update()`, which applies $\pi = \hat\pi + \sum \text{precision}$, $\mu = \hat\mu + \sum \text{mean}/\pi$ |
| `value_message(edge)`, `volatility_message(edge)` | by the parent `edge.parent` during its update | return this node's contribution `Message(precision, mean)` to that parent, or `None` if nothing was observed |
| `volatility_message_dependencies()` | scheduler | nodes that must be updated before `volatility_message` can be sent (default `[self]`) |
| `surprise()` | `Network.step` (input nodes) | this trial's surprise, summed into `traj.surprise` |
| `record()` | `Network.fit` | `{field: value}` for this trial (default: the `TRACKED` attributes) |
| `make_message(precision, mean)` | your `value_message` / `volatility_message` | wraps a prediction error as a `Message`, or returns `None` when nothing was observed |

**Batches.** When parameters or inputs are arrays, the same methods receive arrays instead of numbers:
`mu_hat`, `pi_hat` and the parents' values hold one entry per model, and `observed` may be a boolean array
(some models saw their input, others did not). A node works in both modes if it

1. computes with `ghgf.ops` (`ops.exp`, `ops.log`, `ops.where`, …) or NumPy instead of `math`;
2. reads inputs with `ops.read_observation(value)`, which returns `(value, observed)` for numbers and arrays;
3. builds its messages with `self.make_message(precision, mean)`, which gives zero weight to models without data;
4. masks per-model results with `ops.where(self.observed, result, fallback)` instead of `if self.observed:`.

## 3 · Example: a Poisson input node for counts

Suppose the data are **counts** (spikes per bin, events per day). A natural observation model is

$$u^{(k)} \sim \mathrm{Poisson}(\lambda), \qquad \log\lambda = \alpha\, g\big(x_p^{(k)}\big) + \log t,$$

with a continuous state $x_p$ as the log-rate and $t$ the bin length (exposure). Following the same recipe the
paper uses for binary inputs, the parent update is one Newton step on the log-joint, expanded around the
parent's prediction $\hat\mu_p$. With $\hat\lambda = t\,e^{\alpha g(\hat\mu_p)}$:

$$\frac{\partial \log p(u\mid x)}{\partial x} = \alpha g'\,(u - \hat\lambda), \qquad
\frac{\partial^2 \log p(u\mid x)}{\partial x^2} = \alpha g''\,(u - \hat\lambda) - \alpha^2 g'^2\,\hat\lambda,$$

so the message to the parent is

$$\text{precision} = \alpha^2 g'^2\,\hat\lambda - \alpha\, g''\,(u - \hat\lambda), \qquad \text{mean} = \alpha\, g'\,(u - \hat\lambda).$$

This has exactly the form of the binary-input messages (eqs. 85–86), with the Bernoulli variance
$\hat\mu(1-\hat\mu)$ replaced by the Poisson variance $\hat\lambda$. The surprise is
$-\log \mathrm{Poisson}(u;\hat\lambda) = \hat\lambda - u\log\hat\lambda + \log u!$.
"""),
        code(r"""
lgamma = np.vectorize(math.lgamma, otypes=[float])     # log(u!) for numbers and arrays


class PoissonInputNode(Node):
    '''Observed count u ~ Poisson(t * exp(sum_i alpha_i g_i(x_i))) with continuous log-rate parents.'''

    TRACKED = ("value", "mu_hat", "surprise_value")   # mu_hat = predicted rate (expected count)
    CAN_BE_PARENT = False
    is_input = True

    def __init__(self, name):
        super().__init__(name)
        self.reset()

    def reset(self):
        self.value = float("nan")
        self.mu_hat = 1.0
        self.mu = self.pi = self.pi_hat = float("nan")   # not used: this node has no Gaussian belief
        self.observed = False
        self.surprise_value = 0.0

    # ---- wiring: only continuous state nodes may predict the log-rate; no volatility parents
    def check_value_parent(self, parent):
        if not isinstance(parent, ContinuousStateNode):
            raise TypeError("Value parents of a Poisson input must be ContinuousStateNodes")
    # check_volatility_parent is inherited from Node and rejects every volatility parent

    # ---- one trial
    def predict(self, t):
        self.t = t
        log_rate = sum(e.strength * e.coupling.g(e.parent.mu_hat) for e in self.value_parents)
        self.mu_hat = t * ops.exp(log_rate)
        self.value, self.observed, self.surprise_value = float("nan"), False, 0.0

    def observe(self, value):
        self.value, self.observed = ops.read_observation(value)      # NaN / None = missing
        counts = np.asarray(self.value)
        counts = counts[~np.isnan(counts)]
        if np.any(counts < 0) or np.any(counts != np.round(counts)):
            raise ValueError(f"Poisson input {self.name!r} received {value!r}; expected counts")

    def update(self):
        if ops.any_true(self.observed):
            lam, u = self.mu_hat, self.value
            s = lam - u * ops.log(lam) + lgamma(u + 1.0)
            self.surprise_value = ops.where(self.observed, s, 0.0)   # 0 for models without data

    def surprise(self):
        return self.surprise_value

    # ---- prediction error -> value parent
    def value_message(self, edge):
        if not ops.any_true(self.observed):
            return None
        lam = self.mu_hat
        delta = self.value - lam
        a = edge.strength
        x = edge.parent.mu_hat
        g1, g2 = edge.coupling.dg(x), edge.coupling.d2g(x)
        return self.make_message(a * a * g1 * g1 * lam - a * g2 * delta, a * g1 * delta)
"""),
        md(r"""
### Check the update against a numerical Newton step

For a single parent, the posterior should be one Newton step of the log-joint
$f(x) = -\tfrac12\hat\pi_p (x-\hat\mu_p)^2 + \log p(u\mid x)$ from $\hat\mu_p$:
$\;\pi_p = -f''(\hat\mu_p)$, $\;\mu_p = \hat\mu_p - f'(\hat\mu_p)/f''(\hat\mu_p)$. We compute $f'$ and $f''$ by
finite differences — with a nonlinear coupling, to exercise the $g''$ term.
"""),
        code(r"""
alpha, g = 0.8, coupling.tanh()
check = Network()
check.add_nodes(PoissonInputNode("n"), ContinuousStateNode("x", mu=0.5, pi=2.0, omega=-1.0))
check.value_coupling("x", "n", strength=alpha, coupling=g)
check.step({"n": 4})
x = check["x"]

f = lambda z: -0.5 * x.pi_hat * (z - x.mu_hat) ** 2 + 4 * alpha * g(z) - math.exp(alpha * g(z))
h, m = 1e-4, x.mu_hat
d1 = (f(m + h) - f(m - h)) / (2 * h)
d2 = (f(m + h) - 2 * f(m) + f(m - h)) / h ** 2
print(f"precision: node {x.pi:.6f}   Newton {-d2:.6f}")
print(f"mean:      node {x.mu:.6f}   Newton {m - d1 / d2:.6f}")
assert math.isclose(x.pi, -d2, rel_tol=1e-5) and math.isclose(x.mu, m - d1 / d2, rel_tol=1e-5)
"""),
        md(r"""
### Wire it into a network

The new node plugs into the existing machinery: a continuous log-rate `x1` with a volatility parent `x2` on
top — a "Poisson HGF". Scheduling, missing data, trajectories and surprise all work without further changes.
"""),
        code(r"""
rng = np.random.default_rng(1)
T = 400
true_rate = np.repeat([2.0, 8.0, 3.0, 15.0], T // 4)
counts = rng.poisson(true_rate).astype(float)
counts[rng.random(T) < 0.05] = np.nan                # a few missing bins

net = Network()
net.add_nodes(
    PoissonInputNode("n"),
    ContinuousStateNode("x1", mu=math.log(3.0), pi=1.0, omega=-4.0),   # log-rate
    ContinuousStateNode("x2", mu=0.0, pi=1.0, omega=-4.0),             # its log-volatility
)
net.value_coupling("x1", "n")
net.volatility_coupling("x2", "x1")
print(net.summary())

traj = net.fit({"n": counts})
print(f"\ntotal surprise: {traj.total_surprise():.1f} nats;  fields recorded for n: {list(traj['n'])}")
"""),
        code(r"""
k = np.arange(T)
m1, s1 = traj["x1"]["mu"], 1 / np.sqrt(traj["x1"]["pi"])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax1.scatter(k, counts, s=6, color="0.5", alpha=0.6, label="observed counts")
ax1.step(k, true_rate, color="k", lw=1, where="post", label="true rate")
ax1.plot(k, np.exp(m1), color="C0", lw=1.8, label=r"inferred rate $e^{\mu_1}$")
ax1.fill_between(k, np.exp(m1 - 2 * s1), np.exp(m1 + 2 * s1), color="C0", alpha=0.2, lw=0,
                 label=r"$e^{\mu_1 \pm 2\sigma_1}$")
ax1.set(ylabel="count per bin", title="A Poisson HGF built from a custom input node")
ax1.legend(frameon=False, fontsize=8, loc="upper left")
ax2.plot(k, traj["x2"]["mu"], color="C1", lw=2, label=r"$\mu_2$ (log-volatility of the log-rate)")
ax2.set(xlabel="time bin", ylabel=r"$\mu_2$")
ax2.legend(frameon=False, fontsize=8, loc="upper left")
plt.show()
"""),
        md(r"""
The wiring hooks work for the new node too:
"""),
        code(r"""
for description, action in [
    ("Poisson node as a parent", lambda: net.value_coupling("n", "x2")),
    ("volatility parent on the Poisson node", lambda: net.volatility_coupling("x2", "n")),
]:
    try:
        action()
    except TypeError as err:
        print(f"REJECTED  {description}: {err}")
"""),
        md(r"""
### Run a batch

Because the node follows the four batch rules above, a whole batch of Poisson HGFs runs in one call. Here
60 models differ in $\omega_1$, the volatility of the log-rate; the total surprise per model shows which
$\omega_1$ fits these counts best. Each model's numbers equal those of the same model run on its own.
"""),
        code(r"""
def poisson_hgf(omega1):
    net = Network(on_negative_precision="nan")
    net.add_nodes(PoissonInputNode("n"),
                  ContinuousStateNode("x1", mu=math.log(3.0), pi=1.0, omega=omega1),
                  ContinuousStateNode("x2", mu=0.0, pi=1.0, omega=-4.0))
    net.value_coupling("x1", "n")
    net.volatility_coupling("x2", "x1")
    return net


omegas = np.linspace(-8.0, 0.0, 60)
batch = poisson_hgf(omegas)
batch.fit({"n": counts})
totals = batch.surprise()                                        # one total per model
best = omegas[np.argmin(totals)]

single = poisson_hgf(omegas[10])
single.fit({"n": counts})
assert math.isclose(totals[10], single.surprise(), rel_tol=1e-10)   # batch = one-by-one

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(omegas, totals, color="C0", lw=2)
ax.axvline(best, color="C3", ls="--", lw=1.2, label=rf"best $\omega_1$ = {best:.2f}")
ax.set(xlabel=r"$\omega_1$", ylabel="total surprise (nats)", title="60 Poisson HGFs in one batch")
ax.legend(frameon=False, fontsize=8)
plt.show()
"""),
        md(r"""
## Try it

1. Use `time_steps` as **exposure**: give some bins length 2 or 0.5 and simulate counts with rate × length. Does the model still recover the rate per unit time?
2. Couple the rate through `coupling.tanh()` with `strength=3`: the rate is then capped at $e^3 \approx 20$. What happens when the true rate exceeds the cap?
3. Override `record()` to also store the predicted log-rate (add the field to the returned dict).
4. Write your own node: e.g. a `ContinuousInputNode` subclass that ignores outliers by refusing observations more than 5 predictive sd's away (hint: override `observe` or `update`; inspect `mu_hat`, `pi_hat` of the value parent).
"""),
    ]


NOTEBOOKS = {
    "01_getting_started": nb01,
    "02_continuous_inputs": nb02,
    "03_custom_networks": nb03,
    "04_fitting_parameters": nb04,
    "05_extending_ghgf": nb05,
}


# =============================================================================
# build
# =============================================================================
def build() -> list[Path]:
    sources = read_package()
    paths = []
    for stem, make in NOTEBOOKS.items():
        cells = [setup_cell(sources) if c == "SETUP" else c for c in make()]
        nb = notebook(stem, cells)
        path = HERE / f"{stem}.ipynb"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(nb, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        paths.append(path)
        n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
        print(f"wrote {path.name}  ({len(nb['cells'])} cells, {n_code} code)")
    print(f"embedded ghgf files: {', '.join(sources)}")
    return paths


# =============================================================================
# check: run every notebook's code in a clean subprocess
# =============================================================================
_PREAMBLE = '''\
# --- check harness preamble (not part of the notebook) ---
import importlib.util as _ilu, os as _os, sys as _sys
assert _ilu.find_spec("ghgf") is None, "ghgf must NOT be importable before the setup cell"
import matplotlib as _mpl
_mpl.use("Agg")
import matplotlib.pyplot as _plt
_FIG_DIR, _FIG_STEM, _FIG_N = {fig_dir!r}, {stem!r}, [0]
def _show(*args, **kwargs):
    for _num in _plt.get_fignums():
        _FIG_N[0] += 1
        if _FIG_DIR:
            _plt.figure(_num).savefig(_os.path.join(_FIG_DIR, f"{{_FIG_STEM}}_{{_FIG_N[0]:02d}}.png"), dpi=90)
    _plt.close("all")
_plt.show = _show
'''

_POSTAMBLE = '''\
# --- check harness postamble ---
_show()
import ghgf as _g
_norm = lambda p: _os.path.normcase(_os.path.realpath(p))
_where = _os.path.dirname(_norm(_g.__file__))
assert _where.startswith(_norm(_os.getcwd())), f"ghgf was imported from {_where}, not from the embedded copy"
print(f"[harness] {_FIG_N[0]} figures; ghgf loaded from the embedded copy in {_where}")
'''

_MAGIC = re.compile(r"^\s*[!%]")


def notebook_to_script(nb: dict, stem: str, fig_dir: str) -> tuple[str, list[tuple[int, int]]]:
    parts = [_PREAMBLE.format(fig_dir=fig_dir, stem=stem)]
    starts = []  # (first line of the cell in the script, cell index)
    line = parts[0].count("\n") + 1
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        src = "\n".join(l for l in src.split("\n") if not _MAGIC.match(l))
        block = f"# ---- cell {idx} ----\n{src}\n\n"
        starts.append((line, idx))
        parts.append(block)
        line += block.count("\n")
    parts.append(_POSTAMBLE)
    return "".join(parts), starts


def check(paths: list[Path], fig_dir: str | None, verbose: bool = False) -> bool:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env.update(MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    if fig_dir:
        fig_dir = str(Path(fig_dir).resolve())
        os.makedirs(fig_dir, exist_ok=True)
    ok_all = True
    print()
    for path in paths:
        nb = json.loads(path.read_text(encoding="utf-8"))
        for key in ("nbformat", "nbformat_minor", "metadata", "cells"):
            assert key in nb, f"{path.name}: missing {key}"
        for c in nb["cells"]:
            assert {"id", "cell_type", "metadata", "source"} <= set(c), f"{path.name}: bad cell"
            if c["cell_type"] == "code":
                assert c["outputs"] == [] and c["execution_count"] is None, f"{path.name}: stored outputs"
        script, starts = notebook_to_script(nb, path.stem, fig_dir or "")
        with tempfile.TemporaryDirectory(prefix="ghgf_nbcheck_") as tmp:
            script_path = os.path.join(tmp, "notebook_script.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)
            t0 = time.perf_counter()
            proc = subprocess.run([sys.executable, script_path], cwd=tmp, env=env,
                                  capture_output=True, text=True, encoding="utf-8", timeout=600)
            dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {path.name:<28} {dt:6.1f} s")
        if verbose:
            print("      stdout:\n        " + "\n        ".join(proc.stdout.strip().splitlines()))
        tail = [l for l in proc.stdout.strip().splitlines() if l.startswith("[harness]")]
        if tail and not verbose:
            print("      " + tail[-1])
        if proc.stderr.strip():
            err = proc.stderr.strip().splitlines()
            if not ok:
                lines = [int(m) for m in re.findall(r'notebook_script\.py", line (\d+)', proc.stderr)]
                if lines:
                    cell = max((idx for first, idx in starts if first <= lines[-1]), default=None)
                    print(f"      failing notebook cell index: {cell}")
            print("      stderr:\n        " + "\n        ".join(err[-25:]))
    return ok_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="after building, run every notebook in a clean subprocess")
    ap.add_argument("--figures", metavar="DIR", help="with --check: save every figure as a PNG in DIR")
    ap.add_argument("--verbose", action="store_true", help="with --check: print each notebook's output")
    args = ap.parse_args()
    paths = build()
    if args.check:
        ok = check(paths, args.figures, args.verbose)
        print("\nall notebooks ran cleanly" if ok else "\nSOME NOTEBOOKS FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
