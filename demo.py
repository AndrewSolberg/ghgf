"""Demo of the modular gHGF.   Run from generalized_HGF/:  python demo.py

1. Binary HGF on a probabilistic reversal-learning task (template).
2. Continuous HGF tracking a random walk whose volatility changes (template).
3. A custom network built from single nodes:
     - two input streams, each with its own state, sharing ONE volatility parent
     - a tanh value parent that pushes stream B's drift (nonlinear value coupling)
     - a noise parent that learns stream A's observation noise
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from ghgf import ContinuousInputNode, ContinuousStateNode, Network, binary_hgf, continuous_hgf, coupling

rng = np.random.default_rng(42)
BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#888888", "#2a9d63"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def demo_binary(ax_top, ax_bot):
    p_true = np.repeat([0.8, 0.2, 0.8, 0.2, 0.9, 0.1, 0.5], [60, 40, 40, 30, 30, 30, 50])
    u = (rng.random(p_true.size) < p_true).astype(float)
    net = binary_hgf(3, mu=[0.0, 1.0], pi=[1.0, 1.0], omega=[-3.0, -6.0], kappa=1.0)
    tr = net.fit(u)
    k = np.arange(u.size)

    ax_top.plot(k, p_true, color=GREY, lw=1.5, label="true p(u=1)")
    ax_top.scatter(k, u, s=6, color=GREY, alpha=0.5)
    ax_top.plot(k, sigmoid(tr["x2"]["mu"]), color=BLUE, lw=2, label="belief s(μ₂)")
    ax_top.set_title(f"Binary HGF — total surprise {net.surprise():.1f} nats", loc="left")
    ax_top.legend(frameon=False, loc="lower left", fontsize=8)
    ax_bot.plot(k, tr["x3"]["mu"], color=ORANGE, lw=2, label="μ₃ (log-volatility)")
    ax_bot.set_xlabel("trial")
    ax_bot.legend(frameon=False, fontsize=8)


def demo_continuous(ax_top, ax_bot):
    sd = np.repeat([0.05, 0.6, 0.05, 0.6], 100)
    x = np.cumsum(rng.normal(0, sd))
    u = x + rng.normal(0, 0.2, x.size)
    net = continuous_hgf(2, mu=[u[0], 0.0], omega=[-4.0, -5.0], kappa=1.0, eps_u=math.log(0.04))
    tr = net.fit(u)
    k = np.arange(u.size)
    m, s = tr["x1"]["mu"], 1 / np.sqrt(tr["x1"]["pi"])

    ax_top.scatter(k, u, s=4, color=GREY, alpha=0.6, label="input u")
    ax_top.plot(k, m, color=BLUE, lw=1.5, label="μ₁ ± σ₁")
    ax_top.fill_between(k, m - s, m + s, color=BLUE, alpha=0.2, lw=0)
    ax_top.set_title(f"Continuous HGF — total surprise {net.surprise():.1f} nats", loc="left")
    ax_top.legend(frameon=False, fontsize=8)
    ax_bot.plot(k, tr["x2"]["mu"], color=ORANGE, lw=2, label="μ₂ (log-volatility)")
    ax_bot.plot(k, 2 * np.log(sd) - np.mean(2 * np.log(sd)), color=GREY, ls="--", lw=1, label="true log-variance (centred)")
    ax_bot.set_xlabel("trial")
    ax_bot.legend(frameon=False, fontsize=8)


def demo_custom(axes):
    T = 400
    regime = np.repeat([0.05, 0.5, 0.05, 0.5], T // 4)          # shared volatility
    push = 0.15 * np.where((np.arange(T) > 150) & (np.arange(T) < 250), 1.0, 0.0)
    xa = np.cumsum(rng.normal(0, regime))
    xb = np.cumsum(rng.normal(0, regime) + push)
    noise_a = np.where(np.arange(T) < 200, 0.2, 1.0)            # stream A gets noisier halfway
    ua = xa + rng.normal(0, noise_a)
    ub = xb + rng.normal(0, 0.2, T)
    ub[rng.random(T) < 0.1] = np.nan                            # 10 % missing data in stream B

    net = Network(on_negative_precision="nan")
    net.add_nodes(
        ContinuousInputNode("uA", eps=math.log(0.04)),
        ContinuousInputNode("uB", eps=math.log(0.04)),
        ContinuousStateNode("xA", mu=ua[0], omega=-4.0),
        ContinuousStateNode("xB", mu=ub[0], omega=-4.0),
        ContinuousStateNode("volatility", omega=-6.0),
        ContinuousStateNode("drift", mu=0.0, omega=-5.0, autoconnection=0.98),
        ContinuousStateNode("noiseA", omega=-3.0),
    )
    net.value_coupling("xA", "uA")
    net.value_coupling("xB", "uB")
    net.volatility_coupling("volatility", "xA", strength=1.0)   # one parent,
    net.volatility_coupling("volatility", "xB", strength=1.0)   # two children
    net.value_coupling("drift", "xB", strength=0.5, coupling=coupling.tanh())  # relu() also works, but a ReLU parent below 0 gets no PE (dead unit)
    net.volatility_coupling("noiseA", "uA", strength=1.0)       # noise parent
    print(net.summary(), "\n")

    tr = net.fit({"uA": ua, "uB": ub})
    k = np.arange(T)
    ax1, ax2, ax3 = axes
    ax1.scatter(k, ub, s=4, color=GREY, alpha=0.6, label="uB (10 % missing)")
    ax1.plot(k, tr["xB"]["mu"], color=BLUE, lw=1.5, label="μ_xB")
    ax1.plot(k, xb, color="black", lw=0.8, alpha=0.6, label="true xB")
    ax1.set_title("Custom network — stream B", loc="left")
    ax1.legend(frameon=False, fontsize=8)
    ax2.plot(k, tr["volatility"]["mu"], color=ORANGE, lw=2, label="shared volatility parent")
    ax2.plot(k, 0.5 * np.tanh(tr["drift"]["mu"]), color=GREEN, lw=2, label="inferred push 0.5·tanh(drift)")
    ax2.plot(k, push, color=GREEN, ls="--", lw=1, label="true push")
    ax2.legend(frameon=False, fontsize=8)
    ax3.plot(k, tr["noiseA"]["mu"], color="#9b59b6", lw=2, label="noise parent of uA")
    ax3.step(k, 2 * np.log(noise_a) - 2 * np.log(0.2), color=GREY, ls="--", lw=1, where="mid",
             label="true log-noise change")
    ax3.set_xlabel("trial")
    ax3.legend(frameon=False, fontsize=8)


if __name__ == "__main__":
    fig = plt.figure(figsize=(15, 8.5), layout="constrained")
    gs = fig.add_gridspec(6, 3)
    demo_binary(fig.add_subplot(gs[:4, 0]), fig.add_subplot(gs[4:, 0]))
    demo_continuous(fig.add_subplot(gs[:4, 1]), fig.add_subplot(gs[4:, 1]))
    demo_custom([fig.add_subplot(gs[:2, 2]), fig.add_subplot(gs[2:4, 2]), fig.add_subplot(gs[4:, 2])])
    fig.suptitle("Modular generalized HGF (Weber et al., 2026)", x=0.01, ha="left", fontsize=13)
    out = "ghgf_demo.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")
    plt.show()
