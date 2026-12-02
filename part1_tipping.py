"""
Assignment 3 - Part 1: Baseline (mean-field) tipping landscape
EV adoption as a Stag Hunt on a complete network with infrastructure feedback.

Run:
    python part1_tipping.py                      # defaults (21 x 21 grid)
    python part1_tipping.py --grid 15 --seeds 3  # 15 x 15 grid, 3 seeds per cell
    python part1_tipping.py --a0 1.0 --beta-i 2.5 --g-i 0.1 --T 150

Requires: numpy, networkx, matplotlib
(Mesa is not needed here; the model is implemented directly so the payoff and
update logic is fully visible. The same `run_model` works for any NetworkX graph,
so it can be reused for Part 2 by passing an ER or BA graph.)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Params:
    N: int = 200          # population size
    T: int = 150         # time horizon (number of update steps)
    a0: float = 1.0       # baseline coordination payoff
    b: float = 1.0        # status-quo (ICE) payoff
    beta_i: float = 2.5   # infrastructure feedback sensitivity (beta_I)
    g_i: float = 0.1      # infrastructure adjustment rate (g_I)
    tie_tol: float = 1e-12  # payoffs closer than this count as an exact tie


# --------------------------------------------------------------------------- #
# Model pieces
# --------------------------------------------------------------------------- #
def coordination_payoff(I: float, p: Params) -> float:
    """a(I) = a0 + beta_I * I   (Eq. 1)"""
    return p.a0 + p.beta_i * I


def degree_normalised_payoffs(s: np.ndarray, A: np.ndarray, k: np.ndarray,
                              I: float, p: Params) -> np.ndarray:
    """
    Round payoff of every agent under its CURRENT strategy (Eqs. 2-4).
      s : (N,) array, 1 = EV (C), 0 = ICE (D)
      A : (N,N) adjacency matrix
      k : (N,) degrees
    ICE agent : pi = b
    EV agent  : pi = x_i * a(I),  x_i = (# EV neighbours) / k_i
    """
    x = (A @ s) / k                       # local fraction of EV neighbours
    return np.where(s == 1, x * coordination_payoff(I, p), p.b)


def imitate(s: np.ndarray, payoff: np.ndarray, A: np.ndarray, p: Params) -> np.ndarray:
    """
    Synchronous imitate-the-best rule (Eq. 6).
    Each agent looks at itself + its neighbours and copies the strategy of the
    highest-payoff one. Ties: the agent keeps its own strategy if it is among
    the best; otherwise the lowest-index best neighbour is copied
    (deterministic, matches 'resolved by candidate iteration order' with self
    listed first).
    """
    N = len(s)
    # candidate payoff matrix: -inf where j is neither a neighbour of i nor i itself
    cand = np.where(A > 0, payoff[None, :], -np.inf)
    best = cand.max(axis=1)                                   # best payoff in neighbourhood
    self_is_best = payoff >= best - p.tie_tol                 # own payoff ties for best
    is_best = cand >= best[:, None] - p.tie_tol               # (N,N) bool
    first_best = is_best.argmax(axis=1)                       # lowest-index best neighbour
    new_s = np.where(self_is_best, s, s[first_best])
    return new_s


def run_model(G: nx.Graph, X0: float, I0: float, p: Params,
              rng: np.random.Generator, record: bool = False):
    """
    Simulate one run on graph G.

    Per step t (all quantities use the state at the start of the step):
        1. X(t) = mean(s);  payoffs computed with a(I(t))
        2. strategies:  s(t+1) = imitate(s(t), payoffs)
        3. infrastructure: I(t+1) = clip(I(t) + g_I (X(t) - I(t)), 0, 1)   (Eq. 5)

    Initial adopters: exactly round(X0 * N) nodes chosen uniformly at random.
    Returns final adoption X(T) (and trajectories if record=True).
    """
    N = G.number_of_nodes()
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()), dtype=float)
    A_self = A + np.eye(N)            # neighbourhood incl. the agent itself
    k = A.sum(axis=1)
    assert np.all(k > 0), "isolated nodes make degree normalisation undefined"

    s = np.zeros(N)
    n_seed = int(round(X0 * N))
    s[rng.permutation(N)[:n_seed]] = 1.0
    I = float(I0)

    X_hist, I_hist = [s.mean()], [I]
    for _ in range(p.T):
        X = s.mean()
        payoff = degree_normalised_payoffs(s, A, k, I, p)
        s = imitate(s, payoff, A_self, p)
        I = float(np.clip(I + p.g_i * (X - I), 0.0, 1.0))
        if record:
            X_hist.append(s.mean())
            I_hist.append(I)

    if record:
        return np.array(X_hist), np.array(I_hist)
    return s.mean()


# --------------------------------------------------------------------------- #
# 2D sweep over (X0, I0)
# --------------------------------------------------------------------------- #
def sweep(p: Params, n_grid: int = 21, n_seeds: int = 1, base_seed: int = 12345):
    """
    Returns X0_vals, I0_vals, X_final (shape [len(I0), len(X0)], mean over seeds).
    Each (grid point, replicate) gets its own independent seed spawned from
    `base_seed`, so the whole sweep is exactly reproducible.
    """
    G = nx.complete_graph(p.N)
    X0_vals = np.linspace(0.0, 5.0, n_grid)
    I0_vals = np.linspace(0.0, 5.0, n_grid)
    seeds = np.random.SeedSequence(base_seed).spawn(n_grid * n_grid * n_seeds)

    X_final = np.zeros((n_grid, n_grid))
    spread = np.zeros((n_grid, n_grid))     # std across seeds (should be 0 on K_N)
    idx = 0
    for i, I0 in enumerate(I0_vals):
        for j, X0 in enumerate(X0_vals):
            vals = []
            for _ in range(n_seeds):
                rng = np.random.default_rng(seeds[idx]); idx += 1
                vals.append(run_model(G, X0, I0, p, rng))
            X_final[i, j] = np.mean(vals)
            spread[i, j] = np.std(vals)
    return X0_vals, I0_vals, X_final, spread


def plot_heatmap(X0_vals, I0_vals, X_final, p: Params, path: str):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    mesh = ax.pcolormesh(X0_vals, I0_vals, X_final, shading="nearest",
                         cmap="viridis", vmin=0, vmax=1)
    # analytic tipping boundary, Eq. (7):  X* = b / (a0 + beta_I * I)
    I_line = np.linspace(0, 1, 400)
    X_line = p.b / (p.a0 + p.beta_i * I_line)
    ax.plot(X_line, I_line, "w--", lw=2, label=r"analytic: $X^*=b/(a_0+\beta_I I)$")
    ax.set_xlim(-0.025, 1.025); ax.set_ylim(-0.025, 1.025)
    ax.set_xlabel(r"Initial adoption $X_0$")
    ax.set_ylabel(r"Initial infrastructure $I_0$")
    ax.set_title(f"Mean final adoption $X(T={p.T})$, complete graph $K_{{{p.N}}}$")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.colorbar(mesh, ax=ax, label=r"Final adoption $X^*$")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--a0", type=float, default=1.0)
    ap.add_argument("--b", type=float, default=1.0)
    ap.add_argument("--beta-i", type=float, default=2.5)
    ap.add_argument("--g-i", type=float, default=0.1)
    ap.add_argument("--grid", type=int, default=21, help="grid points per axis (assignment suggests e.g. 15)")
    ap.add_argument("--seeds", type=int, default=1, help="replicates per grid point")
    ap.add_argument("--seed", type=int, default=12345, help="base random seed")
    ap.add_argument("--out", default="figure1_heatmap.png")
    a = ap.parse_args()

    p = Params(N=a.N, T=a.T, a0=a.a0, b=a.b, beta_i=a.beta_i, g_i=a.g_i)
    print(f"Params: {p}\nGrid {a.grid}x{a.grid}, {a.seeds} seed(s)/cell, base seed {a.seed}")

    X0v, I0v, Xf, spread = sweep(p, a.grid, a.seeds, a.seed)
    print(f"Max std across seeds in any cell: {spread.max():.3g} "
          "(0 expected on the complete graph: seeding positions are irrelevant)")

    np.savez("figure1_data.npz", X0=X0v, I0=I0v, X_final=Xf)
    plot_heatmap(X0v, I0v, Xf, p, a.out)
    print(f"Saved {a.out} and figure1_data.npz")

    # Optional: sanity check of simulated vs analytic boundary
    X_crit_theory = p.b / (p.a0 + p.beta_i * I0v)
    X_crit_sim = np.array([X0v[np.argmax(row > 0.5)] if (row > 0.5).any() else np.nan for row in Xf])
    print("\n I0   | X0* analytic | smallest grid X0 that tips")
    for I0, xt, xs in zip(I0v[::max(1, a.grid // 7)], X_crit_theory[::max(1, a.grid // 7)],
                          X_crit_sim[::max(1, a.grid // 7)]):
        print(f" {I0:4.2f} | {min(xt, 1):12.3f} | {xs:.3f}")
    plt.show()


if __name__ == "__main__":
    main()
