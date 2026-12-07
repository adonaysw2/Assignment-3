"""
Presentation visual for Assignment 3 (Part 3): one network, three scenarios.

A Mesa (2.x) version of the EV Stag Hunt model used in the notebook, built only to
draw the network for the policy presentation. It follows the same rules as
`run_model` in assignment3_ev_stag_hunt.ipynb and uses the same random-number
scheme, so replicate r here is exactly replicate r of the notebook's Part 3 ensemble.

Outputs (in the current folder):
    presentation_filmstrip.png   static snapshots for the PDF slides
    presentation_animation.gif   animation for the live talk

Run:  python presentation_mesa.py        (requires mesa<3, networkx, numpy, matplotlib)
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mesa import Agent, Model
from mesa.datacollection import DataCollector
from mesa.space import NetworkGrid
from mesa.time import StagedActivation

# ------------------------------------------------------------------
# Settings: keep these equal to the notebook (Params, Part 3 cells 20-22)
# ------------------------------------------------------------------
BASE_SEED = 12345
N, M_BA, T = 200, 3, 150
A0, B, BETA_I, G_I = 1.0, 1.0, 2.5, 0.1
TIE_TOL = 1e-12
X0, I0 = 0.25, 0.25                 # Part 3 operating point
SUB_DELTA_A0, SUB_WINDOW = 1.0, (0, 9)   # smallest subsidy reaching P(full) >= 0.9
SHOCK_DELTA_I, T_SHOCK = 0.45, 0         # smallest shock reaching P(full) >= 0.9

SCENARIOS = [
    ("No policy", {"kind": "none"}),
    ("Temporary subsidy", {"kind": "subsidy", "delta_a0": SUB_DELTA_A0, "window": SUB_WINDOW}),
    ("Charging-network boost", {"kind": "shock", "delta_I": SHOCK_DELTA_I, "t_shock": T_SHOCK}),
]


# ------------------------------------------------------------------
# Mesa model
# ------------------------------------------------------------------
class Driver(Agent):
    """One driver on one node: strategy 1 = EV (C), 0 = petrol car (D)."""

    def __init__(self, unique_id, model, strategy):
        super().__init__(unique_id, model)
        self.strategy = strategy
        self.next_strategy = strategy
        self.payoff = 0.0
        self.neighbours = []          # filled in by the model once all agents exist

    # stage 1: degree-normalised Stag Hunt payoff, using everyone's current strategy
    def compute_payoff(self):
        if self.strategy == 1:
            x = sum(n.strategy for n in self.neighbours) / len(self.neighbours)
            self.payoff = x * self.model.coordination_payoff
        else:
            self.payoff = B

    # stage 2: imitate the best of {self} + neighbours (ties: keep own strategy,
    # otherwise copy the lowest-index best neighbour), without switching yet
    def choose(self):
        best = max(n.payoff for n in self.neighbours + [self])
        if self.payoff >= best - TIE_TOL:
            self.next_strategy = self.strategy
        else:
            leader = min((n for n in self.neighbours if n.payoff >= best - TIE_TOL),
                         key=lambda n: n.unique_id)
            self.next_strategy = leader.strategy

    # stage 3: everyone switches at the same time (synchronous update)
    def adopt(self):
        self.strategy = self.next_strategy


class EVTownModel(Model):
    """EV Stag Hunt on a fixed network with global charging infrastructure I(t)."""

    def __init__(self, G, initial_ev, policy):
        super().__init__()
        self.G = G
        self.grid = NetworkGrid(G)
        self.schedule = StagedActivation(self, stage_list=["compute_payoff", "choose", "adopt"])
        self.policy = policy
        self.infrastructure = I0
        self.t = 0
        self.coordination_payoff = A0

        agents = {}
        for node in sorted(G.nodes()):
            agent = Driver(node, self, 1 if node in initial_ev else 0)
            self.schedule.add(agent)
            self.grid.place_agent(agent, node)
            agents[node] = agent
        for node, agent in agents.items():
            agent.neighbours = [agents[nb] for nb in sorted(G.neighbors(node))]

        self.datacollector = DataCollector(
            model_reporters={"X": self.adoption, "I": lambda m: m.infrastructure},
            agent_reporters={"strategy": "strategy"},
        )
        self.datacollector.collect(self)

    def adoption(self):
        return sum(a.strategy for a in self.schedule.agents) / len(self.schedule.agents)

    def subsidy(self):
        p = self.policy
        if p["kind"] == "subsidy" and p["window"][0] <= self.t <= p["window"][1]:
            return p["delta_a0"]
        return 0.0

    def step(self):
        # 0. policy: one-off infrastructure shock
        if self.policy["kind"] == "shock" and self.t == self.policy["t_shock"]:
            self.infrastructure = min(1.0, self.infrastructure + self.policy["delta_I"])
        # all of step t uses the state at the start of step t
        X = self.adoption()
        self.coordination_payoff = A0 + self.subsidy() + BETA_I * self.infrastructure
        # 1-3. payoffs, choices, synchronous switch
        self.schedule.step()
        # 4. infrastructure moves towards adoption X(t)
        self.infrastructure = float(np.clip(self.infrastructure + G_I * (X - self.infrastructure), 0.0, 1.0))
        self.t += 1
        self.datacollector.collect(self)


# ------------------------------------------------------------------
# Same graph and same initial adopters as replicate r in the notebook
# ------------------------------------------------------------------
def replicate(r, policy):
    rng = np.random.default_rng([BASE_SEED, 3, 0, r])      # notebook: rng_for(part=3, scenario=0, r)
    G = nx.barabasi_albert_graph(N, M_BA, seed=int(rng.integers(2**31)))
    initial_ev = set(rng.permutation(N)[: int(round(X0 * N))].tolist())
    model = EVTownModel(G, initial_ev, policy)
    for _ in range(T):
        model.step()
    X = model.datacollector.get_model_vars_dataframe()["X"].to_numpy()
    I = model.datacollector.get_model_vars_dataframe()["I"].to_numpy()
    S = (model.datacollector.get_agent_vars_dataframe()["strategy"]
         .unstack("AgentID").sort_index(axis=1).to_numpy())     # rows: steps, columns: nodes
    return G, {"X": X, "I": I, "S": S}


def pick_example():
    """First replicate where the baseline fails and both policies reach full adoption."""
    for r in range(100):
        outs = [replicate(r, pol) for _, pol in SCENARIOS]
        finals = [o[1]["X"][-1] for o in outs]
        if finals[0] < 0.2 and finals[1] >= 0.95 and finals[2] >= 0.95:
            print("replicate used:", r, "final adoption:", np.round(finals, 2))
            return outs
    raise RuntimeError("no suitable replicate in the first 100")


# ------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------
EV_GREEN, ICE_GREY = "#1a9850", "#d0d0d0"


def make_drawer(G):
    pos = nx.spring_layout(G, seed=BASE_SEED, k=0.35, iterations=200)
    nodes = sorted(G.nodes())
    xy = np.array([pos[n] for n in nodes])
    sizes = 8 + 3.5 * np.array([G.degree(n) for n in nodes])     # hubs drawn bigger
    edges = np.array([[pos[u], pos[v]] for u, v in G.edges()])

    def draw(ax, S_t, title):
        ax.add_collection(LineCollection(edges, colors="#bdbdbd", linewidths=0.3, alpha=0.5, zorder=1))
        ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=np.where(S_t == 1, EV_GREEN, ICE_GREY),
                   edgecolors="white", linewidths=0.4, zorder=2)
        ax.set_title(title, fontsize=13)
        ax.set_axis_off()
        ax.set_aspect("equal")

    return draw


def filmstrip(outs, draw, times=(0, 1, 3, 40), path="presentation_filmstrip.png"):
    when = {0: "Start", 1: "After 1 step"}
    fig, axes = plt.subplots(3, len(times), figsize=(13.33, 9.4))
    for row, ((name, _), (_, out)) in enumerate(zip(SCENARIOS, outs)):
        for col, t in enumerate(times):
            ax = axes[row, col]
            draw(ax, out["S"][t], "")
            if row == 0:
                ax.set_title(when.get(t, f"After {t} steps"), fontsize=17, fontweight="bold", pad=14)
            ax.text(0.5, -0.04, f"EVs {out['X'][t]:.0%}  ·  chargers {out['I'][t]:.0%}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=13)
        axes[row, 0].text(-0.13, 0.5, name.replace(" boost", "\nboost").replace("Temporary ", "Temporary\n"),
                          transform=axes[row, 0].transAxes, rotation=90, va="center", ha="center",
                          fontsize=16, fontweight="bold")
    fig.legend([Line2D([], [], marker="o", ls="", color=EV_GREEN, ms=13),
                Line2D([], [], marker="o", ls="", color=ICE_GREY, ms=13)],
               ["drives an EV", "drives a petrol car"], loc="lower center", ncol=2, frameon=False, fontsize=15)
    fig.text(0.5, 0.995, "One example town of 200 drivers  (bigger dot = more contacts)",
             ha="center", va="top", fontsize=12, color="#666666")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.08, wspace=0.04, hspace=0.22)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def animation(outs, draw, n_steps=25, path="presentation_animation.gif"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))

    def frame(t):
        for ax, (name, _), (_, out) in zip(axes, SCENARIOS, outs):
            ax.clear()
            draw(ax, out["S"][t], f"{name}\nstep {t}:  EVs {out['X'][t]:.0%} · chargers {out['I'][t]:.0%}")
        return []

    FuncAnimation(fig, frame, frames=n_steps + 1).save(path, writer=PillowWriter(fps=2))
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    outs = pick_example()
    draw = make_drawer(outs[0][0])
    filmstrip(outs, draw)
    animation(outs, draw)