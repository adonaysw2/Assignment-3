# Assignment 3 — EV adoption as a Stag Hunt on networks

Model-Based Decision Making (UvA, 2026) · Group: *[names / student numbers]*

Agent-based model of electric-vehicle (EV) adoption as a coordination game (Stag Hunt) on a social network, with charging infrastructure that follows adoption. The notebook studies:

1. **Part 1** — the tipping landscape: which combinations of initial adoption X₀ and initial infrastructure I₀ lead to full adoption (complete graph).
2. **Part 2** — how network structure changes tipping: Erdős–Rényi vs Barabási–Albert at the same operating point.
3. **Part 3** — policy design: a temporary subsidy and a one-off capital shock to infrastructure, evaluated by dose–response and cost on the BA network.

## Repository contents

| File | What it is |
| --- | --- |
| `assignment3_ev_stag_hunt.ipynb` | Main notebook: model, all experiments (Parts 1–3) and report figures |
| `requirements.txt` | Python packages needed to run everything |
| `presentation_mesa.py` *(optional)* | Mesa version of the Part 3 model; network filmstrip + GIF used in the presentation |
| `presentation_timeseries.py`, `presentation_doseresponse.py` *(optional)* | Slide versions of the Part 3 results |

*(Remove the optional rows for files your group does not include.)*

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook assignment3_ev_stag_hunt.ipynb
```

Run the notebook top to bottom (**Kernel → Restart & Run All**). Cells depend on earlier cells, so do not run them out of order. Figures are saved to the working directory.

Presentation visuals (optional): `python presentation_mesa.py` (requires `mesa<3`).

### requirements.txt

```
numpy
pandas
matplotlib
networkx
scipy
jupyter
mesa<3        # only for presentation_mesa.py
```

Tested with Python 3.13, numpy 2.5, pandas 3.0, matplotlib 3.11, networkx 3.7, scipy 1.18.

## Model

- **Agents:** N = 200 drivers on a network; each uses EV (C) or ICE (D).
- **Payoffs:** EV driver i earns x_i · a(I), with x_i the share of EV neighbours and a(I) = a₀ + Δa₀(t) + β_I · I; ICE earns b.
- **Update rule:** synchronous imitate-the-best — each agent adopts the strategy with the highest payoff among itself and its neighbours (ties: keep own strategy if it is among the best, otherwise copy the lowest-index best neighbour).
- **Infrastructure:** I(t+1) = I(t) + g_I · (X(t) − I(t)), clipped to [0, 1], where X(t) is the EV share.
- **Policies (Part 3):** subsidy Δa₀ added to the EV payoff during a time window; capital shock ΔI added to I once at time t_shock.

| Parameter | Value |
| --- | --- |
| N (agents) | 200 |
| T (steps per run) | 150 |
| a₀, b | 1.0, 1.0 |
| β_I (infrastructure sensitivity) | 2.5 |
| g_I (infrastructure adjustment rate) | 0.1 |
| ER network | G(N, p = 0.03), redrawn until no isolated nodes |
| BA network | m = 3 |

## Experiments and outputs

| Part | Setup | Output |
| --- | --- | --- |
| 1 | Complete graph, 15 × 15 grid of (X₀, I₀), 3 seeds per cell | `figure1_heatmap.png` |
| 2 | ER vs BA at (X₀, I₀) = (0.38, 0.25), 200 runs each; Welch t-test on final adoption | `figure2_networks.pdf`, `figureS1_scan.png` (operating-point scan) |
| 3 | BA at (X₀, I₀) = (0.25, 0.25), 100 runs per setting; subsidy Δa₀ ∈ [0.1, 1.5] for t = 0–2; shock ΔI ∈ [0.05, 0.6] at t_shock | `figure3_policies.png` |

Full adoption is defined as X_T ≥ 0.95; the policy target is full adoption in at least 90 % of runs.

*Check the Part 3 row against the final values of `SUB_WINDOW` and `T_SHOCK` in the notebook before submitting.*

## Reproducibility

- All randomness comes from one base seed: `BASE_SEED = 12345` (first code cell).
- Each run gets its own generator `rng_for(part, scenario, r)` = `np.random.default_rng([BASE_SEED, part, scenario, r])`, so every experiment is reproducible on its own, independent of cell order.
- **Common random numbers (Part 3):** baseline and all policies use the same scenario key, so run r sees the same network and the same initial adopters under every policy. Differences between policies are therefore caused by the policy, not by different random draws.
- Changing `BASE_SEED` re-draws every experiment.
