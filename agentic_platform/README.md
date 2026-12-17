# Agentic design platform

This folder documents the tool interface, design-qualification rules and Balance Score (`B-Score`) ranking of the
inverse-design agent (Methods; Supplementary Notes 15, 16 and 18; Figs. 5 and 6; Supplementary Movie 7). Forward
prediction and the event-by-event replay of recorded design runs are openly accessible on the web platform at
https://design.miami-lab.org.

## Where it is used in the article

| Article item | Content |
|---|---|
| Methods, "Agentic design workflow" | Six-group tool harness (`Ask`, `Plan`, `FEA`, `ANN`, `Score`, `Select`) through which the LLM agent plans and runs device-design searches (`tool_schemas.json`) |
| Methods, "Design qualification and ranking" | Composition limits (`GLY` ≤ 40 wt.%, ≥ 2 wt.% per component present), 95 % confidence-interval qualification, component scores ($S_C$, $S_M$, $S_E$) and weighted geometric-mean Balance Score (`B-Score`), equations (4) and (5) (`bscore.py`) |
| Supplementary Note 15 | Specification of the 16 tools and four-role design selection (`Balanced`, `Most accurate`, `Most robust`, `Easiest fabrication`) |
| Supplementary Note 16; Supplementary Fig. 25 | Common-percentile mechanical lower limits (85 % $\kappa$ range retention) and verification of the 60 pF interdigitated-capacitor run |
| Supplementary Note 18; Fig. 6; Supplementary Fig. 26 | Open-access platform for forward prediction and recorded-run replay (https://design.miami-lab.org) |

## Contents

| Path | Content |
|---|---|
| `bscore.py` | Reference implementation of composition limits, capacitance tolerance probability, 95 % CI qualification, common-percentile mechanical lower limits (Supplementary Fig. 25b), component utility scores (equation 4), `B-Score` ranking (equation 5) and four-role selection within ±5 % of the target (`Balanced`, `Most accurate`, `Most robust`, `Easiest fabrication`) |
| `tool_schemas.json` | Structured specification of the 16 agent tools across the six tool groups (`Ask`, `Plan`, `FEA`, `ANN`, `Score`, `Select`) of Supplementary Note 15 |
| `tests/test_bscore.py` | Unit tests verifying equations (4) and (5), 95 % CI qualification, role selection and the 16-tool schema manifest |
| `requirements.txt` | Python dependencies (`numpy`, `scipy`, `pandas`, `pytest`) |

## System requirements

- Python ≥ 3.10 with `numpy`, `scipy`, `pandas` and `pytest`.
- Neither COMSOL Multiphysics nor an LLM API key is needed to run `bscore.py` or its test suite.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Demo

```bash
python -m pytest tests -q -p no:cacheprovider
python bscore.py --demo
```

Expected output: `3 passed` from `pytest`, followed by a table of qualified candidate designs with their tolerance
probabilities $P_{\text{in}}$, component scores ($S_C$, $S_M$, $S_E$), `B-Score` values and the four selected role
designs (`Balanced`, `Most accurate`, `Most robust`, `Easiest fabrication`).

## Instructions for use

Import `bscore` in Python to compute mechanical lower limits (`balanced_mechanical_limits`), qualify and score
layout–thickness–formulation tables (`qualify_and_score`), and select the four role cards (`select_role_cards`).

## Open-access web platform and peer-review live access

The web platform is hosted at https://design.miami-lab.org and provides two modes of access:

1. **Open access without sign-in (forward prediction and recorded-run replay)**
   - **Forward prediction** (`https://design.miami-lab.org/prediction`): screen up to four of the 19 library components
     within user-defined mass-fraction ranges and export the predicted $\sigma_{\text{u}}$, $U_{\text{T}}$ and $\kappa$
     (ensemble mean ± 95 % CI).
   - **Interactive 60-pF design demo** (`https://design.miami-lab.org/device-design`): visitors open the recorded 60-pF
     agentic design run from the article (`39` COMSOL simulations across five rounds) directly (or under the *Replay*
     toggle when signed in) to inspect the run event by event, together with the audited report, all four selected role
     cards and interactive three-dimensional COMSOL electric-potential views, without waiting for new simulations.

2. **Live agentic device design with an access code (20-run quota reserved for peer review)**
   - Live runs dispatch three-dimensional electrostatic finite-element simulations to our licensed COMSOL Multiphysics
     server and live LLM turns, and therefore require an **access code**.
   - **How reviewers sign in**: open `https://design.miami-lab.org/access`, enter the reviewer access code provided in
     the editorial submission notes (or open the one-click reviewer link provided there), and click **Sign in**. The
     browser goes directly to `/device-design` and displays the remaining shared quota (`20 of 20 runs left` initially).
   - **Quota, queueing and runtime during peer review**: a shared pool of **20 complete live design runs** is
     pre-approved for peer review (no manual approval step or user registration is required, preserving reviewer
     anonymity). To avoid resource contention on the COMSOL server, one live run executes at a time and concurrent
     submissions are queued automatically. A typical converged run (about 30–45 simulations over 4–5 rounds) takes
     approximately **2–3 hours**; choosing automatic batch approval in the specification confirmation step allows the
     run to proceed unattended to the final audited report.
   - **Post-publication / additional access**: researchers (or reviewers if the 20-run pool is exhausted) can request an
     access code via `https://design.miami-lab.org/request-access` or from the corresponding author (`checp@umd.edu`).

## Licence

MIT; see `LICENSE` at the repository root.
