# AeroTwin — Physics-Informed Neural Networks (PINNs)

Proposed internship demonstrator for the Infotact Solutions assignment.

**Important:** The assignment letter names AeroTwin but does not specify the exact physical system, geometry, dataset, equations, or acceptance metrics. This starter implementation proposes steady 2D incompressible flow through a channel containing a circular obstacle. Confirm this scope with your mentor before treating it as the official company problem.

## Features
- PyTorch neural network maps coordinates (x,y) to velocity (u,v) and pressure (p).
- Automatic differentiation computes continuity and momentum residuals.
- Training combines PDE residuals with inlet, outlet, wall and obstacle boundary losses.
- Evaluation and plotting scripts produce metrics and flow visualizations.

## Equations
Continuity: u_x + v_y = 0

x momentum: u*u_x + v*u_y = -p_x + (1/Re)*(u_xx + u_yy)

y momentum: u*v_x + v*v_y = -p_y + (1/Re)*(v_xx + v_yy)

Assumptions: steady, 2D, incompressible, constant-density and constant-viscosity Newtonian flow, nondimensionalized by channel height and inlet centreline speed.

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --epochs 300 --n-collocation 2000
python src/evaluate.py
python src/visualize.py
```

Use a short run first to test your environment. PINN training can be computationally expensive.

## Structure
- src/config.py — domain and starter parameters
- src/model.py — neural network and PDE residuals
- src/train.py — collocation sampling and training
- src/evaluate.py — residual metrics
- src/visualize.py — velocity, pressure and streamline plots
- docs/PROJECT_REPORT.md — report draft
- docs/PROJECT_PLAN.md — one-month schedule
- docs/MENTOR_CHECKLIST.md — questions to confirm

No performance scores are fabricated. Train the model and use the actual outputs in your final report. This is an educational prototype, not validated aircraft-design software.
