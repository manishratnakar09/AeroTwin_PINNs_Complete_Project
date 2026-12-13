# AeroTwin — Project Report Draft

## Abstract
AeroTwin is a proposed Physics-Informed Neural Network demonstrator for steady 2D incompressible flow through a channel containing a circular obstacle. A feed-forward neural network approximates velocity components and pressure. Training combines governing-equation residuals with boundary-condition losses using PyTorch automatic differentiation.

**Scope disclaimer:** the assignment letter specifies the project title but not the exact physical system, dataset, geometry or equations. The cylinder-in-channel setup is a proposed scope to be approved by the assigned mentor.

## Problem statement and objectives
Data-driven models often rely on labelled simulation or experimental data. PINNs incorporate physical equations into the training objective. This project explores a neural approximation constrained by continuity, momentum and boundary conditions.

Objectives:
1. Define and understand the approved flow problem.
2. Build a network mapping (x,y) to (u,v,p).
3. Encode continuity and momentum residuals.
4. Apply inlet, outlet, wall and obstacle boundary conditions.
5. Evaluate residuals and boundary errors.
6. Visualize velocity, pressure and streamlines.
7. Document limitations and compare with reference data where available.

## Physical model
Assumptions: steady, 2D, incompressible, constant-density, constant-viscosity Newtonian fluid. Nondimensionalization uses channel height and inlet reference velocity.

Continuity: u_x + v_y = 0

x momentum: u*u_x + v*u_y = -p_x + (1/Re)*(u_xx + u_yy)

y momentum: u*v_x + v*v_y = -p_y + (1/Re)*(v_xx + v_yy)

## Methodology
1. Define domain and obstacle.
2. Sample interior collocation points outside the obstacle.
3. Sample inlet, outlet, walls and obstacle boundary.
4. Predict u, v and p.
5. Use automatic differentiation for spatial derivatives.
6. Calculate PDE residuals and boundary losses.
7. Optimize using Adam.
8. Save model checkpoint and loss history.
9. Evaluate and visualize predictions.

## Loss function
L = L_PDE + 5 L_inlet + 5 L_wall+cylinder + L_outlet-pressure

These are starter weights and should be tuned. Report the exact final settings.

## Tools
Python, PyTorch, NumPy and Matplotlib.

## Evaluation
Report training loss components, continuity RMSE, x/y momentum RMSE, inlet error, wall/obstacle no-slip error, and plots. Compare with trusted CFD or experimental reference data if provided. Record seed, hardware, epochs, collocation points and learning rate.

## Limitations
This is an educational baseline, not validated aircraft-design or safety-critical CFD software. A steady model may not represent unsteady vortex shedding. PINNs can be sensitive to sampling and loss weights. A plausible contour is not proof of physical accuracy.

## Results
Fill this section only after training. Insert actual metrics, plots, run configuration, observations and reference comparison. No results are pre-filled or invented.

## Future work
Implement mentor-approved geometry and equations, integrate reference data, compare with a conventional CFD solver, explore Reynolds-number sweeps and adaptive collocation, and build an interactive inference dashboard.
