<<<<<<< HEAD
# Reentry Guidance, Estimation & Robustness Analysis  
### Navigation, Guidance & Control Engineer – Fitment Evaluation

---

## Overview

This project implements a complete simulation framework for atmospheric reentry, focusing on guidance, state estimation, and robustness analysis.

The work is structured into five subtasks covering the full Navigation–Guidance–Control (NGC) pipeline:

1. Nonlinear reentry dynamics and baseline guidance  
2. State estimation using Extended Kalman Filter (EKF)  
3. Covariance vs guidance coupling analysis  
4. Optimal predictor–corrector guidance  
5. Monte Carlo robustness evaluation  

Each subtask is implemented as a separate simulation module while sharing common dynamics, estimation, and guidance components.

---

## Task Mapping

.
├── main.py                     # Entry point to run simulations
├── constant.py                 # Physical & vehicle parameters
├── dynamics.py                 # Reentry dynamics model
├── guidance.py                 # Proportional guidance law
├── ekf.py                      # Extended Kalman Filter
├── optimal_guidance.py         # Predictor–corrector guidance

├── simulate.py                 # Task 1: Baseline simulation
├── simulate_ekf.py             # Task 2: EKF-based simulation
├── analysis_covariance.py      # Task 3: Covariance analysis
├── simulate_optimal.py         # Task 4: Optimal guidance
├── monte_carlo.py              # Task 5: Monte Carlo analysis

├── results/                    # Output figures
└── README.md

---

## Requirements

- Python 3.8+
- NumPy  
- SciPy  
- Matplotlib  

Install dependencies:

---

## How to run the CODE  

```bash
pip install numpy scipy matplotlib
python main.py --task 1
python main.py --task 2
python main.py --task 3
python main.py --task 4
python main.py --task 5

python main.py --all
```
---
=======
# Rocket-GNC
GNC algorithm for Re-entry Vehicle
>>>>>>> 55f59c083db373d93e800c93b267f0d436c89403
