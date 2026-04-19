"""
optimal_guidance.py  –  Subtask 4: Nonlinear Optimal Predictor-Corrector Guidance
===================================================================================
Formulates re-entry guidance as a nonlinear optimal control problem.

Objective (minimise):
    J = w1 * ||terminal_error||²       (landing accuracy)
      + w2 * integral(q_dot dt)        (integrated heat load)
      + w3 * integral(sigma_dot² dt)   (control effort)

Subject to:
    • Nonlinear 3DOF ECEF dynamics with rotating Earth
    • Wind disturbances (from EKF augmented state)
    • Path constraints:
        - Heat rate        q_dot ≤ 500  W/cm²
        - Dynamic pressure q    ≤ 60   kPa
        - g-load           n    ≤ 8    g
        - Bank angle       |σ|  ≤ 70°
        - Bank angle rate  |σ̇|  ≤ 20°/s

Algorithm: Receding-horizon predictor-corrector
    PREDICT  : integrate trajectory forward from current EKF state
    EVALUATE : compute cost J from predicted trajectory
    CORRECT  : gradient-descent update of piecewise-constant σ profile
    SATURATE : project onto constraint set after each update

Author : Ayush
Task   : NGC Engineer Fitment Evaluation – Subtask 4
"""

import numpy as np
from scipy.integrate import solve_ivp
from constant import R_E, S, C_D, C_L, m, rho0, H, mu, J2, omega_E

# ─────────────────────────────────────────────────────────────────────────────
# PATH CONSTRAINT LIMITS
# ─────────────────────────────────────────────────────────────────────────────
Q_HEAT_MAX    = 500.0           # W/cm²
Q_DYN_MAX     = 60e3            # Pa
N_LOAD_MAX    = 8.0             # g
SIGMA_MAX     = np.radians(70.) # rad
SIGMA_DOT_MAX = np.radians(20.) # rad/s

# Chapman stagnation heat rate:  q_dot = K_Q * sqrt(rho) * V^3   [W/cm²]
K_Q = 1.9027e-8

# Cost weights
W_TERMINAL = 1.0
W_HEAT     = 5e-6
W_EFFORT   = 1e-3

# Predictor-corrector parameters
N_SEG      = 15      # bank angle segments in prediction horizon
MAX_ITER   = 20      # corrector iterations per guidance update
STEP_SIZE  = 0.05    # gradient step size
CONV_TOL   = 1e-5    # cost convergence tolerance

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def density(r, k_rho=1.0):
    h = max(r - R_E, 0.)
    return k_rho * rho0 * np.exp(-h / H)

def gravity(r, phi):
    return (mu/r**2)*(1. - 1.5*J2*(R_E/r)**2*(3*np.sin(phi)**2 - 1.))

def heat_rate(r, V, k_rho=1.0):
    """Chapman stagnation heat rate [W/cm²]."""
    return K_Q * np.sqrt(max(density(r, k_rho), 0.)) * V**3

def dynamic_pressure(r, V, k_rho=1.0, w_wind=0.0):
    return 0.5 * density(r, k_rho) * (V - w_wind)**2

def g_load_val(r, V, gamma, phi, sigma, k_beta=1., k_rho=1., w_wind=0.):
    """Aerodynamic load factor [g]."""
    rho = density(r, k_rho)
    q   = 0.5 * rho * (V - w_wind)**2
    L   = q * S * (C_L / k_beta) / m
    D   = q * S * (C_D / k_beta) / m
    return np.sqrt(L**2 + D**2) / 9.80665

# ─────────────────────────────────────────────────────────────────────────────
# 3DOF DYNAMICS
# ─────────────────────────────────────────────────────────────────────────────
def dynamics_aug(t, x, sigma, k_beta=1., k_rho=1., w_wind=0.):
    r,phi,lam,V,gamma,psi = x
    sg=np.sin(gamma); cg=np.cos(gamma)
    sphi=np.sin(phi);  cphi=np.cos(phi)
    spsi=np.sin(psi);  cpsi=np.cos(psi)
    sS=np.sin(sigma);  cS=np.cos(sigma)
    cg_s = cg if abs(cg)>1e-9 else 1e-9

    rho = density(r, k_rho)
    q   = 0.5 * rho * (V - w_wind)**2
    D   = q * S * (C_D/k_beta) / m
    L   = q * S * (C_L/k_beta) / m
    g   = gravity(r, phi)

    return np.array([
        V*sg,
        V*cg*cpsi/r,
        V*cg*spsi/(r*cphi),
        -D - g*sg + omega_E**2*r*cphi*(sg*cphi - cg*sphi*cpsi),
        (L*cS)/V + (V/r - g/V)*cg + 2*omega_E*cphi*spsi
          + (omega_E**2*r/V)*cphi*(cg*cphi + sg*sphi*cpsi),
        (L*sS)/(V*cg_s) + (V/r)*cg_s*spsi*np.tan(phi)
          - 2*omega_E*(sphi - cphi*cpsi*np.tan(gamma))
          + (omega_E**2*r/(V*cg_s))*sphi*cphi*spsi
    ])

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTOR: Integrate forward with piecewise-constant sigma profile
# ─────────────────────────────────────────────────────────────────────────────
def predict(x0, sigma_profile, t_go, k_beta=1., k_rho=1., w_wind=0.):
    """
    Integrate trajectory from x0 over t_go seconds using
    piecewise-constant bank angle profile sigma_profile (N_SEG values).

    Returns
    -------
    x_final   : ndarray(6)   – final state
    J_heat    : float        – integrated heat load cost
    J_effort  : float        – control effort cost
    """
    seg_dt = t_go / N_SEG
    x      = x0[:6].copy()
    J_heat = 0.
    J_effort = 0.
    sigma_prev = sigma_profile[0]

    def hit(t, x): return x[0] - R_E
    hit.terminal=True; hit.direction=-1

    for i, sigma in enumerate(sigma_profile):
        if x[0] <= R_E: break
        sigma_c = np.clip(sigma, -SIGMA_MAX, SIGMA_MAX)

        sol = solve_ivp(
            lambda t,xv: dynamics_aug(t, xv, sigma_c, k_beta, k_rho, w_wind),
            (0., seg_dt), x,
            method='RK45', rtol=1e-5, atol=[10.,1e-7,1e-7,1.,1e-5,1e-5],
            max_step=5., events=hit, dense_output=False
        )

        # Accumulate heat load and constraint penalties
        for k in range(sol.y.shape[1]):
            rk=sol.y[0,k]; Vk=sol.y[3,k]
            dt_k = (sol.t[k]-sol.t[k-1]) if k>0 else sol.t[0]
            qd   = heat_rate(rk, Vk, k_rho)
            qD   = dynamic_pressure(rk, Vk, k_rho, w_wind)
            J_heat += qd * dt_k
            # Soft constraint penalties
            if qD  > Q_DYN_MAX:  J_heat += 50.*(qD/Q_DYN_MAX - 1.)**2
            if qd  > Q_HEAT_MAX: J_heat += 50.*(qd/Q_HEAT_MAX - 1.)**2

        # Bank rate penalty
        dsig = sigma_c - sigma_prev
        J_effort += (dsig / max(seg_dt, 0.1))**2 * seg_dt
        sigma_prev = sigma_c

        x = sol.y[:, -1]
        if sol.t_events[0].size > 0 or x[0] <= R_E:
            break

    return x, J_heat, J_effort

# ─────────────────────────────────────────────────────────────────────────────
# COST FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def cost_fn(x0, sigma_profile, t_go, phi_tgt, lam_tgt,
            k_beta=1., k_rho=1., w_wind=0.):
    x_f, J_heat, J_effort = predict(x0, sigma_profile, t_go,
                                     k_beta, k_rho, w_wind)
    # Great-circle terminal error
    dphi = x_f[1] - phi_tgt
    dlam = x_f[2] - lam_tgt
    a    = np.sin(dphi/2)**2 + np.cos(x_f[1])*np.cos(phi_tgt)*np.sin(dlam/2)**2
    d    = 2 * R_E * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    J    = W_TERMINAL*(d/1e4)**2 + W_HEAT*J_heat + W_EFFORT*J_effort
    return J, d

# ─────────────────────────────────────────────────────────────────────────────
# CORRECTOR: Gradient descent
# ─────────────────────────────────────────────────────────────────────────────
def correct(x0, sigma_profile, t_go, phi_tgt, lam_tgt,
            k_beta=1., k_rho=1., w_wind=0.):
    sigma  = sigma_profile.copy()
    J0, _  = cost_fn(x0, sigma, t_go, phi_tgt, lam_tgt, k_beta, k_rho, w_wind)
    seg_dt = t_go / N_SEG
    eps    = np.radians(2.0)

    for _ in range(MAX_ITER):
        grad = np.zeros(N_SEG)
        for i in range(N_SEG):
            sp = sigma.copy(); sp[i] += eps
            sm = sigma.copy(); sm[i] -= eps
            Jp,_ = cost_fn(x0,sp,t_go,phi_tgt,lam_tgt,k_beta,k_rho,w_wind)
            Jm,_ = cost_fn(x0,sm,t_go,phi_tgt,lam_tgt,k_beta,k_rho,w_wind)
            grad[i] = (Jp - Jm)/(2*eps)

        sigma_new = np.clip(sigma - STEP_SIZE*grad, -SIGMA_MAX, SIGMA_MAX)

        # Bank rate constraint
        max_ds = SIGMA_DOT_MAX * seg_dt
        for i in range(1, N_SEG):
            ds = sigma_new[i] - sigma_new[i-1]
            if abs(ds) > max_ds:
                sigma_new[i] = sigma_new[i-1] + np.sign(ds)*max_ds

        J_new, _ = cost_fn(x0, sigma_new, t_go, phi_tgt, lam_tgt,
                           k_beta, k_rho, w_wind)

        if J_new < J0:
            sigma = sigma_new
            if abs(J0 - J_new) < CONV_TOL: break
            J0 = J_new

    return sigma

# ─────────────────────────────────────────────────────────────────────────────
# OPTIMAL GUIDANCE CLASS
# ─────────────────────────────────────────────────────────────────────────────
class OptimalGuidance:
    """
    Receding-horizon predictor-corrector guidance law.

    At each call:
      1. Estimate time-to-go from current state
      2. Re-optimise sigma profile every update_interval seconds
      3. Return interpolated sigma from current profile index
    """
    def __init__(self, phi_target, lam_target, update_interval=15.):
        self.phi_tgt    = phi_target
        self.lam_tgt    = lam_target
        self.upd_int    = update_interval
        self.sigma_prof = np.zeros(N_SEG)
        self.last_upd   = -9999.

    def _tgo(self, x):
        alt = max(x[0] - R_E, 1e3)
        V   = max(x[3], 50.)
        gam = x[4]
        sg  = abs(np.sin(gam))
        return max(alt / max(V * max(sg, 0.05), 1.), 15.)

    def get_sigma(self, x_est, t):
        k_beta = np.clip(float(x_est[6]) if len(x_est)>6 else 1., 0.5, 2.)
        k_rho  = np.clip(float(x_est[7]) if len(x_est)>7 else 1., 0.5, 2.)
        w_wind = np.clip(float(x_est[8]) if len(x_est)>8 else 0., -80., 80.)
        t_go   = self._tgo(x_est)

        if t - self.last_upd >= self.upd_int:
            self.sigma_prof = correct(
                x_est, self.sigma_prof, t_go,
                self.phi_tgt, self.lam_tgt, k_beta, k_rho, w_wind
            )
            self.last_upd = t

        seg_dt = max(t_go / N_SEG, 0.1)
        idx    = min(int((t - self.last_upd) / seg_dt), N_SEG-1)
        return float(np.clip(self.sigma_prof[idx], -SIGMA_MAX, SIGMA_MAX))
