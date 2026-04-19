# ─────────────────────────────────────────────────────────────────────────────
#  simulate_ekf.py  –  Subtask 2: EKF-Coupled Re-entry Simulation
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from constant import R_E, S, C_D, C_L, m, rho0, H, mu, J2, omega_E
from ekf import (ReentryEKF,
                 build_noise_matrices, build_initial_covariance)
from dynamics import density, gravity
from guidance import guidance_law
import time


start_time = time.time()
#  Reproducibility
np.random.seed(42)

def true_dynamics(t, x, sigma):
    """6-state truth model — same as Subtask 1 dynamics."""
    r, phi, lam, V, gamma, psi = x
    sg = np.sin(gamma); cg = np.cos(gamma)
    sphi = np.sin(phi); cphi = np.cos(phi)
    spsi = np.sin(psi); cpsi = np.cos(psi)
    sS   = np.sin(sigma); cS  = np.cos(sigma)

    cg_safe = cg if abs(cg) > 1e-9 else 1e-9

    rho = density(r, rho0)
    q   = 0.5 * rho * V**2
    D   = q * S * C_D / m
    L   = q * S * C_L / m
    g   = gravity(r, phi)

    r_dot   = V * sg
    phi_dot = V * cg * cpsi / r
    lam_dot = V * cg * spsi / (r * cphi)
    V_dot   = (-D - g*sg
               + omega_E**2 * r * cphi * (sg*cphi - cg*sphi*cpsi))
    gamma_dot = ((L*cS)/V + (V/r - g/V)*cg
                 + 2*omega_E*cphi*spsi
                 + (omega_E**2*r/V)*cphi*(cg*cphi + sg*sphi*cpsi))
    psi_dot   = ((L*sS)/(V*cg_safe)
                 + (V/r)*cg_safe*spsi*np.tan(phi)
                 - 2*omega_E*(sphi - cphi*cpsi*np.tan(gamma))
                 + (omega_E**2*r/(V*cg_safe))*sphi*cphi*spsi)

    return np.array([r_dot, phi_dot, lam_dot, V_dot, gamma_dot, psi_dot])

# INITIAL CONDITIONS
r0     = R_E + 120e3
phi0   = np.radians(0.0)
lam0   = np.radians(0.0)
V0     = 7500.0
gamma0 = np.radians(-8.0)
psi0   = np.radians(45.0)

x0_true = np.array([r0, phi0, lam0, V0, gamma0, psi0])

# EKF initial estimate: add small bias to simulate imperfect knowledge
x0_est = np.array([
    r0     + 50.0,                  # +50 m altitude error
    phi0   + np.radians(0.02),      # +0.02 deg lat error
    lam0   + np.radians(0.02),      # +0.02 deg lon error
    V0     + 3.0,                   # +3 m/s speed error
    gamma0 + np.radians(0.05),      # +0.05 deg FPA error
    psi0   + np.radians(0.1),       # +0.1 deg heading error
    1.0,                            # k_beta = 1.0 (no initial knowledge of error)
    1.0,                            # k_rho  = 1.0
    0.0                             # w_wind = 0.0 m/s
])

beta = m / (C_D * S)
print(f"beta = {beta:.1f} kg/m²   C_L/C_D = {C_L/C_D:.3f}")


# NOISE MATRICES
Q, R_meas = build_noise_matrices()
P0        = build_initial_covariance()

# Measurement noise std devs (for simulation)
meas_std = np.sqrt(np.diag(R_meas))   # [sigma_r, sigma_phi, sigma_lam, sigma_V]


# SIMULATION LOOP
dt_ekf   = 1.0       # EKF predict-update cycle: 1 Hz (GPS rate)
t_max    = 4000.0
t_span   = (0.0, t_max)

# Storage
t_hist       = []
x_true_hist  = []   # 6-state truth
x_est_hist   = []   # 9-state EKF estimate
P_diag_hist  = []   # diagonal of P (variances)
sigma_hist   = []   # bank angle history
innov_hist   = []   # measurement innovations

# Initialise EKF
ekf = ReentryEKF(x0_est, P0, Q, R_meas)

x_true = x0_true.copy()
t_curr = 0.0

# Ground impact event
def ground_event(t, x): return x[0] - R_E
ground_event.terminal  = True
ground_event.direction = -1

print("Running EKF simulation...")
step = 0

while t_curr < t_max:

    #  1. Guidance on ESTIMATED state 
    sigma = guidance_law(ekf.x)

    #  2. Propagate TRUE dynamics over [t_curr, t_curr + dt_ekf] 
    sol = solve_ivp(
        lambda t, x: true_dynamics(t, x, sigma),
        (t_curr, t_curr + dt_ekf),
        x_true,
        method='RK45',
        rtol=1e-8, atol=[1.0, 1e-8, 1e-8, 0.01, 1e-7, 1e-7],
        max_step=0.5,
        events=ground_event
    )

    x_true = sol.y[:, -1]
    t_next = sol.t[-1]

    #  3. EKF Prediction step 
    ekf.predict(t_next - t_curr, sigma)

    #  4. Simulate noisy GPS/IMU measurement from TRUE state 
    z_true = np.array([x_true[0], x_true[1], x_true[2], x_true[3]])
    noise  = np.random.randn(4) * meas_std
    z_meas = z_true + noise

    #  5. EKF Update step
    x_est_before = ekf.x.copy()
    ekf.update(z_meas)

    # 6. Store history 
    t_hist.append(t_next)
    x_true_hist.append(x_true.copy())
    x_est_hist.append(ekf.x.copy())
    P_diag_hist.append(np.diag(ekf.P).copy())
    sigma_hist.append(np.degrees(sigma))
    innov_hist.append(z_meas - x_est_before[:4])

    t_curr = t_next
    step  += 1

    #  Terminal check 
    if sol.t_events[0].size > 0 or x_true[0] <= R_E:
        print(f"Ground impact at t = {t_curr:.1f} s")
        break

    if step % 50 == 0:
        alt_km = (x_true[0] - R_E) / 1e3
        print(f"  t={t_curr:6.1f}s  alt={alt_km:6.1f}km  "
              f"V={x_true[3]:.0f}m/s  "
              f"k_beta={ekf.x[6]:.4f}  k_rho={ekf.x[7]:.4f}  "
              f"w_wind={ekf.x[8]:.2f}m/s")

#  Convert to arrays 
t_arr    = np.array(t_hist)
xt       = np.array(x_true_hist)    # (N, 6)
xe       = np.array(x_est_hist)     # (N, 9)
P_arr    = np.array(P_diag_hist)    # (N, 9)
sig_arr  = np.array(sigma_hist)
inn_arr  = np.array(innov_hist)

alt_true = (xt[:, 0] - R_E) / 1e3
alt_est  = (xe[:, 0] - R_E) / 1e3
sig_P    = np.sqrt(P_arr)           # 1-sigma bounds

#  Terminal state summary 
print("\n" + "="*60)
print("  TERMINAL STATE COMPARISON")
print("="*60)
labels = ['r (m)', 'phi (rad)', 'lam (rad)', 'V (m/s)', 'gamma (deg)', 'psi (deg)']
for i, lab in enumerate(labels):
    val_true = xt[-1, i]
    val_est  = xe[-1, i]
    if i in [4, 5]:
        val_true = np.degrees(val_true)
        val_est  = np.degrees(val_est)
    err = val_true - val_est
    print(f"  {lab:<15}  truth={val_true:>12.4f}  est={val_est:>12.4f}  err={err:>10.4f}")
print(f"\n  EKF k_beta estimate  : {xe[-1,6]:.4f}  (truth=1.000)")
print(f"  EKF k_rho  estimate  : {xe[-1,7]:.4f}  (truth=1.000)")
print(f"  EKF w_wind estimate  : {xe[-1,8]:.3f} m/s  (truth=0.000)")
print("="*60)


# FIGURE 1 — Trajectory & Navigation

fig1, axes1 = plt.subplots(2, 3, figsize=(17, 9))
fig1.suptitle(
    f"Subtask 2 — Figure 1: Trajectory & Navigation  |  "
    f"β={beta:.0f} kg/m², γ₀=−8°, GPS@1Hz",
    fontsize=13, fontweight='bold'
)

#  Panel 1: Altitude
ax = axes1[0, 0]
ax.plot(t_arr, alt_true, 'steelblue', lw=1.8, label='Truth')
ax.plot(t_arr, alt_est,  'r--', lw=1.2, label='EKF Estimate')
ax.fill_between(t_arr,
                alt_est - 3*sig_P[:, 0]/1e3,
                alt_est + 3*sig_P[:, 0]/1e3,
                alpha=0.2, color='red', label='3σ bound')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Altitude (km)")
ax.set_title("Altitude: Truth vs EKF Estimate")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 2: Velocity 
ax = axes1[0, 1]
ax.plot(t_arr, xt[:, 3]/1e3, 'darkorange', lw=1.8, label='Truth')
ax.plot(t_arr, xe[:, 3]/1e3, 'r--', lw=1.2, label='EKF Estimate')
ax.fill_between(t_arr,
                (xe[:, 3] - 3*sig_P[:, 3])/1e3,
                (xe[:, 3] + 3*sig_P[:, 3])/1e3,
                alpha=0.2, color='red', label='3σ bound')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Speed (km/s)")
ax.set_title("Velocity: Truth vs EKF Estimate")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

#  Panel 3: Flight-path angle 
ax = axes1[0, 2]
ax.plot(t_arr, np.degrees(xt[:, 4]), 'mediumseagreen', lw=1.8, label='Truth')
ax.plot(t_arr, np.degrees(xe[:, 4]), 'r--', lw=1.2, label='EKF Estimate')
ax.fill_between(t_arr,
                np.degrees(xe[:, 4] - 3*sig_P[:, 4]),
                np.degrees(xe[:, 4] + 3*sig_P[:, 4]),
                alpha=0.2, color='red', label='3σ bound')
ax.set_xlabel("Time (s)"); ax.set_ylabel("γ (°)")
ax.set_title("Flight-path Angle: Truth vs EKF")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

#  Panel 4: Radial position error 
ax = axes1[1, 0]
r_err = (xt[:, 0] - xe[:, 0])
ax.plot(t_arr, r_err, 'steelblue', lw=1.4, label='r error (m)')
ax.fill_between(t_arr, -3*sig_P[:, 0], 3*sig_P[:, 0],
                alpha=0.25, color='steelblue', label='3σ bound')
ax.axhline(0, color='k', lw=0.6, ls='--')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Error (m)")
ax.set_title("Radial Position Estimation Error")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 5: Velocity error 
ax = axes1[1, 1]
V_err = xt[:, 3] - xe[:, 3]
ax.plot(t_arr, V_err, 'darkorange', lw=1.4, label='V error (m/s)')
ax.fill_between(t_arr, -3*sig_P[:, 3], 3*sig_P[:, 3],
                alpha=0.25, color='darkorange', label='3σ bound')
ax.axhline(0, color='k', lw=0.6, ls='--')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Error (m/s)")
ax.set_title("Velocity Estimation Error")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

#  Panel 6: Bank angle 
ax = axes1[1, 2]
ax.plot(t_arr, sig_arr, 'navy', lw=1.4)
ax.axhline( 70, color='red', ls='--', lw=0.8, label='±70° limit')
ax.axhline(-70, color='red', ls='--', lw=0.8)
ax.axhline(  0, color='gray', ls='-', lw=0.5)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Bank angle σ (°)")
ax.set_title("Commanded Bank Angle (from EKF state)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig1.tight_layout()
fig1.savefig("results/reentry_ekf_nav.png", dpi=150, bbox_inches='tight')
print("Figure 1 saved → reentry_ekf_nav.png")


# FIGURE 2 — EKF Augmented State Estimation

fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9))
fig2.suptitle(
    f"Subtask 2 — Figure 2: EKF Augmented State Estimation  |  "
    f"β={beta:.0f} kg/m², γ₀=−8°, GPS@1Hz",
    fontsize=13, fontweight='bold'
)

#  Panel 1: k_beta 
ax = axes2[0, 0]
ax.plot(t_arr, xe[:, 6], 'purple', lw=1.8, label='EKF k_beta')
ax.fill_between(t_arr,
                xe[:, 6] - 3*sig_P[:, 6],
                xe[:, 6] + 3*sig_P[:, 6],
                alpha=0.25, color='purple', label='3σ bound')
ax.axhline(1.0, color='k', lw=1.2, ls='--', label='True k_beta = 1.0')
ax.set_xlabel("Time (s)"); ax.set_ylabel("k_beta (–)")
ax.set_title("Ballistic Coefficient Scale Factor")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

#  Panel 2: k_rho 
ax = axes2[0, 1]
ax.plot(t_arr, xe[:, 7], 'firebrick', lw=1.8, label='EKF k_rho')
ax.fill_between(t_arr,
                xe[:, 7] - 3*sig_P[:, 7],
                xe[:, 7] + 3*sig_P[:, 7],
                alpha=0.25, color='firebrick', label='3σ bound')
ax.axhline(1.0, color='k', lw=1.2, ls='--', label='True k_rho = 1.0')
ax.set_xlabel("Time (s)"); ax.set_ylabel("k_rho (–)")
ax.set_title("Atmospheric Density Bias Factor")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

#  Panel 3: Wind 
ax = axes2[1, 0]
ax.plot(t_arr, xe[:, 8], 'teal', lw=1.8, label='EKF w_wind')
ax.fill_between(t_arr,
                xe[:, 8] - 3*sig_P[:, 8],
                xe[:, 8] + 3*sig_P[:, 8],
                alpha=0.25, color='teal', label='3σ bound')
ax.axhline(0.0, color='k', lw=1.2, ls='--', label='True wind = 0 m/s')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Wind (m/s)")
ax.set_title("Along-track Wind Estimate")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 4: Covariance evolution 
ax = axes2[1, 1]
ax.semilogy(t_arr, sig_P[:, 0],     label='σ_r (m)',    color='steelblue')
ax.semilogy(t_arr, sig_P[:, 3],     label='σ_V (m/s)',  color='darkorange')
ax.semilogy(t_arr, sig_P[:, 4]*180/np.pi, label='σ_γ (°)', color='mediumseagreen')
ax.semilogy(t_arr, sig_P[:, 6]*1e3, label='σ_kβ ×1e3', color='purple')
ax.semilogy(t_arr, sig_P[:, 7]*1e3, label='σ_kρ ×1e3', color='firebrick')
ax.semilogy(t_arr, sig_P[:, 8],     label='σ_w (m/s)',  color='teal')
ax.set_xlabel("Time (s)"); ax.set_ylabel("1σ (log scale)")
ax.set_title("EKF Covariance Evolution (All States)")
ax.legend(fontsize=7); ax.grid(alpha=0.3, which='both')

fig2.tight_layout()
fig2.savefig("results/reentry_ekf_augmented.png", dpi=150, bbox_inches='tight')
print("Figure 2 saved → reentry_ekf_augmented.png")

plt.show(block=False)
plt.pause(30)   # show for 2 seconds
plt.close('all')

stop_time = time.time()

print(f"\nExecution Time to complete subtask 2: {stop_time - start_time:.2f} seconds")