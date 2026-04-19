"""
simulate_optimal.py  -  Subtask 4: Optimal Guidance Simulation
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from constant import R_E, S, C_D, C_L, m, rho0, H, mu, J2, omega_E
from ekf import ReentryEKF, build_noise_matrices, build_initial_covariance
from guidance import guidance_law as prop_guidance
from optimal_guidance import (OptimalGuidance, dynamics_aug,
                               heat_rate, dynamic_pressure, g_load_val,
                               Q_HEAT_MAX, Q_DYN_MAX, N_LOAD_MAX)
import time

start_time = time.time()

np.random.seed(42)

# INITIAL CONDITIONS
r0=R_E+120e3; phi0=0.; lam0=0.; V0=7500.
gamma0=np.radians(-8.); psi0=np.radians(45.)
x0_true = np.array([r0,phi0,lam0,V0,gamma0,psi0])
x0_est  = np.array([r0+50.,phi0+np.radians(.02),lam0+np.radians(.02),
                    V0+3.,gamma0+np.radians(.05),psi0+np.radians(.1),
                    1.,1.,0.])

Q_nom, R_meas = build_noise_matrices()
P0_nom        = build_initial_covariance()
meas_std      = np.sqrt(np.diag(R_meas))
beta          = m/(C_D*S)

def ground_hit(t,x): return x[0]-R_E
ground_hit.terminal=True; ground_hit.direction=-1

def gravity(r,phi):
    return (mu/r**2)*(1.-1.5*(1.08263e-3)*(R_E/r)**2*(3*np.sin(phi)**2-1.))

# SIMULATION RUNNER
def run_mode(mode, phi_target=None, lam_target=None):
    """
    mode: 'unguided' | 'proportional' | 'optimal'
    Returns dict with trajectory data.
    """
    print(f"\n  Running: {mode.upper()} ...")

    if mode == 'optimal':
        opt_guid = OptimalGuidance(phi_target, lam_target, update_interval=15.)

    ekf    = ReentryEKF(x0_est.copy(), P0_nom.copy(), Q_nom, R_meas)
    x_true = x0_true.copy()
    t_curr = 0.

    t_h=[]; xt_h=[]; xe_h=[]; sig_h=[]
    qd_h=[]; qdyn_h=[]; nload_h=[]

    while t_curr < 4000.:
        # Guidance
        if mode == 'unguided':
            sigma = 0.
        elif mode == 'proportional':
            sigma = prop_guidance(ekf.x)
        else:
            sigma = opt_guid.get_sigma(ekf.x, t_curr)

        # True dynamics
        sol = solve_ivp(
            lambda t,x: dynamics_aug(t, x, sigma),
            (t_curr, t_curr+1.), x_true,
            method='RK45', rtol=1e-7,
            atol=[1.,1e-8,1e-8,.01,1e-7,1e-7],
            max_step=0.5, events=ground_hit
        )
        x_true = sol.y[:,-1]; t_next = sol.t[-1]

        # EKF
        ekf.predict(t_next-t_curr, sigma)
        z = x_true[:4] + np.random.randn(4)*meas_std
        ekf.update(z)

        # Diagnostics
        r_=x_true[0]; V_=x_true[3]; gam_=x_true[4]; phi_=x_true[1]
        qd_h.append(heat_rate(r_, V_))
        qdyn_h.append(dynamic_pressure(r_, V_)/1e3)
        nload_h.append(g_load_val(r_,V_,gam_,phi_,sigma))

        t_h.append(t_next); xt_h.append(x_true.copy())
        xe_h.append(ekf.x.copy()); sig_h.append(np.degrees(sigma))
        t_curr=t_next

        if sol.t_events[0].size>0 or x_true[0]<=R_E: break

    t_a=np.array(t_h); xt=np.array(xt_h)
    alt=(xt[:,0]-R_E)/1e3

    # Landing metrics
    phi_imp=np.degrees(xt[-1,1]); lam_imp=np.degrees(xt[-1,2])
    gam_imp=np.degrees(xt[-1,4]); V_imp=xt[-1,3]

    if phi_target is not None:
        dphi=xt[-1,1]-phi_target; dlam=xt[-1,2]-lam_target
        a=np.sin(dphi/2)**2+np.cos(xt[-1,1])*np.cos(phi_target)*np.sin(dlam/2)**2
        land_err=2*R_E*np.arcsin(np.sqrt(np.clip(a,0,1)))
    else:
        land_err=None

    print(f"    Impact: lat={phi_imp:.3f}° lon={lam_imp:.3f}°  "
          f"γ={gam_imp:.1f}°  V={V_imp:.0f} m/s")
    if land_err: print(f"    Landing error: {land_err/1e3:.2f} km")
    print(f"    Peak q_dot={max(qd_h):.1f} W/cm²  "
          f"q_dyn={max(qdyn_h):.1f} kPa  "
          f"n={max(nload_h):.2f} g")

    return dict(t=t_a, xt=xt, alt=alt,
                sigma=np.array(sig_h),
                q_dot=np.array(qd_h),
                q_dyn=np.array(qdyn_h),
                n_load=np.array(nload_h),
                land_err=land_err,
                phi_imp=phi_imp, lam_imp=lam_imp)

# RUN THREE MODES
print("="*60)
print("  SUBTASK 4: Optimal Predictor-Corrector Guidance")
print("="*60)
print(f"  beta={beta:.0f} kg/m²  gamma0=-8°  psi0=45°")

# First run proportional to establish target
res_prop = run_mode('proportional')
phi_tgt  = np.radians(res_prop['phi_imp'])
lam_tgt  = np.radians(res_prop['lam_imp'])
print(f"\n  Target set to proportional impact: "
      f"({res_prop['phi_imp']:.3f}°, {res_prop['lam_imp']:.3f}°)")

# Now run optimal and unguided
res_none = run_mode('unguided', phi_tgt, lam_tgt)
res_opt  = run_mode('optimal',  phi_tgt, lam_tgt)

# SUMMARY
print("\n"+"="*60)
print("  SUMMARY COMPARISON")
print("="*60)
for name, res in [('Unguided', res_none), ('Proportional', res_prop),
                  ('Optimal', res_opt)]:
    le = res['land_err']
    le_str = f"{le/1e3:.2f} km" if le else "N/A"
    print(f"  {name:<14}  impact=({res['phi_imp']:.3f}°,{res['lam_imp']:.3f}°)"
          f"  land_err={le_str}"
          f"  peak_qdyn={res['q_dyn'].max():.1f} kPa"
          f"  peak_n={res['n_load'].max():.2f} g")
print("="*60)

# FIGURES
colors = {'none':'gray', 'prop':'steelblue', 'opt':'firebrick'}
labels = {'none':'Unguided', 'prop':'Proportional', 'opt':'Optimal P-C'}
results= {'none':res_none,   'prop':res_prop,        'opt':res_opt}

# FIGURE 1: Trajectory Comparison 
fig1, axes1 = plt.subplots(2, 3, figsize=(17, 10))
fig1.suptitle(
    f"Subtask 4 — Figure 1: Optimal Predictor-Corrector Guidance Comparison  "
    f"| β={beta:.0f} kg/m²",
    fontsize=13, fontweight='bold'
)

for mode, res in results.items():
    t=res['t']; c=colors[mode]; lb=labels[mode]
    axes1[0,0].plot(t, res['alt'],            color=c, lw=1.8, label=lb)
    axes1[0,1].plot(t, res['xt'][:,3]/1e3,   color=c, lw=1.8, label=lb)
    axes1[0,2].plot(t, np.degrees(res['xt'][:,4]), color=c, lw=1.8, label=lb)
    axes1[1,0].plot(t, res['sigma'],          color=c, lw=1.4, label=lb)
    axes1[1,1].plot(t, res['q_dyn'],          color=c, lw=1.8, label=lb)
    axes1[1,2].plot(np.degrees(res['xt'][:,2]),
                    np.degrees(res['xt'][:,1]), color=c, lw=1.8, label=lb)

# Limits
axes1[1,0].axhline( 70, color='k', ls='--', lw=0.8, label='±70° limit')
axes1[1,0].axhline(-70, color='k', ls='--', lw=0.8)
axes1[1,1].axhline(Q_DYN_MAX/1e3, color='k', ls='--', lw=0.8,
                   label=f'Limit {Q_DYN_MAX/1e3:.0f} kPa')
axes1[1,2].plot(res_prop['lam_imp'], res_prop['phi_imp'], 'k*',
                ms=12, label='Target', zorder=5)

for ax, xl, yl, tt in [
    (axes1[0,0],"Time (s)","Altitude (km)","A) Altitude vs Time"),
    (axes1[0,1],"Time (s)","Speed (km/s)","B) Velocity vs Time"),
    (axes1[0,2],"Time (s)","γ (°)","C) Flight-path Angle"),
    (axes1[1,0],"Time (s)","σ (°)","D) Bank Angle Command"),
    (axes1[1,1],"Time (s)","q (kPa)","E) Dynamic Pressure"),
    (axes1[1,2],"Longitude (°)","Latitude (°)","F) Ground Track"),
]:
    ax.set_xlabel(xl,fontsize=9); ax.set_ylabel(yl,fontsize=9)
    ax.set_title(tt,fontsize=10); ax.legend(fontsize=7); ax.grid(alpha=0.3)

fig1.tight_layout()
fig1.savefig("results/optimal_fig1.png", dpi=150, bbox_inches='tight')
print("\nFigure 1 saved → optimal_fig1.png")

# FIGURE 2: Path Constraints 
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))
fig2.suptitle("Subtask 4 — Figure 2: Path Constraints  |  All Three Guidance Modes",
              fontsize=12, fontweight='bold')

for mode, res in results.items():
    t=res['t']; c=colors[mode]; lb=labels[mode]
    axes2[0].plot(t, res['q_dot'],  color=c, lw=1.8, label=lb)
    axes2[1].plot(t, res['n_load'], color=c, lw=1.8, label=lb)
    axes2[2].plot(t, res['q_dyn'],  color=c, lw=1.8, label=lb)

axes2[0].axhline(Q_HEAT_MAX,    color='k',ls='--',lw=1.2,label=f'Limit {Q_HEAT_MAX} W/cm²')
axes2[1].axhline(N_LOAD_MAX,    color='k',ls='--',lw=1.2,label=f'Limit {N_LOAD_MAX} g')
axes2[2].axhline(Q_DYN_MAX/1e3, color='k',ls='--',lw=1.2,label='Limit 60 kPa')

for ax, xl, yl, tt in [
    (axes2[0],"Time (s)","Heat Rate (W/cm²)","A) Stagnation Heat Rate"),
    (axes2[1],"Time (s)","g-load (g)","B) Aerodynamic Load Factor"),
    (axes2[2],"Time (s)","q (kPa)","C) Dynamic Pressure"),
]:
    ax.set_xlabel(xl,fontsize=10); ax.set_ylabel(yl,fontsize=10)
    ax.set_title(tt,fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig2.tight_layout()
fig2.savefig("results/optimal_fig2.png", dpi=150, bbox_inches='tight')
print("Figure 2 saved → optimal_fig2.png")

plt.show(block=False)
plt.pause(30)   # show for 2 seconds
plt.close('all')

stop_time = time.time()

print(f"\nExecution Time to complete subtask 4: {stop_time - start_time:.2f} seconds")
