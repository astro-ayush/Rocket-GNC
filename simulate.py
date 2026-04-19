# ─────────────────────────────────────────────────────────────────────────────
#  simulate.py  –  3DOF ECEF reentry simulation 
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from constant import R_E, S, C_D, C_L, m, rho0
from dynamics import dynamics, density, guidance_law
import time 

start_time = time.time()
# Initial conditions 
r0     = R_E + 120e3         # radius (flight @ 120 km )
phi0   = np.radians(0.0)     # latitude
lam0   = np.radians(0.0)     # longitude
V0     = 7500.0              # flight velocity 
gamma0 = np.radians(-8.0)   # flight path angle
psi0   = np.radians(45.0)   # heading angle

x0   = [r0, phi0, lam0, V0, gamma0, psi0] # 3DOF equation 
beta = m / (C_D * S)     # ballatrix coefficient
print(f"beta={beta:.0f} kg/m2  C_L/C_D={C_L/C_D:.2f}  "
      f"gamma0={np.degrees(gamma0):.0f} deg  psi0={np.degrees(psi0):.0f} deg")


# Bank angle stub 
def dyn_wrapper(t, x):
    sigma = guidance_law(x, t)
    # print("sigma=", sigma)
    results = dynamics(t, x, sigma)
    return results

# Terminal event
def ground_impact(t, x): return x[0] - R_E
ground_impact.terminal  = True
ground_impact.direction = -1

# Integrate
atol   = [1.0, 1e-8, 1e-8, 0.01, 1e-7, 1e-7]
t_span = (0.0, 4000.0)
t_eval = np.linspace(0.0, 4000.0, 10000)

sol = solve_ivp(dyn_wrapper, t_span, x0,
                method='RK45', t_eval=t_eval,
                events=ground_impact,
                rtol=1e-8, atol=atol, max_step=1.0)

# Extract 
t   = sol.t
r   = sol.y[0]; phi = sol.y[1]; lam = sol.y[2]
V   = sol.y[3]; gam = sol.y[4]
alt   = (r - R_E) / 1e3
V_kms = V / 1e3
gam_d = np.degrees(gam)
q_dyn = np.array([0.5 * density(ri, rho0) * vi**2 / 1e3 for ri, vi in zip(r, V)])

xe      = sol.y_events[0][0]
t_imp   = sol.t_events[0][0]
V_imp   = xe[3];  gam_imp = np.degrees(xe[4])
phi_imp = np.degrees(xe[1]); lam_imp = np.degrees(xe[2])

print("=" * 52)
print(f"  Impact time   : {t_imp:.1f} s")
print(f"  Impact speed  : {V_imp:.1f} m/s")
print(f"  Impact gamma  : {gam_imp:.1f} deg")
print(f"  Impact lat/lon: {phi_imp:.3f} / {lam_imp:.3f} deg")
print(f"  Peak q        : {q_dyn.max():.1f} kPa at {alt[q_dyn.argmax()]:.0f} km")
print(f"  Solver        : {sol.message}")
print("=" * 52)

# Plots 
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle(f"3DOF ECEF Reentry — No-Skip Baseline  |  "
             f"$\\beta$={beta:.0f} kg/m², $\\gamma_0$={np.degrees(gamma0):.0f}°, "
             f"$\\psi_0$=45°",
             fontsize=12)

ax = axes[0,0]
ax.plot(t, alt, color='steelblue', lw=1.8)
ax.axhline(0, color='sienna', lw=0.8, ls='--', label='Ground')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Altitude (km)")
ax.set_title("Altitude vs Time"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0,1]
ax.plot(t, V_kms, color='darkorange', lw=1.8)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Speed (km/s)")
ax.set_title("Velocity vs Time"); ax.grid(alpha=0.3)

ax = axes[0,2]
ax.plot(t, q_dyn, color='firebrick', lw=1.8)
pk = q_dyn.argmax()
ax.axvline(t[pk], color='gray', lw=0.8, ls='--',
           label=f"Peak {q_dyn.max():.1f} kPa @ {alt[pk]:.0f} km")
ax.set_xlabel("Time (s)"); ax.set_ylabel("q (kPa)")
ax.set_title("Dynamic Pressure vs Time"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,0]
ax.plot(t, gam_d, color='mediumseagreen', lw=1.8)
ax.axhline(0, color='gray', lw=0.6, ls='--')
df = np.where(gam_d < -25)[0]
if len(df):
    ax.axvspan(t[df[0]], t[-1], alpha=0.08, color='red',
               label='Dead-fall  →  guidance needed')
    ax.legend(fontsize=9)
ax.set_xlabel("Time (s)"); ax.set_ylabel("$\\gamma$ (°)")
ax.set_title("Flight-path Angle vs Time"); ax.grid(alpha=0.3)

ax = axes[1,1]
ax.plot(V_kms, alt, color='mediumpurple', lw=1.8)
ax.plot(V_kms[0], alt[0], 'go', ms=8, label='Entry')
ax.plot(V_kms[-1], alt[-1], 'rs', ms=8, label=f'Impact γ={gam_imp:.0f}°')
ax.set_xlabel("Speed (km/s)"); ax.set_ylabel("Altitude (km)")
ax.set_title("Velocity vs Altitude"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1,2]
ax.plot(np.degrees(lam), np.degrees(phi), color='teal', lw=1.8)
ax.plot(np.degrees(lam[0]),  np.degrees(phi[0]),  'go', ms=8, label='Entry')
ax.plot(np.degrees(lam[-1]), np.degrees(phi[-1]), 'rs', ms=8, label='Impact')
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
ax.set_title("Ground Track"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/reentry_v3.png", dpi=150, bbox_inches='tight')
plt.show(block=False)
plt.pause(5)   # show for 2 seconds
plt.close('all')
print("Plot saved -> reentry_v3.png")

stop_time = time.time()

print(f"\nExecution Time to complete subtask 1: {stop_time - start_time:.2f} seconds")