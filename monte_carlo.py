"""
monte_carlo.py  -  Subtask 5: Stochastic Monte Carlo Robustness Analysis

"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.patches import Ellipse
from scipy.integrate import solve_ivp

from constant import R_E, S, C_D, C_L, m, rho0, H, mu, J2, omega_E
from ekf import ReentryEKF, build_noise_matrices, build_initial_covariance
from guidance import guidance_law
from optimal_guidance import (heat_rate, dynamic_pressure, g_load_val,
                               Q_HEAT_MAX, Q_DYN_MAX, N_LOAD_MAX, K_Q)
import time

start_time = time.time()


# CONFIG
N_MC         = 1000
K_BETA_RANGE = (0.80, 1.20)   # ±20%
K_RHO_RANGE  = (0.85, 1.15)   # ±15%
WIND_RANGE   = (-50.0, 50.0)  # ±50 m/s

# Nominal target: proportional guidance nominal impact
PHI_TARGET   = np.radians(5.0758)
LAM_TARGET   = np.radians(5.3853)

# INITIAL CONDITIONS
r0=R_E+120e3; phi0=0.; lam0=0.; V0=7500.
gamma0=np.radians(-8.); psi0=np.radians(45.)
x0_true = np.array([r0,phi0,lam0,V0,gamma0,psi0])
x0_est  = np.array([r0,phi0,lam0,V0,gamma0,psi0,1.,1.,0.])

Q_nom, R_meas = build_noise_matrices()
P0_nom        = build_initial_covariance()
meas_std      = np.sqrt(np.diag(R_meas))

def grav(r,phi):
    return (mu/r**2)*(1.-1.5*(1.08263e-3)*(R_E/r)**2*(3*np.sin(phi)**2-1.))

def ground_hit(t,x): return x[0]-R_E
ground_hit.terminal=True; ground_hit.direction=-1

def great_circle_km(phi1,lam1,phi2,lam2):
    dphi=phi1-phi2; dlam=lam1-lam2
    a=np.sin(dphi/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2*R_E*np.arcsin(np.sqrt(np.clip(a,0,1)))/1e3

# TRUE DYNAMICS with uncertainty
def dyn_true(t, x, sigma, k_beta, k_rho, w_wind):
    r,phi,lam,V,gamma,psi = x
    sg=np.sin(gamma); cg=np.cos(gamma)
    sphi=np.sin(phi);  cphi=np.cos(phi)
    spsi=np.sin(psi);  cpsi=np.cos(psi)
    sS=np.sin(sigma);  cS=np.cos(sigma)
    cg_s = cg if abs(cg)>1e-9 else 1e-9

    rho = k_rho*rho0*np.exp(-max(r-R_E,0.)/H)
    q   = 0.5*rho*(V-w_wind)**2
    D   = q*S*(C_D/k_beta)/m
    L   = q*S*(C_L/k_beta)/m
    g   = grav(r,phi)

    return np.array([
        V*sg, V*cg*cpsi/r, V*cg*spsi/(r*cphi),
        -D-g*sg+omega_E**2*r*cphi*(sg*cphi-cg*sphi*cpsi),
        (L*cS)/V+(V/r-g/V)*cg+2*omega_E*cphi*spsi
          +(omega_E**2*r/V)*cphi*(cg*cphi+sg*sphi*cpsi),
        (L*sS)/(V*cg_s)+(V/r)*cg_s*spsi*np.tan(phi)
          -2*omega_E*(sphi-cphi*cpsi*np.tan(gamma))
          +(omega_E**2*r/(V*cg_s))*sphi*cphi*spsi
    ])

# SINGLE MC RUN
def mc_run(k_beta, k_rho, w_wind, seed):
    np.random.seed(seed)

    # Perturbed initial navigation estimate
    nav = np.array([
        np.random.normal(0,20.),
        np.random.normal(0,np.radians(.02)),
        np.random.normal(0,np.radians(.02)),
        np.random.normal(0,1.5),
        np.random.normal(0,np.radians(.03)),
        np.random.normal(0,np.radians(.08)),
        0.,0.,0.
    ])
    x_est0 = x0_est + nav
    ekf    = ReentryEKF(x_est0, P0_nom.copy(), Q_nom, R_meas)
    x_true = x0_true.copy()
    t_curr = 0.

    peak_qdot=0.; peak_qdyn=0.; peak_nload=0.
    viol_qdot=False; viol_qdyn=False; viol_nload=False

    while t_curr < 4000.:
        sigma = guidance_law(ekf.x)
        sol   = solve_ivp(
            lambda t,x: dyn_true(t,x,sigma,k_beta,k_rho,w_wind),
            (t_curr,t_curr+1.), x_true,
            method='RK45', rtol=1e-7,
            atol=[2.,1e-8,1e-8,.05,1e-6,1e-6],
            max_step=1., events=ground_hit
        )
        x_true=sol.y[:,-1]; t_next=sol.t[-1]

        ekf.predict(t_next-t_curr, sigma)
        z = x_true[:4]+np.random.randn(4)*meas_std
        ekf.update(z)

        r_=x_true[0]; V_=x_true[3]; gam_=x_true[4]; phi_=x_true[1]
        qd  = heat_rate(r_,V_,k_rho)
        qD  = dynamic_pressure(r_,V_,k_rho,w_wind)/1e3
        nL  = g_load_val(r_,V_,gam_,phi_,sigma,k_beta,k_rho,w_wind)

        peak_qdot  = max(peak_qdot,  qd)
        peak_qdyn  = max(peak_qdyn,  qD)
        peak_nload = max(peak_nload, nL)
        if qd  > Q_HEAT_MAX:    viol_qdot  = True
        if qD  > Q_DYN_MAX/1e3: viol_qdyn  = True
        if nL  > N_LOAD_MAX:    viol_nload = True

        t_curr=t_next
        if sol.t_events[0].size>0 or x_true[0]<=R_E: break

    land_err = great_circle_km(x_true[1],x_true[2],PHI_TARGET,LAM_TARGET)
    return (land_err, np.degrees(x_true[1]), np.degrees(x_true[2]),
            peak_qdot, peak_qdyn, peak_nload,
            viol_qdot, viol_qdyn, viol_nload)

# RUN
print("="*60)
print(f"  SUBTASK 5: Monte Carlo  N={N_MC}")
print("="*60)

rng = np.random.default_rng(0)
k_betas = rng.uniform(*K_BETA_RANGE, N_MC)
k_rhos  = rng.uniform(*K_RHO_RANGE,  N_MC)
w_winds = rng.uniform(*WIND_RANGE,   N_MC)

results = []
for i in range(N_MC):
    results.append(mc_run(k_betas[i],k_rhos[i],w_winds[i],seed=i))
    if (i+1)%100==0:
        le=np.array([r[0] for r in results])
        print(f"  Run {i+1:4d}/{N_MC} | mean={le.mean():.1f} km  "
              f"3σ={le.mean()+3*le.std():.1f} km  max={le.max():.1f} km")

results     = np.array(results, dtype=object)
land_errs   = results[:,0].astype(float)
phi_imps    = results[:,1].astype(float)
lam_imps    = results[:,2].astype(float)
peak_qdots  = results[:,3].astype(float)
peak_qdyns  = results[:,4].astype(float)
peak_nloads = results[:,5].astype(float)
viol_qdots  = results[:,6].astype(bool)
viol_qdyns  = results[:,7].astype(bool)
viol_nloads = results[:,8].astype(bool)

mean_err = land_errs.mean();  std_err = land_errs.std()
p3sigma  = mean_err+3*std_err
cep50    = np.percentile(land_errs,50)
p99      = np.percentile(land_errs,99)

viol_pct_qdot  = 100*viol_qdots.mean()
viol_pct_qdyn  = 100*viol_qdyns.mean()
viol_pct_nload = 100*viol_nloads.mean()

print("\n"+"="*60)
print("  MONTE CARLO RESULTS SUMMARY")
print("="*60)
print(f"  N runs              : {N_MC}")
print(f"  Mean landing error  : {mean_err:.2f} km")
print(f"  Std  landing error  : {std_err:.2f} km")
print(f"  3σ footprint radius : {p3sigma:.2f} km")
print(f"  99th percentile     : {p99:.2f} km")
print(f"  CEP (50%)           : {cep50:.2f} km")
print(f"  q_dot violations    : {viol_pct_qdot:.1f}%")
print(f"  q_dyn violations    : {viol_pct_qdyn:.1f}%")
print(f"  g-load violations   : {viol_pct_nload:.1f}%")
print(f"  Peak q_dyn mean/max : {peak_qdyns.mean():.1f}/{peak_qdyns.max():.1f} kPa")
print(f"  Peak n_load mean/max: {peak_nloads.mean():.2f}/{peak_nloads.max():.2f} g")
print("="*60)

np.savez('mc_results.npz',
         land_errs=land_errs, phi_imps=phi_imps, lam_imps=lam_imps,
         peak_qdots=peak_qdots, peak_qdyns=peak_qdyns, peak_nloads=peak_nloads,
         viol_qdots=viol_qdots, viol_qdyns=viol_qdyns, viol_nloads=viol_nloads,
         k_betas=k_betas, k_rhos=k_rhos, w_winds=w_winds,
         mean_err=np.array(mean_err), std_err=np.array(std_err),
         p3sigma=np.array(p3sigma))
print("Results saved → mc_results.npz")

# FIGURES
def conf_ellipse(x,y,ax,n_std,**kw):
    cov=np.cov(x,y); p=cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
    rx=np.sqrt(1+p); ry=np.sqrt(1-p)
    sx=np.sqrt(cov[0,0])*n_std; sy=np.sqrt(cov[1,1])*n_std
    el=Ellipse((0,0),width=2*rx,height=2*ry,**kw)
    tf=transforms.Affine2D().rotate_deg(45).scale(sx,sy)\
                            .translate(np.mean(x),np.mean(y))
    el.set_transform(tf+ax.transData); return ax.add_patch(el)

# Figure 1: Footprint + Histogram 
fig1,ax1s=plt.subplots(1,2,figsize=(14,6))
fig1.suptitle(f"Subtask 5 — Figure 1: 3σ Landing Footprint  |  N={N_MC}  "
              f"(k_β±20%, k_ρ±15%, w±50 m/s)",fontsize=12,fontweight='bold')

ax=ax1s[0]
sc=ax.scatter(lam_imps,phi_imps,c=land_errs,cmap='plasma',s=3,alpha=0.45,rasterized=True)
plt.colorbar(sc,ax=ax,label='Landing Error (km)')
for ns,ec,lbl in [(1,'lime','1σ'),(2,'yellow','2σ'),(3,'red','3σ')]:
    conf_ellipse(lam_imps,phi_imps,ax,ns,edgecolor=ec,lw=1.8,facecolor='none',
                 linestyle='--',label=f'{lbl} ellipse',zorder=5)
ax.plot(np.degrees(LAM_TARGET),np.degrees(PHI_TARGET),'w*',ms=14,
        label='Target',zorder=10,markeredgecolor='k')
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
ax.set_title(f"A) Impact Footprint  |  3σ ≈ {p3sigma:.1f} km")
ax.legend(fontsize=8,loc='upper left'); ax.grid(alpha=0.3)

ax=ax1s[1]
ax.hist(land_errs,bins=60,color='steelblue',edgecolor='white',alpha=0.85,
        density=True)
for val,col,lb in [(mean_err,'navy',f'Mean: {mean_err:.1f} km'),
                   (mean_err+std_err,'darkorange',f'1σ: {mean_err+std_err:.1f} km'),
                   (p3sigma,'red',f'3σ: {p3sigma:.1f} km'),
                   (cep50,'green',f'CEP: {cep50:.1f} km')]:
    ax.axvline(val,color=col,lw=1.8,ls='--',label=lb)
ax.set_xlabel("Landing Error (km)"); ax.set_ylabel("Probability Density")
ax.set_title("B) Landing Error Distribution"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig1.tight_layout()
fig1.savefig("results/mc_fig1.png",dpi=150,bbox_inches='tight')
print("\nFigure 1 saved → mc_fig1.png")

# Figure 2: Constraint Distributions 
fig2,ax2s=plt.subplots(1,3,figsize=(15,5))
fig2.suptitle("Subtask 5 — Figure 2: Path Constraint Peak Distributions  |  N=1000",
              fontsize=12,fontweight='bold')

for ax,data,lim,unit,ttl,col,vp in [
    (ax2s[0],peak_qdots, Q_HEAT_MAX,    'W/cm²','A) Heat Rate',   'firebrick', viol_pct_qdot),
    (ax2s[1],peak_qdyns, Q_DYN_MAX/1e3,'kPa',  'B) Dyn. Pressure','steelblue',viol_pct_qdyn),
    (ax2s[2],peak_nloads,N_LOAD_MAX,    'g',    'C) g-load',       'purple',   viol_pct_nload),
]:
    ax.hist(data,bins=45,color=col,edgecolor='white',alpha=0.8,density=True)
    ax.axvline(lim,color='red',lw=2.,ls='--',label=f'Limit: {lim} {unit}')
    ax.axvline(np.mean(data),color='k',lw=1.5,ls='-',label=f'Mean: {np.mean(data):.1f}')
    ax.axvline(np.percentile(data,99),color='orange',lw=1.2,ls=':',
               label=f'99th: {np.percentile(data,99):.1f}')
    if data.max()>lim:
        ax.axvspan(lim,data.max()*1.02,alpha=0.12,color='red')
    ax.set_xlabel(f"Peak {ttl[3:]} ({unit})")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"{ttl}\nViolations: {vp:.1f}%")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig2.tight_layout()
fig2.savefig("results/mc_fig2.png",dpi=150,bbox_inches='tight')
print("Figure 2 saved → mc_fig2.png")

# Figure 3: CDF + Sensitivity 
fig3,ax3s=plt.subplots(1,3,figsize=(15,5))
fig3.suptitle("Subtask 5 — Figure 3: CDF & Parameter Sensitivity  |  N=1000",
              fontsize=12,fontweight='bold')

ax=ax3s[0]
se=np.sort(land_errs); cdf=np.arange(1,N_MC+1)/N_MC
ax.plot(se,cdf,'steelblue',lw=2.)
for val,col,lb in [(p3sigma,'red',f'99.7% → {p3sigma:.1f} km'),
                   (p99,'orange',f'99%   → {p99:.1f} km'),
                   (cep50,'green',f'CEP   → {cep50:.1f} km')]:
    ax.axhline(cdf[np.searchsorted(se,val)],color=col,ls='--',lw=1.2,label=lb)
    ax.axvline(val,color=col,ls=':',lw=0.8)
ax.set_xlabel("Landing Error (km)"); ax.set_ylabel("CDF")
ax.set_title("A) Empirical CDF"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax=ax3s[1]
sc=ax.scatter(k_betas,land_errs,c=w_winds,cmap='RdBu',s=3,alpha=0.5,rasterized=True)
plt.colorbar(sc,ax=ax,label='Wind (m/s)')
bins=np.linspace(K_BETA_RANGE[0],K_BETA_RANGE[1],9)
for j in range(len(bins)-1):
    mk=(k_betas>=bins[j])&(k_betas<bins[j+1])
    if mk.sum()>2: ax.plot(k_betas[mk].mean(),land_errs[mk].mean(),'k^',ms=7,zorder=5)
corr_kb=np.corrcoef(k_betas,land_errs)[0,1]
ax.set_xlabel("k_β"); ax.set_ylabel("Landing Error (km)")
ax.set_title(f"B) k_β Sensitivity  (r={corr_kb:.3f})\n▲ = bin means")
ax.grid(alpha=0.3)

ax=ax3s[2]
sc=ax.scatter(w_winds,land_errs,c=k_rhos,cmap='RdYlGn',s=3,alpha=0.5,rasterized=True)
plt.colorbar(sc,ax=ax,label='k_ρ')
bins=np.linspace(WIND_RANGE[0],WIND_RANGE[1],9)
for j in range(len(bins)-1):
    mk=(w_winds>=bins[j])&(w_winds<bins[j+1])
    if mk.sum()>2: ax.plot(w_winds[mk].mean(),land_errs[mk].mean(),'k^',ms=7,zorder=5)
corr_w=np.corrcoef(w_winds,land_errs)[0,1]
ax.set_xlabel("Wind Bias (m/s)"); ax.set_ylabel("Landing Error (km)")
ax.set_title(f"C) Wind Sensitivity  (r={corr_w:.3f})\n▲ = bin means")
ax.grid(alpha=0.3)

fig3.tight_layout()
fig3.savefig("results/mc_fig3.png",dpi=150,bbox_inches='tight')
print("Figure 3 saved → mc_fig3.png")

plt.show(block=False)
plt.pause(30)   # show for 2 seconds
plt.close('all')
print("\nSubtask 5 complete.")


stop_time = time.time()

print(f"\nExecution Time to complete subtask 5: {stop_time - start_time:.2f} seconds")