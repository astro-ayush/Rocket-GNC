"""
analysis_covariance.py  -  Subtask 3: Covariance vs Guidance Prediction Accuracy

Four analyses:
  1. True Physical Uncertainty Sweep  - vary k_beta/k_rho/wind, measure landing error
  2. EKF Tuning Sensitivity           - under/over-tuned Q vs landing error
  3. Covariance vs Guidance Error     - σ_state(t) vs |bank_true - bank_est|(t)
  4. Monte Carlo Correlation          - 50 runs, correlate final σ with landing error

"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from constant import R_E, S, C_D, C_L, m, rho0, H, mu, J2, omega_E
from ekf import ReentryEKF, build_noise_matrices, build_initial_covariance
from guidance import guidance_law
import time

start_time = time.time()

np.random.seed(0)

# HELPERS

def grav(r, phi):
    return (mu/r**2)*(1.-1.5*J2*(R_E/r)**2*(3*np.sin(phi)**2-1.))

def ground_hit(t, x): return x[0]-R_E
ground_hit.terminal=True; ground_hit.direction=-1

r0=R_E+120e3; phi0=0.; lam0=0.; V0=7500.
gamma0=np.radians(-8.); psi0=np.radians(45.)
x0_true = np.array([r0,phi0,lam0,V0,gamma0,psi0])
x0_est  = np.array([r0+50.,phi0+np.radians(.02),lam0+np.radians(.02),
                    V0+3.,gamma0+np.radians(.05),psi0+np.radians(.1),1.,1.,0.])

Q_nom, R_meas = build_noise_matrices()
P0_nom        = build_initial_covariance()
meas_std      = np.sqrt(np.diag(R_meas))

def run_sim(true_k_beta=1.0, true_k_rho=1.0, true_wind=0.0,
            Q_scale=1.0, seed=42):
    np.random.seed(seed)

    def dyn(t, x, sigma):
        r,phi,lam,V,gamma,psi = x
        sg=np.sin(gamma); cg=np.cos(gamma)
        sphi=np.sin(phi);  cphi=np.cos(phi)
        spsi=np.sin(psi);  cpsi=np.cos(psi)
        sS=np.sin(sigma);  cS=np.cos(sigma)
        cg_s = cg if abs(cg)>1e-9 else 1e-9
        rho = true_k_rho*rho0*np.exp(-max(r-R_E,0.)/H)
        q   = 0.5*rho*(V-true_wind)**2
        D   = q*S*(C_D/true_k_beta)/m
        L   = q*S*(C_L/true_k_beta)/m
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

    ekf = ReentryEKF(x0_est.copy(), P0_nom.copy(), Q_nom*Q_scale, R_meas)
    x_true = x0_true.copy(); t_curr=0.
    t_h=[]; xt_h=[]; xe_h=[]; P_h=[]; sig_h=[]; sig_true_h=[]

    while t_curr<4000.:
        sigma_est  = guidance_law(ekf.x)
        sigma_true_val = guidance_law(x_true)   # what guidance WOULD be with true state
        sol = solve_ivp(lambda t,x: dyn(t,x,sigma_est),
                        (t_curr,t_curr+1.), x_true, method='RK45',
                        rtol=1e-8, atol=[1.,1e-8,1e-8,.01,1e-7,1e-7],
                        max_step=0.5, events=ground_hit)
        x_true=sol.y[:,-1]; t_next=sol.t[-1]
        ekf.predict(t_next-t_curr, sigma_est)
        z = x_true[:4] + np.random.randn(4)*meas_std
        ekf.update(z)
        t_h.append(t_next); xt_h.append(x_true.copy())
        xe_h.append(ekf.x.copy()); P_h.append(np.diag(ekf.P).copy())
        sig_h.append(np.degrees(sigma_est))
        sig_true_h.append(np.degrees(sigma_true_val))
        t_curr=t_next
        if sol.t_events[0].size>0 or x_true[0]<=R_E: break

    t_a=np.array(t_h); xt=np.array(xt_h); xe=np.array(xe_h)
    P_a=np.array(P_h); sig_a=np.array(sig_h)
    sig_true_a=np.array(sig_true_h)
    guid_err = np.abs(sig_true_a - sig_a)

    # Great-circle landing error
    phi_t=xt[-1,1]; lam_t=xt[-1,2]
    phi_e=xe[-1,1]; lam_e=xe[-1,2]
    dphi=phi_t-phi_e; dlam=lam_t-lam_e
    a=np.sin(dphi/2)**2+np.cos(phi_t)*np.cos(phi_e)*np.sin(dlam/2)**2
    land_err=2*R_E*np.arcsin(np.sqrt(np.clip(a,0,1)))

    return t_a, xt, xe, P_a, sig_a, sig_true_a, guid_err, land_err


# ANALYSIS 1 — PHYSICAL UNCERTAINTY SWEEP
print("="*60)
print("  ANALYSIS 1: Physical Uncertainty Sweep")
print("="*60)

*_, land_nom = run_sim(seed=0)
kbeta_vals = [0.70,0.80,0.90,1.00,1.10,1.20,1.30]
krho_vals  = [0.70,0.80,0.90,1.00,1.10,1.20,1.30]
wind_vals  = [-50,-30,-15,0,15,30,50]

err_kbeta = [run_sim(true_k_beta=k, seed=0)[-1] for k in kbeta_vals]
err_krho  = [run_sim(true_k_rho=k,  seed=0)[-1] for k in krho_vals]
err_wind  = [run_sim(true_wind=w,   seed=0)[-1] for w in wind_vals]

print("  k_beta sweep:")
for k,e in zip(kbeta_vals,err_kbeta):
    print(f"    k_beta={k:.2f}  →  {e:.1f} m")
print("  k_rho sweep:")
for k,e in zip(krho_vals,err_krho):
    print(f"    k_rho={k:.2f}   →  {e:.1f} m")
print("  wind sweep:")
for w,e in zip(wind_vals,err_wind):
    print(f"    wind={w:+4d} m/s →  {e:.1f} m")


# ANALYSIS 2 — EKF PROCESS NOISE TUNING
print("\n"+"="*60)
print("  ANALYSIS 2: EKF Process Noise Tuning (true k_beta=0.80)")
print("="*60)

Q_scales   = [0.01,0.05,0.1,0.5,1.0,2.0,5.0,20.0]
err_Qsweep = []
kbeta_final= []

for qs in Q_scales:
    _,_,xe_i,_,_,_,_,err_i = run_sim(true_k_beta=0.80, Q_scale=qs, seed=0)
    err_Qsweep.append(err_i)
    kbeta_final.append(xe_i[-1,6])
    print(f"  Q×{qs:5.2f} → err={err_i:7.1f} m  k_beta_est={xe_i[-1,6]:.4f}")

err_Qsweep = np.array(err_Qsweep)
kbeta_final= np.array(kbeta_final)

# ANALYSIS 3 — TIME HISTORY: COVARIANCE vs GUIDANCE ERROR
print("\n"+"="*60)
print("  ANALYSIS 3: Covariance vs Guidance Error Time History")
print("="*60)

t_n,xt_n,xe_n,P_n,sig_n,sig_t_n,guid_n,land_n = \
    run_sim(true_k_beta=0.80, true_k_rho=1.10, true_wind=20., seed=7)

sig_Pn = np.sqrt(P_n)
alt_n  = (xt_n[:,0]-R_E)/1e3

print(f"  Landing error (k_beta=0.8, k_rho=1.1, wind=+20): {land_n:.1f} m")
print(f"  Peak guidance error  : {guid_n.max():.2f}°  at alt={alt_n[guid_n.argmax()]:.1f} km")
print(f"  Mean guidance error  : {guid_n.mean():.3f}°")
print(f"  k_beta converged to  : {xe_n[-1,6]:.4f}  (truth=0.80)")
print(f"  k_rho  converged to  : {xe_n[-1,7]:.4f}  (truth=1.10)")
print(f"  w_wind converged to  : {xe_n[-1,8]:.2f} m/s  (truth=20.00)")

# ANALYSIS 4 — MONTE CARLO CORRELATION (N=50)
print("\n"+"="*60)
print("  ANALYSIS 4: Monte Carlo Covariance–Error Correlation (N=50)")
print("="*60)

N_mc=50
mc_err=[]; mc_sr=[]; mc_sV=[]; mc_skb=[]; mc_skr=[]; mc_sw=[]

for i in range(N_mc):
    np.random.seed(i)
    kb=1.+np.random.uniform(-.20,.20)
    kr=1.+np.random.uniform(-.15,.15)
    ww=np.random.uniform(-30,30)
    _,_,xe_i,P_i,_,_,_,err_i = run_sim(kb,kr,ww,seed=i)
    mc_err.append(err_i)
    mc_sr.append(np.sqrt(P_i[-1,0]))
    mc_sV.append(np.sqrt(P_i[-1,3]))
    mc_skb.append(np.sqrt(P_i[-1,6]))
    mc_skr.append(np.sqrt(P_i[-1,7]))
    mc_sw.append(np.sqrt(P_i[-1,8]))

mc_err=np.array(mc_err); mc_sr=np.array(mc_sr)
mc_sV=np.array(mc_sV);   mc_skb=np.array(mc_skb)
mc_skr=np.array(mc_skr); mc_sw=np.array(mc_sw)

corr_r  = np.corrcoef(mc_sr,  mc_err)[0,1]
corr_V  = np.corrcoef(mc_sV,  mc_err)[0,1]
corr_kb = np.corrcoef(mc_skb, mc_err)[0,1]
corr_kr = np.corrcoef(mc_skr, mc_err)[0,1]
corr_w  = np.corrcoef(mc_sw,  mc_err)[0,1]

print(f"  Mean / Std / Max landing error : {mc_err.mean():.1f} / {mc_err.std():.1f} / {mc_err.max():.1f} m")
print(f"  Corr(σ_r,   err) = {corr_r:.3f}")
print(f"  Corr(σ_V,   err) = {corr_V:.3f}")
print(f"  Corr(σ_kβ,  err) = {corr_kb:.3f}")
print(f"  Corr(σ_kρ,  err) = {corr_kr:.3f}")
print(f"  Corr(σ_wind,err) = {corr_w:.3f}")


# FIGURES

# FIGURE 1: Physical Uncertainty Sweep 
fig1,ax1s=plt.subplots(1,3,figsize=(16,5))
fig1.suptitle("Subtask 3 — Figure 1: Physical Uncertainty vs Landing Error",
              fontsize=13, fontweight='bold')

for ax,xv,yv,col,xl,ttl in [
    (ax1s[0], kbeta_vals, err_kbeta, 'purple',   'True k_β', 'A) Ballistic Coeff.'),
    (ax1s[1], krho_vals,  err_krho,  'firebrick', 'True k_ρ', 'B) Density Bias'),
    (ax1s[2], wind_vals,  err_wind,  'teal',      'Wind (m/s)','C) Wind Disturbance'),
]:
    ax.plot(xv, yv, 'o-', color=col, lw=2, ms=8)
    ax.axhline(land_nom, color='gray', ls=':', lw=1, label=f'Nominal ({land_nom:.0f} m)')
    for x,y in zip(xv,yv):
        ax.annotate(f"{y:.0f}",(x,y),textcoords="offset points",xytext=(4,5),fontsize=8)
    ax.set_xlabel(xl,fontsize=10); ax.set_ylabel("Landing Error (m)",fontsize=10)
    ax.set_title(ttl); ax.legend(fontsize=8); ax.grid(alpha=0.35)

fig1.tight_layout()
fig1.savefig("results/cov_analysis_fig1.png",dpi=150,bbox_inches='tight')
print("\nFigure 1 saved → cov_analysis_fig1.png")

# FIGURE 2: EKF Tuning + Covariance vs Guidance Error 
fig2,ax2s=plt.subplots(1,2,figsize=(14,5))
fig2.suptitle("Subtask 3 — Figure 2: EKF Tuning & Covariance vs Guidance Error",
              fontsize=13,fontweight='bold')

ax=ax2s[0]
color2='steelblue'
ax.semilogx(Q_scales,err_Qsweep,'o-',color=color2,lw=2,ms=8,label='Landing error')
ax.axvline(1.,color='gray',ls='--',lw=1,label='Nominal Q')
for x,y in zip(Q_scales,err_Qsweep):
    ax.annotate(f"{y:.0f}m",(x,y),textcoords="offset points",xytext=(4,6),fontsize=8)
ax_r=ax.twinx()
ax_r.semilogx(Q_scales,kbeta_final,'s--',color='purple',lw=1.5,ms=7,label='k_β estimate')
ax_r.axhline(0.80,color='purple',ls=':',lw=1,label='True k_β=0.80')
ax_r.set_ylabel("k_β estimate (—)",color='purple',fontsize=10)
ax.set_xlabel("Q Scale Factor",fontsize=11); ax.set_ylabel("Landing Error (m)",fontsize=11)
ax.set_title("A) Q Tuning vs Landing Error\n(true k_β=0.80)")
lines1,lab1=ax.get_legend_handles_labels()
lines2,lab2=ax_r.get_legend_handles_labels()
ax.legend(lines1+lines2,lab1+lab2,fontsize=8); ax.grid(alpha=0.35,which='both')

ax=ax2s[1]
ax_r2=ax.twinx()
l1,=ax.plot(t_n, sig_Pn[:,6],'purple',lw=1.8,label='σ_kβ (EKF 1σ)')
l2,=ax.plot(t_n, sig_Pn[:,7],'firebrick',lw=1.4,ls='--',label='σ_kρ (EKF 1σ)')
l3,=ax.plot(t_n, sig_Pn[:,8],'teal',lw=1.2,ls=':',label='σ_wind (EKF 1σ)')
l4,=ax_r2.plot(t_n, guid_n,'darkorange',lw=1.6,label='|Δσ| bank error (°)')
ax.set_xlabel("Time (s)"); ax.set_ylabel("Parameter 1σ",color='purple')
ax_r2.set_ylabel("|Bank Angle Error| (°)",color='darkorange')
ax.set_title("B) Parameter Covariance vs Guidance Bank Error\n(k_β=0.80, k_ρ=1.10, w=+20 m/s)")
ax.legend(handles=[l1,l2,l3,l4],fontsize=8); ax.grid(alpha=0.3)

fig2.tight_layout()
fig2.savefig("results/cov_analysis_fig2.png",dpi=150,bbox_inches='tight')
print("Figure 2 saved → cov_analysis_fig2.png")

# FIGURE 3: Monte Carlo Correlation 
fig3,ax3s=plt.subplots(1,3,figsize=(15,5))
fig3.suptitle("Subtask 3 — Figure 3: Monte Carlo  σ_state vs Landing Error  (N=50)",
              fontsize=13,fontweight='bold')

for ax,xd,xl,corr,col,tag in [
    (ax3s[0],mc_skb,"Final σ_kβ (–)",  corr_kb,'purple',  'A'),
    (ax3s[1],mc_skr,"Final σ_kρ (–)",  corr_kr,'firebrick','B'),
    (ax3s[2],mc_sw, "Final σ_wind (m/s)",corr_w,'teal',   'C'),
]:
    ax.scatter(xd,mc_err,c=col,s=55,alpha=0.75,edgecolors='white')
    mf,bf=np.polyfit(xd,mc_err,1)
    xf=np.linspace(xd.min(),xd.max(),100)
    ax.plot(xf,mf*xf+bf,'k--',lw=1.5,label=f'r = {corr:.3f}')
    ax.set_xlabel(xl,fontsize=10); ax.set_ylabel("Landing Error (m)",fontsize=10)
    ax.set_title(f"{tag}) Pearson r = {corr:.3f}")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

fig3.tight_layout()
fig3.savefig("results/cov_analysis_fig3.png",dpi=150,bbox_inches='tight')
print("Figure 3 saved → cov_analysis_fig3.png")

plt.show(block=False)
plt.pause(30)   # show for 2 seconds
plt.close('all')

print("\n"+"="*60)
print("  SUBTASK 3 FINAL SUMMARY")
print("="*60)
print(f"  Nominal landing error           : {land_nom:.1f} m")
print(f"  k_beta=0.7 landing error        : {max(err_kbeta):.1f} m")
print(f"  Wind=+50 m/s landing error      : {err_wind[-1]:.1f} m")
print(f"  Under-tuned Q (×0.01) error     : {err_Qsweep[0]:.1f} m")
print(f"  Over-tuned  Q (×20)  error      : {err_Qsweep[-1]:.1f} m")
print(f"  MC mean/std/max error           : {mc_err.mean():.1f}/{mc_err.std():.1f}/{mc_err.max():.1f} m")
print(f"  Strongest corr. (σ vs landing)  : σ_kβ  r={corr_kb:.3f}")
print("="*60)


stop_time = time.time()

print(f"\nExecution Time to complete subtask 3: {stop_time - start_time:.2f} seconds")