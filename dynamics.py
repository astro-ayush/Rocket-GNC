import numpy as np

from constant import (mu, R_E, J2,rho0, H,omega_E,m, S,C_D, C_L)

# Atmosphere model (exponential)
def density(r: float, k_rho:float) -> float:
    h = max(r - R_E, 0.0)
    rho = k_rho * np.exp(-h / H)
    return rho

# Gravity with J2 correction
def gravity(r: float, phi: float) -> float:
    g0 = mu / r**2
    j2_corr = 1.0 - 1.5 * J2 * (R_E / r)**2 * (3.0 * np.sin(phi)**2 - 1.0)
    gravity = g0 * j2_corr
    return gravity

def guidance_law(x, t):
    r, phi, lam, V, gamma, psi = x

    r_ref = R_E + 40e3        # shaping altitude reference (m)
    V_ref = 3000.0            # velocity reference (m/s)
    gamma_ref = np.radians(-5.0)  # desired terminal descent angle (rad)

    Kr = 1e-7  # altitude error gain
    Kv = 1e-4  # velocity error gain
    Kg = 5.0   # flight-path angle error gain

    gamma_cmd = gamma_ref + Kr*(r - r_ref) + Kv*(V - V_ref)

    e_gamma = gamma_cmd - gamma

    sigma = Kg * e_gamma

    # saturation 
    sigma = np.clip(sigma, -np.radians(70), np.radians(70))

    return sigma

# 3DOF Re-entry Dynamics (ECEF rotating Earth frame)
# Control: bank angle sigma

def dynamics(t, x, sigma):
    """
    State:
        x = [r, phi, lam, V, gamma, psi]

    Control:
        sigma = bank angle (rad)
    """

    r, phi, lam, V, gamma, psi = x

    # Trigonometric shortcuts
    sg = np.sin(gamma)
    cg = np.cos(gamma)
    sphi = np.sin(phi)
    cphi = np.cos(phi)
    spsi = np.sin(psi)
    cpsi = np.cos(psi)

    sS = np.sin(sigma)
    cS = np.cos(sigma)

    # Atmosphere & dynamic pressure 
    rho = density(r, rho0)
    q = 0.5 * rho * V**2

    # Aerodynamics 
    D = (q * S * C_D) / m
    L = (q * S * C_L) / m

    # Gravity 
    g = gravity(r, phi)

    # Kinematics
    r_dot = V * sg
    phi_dot = (V * cg * cpsi) / r
    lam_dot = (V * cg * spsi) / (r * cphi)

    
    # Velocity dynamics
    V_dot = (-D- g * sg+ omega_E**2 * r * cphi * (sg * cphi - cg * sphi * cpsi))
    
    # Flight-path angle dynamics
    gamma_dot = (
        (L * cS) / V
        + (V / r - g / V) * cg
        + 2.0 * omega_E * cphi * spsi
        + (omega_E**2 * r / V) * cphi * (cg * cphi + sg * sphi * cpsi)
    )

    # Heading angle dynamics 
    cg_safe = cg if abs(cg) > 1e-9 else 1e-9 * np.sign(cg if cg != 0 else 1)

    psi_dot = (
        (L * sS) / (V * cg_safe)
        + (V / r) * cg_safe * spsi * np.tan(phi)
        - 2.0 * omega_E * (sphi - cphi * cpsi * np.tan(gamma))
        + (omega_E**2 * r / (V * cg_safe)) * sphi * cphi * spsi
    )

    return np.array([r_dot, phi_dot, lam_dot, V_dot, gamma_dot, psi_dot])