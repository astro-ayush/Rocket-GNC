import numpy as np
from constant import R_E

def guidance_law(x_est):

    r     = x_est[0]
    V     = x_est[3]
    gamma = x_est[4]

    # Reference trajectory shaping 
    r_ref     = R_E + 40e3       # shaping altitude reference (m)
    V_ref     = 3000.0           # velocity reference (m/s)
    gamma_ref = np.radians(-5.0) 

    # Gains 
    K_r     = 1e-7    # altitude error gain
    K_V     = 1e-4    # velocity error gain
    K_gamma = 5.0     # flight-path angle error gain

    # Reference gamma command from altitude and velocity errors 
    gamma_cmd = gamma_ref + K_r * (r - r_ref) + K_V * (V - V_ref)

    # Bank angle from gamma tracking error 
    sigma = K_gamma * (gamma_cmd - gamma)

    # Saturation 
    sigma = np.clip(sigma, -np.radians(70.0), np.radians(70.0))

    return sigma
