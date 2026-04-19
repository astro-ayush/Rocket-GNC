"""
ekf.py  -  Extended Kalman Filter for 3DOF Re-entry Navigation
"""

import numpy as np
from constant import (
    mu, R_E, J2, rho0, H, omega_E, m, S, C_D, C_L
)
from dynamics import density, gravity


# AUGMENTED DYNAMICS

def augmented_dynamics(t, x_aug, sigma):
    """
    Full 9-state augmented dynamics for EKF propagation.

    Navigation states evolve under physics (modified by k_beta, k_rho, w_wind).
    Augmented states are modeled as random-walk (zero derivative + process noise).

    Parameters
    ----------
    t      : float       – current time (s)
    x_aug  : ndarray(9)  – augmented state vector
    sigma  : float       – bank angle command (rad)

    Returns
    -------
    xdot : ndarray(9)
    """
    r, phi, lam, V, gamma, psi, k_beta, k_rho, w_wind = x_aug

    # Trig shortcuts 
    sg   = np.sin(gamma);  cg   = np.cos(gamma)
    sphi = np.sin(phi);    cphi = np.cos(phi)
    spsi = np.sin(psi);    cpsi = np.cos(psi)
    sS   = np.sin(sigma);  cS   = np.cos(sigma)

    cg_safe = cg if abs(cg) > 1e-9 else 1e-9 * np.sign(cg if cg != 0 else 1)

    # Augmented aerodynamics
    # k_beta scales the ballistic coefficient => scales drag and lift
    # k_rho  scales atmospheric density
    rho  = density(r, k_rho)
    q    = 0.5 * rho * (V - w_wind)**2   # wind modifies effective airspeed

    # Effective C_D, C_L scaled by ballistic coefficient factor
    # beta = m / (C_D * S)  =>  k_beta * beta means effective C_D = C_D / k_beta
    C_D_eff = C_D / k_beta
    C_L_eff = C_L / k_beta

    D = (q * S * C_D_eff) / m
    L = (q * S * C_L_eff) / m

    # Gravity 
    g = gravity(r, phi)

    # Kinematics 
    r_dot   = V * sg
    phi_dot = (V * cg * cpsi) / r
    lam_dot = (V * cg * spsi) / (r * cphi)

    #  Velocity 
    V_dot = (
        -D
        - g * sg
        + omega_E**2 * r * cphi * (sg * cphi - cg * sphi * cpsi)
    )

    # Flight-path angle 
    gamma_dot = (
        (L * cS) / V
        + (V / r - g / V) * cg
        + 2.0 * omega_E * cphi * spsi
        + (omega_E**2 * r / V) * cphi * (cg * cphi + sg * sphi * cpsi)
    )

    #  Heading
    psi_dot = (
        (L * sS) / (V * cg_safe)
        + (V / r) * cg_safe * spsi * np.tan(phi)
        - 2.0 * omega_E * (sphi - cphi * cpsi * np.tan(gamma))
        + (omega_E**2 * r / (V * cg_safe)) * sphi * cphi * spsi
    )

    # ── Augmented states: random-walk model (driven by process noise only) ────
    k_beta_dot = 0.0
    k_rho_dot  = 0.0
    w_wind_dot = 0.0

    return np.array([
        r_dot, phi_dot, lam_dot, V_dot, gamma_dot, psi_dot,
        k_beta_dot, k_rho_dot, w_wind_dot
    ])



# JACOBIAN  F = ∂f/∂x  (numerical, central differences)

def compute_F(t, x_aug, sigma, eps=None):
    """
    Numerical Jacobian of augmented dynamics w.r.t. state.
    Uses central finite differences for accuracy.

    Parameters
    ----------
    eps : array(9) or None  – perturbation sizes per state
                              (auto-selected if None)
    Returns
    -------
    F : ndarray(9,9)
    """
    n = len(x_aug)
    if eps is None:
        # State-appropriate perturbation sizes
        eps = np.array([10.0,    # r      (m)
                        1e-6,    # phi    (rad)
                        1e-6,    # lam    (rad)
                        0.1,     # V      (m/s)
                        1e-6,    # gamma  (rad)
                        1e-6,    # psi    (rad)
                        1e-4,    # k_beta (–)
                        1e-4,    # k_rho  (–)
                        0.01])   # w_wind (m/s)

    F = np.zeros((n, n))
    f0 = augmented_dynamics(t, x_aug, sigma)

    for i in range(n):
        x_p = x_aug.copy(); x_p[i] += eps[i]
        x_m = x_aug.copy(); x_m[i] -= eps[i]
        fp  = augmented_dynamics(t, x_p, sigma)
        fm  = augmented_dynamics(t, x_m, sigma)
        F[:, i] = (fp - fm) / (2.0 * eps[i])

    return F



# MEASUREMENT MODEL  h(x)  and  H = ∂h/∂x

def measurement_model(x_aug):
    """
    Measurement vector: GPS position (r, phi, lam) + speed (V).

    Returns
    -------
    z_pred : ndarray(4)
    """
    r, phi, lam, V = x_aug[0], x_aug[1], x_aug[2], x_aug[3]
    return np.array([r, phi, lam, V])


def compute_H(x_aug):
    """
    Analytical measurement Jacobian H = ∂h/∂x.
    Since h(x) = [r, phi, lam, V], H is simply the first 4 rows
    of the 9×9 identity matrix.

    Returns
    -------
    H : ndarray(4, 9)
    """
    H = np.zeros((4, 9))
    H[0, 0] = 1.0   # ∂r/∂r
    H[1, 1] = 1.0   # ∂phi/∂phi
    H[2, 2] = 1.0   # ∂lam/∂lam
    H[3, 3] = 1.0   # ∂V/∂V
    return H



# EXTENDED KALMAN FILTER CLASS

class ReentryEKF:
    """
    Extended Kalman Filter for 3DOF re-entry state estimation.

    Augmented state: x = [r, phi, lam, V, gamma, psi, k_beta, k_rho, w_wind]
    Measurement:     z = [r, phi, lam, V]

    Usage
    -----
    ekf = ReentryEKF(x0_est, P0, Q, R)
    x_est, P = ekf.predict(dt, sigma)
    x_est, P = ekf.update(z_meas)
    """

    def __init__(self, x0_est, P0, Q, R):
        """
        Parameters
        ----------
        x0_est : ndarray(9)   – initial state estimate
        P0     : ndarray(9,9) – initial covariance matrix
        Q      : ndarray(9,9) – process noise covariance
        R      : ndarray(4,4) – measurement noise covariance
        """
        self.x  = x0_est.copy()
        self.P  = P0.copy()
        self.Q  = Q.copy()
        self.R  = R.copy()
        self.n  = 9   # state dimension
        self.m  = 4   # measurement dimension
        self.t  = 0.0

    #  Prediction step
    def predict(self, dt, sigma):
        """
        Propagate state and covariance forward by dt seconds.

        Uses 4th-order Runge-Kutta for state propagation.
        Covariance: P = F*P*Fᵀ + Q  (linearised propagation)

        Parameters
        ----------
        dt    : float – time step (s)
        sigma : float – current bank angle command (rad)

        Returns
        -------
        x_pred : ndarray(9)
        P_pred : ndarray(9,9)
        """
        # RK4 state propagation 
        x = self.x
        t = self.t

        k1 = augmented_dynamics(t,          x,                sigma)
        k2 = augmented_dynamics(t + dt/2,   x + dt/2 * k1,   sigma)
        k3 = augmented_dynamics(t + dt/2,   x + dt/2 * k2,   sigma)
        k4 = augmented_dynamics(t + dt,     x + dt   * k3,   sigma)

        x_pred = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # Clamp k_beta and k_rho to physically meaningful range [0.1, 5.0]
        x_pred[6] = np.clip(x_pred[6], 0.1, 5.0)
        x_pred[7] = np.clip(x_pred[7], 0.1, 5.0)

        #  Jacobian at current state 
        F = compute_F(t, x, sigma)

        # Discrete-time state transition matrix (first-order) 
        Phi = np.eye(self.n) + F * dt

        # Covariance propagation
        P_pred = Phi @ self.P @ Phi.T + self.Q * dt

        # Enforce symmetry
        P_pred = 0.5 * (P_pred + P_pred.T)

        self.x = x_pred
        self.P = P_pred
        self.t = t + dt

        return self.x.copy(), self.P.copy()

    #  Update step 
    def update(self, z_meas):
        """
        Correct state estimate using GPS/IMU measurements.

        Parameters
        ----------
        z_meas : ndarray(4) – [r, phi, lam, V] measurement vector

        Returns
        -------
        x_upd : ndarray(9)
        P_upd : ndarray(9,9)
        """
        H = compute_H(self.x)

        # Innovation (measurement residual)
        z_pred  = measurement_model(self.x)
        innov   = z_meas - z_pred

        # Innovation covariance
        S_innov = H @ self.P @ H.T + self.R

        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S_innov)

        # State update
        self.x = self.x + K @ innov

        # Joseph form covariance update (numerically stable)
        I_KH   = np.eye(self.n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

        # Enforce symmetry
        self.P = 0.5 * (self.P + self.P.T)

        # Clamp augmented states
        self.x[6] = np.clip(self.x[6], 0.1, 5.0)
        self.x[7] = np.clip(self.x[7], 0.1, 5.0)

        return self.x.copy(), self.P.copy()

    @property
    def sigmas(self):
        """1-sigma standard deviations for all 9 states."""
        return np.sqrt(np.diag(self.P))



# NOISE COVARIANCE MATRICES

def build_noise_matrices():
    """
    Build process noise Q and measurement noise R matrices.

    Process noise Q  (9×9):
        Navigation states  – small model error
        k_beta             – slow variation (±20% over trajectory)
        k_rho              – slow variation (±15% over trajectory)
        w_wind             – moderate variation (wind gusts, σ ≈ 10 m/s)

    Measurement noise R  (4×4):
        GPS position    –  σ_r   = 10 m,    σ_phi = σ_lam = 10m/R_E rad
        Speed           –  σ_V   = 1 m/s

    Returns
    -------
    Q : ndarray(9,9)
    R : ndarray(4,4)
    """
    # Process noise standard deviations
    q_r     = 1.0       # m/s^0.5    position model noise
    q_phi   = 1e-7      # rad/s^0.5
    q_lam   = 1e-7      # rad/s^0.5
    q_V     = 0.5       # m/s^1.5   velocity model noise
    q_gamma = 1e-5      # rad/s^0.5
    q_psi   = 1e-5      # rad/s^0.5
    q_kbeta = 1e-4      # 1/s^0.5   slow parameter drift
    q_krho  = 1e-4      # 1/s^0.5   slow parameter drift
    q_wind  = 0.5       # m/s^1.5   wind gust noise

    q_vec = np.array([q_r, q_phi, q_lam, q_V, q_gamma, q_psi,
                      q_kbeta, q_krho, q_wind])
    Q = np.diag(q_vec**2)

    # Measurement noise standard deviations
    r_r   = 10.0             # m          GPS altitude noise
    r_phi = 10.0 / R_E       # rad        GPS lat noise (10 m on surface)
    r_lam = 10.0 / R_E       # rad        GPS lon noise
    r_V   = 1.0              # m/s        IMU speed noise

    R = np.diag([r_r**2, r_phi**2, r_lam**2, r_V**2])

    return Q, R


def build_initial_covariance():
    """
    Initial estimation uncertainty P0.

    Reflects realistic navigation uncertainty at entry interface:
        Position  : ±100 m  (3σ GPS at entry)
        Velocity  : ±5 m/s
        Angles    : ±0.1 deg
        k_beta    : ±20%  (1σ = 0.067 * 3 ≈ 0.2)
        k_rho     : ±15%  (1σ = 0.05  * 3 ≈ 0.15)
        w_wind    : ±50 m/s (1σ ≈ 17 m/s at entry)
    """
    p_r     = (100.0 / 3)**2            # m²
    p_phi   = (np.radians(0.1)/3)**2    # rad²
    p_lam   = (np.radians(0.1)/3)**2    # rad²
    p_V     = (5.0 / 3)**2              # m²/s²
    p_gamma = (np.radians(0.1)/3)**2    # rad²
    p_psi   = (np.radians(0.5)/3)**2    # rad²
    p_kbeta = (0.20 / 3)**2             # –
    p_krho  = (0.15 / 3)**2             # –
    p_wind  = (50.0 / 3)**2             # m²/s²

    return np.diag([p_r, p_phi, p_lam, p_V, p_gamma, p_psi,
                    p_kbeta, p_krho, p_wind])
