# Earth constants
mu      = 3.986004418e14   # gravitational parameter  (m³/s²)
R_E     = 6371e3     # mean Earth radius         (m)
J2      = 1.08263e-3       # second zonal harmonic     (–)
omega_E = 7.2921150e-5     # Earth rotation rate       (rad/s)
 
# Atmosphere (exponential model)
rho0 = 1.225               # sea-level density         (kg/m³)
H    = 7500.0             # scale height              (m)  (Typical Approximation 7-8.5 km)
 
# Vehicle – realistic ballistic coefficient β ≈ 500 kg/m²
m   = 2000.0               # mass                      (kg)
S   = 8.0                  # reference area            (m²)(small capsule 8-12m2)
C_D = 0.8                  # drag coefficient          (–)(Blunt body assumption 0.3 - 1.5)
C_L = 0.3                 # lift coefficient          (–)(Blunt body assumption 0.3 - 1.5)