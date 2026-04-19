import numpy as np

m = 2000.0
S = 8.0

C_D = np.arange(0.5, 0.9, 0.1)
C_L = np.arange(0.1, 0.6, 0.1)

results = []

for cd in C_D:
    for cl in C_L:

        beta = m / (S * cd)
        l_d = cl / cd

        results.append((float(cd), float(cl), beta, l_d))

# -----------------------------
# Pretty print (clean output)
# -----------------------------
for cd, cl, beta, ld in results:
    print(f"Pair (CD, CL): ({cd:.2f}, {cl:.2f})  | "
          f"Beta: {beta:.2f}  | L/D: {ld:.3f}")