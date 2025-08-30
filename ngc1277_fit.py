import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad

# Constants
G0 = 4.3e-6  # Baseline G in kpc (km/s)^2 M_sun^{-1}
lambda_val = 2.63e-12  # Coupling strength in M_sun^{-1} kpc^{-1}
kappa = 0.0056  # Background coupling constant

# Observational data for NGC 1277 (approximate rotation curve)
r_data = np.array([0.06, 0.22, 0.39, 0.55, 0.71, 0.89, 1.05, 1.22, 1.38, 1.55, 1.72, 2.38, 2.88, 3.71, 9.01])  # Radius in kpc
v_data = np.array([28, 69, 145, 192, 208, 223, 243, 261, 261, 259, 270, 311, 280, 258, 235])  # Velocity in km/s
v_err = np.ones_like(v_data) * 15  # Assumed uncertainty in km/s

# Black hole mass (point mass at center)
M_BH = 1e8  # M_sun (fitted to lower limit)

# Background for Perseus Cluster
M_bg = 1e15  # Background mass in M_sun
d_bg = 67.0  # Distance to background in kpc
I_bg = M_bg * d_bg

# Density profile (exponential)
def rho(r, rho_c, r0):
    return rho_c * np.exp(-r / r0)

# Enclosed mass M(<r) including BH
def M_enclosed(r, rho_c, r0):
    def integrand(s):
        return 4 * np.pi * s**2 * rho(s, rho_c, r0)
    M_stellar = quad(integrand, 0, r)[0]
    return M_stellar + M_BH

# Local non-local integral I_local (1D radial approximation, including BH ~ M_BH / r)
def I_local(r, rho_c, r0):
    def inner_integrand(s):
        return rho(s, rho_c, r0) / r * 4 * np.pi * s**2
    def outer_integrand(s):
        return rho(s, rho_c, r0) / (s - r) * 4 * np.pi * s**2 if s > r else 0
    inner = quad(inner_integrand, 0, r)[0]
    outer = quad(outer_integrand, r, np.inf)[0]
    I_BH = M_BH / r
    return inner + outer + I_BH

# Dynamic G(r)
def G_r(r, rho_c, r0):
    I_tot = I_local(r, rho_c, r0) + kappa * I_bg
    return G0 * (1 + lambda_val * I_tot)

# Model velocity v(r)
def v_model(r, rho_c, r0):
    M = M_enclosed(r, rho_c, r0)
    G = G_r(r, rho_c, r0)
    return np.sqrt(G * M / r)

# Chi-squared calculation
def calculate_chi2(v_obs, v_model, v_err):
    return np.sum(((v_obs - v_model)**2) / v_err**2)

# Perform fitting
popt, pcov = curve_fit(v_model, r_data, v_data, p0=[6e9, 0.7], sigma=v_err)

# Print fitted parameters
print("Fitted central density rho_c:", popt[0], "M_sun / kpc^3")
print("Fitted scale radius r0:", popt[1], "kpc")

# Calculate model velocities and chi2
v_fit = v_model(r_data, *popt)
dof = len(r_data) - len(popt)
chi2 = calculate_chi2(v_data, v_fit, v_err)
print("Chi-squared:", chi2)
print("Chi2/dof:", chi2 / dof)

# Optional plot
# import matplotlib.pyplot as plt
# plt.errorbar(r_data, v_data, yerr=v_err, fmt='o', label='Observations')
# plt.plot(r_data, v_fit, label='Model Fit')
# plt.xlabel('Radius (kpc)')
# plt.ylabel('Velocity (km/s)')
# plt.legend()
# plt.show()