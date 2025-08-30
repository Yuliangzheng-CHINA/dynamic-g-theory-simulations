import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad

# Constants
G0 = 4.3e-6  # Baseline G in kpc (km/s)^2 M_sun^{-1}
lambda_val = 2.63e-12  # Coupling strength in M_sun^{-1} kpc^{-1}
kappa = 0.0056  # Background coupling constant

# Observational data for DF44 (velocity dispersion)
sigma_obs = 41.0  # km/s
sigma_err = 5.0  # Assumed uncertainty
M_star = 1e8  # Stellar mass in M_sun (fixed from observations)
R_e = 4.6  # Effective radius in kpc (fixed)

# Background for Coma Cluster
M_bg = 1e15  # Background mass in M_sun
d_bg = 100.0  # Distance to background in kpc
I_bg = M_bg * d_bg

# Density profile (exponential for UDG)
def rho(r, rho_c, r0):
    return rho_c * np.exp(-r / r0)

# Enclosed mass M(<r)
def M_enclosed(r, rho_c, r0):
    def integrand(s):
        return 4 * np.pi * s**2 * rho(s, rho_c, r0)
    return quad(integrand, 0, r)[0]

# Local non-local integral I_local (1D radial approximation)
def I_local(r, rho_c, r0):
    def inner_integrand(s):
        return rho(s, rho_c, r0) / r * 4 * np.pi * s**2
    def outer_integrand(s):
        return rho(s, rho_c, r0) / (s - r) * 4 * np.pi * s**2 if s > r else 0
    inner = quad(inner_integrand, 0, r)[0]
    outer = quad(outer_integrand, r, r + 10 * r0)[0]  # Limit upper to 10*r0 to avoid inf divergence
    return inner + outer

# Dynamic G_eff (average over R_e)
def G_eff(rho_c, r0):
    # Average I_tot over R_e (10 points for approximation)
    r_points = np.linspace(0, R_e, 10)
    I_avg = np.mean([I_local(r, rho_c, r0) for r in r_points]) + kappa * I_bg
    return G0 * (1 + lambda_val * I_avg)

# Model sigma
def sigma_model(params):
    rho_c, r0 = params
    G = G_eff(rho_c, r0)
    return np.sqrt(G * M_star / (3 * R_e))

# Objective function for minimization (chi2-like for single point)
def objective(params):
    sigma_fit = sigma_model(params)
    return ((sigma_obs - sigma_fit) ** 2) / sigma_err ** 2

# Perform minimization
initial_guess = [1e7, 3.0]
result = minimize(objective, initial_guess, method='Nelder-Mead')

# Print fitted parameters
popt = result.x
print("Fitted central density rho_c:", popt[0], "M_sun / kpc^3")
print("Fitted scale radius r0:", popt[1], "kpc")

# Calculate model sigma and chi2
sigma_fit = sigma_model(popt)
chi2 = ((sigma_obs - sigma_fit) ** 2) / sigma_err ** 2
dof = 1 - len(popt)  # Simplified for single point
print("Chi-squared:", chi2)
print("Chi2/dof:", chi2 / dof if dof > 0 else chi2)