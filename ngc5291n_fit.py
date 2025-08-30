import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad

# Constants
G0 = 4.3e-6  # Baseline G in kpc (km/s)^2 M_sun^{-1}
lambda_val = 2.63e-12  # Coupling strength in M_sun^{-1} kpc^{-1}
kappa = 0.0056  # Background coupling constant

# Observational data for NGC 5291N (approximate flat curve)
r_data = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])  # Radius in kpc
v_data = np.array([10, 25, 40, 50, 60, 70, 75, 80, 85, 90])  # Velocity in km/s
v_err = np.ones_like(v_data) * 10  # Assumed uncertainty in km/s

# Background for NGC 5291 system
M_bg = 1e11  # Background mass in M_sun
d_bg = 114.0  # Distance to background in kpc
I_bg = M_bg * d_bg

# Density profile (exponential)
def rho(r, rho_c, r0):
    return rho_c * np.exp(-r / r0)

# Enclosed mass M(<r) - scalar version
def M_enclosed_scalar(r, rho_c, r0):
    def integrand(s):
        return 4 * np.pi * s**2 * rho(s, rho_c, r0)
    return quad(integrand, 0, r)[0]

# Vectorized M_enclosed
M_enclosed = np.vectorize(M_enclosed_scalar, otypes=[float])

# Local non-local integral I_local - scalar version
def I_local_scalar(r, rho_c, r0):
    def inner_integrand(s):
        return rho(s, rho_c, r0) / r * 4 * np.pi * s**2
    def outer_integrand(s):
        if s > r:
            return rho(s, rho_c, r0) / (s - r) * 4 * np.pi * s**2
        return 0
    inner = quad(inner_integrand, 0, r)[0]
    outer = quad(outer_integrand, r, np.inf)[0]
    return inner + outer

# Vectorized I_local
I_local = np.vectorize(I_local_scalar, otypes=[float])

# Dynamic G(r)
def G_r(r, rho_c, r0):
    I_tot = I_local(r, rho_c, r0) + kappa * I_bg
    return G0 * (1 + lambda_val * I_tot)

# Model velocity v(r)
def v_model(r, rho_c, r0):
    M = M_enclosed(r, rho_c, r0)
    G = G_r(r, rho_c, r0)
    return np.sqrt(G * M / r)

# Chi-squared calculation function
def calculate_chi2(v_obs, v_model, v_err):
    return np.sum(((v_obs - v_model)**2) / v_err**2)

# Perform fitting
popt, pcov = curve_fit(v_model, r_data, v_data, p0=[4e7, 3.0], sigma=v_err)

# Print fitted parameters
print("Fitted central density rho_c:", popt[0], "M_sun / kpc^3")
print("Fitted scale radius r0:", popt[1], "kpc")

# Calculate model velocities and chi2
v_fit = v_model(r_data, *popt)
dof = len(r_data) - len(popt)
chi2 = calculate_chi2(v_data, v_fit, v_err)
print("Chi-squared:", chi2)
print("Chi2/dof:", chi2 / dof)