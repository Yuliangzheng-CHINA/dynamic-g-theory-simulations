import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad

# Constants
G0 = 4.3e-6  # Baseline G in kpc (km/s)^2 M_sun^{-1}
lambda_val = 2.63e-12  # Coupling strength in M_sun^{-1} kpc^{-1}
kappa = 0.0056  # Background coupling constant

# Observational data for Milky Way (approximate rotation curve)
r_data = np.array([1, 2, 4, 6, 8, 10, 12, 15, 20, 25])  # Radius in kpc
v_data = np.array([100, 150, 200, 215, 220, 220, 218, 215, 210, 200])  # Velocity in km/s
v_err = np.ones_like(v_data) * 5  # Assumed uncertainty in km/s

# Density profile (exponential for disk approximation)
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
        return rho(s, rho_c, r0) / r * 4 * np.pi * s**2  # Simplified for r > s ~0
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
def G_r(r, rho_c, r0, I_bg=0):
    I_tot = I_local(r, rho_c, r0) + kappa * I_bg
    return G0 * (1 + lambda_val * I_tot)

# Model velocity v(r)
def v_model(r, rho_c, r0, I_bg=0):
    M = M_enclosed(r, rho_c, r0)
    G = G_r(r, rho_c, r0, I_bg)
    return np.sqrt(G * M / r)

# Chi-squared calculation function (for post-fit evaluation)
def calculate_chi2(v_obs, v_model, v_err):
    return np.sum(((v_obs - v_model)**2) / v_err**2)

# Perform fitting
popt, pcov = curve_fit(v_model, r_data, v_data, p0=[1e8, 5.0], sigma=v_err)

# Print fitted parameters
print("Fitted central density rho_c:", popt[0], "M_sun / kpc^3")
print("Fitted scale radius r0:", popt[1], "kpc")

# Calculate model velocities and chi2
v_fit = v_model(r_data, *popt)
dof = len(r_data) - len(popt)
chi2 = calculate_chi2(v_data, v_fit, v_err)
print("Chi-squared:", chi2)
print("Chi2/dof:", chi2 / dof)