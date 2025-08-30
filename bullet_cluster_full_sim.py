import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt  # Optional for plotting

# Constants
G0 = 4.3e-6  # Baseline G in kpc (km/s)^2 M_sun^{-1}
lambda_val = 2.63e-12  # Coupling strength in M_sun^{-1} kpc^{-1}
kappa = 0.0056  # Background coupling constant (minimal for subcluster)

# Parameters for Bullet Cluster subcluster
M_baryon = 2e14  # Total baryon mass in M_sun
sigma_gas = 100.0  # Gas distribution width in kpc
sigma_gal = 10.0  # Galaxy distribution width in kpc
gas_fraction = 0.8  # Gas mass fraction
gas_position = 0.0  # Gas peak position in kpc
gal_position = 200.0  # Galaxy peak position in kpc (lag)

# Observational approximate data for validation (positions in kpc, arbitrary density units for chi2)
obs_x = np.array([0, 200])  # Observed peaks: gas at 0, lens at ~200
obs_density = np.array([1.0, 1.0])  # Normalized peaks
obs_err = np.array([10, 10])  # Assumed position uncertainty in kpc

# Gaussian density profile
def rho_gauss(x, mu, sigma, M_frac):
    norm = M_frac * M_baryon / (sigma * np.sqrt(2 * np.pi))
    return norm * np.exp(-0.5 * ((x - mu) / sigma)**2)

# Total density rho_total(x) = rho_gas + rho_gal
def rho_total(x):
    rho_gas = rho_gauss(x, gas_position, sigma_gas, gas_fraction)
    rho_gal = rho_gauss(x, gal_position, sigma_gal, 1 - gas_fraction)
    return rho_gas + rho_gal

# Local I_local(x) approximation (1D along axis, full integral)
def I_local(x):
    def integrand(s):
        return rho_total(s) / np.abs(x - s)
    # Integrate over large range to approximate infinity
    return quad(integrand, x - 1000, x + 1000)[0]  # Adjust range for convergence

# Dynamic G(x)
def G_x(x, I_bg=0):
    I_tot = I_local(x) + kappa * I_bg
    return G0 * (1 + lambda_val * I_tot)

# Effective projected density Sigma_eff(x) for lensing (integrate along z)
def Sigma_eff(x):
    def integrand(z):
        r = np.sqrt(x**2 + z**2)  # 3D distance approximation
        rho_3d = rho_total(r)  # Assume isotropic for simplicity
        return G_x(r) * rho_3d
    return quad(integrand, -1000, 1000)[0]  # Projection along line-of-sight

# Simulation: Compute over range
x_range = np.linspace(-500, 500, 500)  # kpc along axis
rho_values = rho_total(x_range)
Sigma_eff_values = np.array([Sigma_eff(x) for x in x_range])

# Normalize for comparison
rho_values /= np.max(rho_values)
Sigma_eff_values /= np.max(Sigma_eff_values)

# Find peaks
gas_peak_idx = np.argmax(rho_values[:len(x_range)//2])
gas_peak = x_range[gas_peak_idx]
gal_peak_idx = np.argmax(rho_values[len(x_range)//2:]) + len(x_range)//2
gal_peak = x_range[gal_peak_idx]
lens_peak_idx = np.argmax(Sigma_eff_values)
lens_peak = x_range[lens_peak_idx]

# "Chi2-like" for peak positions (offset validation)
model_peaks = np.array([gas_peak, lens_peak])  # Gas and lens peaks
obs_peaks = np.array([0, 200])  # Observed gas and lens ~ galaxy
chi2 = np.sum(((obs_peaks - model_peaks)**2) / obs_err**2)
dof = len(obs_peaks) - 1  # Simplified
print("Gas peak position:", gas_peak, "kpc")
print("Galaxy peak position:", gal_peak, "kpc")
print("Lens mass peak position:", lens_peak, "kpc")
print("Offset (lens - gas):", lens_peak - gas_peak, "kpc")
print("Chi-squared-like for peaks:", chi2)
print("Chi2/dof:", chi2 / dof)

# Plot results
plt.figure(figsize=(10, 6))
plt.plot(x_range, rho_values, label='Baryon Density (Normalized)')
plt.plot(x_range, Sigma_eff_values, label='Effective Lens Density (Normalized)')
plt.xlabel('Position along collision axis (kpc)')
plt.ylabel('Normalized Density')
plt.legend()
plt.title('Bullet Cluster Simulation: Mass-Gas Separation')
plt.grid(True)
plt.show()