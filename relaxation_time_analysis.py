import numpy as np  # For numerical operations
import matplotlib.pyplot as plt  # For plotting and visualization

# Constants
gamma = 42.577e6  # Gyromagnetic ratio in Hz/T for hydrogen
B0_range = np.arange(0.5, 9.5, 0.5)  # Magnetic field strength values from 0.5T to 9T with 0.5T steps

# Parameters for T1 computation
T1_params = {
    'WM': {  # White Matter
        'alpha': 0.00071,  # Scaling factor for T1
        'beta': 0.382,  # Exponent for B0 dependence
        'delta': lambda B0: ((2 * B0) + 18) * 0.001  # Offset term dependent on B0
    },
    'GM': {  # Gray Matter
        'alpha': 0.00116,  # Scaling factor for T1
        'beta': 0.376,  # Exponent for B0 dependence
        'delta': lambda B0: ((5 * B0) + 54) * 0.001  # Offset term dependent on B0
    },
    'CSF': {  # Cerebrospinal Fluid
        'alpha': 4.329,  # Scaling factor for T1
        'beta': 0,  # No dependence on B0
        'delta': lambda B0: 0.2  # Constant offset for CSF
    }
}

# Parameters for T2* computation
T2_params = {
    'WM': {  # White Matter
        'alpha': 0.090,  # Scaling factor for T2*
        'beta': 0.142,  # Exponent for B0 dependence
        'delta': lambda B0: (1.5 * B0) * 0.001  # Offset term dependent on B0
    },
    'GM': {  # Gray Matter
        'alpha': 0.064,  # Scaling factor for T2*
        'beta': 0.132,  # Exponent for B0 dependence
        'delta': lambda B0: (1.5 * B0) * 0.001  # Offset term dependent on B0
    },
    'CSF': {  # Cerebrospinal Fluid
        'alpha': 0.1,  # Scaling factor for T2*
        'beta': 0,  # No dependence on B0
        'delta': lambda B0: 0.003  # Constant offset for CSF
    }
}

# Function to compute relaxation times (T1 or T2*)
def compute_relaxation(B0_range, params):
    """
    Compute relaxation times (T1 or T2*) for tissues based on magnetic field strength.

    Args:
        B0_range (numpy.ndarray): Array of magnetic field strengths (B0) in Tesla
        params (dict): Parameters for relaxation time calculation (alpha, beta, delta)

    Returns:
        dict: Relaxation times for each tissue type as a dictionary
    """
    results = {}
    for tissue, values in params.items():
        results[tissue] = [
            values['alpha'] * (gamma * B0)**values['beta'] + values['delta'](B0) 
            for B0 in B0_range  # Compute relaxation time for each B0 value
        ]
    return results

# Compute T1 and T2* relaxation times
T1_values = compute_relaxation(B0_range, T1_params)  # T1 relaxation times
T2_values = compute_relaxation(B0_range, T2_params)  # T2* relaxation times

# Convert relaxation times to milliseconds for better readability
T1_values_ms = {tissue: [val * 1000 for val in values] for tissue, values in T1_values.items()}
T2_values_ms = {tissue: [val * 1000 for val in values] for tissue, values in T2_values.items()}

# Function to plot relaxation times against B0
def plot_relaxation(B0_range, relaxation_values, title, ylabel):
    """
    Plot relaxation times against magnetic field strength (B0) for all tissues.

    Args:
        B0_range (numpy.ndarray): Array of magnetic field strengths (B0) in Tesla
        relaxation_values (dict): Relaxation times for each tissue type
        title (str): Title of the plot
        ylabel (str): Label for the y-axis
    """
    plt.figure(figsize=(8, 6))  # Set plot size
    for tissue, values in relaxation_values.items():
        plt.plot(B0_range, values, label=tissue)  # Line plot for each tissue
    plt.title(title)  # Add plot title
    plt.xlabel('B0 (T)')  # X-axis label
    plt.ylabel(ylabel)  # Y-axis label
    plt.legend()  # Add legend
    plt.grid(True)  # Add grid for better readability
    plt.show()  # Render the plot

# Function to plot relaxation times with scatter points
def plot_tissue_relaxation(B0_range, relaxation_values, title, ylabel):
    """
    Plot relaxation times against magnetic field strength (B0) with scatter points for clarity.

    Args:
        B0_range (numpy.ndarray): Array of magnetic field strengths (B0) in Tesla
        relaxation_values (dict): Relaxation times for each tissue type
        title (str): Title of the plot
        ylabel (str): Label for the y-axis
    """
    plt.figure(figsize=(8, 6))  # Set plot size
    for tissue in relaxation_values.keys():
        plt.plot(B0_range, relaxation_values[tissue], label=tissue)  # Line plot
        plt.scatter(B0_range, relaxation_values[tissue])  # Add scatter points
    plt.title(title)  # Add plot title
    plt.xlabel('B0 (T)')  # X-axis label
    plt.ylabel(ylabel)  # Y-axis label
    plt.legend()  # Add legend
    plt.grid(True)  # Add grid for better readability
    plt.show()  # Render the plot

# Generate all plots
plot_relaxation(B0_range, T1_values_ms, 'T1 Relaxation Times vs B0', 'T1 (ms)')
plot_relaxation(B0_range, T2_values_ms, 'T2* Relaxation Times vs B0', 'T2* (ms)')
plot_tissue_relaxation(B0_range, T1_values_ms, 'T1 Relaxation Times by Tissue', 'T1 (ms)')
plot_tissue_relaxation(B0_range, T2_values_ms, 'T2* Relaxation Times by Tissue', 'T2* (ms)')
