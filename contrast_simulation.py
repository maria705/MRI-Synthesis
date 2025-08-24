import numpy as np  # For numerical computations
import matplotlib.pyplot as plt  # For plotting and visualization

# Constants
gamma = 42.577e6  # Gyromagnetic constant for hydrogen nuclei in Hz/T
B0_range = np.arange(0.5, 9.5, 0.5)  # Magnetic field strength values from 0.5 T to 9 T
TE_range = np.arange(0, 200.4, 0.4)  # Echo time (TE) values from 0 ms to 200 ms in 0.4 ms increments

# Parameters for T1 computation (relaxation times)
T1_params = {
    'WM': {  # White Matter
        'alpha': 0.00071,
        'beta': 0.382,
        'delta': lambda B0: ((2 * B0) + 18) * 0.001
    },
    'GM': {  # Gray Matter
        'alpha': 0.00116,
        'beta': 0.376,
        'delta': lambda B0: ((5 * B0) + 54) * 0.001
    },
    'CSF': {  # Cerebrospinal Fluid
        'alpha': 4.329,
        'beta': 0,
        'delta': lambda B0: 0.2
    }
}

# Parameters for T2* computation
T2_params = {
    'WM': {  # White Matter
        'alpha': 0.090,
        'beta': 0.142,
        'delta': lambda B0: (1.5 * B0) * 0.001
    },
    'GM': {  # Gray Matter
        'alpha': 0.064,
        'beta': 0.132,
        'delta': lambda B0: (1.5 * B0) * 0.001
    },
    'CSF': {  # Cerebrospinal Fluid
        'alpha': 0.1,
        'beta': 0,
        'delta': lambda B0: 0.003
    }
}

# Function to compute relaxation times (T1 or T2*)
def compute_relaxation(B0_range, params):
    """
    Compute relaxation times for tissues based on B0 (magnetic field strength).

    Args:
        B0_range (numpy.ndarray): Array of magnetic field strengths in Tesla.
        params (dict): Parameters for relaxation time computation (alpha, beta, delta).

    Returns:
        dict: Relaxation times for each tissue type.
    """
    results = {}
    for tissue, values in params.items():
        results[tissue] = [
            values['alpha'] * (gamma * B0)**values['beta'] + values['delta'](B0) 
            for B0 in B0_range
        ]
    return results

# Compute T1 and T2* relaxation times
T1_values = compute_relaxation(B0_range, T1_params)
T2_values = compute_relaxation(B0_range, T2_params)

# Convert relaxation times to milliseconds
T1_values_ms = {tissue: [val * 1000 for val in values] for tissue, values in T1_values.items()}
T2_values_ms = {tissue: [val * 1000 for val in values] for tissue, values in T2_values.items()}

# Signal intensity as a function of TE and T2* relaxation time
def signal_intensity_TE(TE, T2_star):
    """
    Compute signal intensity for a given TE and T2*.

    Args:
        TE (float or numpy.ndarray): Echo time in ms.
        T2_star (float): T2* relaxation time in ms.

    Returns:
        numpy.ndarray: Signal intensity values.
    """
    return np.exp(-TE / T2_star)

# Compute contrast between two tissues
def compute_contrast(TE_range, T2_1, T2_2):
    """
    Compute contrast between two tissues as a function of TE.

    Args:
        TE_range (numpy.ndarray): Array of TE values in ms.
        T2_1 (float): T2* relaxation time of the first tissue in ms.
        T2_2 (float): T2* relaxation time of the second tissue in ms.

    Returns:
        numpy.ndarray: Contrast values as a function of TE.
    """
    S_1 = signal_intensity_TE(TE_range, T2_1)
    S_2 = signal_intensity_TE(TE_range, T2_2)
    C_TE = np.abs(S_1 - S_2)  # Compute absolute difference in signal intensities
    return C_TE

# Simulate contrast for all tissue pairs at a given B0 value
def simulate_contrast(B0_index, TE_range, T2_values_ms):
    """
    Simulate contrast between all tissue pairs for a given B0 value.

    Args:
        B0_index (int): Index of the B0 value.
        TE_range (numpy.ndarray): Array of TE values in ms.
        T2_values_ms (dict): T2* relaxation times for tissues in ms.

    Returns:
        dict: Contrast values for all tissue pairs.
    """
    contrasts = {}
    tissues = list(T2_values_ms.keys())
    for i, tissue1 in enumerate(tissues):
        for j, tissue2 in enumerate(tissues):
            if i < j:  # Only compute for distinct pairs
                C_TE = compute_contrast(
                    TE_range,
                    T2_values_ms[tissue1][B0_index],
                    T2_values_ms[tissue2][B0_index]
                )
                contrasts[f"{tissue1} vs {tissue2}"] = C_TE
    return contrasts

# Plot contrast for a specific B0 value
def plot_contrast(B0_index, TE_range, contrasts, B0_value):
    """
    Plot contrast as a function of TE for a specific B0 value.

    Args:
        B0_index (int): Index of the B0 value.
        TE_range (numpy.ndarray): Array of TE values in ms.
        contrasts (dict): Contrast values for tissue pairs.
        B0_value (float): Magnetic field strength in Tesla.
    """
    plt.figure(figsize=(10, 6))
    for pair, C_TE in contrasts.items():
        plt.plot(TE_range, C_TE, label=pair)  # Plot contrast curve for each pair
        # Highlight optimal TE for maximum contrast
        optimal_TE_index = np.argmax(C_TE)
        optimal_TE = TE_range[optimal_TE_index]
        plt.axvline(x=optimal_TE, linestyle="--", label=f"Optimal TE ({pair}) = {optimal_TE:.1f} ms")
    plt.title(f"Contrast vs TE for B0 = {B0_value} T")  # Add plot title
    plt.xlabel("TE (ms)")  # X-axis label
    plt.ylabel("Contrast (C_TE)")  # Y-axis label
    plt.legend()  # Add legend
    plt.grid(True)  # Add grid lines
    plt.show()  # Render the plot

# Simulate and plot contrast for all B0 values
for B0_index, B0_value in enumerate(B0_range):
    contrasts = simulate_contrast(B0_index, TE_range, T2_values_ms)
    plot_contrast(B0_index, TE_range, contrasts, B0_value)
