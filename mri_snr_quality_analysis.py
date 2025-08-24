import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from skimage import filters

# Constants
gamma = 42.577e6  # Gyromagnetic constant in Hz/T
B0_range = np.arange(0.5, 9.5, 0.5)  # Magnetic field strength from 0.5 to 9 T
TE_range = np.arange(0, 200.4, 0.4)  # TE values from 0 to 200 ms

# Parameters for T1 computation
T1_params = {
    'WM': {'alpha': 0.00071, 'beta': 0.382, 'delta': lambda B0: ((2 * B0) + 18) * 0.001},
    'GM': {'alpha': 0.00116, 'beta': 0.376, 'delta': lambda B0: ((5 * B0) + 54) * 0.001},
    'CSF': {'alpha': 4.329, 'beta': 0, 'delta': lambda B0: 0.2}  # δ = 0.2 for CSF
}

# Parameters for T2* computation
T2_params = {
    'WM': {'alpha': 0.090, 'beta': 0.142, 'delta': lambda B0: (1.5 * B0) * 0.001},
    'GM': {'alpha': 0.064, 'beta': 0.132, 'delta': lambda B0: (1.5 * B0) * 0.001},
    'CSF': {'alpha': 0.1, 'beta': 0, 'delta': lambda B0: 0.003}
}

def compute_relaxation(B0_range, params):
    """Compute T1 or T2* relaxation times for different tissues."""
    results = {}
    for tissue, values in params.items():
        results[tissue] = [
            values['alpha'] * (gamma * B0)**values['beta'] + values['delta'](B0) 
            for B0 in B0_range
        ]
    return results

def compute_bandwidth(TE_range, DeadTime=3e-3):
    """Compute bandwidth (BW) for a range of TE values."""
    TE_seconds = TE_range / 1000  # Convert TE to seconds
    BW = 1 / (2 * TE_seconds - DeadTime)
    return BW

def signal_intensity_TE(TE, T2_star):
    """Calculate signal intensity for given TE and T2* values."""
    return np.exp(-TE / T2_star)

def signal_intensity_flip_angle(TR, T1, flip_angles):
    """Compute signal intensity as a function of flip angle for T1-weighted scans."""
    radians = np.radians(flip_angles)
    numerator = (1 - np.exp(-TR / T1)) * np.sin(radians)
    denominator = 1 - np.cos(radians) * np.exp(-TR / T1)
    return numerator / denominator

def ernst_angle(TR, T1):
    """Compute the Ernst angle for a T2*-weighted scan."""
    return np.degrees(np.arccos(np.exp(-TR / T1)))

def compute_contrast(TE_range, T2_1, T2_2):
    """Compute contrast between two tissues."""
    S_1 = signal_intensity_TE(TE_range, T2_1)
    S_2 = signal_intensity_TE(TE_range, T2_2)
    return np.abs(S_1 - S_2)

def compute_snr(B0, BW, TR, TE, T1, T2_star, flip_angle):
    """Compute SNR for a tissue based on the given parameters."""
    radians = np.radians(flip_angle)
    numerator = (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) * np.exp(-TE / T2_star) * (1 - np.exp(-TR / T1))
    denominator = 1 - np.cos(radians) * np.exp(-TR / T1)
    return numerator / denominator

def get_optimal_parameters(B0_index, TE_range, T2_values_ms, T1_values_ms):
    """Get optimal TE, TR, and flip angle based on tissue contrast and Ernst angle calculations."""
    # Calculate contrasts to find optimal TE
    contrasts = {}
    tissues = list(T2_values_ms.keys())
    for i, tissue1 in enumerate(tissues):
        for j, tissue2 in enumerate(tissues):
            if i < j:
                C_TE = compute_contrast(
                    TE_range,
                    T2_values_ms[tissue1][B0_index],
                    T2_values_ms[tissue2][B0_index]
                )
                contrasts[f"{tissue1} vs {tissue2}"] = C_TE
    
    # Find optimal TE
    optimal_TEs = []
    for contrast in contrasts.values():
        optimal_TE_index = np.argmax(contrast)
        optimal_TEs.append(TE_range[optimal_TE_index])
    optimal_TE = np.mean(optimal_TEs)
    
    # Calculate TR (using T1-weighted value)
    TR = 800
    
    # Calculate Ernst angles for each tissue
    ernst_angles = {}
    for tissue, T1_values in T1_values_ms.items():
        ernst_angles[tissue] = ernst_angle(TR, T1_values[B0_index])
    
    # Use average Ernst angle
    optimal_flip_angle = np.mean(list(ernst_angles.values()))
    
    # Calculate bandwidth based on optimal TE
    BW = compute_bandwidth(TE_range)[np.where(TE_range >= optimal_TE)[0][0]]
    
    return optimal_TE, TR, optimal_flip_angle, BW

def plot_contrast_and_bandwidth(B0_index, TE_range, contrasts, B0_value, DeadTime=3e-3):
    """Plot contrast (C_TE) and bandwidth (BW) for a given B0 index."""
    BW = compute_bandwidth(TE_range, DeadTime)
    
    plt.figure(figsize=(15, 6))
    
    # Plot contrast (C_TE)
    plt.subplot(1, 2, 1)
    for pair, C_TE in contrasts.items():
        plt.plot(TE_range, C_TE, label=pair)
        optimal_TE_index = np.argmax(C_TE)
        optimal_TE = TE_range[optimal_TE_index]
        plt.axvline(x=optimal_TE, linestyle="--", alpha=0.5,
                   label=f"Optimal TE ({pair}) = {optimal_TE:.1f} ms")
    
    plt.title(f"Contrast vs TE for B0 = {B0_value} T")
    plt.xlabel("TE (ms)")
    plt.ylabel("Contrast (C_TE)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    
    # Plot bandwidth (BW)
    plt.subplot(1, 2, 2)
    plt.plot(TE_range, BW, label="Bandwidth (BW)")
    plt.title("Bandwidth vs TE")
    plt.xlabel("TE (ms)")
    plt.ylabel("Bandwidth (Hz)")
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()

def plot_flip_angle_contrast_and_ernst(TR, T1_values, flip_angles, T1_range):
    """Plot flip angle contrast and Ernst angle for tissues."""
    # Compute contrast for all tissue pairs
    tissues = list(T1_values.keys())
    contrasts = {}
    for i, tissue1 in enumerate(tissues):
        for j, tissue2 in enumerate(tissues):
            if i < j:
                S1 = signal_intensity_flip_angle(TR, T1_values[tissue1], flip_angles)
                S2 = signal_intensity_flip_angle(TR, T1_values[tissue2], flip_angles)
                contrasts[f"{tissue1} vs {tissue2}"] = np.abs(S1 - S2)
    
    plt.figure(figsize=(12, 6))
    for pair, contrast in contrasts.items():
        plt.plot(flip_angles, contrast, label=f"Contrast ({pair})")
        optimal_flip_index = np.argmax(contrast)
        optimal_flip_angle = flip_angles[optimal_flip_index]
        plt.axvline(x=optimal_flip_angle, linestyle="--", alpha=0.5,
                    label=f"Optimal Flip Angle ({pair}) = {optimal_flip_angle:.2f}°")
    plt.title("Contrast vs Flip Angle (T1-Weighted Scan)")
    plt.xlabel("Flip Angle (°)")
    plt.ylabel("Contrast")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Ernst angle plots
    plt.figure(figsize=(10, 6))
    colors = {'WM': 'blue', 'GM': 'red', 'CSF': 'green'}
    
    ernst_angles = [ernst_angle(TR, T1) for T1 in T1_range]
    plt.plot(T1_range, ernst_angles, 'k--', label='Ernst Angle', alpha=0.5)
    
    for tissue, T1_value in T1_values.items():
        ernst = ernst_angle(TR, T1_value)
        plt.plot(T1_value, ernst, 'o', color=colors[tissue], markersize=10,
                label=f"{tissue} (T1={T1_value:.1f}ms, Ernst={ernst:.1f}°)")
        plt.axvline(x=T1_value, color=colors[tissue], linestyle=':', alpha=0.3)
        plt.axhline(y=ernst, color=colors[tissue], linestyle=':', alpha=0.3)

    plt.title(f"Ernst Angle vs T1 (TR={TR}ms)")
    plt.xlabel("T1 (ms)")
    plt.ylabel("Ernst Angle (°)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def generate_snr_maps(patient_data, B0_range, T1_values_ms, T2_values_ms, slice_num=90):
    """Generate SNR maps for all B0 values for a given patient."""
    width, height, _ = patient_data.shape
    snr_maps = np.zeros((len(B0_range), width, height))
    
    # Calculate tissue-specific SNR results
    snr_results = {tissue: np.zeros(len(B0_range)) for tissue in T1_values_ms.keys()}
    
    # Extract slice 90
    slice_data = patient_data[:, :, slice_num]
    
    # Normalize slice data
    slice_data_norm = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
    
    for b_idx, B0 in enumerate(B0_range):
        # Get optimal parameters for current B0
        TE, TR, flip_angle, BW = get_optimal_parameters(b_idx, TE_range, T2_values_ms, T1_values_ms)
        
        # Calculate SNR for each tissue
        for tissue in T1_values_ms.keys():
            T1 = T1_values_ms[tissue][b_idx]
            T2_star = T2_values_ms[tissue][b_idx]
            radians = np.radians(flip_angle)
            
            snr = (
                (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) *
                np.exp(-TE / T2_star) * (1 - np.exp(-TR / T1)) /
                (1 - np.cos(radians) * np.exp(-TR / T1))
            )
            snr_results[tissue][b_idx] = snr
        
        # For the SNR maps, use average tissue parameters
        avg_T1 = np.mean([T1_values_ms[tissue][b_idx] for tissue in T1_values_ms.keys()])
        avg_T2_star = np.mean([T2_values_ms[tissue][b_idx] for tissue in T2_values_ms.keys()])
        
        # Calculate average SNR map
        snr_map = (
            (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) *
            np.exp(-TE / avg_T2_star) * (1 - np.exp(-TR / avg_T1)) /
            (1 - np.cos(radians) * np.exp(-TR / avg_T1))
        ) * slice_data_norm
        
        snr_maps[b_idx] = snr_map
    
    return snr_maps, snr_results


def plot_snr_vs_b0(B0_range, snr_results, patient_num):
    """Plot SNR vs B0 for all tissues."""
    plt.figure(figsize=(10, 6))
    colors = {'WM': 'blue', 'GM': 'red', 'CSF': 'green'}
    
    for tissue, snr_values in snr_results.items():
        plt.plot(B0_range, snr_values, color=colors[tissue], 
                label=f"SNR ({tissue})", linewidth=2)
        
    plt.title(f"SNR vs B0 for All Tissues - Patient {patient_num}")
    plt.xlabel("B0 (T)")
    plt.ylabel("SNR (au)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_snr_maps(snr_maps, B0_range, patient_num):
    """Plot SNR maps across all 17 B0 values."""
    # Create a 3x6 grid (18 spots, we'll use 17)
    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    axes = axes.ravel()
    
    # Get the min and max values across all maps for consistent scaling
    vmin = np.min(snr_maps)
    vmax = np.max(snr_maps)
    
    # Plot all 17 B0 values
    for i, B0 in enumerate(B0_range):
        im = axes[i].imshow(snr_maps[i], 
                          cmap="gray",
                          vmin=vmin,
                          vmax=vmax)
        axes[i].set_title(f"B0 = {B0:.1f}T")
        axes[i].axis("off")
    
    # Remove the last (empty) subplot
    fig.delaxes(axes[17])
    
    # Add a horizontal colorbar at the bottom
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.02])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal', label='SNR')
    
    plt.suptitle(f"Patient {patient_num} - SNR Maps (Slice 90)", fontsize=16, y=0.95)
    plt.tight_layout()
    plt.subplots_adjust(top=0.92, bottom=0.1)
    plt.show()


def compute_image_contrast(image):
    """Compute global and Michelson contrast for an image."""
    max_intensity = np.max(image)
    min_intensity = np.min(image)
    mean_intensity = np.mean(image)
    
    # Global contrast difference
    global_contrast = max_intensity - min_intensity
    
    # Michelson contrast
    michelson_contrast = (max_intensity - min_intensity) / (max_intensity + min_intensity + 1e-10)
    
    return global_contrast, michelson_contrast

def compute_image_sharpness(image):
    """Compute sharpness using the Laplacian variance."""
    laplacian = filters.laplace(image)
    sharpness = np.var(laplacian)
    return sharpness

def summarize_snr_maps(snr_maps, B0_range):
    """Compute summary statistics for SNR maps across B0 values."""
    summaries = {}
    for i, B0 in enumerate(B0_range):
        snr_map = snr_maps[i]
        mean_snr = np.mean(snr_map)
        std_snr = np.std(snr_map)
        summaries[B0] = {'mean': mean_snr, 'std': std_snr}
    return summaries

def plot_quality_metrics(snr_maps, B0_range, patient_num):
    """Compute and plot image quality metrics (contrast and sharpness) for SNR maps."""
    contrasts = []
    sharpness_values = []
    
    for i, B0 in enumerate(B0_range):
        snr_map = snr_maps[i]
        
        # Compute contrast and sharpness
        global_contrast, michelson_contrast = compute_image_contrast(snr_map)
        sharpness = compute_image_sharpness(snr_map)
        
        # Store metrics
        contrasts.append((global_contrast, michelson_contrast))
        sharpness_values.append(sharpness)
    
    # Plot metrics
    global_contrasts, michelson_contrasts = zip(*contrasts)
    
    plt.figure(figsize=(10, 6))
    plt.plot(B0_range, global_contrasts, label="Global Contrast", marker='o')
    plt.plot(B0_range, michelson_contrasts, label="Michelson Contrast", marker='x')
    plt.xlabel("B0 (T)")
    plt.ylabel("Contrast")
    plt.title(f"Contrast Metrics vs B0 - Patient {patient_num}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    plt.figure(figsize=(10, 6))
    plt.plot(B0_range, sharpness_values, label="Sharpness (Laplacian Variance)", marker='s', color='green')
    plt.xlabel("B0 (T)")
    plt.ylabel("Sharpness")
    plt.title(f"Sharpness vs B0 - Patient {patient_num}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def main():
    # Patient file paths
    patient1_file = "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient1.nii.gz"
    patient2_file = "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient2.nii.gz"
    
    # Compute relaxation times
    T1_values = compute_relaxation(B0_range, T1_params)
    T2_values = compute_relaxation(B0_range, T2_params)
    
    T1_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T1_values.items()}
    T2_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T2_values.items()}
    
    # Process both patients
    for i, patient_file in enumerate([patient1_file, patient2_file], 1):
        print(f"\nProcessing Patient {i}...")
        
        # Load patient data
        patient_data = nib.load(patient_file).get_fdata()
        
        # Generate SNR maps and tissue-specific SNR results
        snr_maps, snr_results = generate_snr_maps(patient_data, B0_range, T1_values_ms, T2_values_ms)
        
        # Summarize SNR maps (New addition)
        snr_summaries = summarize_snr_maps(snr_maps, B0_range)
        print(f"SNR Map Summary - Patient {i}:")
        for B0, stats in snr_summaries.items():
            print(f"B0 = {B0:.1f}T: Mean SNR = {stats['mean']:.2f}, Std SNR = {stats['std']:.2f}")
        
        # Plot SNR maps
        plot_snr_maps(snr_maps, B0_range, i)
        
        # Plot SNR vs B0 for all tissues
        plot_snr_vs_b0(B0_range, snr_results, i)
        
        # Evaluate and plot image quality metrics (New addition)
        plot_quality_metrics(snr_maps, B0_range, i)
        
        # Plot original slice data
        plt.figure(figsize=(8, 8))
        plt.imshow(patient_data[:, :, 90], cmap='gray')
        plt.title(f'Patient {i} - Slice 90')
        plt.colorbar(label='Intensity')
        plt.axis('off')
        plt.show()
        
        # Print SNR values for each tissue at different B0 values
        print(f"\nSNR Values for Patient {i}:")
        for tissue, snr_values in snr_results.items():
            print(f"\n{tissue}:")
            for b0, snr in zip(B0_range, snr_values):
                print(f"B0 = {b0:.1f}T: SNR = {snr:.2f}")

if __name__ == "__main__":
    main()