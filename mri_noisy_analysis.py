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
    'CSF': {'alpha': 4.329, 'beta': 0, 'delta': lambda B0: 0.2}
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

def generate_snr_maps(patient_data, B0_range, T1_values_ms, T2_values_ms, slice_num=90):
    """Generate SNR maps for all B0 values."""
    width, height, _ = patient_data.shape
    snr_maps = np.zeros((len(B0_range), width, height))
    snr_results = {tissue: np.zeros(len(B0_range)) for tissue in T1_values_ms.keys()}
    
    slice_data = patient_data[:, :, slice_num]
    slice_data_norm = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
    
    for b_idx, B0 in enumerate(B0_range):
        TE, TR, flip_angle, BW = get_optimal_parameters(b_idx, TE_range, T2_values_ms, T1_values_ms)
        radians = np.radians(flip_angle)
        
        # Calculate SNR for each tissue
        for tissue in T1_values_ms.keys():
            T1 = T1_values_ms[tissue][b_idx]
            T2_star = T2_values_ms[tissue][b_idx]
            
            snr = (
                (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) *
                np.exp(-TE / T2_star) * (1 - np.exp(-TR / T1)) /
                (1 - np.cos(radians) * np.exp(-TR / T1))
            )
            snr_results[tissue][b_idx] = snr
        
        # For the SNR maps, use average tissue parameters
        avg_T1 = np.mean([T1_values_ms[tissue][b_idx] for tissue in T1_values_ms.keys()])
        avg_T2_star = np.mean([T2_values_ms[tissue][b_idx] for tissue in T2_values_ms.keys()])
        
        snr_map = (
            (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) *
            np.exp(-TE / avg_T2_star) * (1 - np.exp(-TR / avg_T1)) /
            (1 - np.cos(radians) * np.exp(-TR / avg_T1))
        ) * slice_data_norm
        
        snr_maps[b_idx] = snr_map
    
    return snr_maps, snr_results

def add_noise_to_image(snr_map, B0):
    """Add Gaussian noise to the SNR map based on B0."""
    sigma_n = 40 * (1 + np.log(B0))
    noisy_image = snr_map + np.random.normal(0, sigma_n, size=snr_map.shape)
    return noisy_image, sigma_n

def compute_image_quality_metrics(image):
    """Compute contrast and sharpness metrics for an image."""
    max_intensity = np.max(image)
    min_intensity = np.min(image)
    
    # Global contrast difference
    global_contrast = max_intensity - min_intensity
    
    # Michelson contrast
    michelson_contrast = (max_intensity - min_intensity) / (max_intensity + min_intensity + 1e-10)
    
    # Sharpness using Laplacian variance
    laplacian = filters.laplace(image)
    sharpness = np.var(laplacian)
    
    return global_contrast, michelson_contrast, sharpness

def plot_comparison(original_maps, noisy_maps, B0_range, patient_num, metrics=True):
    """Plot original and noisy images side by side with metrics."""
    # Visual comparison
    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    axes = axes.ravel()
    
    vmin = min(np.min(original_maps), np.min(noisy_maps))
    vmax = max(np.max(original_maps), np.max(noisy_maps))
    
    for i, B0 in enumerate(B0_range):
        if i < 17:  # Plot only available B0 values
            im = axes[i].imshow(np.hstack((original_maps[i], noisy_maps[i])),
                              cmap="gray", vmin=vmin, vmax=vmax)
            axes[i].set_title(f"B0 = {B0:.1f}T")
            axes[i].axis("off")
    
    if len(axes) > 17:
        fig.delaxes(axes[17])
    
    plt.suptitle(f"Patient {patient_num} - Original vs Noisy Images Comparison", fontsize=16)
    plt.tight_layout()
    plt.show()
    
    if metrics:
        # Calculate metrics across B0 values
        metrics_original = [compute_image_quality_metrics(img) for img in original_maps]
        metrics_noisy = [compute_image_quality_metrics(img) for img in noisy_maps]
        
        # Unpack metrics
        gc_orig, mc_orig, sharp_orig = zip(*metrics_original)
        gc_noisy, mc_noisy, sharp_noisy = zip(*metrics_noisy)
        
        # Plot metrics
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        
        # Global contrast
        ax1.plot(B0_range, gc_orig, 'b-', label='Original')
        ax1.plot(B0_range, gc_noisy, 'r--', label='Noisy')
        ax1.set_title('Global Contrast vs B0')
        ax1.set_xlabel('B0 (T)')
        ax1.set_ylabel('Global Contrast')
        ax1.legend()
        ax1.grid(True)
        
        # Michelson contrast
        ax2.plot(B0_range, mc_orig, 'b-', label='Original')
        ax2.plot(B0_range, mc_noisy, 'r--', label='Noisy')
        ax2.set_title('Michelson Contrast vs B0')
        ax2.set_xlabel('B0 (T)')
        ax2.set_ylabel('Michelson Contrast')
        ax2.legend()
        ax2.grid(True)
        
        # Sharpness
        ax3.plot(B0_range, sharp_orig, 'b-', label='Original')
        ax3.plot(B0_range, sharp_noisy, 'r--', label='Noisy')
        ax3.set_title('Image Sharpness vs B0')
        ax3.set_xlabel('B0 (T)')
        ax3.set_ylabel('Sharpness (Laplacian Variance)')
        ax3.legend()
        ax3.grid(True)
        
        plt.suptitle(f'Patient {patient_num} - Image Quality Metrics', fontsize=16)
        plt.tight_layout()
        plt.show()

def main():
    # File paths
    patient_files = [
        "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient1.nii.gz",
        "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient2.nii.gz"
    ]
    
    # Compute relaxation times
    T1_values = compute_relaxation(B0_range, T1_params)
    T2_values = compute_relaxation(B0_range, T2_params)
    
    T1_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T1_values.items()}
    T2_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T2_values.items()}
    
    for i, patient_file in enumerate(patient_files, 1):
        print(f"\nProcessing Patient {i}...")
        
        # Load patient data
        patient_data = nib.load(patient_file).get_fdata()
        
        # Generate original SNR maps and results
        original_maps, snr_results = generate_snr_maps(
            patient_data, B0_range, T1_values_ms, T2_values_ms
        )
        
        # Generate noisy maps
        noisy_maps = np.zeros_like(original_maps)
        noise_levels = []
        for j, B0 in enumerate(B0_range):
            noisy_maps[j], sigma_n = add_noise_to_image(original_maps[j], B0)
            noise_levels.append(sigma_n)
        
        # Plot comparisons with metrics
        plot_comparison(original_maps, noisy_maps, B0_range, i, metrics=True)
        
        # Print summary statistics
        print(f"\nNoise Analysis Summary - Patient {i}:")
        print("B0 (T) | Noise Level (σ)")
        print("-" * 25)
        for B0, sigma in zip(B0_range, noise_levels):
            print(f"{B0:5.1f} | {sigma:12.2f}")
        
        # Print tissue-specific SNR values
        print("\nTissue-specific SNR values:")
        for tissue, snr_values in snr_results.items():
            print(f"\n{tissue}:")
            for b0, snr in zip(B0_range, snr_values):
                print(f"B0 = {b0:.1f}T: SNR = {snr:.2f}")

if __name__ == "__main__":
    main()