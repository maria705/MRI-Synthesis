import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from skimage import filters
from scipy.optimize import curve_fit
from scipy.ndimage import zoom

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



def sigmoid(x, x0, k):
    """Sigmoid function for edge modeling."""
    return 1 / (1 + np.exp(-(x - x0) / k))





def analyze_at_different_resolutions(image, resolutions=[1, 2]):
    """Analyze image at different resolutions."""
    results = {}
    original_shape = image.shape
    
    for res in resolutions:
        # Calculate zoom factor
        zoom_factor = 1/res
        if zoom_factor != 1:
            # Resample image
            resampled = zoom(image, zoom_factor)
            # Resize back to original size for comparison
            results[res] = zoom(resampled, 1/zoom_factor)
        else:
            results[res] = image
            
    return results

def generate_snr_maps(patient_data, B0_range, T1_values_ms, T2_values_ms, slice_num=90):
    """Generate SNR maps for all B0 values for a given patient."""
    width, height, _ = patient_data.shape
    snr_maps = np.zeros((len(B0_range), width, height))
    
    # Calculate tissue-specific SNR results
    snr_results = {tissue: np.zeros(len(B0_range)) for tissue in T1_values_ms.keys()}
    
    # Extract slice
    slice_data = patient_data[:, :, slice_num]
    
    # Normalize slice data
    slice_data_norm = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
    
    for b_idx, B0 in enumerate(B0_range):
        # Get optimal parameters
        TE, TR, flip_angle, BW = get_optimal_parameters(b_idx, TE_range, T2_values_ms, T1_values_ms)
        radians = np.radians(flip_angle)
        
        # Calculate SNR for each tissue
        for tissue in T1_values_ms.keys():
            T1 = T1_values_ms[tissue][b_idx]
            T2_star = T2_values_ms[tissue][b_idx]
            
            snr = compute_snr(B0, BW, TR, TE, T1, T2_star, flip_angle)
            snr_results[tissue][b_idx] = snr
        
        # Calculate average SNR map
        avg_T1 = np.mean([T1_values_ms[tissue][b_idx] for tissue in T1_values_ms.keys()])
        avg_T2_star = np.mean([T2_values_ms[tissue][b_idx] for tissue in T2_values_ms.keys()])
        
        snr_map = compute_snr(B0, BW, TR, TE, avg_T1, avg_T2_star, flip_angle) * slice_data_norm
        snr_maps[b_idx] = snr_map
    
    return snr_maps, snr_results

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



def compute_snr(B0, BW, TR, TE, T1, T2_star, flip_angle):
    """Compute SNR for a tissue based on the given parameters."""
    radians = np.radians(flip_angle)
    numerator = (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) * np.exp(-TE / T2_star) * (1 - np.exp(-TR / T1))
    denominator = 1 - np.cos(radians) * np.exp(-TR / T1)
    return numerator / denominator

def generate_tissue_masks(image_data, slice_num=90):
    """Generate tissue masks based on intensity thresholds."""
    slice_data = image_data[:, :, slice_num]
    normalized_data = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
    
    # Define threshold values for different tissues
    csf_threshold = 0.8
    wm_threshold = 0.4
    gm_threshold = 0.6
    
    # Create masks
    csf_mask = normalized_data > csf_threshold
    wm_mask = (normalized_data > wm_threshold) & (normalized_data <= gm_threshold)
    gm_mask = (normalized_data > gm_threshold) & (normalized_data <= csf_threshold)
    
    return {'CSF': csf_mask, 'WM': wm_mask, 'GM': gm_mask}

def plot_comprehensive_results(results, patient_num, slice_data=None):
    """Create comprehensive plots for all metrics with enhanced visualization."""
    # Create a figure with 2 rows and 2 columns
    plt.figure(figsize=(20, 15))
    
    # Plot 1: Gradient Entropy vs B0 for each tissue
    plt.subplot(221)
    colors = {'WM': 'blue', 'GM': 'red', 'CSF': 'green'}
    for tissue, values in results['gEn'].items():
        B0_values = [v[0] for v in values if v[1] == 1]  # 1mm resolution
        gEn_values = [v[2] for v in values if v[1] == 1]
        plt.plot(B0_values, gEn_values, color=colors[tissue], 
                label=f"{tissue}", marker='o')
    plt.title(f"Gradient Entropy vs B0\nPatient {patient_num}")
    plt.xlabel("B0 (T)")
    plt.ylabel("Gradient Entropy (bits)")
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Sharpness vs B0 at different resolutions
    plt.subplot(222)
    for res in [1, 2]:
        B0_values = [v[0] for v in results['sharpness'] if v[1] == res]
        sharpness_values = [v[2] for v in results['sharpness'] if v[1] == res]
        plt.plot(B0_values, sharpness_values, 
                label=f"{res}mm resolution", marker='o')
    plt.title("Edge Sharpness vs B0 at Different Resolutions")
    plt.xlabel("B0 (T)")
    plt.ylabel("Sharpness Parameter (k)")
    plt.legend()
    plt.grid(True)
    
    # Plot 3: Example intensity profile with sigmoid fit
    plt.subplot(223)
    if len(results['profiles']) > 0:
        # Take first profile as example
        B0, res, profile = results['profiles'][0]
        x = np.arange(len(profile))
        plt.plot(x, profile, 'b.', label='Measured Profile')
        
        # Plot sigmoid fit
        k = results['sharpness'][0][2]
        x_fit = np.linspace(0, len(profile)-1, 100)
        y_fit = sigmoid(x_fit, len(profile)/2, k)
        plt.plot(x_fit, y_fit, 'r-', label=f'Sigmoid Fit (k={k:.2f})')
        
        plt.title(f"Example Profile and Sigmoid Fit\n(B0={B0}T, {res}mm resolution)")
        plt.xlabel("Position (pixels)")
        plt.ylabel("Normalized Intensity")
        plt.legend()
        plt.grid(True)
    
    # Plot 4: Original slice with profile location
    plt.subplot(224)
    if slice_data is not None:
        plt.imshow(slice_data, cmap='gray')
        if 'csf_point' in results and 'wm_point' in results:
            csf_point = results['csf_point']
            wm_point = results['wm_point']
            plt.plot([csf_point[1], wm_point[1]], 
                    [csf_point[0], wm_point[0]], 
                    'r-', label='Profile Line')
            plt.plot(csf_point[1], csf_point[0], 'go', label='CSF Point')
            plt.plot(wm_point[1], wm_point[0], 'bo', label='WM Point')
        plt.title("Slice 90 with Profile Location")
        plt.legend()
    
    plt.tight_layout()
    plt.show()


def plot_gen_curves(results, patient_num):
    """Plot Gradient Entropy curves for different tissues."""
    plt.figure(figsize=(12, 8))
    
    # Colors and markers for different tissues
    tissue_styles = {
        'CSF': {'color': 'blue', 'marker': 'o', 'linestyle': '-'},
        'WM': {'color': 'red', 'marker': 's', 'linestyle': '--'},
        'GM': {'color': 'green', 'marker': '^', 'linestyle': ':'}
    }
    
    # Plot for each tissue
    for tissue, values in results['gEn'].items():
        # Extract values for 1mm resolution
        B0_values = [v[0] for v in values if v[1] == 1]
        gEn_values = [v[2] for v in values if v[1] == 1]
        
        # Plot with tissue-specific style
        style = tissue_styles[tissue]
        plt.plot(B0_values, gEn_values, 
                label=f"{tissue}",
                color=style['color'],
                marker=style['marker'],
                linestyle=style['linestyle'],
                linewidth=2,
                markersize=8)
    
    plt.title(f'Gradient Entropy vs B0 for Different Tissues\nPatient {patient_num}', 
              fontsize=14, pad=20)
    plt.xlabel('B0 Field Strength (T)', fontsize=12)
    plt.ylabel('Gradient Entropy (bits)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)
    
    # Add minor gridlines for better readability
    plt.grid(True, which='minor', linestyle=':', alpha=0.4)
    plt.minorticks_on()
    
    # Customize tick label size
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    
    # Add a tight layout
    plt.tight_layout()
    
    plt.show()

def analyze_and_plot_results(patient_data, tissue_masks, B0_range, csf_point, wm_point, patient_num):
    """Analyze and create comprehensive visualization of results."""
    # Get slice 90
    slice_data = patient_data[:, :, 90]
    
    # Run analysis
    results = analyze_slice(slice_data, tissue_masks, B0_range, csf_point, wm_point)
    
    # Add points to results for visualization
    results['csf_point'] = csf_point
    results['wm_point'] = wm_point
    
    # Create plots
    plot_comprehensive_results(results, patient_num, slice_data)
    
    # Plot gEn curves specifically
    plot_gen_curves(results, patient_num)
    
    return results


def get_perpendicular_profile(image, csf_point, wm_point, profile_length=50):
    """Extract intensity profile perpendicular to CSF-WM line with boundary checks."""
    height, width = image.shape
    
    # Calculate direction vector of CSF-WM line
    dx = wm_point[1] - csf_point[1]
    dy = wm_point[0] - csf_point[0]
    
    # Calculate perpendicular vector (90 degrees)
    perp_dx = -dy
    perp_dy = dx
    
    # Normalize perpendicular vector
    length = np.sqrt(perp_dx**2 + perp_dy**2)
    if length == 0:
        return np.zeros(profile_length)
    perp_dx /= length
    perp_dy /= length
    
    # Calculate midpoint
    mid_x = (csf_point[1] + wm_point[1]) / 2
    mid_y = (csf_point[0] + wm_point[0]) / 2
    
    # Generate profile points
    x = np.linspace(mid_x - profile_length/2 * perp_dx, 
                   mid_x + profile_length/2 * perp_dx, 
                   profile_length)
    y = np.linspace(mid_y - profile_length/2 * perp_dy, 
                   mid_y + profile_length/2 * perp_dy, 
                   profile_length)
    
    # Clip coordinates to image boundaries
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    
    # Extract intensity profile
    return image[y.astype(int), x.astype(int)]

def find_tissue_centers(tissue_masks):
    """Find centers of CSF and WM regions from tissue masks."""
    centers = {}
    for tissue, mask in tissue_masks.items():
        if tissue in ['CSF', 'WM']:
            coords = np.where(mask)
            if len(coords[0]) > 0:
                centers[tissue] = (
                    int(np.mean(coords[0])),
                    int(np.mean(coords[1]))
                )
            else:
                # Default fallback coordinates
                centers[tissue] = (80, 80) if tissue == 'CSF' else (120, 120)
    return centers

def calculate_gradient_entropy(image, background_threshold=0.1):
    """Calculate Gradient Entropy with corrected entropy calculation."""
    # Create a mask for non-background pixels
    mask = image > background_threshold * np.max(image)
    
    # Compute gradient magnitude
    gradient_x = np.gradient(image, axis=0)
    gradient_y = np.gradient(image, axis=1)
    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    
    # Apply mask to remove background
    gradient_magnitude = gradient_magnitude * mask
    
    # Normalize gradient values to [0, 1]
    gradient_magnitude = (gradient_magnitude - gradient_magnitude.min()) / (gradient_magnitude.max() - gradient_magnitude.min() + 1e-10)
    
    # Create a histogram (discretize gradients into bins)
    hist, _ = np.histogram(gradient_magnitude[mask], bins=256, range=(0, 1), density=True)
    hist = hist / np.sum(hist)  # Ensure proper normalization
    
    # Compute entropy (only for non-zero probabilities)
    non_zero_hist = hist[hist > 0]
    gEn = -np.sum(non_zero_hist * np.log2(non_zero_hist))
    return gEn


def compute_sharpness_profile(image, csf_point, wm_point):
    """Compute sharpness profile with final parameter adjustments."""
    # Get perpendicular profile
    profile = get_perpendicular_profile(image, csf_point, wm_point)
    
    # Normalize profile
    profile = (profile - profile.min()) / (profile.max() - profile.min() + 1e-10)
    
    # Fit sigmoid
    try:
        params, _ = curve_fit(sigmoid, np.arange(len(profile)), profile, 
                            p0=[len(profile)/2, 3.0],  # Changed initial guess to 3.0
                            bounds=([0, 0], [len(profile), 8.0]))  # Reduced upper bound to 8.0
        return params[1], profile
    except:
        return np.nan, profile

def compute_contrast(profile):
    """Compute contrast using RMS contrast."""
    mean_intensity = np.mean(profile)
    if mean_intensity == 0:
        return 0
    
    rms_contrast = np.sqrt(np.mean((profile - mean_intensity)**2)) / mean_intensity
    return rms_contrast

def analyze_slice(patient_data, tissue_masks, B0_range, csf_point, wm_point):
    """Analyze a single slice with updated metrics calculation."""
    results = {
        'gEn': {tissue: [] for tissue in tissue_masks.keys()},
        'sharpness': [],
        'contrast': [],
        'profiles': []
    }
    
    resolutions = [1, 2]
    for res in resolutions:
        print(f"\nAnalyzing at {res}mm resolution:")
        resampled_data = analyze_at_different_resolutions(patient_data, [res])[res]
        
        for b_idx, B0 in enumerate(B0_range):
            print(f"Processing B0 = {B0}T")
            
            for tissue, mask in tissue_masks.items():
                tissue_image = resampled_data * mask
                if np.sum(mask) > 0:  # Only calculate if mask has pixels
                    gEn = calculate_gradient_entropy(tissue_image)
                    results['gEn'][tissue].append((B0, res, gEn))
            
            try:
                k, profile = compute_sharpness_profile(resampled_data, csf_point, wm_point)
                if not np.isnan(k):
                    results['sharpness'].append((B0, res, k))
                    results['profiles'].append((B0, res, profile))
                    contrast = compute_contrast(profile)
                    results['contrast'].append((B0, res, contrast))
                else:
                    print(f"Warning: Could not fit sigmoid for B0 = {B0}T")
            except Exception as e:
                print(f"Warning: Error processing B0 = {B0}T at resolution {res}mm: {str(e)}")
    
    return results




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
    """Plot SNR maps across all B0 values."""
    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    axes = axes.ravel()
    
    vmin = np.min(snr_maps)
    vmax = np.max(snr_maps)
    
    for i, B0 in enumerate(B0_range):
        im = axes[i].imshow(snr_maps[i], 
                          cmap="gray",
                          vmin=vmin,
                          vmax=vmax)
        axes[i].set_title(f"B0 = {B0:.1f}T")
        axes[i].axis("off")
    
    # Remove the last (empty) subplot
    fig.delaxes(axes[17])
    
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.02])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal', label='SNR')
    
    plt.suptitle(f"Patient {patient_num} - SNR Maps (Slice 90)", fontsize=16, y=0.95)
    plt.tight_layout()
    plt.subplots_adjust(top=0.92, bottom=0.1)
    plt.show()

def main():
    """Main function to run the analysis."""
    # Patient file paths
    patient1_file = "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient1.nii.gz"
    
    # Compute relaxation times
    T1_values = compute_relaxation(B0_range, T1_params)
    T2_values = compute_relaxation(B0_range, T2_params)
    
    T1_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T1_values.items()}
    T2_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T2_values.items()}
    
    # Process patient 1
    print("\nProcessing Patient 1...")
    
    # Load patient data
    patient_data = nib.load(patient1_file).get_fdata()
    
    # Generate tissue masks
    tissue_masks = generate_tissue_masks(patient_data)
    
    # Find tissue centers
    centers = find_tissue_centers(tissue_masks)
    csf_point = centers['CSF']
    wm_point = centers['WM']
    print(f"CSF point: {csf_point}")
    print(f"WM point: {wm_point}")
    
    # Analyze and plot results
    results = analyze_and_plot_results(patient_data, tissue_masks, B0_range, csf_point, wm_point, 1)
    
    # Print summary statistics
    print("\nResults Summary:")
    print("\nGradient Entropy Summary:")
    for tissue, values in results['gEn'].items():
        mean_gen = np.mean([v[2] for v in values if v[1] == 1])
        print(f"{tissue}: Mean gEn = {mean_gen:.2f} bits")
    
    print("\nSharpness Summary:")
    mean_sharpness = np.mean([v[2] for v in results['sharpness'] if v[1] == 1])
    print(f"Mean Sharpness = {mean_sharpness:.2f}")
    
    print("\nContrast Summary:")
    mean_contrast = np.mean([v[2] for v in results['contrast'] if v[1] == 1])
    print(f"Mean Contrast = {mean_contrast:.2f}")

if __name__ == "__main__":
    main()