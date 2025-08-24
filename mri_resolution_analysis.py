import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
import scipy.ndimage as ndimage
from numpy.fft import fft2, fftshift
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
    """Compute signal intensity as a function of flip angle."""
    radians = np.radians(flip_angles)
    numerator = (1 - np.exp(-TR / T1)) * np.sin(radians)
    denominator = 1 - np.cos(radians) * np.exp(-TR / T1)
    return numerator / denominator

def ernst_angle(TR, T1):
    """Compute the Ernst angle."""
    return np.degrees(np.arccos(np.exp(-TR / T1)))

def compute_contrast(TE_range, T2_1, T2_2):
    """Compute contrast between two tissues."""
    S_1 = signal_intensity_TE(TE_range, T2_1)
    S_2 = signal_intensity_TE(TE_range, T2_2)
    return np.abs(S_1 - S_2)

def compute_snr(B0, BW, TR, TE, T1, T2_star, flip_angle, voxel_volume):
    """Compute SNR incorporating all relevant parameters."""
    radians = np.radians(flip_angle)
    numerator = (B0 * 1e3 / np.sqrt(BW)) * np.sin(radians) * np.exp(-TE / T2_star) * (1 - np.exp(-TR / T1))
    denominator = 1 - np.cos(radians) * np.exp(-TR / T1)
    return (numerator / denominator) * np.sqrt(voxel_volume)

def get_optimal_parameters(B0_index, TE_range, T2_values_ms, T1_values_ms):
    """Get optimal TE, TR, and flip angle based on tissue contrast."""
    # Calculate contrasts to find optimal TE
    contrasts = {}
    tissues = list(T2_values_ms.keys())
    for i, tissue1 in enumerate(tissues):
        for j, tissue2 in enumerate(tissues):
            if i < j:
                contrast = compute_contrast(
                    TE_range,
                    T2_values_ms[tissue1][B0_index],
                    T2_values_ms[tissue2][B0_index]
                )
                contrasts[f"{tissue1} vs {tissue2}"] = contrast
    
    # Find optimal TE
    optimal_TEs = []
    for contrast in contrasts.values():
        optimal_TE_index = np.argmax(contrast)
        optimal_TEs.append(TE_range[optimal_TE_index])
    optimal_TE = np.mean(optimal_TEs)
    
    # Calculate TR and Ernst angles
    TR = 800  # Using T1-weighted value
    ernst_angles = {}
    for tissue, T1_values in T1_values_ms.items():
        ernst_angles[tissue] = ernst_angle(TR, T1_values[B0_index])
    
    optimal_flip_angle = np.mean(list(ernst_angles.values()))
    BW = compute_bandwidth(TE_range)[np.where(TE_range >= optimal_TE)[0][0]]
    
    return optimal_TE, TR, optimal_flip_angle, BW

def resample_image(image, new_resolution):
    """Resample a 3D image to a new resolution using interpolation."""
    original_resolution = (1, 1, 1)
    scale_factors = [o / n for o, n in zip(original_resolution, new_resolution)]
    return ndimage.zoom(image, scale_factors, order=3)

def adjust_slice_thickness(image, new_thickness, original_thickness=1):
    """Simulate thicker slices by averaging adjacent slices."""
    slice_ratio = int(new_thickness / original_thickness)
    if slice_ratio == 1:
        return image
    
    thick_slices = []
    for i in range(0, image.shape[2], slice_ratio):
        end_idx = min(i + slice_ratio, image.shape[2])
        thick_slice = np.mean(image[:, :, i:end_idx], axis=2)
        thick_slices.append(thick_slice)
    
    return np.stack(thick_slices, axis=2)

def compute_image_contrast(image):
    """Compute global and Michelson contrast."""
    epsilon = 1e-10
    img_min, img_max = np.min(image), np.max(image)
    
    global_contrast = img_max - img_min
    michelson_contrast = (img_max - img_min) / (img_max + img_min + epsilon)
    
    return global_contrast, michelson_contrast

def compute_image_sharpness(image):
    """Compute image sharpness using Laplacian variance."""
    return np.var(filters.laplace(image))

def analyze_resolution_effects(image, B0_range):
    """Analyze effects of resolution, slice thickness, and B0 field strength."""
    resolutions = [(1, 1), (2, 2)]
    slice_thicknesses = [2, 5, 10]
    results = {}
    
    # Compute relaxation times
    T1_values = compute_relaxation(B0_range, T1_params)
    T2_values = compute_relaxation(B0_range, T2_params)
    
    # Convert to milliseconds
    T1_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T1_values.items()}
    T2_values_ms = {tissue: [val * 1000 for val in values] 
                    for tissue, values in T2_values.items()}
    
    for B0_idx, B0 in enumerate(B0_range):
        results[f"{B0:.1f}T"] = {}
        
        # Get optimal parameters for this B0
        optimal_TE, TR, flip_angle, BW = get_optimal_parameters(
            B0_idx, TE_range, T2_values_ms, T1_values_ms
        )
        
        for res in resolutions:
            resampled = resample_image(image, (res[0], res[1], 1))
            results[f"{B0:.1f}T"][f"{res[0]}x{res[1]}mm"] = {}
            
            for thickness in slice_thicknesses:
                thick_image = adjust_slice_thickness(resampled, thickness)
                center_slice = thick_image[:, :, thick_image.shape[2]//2]
                
                # Calculate metrics
                global_contrast, michelson_contrast = compute_image_contrast(center_slice)
                sharpness = compute_image_sharpness(center_slice)
                
                # Calculate voxel volume and SNR
                voxel_volume = res[0] * res[1] * thickness
                
                snr_values = {}
                for tissue in T1_values_ms.keys():
                    T1 = T1_values_ms[tissue][B0_idx]
                    T2_star = T2_values_ms[tissue][B0_idx]
                    snr = compute_snr(B0, BW, TR, optimal_TE, T1, T2_star, flip_angle, voxel_volume)
                    snr_values[tissue] = snr
                
                # Store results
                results[f"{B0:.1f}T"][f"{res[0]}x{res[1]}mm"][f"{thickness}mm"] = {
                    'image': center_slice,
                    'global_contrast': global_contrast,
                    'michelson_contrast': michelson_contrast,
                    'sharpness': sharpness,
                    'snr': snr_values,
                    'parameters': {
                        'TE': optimal_TE,
                        'TR': TR,
                        'flip_angle': flip_angle,
                        'BW': BW
                    },
                    'fft': fftshift(fft2(center_slice))
                }
    
    return results

def plot_comprehensive_results(results, patient_num):
    """Create comprehensive visualization of results."""
    selected_b0 = ['1.5T', '3.0T', '7.0T']  # Common clinical field strengths
    
    # 1. SNR vs B0 plot
    plt.figure(figsize=(15, 8))
    markers = {'WM': 'o', 'GM': 's', 'CSF': '^'}
    colors = {'1x1mm': 'blue', '2x2mm': 'red'}
    linestyles = {'2mm': '-', '5mm': '--', '10mm': ':'}
    
    for tissue in ['WM', 'GM', 'CSF']:
        for res in ['1x1mm', '2x2mm']:
            for thickness in ['2mm', '5mm', '10mm']:
                b0_values = []
                snr_values = []
                
                for b0 in results.keys():
                    b0_float = float(b0[:-1])
                    snr = results[b0][res][thickness]['snr'][tissue]
                    
                    b0_values.append(b0_float)
                    snr_values.append(snr)
                
                plt.plot(b0_values, snr_values, 
                        marker=markers[tissue],
                        linestyle=linestyles[thickness],
                        color=colors[res],
                        label=f'{tissue}, {res}, {thickness}')
    
    plt.xlabel('B0 Field Strength (T)')
    plt.ylabel('SNR (arbitrary units)')
    plt.title(f'Patient {patient_num} - SNR vs B0 for Different Resolutions and Tissues')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    # 2. Image comparison at different resolutions
    for b0 in selected_b0:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        plt.suptitle(f'Patient {patient_num} - Images at {b0}', fontsize=16)
        
        for i, res in enumerate(['1x1mm', '2x2mm']):
            for j, thickness in enumerate(['2mm', '5mm', '10mm']):
                axes[i, j].imshow(results[b0][res][thickness]['image'], cmap='gray')
                axes[i, j].set_title(f'{res}, {thickness}')
                axes[i, j].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # 3. FFT analysis
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        plt.suptitle(f'Patient {patient_num} - Frequency Domain Analysis at {b0}', fontsize=16)
        
        for i, res in enumerate(['1x1mm', '2x2mm']):
            for j, thickness in enumerate(['2mm', '5mm', '10mm']):
                fft_data = np.log(np.abs(results[b0][res][thickness]['fft']))
                axes[i, j].imshow(fft_data, cmap='gray')
                axes[i, j].set_title(f'{res}, {thickness}')
                axes[i, j].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    # 4. Metrics vs slice thickness
    metrics = ['global_contrast', 'michelson_contrast', 'sharpness']
    titles = ['Global Contrast', 'Michelson Contrast', 'Sharpness']
    
    for b0 in selected_b0:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        plt.suptitle(f'Patient {patient_num} - Image Quality Metrics at {b0}', fontsize=16)
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            for res in ['1x1mm', '2x2mm']:
                slice_thicknesses = [2, 5, 10]
                metric_values = [results[b0][res][f'{t}mm'][metric] for t in slice_thicknesses]
                axes[i].plot(slice_thicknesses, metric_values, 
                           marker='o', label=res)
            
            axes[i].set_xlabel('Slice Thickness (mm)')
            axes[i].set_ylabel(title)
            axes[i].legend()
            axes[i].grid(True)
        
        plt.tight_layout()
        plt.show()

def main():
    """Main function to run the analysis."""
    # Patient file paths - update these paths
    patient_files = [
        "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient1.nii.gz",
        "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient2.nii.gz"
    ]
    
    for i, file in enumerate(patient_files, 1):
        print(f"\nProcessing Patient {i}...")
        try:
            # Load patient data
            print(f"Loading data from {file}")
            patient_data = nib.load(file).get_fdata()
            
            # Run simulation and analysis
            print(f"Analyzing resolution effects...")
            results = analyze_resolution_effects(patient_data, B0_range)
            
            # Plot comprehensive results
            print(f"Generating visualizations...")
            plot_comprehensive_results(results, i)
            
            print(f"Analysis complete for Patient {i}")
            
        except Exception as e:
            print(f"Error processing Patient {i}: {str(e)}")

if __name__ == "__main__":
    main()