import nibabel as nib  # For loading and handling NIfTI medical imaging files
import numpy as np  # For numerical operations on image data
import matplotlib.pyplot as plt  # For visualization

def plot_slice(slice_data, title):
    """
    Visualize a single brain slice.

    Args:
        slice_data (numpy.ndarray): 2D slice data to visualize
        title (str): Title for the plot to describe the slice
    """
    plt.figure(figsize=(6, 6))  # Set the plot size
    plt.imshow(slice_data, cmap='gray')  # Display slice data in grayscale
    plt.title(title)  # Add a title
    plt.axis('off')  # Turn off axis labels for cleaner display
    plt.colorbar(label='Voxel Intensity')  # Add a colorbar to indicate voxel intensity levels
    plt.show()  # Render the plot

def segment_tissues(slice_data):
    """
    Segment brain tissues based on voxel intensity values.

    Tissue Mapping:
        - Gray Matter (GM): Voxel values 1 and 2
        - White Matter (WM): Voxel value 3
        - Cerebrospinal Fluid (CSF): Voxel value 4

    Args:
        slice_data (numpy.ndarray): 2D slice data to segment

    Returns:
        tuple: Boolean masks for GM, WM, and CSF
    """
    gm_mask = np.isin(slice_data, [1, 2])  # Identify Gray Matter voxels
    wm_mask = slice_data == 3  # Identify White Matter voxels
    csf_mask = slice_data == 4  # Identify CSF voxels
    return gm_mask, wm_mask, csf_mask  # Return masks for visualization

def plot_segmented_tissue(slice_data, gm_mask, wm_mask, csf_mask, title):
    """
    Visualize segmented brain tissues with distinct colors for each tissue type.

    Args:
        slice_data (numpy.ndarray): Original 2D slice data for reference
        gm_mask (numpy.ndarray): Boolean mask for Gray Matter
        wm_mask (numpy.ndarray): Boolean mask for White Matter
        csf_mask (numpy.ndarray): Boolean mask for CSF
        title (str): Title for the plot describing the segmentation
    """
    # Create an empty array for the segmented image with the same shape as the slice
    segmented_image = np.zeros_like(slice_data)
    
    # Assign distinct labels for each tissue type
    segmented_image[gm_mask] = 1  # GM assigned label 1
    segmented_image[wm_mask] = 2  # WM assigned label 2
    segmented_image[csf_mask] = 3  # CSF assigned label 3
    
    plt.figure(figsize=(6, 6))  # Set plot size
    plt.imshow(segmented_image, cmap='viridis')  # Display segmented tissues using 'viridis' colormap
    plt.title(title)  # Add a plot title
    plt.axis('off')  # Hide axis labels
    cbar = plt.colorbar()  # Add a colorbar for tissue identification
    cbar.set_ticks([0, 1, 2, 3])  # Define tick locations for tissues
    cbar.set_ticklabels(['Background', 'GM', 'WM', 'CSF'])  # Label the ticks
    plt.show()  # Render the plot

def main():
    """
    Main function to load, process, and visualize brain slices from NIfTI files.
    """
    # Paths to the patient data files (NIfTI format)
    patient1_file = "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient1.nii.gz"
    patient2_file = "/Users/mariaanntoms/Desktop/Chichu/FALL24/FMI/assignments/assign3/Data/patient2.nii.gz"

    # Load the NIfTI files into memory
    patient1_data = nib.load(patient1_file).get_fdata()  # Patient 1 data
    patient2_data = nib.load(patient2_file).get_fdata()  # Patient 2 data

    # Extract axial slice #90 for analysis
    slice_num = 90
    patient1_slice = patient1_data[:, :, slice_num]  # Extract Patient 1 slice
    patient2_slice = patient2_data[:, :, slice_num]  # Extract Patient 2 slice

    # Visualize the raw slices
    plot_slice(patient1_slice, "Patient 1 - Slice 90")
    plot_slice(patient2_slice, "Patient 2 - Slice 90")

    # Perform tissue segmentation for both slices
    gm_mask_1, wm_mask_1, csf_mask_1 = segment_tissues(patient1_slice)  # Patient 1
    gm_mask_2, wm_mask_2, csf_mask_2 = segment_tissues(patient2_slice)  # Patient 2

    # Visualize the segmented tissues for both patients
    plot_segmented_tissue(patient1_slice, gm_mask_1, wm_mask_1, csf_mask_1, 
                          "Patient 1 - Segmented Tissues")
    plot_segmented_tissue(patient2_slice, gm_mask_2, wm_mask_2, csf_mask_2, 
                          "Patient 2 - Segmented Tissues")

if __name__ == "__main__":
    main()  # Execute the main function
