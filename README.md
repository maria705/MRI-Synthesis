# MRI Synthesis Through Variable Field Strength

This repository contains scripts and resources for the project *MRI Synthesis Through Variable Field Strength*. The project investigates how varying magnetic field strengths (B0) affect MRI image quality, tissue contrast, and noise by synthesizing brain MRI images using the OASIS dataset.

---

## Project Overview

In this project, synthetic MRI images are generated to study the influence of different magnetic field strengths on brain imaging. The OASIS dataset is utilized for T1-weighted MRI scans, focusing on tissue segmentation for Gray Matter (GM), White Matter (WM), and Cerebrospinal Fluid (CSF).

---

## Prepare the Code Execution Environment

1. **Operating System**: Compatible with Windows, macOS, and Linux.
2. **Programming Language**: Python >= 3.8.
3. **Environment Setup**: It is recommended to use a virtual environment for running the scripts.

---

## Prerequisites and Installation

1. **Install Python Packages**:
   Run the following command to install required libraries:
   ```bash
   pip install nibabel numpy matplotlib scikit-image scipy
   ```

2. **Ensure Dataset Availability**:
   - Download the OASIS dataset or use provided `.nii.gz` files for MRI images.
   - Place the dataset files in a `Data` directory.

---

## Script Details

### Script 1: Brain Tissue Segmentation

**File Name**: `brain_tissue_segmentation.py`

**Description**:  
This script performs tissue segmentation on MRI slices, visualizing and categorizing tissues (GM, WM, CSF) based on voxel intensity values.

---

### Script 2: Relaxation Time Analysis

**File Name**: `relaxation_time_analysis.py`

**Description**:  
This script computes and visualizes relaxation times (T1 and T2*) for different brain tissues across a range of magnetic field strengths (B0).

---

### Script 3: Contrast Simulation

**File Name**: `contrast_simulation.py`

**Description**:  
This script simulates and visualizes contrast between different brain tissues as a function of echo time (TE) for a range of magnetic field strengths (B0). 

---

### Script 4: SNR Analysis

**File Name**: `snr_analysis.py`

**Description**:  
This script analyzes Signal-to-Noise Ratio (SNR) across varying magnetic field strengths (B0) and tissue types. 

---

### Script 5: MRI SNR Quality Analysis

**File Name**: `mri_snr_quality_analysis.py`

**Description**:  
This script builds upon SNR analysis, introducing quality assessment metrics for MRI images, such as contrast and sharpness, to evaluate the relationship between SNR and image quality.

---

### Script 6: MRI Noisy Analysis

**File Name**: `mri_noisy_analysis.py`

**Description**:  
This script simulates noisy MRI images by adding Gaussian noise to SNR maps based on magnetic field strength (B0). It evaluates the impact of noise on image quality, computes quality metrics (contrast and sharpness), and provides visual comparisons between original and noisy images.

---

### Script 7: MRI Resolution Analysis

**File Name**: `mri_resolution_analysis.py`

**Description**:  
This script explores the effects of spatial resolution and slice thickness on MRI image quality and SNR across varying magnetic field strengths (B0). It evaluates the trade-offs between resolution and SNR using metrics such as contrast, sharpness, and frequency domain analysis.

---

### Script 8: MRI Metrics Analysis

**File Name**: `mri_metrics_analysis.py`

**Description**:  
This script performs advanced analysis of MRI metrics, such as gradient entropy, sharpness, and tissue-specific SNR. It incorporates multi-resolution analysis, sigmoid fitting for sharpness evaluation, and comprehensive visualizations of results.

**Features**:
1. **Gradient Entropy (gEn)**: Evaluates tissue-specific entropy of gradients to assess texture.
2. **Sharpness**: Uses sigmoid fitting to evaluate edge sharpness in tissue profiles.
3. **Contrast**: Measures RMS contrast in tissue intensity profiles.
4. **SNR Maps**: Generates and visualizes SNR maps across B0 values for tissues.
5. **Multi-Resolution Analysis**: Resamples images to different resolutions and evaluates the impact on metrics.

---

## Using the Code with the Dataset

1. **Dataset Location**:
   - Place your NIfTI files in a folder named `Data` within the root directory of the project.

2. **Updating Paths**:
   - Update the file paths in the script if the dataset is located elsewhere.

---

## Replicating Results

To replicate results:
1. Follow the setup instructions to install prerequisites and prepare the dataset.
2. Run the scripts in sequence as outlined:
   - `brain_tissue_segmentation.py`
   - `relaxation_time_analysis.py`
   - `contrast_simulation.py`
   - `snr_analysis.py`
   - `mri_snr_quality_analysis.py`
   - `mri_noisy_analysis.py`
   - `mri_resolution_analysis.py`
   - `mri_metrics_analysis.py`
3. The visualizations generated will reflect segmentation, relaxation times, contrast simulation, SNR, quality metrics, noise analysis, resolution effects, and advanced metrics for MRI slices.

---
