# CUDA-GPU-Accelerated-Image-Processing

## Project Overview



GPU Verification.

Before running the image processing pipeline, the command

```bash
!nvidia-smi
```

was executed to verify that the Google Colab runtime had access to an NVIDIA CUDA-enabled GPU.

This step confirms the availability of the GPU hardware before executing any CUDA-based computations with CuPy.

This project implements GPU-accelerated image processing using NVIDIA CUDA through the CuPy library.

The objective is to process a large collection of images and demonstrate how GPU computation can accelerate numerical image operations.

The implementation was developed and tested using Google Colab with an NVIDIA CUDA-enabled GPU.

The project processes 100 TIFF images and performs brightness enhancement directly on GPU memory.

---

# Objectives

The main goals of this project are:

- Load and analyze a dataset of images.
- Verify GPU availability.
- Transfer image data from CPU memory to GPU memory.
- Perform image processing operations using CUDA GPU acceleration.
- Measure GPU execution time.
- Validate that all images are correctly processed.

---

# Hardware and Environment

## Execution Environment

- Google Colab
- Python 3
- NVIDIA CUDA GPU

GPU availability was verified using:

```bash
!nvidia-smi
```

---

# Libraries and Tools Used

## Main libraries

### CuPy

Used for GPU accelerated array computation through CUDA.

```python
import cupy as cp
```

CuPy allows NumPy-like operations directly on GPU memory.

---

### NumPy

Used for CPU-side image array conversion before transferring data to the GPU.

```python
import numpy as np
```

---

### Pillow (PIL)

Used for loading and handling TIFF images.

```python
from PIL import Image
```

---

### Matplotlib

Used for image visualization and validation.

```python
import matplotlib.pyplot as plt
```

---

### OpenCV

OpenCV was tested for CUDA availability:

```python
cv2.cuda.getCudaEnabledDeviceCount()
```

However, the final GPU implementation uses CuPy instead of OpenCV CUDA.

---

### Additional tools

- `google.colab.files`  
  Used to upload the dataset.

- `zipfile`  
  Used to extract the image archive.

- `os`  
  Used for file and directory management.

---

# Dataset

The project uses:

- 100 TIFF images
- Images loaded from a ZIP archive
- RGB format

Dataset extraction:

```python
with zipfile.ZipFile("tutte_le_100_foto.zip", "r") as zip_ref:
    zip_ref.extractall("/content/images")
```

---

# Processing Pipeline

The processing pipeline consists of the following steps:

## 1. GPU verification

The NVIDIA GPU is detected using:

```bash
!nvidia-smi
```

---

## 2. Image loading

Images are loaded using Pillow:

```python
img = Image.open(image_path).convert("RGB")
```

---

## 3. CPU to NumPy conversion

Images are converted into NumPy arrays:

```python
img_array = np.array(img)
```

---

## 4. Transfer to GPU memory

The image array is transferred to GPU memory:

```python
gpu_img = cp.asarray(img_array)
```

The GPU device was verified with:

```python
print(gpu_img.device)
```

Expected output:

```
CUDA device 0
```

---

## 5. GPU Image Processing

Brightness enhancement is performed directly on GPU:

```python
gpu_processed = cp.clip(gpu_img + 50, 0, 255)
```

The operation increases pixel intensity while keeping values within the valid range.

---

## 6. Result calculation

The mean pixel intensity is calculated on GPU:

```python
gpu_mean = cp.mean(gpu_processed)
```

Results are stored for each image.

---

# GPU Execution Time

Execution time was measured using CUDA events:

```python
start = cp.cuda.Event()
end = cp.cuda.Event()

start.record()

# GPU processing

end.record()

end.synchronize()

elapsed_time = cp.cuda.get_elapsed_time(start, end) / 1000
```

---

## Execution Results

Dataset:

```
100 TIFF images
```

GPU processing method:

```
CuPy CUDA accelerated computation
```

Execution time:

```
10.84 seconds
```

Processed images:

```
100
```

---

# Execution Validation

The following checks were performed:

## Number of images

```python
print(len(images))
```

Output:

```
100
```

---

## Number of processed results

```python
print(len(gpu_results))
```

Output:

```
100
```

---

## Unique processed images

```python
processed_names = [x[0] for x in gpu_results]

print(len(set(processed_names)))
```

This verifies that each image was processed once.

---

# Execution Evidence

The repository includes execution evidence:

- GPU detection output
- Processing logs
- Execution time measurements
- Screenshots of successful GPU execution

Example evidence:

```
GPU processing completed!

Processed images: 100

Execution time:
10.84 seconds
```

---

# How to Run

## Clone repository

```bash
git clone https://github.com/USERNAME/CUDA-GPU-Accelerated-Image-Processing.git
```

Move into project folder:

```bash
cd CUDA-GPU-Accelerated-Image-Processing
```

---

## Install requirements

```bash
pip install -r requirements.txt
```

---

## Run notebook

Open:

```
GPU_Image_Processing_CUDA.ipynb
```

using:

- Google Colab
- Jupyter Notebook

Enable GPU acceleration before execution.

---

# Requirements

Example `requirements.txt`:

```
cupy-cuda12x
numpy
pillow
matplotlib
opencv-python
```

---

# Project Structure


CUDA-GPU-Accelerated-Image-Processing/
│
├── README.md
├── GPU_Image_Processing.ipynb
├── requirements.txt
│
├── execution_evidence/
│ ├── execution_log.txt
│ ├── screenshots/
│ └── results.txt
│
└── sample_data/
    └── README.txt


# Debugging and Validation Notes

During development, several validation steps were performed:

- GPU availability checks.
- CUDA device verification.
- Image integrity verification.
- Dataset size validation.
- Processed image count verification.

These checks ensured that the GPU pipeline was correctly functioning before measuring performance.

---

# Conclusion

This project demonstrates GPU-based image processing using CUDA acceleration through CuPy.

The final implementation successfully processed 100 TIFF images using GPU computation and measured the execution time of the CUDA-based pipeline.







Development and Validation Workflow


"IMPORTANT!"

The notebook intentionally includes several intermediate validation steps.

Some operations may appear repeated because they were used to verify each stage of the GPU processing pipeline before executing the complete dataset.

These validation steps include:

- checking that the images were correctly loaded;
- verifying grayscale conversion on a single sample image;
- confirming that image files were not corrupted;
- testing CUDA availability;
- verifying successful transfer from CPU memory to GPU memory;
- confirming the detected CUDA device;
- validating the number of processed images;
- measuring GPU execution time.

Keeping these validation steps in the notebook documents the complete development process and demonstrates that the final GPU implementation was thoroughly tested before processing the full dataset.

