# Image Filtering and Enhancement (VITMAS AI/ML Task-2)

## Requirements
Python 3.x with `numpy`, `opencv-python`, `matplotlib`, and `scikit-image` installed inside an activated virtual environment (`.venv`).

## How to Run
Create and activate a virtual environment (`.venv`), install `numpy`, `opencv-python`, `matplotlib`, and `scikit-image`, and run `python filter_eval.py` (or `python3 filter_eval.py`). On the first run, `make_dataset()` generates 20 deterministic grayscale clean/noisy salt-and-pepper image pairs in `data/clean` and `data/noisy`.

## Output File Behavior
Running `filter_eval.py` overwrites `task2_comparison.png` in place on each execution rather than generating new numbered or timestamped files.

## Filters and Results
The script evaluates a from-scratch NumPy 3x3 convolution (`scratch_3x3`), OpenCV Gaussian blur (`gaussian_cv`), and OpenCV median filtering (`median_cv`) across 20 pairs, saving side-by-side images and pixel intensity histograms to `task2_comparison.png`. From the latest run, `median_cv` performed best (Mean PSNR `44.00`, Mean SSIM `0.9926`), while `scratch_3x3` and `gaussian_cv` both scored Mean PSNR `24.59` and Mean SSIM `0.5412` because linear smoothing blurs impulse noise and edges compared to non-linear rank filtering.

## Dataset and Safeguards
Synthetic salt-and-pepper pairs are generated locally when absent, and outputs are clipped to `[0.0, 1.0]` with `data_range=1.0` before computing PSNR and SSIM.