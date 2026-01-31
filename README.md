# Skeleton-based Action Recognition via Spectral Filtering & Dynamic Prototypes

This repository contains the implementation of the paper (work in progress): "Based on Frequency Domain Filtering and Dynamic Prototype Memory Skeleton Action Recognition".

## 🚀 Key Features

We propose a novel architecture to address the limitations of existing GCNs in capturing frequency information and long-tail distribution:

- **SDFR (Spectral Dynamic Filtering & Reconstruction): - Utilizes FFT/IFFT to transform skeleton sequences into the frequency domain.
  - Applies a Learnable Frequency Mask to filter out high-frequency noise adaptively.
- DPM (Dynamic Prototype Memory): - Updates class prototypes dynamically using Exponential Moving Average (EMA)
  - Aligns features across different views/domains via Prototype Contrastive Learning.

## 🛠️ Requirements

- Python >= 3.8
- PyTorch >= 1.10
- PyTorch Geometric (PyG)

## 📂 Model Architecture

The core implementation of the SDFR and DPM modules can be found in `model/dga_gcn.py`.