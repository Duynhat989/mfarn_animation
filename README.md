# MotionReel AI - MFARN Architecture v0.1

**MFARN (Multi-Frame Conditional Animation Reconstruction Network)** is an experimental neural network architecture designed to reconstruct continuous 2D animations from sparse, independently generated AI keyframe images.

## Architecture Highlights
- **Multi-Scale RGBA Image Encoder:** Weight-shared CNN residual blocks extracting spatial & identity features natively from 4-channel transparent PNGs (RGBA).
- **Temporal Understanding Network:** Transformer Encoder with timestamp embeddings capturing multi-frame temporal motion patterns.
- **Motion Reconstruction Network:** Cross-attention motion decoder predicting bidirectional optical flow, occlusion maps, and confidence fields.
- **Frame Generator with Feature Warping:** U-Net decoder with multi-scale skip connections reconstructing crisp intermediate frames on transparent backgrounds.

## Features
- **Native RGBA Transparency (4 Channels):** Eliminates background haloing and pixel ghosting by learning alpha silhouettes directly.
- **Zero Disk Bottleneck RAM Cache:** High-throughput streaming loader for local GPU experimentation.
- **Dynamic AI-Jitter Simulation:** Robust against geometric and position misalignments in AI-generated keyframes.

## Quick Start
```bash
# 1. Install dependencies
pip install torch torchvision numpy opencv-python pillow einops

# 2. Pre-cache dataset to RAM (RGBA format)
python cache_data.py

# 3. Train
python train_overnight.py
```
