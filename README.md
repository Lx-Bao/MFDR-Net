# MFDR-Net

Official PyTorch implementation of **[Lightweight Mamba-Based Frequency Decomposition-Reconstruction Network for V-D-T Salient Object Detection](https://doi.org/10.1109/TMM.2026.3724699)**  
*IEEE Transactions on Multimedia*, 2026

Liuxin Bao, Yuxuan Luo, Xiaofei Zhou, Runmin Cong, Jiuwen Cao, Yu Zhou, and Jiyong Zhang

[Paper](https://ieeexplore.ieee.org/document/11657529) · [VDT-2048 dataset](https://github.com/VDT-2048/VDT-Dataset) · [Saliency maps](https://pan.baidu.com/s/1KjSK7Mzvx3qZiDDtCnhTsQ?pwd=an4a) · [Citation](#citation)

MFDR-Net detects salient objects in aligned visible, depth, and thermal images. A Mamba encoder captures global context across the three modalities. Wavelet decomposition separates fine details from coarse structure so the network can fuse them independently. The decoder then reconstructs the saliency map using inverse wavelet transforms.

## Results on VDT-2048

Results reported in Table I of the paper. **PT** denotes ImageNet-1K encoder pretraining.

| Model | S-measure ↑ | MAE ↓ | Max E-measure ↑ | Max F-measure ↑ |
| --- | ---: | ---: | ---: | ---: |
| MFDR-Net w/o PT | 0.9205 | 0.0030 | 0.9866 | 0.8932 |
| MFDR-Net | **0.9249** | **0.0028** | **0.9884** | **0.8987** |

Encoder weights and trained MFDR-Net checkpoints are currently unavailable in this release. To evaluate the published predictions without training the model, download the [saliency maps](https://pan.baidu.com/s/1KjSK7Mzvx3qZiDDtCnhTsQ?pwd=an4a) from Baidu Netdisk (access code `an4a`) and go to [Evaluation](#4-evaluation).

## Prerequisites

We tested training and inference on Linux with an NVIDIA GPU, Python 3.10.14, PyTorch 2.0.1 (CUDA 11.7), torchvision 0.15.2 and [Mamba](https://github.com/state-spaces/mamba) 1.1.4. Building the CUDA extensions from source requires a matching CUDA toolkit with `nvcc` and a compatible C++ compiler.

## Usage

### 1. Clone the repository

```bash
git clone https://github.com/Lx-Bao/MFDR-Net.git
cd MFDR-Net
conda create -n mfdr python=3.10 -y
conda activate mfdr
```

Install the build tools and PyTorch before installing the CUDA extensions. Run the tests from the repository root to check the wavelet transforms, normalization and a full GPU training step with synthetic inputs.

```bash
python -m pip install setuptools==69.5.1 wheel==0.43.0 packaging==24.2 ninja==1.11.1.1 numpy==1.26.0
python -m pip install torch==2.0.1 torchvision==0.15.2
python -m pip install --no-build-isolation -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Training

Download [VDT-2048](https://github.com/VDT-2048/VDT-Dataset) and use the official split of 1,048 training samples and 1,000 test samples. Each sample must have the same PNG filename in all four folders. The data loader uses `GT/` to find samples in both splits.

```text
VDT-2048/
├── Train/
│   ├── RGB/
│   ├── D/
│   ├── T/
│   └── GT/
└── Test/
    ├── RGB/
    ├── D/
    ├── T/
    └── GT/
```

Set `VDT_ROOT` to the directory containing `Train/` and `Test/`. Training starts from scratch by default (**MFDR-Net w/o PT**).

```bash
export VDT_ROOT=/path/to/VDT-2048
python mtrain_adam.py --data-root "$VDT_ROOT/Train"
```

If you have a compatible ImageNet-1K encoder checkpoint, add `--pretrained /path/to/encoder.pth`. If the checkpoint contains no cross-modal interaction weights, the DIU modules start from their default initialization. The model keeps its 320 × 320 sinusoidal position encoding when the checkpoint uses a different resolution. All other backbone tensors must match.

The default settings are 320 × 320 inputs, Adam, a learning rate of `1e-4`, a batch size of 32, and 125,000 optimization steps. The script saves checkpoints every 10,000 steps and writes the final model to `model/final.pth`.

### 3. Testing

After training, use the full MFDR-Net checkpoint saved in `model/final.pth` to generate predictions for the test set.

```bash
python test_m.py \
    --data-root "$VDT_ROOT/Test" \
    --weights model/final.pth \
    --output output
```

The script saves one grayscale PNG per sample in `output/` at the original ground-truth resolution.

### 4. Evaluation

Pair each predicted saliency map in `output/` with the identically named mask in `$VDT_ROOT/Test/GT/`. The downloaded saliency maps can be evaluated in the same way.

Use [PySODMetrics](https://github.com/lartpang/PySODMetrics) and its [evaluation example](https://github.com/lartpang/PySODMetrics/blob/main/examples/test_metrics.py) to compute S-measure, MAE, and the adaptive, mean, and maximum values of E-measure and F-measure. Use the grayscale predictions directly without applying a fixed threshold.

To measure forward speed and estimate model complexity with three 320 × 320 inputs, run

```bash
python FPS.py --device cuda
python get_flops.py --device cuda
```

## Citation

If you use MFDR-Net or our saliency maps in your research, please cite our work.

```bibtex
@article{bao2026mfdrnet,
  author  = {Bao, Liuxin and Luo, Yuxuan and Zhou, Xiaofei and Cong, Runmin and Cao, Jiuwen and Zhou, Yu and Zhang, Jiyong},
  title   = {Lightweight {Mamba}-Based Frequency Decomposition-Reconstruction Network for {V-D-T} Salient Object Detection},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  doi     = {10.1109/TMM.2026.3724699}
}
```
