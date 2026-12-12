# MGC-PU

**MGC-PU: A Multi-GPU Collaborative Framework for Large-Scale InSAR Phase Unwrapping**

This repository provides the inference implementation of MGC-PU for large-scale InSAR phase unwrapping. It retains the RUI backbone, the full macro-local Global Feature Stitcher (GFS), Halo-based spatial partitioning, and overlap-aware reconstruction (offset alignment and linear feather blending). Halo-anchored IC-HG supervision is used only during training. Training and ablation scripts are not included.

## Installation

Use Python 3.9 or later and a PyTorch build compatible with your CUDA environment (four CUDA GPUs and NCCL for the paper configuration).

```bash
pip install -r requirements.txt
```

## Pretrained Models

The pretrained model weights can be downloaded from the [GitHub Releases](https://github.com/MatrixExploreLab/MGC-PU/releases) page.

| Input Resolution | Pretrained Weights |
| :---: | :---: |
| 256 × 256 | [Download](https://github.com/MatrixExploreLab/MGC-PU/releases/download/v1.0.0/mgc_pu_256.pth) |
| 512 × 512 | Currently unavailable |
| 1024 × 1024 | [Download](https://github.com/MatrixExploreLab/MGC-PU/releases/download/v1.0.0/mgc_pu_1024.pth) |
| 2048 × 2048 | [Download](https://github.com/MatrixExploreLab/MGC-PU/releases/download/v1.0.0/mgc_pu_2048.pth) |

Please place the downloaded model weights in the `weights/` directory.

The pretrained weights for the 512 × 512 resolution are currently unavailable.

## Input data

Each MATLAB `.mat` file must contain a finite, real-valued 2D wrapped phase array in radians at the selected resolution. The default variable name is `interf` (simulated data); use `phase11` for the original real-data format. Optional reference phase arrays use `origin` (simulated) or `unw11` (real data). Use MATLAB v7 or earlier MAT files (not HDF5/v7.3). No ground truth is required for inference.

## Inference

### Four-GPU spatial parallelism (paper configuration)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 inference.py --size 2048 --input data/test_in --output results/2048
```

For other resolutions, change `--size` and the input path. The default checkpoint path is selected by resolution. The 512 checkpoint is currently unavailable.

### Simulated data with reference-based evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 inference.py --size 256 --input data/test_in --gt-dir data/test_gt --output results/256
```

Reference files must have the same filenames as input files. The mean RMSE is the arithmetic mean of the per-interferogram RMSE values after reference-based global offset correction.

### Real-world data

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 inference.py --size 2048 --input data/real.mat --input-key phase11 --gt-in-input --gt-key unw11 --output results/real
```

Omit `--gt-in-input --gt-key unw11` if no reference is available. `--input` accepts a single MAT file or a directory.

### Optional single-device inference

For convenience, serial inference retains four spatial partitions and the same GFS canvas and reconstruction, but executes them on one device. This is not the paper's four-GPU configuration and does not reproduce its per-GPU memory or runtime results. Large inputs may exceed available memory.

```bash
python inference.py --serial --device cpu --size 256 --input data/test.mat --output results/256
```

Use `--device cuda` for single-GPU inference.

## Outputs

Each input produces `<filename>_result.mat` with `input` (wrapped phase) and `output` (unwrapped prediction in radians, without reference-based correction). With a reference, it also contains `gt`, `aligned_output`, `evaluation_offset`, and `rmse`; `rmse.csv` records individual and mean RMSE. Reference-based alignment is solely for evaluation, never for network inference or partition stitching.

## Basic checks

```bash
python -m unittest discover -s tests
```

## Citation

If you use MGC-PU, please cite **MGC-PU: A Multi-GPU Collaborative Framework for Large-Scale InSAR Phase Unwrapping**, by Jialong Gong, Lifan Zhou, Hanwen Yu, Hao Liu, Yan Yan, Wei Liu, Li Cheng, Xin Ye, Huanghao Feng, and Vito Pascazio. Final publication metadata can be added when available.
