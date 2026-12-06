<p align="center">
<h1 align="center">HOP3D: Learning Hierarchical Orthogonal Prototypes for Generalized Few-Shot 3D Point Cloud Segmentation</h1>
<p align="center">
  <strong>Yifei Zhao, Fanyu Zhao, Zhongyuan Zhang, Shengtang Wu, Yixuan Lin, Yinsheng Li</strong>
</p>
</p>

<p align="center">
  <strong>ICME 2026 (Accept)</strong>
</p>

<p align="center">
  <a href="https://github.com/fdueblab-HOP3D/HOP3D"><strong>[Code]</strong></a>
  · <a href="https://fdueblab-hop3d.github.io/static/pdfs/ICME_2026_Paper_HOP3D.pdf"><strong>[Paper]</strong></a>
  · <a href="https://fdueblab-hop3d.github.io/"><strong>[Project Page]</strong></a>
</p>

<p align="center">
  <img src="figs/framework.png" alt="HOP3D Framework Overview" width="920"/>
</p>

Welcome to the official PyTorch implementation repository of **HOP3D** for **generalized few-shot 3D point cloud semantic segmentation (GFS-3DS)**.
HOP3D targets the stability–plasticity trade-off: adapting to novel classes from only a few annotations while **preserving base-class performance**.

> **⚠️ Note**: This codebase is developed on top of the open-source implementation of **GFS-VL** ([repo](https://github.com/ZhaochongAn/GFS-VL)).

## 📖 Abstract

Generalized few-shot 3D point cloud segmentation aims to adapt to novel classes from only a few annotations while maintaining strong performance on base classes, but this remains challenging due to the inherent stability–plasticity trade-off.
We present **HOP3D**, a unified framework that learns **hierarchical orthogonal prototypes** with an **entropy-based few-shot regularizer** to enable robust novel-class adaptation without degrading base-class performance.
HOP3D introduces hierarchical orthogonalization that decouples base and novel learning at both the gradient and representation levels, effectively mitigating base–novel interference.
To further enhance adaptation under sparse supervision, we incorporate an entropy-based regularizer that leverages predictive uncertainty to refine prototype learning and promote balanced predictions.

## 🎯 Key Features

- **Hierarchical Orthogonalization (HOP-Net)**:
  - **HOP-Grad**: orthogonal gradient projection during Phase 2 to suppress base-forgetting updates.
  - **HOP-Rep**: orthogonal prototype subspaces to improve base/novel separability in representation space.
- **Entropy-based Few-Shot Regularizer (HOP-Ent)**:
  - Conditional entropy minimization + marginal entropy maximization for confident and balanced novel predictions.
- **No test-time optimization**: HOP-Ent is trained end-to-end in Phase 2.

## 🏗️ Framework Overview

The two-stage training pipeline is illustrated below (Phase 1: base pretraining + gradient-basis construction; Phase 2: few-shot adaptation with HOP-Grad/HOP-Rep/HOP-Ent):

See the overview figure at the top of this page.

## 📊 Results

**Performance on ScanNet200 and ScanNet++ (mIoU-B / mIoU-N / mIoU-A / HM).**

### ScanNet200

| Method | 5-shot B | 5-shot N | 5-shot A | 5-shot HM | 1-shot B | 1-shot N | 1-shot A | 1-shot HM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fully Sup. | 68.70 | 39.32 | 45.51 | 50.02 | 68.70 | 39.32 | 45.51 | 50.02 |
| PIFS | 28.78 | 3.82 | 9.07 | 6.71 | 17.84 | 2.87 | 6.02 | 4.88 |
| attMPTI | 37.13 | 4.99 | 11.76 | 8.79 | 54.84 | 3.28 | 14.14 | 6.17 |
| COSeg | 57.67 | 5.21 | 16.25 | 9.54 | 47.03 | 4.03 | 13.09 | 7.42 |
| GW | 59.28 | 8.30 | 19.03 | 14.55 | 55.23 | 6.47 | 16.74 | 11.56 |
| GFS-VL | 67.17 | 31.18 | 38.76 | 42.59 | 67.25 | 28.89 | 36.97 | 40.42 |
| **HOP3D (ours)** | **67.36** | **34.38** | **41.32** | **45.52** | **68.45** | **31.80** | **39.52** | **43.42** |

### ScanNet++

| Method | 5-shot B | 5-shot N | 5-shot A | 5-shot HM | 1-shot B | 1-shot N | 1-shot A | 1-shot HM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fully Sup. | 65.45 | 37.24 | 48.53 | 47.47 | 65.45 | 37.24 | 48.53 | 47.47 |
| PIFS | 39.98 | 5.74 | 19.44 | 10.03 | 36.66 | 4.95 | 17.63 | 8.71 |
| attMPTI | 55.89 | 4.19 | 24.87 | 7.78 | 53.16 | 3.55 | 23.40 | 6.66 |
| COSeg | 59.34 | 6.96 | 27.91 | 12.45 | 58.49 | 6.24 | 27.14 | 11.26 |
| GW | 51.35 | 11.03 | 27.16 | 18.15 | 46.71 | 6.63 | 22.66 | 11.59 |
| GFS-VL | 60.49 | 21.40 | 37.04 | 31.61 | 60.02 | 17.90 | 34.75 | 27.56 |
| **HOP3D (ours)** | **62.40** | **23.70** | **39.18** | **34.34** | **61.72** | **19.23** | **36.23** | **29.32** |

## 🖼️ Qualitative Results

<p align="center">
  <img src="figs/main_vis.png" alt="Qualitative results on ScanNet200" width="920"/>
</p>
<p align="center"><em>Qualitative comparison on ScanNet200 (Query / GT / GFS-VL / HOP3D).</em></p>

## 🔬 Analysis / Ablations

### Ablation on ScanNet200 (1-shot)

| HOP-Net | HOP-Ent | mIoU-B | mIoU-N | mIoU-A | HM |
|---:|---:|---:|---:|---:|---:|
|  |  | 67.64 | 28.80 | 36.98 | 40.39 |
| ✓ (HOP-Rep only) |  | 68.67 | 29.46 | 37.71 | 41.23 |
| ✓ (HOP-Grad only) |  | 68.79 | 29.19 | 37.53 | 40.98 |
| ✓ (HOP-Net) |  | **69.30** | 30.52 | 38.69 | 42.37 |
| ✓ (HOP-Net) | ✓ (marginal only) | 67.11 | 30.79 | 38.43 | 42.20 |
| ✓ (HOP-Net) | ✓ (full HOP-Ent) | 68.45 | **31.80** | **39.52** | **43.42** |

## 🚀 Installation

```bash
git clone https://github.com/fdueblab-HOP3D/HOP3D.git
cd HOP3D
```

### Code Entry Points

- **Training**: `tools/train.py` (wrapped by `scripts/train.sh`)
- **Testing**: `tools/test.py` (wrapped by `scripts/test.sh`)
- **Configs**: `configs/<dataset>/*.py`
  - ScanNet200: `configs/scannet200/phase1_ogd_256.py`, `configs/scannet200/phase2_entropy_256_k1.py`, `configs/scannet200/phase2_entropy_256_k5_5.py`
  - ScanNet++: `configs/scannetpp/phase1_ogd_256.py`, `configs/scannetpp/phase2_entropy_256_k1_5.py`, `configs/scannetpp/phase2_entropy_256_k5_5.py`

### Environment Setup

This repo inherits CUDA extensions and dependencies from GFS-VL / Pointcept / RegionPLC (PLA). Below is a minimal, commonly-used setup; for full details and troubleshooting, see the [GFS-VL repository](https://github.com/ZhaochongAn/GFS-VL).

**Requirements (tested)**:
- CUDA 11.8+
- PyTorch 1.13+ (GFS-VL baseline used PyTorch 2.1.0 + cu118)

**1) Create environment and install PyTorch (example, cu118)**:

```bash
python -m venv hop3d
source hop3d/bin/activate
pip install --upgrade pip
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

**2) Install Python deps (minimal set)**:

```bash
pip install h5py pyyaml ninja sharedarray tensorboard tensorboardx addict einops scipy plyfile termcolor timm urllib3 fsspec==2024.2.0 easydict==1.13 yapf==0.40.1
pip install torch-cluster torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install torch-geometric
pip install git+https://github.com/openai/CLIP.git
pip install flash-attn --no-build-isolation
pip install spconv-cu118
```

**3) Build CUDA ops**:

```bash
cd libs/pointops
TORCH_CUDA_ARCH_LIST="8.0" python setup.py install
cd ../../libs/pointops2
TORCH_CUDA_ARCH_LIST="8.0" python setup.py install
cd ../..
```

**4) Install RegionPLC (PLA) deps (required for 3D-VLM pseudo labels)**:

```bash
cd pointcept/models/PLA
TORCH_CUDA_ARCH_LIST="8.0" python3 setup.py develop
cd ../..
```

## 📁 Dataset Preparation

We follow the Pointcept data format. The preprocessing scripts are included in this repo.

**ScanNet200**:

```bash
python pointcept/datasets/preprocessing/scannet/preprocess_scannet.py \
  --dataset_root ${RAW_SCANNET_DIR} \
  --output_root ${PROCESSED_SCANNET_DIR}

ln -s ${PROCESSED_SCANNET_DIR} ./data/ScanNet200
```

**ScanNet++**:

```bash
python pointcept/datasets/preprocessing/scannetpp/preprocess_scannetpp.py \
  --dataset_root ${RAW_SCANNETPP_DIR} \
  --output_root ${PROCESSED_SCANNETPP_DIR} \
  --num_workers ${NUM_WORKERS}

python pointcept/datasets/preprocessing/sampling_chunking_data.py \
  --dataset_root ${PROCESSED_SCANNETPP_DIR} \
  --grid_size 0.01 \
  --chunk_range 6 6 \
  --chunk_stride 3 3 \
  --split train \
  --num_workers ${NUM_WORKERS}

ln -s ${PROCESSED_SCANNETPP_DIR} ./data/ScanNetpp
```

## 🏃 Training (Two Stages)

All commands below use config names **without** the `.py` suffix.

**Phase 1 (base pretraining + gradient basis construction)**:

```bash
sh scripts/train.sh -p python -d scannet200 -c phase1_ogd_256 -n OGD_phase1_256 -g 8
sh scripts/train.sh -p python -d scannetpp  -c phase1_ogd_256 -n OGD_phase1_256 -g 8
```

**Phase 2 (few-shot adaptation; 1-shot / 5-shot)**:

```bash
# ScanNet200
sh scripts/train.sh -p python -d scannet200 -c phase2_entropy_256_k1   -n HOP3D_phase2_k1 -g 8
sh scripts/train.sh -p python -d scannet200 -c phase2_entropy_256_k5_5 -n HOP3D_phase2_k5 -g 8

# ScanNet++
sh scripts/train.sh -p python -d scannetpp -c phase2_entropy_256_k1_5  -n HOP3D_phase2_k1 -g 8
sh scripts/train.sh -p python -d scannetpp -c phase2_entropy_256_k5_5  -n HOP3D_phase2_k5 -g 8
```

> Important: Phase-2 configs contain paths such as `backbone_weight` and `vlm_3d_weight`. Please update them in `configs/.../phase2_*.py` to match your local checkpoints.

## 🔍 Evaluation & Visualization

**Evaluation** (example: ScanNet200 1-shot):

```bash
sh scripts/test.sh -p python -d scannet200 -c phase2_entropy_256_k1 -n HOP3D_phase2_k1 -w model_best -g 8
```

**Export visualization `.npy` files**:

```bash
sh scripts/test.sh -p python -d scannet200 -c phase2_entropy_256_k1 -n HOP3D_phase2_k1 -w model_best -g 8 -o vis vis_results/scannet200_k1
```

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hop3d2026,
  title={Learning Hierarchical Orthogonal Prototypes for Generalized Few-Shot 3D Point Cloud Segmentation},
  author={Yifei Zhao, Fanyu Zhao, Zhongyuan Zhang, Shengtang Wu, Yixuan Lin, Yinsheng Li},
  booktitle={ICME},
  year={2026}
}
```

## 🙏 Acknowledgements

This repository is built upon the excellent open-source codebases of **GFS-VL** ([repo](https://github.com/ZhaochongAn/GFS-VL)), **Pointcept**, and **RegionPLC (PLA)**. We thank all authors and contributors.

If you use the GFS-VL baseline, please also cite:

```bibtex
@inproceedings{an2025generalized,
  title={Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model},
  author={An, Zhaochong and Sun, Guolei and Liu, Yun and Li, Runjia and Han, Junlin and Konukoglu, Ender and Belongie, Serge},
  booktitle={CVPR},
  year={2025}
}
```

