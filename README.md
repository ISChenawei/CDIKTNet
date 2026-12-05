<p align="left">
  <img src="access/1.svg" alt="Description of the image" style="width:80%;">
</p>

<h1 align="center">From Limited Labels to Open Domains: An Efficient Learning Method for Drone-view Geo-Localization</h1>

<p align="center">
  <strong>Zhongwei Chen</strong><sup>1,2,3</sup>,
  <strong>Zhao-Xu Yang</strong><sup>1,2,3,*</sup>,
  <strong>Hai-Jun Rong</strong><sup>1,2,3,*</sup>,
  <strong>Jiawei Lang</strong><sup>1,2,3</sup>,
  <strong>Guoqi Li</strong><sup>4,5,6</sup>
</p>

<p align="center">
  <sup>1</sup>School of Aerospace Engineering, Xi'an Jiaotong University<br>
  <sup>2</sup>State Key Laboratory for Strength and Vibration of Mechanical Structures<br>
  <sup>3</sup>Shaanxi Key Laboratory of Environment and Control for Flight Vehicle<br>
  <sup>4</sup>Institute of Automation, Chinese Academy of Sciences<br>
  <sup>5</sup>School of Artificial Intelligence, University of Chinese Academy of Sciences<br>
  <sup>6</sup>Peng Cheng Laboratory<br>
  <sup>*</sup>Corresponding authors
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11622851/"><img src="https://img.shields.io/badge/Paper-IEEE-00629B?logo=ieee&amp;logoColor=white" alt="IEEE paper"></a>
  <a href="https://arxiv.org/abs/2503.07520"><img src="https://img.shields.io/badge/arXiv-2503.07520-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv preprint"></a>
  <a href="https://drive.google.com/drive/folders/1Y4EOSx4ZJoCSX_ti6gpUt6cvAOMyGJSz?usp=drive_link"><img src="https://img.shields.io/badge/Model-Download-2E8B57" alt="Download CDIKTNet checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-D22128" alt="Apache 2.0 license"></a>
</p>

<p align="center"><em>IEEE Transactions on Multimedia, 2026</em></p>

<p align="center">
  <img src="access/2.svg" alt="Description of the image" style="width:100%;">
  <img src="access/4.svg" alt="Description of the image" style="width:100%;">
</p>

[News](#news) · [Contents](#table-of-contents) · [Dataset Access](#dataset-access) · [Data Preprocessing](#data-preprocessing) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

## <a name="news"></a> 🔥 News

- **April 15, 2026** · CDIKTNet was accepted by *IEEE Transactions on Multimedia*.
- **March 10, 2025** · The CDIKTNet preprint first appeared on [arXiv](https://arxiv.org/abs/2503.07520v1).

---

## <a name="table-of-contents"></a> 📚 Table of Contents

- [News](#news)
- [Overview](#overview)
- [Installation](#installation)
- [Dataset Access](#dataset-access)
- [Dataset Structure](#dataset-structure)
- [Data Preprocessing](#data-preprocessing)
- [Project Structure](#project-structure)
- [Training](#training)
- [Evaluation](#evaluation)
- [Pre-trained Checkpoints](#pre-trained-checkpoints)
- [Reproduction Notes](#reproduction-notes)
- [License and Acknowledgments](#license-and-acknowledgments)
- [Citation](#citation)

## Overview

**CDIKTNet** is a cross-domain invariant knowledge transfer network for drone-to-satellite and satellite-to-drone retrieval. It learns a shared representation from paired drone and satellite images, then adapts the representation to unlabeled image collections in the same domain or a new domain.

| Stage | Role | Entry point |
| --- | --- | --- |
| Stage 1 | The Cross-Domain Invariance Sub-network (CDIS) learns structural and spatial invariance from paired images. | `train_stage1.py` |
| Stage 2 | The transfer stage adapts the shared ConvNeXt backbone using per-view clustering, pseudo-labels, contrastive learning, and memory banks. | `train_stage2.py` |

## Installation

Use Python 3.11. Install matching PyTorch and torchvision builds for your system, then install the project dependencies. The verification environment used PyTorch 2.6.0 and torchvision 0.21.0. Training supports CUDA. FAISS neighbor search runs on the CPU. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
conda create -n cdiktnet python=3.11 -y
conda activate cdiktnet
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Use a new output directory for each training run.

## <a name="datasets"></a><a name="dataset-access"></a> 💾 Dataset Access

| Dataset | CLI name | Supported workflows |
| --- | --- | --- |
| [University-1652](https://github.com/layumi/University1652-Baseline) | `university1652` | Stage 1, Stage 2, and retrieval in both directions |
| [SUES-200](https://github.com/Reza-Zhu/SUES-200-Benchmark) | `sues200` | Stage 1, Stage 2, and retrieval in both directions at 150, 200, 250, or 300 m |
| [DenseUAV](https://github.com/Dmmm1997/DenseUAV) | `denseuav` | Stage 2 adaptation and drone-to-satellite retrieval |

## <a name="dataset-structure"></a> 📁 Dataset Structure

Set `--data-root` to the benchmark dataset directory. University-1652 and DenseUAV use `train/` and `test/`. SUES-200 uses `Training/<height>/` and `Testing/<height>/`. The [dataset guide](docs/datasets.md) lists the expected training views and evaluation folders.

## <a name="data-preprocessing"></a> ⚙️ Data Preprocessing

### Prepare the SUES-200 benchmark split

For a raw SUES-200 download, prepare the benchmark split first. The following example prepares the 150 m split. Omit `--altitude` to prepare all four heights.

```bash
python prepare_data.py sues200 --source data/raw/SUES-200-512x512 --output data/SUES-200 --altitude 150
```

### Prepare separate Stage 2 image pools

Run `prepare_data.py stage2` to write a dedicated training directory with `drone/` and `satellite/` views. It applies the original satellite sampling rules and leaves the benchmark data available for Stage 1 and evaluation.

| Dataset | Satellite preparation |
| --- | --- |
| University-1652 | Create 49 copies of the first satellite image per scene, starting with `image-01`. |
| SUES-200 | Create 49 copies of the first satellite image per scene at the selected height, starting with `00`. |
| DenseUAV | Create two copies of every satellite image, numbered sequentially within each scene. |

Use `--labeled-pairs` during preparation for same-domain adaptation. The [dataset guide](docs/datasets.md#stage-2-training-pools) covers native and legacy layouts, preprocessed datasets, and altitude-specific DenseUAV evaluation.

## <a name="project-structure"></a> 📂 Project Structure

```text
CDIKTNet/
├── access/              # Paper figures
├── docs/datasets.md     # Benchmark layouts and preprocessing
├── prepare_data.py
├── train_stage1.py
├── train_stage2.py
├── stage1/              # Paired initialization
└── stage2/              # Unpaired adaptation
```

## Training

| Setting | Workflow |
| --- | --- |
| Fully supervised | Run Stage 1 with `--label-ratio 1.0` and evaluate its checkpoint. |
| Same-domain few-shot | Run Stage 1 with `--label-ratio 0.02` or `0.10`, prepare the unlabeled source pool using the Stage 1 manifest, then run Stage 2. |
| Cross-domain | Complete both source-domain stages and run Stage 2 again on the target domain, using the source Stage 2 checkpoint. |

### Stage 1 — Paired initialization

Train on 2% of the University-1652 image pairs. The labeled subset is sampled using `--subset-seed`, which defaults to `23`. The run writes `weights_end.pth` and `labeled_pairs.csv`.

```bash
python train_stage1.py --dataset university1652 --data-root data/University-1652 --label-ratio 0.02 --output-dir runs/u1652-stage1
```

### Stage 2 — Same-domain adaptation

Prepare the source training pool using the Stage 1 manifest, then initialize Stage 2 with the Stage 1 checkpoint. Preparation excludes the selected drone observations. A satellite reference can remain when unlabeled drone observations from its scene remain.

```bash
python prepare_data.py stage2 --dataset university1652 --source data/University-1652 --output data/stage2/u1652 --labeled-pairs runs/u1652-stage1/labeled_pairs.csv
python train_stage2.py --dataset university1652 --data-root data/University-1652 --train-root data/stage2/u1652 --init-checkpoint runs/u1652-stage1/weights_end.pth --output-dir runs/u1652-stage2
```

The prepared directory already contains the expanded satellite pool and the manifest has already been applied. Stage 2 detects this layout automatically.

### Cross-domain adaptation

For the **2% source / 0% target** setting, prepare the target train split without a labeled-pair manifest and initialize from the adapted source checkpoint. This example transfers from University-1652 to SUES-200 at 150 m.

```bash
python prepare_data.py stage2 --dataset sues200 --source data/SUES-200 --altitude 150 --output data/stage2/sues150
python train_stage2.py --dataset sues200 --data-root data/SUES-200 --train-root data/stage2/sues150 --altitude 150 --init-checkpoint runs/u1652-stage2/weights_end.pth --output-dir runs/sues150-stage2
```

## Evaluation

The evaluation scripts report Recall@K and mean average precision (AP). The examples below evaluate the Stage 1 model on University-1652 and the adapted model on SUES-200. The default retrieval direction is drone-to-satellite. Use `--direction satellite-to-drone` for the reverse direction on University-1652 or SUES-200.

```bash
python train_stage1.py --dataset university1652 --data-root data/University-1652 --eval-only --checkpoint runs/u1652-stage1/weights_end.pth
python train_stage2.py --dataset sues200 --data-root data/SUES-200 --altitude 150 --eval-only --checkpoint runs/sues150-stage2/weights_end.pth
```

Stage 2 can also evaluate a compatible Stage 1 checkpoint on the target domain before adaptation. Run `python train_stage1.py --help` or `python train_stage2.py --help` for the complete options.

## Pre-trained checkpoints

Download the [pre-trained CDIKTNet checkpoints from Google Drive](https://drive.google.com/drive/folders/1Y4EOSx4ZJoCSX_ti6gpUt6cvAOMyGJSz?usp=drive_link). In the [evaluation commands](#evaluation), set `--checkpoint` to the downloaded file and select the corresponding dataset and, for SUES-200, altitude.

For newly trained models, both stages write `weights_end.pth`. Stage 1 also writes `weights_best.pth` when evaluation runs during training. Enable the same selection in Stage 2 with `--eval-every N`. Stage 1 uses ImageNet-pretrained ConvNeXt weights for initialization by default.

## Reproduction notes

- The training defaults use 384 × 384 images and a batch size of 64. Stage 1 runs for one epoch with AdamW at `0.001`. Stage 2 runs for 30 epochs with SGD at `0.00025`.
- Stage 2 defaults to DBSCAN radii of `0.40` for drone embeddings and `0.30` for satellite embeddings, with a minimum neighborhood size of four. The `--iters` option defaults to one update per epoch. Use `--iters 0` to visit the full drone sampler each epoch.
- The Stage 2 implementation uses the self-supervised adaptation objective from the related work below. Its training objective differs from the combined objective described in the CDIKTNet paper. The released entry points and checkpoint handoffs have been verified on synthetic data. Reproducing the paper's benchmark scores requires the original data and experiment settings.

## License and acknowledgments

CDIKTNet uses the Apache License 2.0. The supervised stage draws on DAC, and the adaptation stage draws on the authors' earlier self-supervised retrieval work. File-specific terms and upstream credits are recorded in the third-party notices. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

If you use CDIKTNet in your research, please cite the [IEEE Transactions on Multimedia paper](https://doi.org/10.1109/TMM.2026.3716759).

```bibtex
@ARTICLE{11622851,
  author={Chen, Zhongwei and Yang, Zhao-Xu and Rong, Hai-Jun and Lang, Jiawei and Li, Guoqi},
  journal={IEEE Transactions on Multimedia},
  title={From Limited Labels to Open Domains: An Efficient Learning Method for Drone-View Geo-Localization},
  year={2026},
  volume={28},
  pages={12390--12402},
  doi={10.1109/TMM.2026.3716759}
}
```

If you use the self-supervised adaptation implementation, please also cite the [IEEE Transactions on Neural Networks and Learning Systems paper](https://doi.org/10.1109/TNNLS.2026.3696684).

```bibtex
@ARTICLE{11540350,
  author={Chen, Zhongwei and Yang, Zhao-Xu and Rong, Hai-Jun and Li, Guoqi},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  title={Without Paired Labeled Data: End-to-End Self-Supervised Learning for Drone-View Geo-Localization},
  year={2026},
  volume={37},
  number={11},
  pages={6014--6028},
  doi={10.1109/TNNLS.2026.3696684}
}
```
