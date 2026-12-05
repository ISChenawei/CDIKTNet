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

CDIKTNet learns a shared representation for drone and satellite image retrieval. Stage 1 learns from paired images. Stage 2 adapts the Stage 1 backbone using unpaired images and can continue from a checkpoint adapted in another domain.

## Installation

Use Python 3.11 and install matching PyTorch and torchvision builds for your system. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
conda create -n cdiktnet python=3.11 -y
conda activate cdiktnet
python -m pip install -r requirements.txt
```

Run the examples from the repository root. The multi-line commands use Bash syntax, which also works in Git Bash on Windows.

## <a name="datasets"></a><a name="dataset-access"></a> Dataset Access

| Dataset | CLI name | Supported stages |
| --- | --- | --- |
| [University-1652](https://github.com/layumi/University1652-Baseline) | `university1652` | Stage 1 and Stage 2 |
| [SUES-200](https://github.com/Reza-Zhu/SUES-200-Benchmark) | `sues200` | Stage 1 and Stage 2 |
| [DenseUAV](https://github.com/Dmmm1997/DenseUAV) | `denseuav` | Stage 2 |

## Dataset Structure

Use the benchmark dataset directory as `--data-root`. University-1652 and DenseUAV use `train/` and `test/`. SUES-200 uses `Training/<height>/` and `Testing/<height>/`. See the [dataset guide](docs/datasets.md) for the drone, satellite, query, and gallery folders.

For a raw SUES-200 download, build the benchmark split first. This example prepares 150 m. The other supported heights are 200, 250, and 300 m.

```bash
python prepare_data.py sues200 \
  --source data/raw/SUES-200-512x512 \
  --output data/SUES-200 --altitude 150
```

## <a name="data-preprocessing"></a> ⚙️ Data Preprocessing

**Before Stage 2, run the script for the dataset you plan to adapt on.** Each training script writes a separate `drone/` and `satellite/` pool. Pass that output directory to Stage 2 as `--train-root`.

### University-1652

Create 49 copies of the first satellite image per scene. The example uses the Stage 1 manifest for same-domain adaptation, so run Stage 1 first.

```bash
python data_process/process_U1652.py \
  --source data/University-1652 \
  --output data/stage2/u1652 \
  --labeled-pairs runs/u1652-stage1/labeled_pairs.csv
```

### SUES-200

Create 49 copies of the first satellite image per scene at the selected height. This example prepares the 150 m target domain.

```bash
python data_process/process_SUES-200.py \
  --source data/SUES-200 \
  --output data/stage2/sues150 --altitude 150
```

### DenseUAV

Create two copies of every satellite training image. The test script prepares separate query and gallery folders for H80, H90, and H100.

```bash
python data_process/process_DenseUAV.py \
  --source data/DenseUAV \
  --output data/stage2/denseuav

python data_process/process_DenseUAV_test.py \
  --source data/DenseUAV \
  --output data/stage2/denseuav-test
```

The [dataset guide](docs/datasets.md#stage-2-training-pools) covers older directory layouts and already expanded datasets.

## Project Structure

```text
CDIKTNet/
├── data_process/        # Stage 2 preprocessing scripts
├── docs/datasets.md     # Dataset layout and preprocessing details
├── prepare_data.py      # Benchmark split preparation
├── train_stage1.py      # Paired training
├── train_stage2.py      # Unpaired adaptation and retrieval
├── stage1/
└── stage2/
```

## Training

### Stage 1 — Paired initialization

Train on 2% of the University-1652 image pairs. The run saves `weights_end.pth` and `labeled_pairs.csv`. Use `--label-ratio 0.10` for 10% supervision or `--label-ratio 1.0` for full supervision.

```bash
python train_stage1.py --dataset university1652 \
  --data-root data/University-1652 --label-ratio 0.02 \
  --output-dir runs/u1652-stage1
```

### Stage 2 — Unpaired adaptation

Run the matching [preprocessing script](#data-preprocessing) first. The example below adapts on the University-1652 pool prepared with the Stage 1 manifest.

```bash
python train_stage2.py --dataset university1652 \
  --data-root data/University-1652 --train-root data/stage2/u1652 \
  --init-checkpoint runs/u1652-stage1/weights_end.pth \
  --output-dir runs/u1652-stage2
```

For cross-domain adaptation, prepare the target dataset without a Stage 1 manifest. Run Stage 2 with the target dataset and its prepared `--train-root`, and set `--init-checkpoint` to the source **Stage 2** checkpoint. For SUES-200, use the same `--altitude` in preprocessing and training.

## Evaluation

Use `--eval-only` with the checkpoint and benchmark data root. Evaluation reports Recall@K and mean average precision (AP). University-1652 and SUES-200 also support `--direction satellite-to-drone`.

```bash
python train_stage2.py --dataset university1652 \
  --data-root data/University-1652 --eval-only \
  --checkpoint runs/u1652-stage2/weights_end.pth
```

For height-specific DenseUAV retrieval, select the test directory created by the preprocessing script, for example `--test-root data/stage2/denseuav-test/H80/test`. Use the benchmark dataset as `--data-root`.

## Pre-trained Checkpoints

Download the [CDIKTNet checkpoints from Google Drive](https://drive.google.com/drive/folders/1Y4EOSx4ZJoCSX_ti6gpUt6cvAOMyGJSz?usp=drive_link). Pass the downloaded weight file to `--checkpoint` in the evaluation command and select the matching dataset and altitude.

## Reproduction Notes

- The defaults are 384 × 384 images and a training batch size of 64. Stage 1 uses AdamW at `0.001` for one epoch. Stage 2 uses SGD at `0.00025` for 30 epochs.
- Stage 2 uses the related self-supervised adaptation objective described below. End-to-end execution has been checked on synthetic data. Benchmark reproduction requires the original data and experiment settings.

## License and Acknowledgments

CDIKTNet uses the Apache License 2.0. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) for upstream credits and file-specific terms.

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
