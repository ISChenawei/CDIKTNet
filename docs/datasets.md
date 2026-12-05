# Dataset preparation

Run the commands from the repository root. Set `--data-root` to the directory of a single dataset. The preparation commands copy images into a new directory, so use a separate path for each output.

## University-1652

Use the official training and test split directly. [Dataset access and layout](https://github.com/layumi/University1652-Baseline#about-dataset)

```text
University-1652/
  train/
    drone/<scene_id>/
    satellite/<scene_id>/
  test/
    query_drone/<scene_id>/
    gallery_satellite/<scene_id>/
    query_satellite/<scene_id>/
    gallery_drone/<scene_id>/
```

The drone-to-satellite direction reads `query_drone` and `gallery_satellite`. The satellite-to-drone direction reads `query_satellite` and `gallery_drone`.

## SUES-200

The raw download contains `satellite-view/<scene_id>/` and a drone directory such as `drone_view_512/<scene_id>/<height>/`. Prepare it with the bundled [120-scene training split](../splits/sues200_train_ids.txt), which matches the benchmark's [published split](https://github.com/Reza-Zhu/SUES-200-Benchmark/blob/master/script/indexs.yaml). [Dataset access and raw layout](https://github.com/Reza-Zhu/SUES-200-Benchmark#dataset-and-pretrained-weights)

```bash
python prepare_data.py sues200 --source data/raw/SUES-200-512x512 --output data/SUES-200 --altitude 150
```

Omit `--altitude` to prepare 150, 200, 250 and 300 meters. Set `--drone-dir` or `--satellite-dir` if you need to select the raw view folders explicitly. An existing benchmark tree with the layout below can be passed to the training scripts directly.

```text
SUES-200/
  Training/<height>/
    drone/<scene_id>/
    satellite/<scene_id>/
  Testing/<height>/
    query_drone/<scene_id>/
    gallery_satellite/<scene_id>/
    query_satellite/<scene_id>/
    gallery_drone/<scene_id>/
```

Each training split contains 120 scenes. Both query views use the 80 held-out scenes and both galleries contain all 200 scenes. Specify the same `--altitude` for each intended training or evaluation run.

## DenseUAV

For Stage 2 transfer and drone-to-satellite retrieval, use the official training views and the benchmark's query and gallery sets. [Dataset access](https://github.com/Dmmm1997/DenseUAV#dataset--preparation) · [Benchmark retrieval code](https://github.com/Dmmm1997/DenseUAV/blob/main/test.py)

```text
DenseUAV/
  train/
    drone/<scene_id>/
    satellite/<scene_id>/
  test/
    query_drone/<scene_id>/
    gallery_satellite/<scene_id>/
```

Use the native test tree for all-height retrieval. To evaluate by height, run the test preprocessing script. It groups images named like `H80.JPG` or `H80_old.tif` and keeps the scene directories.

```bash
python data_process/process_DenseUAV_test.py \
  --source data/DenseUAV \
  --output data/stage2/denseuav-test
```

The output contains `H80/test/`, `H90/test/`, and `H100/test/`. Use `--altitude H80` to prepare just H80. Both the query and gallery folders are under each `test/` directory.

```bash
python train_stage2.py --dataset denseuav \
  --data-root data/DenseUAV \
  --test-root data/stage2/denseuav-test/H80/test \
  --eval-only --checkpoint runs/denseuav-stage2/weights_end.pth
```

## Stage 2 training pools

Run the dataset-specific script before training.

| Dataset | Script | Original satellite view | Prepared satellite images |
| --- | --- | --- | --- |
| University-1652 | [`process_U1652.py`](../data_process/process_U1652.py) | `train/satellite_origin/` or `train/satellite/` | 49 copies of the first image per scene, `image-01.jpg` through `image-49.jpg` for JPEG inputs |
| SUES-200 | [`process_SUES-200.py`](../data_process/process_SUES-200.py) | `Training/<height>/satellite_origin/` or `Training/<height>/satellite/` | 49 copies of the first image per scene, `00.jpg` through `48.jpg` for JPEG inputs |
| DenseUAV | [`process_DenseUAV.py`](../data_process/process_DenseUAV.py) | `train/satellite_ini/` or `train/satellite/` | Two copies of each image, numbered from `0001` within a scene and keeping the original extension |

The first image is chosen in sorted path order. Each script creates a new `drone/` and `satellite/` pool without altering the benchmark data.

### Same-domain preparation

Run Stage 1 first. Supply its `labeled_pairs.csv` to the preprocessing script with the source dataset root and the matching height for SUES-200. The script excludes the listed drone images before creating the training pool. A satellite reference can remain if its scene has other unlabeled drone images.

```bash
python data_process/process_U1652.py \
  --source data/University-1652 \
  --output data/stage2/u1652 \
  --labeled-pairs runs/u1652-stage1/labeled_pairs.csv
```

### Target-domain preparation

Use the target training split and omit the manifest. The commands below prepare SUES-200 at 150 m and DenseUAV, respectively.

```bash
python data_process/process_SUES-200.py \
  --source data/SUES-200 \
  --output data/stage2/sues150 --altitude 150

python data_process/process_DenseUAV.py \
  --source data/DenseUAV \
  --output data/stage2/denseuav
```

### Use the prepared data

- Set `--train-root` in `train_stage2.py` to the preprocessing output. Keep `--data-root` pointed at the benchmark dataset. Stage 2 recognizes the prepared layout and uses the satellite images as written.
- To prepare data stored in an older layout, pass `--train-root` to the preprocessing script to select the source directory containing `drone/`. For example, an older SUES-200 tree may use `data/SUES-200/train/150`. Use `--satellite-root` to select a separate original satellite directory. When supplying a Stage 1 manifest, choose the satellite source used by Stage 1.
- To train from a previously expanded legacy directory containing `drone/` and `satellite/`, pass that directory as `--train-root` and set `--satellite-repeats 1`.
