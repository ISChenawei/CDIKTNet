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

Use the original gallery for all-altitude evaluation. For a single height, create a separate test tree. The script recognizes the benchmark's height names such as `H80.JPG`, `H80.tif` and `H80_old.tif` and preserves the scene directories.

```bash
python prepare_data.py denseuav-altitude --source data/DenseUAV --output data/DenseUAV-H80 --altitude H80
python train_stage2.py --dataset denseuav --data-root data/DenseUAV-H80 --eval-only --checkpoint runs/denseuav-stage2/weights_end.pth
```

The choices are `H80`, `H90` and `H100`. To train using the original views and evaluate on this alternate test tree in the same run, pass `--train-root data/DenseUAV/train` together with `--data-root data/DenseUAV-H80`.

## Stage 2 training pools

Stage 2 reads separate drone and satellite image pools. The loaders pass image paths and sample indices to the clustering pipeline and derive pseudo-labels from visual features. Evaluation uses numeric scene IDs from the query and gallery folders.

- For **same-domain few-shot** training, set the Stage 1 fraction with `--label-ratio`. The default `0.02` samples 2% of the available drone–satellite observations using `--subset-seed 23`. Pass the emitted `labeled_pairs.csv` to Stage 2 as `--labeled-pairs` with the same dataset root and, for SUES-200, the same altitude. Each row contains a supervised satellite and drone image path relative to the dataset root. Stage 2 removes the listed drone observations. A satellite reference can remain in the pool when another unlabeled drone observation of its location remains.
- For **cross-domain** training, pass the target dataset root and initialize from the source-domain checkpoint. The target training split supplies the image pools without a source-domain CSV.
- To use a separately curated unpaired target pool, set `--train-root` to a directory containing `drone/` and `satellite/`. Their images can be flat or nested. Keep the benchmark evaluation tree under `--data-root`.

Stage 2 repeats satellite samples virtually. The defaults are 49 copies per satellite image for University-1652 and SUES-200 and two for DenseUAV. If the satellite data already contains duplicate files created by the legacy scripts, use `--satellite-repeats 1`.
