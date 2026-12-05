"""Stage 2 training-pool layout and selection without ML dependencies."""

import csv
import json
from pathlib import PurePosixPath, PureWindowsPath


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SATELLITE_COPIES = {"university1652": 49, "sues200": 49, "denseuav": 2}
PREPARED_LAYOUT = ".stage2-layout.json"
LAYOUT_VERSION = 1


def native_train_root(dataset_root, dataset, altitude):
    if dataset == "sues200":
        return dataset_root / "Training" / str(altitude)
    return dataset_root / "train"


def require_prepared_train_pool(train_root, dataset, altitude, satellite_repeats, labeled_pairs):
    if satellite_repeats not in (None, 1):
        raise ValueError("Stage 2 uses the satellite copies created during preprocessing. Use --satellite-repeats 1 or omit it")
    marker = train_root / PREPARED_LAYOUT
    if not marker.exists():
        if satellite_repeats == 1:
            return
        raise ValueError(f"No Stage 2 preprocessing marker in {train_root}. Run the matching data_process script "
                         "and pass its output to --train-root. For an already expanded legacy pool, use --satellite-repeats 1.")
    try:
        layout = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read the prepared Stage 2 layout marker: {marker}") from error
    if not isinstance(layout, dict) or layout.get("version") != LAYOUT_VERSION:
        raise ValueError(f"Unsupported prepared Stage 2 layout version in {marker}")
    if layout.get("dataset") != dataset or (dataset == "sues200" and layout.get("altitude") != altitude):
        raise ValueError(f"Prepared Stage 2 data in {train_root} does not match --dataset or --altitude")
    if labeled_pairs is not None:
        raise ValueError("Pass --labeled-pairs to the preprocessing script before training on the prepared pool")


def image_paths(folder):
    if not folder.is_dir():
        raise ValueError(f"Required image folder does not exist: {folder}")
    roots = [folder, *sorted(path for path in folder.iterdir() if path.is_dir())]
    paths = sorted(path for root in roots for path in (root.iterdir() if root == folder else root.rglob("*"))
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found in {folder}")
    return paths


def read_labeled_pairs(path, data_root):
    root = data_root.resolve()
    excluded = {"satellite": set(), "drone": set()}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["satellite", "drone"]:
            raise ValueError(f"Expected satellite,drone CSV header in {path}")
        for row in reader:
            for view, recorded_paths in excluded.items():
                value = row[view]
                if not value:
                    raise ValueError(f"Expected a relative {view} path on line {reader.line_num} of {path}")
                relative = PurePosixPath(value.replace("\\", "/"))
                if relative.is_absolute() or PureWindowsPath(value).drive or ".." in relative.parts:
                    raise ValueError(f"Path on line {reader.line_num} escapes the data root: {value}")
                recorded_paths.add((root / relative).resolve())
    if not excluded["satellite"]:
        raise ValueError(f"No labeled pairs found in {path}")
    return excluded


def adaptation_images(dataset_root, train_root, labeled_pairs, *, satellite_root=None):
    roots = {"drone": train_root / "drone", "satellite": satellite_root or train_root / "satellite"}
    images = {view: image_paths(folder) for view, folder in roots.items()}
    if labeled_pairs is None:
        return images

    excluded = read_labeled_pairs(labeled_pairs, dataset_root)
    for view, paths in images.items():
        missing = excluded[view].difference(path.resolve() for path in paths)
        if missing:
            example = sorted(missing)[0]
            raise ValueError(f"{len(missing)} labeled {view} paths are absent from {roots[view]}; "
                             f"first missing path: {example}")
    drone_root = roots["drone"]
    satellite_root = roots["satellite"]
    images["drone"] = [path for path in images["drone"] if path.resolve() not in excluded["drone"]]
    remaining_locations = {path.relative_to(drone_root).parts[0] for path in images["drone"]}
    satellite_paths = images["satellite"]
    # A single satellite image can be the reference for many drone observations.
    images["satellite"] = [path for path in satellite_paths if path.resolve() not in excluded["satellite"]
                           or path.relative_to(satellite_root).parts[0] in remaining_locations]
    for view, paths in images.items():
        if not paths:
            raise ValueError(f"No unlabeled {view} images remain after excluding the Stage 1 pairs")
    print(f"Excluded {len(excluded['drone'])} labeled drone images and "
          f"{len(satellite_paths) - len(images['satellite'])} satellite references with no remaining drone views")
    return images
