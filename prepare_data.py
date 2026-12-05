"""Prepare benchmark folders without changing the original images."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from stage2.pools import (
    LAYOUT_VERSION,
    PREPARED_LAYOUT,
    SATELLITE_COPIES,
    adaptation_images,
    native_train_root,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SUES_ALTITUDES = ("150", "200", "250", "300")
DENSE_ALTITUDES = ("H80", "H90", "H100")


def image_files(directory):
    if not directory.is_dir():
        raise ValueError(f"Missing image directory: {directory}")
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def write_copy_plan(plan, output, *, prepared_layout=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cdiktnet-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        for source, relative_path in plan:
            target = staged / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if prepared_layout is not None:
            (staged / PREPARED_LAYOUT).write_text(json.dumps(prepared_layout) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists: {output}")
        staged.rename(output)
    print(f"Prepared {len(plan):,} image files in {output}")


def find_sues_view(source, view, configured_dir):
    if configured_dir is not None:
        view_root = (source / configured_dir).resolve()
        if not view_root.is_dir():
            raise ValueError(f"Missing SUES-200 {view} directory: {view_root}")
        return view_root
    candidates = sorted(
        child for child in source.iterdir()
        if child.is_dir() and child.name.lower().startswith(view)
    )
    if len(candidates) != 1:
        raise ValueError(f"Expected one SUES-200 {view} directory. Set --{view}-dir explicitly.")
    return candidates[0]


def plan_sues200(source, output, drone_dir, satellite_dir, altitudes):
    drone_root = find_sues_view(source, "drone", drone_dir)
    satellite_root = find_sues_view(source, "satellite", satellite_dir)
    for view_root in (drone_root.resolve(), satellite_root.resolve()):
        if output == view_root or view_root in output.parents:
            raise ValueError(f"Output must be outside the image directory: {view_root}")

    split_file = Path(__file__).resolve().parent / "splits" / "sues200_train_ids.txt"
    all_scenes = [f"{number:04d}" for number in range(1, 201)]
    train_scenes = set(split_file.read_text(encoding="utf-8").split())
    if len(train_scenes) != 120 or not train_scenes.issubset(all_scenes):
        raise ValueError(f"Expected 120 benchmark training scenes in {split_file}")

    altitudes = tuple(dict.fromkeys(altitudes))
    plan = []
    for scene in all_scenes:
        satellite_scene_dir = satellite_root / scene
        satellite_images = image_files(satellite_scene_dir)
        if not satellite_images:
            raise ValueError(f"No images in {satellite_scene_dir}")
        for altitude in altitudes:
            drone_dir_at_altitude = drone_root / scene / altitude
            drone_images = image_files(drone_dir_at_altitude)
            if not drone_images:
                raise ValueError(f"No images in {drone_dir_at_altitude}")
            for view, images in (("drone", drone_images), ("satellite", satellite_images)):
                testing = Path("Testing") / altitude
                folders = [testing / f"gallery_{view}"]
                if scene in train_scenes:
                    folders.append(Path("Training") / altitude / view)
                else:
                    folders.append(testing / f"query_{view}")
                for folder in folders:
                    plan.extend((image, folder / scene / image.name) for image in images)
    return plan


def plan_denseuav_altitude(source, altitude):
    plan = []
    labels = {}
    for view in ("query_drone", "gallery_satellite"):
        folder = source / "test" / view
        if not folder.is_dir():
            raise ValueError(f"Missing DenseUAV test directory: {folder}")
        labels[view] = set()
        for location in sorted(path for path in folder.iterdir() if path.is_dir()):
            try:
                label = int(location.name)
            except ValueError as error:
                raise ValueError(f"Expected a numeric DenseUAV location: {location}") from error
            for image in image_files(location):
                if image.stem.lower().split("_old", 1)[0].upper() == altitude:
                    plan.append((image, Path("test") / view / location.name / image.name))
                    labels[view].add(label)
        if not labels[view]:
            raise ValueError(f"No {altitude} images in {folder}")
    missing_labels = labels["query_drone"] - labels["gallery_satellite"]
    if missing_labels:
        raise ValueError(f"{len(missing_labels)} {altitude} query locations have no gallery match")
    return plan


def plan_stage2(source, output, args):
    train_root = args.train_root or native_train_root(source, args.dataset, args.altitude)
    if (train_root / PREPARED_LAYOUT).exists():
        raise ValueError(f"Stage 2 images are already prepared in {train_root}")
    satellite_root = args.satellite_root
    if satellite_root is None:
        standard = train_root / "satellite"
        original_name = "satellite_ini" if args.dataset == "denseuav" else "satellite_origin"
        original = train_root / original_name
        # A Stage 1 manifest records paths in the standard satellite view.
        satellite_root = original if original.is_dir() and (args.labeled_pairs is None or not standard.is_dir()) else standard
    for view_root in (train_root.resolve(), satellite_root.resolve()):
        if output == view_root or view_root in output.parents:
            raise ValueError(f"Output must be outside the input directory: {view_root}")
    images = adaptation_images(source, train_root, args.labeled_pairs, satellite_root=satellite_root)
    plan = [(path, Path("drone") / path.relative_to(train_root / "drone")) for path in images["drone"]]
    satellites_by_scene = {}
    for path in images["satellite"]:
        relative = path.relative_to(satellite_root)
        if len(relative.parts) < 2:
            raise ValueError(f"Expected a scene directory below {satellite_root}: {path.name}")
        satellites_by_scene.setdefault(relative.parts[0], []).append(path)

    copies = SATELLITE_COPIES[args.dataset]
    for scene, paths in satellites_by_scene.items():
        destination = Path("satellite") / scene
        if args.dataset == "denseuav":
            for index, path in enumerate(paths):
                for number in range(index * copies + 1, (index + 1) * copies + 1):
                    plan.append((path, destination / f"{number:04d}{path.suffix}"))
        else:
            path = paths[0]
            suffix = ".jpg" if path.suffix.lower() in {".jpg", ".jpeg"} else path.suffix
            for index in range(copies):
                name = f"image-{index + 1:02d}" if args.dataset == "university1652" else f"{index:02d}"
                plan.append((path, destination / (name + suffix)))
    layout = {"version": LAYOUT_VERSION, "dataset": args.dataset,
              "altitude": args.altitude if args.dataset == "sues200" else None}
    return plan, layout


def setup_paths(parser):
    parser.add_argument("--source", required=True, type=Path, help="Path to the extracted dataset.")
    parser.add_argument("--output", required=True, type=Path, help="Path to a new dataset directory.")


def add_stage2_arguments(parser, dataset=None):
    setup_paths(parser)
    if dataset is None:
        parser.add_argument("--dataset", required=True, choices=tuple(SATELLITE_COPIES))
    else:
        parser.set_defaults(dataset=dataset)
    if dataset in (None, "sues200"):
        parser.add_argument("--altitude", type=int, choices=tuple(map(int, SUES_ALTITUDES)), default=150,
                            help="SUES-200 altitude in meters.")
    else:
        parser.set_defaults(altitude=150)
    parser.add_argument("--labeled-pairs", type=Path, help="Stage 1 manifest to exclude before making copies.")
    parser.add_argument("--train-root", type=Path, help="Override the source train folder containing drone/.")
    parser.add_argument("--satellite-root", type=Path, help="Override the original satellite view directory.")


def stage2_preprocess_main(dataset, argv=None):
    parser = argparse.ArgumentParser(description=f"Prepare the {dataset} Stage 2 training pool.")
    parser.set_defaults(command="stage2")
    add_stage2_arguments(parser, dataset)
    run_copy_command(parser, argv)


def denseuav_test_main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare DenseUAV drone-to-satellite test sets by altitude.")
    parser.set_defaults(command="denseuav-test")
    setup_paths(parser)
    parser.add_argument("--altitude", choices=DENSE_ALTITUDES, type=str.upper,
                        help="Prepare only this altitude (default: H80, H90 and H100).")
    run_copy_command(parser, argv)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    sues = commands.add_parser("sues200", help="Build the standard 120/80 scene split.")
    setup_paths(sues)
    sues.add_argument("--drone-dir", type=Path, help="Raw drone folder name under --source or absolute path.")
    sues.add_argument("--satellite-dir", type=Path, help="Raw satellite folder name under --source or absolute path.")
    sues.add_argument("--altitude", nargs="+", choices=SUES_ALTITUDES, default=SUES_ALTITUDES)

    stage2 = commands.add_parser("stage2", help="Build an unpaired Stage 2 training pool with satellite copies.")
    add_stage2_arguments(stage2)

    dense = commands.add_parser("denseuav-altitude", help="Build a DenseUAV D2S test set for one altitude.")
    setup_paths(dense)
    dense.add_argument("--altitude", required=True, choices=DENSE_ALTITUDES, type=str.upper)
    run_copy_command(parser, argv)


def run_copy_command(parser, argv):
    args = parser.parse_args(argv)

    try:
        source = args.source.resolve()
        if args.output.is_symlink():
            raise ValueError(f"Output must be a new directory: {args.output}")
        output = args.output.resolve()
        if not source.is_dir():
            raise ValueError(f"Missing source directory: {source}")
        if output == source or source in output.parents:
            raise ValueError(f"Output must be outside the dataset source: {source}")
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        prepared_layout = None
        if args.command == "sues200":
            plan = plan_sues200(source, output, args.drone_dir, args.satellite_dir, args.altitude)
        elif args.command == "stage2":
            plan, prepared_layout = plan_stage2(source, output, args)
        elif args.command == "denseuav-test":
            altitudes = (args.altitude,) if args.altitude else DENSE_ALTITUDES
            plan = [(image, Path(altitude) / relative)
                    for altitude in altitudes
                    for image, relative in plan_denseuav_altitude(source, altitude)]
        else:
            plan = plan_denseuav_altitude(source, args.altitude)
        write_copy_plan(plan, output, prepared_layout=prepared_layout)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
