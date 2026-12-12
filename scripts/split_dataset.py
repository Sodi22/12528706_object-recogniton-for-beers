"""Split data/processed into train/val/test (about 70/15/15) so that each recording stays in one split.

Writes data/splits.csv with the columns image_path, class_name, recording, split.
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def recording_id(image_path: Path) -> str:
    """Return the video name for a frame, or the photo name for a photo."""
    if "_frame" in image_path.stem:
        return image_path.stem.split("_frame")[0]
    return image_path.stem


def collect_recordings(processed_folder: Path) -> dict:
    """Return {class_name: {recording: [image paths]}}."""
    recordings_per_class = defaultdict(lambda: defaultdict(list))
    for image_path in sorted(processed_folder.glob("*/*.jpg")):
        class_name = image_path.parent.name
        recordings_per_class[class_name][recording_id(image_path)].append(image_path)
    return recordings_per_class


def split_recordings_of_one_class(recordings: dict, seed: int) -> dict:
    """Return {recording: split} for one class, val and test get at least one recording each."""
    recording_names = sorted(recordings)
    random.Random(seed).shuffle(recording_names)

    total_image_count = sum(len(images) for images in recordings.values())
    target_counts = {split: SPLIT_FRACTIONS[split] * total_image_count for split in ("test", "val")}
    image_counts = {"test": 0, "val": 0}
    split_per_recording = {}

    for name in recording_names:
        size = len(recordings[name])
        split_per_recording[name] = "train"
        for split in ("test", "val"):
            if image_counts[split] + size <= target_counts[split]:
                split_per_recording[name] = split
                image_counts[split] += size
                break

    for split in ("test", "val"):
        if image_counts[split] == 0:
            train_names = [name for name, value in split_per_recording.items() if value == "train"]
            smallest = min(train_names, key=lambda name: len(recordings[name]))
            split_per_recording[smallest] = split
            image_counts[split] += len(recordings[smallest])

    return split_per_recording


def write_splits_csv(recordings_per_class: dict, splits_per_class: dict, csv_path: Path) -> None:
    """Write one row per image, image_path is relative to data/processed."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "class_name", "recording", "split"])
        for class_name, recordings in sorted(recordings_per_class.items()):
            for recording, image_paths in sorted(recordings.items()):
                split = splits_per_class[class_name][recording]
                for image_path in image_paths:
                    writer.writerow([f"{class_name}/{image_path.name}", class_name, recording, split])


def print_split_summary(csv_path: Path) -> None:
    """Print the number of images and recordings per class and split."""
    with open(csv_path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    image_counts = Counter((row["class_name"], row["split"]) for row in rows)
    recordings = {(row["class_name"], row["split"], row["recording"]) for row in rows}
    recording_counts = Counter((class_name, split) for class_name, split, _ in recordings)

    print(f"{'class':<12}{'train':>14}{'val':>14}{'test':>14}   images (recordings)")
    for class_name in sorted({row["class_name"] for row in rows}):
        cells = [
            f"{image_counts[class_name, split]} ({recording_counts[class_name, split]})"
            for split in ("train", "val", "test")
        ]
        print(f"{class_name:<12}" + "".join(f"{cell:>14}" for cell in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-folder", type=Path, default=Path("data/processed"))
    parser.add_argument("--csv-path", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    recordings_per_class = collect_recordings(arguments.processed_folder)

    splits_per_class = {}
    for class_name, recordings in recordings_per_class.items():
        videos = {name: images for name, images in recordings.items() if not name.startswith("photo_")}
        photos = {name: images for name, images in recordings.items() if name.startswith("photo_")}
        splits_per_class[class_name] = {
            **split_recordings_of_one_class(videos, arguments.seed),
            **split_recordings_of_one_class(photos, arguments.seed),
        }

    write_splits_csv(recordings_per_class, splits_per_class, arguments.csv_path)
    print_split_summary(arguments.csv_path)
