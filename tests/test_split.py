"""Tests for the split per recording, using a fake data/processed folder in tmp_path."""

import csv
from collections import defaultdict
from pathlib import Path

from scripts.split_dataset import (
    collect_recordings,
    recording_id,
    split_recordings_of_one_class,
    write_splits_csv,
)

CLASS_NAMES = ["beer_bottle", "beer_can", "beer_glass", "not_beer"]


def make_fake_processed_folder(folder: Path) -> Path:
    """Create empty images: 4 videos with 10 frames and 6 photos for every class."""
    for class_name in CLASS_NAMES:
        class_folder = folder / class_name
        class_folder.mkdir(parents=True)
        for video_number in range(4):
            for frame_number in range(10):
                (class_folder / f"VID_{class_name}_{video_number}_frame{frame_number:04d}.jpg").touch()
        for photo_number in range(6):
            (class_folder / f"photo_{class_name}_{photo_number}.jpg").touch()
    return folder


def write_fake_splits_csv(folder: Path, seed: int) -> Path:
    """Split the fake folder with `seed` and return the path of the written CSV."""
    recordings_per_class = collect_recordings(folder)
    splits_per_class = {
        class_name: split_recordings_of_one_class(recordings, seed)
        for class_name, recordings in recordings_per_class.items()
    }
    csv_path = folder / f"splits_{seed}.csv"
    write_splits_csv(recordings_per_class, splits_per_class, csv_path)
    return csv_path


def test_recording_id() -> None:
    """Frames map to their video name, photos to their own name."""
    assert recording_id(Path("beer_can/VID_20261018_190039_frame0004.jpg")) == "VID_20261018_190039"
    assert recording_id(Path("beer_can/photo_1794065570750.jpg")) == "photo_1794065570750"


def test_no_recording_in_two_splits(tmp_path) -> None:
    """Every recording is in exactly one split."""
    recordings_per_class = collect_recordings(make_fake_processed_folder(tmp_path))

    for recordings in recordings_per_class.values():
        split_per_recording = split_recordings_of_one_class(recordings, seed=42)
        assert set(split_per_recording) == set(recordings)
        assert set(split_per_recording.values()) <= {"train", "val", "test"}


def test_every_class_in_every_split(tmp_path) -> None:
    """Every class has images in train, val and test."""
    recordings_per_class = collect_recordings(make_fake_processed_folder(tmp_path))

    for class_name, recordings in recordings_per_class.items():
        split_per_recording = split_recordings_of_one_class(recordings, seed=42)
        assert set(split_per_recording.values()) == {"train", "val", "test"}, class_name


def test_every_split_with_only_three_recordings() -> None:
    """Even with three recordings, val and test get one each."""
    recordings = {"video_a": ["a"] * 10, "video_b": ["b"] * 10, "video_c": ["c"] * 10}
    split_per_recording = split_recordings_of_one_class(recordings, seed=42)
    assert set(split_per_recording.values()) == {"train", "val", "test"}


def test_split_is_reproducible(tmp_path) -> None:
    """The same seed gives the same CSV."""
    folder = make_fake_processed_folder(tmp_path)
    first_csv = write_fake_splits_csv(folder, seed=42).read_text()
    second_csv = write_fake_splits_csv(folder, seed=42).read_text()
    assert first_csv == second_csv


def test_every_image_is_in_the_csv(tmp_path) -> None:
    """The CSV has exactly one row per image, and no recording is in two splits."""
    folder = make_fake_processed_folder(tmp_path)
    with open(write_fake_splits_csv(folder, seed=42), newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    image_paths = sorted(f"{path.parent.name}/{path.name}" for path in folder.glob("*/*.jpg"))
    assert sorted(row["image_path"] for row in rows) == image_paths

    splits_per_recording = defaultdict(set)
    for row in rows:
        splits_per_recording[(row["class_name"], row["recording"])].add(row["split"])
    assert all(len(splits) == 1 for splits in splits_per_recording.values())
