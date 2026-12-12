"""Tests for the dataset export: neutral names, same split, no metadata."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.export_dataset import export_dataset, neutral_image_name


def make_fake_processed(folder: Path) -> Path:
    """Create two frames of one dated video and one photo, plus a splits.csv for them."""
    (folder / "beer_can").mkdir(parents=True)
    rows = [
        ["beer_can/VID_20261018_190039_frame0000.jpg", "beer_can", "VID_20261018_190039", "train"],
        ["beer_can/VID_20261018_190039_frame0001.jpg", "beer_can", "VID_20261018_190039", "train"],
        ["beer_can/photo_1794065570750.jpg", "beer_can", "photo_1794065570750", "test"],
    ]
    for image_path, *_ in rows:
        Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8)).save(folder / image_path)
    csv_path = folder / "splits.csv"
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "class_name", "recording", "split"])
        writer.writerows(rows)
    return csv_path


def test_neutral_image_name() -> None:
    """Frames keep their frame number, photos only get the new recording name."""
    assert (
        neutral_image_name("VID_20261018_190039_frame0007.jpg", "beer_can_video_001")
        == "beer_can_video_001_frame0007.jpg"
    )
    assert neutral_image_name("photo_1794065570750.jpg", "beer_can_photo_001") == "beer_can_photo_001.jpg"


def test_export_removes_dates_and_keeps_split(tmp_path) -> None:
    """Exported names and CSV contain no date, every image keeps its split."""
    csv_path = make_fake_processed(tmp_path / "processed")
    output = tmp_path / "release"

    count = export_dataset(tmp_path / "processed", csv_path, output, tmp_path / "mapping.csv")

    with open(output / "splits.csv", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert count == 3
    assert [row["image_path"] for row in rows] == [
        "beer_can/beer_can_video_001_frame0000.jpg",
        "beer_can/beer_can_video_001_frame0001.jpg",
        "beer_can/beer_can_photo_001.jpg",
    ]
    assert [row["split"] for row in rows] == ["train", "train", "test"]
    assert "2026" not in (output / "splits.csv").read_text()
    assert all((output / row["image_path"]).exists() for row in rows)
