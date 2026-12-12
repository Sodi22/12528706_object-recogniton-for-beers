"""Tests for the frame extraction and preprocessing scripts, using generated images only."""

from pathlib import Path

import cv2
import numpy as np

from scripts.extract_frames import copy_photos, extract_frames_from_video
from scripts.preprocess_images import (
    clear_processed_images,
    is_near_duplicate,
    measure_brightness,
    recording_name,
    resize_shorter_side,
)


def test_resize_shorter_side_keeps_aspect_ratio() -> None:
    """A 2160x3840 image becomes 512x910."""
    image = np.zeros((3840, 2160, 3), dtype=np.uint8)
    assert resize_shorter_side(image).shape == (910, 512, 3)


def test_measure_brightness() -> None:
    """A black image gives 0 and a white image gives 255."""
    assert measure_brightness(np.zeros((10, 10), dtype=np.uint8)) == 0
    assert measure_brightness(np.full((10, 10), 255, dtype=np.uint8)) == 255


def test_recording_name_for_frames_and_photos() -> None:
    """Frames map to their video name, photos to "photo"."""
    assert recording_name(Path("beer_can/VID_20261018_190039_frame0004.jpg")) == "VID_20261018_190039"
    assert recording_name(Path("beer_can/photo_1794065570750.jpg")) == "photo"


def test_is_near_duplicate() -> None:
    """The same image is a duplicate, a different one is not."""
    dark = np.full((32, 32), 50, dtype=np.uint8)
    bright = np.full((32, 32), 200, dtype=np.uint8)
    assert is_near_duplicate(dark, [dark])
    assert not is_near_duplicate(bright, [dark])
    assert not is_near_duplicate(dark, [])


def test_extract_frames_from_video(tmp_path) -> None:
    """A 2-second 30 fps video gives about 4 frames named after the video."""
    video_path = tmp_path / "VID_test.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for frame_number in range(60):
        writer.write(np.full((48, 64, 3), frame_number * 4, dtype=np.uint8))
    writer.release()

    saved_count = extract_frames_from_video(video_path, tmp_path / "frames")

    saved_names = sorted(path.name for path in (tmp_path / "frames").glob("*.jpg"))
    assert saved_count == 4
    assert saved_names == [f"VID_test_frame{number:04d}.jpg" for number in range(4)]


def test_copy_photos(tmp_path) -> None:
    """Photos go to their class folder with a photo_ prefix, videos and other files are skipped."""
    raw = tmp_path / "raw"
    (raw / "beer_can").mkdir(parents=True)
    (raw / "not_beer").mkdir()
    (raw / "beer_can" / "1794065570750.jpg").write_bytes(b"can photo")
    (raw / "not_beer" / "1795369922172.JPG").write_bytes(b"juice photo")
    (raw / "beer_can" / "VID_20261018_190039.mp4").write_bytes(b"video")
    (raw / "beer_can" / "notes.txt").write_text("not an image")

    copied_count = copy_photos(raw, tmp_path / "images")

    copied = sorted(str(path.relative_to(tmp_path / "images")) for path in (tmp_path / "images").glob("*/*"))
    assert copied_count == 2
    assert copied == [
        str(Path("beer_can/photo_1794065570750.jpg")),
        str(Path("not_beer/photo_1795369922172.jpg")),
    ]
    assert (tmp_path / "images" / "beer_can" / "photo_1794065570750.jpg").read_bytes() == b"can photo"


def test_clear_processed_images(tmp_path) -> None:
    """Old class images are deleted, other files and missing folders cause no problem."""
    (tmp_path / "beer_can").mkdir()
    (tmp_path / "beer_can" / "old_frame0000.jpg").write_bytes(b"old")
    (tmp_path / "beer_can" / "old_frame0001.jpg").write_bytes(b"old")
    (tmp_path / "notes.txt").write_text("keep me")

    assert clear_processed_images(tmp_path) == 2
    assert list((tmp_path / "beer_can").glob("*.jpg")) == []
    assert (tmp_path / "notes.txt").exists()
    assert clear_processed_images(tmp_path / "does_not_exist") == 0
