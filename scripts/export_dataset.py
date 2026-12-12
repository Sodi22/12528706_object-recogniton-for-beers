"""Copy data/processed and data/splits.csv into a shareable dataset.

File names become neutral (no recording dates) and the images carry no metadata.
"""

import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image


def neutral_recording_names(rows: list) -> dict:
    """Give every (class, recording) a numbered name such as beer_can_video_003 or beer_can_photo_012."""
    names = {}
    for class_name in sorted({row["class_name"] for row in rows}):
        recordings = sorted({row["recording"] for row in rows if row["class_name"] == class_name})
        videos = [recording for recording in recordings if not recording.startswith("photo_")]
        photos = [recording for recording in recordings if recording.startswith("photo_")]
        for number, recording in enumerate(videos, start=1):
            names[class_name, recording] = f"{class_name}_video_{number:03d}"
        for number, recording in enumerate(photos, start=1):
            names[class_name, recording] = f"{class_name}_photo_{number:03d}"
    return names


def neutral_image_name(old_image_name: str, new_recording_name: str) -> str:
    """Keep the frame number of a video frame, a photo gets only the recording name."""
    stem = Path(old_image_name).stem
    if "_frame" in stem:
        return f"{new_recording_name}_frame{stem.split('_frame')[1]}.jpg"
    return f"{new_recording_name}.jpg"


def export_dataset(processed_folder: Path, splits_csv: Path, output_folder: Path, mapping_csv: Path) -> int:
    """Write the renamed images and a new splits.csv to `output_folder`, return the number of images."""
    if output_folder.exists():
        raise FileExistsError(f"{output_folder} already exists, delete it first")

    with open(splits_csv, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    names = neutral_recording_names(rows)

    new_rows = []
    mapping_rows = []
    for row in rows:
        class_name = row["class_name"]
        new_recording = names[class_name, row["recording"]]
        new_image_path = f"{class_name}/{neutral_image_name(row['image_path'], new_recording)}"

        target = output_folder / new_image_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(processed_folder / row["image_path"], target)
        if len(Image.open(target).getexif()):
            raise ValueError(f"{row['image_path']} still contains metadata")

        new_rows.append([new_image_path, class_name, new_recording, row["split"]])
        mapping_rows.append([row["image_path"], new_image_path])

    with open(output_folder / "splits.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "class_name", "recording", "split"])
        writer.writerows(new_rows)

    mapping_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(mapping_csv, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["original_image_path", "exported_image_path"])
        writer.writerows(mapping_rows)

    return len(new_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-folder", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits-csv", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--output-folder", type=Path, default=Path("data/release/beer_dataset"))
    parser.add_argument(
        "--mapping-csv",
        type=Path,
        default=Path("data/release/name_mapping_private.csv"),
        help="old and new names, keep it private, it contains the recording dates",
    )
    parser.add_argument("--zip", action="store_true", help="also create a .zip next to the output folder")
    arguments = parser.parse_args()

    image_count = export_dataset(
        arguments.processed_folder, arguments.splits_csv, arguments.output_folder, arguments.mapping_csv
    )
    print(f"Exported {image_count} images to {arguments.output_folder}")
    if arguments.zip:
        archive = shutil.make_archive(str(arguments.output_folder), "zip", arguments.output_folder)
        print(f"Created {archive}")
