"""Extract about 2 frames per second from the raw videos and copy the raw photos into data/images/<class>/."""

import argparse
import shutil
from pathlib import Path

import cv2

PHOTO_SUFFIXES = {".jpg", ".jpeg"}


def extract_frames_from_video(
    video_path: Path, output_folder: Path, frames_to_save_per_second: float = 2.0
) -> int:
    """Save about `frames_to_save_per_second` frames per second, named after the video.

    Return the number of saved images.
    """
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        print(f"Failed to open video {video_path}")
        return 0
    output_folder.mkdir(parents=True, exist_ok=True)
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, round(fps / frames_to_save_per_second))
    frame_count = 0
    saved_count = 0
    while True:
        success, frame = video.read()
        if not success:
            break
        if frame_count % frame_interval == 0:
            image_path = output_folder / f"{video_path.stem}_frame{saved_count:04d}.jpg"
            cv2.imwrite(str(image_path), frame)
            saved_count += 1
        frame_count += 1
    video.release()
    return saved_count


def copy_photos(raw_folder: Path, output_folder: Path) -> int:
    """Copy every photo of raw_folder/<class>/ to output_folder/<class>/photo_<name>.jpg, return the count."""
    copied_count = 0
    for photo_path in sorted(raw_folder.glob("*/*")):
        if photo_path.suffix.lower() not in PHOTO_SUFFIXES:
            continue
        target_folder = output_folder / photo_path.parent.name
        target_folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(photo_path, target_folder / f"photo_{photo_path.stem}.jpg")
        copied_count += 1
    return copied_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw_folder",
        required=True,
        type=Path,
        help="Folder with one subfolder of videos and photos per class",
    )
    parser.add_argument(
        "--output_folder", type=Path, default=Path("data/images"), help="Path to the output folder"
    )
    parser.add_argument(
        "--frames-per-second", type=float, default=2.0, help="Number of frames to save per second"
    )
    args = parser.parse_args()
    total_saved = 0
    for video_file in sorted(args.raw_folder.glob("*/*.mp4")):
        output_subfolder = args.output_folder / video_file.parent.name
        saved_count = extract_frames_from_video(
            video_path=video_file,
            output_folder=output_subfolder,
            frames_to_save_per_second=args.frames_per_second,
        )
        print(f"{video_file.parent.name}/{video_file.name}: {saved_count} images")
        total_saved += saved_count

    print(f"Done. Saved {total_saved} images in total.")

    photo_count = copy_photos(args.raw_folder, args.output_folder)
    print(f"Copied {photo_count} photos.")
