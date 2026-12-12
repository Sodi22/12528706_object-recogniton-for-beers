"""Resize data/images to data/processed (shorter side 512 px).

Too dark or too bright images, near duplicates and images listed in excluded_images.txt are skipped.
"""

from pathlib import Path

import cv2


def measure_brightness(gray_image) -> float:
    """Return the mean pixel value (0 = black, 255 = white)."""
    return gray_image.mean()


def resize_shorter_side(image, target_size: int = 512):
    """Resize so the shorter side is `target_size` pixels, keep the aspect ratio.
    Have space for later crop but use less disk space and faster preprocessing.
    """
    height, width = image.shape[:2]
    scale = target_size / min(height, width)
    new_width = round(width * scale)
    new_height = round(height * scale)
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def recording_name(image_path: Path) -> str:
    """Return the video name for a frame, or "photo" so all photos of a class are compared."""
    if "_frame" in image_path.stem:
        return image_path.stem.split("_frame")[0]
    return "photo"


def is_near_duplicate(tiny_image, kept_tiny_images, maximum_difference: float = 8.0) -> bool:
    """Return True if `tiny_image` is almost the same as one of the kept images.

    The default threshold 8 was chosen by comparing image pairs: below 8 they looked almost identical.
    """
    for kept_tiny_image in kept_tiny_images:
        if cv2.absdiff(tiny_image, kept_tiny_image).mean() < maximum_difference:
            return True
    return False


def read_excluded_images(list_path: Path) -> set:
    """Return the "class/file name" entries of `list_path`, lines starting with # are ignored."""
    if not list_path.exists():
        return set()
    lines = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines()]
    return {line for line in lines if line and not line.startswith("#")}


def clear_processed_images(processed_folder: Path) -> int:
    """Delete the old images in processed_folder/<class>/ so none of them stays after a new run.

    Only the .jpg files of the class folders are deleted, return how many.
    """
    old_images = list(processed_folder.glob("*/*.jpg"))
    for image_path in old_images:
        image_path.unlink()
    return len(old_images)


if __name__ == "__main__":
    image_folder = Path("data/images")
    processed_folder = Path("data/processed")
    excluded_images = read_excluded_images(Path("excluded_images.txt"))

    print(f"Deleted {clear_processed_images(processed_folder)} old images in {processed_folder}")

    # values from test run
    minimum_brightness = 10
    maximum_brightness = 245

    kept_count = 0
    skipped_count = 0
    duplicate_count = 0
    excluded_count = 0
    kept_tiny_images_per_recording = {}

    for image_path in sorted(image_folder.glob("*/*.jpg")):
        class_name = image_path.parent.name
        if f"{class_name}/{image_path.name}" in excluded_images:
            excluded_count += 1
            continue

        color_image = cv2.imread(str(image_path))
        small_image = resize_shorter_side(color_image)
        gray_image = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)

        brightness = measure_brightness(gray_image)

        if brightness < minimum_brightness or brightness > maximum_brightness:
            skipped_count += 1
            continue
        # in 32x32 pictures less noise so image content more accurately compared
        tiny_image = cv2.resize(gray_image, (32, 32), interpolation=cv2.INTER_AREA)
        recording_key = (class_name, recording_name(image_path))
        kept_tiny_images = kept_tiny_images_per_recording.setdefault(recording_key, [])

        if is_near_duplicate(tiny_image, kept_tiny_images):
            duplicate_count += 1
            continue

        kept_tiny_images.append(tiny_image)

        target_folder = processed_folder / class_name
        kept_count += 1

        target_folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target_folder / image_path.name), small_image)

    print(
        f"Kept: {kept_count}, near duplicates: {duplicate_count}, "
        f"too dark/bright: {skipped_count}, excluded by hand: {excluded_count}"
    )
