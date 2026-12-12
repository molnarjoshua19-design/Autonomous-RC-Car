import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image
import yaml


# Paths are based on where this script is saved.
PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "raw" / "fsoco"
OUTPUT = PROJECT / "data" / "cones"


def convert_boxes(annotation, width, height):
    """Convert pixel coordinates into YOLO's normalized coordinates."""
    labels = []
    counts = Counter()

    for obj in annotation["objects"]:
        class_name = obj["classTitle"]

        # Check the annotations before treating everything as a cone.
        if "cone" not in class_name.lower():
            raise ValueError(f"Unexpected class: {class_name}")

        if obj["geometryType"] != "rectangle":
            raise ValueError(f"Expected rectangle for {class_name}")

        points = obj["points"]["exterior"]
        if len(points) != 2:
            raise ValueError(f"Invalid rectangle: {points}")

        (x1, y1), (x2, y2) = points
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))

        # Keep boxes within the image.
        left = max(0, left)
        right = min(width, right)
        top = max(0, top)
        bottom = min(height, bottom)

        if right <= left or bottom <= top:
            raise ValueError(f"Invalid box: {points}")

        center_x = (left + right) / (2 * width)
        center_y = (top + bottom) / (2 * height)
        box_width = (right - left) / width
        box_height = (bottom - top) / height

        # All cone colors share class 0 for this first model.
        labels.append(
            f"0 {center_x:.6f} {center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
        counts[class_name] += 1

    return labels, counts


def main():
    pairs = []

    # Find annotations even if extraction created extra nested folders.
    for annotation_path in sorted(SOURCE.rglob("ann/*.json")):
        image_path = (
            annotation_path.parent.parent
            / "img"
            / annotation_path.stem
        )

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Could not find the image for {annotation_path}\n"
                f"Expected: {image_path}"
            )

        pairs.append((image_path, annotation_path))

    if len(pairs) < 2:
        raise RuntimeError(
            "Could not find enough image/annotation pairs. "
            "Check that FSOCO was extracted into raw/fsoco."
        )

    if OUTPUT.exists():
        raise RuntimeError(
            f"{OUTPUT} already exists. "
            "Check its contents before preparing the dataset again."
        )

    # Use a repeatable sample for the initial training check.
    random.Random(42).shuffle(pairs)
    pairs = pairs[:500]
    validation_count = max(1, round(len(pairs) * 0.2))

    splits = {
        "val": pairs[:validation_count],
        "train": pairs[validation_count:],
    }

    class_counts = Counter()

    for split, examples in splits.items():
        image_folder = OUTPUT / "images" / split
        label_folder = OUTPUT / "labels" / split
        image_folder.mkdir(parents=True)
        label_folder.mkdir(parents=True)

        for index, (image_path, annotation_path) in enumerate(examples):
            annotation = json.loads(annotation_path.read_text())

            with Image.open(image_path) as image:
                width, height = image.size

            labels, counts = convert_boxes(annotation, width, height)
            class_counts.update(counts)

            # Unique filenames avoid collisions between source folders.
            name = f"{split}_{index:06d}"
            destination = image_folder / (
                name + image_path.suffix.lower()
            )

            # Link to the original image to save disk space.
            destination.symlink_to(image_path.resolve())
            (label_folder / f"{name}.txt").write_text(
                "\n".join(labels)
            )

        print(f"{split}: {len(examples)} images")

    configuration = {
        "path": str(OUTPUT),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "cone"},
    }

    (PROJECT / "cones.yaml").write_text(
        yaml.safe_dump(configuration, sort_keys=False)
    )

    print("\nOriginal cone categories:")
    for name, count in sorted(class_counts.items()):
        print(f"  {name}: {count} boxes")

    print("\nCreated cones.yaml. Dataset preparation complete!")


if __name__ == "__main__":
    main()