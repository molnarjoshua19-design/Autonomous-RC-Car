from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import math
import shutil
import tempfile

import yaml


PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "raw" / "red_cups"
OUTPUT = PROJECT / "data" / "red_cups"

SPLITS = {
    "run01": "train",
    "run02": "train",
    "run03": "val",
}


def main():
    records = {}
    archives = sorted((RAW / "annotations").glob("*.zip"))

    if len(archives) != 3:
        raise ValueError("Expected three ZIP files in annotations.")

    # Check every archive and label before writing the dataset.
    for archive_path in archives:
        with ZipFile(archive_path) as archive:
            config = yaml.safe_load(archive.read("data.yaml"))
            names = config["names"]
            if names not in ({0: "red_cup"}, ["red_cup"]):
                raise ValueError(
                    f"Unexpected classes in {archive_path.name}: {names}"
                )

            for name in archive.namelist():
                if not name.startswith("labels/") or not name.endswith(".txt"):
                    continue

                stem = Path(name).stem
                run = stem.split("_")[0]

                if run not in SPLITS:
                    raise ValueError(f"Unexpected recording: {stem}")
                if stem in records:
                    raise ValueError(f"Duplicate label: {stem}")

                image = RAW / "frames" / run / f"{stem}.jpg"
                if not image.is_file():
                    raise FileNotFoundError(f"Missing image: {image}")

                text = archive.read(name).decode("utf-8-sig")
                for line in text.splitlines():
                    if not line.strip():
                        continue

                    fields = line.split()
                    if len(fields) != 5 or fields[0] != "0":
                        raise ValueError(f"Invalid detection label: {name}")

                    x, y, width, height = map(float, fields[1:])
                    values = (x, y, width, height)
                    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                        raise ValueError(f"Invalid coordinates: {name}")
                    if width <= 0 or height <= 0:
                        raise ValueError(f"Invalid box size: {name}")

                records[stem] = (image, text, SPLITS[run])

    found_runs = {stem.split("_")[0] for stem in records}
    if found_runs != set(SPLITS):
        raise ValueError(f"Expected all three runs; found {found_runs}")

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Check it before rebuilding."
        )

    # Build in a temporary folder so a failure cannot leave a partial dataset.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()

    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        staging = Path(temporary) / "dataset"

        for split in ("train", "val"):
            (staging / "images" / split).mkdir(parents=True)
            (staging / "labels" / split).mkdir(parents=True)

        for stem, (image, text, split) in sorted(records.items()):
            shutil.copy2(image, staging / "images" / split / image.name)
            (staging / "labels" / split / f"{stem}.txt").write_text(text)
            counts[split] += 1

        config = {
            "path": str(OUTPUT),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "red_cup"},
        }
        (staging / "data.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False)
        )
        staging.rename(OUTPUT)

    for split in ("train", "val"):
        print(f"{split}: {counts[split]} images")

    print("\nImages excluded because no label file was exported:")
    for run in SPLITS:
        missing = [
            image.name
            for image in sorted((RAW / "frames" / run).glob("*.jpg"))
            if image.stem not in records
        ]
        print(f"{run}: {missing}")

    print(f"\nDataset ready: {OUTPUT / 'data.yaml'}")


if __name__ == "__main__":
    main()