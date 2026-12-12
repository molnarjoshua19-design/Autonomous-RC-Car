import cv2
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset


class TrackDataset(Dataset):

    def __init__(self, image_dir, mask_dir,
                 width=320, height=240):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)

        self.width = width
        self.height = height

        self.samples = []

        # Verify directories exist
        if not self.image_dir.is_dir():
            raise FileNotFoundError(self.image_dir)

        if not self.mask_dir.is_dir():
            raise FileNotFoundError(self.mask_dir)

        # Index all images
        image_files = {}

        for image_path in self.image_dir.rglob("*"):

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            image_id = (
                image_path.relative_to(self.image_dir)
                .with_suffix("")
                .as_posix()
            )

            if image_id in image_files:
                raise ValueError(
                    f"Duplicate image: {image_id}"
                )

            image_files[image_id] = image_path

        # Find annotated image-mask pairs
        mask_files = sorted(
            self.mask_dir.rglob("*.png")
        )

        matched_ids = set()

        for mask_path in mask_files:

            image_id = (
                mask_path.relative_to(self.mask_dir)
                .with_suffix("")
                .as_posix()
            )

            image_path = image_files.get(image_id)

            if image_path is None:
                raise ValueError(
                    f"No matching image: {image_id}"
                )

            self.samples.append(
                (image_path, mask_path)
            )

            matched_ids.add(image_id)

        # Verify every image has a mask
        unmatched = set(image_files) - matched_ids

        if unmatched:
            raise ValueError(
                f"Images without masks: {len(unmatched)}"
            )

        if not self.samples:
            raise ValueError("No image-mask pairs found")

        print("----------------------------------")
        print(f"Dataset: {self.image_dir.parent.name}")
        print(f"Images: {self.image_dir}")
        print(f"Masks: {self.mask_dir}")
        print(f"Samples: {len(self.samples)}")
        print(f"Resolution: {width} x {height}")
        print("----------------------------------")

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load original image
        image = cv2.imread(str(image_path))

        # Load binary mask
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise ValueError(
                f"Failed to load {image_path.name}"
            )

        # Verify matching dimensions
        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Dimension mismatch: {image_path.name}"
            )

        # Convert BGR to RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Resize image
        image = cv2.resize(
            image,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA
        )

        # Resize mask
        mask = cv2.resize(
            mask,
            (self.width, self.height),
            interpolation=cv2.INTER_NEAREST
        )

        # Normalize image to 0-1
        image = image.astype(np.float32) / 255.0

        # Convert mask to binary values
        mask = (mask > 127).astype(np.float32)

        # Convert image to PyTorch tensor
        image = torch.from_numpy(image)

        image = image.permute(2, 0, 1).contiguous()

        # Convert mask to PyTorch tensor
        mask = torch.from_numpy(mask)

        mask = mask.unsqueeze(0)

        return image, mask