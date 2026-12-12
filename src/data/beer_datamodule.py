"""LightningDataModule for the beer images.

Reads data/splits.csv and augments the train images on the fly (a new random version in every epoch).
"""

import csv
from pathlib import Path
from typing import Optional

from lightning import LightningDataModule
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights

CLASS_NAMES = ["beer_bottle", "beer_can", "beer_glass", "not_beer"]

# Per-channel (RGB) mean and standard deviation of the ImageNet training images.
# The pretrained ResNet-50 learned on images normalised as (pixel - mean) / std,
# so the images must be normalised the same way before they go into the network.
# ref: Deng et al. 2009 (ImageNet), TorchVision 2016
IMAGENET_MEAN = ResNet50_Weights.IMAGENET1K_V2.transforms().mean
IMAGENET_STD = ResNet50_Weights.IMAGENET1K_V2.transforms().std


def build_transforms(augmentation: str, image_size: int = 224):
    """Return the transforms for "none" (val/test), "baseline" or "improved" (train)."""
    to_normalized_tensor = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]

    if augmentation == "none":
        steps = [transforms.Resize(256), transforms.CenterCrop(image_size)] + to_normalized_tensor
    elif augmentation == "baseline":
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),  # ref: Szegedy et al. 2015
            transforms.RandomHorizontalFlip(),
        ] + to_normalized_tensor
    elif augmentation == "improved":
        steps = (
            [
                transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),  # ref: Szegedy et al. 2015
                transforms.RandomHorizontalFlip(),
                # ref: Krizhevsky et al. 2012
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
                transforms.RandomRotation(15),
            ]
            + to_normalized_tensor
            + [transforms.RandomErasing(p=0.25)]
        )  # ref: Zhong et al. 2020
    else:
        raise ValueError(f"Unknown augmentation: {augmentation}")

    return transforms.Compose(steps)


class BeerImageDataset(Dataset):
    """Returns (image tensor, class index) for a list of image paths."""

    def __init__(self, image_paths: list, class_indices: list, transform=None) -> None:
        """Store the paths, labels and transform, images are loaded in __getitem__."""
        self.image_paths = image_paths
        self.class_indices = class_indices
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.image_paths)

    def __getitem__(self, index: int):
        """Load one image as RGB, transform it and return it with its class index."""
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_indices[index]


class BeerDataModule(LightningDataModule):
    """Builds the train/val/test datasets from splits.csv."""

    def __init__(
        self,
        data_dir: str = "data/processed",
        splits_csv: str = "data/splits.csv",
        augmentation: str = "baseline",
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,  # Faster data transfer to GPU if True
    ) -> None:
        """Save the arguments as hyperparameters."""
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_train = None
        self.data_val = None
        self.data_test = None

    @property
    def num_classes(self) -> int:
        """Return the number of classes."""
        return len(CLASS_NAMES)

    def setup(self, stage: Optional[str] = None) -> None:
        """Read splits.csv and create the three datasets (only once)."""
        if self.data_train is not None:
            return

        image_paths = {"train": [], "val": [], "test": []}
        class_indices = {"train": [], "val": [], "test": []}
        with open(self.hparams.splits_csv, newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                image_paths[row["split"]].append(Path(self.hparams.data_dir) / row["image_path"])
                class_indices[row["split"]].append(CLASS_NAMES.index(row["class_name"]))

        evaluation_transform = build_transforms("none")
        self.data_train = BeerImageDataset(
            image_paths["train"], class_indices["train"], build_transforms(self.hparams.augmentation)
        )
        self.data_val = BeerImageDataset(image_paths["val"], class_indices["val"], evaluation_transform)
        self.data_test = BeerImageDataset(image_paths["test"], class_indices["test"], evaluation_transform)

    def make_dataloader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        """Return a DataLoader with the batch size and worker settings of this module."""
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled train DataLoader."""
        return self.make_dataloader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader."""
        return self.make_dataloader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        """Return the test DataLoader."""
        return self.make_dataloader(self.data_test, shuffle=False)
