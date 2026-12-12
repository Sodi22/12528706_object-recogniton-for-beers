"""Tests for the beer data module and model, using a tiny fake dataset in tmp_path."""

import csv
import functools
from pathlib import Path

import numpy as np
import pytest
import torch
from lightning import Trainer
from PIL import Image

from src.data.beer_datamodule import CLASS_NAMES, BeerDataModule, build_transforms
from src.models.beer_module import BeerLitModule, beer_vs_not_beer


def make_fake_dataset(folder: Path) -> BeerDataModule:
    """Create 3 random images per class (one per split) and return a data module for them."""
    random_generator = np.random.default_rng(0)
    rows = []
    for class_name in CLASS_NAMES:
        (folder / class_name).mkdir(parents=True)
        for split in ("train", "val", "test"):
            image_path = f"{class_name}/VID_{split}_frame0000.jpg"
            pixels = random_generator.integers(0, 256, size=(300, 200, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / image_path)
            rows.append([image_path, class_name, f"VID_{split}", split])

    csv_path = folder / "splits.csv"
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "class_name", "recording", "split"])
        writer.writerows(rows)
    return BeerDataModule(data_dir=str(folder), splits_csv=str(csv_path), batch_size=4)


@pytest.mark.parametrize("augmentation", ["none", "baseline", "improved"])
def test_build_transforms_output_shape(augmentation: str) -> None:
    """Every augmentation gives a float tensor of shape [3, 224, 224]."""
    image = Image.new("RGB", (512, 910), color=(200, 150, 50))
    tensor = build_transforms(augmentation)(image)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32


def test_build_transforms_unknown_name() -> None:
    """An unknown augmentation name raises a ValueError."""
    with pytest.raises(ValueError):
        build_transforms("basline")


def test_datamodule_batches(tmp_path) -> None:
    """A train batch has images [B, 3, 224, 224] and int64 labels."""
    data_module = make_fake_dataset(tmp_path)
    data_module.setup()

    assert len(data_module.data_train) == len(data_module.data_val) == len(data_module.data_test) == 4
    images, labels = next(iter(data_module.train_dataloader()))
    assert images.shape == (4, 3, 224, 224)
    assert labels.dtype == torch.int64
    assert sorted(labels.tolist()) == [0, 1, 2, 3]


def test_beer_vs_not_beer() -> None:
    """Class indices [0, 1, 2, 3] map to [1, 1, 1, 0]."""
    assert beer_vs_not_beer(torch.tensor([0, 1, 2, 3])).tolist() == [1, 1, 1, 0]


def test_model_output_shape() -> None:
    """The model gives logits of shape [batch, 4]."""
    model = BeerLitModule(optimizer=functools.partial(torch.optim.AdamW, lr=1e-4), pretrained=False)
    assert model(torch.randn(2, 3, 224, 224)).shape == (2, 4)


def test_one_epoch_on_cpu(tmp_path) -> None:
    """One training epoch on the fake dataset runs on CPU."""
    data_module = make_fake_dataset(tmp_path)
    model = BeerLitModule(optimizer=functools.partial(torch.optim.AdamW, lr=1e-4), pretrained=False)
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )

    trainer.fit(model, datamodule=data_module)
    results = trainer.test(model, datamodule=data_module, verbose=False)

    assert trainer.current_epoch == 1
    assert {"test/loss", "test/f1_macro", "test/acc", "test/beer_acc"} <= set(results[0])
    assert torch.isfinite(torch.tensor(results[0]["test/loss"]))
