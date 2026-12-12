"""LightningModule: pretrained ResNet-50 with a 4-class output, evaluated with macro F1."""

from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification import BinaryAccuracy, MulticlassAccuracy, MulticlassF1Score
from torchvision.models import ResNet50_Weights, resnet50

NOT_BEER_CLASS_INDEX = 3


def build_resnet50(number_of_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """Return a ResNet-50 whose last layer has `number_of_classes` outputs."""
    # ref: He et al. 2016 (ResNet), Deng et al. 2009 (ImageNet weights)
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, number_of_classes)
    return model


def beer_vs_not_beer(class_indices: torch.Tensor) -> torch.Tensor:
    """Map class indices to 1 (any beer class) or 0 (not_beer)."""
    return (class_indices != NOT_BEER_CLASS_INDEX).long()


class BeerLitModule(LightningModule):
    """Training, validation and test logic for the beer classifier."""

    def __init__(
        self,
        optimizer: Any,
        scheduler: Any = None,
        number_of_classes: int = 4,
        pretrained: bool = True,
        label_smoothing: float = 0.0,
        compile: bool = False,
    ) -> None:
        """Create the network, the loss and the metrics for train, val and test."""
        super().__init__()
        # optimizer/scheduler are partial functions, saved in a checkpoint they break weights_only loading
        self.save_hyperparameters(logger=False, ignore=["optimizer", "scheduler"])
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.net = build_resnet50(number_of_classes, pretrained)
        self.criterion = torch.nn.CrossEntropyLoss(
            label_smoothing=label_smoothing
        )  # ref: Szegedy et al. 2016

        self.train_f1 = MulticlassF1Score(num_classes=number_of_classes, average="macro")
        self.val_f1 = MulticlassF1Score(num_classes=number_of_classes, average="macro")
        self.test_f1 = MulticlassF1Score(num_classes=number_of_classes, average="macro")

        self.train_accuracy = MulticlassAccuracy(num_classes=number_of_classes)
        self.val_accuracy = MulticlassAccuracy(num_classes=number_of_classes)
        self.test_accuracy = MulticlassAccuracy(num_classes=number_of_classes)

        self.val_beer_accuracy = BinaryAccuracy()
        self.test_beer_accuracy = BinaryAccuracy()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_f1_best = MaxMetric()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return the logits (one score per class)."""
        return self.net(images)

    def model_step(self, batch: Tuple[torch.Tensor, torch.Tensor]):
        """Return loss, predictions and targets for one batch."""
        images, targets = batch
        logits = self.forward(images)
        loss = self.criterion(logits, targets)
        predictions = torch.argmax(logits, dim=1)
        return loss, predictions, targets

    def training_step(self, batch, batch_index: int) -> torch.Tensor:
        """Log the train metrics and return the loss."""
        loss, predictions, targets = self.model_step(batch)

        self.train_loss(loss)
        self.train_f1(predictions, targets)
        self.train_accuracy(predictions, targets)

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/f1_macro", self.train_f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_accuracy, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_index: int) -> None:
        """Log the validation metrics."""
        loss, predictions, targets = self.model_step(batch)

        self.val_loss(loss)
        self.val_f1(predictions, targets)
        self.val_accuracy(predictions, targets)
        self.val_beer_accuracy(beer_vs_not_beer(predictions), beer_vs_not_beer(targets))

        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/f1_macro", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_accuracy, on_step=False, on_epoch=True)
        self.log("val/beer_acc", self.val_beer_accuracy, on_step=False, on_epoch=True)

    def on_validation_epoch_end(self) -> None:
        """Log the best validation macro F1 so far."""
        current_f1 = self.val_f1.compute()
        self.val_f1_best(current_f1)
        self.log("val/f1_macro_best", self.val_f1_best.compute(), prog_bar=True)

    def test_step(self, batch, batch_index: int) -> None:
        """Log the test metrics."""
        loss, predictions, targets = self.model_step(batch)

        self.test_loss(loss)
        self.test_f1(predictions, targets)
        self.test_accuracy(predictions, targets)
        self.test_beer_accuracy(beer_vs_not_beer(predictions), beer_vs_not_beer(targets))

        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self.log("test/f1_macro", self.test_f1, on_step=False, on_epoch=True)
        self.log("test/acc", self.test_accuracy, on_step=False, on_epoch=True)
        self.log("test/beer_acc", self.test_beer_accuracy, on_step=False, on_epoch=True)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Create the optimizer and, if given, the scheduler (monitored on val/loss)."""
        optimizer = self.optimizer_factory(params=self.parameters())
        if self.scheduler_factory is None:
            return {"optimizer": optimizer}

        scheduler = self.scheduler_factory(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
