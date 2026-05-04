"""Role-based protocols — high-level code depends on these, never concretes (DIP/ISP).

Each protocol is small (1–3 methods); callers depend only on the slice they need.
The domain layer must stay free of ``torchvision``, ``PIL``, and ``rich`` —
``ImageSource.load`` returns ``Any`` rather than ``PIL.Image.Image`` so this
file does not import PIL. Concrete adapters in ``mnist/sources/`` return real
PIL Images.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .value_objects import Metrics, Prediction, TrainingReport


@runtime_checkable
class DatasetProvider(Protocol):
    """Source of train/test batches."""

    def train_loader(self) -> DataLoader: ...
    def test_loader(self) -> DataLoader: ...


@runtime_checkable
class ImageSource(Protocol):
    """Loads a raw image from a path."""

    def load(self, path: Path) -> Any: ...


class ImageTransform(ABC):
    """One step in an image preprocessing pipeline.

    Input/output types are intentionally ``Any``: pipeline steps may accept a
    PIL Image and return a PIL Image, or accept a PIL Image and return a
    Tensor. The Pipeline composite checks the final output is what the
    caller expects.
    """

    @abstractmethod
    def __call__(self, sample: Any) -> Any: ...


@runtime_checkable
class ModelPersistence(Protocol):
    """Saves and reloads model weights."""

    def save(self, model: nn.Module, path: Path) -> None: ...
    def load(self, path: Path, device: torch.device) -> nn.Module: ...


class ProgressHandle(Protocol):
    """Per-epoch progress tracker handed back by Reporter."""

    def update(self, loss: float) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class Reporter(Protocol):
    """Renders progress and results to the user."""

    def epoch_progress(
        self, epoch: int, total: int, batches: int
    ) -> ProgressHandle: ...
    def show_metrics(self, metrics: Metrics, duration_s: float) -> None: ...
    def show_prediction(self, prediction: Prediction) -> None: ...
    def info(self, message: str) -> None: ...
    def error(self, message: str) -> None: ...


class Trainer(Protocol):
    """Trains a model against a dataset."""

    def fit(
        self, model: nn.Module, provider: DatasetProvider
    ) -> TrainingReport: ...


class Evaluator(Protocol):
    """Measures a trained model on a dataset."""

    def evaluate(
        self, model: nn.Module, provider: DatasetProvider
    ) -> Metrics: ...


class Predictor(Protocol):
    """Runs inference on a single image tensor."""

    def predict(
        self, model: nn.Module, image: torch.Tensor, top_k: int
    ) -> Prediction: ...
