"""Frozen value objects passed across layer boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    device: torch.device
    data_dir: Path


@dataclass(frozen=True)
class Metrics:
    loss: float
    accuracy: float


@dataclass(frozen=True)
class TrainingReport:
    epoch_losses: tuple[float, ...]
    final_metrics: Metrics
    duration_s: float


@dataclass(frozen=True)
class Prediction:
    digit: int
    confidence: float
    top_k: tuple[tuple[int, float], ...]
