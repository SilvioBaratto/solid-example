"""Adam-based training loop — depends only on domain protocols (DIP)."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist.domain.protocols import DatasetProvider, Reporter
from mnist.domain.value_objects import TrainingConfig, TrainingReport

from .evaluator import AccuracyEvaluator


class SgdTrainer:
    """Trains a model with Adam. Reporter is injected via constructor."""

    def __init__(self, config: TrainingConfig, reporter: Reporter) -> None:
        self._config = config
        self._reporter = reporter

    def fit(self, model: nn.Module, provider: DatasetProvider) -> TrainingReport:
        device = self._config.device
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self._config.learning_rate)
        loader = provider.train_loader()
        epoch_losses: list[float] = []
        start = time.perf_counter()

        for epoch in range(1, self._config.epochs + 1):
            model.train()
            running = 0.0
            n_batches = len(loader)
            handle = self._reporter.epoch_progress(
                epoch=epoch, total=self._config.epochs, batches=n_batches
            )
            try:
                for data, target in loader:
                    data = data.to(device)
                    target = target.to(device)
                    optimizer.zero_grad()
                    output = model(data)
                    loss = F.cross_entropy(output, target)
                    loss.backward()
                    optimizer.step()
                    running += loss.item()
                    handle.update(loss.item())
            finally:
                handle.close()
            epoch_losses.append(running / max(1, n_batches))

        # Self-instantiated evaluator — preserved verbatim from the single-file
        # version. Tighter DIP would inject an Evaluator; out of scope here.
        final_metrics = AccuracyEvaluator(device).evaluate(model, provider)
        duration = time.perf_counter() - start
        return TrainingReport(
            epoch_losses=tuple(epoch_losses),
            final_metrics=final_metrics,
            duration_s=duration,
        )
