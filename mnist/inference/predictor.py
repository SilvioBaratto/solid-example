"""Softmax + top-k inference."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist.domain.value_objects import Prediction


class TorchPredictor:
    """Runs a single image through a trained model."""

    def __init__(self, device: torch.device) -> None:
        self._device = device

    def predict(
        self, model: nn.Module, image: torch.Tensor, top_k: int
    ) -> Prediction:
        model.eval()
        model.to(self._device)
        with torch.no_grad():
            batch = (
                image.unsqueeze(0).to(self._device)
                if image.dim() == 3
                else image.to(self._device)
            )
            logits = model(batch)
            probs = F.softmax(logits, dim=1).squeeze(0)
        k = min(top_k, probs.numel())
        top_probs, top_idx = torch.topk(probs, k)
        ranking = tuple(
            (int(i.item()), float(p.item())) for p, i in zip(top_probs, top_idx)
        )
        digit, confidence = ranking[0]
        return Prediction(digit=digit, confidence=confidence, top_k=ranking)
