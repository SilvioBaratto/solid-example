"""torchvision MNIST + DataLoader adapter."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class MNISTDatasetProvider:
    """Wraps torchvision MNIST + DataLoader."""

    _NORMALIZE = transforms.Normalize((0.1307,), (0.3081,))

    def __init__(self, data_dir: Path, batch_size: int) -> None:
        self._data_dir = data_dir
        self._batch_size = batch_size
        self._transform = transforms.Compose(
            [transforms.ToTensor(), self._NORMALIZE]
        )

    def _loader(self, train: bool) -> DataLoader:
        dataset = datasets.MNIST(
            root=str(self._data_dir),
            train=train,
            download=True,
            transform=self._transform,
        )
        return DataLoader(
            dataset,
            batch_size=self._batch_size,
            shuffle=train,
            num_workers=0,
        )

    def train_loader(self) -> DataLoader:
        return self._loader(train=True)

    def test_loader(self) -> DataLoader:
        return self._loader(train=False)
