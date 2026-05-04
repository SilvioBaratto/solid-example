"""SOLID MNIST CLI — composition root.

The only module that imports concretes from every layer. Application
services (training, inference) depend on protocols, not on this file.

Usage:
    python mnist_cli.py train --epochs 5
    python mnist_cli.py predict path/to/digit.png
    python -m mnist train               # equivalent (via mnist/__main__.py)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import typer

from mnist.architectures import SimpleCNN
from mnist.data import MNISTDatasetProvider
from mnist.domain import (
    DatasetProvider,
    ImageSource,
    ModelPersistence,
    Predictor,
    Trainer,
    TrainingConfig,
    UnsupportedFormatError,
)
from mnist.inference import TorchPredictor
from mnist.persistence import TorchModelPersistence
from mnist.preprocessing import (
    AutoInvert,
    Normalize,
    Pipeline,
    ResizeWithPadding,
    ToGrayscale,
    ToTensor,
)
from mnist.reporting import RichReporter
from mnist.sources import FileImageSource
from mnist.training import SgdTrainer


def _seed_for_determinism() -> None:
    """Pin RNG and deterministic kernels for parity with mnist_naive.py."""
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _build_image_pipeline() -> Pipeline:
    return Pipeline(
        [
            ToGrayscale(),
            AutoInvert(),
            ResizeWithPadding(size=28),
            ToTensor(),
            Normalize(mean=0.1307, std=0.3081),
        ]
    )


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="SOLID MNIST CLI — train a CNN on MNIST and classify digits.",
)


@app.command()
def train(
    epochs: int = typer.Option(5, help="Number of training epochs."),
    batch_size: int = typer.Option(64, help="Mini-batch size."),
    lr: float = typer.Option(1e-3, help="Adam learning rate."),
    data_dir: Path = typer.Option(
        Path("./data"), help="Where MNIST is downloaded."
    ),
    model_path: Path = typer.Option(
        Path("./mnist_solid.pt"), help="Where to save model weights."
    ),
    device: str = typer.Option("auto", help="auto | cpu | cuda | mps."),
    fast: bool = typer.Option(
        False,
        "--fast",
        help="Lower epoch budget for a quick smoke run. SOLID variant: pure config tweak.",
    ),
) -> None:
    """Train a CNN on MNIST and save its weights."""
    _seed_for_determinism()
    reporter = RichReporter()
    try:
        torch_device = _resolve_device(device)
        effective_epochs = min(epochs, 1) if fast else epochs
        config = TrainingConfig(
            epochs=effective_epochs,
            batch_size=batch_size,
            learning_rate=lr,
            device=torch_device,
            data_dir=data_dir,
        )
        reporter.info(
            f"Training on {torch_device} for {effective_epochs} epoch(s), "
            f"batch={batch_size}, lr={lr}"
        )

        provider: DatasetProvider = MNISTDatasetProvider(
            data_dir=data_dir, batch_size=batch_size
        )
        model: nn.Module = SimpleCNN()
        trainer: Trainer = SgdTrainer(config=config, reporter=reporter)
        persistence: ModelPersistence = TorchModelPersistence(SimpleCNN)

        report = trainer.fit(model=model, provider=provider)
        reporter.show_metrics(report.final_metrics, report.duration_s)

        persistence.save(model, model_path)
        reporter.info(f"Saved weights to {model_path}")
    except Exception as exc:
        reporter.error(str(exc))
        raise typer.Exit(code=1) from exc


@app.command()
def predict(
    image: Path = typer.Argument(..., help="Path to a PNG or JPEG image."),
    model_path: Path = typer.Option(
        Path("./mnist_solid.pt"), help="Saved model weights."
    ),
    top_k: int = typer.Option(
        3, min=1, max=10, help="How many top guesses to show."
    ),
    device: str = typer.Option("auto", help="auto | cpu | cuda | mps."),
    fast: bool = typer.Option(
        False,
        "--fast",
        help="No-op on predict; kept for surface parity with mnist_naive.py.",
    ),
) -> None:
    """Classify the digit in a PNG/JPEG image."""
    _seed_for_determinism()
    _ = fast  # surface-parity flag, intentionally unused
    reporter = RichReporter()
    try:
        torch_device = _resolve_device(device)
        source: ImageSource = FileImageSource()
        pipeline = _build_image_pipeline()
        persistence: ModelPersistence = TorchModelPersistence(SimpleCNN)
        predictor: Predictor = TorchPredictor(device=torch_device)

        raw = source.load(image)
        tensor = pipeline(raw)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Pipeline must end with a tensor.")

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {model_path}. Run `train` first."
            )
        model = persistence.load(model_path, torch_device)
        prediction = predictor.predict(model=model, image=tensor, top_k=top_k)
        reporter.show_prediction(prediction)
    except UnsupportedFormatError as exc:
        reporter.error(str(exc))
        raise typer.Exit(code=1) from exc
    except FileNotFoundError as exc:
        reporter.error(str(exc))
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        reporter.error(f"{type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
