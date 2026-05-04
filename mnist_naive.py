"""Non-SOLID MNIST CLI — single-file God class.

Companion counter-example to ``mnist_cli.py`` + ``mnist/``. Same surface,
same predicted digits on ``data/test/*.png`` after a seeded 1-epoch CPU
train. Different structure: every responsibility lives on one class.

Each principle is violated on purpose:
- SRP: ``MnistApp`` holds dataset, model, training, evaluation, image
  loading, preprocessing, inference, rendering, and persistence.
- OCP: ``_build_model(arch)`` and ``load_image(path)`` use if/elif chains;
  adding an arch or format is an edit to this class.
- LSP: ``FastMnistApp`` overrides ``train`` to return a sentinel string
  when ``epochs > 3``; downstream rendering crashes — substitution is
  not safe.
- ISP: ``MnistTool`` declares 11 abstractmethods; ``predict`` callers
  inherit training-time methods they never use.
- DIP: ``Console()`` instantiated inside methods; MNIST root hardcoded;
  ``torch.save`` / ``torch.load`` scattered; the CLI body reaches into
  ``instance._train_loop`` / private rendering helpers.

Usage:
    python mnist_naive.py train  --epochs 5
    python mnist_naive.py predict path/to/digit.png
    python mnist_naive.py train --fast --epochs 5    # crashes (LSP demo)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import typer
from PIL import Image, ImageOps, ImageStat
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =============================================================================
# ISP violation — one mega-interface every consumer must depend on, even
# when the caller only needs a single method.
# =============================================================================


class MnistTool(ABC):
    """Mega-interface — every method is mandatory."""

    @abstractmethod
    def train(self, epochs: int, batch_size: int, lr: float) -> Any: ...
    @abstractmethod
    def evaluate(self) -> dict: ...
    @abstractmethod
    def predict(self, image_tensor: torch.Tensor, top_k: int) -> dict: ...
    @abstractmethod
    def load_image(self, path: Path) -> Image.Image: ...
    @abstractmethod
    def preprocess(self, img: Image.Image) -> torch.Tensor: ...
    @abstractmethod
    def save_weights(self, path: Path) -> None: ...
    @abstractmethod
    def load_weights(self, path: Path) -> None: ...
    @abstractmethod
    def render_progress(self, epoch: int, total: int, batches: int) -> Any: ...
    @abstractmethod
    def render_metrics(self, metrics: dict) -> None: ...
    @abstractmethod
    def render_prediction(self, prediction: dict) -> None: ...
    @abstractmethod
    def download_dataset(self) -> None: ...


# =============================================================================
# SRP / OCP / DIP violations — the God class.
# =============================================================================


class MnistApp(MnistTool):
    """Everything-in-one MNIST tool. The pizzaiolo making tiramisù."""

    _DATA_ROOT = "./data"        # hardcoded — DIP violation
    _MNIST_MEAN = 0.1307
    _MNIST_STD = 0.3081

    def __init__(self, device: str = "cpu", arch: str = "cnn") -> None:
        self._device = self._resolve_device(device)
        self._arch = arch
        self._model = self._build_model(arch).to(self._device)
        self._train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((self._MNIST_MEAN,), (self._MNIST_STD,)),
            ]
        )

    # ------------- Device resolution ----------------------------------------
    @staticmethod
    def _resolve_device(name: str) -> torch.device:
        if name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(name)

    # ------------- Model build (OCP if/elif) --------------------------------
    def _build_model(self, arch: str) -> nn.Module:
        if arch == "cnn":
            return nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
                nn.Flatten(),
                nn.Linear(9216, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 10),
            )
        elif arch == "mlp":
            return nn.Sequential(
                nn.Flatten(),
                nn.Linear(784, 128),
                nn.ReLU(),
                nn.Linear(128, 10),
            )
        else:
            raise ValueError(f"unknown arch {arch}")

    # ------------- Dataset (DIP — hardcoded torchvision) --------------------
    def download_dataset(self) -> None:
        datasets.MNIST(root=self._DATA_ROOT, train=True, download=True)
        datasets.MNIST(root=self._DATA_ROOT, train=False, download=True)

    def _train_loader(self, batch_size: int) -> DataLoader:
        ds = datasets.MNIST(
            root=self._DATA_ROOT,
            train=True,
            download=True,
            transform=self._train_transform,
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    def _test_loader(self, batch_size: int) -> DataLoader:
        ds = datasets.MNIST(
            root=self._DATA_ROOT,
            train=False,
            download=True,
            transform=self._train_transform,
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # ------------- Training -------------------------------------------------
    def train(self, epochs: int, batch_size: int = 64, lr: float = 1e-3) -> dict:
        return self._train_loop(epochs=epochs, batch_size=batch_size, lr=lr)

    def _train_loop(self, epochs: int, batch_size: int, lr: float) -> dict:
        loader = self._train_loader(batch_size)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)
        epoch_losses: list[float] = []
        start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            self._model.train()
            running = 0.0
            n_batches = len(loader)
            handle = self.render_progress(
                epoch=epoch, total=epochs, batches=n_batches
            )
            try:
                for data, target in loader:
                    data = data.to(self._device)
                    target = target.to(self._device)
                    optimizer.zero_grad()
                    output = self._model(data)
                    loss = F.cross_entropy(output, target)
                    loss.backward()
                    optimizer.step()
                    running += loss.item()
                    handle.update(loss.item())
            finally:
                handle.close()
            epoch_losses.append(running / max(1, n_batches))
        eval_metrics = self.evaluate()
        duration = time.perf_counter() - start
        return {
            "epoch_losses": tuple(epoch_losses),
            "loss": eval_metrics["loss"],
            "accuracy": eval_metrics["accuracy"],
            "duration_s": duration,
        }

    # ------------- Evaluation -----------------------------------------------
    def evaluate(self) -> dict:
        loader = self._test_loader(batch_size=64)
        self._model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in loader:
                data = data.to(self._device)
                target = target.to(self._device)
                output = self._model(data)
                loss_sum += F.cross_entropy(
                    output, target, reduction="sum"
                ).item()
                pred = output.argmax(dim=1)
                correct += int((pred == target).sum().item())
                total += target.size(0)
        return {
            "loss": loss_sum / max(1, total),
            "accuracy": correct / max(1, total),
        }

    # ------------- Image loading (OCP if/elif on suffix) --------------------
    def load_image(self, path: Path) -> Image.Image:
        suffix = path.suffix.lower()
        if suffix == ".png":
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            return Image.open(path)
        elif suffix in (".jpg", ".jpeg"):
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            return Image.open(path)
        else:
            raise ValueError(
                f"Unsupported format {path.suffix}; use .png or .jpg/.jpeg"
            )

    # ------------- Preprocessing (5 inline private methods) -----------------
    def preprocess(self, img: Image.Image) -> torch.Tensor:
        gray = self._to_grayscale(img)
        inverted = self._auto_invert(gray)
        sized = self._resize_with_padding(inverted, 28)
        tensor = self._to_tensor(sized)
        return self._normalize(tensor, self._MNIST_MEAN, self._MNIST_STD)

    @staticmethod
    def _to_grayscale(img: Image.Image) -> Image.Image:
        return img.convert("L")

    @staticmethod
    def _auto_invert(img: Image.Image) -> Image.Image:
        gray = img if img.mode == "L" else img.convert("L")
        mean = ImageStat.Stat(gray).mean[0]
        return ImageOps.invert(gray) if mean > 127 else gray

    @staticmethod
    def _resize_with_padding(img: Image.Image, size: int) -> Image.Image:
        w, h = img.size
        scale = size / max(w, h)
        new_size = (
            max(1, int(round(w * scale))),
            max(1, int(round(h * scale))),
        )
        resized = img.resize(new_size, Image.Resampling.LANCZOS)
        canvas = Image.new("L", (size, size), color=0)
        offset = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
        canvas.paste(resized, offset)
        return canvas

    @staticmethod
    def _to_tensor(img: Image.Image) -> torch.Tensor:
        return TF.to_tensor(img)

    @staticmethod
    def _normalize(t: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        return TF.normalize(t, [mean], [std])

    # ------------- Inference ------------------------------------------------
    def predict(self, image_tensor: torch.Tensor, top_k: int = 3) -> dict:
        self._model.eval()
        with torch.no_grad():
            batch = (
                image_tensor.unsqueeze(0).to(self._device)
                if image_tensor.dim() == 3
                else image_tensor.to(self._device)
            )
            logits = self._model(batch)
            probs = F.softmax(logits, dim=1).squeeze(0)
        k = min(top_k, probs.numel())
        top_probs, top_idx = torch.topk(probs, k)
        ranking = tuple(
            (int(i.item()), float(p.item()))
            for p, i in zip(top_probs, top_idx)
        )
        digit, confidence = ranking[0]
        return {"digit": digit, "confidence": confidence, "top_k": ranking}

    # ------------- Persistence (DIP — torch.save/load inline) ---------------
    def save_weights(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), path)

    def load_weights(self, path: Path) -> None:
        state = torch.load(path, map_location=self._device)
        self._model.load_state_dict(state)
        self._model.to(self._device)
        self._model.eval()

    # ------------- Rendering (DIP — Console() inline, no injection) ---------
    def render_progress(self, epoch: int, total: int, batches: int) -> Any:
        console = Console()
        progress = Progress(
            TextColumn(f"[bold cyan]Epoch {epoch}/{total}[/bold cyan]"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} batches"),
            TextColumn("loss=[yellow]{task.fields[loss]}[/yellow]"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        )
        progress.start()
        task_id = progress.add_task("train", total=batches, loss="-.----")

        class _Handle:
            def __init__(self, p: Progress, tid: Any) -> None:
                self._p = p
                self._tid = tid

            def update(self, loss: float) -> None:
                self._p.update(self._tid, advance=1, loss=f"{loss:.4f}")

            def close(self) -> None:
                self._p.stop()

        return _Handle(progress, task_id)

    def render_metrics(self, metrics: dict) -> None:
        console = Console()
        table = Table(
            title="Training results", show_header=True, header_style="bold"
        )
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Test loss", f"{metrics['loss']:.4f}")
        table.add_row("Test accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        table.add_row("Duration", f"{metrics['duration_s']:.1f}s")
        console.print(table)

    def render_prediction(self, prediction: dict) -> None:
        console = Console()
        body = Text()
        body.append("Predicted digit: ", style="bold")
        body.append(f"{prediction['digit']}\n", style="bold green")
        body.append("Confidence: ", style="bold")
        body.append(
            f"{prediction['confidence'] * 100:.2f}%\n\n", style="yellow"
        )
        body.append("Top-k:\n", style="bold")
        for digit, prob in prediction["top_k"]:
            body.append(f"  {digit}  {prob * 100:6.2f}%\n")
        console.print(Panel(body, title="Prediction", border_style="cyan"))


# =============================================================================
# LSP violation — subclass overrides ``train`` to break the parent contract.
# =============================================================================


class FastMnistApp(MnistApp):
    """Skips evaluation when ``epochs > 3`` and returns a sentinel string.

    Same signature as ``MnistApp.train``, broken contract: callers expect a
    metrics dict and crash on the rendering step. Substitution is not safe.
    """

    def train(self, epochs: int, batch_size: int = 64, lr: float = 1e-3) -> Any:
        if epochs > 3:
            return "skipped"
        return super().train(epochs=epochs, batch_size=batch_size, lr=lr)


# =============================================================================
# CLI — bodies reach into private methods (DIP). Surface mirrors mnist_cli.py.
# =============================================================================


def _seed_for_determinism() -> None:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Non-SOLID MNIST CLI — God-class counter-example.",
)


@app.command()
def train(
    epochs: int = typer.Option(5, help="Number of training epochs."),
    batch_size: int = typer.Option(64, help="Mini-batch size."),
    lr: float = typer.Option(1e-3, help="Adam learning rate."),
    model_path: Path = typer.Option(
        Path("./mnist_naive.pt"), help="Where to save model weights."
    ),
    device: str = typer.Option("auto", help="auto | cpu | cuda | mps."),
    arch: str = typer.Option("cnn", help="cnn | mlp (OCP demo flag)."),
    fast: bool = typer.Option(
        False,
        "--fast",
        help="Skip evaluation when epochs > 3 (LSP demo — crashes downstream).",
    ),
    data_dir: Path = typer.Option(
        Path("./data"),
        help="Unused on naive — surface parity only; root is hardcoded.",
    ),
) -> None:
    """Train the God-class CNN and save its weights."""
    _seed_for_determinism()
    _ = data_dir
    cls = FastMnistApp if fast else MnistApp
    instance = cls(device=device, arch=arch)
    metrics = instance.train(epochs=epochs, batch_size=batch_size, lr=lr)
    # Reaches blindly into the rendering helper — crashes when LSP fires.
    instance.render_metrics(metrics)
    instance.save_weights(model_path)
    Console().print(f"[cyan]Saved weights to {model_path}[/cyan]")


@app.command()
def predict(
    image: Path = typer.Argument(..., help="Path to a PNG or JPEG image."),
    model_path: Path = typer.Option(
        Path("./mnist_naive.pt"), help="Saved model weights."
    ),
    top_k: int = typer.Option(
        3, min=1, max=10, help="How many top guesses to show."
    ),
    device: str = typer.Option("auto", help="auto | cpu | cuda | mps."),
    arch: str = typer.Option("cnn", help="cnn | mlp."),
    fast: bool = typer.Option(
        False, "--fast", help="No-op on predict; surface parity only."
    ),
) -> None:
    """Classify the digit in a PNG/JPEG image."""
    _seed_for_determinism()
    _ = fast
    # ISP violation in action: predict needs only inference, but a full
    # MnistApp is constructed (training transforms, dataset paths, etc.).
    instance = MnistApp(device=device, arch=arch)
    if not model_path.exists():
        Console().print(
            Panel(
                f"Model weights not found at {model_path}. Run `train` first.",
                title="Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
    instance.load_weights(model_path)
    raw = instance.load_image(image)
    tensor = instance.preprocess(raw)
    prediction = instance.predict(tensor, top_k=top_k)
    instance.render_prediction(prediction)


if __name__ == "__main__":
    app()
