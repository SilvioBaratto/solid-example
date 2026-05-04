"""Rich-based Reporter — the only adapter that imports ``rich``."""

from __future__ import annotations

from typing import Any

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

from mnist.domain.protocols import ProgressHandle
from mnist.domain.value_objects import Metrics, Prediction


class _RichProgressHandle:
    def __init__(self, progress: Progress, task_id: Any) -> None:
        self._progress = progress
        self._task_id = task_id

    def update(self, loss: float) -> None:
        self._progress.update(self._task_id, advance=1, loss=f"{loss:.4f}")

    def close(self) -> None:
        self._progress.stop()


class RichReporter:
    """Renders training, evaluation, and prediction with Rich."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()

    def epoch_progress(
        self, epoch: int, total: int, batches: int
    ) -> ProgressHandle:
        progress = Progress(
            TextColumn(f"[bold cyan]Epoch {epoch}/{total}[/bold cyan]"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} batches"),
            TextColumn("loss=[yellow]{task.fields[loss]}[/yellow]"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self._console,
            transient=False,
        )
        progress.start()
        task_id = progress.add_task("train", total=batches, loss="-.----")
        return _RichProgressHandle(progress, task_id)

    def show_metrics(self, metrics: Metrics, duration_s: float) -> None:
        table = Table(
            title="Training results", show_header=True, header_style="bold"
        )
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Test loss", f"{metrics.loss:.4f}")
        table.add_row("Test accuracy", f"{metrics.accuracy * 100:.2f}%")
        table.add_row("Duration", f"{duration_s:.1f}s")
        self._console.print(table)

    def show_prediction(self, prediction: Prediction) -> None:
        body = Text()
        body.append("Predicted digit: ", style="bold")
        body.append(f"{prediction.digit}\n", style="bold green")
        body.append("Confidence: ", style="bold")
        body.append(f"{prediction.confidence * 100:.2f}%\n\n", style="yellow")
        body.append("Top-k:\n", style="bold")
        for digit, prob in prediction.top_k:
            body.append(f"  {digit}  {prob * 100:6.2f}%\n")
        self._console.print(Panel(body, title="Prediction", border_style="cyan"))

    def info(self, message: str) -> None:
        self._console.print(f"[cyan]{message}[/cyan]")

    def error(self, message: str) -> None:
        self._console.print(Panel(message, title="Error", border_style="red"))
