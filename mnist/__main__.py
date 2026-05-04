"""Entry for ``python -m mnist`` — re-exports the Typer app."""

from mnist_cli import app

if __name__ == "__main__":
    app()
