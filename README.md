# SOLID vs Non-SOLID — MNIST CLI

> Stesso problema, due strutture. Confronta i due file affiancati.

Both `mnist_cli.py` and `mnist_naive.py` train a CNN on MNIST and classify a PNG/JPEG digit. They share the same surface (`train`, `predict`, `--fast`, `--epochs`, `--batch-size`, `--lr`, `--device`, `--top-k`) and produce identical predictions on every file in `data/test/` after a seeded 1-epoch CPU train. What differs is the structure.

## Repository layout

```
solid-example/
├── README.md                          # this file
├── script.md                          # Italian video monologue
├── requirements.txt                   # shared deps
├── pyproject.toml                     # PEP 621; mnist-solid console script
├── mnist_cli.py                       # SOLID composition root + Typer entry
├── mnist_naive.py                     # Non-SOLID God class
├── mnist/                             # SOLID package — one folder per role
│   ├── __init__.py
│   ├── __main__.py                    # `python -m mnist` shim
│   ├── domain/                        # value objects, errors, 8 protocols
│   ├── data/                          # MNISTDatasetProvider
│   ├── architectures/                 # SimpleCNN
│   ├── preprocessing/                 # transforms + Pipeline composite
│   ├── sources/                       # FileImageSource
│   ├── persistence/                   # TorchModelPersistence (factory-injected)
│   ├── training/                      # SgdTrainer + AccuracyEvaluator
│   ├── inference/                     # TorchPredictor
│   └── reporting/                     # RichReporter (only Rich importer)
├── data/test/                         # 30 curated PNGs for parity testing
└── scripts/check_layering.sh          # cheap grep-based layering enforcer
```

The asymmetry is the demo. SOLID code earns the right to be split. Non-SOLID code collapses into one file because nothing inside has a separable identity.

## SOLID side ↔ violation side

| Principle | SOLID (where it lives) | Non-SOLID (line refs in `mnist_naive.py`) |
|-----------|------------------------|--------------------------------------------|
| **SRP** | One class per role across `mnist/data/`, `mnist/architectures/`, `mnist/preprocessing/`, `mnist/sources/`, `mnist/persistence/`, `mnist/training/`, `mnist/inference/`, `mnist/reporting/` | `class MnistApp(MnistTool)` at L93 spans to L378 — dataset, model, training, evaluation, image loading, preprocessing, inference, rendering, and persistence in one class |
| **OCP** | `Callable[[], nn.Module]` factory injected into `TorchModelPersistence` (`mnist/persistence/torch_persistence.py`); new architecture = new file under `mnist/architectures/`, no edit to existing classes. New format = new `XxxImageSource` next to `mnist/sources/file_image_source.py` | `_build_model(arch)` if/elif at L123–L147; `load_image(path)` if/elif at L234–L246. Adding an arch or a format means editing `MnistApp` directly |
| **LSP** | `Pipeline` IS an `ImageTransform` (`mnist/preprocessing/pipeline.py`); `_RichProgressHandle` IS a `ProgressHandle` (`mnist/reporting/rich_reporter.py`). Substitution is safe | `class FastMnistApp(MnistApp)` at L381 overrides `train` at L389 to return the sentinel string `"skipped"` when `epochs > 3`; downstream rendering at L438 expects a metrics dict and crashes |
| **ISP** | Eight small protocols (1–3 methods each) in `mnist/domain/protocols.py` — `Trainer`, `Predictor`, `ImageSource`, `Reporter`, etc. `predict` only depends on the four it needs | `class MnistTool(ABC)` at L61 declares 11 `@abstractmethod`s; `MnistApp(MnistTool)` must implement all of them. The `predict` CLI at L443 still constructs a full `MnistApp` (training transforms, dataset config) for inference |
| **DIP** | `mnist_cli.py` is the only place that imports concretes; `mnist/training/trainer.py` and `mnist/inference/predictor.py` depend solely on `mnist/domain/protocols.py`. Adapters are injected by constructor | `_DATA_ROOT = "./data"` hardcoded at L96; `Console()` instantiated inline at L322, L350, L362, L440, L465; `torch.save` at L312, `torch.load` at L315; the CLI bodies reach into instance methods directly (`instance.render_metrics(metrics)` at L438; `instance.preprocess(raw)`, `instance.predict(...)`, `instance.render_prediction(...)` at L475–L477) |

## Run

```bash
# SOLID side
python mnist_cli.py train --epochs 1
python mnist_cli.py predict data/test/digit_7_native.png
python -m mnist train                                       # equivalent

# Non-SOLID side
python mnist_naive.py train --epochs 1
python mnist_naive.py predict data/test/digit_7_native.png

# LSP crash demo — same flag, broken contract
python mnist_naive.py train --fast --epochs 5
# → TypeError: string indices must be integers, not 'str'
#   (raised at render_metrics; FastMnistApp returned "skipped" instead of a dict)

# Layering enforcement (SOLID side)
bash scripts/check_layering.sh
# → "Layering OK."
```

## Behavioural parity smoke (CPU-pinned, seeded)

```bash
python mnist_cli.py    train --epochs 1 --batch-size 256 --device cpu
python mnist_naive.py  train --epochs 1 --batch-size 256 --device cpu
for f in data/test/*.png; do
  s=$(python mnist_cli.py    predict "$f" --device cpu --top-k 1 | grep 'Predicted digit')
  n=$(python mnist_naive.py  predict "$f" --device cpu --top-k 1 | grep 'Predicted digit')
  [ "$s" = "$n" ] || { echo "DIVERGE on $f"; exit 1; }
done
```

Latest run on this repo: 30/30 PNGs match. Both training runs reach test loss 0.0554 / accuracy 98.07% — bit-for-bit identical because every CLI command starts with `torch.manual_seed(0)` and `torch.use_deterministic_algorithms(True, warn_only=True)`. CPU is required for parity; MPS/CUDA introduce nondeterministic kernels that survive seeding.

## Why the asymmetry matters

Stesso output, codice diverso. È tutto qui il punto.
