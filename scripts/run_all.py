"""End-to-end pipeline runner for Tasks 1, 2, 4, and 5 + docs asset sync."""

import argparse
import shutil

from configs.config import DOCS_ASSETS_DIR, FIGURES_DIR, METRICS_DIR
from src.data.inspect_pipeline import run_task1
from src.train.run_task2_cnn import run_task2
from src.train.run_task4_augmentations import run_task4
from src.train.run_task5_baseline import run_task5


def sync_docs_assets() -> None:
    """Copy generated figures and metrics JSONs into docs/assets for GitHub Pages."""
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for fig in FIGURES_DIR.glob("*.png"):
        shutil.copy2(fig, DOCS_ASSETS_DIR / fig.name)
    for metric_file in METRICS_DIR.glob("*.json"):
        shutil.copy2(metric_file, DOCS_ASSETS_DIR / metric_file.name)
    print(f"Synced figures & metrics to {DOCS_ASSETS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Mel-Spectrogram Speech Project")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    run_task1(download=not args.skip_download)
    run_task2(epochs=args.epochs)
    run_task4(epochs=args.epochs)
    run_task5(epochs=args.epochs)
    sync_docs_assets()


if __name__ == "__main__":
    main()
