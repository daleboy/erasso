"""Project-local paths for downloaded model weights and bundled assets."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MODELS_DIR = PACKAGE_DIR.parent / "models"
HUGGINGFACE_CACHE_DIR = MODELS_DIR / "huggingface"
LAMA_CHECKPOINT_PATH = MODELS_DIR / "big-lama.pt"
