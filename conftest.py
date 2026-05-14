"""Root conftest: add repo root to sys.path so `scripts.*` imports resolve."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))
