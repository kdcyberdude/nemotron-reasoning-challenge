"""Add repo root to sys.path so `bit_manipulation_plan.*` imports resolve under pytest."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
