"""Shared test setup.

Adds ``src/`` to ``sys.path`` only when the package is not importable, so a
fresh clone can run the suite before ``pip install -e .``.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import bmcpore  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

CONFIGS = ROOT / "configs"
