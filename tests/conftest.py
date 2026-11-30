"""Make the package importable when the tests run from a fresh checkout (no installation)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
