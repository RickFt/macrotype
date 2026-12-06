"""Rend macrotype/poc importable par les tests, sans installation."""
import sys
from pathlib import Path

POC = Path(__file__).resolve().parent.parent / "poc"
if str(POC) not in sys.path:
    sys.path.insert(0, str(POC))
