"""Make the assignment code importable in the student tests."""

from pathlib import Path
import sys


CODE_DIRECTORY = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE_DIRECTORY))

