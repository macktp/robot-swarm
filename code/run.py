#!/usr/bin/env python3
"""Run the solver from anywhere: python run.py data/BIG_ORDER.txt --out moves.txt

Equivalent to `python -m warehouse ...` from this directory, but also works when the file
is run directly (from another directory, or by an IDE's "run file").
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from warehouse.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
