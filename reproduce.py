#!/usr/bin/env python
"""Reproduce the figures, numbers and simulations of the paper.

    python reproduce.py paper            # figures + numbers + checks from the archived data
    python reproduce.py list             # the simulation experiments and their GPU times
    python reproduce.py simulate cuts    # re-run one experiment (GPU) into output/data
    python reproduce.py all --device cuda # full core and supplementary run (~6–7 GPU hours)

Run ``python reproduce.py --help`` or ``python reproduce.py <command> --help`` for the
options.  The script works without installing the package; ``pip install -e .`` provides
the same interface as the ``cd1noise`` command.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cd1noise.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
