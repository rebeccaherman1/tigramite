"""Puts the repository root (for the patched tigramite) and dev/ (for gridded_dataframe,
partial_out_lowrank, ...) first on sys.path. Every test imports this first."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(HERE)
REPO = os.path.dirname(DEV)
for p in (DEV, REPO):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
