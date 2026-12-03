"""Build the laboratory 4 collection.

    .venv/bin/python scripts/build_lab4_collection.py [--workers N]

Writes results/lab4/collection.npz: one row per sample (synthetic samples
of the eleven equations, samples of the laboratory 1 projects and the
sample outside the library). A collection that is already built with the
current settings, code and data list is kept; --rebuild forces a new
build. The lab samples read data/lab4/raw (see data/lab4/manifest.json).
"""

import argparse
import time
from pathlib import Path

import numpy as np

from eqgraph.collection import PARTS, build
from eqgraph.config import DEFAULT_CONFIG
from eqgraph.results import is_current, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if is_current(ROOT, DEFAULT_CONFIG) and not args.rebuild:
        print("results/lab4/collection.npz is up to date; use --rebuild")
        return
    start = time.perf_counter()
    arrays = build(DEFAULT_CONFIG, args.workers)
    wall_seconds = time.perf_counter() - start
    print(f"saved {save(ROOT, arrays, DEFAULT_CONFIG)}")
    parts = {
        name: int(np.sum(arrays["part"] == index))
        for index, name in enumerate(PARTS)
    }
    print(f"{len(arrays['part'])} samples, parts {parts}")
    print(f"wall time {wall_seconds:.0f} s")


if __name__ == "__main__":
    main()
