"""Execute the laboratory 4 notebook in place and verify its text."""

import os
import time
from pathlib import Path

import nbformat
from check_lab4_claims import check_claims
from nbclient import NotebookClient

from eqgraph.notebook import (
    KERNEL_NAME,
    NOTEBOOK_PATH,
    NOTEBOOK_TIMEOUT_SECONDS,
)

ROOT = Path(__file__).resolve().parents[1]


def report(cell, cell_index, **kwargs):
    print(f"Completed cell {cell_index}", flush=True)


def main():
    os.environ["JUPYTER_PATH"] = str(ROOT / ".venv/share/jupyter")
    path = ROOT / NOTEBOOK_PATH
    notebook = nbformat.read(path, as_version=4)
    start = time.perf_counter()
    try:
        NotebookClient(
            notebook,
            timeout=NOTEBOOK_TIMEOUT_SECONDS,
            resources={"metadata": {"path": str(ROOT)}},
            kernel_name=KERNEL_NAME,
            on_cell_executed=report,
        ).execute()
    finally:
        # Also after a failure: the notebook then shows the cell that broke
        # and its traceback.
        nbformat.write(notebook, path)
    seconds = time.perf_counter() - start
    print(f"Notebook executed successfully in {seconds:.0f} s")
    check_claims(ROOT)
    print("Statements of the notebook text agree with the results")


if __name__ == "__main__":
    main()
