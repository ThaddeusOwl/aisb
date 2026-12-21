#!/usr/bin/env python3
"""
Execute the generated `*_solutions.ipynb` notebooks and report which ones break.

This is the notebook counterpart of `test_solutions.py`: each solutions notebook
is run top to bottom in a fresh kernel, with its section folder as the working
directory, exactly as a participant would run it (outside Colab, the setup cell
only sets up paths). The first failing cell and its error are reported.

Files a run creates inside the section folder (datasets, checkpoints, trained
models) are removed afterwards, like `test_solutions.py` does, so finished
answers are not left lying around. Executed notebooks, with their outputs, are
written to --output-dir for inspection; the repository copies stay output-free.

Usage:
    python aisb_utils/test_notebooks.py 1.2-logprobs 3.5-weight-extraction
    python aisb_utils/test_notebooks.py --all --output-dir /tmp/executed
    python aisb_utils/test_notebooks.py --all --skip 2.2-monitoring --skip 2.3-control-protocols

Requires `nbclient`, `nbformat` and `ipykernel` in the running interpreter, plus
the sections' own requirements.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Result:
    notebook: Path
    ok: bool
    seconds: float
    error: str = ""


def find_notebooks(sections: list[str], run_all: bool, skip: set[str]) -> list[Path]:
    if run_all:
        notebooks = sorted(PROJECT_ROOT.glob("*/*_solutions.ipynb"))
    else:
        notebooks = []
        for section in sections:
            path = PROJECT_ROOT / section
            found = [path] if path.is_file() else sorted(path.glob("*_solutions.ipynb"))
            if not found:
                print(f"WARNING: no solutions notebook found for {section}", file=sys.stderr)
            notebooks += found
    return [nb for nb in notebooks if nb.parent.name not in skip]


def snapshot(folder: Path) -> set[Path]:
    return set(folder.rglob("*"))


def remove_new_paths(folder: Path, before: set[Path]) -> None:
    """Delete what the run created, keeping anything that existed before it."""
    # Shallowest first: removing a new directory also removes everything in it.
    for path in sorted(set(folder.rglob("*")) - before, key=lambda p: len(p.parts)):
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def run_notebook(notebook: Path, timeout: int, output_dir: Path | None, keep: bool) -> Result:
    nb = nbformat.read(notebook, as_version=4)
    folder = notebook.parent
    before = snapshot(folder)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(folder)}},
    )
    start = time.time()
    error = ""
    try:
        client.execute()
    except CellExecutionError as e:
        error = str(e)
    except (CellTimeoutError, DeadKernelError) as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        seconds = time.time() - start
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, output_dir / f"{folder.name}__{notebook.name}")
        if not keep:
            remove_new_paths(folder, before)
    return Result(notebook, ok=not error, seconds=seconds, error=error)


def summarize_error(error: str, lines: int = 25) -> str:
    """Keep the end of nbclient's message: the failing code and the exception."""
    text = error.strip().splitlines()
    return "\n".join(text[-lines:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sections", nargs="*", help="Section folders (e.g. 1.2-logprobs) or notebook paths")
    parser.add_argument("--all", action="store_true", help="Run every solutions notebook")
    parser.add_argument("--skip", action="append", default=[], help="Section folder to skip (repeatable)")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-cell timeout in seconds")
    parser.add_argument("--output-dir", type=Path, help="Where to write executed notebooks")
    parser.add_argument("--keep", action="store_true", help="Keep files the runs create (for debugging)")
    args = parser.parse_args()

    notebooks = find_notebooks(args.sections, args.all, set(args.skip))
    if not notebooks:
        parser.error("no notebooks selected")

    results = []
    for notebook in notebooks:
        name = notebook.relative_to(PROJECT_ROOT)
        print(f"=== {name}", flush=True)
        result = run_notebook(notebook, args.timeout, args.output_dir, args.keep)
        status = "PASS" if result.ok else "FAIL"
        print(f"{status} {name} ({result.seconds:.0f}s)", flush=True)
        if not result.ok:
            print(summarize_error(result.error), flush=True)
        results.append(result)

    print("\nSummary:")
    for r in results:
        print(f"  {'PASS' if r.ok else 'FAIL'}  {r.notebook.relative_to(PROJECT_ROOT)}  ({r.seconds:.0f}s)")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
