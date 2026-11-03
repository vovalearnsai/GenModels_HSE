"""Execute notebook cells in place and save outputs into the .ipynb.

Usage: uv run python tools/run_cells.py NOTEBOOK --until CELL_ID [--from CELL_ID] [--skip ID ...]
Cells run in one kernel from the notebook's folder; outputs are written after every cell,
so a long run can be watched by reopening the notebook. Stops at the first error.
"""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--until", required=True, help="id of the last cell to run (inclusive)")
    parser.add_argument("--from", dest="start", help="id of the first cell to run (default: first cell)")
    parser.add_argument("--skip", nargs="*", default=[], help="cell ids to skip")
    parser.add_argument("--timeout", type=int, default=3600, help="per-cell timeout, seconds")
    args = parser.parse_args()

    nb = nbformat.read(args.notebook, as_version=4)
    ids = [c.metadata.get("id") or c.get("id") for c in nb.cells]
    for name in [args.until, args.start, *args.skip]:
        if name and name not in ids:
            raise SystemExit(f"cell id not found: {name}")
    first = ids.index(args.start) if args.start else 0
    last = ids.index(args.until)

    client = NotebookClient(
        nb, timeout=args.timeout, kernel_name="python3",
        resources={"metadata": {"path": str(args.notebook.parent.resolve())}},
    )
    with client.setup_kernel():
        for i in range(first, last + 1):
            cell = nb.cells[i]
            if cell.cell_type != "code" or ids[i] in args.skip:
                continue
            print(f"[{i}] {ids[i]}: {cell.source.splitlines()[0][:70] if cell.source else ''}", flush=True)
            try:
                client.execute_cell(cell, i)
            except Exception as e:  # включая таймаут ячейки: выводы сохраняем в любом случае
                nbformat.write(nb, args.notebook)
                print(str(e)[-3000:], flush=True)
                raise SystemExit(1)
            nbformat.write(nb, args.notebook)
    print("done", flush=True)


if __name__ == "__main__":
    main()
