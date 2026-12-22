"""Turn the percent-format sources in notebook_sources/ into .ipynb files and (optionally) execute them.

Source format:   "# %% [markdown]" starts a text cell (lines prefixed with "# "),
                 "# %%" starts a code cell.

Run:  python build_notebooks.py --output-dir notebooks --execute
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CELL_MARK = re.compile(r"^# %%(?P<md> \[markdown\])?\s*$")


def parse_source(text: str):
    """Split a percent-format file into (is_markdown, text) cells."""
    cells, current, is_md = [], [], False
    for line in text.splitlines():
        match = CELL_MARK.match(line)
        if match:
            if current:
                cells.append((is_md, current))
            current, is_md = [], bool(match.group("md"))
        else:
            current.append(line)
    if current:
        cells.append((is_md, current))

    out = []
    for is_md, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if is_md:
            lines = [re.sub(r"^# ?", "", ln) for ln in lines]
        if lines:
            out.append((is_md, "\n".join(lines)))
    return out


def execute_in_process(notebook, cwd: Path) -> None:
    """Run the code cells with IPython inside this process and store their outputs in the notebook.

    Why not a Jupyter kernel? With pyzmq 25 on Windows the kernel loads an old C++ runtime (msvcp140.dll) first,
    and LightGBM then crashes with an access violation. Running without a kernel avoids that. To run the
    notebooks in Jupyter itself, install pyzmq 26 or newer (see requirements.txt).
    """
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from nbformat.v4 import new_output

    os.chdir(cwd)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"   # figures become notebook outputs
    InteractiveShell.clear_instance()                          # fresh namespace for every notebook
    shell = InteractiveShell.instance()
    shell.enable_gui = lambda gui=None: None                   # a plain shell has no GUI event loop
    shell.run_line_magic("matplotlib", "inline")
    shell.displayhook.write_output_prompt = lambda: None      # we store results as outputs, not printed text
    shell.displayhook.write_format_data = lambda *a, **k: None
    shell.displayhook.finish_displayhook = lambda: None

    count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        outputs = []
        if captured.stdout:
            outputs.append(new_output("stream", name="stdout", text=captured.stdout))
        if captured.stderr:
            outputs.append(new_output("stream", name="stderr", text=captured.stderr))
        for item in captured.outputs:
            outputs.append(new_output("display_data", data=item.data, metadata=item.metadata))
        if result.result is not None:
            data, metadata = shell.display_formatter.format(result.result)
            outputs.append(new_output("execute_result", data=data, metadata=metadata, execution_count=count))
        cell.outputs, cell.execution_count = outputs, count
        if not result.success:
            error = result.error_in_exec or result.error_before_exec
            raise RuntimeError(f"cell {index} failed: {error!r}\n--- cell source ---\n{cell.source[:500]}")


def build(src: Path, out_dir: Path, execute: bool, cwd: Path) -> None:
    notebook = new_notebook()
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    for is_md, text in parse_source(src.read_text(encoding="utf-8")):
        notebook.cells.append(new_markdown_cell(text) if is_md else new_code_cell(text))
    if execute:
        print(f"Executing {src.name} ...", flush=True)
        execute_in_process(notebook, cwd)
    target = out_dir / (src.stem + ".ipynb")
    nbformat.write(notebook, target)
    print(f"Wrote {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="notebook_sources")
    parser.add_argument("--output-dir", default="notebooks")
    parser.add_argument("--run-dir", default="notebooks", help="folder the notebooks run in")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", default="", help="substring of a source file name")
    args = parser.parse_args()
    out_dir = Path(args.output_dir).resolve()          # resolve first: executing changes the working directory
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir).resolve()
    sources = [s for s in sorted(Path(args.sources).resolve().glob("*.py")) if args.only in s.name]
    if args.execute and len(sources) > 1:
        # One fresh Python process per notebook: matplotlib's inline hook and imported modules must not leak across notebooks.
        for src in sources:
            subprocess.run([sys.executable, "-Xfrozen_modules=off", __file__, "--sources", args.sources,
                            "--output-dir", str(out_dir), "--run-dir", str(run_dir), "--execute", "--only", src.name], check=True)
        return
    for src in sources:
        build(src, out_dir, args.execute, run_dir)


if __name__ == "__main__":
    main()
