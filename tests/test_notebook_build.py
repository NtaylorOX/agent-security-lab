import json
import subprocess
import sys
from pathlib import Path

from scripts.build_kaggle_notebook import MODULES, NOTEBOOK, build

REPO = Path(__file__).resolve().parent.parent


def test_notebook_carries_every_module_and_parses() -> None:
    nb = build()
    assert nb["nbformat"] == 4
    code = "\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
        if c["cell_type"] == "code"
    )
    for name in MODULES:
        assert f"%%writefile /kaggle/working/src/agentsec/{name}" in code
    # The notebook drives the grid itself, so these have to be present by name.
    for symbol in ("run_grid", "aggregate", "format_table", "write_jsonl", "HFChatModel"):
        assert symbol in code


def test_committed_notebook_is_up_to_date() -> None:
    """Fails when src/agentsec changed and `make notebook` was not re-run."""
    assert NOTEBOOK.exists(), "run scripts/build_kaggle_notebook.py"
    on_disk = json.loads(NOTEBOOK.read_text())
    assert on_disk == build(), "notebook is stale: run `make notebook`"


def test_generator_runs_as_a_script() -> None:
    out = subprocess.run(
        [sys.executable, "scripts/build_kaggle_notebook.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "wrote" in out.stdout
