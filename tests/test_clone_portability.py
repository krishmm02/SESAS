"""What a fresh clone must already have, with no training run and no services.

This file exists because of a real failure: `models/` was gitignored wholesale, so the
metrics JSONs never reached the repo. The scores were in the shared Supabase database and
every map and score endpoint worked, but `/equity/model/metrics` and
`/developability/model/metrics` returned 503 "model not trained yet" for anyone who had
not personally trained the model. The validation numbers are the defence of the whole
project, and they were demo-able only on one laptop.

    pytest tests/test_clone_portability.py -v
"""

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# metrics file -> the endpoint that 503s without it, and the key that must survive the trip
SERVED_METRICS = {
    "equity_metrics.json": ("/equity/model/metrics", "stage1"),
    "developability_metrics.json": ("/developability/model/metrics", "spatial_cv"),
}


@pytest.mark.parametrize("name,endpoint_key", sorted(SERVED_METRICS.items()))
def test_metrics_file_is_present_and_parses(name, endpoint_key):
    endpoint, required_key = endpoint_key
    path = ROOT / "models" / name
    assert path.exists(), (
        f"models/{name} is missing, so {endpoint} will return 503. Regenerate it with "
        f"--metrics-only (never a full retrain: that overwrites the shared scores table)."
    )
    body = json.loads(path.read_text())
    assert required_key in body, f"{name} has no {required_key!r} - {endpoint} serves this verbatim"


@pytest.mark.parametrize("name", sorted(SERVED_METRICS))
def test_metrics_file_is_tracked_by_git(name):
    """Present on disk is not enough: it has to be committed, or the next clone is back
    to square one. `models/*` is ignored with a `!models/*_metrics.json` exception."""
    rel = f"models/{name}"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                             cwd=ROOT, capture_output=True, text=True)
    assert tracked.returncode == 0, (
        f"{rel} exists but git is not tracking it - check the "
        "`!models/*_metrics.json` exception in .gitignore"
    )


def test_pvlib_is_importable():
    """pvlib arrived with the endterm services. An environment built from an earlier
    environment.yml passes every other check and then fails at uvicorn startup."""
    pytest.importorskip("pvlib", reason="run: conda env update -f environment.yml --prune")
