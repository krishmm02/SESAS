"""Train the utility-scale developability model and write scores.grid_developability.

Requires the pipeline to have produced features.grid_features:

    python scripts/run_pipeline.py
    python scripts/train_developability.py

    python scripts/train_developability.py --metrics-only

--metrics-only evaluates and rewrites models/developability_metrics.json WITHOUT touching
scores.grid_developability. That matters on a shared database: models/ is gitignored except
for the metrics JSON, so a fresh clone can be missing the file while the scores are already
in Postgres, and a full retrain would overwrite a teammate's scores just to recover a
~2 kB file. fit() is deterministic (random_state=0, GroupKFold), so the regenerated metrics
describe the scores that are already there.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import developability  # noqa: E402

if __name__ == "__main__":
    metrics_only = "--metrics-only" in sys.argv[1:]
    print("[developability]" + (" metrics only, not writing scores" if metrics_only else ""))
    start = time.time()
    if metrics_only:
        _, metrics = developability.fit()
        out = ROOT / "models" / "developability_metrics.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")
    else:
        developability.run()
    print(f"  done in {time.time() - start:.0f}s")
