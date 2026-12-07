"""Train the two-stage equity gap model and write scores.tract_equity.

Requires the pipeline to have produced features.tract_features:

    python scripts/run_pipeline.py
    python scripts/train_equity.py

    python scripts/train_equity.py --metrics-only

--metrics-only evaluates and rewrites models/equity_metrics.json WITHOUT touching
scores.tract_equity - see the same flag on train_developability.py for why that distinction
exists on a shared database.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import equity_gap  # noqa: E402

if __name__ == "__main__":
    metrics_only = "--metrics-only" in sys.argv[1:]
    print("[equity_gap]" + (" metrics only, not writing scores" if metrics_only else ""))
    start = time.time()
    if metrics_only:
        _, metrics = equity_gap.fit()
        out = ROOT / "models" / "equity_metrics.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")
    else:
        equity_gap.run()
    print(f"  done in {time.time() - start:.0f}s")
