"""EquityGapService: how much rooftop solar a tract should have versus what it has.

    uvicorn services.equity:app --port 8005

Serves scores.tract_equity, written by `python scripts/train_equity.py`.

gap = expected_adoption - actual_adoption, in residential systems per 1,000 households.
A positive gap means the tract has the sunlight and housing stock to support more solar
than it has. Both components are returned alongside the gap on purpose: a consumer that
sees only the difference cannot tell strong untapped potential from a poor expectation.
"""

import json

from fastapi import FastAPI, HTTPException, Path, Query

from pipeline.config import ROOT
from services.common import COUNTY, GEOID, ping, query, tract_row, tract_rows

app = FastAPI(title="EquityGapService")

METRICS_PATH = ROOT / "models" / "equity_metrics.json"
TABLE = "tract_equity"


@app.get("/health")
def health() -> dict:
    return ping()


@app.get("/equity/model/metrics")
def get_metrics() -> dict:
    """Spatial-CV scores, the ridge baseline comparison, and mean |SHAP| per barrier."""
    if not METRICS_PATH.exists():
        raise HTTPException(503, "model not trained yet - run scripts/train_equity.py")
    return json.loads(METRICS_PATH.read_text())


@app.get("/equity/summary")
def get_summary(county: str | None = Query(None, pattern=COUNTY)) -> dict:
    """Tier counts and the worst tracts - what the dashboard header needs."""
    where = " WHERE geoid LIKE :prefix" if county else ""
    params = {"prefix": county + "%"} if county else {}
    tiers = query(
        f'SELECT priority_tier, COUNT(*) AS n FROM scores."{TABLE}"{where} GROUP BY priority_tier', params
    )
    worst = query(
        f'SELECT geoid, gap, expected_adoption, actual_adoption, primary_barrier '
        f'FROM scores."{TABLE}"{where} ORDER BY gap DESC NULLS LAST LIMIT 10',
        params,
    )
    # A null tier means the tract had too few households for a reliable adoption rate.
    # Keyed separately rather than letting NULL stringify into a "None" key.
    counts = {r["priority_tier"]: r["n"] for r in tiers if r["priority_tier"]}
    return {
        "county": county,
        "tier_counts": counts,
        "unscored": sum(r["n"] for r in tiers if not r["priority_tier"]),
        "highest_gap": worst,
    }


@app.get("/equity")
def list_equity(county: str | None = Query(None, pattern=COUNTY, description="e.g. 24510")) -> list[dict]:
    return tract_rows(TABLE, county, schema="scores")


@app.get("/equity/{geoid}")
def get_equity(geoid: str = Path(pattern=GEOID, description="e.g. 24510070100")) -> dict:
    return tract_row(TABLE, geoid, schema="scores")


NEIGHBOURS_SQL = f"""
SELECT e.geoid, e.gap, e.gap_percentile, e.priority_tier, e.barrier_1, e.expected_adoption,
       e.actual_adoption
FROM raw.tracts me
JOIN raw.tracts t ON t.geoid <> me.geoid AND ST_Intersects(t.geometry, ST_Buffer(me.geometry, 1))
JOIN scores."{TABLE}" e ON e.geoid = t.geoid
WHERE me.geoid = :g AND e.gap IS NOT NULL
ORDER BY e.gap DESC
"""


@app.get("/equity/{geoid}/neighbours")
def get_neighbours(geoid: str = Path(pattern=GEOID, description="e.g. 24005492500")) -> dict:
    """The scored tracts bordering this one: context for a tract that cannot be scored.

    Never a score for the tract itself. A campus or base with 17 households has no
    meaningful adoption rate, and imputing one would be exactly the noise the 50-household
    threshold exists to keep out. What a planner can use is the community around it.
    The tier of the median is read off the same percentile cut-points as the model's tiers.
    """
    tract_row(TABLE, geoid, schema="scores")  # 404 for an unknown tract
    rows = query(NEIGHBOURS_SQL, {"g": geoid})
    if not rows:
        return {"geoid": geoid, "neighbours": [], "median_gap": None,
                "median_gap_percentile": None, "median_tier": None, "tier_counts": {}}
    gaps = sorted(r["gap"] for r in rows)
    pcts = sorted(r["gap_percentile"] for r in rows)
    mid = len(rows) // 2
    median = gaps[mid] if len(rows) % 2 else (gaps[mid - 1] + gaps[mid]) / 2
    pct = pcts[mid] if len(rows) % 2 else (pcts[mid - 1] + pcts[mid]) / 2
    counts = {}
    for r in rows:
        counts[r["priority_tier"]] = counts.get(r["priority_tier"], 0) + 1
    return {
        "geoid": geoid, "neighbours": rows,
        "median_gap": round(median, 3), "median_gap_percentile": round(pct, 4),
        "median_tier": "HIGH" if pct > 0.75 else "MEDIUM" if pct > 0.5 else "LOW",
        "tier_counts": counts,
    }
