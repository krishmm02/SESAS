"""ROIService contract, with the no-household case front and centre.

Written after a live demo: clicking a commercial block made the whole economics panel read
"Unavailable ... with Yield and ROI services running". Nothing was down. ROIService returned
{"error": "no household bill data"} for any tract with no households, and the dashboard's
catch-all turned that into an outage message.

A tract with no households still has perfectly well-defined economics - only the system SIZE
is unknown, and with no household consumption to cap savings against, payback does not depend
on size at all. So the service answers per kW and says so.

    python scripts/run_services.py socioecon yield roi
    pytest tests/test_roi_contract.py -v
"""

import pytest
import requests

pytestmark = pytest.mark.live

TIMEOUT = 30
RESIDENTIAL = "24510271801"   # Park Heights: 1,080 households, income published
NO_HOUSEHOLDS = "24003740400" # Anne Arundel: 4,241 people, 0 households (institutional)
NO_INCOME = "24510190300"     # 839 households, a bill, but ACS publishes no median income

MONEY = ("system_kw", "annual_kwh", "net_cost", "annual_savings", "simple_payback_years",
         "lifetime_net_savings")


def get(roi_url, geoid, **params):
    r = requests.get(f"{roi_url}/roi/{geoid}", params=params, timeout=TIMEOUT)
    assert r.status_code == 200, f"{geoid} returned {r.status_code}: {r.text[:200]}"
    return r.json()


def test_residential_tract_is_sized_to_the_household(roi_url):
    b = get(roi_url, RESIDENTIAL)
    assert b["sizing"] == "household"
    assert b["households"] > 0
    assert 0 < b["system_kw"] < 30, "a household system, not a solar farm"
    assert b["net_cost_share_of_income"] is not None, "the equity-relevant number must be present"


def test_no_household_tract_still_returns_economics(roi_url):
    """The demo bug. A commercial or institutional tract must not produce an error object;
    every money field has to be there so the panel renders."""
    b = get(roi_url, NO_HOUSEHOLDS)
    assert "error" not in b, "an error object here is what blanked the dashboard panel"
    assert b["sizing"] == "per_kw", "must declare that figures are per kW, not per household"
    assert b["households"] in (0, None)
    for field in MONEY:
        assert b.get(field) is not None, f"{field} missing - the panel renders a blank row"
    assert b["system_kw"] == 1.0, "per-kW basis means a 1 kW reference system"


def test_payback_is_size_independent_without_a_household(roi_url):
    """Why per-kW figures are exact rather than a guess: with no household consumption
    capping savings, payback is identical at any system size. If this ever fails, quoting
    per-kW economics for these tracts stops being honest."""
    one = get(roi_url, NO_HOUSEHOLDS)
    fifty = get(roi_url, NO_HOUSEHOLDS, kw=50)
    assert fifty["sizing"] == "requested"
    assert abs(one["simple_payback_years"] - fifty["simple_payback_years"]) < 0.05
    assert abs(fifty["net_cost"] / one["net_cost"] - 50) < 0.5, "cost must scale linearly"


def test_missing_income_blanks_only_affordability(roi_url):
    """A tract can have households and a bill but no published median income. Cost and
    payback must still be reported; only the income-relative figure goes null."""
    b = get(roi_url, NO_INCOME)
    assert b["sizing"] == "household", "it has a bill, so it can still be sized"
    assert b["households"] > 0
    assert b["net_cost"] > 0 and b["simple_payback_years"] > 0
    assert b["median_household_income"] is None
    assert b["net_cost_share_of_income"] is None


def test_every_maryland_tract_returns_a_renderable_body(roi_url):
    """Swept across a county that contains the institutional tracts, because the demo
    failure was found by clicking, not by testing."""
    rows = requests.get(f"{roi_url}/roi", params={"county": "24003"}, timeout=90).json()
    assert rows, "no rows for Anne Arundel"
    broken = [r for r in rows if "error" in r or r.get("simple_payback_years") is None]
    assert not broken, f"{len(broken)} tract(s) would blank the panel, e.g. {broken[:3]}"
    assert {r["sizing"] for r in rows} <= {"household", "per_kw", "requested"}
