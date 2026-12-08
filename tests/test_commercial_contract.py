"""Commercial buildings and unscored tracts: priced as what they are, never as a household.

Found by searching "Information Technology/Engineering, Hilltop Circle" (UMBC). Its tract has
3,516 residents but 17 households - the rest live in dorms - so it is unscored, and ROIService
sized a 3.9 kW house system to those 17 households' bill, at the residential rate, for a
3,800 m2 four-storey engineering building.

    python scripts/run_services.py
    pytest tests/test_commercial_contract.py -v
"""

import pytest
import requests

pytestmark = pytest.mark.live

TIMEOUT = 60
ROI = "http://127.0.0.1:8008"
EQUITY = "http://127.0.0.1:8005"
UMBC_TRACT = "24005492500"   # 17 households, unscored
ITE = {"osm_type": "W", "osm_id": 32429358}  # building=university, 4 levels, flat roof
RESIDENTIAL = "24510271801"  # Park Heights, 1,080 households


def get(url, **params):
    r = requests.get(url, params=params, timeout=TIMEOUT)
    assert r.status_code == 200, f"{url} returned {r.status_code}: {r.text[:200]}"
    return r.json()


def test_campus_tract_is_not_sized_to_a_handful_of_households(roi_url):
    """The bug: 17 households drew a household-sized system at the residential rate."""
    b = get(f"{ROI}/roi/{UMBC_TRACT}")
    assert b["sector"] == "commercial", "a tract under 50 households is campus/base/business land"
    assert b["sizing"] == "per_kw", "no household bill may size this tract's system"
    assert b["assumptions"]["price_per_kwh"] < 0.2, "must use the commercial rate, not residential"
    assert b["net_cost_share_of_income"] is None and b["bill_offset_share"] is None, \
        "household-relative figures mean nothing for a campus"


def test_residential_tract_is_unchanged(roi_url):
    b = get(f"{ROI}/roi/{RESIDENTIAL}")
    assert b["sector"] == "residential" and b["sizing"] == "household"
    assert b["assumptions"] == {"price_per_kwh": 0.2177, "cost_per_w": 2.59, "tax_credit": 0.0}


def test_building_is_sized_to_its_own_roof(roi_url):
    b = get(f"{ROI}/roi/building", **ITE)
    assert b["sector"] == "commercial" and b["sizing"] == "roof"
    assert b["mount"] == "flat", "OSM tags ITE roof:shape=flat"
    assert b["floors"] == 4 and b["floors_source"] == "OpenStreetMap"
    assert b["cbecs_activity"] == "education"
    assert b["system_kw"] > 100, f"{b['system_kw']} kW is a house system on a 3,800 m2 roof"
    assert 0 < b["solar_share_of_use"] <= 1
    assert b["simple_payback_years"] < b["simple_payback_years_no_credit"], \
        "the 48E credit must shorten payback"


def test_savings_are_capped_at_the_buildings_use(roi_url):
    """Exported power is counted at zero, as for households: a one-storey warehouse-style
    estimate must never value more kWh than the building consumes."""
    b = get(f"{ROI}/roi/building", **ITE, levels=1)
    valued = b["annual_savings"] / b["assumptions"]["price_per_kwh"]
    assert valued <= b["building_use_kwh"] + 1


def test_address_node_finds_the_building_it_sits_in():
    """4848 Carmella Dr: OSM maps the address as a bare node inside an unlinked building
    outline, so the dashboard said "no footprint" and offered no rooftop planner."""
    r = requests.get("http://127.0.0.1:8007/geocode/building",
                     params={"osm_type": "N", "osm_id": 3033313795}, timeout=TIMEOUT)
    if r.status_code == 503:
        pytest.skip("OpenStreetMap API unreachable")
    assert r.status_code == 200, "the address node sits inside building way 90824075"
    assert r.json()["properties"]["osm_id"] == 90824075


def test_unscored_tract_gets_neighbourhood_context_not_a_score():
    r = requests.get(f"{EQUITY}/equity/{UMBC_TRACT}/neighbours", timeout=TIMEOUT)
    if r.status_code == 404 and "not found" not in r.text:
        pytest.skip("EquityGapService not running this build")
    b = r.json()
    assert b["neighbours"], "UMBC borders six scored tracts"
    assert UMBC_TRACT not in {n["geoid"] for n in b["neighbours"]}
    assert all(n["gap"] is not None for n in b["neighbours"]), "only scored tracts are context"
    assert b["median_tier"] in ("LOW", "MEDIUM", "HIGH")
    own = get(f"{EQUITY}/equity/{UMBC_TRACT}")
    assert own["gap"] is None, "the tract's own score must stay null - context is not imputation"
