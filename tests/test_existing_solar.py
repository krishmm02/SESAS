"""Panels already on a roof: they cover use first, take roof space, and are reported apart.

The OSM tests run offline against a fake map response, because rooftop solar is so rarely
mapped in Maryland that no live building could be relied on to have any. The ROI tests are
live: python scripts/run_services.py, then pytest tests/test_existing_solar.py -v
"""

import pytest
import requests

from services import geocoding

TIMEOUT = 60
ROI = "http://127.0.0.1:8008"
HOUSE_TRACT = "24510271801"            # Park Heights: household sized at ~4.2 kW
ITE = {"osm_type": "W", "osm_id": 32429358}

# A 20 m square roof with one mapped array inside it and one generator next door.
ROOF = [(-76.70000, 39.25000), (-76.69977, 39.25000), (-76.69977, 39.25018), (-76.70000, 39.25018)]
MAP = {"elements": [
    {"type": "node", "id": 1, "lon": -76.69995, "lat": 39.25005},
    {"type": "node", "id": 2, "lon": -76.69985, "lat": 39.25005},
    {"type": "node", "id": 3, "lon": -76.69985, "lat": 39.25012},
    {"type": "node", "id": 4, "lon": -76.69995, "lat": 39.25012},
    {"type": "way", "id": 10, "nodes": [1, 2, 3, 4, 1],
     "tags": {"power": "generator", "generator:source": "solar",
              "generator:output:electricity": "7.2 kW", "generator:solar:modules": "18"}},
    {"type": "node", "id": 20, "lon": -76.69900, "lat": 39.25005,       # neighbour's roof
     "tags": {"power": "generator", "generator:source": "solar",
              "generator:output:electricity": "5 kW"}},
]}


def test_osm_solar_inside_the_outline_is_found(monkeypatch):
    monkeypatch.setattr(geocoding, "_osm", lambda path: MAP)
    s = geocoding._solar_on(ROOF)
    assert s is not None, "the array inside the roof outline was missed"
    assert s["kw"] == 7.2, "the neighbour's 5 kW must not be counted on this roof"
    assert s["panels"] == 18 and len(s["arrays"]) == 1 and s["source"] == "OpenStreetMap"


def test_no_mapped_solar_means_unknown_not_zero(monkeypatch):
    monkeypatch.setattr(geocoding, "_osm", lambda path: {"elements": []})
    assert geocoding._solar_on(ROOF) is None, "absence in OSM must read as 'not mapped', not 0 kW"


@pytest.mark.parametrize("text,kw", [("5 kW", 5), ("5.2 kWp", 5.2), ("5000 W", 5), ("0.4 MW", 400),
                                     ("yes", None), (None, None)])
def test_output_tag_parsing(text, kw):
    assert geocoding._kw(text) == kw


def get(path, **params):
    r = requests.get(f"{ROI}{path}", params=params, timeout=TIMEOUT)
    assert r.status_code == 200, f"{path} returned {r.status_code}: {r.text[:200]}"
    return r.json()


@pytest.mark.live
def test_existing_panels_shrink_the_household_system(roi_url):
    none, some = get(f"/roi/{HOUSE_TRACT}"), get(f"/roi/{HOUSE_TRACT}", existing_kw=2)
    assert some["existing_kwh"] > 0 and 0 < some["existing_share_of_use"] < 1
    assert some["system_kw"] < none["system_kw"], "existing panels cover part of the bill first"
    assert some["annual_savings"] < none["annual_savings"]


@pytest.mark.live
def test_a_covered_household_gains_nothing_from_more(roi_url):
    b = get(f"/roi/{HOUSE_TRACT}", existing_kw=8)
    assert b["sizing"] == "already_covered"
    assert b["system_kw"] == 0 and b["annual_savings"] == 0 and b["simple_payback_years"] is None


@pytest.mark.live
def test_existing_panels_take_roof_space_on_a_building(roi_url):
    full, part = get("/roi/building", **ITE), get("/roi/building", **ITE, existing_kw=100)
    assert part["existing"]["kw"] == 100 and part["existing"]["source"] == "request"
    assert part["roof_capacity_panels"] == full["panels"]
    assert part["panels"] == full["panels"] - 250, "100 kW of 400 W modules is 250 modules of roof"
    assert get("/roi/building", **ITE, existing_kw=400)["panels"] == 0, "a full roof has no room"
