"""ROIService: cost, savings and payback - per census tract, and for a panel-planner layout.

    uvicorn services.roi:app --port 8008

Composes services over REST rather than reading PostGIS. Per tract: annual kWh from
YieldService (8010) and the tract's average household electricity bill from
SocioEconService (8003, NREL LEAD). Per layout (/roi/layout): the layout's kWh from
SolarSiteService (8011). Every default below can be overridden per request.

Without ?kw=, the system is sized to cover the tract's average household use
(bill / price), the way installers size residential systems. Savings are capped at that
use: output beyond it earns well below retail under Maryland net metering, so it is
counted as zero.

Defaults, checked 2026-10:
- price_per_kwh  0.2177  EIA Maryland residential average, May 2026
- cost_per_w     2.59    EnergySage Maryland installed price, Aug 2026, before incentives
- tax_credit     0.0     the 30% federal homeowner credit (IRC 25D) ended 2025-12-31
Conservative by design: no rate escalation, financing or Maryland SRECs. LEAD bills are
2022 dollars, so household use is understated now that prices have risen.

Commercial view (/roi/building, and tracts with fewer than 50 households). A campus, office
or warehouse is not a household: it buys power at the commercial rate, pays commercial
install prices, can still claim the federal business credit, and its system is bounded by
its roof, not by a household bill. Defaults, checked 2026-12:
- price_per_kwh  0.1711  EIA Electric Power Monthly Table 5.6.B, Maryland commercial,
                         year to date through Sep 2026 (preliminary)
- cost_per_w     2.59 / 2.30 / 2.10 / 1.90 for <100 kW / <500 kW / <1 MW / larger:
                 LBNL Tracking the Sun non-residential medians (about $2.3/W at 300 kW,
                 $1.9/W above 1 MW), as reported secondhand - verify against the report
- tax_credit     0.30    IRC 48E business credit; for projects starting construction after
                         2026-07-04 it requires service by 2027-12-31, so payback is also
                         reported without it
- consumption    CBECS 2018 Table C14 mean kWh per square foot, by principal activity
The average commercial rate folds in demand charges that rooftop solar barely reduces, so
savings valued at it are an upper bound for buildings on demand tariffs.
"""

import math
import os

import requests
from fastapi import FastAPI, HTTPException, Path, Query
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

from pipeline.config import CRS
from services.common import COUNTY, GEOID

app = FastAPI(title="ROIService")

# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and stalls ~2 s per call.
YIELD_URL = os.getenv("YIELD_SERVICE_URL", "http://127.0.0.1:8010")
SOCIOECON_URL = os.getenv("SOCIOECON_SERVICE_URL", "http://127.0.0.1:8003")
SITE_URL = os.getenv("SITE_SERVICE_URL", "http://127.0.0.1:8011")
GEOCODE_URL = os.getenv("GEOCODE_SERVICE_URL", "http://127.0.0.1:8007")
TIMEOUT = 20
LIFETIME_YEARS = 25
DEGRADATION = 0.005  # output lost per year
PER_KW = 1.0  # basis when there is no household to size a system against

RESIDENTIAL = {"price": 0.2177, "cost": 2.59, "credit": 0.0}
COMMERCIAL = {"price": 0.1711, "credit": 0.30}
# The equity model's own threshold: under 50 households the residents are mostly in group
# quarters (dorms, barracks, prisons), and the "average household bill" describes a handful
# of homes, not the tract. UMBC's tract has 17, which sized a 3.9 kW house system for it.
MIN_HOUSEHOLDS = 50


def commercial_cost_per_w(kw: float) -> float:
    """Installed $/W falls with system size; see the module docstring for the source."""
    return 2.59 if kw < 100 else 2.30 if kw < 500 else 2.10 if kw < 1000 else 1.90


# CBECS 2018 Table C14, mean electricity intensity (kWh per square foot) by principal
# building activity, keyed by the OpenStreetMap building tag that best matches it.
CBECS_KWH_FT2 = {"education": 9.4, "office": 13.6, "retail": 13.7, "mall": 19.6,
                 "warehouse": 5.8, "food_sales": 53.3, "food_service": 43.8,
                 "inpatient": 28.8, "outpatient": 17.4, "lodging": 14.4,
                 "public_assembly": 12.1, "public_order": 13.9, "religious": 4.9,
                 "service": 7.2, "all": 12.6}
OSM_TO_CBECS = {
    "university": "education", "school": "education", "college": "education",
    "kindergarten": "education", "office": "office", "commercial": "office",
    "government": "office", "civic": "office", "retail": "retail", "kiosk": "retail",
    "supermarket": "food_sales", "warehouse": "warehouse", "industrial": "warehouse",
    "storage_tank": "warehouse", "hangar": "warehouse", "hospital": "inpatient",
    "clinic": "outpatient", "hotel": "lodging", "dormitory": "lodging",
    "church": "religious", "mosque": "religious", "synagogue": "religious",
    "temple": "religious", "chapel": "religious", "religious": "religious",
    "sports_hall": "public_assembly", "stadium": "public_assembly",
    "public": "public_assembly", "fire_station": "public_order",
    "police": "public_order", "service": "service", "garage": "service",
    "parking": "service", "barn": "service", "farm_auxiliary": "service",
}
RESIDENTIAL_TAGS = {"house", "residential", "apartments", "detached", "semidetached_house",
                    "terrace", "bungalow", "cabin", "farm", "houseboat", "static_caravan"}
PITCHED = {"gabled", "hipped", "pyramidal", "gambrel", "mansard", "half-hipped", "saltbox",
           "skillion", "round", "dome", "onion", "cone"}
FT2_PER_M2 = 10.7639
TO_STATE_PLANE = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform


def fetch(base: str, path: str, params: dict | None = None):
    try:
        r = requests.get(f"{base}{path}", params=params, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        raise HTTPException(e.response.status_code, e.response.json().get("detail", str(e))) from e
    except requests.RequestException as e:
        raise HTTPException(503, f"upstream unavailable at {base}: {e}") from e


def roi(y: dict, s: dict | None, kw: float | None, cost_per_w: float | None,
        price: float | None, credit: float | None, existing_kw: float | None = None) -> dict:
    """y is a 1 kW YieldService row, s a SocioEconService row (None if the tract has none).
    A price, cost or credit left as None takes the sector default.

    existing_kw: panels already on the roof. They make power first, so a new system is
    sized to the use they leave uncovered and its savings are capped there - a house whose
    bill solar already covers gains nothing from more panels, and says so."""
    bill = (s or {}).get("avg_electricity_cost")
    income = (s or {}).get("median_household_income")
    households = (s or {}).get("households")
    # Too few households to stand for the tract: what is there is campus, base or business
    # land, so it is priced as commercial and no household bill is used to size it.
    sector = "residential" if bill and (households or 0) >= MIN_HOUSEHOLDS else "commercial"
    d = RESIDENTIAL if sector == "residential" else COMMERCIAL
    price = d["price"] if price is None else price
    credit = d["credit"] if credit is None else credit
    if cost_per_w is None:
        cost_per_w = RESIDENTIAL["cost"] if sector == "residential" else commercial_cost_per_w(kw or PER_KW)
    use_kwh = bill / price if bill and sector == "residential" else None
    sy = y["specific_yield_kwh_kw"]
    existing_kwh = (existing_kw or 0) * sy
    # What the household still buys from the grid once the existing panels have run.
    left_kwh = max(0.0, use_kwh - existing_kwh) if use_kwh else None

    if kw is not None:
        sizing = "requested"
    elif use_kwh and existing_kw and not left_kwh:
        kw, sizing = 0.0, "already_covered"
    elif use_kwh:
        kw = round(left_kwh / sy, 1)
        sizing = "household"
    else:
        # No household to size against: commercial and industrial tracts, campuses, bases,
        # airports, open water. This used to return {"error": ...}, which the dashboard
        # rendered as "Unavailable" next to advice to check the services - alarming, and
        # wrong, because nothing was down. The economics are perfectly well defined here;
        # only the SIZE is unknown. With no household consumption to cap savings against,
        # payback and the lifetime multiple are independent of system size, so per-kW
        # figures are exact rather than a guess. Use the panel planner to size a real roof.
        kw = PER_KW
        sizing = "per_kw"

    kwh = sy * kw
    gross = kw * 1000 * cost_per_w
    net = gross * (1 - credit)
    savings = min(kwh, kwh if left_kwh is None else left_kwh) * price
    lifetime = sum(savings * (1 - DEGRADATION) ** t for t in range(LIFETIME_YEARS))
    return {
        "geoid": y["geoid"],
        # "household": sized to this tract's own average bill (what existing panels leave of
        # it). "per_kw": no household data, so every figure below is per kW installed.
        # "requested": caller passed ?kw=. "already_covered": existing panels cover the bill.
        "sizing": sizing,
        "sector": sector,
        "households": households,
        "existing_kw": existing_kw,
        "existing_kwh": round(existing_kwh) if existing_kw else None,
        "existing_share_of_use": round(min(existing_kwh / use_kwh, 1), 3) if existing_kw and use_kwh else None,
        "system_kw": kw,
        "annual_kwh": round(kwh),
        "household_use_kwh": round(use_kwh) if use_kwh else None,
        "gross_cost": round(gross),
        "net_cost": round(net),
        "annual_savings": round(savings),
        "simple_payback_years": payback(net, savings),
        "lifetime_net_savings": round(lifetime - net),
        "avg_household_electricity_cost": bill,
        "median_household_income": income,
        "bill_offset_share": round(savings / bill, 3) if bill and sector == "residential" else None,
        # Payback barely varies statewide (sunlight is uniform); what varies is whether a
        # household can front the cost. This is the equity-relevant number. It is null
        # wherever ACS reports no median income - either nobody lives there, or the tract
        # has too few responding households for the Census to publish a figure.
        "net_cost_share_of_income": round(net / income, 3) if income and sector == "residential" else None,
        "assumptions": {"price_per_kwh": price, "cost_per_w": cost_per_w, "tax_credit": credit},
    }


KW = Query(None, gt=0, le=1000, description="system size in kW(dc); default sizes to household use")
COST = Query(2.59, gt=0, description="installed $/W before incentives")
PRICE = Query(0.2177, gt=0, description="electricity price, $/kWh")
CREDIT = Query(0.0, ge=0, lt=1, description="share of cost covered by incentives")
# Per-tract routes: unset means the sector default (residential, or commercial for a tract
# with too few households), so callers that pass nothing get the right one.
T_COST = Query(None, gt=0, description="installed $/W before incentives; default by sector")
T_PRICE = Query(None, gt=0, description="electricity price, $/kWh; default by sector")
T_CREDIT = Query(None, ge=0, lt=1, description="share of cost covered by incentives; default by sector")
EXISTING = Query(None, ge=0, le=100000, description="kW of panels already on the roof; they cover use first")


def footprint(outline: dict) -> tuple:
    """(polygon in EPSG:26985 metres, centroid lon/lat) of a GeoJSON building outline."""
    geom = shape(outline["geometry"])
    poly = transform(TO_STATE_PLANE, geom)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly, (geom.centroid.x, geom.centroid.y)


def sector_of(tag: str, roof_m2: float) -> str:
    """Most Maryland houses in OSM are tagged plain building=yes, so an untyped building is
    called residential when its footprint is house-sized (under ~500 m2, 5,400 ft2)."""
    if tag in RESIDENTIAL_TAGS or (tag == "yes" and roof_m2 < 500):
        return "residential"
    return "commercial"


def payback(net: float, savings: float) -> float | None:
    return round(net / savings, 1) if savings > 0 else None


@app.get("/roi/building")
def building_roi(
    osm_type: str = Query(pattern="^[WRN]$"), osm_id: int = Query(gt=0),
    levels: int | None = Query(None, ge=1, le=150, description="floors; default from OSM, else 1"),
    roof_clear_share: float = Query(0.6, gt=0, le=1,
                                    description="share of the roof inside the setback free of "
                                                "HVAC, skylights and access paths"),
    price_per_kwh: float | None = Query(None, gt=0, description="$/kWh; default by sector"),
    cost_per_w: float | None = Query(None, gt=0, description="installed $/W; default by sector and size"),
    tax_credit: float | None = Query(None, ge=0, lt=1, description="default: 48E 30% commercial, 0 house"),
    existing_kw: float | None = Query(None, ge=0, le=100000,
                                      description="kW already on the roof; default from OSM if mapped"),
) -> dict:
    """Commercial economics for one building, sized from its own roof.

    Panels already on the roof take their share of it and cover use first; what is
    returned is the economics of ADDING panels to the roof that is left, with the existing
    system reported beside it.

    Not household-based: the system is the most panels the roof holds, the building's use
    comes from its floor area and type (CBECS), and every kWh is priced at the commercial
    rate. Composes three services over REST: the outline from GeocodingService, the module
    and spacing rules and the energy from SolarSiteService; this service adds only the money.
    """
    outline = fetch(GEOCODE_URL, "/geocode/building", {"osm_type": osm_type, "osm_id": osm_id})
    props = outline.get("properties", {})
    tag = props.get("building") or "yes"
    poly, (lon, lat) = footprint(outline)
    roof_m2 = poly.area

    spec = fetch(SITE_URL, "/site/panel")
    panel = spec["panel"]
    mount = "roof" if props.get("roof_shape") in PITCHED else "flat"
    m = spec["mounts"][mount]
    inner = poly.buffer(-m["setback_m"]).area
    # Flat: racks fill rows at the ground coverage ratio. Pitched: flush, but only the slope
    # that faces south-ish is worth covering, which is roughly half the roof.
    cover = m["gcr"] if mount == "flat" else 0.5
    module_m2 = panel["length_m"] * panel["width_m"]
    panels = math.floor(inner * cover * roof_clear_share / module_m2)
    if panels < 1:
        raise HTTPException(422, f"no full panel fits on this {roof_m2:.0f} m2 roof after the "
                                 f"{m['setback_m']} m edge setback")

    e = fetch(SITE_URL, "/site/estimate", {"lat": lat, "lon": lon, "panels": panels,
                                           "mount": mount, "panel_w": panel["watts"]})
    sy = e["specific_yield_kwh_kw"]

    # Existing panels: the caller's figure wins, then what OSM maps (kW, else module count).
    osm = props.get("existing_solar") or {}
    existing_source = "request" if existing_kw is not None else None
    if existing_kw is None and (osm.get("kw") or osm.get("panels")):
        existing_kw = osm.get("kw") or osm["panels"] * panel["watts"] / 1000
        existing_source = "OpenStreetMap"
    existing_kwh = (existing_kw or 0) * sy
    taken = math.ceil((existing_kw or 0) * 1000 / panel["watts"])  # modules' worth of roof used
    panels_new = max(0, panels - taken)
    kw = round(panels_new * panel["watts"] / 1000, 2)
    kwh = round(kw * sy)

    osm_levels = props.get("levels")
    try:
        floors = levels or int(float(osm_levels))
        floors_source = "request" if levels else "OpenStreetMap"
    except (TypeError, ValueError):
        floors, floors_source = 1, "assumed (OpenStreetMap has no level count)"
    activity = OSM_TO_CBECS.get(tag, "all")
    floor_ft2 = roof_m2 * floors * FT2_PER_M2
    use_kwh = floor_ft2 * CBECS_KWH_FT2[activity]

    # A house found this way is still a house: residential rate, no credit (25D ended).
    sector = sector_of(tag, roof_m2)
    d = COMMERCIAL if sector == "commercial" else RESIDENTIAL
    price_per_kwh = d["price"] if price_per_kwh is None else price_per_kwh
    tax_credit = d["credit"] if tax_credit is None else tax_credit
    cost_per_w = cost_per_w or (commercial_cost_per_w(kw) if sector == "commercial" else RESIDENTIAL["cost"])
    gross = kw * 1000 * cost_per_w
    net = gross * (1 - tax_credit)
    # Same rule as households: output beyond the building's own use is counted at zero,
    # since exported power earns well below retail. Existing panels cover use first.
    left_kwh = max(0.0, use_kwh - existing_kwh)
    savings = min(kwh, left_kwh) * price_per_kwh
    lifetime = sum(savings * (1 - DEGRADATION) ** t for t in range(LIFETIME_YEARS))
    return {
        "osm_type": osm_type, "osm_id": osm_id, "lat": round(lat, 6), "lon": round(lon, 6),
        "sizing": "roof", "sector": sector,
        "building_type": tag, "cbecs_activity": activity, "mount": mount,
        "roof_m2": round(roof_m2), "floors": floors, "floors_source": floors_source,
        "floor_area_ft2": round(floor_ft2),
        "existing": None if not existing_kw else {
            "kw": round(existing_kw, 2), "annual_kwh": round(existing_kwh), "source": existing_source,
            "share_of_use": round(min(existing_kwh / use_kwh, 1), 3), "panels_equivalent": taken},
        "roof_capacity_panels": panels,
        "panels": panels_new, "system_kw": kw, "annual_kwh": kwh,
        "building_use_kwh": round(use_kwh),
        "solar_share_of_use": round(min(kwh / use_kwh, 1), 3),
        "use_left_after_existing_kwh": round(left_kwh),
        "gross_cost": round(gross), "net_cost": round(net),
        "annual_savings": round(savings),
        "simple_payback_years": payback(net, savings),
        "simple_payback_years_no_credit": payback(gross, savings),
        "lifetime_net_savings": round(lifetime - net), "lifetime_years": LIFETIME_YEARS,
        "co2_avoided_kg_year": round(e["co2_avoided_kg_year"] * kwh / e["annual_kwh"]),
        "assumptions": {"price_per_kwh": price_per_kwh, "cost_per_w": cost_per_w,
                        "tax_credit": tax_credit, "roof_clear_share": roof_clear_share,
                        "cbecs_kwh_per_ft2": CBECS_KWH_FT2[activity],
                        "panel_w": panel["watts"], "degradation_per_year": DEGRADATION},
    }


@app.get("/health")
def health() -> dict:
    """Reports both upstreams, so a failure is attributable to the right service."""
    upstream = {}
    for name, url in (("yield", YIELD_URL), ("socioecon", SOCIOECON_URL), ("site", SITE_URL),
                      ("geocoding", GEOCODE_URL)):
        try:
            upstream[name] = requests.get(f"{url}/health", timeout=5).json().get("status", "unknown")
        except requests.RequestException as e:
            upstream[name] = f"unreachable: {e.__class__.__name__}"
    return {"status": "ok", "upstream": upstream}


# Declared before /roi/{geoid}: FastAPI would otherwise match "layout" as a GEOID and 422.
@app.get("/roi/layout")
def layout_roi(
    lat: float = Query(ge=37.88, le=39.73), lon: float = Query(ge=-79.49, le=-75.04),
    panels: int = Query(ge=1, le=100000), mount: str = Query("roof", pattern="^(roof|flat|ground)$"),
    azimuth: float = Query(180, ge=0, lt=360),
    cost_per_w: float = COST, price_per_kwh: float = PRICE, tax_credit: float = CREDIT,
) -> dict:
    """Cost, savings and payback of a panel-planner layout, rooftop or open land.

    Energy comes from SolarSiteService over REST; this service only adds the money, which
    is why the midterm planner can run without it. Every kWh is valued at price_per_kwh:
    there is no household here to cap savings at, unlike /roi/{geoid}.
    """
    e = fetch(SITE_URL, "/site/estimate", {"lat": lat, "lon": lon, "panels": panels,
                                           "mount": mount, "azimuth": azimuth})
    savings = e["annual_kwh"] * price_per_kwh
    gross = e["system_kw"] * 1000 * cost_per_w
    net = gross * (1 - tax_credit)
    lifetime = sum(savings * (1 - DEGRADATION) ** t for t in range(LIFETIME_YEARS))
    return {
        **e,
        "annual_savings": round(savings), "gross_cost": round(gross), "net_cost": round(net),
        "simple_payback_years": round(net / savings, 1),
        "lifetime_net_savings": round(lifetime - net), "lifetime_years": LIFETIME_YEARS,
        "assumptions": {**e["assumptions"], "price_per_kwh": price_per_kwh, "cost_per_w": cost_per_w,
                        "tax_credit": tax_credit, "degradation_per_year": DEGRADATION},
    }


@app.get("/roi")
def list_roi(county: str = Query(..., pattern=COUNTY, description="e.g. 24510"), kw: float | None = KW,
             cost_per_w: float | None = T_COST, price_per_kwh: float | None = T_PRICE,
             tax_credit: float | None = T_CREDIT) -> list[dict]:
    """One county per call; county is required to keep upstream payloads small."""
    yields = fetch(YIELD_URL, "/yield", {"county": county})
    socio = {r["geoid"]: r for r in fetch(SOCIOECON_URL, "/socioecon", {"county": county})}
    return [roi(y, socio.get(y["geoid"]), kw, cost_per_w, price_per_kwh, tax_credit) for y in yields]


@app.get("/roi/{geoid}")
def get_roi(geoid: str = Path(pattern=GEOID, description="e.g. 24510070100"), kw: float | None = KW,
            cost_per_w: float | None = T_COST, price_per_kwh: float | None = T_PRICE,
            tax_credit: float | None = T_CREDIT, existing_kw: float | None = EXISTING) -> dict:
    y = fetch(YIELD_URL, f"/yield/{geoid}")
    s = fetch(SOCIOECON_URL, f"/socioecon/{geoid}")
    return roi(y, s, kw, cost_per_w, price_per_kwh, tax_credit, existing_kw)
