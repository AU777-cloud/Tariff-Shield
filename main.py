import io
import csv
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from scipy.optimize import linprog

app = FastAPI(title="Tariff-Ultra | Autonomous Trade & Landed-Cost Engine")

FALLBACK_FX = {"CNY": 6.67, "VND": 25450.0, "INR": 84.80, "MXN": 20.15}

DEFAULT_SUPPLIERS = [
    {
        "name": "Shenzhen Circuit Tech",
        "country": "China",
        "currency": "CNY",
        "local_unit_cost": 276.80,
        "freight_ins": 2.45,
        "customs_fee": 0.65,
        "base_tariff": 32.5,
        "lead_days": 22,
        "capacity": 14000,
    },
    {
        "name": "Hai Phong Precision",
        "country": "Vietnam",
        "currency": "VND",
        "local_unit_cost": 1150340.0,
        "freight_ins": 2.65,
        "customs_fee": 0.60,
        "base_tariff": 12.5,
        "lead_days": 18,
        "capacity": 9000,
    },
    {
        "name": "Sriperumbudur Electronics",
        "country": "India",
        "currency": "INR",
        "local_unit_cost": 3968.60,
        "freight_ins": 3.00,
        "customs_fee": 0.70,
        "base_tariff": 18.0,
        "lead_days": 16,
        "capacity": 8500,
    },
    {
        "name": "Monterrey Nearshore Mfg",
        "country": "Mexico",
        "currency": "MXN",
        "local_unit_cost": 1055.86,
        "freight_ins": 1.35,
        "customs_fee": 0.45,
        "base_tariff": 0.0,
        "lead_days": 5,
        "capacity": 6500,
    },
]

FALLBACK_NEWS = [
    {
        "title": "U.S. Customs enforces updated 32.5% effective Section 301 & excess-capacity duties on Chinese electronics",
        "source": "Global Trade Monitor",
        "published": "Live Cloud Feed",
        "tag": "Tariff Alert",
        "impact": "China +15% Duty",
        "preset": "tariff",
        "link": "https://news.google.com/search?q=US+China+tariffs+electronics",
    },
    {
        "title": "Drewry World Container Index climbs to $4,308/FEU ahead of trans-Pacific carrier rate hikes",
        "source": "Maritime Freight Wire",
        "published": "Live Cloud Feed",
        "tag": "Ocean Freight",
        "impact": "+85% Asia Freight",
        "preset": "freight",
        "link": "https://news.google.com/search?q=Drewry+World+Container+Index+freight+rates",
    },
    {
        "title": "Red Sea & Strait of Hormuz security advisories extend Asia-to-West transit schedules by 12–14 days",
        "source": "Supply Chain Dive",
        "published": "Live Cloud Feed",
        "tag": "Chokepoint Detour",
        "impact": "+14d Lead Time",
        "preset": "redsea",
        "link": "https://news.google.com/search?q=Red+Sea+shipping+delays+supply+chain",
    },
    {
        "title": "AI server & semiconductor demand tightens East Asian PCB fabrication capacity allocations",
        "source": "Semiconductor Daily",
        "published": "Live Cloud Feed",
        "tag": "Capacity Crunch",
        "impact": "-60% China Cap",
        "preset": "chips",
        "link": "https://news.google.com/search?q=semiconductor+supply+chain+capacity",
    },
]


class Supplier(BaseModel):
    name: str
    country: str
    currency: str = "USD"
    local_unit_cost: Optional[float] = None
    unit_cost: Optional[float] = None
    freight_ins: float = 2.50
    customs_fee: float = 0.60
    base_tariff: float
    lead_days: int
    capacity: int


class OptimizeRequest(BaseModel):
    demand: int = 15000
    shock_country: str = "China"
    shock_tariff: float = 15.0
    max_share_pct: float = 60.0
    speed_weight: float = 0.20
    freight_multiplier: float = 1.0
    extra_asia_days: int = 0
    china_cap_multiplier: float = 1.0
    fx_multiplier: float = 1.0
    fx_rates: Optional[dict] = None
    suppliers: Optional[List[Supplier]] = None


class AIQueryRequest(BaseModel):
    prompt: str
    current_state: dict


def fetch_live_daily_fx():
    try:
        req = urllib.request.Request(
            "https://open.er-api.com/v6/latest/USD",
            headers={"User-Agent": "Tariff-Ultra/3.0"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            rates = data.get("rates", {})
            return {
                "live": True,
                "updated": data.get("time_last_update_utc", "Today"),
                "rates": {
                    "CNY": float(rates.get("CNY", FALLBACK_FX["CNY"])),
                    "VND": float(rates.get("VND", FALLBACK_FX["VND"])),
                    "INR": float(rates.get("INR", FALLBACK_FX["INR"])),
                    "MXN": float(rates.get("MXN", FALLBACK_FX["MXN"])),
                },
            }
    except Exception:
        return {"live": False, "updated": "Cloud Cached", "rates": dict(FALLBACK_FX)}


def fetch_live_tariff_news():
    try:
        query = urllib.parse.quote("import tariffs OR customs duty OR container shipping rates")
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(url, headers={"User-Agent": "Tariff-Ultra-CloudSync/3.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        items = []
        presets = ["tariff", "freight", "redsea", "chips", "fxswing"]
        tags = ["Tariff Policy", "Freight Index", "Maritime Route", "Supply Capacity", "FX & Trade"]
        for idx, item in enumerate(root.findall(".//item")[:6]):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "#").strip()
            pub_date = (item.findtext("pubDate") or "Today").strip()[:22]
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else "Global Trade Wire"
            items.append({
                "title": title,
                "source": source,
                "published": pub_date,
                "tag": tags[idx % len(tags)],
                "impact": "Simulate Impact",
                "preset": presets[idx % len(presets)],
                "link": link,
            })
        if items:
            return {"live": True, "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "articles": items}
    except Exception:
        pass
    return {"live": False, "synced_at": "Cloud Cached", "articles": FALLBACK_NEWS}


def compute_real_landed_cost(unit_usd: float, freight: float, customs_fee: float, total_duty_pct: float) -> float:
    cif_value = unit_usd + freight
    return cif_value + cif_value * (total_duty_pct / 100.0) + customs_fee


def run_optimization(req: OptimizeRequest):
    fx = req.fx_rates if req.fx_rates else dict(FALLBACK_FX)
    suppliers = [s.model_dump() for s in req.suppliers] if req.suppliers else [dict(s) for s in DEFAULT_SUPPLIERS]
    n = len(suppliers)
    demand = max(1, req.demand)

    landed_costs = []
    for s in suppliers:
        cur = s.get("currency", "USD").upper()
        if s.get("unit_cost") is not None:
            unit_usd = float(s["unit_cost"])
        elif s.get("local_unit_cost") is not None and cur in fx and fx[cur] > 0:
            unit_usd = s["local_unit_cost"] / fx[cur]
            if cur in ("CNY", "VND", "INR"):
                unit_usd *= req.fx_multiplier
        else:
            unit_usd = 50.0

        is_asia = s["country"].lower() in ("china", "vietnam", "india")
        freight = s["freight_ins"] * (req.freight_multiplier if is_asia else 1.0)
        lead_days = s["lead_days"] + (req.extra_asia_days if is_asia else 0)
        capacity = int(s["capacity"] * (req.china_cap_multiplier if s["country"].lower() == "china" else 1.0))

        extra = req.shock_tariff if s["country"].lower() == req.shock_country.lower() else 0.0
        total_duty_pct = s["base_tariff"] + extra

        s["computed_unit_usd"] = round(unit_usd, 2)
        s["computed_freight"] = round(freight, 2)
        s["computed_lead_days"] = lead_days
        s["computed_capacity"] = max(0, capacity)
        s["total_tariff_pct"] = round(total_duty_pct, 2)
        s["pre_shock_landed"] = round(compute_real_landed_cost(unit_usd, freight, s["customs_fee"], s["base_tariff"]), 2)
        s["effective_unit_cost"] = round(compute_real_landed_cost(unit_usd, freight, s["customs_fee"], total_duty_pct), 2)
        landed_costs.append(s["effective_unit_cost"])

    pre_shock_sorted = sorted(suppliers, key=lambda x: x["pre_shock_landed"])
    rem_baseline = demand
    baseline_cost_after_shock = 0.0
    for s in pre_shock_sorted:
        take = min(rem_baseline, s["computed_capacity"])
        baseline_cost_after_shock += take * s["effective_unit_cost"]
        rem_baseline -= take

    max_cost = max(landed_costs) or 1.0
    max_days = max(s["computed_lead_days"] for s in suppliers) or 1.0
    w_speed = min(max(req.speed_weight, 0.0), 1.0)
    w_cost = 1.0 - w_speed

    c = [
        w_cost * (s["effective_unit_cost"] / max_cost) + w_speed * (s["computed_lead_days"] / max_days)
        for s in suppliers
    ]
    A_eq = [[1.0] * n]
    b_eq = [float(demand)]

    cap_ratio = min(max(req.max_share_pct, 10.0), 100.0) / 100.0
    max_per_supplier = demand * cap_ratio
    bounds = [(0, min(s["computed_capacity"], max_per_supplier)) for s in suppliers]

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    relaxed_cap = False
    if not res.success:
        relaxed_cap = True
        bounds = [(0, s["computed_capacity"]) for s in suppliers]
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success:
        return {"success": False, "error": "Total supplier capacity is below required demand."}

    allocations = []
    optimized_total_cost = 0.0
    weighted_lead_days = 0.0
    for idx, s in enumerate(suppliers):
        units = int(round(res.x[idx]))
        spend = units * s["effective_unit_cost"]
        optimized_total_cost += spend
        weighted_lead_days += units * s["computed_lead_days"]
        allocations.append({
            "name": s["name"],
            "country": s["country"],
            "units": units,
            "share_pct": round((units / demand) * 100.0, 1),
            "unit_cost": s["computed_unit_usd"],
            "freight_ins": s["computed_freight"],
            "customs_fee": s["customs_fee"],
            "base_tariff": s["base_tariff"],
            "effective_unit_cost": s["effective_unit_cost"],
            "total_tariff_pct": s["total_tariff_pct"],
            "lead_days": s["computed_lead_days"],
            "capacity": s["computed_capacity"],
            "spend": round(spend, 2),
        })

    savings = max(0.0, baseline_cost_after_shock - optimized_total_cost)
    savings_pct = (savings / baseline_cost_after_shock * 100.0) if baseline_cost_after_shock > 0 else 0.0
    return {
        "success": True,
        "demand": demand,
        "baseline_cost": round(baseline_cost_after_shock, 2),
        "optimized_cost": round(optimized_total_cost, 2),
        "savings": round(savings, 2),
        "savings_pct": round(savings_pct, 1),
        "avg_lead_days": round(weighted_lead_days / demand, 1),
        "relaxed_cap": relaxed_cap,
        "allocations": allocations,
    }


@app.get("/api/live-fx")
async def api_live_fx():
    return JSONResponse(fetch_live_daily_fx())


@app.get("/api/live-news")
async def api_live_news():
    return JSONResponse(fetch_live_tariff_news())


@app.post("/api/optimize")
async def api_optimize(req: OptimizeRequest):
    return JSONResponse(run_optimization(req))


@app.post("/api/ai-advisor")
async def api_ai_advisor(req: AIQueryRequest):
    q = req.prompt.lower()
    action = None
    if "50%" in q or "trade war" in q or "china" in q:
        action = {"shock_country": "China", "shock_tariff": 35}
        reply = "Simulated an aggressive +35% tariff shock on China (67.5% combined duty). HiGHS LP automatically shifted volume toward Vietnam, India, and USMCA Mexico."
    elif "speed" in q or "fast" in q or "12 days" in q or "lead" in q:
        action = {"speed_weight": 75}
        reply = "Shifted objective priority to 75% Speed / 25% Cost. Nearshore Mexico (5-day transit) is prioritized to compress weighted delivery lead time."
    elif "risk" in q or "diversif" in q or "cap" in q:
        action = {"max_share_pct": 40}
        reply = "Tightened Single-Supplier Risk Cap to 40%, enforcing multi-region sourcing across at least 3 factories."
    else:
        reply = "Based on current CIF landed costs, rerouting orders away from high-duty corridors to Vietnam (12.5% duty) and USMCA Mexico (0% duty) maximizes net margin."
    return JSONResponse({"reply": reply, "action": action})


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    content = (await
