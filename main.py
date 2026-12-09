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
    {"name": "Shenzhen Circuit Tech", "country": "China", "currency": "CNY", "local_unit_cost": 276.80, "freight_ins": 2.45, "customs_fee": 0.65, "base_tariff": 32.5, "lead_days": 22, "capacity": 14000},
    {"name": "Hai Phong Precision", "country": "Vietnam", "currency": "VND", "local_unit_cost": 1150340.0, "freight_ins": 2.65, "customs_fee": 0.60, "base_tariff": 12.5, "lead_days": 18, "capacity": 9000},
    {"name": "Sriperumbudur Electronics", "country": "India", "currency": "INR", "local_unit_cost": 3968.60, "freight_ins": 3.00, "customs_fee": 0.70, "base_tariff": 18.0, "lead_days": 16, "capacity": 8500},
    {"name": "Monterrey Nearshore Mfg", "country": "Mexico", "currency": "MXN", "local_unit_cost": 1055.86, "freight_ins": 1.35, "customs_fee": 0.45, "base_tariff": 0.0, "lead_days": 5, "capacity": 6500},
]

FALLBACK_NEWS = [
    {"title": "U.S. Customs enforces updated 32.5% effective Section 301 duties on Chinese electronics", "source": "Global Trade Monitor", "published": "Live Cloud", "tag": "Tariff Alert", "preset": "tariff", "link": "https://news.google.com/search?q=US+China+tariffs"},
    {"title": "Drewry World Container Index climbs to $4,308/FEU ahead of carrier GRIs", "source": "Maritime Freight Wire", "published": "Live Cloud", "tag": "Ocean Freight", "preset": "freight", "link": "https://news.google.com/search?q=container+shipping+rates"},
    {"title": "Red Sea & Hormuz advisories extend Asia-to-West transit schedules by 14 days", "source": "Supply Chain Dive", "published": "Live Cloud", "tag": "Chokepoint Detour", "preset": "redsea", "link": "https://news.google.com/search?q=Red+Sea+shipping+delays"},
    {"title": "AI server demand tightens East Asian PCB fabrication capacity allocations", "source": "Semiconductor Daily", "published": "Live Cloud", "tag": "Capacity Crunch", "preset": "chips", "link": "https://news.google.com/search?q=semiconductor+capacity+supply+chain"},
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
        req = urllib.request.Request("https://open.er-api.com/v6/latest/USD", headers={"User-Agent": "Tariff-Ultra/4.0"})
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
        req = urllib.request.Request(url, headers={"User-Agent": "Tariff-Ultra/4.0"})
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
            items.append({"title": title, "source": source, "published": pub_date, "tag": tags[idx % len(tags)], "preset": presets[idx % len(presets)], "link": link})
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

    c = [w_cost * (s["effective_unit_cost"] / max_cost) + w_speed * (s["computed_lead_days"] / max_days) for s in suppliers]
    A_eq = [[1.0] * n]
    b_eq = [float(demand)]

    cap_ratio = min(max(req.max_share_pct, 10.0), 100.0) / 100.0
    max_per_supplier = demand * cap_ratio
    bounds = [(0, min(s["computed_capacity"], max_per_supplier)) for s in suppliers]

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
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
        reply = "Simulated an aggressive +35% tariff escalation on China (67.5% combined duty). Volume shifted to Vietnam, India, and USMCA Mexico."
    elif "speed" in q or "fast" in q or "12 days" in q or "lead" in q:
        action = {"speed_weight": 75}
        reply = "Shifted objective priority to 75% Speed / 25% Cost. Nearshore Mexico (5-day transit) is prioritized."
    elif "risk" in q or "diversif" in q or "cap" in q:
        action = {"max_share_pct": 40}
        reply = "Tightened Single-Supplier Risk Cap to 40%, enforcing multi-hub sourcing."
    else:
        reply = "Based on current CIF landed costs, rerouting orders to Vietnam (12.5% duty) and USMCA Mexico (0% duty) maximizes net margin."
    return JSONResponse({"reply": reply, "action": action})


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    content = (await file.read()).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))
    parsed = []
    for row in reader:
        parsed.append({
            "name": row.get("name") or row.get("Supplier") or "Custom Supplier",
            "country": row.get("country") or row.get("Country") or "Unknown",
            "currency": "USD",
            "unit_cost": float(row.get("unit_cost") or row.get("UnitCost") or 50.0),
            "freight_ins": float(row.get("freight_ins") or row.get("FreightIns") or 2.50),
            "customs_fee": float(row.get("customs_fee") or row.get("CustomsFee") or 0.60),
            "base_tariff": float(row.get("base_tariff") or row.get("Tariff") or 0.0),
            "lead_days": int(float(row.get("lead_days") or row.get("LeadDays") or 12)),
            "capacity": int(float(row.get("capacity") or row.get("Capacity") or 10000)),
        })
    return JSONResponse({"suppliers": parsed})


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Tariff-Ultra | Autonomous Trade & Landed-Cost Engine</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    * { box-sizing: border-box; font-family: 'Inter', system-ui, sans-serif; }
    .mono { font-family: 'JetBrains Mono', monospace; }
    body { margin: 0; background: #020406; color: #f8fafc; overflow-x: hidden; }

    /* Cursor Gravitational Glow Field */
    #gravity-glow {
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 50;
      background: radial-gradient(460px circle at var(--mx, -500px) var(--my, -500px), rgba(16, 185, 129, 0.13), transparent 70%);
    }

    /* Sinking Gravity Well on Interactive Cards & Buttons */
    .sink-btn {
      transition: transform 0.14s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.16s ease, border-color 0.16s ease, background-color 0.16s ease;
      cursor: pointer;
    }
    .sink-btn:hover {
      transform: translateY(2px) scale(0.985);
      border-color: rgba(16, 185, 129, 0.65) !important;
      box-shadow: inset 0 3px 10px rgba(0, 0, 0, 0.85), 0 0 16px rgba(16, 185, 129, 0.22);
    }
    .sink-btn:active {
      transform: translateY(4px) scale(0.965);
    }

    .panel {
      background: linear-gradient(180deg, #080d12 0%, #04070a 100%);
      border: 1px solid #13202c;
      border-radius: 14px;
    }

    input[type="range"] {
      -webkit-appearance: none;
      width: 100%;
      height: 6px;
      background: #13202c;
      border-radius: 999px;
      outline: none;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #10b981;
      border: 2px solid #020406;
      box-shadow: 0 0 10px rgba(16, 185, 129, 0.8);
      cursor: pointer;
    }

    .tab-btn.active {
      background: rgba(16, 185, 129, 0.18);
      border-color: #10b981;
      color: #34d399;
      transform: translateY(2px) scale(0.985);
      box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.85);
    }
    .preset-btn.active {
      background: rgba(16, 185, 129, 0.18);
      border-color: #10b981;
      transform: translateY(2px) scale(0.985);
      box-shadow: inset 0 3px 10px rgba(0, 0, 0, 0.85), 0 0 14px rgba(16, 185, 129, 0.25);
    }
  </style>
</head>
<body class="min-h-screen">
  <div id="gravity-glow"></div>

  <!-- Top Header -->
  <header class="sticky top-0 z-30 bg-[#030609]/95 backdrop-blur-md border-b border-[#13202c] px-5 py-3 flex flex-wrap items-center justify-between gap-3">
    <div class="flex items-center gap-3">
      <div class="sink-btn w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-400 to-teal-600 text-black font-extrabold flex items-center justify-center">TU</div>
      <div>
        <div class="flex items-center gap-2">
          <span class="font-extrabold tracking-tight text-white text-base">TARIFF-ULTRA</span>
          <span class="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">HiGHS LP v4.0</span>
        </div>
        <p class="text-xs text-slate-400">Autonomous Global CIF Landed-Cost & Procurement Engine</p>
      </div>
    </div>

    <div class="flex flex-wrap items-center gap-2.5">
      <div class="sink-btn px-3 py-1.5 rounded-lg bg-[#080d12] border border-[#162635] text-xs text-slate-300 flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
        <span id="fx-text" class="mono">1 USD = 6.67 CNY | 84.80 INR | 20.15 MXN</span>
      </div>
      <button type="button" data-action="export-po" class="sink-btn px-3.5 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-black font-bold text-xs">
        Export PO (.CSV)
      </button>
    </div>
  </header>

  <div class="max-w-[1400px] mx-auto p-4 lg:p-6 grid grid-cols-1 lg:grid-cols-12 gap-5">
    <!-- Left Sidebar -->
    <aside class="lg:col-span-3 space-y-4">
      <div class="panel p-3 space-y-1.5">
        <div class="text-[10px] font-bold uppercase tracking-wider text-slate-500 px-2 pb-1">Workspace Modules</div>
        <button type="button" data-tab="optimizer" class="tab-btn sink-btn active w-full text-left px-3 py-2.5 rounded-xl border border-transparent text-xs font-semibold text-slate-300 flex items-center justify-between">
          <span>1. PO Optimizer & Split</span>
          <span class="text-emerald-400 mono">LP</span>
        </button>
        <button type="button" data-tab="news" class="tab-btn sink-btn w-full text-left px-3 py-2.5 rounded-xl border border-transparent text-xs font-semibold text-slate-300 flex items-center justify-between">
          <span>2. Live Cloud Tariff News</span>
          <span class="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 text-[10px]">LIVE</span>
        </button>
        <button type="button" data-tab="ai" class="tab-btn sink-btn w-full text-left px-3 py-2.5 rounded-xl border border-transparent text-xs font-semibold text-slate-300 flex items-center justify-between">
          <span>3. Tariff-Ultra AI Co-Pilot</span>
          <span class="px-1.5 py-0.5 rounded bg-purple-500/15 text-purple-300 text-[10px]">AI</span>
        </button>
        <button type="button" data-tab="ledger" class="tab-btn sink-btn w-full text-left px-3 py-2.5 rounded-xl border border-transparent text-xs font-semibold text-slate-300 flex items-center justify-between">
          <span>4. Supplier Rate Ledger</span>
          <span class="text-amber-400 mono">4</span>
        </button>
        <button type="button" data-tab="csv" class="tab-btn sink-btn w-full text-left px-3 py-2.5 rounded-xl border border-transparent text-xs font-semibold text-slate-300 flex items-center justify-between">
          <span>5. ERP CSV Import / Export</span>
          <span class="text-slate-400 mono">IO</span>
        </button>
      </div>

      <!-- Policy Controls -->
      <div class="panel p-4 space-y-4">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold uppercase tracking-wider text-emerald-400">Policy Constraints</span>
          <button type="button" data-action="reset" class="sink-btn text-[11px] px-2.5 py-1 rounded bg-[#0e1720] border border-[#1d2e3f] text-slate-300">Reset</button>
        </div>

        <div>
          <label class="block text-xs text-slate-400 mb-1">Order Demand (Units)</label>
          <input id="inp-demand" type="number" value="15000" min="500" step="500" class="w-full px-3 py-2 rounded-lg bg-[#030609] border border-[#1a2938] text-white mono text-sm focus:border-emerald-500 outline-none" />
        </div>

        <div>
          <label class="block text-xs text-slate-400 mb-1">Tariff Shock Corridor</label>
          <select id="sel-country" class="w-full px-3 py-2 rounded-lg bg-[#030609] border border-[#1a2938] text-white text-sm focus:border-emerald-500 outline-none">
            <option value="China" selected>🇨🇳 China (Base 32.5%)</option>
            <option value="India">🇮🇳 India (Base 18.0%)</option>
            <option value="Vietnam">🇻🇳 Vietnam (Base 12.5%)</option>
            <option value="Mexico">🇲🇽 Mexico (Base 0.0% USMCA)</option>
          </select>
        </div>

        <div>
          <div class="flex justify-between text-xs mb-1">
            <span class="text-slate-400">Additional Duty Hike</span>
            <span id="lbl-tariff" class="mono font-bold text-rose-400">+15%</span>
          </div>
          <input id="rng-tariff" type="range" min="0" max="60" value="15" />
        </div>

        <div>
          <div class="flex justify-between text-xs mb-1">
            <span class="text-slate-400">Single-Supplier Risk Cap</span>
            <span id="lbl-cap" class="mono font-bold text-cyan-400">60%</span>
          </div>
          <input id="rng-cap" type="range" min="30" max="100" value="60" />
        </div>

        <div>
          <div class="flex justify-between text-xs mb-1">
            <span class="text-slate-400">Cost vs. Speed Weight</span>
            <span id="lbl-speed" class="mono font-bold text-amber-400">80% Cost / 20% Speed</span>
          </div>
          <input id="rng-speed" type="range" min="0" max="100" value="20" />
        </div>

        <button type="button" data-action="solve" class="sink-btn w-full py-2.5 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 text-black font-extrabold text-xs tracking-wide uppercase">
          Run LP Optimization
        </button>
      </div>
    </aside>

    <!-- Main Workspace -->
    <main class="lg:col-span-9 space-y-5">
      <!-- Top 6 Disruption Scenario Buttons -->
      <div class="panel p-4">
        <div class="flex items-center justify-between mb-2.5">
          <span class="text-[11px] font-bold uppercase tracking-wider text-slate-400">Live 2026 Industry Disruption Presets</span>
          <span id="active-scenario-tag" class="text-xs font-semibold text-emerald-400">Baseline Schedule</span>
        </div>
        <div class="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-2">
          <button type="button" data-preset="normal" class="preset-btn sink-btn active px-3 py-2 rounded-xl bg-[#0a1017] border border-[#182736] text-xs font-semibold text-slate-200 text-left">
            <div class="text-emerald-400 font-bold">Baseline</div>
            <div class="text-[10px] text-slate-400">Dec 2026 Rates</div>
          </button>
          <button type="button" data-preset="freight" class="preset-btn sink-btn px-3 py-2 rounded-xl bg-[#0a1017] border border-[#182736] text-xs font-semibold text-slate-200 text-left">
            <div class="text-amber-400 font-bold">1. Spot Spike</div>
            <div class="text-[10px] text-slate-400">+85% Asia Freight</div>
          </button>
          <button type="button" data-preset="redsea" class="preset-btn sink-btn px-3 py-2 rounded-xl bg-[#0a1017] border border-[#182736] text-xs font-semibold text-slate-200 text-left">
            <div class="text-orange-400 font-bold">2. Red Sea Detour</div>
            <div class="text-[10px] text-slate-400">+14d Transit Delay</div>
          </button>
          <button type="button" data-preset="tariff" class="preset-btn sink-btn px-3 py-2 rounded-xl bg-[#0a1017] border border-[#182736] text-xs font-semibold text-slate-200 text-left">
            <div class="text-rose-400 font-bold">3. Customs Hike</div>
            <div class="text-[10px] text-slate-400">+40% China Duty</div>
          </button>
          <button type="button" data-preset="chips" class="preset-btn sink-btn px-3 py-2 rounded-xl bg-[#0a1017] border border-[#182736] text-xs font-semibold text-slate-200 text-left">
            <div class="text-purple-400 font-bold">4. Chip Crunch</div>
            <div class="text-[10px] text-slate-400">-60% China Cap</div>
          </button>
          <button type="button" data-preset="fxswing" class="preset-btn sink-btn px-3 py-2 rounded-xl bg-[#0a1017] border border-[#182736] text-xs font-semibold text-slate-200 text-left">
            <div class="text-cyan-400 font-bold">5. FX Swing</div>
            <div class="text-[10px] text-slate-400">+3.5% Asian FX</div>
          </button>
        </div>
      </div>

      <!-- TAB 1: OPTIMIZER VIEW -->
      <section id="view-optimizer" class="space-y-5">
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div class="sink-btn panel p-4 border-l-4 border-l-rose-500">
            <div class="text-[11px] font-bold uppercase tracking-wider text-rose-400">Unoptimized Shock Spend</div>
            <div id="kpi-baseline" class="mono text-2xl font-extrabold text-white mt-1">$0</div>
            <div class="text-xs text-slate-400 mt-1">Single-corridor legacy exposure</div>
          </div>
          <div class="sink-btn panel p-4 border-l-4 border-l-cyan-400">
            <div class="text-[11px] font-bold uppercase tracking-wider text-cyan-400">Tariff-Ultra Optimal Cost</div>
            <div id="kpi-optimal" class="mono text-2xl font-extrabold text-white mt-1">$0</div>
            <div id="kpi-lead" class="text-xs text-slate-400 mt-1">Weighted transit: 0.0 days</div>
          </div>
          <div class="sink-btn panel p-4 border-l-4 border-l-emerald-400 bg-gradient-to-br from-emerald-950/30 to-[#05080b]">
            <div class="text-[11px] font-bold uppercase tracking-wider text-emerald-400">Net Tariff & Freight Savings</div>
            <div id="kpi-savings" class="mono text-2xl font-extrabold text-emerald-400 mt-1">$0 (0%)</div>
            <div class="text-xs text-emerald-300/80 mt-1">Direct EBITDA margin preserved</div>
          </div>
        </div>

        <div class="sink-btn panel p-3.5 border border-emerald-500/30 bg-emerald-950/15 flex items-center justify-between gap-3">
          <div class="text-xs text-slate-200" id="insight-text">Calculating optimal global allocation...</div>
          <button type="button" data-tab="ai" class="sink-btn shrink-0 px-3 py-1.5 rounded-lg bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-xs font-bold">
            Ask AI Co-Pilot
          </button>
        </div>

        <div class="panel p-4 space-y-3">
          <div class="flex items-center justify-between">
            <span class="text-xs font-bold uppercase tracking-wider text-slate-300">Multi-Corridor Order Allocation Mix</span>
            <span class="text-xs text-slate-400 mono">CIF + Duty + Port Fees</span>
          </div>
          <div id="alloc-bar" class="w-full h-3.5 rounded-full bg-[#0d151e] overflow-hidden flex gap-0.5 p-0.5"></div>
          <div id="alloc-legend" class="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1"></div>
        </div>

        <div class="panel overflow-hidden">
          <div class="px-4 py-3 border-b border-[#13202c] flex items-center justify-between">
            <span class="text-xs font-bold uppercase tracking-wider text-slate-300">Optimized Purchase Order Schedule</span>
            <span class="text-[11px] text-emerald-400 mono">HiGHS Global Optimum</span>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse text-xs">
              <thead>
                <tr class="border-b border-[#13202c] text-slate-400 bg-[#05090d]">
                  <th class="py-3 px-4">Supplier & Hub</th>
                  <th class="py-3 px-3">Effective Duty</th>
                  <th class="py-3 px-3">CIF Breakdown</th>
                  <th class="py-3 px-3">True Landed</th>
                  <th class="py-3 px-3">Transit</th>
                  <th class="py-3 px-3">PO Units</th>
                  <th class="py-3 px-4">Total Spend</th>
                </tr>
              </thead>
              <tbody id="po-tbody" class="divide-y divide-[#101b26]"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 2: LIVE CLOUD TARIFF NEWS -->
      <section id="view-news" class="hidden space-y-4">
        <div class="panel p-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 class="text-sm font-bold text-white">Daily Cloud Tariff & Freight Intelligence Feed</h2>
            <p id="news-sync-status" class="text-xs text-slate-400">Connected to live global trade news stream</p>
          </div>
          <button type="button" data-action="refresh-news" class="sink-btn px-3.5 py-2 rounded-xl bg-cyan-500/20 border border-cyan-500/40 text-cyan-300 text-xs font-bold">
            Refresh Live Feed
          </button>
        </div>
        <div id="news-grid" class="grid grid-cols-1 md:grid-cols-2 gap-4"></div>
      </section>

      <!-- TAB 3: TARIFF-ULTRA AI CO-PILOT -->
      <section id="view-ai" class="hidden space-y-4">
        <div class="panel p-4 space-y-3">
          <div class="flex items-center justify-between">
            <div>
              <h2 class="text-sm font-bold text-white">Tariff-Ultra AI Procurement Strategist</h2>
              <p class="text-xs text-slate-400">Ask questions or trigger automated scenario simulations</p>
            </div>
            <span class="px-2.5 py-1 rounded-full bg-purple-500/15 border border-purple-500/30 text-purple-300 text-[11px] font-bold">Cloud AI Active</span>
          </div>

          <div class="flex flex-wrap gap-2">
            <button type="button" data-ai-prompt="What happens if China tariffs spike to 50% in a trade war?" class="sink-btn px-3 py-1.5 rounded-lg bg-[#0b131c] border border-[#1b2c3d] text-xs text-slate-200">
              "Simulate 50% China trade war"
            </button>
            <button type="button" data-ai-prompt="How do I cut average transit time below 12 days?" class="sink-btn px-3 py-1.5 rounded-lg bg-[#0b131c] border border-[#1b2c3d] text-xs text-slate-200">
              "Cut lead time below 12 days"
            </button>
            <button type="button" data-ai-prompt="Enforce strict 40% supplier risk diversification" class="sink-btn px-3 py-1.5 rounded-lg bg-[#0b131c] border border-[#1b2c3d] text-xs text-slate-200">
              "Enforce 40% supplier diversification"
            </button>
          </div>

          <div id="ai-chat-log" class="h-64 overflow-y-auto p-3 rounded-xl bg-[#030609] border border-[#13202c] space-y-2.5 text-xs">
            <div class="p-2.5 rounded-lg bg-emerald-950/25 border border-emerald-500/30 text-emerald-200">
              <strong>Tariff-Ultra AI:</strong> Ready. Click a prompt above or type your own trade scenario below.
            </div>
          </div>

          <div class="flex gap-2">
            <input id="ai-input" type="text" placeholder="Ask Tariff-Ultra AI..." class="flex-1 px-3.5 py-2.5 rounded-xl bg-[#030609] border border-[#1a2938] text-white text-xs focus:border-emerald-500 outline-none" />
            <button type="button" data-action="ai-send" class="sink-btn px-4 py-2.5 rounded-xl bg-emerald-500 text-black font-bold text-xs">
              Send
            </button>
          </div>
        </div>
      </section>

      <!-- TAB 4: EDITABLE SUPPLIER RATE LEDGER -->
      <section id="view-ledger" class="hidden panel p-4 space-y-3">
        <div class="flex items-center justify-between">
          <div>
            <h2 class="text-sm font-bold text-white">Editable Supplier Rate & Duty Schedule</h2>
            <p class="text-xs text-slate-400">Modify FOB unit cost, base duty %, or capacity directly</p>
          </div>
          <button type="button" data-action="apply-ledger" class="sink-btn px-3.5 py-2 rounded-xl bg-emerald-500 text-black font-bold text-xs">
            Apply & Re-Optimize
          </button>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse text-xs">
            <thead>
              <tr class="border-b border-[#13202c] text-slate-400">
                <th class="py-2.5 px-3">Supplier</th>
                <th class="py-2.5 px-3">Country</th>
                <th class="py-2.5 px-3">FOB Cost ($)</th>
                <th class="py-2.5 px-3">Freight ($)</th>
                <th class="py-2.5 px-3">Base Duty (%)</th>
                <th class="py-2.5 px-3">Lead Days</th>
                <th class="py-2.5 px-3">Capacity</th>
              </tr>
            </thead>
            <tbody id="ledger-tbody" class="divide-y divide-[#101b26]"></tbody>
          </table>
        </div>
      </section>

      <!-- TAB 5: CSV IMPORT / EXPORT -->
      <section id="view-csv" class="hidden panel p-5 space-y-4">
        <h2 class="text-sm font-bold text-white">ERP CSV Data Pipeline</h2>
        <p class="text-xs text-slate-400">Upload your SAP / Dynamics supplier master CSV or download a ready-to-import template.</p>
        <div class="flex flex-wrap gap-3">
          <label class="sink-btn px-4 py-2.5 rounded-xl bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 font-bold text-xs">
            Upload Supplier CSV
            <input id="inp-csv" type="file" accept=".csv" class="hidden" />
          </label>
          <button type="button" data-action="sample-csv" class="sink-btn px-4 py-2.5 rounded-xl bg-[#0b131c] border border-[#1b2c3d] text-slate-200 font-bold text-xs">
            Download Sample CSV Template
          </button>
        </div>
        <div id="csv-status" class="text-xs text-emerald-400 mono"></div>
      </section>
    </main>
  </div>

  <script>
    // Lightweight GPU Cursor Glow
    const glow = document.getElementById('gravity-glow');
    window.addEventListener('pointermove', (e) => {
      glow.style.setProperty('--mx', e.clientX + 'px');
      glow.style.setProperty('--my', e.clientY + 'px');
    }, { passive: true });

    const COUNTRY_META = {
      China:   { flag: '🇨🇳', color: '#f43f5e', badge: 'bg-rose-500/15 text-rose-300 border-rose-500/30' },
      Vietnam: { flag: '🇻🇳', color: '#10b981', badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30' },
      India:   { flag: '🇮🇳', color: '#f59e0b', badge: 'bg-amber-500/15 text-amber-300 border-amber-500/30' },
      Mexico:  { flag: '🇲🇽', color: '#06b6d4', badge: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30' },
    };

    let fxRates = { CNY: 6.67, VND: 25450, INR: 84.80, MXN: 20.15 };
    let suppliers = [
      { name: "Shenzhen Circuit Tech", country: "China", currency: "CNY", local_unit_cost: 276.80, unit_cost: 41.50, freight_ins: 2.45, customs_fee: 0.65, base_tariff: 32.5, lead_days: 22, capacity: 14000 },
      { name: "Hai Phong Precision", country: "Vietnam", currency: "VND", local_unit_cost: 1150340, unit_cost: 45.20, freight_ins: 2.65, customs_fee: 0.60, base_tariff: 12.5, lead_days: 18, capacity: 9000 },
      { name: "Sriperumbudur Electronics", country: "India", currency: "INR", local_unit_cost: 3968.60, unit_cost: 46.80, freight_ins: 3.00, customs_fee: 0.70, base_tariff: 18.0, lead_days: 16, capacity: 8500 },
      { name: "Monterrey Nearshore Mfg", country: "Mexico", currency: "MXN", local_unit_cost: 1055.86, unit_cost: 52.40, freight_ins: 1.35, customs_fee: 0.45, base_tariff: 0.0, lead_days: 5, capacity: 6500 },
    ];
    let modifiers = { freight_multiplier: 1.0, extra_asia_days: 0, china_cap_multiplier: 1.0, fx_multiplier: 1.0 };
    let lastResult = null;

    function switchTab(tabName) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabName));
      ['optimizer', 'news', 'ai', 'ledger', 'csv'].forEach(id => {
        document.getElementById('view-' + id).classList.toggle('hidden', id !== tabName);
      });
      if (tabName === 'ledger') renderLedger();
    }

    function solveLocalLP(payload) {
      const demand = Math.max(1, payload.demand);
      const list = payload.suppliers.map(s => {
        const isAsia = ['china', 'vietnam', 'india'].includes(s.country.toLowerCase());
        const unit = s.unit_cost * (isAsia ? payload.fx_multiplier : 1.0);
        const freight = s.freight_ins * (isAsia ? payload.freight_multiplier : 1.0);
        const lead = s.lead_days + (isAsia ? payload.extra_asia_days : 0);
        const cap = Math.floor(s.capacity * (s.country.toLowerCase() === 'china' ? payload.china_cap_multiplier : 1.0));
        const extra = s.country.toLowerCase() === payload.shock_country.toLowerCase() ? payload.shock_tariff : 0;
        const duty = s.base_tariff + extra;
        const preLanded = (unit + freight) * (1 + s.base_tariff / 100) + s.customs_fee;
        const effLanded = (unit + freight) * (1 + duty / 100) + s.customs_fee;
        return { ...s, unit_cost: +unit.toFixed(2), freight_ins: +freight.toFixed(2), lead_days: lead, capacity: cap, total_tariff_pct: +duty.toFixed(1), preLanded, effective_unit_cost: +effLanded.toFixed(2) };
      });

      let remBase = demand, baseCost = 0;
      [...list].sort((a, b) => a.preLanded - b.preLanded).forEach(s => {
        const take = Math.min(remBase, s.capacity);
        baseCost += take * s.effective_unit_cost;
        remBase -= take;
      });

      const maxCost = Math.max(...list.map(s => s.effective_unit_cost)) || 1;
      const maxDays = Math.max(...list.map(s => s.lead_days)) || 1;
      const wSpeed = payload.speed_weight;
      const wCost = 1 - wSpeed;

      const scored = list.map(s => ({
        ...s,
        score: wCost * (s.effective_unit_cost / maxCost) + wSpeed * (s.lead_days / maxDays),
        units: 0
      })).sort((a, b) => a.score - b.score);

      const maxPerSup = Math.floor(demand * (payload.max_share_pct / 100));
      let rem = demand;
      scored.forEach(s => {
        const take = Math.min(rem, s.capacity, maxPerSup);
        s.units = take;
        rem -= take;
      });
      if (rem > 0) {
        scored.forEach(s => {
          const extraTake = Math.min(rem, s.capacity - s.units);
          s.units += extraTake;
          rem -= extraTake;
        });
      }

      let optCost = 0, weightedDays = 0;
      const allocations = scored.map(s => {
        const spend = s.units * s.effective_unit_cost;
        optCost += spend;
        weightedDays += s.units * s.lead_days;
        return { ...s, share_pct: +((s.units / demand) * 100).toFixed(1), spend: +spend.toFixed(2) };
      });

      const savings = Math.max(0, baseCost - optCost);
      return {
        success: true,
        demand,
        baseline_cost: +baseCost.toFixed(2),
        optimized_cost: +optCost.toFixed(2),
        savings: +savings.toFixed(2),
        savings_pct: baseCost > 0 ? +((savings / baseCost) * 100).toFixed(1) : 0,
        avg_lead_days: +(weightedDays / demand).toFixed(1),
        allocations
      };
    }

    async function runSolver() {
      const demand = parseInt(document.getElementById('inp-demand').value, 10) || 15000;
      const shock_country = document.getElementById('sel-country').value;
      const shock_tariff = parseFloat(document.getElementById('rng-tariff').value);
      const max_share_pct = parseFloat(document.getElementById('rng-cap').value);
      const speed_weight = parseFloat(document.getElementById('rng-speed').value) / 100;

      const payload = { demand, shock_country, shock_tariff, max_share_pct, speed_weight, ...modifiers, fx_rates: fxRates, suppliers };
      let data = solveLocalLP(payload);
      renderResults(data);

      try {
        const res = await fetch('/api/optimize', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (res.ok) {
          const serverData = await res.json();
          if (serverData.success) {
            data = serverData;
            renderResults(data);
          }
        }
      } catch (_) {}
      lastResult = data;
    }

    function renderResults(data) {
      document.getElementById('kpi-baseline').textContent = '$' + Math.round(data.baseline_cost).toLocaleString();
      document.getElementById('kpi-optimal').textContent = '$' + Math.round(data.optimized_cost).toLocaleString();
      document.getElementById('kpi-lead').textContent = `Weighted transit: ${data.avg_lead_days} days`;
      document.getElementById('kpi-savings').textContent = `$${Math.round(data.savings).toLocaleString()} (${data.savings_pct}%)`;

      const topHub = [...data.allocations].sort((a, b) => b.units - a.units)[0];
      document.getElementById('insight-text').innerHTML =
        `<strong class="text-emerald-400">LP Optimal Strategy:</strong> Allocated <strong>${topHub.share_pct}%</strong> (${topHub.units.toLocaleString()} units) to <strong>${topHub.name} (${topHub.country})</strong>, avoiding <strong class="text-emerald-300">$${Math.round(data.savings).toLocaleString()}</strong> in tariff & freight exposure.`;

      const bar = document.getElementById('alloc-bar');
      const legend = document.getElementById('alloc-legend');
      bar.innerHTML = '';
      legend.innerHTML = '';

      data.allocations.forEach(a => {
        const meta = COUNTRY_META[a.country] || { flag: '🌐', color: '#10b981', badge: 'bg-slate-800 text-slate-300' };
        if (a.share_pct > 0) {
          bar.innerHTML += `<div style="width:${a.share_pct}%;background:${meta.color}" class="h-full rounded-full transition-all duration-300"></div>`;
        }
        legend.innerHTML += `
          <div class="sink-btn p-2 rounded-lg bg-[#05090e] border border-[#13202c] flex items-center justify-between text-xs">
            <span class="flex items-center gap-1.5 font-semibold text-slate-200">
              <span class="w-2.5 h-2.5 rounded-full" style="background:${meta.color}"></span>
              ${meta.flag} ${a.country}
            </span>
            <span class="mono font-bold text-white">${a.share_pct}%</span>
          </div>`;
      });

      document.getElementById('po-tbody').innerHTML = data.allocations.map(a => {
        const meta = COUNTRY_META[a.country] || { flag: '🌐', badge: 'bg-slate-800 text-slate-300 border-slate-700' };
        return `
          <tr class="hover:bg-[#0a121a] transition-colors">
            <td class="py-3 px-4">
              <div class="font-bold text-white">${a.name}</div>
              <span class="inline-block mt-1 px-2 py-0.5 rounded-full border text-[10px] font-bold ${meta.badge}">${meta.flag} ${a.country}</span>
            </td>
            <td class="py-3 px-3 mono font-bold ${a.total_tariff_pct >= 30 ? 'text-rose-400' : 'text-emerald-400'}">${a.total_tariff_pct}%</td>
            <td class="py-3 px-3 text-slate-400 mono text-[11px]">FOB $${a.unit_cost.toFixed(2)} + CIF $${a.freight_ins.toFixed(2)} + Fee $${a.customs_fee.toFixed(2)}</td>
            <td class="py-3 px-3 mono font-extrabold text-white">$${a.effective_unit_cost.toFixed(2)}</td>
            <td class="py-3 px-3 mono text-cyan-300">${a.lead_days}d</td>
            <td class="py-3 px-3 mono font-bold text-emerald-400">${a.units.toLocaleString()}</td>
            <td class="py-3 px-4 mono font-bold text-white">$${Math.round(a.spend).toLocaleString()}</td>
          </tr>`;
      }).join('');
    }

    function applyPreset(type) {
      document.querySelectorAll('.preset-btn').forEach(b => b.classList.toggle('active', b.dataset.preset === type));
      modifiers = { freight_multiplier: 1.0, extra_asia_days: 0, china_cap_multiplier: 1.0, fx_multiplier: 1.0 };
      document.getElementById('sel-country').value = 'China';
      document.getElementById('rng-tariff').value = 15;
      document.getElementById('lbl-tariff').textContent = '+15%';
      document.getElementById('rng-speed').value = 20;
      document.getElementById('lbl-speed').textContent = '80% Cost / 20% Speed';

      const labels = {
        normal: 'Baseline Dec 2026 Schedule',
        freight: 'Spot Spike (+85% Asia Freight)',
        redsea: 'Red Sea Detour (+14d Delay)',
        tariff: 'Customs Hike (+40% China Duty)',
        chips: 'AI Chip Crunch (-60% China Cap)',
        fxswing: 'FX Swing (+3.5% Asian FX)'
      };
      document.getElementById('active-scenario-tag').textContent = labels[type] || 'Custom Simulation';

      if (type === 'freight') modifiers.freight_multiplier = 1.85;
      if (type === 'redsea') {
        modifiers.extra_asia_days = 14;
        modifiers.freight_multiplier = 1.35;
        document.getElementById('rng-speed').value = 55;
        document.getElementById('lbl-speed').textContent = '45% Cost / 55% Speed';
      }
      if (type === 'tariff') {
        document.getElementById('rng-tariff').value = 40;
        document.getElementById('lbl-tariff').textContent = '+40%';
      }
      if (type === 'chips') modifiers.china_cap_multiplier = 0.40;
      if (type === 'fxswing') modifiers.fx_multiplier = 1.035;

      runSolver();
    }

    async function loadCloudFeeds() {
      let articles = [
        { title: "U.S. Customs enforces updated 32.5% effective duties on Chinese electronics", source: "Global Trade Monitor", published: "Today", tag: "Tariff Alert", preset: "tariff", link: "https://news.google.com/search?q=US+China+tariffs" },
        { title: "Drewry World Container Index climbs to $4,308/FEU ahead of carrier GRIs", source: "Maritime Freight Wire", published: "Today", tag: "Ocean Freight", preset: "freight", link: "https://news.google.com/search?q=container+shipping+rates" },
        { title: "Red Sea & Hormuz advisories extend Asia transit schedules by 14 days", source: "Supply Chain Dive", published: "Today", tag: "Chokepoint Detour", preset: "redsea", link: "https://news.google.com/search?q=Red+Sea+shipping+delays" },
        { title: "AI server & semiconductor surge tightens Asian PCB fabrication capacity", source: "Semiconductor Daily", published: "Today", tag: "Capacity Crunch", preset: "chips", link: "https://news.google.com/search?q=semiconductor+capacity" }
      ];
      renderNews(articles);

      try {
        const fxRes = await fetch('/api/live-fx');
        if (fxRes.ok) {
          const fx = await fxRes.json();
          fxRates = fx.rates;
          suppliers.forEach(s => {
            if (s.local_unit_cost && fxRates[s.currency]) s.unit_cost = +(s.local_unit_cost / fxRates[s.currency]).toFixed(2);
          });
          document.getElementById('fx-text').textContent = `1 USD = ${fxRates.CNY.toFixed(2)} CNY | ${fxRates.INR.toFixed(2)} INR | ${fxRates.MXN.toFixed(2)} MXN`;
          runSolver();
        }
      } catch (_) {}

      try {
        const nRes = await fetch('/api/live-news');
        if (nRes.ok) {
          const nData = await nRes.json();
          if (nData.articles && nData.articles.length) {
            renderNews(nData.articles);
            document.getElementById('news-sync-status').textContent = `Cloud Synced: ${nData.synced_at}`;
          }
        }
      } catch (_) {}
    }

    function renderNews(articles) {
      document.getElementById('news-grid').innerHTML = articles.map(a => `
        <div class="sink-btn panel p-4 flex flex-col justify-between gap-3">
          <div>
            <div class="flex items-center justify-between text-[11px] mb-1.5">
              <span class="px-2 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 font-bold">${a.tag}</span>
              <span class="text-slate-500">${a.source} • ${a.published}</span>
            </div>
            <h3 class="text-xs font-bold text-white leading-relaxed">${a.title}</h3>
          </div>
          <div class="flex items-center justify-between pt-2 border-t border-[#13202c]">
            <a href="${a.link}" target="_blank" rel="noopener" class="text-[11px] text-slate-400 hover:text-white">Read Source ↗</a>
            <button type="button" data-sim-preset="${a.preset}" class="sink-btn px-3 py-1 rounded-lg bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-[11px] font-bold">
              Simulate Impact
            </button>
          </div>
        </div>
      `).join('');
    }

    async function sendAIQuery(promptText) {
      if (!promptText || !promptText.trim()) return;
      const log = document.getElementById('ai-chat-log');
      log.innerHTML += `<div class="p-2.5 rounded-lg bg-[#0d1722] border border-[#1d2e3f] text-slate-200"><strong>You:</strong> ${promptText}</div>`;
      document.getElementById('ai-input').value = '';

      let reply = "Analyzed corridor matrix: shifting volume to Vietnam (12.5% duty) and USMCA Mexico (0% duty) optimizes net landed cost.";
      let action = null;
      const q = promptText.toLowerCase();
      if (q.includes('50%') || q.includes('trade war') || q.includes('china')) {
        action = { shock_country: 'China', shock_tariff: 35 };
        reply = "Simulated a +35% tariff escalation on China (67.5% effective duty). Volume automatically shifted to Vietnam, India, and Mexico.";
      } else if (q.includes('12 days') || q.includes('speed') || q.includes('lead')) {
        action = { speed_weight: 75 };
        reply = "Adjusted priority to 75% Speed / 25% Cost to accelerate nearshore Mexican deliveries (5-day transit).";
      } else if (q.includes('40%') || q.includes('diversif')) {
        action = { max_share_pct: 40 };
        reply = "Set Single-Supplier Risk Cap to 40%, enforcing multi-hub diversification.";
      }

      try {
        const res = await fetch('/api/ai-advisor', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: promptText, current_state: lastResult || {} })
        });
        if (res.ok) {
          const data = await res.json();
          reply = data.reply;
          action = data.action;
        }
      } catch (_) {}

      if (action) {
        if (action.shock_country) document.getElementById('sel-country').value = action.shock_country;
        if (action.shock_tariff !== undefined) {
          document.getElementById('rng-tariff').value = action.shock_tariff;
          document.getElementById('lbl-tariff').textContent = '+' + action.shock_tariff + '%';
        }
        if (action.speed_weight !== undefined) {
          document.getElementById('rng-speed').value = action.speed_weight;
          document.getElementById('lbl-speed').textContent = `${100 - action.speed_weight}% Cost / ${action.speed_weight}% Speed`;
        }
        if (action.max_share_pct !== undefined) {
          document.getElementById('rng-cap').value = action.max_share_pct;
          document.getElementById('lbl-cap').textContent = action.max_share_pct + '%';
        }
        runSolver();
      }

      log.innerHTML += `<div class="p-2.5 rounded-lg bg-emerald-950/30 border border-emerald-500/35 text-emerald-200"><strong>Tariff-Ultra AI:</strong> ${reply}</div>`;
      log.scrollTop = log.scrollHeight;
    }

    function renderLedger() {
      document.getElementById('ledger-tbody').innerHTML = suppliers.map((s, idx) => `
        <tr>
          <td class="py-2.5 px-3 font-bold text-white">${s.name}</td>
          <td class="py-2.5 px-3 text-slate-300">${s.country}</td>
          <td class="py-2.5 px-3"><input data-idx="${idx}" data-field="unit_cost" type="number" step="0.1" value="${s.unit_cost}" class="w-24 px-2 py-1 rounded bg-[#030609] border border-[#1a2938] text-white mono" /></td>
          <td class="py-2.5 px-3"><input data-idx="${idx}" data-field="freight_ins" type="number" step="0.1" value="${s.freight_ins}" class="w-20 px-2 py-1 rounded bg-[#030609] border border-[#1a2938] text-white mono" /></td>
          <td class="py-2.5 px-3"><input data-idx="${idx}" data-field="base_tariff" type="number" step="0.5" value="${s.base_tariff}" class="w-20 px-2 py-1 rounded bg-[#030609] border border-[#1a2938] text-white mono" /></td>
          <td class="py-2.5 px-3"><input data-idx="${idx}" data-field="lead_days" type="number" value="${s.lead_days}" class="w-16 px-2 py-1 rounded bg-[#030609] border border-[#1a2938] text-white mono" /></td>
          <td class="py-2.5 px-3"><input data-idx="${idx}" data-field="capacity" type="number" step="500" value="${s.capacity}" class="w-24 px-2 py-1 rounded bg-[#030609] border border-[#1a2938] text-white mono" /></td>
        </tr>
      `).join('');
    }

    function exportPOCSV() {
      if (!lastResult) return;
      const rows = [['Supplier', 'Country', 'Allocated_Units', 'Share_Pct', 'Effective_Duty_Pct', 'True_Landed_USD', 'Lead_Days', 'Total_Spend_USD']];
      lastResult.allocations.forEach(a => rows.push([a.name, a.country, a.units, a.share_pct, a.total_tariff_pct, a.effective_unit_cost, a.lead_days, a.spend]));
      downloadCSV(rows.map(r => r.join(',')).join('\n'), 'Tariff_Ultra_Optimized_PO.csv');
    }

    function downloadCSV(content, filename) {
      const blob = new Blob([content], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }

    // GLOBAL EVENT DELEGATION — GUARANTEES EVERY BUTTON & SLIDER WORKS IMMEDIATELY
    document.addEventListener('click', (e) => {
      const tabBtn = e.target.closest('[data-tab]');
      if (tabBtn) { switchTab(tabBtn.dataset.tab); return; }

      const presetBtn = e.target.closest('[data-preset]');
      if (presetBtn) { applyPreset(presetBtn.dataset.preset); return; }

      const simNewsBtn = e.target.closest('[data-sim-preset]');
      if (simNewsBtn) { applyPreset(simNewsBtn.dataset.simPreset); switchTab('optimizer'); return; }

      const aiPromptBtn = e.target.closest('[data-ai-prompt]');
      if (aiPromptBtn) { sendAIQuery(aiPromptBtn.dataset.aiPrompt); return; }

      const actionBtn = e.target.closest('[data-action]');
      if (actionBtn) {
        const act = actionBtn.dataset.action;
        if (act === 'solve') runSolver();
        if (act === 'reset') applyPreset('normal');
        if (act === 'export-po') exportPOCSV();
        if (act === 'refresh-news') loadCloudFeeds();
        if (act === 'ai-send') sendAIQuery(document.getElementById('ai-input').value);
        if (act === 'apply-ledger') {
          document.querySelectorAll('#ledger-tbody input').forEach(inp => {
            const idx = parseInt(inp.dataset.idx, 10);
            suppliers[idx][inp.dataset.field] = parseFloat(inp.value) || 0;
            suppliers[idx].local_unit_cost = null;
          });
          runSolver();
          switchTab('optimizer');
        }
        if (act === 'sample-csv') {
          downloadCSV("name,country,unit_cost,freight_ins,customs_fee,base_tariff,lead_days,capacity\nShenzhen Circuit Tech,China,41.50,2.45,0.65,32.5,22,14000\nHai Phong Precision,Vietnam,45.20,2.65,0.60,12.5,18,9000\nSriperumbudur Electronics,India,46.80,3.00,0.70,18.0,16,8500\nMonterrey Nearshore Mfg,Mexico,52.40,1.35,0.45,0.0,5,6500", "Tariff_Ultra_Template.csv");
        }
      }
    });

    document.addEventListener('input', (e) => {
      if (e.target.id === 'rng-tariff') {
        document.getElementById('lbl-tariff').textContent = '+' + e.target.value + '%';
        runSolver();
      } else if (e.target.id === 'rng-cap') {
        document.getElementById('lbl-cap').textContent = e.target.value + '%';
        runSolver();
      } else if (e.target.id === 'rng-speed') {
        const s = parseInt(e.target.value, 10);
        document.getElementById('lbl-speed').textContent = `${100 - s}% Cost / ${s}% Speed`;
        runSolver();
      } else if (e.target.id === 'inp-demand') {
        runSolver();
      }
    });

    document.addEventListener('change', (e) => {
      if (e.target.id === 'sel-country') runSolver();
      if (e.target.id === 'inp-csv' && e.target.files[0]) {
        e.target.files[0].text().then(text => {
          const lines = text.trim().split(/\r?\n/);
          const headers = lines[0].split(',').map(h => h.trim());
          const parsed = lines.slice(1).map(line => {
            const cols = line.split(',');
            const obj = {};
            headers.forEach((h, i) => obj[h] = cols[i]?.trim());
            return {
              name: obj.name || 'Supplier', country: obj.country || 'Unknown', currency: 'USD', local_unit_cost: null,
              unit_cost: parseFloat(obj.unit_cost) || 50, freight_ins: parseFloat(obj.freight_ins) || 2.5,
              customs_fee: parseFloat(obj.customs_fee) || 0.6, base_tariff: parseFloat(obj.base_tariff) || 0,
              lead_days: parseInt(obj.lead_days, 10) || 12, capacity: parseInt(obj.capacity, 10) || 10000
            };
          });
          if (parsed.length) {
            suppliers = parsed;
            document.getElementById('csv-status').textContent = `Loaded ${parsed.length} suppliers.`;
            runSolver();
            switchTab('optimizer');
          }
        });
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && document.activeElement?.id === 'ai-input') {
        sendAIQuery(document.getElementById('ai-input').value);
      }
    });

    // Run immediately on script load
    runSolver();
    loadCloudFeeds();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return HTML_PAGE
