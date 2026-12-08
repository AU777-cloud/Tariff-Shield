import io
import csv
import numpy as np
from scipy.optimize import linprog
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="Tariff-Ultra | Autonomous Supply-Chain Optimizer")

DEFAULT_SUPPLIERS = [
    {"name": "Shenzhen Electronics (China)", "country": "China", "unit_cost": 42.0, "base_tariff": 5.0, "lead_days": 18, "capacity": 12000},
    {"name": "Hai Phong Components (Vietnam)", "country": "Vietnam", "unit_cost": 46.5, "base_tariff": 0.0, "lead_days": 14, "capacity": 8500},
    {"name": "Chennai Precision Mfg (India)", "country": "India", "unit_cost": 48.0, "base_tariff": 0.0, "lead_days": 10, "capacity": 7500},
    {"name": "Monterrey Industrial (Mexico)", "country": "Mexico", "unit_cost": 52.0, "base_tariff": 0.0, "lead_days": 6, "capacity": 6000},
]


class Supplier(BaseModel):
    name: str
    country: str
    unit_cost: float
    base_tariff: float
    lead_days: int
    capacity: int


class OptimizeRequest(BaseModel):
    demand: int = 15000
    shock_country: str = "China"
    shock_tariff: float = 35.0
    max_share_pct: float = 60.0
    speed_weight: float = 0.2
    suppliers: Optional[List[Supplier]] = None


def run_optimization(req: OptimizeRequest):
    suppliers = [s.model_dump() for s in req.suppliers] if req.suppliers else [dict(s) for s in DEFAULT_SUPPLIERS]
    n = len(suppliers)
    demand = max(1, req.demand)

    # Calculate effective landed cost per unit after tariff shock
    landed_costs = []
    for s in suppliers:
        extra_tariff = req.shock_tariff if s["country"].lower() == req.shock_country.lower() else 0.0
        total_tariff_pct = s["base_tariff"] + extra_tariff
        effective_cost = s["unit_cost"] * (1.0 + total_tariff_pct / 100.0)
        s["total_tariff_pct"] = round(total_tariff_pct, 2)
        s["effective_unit_cost"] = round(effective_cost, 2)
        landed_costs.append(effective_cost)

    # Baseline ("Do Nothing") cost: greedily buy from cheapest pre-shock suppliers
    pre_shock_sorted = sorted(
        suppliers,
        key=lambda x: x["unit_cost"] * (1.0 + x["base_tariff"] / 100.0)
    )
    rem_baseline = demand
    baseline_cost_after_shock = 0.0
    for s in pre_shock_sorted:
        take = min(rem_baseline, s["capacity"])
        baseline_cost_after_shock += take * s["effective_unit_cost"]
        rem_baseline -= take

    # Multi-objective weights: blend normalized landed cost and lead-time penalty
    max_cost = max(landed_costs) or 1.0
    max_days = max(s["lead_days"] for s in suppliers) or 1.0
    w_speed = min(max(req.speed_weight, 0.0), 1.0)
    w_cost = 1.0 - w_speed

    c = [
        w_cost * (s["effective_unit_cost"] / max_cost) + w_speed * (s["lead_days"] / max_days)
        for s in suppliers
    ]

    # Equality constraint: sum(x_i) == demand
    A_eq = [[1.0] * n]
    b_eq = [float(demand)]

    # Single-supplier diversification cap (e.g., max 60% of total demand per supplier)
    cap_ratio = min(max(req.max_share_pct, 10.0), 100.0) / 100.0
    max_per_supplier = demand * cap_ratio
    bounds = [(0, min(s["capacity"], max_per_supplier)) for s in suppliers]

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    # Fallback if diversification cap is too tight for available capacity
    relaxed_cap = False
    if not res.success:
        relaxed_cap = True
        bounds = [(0, s["capacity"]) for s in suppliers]
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success:
        return {
            "success": False,
            "error": "Total supplier capacity is lower than required demand. Reduce demand or increase supplier capacities."
        }

    allocations = []
    optimized_total_cost = 0.0
    weighted_lead_days = 0.0

    for idx, s in enumerate(suppliers):
        units = int(round(res.x[idx]))
        spend = units * s["effective_unit_cost"]
        optimized_total_cost += spend
        weighted_lead_days += units * s["lead_days"]
        allocations.append({
            "name": s["name"],
            "country": s["country"],
            "units": units,
            "share_pct": round((units / demand) * 100.0, 1),
            "effective_unit_cost": s["effective_unit_cost"],
            "total_tariff_pct": s["total_tariff_pct"],
            "lead_days": s["lead_days"],
            "capacity": s["capacity"],
            "spend": round(spend, 2),
        })

    savings = max(0.0, baseline_cost_after_shock - optimized_total_cost)
    savings_pct = (savings / baseline_cost_after_shock * 100.0) if baseline_cost_after_shock > 0 else 0.0
    avg_lead_days = round(weighted_lead_days / demand, 1)

    return {
        "success": True,
        "demand": demand,
        "baseline_cost": round(baseline_cost_after_shock, 2),
        "optimized_cost": round(optimized_total_cost, 2),
        "savings": round(savings, 2),
        "savings_pct": round(savings_pct, 1),
        "avg_lead_days": avg_lead_days,
        "relaxed_cap": relaxed_cap,
        "allocations": allocations,
    }


@app.post("/api/optimize")
async def api_optimize(req: OptimizeRequest):
    return JSONResponse(run_optimization(req))


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    content = (await file.read()).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))
    parsed = []
    for row in reader:
        parsed.append({
            "name": row.get("name") or row.get("Supplier") or "Custom Supplier",
            "country": row.get("country") or row.get("Country") or "Unknown",
            "unit_cost": float(row.get("unit_cost") or row.get("UnitCost") or 50.0),
            "base_tariff": float(row.get("base_tariff") or row.get("Tariff") or 0.0),
            "lead_days": int(float(row.get("lead_days") or row.get("LeadDays") or 12)),
            "capacity": int(float(row.get("capacity") or row.get("Capacity") or 10000)),
        })
    return JSONResponse({"suppliers": parsed})


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Tariff-Ultra | Supply-Chain Rerouting Engine</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --accent: #10b981;
      --accent-dark: #059669;
      --danger: #ef4444;
      --blue: #3b82f6;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1120px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.75rem; display: flex; align-items: center; gap: 10px; }
    .badge { background: rgba(16,185,129,0.15); color: var(--accent); border: 1px solid rgba(16,185,129,0.4); font-size: 0.75rem; padding: 3px 10px; border-radius: 999px; }
    .subtitle { color: var(--muted); margin: 4px 0 0; font-size: 0.95rem; }
    .grid { display: grid; grid-template-columns: 360px 1fr; gap: 20px; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
    .card h2 { margin: 0 0 14px; font-size: 1.05rem; color: #e5e7eb; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 5px; margin-top: 12px; }
    input, select { width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid #374151; background: #0f172a; color: var(--text); font-size: 0.95rem; }
    input[type="range"] { padding: 0; accent-color: var(--accent); }
    .btn { width: 100%; margin-top: 18px; padding: 12px; border: none; border-radius: 8px; background: var(--accent); color: #052e16; font-weight: 700; font-size: 0.95rem; cursor: pointer; }
    .btn:hover { background: var(--accent-dark); color: white; }
    .btn-secondary { background: #1f2937; color: var(--text); margin-top: 10px; font-weight: 600; }
    .btn-secondary:hover { background: #374151; }
    .kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px; }
    @media (max-width: 600px) { .kpi-row { grid-template-columns: 1fr; } }
    .kpi { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.45rem; font-weight: 800; margin-top: 4px; }
    .green { color: var(--accent); }
    .red { color: var(--danger); }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; margin-top: 10px; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 0.8rem; }
    .bar-wrap { background: #1f2937; border-radius: 999px; height: 10px; width: 100%; overflow: hidden; margin-top: 4px; }
    .bar-fill { background: var(--accent); height: 100%; transition: width 0.35s ease; }
    .note { font-size: 0.82rem; color: var(--muted); margin-top: 12px; line-height: 1.45; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Tariff-Ultra <span class="badge">SciPy Linear Programming Engine</span></h1>
        <p class="subtitle">Real-time landed-cost optimizer, tariff shock simulator & supplier diversification engine</p>
      </div>
    </header>

    <div class="grid">
      <div class="card">
        <h2>1. Shock & Policy Controls</h2>
        <label>Total Order Demand (Units)</label>
        <input type="number" id="demand" value="15000" min="100" step="500" />

        <label>Target Country for Tariff Shock</label>
        <select id="shock_country">
          <option value="China" selected>China</option>
          <option value="Vietnam">Vietnam</option>
          <option value="India">India</option>
          <option value="Mexico">Mexico</option>
        </select>

        <label>Additional Tariff Spike: <strong id="tariff_val">35%</strong></label>
        <input type="range" id="shock_tariff" min="0" max="100" value="35" oninput="document.getElementById('tariff_val').innerText = this.value + '%'" />

        <label>Single-Supplier Risk Cap: <strong id="cap_val">60%</strong></label>
        <input type="range" id="max_share_pct" min="30" max="100" value="60" oninput="document.getElementById('cap_val').innerText = this.value + '%'" />

        <label>Priority Balance: <strong id="speed_val">80% Cost / 20% Speed</strong></label>
        <input type="range" id="speed_weight" min="0" max="100" value="20" oninput="updateSpeedLabel(this.value)" />

        <button class="btn" onclick="runSolver()">Run Mathematical Optimization</button>

        <label style="margin-top:16px;">Optional: Upload Custom Suppliers (.CSV)</label>
        <input type="file" id="csv_file" accept=".csv" onchange="uploadCSV()" />
        <p class="note">CSV columns: <code>name, country, unit_cost, base_tariff, lead_days, capacity</code></p>
      </div>

      <div class="card">
        <h2>2. Savings & Optimal Order Allocation</h2>
        <div class="kpi-row">
          <div class="kpi">
            <div class="kpi-label">Unoptimized Shock Cost</div>
            <div class="kpi-value red" id="kpi_baseline">$0</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Tariff-Ultra Optimal Cost</div>
            <div class="kpi-value" id="kpi_optimal">$0</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Net Tariff Savings</div>
            <div class="kpi-value green" id="kpi_savings">$0 (0%)</div>
          </div>
        </div>

        <div id="status_msg" class="note" style="margin-bottom:10px;"></div>

        <table>
          <thead>
            <tr>
              <th>Supplier</th>
              <th>Effective Cost</th>
              <th>Lead Time</th>
              <th>Allocated Units</th>
              <th>Order Share</th>
            </tr>
          </thead>
          <tbody id="results_body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    let customSuppliers = null;

    function updateSpeedLabel(val) {
      const speed = parseInt(val, 10);
      const cost = 100 - speed;
      document.getElementById('speed_val').innerText = `${cost}% Cost / ${speed}% Speed`;
    }

    async function uploadCSV() {
      const fileInput = document.getElementById('csv_file');
      if (!fileInput.files.length) return;
      const formData = new FormData();
      formData.append('file', fileInput.files[0]);
      const res = await fetch('/api/upload-csv', { method: 'POST', body: formData });
      const data = await res.json();
      customSuppliers = data.suppliers;

      const select = document.getElementById('shock_country');
      const countries = [...new Set(customSuppliers.map(s => s.country))];
      select.innerHTML = countries.map(c => `<option value="${c}">${c}</option>`).join('');
      runSolver();
    }

    async function runSolver() {
      const payload = {
        demand: parseInt(document.getElementById('demand').value, 10) || 15000,
        shock_country: document.getElementById('shock_country').value,
        shock_tariff: parseFloat(document.getElementById('shock_tariff').value),
        max_share_pct: parseFloat(document.getElementById('max_share_pct').value),
        speed_weight: parseFloat(document.getElementById('speed_weight').value) / 100.0,
        suppliers: customSuppliers
      };

      const res = await fetch('/api/optimize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();

      if (!data.success) {
        document.getElementById('status_msg').innerHTML = `<span class="red">${data.error}</span>`;
        return;
      }

      document.getElementById('kpi_baseline').innerText = '$' + data.baseline_cost.toLocaleString();
      document.getElementById('kpi_optimal').innerText = '$' + data.optimized_cost.toLocaleString();
      document.getElementById('kpi_savings').innerText = `$${data.savings.toLocaleString()} (${data.savings_pct}%)`;

      let msg = `Average delivery lead time: <strong>${data.avg_lead_days} days</strong>.`;
      if (data.relaxed_cap) {
        msg += ` <span style="color:#fbbf24;">Note: Risk cap was automatically relaxed so total demand could be met.</span>`;
      }
      document.getElementById('status_msg').innerHTML = msg;

      const tbody = document.getElementById('results_body');
      tbody.innerHTML = data.allocations.map(a => `
        <tr>
          <td><strong>${a.name}</strong><br><span style="color:#9ca3af;font-size:0.78rem;">Tariff: ${a.total_tariff_pct}% | Cap: ${a.capacity.toLocaleString()}</span></td>
          <td>$${a.effective_unit_cost.toFixed(2)}</td>
          <td>${a.lead_days}d</td>
          <td><strong>${a.units.toLocaleString()}</strong></td>
          <td style="width:150px;">
            ${a.share_pct}%
            <div class="bar-wrap"><div class="bar-fill" style="width:${a.share_pct}%"></div></div>
          </td>
        </tr>
      `).join('');
    }

    window.onload = runSolver;
  </script>
</body>
</html>
"""
