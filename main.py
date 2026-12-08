import csv
import io
import os
from typing import List, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from scipy.optimize import linprog

app = FastAPI(title="TariffShield Enterprise Optimization Engine", version="2.0.0")

# =====================================================================
# DATA MODELS
# =====================================================================
class SupplierNode(BaseModel):
    id: str
    name: str
    country: str
    unit_cost_usd: float
    base_tariff_pct: float
    max_monthly_capacity: int
    lead_time_days: float
    corridor: str  # e.g., "SUEZ", "PACIFIC", "NEARSHORE_RAIL"

class SimulationRequest(BaseModel):
    monthly_demand_units: int = 10000
    extra_tariff_country: Optional[str] = None
    extra_tariff_pct: float = 0.0
    blocked_corridor: Optional[str] = None
    lead_time_penalty_usd_per_day: float = 0.45
    suppliers: List[SupplierNode]

# Default Enterprise Dataset (Replaceable via UI or CSV Upload)
DEFAULT_SUPPLIERS = [
    SupplierNode(
        id="SUP-CN", name="Shenzhen Precision Mfg", country="China",
        unit_cost_usd=18.50, base_tariff_pct=7.5, max_monthly_capacity=12000,
        lead_time_days=22.0, corridor="SUEZ"
    ),
    SupplierNode(
        id="SUP-VN", name="Hai Phong Electronics", country="Vietnam",
        unit_cost_usd=20.20, base_tariff_pct=2.5, max_monthly_capacity=7500,
        lead_time_days=24.0, corridor="PACIFIC"
    ),
    SupplierNode(
        id="SUP-IN", name="Chennai Industrial Hub", country="India",
        unit_cost_usd=19.80, base_tariff_pct=3.0, max_monthly_capacity=6500,
        lead_time_days=26.0, corridor="SUEZ"
    ),
    SupplierNode(
        id="SUP-MX", name="Monterrey Nearshore", country="Mexico",
        unit_cost_usd=22.90, base_tariff_pct=0.0, max_monthly_capacity=6000,
        lead_time_days=5.0, corridor="NEARSHORE_RAIL"
    ),
]

# =====================================================================
# LINEAR PROGRAMMING LANDED-COST & ROUTING OPTIMIZER
# =====================================================================
def solve_optimal_allocation(req: SimulationRequest):
    suppliers = req.suppliers
    n = len(suppliers)
    if n == 0:
        raise HTTPException(status_code=400, detail="At least one supplier is required.")

    c_objective = []
    bounds = []
    effective_details = []

    for s in suppliers:
        # Check if corridor is blocked
        is_blocked = (req.blocked_corridor and s.corridor.upper() == req.blocked_corridor.upper())
        applied_tariff = s.base_tariff_pct
        if req.extra_tariff_country and s.country.lower() == req.extra_tariff_country.lower():
            applied_tariff += req.extra_tariff_pct

        landed_unit_cost = s.unit_cost_usd * (1.0 + applied_tariff / 100.0)
        risk_adjusted_cost = landed_unit_cost + (s.lead_time_days * req.lead_time_penalty_usd_per_day)

        c_objective.append(risk_adjusted_cost)
        bounds.append((0, 0 if is_blocked else s.max_monthly_capacity))
        effective_details.append({
            "supplier": s,
            "is_blocked": is_blocked,
            "applied_tariff_pct": round(applied_tariff, 2),
            "landed_unit_cost": round(landed_unit_cost, 2)
        })

    # Constraint: sum(allocated_units) == monthly_demand_units
    A_eq = [[1.0] * n]
    b_eq = [float(req.monthly_demand_units)]

    res = linprog(c=c_objective, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success:
        total_avail = sum(b[1] for b in bounds)
        return {
            "feasible": False,
            "error": f"Infeasible demand ({req.monthly_demand_units:,} units) vs available unblocked capacity ({int(total_avail):,} units). Add backup capacity or reduce demand.",
            "allocations": [],
            "summary": None
        }

    allocations = []
    total_landed_spend = 0.0
    total_tariff_paid = 0.0
    weighted_lead_time = 0.0

    # Calculate naive single-source baseline (buying 100% from lowest base-cost supplier)
    cheapest_base = min(effective_details, key=lambda x: x["supplier"].unit_cost_usd)
    naive_unit_cost = cheapest_base["landed_unit_cost"]
    naive_total_spend = naive_unit_cost * req.monthly_demand_units

    for idx, units in enumerate(res.x):
        info = effective_details[idx]
        s = info["supplier"]
        u_round = round(float(units), 1)
        share_pct = round((u_round / req.monthly_demand_units) * 100.0, 1)
        spend = u_round * info["landed_unit_cost"]
        tariff_usd = u_round * s.unit_cost_usd * (info["applied_tariff_pct"] / 100.0)

        total_landed_spend += spend
        total_tariff_paid += tariff_usd
        weighted_lead_time += (u_round / req.monthly_demand_units) * s.lead_time_days

        status = "BLOCKED" if info["is_blocked"] else ("ACTIVE" if u_round > 0 else "STANDBY")
        allocations.append({
            "id": s.id,
            "name": s.name,
            "country": s.country,
            "corridor": s.corridor,
            "status": status,
            "allocated_units": int(round(u_round)),
            "share_pct": share_pct,
            "applied_tariff_pct": info["applied_tariff_pct"],
            "landed_unit_cost": info["landed_unit_cost"],
            "total_spend_usd": round(spend, 2),
            "lead_time_days": s.lead_time_days
        })

    monthly_savings = max(0.0, naive_total_spend - total_landed_spend)
    blended_tariff_pct = (total_tariff_paid / max(1.0, total_landed_spend - total_tariff_paid)) * 100.0

    return {
        "feasible": True,
        "allocations": allocations,
        "summary": {
            "total_landed_spend_usd": round(total_landed_spend, 2),
            "monthly_savings_vs_naive_usd": round(monthly_savings, 2),
            "annualized_savings_usd": round(monthly_savings * 12.0, 2),
            "blended_tariff_pct": round(blended_tariff_pct, 2),
            "avg_lead_time_days": round(weighted_lead_time, 1),
            "naive_baseline_spend_usd": round(naive_total_spend, 2)
        }
    }

# =====================================================================
# API ENDPOINTS
# =====================================================================
@app.get("/api/defaults")
async def get_defaults():
    return {"suppliers": [s.model_dump() for s in DEFAULT_SUPPLIERS]}

@app.post("/api/optimize")
async def run_optimization(req: SimulationRequest):
    return solve_optimal_allocation(req)

@app.post("/api/upload-csv")
async def upload_suppliers_csv(file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    parsed = []
    try:
        for idx, row in enumerate(reader):
            parsed.append(SupplierNode(
                id=row.get("id") or f"SUP-{idx+1}",
                name=row["name"].strip(),
                country=row["country"].strip(),
                unit_cost_usd=float(row["unit_cost_usd"]),
                base_tariff_pct=float(row.get("base_tariff_pct", 0.0)),
                max_monthly_capacity=int(row["max_monthly_capacity"]),
                lead_time_days=float(row.get("lead_time_days", 14.0)),
                corridor=row.get("corridor", "PACIFIC").strip().upper()
            ))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}")
    return {"suppliers": [s.model_dump() for s in parsed]}

@app.get("/")
async def web_app():
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TariffShield Enterprise // Supply Chain Optimization Platform</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: #070b14; color: #e2e8f0; font-family: system-ui, -apple-system, sans-serif; padding: 24px; }
        .top { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #1e293b; padding-bottom: 14px; margin-bottom: 20px; flex-wrap: wrap; gap: 10px; }
        .pill { background: #065f46; color: #a7f3d0; font-size: 11px; font-weight: 700; padding: 5px 12px; border-radius: 999px; }
        .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
        @media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, 1fr); } .grid { grid-template-columns: 1fr !important; } }
        .kpi { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 16px; }
        .kpi-lbl { font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
        .kpi-num { font-size: 24px; font-weight: 700; margin-top: 6px; }
        .grid { display: grid; grid-template-columns: 360px 1fr; gap: 18px; }
        .panel { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 18px; }
        .ptitle { font-size: 13px; font-weight: 700; text-transform: uppercase; color: #cbd5e1; margin-bottom: 14px; }
        label { display: block; font-size: 12px; color: #94a3b8; margin-bottom: 5px; margin-top: 12px; }
        input, select { width: 100%; padding: 9px 10px; background: #070b14; border: 1px solid #334155; border-radius: 6px; color: #f8fafc; font-size: 13px; }
        button { width: 100%; padding: 11px; margin-top: 14px; border: none; border-radius: 6px; font-weight: 700; font-size: 13px; cursor: pointer; background: #0284c7; color: #fff; }
        button:hover { background: #0369a1; }
        .btn-sec { background: #1e293b; border: 1px solid #334155; color: #e2e8f0; margin-top: 8px; }
        table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
        th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #1e293b; }
        th { color: #64748b; font-size: 11px; text-transform: uppercase; }
        .st { padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; }
        .st-ACTIVE { background: #064e3b; color: #34d399; }
        .st-STANDBY { background: #1e293b; color: #94a3b8; }
        .st-BLOCKED { background: #450a0a; color: #fca5a5; }
        .bar-bg { width: 100%; height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 4px; }
        .bar-fill { height: 100%; background: #10b981; }
        .err { background: #450a0a; border: 1px solid #ef4444; color: #fecaca; padding: 12px; border-radius: 6px; margin-bottom: 14px; display: none; font-size: 13px; }
    </style>
</head>
<body>
    <div class="top">
        <div>
            <h2 style="font-size: 19px;">TARIFFSHIELD ENTERPRISE // LANDED-COST & ROUTING SOLVER</h2>
            <p style="font-size: 12px; color: #64748b;">Linear Programming Supply Optimizer (HiGHS Solver) • Custom BOM CSV Ingestion</p>
        </div>
        <span class="pill">PRODUCTION ENGINE v2.0</span>
    </div>

    <div id="err-box" class="err"></div>

    <div class="kpis">
        <div class="kpi">
            <div class="kpi-lbl">Annualized Margin Saved</div>
            <div id="k-annual" class="kpi-num" style="color: #34d399;">$0</div>
        </div>
        <div class="kpi">
            <div class="kpi-lbl">Optimized Monthly Spend</div>
            <div id="k-spend" class="kpi-num" style="color: #38bdf8;">$0</div>
        </div>
        <div class="kpi">
            <div class="kpi-lbl">Blended Tariff Exposure</div>
            <div id="k-tariff" class="kpi-num" style="color: #fbbf24;">0.0%</div>
        </div>
        <div class="kpi">
            <div class="kpi-lbl">Weighted Lead Time</div>
            <div id="k-lead" class="kpi-num" style="color: #a855f7;">0.0 days</div>
        </div>
    </div>

    <div class="grid">
        <div class="panel">
            <div class="ptitle">Scenario & Shock Parameters</div>

            <label>Monthly Order Demand (Units)</label>
            <input type="number" id="demand" value="10000" min="100" step="500">

            <label>Target Country for Sudden Tariff Shock</label>
            <select id="shock-country">
                <option value="">None (Baseline Tariffs)</option>
                <option value="China" selected>China</option>
                <option value="Vietnam">Vietnam</option>
                <option value="India">India</option>
                <option value="Mexico">Mexico</option>
            </select>

            <label>Additional Tariff Spike (%)</label>
            <input type="number" id="shock-pct" value="35" min="0" max="200" step="5">

            <label>Blocked Transit Corridor</label>
            <select id="blocked-corridor">
                <option value="">None (All Lanes Open)</option>
                <option value="SUEZ">Suez / Red Sea Maritime Lane</option>
                <option value="PACIFIC">Trans-Pacific Shipping Lane</option>
                <option value="NEARSHORE_RAIL">North America Rail Bridge</option>
            </select>

            <button onclick="runSolver()">Run Mathematical Optimization</button>

            <label style="margin-top: 18px;">Import Custom Supplier CSV</label>
            <input type="file" id="csv-file" accept=".csv" onchange="uploadCSV()">
            <button class="btn-sec" onclick="downloadSampleCSV()">Download Sample Supplier CSV</button>
        </div>

        <div class="panel">
            <div class="ptitle">Optimal Supplier Allocation & Landed Cost Breakdown</div>
            <div style="overflow-x: auto;">
                <table>
                    <thead>
                        <tr>
                            <th>Supplier</th>
                            <th>Country / Lane</th>
                            <th>Status</th>
                            <th>Tariff</th>
                            <th>Landed / Unit</th>
                            <th>Optimal Volume</th>
                            <th>Total Spend</th>
                        </tr>
                    </thead>
                    <tbody id="alloc-body"></tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        let suppliers = [];

        async function init() {
            const res = await fetch('/api/defaults');
            const data = await res.json();
            suppliers = data.suppliers;
            runSolver();
        }

        async function runSolver() {
            const payload = {
                monthly_demand_units: parseInt(document.getElementById('demand').value) || 10000,
                extra_tariff_country: document.getElementById('shock-country').value || null,
                extra_tariff_pct: parseFloat(document.getElementById('shock-pct').value) || 0,
                blocked_corridor: document.getElementById('blocked-corridor').value || null,
                suppliers: suppliers
            };

            const res = await fetch('/api/optimize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const out = await res.json();
            const errBox = document.getElementById('err-box');

            if (!out.feasible) {
                errBox.style.display = 'block';
                errBox.innerText = out.error;
                return;
            }
            errBox.style.display = 'none';

            document.getElementById('k-annual').innerText = '$' + out.summary.annualized_savings_usd.toLocaleString();
            document.getElementById('k-spend').innerText = '$' + out.summary.total_landed_spend_usd.toLocaleString();
            document.getElementById('k-tariff').innerText = out.summary.blended_tariff_pct.toFixed(1) + '%';
            document.getElementById('k-lead').innerText = out.summary.avg_lead_time_days.toFixed(1) + ' days';

            document.getElementById('alloc-body').innerHTML = out.allocations.map(a => `
                <tr>
                    <td><strong>${a.name}</strong><div style="font-size:11px; color:#64748b;">${a.id}</div></td>
                    <td>${a.country}<div style="font-size:11px; color:#64748b;">${a.corridor}</div></td>
                    <td><span class="st st-${a.status}">${a.status}</span></td>
                    <td>${a.applied_tariff_pct}%</td>
                    <td>$${a.landed_unit_cost.toFixed(2)}</td>
                    <td style="min-width:130px;">
                        <strong>${a.allocated_units.toLocaleString()}</strong> (${a.share_pct}%)
                        <div class="bar-bg"><div class="bar-fill" style="width:${a.share_pct}%"></div></div>
                    </td>
                    <td>$${a.total_spend_usd.toLocaleString()}</td>
                </tr>
            `).join('');
        }

        async function uploadCSV() {
            const input = document.getElementById('csv-file');
            if (!input.files.length) return;
            const form = new FormData();
            form.append('file', input.files[0]);
            const res = await fetch('/api/upload-csv', { method: 'POST', body: form });
            if (res.ok) {
                const data = await res.json();
                suppliers = data.suppliers;
                runSolver();
            } else {
                const err = await res.json();
                alert(err.detail);
            }
        }

        function downloadSampleCSV() {
            const csv = [
                "id,name,country,unit_cost_usd,base_tariff_pct,max_monthly_capacity,lead_time_days,corridor",
                "SUP-CN,Shenzhen Precision Mfg,China,18.50,7.5,12000,22,SUEZ",
                "SUP-VN,Hai Phong Electronics,Vietnam,20.20,2.5,7500,24,PACIFIC",
                "SUP-IN,Chennai Industrial Hub,India,19.80,3.0,6500,26,SUEZ",
                "SUP-MX,Monterrey Nearshore,Mexico,22.90,0.0,6000,5,NEARSHORE_RAIL"
            ].join("\\n");
            const blob = new Blob([csv], { type: 'text/csv' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'tariffshield_suppliers_template.csv';
            a.click();
        }

        init();
    </script>
</body>
</html>""")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)