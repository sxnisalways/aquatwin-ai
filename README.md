# AquaTwin AI (V1 Foundation)

Water-side Environmental Engineering portfolio web application built with **Next.js (App Router)**, **TypeScript**, and **Tailwind CSS** — designed for zero-cost deployment on **Vercel Free Tier**.

> **Data Transparency Notice:** All calculations in V1 use standard engineering equations (Metcalf & Eddy, *Wastewater Engineering: Treatment and Resource Recovery*, 5th Ed.) and synthetic benchmark/simulator parameters only. **This app does NOT contain or represent live data from any real industrial factory in Thailand.**

## V1 Features (TASK-001)

- **Activated Sludge Sizing Calculator** (`src/lib/engineering/activatedSludge.ts`)
  - Computes aeration tank volume (`V`), `HRT`, `SRT/MCRT`, `F/M` ratio, `OLR`, biomass wasted (`P_x,vss`), `RAS` recycle ratio (`R`) & flow (`Q_r`), and theoretical carbonaceous oxygen demand (`O2`).
  - Every variable documents its exact SI engineering unit.
- **Thai Effluent Standard Compliance Checker** (`src/lib/regulations/thaiLaw2560.ts`)
  - **Mode 1 (`factory_2560`):** Ministry of Industry Notification B.E. 2560 (`BOD <= 20`, `COD <= 120`, `TSS <= 50`, `TKN <= 100`, `Oil & Grease <= 5 mg/L`, `pH 5.5–9.0`, `Temp <= 40°C`).
  - **Mode 2 (`industrial_estate`):** Industrial Estate Central WWTP pretreatment acceptance benchmark (verify against each estate's official permit before regulatory filing).
- **Pure TypeScript Tree Engine + Exact TreeSHAP Soft-Sensor** (`src/lib/ml/treeEngine.ts`)
  - Zero-dependency client-side XGBoost evaluator and Exact Path-Dependent TreeSHAP explainer (Lundberg et al., 2020) reading `public/models/model.json` (`0.201 MB`, `iwa_bsm2_python_simulation`, trained on 18 controlled 14-day `BSM2OL` runs, `R² = 0.936`).
  - Verified against Python `pred_contribs=True` in `scripts/parity_test.json` (`<= 1e-4` parity tolerance, `< 1.0 ms` average single-row latency).
  - **Strictly NO `onnxruntime-web` or charting libraries.**
- **V2: 14-Day IWA BSM2 Digital Twin Viewer** (`src/components/Bsm2ScenarioChart.tsx`)
  - Pure SVG + Tailwind interactive comparison of IWA BSM2 Physics Effluent BOD₅ vs. Live Pure-TS AI Soft-Sensor across **Dry Weather**, **Rain Event**, and **Storm Shock** 14-day scenarios (`public/data/bsm2_scenarios.json`, `65.5 KB`).
  - Click or scrub any timestamp to sync all 8 operating features directly into the TreeSHAP panel.
- **Responsive UI** (`src/app/page.tsx`)
  - Touch-friendly layout for iPad and Desktop with real-time recalculation, regulation mode toggle, preset test cases, live AI Soft-Sensor & TreeSHAP diverging bar chart, and mandatory Data Transparency notices.

## Scripts

```bash
npm install
npm run verify:math   # Runs 3 verification test cases (PASS, BOD/COD FAIL, pH/Temp FAIL)
npm run verify:ml     # Verifies Pure TS TreeSHAP parity (5 rows) & latency (1,000 calls)
npm run typecheck     # TypeScript strict check
npm run build         # Production build (Vercel Free Tier compatible)
npm run dev           # Local development server

# Regenerate V2 IWA BSM2 scenarios + model.json + parity_test.json (Python .venv):
.venv/bin/python scripts/train_bsm2_v2.py
```

## Project Structure

```text
aquatwin-ai/
├── next.config.mjs
├── package.json
├── postcss.config.mjs
├── public/
│   ├── data/
│   │   └── bsm2_scenarios.json
│   └── models/
│       └── model.json
├── README.md
├── requirements-ml.txt
├── scripts/
│   ├── parity_test.json
│   ├── run_smoke_test.py
│   ├── train_bsm2_v2.py
│   ├── verify_tree_parity.mjs
│   └── verify_v1_math.mjs
├── src/
│   ├── app/
│   │   ├── globals.css
│   │   ├── icon.svg
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   └── Bsm2ScenarioChart.tsx
│   └── lib/
│       ├── engineering/
│       │   └── activatedSludge.ts
│       ├── ml/
│       │   └── treeEngine.ts
│       └── regulations/
│           └── thaiLaw2560.ts
├── tailwind.config.ts
└── tsconfig.json
```
