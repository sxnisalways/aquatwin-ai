# AquaTwin AI (V1–V3) — Physics-Informed Wastewater Digital Twin

Water-side Environmental Engineering portfolio web application built with **Next.js 14 (App Router)**, **TypeScript**, and **Tailwind CSS** — zero-cost deployment ready for **Vercel Free Tier**, zero external ML runtime or charting dependencies (**NO `onnxruntime-web`, NO `chart.js`, NO `recharts`, NO `jspdf`**).

> **Data Transparency Notice:** All engineering sizing uses standard textbook equations (**Metcalf & Eddy, 5th Ed.**), all dynamic ML/digital-twin trajectories originate from the **IWA BSM2 open-loop physics simulator** (`bsm2-python==0.0.18`: Primary Clarifier + 5-Tank ASM1 + 1D Secondary Clarifier, `data_source: "iwa_bsm2_python_simulation"`), and electricity cost estimates use an **illustrative 4.18 THB/kWh PEA/MEA benchmark** (`AE = 1.0 kg O2/kWh`). **This application does NOT contain or represent live data from any real industrial factory in Thailand.**

## Features (V1 + V2 + V3)

### V1 — Engineering Foundation
- **Activated Sludge Sizing Calculator** (`src/lib/engineering/activatedSludge.ts`) — computes aeration volume (`V`), `HRT`, `SRT/MCRT`, `F/M` ratio, `OLR`, biomass wasted (`P_x,vss`), `RAS` recycle ratio (`R`) & flow (`Q_r`), and carbonaceous oxygen demand (`O2`) with exact SI units.
- **Thai Effluent Standard Compliance Checker** (`src/lib/regulations/thaiLaw2560.ts`) — switches between **Mode 1 (`factory_2560`: Ministry of Industry Notification B.E. 2560)** and **Mode 2 (`industrial_estate`: Central WWTP pretreatment benchmark)**.

### V2 — Physics-Informed Digital Twin & Explainable AI
- **14-Day IWA BSM2 Digital Twin Viewer** (`src/components/Bsm2ScenarioChart.tsx`) — Pure SVG interactive comparison of **Dry Weather**, **Rain Event**, and **Storm Shock** 14-day trajectories (`public/data/bsm2_scenarios.json`, `65.5 KB`) vs. Live Pure-TS AI Soft-Sensor and Thai Law B.E. 2560 (`20 mg/L`) limit.
- **Pure TypeScript XGBoost Engine + Exact Path-Dependent TreeSHAP** (`src/lib/ml/treeEngine.ts`) — Lundberg et al. (2020) implemented purely in TypeScript (`public/models/model.json`, `0.201 MB`, `R² = 0.936`, parity `<= 2.65e-6`, local additivity `<= 1.42e-14`, `< 0.5 ms` mean latency in Node.js).

### V3 — AI Aeration Optimizer, Print Report & iPad PWA
- **AI Aeration Optimizer** (`src/lib/ml/aerationOptimizer.ts`, `src/components/AerationOptimizerCard.tsx`) — 45-point DO Pareto sweep (`0.05–4.50 mg/L`) pairing live IWA BSM2 predictions with APHA / Benson & Krause (1984) DO saturation (`Cs(20°C) = 9.09 mg/L`), driving force `Cs/(Cs - DO)`, and 1-click **Apply Optimal DO**.
- **1-Page Printable Executive Engineering Report** — pure CSS `@media print` summary (`window.print()`) via **Export / Print Report (PDF)** button.
- **Full App Icon & iPad/PWA Support** — `src/app/icon.svg`, `src/app/apple-icon.png` (`180×180`), `src/app/favicon.ico` (`32×32`), `public/icons/icon-192.png`, `public/icons/icon-512.png`, and `src/app/manifest.ts`.

## Verification Scripts

```bash
npm install
npm run verify:math       # Metcalf & Eddy + 3 Thai Law compliance cases
npm run verify:ml         # Pure TS TreeSHAP parity (5 rows) & 1,000-call latency
npm run verify:optimizer  # Cs(20°C), energy monotonicity, DO* feasibility & sweep speed
npm run typecheck         # TypeScript strict check
npm run build             # Production build (Vercel Free Tier compatible)
npm run dev               # Local development server

# Regenerate V2 IWA BSM2 scenarios + model.json + parity_test.json (Python .venv):
.venv/bin/python scripts/train_bsm2_v2.py
```

## Project Structure

```text
aquatwin-ai/
├── .gitignore
├── next.config.mjs
├── package.json
├── package-lock.json
├── postcss.config.mjs
├── public/
│   ├── data/
│   │   └── bsm2_scenarios.json
│   ├── icons/
│   │   ├── icon-192.png
│   │   └── icon-512.png
│   └── models/
│       └── model.json
├── README.md
├── requirements-ml.txt
├── scripts/
│   ├── parity_test.json
│   ├── run_smoke_test.py
│   ├── train_bsm2_v2.py
│   ├── verify_optimizer.mjs
│   ├── verify_tree_parity.mjs
│   └── verify_v1_math.mjs
├── src/
│   ├── app/
│   │   ├── apple-icon.png
│   │   ├── favicon.ico
│   │   ├── globals.css
│   │   ├── icon.svg
│   │   ├── layout.tsx
│   │   ├── manifest.ts
│   │   └── page.tsx
│   ├── components/
│   │   ├── AerationOptimizerCard.tsx
│   │   └── Bsm2ScenarioChart.tsx
│   └── lib/
│       ├── engineering/
│       │   └── activatedSludge.ts
│       ├── ml/
│       │   ├── aerationOptimizer.ts
│       │   └── treeEngine.ts
│       └── regulations/
│           └── thaiLaw2560.ts
├── tailwind.config.ts
└── tsconfig.json
```
