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
- **Pure TypeScript Tree Engine + TreeSHAP Interface** (`src/lib/ml/treeEngine.ts`)
  - TypeScript contract for JSON-exported XGBoost/LightGBM ensembles (`< 1.5 MB`, `<= 1e-4` Python parity tolerance, `< 1 ms` latency).
  - Placeholder awaiting Colab Smoke Test artifacts in **TASK-002**.
  - **Strictly NO `onnxruntime-web` in V1.**
- **Responsive UI** (`src/app/page.tsx`)
  - Touch-friendly layout for iPad and Desktop with real-time recalculation, regulation mode toggle, preset test cases, and mandatory Data Transparency Banner.

## Scripts

```bash
npm install
npm run verify:math   # Runs 3 verification test cases (PASS, BOD/COD FAIL, pH/Temp FAIL)
npm run typecheck     # TypeScript strict check
npm run build         # Production build (Vercel Free Tier compatible)
npm run dev           # Local development server
```

## Project Structure

```text
aquatwin-ai/
├── next.config.mjs
├── package.json
├── postcss.config.mjs
├── README.md
├── scripts/
│   └── verify_v1_math.mjs
├── src/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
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
