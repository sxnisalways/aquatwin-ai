"use client";

import { useMemo } from "react";
import { CloudRain, CloudLightning, Sun, Crosshair, Activity } from "lucide-react";
import {
  CompiledTreeEnsemble,
  predictCompiledArray,
} from "@/lib/ml/treeEngine";

export type ScenarioId = "dry" | "rain" | "storm";

export interface Bsm2ScenarioPoint {
  /** Elapsed simulation day (0..14) */
  t: number;
  /** IWA BSM2 physics effluent BOD5 [mg/L] */
  bod_eff: number;
  /** IWA BSM2 physics effluent COD [mg/L] */
  cod_eff: number;
  /** IWA BSM2 physics effluent TSS [mg/L] */
  tss_eff: number;
  /** IWA BSM2 physics effluent TKN [mg/L] */
  tkn_eff: number;
  /** Exact 8 input features aligned with model.features */
  f: number[];
}

export interface Bsm2ScenarioSummary {
  peak_bod_mgL: number;
  mean_bod_mgL: number;
  peak_cod_mgL: number;
  peak_tss_mgL: number;
  peak_tkn_mgL: number;
  peak_flow_m3d: number;
  pct_bod_exceed_2560: number;
}

export interface Bsm2ScenarioData {
  id: ScenarioId;
  title: string;
  description_th: string;
  n_points: number;
  dt_hours: number;
  summary: Bsm2ScenarioSummary;
  points: Bsm2ScenarioPoint[];
}

export interface Bsm2ScenariosPayload {
  schema_version: string;
  data_source: string;
  simulator: string;
  is_benchmark_or_simulator: boolean;
  transparency_note: string;
  features: string[];
  thai_law_2560_bod_limit_mgL: number;
  scenarios: Record<ScenarioId, Bsm2ScenarioData>;
}

interface Bsm2ScenarioChartProps {
  payload: Bsm2ScenariosPayload;
  compiledModel: CompiledTreeEnsemble | null;
  activeScenario: ScenarioId;
  onSelectScenario: (id: ScenarioId) => void;
  selectedIndex: number;
  onSelectPoint: (index: number, point: Bsm2ScenarioPoint) => void;
}

const SCENARIO_META: {
  id: ScenarioId;
  labelTh: string;
  icon: typeof Sun;
  badgeClass: string;
}[] = [
  {
    id: "dry",
    labelTh: "Dry Weather (อากาศแห้ง)",
    icon: Sun,
    badgeClass: "text-amber-600",
  },
  {
    id: "rain",
    labelTh: "Rain Event (ฝนตก)",
    icon: CloudRain,
    badgeClass: "text-sky-600",
  },
  {
    id: "storm",
    labelTh: "Storm Shock (พายุฝน)",
    icon: CloudLightning,
    badgeClass: "text-rose-600",
  },
];

// SVG logical coordinate system (scales smoothly across Desktop & iPad)
const SVG_W = 760;
const SVG_H = 260;
const PAD_L = 48;
const PAD_R = 18;
const PAD_T = 20;
const PAD_B = 34;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

export default function Bsm2ScenarioChart({
  payload,
  compiledModel,
  activeScenario,
  onSelectScenario,
  selectedIndex,
  onSelectPoint,
}: Bsm2ScenarioChartProps) {
  const scenario = payload.scenarios[activeScenario];
  const limitBod = payload.thai_law_2560_bod_limit_mgL || 20;

  // Live Pure-TS XGBoost predictions across all downsampled 14-day points
  const aiPredictions = useMemo(() => {
    if (!compiledModel || !scenario) return [];
    return scenario.points.map((pt) => predictCompiledArray(compiledModel, pt.f));
  }, [compiledModel, scenario]);

  const { yMax, yTicks, physicsPath, aiPath, exceedAreaPath, coords } = useMemo(() => {
    const pts = scenario.points;
    let rawMax = limitBod * 1.25;
    for (let i = 0; i < pts.length; i++) {
      if (pts[i].bod_eff > rawMax) rawMax = pts[i].bod_eff;
      if (aiPredictions[i] !== undefined && aiPredictions[i] > rawMax) {
        rawMax = aiPredictions[i];
      }
    }
    const maxNice = Math.ceil(rawMax / 5) * 5;
    const step = maxNice <= 30 ? 5 : maxNice <= 60 ? 10 : 20;
    const ticks: number[] = [];
    for (let v = 0; v <= maxNice; v += step) {
      ticks.push(v);
    }

    const xOf = (t: number) => PAD_L + (t / 14) * PLOT_W;
    const yOf = (bod: number) =>
      PAD_T + PLOT_H - Math.max(0, Math.min(1, bod / maxNice)) * PLOT_H;

    const ptCoords = pts.map((pt, idx) => ({
      x: xOf(pt.t),
      yPhys: yOf(pt.bod_eff),
      yAi: aiPredictions[idx] !== undefined ? yOf(aiPredictions[idx]) : null,
      t: pt.t,
      phys: pt.bod_eff,
      ai: aiPredictions[idx] ?? null,
    }));

    const pPath = ptCoords
      .map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.yPhys.toFixed(1)}`)
      .join(" ");

    const aPath = compiledModel
      ? ptCoords
          .map(
            (c, i) =>
              `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${(c.yAi ?? c.yPhys).toFixed(1)}`
          )
          .join(" ")
      : "";

    // Subtle shaded area above 20 mg/L line where BSM2 physics exceeds Thai Law
    const yLimit = yOf(limitBod);
    const ePath =
      `M${ptCoords[0].x.toFixed(1)},${yLimit.toFixed(1)} ` +
      ptCoords
        .map((c) => `L${c.x.toFixed(1)},${Math.min(yLimit, c.yPhys).toFixed(1)}`)
        .join(" ") +
      ` L${ptCoords[ptCoords.length - 1].x.toFixed(1)},${yLimit.toFixed(1)} Z`;

    return {
      yMax: maxNice,
      yTicks: ticks,
      physicsPath: pPath,
      aiPath: aPath,
      exceedAreaPath: ePath,
      coords: ptCoords,
    };
  }, [scenario, aiPredictions, compiledModel, limitBod]);

  const safeIdx = Math.max(0, Math.min(scenario.points.length - 1, selectedIndex));
  const selectedPt = scenario.points[safeIdx];
  const selectedCoord = coords[safeIdx];
  const yLimit = PAD_T + PLOT_H - Math.max(0, Math.min(1, limitBod / yMax)) * PLOT_H;

  const handleSvgClick = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const clickX = ((event.clientX - rect.left) / rect.width) * SVG_W;
    const clampedT = Math.max(0, Math.min(14, ((clickX - PAD_L) / PLOT_W) * 14));
    let nearest = 0;
    let bestDist = Infinity;
    for (let i = 0; i < scenario.points.length; i++) {
      const d = Math.abs(scenario.points[i].t - clampedT);
      if (d < bestDist) {
        bestDist = d;
        nearest = i;
      }
    }
    onSelectPoint(nearest, scenario.points[nearest]);
  };

  return (
    <section
      aria-label="14-Day IWA BSM2 Digital Twin"
      className="rounded-2xl border border-sky-200 bg-white p-5 shadow-sm sm:p-6"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-sky-50 text-sky-700 ring-1 ring-sky-200">
            <Activity className="h-4.5 w-4.5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-900 sm:text-lg">
              V2: 14-Day IWA BSM2 Digital Twin ({scenario.title})
            </h2>
            <p className="mt-0.5 text-xs text-slate-600">
              {scenario.description_th} · คลิกหรือเลื่อนแถบเวลาเพื่อส่งค่า 8 ตัวแปรเข้า AI Soft-Sensor &amp; TreeSHAP ด้านล่างทันที
            </p>
          </div>
        </div>
        <span className="rounded-full bg-sky-50 px-2.5 py-1 text-[11px] font-semibold text-sky-800 ring-1 ring-sky-200">
          Pure SVG · {payload.simulator}
        </span>
      </div>

      {/* Scenario Switcher Tabs */}
      <div
        role="tablist"
        aria-label="BSM2 Weather Scenarios"
        className="mt-4 grid grid-cols-1 gap-2 rounded-xl bg-slate-100 p-1 sm:grid-cols-3"
      >
        {SCENARIO_META.map((item) => {
          const Icon = item.icon;
          const active = activeScenario === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`scenario-tab-${item.id}`}
              onClick={() => onSelectScenario(item.id)}
              className={`flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
                active
                  ? "bg-white text-slate-900 shadow-sm ring-1 ring-slate-200"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Icon className={`h-3.5 w-3.5 ${active ? item.badgeClass : "text-slate-400"}`} />
              <span>{item.labelTh}</span>
            </button>
          );
        })}
      </div>

      {/* Summary KPI Row */}
      <div className="mt-4 grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-5">
        <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
          <p className="text-[11px] text-slate-500">Peak Eff. BOD₅</p>
          <p
            data-testid="bsm2-peak-bod"
            className={`mt-0.5 font-mono text-sm font-bold tabular-nums ${
              scenario.summary.peak_bod_mgL > limitBod
                ? "text-rose-700"
                : "text-emerald-700"
            }`}
          >
            {scenario.summary.peak_bod_mgL.toFixed(2)} mg/L
          </p>
        </div>
        <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
          <p className="text-[11px] text-slate-500">Peak Eff. COD</p>
          <p className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums">
            {scenario.summary.peak_cod_mgL.toFixed(1)} mg/L
          </p>
        </div>
        <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
          <p className="text-[11px] text-slate-500">Peak Eff. TSS</p>
          <p className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums">
            {scenario.summary.peak_tss_mgL.toFixed(1)} mg/L
          </p>
        </div>
        <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
          <p className="text-[11px] text-slate-500">Peak Eff. TKN</p>
          <p className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums">
            {scenario.summary.peak_tkn_mgL.toFixed(1)} mg/L
          </p>
        </div>
        <div className="col-span-2 rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80 sm:col-span-1">
          <p className="text-[11px] text-slate-500">&gt; 20 mg/L (พ.ศ. 2560)</p>
          <p
            data-testid="bsm2-pct-exceed"
            className={`mt-0.5 font-mono text-sm font-bold tabular-nums ${
              scenario.summary.pct_bod_exceed_2560 > 0
                ? "text-rose-700"
                : "text-emerald-700"
            }`}
          >
            {scenario.summary.pct_bod_exceed_2560.toFixed(1)}%
          </p>
        </div>
      </div>

      {/* Legend */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-3 font-medium text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded bg-sky-600" />
            IWA BSM2 Physics (BOD₅)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded border-b-2 border-dashed border-teal-600" />
            Live Pure-TS AI Soft-Sensor
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded border-b-2 border-dashed border-rose-500" />
            พ.ศ. 2560 ({limitBod} mg/L)
          </span>
        </div>
        <span className="font-mono text-slate-500">
          {scenario.n_points} pts · Δt = {scenario.dt_hours}h
        </span>
      </div>

      {/* Pure SVG Chart */}
      <div className="mt-2 overflow-hidden rounded-xl border border-slate-200 bg-slate-50/50 p-2">
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="h-auto w-full cursor-crosshair select-none"
          role="img"
          aria-label={`14-day effluent BOD5 comparison chart for ${scenario.title}`}
          onClick={handleSvgClick}
        >
          {/* Horizontal grid & Y labels */}
          {yTicks.map((v) => {
            const y = PAD_T + PLOT_H - (v / yMax) * PLOT_H;
            return (
              <g key={v}>
                <line
                  x1={PAD_L}
                  x2={SVG_W - PAD_R}
                  y1={y}
                  y2={y}
                  stroke="#e2e8f0"
                  strokeWidth="1"
                />
                <text
                  x={PAD_L - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  {v}
                </text>
              </g>
            );
          })}

          {/* Vertical day grid & X labels */}
          {[0, 2, 4, 6, 8, 10, 12, 14].map((d) => {
            const x = PAD_L + (d / 14) * PLOT_W;
            return (
              <g key={d}>
                <line
                  x1={x}
                  x2={x}
                  y1={PAD_T}
                  y2={PAD_T + PLOT_H}
                  stroke="#f1f5f9"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={SVG_H - 10}
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  D{d}
                </text>
              </g>
            );
          })}

          {/* Y axis unit */}
          <text
            x={14}
            y={PAD_T + PLOT_H / 2}
            textAnchor="middle"
            transform={`rotate(-90 14 ${PAD_T + PLOT_H / 2})`}
            className="fill-slate-500 text-[10px] font-semibold"
          >
            BOD₅ (mg/L)
          </text>

          {/* Exceedance shaded area (> 20 mg/L) */}
          <path d={exceedAreaPath} fill="rgba(244, 63, 94, 0.14)" />

          {/* Thai Law B.E. 2560 threshold line */}
          <line
            x1={PAD_L}
            x2={SVG_W - PAD_R}
            y1={yLimit}
            y2={yLimit}
            stroke="#e11d48"
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x={SVG_W - PAD_R - 4}
            y={Math.max(PAD_T + 10, yLimit - 5)}
            textAnchor="end"
            className="fill-rose-600 font-mono text-[10px] font-bold"
          >
            B.E. 2560 Limit: {limitBod} mg/L
          </text>

          {/* BSM2 Physics curve */}
          <path
            d={physicsPath}
            fill="none"
            stroke="#0284c7"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />

          {/* Live Pure-TS AI Soft-Sensor curve */}
          {aiPath && (
            <path
              d={aiPath}
              fill="none"
              stroke="#0d9488"
              strokeWidth="1.8"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />
          )}

          {/* Active scrubber line & markers */}
          {selectedCoord && (
            <g>
              <line
                x1={selectedCoord.x}
                x2={selectedCoord.x}
                y1={PAD_T}
                y2={PAD_T + PLOT_H}
                stroke="#334155"
                strokeWidth="1.2"
                strokeDasharray="3 3"
              />
              <circle
                cx={selectedCoord.x}
                cy={selectedCoord.yPhys}
                r="4.5"
                fill="#0284c7"
                stroke="#ffffff"
                strokeWidth="1.5"
              />
              {selectedCoord.yAi !== null && (
                <circle
                  cx={selectedCoord.x}
                  cy={selectedCoord.yAi}
                  r="4"
                  fill="#0d9488"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                />
              )}
            </g>
          )}
        </svg>
      </div>

      {/* Interactive Timeline Scrubber */}
      <div className="mt-3 rounded-xl border border-slate-200/90 bg-slate-50/70 px-3.5 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-1.5 font-semibold text-slate-800">
            <Crosshair className="h-3.5 w-3.5 text-sky-600" />
            <span>
              Day {selectedPt.t.toFixed(2)} (Point {safeIdx + 1}/{scenario.points.length})
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
            <span className="text-sky-800">
              BSM2: <strong>{selectedPt.bod_eff.toFixed(2)}</strong> mg/L
            </span>
            {selectedCoord?.ai !== null && (
              <span className="text-teal-800">
                AI Pred: <strong>{selectedCoord.ai.toFixed(2)}</strong> mg/L
              </span>
            )}
            <span className="text-slate-600">
              Q={selectedPt.f[4].toLocaleString("en-US")} m³/d · DO={selectedPt.f[6].toFixed(2)} mg/L
            </span>
          </div>
        </div>
        <input
          type="range"
          min={0}
          max={scenario.points.length - 1}
          step={1}
          value={safeIdx}
          data-testid="bsm2-timeline-scrubber"
          aria-label="14-day BSM2 timeline scrubber"
          onChange={(e) => {
            const idx = Number(e.target.value);
            onSelectPoint(idx, scenario.points[idx]);
          }}
          className="mt-2 h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
        />
      </div>
    </section>
  );
}
