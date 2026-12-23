"use client";

import { useMemo } from "react";
import { Gauge, Sparkles, Zap, CheckCircle2, AlertTriangle } from "lucide-react";
import {
  AerationOptimizationResult,
  OptimizerTargetLimit,
} from "@/lib/ml/aerationOptimizer";

interface AerationOptimizerCardProps {
  result: AerationOptimizationResult;
  targetLimit: OptimizerTargetLimit;
  onChangeTargetLimit: (limit: OptimizerTargetLimit) => void;
  onApplyOptimalDo: (optimalDoMgL: number) => void;
}

const SVG_W = 760;
const SVG_H = 268;
const PAD_L = 50;
const PAD_R = 64;
const PAD_T = 22;
const PAD_B = 46;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

function fmt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return "—";
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export default function AerationOptimizerCard({
  result,
  targetLimit,
  onChangeTargetLimit,
  onApplyOptimalDo,
}: AerationOptimizerCardProps) {
  const {
    points,
    currentPoint,
    optimalPoint,
    baselineHighDoPoint,
    savingsVsCurrent,
    savingsVsBaseline4MgL,
    targetBodLimitMgL,
    biologicalMinDoMgL,
    csMgL,
    temperatureC,
    tariffThbPerKwh,
    fieldAeKgO2PerKwh,
    hasFeasibleSolution,
    sweepLatencyMs,
    recommendationTh,
  } = result;

  const chart = useMemo(() => {
    const doMin = 0;
    const doMax = 4.6;
    const maxBodRaw = Math.max(
      targetBodLimitMgL * 1.15,
      ...points.map((p) => p.predictedBodMgL),
      currentPoint.predictedBodMgL
    );
    const bodMax = Math.max(10, Math.ceil(maxBodRaw / 5) * 5);

    const minERaw = Math.min(...points.map((p) => p.energyKwhPerDay));
    const maxERaw = Math.max(
      ...points.map((p) => p.energyKwhPerDay),
      baselineHighDoPoint.energyKwhPerDay
    );
    const eMin = Math.floor((minERaw * 0.9) / 500) * 500;
    const eMax = Math.ceil((maxERaw * 1.05) / 500) * 500;
    const eSpan = Math.max(eMax - eMin, 1);

    const xOf = (d: number) => PAD_L + (Math.max(doMin, Math.min(doMax, d)) / doMax) * PLOT_W;
    const yBod = (b: number) =>
      PAD_T + PLOT_H - Math.max(0, Math.min(1, b / bodMax)) * PLOT_H;
    const yE = (e: number) =>
      PAD_T + PLOT_H - Math.max(0, Math.min(1, (e - eMin) / eSpan)) * PLOT_H;

    const bodPath = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.doMgL).toFixed(1)},${yBod(p.predictedBodMgL).toFixed(1)}`)
      .join(" ");
    const energyPath = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.doMgL).toFixed(1)},${yE(p.energyKwhPerDay).toFixed(1)}`)
      .join(" ");

    const bodTicks = [0, bodMax * 0.25, bodMax * 0.5, bodMax * 0.75, bodMax];
    const eTicks = [eMin, eMin + eSpan * 0.25, eMin + eSpan * 0.5, eMin + eSpan * 0.75, eMax];

    return {
      xOf,
      yBod,
      yE,
      bodPath,
      energyPath,
      bodTicks,
      eTicks,
      yTarget: yBod(targetBodLimitMgL),
      xFloor: xOf(biologicalMinDoMgL),
    };
  }, [points, currentPoint, baselineHighDoPoint, targetBodLimitMgL, biologicalMinDoMgL]);

  const optApplied = Math.abs(currentPoint.doMgL - optimalPoint.doMgL) < 0.03;

  return (
    <section
      aria-label="AI Aeration Optimizer"
      className="no-print rounded-2xl border border-emerald-200 bg-white p-5 shadow-sm sm:p-6"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200">
            <Zap className="h-4.5 w-4.5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-900 sm:text-lg">
              V3: AI Aeration Optimizer (DO Pareto Trade-off)
            </h2>
            <p className="mt-0.5 text-xs text-slate-600">
              Sweep ค่า DO 0.05–4.50 mg/L (45 จุด) บนโมเดล IWA BSM2 เพื่อหาจุดเติมอากาศต่ำสุดที่ยังผ่านเกณฑ์ BOD₅ และเสถียรภาพทางชีวภาพ (DO ≥ 0.5 mg/L)
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-800 ring-1 ring-emerald-200">
            Pure SVG · {fmt(sweepLatencyMs, 2)} ms sweep
          </span>
        </div>
      </div>

      {/* Controls: Target BOD Limit + Apply Optimal DO */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-600">เกณฑ์เป้าหมาย BOD₅:</span>
          {([20, 10] as OptimizerTargetLimit[]).map((lim) => {
            const active = targetLimit === lim;
            return (
              <button
                key={lim}
                type="button"
                data-testid={`opt-target-${lim}`}
                onClick={() => onChangeTargetLimit(lim)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "bg-slate-900 text-white shadow-sm"
                    : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                }`}
              >
                {lim === 20 ? "พ.ศ. 2560 (≤ 20 mg/L)" : "Safety Margin (≤ 10 mg/L)"}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          data-testid="apply-optimal-do-btn"
          onClick={() => onApplyOptimalDo(optimalPoint.doMgL)}
          className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-bold text-white shadow-sm transition hover:bg-emerald-700 active:scale-[0.98]"
        >
          <Sparkles className="h-3.5 w-3.5" />
          <span>
            {optApplied
              ? `DO* Applied (${optimalPoint.doMgL.toFixed(2)} mg/L)`
              : `Apply Optimal DO (${optimalPoint.doMgL.toFixed(2)} mg/L)`}
          </span>
        </button>
      </div>

      {/* KPI Callout Row */}
      <div className="mt-4 grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] text-slate-500">Current DO → Optimal DO*</p>
          <p
            data-testid="opt-do-callout"
            className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums"
          >
            {currentPoint.doMgL.toFixed(2)} →{" "}
            <span className="text-emerald-700">{optimalPoint.doMgL.toFixed(2)}</span> mg/L
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500 tabular-nums">
            BOD*: {optimalPoint.predictedBodMgL.toFixed(2)} mg/L
          </p>
        </div>

        <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3">
          <p className="text-[11px] text-emerald-800">ประหยัดเทียบ DO ปัจจุบัน</p>
          <p
            data-testid="opt-savings-current"
            className="mt-0.5 font-mono text-sm font-bold text-emerald-800 tabular-nums"
          >
            {savingsVsCurrent.energyKwhPerDay >= 0 ? "-" : "+"}
            {fmt(Math.abs(savingsVsCurrent.energyKwhPerDay), 0)} kWh/d
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-emerald-700 tabular-nums">
            {savingsVsCurrent.monthlyCostThb >= 0 ? "ประหยัด ~" : "เพิ่ม ~"}
            {fmt(Math.abs(savingsVsCurrent.monthlyCostThb), 0)} บาท/เดือน
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] text-slate-500">ประหยัดเทียบ DO = 4.0 mg/L</p>
          <p
            data-testid="opt-savings-baseline"
            className="mt-0.5 font-mono text-sm font-bold text-sky-800 tabular-nums"
          >
            {fmt(savingsVsBaseline4MgL.pctEnergySaved, 1)}% ({fmt(savingsVsBaseline4MgL.energyKwhPerDay, 0)} kWh/d)
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500 tabular-nums">
            ~{fmt(savingsVsBaseline4MgL.yearlyCostThb, 0)} บาท/ปี
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] text-slate-500">DO Saturation Cs({temperatureC.toFixed(1)}°C)</p>
          <p className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums">
            {csMgL.toFixed(2)} mg/L
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            AE = {fieldAeKgO2PerKwh.toFixed(1)} kg O₂/kWh
          </p>
        </div>
      </div>

      {/* Recommendation Banner */}
      <div
        className={`mt-3 flex items-start gap-2 rounded-xl border px-3 py-2 text-xs ${
          hasFeasibleSolution
            ? "border-emerald-200 bg-emerald-50/70 text-emerald-900"
            : "border-amber-200 bg-amber-50/80 text-amber-900"
        }`}
      >
        {hasFeasibleSolution ? (
          <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600" />
        ) : (
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
        )}
        <span className="font-medium">{recommendationTh}</span>
      </div>

      {/* Legend */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-3 font-medium text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded bg-cyan-600" />
            Predicted Eff. BOD₅ (แกนซ้าย)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded bg-amber-500" />
            Aeration Energy kWh/d (แกนขวา)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-500 ring-2 ring-emerald-200" />
            Optimal DO*
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-800" />
            Current DO
          </span>
        </div>
        <span className="font-mono text-slate-500">45 pts · 0.05–4.50 mg/L</span>
      </div>

      {/* Pure SVG Dual-Axis Pareto Chart */}
      <div className="mt-2 overflow-hidden rounded-xl border border-slate-200 bg-slate-50/50 p-2">
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label="Dual-axis DO Pareto trade-off chart comparing Effluent BOD5 and Aeration Energy"
        >
          {/* Horizontal grid & Left Y labels (BOD) */}
          {chart.bodTicks.map((v, i) => {
            const y = chart.yBod(v);
            return (
              <g key={`bod-${i}`}>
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
                  y={y + 3.5}
                  textAnchor="end"
                  className="fill-cyan-700 font-mono text-[10px]"
                >
                  {v.toFixed(0)}
                </text>
              </g>
            );
          })}

          {/* Right Y labels (Energy kWh/d) */}
          {chart.eTicks.map((v, i) => {
            const y = chart.yE(v);
            return (
              <text
                key={`en-${i}`}
                x={SVG_W - PAD_R + 8}
                y={y + 3.5}
                textAnchor="start"
                className="fill-amber-700 font-mono text-[10px]"
              >
                {v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(0)}
              </text>
            );
          })}

          {/* X axis labels (DO mg/L) */}
          {[0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5].map((d) => {
            const x = chart.xOf(d);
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
                  y={SVG_H - 24}
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  {d.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Axis Titles */}
          <text
            x={14}
            y={PAD_T + PLOT_H / 2}
            textAnchor="middle"
            transform={`rotate(-90 14 ${PAD_T + PLOT_H / 2})`}
            className="fill-cyan-700 text-[10px] font-semibold"
          >
            Eff. BOD₅ (mg/L)
          </text>
          <text
            x={SVG_W - 12}
            y={PAD_T + PLOT_H / 2}
            textAnchor="middle"
            transform={`rotate(90 ${SVG_W - 12} ${PAD_T + PLOT_H / 2})`}
            className="fill-amber-700 text-[10px] font-semibold"
          >
            Energy (kWh/d)
          </text>
          <text
            x={PAD_L + PLOT_W / 2}
            y={SVG_H - 6}
            textAnchor="middle"
            className="fill-slate-600 text-[10px] font-semibold"
          >
            DO Setpoint (mg/L)
          </text>

          {/* Biological stability floor zone (DO < 0.5 mg/L) */}
          <rect
            x={PAD_L}
            y={PAD_T}
            width={Math.max(0, chart.xFloor - PAD_L)}
            height={PLOT_H}
            fill="rgba(244, 63, 94, 0.08)"
          />
          <line
            x1={chart.xFloor}
            x2={chart.xFloor}
            y1={PAD_T}
            y2={PAD_T + PLOT_H}
            stroke="#f43f5e"
            strokeWidth="1"
            strokeDasharray="3 3"
          />

          {/* Target BOD threshold */}
          <line
            x1={PAD_L}
            x2={SVG_W - PAD_R}
            y1={chart.yTarget}
            y2={chart.yTarget}
            stroke="#e11d48"
            strokeWidth="1.2"
            strokeDasharray="5 4"
          />
          <rect
            x={chart.xFloor + 8}
            y={Math.max(PAD_T + 1, chart.yTarget - 14)}
            width="138"
            height="13"
            rx="3"
            fill="rgba(255,255,255,0.92)"
          />
          <text
            x={chart.xFloor + 12}
            y={Math.max(PAD_T + 11, chart.yTarget - 4)}
            textAnchor="start"
            className="fill-rose-600 font-mono text-[9.5px] font-bold"
          >
            Target BOD ≤ {targetBodLimitMgL} mg/L
          </text>

          {/* Curves */}
          <path d={chart.bodPath} fill="none" stroke="#0891b2" strokeWidth="2.3" strokeLinejoin="round" />
          <path d={chart.energyPath} fill="none" stroke="#f59e0b" strokeWidth="2.1" strokeLinejoin="round" />

          {/* Optimal DO* vertical guide & dots */}
          <line
            x1={chart.xOf(optimalPoint.doMgL)}
            x2={chart.xOf(optimalPoint.doMgL)}
            y1={PAD_T}
            y2={PAD_T + PLOT_H}
            stroke="#10b981"
            strokeWidth="1.4"
            strokeDasharray="4 3"
          />
          <circle
            cx={chart.xOf(optimalPoint.doMgL)}
            cy={chart.yBod(optimalPoint.predictedBodMgL)}
            r="5"
            fill="#10b981"
            stroke="#ffffff"
            strokeWidth="1.8"
          />
          <circle
            cx={chart.xOf(optimalPoint.doMgL)}
            cy={chart.yE(optimalPoint.energyKwhPerDay)}
            r="4.5"
            fill="#10b981"
            stroke="#ffffff"
            strokeWidth="1.5"
          />

          {/* Current DO marker */}
          <circle
            cx={chart.xOf(currentPoint.doMgL)}
            cy={chart.yBod(currentPoint.predictedBodMgL)}
            r="4.2"
            fill="#1e293b"
            stroke="#ffffff"
            strokeWidth="1.5"
          />
          <circle
            cx={chart.xOf(currentPoint.doMgL)}
            cy={chart.yE(currentPoint.energyKwhPerDay)}
            r="4"
            fill="#1e293b"
            stroke="#ffffff"
            strokeWidth="1.5"
          />
        </svg>
      </div>

      {/* Assumptions & Benchmark Transparency Footer */}
      <p className="mt-2.5 flex items-start gap-1.5 text-[11px] text-slate-500">
        <Gauge className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
        <span>
          <strong>Benchmark Assumptions:</strong> APHA/Benson &amp; Krause DO saturation Cs(T), driving force Cs/(Cs−DO),
          fine-bubble diffused aeration AE = {fieldAeKgO2PerKwh.toFixed(1)} kg O₂/kWh, และค่าไฟฟ้าอุตสาหกรรมตัวอย่าง{" "}
          <strong>{tariffThbPerKwh.toFixed(2)} THB/kWh (PEA/MEA benchmark)</strong> — ใช้เพื่อการประเมินเชิงวิศวกรรมเท่านั้น
          ไม่ใช่ใบแจ้งค่าไฟจริงของโรงงานในประเทศไทย
        </span>
      </p>
    </section>
  );
}
