/**
 * Pure TypeScript AI Aeration Optimizer (V3 Core)
 *
 * Sweeps dissolved oxygen setpoint DO_mgL from 0.05 to 4.50 mg/L (~45 points)
 * across the live compiled IWA BSM2 XGBoost model (`predictCompiledArray`),
 * paired with transparent APHA / Metcalf & Eddy oxygen-transfer physics:
 *
 *   - DO Saturation (APHA Standard Methods / Metcalf & Eddy):
 *       Cs(T) = 14.652 - 0.41022*T + 0.007991*T^2 - 0.000077774*T^3  [mg/L]
 *   - Oxygen-transfer driving-force factor (steady-state clean-water ratio):
 *       factor(DO, T) = Cs(T) / max(Cs(T) - DO, 0.25)
 *   - Carbonaceous + nitrogenous oxygen demand estimate (steady-state stoichiometry):
 *       OTR_base [kg O2/d] = Q [m3/d] * (1.15 * max(S0 - S_pred, 0) + 4.57 * 0.70 * max(TKN_in, 0)) / 1000
 *       (Conservative engineering benchmark using Metcalf & Eddy coefficients)
 *   - Field Aeration Energy [kWh/d]:
 *       E(DO) = (OTR_base * factor(DO, T)) / AE_field
 *       where AE_field = 1.0 kg O2/kWh (typical fine-bubble diffused aeration benchmark)
 *   - Illustrative Thai Industrial Electricity Tariff Benchmark (PEA/MEA TOU/Avg):
 *       4.18 THB/kWh  (benchmark assumption ONLY — NOT a real factory utility bill)
 */

import {
  CompiledTreeEnsemble,
  predictCompiledArray,
} from "./treeEngine";

export const AERATION_OPTIMIZER_CONSTANTS = {
  doSweepMinMgL: 0.05,
  doSweepMaxMgL: 4.5,
  doSweepSteps: 45,
  /** Biological stability minimum DO floor [mg/L] */
  biologicalMinDoMgL: 0.5,
  /** Field aeration efficiency for fine-bubble diffused aeration [kg O2 / kWh] */
  fieldAerationEfficiencyKgO2PerKwh: 1.0,
  /** Illustrative Thai industrial electricity tariff benchmark [THB / kWh] (PEA/MEA) */
  thaiTariffThbPerKwh: 4.18,
  /** Safety clamp on (Cs - DO) denominator to avoid division singularities [mg/L] */
  minDrivingForceMgL: 0.25,
  /** Days per month/year used for cost projection */
  daysPerMonth: 30,
  daysPerYear: 365,
} as const;

export type OptimizerTargetLimit = 20 | 10;

export interface AerationSweepPoint {
  doMgL: number;
  predictedBodMgL: number;
  csMgL: number;
  drivingForceFactor: number;
  oxygenDemandKgO2PerDay: number;
  energyKwhPerDay: number;
  monthlyCostThb: number;
  yearlyCostThb: number;
  meetsBodTarget: boolean;
  meetsDoFloor: boolean;
  feasible: boolean;
}

export interface AerationOptimizationResult {
  targetBodLimitMgL: number;
  biologicalMinDoMgL: number;
  temperatureC: number;
  csMgL: number;
  tariffThbPerKwh: number;
  fieldAeKgO2PerKwh: number;
  points: AerationSweepPoint[];
  currentPoint: AerationSweepPoint;
  optimalPoint: AerationSweepPoint;
  baselineHighDoPoint: AerationSweepPoint;
  savingsVsCurrent: {
    energyKwhPerDay: number;
    monthlyCostThb: number;
    yearlyCostThb: number;
    pctEnergySaved: number;
  };
  savingsVsBaseline4MgL: {
    energyKwhPerDay: number;
    monthlyCostThb: number;
    yearlyCostThb: number;
    pctEnergySaved: number;
  };
  hasFeasibleSolution: boolean;
  sweepLatencyMs: number;
  recommendationTh: string;
}

/**
 * Computes clean-water DO saturation concentration Cs(T) [mg/L] at 1 atm
 * using APHA Standard Methods / Benson & Krause (1984) (Metcalf & Eddy 5th Ed.).
 * (Note: older Truesdale 1955 cubic polynomial yields 9.02 mg/L at 20°C;
 * Benson & Krause matches modern standard tables: Cs(20°C) ≈ 9.092 mg/L.)
 */
export function calculateDoSaturationMgL(temperatureC: number): number {
  const T = Number.isFinite(temperatureC) ? temperatureC : 20.0;
  const Tk = T + 273.15;
  const lnCs =
    -139.34411 +
    1.575701e5 / Tk -
    6.642308e7 / (Tk * Tk) +
    1.2438e10 / (Tk * Tk * Tk) -
    8.621949e11 / (Tk * Tk * Tk * Tk);
  return Math.exp(lnCs);
}

/**
 * Evaluates aeration oxygen demand, power (kWh/d), and illustrative THB cost
 * for a given DO setpoint and operating state.
 */
export function calculateAerationEnergy(params: {
  flowM3PerDay: number;
  influentBodMgL: number;
  effluentBodMgL: number;
  influentTknMgL: number;
  temperatureC: number;
  doMgL: number;
  fieldAeKgO2PerKwh?: number;
  tariffThbPerKwh?: number;
}): {
  csMgL: number;
  drivingForceFactor: number;
  oxygenDemandKgO2PerDay: number;
  energyKwhPerDay: number;
  monthlyCostThb: number;
  yearlyCostThb: number;
} {
  const {
    flowM3PerDay,
    influentBodMgL,
    effluentBodMgL,
    influentTknMgL,
    temperatureC,
    doMgL,
    fieldAeKgO2PerKwh = AERATION_OPTIMIZER_CONSTANTS.fieldAerationEfficiencyKgO2PerKwh,
    tariffThbPerKwh = AERATION_OPTIMIZER_CONSTANTS.thaiTariffThbPerKwh,
  } = params;

  const csMgL = calculateDoSaturationMgL(temperatureC);
  const effectiveDelta = Math.max(
    csMgL - doMgL,
    AERATION_OPTIMIZER_CONSTANTS.minDrivingForceMgL
  );
  const drivingForceFactor = csMgL / effectiveDelta;

  // Carbonaceous (1.15 kg O2/kg BOD5 removed) + conservative nitrification demand
  const bodRemovedMgL = Math.max(influentBodMgL - effluentBodMgL, 0);
  const tknOxidizedMgL = Math.max(influentTknMgL, 0) * 0.7;
  const oxygenDemandKgO2PerDay =
    (Math.max(flowM3PerDay, 0) * (1.15 * bodRemovedMgL + 4.57 * tknOxidizedMgL)) /
    1000.0;

  const energyKwhPerDay =
    (oxygenDemandKgO2PerDay * drivingForceFactor) / Math.max(fieldAeKgO2PerKwh, 0.05);
  const monthlyCostThb =
    energyKwhPerDay * tariffThbPerKwh * AERATION_OPTIMIZER_CONSTANTS.daysPerMonth;
  const yearlyCostThb =
    energyKwhPerDay * tariffThbPerKwh * AERATION_OPTIMIZER_CONSTANTS.daysPerYear;

  return {
    csMgL,
    drivingForceFactor,
    oxygenDemandKgO2PerDay,
    energyKwhPerDay,
    monthlyCostThb,
    yearlyCostThb,
  };
}

function nowMs(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now();
  }
  return Date.now();
}

/**
 * Evaluates one operating point on the live model + aeration energy physics.
 */
function buildSweepPoint(
  ensemble: CompiledTreeEnsemble,
  featureBuf: Float64Array,
  doIdx: number,
  doMgL: number,
  targetBodLimitMgL: number,
  bioMinDoMgL: number,
  meta: {
    flowM3PerDay: number;
    influentBodMgL: number;
    influentTknMgL: number;
    temperatureC: number;
  }
): AerationSweepPoint {
  featureBuf[doIdx] = doMgL;
  const predictedBodMgL = predictCompiledArray(ensemble, featureBuf);
  // Keep aeration energy strictly monotonic with DO setpoint by holding oxygen
  // stoichiometric demand reference on the current operating condition.
  const energy = calculateAerationEnergy({
    flowM3PerDay: meta.flowM3PerDay,
    influentBodMgL: meta.influentBodMgL,
    effluentBodMgL: Math.min(predictedBodMgL, meta.influentBodMgL * 0.5),
    influentTknMgL: meta.influentTknMgL,
    temperatureC: meta.temperatureC,
    doMgL,
  });

  const meetsBodTarget = predictedBodMgL <= targetBodLimitMgL;
  const meetsDoFloor = doMgL >= bioMinDoMgL - 1e-9;

  return {
    doMgL,
    predictedBodMgL,
    csMgL: energy.csMgL,
    drivingForceFactor: energy.drivingForceFactor,
    oxygenDemandKgO2PerDay: energy.oxygenDemandKgO2PerDay,
    energyKwhPerDay: energy.energyKwhPerDay,
    monthlyCostThb: energy.monthlyCostThb,
    yearlyCostThb: energy.yearlyCostThb,
    meetsBodTarget,
    meetsDoFloor,
    feasible: meetsBodTarget && meetsDoFloor,
  };
}

/**
 * Runs a 45-point DO Pareto sweep (0.05 -> 4.50 mg/L) over the live compiled
 * IWA BSM2 XGBoost model and selects the lowest-energy feasible DO* setpoint.
 */
export function optimizeAerationSetpoint(
  ensemble: CompiledTreeEnsemble,
  features: Record<string, number | null | undefined>,
  targetBodLimitMgL: number = 20
): AerationOptimizationResult {
  const t0 = nowMs();

  const names = ensemble.featureNames;
  const doIdx = names.indexOf("DO_mgL");
  if (doIdx === -1) {
    throw new Error("Compiled model is missing required feature `DO_mgL`.");
  }

  const featureBuf = new Float64Array(ensemble.featureCount);
  for (let i = 0; i < ensemble.featureCount; i++) {
    const raw = features[names[i]];
    featureBuf[i] =
      raw === null || raw === undefined || !Number.isFinite(raw) ? Number.NaN : raw;
  }

  const currentDo = Number.isFinite(featureBuf[doIdx]) ? featureBuf[doIdx] : 2.0;
  const flowM3PerDay = Number(features["Flow_m3d"] ?? 18264);
  const influentBodMgL = Number(features["Influent_BOD_mgL"] ?? 194);
  const influentTknMgL = Number(features["Influent_TKN_mgL"] ?? 52.8);
  const temperatureC = Number(features["Temp_C"] ?? 15.0);
  const meta = { flowM3PerDay, influentBodMgL, influentTknMgL, temperatureC };

  const bioMinDoMgL = AERATION_OPTIMIZER_CONSTANTS.biologicalMinDoMgL;
  const minDo = AERATION_OPTIMIZER_CONSTANTS.doSweepMinMgL;
  const maxDo = AERATION_OPTIMIZER_CONSTANTS.doSweepMaxMgL;
  const nSteps = AERATION_OPTIMIZER_CONSTANTS.doSweepSteps;
  const stepSize = (maxDo - minDo) / (nSteps - 1);

  const points: AerationSweepPoint[] = [];
  for (let s = 0; s < nSteps; s++) {
    const doVal = Number((minDo + s * stepSize).toFixed(2));
    points.push(
      buildSweepPoint(ensemble, featureBuf, doIdx, doVal, targetBodLimitMgL, bioMinDoMgL, meta)
    );
  }

  const currentPoint = buildSweepPoint(
    ensemble,
    featureBuf,
    doIdx,
    currentDo,
    targetBodLimitMgL,
    bioMinDoMgL,
    meta
  );
  const baselineHighDoPoint = buildSweepPoint(
    ensemble,
    featureBuf,
    doIdx,
    4.0,
    targetBodLimitMgL,
    bioMinDoMgL,
    meta
  );

  // Restore original DO inside scratch buffer
  featureBuf[doIdx] = currentDo;

  // Select Pareto-optimal feasible point (lowest energy satisfying BOD <= target & DO >= 0.5)
  const feasiblePoints = points.filter((p) => p.feasible);
  let optimalPoint: AerationSweepPoint;
  let hasFeasibleSolution = feasiblePoints.length > 0;

  if (hasFeasibleSolution) {
    optimalPoint = feasiblePoints.reduce((best, cur) =>
      cur.energyKwhPerDay < best.energyKwhPerDay ? cur : best
    );
  } else {
    // Fallback: lowest predicted BOD respecting biological floor DO >= 0.5 mg/L
    const floorPoints = points.filter((p) => p.meetsDoFloor);
    optimalPoint = floorPoints.reduce((best, cur) =>
      cur.predictedBodMgL < best.predictedBodMgL ||
      (Math.abs(cur.predictedBodMgL - best.predictedBodMgL) < 1e-6 &&
        cur.energyKwhPerDay < best.energyKwhPerDay)
        ? cur
        : best
    );
  }

  const curE = Math.max(currentPoint.energyKwhPerDay, 1e-6);
  const baseE = Math.max(baselineHighDoPoint.energyKwhPerDay, 1e-6);

  const savingsVsCurrent = {
    energyKwhPerDay: currentPoint.energyKwhPerDay - optimalPoint.energyKwhPerDay,
    monthlyCostThb: currentPoint.monthlyCostThb - optimalPoint.monthlyCostThb,
    yearlyCostThb: currentPoint.yearlyCostThb - optimalPoint.yearlyCostThb,
    pctEnergySaved: ((currentPoint.energyKwhPerDay - optimalPoint.energyKwhPerDay) / curE) * 100,
  };

  const savingsVsBaseline4MgL = {
    energyKwhPerDay: baselineHighDoPoint.energyKwhPerDay - optimalPoint.energyKwhPerDay,
    monthlyCostThb: baselineHighDoPoint.monthlyCostThb - optimalPoint.monthlyCostThb,
    yearlyCostThb: baselineHighDoPoint.yearlyCostThb - optimalPoint.yearlyCostThb,
    pctEnergySaved:
      ((baselineHighDoPoint.energyKwhPerDay - optimalPoint.energyKwhPerDay) / baseE) * 100,
  };

  const csMgL = calculateDoSaturationMgL(temperatureC);
  const sweepLatencyMs = nowMs() - t0;

  let recommendationTh: string;
  if (!hasFeasibleSolution) {
    recommendationTh = `ไม่พบค่า DO ที่ทำให้ BOD ≤ ${targetBodLimitMgL} mg/L ภายใต้โหลดปัจจุบัน — แนะนำ DO = ${optimalPoint.doMgL.toFixed(2)} mg/L เพื่อลด BOD ต่ำสุด (${optimalPoint.predictedBodMgL.toFixed(2)} mg/L)`;
  } else if (savingsVsCurrent.energyKwhPerDay > 5) {
    recommendationTh = `แนะนำลด DO จาก ${currentDo.toFixed(2)} → ${optimalPoint.doMgL.toFixed(2)} mg/L เพื่อประหยัดไฟ ~${savingsVsCurrent.energyKwhPerDay.toFixed(0)} kWh/d (~${savingsVsCurrent.monthlyCostThb.toLocaleString("en-US", { maximumFractionDigits: 0 })} บาท/เดือน) โดย BOD ยังผ่านเกณฑ์`;
  } else if (savingsVsCurrent.energyKwhPerDay < -5 && !currentPoint.feasible) {
    recommendationTh = `แนะนำเพิ่ม DO จาก ${currentDo.toFixed(2)} → ${optimalPoint.doMgL.toFixed(2)} mg/L เพื่อให้ผ่านเสถียรภาพทางชีวภาพ (DO ≥ 0.5 mg/L) และเกณฑ์ BOD ≤ ${targetBodLimitMgL} mg/L`;
  } else {
    recommendationTh = `ค่า DO ปัจจุบัน (${currentDo.toFixed(2)} mg/L) ใกล้เคียงจุดประหยัดที่สุด DO* = ${optimalPoint.doMgL.toFixed(2)} mg/L แล้ว (ประหยัด ${savingsVsBaseline4MgL.pctEnergySaved.toFixed(1)}% เทียบ DO = 4.0 mg/L)`;
  }

  return {
    targetBodLimitMgL,
    biologicalMinDoMgL: bioMinDoMgL,
    temperatureC,
    csMgL,
    tariffThbPerKwh: AERATION_OPTIMIZER_CONSTANTS.thaiTariffThbPerKwh,
    fieldAeKgO2PerKwh: AERATION_OPTIMIZER_CONSTANTS.fieldAerationEfficiencyKgO2PerKwh,
    points,
    currentPoint,
    optimalPoint,
    baselineHighDoPoint,
    savingsVsCurrent,
    savingsVsBaseline4MgL,
    hasFeasibleSolution,
    sweepLatencyMs,
    recommendationTh,
  };
}
