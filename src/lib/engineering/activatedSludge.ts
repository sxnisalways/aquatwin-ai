/**
 * Activated Sludge Process Sizing Calculator
 * Based on Metcalf & Eddy, Wastewater Engineering: Treatment and Resource Recovery (5th Ed.)
 *
 * Units convention:
 *   Note that 1 mg/L = 1 g/m³ = 0.001 kg/m³.
 *   All mass rates are expressed in kg/d unless explicitly noted.
 */

export interface ActivatedSludgeInput {
  /** Influent design flowrate Q [m³/d] */
  flowM3PerDay: number;
  /** Influent soluble/total BOD5 concentration S0 [mg/L = g/m³] */
  influentBodMgL: number;
  /** Target effluent soluble BOD5 concentration S [mg/L = g/m³] */
  effluentBodMgL: number;
  /** Mixed Liquor Suspended Solids concentration X_MLSS [mg/L = g/m³] */
  mlssMgL: number;
  /** MLVSS / MLSS ratio [dimensionless, typical: 0.75–0.85] */
  mlvssFraction: number;
  /** Design Solids Retention Time / MCRT (theta_c) [d, typical CAS: 5–15 d] */
  srtDays: number;
  /** Return Activated Sludge (RAS) suspended solids concentration X_r [mg/L = g/m³] */
  returnSludgeConcentrationMgL: number;
  /** Maximum biomass yield coefficient Y [g VSS / g BOD5, typical: 0.4–0.8] */
  yieldCoeffY: number;
  /** Endogenous decay coefficient k_d [d⁻¹, typical: 0.04–0.10] */
  decayCoeffKd: number;
  /** Ratio of BOD5 to ultimate BOD (BOD_L), factor f [dimensionless, typical: 0.68] */
  bodUltFactor: number;
}

export interface RangeCheckItem {
  /** Parameter identifier */
  key: "hrtHours" | "fmRatio" | "srtDays" | "rasRatio";
  /** Display label */
  label: string;
  /** Calculated value */
  value: number;
  /** Engineering unit */
  unit: string;
  /** Typical conventional activated sludge lower bound */
  typicalMin: number;
  /** Typical conventional activated sludge upper bound */
  typicalMax: number;
  /** Whether the value falls inside the typical CAS operating envelope */
  inRange: boolean;
}

export interface ActivatedSludgeResult {
  /** Mixed Liquor Volatile Suspended Solids X [mg/L = g/m³] */
  mlvssMgL: number;
  /** Observed biomass yield coefficient Y_obs [g VSS / g BOD5] */
  observedYield: number;
  /** Required aeration tank volume V [m³] */
  aerationVolumeM3: number;
  /** Hydraulic Retention Time HRT [d] */
  hrtDays: number;
  /** Hydraulic Retention Time HRT [h] */
  hrtHours: number;
  /** Solids Retention Time / MCRT verified from biomass inventory [d] */
  srtDays: number;
  /** Food-to-Microorganism ratio based on MLVSS (F/M) [g BOD5 / (g MLVSS·d)] */
  fmRatio: number;
  /** Food-to-Microorganism ratio based on MLSS [g BOD5 / (g MLSS·d)] */
  fmRatioMlss: number;
  /** Volumetric BOD loading rate (OLR) [kg BOD5 / (m³·d)] */
  volumetricLoadingKgBodPerM3Day: number;
  /** Influent BOD mass load [kg BOD5 / d] */
  influentBodLoadKgPerDay: number;
  /** BOD5 mass removed per day [kg BOD5 / d] */
  bodRemovedKgPerDay: number;
  /** BOD5 removal efficiency [%] */
  bodRemovalEfficiencyPct: number;
  /** Net waste activated sludge production P_x,vss [kg VSS / d] */
  biomassWastedKgVssPerDay: number;
  /** Estimated total suspended solids wasted P_x,tss [kg TSS / d] */
  biomassWastedKgTssPerDay: number;
  /** Return Activated Sludge recycle ratio R = Q_r / Q [dimensionless] */
  rasRecycleRatio: number;
  /** Return Activated Sludge flowrate Q_r [m³/d] */
  rasFlowM3PerDay: number;
  /** Theoretical carbonaceous oxygen demand R_o [kg O2 / d] */
  oxygenDemandKgPerDay: number;
  /** Theoretical carbonaceous oxygen demand [kg O2 / h] */
  oxygenDemandKgPerHour: number;
  /** Specific oxygen demand per kg BOD5 removed [kg O2 / kg BOD5] */
  specificOxygenDemand: number;
  /** Typical conventional activated sludge (CAS) design range diagnostics */
  designRangeChecks: RangeCheckItem[];
}

/**
 * Default design inputs representing a textbook conventional activated sludge
 * benchmark case (NOT data from a real factory in Thailand).
 */
export const DEFAULT_ACTIVATED_SLUDGE_INPUT: ActivatedSludgeInput = {
  flowM3PerDay: 2500, // Q [m³/d]
  influentBodMgL: 250, // S0 [mg/L]
  effluentBodMgL: 12, // S [mg/L]
  mlssMgL: 3000, // X_MLSS [mg/L]
  mlvssFraction: 0.8, // MLVSS/MLSS [-]
  srtDays: 10, // theta_c [d]
  returnSludgeConcentrationMgL: 8000, // X_r [mg/L]
  yieldCoeffY: 0.6, // Y [g VSS / g BOD5]
  decayCoeffKd: 0.06, // k_d [d⁻¹]
  bodUltFactor: 0.68, // f = BOD5 / BOD_L [-]
};

/** Oxygen equivalent of bacterial cell tissue (C5H7NO2) [g O2 / g VSS] */
export const CELL_OXYGEN_EQUIVALENT = 1.42;

/**
 * Validates physical and numerical constraints for Activated Sludge sizing.
 * Throws descriptive errors for invalid engineering inputs.
 */
export function validateActivatedSludgeInput(input: ActivatedSludgeInput): void {
  if (!Number.isFinite(input.flowM3PerDay) || input.flowM3PerDay <= 0) {
    throw new Error("Influent flowrate Q must be greater than 0 m³/d.");
  }
  if (!Number.isFinite(input.influentBodMgL) || input.influentBodMgL <= 0) {
    throw new Error("Influent BOD5 (S0) must be greater than 0 mg/L.");
  }
  if (!Number.isFinite(input.effluentBodMgL) || input.effluentBodMgL < 0) {
    throw new Error("Effluent BOD5 (S) cannot be negative.");
  }
  if (input.effluentBodMgL >= input.influentBodMgL) {
    throw new Error("Target effluent BOD5 (S) must be less than influent BOD5 (S0).");
  }
  if (!Number.isFinite(input.mlssMgL) || input.mlssMgL <= 0) {
    throw new Error("MLSS concentration must be greater than 0 mg/L.");
  }
  if (
    !Number.isFinite(input.mlvssFraction) ||
    input.mlvssFraction <= 0 ||
    input.mlvssFraction > 1
  ) {
    throw new Error("MLVSS/MLSS fraction must be between 0 and 1.");
  }
  if (!Number.isFinite(input.srtDays) || input.srtDays <= 0) {
    throw new Error("SRT/MCRT (theta_c) must be greater than 0 days.");
  }
  if (
    !Number.isFinite(input.returnSludgeConcentrationMgL) ||
    input.returnSludgeConcentrationMgL <= input.mlssMgL
  ) {
    throw new Error("RAS concentration (X_r) must be strictly greater than MLSS.");
  }
  if (!Number.isFinite(input.yieldCoeffY) || input.yieldCoeffY <= 0) {
    throw new Error("Yield coefficient Y must be greater than 0 g VSS/g BOD5.");
  }
  if (!Number.isFinite(input.decayCoeffKd) || input.decayCoeffKd < 0) {
    throw new Error("Endogenous decay coefficient k_d cannot be negative.");
  }
  if (
    !Number.isFinite(input.bodUltFactor) ||
    input.bodUltFactor <= 0 ||
    input.bodUltFactor > 1
  ) {
    throw new Error("BOD5/BOD_L factor f must be between 0 and 1.");
  }
}

/**
 * Calculates Activated Sludge reactor sizing, solids recycle, and oxygen demand
 * using steady-state Metcalf & Eddy mass-balance equations.
 */
export function calculateActivatedSludge(
  input: ActivatedSludgeInput
): ActivatedSludgeResult {
  validateActivatedSludgeInput(input);

  const {
    flowM3PerDay: Q, // [m³/d]
    influentBodMgL: S0, // [g/m³]
    effluentBodMgL: S, // [g/m³]
    mlssMgL: X_mlss, // [g/m³]
    mlvssFraction, // [-]
    srtDays: thetaC, // [d]
    returnSludgeConcentrationMgL: X_r, // [g/m³]
    yieldCoeffY: Y, // [g VSS / g BOD5]
    decayCoeffKd: kd, // [d⁻¹]
    bodUltFactor: f, // [-]
  } = input;

  // 1. Mixed liquor volatile suspended solids X [mg/L = g/m³]
  const mlvssMgL = X_mlss * mlvssFraction;

  // 2. Observed yield Y_obs = Y / (1 + k_d * theta_c) [g VSS / g BOD5]
  const observedYield = Y / (1 + kd * thetaC);

  // 3. Aeration tank volume V = [Q * Y * theta_c * (S0 - S)] / [X * (1 + k_d * theta_c)] [m³]
  const deltaS = S0 - S; // [g BOD5 / m³]
  const aerationVolumeM3 = (Q * observedYield * thetaC * deltaS) / mlvssMgL;

  // 4. Hydraulic retention time HRT = V / Q [d] and [h]
  const hrtDays = aerationVolumeM3 / Q;
  const hrtHours = hrtDays * 24;

  // 5. Food-to-Microorganism ratio F/M = (Q * S0) / (V * X) [g BOD5 / (g MLVSS·d)]
  const fmRatio = (Q * S0) / (aerationVolumeM3 * mlvssMgL);
  const fmRatioMlss = (Q * S0) / (aerationVolumeM3 * X_mlss);

  // 6. Volumetric BOD loading rate (OLR) [kg BOD5 / (m³·d)]
  const influentBodLoadKgPerDay = (Q * S0) / 1000;
  const bodRemovedKgPerDay = (Q * deltaS) / 1000;
  const bodRemovalEfficiencyPct = (deltaS / S0) * 100;
  const volumetricLoadingKgBodPerM3Day =
    influentBodLoadKgPerDay / aerationVolumeM3;

  // 7. Biomass wasted P_x,vss = Q * Y_obs * (S0 - S) / 1000 [kg VSS/d]
  const biomassWastedKgVssPerDay = observedYield * bodRemovedKgPerDay;
  const biomassWastedKgTssPerDay = biomassWastedKgVssPerDay / mlvssFraction;

  // Verify SRT/MCRT = (V * X / 1000) / P_x,vss [d]
  const srtCheckDays = (aerationVolumeM3 * mlvssMgL) / 1000 / biomassWastedKgVssPerDay;

  // 8. Return Activated Sludge recycle ratio R = X_MLSS / (X_r - X_MLSS) [-]
  const rasRecycleRatio = X_mlss / (X_r - X_mlss);
  const rasFlowM3PerDay = rasRecycleRatio * Q;

  // 9. Carbonaceous oxygen demand R_o = [Q*(S0 - S)/(1000*f)] - 1.42 * P_x,vss [kg O2/d]
  const rawOxygenDemandKgPerDay =
    bodRemovedKgPerDay / f - CELL_OXYGEN_EQUIVALENT * biomassWastedKgVssPerDay;
  const oxygenDemandKgPerDay = Math.max(0, rawOxygenDemandKgPerDay);
  const oxygenDemandKgPerHour = oxygenDemandKgPerDay / 24;
  const specificOxygenDemand = oxygenDemandKgPerDay / bodRemovedKgPerDay;

  // 10. Typical conventional activated sludge (CAS) operating range checks
  const designRangeChecks: RangeCheckItem[] = [
    {
      key: "hrtHours",
      label: "HRT",
      value: hrtHours,
      unit: "h",
      typicalMin: 4,
      typicalMax: 8,
      inRange: hrtHours >= 4 && hrtHours <= 8,
    },
    {
      key: "fmRatio",
      label: "F/M Ratio",
      value: fmRatio,
      unit: "kg BOD/(kg MLVSS·d)",
      typicalMin: 0.2,
      typicalMax: 0.4,
      inRange: fmRatio >= 0.2 && fmRatio <= 0.4,
    },
    {
      key: "srtDays",
      label: "SRT / MCRT",
      value: srtCheckDays,
      unit: "d",
      typicalMin: 5,
      typicalMax: 15,
      inRange: srtCheckDays >= 5 && srtCheckDays <= 15,
    },
    {
      key: "rasRatio",
      label: "RAS Ratio (R)",
      value: rasRecycleRatio,
      unit: "Q_r / Q",
      typicalMin: 0.25,
      typicalMax: 1.0,
      inRange: rasRecycleRatio >= 0.25 && rasRecycleRatio <= 1.0,
    },
  ];

  return {
    mlvssMgL,
    observedYield,
    aerationVolumeM3,
    hrtDays,
    hrtHours,
    srtDays: srtCheckDays,
    fmRatio,
    fmRatioMlss,
    volumetricLoadingKgBodPerM3Day,
    influentBodLoadKgPerDay,
    bodRemovedKgPerDay,
    bodRemovalEfficiencyPct,
    biomassWastedKgVssPerDay,
    biomassWastedKgTssPerDay,
    rasRecycleRatio,
    rasFlowM3PerDay,
    oxygenDemandKgPerDay,
    oxygenDemandKgPerHour,
    specificOxygenDemand,
    designRangeChecks,
  };
}
