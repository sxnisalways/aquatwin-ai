/**
 * Thai Industrial Effluent Standard Compliance Checker (B.E. 2560 / 2017)
 *
 * Supports two regulation modes:
 *   1. "factory_2560"      — Ministry of Industry Notification on Industrial Effluent
 *                            Standards B.E. 2560 (direct discharge to public waterways).
 *   2. "industrial_estate" — Typical pretreatment limits for discharge into a central
 *                            wastewater treatment plant inside an industrial estate (IEAT).
 *                            NOTE: Individual industrial estates in Thailand may enforce
 *                            stricter or estate-specific permit thresholds; always verify
 *                            against the specific estate's latest official announcement.
 */

export type RegulationMode = "factory_2560" | "industrial_estate";

export type EffluentParameterKey =
  | "bod"
  | "cod"
  | "tss"
  | "tkn"
  | "oilAndGrease"
  | "pH"
  | "temperatureC";

export interface EffluentMeasurement {
  /** Biochemical Oxygen Demand (BOD5) [mg/L] */
  bod: number;
  /** Chemical Oxygen Demand (COD) [mg/L] */
  cod: number;
  /** Total Suspended Solids (TSS) [mg/L] */
  tss: number;
  /** Total Kjeldahl Nitrogen (TKN) [mg/L] */
  tkn: number;
  /** Oil & Grease [mg/L] */
  oilAndGrease: number;
  /** Acidity/Alkalinity pH [-] */
  pH: number;
  /** Water Temperature [°C] */
  temperatureC: number;
}

export interface ParameterLimit {
  key: EffluentParameterKey;
  label: string;
  unit: string;
  /** Lower bound (inclusive), defined for ranged limits such as pH */
  min?: number;
  /** Upper bound (inclusive) */
  max: number;
  /** Human-readable standard expression */
  ruleText: string;
}

export interface RegulationStandard {
  mode: RegulationMode;
  titleTh: string;
  titleEn: string;
  referenceNote: string;
  limits: Record<EffluentParameterKey, ParameterLimit>;
}

export interface ParameterComplianceResult {
  key: EffluentParameterKey;
  label: string;
  unit: string;
  measuredValue: number;
  min?: number;
  max: number;
  ruleText: string;
  passed: boolean;
  /** Signed margin from violated bound (negative means below min, positive means above max; 0 if passing) */
  exceedance: number;
  status: "PASS" | "FAIL";
  reason: string;
}

export interface ComplianceReport {
  mode: RegulationMode;
  standardTitleTh: string;
  standardTitleEn: string;
  referenceNote: string;
  overallStatus: "PASS" | "FAIL";
  passedCount: number;
  failedCount: number;
  totalCount: number;
  parameters: ParameterComplianceResult[];
  failedParameters: EffluentParameterKey[];
}

export const THAI_LAW_PARAMETER_ORDER: EffluentParameterKey[] = [
  "bod",
  "cod",
  "tss",
  "tkn",
  "oilAndGrease",
  "pH",
  "temperatureC",
];

/**
 * Mode 1: Notification of the Ministry of Industry B.E. 2560 (2017)
 * General industrial effluent discharged into public receiving waters.
 */
export const FACTORY_2560_LIMITS: Record<EffluentParameterKey, ParameterLimit> = {
  bod: {
    key: "bod",
    label: "BOD5",
    unit: "mg/L",
    max: 20,
    ruleText: "≤ 20 mg/L",
  },
  cod: {
    key: "cod",
    label: "COD",
    unit: "mg/L",
    max: 120,
    ruleText: "≤ 120 mg/L",
  },
  tss: {
    key: "tss",
    label: "TSS",
    unit: "mg/L",
    max: 50,
    ruleText: "≤ 50 mg/L",
  },
  tkn: {
    key: "tkn",
    label: "TKN",
    unit: "mg/L",
    max: 100,
    ruleText: "≤ 100 mg/L",
  },
  oilAndGrease: {
    key: "oilAndGrease",
    label: "Oil & Grease",
    unit: "mg/L",
    max: 5,
    ruleText: "≤ 5 mg/L",
  },
  pH: {
    key: "pH",
    label: "pH",
    unit: "-",
    min: 5.5,
    max: 9.0,
    ruleText: "5.5 – 9.0",
  },
  temperatureC: {
    key: "temperatureC",
    label: "Temperature",
    unit: "°C",
    max: 40,
    ruleText: "≤ 40 °C",
  },
};

/**
 * Mode 2: Industrial Estate Central WWTP Acceptance Limits (IEAT Benchmark)
 * Typical Thai pretreatment guidelines for effluent routed to a central biological
 * treatment facility rather than discharged directly to a public waterway.
 * NOTE: Estate-specific permits (e.g., Map Ta Phut, Eastern Seaboard, Amata) can vary;
 * verify actual site permit requirements before regulatory filing.
 */
export const INDUSTRIAL_ESTATE_LIMITS: Record<EffluentParameterKey, ParameterLimit> = {
  bod: {
    key: "bod",
    label: "BOD5",
    unit: "mg/L",
    max: 500,
    ruleText: "≤ 500 mg/L",
  },
  cod: {
    key: "cod",
    label: "COD",
    unit: "mg/L",
    max: 750,
    ruleText: "≤ 750 mg/L",
  },
  tss: {
    key: "tss",
    label: "TSS",
    unit: "mg/L",
    max: 200,
    ruleText: "≤ 200 mg/L",
  },
  tkn: {
    key: "tkn",
    label: "TKN",
    unit: "mg/L",
    max: 100,
    ruleText: "≤ 100 mg/L",
  },
  oilAndGrease: {
    key: "oilAndGrease",
    label: "Oil & Grease",
    unit: "mg/L",
    max: 15,
    ruleText: "≤ 15 mg/L",
  },
  pH: {
    key: "pH",
    label: "pH",
    unit: "-",
    min: 5.5,
    max: 9.0,
    ruleText: "5.5 – 9.0",
  },
  temperatureC: {
    key: "temperatureC",
    label: "Temperature",
    unit: "°C",
    max: 40,
    ruleText: "≤ 40 °C",
  },
};

export const REGULATION_STANDARDS: Record<RegulationMode, RegulationStandard> = {
  factory_2560: {
    mode: "factory_2560",
    titleTh: "มาตรฐานน้ำทิ้งโรงงานอุตสาหกรรม พ.ศ. 2560",
    titleEn: "Factory Effluent Standard B.E. 2560",
    referenceNote:
      "ประกาศกระทรวงอุตสาหกรรม พ.ศ. 2560 (ระบายลงแหล่งน้ำสาธารณะ) — อ้างอิงเกณฑ์ทั่วไปเพื่อการศึกษาและการคำนวณเปรียบเทียบ",
    limits: FACTORY_2560_LIMITS,
  },
  industrial_estate: {
    mode: "industrial_estate",
    titleTh: "เกณฑ์น้ำทิ้งส่งเข้าระบบบำบัดส่วนกลางนิคมอุตสาหกรรม",
    titleEn: "Industrial Estate Central WWTP Criteria (Benchmark)",
    referenceNote:
      "ค่าเกณฑ์อ้างอิงทั่วไปสำหรับน้ำทิ้งก่อนเข้าสู่ระบบบำบัดส่วนกลางนิคมอุตสาหกรรม (IEAT benchmark) — ค่าจริงอาจต่างกันตามประกาศเฉพาะของแต่ละนิคมฯ",
    limits: INDUSTRIAL_ESTATE_LIMITS,
  },
};

/** Default compliant effluent benchmark sample for UI initialization */
export const DEFAULT_EFFLUENT_MEASUREMENT: EffluentMeasurement = {
  bod: 12,
  cod: 68,
  tss: 24,
  tkn: 35,
  oilAndGrease: 2.0,
  pH: 7.2,
  temperatureC: 30,
};

/**
 * Evaluates measured effluent parameters against the selected Thai regulation mode.
 */
export function evaluateThaiLawCompliance(
  measurement: EffluentMeasurement,
  mode: RegulationMode = "factory_2560"
): ComplianceReport {
  const standard = REGULATION_STANDARDS[mode];
  const parameters: ParameterComplianceResult[] = THAI_LAW_PARAMETER_ORDER.map(
    (key) => {
      const limit = standard.limits[key];
      const value = measurement[key];

      if (!Number.isFinite(value)) {
        return {
          key,
          label: limit.label,
          unit: limit.unit,
          measuredValue: value,
          min: limit.min,
          max: limit.max,
          ruleText: limit.ruleText,
          passed: false,
          exceedance: Number.NaN,
          status: "FAIL",
          reason: "Invalid numeric value",
        };
      }

      const belowMin = limit.min !== undefined && value < limit.min;
      const aboveMax = value > limit.max;
      const passed = !belowMin && !aboveMax;

      let exceedance = 0;
      let reason = `Within limit (${limit.ruleText})`;

      if (belowMin && limit.min !== undefined) {
        exceedance = Number((value - limit.min).toFixed(4));
        reason = `Below minimum (${value} < ${limit.min})`;
      } else if (aboveMax) {
        exceedance = Number((value - limit.max).toFixed(4));
        reason = `Exceeds maximum (${value} > ${limit.max})`;
      }

      return {
        key,
        label: limit.label,
        unit: limit.unit,
        measuredValue: value,
        min: limit.min,
        max: limit.max,
        ruleText: limit.ruleText,
        passed,
        exceedance,
        status: passed ? "PASS" : "FAIL",
        reason,
      };
    }
  );

  const failedParameters = parameters
    .filter((item) => !item.passed)
    .map((item) => item.key);
  const passedCount = parameters.length - failedParameters.length;
  const failedCount = failedParameters.length;

  return {
    mode,
    standardTitleTh: standard.titleTh,
    standardTitleEn: standard.titleEn,
    referenceNote: standard.referenceNote,
    overallStatus: failedCount === 0 ? "PASS" : "FAIL",
    passedCount,
    failedCount,
    totalCount: parameters.length,
    parameters,
    failedParameters,
  };
}
