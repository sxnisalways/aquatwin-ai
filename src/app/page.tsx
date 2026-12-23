"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Droplets,
  FlaskConical,
  Gauge,
  Info,
  Printer,
  RotateCcw,
  Scale,
  ShieldCheck,
  Wind,
  XCircle,
} from "lucide-react";
import {
  ActivatedSludgeInput,
  DEFAULT_ACTIVATED_SLUDGE_INPUT,
  calculateActivatedSludge,
} from "@/lib/engineering/activatedSludge";
import {
  DEFAULT_EFFLUENT_MEASUREMENT,
  EffluentMeasurement,
  RegulationMode,
  evaluateThaiLawCompliance,
} from "@/lib/regulations/thaiLaw2560";
import {
  CompiledTreeEnsemble,
  SoftSensorFeatureVector,
  V1_TREE_ENGINE_CONSTRAINTS,
  createPlaceholderSoftSensorResult,
  loadCompiledModelFromUrl,
  predictAndExplainSoftSensor,
} from "@/lib/ml/treeEngine";
import {
  OptimizerTargetLimit,
  optimizeAerationSetpoint,
} from "@/lib/ml/aerationOptimizer";
import Bsm2ScenarioChart, {
  Bsm2ScenarioPoint,
  Bsm2ScenariosPayload,
  ScenarioId,
} from "@/components/Bsm2ScenarioChart";
import AerationOptimizerCard from "@/components/AerationOptimizerCard";

type NumericFieldConfig<T> = {
  key: keyof T;
  label: string;
  unit: string;
  step: number;
  min?: number;
  max?: number;
  hint?: string;
};

const PROCESS_INPUT_FIELDS: NumericFieldConfig<ActivatedSludgeInput>[] = [
  {
    key: "flowM3PerDay",
    label: "Flowrate (Q)",
    unit: "m³/d",
    step: 50,
    min: 1,
    hint: "อัตราการไหลน้ำเสียเข้าระบบ",
  },
  {
    key: "influentBodMgL",
    label: "Influent BOD₅ (S₀)",
    unit: "mg/L",
    step: 5,
    min: 1,
    hint: "ค่าความสกปรก BOD₅ ขาเข้า",
  },
  {
    key: "effluentBodMgL",
    label: "Target Effluent BOD₅ (S)",
    unit: "mg/L",
    step: 1,
    min: 0,
    hint: "ค่า BOD₅ เป้าหมายขาออก",
  },
  {
    key: "mlssMgL",
    label: "MLSS (X_MLSS)",
    unit: "mg/L",
    step: 100,
    min: 100,
    hint: "ความเข้มข้นตะกอนในถังเติมอากาศ",
  },
  {
    key: "mlvssFraction",
    label: "MLVSS / MLSS Ratio",
    unit: "-",
    step: 0.01,
    min: 0.1,
    max: 1,
    hint: "ค่าทั่วไป 0.75–0.85",
  },
  {
    key: "srtDays",
    label: "SRT / MCRT (θc)",
    unit: "d",
    step: 0.5,
    min: 0.5,
    hint: "อายุตะกอน (CAS: 5–15 d)",
  },
  {
    key: "returnSludgeConcentrationMgL",
    label: "RAS Concentration (X_r)",
    unit: "mg/L",
    step: 200,
    min: 500,
    hint: "ความเข้มข้นตะกอนหมุนเวียนกลับ",
  },
  {
    key: "yieldCoeffY",
    label: "Yield Coefficient (Y)",
    unit: "g VSS/g BOD",
    step: 0.02,
    min: 0.1,
    max: 1.5,
    hint: "ค่าทั่วไป 0.40–0.80",
  },
  {
    key: "decayCoeffKd",
    label: "Decay Coeff (k_d)",
    unit: "d⁻¹",
    step: 0.005,
    min: 0,
    max: 0.5,
    hint: "ค่าทั่วไป 0.04–0.10",
  },
  {
    key: "bodUltFactor",
    label: "BOD₅ / BOD_L Factor (f)",
    unit: "-",
    step: 0.01,
    min: 0.1,
    max: 1,
    hint: "Metcalf & Eddy default: 0.68",
  },
];

const EFFLUENT_INPUT_FIELDS: NumericFieldConfig<EffluentMeasurement>[] = [
  { key: "bod", label: "BOD₅", unit: "mg/L", step: 1, min: 0 },
  { key: "cod", label: "COD", unit: "mg/L", step: 5, min: 0 },
  { key: "tss", label: "TSS", unit: "mg/L", step: 1, min: 0 },
  { key: "tkn", label: "TKN", unit: "mg/L", step: 1, min: 0 },
  { key: "oilAndGrease", label: "Oil & Grease", unit: "mg/L", step: 0.5, min: 0 },
  { key: "pH", label: "pH", unit: "-", step: 0.1, min: 0, max: 14 },
  { key: "temperatureC", label: "Temperature", unit: "°C", step: 0.5, min: 0, max: 100 },
];

const EFFLUENT_PRESETS: {
  id: string;
  label: string;
  description: string;
  values: EffluentMeasurement;
}[] = [
  {
    id: "pass",
    label: "เคส 1: ผ่านเกณฑ์",
    description: "ผ่านทุกพารามิเตอร์ พ.ศ. 2560",
    values: {
      bod: 12,
      cod: 68,
      tss: 24,
      tkn: 35,
      oilAndGrease: 2.0,
      pH: 7.2,
      temperatureC: 30,
    },
  },
  {
    id: "bod_cod_fail",
    label: "เคส 2: เกิน BOD/COD",
    description: "เกินเกณฑ์โรงงานทั่วไป แต่ลองสลับโหมดนิคมฯ ได้",
    values: {
      bod: 48,
      cod: 215,
      tss: 42,
      tkn: 62,
      oilAndGrease: 3.5,
      pH: 7.0,
      temperatureC: 32,
    },
  },
  {
    id: "ph_temp_fail",
    label: "เคส 3: pH/Temp นอกช่วง",
    description: "ค่ากรดและอุณหภูมิเกินขีดจำกัดทั้ง 2 โหมด",
    values: {
      bod: 16,
      cod: 95,
      tss: 30,
      tkn: 40,
      oilAndGrease: 2.5,
      pH: 4.8,
      temperatureC: 43.5,
    },
  },
];

type SoftSensorFieldConfig = {
  key: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
};

const SOFT_SENSOR_FIELDS: SoftSensorFieldConfig[] = [
  { key: "Influent_BOD_mgL", label: "Influent BOD₅", unit: "mg/L", min: 35, max: 580, step: 5, defaultValue: 194 },
  { key: "Influent_COD_mgL", label: "Influent COD", unit: "mg/L", min: 80, max: 1100, step: 10, defaultValue: 376 },
  { key: "Influent_TSS_mgL", label: "Influent TSS", unit: "mg/L", min: 45, max: 715, step: 5, defaultValue: 207 },
  { key: "Influent_TKN_mgL", label: "Influent TKN", unit: "mg/L", min: 5, max: 105, step: 1, defaultValue: 52.8 },
  { key: "Flow_m3d", label: "Flowrate (Q)", unit: "m³/d", min: 5000, max: 86000, step: 250, defaultValue: 18264 },
  { key: "MLSS_mgL", label: "MLSS (R5)", unit: "mg/L", min: 1700, max: 5250, step: 50, defaultValue: 3055 },
  { key: "DO_mgL", label: "DO (R5)", unit: "mg/L", min: 0.01, max: 6.75, step: 0.05, defaultValue: 2.32 },
  { key: "Temp_C", label: "Temperature", unit: "°C", min: 9.5, max: 20.5, step: 0.25, defaultValue: 15.0 },
];

const SOFT_SENSOR_FIELD_MAP: Record<string, SoftSensorFieldConfig> =
  Object.fromEntries(SOFT_SENSOR_FIELDS.map((f) => [f.key, f]));

const DEFAULT_SOFT_SENSOR_FEATURES: Record<string, number> = Object.fromEntries(
  SOFT_SENSOR_FIELDS.map((f) => [f.key, f.defaultValue])
);

const SOFT_SENSOR_PRESETS: {
  id: string;
  label: string;
  values: Record<string, number>;
}[] = [
  {
    id: "dry_normal",
    label: "Dry Normal (BSM2)",
    values: {
      Influent_BOD_mgL: 194,
      Influent_COD_mgL: 376,
      Influent_TSS_mgL: 207,
      Influent_TKN_mgL: 52.8,
      Flow_m3d: 18264,
      MLSS_mgL: 3055,
      DO_mgL: 2.32,
      Temp_C: 15.0,
    },
  },
  {
    id: "storm_low_do",
    label: "Storm Shock + Low DO",
    values: {
      Influent_BOD_mgL: 350,
      Influent_COD_mgL: 680,
      Influent_TSS_mgL: 440,
      Influent_TKN_mgL: 65,
      Flow_m3d: 72000,
      MLSS_mgL: 4800,
      DO_mgL: 0.02,
      Temp_C: 13.0,
    },
  },
];

const THAI_LAW_2560_BOD_LIMIT_MGL = 20;

function formatNumber(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return "—";
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function pointFeaturesToMap(values: number[]): Record<string, number> {
  const next: Record<string, number> = {};
  for (let i = 0; i < SOFT_SENSOR_FIELDS.length; i++) {
    next[SOFT_SENSOR_FIELDS[i].key] = values[i] ?? SOFT_SENSOR_FIELDS[i].defaultValue;
  }
  return next;
}

export default function HomePage() {
  const [designInput, setDesignInput] = useState<ActivatedSludgeInput>(
    DEFAULT_ACTIVATED_SLUDGE_INPUT
  );
  const [effluent, setEffluent] = useState<EffluentMeasurement>(
    DEFAULT_EFFLUENT_MEASUREMENT
  );
  const [regulationMode, setRegulationMode] =
    useState<RegulationMode>("factory_2560");
  const [mlFeatures, setMlFeatures] = useState<Record<string, number>>(
    DEFAULT_SOFT_SENSOR_FEATURES
  );
  const [compiledModel, setCompiledModel] =
    useState<CompiledTreeEnsemble | null>(null);
  const [modelLoading, setModelLoading] = useState<boolean>(true);
  const [modelError, setModelError] = useState<string | null>(null);

  const [bsm2Data, setBsm2Data] = useState<Bsm2ScenariosPayload | null>(null);
  const [bsm2Error, setBsm2Error] = useState<string | null>(null);
  const [activeScenario, setActiveScenario] = useState<ScenarioId>("storm");
  const [selectedPointIdx, setSelectedPointIdx] = useState<number>(0);

  useEffect(() => {
    let active = true;
    setModelLoading(true);
    setModelError(null);
    loadCompiledModelFromUrl("/models/model.json")
      .then((ensemble) => {
        if (!active) return;
        setCompiledModel(ensemble);
        setModelLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setModelError(
          err instanceof Error ? err.message : "Failed to load model.json."
        );
        setModelLoading(false);
      });

    fetch("/data/bsm2_scenarios.json", { cache: "no-store" })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Failed to load bsm2_scenarios.json (HTTP ${res.status}).`);
        }
        return (await res.json()) as Bsm2ScenariosPayload;
      })
      .then((payload) => {
        if (!active) return;
        setBsm2Data(payload);
        // Default focus: Storm Shock peak point so reviewers immediately see dynamic behavior
        const stormPts = payload.scenarios.storm.points;
        let peakIdx = 0;
        for (let i = 1; i < stormPts.length; i++) {
          if (stormPts[i].bod_eff > stormPts[peakIdx].bod_eff) peakIdx = i;
        }
        setSelectedPointIdx(peakIdx);
        setMlFeatures(pointFeaturesToMap(stormPts[peakIdx].f));
      })
      .catch((err) => {
        if (!active) return;
        setBsm2Error(
          err instanceof Error ? err.message : "Failed to load BSM2 scenarios."
        );
      });

    return () => {
      active = false;
    };
  }, []);

  const handleSelectScenario = (id: ScenarioId) => {
    setActiveScenario(id);
    const scenario = bsm2Data?.scenarios[id];
    if (!scenario || scenario.points.length === 0) return;
    let peakIdx = 0;
    for (let i = 1; i < scenario.points.length; i++) {
      if (scenario.points[i].bod_eff > scenario.points[peakIdx].bod_eff) {
        peakIdx = i;
      }
    }
    setSelectedPointIdx(peakIdx);
    setMlFeatures(pointFeaturesToMap(scenario.points[peakIdx].f));
  };

  const handleSelectScenarioPoint = (idx: number, point: Bsm2ScenarioPoint) => {
    setSelectedPointIdx(idx);
    setMlFeatures(pointFeaturesToMap(point.f));
  };

  const sizingOutcome = useMemo(() => {
    try {
      return {
        result: calculateActivatedSludge(designInput),
        error: null as string | null,
      };
    } catch (err) {
      return {
        result: null,
        error: err instanceof Error ? err.message : "Invalid process input.",
      };
    }
  }, [designInput]);

  const compliance = useMemo(
    () => evaluateThaiLawCompliance(effluent, regulationMode),
    [effluent, regulationMode]
  );

  const softSensorResult = useMemo(() => {
    if (!compiledModel) {
      return createPlaceholderSoftSensorResult();
    }
    const vector: SoftSensorFeatureVector = {};
    for (const field of SOFT_SENSOR_FIELDS) {
      const val = mlFeatures[field.key];
      vector[field.key] = Number.isFinite(val) ? val : null;
    }
    return predictAndExplainSoftSensor(compiledModel, vector);
  }, [compiledModel, mlFeatures]);

  const maxAbsShap = useMemo(() => {
    if (softSensorResult.shapContributions.length === 0) return 1;
    const peak = Math.max(
      ...softSensorResult.shapContributions.map((c) => Math.abs(c.shapValue))
    );
    return peak > 1e-6 ? peak : 1;
  }, [softSensorResult.shapContributions]);

  const shapSum = useMemo(
    () =>
      softSensorResult.shapContributions.reduce(
        (acc, c) => acc + c.shapValue,
        0
      ),
    [softSensorResult.shapContributions]
  );

  const [optimizerTargetLimit, setOptimizerTargetLimit] =
    useState<OptimizerTargetLimit>(20);

  const optimizationResult = useMemo(() => {
    if (!compiledModel) return null;
    return optimizeAerationSetpoint(
      compiledModel,
      mlFeatures,
      optimizerTargetLimit
    );
  }, [compiledModel, mlFeatures, optimizerTargetLimit]);

  const handleApplyOptimalDo = (optimalDoMgL: number) => {
    setMlFeatures((prev) => ({
      ...prev,
      DO_mgL: Number(optimalDoMgL.toFixed(2)),
    }));
  };

  const handlePrintReport = () => {
    if (typeof window !== "undefined") {
      window.print();
    }
  };

  const handleMlFeatureChange = (key: string, rawValue: string) => {
    const parsed = Number(rawValue);
    if (!Number.isFinite(parsed)) return;
    setMlFeatures((prev) => ({ ...prev, [key]: parsed }));
  };

  const handleDesignChange = (
    key: keyof ActivatedSludgeInput,
    rawValue: string
  ) => {
    const parsed = Number(rawValue);
    setDesignInput((prev) => ({
      ...prev,
      [key]: rawValue === "" ? Number.NaN : parsed,
    }));
  };

  const handleEffluentChange = (
    key: keyof EffluentMeasurement,
    rawValue: string
  ) => {
    const parsed = Number(rawValue);
    setEffluent((prev) => ({
      ...prev,
      [key]: rawValue === "" ? Number.NaN : parsed,
    }));
  };

  const handleSyncTargetBod = () => {
    if (Number.isFinite(designInput.effluentBodMgL)) {
      setEffluent((prev) => ({
        ...prev,
        bod: designInput.effluentBodMgL,
      }));
    }
  };

  const handleResetAll = () => {
    setDesignInput(DEFAULT_ACTIVATED_SLUDGE_INPUT);
    setEffluent(DEFAULT_EFFLUENT_MEASUREMENT);
    setRegulationMode("factory_2560");
    setOptimizerTargetLimit(20);
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-cyan-50/60 via-slate-50 to-slate-100">
      {/* Header (hidden during print) */}
      <header className="no-print sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#0B192C] to-cyan-700 text-cyan-300 shadow-sm">
              <Droplets className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-slate-900 sm:text-xl">
                  AquaTwin AI
                </h1>
                <span className="rounded-full bg-cyan-100 px-2.5 py-0.5 text-xs font-semibold text-cyan-800">
                  V1–V3 Digital Twin
                </span>
              </div>
              <p className="text-xs text-slate-600 sm:text-sm">
                Activated Sludge Sizing · Thai Law B.E. 2560 · IWA BSM2 &amp; TreeSHAP · AI Aeration Optimizer
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              data-testid="print-report-btn"
              onClick={handlePrintReport}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#0B192C] px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-slate-800 active:scale-[0.98]"
            >
              <Printer className="h-3.5 w-3.5" />
              Export / Print Report (PDF)
            </button>
            <button
              type="button"
              onClick={handleResetAll}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-sm transition hover:bg-slate-50 active:scale-[0.98]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              รีเซ็ตค่าเริ่มต้น
            </button>
          </div>
        </div>
      </header>

      <main className="no-print mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6 lg:px-8">
        {/* Data Transparency Banner (Mandatory Guardrail) */}
        <section
          aria-label="Data Transparency Banner"
          data-testid="transparency-banner"
          className="flex items-start gap-3 rounded-2xl border border-amber-300/80 bg-amber-50/90 p-4 text-amber-950 shadow-sm"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div className="space-y-1 text-xs leading-relaxed sm:text-sm">
            <p className="font-semibold text-amber-900">
              Data Transparency Notice (ประกาศความโปร่งใสแหล่งที่มาข้อมูล)
            </p>
            <p className="text-amber-900/90">
              ระบบนี้ใช้<strong>สูตรวิศวกรรมสิ่งแวดล้อมมาตรฐาน</strong> (Metcalf &amp; Eddy 5th Ed.)
              และ<strong>ค่าพารามิเตอร์แบบ benchmark / simulator</strong> เพื่อการศึกษาและการจัดทำพอร์ตโฟลิโอเท่านั้น
              — <strong>ไม่ใช่ข้อมูลจริงจากโรงงานอุตสาหกรรมในประเทศไทย</strong>{" "}
              (ข้อมูลชุด benchmark ในอนาคต เช่น Kaggle Wastewater, Melbourne Industrial WWTP CC BY 4.0
              และ IWA BSM จะถูกระบุแหล่งที่มาอย่างชัดเจนทุกครั้ง)
            </p>
          </div>
        </section>

        {/* Main Responsive Grid */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Column: Inputs */}
          <div className="space-y-6 lg:col-span-5">
            {/* Activated Sludge Inputs */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-4 flex items-center gap-2.5 border-b border-slate-100 pb-3">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-50 text-cyan-700">
                  <FlaskConical className="h-4 w-4" />
                </div>
                <div>
                  <h2 className="text-base font-bold text-slate-900">
                    พารามิเตอร์ออกแบบ Activated Sludge
                  </h2>
                  <p className="text-xs text-slate-500">
                    Steady-state mass balance (Metcalf &amp; Eddy)
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {PROCESS_INPUT_FIELDS.map((field) => {
                  const val = designInput[field.key];
                  return (
                    <label
                      key={field.key}
                      className="flex flex-col gap-1 rounded-xl border border-slate-200/80 bg-slate-50/60 p-2.5 transition focus-within:border-cyan-500 focus-within:bg-white focus-within:ring-2 focus-within:ring-cyan-500/15"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-700">
                          {field.label}
                        </span>
                        <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-600">
                          {field.unit}
                        </span>
                      </div>
                      <input
                        type="number"
                        step={field.step}
                        min={field.min}
                        max={field.max}
                        value={Number.isFinite(val) ? val : ""}
                        onChange={(e) =>
                          handleDesignChange(field.key, e.target.value)
                        }
                        className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-sm font-medium text-slate-900 outline-none focus:border-cyan-500"
                      />
                      {field.hint && (
                        <span className="text-[11px] text-slate-500">
                          {field.hint}
                        </span>
                      )}
                    </label>
                  );
                })}
              </div>

              {sizingOutcome.error && (
                <div className="mt-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs font-medium text-rose-700">
                  <XCircle className="h-4 w-4 shrink-0" />
                  <span>{sizingOutcome.error}</span>
                </div>
              )}
            </section>

            {/* Effluent Compliance Inputs */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                    <Scale className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-base font-bold text-slate-900">
                      ค่าน้ำทิ้งสำหรับตรวจกฎหมายไทย
                    </h2>
                    <p className="text-xs text-slate-500">
                      ปรับค่าเพื่อตรวจผล PASS / FAIL แบบเรียลไทม์
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleSyncTargetBod}
                  className="rounded-lg bg-cyan-50 px-2.5 py-1 text-xs font-semibold text-cyan-800 transition hover:bg-cyan-100"
                >
                  ดึงค่า BOD₅ เป้าหมาย (S)
                </button>
              </div>

              {/* Quick Test Presets */}
              <div className="mb-4 flex flex-wrap gap-2">
                {EFFLUENT_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => setEffluent(preset.values)}
                    title={preset.description}
                    className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-cyan-400 hover:bg-cyan-50 hover:text-cyan-900"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {EFFLUENT_INPUT_FIELDS.map((field) => {
                  const val = effluent[field.key];
                  return (
                    <label
                      key={field.key}
                      className="flex flex-col gap-1 rounded-xl border border-slate-200/80 bg-slate-50/60 p-2.5 focus-within:border-teal-500 focus-within:bg-white"
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-semibold text-slate-700">
                          {field.label}
                        </span>
                        <span className="font-mono text-[10px] text-slate-500">
                          {field.unit}
                        </span>
                      </div>
                      <input
                        type="number"
                        step={field.step}
                        min={field.min}
                        max={field.max}
                        value={Number.isFinite(val) ? val : ""}
                        onChange={(e) =>
                          handleEffluentChange(field.key, e.target.value)
                        }
                        className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-sm font-medium text-slate-900 outline-none focus:border-teal-500"
                      />
                    </label>
                  );
                })}
              </div>
            </section>
          </div>

          {/* Right Column: Engineering Outputs, Regulation Checker, AI Soft-Sensor Placeholder */}
          <div className="space-y-6 lg:col-span-7">
            {/* Activated Sludge Outputs */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-50 text-sky-700">
                    <Activity className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-base font-bold text-slate-900">
                      ผลคำนวณออกแบบถังเติมอากาศ (Metcalf &amp; Eddy)
                    </h2>
                    <p className="text-xs text-slate-500">
                      Reactor Sizing, Solids Recycle &amp; Carbonaceous Oxygen Demand
                    </p>
                  </div>
                </div>
                {sizingOutcome.result && (
                  <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700">
                    BOD₅ Removal{" "}
                    {formatNumber(sizingOutcome.result.bodRemovalEfficiencyPct, 1)}%
                  </span>
                )}
              </div>

              {sizingOutcome.result ? (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    <div className="rounded-xl border border-cyan-100 bg-cyan-50/50 p-3.5">
                      <p className="text-xs font-medium text-cyan-800">
                        ปริมาตรถังเติมอากาศ (V)
                      </p>
                      <p className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                        {formatNumber(sizingOutcome.result.aerationVolumeM3, 1)}
                      </p>
                      <p className="text-xs text-slate-600">m³</p>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5">
                      <p className="text-xs font-medium text-slate-600">
                        เวลากักเก็บ (HRT)
                      </p>
                      <p className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                        {formatNumber(sizingOutcome.result.hrtHours, 2)}
                      </p>
                      <p className="text-xs text-slate-500">
                        h ({formatNumber(sizingOutcome.result.hrtDays, 3)} d)
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5">
                      <p className="text-xs font-medium text-slate-600">
                        F/M Ratio (MLVSS)
                      </p>
                      <p className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                        {formatNumber(sizingOutcome.result.fmRatio, 3)}
                      </p>
                      <p className="text-xs text-slate-500">
                        kg BOD/(kg MLVSS·d)
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5">
                      <p className="text-xs font-medium text-slate-600">
                        SRT / MCRT (θc)
                      </p>
                      <p className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                        {formatNumber(sizingOutcome.result.srtDays, 1)}
                      </p>
                      <p className="text-xs text-slate-500">
                        d · MLVSS {formatNumber(sizingOutcome.result.mlvssMgL, 0)} mg/L
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5">
                      <p className="flex items-center gap-1 text-xs font-medium text-slate-600">
                        <Gauge className="h-3.5 w-3.5 text-cyan-600" />
                        หมุนเวียนตะกอน (RAS)
                      </p>
                      <p className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                        {formatNumber(sizingOutcome.result.rasFlowM3PerDay, 1)}
                      </p>
                      <p className="text-xs text-slate-500">
                        m³/d (R = {formatNumber(sizingOutcome.result.rasRecycleRatio, 3)})
                      </p>
                    </div>

                    <div className="rounded-xl border border-teal-100 bg-teal-50/50 p-3.5">
                      <p className="flex items-center gap-1 text-xs font-medium text-teal-800">
                        <Wind className="h-3.5 w-3.5 text-teal-600" />
                        ออกซิเจนที่ต้องการ (O₂)
                      </p>
                      <p className="mt-1 font-mono text-2xl font-bold text-slate-900 tabular-nums">
                        {formatNumber(sizingOutcome.result.oxygenDemandKgPerDay, 1)}
                      </p>
                      <p className="text-xs text-slate-600">
                        kg O₂/d ({formatNumber(sizingOutcome.result.oxygenDemandKgPerHour, 1)} kg/h)
                      </p>
                    </div>
                  </div>

                  {/* Secondary Engineering Metrics */}
                  <div className="grid grid-cols-1 gap-2 rounded-xl border border-slate-200/70 bg-slate-50/60 p-3 text-xs text-slate-600 sm:grid-cols-3">
                    <div>
                      <span className="font-medium text-slate-700">Y_obs:</span>{" "}
                      <span className="font-mono">
                        {formatNumber(sizingOutcome.result.observedYield, 3)}
                      </span>{" "}
                      g VSS/g BOD
                    </div>
                    <div>
                      <span className="font-medium text-slate-700">OLR:</span>{" "}
                      <span className="font-mono">
                        {formatNumber(
                          sizingOutcome.result.volumetricLoadingKgBodPerM3Day,
                          3
                        )}
                      </span>{" "}
                      kg BOD/(m³·d)
                    </div>
                    <div>
                      <span className="font-medium text-slate-700">P_x,vss:</span>{" "}
                      <span className="font-mono">
                        {formatNumber(
                          sizingOutcome.result.biomassWastedKgVssPerDay,
                          1
                        )}
                      </span>{" "}
                      kg VSS/d
                    </div>
                  </div>

                  {/* Typical CAS Range Envelope */}
                  <div>
                    <p className="mb-2 text-xs font-semibold text-slate-600">
                      ตรวจสอบช่วงออกแบบทั่วไปของระบบ Conventional Activated Sludge (CAS)
                    </p>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {sizingOutcome.result.designRangeChecks.map((check) => (
                        <div
                          key={check.key}
                          className={`rounded-xl border px-3 py-2 text-xs ${
                            check.inRange
                              ? "border-emerald-200 bg-emerald-50/70 text-emerald-900"
                              : "border-amber-200 bg-amber-50/80 text-amber-900"
                          }`}
                        >
                          <div className="flex items-center justify-between font-semibold">
                            <span>{check.label}</span>
                            <span>{check.inRange ? "IN" : "OUT"}</span>
                          </div>
                          <div className="mt-0.5 font-mono text-[11px]">
                            {formatNumber(check.value, check.key === "fmRatio" || check.key === "rasRatio" ? 2 : 1)} ({check.typicalMin}–{check.typicalMax})
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-6 text-center text-sm text-slate-500">
                  กรุณาแก้ไขค่าพารามิเตอร์ให้ถูกต้องเพื่อคำนวณผลลัพธ์
                </div>
              )}
            </section>

            {/* Thai Law B.E. 2560 Compliance Checker */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-4 flex flex-col gap-3 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-50 text-emerald-700">
                    <ShieldCheck className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-base font-bold text-slate-900">
                      ระบบตรวจมาตรฐานน้ำทิ้งกฎหมายไทย
                    </h2>
                    <p className="text-xs text-slate-500">
                      สลับเกณฑ์ตรวจเทียบได้แบบเรียลไทม์
                    </p>
                  </div>
                </div>

                {/* Overall Status Pill */}
                <div
                  data-testid="overall-compliance-badge"
                  className={`inline-flex items-center gap-1.5 self-start rounded-full px-3.5 py-1.5 text-xs font-bold sm:self-auto ${
                    compliance.overallStatus === "PASS"
                      ? "bg-emerald-100 text-emerald-800"
                      : "bg-rose-100 text-rose-800"
                  }`}
                >
                  {compliance.overallStatus === "PASS" ? (
                    <CheckCircle2 className="h-4 w-4" />
                  ) : (
                    <XCircle className="h-4 w-4" />
                  )}
                  <span>
                    {compliance.overallStatus} ({compliance.passedCount}/
                    {compliance.totalCount})
                  </span>
                </div>
              </div>

              {/* Regulation Mode Switcher */}
              <div
                role="tablist"
                aria-label="โหมดเกณฑ์กฎหมายน้ำทิ้ง"
                className="mb-3 grid grid-cols-1 gap-2 rounded-xl bg-slate-100 p-1 sm:grid-cols-2"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={regulationMode === "factory_2560"}
                  onClick={() => setRegulationMode("factory_2560")}
                  className={`rounded-lg px-3 py-2 text-left text-xs font-semibold transition sm:text-center ${
                    regulationMode === "factory_2560"
                      ? "bg-white text-cyan-900 shadow-sm ring-1 ring-slate-200"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  โหมด 1: โรงงานทั่วไป พ.ศ. 2560
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={regulationMode === "industrial_estate"}
                  onClick={() => setRegulationMode("industrial_estate")}
                  className={`rounded-lg px-3 py-2 text-left text-xs font-semibold transition sm:text-center ${
                    regulationMode === "industrial_estate"
                      ? "bg-white text-cyan-900 shadow-sm ring-1 ring-slate-200"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  โหมด 2: ส่งเข้าระบบบำบัดนิคมอุตสาหกรรม
                </button>
              </div>

              <div className="mb-4 flex items-start gap-2 rounded-xl bg-slate-50 px-3 py-2 text-xs text-slate-600">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" />
                <div>
                  <span className="font-semibold text-slate-700">
                    {compliance.standardTitleTh}:
                  </span>{" "}
                  {compliance.referenceNote}
                </div>
              </div>

              {/* Responsive Compliance Table */}
              <div className="overflow-x-auto rounded-xl border border-slate-200">
                <table className="w-full min-w-[460px] text-left text-sm">
                  <thead className="bg-slate-50 text-xs font-semibold text-slate-600">
                    <tr>
                      <th className="px-3.5 py-2.5">พารามิเตอร์</th>
                      <th className="px-3.5 py-2.5 text-right">ค่าที่วัดได้</th>
                      <th className="px-3.5 py-2.5 text-right">เกณฑ์กำหนด</th>
                      <th className="px-3.5 py-2.5 text-center">สถานะ</th>
                      <th className="px-3.5 py-2.5">หมายเหตุ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {compliance.parameters.map((item) => (
                      <tr
                        key={item.key}
                        className={item.passed ? "" : "bg-rose-50/40"}
                      >
                        <td className="px-3.5 py-2.5 font-semibold text-slate-800">
                          {item.label}
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-mono text-slate-900 tabular-nums">
                          {Number.isFinite(item.measuredValue)
                            ? `${item.measuredValue}${
                                item.unit === "-" ? "" : ` ${item.unit}`
                              }`
                            : "—"}
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-mono text-xs text-slate-600">
                          {item.ruleText}
                        </td>
                        <td className="px-3.5 py-2.5 text-center">
                          <span
                            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-bold ${
                              item.passed
                                ? "bg-emerald-100 text-emerald-800"
                                : "bg-rose-100 text-rose-800"
                            }`}
                          >
                            {item.status}
                          </span>
                        </td>
                        <td className="px-3.5 py-2.5 text-xs text-slate-600">
                          {item.reason}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* V2: 14-Day IWA BSM2 Digital Twin Viewer (Pure SVG) */}
            {bsm2Error && (
              <section className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
                ไม่สามารถโหลดข้อมูล BSM2 Scenarios: {bsm2Error}
              </section>
            )}
            {bsm2Data && (
              <Bsm2ScenarioChart
                payload={bsm2Data}
                compiledModel={compiledModel}
                activeScenario={activeScenario}
                onSelectScenario={handleSelectScenario}
                selectedIndex={selectedPointIdx}
                onSelectPoint={handleSelectScenarioPoint}
              />
            )}

            {/* Live AI Soft-Sensor & Exact TreeSHAP Panel (V2 BSM2-Trained) */}
            <section
              aria-label="AI Soft-Sensor and TreeSHAP"
              className="rounded-2xl border border-cyan-200 bg-white p-5 shadow-sm sm:p-6"
            >
              {/* Header */}
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex items-start gap-2.5">
                  <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-cyan-50 text-cyan-700 ring-1 ring-cyan-200">
                    <Cpu className="h-4.5 w-4.5" />
                  </div>
                  <div>
                    <h2 className="text-base font-bold text-slate-900 sm:text-lg">
                      AI Soft-Sensor &amp; Live TreeSHAP ({softSensorResult.targetName})
                    </h2>
                    <p className="mt-0.5 text-xs text-slate-600">
                      ทำนายค่า Effluent BOD₅ จากแบบจำลอง IWA BSM2 (ASM1 + Secondary Clarifier) และอธิบายอิทธิพลรายตัวแปรแบบ Exact Path-Dependent TreeSHAP ในเบราว์เซอร์ (Pure TypeScript, ไม่ใช้ onnxruntime-web)
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ring-1 ${
                      modelError
                        ? "bg-rose-50 text-rose-800 ring-rose-200"
                        : compiledModel
                          ? "bg-emerald-50 text-emerald-800 ring-emerald-200"
                          : "bg-cyan-50 text-cyan-800 ring-cyan-200"
                    }`}
                  >
                    {modelError
                      ? "Load Error"
                      : compiledModel
                        ? `Live · ${compiledModel.treeCount} Trees`
                        : "Loading Model..."}
                  </span>
                </div>
              </div>

              {/* Mandatory Data Transparency Notice */}
              <div className="mt-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-900">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                <div>
                  <span className="font-bold">Data Transparency Notice:</span>{" "}
                  โมเดลและกราฟ 14 วันนี้สร้างจากแบบจำลองฟิสิกส์{" "}
                  <code className="rounded bg-amber-100 px-1 py-0.5 font-mono text-[11px] font-semibold">
                    iwa_bsm2_python_simulation
                  </code>{" "}
                  (<strong>IWA BSM2</strong> · <code className="font-mono text-[11px]">bsm2-python 0.0.18</code>, ASM1 + Secondary Clarifier — ข้อมูล Benchmark/Simulator เท่านั้น,{" "}
                  <strong>ไม่ใช่ข้อมูลโรงงานอุตสาหกรรมจริงในประเทศไทย</strong>)
                </div>
              </div>

              {/* Loading & Error States */}
              {modelLoading && (
                <div className="mt-4 flex items-center gap-2.5 rounded-xl bg-slate-50 px-4 py-6 text-sm text-slate-600">
                  <Activity className="h-4 w-4 animate-spin text-cyan-600" />
                  <span>กำลังโหลดและคอมไพล์โมเดล /models/model.json (0.201 MB)...</span>
                </div>
              )}

              {modelError && (
                <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-4 text-sm text-rose-800">
                  <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <div>
                    <p className="font-semibold">ไม่สามารถโหลดโมเดล AI Soft-Sensor ได้</p>
                    <p className="mt-0.5 text-xs">{modelError}</p>
                  </div>
                </div>
              )}

              {!modelLoading && !modelError && compiledModel && softSensorResult.predictedValueMgL !== null && (
                <div className="mt-4 space-y-5">
                  {/* Live Prediction KPI Row */}
                  {(() => {
                    const predBod = softSensorResult.predictedValueMgL;
                    const within2560 = predBod <= THAI_LAW_2560_BOD_LIMIT_MGL;
                    const deltaFromLimit = predBod - THAI_LAW_2560_BOD_LIMIT_MGL;
                    return (
                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                        <div
                          className={`rounded-xl border p-3.5 sm:col-span-1 ${
                            within2560
                              ? "border-emerald-200 bg-emerald-50/70"
                              : "border-rose-200 bg-rose-50/70"
                          }`}
                        >
                          <p className="text-xs font-medium text-slate-600">
                            Predicted Effluent BOD₅
                          </p>
                          <div className="mt-1 flex items-baseline gap-1.5">
                            <span
                              data-testid="ai-predicted-bod"
                              className={`font-mono text-2xl font-extrabold tabular-nums ${
                                within2560 ? "text-emerald-800" : "text-rose-800"
                              }`}
                            >
                              {formatNumber(predBod, 2)}
                            </span>
                            <span className="text-xs font-semibold text-slate-600">
                              mg/L
                            </span>
                          </div>
                          <div className="mt-1.5 flex items-center gap-1.5 text-[11px] font-semibold">
                            {within2560 ? (
                              <>
                                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                                <span className="text-emerald-800">
                                  ผ่าน พ.ศ. 2560 (≤ {THAI_LAW_2560_BOD_LIMIT_MGL} mg/L)
                                </span>
                              </>
                            ) : (
                              <>
                                <XCircle className="h-3.5 w-3.5 text-rose-600" />
                                <span className="text-rose-800">
                                  เกิน พ.ศ. 2560 (+{formatNumber(deltaFromLimit, 2)} mg/L)
                                </span>
                              </>
                            )}
                          </div>
                        </div>

                        <div className="grid grid-cols-2 gap-2.5 sm:col-span-2 sm:grid-cols-4">
                          <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200/80">
                            <p className="text-[11px] text-slate-500">Base Value E[f(x)]</p>
                            <p className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums">
                              {formatNumber(softSensorResult.baseValueMgL ?? 0, 2)}
                            </p>
                            <p className="text-[10px] text-slate-500">mg/L</p>
                          </div>
                          <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200/80">
                            <p className="text-[11px] text-slate-500">Σ TreeSHAP</p>
                            <p
                              className={`mt-0.5 font-mono text-sm font-bold tabular-nums ${
                                shapSum >= 0 ? "text-rose-700" : "text-teal-700"
                              }`}
                            >
                              {shapSum >= 0 ? "+" : ""}
                              {formatNumber(shapSum, 2)}
                            </p>
                            <p className="text-[10px] text-slate-500">mg/L shift</p>
                          </div>
                          <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200/80">
                            <p className="text-[11px] text-slate-500">Inference Latency</p>
                            <p className="mt-0.5 font-mono text-sm font-bold text-cyan-800 tabular-nums">
                              {formatNumber(softSensorResult.inferenceLatencyMs ?? 0, 2)}
                            </p>
                            <p className="text-[10px] text-slate-500">
                              ms (limit &lt; {V1_TREE_ENGINE_CONSTRAINTS.targetLatencyMs.toFixed(1)})
                            </p>
                          </div>
                          <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200/80">
                            <p className="text-[11px] text-slate-500">Test Metrics (BSM2)</p>
                            <p className="mt-0.5 font-mono text-xs font-bold text-slate-900 tabular-nums">
                              R² {formatNumber(compiledModel.raw.metrics.r2, 3)}
                            </p>
                            <p className="text-[10px] text-slate-500 tabular-nums">
                              MAE {formatNumber(compiledModel.raw.metrics.mae, 2)} mg/L
                            </p>
                          </div>
                        </div>
                      </div>
                    );
                  })()}

                  {/* Presets & Reset */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap gap-2">
                      {SOFT_SENSOR_PRESETS.map((preset) => (
                        <button
                          key={preset.id}
                          type="button"
                          onClick={() => setMlFeatures({ ...preset.values })}
                          className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:border-cyan-300 hover:bg-cyan-50 hover:text-cyan-900"
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        setMlFeatures({ ...DEFAULT_SOFT_SENSOR_FEATURES })
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      รีเซ็ตค่า
                    </button>
                  </div>

                  {/* 8-Feature Sliders & Inputs */}
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {SOFT_SENSOR_FIELDS.map((field) => {
                      const val = mlFeatures[field.key] ?? field.defaultValue;
                      return (
                        <div
                          key={field.key}
                          className="rounded-xl border border-slate-200/90 bg-slate-50/60 px-3 py-2.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <label
                              htmlFor={`ml-num-${field.key}`}
                              className="text-xs font-semibold text-slate-700"
                            >
                              {field.label}
                            </label>
                            <div className="flex items-center gap-1">
                              <input
                                id={`ml-num-${field.key}`}
                                type="number"
                                min={field.min}
                                max={field.max}
                                step={field.step}
                                value={val}
                                onChange={(e) =>
                                  handleMlFeatureChange(field.key, e.target.value)
                                }
                                className="w-20 rounded-md border border-slate-300 bg-white px-2 py-0.5 text-right font-mono text-xs font-semibold text-slate-900 tabular-nums focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
                              />
                              <span className="w-11 text-[11px] font-medium text-slate-500">
                                {field.unit}
                              </span>
                            </div>
                          </div>
                          <input
                            id={`ml-slider-${field.key}`}
                            aria-label={`${field.label} slider`}
                            type="range"
                            min={field.min}
                            max={field.max}
                            step={field.step}
                            value={val}
                            onChange={(e) =>
                              handleMlFeatureChange(field.key, e.target.value)
                            }
                            className="mt-2 h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-cyan-600"
                          />
                          <div className="mt-0.5 flex justify-between font-mono text-[10px] text-slate-400">
                            <span>{field.min}</span>
                            <span>{field.max}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* Diverging Horizontal TreeSHAP Bar Chart (Pure Tailwind) */}
                  <div className="rounded-xl border border-slate-200 bg-slate-50/50 p-4">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-xs font-bold text-slate-900 sm:text-sm">
                          Exact TreeSHAP Feature Contributions (เรียงตามขนาดอิทธิพล)
                        </h3>
                        <p className="text-[11px] text-slate-500">
                          เส้นกลางคือค่าฐาน E[f(x)] ={" "}
                          <span className="font-mono font-semibold text-slate-700">
                            {formatNumber(softSensorResult.baseValueMgL ?? 0, 2)} mg/L
                          </span>{" "}
                          · ซ้าย (เขียว) = ลดค่า BOD₅ · ขวา (แดง) = เพิ่มค่า BOD₅
                        </p>
                      </div>
                      <div className="flex items-center gap-3 text-[11px] font-medium">
                        <span className="inline-flex items-center gap-1 text-teal-700">
                          <span className="h-2.5 w-2.5 rounded-sm bg-teal-500" />
                          ลด BOD₅
                        </span>
                        <span className="inline-flex items-center gap-1 text-rose-700">
                          <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" />
                          เพิ่ม BOD₅
                        </span>
                      </div>
                    </div>

                    <div className="space-y-2.5">
                      {softSensorResult.shapContributions.map((item) => {
                        const fieldMeta = SOFT_SENSOR_FIELD_MAP[item.featureName];
                        const ratioPct = Math.min(
                          100,
                          (Math.abs(item.shapValue) / maxAbsShap) * 100
                        );
                        const isPos = item.shapValue >= 0;
                        return (
                          <div
                            key={item.featureName}
                            data-testid={`shap-row-${item.featureName}`}
                            className="grid grid-cols-[125px_1fr_72px] items-center gap-2 text-xs sm:grid-cols-[165px_1fr_82px]"
                          >
                            <div className="truncate">
                              <span className="font-semibold text-slate-800">
                                {fieldMeta?.label ?? item.featureName}
                              </span>
                              <span className="ml-1 font-mono text-[10px] text-slate-500">
                                ({item.featureValue ?? "NaN"})
                              </span>
                            </div>

                            {/* Diverging Bar Track */}
                            <div className="relative grid h-5 grid-cols-2 items-center rounded bg-white ring-1 ring-slate-200/80">
                              <div className="flex h-full justify-end pr-0">
                                {!isPos && (
                                  <div
                                    className="h-full rounded-l bg-teal-500 transition-all duration-150"
                                    style={{ width: `${ratioPct}%` }}
                                  />
                                )}
                              </div>
                              <div className="flex h-full justify-start border-l border-slate-400 pl-0">
                                {isPos && (
                                  <div
                                    className="h-full rounded-r bg-rose-500 transition-all duration-150"
                                    style={{ width: `${ratioPct}%` }}
                                  />
                                )}
                              </div>
                            </div>

                            <div
                              className={`text-right font-mono text-xs font-bold tabular-nums ${
                                item.direction === "neutral"
                                  ? "text-slate-500"
                                  : isPos
                                    ? "text-rose-700"
                                    : "text-teal-700"
                              }`}
                            >
                              {isPos ? "+" : ""}
                              {formatNumber(item.shapValue, 3)}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Runtime Guardrails Strip */}
                  <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4">
                    <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
                      <p className="text-slate-500">Engine</p>
                      <p className="mt-0.5 font-mono font-semibold text-slate-800">
                        Pure TS JSON
                      </p>
                    </div>
                    <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
                      <p className="text-slate-500">Model Size</p>
                      <p className="mt-0.5 font-mono font-semibold text-slate-800">
                        0.201 MB (&lt; 1.5)
                      </p>
                    </div>
                    <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
                      <p className="text-slate-500">Data Source</p>
                      <p className="mt-0.5 truncate font-mono text-[11px] font-semibold text-sky-800">
                        iwa_bsm2_python
                      </p>
                    </div>
                    <div className="rounded-xl bg-slate-50 p-2.5 ring-1 ring-slate-200/80">
                      <p className="text-slate-500">ONNX Runtime</p>
                      <p className="mt-0.5 font-mono font-semibold text-rose-700">
                        Disabled (V1/V2)
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </section>

            {/* V3: AI Aeration Optimizer (Pure SVG Dual-Axis Pareto Trade-off) */}
            {optimizationResult && (
              <AerationOptimizerCard
                result={optimizationResult}
                targetLimit={optimizerTargetLimit}
                onChangeTargetLimit={setOptimizerTargetLimit}
                onApplyOptimalDo={handleApplyOptimalDo}
              />
            )}
          </div>
        </div>
      </main>

      <footer className="no-print mt-8 border-t border-slate-200/80 bg-white/70 py-5 text-center text-xs text-slate-500">
        <div className="mx-auto max-w-7xl space-y-1 px-4 sm:px-6 lg:px-8">
          <p>
            AquaTwin AI (V1–V3 — TASK-005: Sizing, Thai Law B.E. 2560, IWA BSM2, Exact TreeSHAP &amp; AI Aeration Optimizer) · Vercel Free Tier Ready
          </p>
          <p>
            References: Metcalf &amp; Eddy (5th Ed.) · Ministry of Industry B.E. 2560 · IWA BSM2 (bsm2-python 0.0.18) · Lundberg et al. (2020) TreeSHAP · APHA/Benson &amp; Krause DO Saturation
          </p>
        </div>
      </footer>

      {/* Dedicated 1-Page Executive Engineering Report (visible ONLY when printing / exporting PDF) */}
      <article
        aria-label="Printable Executive Engineering Report"
        data-testid="printable-report"
        className="print-only mx-auto max-w-4xl space-y-4 bg-white p-2 text-slate-900"
      >
        <div className="flex items-start justify-between border-b-2 border-[#0B192C] pb-3">
          <div>
            <h1 className="text-xl font-extrabold tracking-tight text-[#0B192C]">
              AquaTwin AI — Executive Wastewater Engineering Summary
            </h1>
            <p className="mt-0.5 text-xs text-slate-600">
              V1–V3 Physics-Informed Digital Twin · 1-Page Technical Report (Portfolio Benchmark)
            </p>
          </div>
          <div className="text-right font-mono text-[10px] text-slate-600">
            <p>Mode: {compliance.standardTitleTh}</p>
            <p>Simulator: bsm2-python 0.0.18</p>
          </div>
        </div>

        {/* Section A: Activated Sludge Sizing Summary */}
        <section className="print-card">
          <h2 className="mb-1.5 text-xs font-bold uppercase tracking-wide text-[#0B192C]">
            1. Activated Sludge Sizing (Metcalf &amp; Eddy 5th Ed. — Steady-State)
          </h2>
          {sizingOutcome.result ? (
            <table className="w-full border-collapse border border-slate-300 text-[11px]">
              <thead className="bg-slate-100">
                <tr>
                  <th className="border border-slate-300 px-2 py-1 text-left">Parameter</th>
                  <th className="border border-slate-300 px-2 py-1 text-right">Value</th>
                  <th className="border border-slate-300 px-2 py-1 text-left">Parameter</th>
                  <th className="border border-slate-300 px-2 py-1 text-right">Value</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                <tr>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Flowrate (Q)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(designInput.flowM3PerDay, 0)} m³/d</td>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Aeration Volume (V)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right font-bold">{formatNumber(sizingOutcome.result.aerationVolumeM3, 1)} m³</td>
                </tr>
                <tr>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Influent / Target BOD₅</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(designInput.influentBodMgL, 1)} / {formatNumber(designInput.effluentBodMgL, 1)} mg/L</td>
                  <td className="border border-slate-300 px-2 py-1 font-sans">HRT / SRT (θc)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(sizingOutcome.result.hrtHours, 2)} h / {formatNumber(designInput.srtDays, 1)} d</td>
                </tr>
                <tr>
                  <td className="border border-slate-300 px-2 py-1 font-sans">F/M Ratio (MLVSS)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(sizingOutcome.result.fmRatio, 3)} d⁻¹</td>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Volumetric Loading (OLR)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(sizingOutcome.result.volumetricLoadingKgBodPerM3Day, 3)} kg/(m³·d)</td>
                </tr>
                <tr>
                  <td className="border border-slate-300 px-2 py-1 font-sans">RAS Ratio / Flow (Q_r)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(sizingOutcome.result.rasRecycleRatio, 3)} / {formatNumber(sizingOutcome.result.rasFlowM3PerDay, 0)} m³/d</td>
                  <td className="border border-slate-300 px-2 py-1 font-sans">O₂ Demand (R_o)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right">{formatNumber(sizingOutcome.result.oxygenDemandKgPerDay, 1)} kg O₂/d</td>
                </tr>
              </tbody>
            </table>
          ) : (
            <p className="text-xs text-rose-700">{sizingOutcome.error}</p>
          )}
        </section>

        {/* Section B: Thai Law Compliance Summary */}
        <section className="print-card">
          <h2 className="mb-1.5 text-xs font-bold uppercase tracking-wide text-[#0B192C]">
            2. Thai Effluent Compliance — {compliance.standardTitleTh} ({compliance.overallStatus}: {compliance.passedCount}/{compliance.totalCount})
          </h2>
          <table className="w-full border-collapse border border-slate-300 text-[10.5px]">
            <thead className="bg-slate-100">
              <tr>
                <th className="border border-slate-300 px-2 py-1 text-left">Parameter</th>
                <th className="border border-slate-300 px-2 py-1 text-right">Measured</th>
                <th className="border border-slate-300 px-2 py-1 text-right">Standard Limit</th>
                <th className="border border-slate-300 px-2 py-1 text-center">Status</th>
              </tr>
            </thead>
            <tbody>
              {compliance.parameters.map((p) => (
                <tr key={p.key}>
                  <td className="border border-slate-300 px-2 py-0.5 font-semibold">{p.label}</td>
                  <td className="border border-slate-300 px-2 py-0.5 text-right font-mono">{p.measuredValue}{p.unit === "-" ? "" : ` ${p.unit}`}</td>
                  <td className="border border-slate-300 px-2 py-0.5 text-right font-mono">{p.ruleText}</td>
                  <td className={`border border-slate-300 px-2 py-0.5 text-center font-bold ${p.passed ? "text-emerald-700" : "text-rose-700"}`}>{p.status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        {/* Section C: IWA BSM2 Soft-Sensor + Top TreeSHAP Drivers */}
        <section className="print-card">
          <h2 className="mb-1.5 text-xs font-bold uppercase tracking-wide text-[#0B192C]">
            3. IWA BSM2 AI Soft-Sensor &amp; Top Exact TreeSHAP Drivers
          </h2>
          <div className="mb-1.5 grid grid-cols-4 gap-2 rounded border border-slate-300 bg-slate-50 p-2 font-mono text-[10.5px]">
            <div>Pred BOD₅: <strong>{formatNumber(softSensorResult.predictedValueMgL ?? 0, 2)} mg/L</strong></div>
            <div>Base E[f(x)]: <strong>{formatNumber(softSensorResult.baseValueMgL ?? 0, 2)} mg/L</strong></div>
            <div>Model R²: <strong>{compiledModel ? formatNumber(compiledModel.raw.metrics.r2, 3) : "—"}</strong></div>
            <div>MAE: <strong>{compiledModel ? `${formatNumber(compiledModel.raw.metrics.mae, 2)} mg/L` : "—"}</strong></div>
          </div>
          <table className="w-full border-collapse border border-slate-300 text-[10.5px]">
            <thead className="bg-slate-100">
              <tr>
                <th className="border border-slate-300 px-2 py-0.5 text-left">Feature (Top 5)</th>
                <th className="border border-slate-300 px-2 py-0.5 text-right">Input Value</th>
                <th className="border border-slate-300 px-2 py-0.5 text-right">SHAP Contribution (mg/L)</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {softSensorResult.shapContributions.slice(0, 5).map((item) => (
                <tr key={item.featureName}>
                  <td className="border border-slate-300 px-2 py-0.5 font-sans font-medium">{SOFT_SENSOR_FIELD_MAP[item.featureName]?.label ?? item.featureName}</td>
                  <td className="border border-slate-300 px-2 py-0.5 text-right">{item.featureValue ?? "—"} {SOFT_SENSOR_FIELD_MAP[item.featureName]?.unit ?? ""}</td>
                  <td className={`border border-slate-300 px-2 py-0.5 text-right font-bold ${item.shapValue >= 0 ? "text-rose-700" : "text-teal-700"}`}>
                    {item.shapValue >= 0 ? "+" : ""}{formatNumber(item.shapValue, 3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        {/* Section D: AI Aeration Optimizer Summary */}
        {optimizationResult && (
          <section className="print-card">
            <h2 className="mb-1.5 text-xs font-bold uppercase tracking-wide text-[#0B192C]">
              4. AI Aeration Optimizer Recommendation (Target BOD ≤ {optimizationResult.targetBodLimitMgL} mg/L, DO ≥ 0.5 mg/L)
            </h2>
            <table className="w-full border-collapse border border-slate-300 text-[10.5px] font-mono tabular-nums">
              <tbody>
                <tr>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Current DO → Optimal DO*</td>
                  <td className="border border-slate-300 px-2 py-1 text-right font-bold">{optimizationResult.currentPoint.doMgL.toFixed(2)} → {optimizationResult.optimalPoint.doMgL.toFixed(2)} mg/L</td>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Predicted BOD*</td>
                  <td className="border border-slate-300 px-2 py-1 text-right font-bold">{optimizationResult.optimalPoint.predictedBodMgL.toFixed(2)} mg/L</td>
                </tr>
                <tr>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Energy Savings vs DO=4.0</td>
                  <td className="border border-slate-300 px-2 py-1 text-right font-bold text-emerald-700">{optimizationResult.savingsVsBaseline4MgL.pctEnergySaved.toFixed(1)}% ({formatNumber(optimizationResult.savingsVsBaseline4MgL.energyKwhPerDay, 0)} kWh/d)</td>
                  <td className="border border-slate-300 px-2 py-1 font-sans">Cost Savings (4.18 THB/kWh)</td>
                  <td className="border border-slate-300 px-2 py-1 text-right font-bold text-emerald-700">~{formatNumber(optimizationResult.savingsVsBaseline4MgL.monthlyCostThb, 0)} THB/mo (~{formatNumber(optimizationResult.savingsVsBaseline4MgL.yearlyCostThb, 0)} THB/yr)</td>
                </tr>
              </tbody>
            </table>
          </section>
        )}

        {/* Section E: Data Transparency & Disclaimer Footer */}
        <footer className="print-card border-t border-slate-300 pt-2 text-[9.5px] leading-snug text-slate-600">
          <strong>Data Transparency &amp; Engineering Disclaimer:</strong> All ML predictions, 14-day trajectories, and optimizer curves originate from the open-loop <strong>IWA BSM2 simulator (bsm2-python 0.0.18, data_source: iwa_bsm2_python_simulation)</strong>, steady-state Metcalf &amp; Eddy (5th Ed.) equations, and illustrative benchmark assumptions (fine-bubble AE = 1.0 kg O₂/kWh, PEA/MEA tariff = 4.18 THB/kWh). <strong>This report does NOT contain or represent data from any real industrial factory in Thailand.</strong> Verify all design parameters against official permits and site measurements before regulatory submission.
        </footer>
      </article>
    </div>
  );
}
