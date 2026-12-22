/**
 * V1 Engineering Math & Thai Law B.E. 2560 Verification Script (AC-2)
 *
 * Transpiles and executes the ACTUAL TypeScript source modules directly using
 * the project's installed `typescript` compiler API, requiring zero extra deps
 * and working across standard Node/Linux environments.
 *
 * Tests 3 required scenarios under Factory Effluent Standard B.E. 2560:
 *   Case 1: All parameters PASS
 *   Case 2: BOD / COD exceedance FAIL (also cross-checked against Industrial Estate mode)
 *   Case 3: pH / Temperature out-of-range FAIL
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, "..");

function loadTypeScriptModule(relativePath) {
  const fullPath = path.join(ROOT_DIR, relativePath);
  const source = fs.readFileSync(fullPath, "utf8");
  const { outputText, diagnostics } = ts.transpileModule(source, {
    fileName: fullPath,
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
      strict: true,
    },
    reportDiagnostics: true,
  });

  if (diagnostics && diagnostics.length > 0) {
    const messages = diagnostics.map((d) =>
      ts.flattenDiagnosticMessageText(d.messageText, "\n")
    );
    throw new Error(`TypeScript transpile errors in ${relativePath}:\n${messages.join("\n")}`);
  }

  const mod = { exports: {} };
  const context = vm.createContext({
    module: mod,
    exports: mod.exports,
    require: () => {
      throw new Error(`Unexpected runtime require in pure module ${relativePath}`);
    },
    console,
  });

  const script = new vm.Script(outputText, { filename: fullPath });
  script.runInContext(context);
  return mod.exports;
}

function fmt(n, digits = 3) {
  return Number(n).toFixed(digits);
}

function printComplianceReport(title, report) {
  console.log(`\n  [${title}] Mode: ${report.mode} (${report.standardTitleEn})`);
  console.log(`  Overall Status: ${report.overallStatus} (${report.passedCount}/${report.totalCount} PASS)`);
  console.log("  Parameter        | Measured   | Limit        | Status | Note");
  console.log("  -----------------+------------+--------------+--------+-------------------------------------");
  for (const p of report.parameters) {
    const name = p.label.padEnd(16);
    const valStr = (p.unit === "-" ? `${p.measuredValue}` : `${p.measuredValue} ${p.unit}`).padEnd(10);
    const limStr = p.ruleText.padEnd(12);
    const statusStr = p.status.padEnd(6);
    console.log(`  ${name} | ${valStr} | ${limStr} | ${statusStr} | ${p.reason}`);
  }
}

console.log("===================================================================");
console.log("AquaTwin AI V1 — Math & Thai Law B.E. 2560 Verification (verify_v1_math)");
console.log("===================================================================");

const asModule = loadTypeScriptModule("src/lib/engineering/activatedSludge.ts");
const lawModule = loadTypeScriptModule("src/lib/regulations/thaiLaw2560.ts");

// --- Part A: Activated Sludge Sizing Calculation Check (Metcalf & Eddy) ---
const designInput = asModule.DEFAULT_ACTIVATED_SLUDGE_INPUT;
const sizing = asModule.calculateActivatedSludge(designInput);

console.log("\n[Activated Sludge Sizing — Metcalf & Eddy Benchmark Case]");
console.log(`  Q (flowrate)              = ${designInput.flowM3PerDay} m3/d`);
console.log(`  S0 (influent BOD5)        = ${designInput.influentBodMgL} mg/L`);
console.log(`  S (target effluent BOD5)  = ${designInput.effluentBodMgL} mg/L`);
console.log(`  MLSS / MLVSS              = ${designInput.mlssMgL} / ${fmt(sizing.mlvssMgL, 1)} mg/L`);
console.log(`  Design SRT / MCRT         = ${fmt(sizing.srtDays, 2)} d`);
console.log(`  Observed Yield (Y_obs)    = ${fmt(sizing.observedYield, 4)} g VSS/g BOD5`);
console.log(`  Aeration Volume (V)       = ${fmt(sizing.aerationVolumeM3, 2)} m3`);
console.log(`  HRT                       = ${fmt(sizing.hrtHours, 2)} h (${fmt(sizing.hrtDays, 4)} d)`);
console.log(`  F/M Ratio (MLVSS)         = ${fmt(sizing.fmRatio, 4)} kg BOD/(kg MLVSS*d)`);
console.log(`  Volumetric Loading (OLR)  = ${fmt(sizing.volumetricLoadingKgBodPerM3Day, 4)} kg BOD/(m3*d)`);
console.log(`  Biomass Wasted (P_x,vss)  = ${fmt(sizing.biomassWastedKgVssPerDay, 2)} kg VSS/d`);
console.log(`  RAS Ratio (R = Q_r / Q)   = ${fmt(sizing.rasRecycleRatio, 4)}`);
console.log(`  RAS Flowrate (Q_r)        = ${fmt(sizing.rasFlowM3PerDay, 2)} m3/d`);
console.log(`  O2 Demand (R_o)           = ${fmt(sizing.oxygenDemandKgPerDay, 2)} kg O2/d (${fmt(sizing.oxygenDemandKgPerHour, 2)} kg O2/h)`);

// Independent hand-checked reference assertions for default inputs:
// Y_obs = 0.6 / (1 + 0.06 * 10) = 0.6 / 1.6 = 0.375
// V     = 2500 * 0.375 * 10 * (250 - 12) / 2400 = 929.6875 m3
// HRT   = 929.6875 / 2500 = 0.371875 d = 8.925 h
// F/M   = (2500 * 250) / (929.6875 * 2400) = 0.2800840336...
// R     = 3000 / (8000 - 3000) = 0.6
// Q_r   = 0.6 * 2500 = 1500 m3/d
// P_x   = 2500 * 0.375 * 238 / 1000 = 223.125 kg VSS/d
// R_o   = (2500 * 238) / (1000 * 0.68) - 1.42 * 223.125 = 875 - 316.8375 = 558.1625 kg O2/d
assert.ok(Math.abs(sizing.observedYield - 0.375) < 1e-9, "Y_obs mismatch");
assert.ok(Math.abs(sizing.aerationVolumeM3 - 929.6875) < 1e-6, "Volume V mismatch");
assert.ok(Math.abs(sizing.hrtHours - 8.925) < 1e-6, "HRT mismatch");
assert.ok(Math.abs(sizing.fmRatio - (2500 * 250) / (929.6875 * 2400)) < 1e-6, "F/M mismatch");
assert.ok(Math.abs(sizing.srtDays - 10) < 1e-9, "SRT self-check mismatch");
assert.ok(Math.abs(sizing.rasRecycleRatio - 0.6) < 1e-9, "RAS ratio mismatch");
assert.ok(Math.abs(sizing.rasFlowM3PerDay - 1500) < 1e-6, "RAS flow mismatch");
assert.ok(Math.abs(sizing.biomassWastedKgVssPerDay - 223.125) < 1e-6, "P_x,vss mismatch");
assert.ok(Math.abs(sizing.oxygenDemandKgPerDay - 558.1625) < 1e-6, "O2 demand mismatch");
console.log("  -> Metcalf & Eddy hand-calculation assertions: PASS");

// --- Part B: Thai Law B.E. 2560 Verification (3 Mandatory Cases) ---

// Case 1: Compliant (all PASS under factory_2560)
const case1Report = lawModule.evaluateThaiLawCompliance(
  {
    bod: 12,
    cod: 68,
    tss: 24,
    tkn: 35,
    oilAndGrease: 2.0,
    pH: 7.2,
    temperatureC: 30,
  },
  "factory_2560"
);
printComplianceReport("CASE 1 — Compliant Sample", case1Report);
assert.equal(case1Report.overallStatus, "PASS");
assert.equal(case1Report.failedCount, 0);

// Case 2: BOD / COD Exceedance (FAIL under factory_2560, PASS under industrial_estate)
const case2Sample = {
  bod: 48,
  cod: 215,
  tss: 42,
  tkn: 62,
  oilAndGrease: 3.5,
  pH: 7.0,
  temperatureC: 32,
};
const case2Factory = lawModule.evaluateThaiLawCompliance(case2Sample, "factory_2560");
printComplianceReport("CASE 2 — BOD/COD Exceedance (Factory B.E. 2560)", case2Factory);
assert.equal(case2Factory.overallStatus, "FAIL");
assert.deepEqual(Array.from(case2Factory.failedParameters), ["bod", "cod"]);

const case2Estate = lawModule.evaluateThaiLawCompliance(case2Sample, "industrial_estate");
printComplianceReport("CASE 2 (Cross-Check) — Industrial Estate Mode", case2Estate);
assert.equal(case2Estate.overallStatus, "PASS");

// Case 3: pH & Temperature Out-of-Range (FAIL under both modes)
const case3Sample = {
  bod: 16,
  cod: 95,
  tss: 30,
  tkn: 40,
  oilAndGrease: 2.5,
  pH: 4.8,
  temperatureC: 43.5,
};
const case3Factory = lawModule.evaluateThaiLawCompliance(case3Sample, "factory_2560");
printComplianceReport("CASE 3 — pH & Temp Out-of-Range (Factory B.E. 2560)", case3Factory);
assert.equal(case3Factory.overallStatus, "FAIL");
assert.deepEqual(Array.from(case3Factory.failedParameters), ["pH", "temperatureC"]);

console.log("\n===================================================================");
console.log("ALL VERIFICATION CHECKS PASSED (Metcalf & Eddy + 3 Thai Law Cases)");
console.log("===================================================================");
