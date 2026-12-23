/**
 * AquaTwin AI — TASK-005 Optimizer Physics & Speed Verification (npm run verify:optimizer)
 *
 * Transpiles the real `src/lib/ml/treeEngine.ts` and `src/lib/ml/aerationOptimizer.ts`
 * modules and verifies:
 *   - AC-1a: Cs(20°C) is within 9.09 +/- 0.05 mg/L
 *   - AC-1b: Aeration energy increases strictly monotonically: E(4.0) > E(2.0) > E(1.0) > E(0.5)
 *   - AC-1c: Recommended DO* satisfies predicted BOD <= targetLimit & DO >= 0.5 mg/L
 *            and energy(DO*) <= energy(4.0 mg/L)
 *   - AC-1d: Full 45-point DO Pareto sweep executes in < 25 ms (mean reported)
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import ts from "typescript";

const require = createRequire(import.meta.url);
const ROOT = process.cwd();
const MODEL_PATH = path.join(ROOT, "public", "models", "model.json");
const TREE_ENGINE_TS = path.join(ROOT, "src", "lib", "ml", "treeEngine.ts");
const OPTIMIZER_TS = path.join(ROOT, "src", "lib", "ml", "aerationOptimizer.ts");

function transpileToFile(tsPath, outPath) {
  const src = fs.readFileSync(tsPath, "utf8");
  const { outputText, diagnostics } = ts.transpileModule(src, {
    fileName: tsPath,
    reportDiagnostics: true,
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      strict: true,
      esModuleInterop: true,
    },
  });
  if (diagnostics && diagnostics.length > 0) {
    const msg = diagnostics
      .map((d) => ts.flattenDiagnosticMessageText(d.messageText, "\n"))
      .join("\n");
    throw new Error(`Transpile diagnostics in ${tsPath}:\n${msg}`);
  }
  fs.writeFileSync(outPath, outputText, "utf8");
}

function main() {
  console.log("=".repeat(74));
  console.log("AquaTwin AI TASK-005 — AI Aeration Optimizer Verification (verify:optimizer)");
  console.log("=".repeat(74));

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "aquatwin-opt-"));
  let treeEngine;
  let optimizer;
  try {
    fs.writeFileSync(path.join(tmpDir, "package.json"), JSON.stringify({ type: "commonjs" }), "utf8");
    const teOut = path.join(tmpDir, "treeEngine.js");
    const optOut = path.join(tmpDir, "aerationOptimizer.js");
    transpileToFile(TREE_ENGINE_TS, teOut);
    transpileToFile(OPTIMIZER_TS, optOut);
    treeEngine = require(teOut);
    optimizer = require(optOut);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  const rawModel = JSON.parse(fs.readFileSync(MODEL_PATH, "utf8"));
  const ensemble = treeEngine.compileCompactModel(rawModel);

  // --- Check 1: Cs(20 °C) = 9.09 +/- 0.05 mg/L ---
  const cs20 = optimizer.calculateDoSaturationMgL(20);
  const cs15 = optimizer.calculateDoSaturationMgL(15);
  const cs30 = optimizer.calculateDoSaturationMgL(30);
  console.log(`\n[Check 1: APHA / Metcalf & Eddy DO Saturation Cs(T)]`);
  console.log(`  Cs(15°C) = ${cs15.toFixed(4)} mg/L | Cs(20°C) = ${cs20.toFixed(4)} mg/L | Cs(30°C) = ${cs30.toFixed(4)} mg/L`);
  assert.ok(Math.abs(cs20 - 9.09) <= 0.05, `Cs(20°C) out of range: ${cs20}`);
  console.log("  -> Cs(20°C) within 9.09 +/- 0.05 mg/L: PASS");

  // --- Check 2: Strict monotonicity E(4.0) > E(2.0) > E(1.0) > E(0.5) ---
  const testCase = {
    Influent_BOD_mgL: 240,
    Influent_COD_mgL: 480,
    Influent_TSS_mgL: 260,
    Influent_TKN_mgL: 55,
    Flow_m3d: 28000,
    MLSS_mgL: 3100,
    DO_mgL: 2.5,
    Temp_C: 15.0,
  };
  const doProbes = [0.5, 1.0, 2.0, 4.0];
  const energies = doProbes.map((d) =>
    optimizer.calculateAerationEnergy({
      flowM3PerDay: testCase.Flow_m3d,
      influentBodMgL: testCase.Influent_BOD_mgL,
      effluentBodMgL: 3.0,
      influentTknMgL: testCase.Influent_TKN_mgL,
      temperatureC: testCase.Temp_C,
      doMgL: d,
    }).energyKwhPerDay
  );
  console.log("\n[Check 2: Strict Energy Monotonicity E(4.0) > E(2.0) > E(1.0) > E(0.5)]");
  for (let i = 0; i < doProbes.length; i++) {
    console.log(`  DO = ${doProbes[i].toFixed(1)} mg/L -> E = ${energies[i].toFixed(2)} kWh/d`);
  }
  assert.ok(
    energies[3] > energies[2] && energies[2] > energies[1] && energies[1] > energies[0],
    `Energy not strictly monotonic: ${energies}`
  );
  console.log("  -> Strict monotonicity: PASS");

  // --- Check 3: Feasibility & Baseline Savings for both limits (20 & 10 mg/L) ---
  console.log("\n[Check 3: Optimal DO* Feasibility & Baseline Savings]");
  for (const limit of [20, 10]) {
    const res = optimizer.optimizeAerationSetpoint(ensemble, testCase, limit);
    console.log(
      `  Target <= ${limit} mg/L: DO* = ${res.optimalPoint.doMgL.toFixed(2)} mg/L | ` +
      `BOD* = ${res.optimalPoint.predictedBodMgL.toFixed(2)} mg/L | ` +
      `E* = ${res.optimalPoint.energyKwhPerDay.toFixed(1)} kWh/d | ` +
      `E(4.0) = ${res.baselineHighDoPoint.energyKwhPerDay.toFixed(1)} kWh/d | ` +
      `Savings vs 4.0 = ${res.savingsVsBaseline4MgL.pctEnergySaved.toFixed(1)}% (${res.savingsVsBaseline4MgL.monthlyCostThb.toFixed(0)} THB/mo)`
    );
    assert.ok(res.points.length === 45, `Expected 45 sweep points, got ${res.points.length}`);
    assert.ok(res.hasFeasibleSolution, `Expected feasible solution for limit ${limit}`);
    assert.ok(res.optimalPoint.doMgL >= 0.5, `DO* below biological floor: ${res.optimalPoint.doMgL}`);
    assert.ok(
      res.optimalPoint.predictedBodMgL <= limit,
      `BOD* exceeds limit ${limit}: ${res.optimalPoint.predictedBodMgL}`
    );
    assert.ok(
      res.optimalPoint.energyKwhPerDay <= res.baselineHighDoPoint.energyKwhPerDay,
      `E(DO*) exceeds E(4.0)`
    );
  }
  console.log("  -> Optimal DO* feasibility & savings checks: PASS");

  // --- Check 4: Speed benchmark (200 full 45-point sweeps) ---
  for (let w = 0; w < 10; w++) {
    optimizer.optimizeAerationSetpoint(ensemble, testCase, 20);
  }
  const N = 200;
  const times = [];
  const t0 = performance.now();
  for (let i = 0; i < N; i++) {
    const s0 = performance.now();
    optimizer.optimizeAerationSetpoint(ensemble, testCase, 20);
    times.push(performance.now() - s0);
  }
  const meanMs = (performance.now() - t0) / N;
  const sorted = [...times].sort((a, b) => a - b);
  const p95Ms = sorted[Math.min(N - 1, Math.ceil(0.95 * N) - 1)];
  console.log("\n[Check 4: Full 45-Point DO Pareto Sweep Speed (200 runs)]");
  console.log(`  Mean: ${meanMs.toFixed(4)} ms | P95: ${p95Ms.toFixed(4)} ms (limit < 25.0 ms)`);
  assert.ok(meanMs < 25.0, `Sweep latency too slow: ${meanMs} ms >= 25.0 ms`);
  console.log("  -> Speed assertion (< 25 ms): PASS");

  console.log("\n" + "=".repeat(74));
  console.log("ALL AI AERATION OPTIMIZER CHECKS PASSED (AC-1)");
  console.log("=".repeat(74));
}

main();
