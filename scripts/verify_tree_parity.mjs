/**
 * AquaTwin AI — TASK-003 Parity & Latency Verification (npm run verify:ml)
 *
 * Transpiles the REAL `src/lib/ml/treeEngine.ts` module via TypeScript compiler API
 * and runs it inside `node:vm` against `public/models/model.json` and all 5 rows
 * of `scripts/parity_test.json`.
 *
 * Verifies:
 *   - AC-1: max(|pred_TS - pred_Python|) <= 1e-4
 *   - AC-2: max(|shap_TS[i] - shap_Python[i]|) <= 1e-4 for all 8 features
 *           max(|bias_TS - expected_bias_Python|) <= 1e-4
 *           local additivity max(|bias_TS + sum(shap_TS) - pred_TS|) <= 1e-5
 *   - AC-3: 1,000 single-row predict + TreeSHAP calls avg latency < 1.0 ms (reports mean & p95)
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
const TREE_ENGINE_PATH = path.join(ROOT, "src", "lib", "ml", "treeEngine.ts");
const MODEL_PATH = path.join(ROOT, "public", "models", "model.json");
const PARITY_PATH = path.join(ROOT, "scripts", "parity_test.json");

function loadTypeScriptModule(filePath) {
  const source = fs.readFileSync(filePath, "utf8");
  const { outputText, diagnostics } = ts.transpileModule(source, {
    fileName: filePath,
    reportDiagnostics: true,
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      strict: true,
      esModuleInterop: true,
    },
  });

  if (diagnostics && diagnostics.length > 0) {
    const formatted = diagnostics
      .map((d) => ts.flattenDiagnosticMessageText(d.messageText, "\n"))
      .join("\n");
    throw new Error(`TypeScript transpile diagnostics in ${filePath}:\n${formatted}`);
  }

  // Load in native V8 realm (matches real Next.js / browser runtime speed)
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "aquatwin-ml-"));
  const tmpFile = path.join(tmpDir, "treeEngine.cjs");
  fs.writeFileSync(tmpFile, outputText, "utf8");
  try {
    delete require.cache[tmpFile];
    return require(tmpFile);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function percentile(sortedValues, p) {
  if (sortedValues.length === 0) return 0;
  const idx = Math.min(
    sortedValues.length - 1,
    Math.max(0, Math.ceil((p / 100) * sortedValues.length) - 1)
  );
  return sortedValues[idx];
}

function main() {
  console.log("=".repeat(76));
  console.log("AquaTwin AI TASK-003 — Pure TS Tree Engine & Exact TreeSHAP Verification");
  console.log("=".repeat(76));

  const modelBytes = fs.statSync(MODEL_PATH).size;
  const rawModel = JSON.parse(fs.readFileSync(MODEL_PATH, "utf8"));
  const parity = JSON.parse(fs.readFileSync(PARITY_PATH, "utf8"));

  console.log(`Model file: public/models/model.json (${modelBytes.toLocaleString()} bytes / ${(modelBytes / (1024 * 1024)).toFixed(3)} MB)`);
  console.log(`Data source: ${rawModel.data_source} (is_benchmark_or_simulator=${rawModel.is_benchmark_or_simulator})`);
  console.log(`Trees: ${rawModel.trees.length} | Features: ${rawModel.features.length} | base_score: ${rawModel.base_score}`);
  console.log(`Parity test cases: ${parity.cases.length} | tolerance: <= 1e-4 | additivity: <= 1e-5`);

  const treeEngine = loadTypeScriptModule(TREE_ENGINE_PATH);
  const ensemble = treeEngine.compileCompactModel(rawModel);
  console.log(`Compiled expectedBias (cover-weighted): ${ensemble.expectedBias.toFixed(8)} (maxDepth=${ensemble.maxDepth})`);

  // --- AC-1 & AC-2: Parity & Local Additivity across all 5 rows ---
  const PRED_TOL = 1e-4;
  const SHAP_TOL = 1e-4;
  const BIAS_TOL = 1e-4;
  const ADD_TOL = 1e-5;

  let maxPredErr = 0;
  let maxShapErr = 0;
  let maxBiasErr = 0;
  let maxAdditivityErr = 0;
  let worstShapDetail = "";

  console.log("\n[AC-1 & AC-2: 5-Row Prediction, Expected Bias & Exact TreeSHAP Parity]");
  console.log(
    "Row | testIdx | pred_TS    | pred_Py    | |predErr|  | |biasErr|  | max|shapErr| | |addErr|   | Status"
  );
  console.log(
    "----+---------+------------+------------+------------+------------+--------------+------------+-------"
  );

  for (let r = 0; r < parity.cases.length; r++) {
    const tc = parity.cases[r];
    const featVec = rawModel.features.map((name) => {
      const v = tc.features[name];
      return v === null || v === undefined ? Number.NaN : Number(v);
    });

    const out = treeEngine.predictAndExplainArray(ensemble, featVec);
    const predErr = Math.abs(out.prediction - tc.expected_prediction);
    const biasErr = Math.abs(out.bias - tc.expected_bias);
    const shapSum = out.shapValues.reduce((s, v) => s + v, 0);
    const addErr = Math.abs(out.bias + shapSum - out.prediction);

    let rowMaxShapErr = 0;
    for (let f = 0; f < rawModel.features.length; f++) {
      const name = rawModel.features[f];
      const pyVal = tc.expected_shap[name];
      const tsVal = out.shapValues[f];
      const err = Math.abs(tsVal - pyVal);
      if (err > rowMaxShapErr) {
        rowMaxShapErr = err;
      }
      if (err > maxShapErr) {
        maxShapErr = err;
        worstShapDetail = `row ${r + 1} ${name}: TS=${tsVal.toFixed(8)} vs Py=${pyVal.toFixed(8)} (err=${err.toExponential(2)})`;
      }
    }

    maxPredErr = Math.max(maxPredErr, predErr);
    maxBiasErr = Math.max(maxBiasErr, biasErr);
    maxAdditivityErr = Math.max(maxAdditivityErr, addErr);

    const rowOk =
      predErr <= PRED_TOL &&
      biasErr <= BIAS_TOL &&
      rowMaxShapErr <= SHAP_TOL &&
      addErr <= ADD_TOL;

    console.log(
      `  ${r + 1} | ${String(tc.row_index).padStart(7)} | ${out.prediction.toFixed(6).padStart(10)} | ${tc.expected_prediction.toFixed(6).padStart(10)} | ${predErr.toExponential(2).padStart(10)} | ${biasErr.toExponential(2).padStart(10)} | ${rowMaxShapErr.toExponential(2).padStart(12)} | ${addErr.toExponential(2).padStart(10)} | ${rowOk ? "PASS" : "FAIL"}`
    );
  }

  console.log("\n[Per-Feature Worst SHAP Diff Across All 5 Rows x 8 Features]");
  console.log(`  Worst SHAP diff: ${worstShapDetail}`);

  // Also print Row 1 feature-by-feature breakdown
  const row1 = parity.cases[0];
  const row1Vec = rawModel.features.map((name) => Number(row1.features[name]));
  const row1Out = treeEngine.predictAndExplainArray(ensemble, row1Vec);
  console.log("\n[Row 1 Feature-by-Feature Exact TreeSHAP Check]");
  console.log("  Feature          | SHAP_TS      | SHAP_Py      | Abs Error");
  console.log("  -----------------+--------------+--------------+----------");
  for (let f = 0; f < rawModel.features.length; f++) {
    const name = rawModel.features[f];
    const tsV = row1Out.shapValues[f];
    const pyV = row1.expected_shap[name];
    console.log(
      `  ${name.padEnd(16)} | ${tsV.toFixed(6).padStart(12)} | ${pyV.toFixed(6).padStart(12)} | ${Math.abs(tsV - pyV).toExponential(2)}`
    );
  }

  // --- AC-1/2 missing-value (NaN) smoke test via dl flag ---
  const nanVec = rawModel.features.map(() => Number.NaN);
  const nanOut = treeEngine.predictAndExplainArray(ensemble, nanVec);
  assert.ok(Number.isFinite(nanOut.prediction), "Prediction for all-NaN input must be finite via default-left (dl) flag.");
  const nanAddErr = Math.abs(nanOut.bias + nanOut.shapValues.reduce((s, v) => s + v, 0) - nanOut.prediction);
  assert.ok(nanAddErr <= ADD_TOL, `All-NaN additivity failed: ${nanAddErr}`);
  console.log(`\n[Missing/NaN Input Check (dl flag)]: pred=${nanOut.prediction.toFixed(6)} | addErr=${nanAddErr.toExponential(2)} -> PASS`);

  // --- AC-3: 1,000 single-row predict + TreeSHAP latency benchmark ---
  const N_ITERS = 1000;
  const sampleVectors = parity.cases.map((tc) =>
    rawModel.features.map((name) => Number(tc.features[name]))
  );

  // Brief JIT warm-up (20 calls)
  for (let w = 0; w < 20; w++) {
    treeEngine.predictAndExplainArray(ensemble, sampleVectors[w % sampleVectors.length]);
  }

  const latenciesMs = new Array(N_ITERS);
  const tStartTotal = performance.now();
  for (let i = 0; i < N_ITERS; i++) {
    const t0 = performance.now();
    treeEngine.predictAndExplainArray(ensemble, sampleVectors[i % sampleVectors.length]);
    latenciesMs[i] = performance.now() - t0;
  }
  const totalMs = performance.now() - tStartTotal;
  const meanMs = totalMs / N_ITERS;
  const sorted = [...latenciesMs].sort((a, b) => a - b);
  const p50Ms = percentile(sorted, 50);
  const p95Ms = percentile(sorted, 95);
  const p99Ms = percentile(sorted, 99);
  const minMs = sorted[0];
  const maxMs = sorted[sorted.length - 1];

  console.log("\n[AC-3: Single-Row Latency Benchmark (1,000 calls, predict + Exact TreeSHAP)]");
  console.log(`  Total time: ${totalMs.toFixed(3)} ms`);
  console.log(`  Mean:       ${meanMs.toFixed(4)} ms (target < 1.0000 ms)`);
  console.log(`  P50 / P95 / P99: ${p50Ms.toFixed(4)} / ${p95Ms.toFixed(4)} / ${p99Ms.toFixed(4)} ms`);
  console.log(`  Min / Max:  ${minMs.toFixed(4)} / ${maxMs.toFixed(4)} ms`);

  console.log("\n[Summary Threshold Assertions]");
  console.log(`  AC-1 max(|pred_TS - pred_Py|)    = ${maxPredErr.toExponential(3)} (limit <= 1e-4)`);
  console.log(`  AC-2 max(|shap_TS - shap_Py|)    = ${maxShapErr.toExponential(3)} (limit <= 1e-4)`);
  console.log(`  AC-2 max(|bias_TS - bias_Py|)    = ${maxBiasErr.toExponential(3)} (limit <= 1e-4)`);
  console.log(`  AC-2 max(|bias + sumSHAP - pred|)= ${maxAdditivityErr.toExponential(3)} (limit <= 1e-5)`);
  console.log(`  AC-3 mean latency                = ${meanMs.toFixed(4)} ms (limit < 1.0 ms)`);

  assert.ok(maxPredErr <= PRED_TOL, `AC-1 FAILED: maxPredErr=${maxPredErr} > ${PRED_TOL}`);
  assert.ok(maxShapErr <= SHAP_TOL, `AC-2 FAILED: maxShapErr=${maxShapErr} > ${SHAP_TOL}`);
  assert.ok(maxBiasErr <= BIAS_TOL, `AC-2 FAILED: maxBiasErr=${maxBiasErr} > ${BIAS_TOL}`);
  assert.ok(maxAdditivityErr <= ADD_TOL, `AC-2 FAILED: maxAdditivityErr=${maxAdditivityErr} > ${ADD_TOL}`);
  assert.ok(meanMs < 1.0, `AC-3 FAILED: meanMs=${meanMs} >= 1.0 ms`);

  console.log("\n" + "=".repeat(76));
  console.log("ALL ML PARITY & LATENCY CHECKS PASSED (AC-1, AC-2, AC-3)");
  console.log("=".repeat(76));
}

main();
