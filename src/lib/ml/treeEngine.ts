/**
 * Pure TypeScript XGBoost Tree Engine & Exact Path-Dependent TreeSHAP
 * (Lundberg et al., 2020 — "From local explanations to global understanding with explainable AI for trees")
 *
 * Locked V1 architecture:
 *   - Zero external ML dependencies (NO onnxruntime-web, NO tensorflow)
 *   - Reads compact JSON exported from XGBoost (public/models/model.json)
 *   - Missing/NaN feature handling via node `dl` (default-left) flag
 *   - Exact path-dependent TreeSHAP using node `cover` (sum_hessian) weights
 *   - Target: < 1.0 ms per single-row predict + TreeSHAP, parity <= 1e-4 vs Python
 */

export const V1_TREE_ENGINE_CONSTRAINTS = {
  targetName: "Effluent_BOD_mgL",
  maxModelSizeBytes: 1_500_000, // < 1.5 MB
  parityTolerance: 1e-4, // |TS - Python| <= 1e-4
  additivityTolerance: 1e-5, // |bias + sum(shap) - pred| <= 1e-5
  targetLatencyMs: 1.0, // < 1 ms per inference in browser
  runtimeEngine: "pure-typescript-json-tree",
  onnxRuntimeAllowed: false,
} as const;

export type SoftSensorModelStatus =
  | "PLACEHOLDER_AWAITING_TASK_002"
  | "READY";

/** Internal decision split node for a normalized binary tree */
export interface TreeSplitNode {
  kind: "split";
  nodeId: number;
  featureIndex: number;
  featureName: string;
  threshold: number;
  /** Direction taken when feature value is null/NaN */
  defaultLeft: boolean;
  /** Sample cover / hessian sum used by TreeSHAP */
  cover?: number;
  left: DecisionTreeNode;
  right: DecisionTreeNode;
}

/** Terminal leaf node returning additive score contribution */
export interface TreeLeafNode {
  kind: "leaf";
  nodeId: number;
  value: number;
  /** Sample cover / hessian sum used by TreeSHAP */
  cover?: number;
}

export type DecisionTreeNode = TreeSplitNode | TreeLeafNode;

/** Single exported boosting tree */
export interface ExportedTree {
  treeId: number;
  root: DecisionTreeNode;
}

/** Complete JSON-exported gradient-boosted tree model contract (normalized) */
export interface ExportedTreeEnsembleModel {
  schemaVersion: "1.0.0";
  modelFamily: "xgboost" | "lightgbm";
  targetName: string;
  targetUnit: "mg/L";
  /** Base score / expected value before adding tree leaf outputs */
  baseScore: number;
  learningRate: number;
  featureNames: string[];
  /** Number of trees in the ensemble */
  trees: ExportedTree[];
  /** Metadata verifying provenance and data source transparency */
  metadata: {
    sourceDatasetLabel: string;
    isBenchmarkOrSimulator: true;
    trainedAtIso?: string;
    validationRmse?: number;
    validationMae?: number;
    validationR2?: number;
    parityMaxAbsError?: number;
  };
}

// ---------------------------------------------------------------------------
// Compact XGBoost JSON format produced by scripts/run_smoke_test.py (TASK-002)
// ---------------------------------------------------------------------------

export interface CompactTreeLeafNode {
  id: number;
  leaf: number;
  cover: number;
}

export interface CompactTreeSplitNode {
  id: number;
  /** Feature index matching `model.features` order */
  f: number;
  /** Split threshold (float32-faithful from XGBoost) */
  th: number;
  /** Default-left flag for missing/NaN values: 1 = left, 0 = right */
  dl: 0 | 1 | boolean;
  /** Sample cover (sum_hessian) */
  cover: number;
  weight?: number;
  gain?: number;
  l: CompactTreeNode;
  r: CompactTreeNode;
}

export type CompactTreeNode = CompactTreeSplitNode | CompactTreeLeafNode;

export interface CompactExportedTree {
  tree_id: number;
  root: CompactTreeNode;
}

export interface CompactModelMetrics {
  mae: number;
  rmse: number;
  r2: number;
}

export interface CompactModelSplitInfo {
  strategy: string;
  n_runs?: number;
  train_rows: number;
  test_rows: number;
}

export interface CompactFeatureRange {
  min: number;
  max: number;
  default: number;
}

export interface CompactDoSanityCheck {
  do_mgL: number[];
  pred_bod_mgL: number[];
  delta_4_0_minus_0_02?: number;
  delta_4_0_minus_0_4?: number;
}

export interface CompactXGBoostModel {
  schema_version: string;
  model_family: "xgboost";
  xgboost_version?: string;
  target: string;
  target_unit: string;
  data_source: string;
  simulator?: string;
  is_benchmark_or_simulator: boolean;
  transparency_note?: string;
  trained_at_iso?: string;
  split?: CompactModelSplitInfo;
  base_score: number;
  learning_rate: number;
  features: string[];
  feature_ranges?: Record<string, CompactFeatureRange>;
  do_sanity_check?: CompactDoSanityCheck;
  n_trees: number;
  metrics: CompactModelMetrics;
  trees: CompactExportedTree[];
}

/** Input feature map passed to the Effluent BOD5 Soft-Sensor */
export type SoftSensorFeatureVector = Record<string, number | null>;

/** Single feature attribution produced by exact path-dependent TreeSHAP */
export interface ShapContribution {
  featureName: string;
  featureValue: number | null;
  shapValue: number;
  direction: "increases_bod" | "decreases_bod" | "neutral";
}

/** Output contract returned by the Pure TypeScript Tree Engine + TreeSHAP */
export interface TreePredictionResult {
  status: SoftSensorModelStatus;
  targetName: string;
  predictedValueMgL: number | null;
  baseValueMgL: number | null;
  shapContributions: ShapContribution[];
  inferenceLatencyMs: number | null;
  message: string;
}

/** Internal flat/typed-array tree representation for zero-allocation hot-path speed */
interface CompiledTree {
  isLeaf: Uint8Array;
  featureIndex: Int16Array;
  threshold: Float64Array;
  defaultLeft: Uint8Array;
  leftChild: Int32Array;
  rightChild: Int32Array;
  leftFrac: Float64Array;
  rightFrac: Float64Array;
  value: Float64Array;
  cover: Float64Array;
  expectedValue: number;
  maxDepth: number;
}

/** Pre-compiled model ready for sub-millisecond prediction and Exact TreeSHAP */
export interface CompiledTreeEnsemble {
  raw: CompactXGBoostModel;
  targetName: string;
  targetUnit: string;
  featureNames: string[];
  featureCount: number;
  baseScore: number;
  /** Exact cover-weighted expected value matching XGBoost pred_contribs bias */
  expectedBias: number;
  learningRate: number;
  treeCount: number;
  maxDepth: number;
  pathStride: number;
  trees: CompiledTree[];
  // Reusable scratch buffers to keep per-call allocations near zero
  featureBuffer: Float64Array;
  shapBuffer: Float64Array;
  pathFeature: Int32Array;
  pathZero: Float64Array;
  pathOne: Float64Array;
  pathWeight: Float64Array;
}

function isCompactLeaf(node: CompactTreeNode): node is CompactTreeLeafNode {
  return "leaf" in node;
}

function countNodesAndDepth(node: CompactTreeNode, depth: number): { count: number; maxDepth: number } {
  if (isCompactLeaf(node)) {
    return { count: 1, maxDepth: depth };
  }
  const left = countNodesAndDepth(node.l, depth + 1);
  const right = countNodesAndDepth(node.r, depth + 1);
  return {
    count: 1 + left.count + right.count,
    maxDepth: Math.max(left.maxDepth, right.maxDepth),
  };
}

function compileTree(compactTree: CompactExportedTree): CompiledTree {
  const { count, maxDepth } = countNodesAndDepth(compactTree.root, 0);
  const isLeaf = new Uint8Array(count);
  const featureIndex = new Int16Array(count);
  const threshold = new Float64Array(count);
  const defaultLeft = new Uint8Array(count);
  const leftChild = new Int32Array(count);
  const rightChild = new Int32Array(count);
  const leftFrac = new Float64Array(count);
  const rightFrac = new Float64Array(count);
  const value = new Float64Array(count);
  const cover = new Float64Array(count);

  let cursor = 0;

  function flatten(node: CompactTreeNode): number {
    const idx = cursor++;
    cover[idx] = Number.isFinite(node.cover) ? node.cover : 0;

    if (isCompactLeaf(node)) {
      isLeaf[idx] = 1;
      featureIndex[idx] = -1;
      leftChild[idx] = -1;
      rightChild[idx] = -1;
      value[idx] = node.leaf;
      return idx;
    }

    isLeaf[idx] = 0;
    featureIndex[idx] = node.f;
    threshold[idx] = node.th;
    defaultLeft[idx] = node.dl === 1 || node.dl === true ? 1 : 0;
    const lIdx = flatten(node.l);
    const rIdx = flatten(node.r);
    leftChild[idx] = lIdx;
    rightChild[idx] = rIdx;
    const lc = cover[lIdx];
    const rc = cover[rIdx];
    const childSum = lc + rc;
    if (cover[idx] <= 0 && childSum > 0) {
      cover[idx] = childSum;
    }
    if (childSum > 0) {
      leftFrac[idx] = lc / childSum;
      rightFrac[idx] = rc / childSum;
    } else {
      leftFrac[idx] = 0.5;
      rightFrac[idx] = 0.5;
    }
    return idx;
  }

  flatten(compactTree.root);

  // Exact cover-weighted expected value E[f(X)] for this tree
  function computeExpected(idx: number): number {
    if (isLeaf[idx] === 1) {
      return value[idx];
    }
    const lIdx = leftChild[idx];
    const rIdx = rightChild[idx];
    return leftFrac[idx] * computeExpected(lIdx) + rightFrac[idx] * computeExpected(rIdx);
  }

  return {
    isLeaf,
    featureIndex,
    threshold,
    defaultLeft,
    leftChild,
    rightChild,
    leftFrac,
    rightFrac,
    value,
    cover,
    expectedValue: computeExpected(0),
    maxDepth,
  };
}

/**
 * Validates and compiles a compact XGBoost model.json payload into typed-array
 * trees for sub-millisecond inference and Exact Path-Dependent TreeSHAP.
 */
export function compileCompactModel(model: CompactXGBoostModel): CompiledTreeEnsemble {
  if (!model || !Array.isArray(model.features) || model.features.length === 0) {
    throw new Error("Invalid model.json: missing non-empty `features` array.");
  }
  if (!Array.isArray(model.trees) || model.trees.length === 0) {
    throw new Error("Invalid model.json: missing non-empty `trees` array.");
  }
  if (!Number.isFinite(model.base_score)) {
    throw new Error("Invalid model.json: `base_score` must be a finite number.");
  }

  const compiledTrees = model.trees.map(compileTree);
  let maxDepth = 0;
  let treeExpectedSum = 0;
  for (let i = 0; i < compiledTrees.length; i++) {
    if (compiledTrees[i].maxDepth > maxDepth) {
      maxDepth = compiledTrees[i].maxDepth;
    }
    treeExpectedSum += compiledTrees[i].expectedValue;
  }

  const featureCount = model.features.length;
  const pathStride = maxDepth + 2;
  const pathCapacity = (maxDepth + 3) * pathStride;

  return {
    raw: model,
    targetName: model.target || V1_TREE_ENGINE_CONSTRAINTS.targetName,
    targetUnit: model.target_unit || "mg/L",
    featureNames: [...model.features],
    featureCount,
    baseScore: model.base_score,
    expectedBias: model.base_score + treeExpectedSum,
    learningRate: model.learning_rate,
    treeCount: compiledTrees.length,
    maxDepth,
    pathStride,
    trees: compiledTrees,
    featureBuffer: new Float64Array(featureCount),
    shapBuffer: new Float64Array(featureCount),
    pathFeature: new Int32Array(pathCapacity),
    pathZero: new Float64Array(pathCapacity),
    pathOne: new Float64Array(pathCapacity),
    pathWeight: new Float64Array(pathCapacity),
  };
}

/**
 * Fetches and compiles `/models/model.json` (client-side helper for Next.js UI).
 */
export async function loadCompiledModelFromUrl(
  url = "/models/model.json"
): Promise<CompiledTreeEnsemble> {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Failed to load model from ${url} (HTTP ${response.status}).`);
  }
  const json = (await response.json()) as CompactXGBoostModel;
  const ensemble = compileCompactModel(json);
  // Warm up V8 JIT so the first displayed UI inference latency reflects steady-state speed
  const warmBuf = ensemble.featureBuffer;
  for (let i = 0; i < ensemble.featureCount; i++) {
    const def = ensemble.raw.feature_ranges?.[ensemble.featureNames[i]]?.default;
    warmBuf[i] = Number.isFinite(def) ? (def as number) : 0;
  }
  for (let w = 0; w < 5; w++) {
    predictAndExplainArray(ensemble, warmBuf);
  }
  return ensemble;
}

/**
 * Converts a compact model into the normalized ExportedTreeEnsembleModel shape.
 */
export function normalizeCompactModel(
  model: CompactXGBoostModel
): ExportedTreeEnsembleModel {
  function convertNode(node: CompactTreeNode): DecisionTreeNode {
    if (isCompactLeaf(node)) {
      return {
        kind: "leaf",
        nodeId: node.id,
        value: node.leaf,
        cover: node.cover,
      };
    }
    return {
      kind: "split",
      nodeId: node.id,
      featureIndex: node.f,
      featureName: model.features[node.f] ?? `f${node.f}`,
      threshold: node.th,
      defaultLeft: node.dl === 1 || node.dl === true,
      cover: node.cover,
      left: convertNode(node.l),
      right: convertNode(node.r),
    };
  }

  return {
    schemaVersion: "1.0.0",
    modelFamily: "xgboost",
    targetName: model.target,
    targetUnit: "mg/L",
    baseScore: model.base_score,
    learningRate: model.learning_rate,
    featureNames: [...model.features],
    trees: model.trees.map((t) => ({
      treeId: t.tree_id,
      root: convertNode(t.root),
    })),
    metadata: {
      sourceDatasetLabel: model.data_source,
      isBenchmarkOrSimulator: true,
      trainedAtIso: model.trained_at_iso,
      validationMae: model.metrics?.mae,
      validationRmse: model.metrics?.rmse,
      validationR2: model.metrics?.r2,
    },
  };
}

/**
 * Evaluates a single normalized JSON-exported decision tree in pure TypeScript.
 */
export function evaluateTreeNode(
  node: DecisionTreeNode,
  features: SoftSensorFeatureVector
): number {
  let current: DecisionTreeNode = node;

  while (current.kind === "split") {
    const rawValue = features[current.featureName];
    const isMissing = rawValue === null || rawValue === undefined || Number.isNaN(rawValue);
    const goLeft = isMissing ? current.defaultLeft : rawValue < current.threshold;
    current = goLeft ? current.left : current.right;
  }

  return current.value;
}

/** Fast prediction across a compiled tree ensemble using a numeric feature array */
export function predictCompiledArray(
  ensemble: CompiledTreeEnsemble,
  featureValues: ArrayLike<number>
): number {
  let total = ensemble.baseScore;
  const trees = ensemble.trees;

  for (let t = 0; t < trees.length; t++) {
    const tree = trees[t];
    let idx = 0;
    while (tree.isLeaf[idx] === 0) {
      const fIdx = tree.featureIndex[idx];
      const val = featureValues[fIdx];
      const goLeft =
        Number.isNaN(val)
          ? tree.defaultLeft[idx] === 1
          : val < tree.threshold[idx];
      idx = goLeft ? tree.leftChild[idx] : tree.rightChild[idx];
    }
    total += tree.value[idx];
  }

  return total;
}

// ---------------------------------------------------------------------------
// Exact Path-Dependent TreeSHAP (Lundberg et al., 2020 — Algorithm 2)
// Register-friendly recursion over pre-allocated TypedArrays (< 0.3 ms)
// ---------------------------------------------------------------------------

// Precomputed reciprocals 1/1, 1/2, ... 1/64 to avoid inner-loop divisions
const INV_TABLE = new Float64Array(65);
for (let i = 1; i < INV_TABLE.length; i++) {
  INV_TABLE[i] = 1.0 / i;
}

export interface RawPredictionAndShap {
  prediction: number;
  bias: number;
  shapValues: number[];
  latencyMs: number;
}

function nowMs(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now();
  }
  return Date.now();
}

// Module-level scratch pointers set once per predictAndExplainArray call
// so recursive frames only pass 6 primitive/object args in CPU registers.
let gPathFeature: Int32Array<ArrayBufferLike> = new Int32Array(0);
let gPathZero: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gPathOne: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gPathWeight: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gPhi: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gFeatures: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gIsLeaf: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
let gFeatIdx: Int16Array<ArrayBufferLike> = new Int16Array(0);
let gThresh: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gDefLeft: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
let gLeft: Int32Array<ArrayBufferLike> = new Int32Array(0);
let gRight: Int32Array<ArrayBufferLike> = new Int32Array(0);
let gLeftFrac: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gRightFrac: Float64Array<ArrayBufferLike> = new Float64Array(0);
let gValue: Float64Array<ArrayBufferLike> = new Float64Array(0);

function treeShapRecurseFast(
  nodeIdx: number,
  parentBase: number,
  uniqueDepth: number,
  parentZeroFraction: number,
  parentOneFraction: number,
  parentFeatureIndex: number
): void {
  const base = parentBase === -1 ? 0 : parentBase + uniqueDepth + 1;
  if (parentBase !== -1) {
    for (let i = 0; i < uniqueDepth; i++) {
      const dst = base + i;
      const src = parentBase + i;
      gPathFeature[dst] = gPathFeature[src];
      gPathZero[dst] = gPathZero[src];
      gPathOne[dst] = gPathOne[src];
      gPathWeight[dst] = gPathWeight[src];
    }
  }

  // Extend path
  const newPos = base + uniqueDepth;
  gPathFeature[newPos] = parentFeatureIndex;
  gPathZero[newPos] = parentZeroFraction;
  gPathOne[newPos] = parentOneFraction;
  gPathWeight[newPos] = uniqueDepth === 0 ? 1.0 : 0.0;

  const dPlus1 = uniqueDepth + 1;
  if (uniqueDepth > 0) {
    const invD = INV_TABLE[dPlus1];
    for (let i = uniqueDepth - 1; i >= 0; i--) {
      const cur = base + i;
      const w = gPathWeight[cur] * invD;
      gPathWeight[cur + 1] += parentOneFraction * w * (i + 1);
      gPathWeight[cur] = parentZeroFraction * w * (uniqueDepth - i);
    }
  }

  // Leaf node: accumulate exact path-dependent Shapley contributions
  if (gIsLeaf[nodeIdx] === 1) {
    const leafValue = gValue[nodeIdx];
    const lastW = gPathWeight[base + uniqueDepth];
    for (let p = 1; p <= uniqueDepth; p++) {
      const one = gPathOne[base + p];
      const zero = gPathZero[base + p];
      let nextOnePortion = lastW;
      let total = 0.0;

      if (one !== 0) {
        const scale = dPlus1 / one;
        const zeroOverD = zero / dPlus1;
        for (let i = uniqueDepth - 1; i >= 0; i--) {
          const tmp = nextOnePortion * scale * INV_TABLE[i + 1];
          total += tmp;
          nextOnePortion = gPathWeight[base + i] - tmp * zeroOverD * (uniqueDepth - i);
        }
      } else {
        const scale = dPlus1 / zero;
        for (let i = uniqueDepth - 1; i >= 0; i--) {
          total += gPathWeight[base + i] * scale * INV_TABLE[uniqueDepth - i];
        }
      }

      gPhi[gPathFeature[base + p]] += total * (one - zero) * leafValue;
    }
    return;
  }

  const splitFeature = gFeatIdx[nodeIdx];
  const xVal = gFeatures[splitFeature];
  // eslint-disable-next-line no-self-compare
  const goLeft = xVal !== xVal ? gDefLeft[nodeIdx] === 1 : xVal < gThresh[nodeIdx];

  const hotIdx = goLeft ? gLeft[nodeIdx] : gRight[nodeIdx];
  const coldIdx = goLeft ? gRight[nodeIdx] : gLeft[nodeIdx];
  const hotZeroFraction = goLeft ? gLeftFrac[nodeIdx] : gRightFrac[nodeIdx];
  const coldZeroFraction = goLeft ? gRightFrac[nodeIdx] : gLeftFrac[nodeIdx];

  // Check if splitFeature is already on the current unique path
  let incomingZeroFraction = 1.0;
  let incomingOneFraction = 1.0;
  let existingPathIndex = -1;
  for (let i = 1; i <= uniqueDepth; i++) {
    if (gPathFeature[base + i] === splitFeature) {
      existingPathIndex = i;
      break;
    }
  }

  let nextUniqueDepth = uniqueDepth;
  if (existingPathIndex !== -1) {
    incomingZeroFraction = gPathZero[base + existingPathIndex];
    incomingOneFraction = gPathOne[base + existingPathIndex];
    // Inline unwindPath
    let nextOnePortion = gPathWeight[base + uniqueDepth];
    if (incomingOneFraction !== 0) {
      const scale = dPlus1 / incomingOneFraction;
      const zeroOverD = incomingZeroFraction / dPlus1;
      for (let i = uniqueDepth - 1; i >= 0; i--) {
        const cur = base + i;
        const tmp = gPathWeight[cur];
        const uw = nextOnePortion * scale * INV_TABLE[i + 1];
        gPathWeight[cur] = uw;
        nextOnePortion = tmp - uw * zeroOverD * (uniqueDepth - i);
      }
    } else {
      const scale = dPlus1 / incomingZeroFraction;
      for (let i = uniqueDepth - 1; i >= 0; i--) {
        const cur = base + i;
        gPathWeight[cur] = gPathWeight[cur] * scale * INV_TABLE[uniqueDepth - i];
      }
    }
    for (let i = existingPathIndex; i < uniqueDepth; i++) {
      const dst = base + i;
      gPathFeature[dst] = gPathFeature[dst + 1];
      gPathZero[dst] = gPathZero[dst + 1];
      gPathOne[dst] = gPathOne[dst + 1];
    }
    nextUniqueDepth -= 1;
  }

  const nextDepth = nextUniqueDepth + 1;
  treeShapRecurseFast(
    hotIdx,
    base,
    nextDepth,
    hotZeroFraction * incomingZeroFraction,
    incomingOneFraction,
    splitFeature
  );
  treeShapRecurseFast(
    coldIdx,
    base,
    nextDepth,
    coldZeroFraction * incomingZeroFraction,
    0.0,
    splitFeature
  );
}

/**
 * Computes exact prediction + exact path-dependent TreeSHAP values for a single
 * numeric feature vector aligned with `ensemble.featureNames`.
 */
export function predictAndExplainArray(
  ensemble: CompiledTreeEnsemble,
  featureValues: ArrayLike<number>
): RawPredictionAndShap {
  const t0 = nowMs();

  // Copy input into same-realm Float64Array to avoid cross-realm/polymorphic lookup cost
  const fv = ensemble.featureBuffer;
  const fCount = ensemble.featureCount;
  if (featureValues !== fv) {
    for (let i = 0; i < fCount; i++) {
      fv[i] = featureValues[i];
    }
  }

  const phi = ensemble.shapBuffer;
  phi.fill(0);

  gPathFeature = ensemble.pathFeature;
  gPathZero = ensemble.pathZero;
  gPathOne = ensemble.pathOne;
  gPathWeight = ensemble.pathWeight;
  gPhi = phi;
  gFeatures = fv;

  const trees = ensemble.trees;
  let predSum = ensemble.baseScore;

  for (let t = 0; t < trees.length; t++) {
    const tree = trees[t];
    gIsLeaf = tree.isLeaf;
    gFeatIdx = tree.featureIndex;
    gThresh = tree.threshold;
    gDefLeft = tree.defaultLeft;
    gLeft = tree.leftChild;
    gRight = tree.rightChild;
    gLeftFrac = tree.leftFrac;
    gRightFrac = tree.rightFrac;
    gValue = tree.value;

    // Fast prediction traversal
    let idx = 0;
    while (gIsLeaf[idx] === 0) {
      const val = fv[gFeatIdx[idx]];
      // eslint-disable-next-line no-self-compare
      const goLeft = val !== val ? gDefLeft[idx] === 1 : val < gThresh[idx];
      idx = goLeft ? gLeft[idx] : gRight[idx];
    }
    predSum += gValue[idx];

    // Exact path-dependent TreeSHAP recursion for tree t
    treeShapRecurseFast(0, -1, 0, 1.0, 1.0, -1);
  }

  const shapValues = new Array<number>(fCount);
  for (let i = 0; i < fCount; i++) {
    shapValues[i] = phi[i];
  }

  const latencyMs = nowMs() - t0;

  return {
    prediction: predSum,
    bias: ensemble.expectedBias,
    shapValues,
    latencyMs,
  };
}

/**
 * High-level API for the AquaTwin AI Soft-Sensor UI.
 * Maps a named feature dictionary into the compiled ensemble and returns
 * prediction, expected bias, ordered TreeSHAP attributions, and latency.
 */
export function predictAndExplainSoftSensor(
  ensemble: CompiledTreeEnsemble,
  features: SoftSensorFeatureVector
): TreePredictionResult {
  const buf = ensemble.featureBuffer;
  for (let i = 0; i < ensemble.featureCount; i++) {
    const name = ensemble.featureNames[i];
    const raw = features[name];
    buf[i] = raw === null || raw === undefined || !Number.isFinite(raw) ? Number.NaN : raw;
  }

  const rawResult = predictAndExplainArray(ensemble, buf);

  const contributions: ShapContribution[] = ensemble.featureNames.map((name, i) => {
    const shapValue = rawResult.shapValues[i];
    const rawVal = features[name];
    const direction: ShapContribution["direction"] =
      Math.abs(shapValue) < 1e-6
        ? "neutral"
        : shapValue > 0
          ? "increases_bod"
          : "decreases_bod";
    return {
      featureName: name,
      featureValue:
        rawVal === null || rawVal === undefined || !Number.isFinite(rawVal)
          ? null
          : rawVal,
      shapValue,
      direction,
    };
  });

  // Sort UI attributions by largest absolute impact first
  contributions.sort((a, b) => Math.abs(b.shapValue) - Math.abs(a.shapValue));

  return {
    status: "READY",
    targetName: ensemble.targetName,
    predictedValueMgL: rawResult.prediction,
    baseValueMgL: rawResult.bias,
    shapContributions: contributions,
    inferenceLatencyMs: rawResult.latencyMs,
    message: `Pure TypeScript Tree Engine (${ensemble.treeCount} trees) · ${ensemble.raw.data_source}`,
  };
}

/**
 * Placeholder factory kept for compatibility when model.json is still loading.
 */
export function createPlaceholderSoftSensorResult(): TreePredictionResult {
  return {
    status: "PLACEHOLDER_AWAITING_TASK_002",
    targetName: V1_TREE_ENGINE_CONSTRAINTS.targetName,
    predictedValueMgL: null,
    baseValueMgL: null,
    shapContributions: [],
    inferenceLatencyMs: null,
    message:
      "กำลังโหลดโมเดล public/models/model.json — ใช้ Pure TypeScript Tree Engine + Exact TreeSHAP (ไม่ใช้ onnxruntime-web)",
  };
}
