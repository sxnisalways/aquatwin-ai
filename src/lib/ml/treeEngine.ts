/**
 * Pure TypeScript Tree Engine & TreeSHAP Interfaces (V1 Placeholder)
 *
 * Locked V1 architecture:
 *   - Uses JSON-exported XGBoost/LightGBM trees evaluated purely in TypeScript
 *   - Live client-side TreeSHAP feature attributions (< 1 ms, < 1.5 MB model.json)
 *   - NO onnxruntime-web allowed in V1
 *
 * Training status:
 *   - Model weights are NOT trained or bundled in TASK-001.
 *   - Waiting for Colab Smoke Test artifacts (model.json + parity_test.json) in TASK-002.
 */

export const V1_TREE_ENGINE_CONSTRAINTS = {
  targetName: "Effluent_BOD_mgL",
  maxModelSizeBytes: 1_500_000, // < 1.5 MB
  parityTolerance: 1e-4, // |TS - Python| <= 1e-4
  targetLatencyMs: 1.0, // < 1 ms per inference in browser
  runtimeEngine: "pure-typescript-json-tree",
  onnxRuntimeAllowed: false,
} as const;

export type SoftSensorModelStatus =
  | "PLACEHOLDER_AWAITING_TASK_002"
  | "READY";

/** Internal decision split node for a JSON-exported binary tree */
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

/** Complete JSON-exported gradient-boosted tree model contract */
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
  /** Metadata verifying TASK-002 provenance and data source transparency */
  metadata: {
    sourceDatasetLabel: string;
    isBenchmarkOrSimulator: true;
    trainedAtIso?: string;
    validationRmse?: number;
    validationMae?: number;
    parityMaxAbsError?: number;
  };
}

/** Input feature map passed to the Effluent BOD5 Soft-Sensor */
export type SoftSensorFeatureVector = Record<string, number | null>;

/** Single feature attribution produced by exact/path-dependent TreeSHAP */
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

/**
 * Evaluates a single JSON-exported decision tree in pure TypeScript.
 * Used as the core building block once model.json arrives in TASK-002.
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

/**
 * Placeholder factory returned by the V1 UI before TASK-002 trains and exports
 * the real XGBoost/LightGBM JSON model from Google Colab.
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
      "รอไฟล์ model.json และ parity_test.json จาก Colab Smoke Test (TASK-002) — V1 ใช้ Pure TypeScript Tree Engine + TreeSHAP เท่านั้น (ไม่ใช้ onnxruntime-web)",
  };
}
