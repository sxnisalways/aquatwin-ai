#!/usr/bin/env python3
"""
AquaTwin AI — TASK-002 Smoke Test (A: bsm2-python, B: XGBoost -> model.json, C: parity_test.json)

Transparency notice:
  - Part A uses bsm2-python BSM2OL (IWA Benchmark Simulation Model No. 2 open-loop simulator).
  - Part B uses synthetic benchmark data (`synthetic_80k_smoke_benchmark`) strictly for
    smoke testing the training/export/TreeSHAP pipeline. It is NOT real Thai plant data.
  - No onnxruntime or onnxruntime-web is used.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from bsm2_python import BSM2OL
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_OUT_PATH = REPO_ROOT / "public" / "models" / "model.json"
PARITY_OUT_PATH = REPO_ROOT / "scripts" / "parity_test.json"

MAX_MODEL_SIZE_BYTES = 1_500_000
PARITY_TOLERANCE = 1e-4

FEATURE_NAMES = [
    "Influent_BOD_mgL",
    "Influent_COD_mgL",
    "Influent_TSS_mgL",
    "Influent_TKN_mgL",
    "Flow_m3d",
    "MLSS_mgL",
    "DO_mgL",
    "Temp_C",
]
TARGET_NAME = "Effluent_BOD_mgL"
DATA_SOURCE_LABEL = "synthetic_80k_smoke_benchmark"


def run_smoke_test_a() -> dict[str, Any]:
    """Smoke Test A: Run bsm2-python BSM2OL for the first 14 days (simtime <= 14.0)."""
    print("\n" + "=" * 72)
    print("SMOKE TEST A — bsm2-python BSM2OL (14-day open-loop run)")
    print("=" * 72)

    t0 = time.perf_counter()
    bsm = BSM2OL(endtime=14.0)
    steps_to_run = int(np.sum(bsm.simtime <= 14.0))
    for i in range(steps_to_run):
        bsm.step(i)
    elapsed_s = time.perf_counter() - t0

    y_eff = np.asarray(bsm.y_eff_all[:steps_to_run])
    y_in = np.asarray(bsm.y_in_all[:steps_to_run])
    nan_eff = int(np.isnan(y_eff).sum())
    nan_in = int(np.isnan(y_in).sum())
    total_nan = nan_eff + nan_in
    simtime_max = float(bsm.simtime[steps_to_run - 1])

    print(f"  Steps executed (simtime <= 14.0): {steps_to_run}")
    print(f"  Simtime range: {float(bsm.simtime[0]):.4f} -> {simtime_max:.4f} d")
    print(f"  Elapsed wall time: {elapsed_s:.3f} s (target < 15.0 s)")
    print(f"  y_eff_all shape: {tuple(y_eff.shape)}")
    print(f"  y_in_all shape:  {tuple(y_in.shape)}")
    print(f"  NaN count (effluent / influent / total): {nan_eff} / {nan_in} / {total_nan}")

    assert total_nan == 0, f"Expected 0 NaN values in BSM2OL output, got {total_nan}"
    assert simtime_max <= 14.0 + 1e-9, f"Expected simtime <= 14.0, got {simtime_max}"

    target_status = "PASS" if elapsed_s < 15.0 else "WARN (>= 15s)"
    print(f"  -> Smoke Test A status: {target_status} (NaN=0)")

    return {
        "steps": steps_to_run,
        "simtime_max_d": simtime_max,
        "elapsed_s": elapsed_s,
        "y_eff_shape": list(y_eff.shape),
        "nan_count": total_nan,
    }


def generate_synthetic_80k_dataset(n_rows: int = 80_000, seed: int = 42) -> pd.DataFrame:
    """Generate a time-ordered synthetic WWTP benchmark dataset (80,000 rows)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows, dtype=np.float64)

    # Diurnal + seasonal periodic patterns mimicking time-series WWTP operation
    diurnal = np.sin(2.0 * np.pi * t / 96.0)
    seasonal = np.sin(2.0 * np.pi * t / (96.0 * 180.0))

    influent_bod = np.clip(240.0 + 45.0 * diurnal + 25.0 * seasonal + rng.normal(0, 22, n_rows), 80.0, 520.0)
    influent_cod = np.clip(influent_bod * rng.uniform(1.85, 2.35, n_rows) + rng.normal(0, 18, n_rows), 180.0, 1200.0)
    influent_tss = np.clip(210.0 + 35.0 * diurnal + rng.normal(0, 25, n_rows), 60.0, 600.0)
    influent_tkn = np.clip(42.0 + 6.0 * diurnal + rng.normal(0, 5.5, n_rows), 12.0, 95.0)
    flow_m3d = np.clip(2500.0 + 550.0 * diurnal + 200.0 * seasonal + rng.normal(0, 160, n_rows), 900.0, 5200.0)
    mlss_mgL = np.clip(3000.0 + 250.0 * seasonal + rng.normal(0, 280, n_rows), 1500.0, 5000.0)
    do_mgL = np.clip(2.1 - 0.35 * diurnal + rng.normal(0, 0.35, n_rows), 0.3, 5.0)
    temp_C = np.clip(29.0 + 3.5 * seasonal + 1.2 * diurnal + rng.normal(0, 0.8, n_rows), 18.0, 41.0)

    # Physically plausible nonlinear Effluent BOD5 response (for pipeline smoke test only)
    loading = (influent_bod * flow_m3d) / np.maximum(mlss_mgL * 950.0, 1.0)
    do_penalty = np.exp(-1.15 * np.maximum(do_mgL - 0.2, 0.0)) * 18.0
    temp_factor = 1.0 - 0.015 * (temp_C - 28.0)
    cod_ratio_effect = 0.012 * np.maximum(influent_cod - 1.9 * influent_bod, 0.0)
    tss_carryover = 0.014 * np.maximum(influent_tss - 180.0, 0.0)
    tkn_load = 0.045 * np.maximum(influent_tkn - 35.0, 0.0)

    effluent_bod = (
        4.5
        + 13.5 * loading * np.clip(temp_factor, 0.75, 1.3)
        + do_penalty
        + cod_ratio_effect
        + tss_carryover
        + tkn_load
        + 0.018 * np.maximum(influent_bod - 220.0, 0.0)
        + rng.normal(0.0, 0.9, n_rows)
    )
    effluent_bod = np.clip(effluent_bod, 1.0, 65.0)

    return pd.DataFrame(
        {
            "Influent_BOD_mgL": influent_bod,
            "Influent_COD_mgL": influent_cod,
            "Influent_TSS_mgL": influent_tss,
            "Influent_TKN_mgL": influent_tkn,
            "Flow_m3d": flow_m3d,
            "MLSS_mgL": mlss_mgL,
            "DO_mgL": do_mgL,
            "Temp_C": temp_C,
            TARGET_NAME: effluent_bod,
        }
    )


def parse_base_score(raw_base_score: Any) -> float:
    """Parse XGBoost 2.x/3.x base_score which may be a float or string like '[1.23E1]'."""
    if isinstance(raw_base_score, (int, float)):
        return float(raw_base_score)
    s = str(raw_base_score).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    return float(s)


def convert_ubj_tree_to_compact(tree: dict[str, Any]) -> dict[str, Any]:
    """Convert an XGBoost JSON-saved tree dict into a compact node-indexed structure."""
    left_children = tree["left_children"]
    right_children = tree["right_children"]
    split_indices = tree["split_indices"]
    split_conditions = tree["split_conditions"]
    default_left = tree["default_left"]
    sum_hessian = tree.get("sum_hessian", [])
    loss_changes = tree.get("loss_changes", [])
    base_weights = tree.get("base_weights", [])

    def build_node(node_id: int) -> dict[str, Any]:
        left_id = int(left_children[node_id])
        right_id = int(right_children[node_id])
        cover = round(float(sum_hessian[node_id]), 4) if node_id < len(sum_hessian) else 0.0

        if left_id == -1 and right_id == -1:
            return {
                "id": node_id,
                "leaf": float(f"{float(split_conditions[node_id]):.7g}"),
                "cover": cover,
            }

        node: dict[str, Any] = {
            "id": node_id,
            "f": int(split_indices[node_id]),
            "th": float(f"{float(split_conditions[node_id]):.7g}"),
            "dl": 1 if int(default_left[node_id]) == 1 else 0,
            "cover": cover,
            "l": build_node(left_id),
            "r": build_node(right_id),
        }
        if node_id < len(base_weights):
            node["weight"] = float(f"{float(base_weights[node_id]):.7g}")
        if node_id < len(loss_changes):
            node["gain"] = float(f"{float(loss_changes[node_id]):.7g}")
        return node

    return {"tree_id": int(tree["id"]), "root": build_node(0)}


def eval_compact_model_single(model_dict: dict[str, Any], row_values: list[float]) -> float:
    """Evaluate exported public/models/model.json in pure Python (sanity check)."""
    total = float(model_dict["base_score"])
    for tree in model_dict["trees"]:
        node = tree["root"]
        while "leaf" not in node:
            val = row_values[node["f"]]
            if np.isnan(val):
                node = node["l"] if node["dl"] == 1 else node["r"]
            elif val < node["th"]:
                node = node["l"]
            else:
                node = node["r"]
        total += float(node["leaf"])
    return total


def run_smoke_test_b() -> tuple[xgb.XGBRegressor, pd.DataFrame, pd.Series, dict[str, Any], int]:
    """Smoke Test B: Time-based 80/20 XGBoost training + compact JSON export (< 1.5 MB)."""
    print("\n" + "=" * 72)
    print("SMOKE TEST B — XGBoost Baseline (time-based 80/20) & model.json export")
    print("=" * 72)

    df = generate_synthetic_80k_dataset(n_rows=80_000, seed=42)
    split_idx = int(len(df) * 0.8)  # Strict chronological split — NO random shuffle

    X_train = df.iloc[:split_idx][FEATURE_NAMES]
    y_train = df.iloc[:split_idx][TARGET_NAME]
    X_test = df.iloc[split_idx:][FEATURE_NAMES]
    y_test = df.iloc[split_idx:][TARGET_NAME]

    print(f"  Data source: {DATA_SOURCE_LABEL} (total={len(df)} rows, synthetic benchmark)")
    print(f"  Time-based split (no shuffle): train={len(X_train)} | test={len(X_test)}")

    t0 = time.perf_counter()
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    train_elapsed_s = time.perf_counter() - t0

    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    print(f"  XGBoost version: {xgb.__version__}")
    print(f"  Training time: {train_elapsed_s:.3f} s")
    print(f"  Test metrics: MAE={mae:.5f} mg/L | RMSE={rmse:.5f} mg/L | R2={r2:.5f}")

    # Extract full native JSON dump from booster (includes base_score & sum_hessian cover)
    booster = model.get_booster()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        booster.save_model(tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            native_model = json.load(f)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    learner = native_model["learner"]
    base_score = parse_base_score(learner["learner_model_param"]["base_score"])
    raw_trees = learner["gradient_booster"]["model"]["trees"]
    compact_trees = [convert_ubj_tree_to_compact(t) for t in raw_trees]

    export_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_family": "xgboost",
        "xgboost_version": xgb.__version__,
        "target": TARGET_NAME,
        "target_unit": "mg/L",
        "data_source": DATA_SOURCE_LABEL,
        "is_benchmark_or_simulator": True,
        "transparency_note": (
            "Synthetic 80,000-row WWTP benchmark generated solely for TASK-002 pipeline smoke test. "
            "NOT real Thai factory data."
        ),
        "trained_at_iso": datetime.now(timezone.utc).isoformat(),
        "split": {
            "strategy": "time_based_80_20_no_shuffle",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "base_score": float(f"{base_score:.8g}"),
        "learning_rate": 0.08,
        "features": FEATURE_NAMES,
        "n_trees": len(compact_trees),
        "metrics": {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "r2": round(r2, 6),
        },
        "trees": compact_trees,
    }

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, separators=(",", ":"))

    file_size_bytes = MODEL_OUT_PATH.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)
    print(f"  Exported: {MODEL_OUT_PATH.relative_to(REPO_ROOT)}")
    print(f"  File size: {file_size_bytes:,} bytes ({file_size_mb:.3f} MB) | limit < {MAX_MODEL_SIZE_BYTES:,} bytes")
    print(f"  base_score={export_payload['base_score']} | n_trees={export_payload['n_trees']} | features={len(FEATURE_NAMES)}")

    assert file_size_bytes < MAX_MODEL_SIZE_BYTES, (
        f"model.json exceeds size limit: {file_size_bytes} >= {MAX_MODEL_SIZE_BYTES}"
    )

    return model, X_test, y_test, export_payload, file_size_bytes


def run_smoke_test_c(
    model: xgb.XGBRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Smoke Test C: Export 5-row parity_test.json with exact TreeSHAP (pred_contribs=True)."""
    print("\n" + "=" * 72)
    print("SMOKE TEST C — Exact TreeSHAP Parity Test (5 rows -> parity_test.json)")
    print("=" * 72)

    # Pick 5 evenly spaced rows across the chronological test split
    indices = np.linspace(0, len(X_test) - 1, 5, dtype=int)
    X_sample = X_test.iloc[indices]
    y_sample = y_test.iloc[indices]

    booster = model.get_booster()
    dmat = xgb.DMatrix(X_sample.to_numpy(dtype=np.float32), feature_names=FEATURE_NAMES)
    expected_preds = booster.predict(dmat)
    contribs = booster.predict(dmat, pred_contribs=True)  # shape (5, n_features + 1)

    # Re-load model.json from disk to prove exported JSON matches XGBoost predictions
    with open(MODEL_OUT_PATH, "r", encoding="utf-8") as f:
        loaded_model = json.load(f)

    cases: list[dict[str, Any]] = []
    max_internal_err = 0.0
    max_json_eval_err = 0.0

    for idx_pos, test_row_idx in enumerate(indices):
        row_arr = X_sample.iloc[idx_pos].to_numpy(dtype=np.float32)
        row_vals = [float(v) for v in row_arr]
        pred = float(expected_preds[idx_pos])
        shap_vals = [float(v) for v in contribs[idx_pos, :-1]]
        bias = float(contribs[idx_pos, -1])

        shap_sum_plus_bias = sum(shap_vals) + bias
        internal_err = abs(shap_sum_plus_bias - pred)
        max_internal_err = max(max_internal_err, internal_err)

        json_eval_pred = eval_compact_model_single(loaded_model, row_vals)
        json_eval_err = abs(json_eval_pred - pred)
        max_json_eval_err = max(max_json_eval_err, json_eval_err)

        case = {
            "row_index": int(test_row_idx),
            "actual_target": float(y_sample.iloc[idx_pos]),
            "features": {name: val for name, val in zip(FEATURE_NAMES, row_vals)},
            "expected_prediction": pred,
            "expected_bias": bias,
            "expected_shap": {name: sv for name, sv in zip(FEATURE_NAMES, shap_vals)},
            "shap_sum_plus_bias": shap_sum_plus_bias,
            "internal_abs_error": internal_err,
            "json_eval_prediction": json_eval_pred,
            "json_eval_abs_error": json_eval_err,
        }
        cases.append(case)
        print(
            f"  Row {idx_pos + 1} (test[{int(test_row_idx):5d}]): pred={pred:.6f} | "
            f"bias={bias:.6f} | internal_err={internal_err:.2e} | json_eval_err={json_eval_err:.2e}"
        )

    parity_payload = {
        "schema_version": "1.0.0",
        "model_path": "public/models/model.json",
        "data_source": DATA_SOURCE_LABEL,
        "target": TARGET_NAME,
        "features": FEATURE_NAMES,
        "tolerance": PARITY_TOLERANCE,
        "max_internal_err": max_internal_err,
        "max_json_eval_err": max_json_eval_err,
        "cases": cases,
    }

    PARITY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PARITY_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(parity_payload, f, indent=2)

    print(f"  Exported: {PARITY_OUT_PATH.relative_to(REPO_ROOT)}")
    print(f"  max_internal_err:  {max_internal_err:.2e} (tolerance <= {PARITY_TOLERANCE:.0e})")
    print(f"  max_json_eval_err: {max_json_eval_err:.2e} (tolerance <= {PARITY_TOLERANCE:.0e})")

    assert max_internal_err <= PARITY_TOLERANCE, (
        f"SHAP reconstruction error exceeded tolerance: {max_internal_err} > {PARITY_TOLERANCE}"
    )
    assert max_json_eval_err <= PARITY_TOLERANCE, (
        f"Exported model.json eval error exceeded tolerance: {max_json_eval_err} > {PARITY_TOLERANCE}"
    )
    print("  -> Smoke Test C status: PASS")
    return parity_payload


def main() -> None:
    print("=" * 72)
    print("AquaTwin AI — TASK-002 Smoke Test Suite (A + B + C)")
    print("=" * 72)
    run_smoke_test_a()
    model, X_test, y_test, _, _ = run_smoke_test_b()
    run_smoke_test_c(model, X_test, y_test)
    print("\n" + "=" * 72)
    print("ALL SMOKE TESTS (A, B, C) PASSED")
    print("=" * 72)


if __name__ == "__main__":
    main()
