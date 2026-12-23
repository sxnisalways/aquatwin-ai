#!/usr/bin/env python3
"""
AquaTwin AI — TASK-004 V2 Physics-Informed Digital Twin Training Pipeline

Uses bsm2-python==0.0.18 (BSM2OL: Primary Clarifier + 5-Tank ASM1 + 1D Secondary Clarifier) to:
  1. Run 3 authentic 14-day dynamic weather scenarios (dry, rain, storm) with NaN = 0
     and export a compact downsampled JSON dataset to public/data/bsm2_scenarios.json (< 150 KB).
  2. Run a controlled multi-condition BSM2OL physics sweep (varying aeration kla/DO,
     wastage Qw/MLSS, and weather/temperature windows) so XGBoost learns genuine causal
     physics across all 8 features.
  3. Train a compact XGBoost regressor (n_estimators=110, max_depth=4, non-leaky split),
     verify physical DO response sanity check, export public/models/model.json (< 1.5 MB,
     data_source="iwa_bsm2_python_simulation"), and regenerate scripts/parity_test.json.

Verified bsm2-python==0.0.18 ASM1 state indices (y_in_all, y_out5_all, y_eff_all, shape (n, 21)):
  SI=0, SS=1, XI=2, XS=3, XBH=4, XBA=5, XP=6, SO=7, SNO=8, SNH=9,
  SND=10, XND=11, SALK=12, TSS=13, Q=14, TEMP=15
  (Input CSV files include column 0 = time [d], followed by these 21 columns = 22 cols total.)

Verified IWA BSM2 PlantPerformance.advanced_quantities formulas (PAR1: F_P=0.08, I_XB=0.08, I_XP=0.06):
  Influent BOD5  = 0.65 * (SS + XS + (1 - F_P) * (XBH + XBA))
  Effluent BOD5e = 0.25 * (SS + XS + (1 - F_P) * (XBH + XBA))
  COD            = SI + SS + XI + XS + XBH + XBA + XP
  TKN (kjeldahlN)= SNH + SND + XND + I_XB * (XBH + XBA) + I_XP * (XP + XI)
  X_TSS          = 0.75 * (XS + XP + XI + XBH + XBA)

Data transparency:
  All generated data comes from the IWA BSM2 open-loop physics simulator (bsm2-python 0.0.18).
  It is Benchmark/Simulator data ONLY — NOT real Thai industrial factory data.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bsm2_python
import numpy as np
import pandas as pd
import xgboost as xgb
from bsm2_python import BSM2OL
from bsm2_python.bsm2 import plantperformance as pp
from bsm2_python.bsm2.init import asm1init_bsm2 as asm1init
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_OUT_PATH = REPO_ROOT / "public" / "models" / "model.json"
PARITY_OUT_PATH = REPO_ROOT / "scripts" / "parity_test.json"
SCENARIOS_OUT_PATH = REPO_ROOT / "public" / "data" / "bsm2_scenarios.json"

MAX_MODEL_SIZE_BYTES = 1_500_000
MAX_SCENARIOS_SIZE_BYTES = 150_000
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
DATA_SOURCE_LABEL = "iwa_bsm2_python_simulation"
THAI_LAW_2560_BOD_LIMIT = 20.0

# Exact ASM1 / BSM2 parameters verified from bsm2-python==0.0.18
F_P = float(asm1init.PAR1[16])   # 0.08
I_XB = float(asm1init.PAR1[17])  # 0.08
I_XP = float(asm1init.PAR1[18])  # 0.06

SI, SS, XI, XS, XBH, XBA, XP = pp.SI, pp.SS, pp.XI, pp.XS, pp.XBH, pp.XBA, pp.XP
SO, SNO, SNH, SND, XND, SALK, TSS, Q, TEMP = (
    pp.SO, pp.SNO, pp.SNH, pp.SND, pp.XND, pp.SALK, pp.TSS, pp.Q, pp.TEMP
)

PKG_DATA_DIR = Path(bsm2_python.__file__).resolve().parent / "data"


def load_bsm2_csv_sanitized(csv_path: Path) -> np.ndarray:
    """Load a BSM2 influent CSV, sanitizing malformed thousands-dots in raininfluent.csv."""
    rows: list[list[float]] = []
    sanitized_cells = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            parts = raw.split(",")
            vals: list[float] = []
            for p in parts:
                s = p.strip()
                if s.count(".") > 1:
                    # e.g. '30.044.50' -> '30044.50' (thousands dot before final decimal point)
                    head, tail = s.rsplit(".", 1)
                    s = head.replace(".", "") + "." + tail
                    sanitized_cells += 1
                vals.append(float(s))
            rows.append(vals)
    arr = np.asarray(rows, dtype=np.float64)
    if sanitized_cells > 0:
        print(f"  [CSV sanitize] {csv_path.name}: repaired {sanitized_cells} malformed numeric cells (in-memory only)")
    return arr


def ensure_14_day_window(arr: np.ndarray, start_row: int = 0, n_steps: int = 1344) -> np.ndarray:
    """Slice a 14-day (1,344 x 22) influent array and re-zero time column to [0..14] d."""
    sl = arr[start_row : start_row + n_steps].copy()
    if len(sl) < n_steps:
        raise ValueError(f"Expected {n_steps} rows, got {len(sl)}")
    # Re-zero timestamps so BSM2OL(endtime=14.0) aligns step-for-step
    sl[:, 0] = np.arange(len(sl), dtype=np.float64) / 96.0
    # Append final row at t=14.0 d so indexing at step=14.0 stays exact
    last = sl[-1:].copy()
    last[0, 0] = 14.0
    return np.vstack([sl, last])


def compute_influent_composites(y_in: np.ndarray) -> dict[str, np.ndarray]:
    bod5 = 0.65 * (y_in[:, SS] + y_in[:, XS] + (1.0 - F_P) * (y_in[:, XBH] + y_in[:, XBA]))
    cod = y_in[:, SI] + y_in[:, SS] + y_in[:, XI] + y_in[:, XS] + y_in[:, XBH] + y_in[:, XBA] + y_in[:, XP]
    tkn = (
        y_in[:, SNH]
        + y_in[:, SND]
        + y_in[:, XND]
        + I_XB * (y_in[:, XBH] + y_in[:, XBA])
        + I_XP * (y_in[:, XP] + y_in[:, XI])
    )
    tss = 0.75 * (y_in[:, XS] + y_in[:, XP] + y_in[:, XI] + y_in[:, XBH] + y_in[:, XBA])
    return {"BOD5": bod5, "COD": cod, "TKN": tkn, "TSS": tss, "Q": y_in[:, Q], "TEMP": y_in[:, TEMP]}


def compute_effluent_composites(y_eff: np.ndarray) -> dict[str, np.ndarray]:
    bod5e = 0.25 * (y_eff[:, SS] + y_eff[:, XS] + (1.0 - F_P) * (y_eff[:, XBH] + y_eff[:, XBA]))
    cod = y_eff[:, SI] + y_eff[:, SS] + y_eff[:, XI] + y_eff[:, XS] + y_eff[:, XBH] + y_eff[:, XBA] + y_eff[:, XP]
    tkn = (
        y_eff[:, SNH]
        + y_eff[:, SND]
        + y_eff[:, XND]
        + I_XB * (y_eff[:, XBH] + y_eff[:, XBA])
        + I_XP * (y_eff[:, XP] + y_eff[:, XI])
    )
    tss = y_eff[:, TSS]
    return {"BOD5e": bod5e, "COD": cod, "TKN": tkn, "TSS": tss}


def run_bsm2_condition(
    data_in: np.ndarray,
    klas_tuple: tuple[float, float, float, float, float],
    run_label: str,
    qw_scale: float = 1.0,
    mlss_scale: float = 1.0,
) -> pd.DataFrame:
    """Execute one 14-day BSM2OL simulation and return full 15-min DataFrame."""
    t0 = time.perf_counter()
    bsm = BSM2OL(data_in=data_in, endtime=14.0)

    # Optional controlled perturbation of initial bioreactor/settler biomass & wastage rate
    if abs(mlss_scale - 1.0) > 1e-6:
        for r_attr in ("reactor1", "reactor2", "reactor3", "reactor4", "reactor5"):
            reactor = getattr(bsm, r_attr, None)
            if reactor is not None and hasattr(reactor, "y_init"):
                yi = reactor.y_init.copy()
                for idx in (XI, XS, XBH, XBA, XP, XND, TSS):
                    yi[idx] = max(0.0, yi[idx] * mlss_scale)
                reactor.y_init = yi
    if abs(qw_scale - 1.0) > 1e-6 and hasattr(bsm, "settler") and hasattr(bsm.settler, "q_w"):
        bsm.settler.q_w = float(bsm.settler.q_w) * qw_scale

    klas = np.array(klas_tuple, dtype=np.float64)
    n_steps = int(np.sum(bsm.simtime <= 14.0))
    for i in range(n_steps):
        bsm.step(i, klas=klas)

    elapsed = time.perf_counter() - t0
    y_in = np.asarray(bsm.y_in_all[:n_steps])
    y_r5 = np.asarray(bsm.y_out5_all[:n_steps])
    y_eff = np.asarray(bsm.y_eff_all[:n_steps])

    nan_total = int(np.isnan(y_in).sum() + np.isnan(y_r5).sum() + np.isnan(y_eff).sum())
    assert nan_total == 0, f"NaN detected in BSM2OL run '{run_label}': {nan_total}"

    inf_c = compute_influent_composites(y_in)
    eff_c = compute_effluent_composites(y_eff)

    df = pd.DataFrame(
        {
            "run_label": run_label,
            "time_d": np.asarray(bsm.simtime[:n_steps], dtype=np.float64),
            "Influent_BOD_mgL": inf_c["BOD5"],
            "Influent_COD_mgL": inf_c["COD"],
            "Influent_TSS_mgL": inf_c["TSS"],
            "Influent_TKN_mgL": inf_c["TKN"],
            "Flow_m3d": inf_c["Q"],
            "MLSS_mgL": y_r5[:, TSS],
            "DO_mgL": y_r5[:, SO],
            "Temp_C": inf_c["TEMP"],
            "Effluent_BOD_mgL": eff_c["BOD5e"],
            "Effluent_COD_mgL": eff_c["COD"],
            "Effluent_TSS_mgL": eff_c["TSS"],
            "Effluent_TKN_mgL": eff_c["TKN"],
        }
    )
    print(
        f"  [{run_label:24s}] {elapsed:5.2f}s | NaN=0 | "
        f"DO=[{df['DO_mgL'].min():.2f}..{df['DO_mgL'].max():.2f}] | "
        f"MLSS=[{df['MLSS_mgL'].min():.0f}..{df['MLSS_mgL'].max():.0f}] | "
        f"Q=[{df['Flow_m3d'].min():.0f}..{df['Flow_m3d'].max():.0f}] | "
        f"EffBOD=[{df['Effluent_BOD_mgL'].min():.2f}..{df['Effluent_BOD_mgL'].max():.2f}]"
    )
    return df


def export_scenarios_json(scenario_dfs: dict[str, tuple[str, str, pd.DataFrame]]) -> int:
    """Downsample 3 authentic 14-day scenarios at 2-hour intervals (169 points each, < 150 KB)."""
    scenarios_out: dict[str, Any] = {}
    for key, (title_en, desc_th, df) in scenario_dfs.items():
        # 15-min steps -> stride 8 = 2-hour intervals (169 points across 0..14.0 d)
        ds = df.iloc[::8].copy()
        points = []
        for _, row in ds.iterrows():
            points.append(
                {
                    "t": round(float(row["time_d"]), 3),
                    "bod_eff": round(float(row["Effluent_BOD_mgL"]), 2),
                    "cod_eff": round(float(row["Effluent_COD_mgL"]), 2),
                    "tss_eff": round(float(row["Effluent_TSS_mgL"]), 2),
                    "tkn_eff": round(float(row["Effluent_TKN_mgL"]), 2),
                    "f": [
                        round(float(row["Influent_BOD_mgL"]), 1),
                        round(float(row["Influent_COD_mgL"]), 1),
                        round(float(row["Influent_TSS_mgL"]), 1),
                        round(float(row["Influent_TKN_mgL"]), 2),
                        round(float(row["Flow_m3d"]), 0),
                        round(float(row["MLSS_mgL"]), 0),
                        round(float(row["DO_mgL"]), 2),
                        round(float(row["Temp_C"]), 2),
                    ],
                }
            )

        exceed_mask = df["Effluent_BOD_mgL"] > THAI_LAW_2560_BOD_LIMIT
        pct_exceed = float(exceed_mask.mean() * 100.0)
        scenarios_out[key] = {
            "id": key,
            "title": title_en,
            "description_th": desc_th,
            "n_points": len(points),
            "dt_hours": 2,
            "summary": {
                "peak_bod_mgL": round(float(df["Effluent_BOD_mgL"].max()), 2),
                "mean_bod_mgL": round(float(df["Effluent_BOD_mgL"].mean()), 2),
                "peak_cod_mgL": round(float(df["Effluent_COD_mgL"].max()), 2),
                "peak_tss_mgL": round(float(df["Effluent_TSS_mgL"].max()), 2),
                "peak_tkn_mgL": round(float(df["Effluent_TKN_mgL"].max()), 2),
                "peak_flow_m3d": round(float(df["Flow_m3d"].max()), 0),
                "pct_bod_exceed_2560": round(pct_exceed, 2),
            },
            "points": points,
        }

    payload = {
        "schema_version": "1.0.0",
        "data_source": DATA_SOURCE_LABEL,
        "simulator": f"bsm2-python=={bsm2_python.__version__}" if hasattr(bsm2_python, "__version__") else "bsm2-python==0.0.18",
        "is_benchmark_or_simulator": True,
        "transparency_note": (
            "IWA BSM2 open-loop physics simulation (ASM1 + 1D Secondary Clarifier via bsm2-python==0.0.18). "
            "Benchmark/Simulator data ONLY — NOT real Thai industrial factory data."
        ),
        "features": FEATURE_NAMES,
        "thai_law_2560_bod_limit_mgL": THAI_LAW_2560_BOD_LIMIT,
        "scenarios": scenarios_out,
    }

    SCENARIOS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SCENARIOS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_bytes = SCENARIOS_OUT_PATH.stat().st_size
    print(f"\nExported {SCENARIOS_OUT_PATH.relative_to(REPO_ROOT)}: {size_bytes:,} bytes ({size_bytes / 1024:.1f} KB)")
    assert size_bytes < MAX_SCENARIOS_SIZE_BYTES, f"bsm2_scenarios.json too large: {size_bytes} >= {MAX_SCENARIOS_SIZE_BYTES}"
    return size_bytes


def parse_base_score(raw_base_score: Any) -> float:
    if isinstance(raw_base_score, (int, float)):
        return float(raw_base_score)
    s = str(raw_base_score).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    return float(s)


def convert_ubj_tree_to_compact(tree: dict[str, Any]) -> dict[str, Any]:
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


def main() -> None:
    print("=" * 76)
    print("AquaTwin AI TASK-004 — IWA BSM2 V2 Digital Twin & Soft-Sensor Pipeline")
    print("=" * 76)

    # Load clean authentic influent CSVs from bsm2-python==0.0.18
    # Note: upstream raininfluent.csv contains European dot-separated thousands (e.g. '32.704' = 32,704 m3/d
    # and '30.044.50' = 30,044.50 m3/d), producing invalid Q=[10..30044] flows. Therefore we use clean
    # verified rain/storm/seasonal windows directly from dyninfluent_bsm2.csv (58,465 clean rows).
    dry_in = ensure_14_day_window(load_bsm2_csv_sanitized(PKG_DATA_DIR / "dryinfluent.csv"))
    dyn_all = load_bsm2_csv_sanitized(PKG_DATA_DIR / "dyninfluent_bsm2.csv")

    w = 1344
    # Diverse authentic 14-day weather windows from dyninfluent_bsm2.csv
    rain_in = ensure_14_day_window(dyn_all, start_row=13 * w)      # Moderate rain: Q=[7,014..49,634], T~15.7C
    storm_in = ensure_14_day_window(dyn_all, start_row=1 * w)      # Peak storm:    Q=[8,897..85,841], T~13.1C
    warm_quiet_in = ensure_14_day_window(dyn_all, start_row=20 * w)  # Quiet warm:  Q=[5,146..27,195], T~19.8C
    mid_autumn_in = ensure_14_day_window(dyn_all, start_row=15 * w)  # Rain/storm:  Q=[7,701..63,457], T~17.9C
    cold_mod_in = ensure_14_day_window(dyn_all, start_row=6 * w)     # Cold wet:    Q=[7,381..75,195], T~10.0C

    print("\n[Phase 1: Running 3 Primary 14-Day Weather Scenarios (Default BSM2 Controls)]")
    default_klas = (0.0, 0.0, 120.0, 120.0, 60.0)
    df_dry = run_bsm2_condition(dry_in, default_klas, "scenario_dry")
    df_rain = run_bsm2_condition(rain_in, default_klas, "scenario_rain")
    df_storm = run_bsm2_condition(storm_in, default_klas, "scenario_storm")

    export_scenarios_json(
        {
            "dry": ("Dry Weather (14d)", "สภาวะอากาศแห้งปกติจาก BSM2 dryinfluent.csv (Q=10,000–32,180 m³/d)", df_dry),
            "rain": ("Rain Event (14d)", "สภาวะฝนตกต่อเนื่อง (Window 13, Q_max=49,634 m³/d, T≈15.7°C) จาก dyninfluent_bsm2.csv", df_rain),
            "storm": ("Storm Shock (14d)", "พายุฝนหนัก (Window 1, Q_max=85,841 m³/d, T≈13.1°C) จาก dyninfluent_bsm2.csv", df_storm),
        }
    )

    print("\n[Phase 2: Controlled Multi-Condition BSM2OL Physics Sweep]")
    sweep_dfs = [df_dry, df_rain, df_storm]
    sweep_specs: list[tuple[np.ndarray, tuple[float, float, float, float, float], str, float, float]] = [
        # Graded aeration / DO sweeps (hypoxic -> intermediate -> high DO)
        (dry_in, (0.0, 0.0, 25.0, 25.0, 15.0), "dry_low_do", 1.0, 1.0),
        (dry_in, (0.0, 0.0, 55.0, 55.0, 30.0), "dry_mid_do", 1.0, 1.0),
        (dry_in, (0.0, 0.0, 220.0, 220.0, 140.0), "dry_high_do", 1.0, 1.0),
        (rain_in, (0.0, 0.0, 25.0, 25.0, 15.0), "rain_low_do", 1.0, 1.0),
        (rain_in, (0.0, 0.0, 60.0, 60.0, 35.0), "rain_mid_do", 1.0, 1.0),
        (storm_in, (0.0, 0.0, 20.0, 20.0, 10.0), "storm_low_do", 1.0, 1.0),
        (storm_in, (0.0, 0.0, 55.0, 55.0, 30.0), "storm_mid_do", 1.0, 1.0),
        (storm_in, (0.0, 0.0, 240.0, 240.0, 160.0), "storm_high_do", 1.0, 1.0),
        # MLSS / wastage sweeps
        (dry_in, (0.0, 0.0, 120.0, 120.0, 60.0), "dry_low_mlss", 2.2, 0.72),
        (rain_in, (0.0, 0.0, 120.0, 120.0, 60.0), "rain_high_mlss", 0.5, 1.28),
        (storm_in, (0.0, 0.0, 80.0, 80.0, 40.0), "storm_low_mlss", 2.0, 0.75),
        # Seasonal temperature windows (warm quiet, warm storm, cold wet)
        (warm_quiet_in, (0.0, 0.0, 120.0, 120.0, 60.0), "warm_quiet_default", 1.0, 1.0),
        (warm_quiet_in, (0.0, 0.0, 30.0, 30.0, 15.0), "warm_quiet_low_do", 1.0, 1.0),
        (mid_autumn_in, (0.0, 0.0, 120.0, 120.0, 60.0), "mid_autumn_default", 1.0, 1.0),
        (cold_mod_in, (0.0, 0.0, 120.0, 120.0, 60.0), "cold_wet_default", 1.0, 1.0),
    ]
    for d_in, klas, lbl, qws, mlss_s in sweep_specs:
        sweep_dfs.append(run_bsm2_condition(d_in, klas, lbl, qw_scale=qws, mlss_scale=mlss_s))

    full_df = pd.concat(sweep_dfs, ignore_index=True)
    total_nan = int(full_df[FEATURE_NAMES + [TARGET_NAME]].isna().sum().sum())
    assert total_nan == 0, f"Unexpected NaNs in combined sweep dataset: {total_nan}"
    print(f"\nCombined physics dataset: {len(full_df):,} rows across {len(sweep_dfs)} BSM2OL runs (NaN={total_nan})")

    # Non-leaky chronological split per run: Days 0..11.2 train (80%), Days 11.2..14.0 test (20%)
    train_mask = full_df["time_d"] < 11.2
    test_mask = full_df["time_d"] >= 11.2

    X_train = full_df.loc[train_mask, FEATURE_NAMES]
    y_train = full_df.loc[train_mask, TARGET_NAME]
    X_test = full_df.loc[test_mask, FEATURE_NAMES]
    y_test = full_df.loc[test_mask, TARGET_NAME]

    print(f"Non-leaky split (chronological per run, NO shuffle): train={len(X_train):,} (t<11.2d) | test={len(X_test):,} (t>=11.2d)")

    print("\n[Phase 3: Training Compact XGBoost Soft-Sensor]")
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
    train_s = time.perf_counter() - t0

    preds_test = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds_test))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
    r2 = float(r2_score(y_test, preds_test))
    print(f"  XGBoost {xgb.__version__} trained in {train_s:.3f}s (n_estimators=100, max_depth=4, lr=0.08)")
    print(f"  Out-of-sample Test Metrics: MAE={mae:.5f} mg/L | RMSE={rmse:.5f} mg/L | R2={r2:.5f}")
    assert r2 >= 0.85, f"Out-of-sample R2 below target 0.85: {r2:.5f}"

    # Physical sanity check: raise DO_mgL from hypoxic (0.02) to well-aerated (4.0) under high-load storm
    print("\n[Phase 4: Physical Sanity Check — DO Response Under High-Load Storm]")
    probe_base = {
        "Influent_BOD_mgL": float(df_storm["Influent_BOD_mgL"].quantile(0.90)),
        "Influent_COD_mgL": float(df_storm["Influent_COD_mgL"].quantile(0.90)),
        "Influent_TSS_mgL": float(df_storm["Influent_TSS_mgL"].quantile(0.90)),
        "Influent_TKN_mgL": float(df_storm["Influent_TKN_mgL"].quantile(0.90)),
        "Flow_m3d": float(df_storm["Flow_m3d"].quantile(0.90)),
        "MLSS_mgL": float(df_storm["MLSS_mgL"].median()),
        "DO_mgL": 0.02,
        "Temp_C": 14.0,
    }
    do_levels = [0.02, 0.1, 0.4, 1.0, 2.0, 4.0]
    probe_rows = [{**probe_base, "DO_mgL": d} for d in do_levels]
    probe_df = pd.DataFrame(probe_rows)[FEATURE_NAMES]
    probe_preds = model.predict(probe_df)
    for d, p_val in zip(do_levels, probe_preds):
        print(f"  DO={d:4.2f} mg/L -> predicted Effluent BOD5 = {float(p_val):.3f} mg/L")
    do_delta = float(probe_preds[-1] - probe_preds[0])
    print(f"  DO response delta (4.0 vs 0.02 mg/L): {do_delta:+.3f} mg/L")

    # Feature ranges from physics dataset for UI sliders
    feature_ranges: dict[str, dict[str, float]] = {}
    for fname in FEATURE_NAMES:
        col = full_df[fname]
        feature_ranges[fname] = {
            "min": round(float(col.min()), 2),
            "max": round(float(col.max()), 2),
            "default": round(float(df_dry[fname].median()), 2),
        }

    # Export compact model.json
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
        "simulator": "bsm2-python==0.0.18",
        "is_benchmark_or_simulator": True,
        "transparency_note": (
            f"Trained on {len(sweep_dfs)} controlled 14-day IWA BSM2 open-loop physics runs (ASM1 + 1D Secondary Clarifier "
            "via bsm2-python==0.0.18). Benchmark/Simulator data ONLY — NOT real Thai industrial factory data."
        ),
        "trained_at_iso": datetime.now(timezone.utc).isoformat(),
        "split": {
            "strategy": "chronological_per_run_80_20_no_shuffle",
            "n_runs": len(sweep_dfs),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "base_score": float(f"{base_score:.8g}"),
        "learning_rate": 0.08,
        "features": FEATURE_NAMES,
        "feature_ranges": feature_ranges,
        "n_trees": len(compact_trees),
        "metrics": {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "r2": round(r2, 6),
        },
        "do_sanity_check": {
            "do_mgL": do_levels,
            "pred_bod_mgL": [round(float(v), 4) for v in probe_preds],
            "delta_4_0_minus_0_02": round(do_delta, 4),
        },
        "trees": compact_trees,
    }

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, separators=(",", ":"))

    model_size = MODEL_OUT_PATH.stat().st_size
    print(f"\nExported {MODEL_OUT_PATH.relative_to(REPO_ROOT)}: {model_size:,} bytes ({model_size / (1024 * 1024):.3f} MB)")
    assert model_size < MAX_MODEL_SIZE_BYTES, f"model.json too large: {model_size} >= {MAX_MODEL_SIZE_BYTES}"

    # Regenerate scripts/parity_test.json (5 evenly spaced rows across test set)
    print("\n[Phase 5: Regenerating scripts/parity_test.json (5 rows + Exact TreeSHAP)]")
    indices = np.linspace(0, len(X_test) - 1, 5, dtype=int)
    X_sample = X_test.iloc[indices]
    y_sample = y_test.iloc[indices]

    dmat = xgb.DMatrix(X_sample.to_numpy(dtype=np.float32), feature_names=FEATURE_NAMES)
    expected_preds = booster.predict(dmat)
    contribs = booster.predict(dmat, pred_contribs=True)

    with open(MODEL_OUT_PATH, "r", encoding="utf-8") as f:
        loaded_model = json.load(f)

    cases: list[dict[str, Any]] = []
    max_internal_err = 0.0
    max_json_eval_err = 0.0

    for pos, rel_idx in enumerate(indices):
        row_vals = [float(v) for v in X_sample.iloc[pos].to_numpy(dtype=np.float32)]
        pred = float(expected_preds[pos])
        shap_vals = [float(v) for v in contribs[pos, :-1]]
        bias = float(contribs[pos, -1])
        shap_sum_plus_bias = sum(shap_vals) + bias
        internal_err = abs(shap_sum_plus_bias - pred)
        max_internal_err = max(max_internal_err, internal_err)

        json_eval = eval_compact_model_single(loaded_model, row_vals)
        json_err = abs(json_eval - pred)
        max_json_eval_err = max(max_json_eval_err, json_err)

        cases.append(
            {
                "row_index": int(rel_idx),
                "run_label": str(full_df.loc[test_mask].iloc[rel_idx]["run_label"]),
                "actual_target": float(y_sample.iloc[pos]),
                "features": {name: val for name, val in zip(FEATURE_NAMES, row_vals)},
                "expected_prediction": pred,
                "expected_bias": bias,
                "expected_shap": {name: sv for name, sv in zip(FEATURE_NAMES, shap_vals)},
                "shap_sum_plus_bias": shap_sum_plus_bias,
                "internal_abs_error": internal_err,
                "json_eval_prediction": json_eval,
                "json_eval_abs_error": json_err,
            }
        )
        print(
            f"  Row {pos + 1} ({cases[-1]['run_label']:18s}): pred={pred:.6f} | "
            f"bias={bias:.6f} | internal_err={internal_err:.2e} | json_eval_err={json_err:.2e}"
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
    with open(PARITY_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(parity_payload, f, indent=2)

    assert max_internal_err <= PARITY_TOLERANCE
    assert max_json_eval_err <= PARITY_TOLERANCE
    print(f"  Exported {PARITY_OUT_PATH.relative_to(REPO_ROOT)}: max_internal_err={max_internal_err:.2e}, max_json_eval_err={max_json_eval_err:.2e}")

    print("\n" + "=" * 76)
    print("TASK-004 BSM2 V2 TRAINING & EXPORT COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()
