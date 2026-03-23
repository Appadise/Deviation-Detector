from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import APP_VERSION, DEFAULT_RANDOM_STATE, MAX_CATEGORY_CARDINALITY, TOP_ANOMALIES_PREVIEW
from .data_contract import canonicalize_columns, ensure_core_columns, validate_required_columns

NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "seq_index",
    "time_since_prev_event_minutes",
    "time_to_next_event_minutes",
    "entity_event_count",
    "entity_unique_locations",
    "entity_unique_events",
    "entity_total_duration_minutes",
    "parcel_event_count",
    "parcel_unique_products",
    "parcel_unique_entities",
    "order_unique_products",
    "order_unique_parcels",
    "quantity",
    "expected_quantity",
    "quantity_gap",
    "abs_quantity_gap",
    "quantity_ratio",
    "weight",
    "expected_weight",
    "weight_gap",
    "abs_weight_gap",
    "weight_ratio",
    "order_value",
    "scan_confidence",
    "has_parcel_link",
    "is_item",
    "is_parcel",
    "event_type_frequency",
    "transition_frequency",
    "trigram_frequency",
    "location_frequency",
    "carrier_frequency",
    "route_frequency",
    "operator_frequency",
    "warehouse_frequency",
    "customer_segment_frequency",
    "parcel_density",
    "sku_frequency",
    "event_position_deviation",
    "transition_conditional_frequency",
    "case_event_density",
    "event_route_frequency",
    "event_location_frequency",
    "event_carrier_frequency",
    "route_location_frequency",
    "route_carrier_frequency",
    "case_sequence_frequency",
    "route_case_sequence_frequency",
    "case_repeat_risk",
    "sequence_depth",
    "signal_agreement",
]

CATEGORICAL_FEATURES = [
    "entity_type_capped",
    "event_type_capped",
    "location_capped",
    "carrier_capped",
    "route_code_capped",
    "operator_id_capped",
    "warehouse_id_capped",
    "prev_event_type_capped",
    "next_event_type_capped",
    "path_transition_capped",
    "customer_segment_capped",
    "sku_capped",
]

CATEGORY_COLUMNS = [
    "entity_type",
    "event_type",
    "location",
    "carrier",
    "route_code",
    "operator_id",
    "warehouse_id",
    "prev_event_type",
    "next_event_type",
    "path_transition",
    "customer_segment",
    "sku",
]

FREQUENCY_SOURCE_COLUMNS = [
    "event_type",
    "path_transition",
    "path_trigram",
    "location",
    "carrier",
    "route_code",
    "operator_id",
    "warehouse_id",
    "customer_segment",
    "sku",
]

DISPLAY_LABELS = {
    "case_id": "Case ID",
    "entity_id": "Entity ID",
    "entity_type": "Entity type",
    "product_id": "Product ID",
    "sku": "SKU",
    "parcel_id": "Parcel ID",
    "order_id": "Order ID",
    "event_type": "Event",
    "timestamp": "Timestamp",
    "location": "Location",
    "carrier": "Carrier",
    "route_code": "Route",
    "operator_id": "Actor",
    "warehouse_id": "Warehouse",
    "customer_segment": "Segment",
    "quantity": "Quantity",
    "expected_quantity": "Expected quantity",
    "weight": "Weight",
    "expected_weight": "Expected weight",
    "order_value": "Value",
    "scan_confidence": "Scan confidence",
    "previous_event_type": "Previous event",
    "next_event_type": "Next event",
    "label": "Label",
}

DISPLAY_CANDIDATES = [
    "case_id",
    "entity_id",
    "entity_type",
    "product_id",
    "sku",
    "parcel_id",
    "order_id",
    "event_type",
    "timestamp",
    "location",
    "carrier",
    "route_code",
    "operator_id",
    "warehouse_id",
    "customer_segment",
    "quantity",
    "expected_quantity",
    "weight",
    "expected_weight",
    "order_value",
    "scan_confidence",
    "label",
]

UNKNOWN_TOKENS = {
    "",
    "unknown",
    "none",
    "nan",
    "nat",
    "null",
    "missing_entity",
    "no_parcel",
    "start",
    "end",
}

EXPLICIT_POSITIVE_LABELS = {
    "1",
    "true",
    "fraud",
    "anomaly",
    "suspicious",
    "yes",
    "positive",
    "high_risk",
    "delay",
    "chargeback",
    "sequence_violation",
    "amount_shift",
    "resource_shift",
    "duplicate_activity",
    "step_loss",
    "manual_review",
    "risk",
    "deviation",
    "outlier",
    "incident",
    "issue",
    "error",
    "abnormal",
    "failed",
    "exception",
    "suspicion",
}

EXPLICIT_NEGATIVE_LABELS = {
    "0",
    "false",
    "normal",
    "legitimate",
    "clean",
    "no",
    "negative",
    "low_risk",
    "ok",
    "good",
    "healthy",
    "baseline",
    "expected",
    "approved",
}

CONFIDENCE_ORDER = {"low": 1, "medium": 2, "high": 3, "very_high": 4}


def log_json(title: str, payload: Any) -> None:
    try:
        print(f"[FlowGuard][ML] {title}: {json.dumps(payload, default=str)}")
    except Exception:
        print(f"[FlowGuard][ML] {title}: {str(payload)}")


def frame_profile(name: str, frame: pd.DataFrame, max_rows: int = 5) -> None:
    print(f"[FlowGuard][ML] {name} shape={frame.shape}")
    print(f"[FlowGuard][ML] {name} columns={list(frame.columns)}")
    null_counts = {column: int(value) for column, value in frame.isna().sum().to_dict().items() if int(value) > 0}
    log_json(f"{name} null_counts", null_counts)
    preview = frame.head(max_rows).replace({np.nan: None})
    try:
        log_json(f"{name} preview", preview.to_dict(orient="records"))
    except Exception as exc:
        print(f"[FlowGuard][ML] {name} preview serialization failed={str(exc)}")


def clean_string_series(series: pd.Series, default: str = "unknown") -> pd.Series:
    cleaned = series.fillna(default).astype(str).str.strip()
    cleaned = cleaned.replace({"": default, "nan": default, "None": default, "none": default, "NaT": default, "null": default})
    return cleaned


def clean_numeric_series(series: pd.Series, default: float = 0.0) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.fillna(default).astype(float)


def safe_ratio(numerator: pd.Series, denominator: pd.Series, default: float = 1.0) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    ratio = numerator / denominator
    return ratio.replace([np.inf, -np.inf], np.nan).fillna(default).astype(float)


def min_max_scale(values: np.ndarray, minimum: float, maximum: float) -> np.ndarray:
    if maximum - minimum <= 1e-9:
        print("[FlowGuard][ML] min_max_scale detected near-zero range")
        return np.zeros_like(values, dtype=float)
    return np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0).astype(float)


def normalize_high(values: np.ndarray, p90: float, p99: float) -> np.ndarray:
    return np.clip((values - p90) / max(p99 - p90, 1e-6), 0.0, 1.0)


def rarity(values: np.ndarray, p50: float) -> np.ndarray:
    return 1.0 - np.clip(values / max(p50, 1e-6), 0.0, 1.0)


def is_known_string(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    return text not in UNKNOWN_TOKENS


def non_default_string_mask(series: pd.Series) -> pd.Series:
    cleaned = clean_string_series(series, "unknown").str.lower()
    return ~cleaned.isin(UNKNOWN_TOKENS)


def serialize_records(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    preview = frame.head(limit).copy()
    for column in preview.columns:
        if pd.api.types.is_datetime64_any_dtype(preview[column]):
            preview[column] = preview[column].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    preview = preview.replace({np.nan: None})
    records: list[dict[str, Any]] = []
    for item in preview.to_dict(orient="records"):
        normalized: dict[str, Any] = {}
        for key, value in item.items():
            if isinstance(value, np.floating):
                normalized[key] = float(value)
            elif isinstance(value, np.integer):
                normalized[key] = int(value)
            else:
                normalized[key] = value
        records.append(normalized)
    return records


def infer_label_profile(series: pd.Series) -> dict[str, Any]:
    normalized = clean_string_series(series, "").str.lower()
    normalized = normalized[~normalized.isin(["", "unknown"])]
    if normalized.empty:
        return {
            "has_labels": False,
            "binary_supported": False,
            "raw_label_distribution": {},
            "negative_label_values": [],
            "positive_label_values": [],
            "unmapped_label_values": [],
        }

    value_counts = normalized.value_counts().to_dict()
    negative_values = sorted([value for value in value_counts.keys() if value in EXPLICIT_NEGATIVE_LABELS])
    positive_values = sorted([value for value in value_counts.keys() if value in EXPLICIT_POSITIVE_LABELS or value not in EXPLICIT_NEGATIVE_LABELS])

    binary_supported = len(negative_values) > 0 and len(positive_values) > 0

    return {
        "has_labels": True,
        "binary_supported": binary_supported,
        "raw_label_distribution": {str(key): int(value) for key, value in value_counts.items()},
        "negative_label_values": negative_values,
        "positive_label_values": positive_values,
        "unmapped_label_values": [],
    }


def parse_labels(series: pd.Series) -> pd.Series:
    normalized = clean_string_series(series, "").str.lower()
    labels = pd.Series(np.nan, index=series.index, dtype=float)

    labels.loc[normalized.isin(EXPLICIT_NEGATIVE_LABELS)] = 0.0
    labels.loc[normalized.isin(EXPLICIT_POSITIVE_LABELS)] = 1.0

    numeric_labels = pd.to_numeric(series, errors="coerce")
    labels = labels.where(labels.notna(), numeric_labels.where(numeric_labels.isin([0, 1])))

    unresolved_mask = labels.isna() & normalized.ne("") & normalized.ne("unknown")
    labels.loc[unresolved_mask] = 1.0

    return labels.where(labels.isin([0.0, 1.0]))


def derive_case_label(labels: pd.Series, case_ids: pd.Series) -> pd.Series:
    temp = pd.DataFrame({"label": labels, "case_id": case_ids})
    grouped = temp.groupby("case_id", dropna=False)["label"].agg(
        lambda values: 1.0 if (values == 1.0).any() else 0.0 if (values == 0.0).any() else np.nan
    )
    return case_ids.map(grouped)


def _fill_from_candidates(frame: pd.DataFrame, target: str, candidates: list[str]) -> None:
    if target not in frame.columns:
        frame[target] = ""
    target_series = clean_string_series(frame[target], "unknown")
    for candidate in candidates:
        if candidate in frame.columns:
            candidate_series = clean_string_series(frame[candidate], "unknown")
            target_series = pd.Series(np.where(target_series == "unknown", candidate_series, target_series), index=frame.index)
    frame[target] = target_series


def infer_available_dimensions(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = max(len(frame), 1)
    output: list[dict[str, Any]] = []
    for column in DISPLAY_CANDIDATES:
        if column not in frame.columns:
            continue

        if pd.api.types.is_numeric_dtype(frame[column]):
            non_default_count = int(pd.to_numeric(frame[column], errors="coerce").fillna(0).ne(0).sum())
        elif pd.api.types.is_datetime64_any_dtype(frame[column]):
            non_default_count = int(frame[column].notna().sum())
        else:
            non_default_count = int(non_default_string_mask(frame[column]).sum())

        coverage = float(non_default_count / rows)
        output.append(
            {
                "name": column,
                "label": DISPLAY_LABELS.get(column, column.replace("_", " ").title()),
                "coverage": coverage,
                "non_default_count": non_default_count,
                "available": bool(non_default_count > 0),
            }
        )
    return output


def infer_display_columns(available_dimensions: list[dict[str, Any]]) -> list[str]:
    always = ["timestamp", "event_type"]
    preferred = [
        "case_id",
        "entity_id",
        "entity_type",
        "product_id",
        "sku",
        "parcel_id",
        "order_id",
        "location",
        "carrier",
        "route_code",
        "operator_id",
        "warehouse_id",
        "customer_segment",
        "quantity",
        "expected_quantity",
        "weight",
        "expected_weight",
        "order_value",
        "scan_confidence",
        "label",
    ]
    available_names = {item["name"] for item in available_dimensions if item.get("available")}
    columns: list[str] = []
    for name in always + preferred:
        if name in available_names and name not in columns:
            columns.append(name)
    return columns


def prepare_canonical_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[FlowGuard][ML] prepare_canonical_frame started")
    canonical = ensure_core_columns(canonicalize_columns(frame.copy()))
    frame_profile("canonical_raw", canonical)

    missing = validate_required_columns(canonical)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if len(canonical) == 0:
        raise ValueError("The uploaded CSV is empty")

    if "case_id" not in canonical.columns:
        canonical["case_id"] = ""

    generic_fallbacks = {
        "case_id": ["case_id", "order_id", "parcel_id", "entity_id"],
        "entity_id": ["entity_id", "case_id", "product_id", "order_id", "parcel_id"],
        "product_id": ["product_id", "entity_id", "case_id"],
        "sku": ["sku", "product_id", "event_type"],
        "parcel_id": ["parcel_id", "case_id"],
        "order_id": ["order_id", "case_id"],
        "operator_id": ["operator_id", "resource", "user"],
        "location": ["location", "warehouse_id", "customer_segment"],
        "carrier": ["carrier"],
        "route_code": ["route_code", "customer_segment", "location"],
        "warehouse_id": ["warehouse_id", "location"],
        "customer_segment": ["customer_segment", "route_code", "location"],
    }

    for target, candidates in generic_fallbacks.items():
        _fill_from_candidates(canonical, target, candidates)

    text_columns = [
        "case_id",
        "entity_type",
        "entity_id",
        "product_id",
        "sku",
        "parcel_id",
        "order_id",
        "event_type",
        "location",
        "carrier",
        "route_code",
        "operator_id",
        "warehouse_id",
        "previous_event_type",
        "next_event_type",
        "customer_segment",
        "label",
    ]

    for column in text_columns:
        canonical[column] = clean_string_series(canonical[column], "unknown")

    canonical["entity_type"] = canonical["entity_type"].replace({"unknown": "item"})
    canonical["case_id"] = canonical["case_id"].replace({"unknown": ""})
    canonical["entity_id"] = canonical["entity_id"].replace({"unknown": ""})

    empty_case_mask = canonical["case_id"].eq("")
    canonical.loc[empty_case_mask, "case_id"] = canonical.loc[empty_case_mask, "entity_id"]

    empty_entity_mask = canonical["entity_id"].eq("")
    canonical.loc[empty_entity_mask, "entity_id"] = canonical.loc[empty_entity_mask, "case_id"]

    canonical["entity_id"] = canonical["entity_id"].replace({"": "missing_entity"})
    empty_case_mask = canonical["case_id"].eq("")
    canonical.loc[empty_case_mask, "case_id"] = canonical.loc[empty_case_mask, "entity_id"]

    canonical.loc[canonical["product_id"] == "unknown", "product_id"] = canonical.loc[canonical["product_id"] == "unknown", "entity_id"]
    canonical.loc[canonical["sku"] == "unknown", "sku"] = canonical.loc[canonical["sku"] == "unknown", "product_id"]
    canonical.loc[canonical["order_id"] == "unknown", "order_id"] = canonical.loc[canonical["order_id"] == "unknown", "case_id"]

    parcel_unknown = canonical["parcel_id"].eq("unknown")
    canonical.loc[parcel_unknown, "parcel_id"] = "no_parcel"

    canonical["quantity"] = clean_numeric_series(canonical["quantity"], 1.0)
    expected_quantity = pd.to_numeric(canonical["expected_quantity"], errors="coerce")
    canonical["expected_quantity"] = expected_quantity.fillna(canonical["quantity"]).astype(float)

    canonical["weight"] = clean_numeric_series(canonical["weight"], 0.0)
    expected_weight = pd.to_numeric(canonical["expected_weight"], errors="coerce")
    canonical["expected_weight"] = expected_weight.fillna(canonical["weight"]).astype(float)

    canonical["order_value"] = clean_numeric_series(canonical["order_value"], 0.0)
    canonical["scan_confidence"] = clean_numeric_series(canonical["scan_confidence"], 1.0).clip(0.0, 1.0)
    canonical["time_since_prev_event_minutes"] = pd.to_numeric(canonical["time_since_prev_event_minutes"], errors="coerce")
    canonical["time_to_next_event_minutes"] = pd.to_numeric(canonical["time_to_next_event_minutes"], errors="coerce")
    canonical["timestamp"] = pd.to_datetime(canonical["timestamp"], errors="coerce", utc=True)

    available_dimensions = infer_available_dimensions(canonical)
    display_columns = infer_display_columns(available_dimensions)
    label_profile = infer_label_profile(canonical["label"])

    quality = {
        "rows_received": int(len(canonical)),
        "duplicate_rows": int(canonical.duplicated().sum()),
        "invalid_timestamps": int(canonical["timestamp"].isna().sum()),
        "missing_parcel_links": int((canonical["parcel_id"] == "no_parcel").sum()),
        "unique_entities": int(canonical["entity_id"].nunique()),
        "unique_cases": int(canonical["case_id"].nunique()),
        "unique_parcels": int(canonical.loc[canonical["parcel_id"] != "no_parcel", "parcel_id"].nunique()),
        "unique_products": int(canonical["product_id"].nunique()),
        "unique_event_types": int(canonical["event_type"].nunique()),
        "rows_with_labels": int((canonical["label"] != "unknown").sum()),
        "rows_without_labels": int((canonical["label"] == "unknown").sum()),
        "available_dimensions": available_dimensions,
        "display_columns": display_columns,
        "label_profile": label_profile,
    }

    if canonical["timestamp"].notna().sum() == 0:
        raise ValueError("No valid timestamps were found in the CSV")

    valid_timestamps = canonical["timestamp"].dropna().sort_values()
    canonical["timestamp"] = canonical["timestamp"].fillna(valid_timestamps.iloc[len(valid_timestamps) // 2])

    quality["timestamp_min"] = canonical["timestamp"].min().strftime("%Y-%m-%dT%H:%M:%SZ")
    quality["timestamp_max"] = canonical["timestamp"].max().strftime("%Y-%m-%dT%H:%M:%SZ")

    log_json("data_quality", quality)
    return canonical, quality


def create_enriched_frame(canonical: pd.DataFrame) -> pd.DataFrame:
    print("[FlowGuard][ML] create_enriched_frame started")
    enriched = canonical.copy().reset_index(drop=True)
    enriched["row_id"] = np.arange(len(enriched))

    working_case_id = clean_string_series(enriched["case_id"], "")
    working_entity_id = clean_string_series(enriched["entity_id"], "missing_entity")
    working_case_id = working_case_id.replace({"unknown": ""})
    enriched["case_id"] = np.where(working_case_id.eq(""), working_entity_id, working_case_id)
    enriched["sequence_key"] = enriched["case_id"]

    enriched = enriched.sort_values(["sequence_key", "timestamp", "row_id"]).reset_index(drop=True)

    sequence_group = enriched.groupby("sequence_key", dropna=False, sort=False)
    prev_event = sequence_group["event_type"].shift(1).fillna("start")
    prev_prev_event = sequence_group["event_type"].shift(2).fillna("start")
    next_event = sequence_group["event_type"].shift(-1).fillna("end")

    provided_prev = clean_string_series(enriched["previous_event_type"], "unknown")
    provided_next = clean_string_series(enriched["next_event_type"], "unknown")
    enriched["prev_event_type"] = np.where(provided_prev != "unknown", provided_prev, prev_event)
    enriched["prev_prev_event_type"] = prev_prev_event
    enriched["next_event_type"] = np.where(provided_next != "unknown", provided_next, next_event)

    computed_prev_gap = (enriched["timestamp"] - sequence_group["timestamp"].shift(1)).dt.total_seconds() / 60.0
    computed_next_gap = (sequence_group["timestamp"].shift(-1) - enriched["timestamp"]).dt.total_seconds() / 60.0
    enriched["time_since_prev_event_minutes"] = enriched["time_since_prev_event_minutes"].fillna(computed_prev_gap).fillna(0.0).clip(lower=0.0)
    enriched["time_to_next_event_minutes"] = enriched["time_to_next_event_minutes"].fillna(computed_next_gap).fillna(0.0).clip(lower=0.0)

    enriched["seq_index"] = sequence_group.cumcount().astype(float) + 1.0
    enriched["entity_event_count"] = sequence_group["sequence_key"].transform("size").astype(float)
    enriched["entity_unique_locations"] = sequence_group["location"].transform("nunique").astype(float)
    enriched["entity_unique_events"] = sequence_group["event_type"].transform("nunique").astype(float)
    entity_duration = (sequence_group["timestamp"].transform("max") - sequence_group["timestamp"].transform("min")).dt.total_seconds() / 60.0
    enriched["entity_total_duration_minutes"] = entity_duration.fillna(0.0).clip(lower=0.0)

    parcel_group_key = np.where(enriched["parcel_id"] == "no_parcel", enriched["case_id"], enriched["parcel_id"])
    enriched["parcel_group_key"] = parcel_group_key
    parcel_group = enriched.groupby("parcel_group_key", dropna=False, sort=False)
    enriched["parcel_event_count"] = parcel_group["parcel_group_key"].transform("size").astype(float)
    enriched["parcel_unique_products"] = parcel_group["product_id"].transform("nunique").astype(float)
    enriched["parcel_unique_entities"] = parcel_group["entity_id"].transform("nunique").astype(float)

    order_group = enriched.groupby("order_id", dropna=False, sort=False)
    enriched["order_unique_products"] = order_group["product_id"].transform("nunique").astype(float)
    enriched["order_unique_parcels"] = order_group["parcel_group_key"].transform("nunique").astype(float)

    enriched["hour"] = enriched["timestamp"].dt.hour.astype(float)
    enriched["day_of_week"] = enriched["timestamp"].dt.dayofweek.astype(float)
    enriched["month"] = enriched["timestamp"].dt.month.astype(float)
    enriched["is_weekend"] = enriched["day_of_week"].isin([5.0, 6.0]).astype(float)
    enriched["has_parcel_link"] = (enriched["parcel_id"] != "no_parcel").astype(float)

    entity_type_clean = clean_string_series(enriched["entity_type"], "item").str.lower()
    enriched["is_item"] = entity_type_clean.eq("item").astype(float)
    enriched["is_parcel"] = entity_type_clean.eq("parcel").astype(float)

    enriched["quantity_gap"] = (enriched["expected_quantity"] - enriched["quantity"]).astype(float)
    enriched["abs_quantity_gap"] = enriched["quantity_gap"].abs().astype(float)
    enriched["quantity_ratio"] = safe_ratio(enriched["quantity"], enriched["expected_quantity"], 1.0)
    enriched["weight_gap"] = (enriched["expected_weight"] - enriched["weight"]).astype(float)
    enriched["abs_weight_gap"] = enriched["weight_gap"].abs().astype(float)
    enriched["weight_ratio"] = safe_ratio(enriched["weight"], enriched["expected_weight"], 1.0)
    enriched["parcel_density"] = safe_ratio(enriched["parcel_unique_products"], enriched["parcel_event_count"], 0.0)

    enriched["path_transition"] = clean_string_series(enriched["prev_event_type"], "start") + "->" + clean_string_series(enriched["event_type"], "unknown")
    enriched["path_trigram"] = (
        clean_string_series(enriched["prev_prev_event_type"], "start")
        + "->"
        + clean_string_series(enriched["prev_event_type"], "start")
        + "->"
        + clean_string_series(enriched["event_type"], "unknown")
    )

    case_group = enriched.groupby("case_id", dropna=False, sort=False)
    case_duration = (case_group["timestamp"].transform("max") - case_group["timestamp"].transform("min")).dt.total_seconds() / 60.0
    enriched["case_event_density"] = safe_ratio(case_group["case_id"].transform("size").astype(float), case_duration.replace(0.0, np.nan).fillna(1.0), 0.0)
    enriched["case_repeat_risk"] = safe_ratio(case_group["event_type"].transform("size").astype(float), case_group["event_type"].transform("nunique").astype(float), 1.0)
    enriched["sequence_depth"] = case_group["event_type"].transform("size").astype(float)

    case_sequence_map = (
        enriched.groupby("case_id", dropna=False, sort=False)["event_type"]
        .apply(lambda values: ">".join(clean_string_series(values, "unknown").tolist()[:40]))
        .to_dict()
    )
    enriched["case_sequence_signature"] = enriched["case_id"].map(case_sequence_map).fillna("unknown")
    enriched["route_case_sequence_signature"] = clean_string_series(enriched["route_code"], "unknown") + "|" + clean_string_series(enriched["case_sequence_signature"], "unknown")
    return enriched


def compute_top_categories(frame: pd.DataFrame) -> dict[str, list[str]]:
    top_categories: dict[str, list[str]] = {}
    for column in CATEGORY_COLUMNS:
        values = clean_string_series(frame[column], "unknown")
        most_common = values.value_counts().head(MAX_CATEGORY_CARDINALITY).index.tolist()
        if "unknown" not in most_common:
            most_common.append("unknown")
        top_categories[column] = most_common
    return top_categories


def compute_frequency_map_from_series(series: pd.Series) -> dict[str, float]:
    cleaned = clean_string_series(series, "unknown")
    counts = cleaned.value_counts(dropna=False)
    total = max(len(cleaned), 1)
    return {str(key): float(value / total) for key, value in counts.to_dict().items()}


def compute_frequency_maps(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    frequency_maps: dict[str, dict[str, float]] = {}
    for column in FREQUENCY_SOURCE_COLUMNS:
        frequency_maps[column] = compute_frequency_map_from_series(frame[column])

    event_type_clean = clean_string_series(frame["event_type"], "unknown")
    route_clean = clean_string_series(frame["route_code"], "unknown")
    location_clean = clean_string_series(frame["location"], "unknown")
    carrier_clean = clean_string_series(frame["carrier"], "unknown")
    case_sequence_clean = clean_string_series(frame["case_sequence_signature"], "unknown")
    route_case_sequence_clean = clean_string_series(frame["route_case_sequence_signature"], "unknown")

    frequency_maps["event_route"] = compute_frequency_map_from_series(event_type_clean + "|" + route_clean)
    frequency_maps["event_location"] = compute_frequency_map_from_series(event_type_clean + "|" + location_clean)
    frequency_maps["event_carrier"] = compute_frequency_map_from_series(event_type_clean + "|" + carrier_clean)
    frequency_maps["route_location"] = compute_frequency_map_from_series(route_clean + "|" + location_clean)
    frequency_maps["route_carrier"] = compute_frequency_map_from_series(route_clean + "|" + carrier_clean)
    frequency_maps["case_sequence"] = compute_frequency_map_from_series(case_sequence_clean)
    frequency_maps["route_case_sequence"] = compute_frequency_map_from_series(route_case_sequence_clean)
    return frequency_maps


def compute_transition_profiles(frame: pd.DataFrame) -> dict[str, Any]:
    working = frame[["prev_event_type", "event_type", "seq_index"]].copy()
    working["prev_event_type"] = clean_string_series(working["prev_event_type"], "start")
    working["event_type"] = clean_string_series(working["event_type"], "unknown")

    transition_counts = working.groupby(["prev_event_type", "event_type"], dropna=False).size().reset_index(name="count")
    prev_totals = transition_counts.groupby("prev_event_type", dropna=False)["count"].sum().to_dict()

    transition_conditional_frequency: dict[str, float] = {}
    for _, row in transition_counts.iterrows():
        key = f"{row['prev_event_type']}->{row['event_type']}"
        transition_conditional_frequency[key] = float(row["count"] / max(prev_totals.get(row["prev_event_type"], 1), 1))

    median_position_by_event = working.groupby("event_type", dropna=False)["seq_index"].median().to_dict()
    iqr_position_by_event: dict[str, float] = {}
    for event_type, group in working.groupby("event_type", dropna=False):
        q75 = float(group["seq_index"].quantile(0.75))
        q25 = float(group["seq_index"].quantile(0.25))
        iqr_position_by_event[str(event_type)] = max(q75 - q25, 1.0)

    return {
        "transition_conditional_frequency": transition_conditional_frequency,
        "median_position_by_event": {str(key): float(value) for key, value in median_position_by_event.items()},
        "iqr_position_by_event": {str(key): float(value) for key, value in iqr_position_by_event.items()},
    }


def compute_numeric_reference(frame: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    reference: dict[str, dict[str, float]] = {}
    for column in columns:
        series = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        reference[column] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)) if len(series) > 1 else 0.0,
            "p01": float(series.quantile(0.01)),
            "p05": float(series.quantile(0.05)),
            "p10": float(series.quantile(0.10)),
            "p50": float(series.quantile(0.50)),
            "p90": float(series.quantile(0.90)),
            "p95": float(series.quantile(0.95)),
            "p99": float(series.quantile(0.99)),
            "max": float(series.max()),
        }
    return reference


def cap_series(series: pd.Series, allowed: list[str]) -> pd.Series:
    cleaned = clean_string_series(series, "unknown")
    allowed_set = set(allowed)
    return cleaned.where(cleaned.isin(allowed_set), "__other__")


def apply_support_maps(enriched: pd.DataFrame, support_maps: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_frame = pd.DataFrame(index=enriched.index)
    top_categories = support_maps["top_categories"]
    frequency_maps = support_maps["frequency_maps"]
    transition_profiles = support_maps["transition_profiles"]

    for column in CATEGORY_COLUMNS:
        feature_frame[f"{column}_capped"] = cap_series(enriched[column], top_categories[column])

    event_type_clean = clean_string_series(enriched["event_type"], "unknown")
    route_clean = clean_string_series(enriched["route_code"], "unknown")
    location_clean = clean_string_series(enriched["location"], "unknown")
    carrier_clean = clean_string_series(enriched["carrier"], "unknown")
    operator_clean = clean_string_series(enriched["operator_id"], "unknown")
    warehouse_clean = clean_string_series(enriched["warehouse_id"], "unknown")
    customer_segment_clean = clean_string_series(enriched["customer_segment"], "unknown")
    sku_clean = clean_string_series(enriched["sku"], "unknown")
    transition_clean = clean_string_series(enriched["path_transition"], "unknown")
    trigram_clean = clean_string_series(enriched["path_trigram"], "unknown")
    case_sequence_clean = clean_string_series(enriched["case_sequence_signature"], "unknown")
    route_case_sequence_clean = clean_string_series(enriched["route_case_sequence_signature"], "unknown")

    feature_frame["event_type_frequency"] = event_type_clean.map(frequency_maps["event_type"]).fillna(0.0).astype(float)
    feature_frame["transition_frequency"] = transition_clean.map(frequency_maps["path_transition"]).fillna(0.0).astype(float)
    feature_frame["trigram_frequency"] = trigram_clean.map(frequency_maps["path_trigram"]).fillna(0.0).astype(float)
    feature_frame["location_frequency"] = location_clean.map(frequency_maps["location"]).fillna(0.0).astype(float)
    feature_frame["carrier_frequency"] = carrier_clean.map(frequency_maps["carrier"]).fillna(0.0).astype(float)
    feature_frame["route_frequency"] = route_clean.map(frequency_maps["route_code"]).fillna(0.0).astype(float)
    feature_frame["operator_frequency"] = operator_clean.map(frequency_maps["operator_id"]).fillna(0.0).astype(float)
    feature_frame["warehouse_frequency"] = warehouse_clean.map(frequency_maps["warehouse_id"]).fillna(0.0).astype(float)
    feature_frame["customer_segment_frequency"] = customer_segment_clean.map(frequency_maps["customer_segment"]).fillna(0.0).astype(float)
    feature_frame["sku_frequency"] = sku_clean.map(frequency_maps["sku"]).fillna(0.0).astype(float)
    feature_frame["transition_conditional_frequency"] = transition_clean.map(transition_profiles["transition_conditional_frequency"]).fillna(0.0).astype(float)

    feature_frame["event_route_frequency"] = (event_type_clean + "|" + route_clean).map(frequency_maps["event_route"]).fillna(0.0).astype(float)
    feature_frame["event_location_frequency"] = (event_type_clean + "|" + location_clean).map(frequency_maps["event_location"]).fillna(0.0).astype(float)
    feature_frame["event_carrier_frequency"] = (event_type_clean + "|" + carrier_clean).map(frequency_maps["event_carrier"]).fillna(0.0).astype(float)
    feature_frame["route_location_frequency"] = (route_clean + "|" + location_clean).map(frequency_maps["route_location"]).fillna(0.0).astype(float)
    feature_frame["route_carrier_frequency"] = (route_clean + "|" + carrier_clean).map(frequency_maps["route_carrier"]).fillna(0.0).astype(float)
    feature_frame["case_sequence_frequency"] = case_sequence_clean.map(frequency_maps["case_sequence"]).fillna(0.0).astype(float)
    feature_frame["route_case_sequence_frequency"] = route_case_sequence_clean.map(frequency_maps["route_case_sequence"]).fillna(0.0).astype(float)

    median_positions = event_type_clean.map(transition_profiles["median_position_by_event"]).fillna(float(pd.to_numeric(enriched["seq_index"], errors="coerce").median()))
    iqr_positions = event_type_clean.map(transition_profiles["iqr_position_by_event"]).fillna(1.0)
    feature_frame["event_position_deviation"] = (
        (pd.to_numeric(enriched["seq_index"], errors="coerce").fillna(0.0) - median_positions.astype(float)).abs()
        / iqr_positions.astype(float).replace(0.0, 1.0)
    ).astype(float)

    passthrough = [
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "seq_index",
        "time_since_prev_event_minutes",
        "time_to_next_event_minutes",
        "entity_event_count",
        "entity_unique_locations",
        "entity_unique_events",
        "entity_total_duration_minutes",
        "parcel_event_count",
        "parcel_unique_products",
        "parcel_unique_entities",
        "order_unique_products",
        "order_unique_parcels",
        "quantity",
        "expected_quantity",
        "quantity_gap",
        "abs_quantity_gap",
        "quantity_ratio",
        "weight",
        "expected_weight",
        "weight_gap",
        "abs_weight_gap",
        "weight_ratio",
        "order_value",
        "scan_confidence",
        "has_parcel_link",
        "is_item",
        "is_parcel",
        "parcel_density",
        "case_event_density",
        "case_repeat_risk",
        "sequence_depth",
    ]

    for column in passthrough:
        feature_frame[column] = pd.to_numeric(enriched[column], errors="coerce").fillna(0.0).astype(float)

    feature_frame["signal_agreement"] = 0.0
    feature_frame = feature_frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    return feature_frame, enriched


def build_support_maps(enriched_source: pd.DataFrame) -> dict[str, Any]:
    print("[FlowGuard][ML] build_support_maps started")
    top_categories = compute_top_categories(enriched_source)
    frequency_maps = compute_frequency_maps(enriched_source)
    transition_profiles = compute_transition_profiles(enriched_source)

    provisional = {
        "top_categories": top_categories,
        "frequency_maps": frequency_maps,
        "transition_profiles": transition_profiles,
    }

    provisional_features, _ = apply_support_maps(enriched_source, provisional)
    numeric_reference = compute_numeric_reference(provisional_features, NUMERIC_FEATURES)

    return {
        "top_categories": top_categories,
        "frequency_maps": frequency_maps,
        "transition_profiles": transition_profiles,
        "numeric_reference": numeric_reference,
    }


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def fit_supervised_model(x_train: np.ndarray, y_train: np.ndarray) -> Any:
    estimator = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=320,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.05,
        random_state=DEFAULT_RANDOM_STATE,
    )
    model = CalibratedClassifierCV(estimator, method="sigmoid", cv=3)
    model.fit(x_train, y_train)
    return model


def classifier_summary(preprocessor: ColumnTransformer, classifier: Any, x_sample: np.ndarray, y_sample: np.ndarray) -> list[dict[str, Any]]:
    if classifier is None or len(y_sample) == 0 or len(np.unique(y_sample)) < 2:
        return []
    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
        result = permutation_importance(
            classifier,
            x_sample,
            y_sample,
            n_repeats=3,
            random_state=DEFAULT_RANDOM_STATE,
            scoring="average_precision",
        )
        importances = np.asarray(result.importances_mean)
        ranked = np.argsort(importances)[::-1][:20]
        return [{"feature": feature_names[index], "importance": float(importances[index])} for index in ranked if float(importances[index]) > 0]
    except Exception as exc:
        print(f"[FlowGuard][ML] classifier_summary failed={str(exc)}")
        return []


def compute_rule_risk(feature_frame: pd.DataFrame, support_maps: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    ref = support_maps["numeric_reference"]
    components: dict[str, np.ndarray] = {}

    components["quantity_gap"] = normalize_high(feature_frame["abs_quantity_gap"].to_numpy(), ref["abs_quantity_gap"]["p90"], ref["abs_quantity_gap"]["p99"])
    components["weight_gap"] = normalize_high(feature_frame["abs_weight_gap"].to_numpy(), ref["abs_weight_gap"]["p90"], ref["abs_weight_gap"]["p99"])
    components["delay"] = normalize_high(feature_frame["time_since_prev_event_minutes"].to_numpy(), ref["time_since_prev_event_minutes"]["p95"], ref["time_since_prev_event_minutes"]["p99"])
    components["complexity"] = normalize_high(feature_frame["parcel_unique_products"].to_numpy(), ref["parcel_unique_products"]["p95"], ref["parcel_unique_products"]["p99"])
    components["activity"] = normalize_high(feature_frame["entity_event_count"].to_numpy(), ref["entity_event_count"]["p95"], ref["entity_event_count"]["p99"])
    components["low_scan"] = np.clip(
        (ref["scan_confidence"]["p10"] - feature_frame["scan_confidence"].to_numpy()) / max(ref["scan_confidence"]["p10"] - ref["scan_confidence"]["p01"], 1e-6),
        0.0,
        1.0,
    )
    components["transition_rarity"] = rarity(feature_frame["transition_frequency"].to_numpy(), ref["transition_frequency"]["p50"])
    components["trigram_rarity"] = rarity(feature_frame["trigram_frequency"].to_numpy(), ref["trigram_frequency"]["p50"])
    components["route_rarity"] = rarity(feature_frame["route_frequency"].to_numpy(), ref["route_frequency"]["p50"])
    components["carrier_rarity"] = rarity(feature_frame["carrier_frequency"].to_numpy(), ref["carrier_frequency"]["p50"])
    components["location_rarity"] = rarity(feature_frame["location_frequency"].to_numpy(), ref["location_frequency"]["p50"])
    components["conditional_transition_rarity"] = rarity(feature_frame["transition_conditional_frequency"].to_numpy(), max(ref["transition_conditional_frequency"]["p50"], 0.05))
    components["position_deviation"] = np.clip(feature_frame["event_position_deviation"].to_numpy() / max(ref["event_position_deviation"]["p95"], 1.0), 0.0, 1.0)
    components["case_density"] = normalize_high(feature_frame["case_event_density"].to_numpy(), ref["case_event_density"]["p95"], ref["case_event_density"]["p99"])
    components["event_route_rarity"] = rarity(feature_frame["event_route_frequency"].to_numpy(), max(ref["event_route_frequency"]["p50"], 0.01))
    components["event_location_rarity"] = rarity(feature_frame["event_location_frequency"].to_numpy(), max(ref["event_location_frequency"]["p50"], 0.01))
    components["event_carrier_rarity"] = rarity(feature_frame["event_carrier_frequency"].to_numpy(), max(ref["event_carrier_frequency"]["p50"], 0.01))
    components["route_location_rarity"] = rarity(feature_frame["route_location_frequency"].to_numpy(), max(ref["route_location_frequency"]["p50"], 0.01))
    components["route_carrier_rarity"] = rarity(feature_frame["route_carrier_frequency"].to_numpy(), max(ref["route_carrier_frequency"]["p50"], 0.01))
    components["case_sequence_rarity"] = rarity(feature_frame["case_sequence_frequency"].to_numpy(), max(ref["case_sequence_frequency"]["p50"], 0.01))
    components["route_case_sequence_rarity"] = rarity(feature_frame["route_case_sequence_frequency"].to_numpy(), max(ref["route_case_sequence_frequency"]["p50"], 0.01))

    positive_signal_count = (
        (components["weight_gap"] > 0.35).astype(float)
        + (components["quantity_gap"] > 0.35).astype(float)
        + (components["low_scan"] > 0.35).astype(float)
        + (components["conditional_transition_rarity"] > 0.35).astype(float)
        + (components["event_route_rarity"] > 0.35).astype(float)
        + (components["route_carrier_rarity"] > 0.35).astype(float)
        + (components["route_case_sequence_rarity"] > 0.35).astype(float)
    )
    signal_agreement = np.clip(positive_signal_count / 7.0, 0.0, 1.0)

    suppression = np.clip(
        0.20 * feature_frame["transition_conditional_frequency"].to_numpy()
        + 0.15 * feature_frame["event_route_frequency"].to_numpy()
        + 0.08 * feature_frame["event_location_frequency"].to_numpy()
        + 0.08 * feature_frame["event_carrier_frequency"].to_numpy()
        + 0.08 * feature_frame["route_location_frequency"].to_numpy()
        + 0.08 * feature_frame["route_carrier_frequency"].to_numpy()
        + 0.18 * feature_frame["case_sequence_frequency"].to_numpy()
        + 0.15 * feature_frame["route_case_sequence_frequency"].to_numpy(),
        0.0,
        0.82,
    )

    raw_score = (
        0.09 * components["quantity_gap"]
        + 0.13 * components["weight_gap"]
        + 0.05 * components["delay"]
        + 0.04 * components["complexity"]
        + 0.04 * components["activity"]
        + 0.08 * components["low_scan"]
        + 0.06 * components["transition_rarity"]
        + 0.05 * components["trigram_rarity"]
        + 0.05 * components["route_rarity"]
        + 0.04 * components["carrier_rarity"]
        + 0.03 * components["location_rarity"]
        + 0.10 * components["conditional_transition_rarity"]
        + 0.04 * components["position_deviation"]
        + 0.02 * components["case_density"]
        + 0.05 * components["event_route_rarity"]
        + 0.03 * components["event_location_rarity"]
        + 0.03 * components["event_carrier_rarity"]
        + 0.03 * components["route_location_rarity"]
        + 0.03 * components["route_carrier_rarity"]
        + 0.05 * components["case_sequence_rarity"]
        + 0.03 * components["route_case_sequence_rarity"]
    )

    score = np.clip(raw_score * (0.72 + 0.55 * signal_agreement) * (1.0 - 0.48 * suppression), 0.0, 1.0)
    return score, components, signal_agreement


def compute_case_scores(scored: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        scored.groupby("case_id", dropna=False)
        .agg(
            case_max_risk=("row_risk", "max"),
            case_mean_risk=("row_risk", "mean"),
            case_p90_risk=("row_risk", lambda values: float(pd.Series(values).quantile(0.90))),
            case_event_count=("row_risk", "size"),
            case_signal_agreement=("signal_agreement", "max"),
            route_code=("route_code", lambda values: clean_string_series(pd.Series(values)).mode().iloc[0]),
            carrier=("carrier", lambda values: clean_string_series(pd.Series(values)).mode().iloc[0]),
            location=("location", lambda values: clean_string_series(pd.Series(values)).mode().iloc[0]),
            parcel_id=("parcel_id", lambda values: clean_string_series(pd.Series(values)).iloc[0]),
            entity_type=("entity_type", lambda values: clean_string_series(pd.Series(values)).iloc[0]),
            order_id=("order_id", lambda values: clean_string_series(pd.Series(values)).iloc[0]),
        )
        .reset_index()
    )
    grouped["case_score"] = np.clip(
        0.46 * grouped["case_max_risk"]
        + 0.24 * grouped["case_mean_risk"]
        + 0.20 * grouped["case_p90_risk"]
        + 0.10 * np.clip(grouped["case_signal_agreement"], 0.0, 1.0),
        0.0,
        1.0,
    )
    return grouped


def choose_threshold_with_labels(scores: np.ndarray, labels: np.ndarray, fallback: float) -> tuple[float, dict[str, float]]:
    candidates = np.unique(np.quantile(scores, np.linspace(0.50, 0.995, 120)))
    best: dict[str, float] | None = None
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        precision = float(precision_score(labels, predictions, zero_division=0))
        recall = float(recall_score(labels, predictions, zero_division=0))
        f1 = float(f1_score(labels, predictions, zero_division=0))
        predicted_positive_rate = float(predictions.mean()) if len(predictions) > 0 else 0.0
        row = {
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predicted_positive_rate": predicted_positive_rate,
        }
        if best is None:
            best = row
            continue
        if row["f1"] > best["f1"]:
            best = row
            continue
        if abs(row["f1"] - best["f1"]) <= 1e-9 and row["recall"] > best["recall"]:
            best = row
            continue
        if abs(row["f1"] - best["f1"]) <= 1e-9 and abs(row["recall"] - best["recall"]) <= 1e-9 and row["precision"] > best["precision"]:
            best = row
    if best is None:
        return float(fallback), {"threshold": float(fallback), "precision": 0.0, "recall": 0.0, "f1": 0.0, "predicted_positive_rate": 0.0}
    return float(best["threshold"]), best


def action_for_type(anomaly_type: str) -> str:
    mapping = {
        "content_mismatch": "Verify the business values and reconcile the expected versus observed quantities, weights, or amounts.",
        "journey_anomaly": "Review the case chronology and confirm whether the observed sequence is operationally valid.",
        "routing_anomaly": "Review the contextual routing or assignment pattern and confirm whether the deviation was intended.",
        "scan_anomaly": "Review signal quality, source capture, and event reliability before acting on the case.",
        "fraud_pattern_match": "Escalate for analyst review and compare with previously confirmed suspicious cases.",
        "data_quality_anomaly": "Validate source event ordering, timestamps, and feed integrity before taking operational action.",
        "composite_anomaly": "Prioritize the case for analyst review because multiple deviation signals are present.",
    }
    return mapping.get(anomaly_type, "Prioritize the case for analyst review.")


def confidence_label(risk_score: float, supervised_probability: float | None, signal_agreement: float) -> str:
    if supervised_probability is not None and supervised_probability >= 0.90 and risk_score >= 0.75 and signal_agreement >= 0.40:
        return "very_high"
    if risk_score >= 0.72 and signal_agreement >= 0.35:
        return "high"
    if risk_score >= 0.48:
        return "medium"
    return "low"


def build_reason_summary(row: pd.Series, artifact: dict[str, Any]) -> tuple[str, list[str], str, str, str]:
    ref = artifact["support_maps"]["numeric_reference"]
    reasons: list[tuple[str, float, str]] = []

    route_code = str(row.get("route_code", "") or "")
    carrier = str(row.get("carrier", "") or "")
    location = str(row.get("location", "") or "")

    has_route = is_known_string(route_code)
    has_carrier = is_known_string(carrier)
    has_location = is_known_string(location)

    abs_quantity_gap = float(row.get("abs_quantity_gap", 0.0))
    abs_weight_gap = float(row.get("abs_weight_gap", 0.0))
    transition_frequency = float(row.get("transition_frequency", 0.0))
    trigram_frequency = float(row.get("trigram_frequency", 0.0))
    transition_conditional_frequency = float(row.get("transition_conditional_frequency", 0.0))
    location_frequency = float(row.get("location_frequency", 0.0))
    route_frequency = float(row.get("route_frequency", 0.0))
    carrier_frequency = float(row.get("carrier_frequency", 0.0))
    event_route_frequency = float(row.get("event_route_frequency", 0.0))
    event_location_frequency = float(row.get("event_location_frequency", 0.0))
    event_carrier_frequency = float(row.get("event_carrier_frequency", 0.0))
    case_sequence_frequency = float(row.get("case_sequence_frequency", 0.0))
    route_case_sequence_frequency = float(row.get("route_case_sequence_frequency", 0.0))
    time_since_prev = float(row.get("time_since_prev_event_minutes", 0.0))
    parcel_unique_products = float(row.get("parcel_unique_products", 0.0))
    entity_event_count = float(row.get("entity_event_count", 0.0))
    scan_confidence = float(row.get("scan_confidence", 1.0))
    event_position_deviation = float(row.get("event_position_deviation", 0.0))
    supervised_probability = row.get("supervised_probability", np.nan)
    anomaly_score = float(row.get("anomaly_score", 0.0))
    risk_score = float(row.get("risk_score", 0.0))
    signal_agreement = float(row.get("signal_agreement", 0.0))

    if abs_quantity_gap > 0 and abs_quantity_gap >= ref["abs_quantity_gap"]["p90"]:
        reasons.append((f"Quantity mismatch ({abs_quantity_gap:.2f})", abs_quantity_gap / max(ref["abs_quantity_gap"]["p95"], 1e-6), "content_mismatch"))
    if abs_weight_gap > 0 and abs_weight_gap >= ref["abs_weight_gap"]["p90"]:
        reasons.append((f"Weight mismatch ({abs_weight_gap:.2f})", abs_weight_gap / max(ref["abs_weight_gap"]["p95"], 1e-6), "content_mismatch"))
    if scan_confidence <= ref["scan_confidence"]["p10"]:
        reasons.append((f"Low signal confidence ({scan_confidence:.2f})", (ref["scan_confidence"]["p10"] - scan_confidence) / max(ref["scan_confidence"]["p10"] - ref["scan_confidence"]["p01"], 1e-6), "scan_anomaly"))
    if transition_conditional_frequency <= ref["transition_conditional_frequency"]["p10"]:
        reasons.append((f"Unexpected sequence {row.get('path_transition', 'unknown')}", 1.0, "journey_anomaly"))
    elif trigram_frequency <= ref["trigram_frequency"]["p10"]:
        reasons.append((f"Unexpected sequence context {row.get('path_trigram', 'unknown')}", 0.9, "journey_anomaly"))
    elif transition_frequency <= ref["transition_frequency"]["p10"]:
        reasons.append((f"Rare transition {row.get('path_transition', 'unknown')}", 0.8, "journey_anomaly"))

    if has_route and route_case_sequence_frequency <= ref["route_case_sequence_frequency"]["p10"]:
        reasons.append((f"Unusual route-case pattern on {route_code}", 0.9, "routing_anomaly"))
    elif has_route and event_route_frequency <= ref["event_route_frequency"]["p10"]:
        reasons.append((f"Unusual event-route pair {row.get('event_type', 'unknown')} on {route_code}", 0.8, "routing_anomaly"))

    if has_carrier and event_carrier_frequency <= ref["event_carrier_frequency"]["p10"]:
        reasons.append((f"Unusual event-carrier pair {row.get('event_type', 'unknown')} with {carrier}", 0.8, "routing_anomaly"))
    if has_location and event_location_frequency <= ref["event_location_frequency"]["p10"]:
        reasons.append((f"Unusual event-location pair {row.get('event_type', 'unknown')} at {location}", 0.8, "routing_anomaly"))
    if has_route and route_frequency <= ref["route_frequency"]["p10"]:
        reasons.append((f"Rare route {route_code}", 0.7, "routing_anomaly"))
    if has_carrier and carrier_frequency <= ref["carrier_frequency"]["p10"]:
        reasons.append((f"Rare carrier {carrier}", 0.7, "routing_anomaly"))
    if has_location and location_frequency <= ref["location_frequency"]["p10"]:
        reasons.append((f"Rare location {location}", 0.7, "routing_anomaly"))

    if case_sequence_frequency <= ref["case_sequence_frequency"]["p10"]:
        reasons.append((f"Unusual case journey pattern for {row.get('case_id', 'unknown')}", 0.9, "journey_anomaly"))
    if time_since_prev >= ref["time_since_prev_event_minutes"]["p95"]:
        reasons.append((f"Long delay since previous event ({time_since_prev:.1f} min)", 0.7, "journey_anomaly"))
    if event_position_deviation >= ref["event_position_deviation"]["p95"]:
        reasons.append((f"Unexpected event position for {row.get('event_type', 'unknown')}", 0.8, "journey_anomaly"))
    if parcel_unique_products >= ref["parcel_unique_products"]["p95"] and float(row.get("has_parcel_link", 0.0)) == 1.0:
        reasons.append((f"High parcel complexity ({parcel_unique_products:.0f} products)", 0.7, "journey_anomaly"))
    if entity_event_count >= ref["entity_event_count"]["p95"]:
        reasons.append((f"High path activity ({entity_event_count:.0f} events)", 0.6, "journey_anomaly"))
    if pd.notna(supervised_probability) and float(supervised_probability) >= 0.72:
        reasons.append((f"Matches learned labeled deviation pattern ({float(supervised_probability):.2f})", float(supervised_probability), "fraud_pattern_match"))
    if anomaly_score >= 0.72 and signal_agreement < 0.30 and pd.isna(supervised_probability):
        reasons.append((f"Statistical anomaly against learned normal baseline ({anomaly_score:.2f})", anomaly_score, "data_quality_anomaly"))
    if not reasons:
        reasons.append((f"Composite deviation pattern ({risk_score:.2f})", max(risk_score, 0.01), "composite_anomaly"))

    reasons = sorted(reasons, key=lambda item: item[1], reverse=True)
    labels = [item[0] for item in reasons[:4]]

    family_scores: dict[str, float] = {}
    for _, score, family in reasons:
        family_scores[family] = family_scores.get(family, 0.0) + float(score)
    anomaly_type = sorted(family_scores.items(), key=lambda item: item[1], reverse=True)[0][0]

    supervised_conf = None if pd.isna(supervised_probability) else float(supervised_probability)
    confidence = confidence_label(risk_score, supervised_conf, signal_agreement)
    return "; ".join(labels), labels, anomaly_type, confidence, action_for_type(anomaly_type)


def apply_reason_summaries(scored: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    summaries: list[str] = []
    evidence_signals: list[list[str]] = []
    anomaly_types: list[str] = []
    confidence_levels: list[str] = []
    recommended_actions: list[str] = []

    for _, row in scored.iterrows():
        summary, labels, anomaly_type, confidence, action = build_reason_summary(row, artifact)
        summaries.append(summary)
        evidence_signals.append(labels)
        anomaly_types.append(anomaly_type)
        confidence_levels.append(confidence)
        recommended_actions.append(action)

    scored = scored.copy()
    scored["reason_summary"] = summaries
    scored["evidence_signals"] = [json.dumps(value) for value in evidence_signals]
    scored["anomaly_type"] = anomaly_types
    scored["confidence_level"] = confidence_levels
    scored["recommended_action"] = recommended_actions
    return scored


def aggregate_case_summaries(scored: pd.DataFrame) -> list[dict[str, Any]]:
    if scored.empty:
        return []
    rows: list[dict[str, Any]] = []
    for case_id, group in scored.groupby("case_id", dropna=False):
        ordered = group.sort_values("risk_score", ascending=False)
        top = ordered.iloc[0]
        anomaly_type = str(group["anomaly_type"].value_counts().index[0])
        confidence_rank = max(CONFIDENCE_ORDER.get(str(value), 1) for value in group["confidence_level"].fillna("low"))
        confidence_level = [key for key, value in CONFIDENCE_ORDER.items() if value == confidence_rank][0]
        rows.append(
            {
                "case_id": str(case_id),
                "entity_type": str(top.get("entity_type", "unknown")),
                "entity_id": str(top.get("entity_id", "unknown")),
                "parcel_id": str(top.get("parcel_id", "unknown")),
                "order_id": str(top.get("order_id", "unknown")),
                "route_code": str(top.get("route_code", "unknown")),
                "carrier": str(top.get("carrier", "unknown")),
                "location": str(top.get("location", "unknown")),
                "max_risk_score": float(group["risk_score"].max()),
                "average_risk_score": float(group["risk_score"].mean()),
                "anomaly_event_count": int(group["is_anomaly"].sum()),
                "event_count": int(len(group)),
                "top_reason": str(top.get("reason_summary", "")),
                "anomaly_type": anomaly_type,
                "priority": "critical" if float(group["risk_score"].max()) >= 0.80 else "high" if float(group["risk_score"].max()) >= 0.60 else "medium",
                "confidence_level": confidence_level,
                "recommended_action": action_for_type(anomaly_type),
            }
        )
    return pd.DataFrame(rows).sort_values(["max_risk_score", "anomaly_event_count"], ascending=[False, False]).head(20).to_dict(orient="records")


def aggregate_route_summaries(scored: pd.DataFrame) -> list[dict[str, Any]]:
    if scored.empty:
        return []
    if int(non_default_string_mask(scored["route_code"]).sum()) == 0 and int(non_default_string_mask(scored["carrier"]).sum()) == 0 and int(non_default_string_mask(scored["location"]).sum()) == 0:
        return []
    grouped = (
        scored.groupby(["route_code", "carrier", "location"], dropna=False)
        .agg(
            rows=("risk_score", "size"),
            average_risk_score=("risk_score", "mean"),
            max_risk_score=("risk_score", "max"),
            anomaly_rows=("is_anomaly", "sum"),
        )
        .reset_index()
        .sort_values(["max_risk_score", "anomaly_rows", "rows"], ascending=[False, False, False])
    )
    return grouped.head(15).to_dict(orient="records")


def attach_feature_columns(scored: pd.DataFrame, feature_frame: pd.DataFrame) -> pd.DataFrame:
    attach_columns = [
        "transition_frequency",
        "route_frequency",
        "carrier_frequency",
        "location_frequency",
        "transition_conditional_frequency",
        "event_route_frequency",
        "event_location_frequency",
        "event_carrier_frequency",
        "case_sequence_frequency",
        "route_case_sequence_frequency",
        "trigram_frequency",
        "event_position_deviation",
    ]
    out = scored.copy()
    for column in attach_columns:
        out[column] = feature_frame[column].to_numpy()
    return out


def select_baseline_training_rows(case_labels: pd.Series, enriched: pd.DataFrame) -> np.ndarray:
    normal_case_ids = set(enriched.loc[case_labels == 0.0, "case_id"].astype(str).tolist())
    if len(normal_case_ids) >= 50:
        mask = enriched["case_id"].astype(str).isin(normal_case_ids).to_numpy()
        print(f"[FlowGuard][ML] baseline training rows using known-normal cases count={int(mask.sum())}")
        return mask
    print("[FlowGuard][ML] baseline training rows using all rows because known-normal coverage is insufficient")
    return np.ones(len(enriched), dtype=bool)


def compute_case_metric_frame(scored_rows: pd.DataFrame, case_truth_map: dict[str, int]) -> pd.DataFrame:
    case_scores = compute_case_scores(scored_rows)
    case_scores["label"] = case_scores["case_id"].astype(str).map(case_truth_map)
    return case_scores.dropna(subset=["label"]).copy()


def build_row_risk(anomaly_risk: np.ndarray, rule_risk: np.ndarray, supervised_probability: np.ndarray | None) -> np.ndarray:
    if supervised_probability is None:
        return np.clip(0.62 * anomaly_risk + 0.38 * rule_risk, 0.0, 1.0)
    return np.clip(0.26 * anomaly_risk + 0.24 * rule_risk + 0.50 * supervised_probability, 0.0, 1.0)


def score_enriched_with_fitted_artifact(enriched: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    feature_frame, enriched = apply_support_maps(enriched, artifact["support_maps"])
    rule_risk, _, signal_agreement = compute_rule_risk(feature_frame, artifact["support_maps"])
    feature_frame["signal_agreement"] = signal_agreement

    transformed = artifact["preprocessor"].transform(feature_frame)
    anomaly_raw = -artifact["anomaly_model"].decision_function(transformed)
    anomaly_risk = min_max_scale(anomaly_raw, float(artifact["anomaly_min"]), float(artifact["anomaly_max"]))

    supervised_probability = None
    if artifact["classifier"] is not None:
        supervised_probability = artifact["classifier"].predict_proba(transformed)[:, 1]

    row_risk = build_row_risk(anomaly_risk, rule_risk, supervised_probability)

    scored = enriched.copy()
    scored["anomaly_score"] = anomaly_risk
    scored["rule_risk"] = rule_risk
    scored["signal_agreement"] = signal_agreement
    scored["supervised_probability"] = np.nan if supervised_probability is None else supervised_probability
    scored["row_risk"] = row_risk
    scored = attach_feature_columns(scored, feature_frame)

    case_scores = compute_case_scores(scored)
    case_scores["case_is_anomaly"] = (case_scores["case_score"] >= float(artifact["case_threshold"])).astype(int)
    scored = scored.merge(case_scores[["case_id", "case_score", "case_is_anomaly"]], on="case_id", how="left")

    scored["risk_score"] = np.clip(0.55 * scored["row_risk"] + 0.45 * scored["case_score"], 0.0, 1.0)
    scored["row_case_rank"] = scored.groupby("case_id", dropna=False)["risk_score"].rank(method="first", ascending=False)
    scored["row_case_quota"] = scored.groupby("case_id", dropna=False)["case_id"].transform("size").apply(lambda value: max(1, min(5, int(np.ceil(value * 0.30)))))
    scored["is_anomaly"] = ((scored["case_is_anomaly"] == 1) & (scored["row_case_rank"] <= scored["row_case_quota"])).astype(int)
    scored["risk_band"] = pd.cut(scored["risk_score"], bins=[-0.01, 0.35, 0.60, 0.80, 1.01], labels=["low", "medium", "high", "critical"]).astype(str)
    return scored


def train_model_from_frame(frame: pd.DataFrame, contamination: float) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    contamination = float(contamination)
    contamination = min(max(contamination, 0.01), 0.25)

    print("[FlowGuard][ML] ==================================================")
    print(f"[FlowGuard][ML] train_model_from_frame started contamination={contamination}")
    print("[FlowGuard][ML] ==================================================")

    canonical, quality = prepare_canonical_frame(frame)
    enriched = create_enriched_frame(canonical)

    row_labels = parse_labels(canonical["label"])
    case_labels = derive_case_label(row_labels, enriched["case_id"])

    case_label_frame = pd.DataFrame({"case_id": enriched["case_id"].astype(str), "case_label": case_labels}).drop_duplicates(subset=["case_id"])
    case_label_frame = case_label_frame.dropna(subset=["case_label"]).copy()

    label_profile = infer_label_profile(canonical["label"])

    label_counts = {
        "labeled_rows": int(row_labels.notna().sum()),
        "positive_labels": int((row_labels == 1.0).sum()),
        "negative_labels": int((row_labels == 0.0).sum()),
        "labeled_cases": int(len(case_label_frame)),
        "positive_cases": int((case_label_frame["case_label"] == 1.0).sum()),
        "negative_cases": int((case_label_frame["case_label"] == 0.0).sum()),
        "label_profile": label_profile,
    }
    log_json("label_counts", label_counts)

    baseline_fit_mask = select_baseline_training_rows(case_labels, enriched)
    support_source = enriched.loc[baseline_fit_mask].copy()
    support_maps = build_support_maps(support_source)

    feature_frame, enriched = apply_support_maps(enriched, support_maps)
    rule_risk, _, signal_agreement = compute_rule_risk(feature_frame, support_maps)
    feature_frame["signal_agreement"] = signal_agreement

    preprocessor = build_preprocessor()
    preprocessor.fit(feature_frame.loc[baseline_fit_mask])
    transformed = preprocessor.transform(feature_frame)
    print(f"[FlowGuard][ML] transformed shape={transformed.shape}")

    anomaly_model = IsolationForest(
        n_estimators=500,
        contamination=contamination,
        random_state=DEFAULT_RANDOM_STATE,
        bootstrap=True,
        n_jobs=1,
    )
    anomaly_model.fit(transformed[baseline_fit_mask])

    anomaly_raw = -anomaly_model.decision_function(transformed)
    anomaly_min = float(np.min(anomaly_raw))
    anomaly_max = float(np.max(anomaly_raw))
    anomaly_risk = min_max_scale(anomaly_raw, anomaly_min, anomaly_max)

    row_case_labels = derive_case_label(row_labels, enriched["case_id"])
    supervised_case_frame = pd.DataFrame({"case_id": enriched["case_id"].astype(str), "label": row_case_labels}).drop_duplicates(subset=["case_id"]).dropna(subset=["label"]).copy()

    supervised_allowed = (
        len(supervised_case_frame) >= 80
        and int((supervised_case_frame["label"] == 1.0).sum()) >= 20
        and int((supervised_case_frame["label"] == 0.0).sum()) >= 20
    )

    classifier: Any | None = None
    supervised_probability = None
    supervised_metrics: dict[str, float] = {}
    feature_importance: list[dict[str, Any]] = []
    metric_basis = "normal_baseline_only"
    validation_summary: dict[str, Any] = {
        "metric_basis": "normal_baseline_only",
        "train_cases": int(len(supervised_case_frame)),
        "validation_cases": 0,
        "validation_positive_cases": 0,
        "validation_negative_cases": 0,
        "holdout_detected": False,
        "predicted_positive_rate": 0.0,
    }

    temp_row_risk = build_row_risk(anomaly_risk, rule_risk, None)
    temp_scored = enriched.copy()
    temp_scored["row_risk"] = temp_row_risk
    temp_scored["signal_agreement"] = signal_agreement
    temp_scored["route_code"] = enriched["route_code"]
    temp_scored["carrier"] = enriched["carrier"]
    temp_scored["location"] = enriched["location"]
    temp_scored["parcel_id"] = enriched["parcel_id"]
    temp_scored["entity_type"] = enriched["entity_type"]
    temp_scored["order_id"] = enriched["order_id"]
    case_threshold = float(np.quantile(compute_case_scores(temp_scored)["case_score"], 1.0 - contamination))

    if supervised_allowed:
        print("[FlowGuard][ML] supervised enhancement enabled")

        case_ids = supervised_case_frame["case_id"].astype(str).tolist()
        case_targets = supervised_case_frame["label"].astype(int).to_numpy()

        train_ids, val_ids = train_test_split(
            case_ids,
            test_size=0.20,
            stratify=case_targets,
            random_state=DEFAULT_RANDOM_STATE,
        )
        train_case_ids = set(train_ids)
        validation_case_ids = set(val_ids)

        train_row_mask = enriched["case_id"].astype(str).isin(train_case_ids)
        validation_row_mask = enriched["case_id"].astype(str).isin(validation_case_ids)

        x_train = transformed[train_row_mask.to_numpy()]
        y_train = row_case_labels.loc[train_row_mask].astype(int).to_numpy()

        classifier = fit_supervised_model(x_train, y_train)
        val_probability = classifier.predict_proba(transformed[validation_row_mask.to_numpy()])[:, 1]

        validation_rows = enriched.loc[validation_row_mask].copy()
        validation_rows["signal_agreement"] = signal_agreement[validation_row_mask.to_numpy()]
        validation_rows["anomaly_score"] = anomaly_risk[validation_row_mask.to_numpy()]
        validation_rows["rule_risk"] = rule_risk[validation_row_mask.to_numpy()]
        validation_rows["supervised_probability"] = val_probability
        validation_rows["row_risk"] = build_row_risk(validation_rows["anomaly_score"].to_numpy(), validation_rows["rule_risk"].to_numpy(), val_probability)

        validation_truth_map = (
            pd.DataFrame({"case_id": enriched["case_id"].astype(str), "label": row_case_labels})
            .loc[validation_row_mask]
            .drop_duplicates(subset=["case_id"])
            .set_index("case_id")["label"]
            .astype(int)
            .to_dict()
        )

        validation_case_scores = compute_case_metric_frame(validation_rows, validation_truth_map)

        if not validation_case_scores.empty and validation_case_scores["label"].nunique() == 2:
            threshold_default = float(np.quantile(validation_case_scores["case_score"], 0.95))
            case_threshold, threshold_stats = choose_threshold_with_labels(
                validation_case_scores["case_score"].to_numpy(),
                validation_case_scores["label"].astype(int).to_numpy(),
                threshold_default,
            )

            y_true = validation_case_scores["label"].astype(int).to_numpy()
            y_pred = (validation_case_scores["case_score"] >= case_threshold).astype(int).to_numpy()

            supervised_metrics = {
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "predicted_positive_rate": float(y_pred.mean()) if len(y_pred) > 0 else 0.0,
                "metric_basis": "validation_cases_holdout",
            }

            if len(np.unique(y_true)) == 2:
                supervised_metrics["roc_auc"] = float(roc_auc_score(y_true, validation_case_scores["case_score"].to_numpy()))
                supervised_metrics["pr_auc"] = float(average_precision_score(y_true, validation_case_scores["case_score"].to_numpy()))

            validation_summary = {
                "metric_basis": "validation_cases_holdout",
                "train_cases": int(len(train_case_ids)),
                "validation_cases": int(len(validation_case_ids)),
                "validation_positive_cases": int(np.sum(y_true == 1)),
                "validation_negative_cases": int(np.sum(y_true == 0)),
                "holdout_detected": True,
                "predicted_positive_rate": float(y_pred.mean()) if len(y_pred) > 0 else 0.0,
                "precision": float(supervised_metrics.get("precision", 0.0)),
                "recall": float(supervised_metrics.get("recall", 0.0)),
                "f1": float(supervised_metrics.get("f1", 0.0)),
                "roc_auc": float(supervised_metrics.get("roc_auc", 0.0)) if "roc_auc" in supervised_metrics else None,
                "pr_auc": float(supervised_metrics.get("pr_auc", 0.0)) if "pr_auc" in supervised_metrics else None,
                "threshold_precision": float(threshold_stats["precision"]),
                "threshold_recall": float(threshold_stats["recall"]),
                "threshold_f1": float(threshold_stats["f1"]),
                "threshold_predicted_positive_rate": float(threshold_stats["predicted_positive_rate"]),
            }
            metric_basis = "validation_cases_holdout"
        else:
            print("[FlowGuard][ML] supervised holdout metrics skipped because validation class balance is insufficient")
            classifier = None

    if classifier is not None:
        print("[FlowGuard][ML] fitting final supervised model on all labeled rows")
        labeled_row_mask = row_case_labels.notna().to_numpy()
        classifier = fit_supervised_model(transformed[labeled_row_mask], row_case_labels.loc[labeled_row_mask].astype(int).to_numpy())
        supervised_probability = classifier.predict_proba(transformed)[:, 1]
        try:
            feature_importance = classifier_summary(
                preprocessor,
                classifier,
                transformed[labeled_row_mask][: min(int(labeled_row_mask.sum()), 600)],
                row_case_labels.loc[labeled_row_mask].astype(int).to_numpy()[: min(int(labeled_row_mask.sum()), 600)],
            )
        except Exception as exc:
            print(f"[FlowGuard][ML] feature importance failed={str(exc)}")
            feature_importance = []
    else:
        supervised_probability = None
        metric_basis = "normal_baseline_only"
        validation_summary = {
            "metric_basis": "normal_baseline_only",
            "train_cases": int(len(supervised_case_frame)),
            "validation_cases": 0,
            "validation_positive_cases": 0,
            "validation_negative_cases": 0,
            "holdout_detected": False,
            "predicted_positive_rate": 0.0,
        }

    row_risk = build_row_risk(anomaly_risk, rule_risk, supervised_probability)

    scored = enriched.copy()
    scored["anomaly_score"] = anomaly_risk
    scored["rule_risk"] = rule_risk
    scored["signal_agreement"] = signal_agreement
    scored["supervised_probability"] = np.nan if supervised_probability is None else supervised_probability
    scored["row_risk"] = row_risk
    scored = attach_feature_columns(scored, feature_frame)

    case_scores = compute_case_scores(scored)
    if metric_basis == "normal_baseline_only":
        case_threshold = float(np.quantile(case_scores["case_score"], 1.0 - contamination))

    case_scores["case_is_anomaly"] = (case_scores["case_score"] >= case_threshold).astype(int)
    scored = scored.merge(case_scores[["case_id", "case_score", "case_is_anomaly"]], on="case_id", how="left")

    scored["risk_score"] = np.clip(0.55 * scored["row_risk"] + 0.45 * scored["case_score"], 0.0, 1.0)
    scored["row_case_rank"] = scored.groupby("case_id", dropna=False)["risk_score"].rank(method="first", ascending=False)
    scored["row_case_quota"] = scored.groupby("case_id", dropna=False)["case_id"].transform("size").apply(lambda value: max(1, min(5, int(np.ceil(value * 0.30)))))
    scored["is_anomaly"] = ((scored["case_is_anomaly"] == 1) & (scored["row_case_rank"] <= scored["row_case_quota"])).astype(int)
    scored["risk_band"] = pd.cut(scored["risk_score"], bins=[-0.01, 0.35, 0.60, 0.80, 1.01], labels=["low", "medium", "high", "critical"]).astype(str)

    artifact = {
        "support_maps": support_maps,
        "preprocessor": preprocessor,
        "anomaly_model": anomaly_model,
        "classifier": classifier,
        "anomaly_min": anomaly_min,
        "anomaly_max": anomaly_max,
        "case_threshold": float(case_threshold),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }

    scored = apply_reason_summaries(scored, artifact)
    ranked = scored.sort_values("risk_score", ascending=False)

    metadata = {
        "title": "FlowGuard Local Starter Kit",
        "version": APP_VERSION,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_ready": True,
        "rows_trained": int(len(canonical)),
        "contamination": contamination,
        "anomaly_threshold": float(case_threshold),
        "label_mode": "hybrid" if classifier is not None else "normal_baseline_only",
        "metric_basis": metric_basis,
        "data_quality": quality,
        "label_counts": label_counts,
        "label_profile": label_profile,
        "available_dimensions": quality.get("available_dimensions", []),
        "display_columns": quality.get("display_columns", []),
        "supervised_metrics": supervised_metrics,
        "validation_summary": validation_summary,
        "feature_importance": feature_importance,
        "supported_numeric_features": NUMERIC_FEATURES,
        "supported_categorical_features": CATEGORICAL_FEATURES,
        "risk_components": {
            "baseline_training_mode": "known_normal_only_when_available_else_all_rows",
            "row_scoring": "normal_baseline_plus_rules_plus_optional_supervised",
            "case_scoring": "case_first_thresholding",
            "row_emission": "top_events_per_suspicious_case",
        },
    }

    artifact["metadata"] = metadata

    response = {
        "message": "Training completed successfully",
        "metadata": metadata,
        "preview": serialize_records(
            ranked[
                [
                    "timestamp",
                    "case_id",
                    "entity_type",
                    "entity_id",
                    "product_id",
                    "parcel_id",
                    "order_id",
                    "event_type",
                    "location",
                    "carrier",
                    "route_code",
                    "operator_id",
                    "customer_segment",
                    "risk_score",
                    "risk_band",
                    "is_anomaly",
                    "anomaly_type",
                    "confidence_level",
                    "recommended_action",
                    "reason_summary",
                ]
            ],
            TOP_ANOMALIES_PREVIEW,
        ),
        "case_summaries": aggregate_case_summaries(ranked[ranked["case_is_anomaly"] == 1]),
        "route_summaries": aggregate_route_summaries(ranked[ranked["case_is_anomaly"] == 1]),
    }

    print("[FlowGuard][ML] ==================================================")
    print("[FlowGuard][ML] train_model_from_frame completed")
    print("[FlowGuard][ML] ==================================================")
    return artifact, response, scored


def score_frame(frame: pd.DataFrame, artifact: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    if artifact is None:
        raise ValueError("No trained model is available. Train a model first.")

    canonical, quality = prepare_canonical_frame(frame)
    enriched = create_enriched_frame(canonical)
    scored = score_enriched_with_fitted_artifact(enriched, artifact)
    scored = apply_reason_summaries(scored, artifact)
    ranked = scored.sort_values("risk_score", ascending=False)

    summary = {
        "message": "Scoring completed successfully",
        "rows_scored": int(len(scored)),
        "anomaly_count": int(scored["is_anomaly"].sum()),
        "anomaly_rate": float(scored["is_anomaly"].mean()) if len(scored) > 0 else 0.0,
        "average_risk_score": float(scored["risk_score"].mean()) if len(scored) > 0 else 0.0,
        "quality": quality,
        "metadata": {
            "available_dimensions": quality.get("available_dimensions", []),
            "display_columns": quality.get("display_columns", []),
            "label_profile": quality.get("label_profile", {}),
        },
        "preview": serialize_records(
            ranked[
                [
                    "timestamp",
                    "case_id",
                    "entity_type",
                    "entity_id",
                    "product_id",
                    "parcel_id",
                    "order_id",
                    "event_type",
                    "location",
                    "carrier",
                    "route_code",
                    "operator_id",
                    "customer_segment",
                    "risk_score",
                    "risk_band",
                    "is_anomaly",
                    "anomaly_type",
                    "confidence_level",
                    "recommended_action",
                    "reason_summary",
                ]
            ],
            TOP_ANOMALIES_PREVIEW,
        ),
        "case_summaries": aggregate_case_summaries(ranked[ranked["case_is_anomaly"] == 1]),
        "route_summaries": aggregate_route_summaries(ranked[ranked["case_is_anomaly"] == 1]),
    }
    return summary, ranked


def score_single_record(record: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    frame = pd.DataFrame([record])
    summary, scored = score_frame(frame, artifact)
    serialized = serialize_records(scored.head(1), 1)[0]
    return {
        "message": summary["message"],
        "record": serialized,
    }